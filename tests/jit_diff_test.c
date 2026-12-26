/**
 * JIT vs the interpreter (docs/JIT.md): random instruction streams run
 * once through the interpreter's run() - itself checked against the
 * one-instruction reference decoder by predecode_test - and once through
 * CPU_BACKEND_JIT's run() with a hot threshold of 1, so every block is
 * compiled to wasm on first sight, both with the same sequence of budgets
 * (so the exclusive-monitor grace past a budget is compared too). Registers, SP, flags, PC, exit reason,
 * fault address, cycle count and every data byte must match. Budgets are
 * varied so compiled blocks are both entered and refused (budget too
 * short), and streams loop back on themselves so blocks run repeatedly.
 *
 * Natively nothing is compiled (no wasm engine), so this checks the mixed-
 * mode loop alone; the Emscripten build (tests/jit_wasm, run under Node)
 * checks the compiled code.
 *
 *   jit_diff_test [iterations] [seed]
 */
#define CHECK_NAME "jit_diff_test"
#include "check.h"

#include "common/layout.h"
#include "common/vmm.h"
#include "cpu/backends/jit/jit.h"
#include "cpu/backends/jit/jit_internal.h"
#include "cpu/cpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Where the guest's pages lie (argv[3]): 0, or further up, so that the
 * data straddles the end of the flat translation tables (vmm.h) or lies
 * beyond it. */
static uint64_t g_gva_base;
#define CODE_GVA (g_gva_base + 0x100000ull)
#define CODE2_GVA (g_gva_base + 0x101000ull) /* a second code page: callees and a PLT-style stub */
/* Large callees in it (words): see code2. */
#define BIG_LEAF 32u
#define BIG_LEAF_ADDS 50u
#define BIG_CALLER 96u
#define BIG_ELSEWHERE 112u
#define CODE2_PA 0x1000ull
#define DATA_GVA (g_gva_base + 0x200000ull)
#define VCALL_OBJECT 0x10u /* data offsets: the virtual call's object and its vtable */
#define VCALL_VTABLE 0x20u
#define CODE_PA 0x0ull
#define DATA_PA 0x10000ull
#define DATA_BYTES 0x4000u          /* 4 pages: accesses that cross pages */
#define STREAM_MAX 48u
#define STEP_LIMIT 400u
#define SVC_ZERO 0xD4000001u
#define DEFAULT_ITERATIONS 20000u

static VMM_Context *g_vmm;
static const CPU_Backend *g_ref_cpu, *g_jit_cpu;
static CPU_State *g_ref, *g_jit;
static uint64_t g_rng;
static uint8_t g_data_init[DATA_BYTES], g_data_ref[DATA_BYTES];

static uint64_t rnd(void) {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 7;
  g_rng ^= g_rng << 17;
  return g_rng;
}
static uint32_t pick(uint32_t n) { return (uint32_t)(rnd() % n); }

static void on_svc(CPU_State *state, uint32_t swi, void *userdata) {
  (void)state;
  (void)swi;
  (void)userdata;
}
static void on_undefined(CPU_State *state, uint32_t insn, void *userdata) {
  (void)state;
  (void)insn;
  (void)userdata;
}

/* ------------------------------------------------------------------ */
/* Instruction templates (field layouts: DDI 0487 C4).                 */
/* ------------------------------------------------------------------ */

static uint32_t reg(void) { return pick(32); }
/* Bases for memory forms: x20-x23 (pointers into data) or SP. */
static uint32_t base_reg(void) { const uint32_t r = pick(5); return r == 4 ? 31u : 20u + r; }
/* Destinations that keep the data pointers (x20-x23) intact, mostly. */
static uint32_t dst(void) { const uint32_t r = pick(32); return (r >= 20 && r < 24 && pick(4)) ? r - 10u : r; }

static uint32_t gen_add_sub_imm(void) {
  return (pick(2) << 31) | (pick(2) << 30) | (pick(2) << 29) | (0x22u << 23) | (pick(2) << 22) |
         ((uint32_t)pick(4096) << 10) | (reg() << 5) | dst();
}
static uint32_t gen_logical_imm(void) {
  return (pick(2) << 31) | (pick(4) << 29) | (0x24u << 23) | (pick(2) << 22) | (pick(64) << 16) | (pick(64) << 10) |
         (reg() << 5) | dst();
}
static uint32_t gen_move_wide(void) {
  return (pick(2) << 31) | (pick(4) << 29) | (0x25u << 23) | (pick(4) << 21) | (pick(65536) << 5) | dst();
}
static uint32_t gen_bitfield(void) {
  return (pick(2) << 31) | (pick(4) << 29) | (0x26u << 23) | (pick(2) << 22) | (pick(64) << 16) | (pick(64) << 10) |
         (reg() << 5) | dst();
}
static uint32_t gen_extract(void) {
  const uint32_t sf = pick(2);
  return (sf << 31) | (0x27u << 23) | (sf << 22) | (reg() << 16) | (pick(sf ? 64 : 32) << 10) | (reg() << 5) | dst();
}
static uint32_t gen_adr(void) {
  return (pick(2) << 31) | (pick(4) << 29) | (0x10u << 24) | (pick(1u << 19) << 5) | dst();
}
static uint32_t gen_add_sub_shifted(void) {
  return (pick(2) << 31) | (pick(2) << 30) | (pick(2) << 29) | (0x0Bu << 24) | (pick(4) << 22) | (reg() << 16) |
         (pick(64) << 10) | (reg() << 5) | dst();
}
static uint32_t gen_add_sub_extended(void) {
  return (pick(2) << 31) | (pick(2) << 30) | (pick(2) << 29) | (0x59u << 21) | (pick(4) == 0 ? pick(4) << 22 : 0) |
         (reg() << 16) | (pick(8) << 13) | (pick(6) << 10) | (reg() << 5) | dst();
}
static uint32_t gen_logical_shifted(void) {
  return (pick(2) << 31) | (pick(4) << 29) | (0x0Au << 24) | (pick(4) << 22) | (pick(2) << 21) | (reg() << 16) |
         (pick(64) << 10) | (reg() << 5) | dst();
}
static uint32_t gen_add_sub_carry(void) {
  return (pick(2) << 31) | (pick(2) << 30) | (pick(2) << 29) | (0xD0u << 21) | (reg() << 16) |
         (pick(8) == 0 ? pick(64) << 10 : 0) | (reg() << 5) | dst();
}
static uint32_t gen_cond_compare(void) {
  return (pick(2) << 31) | (pick(2) << 30) | (pick(8) ? 1u << 29 : 0) | (0xD2u << 21) | (reg() << 16) |
         (pick(16) << 12) | (pick(2) << 11) | (pick(8) == 0 ? 1u << 10 : 0) | (reg() << 5) |
         (pick(8) == 0 ? 1u << 4 : 0) | pick(16);
}
static uint32_t gen_cond_select(void) {
  return (pick(2) << 31) | (pick(2) << 30) | (pick(4) == 0 ? 1u << 29 : 0) | (0xD4u << 21) | (reg() << 16) |
         (pick(16) << 12) | (pick(4) == 0 ? 1u << 11 : 0) | (pick(2) << 10) | (reg() << 5) | dst();
}
static uint32_t gen_dp_two_source(void) {
  /* All eight CRC32{,C}{B,H,W,X}: the width picks hit and miss the one
   * defined form of each (X wants sf = 1, the others sf = 0). */
  static const uint32_t opcodes[14] = {0x02, 0x03, 0x08, 0x09, 0x0A, 0x0B, 0x10,
                                       0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17};
  return (pick(2) << 31) | (0xD6u << 21) | (reg() << 16) | (opcodes[pick(14)] << 10) | (reg() << 5) | dst();
}
static uint32_t gen_dp_one_source(void) {
  return (pick(2) << 31) | (1u << 30) | (0xD6u << 21) | (pick(6) << 10) | (reg() << 5) | dst();
}
static uint32_t gen_madd(void) {
  static const uint32_t op31[5] = {0, 1, 5, 2, 6};
  const uint32_t o = op31[pick(5)];
  return ((o ? 1u : pick(2)) << 31) | (0x1Bu << 24) | (o << 21) | (reg() << 16) | ((o == 2 || o == 6) ? 0 : pick(2) << 15) |
         (reg() << 10) | (reg() << 5) | dst();
}
static int32_t small_branch(void) { return (int32_t)pick(17) - 8; } /* within the stream, mostly */
static uint32_t gen_branch(void) {
  switch (pick(7)) {
  case 0: return (pick(2) << 31) | (0x05u << 26) | ((uint32_t)small_branch() & 0x3FFFFFFu);
  case 1: return (0x54u << 24) | (((uint32_t)small_branch() & 0x7FFFFu) << 5) | pick(16);
  case 2: return (pick(2) << 31) | (0x1Au << 25) | (pick(2) << 24) | (((uint32_t)small_branch() & 0x7FFFFu) << 5) | reg();
  case 3: return (pick(2) << 31) | (0x1Bu << 25) | (pick(2) << 24) | (pick(32) << 19) |
                 (((uint32_t)small_branch() & 0x3FFFu) << 5) | reg();
  case 4: return 0xD65F0000u | (reg() << 5); /* RET xN */
  case 5: return (pick(2) ? 0xD61F0000u : 0xD63F0000u) | (28u << 5); /* BR/BLR x28: into the stream */
  default: return (pick(2) ? 0xD61F0000u : 0xD63F0000u) | ((20u + pick(4)) << 5); /* BR/BLR to data: faults */
  }
}
static uint32_t gen_system(void) {
  static const uint32_t crms[6] = {10, 11, 12, 14, 13, 5}; /* DC CVAC/CVAU/CVAP/CIVAC; 13: undefined; IC IVAU */
  switch (pick(10)) {
  case 0: return 0xD503201Fu;                                   /* NOP */
  case 1: return 0xD5033BBFu;                                   /* DMB ISH */
  case 2: return 0xD503305Fu;                                   /* CLREX */
  case 3: return 0xD53B4200u | dst();                           /* MRS xN, NZCV */
  case 4: return 0xD51B4200u | reg();                           /* MSR NZCV, xN */
  case 5: return 0xD53BD040u | dst();                           /* MRS xN, TPIDR_EL0 */
  case 6: return pick(2) ? 0xD53BE040u | dst() : 0xD50B7420u | (pick(4) ? 20u + pick(4) : reg()); /* MRS CNTVCT / DC ZVA */
  case 7: /* SYS #3, C7, Cm, #op2, xN: cache maintenance by VA (op2 != 1: undefined) */
    return 0xD50B7000u | (crms[pick(6)] << 8) | ((pick(4) ? 1u : pick(8)) << 5) | reg();
  case 8: /* MSR FPSR (clearing IXC mid-region) or FPCR: the FP environment fast arms cache */
    return (pick(2) ? 0xD51B4420u : 0xD51B4400u) | (pick(2) ? 31u : reg());
  default: return 0xD51BD040u | reg();                          /* MSR TPIDR_EL0, xN */
  }
}
static uint32_t gen_load_store_unsigned(void) {
  return (pick(4) << 30) | (0x39u << 24) | (pick(4) << 22) | (pick(64) << 10) | (base_reg() << 5) | reg();
}
static uint32_t gen_load_store_single(void) {
  if (pick(2)) { /* imm9: unscaled / post / pre (and the unprivileged form) */
    return (pick(4) << 30) | (0x38u << 24) | (pick(4) << 22) | ((uint32_t)(pick(512)) << 12) | (pick(4) << 10) |
           (base_reg() << 5) | reg();
  }
  const uint32_t options[4] = {2, 3, 6, 7};
  return (pick(4) << 30) | (0x38u << 24) | (pick(4) << 22) | (1u << 21) | ((24u + pick(4)) << 16) |
         (options[pick(4)] << 13) | (pick(2) << 12) | (2u << 10) | (base_reg() << 5) | reg();
}
static uint32_t gen_pair(void) {
  return (pick(4) << 30) | (0x5u << 27) | (pick(4) << 23) | (pick(2) << 22) | ((uint32_t)pick(128) << 15) |
         (reg() << 10) | (base_reg() << 5) | reg();
}
static uint32_t gen_literal(void) {
  /* Mostly into the code page (readable), sometimes far away (faults). */
  const uint32_t imm19 = pick(4) ? pick(256) : pick(1u << 19);
  return (pick(4) << 30) | (0x18u << 24) | (imm19 << 5) | dst();
}
static uint32_t gen_simd_ldst(void) {
  const uint32_t v = pick(32);
  switch (pick(5)) {
  case 0: /* LDR/STR (SIMD&FP, unsigned offset) */
    return (pick(4) << 30) | (0x3Du << 24) | (pick(2) << 23) | (pick(2) << 22) | (pick(64) << 10) | (base_reg() << 5) | v;
  case 1: /* imm9: unscaled / post / pre (and the unallocated unprivileged form) */
    return (pick(4) << 30) | (0x3Cu << 24) | (pick(2) << 23) | (pick(2) << 22) | (pick(512) << 12) | (pick(4) << 10) |
           (base_reg() << 5) | v;
  case 2: { /* register offset */
    const uint32_t options[4] = {2, 3, 6, 7};
    return (pick(4) << 30) | (0x3Cu << 24) | (pick(2) << 23) | (pick(2) << 22) | (1u << 21) | ((24u + pick(4)) << 16) |
           (options[pick(4)] << 13) | (pick(2) << 12) | (2u << 10) | (base_reg() << 5) | v;
  }
  case 3: /* LDP/STP (SIMD&FP) */
    return (pick(4) << 30) | (0x2Cu << 24) | (pick(4) << 23) | (pick(2) << 22) | (pick(128) << 15) | (pick(32) << 10) |
           (base_reg() << 5) | v;
  default: /* LDR (literal, SIMD&FP) */
    return (pick(4) << 30) | (0x1Cu << 24) | ((pick(4) ? pick(256) : pick(1u << 19)) << 5) | v;
  }
}
/* LDXR/STXR/LDAXR/STLXR/LDAR/STLR (and the odd pair/undefined form). */
static uint32_t gen_exclusive(void) {
  const uint32_t o2 = pick(3) == 0, o1 = pick(4) == 0, o0 = o2 ? (pick(8) != 0) : pick(2);
  return (pick(4) << 30) | (0x08u << 24) | (o2 << 23) | (pick(2) << 22) | (o1 << 21) | (dst() << 16) | (o0 << 15) |
         ((o1 ? reg() : 31u) << 10) | (base_reg() << 5) | reg();
}

/* SIMD&FP data processing and structure loads/stores (direct calls). */
static uint32_t vreg(void) { return pick(32); }
static uint32_t ftype(void) { return pick(8) == 0 ? 3u : pick(2); } /* single/double, sometimes half/undefined */
/* The inline Advanced SIMD forms (jit_compile.c: c_simd_copy,
 * c_simd_misc_fp, c_simd_pairwise, c_simd_shift_long, vector compares,
 * fixed-point conversions), mostly on the registers holding ordinary
 * floats (v16-v27) so the fast arms run. */
static uint32_t fp_vreg(void) { return pick(4) ? 16u + pick(12) : vreg(); }
static uint32_t gen_simd_inline(void) {
  const uint32_t q = pick(4) ? 1u : 0u, u = pick(2);
  switch (pick(14)) {
  case 13: { /* ADDV, SMAXV/UMAXV, SMINV/UMINV (sometimes SADDLV/UADDLV, FMAXNMV: the helper) */
    static const uint32_t opcodes[5] = {0x1B, 0x0A, 0x1A, 0x03, 0x0C};
    return 0x0E300800u | (q << 30) | (u << 29) | (pick(4) << 22) | (opcodes[pick(4) ? pick(3) : 3u + pick(2)] << 12) |
           (vreg() << 5) | vreg();
  }
  case 12: /* SSHL/USHL (register), (S|U)ADDL/(S|U)SUBL(2), SQXTN(2)/UQXTN */
    switch (pick(3)) {
    case 0: /* mostly 32-bit lanes, the ones the JIT shifts itself; counts mostly from V28-V31 (random bits) */
      return 0x0E204400u | (q << 30) | (u << 29) | ((pick(4) ? 2u : pick(4)) << 22) |
             ((pick(4) ? 28u + pick(4) : vreg()) << 16) | (vreg() << 5) | vreg();
    case 1: return 0x0E200000u | (q << 30) | (u << 29) | (pick(4) << 22) | (vreg() << 16) | ((pick(2) * 2u) << 12) |
                   (vreg() << 5) | vreg();
    default: return 0x0E214800u | (q << 30) | (pick(4) == 0 ? u << 29 : 0) | (pick(4) << 22) | (vreg() << 5) | vreg();
    }
  case 0: /* copy: DUP/INS/SMOV/UMOV general, INS element, scalar DUP */
    if (pick(4) == 0) return 0x5E000400u | ((1u + pick(31)) << 16) | (fp_vreg() << 5) | vreg();
    static const uint32_t moves[4] = {1, 3, 5, 7}; /* DUP, INS, SMOV, UMOV (general) */
    return 0x0E000400u | (q << 30) | (pick(4) == 0 ? 1u << 29 : 0) | ((1u + pick(31)) << 16) |
           ((pick(4) ? moves[pick(4)] : pick(16)) << 11) |
           (pick(2) ? reg() << 5 : fp_vreg() << 5) | (pick(2) ? dst() : vreg());
  case 1: { /* FABS/FNEG, SCVTF/UCVTF, FCVTZS/FCVTZU, FCM* zero: vector */
    static const uint32_t forms[6][2] = {{0x0F, 1}, {0x1D, 0}, {0x1B, 1}, {0x0C, 1}, {0x0D, 1}, {0x0E, 1}};
    const uint32_t *f = forms[pick(6)];
    return 0x0E200800u | (q << 30) | (u << 29) | (f[1] << 23) | (pick(3) == 0 ? 1u << 22 : 0) | (f[0] << 12) |
           (fp_vreg() << 5) | vreg();
  }
  case 2: { /* SCVTF/UCVTF, FCVT{Z,N,M,A,P}S/U: scalar (vector form) */
    static const uint32_t forms[6] = {0x5E21D800u, 0x5EA1B800u, 0x5E21A800u, 0x5E21B800u, 0x5E21C800u, 0x5EA1A800u};
    return forms[pick(2) ? 0 : 1 + pick(5)] | (u << 29) | (pick(3) == 0 ? 1u << 22 : 0) | (fp_vreg() << 5) | vreg();
  }
  case 3: { /* FCMEQ/FCMGE/FCMGT/FACGE/FACGT (register) */
    static const uint32_t keys[5] = {0x04, 0x14, 0x1C, 0x15, 0x1D};
    const uint32_t key = keys[pick(5)];
    return 0x0E20C400u | (q << 30) | ((key >> 4) << 29) | (((key >> 3) & 1u) << 23) | (pick(3) == 0 ? 1u << 22 : 0) |
           (fp_vreg() << 16) | ((0x18u | (key & 7u)) << 11) | (fp_vreg() << 5) | vreg();
  }
  case 4: /* ADDP, SMAXP/UMAXP, SMINP/UMINP */
    return 0x0E200400u | (q << 30) | (u << 29) | (pick(4) << 22) | (vreg() << 16) | ((0x14u + pick(4)) << 11) |
           (vreg() << 5) | vreg();
  case 5: /* SSHLL/USHLL(2) */
    return 0x0F00A400u | (q << 30) | (u << 29) | ((1u + pick(15)) << 19) | (pick(8) << 16) | (vreg() << 5) | vreg();
  case 10: /* XTN(2), SHL (immediate), SHRN(2), SSHR/USHR/SSRA/USRA */
    switch (pick(4)) {
    case 3: {
      const uint32_t size = pick(4), immhb = (8u << size) + pick(8u << size);
      return 0x0F000400u | ((size == 3u ? 1u : q) << 30) | (u << 29) | (immhb << 16) | ((pick(2) ? 0x00u : 0x02u) << 11) |
             (vreg() << 5) | vreg();
    }
    case 0: return 0x0E212800u | (q << 30) | (pick(3) << 22) | (vreg() << 5) | vreg();
    case 1: {
      const uint32_t size = pick(4), immhb = (8u << size) + pick(8u << size);
      return 0x0F005400u | ((size == 3u ? 1u : q) << 30) | (immhb << 16) | (vreg() << 5) | vreg();
    }
    default: {
      const uint32_t size = pick(3), immhb = (16u << size) - 1u - pick(8u << size);
      return 0x0F008400u | (q << 30) | (immhb << 16) | (vreg() << 5) | vreg();
    }
    }
  case 9: /* FMUL (by element, scalar), single and double */
    if (pick(2)) return 0x5F809000u | ((pick(4) & 1u) << 21) | (pick(2) << 11) | (fp_vreg() << 16) | (fp_vreg() << 5) | vreg();
    return 0x5FC09000u | (pick(2) << 11) | (fp_vreg() << 16) | (fp_vreg() << 5) | vreg();
  case 8: /* FADDP (vector), single and double */
    return 0x2E20D400u | (q << 30) | (pick(3) == 0 && q ? 1u << 22 : 0) | (fp_vreg() << 16) | (fp_vreg() << 5) | vreg();
  case 7: /* TBL/TBX, one to four table registers (wrapping past V31) */
    return 0x0E000000u | (q << 30) | (vreg() << 16) | (pick(4) << 13) | (pick(2) << 12) | (vreg() << 5) | vreg();
  case 6: /* SCVTF/UCVTF (fixed point) */
    return (pick(2) << 31) | 0x1E020000u | (pick(2) << 22) | (pick(2) << 16) | ((64u - 1u - pick(64)) << 10) |
           (reg() << 5) | vreg();
  default: /* FCVTZS/FCVTZU (fixed point) */
    return (pick(2) << 31) | 0x1E180000u | (pick(2) << 22) | (pick(2) << 16) | ((64u - 1u - pick(64)) << 10) |
           (fp_vreg() << 5) | dst();
  }
}

static uint32_t gen_simd_fp(void) {
  switch (pick(24)) {
  case 17: case 18: case 19: case 20: case 21: case 22: case 23: return gen_simd_inline();
  case 0: return 0x1E200800u | (ftype() << 22) | (vreg() << 16) | (pick(9) << 12) | (vreg() << 5) | vreg(); /* 2-source */
  case 1: return 0x1E204000u | (ftype() << 22) | (pick(16) << 15) | (vreg() << 5) | vreg();               /* 1-source */
  case 2: return 0x1F000000u | (ftype() << 22) | (pick(2) << 21) | (vreg() << 16) | (pick(2) << 15) | (vreg() << 10) |
                 (vreg() << 5) | vreg();                                                                    /* FMADD & co. */
  case 3: return 0x1E202000u | (ftype() << 22) | (vreg() << 16) | (vreg() << 5) | (pick(4) << 3);         /* FCMP(E) */
  case 4: return 0x1E200400u | (ftype() << 22) | (vreg() << 16) | (pick(16) << 12) | (vreg() << 5) | (pick(2) << 4) |
                 pick(16);                                                                                  /* FCCMP(E) */
  case 5: return 0x1E200C00u | (ftype() << 22) | (vreg() << 16) | (pick(16) << 12) | (vreg() << 5) | vreg(); /* FCSEL */
  case 6: { /* FMOV/SCVTF/UCVTF/FCVT*S/U (general) */
    static const uint32_t opcodes[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    return (pick(2) << 31) | 0x1E200000u | (ftype() << 22) | (pick(4) << 19) | (opcodes[pick(8)] << 16) | (reg() << 5) |
           dst();
  }
  case 7: return 0x1E201000u | (ftype() << 22) | (pick(256) << 13) | vreg(); /* FMOV (immediate) */
  case 8: return 0x0E200400u | (pick(2) << 30) | (pick(2) << 29) | (pick(4) << 22) | (vreg() << 16) | (pick(32) << 11) |
                 (vreg() << 5) | vreg();                                                    /* three same */
  case 9: return 0x0E201800u | (pick(2) << 30) | (pick(2) << 29) | (pick(4) << 22) | (pick(32) << 12) | (vreg() << 5) |
                 vreg();                                                                    /* two-reg misc */
  case 10: { /* copy: DUP/INS/SMOV/UMOV, general and element */
    const uint32_t general = pick(2);
    return 0x0E000400u | (pick(2) << 30) | ((general ? 0u : pick(2)) << 29) | ((1u + pick(31)) << 16) |
           ((general ? (pick(4) * 2u + 1u) : pick(16)) << 11) | ((general ? reg() : vreg()) << 5) |
           (general ? dst() : vreg());
  }
  case 11: return 0x1E220000u | (pick(2) << 31) | (pick(2) << 22) | (pick(2) << 16) | (64u - 1u - pick(32)) << 10 |
                  (reg() << 5) | vreg();                                                    /* SCVTF (fixed) */
  case 12: /* LD1/ST1 (multiple structures), offset or post-index; single structures and LD1R */
    if (pick(2)) {
      const uint32_t post = pick(2);
      return 0x0D000000u | (pick(2) << 30) | (post << 23) | (pick(2) << 22) | (pick(4) == 0 ? 1u << 21 : 0) |
             ((post ? (pick(2) ? 31u : 24u + pick(4)) : 0u) << 16) | (pick(8) << 13) | (pick(2) << 12) |
             (pick(4) << 10) | (base_reg() << 5) | vreg();
    }
    {
      const uint32_t post = pick(2); /* offset forms need Rm = 0 */
      return 0x0C000000u | (pick(2) << 30) | (post << 23) | (pick(2) << 22) |
             ((post ? (pick(2) ? 31u : 24u + pick(4)) : 0u) << 16) | (pick(16) << 12) | (pick(4) << 10) |
             (base_reg() << 5) | vreg();
    }
  case 13: { /* vector FP three same (FADD/FSUB/FMUL/FDIV/FMLA/FMLS & co.) and by element */
    const uint32_t v_rd = 16u + pick(16), v_rn = 16u + pick(16), v_rm = 16u + pick(16);
    if (pick(2)) {
      return 0x0E20C400u | (pick(4) ? 1u << 30 : 0) | (pick(2) << 29) | (pick(2) << 23) | (pick(3) == 0 ? 1u << 22 : 0) |
             (v_rm << 16) | ((0x18u + pick(8)) << 11) | (v_rn << 5) | v_rd;
    }
    static const uint32_t ops[3] = {0x1, 0x5, 0x9};
    return 0x0F800000u | (pick(4) ? 1u << 30 : 0) | (pick(8) == 0 ? 1u << 29 : 0) | (pick(3) == 0 ? 1u << 22 : 0) |
           (pick(2) << 21) | (v_rm << 16) | (ops[pick(3)] << 12) | (pick(2) << 11) | (v_rn << 5) | v_rd;
  }
  case 14: { /* EXT, UZP/TRN/ZIP, modified immediate */
    switch (pick(3)) {
    case 0: return 0x2E000000u | (pick(2) << 30) | (pick(8) == 0 ? pick(4) << 22 : 0) | (vreg() << 16) |
                   (pick(16) << 11) | (vreg() << 5) | vreg();
    case 1: return 0x0E000800u | (pick(2) << 30) | (pick(4) << 22) | (vreg() << 16) | (pick(8) << 12) | (vreg() << 5) |
                   vreg();
    default: return 0x0F000400u | (pick(2) << 30) | (pick(2) << 29) | (pick(8) << 16) | (pick(16) << 12) |
                    (pick(8) == 0 ? 1u << 11 : 0) | (pick(32) << 5) | vreg();
    }
  }
  default: /* scalar/vector by element, shifts, pairwise: anything in the space */
    return 0x0E000000u | ((uint32_t)rnd() & 0xF0FFFFFFu & ~(1u << 31)) | (pick(2) << 28);
  }
}

/* Flag setters and readers, for the setter-then-reader idiom (lazy flags). */
/* Scalar FP arithmetic among other writers of the same few V registers
 * (loads, FMOV from a general register, vector ops, lane inserts, MOVI)
 * and short forward branches: the JIT's cached scalars (fp_cache) must
 * be forgotten wherever the state's copy changes or paths join. */
static uint32_t cache_vreg(void) { return 16u + pick(4); }

/* This stream stores between a load-exclusive and its store-exclusive:
 * the parallel mode's compare sees that, the serial monitor does not, so
 * the reference must run in the mode the JIT does. */
static bool g_stores_between;

/* A fused operation (FMADD & co., FMLA and FMLS as vectors and by element,
 * FRECPS, FRSQRTS) on operands made for the edges its fast arm guards:
 * v18 + v16 * v17 with FPSR = IXC and FPCR 0 or FZ, then MRS FPSR. With
 * u = 1 + k ulp, u * u = 1 + 2k ulp + (k ulp)^2: an addend of
 * -(1 + 2k ulp) leaves the last term alone, which is normal, subnormal or
 * rounds to zero as the exponent says. Returns the words written (17). */
static uint32_t fused_edge(uint32_t *code) {
  const bool dbl = pick(2);
  const uint32_t k = 1u + pick(7), bias = dbl ? 1023u : 127u, kind = pick(6);
  /* 2 * e + 2 * mantissa bits crosses the least normal and least subnormal exponents */
  const uint32_t half = dbl ? 455u + pick(40) : 35u + pick(25);
  uint32_t e[3] = {bias - half, bias - half, bias - 2u * half}, low[3] = {k, k, 2u * k};
  uint32_t sign[3] = {0, 0, 1};
  switch (kind) {
  case 1: /* no addend: the product itself is tiny or zero */
    e[0] = e[1] = bias - (dbl ? 505u + pick(40) : 58u + pick(22));
    e[2] = low[2] = 0;
    break;
  case 2: /* a subnormal operand or addend beside ordinary ones */
    e[0] = e[1] = e[2] = bias;
    e[pick(3)] = 0;
    break;
  case 3: /* the least normal number, less a little: rounds back up to it, or not */
    e[0] = e[1] = bias - (dbl ? 520u + pick(25) : 65u + pick(15));
    e[2] = 1;
    low[2] = 0;
    sign[2] = 0;
    sign[0] = 1;
    break;
  case 4: /* towards overflow */
    e[0] = e[1] = bias + (dbl ? 509u + pick(4) : 61u + pick(4));
    e[2] = 2u * bias - pick(3);
    break;
  case 5: /* zeros, exact cancellation */
    e[0] = e[1] = e[2] = bias;
    low[0] = low[1] = low[2] = 0;
    if (pick(2)) e[pick(3)] = 0;
    break;
  default: break;
  }
  if (pick(4) == 0) sign[pick(3)] ^= 1u;
  uint32_t n = 0;
  code[n++] = 0xD2A00009u | ((pick(2) ? 0x100u : 0u) << 5); /* movz x9: FPCR = FZ or 0 */
  code[n++] = 0xD51B4409u;
  code[n++] = 0xD280020Bu; /* movz x11: FPSR = IXC */
  code[n++] = 0xD51B442Bu;
  for (uint32_t r = 0; r < 3u; r++) { /* x10 = the value; v16 + r = it in every lane */
    const uint32_t top = (sign[r] << 15) | (e[r] << (dbl ? 4 : 7));
    code[n++] = (dbl ? 0xD2E0000Au : 0x52A0000Au) | (top << 5);
    code[n++] = (dbl ? 0xF280000Au : 0x7280000Au) | (low[r] << 5);
    code[n++] = (dbl ? 0x4E080D50u : 0x4E040D50u) + r; /* dup v.2d, x10; v.4s, w10 */
  }
  const uint32_t size = dbl ? 1u << 22 : 0u, regs = (17u << 16) | (16u << 5);
  switch (pick(5)) {
  case 0: code[n++] = 0x4E20CC00u | size | (pick(2) << 23) | regs | 18u; break;              /* fmla, fmls v18, v16, v17 */
  case 1: code[n++] = 0x4F801000u | size | (pick(2) << 14) | (pick(2) << 11) | regs | 18u; break; /* ... by element */
  case 2: code[n++] = 0x5F801000u | size | (pick(2) << 14) | (pick(2) << 11) | regs | 18u; break; /* ... scalar */
  case 3: code[n++] = (pick(2) ? 0x4E20FC00u : 0x5E20FC00u) | size | (pick(2) << 23) | regs | 18u; break; /* frecps, frsqrts */
  default: code[n++] = 0x1F000000u | size | (pick(2) << 21) | (pick(2) << 15) | (18u << 10) | regs | 19u; break; /* fmadd & co. */
  }
  code[n++] = 0xD53B442Bu; /* mrs x11, fpsr */
  for (; n < 17u; n++) code[n] = 0xD503201Fu;
  return n;
}
static uint32_t gen_fp_cache_mix(void) {
  const uint32_t type = pick(2) << 22, d = cache_vreg(), n = cache_vreg(), m = cache_vreg();
  static const uint32_t arith[5] = {0u, 1u, 2u, 3u, 8u}; /* FMUL FDIV FADD FSUB FNMUL */
  switch (pick(19)) {
  case 18: return 0x0EA1D800u | (pick(2) << 30) | (pick(2) << 29) | (pick(4) == 0 ? 1u << 22 : 0) | (n << 5) | d; /* FRECPE/FRSQRTE (vector) */
  case 17: return 0x2EA1F800u | (pick(2) << 30) | type | (n << 5) | d;                  /* FSQRT (vector): .2S/.4S/.2D (.1D: reserved) */
  case 15: return 0x4EA04400u | (pick(2) << 29) | ((28u + pick(4)) << 16) | (n << 5) | d; /* SSHL/USHL v.4s, counts from V28-V31 */
  case 10: return 0x1F000000u | type | (pick(2) << 21) | (m << 16) | (pick(2) << 15) | (cache_vreg() << 10) | (n << 5) | d; /* FMADD family */
  case 11: return 0x1E204800u | type | (m << 16) | (pick(4) << 12) | (n << 5) | d;      /* FMAX/FMIN/FMAXNM/FMINNM */
  case 12: { /* FCVT d, s / s, d / s, h */
    static const uint32_t fcvt[3] = {0x1E22C000u, 0x1E624000u, 0x1EE24000u};
    return fcvt[pick(3)] | (n << 5) | d;
  }
  case 13: return (pick(2) ? 0x1E220000u : 0x9E620000u) | type | (reg() << 5) | d;      /* SCVTF from w / x */
  case 14: return pick(2) ? 0x1E244000u | type | (pick(8) << 15) | (n << 5) | d        /* FRINT* */
                          : 0x1E200400u | type | (m << 16) | (pick(16) << 12) | (n << 5) | (pick(2) << 4) | pick(16); /* FCCMP(E) */
  case 0: case 1: case 2: return 0x1E200800u | type | (m << 16) | (arith[pick(5)] << 12) | (n << 5) | d;
  case 3: return 0x1E21C000u | type | (n << 5) | d;                                       /* FSQRT */
  case 4: return (pick(2) ? 0xBD400000u : 0xFD400000u) | (pick(16) << 10) | (base_reg() << 5) | d; /* LDR s/d */
  case 5: return pick(2) ? 0x1E270000u | (reg() << 5) | d : 0x9E670000u | (reg() << 5) | d;  /* FMOV s, w / d, x */
  case 6: return 0x4E20D400u | (m << 16) | (n << 5) | d;                                  /* FADD v.4s */
  case 7: return 0x4E001C00u | ((((pick(4)) << 3) | 4u) << 16) | (reg() << 5) | d;          /* INS v.s[i], w */
  case 8: return 0x2F00E400u | d;                                                         /* MOVI d, #0 */
  case 9: return 0x1E202000u | type | (m << 16) | (n << 5) | (pick(4) << 3);              /* FCMP(E): NaN/inf lanes in V16-V19 */
  case 16: { /* FCVT{N,M,A,P,Z}{S,U} (scalar, vector form): ties and huge values in V16-V19 */
    static const uint32_t forms[5] = {0x5E21A800u, 0x5E21B800u, 0x5E21C800u, 0x5EA1A800u, 0x5EA1B800u};
    return forms[pick(5)] | (pick(2) << 29) | type | (n << 5) | d;
  }
  default: return 0x54000040u | pick(14);                                                 /* B.cond +2 */
  }
}
static uint32_t gen_flag_setter(void) {
  if (pick(4) == 0) { /* SUBS/ADDS rd, rn, rn: equal operands */
    const uint32_t r = reg();
    return (pick(2) << 31) | (pick(2) << 30) | (1u << 29) | (0x0Bu << 24) | (r << 16) | (r << 5) | dst();
  }
  switch (pick(4)) {
  case 0: return (gen_add_sub_imm() | (1u << 29));                      /* ADDS/SUBS imm */
  case 1: return (gen_add_sub_shifted() | (1u << 29)) & ~(3u << 22);    /* ADDS/SUBS reg, LSL */
  case 2: return gen_logical_shifted() | (3u << 29);                     /* ANDS/BICS */
  default: return (gen_add_sub_extended() | (1u << 29)) & ~(3u << 22);  /* ADDS/SUBS ext */
  }
}
static uint32_t gen_flag_reader(void) {
  switch (pick(6)) {
  case 0: case 1: return (0x54u << 24) | (((uint32_t)small_branch() & 0x7FFFFu) << 5) | pick(16); /* B.cond */
  case 2: return gen_cond_select() & ~(1u << 29);
  case 3: return gen_cond_compare() | (1u << 29);
  case 4: return gen_add_sub_carry();
  default: return 0xD53B4200u | dst(); /* MRS xN, NZCV */
  }
}

static uint32_t gen(void) {
  switch (pick(27)) {
  case 0: return gen_add_sub_imm();
  case 1: return gen_logical_imm();
  case 2: return gen_move_wide();
  case 3: return gen_bitfield();
  case 4: return gen_adr();
  case 5: return gen_add_sub_shifted();
  case 6: return gen_logical_shifted();
  case 7: return gen_cond_select();
  case 8: return gen_madd();
  case 9: case 10: return gen_branch();
  case 11: case 12: return gen_load_store_unsigned();
  case 13: return gen_load_store_single();
  case 14: return gen_pair();
  case 15: return gen_extract();
  case 16: return gen_add_sub_extended();
  case 17: return gen_add_sub_carry();
  case 18: return gen_cond_compare();
  case 19: return gen_dp_two_source();
  case 20: return gen_dp_one_source();
  case 21: return pick(2) ? gen_system() : gen_literal();
  case 22: return pick(2) ? gen_simd_ldst() : gen_exclusive();
  case 23: case 24: case 25: return gen_simd_fp();
  default: return (uint32_t)rnd(); /* anything: the interpreter fallback, often undefined */
  }
}

/* ------------------------------------------------------------------ */
/* One case.                                                           */
/* ------------------------------------------------------------------ */

typedef struct Snapshot {
  uint64_t x[31];
  uint64_t sp, pc;
  uint32_t pstate;
  CPU_Vector_Register v[CPU_VECTOR_REGISTER_COUNT];
  uint64_t tpidr;
  uint32_t fpsr;
  CPU_ExitReason exit;
  uint64_t fault;
  uint64_t cycles;
} Snapshot;

static uint32_t g_fpcr, g_fpsr;
static CPU_Vector_Register g_v_init[CPU_VECTOR_REGISTER_COUNT];

static void set_state(const CPU_Backend *cpu, CPU_State *s, const uint64_t *x, uint64_t sp, uint32_t nzcv) {
  for (uint8_t i = 0; i < 31; i++) cpu->set_reg(s, i, x[i]);
  for (uint8_t i = 0; i < CPU_VECTOR_REGISTER_COUNT; i++) {
    CPU_Vector_Register v = {x[i % 31] * 3u, x[(i + 7) % 31]};
    const int64_t small = (int64_t)(x[i % 31] & 0xFFFF) - 32768;
    if (i < 8) { /* ordinary doubles: the FP fast paths */
      double d = (i & 1) ? (double)small : (double)small / 3.0;
      if (((x[i] >> 40) & 3u) == 0) d = (i & 2) ? -0.0 : 0.0;
      if (((x[i] >> 42) & 7u) == 1) d *= 1e-160;
      if (((x[i] >> 42) & 7u) == 2) d *= 1e-310; /* subnormal */
      if (((x[i] >> 42) & 7u) == 6) d = (double)(int64_t)d + (d < 0 ? -0.5 : 0.5); /* ties */
      memcpy(&v.lo, &d, sizeof(d));
    } else if (i < 16) { /* ordinary singles */
      float f = (i & 1) ? (float)small : (float)small / 7.0f;
      if (((x[i] >> 40) & 3u) == 0) f = 0.0f;
      if (((x[i] >> 42) & 7u) == 1) f *= 1e-22f;
      uint32_t bits32;
      memcpy(&bits32, &f, sizeof(bits32));
      v.lo = bits32;
    } else if (i < 24) { /* vectors of four ordinary singles */
      uint32_t lanes[4];
      for (uint32_t k = 0; k < 4u; k++) {
        float f = (float)((int64_t)((x[(i + k) % 31] >> (k * 8u)) & 0xFFF) - 2048) / (float)(k + 3u);
        if (((x[(i + k) % 31] >> 40) & 3u) == 0) f = (k & 1u) ? -0.0f : 0.0f; /* exact zeros: x*0, 0/x */
        if (((x[(i + k) % 31] >> 42) & 7u) == 1) f *= 1e-22f;               /* tiny: products underflow */
        if (((x[(i + k) % 31] >> 42) & 7u) == 2) f *= 1e-40f;               /* subnormal */
        if (((x[(i + k) % 31] >> 42) & 7u) == 3) f *= 4194304.0f;           /* large: 2^31..2^32 conversions */
        if (((x[(i + k) % 31] >> 42) & 7u) == 5) f *= 1e36f;                /* huge: products overflow */
        if (((x[(i + k) % 31] >> 42) & 7u) == 6) f = (float)(int32_t)f + (f < 0 ? -0.5f : 0.5f); /* ties: FRINTA, FCVTA* */
        memcpy(&lanes[k], &f, sizeof(lanes[k]));
        if (((x[(i + k) % 31] >> 42) & 7u) == 4) { /* NaN (quiet or signalling, any payload) or infinity */
          const uint32_t payload = (uint32_t)(x[(i + k + 1) % 31] >> 9) & 0x7FFFFFu;
          lanes[k] = (lanes[k] & 0x80000000u) | 0x7F800000u | (((x[(i + k) % 31] >> 45) & 3u) ? (payload | 1u) : 0u);
        }
      }
      v.lo = lanes[0] | ((uint64_t)lanes[1] << 32);
      v.hi = lanes[2] | ((uint64_t)lanes[3] << 32);
    } else if (i < 28) { /* vectors of two ordinary doubles */
      const double d0 = (double)small / 9.0, d1 = (double)((int64_t)(x[i - 1] & 0xFFF) - 2048);
      memcpy(&v.lo, &d0, sizeof(d0));
      memcpy(&v.hi, &d1, sizeof(d1));
    }
    cpu->set_vector_reg(s, i, v);
    g_v_init[i] = v;
  }
  cpu->set_sp(s, sp);
  cpu->set_pstate(s, nzcv);
  cpu->set_sys_reg(s, CPU_SYSREG_TPIDR_EL0, 0x1234);
  cpu->set_sys_reg(s, CPU_SYSREG_FPCR, g_fpcr);
  cpu->set_sys_reg(s, CPU_SYSREG_FPSR, g_fpsr);
  cpu->set_sys_reg(s, CPU_SYSREG_CNTVCT_EL0, 0);
  cpu->set_pc(s, CODE_GVA);
}

static Snapshot snapshot(const CPU_Backend *cpu, CPU_State *s, CPU_ExitReason exit, uint64_t cycles) {
  Snapshot snap;
  memset(&snap, 0, sizeof(snap));
  for (uint8_t i = 0; i < 31; i++) snap.x[i] = cpu->get_reg(s, i);
  for (uint8_t i = 0; i < CPU_VECTOR_REGISTER_COUNT; i++) snap.v[i] = cpu->get_vector_reg(s, i);
  snap.sp = cpu->get_sp(s);
  snap.pc = cpu->get_pc(s);
  snap.pstate = cpu->get_pstate(s);
  snap.tpidr = cpu->get_sys_reg(s, CPU_SYSREG_TPIDR_EL0);
  snap.fpsr = (uint32_t)cpu->get_sys_reg(s, CPU_SYSREG_FPSR);
  snap.exit = exit;
  snap.fault = exit == CPU_EXIT_FAULT ? cpu->get_fault_address(s) : 0;
  snap.cycles = cycles;
  return snap;
}

/* The data pages are mapped in reverse (main below): the offset in
 * g_data_init of the byte at DATA_GVA + `offset`. */
static uint32_t data_init_offset(uint32_t offset) {
  const uint32_t page = offset / VMM_PAGE_SIZE;
  return (DATA_BYTES / VMM_PAGE_SIZE - 1u - page) * VMM_PAGE_SIZE + offset % VMM_PAGE_SIZE;
}

static void run_case(uint32_t iteration) {
  /* Code: the stream, then SVCs to the end of the page (R-X: cacheable). */
  static uint32_t code[VMM_PAGE_SIZE / 4];
  for (uint32_t i = 0; i < VMM_PAGE_SIZE / 4; i++) code[i] = SVC_ZERO;
  const uint32_t length = 1u + pick(STREAM_MAX);
  /* A virtual call at the region's entry: ldr x8, [x29]; ldr x8, [x8, #8];
   * blr x8, x29 an object whose vtable slot (below) holds a small callee,
   * a large one or garbage; later runs may have x29 changed. Half of them
   * come after a branch to the next instruction: in a block of their own. */
  const bool vcall = length > 5u && pick(4) == 0, vcall_later = pick(2);
  g_stores_between = false;
  for (uint32_t i = 0; i < length; i++) {
    if (vcall && i == 0) {
      if (vcall_later) code[i++] = 0x14000001u; /* b +1 */
      code[i++] = 0xF94003A8u; /* ldr x8, [x29] */
      code[i++] = 0xF9400508u; /* ldr x8, [x8, #8] */
      code[i] = 0xD63F0100u;   /* blr x8 */
      continue;
    }
    if (i + 2u < length && pick(24) == 0) { /* overwrite the GOT slot, then call the stub: a stale prediction */
      const uint64_t delta = ((DATA_GVA >> 12) - ((CODE_GVA + 4u * i) >> 12)) & 0x1FFFFFu;
      code[i] = 0x90000010u | (uint32_t)((delta & 3u) << 29) | (uint32_t)((delta >> 2) << 5); /* adrp x16, DATA */
      code[i + 1u] = 0xF9000600u | (pick(2) ? 1u : 2u); /* str x1|x2, [x16, #8] */
      code[i + 2u] = (0x25u << 26) | (uint32_t)(((CODE2_GVA + 32u - (CODE_GVA + 4u * (i + 2u))) >> 2) & 0x3FFFFFFu);
      i += 2u;
      continue;
    }
    if (pick(8) == 0) { /* a run of cached-scalar traffic */
      for (const uint32_t end = i + 4u + pick(12); i < length && i < end; i++) code[i] = gen_fp_cache_mix();
      i--;
      continue;
    }
    if (i + 13u < length && pick(48) == 0) { /* vector FP with IOC, UFC and IXC recorded: NaN lanes, overflow */
      static const uint32_t nans[13] = {
          0xD280032Bu, 0xD51B442Bu, /* FPSR = IOC | UFC | IXC */
          0x52800029u, 0x72AFF409u, 0x4E040D34u, /* v20 = 4 x 0x7FA00001 (signalling) */
          0x5280004Au, 0x72AFF00Au, 0x4E040D55u, /* v21 = 4 x 0x7F800002 (signalling) */
          0x4E35D696u, 0x6E35DE97u,              /* fadd v22, fmul v23 = v20 op v21: n's NaN, quieted */
          0x52AFE00Cu, 0x4E040D98u, 0x6E38DF19u, /* v24 = 4 x 1.7e38; fmul v25 = v24 * v24 overflows (OFC) */
      };
      for (uint32_t k = 0; k < 13u; k++) code[i++] = nans[k];
      i--;
      continue;
    }
    if (i + 20u < length && pick(48) == 0) { /* the same under FZ: NaN lanes beside numbers, or beside a subnormal (flushed) */
      const uint32_t fz_nans[20] = {
          0xD2A02009u, 0xD51B4409u,                                            /* FPCR = FZ */
          pick(2) ? 0xD280132Bu : 0xD280032Bu, 0xD51B442Bu,                    /* FPSR = IOC | UFC | IXC, and IDC or not */
          0x4F03F61Cu,                                                         /* fmov v28.4s, #1.0 */
          0x52800029u, 0x72A00009u | ((pick(2) ? 0x7FA0u : 0xFFC0u) << 5), 0x4E0C1D3Cu, /* v28.s[1] = a NaN, signalling or quiet */
          0x5280006Au, 0x72A0000Au | ((pick(3) == 0 ? 0x8000u : 0x3F80u) << 5), 0x4E141D5Cu, /* v28.s[2] = -subnormal or 1 + ulps */
          0x52AFE00Cu, 0x4E040D9Du,                                            /* v29 = 4 x 1.7e38: a subnormal not flushed gives a normal product */
          pick(2) ? 0x52A3900Cu : 0x52A7F00Cu, 0x4E1C1D9Cu,                    /* v28.s[3] = 2^-70, whose square is subnormal, or 1 */
          0x6E3DDF9Eu, 0x4E3CD7BFu, 0x4EBCD7BBu,                               /* fmul v30 = v28 * v29; fadd v31, fsub v27 = v29, v28 */
          0x6E3CDF9Au,                                                         /* fmul v26 = v28 * v28 */
          0xD53B442Bu,                                                         /* mrs x11, fpsr */
      };
      for (uint32_t k = 0; k < 20u; k++) code[i++] = fz_nans[k];
      i--;
      continue;
    }
    if (i + 15u < length && pick(48) == 0) { /* FMLA/FMLS (scalar, by element) and FRECPS/FRSQRTS (vector): four different lanes */
      const bool inf = pick(8) == 0;
      const uint32_t element = (pick(2) << 21) | (pick(2) << 11), fused = pick(2) << 14;
      const uint32_t step[15] = {
          0xD2A00009u | ((pick(2) ? 0x100u : 0u) << 5), 0xD51B4409u,           /* FPCR = FZ or 0 */
          0xD280020Bu, 0xD51B442Bu,                                            /* FPSR = IXC */
          0x52800009u | (inf ? 0 : pick(0x10000u) << 5), 0x72A00009u | ((inf ? 0x7F80u : 0x3F00u + pick(0x200u)) << 5),
          0x5280000Au | (pick(0x10000u) << 5), 0x72A0000Au | ((inf ? 0 : 0x3F00u + pick(0x200u)) << 5),
          0x4E040D3Cu, 0x4E0C1D5Cu,                                            /* v28 = 4 x w9, then v28.s[1] = w10 */
          0x4E141D5Du,                                                         /* v29.s[2] = w10: the other lanes are whatever was there */
          0x4E3CFF9Eu, 0x4EBCFF9Fu,                                            /* frecps v30.4s, frsqrts v31.4s = v28, v28 */
          0x5F9C139Bu | element | fused,                                       /* fmla|fmls s27, s28, v28.s[index] */
          0x5F9D139Au | element | fused,                                       /* fmla|fmls s26, s28, v29.s[index] */
      };
      for (uint32_t k = 0; k < 15u; k++) code[i++] = step[k];
      code[i] = 0xD53B442Bu; /* mrs x11, fpsr */
      continue;
    }
    if (i + 7u < length && pick(48) == 0) { /* FCMGT on quiet NaNs with IOC clear: it raises IOC */
      static const uint32_t cmp[7] = {
          0xD280020Bu, 0xD51B442Bu,              /* FPSR = IXC */
          0x52800029u, 0x72AFF809u, 0x4E040D3Cu, /* v28 = 4 x 0x7FC00001 (quiet) */
          0x6EBCE79Du,                           /* fcmgt v29.4s, v28.4s, v28.4s */
          0xD53B442Bu,                           /* mrs x11, fpsr: IOC, whatever later code raises */
      };
      for (uint32_t k = 0; k < 7u; k++) code[i++] = cmp[k];
      i--;
      continue;
    }
    if (i + 8u < length && pick(48) == 0) { /* FCVTZS: quiet NaNs with IOC clear (IOC), or subnormals under FZ (IDC) */
      const bool fz = pick(2);
      const uint32_t cvt[8] = {
          fz ? 0xD2A02009u : 0xD503201Fu, fz ? 0xD51B4409u : 0xD503201Fu, /* FPCR = FZ, or NOPs */
          0xD280020Bu, 0xD51B442Bu,                                        /* FPSR = IXC */
          fz ? 0x52800029u : 0x72AFF809u, 0x4E040D3Cu,                     /* v28 = 4 x 0x00000001, or 0x7FC0xxxx */
          0x4EA1BB9Du,                                                     /* fcvtzs v29.4s, v28.4s */
          0xD53B442Bu,                                                     /* mrs x11, fpsr */
      };
      for (uint32_t k = 0; k < 8u; k++) code[i++] = cvt[k];
      i--;
      continue;
    }
    if (i + 10u < length && pick(48) == 0) { /* FZ: negative subnormals flushed to -0 (IDC set), or raising IDC */
      const uint32_t fz[10] = {
          0xD2A02009u, 0xD51B4409u,                        /* FPCR = FZ */
          pick(2) ? 0xD280120Bu : 0xD280020Bu, 0xD51B442Bu, /* FPSR = IXC | IDC, or IXC */
          0x52800029u, 0x72B00009u, 0x4E040D3Cu,           /* v28 = 4 x 0x80000001 */
          0x4F03F61Du,                                     /* fmov v29.4s, #1.0 */
          0x6E3DDF9Eu,                                     /* fmul v30.4s, v28.4s, v29.4s: -0 */
          0x4E3DCF9Fu,                                     /* fmla v31.4s, v28.4s, v29.4s */
      };
      for (uint32_t k = 0; k < 10u; k++) code[i++] = fz[k];
      code[i] = 0xD53B442Bu; /* mrs x11, fpsr */
      continue;
    }
    if (i + 12u < length && pick(48) == 0) { /* FRSQRTE/FRECPE of normal numbers (the estimate table), +-, every exponent */
      const uint32_t hi1 = (pick(4) == 0 ? 1u << 15 : 0) | (0x80u + pick(0x7E80u)), hi2 = 0x80u + pick(0x7F00u);
      const uint32_t est[12] = {
          0x52800009u | (pick(0x10000u) << 5), 0x72A00009u | (hi1 << 5), /* w9, w10: normal bit patterns */
          0x5280000Au | (pick(0x10000u) << 5), 0x72A0000Au | (hi2 << 5),
          0x4E040D3Cu, 0x4E0C1D5Cu,                                      /* v28 = 4 x w9, then v28.s[1] = w10 */
          0x6EA1DB9Du, 0x4EA1DB9Eu,                                      /* frsqrte v29.4s, frecpe v30.4s = v28 */
          0x2EA1DB9Fu, 0x0EA1DB9Bu,                                      /* frsqrte v31.2s, frecpe v27.2s */
          0x7EA1DB9Au, 0x5EA1DB99u,                                      /* frsqrte s26, frecpe s25 = s28 */
      };
      for (uint32_t k = 0; k < 12u; k++) code[i++] = est[k];
      i--;
      continue;
    }
    if (i + 11u < length && pick(48) == 0) { /* FABD with IXC (or IOC, UFC and IXC) recorded: |n - m|, NaN lanes too */
      const bool nan = pick(2);
      const uint32_t abd[11] = {
          nan ? 0xD280032Bu : 0xD280020Bu, 0xD51B442Bu,                  /* FPSR = IOC | UFC | IXC, or IXC */
          0x52800009u | (pick(0x10000u) << 5), 0x72A00009u | ((0x3000u + pick(0x2000u)) << 5), /* w9: about 1 */
          0x4E040D3Cu,                                                   /* v28 = 4 x w9 */
          0x5280002Au, nan ? 0x72BFF80Au : 0x72A7F00Au, 0x4E0C1D5Cu,    /* v28.s[1] = -quiet NaN, or 1 + 2^-23 */
          0x4F03F61Du,                                                   /* fmov v29.4s, #1.0 */
          0x6EBDD79Eu, 0x2EBCD7BFu,                                      /* fabd v30.4s = v28, v29; fabd v31.2s = v29, v28 */
      };
      for (uint32_t k = 0; k < 11u; k++) code[i++] = abd[k];
      i--;
      continue;
    }
    if (i + 15u < length && pick(48) == 0) { /* SQXTUN (QC), SHLL, (S|U)ADDW/SUBW on mixed lanes */
      const uint32_t mix[15] = {
          0xD51B443Fu,                                                       /* FPSR = 0 */
          0x52800009u | (pick(0x10000u) << 5), 0x72A00009u | (pick(0x10000u) << 5), /* w9: any */
          0x5280000Au | (pick(0x10000u) << 5), pick(2) ? 0x72A0000Au : 0x72A0000Au | (pick(0x10000u) << 5), /* w10: small or any */
          0x4E040D3Cu, 0x4E0C1D5Cu,                                          /* v28 = 4 x w9, then v28.s[1] = w10 */
          0x2E612B9Du, 0x6E612B9Du, 0x2E212B9Eu,                             /* sqxtun v29.4h, sqxtun2 v29.8h, sqxtun v30.8b */
          0x2E613B9Fu, 0x6EA13B9Bu,                                          /* shll v31.4s, shll2 v27.2d */
          0x2E7C13BAu, 0x4E3C33B9u,                                          /* uaddw v26.4s; ssubw v25.8h */
          0xD53B442Bu,                                                       /* mrs x11, fpsr: QC */
      };
      for (uint32_t k = 0; k < 15u; k++) code[i++] = mix[k];
      i--;
      continue;
    }
    if (i + 10u < length && pick(48) == 0) { /* FRECPS/FRSQRTS (scalar) near 1 with IXC recorded, or inf * 0 */
      const bool inf = pick(8) == 0;
      const uint32_t step[10] = {
          0xD280020Bu, 0xD51B442Bu,                                                     /* FPSR = IXC */
          0x52800009u | (inf ? 0 : pick(0x10000u) << 5), 0x72A00009u | ((inf ? 0x7F80u : 0x3F00u + pick(0x200u)) << 5),
          0x5280000Au | (pick(0x10000u) << 5), 0x72A0000Au | ((inf ? 0 : 0x3F00u + pick(0x200u)) << 5),
          0x1E270130u, 0x1E270151u,                                                     /* s16 = w9, s17 = w10 */
          0x5E31FE12u, 0x5EB1FE13u,                                                     /* frecps s18, frsqrts s19 = s16, s17 */
      };
      for (uint32_t k = 0; k < 10u; k++) code[i++] = step[k];
      i--;
      continue;
    }
    if (i + 6u < length && pick(48) == 0) { /* FMAXNM(P) of quiet NaNs and numbers: the numbers (wasm's max: NaN) */
      static const uint32_t nm[6] = {
          0x52800029u, 0x72AFF809u, 0x4E040D3Cu, /* v28 = 4 x 0x7FC00001 (quiet) */
          0x4F03F61Du,                           /* fmov v29.4s, #1.0 */
          0x4E3DC79Eu, 0x6E3DC79Fu,              /* fmaxnm v30.4s, fmaxnmp v31.4s = v28, v29 */
      };
      for (uint32_t k = 0; k < 6u; k++) code[i++] = nm[k];
      i--;
      continue;
    }
    if (i + 16u < length && pick(24) == 0) { /* fused operations where a guard decides: fused_edge */
      i += fused_edge(code + i) - 1u;
      continue;
    }
    if (i + 7u < length && pick(48) == 0) { /* a single FMADD whose f64 sum rounds onto an f32 midpoint */
      static const uint32_t twice[7] = {
          0x52810009u, 0x72A7F009u, /* w9 = 1 + 2^-12 */
          0x1E270130u, 0x1E270131u, /* s16 = s17 = w9: their product is an f32 midpoint, exactly */
          0x52A4300Au, 0x1E270152u, /* s18 = 2^-60: above the midpoint, but lost in f64 */
          0x1F114A13u,              /* fmadd s19, s16, s17, s18: rounds up, not to even */
      };
      for (uint32_t k = 0; k < 7u; k++) code[i++] = twice[k];
      i--;
      continue;
    }
    if (i + 4u < length && pick(32) == 0) { /* FPCR = FZ, then fused multiply-adds on singles that may be subnormal */
      code[i++] = 0xD2A02009u; /* movz x9, #0x100, lsl #16: FPCR.FZ */
      code[i++] = 0xD51B4409u; /* msr fpcr, x9 */
      code[i++] = 0x1F000000u | (pick(2) << 21) | (cache_vreg() << 16) | (pick(2) << 15) | (cache_vreg() << 10) |
                  (cache_vreg() << 5) | cache_vreg();
      code[i] = 0x1F000000u | (cache_vreg() << 16) | (cache_vreg() << 10) | (cache_vreg() << 5) | cache_vreg();
      continue;
    }
    if (i + 2u < length && pick(32) == 0) { /* FADD, MSR FPSR or FPCR, FADD: the cached FP environment must be reread */
      code[i++] = 0x1E202800u | (fp_vreg() << 16) | (fp_vreg() << 5) | fp_vreg();
      code[i++] = (pick(2) ? 0xD51B4420u : 0xD51B4400u) | (pick(2) ? 31u : reg());
      code[i] = 0x1E202800u | (fp_vreg() << 16) | (fp_vreg() << 5) | fp_vreg();
      continue;
    }
    if (pick(10) == 0) { /* BL into the second page: a leaf function, the PLT stub, the shim or a large callee (code2 below) */
      static const uint32_t targets[] = {0, 4, 8, 12, BIG_LEAF, BIG_CALLER, BIG_ELSEWHERE};
      const uint64_t target = CODE2_GVA + 4u * targets[pick(sizeof(targets) / sizeof(targets[0]))];
      code[i] = (0x25u << 26) | (uint32_t)(((target - (CODE_GVA + 4u * i)) >> 2) & 0x3FFFFFFu);
      continue;
    }
    if (i + 2u < length && pick(32) == 0) { /* LDXP, a plain store to one half, STXP: the parallel mode's compare fails */
      const uint32_t base = base_reg();
      code[i++] = 0xC8600000u | (31u << 16) | (pick(2) << 15) | (reg() << 10) | (base << 5) | reg();
      code[i++] = 0xF9000000u | (pick(2) << 10) | (base << 5) | reg(); /* str x, [base, #0 or #8] */
      code[i] = 0xC8200000u | (dst() << 16) | (pick(2) << 15) | (reg() << 10) | (base << 5) | reg();
      g_stores_between = true;
      continue;
    }
    if (pick(24) == 0) { /* LD2R-LD4R or a lane of LD2-LD4/ST2-ST4, post-indexed by its own size */
      const uint32_t opcode = pick(2) ? 6u + pick(2) : pick(6), replicate = opcode >= 6u;
      const uint32_t size = replicate || opcode < 2u ? pick(4) : opcode < 4u ? 2u * pick(2) : 0u;
      code[i] = 0x0D9F0000u | (pick(2) << 30) | ((replicate ? 1u : pick(2)) << 22) | (((opcode & 1u) ? pick(2) : 1u) << 21) |
                (opcode << 13) | ((replicate ? 0u : pick(2)) << 12) | (size << 10) | (base_reg() << 5) | vreg();
      continue;
    }
    if (i + 1u < length && pick(16) == 0) { /* LDAXR then STLXR on the same base: the monitor passes */
      const uint32_t size = 2u + pick(2), base = base_reg();
      const uint32_t load_pair = pick(2), store_pair = pick(4) ? load_pair : 1u - load_pair; /* LDXP, STXP; or one of each */
      code[i++] = (size << 30) | (0x08u << 24) | (1u << 22) | (load_pair << 21) | (31u << 16) | (pick(2) << 15) |
                  ((load_pair ? reg() : 31u) << 10) | (base << 5) | reg();
      code[i] = (size << 30) | (0x08u << 24) | (store_pair << 21) | (dst() << 16) | (pick(2) << 15) |
                ((store_pair ? reg() : 31u) << 10) | (base << 5) | reg();
    } else if (i + 1u < length && pick(4) == 0) {
      code[i++] = gen_flag_setter();
      code[i] = gen_flag_reader();
    } else {
      code[i] = gen();
    }
  }
  /* Some streams loop: a backward branch at the end makes blocks hot. */
  if (pick(2)) code[length] = (0x05u << 26) | ((uint32_t)(-(int32_t)pick(length + 1u)) & 0x3FFFFFFu);
  CHECK_OK(vmm_write_physical(g_vmm, CODE_PA, code, sizeof(code)));
  /* Page 2: f0 = add x1, x1, #1; ret.  f4 = add x2, x2, x1; ret.
   * stub (word 8) = adrp x16, DATA; ldr x17, [x16, #8]; br x17 - the GOT
   * slot (data + 8) holds f0, f4 or something else (the prediction fails).
   * shim (word 12) = mov x3, x1; b w20 ... w20 = add x2, x2, x3; b f4: a
   * function that runs through unconditional branches (small_function). */
  static uint32_t code2[VMM_PAGE_SIZE / 4];
  for (uint32_t i = 0; i < VMM_PAGE_SIZE / 4; i++) code2[i] = SVC_ZERO;
  code2[0] = 0x91000421u;
  code2[1] = 0xD65F03C0u;
  code2[4] = 0x8B010042u;
  code2[5] = 0xD65F03C0u;
  const uint64_t adrp_page_delta = ((DATA_GVA >> 12) - (CODE2_GVA >> 12)) & 0x1FFFFFu;
  code2[8] = 0x90000010u | (uint32_t)((adrp_page_delta & 3u) << 29) | (uint32_t)((adrp_page_delta >> 2) << 5);
  code2[9] = 0xF9400611u; /* ldr x17, [x16, #8] */
  code2[10] = 0xD61F0220u; /* br x17 */
  code2[12] = 0xAA0103E3u; /* mov x3, x1 */
  code2[13] = 0x14000007u; /* b +7 words: w20 */
  code2[20] = 0x8B030042u; /* add x2, x2, x3 */
  code2[21] = 0x14000000u | ((uint32_t)-17 & 0x3FFFFFFu); /* b -17 words: f4 */
  /* Callees too large to join a region (calls and returns between
   * regions): a leaf of BIG_LEAF_ADDS adds; a function that saves its
   * frame and calls that leaf (nested calls); one that points x30 at the
   * BR target, then runs into the leaf (its RET goes elsewhere than the
   * call's return site). */
  for (uint32_t i = 0; i < BIG_LEAF_ADDS; i++) code2[BIG_LEAF + i] = 0x910004A5u; /* add x5, x5, #1 */
  code2[BIG_LEAF + BIG_LEAF_ADDS] = 0xD65F03C0u;
  code2[BIG_CALLER] = 0xA9BF7BFDu; /* stp x29, x30, [sp, #-16]! */
  code2[BIG_CALLER + 1] = 0x94000000u | ((uint32_t)(BIG_LEAF - (BIG_CALLER + 1)) & 0x3FFFFFFu);
  code2[BIG_CALLER + 2] = 0xA8C17BFDu; /* ldp x29, x30, [sp], #16 */
  code2[BIG_CALLER + 3] = 0x8B0500C6u; /* add x6, x6, x5 */
  code2[BIG_CALLER + 4] = 0xD65F03C0u;
  code2[BIG_ELSEWHERE] = 0xAA1C03FEu; /* mov x30, x28 */
  code2[BIG_ELSEWHERE + 1] = 0x14000000u | ((uint32_t)(BIG_LEAF - (BIG_ELSEWHERE + 1)) & 0x3FFFFFFu);
  CHECK_OK(vmm_write_physical(g_vmm, CODE2_PA, code2, sizeof(code2)));
  g_jit_cpu->clear_cache(g_jit);

  uint64_t x[31];
  for (int i = 0; i < 31; i++) x[i] = pick(4) == 0 ? rnd() : pick(2) ? rnd() & 0xFFFF : pick(4); /* small: equalities */
  for (int i = 20; i < 24; i++) { /* bases: often aligned (exclusives), sometimes near a page end */
    x[i] = DATA_GVA + 0x200u + pick(DATA_BYTES - 0x400u);
    if (pick(2)) x[i] &= ~(uint64_t)15;
    if (pick(8) == 0) x[i] = (x[i] | 0xFFFu) - pick(24);
  }
  for (int i = 24; i < 28; i++) x[i] = pick(64) - 16u;                                 /* indexes */
  x[28] = CODE_GVA + 4u * pick(length + 1u);                                         /* BR target */
  if (pick(2)) x[1] = CODE2_GVA + (pick(2) ? 16u : 0u); /* a function the GOT may be pointed at */
  if (vcall) x[29] = DATA_GVA + VCALL_OBJECT;
  const uint64_t sp = (DATA_GVA + 0x1000u + pick(0x1000u)) & ~(uint64_t)15;
  const uint32_t nzcv = (uint32_t)pick(16) << 28;
  /* FP environment: mostly the default, sometimes FZ/DN/rounding modes; FPSR flags clear or sticky-set. */
  g_fpcr = pick(4) ? 0u : (pick(2) << 24) | (pick(2) << 25) | (pick(4) << 22);
  /* clear, IXC, IXC and UFC (any finite IEEE result is then exact), with IOC as well (NaNs too),
   * IXC and OFC (an overflow to infinity then raises nothing new), or IXC and IDC (FZ's flushed inputs) */
  g_fpsr = pick(2) ? 0u : pick(2) ? 0x10u : pick(2) ? 0x18u : pick(2) ? 0x19u : pick(2) ? 0x14u : 0x90u;
  for (uint32_t i = 0; i < DATA_BYTES; i++) g_data_init[i] = (uint8_t)rnd();
  { /* the stub's GOT slot: mostly a real function */
    const uint32_t choice = pick(4);
    const uint64_t got = choice == 0 ? CODE2_GVA : choice == 1 ? CODE2_GVA + 16u : choice == 2 ? CODE_GVA : rnd();
    memcpy(g_data_init + data_init_offset(8u), &got, sizeof(got));
  }
  { /* the object (x29) points at its vtable; slot 1 is the virtual function */
    const uint64_t vtable = DATA_GVA + VCALL_VTABLE, choice = pick(4);
    const uint64_t method = choice == 0 ? CODE2_GVA : choice == 1 ? CODE2_GVA + 16u : choice == 2 ? CODE2_GVA + 4u * BIG_LEAF : rnd();
    memcpy(g_data_init + data_init_offset(VCALL_OBJECT), &vtable, sizeof(vtable));
    memcpy(g_data_init + data_init_offset(VCALL_VTABLE + 8u), &method, sizeof(method));
  }

  /* The same budgets for both: random sizes up to the limit. */
  uint64_t budgets[STEP_LIMIT];
  for (uint32_t i = 0; i < STEP_LIMIT; i++) budgets[i] = 1u + pick(pick(2) ? 8u : 200u);

  const bool multicore = (iteration & 3u) == 3u;
  if (g_stores_between) cpu_set_multicore(multicore);
  /* Reference: the interpreter's run() (its exclusive-monitor grace past a
   * budget is the run loop's, and the JIT must match it). */
  CHECK_OK(vmm_write_physical(g_vmm, DATA_PA, g_data_init, DATA_BYTES));
  set_state(g_ref_cpu, g_ref, x, sp, nzcv);
  CPU_ExitReason ref_exit = CPU_EXIT_CYCLES_ELAPSED;
  uint64_t ref_cycles = 0;
  for (uint32_t i = 0; ref_cycles < STEP_LIMIT; i++) {
    const uint64_t budget = budgets[i] < STEP_LIMIT - ref_cycles ? budgets[i] : STEP_LIMIT - ref_cycles;
    ref_exit = g_ref_cpu->run(g_ref, budget);
    ref_cycles += g_ref_cpu->get_cycles_consumed(g_ref);
    if (ref_exit != CPU_EXIT_CYCLES_ELAPSED) break;
  }
  const Snapshot ref = snapshot(g_ref_cpu, g_ref, ref_exit, ref_cycles);
  cpu_set_multicore(false);
  CHECK_OK(vmm_read_physical(g_vmm, DATA_PA, g_data_ref, DATA_BYTES));

  /* Debugging: JIT_ONLY=N skips the JIT (and the comparison) for every
   * other iteration - the random sequence is unchanged - and traces N. */
  static int only = -2;
  if (only == -2) only = getenv("JIT_ONLY") ? atoi(getenv("JIT_ONLY")) : -1;
  if (only >= 0 && (int)iteration != only) return;

  /* JIT: run() with the same budgets - every fourth stream compiled as
   * for parallel guest threads (fenced, CAS exclusives, generation-checked
   * translation caches), which one thread must not be able to tell apart. */
  cpu_set_multicore(multicore);
  CHECK_OK(vmm_write_physical(g_vmm, DATA_PA, g_data_init, DATA_BYTES));
  set_state(g_jit_cpu, g_jit, x, sp, nzcv);
  CPU_ExitReason jit_exit = CPU_EXIT_CYCLES_ELAPSED;
  uint64_t jit_cycles = 0;
  for (uint32_t i = 0; jit_cycles < STEP_LIMIT; i++) {
    const uint64_t budget = budgets[i] < STEP_LIMIT - jit_cycles ? budgets[i] : STEP_LIMIT - jit_cycles;
    const uint64_t from = g_jit_cpu->get_pc(g_jit);
    const uint64_t simd_before = jit_stats()->direct_simd;
    if (only >= 0) {
      fprintf(stderr, "  fpsr %llx fpcr %llx\n", (unsigned long long)g_jit_cpu->get_sys_reg(g_jit, CPU_SYSREG_FPSR),
              (unsigned long long)g_jit_cpu->get_sys_reg(g_jit, CPU_SYSREG_FPCR));
      for (uint8_t k = 16; k < 28; k += 11) {
        const CPU_Vector_Register v = g_jit_cpu->get_vector_reg(g_jit, k);
        fprintf(stderr, "  v%u %016llx:%016llx\n", k, (unsigned long long)v.hi, (unsigned long long)v.lo);
      }
    }
    jit_exit = g_jit_cpu->run(g_jit, budget);
    jit_cycles += g_jit_cpu->get_cycles_consumed(g_jit);
    if (only >= 0) {
      const CPU_Vector_Register v19 = g_jit_cpu->get_vector_reg(g_jit, 19);
      fprintf(stderr, "  direct simd calls %llu\n", (unsigned long long)(jit_stats()->direct_simd - simd_before));
      fprintf(stderr, "  run %llx budget %llu -> pc %llx cycles %llu exit %d v19 %016llx:%016llx\n",
              (unsigned long long)from, (unsigned long long)budget, (unsigned long long)g_jit_cpu->get_pc(g_jit),
              (unsigned long long)jit_cycles, jit_exit, (unsigned long long)v19.hi, (unsigned long long)v19.lo);
    }
    if (jit_exit != CPU_EXIT_CYCLES_ELAPSED) break;
  }
  const Snapshot jit = snapshot(g_jit_cpu, g_jit, jit_exit, jit_cycles);
  cpu_set_multicore(false);
  static uint8_t data_jit[DATA_BYTES];
  CHECK_OK(vmm_read_physical(g_vmm, DATA_PA, data_jit, DATA_BYTES));

  const bool same = memcmp(ref.x, jit.x, sizeof(ref.x)) == 0 && ref.sp == jit.sp && ref.pc == jit.pc &&
                    ref.pstate == jit.pstate && ref.exit == jit.exit && ref.fault == jit.fault &&
                    ref.cycles == jit.cycles && ref.tpidr == jit.tpidr && ref.fpsr == jit.fpsr &&
                    memcmp(ref.v, jit.v, sizeof(ref.v)) == 0 && memcmp(g_data_ref, data_jit, DATA_BYTES) == 0;
  if (!same) {
    fprintf(stderr, "[jit_diff_test] MISMATCH at iteration %u (%u instructions):\n", iteration, length);
    for (uint32_t i = 0; i <= length; i++) fprintf(stderr, "  %3u: %08x\n", i, code[i]);
    fprintf(stderr, "  exit %d/%d pc %llx/%llx cycles %llu/%llu fault %llx/%llx pstate %x/%x sp %llx/%llx\n",
            ref.exit, jit.exit, (unsigned long long)ref.pc, (unsigned long long)jit.pc,
            (unsigned long long)ref.cycles, (unsigned long long)jit.cycles, (unsigned long long)ref.fault,
            (unsigned long long)jit.fault, ref.pstate, jit.pstate, (unsigned long long)ref.sp,
            (unsigned long long)jit.sp);
    for (int i = 0; i < 31; i++) {
      if (ref.x[i] != jit.x[i]) {
        fprintf(stderr, "  x%d %016llx / %016llx (initial %016llx)\n", i, (unsigned long long)ref.x[i],
                (unsigned long long)jit.x[i], (unsigned long long)x[i]);
      }
    }
    for (int i = 0; i < (int)CPU_VECTOR_REGISTER_COUNT; i++) {
      if (memcmp(&ref.v[i], &jit.v[i], sizeof(ref.v[i])) != 0) {
        fprintf(stderr, "  v%d %016llx:%016llx / %016llx:%016llx (initial %016llx:%016llx)\n", i,
                (unsigned long long)ref.v[i].hi, (unsigned long long)ref.v[i].lo, (unsigned long long)jit.v[i].hi,
                (unsigned long long)jit.v[i].lo, (unsigned long long)g_v_init[i].hi,
                (unsigned long long)g_v_init[i].lo);
      }
    }
    for (int i = 16; i < 28; i++) {
      fprintf(stderr, "  initial v%d %016llx:%016llx\n", i, (unsigned long long)g_v_init[i].hi,
              (unsigned long long)g_v_init[i].lo);
    }
    fprintf(stderr, "  fpcr %x fpsr %x\n", g_fpcr, g_fpsr);
    if (ref.tpidr != jit.tpidr) fprintf(stderr, "  tpidr differs\n");
    if (ref.fpsr != jit.fpsr) fprintf(stderr, "  fpsr %x / %x\n", ref.fpsr, jit.fpsr);
    if (memcmp(g_data_ref, data_jit, DATA_BYTES) != 0) fprintf(stderr, "  data differs\n");
    exit(1);
  }
}

int main(int argc, char **argv) {
  const uint32_t iterations = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 0) : DEFAULT_ITERATIONS;
  g_rng = argc > 2 ? strtoull(argv[2], NULL, 0) : 0x9E3779B97F4A7C15ull;
  if (argc > 3) g_gva_base = strtoull(argv[3], NULL, 0);
  if (!g_rng) g_rng = 1;
  CHECK_OK(layout_create());
  g_vmm = vmm_create();
  CHECK(g_vmm != NULL);
  CHECK_OK(vmm_map(g_vmm, CODE_GVA, CODE_PA, VMM_PAGE_SIZE, VMM_PERM_RX));
  CHECK_OK(vmm_map(g_vmm, CODE2_GVA, CODE2_PA, VMM_PAGE_SIZE, VMM_PERM_RX));
  /* Data pages in reverse physical order: a page-crossing access that
   * wrongly kept going in host memory reads the wrong bytes. */
  for (uint64_t page = 0; page < DATA_BYTES / VMM_PAGE_SIZE; page++) {
    const uint64_t physical = DATA_PA + (DATA_BYTES / VMM_PAGE_SIZE - 1u - page) * VMM_PAGE_SIZE;
    CHECK_OK(vmm_map(g_vmm, DATA_GVA + page * VMM_PAGE_SIZE, physical, VMM_PAGE_SIZE, VMM_PERM_RW));
  }
  g_ref_cpu = &CPU_BACKEND_INTERPRETER;
  g_jit_cpu = &CPU_BACKEND_JIT;
  jit_set_hot_threshold(1);
  if (getenv("JIT_DUMP")) jit_set_dump_directory(getenv("JIT_DUMP"));
  g_ref = g_ref_cpu->create(g_vmm, NULL);
  g_jit = g_jit_cpu->create(g_vmm, NULL);
  CHECK(g_ref && g_jit);
  g_ref_cpu->set_svc_handler(g_ref, on_svc);
  g_jit_cpu->set_svc_handler(g_jit, on_svc);
  g_ref_cpu->set_undefined_handler(g_ref, on_undefined);
  g_jit_cpu->set_undefined_handler(g_jit, on_undefined);
  /* Every stream compiles fresh regions: cycle the count of guest registers
   * kept in locals (jit_set_local_regs) - the default, a title's smaller
   * count, one, and all of them - so each is checked against the
   * interpreter (JIT_LOCAL_REGS in the environment pins one instead). */
  static const uint32_t local_regs[] = {0u, 4u, 1u, 32u};
  for (uint32_t i = 0; i < iterations; i++) {
    jit_set_local_regs(local_regs[i % (sizeof(local_regs) / sizeof(local_regs[0]))]);
    run_case(i);
  }
  const Jit_Stats *stats = jit_stats();
  printf("[jit_diff_test] %u streams, seed %llx: passed (%llu blocks compiled, %llu compiled-block entries, "
         "%llu interpreted blocks, %llu module bytes)\n",
         iterations, (unsigned long long)g_rng, (unsigned long long)stats->blocks_compiled,
         (unsigned long long)stats->block_entries, (unsigned long long)stats->interpreted_blocks,
         (unsigned long long)stats->module_bytes);
  uint64_t exits[JIT_EXIT_KINDS];
  if (jit_region_exits(g_jit, exits)) /* VOLAND_JIT_ENTRIES=1 */
    printf("[jit_diff_test] region exits: calls %llu, returns %llu\n", (unsigned long long)exits[JIT_EXIT_CALL],
           (unsigned long long)exits[JIT_EXIT_RETURN]);
  g_ref_cpu->destroy(g_ref);
  g_jit_cpu->destroy(g_jit);
  vmm_destroy(g_vmm);
  layout_destroy();
  return 0;
}

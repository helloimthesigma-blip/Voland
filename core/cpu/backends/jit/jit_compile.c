/**
 * A64 block -> WebAssembly function (jit_internal.h, docs/JIT.md).
 *
 * Function shape (depths are wasm label depths inside the body):
 *
 *   prologue: l1 and every guest register the block touches -> locals
 *   block $raw                       ;; leave with $status, state complete
 *     block $exit                    ;; leave normally: $npc, $ncycles
 *       ...instructions...
 *     end
 *     epilogue: written locals -> state, pc = $npc, cycles += $ncycles
 *     return JIT_BLOCK_CONTINUE
 *   end
 *   return $status
 *
 * Semantics come from the interpreter (interp_*.c), which is the oracle
 * tests/jit_diff_test.c checks every compiled form against. Anything not
 * inlined here calls jit_helper_interpret for that one instruction with
 * the state spilled; loads and stores inline the softmmu walk of
 * vmm_translate_inline() and take the same helper when the walk cannot
 * finish (unmapped, no permission, page-crossing), so faults are exactly
 * the interpreter's.
 *
 * Cycle accounting is exact: `pending` counts instructions retired inline
 * since the state's counters were last brought up to date; every exit adds
 * it, and a helper call flushes it first (the helper retires its own
 * instruction).
 *
 * The body is emitted twice: the first pass only collects which registers
 * the block reads and writes, the second emits the prologue/spill/reload
 * code from those sets.
 */
#include "cpu/backends/jit/jit_internal.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "common/assert.h"
#include "common/log.h"
#include "cpu/backends/interpreter/softfloat.h"
#include "cpu/backends/jit/jit_wasm.h"

/* ------------------------------------------------------------------ */
/* Function layout.                                                    */
/* ------------------------------------------------------------------ */

/* Branch hints recorded per region (more are dropped). */
#define JIT_MAX_HINTS 4096u

enum {
  L_STATE = 0, /* the parameter */
  L_X0 = 1,    /* x0..x30 -> 1..31 */
  L_SP = 32,
  L_NPC = 34,
  L_CYC = 35,  /* cycles retired in this call, not yet in the state (incl. all of the current block) */
  L_T0 = 36,
  L_T1 = 37,
  L_T2 = 38,
  L_T3 = 39,
  L_ADDR = 40,
  L_HOST = 41,
  L_BASE = 42,
  L_VAL = 43,
  L_VAL2 = 44,
  L_ROOM = 45, /* cycle_budget - the state's cycles_consumed */
  L_HPC = 46,  /* the instruction the shared handlers give the interpreter: PC */
  L_HREST = 47, /* ...the instructions pre-counted in L_CYC but not run, from it on */
  L_HNEXT = 48, /* $helper: the PC to resume at */
  L_HNEXTLEN = 49, /* ...and that region block's length */
  L_FA = 50,   /* lazy flags: AddWithCarry's operands and result, width-masked */
  L_FB = 51,
  L_FR = 52,
  L_TLB_BASE = 53,  /* the stack's translation (emit_walk): the page last used through SP... */
  L_TLB_DELTA = 54, /* ...and host - guest for it */
  L_REGVAL = 55, /* set_x's value on its way to a register kept in the state */
  L_LAST_I64 = L_REGVAL,
  L_NZCV,
  L_STATUS,
  L_IDX,    /* the region target to dispatch to */
  L_HINSN,  /* the handlers' instruction word */
  L_RESUME, /* $helper: the region block to resume in */
  L_PASS,   /* store-exclusive: did the monitor pass */
  L_EXACT,  /* FP fast paths: FP_EXACT, FP_INEXACT or FP_UNKNOWN (fp_note_inexact) */
  L_FPENV,  /* refresh_fp_env: FP_ENV_SLOW or FP_ENV_FAST */
  L_LAST_I32 = L_FPENV,
  L_FS,     /* FP fast paths: f32 */
  L_FS2,
  L_FS3,
  L_VS0,    /* the V registers' cached scalars (fp_cache): f32 */
  L_LAST_F32 = L_VS0 + 31,
  L_FD,     /* ...f64 */
  L_FD2,
  L_FD3,
  L_FD4,    /* ...exactness checks' scratch */
  L_FD5,
  L_FD6,
  L_FD7,
  L_VD0,    /* ...and f64 */
  L_LAST_F64 = L_VD0 + 31,
  L_VA,     /* vector FP fast paths: v128 */
  L_VB,
  L_VD,
  L_VR,
  L_VR2,
  L_VT,
  L_LAST_V128 = L_VT,
};
#define I64_LOCALS (L_LAST_I64 - L_STATE)
#define I32_LOCALS (L_LAST_I32 - L_LAST_I64)
#define F32_LOCALS (L_LAST_F32 - L_LAST_I32)
#define F64_LOCALS (L_LAST_F64 - L_LAST_F32)
#define V128_LOCALS (L_LAST_V128 - L_LAST_F64)

/* Imported function indices, then the block function. */
#define FUNC_INTERPRET 0u
#define FUNC_READ 1u
#define FUNC_STORE 2u
#define FUNC_WRITE 3u
#define FUNC_SIMD 4u
#define FUNC_BLOCK 5u
#define FUNC_WALK 6u /* module-local: the softmmu walk, shared by every access */
#define FUNC_PROBE 7u /* module-local with JIT_SHARED_PROBE: the region-cache probe */
#define TYPE_BLOCK 0u
#define TYPE_INTERPRET 1u
#define TYPE_READ 2u
#define TYPE_STORE 3u
#define TYPE_WALK 4u /* (l1, address, page offset limit, perm) -> host address or 0 */
#define TYPE_PROBE 5u /* (state, pc, cycles) -> table index or 0 */
#define TYPE_COUNT 6u
#define IMPORT_COUNT 7u /* table, interpret, read, store, write, simd, memory */

/* Label levels (the wasm depth right after the label's block opened). */
#define LEVEL_LEAVE 1u    /* the instruction in L_HPC/L_HINSN through the interpreter, then return */
#define LEVEL_EXIT 2u     /* leave normally for L_NPC */
#define LEVEL_DISPATCH 3u /* the region loop: br_table on L_IDX */

/* Register-set bits: x0..x30, then SP and NZCV. */
#define MASK_SP ((uint64_t)1 << 31)
#define MASK_NZCV ((uint64_t)1 << 32)
#define REG_ZR 31u
#define REG_SP_BASE 31u   /* Rn = 31 in a load/store: SP */
#define MEM_BASE_NONE 32u /* no base register (literal loads) */
#define A64_LDST_MASK 0x0A000000u /* op0 = x1x0: loads and stores */
#define A64_LDST_VALUE 0x08000000u
#define A64_LDR_LITERAL_MASK 0x3B000000u /* LDR (literal), general or SIMD&FP */
#define A64_LDR_LITERAL_VALUE 0x18000000u

#define STATE_OFFSET(field) ((uint64_t)offsetof(Jit_State, field))
#define OFF_X(r) (STATE_OFFSET(interp.regs.x) + (uint64_t)(r) * sizeof(uint64_t))
#define OFF_SP STATE_OFFSET(interp.regs.sp)
_Static_assert(OFF_SP == OFF_X(31), "spill/reload move x30 and SP as one pair");
#define OFF_PC STATE_OFFSET(interp.regs.pc)
#define OFF_PSTATE STATE_OFFSET(interp.regs.pstate)
#define OFF_FPCR STATE_OFFSET(interp.fpcr)
#define OFF_FPSR STATE_OFFSET(interp.fpsr)
#define OFF_TPIDR STATE_OFFSET(interp.tpidr_el0)
#define OFF_TPIDRRO STATE_OFFSET(interp.tpidrro_el0)
#define OFF_EXCLUSIVE_VALID STATE_OFFSET(interp.exclusive_valid)
#define OFF_CYCLES STATE_OFFSET(interp.cycles_consumed)
#define OFF_L1 STATE_OFFSET(interp.l1)
#define OFF_BUDGET STATE_OFFSET(cycle_budget)
#define OFF_REGION_ENTRIES STATE_OFFSET(region_entries)
#define OFF_TLB_MISSES STATE_OFFSET(tlb_misses)
#define OFF_TLB_STALE STATE_OFFSET(tlb_stale)
#define OFF_TLB_STALE_GVA STATE_OFFSET(tlb_stale_gva)
#define OFF_TLB_STALE_PC STATE_OFFSET(tlb_stale_pc)
#define OFF_REGION_EXITS STATE_OFFSET(region_exits)
#define OFF_SCRATCH STATE_OFFSET(scratch)
#define OFF_THREAD_CACHE STATE_OFFSET(thread_cache)
#define OFF_TLB_GENERATION STATE_OFFSET(tlb_generation)
#define OFF_TLB_BASE STATE_OFFSET(tlb_base)
#define OFF_TLB_DELTA STATE_OFFSET(tlb_delta)
#define OFF_EXCLUSIVE_ADDRESS STATE_OFFSET(interp.exclusive_address)
#define OFF_EXCLUSIVE_SIZE STATE_OFFSET(interp.exclusive_size)
#define OFF_EXCLUSIVE_VALUE STATE_OFFSET(interp.exclusive_value)
#define OFF_EXCLUSIVE_SEQ STATE_OFFSET(interp.exclusive_seq)
#define OFF_V(t) (STATE_OFFSET(interp.v) + (uint64_t)(t) * sizeof(CPU_Vector_Register))
#define V_HIGH_HALF 8u /* CPU_Vector_Register.hi */

#define SLOT_OFFSET(field) ((uint64_t)offsetof(Jit_Slot, field))
#define TABLE_INDEX 0u

#define ALIGN_8 3u /* memarg alignment hints, log2 */
#define ALIGN_4 2u
#define ALIGN_1 0u

#define MASK32 0xFFFFFFFFull
#define INSN_BYTES 4u

/* The softmmu walk (vmm.h): L1 index = gva >> (page + L2 index bits);
 * L2 byte offset = ((gva >> page bits) & L2 mask) * 8. */
#define WALK_L1_SHIFT (VMM_PAGE_BITS + VMM_L2_INDEX_BITS)
#define WALK_ENTRY_LOG2 3u
#define FLAT_ENTRY_LOG2 2u /* vmm_flat_table()'s int32_t */
#define WALK_L2_SHIFT (VMM_PAGE_BITS - WALK_ENTRY_LOG2)
#define WALK_L2_MASK (VMM_L2_INDEX_MASK << WALK_ENTRY_LOG2)

/* Regions: the entry block plus blocks in the same page it reaches by
 * direct branches, in one function (docs/JIT.md). */
#define JIT_MAX_REGION_BLOCKS 240u /* below NO_BLOCK; only a region that owns a switch may have so many */
#define REGION_BLOCKS_DEFAULT 64u  /* the others: region_blocks_max(); docs/JIT.md "Limits" */

#define BLOCK_SET_WORD_BITS 64u
typedef struct Block_Set {
  uint64_t word[(JIT_MAX_REGION_BLOCKS + BLOCK_SET_WORD_BITS - 1u) / BLOCK_SET_WORD_BITS];
} Block_Set;

typedef struct Region_Block {
  uint64_t pc;
  uint32_t length;  /* instructions */
  bool needs_flags; /* may observe NZCV before writing it: entering edges materialize */
  bool return_site; /* the instruction after a BL in the region: a RET may come back here */
  bool returns;     /* it has a RET (A32: any computed branch that is not a call) */
  bool helper;      /* it ends in the shared $helper */
  Block_Set next;       /* where it goes on without calling or returning (the analysis pass's) */
  Block_Set returns_to; /* the return sites its RET is compared with (arrange_region) */
} Region_Block;

/* A call the region follows: from a block into `callee`, back at `back`
 * (NO_BLOCK: the return site is not in the region). */
#define NO_BLOCK UINT8_MAX
_Static_assert(JIT_MAX_REGION_BLOCKS < NO_BLOCK, "a region block's index fits in a byte");
typedef struct Region_Call {
  uint8_t from, callee, back;
} Region_Call;

/* What one block uses, so that a dropped block costs the region nothing. */
typedef struct Block_Use {
  uint64_t used, written;
  uint32_t reg_uses[32];
  bool uses_tlb, uses_fp_env;
} Block_Use;

typedef struct Region_Page {
  uint64_t base;
  const uint32_t *code;
} Region_Page;

/* A looping switch whose table jump stays inside its region (docs/JIT.md
 * "Switches"): a bytecode interpreter's main loop, a state machine. */
#define SWITCH_REGION_INSNS 2048u /* no further blocks past so many instructions (Kirby's script interpreter: 1387) */
#define SWITCH_ENTRIES_MAX 256u   /* table entries; a target's number fits in a byte */
#define SWITCH_TARGETS_MIN 8u     /* distinct ones: smaller switches are compiled as compares' worth of exits */
#define SWITCH_LOOP_MIN 4u        /* so many targets, and one in SWITCH_LOOP_PART, come back without a call */
#define SWITCH_LOOP_PART 4u
#define SWITCH_LOOP_BLOCKS 32u    /* blocks looked at per target to find that out */
#define SWITCH_HEAD_INSNS 16u     /* from the instruction after B.HI to the BR */
#define SWITCH_BOUND_INSNS 8u     /* from the B.HI back to its CMP */
#define SWITCH_BASE_INSNS 512u    /* back to the ADRP/ADR of a base */
#define SWITCH_BASE_DEPTH 3u      /* ADRP, ADD, MOV */
#define SWITCH_NO_ARM UINT32_MAX
typedef struct Switch {
  uint64_t load_pc, br_pc;
  uint32_t entries; /* 0: the region owns no switch */
  uint32_t targets; /* distinct */
  uint8_t index_reg;
  uint32_t path_length;
  uint64_t path[SWITCH_LOOP_BLOCKS];   /* one target's way back to the head, the blocks after it */
  uint8_t entry[SWITCH_ENTRIES_MAX];   /* table entry -> its target's number */
  uint64_t target[SWITCH_ENTRIES_MAX]; /* in the table's order */
} Switch;

typedef enum Carry { CARRY_ZERO, CARRY_ONE, CARRY_FLAG } Carry;

/* Lazy flags: after ADDS/SUBS/ANDS & co. only the operands are kept
 * (L_FA/L_FB/L_FR); readers right after them test the operands directly
 * (CMP + B.cond is two compares, not a 40-op NZCV build), and NZCV is
 * built only where it can be observed - exits, the interpreter, and
 * edges into region blocks that may read it before writing it. */
typedef enum Flag_Kind {
  FLAGS_LIVE,  /* L_NZCV holds the flags */
  FLAGS_ADD,   /* AddWithCarry(L_FA, L_FB, flag_carry) = L_FR */
  FLAGS_LOGIC, /* N and Z of L_FR; C = V = 0 */
  FLAGS_NZ,    /* N and Z of L_FR; C and V as in L_NZCV (A32 logical ops, MULS) */
} Flag_Kind;

typedef enum Flag_Event { FLAG_EVENT_NONE, FLAG_EVENT_READ, FLAG_EVENT_WRITE } Flag_Event;

/* Scalar FP registers in locals: the low f32/f64 of V[n] is also in
 * L_VS0 + n / L_VD0 + n where `kind` says so. Writes go through to the
 * state as well, so the cache only saves loads - the store-to-load round
 * trip on every FP result was on the critical path of dependent FP code.
 * Compile-time state: valid on every path to the current point. An entry
 * changed inside an if/block (`stamp` after the construct's opening) is
 * forgotten at its else and end; stores into V[n] and direct calls forget
 * entries; region blocks start empty. */
#define FP_CACHE_NONE 0u
#define FP_CACHE_F32 1u
#define FP_CACHE_F64 2u
#define FP_CACHE_NESTING 16u /* $leave, $exit, $dispatch, $helper and one instruction's own constructs */
#define FP_CACHE_DEPTHS (JIT_MAX_REGION_BLOCKS + FP_CACHE_NESTING) /* deeper ones (emit_switch's arms) forget everything at their end */
#define FP_CACHE_REGS 32u
typedef struct Fp_Cache {
  uint8_t kind[FP_CACHE_REGS];
  uint32_t stamp[FP_CACHE_REGS];
  uint32_t clock;
} Fp_Cache;

typedef struct Ctx {
  Wasm_Buf *b;
  const Jit_Link *link;
  uint32_t depth;
  uint64_t used, written;         /* this pass */
  uint64_t all_used, all_written; /* the analysis pass's result */
  bool discover;                  /* analysis pass: collect region blocks */
  Region_Block blocks[JIT_MAX_REGION_BLOCKS];
  uint32_t block_count, max_blocks, max_block_insns;
  /* The analysis pass's: the region's calls, and each block's needs. */
  Region_Call calls[JIT_MAX_REGION_BLOCKS];
  uint32_t call_count;
  bool calls_lost; /* more calls than fit: the blocks stay as found */
  Block_Use block_use[JIT_MAX_REGION_BLOCKS];
  const Jit_Code_Source *source;
  Region_Page pages[JIT_MAX_REGION_PAGES];
  uint32_t page_count;
  /* Within the current block: registers holding known constants (ADRP,
   * ADD #imm) and registers predicted from guest memory at compile time
   * (an LDR from a known address: a PLT stub's GOT slot). */
  uint32_t known_mask, predicted_mask;
  uint64_t known_value[31], predicted_value[31];
  uint32_t block_len;             /* the current block's length (final pass) */
  bool uses_helper;               /* some block calls the shared $helper */
  bool loops_back;                /* a branch back to a block other than 0 (it re-enters $dispatch) */
  Flag_Kind flag_kind;            /* lazy flags, at this point of the block */
  bool flag_sf;
  Carry flag_carry;
  Flag_Event flag_event;          /* the block's first flags access */
  uint32_t index;                 /* the current instruction's index in its block */
  uint64_t pc;
  uint32_t insn;
  uint32_t max_local;     /* highest local used (this pass) */
  uint32_t declared_local; /* how many to declare (the analysis pass's max_local) */
  bool uses_tlb;           /* an access went through the stack's translation (the analysis pass's) */
  /* The current instruction's base register (0-30, REG_SP_BASE, or
   * MEM_BASE_NONE): emit_walk treats the stack's accesses apart. */
  uint32_t mem_base;
  /* Final pass: the region block being compiled and the dispatch
   * br_table's target count (branch_to's direct forward branches). */
  uint32_t current_block, dispatch_targets;
  /* Final pass: branch hints (emit_branch_hints) - where in the body
   * an if/br_if is and whether it is likely taken. */
  uint32_t body_start, hint_count;
  uint32_t hint_offset[JIT_MAX_HINTS];
  uint8_t hint_likely[JIT_MAX_HINTS];
  /* Register residency: the analysis pass counts each register's reads
   * and writes (31 = SP); the final pass keeps the busiest in locals
   * (bit r of `in_local`, MASK_SP for SP) and the rest in the state,
   * read and written there directly (reg_in_local). */
  uint32_t reg_uses[32];
  uint64_t in_local;
  bool a32;               /* the code is A32 (jit_compile_a32.inc) */
  bool fz;                /* compiled under FPCR = FZ only: FZ-safe fast paths guard on that */
  Fp_Cache fp;            /* scalars of V registers held in locals (fp_cache_*) */
  uint32_t fp_opened[FP_CACHE_DEPTHS]; /* fp.clock when the construct at that depth opened */
  bool uses_fp_env;       /* L_FPENV is read (the analysis pass's): refresh_fp_env */
  Switch sw;              /* the switch at the end of block 0, if the region owns one */
  bool switches;          /* look for them (A64, jit_set_switch_regions) */
  uint32_t found_insns;   /* the analysis pass's: instructions compiled so far */
  Region_Page peek;       /* the page code_word read last */
} Ctx;

/* ------------------------------------------------------------------ */
/* Emission primitives.                                                */
/* ------------------------------------------------------------------ */

static void op(Ctx *c, uint8_t opcode) { wasm_u8(c->b, opcode); }
static void i64c(Ctx *c, uint64_t value) {
  op(c, WASM_OP_I64_CONST);
  wasm_sleb(c->b, (int64_t)value);
}
static void i32c(Ctx *c, uint32_t value) {
  op(c, WASM_OP_I32_CONST);
  wasm_sleb(c->b, (int32_t)value);
}
static void note_local(Ctx *c, uint32_t local) {
  if (local > c->max_local) c->max_local = local;
}
static void lget(Ctx *c, uint32_t local) {
  note_local(c, local);
  op(c, WASM_OP_LOCAL_GET);
  wasm_uleb(c->b, local);
}
static void lset(Ctx *c, uint32_t local) {
  note_local(c, local);
  op(c, WASM_OP_LOCAL_SET);
  wasm_uleb(c->b, local);
}
static void ltee(Ctx *c, uint32_t local) {
  note_local(c, local);
  op(c, WASM_OP_LOCAL_TEE);
  wasm_uleb(c->b, local);
}
static void fp_cache_forget(Ctx *c, uint32_t n) {
  c->fp.kind[n] = FP_CACHE_NONE;
  c->fp.stamp[n] = ++c->fp.clock;
}
static void fp_cache_forget_all(Ctx *c) {
  for (uint32_t n = 0; n < FP_CACHE_REGS; n++) {
    if (c->fp.kind[n] != FP_CACHE_NONE) fp_cache_forget(c, n);
  }
}
static void fp_cache_define(Ctx *c, uint32_t n, uint8_t kind) {
  c->fp.kind[n] = kind;
  c->fp.stamp[n] = ++c->fp.clock;
}
static uint32_t fp_cache_local(uint32_t n, bool dbl) { return (dbl ? L_VD0 : L_VS0) + n; }
/* Entering a construct at the current depth / leaving one of its arms. */
static void fp_cache_open(Ctx *c) {
  if (c->depth < FP_CACHE_DEPTHS) c->fp_opened[c->depth] = c->fp.clock;
}
static void fp_cache_close(Ctx *c) {
  const uint32_t opened = c->depth < FP_CACHE_DEPTHS ? c->fp_opened[c->depth] : 0u;
  for (uint32_t n = 0; n < FP_CACHE_REGS; n++) {
    if (c->fp.kind[n] != FP_CACHE_NONE && c->fp.stamp[n] > opened) fp_cache_forget(c, n);
  }
}
/* A store into the state at `offset`: V[n] there is no longer cached. */
static void fp_cache_note_store(Ctx *c, uint64_t offset) {
  const uint64_t first = STATE_OFFSET(interp.v);
  if (offset < first) return;
  const uint64_t n = (offset - first) / sizeof(CPU_Vector_Register);
  if (n < FP_CACHE_REGS) fp_cache_forget(c, (uint32_t)n);
}
static bool is_store(uint8_t opcode) { return opcode >= WASM_OP_I32_STORE && opcode <= WASM_OP_I64_STORE32; }

static void mem(Ctx *c, uint8_t opcode, uint32_t align_log2, uint64_t offset) {
  op(c, opcode);
  wasm_uleb(c->b, align_log2);
  wasm_uleb(c->b, offset);
  if (is_store(opcode)) fp_cache_note_store(c, offset);
}
static void open_block(Ctx *c) {
  op(c, WASM_OP_BLOCK);
  op(c, WASM_BLOCK_VOID);
  c->depth++;
  fp_cache_open(c);
}
static void open_if(Ctx *c, uint8_t result_type) {
  op(c, WASM_OP_IF);
  op(c, result_type);
  c->depth++;
  fp_cache_open(c);
}
static void else_(Ctx *c) {
  op(c, WASM_OP_ELSE);
  fp_cache_close(c);
}
static void end_(Ctx *c) {
  op(c, WASM_OP_END);
  fp_cache_close(c);
  c->depth--;
}
static void br(Ctx *c, uint32_t level) {
  op(c, WASM_OP_BR);
  wasm_uleb(c->b, c->depth - level);
}
/* The next if/br_if is (un)likely taken: V8 moves unlikely arms out of
 * the hot path (the branch-hinting proposal). JIT_NO_HINTS: none. */
static bool hints_enabled(void) {
  static int enabled = -1;
  if (enabled < 0) enabled = getenv("JIT_NO_HINTS") == NULL;
  return enabled != 0;
}
static void hint(Ctx *c, bool likely) {
  if (c->discover || c->hint_count >= JIT_MAX_HINTS || !hints_enabled()) return;
  c->hint_offset[c->hint_count] = c->b->length - c->body_start;
  c->hint_likely[c->hint_count++] = likely ? 1u : 0u;
}
static void br_if(Ctx *c, uint32_t level) {
  op(c, WASM_OP_BR_IF);
  wasm_uleb(c->b, c->depth - level);
}

/* State fields (the parameter is the state's address). */
static void state_load64(Ctx *c, uint64_t offset) {
  lget(c, L_STATE);
  mem(c, WASM_OP_I64_LOAD, ALIGN_8, offset);
}
/* Stores the i64 in `local` to the state field. */
static void state_store64_local(Ctx *c, uint64_t offset, uint32_t local) {
  lget(c, L_STATE);
  lget(c, local);
  mem(c, WASM_OP_I64_STORE, ALIGN_8, offset);
}

/* Diagnostics: one more in the state's counter at `offset`. */
static void state_count(Ctx *c, uint64_t offset) {
  lget(c, L_STATE);
  state_load64(c, offset);
  i64c(c, 1);
  op(c, WASM_OP_I64_ADD);
  mem(c, WASM_OP_I64_STORE, ALIGN_8, offset);
}

/* 32-bit results are zero-extended. */
static void mask32(Ctx *c) {
  op(c, WASM_OP_I32_WRAP_I64);
  op(c, WASM_OP_I64_EXTEND_I32_U);
}
static void width(Ctx *c, bool sf) {
  if (!sf) mask32(c);
}
static uint64_t width_mask_of(bool sf) { return sf ? ~(uint64_t)0 : MASK32; }

/* ------------------------------------------------------------------ */
/* Guest registers. Field value 31 is XZR or SP by instruction context. */
/* ------------------------------------------------------------------ */

/* Register r (31 = SP) lives in its local in this region (always in the
 * analysis pass, which counts uses for the choice). */
static bool reg_in_local(const Ctx *c, uint32_t r) {
  return c->discover || (c->in_local & (r == REG_ZR ? MASK_SP : (uint64_t)1 << r)) != 0;
}
static uint64_t reg_offset(uint32_t r) { return r == REG_ZR ? OFF_SP : OFF_X(r); }
static void reg_get(Ctx *c, uint32_t r) {
  if (c->discover && c->reg_uses[r] < UINT32_MAX) c->reg_uses[r]++;
  if (reg_in_local(c, r)) {
    lget(c, r == REG_ZR ? L_SP : L_X0 + r);
    return;
  }
  state_load64(c, reg_offset(r));
}
/* Pops the value into register r (31 = SP). */
static void reg_set(Ctx *c, uint32_t r) {
  if (c->discover && c->reg_uses[r] < UINT32_MAX) c->reg_uses[r]++;
  if (reg_in_local(c, r)) {
    lset(c, r == REG_ZR ? L_SP : L_X0 + r);
    return;
  }
  lset(c, L_REGVAL);
  state_store64_local(c, reg_offset(r), L_REGVAL);
}
/* Register r's value into the state (where it may be stale: a local). */
static void reg_to_state(Ctx *c, uint32_t r) {
  if (reg_in_local(c, r)) state_store64_local(c, reg_offset(r), r == REG_ZR ? L_SP : L_X0 + r);
}

static void get_x(Ctx *c, uint32_t r) {
  if (r == REG_ZR) {
    i64c(c, 0);
    return;
  }
  c->used |= (uint64_t)1 << r;
  reg_get(c, r);
}
static void get_xsp(Ctx *c, uint32_t r) {
  if (r != REG_ZR) {
    get_x(c, r);
    return;
  }
  c->used |= MASK_SP;
  reg_get(c, REG_ZR);
}
static void get_xw(Ctx *c, uint32_t r, bool sf) {
  get_x(c, r);
  width(c, sf);
}
/* Pops the value into the register (dropped for XZR). */
static void set_x(Ctx *c, uint32_t r) {
  if (r == REG_ZR) {
    op(c, WASM_OP_DROP);
    return;
  }
  c->known_mask &= ~(1u << r);
  c->predicted_mask &= ~(1u << r);
  c->used |= (uint64_t)1 << r;
  c->written |= (uint64_t)1 << r;
  reg_set(c, r);
}
static void set_xsp(Ctx *c, uint32_t r) {
  if (r != REG_ZR) {
    set_x(c, r);
    return;
  }
  c->used |= MASK_SP;
  c->written |= MASK_SP;
  reg_set(c, REG_ZR);
}
static void flags_observed(Ctx *c) {
  if (c->flag_event == FLAG_EVENT_NONE) c->flag_event = FLAG_EVENT_READ;
}
static void flags_written(Ctx *c) {
  if (c->flag_event == FLAG_EVENT_NONE) c->flag_event = FLAG_EVENT_WRITE;
  c->used |= MASK_NZCV;
  c->written |= MASK_NZCV;
}
static void emit_materialize(Ctx *c);
static void materialize(Ctx *c) {
  emit_materialize(c);
  c->flag_kind = FLAGS_LIVE;
}
/* NZCV as an i32 (materialized first if lazy). */
static void load_flags(Ctx *c) {
  flags_observed(c);
  if (c->flag_kind != FLAGS_LIVE) materialize(c);
  c->used |= MASK_NZCV;
  lget(c, L_NZCV);
}
static void store_flags(Ctx *c) {
  flags_written(c);
  c->flag_kind = FLAGS_LIVE;
  lset(c, L_NZCV);
}

/* ------------------------------------------------------------------ */
/* Spill / reload / exits.                                             */
/* ------------------------------------------------------------------ */

/* x0..x30 and SP sit in the state as 32 consecutive u64s, so registers
 * 2k and 2k+1 move as one v128 when both are needed: every memory64 access
 * in V8 pays a bounds check (about five instructions), and region
 * prologues and epilogues are most of what a short region does. */
#define REG_PAIRS 16u
static void simd(Ctx *c, uint32_t opcode);
static uint32_t pair_local(uint32_t r) { return r == REG_ZR ? L_SP : L_X0 + r; }
static bool reg_in(uint64_t mask, uint32_t r) { return r == REG_ZR ? (mask & MASK_SP) != 0 : (mask & ((uint64_t)1 << r)) != 0; }

static void spill(Ctx *c) {
  for (uint32_t k = 0; k < REG_PAIRS; k++) {
    const uint32_t a = 2u * k, b = a + 1u;
    const bool la = reg_in_local(c, a), lb = reg_in_local(c, b);
    const bool wa = la && reg_in(c->all_written, a), wb = lb && reg_in(c->all_written, b);
    if (!wa && !wb) continue;
    /* A partner that is only read still holds the state's value: storing it back is harmless. */
    if ((wa || (la && reg_in(c->all_used, a))) && (wb || (lb && reg_in(c->all_used, b)))) {
      lget(c, L_STATE);
      lget(c, pair_local(a));
      simd(c, WASM_SIMD_I64X2_SPLAT);
      lget(c, pair_local(b));
      simd(c, WASM_SIMD_I64X2_REPLACE_LANE);
      wasm_u8(c->b, 1);
      simd(c, WASM_SIMD_V128_STORE);
      wasm_uleb(c->b, ALIGN_8);
      wasm_uleb(c->b, OFF_X(a));
      continue;
    }
    if (wa) state_store64_local(c, a == REG_ZR ? OFF_SP : OFF_X(a), pair_local(a));
    if (wb) state_store64_local(c, b == REG_ZR ? OFF_SP : OFF_X(b), pair_local(b));
  }
  if (c->all_written & MASK_NZCV) {
    lget(c, L_STATE);
    lget(c, L_NZCV);
    mem(c, WASM_OP_I32_STORE, ALIGN_4, OFF_PSTATE);
  }
}

static void reload(Ctx *c) {
  for (uint32_t k = 0; k < REG_PAIRS; k++) {
    const uint32_t a = 2u * k, b = a + 1u;
    const bool ua = reg_in_local(c, a) && reg_in(c->all_used, a), ub = reg_in_local(c, b) && reg_in(c->all_used, b);
    if (ua && ub) {
      lget(c, L_STATE);
      simd(c, WASM_SIMD_V128_LOAD);
      wasm_uleb(c->b, ALIGN_8);
      wasm_uleb(c->b, OFF_X(a));
      ltee(c, L_VA);
      simd(c, WASM_SIMD_I64X2_EXTRACT_LANE);
      wasm_u8(c->b, 0);
      lset(c, pair_local(a));
      lget(c, L_VA);
      simd(c, WASM_SIMD_I64X2_EXTRACT_LANE);
      wasm_u8(c->b, 1);
      lset(c, pair_local(b));
      continue;
    }
    if (ua) {
      state_load64(c, OFF_X(a));
      lset(c, pair_local(a));
    }
    if (ub) {
      state_load64(c, b == REG_ZR ? OFF_SP : OFF_X(b));
      lset(c, pair_local(b));
    }
  }
  if (c->all_used & MASK_NZCV) {
    lget(c, L_STATE);
    mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_PSTATE);
    lset(c, L_NZCV);
  }
}

/* The state's cycles_consumed += L_CYC - rest (the value on the stack):
 * pre-counted instructions that have not run are taken back out. */
static void flush_cycles(Ctx *c) {
  lset(c, L_T0);
  lget(c, L_CYC);
  lget(c, L_T0);
  op(c, WASM_OP_I64_SUB);
  lset(c, L_T0);
  lget(c, L_STATE);
  state_load64(c, OFF_CYCLES);
  lget(c, L_T0);
  op(c, WASM_OP_I64_ADD);
  mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_CYCLES);
}

/* L_ROOM from the state: budget - cycles, or 0 once request_stop zeroed
 * the budget under a run already past it (never a wrapped huge room). */
static void compute_room(Ctx *c) {
  state_load64(c, OFF_BUDGET);
  lset(c, L_T0);
  state_load64(c, OFF_CYCLES);
  lset(c, L_T1);
  lget(c, L_T0);
  lget(c, L_T1);
  op(c, WASM_OP_I64_SUB);
  i64c(c, 0);
  lget(c, L_T0);
  lget(c, L_T1);
  op(c, WASM_OP_I64_GT_U);
  op(c, WASM_OP_SELECT);
  lset(c, L_ROOM);
}

/* L_FPENV (refresh_fp_env). */
#define FP_ENV_SLOW 1u
#define FP_ENV_FAST 2u
static void refresh_fp_env(Ctx *c);


/* regs.pc = L_HPC, then the interpreter runs L_HINSN; i32 status on the
 * stack. The state must be spilled and its cycles flushed. */
static void call_interpreter(Ctx *c) {
  state_store64_local(c, OFF_PC, L_HPC);
  lget(c, L_STATE);
  lget(c, L_HINSN);
  op(c, WASM_OP_CALL);
  wasm_uleb(c->b, FUNC_INTERPRET);
  refresh_fp_env(c); /* it may have run MSR FPCR/FPSR */
  fp_cache_forget_all(c);
}

/* This instruction through the interpreter, then return to the
 * dispatcher (the shared $leave handler): terminating instructions, and
 * accesses the inline softmmu and the memory helpers cannot complete -
 * there the interpreter raises the fault exactly as it would have. */
static void leave_via_interpreter(Ctx *c) {
  flags_observed(c);
  emit_materialize(c);
  i64c(c, c->pc);
  lset(c, L_HPC);
  i32c(c, c->insn);
  lset(c, L_HINSN);
  i64c(c, c->block_len - c->index);
  lset(c, L_HREST);
  if (c->link->count_entries) state_count(c, OFF_REGION_EXITS + JIT_EXIT_INTERPRETER * sizeof(uint64_t));
  br(c, LEVEL_LEAVE);
}

/* Leave the function for the PC on the stack (computed targets, calls). */
static void exit_to_stack(Ctx *c, Jit_Exit_Kind kind) {
  lset(c, L_NPC);
  if (c->link->count_entries) state_count(c, OFF_REGION_EXITS + kind * sizeof(uint64_t));
  flags_observed(c);
  emit_materialize(c);
  br(c, LEVEL_EXIT);
}

/* The page table index of `page`, adding it if there is room and its code
 * may be compiled; -1 otherwise. */
static int32_t region_page(Ctx *c, uint64_t page) {
  for (uint32_t i = 0; i < c->page_count; i++) {
    if (c->pages[i].base == page) return (int32_t)i;
  }
  if (!c->discover || c->page_count >= JIT_MAX_REGION_PAGES) return -1;
  const uint32_t *code = c->source->page_code(c->source->context, page);
  if (!code) return -1;
  c->pages[c->page_count].base = page;
  c->pages[c->page_count].code = code;
  return (int32_t)c->page_count++;
}

static int32_t find_block(const Ctx *c, uint64_t pc) {
  for (uint32_t i = 0; i < c->block_count; i++) {
    if (c->blocks[i].pc == pc) return (int32_t)i;
  }
  return -1;
}

/* Is the code at `target` worth copying into every region that calls it?
 * A leaf function or a PLT stub is: within its first few instructions it
 * returns or branches away (RET/BR) without calling anything. So is a
 * slightly larger function whose only calls are to such leaves (managed
 * code's helpers: a getter or two and a GC poll), called tens of millions
 * of times while Celeste loads - every call to it was two region
 * transitions. The scan follows unconditional branches, so a function
 * that tail-jumps through shims (IL2CPP's write barrier: two moves, B, a
 * store, B, the card-marking body) counts as the instructions it runs.
 * Larger callees stay regions of their own - compiled once, not into each
 * caller (measured: inlining every callee doubled module bytes). */
#define JIT_SMALL_CALLEE_INSNS 16u /* A32 (a32_small_callee); A64: small_limit() */
#define BRANCH_REGISTER_MASK 0xFF9FFC1Fu /* BR/RET with any Rn */
#define BR_ENCODING 0xD61F0000u
#define RET_ENCODING 0xD65F0000u
/* The A64 limits for the two forms (JIT 0.5.7; the A32 front end keeps
 * JIT_SMALL_CALLEE_INSNS). Every spanned callee is a copy in each caller,
 * and Unity's main threads are bound by instruction delivery (docs/JIT.md
 * "Where the time goes"): with 4/12 instead of 16/48 Hollow Knight's fight
 * ran 4-5% faster, Nine Sols 2-3%, Silksong's end scene a little, and
 * Celeste loaded as fast. JIT_SMALL_CALLEE_INSNS=N / JIT_SMALL_CALLER_INSNS=N
 * in the environment set others (A/B runs). */
#define SMALL_CALLEE_DEFAULT 4u
#define SMALL_CALLER_DEFAULT 12u
static uint32_t small_limit(bool calls_allowed) {
  static int callee = -1, caller = -1;
  if (callee < 0) {
    const char *a = getenv("JIT_SMALL_CALLEE_INSNS"), *b = getenv("JIT_SMALL_CALLER_INSNS");
    callee = a && atoi(a) > 0 ? atoi(a) : (int)SMALL_CALLEE_DEFAULT;
    caller = b && atoi(b) > 0 ? atoi(b) : (int)SMALL_CALLER_DEFAULT;
  }
  return (uint32_t)(calls_allowed ? caller : callee);
}

static bool small_function(const Ctx *c, uint64_t target, bool calls_allowed) {
  const uint32_t limit = small_limit(calls_allowed);
  uint64_t pc = target, page = 0;
  const uint32_t *code = NULL;
  for (uint32_t n = 0; n < limit; n++, pc += INSN_BYTES) {
    if ((pc & ~(uint64_t)VMM_PAGE_OFFSET_MASK) != page || !code) {
      page = pc & ~(uint64_t)VMM_PAGE_OFFSET_MASK;
      code = (pc & 3u) ? NULL : c->source->page_code(c->source->context, page);
      if (!code) return false;
    }
    const uint32_t insn = code[(pc - page) / INSN_BYTES];
    const uint32_t masked = insn & BRANCH_REGISTER_MASK;
    if (masked == BR_ENCODING || masked == RET_ENCODING) return true;
    if (bits(insn, 30, 26) == 0x05) {
      const uint64_t to = pc + (uint64_t)sign_extend((uint64_t)bits(insn, 25, 0) << 2, 28);
      if (!bit(insn, 31)) { /* B: on at its target */
        pc = to - INSN_BYTES;
        continue;
      }
      if (!calls_allowed || !small_function(c, to, false)) return false; /* BL */
    }
    if ((insn & 0xFFFFFC1Fu) == 0xD63F0000u) return false; /* BLR */
  }
  return false;
}

static bool small_callee(const Ctx *c, uint64_t target) { return small_function(c, target, true); }

/* ------------------------------------------------------------------ */
/* Switches: a table jump that stays in its region.                    */
/* ------------------------------------------------------------------ */

static bool g_switch_regions = SWITCH_REGIONS_DEFAULT;
void jit_set_switch_regions(bool enabled) { __atomic_store_n(&g_switch_regions, enabled, __ATOMIC_RELAXED); }

#define A64_BR_MASK 0xFFFFFC1Fu
#define A64_COND_MASK 0xFF00001Fu
#define A64_B_HI 0x54000008u
#define A64_CMP_IMM_MASK 0x7FC0001Fu /* CMP Rn, #imm12 (no shift), either size */
#define A64_CMP_IMM 0x7100001Fu
#define A64_ADD_MASK 0xFFE00000u
#define A64_ADD_LSL 0x8B000000u      /* ADD Xd, Xn, Xm, LSL #imm6 */
#define A64_ADD_EXTENDED 0x8B200000u /* ADD Xd, Xn, Rm, extend #imm3 */
#define A64_LOAD_INDEX_MASK 0x3F200C00u /* LDR* Rt, [Xn, Rm, extend] */
#define A64_LOAD_INDEX 0x38200800u
#define A64_ADR_MASK 0x9F000000u
#define A64_ADR 0x10000000u
#define A64_ADRP 0x90000000u
#define A64_ADD_IMM_MASK 0xFF800000u
#define A64_ADD_IMM 0x91000000u
#define A64_MOV_MASK 0xFFE0FFE0u
#define A64_MOV 0xAA0003E0u

/* The instruction at `pc`, if it may be compiled. Through page_code, not
 * region_page: looking must not use up one of the region's pages. */
static bool code_word(Ctx *c, uint64_t pc, uint32_t *word) {
  const uint64_t page = pc & ~(uint64_t)VMM_PAGE_OFFSET_MASK;
  if (!c->peek.code || c->peek.base != page) {
    c->peek.base = page;
    c->peek.code = c->source->page_code(c->source->context, page);
    if (!c->peek.code) return false;
  }
  *word = c->peek.code[(pc - page) / INSN_BYTES];
  return true;
}

/* Branches and exceptions: straight-line code ends there. */
static bool ends_run(uint32_t w) {
  return bits(w, 30, 26) == 0x05 || bits(w, 30, 25) == 0x1A || bits(w, 30, 25) == 0x1B || bits(w, 31, 24) == 0x54 ||
         bits(w, 31, 25) == 0x6B || bits(w, 31, 24) == 0xD4;
}

/* May `w` write Xr? A guess is enough: compiled code compares the target
 * it computed with the one it goes to. */
static bool may_write(uint32_t w, uint32_t r) {
  switch (bits(w, 28, 25)) {
  case 0x5: case 0x8: case 0x9: case 0xD: return bits(w, 4, 0) == r; /* data processing */
  case 0x4: case 0x6: case 0xC: case 0xE: break;                     /* loads and stores */
  default: return false;
  }
  const uint32_t form = bits(w, 29, 27);
  const bool pair = form == 5u, single = form == 7u;
  const bool writeback = (pair && bit(w, 23)) || (single && !bit(w, 24) && !bit(w, 21) && bit(w, 10));
  if (writeback && bits(w, 9, 5) == r) return true;
  if (bit(w, 26)) return false; /* SIMD&FP data */
  if (pair) return bit(w, 22) && (bits(w, 4, 0) == r || bits(w, 14, 10) == r);
  if (single && bits(w, 23, 22) == 0) return false; /* a store */
  return bits(w, 4, 0) == r;
}

/* The constant in Xr before `pc`, from its nearest earlier writer by
 * address: that finds a base set before the loop, which known_mask (one
 * block's) cannot. */
static bool switch_base(Ctx *c, uint32_t r, uint64_t pc, uint32_t depth, uint64_t *value) {
  for (uint32_t i = 0; i < SWITCH_BASE_INSNS; i++) {
    uint32_t w;
    pc -= INSN_BYTES;
    if (!code_word(c, pc, &w)) return false;
    if (ends_run(w) || !may_write(w, r)) continue;
    const uint64_t offset = (uint64_t)sign_extend(((uint64_t)bits(w, 23, 5) << 2) | bits(w, 30, 29), 21);
    if ((w & A64_ADR_MASK) == A64_ADR) {
      *value = pc + offset;
      return true;
    }
    if ((w & A64_ADR_MASK) == A64_ADRP) {
      *value = (pc & ~(uint64_t)VMM_PAGE_OFFSET_MASK) + (offset << VMM_PAGE_BITS);
      return true;
    }
    if (depth == 0) return false;
    if ((w & A64_ADD_IMM_MASK) == A64_ADD_IMM) {
      if (!switch_base(c, bits(w, 9, 5), pc, depth - 1u, value)) return false;
      *value += (uint64_t)bits(w, 21, 10) << (bit(w, 22) ? 12u : 0u);
      return true;
    }
    if ((w & A64_MOV_MASK) == A64_MOV) return switch_base(c, bits(w, 20, 16), pc, depth - 1u, value);
    return false;
  }
  return false;
}

/* Does control get from `target` back to `head` by direct branches,
 * without a call? The first such way is kept in `sw`. */
static bool switch_returns(Ctx *c, uint64_t target, uint64_t head, Switch *sw) {
  uint64_t seen[SWITCH_LOOP_BLOCKS], work[SWITCH_LOOP_BLOCKS + 2u];
  uint32_t from[SWITCH_LOOP_BLOCKS], work_from[SWITCH_LOOP_BLOCKS + 2u]; /* the seen block that goes there */
  uint32_t count = 0, depth = 0;
  work_from[depth] = 0;
  work[depth++] = target;
  while (depth) {
    uint64_t pc = work[--depth];
    const uint32_t parent = work_from[depth];
    if (pc == head) {
      if (sw->path_length == 0)
        for (uint32_t i = parent; i != 0; i = from[i]) sw->path[sw->path_length++] = seen[i];
      return true;
    }
    bool known = false;
    for (uint32_t i = 0; i < count; i++) known |= seen[i] == pc;
    if (known) continue;
    if (count == SWITCH_LOOP_BLOCKS) return false;
    const uint32_t self = count++;
    seen[self] = pc;
    from[self] = parent;
    uint32_t w = 0, n = 0;
    while (n < JIT_MAX_BLOCK_INSNS && code_word(c, pc, &w) && !ends_run(w)) {
      n++;
      pc += INSN_BYTES;
    }
    if (n == JIT_MAX_BLOCK_INSNS || !ends_run(w)) continue; /* too long, or not code */
    uint64_t to;
    bool falls = true;
    if (bits(w, 30, 26) == 0x05) { /* B, BL */
      if (bit(w, 31)) continue;
      to = pc + (uint64_t)sign_extend((uint64_t)bits(w, 25, 0) << 2, 28);
      falls = false;
    } else if (bits(w, 30, 25) == 0x1B) { /* TBZ, TBNZ */
      to = pc + (uint64_t)sign_extend((uint64_t)bits(w, 18, 5) << 2, 16);
    } else if (bits(w, 30, 25) == 0x1A || bits(w, 31, 24) == 0x54) { /* CBZ, CBNZ, B.cond */
      to = pc + (uint64_t)sign_extend((uint64_t)bits(w, 23, 5) << 2, 21);
    } else { /* BR, BLR, RET, SVC */
      continue;
    }
    if (depth + 2u > sizeof(work) / sizeof(work[0])) return false;
    work_from[depth] = self;
    work[depth++] = to;
    if (falls) {
      work_from[depth] = self;
      work[depth++] = pc + INSN_BYTES;
    }
  }
  return false;
}

/* The nearest instruction writing Xr in [head, pc), or false. */
static bool switch_writer(Ctx *c, uint32_t r, uint64_t head, uint64_t pc, uint64_t *at, uint32_t *word) {
  while (pc > head) {
    pc -= INSN_BYTES;
    if (!code_word(c, pc, word)) return false;
    if (may_write(*word, r)) {
      *at = pc;
      return true;
    }
  }
  return false;
}

static bool switch_load(uint32_t w) {
  const uint32_t size = bits(w, 31, 30), opc = bits(w, 23, 22), option = bits(w, 15, 13);
  if ((w & A64_LOAD_INDEX_MASK) != A64_LOAD_INDEX || opc == 0) return false;
  if ((size == 3u && opc != 1u) || (size == 2u && opc == 3u)) return false; /* PRFM, undefined */
  return (option == 2u || option == 3u || option == 6u) && (size == 0 || bit(w, 12)); /* scaled by its size */
}

/* A table entry as the load leaves it in its register. */
static uint64_t switch_entry(uint64_t raw, uint32_t load) {
  const uint32_t width = 8u << bits(load, 31, 30), opc = bits(load, 23, 22);
  const uint64_t value = width == 64u ? raw : raw & (((uint64_t)1 << width) - 1u);
  if (opc == 1u) return value;
  const uint64_t extended = (uint64_t)sign_extend(value, width);
  return opc == 2u ? extended : extended & MASK32;
}

/* The second operand of the ADD (shifted or extended register). */
static uint64_t switch_operand(uint64_t value, uint32_t add) {
  if ((add & A64_ADD_MASK) == A64_ADD_LSL) return value << bits(add, 15, 10);
  const uint32_t option = bits(add, 15, 13), width = 8u << (option & 3u);
  if (width < 64u) {
    value &= ((uint64_t)1 << width) - 1u;
    if (option & 4u) value = (uint64_t)sign_extend(value, width);
  }
  return value << bits(add, 12, 10);
}

/* Is `head` the instruction after `CMP Rn, #n; ... B.HI default`, going on
 * straight to a BR through a table of n + 1 code offsets, most of them
 * parts of a loop round `head`? Describes it in `out` (NULL: only asks).
 *
 * The answer depends on the guest's code and its table alone, never on the
 * region being compiled: the region that starts at `head` takes the
 * switch's targets in, and every other region ends before `head`
 * (add_block), so all of them have to agree. */
static bool switch_at(Ctx *c, uint64_t head, Switch *out) {
  static Switch scratch; /* compiles are serialized */
  Switch *sw = out ? out : &scratch;
  uint32_t w, cmp = 0;
  sw->entries = sw->targets = sw->path_length = 0;
  if (!c->switches || (head & (INSN_BYTES - 1u))) return false;
  if (!code_word(c, head - INSN_BYTES, &w) || (w & A64_COND_MASK) != A64_B_HI) return false;

  /* Block 0 holds everything up to the BR only within one page. */
  uint64_t br = head;
  for (uint32_t i = 0;; i++, br += INSN_BYTES) {
    if (i == SWITCH_HEAD_INSNS || ((br ^ head) & ~(uint64_t)VMM_PAGE_OFFSET_MASK)) return false;
    if (!code_word(c, br, &w)) return false;
    if ((w & A64_BR_MASK) == BR_ENCODING) break;
    if (ends_run(w)) return false;
  }
  const uint32_t target_reg = bits(w, 9, 5);

  for (uint32_t i = 2;; i++) { /* the bound */
    if (i > SWITCH_BOUND_INSNS + 1u || !code_word(c, head - i * INSN_BYTES, &cmp) || ends_run(cmp)) return false;
    if ((cmp & A64_CMP_IMM_MASK) == A64_CMP_IMM) break;
  }
  const uint32_t entries = bits(cmp, 21, 10) + 1u;
  if (entries < SWITCH_TARGETS_MIN || entries > SWITCH_ENTRIES_MAX) return false;

  uint64_t add_pc, load_pc;
  uint32_t add, load;
  if (!switch_writer(c, target_reg, head, br, &add_pc, &add)) return false;
  if ((add & A64_ADD_MASK) != A64_ADD_LSL && (add & A64_ADD_MASK) != A64_ADD_EXTENDED) return false;
  uint32_t base_reg = bits(add, 9, 5);
  if (!switch_writer(c, bits(add, 20, 16), head, add_pc, &load_pc, &load) || !switch_load(load)) {
    if ((add & A64_ADD_MASK) != A64_ADD_LSL || bits(add, 15, 10) != 0) return false;
    base_reg = bits(add, 20, 16); /* the operands the other way round */
    if (!switch_writer(c, bits(add, 9, 5), head, add_pc, &load_pc, &load) || !switch_load(load)) return false;
  }
  uint64_t table, base;
  if (!switch_base(c, bits(load, 9, 5), load_pc, SWITCH_BASE_DEPTH, &table)) return false;
  if (!switch_base(c, base_reg, add_pc, SWITCH_BASE_DEPTH, &base)) return false;

  const uint32_t size = 1u << bits(load, 31, 30);
  if (table & (size - 1u)) return false;
  uint64_t pages[JIT_MAX_REGION_PAGES] = {head & ~(uint64_t)VMM_PAGE_OFFSET_MASK};
  uint32_t page_count = 1;
  for (uint32_t k = 0; k < entries; k++) {
    const uint64_t at = table + (uint64_t)k * size;
    uint64_t raw;
    if (!c->source->peek64 || !c->source->peek64(c->source->context, at & ~(uint64_t)7u, &raw)) return false;
    const uint64_t to = base + switch_operand(switch_entry(raw >> ((at & 7u) * 8u), load), add);
    uint32_t t = 0;
    while (t < sw->targets && sw->target[t] != to) t++;
    if (t == sw->targets) {
      const uint64_t page = to & ~(uint64_t)VMM_PAGE_OFFSET_MASK;
      uint32_t p = 0;
      if ((to & (INSN_BYTES - 1u)) || !code_word(c, to, &w)) return false;
      while (p < page_count && pages[p] != page) p++;
      if (p == page_count) {
        if (page_count == JIT_MAX_REGION_PAGES) return false;
        pages[page_count++] = page;
      }
      sw->target[sw->targets++] = to;
    }
    sw->entry[k] = (uint8_t)t;
  }
  if (sw->targets < SWITCH_TARGETS_MIN) return false;
  const uint32_t part = sw->targets / SWITCH_LOOP_PART, wanted = part > SWITCH_LOOP_MIN ? part : SWITCH_LOOP_MIN;
  uint32_t loops = 0;
  for (uint32_t t = 0; t < sw->targets && loops < wanted; t++) loops += switch_returns(c, sw->target[t], head, sw);
  if (loops < wanted) return false;
  sw->load_pc = load_pc;
  sw->br_pc = br;
  sw->index_reg = (uint8_t)bits(load, 20, 16);
  sw->entries = entries;
  return true;
}

/* Adds `pc` as a region block if it can be one; true if it is one. */
static bool add_block(Ctx *c, uint64_t pc) {
  if (pc & 3u) return false;
  if (find_block(c, pc) >= 0) return true;
  if (jit_skipped(pc)) return false;
  if (c->block_count >= c->max_blocks) return false;
  if (c->sw.entries && c->found_insns >= SWITCH_REGION_INSNS) return false;
  if (switch_at(c, pc, NULL)) return false; /* the region that starts there owns the switch */
  if (region_page(c, pc & ~(uint64_t)VMM_PAGE_OFFSET_MASK) < 0) return false;
  Region_Block *block = &c->blocks[c->block_count++];
  memset(block, 0, sizeof(*block)); /* a decoder that gave up may have left one here */
  block->pc = pc;
  return true;
}

static bool set_has(const Block_Set *set, uint32_t b) {
  return (set->word[b / BLOCK_SET_WORD_BITS] >> (b % BLOCK_SET_WORD_BITS)) & 1u;
}
static void set_add(Block_Set *set, uint32_t b) {
  set->word[b / BLOCK_SET_WORD_BITS] |= (uint64_t)1 << (b % BLOCK_SET_WORD_BITS);
}

/* Analysis pass: the current block goes on at `pc`, if that is a block. */
static void note_next(Ctx *c, uint64_t pc) {
  const int32_t m = find_block(c, pc);
  if (m >= 0) set_add(&c->blocks[c->current_block].next, (uint32_t)m);
}

/* Analysis pass: the current block calls the region block at `target`;
 * its RET comes back at `back`, a region block too if it can be. */
static void note_call(Ctx *c, uint64_t target, uint64_t back) {
  const bool returns_here = add_block(c, back);
  if (returns_here) c->blocks[find_block(c, back)].return_site = true;
  if (c->call_count >= JIT_MAX_REGION_BLOCKS) {
    c->calls_lost = true;
    return;
  }
  Region_Call *call = &c->calls[c->call_count++];
  call->from = (uint8_t)c->current_block;
  call->callee = (uint8_t)find_block(c, target);
  call->back = returns_here ? (uint8_t)find_block(c, back) : NO_BLOCK;
}

/* An instruction the compiler does not inline, mid-block: it ends this
 * region block and the shared $helper runs it, then the region goes on
 * with the block after it (if that can be a region block; otherwise
 * through $leave). */
static void helper_and_continue(Ctx *c) {
  const uint64_t next = c->pc + INSN_BYTES;
  if (c->discover) {
    if (add_block(c, next)) c->blocks[c->current_block].helper = true;
    note_next(c, next);
  }
  const int32_t m = find_block(c, next);
  if (m < 0) {
    leave_via_interpreter(c);
    return;
  }
  flags_observed(c);
  emit_materialize(c);
  i64c(c, c->pc);
  lset(c, L_HPC);
  i32c(c, c->insn);
  lset(c, L_HINSN);
  i32c(c, (uint32_t)m);
  lset(c, L_RESUME);
  i64c(c, c->blocks[m].length);
  lset(c, L_HNEXTLEN);
  i64c(c, next);
  lset(c, L_HNEXT);
  i32c(c, c->block_count); /* $helper's dispatch index */
  lset(c, L_IDX);
  br(c, LEVEL_DISPATCH);
}

static void emit_tlb_recheck(Ctx *c);

/* Whether a loop inside a region rereads its room each time round
 * (JIT_LOOP_STOP=0, A/B runs: no). Only with several cores: there
 * request_stop (a better thread woken, a burst's end) zeroes the budget
 * while a region runs, and a region that only read it on entry ran on to
 * the end of the room it started with - up to a whole budget. */
static bool g_loop_stop_set, g_loop_stop;
static bool loop_stop(void) {
  if (!g_loop_stop_set) {
    const char *v = getenv("JIT_LOOP_STOP");
    g_loop_stop = !v || strcmp(v, "0") != 0;
    g_loop_stop_set = true;
  }
  return g_loop_stop && cpu_multicore();
}

/* Control goes to `target`: within the region if it is a region block and
 * its instructions fit the budget, else out. */
static void go_to(Ctx *c, uint64_t target) {
  if (c->discover) flags_observed(c); /* conservatively: the target may read them */
  const int32_t m = c->discover ? -1 : find_block(c, target);
  if (m < 0) {
    i64c(c, target);
    exit_to_stack(c, JIT_EXIT_BRANCH);
    return;
  }
  const uint32_t length = c->blocks[m].length;
  /* Backward (a loop): a stop requested meanwhile ends it here. */
  if (!c->discover && (uint32_t)m <= c->current_block && loop_stop()) compute_room(c);
  lget(c, L_CYC);
  i64c(c, length);
  op(c, WASM_OP_I64_ADD);
  ltee(c, L_T0);
  lget(c, L_ROOM);
  op(c, WASM_OP_I64_GT_U);
  hint(c, false);
  open_if(c, WASM_BLOCK_VOID); /* does not fit: out, the dispatcher interprets it */
  i64c(c, target);
  exit_to_stack(c, JIT_EXIT_BUDGET);
  end_(c);
  lget(c, L_T0);
  lset(c, L_CYC);
  if (c->blocks[m].needs_flags) emit_materialize(c);
  if (!c->discover && c->dispatch_targets > 1u && (uint32_t)m > c->current_block) {
    /* Forward: the blocks nest in order inside the dispatch loop, so the
     * end of block m's label is where its code starts - a plain br, not
     * the loop's br_table (an indirect jump per branch). */
    br(c, LEVEL_DISPATCH + c->dispatch_targets - (uint32_t)m);
    return;
  }
  /* Backward (a loop): the translations are rechecked each time round, as
   * another core's TLB invalidation reaches this one at once on hardware
   * - a loop that sees new data by a plain dependent load, without a
   * fence, must not keep using a page the other core remapped. */
  if (!c->discover && cpu_multicore() && (uint32_t)m <= c->current_block) emit_tlb_recheck(c);
  if (c->block_count > 1u) {
    i32c(c, (uint32_t)m);
    lset(c, L_IDX);
  }
  br(c, LEVEL_DISPATCH);
}

/* The BR of the region's own switch (block 0): the entry its index named
 * picks an arm, and the arm goes on in the region if the target the guest
 * computed is that block. Otherwise - the table was written, the index was
 * another one, the block is not here - on after this, to the exit. */
static void emit_switch(Ctx *c) {
  const Switch *sw = &c->sw;
  uint32_t arm[SWITCH_ENTRIES_MAX], arms = 0;
  for (uint32_t t = 0; t < sw->targets; t++) arm[t] = find_block(c, sw->target[t]) >= 0 ? arms++ : SWITCH_NO_ARM;
  if (!arms) return;
  if (c->flag_kind != FLAGS_LIVE) materialize(c); /* once, not in every arm */
  open_block(c); /* $out */
  const uint32_t out = c->depth;
  for (uint32_t i = 0; i < arms; i++) open_block(c); /* arm 0 innermost */
  lget(c, L_IDX);
  op(c, WASM_OP_BR_TABLE);
  wasm_uleb(c->b, sw->entries);
  for (uint32_t k = 0; k < sw->entries; k++) {
    const uint32_t a = arm[sw->entry[k]];
    wasm_uleb(c->b, a == SWITCH_NO_ARM ? arms : a);
  }
  wasm_uleb(c->b, arms); /* any other index: $out */
  for (uint32_t t = 0; t < sw->targets; t++) {
    if (arm[t] == SWITCH_NO_ARM) continue;
    end_(c);
    lget(c, L_NPC);
    i64c(c, sw->target[t]);
    op(c, WASM_OP_I64_NE);
    hint(c, false);
    br_if(c, out);
    go_to(c, sw->target[t]);
  }
  end_(c); /* $out */
}

/* A direct branch to `target`, which may become a region block. */
static void branch_to(Ctx *c, uint64_t target) {
  if (c->discover) {
    (void)add_block(c, target);
    note_next(c, target);
  }
  go_to(c, target);
}

/* ------------------------------------------------------------------ */
/* Flags and conditions.                                               */
/* ------------------------------------------------------------------ */

#define NZCV_SHIFT_N 31u
#define NZCV_SHIFT_Z 30u
#define NZCV_SHIFT_C 29u
#define NZCV_SHIFT_V 28u

static uint64_t msb_of(bool sf) { return sf ? 63u : 31u; }

/* (L_FR >> msb) as an i32: N. */
static void emit_flag_n(Ctx *c) {
  lget(c, L_FR);
  i64c(c, msb_of(c->flag_sf));
  op(c, WASM_OP_I64_SHR_U);
  op(c, WASM_OP_I32_WRAP_I64);
}
/* ((a ^ r) & (y ^ r)) >> msb as an i32: V of AddWithCarry. */
static void emit_flag_v(Ctx *c) {
  lget(c, L_FA);
  lget(c, L_FR);
  op(c, WASM_OP_I64_XOR);
  lget(c, L_FB);
  lget(c, L_FR);
  op(c, WASM_OP_I64_XOR);
  op(c, WASM_OP_I64_AND);
  i64c(c, msb_of(c->flag_sf));
  op(c, WASM_OP_I64_SHR_U);
  op(c, WASM_OP_I32_WRAP_I64);
}
/* C of AddWithCarry(L_FA, L_FB, flag_carry) as an i32. */
static void emit_flag_c(Ctx *c) {
  if (!c->flag_sf) { /* the 33-bit sum's bit 32 */
    lget(c, L_FA);
    lget(c, L_FB);
    op(c, WASM_OP_I64_ADD);
    if (c->flag_carry == CARRY_ONE) {
      i64c(c, 1);
      op(c, WASM_OP_I64_ADD);
    }
    i64c(c, 32);
    op(c, WASM_OP_I64_SHR_U);
    op(c, WASM_OP_I32_WRAP_I64);
    return;
  }
  lget(c, L_FR);
  lget(c, L_FA);
  op(c, c->flag_carry == CARRY_ONE ? WASM_OP_I64_LE_U : WASM_OP_I64_LT_U);
}

/* L_NZCV from the lazy flags (no change to the compile-time state, so it
 * can sit on one arm of a branch). */
static void emit_materialize(Ctx *c) {
  if (c->flag_kind == FLAGS_LIVE) return;
  if (c->flag_kind == FLAGS_NZ) {
    lget(c, L_NZCV);
    i32c(c, CPU_PSTATE_C | CPU_PSTATE_V);
    op(c, WASM_OP_I32_AND);
    emit_flag_n(c);
    i32c(c, NZCV_SHIFT_N);
    op(c, WASM_OP_I32_SHL);
    op(c, WASM_OP_I32_OR);
    lget(c, L_FR);
    op(c, WASM_OP_I64_EQZ);
    i32c(c, NZCV_SHIFT_Z);
    op(c, WASM_OP_I32_SHL);
    op(c, WASM_OP_I32_OR);
    lset(c, L_NZCV);
    return;
  }
  emit_flag_n(c);
  i32c(c, NZCV_SHIFT_N);
  op(c, WASM_OP_I32_SHL);
  lget(c, L_FR);
  op(c, WASM_OP_I64_EQZ);
  i32c(c, NZCV_SHIFT_Z);
  op(c, WASM_OP_I32_SHL);
  op(c, WASM_OP_I32_OR);
  if (c->flag_kind == FLAGS_ADD) {
    emit_flag_c(c);
    i32c(c, NZCV_SHIFT_C);
    op(c, WASM_OP_I32_SHL);
    op(c, WASM_OP_I32_OR);
    emit_flag_v(c);
    i32c(c, NZCV_SHIFT_V);
    op(c, WASM_OP_I32_SHL);
    op(c, WASM_OP_I32_OR);
  }
  lset(c, L_NZCV);
}

typedef enum Flags_Set {
  FLAGS_UNCHANGED,
  FLAGS_SET_LAZY,  /* record the operands (the usual case) */
  FLAGS_SET_EAGER, /* build NZCV now (on one arm of a branch; carry-in from NZCV) */
} Flags_Set;

/* AddWithCarry(T0, T1, carry): T0 and T1 hold width-masked operands; the
 * width-masked result goes to T2. */
static void emit_add_with_carry(Ctx *c, bool sf, Carry carry, Flags_Set flags) {
  lget(c, L_T0);
  lget(c, L_T1);
  op(c, WASM_OP_I64_ADD);
  if (carry == CARRY_ONE) {
    i64c(c, 1);
    op(c, WASM_OP_I64_ADD);
  } else if (carry == CARRY_FLAG) {
    load_flags(c);
    i32c(c, NZCV_SHIFT_C);
    op(c, WASM_OP_I32_SHR_U);
    i32c(c, 1);
    op(c, WASM_OP_I32_AND);
    op(c, WASM_OP_I64_EXTEND_I32_U);
    op(c, WASM_OP_I64_ADD);
  }
  if (sf) {
    lset(c, L_T2);
  } else {
    ltee(c, L_T3); /* the 33-bit sum: bit 32 is the carry */
    mask32(c);
    lset(c, L_T2);
  }
  if (flags == FLAGS_UNCHANGED) return;
  if (carry == CARRY_FLAG) {
    /* ADCS/SBCS: C = carry out of a + y + C_in, which the lazy form
     * cannot recompute after NZCV changes - build NZCV here. */
    const uint64_t msb = msb_of(sf);
    if (!sf) {
      lget(c, L_T3);
      i64c(c, 32);
      op(c, WASM_OP_I64_SHR_U);
      op(c, WASM_OP_I32_WRAP_I64);
    } else {
      lget(c, L_T2);
      lget(c, L_T0);
      op(c, WASM_OP_I64_LT_U);
      load_flags(c);
      i32c(c, NZCV_SHIFT_C);
      op(c, WASM_OP_I32_SHR_U);
      lget(c, L_T2);
      lget(c, L_T0);
      op(c, WASM_OP_I64_EQ);
      op(c, WASM_OP_I32_AND);
      op(c, WASM_OP_I32_OR);
      i32c(c, 1);
      op(c, WASM_OP_I32_AND);
    }
    i32c(c, NZCV_SHIFT_C);
    op(c, WASM_OP_I32_SHL);
    lget(c, L_T0);
    lget(c, L_T2);
    op(c, WASM_OP_I64_XOR);
    lget(c, L_T1);
    lget(c, L_T2);
    op(c, WASM_OP_I64_XOR);
    op(c, WASM_OP_I64_AND);
    i64c(c, msb);
    op(c, WASM_OP_I64_SHR_U);
    op(c, WASM_OP_I32_WRAP_I64);
    i32c(c, NZCV_SHIFT_V);
    op(c, WASM_OP_I32_SHL);
    op(c, WASM_OP_I32_OR);
    lget(c, L_T2);
    i64c(c, msb);
    op(c, WASM_OP_I64_SHR_U);
    op(c, WASM_OP_I32_WRAP_I64);
    i32c(c, NZCV_SHIFT_N);
    op(c, WASM_OP_I32_SHL);
    op(c, WASM_OP_I32_OR);
    lget(c, L_T2);
    op(c, WASM_OP_I64_EQZ);
    i32c(c, NZCV_SHIFT_Z);
    op(c, WASM_OP_I32_SHL);
    op(c, WASM_OP_I32_OR);
    store_flags(c);
    return;
  }
  lget(c, L_T0);
  lset(c, L_FA);
  lget(c, L_T1);
  lset(c, L_FB);
  lget(c, L_T2);
  lset(c, L_FR);
  flags_written(c);
  c->flag_kind = FLAGS_ADD;
  c->flag_sf = sf;
  c->flag_carry = carry;
  if (flags == FLAGS_SET_EAGER) materialize(c);
}

/* Logical-op flags from the width-masked result in T2: N, Z; C = V = 0. */
static void set_logic_flags(Ctx *c, bool sf) {
  lget(c, L_T2);
  lset(c, L_FR);
  flags_written(c);
  c->flag_kind = FLAGS_LOGIC;
  c->flag_sf = sf;
}

/* NZCV-based ConditionHolds(cond) as a truthy i32, before inversion. */
static void emit_condition_nzcv(Ctx *c, uint32_t cond) {
  switch (cond >> 1) {
  case 0: /* EQ: Z */
    load_flags(c);
    i32c(c, CPU_PSTATE_Z);
    op(c, WASM_OP_I32_AND);
    break;
  case 1: /* CS: C */
    load_flags(c);
    i32c(c, CPU_PSTATE_C);
    op(c, WASM_OP_I32_AND);
    break;
  case 2: /* MI: N */
    load_flags(c);
    i32c(c, CPU_PSTATE_N);
    op(c, WASM_OP_I32_AND);
    break;
  case 3: /* VS: V */
    load_flags(c);
    i32c(c, CPU_PSTATE_V);
    op(c, WASM_OP_I32_AND);
    break;
  case 4: /* HI: C && !Z */
    load_flags(c);
    i32c(c, CPU_PSTATE_C | CPU_PSTATE_Z);
    op(c, WASM_OP_I32_AND);
    i32c(c, CPU_PSTATE_C);
    op(c, WASM_OP_I32_EQ);
    break;
  default: /* GE: N == V, i.e. ((nzcv << 3) ^ nzcv) has bit 31 clear; GT: also !Z */
    load_flags(c);
    i32c(c, NZCV_SHIFT_N - NZCV_SHIFT_V);
    op(c, WASM_OP_I32_SHL);
    load_flags(c);
    op(c, WASM_OP_I32_XOR);
    i32c(c, CPU_PSTATE_N);
    op(c, WASM_OP_I32_AND);
    if ((cond >> 1) == 6) {
      load_flags(c);
      i32c(c, CPU_PSTATE_Z);
      op(c, WASM_OP_I32_AND);
      op(c, WASM_OP_I32_OR);
    }
    op(c, WASM_OP_I32_EQZ);
    break;
  }
}

/* L_FA, then b = ~L_FB (the subtrahend), signed in the width if `sign`. */
static void emit_sub_operands(Ctx *c, bool sign) {
  lget(c, L_FA);
  if (sign && !c->flag_sf) op(c, WASM_OP_I64_EXTEND32_S);
  lget(c, L_FB);
  i64c(c, width_mask_of(c->flag_sf));
  op(c, WASM_OP_I64_XOR);
  if (sign && !c->flag_sf) op(c, WASM_OP_I64_EXTEND32_S);
}

/* L_FR as a signed value in the width. */
static void emit_result_signed(Ctx *c) {
  lget(c, L_FR);
  if (!c->flag_sf) op(c, WASM_OP_I64_EXTEND32_S);
}

/* ConditionHolds(cond) straight from lazy SUBS/CMP operands; false if
 * this kind cannot. Before inversion. */
static bool emit_condition_fused(Ctx *c, uint32_t cond) {
  const uint32_t base = cond >> 1;
  if (c->flag_kind == FLAGS_ADD && c->flag_carry == CARRY_ONE) { /* SUBS: a - b */
    switch (base) {
    case 0: lget(c, L_FR); op(c, WASM_OP_I64_EQZ); return true;                      /* EQ */
    case 1: emit_sub_operands(c, false); op(c, WASM_OP_I64_GE_U); return true;       /* CS: a >= b */
    case 2: emit_flag_n(c); return true;                                              /* MI */
    case 3: emit_flag_v(c); return true;                                              /* VS */
    case 4: emit_sub_operands(c, false); op(c, WASM_OP_I64_GT_U); return true;       /* HI: a > b */
    case 5: emit_sub_operands(c, true); op(c, WASM_OP_I64_GE_S); return true;        /* GE */
    default: emit_sub_operands(c, true); op(c, WASM_OP_I64_GT_S); return true;       /* GT */
    }
  }
  if (c->flag_kind == FLAGS_LOGIC) { /* C = V = 0 */
    switch (base) {
    case 0: lget(c, L_FR); op(c, WASM_OP_I64_EQZ); return true; /* EQ */
    case 1: case 3: case 4: i32c(c, 0); return true;            /* CS, VS, HI */
    case 2: emit_flag_n(c); return true;                         /* MI */
    case 5: emit_flag_n(c); op(c, WASM_OP_I32_EQZ); return true; /* GE: !N */
    default: emit_result_signed(c); i64c(c, 0); op(c, WASM_OP_I64_GT_S); return true; /* GT: r > 0 */
    }
  }
  if (c->flag_kind == FLAGS_ADD || c->flag_kind == FLAGS_NZ) { /* only the result's own flags */
    switch (base) {
    case 0: lget(c, L_FR); op(c, WASM_OP_I64_EQZ); return true;
    case 2: emit_flag_n(c); return true;
    default: return false;
    }
  }
  return false;
}

/* ConditionHolds(cond) as a truthy i32 (non-zero = holds). */
static void emit_condition(Ctx *c, uint32_t cond) {
  if ((cond >> 1) == 7) { /* AL, NV */
    i32c(c, 1);
    return;
  }
  if (!emit_condition_fused(c, cond)) emit_condition_nzcv(c, cond);
  if (cond & 1u) op(c, WASM_OP_I32_EQZ);
}

/* ------------------------------------------------------------------ */
/* Shifts and extends.                                                 */
/* ------------------------------------------------------------------ */

/* ROR of the width-masked value in `local` by a constant. */
static void emit_ror_local(Ctx *c, uint32_t local, uint32_t amount, bool sf) {
  lget(c, local);
  if (amount == 0) return;
  if (sf) {
    i64c(c, amount);
    op(c, WASM_OP_I64_ROTR);
  } else {
    op(c, WASM_OP_I32_WRAP_I64);
    i32c(c, amount);
    op(c, WASM_OP_I32_ROTR);
    op(c, WASM_OP_I64_EXTEND_I32_U);
  }
}

/* ShiftReg(r, type, amount) for a constant amount, width-masked. */
static void emit_shift_reg(Ctx *c, uint32_t r, uint32_t type, uint32_t amount, bool sf) {
  get_xw(c, r, sf);
  if (amount == 0) return;
  switch (type) {
  case 0: /* LSL */
    i64c(c, amount);
    op(c, WASM_OP_I64_SHL);
    width(c, sf);
    break;
  case 1: /* LSR */
    i64c(c, amount);
    op(c, WASM_OP_I64_SHR_U);
    break;
  case 2: /* ASR */
    if (!sf) op(c, WASM_OP_I64_EXTEND32_S);
    i64c(c, amount);
    op(c, WASM_OP_I64_SHR_S);
    width(c, sf);
    break;
  default: /* ROR */
    lset(c, L_T3);
    emit_ror_local(c, L_T3, amount, sf);
    break;
  }
}

/* ExtendReg's extension step (before the shift). */
static void emit_extend(Ctx *c, uint32_t option) {
  switch (option) {
  case 0: i64c(c, 0xFFu); op(c, WASM_OP_I64_AND); break;
  case 1: i64c(c, 0xFFFFu); op(c, WASM_OP_I64_AND); break;
  case 2: mask32(c); break;
  case 4: op(c, WASM_OP_I64_EXTEND8_S); break;
  case 5: op(c, WASM_OP_I64_EXTEND16_S); break;
  case 6: op(c, WASM_OP_I64_EXTEND32_S); break;
  default: break; /* UXTX, SXTX */
  }
}

/* ------------------------------------------------------------------ */
/* Data processing - immediate.                                        */
/* ------------------------------------------------------------------ */

static void know(Ctx *c, uint32_t r, uint64_t value) {
  if (r == REG_ZR) return;
  c->known_mask |= 1u << r;
  c->known_value[r] = value;
}

static bool c_pc_relative(Ctx *c, uint32_t insn) {
  const uint64_t imm = (uint64_t)sign_extend((bits(insn, 23, 5) << 2) | bits(insn, 30, 29), 21);
  const uint64_t value = bit(insn, 31) ? (c->pc & ~(uint64_t)VMM_PAGE_OFFSET_MASK) + (imm << 12) : c->pc + imm;
  i64c(c, value);
  set_x(c, bits(insn, 4, 0));
  know(c, bits(insn, 4, 0), value);
  return true;
}

static bool c_add_sub_immediate(Ctx *c, uint32_t insn) {
  const bool sf = bit(insn, 31), sub = bit(insn, 30), set_flags = bit(insn, 29);
  const uint32_t rn = bits(insn, 9, 5), rd = bits(insn, 4, 0);
  const uint64_t imm = (uint64_t)bits(insn, 21, 10) << (bit(insn, 22) ? 12 : 0);
  if (!set_flags) {
    get_xsp(c, rn);
    i64c(c, imm);
    op(c, sub ? WASM_OP_I64_SUB : WASM_OP_I64_ADD);
    width(c, sf);
    const bool known = sf && rn != REG_ZR && (c->known_mask & (1u << rn));
    const uint64_t value = known ? (sub ? c->known_value[rn] - imm : c->known_value[rn] + imm) : 0;
    set_xsp(c, rd);
    if (known) know(c, rd, value);
    return true;
  }
  get_xsp(c, rn);
  width(c, sf);
  lset(c, L_T0);
  i64c(c, sub ? (~imm & width_mask_of(sf)) : imm);
  lset(c, L_T1);
  emit_add_with_carry(c, sf, sub ? CARRY_ONE : CARRY_ZERO, FLAGS_SET_LAZY);
  lget(c, L_T2);
  set_x(c, rd);
  return true;
}

static bool c_logical_immediate(Ctx *c, uint32_t insn) {
  const bool sf = bit(insn, 31);
  const uint32_t opc = bits(insn, 30, 29), n = bit(insn, 22);
  if (!sf && n) return false;
  uint64_t imm = 0, unused = 0;
  if (!interp_decode_bit_masks(n, bits(insn, 15, 10), bits(insn, 21, 16), true, sf, &imm, &unused)) return false;
  static const uint8_t ops[4] = {WASM_OP_I64_AND, WASM_OP_I64_OR, WASM_OP_I64_XOR, WASM_OP_I64_AND};
  get_x(c, bits(insn, 9, 5));
  i64c(c, imm);
  op(c, ops[opc]);
  width(c, sf);
  lset(c, L_T2);
  if (opc == 3) set_logic_flags(c, sf);
  lget(c, L_T2);
  if (opc == 3) set_x(c, bits(insn, 4, 0));
  else set_xsp(c, bits(insn, 4, 0));
  return true;
}

static bool c_move_wide(Ctx *c, uint32_t insn) {
  const bool sf = bit(insn, 31);
  const uint32_t opc = bits(insn, 30, 29), hw = bits(insn, 22, 21), rd = bits(insn, 4, 0);
  if (opc == 1 || (!sf && hw >= 2)) return false;
  const unsigned shift = hw * 16u;
  const uint64_t imm = (uint64_t)bits(insn, 20, 5) << shift;
  if (opc == 3) { /* MOVK */
    get_x(c, rd);
    i64c(c, ~((uint64_t)0xFFFF << shift));
    op(c, WASM_OP_I64_AND);
    i64c(c, imm);
    op(c, WASM_OP_I64_OR);
    width(c, sf);
  } else {
    i64c(c, (opc == 0 ? ~imm : imm) & width_mask_of(sf));
  }
  set_x(c, rd);
  return true;
}

static bool c_bitfield(Ctx *c, uint32_t insn) {
  const bool sf = bit(insn, 31);
  const uint32_t opc = bits(insn, 30, 29), n = bit(insn, 22);
  const uint32_t immr = bits(insn, 21, 16), imms = bits(insn, 15, 10);
  const uint32_t rn = bits(insn, 9, 5), rd = bits(insn, 4, 0);
  if (opc == 3 || n != (uint32_t)sf) return false;
  if (!sf && ((immr | imms) & 0x20u)) return false;
  uint64_t wmask = 0, tmask = 0;
  if (!interp_decode_bit_masks(n, imms, immr, false, sf, &wmask, &tmask)) return false;
  const bool inzero = opc != 1, extend = opc == 0;
  get_xw(c, rn, sf);
  lset(c, L_T0); /* src */
  /* bot = (dst & ~wmask) | (ROR(src, immr) & wmask) */
  emit_ror_local(c, L_T0, immr, sf);
  i64c(c, wmask);
  op(c, WASM_OP_I64_AND);
  if (!inzero) {
    get_x(c, rd);
    i64c(c, ~wmask);
    op(c, WASM_OP_I64_AND);
    op(c, WASM_OP_I64_OR);
  }
  lset(c, L_T1);
  /* top */
  if (extend) {
    i64c(c, 0);
    lget(c, L_T0);
    i64c(c, imms);
    op(c, WASM_OP_I64_SHR_U);
    i64c(c, 1);
    op(c, WASM_OP_I64_AND);
    op(c, WASM_OP_I64_SUB);
    width(c, sf);
  } else if (inzero) {
    i64c(c, 0);
  } else {
    get_x(c, rd);
  }
  i64c(c, ~tmask);
  op(c, WASM_OP_I64_AND);
  lget(c, L_T1);
  i64c(c, tmask);
  op(c, WASM_OP_I64_AND);
  op(c, WASM_OP_I64_OR);
  width(c, sf);
  set_x(c, rd);
  return true;
}

static bool c_extract(Ctx *c, uint32_t insn) {
  const bool sf = bit(insn, 31);
  const uint32_t op21 = bits(insn, 30, 29), n = bit(insn, 22), o0 = bit(insn, 21);
  const uint32_t lsb = bits(insn, 15, 10);
  if (op21 != 0 || o0 != 0 || n != (uint32_t)sf || (!sf && lsb >= 32u)) return false;
  get_xw(c, bits(insn, 20, 16), sf);
  if (lsb != 0) {
    i64c(c, lsb);
    op(c, WASM_OP_I64_SHR_U);
    get_xw(c, bits(insn, 9, 5), sf);
    i64c(c, (sf ? 64u : 32u) - lsb);
    op(c, WASM_OP_I64_SHL);
    op(c, WASM_OP_I64_OR);
    width(c, sf);
  }
  set_x(c, bits(insn, 4, 0));
  return true;
}

static bool c_dp_immediate(Ctx *c, uint32_t insn) {
  switch (bits(insn, 25, 23)) {
  case 0: case 1: return c_pc_relative(c, insn);
  case 2: return c_add_sub_immediate(c, insn);
  case 4: return c_logical_immediate(c, insn);
  case 5: return c_move_wide(c, insn);
  case 6: return c_bitfield(c, insn);
  case 7: return c_extract(c, insn);
  default: return false;
  }
}

/* ------------------------------------------------------------------ */
/* Data processing - register.                                         */
/* ------------------------------------------------------------------ */

static bool c_logical_shifted(Ctx *c, uint32_t insn) {
  const bool sf = bit(insn, 31), invert = bit(insn, 21);
  const uint32_t opc = bits(insn, 30, 29), amount = bits(insn, 15, 10);
  if (!sf && amount >= 32u) return false;
  static const uint8_t ops[4] = {WASM_OP_I64_AND, WASM_OP_I64_OR, WASM_OP_I64_XOR, WASM_OP_I64_AND};
  get_xw(c, bits(insn, 9, 5), sf);
  emit_shift_reg(c, bits(insn, 20, 16), bits(insn, 23, 22), amount, sf);
  if (invert) {
    i64c(c, width_mask_of(sf));
    op(c, WASM_OP_I64_XOR);
  }
  op(c, ops[opc]);
  lset(c, L_T2);
  if (opc == 3) set_logic_flags(c, sf);
  lget(c, L_T2);
  set_x(c, bits(insn, 4, 0));
  return true;
}

static bool c_add_sub_shifted(Ctx *c, uint32_t insn) {
  const bool sf = bit(insn, 31), sub = bit(insn, 30), set_flags = bit(insn, 29);
  const uint32_t type = bits(insn, 23, 22), amount = bits(insn, 15, 10);
  if (type == 3u || (!sf && amount >= 32u)) return false;
  get_xw(c, bits(insn, 9, 5), sf);
  lset(c, L_T0);
  emit_shift_reg(c, bits(insn, 20, 16), type, amount, sf);
  if (sub) {
    i64c(c, width_mask_of(sf));
    op(c, WASM_OP_I64_XOR);
  }
  lset(c, L_T1);
  emit_add_with_carry(c, sf, sub ? CARRY_ONE : CARRY_ZERO, set_flags ? FLAGS_SET_LAZY : FLAGS_UNCHANGED);
  lget(c, L_T2);
  set_x(c, bits(insn, 4, 0));
  return true;
}

static bool c_add_sub_extended(Ctx *c, uint32_t insn) {
  const bool sf = bit(insn, 31), sub = bit(insn, 30), set_flags = bit(insn, 29);
  const uint32_t shift = bits(insn, 12, 10);
  if (bits(insn, 23, 22) != 0 || shift > 4u) return false;
  get_xsp(c, bits(insn, 9, 5));
  width(c, sf);
  lset(c, L_T0);
  get_x(c, bits(insn, 20, 16));
  emit_extend(c, bits(insn, 15, 13));
  if (shift) {
    i64c(c, shift);
    op(c, WASM_OP_I64_SHL);
  }
  width(c, sf);
  if (sub) {
    i64c(c, width_mask_of(sf));
    op(c, WASM_OP_I64_XOR);
  }
  lset(c, L_T1);
  emit_add_with_carry(c, sf, sub ? CARRY_ONE : CARRY_ZERO, set_flags ? FLAGS_SET_LAZY : FLAGS_UNCHANGED);
  lget(c, L_T2);
  if (set_flags) set_x(c, bits(insn, 4, 0));
  else set_xsp(c, bits(insn, 4, 0));
  return true;
}

static bool c_add_sub_carry(Ctx *c, uint32_t insn) {
  if (bits(insn, 15, 10) != 0) return false;
  const bool sf = bit(insn, 31), sub = bit(insn, 30), set_flags = bit(insn, 29);
  get_xw(c, bits(insn, 9, 5), sf);
  lset(c, L_T0);
  get_xw(c, bits(insn, 20, 16), sf);
  if (sub) {
    i64c(c, width_mask_of(sf));
    op(c, WASM_OP_I64_XOR);
  }
  lset(c, L_T1);
  emit_add_with_carry(c, sf, CARRY_FLAG, set_flags ? FLAGS_SET_EAGER : FLAGS_UNCHANGED);
  lget(c, L_T2);
  set_x(c, bits(insn, 4, 0));
  return true;
}

static bool c_conditional_compare(Ctx *c, uint32_t insn) {
  if (!bit(insn, 29) || bit(insn, 10) || bit(insn, 4)) return false;
  const bool sf = bit(insn, 31), sub = bit(insn, 30), immediate = bit(insn, 11);
  emit_condition(c, bits(insn, 15, 12));
  open_if(c, WASM_BLOCK_VOID);
  get_xw(c, bits(insn, 9, 5), sf);
  lset(c, L_T0);
  if (immediate) i64c(c, bits(insn, 20, 16));
  else get_xw(c, bits(insn, 20, 16), sf);
  if (sub) {
    i64c(c, width_mask_of(sf));
    op(c, WASM_OP_I64_XOR);
  }
  lset(c, L_T1);
  emit_add_with_carry(c, sf, sub ? CARRY_ONE : CARRY_ZERO, FLAGS_SET_EAGER);
  else_(c);
  i32c(c, bits(insn, 3, 0) << NZCV_SHIFT_V);
  store_flags(c);
  end_(c);
  return true;
}

static bool c_conditional_select(Ctx *c, uint32_t insn) {
  if (bit(insn, 29) || bit(insn, 11)) return false;
  const bool sf = bit(insn, 31), else_inv = bit(insn, 30), else_inc = bit(insn, 10);
  get_x(c, bits(insn, 9, 5));
  get_x(c, bits(insn, 20, 16));
  if (else_inv) {
    i64c(c, ~(uint64_t)0);
    op(c, WASM_OP_I64_XOR);
  }
  if (else_inc) {
    i64c(c, 1);
    op(c, WASM_OP_I64_ADD);
  }
  emit_condition(c, bits(insn, 15, 12));
  op(c, WASM_OP_SELECT);
  width(c, sf);
  set_x(c, bits(insn, 4, 0));
  return true;
}

static void shr32(Ctx *c) {
  i64c(c, 32);
  op(c, WASM_OP_I64_SHR_U);
}

/* High 64 bits of T0 * T1 (unsigned, or signed when `is_signed`). */
static void emit_multiply_high(Ctx *c, bool is_signed) {
  lget(c, L_T0);
  mask32(c);
  lget(c, L_T1);
  mask32(c);
  op(c, WASM_OP_I64_MUL);
  shr32(c); /* p0 >> 32 */
  lget(c, L_T0);
  mask32(c);
  lget(c, L_T1);
  shr32(c);
  op(c, WASM_OP_I64_MUL);
  ltee(c, L_T2); /* p1 */
  mask32(c);
  op(c, WASM_OP_I64_ADD);
  lget(c, L_T0);
  shr32(c);
  lget(c, L_T1);
  mask32(c);
  op(c, WASM_OP_I64_MUL);
  ltee(c, L_T3); /* p2 */
  mask32(c);
  op(c, WASM_OP_I64_ADD); /* middle */
  shr32(c);
  lget(c, L_T0);
  shr32(c);
  lget(c, L_T1);
  shr32(c);
  op(c, WASM_OP_I64_MUL); /* p3 */
  op(c, WASM_OP_I64_ADD);
  lget(c, L_T2);
  shr32(c);
  op(c, WASM_OP_I64_ADD);
  lget(c, L_T3);
  shr32(c);
  op(c, WASM_OP_I64_ADD);
  if (!is_signed) return;
  /* hi -= (a < 0 ? b : 0) + (b < 0 ? a : 0) */
  lget(c, L_T1);
  lget(c, L_T0);
  i64c(c, 63);
  op(c, WASM_OP_I64_SHR_S);
  op(c, WASM_OP_I64_AND);
  op(c, WASM_OP_I64_SUB);
  lget(c, L_T0);
  lget(c, L_T1);
  i64c(c, 63);
  op(c, WASM_OP_I64_SHR_S);
  op(c, WASM_OP_I64_AND);
  op(c, WASM_OP_I64_SUB);
}

static bool c_dp_three_source(Ctx *c, uint32_t insn) {
  if (bits(insn, 30, 29) != 0) return false;
  const bool sf = bit(insn, 31), subtract = bit(insn, 15);
  const uint32_t op31 = bits(insn, 23, 21);
  const uint32_t rn = bits(insn, 9, 5), rm = bits(insn, 20, 16), ra = bits(insn, 14, 10), rd = bits(insn, 4, 0);
  if (op31 == 0) { /* MADD / MSUB */
    get_x(c, ra);
    get_xw(c, rn, sf);
    get_xw(c, rm, sf);
    op(c, WASM_OP_I64_MUL);
    op(c, subtract ? WASM_OP_I64_SUB : WASM_OP_I64_ADD);
    width(c, sf);
    set_x(c, rd);
    return true;
  }
  if (!sf) return false;
  switch (op31) {
  case 1: case 5: /* SMADDL/SMSUBL, UMADDL/UMSUBL */
    get_x(c, ra);
    get_x(c, rn);
    if (op31 == 1) op(c, WASM_OP_I64_EXTEND32_S);
    else mask32(c);
    get_x(c, rm);
    if (op31 == 1) op(c, WASM_OP_I64_EXTEND32_S);
    else mask32(c);
    op(c, WASM_OP_I64_MUL);
    op(c, subtract ? WASM_OP_I64_SUB : WASM_OP_I64_ADD);
    set_x(c, rd);
    return true;
  case 2: case 6: /* SMULH, UMULH */
    if (subtract) return false;
    get_x(c, rn);
    lset(c, L_T0);
    get_x(c, rm);
    lset(c, L_T1);
    emit_multiply_high(c, op31 == 2);
    set_x(c, rd);
    return true;
  default:
    return false;
  }
}

/* CRC32 / CRC32C tables (bit-reflected, as the interpreter's crc32_update):
 * byte at a time, crc = (crc >> 8) ^ T[(crc ^ byte) & 0xff]. Built on first
 * use; a racing second build writes the same values. */
#define CRC32_POLY_REFLECTED 0xEDB88320u
#define CRC32C_POLY_REFLECTED 0x82F63B78u
static uint32_t g_crc_tables[2][256];
static const uint32_t *crc_table(bool castagnoli) {
  static bool built;
  if (!__atomic_load_n(&built, __ATOMIC_ACQUIRE)) {
    for (uint32_t t = 0; t < 2u; t++) {
      const uint32_t poly = t ? CRC32C_POLY_REFLECTED : CRC32_POLY_REFLECTED;
      for (uint32_t i = 0; i < 256u; i++) {
        uint32_t crc = i;
        for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (poly & (0u - (crc & 1u)));
        g_crc_tables[t][i] = crc;
      }
    }
    __atomic_store_n(&built, true, __ATOMIC_RELEASE);
  }
  return g_crc_tables[castagnoli ? 1 : 0];
}

/* CRC32{,C}{B,H,W,X}: Wd = crc(Wn, low 1/2/4/8 bytes of Rm). Unrolled
 * table steps instead of leaving through the interpreter (Tears of the
 * Kingdom hashes its resource names with CRC32B: ~390k interpreter
 * round trips per 50k slices). */
static bool c_crc32(Ctx *c, uint32_t insn) {
  const bool sf = bit(insn, 31);
  const uint32_t opcode = bits(insn, 15, 10), size = opcode & 3u;
  if ((size == 3u) != sf) return false; /* undefined: the interpreter raises it */
  const uint64_t table = (uint64_t)(uintptr_t)crc_table((opcode & 4u) != 0);
  get_x(c, bits(insn, 9, 5));
  i64c(c, 0xFFFFFFFFu);
  op(c, WASM_OP_I64_AND);
  lset(c, L_T0); /* crc */
  get_x(c, bits(insn, 20, 16));
  lset(c, L_T1); /* data */
  for (uint32_t i = 0; i < (1u << size); i++) {
    /* T[(crc ^ data >> 8i) & 0xff] */
    lget(c, L_T0);
    lget(c, L_T1);
    if (i) {
      i64c(c, 8u * i);
      op(c, WASM_OP_I64_SHR_U);
    }
    op(c, WASM_OP_I64_XOR);
    i64c(c, 0xFFu);
    op(c, WASM_OP_I64_AND);
    i64c(c, 2u);
    op(c, WASM_OP_I64_SHL);
    i64c(c, table);
    op(c, WASM_OP_I64_ADD);
    mem(c, WASM_OP_I32_LOAD, ALIGN_4, 0);
    op(c, WASM_OP_I64_EXTEND_I32_U);
    /* ^ (crc >> 8) */
    lget(c, L_T0);
    i64c(c, 8u);
    op(c, WASM_OP_I64_SHR_U);
    op(c, WASM_OP_I64_XOR);
    lset(c, L_T0);
  }
  lget(c, L_T0);
  set_x(c, bits(insn, 4, 0));
  return true;
}

static bool c_dp_two_source(Ctx *c, uint32_t insn) {
  if (bit(insn, 29)) return false;
  const bool sf = bit(insn, 31);
  const uint32_t opcode = bits(insn, 15, 10);
  if (opcode >= 0x10u && opcode <= 0x17u) return c_crc32(c, insn);
  get_xw(c, bits(insn, 9, 5), sf);
  lset(c, L_T0);
  get_xw(c, bits(insn, 20, 16), sf);
  lset(c, L_T1);
  switch (opcode) {
  case 0x02: /* UDIV: x / 0 = 0 */
    lget(c, L_T1);
    op(c, WASM_OP_I64_EQZ);
    open_if(c, WASM_TYPE_I64);
    i64c(c, 0);
    else_(c);
    lget(c, L_T0);
    lget(c, L_T1);
    op(c, WASM_OP_I64_DIV_U);
    end_(c);
    break;
  case 0x03: /* SDIV: x / 0 = 0, INT_MIN / -1 = INT_MIN */
    if (!sf) { /* the 32-bit quotient can't overflow in 64 bits */
      lget(c, L_T0);
      op(c, WASM_OP_I64_EXTEND32_S);
      lset(c, L_T0);
      lget(c, L_T1);
      op(c, WASM_OP_I64_EXTEND32_S);
      lset(c, L_T1);
    }
    lget(c, L_T1);
    op(c, WASM_OP_I64_EQZ);
    open_if(c, WASM_TYPE_I64);
    i64c(c, 0);
    else_(c);
    lget(c, L_T1);
    i64c(c, ~(uint64_t)0);
    op(c, WASM_OP_I64_EQ);
    open_if(c, WASM_TYPE_I64);
    i64c(c, 0);
    lget(c, L_T0);
    op(c, WASM_OP_I64_SUB);
    else_(c);
    lget(c, L_T0);
    lget(c, L_T1);
    op(c, WASM_OP_I64_DIV_S);
    end_(c);
    end_(c);
    width(c, sf);
    break;
  case 0x08: case 0x09: case 0x0A: case 0x0B: { /* LSLV, LSRV, ASRV, RORV: amount mod width */
    static const uint8_t ops64[4] = {WASM_OP_I64_SHL, WASM_OP_I64_SHR_U, WASM_OP_I64_SHR_S, WASM_OP_I64_ROTR};
    static const uint8_t ops32[4] = {WASM_OP_I32_SHL, WASM_OP_I32_SHR_U, WASM_OP_I32_SHR_S, WASM_OP_I32_ROTR};
    lget(c, L_T0);
    if (sf) {
      lget(c, L_T1);
      op(c, ops64[opcode - 0x08u]);
    } else {
      op(c, WASM_OP_I32_WRAP_I64);
      lget(c, L_T1);
      op(c, WASM_OP_I32_WRAP_I64);
      op(c, ops32[opcode - 0x08u]);
      op(c, WASM_OP_I64_EXTEND_I32_U);
    }
    break;
  }
  default:
    return false; /* CRC32 & co.: the interpreter */
  }
  set_x(c, bits(insn, 4, 0));
  return true;
}

/* T0 = ((T0 >> k) & mask) | ((T0 & mask) << k): swaps adjacent k-bit fields. */
static void emit_swap_fields(Ctx *c, uint32_t k, uint64_t mask) {
  lget(c, L_T0);
  i64c(c, k);
  op(c, WASM_OP_I64_SHR_U);
  i64c(c, mask);
  op(c, WASM_OP_I64_AND);
  lget(c, L_T0);
  i64c(c, mask);
  op(c, WASM_OP_I64_AND);
  i64c(c, k);
  op(c, WASM_OP_I64_SHL);
  op(c, WASM_OP_I64_OR);
  lset(c, L_T0);
}

/* RBIT/REV16/REV32/REV: field swaps from `first_k` up to the width. */
static void emit_reverse(Ctx *c, uint32_t rn, uint32_t rd, bool sf, uint32_t first_k, uint32_t last_k) {
  static const uint64_t masks[6] = {0x5555555555555555ull, 0x3333333333333333ull, 0x0F0F0F0F0F0F0F0Full,
                                    0x00FF00FF00FF00FFull, 0x0000FFFF0000FFFFull, 0x00000000FFFFFFFFull};
  get_xw(c, rn, sf);
  lset(c, L_T0);
  for (uint32_t i = 0, k = 1; i < 6u; i++, k *= 2u) {
    if (k >= first_k && k <= last_k) emit_swap_fields(c, k, masks[i] & width_mask_of(sf));
  }
  lget(c, L_T0);
  set_x(c, rd);
}

static bool c_dp_one_source(Ctx *c, uint32_t insn) {
  if (bit(insn, 29) || bits(insn, 20, 16) != 0) return false;
  const bool sf = bit(insn, 31);
  const uint32_t rn = bits(insn, 9, 5), rd = bits(insn, 4, 0), width_bits = sf ? 64u : 32u;
  switch (bits(insn, 15, 10)) {
  case 0: emit_reverse(c, rn, rd, sf, 1u, width_bits / 2u); return true;   /* RBIT */
  case 1: emit_reverse(c, rn, rd, sf, 8u, 8u); return true;                 /* REV16 */
  case 2: emit_reverse(c, rn, rd, sf, 8u, 16u); return true;                /* REV32 / REV (W) */
  case 3:                                                                    /* REV (X) */
    if (!sf) return false;
    emit_reverse(c, rn, rd, sf, 8u, 32u);
    return true;
  case 5: /* CLS: CLZ(x ^ (x >> width-1, arithmetic)) - 1 */
    get_x(c, rn);
    if (sf) {
      ltee(c, L_T0);
      lget(c, L_T0);
      i64c(c, 63);
      op(c, WASM_OP_I64_SHR_S);
      op(c, WASM_OP_I64_XOR);
      op(c, WASM_OP_I64_CLZ);
    } else {
      op(c, WASM_OP_I32_WRAP_I64);
      op(c, WASM_OP_I64_EXTEND_I32_U);
      op(c, WASM_OP_I64_EXTEND32_S);
      ltee(c, L_T0);
      lget(c, L_T0);
      i64c(c, 63);
      op(c, WASM_OP_I64_SHR_S);
      op(c, WASM_OP_I64_XOR);
      mask32(c);
      op(c, WASM_OP_I32_WRAP_I64);
      op(c, WASM_OP_I32_CLZ);
      op(c, WASM_OP_I64_EXTEND_I32_U);
    }
    i64c(c, 1);
    op(c, WASM_OP_I64_SUB);
    set_x(c, rd);
    return true;
  case 4: break; /* CLZ, below */
  default: return false;
  }
  get_x(c, rn);
  if (sf) {
    op(c, WASM_OP_I64_CLZ);
  } else {
    op(c, WASM_OP_I32_WRAP_I64);
    op(c, WASM_OP_I32_CLZ);
    op(c, WASM_OP_I64_EXTEND_I32_U);
  }
  set_x(c, bits(insn, 4, 0));
  return true;
}

static bool c_dp_register(Ctx *c, uint32_t insn) {
  if (!bit(insn, 28)) {
    if (!bit(insn, 24)) return c_logical_shifted(c, insn);
    if (!bit(insn, 21)) return c_add_sub_shifted(c, insn);
    return c_add_sub_extended(c, insn);
  }
  if (bit(insn, 24)) return c_dp_three_source(c, insn);
  switch (bits(insn, 23, 21)) {
  case 0: return c_add_sub_carry(c, insn);
  case 2: return c_conditional_compare(c, insn);
  case 4: return c_conditional_select(c, insn);
  case 6: return bit(insn, 30) ? c_dp_one_source(c, insn) : c_dp_two_source(c, insn);
  default: return false;
  }
}

/* ------------------------------------------------------------------ */
/* Loads and stores (general registers).                               */
/* ------------------------------------------------------------------ */

typedef enum Access {
  ACCESS_STORE,
  ACCESS_LOAD_ZERO,
  ACCESS_LOAD_SIGN64,
  ACCESS_LOAD_SIGN32,
  ACCESS_PREFETCH,
} Access;

/* The page tables' walk (vmm_translate_inline) as a module-local function
 * (FUNC_WALK), for the accesses the short ways below cannot serve:
 *   walk(l1, gva, limit, perm) = host address, or 0 if gva is out of
 *   range, (gva & 0xFFF) > limit (the access crosses the page), unmapped
 *   or without `perm`. */
enum { W_L1 = 0, W_ADDR = 1, W_LIMIT = 2, W_PERM = 3, W_HOST = 4 };
static void emit_walk_function(Wasm_Buf *b) {
  static uint8_t scratch[1024];
  Wasm_Buf body = wasm_buf(scratch, sizeof(scratch));
  Ctx w;
  memset(&w, 0, sizeof(w));
  w.b = &body;
  wasm_uleb(&body, 1);
  wasm_uleb(&body, 1);
  wasm_u8(&body, WASM_TYPE_I64); /* W_HOST */
  open_block(&w);                /* $miss */
  lget(&w, W_ADDR);
  i64c(&w, VMM_ADDRESS_SPACE_SIZE);
  op(&w, WASM_OP_I64_GE_U);
  br_if(&w, 1);
  lget(&w, W_ADDR);
  i64c(&w, VMM_PAGE_OFFSET_MASK);
  op(&w, WASM_OP_I64_AND);
  lget(&w, W_LIMIT);
  op(&w, WASM_OP_I64_GT_U);
  br_if(&w, 1);
  lget(&w, W_L1);
  lget(&w, W_ADDR);
  i64c(&w, WALK_L1_SHIFT);
  op(&w, WASM_OP_I64_SHR_U);
  i64c(&w, WALK_ENTRY_LOG2);
  op(&w, WASM_OP_I64_SHL);
  op(&w, WASM_OP_I64_ADD);
  mem(&w, WASM_OP_I64_LOAD, ALIGN_8, 0);
  ltee(&w, W_HOST);
  op(&w, WASM_OP_I64_EQZ);
  br_if(&w, 1);
  lget(&w, W_HOST);
  lget(&w, W_ADDR);
  i64c(&w, WALK_L2_SHIFT);
  op(&w, WASM_OP_I64_SHR_U);
  i64c(&w, WALK_L2_MASK);
  op(&w, WASM_OP_I64_AND);
  op(&w, WASM_OP_I64_ADD);
  mem(&w, WASM_OP_I64_LOAD, ALIGN_8, 0);
  ltee(&w, W_HOST);
  lget(&w, W_PERM);
  op(&w, WASM_OP_I64_AND);
  lget(&w, W_PERM);
  op(&w, WASM_OP_I64_NE); /* every bit of perm (the SP entry asks for read and write) */
  br_if(&w, 1);
  lget(&w, W_HOST);
  i64c(&w, VMM_PTE_HOST_MASK);
  op(&w, WASM_OP_I64_AND);
  lget(&w, W_ADDR);
  i64c(&w, VMM_PAGE_OFFSET_MASK);
  op(&w, WASM_OP_I64_AND);
  op(&w, WASM_OP_I64_OR);
  op(&w, WASM_OP_RETURN);
  end_(&w);
  i64c(&w, 0);
  op(&w, WASM_OP_END);
  wasm_uleb(b, body.length);
  wasm_bytes(b, scratch, body.length);
}

/* How an access finds its host address (emit_walk leaves it in L_HOST, or
 * branches to `slow`): through the flat tables (vmm_flat_table), one load,
 * the same few instructions every time. Accesses through SP go through one
 * remembered page first: a stack frame seldom leaves it, and a register
 * needs no load at all. That page goes from region to region through the
 * state (Jit_State.tlb_*) while the translation generation
 * (vmm_map_generation: every unmap and lost permission) is the one it was
 * found in; each region's prologue checks (emit_tlb_load).
 *
 * Serially that is exact: mappings change only in SVCs, which leave
 * compiled code. With guest threads on several host threads another core
 * may remap while a region runs: the next region sees the new generation,
 * and so does this one after each fence and on each backward branch
 * (emit_tlb_recheck), as hardware's TLB invalidation reaches every core
 * at once. The flat tables are read anew by every access.
 * JIT_NO_TLB=1: SP-based accesses use them too. */
#define TLB_EMPTY ((uint64_t)1 << 63) /* a page base no address matches */
static bool g_no_tlb_set, g_no_tlb;
static bool no_tlb(void) {
  if (!g_no_tlb_set) {
    g_no_tlb = getenv("JIT_NO_TLB") != NULL;
    g_no_tlb_set = true;
  }
  return g_no_tlb;
}
static void emit_walk_call(Ctx *c, uint32_t size, uint32_t perm, uint32_t slow);

/* What an access the inline walk refuses does (it crosses a page, or
 * faults): leave the region and let the interpreter run the instruction
 * whole, nothing of it having happened yet. A helper call that came back
 * here instead (JIT_SLOW_CALLS=1) kept every local alive across it, and V8
 * spills those where the cold code starts - the top of the arm that
 * refills the translation cache: ~21 stores on each miss, and a miss is
 * every few instructions, a crossing next to never. */
static bool slow_access_leaves(void) {
  static int calls = -1;
  if (calls < 0) calls = getenv("JIT_SLOW_CALLS") != NULL;
  return calls == 0;
}
/* After the $slow block of an access: true when that was all. */
static void leave_via_interpreter(Ctx *c);
static bool emit_slow_leave(Ctx *c) {
  if (!slow_access_leaves()) return false;
  leave_via_interpreter(c);
  end_(c); /* $done, or $go */
  return true;
}

/* JIT_TLB_VERIFY=1 (diagnostics): every use of the stack's translation also walks the tables and
 * counts the hits whose translation is no longer current (Jit_State
 * tlb_stale; jit.c reports them). */
static bool tlb_verify(void) {
  static int on = -1;
  if (on < 0) on = getenv("JIT_TLB_VERIFY") != NULL;
  return on != 0;
}
static void emit_tlb_verify(Ctx *c, uint32_t size) {
  open_block(c); /* $match */
  const uint32_t match = c->depth;
  open_block(c); /* $stale: the walk faults now, or finds another page */
  const uint32_t stale = c->depth;
  emit_walk_call(c, size, VMM_PERM_RW, stale);
  lget(c, L_HOST);
  lget(c, L_ADDR);
  lget(c, L_TLB_DELTA);
  op(c, WASM_OP_I64_ADD);
  op(c, WASM_OP_I64_EQ);
  br_if(c, match);
  end_(c); /* $stale */
  state_count(c, OFF_TLB_STALE);
  state_store64_local(c, OFF_TLB_STALE_GVA, L_ADDR);
  lget(c, L_STATE);
  i64c(c, c->pc);
  mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_TLB_STALE_PC);
  end_(c); /* $match */
  lget(c, L_ADDR);
  lget(c, L_TLB_DELTA);
  op(c, WASM_OP_I64_ADD);
  lset(c, L_HOST);
}

/* The exclusive-access watch (cpu.h): an access of `size` bytes whose
 * `local` address (L_ADDR or L_HOST) overlaps the word at `word` takes
 * the slow path, where interp_write notes it. */
static void emit_watch_branch(Ctx *c, uint32_t local, uint64_t word, uint32_t size, uint32_t slow) {
  lget(c, local);
  i64c(c, word - (size - 1u));
  op(c, WASM_OP_I64_SUB);
  i64c(c, size + CPU_WATCH_WORD_BYTES - 1u);
  op(c, WASM_OP_I64_LT_U);
  open_if(c, WASM_BLOCK_VOID);
  br(c, slow);
  end_(c);
}

static void emit_walk_tlb(Ctx *c, uint32_t size, uint32_t perm, uint32_t slow);
static void emit_walk(Ctx *c, uint32_t size, uint32_t perm, uint32_t slow) {
  if (perm == VMM_PERM_W && interp_pc_log_watching()) { /* diagnostics: every store through interp_write */
    br(c, slow);
    return;
  }
  const bool watch = perm == VMM_PERM_W && g_cpu_watch_gva != 0;
  if (watch) emit_watch_branch(c, L_ADDR, g_cpu_watch_gva, size, slow);
  emit_walk_tlb(c, size, perm, slow);
  if (watch && g_cpu_watch_host) emit_watch_branch(c, L_HOST, g_cpu_watch_host, size, slow); /* another mapping of its bytes */
}

/* The call of FUNC_WALK. */
static void emit_walk_call(Ctx *c, uint32_t size, uint32_t perm, uint32_t slow) {
  state_load64(c, OFF_L1);
  lget(c, L_ADDR);
  i64c(c, VMM_PAGE_SIZE - size);
  i64c(c, perm);
  op(c, WASM_OP_CALL);
  wasm_uleb(c->b, FUNC_WALK);
  ltee(c, L_HOST);
  op(c, WASM_OP_I64_EQZ);
  hint(c, false);
  br_if(c, slow);
}

static void emit_flat_walk(Ctx *c, uint32_t size, uint32_t perm, uint32_t slow) {
  open_block(c); /* $done */
  const uint32_t done = c->depth;
  open_block(c); /* $rare: above the tables, across two pages, or not in them */
  /* One comparison: the bits above the tables' reach and those of the
   * offset in the page (a mask one instruction holds on ARM64). */
  lget(c, L_ADDR);
  i64c(c, ~(VMM_FLAT_BYTES - 1u) | VMM_PAGE_OFFSET_MASK);
  op(c, WASM_OP_I64_AND);
  i64c(c, VMM_PAGE_SIZE - size);
  op(c, WASM_OP_I64_GT_U);
  hint(c, false);
  br_if(c, c->depth);
  lget(c, L_ADDR);
  i64c(c, VMM_PAGE_BITS);
  op(c, WASM_OP_I64_SHR_U);
  i64c(c, FLAT_ENTRY_LOG2);
  op(c, WASM_OP_I64_SHL);
  mem(c, WASM_OP_I64_LOAD32_S, FLAT_ENTRY_LOG2, c->link->flat_address[perm == VMM_PERM_W]);
  ltee(c, L_HOST);
  op(c, WASM_OP_I64_EQZ);
  hint(c, false);
  br_if(c, c->depth);
  lget(c, L_ADDR);
  lget(c, L_HOST);
  i64c(c, VMM_PAGE_BITS);
  op(c, WASM_OP_I64_SHL);
  op(c, WASM_OP_I64_ADD);
  lset(c, L_HOST);
  br(c, done);
  end_(c); /* $rare */
  if (c->link->count_entries) state_count(c, OFF_TLB_MISSES);
  emit_walk_call(c, size, perm, slow);
  end_(c); /* $done */
}

static void emit_walk_tlb(Ctx *c, uint32_t size, uint32_t perm, uint32_t slow) {
  if (c->mem_base != REG_SP_BASE || no_tlb()) {
    emit_flat_walk(c, size, perm, slow);
    return;
  }
  c->uses_tlb = true;
  lget(c, L_ADDR);
  lget(c, L_TLB_BASE);
  op(c, WASM_OP_I64_SUB);
  i64c(c, VMM_PAGE_SIZE - size + 1u); /* in the page, and the access does not cross it */
  op(c, WASM_OP_I64_LT_U);
  hint(c, true);
  open_if(c, WASM_BLOCK_VOID);
  lget(c, L_ADDR);
  lget(c, L_TLB_DELTA);
  op(c, WASM_OP_I64_ADD);
  lset(c, L_HOST);
  if (tlb_verify()) emit_tlb_verify(c, size);
  else_(c);
  if (c->link->count_entries) state_count(c, OFF_TLB_MISSES);
  emit_walk_call(c, size, VMM_PERM_RW, slow); /* one entry for loads and stores */
  lget(c, L_ADDR);
  i64c(c, ~(uint64_t)VMM_PAGE_OFFSET_MASK);
  op(c, WASM_OP_I64_AND);
  lset(c, L_TLB_BASE);
  lget(c, L_HOST);
  lget(c, L_ADDR);
  op(c, WASM_OP_I64_SUB);
  lset(c, L_TLB_DELTA);
  /* For the next region, here and not at every exit: the state holds what
   * the locals hold unless a refill changed them. It is valid under the
   * generation emit_tlb_load left in the state, as before. */
  state_store64_local(c, OFF_TLB_BASE, L_TLB_BASE);
  state_store64_local(c, OFF_TLB_DELTA, L_TLB_DELTA);
  end_(c);
}

/* L_HOST = where the `size` bytes at L_ADDR can be loaded from. A refused
 * access leaves through the interpreter (JIT_SLOW_CALLS: a page-crossing
 * one is copied to the state's scratch by jit_helper_read instead). */
static void emit_load_address(Ctx *c, uint32_t size) {
  open_block(c); /* $go */
  const uint32_t go = c->depth;
  open_block(c); /* $slow */
  emit_walk(c, size, VMM_PERM_R, c->depth);
  br(c, go);
  end_(c);
  if (emit_slow_leave(c)) return;
  lget(c, L_STATE);
  lget(c, L_ADDR);
  i32c(c, size);
  op(c, WASM_OP_CALL);
  wasm_uleb(c->b, FUNC_READ);
  op(c, WASM_OP_I32_EQZ);
  hint(c, false);
  open_if(c, WASM_BLOCK_VOID);
  leave_via_interpreter(c);
  end_(c);
  lget(c, L_STATE);
  i64c(c, OFF_SCRATCH);
  op(c, WASM_OP_I64_ADD);
  lset(c, L_HOST);
  end_(c); /* $go */
}

/* Stores x[t] (and x[t2] after it, for a pair) of `size` bytes each at
 * L_ADDR: inline, or through jit_helper_store, which writes nothing
 * unless every page is writable. A fault leaves through the interpreter. */
static void emit_store(Ctx *c, uint32_t size, uint32_t t, bool pair, uint32_t t2);

static uint8_t load_opcode(Access access, uint32_t size) {
  const bool sign = access == ACCESS_LOAD_SIGN64 || access == ACCESS_LOAD_SIGN32;
  switch (size) {
  case 1: return sign ? WASM_OP_I64_LOAD8_S : WASM_OP_I64_LOAD8_U;
  case 2: return sign ? WASM_OP_I64_LOAD16_S : WASM_OP_I64_LOAD16_U;
  case 4: return sign ? WASM_OP_I64_LOAD32_S : WASM_OP_I64_LOAD32_U;
  default: return WASM_OP_I64_LOAD;
  }
}

static uint8_t store_opcode(uint32_t size) {
  switch (size) {
  case 1: return WASM_OP_I64_STORE8;
  case 2: return WASM_OP_I64_STORE16;
  case 4: return WASM_OP_I64_STORE32;
  default: return WASM_OP_I64_STORE;
  }
}

/* Host value -> L_VAL for a load. */
static void emit_host_load(Ctx *c, Access access, uint32_t size, uint64_t offset, uint32_t into) {
  lget(c, L_HOST);
  mem(c, load_opcode(access, size), ALIGN_1, offset);
  if (access == ACCESS_LOAD_SIGN32) mask32(c);
  lset(c, into);
}

#define STORE_SHAPE_PAIR 0x100u /* jit_helper_store: two elements */

static void emit_store(Ctx *c, uint32_t size, uint32_t t, bool pair, uint32_t t2) {
  open_block(c); /* $done */
  const uint32_t done = c->depth;
  open_block(c); /* $slow */
  emit_walk(c, pair ? 2u * size : size, VMM_PERM_W, c->depth);
  lget(c, L_HOST);
  get_x(c, t);
  mem(c, store_opcode(size), ALIGN_1, 0);
  if (pair) {
    lget(c, L_HOST);
    get_x(c, t2);
    mem(c, store_opcode(size), ALIGN_1, size);
  }
  br(c, done);
  end_(c);
  if (emit_slow_leave(c)) return;
  lget(c, L_STATE);
  lget(c, L_ADDR);
  i32c(c, size | (pair ? STORE_SHAPE_PAIR : 0u));
  get_x(c, t);
  if (pair) get_x(c, t2);
  else i64c(c, 0);
  op(c, WASM_OP_CALL);
  wasm_uleb(c->b, FUNC_STORE);
  op(c, WASM_OP_I32_EQZ);
  hint(c, false);
  open_if(c, WASM_BLOCK_VOID);
  leave_via_interpreter(c);
  end_(c);
  end_(c); /* $done */
}

/* One general-register transfer at L_ADDR; L_BASE + `offset` is the
 * written-back base when `wback`. */
static void emit_transfer(Ctx *c, Access access, uint32_t size, uint32_t t, uint32_t n, bool wback, uint64_t offset) {
  if (access == ACCESS_PREFETCH) return;
  const bool store = access == ACCESS_STORE;
  if (store) {
    emit_store(c, size, t, false, 0);
  } else {
    emit_load_address(c, size);
    emit_host_load(c, access, size, 0, L_VAL);
  }
  if (wback) { /* the base update first, then the loaded value wins */
    lget(c, L_BASE);
    i64c(c, offset);
    op(c, WASM_OP_I64_ADD);
    set_xsp(c, n);
  }
  if (!store) {
    lget(c, L_VAL);
    set_x(c, t);
  }
}

/* size/opc -> access kind (decode_single, general registers). */
static bool decode_access(uint32_t size, uint32_t opc, bool allow_prefetch, Access *access) {
  switch (opc) {
  case 0: *access = ACCESS_STORE; return true;
  case 1: *access = ACCESS_LOAD_ZERO; return true;
  case 2:
    if (size == 3) {
      *access = ACCESS_PREFETCH;
      return allow_prefetch;
    }
    *access = ACCESS_LOAD_SIGN64;
    return true;
  default:
    if (size >= 2) return false;
    *access = ACCESS_LOAD_SIGN32;
    return true;
  }
}

static void base_to_locals(Ctx *c, uint32_t n) {
  get_xsp(c, n);
  lset(c, L_BASE);
}

static bool c_single_unsigned_offset(Ctx *c, uint32_t insn) {
  const uint32_t size = bits(insn, 31, 30);
  Access access;
  if (!decode_access(size, bits(insn, 23, 22), true, &access)) return false;
  const uint32_t bytes = 1u << size, n = bits(insn, 9, 5), t = bits(insn, 4, 0);
  if (access == ACCESS_PREFETCH) return true;
  get_xsp(c, n);
  i64c(c, (uint64_t)bits(insn, 21, 10) * bytes);
  op(c, WASM_OP_I64_ADD);
  lset(c, L_ADDR);
  emit_transfer(c, access, bytes, t, n, false, 0);
  /* LDR Xt, [Xn, #imm] from a known address (a PLT stub's GOT slot):
   * remember what is there now, to predict a BR Xt. */
  uint64_t value;
  if (access == ACCESS_LOAD_ZERO && bytes == sizeof(uint64_t) && n != REG_ZR && t != REG_ZR &&
      (c->known_mask & (1u << n)) &&
      c->source->peek64(c->source->context, c->known_value[n] + (uint64_t)bits(insn, 21, 10) * bytes, &value)) {
    c->predicted_mask |= 1u << t;
    c->predicted_value[t] = value;
  }
  return true;
}

static bool c_single_imm9(Ctx *c, uint32_t insn) {
  const uint32_t size = bits(insn, 31, 30), form = bits(insn, 11, 10);
  Access access;
  if (!decode_access(size, bits(insn, 23, 22), form == 0, &access)) return false;
  if (access == ACCESS_PREFETCH) return true;
  const uint32_t n = bits(insn, 9, 5);
  const uint64_t offset = (uint64_t)sign_extend(bits(insn, 20, 12), 9);
  const bool wback = form == 1 || form == 3;
  base_to_locals(c, n);
  lget(c, L_BASE);
  if (form != 1) {
    i64c(c, offset);
    op(c, WASM_OP_I64_ADD);
  }
  lset(c, L_ADDR);
  emit_transfer(c, access, 1u << size, bits(insn, 4, 0), n, wback, offset);
  return true;
}

static bool c_single_register_offset(Ctx *c, uint32_t insn) {
  const uint32_t size = bits(insn, 31, 30), option = bits(insn, 15, 13);
  if (!(option & 2u)) return false;
  Access access;
  if (!decode_access(size, bits(insn, 23, 22), true, &access)) return false;
  if (access == ACCESS_PREFETCH) return true;
  const uint32_t shift = bit(insn, 12) ? size : 0;
  const uint32_t n = bits(insn, 9, 5);
  get_xsp(c, n);
  get_x(c, bits(insn, 20, 16));
  if (option == 2) mask32(c);
  else if (option == 6) op(c, WASM_OP_I64_EXTEND32_S);
  if (shift) {
    i64c(c, shift);
    op(c, WASM_OP_I64_SHL);
  }
  op(c, WASM_OP_I64_ADD);
  lset(c, L_ADDR);
  emit_transfer(c, access, 1u << size, bits(insn, 4, 0), n, false, 0);
  return true;
}

static bool c_load_literal(Ctx *c, uint32_t insn) {
  Access access;
  uint32_t bytes;
  switch (bits(insn, 31, 30)) {
  case 0: access = ACCESS_LOAD_ZERO; bytes = 4; break;
  case 1: access = ACCESS_LOAD_ZERO; bytes = 8; break;
  case 2: access = ACCESS_LOAD_SIGN64; bytes = 4; break;
  default: return true; /* PRFM (literal) */
  }
  i64c(c, c->pc + (uint64_t)sign_extend((uint64_t)bits(insn, 23, 5) << 2, 21));
  lset(c, L_ADDR);
  emit_transfer(c, access, bytes, bits(insn, 4, 0), 0, false, 0);
  return true;
}

static bool c_pair(Ctx *c, uint32_t insn) {
  const uint32_t opc = bits(insn, 31, 30), form = bits(insn, 24, 23);
  const bool load = bit(insn, 22);
  Access access;
  uint32_t bytes;
  switch (opc) {
  case 0: bytes = 4; access = load ? ACCESS_LOAD_ZERO : ACCESS_STORE; break;
  case 1:
    if (!load || form == 0) return false;
    bytes = 4; access = ACCESS_LOAD_SIGN64;
    break;
  case 2: bytes = 8; access = load ? ACCESS_LOAD_ZERO : ACCESS_STORE; break;
  default: return false;
  }
  const uint32_t n = bits(insn, 9, 5), t = bits(insn, 4, 0), t2 = bits(insn, 14, 10);
  const uint64_t offset = (uint64_t)sign_extend(bits(insn, 21, 15), 7) * bytes;
  const bool wback = form == 1 || form == 3;
  base_to_locals(c, n);
  lget(c, L_BASE);
  if (form != 1) {
    i64c(c, offset);
    op(c, WASM_OP_I64_ADD);
  }
  lset(c, L_ADDR);
  if (!load) {
    emit_store(c, bytes, t, true, t2);
  } else {
    emit_load_address(c, 2u * bytes);
    emit_host_load(c, access, bytes, 0, L_VAL);
    emit_host_load(c, access, bytes, bytes, L_VAL2);
  }
  if (wback) {
    lget(c, L_BASE);
    i64c(c, offset);
    op(c, WASM_OP_I64_ADD);
    set_xsp(c, n);
  }
  if (load) {
    lget(c, L_VAL);
    set_x(c, t);
    lget(c, L_VAL2);
    set_x(c, t2);
  }
  return true;
}

/* ------------------------------------------------------------------ */
/* Direct interpreter calls (SIMD&FP).                                 */
/* ------------------------------------------------------------------ */

/* What an instruction executed by a direct call reads or writes besides
 * the vector registers, FPCR and FPSR (which live in the state): those
 * general registers (bit 31 = SP) and NZCV are synchronised around it. */
typedef struct Sync {
  uint64_t regs;
  bool nzcv;
} Sync;

static void sync_x(Sync *sync, uint32_t r) {
  if (r != REG_ZR) sync->regs |= (uint64_t)1 << r;
}
static void sync_xsp(Sync *sync, uint32_t r) { sync->regs |= (uint64_t)1 << r; }

/* The interpreter runs this instruction against the state (jit_helper_
 * simd): the registers in `sync` go to the state first and come back
 * after, every other register stays in its local. The instruction
 * counts as retired inline; one the interpreter refuses (undefined, a
 * fault) leaves through $leave with nothing changed. */
/* `writes`: the one V register the instruction writes (its cached scalar
 * is reloaded, in format `dbl`), or FP_WRITES_UNKNOWN. */
#define FP_WRITES_UNKNOWN UINT32_MAX
static void load_fp(Ctx *c, uint32_t n, bool dbl);
static void emit_direct_call_writing(Ctx *c, const Sync *sync, uint32_t writes, bool dbl);
static void emit_direct_call(Ctx *c, const Sync *sync) { emit_direct_call_writing(c, sync, FP_WRITES_UNKNOWN, false); }
static void emit_direct_call_writing(Ctx *c, const Sync *sync, uint32_t writes, bool dbl) {
  for (uint32_t r = 0; r < REG_ZR; r++) {
    if (sync->regs & ((uint64_t)1 << r)) {
      c->used |= (uint64_t)1 << r;
      reg_to_state(c, r);
    }
  }
  if (sync->regs & MASK_SP) {
    c->used |= MASK_SP;
    reg_to_state(c, REG_ZR);
  }
  if (sync->nzcv) {
    lget(c, L_STATE);
    load_flags(c);
    mem(c, WASM_OP_I32_STORE, ALIGN_4, OFF_PSTATE);
  }
  lget(c, L_STATE);
  i32c(c, c->insn);
  op(c, WASM_OP_CALL);
  wasm_uleb(c->b, FUNC_SIMD);
  refresh_fp_env(c);
  if (writes == FP_WRITES_UNKNOWN) {
    fp_cache_forget_all(c); /* the interpreter wrote V registers through the state */
  } else {
    fp_cache_forget(c, writes);
  }
  hint(c, false);
  open_if(c, WASM_BLOCK_VOID);
  leave_via_interpreter(c);
  end_(c);
  if (writes != FP_WRITES_UNKNOWN) { /* back in its local */
    load_fp(c, writes, dbl);
    op(c, WASM_OP_DROP);
  }
  for (uint32_t r = 0; r < REG_ZR; r++) {
    if (sync->regs & ((uint64_t)1 << r)) {
      state_load64(c, OFF_X(r));
      set_x(c, r);
    }
  }
  if (sync->regs & MASK_SP) {
    state_load64(c, OFF_SP);
    set_xsp(c, REG_ZR);
  }
  if (sync->nzcv) {
    lget(c, L_STATE);
    mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_PSTATE);
    store_flags(c);
  }
}

/* SIMD&FP data processing (op0 x111): the forms that touch general
 * registers or NZCV, mirroring interp_simd_fp's decode. */
static void simd_fp_sync(uint32_t insn, Sync *sync) {
  const uint32_t rn = bits(insn, 9, 5), rd = bits(insn, 4, 0);
  if (bit(insn, 28) && !bit(insn, 30)) { /* scalar floating point (and crypto) */
    if (bit(insn, 29) || bits(insn, 28, 24) < 0x1E) return;
    if (!bit(insn, 24) && (!bit(insn, 21) || bits(insn, 15, 10) == 0)) { /* conversions, FMOV (general) */
      sync_x(sync, rn);
      sync_x(sync, rd);
      return;
    }
    if (bit(insn, 31) || bit(insn, 24) || bits(insn, 14, 10) == 0x10) return;
    if (bits(insn, 13, 10) == 0x8) { /* FCMP, FCMPE */
      sync->nzcv = true;
      return;
    }
    if (bits(insn, 12, 10) == 0x4) return;
    if (bits(insn, 11, 10) == 1 || bits(insn, 11, 10) == 3) sync->nzcv = true; /* FCCMP, FCSEL */
    return;
  }
  /* Advanced SIMD: only the copy group's general forms (DUP, INS, SMOV, UMOV). */
  if (!bit(insn, 28) && bits(insn, 28, 24) == 0x0E && !bit(insn, 21) && bit(insn, 10) && bits(insn, 23, 21) == 0 &&
      !bit(insn, 15) && !bit(insn, 29) && (bits(insn, 14, 11) & 1u)) {
    sync_x(sync, rn);
    sync_x(sync, rd);
  }
}

/* ------------------------------------------------------------------ */
/* Scalar floating point: native fast paths.                           */
/* ------------------------------------------------------------------ */
/*
 * The interpreter's FP is softfloat with ARM semantics and sticky FPSR
 * flags. A wasm f32/f64 operation gives the identical bits and flags
 * when: FPCR is 0 (round to nearest, no FZ, no DN); no NaN is involved;
 * the result is finite and strictly above the smallest normal (no
 * overflow, no underflow - ARM detects tininess before rounding, hence
 * "strictly"); and FPSR.IXC is already set, so an inexact result changes
 * nothing. Anything else - including the first inexact operation of a
 * run - takes the exact path (emit_direct_call into the interpreter),
 * which has not changed any state yet.
 */

#define FP_MIN_NORMAL_D 0x0010000000000000ull
#define FP_INFINITY_D 0x7FF0000000000000ull
#define FP_MIN_NORMAL_S 0x00800000u
#define FP_INFINITY_S 0x7F800000u
#define F32_DEFAULT_NAN 0x7FC00000u
#define F64_DEFAULT_NAN 0x7FF8000000000000ull
#define FP_SIGN_D 0x8000000000000000ull
#define FP_SIGN_S 0x80000000u
#define FPSR_IXC_BIT 4u /* softfloat.h FPSR_IXC */
#define F32_EXTRA_BITS 29u /* f64 fraction bits below an f32's */
#define F32_MIDPOINT (1ull << (F32_EXTRA_BITS - 1u))
/* Truncation bounds (f32/f64 bits): -1, -2^31, 2^31, 2^32, -2^63, 2^63, 2^64. */
#define F32_MINUS_ONE 0xBF800000u
#define F32_MINUS_2_31 0xCF000000u
#define F32_2_31 0x4F000000u
#define F32_2_32 0x4F800000u
#define F64_MINUS_ONE 0xBFF0000000000000ull
#define F64_MINUS_2_63 0xC3E0000000000000ull
#define F64_2_63 0x43E0000000000000ull
#define F64_2_64 0x43F0000000000000ull

static void f64c(Ctx *c, uint64_t bits_value) {
  op(c, WASM_OP_F64_CONST);
  uint8_t raw[sizeof(uint64_t)];
  for (uint32_t i = 0; i < sizeof(raw); i++) raw[i] = (uint8_t)(bits_value >> (8u * i));
  wasm_bytes(c->b, raw, sizeof(raw));
}
static void f32c(Ctx *c, uint32_t bits_value) {
  op(c, WASM_OP_F32_CONST);
  uint8_t raw[sizeof(uint32_t)];
  for (uint32_t i = 0; i < sizeof(raw); i++) raw[i] = (uint8_t)(bits_value >> (8u * i));
  wasm_bytes(c->b, raw, sizeof(raw));
}

/* i32: FPCR == 0. */
static void emit_fpcr_default(Ctx *c) {
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPCR);
  op(c, WASM_OP_I32_EQZ);
}

/* FZ alone (flush-to-zero; TOTK runs with it): a native result is the
 * architectural one whenever no input and no result is subnormal - the
 * only values FZ changes. Fast arms that check that (emit_not_subnormal)
 * pass fz_safe, and a region compiled under FPCR = FZ guards on it
 * instead of FPCR = 0. */
#define FPCR_FZ_ONLY 0x01000000u

/* DN (default NaN) changes only NaN results, and no fz_safe fast arm
 * produces one (each checks its result is a number). TOTK runs much of
 * its code with FZ and DN together (FPCR 0x3000000): 3.5M of 5.1M scalar
 * single-precision helper calls per report at Lookout Landing.
 * (FPCR_DN: softfloat.h.) */

/* i32: FPCR is what the fast arm assumes. */
static void emit_fpcr_mode(Ctx *c, bool fz_safe) {
  if (!fz_safe) {
    emit_fpcr_default(c);
    return;
  }
  /* FPCR 0, DN, and in a region compiled FZ-capable FZ: the not-subnormal
   * checks make all of them exact, so code shared by threads in any of
   * these modes keeps its fast arms. */
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPCR);
  i32c(c, (int32_t)~(FPCR_DN | (c->fz ? FPCR_FZ_ONLY : 0u)));
  op(c, WASM_OP_I32_AND);
  op(c, WASM_OP_I32_EQZ);
}

/* Some thread of the title has run with FPCR = FZ alone: from then on every
 * region compiles FZ-capable guards, whatever FPCR its compiling thread
 * had (Tears of the Kingdom mixes FZ and default threads over shared
 * code: a region compiled under FPCR 0 sent its FZ callers to the exact
 * arm every time). */
static bool g_fz_seen;
void jit_compile_process_ended(void) { __atomic_store_n(&g_fz_seen, false, __ATOMIC_RELAXED); }

/* Under FZ only: AND the i32 on the stack with "local is not subnormal"
 * (zero, normal, infinite or NaN). Nothing when FZ is not compiled in. */
static void and_not_subnormal(Ctx *c, uint32_t local, bool dbl) {
  if (!c->fz) return;
  lget(c, local);
  op(c, dbl ? WASM_OP_F64_ABS : WASM_OP_F32_ABS);
  if (dbl) f64c(c, FP_MIN_NORMAL_D);
  else f32c(c, FP_MIN_NORMAL_S);
  op(c, dbl ? WASM_OP_F64_LT : WASM_OP_F32_LT);
  lget(c, local);
  if (dbl) f64c(c, 0);
  else f32c(c, 0);
  op(c, dbl ? WASM_OP_F64_NE : WASM_OP_F32_NE);
  op(c, WASM_OP_I32_AND);
  op(c, WASM_OP_I32_EQZ);
  op(c, WASM_OP_I32_AND);
}

static void emit_fp_env_ok_as(Ctx *c, bool fz_safe);
static void emit_fp_env_ok_exact_as(Ctx *c, bool fz_safe);
/* i32: FPCR == 0 and FPSR.IXC set. */
static void emit_fp_env_ok(Ctx *c) { emit_fp_env_ok_as(c, false); }
static void emit_fp_env_ok_as(Ctx *c, bool fz_safe) {
  emit_fpcr_mode(c, fz_safe);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPSR);
  i32c(c, FPSR_IXC_BIT);
  op(c, WASM_OP_I32_SHR_U);
  op(c, WASM_OP_I32_AND);
}

/* i32: FPCR == 0 and FPSR.UFC and FPSR.IXC both set - nothing an IEEE
 * result could raise beyond those (no overflow, invalid or division by
 * zero: callers check the result is finite) changes the flags. */
static void emit_fp_underflow_recorded(Ctx *c) {
  emit_fpcr_default(c);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPSR);
  i32c(c, FPSR_UFC | FPSR_IXC);
  op(c, WASM_OP_I32_AND);
  i32c(c, FPSR_UFC | FPSR_IXC);
  op(c, WASM_OP_I32_EQ);
  op(c, WASM_OP_I32_AND);
}

/* L_EXACT: whether the native result needed rounding. */
#define FP_UNKNOWN 0u /* not established: the fast path needs FPSR.IXC already set */
#define FP_EXACT 1u   /* no rounding: the flags stay as they are */
#define FP_INEXACT 2u /* rounded: the exact path would set IXC - fp_note_inexact does */

/* i32: FPCR == 0 and (FPSR.IXC set, or L_EXACT known). With IXC clear an
 * exact result leaves the flags alone and an inexact one sets IXC in the
 * fast arm (fp_note_inexact): neither needs softfloat. */
static void emit_fp_env_ok_exact(Ctx *c) { emit_fp_env_ok_exact_as(c, false); }
static void emit_fp_env_ok_exact_as(Ctx *c, bool fz_safe) {
  emit_fpcr_mode(c, fz_safe);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPSR);
  i32c(c, FPSR_IXC_BIT);
  op(c, WASM_OP_I32_SHR_U);
  lget(c, L_EXACT);
  op(c, WASM_OP_I32_OR); /* bit 0: IXC, or FP_EXACT; FP_INEXACT is bit 1 */
  lget(c, L_EXACT);
  i32c(c, 1);
  op(c, WASM_OP_I32_SHR_U);
  op(c, WASM_OP_I32_OR);
  op(c, WASM_OP_I32_AND);
}

/* L_FPENV: whether FPCR is what fz_safe fast arms assume and FPSR.IXC is
 * set - then every scalar arithmetic fast arm needs only its result
 * checks. Read from the state when a function that has such arms starts
 * and again after anything that may change FPCR or FPSR: MSR runs in the
 * interpreter (refresh_fp_env after its calls), and fast arms only ever
 * set IXC (fp_note_inexact refreshes too). Two loads and branches per FP
 * instruction were a third of jit_bench's scalar FP loop. */
static void refresh_fp_env(Ctx *c) {
  if (!c->uses_fp_env) return;
  emit_fp_env_ok_as(c, true);
  i32c(c, FP_ENV_SLOW);
  op(c, WASM_OP_I32_ADD);
  lset(c, L_FPENV);
}

/* In a fast arm guarded by emit_fp_env_ok_exact: IXC |= (L_EXACT == FP_INEXACT).
 * Branched, not an unconditional read-modify-write: a store to FPSR in every
 * FP instruction chained them all through memory (jit_bench's scalar FP
 * loop: 1.8 -> 0.9 ns per instruction), and once IXC is set the branch is
 * never taken. */
static void fp_note_inexact(Ctx *c) {
  lget(c, L_EXACT);
  i32c(c, FP_INEXACT);
  op(c, WASM_OP_I32_EQ);
  hint(c, false);
  open_if(c, WASM_BLOCK_VOID);
  lget(c, L_STATE);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPSR);
  i32c(c, (int32_t)(1u << FPSR_IXC_BIT));
  op(c, WASM_OP_I32_OR);
  mem(c, WASM_OP_I32_STORE, ALIGN_4, OFF_FPSR);
  refresh_fp_env(c);
  end_(c);
}

/* L_EXACT = the i32 exactness bit on the stack ? FP_EXACT : FP_INEXACT. */
static void set_exactness(Ctx *c) {
  lset(c, L_EXACT);
  i32c(c, FP_INEXACT);
  lget(c, L_EXACT);
  op(c, WASM_OP_I32_SUB);
  lset(c, L_EXACT);
}

/* ---- exactness: whether a native result needed rounding ------------
 * Error-free transformations in f64 (no FMA in wasm): Knuth's TwoSum for
 * sums, Dekker's split product for products. Each pushes an i32, 1 when
 * the operation was exact; 0 means inexact or not known, which keeps the
 * IXC requirement. */

/* The f64 TwoSum error of s = a + b is zero (all finite). */
static void emit_sum_exact64(Ctx *c, uint32_t a, uint32_t b, bool neg_b, uint32_t s) {
  lget(c, s);
  lget(c, a);
  op(c, WASM_OP_F64_SUB);
  lset(c, L_FD4); /* bb = s - a */
  lget(c, a);
  lget(c, s);
  lget(c, L_FD4);
  op(c, WASM_OP_F64_SUB);
  op(c, WASM_OP_F64_SUB); /* a - (s - bb) */
  lget(c, b);
  if (neg_b) op(c, WASM_OP_F64_NEG);
  lget(c, L_FD4);
  op(c, WASM_OP_F64_SUB); /* b - bb */
  op(c, WASM_OP_F64_ADD);
  f64c(c, 0);
  op(c, WASM_OP_F64_EQ);
}

/* Dekker's split: 2^27 + 1, and the magnitudes it is exact for - no
 * overflow in the split, no underflow in the partial products. */
#define DEKKER_SPLITTER 0x41A0000002000000ull /* 134217729.0 */
#define DEKKER_LOW 0x21F0000000000000ull      /* 2^-480 */
#define DEKKER_HIGH 0x5DF0000000000000ull     /* 2^480 */

static void emit_dekker_high(Ctx *c, uint32_t x, uint32_t hi) {
  lget(c, x);
  f64c(c, DEKKER_SPLITTER);
  op(c, WASM_OP_F64_MUL);
  lset(c, L_FD6);
  lget(c, L_FD6);
  lget(c, L_FD6);
  lget(c, x);
  op(c, WASM_OP_F64_SUB);
  op(c, WASM_OP_F64_SUB);
  lset(c, hi);
}

static void emit_in_dekker_range(Ctx *c, uint32_t x) {
  lget(c, x);
  op(c, WASM_OP_F64_ABS);
  f64c(c, DEKKER_LOW);
  op(c, WASM_OP_F64_GT);
  lget(c, x);
  op(c, WASM_OP_F64_ABS);
  f64c(c, DEKKER_HIGH);
  op(c, WASM_OP_F64_LT);
  op(c, WASM_OP_I32_AND);
}

/* i32: x * y is exactly the f64 `p` - meaningful only when both are in
 * Dekker's range (emit_product_range). */
static void emit_product_exact64(Ctx *c, uint32_t x, uint32_t y, uint32_t p) {
  emit_dekker_high(c, x, L_FD4);
  emit_dekker_high(c, y, L_FD5);
  lget(c, L_FD4);
  lget(c, L_FD5);
  op(c, WASM_OP_F64_MUL);
  lget(c, p);
  op(c, WASM_OP_F64_SUB); /* xh*yh - p */
  lget(c, L_FD4);
  lget(c, y);
  lget(c, L_FD5);
  op(c, WASM_OP_F64_SUB);
  op(c, WASM_OP_F64_MUL);
  op(c, WASM_OP_F64_ADD); /* + xh*yl */
  lget(c, x);
  lget(c, L_FD4);
  op(c, WASM_OP_F64_SUB);
  lget(c, L_FD5);
  op(c, WASM_OP_F64_MUL);
  op(c, WASM_OP_F64_ADD); /* + xl*yh */
  lget(c, x);
  lget(c, L_FD4);
  op(c, WASM_OP_F64_SUB);
  lget(c, y);
  lget(c, L_FD5);
  op(c, WASM_OP_F64_SUB);
  op(c, WASM_OP_F64_MUL);
  op(c, WASM_OP_F64_ADD); /* + xl*yl */
  f64c(c, 0);
  op(c, WASM_OP_F64_EQ);
}

static void emit_product_range(Ctx *c, uint32_t x, uint32_t y) {
  emit_in_dekker_range(c, x);
  emit_in_dekker_range(c, y);
  op(c, WASM_OP_I32_AND);
}

static void emit_is_zero(Ctx *c, uint32_t local, bool dbl);

/* L_EXACT for FMUL/FDIV/FADD/FSUB/FNMUL/FSQRT (emit_fp_arith_lane): a, b
 * the operands, r the rounded result, all of the format. */
static void emit_arith_exact(Ctx *c, bool dbl, uint32_t opcode, bool two, uint32_t a, uint32_t b, uint32_t r) {
  if (!dbl) {
    /* Singles widen exactly; sums, products and the checks below are
     * then exact in f64 (or caught by TwoSum). */
    lget(c, a);
    op(c, WASM_OP_F64_PROMOTE_F32);
    lset(c, L_FD2);
    if (two) {
      lget(c, b);
      op(c, WASM_OP_F64_PROMOTE_F32);
      lset(c, L_FD3);
    }
    lget(c, r);
    op(c, WASM_OP_F64_PROMOTE_F32);
    lset(c, L_FD); /* the rounded result, widened */
    if (two && (opcode == 2u || opcode == 3u)) {
      lget(c, L_FD2);
      lget(c, L_FD3);
      op(c, opcode == 2u ? WASM_OP_F64_ADD : WASM_OP_F64_SUB);
      lset(c, L_FD5); /* the f64 sum */
      emit_sum_exact64(c, L_FD2, L_FD3, opcode == 3u, L_FD5);
      lget(c, L_FD);
      lget(c, L_FD5);
      op(c, WASM_OP_F64_EQ);
      op(c, WASM_OP_I32_AND);
    } else if (two && opcode == 1u) { /* r * b == a, or a zero result (0 / inf: r * b is NaN) */
      lget(c, L_FD);
      lget(c, L_FD3);
      op(c, WASM_OP_F64_MUL);
      lget(c, L_FD2);
      op(c, WASM_OP_F64_EQ);
      emit_is_zero(c, L_FD, true);
      op(c, WASM_OP_I32_OR);
    } else if (two) { /* FMUL, FNMUL: r == +-(a * b) */
      lget(c, L_FD2);
      lget(c, L_FD3);
      op(c, WASM_OP_F64_MUL);
      if (opcode == 8u) op(c, WASM_OP_F64_NEG);
      lget(c, L_FD);
      op(c, WASM_OP_F64_EQ);
    } else { /* r * r == a */
      lget(c, L_FD);
      lget(c, L_FD);
      op(c, WASM_OP_F64_MUL);
      lget(c, L_FD2);
      op(c, WASM_OP_F64_EQ);
    }
    set_exactness(c);
    return;
  }
  /* Doubles: a, b and r stay as they are (the fast arm stores r). */
  if (two && (opcode == 2u || opcode == 3u)) {
    emit_sum_exact64(c, a, b, opcode == 3u, r);
    set_exactness(c);
  } else {
    /* FMUL: a*b == r; FNMUL: a*b == -r; FDIV: r*b == a; FSQRT: r*r == a. */
    const bool product_is_r = two && opcode != 1u;
    const uint32_t x = product_is_r ? a : r, y = two ? b : r;
    if (product_is_r) {
      lget(c, r);
      if (opcode == 8u) op(c, WASM_OP_F64_NEG);
    } else {
      lget(c, x);
      lget(c, y);
      op(c, WASM_OP_F64_MUL);
    }
    lset(c, L_FD7);
    emit_product_exact64(c, x, y, L_FD7);
    if (!product_is_r) {
      lget(c, L_FD7);
      lget(c, a);
      op(c, WASM_OP_F64_EQ);
      op(c, WASM_OP_I32_AND);
    }
    set_exactness(c);
    /* Out of Dekker's range: not known. A zero result (the guard admits
     * one only from a zero operand) is exact. */
    lget(c, L_EXACT);
    i32c(c, FP_UNKNOWN);
    emit_product_range(c, x, y);
    op(c, WASM_OP_SELECT);
    lset(c, L_EXACT);
    i32c(c, FP_EXACT);
    lget(c, L_EXACT);
    emit_is_zero(c, r, true);
    op(c, WASM_OP_SELECT);
    lset(c, L_EXACT);
  }
}

/* The scalar in V[n] as f32/f64 on the stack. */
static void load_fp(Ctx *c, uint32_t n, bool dbl) {
  const uint8_t kind = dbl ? FP_CACHE_F64 : FP_CACHE_F32;
  if (c->fp.kind[n] == kind) {
    lget(c, fp_cache_local(n, dbl));
    return;
  }
  lget(c, L_STATE);
  mem(c, dbl ? WASM_OP_F64_LOAD : WASM_OP_F32_LOAD, dbl ? ALIGN_8 : ALIGN_4, OFF_V(n));
  ltee(c, fp_cache_local(n, dbl));
  fp_cache_define(c, n, kind);
}

/* V[d] = the f32/f64 in `local`, the rest of the register zeroed. */
static void store_fp_local(Ctx *c, uint32_t d, bool dbl, uint32_t local) {
  lget(c, L_STATE);
  i64c(c, 0);
  mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_V(d) + V_HIGH_HALF);
  if (!dbl) {
    lget(c, L_STATE);
    i64c(c, 0);
    mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_V(d));
  }
  lget(c, L_STATE);
  lget(c, local);
  mem(c, dbl ? WASM_OP_F64_STORE : WASM_OP_F32_STORE, dbl ? ALIGN_8 : ALIGN_4, OFF_V(d));
  lget(c, local);
  lset(c, fp_cache_local(d, dbl));
  fp_cache_define(c, d, dbl ? FP_CACHE_F64 : FP_CACHE_F32);
}

/* V[d] = the i64 bit pattern on the stack (a scalar of the format), the
 * rest zeroed. */
static void store_fp_bits(Ctx *c, uint32_t d) {
  lset(c, L_T0);
  state_store64_local(c, OFF_V(d), L_T0);
  lget(c, L_STATE);
  i64c(c, 0);
  mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_V(d) + V_HIGH_HALF);
}

/* i32: smallest normal < |local| < infinity (false for NaN). */
static void emit_result_normal(Ctx *c, uint32_t local, bool dbl) {
  lget(c, local);
  op(c, dbl ? WASM_OP_F64_ABS : WASM_OP_F32_ABS);
  if (dbl) f64c(c, FP_MIN_NORMAL_D);
  else f32c(c, FP_MIN_NORMAL_S);
  op(c, dbl ? WASM_OP_F64_GT : WASM_OP_F32_GT);
  lget(c, local);
  op(c, dbl ? WASM_OP_F64_ABS : WASM_OP_F32_ABS);
  if (dbl) f64c(c, FP_INFINITY_D);
  else f32c(c, FP_INFINITY_S);
  op(c, dbl ? WASM_OP_F64_LT : WASM_OP_F32_LT);
  op(c, WASM_OP_I32_AND);
}

/* i32: |local| < infinity (finite, not NaN). Sums and differences are
 * exact whenever they are tiny (zero or subnormal), so finite suffices. */
static void emit_result_finite(Ctx *c, uint32_t local, bool dbl) {
  lget(c, local);
  op(c, dbl ? WASM_OP_F64_ABS : WASM_OP_F32_ABS);
  if (dbl) f64c(c, FP_INFINITY_D);
  else f32c(c, FP_INFINITY_S);
  op(c, dbl ? WASM_OP_F64_LT : WASM_OP_F32_LT);
}

/* i32: local == 0.0 (either sign). */
static void emit_is_zero(Ctx *c, uint32_t local, bool dbl) {
  lget(c, local);
  if (dbl) f64c(c, 0);
  else f32c(c, 0);
  op(c, dbl ? WASM_OP_F64_EQ : WASM_OP_F32_EQ);
}

/* i32: local is +-infinity. */
static void emit_is_inf(Ctx *c, uint32_t local, bool dbl) {
  lget(c, local);
  op(c, dbl ? WASM_OP_F64_ABS : WASM_OP_F32_ABS);
  if (dbl) f64c(c, FP_INFINITY_D);
  else f32c(c, FP_INFINITY_S);
  op(c, dbl ? WASM_OP_F64_EQ : WASM_OP_F32_EQ);
}

/* i32: an f64 that is non-zero but no larger than the smallest f32
 * normal - a fused single result that may underflow. */
#define FP_MIN_NORMAL_S_AS_D 0x3810000000000000ull
static void emit_tiny_single_in_double(Ctx *c, uint32_t local) {
  lget(c, local);
  f64c(c, 0);
  op(c, WASM_OP_F64_NE);
  lget(c, local);
  op(c, WASM_OP_F64_ABS);
  f64c(c, FP_MIN_NORMAL_S_AS_D);
  op(c, WASM_OP_F64_LE);
  op(c, WASM_OP_I32_AND);
}

/* if (guard on the stack) { fast } else { exact direct call }: opens the
 * fast arm; finish with fp_else_exact(). */
static void fp_fast_arm(Ctx *c) {
  hint(c, true);
  open_if(c, WASM_BLOCK_VOID);
}
static void fp_else_exact(Ctx *c, const Sync *sync) {
  jit_note_fast_path(c->insn);
  else_(c);
  emit_direct_call(c, sync);
  end_(c);
}
/* The same for an instruction that writes only the scalar V[d]: both arms
 * leave it in its cached local (the fast arm through store_fp_local). */
static void fp_else_exact_scalar_sync(Ctx *c, const Sync *sync, uint32_t d, bool dbl) {
  jit_note_fast_path(c->insn);
  else_(c);
  emit_direct_call_writing(c, sync, d, dbl);
  end_(c);
  fp_cache_define(c, d, dbl ? FP_CACHE_F64 : FP_CACHE_F32);
}
static void fp_else_exact_scalar(Ctx *c, uint32_t d, bool dbl) {
  Sync none = {0};
  fp_else_exact_scalar_sync(c, &none, d, dbl);
}

static uint32_t fp_result_local(bool dbl) { return dbl ? L_FD : L_FS; }

/* FCVT Sd, Hn. Every half that is not a NaN is a normal single or a
 * zero, and the conversion reads half subnormals whatever FZ says
 * (FPUnpackCV), so it is exact and raises nothing: normal halves and zeros
 * move their bits (exponent rebiased); subnormals, infinities and NaNs,
 * and AHP/DN or a rounding mode in FPCR, take the exact path. */
#define FP_TYPE_HALF 3u
#define FCVT_TO_SINGLE 4u          /* opcode 0001xx: to single */
#define HALF_SIGN 0x8000u
#define HALF_MAGNITUDE 0x7FFFu
#define HALF_EXP_MASK 0x7C00u
#define HALF_TO_SINGLE_BIAS 0x1C000u /* (127 - 15) << 10: the exponent rebiased under the fraction */
#define HALF_TO_SINGLE_SHIFT 13u     /* 23 - 10 fraction bits */
#define HALF_TO_SINGLE_SIGN_SHIFT 16u /* bit 15 -> bit 31 */
static void emit_fcvt_half_to_single(Ctx *c, uint32_t n, uint32_t d) {
  lget(c, L_STATE);
  mem(c, WASM_OP_I64_LOAD16_U, ALIGN_1, OFF_V(n));
  lset(c, L_T1);
  lget(c, L_T1); /* normal: the exponent field neither 0 nor 31 */
  i64c(c, HALF_EXP_MASK);
  op(c, WASM_OP_I64_AND);
  i64c(c, 0);
  op(c, WASM_OP_I64_NE);
  lget(c, L_T1);
  i64c(c, HALF_EXP_MASK);
  op(c, WASM_OP_I64_AND);
  i64c(c, HALF_EXP_MASK);
  op(c, WASM_OP_I64_NE);
  op(c, WASM_OP_I32_AND);
  lget(c, L_T1); /* or a zero */
  i64c(c, HALF_MAGNITUDE);
  op(c, WASM_OP_I64_AND);
  op(c, WASM_OP_I64_EQZ);
  op(c, WASM_OP_I32_OR);
  emit_fpcr_mode(c, true);
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  lget(c, L_T1);
  i64c(c, HALF_SIGN);
  op(c, WASM_OP_I64_AND);
  i64c(c, HALF_TO_SINGLE_SIGN_SHIFT);
  op(c, WASM_OP_I64_SHL);
  lget(c, L_T1);
  i64c(c, HALF_MAGNITUDE);
  op(c, WASM_OP_I64_AND);
  i64c(c, HALF_TO_SINGLE_BIAS);
  op(c, WASM_OP_I64_ADD);
  i64c(c, HALF_TO_SINGLE_SHIFT);
  op(c, WASM_OP_I64_SHL);
  i64c(c, 0);
  lget(c, L_T1);
  i64c(c, HALF_MAGNITUDE);
  op(c, WASM_OP_I64_AND);
  i64c(c, 0);
  op(c, WASM_OP_I64_NE);
  op(c, WASM_OP_SELECT);
  op(c, WASM_OP_I64_OR);
  op(c, WASM_OP_I32_WRAP_I64);
  op(c, WASM_OP_F32_REINTERPRET_I32);
  lset(c, L_FS);
  store_fp_local(c, d, false, L_FS);
  fp_else_exact_scalar(c, d, false);
}

static void emit_fp_arith(Ctx *c, bool dbl, uint32_t opcode, bool two, uint32_t n, uint32_t m, uint32_t d);
static void emit_is_snan(Ctx *c, uint32_t local, bool dbl);

/* FSQRT. Of a negative number: the default NaN, raising IOC; of a NaN:
 * its quiet form (DN: the default NaN), a signalling one raising IOC.
 * Native when that raises nothing new (IOC already set, or a quiet NaN):
 * TOTK takes square roots of negatives and NaNs all the time (fp_sqrt was
 * 2-3% of each guest core at Lookout Landing). Otherwise the arithmetic
 * paths. V[n] is loaded first so its cached copy is defined on both arms. */
#define F32_QUIET_BIT 0x00400000u
#define F64_QUIET_BIT 0x0008000000000000ull
static void emit_fsqrt(Ctx *c, bool dbl, uint32_t n, uint32_t d) {
  const uint32_t a = dbl ? L_FD2 : L_FS2, r = fp_result_local(dbl);
  const uint8_t eq = dbl ? WASM_OP_F64_EQ : WASM_OP_F32_EQ;
  load_fp(c, n, dbl);
  lset(c, a);
  lget(c, a); /* raises IOC: a negative number or a signalling NaN... */
  if (dbl) f64c(c, 0);
  else f32c(c, 0);
  op(c, dbl ? WASM_OP_F64_LT : WASM_OP_F32_LT);
  emit_is_snan(c, a, dbl);
  op(c, WASM_OP_I32_OR);
  lget(c, L_STATE); /* ...which changes nothing once IOC is set */
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPSR);
  i32c(c, FPSR_IOC);
  op(c, WASM_OP_I32_AND);
  op(c, WASM_OP_I32_AND);
  lget(c, a); /* or raises nothing: a quiet NaN */
  lget(c, a);
  op(c, eq);
  op(c, WASM_OP_I32_EQZ);
  emit_is_snan(c, a, dbl);
  op(c, WASM_OP_I32_EQZ);
  op(c, WASM_OP_I32_AND);
  op(c, WASM_OP_I32_OR);
  and_not_subnormal(c, a, dbl); /* FZ: a negative subnormal is -0 (and IDC) */
  emit_fpcr_mode(c, true);
  op(c, WASM_OP_I32_AND);
  hint(c, false);
  open_if(c, WASM_BLOCK_VOID);
  /* the default NaN for a number or under DN, else the NaN made quiet */
  if (dbl) i64c(c, F64_DEFAULT_NAN);
  else i32c(c, (int32_t)F32_DEFAULT_NAN);
  lget(c, a);
  if (dbl) {
    op(c, WASM_OP_I64_REINTERPRET_F64);
    i64c(c, F64_QUIET_BIT);
    op(c, WASM_OP_I64_OR);
  } else {
    op(c, WASM_OP_I32_REINTERPRET_F32);
    i32c(c, (int32_t)F32_QUIET_BIT);
    op(c, WASM_OP_I32_OR);
  }
  lget(c, a);
  lget(c, a);
  op(c, eq);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPCR);
  i32c(c, (int32_t)FPCR_DN);
  op(c, WASM_OP_I32_AND);
  op(c, WASM_OP_I32_OR);
  op(c, WASM_OP_SELECT);
  op(c, dbl ? WASM_OP_F64_REINTERPRET_I64 : WASM_OP_F32_REINTERPRET_I32);
  lset(c, r);
  store_fp_local(c, d, dbl, r);
  else_(c);
  emit_fp_arith(c, dbl, 0, false, n, 0, d);
  end_(c);
  fp_cache_define(c, d, dbl ? FP_CACHE_F64 : FP_CACHE_F32); /* both arms left it there */
}

/* FMUL, FDIV, FADD, FSUB, FNMUL, and FSQRT (two = false). */
/* Scalar FP arithmetic; `m_lane`: the element of V[m] (by-element forms). */
static void emit_fp_arith_lane(Ctx *c, bool dbl, uint32_t opcode, bool two, uint32_t n, uint32_t m, uint32_t m_lane,
                               uint32_t d) {
  static const uint8_t ops64[4] = {WASM_OP_F64_MUL, WASM_OP_F64_DIV, WASM_OP_F64_ADD, WASM_OP_F64_SUB};
  static const uint8_t ops32[4] = {WASM_OP_F32_MUL, WASM_OP_F32_DIV, WASM_OP_F32_ADD, WASM_OP_F32_SUB};
  const uint32_t r = fp_result_local(dbl), a = dbl ? L_FD2 : L_FS2, b = dbl ? L_FD3 : L_FS3;
  load_fp(c, n, dbl);
  ltee(c, a);
  if (two) {
    if (m_lane == 0) {
      load_fp(c, m, dbl);
    } else {
      lget(c, L_STATE);
      mem(c, dbl ? WASM_OP_F64_LOAD : WASM_OP_F32_LOAD, dbl ? ALIGN_8 : ALIGN_4,
          OFF_V(m) + m_lane * (dbl ? sizeof(uint64_t) : sizeof(uint32_t)));
    }
    ltee(c, b);
    const uint32_t k = opcode == 8u ? 0u : opcode;
    op(c, dbl ? ops64[k] : ops32[k]);
    if (opcode == 8u) op(c, dbl ? WASM_OP_F64_NEG : WASM_OP_F32_NEG); /* FNMUL: -(a*b), after rounding */
  } else {
    op(c, dbl ? WASM_OP_F64_SQRT : WASM_OP_F32_SQRT);
  }
  lset(c, r);
  if (two && (opcode == 2u || opcode == 3u)) { /* FADD, FSUB: any finite result is exact or merely inexact */
    emit_result_finite(c, r, dbl);
    and_not_subnormal(c, r, dbl); /* FZ would flush it */
  } else { /* normal, or an exact zero: x*0, 0/x, sqrt(+-0) */
    emit_result_normal(c, r, dbl);
    emit_is_zero(c, r, dbl);
    if (!two) {
      /* sqrt: a zero result means a zero input */
    } else if (opcode == 1u) {
      emit_is_zero(c, a, dbl);
      op(c, WASM_OP_I32_AND);
    } else {
      emit_is_zero(c, a, dbl);
      emit_is_zero(c, b, dbl);
      op(c, WASM_OP_I32_OR);
      op(c, WASM_OP_I32_AND);
    }
    op(c, WASM_OP_I32_OR);
  }
  and_not_subnormal(c, a, dbl);
  if (two) and_not_subnormal(c, b, dbl);
  /* One branch in the usual case - FPCR as assumed and IXC already set,
   * where exactness changes nothing; otherwise exactness and the state's
   * environment decide between the fast arm and softfloat. */
  c->uses_fp_env = true;
  ltee(c, L_EXACT); /* the result checks, for the second arm */
  /* Or an infinite result from an infinite input (not the divisor: x/0
   * raises DZC): exact and raising nothing - TOTK computes with
   * infinities all the time (~1M helper calls per report). Or, but for
   * FDIV, an overflow once OFC and IXC are both recorded: round to nearest
   * (the FPCR guard) gives the infinity and nothing new is raised (TOTK's
   * FMULs overflowing: ~540k per report). Only with IXC already set: the
   * exactness checks below do not cover infinities. */
  emit_is_inf(c, r, dbl);
  emit_is_inf(c, a, dbl);
  if (two && opcode != 1u) {
    emit_is_inf(c, b, dbl);
    op(c, WASM_OP_I32_OR);
    lget(c, L_STATE);
    mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPSR);
    i32c(c, FPSR_OFC | FPSR_IXC);
    op(c, WASM_OP_I32_AND);
    i32c(c, FPSR_OFC | FPSR_IXC);
    op(c, WASM_OP_I32_EQ);
    op(c, WASM_OP_I32_OR);
  }
  op(c, WASM_OP_I32_AND);
  and_not_subnormal(c, a, dbl);
  if (two) and_not_subnormal(c, b, dbl);
  op(c, WASM_OP_I32_OR);
  lget(c, L_FPENV);
  i32c(c, FP_ENV_FAST);
  op(c, WASM_OP_I32_EQ);
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  store_fp_local(c, d, dbl, r);
  else_(c);
  lget(c, L_EXACT);
  emit_arith_exact(c, dbl, opcode, two, a, b, r);
  emit_fp_env_ok_exact_as(c, true);
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  store_fp_local(c, d, dbl, r);
  fp_note_inexact(c);
  fp_else_exact_scalar(c, d, dbl);
  end_(c);
  fp_cache_define(c, d, dbl ? FP_CACHE_F64 : FP_CACHE_F32); /* every arm left it there */
}

static void emit_fp_arith(Ctx *c, bool dbl, uint32_t opcode, bool two, uint32_t n, uint32_t m, uint32_t d) {
  emit_fp_arith_lane(c, dbl, opcode, two, n, m, 0, d);
}

/* ---- fused multiply-add by the host's own --------------------------- */

#define F64_HALF 0x3FE0000000000000ull
#define F32_HALF 0x3F000000u
static bool g_fused_madd; /* jit_set_fused_madd */
void jit_set_fused_madd(bool fused) { __atomic_store_n(&g_fused_madd, fused, __ATOMIC_RELAXED); }
static bool host_fuses(void) { return __atomic_load_n(&g_fused_madd, __ATOMIC_RELAXED); }

static void emit_lane_normal(Ctx *c, uint32_t local, bool dbl);
static void emit_lane_zero(Ctx *c, uint32_t local, bool dbl);
static void emit_all_lanes(Ctx *c, bool q);
static void and_lanes_not_subnormal(Ctx *c, uint32_t local, bool dbl);

/* From this magnitude on, an addend that a product cancels to a rounded
 * zero cancelled exactly: the exact sum is a multiple of the product's
 * last bit, 48 (106) places below the addend's first, and that is above
 * what rounds to zero. */
#define F32_CANCELS_EXACTLY 0x0D800000u           /* 2^-100 */
#define F64_CANCELS_EXACTLY 0x03F0000000000000ull /* 2^-960 */

/* L_VR = L_VD + L_VA * L_VB, or L_VD - L_VA * L_VB (`subtract`), rounded
 * once, and an i32: every lane (`q`: or the lower half's) is the
 * architecture's result and raises at most Inexact. A lane passes when it
 * is normal, or zero and exact; NaNs, infinities and tiny results are for
 * softfloat, and so, under FZ, are subnormal inputs. */
static void emit_host_fused(Ctx *c, bool dbl, bool subtract, bool q) {
  lget(c, L_VA);
  lget(c, L_VB);
  lget(c, L_VD);
  if (dbl) simd(c, subtract ? WASM_SIMD_F64X2_RELAXED_NMADD : WASM_SIMD_F64X2_RELAXED_MADD);
  else simd(c, subtract ? WASM_SIMD_F32X4_RELAXED_NMADD : WASM_SIMD_F32X4_RELAXED_MADD);
  lset(c, L_VR);
  emit_lane_normal(c, L_VR, dbl);
  emit_lane_zero(c, L_VR, dbl);
  lget(c, L_VD);
  simd(c, dbl ? WASM_SIMD_F64X2_ABS : WASM_SIMD_F32X4_ABS);
  if (dbl) f64c(c, F64_CANCELS_EXACTLY);
  else f32c(c, F32_CANCELS_EXACTLY);
  simd(c, dbl ? WASM_SIMD_F64X2_SPLAT : WASM_SIMD_F32X4_SPLAT);
  simd(c, dbl ? WASM_SIMD_F64X2_GE : WASM_SIMD_F32X4_GE);
  emit_lane_zero(c, L_VA, dbl);
  simd(c, WASM_SIMD_V128_OR);
  emit_lane_zero(c, L_VB, dbl);
  simd(c, WASM_SIMD_V128_OR);
  simd(c, WASM_SIMD_V128_AND);
  simd(c, WASM_SIMD_V128_OR);
  and_lanes_not_subnormal(c, L_VA, dbl);
  and_lanes_not_subnormal(c, L_VB, dbl);
  and_lanes_not_subnormal(c, L_VD, dbl);
  emit_all_lanes(c, q);
}

static void splat_to(Ctx *c, bool dbl, uint32_t local) {
  simd(c, dbl ? WASM_SIMD_F64X2_SPLAT : WASM_SIMD_F32X4_SPLAT);
  lset(c, local);
}

/* The scalar forms, addend + n*m with o1 negating the addend and o0 != o1
 * the product: in every lane. Arguments as emit_fp_fused_single_as's. */
static void emit_fp_host_fused(Ctx *c, bool dbl, bool o1, bool o0, uint32_t n, uint32_t m, uint32_t m_lane, uint32_t a,
                               uint64_t addend_bits, bool halve, uint32_t d) {
  if (addend_bits && dbl) f64c(c, addend_bits);
  else if (addend_bits) f32c(c, (uint32_t)addend_bits);
  else load_fp(c, a, dbl);
  if (o1) op(c, dbl ? WASM_OP_F64_NEG : WASM_OP_F32_NEG);
  splat_to(c, dbl, L_VD);
  load_fp(c, n, dbl);
  splat_to(c, dbl, L_VA);
  if (m_lane == 0) {
    load_fp(c, m, dbl);
  } else {
    lget(c, L_STATE);
    mem(c, dbl ? WASM_OP_F64_LOAD : WASM_OP_F32_LOAD, dbl ? ALIGN_8 : ALIGN_4,
        OFF_V(m) + m_lane * (dbl ? sizeof(uint64_t) : sizeof(uint32_t)));
  }
  splat_to(c, dbl, L_VB);
  emit_host_fused(c, dbl, o0 != o1, true);
  emit_fp_env_ok_as(c, true);
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  const uint32_t r = fp_result_local(dbl);
  lget(c, L_VR);
  simd(c, dbl ? WASM_SIMD_F64X2_EXTRACT_LANE : WASM_SIMD_F32X4_EXTRACT_LANE);
  wasm_u8(c->b, 0);
  if (halve) { /* exact: 3 - n*m is no smaller than its last bit, far from tiny */
    if (dbl) f64c(c, F64_HALF);
    else f32c(c, F32_HALF);
    op(c, dbl ? WASM_OP_F64_MUL : WASM_OP_F32_MUL);
  }
  lset(c, r);
  store_fp_local(c, d, dbl, r);
  fp_else_exact_scalar(c, d, dbl);
}

/* Single-precision FMADD/FMSUB/FNMADD/FNMSUB: addend + n*m in f64 (the
 * product is exact there, the sum rounds once), then to f32 - the same
 * as one rounding unless the f64 sum sits exactly on an f32 midpoint.
 * FZ-safe (Silksong runs with FZ: every FMADD took softfloat): no input
 * subnormal, and the result is never tiny. */
#define F64_ONE 0x3FF0000000000000ull
/* The addend is S[a], or (FRECPS, FRSQRTS) the f64 constant `addend_bits`
 * when that is non-zero; `halve` halves the sum (FRSQRTS), exactly in f64
 * - the f32 rounding is then of the same bits, as the result is not tiny.
 * `m_lane`: the element of V[m] (by-element forms). */
static void emit_fp_fused_single_as(Ctx *c, bool o1, bool o0, uint32_t n, uint32_t m, uint32_t m_lane, uint32_t a,
                                    uint64_t addend_bits, bool halve, uint32_t d) {
  if (addend_bits) {
    f64c(c, addend_bits);
  } else {
    load_fp(c, a, false);
    op(c, WASM_OP_F64_PROMOTE_F32);
  }
  ltee(c, L_FD2);
  if (o1) op(c, WASM_OP_F64_NEG);
  lset(c, L_FD6); /* the addend */
  load_fp(c, n, false);
  op(c, WASM_OP_F64_PROMOTE_F32);
  ltee(c, L_FD3);
  if (o0 != o1) op(c, WASM_OP_F64_NEG);
  if (m_lane == 0) {
    load_fp(c, m, false);
  } else {
    lget(c, L_STATE);
    mem(c, WASM_OP_F32_LOAD, ALIGN_4, OFF_V(m) + m_lane * sizeof(uint32_t));
  }
  op(c, WASM_OP_F64_PROMOTE_F32);
  ltee(c, L_FD4);
  op(c, WASM_OP_F64_MUL);
  ltee(c, L_FD7); /* the product, exact */
  lget(c, L_FD6);
  op(c, WASM_OP_F64_ADD);
  const uint32_t sum = halve ? L_FD5 : L_FD;
  if (halve) {
    ltee(c, L_FD5);
    f64c(c, F64_HALF);
    op(c, WASM_OP_F64_MUL);
  }
  ltee(c, L_FD);
  op(c, WASM_OP_F32_DEMOTE_F64);
  lset(c, L_FS);
  emit_result_finite(c, L_FS, false); /* finite, and not tiny unless exactly zero */
  emit_tiny_single_in_double(c, L_FD);
  op(c, WASM_OP_I32_EQZ);
  op(c, WASM_OP_I32_AND);
  if (c->fz) { /* FZ would flush a subnormal input (the result is already not tiny) */
    for (uint32_t local = L_FD2; local <= L_FD4; local++) {
      emit_tiny_single_in_double(c, local);
      op(c, WASM_OP_I32_EQZ);
      op(c, WASM_OP_I32_AND);
    }
  }
  /* Not on an f32 midpoint - or on one exactly: an exact f64 sum rounds
   * to the f32 the fused operation gives (half to even), only a rounded
   * one could round twice. Sums of floats of similar size sit on
   * midpoints often (Silksong's FMADDs all took softfloat without this). */
  lget(c, sum);
  op(c, WASM_OP_I64_REINTERPRET_F64);
  i64c(c, (1ull << F32_EXTRA_BITS) - 1u);
  op(c, WASM_OP_I64_AND);
  i64c(c, F32_MIDPOINT);
  op(c, WASM_OP_I64_NE);
  emit_sum_exact64(c, L_FD6, L_FD7, false, sum);
  op(c, WASM_OP_I32_OR);
  op(c, WASM_OP_I32_AND);
  emit_fp_env_ok_as(c, true);
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  store_fp_local(c, d, false, L_FS);
  fp_else_exact_scalar(c, d, false);
}

/* FRECPS / FRSQRTS (scalar, single): 2 - n*m and (3 - n*m) / 2, fused.
 * inf * 0 (2.0 or 1.5, no IOC) makes a NaN here: the helper takes it. */
#define F32_TWO_BITS 0x40000000u
#define F32_THREE_BITS 0x40400000u
#define F64_TWO_BITS 0x4000000000000000ull
#define F64_THREE_BITS 0x4008000000000000ull
static bool c_simd_scalar_step(Ctx *c, uint32_t insn) {
  const bool dbl = bit(insn, 22);
  if ((insn & 0xFF20FC00u) != 0x5E20FC00u || (dbl && !host_fuses())) return false;
  const bool rsqrt = bit(insn, 23);
  const uint32_t n = bits(insn, 9, 5), m = bits(insn, 20, 16), d = bits(insn, 4, 0);
  if (host_fuses()) {
    const uint64_t addend = dbl ? (rsqrt ? F64_THREE_BITS : F64_TWO_BITS) : rsqrt ? F32_THREE_BITS : F32_TWO_BITS;
    emit_fp_host_fused(c, dbl, false, true, n, m, 0, 0, addend, rsqrt, d);
    return true;
  }
  emit_fp_fused_single_as(c, false, true, n, m, 0, 0, rsqrt ? F64_THREE_BITS : F64_TWO_BITS, rsqrt, d);
  return true;
}

/* FMAX/FMIN/FMAXNM/FMINNM without NaNs and with FPCR 0: the result is
 * one operand, unchanged and unrounded, no flags; wasm's min/max order
 * -0 below +0 as ARM does. NaNs (and FZ) take the exact path. */
static void emit_fp_min_max(Ctx *c, bool dbl, bool min, uint32_t n, uint32_t m, uint32_t d) {
  const uint32_t a = dbl ? L_FD2 : L_FS2, b = dbl ? L_FD3 : L_FS3, r = fp_result_local(dbl);
  load_fp(c, n, dbl);
  lset(c, a);
  load_fp(c, m, dbl);
  lset(c, b);
  lget(c, a);
  lget(c, b);
  if (dbl) op(c, min ? WASM_OP_F64_MIN : WASM_OP_F64_MAX);
  else op(c, min ? WASM_OP_F32_MIN : WASM_OP_F32_MAX);
  lset(c, r);
  lget(c, a);
  lget(c, a);
  op(c, dbl ? WASM_OP_F64_EQ : WASM_OP_F32_EQ);
  lget(c, b);
  lget(c, b);
  op(c, dbl ? WASM_OP_F64_EQ : WASM_OP_F32_EQ);
  op(c, WASM_OP_I32_AND);
  and_not_subnormal(c, a, dbl);
  and_not_subnormal(c, b, dbl);
  emit_fpcr_mode(c, true);
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  store_fp_local(c, d, dbl, r);
  fp_else_exact_scalar(c, d, dbl);
}

/* FCMP/FCMPE (and with #0.0): NZCV from an ordered compare. */
/* i32: local holds a signalling NaN. */
#define FP_SNAN_TEST_S 0x7FC00000u /* exponent and quiet bit */
#define FP_SNAN_TEST_D 0x7FF8000000000000ull
#define FP_FRACTION_S 0x007FFFFFu
#define FP_FRACTION_D 0x000FFFFFFFFFFFFFull
static void emit_is_snan(Ctx *c, uint32_t local, bool dbl) {
  if (dbl) {
    lget(c, local);
    op(c, WASM_OP_I64_REINTERPRET_F64);
    lset(c, L_T1);
    lget(c, L_T1);
    i64c(c, FP_SNAN_TEST_D);
    op(c, WASM_OP_I64_AND);
    i64c(c, FP_INFINITY_D);
    op(c, WASM_OP_I64_EQ);
    lget(c, L_T1);
    i64c(c, FP_FRACTION_D);
    op(c, WASM_OP_I64_AND);
    i64c(c, 0);
    op(c, WASM_OP_I64_NE);
  } else {
    lget(c, local);
    op(c, WASM_OP_I32_REINTERPRET_F32);
    lset(c, L_EXACT);
    lget(c, L_EXACT);
    i32c(c, (int32_t)FP_SNAN_TEST_S);
    op(c, WASM_OP_I32_AND);
    i32c(c, (int32_t)FP_INFINITY_S);
    op(c, WASM_OP_I32_EQ);
    lget(c, L_EXACT);
    i32c(c, (int32_t)FP_FRACTION_S);
    op(c, WASM_OP_I32_AND);
    i32c(c, 0);
    op(c, WASM_OP_I32_NE);
  }
  op(c, WASM_OP_I32_AND);
}

/* FCMP/FCMPE (and with #0.0): NZCV from the compare. Unordered (a quiet
 * NaN, FCMP only) is 0011 and raises nothing; a signalling NaN, or any
 * NaN for FCMPE, raises IOC: the exact path. TOTK compares NaNs a lot
 * (~1.4M FCMPs per fallback report at Lookout Landing). */
static void emit_fp_compare(Ctx *c, bool dbl, uint32_t n, uint32_t m, bool with_zero, bool signal) {
  load_fp(c, n, dbl);
  if (dbl) lset(c, L_FD);
  else lset(c, L_FS);
  if (with_zero) {
    if (dbl) f64c(c, 0);
    else f32c(c, 0);
  } else {
    load_fp(c, m, dbl);
  }
  if (dbl) lset(c, L_FD2);
  else lset(c, L_FS2);
  const uint32_t a = dbl ? L_FD : L_FS, b = dbl ? L_FD2 : L_FS2;
  const uint8_t eq = dbl ? WASM_OP_F64_EQ : WASM_OP_F32_EQ, lt = dbl ? WASM_OP_F64_LT : WASM_OP_F32_LT;
  lget(c, a); /* no NaN: each equals itself */
  lget(c, a);
  op(c, eq);
  lget(c, b);
  lget(c, b);
  op(c, eq);
  op(c, WASM_OP_I32_AND);
  if (!signal) { /* or no signalling NaN (L_EXACT is emit_is_snan's scratch: keep "ordered" on the stack) */
    emit_is_snan(c, a, dbl);
    emit_is_snan(c, b, dbl);
    op(c, WASM_OP_I32_OR);
    op(c, WASM_OP_I32_EQZ);
    op(c, WASM_OP_I32_OR);
  }
  and_not_subnormal(c, a, dbl);
  and_not_subnormal(c, b, dbl);
  emit_fpcr_mode(c, true);
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  i32c(c, CPU_PSTATE_N);                  /* a < b: 1000 */
  i32c(c, CPU_PSTATE_Z | CPU_PSTATE_C);   /* a == b: 0110 */
  i32c(c, CPU_PSTATE_C);                  /* a > b: 0010 */
  lget(c, a);
  lget(c, b);
  op(c, eq);
  op(c, WASM_OP_SELECT);
  lget(c, a);
  lget(c, b);
  op(c, lt);
  op(c, WASM_OP_SELECT);
  if (!signal) { /* unordered: 0011 */
    i32c(c, CPU_PSTATE_C | CPU_PSTATE_V);
    lget(c, a);
    lget(c, a);
    op(c, eq);
    lget(c, b);
    lget(c, b);
    op(c, eq);
    op(c, WASM_OP_I32_AND);
    op(c, WASM_OP_SELECT);
  }
  store_flags(c);
  Sync flags = {0};
  flags.nzcv = true;
  fp_else_exact(c, &flags);
  c->flag_kind = FLAGS_LIVE;
}

/* FCCMP/FCCMPE: NZCV from an ordered compare of V[n] and V[m] if `cond`
 * holds, else the immediate `nzcv`. NaNs (where FCCMPE would signal)
 * take the exact path, as in emit_fp_compare. */
static void emit_fp_cond_compare(Ctx *c, bool dbl, uint32_t n, uint32_t m, uint32_t cond, uint32_t nzcv) {
  if (c->flag_kind != FLAGS_LIVE) materialize(c); /* the condition, and the exact path's input */
  const uint32_t a = dbl ? L_FD : L_FS, b = dbl ? L_FD2 : L_FS2;
  load_fp(c, n, dbl);
  lset(c, a);
  load_fp(c, m, dbl);
  lset(c, b);
  const uint8_t eq = dbl ? WASM_OP_F64_EQ : WASM_OP_F32_EQ, lt = dbl ? WASM_OP_F64_LT : WASM_OP_F32_LT;
  lget(c, a); /* no NaN: each equals itself */
  lget(c, a);
  op(c, eq);
  lget(c, b);
  lget(c, b);
  op(c, eq);
  op(c, WASM_OP_I32_AND);
  and_not_subnormal(c, a, dbl);
  and_not_subnormal(c, b, dbl);
  emit_fpcr_mode(c, true);
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  i32c(c, CPU_PSTATE_N);                /* a < b: 1000 */
  i32c(c, CPU_PSTATE_Z | CPU_PSTATE_C); /* a == b: 0110 */
  i32c(c, CPU_PSTATE_C);                /* a > b: 0010 */
  lget(c, a);
  lget(c, b);
  op(c, eq);
  op(c, WASM_OP_SELECT);
  lget(c, a);
  lget(c, b);
  op(c, lt);
  op(c, WASM_OP_SELECT);
  i32c(c, nzcv << NZCV_SHIFT_V); /* the immediate is N Z C V, bits 3:0 */
  emit_condition(c, cond);
  op(c, WASM_OP_SELECT);
  store_flags(c);
  Sync flags = {0};
  flags.nzcv = true;
  fp_else_exact(c, &flags);
  c->flag_kind = FLAGS_LIVE;
}

/* 2^e as f32/f64 bits (|e| small enough to stay normal). */
#define F32_EXPONENT_BIAS 127
#define F64_EXPONENT_BIAS 1023
#define F32_FRACTION_BITS 23u
#define F64_FRACTION_BITS 52u
#define FIXED_SCALE_LIMIT 64u /* fbits = 64 - scale */
#define FIXED_SCALE_32 32u    /* a 32-bit integer has at most 32 fraction bits */
static void fp_power_of_two(Ctx *c, bool dbl, int32_t e) {
  if (dbl) f64c(c, (uint64_t)(int64_t)(F64_EXPONENT_BIAS + e) << F64_FRACTION_BITS);
  else f32c(c, (uint32_t)(F32_EXPONENT_BIAS + e) << F32_FRACTION_BITS);
}

/* SCVTF/UCVTF (general or fixed point with `fbits` fraction bits): the
 * integer converts with one rounding; scaling by 2^-fbits is then exact
 * (2^-64 times a non-zero integer is still a normal f32). */
static void emit_int_to_fp(Ctx *c, bool sf, bool is_unsigned, bool dbl, uint32_t rn, uint32_t rd, uint32_t fbits) {
  static const uint8_t to64[2][2] = {{WASM_OP_F64_CONVERT_I32_S, WASM_OP_F64_CONVERT_I32_U},
                                     {WASM_OP_F64_CONVERT_I64_S, WASM_OP_F64_CONVERT_I64_U}};
  static const uint8_t to32[2][2] = {{WASM_OP_F32_CONVERT_I32_S, WASM_OP_F32_CONVERT_I32_U},
                                     {WASM_OP_F32_CONVERT_I64_S, WASM_OP_F32_CONVERT_I64_U}};
  const uint32_t r = fp_result_local(dbl);
  get_x(c, rn);
  if (!sf) op(c, WASM_OP_I32_WRAP_I64);
  op(c, dbl ? to64[sf][is_unsigned] : to32[sf][is_unsigned]);
  if (fbits) {
    fp_power_of_two(c, dbl, -(int32_t)fbits);
    op(c, dbl ? WASM_OP_F64_MUL : WASM_OP_F32_MUL);
  }
  lset(c, r);
  /* Never subnormal: |integer| * 2^-64 is still a normal f32 - FZ-safe. */
  if (dbl && !sf) { /* a 32-bit integer always fits a double exactly */
    emit_fpcr_mode(c, true);
    i32c(c, FP_EXACT);
    lset(c, L_EXACT);
  } else {
    /* Exact when the integer's significant bits (highest set to lowest
     * set) fit the fraction: clz + ctz >= 64 - precision (0: 128). */
    get_x(c, rn);
    if (!sf) {
      op(c, WASM_OP_I32_WRAP_I64);
      op(c, is_unsigned ? WASM_OP_I64_EXTEND_I32_U : WASM_OP_I64_EXTEND_I32_S);
    }
    lset(c, L_T0);
    if (!is_unsigned) { /* the magnitude (INT64_MIN stays 2^63 as unsigned) */
      i64c(c, 0);
      lget(c, L_T0);
      op(c, WASM_OP_I64_SUB);
      lget(c, L_T0);
      lget(c, L_T0);
      i64c(c, 0);
      op(c, WASM_OP_I64_LT_S);
      op(c, WASM_OP_SELECT);
      lset(c, L_T0);
    }
    lget(c, L_T0);
    op(c, WASM_OP_I64_CLZ);
    lget(c, L_T0);
    op(c, WASM_OP_I64_CTZ);
    op(c, WASM_OP_I64_ADD);
    i64c(c, 64u - (dbl ? F64_FRACTION_BITS + 1u : F32_FRACTION_BITS + 1u));
    op(c, WASM_OP_I64_GE_S);
    set_exactness(c);
    emit_fp_env_ok_exact_as(c, true);
  }
  fp_fast_arm(c);
  store_fp_local(c, rd, dbl, r);
  fp_note_inexact(c);
  Sync sync = {0};
  sync_x(&sync, rn);
  sync_x(&sync, rd);
  fp_else_exact_scalar_sync(c, &sync, rd, dbl);
}

/* i32: low < local < top for a truncation to a `to64`-bit integer, as
 * doubles (exact for every f32); false for NaN. */
static void emit_truncation_in_range(Ctx *c, uint32_t local, bool dbl, bool to64, bool is_unsigned) {
  const double high = to64 ? 18446744073709551616.0 : 4294967296.0;
  const double high_signed = to64 ? 9223372036854775808.0 : 2147483648.0;
  const double low = is_unsigned ? -1.0 : -(high_signed) - 1.0;
  const double top = is_unsigned ? high : high_signed;
  uint64_t low_bits, top_bits;
  memcpy(&low_bits, &low, sizeof(low_bits));
  memcpy(&top_bits, &top, sizeof(top_bits));
  lget(c, local);
  if (!dbl) op(c, WASM_OP_F64_PROMOTE_F32);
  f64c(c, low_bits);
  op(c, WASM_OP_F64_GT);
  lget(c, local);
  if (!dbl) op(c, WASM_OP_F64_PROMOTE_F32);
  f64c(c, top_bits);
  op(c, WASM_OP_F64_LT);
  op(c, WASM_OP_I32_AND);
}

/* Rounding to an integral value: the wasm op for a rounding mode (FCVT's
 * rmode, FRINT's opcode bits), or 0 for one wasm lacks (ties away). */
#define FP_ROUND_NEAREST 0u /* ties to even */
#define FP_ROUND_UP 1u
#define FP_ROUND_DOWN 2u
#define FP_ROUND_ZERO 3u
#define FP_ROUND_AWAY 4u /* ties away from zero (FRINTA, FCVTA*): no wasm instruction */
static uint8_t fp_round_op(uint32_t mode, bool dbl) {
  static const uint8_t ops[2][4] = {{WASM_OP_F32_NEAREST, WASM_OP_F32_CEIL, WASM_OP_F32_FLOOR, WASM_OP_F32_TRUNC},
                                    {WASM_OP_F64_NEAREST, WASM_OP_F64_CEIL, WASM_OP_F64_FLOOR, WASM_OP_F64_TRUNC}};
  return mode < 4u ? ops[dbl][mode] : 0u;
}

/* Pushes local `x` rounded to an integral value in `mode`. Ties away:
 * t = trunc(x) and x - t are exact (x's fraction), so the result is t,
 * or t + copysign(1, x) when |x - t| >= 0.5 - selected, not added, so a
 * -0 stays -0. Infinities give t (x - t is NaN); the callers rule out
 * NaNs. Clobbers L_FS2 / L_FD2. */
#define F32_ONE 0x3F800000u
#define F32_HALF 0x3F000000u
static void emit_round_value(Ctx *c, uint32_t mode, bool dbl, uint32_t x) {
  lget(c, x);
  if (mode != FP_ROUND_AWAY) {
    op(c, fp_round_op(mode, dbl));
    return;
  }
  const uint32_t t = dbl ? L_FD2 : L_FS2;
  op(c, dbl ? WASM_OP_F64_TRUNC : WASM_OP_F32_TRUNC);
  ltee(c, t);
  if (dbl) f64c(c, F64_ONE);
  else f32c(c, F32_ONE);
  lget(c, x);
  op(c, dbl ? WASM_OP_F64_COPYSIGN : WASM_OP_F32_COPYSIGN);
  op(c, dbl ? WASM_OP_F64_ADD : WASM_OP_F32_ADD);
  lget(c, t);
  lget(c, x);
  lget(c, t);
  op(c, dbl ? WASM_OP_F64_SUB : WASM_OP_F32_SUB);
  op(c, dbl ? WASM_OP_F64_ABS : WASM_OP_F32_ABS);
  if (dbl) f64c(c, F64_HALF);
  else f32c(c, F32_HALF);
  op(c, dbl ? WASM_OP_F64_GE : WASM_OP_F32_GE);
  op(c, WASM_OP_SELECT);
}

/* FCVT{N,P,M,Z}{S,U} (general; fixed point only by truncation: the value
 * times 2^fbits first, exact or infinite - and then out of range). The
 * value is rounded in its mode first (exact if that changed nothing), then
 * converted - exactly, being integral - when in range. */
static void emit_fp_to_int_rounded(Ctx *c, bool sf, bool is_unsigned, bool dbl, uint32_t rn, uint32_t rd,
                                   uint32_t fbits, uint32_t mode) {
  const uint32_t a = fp_result_local(dbl);
  load_fp(c, rn, dbl);
  if (fbits) {
    fp_power_of_two(c, dbl, (int32_t)fbits);
    op(c, dbl ? WASM_OP_F64_MUL : WASM_OP_F32_MUL);
  }
  lset(c, a);
  emit_round_value(c, mode, dbl, a); /* exact: rounding changed nothing */
  lget(c, a);
  op(c, dbl ? WASM_OP_F64_EQ : WASM_OP_F32_EQ);
  set_exactness(c);
  /* FZ: a subnormal input is a flushed zero (IDC, not IXC) - checked on
   * the input, which rounds up or down to +-1 */
  i32c(c, 1);
  if (!fbits) and_not_subnormal(c, a, dbl);
  if (mode != FP_ROUND_ZERO) {
    emit_round_value(c, mode, dbl, a);
    lset(c, a);
  }
  emit_truncation_in_range(c, a, dbl, sf, is_unsigned);
  op(c, WASM_OP_I32_AND);
  emit_fp_env_ok_exact_as(c, fbits == 0);
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  fp_note_inexact(c);
  lget(c, a);
  if (sf) {
    static const uint8_t trunc64[2][2] = {{WASM_OP_I64_TRUNC_F32_S, WASM_OP_I64_TRUNC_F32_U},
                                          {WASM_OP_I64_TRUNC_F64_S, WASM_OP_I64_TRUNC_F64_U}};
    op(c, trunc64[dbl][is_unsigned]);
  } else {
    static const uint8_t trunc32[2][2] = {{WASM_OP_I32_TRUNC_F32_S, WASM_OP_I32_TRUNC_F32_U},
                                          {WASM_OP_I32_TRUNC_F64_S, WASM_OP_I32_TRUNC_F64_U}};
    op(c, trunc32[dbl][is_unsigned]);
    op(c, WASM_OP_I64_EXTEND_I32_U);
  }
  set_x(c, rd);
  Sync sync = {0};
  sync_x(&sync, rn);
  sync_x(&sync, rd);
  fp_else_exact(c, &sync);
}

/* FCVTZS/FCVTZU (general, or fixed point). */
static void emit_fp_to_int(Ctx *c, bool sf, bool is_unsigned, bool dbl, uint32_t rn, uint32_t rd, uint32_t fbits) {
  emit_fp_to_int_rounded(c, sf, is_unsigned, dbl, rn, rd, fbits, FP_ROUND_ZERO);
}

/* FRINT{N,P,M,Z,I} (scalar): native rounding when the input is neither a
 * NaN (quieting, IOC) nor, under FZ, subnormal (flushed: +-0, IDC). They
 * raise no other exception (FRINTX, which signals inexact, and FRINTA,
 * ties away, are left to the exact path). */
static void emit_fp_round_integral(Ctx *c, bool dbl, uint32_t rn, uint32_t rd, uint32_t mode) {
  const uint32_t a = fp_result_local(dbl);
  load_fp(c, rn, dbl);
  ltee(c, a);
  lget(c, a);
  op(c, dbl ? WASM_OP_F64_EQ : WASM_OP_F32_EQ); /* not a NaN */
  and_not_subnormal(c, a, dbl);
  emit_fpcr_mode(c, true);
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  emit_round_value(c, mode, dbl, a);
  lset(c, a);
  store_fp_local(c, rd, dbl, a);
  fp_else_exact_scalar(c, rd, dbl);
}

/* Scalar FP with a native fast path; false: not one of these forms. */
static bool c_scalar_fp_fast(Ctx *c, uint32_t insn) {
  if (bits(insn, 31, 29) != 0 || bits(insn, 28, 24) < 0x1E) {
    /* FMOV/SCVTF/UCVTF/FCVTZS/FCVTZU (general and fixed point) have sf in bit 31 */
    if (!(bits(insn, 30, 24) == 0x1E && (!bit(insn, 21) || bits(insn, 15, 10) == 0))) return false;
  }
  const uint32_t ftype = bits(insn, 23, 22);
  const uint32_t rn = bits(insn, 9, 5), rd = bits(insn, 4, 0), rm = bits(insn, 20, 16);
  if (bit(insn, 24)) { /* FMADD & co.: doubles need a true fused multiply-add */
    if (bit(insn, 31) || ftype > 1u || (ftype == 1u && !host_fuses())) return false;
    const bool o1 = bit(insn, 21), o0 = bit(insn, 15);
    const uint32_t ra = bits(insn, 14, 10);
    if (host_fuses()) emit_fp_host_fused(c, ftype == 1u, o1, o0, rn, rm, 0, ra, 0, false, rd);
    else emit_fp_fused_single_as(c, o1, o0, rn, rm, 0, ra, 0, false, rd);
    return true;
  }
  const bool dbl = ftype == 1u;
  if (!bit(insn, 21)) { /* conversions between FP and fixed point */
    const bool sf = bit(insn, 31);
    const uint32_t rmode = bits(insn, 20, 19), opcode = bits(insn, 18, 16), scale = bits(insn, 15, 10);
    if (ftype > 1u || (!sf && scale < FIXED_SCALE_32)) return false;
    const uint32_t fbits = FIXED_SCALE_LIMIT - scale;
    if ((opcode == 2 || opcode == 3) && rmode == 0) {
      emit_int_to_fp(c, sf, opcode == 3, dbl, rn, rd, fbits);
      return true;
    }
    if ((opcode == 0 || opcode == 1) && rmode == 3) {
      emit_fp_to_int(c, sf, opcode == 1, dbl, rn, rd, fbits);
      return true;
    }
    return false;
  }
  if (bits(insn, 15, 10) == 0) { /* conversions between FP and general registers */
    const bool sf = bit(insn, 31);
    const uint32_t rmode = bits(insn, 20, 19), opcode = bits(insn, 18, 16);
    if (opcode == 6 || opcode == 7) { /* FMOV (general) */
      if (sf && ftype == 2u && rmode == 1u) { /* Vd.D[1] <-> Xn */
        if (opcode == 7) {
          lget(c, L_STATE);
          get_x(c, rn);
          mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_V(rd) + V_HIGH_HALF);
        } else {
          state_load64(c, OFF_V(rn) + V_HIGH_HALF);
          set_x(c, rd);
        }
        return true;
      }
      if (rmode != 0 || !((!sf && ftype == 0u) || (sf && ftype == 1u))) return false;
      if (opcode == 7) {
        get_xw(c, rn, sf);
        store_fp_bits(c, rd);
      } else {
        state_load64(c, OFF_V(rn));
        width(c, sf);
        set_x(c, rd);
      }
      return true;
    }
    if (ftype > 1u) return false;
    if ((opcode == 2 || opcode == 3) && rmode == 0) { /* SCVTF / UCVTF */
      emit_int_to_fp(c, sf, opcode == 3, dbl, rn, rd, 0);
      return true;
    }
    if (opcode == 0 || opcode == 1) { /* FCVT{N,P,M,Z}{S,U}: in range only */
      emit_fp_to_int_rounded(c, sf, opcode == 1, dbl, rn, rd, 0, rmode);
      return true;
    }
    if ((opcode == 4 || opcode == 5) && rmode == 0) { /* FCVTAS / FCVTAU */
      emit_fp_to_int_rounded(c, sf, opcode == 5, dbl, rn, rd, 0, FP_ROUND_AWAY);
      return true;
    }
    return false;
  }
  if (ftype == FP_TYPE_HALF && bits(insn, 14, 10) == 0x10 && bits(insn, 20, 15) == FCVT_TO_SINGLE) {
    emit_fcvt_half_to_single(c, rn, rd);
    return true;
  }
  if (ftype > 1u) return false;
  const uint64_t sign = dbl ? FP_SIGN_D : FP_SIGN_S;
  if (bits(insn, 14, 10) == 0x10) { /* one source */
    const uint32_t opcode = bits(insn, 20, 15);
    switch (opcode) {
    case 0: case 1: case 2: /* FMOV, FABS, FNEG: bit operations */
      state_load64(c, OFF_V(rn));
      width(c, dbl);
      if (opcode == 1) {
        i64c(c, ~sign);
        op(c, WASM_OP_I64_AND);
      } else if (opcode == 2) {
        i64c(c, sign);
        op(c, WASM_OP_I64_XOR);
      }
      store_fp_bits(c, rd);
      return true;
    case 3: /* FSQRT */
      emit_fsqrt(c, dbl, rn, rd);
      return true;
    case 8: case 9: case 10: case 11: /* FRINTN, FRINTP, FRINTM, FRINTZ */
      emit_fp_round_integral(c, dbl, rn, rd, opcode - 8u);
      return true;
    case 12: /* FRINTA: ties away (TOTK: ~120k helper calls per fallback report) */
      emit_fp_round_integral(c, dbl, rn, rd, FP_ROUND_AWAY);
      return true;
    case 15: /* FRINTI: FPCR's rounding mode - nearest under the guard (FPCR 0 or FZ alone) */
      emit_fp_round_integral(c, dbl, rn, rd, FP_ROUND_NEAREST);
      return true;
    case 4: case 5: { /* FCVT between single and double */
      const uint32_t to = opcode & 3u;
      if (to == ftype) return false;
      if (!dbl) { /* single -> double: exact unless NaN (or, under FZ, a subnormal input) */
        load_fp(c, rn, false);
        op(c, WASM_OP_F64_PROMOTE_F32);
        ltee(c, L_FD);
        lget(c, L_FD);
        op(c, WASM_OP_F64_EQ);
        emit_fpcr_mode(c, true);
        op(c, WASM_OP_I32_AND);
        if (c->fz) {
          emit_tiny_single_in_double(c, L_FD);
          op(c, WASM_OP_I32_EQZ);
          op(c, WASM_OP_I32_AND);
        }
        fp_fast_arm(c);
        store_fp_local(c, rd, true, L_FD);
      } else { /* double -> single: rounds */
        load_fp(c, rn, true);
        ltee(c, L_FD);
        op(c, WASM_OP_F32_DEMOTE_F64);
        lset(c, L_FS);
        emit_result_normal(c, L_FS, false);
        emit_is_zero(c, L_FD, true); /* a zero converts exactly (FZ: a subnormal input is neither) */
        op(c, WASM_OP_I32_OR);
        emit_fp_env_ok_as(c, true);
        op(c, WASM_OP_I32_AND);
        fp_fast_arm(c);
        store_fp_local(c, rd, false, L_FS);
      }
      fp_else_exact_scalar(c, rd, !dbl);
      return true;
    }
    default:
      return false;
    }
  }
  if (bits(insn, 13, 10) == 0x8) { /* FCMP, FCMPE */
    const uint32_t opcode2 = bits(insn, 4, 0);
    if (bits(insn, 15, 14) != 0 || (opcode2 & 7u) != 0) return false;
    emit_fp_compare(c, dbl, rn, rm, (opcode2 >> 3) & 1u, (opcode2 >> 4) & 1u);
    return true;
  }
  if (bits(insn, 12, 10) == 0x4) { /* FMOV (immediate) */
    if (rn != 0) return false;
    i64c(c, fp_expand_imm8(dbl ? FP_DOUBLE : FP_SINGLE, bits(insn, 20, 13)));
    store_fp_bits(c, rd);
    return true;
  }
  switch (bits(insn, 11, 10)) {
  case 2: { /* two source */
    const uint32_t opcode = bits(insn, 15, 12);
    if (opcode >= 4u && opcode <= 7u) { /* FMAX, FMIN, FMAXNM, FMINNM */
      emit_fp_min_max(c, dbl, (opcode & 1u) != 0, rn, rm, rd);
      return true;
    }
    if (opcode > 3u && opcode != 8u) return false;
    emit_fp_arith(c, dbl, opcode, true, rn, rm, rd);
    return true;
  }
  case 1: /* FCCMP, FCCMPE */
    emit_fp_cond_compare(c, dbl, rn, rm, bits(insn, 15, 12), bits(insn, 3, 0));
    return true;
  case 3: /* FCSEL */
    state_load64(c, OFF_V(rn));
    width(c, dbl);
    state_load64(c, OFF_V(rm));
    width(c, dbl);
    emit_condition(c, bits(insn, 15, 12));
    op(c, WASM_OP_SELECT);
    store_fp_bits(c, rd);
    return true;
  default:
    return false;
  }
}

/* ------------------------------------------------------------------ */
/* Vector floating point: SIMD128 fast paths.                          */
/* ------------------------------------------------------------------ */
/*
 * The scalar rules (see "Scalar floating point" above) lane by lane:
 * every active lane's result normal and finite, FPCR 0, FPSR.IXC set;
 * otherwise the exact direct call, which has not changed anything yet.
 */

#define SIMD_LANE_BYTES 16u

static void simd(Ctx *c, uint32_t opcode) {
  op(c, WASM_OP_SIMD_PREFIX);
  wasm_uleb(c->b, opcode);
}
static void v128_const(Ctx *c, uint64_t low, uint64_t high) {
  simd(c, WASM_SIMD_V128_CONST);
  uint8_t raw[SIMD_LANE_BYTES];
  for (uint32_t i = 0; i < sizeof(uint64_t); i++) {
    raw[i] = (uint8_t)(low >> (8u * i));
    raw[sizeof(uint64_t) + i] = (uint8_t)(high >> (8u * i));
  }
  wasm_bytes(c->b, raw, sizeof(raw));
}
static void v128_shuffle(Ctx *c, const uint8_t lanes[SIMD_LANE_BYTES]) {
  simd(c, WASM_SIMD_I8X16_SHUFFLE);
  wasm_bytes(c->b, lanes, SIMD_LANE_BYTES);
}
static void load_v(Ctx *c, uint32_t r) {
  lget(c, L_STATE);
  simd(c, WASM_SIMD_V128_LOAD);
  wasm_uleb(c->b, ALIGN_8);
  wasm_uleb(c->b, OFF_V(r));
}
/* The upper two f32 lanes moved down (for promote_low). */
static void v128_high_to_low(Ctx *c) {
  static const uint8_t lanes[SIMD_LANE_BYTES] = {8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15};
  lget(c, L_VT); /* both operands the same vector */
  lget(c, L_VT);
  v128_shuffle(c, lanes);
}

/* i32: every active lane set in the mask on the stack. */
static void emit_all_lanes(Ctx *c, bool q) {
  if (!q) { /* the upper half is not part of a 64-bit vector */
    v128_const(c, 0, ~(uint64_t)0);
    simd(c, WASM_SIMD_V128_OR);
  }
  simd(c, WASM_SIMD_I32X4_ALL_TRUE);
}

/* Lane mask: |local| < infinity. */
static void emit_lane_finite(Ctx *c, uint32_t local, bool dbl) {
  lget(c, local);
  simd(c, dbl ? WASM_SIMD_F64X2_ABS : WASM_SIMD_F32X4_ABS);
  if (dbl) f64c(c, FP_INFINITY_D);
  else f32c(c, FP_INFINITY_S);
  simd(c, dbl ? WASM_SIMD_F64X2_SPLAT : WASM_SIMD_F32X4_SPLAT);
  simd(c, dbl ? WASM_SIMD_F64X2_LT : WASM_SIMD_F32X4_LT);
}

/* Lane mask: local == 0.0. */
static void emit_lane_zero(Ctx *c, uint32_t local, bool dbl) {
  lget(c, local);
  if (dbl) f64c(c, 0);
  else f32c(c, 0);
  simd(c, dbl ? WASM_SIMD_F64X2_SPLAT : WASM_SIMD_F32X4_SPLAT);
  simd(c, dbl ? WASM_SIMD_F64X2_EQ : WASM_SIMD_F32X4_EQ);
}

/* Lane mask: smallest normal < |local| < infinity. */
static void emit_lane_normal(Ctx *c, uint32_t local, bool dbl) {
  lget(c, local);
  simd(c, dbl ? WASM_SIMD_F64X2_ABS : WASM_SIMD_F32X4_ABS);
  if (dbl) f64c(c, FP_MIN_NORMAL_D);
  else f32c(c, FP_MIN_NORMAL_S);
  simd(c, dbl ? WASM_SIMD_F64X2_SPLAT : WASM_SIMD_F32X4_SPLAT);
  simd(c, dbl ? WASM_SIMD_F64X2_GT : WASM_SIMD_F32X4_GT);
  emit_lane_finite(c, local, dbl);
  simd(c, WASM_SIMD_V128_AND);
}

/* Under FZ only: AND the lane mask on the stack with "the lane of local
 * is not subnormal" (|x| >= smallest normal, or zero; NaN lanes clear). */
static void and_lanes_not_subnormal(Ctx *c, uint32_t local, bool dbl) {
  if (!c->fz) return;
  lget(c, local);
  simd(c, dbl ? WASM_SIMD_F64X2_ABS : WASM_SIMD_F32X4_ABS);
  if (dbl) f64c(c, FP_MIN_NORMAL_D);
  else f32c(c, FP_MIN_NORMAL_S);
  simd(c, dbl ? WASM_SIMD_F64X2_SPLAT : WASM_SIMD_F32X4_SPLAT);
  simd(c, dbl ? WASM_SIMD_F64X2_GE : WASM_SIMD_F32X4_GE);
  emit_lane_zero(c, local, dbl);
  simd(c, WASM_SIMD_V128_OR);
  simd(c, WASM_SIMD_V128_AND);
}

/* i32: no f64 lane of `local` non-zero and at most the smallest f32 normal. */
static void emit_no_tiny_singles(Ctx *c, uint32_t local) {
  lget(c, local);
  f64c(c, 0);
  simd(c, WASM_SIMD_F64X2_SPLAT);
  simd(c, WASM_SIMD_F64X2_NE);
  lget(c, local);
  simd(c, WASM_SIMD_F64X2_ABS);
  f64c(c, FP_MIN_NORMAL_S_AS_D);
  simd(c, WASM_SIMD_F64X2_SPLAT);
  simd(c, WASM_SIMD_F64X2_LE);
  simd(c, WASM_SIMD_V128_AND);
  simd(c, WASM_SIMD_V128_ANY_TRUE);
  op(c, WASM_OP_I32_EQZ);
}

/* V[d] = the v128 in `local` (only the low 64 bits for a 64-bit vector). */
static void store_v(Ctx *c, uint32_t d, uint32_t local, bool q) {
  if (q) {
    lget(c, L_STATE);
    lget(c, local);
    simd(c, WASM_SIMD_V128_STORE);
    wasm_uleb(c->b, ALIGN_8);
    wasm_uleb(c->b, OFF_V(d));
    fp_cache_forget(c, d);
    return;
  }
  lget(c, L_STATE);
  lget(c, local);
  simd(c, WASM_SIMD_I64X2_EXTRACT_LANE);
  wasm_u8(c->b, 0);
  mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_V(d));
  lget(c, L_STATE);
  i64c(c, 0);
  mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_V(d) + V_HIGH_HALF);
}

/* i32: no lane of the f64x2 in `local` sits exactly on an f32 midpoint. */
static void emit_off_midpoints(Ctx *c, uint32_t local) {
  lget(c, local);
  v128_const(c, (1ull << F32_EXTRA_BITS) - 1u, (1ull << F32_EXTRA_BITS) - 1u);
  simd(c, WASM_SIMD_V128_AND);
  v128_const(c, F32_MIDPOINT, F32_MIDPOINT);
  simd(c, WASM_SIMD_I64X2_NE);
  simd(c, WASM_SIMD_I64X2_ALL_TRUE);
}

/* f64x2 of D + A*B for the two f32 lanes promote_low picks from L_VA,
 * L_VB, L_VD (or from their upper halves when `high`). */
static void emit_fused_pair(Ctx *c, bool high) {
  static const uint32_t sources[3] = {L_VD, L_VA, L_VB};
  for (uint32_t i = 0; i < 3u; i++) {
    lget(c, sources[i]);
    if (high) {
      lset(c, L_VT);
      v128_high_to_low(c);
    }
    simd(c, WASM_SIMD_F64X2_PROMOTE_LOW_F32X4);
  }
  simd(c, WASM_SIMD_F64X2_MUL);
  simd(c, WASM_SIMD_F64X2_ADD);
}

/* VFP_ABD: FABD, |n - m| (FPAbs of FSUB's result, its NaNs included).
 * VFP_RECPS, VFP_RSQRTS: FRECPS, 2 - n*m, and FRSQRTS, (3 - n*m) / 2: FMLS
 * on a constant, FRSQRTS halving the f64 sums (c_simd_scalar_step). */
typedef enum Vector_Fp_Op {
  VFP_ADD, VFP_SUB, VFP_MUL, VFP_DIV, VFP_MLA, VFP_MLS, VFP_MAX, VFP_MIN, VFP_ABD, VFP_RECPS, VFP_RSQRTS
} Vector_Fp_Op;

/* The f64x2 in `local`, halved. */
static void emit_halve_pair(Ctx *c, uint32_t local) {
  lget(c, local);
  v128_const(c, F64_HALF, F64_HALF);
  simd(c, WASM_SIMD_F64X2_MUL);
  lset(c, local);
}

/* V[d] = max or min of L_VA and L_VB lane by lane: exact without NaNs
 * (FMAX and FMAXNM agree then) and with FPCR as fz_safe arms assume;
 * wasm orders -0 below +0 as ARM does. */
/* JIT_FLUSH_RETRY=1 in the environment: vector FP exact arms retry
 * natively on FZ-flushed inputs (fp_else_flushed). Off by default: at
 * TOTK's Lookout Landing it cut helper calls ~75% but the retries' code
 * cost more fps than the calls (A/B, 2026-11-26). */
static bool flush_retry(const Ctx *c) {
  static int on = -1;
  if (on < 0) on = getenv("JIT_FLUSH_RETRY") != NULL;
  return on != 0 && c->fz;
}
static void emit_flush_lanes(Ctx *c, uint32_t local, bool dbl);
static void fp_else_flushed(Ctx *c, const uint32_t *locals, uint32_t count, bool dbl);
static void fp_end_flushed(Ctx *c);
static void emit_lane_subnormal(Ctx *c, uint32_t local, bool dbl);
static const uint32_t k_fp_inputs[3] = {L_VA, L_VB, L_VD};
/* `flushed`: fp_else_flushed's retry. */
static void emit_vector_fp_min_max_as(Ctx *c, bool max, bool dbl, bool q, uint32_t d, bool flushed) {
  if (flushed) {
    emit_flush_lanes(c, L_VA, dbl);
    emit_flush_lanes(c, L_VB, dbl);
  }
  lget(c, L_VA);
  lget(c, L_VB);
  if (dbl) simd(c, max ? WASM_SIMD_F64X2_MAX : WASM_SIMD_F64X2_MIN);
  else simd(c, max ? WASM_SIMD_F32X4_MAX : WASM_SIMD_F32X4_MIN);
  lset(c, L_VR);
  static const uint32_t sources[2] = {L_VA, L_VB};
  for (uint32_t i = 0; i < 2u; i++) {
    lget(c, sources[i]);
    lget(c, sources[i]);
    simd(c, dbl ? WASM_SIMD_F64X2_EQ : WASM_SIMD_F32X4_EQ);
  }
  simd(c, WASM_SIMD_V128_AND);
  and_lanes_not_subnormal(c, L_VA, dbl);
  and_lanes_not_subnormal(c, L_VB, dbl);
  emit_all_lanes(c, q);
  emit_fpcr_mode(c, true);
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  store_v(c, d, L_VR, q);
  if (flush_retry(c) && !flushed) {
    fp_else_flushed(c, k_fp_inputs, 2u, dbl);
    emit_vector_fp_min_max_as(c, max, dbl, q, d, true);
    fp_end_flushed(c);
  } else {
    Sync none = {0};
    fp_else_exact(c, &none);
  }
}
static void emit_vector_fp_min_max(Ctx *c, bool max, bool dbl, bool q, uint32_t d) {
  emit_vector_fp_min_max_as(c, max, dbl, q, d, false);
}

/* rd = op(rn, rm or the broadcast element) over 2 or 4 lanes. L_VB must
 * hold the second operand already. */
static void emit_vector_nan_lanes(Ctx *c, bool dbl);
static void emit_nan_lanes_ok(Ctx *c, bool dbl, bool q);
static void emit_vector_fp_as(Ctx *c, Vector_Fp_Op vop, bool dbl, bool q, uint32_t n, uint32_t d, bool flushed);
/* The exact arm of emit_vector_fp: the flushed retry under FZ, else the helper. */
static void vector_fp_else(Ctx *c, Vector_Fp_Op vop, bool dbl, bool q, uint32_t n, uint32_t d, bool flushed) {
  if (flush_retry(c) && !flushed) {
    fp_else_flushed(c, k_fp_inputs, vop == VFP_MLA || vop == VFP_MLS ? 3u : 2u, dbl);
    emit_vector_fp_as(c, vop, dbl, q, n, d, true);
    fp_end_flushed(c);
  } else {
    Sync none = {0};
    fp_else_exact(c, &none);
  }
}
static void emit_vector_fp_as(Ctx *c, Vector_Fp_Op vop, bool dbl, bool q, uint32_t n, uint32_t d, bool flushed) {
  static const uint32_t ops32[4] = {WASM_SIMD_F32X4_ADD, WASM_SIMD_F32X4_SUB, WASM_SIMD_F32X4_MUL, WASM_SIMD_F32X4_DIV};
  static const uint32_t ops64[4] = {WASM_SIMD_F64X2_ADD, WASM_SIMD_F64X2_SUB, WASM_SIMD_F64X2_MUL, WASM_SIMD_F64X2_DIV};
  load_v(c, n);
  lset(c, L_VA);
  if (flushed && vop != VFP_MAX && vop != VFP_MIN) { /* emit_vector_fp_min_max flushes its own */
    emit_flush_lanes(c, L_VA, dbl);
    emit_flush_lanes(c, L_VB, dbl);
  }
  const bool step = vop == VFP_RECPS || vop == VFP_RSQRTS;
  if ((vop == VFP_MLA || vop == VFP_MLS || step) && host_fuses()) {
    if (step && dbl) {
      const uint64_t lane = vop == VFP_RSQRTS ? F64_THREE_BITS : F64_TWO_BITS;
      v128_const(c, lane, lane);
    } else if (step) {
      const uint32_t lane = vop == VFP_RSQRTS ? F32_THREE_BITS : F32_TWO_BITS;
      v128_const(c, lane | ((uint64_t)lane << 32), lane | ((uint64_t)lane << 32));
    } else {
      load_v(c, d);
    }
    lset(c, L_VD);
    if (flushed) emit_flush_lanes(c, L_VD, dbl);
    emit_host_fused(c, dbl, vop != VFP_MLA, q);
    if (vop == VFP_RSQRTS) { /* halved exactly (emit_fp_host_fused) */
      lget(c, L_VR);
      if (dbl) f64c(c, F64_HALF);
      else f32c(c, F32_HALF);
      simd(c, dbl ? WASM_SIMD_F64X2_SPLAT : WASM_SIMD_F32X4_SPLAT);
      simd(c, dbl ? WASM_SIMD_F64X2_MUL : WASM_SIMD_F32X4_MUL);
      lset(c, L_VR);
    }
  } else if (vop == VFP_MLA || vop == VFP_MLS || step) { /* single precision only */
    if (vop != VFP_MLA) {
      lget(c, L_VA);
      simd(c, WASM_SIMD_F32X4_NEG);
      lset(c, L_VA);
    }
    if (step) {
      const uint32_t lane = vop == VFP_RSQRTS ? F32_THREE_BITS : F32_TWO_BITS;
      const uint64_t pair = lane | ((uint64_t)lane << 32);
      v128_const(c, pair, pair);
    } else {
      load_v(c, d);
    }
    lset(c, L_VD);
    if (flushed) emit_flush_lanes(c, L_VD, false);
    emit_fused_pair(c, false);
    lset(c, L_VR);
    emit_fused_pair(c, true);
    lset(c, L_VR2);
    if (vop == VFP_RSQRTS) {
      emit_halve_pair(c, L_VR);
      emit_halve_pair(c, L_VR2);
    }
    emit_off_midpoints(c, L_VR);
    emit_no_tiny_singles(c, L_VR);
    op(c, WASM_OP_I32_AND);
    if (q) {
      emit_off_midpoints(c, L_VR2);
      op(c, WASM_OP_I32_AND);
      emit_no_tiny_singles(c, L_VR2);
      op(c, WASM_OP_I32_AND);
    }
    if (c->fz) { /* FZ: no subnormal input left unflushed */
      emit_lane_subnormal(c, L_VA, false);
      emit_lane_subnormal(c, L_VB, false);
      simd(c, WASM_SIMD_V128_OR);
      emit_lane_subnormal(c, L_VD, false);
      simd(c, WASM_SIMD_V128_OR);
      simd(c, WASM_SIMD_V128_NOT);
      emit_all_lanes(c, q);
      op(c, WASM_OP_I32_AND);
    }
    lset(c, L_PASS);
    static const uint8_t join[SIMD_LANE_BYTES] = {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23};
    lget(c, L_VR);
    simd(c, WASM_SIMD_F32X4_DEMOTE_F64X2_ZERO);
    lget(c, L_VR2);
    simd(c, WASM_SIMD_F32X4_DEMOTE_F64X2_ZERO);
    v128_shuffle(c, join);
    lset(c, L_VR);
    emit_lane_finite(c, L_VR, false);
    emit_all_lanes(c, q);
    lget(c, L_PASS);
    op(c, WASM_OP_I32_AND);
  } else if (vop == VFP_MAX || vop == VFP_MIN) {
    emit_vector_fp_min_max_as(c, vop == VFP_MAX, dbl, q, d, flushed);
    return;
  } else {
    const Vector_Fp_Op arith = vop == VFP_ABD ? VFP_SUB : vop;
    lget(c, L_VA);
    lget(c, L_VB);
    simd(c, dbl ? ops64[arith] : ops32[arith]);
    if (vop == VFP_ABD) simd(c, dbl ? WASM_SIMD_F64X2_ABS : WASM_SIMD_F32X4_ABS);
    lset(c, L_VR);
    if (arith == VFP_ADD || arith == VFP_SUB) {
      emit_lane_finite(c, L_VR, dbl);
      and_lanes_not_subnormal(c, L_VR, dbl);
    } else { /* normal, or an exact zero: x*0, 0/x */
      emit_lane_normal(c, L_VR, dbl);
      emit_lane_zero(c, L_VR, dbl);
      emit_lane_zero(c, L_VA, dbl);
      if (vop == VFP_MUL) {
        emit_lane_zero(c, L_VB, dbl);
        simd(c, WASM_SIMD_V128_OR);
      }
      simd(c, WASM_SIMD_V128_AND);
      simd(c, WASM_SIMD_V128_OR);
    }
    and_lanes_not_subnormal(c, L_VA, dbl);
    and_lanes_not_subnormal(c, L_VB, dbl);
    emit_all_lanes(c, q);
    emit_fp_env_ok_as(c, true);
    op(c, WASM_OP_I32_AND);
    /* Or any finite result once underflow and inexact are both already
     * recorded, with FPCR 0: wasm's IEEE arithmetic is then exactly the
     * architecture's, subnormals included, and no flag can change
     * (Silksong squares tiny lanes: every one underflowed to softfloat). */
    emit_lane_finite(c, L_VR, dbl);
    emit_all_lanes(c, q);
    emit_fp_underflow_recorded(c);
    op(c, WASM_OP_I32_AND);
    op(c, WASM_OP_I32_OR);
    fp_fast_arm(c);
    store_v(c, d, L_VR, q);
    else_(c);
    /* NaN lanes (Silksong's unused lanes hold some): native, then fixed up. */
    emit_nan_lanes_ok(c, dbl, q);
    open_if(c, WASM_BLOCK_VOID);
    emit_vector_nan_lanes(c, dbl);
    if (vop == VFP_ABD) {
      lget(c, L_VR);
      simd(c, dbl ? WASM_SIMD_F64X2_ABS : WASM_SIMD_F32X4_ABS);
      lset(c, L_VR);
    }
    store_v(c, d, L_VR, q);
    vector_fp_else(c, vop, dbl, q, n, d, flushed);
    end_(c);
    return;
  }
  emit_fp_env_ok_as(c, true); /* FMLA/FMLS: FZ-safe with the subnormal checks (TOTK runs FZ) */
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  store_v(c, d, L_VR, q);
  vector_fp_else(c, vop, dbl, q, n, d, flushed);
}
static void emit_vector_fp(Ctx *c, Vector_Fp_Op vop, bool dbl, bool q, uint32_t n, uint32_t d) {
  emit_vector_fp_as(c, vop, dbl, q, n, d, false);
}

/* ---- NaN lanes once the flags they raise are recorded --------------
 * ARM with FPCR 0 (DN = 0): a lane whose result is a NaN gets n quieted if
 * n is signalling, else m quieted if m is, else n or m if quiet, else
 * the default NaN (an invalid operation such as inf - inf). Only IOC
 * marks any of that, so with IOC (and UFC, IXC) already set the native
 * result with its NaN lanes replaced is the architecture's. */
#define F32_QUIET_BIT 0x00400000u
#define F64_QUIET_BIT 0x0008000000000000ull
#define WASM_SIMD_I32X4_EQ_OP 0x37u
#define WASM_SIMD_I64X2_EQ_OP 0xD6u
static void v128_splat_bits(Ctx *c, uint64_t bits, bool dbl) {
  const uint64_t lane = dbl ? bits : (bits | (bits << 32));
  v128_const(c, lane, lane);
}
/* Lane mask: local is a NaN. */
static void emit_lane_nan(Ctx *c, uint32_t local, bool dbl) {
  lget(c, local);
  lget(c, local);
  simd(c, dbl ? WASM_SIMD_F64X2_EQ : WASM_SIMD_F32X4_EQ);
  simd(c, WASM_SIMD_V128_NOT);
}
/* Lane mask: local is a signalling NaN (a NaN with the quiet bit clear). */
static void emit_lane_snan(Ctx *c, uint32_t local, bool dbl) {
  emit_lane_nan(c, local, dbl);
  lget(c, local);
  v128_splat_bits(c, dbl ? F64_QUIET_BIT : F32_QUIET_BIT, dbl);
  simd(c, WASM_SIMD_V128_AND);
  v128_const(c, 0, 0);
  simd(c, dbl ? WASM_SIMD_I64X2_EQ_OP : WASM_SIMD_I32X4_EQ_OP);
  simd(c, WASM_SIMD_V128_AND);
}
static void emit_lane_quieted(Ctx *c, uint32_t local, bool dbl) {
  lget(c, local);
  v128_splat_bits(c, dbl ? F64_QUIET_BIT : F32_QUIET_BIT, dbl);
  simd(c, WASM_SIMD_V128_OR);
}
/* L_VR with its NaN lanes as the architecture computes them from L_VA, L_VB. */
static void emit_vector_nan_lanes(Ctx *c, bool dbl) {
  v128_splat_bits(c, dbl ? F64_DEFAULT_NAN : F32_DEFAULT_NAN, dbl);
  lset(c, L_VD); /* lowest priority first; V128_BITSELECT(a, b, mask) = mask ? a : b */
  lget(c, L_VB);
  lget(c, L_VD);
  emit_lane_nan(c, L_VB, dbl);
  simd(c, WASM_SIMD_V128_BITSELECT);
  lset(c, L_VD);
  lget(c, L_VA);
  lget(c, L_VD);
  emit_lane_nan(c, L_VA, dbl);
  simd(c, WASM_SIMD_V128_BITSELECT);
  lset(c, L_VD);
  emit_lane_quieted(c, L_VB, dbl);
  lget(c, L_VD);
  emit_lane_snan(c, L_VB, dbl);
  simd(c, WASM_SIMD_V128_BITSELECT);
  lset(c, L_VD);
  emit_lane_quieted(c, L_VA, dbl);
  lget(c, L_VD);
  emit_lane_snan(c, L_VA, dbl);
  simd(c, WASM_SIMD_V128_BITSELECT);
  lset(c, L_VD);
  lget(c, L_VD);
  lget(c, L_VR);
  emit_lane_nan(c, L_VR, dbl);
  simd(c, WASM_SIMD_V128_BITSELECT);
  lset(c, L_VR);
}
static void emit_lane_subnormal(Ctx *c, uint32_t local, bool dbl);
/* i32: FPCR 0 - or, in a region compiled FZ-capable, FZ alone and no
 * subnormal lane in the inputs or the result, the only ones it changes
 * (not DN: every NaN lane would be the default one) - FPSR.IOC, UFC and
 * IXC set, and no lane of L_VR infinite (an overflow or a division by
 * zero would raise OFC or DZC). */
static void emit_nan_lanes_ok(Ctx *c, bool dbl, bool q) {
  lget(c, L_VR);
  simd(c, dbl ? WASM_SIMD_F64X2_ABS : WASM_SIMD_F32X4_ABS);
  if (dbl) f64c(c, FP_INFINITY_D);
  else f32c(c, FP_INFINITY_S);
  simd(c, dbl ? WASM_SIMD_F64X2_SPLAT : WASM_SIMD_F32X4_SPLAT);
  simd(c, dbl ? WASM_SIMD_F64X2_EQ : WASM_SIMD_F32X4_EQ);
  simd(c, WASM_SIMD_V128_NOT);
  emit_all_lanes(c, q);
  emit_fpcr_default(c);
  if (c->fz) {
    emit_lane_subnormal(c, L_VA, dbl);
    emit_lane_subnormal(c, L_VB, dbl);
    simd(c, WASM_SIMD_V128_OR);
    emit_lane_subnormal(c, L_VR, dbl);
    simd(c, WASM_SIMD_V128_OR);
    simd(c, WASM_SIMD_V128_NOT);
    emit_all_lanes(c, q);
    lget(c, L_STATE);
    mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPCR);
    i32c(c, (int32_t)FPCR_FZ_ONLY);
    op(c, WASM_OP_I32_EQ);
    op(c, WASM_OP_I32_AND);
    op(c, WASM_OP_I32_OR);
  }
  op(c, WASM_OP_I32_AND);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPSR);
  i32c(c, FPSR_IOC | FPSR_UFC | FPSR_IXC);
  op(c, WASM_OP_I32_AND);
  i32c(c, FPSR_IOC | FPSR_UFC | FPSR_IXC);
  op(c, WASM_OP_I32_EQ);
  op(c, WASM_OP_I32_AND);
}

/* Lane mask: local is subnormal (below the smallest normal, not zero;
 * NaN lanes compare false). */
static void emit_lane_subnormal(Ctx *c, uint32_t local, bool dbl) {
  lget(c, local);
  simd(c, dbl ? WASM_SIMD_F64X2_ABS : WASM_SIMD_F32X4_ABS);
  if (dbl) f64c(c, FP_MIN_NORMAL_D);
  else f32c(c, FP_MIN_NORMAL_S);
  simd(c, dbl ? WASM_SIMD_F64X2_SPLAT : WASM_SIMD_F32X4_SPLAT);
  simd(c, dbl ? WASM_SIMD_F64X2_LT : WASM_SIMD_F32X4_LT);
  emit_lane_zero(c, local, dbl);
  simd(c, WASM_SIMD_V128_ANDNOT);
}

/* v128: all ones when FPSR.flag is already set (raising it again changes
 * nothing), else zeros. */
static void emit_fpsr_flag_lanes(Ctx *c, uint32_t flag) {
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPSR);
  i32c(c, (int32_t)flag);
  op(c, WASM_OP_I32_AND);
  op(c, WASM_OP_I32_EQZ);
  i32c(c, 1);
  op(c, WASM_OP_I32_SUB);
  simd(c, WASM_SIMD_I32X4_SPLAT);
}

/* The subnormal lanes of `local` become the signed zero FZ flushes them
 * to (emit_fp_else_flushed's retry). */
static void emit_flush_lanes(Ctx *c, uint32_t local, bool dbl) {
  lget(c, local);
  emit_lane_subnormal(c, local, dbl);
  v128_splat_bits(c, dbl ? ~FP_SIGN_D : (uint64_t)(uint32_t)~FP_SIGN_S, dbl); /* keep the sign */
  simd(c, WASM_SIMD_V128_AND);
  simd(c, WASM_SIMD_V128_ANDNOT);
  lset(c, local);
}

/* The exact arm of a vector FP fast path whose inputs are `locals`, in a
 * region compiled FZ-capable: with FPCR.FZ and FPSR.IDC set and a
 * subnormal input lane, the operation again natively on the inputs flushed
 * - the architecture's flushed zeros, raising nothing new; otherwise the
 * helper. Opens that retry; the caller emits it (its own exact arm the
 * helper) and closes with fp_end_flushed. Cold code: TOTK feeds subnormal
 * lanes to vector FMUL/FMLA/compares under FZ all the time, but flushing
 * on the fast path cost more than the helper calls it saved; this retry
 * too, so far (flush_retry). */
static void fp_else_flushed(Ctx *c, const uint32_t *locals, uint32_t count, bool dbl) {
  jit_note_fast_path(c->insn);
  else_(c);
  for (uint32_t i = 0; i < count; i++) {
    emit_lane_subnormal(c, locals[i], dbl);
    if (i) simd(c, WASM_SIMD_V128_OR);
  }
  simd(c, WASM_SIMD_V128_ANY_TRUE);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPCR);
  i32c(c, (int32_t)FPCR_FZ_ONLY);
  op(c, WASM_OP_I32_AND);
  op(c, WASM_OP_I32_EQZ);
  op(c, WASM_OP_I32_EQZ);
  op(c, WASM_OP_I32_AND);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPSR);
  i32c(c, (int32_t)FPSR_IDC);
  op(c, WASM_OP_I32_AND);
  op(c, WASM_OP_I32_EQZ);
  op(c, WASM_OP_I32_EQZ);
  op(c, WASM_OP_I32_AND);
  open_if(c, WASM_BLOCK_VOID);
}
static void fp_end_flushed(Ctx *c) {
  Sync none = {0};
  else_(c);
  emit_direct_call(c, &none);
  end_(c);
  end_(c);
}

/* FSQRT (vector). Negative and NaN lanes as the scalar form (emit_fsqrt):
 * the default NaN for a number or under DN, else the NaN made quiet;
 * native when that raises nothing new (IOC already set, or a quiet NaN).
 * The other lanes are native when every result is normal or the input a
 * zero, with FPCR as assumed and IXC already set. TOTK at Lookout Landing
 * spent ~3% of each guest core in the helper's fp_sqrt. */
static void emit_vector_fsqrt(Ctx *c, bool dbl, bool q, uint32_t n, uint32_t d) {
  const uint32_t splat = dbl ? WASM_SIMD_F64X2_SPLAT : WASM_SIMD_F32X4_SPLAT;
  load_v(c, n);
  lset(c, L_VA);
  lget(c, L_VA);
  simd(c, dbl ? WASM_SIMD_F64X2_SQRT : WASM_SIMD_F32X4_SQRT);
  lset(c, L_VR);
  lget(c, L_VA); /* L_VB: the negative numbers and the NaNs */
  if (dbl) f64c(c, 0);
  else f32c(c, 0);
  simd(c, splat);
  simd(c, dbl ? WASM_SIMD_F64X2_LT : WASM_SIMD_F32X4_LT);
  lset(c, L_VD); /* the negative numbers: they raise IOC */
  lget(c, L_VD);
  emit_lane_nan(c, L_VA, dbl);
  simd(c, WASM_SIMD_V128_OR);
  lset(c, L_VB);
  /* Per lane, those raise nothing new (no sNaN or negative number, or IOC
   * already set)... */
  lget(c, L_VD);
  emit_lane_snan(c, L_VA, dbl);
  simd(c, WASM_SIMD_V128_OR);
  simd(c, WASM_SIMD_V128_NOT);
  emit_fpsr_flag_lanes(c, FPSR_IOC);
  simd(c, WASM_SIMD_V128_OR);
  /* ...and the others give a normal result or take a zero's root */
  emit_lane_normal(c, L_VR, dbl);
  emit_lane_zero(c, L_VA, dbl);
  simd(c, WASM_SIMD_V128_OR);
  lget(c, L_VB);
  simd(c, WASM_SIMD_V128_BITSELECT);
  if (c->fz) { /* FZ: a subnormal input is a zero (and IDC) */
    emit_lane_subnormal(c, L_VA, dbl);
    simd(c, WASM_SIMD_V128_ANDNOT);
  }
  emit_all_lanes(c, q);
  emit_fp_env_ok_as(c, true);
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  emit_lane_quieted(c, L_VA, dbl); /* NaN lanes: the NaN made quiet, unless DN... */
  v128_splat_bits(c, dbl ? F64_DEFAULT_NAN : F32_DEFAULT_NAN, dbl); /* ...else the default NaN */
  emit_lane_nan(c, L_VA, dbl);
  i32c(c, 0); /* all ones when DN is clear */
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPCR);
  i32c(c, (int32_t)FPCR_DN);
  op(c, WASM_OP_I32_AND);
  op(c, WASM_OP_I32_EQZ);
  op(c, WASM_OP_I32_SUB);
  simd(c, WASM_SIMD_I32X4_SPLAT);
  simd(c, WASM_SIMD_V128_AND);
  simd(c, WASM_SIMD_V128_BITSELECT);
  lget(c, L_VR);
  lget(c, L_VB);
  simd(c, WASM_SIMD_V128_BITSELECT);
  lset(c, L_VR);
  store_v(c, d, L_VR, q);
  Sync none = {0};
  fp_else_exact(c, &none);
}

/* FRECPE / FRSQRTE (vector and scalar, singles). For a normal input the
 * estimate's fraction depends only on input bits 22-15 (FRSQRTE: and the
 * exponent's parity, bit 23), so a table holds it, filled from the
 * interpreter's own estimates; the exponent (and FRECPE's sign) is
 * arithmetic. */
#define ESTIMATE_INDEX_SHIFT 15u
#define ESTIMATE_RECIP_ENTRIES 256u   /* input bits 22-15 */
#define ESTIMATE_RSQRT_ENTRIES 512u   /* input bits 23-15 */
#define ESTIMATE_FRACTION_MASK 0x7F8000u
#define ESTIMATE_RECIP_EXP_BIAS 253u  /* FRECPE: result exponent = 253 - exponent */
#define ESTIMATE_RSQRT_EXP_BIAS 380u  /* FRSQRTE: (380 - exponent) / 2 */
#define F32_EXP_SHIFT 23u
#define F32_EXP_FIELD 0xFFu
#define F32_MIN_NORMAL_BITS 0x00800000u
#define F32_HALF_EXP_BIAS 126u        /* 0.5: an even exponent with a zero fraction */
/* FRECPE's normal results: exponents 1..252 (253 and 254 give subnormals,
 * or zero under FZ); FRSQRTE's: every positive normal. */
#define ESTIMATE_RECIP_NORMAL_SPAN (252u << F32_EXP_SHIFT)
#define ESTIMATE_RSQRT_NORMAL_SPAN (254u << F32_EXP_SHIFT)
static uint32_t g_estimate_recip[ESTIMATE_RECIP_ENTRIES];
static uint32_t g_estimate_rsqrt[ESTIMATE_RSQRT_ENTRIES];
static const uint32_t *estimate_table(bool rsqrt) {
  static bool built;
  if (!__atomic_load_n(&built, __ATOMIC_ACQUIRE)) {
    uint32_t fpsr = 0;
    FP_Env env = {.fpcr = 0, .fpsr = &fpsr};
    for (uint32_t i = 0; i < ESTIMATE_RSQRT_ENTRIES; i++) {
      const uint64_t op = ((uint64_t)F32_HALF_EXP_BIAS << F32_EXP_SHIFT) + ((uint64_t)i << ESTIMATE_INDEX_SHIFT);
      g_estimate_rsqrt[i] = (uint32_t)fp_rsqrt_estimate(FP_SINGLE, op, &env) & ESTIMATE_FRACTION_MASK;
      if (i < ESTIMATE_RECIP_ENTRIES) {
        g_estimate_recip[i] = (uint32_t)fp_recip_estimate(FP_SINGLE, op, &env) & ESTIMATE_FRACTION_MASK;
      }
    }
    __atomic_store_n(&built, true, __ATOMIC_RELEASE);
  }
  return rsqrt ? g_estimate_rsqrt : g_estimate_recip;
}
/* Native when every lane is a normal number with a normal estimate (and
 * for FRSQRTE positive): those raise nothing, whatever FPCR says. TOTK at
 * Lookout Landing sent ~33k of them per fallback report to the helper. */
static void emit_fp_estimate(Ctx *c, bool rsqrt, bool scalar, bool q, uint32_t n, uint32_t d) {
  const uint32_t lanes = scalar ? 1u : q ? 4u : 2u;
  const uint64_t table = (uint64_t)(uintptr_t)estimate_table(rsqrt);
  load_v(c, n);
  lset(c, L_VA);
  if (scalar) v128_const(c, 0, 0); /* the scalar form clears the rest of V[d] */
  else lget(c, L_VA);
  lset(c, L_VR);
  for (uint32_t lane = 0; lane < lanes; lane++) {
    lget(c, L_VA);
    simd(c, WASM_SIMD_I32X4_EXTRACT_LANE);
    wasm_u8(c->b, (uint8_t)lane);
    if (!rsqrt) {
      i32c(c, (int32_t)~FP_SIGN_S);
      op(c, WASM_OP_I32_AND);
    }
    i32c(c, (int32_t)F32_MIN_NORMAL_BITS);
    op(c, WASM_OP_I32_SUB);
    i32c(c, (int32_t)(rsqrt ? ESTIMATE_RSQRT_NORMAL_SPAN : ESTIMATE_RECIP_NORMAL_SPAN));
    op(c, WASM_OP_I32_LT_U);
    if (lane) op(c, WASM_OP_I32_AND);
  }
  fp_fast_arm(c);
  for (uint32_t lane = 0; lane < lanes; lane++) {
    lget(c, L_VR);
    lget(c, L_VA);
    simd(c, WASM_SIMD_I32X4_EXTRACT_LANE);
    wasm_u8(c->b, (uint8_t)lane);
    op(c, WASM_OP_I64_EXTEND_I32_U);
    lset(c, L_T0);
    /* the table's fraction */
    lget(c, L_T0);
    i64c(c, ESTIMATE_INDEX_SHIFT);
    op(c, WASM_OP_I64_SHR_U);
    i64c(c, (rsqrt ? ESTIMATE_RSQRT_ENTRIES : ESTIMATE_RECIP_ENTRIES) - 1u);
    op(c, WASM_OP_I64_AND);
    i64c(c, 2u);
    op(c, WASM_OP_I64_SHL);
    i64c(c, table);
    op(c, WASM_OP_I64_ADD);
    mem(c, WASM_OP_I32_LOAD, ALIGN_4, 0);
    /* | the exponent: FRSQRTE (380 - e) / 2, FRECPE 253 - e and the sign */
    i32c(c, (int32_t)(rsqrt ? ESTIMATE_RSQRT_EXP_BIAS : ESTIMATE_RECIP_EXP_BIAS));
    lget(c, L_T0);
    i64c(c, F32_EXP_SHIFT);
    op(c, WASM_OP_I64_SHR_U);
    op(c, WASM_OP_I32_WRAP_I64);
    i32c(c, (int32_t)F32_EXP_FIELD);
    op(c, WASM_OP_I32_AND);
    op(c, WASM_OP_I32_SUB);
    if (rsqrt) {
      i32c(c, 1);
      op(c, WASM_OP_I32_SHR_U);
    }
    i32c(c, (int32_t)F32_EXP_SHIFT);
    op(c, WASM_OP_I32_SHL);
    op(c, WASM_OP_I32_OR);
    if (!rsqrt) {
      lget(c, L_T0);
      op(c, WASM_OP_I32_WRAP_I64);
      i32c(c, (int32_t)FP_SIGN_S);
      op(c, WASM_OP_I32_AND);
      op(c, WASM_OP_I32_OR);
    }
    simd(c, WASM_SIMD_I32X4_REPLACE_LANE);
    wasm_u8(c->b, (uint8_t)lane);
    lset(c, L_VR);
  }
  store_v(c, d, L_VR, q && !scalar);
  Sync none = {0};
  fp_else_exact(c, &none);
}

static void pairwise_lanes(uint8_t lanes[SIMD_LANE_BYTES], uint32_t esize, uint32_t count, bool odd);

/* FADDP (vector): the pairs of n, then of m, added - the even and odd
 * elements shuffled apart and summed under VFP_ADD's rules. */
static void emit_vector_fp_pairwise_add(Ctx *c, bool dbl, bool q, uint32_t n, uint32_t m, uint32_t d) {
  const uint32_t esize = dbl ? 8u : 4u, count = (q ? SIMD_LANE_BYTES : SIMD_LANE_BYTES / 2u) / esize;
  uint8_t even[SIMD_LANE_BYTES], odd[SIMD_LANE_BYTES];
  pairwise_lanes(even, esize, count, false);
  pairwise_lanes(odd, esize, count, true);
  load_v(c, n);
  lset(c, L_VA);
  load_v(c, m);
  lset(c, L_VB);
  lget(c, L_VA);
  lget(c, L_VB);
  v128_shuffle(c, even);
  lget(c, L_VA);
  lget(c, L_VB);
  v128_shuffle(c, odd);
  simd(c, dbl ? WASM_SIMD_F64X2_ADD : WASM_SIMD_F32X4_ADD);
  lset(c, L_VR);
  emit_lane_finite(c, L_VR, dbl);
  and_lanes_not_subnormal(c, L_VR, dbl);
  and_lanes_not_subnormal(c, L_VA, dbl);
  and_lanes_not_subnormal(c, L_VB, dbl);
  emit_all_lanes(c, q);
  emit_fp_env_ok_as(c, true);
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  store_v(c, d, L_VR, q);
  Sync none = {0};
  fp_else_exact(c, &none);
}

/* FMAXP/FMINP/FMAXNMP/FMINNMP (vector): the pairs' even and odd elements
 * shuffled apart as for FADDP, then emit_vector_fp_min_max. TOTK's FMAXPs
 * were ~90k helper calls a report. */
static void emit_vector_fp_pairwise_min_max(Ctx *c, bool max, bool dbl, bool q, uint32_t n, uint32_t m,
                                            uint32_t d) {
  const uint32_t esize = dbl ? 8u : 4u, count = (q ? SIMD_LANE_BYTES : SIMD_LANE_BYTES / 2u) / esize;
  uint8_t even[SIMD_LANE_BYTES], odd[SIMD_LANE_BYTES];
  pairwise_lanes(even, esize, count, false);
  pairwise_lanes(odd, esize, count, true);
  load_v(c, n);
  lset(c, L_VD);
  load_v(c, m);
  lset(c, L_VR);
  lget(c, L_VD);
  lget(c, L_VR);
  v128_shuffle(c, even);
  lset(c, L_VA);
  lget(c, L_VD);
  lget(c, L_VR);
  v128_shuffle(c, odd);
  lset(c, L_VB);
  emit_vector_fp_min_max(c, max, dbl, q, d);
}

typedef enum Fp_Compare { FCMP_EQ, FCMP_GE, FCMP_GT, FCMP_LE, FCMP_LT } Fp_Compare;
static void emit_vector_fp_compare(Ctx *c, Fp_Compare cmp, bool dbl, bool q, bool with_zero, bool absolute,
                                   uint32_t n, uint32_t m, uint32_t d);

/* Advanced SIMD FP with a fast path; false: not one of these forms. */
static bool c_vector_fp_fast(Ctx *c, uint32_t insn) {
  if (bit(insn, 31)) return false;
  if (bits(insn, 31, 30) == 1u && bits(insn, 29, 24) == 0x1F && !bit(insn, 10) && bit(insn, 23) &&
      bits(insn, 15, 12) == 0x9) { /* FMUL (by element, scalar): Vd = Vn * Vm[index] under FMUL's rules */
    const bool dbl = bit(insn, 22);
    if (dbl && bit(insn, 21)) return false; /* L must be 0 for doubles */
    const uint32_t index = dbl ? bit(insn, 11) : ((bit(insn, 11) << 1) | bit(insn, 21));
    const uint32_t rm = bits(insn, 20, 16); /* M (bit 20) is part of Rm for single and double */
    emit_fp_arith_lane(c, dbl, 0, true, bits(insn, 9, 5), rm, index, bits(insn, 4, 0));
    return true;
  }
  if ((insn & 0xFFC0B400u) == 0x5F801000u || (insn & 0xFFE0B400u) == 0x5FC01000u) {
    /* FMLA, FMLS (by element, scalar): FMADD, FMSUB with Sd (Dd) as the addend */
    const uint32_t d = bits(insn, 4, 0);
    const bool dbl = bit(insn, 22);
    if (dbl && !host_fuses()) return false;
    if (host_fuses()) {
      emit_fp_host_fused(c, dbl, false, bit(insn, 14), bits(insn, 9, 5), bits(insn, 20, 16),
                         dbl ? bit(insn, 11) : (bit(insn, 11) << 1) | bit(insn, 21), d, 0, false, d);
      return true;
    }
    emit_fp_fused_single_as(c, false, bit(insn, 14), bits(insn, 9, 5), bits(insn, 20, 16), (bit(insn, 11) << 1) | bit(insn, 21),
                            d, 0, false, d);
    return true;
  }
  const bool q = bit(insn, 30), u = bit(insn, 29);
  const uint32_t rn = bits(insn, 9, 5), rd = bits(insn, 4, 0);
  if (bits(insn, 28, 24) == 0x0E && bit(insn, 21) && bit(insn, 10) && (bits(insn, 15, 11) >> 3) == 3u) {
    /* three same, floating point */
    const bool dbl = bit(insn, 22), a1 = bit(insn, 23);
    if (dbl && !q) return false;
    const uint32_t key = ((uint32_t)u << 4) | ((uint32_t)a1 << 3) | bits(insn, 13, 11);
    switch (key) {
    case 0x04: case 0x14: case 0x1C: case 0x15: case 0x1D: /* FCMEQ, FCMGE, FCMGT, FACGE, FACGT */
      emit_vector_fp_compare(c, key == 0x04 ? FCMP_EQ : (key & 8u) ? FCMP_GT : FCMP_GE, dbl, q, false,
                             key == 0x15 || key == 0x1D, rn, bits(insn, 20, 16), rd);
      return true;
    case 0x12: /* FADDP (vector) */
      emit_vector_fp_pairwise_add(c, dbl, q, rn, bits(insn, 20, 16), rd);
      return true;
    case 0x16: case 0x10: case 0x1E: case 0x18: /* FMAXP, FMAXNMP, FMINP, FMINNMP (vector) */
      emit_vector_fp_pairwise_min_max(c, key < 0x18, dbl, q, rn, bits(insn, 20, 16), rd);
      return true;
    default:
      break;
    }
    Vector_Fp_Op vop;
    switch (key) {
    case 0x02: vop = VFP_ADD; break;
    case 0x0A: vop = VFP_SUB; break;
    case 0x1A: vop = VFP_ABD; break;
    case 0x13: vop = VFP_MUL; break;
    case 0x17: vop = VFP_DIV; break;
    case 0x01: vop = VFP_MLA; break;
    case 0x09: vop = VFP_MLS; break;
    case 0x07: vop = VFP_RECPS; break;
    case 0x0F: vop = VFP_RSQRTS; break;
    case 0x06: case 0x00: vop = VFP_MAX; break; /* FMAX, FMAXNM */
    case 0x0E: case 0x08: vop = VFP_MIN; break; /* FMIN, FMINNM */
    default: return false;
    }
    if (dbl && !host_fuses() && (vop == VFP_MLA || vop == VFP_MLS || vop == VFP_RECPS || vop == VFP_RSQRTS)) {
      return false; /* needs a true fused multiply-add */
    }
    load_v(c, bits(insn, 20, 16));
    lset(c, L_VB);
    emit_vector_fp(c, vop, dbl, q, rn, rd);
    return true;
  }
  if (bits(insn, 28, 24) == 0x0F && !bit(insn, 10) && bit(insn, 23)) { /* by element, floating point */
    const uint32_t opcode = bits(insn, 15, 12);
    const bool dbl = bit(insn, 22);
    Vector_Fp_Op vop;
    if (opcode == 0x9 && !u) vop = VFP_MUL;
    else if (opcode == 0x1 && !u) vop = VFP_MLA;
    else if (opcode == 0x5 && !u) vop = VFP_MLS;
    else return false;
    if (dbl && (!q || bit(insn, 21) || (vop != VFP_MUL && !host_fuses()))) return false;
    const uint32_t index = dbl ? bit(insn, 11) : ((bit(insn, 11) << 1) | bit(insn, 21));
    const uint32_t rm = bits(insn, 20, 16);
    /* A scalar load and a splat, not v128.load32/64_splat: V8's Liftoff
     * (Node 24 / V8 13) returns zeros for those at memory64 addresses
     * past 4 GiB, where the state lives (docs/JIT.md, "V8 quirks"). */
    lget(c, L_STATE);
    mem(c, dbl ? WASM_OP_F64_LOAD : WASM_OP_F32_LOAD, dbl ? ALIGN_8 : ALIGN_4,
        OFF_V(rm) + index * (dbl ? sizeof(uint64_t) : sizeof(uint32_t)));
    simd(c, dbl ? WASM_SIMD_F64X2_SPLAT : WASM_SIMD_F32X4_SPLAT);
    lset(c, L_VB);
    emit_vector_fp(c, vop, dbl, q, rn, rd);
    return true;
  }
  return false;
}

/* ------------------------------------------------------------------ */
/* Integer Advanced SIMD: bitwise ops and permutes, inline.            */
/* ------------------------------------------------------------------ */

/* V[d] = shuffle(V[n], V[m]) by byte lanes (0-15 from n, 16-31 from m). */
static void emit_shuffle_store(Ctx *c, uint32_t n, uint32_t m, const uint8_t lanes[SIMD_LANE_BYTES], bool q,
                               uint32_t d) {
  load_v(c, n);
  load_v(c, m);
  v128_shuffle(c, lanes);
  lset(c, L_VR);
  store_v(c, d, L_VR, q);
}

/* Byte lanes for "result element i = (from_m ? m : n) element src[i]". */
static void element_lanes(uint8_t lanes[SIMD_LANE_BYTES], uint32_t esize_bytes, uint32_t count, const uint8_t *src,
                          const bool *from_m) {
  memset(lanes, 0, SIMD_LANE_BYTES);
  for (uint32_t i = 0; i < count; i++) {
    for (uint32_t b = 0; b < esize_bytes; b++) {
      lanes[i * esize_bytes + b] = (uint8_t)((from_m[i] ? SIMD_LANE_BYTES : 0u) + src[i] * esize_bytes + b);
    }
  }
}

/* An instruction whose result is (Vd & and_mask) | or_mask whatever the
 * other registers hold (MOVI, MVNI, ORR/BIC (immediate), FMOV (vector,
 * immediate)): the interpreter evaluates it at compile time on two
 * scratch states, Vd all zeros and all ones. */
static bool c_vector_affine_immediate(Ctx *c, uint32_t insn) {
  static Interp_State scratch;
  CPU_Vector_Register results[2];
  for (uint32_t k = 0; k < 2u; k++) {
    memset(&scratch, 0, sizeof(scratch));
    const uint64_t fill = k ? ~(uint64_t)0 : 0;
    scratch.v[bits(insn, 4, 0)].lo = fill;
    scratch.v[bits(insn, 4, 0)].hi = fill;
    if (interp_execute(&scratch, insn) != INTERP_CONTINUE) return false;
    results[k] = scratch.v[bits(insn, 4, 0)];
  }
  const uint32_t d = bits(insn, 4, 0);
  load_v(c, d);
  v128_const(c, results[1].lo, results[1].hi);
  simd(c, WASM_SIMD_V128_AND);
  v128_const(c, results[0].lo, results[0].hi);
  simd(c, WASM_SIMD_V128_OR);
  lset(c, L_VR);
  store_v(c, d, L_VR, true);
  return true;
}

#define VECTOR_MAX_LANES 16u

static bool c_vector_int_fast(Ctx *c, uint32_t insn) {
  if (bit(insn, 31)) return false;
  const bool q = bit(insn, 30), u = bit(insn, 29);
  const uint32_t size = bits(insn, 23, 22), rn = bits(insn, 9, 5), rm = bits(insn, 20, 16), rd = bits(insn, 4, 0);
  uint8_t lanes[SIMD_LANE_BYTES];
  uint8_t src[VECTOR_MAX_LANES];
  bool from_m[VECTOR_MAX_LANES];
  if (bits(insn, 28, 24) == 0x0F && bit(insn, 10) && bits(insn, 23, 19) == 0) { /* modified immediate */
    return c_vector_affine_immediate(c, insn);
  }
  if (bits(insn, 28, 24) != 0x0E) return false;
  if (bit(insn, 21) && bit(insn, 10) && bits(insn, 15, 11) == 0x03) { /* AND/BIC/ORR/ORN/EOR/BSL/BIT/BIF */
    load_v(c, rn);
    lset(c, L_VA);
    load_v(c, rm);
    lset(c, L_VB);
    const uint32_t which = ((uint32_t)u << 2) | size;
    if (which >= 5u) {
      load_v(c, rd);
      lset(c, L_VD);
    }
    switch (which) {
    case 0: lget(c, L_VA); lget(c, L_VB); simd(c, WASM_SIMD_V128_AND); break;
    case 1: lget(c, L_VA); lget(c, L_VB); simd(c, WASM_SIMD_V128_ANDNOT); break;
    case 2: lget(c, L_VA); lget(c, L_VB); simd(c, WASM_SIMD_V128_OR); break;
    case 3: lget(c, L_VA); lget(c, L_VB); simd(c, WASM_SIMD_V128_NOT); simd(c, WASM_SIMD_V128_OR); break;
    case 4: lget(c, L_VA); lget(c, L_VB); simd(c, WASM_SIMD_V128_XOR); break;
    case 5: lget(c, L_VA); lget(c, L_VB); lget(c, L_VD); simd(c, WASM_SIMD_V128_BITSELECT); break; /* BSL */
    case 6: lget(c, L_VA); lget(c, L_VD); lget(c, L_VB); simd(c, WASM_SIMD_V128_BITSELECT); break; /* BIT */
    default: lget(c, L_VD); lget(c, L_VA); lget(c, L_VB); simd(c, WASM_SIMD_V128_BITSELECT); break; /* BIF */
    }
    lset(c, L_VR);
    store_v(c, rd, L_VR, q);
    return true;
  }
  if (!bit(insn, 21) && !bit(insn, 15) && !bit(insn, 10) && u) { /* EXT */
    const uint32_t imm4 = bits(insn, 14, 11), bytes = q ? 16u : 8u;
    if (size != 0 || (!q && (imm4 & 8u))) return false;
    for (uint32_t i = 0; i < bytes; i++) {
      src[i] = (uint8_t)((imm4 + i) % bytes);
      from_m[i] = imm4 + i >= bytes;
    }
    element_lanes(lanes, 1, bytes, src, from_m);
    emit_shuffle_store(c, rn, rm, lanes, q, rd);
    return true;
  }
  const uint32_t esize = 1u << size, count = (q ? 16u : 8u) / esize;
  if (!bit(insn, 21) && !bit(insn, 15) && bits(insn, 11, 10) == 2 && !u) { /* UZP/TRN/ZIP */
    const uint32_t opcode = bits(insn, 14, 12), part = (opcode >> 2) & 1u, pairs = count / 2u;
    if (size == 3 && !q) return false;
    switch (opcode & 3u) {
    case 1:
      for (uint32_t i = 0; i < count; i++) {
        const uint32_t s2 = 2u * i + part;
        from_m[i] = s2 >= count;
        src[i] = (uint8_t)(s2 % count);
      }
      break;
    case 2:
      for (uint32_t p = 0; p < pairs; p++) {
        src[2u * p] = src[2u * p + 1u] = (uint8_t)(2u * p + part);
        from_m[2u * p] = false;
        from_m[2u * p + 1u] = true;
      }
      break;
    case 3:
      for (uint32_t p = 0; p < pairs; p++) {
        src[2u * p] = src[2u * p + 1u] = (uint8_t)(part * pairs + p);
        from_m[2u * p] = false;
        from_m[2u * p + 1u] = true;
      }
      break;
    default:
      return false;
    }
    element_lanes(lanes, esize, count, src, from_m);
    emit_shuffle_store(c, rn, rm, lanes, q, rd);
    return true;
  }
  if (bit(insn, 21) && bits(insn, 11, 10) == 2 && bits(insn, 20, 17) == 0) { /* two-reg misc: REV16/32/64 */
    const uint32_t opcode = bits(insn, 16, 12);
    const uint32_t key = ((uint32_t)u << 5) | opcode;
    if (key != 0x00 && key != 0x20 && key != 0x01) return false;
    const uint32_t container = opcode == 0x01 ? 2u : (u ? 4u : 8u); /* bytes */
    if (esize >= container) return false;
    const uint32_t per = container / esize;
    for (uint32_t i = 0; i < count; i++) {
      const uint32_t base = (i / per) * per;
      src[i] = (uint8_t)(base + (per - 1u - (i - base)));
      from_m[i] = false;
    }
    element_lanes(lanes, esize, count, src, from_m);
    emit_shuffle_store(c, rn, rn, lanes, q, rd);
    return true;
  }
  if (!bit(insn, 21) && bit(insn, 10) && bits(insn, 23, 21) == 0 && !bit(insn, 15) && !u &&
      bits(insn, 14, 11) == 0) { /* DUP (element) */
    const uint32_t imm5 = bits(insn, 20, 16);
    uint32_t lsize = 0;
    while (lsize < 4u && !((imm5 >> lsize) & 1u)) lsize++;
    if (lsize > 3u || (lsize == 3u && !q)) return false;
    const uint32_t lbytes = 1u << lsize, lcount = (q ? 16u : 8u) / lbytes;
    for (uint32_t i = 0; i < lcount; i++) {
      src[i] = (uint8_t)(imm5 >> (lsize + 1u));
      from_m[i] = false;
    }
    element_lanes(lanes, lbytes, lcount, src, from_m);
    emit_shuffle_store(c, rn, rn, lanes, q, rd);
    return true;
  }
  return false;
}

/* ------------------------------------------------------------------ */
/* More Advanced SIMD inline: element moves, FP misc, pairwise, widening */
/* ------------------------------------------------------------------ */

static const uint8_t k_element_load_u[4] = {WASM_OP_I64_LOAD8_U, WASM_OP_I64_LOAD16_U, WASM_OP_I64_LOAD32_U,
                                            WASM_OP_I64_LOAD};
static const uint8_t k_element_load_s[4] = {WASM_OP_I64_LOAD8_S, WASM_OP_I64_LOAD16_S, WASM_OP_I64_LOAD32_S,
                                            WASM_OP_I64_LOAD};
static const uint8_t k_element_store[4] = {WASM_OP_I64_STORE8, WASM_OP_I64_STORE16, WASM_OP_I64_STORE32,
                                           WASM_OP_I64_STORE};
#define ELEMENT_SIZES 4u /* log2 bytes: 0 B, 1 H, 2 S, 3 D */

/* A copy-group imm5: the element size (its lowest set bit) and index. */
static bool imm5_element(uint32_t imm5, uint32_t *lsize, uint32_t *index) {
  uint32_t s = 0;
  while (s < ELEMENT_SIZES && !((imm5 >> s) & 1u)) s++;
  if (s >= ELEMENT_SIZES) return false;
  *lsize = s;
  *index = imm5 >> (s + 1u);
  return true;
}

/* DUP (general), INS (general and element), SMOV, UMOV, and scalar DUP
 * (element): moves only, done on the register file in memory. */
static bool c_simd_copy(Ctx *c, uint32_t insn) {
  if (bit(insn, 31) || bits(insn, 23, 21) != 0 || bit(insn, 15) || !bit(insn, 10)) return false;
  const bool q = bit(insn, 30), op_bit = bit(insn, 29);
  const uint32_t imm4 = bits(insn, 14, 11), rn = bits(insn, 9, 5), rd = bits(insn, 4, 0);
  uint32_t lsize = 0, index = 0;
  if (!imm5_element(bits(insn, 20, 16), &lsize, &index)) return false;
  const uint32_t esize = 1u << lsize;
  if (bits(insn, 28, 24) == 0x1E) { /* scalar DUP (element): Vd = Vn.T[i], the rest zeroed */
    if (!q || op_bit || imm4 != 0) return false;
    lget(c, L_STATE);
    mem(c, k_element_load_u[lsize], lsize, OFF_V(rn) + index * esize);
    store_fp_bits(c, rd);
    return true;
  }
  if (bits(insn, 28, 24) != 0x0E) return false;
  if (op_bit) { /* INS (element) */
    if (!q) return false;
    lget(c, L_STATE);
    lget(c, L_STATE);
    mem(c, k_element_load_u[lsize], lsize, OFF_V(rn) + (imm4 >> lsize) * esize);
    mem(c, k_element_store[lsize], lsize, OFF_V(rd) + index * esize);
    return true;
  }
  static const uint32_t splat[ELEMENT_SIZES] = {WASM_SIMD_I8X16_SPLAT, WASM_SIMD_I16X8_SPLAT, WASM_SIMD_I32X4_SPLAT,
                                                WASM_SIMD_I64X2_SPLAT};
  switch (imm4) {
  case 1: /* DUP (general) */
    if (lsize == 3u && !q) return false;
    get_x(c, rn);
    if (lsize < 3u) op(c, WASM_OP_I32_WRAP_I64);
    simd(c, splat[lsize]);
    lset(c, L_VR);
    store_v(c, rd, L_VR, q);
    return true;
  case 3: /* INS (general) */
    if (!q) return false;
    lget(c, L_STATE);
    get_x(c, rn);
    mem(c, k_element_store[lsize], lsize, OFF_V(rd) + index * esize);
    return true;
  case 5: case 7: { /* SMOV, UMOV */
    const bool is_signed = imm4 == 5u;
    if (is_signed ? lsize >= (q ? 3u : 2u) : (q ? lsize != 3u : lsize == 3u)) return false;
    lget(c, L_STATE);
    mem(c, is_signed ? k_element_load_s[lsize] : k_element_load_u[lsize], lsize, OFF_V(rn) + index * esize);
    if (is_signed && !q) mask32(c);
    set_x(c, rd);
    return true;
  }
  default:
    return false;
  }
}

/* f32x4/f64x2 splat of 0.0. */
static void v128_fp_zero(Ctx *c, bool dbl) {
  if (dbl) f64c(c, 0);
  else f32c(c, 0);
  simd(c, dbl ? WASM_SIMD_F64X2_SPLAT : WASM_SIMD_F32X4_SPLAT);
}

/* i32 guard for a compare of L_VA with L_VB: FPCR as fz_safe arms assume,
 * and every active lane exact natively. A NaN lane compares false, as in
 * wasm, raising IOC (FCMEQ: from a signalling NaN only), so it is native
 * once IOC is set. Under FZ a subnormal lane compares as zero and raises
 * IDC: the exact arm (and its flushed retry, fp_else_flushed). */
static void emit_compare_lanes_ok(Ctx *c, Fp_Compare cmp, bool dbl, bool q) {
  if (cmp == FCMP_EQ) {
    emit_lane_snan(c, L_VA, dbl);
    emit_lane_snan(c, L_VB, dbl);
    simd(c, WASM_SIMD_V128_OR);
    simd(c, WASM_SIMD_V128_NOT);
  } else {
    emit_lane_nan(c, L_VA, dbl);
    emit_lane_nan(c, L_VB, dbl);
    simd(c, WASM_SIMD_V128_OR);
    simd(c, WASM_SIMD_V128_NOT);
  }
  emit_fpsr_flag_lanes(c, FPSR_IOC);
  simd(c, WASM_SIMD_V128_OR);
  if (c->fz) {
    emit_lane_subnormal(c, L_VA, dbl);
    emit_lane_subnormal(c, L_VB, dbl);
    simd(c, WASM_SIMD_V128_OR);
    simd(c, WASM_SIMD_V128_ANDNOT);
  }
  emit_all_lanes(c, q);
  emit_fpcr_mode(c, true);
  op(c, WASM_OP_I32_AND);
}

/* Vector SCVTF/UCVTF: one rounding per lane (wasm rounds to nearest). */
static void emit_vector_int_to_fp(Ctx *c, bool dbl, bool q, bool is_unsigned, uint32_t n, uint32_t d) {
  load_v(c, n);
  if (!dbl) {
    simd(c, is_unsigned ? WASM_SIMD_F32X4_CONVERT_I32X4_U : WASM_SIMD_F32X4_CONVERT_I32X4_S);
  } else { /* no i64x2 conversion: lane by lane */
    lset(c, L_VA);
    for (uint32_t lane = 0; lane < 2u; lane++) {
      if (lane) lget(c, L_VR);
      lget(c, L_VA);
      simd(c, WASM_SIMD_I64X2_EXTRACT_LANE);
      wasm_u8(c->b, (uint8_t)lane);
      op(c, is_unsigned ? WASM_OP_F64_CONVERT_I64_U : WASM_OP_F64_CONVERT_I64_S);
      if (lane) {
        simd(c, WASM_SIMD_F64X2_REPLACE_LANE);
        wasm_u8(c->b, (uint8_t)lane);
      } else {
        simd(c, WASM_SIMD_F64X2_SPLAT);
      }
      lset(c, L_VR);
    }
    lget(c, L_VR);
  }
  lset(c, L_VR);
  emit_fp_env_ok_as(c, true); /* integers convert to normals or zeros: FZ changes nothing */
  fp_fast_arm(c);
  store_v(c, d, L_VR, q);
  Sync none = {0};
  fp_else_exact(c, &none);
}

/* Vector FCVTZS/FCVTZU: every active lane in range (no saturation, no
 * NaN: no IOC) - or, for singles, IOC already set - then truncation,
 * which only ever sets the sticky IXC. TOTK runs these under FZ. */
static void emit_vector_fp_to_int(Ctx *c, bool dbl, bool q, bool is_unsigned, uint32_t n, uint32_t d) {
  load_v(c, n);
  lset(c, L_VA);
  if (!dbl) {
    lget(c, L_VA);
    f32c(c, is_unsigned ? F32_MINUS_ONE : F32_MINUS_2_31);
    simd(c, WASM_SIMD_F32X4_SPLAT);
    simd(c, is_unsigned ? WASM_SIMD_F32X4_GT : WASM_SIMD_F32X4_GE);
    lget(c, L_VA);
    f32c(c, is_unsigned ? F32_2_32 : F32_2_31);
    simd(c, WASM_SIMD_F32X4_SPLAT);
    simd(c, WASM_SIMD_F32X4_LT);
  } else {
    lget(c, L_VA);
    f64c(c, is_unsigned ? F64_MINUS_ONE : F64_MINUS_2_63);
    simd(c, WASM_SIMD_F64X2_SPLAT);
    simd(c, is_unsigned ? WASM_SIMD_F64X2_GT : WASM_SIMD_F64X2_GE);
    lget(c, L_VA);
    f64c(c, is_unsigned ? F64_2_64 : F64_2_63);
    simd(c, WASM_SIMD_F64X2_SPLAT);
    simd(c, WASM_SIMD_F64X2_LT);
  }
  simd(c, WASM_SIMD_V128_AND);
  if (!dbl) { /* saturating, NaN to 0: the architecture's results, raising IOC */
    emit_fpsr_flag_lanes(c, FPSR_IOC);
    simd(c, WASM_SIMD_V128_OR);
  }
  if (c->fz) { /* FZ: a subnormal input is a zero (and IDC, not IXC) */
    emit_lane_subnormal(c, L_VA, dbl);
    simd(c, WASM_SIMD_V128_ANDNOT);
  }
  emit_all_lanes(c, q);
  emit_fp_env_ok_as(c, true); /* truncation ignores the rounding mode */
  op(c, WASM_OP_I32_AND);
  fp_fast_arm(c);
  if (!dbl) {
    lget(c, L_VA);
    simd(c, is_unsigned ? WASM_SIMD_I32X4_TRUNC_SAT_F32X4_U : WASM_SIMD_I32X4_TRUNC_SAT_F32X4_S);
    lset(c, L_VR);
  } else { /* in range: the scalar truncation cannot trap */
    for (uint32_t lane = 0; lane < 2u; lane++) {
      if (lane) lget(c, L_VR);
      lget(c, L_VA);
      simd(c, WASM_SIMD_F64X2_EXTRACT_LANE);
      wasm_u8(c->b, (uint8_t)lane);
      op(c, is_unsigned ? WASM_OP_I64_TRUNC_F64_U : WASM_OP_I64_TRUNC_F64_S);
      if (lane) {
        simd(c, WASM_SIMD_I64X2_REPLACE_LANE);
        wasm_u8(c->b, (uint8_t)lane);
      } else {
        simd(c, WASM_SIMD_I64X2_SPLAT);
      }
      lset(c, L_VR);
    }
  }
  store_v(c, d, L_VR, q);
  Sync none = {0};
  fp_else_exact(c, &none);
}

/* V[d] = lane masks of V[n] cmp (V[m] or 0.0), native under
 * emit_compare_lanes_ok. `absolute`: FACGE/FACGT. */
static void emit_vector_fp_compare_as(Ctx *c, Fp_Compare cmp, bool dbl, bool q, bool with_zero, bool absolute,
                                      uint32_t n, uint32_t m, uint32_t d, bool flushed) {
  static const uint32_t ops32[5] = {WASM_SIMD_F32X4_EQ, WASM_SIMD_F32X4_GE, WASM_SIMD_F32X4_GT, WASM_SIMD_F32X4_LE,
                                    WASM_SIMD_F32X4_LT};
  static const uint32_t ops64[5] = {WASM_SIMD_F64X2_EQ, WASM_SIMD_F64X2_GE, WASM_SIMD_F64X2_GT, WASM_SIMD_F64X2_LE,
                                    WASM_SIMD_F64X2_LT};
  load_v(c, n);
  if (absolute) simd(c, dbl ? WASM_SIMD_F64X2_ABS : WASM_SIMD_F32X4_ABS);
  lset(c, L_VA);
  if (with_zero) {
    v128_fp_zero(c, dbl);
  } else {
    load_v(c, m);
    if (absolute) simd(c, dbl ? WASM_SIMD_F64X2_ABS : WASM_SIMD_F32X4_ABS);
  }
  lset(c, L_VB);
  if (flushed) {
    emit_flush_lanes(c, L_VA, dbl);
    emit_flush_lanes(c, L_VB, dbl);
  }
  emit_compare_lanes_ok(c, cmp, dbl, q);
  fp_fast_arm(c);
  lget(c, L_VA);
  lget(c, L_VB);
  simd(c, dbl ? ops64[cmp] : ops32[cmp]);
  lset(c, L_VR);
  store_v(c, d, L_VR, q);
  if (flush_retry(c) && !flushed) {
    fp_else_flushed(c, k_fp_inputs, 2u, dbl);
    emit_vector_fp_compare_as(c, cmp, dbl, q, with_zero, absolute, n, m, d, true);
    fp_end_flushed(c);
  } else {
    Sync none = {0};
    fp_else_exact(c, &none);
  }
}
static void emit_vector_fp_compare(Ctx *c, Fp_Compare cmp, bool dbl, bool q, bool with_zero, bool absolute,
                                   uint32_t n, uint32_t m, uint32_t d) {
  emit_vector_fp_compare_as(c, cmp, dbl, q, with_zero, absolute, n, m, d, false);
}

/* Scalar SCVTF/UCVTF/FCVTZS/FCVTZU (vector forms on one element): V[d]
 * as integer or FP bits, the rest zeroed. */
static void emit_scalar_lane_convert(Ctx *c, bool to_fp, bool dbl, bool is_unsigned, uint32_t n, uint32_t d,
                                     uint32_t mode) {
  const uint32_t r = fp_result_local(dbl);
  if (to_fp) {
    lget(c, L_STATE);
    if (dbl) {
      mem(c, WASM_OP_I64_LOAD, ALIGN_8, OFF_V(n));
      op(c, is_unsigned ? WASM_OP_F64_CONVERT_I64_U : WASM_OP_F64_CONVERT_I64_S);
    } else {
      mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_V(n));
      op(c, is_unsigned ? WASM_OP_F32_CONVERT_I32_U : WASM_OP_F32_CONVERT_I32_S);
    }
    lset(c, r);
    emit_fp_env_ok_as(c, true); /* an integer converts to a normal or zero: FZ changes nothing */
    fp_fast_arm(c);
    store_fp_local(c, d, dbl, r);
  } else {
    const uint32_t rounded = dbl ? L_FD3 : L_FS3;
    load_fp(c, n, dbl);
    lset(c, r);
    emit_round_value(c, mode, dbl, r); /* integral, so the truncation below is exact */
    lset(c, rounded);
    emit_truncation_in_range(c, rounded, dbl, dbl, is_unsigned);
    and_not_subnormal(c, r, dbl); /* FZ: a subnormal input is a flushed zero (and IDC) */
    emit_fp_env_ok_as(c, true); /* rounding may raise IXC: it is set */
    op(c, WASM_OP_I32_AND);
    fp_fast_arm(c);
    lget(c, rounded);
    if (dbl) {
      op(c, is_unsigned ? WASM_OP_I64_TRUNC_F64_U : WASM_OP_I64_TRUNC_F64_S);
    } else {
      op(c, is_unsigned ? WASM_OP_I32_TRUNC_F32_U : WASM_OP_I32_TRUNC_F32_S);
      op(c, WASM_OP_I64_EXTEND_I32_U);
    }
    store_fp_bits(c, d);
  }
  Sync none = {0};
  fp_else_exact(c, &none);
}

/* Two-register misc, FP forms (vector and scalar): FABS, FNEG,
 * SCVTF/UCVTF, FCVTZS/FCVTZU, and the compares with zero (vector). */
static bool c_simd_misc_fp(Ctx *c, uint32_t insn) {
  if (bit(insn, 31) || !bit(insn, 21) || bits(insn, 20, 17) != 0 || bits(insn, 11, 10) != 2) return false;
  const bool scalar = bits(insn, 28, 24) == 0x1E;
  if (!scalar && bits(insn, 28, 24) != 0x0E) return false;
  const bool q = bit(insn, 30), u = bit(insn, 29), dbl = bit(insn, 22), hi = bit(insn, 23);
  if (scalar && !q) return false;
  if (!scalar && dbl && !q) return false; /* .1D: reserved */
  const uint32_t opcode = bits(insn, 16, 12), rn = bits(insn, 9, 5), rd = bits(insn, 4, 0);
  if (opcode == 0x1D && !hi) { /* SCVTF / UCVTF */
    if (scalar) emit_scalar_lane_convert(c, true, dbl, u, rn, rd, FP_ROUND_ZERO);
    else emit_vector_int_to_fp(c, dbl, q, u, rn, rd);
    return true;
  }
  if (opcode == 0x1B && hi) { /* FCVTZS / FCVTZU */
    if (scalar) emit_scalar_lane_convert(c, false, dbl, u, rn, rd, FP_ROUND_ZERO);
    else emit_vector_fp_to_int(c, dbl, q, u, rn, rd);
    return true;
  }
  if (scalar && ((!hi && opcode >= 0x1A && opcode <= 0x1C) || (hi && opcode == 0x1A))) {
    /* FCVT{N,M,A}{S,U} and FCVTP{S,U} (TOTK's FCVTNS: ~410k helper calls per fallback report) */
    const uint32_t mode = hi ? FP_ROUND_UP : opcode == 0x1A ? FP_ROUND_NEAREST : opcode == 0x1B ? FP_ROUND_DOWN : FP_ROUND_AWAY;
    emit_scalar_lane_convert(c, false, dbl, u, rn, rd, mode);
    return true;
  }
  if (opcode == 0x1D && hi && !dbl) { /* FRECPE / FRSQRTE */
    emit_fp_estimate(c, u, scalar, q, rn, rd);
    return true;
  }
  if (scalar || !hi) return false;
  if (opcode == 0x1F && u) { /* FSQRT */
    emit_vector_fsqrt(c, dbl, q, rn, rd);
    return true;
  }
  if (opcode == 0x0F) { /* FABS / FNEG: sign bit operations, no exceptions */
    const uint64_t sign = dbl ? FP_SIGN_D : (uint64_t)FP_SIGN_S << 32 | FP_SIGN_S;
    load_v(c, rn);
    v128_const(c, u ? sign : ~sign, u ? sign : ~sign);
    simd(c, u ? WASM_SIMD_V128_XOR : WASM_SIMD_V128_AND);
    lset(c, L_VR);
    store_v(c, rd, L_VR, q);
    return true;
  }
  Fp_Compare cmp;
  if (opcode == 0x0C) cmp = u ? FCMP_GE : FCMP_GT;
  else if (opcode == 0x0D) cmp = u ? FCMP_LE : FCMP_EQ;
  else if (opcode == 0x0E && !u) cmp = FCMP_LT;
  else return false;
  emit_vector_fp_compare(c, cmp, dbl, q, true, false, rn, 0, rd);
  return true;
}

/* Byte lanes picking each pair's first (`odd` false) or second element:
 * the pairs of n, then the pairs of m (a 64-bit vector: its low half). */
static void pairwise_lanes(uint8_t lanes[SIMD_LANE_BYTES], uint32_t esize, uint32_t count, bool odd) {
  uint8_t src[VECTOR_MAX_LANES];
  bool from_m[VECTOR_MAX_LANES];
  const uint32_t half = count / 2u;
  for (uint32_t i = 0; i < count; i++) {
    from_m[i] = i >= half;
    src[i] = (uint8_t)(2u * (i % half) + (odd ? 1u : 0u));
  }
  element_lanes(lanes, esize, count, src, from_m);
}

/* ADDP, SMAXP/UMAXP, SMINP/UMINP (vector). */
static bool c_simd_pairwise(Ctx *c, uint32_t insn) {
  if (bit(insn, 31) || bits(insn, 28, 24) != 0x0E || !bit(insn, 21) || !bit(insn, 10)) return false;
  const bool q = bit(insn, 30), u = bit(insn, 29);
  const uint32_t size = bits(insn, 23, 22), opcode = bits(insn, 15, 11);
  static const uint32_t add[ELEMENT_SIZES] = {WASM_SIMD_I8X16_ADD, WASM_SIMD_I16X8_ADD, WASM_SIMD_I32X4_ADD,
                                              WASM_SIMD_I64X2_ADD};
  static const uint32_t min_s[3] = {WASM_SIMD_I8X16_MIN_S, WASM_SIMD_I16X8_MIN_S, WASM_SIMD_I32X4_MIN_S};
  uint32_t wop;
  if (opcode == 0x17 && !u) { /* ADDP */
    if (size == 3u && !q) return false;
    wop = add[size];
  } else if (opcode == 0x14 || opcode == 0x15) { /* MAXP, MINP: min_s, min_u, max_s, max_u follow each other */
    if (size == 3u) return false;
    wop = min_s[size] + (opcode == 0x14 ? 2u : 0u) + (u ? 1u : 0u);
  } else {
    return false;
  }
  const uint32_t esize = 1u << size, count = (q ? SIMD_LANE_BYTES : SIMD_LANE_BYTES / 2u) / esize;
  uint8_t even[SIMD_LANE_BYTES], odd[SIMD_LANE_BYTES];
  pairwise_lanes(even, esize, count, false);
  pairwise_lanes(odd, esize, count, true);
  load_v(c, bits(insn, 9, 5));
  lset(c, L_VA);
  load_v(c, bits(insn, 20, 16));
  lset(c, L_VB);
  lget(c, L_VA);
  lget(c, L_VB);
  v128_shuffle(c, even);
  lget(c, L_VA);
  lget(c, L_VB);
  v128_shuffle(c, odd);
  simd(c, wop);
  lset(c, L_VR);
  store_v(c, bits(insn, 4, 0), L_VR, q);
  return true;
}

/* ADDV, SMAXV/UMAXV, SMINV/UMINV: the active bytes halved log2(lanes)
 * times (the upper half shuffled onto the lower, then the lane op), and
 * element 0 kept, the rest of V[d] zeroed. TOTK's ADDV .4S was its
 * busiest helper call at Lookout Landing (~230k a report). */
static bool c_simd_across(Ctx *c, uint32_t insn) {
  if (bit(insn, 31) || bits(insn, 28, 24) != 0x0E || bits(insn, 21, 17) != 0x18 || bits(insn, 11, 10) != 2u) {
    return false;
  }
  const bool q = bit(insn, 30), u = bit(insn, 29);
  const uint32_t size = bits(insn, 23, 22), opcode = bits(insn, 16, 12);
  if (size == 3u || (size == 2u && !q)) return false;
  static const uint32_t add[3] = {WASM_SIMD_I8X16_ADD, WASM_SIMD_I16X8_ADD, WASM_SIMD_I32X4_ADD};
  static const uint32_t min_s[3] = {WASM_SIMD_I8X16_MIN_S, WASM_SIMD_I16X8_MIN_S, WASM_SIMD_I32X4_MIN_S};
  uint32_t wop;
  if (opcode == 0x1B && !u) wop = add[size]; /* ADDV */
  else if (opcode == 0x0A || opcode == 0x1A) wop = min_s[size] + (opcode == 0x0A ? 2u : 0u) + (u ? 1u : 0u);
  else return false;
  const uint32_t esize = 1u << size;
  load_v(c, bits(insn, 9, 5));
  lset(c, L_VA);
  for (uint32_t half = (q ? SIMD_LANE_BYTES : SIMD_LANE_BYTES / 2u) / 2u; half >= esize; half /= 2u) {
    uint8_t lanes[SIMD_LANE_BYTES];
    for (uint32_t i = 0; i < SIMD_LANE_BYTES; i++) lanes[i] = (uint8_t)(i < half ? half + i : i);
    lget(c, L_VA);
    lget(c, L_VA);
    lget(c, L_VA);
    v128_shuffle(c, lanes);
    simd(c, wop);
    lset(c, L_VA);
  }
  lget(c, L_VA);
  v128_const(c, (1ull << (esize * 8u)) - 1u, 0); /* element 0 only */
  simd(c, WASM_SIMD_V128_AND);
  lset(c, L_VR);
  store_v(c, bits(insn, 4, 0), L_VR, true);
  return true;
}

/* SSHLL/USHLL (and SXTL/UXTL), with the "2" forms reading the upper half. */
static bool c_simd_shift_long(Ctx *c, uint32_t insn) {
  if (bit(insn, 31) || bits(insn, 28, 23) != 0x1E || bits(insn, 15, 10) != 0x29) return false;
  const uint32_t immh = bits(insn, 22, 19);
  if (immh == 0 || (immh & 8u)) return false;
  const uint32_t lsize = (immh & 4u) ? 2u : (immh & 2u) ? 1u : 0u;
  const uint32_t shift = bits(insn, 22, 16) - (8u << lsize);
  static const uint32_t extend[3] = {WASM_SIMD_I16X8_EXTEND_LOW_I8X16_S, WASM_SIMD_I32X4_EXTEND_LOW_I16X8_S,
                                     WASM_SIMD_I64X2_EXTEND_LOW_I32X4_S};
  static const uint32_t shl[3] = {WASM_SIMD_I16X8_SHL, WASM_SIMD_I32X4_SHL, WASM_SIMD_I64X2_SHL};
  load_v(c, bits(insn, 9, 5));
  /* low_s, high_s, low_u, high_u */
  simd(c, extend[lsize] + (bit(insn, 29) ? 2u : 0u) + (bit(insn, 30) ? 1u : 0u));
  if (shift) {
    i32c(c, shift);
    simd(c, shl[lsize]);
  }
  lset(c, L_VR);
  store_v(c, bits(insn, 4, 0), L_VR, true);
  return true;
}

/* Byte lanes keeping the low half of each 2^(size+1)-byte element of a
 * vector: the narrowed elements, packed (XTN, SHRN). */
static void narrow_lanes(uint8_t lanes[SIMD_LANE_BYTES], uint32_t size) {
  const uint32_t half = 1u << size, count = SIMD_LANE_BYTES / (2u * half);
  memset(lanes, 0, SIMD_LANE_BYTES);
  for (uint32_t i = 0; i < count; i++)
    for (uint32_t b = 0; b < half; b++) lanes[i * half + b] = (uint8_t)(i * 2u * half + b);
}

/* The v128 on the stack narrowed (low halves of its elements) into Vd:
 * the low 64 bits (Q 0, upper cleared) or, for the "2" forms, the high
 * 64 bits with Vd's low half kept. */
static void store_narrowed(Ctx *c, uint32_t size, bool upper, uint32_t d) {
  uint8_t lanes[SIMD_LANE_BYTES];
  narrow_lanes(lanes, size);
  lset(c, L_VA);
  lget(c, L_VA);
  lget(c, L_VA);
  v128_shuffle(c, lanes); /* narrowed in bytes 0-7 */
  if (upper) {
    lset(c, L_VA);
    static const uint8_t join[SIMD_LANE_BYTES] = {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23};
    load_v(c, d);
    lget(c, L_VA);
    v128_shuffle(c, join);
  }
  lset(c, L_VR);
  store_v(c, d, L_VR, upper);
}

/* XTN/XTN2 (two-register misc), SHL and SHRN/SHRN2 (shift by immediate). */
static bool c_simd_narrow_shift(Ctx *c, uint32_t insn) {
  if (bit(insn, 31)) return false;
  const bool q = bit(insn, 30);
  const uint32_t rn = bits(insn, 9, 5), rd = bits(insn, 4, 0);
  if ((insn & 0xBF3FFC00u) == 0x0E212800u) { /* XTN */
    const uint32_t size = bits(insn, 23, 22);
    if (size == 3u) return false;
    load_v(c, rn);
    store_narrowed(c, size, q, rd);
    return true;
  }
  if (bits(insn, 29, 23) != 0x1Eu) return false; /* shift by immediate, U = 0 */
  const uint32_t immh = bits(insn, 22, 19), immhb = bits(insn, 22, 16), opcode = bits(insn, 15, 10);
  if (!immh) return false;
  const uint32_t size = immh & 8u ? 3u : immh & 4u ? 2u : immh & 2u ? 1u : 0u;
  static const uint32_t shl[4] = {WASM_SIMD_I8X16_SHL, WASM_SIMD_I16X8_SHL, WASM_SIMD_I32X4_SHL, WASM_SIMD_I64X2_SHL};
  static const uint32_t shr[3] = {WASM_SIMD_I16X8_SHR_U, WASM_SIMD_I32X4_SHR_U, WASM_SIMD_I64X2_SHR_U};
  if (opcode == 0x15) { /* SHL: element << (immh:immb - esize) */
    if (size == 3u && !q) return false;
    load_v(c, rn);
    i32c(c, immhb - (8u << size));
    simd(c, shl[size]);
    lset(c, L_VR);
    store_v(c, rd, L_VR, q);
    return true;
  }
  if (opcode == 0x21) { /* SHRN: (2 esize element >> (2 esize - immh:immb)), narrowed */
    if (size == 3u) return false;
    load_v(c, rn);
    i32c(c, (16u << size) - immhb);
    simd(c, shr[size]);
    store_narrowed(c, size, q, rd);
    return true;
  }
  return false;
}

/* TBL/TBX: byte lookups in one to four consecutive table registers
 * (wrapping past V31). i8x16.swizzle yields 0 for an index past 15, so
 * table k is looked up with the index minus 16 k (wrapping), and TBX keeps
 * Vd's byte where the index is past the whole table. */
#define TBL_TABLE_BYTES 16u
static bool c_simd_table(Ctx *c, uint32_t insn) {
  if (bit(insn, 31) || bits(insn, 29, 21) != 0x070u || bit(insn, 15) || bits(insn, 11, 10) != 0) return false;
  const bool q = bit(insn, 30), tbx = bit(insn, 12);
  const uint32_t regs = bits(insn, 14, 13) + 1u, rm = bits(insn, 20, 16), rn = bits(insn, 9, 5), rd = bits(insn, 4, 0);
  load_v(c, rm);
  lset(c, L_VB); /* the indices */
  for (uint32_t k = 0; k < regs; k++) {
    load_v(c, (rn + k) % 32u);
    lget(c, L_VB);
    if (k) {
      i32c(c, TBL_TABLE_BYTES * k);
      simd(c, WASM_SIMD_I8X16_SPLAT);
      simd(c, WASM_SIMD_I8X16_SUB);
    }
    simd(c, WASM_SIMD_I8X16_SWIZZLE);
    if (k) simd(c, WASM_SIMD_V128_OR);
  }
  if (tbx) {
    load_v(c, rd);
    lget(c, L_VB);
    i32c(c, TBL_TABLE_BYTES * regs);
    simd(c, WASM_SIMD_I8X16_SPLAT);
    simd(c, WASM_SIMD_I8X16_LT_U);
    simd(c, WASM_SIMD_V128_BITSELECT); /* in range: the lookup, else Vd */
  }
  lset(c, L_VR);
  store_v(c, rd, L_VR, q);
  return true;
}

/* ---- integer vector arithmetic --------------------------------------
 * Three-same (ADD/SUB, MUL/MLA/MLS, compares, CMTST, min/max, absolute
 * differences), two-register misc (ABS/NEG, compares with zero, NOT,
 * CNT) and shifts by immediate (SHL, SSHR/USHR, SSRA/USRA) map onto wasm
 * SIMD one lane size at a time. 0 marks a size wasm has no instruction
 * for; those, the saturating and halving forms, and reserved encodings
 * (64-bit lanes in a 64-bit vector) stay with the interpreter. */
enum {
  IOP_EQ, IOP_GT_S, IOP_GT_U, IOP_GE_S, IOP_GE_U, IOP_LT_S, IOP_LE_S, IOP_ABS, IOP_NEG, IOP_SHL, IOP_SHR_S, IOP_SHR_U,
  IOP_ADD, IOP_SUB, IOP_MUL, IOP_MIN_S, IOP_MIN_U, IOP_MAX_S, IOP_MAX_U, IOP_COUNT
};
static const uint8_t k_int_simd[IOP_COUNT][4] = {
    [IOP_EQ] = {0x23, 0x2D, 0x37, 0xD6},    [IOP_GT_S] = {0x27, 0x31, 0x3B, 0xD9}, [IOP_GT_U] = {0x28, 0x32, 0x3C, 0},
    [IOP_GE_S] = {0x2B, 0x35, 0x3F, 0xDB},  [IOP_GE_U] = {0x2C, 0x36, 0x40, 0},    [IOP_LT_S] = {0x25, 0x2F, 0x39, 0xD8},
    [IOP_LE_S] = {0x29, 0x33, 0x3D, 0xDA},  [IOP_ABS] = {0x60, 0x80, 0xA0, 0xC0},  [IOP_NEG] = {0x61, 0x81, 0xA1, 0xC1},
    [IOP_SHL] = {0x6B, 0x8B, 0xAB, 0xCB},   [IOP_SHR_S] = {0x6C, 0x8C, 0xAC, 0xCC}, [IOP_SHR_U] = {0x6D, 0x8D, 0xAD, 0xCD},
    [IOP_ADD] = {0x6E, 0x8E, 0xAE, 0xCE},   [IOP_SUB] = {0x71, 0x91, 0xB1, 0xD1},  [IOP_MUL] = {0, 0x95, 0xB5, 0},
    [IOP_MIN_S] = {0x76, 0x96, 0xB6, 0},    [IOP_MIN_U] = {0x77, 0x97, 0xB7, 0},   [IOP_MAX_S] = {0x78, 0x98, 0xB8, 0},
    [IOP_MAX_U] = {0x79, 0x99, 0xB9, 0},
};
#define WASM_SIMD_I8X16_POPCNT 0x62u

static bool int_op_ok(uint32_t iop, uint32_t size) { return k_int_simd[iop][size] != 0; }
static void int_op(Ctx *c, uint32_t iop, uint32_t size) { simd(c, k_int_simd[iop][size]); }

/* A lane-sized zero vector. */
static void v128_zero(Ctx *c) { v128_const(c, 0, 0); }

/* SSHL/USHL on 32-bit lanes: each lane of V[n] shifted by the signed low
 * byte of V[m]'s lane - left if positive, right (arithmetic or logical)
 * if negative. In i64 with the count clamped to 63 every case falls out:
 * a left shift past the lane leaves zero in its low 32 bits, a logical
 * right shift of the zero-extended lane gives zero, an arithmetic one
 * of the sign-extended lane fills with the sign. wasm SIMD shifts take
 * one count for all lanes, so this goes lane by lane. */
#define SHIFT_COUNT_CLAMP 63u
static void emit_vector_shift_by_register(Ctx *c, bool u, bool q, uint32_t n, uint32_t m, uint32_t d) {
  load_v(c, n);
  ltee(c, L_VA);
  lset(c, L_VR);
  load_v(c, m);
  lset(c, L_VB);
  for (uint32_t lane = 0; lane < (q ? 4u : 2u); lane++) {
    lget(c, L_VB);
    simd(c, WASM_SIMD_I32X4_EXTRACT_LANE);
    wasm_u8(c->b, (uint8_t)lane);
    op(c, WASM_OP_I32_EXTEND8_S);
    op(c, WASM_OP_I64_EXTEND_I32_S);
    lset(c, L_T1); /* the signed count */
    lget(c, L_VA);
    simd(c, WASM_SIMD_I32X4_EXTRACT_LANE);
    wasm_u8(c->b, (uint8_t)lane);
    op(c, u ? WASM_OP_I64_EXTEND_I32_U : WASM_OP_I64_EXTEND_I32_S);
    lset(c, L_T0);
    lget(c, L_VR);
    /* left: a << min(count, 63) */
    lget(c, L_T0);
    i64c(c, SHIFT_COUNT_CLAMP);
    lget(c, L_T1);
    lget(c, L_T1);
    i64c(c, SHIFT_COUNT_CLAMP);
    op(c, WASM_OP_I64_GT_S);
    op(c, WASM_OP_SELECT);
    op(c, WASM_OP_I64_SHL);
    /* right: a >> min(-count, 63) */
    lget(c, L_T0);
    i64c(c, SHIFT_COUNT_CLAMP);
    i64c(c, 0);
    lget(c, L_T1);
    op(c, WASM_OP_I64_SUB);
    lget(c, L_T1);
    i64c(c, -(int64_t)SHIFT_COUNT_CLAMP);
    op(c, WASM_OP_I64_LT_S);
    op(c, WASM_OP_SELECT);
    op(c, u ? WASM_OP_I64_SHR_U : WASM_OP_I64_SHR_S);
    lget(c, L_T1);
    i64c(c, 0);
    op(c, WASM_OP_I64_GE_S);
    op(c, WASM_OP_SELECT);
    op(c, WASM_OP_I32_WRAP_I64);
    simd(c, WASM_SIMD_I32X4_REPLACE_LANE);
    wasm_u8(c->b, (uint8_t)lane);
    lset(c, L_VR);
  }
  store_v(c, d, L_VR, q);
}

/* SADDL/UADDL/SSUBL/USUBL (and the "2" forms on the upper halves): both
 * sources widened, then added or subtracted at twice the lane size; the
 * W forms (SADDW/UADDW/SSUBW/USUBW) widen m only. */
static void emit_vector_add_sub_long(Ctx *c, bool u, bool upper, bool sub, bool wide, uint32_t size, uint32_t n,
                                     uint32_t m, uint32_t d) {
  static const uint32_t extend[3] = {WASM_SIMD_I16X8_EXTEND_LOW_I8X16_S, WASM_SIMD_I32X4_EXTEND_LOW_I16X8_S,
                                     WASM_SIMD_I64X2_EXTEND_LOW_I32X4_S};
  /* low_s, high_s, low_u, high_u */
  const uint32_t widen = extend[size] + (u ? 2u : 0u) + (upper ? 1u : 0u);
  load_v(c, n);
  if (!wide) simd(c, widen);
  load_v(c, m);
  simd(c, widen);
  int_op(c, sub ? IOP_SUB : IOP_ADD, size + 1u);
  lset(c, L_VR);
  store_v(c, d, L_VR, true);
}

/* SQXTN/SQXTN2 (and SQXTUN/SQXTUN2: `to_unsigned`) from 16- or 32-bit
 * lanes: wasm's saturating narrows of signed lanes, to signed or unsigned;
 * FPSR.QC is set when widening the result back does not give the source. */
static void emit_vector_sqxtn(Ctx *c, uint32_t size, bool upper, bool to_unsigned, uint32_t n, uint32_t d) {
  const uint32_t narrow[2] = {WASM_SIMD_I8X16_NARROW_I16X8_S + (to_unsigned ? 1u : 0u),
                              WASM_SIMD_I16X8_NARROW_I32X4_S + (to_unsigned ? 1u : 0u)};
  /* low_s, high_s, low_u */
  const uint32_t widen[2] = {WASM_SIMD_I16X8_EXTEND_LOW_I8X16_S + (to_unsigned ? 2u : 0u),
                             WASM_SIMD_I32X4_EXTEND_LOW_I16X8_S + (to_unsigned ? 2u : 0u)};
  static const uint32_t all_true[2] = {WASM_SIMD_I16X8_ALL_TRUE, WASM_SIMD_I32X4_ALL_TRUE};
  load_v(c, n);
  ltee(c, L_VA);
  lget(c, L_VA);
  simd(c, narrow[size]); /* the narrowed lanes in the low 64 bits (and again above) */
  ltee(c, L_VB);
  simd(c, widen[size]);
  lget(c, L_VA);
  int_op(c, IOP_EQ, size + 1u);
  simd(c, all_true[size]);
  op(c, WASM_OP_I32_EQZ);
  hint(c, false);
  open_if(c, WASM_BLOCK_VOID); /* saturated */
  lget(c, L_STATE);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPSR);
  i32c(c, FPSR_QC);
  op(c, WASM_OP_I32_OR);
  mem(c, WASM_OP_I32_STORE, ALIGN_4, OFF_FPSR);
  end_(c);
  if (upper) {
    static const uint8_t join[SIMD_LANE_BYTES] = {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23};
    load_v(c, d);
    lget(c, L_VB);
    v128_shuffle(c, join);
    lset(c, L_VB);
  }
  store_v(c, d, L_VB, upper);
}

static bool c_vector_int_arith(Ctx *c, uint32_t insn) {
  if (bit(insn, 31)) return false;
  const bool q = bit(insn, 30), u = bit(insn, 29);
  const uint32_t rn = bits(insn, 9, 5), rm = bits(insn, 20, 16), rd = bits(insn, 4, 0);
  if (bits(insn, 28, 24) == 0x0F && !bit(insn, 23) && bits(insn, 22, 19) != 0 && bit(insn, 10)) {
    /* Shift by immediate. */
    const uint32_t immh = bits(insn, 22, 19), immhb = bits(insn, 22, 16), opcode = bits(insn, 15, 11);
    uint32_t size = 3;
    while (size > 0 && !((immh >> size) & 1u)) size--;
    if (size == 3u && !q) return false;
    const uint32_t esize = 8u << size;
    const bool right = opcode == 0x00 || opcode == 0x02, accumulate = opcode == 0x02;
    if (!right && !(opcode == 0x0A && !u)) return false;
    uint32_t shift = right ? 2u * esize - immhb : immhb - esize;
    if (right && shift >= esize && u) { /* by the whole lane: USHR gives 0 */
      v128_zero(c);
    } else {
      load_v(c, rn);
      if (right && shift >= esize) shift = esize - 1u; /* SSHR: the sign (wasm shifts modulo the lane) */
      i32c(c, (int32_t)shift);
      int_op(c, right ? (u ? IOP_SHR_U : IOP_SHR_S) : IOP_SHL, size);
    }
    if (accumulate) {
      load_v(c, rd);
      int_op(c, IOP_ADD, size);
    }
    lset(c, L_VR);
    store_v(c, rd, L_VR, q);
    return true;
  }
  if (bits(insn, 28, 24) != 0x0E || !bit(insn, 21)) return false;
  const uint32_t size = bits(insn, 23, 22);
  if (size == 3u && !q) return false;
  if (bit(insn, 10) && bits(insn, 15, 11) == 0x08 && size == 2u) { /* SSHL, USHL */
    emit_vector_shift_by_register(c, u, q, rn, rm, rd);
    return true;
  }
  if (!bit(insn, 10) && !bit(insn, 11) && bits(insn, 15, 12) <= 0x3) {
    /* three different: (S|U)ADDL, (S|U)ADDW, (S|U)SUBL, (S|U)SUBW */
    if (size == 3u) return false;
    emit_vector_add_sub_long(c, u, q, bit(insn, 13), bit(insn, 12), size, rn, rm, rd);
    return true;
  }
  if (bit(insn, 10)) { /* three same */
    const uint32_t opcode = bits(insn, 15, 11);
    uint32_t iop;
    switch (opcode) {
    case 0x06: iop = u ? IOP_GT_U : IOP_GT_S; break;
    case 0x07: iop = u ? IOP_GE_U : IOP_GE_S; break;
    case 0x0C: iop = u ? IOP_MAX_U : IOP_MAX_S; break;
    case 0x0D: iop = u ? IOP_MIN_U : IOP_MIN_S; break;
    case 0x0E: case 0x0F: iop = u ? IOP_MAX_U : IOP_MAX_S; break; /* (S|U)AB(D|A) */
    case 0x10: iop = u ? IOP_SUB : IOP_ADD; break;
    case 0x11: iop = IOP_EQ; break; /* CMTST (U0) / CMEQ (U1) */
    case 0x12: case 0x13: iop = IOP_MUL; break; /* MLA/MLS, MUL (U0) */
    default: return false;
    }
    if (opcode == 0x13 && u) return false; /* PMUL */
    if (!int_op_ok(iop, size)) return false;
    load_v(c, rn);
    lset(c, L_VA);
    load_v(c, rm);
    lset(c, L_VB);
    switch (opcode) {
    case 0x0E: case 0x0F: /* |a - b| = max - min, modulo the lane */
      lget(c, L_VA); lget(c, L_VB); int_op(c, iop, size);
      lget(c, L_VA); lget(c, L_VB); int_op(c, u ? IOP_MIN_U : IOP_MIN_S, size);
      int_op(c, IOP_SUB, size);
      if (opcode == 0x0F) { load_v(c, rd); int_op(c, IOP_ADD, size); }
      break;
    case 0x11:
      lget(c, L_VA); lget(c, L_VB);
      if (!u) { /* CMTST: (a & b) != 0 */
        simd(c, WASM_SIMD_V128_AND);
        v128_zero(c);
        int_op(c, IOP_EQ, size);
        simd(c, WASM_SIMD_V128_NOT);
      } else {
        int_op(c, IOP_EQ, size);
      }
      break;
    case 0x12: /* MLA / MLS */
      load_v(c, rd);
      lget(c, L_VA); lget(c, L_VB); int_op(c, IOP_MUL, size);
      int_op(c, u ? IOP_SUB : IOP_ADD, size);
      break;
    default:
      lget(c, L_VA); lget(c, L_VB); int_op(c, iop, size);
      break;
    }
    lset(c, L_VR);
    store_v(c, rd, L_VR, q);
    return true;
  }
  if (bits(insn, 20, 17) != 0 || bits(insn, 11, 10) != 2) return false;
  if (bits(insn, 16, 12) == 0x14 && !u && size < 2u) { /* SQXTN */
    emit_vector_sqxtn(c, size, q, false, rn, rd);
    return true;
  }
  if (bits(insn, 16, 12) == 0x12 && u && size < 2u) { /* SQXTUN */
    emit_vector_sqxtn(c, size, q, true, rn, rd);
    return true;
  }
  if (bits(insn, 16, 12) == 0x13 && u && size < 3u) { /* SHLL/SHLL2: widened, shifted by the element size */
    static const uint32_t extend[3] = {WASM_SIMD_I16X8_EXTEND_LOW_I8X16_S, WASM_SIMD_I32X4_EXTEND_LOW_I16X8_S,
                                       WASM_SIMD_I64X2_EXTEND_LOW_I32X4_S};
    static const uint32_t shl[3] = {WASM_SIMD_I16X8_SHL, WASM_SIMD_I32X4_SHL, WASM_SIMD_I64X2_SHL};
    load_v(c, rn);
    simd(c, extend[size] + 2u + (q ? 1u : 0u)); /* low_u, high_u */
    i32c(c, (int32_t)(8u << size));
    simd(c, shl[size]);
    lset(c, L_VR);
    store_v(c, rd, L_VR, true);
    return true;
  }
  /* Two-register misc. */
  const uint32_t key = (bits(insn, 16, 12) << 1) | (u ? 1u : 0u);
  enum { CNT = 0x05u << 1, NOT = (0x05u << 1) | 1u, CMGT0 = 0x08u << 1, CMGE0 = (0x08u << 1) | 1u, CMEQ0 = 0x09u << 1,
         CMLE0 = (0x09u << 1) | 1u, CMLT0 = 0x0Au << 1, ABS = 0x0Bu << 1, NEG = (0x0Bu << 1) | 1u };
  if (((key == CNT || key == NOT) && size != 0) ||
      !(key == CNT || key == NOT || key == CMGT0 || key == CMGE0 || key == CMEQ0 || key == CMLE0 || key == CMLT0 ||
        key == ABS || key == NEG))
    return false;
  load_v(c, rn);
  switch (key) {
  case CNT: simd(c, WASM_SIMD_I8X16_POPCNT); break;
  case NOT: simd(c, WASM_SIMD_V128_NOT); break;
  case CMGT0: v128_zero(c); int_op(c, IOP_GT_S, size); break;
  case CMGE0: v128_zero(c); int_op(c, IOP_GE_S, size); break;
  case CMEQ0: v128_zero(c); int_op(c, IOP_EQ, size); break;
  case CMLE0: v128_zero(c); int_op(c, IOP_LE_S, size); break;
  case CMLT0: v128_zero(c); int_op(c, IOP_LT_S, size); break;
  case ABS: int_op(c, IOP_ABS, size); break;
  default: int_op(c, IOP_NEG, size); break;
  }
  lset(c, L_VR);
  store_v(c, rd, L_VR, q);
  return true;
}

static bool c_simd_fp(Ctx *c, uint32_t insn) {
  if (c_scalar_fp_fast(c, insn) || c_simd_scalar_step(c, insn) || c_vector_fp_fast(c, insn) ||
      c_vector_int_fast(c, insn) || c_vector_int_arith(c, insn) || c_simd_copy(c, insn) ||
      c_simd_misc_fp(c, insn) || c_simd_pairwise(c, insn) || c_simd_across(c, insn) || c_simd_shift_long(c, insn) ||
      c_simd_table(c, insn) || c_simd_narrow_shift(c, insn))
    return true;
  Sync sync = {0};
  simd_fp_sync(insn, &sync);
  emit_direct_call(c, &sync);
  return true;
}

/* ------------------------------------------------------------------ */
/* SIMD&FP loads and stores (the vector registers live in the state).  */
/* ------------------------------------------------------------------ */

/* v[t] = the `bytes` (1..16) at L_HOST + offset, zero-extended to 128
 * bits (a scalar SIMD&FP write clears the rest of the register). */
static void emit_vector_load(Ctx *c, uint32_t bytes, uint64_t offset, uint32_t t) {
  lget(c, L_STATE);
  lget(c, L_HOST);
  mem(c, load_opcode(ACCESS_LOAD_ZERO, bytes < sizeof(uint64_t) ? bytes : sizeof(uint64_t)), ALIGN_1, offset);
  mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_V(t));
  lget(c, L_STATE);
  if (bytes > sizeof(uint64_t)) {
    lget(c, L_HOST);
    mem(c, WASM_OP_I64_LOAD, ALIGN_1, offset + V_HIGH_HALF);
  } else {
    i64c(c, 0);
  }
  mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_V(t) + V_HIGH_HALF);
}

/* The low `bytes` of v[t] to `local` + offset. */
static void emit_vector_store_to(Ctx *c, uint32_t local, uint32_t bytes, uint64_t offset, uint32_t t) {
  const uint32_t low = bytes < sizeof(uint64_t) ? bytes : sizeof(uint64_t);
  lget(c, local);
  state_load64(c, OFF_V(t));
  mem(c, store_opcode(low), ALIGN_1, offset);
  if (bytes > sizeof(uint64_t)) {
    lget(c, local);
    state_load64(c, OFF_V(t) + V_HIGH_HALF);
    mem(c, WASM_OP_I64_STORE, ALIGN_1, offset + V_HIGH_HALF);
  }
}

/* Stores v[t] (and v[t2] after it) of `bytes` each at L_ADDR: inline, or
 * staged in the scratch and written by jit_helper_write (all or nothing).
 * A fault leaves through the interpreter. */
static void emit_vector_store(Ctx *c, uint32_t bytes, uint32_t t, bool pair, uint32_t t2) {
  const uint32_t total = pair ? 2u * bytes : bytes;
  open_block(c); /* $done */
  const uint32_t done = c->depth;
  open_block(c); /* $slow */
  emit_walk(c, total, VMM_PERM_W, c->depth);
  emit_vector_store_to(c, L_HOST, bytes, 0, t);
  if (pair) emit_vector_store_to(c, L_HOST, bytes, bytes, t2);
  br(c, done);
  end_(c);
  if (emit_slow_leave(c)) return;
  lget(c, L_STATE);
  i64c(c, OFF_SCRATCH);
  op(c, WASM_OP_I64_ADD);
  lset(c, L_HOST);
  emit_vector_store_to(c, L_HOST, bytes, 0, t);
  if (pair) emit_vector_store_to(c, L_HOST, bytes, bytes, t2);
  lget(c, L_STATE);
  lget(c, L_ADDR);
  i32c(c, total);
  op(c, WASM_OP_CALL);
  wasm_uleb(c->b, FUNC_WRITE);
  op(c, WASM_OP_I32_EQZ);
  hint(c, false);
  open_if(c, WASM_BLOCK_VOID);
  leave_via_interpreter(c);
  end_(c);
  end_(c); /* $done */
}

/* One SIMD&FP transfer (or pair) at L_ADDR, then the base writeback. */
static void emit_vector_transfer(Ctx *c, bool load, uint32_t bytes, uint32_t t, bool pair, uint32_t t2, uint32_t n,
                                 bool wback, uint64_t offset) {
  if (load) {
    emit_load_address(c, pair ? 2u * bytes : bytes);
    emit_vector_load(c, bytes, 0, t);
    if (pair) emit_vector_load(c, bytes, bytes, t2);
  } else {
    emit_vector_store(c, bytes, t, pair, t2);
  }
  if (wback) {
    lget(c, L_BASE);
    i64c(c, offset);
    op(c, WASM_OP_I64_ADD);
    set_xsp(c, n);
  }
}

/* L_ADDR = L_BASE (+ offset unless post-index). */
static void address_from_base(Ctx *c, uint32_t n, bool post, uint64_t offset) {
  base_to_locals(c, n);
  lget(c, L_BASE);
  if (!post) {
    i64c(c, offset);
    op(c, WASM_OP_I64_ADD);
  }
  lset(c, L_ADDR);
}

/* ---- LD1/ST1 and LD1R (Advanced SIMD structure transfers) -------------
 * LD1/ST1 of one to four consecutive registers is a plain byte copy
 * between memory and the register file; one lane, or LD1R's replicated
 * element, is a single element. The access is checked as a whole (inline
 * or through the scratch, all or nothing), then the base advances by the
 * immediate (the bytes moved) or by Xm. LD2/ST2 interleave with shuffles
 * (emit_struct2); LD3/LD4 stay with the interpreter. */
#define STRUCT_MAX_BYTES 64u

/* Stores `count` consecutive registers from t (wrapping at V31), `bytes`
 * each, at L_ADDR; like emit_vector_store for one. */
static void emit_vector_store_regs(Ctx *c, uint32_t bytes, uint32_t t, uint32_t count) {
  const uint32_t total = bytes * count;
  open_block(c); /* $done */
  const uint32_t done = c->depth;
  open_block(c); /* $slow */
  emit_walk(c, total, VMM_PERM_W, c->depth);
  for (uint32_t i = 0; i < count; i++) emit_vector_store_to(c, L_HOST, bytes, (uint64_t)i * bytes, (t + i) % 32u);
  br(c, done);
  end_(c);
  if (emit_slow_leave(c)) return;
  lget(c, L_STATE);
  i64c(c, OFF_SCRATCH);
  op(c, WASM_OP_I64_ADD);
  lset(c, L_HOST);
  for (uint32_t i = 0; i < count; i++) emit_vector_store_to(c, L_HOST, bytes, (uint64_t)i * bytes, (t + i) % 32u);
  lget(c, L_STATE);
  lget(c, L_ADDR);
  i32c(c, total);
  op(c, WASM_OP_CALL);
  wasm_uleb(c->b, FUNC_WRITE);
  op(c, WASM_OP_I32_EQZ);
  hint(c, false);
  open_if(c, WASM_BLOCK_VOID);
  leave_via_interpreter(c);
  end_(c);
  end_(c); /* $done */
}

/* One element (log2 size `lsize`) of v[t], lane `index`, to L_ADDR. */
static void emit_lanes_to(Ctx *c, uint32_t host, uint64_t offset, uint32_t lsize, uint32_t t, uint32_t index,
                          uint32_t count) { /* element `index` of V[t], V[t + 1]... beside each other */
  const uint32_t bytes = 1u << lsize;
  for (uint32_t r = 0; r < count; r++) {
    lget(c, host);
    lget(c, L_STATE);
    mem(c, k_element_load_u[lsize], ALIGN_1, OFF_V((t + r) % 32u) + (uint64_t)index * bytes);
    mem(c, k_element_store[lsize], ALIGN_1, offset + (uint64_t)r * bytes);
  }
}
static void emit_lane_store(Ctx *c, uint32_t lsize, uint32_t t, uint32_t index, uint32_t count) {
  const uint32_t total = count << lsize;
  open_block(c); /* $done */
  const uint32_t done = c->depth;
  open_block(c); /* $slow */
  emit_walk(c, total, VMM_PERM_W, c->depth);
  emit_lanes_to(c, L_HOST, 0, lsize, t, index, count);
  br(c, done);
  end_(c);
  if (emit_slow_leave(c)) return;
  emit_lanes_to(c, L_STATE, OFF_SCRATCH, lsize, t, index, count);
  lget(c, L_STATE);
  lget(c, L_ADDR);
  i32c(c, total);
  op(c, WASM_OP_CALL);
  wasm_uleb(c->b, FUNC_WRITE);
  op(c, WASM_OP_I32_EQZ);
  hint(c, false);
  open_if(c, WASM_BLOCK_VOID);
  leave_via_interpreter(c);
  end_(c);
  end_(c); /* $done */
}

/* LD2/ST2 (multiple structures): memory holds element i of V[t], then
 * element i of V[t+1], for each i. interleave_lanes: chunk `chunk` (16
 * bytes) of that image as a shuffle of (V[t], V[t+1]); deinterleave_lanes:
 * register r's bytes as a shuffle of the image's two chunks. */
static void interleave_lanes(uint8_t lanes[SIMD_LANE_BYTES], uint32_t esize, uint32_t chunk) {
  for (uint32_t i = 0; i < SIMD_LANE_BYTES; i++) {
    const uint32_t k = chunk * SIMD_LANE_BYTES + i, within = k % (2u * esize);
    lanes[i] = (uint8_t)((within < esize ? 0u : SIMD_LANE_BYTES) + k / (2u * esize) * esize + within % esize);
  }
}
static void deinterleave_lanes(uint8_t lanes[SIMD_LANE_BYTES], uint32_t esize, uint32_t r) {
  for (uint32_t j = 0; j < SIMD_LANE_BYTES; j++) lanes[j] = (uint8_t)(j / esize * 2u * esize + r * esize + j % esize);
}

/* The 16 bytes of `local` to `base` + offset. */
static void emit_v128_store_to(Ctx *c, uint32_t base, uint64_t offset, uint32_t local) {
  for (uint32_t half = 0; half < 2u; half++) {
    lget(c, base);
    lget(c, local);
    simd(c, WASM_SIMD_I64X2_EXTRACT_LANE);
    wasm_u8(c->b, (uint8_t)half);
    mem(c, WASM_OP_I64_STORE, ALIGN_1, offset + half * V_HIGH_HALF);
  }
}

/* LD2/ST2 of V[t] and V[t+1] (wrapping at V31) at L_ADDR, `esize` bytes
 * per element: the image in L_VD (and L_VR, for 32 bytes). Stores go
 * inline or staged in the scratch, as emit_vector_store_regs. TOTK's
 * ST2 .2S were ~200k helper calls a report at Lookout Landing. */
static void emit_struct2(Ctx *c, bool load, bool q, uint32_t esize, uint32_t t) {
  const uint32_t total = 2u * (q ? SIMD_LANE_BYTES : SIMD_LANE_BYTES / 2u);
  const uint32_t chunks = total / SIMD_LANE_BYTES, t2 = (t + 1u) % 32u;
  static const uint32_t image[2] = {L_VD, L_VR};
  uint8_t lanes[SIMD_LANE_BYTES];
  if (load) {
    emit_load_address(c, total);
    for (uint32_t k = 0; k < chunks; k++) {
      lget(c, L_HOST);
      mem(c, WASM_OP_I64_LOAD, ALIGN_1, (uint64_t)k * SIMD_LANE_BYTES);
      simd(c, WASM_SIMD_I64X2_SPLAT);
      lget(c, L_HOST);
      mem(c, WASM_OP_I64_LOAD, ALIGN_1, (uint64_t)k * SIMD_LANE_BYTES + V_HIGH_HALF);
      simd(c, WASM_SIMD_I64X2_REPLACE_LANE);
      wasm_u8(c->b, 1u);
      lset(c, image[k]);
    }
    for (uint32_t r = 0; r < 2u; r++) {
      deinterleave_lanes(lanes, esize, r);
      lget(c, L_VD);
      lget(c, chunks > 1u ? L_VR : L_VD);
      v128_shuffle(c, lanes);
      lset(c, L_VA);
      store_v(c, r ? t2 : t, L_VA, q);
    }
    return;
  }
  load_v(c, t);
  lset(c, L_VA);
  load_v(c, t2);
  lset(c, L_VB);
  for (uint32_t k = 0; k < chunks; k++) {
    interleave_lanes(lanes, esize, k);
    lget(c, L_VA);
    lget(c, L_VB);
    v128_shuffle(c, lanes);
    lset(c, image[k]);
  }
  open_block(c); /* $done */
  const uint32_t done = c->depth;
  open_block(c); /* $slow */
  emit_walk(c, total, VMM_PERM_W, c->depth);
  for (uint32_t k = 0; k < chunks; k++) emit_v128_store_to(c, L_HOST, (uint64_t)k * SIMD_LANE_BYTES, image[k]);
  br(c, done);
  end_(c);
  if (emit_slow_leave(c)) return;
  lget(c, L_STATE);
  i64c(c, OFF_SCRATCH);
  op(c, WASM_OP_I64_ADD);
  lset(c, L_HOST);
  for (uint32_t k = 0; k < chunks; k++) emit_v128_store_to(c, L_HOST, (uint64_t)k * SIMD_LANE_BYTES, image[k]);
  lget(c, L_STATE);
  lget(c, L_ADDR);
  i32c(c, total);
  op(c, WASM_OP_CALL);
  wasm_uleb(c->b, FUNC_WRITE);
  op(c, WASM_OP_I32_EQZ);
  hint(c, false);
  open_if(c, WASM_BLOCK_VOID);
  leave_via_interpreter(c);
  end_(c);
  end_(c); /* $done */
}

/* The base writeback of a post-indexed structure transfer. */
static void struct_writeback(Ctx *c, uint32_t n, uint32_t m, uint32_t bytes) {
  lget(c, L_BASE);
  if (m == 31u) i64c(c, bytes);
  else get_x(c, m);
  op(c, WASM_OP_I64_ADD);
  set_xsp(c, n);
}

static bool c_simd_struct(Ctx *c, uint32_t insn) {
  if (bit(insn, 31) || bits(insn, 29, 25) != 0x06) return false; /* 0011 0x: bit 24 = single structure */
  const bool q = bit(insn, 30), load = bit(insn, 22), post = bit(insn, 23);
  const uint32_t t = bits(insn, 4, 0), n = bits(insn, 9, 5), m = bits(insn, 20, 16);
  if (!post && m != 0) return false;
  const uint32_t reg_bytes = q ? 16u : 8u;
  if (!bit(insn, 24)) { /* multiple structures */
    if (bit(insn, 21)) return false;
    if (bits(insn, 15, 12) == 0x8) { /* LD2/ST2 */
      const uint32_t size = bits(insn, 11, 10);
      if (size == 3u && !q) return false;
      address_from_base(c, n, true, 0);
      emit_struct2(c, load, q, 1u << size, t);
      if (post) struct_writeback(c, n, m, 2u * reg_bytes);
      return true;
    }
    uint32_t count;
    switch (bits(insn, 15, 12)) {
    case 0x7: count = 1; break;
    case 0xA: count = 2; break;
    case 0x6: count = 3; break;
    case 0x2: count = 4; break;
    default: return false; /* LD3/LD4 */
    }
    const uint32_t total = count * reg_bytes;
    address_from_base(c, n, true, 0);
    if (load) {
      emit_load_address(c, total);
      for (uint32_t i = 0; i < count; i++) emit_vector_load(c, reg_bytes, (uint64_t)i * reg_bytes, (t + i) % 32u);
    } else {
      emit_vector_store_regs(c, reg_bytes, t, count);
    }
    if (post) struct_writeback(c, n, m, total);
    return true;
  }
  /* Single structure: LD1-LD4/ST1-ST4 (one lane of each) and LD1R-LD4R. */
  const uint32_t opcode = bits(insn, 15, 13), s_bit = bit(insn, 12), size = bits(insn, 11, 10);
  const uint32_t count = (((opcode & 1u) << 1) | bit(insn, 21)) + 1u;
  if ((opcode >> 1) == 3u) { /* LD1R & co. */
    if (!load || s_bit) return false;
    const uint32_t bytes = 1u << size;
    static const uint64_t k_replicate[4] = {0x0101010101010101ull, 0x0001000100010001ull, 0x0000000100000001ull, 1};
    address_from_base(c, n, true, 0);
    emit_load_address(c, count * bytes);
    for (uint32_t r = 0; r < count; r++) {
      const uint32_t v = (t + r) % 32u;
      lget(c, L_STATE);
      lget(c, L_HOST);
      mem(c, k_element_load_u[size], ALIGN_1, (uint64_t)r * bytes);
      i64c(c, k_replicate[size]);
      op(c, WASM_OP_I64_MUL);
      lset(c, L_VAL);
      lget(c, L_VAL);
      mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_V(v));
      lget(c, L_STATE);
      if (q) lget(c, L_VAL);
      else i64c(c, 0);
      mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_V(v) + V_HIGH_HALF);
    }
    if (post) struct_writeback(c, n, m, count * bytes);
    return true;
  }
  uint32_t lsize, index;
  switch (opcode >> 1) {
  case 0: lsize = 0; index = ((uint32_t)q << 3) | (s_bit << 2) | size; break;
  case 1:
    if (size & 1u) return false;
    lsize = 1;
    index = ((uint32_t)q << 2) | (s_bit << 1) | (size >> 1);
    break;
  default:
    if (size == 0) {
      lsize = 2;
      index = ((uint32_t)q << 1) | s_bit;
    } else if (size == 1 && !s_bit) {
      lsize = 3;
      index = q;
    } else {
      return false;
    }
    break;
  }
  const uint32_t bytes = 1u << lsize;
  address_from_base(c, n, true, 0);
  if (load) {
    emit_load_address(c, count * bytes);
    for (uint32_t r = 0; r < count; r++) {
      lget(c, L_STATE);
      lget(c, L_HOST);
      mem(c, k_element_load_u[lsize], ALIGN_1, (uint64_t)r * bytes);
      mem(c, k_element_store[lsize], ALIGN_1, OFF_V((t + r) % 32u) + (uint64_t)index * bytes);
    }
  } else {
    emit_lane_store(c, lsize, t, index, count);
  }
  if (post) struct_writeback(c, n, m, count * bytes);
  return true;
}

static bool c_vector_load_store(Ctx *c, uint32_t insn) {
  const uint32_t t = bits(insn, 4, 0), n = bits(insn, 9, 5);
  switch (bits(insn, 29, 28)) {
  case 1: { /* LDR (literal, SIMD&FP) */
    const uint32_t opc = bits(insn, 31, 30);
    if (bit(insn, 24) || opc == 3) return false;
    i64c(c, c->pc + (uint64_t)sign_extend((uint64_t)bits(insn, 23, 5) << 2, 21));
    lset(c, L_ADDR);
    emit_vector_transfer(c, true, 4u << opc, t, false, 0, 0, false, 0);
    return true;
  }
  case 2: { /* LDP/STP/LDNP/STNP (SIMD&FP) */
    const uint32_t opc = bits(insn, 31, 30), form = bits(insn, 24, 23);
    if (opc == 3) return false;
    const uint32_t bytes = 4u << opc;
    const uint64_t offset = (uint64_t)sign_extend(bits(insn, 21, 15), 7) * bytes;
    address_from_base(c, n, form == 1, offset);
    emit_vector_transfer(c, bit(insn, 22), bytes, t, true, bits(insn, 14, 10), n, form == 1 || form == 3, offset);
    return true;
  }
  case 3: { /* LDR/STR (SIMD&FP): unsigned offset, imm9, register offset */
    const uint32_t scale = (bits(insn, 23, 23) << 2) | bits(insn, 31, 30);
    if (scale > 4u) return false;
    const uint32_t bytes = 1u << scale;
    const bool load = bit(insn, 22);
    if (bit(insn, 24)) {
      get_xsp(c, n);
      i64c(c, (uint64_t)bits(insn, 21, 10) * bytes);
      op(c, WASM_OP_I64_ADD);
      lset(c, L_ADDR);
      emit_vector_transfer(c, load, bytes, t, false, 0, n, false, 0);
      return true;
    }
    if (bit(insn, 21) == 0) {
      const uint32_t form = bits(insn, 11, 10);
      if (form == 2) return false; /* no unprivileged SIMD&FP form */
      const uint64_t offset = (uint64_t)sign_extend(bits(insn, 20, 12), 9);
      address_from_base(c, n, form == 1, offset);
      emit_vector_transfer(c, load, bytes, t, false, 0, n, form == 1 || form == 3, offset);
      return true;
    }
    if (bits(insn, 11, 10) != 2) return false;
    const uint32_t option = bits(insn, 15, 13);
    if (!(option & 2u)) return false;
    get_xsp(c, n);
    get_x(c, bits(insn, 20, 16));
    if (option == 2) mask32(c);
    else if (option == 6) op(c, WASM_OP_I64_EXTEND32_S);
    if (bit(insn, 12) && scale) {
      i64c(c, scale);
      op(c, WASM_OP_I64_SHL);
    }
    op(c, WASM_OP_I64_ADD);
    lset(c, L_ADDR);
    emit_vector_transfer(c, load, bytes, t, false, 0, n, false, 0);
    return true;
  }
  default: { /* LD1-LD4 & co.: LD3/LD4/ST3/ST4 of whole registers are the interpreter's, called directly */
    if (bit(insn, 31)) return false;
    if (c_simd_struct(c, insn)) return true;
    Sync sync = {0};
    sync_xsp(&sync, n);
    sync_x(&sync, bits(insn, 20, 16));
    emit_direct_call(c, &sync);
    return true;
  }
  }
}

/* ------------------------------------------------------------------ */
/* Exclusive and acquire/release (interp_load_store.c, exclusive()).   */
/* ------------------------------------------------------------------ */

/* atomic.fence (threads proposal: 0xFE prefix, opcode 0x03, flags 0). */
#define WASM_ATOMIC_PREFIX 0xFEu
#define WASM_ATOMIC_FENCE 0x03u

/* A full fence, emitted only into code compiled while guest threads run
 * on several host threads (cpu_multicore(), docs/PARALLEL.md): the
 * interpreter's ordering rules, inline. Each core compiles its own code,
 * and the mode never changes while cores exist. */
static void emit_multicore_fence(Ctx *c) {
  if (!cpu_multicore()) return;
  op(c, WASM_ATOMIC_PREFIX);
  op(c, WASM_ATOMIC_FENCE);
  op(c, 0);
  emit_tlb_recheck(c);
}


/* i64.atomic.rmw{8,16,32,}.cmpxchg_u (threads proposal, 0xFE prefix). */
#define WASM_ATOMIC_I64_CMPXCHG 0x49u
#define WASM_ATOMIC_I64_CMPXCHG8_U 0x4Cu
#define WASM_ATOMIC_I64_CMPXCHG16_U 0x4Du
#define WASM_ATOMIC_I64_CMPXCHG32_U 0x4Eu

static uint32_t cmpxchg_opcode(uint32_t size) {
  switch (size) {
  case 1: return WASM_ATOMIC_I64_CMPXCHG8_U;
  case 2: return WASM_ATOMIC_I64_CMPXCHG16_U;
  case 4: return WASM_ATOMIC_I64_CMPXCHG32_U;
  default: return WASM_ATOMIC_I64_CMPXCHG;
  }
}

static uint32_t log2_size(uint32_t size) { return size == 8u ? 3u : size == 4u ? 2u : size == 2u ? 1u : 0u; }

/* i32.atomic.load / i32.atomic.rmw.add (threads proposal, 0xFE prefix). */
#define WASM_ATOMIC_I32_LOAD 0x10u
#define WASM_ATOMIC_I64_LOAD 0x11u
#define WASM_ATOMIC_I32_STORE 0x17u
#define WASM_ATOMIC_I32_RMW_ADD 0x1Eu
#define WASM_ATOMIC_I32_RMW_CMPXCHG 0x48u

/* After a fence (an acquire, DMB, DSB): the region's translation caches
 * empty if another core unmapped or reprotected anything since they were
 * filled. A region otherwise keeps them until it exits, and a guest thread
 * spinning in one region on another thread's signal then used a page that
 * thread had unmapped and mapped again (Tears of the Kingdom decommits and
 * recommits heap pages all the time) through its old physical page - by
 * then another allocation's: its decoder wrote over a thread stack's
 * pages and loaded data went bad (about one boot in four; none with the
 * interpreter, which walks the tables on every access). On hardware the
 * barrier makes the other core's page-table changes visible. */
static void emit_tlb_recheck(Ctx *c) {
  if (c->discover || !c->uses_tlb) return;
  state_load64(c, OFF_TLB_GENERATION);
  i64c(c, c->link->map_generation_address);
  op(c, WASM_ATOMIC_PREFIX);
  wasm_uleb(c->b, WASM_ATOMIC_I64_LOAD);
  wasm_uleb(c->b, ALIGN_8);
  wasm_uleb(c->b, 0);
  op(c, WASM_OP_I64_NE);
  hint(c, false);
  open_if(c, WASM_BLOCK_VOID);
  lget(c, L_STATE);
  i64c(c, c->link->map_generation_address);
  op(c, WASM_ATOMIC_PREFIX);
  wasm_uleb(c->b, WASM_ATOMIC_I64_LOAD);
  wasm_uleb(c->b, ALIGN_8);
  wasm_uleb(c->b, 0);
  mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_TLB_GENERATION);
  i64c(c, TLB_EMPTY);
  lset(c, L_TLB_BASE);
  state_store64_local(c, OFF_TLB_BASE, L_TLB_BASE);
  end_(c);
}

/* i64 on the stack: the address of L_ADDR's granule sequence
 * (interp_exclusive_seq_slot). */
static void emit_exclusive_seq_address(Ctx *c) {
  lget(c, L_ADDR);
  i64c(c, INTERP_EXCLUSIVE_GRANULE_BITS);
  op(c, WASM_OP_I64_SHR_U);
  i64c(c, INTERP_EXCLUSIVE_SEQ_SLOTS - 1u);
  op(c, WASM_OP_I64_AND);
  i64c(c, sizeof(uint32_t));
  op(c, WASM_OP_I64_MUL);
  i64c(c, (uint64_t)(uintptr_t)interp_exclusive_seq);
  op(c, WASM_OP_I64_ADD);
}

static void emit_atomic_i32(Ctx *c, uint32_t opcode) {
  op(c, WASM_ATOMIC_PREFIX);
  wasm_uleb(c->b, opcode);
  wasm_uleb(c->b, ALIGN_4);
  wasm_uleb(c->b, 0);
}

/* Releases the granule's sequence the store-exclusive claimed: bumped if
 * L_PASS (it stored), else as the load saw it (interp_exclusive_release). */
static void emit_exclusive_release(Ctx *c, bool stored_from_pass) {
  emit_exclusive_seq_address(c);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_EXCLUSIVE_SEQ);
  if (stored_from_pass) {
    lget(c, L_PASS);
    op(c, WASM_OP_I32_ADD);
    i32c(c, (int32_t)~INTERP_EXCLUSIVE_SEQ_LOCK);
    op(c, WASM_OP_I32_AND);
  }
  emit_atomic_i32(c, WASM_ATOMIC_I32_STORE);
}

/* Multicore STXR / STLXR of one register (the interpreter's
 * store_exclusive_shared, inline): it passes iff this thread's monitor is
 * set on this address and size, it claims the granule's sequence as its
 * load saw it, and memory still holds what the LDXR read
 * (state->exclusive_value) - one host compare-and-swap, seq_cst, so a
 * store by another core in between makes it fail rather than be lost.
 * Unmapped or read-only pages leave through the interpreter, which faults
 * precisely; a failing store still probes translation, as serially
 * (`probe`; the A32 interpreter does not). Pairs of words (A32's
 * doublewords, STXP W) store x[t] in the low and x[t2] in the high word
 * (`t2` = NO_PAIR otherwise). `element` 16 is STXP X: wasm swaps no 16
 * bytes at once, so it compares and stores two halves under
 * interp_exclusive_pair_lock, as the interpreter does (docs/PARALLEL.md);
 * where another core holds that, the interpreter waits for it. */
#define NO_PAIR 0xFFFFFFFFu
#define EXCLUSIVE_PAIR_BYTES 16u
static void emit_store_exclusive_shared(Ctx *c, uint32_t element, uint32_t t, uint32_t t2, uint32_t rs, bool probe) {
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD8_U, ALIGN_1, OFF_EXCLUSIVE_VALID);
  state_load64(c, OFF_EXCLUSIVE_ADDRESS);
  lget(c, L_ADDR);
  op(c, WASM_OP_I64_EQ);
  op(c, WASM_OP_I32_AND);
  hint(c, true);
  open_if(c, WASM_BLOCK_VOID); /* the monitor holds this address */
  /* A store wider than its load (interp_exclusive_expected) compares the
   * extra bytes with memory as it is: the interpreter does that one. A
   * narrower one compares the low bytes of what was read, as below. */
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_EXCLUSIVE_SIZE);
  i32c(c, element);
  op(c, WASM_OP_I32_LT_U);
  hint(c, false);
  open_if(c, WASM_BLOCK_VOID);
  leave_via_interpreter(c);
  end_(c);
  /* Claim the granule's sequence (interp_exclusive_claim): unlocked when
   * the load saw it, and still what it saw - one compare-and-swap. */
  emit_exclusive_seq_address(c);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_EXCLUSIVE_SEQ);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_EXCLUSIVE_SEQ);
  i32c(c, (int32_t)INTERP_EXCLUSIVE_SEQ_LOCK);
  op(c, WASM_OP_I32_OR);
  emit_atomic_i32(c, WASM_ATOMIC_I32_RMW_CMPXCHG);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_EXCLUSIVE_SEQ);
  op(c, WASM_OP_I32_EQ);
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_EXCLUSIVE_SEQ);
  i32c(c, (int32_t)INTERP_EXCLUSIVE_SEQ_LOCK);
  op(c, WASM_OP_I32_AND);
  op(c, WASM_OP_I32_EQZ);
  op(c, WASM_OP_I32_AND);
  hint(c, true);
  open_if(c, WASM_BLOCK_VOID);
  {
    open_block(c); /* $done */
    const uint32_t done = c->depth;
    open_block(c); /* $slow */
    emit_walk(c, element, VMM_PERM_W, c->depth); /* aligned: never crosses a page */
    if (element == EXCLUSIVE_PAIR_BYTES) {
      i64c(c, (uint64_t)(uintptr_t)&interp_exclusive_pair_lock);
      i32c(c, 0);
      i32c(c, 1);
      emit_atomic_i32(c, WASM_ATOMIC_I32_RMW_CMPXCHG);
      br_if(c, c->depth);
      for (uint32_t half = 0; half < EXCLUSIVE_PAIR_BYTES; half += (uint32_t)sizeof(uint64_t)) {
        lget(c, L_HOST);
        mem(c, WASM_OP_I64_LOAD, ALIGN_8, half);
        state_load64(c, OFF_EXCLUSIVE_VALUE + half);
        op(c, WASM_OP_I64_EQ);
        if (half) op(c, WASM_OP_I32_AND);
      }
      ltee(c, L_PASS);
      hint(c, true);
      open_if(c, WASM_BLOCK_VOID);
      lget(c, L_HOST);
      get_x(c, t);
      mem(c, WASM_OP_I64_STORE, ALIGN_8, 0);
      lget(c, L_HOST);
      get_x(c, t2);
      mem(c, WASM_OP_I64_STORE, ALIGN_8, sizeof(uint64_t));
      end_(c);
      i64c(c, (uint64_t)(uintptr_t)&interp_exclusive_pair_lock);
      i32c(c, 0);
      emit_atomic_i32(c, WASM_ATOMIC_I32_STORE);
    } else {
      lget(c, L_HOST);
      lget(c, L_STATE);
      mem(c, load_opcode(ACCESS_LOAD_ZERO, element), ALIGN_1, OFF_EXCLUSIVE_VALUE);
      get_x(c, t);
      if (t2 != NO_PAIR) {
        mask32(c);
        get_x(c, t2);
        i64c(c, 32);
        op(c, WASM_OP_I64_SHL);
        op(c, WASM_OP_I64_OR);
      }
      op(c, WASM_ATOMIC_PREFIX);
      wasm_uleb(c->b, cmpxchg_opcode(element));
      wasm_uleb(c->b, log2_size(element)); /* atomics need natural alignment */
      wasm_uleb(c->b, 0);
      lget(c, L_STATE);
      mem(c, load_opcode(ACCESS_LOAD_ZERO, element), ALIGN_1, OFF_EXCLUSIVE_VALUE);
      op(c, WASM_OP_I64_EQ);
      lset(c, L_PASS);
    }
    emit_exclusive_release(c, true); /* bumped iff it stored */
    br(c, done);
    end_(c); /* $slow: release unchanged, then the interpreter redoes it */
    emit_exclusive_release(c, false);
    leave_via_interpreter(c);
    end_(c); /* $done */
  }
  else_(c); /* another store-exclusive got there first */
  i32c(c, 0);
  lset(c, L_PASS);
  if (probe) emit_load_address(c, 1u);
  end_(c);
  else_(c);
  i32c(c, 0);
  lset(c, L_PASS);
  if (probe) emit_load_address(c, 1u);
  end_(c);
  lget(c, L_STATE);
  i32c(c, 0);
  mem(c, WASM_OP_I32_STORE8, ALIGN_1, OFF_EXCLUSIVE_VALID);
  lget(c, L_PASS);
  op(c, WASM_OP_I32_EQZ);
  op(c, WASM_OP_I64_EXTEND_I32_U);
  set_x(c, rs);
}

static bool c_exclusive(Ctx *c, uint32_t insn) {
  const uint32_t size = bits(insn, 31, 30);
  const bool o2 = bit(insn, 23), load = bit(insn, 22), o1 = bit(insn, 21), o0 = bit(insn, 15);
  const uint32_t rs = bits(insn, 20, 16), n = bits(insn, 9, 5), t = bits(insn, 4, 0);
  const uint32_t element = 1u << size, t2 = bits(insn, 14, 10);
  const uint32_t total = o1 ? 2u * element : element; /* LDXP & co.: x[t] and x[t2], one after the other */
  if (o1 && (o2 || size < 2u)) return false; /* LSE CAS and CASP */
  if (o2 && !o0) return false; /* LORegion: undefined */

  get_xsp(c, n);
  lset(c, L_ADDR);
  if (total > 1u) { /* alignment fault: the interpreter raises it */
    lget(c, L_ADDR);
    i64c(c, total - 1u);
    op(c, WASM_OP_I64_AND);
    op(c, WASM_OP_I64_EQZ);
    op(c, WASM_OP_I32_EQZ);
    hint(c, false);
    open_if(c, WASM_BLOCK_VOID);
    leave_via_interpreter(c);
    end_(c);
  }
  if (o2) { /* LDAR / STLR (multicore: fenced on both sides, RCsc) */
    emit_multicore_fence(c);
    if (load) {
      emit_load_address(c, element);
      emit_host_load(c, ACCESS_LOAD_ZERO, element, 0, L_VAL);
      lget(c, L_VAL);
      set_x(c, t);
    } else {
      emit_store(c, element, t, false, 0);
    }
    emit_multicore_fence(c);
    return true;
  }
  if (load) { /* LDXR / LDAXR: arm the monitor */
    if (cpu_multicore()) { /* the granule's sequence, for the store-exclusive's ABA check -
                            * read before the data (interp_load_store.c, exclusive()) */
      lget(c, L_STATE);
      emit_exclusive_seq_address(c);
      emit_atomic_i32(c, WASM_ATOMIC_I32_LOAD);
      mem(c, WASM_OP_I32_STORE, ALIGN_4, OFF_EXCLUSIVE_SEQ);
    }
    emit_load_address(c, total);
    if (total == EXCLUSIVE_PAIR_BYTES) { /* to where the store-exclusive compares them */
      for (uint32_t half = 0; half < total; half += element) {
        lget(c, L_STATE);
        lget(c, L_HOST);
        mem(c, load_opcode(ACCESS_LOAD_ZERO, element), ALIGN_1, half);
        mem(c, store_opcode(element), ALIGN_1, OFF_EXCLUSIVE_VALUE + half);
      }
    } else {
      emit_host_load(c, ACCESS_LOAD_ZERO, total, 0, L_VAL); /* a pair of words in one load: it must not tear */
    }
    lget(c, L_STATE);
    i32c(c, 1);
    mem(c, WASM_OP_I32_STORE8, ALIGN_1, OFF_EXCLUSIVE_VALID);
    state_store64_local(c, OFF_EXCLUSIVE_ADDRESS, L_ADDR);
    lget(c, L_STATE); /* what was read, for the multicore store-exclusive's compare-and-swap */
    i32c(c, total);
    mem(c, WASM_OP_I32_STORE, ALIGN_4, OFF_EXCLUSIVE_SIZE);
    if (total == EXCLUSIVE_PAIR_BYTES) {
      state_load64(c, OFF_EXCLUSIVE_VALUE);
      set_x(c, t);
      state_load64(c, OFF_EXCLUSIVE_VALUE + element);
      set_x(c, t2);
    } else {
      lget(c, L_STATE);
      lget(c, L_VAL);
      mem(c, store_opcode(total), ALIGN_1, OFF_EXCLUSIVE_VALUE);
      lget(c, L_VAL);
      if (o1) mask32(c);
      set_x(c, t);
      if (o1) {
        lget(c, L_VAL);
        i64c(c, 32);
        op(c, WASM_OP_I64_SHR_U);
        set_x(c, t2);
      }
    }
    if (o0) emit_multicore_fence(c); /* LDAXR: acquire */
    return true;
  }
  if (cpu_multicore()) { /* STXR / STLXR: a compare-and-swap */
    emit_store_exclusive_shared(c, total, t, o1 ? t2 : NO_PAIR, rs, true);
    return true;
  }
  /* STXR / STLXR: stores iff the monitor holds this address, whatever
   * the sizes (the interpreter's rule); the status register and the
   * monitor's clearing happen either way. A failing store still checks
   * translation (a 1-byte read probe). */
  lget(c, L_STATE);
  mem(c, WASM_OP_I32_LOAD8_U, ALIGN_1, OFF_EXCLUSIVE_VALID);
  state_load64(c, OFF_EXCLUSIVE_ADDRESS);
  lget(c, L_ADDR);
  op(c, WASM_OP_I64_EQ);
  op(c, WASM_OP_I32_AND);
  ltee(c, L_PASS);
  open_if(c, WASM_BLOCK_VOID);
  emit_store(c, element, t, o1, o1 ? t2 : 0);
  else_(c);
  emit_load_address(c, 1u);
  end_(c);
  lget(c, L_STATE);
  i32c(c, 0);
  mem(c, WASM_OP_I32_STORE8, ALIGN_1, OFF_EXCLUSIVE_VALID);
  lget(c, L_PASS);
  op(c, WASM_OP_I32_EQZ);
  op(c, WASM_OP_I64_EXTEND_I32_U);
  set_x(c, rs);
  return true;
}

static bool c_load_store(Ctx *c, uint32_t insn) {
  if (bit(insn, 26)) return c_vector_load_store(c, insn);
  switch (bits(insn, 29, 28)) {
  case 0: return bit(insn, 24) ? false : c_exclusive(c, insn);
  case 1: return bit(insn, 24) ? false : c_load_literal(c, insn);
  case 2: return c_pair(c, insn);
  default:
    if (bit(insn, 24)) return c_single_unsigned_offset(c, insn);
    if (bit(insn, 21) == 0) return c_single_imm9(c, insn);
    if (bits(insn, 11, 10) == 2) return c_single_register_offset(c, insn);
    return false;
  }
}

/* ------------------------------------------------------------------ */
/* Branches and system.                                                */
/* ------------------------------------------------------------------ */

typedef enum Outcome {
  OUTCOME_NEXT,     /* inlined; the block goes on */
  OUTCOME_HELPER,   /* not inlined; the interpreter runs it, block goes on */
  OUTCOME_END,      /* the block ended (an exit was emitted) */
  OUTCOME_END_HELPER, /* not inlined, and the block ends after it */
} Outcome;

static uint64_t branch_target(Ctx *c, uint32_t insn, unsigned hi, unsigned lo) {
  return c->pc + (uint64_t)sign_extend((uint64_t)bits(insn, hi, lo) << 2, hi - lo + 3u);
}

/* if (condition on stack) target else the next instruction. */
static void exit_conditional(Ctx *c, uint64_t target) {
  open_if(c, WASM_BLOCK_VOID);
  branch_to(c, target);
  else_(c);
  branch_to(c, c->pc + INSN_BYTES);
  end_(c);
}

#define SYSREG_FIELD_MASK (0xFFFFu << 5)
#define DC_ZVA_ENCODING 0xD50B7420u /* SYS #3, C7, C4, #1 with Rt = 0 */
#define DC_ZVA_BYTES 64u
#define SYS_OP1_EL0 3u
#define SYS_CRN_CACHE 7u
#define SYS_OP2_BY_VA 1u
#define SYS_CRM_DC_CVAC 10u
#define SYS_CRM_DC_CVAU 11u
#define SYS_CRM_DC_CVAP 12u
#define SYS_CRM_DC_CIVAC 14u

/* DC CVAC/CVAU/CVAP/CIVAC: data-cache maintenance, a no-op here as in the
 * interpreter (instruction fetch reads the vmm every time). Only IC IVAU
 * can mean code changed. */
static bool is_data_cache_maintenance(uint32_t insn) {
  const uint32_t crm = bits(insn, 11, 8);
  return !bit(insn, 21) && bits(insn, 20, 19) == 1u && bits(insn, 18, 16) == SYS_OP1_EL0 &&
         bits(insn, 15, 12) == SYS_CRN_CACHE && bits(insn, 7, 5) == SYS_OP2_BY_VA &&
         (crm == SYS_CRM_DC_CVAC || crm == SYS_CRM_DC_CVAU || crm == SYS_CRM_DC_CVAP || crm == SYS_CRM_DC_CIVAC);
}

static Outcome c_system(Ctx *c, uint32_t insn) {
  const bool read = bit(insn, 21);
  const uint32_t op0 = bits(insn, 20, 19), op1 = bits(insn, 18, 16);
  const uint32_t crn = bits(insn, 15, 12), op2 = bits(insn, 7, 5), rt = bits(insn, 4, 0);
  if (op0 == 0) {
    if (read || op1 != 3 || rt != REG_ZR) return OUTCOME_END_HELPER;
    if (crn == 2) return OUTCOME_NEXT; /* hints */
    if (crn == 3) {
      if (op2 == 2) { /* CLREX */
        lget(c, L_STATE);
        i32c(c, 0);
        mem(c, WASM_OP_I32_STORE8, ALIGN_1, OFF_EXCLUSIVE_VALID);
        return OUTCOME_NEXT;
      }
      if (op2 >= 4 && op2 != 7) { /* DSB, DMB, ISB */
        if (op2 != 6) emit_multicore_fence(c); /* not ISB */
        return OUTCOME_NEXT;
      }
    }
    return OUTCOME_END_HELPER;
  }
  if (op0 == 1) {
    if ((insn & ~(uint32_t)REG_ZR) == DC_ZVA_ENCODING) { /* zero the 64-byte block (DCZID_EL0.BS = 4) */
      get_x(c, rt);
      i64c(c, ~(uint64_t)(DC_ZVA_BYTES - 1u));
      op(c, WASM_OP_I64_AND);
      lset(c, L_ADDR);
      open_block(c); /* $done */
      const uint32_t done = c->depth;
      open_block(c); /* $slow: aligned, so only a fault - the interpreter raises it */
      emit_walk(c, DC_ZVA_BYTES, VMM_PERM_W, c->depth);
      for (uint32_t i = 0; i < DC_ZVA_BYTES; i += (uint32_t)sizeof(uint64_t)) {
        lget(c, L_HOST);
        i64c(c, 0);
        mem(c, WASM_OP_I64_STORE, ALIGN_1, i);
      }
      br(c, done);
      end_(c);
      leave_via_interpreter(c);
      end_(c);
      return OUTCOME_NEXT;
    }
    if (is_data_cache_maintenance(insn)) return OUTCOME_NEXT;
    return OUTCOME_END_HELPER; /* SYS: IC IVAU (flushes code) */
  }
  const uint32_t reg = insn & SYSREG_FIELD_MASK;
  if (read) {
    switch (reg) {
    case CPU_SYSREG_TPIDRRO_EL0: state_load64(c, OFF_TPIDRRO); break;
    case CPU_SYSREG_TPIDR_EL0: state_load64(c, OFF_TPIDR); break;
    case CPU_SYSREG_NZCV: load_flags(c); op(c, WASM_OP_I64_EXTEND_I32_U); break;
    case CPU_SYSREG_FPCR:
      lget(c, L_STATE);
      mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPCR);
      op(c, WASM_OP_I64_EXTEND_I32_U);
      break;
    case CPU_SYSREG_FPSR:
      lget(c, L_STATE);
      mem(c, WASM_OP_I32_LOAD, ALIGN_4, OFF_FPSR);
      op(c, WASM_OP_I64_EXTEND_I32_U);
      break;
    default: return OUTCOME_HELPER; /* counters (exact cycles), CTR, DCZID, unknown */
    }
    set_x(c, rt);
    return OUTCOME_NEXT;
  }
  switch (reg) {
  case CPU_SYSREG_NZCV:
    get_x(c, rt);
    op(c, WASM_OP_I32_WRAP_I64);
    i32c(c, CPU_PSTATE_NZCV_MASK);
    op(c, WASM_OP_I32_AND);
    store_flags(c);
    return OUTCOME_NEXT;
  case CPU_SYSREG_TPIDR_EL0:
    lget(c, L_STATE);
    get_x(c, rt);
    mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_TPIDR);
    return OUTCOME_NEXT;
  default:
    return OUTCOME_HELPER;
  }
}

static Outcome c_branch_system(Ctx *c, uint32_t insn) {
  if (bits(insn, 30, 26) == 0x05) { /* B, BL */
    if (bit(insn, 31)) { /* BL: into the callee in the region if it can be there, back at the return site */
      if (g_interp_trace_count) return OUTCOME_END_HELPER;
      const uint64_t target = branch_target(c, insn, 25, 0), back = c->pc + INSN_BYTES;
      i64c(c, back);
      set_x(c, CPU_REG_X30);
      /* (The final pass knows from the blocks: a callee discovery left out.) */
      if (!c->link->span_calls ||
          (c->discover ? find_block(c, target) < 0 && !small_callee(c, target) : find_block(c, target) < 0)) {
        i64c(c, target);
        exit_to_stack(c, JIT_EXIT_CALL);
        return OUTCOME_END;
      }
      if (c->discover && add_block(c, target)) note_call(c, target, back);
      go_to(c, target);
      return OUTCOME_END;
    }
    branch_to(c, branch_target(c, insn, 25, 0));
    return OUTCOME_END;
  }
  if (bits(insn, 30, 25) == 0x1A) { /* CBZ, CBNZ */
    get_xw(c, bits(insn, 4, 0), bit(insn, 31));
    op(c, WASM_OP_I64_EQZ);
    if (bit(insn, 24)) op(c, WASM_OP_I32_EQZ);
    exit_conditional(c, branch_target(c, insn, 23, 5));
    return OUTCOME_END;
  }
  if (bits(insn, 30, 25) == 0x1B) { /* TBZ, TBNZ */
    get_x(c, bits(insn, 4, 0));
    i64c(c, (uint64_t)1 << ((bit(insn, 31) << 5) | bits(insn, 23, 19)));
    op(c, WASM_OP_I64_AND);
    op(c, WASM_OP_I64_EQZ);
    if (bit(insn, 24)) op(c, WASM_OP_I32_EQZ);
    exit_conditional(c, branch_target(c, insn, 18, 5));
    return OUTCOME_END;
  }
  if (bits(insn, 31, 24) == 0x54) { /* B.cond */
    if (bit(insn, 4)) return OUTCOME_END_HELPER;
    emit_condition(c, bits(insn, 3, 0));
    exit_conditional(c, branch_target(c, insn, 23, 5));
    return OUTCOME_END;
  }
  if (bits(insn, 31, 22) == 0x354) return c_system(c, insn);
  if (bits(insn, 31, 25) == 0x6B) { /* BR, BLR, RET */
    const uint32_t opc = bits(insn, 24, 21);
    if (bits(insn, 20, 16) != 0x1F || bits(insn, 15, 10) != 0 || bits(insn, 4, 0) != 0 || opc > 2u) {
      return OUTCOME_END_HELPER;
    }
    if (g_interp_trace_count && opc != 0) return OUTCOME_END_HELPER;
    const uint32_t rn = bits(insn, 9, 5);
    const bool predicted = c->link->span_calls && opc == 0 && rn != REG_ZR && (c->predicted_mask & (1u << rn));
    const uint64_t prediction = predicted ? c->predicted_value[rn] : 0;
    get_x(c, rn);
    lset(c, L_NPC);
    if (opc == 1) {
      i64c(c, c->pc + INSN_BYTES);
      set_x(c, CPU_REG_X30);
    }
    if (c->discover && opc == 2) c->blocks[c->current_block].returns = true;
    if (predicted && c->discover) {
      if (small_callee(c, prediction)) (void)add_block(c, prediction);
      note_next(c, prediction);
    }
    /* Guarded internal targets: a RET to the return sites of the calls it
     * can belong to (arrange_region), a BR to the predicted PLT target;
     * anything else leaves. */
    for (uint32_t i = 0; i < c->block_count && opc != 1 && !c->discover; i++) {
      const bool candidate = opc == 2 ? set_has(&c->blocks[c->current_block].returns_to, i)
                                      : (predicted && c->blocks[i].pc == prediction);
      if (!candidate) continue;
      lget(c, L_NPC);
      i64c(c, c->blocks[i].pc);
      op(c, WASM_OP_I64_EQ);
      open_if(c, WASM_BLOCK_VOID);
      go_to(c, c->blocks[i].pc);
      end_(c);
    }
    if (opc == 0 && c->sw.entries && c->current_block == 0 && c->pc == c->sw.br_pc) {
      if (c->discover) {
        /* The way back first: without it, past one of the region's limits,
         * no arm would come round to the head inside it. */
        for (uint32_t i = 0; i < c->sw.path_length; i++) (void)add_block(c, c->sw.path[i]);
        for (uint32_t t = 0; t < c->sw.targets; t++)
          if (add_block(c, c->sw.target[t])) note_next(c, c->sw.target[t]);
      } else {
        emit_switch(c);
      }
    }
    lget(c, L_NPC);
    exit_to_stack(c, opc == 2 ? JIT_EXIT_RETURN : JIT_EXIT_INDIRECT);
    return OUTCOME_END;
  }
  return OUTCOME_END_HELPER; /* SVC, BRK, undefined */
}

/* ------------------------------------------------------------------ */
/* Blocks and modules.                                                 */
/* ------------------------------------------------------------------ */

/* The A32 front end shares this file's emitter. */
#include "cpu/backends/jit/jit_compile_a32.inc"

/* The base register of an A64 load/store (Rn, bits 9:5; 31 is SP), for
 * emit_walk's choice (the stack's accesses apart): only a heuristic, any
 * choice is correct. */
static uint32_t a64_mem_base(uint32_t insn) {
  if ((insn & A64_LDST_MASK) != A64_LDST_VALUE) return MEM_BASE_NONE;
  if ((insn & A64_LDR_LITERAL_MASK) == A64_LDR_LITERAL_VALUE) return MEM_BASE_NONE;
  return bits(insn, 9, 5);
}

/* The base register of an A32 load/store, likewise: every A32 load and
 * store (LDR/STR, the halfword and doubleword forms, LDM/STM, the
 * exclusives, VLDR/VSTR/VLDM/VSTM, VLD1/VST1) names it in bits 19:16;
 * r13 is the stack pointer and takes the SP entry, r15 (a literal) none.
 * The field is meaningless for other instructions, which do not walk. */
static uint32_t a32_mem_base(uint32_t insn) {
  const uint32_t rn = bits(insn, 19, 16);
  if (rn == A32_REG_PC) return MEM_BASE_NONE;
  return rn == A32_REG_SP ? REG_SP_BASE : rn;
}

static Outcome compile_instruction(Ctx *c, uint32_t insn) {
  if (c->a32) return a32_compile_instruction(c, insn);
  if (interp_pc_logged(c->pc)) return OUTCOME_END_HELPER; /* VOLAND_PC_LOG: jit_helper_interpret logs it (branches too) */
  switch (bits(insn, 28, 25)) {
  case 0x8: case 0x9: return c_dp_immediate(c, insn) ? OUTCOME_NEXT : OUTCOME_HELPER;
  case 0xA: case 0xB: return c_branch_system(c, insn);
  case 0x4: case 0x6: case 0xC: case 0xE: return c_load_store(c, insn) ? OUTCOME_NEXT : OUTCOME_HELPER;
  case 0x5: case 0xD: return c_dp_register(c, insn) ? OUTCOME_NEXT : OUTCOME_HELPER;
  case 0x7: case 0xF: return c_simd_fp(c, insn) ? OUTCOME_NEXT : OUTCOME_HELPER;
  default: return OUTCOME_END_HELPER; /* SVE, unallocated: undefined */
  }
}

/* VOLAND_JIT_SIZES=N (diagnostics): the wasm bytes the final pass emits
 * per guest instruction, by class (a helper instruction's call counted as
 * its own class), and every N regions a table against the modules' whole
 * size. Compiles are serialized, so plain counters do. */
enum {
  SIZE_LOAD_STORE, SIZE_LOAD_STORE_FP, SIZE_DP_IMMEDIATE, SIZE_DP_REGISTER, SIZE_BRANCH, SIZE_SIMD_FP, SIZE_HELPER,
  SIZE_A32_DP, SIZE_A32_LOAD_STORE, SIZE_A32_MULTIPLE, SIZE_A32_BRANCH, SIZE_A32_FP_LOAD_STORE, SIZE_A32_FP,
  SIZE_A32_CONDITIONAL, SIZE_CLASSES
};
static const char *const k_size_names[SIZE_CLASSES] = {
    "load/store", "FP load/store", "dp imm", "dp reg", "branch/exit", "SIMD&FP", "helper",
    "A32 dp", "A32 load/store", "A32 LDM/STM", "A32 branch", "A32 VFP/NEON load/store", "A32 VFP/NEON",
    "A32 conditional (any class, also counted there)"};
static uint64_t g_size_every, g_size_regions, g_size_module_bytes, g_size_bytes[SIZE_CLASSES], g_size_insns[SIZE_CLASSES];
static uint32_t size_class(const Ctx *c, uint32_t insn, Outcome outcome) {
  if (outcome == OUTCOME_HELPER || outcome == OUTCOME_END_HELPER) return SIZE_HELPER;
  if (c->a32) {
    if (bits(insn, 31, 28) == 0xFu) return bits(insn, 27, 24) == 0x4u ? SIZE_A32_FP_LOAD_STORE : SIZE_A32_FP;
    switch (bits(insn, 27, 25)) {
    case 0x0: return bit(insn, 7) && bit(insn, 4) && bits(insn, 6, 5) ? SIZE_A32_LOAD_STORE : SIZE_A32_DP;
    case 0x1: return SIZE_A32_DP;
    case 0x2: return SIZE_A32_LOAD_STORE;
    case 0x3: return bit(insn, 4) ? SIZE_A32_DP : SIZE_A32_LOAD_STORE;
    case 0x4: return SIZE_A32_MULTIPLE;
    case 0x5: return SIZE_A32_BRANCH;
    case 0x6: return SIZE_A32_FP_LOAD_STORE;
    default: return SIZE_A32_FP;
    }
  }
  switch (bits(insn, 28, 25)) {
  case 0x8: case 0x9: return SIZE_DP_IMMEDIATE;
  case 0xA: case 0xB: return SIZE_BRANCH;
  case 0x4: case 0x6: case 0xC: case 0xE: return bit(insn, 26) ? SIZE_LOAD_STORE_FP : SIZE_LOAD_STORE;
  case 0x5: case 0xD: return SIZE_DP_REGISTER;
  default: return SIZE_SIMD_FP;
  }
}
static void size_note(const Ctx *c, uint32_t mark, Outcome outcome) {
  if (!g_size_every || c->discover) return;
  const uint32_t k = size_class(c, c->insn, outcome);
  g_size_bytes[k] += c->b->length - mark;
  g_size_insns[k]++;
  if (c->a32 && bits(c->insn, 31, 28) < 0xEu) {
    g_size_bytes[SIZE_A32_CONDITIONAL] += c->b->length - mark;
    g_size_insns[SIZE_A32_CONDITIONAL]++;
  }
}
#define SIZE_REPORT_BYTES 1024u
static void size_region_done(uint32_t module_bytes) {
  if (!g_size_every) return;
  g_size_module_bytes += module_bytes;
  if (++g_size_regions % g_size_every) return;
  char line[SIZE_REPORT_BYTES];
  size_t at = 0;
  uint64_t insn_bytes = 0, insns = 0;
  for (uint32_t k = 0; k < SIZE_CLASSES; k++) {
    if (k != SIZE_A32_CONDITIONAL) {
      insn_bytes += g_size_bytes[k];
      insns += g_size_insns[k];
    }
    if (!g_size_insns[k] || at >= sizeof(line)) continue;
    at += (size_t)snprintf(line + at, sizeof(line) - at, " %s %.1f B x %llu (%.0f%%);", k_size_names[k],
                           (double)g_size_bytes[k] / (double)g_size_insns[k], (unsigned long long)g_size_insns[k],
                           100.0 * (double)g_size_bytes[k] / (double)g_size_module_bytes);
  }
  log_info("[jit] sizes: %llu regions, %.0f B a module, %.1f guest instructions and %.1f B of them a region;%s "
           "rest (prologue, block heads, shared code) %.0f%%",
           (unsigned long long)g_size_regions, (double)g_size_module_bytes / (double)g_size_regions,
           (double)insns / (double)g_size_regions, (double)insn_bytes / (double)g_size_regions, line,
           100.0 - 100.0 * (double)insn_bytes / (double)g_size_module_bytes);
}

/* VOLAND_JIT_HELPER=mask:value[,mask:value...] (diagnostics; ?env= in the
 * browser): A64 instructions with (insn & mask) == value are not
 * translated - the interpreter runs each through $helper - bisecting a
 * miscompile by encoding. A matching branch or system instruction (op0
 * 101x) ends its block instead and the interpreter runs it from there
 * ($helper only resumes at the next instruction). */
#define JIT_HELPER_PATTERNS 16u
#define A64_BRANCH_GROUP_MASK 0x1C000000u
#define A64_BRANCH_GROUP 0x14000000u
static uint32_t g_helper_patterns[JIT_HELPER_PATTERNS][2];
static int32_t g_helper_count = -1;
static Outcome helper_forced(uint32_t insn) {
  if (g_helper_count < 0) {
    int32_t n = 0;
    const char *v = getenv("VOLAND_JIT_HELPER");
    while (v && *v && n < (int32_t)JIT_HELPER_PATTERNS) {
      char *end;
      const uint32_t mask = (uint32_t)strtoul(v, &end, 0);
      if (*end != ':') break;
      const uint32_t value = (uint32_t)strtoul(end + 1, &end, 0);
      g_helper_patterns[n][0] = mask;
      g_helper_patterns[n][1] = value;
      n++;
      v = *end == ',' ? end + 1 : NULL;
    }
    g_helper_count = n;
  }
  for (int32_t k = 0; k < g_helper_count; k++)
    if ((insn & g_helper_patterns[k][0]) == g_helper_patterns[k][1])
      return (insn & A64_BRANCH_GROUP_MASK) == A64_BRANCH_GROUP ? OUTCOME_END_HELPER : OUTCOME_HELPER;
  return OUTCOME_NEXT;
}

/* Region block `b`'s instructions; returns how many. */
static uint32_t compile_block_code(Ctx *c, uint32_t b) {
  const uint64_t start = c->blocks[b].pc;
  const uint64_t page = start & ~(uint64_t)VMM_PAGE_OFFSET_MASK;
  int32_t p = -1;
  for (uint32_t i = 0; i < c->page_count; i++) {
    if (c->pages[i].base == page) p = (int32_t)i;
  }
  SWITCH_ASSERT_ALWAYS(p >= 0, "jit: region block outside the region's pages");
  const uint32_t *code = c->pages[p].code + ((start - page) / INSN_BYTES);
  const uint32_t available = (uint32_t)((page + VMM_PAGE_SIZE - start) / INSN_BYTES);
  c->known_mask = 0;
  c->predicted_mask = 0;
  fp_cache_forget_all(c); /* entered from anywhere */
  if (c->a32 && b == 0 && c->link->span_calls) a32_seed_predictions(c);
  const uint32_t count = available < c->max_block_insns ? available : c->max_block_insns;
  c->block_len = c->blocks[b].length;
  c->pc = start;
  c->flag_kind = FLAGS_LIVE; /* entering edges materialized them, or the block writes them first */
  c->flag_event = FLAG_EVENT_NONE;
  for (uint32_t i = 0; i < count; i++, c->pc += INSN_BYTES) {
    c->insn = code[i];
    c->index = i;
    c->mem_base = c->a32 ? a32_mem_base(c->insn) : a64_mem_base(c->insn);
    const uint32_t mark = c->b->length;
    const uint64_t used = c->used, written = c->written;
    const uint32_t depth = c->depth, blocks = c->block_count, calls = c->call_count;
    const Region_Block block = c->blocks[b];
    const Fp_Cache fp = c->fp;
    if (b == 0 && c->sw.entries && c->pc == c->sw.load_pc) { /* the load may overwrite its index */
      get_x(c, c->sw.index_reg);
      op(c, WASM_OP_I32_WRAP_I64);
      lset(c, L_IDX);
    }
    Outcome outcome = c->a32 ? OUTCOME_NEXT : helper_forced(c->insn);
    if (outcome == OUTCOME_NEXT) outcome = compile_instruction(c, c->insn);
    if (outcome == OUTCOME_HELPER || outcome == OUTCOME_END_HELPER) {
      /* Throw away anything a decoder emitted before giving up. */
      c->b->length = mark;
      c->used = used;
      c->written = written;
      c->depth = depth;
      c->block_count = blocks;
      c->call_count = calls;
      c->blocks[b] = block;
      c->fp = fp;
    }
    switch (outcome) {
    case OUTCOME_NEXT: size_note(c, mark, outcome); break;
    case OUTCOME_HELPER: helper_and_continue(c); size_note(c, mark, outcome); return i + 1u;
    case OUTCOME_END: size_note(c, mark, outcome); return i + 1u;
    case OUTCOME_END_HELPER: leave_via_interpreter(c); size_note(c, mark, outcome); return i + 1u;
    }
  }
  /* Ran off the end (block limit or page end): on to the next pc. */
  branch_to(c, c->pc);
  return count;
}

/* The locals a region-cache probe uses: the PC, the set's address,
 * cycles_consumed and the found function's table index. */
typedef struct Probe_Locals {
  uint32_t npc, host, cycles, addr;
} Probe_Locals;
#define PROBE_TAIL_CALL UINT32_MAX

/* Diagnostics (count_entries): Jit_Entry.entries of `way` of the set at
 * l->host, += 1. */
static void emit_count_entry(Ctx *c, const Probe_Locals *l, uint32_t way) {
  const uint64_t offset = offsetof(Jit_Cache, entries) + way * sizeof(Jit_Entry) + offsetof(Jit_Entry, entries);
  for (uint32_t i = 0; i < 2u; i++) { /* the address, for the store and the load */
    lget(c, l->host);
    state_load64(c, OFF_THREAD_CACHE);
    op(c, WASM_OP_I64_SUB);
    i64c(c, sizeof(Jit_Slot));
    op(c, WASM_OP_I64_DIV_U);
    i64c(c, sizeof(Jit_Entry));
    op(c, WASM_OP_I64_MUL);
    state_load64(c, OFF_THREAD_CACHE);
    op(c, WASM_OP_I64_ADD);
  }
  mem(c, WASM_OP_I64_LOAD, ALIGN_8, offset);
  i64c(c, 1);
  op(c, WASM_OP_I64_ADD);
  mem(c, WASM_OP_I64_STORE, ALIGN_8, offset);
  state_count(c, OFF_REGION_ENTRIES);
}

/* Looks l->npc up in this host thread's region cache: if it is compiled,
 * validated in the current code generation and fits the remaining budget
 * (the dispatcher in jit.c makes the same checks), tail-calls it - or,
 * with `found` (a label level), leaves its table index in l->addr and
 * branches there. Falls through on a miss. */
static void emit_cache_probe(Ctx *c, const Probe_Locals *l, uint32_t found) {
  lget(c, l->npc);
  i64c(c, JIT_INSN_SHIFT);
  op(c, WASM_OP_I64_SHR_U);
  i64c(c, JIT_HASH_MULTIPLIER);
  op(c, WASM_OP_I64_MUL);
  i64c(c, JIT_HASH_BITS - JIT_CACHE_SET_BITS);
  op(c, WASM_OP_I64_SHR_U);
  i64c(c, sizeof(Jit_Slot) * JIT_CACHE_WAYS);
  op(c, WASM_OP_I64_MUL);
  state_load64(c, OFF_THREAD_CACHE); /* this host thread's cache */
  op(c, WASM_OP_I64_ADD);
  lset(c, l->host); /* the set */
  open_block(c);   /* $miss: no way holds an enterable region */
  const uint32_t miss = c->depth;
  for (uint32_t way = 0; way < JIT_CACHE_WAYS; way++) {
    const uint64_t at = (uint64_t)way * sizeof(Jit_Slot);
    open_block(c); /* $other: not this way */
    lget(c, l->host);
    mem(c, WASM_OP_I64_LOAD, ALIGN_8, at + SLOT_OFFSET(pc));
    lget(c, l->npc);
    op(c, WASM_OP_I64_NE);
    br_if(c, c->depth);
    /* The pc is in this way (it is in at most one): enter it or give up. */
    lget(c, l->host);
    mem(c, WASM_OP_I64_LOAD32_U, ALIGN_4, at + SLOT_OFFSET(generation));
    i64c(c, c->link->generation_address);
    mem(c, WASM_OP_I64_LOAD32_U, ALIGN_4, 0);
    op(c, WASM_OP_I64_NE);
    hint(c, false);
    br_if(c, miss);
    lget(c, l->host);
    mem(c, WASM_OP_I64_LOAD32_U, ALIGN_4, at + SLOT_OFFSET(target));
    ltee(c, l->addr);
    i64c(c, JIT_SLOT_LENGTH_MASK);
    op(c, WASM_OP_I64_AND);
    lget(c, l->cycles);
    op(c, WASM_OP_I64_ADD);
    state_load64(c, OFF_BUDGET);
    op(c, WASM_OP_I64_GT_U);
    hint(c, false);
    br_if(c, miss);
    /* Second chance: entered. Written only when it was not marked, so that
     * the common entry stores nothing; an empty slot is never marked. */
    lget(c, l->addr);
    i64c(c, JIT_SLOT_REFERENCED);
    op(c, WASM_OP_I64_AND);
    op(c, WASM_OP_I64_EQZ);
    hint(c, false);
    open_if(c, WASM_BLOCK_VOID);
    lget(c, l->addr);
    op(c, WASM_OP_I64_EQZ);
    br_if(c, miss);
    lget(c, l->host);
    lget(c, l->addr);
    i64c(c, JIT_SLOT_REFERENCED);
    op(c, WASM_OP_I64_OR);
    mem(c, WASM_OP_I64_STORE32, ALIGN_4, at + SLOT_OFFSET(target));
    end_(c);
    if (c->link->count_entries) emit_count_entry(c, l, way);
    lget(c, l->addr);
    i64c(c, JIT_SLOT_FUNCTION_SHIFT);
    op(c, WASM_OP_I64_SHR_U);
    lset(c, l->addr);
    if (found == PROBE_TAIL_CALL) {
      lget(c, L_STATE);
      lget(c, l->addr);
      op(c, WASM_OP_RETURN_CALL_INDIRECT);
      wasm_uleb(c->b, TYPE_BLOCK);
      wasm_uleb(c->b, TABLE_INDEX);
    } else {
      br(c, found);
    }
    end_(c); /* $other */
  }
  end_(c); /* $miss */
}

/* JIT_SHARED_PROBE=1 in the environment: the probe is a module function
 * (FUNC_PROBE) each region's exit calls, instead of four unrolled ways
 * in every region (A/B runs: smaller regions, one more call). */
static bool shared_probe(void) {
  static int on = -1;
  if (on < 0) on = getenv("JIT_SHARED_PROBE") != NULL;
  return on != 0;
}

/* ...and the exit chains there if it hits. L_T0 holds cycles_consumed. */
static void emit_chain(Ctx *c) {
  static const Probe_Locals region = {L_NPC, L_HOST, L_T0, L_ADDR};
  if (!shared_probe()) {
    emit_cache_probe(c, &region, PROBE_TAIL_CALL);
    return;
  }
  lget(c, L_STATE);
  lget(c, L_NPC);
  lget(c, L_T0);
  op(c, WASM_OP_CALL);
  wasm_uleb(c->b, FUNC_PROBE);
  ltee(c, L_ADDR);
  op(c, WASM_OP_I64_EQZ);
  op(c, WASM_OP_I32_EQZ);
  hint(c, true);
  open_if(c, WASM_BLOCK_VOID);
  lget(c, L_STATE);
  lget(c, L_ADDR);
  op(c, WASM_OP_RETURN_CALL_INDIRECT);
  wasm_uleb(c->b, TYPE_BLOCK);
  wasm_uleb(c->b, TABLE_INDEX);
  end_(c);
}

/* The module's own functions: the block, the walk, and the probe. */
static uint32_t module_functions(void) { return shared_probe() ? 3u : 2u; }

/* FUNC_PROBE: (state, pc, cycles_consumed) -> the table index of the
 * region to enter, or 0. Locals: the set's address, the index. */
#define PROBE_PARAMS 3u
static void emit_probe_function(Wasm_Buf *b, const Jit_Link *link) {
  static Ctx p;
  memset(&p, 0, sizeof(p));
  p.b = b;
  p.link = link;
  p.discover = true; /* no branch hints (they are the block function's) */
  const Probe_Locals locals = {1u, PROBE_PARAMS, 2u, PROBE_PARAMS + 1u};
  const uint32_t body = wasm_reserve_size(b);
  wasm_uleb(b, 1);
  wasm_uleb(b, 2);
  wasm_u8(b, WASM_TYPE_I64);
  open_block(&p); /* $found */
  emit_cache_probe(&p, &locals, p.depth);
  i64c(&p, 0);
  op(&p, WASM_OP_RETURN);
  end_(&p);
  lget(&p, locals.addr);
  op(&p, WASM_OP_END);
  wasm_patch_size(b, body);
}

/* The stack's translation from the state when its generation is current;
 * else empty, and the state takes the current generation (what this
 * region finds is valid in it). Regions without SP-based accesses (known
 * from the analysis pass) skip both ends. */
static void emit_tlb_load(Ctx *c) {
  if (c->discover || !c->uses_tlb) {
    i64c(c, TLB_EMPTY);
    lset(c, L_TLB_BASE);
    return;
  }
  i64c(c, c->link->map_generation_address);
  if (cpu_multicore()) {
    /* Acquire: the walks a refill makes below must not see page-table
     * entries older than the generation (vmm_unmap bumps it after it
     * clears them). */
    op(c, WASM_ATOMIC_PREFIX);
    wasm_uleb(c->b, WASM_ATOMIC_I64_LOAD);
    wasm_uleb(c->b, ALIGN_8);
    wasm_uleb(c->b, 0);
  } else {
    mem(c, WASM_OP_I64_LOAD, ALIGN_8, 0);
  }
  lset(c, L_T0); /* the current translation generation */
  state_load64(c, OFF_TLB_GENERATION);
  lget(c, L_T0);
  op(c, WASM_OP_I64_EQ);
  hint(c, true);
  open_if(c, WASM_BLOCK_VOID);
  state_load64(c, OFF_TLB_BASE);
  lset(c, L_TLB_BASE);
  state_load64(c, OFF_TLB_DELTA);
  lset(c, L_TLB_DELTA);
  else_(c);
  /* Stale in the new generation: emptied in the state too, which claims
   * that generation from here on - a region that refills nothing must
   * not leave an older page behind it
   * (jit_diff_test: a zeroed base then matched guest page 0, and a store
   * to it reached host address 0 instead of faulting). */
  state_store64_local(c, OFF_TLB_GENERATION, L_T0);
  i64c(c, TLB_EMPTY);
  lset(c, L_TLB_BASE);
  state_store64_local(c, OFF_TLB_BASE, L_TLB_BASE);
  end_(c);
}

/* Register residency (docs/JIT.md "Guest registers"): only a region's
 * busiest registers (at least LOCAL_REG_MIN_USES uses, at most
 * LOCAL_REGS_DEFAULT of them) live in locals; the others are read and
 * written in the state where the code uses them. Keeping all of them in
 * locals - live across the region's dispatch loop - asked V8 for far more
 * registers than it has, and every region entry and exit moved them all.
 * jit_set_local_regs changes the count (the browser sets it per title);
 * JIT_LOCAL_REGS=N in the environment overrides both (A/B runs; 32 is
 * every register, the behaviour before 0.5.6). */
#define LOCAL_REG_MIN_USES 2u
#define LOCAL_REGS_DEFAULT 8u
static uint32_t g_local_regs; /* jit_set_local_regs; 0 = LOCAL_REGS_DEFAULT */
void jit_set_local_regs(uint32_t count) { __atomic_store_n(&g_local_regs, count, __ATOMIC_RELAXED); }
static uint32_t local_regs_max(void) {
  static int env = -2; /* -2: not read yet, -1: unset */
  if (env == -2) env = getenv("JIT_LOCAL_REGS") ? atoi(getenv("JIT_LOCAL_REGS")) : -1;
  if (env >= 0) return (uint32_t)env;
  const uint32_t set = __atomic_load_n(&g_local_regs, __ATOMIC_RELAXED);
  return set ? set : LOCAL_REGS_DEFAULT;
}
static void choose_local_registers(Ctx *c, const Ctx *analysis) {
  const uint32_t max = local_regs_max();
  uint32_t taken[32] = {0};
  c->in_local = 0;
  for (uint32_t n = 0; n < max && n < 32u; n++) {
    uint32_t best = 32u;
    for (uint32_t r = 0; r < 32u; r++) {
      if (taken[r] || analysis->reg_uses[r] < (max >= 32u ? 1u : LOCAL_REG_MIN_USES)) continue;
      if (best == 32u || analysis->reg_uses[r] > analysis->reg_uses[best]) best = r;
    }
    if (best == 32u) break;
    taken[best] = 1;
    c->in_local |= best == REG_ZR ? MASK_SP : (uint64_t)1 << best;
  }
}

/* Every entry starts at block 0, which a test reaches without the
 * table's indirect jump (hard to predict in a region seldom entered) -
 * only in regions that never come back to $dispatch for another block
 * (a loop, $helper): there the test ran on every round and lost
 * Breath of the Wild 2-4% (2026-12-17/18) - and in a region that owns a
 * switch, whose loop comes back to block 0 nearly every time.
 * JIT_ENTRY_TABLE=1 in the environment: through the table, as before. */
static bool entry_tested(void) {
  static int tested = -1;
  if (tested < 0) tested = getenv("JIT_ENTRY_TABLE") == NULL;
  return tested != 0;
}

/* Analysis pass: what the block's code uses, kept per block. */
static void start_block_use(Ctx *c) {
  c->used = c->written = 0;
  memset(c->reg_uses, 0, sizeof(c->reg_uses));
  c->uses_tlb = c->uses_fp_env = false;
}
static void end_block_use(Ctx *c, uint32_t b) {
  Block_Use *use = &c->block_use[b];
  use->used = c->used;
  use->written = c->written;
  memcpy(use->reg_uses, c->reg_uses, sizeof(use->reg_uses));
  use->uses_tlb = c->uses_tlb;
  use->uses_fp_env = c->uses_fp_env;
}

/* JIT_REGION_ORDER=0 in the environment (A/B runs): blocks in the order
 * the analysis pass found them, every RET compared with every return site
 * of the region (before 0.6.15). */
static bool region_ordered(void) {
  static int ordered = -1;
  if (ordered < 0) {
    const char *v = getenv("JIT_REGION_ORDER");
    ordered = !v || strcmp(v, "0") != 0;
  }
  return ordered != 0;
}

/* Which call each RET can belong to: the callee's blocks are the ones it
 * reaches going on, its own calls stepped over. The region's own RET
 * belongs to none, so it leaves without a comparison. */
static void find_returns(Ctx *c) {
  for (uint32_t k = 0; k < c->call_count; k++) {
    if (c->calls[k].back == NO_BLOCK) continue;
    Block_Set seen = {{0}};
    uint8_t work[JIT_MAX_REGION_BLOCKS];
    uint32_t count = 0;
    work[count++] = c->calls[k].callee;
    set_add(&seen, c->calls[k].callee);
    while (count) {
      const uint32_t b = work[--count];
      if (c->blocks[b].returns) set_add(&c->blocks[b].returns_to, c->calls[k].back);
      Block_Set next = c->blocks[b].next;
      for (uint32_t i = 0; i < c->call_count; i++)
        if (c->calls[i].from == b && c->calls[i].back != NO_BLOCK) set_add(&next, c->calls[i].back);
      for (uint32_t m = 0; m < c->block_count; m++) {
        if (!set_has(&next, m) || set_has(&seen, m)) continue;
        set_add(&seen, m);
        work[count++] = (uint8_t)m;
      }
    }
  }
}

/* Every block `b` can go to inside the region. */
static Block_Set block_successors(const Ctx *c, uint32_t b) {
  Block_Set set = c->blocks[b].next;
  for (uint32_t i = 0; i < c->call_count; i++)
    if (c->calls[i].from == b) set_add(&set, c->calls[i].callee);
  if (!c->blocks[b].returns) return set; /* unordered, every block has the return sites (an A32 BLX compares too) */
  for (uint32_t w = 0; w < sizeof(set.word) / sizeof(set.word[0]); w++) set.word[w] |= c->blocks[b].returns_to.word[w];
  return set;
}

/* The blocks control can reach from block 0, each before the ones it goes
 * on to except round a loop (a depth-first walk's finishing order,
 * reversed), a branch's lower target first. Returns how many. */
static uint32_t order_blocks(const Ctx *c, const Block_Set *successors, uint8_t *order) {
  Block_Set seen = {{0}};
  uint8_t stack[JIT_MAX_REGION_BLOCKS], finished[JIT_MAX_REGION_BLOCKS];
  uint32_t depth = 0, count = 0;
  stack[depth++] = 0;
  set_add(&seen, 0);
  while (depth) {
    const uint32_t b = stack[depth - 1u];
    uint32_t next = c->block_count;
    for (uint32_t m = 0; m < c->block_count; m++) {
      if (!set_has(&successors[b], m) || set_has(&seen, m)) continue;
      if (next == c->block_count || c->blocks[m].pc > c->blocks[next].pc) next = m;
    }
    if (next == c->block_count) {
      finished[count++] = (uint8_t)b;
      depth--;
      continue;
    }
    set_add(&seen, next);
    stack[depth++] = (uint8_t)next;
  }
  for (uint32_t i = 0; i < count; i++) order[i] = finished[count - 1u - i];
  return count;
}

/* After the analysis pass: the final pass's blocks. A branch to a block
 * laid out later is a plain br; one to an earlier block goes round the
 * dispatch loop and its br_table, rereads the room and rechecks the
 * translation, and a region with one loses its direct entry. Found order
 * made many forward branches such "loops" - a shared epilogue is found at
 * the first branch to it - and so did comparing the region's own RET with
 * its return sites. Blocks nothing reaches (after a call that does not
 * come back into the region) are dropped. Blocks are found by address, so
 * none of this decides where the guest goes. */
static void arrange_region(Ctx *c) {
  static Region_Block blocks[JIT_MAX_REGION_BLOCKS]; /* compiles are serialized */
  static Block_Set successors[JIT_MAX_REGION_BLOCKS];
  uint8_t order[JIT_MAX_REGION_BLOCKS], position[JIT_MAX_REGION_BLOCKS];
  const uint32_t found = c->block_count;
  const bool ordered = region_ordered() && !c->calls_lost;
  if (ordered) find_returns(c);
  else
    for (uint32_t b = 0; b < found; b++)
      for (uint32_t m = 0; m < found; m++)
        if (c->blocks[m].return_site) set_add(&c->blocks[b].returns_to, m);
  for (uint32_t b = 0; b < found; b++) {
    successors[b] = block_successors(c, b);
    order[b] = (uint8_t)b;
    position[b] = NO_BLOCK;
  }
  if (ordered) c->block_count = order_blocks(c, successors, order);
  for (uint32_t i = 0; i < c->block_count; i++) position[order[i]] = (uint8_t)i;

  memcpy(blocks, c->blocks, sizeof(blocks));
  c->used = c->written = 0;
  memset(c->reg_uses, 0, sizeof(c->reg_uses));
  c->uses_tlb = c->uses_fp_env = c->uses_helper = c->loops_back = false;
  for (uint32_t i = 0; i < c->block_count; i++) {
    const uint32_t b = order[i];
    const Block_Use *use = &c->block_use[b];
    c->blocks[i] = blocks[b];
    memset(&c->blocks[i].returns_to, 0, sizeof(c->blocks[i].returns_to));
    for (uint32_t m = 0; m < found; m++) {
      if (position[m] == NO_BLOCK) continue;
      if (set_has(&blocks[b].returns_to, m)) set_add(&c->blocks[i].returns_to, position[m]);
      if (set_has(&successors[b], m) && position[m] > 0 && position[m] <= i) c->loops_back = true;
    }
    c->uses_helper |= blocks[b].helper;
    c->used |= use->used;
    c->written |= use->written;
    c->uses_tlb |= use->uses_tlb;
    c->uses_fp_env |= use->uses_fp_env;
    for (uint32_t r = 0; r < sizeof(use->reg_uses) / sizeof(use->reg_uses[0]); r++) c->reg_uses[r] += use->reg_uses[r];
  }
}

static void emit_function(Ctx *c) {
  /* Locals: runs of i64, i32, f32, f64, v128 - only as far as the
   * analysis pass saw locals used (engines zero every declared local on
   * each call, and tiny regions are called millions of times). */
  static const uint32_t group_last[5] = {L_LAST_I64, L_LAST_I32, L_LAST_F32, L_LAST_F64, L_LAST_V128};
  static const uint8_t group_type[5] = {WASM_TYPE_I64, WASM_TYPE_I32, WASM_TYPE_F32, WASM_TYPE_F64, WASM_TYPE_V128};
  const uint32_t limit = c->discover ? L_LAST_V128 : c->declared_local;
  uint32_t groups = 0, first = L_STATE + 1u;
  for (uint32_t g = 0; g < 5u; g++) {
    if (first <= limit) groups++;
    first = group_last[g] + 1u;
  }
  wasm_uleb(c->b, groups);
  first = L_STATE + 1u;
  for (uint32_t g = 0; g < 5u; g++) {
    if (first <= limit) {
      const uint32_t last = group_last[g] < limit ? group_last[g] : limit;
      wasm_uleb(c->b, last - first + 1u);
      wasm_u8(c->b, group_type[g]);
    }
    first = group_last[g] + 1u;
  }

  /* Prologue. The caller checked that block 0 fits the budget. */
  refresh_fp_env(c);
  emit_tlb_load(c);
  reload(c);
  i64c(c, c->blocks[0].length);
  lset(c, L_CYC);
  compute_room(c);

  c->depth = 0;
  open_block(c); /* $leave */
  open_block(c); /* $exit */
  op(c, WASM_OP_LOOP);
  op(c, WASM_BLOCK_VOID);
  c->depth++; /* $dispatch */
  /* Dispatch targets: the region blocks, then $helper. Discovery appends
   * blocks while compiling; the final pass has them all. */
  const bool helper = !c->discover && c->uses_helper;
  const uint32_t targets = c->discover ? 1u : c->block_count + (helper ? 1u : 0u);
  if (targets > 1u) {
    for (uint32_t i = 0; i < targets; i++) open_block(c);
    if (entry_tested() && ((!helper && !c->loops_back) || c->sw.entries)) { /* label 0: block 0 */
      lget(c, L_IDX);
      op(c, WASM_OP_I32_EQZ);
      hint(c, true);
      br_if(c, c->depth);
    }
    lget(c, L_IDX);
    op(c, WASM_OP_BR_TABLE);
    wasm_uleb(c->b, targets);
    for (uint32_t i = 0; i < targets; i++) wasm_uleb(c->b, i);
    wasm_uleb(c->b, 0);
  }
  c->dispatch_targets = targets;
  for (uint32_t b = 0; b < c->block_count; b++) {
    if (targets > 1u) end_(c);
    c->current_block = b;
    if (c->discover) start_block_use(c);
    const uint32_t length = compile_block_code(c, b);
    if (c->discover) {
      end_block_use(c, b);
      c->blocks[b].length = length;
      c->blocks[b].needs_flags = c->flag_event != FLAG_EVENT_WRITE;
      c->found_insns += length;
    }
  }
  if (helper) {
    /* $helper: the instruction in L_HPC/L_HINSN (its block's last,
     * pre-counted) through the interpreter, then on to L_RESUME. Every
     * call site materialized the flags, and the reload brings them back. */
    end_(c);
    c->flag_kind = FLAGS_LIVE;
    spill(c);
    i64c(c, 1);
    flush_cycles(c);
    call_interpreter(c);
    ltee(c, L_STATUS);
    hint(c, false);
    open_if(c, WASM_BLOCK_VOID);
    lget(c, L_STATUS);
    op(c, WASM_OP_RETURN);
    end_(c);
    reload(c);
    /* The interpreter fenced if that was an acquire or barrier (the A32
     * backend's exclusives and DMB all come here in multicore mode). */
    if (cpu_multicore()) emit_tlb_recheck(c);
    compute_room(c);
    lget(c, L_HNEXTLEN);
    lget(c, L_ROOM);
    op(c, WASM_OP_I64_GT_U);
    hint(c, false);
    open_if(c, WASM_BLOCK_VOID);
    i64c(c, 0);
    lset(c, L_CYC);
    lget(c, L_HNEXT);
    exit_to_stack(c, JIT_EXIT_BUDGET);
    end_(c);
    lget(c, L_HNEXTLEN);
    lset(c, L_CYC);
    lget(c, L_RESUME);
    lset(c, L_IDX);
    br(c, LEVEL_DISPATCH);
  }
  op(c, WASM_OP_UNREACHABLE); /* every block ends in a branch */
  end_(c); /* $dispatch */
  end_(c); /* $exit */

  /* Epilogue: the state is complete... */
  spill(c);
  state_store64_local(c, OFF_PC, L_NPC); /* a chained region has no use for it; hang reports on another core do */
  lget(c, L_STATE);
  lget(c, L_STATE);
  mem(c, WASM_OP_I64_LOAD, ALIGN_8, OFF_CYCLES);
  lget(c, L_CYC);
  op(c, WASM_OP_I64_ADD);
  ltee(c, L_T0); /* cycles_consumed */
  mem(c, WASM_OP_I64_STORE, ALIGN_8, OFF_CYCLES);
  emit_chain(c);
  i32c(c, JIT_BLOCK_CONTINUE);
  op(c, WASM_OP_RETURN);
  end_(c); /* $leave: the interpreter takes the instruction, and its status is ours */
  spill(c);
  lget(c, L_HREST);
  flush_cycles(c);
  call_interpreter(c);
  op(c, WASM_OP_END);
}

static void name(Wasm_Buf *b, const char *text) {
  const uint32_t length = (uint32_t)strlen(text);
  wasm_uleb(b, length);
  wasm_bytes(b, text, length);
}

static void emit_module_header(Wasm_Buf *b, uint64_t memory_pages) {
  wasm_bytes(b, WASM_MAGIC, WASM_MAGIC_BYTES);
  const uint8_t version[WASM_VERSION_BYTES] = {WASM_VERSION, 0, 0, 0};
  wasm_bytes(b, version, WASM_VERSION_BYTES);

  wasm_u8(b, WASM_SECTION_TYPE);
  uint32_t size = wasm_reserve_size(b);
  wasm_uleb(b, TYPE_COUNT);
  wasm_u8(b, WASM_TYPE_FUNC); /* TYPE_BLOCK: (i64) -> i32 */
  wasm_uleb(b, 1);
  wasm_u8(b, WASM_TYPE_I64);
  wasm_uleb(b, 1);
  wasm_u8(b, WASM_TYPE_I32);
  wasm_u8(b, WASM_TYPE_FUNC); /* TYPE_INTERPRET: (i64, i32) -> i32 */
  wasm_uleb(b, 2);
  wasm_u8(b, WASM_TYPE_I64);
  wasm_u8(b, WASM_TYPE_I32);
  wasm_uleb(b, 1);
  wasm_u8(b, WASM_TYPE_I32);
  wasm_u8(b, WASM_TYPE_FUNC); /* TYPE_READ: (i64, i64, i32) -> i32 */
  wasm_uleb(b, 3);
  wasm_u8(b, WASM_TYPE_I64);
  wasm_u8(b, WASM_TYPE_I64);
  wasm_u8(b, WASM_TYPE_I32);
  wasm_uleb(b, 1);
  wasm_u8(b, WASM_TYPE_I32);
  wasm_u8(b, WASM_TYPE_FUNC); /* TYPE_STORE: (i64, i64, i32, i64, i64) -> i32 */
  wasm_uleb(b, 5);
  wasm_u8(b, WASM_TYPE_I64);
  wasm_u8(b, WASM_TYPE_I64);
  wasm_u8(b, WASM_TYPE_I32);
  wasm_u8(b, WASM_TYPE_I64);
  wasm_u8(b, WASM_TYPE_I64);
  wasm_uleb(b, 1);
  wasm_u8(b, WASM_TYPE_I32);
  wasm_u8(b, WASM_TYPE_FUNC); /* TYPE_WALK: (i64, i64, i64, i64) -> i64 */
  wasm_uleb(b, 4);
  for (uint32_t i = 0; i < 4u; i++) wasm_u8(b, WASM_TYPE_I64);
  wasm_uleb(b, 1);
  wasm_u8(b, WASM_TYPE_I64);
  wasm_u8(b, WASM_TYPE_FUNC); /* TYPE_PROBE: (i64, i64, i64) -> i64 */
  wasm_uleb(b, PROBE_PARAMS);
  for (uint32_t i = 0; i < PROBE_PARAMS; i++) wasm_u8(b, WASM_TYPE_I64);
  wasm_uleb(b, 1);
  wasm_u8(b, WASM_TYPE_I64);
  wasm_patch_size(b, size);

  wasm_u8(b, WASM_SECTION_IMPORT);
  size = wasm_reserve_size(b);
  wasm_uleb(b, IMPORT_COUNT);
  name(b, "env");
  name(b, "table");
  wasm_u8(b, WASM_EXTERNAL_TABLE);
  wasm_u8(b, WASM_REFTYPE_FUNCREF);
  wasm_u8(b, WASM_LIMITS_MEMORY64); /* 64-bit indices, no maximum */
  wasm_uleb(b, 0);
  name(b, "env");
  name(b, "interpret");
  wasm_u8(b, WASM_EXTERNAL_FUNCTION);
  wasm_uleb(b, TYPE_INTERPRET);
  name(b, "env");
  name(b, "read");
  wasm_u8(b, WASM_EXTERNAL_FUNCTION);
  wasm_uleb(b, TYPE_READ);
  name(b, "env");
  name(b, "store");
  wasm_u8(b, WASM_EXTERNAL_FUNCTION);
  wasm_uleb(b, TYPE_STORE);
  name(b, "env");
  name(b, "write");
  wasm_u8(b, WASM_EXTERNAL_FUNCTION);
  wasm_uleb(b, TYPE_READ);
  name(b, "env");
  name(b, "simd");
  wasm_u8(b, WASM_EXTERNAL_FUNCTION);
  wasm_uleb(b, TYPE_INTERPRET);
  name(b, "env");
  name(b, "memory");
  wasm_u8(b, WASM_EXTERNAL_MEMORY);
  wasm_u8(b, WASM_LIMITS_HAS_MAX | WASM_LIMITS_SHARED | WASM_LIMITS_MEMORY64);
  wasm_uleb(b, memory_pages);
  wasm_uleb(b, memory_pages);
  wasm_patch_size(b, size);

  wasm_u8(b, WASM_SECTION_FUNCTION);
  size = wasm_reserve_size(b);
  wasm_uleb(b, module_functions());
  wasm_uleb(b, TYPE_BLOCK);
  wasm_uleb(b, TYPE_WALK);
  if (shared_probe()) wasm_uleb(b, TYPE_PROBE);
  wasm_patch_size(b, size);

  wasm_u8(b, WASM_SECTION_EXPORT);
  size = wasm_reserve_size(b);
  wasm_uleb(b, 1);
  name(b, "b");
  wasm_u8(b, WASM_EXTERNAL_FUNCTION);
  wasm_uleb(b, FUNC_BLOCK);
  wasm_patch_size(b, size);
}

/* A "name" section calls the region function j<pc>, so engine profiles
 * (DevTools, --perf-basic-prof) tell regions apart; a dozen bytes a
 * module. JIT_NO_NAMES set in the environment leaves it out. */
#define NAME_SUBSECTION_FUNCTIONS 1u
static void emit_name_section(Wasm_Buf *b, uint64_t pc) {
  static int enabled = -1;
  if (enabled < 0) enabled = getenv("JIT_NO_NAMES") == NULL;
  if (!enabled) return;
  char text[24];
  snprintf(text, sizeof(text), "j%llx", (unsigned long long)pc);
  wasm_u8(b, WASM_SECTION_CUSTOM);
  const uint32_t size = wasm_reserve_size(b);
  name(b, "name");
  wasm_u8(b, NAME_SUBSECTION_FUNCTIONS);
  const uint32_t sub = wasm_reserve_size(b);
  wasm_uleb(b, 1);
  wasm_uleb(b, FUNC_BLOCK);
  name(b, text);
  wasm_patch_size(b, sub);
  wasm_patch_size(b, size);
}

/* The branch-hint custom section for the region function, moved in
 * before the code section at `code_section` (the proposal requires that
 * order). Returns false if the buffer has no room. */
#define BRANCH_HINT_BYTES 1u
static bool emit_branch_hints(Wasm_Buf *b, const Ctx *c, uint32_t code_section) {
  if (!c->hint_count) return true;
  static uint8_t section[JIT_MAX_HINTS * 12u + 64u];
  Wasm_Buf h = wasm_buf(section, sizeof(section));
  wasm_u8(&h, WASM_SECTION_CUSTOM);
  const uint32_t size = wasm_reserve_size(&h);
  name(&h, "metadata.code.branch_hint");
  wasm_uleb(&h, 1); /* functions */
  wasm_uleb(&h, FUNC_BLOCK);
  wasm_uleb(&h, c->hint_count);
  for (uint32_t i = 0; i < c->hint_count; i++) {
    wasm_uleb(&h, c->hint_offset[i]);
    wasm_uleb(&h, BRANCH_HINT_BYTES);
    wasm_u8(&h, c->hint_likely[i]);
  }
  wasm_patch_size(&h, size);
  if (h.overflow || b->overflow || b->length + h.length > b->capacity) return false;
  memmove(b->data + code_section + h.length, b->data + code_section, b->length - code_section);
  memcpy(b->data + code_section, section, h.length);
  b->length += h.length;
  return true;
}

/* Regions of at most REGION_BLOCKS_DEFAULT blocks, one that owns a switch
 * of JIT_MAX_REGION_BLOCKS; JIT_MAX_REGION_BLOCKS=N in the environment sets
 * another limit up to that for both (A/B runs, bisecting). */
static uint32_t region_blocks_max(bool owner) {
  static int max = -1; /* 0: not set */
  if (max < 0) {
    const char *v = getenv("JIT_MAX_REGION_BLOCKS");
    max = v && atoi(v) > 0 && (uint32_t)atoi(v) <= JIT_MAX_REGION_BLOCKS ? atoi(v) : 0;
  }
  if (max) return (uint32_t)max;
  return owner ? JIT_MAX_REGION_BLOCKS : REGION_BLOCKS_DEFAULT;
}

/* Analysis output is discarded; it only needs room. */
#define JIT_ANALYSIS_BYTES JIT_MODULE_BYTES
static uint8_t g_analysis[JIT_ANALYSIS_BYTES];

bool jit_compile_block(uint64_t pc, const Jit_Code_Source *source, uint64_t memory_pages, const Jit_Link *link,
                       uint8_t *out, uint32_t capacity, Jit_Compiled *result) {
  static Ctx analysis, c;
  static bool size_env_read;
  if (!size_env_read) {
    const char *every = getenv("VOLAND_JIT_SIZES");
    g_size_every = every ? strtoull(every, NULL, 0) : 0;
    size_env_read = true;
  }
  uint32_t max_blocks = 0, max_block_insns = JIT_MAX_BLOCK_INSNS; /* 0: not chosen yet */
  for (;;) {
    /* Pass 1: the region's blocks and pages, and which registers they touch. */
    Wasm_Buf scratch = wasm_buf(g_analysis, JIT_ANALYSIS_BYTES);
    memset(&analysis, 0, sizeof(analysis));
    analysis.b = &scratch;
    analysis.link = link;
    analysis.discover = true;
    analysis.a32 = link->aarch32;
    const bool fz_mode = (source->fpcr & ~FPCR_DN) == FPCR_FZ_ONLY;
    if (fz_mode && !__atomic_load_n(&g_fz_seen, __ATOMIC_RELAXED))
      __atomic_store_n(&g_fz_seen, true, __ATOMIC_RELAXED);
    analysis.fz = fz_mode || __atomic_load_n(&g_fz_seen, __ATOMIC_RELAXED);
    analysis.source = source;
    analysis.switches = !link->aarch32 && __atomic_load_n(&g_switch_regions, __ATOMIC_RELAXED);
    const bool owner = switch_at(&analysis, pc, &analysis.sw);
    if (max_blocks == 0) max_blocks = region_blocks_max(owner);
    analysis.max_blocks = max_blocks;
    analysis.max_block_insns = max_block_insns;
    if (region_page(&analysis, pc & ~(uint64_t)VMM_PAGE_OFFSET_MASK) < 0) return false;
    analysis.blocks[0].pc = pc;
    analysis.block_count = 1;
    emit_function(&analysis);
    arrange_region(&analysis);

    /* Pass 2: the module. */
    Wasm_Buf b = wasm_buf(out, capacity);
    emit_module_header(&b, memory_pages);
    const uint32_t code_section = b.length;
    wasm_u8(&b, WASM_SECTION_CODE);
    const uint32_t section = wasm_reserve_size(&b);
    wasm_uleb(&b, module_functions());
    const uint32_t body = wasm_reserve_size(&b);
    memset(&c, 0, sizeof(c));
    c.body_start = body + WASM_PATCHABLE_LEB_BYTES;
    c.b = &b;
    c.link = link;
    c.a32 = link->aarch32;
    c.fz = analysis.fz;
    c.source = source;
    memcpy(c.pages, analysis.pages, sizeof(c.pages));
    c.page_count = analysis.page_count;
    c.max_blocks = max_blocks;
    c.max_block_insns = max_block_insns;
    memcpy(c.blocks, analysis.blocks, sizeof(c.blocks));
    c.block_count = analysis.block_count;
    c.sw = analysis.sw;
    c.uses_helper = analysis.uses_helper;
    c.loops_back = analysis.loops_back;
    c.uses_fp_env = analysis.uses_fp_env;
    c.declared_local = analysis.max_local;
    c.uses_tlb = analysis.uses_tlb;
    choose_local_registers(&c, &analysis);
    if (c.declared_local < L_REGVAL) c.declared_local = L_REGVAL; /* reg_set's, final pass only */
    c.all_used = analysis.used | analysis.written;
    c.all_written = analysis.written;
    /* reload's paired loads go through L_VA, which the analysis pass (it
     * spills and reloads nothing yet) never saw. */
    for (uint32_t k = 0; k < REG_PAIRS; k++)
      if (reg_in(c.all_used, 2u * k) && reg_in(c.all_used, 2u * k + 1u) && c.declared_local < L_VA) c.declared_local = L_VA;
    emit_function(&c);
    wasm_patch_size(&b, body);
    emit_walk_function(&b);
    if (shared_probe()) emit_probe_function(&b, link);
    wasm_patch_size(&b, section);
    if (!emit_branch_hints(&b, &c, code_section)) b.overflow = true;
    emit_name_section(&b, pc);
    if (!b.overflow && !scratch.overflow) {
      /* One code range per page: the span of the blocks in it. */
      result->range_count = c.page_count;
      for (uint32_t p = 0; p < c.page_count; p++) {
        uint64_t low = UINT64_MAX, high = 0;
        for (uint32_t i = 0; i < c.block_count; i++) {
          const uint64_t start = c.blocks[i].pc, end = start + (uint64_t)c.blocks[i].length * INSN_BYTES;
          if ((start & ~(uint64_t)VMM_PAGE_OFFSET_MASK) != c.pages[p].base) continue;
          if (start < low) low = start;
          if (end > high) high = end;
        }
        if (low == UINT64_MAX) low = high = c.pages[p].base; /* a page with no surviving block */
        result->ranges[p].start = low;
        result->ranges[p].words = (uint32_t)((high - low) / INSN_BYTES);
      }
      result->instructions = c.blocks[0].length;
      result->blocks = c.block_count;
      result->switch_targets = 0;
      if (c.sw.entries)
        for (uint32_t t = 0; t < c.sw.targets; t++) result->switch_targets += find_block(&c, c.sw.target[t]) >= 0;
      for (uint32_t k = 0; k < c.block_count && k < JIT_REGION_BLOCK_PCS; k++) result->block_pc[k] = c.blocks[k].pc;
      result->module_bytes = b.length;
      size_region_done(b.length);
      return true;
    }
    /* Too big: a smaller region (than this one was, not than it might have
     * been), then shorter blocks. */
    if (c.block_count < max_blocks) max_blocks = c.block_count;
    if (max_blocks > 1u) max_blocks /= 2u;
    else if (max_block_insns > 1u) max_block_insns /= 2u;
    else return false;
  }
}

/**
 * Maxwell pixel programs -> WGSL: see wgsl.h. Every instruction's
 * semantics mirror maxwell_shader.c's execute() for one lane; the comments
 * there are the reference for the field positions used here.
 *
 * Structure of the generated fragment stage:
 *
 *   var r<n>: u32 (registers used), p0..p6, condition codes, pc;
 *   loop {
 *     if pc is DONE / KILL / FAULT: leave (KILL and FAULT discard);
 *     switch pc { case <basic block leader>: { ...instructions...; pc = next; } ... }
 *   }
 *   alpha test; outputs from the registers the SPH output map names.
 *
 * One invocation is one lane, so SSY/PBK/PCNT and CAL are plain arrays and
 * no divergence bookkeeping exists. Quad operations read neighbours through
 * dpdxFine/dpdyFine (derivative uniformity is waived: the dispatch loop is
 * never uniform as far as WGSL can tell).
 */
#include "gpu/wgsl.h"

#include <ctype.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu/gpu_records.h"
#include "gpu/texture.h"

#define BITS(w, at, n) ((uint32_t)(((w) >> (at)) & ((1ull << (n)) - 1ull)))
#define BIT(w, at) ((uint32_t)(((w) >> (at)) & 1ull))
#define REG_D(w) BITS(w, 0, 8)
#define REG_A(w) BITS(w, 8, 8)
#define REG_B(w) BITS(w, 20, 8)
#define REG_C(w) BITS(w, 39, 8)

#define PC_DONE 0xffffffffu
#define PC_KILL 0xfffffffeu
#define PC_FAULT 0xfffffffdu
#define FLOW_DEPTH (SM_STACK_DEPTH * 3u)
#define MAX_BLOCK_STEPS 1048576u
/* A pixel program's compare-exchange loops (emit_window_updates): the
 * rounds a word may refuse the exchange without changing, and all rounds. */
#define ATOM_STILL_ROUNDS 64u
#define ATOM_MAX_ROUNDS 65536u
#define STACK_SSY 1u
#define STACK_PBK 2u
#define STACK_PCNT 3u
#define F32_ONE 0x3f800000u
#define EXPR_BYTES 160u
#define LOCAL_WORDS (SM_LOCAL_BYTES / 4u)

/* Half-precision field values (maxwell_shader.c). */
#define HALF_SWZ_F32 1u
#define HALF_SWZ_H1_H0 0u
#define HALF_MERGE_H1_H0 0u

typedef struct Ex {
  char s[EXPR_BYTES];
} Ex;

typedef struct Out {
  char *buf;
  size_t cap;
  size_t len;
  bool overflow;
} Out;

typedef struct Tr {
  const Sm_Program *p;
  const Wgsl_Program_Desc *d;
  Out body;
  bool ok;
  char reason[160];
  uint8_t reg_used[SM_REGISTERS / 8u];
  uint32_t cbuf_slots;
  uint32_t textures_used;
  uint32_t textures_shadow; /* ... sampled against a depth reference somewhere */
  /* Textures needing a helper few programs do (Tex_Extra): */
  uint32_t textures_offset, textures_gather_offsets, textures_grad, textures_dims_level;
  bool uses_local;
  bool indirect;    /* a reachable BRX: every bundle start is a block (find_indirect_blocks) */
  bool straight;    /* no branches or flow stacks: blocks run in order, no dispatch loop */
  bool kill_helpers;  /* a KIL_HELPER: `kd` is set for a dead pixel, discarded after the program */
  bool straight_live; /* straight: the blocks so far can fall through to the next */
  /* Implicit texture LODs need derivatives in uniform control flow: a
   * straight program before any conditional end, outside predicated
   * instructions. Elsewhere implicit LODs are level 0 (the reference). */
  bool uniform_flow;
  bool guarded;       /* emitting a predicated instruction */
  bool vertex;        /* a vertex program (desc->stage == SM_STAGE_VERTEX) */
  bool compute;       /* a compute program (desc->stage == SM_STAGE_COMPUTE) */
  bool uses_shared;   /* compute: LDS/STS */
  bool uses_atomics;  /* compute: ATOM/RED - the windows are atomic<u32> */
  bool uses_cas;      /* ATOM.CAS: gcas / wcas */
  uint32_t window_native; /* pixel ATOM/RED through WGSL's own atomics: a bit per SM_ATOM_* */
  bool uses_window_loop;  /* ... with operations WGSL has no atomic for: watomic */
  bool shared_atomics; /* compute: ATOMS - the shared memory is atomic<u32> (set before the body) */
  bool uses_shared_loop; /* ... with operations WGSL has no atomic for: satomic */
  bool uses_subgroups; /* compute: SHFL/VOTE through WGSL subgroups (desc->subgroups) */
  bool quad_live;      /* pixel: an automatic level where part of the quad may have branched away (lod_expr) */
  bool lone_lanes;     /* compute: SHFL/VOTE as a warp of one lane each (elects_lanes) */
  uint32_t cbt;       /* the draw-constant word of this stage's constant-buffer table */
  Wgsl_Globals globals; /* a vertex program's storage buffers (LDG) */
  bool uses_globals;
  bool windows;       /* draws: global memory in GPU mirrors W<k> (desc->global_windows) */
  bool uses_image;    /* an image pass stores to I0 (desc->image_store) */
  uint32_t images_used; /* a compute program's storage textures (desc->image_count) */
  bool leader[SM_MAX_WORDS];
  bool reached[SM_MAX_WORDS];
  bool structured;    /* branches as if / loop (Sc, below), not the dispatch loop */
  struct Sc *sc;
} Tr;

static bool is_texture_op(uint16_t op);
static void emit_ldg(Tr *t, const Sm_Insn *in, uint32_t pc);
static void emit_gmem(Tr *t, const Sm_Insn *in);
static void emit_atom(Tr *t, const Sm_Insn *in);
static void emit_window_atom(Tr *t, const Sm_Insn *in);
static void emit_atom_cas(Tr *t, const Sm_Insn *in);
static void emit_shfl_subgroup(Tr *t, const Sm_Insn *in);
static void emit_vote_subgroup(Tr *t, const Sm_Insn *in);

static void out_add(Out *o, const char *fmt, ...) {
  if (o->overflow) return;
  va_list ap;
  va_start(ap, fmt);
  const int n = vsnprintf(o->buf + o->len, o->cap - o->len, fmt, ap);
  va_end(ap);
  if (n < 0 || (size_t)n >= o->cap - o->len) {
    o->overflow = true;
    return;
  }
  o->len += (size_t)n;
}

static Ex ex(const char *fmt, ...) {
  Ex e;
  va_list ap;
  va_start(ap, fmt);
  (void)vsnprintf(e.s, sizeof(e.s), fmt, ap);
  va_end(ap);
  return e;
}

static void fail(Tr *t, const char *fmt, ...) {
  if (!t->ok) return;
  t->ok = false;
  va_list ap;
  va_start(ap, fmt);
  (void)vsnprintf(t->reason, sizeof(t->reason), fmt, ap);
  va_end(ap);
}

#define EMIT(...) out_add(&t->body, __VA_ARGS__)

/* ---- operands ----------------------------------------------------- */

static Ex reg(Tr *t, uint32_t r) {
  r &= 0xffu;
  if (r == SM_RZ) return ex("0u");
  t->reg_used[r / 8u] |= (uint8_t)(1u << (r % 8u));
  return ex("r%u", r);
}

static Ex reg_dst(Tr *t, uint32_t r) {
  r &= 0xffu;
  if (r == SM_RZ) return ex("_d");
  t->reg_used[r / 8u] |= (uint8_t)(1u << (r % 8u));
  return ex("r%u", r);
}

/* Where a program's constant buffers are: the pool for draws (stream
 * version 9, WGSL_POOL_BINDING), the data for compute. */
static const char *cbuf_array(const Tr *t) { return t->compute ? "D" : "P"; }

/* A constant-buffer word at a constant offset: its slot's base and size
 * are read once per invocation (cbB<slot>, cbN<slot>). */
static Ex cbuf(Tr *t, uint32_t slot, uint32_t byte_offset) {
  if (slot >= SM_CBUF_SLOTS) return ex("0u");
  t->cbuf_slots |= 1u << slot;
  const uint32_t w = byte_offset / 4u;
  return ex("select(0u, %s[cbB%u + %uu], %uu < cbN%u)", cbuf_array(t), slot, w, w, slot);
}

static Ex op_b(Tr *t, const Sm_Insn *in) {
  switch (in->form) {
  case SM_FORM_REG: return reg(t, REG_B(in->raw));
  case SM_FORM_CBUF: return cbuf(t, in->cbuf, in->imm);
  case SM_FORM_REG_CBUF: return reg(t, REG_C(in->raw));
  default: return ex("0x%xu", in->imm);
  }
}

static Ex op_c(Tr *t, const Sm_Insn *in) {
  if (in->form == SM_FORM_REG_CBUF) return cbuf(t, in->cbuf, in->imm);
  return reg(t, REG_C(in->raw));
}

static Ex fl(Ex u) { return ex("F(%s)", u.s); }

static Ex fmod_an(Ex f, uint32_t abs_bit, uint32_t neg_bit) {
  Ex r = f;
  if (abs_bit) r = ex("abs(%s)", r.s);
  if (neg_bit) r = ex("(-%s)", r.s);
  return r;
}

static Ex imm_f(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof(u));
  return ex("F(0x%xu)", u);
}

/* A predicate read: "true" for PT. */
static Ex pred(uint32_t p, uint32_t negate) {
  if (p >= SM_PT) return ex(negate ? "false" : "true");
  return ex(negate ? "(!p%u)" : "p%u", p);
}

static void set_pred(Tr *t, uint32_t p, const char *value) {
  if (p < SM_PT) EMIT("p%u = %s; ", p, value);
}

/* FSET / ISET / PSET / I2I with .CC (bit 47) write the condition code from their
 * result `r` (in scope): zero and sign, no carry or overflow. Compilers
 * emit FSET RZ.CC purely to feed a following BRA CC test (Breath of the
 * Wild's sky scattering LUT took its ground-hit path for rays looking up
 * without it: a grey half sky). */
#define SET_CC_BIT 47u
static void set_cc_from_set(Tr *t, uint64_t w) {
  if (BIT(w, SET_CC_BIT)) EMIT("ccz = r == 0u; ccs = (r >> 31u) != 0u; ccc = false; cco = false; ");
}

/* LOP / LOP3: their result's (`r`) test into a predicate. */
static const char *lop_test(uint32_t test) {
  switch (test) {
  case LOP_TEST_FALSE: return "false";
  case LOP_TEST_TRUE: return "true";
  case LOP_TEST_ZERO: return "r == 0u";
  default: return "r != 0u";
  }
}

/* The condition code of r = `a` + `b` + a carry in, by way of s1 = a + b
 * and s = the sum before any saturation: carry, overflow, zero, sign. */
static void set_cc_from_add(Tr *t, const char *a, const char *b) {
  EMIT("ccc = s1 < %s || s < s1; cco = ((~(%s ^ %s) & (%s ^ r)) >> 31u) != 0u; ", a, a, b, a);
  EMIT("ccz = r == 0u; ccs = (r >> 31u) != 0u; ");
}

/* Condition-code test for control instructions, CSETP and CSET (maxwell_shader.c cc_test). */
static Ex cc_test(uint32_t cond) {
  switch (cond) {
  case 0: return ex("false");
  case 1: return ex("(ccs != cco)");
  case 2: return ex("ccz");
  case 3: return ex("(ccz || ccs != cco)");
  case 4: return ex("(!ccz && ccs == cco)");
  case 5: return ex("(!ccz)");
  case 6: return ex("(ccs == cco)");
  case 7: return ex("(!cco)");
  case 8: return ex("cco");
  case 9: return ex("(ccs != cco || cco)");
  case 10: return ex("(ccz || cco)");
  case 11: return ex("(ccz || ccs != cco || cco)");
  case 12: return ex("((!ccz && ccs == cco) || cco)");
  case 13: return ex("(!ccz)");
  case 14: return ex("(ccs == cco || cco)");
  case 15: return ex("true");
  case 16: return ex("(!cco)");
  case 17: return ex("(!ccc)");
  case 18: return ex("(!ccs)");
  case 19: return ex("(!ccc || ccz)");
  case 20: return ex("(ccc && !ccz)");
  case 21: return ex("ccs");
  case 22: return ex("ccc");
  case 23: return ex("cco");
  default: return ex("false");
  }
}

/* ---- half precision fields (maxwell_shader.c half_fields) -------- */

typedef struct Half_Fields {
  uint32_t swz_a, swz_b, swz_c;
  uint32_t abs_a, neg_a, abs_b, neg_b, neg_c;
  uint32_t sat, merge, precision;
  uint32_t cond, flag;
} Half_Fields;

static Half_Fields half_fields(const Sm_Insn *in) {
  const uint64_t w = in->raw;
  Half_Fields f;
  memset(&f, 0, sizeof(f));
  f.swz_a = BITS(w, 47, 2);
  f.merge = BITS(w, 49, 2);
  f.swz_b = in->form == SM_FORM_CBUF ? HALF_SWZ_F32 : HALF_SWZ_H1_H0;
  f.swz_c = HALF_SWZ_H1_H0;
  const bool is_reg = in->form == SM_FORM_REG, imm32 = in->form == SM_FORM_IMM32;
  switch ((Sm_Op)in->op) {
  case SM_OP_HADD2:
  case SM_OP_HMUL2:
    if (imm32) {
      f.swz_a = BITS(w, 53, 2);
      f.merge = HALF_MERGE_H1_H0;
      f.sat = BIT(w, 52);
      if (in->op == SM_OP_HADD2) f.neg_a = BIT(w, 56);
      else f.precision = BITS(w, 55, 2);
      break;
    }
    f.abs_a = BIT(w, 44);
    f.neg_a = (in->op == SM_OP_HMUL2 && is_reg) ? 0u : BIT(w, 43);
    if (in->op == SM_OP_HMUL2) f.precision = BITS(w, 39, 2);
    if (is_reg) {
      f.sat = BIT(w, 32);
      f.neg_b = BIT(w, 31);
      f.abs_b = BIT(w, 30);
      f.swz_b = BITS(w, 28, 2);
    } else {
      f.sat = BIT(w, 52);
      if (in->form == SM_FORM_CBUF) {
        f.abs_b = BIT(w, 54);
        if (in->op == SM_OP_HADD2) f.neg_b = BIT(w, 56);
      }
    }
    break;
  case SM_OP_HFMA2:
    switch (in->form) {
    case SM_FORM_REG:
      f.swz_b = BITS(w, 28, 2);
      f.sat = BIT(w, 32);
      f.neg_b = BIT(w, 31);
      f.neg_c = BIT(w, 30);
      f.swz_c = BITS(w, 35, 2);
      f.precision = BITS(w, 37, 2);
      break;
    case SM_FORM_IMM32:
      f.swz_a = BITS(w, 53, 2);
      f.merge = HALF_MERGE_H1_H0;
      f.neg_c = BIT(w, 52);
      f.precision = BITS(w, 55, 2);
      break;
    default:
      f.neg_c = BIT(w, 51);
      f.sat = BIT(w, 52);
      f.precision = BITS(w, 57, 2);
      if (in->form == SM_FORM_REG_CBUF) {
        f.swz_b = BITS(w, 53, 2);
        f.swz_c = HALF_SWZ_F32;
      } else {
        f.swz_c = BITS(w, 53, 2);
      }
      if (in->form != SM_FORM_IMM) f.neg_b = BIT(w, 56);
      break;
    }
    break;
  default: /* HSET2, HSETP2 */
    f.neg_a = BIT(w, 43);
    f.abs_a = BIT(w, 44);
    if (is_reg) {
      f.abs_b = BIT(w, 30);
      f.neg_b = BIT(w, 31);
      f.swz_b = BITS(w, 28, 2);
      f.cond = BITS(w, 35, 4);
      f.flag = BIT(w, 49);
    } else {
      f.cond = BITS(w, 49, 4);
      f.flag = BIT(w, 53);
      if (in->form == SM_FORM_CBUF) {
        f.neg_b = BIT(w, 56);
        if (in->op == SM_OP_HSETP2) f.abs_b = BIT(w, 54);
      }
    }
    break;
  }
  return f;
}

/* ---- prelude ------------------------------------------------------ */

/* Shared helpers; printf formats (each takes the constant-buffer table
 * word, possibly unused). Split to stay within C11 string limits. */
static const char *const k_prelude[] = {
    "diagnostic(off, derivative_uniformity);\n"
    "@group(0) @binding(0) var<storage, read> D: array<u32>;\n"
    "fn F(x: u32) -> f32 { return bitcast<f32>(x); }\n"
    "fn U(x: f32) -> u32 { return bitcast<u32>(x); }\n"
    "fn sat(v: f32) -> f32 { if (!(v > 0.0)) { return 0.0; } return min(v, 1.0); }\n"
    /* The FMZ multiply mode: a zero factor gives zero, even against inf/NaN. */
    "fn fmul_fmz(a: f32, b: f32) -> f32 { if (a == 0.0 || b == 0.0) { return 0.0; } return a * b; }\n"
    "fn fmul_ieee(a: f32, b: f32) -> f32 { return a * b; }\n"
    "fn isnan_(v: f32) -> bool { return (U(v) & 0x7fffffffu) > 0x7f800000u; }\n"
    "fn fmin_(a: f32, b: f32) -> f32 { if (isnan_(a)) { return b; } if (isnan_(b)) { return a; } return min(a, b); }\n"
    "fn fmax_(a: f32, b: f32) -> f32 { if (isnan_(a)) { return b; } if (isnan_(b)) { return a; } return max(a, b); }\n"
    "fn fcmp(c: u32, a: f32, b: f32) -> bool {\n"
    "  let u = isnan_(a) || isnan_(b);\n"
    "  switch (c & 15u) {\n"
    "    case 0u: { return false; } case 1u: { return !u && a < b; } case 2u: { return !u && a == b; }\n"
    "    case 3u: { return !u && a <= b; } case 4u: { return !u && a > b; } case 5u: { return !u && a != b; }\n"
    "    case 6u: { return !u && a >= b; } case 7u: { return !u; } case 8u: { return u; }\n"
    "    case 9u: { return u || a < b; } case 10u: { return u || a == b; } case 11u: { return u || a <= b; }\n"
    "    case 12u: { return u || a > b; } case 13u: { return u || a != b; } case 14u: { return u || a >= b; }\n"
    "    default: { return true; }\n"
    "  }\n"
    "}\n"
    "fn icmp(c: u32, a: u32, b: u32, s: bool) -> bool {\n"
    "  var lt = a < b; if (s) { lt = i32(a) < i32(b); }\n"
    "  let eq = a == b;\n"
    "  switch (c & 7u) {\n"
    "    case 0u: { return false; } case 1u: { return lt; } case 2u: { return eq; } case 3u: { return lt || eq; }\n"
    "    case 4u: { return !lt && !eq; } case 5u: { return !eq; } case 6u: { return !lt; } default: { return true; }\n"
    "  }\n"
    "}\n"
    "fn bop(o: u32, a: bool, b: bool) -> bool {\n"
    "  switch (o & 3u) { case 0u: { return a && b; } case 1u: { return a || b; } case 2u: { return a != b; }\n"
    "    default: { return a; } }\n"
    "}\n"
    "fn rnd(v: f32, m: u32) -> f32 {\n"
    "  switch (m & 3u) { case 0u: { return round(v); } case 1u: { return floor(v); } case 2u: { return ceil(v); }\n"
    "    default: { return trunc(v); } }\n"
    "}\n"
    /* maxwell_shader.c float_to_half, bit for bit. */
    "fn f2h(f: f32) -> u32 {\n"
    "  let v = U(f); let sign = (v >> 16u) & 0x8000u; let e8 = (v >> 23u) & 0xffu;\n"
    "  let e = i32(e8) - 112; var m = v & 0x7fffffu;\n"
    "  if (e8 == 0xffu) { return sign | 0x7c00u | select(0u, 0x200u, m != 0u); }\n"
    "  if (e >= 31) { return sign | 0x7c00u; }\n"
    "  if (e <= 0) {\n"
    "    if (e < -10) { return sign; }\n"
    "    m = m | 0x800000u; let sh = u32(14 - e); var h = m >> sh;\n"
    "    if (((m >> (sh - 1u)) & 1u) != 0u) { h = h + 1u; }\n"
    "    return sign | h;\n"
    "  }\n"
    "  var h = sign | (u32(e) << 10u) | (m >> 13u);\n"
    "  if ((m & 0x1000u) != 0u) { h = h + 1u; }\n"
    "  return h & 0xffffu;\n"
    "}\n"
    "fn h2f(h: u32) -> f32 { return unpack2x16float(h & 0xffffu).x; }\n",
    "fn hx(v: u32, swz: u32, ab: bool, ng: bool) -> vec2<f32> {\n"
    "  let h0 = h2f(v); let h1 = h2f(v >> 16u); var p = vec2<f32>(h0, h1);\n"
    "  if (swz == 1u) { p = vec2<f32>(F(v), F(v)); } else if (swz == 2u) { p = vec2<f32>(h0, h0); }\n"
    "  else if (swz == 3u) { p = vec2<f32>(h1, h1); }\n"
    "  if (ab) { p = abs(p); } if (ng) { p = -p; }\n"
    "  return p;\n"
    "}\n"
    "fn hmul(a: f32, b: f32, prec: u32) -> f32 { if (prec == 2u && (a == 0.0 || b == 0.0)) { return 0.0; } return a * b; }\n"
    "fn hmerge(old: u32, r: vec2<f32>, m: u32) -> u32 {\n"
    "  switch (m) { case 1u: { return U(r.x); } case 2u: { return (old & 0xffff0000u) | f2h(r.x); }\n"
    "    case 3u: { return (old & 0xffffu) | (f2h(r.y) << 16u); } default: { return f2h(r.x) | (f2h(r.y) << 16u); } }\n"
    "}\n"
    "fn f2i(v: f32, s: bool, size: u32) -> u32 {\n"
    "  if (isnan_(v)) { return 0u; }\n"
    "  let bits = 8u << min(size, 2u);\n"
    "  if (s) {\n"
    "    if (bits >= 32u) { if (v >= 2147483648.0) { return 0x7fffffffu; } if (v <= -2147483648.0) { return 0x80000000u; }\n"
    "      return u32(i32(v)); }\n"
    "    let hi = f32((1u << (bits - 1u)) - 1u); let lo = -f32(1u << (bits - 1u));\n"
    "    return u32(i32(clamp(v, lo, hi)));\n"
    "  }\n"
    "  if (bits >= 32u) { if (v >= 4294967296.0) { return 0xffffffffu; } if (v <= 0.0) { return 0u; } return u32(v); }\n"
    "  return u32(clamp(v, 0.0, f32((1u << bits) - 1u)));\n"
    "}\n"
    "fn isrc(v: u32, size: u32, sel: u32, s: bool) -> u32 {\n"
    "  if (size == 0u) { let b = (v >> (sel * 8u)) & 0xffu; if (s) { return u32(i32(b << 24u) >> 24u); } return b; }\n"
    "  if (size == 1u) { let h = (v >> ((sel >> 1u) * 16u)) & 0xffffu; if (s) { return u32(i32(h << 16u) >> 16u); }\n"
    "    return h; }\n"
    "  return v;\n"
    "}\n"
    "fn i2f(v: u32, size: u32, sel: u32, s: bool, ab: bool, ng: bool) -> f32 {\n"
    "  let x = isrc(v, size, sel, s); var f = f32(x);\n"
    "  if (s) { f = f32(i32(x)); if (ab) { f = abs(f); } }\n"
    "  if (ng) { f = -f; }\n"
    "  return f;\n"
    "}\n"
    /* I2I in sign and magnitude (the interpreter works in 64 bits, so
     * |INT_MIN| and a negated large unsigned value do not wrap). */
    "fn i2i(v: u32, ssize: u32, sel: u32, ss: bool, ab: bool, ng: bool, dsize: u32, ds: bool, st: bool) -> u32 {\n"
    "  let x = isrc(v, ssize, sel, ss);\n"
    "  var neg = ss && i32(x) < 0; var mag = select(x, 0u - x, neg);\n"
    "  if (ab) { neg = false; }\n"
    "  if (ng && mag != 0u) { neg = !neg; }\n"
    "  let bits = 8u << min(dsize, 2u);\n"
    "  if (st) {\n"
    "    let half = 1u << (bits - 1u);\n"
    "    if (ds) { if (neg) { mag = min(mag, half); } else { mag = min(mag, half - 1u); } }\n"
    "    else { if (neg) { mag = 0u; neg = false; } else if (bits < 32u) { mag = min(mag, (1u << bits) - 1u); } }\n"
    "  }\n"
    "  let r = select(mag, 0u - mag, neg);\n"
    "  if (bits >= 32u) { return r; }\n"
    "  let mask = (1u << bits) - 1u; var o = r & mask;\n"
    "  if (ds && (o & (1u << (bits - 1u))) != 0u) { o = o | ~mask; }\n"
    "  return o;\n"
    "}\n"
    "fn iaddsat(a: u32, b: u32) -> u32 {\n"
    "  let s = i32(a) + i32(b);\n"
    "  if ((i32(a) >= 0) == (i32(b) >= 0) && (s >= 0) != (i32(a) >= 0)) { return select(0x80000000u, 0x7fffffffu, i32(a) >= 0); }\n"
    "  return u32(s);\n"
    "}\n",
    /* 32 x 32 -> 64 multiply: (low, high). */
    "fn mul64(a: u32, b: u32, s: bool) -> vec2<u32> {\n"
    "  let al = a & 0xffffu; let ah = a >> 16u; let bl = b & 0xffffu; let bh = b >> 16u;\n"
    "  let ll = al * bl; let lh = al * bh; let hl = ah * bl; let hh = ah * bh;\n"
    "  let mid = (ll >> 16u) + (lh & 0xffffu) + (hl & 0xffffu);\n"
    "  var hi = hh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u);\n"
    "  let lo = a * b;\n"
    "  if (s) { if (i32(a) < 0) { hi = hi - b; } if (i32(b) < 0) { hi = hi - a; } }\n"
    "  return vec2<u32>(lo, hi);\n"
    "}\n"
    "fn neg64(p: vec2<u32>) -> vec2<u32> { return vec2<u32>(0u - p.x, ~p.y + select(0u, 1u, p.x == 0u)); }\n"
    "fn lop(o: u32, a: u32, b: u32) -> u32 {\n"
    "  switch (o & 3u) { case 0u: { return a & b; } case 1u: { return a | b; } case 2u: { return a ^ b; }\n"
    "    default: { return b; } }\n"
    "}\n"
    "fn lop3(lut: u32, a: u32, b: u32, c: u32) -> u32 {\n"
    "  var r = 0u;\n"
    "  for (var i = 0u; i < 8u; i = i + 1u) {\n"
    "    if ((lut & (1u << i)) == 0u) { continue; }\n"
    "    r = r | (select(~a, a, (i & 4u) != 0u) & select(~b, b, (i & 2u) != 0u) & select(~c, c, (i & 1u) != 0u));\n"
    "  }\n"
    "  return r;\n"
    "}\n"
    "fn shl_(a: u32, s: u32) -> u32 { if (s >= 32u) { return 0u; } return a << s; }\n"
    "fn shf_(a: u32, sh: u32, c: u32, left: bool, wrap: bool, wide: bool, sg: bool, hi: bool) -> u32 {\n"
    "  let mx = select(32u, 64u, wide); let s = select(min(sh, mx), sh & (mx - 1u), wrap);\n"
    "  if (left) { if (s >= 64u) { return 0u; } if (s >= 32u) { return a << (s - 32u); } if (s == 0u) { return c; }\n"
    "    return (c << s) | (a >> (32u - s)); }\n"
    "  let fill = select(0u, u32(i32(c) >> 31u), sg); var rl = a; var rh = c;\n"
    "  if (s >= 64u) { rl = fill; rh = fill; }\n"
    "  else if (s >= 32u) { rl = select(c >> (s - 32u), u32(i32(c) >> (s - 32u)), sg); rh = fill; }\n"
    "  else if (s > 0u) { rl = (a >> s) | (c << (32u - s)); rh = select(c >> s, u32(i32(c) >> s), sg); }\n"
    "  return select(rl, rh, hi);\n"
    "}\n"
    /* maxwell_shader.c sm_vmnmx: parts as (bits, shift); bits 32 = whole. */
    "fn vpart_(v: u32, bits: u32, sh: u32, sg: bool) -> u32 {\n"
    "  if (bits >= 32u) { return v; } let x = (v >> sh) & ((1u << bits) - 1u);\n"
    "  return select(x, u32(i32(x << (32u - bits)) >> (32u - bits)), sg);\n"
    "}\n"
    "fn vless_(x: u32, y: u32, sg: bool) -> bool { return select(x < y, i32(x) < i32(y), sg); }\n"
    "fn vmnmx_(x: u32, y: u32, c: u32, sg: bool, mx: bool, op: u32) -> u32 {\n"
    "  let r = select(y, x, vless_(x, y, sg) != mx); let rl = vless_(r, c, sg);\n"
    "  switch (op) {\n"
    "    case 0u: { return (c & 0xffffu) | (r << 16u); } case 1u: { return (c & 0xffff0000u) | (r & 0xffffu); }\n"
    "    case 2u: { return (c & ~0xffu) | (r & 0xffu); } case 3u: { return (c & ~0xff0000u) | ((r & 0xffu) << 16u); }\n"
    "    case 4u: { return r + c; } case 5u: { return select(c, r, rl); } case 6u: { return select(r, c, rl); }\n"
    "    default: { return r; }\n"
    "  }\n"
    "}\n"
    "fn shr_(a: u32, s: u32, sg: bool) -> u32 {\n"
    "  if (sg) { return u32(i32(a) >> min(s, 31u)); }\n"
    "  if (s >= 32u) { return 0u; } return a >> s;\n"
    "}\n"
    "fn bfe_(a: u32, b: u32, sg: bool, brev: bool) -> u32 {\n"
    "  var av = a; if (brev) { av = reverseBits(a); }\n"
    "  let pos = b & 0xffu; let len = (b >> 8u) & 0xffu;\n"
    "  if (len == 0u) { return 0u; }\n"
    "  if (pos >= 32u) { if (sg) { return u32(i32(av) >> 31u); } return 0u; }\n"
    "  let n = min(len, 32u - pos);\n"
    "  var mask = 0xffffffffu; if (n < 32u) { mask = (1u << n) - 1u; }\n"
    "  var r = (av >> pos) & mask;\n"
    "  if (sg && n < 32u && ((r >> (n - 1u)) & 1u) != 0u) { r = r | ~mask; }\n"
    "  return r;\n"
    "}\n"
    "fn bfi_(a: u32, b: u32, c: u32) -> u32 {\n"
    "  let pos = b & 0xffu; let len = (b >> 8u) & 0xffu;\n"
    "  if (pos >= 32u || len == 0u) { return c; }\n"
    "  let n = min(len, 32u - pos);\n"
    "  var m = 0xffffffffu; if (n < 32u) { m = (1u << n) - 1u; }\n"
    "  m = m << pos;\n"
    "  return (c & ~m) | ((a << pos) & m);\n"
    "}\n"
    "fn flo_(b: u32, sg: bool, sh: bool) -> u32 {\n"
    "  var v = b; if (sg && (v >> 31u) != 0u) { v = ~v; }\n"
    "  var r = firstLeadingBit(v); if (v == 0u) { r = 0xffffffffu; }\n"
    "  if (sh && r != 0xffffffffu) { r = 31u - r; }\n"
    "  return r;\n"
    "}\n"
    "fn prmt_(a: u32, b: u32, c: u32) -> u32 {\n"
    "  var r = 0u;\n"
    "  for (var i = 0u; i < 4u; i = i + 1u) {\n"
    "    let s = (b >> (i * 4u)) & 15u; let k = s & 7u;\n"
    "    var byte = select((c >> ((k - 4u) * 8u)) & 0xffu, (a >> (k * 8u)) & 0xffu, k < 4u);\n"
    "    if ((s & 8u) != 0u) { byte = select(0u, 0xffu, (byte & 0x80u) != 0u); }\n"
    "    r = r | (byte << (i * 8u));\n"
    "  }\n"
    "  return r;\n"
    "}\n",
    "fn mufu(f: u32, x: f32) -> f32 {\n"
    "  switch (f) { case 0u: { return cos(x); } case 1u: { return sin(x); } case 2u: { return exp2(x); }\n"
    "    case 3u: { return log2(x); } case 4u: { return 1.0 / x; } case 5u: { return inverseSqrt(x); }\n"
    "    case 8u: { return sqrt(x); } default: { return x; } }\n"
    "}\n"
    /* Codes 1 and 2 are the other way round here than FSWZADD's (its case swaps them). */
    "fn swz_ka(s: u32) -> f32 { return select(select(1.0, 0.0, s == 3u), -1.0, s == 1u); }\n"
    "fn swz_kb(s: u32) -> f32 { return select(1.0, -1.0, s == 2u); }\n"
    "fn cb(s: u32, i: u32) -> u32 {\n"
    "  let base = D[" "%u" "u + 2u * s]; let size = D[" "%u" "u + 2u * s + 1u];\n"
    "  if (i < size) { return " "%s" "[base + i]; } return 0u;\n"
    "}\n"
    /* Bytes of a constant buffer (LDC): `n` bytes at byte address `a`. */
    "fn cbyte(s: u32, a: u32, n: u32) -> u32 {\n"
    "  let size = D[" "%u" "u + 2u * s + 1u] * 4u;\n"
    "  if (a + n > size || a + n < a) { return 0u; }\n"
    "  let w = cb(s, a >> 2u); let sh = (a & 3u) * 8u;\n"
    "  if (n >= 4u) { if (sh == 0u) { return w; } return (w >> sh) | (cb(s, (a >> 2u) + 1u) << (32u - sh)); }\n"
    "  return (w >> sh) & ((1u << (n * 8u)) - 1u);\n"
    "}\n"
    /* A texture coordinate as the hardware's fixed-point conversion takes
     * it (texture.c sample_coord): NaN is 0, infinities saturate. Tested by
     * its bits - WGSL implementations may assume no NaN. */
    "fn scoord(f: f32) -> f32 {\n"
    "  if ((bitcast<u32>(f) & 0x7fffffffu) > 0x7f800000u) { return 0.0; }\n"
    "  return clamp(f, -1073741824.0, 1073741824.0);\n"
    "}\n"
    "fn wrapi(i: i32, size: i32, mode: u32) -> i32 {\n"
    "  switch (mode) {\n"
    "    case 0u: { let m = i %% size; return select(m, m + size, m < 0); }\n"
    "    case 1u: { let p = size * 2; var m = i %% p; if (m < 0) { m = m + p; } return select(p - 1 - m, m, m < size); }\n"
    "    case 3u: { return select(i, -1, i < 0 || i >= size); }\n"
    "    case 6u: { let m = select(i, -1 - i, i < 0); return select(m, -1, m >= size); }\n"
    "    case 5u, 7u: { let m = select(i, -1 - i, i < 0); return select(m, size - 1, m >= size); }\n"
    "    default: { return clamp(i, 0, size - 1); }\n"
    "  }\n"
    "}\n"
    "fn tcmp(f: u32, r: f32, v: f32) -> bool {\n"
    "  switch (f & 7u) { case 0u: { return false; } case 1u: { return r < v; } case 2u: { return r == v; }\n"
    "    case 3u: { return r <= v; } case 4u: { return r > v; } case 5u: { return r != v; } case 6u: { return r >= v; }\n"
    "    default: { return true; } }\n"
    "}\n"
    "fn swz1(t: vec4<u32>, s: u32) -> u32 {\n"
    "  switch (s) { case 2u: { return t.x; } case 3u: { return t.y; } case 4u: { return t.z; } case 5u: { return t.w; }\n"
    "    case 6u: { return 1u; } case 7u: { return 0x3f800000u; } default: { return 0u; } }\n"
    "}\n"
    "fn swz(t: vec4<u32>, s: u32) -> vec4<u32> {\n"
    "  if (s == 0x5432u) { return t; }\n"
    "  return vec4<u32>(swz1(t, s & 15u), swz1(t, (s >> 4u) & 15u), swz1(t, (s >> 8u) & 15u), swz1(t, (s >> 12u) & 15u));\n"
    "}\n"
    /* maxwell texture.c cube_face: (s, t in [0,1], face). */
    "fn cubeface(c: vec3<f32>) -> vec3<f32> {\n"
    "  let a = abs(c); var sc = 0.0; var tc = 0.0; var ma = 0.0; var face = 0.0;\n"
    "  if (a.x >= a.y && a.x >= a.z) { face = select(1.0, 0.0, c.x >= 0.0); ma = a.x; sc = select(c.z, -c.z, c.x >= 0.0);\n"
    "    tc = -c.y; }\n"
    "  else if (a.y >= a.z) { face = select(3.0, 2.0, c.y >= 0.0); ma = a.y; sc = c.x; tc = select(-c.z, c.z, c.y >= 0.0); }\n"
    "  else { face = select(5.0, 4.0, c.z >= 0.0); ma = a.z; sc = select(-c.x, c.x, c.z >= 0.0); tc = -c.y; }\n"
    "  if (ma == 0.0) { ma = 1.0; }\n"
    "  return vec3<f32>(0.5 * (sc / ma + 1.0), 0.5 * (tc / ma + 1.0), face);\n"
    "}\n",
    /* maxwell_shader.c sm_vmad: x * y fits 32 bits (signed when sg); the
     * sum with c is (rh, rl). */
    "fn vmad_(x: u32, y: u32, c: u32, sg: bool, sh: u32, st: bool) -> u32 {\n"
    "  let p = x * y; var rl = p + c; var rh = select(0u, 1u, rl < p);\n"
    "  if (sg) { rh = rh + u32(i32(p) >> 31u) + u32(i32(c) >> 31u); }\n"
    "  if (sh != 0u) { rl = (rl >> sh) | (rh << (32u - sh)); rh = select(rh >> sh, u32(i32(rh) >> sh), sg); }\n"
    "  if (st && !sg && rh != 0u) { return 0xffffffffu; }\n"
    "  if (st && sg && rh != u32(i32(rl) >> 31u)) { return select(0x7fffffffu, 0x80000000u, i32(rh) < 0); }\n"
    "  return rl;\n"
    "}\n",
};

#define SM_TEXS_CUBE 12u    /* TEXS targets that are a cube map: at the automatic level, */
#define SM_TEXS_CUBE_LL 13u /* ... at a level */
#define SM_TEX_DIM_CUBE 3u  /* TEX's dimension field */

Wgsl_Cube_Use wgsl_cube_use(const Sm_Insn *in) {
  const uint64_t w = in->raw;
  switch (in->op) {
  case SM_OP_TEXS: return BITS(w, 53, 4) == SM_TEXS_CUBE || BITS(w, 53, 4) == SM_TEXS_CUBE_LL ? WGSL_CUBE_ONE : WGSL_CUBE_NONE;
  case SM_OP_TEX: /* no texel offset, no depth compare */
    if (BIT(w, 54) || BIT(w, 50)) return WGSL_CUBE_NONE;
    break;
  case SM_OP_TEX_B:
    if (BIT(w, 36) || BIT(w, 50)) return WGSL_CUBE_NONE;
    break;
  case SM_OP_TXD: case SM_OP_TXD_B:
    if (BIT(w, 35)) return WGSL_CUBE_NONE;
    break;
  case SM_OP_TMML: case SM_OP_TMML_B: break;
  case SM_OP_TXQ: case SM_OP_TXQ_B: return WGSL_CUBE_ANY;
  default: return WGSL_CUBE_NONE;
  }
  if (BITS(w, 29, 2) != SM_TEX_DIM_CUBE) return WGSL_CUBE_NONE;
  return BIT(w, 28) ? WGSL_CUBE_ARRAY : WGSL_CUBE_ONE;
}

/* Per-texture helpers (texture.c's texel_at / tex_sample / tex_gather /
 * tex_fetch); %1$u = index, %2$s = the WGSL sample type, %3$s = the texel
 * -> u32 conversion, %4$s = whether bilinear filtering applies.
 *
 * Every call of these is inlined where the GPU's compiler builds the
 * pipeline, so their size is what a first draw waits for (Mario Kart 8
 * Deluxe: ten textures a pixel shader, two seconds a pipeline on Apple's
 * compiler, a minute or more at a course's first frames). Hence one wrap
 * per row and column rather than per texel, one exit, the slice blend
 * only where the texture can be 3D (`planar` rules it out), and no
 * filtering in the shader beside a hardware sampler (`hw`) unless a
 * sample compares depth (`shadowed`), which that sampler cannot.
 * Since then the helpers are a small share (Tears of the Kingdom, Lookout
 * Landing's 869 pipelines, cold, tools/pipeline-bench.mjs --sub,
 * 2026-11-28): no cube branch, no lod helper or no swizzle each saved
 * 0-1%, nearest-only shader filtering 7%, all three 5%. Stubbing every
 * sample (--stub-textures) saved 45%, but by folding away the game's own
 * math on the texels, not the helpers. */
/* What only some programs' textures need; the text of the others stays as
 * it is without them (the players' shader caches are keyed by it). */
typedef struct Tex_Extra {
  bool folded;         /* a wide buffer texture in rows (Wgsl_Program_Desc.folded_mask) */
  bool offset;         /* sampled with a texel offset at a level that may not be 0 */
  bool gather_offsets; /* TLD4 PTP */
  bool grad;           /* TXD */
  bool dims_level;     /* TXQ of a level */
  bool quad_live;      /* its automatic level asks which lanes of the quad still run (k_quad_live) */
} Tex_Extra;

static void emit_texture_extras(Out *o, uint32_t i, bool planar, const Tex_Extra *extra);

/* The automatic level where a quad's lanes may have parted. WGSL's
 * derivatives read the neighbour's value whether or not that lane still
 * runs, and one that branched away has none: Kirby and the Forgotten
 * Land's ground decals skip their texture for pixels outside a box, and the
 * pixels along its edges took the smallest mip, a dotted dark line. So such
 * a lane is left out: a direction without a running neighbour adds nothing
 * to the level (neither: the finest). qnx / qny: the bits of the lane beside
 * and the one above or below, in a warp of 32 (GPU_DEVICE_SUBGROUPS). qhl:
 * the lanes the ballot did not count as the program began, helpers on
 * devices that leave them out; they always count as running. */
static const char k_quad_live[] =
    "var<private> qnx: u32; var<private> qny: u32; var<private> qhl: u32;\n"
    "fn qlive(r: vec2<f32>) -> vec2<f32> {\n"
    "  let b = subgroupBallot(true).x | qhl;\n"
    "  return select(vec2<f32>(0.0), r, vec2<bool>((b & qnx) != 0u, (b & qny) != 0u));\n}\n";

/* The longer of a level's two squared derivatives. */
static const char *lod_longest(const Tex_Extra *extra) {
  return extra->quad_live ? "let ql = qlive(vec2<f32>(dot(dx, dx), dot(dy, dy))); let r = max(ql.x, ql.y);"
                          : "let r = max(dot(dx, dx), dot(dy, dy));";
}

static void emit_texture_helpers(Out *o, uint32_t i, uint8_t sample_type, bool hw, bool planar, bool shadowed,
                                 const Tex_Extra *extra) {
  const char *type = sample_type == WGSL_SAMPLE_UINT ? "u32" : (sample_type == WGSL_SAMPLE_SINT ? "i32" : "f32");
  const char *conv = sample_type == WGSL_SAMPLE_UINT ? "v" : "bitcast<vec4<u32>>(v)";
  const bool filterable = sample_type == WGSL_SAMPLE_FLOAT;
  const uint32_t pw = WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEX_PARAM_WORDS * i;
  out_add(o, "@group(0) @binding(%u) var T%u: texture_2d_array<%s>;\n", WGSL_TEXTURE_BINDING(i), i, type);
  if (hw) out_add(o, "@group(0) @binding(%u) var S%u: sampler;\n", WGSL_SAMPLER_BINDING_BASE + i, i);
  /* A folded buffer's texel x is at (x % row, x / row). */
  char fold[3][64] = {"vec2<i32>(wx, wy)", "vec2<i32>(x, y)", "p"};
  static const char *const fold_x[3] = {"wx", "x", "p.x"};
  for (uint32_t k = 0; k < 3u && extra->folded; k++)
    snprintf(fold[k], sizeof(fold[k]), "vec2<i32>(%s & %d, %s >> %uu)", fold_x[k], (int)WGSL_BUFFER_ROW - 1, fold_x[k],
             WGSL_BUFFER_ROW_SHIFT);
  /* The texture's own size at a level: a GOB-padded render target is
   * sampled as the smaller texture the guest describes (WGSL_TEXP_SIZE). */
  if (extra->folded)
    out_add(o, "fn t%u_size(lv: u32) -> vec2<i32> { return vec2<i32>(i32(D[%uu]), 1); }\n", i, pw + WGSL_TEXP_SIZE);
  else out_add(o,
          "fn t%u_size(lv: u32) -> vec2<i32> {\n"
          "  let s = D[%uu]; if (s == 0u) { return vec2<i32>(textureDimensions(T%u, lv)); }\n"
          "  return max(vec2<i32>(i32(s & 0xffffu) >> lv, i32(s >> 16u) >> lv), vec2<i32>(1));\n"
          "}\n",
          i, pw + WGSL_TEXP_SIZE, i);
  /* The texel at wrapped coordinates (wrapi's; negative: the border). */
  out_add(o,
          "fn t%u_raw(wx: i32, wy: i32, l: u32, lv: u32) -> vec4<u32> {\n"
          "  if (wx < 0 || wy < 0) { return vec4<u32>(D[%uu], D[%uu], D[%uu], D[%uu]); }\n"
          "  let v = textureLoad(T%u, %s, min(l, textureNumLayers(T%u) - 1u), lv);\n"
          "  return %s;\n"
          "}\n"
          "fn t%u_texel(x: i32, y: i32, l: u32, lv: u32) -> vec4<u32> {\n"
          "  let dm = t%u_size(lv); let wr = D[%uu];\n"
          "  return t%u_raw(wrapi(x, dm.x, wr & 15u), wrapi(y, dm.y, (wr >> 4u) & 15u), l, lv);\n"
          "}\n",
          i, pw + WGSL_TEXP_BORDER, pw + WGSL_TEXP_BORDER + 1u, pw + WGSL_TEXP_BORDER + 2u, pw + WGSL_TEXP_BORDER + 3u, i,
          fold[0], i, conv, i, i, pw + WGSL_TEXP_WRAP, i);
  /* Coordinates -> texel space (resolve_coords): (u, v, layer). */
  out_add(o,
          "fn t%u_coords(c: vec3<f32>, layer: f32) -> vec3<f32> {\n"
          "  let fl = D[%uu]; let dm = vec2<f32>(t%u_size(0u));\n"
          "  var s = c.x; var t = select(0.0, c.y, dm.y > 1.0);\n"
          "  let ly = scoord(layer); var l = select(floor(ly + 0.5), 0.0, ly < 0.0);\n"
          "  if ((fl & %uu) != 0u) { let cf = cubeface(c); s = cf.x; t = cf.y; l = l * 6.0 + cf.z; }\n"
          "  if ((fl & %uu) != 0u) { s = s * dm.x; t = t * dm.y; }\n"
          "  return vec3<f32>(scoord(s), scoord(t), l);\n"
          "}\n",
          i, pw + WGSL_TEXP_FLAGS, i, WGSL_TEXP_CUBE, WGSL_TEXP_SCALE | WGSL_TEXP_CUBE);
  char hw_tap[384] = "";
  /* An offset counts texels of the level sampled (the nearest one, where
   * two are blended): 2^n of level 0's. */
  if (hw && extra->offset)
    snprintf(hw_tap, sizeof(hw_tap),
             "  if (!shadow) { let dt = vec2<f32>(textureDimensions(T%u));\n"
             "    let uv = (q0.xy + vec2<f32>(off) * dt / vec2<f32>(textureDimensions(T%u, lv))) / dt;\n"
             "    o = bitcast<vec4<u32>>(textureSampleLevel(T%u, S%u, uv, l, lf)); } else\n",
             i, i, i, i);
  else if (hw)
    snprintf(hw_tap, sizeof(hw_tap),
             "  if (!shadow) { let uv = (q0.xy + vec2<f32>(off)) / vec2<f32>(textureDimensions(T%u));\n"
             "    o = bitcast<vec4<u32>>(textureSampleLevel(T%u, S%u, uv, l, lf)); } else\n",
             i, i, i);
  /* Level selection: `lod` is the instruction's (explicit, or implicit
   * from derivatives plus biases); the sampler clamps it, the texture's
   * levels bound it. One level (the reference): level 0, the magnification
   * filter, as before. Shader-side filtering picks the nearest level. */
  out_add(o,
          "fn t%u_lod(c: vec3<f32>, layer: f32) -> f32 {\n"
          "  let q = t%u_coords(c, layer).xy; let dx = dpdxFine(q); let dy = dpdyFine(q);\n"
          "  %s if (!(r > 0.0)) { return -32.0; }\n"
          "  return 0.5 * log2(r) + F(D[%uu]);\n"
          "}\n",
          i, i, lod_longest(extra), pw + WGSL_TEXP_LOD_BIAS);
  if (hw && !shadowed) {
    char uv[256];
    if (extra->offset)
      snprintf(uv, sizeof(uv),
               "  let dt = vec2<f32>(textureDimensions(T%u));\n"
               "  let uv = (q0.xy + vec2<f32>(off) * dt / vec2<f32>(textureDimensions(T%u, u32(floor(lf + 0.5))))) / dt;\n",
               i, i);
    else
      snprintf(uv, sizeof(uv), "  let uv = (q0.xy + vec2<f32>(off)) / vec2<f32>(textureDimensions(T%u));\n", i);
    out_add(o,
            "fn t%u_sample2(c: vec3<f32>, layer: f32, dref: f32, shadow: bool, off: vec2<i32>, lod: f32) -> vec4<u32> {\n"
            "  let q0 = t%u_coords(c, layer); let l = u32(q0.z);\n"
            "  let nl = textureNumLevels(T%u); var lf = 0.0;\n"
            "  if (nl > 1u) { lf = clamp(clamp(lod, F(D[%uu]), F(D[%uu])), 0.0, f32(nl - 1u)); }\n"
            "%s"
            "  return swz(bitcast<vec4<u32>>(textureSampleLevel(T%u, S%u, uv, l, lf)), D[%uu]);\n"
            "}\n",
            i, i, i, pw + WGSL_TEXP_MIN_LOD, pw + WGSL_TEXP_MAX_LOD, uv, i, i, pw + WGSL_TEXP_SWIZZLE);
  } else {
    out_add(o,
            "fn t%u_sample2(c: vec3<f32>, layer: f32, dref: f32, shadow: bool, off: vec2<i32>, lod: f32) -> vec4<u32> {\n"
            "  let fl = D[%uu]; let sw = D[%uu]; let cf = D[%uu];\n"
            "  let q0 = t%u_coords(c, layer); let l = u32(q0.z);\n"
            "  let nl = textureNumLevels(T%u); var lf = 0.0; var lv = 0u; var lin = (fl & %uu) != 0u;\n"
            "  if (nl > 1u) { let lc = clamp(lod, F(D[%uu]), F(D[%uu]));\n"
            "    lf = clamp(lc, 0.0, f32(nl - 1u)); lv = u32(floor(lf + 0.5)); if (lc > 0.0) { lin = (fl & %uu) != 0u; } }\n"
            "  var q = q0; if (lv > 0u) { q = vec3<f32>(q0.xy * vec2<f32>(t%u_size(lv)) /\n"
            "    vec2<f32>(t%u_size(0u)), q0.z); }\n"
            "  let cmp = shadow && (fl & %uu) != 0u; let dr = select(dref, clamp(dref, 0.0, 1.0), (fl & %uu) != 0u);\n"
            "  var o: vec4<u32>;\n"
            "%s"
            "  {\n"
            "    let near = !%s || !lin; let h = select(0.5, 0.0, near);\n"
            "    let x = q.x - h; let y = q.y - h; let fx = floor(x); let fy = floor(y);\n"
            "    let x0 = i32(fx) + off.x; let y0 = i32(fy) + off.y;\n"
            "    let dm = t%u_size(lv); let wr = D[%uu]; let mx = wr & 15u; let my = (wr >> 4u) & 15u;\n"
            "    let wx0 = wrapi(x0, dm.x, mx); let wy0 = wrapi(y0, dm.y, my);\n"
            "    let t00 = t%u_raw(wx0, wy0, l, lv);\n"
            "    if (near) {\n"
            "      o = t00;\n"
            "      if (cmp) { let r = select(0u, 0x3f800000u, tcmp(cf, dr, F(t00.x))); o = vec4<u32>(r, r, r, t00.w); }\n"
            "    } else {\n"
            "      let wx1 = wrapi(x0 + 1, dm.x, mx); let wy1 = wrapi(y0 + 1, dm.y, my);\n"
            "      let t10 = t%u_raw(wx1, wy0, l, lv);\n"
            "      var t01 = t%u_raw(wx0, wy1, l, lv); var t11 = t%u_raw(wx1, wy1, l, lv);\n"
            "      if (dm.y <= 1) { t01 = t00; t11 = t10; }\n"
            "      var a = bitcast<vec4<f32>>(t00); var b = bitcast<vec4<f32>>(t10);\n"
            "      var cc = bitcast<vec4<f32>>(t01); var d = bitcast<vec4<f32>>(t11);\n"
            "      if (cmp) {\n"
            "        a = vec4<f32>(select(0.0, 1.0, tcmp(cf, dr, a.x))); b = vec4<f32>(select(0.0, 1.0, tcmp(cf, dr, b.x)));\n"
            "        cc = vec4<f32>(select(0.0, 1.0, tcmp(cf, dr, cc.x))); d = vec4<f32>(select(0.0, 1.0, tcmp(cf, dr, d.x)));\n"
            "      }\n"
            "      let ax = x - fx; let ay = y - fy;\n"
            "      let top = a + (b - a) * ax; let bottom = cc + (d - cc) * ax;\n"
            "      o = bitcast<vec4<u32>>(top + (bottom - top) * ay);\n"
            "    }\n"
            "  }\n"
            "  return swz(o, sw);\n"
            "}\n",
            i, pw + WGSL_TEXP_FLAGS, pw + WGSL_TEXP_SWIZZLE, pw + WGSL_TEXP_COMPARE, i, i, WGSL_TEXP_LINEAR,
            pw + WGSL_TEXP_MIN_LOD, pw + WGSL_TEXP_MAX_LOD, WGSL_TEXP_MIN_LINEAR, i, i, WGSL_TEXP_DEPTH_COMPARE, WGSL_TEXP_DREF_CLAMP, hw_tap,
            filterable ? "true" : "false", i, pw + WGSL_TEXP_WRAP, i, i, i, i);
  }
  /* 3D textures arrive as layers (their slices): blend the two around r
   * (texture.c tex_sample's arithmetic), or take the nearest. */
  if (planar) {
    out_add(o,
            "fn t%u_sample(c: vec3<f32>, layer: f32, dref: f32, shadow: bool, off: vec2<i32>, lod: f32) -> vec4<u32> {\n"
            "  return t%u_sample2(c, layer, dref, shadow, off, lod);\n"
            "}\n",
            i, i);
  } else {
    out_add(o,
            "fn t%u_sample(c: vec3<f32>, layer: f32, dref: f32, shadow: bool, off: vec2<i32>, lod: f32) -> vec4<u32> {\n"
            "  let fl = D[%uu];\n"
            "  if ((fl & %uu) == 0u) { return t%u_sample2(c, layer, dref, shadow, off, lod); }\n"
            "  let n = i32(textureNumLayers(T%u)); let wm = (D[%uu] >> 8u) & 15u;\n"
            "  let w = scoord(select(c.z, c.z * f32(n), (fl & %uu) != 0u));\n"
            "  if ((fl & %uu) == 0u) {\n"
            "    let z = max(wrapi(i32(clamp(floor(w), -1073741824.0, 1073741824.0)), n, wm), 0);\n"
            "    return t%u_sample2(vec3<f32>(c.xy, 0.0), f32(z), dref, shadow, off, lod);\n"
            "  }\n"
            "  let z = w - 0.5; let z0f = floor(z); let az = z - z0f;\n"
            "  let zi = i32(clamp(z0f, -1073741824.0, 1073741824.0));\n"
            "  var z0 = wrapi(zi, n, wm); var z1 = wrapi(zi + 1, n, wm);\n"
            "  if (z0 < 0) { z0 = 0; } if (z1 < 0) { z1 = n - 1; }\n"
            "  let a = bitcast<vec4<f32>>(t%u_sample2(vec3<f32>(c.xy, 0.0), f32(z0), dref, shadow, off, lod));\n"
            "  let b = bitcast<vec4<f32>>(t%u_sample2(vec3<f32>(c.xy, 0.0), f32(z1), dref, shadow, off, lod));\n"
            "  return bitcast<vec4<u32>>(a + (b - a) * az);\n"
            "}\n",
            i, pw + WGSL_TEXP_FLAGS, WGSL_TEXP_3D, i, i, pw + WGSL_TEXP_WRAP, WGSL_TEXP_SCALE, WGSL_TEXP_LINEAR, i, i, i);
  }
  /* The four texels of a gather follow from the coordinate in 1/256 texel
   * steps, as in texture.c's gather_corner. */
  out_add(o,
          "fn t%u_gather(c: vec3<f32>, layer: f32, comp: u32, dref: f32, shadow: bool, off: vec2<i32>) -> vec4<u32> {\n"
          "  let fl = D[%uu]; let sw = D[%uu]; let cf = D[%uu];\n"
          "  let q = t%u_coords(c, layer); let l = u32(q.z);\n"
          "  let g = vec2<i32>(floor((floor(q.xy * 256.0 + 0.5) - 128.0) / 256.0)) + off; let x0 = g.x; let y0 = g.y;\n"
          "  let xs = vec4<i32>(x0, x0 + 1, x0 + 1, x0); let ys = vec4<i32>(y0 + 1, y0 + 1, y0, y0);\n"
          "  var o = vec4<u32>(0u);\n"
          "  for (var k = 0u; k < 4u; k = k + 1u) {\n"
          "    let tx = t%u_texel(xs[k], ys[k], l, 0u);\n"
          "    o[k] = swz(tx, sw)[comp & 3u];\n"
          "    if (shadow && (fl & %uu) != 0u) {\n"
          "      let dr = select(dref, clamp(dref, 0.0, 1.0), (fl & %uu) != 0u);\n"
          "      o[k] = select(0u, 0x3f800000u, tcmp(cf, dr, F(tx.x)));\n"
          "    }\n"
          "  }\n"
          "  return o;\n"
          "}\n",
          i, pw + WGSL_TEXP_FLAGS, pw + WGSL_TEXP_SWIZZLE, pw + WGSL_TEXP_COMPARE, i, i, WGSL_TEXP_DEPTH_COMPARE,
          WGSL_TEXP_DREF_CLAMP);
  out_add(o,
          "fn t%u_fetch(x: i32, y: i32, l: i32) -> vec4<u32> {\n"
          "  let dm = t%u_size(0u);\n"
          "  if (x < 0 || y < 0 || x >= dm.x || y >= dm.y) { return vec4<u32>(0u); }\n"
          "  let v = textureLoad(T%u, %s, min(u32(max(l, 0)), textureNumLayers(T%u) - 1u), 0);\n"
          "  return swz(%s, D[%uu]);\n"
          "}\n",
          i, i, i, fold[1], i, conv, pw + WGSL_TEXP_SWIZZLE);
  /* Of an explicit level: one past the texture's own (a mip chain this
   * renderer holds only the top of) reads the texel at the same place. */
  out_add(o,
          "fn t%u_fetchl(x: i32, y: i32, l: i32, d: u32) -> vec4<u32> {\n"
          "  let lv = min(d, textureNumLevels(T%u) - 1u); let sh = vec2<u32>(d - lv);\n"
          "  let p = vec2<i32>(x, y) << sh; let dm = t%u_size(lv);\n"
          "  if (p.x < 0 || p.y < 0 || p.x >= dm.x || p.y >= dm.y) { return vec4<u32>(0u); }\n"
          "  let v = textureLoad(T%u, %s, min(u32(max(l, 0)), textureNumLayers(T%u) - 1u), lv);\n"
          "  return swz(%s, D[%uu]);\n"
          "}\n",
          i, i, i, i, fold[2], i, conv, pw + WGSL_TEXP_SWIZZLE);
  out_add(o,
          "fn t%u_dims() -> vec4<u32> {\n"
          "  let dm = vec2<u32>(t%u_size(0u)); return vec4<u32>(dm.x, dm.y, textureNumLayers(T%u), D[%uu]);\n"
          "}\n",
          i, i, i, pw + WGSL_TEXP_LEVELS);
  emit_texture_extras(o, i, planar, extra);
}

/* A cube map the device samples (Wgsl_Program_Desc.hw_cube_mask) takes a
 * direction: finite (its squares too), and not zero, which it would divide
 * by. A NaN component reads as 0, and no direction as +x, as in cubeface. */
static const char k_cubev[] =
    "fn cubev(c: vec3<f32>) -> vec3<f32> {\n"
    "  let nan = (bitcast<vec3<u32>>(c) & vec3<u32>(0x7fffffffu)) > vec3<u32>(0x7f800000u);\n"
    "  let v = select(clamp(c, vec3<f32>(-1e18), vec3<f32>(1e18)), vec3<f32>(0.0), nan);\n"
    "  return select(v, vec3<f32>(1.0, 0.0, 0.0), all(v == vec3<f32>(0.0)));\n"
    "}\n";

static bool hw_cube(const Wgsl_Program_Desc *d, uint32_t i) {
  return ((d->hw_cube_mask & d->hw_sample_mask) >> i & 1u) && d->sample_type[i] == WGSL_SAMPLE_FLOAT;
}

/* emit_texture_helpers' for such a cube map: only what the instructions
 * wgsl_cube_use allows call. Its automatic level of detail comes from the
 * direction's derivatives, projected on the pixel's face as t_glod's are:
 * the coordinates on a face jump where a quad straddles an edge, and drew a
 * line of the smallest level there. Its faces' order and axes are WebGPU's. */
static void emit_cube_helpers(Out *o, uint32_t i, bool array, const Tex_Extra *extra) {
  const uint32_t pw = WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEX_PARAM_WORDS * i;
  out_add(o, "@group(0) @binding(%u) var T%u: texture_cube%s<f32>;\n", WGSL_TEXTURE_BINDING(i), i, array ? "_array" : "");
  out_add(o, "@group(0) @binding(%u) var S%u: sampler;\n", WGSL_SAMPLER_BINDING_BASE + i, i);
  out_add(o, "fn t%u_size(lv: u32) -> vec2<i32> { return vec2<i32>(textureDimensions(T%u, lv)); }\n", i, i);
  out_add(o,
          "fn t%u_lod(c: vec3<f32>, layer: f32) -> f32 {\n"
          "  let gx = dpdxFine(c); let gy = dpdyFine(c);\n"
          "  let a = abs(c); let m = max(a.x, max(a.y, a.z)); let p = c / m;\n"
          "  let s = sign(c) * select(select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), a.y >= a.z),\n"
          "    vec3<f32>(1.0, 0.0, 0.0), a.x >= a.y && a.x >= a.z);\n"
          "  let sc = 0.5 * f32(t%u_size(0u).x) / m;\n"
          "  let dx = (gx - p * dot(gx, s)) * sc; let dy = (gy - p * dot(gy, s)) * sc;\n"
          "  %s if (!(r > 0.0)) { return -32.0; }\n"
          "  return 0.5 * log2(r) + F(D[%uu]);\n"
          "}\n",
          i, i, lod_longest(extra), pw + WGSL_TEXP_LOD_BIAS);
  out_add(o,
          "fn t%u_sample(c: vec3<f32>, layer: f32, dref: f32, shadow: bool, off: vec2<i32>, lod: f32) -> vec4<u32> {\n"
          "  let nl = textureNumLevels(T%u); var lf = 0.0;\n"
          "  if (nl > 1u) { lf = clamp(clamp(lod, F(D[%uu]), F(D[%uu])), 0.0, f32(nl - 1u)); }\n"
          "%s"
          "  return swz(bitcast<vec4<u32>>(textureSampleLevel(T%u, S%u, cubev(c), %slf)), D[%uu]);\n"
          "}\n",
          i, i, pw + WGSL_TEXP_MIN_LOD, pw + WGSL_TEXP_MAX_LOD,
          array ? "  let ly = scoord(layer); let l = u32(select(floor(ly + 0.5), 0.0, ly < 0.0));\n" : "", i, i,
          array ? "l, " : "", pw + WGSL_TEXP_SWIZZLE);
  /* The layers a query counts are faces. */
  char layers[48] = "6u";
  if (array) snprintf(layers, sizeof(layers), "6u * textureNumLayers(T%u)", i);
  out_add(o, "fn t%u_dims() -> vec4<u32> {\n  let dm = vec2<u32>(t%u_size(0u)); return vec4<u32>(dm.x, dm.y, %s, D[%uu]);\n}\n", i,
          i, layers, pw + WGSL_TEXP_LEVELS);
  emit_texture_extras(o, i, true, extra);
}

/* The helpers of Tex_Extra. */
static void emit_texture_extras(Out *o, uint32_t i, bool planar, const Tex_Extra *extra) {
  const uint32_t pw = WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEX_PARAM_WORDS * i;
  /* tex_gather_offsets: four texels, each the footprint's first moved by
   * its own (x, y) bytes - `oa` holds the first two pairs, `ob` the rest. */
  if (extra->gather_offsets)
    out_add(o,
            "fn t%u_gathero(c: vec3<f32>, layer: f32, comp: u32, dref: f32, shadow: bool, oa: u32, ob: u32) -> vec4<u32> {\n"
            "  let fl = D[%uu]; let sw = D[%uu]; let cf = D[%uu];\n"
            "  let q = t%u_coords(c, layer); let l = u32(q.z);\n"
            "  let g = vec2<i32>(floor((floor(q.xy * 256.0 + 0.5) - 128.0) / 256.0));\n"
            "  let dr = select(dref, clamp(dref, 0.0, 1.0), (fl & %uu) != 0u);\n"
            "  var o = vec4<u32>(0u);\n"
            "  for (var k = 0u; k < 4u; k = k + 1u) {\n"
            "    let xy = select(oa, ob, k >= 2u) >> ((k & 1u) * 16u);\n"
            "    let tx = t%u_texel(g.x + (i32(xy << 24u) >> 24u), g.y + (i32(xy << 16u) >> 24u), l, 0u);\n"
            "    o[k] = swz(tx, sw)[comp & 3u];\n"
            "    if (shadow && (fl & %uu) != 0u) { o[k] = select(0u, 0x3f800000u, tcmp(cf, dr, F(tx.x))); }\n"
            "  }\n"
            "  return o;\n"
            "}\n",
            i, pw + WGSL_TEXP_FLAGS, pw + WGSL_TEXP_SWIZZLE, pw + WGSL_TEXP_COMPARE, i, WGSL_TEXP_DREF_CLAMP, i,
            WGSL_TEXP_DEPTH_COMPARE);
  /* The level explicit gradients ask for, as t_lod's from derivatives. A
   * cube's are of its direction: on the face, d(c / m) with m the major
   * axis' length (its own component drops out), in [-1, 1]. */
  if (extra->grad)
    out_add(o,
            "fn t%u_glod(c: vec3<f32>, gx: vec3<f32>, gy: vec3<f32>) -> f32 {\n"
            "  let fl = D[%uu]; var dx = gx; var dy = gy; var sc = vec3<f32>(1.0);\n"
            "  if ((fl & %uu) != 0u) { sc = vec3<f32>(vec2<f32>(t%u_size(0u)), 0.0); }\n"
            "  if ((fl & %uu) != 0u) {\n"
            "    let a = abs(c); let m = max(a.x, max(a.y, a.z)); let p = c / m;\n"
            "    let s = sign(c) * select(select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), a.y >= a.z),\n"
            "      vec3<f32>(1.0, 0.0, 0.0), a.x >= a.y && a.x >= a.z);\n"
            "    dx = (gx - p * dot(gx, s)) / m; dy = (gy - p * dot(gy, s)) / m; sc = vec3<f32>(0.5 * sc.x);\n"
            "  }\n"
            "  dx = dx * sc; dy = dy * sc;\n"
            "  let r = max(dot(dx, dx), dot(dy, dy)); if (!(r > 0.0)) { return -32.0; }\n"
            "  return 0.5 * log2(r) + F(D[%uu]);\n"
            "}\n",
            i, pw + WGSL_TEXP_FLAGS, WGSL_TEXP_SCALE | WGSL_TEXP_CUBE, i, WGSL_TEXP_CUBE, pw + WGSL_TEXP_LOD_BIAS);
  /* tex_query_dims: from level 0's size, as the GPU texture may lack the level. */
  if (extra->dims_level) {
    out_add(o, "fn t%u_dimsl(lv: u32) -> vec4<u32> {\n  let d = t%u_dims(); let s = min(lv, 15u); var z = d.z;\n", i, i);
    if (!planar) out_add(o, "  if ((D[%uu] & %uu) != 0u) { z = max(z >> s, 1u); }\n", pw + WGSL_TEXP_FLAGS, WGSL_TEXP_3D);
    out_add(o, "  return vec4<u32>(max(d.xy >> vec2<u32>(s), vec2<u32>(1u)), z, d.w);\n}\n");
  }
}

/* ---- textures ----------------------------------------------------- */

/* The texture instruction at `pc`'s binding, or WGSL_NO_BINDING. */
static uint32_t texture_binding(Tr *t, uint32_t pc) {
  const uint32_t b = t->d->binding_of[pc];
  if (b == WGSL_NO_BINDING || b >= t->d->texture_count || b >= WGSL_MAX_TEXTURES) return WGSL_NO_BINDING;
  t->textures_used |= 1u << b;
  if (hw_cube(t->d, b)) { /* the descriptor's promise: nothing texture_cube has no function for */
    const Wgsl_Cube_Use use = wgsl_cube_use(&t->p->insns[pc]);
    if (use == WGSL_CUBE_NONE || (use == WGSL_CUBE_ARRAY && !((t->d->cube_array_mask >> b) & 1u)))
      fail(t, "%s of a hardware cube map", sm_op_name((Sm_Op)t->p->insns[pc].op));
  }
  return b;
}

/* tex_args: the packed TEXS/TLDS arguments, as expressions. */
static void tex_args(Tr *t, uint64_t w, uint32_t n, Ex args[8]) {
  const uint32_t a = REG_A(w), b = REG_B(w);
  uint32_t in_a, in_b;
  if (n <= 1u) {
    in_a = n;
    in_b = 0;
  } else if (n == 2u) {
    in_a = 1;
    in_b = 1;
  } else {
    in_a = 2;
    in_b = n - 2u;
  }
  for (uint32_t i = 0; i < 8u; i++) args[i] = ex("0u");
  for (uint32_t i = 0; i < in_a; i++) args[i] = a == SM_RZ ? ex("0u") : reg(t, a + i);
  for (uint32_t i = 0; i < in_b; i++) args[in_a + i] = b == SM_RZ ? ex("0u") : reg(t, b + i);
}

static void tex_args_vec(Tr *t, uint64_t w, uint32_t n, uint32_t in_a, Ex args[8], uint32_t b_skip) {
  const uint32_t a = REG_A(w), b = REG_B(w);
  for (uint32_t i = 0; i < 8u; i++) args[i] = ex("0u");
  for (uint32_t i = 0; i < n && i < 8u; i++) {
    const uint32_t base = i < in_a ? a : b;
    const uint32_t k = i < in_a ? i : i - in_a + b_skip;
    args[i] = base == SM_RZ ? ex("0u") : reg(t, base + k);
  }
}

static uint32_t scalar_components(uint32_t code, bool dual, uint32_t out[4]) {
  static const uint8_t single[8][2] = {{1, 0}, {1, 1}, {1, 2}, {1, 3}, {2, 0}, {2, 0}, {2, 1}, {2, 2}};
  static const uint8_t single_second[8] = {0, 0, 0, 0, 1, 3, 3, 3};
  static const uint8_t dual_list[5][4] = {{0, 1, 2, 0}, {0, 1, 3, 0}, {0, 2, 3, 0}, {1, 2, 3, 0}, {0, 1, 2, 3}};
  static const uint8_t dual_count[5] = {3, 3, 3, 3, 4};
  if (!dual) {
    out[0] = single[code & 7u][1];
    if (single[code & 7u][0] == 2u) {
      out[1] = single_second[code & 7u];
      return 2;
    }
    return 1;
  }
  if (code > 4u) code = 4u;
  for (uint32_t i = 0; i < dual_count[code]; i++) out[i] = dual_list[code][i];
  return dual_count[code];
}

/* write_scalar_results from the vec4<u32> `tx` (`half`: packed halves,
 * write_scalar_results_half). */
static void write_scalar(Tr *t, uint64_t w, const uint32_t *comps, uint32_t count, bool half) {
  const uint32_t d0 = REG_D(w), d1 = BITS(w, 28, 8);
  if (half) {
    for (uint32_t i = 0; i < count; i += 2u) {
      const uint32_t base = i < 2u ? d0 : d1;
      if (base == SM_RZ) continue;
      if (i + 1u < count)
        EMIT("%s = f2h(F(tx[%u])) | (f2h(F(tx[%u])) << 16u); ", reg_dst(t, base).s, comps[i], comps[i + 1u]);
      else
        EMIT("%s = f2h(F(tx[%u])); ", reg_dst(t, base).s, comps[i]);
    }
    return;
  }
  for (uint32_t i = 0; i < count; i++) {
    const uint32_t base = i < 2u ? d0 : d1;
    if (base == SM_RZ) continue;
    const uint32_t r = (base + (i & 1u)) & 0xffu;
    if (r == SM_RZ) continue;
    EMIT("%s = tx[%u]; ", reg_dst(t, r).s, comps[i]);
  }
}

static const char k_unbound[] = "vec4<u32>(0u, 0u, 0u, 0x3f800000u)";

/* A sample's level of detail: LZ (level 0), LL (explicit), automatic or
 * LB (automatic + bias) - automatic only where derivatives are defined
 * (Tr.uniform_flow), else level 0 as the reference. Structured branches
 * (Sc) count: a quad whose lanes take the same path computes its
 * derivatives as the hardware does; in the dispatch loop the lanes of a
 * quad run different blocks in each round. */
typedef enum Lod_Mode { LOD_ZERO, LOD_EXPLICIT, LOD_AUTO, LOD_BIAS } Lod_Mode;

/* Whether derivatives are defined where the next instruction goes. */
static bool has_derivatives(const Tr *t) {
  return !t->vertex && !t->compute && (t->uniform_flow || t->structured) && !t->guarded;
}

/* Whether lanes of a quad may have parted before the next instruction of a
 * structured pixel program: inside a branch's arm or a loop, or after an
 * arm that ends the program. */
static bool quad_may_part(const Tr *t);

/* Before an automatic level. The lane number is one more fragment input,
 * which WebGPU counts with the varyings: a program that has them all keeps
 * the plain derivatives. */
static void need_quad_live(Tr *t) {
  const Wgsl_Program_Desc *d = t->d;
  const uint32_t inputs = d->varying_count + (d->clip_varyings ? WGSL_CLIP_VECTORS(d->clip_planes) : 0u);
  if (d->subgroups && inputs < WGSL_MAX_VARYINGS && quad_may_part(t)) t->quad_live = true;
}

static Ex lod_expr(Tr *t, uint32_t b, Lod_Mode mode, Ex value, Ex c, Ex layer) {
  if (mode == LOD_EXPLICIT) return ex("F(%s)", value.s);
  if (t->vertex || t->compute) /* no derivatives: level 0 */
    return mode == LOD_BIAS ? ex("F(%s)", value.s) : ex("0.0");
  if (mode == LOD_ZERO || !has_derivatives(t)) return ex("0.0");
  need_quad_live(t);
  if (mode == LOD_BIAS) return ex("(t%u_lod(%s, %s) + F(%s))", b, c.s, layer.s, value.s);
  return ex("t%u_lod(%s, %s)", b, c.s, layer.s);
}

static void emit_texs(Tr *t, const Sm_Insn *in, uint32_t pc) {
  const uint64_t w = in->raw;
  const uint32_t target = BITS(w, 53, 4), b = texture_binding(t, pc);
  uint32_t comps[4];
  const uint32_t n = scalar_components(BITS(w, 50, 3), BITS(w, 28, 8) != SM_RZ, comps);
  Ex a[8];
  Ex x = ex("0.0"), y = ex("0.0"), z = ex("0.0"), layer = ex("0.0"), dref = ex("0.0"), lod = ex("0u");
  bool shadow = false;
  /* TEXS targets: 0 1D LZ, 1 2D, 2 2D LZ, 3 2D LL, 4 2D DC, 5 2D LL DC,
   * 6 2D LZ DC, 7 2D array, 8 2D array LZ, 9 2D array LZ DC, 10 3D,
   * 11 3D LZ, 12 cube, 13 cube LL. */
  Lod_Mode mode = LOD_ZERO;
  switch (target) {
  case 0: tex_args(t, w, 1, a); x = fl(a[0]); break;
  case 1: case 2: tex_args(t, w, 2, a); x = fl(a[0]); y = fl(a[1]); mode = target == 1u ? LOD_AUTO : LOD_ZERO; break;
  case 3: tex_args(t, w, 3, a); x = fl(a[0]); y = fl(a[1]); lod = a[2]; mode = LOD_EXPLICIT; break;
  case 4: tex_args(t, w, 3, a); x = fl(a[0]); y = fl(a[1]); dref = fl(a[2]); shadow = true; mode = LOD_AUTO; break;
  case 5: tex_args(t, w, 4, a); x = fl(a[0]); y = fl(a[1]); lod = a[2]; dref = fl(a[3]); shadow = true; mode = LOD_EXPLICIT;
    break;
  case 6: tex_args(t, w, 3, a); x = fl(a[0]); y = fl(a[1]); dref = fl(a[2]); shadow = true; break;
  case 7: case 8: tex_args(t, w, 3, a); layer = ex("f32(%s)", a[0].s); x = fl(a[1]); y = fl(a[2]);
    mode = target == 7u ? LOD_AUTO : LOD_ZERO; break;
  case 9: tex_args(t, w, 4, a); layer = ex("f32(%s)", a[0].s); x = fl(a[1]); y = fl(a[2]); dref = fl(a[3]); shadow = true;
    break;
  case 10: case 11: case 12: tex_args(t, w, 3, a); x = fl(a[0]); y = fl(a[1]); z = fl(a[2]);
    /* A cube map filtered in the shader stays at level 0: its level comes
     * from coordinates on a face, which jump at the edges. */
    if (target == SM_TEXS_CUBE && b != WGSL_NO_BINDING && hw_cube(t->d, b)) mode = LOD_AUTO;
    break;
  case 13: tex_args(t, w, 4, a); x = fl(a[0]); y = fl(a[1]); z = fl(a[2]); lod = a[3]; mode = LOD_EXPLICIT; break;
  default: break;
  }
  if (b == WGSL_NO_BINDING) {
    EMIT("let tx = %s; ", k_unbound);
  } else {
    EMIT("let tc = vec3<f32>(%s, %s, %s); let tl = %s; ", x.s, y.s, z.s, layer.s);
    const Ex l = lod_expr(t, b, mode, lod, ex("tc"), ex("tl"));
    if (shadow) t->textures_shadow |= 1u << b;
    EMIT("let tx = t%u_sample(tc, tl, %s, %s, vec2<i32>(0), %s); ", b, dref.s, shadow ? "true" : "false", l.s);
  }
  write_scalar(t, w, comps, n, !BIT(w, SM_TEXS_F32_BIT));
}

/* Mip levels of a texture never go past this (16384 texels: level 14). */
#define FETCH_LEVEL_MAX 14

/* One axis of a packed texel offset (AOFFI): signed nibbles, x lowest. */
static Ex packed_offset(Ex reg, uint32_t axis) { return ex("(i32(%s << %uu) >> 28u)", reg.s, 28u - 4u * axis); }

/* TLD4's offset mode; its offsets are signed bytes. */
#define TLD4_OFFSET_NONE 0u
#define TLD4_OFFSET_AOFFI 1u
#define TLD4_OFFSET_PTP 2u

/* An integer texel read (TLD, TLDS): `level` is empty for level 0. */
static void emit_fetch(Tr *t, uint32_t b, Ex x, Ex y, Ex layer, const Ex *level) {
  if (!level) EMIT("let tx = t%u_fetch(%s, %s, %s); ", b, x.s, y.s, layer.s);
  else EMIT("let tx = t%u_fetchl(%s, %s, %s, u32(clamp(i32(%s), 0, %d))); ", b, x.s, y.s, layer.s, level->s, FETCH_LEVEL_MAX);
}

static void emit_tlds(Tr *t, const Sm_Insn *in, uint32_t pc) {
  const uint64_t w = in->raw;
  const uint32_t target = BITS(w, 53, 4), b = texture_binding(t, pc);
  uint32_t comps[4];
  const uint32_t n = scalar_components(BITS(w, 50, 3), BITS(w, 28, 8) != SM_RZ, comps);
  Ex a[8];
  Ex x = ex("0"), y = ex("0"), layer = ex("0"), level;
  bool has_level = false;
  switch (target) {
  case 0: tex_args(t, w, 1, a); x = ex("i32(%s)", a[0].s); break;
  case 1: tex_args(t, w, 2, a); x = ex("i32(%s)", a[0].s); level = a[1]; has_level = true; break;
  case 2: tex_args(t, w, 2, a); x = ex("i32(%s)", a[0].s); y = ex("i32(%s)", a[1].s); break;
  case 4: case 5: case 6: case 12:
    tex_args(t, w, target == 12u ? 4u : 3u, a);
    x = ex("i32(%s)", a[0].s);
    y = ex("i32(%s)", a[1].s);
    if (target == 5u || target == 12u) {
      level = a[2];
      has_level = true;
    }
    if (target == 4u || target == 12u) { /* AOFFI */
      const Ex off = a[target == 12u ? 3u : 2u];
      x = ex("%s + %s", x.s, packed_offset(off, 0).s);
      y = ex("%s + %s", y.s, packed_offset(off, 1).s);
    }
    break;
  case 7: /* 3D: the slices are layers */
    tex_args(t, w, 3, a);
    x = ex("i32(%s)", a[0].s);
    y = ex("i32(%s)", a[1].s);
    layer = ex("i32(%s)", a[2].s);
    break;
  case 8: /* the layer alone in Ra, unlike TEXS: x and y in Rb.. */
    tex_args_vec(t, w, 3, 1, a, 0);
    layer = ex("i32(f32(%s))", a[0].s);
    x = ex("i32(%s)", a[1].s);
    y = ex("i32(%s)", a[2].s);
    break;
  default: break;
  }
  if (b == WGSL_NO_BINDING) EMIT("let tx = %s; ", k_unbound);
  else emit_fetch(t, b, x, y, layer, has_level ? &level : NULL);
  write_scalar(t, w, comps, n, !BIT(w, SM_TEXS_F32_BIT));
}

static void emit_tld4s(Tr *t, const Sm_Insn *in, uint32_t pc) {
  const uint64_t w = in->raw;
  const uint32_t b = texture_binding(t, pc);
  const bool has_offset = BIT(w, 51) != 0, shadow = BIT(w, 50) != 0;
  const uint32_t n = 2u + (has_offset ? 1u : 0u) + (shadow ? 1u : 0u);
  Ex a[8];
  tex_args(t, w, n, a);
  uint32_t k = 2;
  Ex off = ex("vec2<i32>(0)"), dref = ex("0.0");
  if (has_offset) {
    off = ex("vec2<i32>(i32(%s << 26u) >> 26u, i32(%s << 18u) >> 26u)", a[k].s, a[k].s);
    k++;
  }
  if (shadow) dref = fl(a[k]);
  if (b == WGSL_NO_BINDING) EMIT("let tx = %s; ", k_unbound);
  else
    EMIT("let tx = t%u_gather(vec3<f32>(F(%s), F(%s), 0.0), 0.0, %uu, %s, %s, %s); ", b, a[0].s, a[1].s, BITS(w, 52, 2),
         dref.s, shadow ? "true" : "false", off.s);
  static const uint32_t all[4] = {0, 1, 2, 3};
  write_scalar(t, w, all, 4, false);
}

/* TMML (textureQueryLod): the level an automatic sample would take, 8.8
 * fixed point in the low halves - x as computed (signed), y clamped by
 * the sampler and to the texture's levels. */
static void emit_tmml(Tr *t, uint64_t w, uint32_t b, uint32_t dims, bool array) {
  const uint32_t pw = WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEX_PARAM_WORDS * b, first = array ? 1u : 0u;
  Ex a[8];
  tex_args_vec(t, w, first + dims, first + dims, a, 0u);
  need_quad_live(t);
  EMIT("let lr = t%u_lod(vec3<f32>(F(%s), F(%s), F(%s)), 0.0); ", b, a[first].s, a[first + 1u].s, a[first + 2u].s);
  EMIT("let la = clamp(clamp(lr, F(D[%uu]), F(D[%uu])), 0.0, f32(D[%uu]) - 1.0); ", pw + WGSL_TEXP_MIN_LOD,
       pw + WGSL_TEXP_MAX_LOD, pw + WGSL_TEXP_LEVELS);
  EMIT("let tx = vec4<u32>(bitcast<u32>(i32(clamp(lr, -128.0, 127.0) * 256.0)) & 0xffffu, u32(la * 256.0), 0u, 0u); ");
}

/* TXD (textureGrad): Ra.. the coordinates, then the array index (low half)
 * and the offset's nibbles (high half) in one register; Rb.. (d/dx, d/dy)
 * per axis. A 3D texture has level 0 alone (`dim` 2). */
#define TXD_OFFSET_SHIFT 16u
#define TEX_DIM_3D 2u
static void emit_txd(Tr *t, uint64_t w, uint32_t b, uint32_t dim, bool array, bool offset, bool bindless) {
  const uint32_t dims = dim == 3u ? 3u : dim + 1u, first = bindless ? 1u : 0u;
  Ex a[8], g[8];
  const uint32_t n = first + dims + (array || offset ? 1u : 0u);
  tex_args_vec(t, w, n, n, a, 0u);
  const Ex packed = a[first + dims];
  Ex c[3] = {ex("0u"), ex("0u"), ex("0u")};
  for (uint32_t i = 0; i < dims; i++) c[i] = a[first + i];
  const Ex layer = array ? ex("f32(%s & 0xffffu)", packed.s) : ex("0.0");
  EMIT("let tc = vec3<f32>(F(%s), F(%s), F(%s)); let tl = %s; ", c[0].s, c[1].s, c[2].s, layer.s);
  Ex lod = ex("0.0"), off = ex("vec2<i32>(0)");
  if (dim != TEX_DIM_3D) {
    t->textures_grad |= 1u << b;
    tex_args_vec(t, w, 2u * dims, 0u, g, 0u);
    EMIT("let gx = vec3<f32>(F(%s), F(%s), F(%s)); let gy = vec3<f32>(F(%s), F(%s), F(%s)); ", g[0].s, g[2].s, g[4].s, g[1].s,
         g[3].s, g[5].s);
    lod = ex("t%u_glod(tc, gx, gy)", b);
  }
  if (offset) {
    off = ex("vec2<i32>(i32(%s << %uu) >> 28u, i32(%s << %uu) >> 28u)", packed.s, 28u - TXD_OFFSET_SHIFT, packed.s,
             24u - TXD_OFFSET_SHIFT);
    if (dim != TEX_DIM_3D) t->textures_offset |= 1u << b;
  }
  EMIT("let tx = t%u_sample(tc, tl, 0.0, false, %s, %s); ", b, off.s, lod.s);
}

static void emit_tex_vector(Tr *t, const Sm_Insn *in, uint32_t pc) {
  const uint64_t w = in->raw;
  const uint32_t mask = BITS(w, 31, 4);
  const uint32_t dim = BITS(w, 29, 2);
  const uint32_t dims = dim == 3u ? 3u : dim + 1u;
  const bool array = BIT(w, 28) != 0;
  const bool bindless = sm_is_bindless_texture_op(in->op); /* the handle comes first: Rb's, TXD.B's and TXQ.B's Ra */
  enum { K_SAMPLE, K_GRAD, K_FETCH, K_GATHER, K_DIMS, K_LOD, K_ZERO } kind;
  bool lod = false, bias = false, offset = false, dc = false, ms = false, lod_zero = false;
  uint32_t gather_comp = 0, tld4_offset = TLD4_OFFSET_NONE;
  switch (in->op) {
  case SM_OP_TEX: {
    const uint32_t lodm = BITS(w, 55, 2);
    kind = K_SAMPLE;
    lod = lodm == 3u;
    bias = lodm == 2u;
    lod_zero = lodm == 1u;
    offset = BIT(w, 54) != 0;
    dc = BIT(w, 50) != 0;
    break;
  }
  case SM_OP_TEX_B: {
    const uint32_t lodm = BITS(w, 37, 2);
    kind = K_SAMPLE;
    lod = lodm == 3u;
    bias = lodm == 2u;
    lod_zero = lodm == 1u;
    offset = BIT(w, 36) != 0;
    dc = BIT(w, 50) != 0;
    break;
  }
  case SM_OP_TLD:
  case SM_OP_TLD_B:
    kind = K_FETCH;
    lod = BIT(w, 55) != 0;
    ms = BIT(w, 50) != 0;
    offset = BIT(w, 35) != 0;
    break;
  case SM_OP_TLD4:
  case SM_OP_TLD4_B:
    kind = K_GATHER;
    gather_comp = bindless ? BITS(w, 38, 2) : BITS(w, 56, 2);
    tld4_offset = bindless ? BITS(w, 36, 2) : BITS(w, 54, 2);
    dc = BIT(w, 50) != 0;
    break;
  case SM_OP_TXD:
  case SM_OP_TXD_B:
    kind = K_GRAD;
    offset = BIT(w, 35) != 0;
    break;
  case SM_OP_TXQ:
  case SM_OP_TXQ_B: kind = BITS(w, 22, 6) == 1u ? K_DIMS : K_ZERO; break;
  default: kind = has_derivatives(t) ? K_LOD : K_ZERO; break; /* TMML: 0 without them, as the reference */
  }
  const uint32_t b = kind == K_ZERO ? WGSL_NO_BINDING : texture_binding(t, pc);
  if (kind == K_ZERO) {
    EMIT("let tx = vec4<u32>(0u); ");
  } else if (b == WGSL_NO_BINDING) {
    EMIT("let tx = %s; ", kind == K_LOD ? "vec4<u32>(0u)" : k_unbound);
  } else if (kind == K_DIMS) {
    const uint32_t level = REG_A(w) == SM_RZ ? SM_RZ : (REG_A(w) + (bindless ? 1u : 0u)) & 0xffu;
    if (level == SM_RZ) {
      EMIT("let tx = t%u_dims(); ", b);
    } else {
      t->textures_dims_level |= 1u << b;
      EMIT("let tx = t%u_dimsl(%s); ", b, reg(t, level).s);
    }
  } else if (kind == K_LOD) {
    emit_tmml(t, w, b, dims, array);
  } else if (kind == K_GRAD) {
    emit_txd(t, w, b, dim, array, offset, bindless);
  } else {
    const uint32_t in_a = (array ? 1u : 0u) + dims;
    uint32_t n = in_a + ((lod || bias) ? 1u : 0u) + (offset ? 1u : 0u) + tld4_offset + (ms ? 1u : 0u) + (dc ? 1u : 0u);
    Ex a[8];
    tex_args_vec(t, w, n, in_a, a, bindless ? 1u : 0u);
    uint32_t k = 0;
    Ex layer = ex("0u");
    if (array) layer = ex("(%s & 0xffffu)", a[k++].s);
    Ex c[3] = {ex("0u"), ex("0u"), ex("0u")};
    for (uint32_t i = 0; i < dims; i++) c[i] = a[k++];
    Ex lod_value = ex("0u");
    if (lod || bias) lod_value = a[k++];
    Ex off = ex("vec2<i32>(0)"), off_reg = ex("0u");
    if (offset) {
      off_reg = a[k];
      off = ex("vec2<i32>(i32(%s << 28u) >> 28u, i32(%s << 24u) >> 28u)", a[k].s, a[k].s);
      k++;
    }
    Ex pairs[2] = {ex("0u"), ex("0u")}; /* PTP's */
    if (tld4_offset == TLD4_OFFSET_AOFFI) {
      off = ex("vec2<i32>(i32(%s << 24u) >> 24u, i32(%s << 16u) >> 24u)", a[k].s, a[k].s);
      k++;
    } else if (tld4_offset == TLD4_OFFSET_PTP) {
      pairs[0] = a[k++];
      pairs[1] = a[k++];
    }
    if (ms) k++;
    Ex dref = ex("0.0");
    if (dc) dref = fl(a[k]);
    if (kind == K_FETCH) {
      Ex x = ex("i32(%s)", c[0].s), y = ex("i32(%s)", dims > 1u ? c[1].s : "0u");
      Ex slice = dims == 3u ? ex("i32(%s)", c[2].s) : ex("i32(f32(%s))", layer.s); /* 3D: the slices are layers */
      if (offset) {
        x = ex("%s + %s", x.s, packed_offset(off_reg, 0).s);
        if (dims > 1u) y = ex("%s + %s", y.s, packed_offset(off_reg, 1).s);
        if (dims == 3u) slice = ex("%s + %s", slice.s, packed_offset(off_reg, 2).s);
      }
      emit_fetch(t, b, x, y, slice, lod ? &lod_value : NULL);
    } else if (kind == K_GATHER && tld4_offset == TLD4_OFFSET_PTP) {
      t->textures_gather_offsets |= 1u << b;
      EMIT("let tx = t%u_gathero(vec3<f32>(F(%s), F(%s), F(%s)), f32(%s), %uu, %s, %s, %s, %s); ", b, c[0].s, c[1].s,
           c[2].s, layer.s, gather_comp, dref.s, dc ? "true" : "false", pairs[0].s, pairs[1].s);
    } else if (kind == K_GATHER) {
      EMIT("let tx = t%u_gather(vec3<f32>(F(%s), F(%s), F(%s)), f32(%s), %uu, %s, %s, %s); ", b, c[0].s, c[1].s, c[2].s,
           layer.s, gather_comp, dref.s, dc ? "true" : "false", off.s);
    } else {
      EMIT("let tc = vec3<f32>(F(%s), F(%s), F(%s)); let tl = f32(%s); ", c[0].s, c[1].s, c[2].s, layer.s);
      const Lod_Mode mode = lod ? LOD_EXPLICIT : bias ? LOD_BIAS : lod_zero ? LOD_ZERO : LOD_AUTO;
      const Ex l = lod_expr(t, b, mode, lod_value, ex("tc"), ex("tl"));
      if (dc) t->textures_shadow |= 1u << b;
      if (offset && strcmp(l.s, "0.0") != 0) t->textures_offset |= 1u << b;
      EMIT("let tx = t%u_sample(tc, tl, %s, %s, %s, %s); ", b, dref.s, dc ? "true" : "false", off.s, l.s);
    }
  }
  uint32_t d = REG_D(w);
  for (uint32_t c = 0; c < 4; c++) {
    if (!(mask & (1u << c))) continue;
    if (d != SM_RZ) {
      EMIT("%s = tx[%u]; ", reg_dst(t, d).s, c);
      d = (d + 1u) & 0xffu;
    }
  }
}

/* ---- attributes (IPA) --------------------------------------------- */

/* The u32 value of input attribute `addr` (a constant address). */
static Ex attribute(Tr *t, uint32_t addr) {
  switch (addr) {
  case SM_ATTR_POSITION: return ex("U(fin.pos.x)");
  case SM_ATTR_POSITION + 4u: return ex("U(fy)");
  case SM_ATTR_POSITION + 8u: return ex("U(fin.pos.z)");
  case SM_ATTR_POSITION + 12u: return ex("U(fin.pos.w)");
  case SM_ATTR_FRONT_FACING: return ex("select(0u, 0xffffffffu, ff)");
  case SM_ATTR_LAYER: return ex("D[%uu]", WGSL_DRAW_LAYER);
  case SM_ATTR_POINT_COORD:
  case SM_ATTR_POINT_COORD + 4u: {
    /* As the interpreter's input: divided by w where the program multiplies. */
    const uint32_t c = (addr - SM_ATTR_POINT_COORD) / 4u;
    if (!t->d->point_coord) return ex("0u");
    if (t->d->point_coord == WGSL_POINT_COORD_CENTRE)
      return ex(t->p->point_coord_multiplied ? "U(0.5 * fin.pos.w)" : "0x3f000000u");
    return ex("U(fin.v%u[%u] * fin.pos.w)", t->d->point_coord - 1u, c);
  }
  default: break;
  }
  if (addr >= SM_ATTR_GENERIC && addr < SM_ATTR_GENERIC + 16u * SM_ATTR_GENERIC_COUNT) {
    const uint32_t v = (addr - SM_ATTR_GENERIC) / 16u, c = (addr / 4u) & 3u;
    const uint32_t loc = t->d->varying_location[v];
    if (loc == 0xffu || loc >= t->d->varying_count) return ex("0u");
    if ((t->d->flat_mask >> loc) & 1u) return ex("fin.v%u[%u]", loc, c);
    return ex("U(fin.v%u[%u] * fin.pos.w)", loc, c);
  }
  return ex("0u");
}

static void emit_ipa(Tr *t, const Sm_Insn *in) {
  const uint64_t w = in->raw;
  const uint32_t addr0 = BITS(w, 28, 10);
  const bool indexed = BIT(w, 38) != 0, multiply = BITS(w, 54, 2) == 1u, sat = BIT(w, 51) != 0;
  const Ex d = reg_dst(t, REG_D(w));
  /* Integer inputs, read as they are (the layer's bits would be a denormal float). */
  if (!indexed && (addr0 == SM_ATTR_FRONT_FACING || addr0 == SM_ATTR_LAYER)) {
    EMIT("%s = %s; ", d.s, attribute(t, addr0).s);
    return;
  }
  EMIT("{ ");
  if (indexed) {
    /* Every attribute the program could address. */
    const Ex idx = reg(t, REG_A(w));
    EMIT("let ia = %uu + %s; var av = 0u; switch (ia) { ", addr0, idx.s);
    for (uint32_t a = SM_ATTR_POSITION; a < SM_ATTR_POSITION + 16u; a += 4u) EMIT("case %uu: { av = %s; } ", a, attribute(t, a).s);
    for (uint32_t v = 0; v < SM_ATTR_GENERIC_COUNT; v++) {
      if (t->d->varying_location[v] == 0xffu) continue;
      for (uint32_t c = 0; c < 4u; c++) {
        const uint32_t a = SM_ATTR_GENERIC + 16u * v + 4u * c;
        EMIT("case %uu: { av = %s; } ", a, attribute(t, a).s);
      }
    }
    EMIT("case %uu: { av = %s; } ", SM_ATTR_LAYER, attribute(t, SM_ATTR_LAYER).s);
    EMIT("case %uu: { av = %s; } default: { } } ", SM_ATTR_FRONT_FACING, attribute(t, SM_ATTR_FRONT_FACING).s);
    EMIT("var f = F(av); ");
  } else {
    EMIT("var f = F(%s); ", attribute(t, addr0).s);
  }
  if (multiply) EMIT("f = f * F(%s); ", reg(t, REG_B(w)).s);
  if (sat) EMIT("f = sat(f); ");
  if (indexed) EMIT("%s = select(U(f), av, ia == %uu || ia == %uu); } ", d.s, SM_ATTR_FRONT_FACING, SM_ATTR_LAYER);
  else EMIT("%s = U(f); } ", d.s);
}

/* ---- vertex attributes (ALD / AST) --------------------------------- */

/* As the interpreter: inputs and outputs are 256-word attribute arrays
 * (ain / aout), addressed by (base + index register) / 4; ALD of the vertex
 * or instance id address reads those ids. */
static void emit_ald(Tr *t, const Sm_Insn *in) {
  const uint64_t w = in->raw;
  const uint32_t count = BITS(w, 47, 2) + 1u, d = REG_D(w);
  const bool out = BIT(w, 32) != 0;
  if (d == SM_RZ) return;
  if (REG_A(w) == SM_RZ) {
    /* A constant address (most ALDs): the word, or the id, chosen here
     * rather than at run time (shorter WGSL; Apple's compiler time grows
     * with size, though this saves only ~1% on TOTK's largest programs). */
    for (uint32_t i = 0; i < count; i++) {
      const uint32_t r = (d + i) & 0xffu, a = BITS(w, 20, 10) + 4u * i;
      if (r == SM_RZ) continue;
      if (!out && a == SM_ATTR_VERTEX_ID) EMIT("%s = vid; ", reg_dst(t, r).s);
      else if (!out && a == SM_ATTR_INSTANCE_ID) EMIT("%s = iid; ", reg_dst(t, r).s);
      else EMIT("%s = %s[%uu]; ", reg_dst(t, r).s, out ? "aout" : "ain", (a >> 2u) & (SM_ATTRIBUTE_WORDS - 1u));
    }
    return;
  }
  EMIT("{ let ab = %uu + %s; ", BITS(w, 20, 10), reg(t, REG_A(w)).s);
  for (uint32_t i = 0; i < count; i++) {
    const uint32_t r = (d + i) & 0xffu;
    if (r == SM_RZ) continue;
    EMIT("{ let a = ab + %uu; var v = %s[(a >> 2u) & %uu]; ", 4u * i, out ? "aout" : "ain", SM_ATTRIBUTE_WORDS - 1u);
    if (!out) EMIT("if (a == %uu) { v = vid; } if (a == %uu) { v = iid; } ", SM_ATTR_VERTEX_ID, SM_ATTR_INSTANCE_ID);
    EMIT("%s = v; } ", reg_dst(t, r).s);
  }
  EMIT("} ");
}

static void emit_ast(Tr *t, const Sm_Insn *in) {
  const uint64_t w = in->raw;
  const uint32_t count = BITS(w, 47, 2) + 1u, d = REG_D(w);
  if (REG_A(w) == SM_RZ) { /* a constant address, as emit_ald */
    for (uint32_t i = 0; i < count; i++)
      EMIT("aout[%uu] = %s; ", ((BITS(w, 20, 10) >> 2u) + i) & (SM_ATTRIBUTE_WORDS - 1u),
           d == SM_RZ ? "0u" : reg(t, (d + i) & 0xffu).s);
    return;
  }
  EMIT("{ let ab = (%uu + %s) >> 2u; ", BITS(w, 20, 10), reg(t, REG_A(w)).s);
  for (uint32_t i = 0; i < count; i++)
    EMIT("aout[(ab + %uu) & %uu] = %s; ", i, SM_ATTRIBUTE_WORDS - 1u, d == SM_RZ ? "0u" : reg(t, (d + i) & 0xffu).s);
  EMIT("} ");
}

/* ---- memory ------------------------------------------------------- */

static uint32_t access_bytes(uint32_t size) {
  switch (size) {
  case 0: case 1: return 1;
  case 2: case 3: return 2;
  case 5: return 8;
  case 6: /* .128 */
  case 7: return 16; /* .U.128 (TOTK's lighting loads its exposure pair so) */
  default: return 4;
  }
}

/* Writes the loaded value(s) `word(i)` to Rd.. (load_to_regs). `fmt` is a
 * printf format taking the word index i. */
static void sign_extend_small(Tr *t, uint32_t size, const Ex *d) {
  if (size == 1) EMIT("%s = u32(i32(%s << 24u) >> 24u); ", d->s, d->s);
  if (size == 3) EMIT("%s = u32(i32(%s << 16u) >> 16u); ", d->s, d->s);
}

static void emit_ldc(Tr *t, const Sm_Insn *in) {
  const uint64_t w = in->raw;
  const uint32_t slot = BITS(w, 36, 5), size = BITS(w, 48, 3), n = access_bytes(size);
  const int32_t off = (int32_t)(BITS(w, 20, 16) << 16) >> 16;
  const uint32_t dr = REG_D(w);
  if (slot >= SM_CBUF_SLOTS) {
    for (uint32_t i = 0; i < (n < 4u ? 1u : n / 4u); i++)
      if (((dr + i) & 0xffu) != SM_RZ && dr != SM_RZ) EMIT("%s = 0u; ", reg_dst(t, dr + i).s);
    return;
  }
  if (sm_ldc_segmented(w)) { /* the slot from Ra's high half: chosen at run time, past the last one 0 */
    for (uint32_t s = slot; s < SM_CBUF_SLOTS; s++) t->cbuf_slots |= 1u << s;
    EMIT("let lx = %s; let la = (lx & 0xffffu) + 0x%xu; let lv = %uu + (lx >> 16u); let ls = min(lv, %uu); ",
         reg(t, REG_A(w)).s, (uint32_t)off, slot, SM_CBUF_SLOTS - 1u);
    if (n < 4u) {
      const Ex d = reg_dst(t, dr);
      EMIT("%s = select(0u, cbyte(ls, la, %uu), ls == lv); ", d.s, n);
      sign_extend_small(t, size, &d);
      return;
    }
    EMIT("let lok = ls == lv && la + %uu >= la && la + %uu <= D[%uu + 2u * ls] * 4u; ", n, n, t->cbt + 1u);
    for (uint32_t i = 0; i < n / 4u; i++) {
      if (dr == SM_RZ || ((dr + i) & 0xffu) == SM_RZ) continue;
      EMIT("%s = select(0u, cbyte(ls, la + %uu, 4u), lok); ", reg_dst(t, dr + i).s, 4u * i);
    }
    return;
  }
  t->cbuf_slots |= 1u << slot;
  EMIT("let la = %s + 0x%xu; ", reg(t, REG_A(w)).s, (uint32_t)off);
  if (n < 4u) {
    const Ex d = reg_dst(t, dr);
    EMIT("%s = cbyte(%uu, la, %uu); ", d.s, slot, n);
    sign_extend_small(t, size, &d);
    return;
  }
  /* All-or-nothing: the whole access must fit (cbyte checks each word;
   * the interpreter checks the total). */
  EMIT("let lok = la + %uu <= D[%uu] * 4u; ", n, t->cbt + 2u * slot + 1u);
  for (uint32_t i = 0; i < n / 4u; i++) {
    if (dr == SM_RZ || ((dr + i) & 0xffu) == SM_RZ) continue;
    EMIT("%s = select(0u, cbyte(%uu, la + %uu, 4u), lok); ", reg_dst(t, dr + i).s, slot, 4u * i);
  }
}

static void emit_shared(Tr *t, const Sm_Insn *in);

static void emit_local(Tr *t, const Sm_Insn *in) {
  const uint64_t w = in->raw;
  const uint32_t top = (uint32_t)(w >> 48) & SM_LDST_SPACE_MASK;
  if (top == SM_LDS_OPCODE || top == SM_STS_OPCODE) {
    if (!t->compute) {
      fail(t, "shared memory outside a compute program");
      return;
    }
    emit_shared(t, in);
    return;
  }
  const uint32_t size = BITS(w, 48, 3), n = access_bytes(size);
  const int32_t off = (int32_t)(BITS(w, 20, 24) << 8) >> 8;
  const uint32_t dr = REG_D(w);
  t->uses_local = true;
  EMIT("let la = %s + 0x%xu; let lok = la + %uu <= %uu && la + %uu >= la; ", reg(t, REG_A(w)).s, (uint32_t)off, n,
       SM_LOCAL_BYTES, n);
  if (in->op == SM_OP_LDL) {
    if (n < 4u) {
      const Ex d = reg_dst(t, dr);
      EMIT("%s = select(0u, (lm[(la >> 2u) & %uu] >> ((la & 3u) * 8u)) & 0x%xu, lok); ", d.s, LOCAL_WORDS - 1u,
           (1u << (n * 8u)) - 1u);
      sign_extend_small(t, size, &d);
      return;
    }
    for (uint32_t i = 0; i < n / 4u; i++) {
      if (dr == SM_RZ || ((dr + i) & 0xffu) == SM_RZ) continue;
      EMIT("%s = select(0u, lm[((la >> 2u) + %uu) & %uu], lok); ", reg_dst(t, dr + i).s, i, LOCAL_WORDS - 1u);
    }
    return;
  }
  /* STL */
  EMIT("if (lok) { ");
  if (n < 4u) {
    const uint32_t mask = (1u << (n * 8u)) - 1u;
    EMIT("let lw = (la >> 2u) & %uu; let ls = (la & 3u) * 8u; lm[lw] = (lm[lw] & ~(0x%xu << ls)) | ((%s & 0x%xu) << ls); ",
         LOCAL_WORDS - 1u, mask, reg(t, dr).s, mask);
  } else {
    for (uint32_t i = 0; i < n / 4u; i++)
      EMIT("lm[((la >> 2u) + %uu) & %uu] = %s; ", i, LOCAL_WORDS - 1u, dr == SM_RZ ? "0u" : reg(t, dr + i).s);
  }
  EMIT("} ");
}

/* The registers SULD writes: one per mask bit (.P), or the raw size's. */
static uint32_t surface_load_words(uint64_t w) {
  return BIT(w, 52) ? (access_bytes(BITS(w, 20, 3)) + 3u) / 4u : (uint32_t)__builtin_popcount(BITS(w, 20, 4));
}

/* A pixel program's SULD / SUATOM (its size at 36, or 51 when the handle
 * is bound: bit 54 clear): no image, as an unbound one, 0. */
static void emit_surface_zero(Tr *t, const Sm_Insn *in) {
  const uint32_t d = REG_D(in->raw), size = BIT(in->raw, 54) ? BITS(in->raw, 36, 3) : BITS(in->raw, 51, 3);
  const bool wide = size == SM_ATOM_U64 || size == SM_ATOM_S64 || size == SM_ATOM_SD64;
  const uint32_t n = in->op == SM_OP_SULD ? surface_load_words(in->raw) : wide ? 2u : 1u;
  for (uint32_t i = 0; i < n && d != SM_RZ; i++)
    if (((d + i) & 0xffu) != SM_RZ) EMIT("%s = 0u; ", reg_dst(t, d + i).s);
}

/* LDS/STS: the block's shared memory, `sh` (desc->shared_bytes): out of
 * range reads 0 and writes nothing, as the interpreter. Words only - a
 * sub-word store would race with its neighbours' lanes. */
static void emit_shared(Tr *t, const Sm_Insn *in) {
  const uint64_t w = in->raw;
  const uint32_t size = BITS(w, 48, 3), n = access_bytes(size);
  const int32_t off = (int32_t)(BITS(w, 20, 24) << 8) >> 8;
  const uint32_t dr = REG_D(w), bytes = t->d->shared_bytes & ~3u;
  if (!bytes) {
    fail(t, "shared memory with none allocated");
    return;
  }
  t->uses_shared = true;
  EMIT("let sa = %s + 0x%xu; let sok = sa + %uu <= %uu && sa + %uu >= sa && (sa & 3u) == 0u; ", reg(t, REG_A(w)).s,
       (uint32_t)off, n < 4u ? 4u : n, bytes, n < 4u ? 4u : n);
  if (in->op == SM_OP_LDL) {
    if (n < 4u) {
      fail(t, "sub-word LDS");
      return;
    }
    for (uint32_t i = 0; i < n / 4u; i++) {
      if (dr == SM_RZ || ((dr + i) & 0xffu) == SM_RZ) continue;
      EMIT(t->shared_atomics ? "%s = select(0u, atomicLoad(&sh[min((sa >> 2u) + %uu, %uu)]), sok); "
                             : "%s = select(0u, sh[min((sa >> 2u) + %uu, %uu)], sok); ", reg_dst(t, dr + i).s, i, bytes / 4u - 1u);
    }
    return;
  }
  if (n < 4u) {
    fail(t, "sub-word STS");
    return;
  }
  EMIT("if (sok) { ");
  for (uint32_t i = 0; i < n / 4u; i++)
    EMIT(t->shared_atomics ? "atomicStore(&sh[min((sa >> 2u) + %uu, %uu)], %s); " : "sh[min((sa >> 2u) + %uu, %uu)] = %s; ", i,
         bytes / 4u - 1u, dr == SM_RZ ? "0u" : reg(t, dr + i).s);
  EMIT("} ");
}

/* WGSL's own atomic for `op` on an atomic<u32> of `size`, or NULL. */
static const char *native_atomic(uint32_t op, uint32_t size) {
  if (size != SM_ATOM_U32 && size != SM_ATOM_S32) return NULL;
  switch (op) {
  case SM_ATOM_ADD: return "atomicAdd";
  case SM_ATOM_MIN: return size == SM_ATOM_U32 ? "atomicMin" : NULL;
  case SM_ATOM_MAX: return size == SM_ATOM_U32 ? "atomicMax" : NULL;
  case SM_ATOM_AND: return "atomicAnd";
  case SM_ATOM_OR: return "atomicOr";
  case SM_ATOM_XOR: return "atomicXor";
  case SM_ATOM_EXCH: return "atomicExchange";
  default: return NULL;
  }
}

/* An image pass's store or reduction: outside the image nothing happens
 * (the unsigned compare drops negative positions too), as in the
 * interpreter's tex_texel_address. */
static void emit_image_store(Tr *t, const Sm_Insn *in) {
  Sm_Image_Store f;
  if (!sm_image_store(in, &f)) {
    fail(t, "%s of another form", sm_op_name((Sm_Op)in->op));
    return;
  }
  const char *op = f.op == SM_ATOM_EXCH ? "atomicStore" : native_atomic(f.op, SM_ATOM_U32);
  if (!op) {
    fail(t, "%s without a WGSL atomic", sm_op_name((Sm_Op)in->op));
    return;
  }
  const uint32_t at = WGSL_DRAW_IMAGE_PARAMS(t->d->texture_count);
  t->uses_image = true;
  EMIT("{ let ix = %s; let iy = %s; if (ix < D[%uu] && iy < D[%uu]) { %s(&I0[iy * D[%uu] + ix], %s); } } ",
       reg(t, f.coords).s, reg(t, f.coords + 1u).s, at, at + 1u, op, at + 2u, reg(t, f.data).s);
}

const char *wgsl_storage_format(uint32_t gpu_format, bool tier1) {
  switch (gpu_format) {
  case GPU_FMT_RGBA8_UNORM: return "rgba8unorm";
  case GPU_FMT_RGBA8_UINT: return "rgba8uint";
  case GPU_FMT_RGBA16_FLOAT: return "rgba16float";
  case GPU_FMT_RGBA16_UINT: return "rgba16uint";
  case GPU_FMT_RGBA16_SINT: return "rgba16sint";
  case GPU_FMT_RGBA32_FLOAT: return "rgba32float";
  case GPU_FMT_RGBA32_UINT: return "rgba32uint";
  case GPU_FMT_RGBA32_SINT: return "rgba32sint";
  case GPU_FMT_RG32_FLOAT: return "rg32float";
  case GPU_FMT_RG32_UINT: return "rg32uint";
  case GPU_FMT_R32_FLOAT: return "r32float";
  case GPU_FMT_R32_UINT: return "r32uint";
  case GPU_FMT_R32_SINT: return "r32sint";
  case GPU_FMT_RG11B10_UFLOAT: return tier1 ? "rg11b10ufloat" : NULL;
  case GPU_FMT_RG16_FLOAT: return tier1 ? "rg16float" : NULL;
  case GPU_FMT_R16_FLOAT: return tier1 ? "r16float" : NULL;
  case GPU_FMT_RG8_UNORM: return tier1 ? "rg8unorm" : NULL;
  case GPU_FMT_R8_UNORM: return tier1 ? "r8unorm" : NULL;
  default: return NULL;
  }
}

/* A compute program's SUST: a texel of storage texture image<k>, in the type
 * its format takes. Outside the image nothing happens, as above. The
 * instruction's components are packed from Rd; the caller only binds an
 * image whose own components are all among them. */
static void emit_compute_store(Tr *t, const Sm_Insn *in, uint32_t pc) {
  uint32_t nth = 0;
  for (uint32_t i = 0; i < pc; i++) nth += t->p->insns[i].op == SM_OP_SUST;
  Sm_Surface_Store f;
  const uint32_t image = nth < t->d->image_stores && nth < WGSL_CS_MAX_IMAGE_STORES ? t->d->image_of[nth] : WGSL_CS_MAX_IMAGES;
  if (image >= t->d->image_count || !sm_surface_store(in, &f)) {
    fail(t, "surface access (%s)", sm_op_name((Sm_Op)in->op));
    return;
  }
  const char *format = wgsl_storage_format(t->d->image_format[image], true);
  if (!format) {
    fail(t, "a store to an image of GPU format %u", t->d->image_format[image]);
    return;
  }
  const size_t length = strlen(format);
  const bool is_uint = length > 4u && !strcmp(format + length - 4u, "uint");
  const bool is_sint = length > 4u && !strcmp(format + length - 4u, "sint");
  const uint32_t narrow = strstr(format, "a8") ? 8u : strstr(format, "a16") ? 16u : 32u; /* an integer component's bits */
  t->images_used |= 1u << image;
  Ex value[4];
  uint32_t n = 0;
  for (uint32_t c = 0; c < 4u; c++) {
    const Ex v = (f.mask >> c) & 1u ? reg(t, f.data == SM_RZ ? SM_RZ : f.data + n++) : ex("0u");
    /* Integers too large for the component store its largest value; WGSL leaves that to the device. */
    if (is_uint) value[c] = narrow == 32u ? v : ex("min(%s, %uu)", v.s, (1u << narrow) - 1u);
    else if (is_sint) value[c] = narrow == 32u ? ex("bitcast<i32>(%s)", v.s)
                                               : ex("clamp(bitcast<i32>(%s), %d, %d)", v.s, -(1 << (narrow - 1u)), (1 << (narrow - 1u)) - 1);
    else value[c] = ex("F(%s)", v.s);
  }
  const Ex x = reg(t, f.coords), y = reg(t, f.coords == SM_RZ ? SM_RZ : f.coords + 1u);
  const Ex z = f.layered ? reg(t, f.coords == SM_RZ ? SM_RZ : f.coords + 2u) : ex("0u");
  EMIT("{ let sd = textureDimensions(image%u); if (%s < sd.x && %s < sd.y && %s < textureNumLayers(image%u)) { "
       "textureStore(image%u, vec2<u32>(%s, %s), %s, vec4<%s>(%s, %s, %s, %s)); } } ",
       image, x.s, y.s, z.s, image, image, x.s, y.s, z.s, is_uint ? "u32" : is_sint ? "i32" : "f32", value[0].s, value[1].s,
       value[2].s, value[3].s);
}

/* ATOMS / ATOMS.CAS on 32-bit words: Rd takes the old value, 0 out of
 * range (nothing is written then), as the interpreter. WGSL's own atomics
 * where it has the operation, else a compare-exchange loop (satomic). */
static void emit_shared_atomic(Tr *t, const Sm_Insn *in) {
  const Sm_Shared_Atomic f = sm_shared_atomic_fields(in);
  const uint32_t bytes = t->d->shared_bytes & ~3u, rb = REG_B(in->raw);
  if ((f.size != SM_ATOM_U32 && f.size != SM_ATOM_S32) || (f.op > SM_ATOM_EXCH && f.op != SM_ATOM_CAS)) {
    fail(t, "%s size %u op %u", sm_op_name((Sm_Op)in->op), f.size, f.op);
    return;
  }
  if (!bytes) {
    fail(t, "shared memory with none allocated");
    return;
  }
  t->uses_shared = true;
  EMIT("{ let sa = %s + 0x%xu; let sok = sa <= %uu && (sa & 3u) == 0u; let si = min(sa >> 2u, %uu); var old = 0u; ",
       reg(t, REG_A(in->raw)).s, (uint32_t)f.offset, bytes - 4u, bytes / 4u - 1u);
  const Ex v = reg(t, rb);
  const char *native = native_atomic(f.op, f.size);
  if (f.op == SM_ATOM_CAS) { /* the weak form may fail on an equal word: again, then */
    EMIT("if (sok) { let sv = %s; loop { let x = atomicCompareExchangeWeak(&sh[si], sv, %s); old = x.old_value; "
         "if (x.exchanged || old != sv) { break; } } } ", v.s, rb == SM_RZ ? "0u" : reg(t, rb + 1u).s);
  } else if (native) {
    EMIT("if (sok) { old = %s(&sh[si], %s); } ", native, v.s);
  } else {
    t->uses_shared_loop = true;
    EMIT("if (sok) { old = satomic(si, %uu, %uu, %s); } ", f.op, f.size, v.s);
  }
  EMIT("%s = old; } ", reg_dst(t, REG_D(in->raw)).s);
}

/* LDG/STG in a compute program: the 64-bit address (32-bit without .E)
 * plus the offset, looked up in the bound windows (gfind); a miss reads 0
 * and writes nothing. Words only: Maxwell needs natural alignment, and
 * sub-word stores would race with neighbouring lanes. */
/* ATOM / RED on global memory (compute; maxwell_shader.c's fields): the
 * window word's new value from gatomic's compare-exchange loop (atom_new
 * is sm_atomic for 32-bit words). Rd takes the old value; outside every
 * window nothing changes, as the interpreter's failed read. */
static void emit_atom(Tr *t, const Sm_Insn *in) {
  const uint64_t w = in->raw;
  const bool red = in->op == SM_OP_RED;
  const uint32_t ra = REG_A(w), rv = red ? REG_D(w) : BITS(w, 20, 8), rd = REG_D(w);
  const uint32_t size = red ? BITS(w, 20, 3) : BITS(w, 49, 3), op = red ? BITS(w, 23, 3) : BITS(w, 52, 4);
  const int32_t off = (int32_t)(BITS(w, 28, 20) << 12) >> 12;
  if ((size != SM_ATOM_U32 && size != SM_ATOM_S32 && !(size == SM_ATOM_F32 && op == SM_ATOM_ADD)) || op > SM_ATOM_EXCH) {
    fail(t, "%s size %u op %u", sm_op_name((Sm_Op)in->op), size, op);
    return;
  }
  t->uses_globals = true;
  t->uses_atomics = true;
  char addr_lo[48], addr_hi[48], value[48];
  snprintf(addr_lo, sizeof(addr_lo), "%s", ra == SM_RZ ? "0u" : reg(t, ra).s);
  snprintf(addr_hi, sizeof(addr_hi), "%s", BIT(w, 48) && ra != SM_RZ ? reg(t, (ra + 1u) & 0xffu).s : "0u");
  snprintf(value, sizeof(value), "%s", rv == SM_RZ ? "0u" : reg(t, rv).s);
  EMIT("{ let a0 = %s; let ga = a0 + 0x%xu; let gh = %s %s; ", addr_lo, (uint32_t)off, addr_hi,
       off >= 0 ? "+ select(0u, 1u, ga < a0)" : "- select(0u, 1u, ga > a0)");
  EMIT("let gw = gfind(ga, gh, 4u); let old = gatomic(gw, %uu, %uu, %s); ", op, size, value);
  if (!red && rd != SM_RZ) EMIT("if (gw.x != 0xffffffffu) { %s = old; } ", reg_dst(t, rd).s);
  EMIT("} ");
}

/* SHFL in a compute program (desc->subgroups): the subgroup is the warp,
 * lane = subgroup_invocation_id; lane j as maxwell_shader.c computes it,
 * an out-of-range j reads the lane's own value and clears the predicate. */
static void emit_shfl_subgroup(Tr *t, const Sm_Insn *in) {
  const uint64_t w = in->raw;
  const uint32_t mode = BITS(w, 30, 2), pd = BITS(w, 48, 3);
  if (t->lone_lanes) { /* the elected lane is this one */
    EMIT("%s = %s; ", reg_dst(t, REG_D(w)).s, reg(t, REG_A(w)).s);
    if (pd < SM_PT) EMIT("p%u = true; ", pd);
    return;
  }
  t->uses_subgroups = true;
  char b[48], c[48], a[48];
  if (BIT(w, 28)) snprintf(b, sizeof(b), "%uu", BITS(w, 20, 5));
  else snprintf(b, sizeof(b), "%s", reg(t, REG_B(w)).s);
  if (BIT(w, 29)) snprintf(c, sizeof(c), "%uu", BITS(w, 34, 13));
  else snprintf(c, sizeof(c), "%s", reg(t, BITS(w, 39, 8)).s);
  snprintf(a, sizeof(a), "%s", reg(t, REG_A(w)).s);
  EMIT("{ let bv = (%s) & 31u; let cv = %s; let sm = (cv >> 8u) & 31u; let mx = (sgl & sm) | (cv & 31u & ~sm); ", b, c);
  switch (mode) {
  case 0: EMIT("let j = i32((sgl & sm) | (bv & ~sm)); let ok = u32(j) <= mx; "); break;
  case 1: EMIT("let j = i32(sgl) - i32(bv); let ok = j >= i32(mx); "); break;
  case 2: EMIT("let j = i32(sgl + bv); let ok = u32(j) <= mx; "); break;
  default: EMIT("let j = i32(sgl ^ bv); let ok = u32(j) <= mx; "); break;
  }
  EMIT("let inr = ok && j >= 0 && j < 32; let sv = subgroupShuffle(%s, select(sgl, u32(j), inr)); ", a);
  if (pd < SM_PT) EMIT("p%u = inr; ", pd);
  EMIT("%s = sv; } ", reg_dst(t, REG_D(w)).s);
}

/* VOTE in a compute program (desc->subgroups): Rd = the ballot, the
 * predicate ALL / ANY / EQ over the subgroup. */
static void emit_vote_subgroup(Tr *t, const Sm_Insn *in) {
  const uint64_t w = in->raw;
  const uint32_t mode = BITS(w, 48, 2);
  if (t->lone_lanes) { /* a true vote: this lane's bit, and ALL, ANY and EQ hold */
    EMIT("%s = 1u << (lidx & 31u); ", reg_dst(t, REG_D(w)).s);
    set_pred(t, BITS(w, 45, 3), "true");
    return;
  }
  t->uses_subgroups = true;
  const Ex v = pred(BITS(w, 39, 3), BIT(w, 42));
  EMIT("{ let v = %s; let al = subgroupAll(v); let an = subgroupAny(v); %s = subgroupBallot(v).x; ", v.s,
       reg_dst(t, REG_D(w)).s);
  set_pred(t, BITS(w, 45, 3), mode == 0u ? "al" : mode == 1u ? "an" : "(al || !an)");
  EMIT("} ");
}

static void emit_gmem(Tr *t, const Sm_Insn *in) {
  const uint64_t w = in->raw;
  const uint32_t size = BITS(w, 48, 3), n = access_bytes(size);
  const bool wide = BIT(w, 45) != 0;
  const int32_t off = (int32_t)(BITS(w, 20, 24) << 8) >> 8;
  const uint32_t ra = REG_A(w), dr = REG_D(w);
  const bool load = in->op == SM_OP_LDG;
  if (n < 4u && !load) {
    fail(t, "sub-word STG");
    return;
  }
  t->uses_globals = true;
  EMIT("{ let a0 = %s; let ga = a0 + 0x%xu; ", ra == SM_RZ ? "0u" : reg(t, ra).s, (uint32_t)off);
  if (wide && ra != SM_RZ)
    EMIT("let gh = %s %s; ", reg(t, (ra + 1u) & 0xffu).s, off >= 0 ? "+ select(0u, 1u, ga < a0)" : "- select(0u, 1u, ga > a0)");
  else
    EMIT("let gh = %s; ", off >= 0 ? "select(0u, 1u, ga < a0)" : "0u - select(0u, 1u, ga > a0)");
  EMIT("let gw = gfind(ga, gh, %uu); ", n < 4u ? 4u : n);
  if (load) {
    if (n < 4u) {
      if (dr != SM_RZ) {
        const Ex d = reg_dst(t, dr);
        EMIT("%s = (gld(vec2<u32>(gw.x, gw.y & ~3u)) >> ((gw.y & 3u) * 8u)) & 0x%xu; ", d.s, n == 1u ? 0xffu : 0xffffu);
        sign_extend_small(t, size, &d);
      }
    } else {
      for (uint32_t i = 0; i < n / 4u; i++) {
        if (dr == SM_RZ || ((dr + i) & 0xffu) == SM_RZ) continue;
        EMIT("%s = gld(vec2<u32>(gw.x, gw.y + %uu)); ", reg_dst(t, dr + i).s, 4u * i);
      }
    }
  } else {
    for (uint32_t i = 0; i < n / 4u; i++)
      EMIT("gst(vec2<u32>(gw.x, gw.y + %uu), %s); ", 4u * i, dr == SM_RZ || ((dr + i) & 0xffu) == SM_RZ ? "0u" : reg(t, dr + i).s);
  }
  EMIT("} ");
}

/* ---- quad operations ---------------------------------------------- */

/* SHFL within a quad (maxwell_shader.c's SHFL with lane = the quad lane
 * ql: a fragment's warp position beyond its quad is unknown here). Lane j
 * outside the quad keeps the predicate's validity but reads the lane's own
 * value. Immediate operands resolve per quad lane at translation;
 * register operands at run time. */
static void emit_shfl(Tr *t, const Sm_Insn *in) {
  const uint64_t w = in->raw;
  const uint32_t mode = BITS(w, 30, 2);
  const uint32_t pd = BITS(w, 48, 3);
  if (BIT(w, 28) && BIT(w, 29)) {
    const uint32_t bv = BITS(w, 20, 5), cv = BITS(w, 34, 13);
    const uint32_t segmask = (cv >> 8) & 0x1fu, clamp = cv & 0x1fu;
    uint32_t sources = 0, valid = 0;
    for (uint32_t l = 0; l < 4u; l++) {
      const uint32_t max_lane = (l & segmask) | (clamp & ~segmask), min_lane = l & segmask;
      int32_t j;
      bool ok;
      switch (mode) {
      case 0: j = (int32_t)(min_lane | (bv & ~segmask)); ok = (uint32_t)j <= max_lane; break;
      case 1: j = (int32_t)l - (int32_t)bv; ok = j >= (int32_t)max_lane; break;
      case 2: j = (int32_t)(l + bv); ok = (uint32_t)j <= max_lane; break;
      default: j = (int32_t)(l ^ bv); ok = (uint32_t)j <= max_lane; break;
      }
      if (!ok || j < 0 || j >= (int32_t)SM_LANES) {
        j = (int32_t)l;
      } else {
        valid |= 1u << l;
        if (j > 3) j = (int32_t)l;
      }
      sources |= (uint32_t)j << (2u * l);
    }
    EMIT("{ let sv = quad_read_(%s, (0x%xu >> (ql * 2u)) & 3u, ql); ", reg(t, REG_A(w)).s, sources);
    if (pd < SM_PT) EMIT("p%u = ((0x%xu >> ql) & 1u) != 0u; ", pd, valid);
    EMIT("%s = sv; } ", reg_dst(t, REG_D(w)).s);
    return;
  }
  const Ex b = BIT(w, 28) ? ex("%uu", BITS(w, 20, 5)) : ex("(%s & 31u)", reg(t, REG_B(w)).s);
  const Ex c = BIT(w, 29) ? ex("%uu", BITS(w, 34, 13)) : reg(t, REG_C(w));
  EMIT("{ let bv = %s; let cv = %s; let sg = (cv >> 8u) & 31u; let mx = i32((ql & sg) | (cv & 31u & ~sg)); ", b.s, c.s);
  switch (mode) {
  case 0: EMIT("let j = i32((ql & sg) | (bv & ~sg)); let ok = j <= mx; "); break;
  case 1: EMIT("let j = i32(ql) - i32(bv); let ok = j >= mx; "); break;
  case 2: EMIT("let j = i32(ql + bv); let ok = j <= mx; "); break;
  default: EMIT("let j = i32(ql ^ bv); let ok = j <= mx; "); break;
  }
  EMIT("let vl = ok && j >= 0 && j < %d; let sv = quad_read_(%s, select(ql, u32(j), vl && j <= 3), ql); ",
       (int)SM_LANES, reg(t, REG_A(w)).s);
  if (pd < SM_PT) EMIT("p%u = vl; ", pd);
  EMIT("%s = sv; } ", reg_dst(t, REG_D(w)).s);
}

/* ---- instructions ------------------------------------------------- */


/* An FMUL's product as the hardware rounds it. Metal contracts a multiply
 * into a later add (one fused rounding) even across statements; OR-ing in
 * a word that is zero at run time but unknown to the compiler (the draw
 * flags' unused bits, read once per program; compute leaves the word 0)
 * keeps the product as is.
 * Its fast math also reassociates: (1 - x) + 1e-10 became (1 + 1e-10) - x,
 * losing the guard, so adds of an immediate are kept too.
 * Tears of the Kingdom's lighting computes 1 - x for an x rounded to
 * exactly 1.0: fused, it came out -4e-9, its 1e-10 guard no longer kept
 * the reciprocal finite, and characters got white NaN specks. FFMA is
 * fused on the hardware too, so it stays contractible. */
#define ROUNDED "rz" /* each program's first line: let rz = D[WGSL_DRAW_FLAGS] >> 1u */
_Static_assert(WGSL_DRAW_LOWER_LEFT == 1u, "ROUNDED reads the draw flags' unused bits");

static void emit_insn(Tr *t, const Sm_Insn *in, uint32_t pc) {
  const uint64_t w = in->raw;
  switch ((Sm_Op)in->op) {
  case SM_OP_FADD: {
    const Ex a = fmod_an(fl(reg(t, REG_A(w))), BIT(w, 46), BIT(w, 48));
    const Ex b = fmod_an(fl(op_b(t, in)), BIT(w, 49), BIT(w, 45));
    const Ex r = ex("%s + %s", a.s, b.s);
    /* An immediate operand: rounded too, or Metal folds two constants'
     * adds into one (ROUNDED). */
    EMIT("%s = U(%s%s%s)%s; ", reg_dst(t, REG_D(w)).s, BIT(w, 50) ? "sat(" : "(", r.s, ")",
         in->form == SM_FORM_IMM ? " | " ROUNDED : "");
    return;
  }
  case SM_OP_FADD32I: {
    const Ex a = fmod_an(fl(reg(t, REG_A(w))), BIT(w, 54), BIT(w, 56));
    float bf;
    memcpy(&bf, &in->imm, sizeof(bf));
    const Ex b = fmod_an(imm_f(bf), BIT(w, 57), BIT(w, 53));
    EMIT("%s = U(%s + %s) | %s; ", reg_dst(t, REG_D(w)).s, a.s, b.s, ROUNDED);
    return;
  }
  case SM_OP_FMUL: {
    static const float scale[8] = {1.0f, 0.5f, 0.25f, 0.125f, 8.0f, 4.0f, 2.0f, 1.0f};
    const float k = scale[BITS(w, 41, 3)] * (BIT(w, 48) ? -1.0f : 1.0f);
    const Ex a = fl(reg(t, REG_A(w))), b = fl(op_b(t, in));
    const bool fmz = BITS(w, FMUL_MODE_BIT, 2) == MUL_MODE_FMZ;
    EMIT("%s = U(%s(%s(%s, %s) * %s)) | %s; ", reg_dst(t, REG_D(w)).s, BIT(w, 50) ? "sat" : "", fmz ? "fmul_fmz" : "fmul_ieee",
         a.s, b.s, imm_f(k).s, ROUNDED);
    return;
  }
  case SM_OP_FMUL32I: {
    const Ex a = fl(reg(t, REG_A(w)));
    const bool fmz = BITS(w, FFMA_MODE_BIT, 2) == MUL_MODE_FMZ;
    EMIT("%s = U(%s(%s(%s, F(0x%xu)))) | %s; ", reg_dst(t, REG_D(w)).s, BIT(w, 55) ? "sat" : "", fmz ? "fmul_fmz" : "fmul_ieee",
         a.s, in->imm, ROUNDED);
    return;
  }
  case SM_OP_FFMA: {
    const Ex a = fl(reg(t, REG_A(w))), b = fl(op_b(t, in)), c = fl(op_c(t, in));
    const bool fmz = BITS(w, FFMA_MODE_BIT, 2) == MUL_MODE_FMZ;
    EMIT("%s = U(%s(%s(%s, %s) * %s + %s * %s)); ", reg_dst(t, REG_D(w)).s, BIT(w, 50) ? "sat" : "",
         fmz ? "fmul_fmz" : "fmul_ieee", a.s, b.s, BIT(w, 48) ? "-1.0" : "1.0", c.s, BIT(w, 49) ? "-1.0" : "1.0");
    return;
  }
  case SM_OP_FFMA32I: {
    const Ex a = fl(reg(t, REG_A(w))), c = fl(reg(t, REG_D(w)));
    float bf;
    memcpy(&bf, &in->imm, sizeof(bf));
    bf *= BIT(w, 56) ? -1.0f : 1.0f;
    const bool fmz = BITS(w, FFMA_MODE_BIT, 2) == MUL_MODE_FMZ;
    EMIT("%s = U(%s(%s(%s, %s) + %s * %s)); ", reg_dst(t, REG_D(w)).s, BIT(w, 55) ? "sat" : "", fmz ? "fmul_fmz" : "fmul_ieee",
         a.s, imm_f(bf).s, c.s, BIT(w, 57) ? "-1.0" : "1.0");
    return;
  }
  case SM_OP_FMNMX: {
    const Ex x = fmod_an(fl(reg(t, REG_A(w))), BIT(w, 46), BIT(w, 48));
    const Ex y = fmod_an(fl(op_b(t, in)), BIT(w, 49), BIT(w, 45));
    const Ex mins = pred(BITS(w, 39, 3), BIT(w, 42));
    EMIT("{ let x = %s; let y = %s; %s = U(select(fmax_(x, y), fmin_(x, y), %s)); } ", x.s, y.s,
         reg_dst(t, REG_D(w)).s, mins.s);
    return;
  }
  case SM_OP_FSET: {
    const Ex a = fmod_an(fl(reg(t, REG_A(w))), BIT(w, 54), BIT(w, 43));
    const Ex b = fmod_an(fl(op_b(t, in)), BIT(w, 44), BIT(w, 53));
    EMIT("{ let r = select(0u, 0x%xu, bop(%uu, fcmp(%uu, %s, %s), %s)); %s = r; ", BIT(w, 52) ? F32_ONE : 0xffffffffu,
         BITS(w, 45, 2), BITS(w, 48, 4), a.s, b.s, pred(BITS(w, 39, 3), BIT(w, 42)).s, reg_dst(t, REG_D(w)).s);
    set_cc_from_set(t, w);
    EMIT("} ");
    return;
  }
  case SM_OP_FSETP: {
    const Ex a = fmod_an(fl(reg(t, REG_A(w))), BIT(w, 7), BIT(w, 43));
    const Ex b = fmod_an(fl(op_b(t, in)), BIT(w, 44), BIT(w, 6));
    EMIT("{ let cm = fcmp(%uu, %s, %s); let pc_ = %s; ", BITS(w, 48, 4), a.s, b.s, pred(BITS(w, 39, 3), BIT(w, 42)).s);
    set_pred(t, BITS(w, 3, 3), ex("bop(%uu, cm, pc_)", BITS(w, 45, 2)).s);
    set_pred(t, BITS(w, 0, 3), ex("bop(%uu, !cm, pc_)", BITS(w, 45, 2)).s);
    EMIT("} ");
    return;
  }
  case SM_OP_HADD2:
  case SM_OP_HMUL2:
  case SM_OP_HFMA2: {
    const Half_Fields f = half_fields(in);
    const Ex a = reg(t, REG_A(w)), b = op_b(t, in);
    const Ex d = reg_dst(t, REG_D(w));
    EMIT("{ let x = hx(%s, %uu, %s, %s); let y = hx(%s, %uu, %s, %s); ", a.s, f.swz_a, f.abs_a ? "true" : "false",
         f.neg_a ? "true" : "false", b.s, f.swz_b, f.abs_b ? "true" : "false", f.neg_b ? "true" : "false");
    if (in->op == SM_OP_HADD2) {
      EMIT("var r = x + y; ");
    } else {
      EMIT("var r = vec2<f32>(hmul(x.x, y.x, %uu), hmul(x.y, y.y, %uu)); ", f.precision, f.precision);
      if (in->op == SM_OP_HFMA2) {
        const Ex c = in->form == SM_FORM_IMM32 ? reg(t, REG_D(w)) : op_c(t, in);
        EMIT("r = r + hx(%s, %uu, false, %s); ", c.s, f.swz_c, f.neg_c ? "true" : "false");
      }
    }
    if (f.sat) EMIT("r = vec2<f32>(sat(r.x), sat(r.y)); ");
    EMIT("%s = hmerge(%s, r, %uu); } ", d.s, REG_D(w) == SM_RZ ? "0u" : d.s, f.merge);
    return;
  }
  case SM_OP_HSET2:
  case SM_OP_HSETP2: {
    const Half_Fields f = half_fields(in);
    const Ex a = reg(t, REG_A(w)), b = op_b(t, in);
    const uint32_t bopv = BITS(w, 45, 2);
    EMIT("{ let x = hx(%s, %uu, %s, %s); let y = hx(%s, %uu, %s, %s); let pc_ = %s; ", a.s, f.swz_a,
         f.abs_a ? "true" : "false", f.neg_a ? "true" : "false", b.s, f.swz_b, f.abs_b ? "true" : "false",
         f.neg_b ? "true" : "false", pred(BITS(w, 39, 3), BIT(w, 42)).s);
    EMIT("let lo = bop(%uu, fcmp(%uu, x.x, y.x), pc_); let hi = bop(%uu, fcmp(%uu, x.y, y.y), pc_); ", bopv, f.cond, bopv,
         f.cond);
    if (in->op == SM_OP_HSET2) {
      const uint32_t yes = f.flag ? 0x3c00u : 0xffffu;
      EMIT("%s = select(0u, 0x%xu, lo) | select(0u, 0x%xu, hi); } ", reg_dst(t, REG_D(w)).s, yes, yes << 16);
      return;
    }
    if (f.flag) {
      set_pred(t, BITS(w, 3, 3), "(lo && hi)");
      set_pred(t, BITS(w, 0, 3), "!(lo && hi)");
    } else {
      set_pred(t, BITS(w, 3, 3), "lo");
      set_pred(t, BITS(w, 0, 3), "hi");
    }
    EMIT("} ");
    return;
  }
  case SM_OP_FCMP: {
    const Ex a = reg(t, REG_A(w)), b = op_b(t, in), c = op_c(t, in);
    EMIT("%s = select(%s, %s, fcmp(%uu, F(%s), 0.0)); ", reg_dst(t, REG_D(w)).s, b.s, a.s, BITS(w, 48, 4), c.s);
    return;
  }
  case SM_OP_MUFU: {
    const Ex x = fmod_an(fl(reg(t, REG_A(w))), BIT(w, 46), BIT(w, 48));
    EMIT("%s = U(%s(mufu(%uu, %s))); ", reg_dst(t, REG_D(w)).s, BIT(w, 50) ? "sat" : "", BITS(w, 20, 4), x.s);
    return;
  }
  case SM_OP_RRO: {
    EMIT("%s = U(%s); ", reg_dst(t, REG_D(w)).s, fmod_an(fl(op_b(t, in)), BIT(w, 49), BIT(w, 45)).s);
    return;
  }
  case SM_OP_FSWZADD: {
    /* swz_ka / swz_kb have codes 1 (a - b) and 2 (b - a) swapped, and stay
     * as they are: the shader caches are keyed by this text. */
    uint32_t mask = 0;
    for (uint32_t q = 0; q < 4u; q++) {
      const uint32_t code = BITS(w, 28u + 2u * q, 2);
      mask |= (code == 1u || code == 2u ? 3u - code : code) << (2u * q);
    }
    EMIT("{ let s = (0x%xu >> (2u * ql)) & 3u; %s = U(F(%s) * swz_ka(s) + F(%s) * swz_kb(s)); } ", mask,
         reg_dst(t, REG_D(w)).s, reg(t, REG_A(w)).s, reg(t, REG_B(w)).s);
    return;
  }
  case SM_OP_F2F: {
    const Ex b = op_b(t, in);
    const uint32_t src_size = BITS(w, 10, 2), dst_size = BITS(w, 8, 2);
    Ex v = src_size == 1u ? ex("h2f(%s >> %uu)", b.s, BIT(w, 41) ? 16u : 0u) : fl(b);
    v = fmod_an(v, BIT(w, 49), BIT(w, 45));
    if (BIT(w, 42)) v = ex("rnd(%s, %uu)", v.s, BITS(w, 39, 2));
    if (BIT(w, 50)) v = ex("sat(%s)", v.s);
    EMIT("%s = %s; ", reg_dst(t, REG_D(w)).s, dst_size == 1u ? ex("f2h(%s)", v.s).s : ex("U(%s)", v.s).s);
    return;
  }
  case SM_OP_F2I: {
    const Ex b = op_b(t, in);
    Ex v = BITS(w, 10, 2) == 1u ? ex(BIT(w, F2I_H1_BIT) ? "h2f(%s >> 16u)" : "h2f(%s)", b.s) : fl(b);
    v = ex("rnd(%s, %uu)", fmod_an(v, BIT(w, 49), BIT(w, 45)).s, BITS(w, 39, 2));
    EMIT("%s = f2i(%s, %s, %uu); ", reg_dst(t, REG_D(w)).s, v.s, BIT(w, 12) ? "true" : "false", BITS(w, 8, 2));
    return;
  }
  case SM_OP_I2F: {
    const Ex f = ex("i2f(%s, %uu, %uu, %s, %s, %s)", op_b(t, in).s, BITS(w, 10, 2), BITS(w, 41, 2),
                    BIT(w, 13) ? "true" : "false", BIT(w, 49) ? "true" : "false", BIT(w, 45) ? "true" : "false");
    EMIT("%s = %s; ", reg_dst(t, REG_D(w)).s, BITS(w, 8, 2) == 1u ? ex("f2h(%s)", f.s).s : ex("U(%s)", f.s).s);
    return;
  }
  case SM_OP_I2I: {
    const bool cc = BIT(w, SET_CC_BIT) != 0;
    if (cc) EMIT("{ let r = ");
    else EMIT("%s = ", reg_dst(t, REG_D(w)).s);
    EMIT("i2i(%s, %uu, %uu, %s, %s, %s, %uu, %s, %s); ", op_b(t, in).s, BITS(w, 10, 2),
         BITS(w, 41, 2), BIT(w, 13) ? "true" : "false", BIT(w, 49) ? "true" : "false", BIT(w, 45) ? "true" : "false",
         BITS(w, 8, 2), BIT(w, 12) ? "true" : "false", BIT(w, 50) ? "true" : "false");
    if (cc) {
      EMIT("%s = r; ", reg_dst(t, REG_D(w)).s);
      set_cc_from_set(t, w);
      EMIT("} ");
    }
    return;
  }
  case SM_OP_IADD:
  case SM_OP_IADD32I: {
    const Sm_Iadd f = sm_iadd_fields(in);
    /* A negation as NOT + 1; where nothing sees the carry, a plain one. */
    const bool plain = (f.not_a || f.not_b) && !f.x && !f.cc && !f.sat;
    const char *neg = plain ? "0u - " : "~";
    const bool one = f.one && !plain;
    const Ex a = reg(t, REG_A(w)), b = op_b(t, in);
    EMIT("{ let av = %s%s; let bv = %s%s; let s1 = av + bv; let s = s1 + %s; ", f.not_a ? neg : "", a.s,
         f.not_b ? neg : "", b.s, f.x ? "select(0u, 1u, ccc)" : one ? "1u" : "0u");
    if (f.sat && (f.x || one)) /* iaddsat has no carry in */
      EMIT("let r = select(s, select(0x7fffffffu, 0x80000000u, (av >> 31u) != 0u), "
           "((~(av ^ bv) & (av ^ s)) >> 31u) != 0u); ");
    else EMIT("let r = %s; ", f.sat ? "iaddsat(av, bv)" : "s");
    if (f.cc) set_cc_from_add(t, "av", "bv");
    EMIT("%s = r; } ", reg_dst(t, REG_D(w)).s);
    return;
  }
  case SM_OP_IADD3: { /* maxwell_shader.c's IADD3 */
    const bool reg_form = in->form == SM_FORM_REG;
    const Ex a = reg(t, REG_A(w)), b = op_b(t, in), c = reg(t, REG_C(w));
    const Ex srcs[3] = {a, b, c};
    const uint32_t height_bits[3] = {IADD3_HEIGHT_A_BIT, IADD3_HEIGHT_B_BIT, IADD3_HEIGHT_C_BIT};
    const uint32_t neg_bits[3] = {IADD3_NEG_A_BIT, IADD3_NEG_B_BIT, IADD3_NEG_C_BIT};
    EMIT("{ ");
    for (uint32_t k = 0; k < 3u; k++) {
      const uint32_t h = reg_form ? BITS(w, height_bits[k], 2) : 0u;
      const char *sel = h == IADD3_HEIGHT_LOWER ? " & 0xffffu" : h == IADD3_HEIGHT_UPPER ? " >> 16u" : "";
      EMIT("let v%u = %s(%s%s); ", k, !BIT(w, neg_bits[k]) ? "" : BIT(w, IADD3_X_BIT) ? "~" : "0u - ", srcs[k].s, sel);
    }
    const uint32_t mode = reg_form ? BITS(w, IADD3_MODE_BIT, 2) : 0u;
    EMIT("let ab = v0 + v1; let abc = ab < v0; let s = %s; let s1 = s + v2; let r = s1 + %s; ",
         mode == IADD3_MODE_RIGHT_SHIFT  ? "(ab >> 16u) | select(0u, 0x10000u, abc)" /* a 33-bit sum */
         : mode == IADD3_MODE_LEFT_SHIFT ? "ab << 16u"
                                         : "ab",
         BIT(w, IADD3_X_BIT) ? "select(0u, 1u, ccc)" : "0u");
    if (BIT(w, IADD3_CC_BIT))
      EMIT("ccc = %s s1 < s || r < s1; cco = false; ccz = r == 0u; ccs = (r >> 31u) != 0u; ",
           mode == 0u ? "abc ||" : "");
    /* A negated zero (NOT + 1) carries out by itself. */
    for (uint32_t k = 0; k < 3u && BIT(w, IADD3_CC_BIT) && !BIT(w, IADD3_X_BIT); k++)
      if (BIT(w, neg_bits[k]) && (mode == 0u || k == 2u)) EMIT("ccc = ccc || v%u == 0u; ", k);
    EMIT("%s = r; } ", reg_dst(t, REG_D(w)).s);
    return;
  }
  case SM_OP_ISCADD32I: {
    EMIT("{ let sv = %s << %uu; let r = sv + 0x%xu; ", reg(t, REG_A(w)).s, BITS(w, ISCADD32I_SHIFT_BIT, 5), in->imm);
    if (BIT(w, ISCADD32I_CC_BIT)) {
      EMIT("let s = r; let s1 = r; ");
      set_cc_from_add(t, "sv", ex("0x%xu", in->imm).s);
    }
    EMIT("%s = r; } ", reg_dst(t, REG_D(w)).s);
    return;
  }
  case SM_OP_ISCADD: {
    const Ex a = reg(t, REG_A(w)), b = op_b(t, in);
    EMIT("{ let sv = (%s%s) << %uu; let bv = %s%s; let r = sv + bv; ", BIT(w, 49) ? "0u - " : "", a.s, BITS(w, 39, 5),
         BIT(w, 48) ? "0u - " : "", b.s);
    /* .CC carries like IADD's (ISCADD.CC + IADD.X: a 64-bit pointer plus a scaled index). */
    if (BIT(w, SM_CC_BIT)) {
      EMIT("ccc = r < sv; cco = ((~(sv ^ bv) & (sv ^ r)) >> 31u) != 0u; ccz = r == 0u; ccs = (r >> 31u) != 0u; ");
      /* A negated zero (NOT + 1) carries out by itself. */
      if (BIT(w, 49)) EMIT("ccc = ccc || sv == 0u; ");
      if (BIT(w, 48)) EMIT("ccc = ccc || bv == 0u; ");
    }
    EMIT("%s = r; } ", reg_dst(t, REG_D(w)).s);
    return;
  }
  case SM_OP_IMNMX: {
    const Ex a = reg(t, REG_A(w)), b = op_b(t, in);
    EMIT("{ let a = %s; let b = %s; let al = %s; %s = select(select(a, b, al), select(b, a, al), %s); } ", a.s, b.s,
         BIT(w, 48) ? "i32(a) < i32(b)" : "a < b", reg_dst(t, REG_D(w)).s, pred(BITS(w, 39, 3), BIT(w, 42)).s);
    return;
  }
  case SM_OP_ISET: {
    EMIT("{ let r = select(0u, 0x%xu, bop(%uu, icmp(%uu, %s, %s, %s), %s)); %s = r; ", BIT(w, 44) ? F32_ONE : 0xffffffffu,
         BITS(w, 45, 2), BITS(w, 49, 3), reg(t, REG_A(w)).s, op_b(t, in).s, BIT(w, 48) ? "true" : "false",
         pred(BITS(w, 39, 3), BIT(w, 42)).s, reg_dst(t, REG_D(w)).s);
    set_cc_from_set(t, w);
    EMIT("} ");
    return;
  }
  case SM_OP_ISETP: {
    EMIT("{ let cm = icmp(%uu, %s, %s, %s); let pc_ = %s; ", BITS(w, 49, 3), reg(t, REG_A(w)).s, op_b(t, in).s,
         BIT(w, 48) ? "true" : "false", pred(BITS(w, 39, 3), BIT(w, 42)).s);
    set_pred(t, BITS(w, 3, 3), ex("bop(%uu, cm, pc_)", BITS(w, 45, 2)).s);
    set_pred(t, BITS(w, 0, 3), ex("bop(%uu, !cm, pc_)", BITS(w, 45, 2)).s);
    EMIT("} ");
    return;
  }
  case SM_OP_ICMP: {
    EMIT("%s = select(%s, %s, icmp(%uu, %s, 0u, %s)); ", reg_dst(t, REG_D(w)).s, op_b(t, in).s, reg(t, REG_A(w)).s,
         BITS(w, 49, 3), op_c(t, in).s, BIT(w, 48) ? "true" : "false");
    return;
  }
  case SM_OP_IMUL:
  case SM_OP_IMUL32I: {
    const bool is32i = in->op == SM_OP_IMUL32I;
    const bool sa = is32i ? BIT(w, 55) != 0 : BIT(w, 41) != 0;
    const bool high = is32i ? BIT(w, 53) != 0 : BIT(w, 39) != 0;
    EMIT("%s = mul64(%s, %s, %s)[%u]; ", reg_dst(t, REG_D(w)).s, reg(t, REG_A(w)).s, op_b(t, in).s, sa ? "true" : "false",
         high ? 1u : 0u);
    return;
  }
  case SM_OP_IMAD: {
    const Ex a = reg(t, REG_A(w)), b = op_b(t, in), c = op_c(t, in);
    EMIT("{ var p = mul64(%s, %s, %s); %s %s = p[%u] + %s%s; } ", a.s, b.s, BIT(w, 53) ? "true" : "false",
         BIT(w, 51) ? "p = neg64(p);" : "", reg_dst(t, REG_D(w)).s, BIT(w, 54) ? 1u : 0u, BIT(w, 52) ? "0u - " : "", c.s);
    return;
  }
  case SM_OP_XMAD: {
    Ex b, c;
    bool psl, mrg, b_hi, x;
    uint32_t cmode;
    switch (in->form) {
    case SM_FORM_REG:
      b = reg(t, REG_B(w)); c = reg(t, REG_C(w));
      psl = BIT(w, 36) != 0; mrg = BIT(w, 37) != 0; b_hi = BIT(w, 35) != 0; cmode = BITS(w, 50, 3);
      x = BIT(w, XMAD_X_BIT) != 0;
      break;
    case SM_FORM_CBUF:
      b = cbuf(t, in->cbuf, in->imm); c = reg(t, REG_C(w));
      psl = BIT(w, 55) != 0; mrg = BIT(w, 56) != 0; b_hi = BIT(w, 52) != 0; cmode = BITS(w, 50, 2);
      x = BIT(w, XMAD_CBUF_X_BIT) != 0;
      break;
    case SM_FORM_IMM:
      b = ex("0x%xu", in->imm); c = reg(t, REG_C(w));
      psl = BIT(w, 36) != 0; mrg = BIT(w, 37) != 0; b_hi = false; cmode = BITS(w, 50, 3);
      x = BIT(w, XMAD_X_BIT) != 0;
      break;
    default:
      b = reg(t, REG_C(w)); c = cbuf(t, in->cbuf, in->imm);
      psl = false; mrg = false; b_hi = BIT(w, 52) != 0; cmode = BITS(w, 50, 2);
      x = BIT(w, XMAD_CBUF_X_BIT) != 0;
      break;
    }
    const bool a_hi = BIT(w, 53) != 0;
    EMIT("{ let a = %s; let b = %s; let c = %s; ", reg(t, REG_A(w)).s, b.s, c.s);
    const char *pa = BIT(w, XMAD_SIGNED_A_BIT) ? (a_hi ? "u32(i32(a) >> 16u)" : "u32(i32(a << 16u) >> 16u)")
                                               : (a_hi ? "(a >> 16u)" : "(a & 0xffffu)");
    const char *pb = BIT(w, XMAD_SIGNED_B_BIT) ? (b_hi ? "u32(i32(b) >> 16u)" : "u32(i32(b << 16u) >> 16u)")
                                               : (b_hi ? "(b >> 16u)" : "(b & 0xffffu)");
    EMIT("var pr = %s * %s; ", pa, pb);
    if (psl) EMIT("pr = pr << 16u; ");
    switch (cmode) {
    case XMAD_CLO: EMIT("let cv = c & 0xffffu; "); break;
    case XMAD_CHI: EMIT("let cv = c >> 16u; "); break;
    case XMAD_CSFU:
      EMIT("let pa = %s; let pb = %s; "
           "let cv = c - select(0u, ((pa >> 31u) + (pb >> 31u)) << 16u, pa != 0u && pb != 0u); ", pa, pb);
      break;
    case XMAD_CBCC: EMIT("let cv = c + (b << 16u); "); break;
    default: EMIT("let cv = c; "); break;
    }
    const bool cc = BIT(w, SM_CC_BIT) != 0;
    if (x || cc) {
      EMIT("let s1 = pr + cv; let s = s1 + %s; var r = s; ", x ? "select(0u, 1u, ccc)" : "0u");
      if (cc) set_cc_from_add(t, "pr", "cv"); /* of the addition, before .MRG */
    } else {
      EMIT("var r = pr + cv; ");
    }
    if (mrg) EMIT("r = (r & 0xffffu) | (b << 16u); ");
    EMIT("%s = r; } ", reg_dst(t, REG_D(w)).s);
    return;
  }
  case SM_OP_LOP: {
    EMIT("{ let r = lop(%uu, %s ^ 0x%xu, %s ^ 0x%xu); ", BITS(w, 41, 2), reg(t, REG_A(w)).s,
         BIT(w, 39) ? 0xffffffffu : 0u, op_b(t, in).s, BIT(w, 40) ? 0xffffffffu : 0u);
    set_pred(t, BITS(w, 48, 3), lop_test(BITS(w, LOP_TEST_BIT, 2)));
    if (BIT(w, 47)) EMIT("ccz = r == 0u; ccs = (r >> 31u) != 0u; ");
    EMIT("%s = r; } ", reg_dst(t, REG_D(w)).s);
    return;
  }
  case SM_OP_LOP32I: {
    EMIT("{ let r = lop(%uu, %s ^ 0x%xu, 0x%xu); ", BITS(w, 53, 2), reg(t, REG_A(w)).s, BIT(w, 55) ? 0xffffffffu : 0u,
         BIT(w, 56) ? ~in->imm : in->imm);
    if (BIT(w, 52)) EMIT("ccz = r == 0u; ccs = (r >> 31u) != 0u; ");
    EMIT("%s = r; } ", reg_dst(t, REG_D(w)).s);
    return;
  }
  case SM_OP_LOP3: {
    const uint32_t lut = in->form == SM_FORM_REG ? BITS(w, 28, 8) : BITS(w, 48, 8);
    const uint32_t pd = in->form == SM_FORM_REG ? BITS(w, 48, 3) : SM_PT; /* the LUT is there in the others */
    const bool cc = BIT(w, SM_CC_BIT) != 0, plain = pd == SM_PT && !cc;
    const Ex b = op_b(t, in);
    if (plain) EMIT("%s = ", reg_dst(t, REG_D(w)).s);
    else EMIT("{ let r = ");
    EMIT("lop3(%uu, %s, %s, %s); ", lut, reg(t, REG_A(w)).s, b.s, reg(t, REG_C(w)).s);
    if (plain) return;
    set_pred(t, pd, lop_test(BITS(w, LOP3_TEST_BIT, 2)));
    if (cc) EMIT("ccz = r == 0u; ccs = (r >> 31u) != 0u; ");
    EMIT("%s = r; } ", reg_dst(t, REG_D(w)).s);
    return;
  }
  case SM_OP_SHL: {
    EMIT("%s = shl_(%s, %s%s); ", reg_dst(t, REG_D(w)).s, reg(t, REG_A(w)).s, op_b(t, in).s, BIT(w, 39) ? " & 31u" : "");
    return;
  }
  case SM_OP_SHR: {
    const Ex a = reg(t, REG_A(w)), v = BIT(w, SHR_BREV_BIT) ? ex("reverseBits(%s)", a.s) : a;
    EMIT("%s = shr_(%s, %s%s, %s); ", reg_dst(t, REG_D(w)).s, v.s, op_b(t, in).s,
         BIT(w, 39) ? " & 31u" : "", BIT(w, 48) ? "true" : "false");
    return;
  }
  case SM_OP_LEA:
  case SM_OP_LEA_HI: {
    const Sm_Lea f = sm_lea_fields(in);
    const Ex a = reg(t, REG_A(w)), b = op_b(t, in);
    if (in->op == SM_OP_LEA && !f.cc && !f.x && !(f.neg && f.pd != SM_PT)) {
      EMIT("{ var x = %s << %uu; %s let s = x + %s; ", a.s, f.shift, f.neg ? "x = 0u - x;" : "", b.s);
      set_pred(t, f.pd, "s < x");
      EMIT("%s = s; } ", reg_dst(t, REG_D(w)).s);
      return;
    }
    const Ex c = in->op == SM_OP_LEA_HI ? reg(t, REG_C(w)) : a;
    if (in->op == SM_OP_LEA) EMIT("{ let v = %s << %uu; ", a.s, f.shift);
    else if (f.shift) EMIT("{ let v = (%s << %uu) | (%s >> %uu); ", c.s, f.shift, a.s, 32u - f.shift);
    else EMIT("{ let v = %s; ", c.s);
    EMIT("let xv = %sv; let bv = %s; let s1 = xv + bv; let s = s1 + %s; let r = s; ", f.neg ? "~" : "", b.s,
         f.x ? "select(0u, 1u, ccc)" : f.neg ? "1u" : "0u");
    set_pred(t, f.pd, "s1 < xv || s < s1");
    if (f.cc) set_cc_from_add(t, "xv", "bv");
    EMIT("%s = r; } ", reg_dst(t, REG_D(w)).s);
    return;
  }
  case SM_OP_VMAD: {
    const Sm_Vmad f = sm_vmad_fields(w);
    const Sm_Vmnmx p = f.parts;
    const Ex x = ex("vpart_(%s, %uu, %uu, %s)", reg(t, REG_A(w)).s, p.a_bits, p.a_shift, p.a_signed ? "true" : "false");
    const char *b_signed = p.b_signed ? "true" : "false";
    const Ex y = p.b_reg ? ex("vpart_(%s, %uu, %uu, %s)", reg(t, REG_B(w)).s, p.b_bits, p.b_shift, b_signed)
                         : ex("vpart_(%uu, 16u, 0u, %s)", BITS(w, 20, 16), b_signed);
    EMIT("%s = vmad_(%s, %s, %s, %s, %uu, %s); ", reg_dst(t, REG_D(w)).s, x.s, y.s, reg(t, REG_C(w)).s,
         p.a_signed || p.b_signed ? "true" : "false", f.shift, f.sat ? "true" : "false");
    return;
  }
  case SM_OP_VMNMX: {
    const Sm_Vmnmx f = sm_vmnmx_fields(w);
    const Ex a = reg(t, REG_A(w)), c = reg(t, REG_C(w));
    const Ex y = f.b_reg ? ex("vpart_(%s, %uu, %uu, %s)", reg(t, BITS(w, 20, 8)).s, f.b_bits, f.b_shift,
                              f.b_signed ? "true" : "false")
                         : ex("vpart_(%uu, 16u, 0u, %s)", BITS(w, 20, 16), f.b_signed ? "true" : "false");
    EMIT("%s = vmnmx_(vpart_(%s, %uu, %uu, %s), %s, %s, %s, %s, %uu); ", reg_dst(t, REG_D(w)).s, a.s, f.a_bits,
         f.a_shift, f.a_signed ? "true" : "false", y.s, c.s, f.a_signed || f.b_signed ? "true" : "false",
         f.mx ? "true" : "false", f.op);
    return;
  }
  case SM_OP_SHF: {
    const Sm_Shf f = sm_shf_fields(w);
    EMIT("%s = shf_(%s, %s, %s, %s, %s, %s, %s, %s); ", reg_dst(t, REG_D(w)).s, reg(t, REG_A(w)).s, op_b(t, in).s,
         reg(t, REG_C(w)).s, f.left ? "true" : "false", f.wrap ? "true" : "false", f.wide ? "true" : "false",
         f.is_signed ? "true" : "false", f.high ? "true" : "false");
    return;
  }
  case SM_OP_BFE: {
    EMIT("%s = bfe_(%s, %s, %s, %s); ", reg_dst(t, REG_D(w)).s, reg(t, REG_A(w)).s, op_b(t, in).s,
         BIT(w, 48) ? "true" : "false", BIT(w, 40) ? "true" : "false");
    return;
  }
  case SM_OP_BFI: {
    EMIT("%s = bfi_(%s, %s, %s); ", reg_dst(t, REG_D(w)).s, reg(t, REG_A(w)).s, op_b(t, in).s, op_c(t, in).s);
    return;
  }
  case SM_OP_POPC: {
    EMIT("%s = countOneBits(%s ^ 0x%xu); ", reg_dst(t, REG_D(w)).s, op_b(t, in).s, BIT(w, 40) ? 0xffffffffu : 0u);
    return;
  }
  case SM_OP_FLO: {
    EMIT("%s = flo_(%s ^ 0x%xu, %s, %s); ", reg_dst(t, REG_D(w)).s, op_b(t, in).s, BIT(w, 40) ? 0xffffffffu : 0u,
         BIT(w, 48) ? "true" : "false", BIT(w, 41) ? "true" : "false");
    return;
  }
  case SM_OP_PRMT: {
    EMIT("%s = prmt_(%s, %s, %s); ", reg_dst(t, REG_D(w)).s, reg(t, REG_A(w)).s, op_b(t, in).s, op_c(t, in).s);
    return;
  }
  case SM_OP_SEL: {
    EMIT("%s = select(%s, %s, %s); ", reg_dst(t, REG_D(w)).s, op_b(t, in).s, reg(t, REG_A(w)).s,
         pred(BITS(w, 39, 3), BIT(w, 42)).s);
    return;
  }
  case SM_OP_MOV:
  case SM_OP_MOV32I: {
    const Ex b = in->op == SM_OP_MOV32I ? ex("0x%xu", in->imm) : op_b(t, in);
    EMIT("%s = %s; ", reg_dst(t, REG_D(w)).s, b.s);
    return;
  }
  case SM_OP_PSETP: {
    EMIT("{ let ab = bop(%uu, %s, %s); let pc_ = %s; ", BITS(w, 24, 2), pred(BITS(w, 12, 3), BIT(w, 15)).s,
         pred(BITS(w, 29, 3), BIT(w, 32)).s, pred(BITS(w, 39, 3), BIT(w, 42)).s);
    set_pred(t, BITS(w, 3, 3), ex("bop(%uu, ab, pc_)", BITS(w, 45, 2)).s);
    set_pred(t, BITS(w, 0, 3), ex("bop(%uu, !ab, pc_)", BITS(w, 45, 2)).s);
    EMIT("} ");
    return;
  }
  case SM_OP_PSET:
    if (BIT(w, SET_CC_BIT)) EMIT("{ let r = ");
    else EMIT("%s = ", reg_dst(t, REG_D(w)).s);
    EMIT("select(0u, 0x%xu, bop(%uu, bop(%uu, %s, %s), %s)); ",
         BIT(w, 44) ? F32_ONE : 0xffffffffu, BITS(w, 45, 2), BITS(w, 24, 2), pred(BITS(w, 12, 3), BIT(w, 15)).s,
         pred(BITS(w, 29, 3), BIT(w, 32)).s, pred(BITS(w, 39, 3), BIT(w, 42)).s);
    if (BIT(w, SET_CC_BIT)) {
      EMIT("%s = r; ", reg_dst(t, REG_D(w)).s);
      set_cc_from_set(t, w);
      EMIT("} ");
    }
    return;
  case SM_OP_CSET:
    EMIT("%s = select(0u, 0x%xu, bop(%uu, %s, %s)); ", reg_dst(t, REG_D(w)).s, BIT(w, 44) ? F32_ONE : 0xffffffffu,
         BITS(w, 45, 2), cc_test(BITS(w, 8, 5)).s, pred(BITS(w, 39, 3), BIT(w, 42)).s);
    return;
  case SM_OP_P2R: {
    const uint32_t shift = BITS(w, 41, 2) * 8u;
    EMIT("{ var bits = 0u; ");
    for (uint32_t i = 0; i < 7u; i++) EMIT("if (p%u) { bits = bits | %uu; } ", i, 1u << i);
    EMIT("let b = %s; %s = (%s & ~(b << %uu)) | ((bits & b) << %uu); } ", op_b(t, in).s, reg_dst(t, REG_D(w)).s,
         reg(t, REG_A(w)).s, shift, shift);
    return;
  }
  case SM_OP_R2P: {
    const uint32_t shift = BITS(w, 41, 2) * 8u;
    EMIT("{ let v = %s >> %uu; let b = %s; ", reg(t, REG_A(w)).s, shift, op_b(t, in).s);
    for (uint32_t i = 0; i < 7u; i++) EMIT("if ((b & %uu) != 0u) { p%u = ((v >> %uu) & 1u) != 0u; } ", 1u << i, i, i);
    EMIT("} ");
    return;
  }
  case SM_OP_CSETP: {
    EMIT("{ let cm = %s; let pc_ = %s; ", cc_test(BITS(w, 8, 5)).s, pred(BITS(w, 39, 3), BIT(w, 42)).s);
    set_pred(t, BITS(w, 3, 3), ex("bop(%uu, cm, pc_)", BITS(w, 45, 2)).s);
    set_pred(t, BITS(w, 0, 3), ex("bop(%uu, !cm, pc_)", BITS(w, 45, 2)).s);
    EMIT("} ");
    return;
  }
  case SM_OP_S2R:
  case SM_OP_CS2R: {
    const char *v;
    if (t->compute) {
      switch (BITS(w, 20, 8)) {
      case 0x00: v = "(lidx & 31u)"; break;
      case 0x20: v = "(lid.x | (lid.y << 16u) | (lid.z << 26u))"; break;
      case 0x21: v = "lid.x"; break;
      case 0x22: v = "lid.y"; break;
      case 0x23: v = "lid.z"; break;
      case 0x25: v = "wid.x"; break;
      case 0x26: v = "wid.y"; break;
      case 0x27: v = "wid.z"; break;
      case 0x38: v = "(1u << (lidx & 31u))"; break;
      case 0x39: v = "((1u << (lidx & 31u)) - 1u)"; break;
      case 0x3a: v = "((2u << (lidx & 31u)) - 1u)"; break;
      case 0x3b: v = "(~((2u << (lidx & 31u)) - 1u))"; break;
      case 0x3c: v = "(~((1u << (lidx & 31u)) - 1u))"; break;
      default: v = "0u"; break;
      }
      EMIT("%s = %s; ", reg_dst(t, REG_D(w)).s, v);
      return;
    }
    switch (BITS(w, 20, 8)) {
    case 0x00: v = "ql"; break;
    case 0x12: v = "0x3f800000u"; break;
    case 0x38: v = "(1u << ql)"; break;
    case 0x39: v = "((1u << ql) - 1u)"; break;
    case 0x3a: v = "((2u << ql) - 1u)"; break;
    case 0x3b: v = "(~((2u << ql) - 1u))"; break;
    case 0x3c: v = "(~((1u << ql) - 1u))"; break;
    default: v = "0u"; break;
    }
    EMIT("%s = %s; ", reg_dst(t, REG_D(w)).s, v);
    return;
  }
  case SM_OP_VOTE: {
    if (t->compute) {
      emit_vote_subgroup(t, in);
      return;
    }
    const Ex v = pred(BITS(w, 39, 3), BIT(w, 42));
    EMIT("{ let v = %s; %s = select(0u, 1u << ql, v); ", v.s, reg_dst(t, REG_D(w)).s);
    set_pred(t, BITS(w, 45, 3), BITS(w, 48, 2) <= 1u ? "v" : "true");
    EMIT("} ");
    return;
  }
  case SM_OP_SHFL:
    if (t->compute) emit_shfl_subgroup(t, in);
    else emit_shfl(t, in);
    return;
  case SM_OP_IPA: emit_ipa(t, in); return;
  case SM_OP_LDC: EMIT("{ "); emit_ldc(t, in); EMIT("} "); return;
  case SM_OP_LDL:
  case SM_OP_STL: EMIT("{ "); emit_local(t, in); EMIT("} "); return;
  case SM_OP_OUT: EMIT("%s = 0u; ", reg_dst(t, REG_D(w)).s); return;
  case SM_OP_TEXS: EMIT("{ "); emit_texs(t, in, pc); EMIT("} "); return;
  case SM_OP_TLDS: EMIT("{ "); emit_tlds(t, in, pc); EMIT("} "); return;
  case SM_OP_TLD4S: EMIT("{ "); emit_tld4s(t, in, pc); EMIT("} "); return;
  case SM_OP_TEX:
  case SM_OP_TEX_B:
  case SM_OP_TLD:
  case SM_OP_TLD4:
  case SM_OP_TXD:
  case SM_OP_TXQ:
  case SM_OP_TMML:
  case SM_OP_TLD_B:
  case SM_OP_TLD4_B:
  case SM_OP_TXD_B:
  case SM_OP_TXQ_B:
  case SM_OP_TMML_B: EMIT("{ "); emit_tex_vector(t, in, pc); EMIT("} "); return;
  case SM_OP_AL2P: EMIT("%s = %s + 0x%xu; ", reg_dst(t, REG_D(w)).s, reg(t, REG_A(w)).s, sm_al2p_offset(w)); return;
  case SM_OP_ALD:
    if (t->vertex) emit_ald(t, in);
    else fail(t, "ALD in a pixel program");
    return;
  case SM_OP_AST:
    if (t->vertex) emit_ast(t, in);
    else fail(t, "AST in a pixel program");
    return;
  case SM_OP_LDG: if (t->compute) emit_gmem(t, in); else emit_ldg(t, in, pc); return;
  case SM_OP_SURED: /* the GPU has it in image passes only; else it is dropped */
    if (t->d->image_store) emit_image_store(t, in);
    return;
  case SM_OP_SUST:
  case SM_OP_SULD:
  case SM_OP_SUATOM:
    /* The CPU path goes through texture headers. A pixel program still
     * draws, without its images: stores are dropped, as untraced global
     * ones, and loads read 0. An image pass's stores go to its buffer, a
     * compute program's to storage textures. */
    if (t->compute && in->op == SM_OP_SUST) {
      emit_compute_store(t, in, pc);
      return;
    }
    if (t->compute || t->vertex) {
      fail(t, "surface access (%s)", sm_op_name((Sm_Op)in->op));
      return;
    }
    if (in->op != SM_OP_SUST) emit_surface_zero(t, in);
    else if (t->d->image_store) emit_image_store(t, in);
    return;
  case SM_OP_ATOMS:
  case SM_OP_ATOMS_CAS:
    if (t->compute) emit_shared_atomic(t, in);
    else fail(t, "shared memory outside a compute program");
    return;
  case SM_OP_ATOM_CAS:
    if (t->compute || (t->windows && !t->vertex)) emit_atom_cas(t, in); /* else dropped, as ATOM below */
    return;
  case SM_OP_ATOM:
  case SM_OP_RED:
    /* A pixel program in window mode updates its mirrors; other graphics
     * programs have no global memory here: the update is dropped, as
     * before they decoded. */
    if (t->compute) emit_atom(t, in);
    else if (t->windows && !t->vertex) emit_window_atom(t, in);
    return;
  case SM_OP_STG:
    /* A pixel program's global stores go to its mirrors in window mode;
     * else they are dropped, as its ATOM / RED: the draw renders
     * (wgsl_find_pixel_globals). */
    if (t->compute) emit_gmem(t, in);
    else if (t->vertex) fail(t, "global memory (STG)");
    else if (t->windows) emit_ldg(t, in, pc);
    return;
  case SM_OP_KIL_HELPER:
    t->kill_helpers = true;
    EMIT("kd = true; ");
    return;
  case SM_OP_LD:
  case SM_OP_ST:
    if (t->compute) emit_gmem(t, in);
    else fail(t, "global memory (%s)", sm_op_name((Sm_Op)in->op));
    return;
  default:
    /* NOP, SCHED, BARRIER and unknown words: nothing (as the interpreter). */
    return;
  }
}

/* ---- control flow ------------------------------------------------- */

static bool is_control(uint16_t op) {
  switch ((Sm_Op)op) {
  case SM_OP_BRA: case SM_OP_BRX: case SM_OP_SYNC: case SM_OP_BRK: case SM_OP_CONT: case SM_OP_CAL: case SM_OP_RET:
  case SM_OP_EXIT: case SM_OP_KIL:
    return true;
  default:
    return false;
  }
}

static uint32_t norm_pc(uint32_t pc) { return pc % 4u == 0 ? pc + 1u : pc; }

/* BAR.SYNC (not DEPBAR, which shares SM_OP_BARRIER and does nothing here). */
static bool is_bar_sync(const Sm_Insn *in) {
  return in->op == SM_OP_BARRIER && ((uint32_t)(in->raw >> 48) & SM_LDST_SPACE_MASK) == SM_BAR_OPCODE;
}

static bool is_flow(uint16_t op) {
  switch ((Sm_Op)op) {
  case SM_OP_BRA: case SM_OP_BRX: case SM_OP_SSY: case SM_OP_SYNC: case SM_OP_PBK: case SM_OP_BRK: case SM_OP_PCNT:
  case SM_OP_CONT: case SM_OP_CAL: case SM_OP_RET:
    return true;
  default:
    return false;
  }
}

/* A control transfer some lanes may take and others not: predicated, on a
 * condition code (control_guard's), or to an address in a register. */
static bool is_conditional_flow(const Sm_Insn *in) {
  return is_flow(in->op) && (in->op == SM_OP_BRX || in->pred != SM_PT ||
                             (sm_tests_cc(in->op) && (in->raw & SM_CC_TEST_MASK) != SM_CC_TRUE));
}

/* Marks reachable words and basic-block leaders. Flow-stack targets
 * (SSY/PBK/PCNT) and return addresses are reached through SYNC/BRK/CONT/
 * RET, so they are leaders too. */
static void find_blocks(Tr *t) {
  const Sm_Program *p = t->p;
  uint32_t work[SM_MAX_WORDS];
  uint32_t top = 0;
  const uint32_t start = norm_pc(1u);
  if (start >= p->word_count) return;
  t->leader[start] = true;
  work[top++] = start;
  while (top > 0) {
    uint32_t pc = work[--top];
    while (pc < p->word_count && !t->reached[pc]) {
      t->reached[pc] = true;
      const Sm_Insn *in = &p->insns[pc];
      const uint32_t next = norm_pc(in->next);
      uint32_t targets[2];
      uint32_t nt = 0;
      switch ((Sm_Op)in->op) {
      case SM_OP_BRA: case SM_OP_SSY: case SM_OP_PBK: case SM_OP_PCNT: case SM_OP_CAL:
        if (in->target >= 0) targets[nt++] = norm_pc((uint32_t)in->target);
        break;
      default: break;
      }
      if ((is_control(in->op) || (t->compute && is_bar_sync(in))) && next < p->word_count) {
        t->leader[next] = true;
        if (!t->reached[next] && top < SM_MAX_WORDS) work[top++] = next;
      }
      for (uint32_t i = 0; i < nt; i++) {
        if (targets[i] >= p->word_count) continue;
        t->leader[targets[i]] = true;
        if (!t->reached[targets[i]] && top < SM_MAX_WORDS) work[top++] = targets[i];
      }
      if (in->op == SM_OP_BRX) {
        t->indirect = true;
        /* Jump tables read at draw time (wgsl_resolve_brx): their targets are the blocks. */
        for (uint32_t k = 0; t->d->brx_known && k < t->d->brx_target_count; k++) {
          const uint32_t to = t->d->brx_target[k];
          if (to >= p->word_count) continue;
          t->leader[to] = true;
          if (!t->reached[to] && top < SM_MAX_WORDS) work[top++] = to;
        }
      }
      if (in->op == SM_OP_EXIT && in->pred == SM_PT) break; /* unconditional: nothing falls through */
      if (in->op == SM_OP_BRA && !is_conditional_flow(in)) break;
      pc = next;
      if (pc < p->word_count && t->leader[pc]) break;
    }
  }
}

/* BRX targets come from a jump table in a constant buffer, unknown here:
 * once one is reachable, every bundle's first instruction becomes a block
 * (the tables point at bundle starts, emit_control). Its other two run on
 * from it: one block per instruction word made Tears of the Kingdom's
 * Hebra vertex programs switches of ~2,500 cases, 152 s to compile on an
 * M1 (one per bundle: 14 s). */
#define BUNDLE_WORDS 4u
static void find_indirect_blocks(Tr *t) {
  if (!t->indirect || t->d->brx_known) return;
  for (uint32_t pc = 0; pc < t->p->word_count; pc++) {
    if (pc % BUNDLE_WORDS == 0) continue; /* scheduling words */
    if (pc % BUNDLE_WORDS == 1u) t->leader[pc] = true;
    t->reached[pc] = true;
  }
}

/* The guard of a control instruction (predicate and, where tested, CC). */
static Ex control_guard(const Sm_Insn *in) {
  const Ex p = pred(in->pred & 7u, in->pred & 8u);
  const uint32_t cond = (uint32_t)(in->raw & SM_CC_TEST_MASK);
  if (!sm_tests_cc(in->op) || cond == SM_CC_TRUE) return p;
  return ex("(%s && %s)", p.s, cc_test(cond).s);
}

static void emit_pop(Tr *t, uint32_t kind, bool keep) {
  EMIT("pc = %uu; loop { if (fsd == 0u) { break; } if (fsk[fsd - 1u] == %uu) { pc = fst[fsd - 1u]; %s break; } "
       "fsd = fsd - 1u; } ",
       PC_FAULT, kind, keep ? "" : "fsd = fsd - 1u;");
}

static void emit_control(Tr *t, const Sm_Insn *in) {
  const Ex g = control_guard(in);
  const uint32_t next = norm_pc(in->next);
  switch ((Sm_Op)in->op) {
  case SM_OP_BRA:
    if (in->target < 0) {
      fail(t, "BRA through a constant buffer");
      return;
    }
    EMIT("if (%s) { pc = %uu; } else { pc = %uu; } ", g.s, norm_pc((uint32_t)in->target), next);
    return;
  case SM_OP_BRX: {
    /* word = this + 1 + (Ra + imm) / 8 (sm_brx_target). Jump tables point
     * at bundle starts - the scheduling word, which the interpreter runs as
     * a no-op - so such a target goes on to the bundle's first instruction
     * (norm_pc); any other non-instruction word faults through the switch's
     * default. */
    const uint32_t index = (uint32_t)(in - t->p->insns);
    const Ex a = reg(t, (uint32_t)(in->raw >> 8));
    EMIT("if (%s) { let bo = bitcast<i32>(%s) + %d; if ((bo & 7) != 0) { pc = %uu; } else { "
         "let tw = bitcast<u32>(%d + (bo >> 3)); pc = select(tw, tw + 1u, (tw & 3u) == 0u); } } else { pc = %uu; } ",
         g.s, a.s, (int32_t)in->imm, PC_FAULT, (int32_t)index + 1, next);
    return;
  }
  case SM_OP_SYNC:
  case SM_OP_BRK:
  case SM_OP_CONT: {
    const uint32_t kind = in->op == SM_OP_SYNC ? STACK_SSY : (in->op == SM_OP_BRK ? STACK_PBK : STACK_PCNT);
    EMIT("if (%s) { ", g.s);
    emit_pop(t, kind, in->op == SM_OP_CONT);
    EMIT("} else { pc = %uu; } ", next);
    return;
  }
  case SM_OP_CAL:
    if (in->target < 0) {
      fail(t, "CAL through a constant buffer");
      return;
    }
    EMIT("if (csd >= %uu) { pc = %uu; } else { cst[csd] = %uu; csd = csd + 1u; pc = %uu; } ", SM_STACK_DEPTH, PC_FAULT,
         next, norm_pc((uint32_t)in->target));
    return;
  case SM_OP_RET:
    EMIT("if (%s) { if (csd == 0u) { pc = %uu; } else { csd = csd - 1u; pc = cst[csd]; } } else { pc = %uu; } ", g.s,
         PC_DONE, next);
    return;
  case SM_OP_EXIT:
    EMIT("if (%s) { pc = %uu; } else { pc = %uu; } ", g.s, PC_DONE, next);
    return;
  case SM_OP_KIL:
    EMIT("if (%s) { pc = %uu; } else { pc = %uu; } ", g.s, PC_KILL, next);
    return;
  default: return;
  }
}

static void emit_flow_push(Tr *t, const Sm_Insn *in) {
  const uint32_t kind = in->op == SM_OP_SSY ? STACK_SSY : (in->op == SM_OP_PBK ? STACK_PBK : STACK_PCNT);
  if (in->target < 0) {
    fail(t, "flow target through a constant buffer");
    return;
  }
  EMIT("if (fsd < %uu) { fsk[fsd] = %uu; fst[fsd] = %uu; fsd = fsd + 1u; } else { pc = %uu; break; } ", FLOW_DEPTH, kind,
       norm_pc((uint32_t)in->target), PC_FAULT);
}

/* Straight-line programs: each block's ending EXIT / KIL leaves the
 * enclosing `loop { ... break; }`. Returns false once nothing after it can
 * run (an unconditional end). */
static bool emit_straight_end(Tr *t, const Sm_Insn *in) {
  const Ex g = control_guard(in);
  const bool always = !strcmp(g.s, "true");
  /* An image pass holds no `discard` in its loop: Apple's compiler has
   * drawn nothing from such a loop (structured flow, below), and here an
   * empty image would be the only sign. */
  const bool kill = in->op == SM_OP_KIL && !t->vertex, held = kill && t->d->image_store;
  if (held) t->kill_helpers = true;
  const char *leave = held ? "kd = true; break;" : kill ? "discard; break;" : "break;";
  if (!always) t->uniform_flow = false;
  if (always) EMIT("%s ", leave);
  else EMIT("if (%s) { %s } ", g.s, leave);
  return !always;
}

/* One instruction that is not control flow, under its predicate. */
static void emit_plain(Tr *t, const Sm_Insn *in, uint32_t pc) {
  if (in->op == SM_OP_SCHED || in->op == SM_OP_NOP || in->op == SM_OP_BARRIER || in->op == SM_OP_INVALID) return;
  const uint32_t pr = in->pred & 7u, neg = in->pred & 8u;
  if (pr == SM_PT && neg) return;
  if (pr == SM_PT) {
    emit_insn(t, in, pc);
  } else {
    EMIT("if (%s) { ", pred(pr, neg).s);
    t->guarded = true;
    emit_insn(t, in, pc);
    t->guarded = false;
    EMIT("} ");
  }
  EMIT("\n      ");
}

/* The dispatch loop is one flat switch. Nested by groups of 64 pcs
 * (switch (pc >> 6u), then on pc or pc & 63u) Apple's compiler took a
 * third less time over a ~900-case program, but under macOS 13 on an M1
 * it miscompiled the result (wgsl_test's brx_nested faults on Metal and
 * passes on SwiftShader), so it stays flat. */
static void emit_block(Tr *t, uint32_t start) {
  const Sm_Program *p = t->p;
  if (t->straight) EMIT("    ");
  else EMIT("    case %uu: {\n      ", start);
  uint32_t pc = start;
  for (;;) {
    if (pc >= p->word_count) {
      EMIT("pc = %uu; ", PC_FAULT);
      break;
    }
    const Sm_Insn *in = &p->insns[pc];
    if (is_control(in->op)) {
      if (t->straight) t->straight_live = emit_straight_end(t, in);
      else emit_control(t, in);
      break;
    }
    if (t->compute && is_bar_sync(in)) {
      /* The phase ends here; the workgroup meets at the barrier outside the
       * dispatch loop (uniform control flow), then resumes at `next`. */
      const uint32_t next = norm_pc(in->next);
      if ((in->pred & 7u) != SM_PT || (in->pred & 8u)) fail(t, "predicated BAR");
      EMIT("pc = %uu; bar = true; ", next >= p->word_count ? PC_FAULT : next);
      break;
    }
    if (in->op == SM_OP_SSY || in->op == SM_OP_PBK || in->op == SM_OP_PCNT) emit_flow_push(t, in);
    else emit_plain(t, in, pc);
    const uint32_t next = norm_pc(in->next);
    if (next >= p->word_count || t->leader[next]) {
      if (t->straight) {
        if (next >= p->word_count) {
          EMIT(t->vertex ? "break; " : "discard; break; ");
          t->straight_live = false;
        }
      } else {
        EMIT("pc = %uu; ", next >= p->word_count ? PC_FAULT : next);
      }
      break;
    }
    pc = next;
  }
  EMIT(t->straight ? "\n" : "\n    }\n");
}

/* ---- structured control flow -------------------------------------- */

/* Branches as WGSL `if` and `loop` rather than the dispatch loop, where the
 * program's control flow allows. The GPU's compiler takes about twice as
 * long over a dispatch loop: Mario Kart 8 Deluxe's 152 KiB pixel shader of
 * 172 blocks, 2.2 s; the same code without the loop, 0.9 s. Every program
 * with a branch was one.
 *
 * - The flow stack (SSY/PBK/PCNT pushes, SYNC/BRK/CONT pops) is followed
 *   here: each block is reached with one stack, so each pop goes to one
 *   block. A block reached with two stacks, CAL/RET, BRX, compute
 *   programs: the dispatch loop.
 * - Loops are the natural loops of back edges (the header dominates the
 *   edge's source); each leaves to one block, its exit, or only ends the
 *   program.
 * - A region - the program, or a loop's body with each inner loop as one
 *   node - is emitted along its nodes' immediate post-dominators: a two-way
 *   branch is `if (g) { ... } else { ... }` whose arms run up to that
 *   post-dominator; an edge to the loop's header is `continue`, to its
 *   exit `break`. A block both arms reach is emitted in each (within a
 *   budget); a region that still misses a block falls back.
 * - EXIT leaves the outermost `loop { ... }` (as straight programs do);
 *   inside a loop it sets `xd` and breaks, each loop passing that on. KIL
 *   and faults set `xf` too, and a pixel program discards after the
 *   outermost loop: Apple's GPU compiler (through Tint) drew nothing at all
 *   from a loop holding a `discard`, even one never reached.
 * VOLAND_WGSL_DISPATCH (environment): the dispatch loop for every program. */

#define SC_MAX_BLOCKS 1024u
#define SC_MAX_LOOPS 64u
#define SC_MAX_ENTRIES 512u /* distinct flow-stack entries */
#define SC_MAX_BACK_EDGES 256u
#define SC_NONE 0xffffu
#define SC_EMPTY 0xfffeu /* the empty flow stack */
/* Successors past the blocks: the program's ends. */
#define SC_EXIT (SC_MAX_BLOCKS + 0u)
#define SC_KILL (SC_MAX_BLOCKS + 1u)
#define SC_FAULT (SC_MAX_BLOCKS + 2u)
/* Region node ids: blocks, then each loop as one node of the region around
 * it, then each region's sink (0: the program's, 1 + l: loop l's). */
#define SC_LOOP_NODE(l) (SC_MAX_BLOCKS + (l))
#define SC_SINK(r) (SC_MAX_BLOCKS + SC_MAX_LOOPS + (r))
#define SC_IDS (SC_MAX_BLOCKS + 2u * SC_MAX_LOOPS + 1u)
#define SC_MAX_DEPTH 160u /* nested ifs and loops */
#define SC_DUP_INSNS 512u /* instructions emitted again (blocks both arms of a branch reach) */
#define SC_MEMBER_WORDS (SC_MAX_BLOCKS / 32u)
#define SC_MAX_MSUCC (WGSL_MAX_BRX_TARGETS + 2u * WGSL_MAX_BRX) /* BRX successor lists in all */

/* Where an edge leads in its region. */
enum { SC_TO_NODE, SC_TO_EXIT, SC_TO_KILL, SC_TO_FAULT, SC_TO_CONTINUE, SC_TO_BREAK, SC_TO_NOTHING, SC_TO_NOWHERE };

typedef struct Sc_Block {
  uint16_t start;   /* leader pc */
  uint16_t term;    /* the control instruction ending it, SC_NONE: it runs into the next block */
  uint16_t succ[2]; /* taken (or only) and not taken: blocks or SC_EXIT/KILL/FAULT; SC_NONE */
  uint16_t stack;   /* the flow stack it starts with (an entry or SC_EMPTY); SC_NONE: never reached */
  uint16_t loop;    /* the innermost loop holding it, SC_NONE */
  uint16_t insns;
  bool emitted;
  /* A BRX with known targets (Wgsl_Program_Desc brx_*): its successors are
   * msucc[mfirst .. mfirst + mn) - each target's block, the next block if
   * it is predicated, then SC_FAULT (a target the table did not hold). */
  uint16_t mfirst, mn;
  uint8_t brx;     /* its index in the descriptor's BRX lists */
  bool mguarded;   /* predicated: the next block is the list's last but one */
} Sc_Block;

typedef struct Sc_Entry {
  uint16_t below;  /* the entry under it, SC_EMPTY */
  uint16_t target; /* block */
  uint8_t kind;    /* STACK_SSY / STACK_PBK / STACK_PCNT */
} Sc_Entry;

typedef struct Sc_Loop {
  uint16_t header, exit, parent; /* exit: SC_NONE if it only ends the program; parent: SC_NONE */
  uint32_t size;
  uint32_t member[SC_MEMBER_WORDS];
} Sc_Loop;

typedef struct Sc {
  uint16_t block_of[SM_MAX_WORDS];
  Sc_Block blocks[SC_MAX_BLOCKS];
  uint32_t count;
  uint16_t msucc[SC_MAX_MSUCC];
  uint32_t msucc_count;
  Sc_Entry entries[SC_MAX_ENTRIES];
  uint32_t entry_count;
  Sc_Loop loops[SC_MAX_LOOPS];
  uint32_t loop_count;
  uint16_t ipdom[SC_IDS]; /* a region node's immediate post-dominator: a node id or the region's sink */
  /* One dominator computation over local node numbers: successors and
   * predecessors (next / prev, compressed rows), the results, scratch. */
  uint16_t next_off[SC_IDS + 1u], next[4u * SC_IDS], prev_off[SC_IDS + 1u], prev[4u * SC_IDS];
  uint16_t idom[SC_IDS], po[SC_IDS], order[SC_IDS], cursor[SC_IDS], work[SC_IDS];
  uint16_t local_of[SC_IDS], id_of[SC_IDS];
  uint16_t back_from[SC_MAX_BACK_EDGES], back_to[SC_MAX_BACK_EDGES];
  uint32_t back_count;
  uint32_t dup, depth, loop_depth;
  uint32_t arms; /* the branch arms open around what is emitted now */
  bool left;     /* some lanes may be past the program's end by now */
  const char *why; /* the reason a program keeps the dispatch loop */
} Sc;

static bool sc_no(Sc *s, const char *why) {
  s->why = why;
  return false;
}

static bool sc_enabled(void) {
  static int on = -1;
  if (on < 0) on = getenv("VOLAND_WGSL_DISPATCH") == NULL;
  return on != 0;
}

static bool sc_member(const Sc_Loop *l, uint32_t b) { return (l->member[b / 32u] >> (b % 32u)) & 1u; }

/* A block's successors: succ (one or two), or a BRX's list. */
static uint32_t sc_succ_count(const Sc_Block *k) {
  if (k->mn) return k->mn;
  return k->succ[1] == SC_NONE ? 1u : 2u;
}

static uint16_t sc_succ(const Sc *s, const Sc_Block *k, uint32_t i) { return k->mn ? s->msucc[k->mfirst + i] : k->succ[i]; }

/* `kind` -> `target` pushed on `below`, interned: equal stacks are one id. */
static uint16_t sc_push(Sc *s, uint16_t below, uint8_t kind, uint16_t target) {
  for (uint32_t i = 0; i < s->entry_count; i++) {
    const Sc_Entry *e = &s->entries[i];
    if (e->below == below && e->kind == kind && e->target == target) return (uint16_t)i;
  }
  if (s->entry_count >= SC_MAX_ENTRIES) return SC_NONE;
  s->entries[s->entry_count] = (Sc_Entry){below, target, kind};
  return (uint16_t)s->entry_count++;
}

static uint32_t sc_stack_depth(const Sc *s, uint16_t e) {
  uint32_t d = 0;
  for (; e != SC_EMPTY; e = s->entries[e].below) d++;
  return d;
}

/* The block at `pc` (SC_FAULT past the end, SC_NONE: not a block). */
static uint16_t sc_block_at(const Tr *t, uint32_t pc) {
  if (pc >= t->p->word_count) return SC_FAULT;
  return t->sc->block_of[pc];
}

/* Successor `b` reached with `stack`; false if it was reached with another. */
static bool sc_reach(Sc *s, uint16_t b, uint16_t stack, uint32_t *top) {
  if (b >= SC_MAX_BLOCKS) return true; /* an end */
  Sc_Block *k = &s->blocks[b];
  if (k->stack == SC_NONE) {
    k->stack = stack;
    s->work[(*top)++] = b;
    return true;
  }
  return k->stack == stack;
}

/* The blocks, each one's successors and flow stack. */
static bool sc_build(Tr *t) {
  Sc *s = t->sc;
  const Sm_Program *p = t->p;
  s->count = s->entry_count = s->loop_count = s->back_count = s->msucc_count = 0;
  for (uint32_t pc = 0; pc < p->word_count; pc++) {
    s->block_of[pc] = SC_NONE;
    if (!t->leader[pc] || !t->reached[pc]) continue;
    if (s->count >= SC_MAX_BLOCKS) return sc_no(s, "more blocks than SC_MAX_BLOCKS");
    s->block_of[pc] = (uint16_t)s->count;
    s->blocks[s->count++] = (Sc_Block){(uint16_t)pc, SC_NONE, {SC_NONE, SC_NONE}, SC_NONE, SC_NONE, 0, false, 0, 0, 0, false};
  }
  const uint16_t entry = sc_block_at(t, norm_pc(1u));
  if (entry >= SC_MAX_BLOCKS) return sc_no(s, "no entry block");
  uint32_t top = 0;
  s->blocks[entry].stack = SC_EMPTY;
  s->work[top++] = entry;
  while (top > 0) {
    Sc_Block *k = &s->blocks[s->work[--top]];
    uint16_t stack = k->stack;
    for (uint32_t pc = k->start;;) {
      if (pc >= p->word_count) {
        k->succ[0] = SC_FAULT;
        break;
      }
      const Sm_Insn *in = &p->insns[pc];
      if (is_control(in->op)) {
        k->term = (uint16_t)pc;
        break;
      }
      if (in->op == SM_OP_SSY || in->op == SM_OP_PBK || in->op == SM_OP_PCNT) {
        if (in->target < 0 || (in->pred & 7u) != SM_PT || (in->pred & 8u)) return sc_no(s, "a predicated or indirect flow push");
        const uint16_t to = sc_block_at(t, norm_pc((uint32_t)in->target));
        if (to >= SC_MAX_BLOCKS || sc_stack_depth(s, stack) >= FLOW_DEPTH) return sc_no(s, "a flow push too deep or to no block");
        stack = sc_push(s, stack, in->op == SM_OP_SSY ? STACK_SSY : (in->op == SM_OP_PBK ? STACK_PBK : STACK_PCNT), to);
        if (stack == SC_NONE) return sc_no(s, "more flow-stack entries than SC_MAX_ENTRIES");
      } else if (in->op != SM_OP_SCHED) {
        k->insns++;
      }
      const uint32_t next = norm_pc(in->next);
      if (next >= p->word_count || t->leader[next]) {
        k->succ[0] = sc_block_at(t, next);
        break;
      }
      pc = next;
    }
    if (k->term == SC_NONE) {
      if (k->succ[0] == SC_NONE || !sc_reach(s, k->succ[0], stack, &top)) return sc_no(s, "a block reached with two flow stacks");
      continue;
    }
    const Sm_Insn *in = &p->insns[k->term];
    const bool always = !strcmp(control_guard(in).s, "true");
    uint16_t taken = SC_NONE, taken_stack = stack;
    switch ((Sm_Op)in->op) {
    case SM_OP_BRA:
      if (in->target >= 0) taken = sc_block_at(t, norm_pc((uint32_t)in->target));
      break;
    case SM_OP_SYNC: case SM_OP_BRK: case SM_OP_CONT: {
      const uint8_t kind = in->op == SM_OP_SYNC ? STACK_SSY : (in->op == SM_OP_BRK ? STACK_PBK : STACK_PCNT);
      uint16_t e = stack;
      while (e != SC_EMPTY && s->entries[e].kind != kind) e = s->entries[e].below;
      if (e == SC_EMPTY) {
        taken = SC_FAULT;
      } else {
        taken = s->entries[e].target;
        taken_stack = in->op == SM_OP_CONT ? e : s->entries[e].below;
      }
      break;
    }
    case SM_OP_EXIT: taken = SC_EXIT; break;
    case SM_OP_KIL: taken = SC_KILL; break;
    case SM_OP_BRX: { /* its targets from the jump tables read at draw time, the flow stack as it is */
      const Wgsl_Program_Desc *d = t->d;
      uint32_t j = 0;
      while (d->brx_known && j < d->brx_count && d->brx_pc[j] != k->term) j++;
      if (!d->brx_known || j >= d->brx_count) return sc_no(s, "BRX with unknown targets");
      if (s->msucc_count + d->brx_n[j] + 2u > SC_MAX_MSUCC) return sc_no(s, "more BRX targets than SC_MAX_MSUCC");
      k->mfirst = (uint16_t)s->msucc_count;
      k->brx = (uint8_t)j;
      for (uint32_t i = 0; i < d->brx_n[j]; i++) {
        const uint16_t to = sc_block_at(t, d->brx_target[d->brx_first[j] + i]);
        if (to == SC_NONE) return sc_no(s, "a BRX to no block");
        if (!sc_reach(s, to, stack, &top)) return sc_no(s, "a block reached with two flow stacks");
        s->msucc[s->msucc_count++] = to;
      }
      if (!always) {
        const uint16_t to = sc_block_at(t, norm_pc(in->next));
        if (to == SC_NONE || !sc_reach(s, to, stack, &top)) return sc_no(s, "a branch to no block");
        s->msucc[s->msucc_count++] = to;
        k->mguarded = true;
      }
      s->msucc[s->msucc_count++] = SC_FAULT;
      k->mn = (uint16_t)(s->msucc_count - k->mfirst);
      continue;
    }
    default: return sc_no(s, "CAL or RET"); /* CAL, RET */
    }
    const uint16_t next = always ? SC_NONE : sc_block_at(t, norm_pc(in->next));
    if (taken == SC_NONE || (!always && next == SC_NONE)) return sc_no(s, "a branch to no block");
    k->succ[0] = taken;
    k->succ[1] = next;
    if (!sc_reach(s, taken, taken_stack, &top)) return sc_no(s, "a block reached with two flow stacks");
    if (next != SC_NONE && !sc_reach(s, next, stack, &top)) return sc_no(s, "a block reached with two flow stacks");
  }
  return true;
}

/* Immediate dominators over local nodes 0..n-1 from `root` (Cooper,
 * Harvey and Kennedy): a node's successors are next[next_off[v] ..
 * next_off[v + 1]), its predecessors prev[...]. Unreached nodes keep
 * SC_NONE. Retreating edges of the depth-first walk are kept in back_*
 * (local numbers) when `record`; false if there are too many. */
static bool sc_dominators(Sc *s, uint32_t n, uint16_t root, bool record) {
  for (uint32_t v = 0; v < n; v++) s->idom[v] = s->po[v] = SC_NONE;
  uint32_t count = 0, top = 0;
  s->back_count = 0;
  s->po[root] = SC_EMPTY; /* on the walk's stack */
  s->cursor[root] = s->next_off[root];
  s->work[top++] = root;
  while (top > 0) {
    const uint16_t v = s->work[top - 1u];
    if (s->cursor[v] < s->next_off[v + 1u]) {
      const uint16_t w = s->next[s->cursor[v]++];
      if (s->po[w] == SC_NONE) {
        s->po[w] = SC_EMPTY;
        s->cursor[w] = s->next_off[w];
        s->work[top++] = w;
      } else if (s->po[w] == SC_EMPTY && record) {
        if (s->back_count >= SC_MAX_BACK_EDGES) return sc_no(s, "too many back edges");
        s->back_from[s->back_count] = v;
        s->back_to[s->back_count++] = w;
      }
    } else {
      top--;
      s->po[v] = (uint16_t)count;
      s->order[count++] = v;
    }
  }
  s->idom[root] = root;
  for (bool changed = true; changed;) {
    changed = false;
    for (uint32_t i = count; i-- > 0;) {
      const uint16_t v = s->order[i];
      if (v == root) continue;
      uint16_t d = SC_NONE;
      for (uint32_t j = s->prev_off[v]; j < s->prev_off[v + 1u]; j++) {
        uint16_t a = s->prev[j];
        if (s->idom[a] == SC_NONE) continue;
        if (d == SC_NONE) {
          d = a;
          continue;
        }
        uint16_t b = d;
        while (a != b) {
          while (s->po[a] < s->po[b]) a = s->idom[a];
          while (s->po[b] < s->po[a]) b = s->idom[b];
        }
        d = a;
      }
      if (d != s->idom[v]) {
        s->idom[v] = d;
        changed = true;
      }
    }
  }
  return true;
}

/* Compressed rows from the edge list in work pairs (from, to) of local
 * nodes: forward into next/next_off and backward into prev/prev_off (or
 * the other way round when `reverse`). */
static void sc_rows(Sc *s, uint32_t n, const uint16_t *from, const uint16_t *to, uint32_t edges, bool reverse) {
  uint16_t *f_off = reverse ? s->prev_off : s->next_off, *f = reverse ? s->prev : s->next;
  uint16_t *b_off = reverse ? s->next_off : s->prev_off, *bk = reverse ? s->next : s->prev;
  for (uint32_t v = 0; v <= n; v++) f_off[v] = b_off[v] = 0;
  for (uint32_t e = 0; e < edges; e++) {
    f_off[from[e] + 1u]++;
    b_off[to[e] + 1u]++;
  }
  for (uint32_t v = 0; v < n; v++) {
    f_off[v + 1u] = (uint16_t)(f_off[v + 1u] + f_off[v]);
    b_off[v + 1u] = (uint16_t)(b_off[v + 1u] + b_off[v]);
  }
  for (uint32_t v = 0; v < n; v++) s->cursor[v] = f_off[v];
  for (uint32_t e = 0; e < edges; e++) f[s->cursor[from[e]]++] = to[e];
  for (uint32_t v = 0; v < n; v++) s->cursor[v] = b_off[v];
  for (uint32_t e = 0; e < edges; e++) bk[s->cursor[to[e]]++] = from[e];
}

static bool sc_dominates(const Sc *s, uint16_t a, uint16_t b) {
  for (;;) {
    if (a == b) return true;
    const uint16_t up = s->idom[b];
    if (up == SC_NONE || up == b) return false;
    b = up;
  }
}

/* Edge lists (from, to) of up to 2 * SC_IDS edges. */
static _Thread_local uint16_t g_sc_from[2u * SC_IDS + SC_MAX_MSUCC], g_sc_to[2u * SC_IDS + SC_MAX_MSUCC];

/* Natural loops: headers, bodies, nesting, exits. */
static bool sc_loops(Tr *t) {
  Sc *s = t->sc;
  uint32_t edges = 0;
  for (uint32_t b = 0; b < s->count; b++)
    for (uint32_t i = 0; i < sc_succ_count(&s->blocks[b]); i++)
      if (s->blocks[b].stack != SC_NONE && sc_succ(s, &s->blocks[b], i) < SC_MAX_BLOCKS) {
        g_sc_from[edges] = (uint16_t)b;
        g_sc_to[edges++] = sc_succ(s, &s->blocks[b], i);
      }
  sc_rows(s, s->count, g_sc_from, g_sc_to, edges, false);
  if (!sc_dominators(s, s->count, sc_block_at(t, norm_pc(1u)), true)) return sc_no(s, "too many back edges");
  for (uint32_t e = 0; e < s->back_count; e++) {
    const uint16_t from = s->back_from[e], header = s->back_to[e];
    if (!sc_dominates(s, header, from)) return sc_no(s, "irreducible control flow"); /* irreducible */
    uint32_t l = 0;
    while (l < s->loop_count && s->loops[l].header != header) l++;
    if (l == s->loop_count) {
      if (s->loop_count >= SC_MAX_LOOPS) return sc_no(s, "more loops than SC_MAX_LOOPS");
      Sc_Loop *nl = &s->loops[s->loop_count++];
      memset(nl, 0, sizeof(*nl));
      nl->header = header;
      nl->member[header / 32u] |= 1u << (header % 32u);
    }
    Sc_Loop *lp = &s->loops[l];
    uint32_t top = 0;
    if (!sc_member(lp, from)) {
      lp->member[from / 32u] |= 1u << (from % 32u);
      s->work[top++] = from;
    }
    while (top > 0) {
      const uint16_t v = s->work[--top];
      for (uint32_t j = s->prev_off[v]; j < s->prev_off[v + 1u]; j++) {
        const uint16_t u = s->prev[j];
        if (sc_member(lp, u) || s->blocks[u].stack == SC_NONE) continue;
        lp->member[u / 32u] |= 1u << (u % 32u);
        s->work[top++] = u;
      }
    }
  }
  for (uint32_t l = 0; l < s->loop_count; l++) {
    Sc_Loop *lp = &s->loops[l];
    lp->size = 0;
    for (uint32_t w = 0; w < SC_MEMBER_WORDS; w++) lp->size += (uint32_t)__builtin_popcount(lp->member[w]);
  }
  /* Nesting: the smallest other loop holding the header; bodies nest. */
  for (uint32_t l = 0; l < s->loop_count; l++) {
    Sc_Loop *lp = &s->loops[l];
    lp->parent = SC_NONE;
    for (uint32_t m = 0; m < s->loop_count; m++) {
      if (m == l || !sc_member(&s->loops[m], lp->header)) continue;
      if (lp->parent == SC_NONE || s->loops[m].size < s->loops[lp->parent].size) lp->parent = (uint16_t)m;
    }
    if (lp->parent != SC_NONE) {
      const Sc_Loop *pp = &s->loops[lp->parent];
      if (pp->size <= lp->size) return sc_no(s, "loops that do not nest");
      for (uint32_t w = 0; w < SC_MEMBER_WORDS; w++)
        if (lp->member[w] & ~pp->member[w]) return sc_no(s, "loops that do not nest");
    }
  }
  for (uint32_t b = 0; b < s->count; b++) {
    uint16_t best = SC_NONE;
    for (uint32_t l = 0; l < s->loop_count; l++)
      if (sc_member(&s->loops[l], b) && (best == SC_NONE || s->loops[l].size < s->loops[best].size)) best = (uint16_t)l;
    s->blocks[b].loop = best;
  }
  /* One exit each. */
  for (uint32_t l = 0; l < s->loop_count; l++) {
    Sc_Loop *lp = &s->loops[l];
    lp->exit = SC_NONE;
    for (uint32_t b = 0; b < s->count; b++) {
      if (!sc_member(lp, b)) continue;
      for (uint32_t i = 0; i < sc_succ_count(&s->blocks[b]); i++) {
        const uint16_t to = sc_succ(s, &s->blocks[b], i);
        if (to >= SC_MAX_BLOCKS || sc_member(lp, to)) continue;
        if (lp->exit == SC_NONE) lp->exit = to;
        else if (lp->exit != to) return sc_no(s, "a loop with two exits");
      }
    }
  }
  return true;
}

/* What successor `to` of a node in loop `ctx`'s region (SC_NONE: the
 * program's) is there; `node` is the region node it goes on to. */
static uint32_t sc_target(const Sc *s, uint16_t ctx, uint16_t to, uint16_t *node) {
  *node = SC_NONE;
  if (to == SC_NONE) return SC_TO_NOTHING;
  if (to == SC_EXIT) return SC_TO_EXIT;
  if (to == SC_KILL) return SC_TO_KILL;
  if (to == SC_FAULT) return SC_TO_FAULT;
  if (ctx != SC_NONE && to == s->loops[ctx].header) return SC_TO_CONTINUE;
  if (ctx != SC_NONE && to == s->loops[ctx].exit) return SC_TO_BREAK;
  const uint16_t l = s->blocks[to].loop;
  if (l == ctx && (l == SC_NONE || s->loops[l].header != to)) {
    *node = to;
    return SC_TO_NODE;
  }
  if (l != SC_NONE && s->loops[l].header == to && s->loops[l].parent == ctx) {
    *node = (uint16_t)SC_LOOP_NODE(l);
    return SC_TO_NODE;
  }
  return SC_TO_NOWHERE; /* into a loop's middle, or out of two loops at once */
}

/* A region node's successor count, and successor i's target kind and node. */
static uint32_t sc_node_nsucc(const Sc *s, uint16_t id) { return id >= SC_MAX_BLOCKS ? 1u : sc_succ_count(&s->blocks[id]); }

static uint32_t sc_node_succ_at(const Sc *s, uint16_t ctx, uint16_t id, uint32_t i, uint16_t *node) {
  if (id >= SC_MAX_BLOCKS) return sc_target(s, ctx, s->loops[id - SC_MAX_BLOCKS].exit, node);
  return sc_target(s, ctx, sc_succ(s, &s->blocks[id], i), node);
}

/* A region node's successors: up to two (target kind, node) pairs (not a BRX's list). */
static uint32_t sc_node_succ(const Sc *s, uint16_t ctx, uint16_t id, uint32_t kind[2], uint16_t node[2]) {
  if (id >= SC_MAX_BLOCKS) {
    kind[0] = sc_target(s, ctx, s->loops[id - SC_MAX_BLOCKS].exit, &node[0]);
    return 1u;
  }
  const Sc_Block *k = &s->blocks[id];
  kind[0] = sc_target(s, ctx, k->succ[0], &node[0]);
  if (k->succ[1] == SC_NONE) return 1u;
  kind[1] = sc_target(s, ctx, k->succ[1], &node[1]);
  return 2u;
}

/* Each region's post-dominators, into ipdom by node id. */
static bool sc_regions(Tr *t) {
  Sc *s = t->sc;
  for (uint32_t r = 0; r <= s->loop_count; r++) {
    const uint16_t ctx = r == 0 ? SC_NONE : (uint16_t)(r - 1u);
    uint32_t n = 0;
    for (uint32_t b = 0; b < s->count; b++) {
      const Sc_Block *k = &s->blocks[b];
      if (k->stack == SC_NONE || k->loop != ctx) continue;
      s->local_of[b] = (uint16_t)n;
      s->id_of[n++] = (uint16_t)b;
    }
    for (uint32_t l = 0; l < s->loop_count; l++) {
      if (s->loops[l].parent != ctx) continue;
      s->local_of[SC_LOOP_NODE(l)] = (uint16_t)n;
      s->id_of[n++] = (uint16_t)SC_LOOP_NODE(l);
    }
    const uint16_t sink = (uint16_t)n;
    s->id_of[n++] = (uint16_t)SC_SINK(r);
    uint32_t edges = 0;
    for (uint32_t v = 0; v + 1u < n; v++) {
      /* A BRX's last successor, the fault (a target its table did not
       * hold), only ends the program: left out, the arms meet where its
       * targets do. Kept, the BRX's post-dominator was the program's end and
       * each arm repeated the rest: Pokemon Scarlet's lighting pass passed
       * 1 MiB of WGSL. */
      const uint16_t id = s->id_of[v];
      const uint32_t ns = sc_node_nsucc(s, id) - (id < SC_MAX_BLOCKS && s->blocks[id].mn ? 1u : 0u);
      for (uint32_t i = 0; i < ns; i++) {
        uint16_t node;
        const uint32_t kind = sc_node_succ_at(s, ctx, s->id_of[v], i, &node);
        if (kind == SC_TO_NOWHERE) return sc_no(s, "a branch into a loop or out of two");
        g_sc_from[edges] = (uint16_t)v;
        g_sc_to[edges++] = kind == SC_TO_NODE ? s->local_of[node] : sink;
      }
    }
    sc_rows(s, n, g_sc_from, g_sc_to, edges, true); /* walked backward from the sink */
    if (!sc_dominators(s, n, sink, false)) return sc_no(s, "too many back edges");
    for (uint32_t v = 0; v + 1u < n; v++) {
      if (s->idom[v] == SC_NONE) return sc_no(s, "a loop that never ends"); /* never reaches an end */
      s->ipdom[s->id_of[v]] = s->id_of[s->idom[v]];
    }
  }
  return true;
}

static bool quad_may_part(const Tr *t) {
  return t->structured && (t->sc->arms > 0 || t->sc->loop_depth > 0 || t->sc->left);
}

static void sc_emit_end(Tr *t, uint32_t kind) {
  if (kind == SC_TO_EXIT || kind == SC_TO_KILL || kind == SC_TO_FAULT) t->sc->left = true;
  const char *leave = t->sc->loop_depth > 0 ? "xd = true; break;" : "break;";
  switch (kind) {
  case SC_TO_EXIT: EMIT("%s ", leave); break;
  case SC_TO_KILL: case SC_TO_FAULT: EMIT(t->vertex ? "%s " : "xf = true; %s ", leave); break;
  case SC_TO_CONTINUE: EMIT("continue; "); break;
  case SC_TO_BREAK: EMIT("break; "); break;
  default: break;
  }
}

static bool sc_emit_seq(Tr *t, uint16_t ctx, uint16_t id, uint16_t stop);

static bool sc_emit_loop(Tr *t, uint16_t l) {
  Sc *s = t->sc;
  s->loop_depth++;
  /* The step guard leaves only this loop: the count is shared, so every
   * enclosing loop's guard fires at once too. Setting xd here as well (out
   * of every loop) made the M1's Metal compiler fail under macOS 13 on a
   * Tears of the Kingdom title-screen program. */
  EMIT("loop {\n      steps = steps + 1u; if (steps > %uu) { %sbreak; }\n      ", MAX_BLOCK_STEPS,
       t->vertex ? "" : "xf = true; ");
  if (!sc_emit_seq(t, l, s->loops[l].header, (uint16_t)SC_SINK(1u + l))) return false;
  EMIT("}\n      ");
  s->loop_depth--;
  EMIT("if (xd) { break; }\n      ");
  return true;
}

static bool sc_emit_arm(Tr *t, uint16_t ctx, uint32_t kind, uint16_t node, uint16_t merge) {
  if (kind != SC_TO_NODE) {
    sc_emit_end(t, kind);
    return true;
  }
  if (node == merge) return true;
  t->sc->arms++;
  const bool ok = sc_emit_seq(t, ctx, node, merge);
  t->sc->arms--;
  return ok;
}

/* A BRX with known targets: its target word (as emit_control computes it;
 * misaligned: PC_FAULT), then an if-chain over the targets' arms. */
static bool sc_emit_brx(Tr *t, uint16_t ctx, const Sc_Block *k, uint16_t merge) {
  Sc *s = t->sc;
  const Sm_Insn *in = &t->p->insns[k->term];
  const Wgsl_Program_Desc *d = t->d;
  const uint32_t targets = d->brx_n[k->brx];
  EMIT("{ let bo%u = bitcast<i32>(%s) + %d; let tw%u = bitcast<u32>(%d + (bo%u >> 3)); "
       "let bt%u = select(select(tw%u, tw%u + 1u, (tw%u & 3u) == 0u), %uu, (bo%u & 7) != 0);\n      ",
       k->term, reg(t, REG_A(in->raw)).s, (int32_t)in->imm, k->term, (int32_t)k->term + 1, k->term, k->term, k->term,
       k->term, k->term, PC_FAULT, k->term);
  uint16_t node;
  if (k->mguarded) {
    EMIT("if (!(%s)) {\n      ", control_guard(in).s);
    const uint32_t kind = sc_node_succ_at(s, ctx, (uint16_t)(k - s->blocks), targets, &node);
    if (!sc_emit_arm(t, ctx, kind, node, merge)) return false;
    EMIT("} else ");
  }
  for (uint32_t i = 0; i < targets; i++) {
    EMIT("if (bt%u == %uu) {\n      ", k->term, d->brx_target[d->brx_first[k->brx] + i]);
    /* (node is set by the call: not in the same argument list, whose order C leaves open - GCC read it first) */
    const uint32_t kind = sc_node_succ_at(s, ctx, (uint16_t)(k - s->blocks), i, &node);
    if (!sc_emit_arm(t, ctx, kind, node, merge)) return false;
    EMIT("} else ");
  }
  EMIT("{\n      ");
  sc_emit_end(t, SC_TO_FAULT);
  EMIT("}\n      }\n      ");
  return true;
}

static bool sc_emit_node(Tr *t, uint16_t ctx, uint16_t id, uint16_t merge) {
  Sc *s = t->sc;
  uint32_t kind[2];
  uint16_t node[2];
  if (id >= SC_MAX_BLOCKS) { /* an inner loop; out of it to the enclosing loop's header or exit, too */
    if (!sc_emit_loop(t, (uint16_t)(id - SC_MAX_BLOCKS))) return false;
    sc_node_succ(s, ctx, id, kind, node);
    if (kind[0] != SC_TO_NODE) sc_emit_end(t, kind[0]);
    return true;
  }
  Sc_Block *k = &s->blocks[id];
  if (k->emitted) {
    s->dup += k->insns;
    if (s->dup > SC_DUP_INSNS) return sc_no(s, "more repeated blocks than SC_DUP_INSNS");
  }
  k->emitted = true;
  EMIT("{ ");
  const Sm_Program *p = t->p;
  for (uint32_t pc = k->start; pc < p->word_count && pc != k->term;) {
    const Sm_Insn *in = &p->insns[pc];
    if (in->op != SM_OP_SSY && in->op != SM_OP_PBK && in->op != SM_OP_PCNT) emit_plain(t, in, pc);
    const uint32_t next = norm_pc(in->next);
    if (next >= p->word_count || t->leader[next]) break;
    pc = next;
  }
  EMIT("}\n      ");
  if (k->mn) return sc_emit_brx(t, ctx, k, merge);
  const uint32_t ns = sc_node_succ(s, ctx, id, kind, node);
  if (ns == 1u || (kind[0] == kind[1] && node[0] == node[1])) {
    if (kind[0] != SC_TO_NODE) sc_emit_end(t, kind[0]);
    return true;
  }
  EMIT("if (%s) {\n      ", control_guard(&p->insns[k->term]).s);
  if (!sc_emit_arm(t, ctx, kind[0], node[0], merge)) return false;
  EMIT("} else {\n      ");
  if (!sc_emit_arm(t, ctx, kind[1], node[1], merge)) return false;
  EMIT("}\n      ");
  return true;
}

/* The nodes from `id` along the post-dominators up to `stop` (or the sink). */
static bool sc_emit_seq(Tr *t, uint16_t ctx, uint16_t id, uint16_t stop) {
  Sc *s = t->sc;
  if (++s->depth > SC_MAX_DEPTH) return sc_no(s, "nested deeper than SC_MAX_DEPTH");
  while (id != stop && id < SC_MAX_BLOCKS + SC_MAX_LOOPS) {
    const uint16_t merge = s->ipdom[id];
    if (!sc_emit_node(t, ctx, id, merge)) return false;
    id = merge;
  }
  s->depth--;
  return true;
}

static bool sc_emit(Tr *t) {
  Sc *s = t->sc;
  s->dup = s->depth = s->loop_depth = s->arms = 0;
  s->left = false;
  const uint16_t entry = sc_block_at(t, norm_pc(1u));
  uint16_t first = entry;
  if (s->blocks[entry].loop != SC_NONE) {
    uint16_t l = s->blocks[entry].loop;
    while (s->loops[l].parent != SC_NONE) l = s->loops[l].parent;
    first = (uint16_t)SC_LOOP_NODE(l);
  }
  EMIT("    ");
  if (!sc_emit_seq(t, SC_NONE, first, (uint16_t)SC_SINK(0))) return false;
  EMIT("\n");
  for (uint32_t b = 0; b < s->count; b++)
    if (s->blocks[b].stack != SC_NONE && !s->blocks[b].emitted) return sc_no(s, "a block the regions missed");
  return true;
}

/* ---- the whole program -------------------------------------------- */

static const char *target_type(const Wgsl_Program_Desc *d, uint32_t i) {
  if ((d->target_sint_mask >> i) & 1u) return "vec4<i32>";
  if ((d->target_int_mask >> i) & 1u) return "vec4<u32>";
  return "vec4<f32>";
}

/* The vertex -> pixel interface, shared by both stages' modules. Every
 * varying interpolates perspective-correct and IPA reads it times the
 * fragment's 1/w (@builtin(position).w): the screen-linear value
 * to_screen's division by w gives - attribute / w where the program wants
 * perspective, the attribute itself elsewhere - so both vertex stages send
 * that value times w (the attribute where perspective). Sent divided and
 * interpolated linearly instead, a GPU vertex stage's vertex at w near 0
 * gave values near FLT_MAX that the clipper carried into visible pixels:
 * TOTK's swing and smoke effects overflowed to inf, inf * 0 in the blend
 * made NaN, and the HDR resolve turned it into white patches. The GPU
 * clips the perspective attribute in clip space, as Maxwell does. The position
 * is invariant: a depth pre-pass and the colour pass that tests EQUAL or
 * LESS_EQUAL against it run different vertex programs computing the same
 * position, and the host compiler may otherwise fuse or reorder their
 * arithmetic differently - one ulp of depth fails the test (Animal
 * Crossing's snow and building edges streaked black). */
static void emit_vout(Out *o, const Wgsl_Program_Desc *d) {
  out_add(o, "struct VOut {\n  @invariant @builtin(position) pos: vec4<f32>,\n");
  for (uint32_t i = 0; i < d->varying_count; i++) {
    if ((d->flat_mask >> i) & 1u) out_add(o, "  @location(%u) @interpolate(flat) v%u: vec4<u32>,\n", i + 1u, i);
    else out_add(o, "  @location(%u) @interpolate(perspective) v%u: vec4<f32>,\n", i + 1u, i);
  }
  if (d->clip_planes && !d->clip_varyings)
    out_add(o, "  @builtin(clip_distances) cd: array<f32, %u>,\n", (uint32_t)__builtin_popcount(d->clip_planes));
  for (uint32_t k = 0; d->clip_varyings && k < WGSL_CLIP_VECTORS(d->clip_planes); k++)
    out_add(o, "  @location(%u) @interpolate(perspective) cd%u: vec4<f32>,\n", d->varying_count + 1u + k, k);
  out_add(o, "}\n");
}

static void emit_io(Out *o, const Wgsl_Program_Desc *d, bool depth) {
  out_add(o, "struct VIn {\n  @location(0) p: vec4<f32>,\n");
  for (uint32_t i = 0; i < d->varying_count; i++) out_add(o, "  @location(%u) v%u: vec4<u32>,\n", i + 1u, i);
  out_add(o, "}\n");
  emit_vout(o, d);
  /* The CPU sends window coordinates and 1/w (clipped: w > 0); the GPU
   * divides by w again. */
  out_add(o, "@vertex fn vs(vin: VIn) -> VOut {\n  var o: VOut;\n  let w = 1.0 / vin.p.w;\n"
             "  o.pos = vec4<f32>(vin.p.xyz * w, w);\n");
  for (uint32_t i = 0; i < d->varying_count; i++) {
    if ((d->flat_mask >> i) & 1u) out_add(o, "  o.v%u = vin.v%u;\n", i, i);
    else out_add(o, "  o.v%u = bitcast<vec4<f32>>(vin.v%u) * w;\n", i, i);
  }
  out_add(o, "  return o;\n}\n");
  if (d->target_count || depth) {
    out_add(o, "struct FOut {\n");
    if (d->dual_source)
      out_add(o, "  @location(0) @blend_src(0) c0: vec4<f32>,\n  @location(0) @blend_src(1) c1: vec4<f32>,\n");
    else
      for (uint32_t i = 0; i < d->target_count; i++) out_add(o, "  @location(%u) c%u: %s,\n", i, i, target_type(d, i));
    if (depth) out_add(o, "  @builtin(frag_depth) depth: f32,\n");
    out_add(o, "}\n");
  }
}

/* A GPU vertex stage: the inputs, then (after the translated body) the
 * epilogue that turns the position output into clip space - x, y, z
 * become to_screen's window coordinates and gpu_put_vertex's NDC once
 * divided by w - and the outputs into the pixel program's varyings. */
/* Vertex pulling: the attribute formats of raster3d's fetch_attribute,
 * decoded from the copied stream bytes (WGSL_DRAW_VS_INPUTS). */
_Static_assert(WGSL_VSI_RESIDENT == 0x20000000u, "k_vertex_pull tests the resident flag as 0x20000000u");
static const char k_vertex_pull[] =
    "fn vword(b: u32, r: bool) -> u32 {\n"
    "  let s = (b & 3u) * 8u; let i = b >> 2u;\n"
    "  var lo = 0u; var hi = 0u;\n"
    "  if (r) { if (i < arrayLength(&R)) { lo = R[i]; } if (i + 1u < arrayLength(&R)) { hi = R[i + 1u]; } }\n"
    "  else { lo = D[i]; hi = D[i + 1u]; }\n"
    "  if (s == 0u) { return lo; }\n"
    "  return (lo >> s) | (hi << (32u - s));\n"
    "}\n"
    "fn vconv(v: u32, n: u32, ty: u32) -> u32 {\n"
    "  let mx = select((1u << n) - 1u, 0xffffffffu, n >= 32u);\n"
    "  let sv = select(i32(v << (32u - n)) >> (32u - n), i32(v), n >= 32u);\n"
    "  switch (ty) {\n"
    "    case 1u: { return bitcast<u32>(max(f32(sv) / f32(mx >> 1u), -1.0)); }\n"  /* SNORM */
    "    case 2u: { return bitcast<u32>(f32(v) / f32(mx)); }\n"                    /* UNORM */
    "    case 3u: { return u32(sv); }\n"                                           /* SINT */
    "    case 4u: { return v; }\n"                                                 /* UINT */
    "    case 5u: { return bitcast<u32>(f32(v)); }\n"                              /* USCALED */
    "    case 6u: { return bitcast<u32>(f32(sv)); }\n"                             /* SSCALED */
    "    default: {\n"                                                             /* FLOAT */
    "      if (n == 32u) { return v; }\n"
    "      if (n == 16u) { return bitcast<u32>(unpack2x16float(v).x); }\n"
    "      if (n == 11u) { return bitcast<u32>(unpack2x16float(v << 4u).x); }\n"
    "      if (n == 10u) { return bitcast<u32>(unpack2x16float(v << 5u).x); }\n"
    "      return 0u;\n"
    "    }\n"
    "  }\n"
    "}\n"
    "fn vfetch(at: u32, vid: u32, ii: u32) -> vec4<u32> {\n"
    "  let st = D[at + 1u]; let a = D[at + 2u];\n"
    "  let ty = (a >> 27u) & 7u;\n"
    "  var o = vec4<u32>(0u, 0u, 0u, select(0x3f800000u, 1u, ty == 3u || ty == 4u));\n"
    "  if ((st & 0x40000000u) == 0u) { return o; }\n"
    "  let size = (a >> 21u) & 0x3fu;\n"
    "  var cnt = 0u; var bits = vec4<u32>(0u);\n"
    "  switch (size) {\n"
    "    case 0x01u: { cnt = 4u; bits = vec4<u32>(32u); }\n"
    "    case 0x02u: { cnt = 3u; bits = vec4<u32>(32u); }\n"
    "    case 0x03u: { cnt = 4u; bits = vec4<u32>(16u); }\n"
    "    case 0x04u: { cnt = 2u; bits = vec4<u32>(32u); }\n"
    "    case 0x05u: { cnt = 3u; bits = vec4<u32>(16u); }\n"
    "    case 0x0Au, 0x2Fu: { cnt = 4u; bits = vec4<u32>(8u); }\n"
    "    case 0x0Fu: { cnt = 2u; bits = vec4<u32>(16u); }\n"
    "    case 0x12u: { cnt = 1u; bits = vec4<u32>(32u); }\n"
    "    case 0x13u, 0x33u: { cnt = 3u; bits = vec4<u32>(8u); }\n"
    "    case 0x18u, 0x32u: { cnt = 2u; bits = vec4<u32>(8u); }\n"
    "    case 0x1Bu: { cnt = 1u; bits = vec4<u32>(16u); }\n"
    "    case 0x1Du, 0x34u: { cnt = 1u; bits = vec4<u32>(8u); }\n"
    "    case 0x30u: { cnt = 4u; bits = vec4<u32>(10u, 10u, 10u, 2u); }\n"
    "    case 0x31u: { cnt = 3u; bits = vec4<u32>(11u, 11u, 10u, 0u); }\n"
    "    default: { return o; }\n"
    "  }\n"
    "  let first = D[at + 3u];\n"
    "  var elem = vid - first;\n"
    "  if ((st & 0x80000000u) != 0u) { elem = select(0u, ((first >> 16u) + ii) / max(first & 0xffffu, 1u), first != 0u); }\n"
    "  let b = D[at] + elem * (st & 0xfffu) + ((a >> 7u) & 0x3fffu);\n"
    "  let res = (st & 0x20000000u) != 0u;\n" /* WGSL_VSI_RESIDENT */
    "  var bit = 0u;\n"
    "  for (var c = 0u; c < cnt; c = c + 1u) {\n"
    "    let n = bits[c];\n"
    "    let w = vword(b + (bit >> 3u), res) >> (bit & 7u);\n"
    "    o[c] = vconv(select(w & ((1u << n) - 1u), w, n >= 32u), n, ty);\n"
    "    bit = bit + n;\n"
    "  }\n"
    "  if (size == 0x34u) { o.w = o.x; o.x = 0u; }\n"
    "  if ((a >> 31u) != 0u) { let t = o.x; o.x = o.z; o.z = t; }\n"
    "  return o;\n"
    "}\n";

/* ---- global memory (vertex programs) ------------------------------- */

#define IADD_CBUF_X_BIT 43u  /* IADD (constant buffer): carry in */
#define IADD_CBUF_CC_BIT 47u /* IADD (constant buffer): carry out */
#define LDG_WIDE_BIT 45u     /* a 64-bit address (Ra, Ra + 1) */
#define ATOM_WIDE_BIT 48u    /* ATOM / RED: a 64-bit address (Ra, Ra + 1) */
#define IADD32I_CC_BIT 52u   /* IADD32I: carry out */
#define IADD32I_X_BIT 53u    /* IADD32I: carry in */
#define IADD32I_NEG_A_BIT 56u
#define GLOBAL_DEF_SEARCH 64u

/* Instructions that may write a predicate register. */
static bool writes_predicate(const Sm_Insn *in) {
  const uint16_t op = in->op;
  if (op == SM_OP_LOP3) return in->form == SM_FORM_REG && BITS(in->raw, 48, 3) != SM_PT;
  if (op == SM_OP_LOP) return BITS(in->raw, 48, 3) != SM_PT;
  return op == SM_OP_LEA_HI || op == SM_OP_ISETP || op == SM_OP_FSETP || op == SM_OP_HSETP2 || op == SM_OP_PSETP ||
         op == SM_OP_CSETP || op == SM_OP_R2P || op == SM_OP_LEA || op == SM_OP_SHFL || op == SM_OP_VOTE;
}

/* Instructions whose destination field is no register: predicate setters
 * (ISETP etc. name predicates there), stores, barriers, and EXIT/KIL (a
 * condition code there, CC.T = 0xf reading as R15). The def searches skip
 * them - TOTK's light-tile pass sets a predicate with an FSETP whose
 * field reads R7 between R7's load and the LDG using it, and a lighting
 * pass discards (KIL) between its R14/R15 address load and the LDG. */
static bool writes_no_register(uint16_t op) {
  return op == SM_OP_ISETP || op == SM_OP_FSETP || op == SM_OP_HSETP2 || op == SM_OP_PSETP || op == SM_OP_CSETP ||
         op == SM_OP_R2P || op == SM_OP_STG || op == SM_OP_ST || op == SM_OP_STL || op == SM_OP_AST ||
         op == SM_OP_RED || op == SM_OP_SUST || op == SM_OP_BARRIER || op == SM_OP_EXIT || op == SM_OP_KIL ||
         op == SM_OP_KIL_HELPER || op == SM_OP_SURED;
}

/* Whether `in` writes register r: REG_WRITE_NONE, REG_WRITE_ALONE (r is
 * its only destination) or REG_WRITE_GROUP (one of several registers it
 * writes) - the registers the emitters write: wide loads their size,
 * ALD its count, vector texture ops (TEX, TLD, TLD4, TXQ, TMML, TXD) one
 * register per write-mask bit from Rd, the scalar forms (TEXS, TLDS,
 * TLD4S) Rd, Rd + 1 and Rd2, Rd2 + 1. Counting every texture op as four
 * registers from Rd made TOTK's lighting passes lose the address of their
 * light buffers to a sample written just below it (untranslated, the
 * draws were skipped). */
enum { REG_WRITE_NONE, REG_WRITE_ALONE, REG_WRITE_GROUP };
static uint32_t reg_write(const Sm_Insn *in, uint32_t r) {
  if (writes_no_register(in->op)) return REG_WRITE_NONE;
  const uint32_t d = REG_D(in->raw);
  const uint32_t d2 = BITS(in->raw, 28, 8);
  uint32_t span = 1;
  if (in->op == SM_OP_TEXS || in->op == SM_OP_TLDS || in->op == SM_OP_TLD4S) {
    const bool first = d != SM_RZ && (r == d || r == ((d + 1u) & 0xffu));
    const bool second = d2 != SM_RZ && (r == d2 || r == ((d2 + 1u) & 0xffu));
    return first || second ? REG_WRITE_GROUP : REG_WRITE_NONE;
  }
  if (in->op == SM_OP_LDG || in->op == SM_OP_LDC || in->op == SM_OP_LDL || in->op == SM_OP_LD)
    span = (access_bytes(BITS(in->raw, 48, 3)) + 3u) / 4u;
  else if (in->op == SM_OP_ALD)
    span = BITS(in->raw, 47, 2) + 1u;
  else if (in->op == SM_OP_ATOM_CAS || in->op == SM_OP_SUATOM || sm_is_shared_atomic(in->op))
    span = 2u; /* at most (64-bit) */
  else if (in->op == SM_OP_SULD)
    span = surface_load_words(in->raw);
  else if (is_texture_op(in->op)) {
    if (d == SM_RZ) return REG_WRITE_NONE;
    span = (uint32_t)__builtin_popcount(BITS(in->raw, 31, 4));
  }
  if (r < d || r >= d + span) return REG_WRITE_NONE;
  return span == 1u ? REG_WRITE_ALONE : REG_WRITE_GROUP;
}

/* The latest instruction before `pc` writing register r, or -1 when it is
 * not certain: a control transfer or a branch target lies in between (another
 * path may join), the write is predicated - unless the consumer is
 * predicated the same way (`use_pred`) and no predicate is written in
 * between: if the consumer runs, so did it - or a load that may write
 * several registers covers r. Flow-stack pushes (SSY, PBK, PCNT) change
 * nothing. */
static int32_t last_def_pred(const Sm_Program *p, const bool *targeted, uint32_t pc, uint32_t r, uint32_t use_pred) {
  bool predicate_written = false;
  for (uint32_t back = 1; back <= GLOBAL_DEF_SEARCH && back <= pc; back++) {
    const uint32_t at = pc - back;
    const Sm_Insn *in = &p->insns[at];
    if (targeted[at + 1u]) return -1;
    if (in->op == SM_OP_SCHED || in->op == SM_OP_NOP || in->op == SM_OP_SSY || in->op == SM_OP_PBK ||
        in->op == SM_OP_PCNT)
      continue;
    if (is_flow(in->op)) return -1;
    const uint32_t write = reg_write(in, r);
    if (write == REG_WRITE_GROUP) return -1; /* written by a multi-register load */
    if (write == REG_WRITE_NONE) {
      if (writes_predicate(in)) predicate_written = true;
      continue;
    }
    if ((in->pred & 7u) == SM_PT && !(in->pred & 8u)) return (int32_t)at;
    return in->pred == use_pred && use_pred != SM_PT && !predicate_written ? (int32_t)at : -1;
  }
  return -1;
}

/* The latest write to register r before `pc`, when every path to pc runs
 * it: unpredicated, and each control transfer into (write, pc] comes from
 * inside [write, pc) - branches and SSY/PBK reconvergence points (their
 * SYNC/BRK lie between the push and the target). Loop heads (PCNT: CONT
 * may come from anywhere), calls and indirect branches give -1. Tears of
 * the Kingdom's deferred lighting loads one descriptor, then reads it
 * across several branches. */
/* An SSY / PBK at `push` (before the write at `def`) whose reconvergence
 * point lies past the write: control gets there from its SYNC / BRK, which
 * come after the push. With none between the push and the write, every
 * path to the target ran the write (Tears of the Kingdom's Depths: an SSY,
 * then the address of a RED, then branches that SYNC to the target). */
static bool push_spans_write(const Sm_Program *p, uint32_t push, uint32_t def) {
  const uint16_t op = p->insns[push].op;
  if (op != SM_OP_SSY && op != SM_OP_PBK) return false;
  const uint16_t leave = op == SM_OP_SSY ? SM_OP_SYNC : SM_OP_BRK;
  for (uint32_t at = push + 1u; at < def; at++)
    if (p->insns[at].op == leave) return false;
  return true;
}

static int32_t dominating_def(const Sm_Program *p, uint32_t pc, uint32_t r) {
  int32_t def = -1;
  for (uint32_t at = 0; at < pc; at++) {
    const Sm_Insn *in = &p->insns[at];
    if (in->op == SM_OP_SCHED || in->op == SM_OP_NOP || is_flow(in->op)) continue;
    const uint32_t write = reg_write(in, r);
    if (write != REG_WRITE_NONE) def = write == REG_WRITE_ALONE ? (int32_t)at : -2;
  }
  if (def < 0) return -1;
  const Sm_Insn *w = &p->insns[def];
  if ((w->pred & 7u) != SM_PT || (w->pred & 8u)) return -1;
  for (uint32_t at = 0; at < p->word_count; at++) {
    const Sm_Insn *in = &p->insns[at];
    if (in->op == SM_OP_BRX || in->op == SM_OP_CAL) return -1;
    if (in->target < 0) continue;
    const uint32_t target = (uint32_t)in->target;
    if (target <= (uint32_t)def || target > pc) continue;
    if (in->op == SM_OP_PCNT || at >= pc) return -1;
    if (at < (uint32_t)def && !push_spans_write(p, at, (uint32_t)def)) return -1;
  }
  return def;
}

/* The program's only write to register r (or the first of several
 * identical ones), or -1 when there are none, differing ones, or one is
 * predicated: then any read of r after it sees that value, wherever
 * control flow joins. */
static int32_t sole_def(const Sm_Program *p, uint32_t r) {
  int32_t found = -1;
  for (uint32_t at = 0; at < p->word_count; at++) {
    const Sm_Insn *in = &p->insns[at];
    if (in->op == SM_OP_SCHED || in->op == SM_OP_NOP || is_flow(in->op)) continue;
    const uint32_t write = reg_write(in, r);
    if (write == REG_WRITE_NONE) continue;
    if (write == REG_WRITE_GROUP || (in->pred & 7u) != SM_PT || (in->pred & 8u)) return -1;
    /* Several writes are as good as one when they are the same
     * instruction word (a branch's two arms loading the same address; an
     * LDC's place is only in the word). Not a copy of a register: that one
     * may hold another value in each arm. */
    if (found >= 0 && (p->insns[found].raw != in->raw || (in->op == SM_OP_MOV && in->form == SM_FORM_REG))) return -1;
    if (found < 0) found = (int32_t)at;
  }
  return found;
}

bool wgsl_window_writes(const Sm_Program *program, const Wgsl_Program_Desc *desc) {
  if (!desc->global_windows || desc->stage != SM_STAGE_PIXEL) return false;
  for (uint32_t pc = 0; pc < program->word_count; pc++)
    if (program->insns[pc].op == SM_OP_STG || sm_is_global_atomic(program->insns[pc].op)) return true;
  return false;
}

bool wgsl_reads_globals(const Sm_Program *program) {
  for (uint32_t pc = 0; pc < program->word_count; pc++)
    if (program->insns[pc].op == SM_OP_LDG || program->insns[pc].op == SM_OP_STG ||
        program->insns[pc].op == SM_OP_LD || program->insns[pc].op == SM_OP_ST)
      return true;
  return false;
}

typedef enum Globals_Of { GLOBALS_OF_LOADS, GLOBALS_OF_BOTH, GLOBALS_OF_STORES } Globals_Of;
static bool find_globals(const Sm_Program *program, Globals_Of of, Wgsl_Globals *out);

bool wgsl_find_globals(const Sm_Program *program, Wgsl_Globals *out) { return find_globals(program, GLOBALS_OF_LOADS, out); }

bool wgsl_find_pixel_globals(const Sm_Program *program, Wgsl_Globals *out) { return find_globals(program, GLOBALS_OF_BOTH, out); }

void wgsl_find_store_globals(const Sm_Program *program, Wgsl_Globals *out) { (void)find_globals(program, GLOBALS_OF_STORES, out); }

/* The buffer k for descriptor c[slot][offset], added if new; -1 when full. */
static int32_t globals_buffer(Wgsl_Globals *out, uint32_t slot, uint32_t offset) {
  uint32_t k = 0;
  while (k < out->count && !(out->slot[k] == slot && out->offset[k] == offset)) k++;
  if (k == out->count) {
    if (k == WGSL_MAX_GLOBALS) return -1;
    out->slot[k] = (uint8_t)slot;
    out->offset[k] = (uint16_t)offset;
    out->count++;
  }
  return (int32_t)k;
}

/* Every write to an LDG's address pair (lo, lo + 1) is a descriptor load
 * (MOV from, or IADD with, c[s][o] and c[s][o + 4]): each such descriptor
 * becomes a candidate buffer of the LDG at pc. False otherwise. */
static bool candidate_buffers(const Sm_Program *p, uint32_t pc, uint32_t lo, Wgsl_Globals *out) {
  uint32_t found = 0, first = 0xffu, mask = 0;
  for (uint32_t at = 0; at < p->word_count; at++) {
    const Sm_Insn *in = &p->insns[at];
    if (in->op == SM_OP_SCHED || in->op == SM_OP_NOP || is_flow(in->op)) continue;
    const uint32_t write_lo = reg_write(in, lo), write_hi = reg_write(in, (lo + 1u) & 0xffu);
    if (write_lo == REG_WRITE_NONE && write_hi == REG_WRITE_NONE) continue;
    if (write_lo == REG_WRITE_GROUP || write_hi == REG_WRITE_GROUP) return false; /* a texture result or wide load */
    if ((in->op != SM_OP_MOV && in->op != SM_OP_IADD) || in->form != SM_FORM_CBUF) return false;
    if (write_lo == REG_WRITE_NONE) continue; /* the high half is checked with its low half */
    bool paired = false;
    for (uint32_t at2 = 0; at2 < p->word_count && !paired; at2++) {
      const Sm_Insn *h = &p->insns[at2];
      paired = REG_D(h->raw) == ((lo + 1u) & 0xffu) && (h->op == SM_OP_MOV || h->op == SM_OP_IADD) &&
               h->form == SM_FORM_CBUF && h->cbuf == in->cbuf && h->imm == in->imm + 4u;
    }
    if (!paired || in->imm > 0xfff0u) return false;
    const int32_t k = globals_buffer(out, in->cbuf, in->imm);
    if (k < 0) return false;
    if (first == 0xffu) first = (uint32_t)k;
    else mask |= 1u << k;
    found++;
  }
  if (!found) return false;
  out->buffer_of[pc] = (uint8_t)first;
  out->also[pc] = (uint8_t)(mask & ~(1u << first));
  return true;
}

/* The write that register r holds at `pc` (under `pred`): the block's last
 * write, else the program's only one, else one every path runs; -1 none.
 * `targeted` NULL: where blocks begin is not known (a BRX). */
static int32_t traced_def(const Sm_Program *program, const bool *targeted, uint32_t pc, uint32_t r, uint32_t pred) {
  int32_t at = targeted ? last_def_pred(program, targeted, pc, r, pred) : -1;
  if (at < 0) at = sole_def(program, r);
  if (at < 0) at = dominating_def(program, pc, r);
  return at;
}

/* The constant load among the writes of r that covers it: LDC.64's second
 * register too (reg_write calls a wide load a group, which the finders
 * above refuse). -1 unless it is r's only write in the program, runs
 * unpredicated and lies before `pc`. */
static int32_t sole_wide_load(const Sm_Program *p, uint32_t pc, uint32_t r) {
  int32_t found = -1;
  for (uint32_t at = 0; at < p->word_count; at++) {
    const Sm_Insn *in = &p->insns[at];
    if (in->op == SM_OP_SCHED || in->op == SM_OP_NOP || is_flow(in->op) || reg_write(in, r) == REG_WRITE_NONE) continue;
    if (found >= 0 || in->op != SM_OP_LDC || in->pred != SM_PT) return -1;
    found = (int32_t)at;
  }
  return found >= 0 && (uint32_t)found < pc ? found : -1;
}

/* As sole_wide_load, inside the block that ends at `pc`: r's last write. */
static int32_t block_wide_load(const Sm_Program *p, const bool *targeted, uint32_t pc, uint32_t r) {
  for (uint32_t back = 1; back <= GLOBAL_DEF_SEARCH && back <= pc; back++) {
    const uint32_t at = pc - back;
    const Sm_Insn *in = &p->insns[at];
    if (targeted[at + 1u]) return -1;
    if (in->op == SM_OP_SCHED || in->op == SM_OP_NOP || in->op == SM_OP_SSY || in->op == SM_OP_PBK || in->op == SM_OP_PCNT) continue;
    if (is_flow(in->op)) return -1;
    if (reg_write(in, r) == REG_WRITE_NONE) continue;
    return in->op == SM_OP_LDC && in->pred == SM_PT ? (int32_t)at : -1;
  }
  return -1;
}

#define HANDLE_MOV_HOPS 4u

bool wgsl_trace_handle(const Sm_Program *program, uint32_t pc, uint32_t *slot, uint32_t *offset) {
  static _Thread_local bool targets[SM_MAX_WORDS + 1u];
  const bool *targeted = targets;
  memset(targets, 0, sizeof(targets));
  for (uint32_t at = 0; at < program->word_count; at++) {
    const int32_t target = program->insns[at].target;
    if (target >= 0 && (uint32_t)target < SM_MAX_WORDS) targets[target] = true;
    if (program->insns[at].op == SM_OP_BRX) targeted = NULL; /* its arms begin where a table says */
  }
  uint32_t r = sm_bindless_handle_reg(&program->insns[pc]);
  uint32_t pred = program->insns[pc].pred;
  for (uint32_t hop = 0; hop <= HANDLE_MOV_HOPS && r != SM_RZ; hop++) {
    int32_t at = traced_def(program, targeted, pc, r, pred);
    if (at < 0 && targeted) at = block_wide_load(program, targeted, pc, r);
    if (at < 0) at = sole_wide_load(program, pc, r);
    if (at < 0) return false;
    const Sm_Insn *in = &program->insns[at];
    if (in->op == SM_OP_MOV && in->form == SM_FORM_CBUF) {
      *slot = in->cbuf;
      *offset = in->imm;
      return true;
    }
    if (in->op == SM_OP_LDC) {
      const int32_t first = (int32_t)(BITS(in->raw, 20, 16) << 16) >> 16;
      if (REG_A(in->raw) != SM_RZ || first < 0 || access_bytes(BITS(in->raw, 48, 3)) < sizeof(uint32_t)) return false;
      *slot = BITS(in->raw, 36, 5);
      *offset = (uint32_t)first + ((r - REG_D(in->raw)) & 0xffu) * (uint32_t)sizeof(uint32_t);
      return true;
    }
    if (in->op != SM_OP_MOV || in->form != SM_FORM_REG) return false;
    r = REG_B(in->raw);
    pc = (uint32_t)at;
    pred = in->pred;
  }
  return false;
}

/* Register copies an address may pass through before its LDG: MOV Rlo = Rx,
 * MOV Rhi = Ry (Super Smash Bros. Ultimate's Donkey Kong and Pikachu
 * vertex programs). Each is followed back to the write of Rx / Ry. */
#define GLOBALS_MOV_HOPS 4u

static bool find_globals(const Sm_Program *program, Globals_Of of, Wgsl_Globals *out) {
  const bool allow_stg = of != GLOBALS_OF_LOADS;
  memset(out, 0, sizeof(*out));
  memset(out->buffer_of, 0xff, sizeof(out->buffer_of));
  static _Thread_local bool targeted[SM_MAX_WORDS + 1u];
  memset(targeted, 0, sizeof(targeted));
  for (uint32_t pc = 0; pc < program->word_count; pc++) {
    const int32_t target = program->insns[pc].target;
    if (target >= 0 && (uint32_t)target < SM_MAX_WORDS) targeted[target] = true;
  }
  /* A store whose address does not follow the pattern is left untraced
   * (buffer_of 0xff), not a failure: pool mode drops it anyway. */
  bool store = false;
#define GLOBALS_FAIL(...)                                    \
  do {                                                       \
    if (store) goto next;                                    \
    snprintf(out->why, sizeof(out->why), __VA_ARGS__);       \
    return false;                                            \
  } while (0)
  for (uint32_t pc = 0; pc < program->word_count; pc++) {
    const Sm_Insn *in = &program->insns[pc];
    store = false;
    if (of == GLOBALS_OF_STORES && in->op != SM_OP_STG && !sm_is_global_atomic(in->op)) continue;
    if ((in->op == SM_OP_STG && !allow_stg) || in->op == SM_OP_LD || in->op == SM_OP_ST)
      GLOBALS_FAIL("%s at %u", sm_op_name((Sm_Op)in->op), pc);
    /* A pixel program's ATOM / RED are stores too (window mode). */
    const bool atomic = allow_stg && sm_is_global_atomic(in->op);
    store = in->op == SM_OP_STG || atomic;
    if (in->op != SM_OP_LDG && !store) continue;
    const uint64_t w = in->raw;
    const uint32_t ra = REG_A(w);
    if (!BIT(w, atomic ? ATOM_WIDE_BIT : LDG_WIDE_BIT) || ra == SM_RZ)
      GLOBALS_FAIL("LDG at %u: a 32-bit address (R%u)", pc, ra);
    int32_t lo_at = last_def_pred(program, targeted, pc, ra, in->pred),
            hi_at = last_def_pred(program, targeted, pc, (ra + 1u) & 0xffu, in->pred);
    if (lo_at < 0) lo_at = sole_def(program, ra);
    if (hi_at < 0) hi_at = sole_def(program, (ra + 1u) & 0xffu);
    if (lo_at < 0) lo_at = dominating_def(program, pc, ra);
    if (hi_at < 0) hi_at = dominating_def(program, pc, (ra + 1u) & 0xffu);
    for (uint32_t hop = 0; hop < GLOBALS_MOV_HOPS && lo_at >= 0 && hi_at >= 0; hop++) {
      const Sm_Insn *l = &program->insns[lo_at], *h = &program->insns[hi_at];
      if (l->op != SM_OP_MOV || h->op != SM_OP_MOV || l->form != SM_FORM_REG || h->form != SM_FORM_REG) break;
      const uint32_t rl = REG_B(l->raw), rh = REG_B(h->raw);
      if (rl == SM_RZ || rh == SM_RZ) break;
      lo_at = traced_def(program, targeted, (uint32_t)lo_at, rl, l->pred);
      hi_at = traced_def(program, targeted, (uint32_t)hi_at, rh, h->pred);
    }
    /* The base plus a constant: Rlo = IADD32I.CC Rlo + imm over MOV Rlo =
     * c[slot][offset], Rhi = IADD.X RZ + c[slot][offset + 4] (Tears of the
     * Kingdom's Depths: a pixel program's REDs at +0x14, +0x18). The
     * descriptor is the base's. */
    bool offset_hop = false;
    if (lo_at >= 0 && hi_at >= 0) {
      const Sm_Insn *l = &program->insns[lo_at];
      if (l->op == SM_OP_IADD32I && BIT(l->raw, IADD32I_CC_BIT) && !BIT(l->raw, IADD32I_X_BIT) &&
          !BIT(l->raw, IADD32I_NEG_A_BIT) && REG_A(l->raw) != SM_RZ && !(l->pred & 8u)) {
        const int32_t base_at = traced_def(program, targeted, (uint32_t)lo_at, REG_A(l->raw), l->pred);
        if (base_at >= 0 && program->insns[base_at].op == SM_OP_MOV && program->insns[base_at].form == SM_FORM_CBUF &&
            !(program->insns[base_at].pred & 8u)) {
          lo_at = base_at;
          offset_hop = true;
        }
      }
    }
    if ((lo_at < 0 || hi_at < 0) && candidate_buffers(program, pc, ra, out)) continue;
    if (lo_at < 0 || hi_at < 0)
      GLOBALS_FAIL("LDG at %u: R%u/R%u not defined in the same block (%d, %d)", pc, ra, (ra + 1u) & 0xffu, lo_at, hi_at);
    const Sm_Insn *lo = &program->insns[lo_at], *hi = &program->insns[hi_at];
    /* The base alone: MOV Rlo = c[slot][offset], MOV Rhi = c[slot][offset + 4]
     * (the LDG's immediate carries the offset). */
    const bool moves = lo->op == SM_OP_MOV && hi->op == SM_OP_MOV && lo->form == SM_FORM_CBUF && hi->form == SM_FORM_CBUF &&
                       !(lo->pred & 8u) && !(hi->pred & 8u);
    if (offset_hop) {
      if (hi->op != SM_OP_IADD || hi->form != SM_FORM_CBUF || !BIT(hi->raw, IADD_CBUF_X_BIT) ||
          REG_A(hi->raw) != SM_RZ || BIT(hi->raw, 48) || BIT(hi->raw, 49) || (hi->pred & 8u))
        GLOBALS_FAIL("LDG at %u: base + constant with %s(form %u) at %d", pc, sm_op_name((Sm_Op)hi->op),
                     (unsigned)hi->form, hi_at);
      if (hi->cbuf != lo->cbuf || hi->imm != lo->imm + 4u || lo->imm > 0xfff0u)
        GLOBALS_FAIL("LDG at %u: c%u[0x%x] / c%u[0x%x]", pc, lo->cbuf, lo->imm, hi->cbuf, hi->imm);
    } else if (moves) {
      if (hi->cbuf != lo->cbuf || hi->imm != lo->imm + 4u || lo->imm > 0xfff0u)
        GLOBALS_FAIL("LDG at %u: c%u[0x%x] / c%u[0x%x]", pc, lo->cbuf, lo->imm, hi->cbuf, hi->imm);
    } else if ((lo->op != SM_OP_IADD && lo->op != SM_OP_ISCADD) || hi->op != SM_OP_IADD || lo->form != SM_FORM_CBUF ||
               hi->form != SM_FORM_CBUF)
      GLOBALS_FAIL("LDG at %u: address from %s(form %u) at %d / %s(form %u) at %d", pc, sm_op_name((Sm_Op)lo->op),
                   (unsigned)lo->form, lo_at, sm_op_name((Sm_Op)hi->op), (unsigned)hi->form, hi_at);
    /* (ISCADD.CC Rlo = (index << s) + c[slot][offset]: a scaled index on
     * the descriptor's base, carrying like IADD.CC - same bits.) */
    /* (ISCADD's bits 39-43 are its shift: no carry-in bit to check.) */
    const bool lo_carry_in = lo->op == SM_OP_IADD && BIT(lo->raw, IADD_CBUF_X_BIT);
    if (!moves && !offset_hop && (!BIT(lo->raw, IADD_CBUF_CC_BIT) || lo_carry_in || !BIT(hi->raw, IADD_CBUF_X_BIT) ||
                   REG_A(hi->raw) != SM_RZ || BIT(lo->raw, 48) || BIT(lo->raw, 49) || BIT(hi->raw, 48) || BIT(hi->raw, 49)))
      GLOBALS_FAIL("LDG at %u: IADD carry/negate shape", pc); /* no negations */
    if (hi->cbuf != lo->cbuf || hi->imm != lo->imm + 4u || lo->imm > 0xfff0u)
      GLOBALS_FAIL("LDG at %u: c%u[0x%x] / c%u[0x%x]", pc, lo->cbuf, lo->imm, hi->cbuf, hi->imm);
    uint32_t k = 0;
    while (k < out->count && !(out->slot[k] == lo->cbuf && out->offset[k] == lo->imm)) k++;
    if (k == out->count) {
      if (k == WGSL_MAX_GLOBALS) GLOBALS_FAIL("more than %u storage buffers", WGSL_MAX_GLOBALS);
      out->slot[k] = (uint8_t)lo->cbuf;
      out->offset[k] = (uint16_t)lo->imm;
      out->count++;
    }
    out->buffer_of[pc] = (uint8_t)k;
  next:;
  }
#undef GLOBALS_FAIL
  return true;
}

/* sm_atomic for a 32-bit word (size: SM_ATOM_U32 / S32 / F32). */
static void emit_atom_new(Out *o) {
  out_add(o, "fn atom_new(op: u32, size: u32, old: u32, v: u32) -> u32 {\n"
             "  let sg = size == %uu;\n  switch (op) {\n"
             "    case %uu: { if (size == %uu) { return U(F(old) + F(v)); } return old + v; }\n"
             "    case %uu: { if (sg) { return select(v, old, bitcast<i32>(old) < bitcast<i32>(v)); } return min(old, v); }\n"
             "    case %uu: { if (sg) { return select(v, old, bitcast<i32>(old) > bitcast<i32>(v)); } return max(old, v); }\n"
             "    case %uu: { return select(old + 1u, 0u, old >= v); }\n"
             "    case %uu: { return select(old - 1u, v, old == 0u || old > v); }\n"
             "    case %uu: { return old & v; }\n    case %uu: { return old | v; }\n    case %uu: { return old ^ v; }\n"
             "    case %uu: { return v; }\n    default: { return old; }\n  }\n}\n",
          SM_ATOM_S32, SM_ATOM_ADD, SM_ATOM_F32, SM_ATOM_MIN, SM_ATOM_MAX, SM_ATOM_INC, SM_ATOM_DEC, SM_ATOM_AND,
          SM_ATOM_OR, SM_ATOM_XOR, SM_ATOM_EXCH);
}

/* ATOM / RED in a pixel program's window mode: the address looked up in
 * its windows at run time (wfind), the word updated by WGSL's own atomic
 * where it has the operation (watomicAdd, ...), else by watomic's bounded
 * compare-exchange loop; outside every window nothing happens. */
static void emit_window_atom(Tr *t, const Sm_Insn *in) {
  const uint64_t w = in->raw;
  const bool red = in->op == SM_OP_RED;
  const uint32_t ra = REG_A(w), rv = red ? REG_D(w) : BITS(w, 20, 8), rd = REG_D(w);
  const uint32_t size = red ? BITS(w, 20, 3) : BITS(w, 49, 3), op = red ? BITS(w, 23, 3) : BITS(w, 52, 4);
  const int32_t off = (int32_t)(BITS(w, 28, 20) << 12) >> 12;
  if ((size != SM_ATOM_U32 && size != SM_ATOM_S32 && !(size == SM_ATOM_F32 && op == SM_ATOM_ADD)) || op > SM_ATOM_EXCH) {
    fail(t, "%s size %u op %u", sm_op_name((Sm_Op)in->op), size, op);
    return;
  }
  t->uses_globals = true;
  t->uses_atomics = true;
  EMIT("{ let a0 = %s; let ga = a0 + 0x%xu; let gh = %s %s; ", ra == SM_RZ ? "0u" : reg(t, ra).s, (uint32_t)off,
       BIT(w, 48) && ra != SM_RZ ? reg(t, (ra + 1u) & 0xffu).s : "0u",
       off >= 0 ? "+ select(0u, 1u, ga < a0)" : "- select(0u, 1u, ga > a0)");
  const Ex v = reg(t, rv);
  const char *native = native_atomic(op, size);
  if (native) {
    t->window_native |= 1u << op;
    EMIT("let gw = wfind(ga, gh); let old = w%s(gw, %s); ", native, v.s);
  } else {
    t->uses_window_loop = true;
    EMIT("let gw = wfind(ga, gh); let old = watomic(gw, %uu, %uu, %s); ", op, size, v.s);
  }
  if (!red && rd != SM_RZ) EMIT("if (gw.x != 0xffffffffu) { %s = old; } ", reg_dst(t, rd).s);
  EMIT("} ");
}

/* ATOM.CAS on a 32-bit word, in a compute program (gfind, gcas) or a pixel
 * program's window mode (wfind, wcas): fields and misses as emit_atom's. */
static void emit_atom_cas(Tr *t, const Sm_Insn *in) {
  const uint64_t w = in->raw;
  const uint32_t ra = REG_A(w), rb = REG_B(w), rd = REG_D(w);
  const int32_t off = (int32_t)(BITS(w, 28, 20) << 12) >> 12;
  if (BIT(w, SM_ATOM_CAS_WIDE_BIT)) {
    fail(t, "ATOM.CAS of 64 bits");
    return;
  }
  t->uses_globals = true;
  t->uses_atomics = true;
  t->uses_cas = true;
  EMIT("{ let a0 = %s; let ga = a0 + 0x%xu; let gh = %s %s; ", reg(t, ra).s, (uint32_t)off,
       BIT(w, ATOM_WIDE_BIT) && ra != SM_RZ ? reg(t, ra + 1u).s : "0u",
       off >= 0 ? "+ select(0u, 1u, ga < a0)" : "- select(0u, 1u, ga > a0)");
  EMIT(t->compute ? "let gw = gfind(ga, gh, 4u); let old = gcas(gw, %s, %s); " : "let gw = wfind(ga, gh); let old = wcas(gw, %s, %s); ",
       reg(t, rb).s, rb == SM_RZ ? "0u" : reg(t, rb + 1u).s);
  if (rd != SM_RZ) EMIT("if (gw.x != 0xffffffffu) { %s = old; } ", reg_dst(t, rd).s);
  EMIT("} ");
}

/* gcas(window and byte offset, compared, new): the old word. Compute has
 * no helper invocations, so the loop ends: an exchange is refused with an
 * equal word only by the weak form's chance failures. */
static void emit_compute_cas(Out *o, uint32_t count) {
  out_add(o, "fn gcas(a: vec2<u32>, c: u32, v: u32) -> u32 {\n  let i = a.y >> 2u;\n  switch (a.x) {\n");
  for (uint32_t k = 0; k < count; k++)
    out_add(o, "    case %uu: { if (i < arrayLength(&G%u)) { loop { let x = atomicCompareExchangeWeak(&G%u[i], c, v); "
               "if (x.exchanged || x.old_value != c) { return x.old_value; } } } }\n", k, k, k);
  out_add(o, "    default: {}\n  }\n  return 0u;\n}\n");
}

/* The W<n> buffer k is read and written through. */
static uint32_t window_binding(const Tr *t, uint32_t k) {
  return !t->vertex && t->d->window_shares[k] ? t->d->window_shares[k] - 1u : k;
}

/* A pixel program's updates of a word in its windows. In a helper
 * invocation, or past a discard, an atomic changes nothing and WGSL leaves
 * its result open: an exchange may never succeed there, and a loop waiting
 * for it would hang the GPU. So no loop here is without a bound:
 * - w<native>: WGSL's own atomic, no loop.
 * - watomic: the exchange may only fail ATOM_STILL_ROUNDS times in a row on
 *   a word that reads the same. A real pixel loses a round because another
 *   one changed the word, so it keeps its update however many compete
 *   (ATOM_MAX_ROUNDS stops a word that never rests).
 * - wcas: a refused exchange answers the word read after it, never the
 *   exchange's own result; where that is still the compared value it tries
 *   again, and in the end answers the compared value, as the interpreter
 *   does for helper lanes. A program's own retry loop then ends too. */
static void emit_window_updates(const Tr *t, Out *o) {
  const uint32_t count = t->globals.count;
  for (uint32_t op = SM_ATOM_ADD; op <= SM_ATOM_EXCH; op++) {
    if (!((t->window_native >> op) & 1u)) continue;
    const char *native = native_atomic(op, SM_ATOM_U32);
    out_add(o, "fn w%s(a: vec2<u32>, v: u32) -> u32 {\n  let i = a.y >> 2u;\n  switch (a.x) {\n", native);
    for (uint32_t k = 0; k < count; k++)
      out_add(o, "    case %uu: { if (i < arrayLength(&W%u)) { return %s(&W%u[i], v); } }\n", k, window_binding(t, k), native,
              window_binding(t, k));
    out_add(o, "    default: {}\n  }\n  return 0u;\n}\n");
  }
  if (t->uses_window_loop) {
    emit_atom_new(o);
    out_add(o, "fn watomic(a: vec2<u32>, op: u32, size: u32, v: u32) -> u32 {\n  let i = a.y >> 2u;\n"
               "  var o = 0u; var still = 0u;\n  switch (a.x) {\n");
    for (uint32_t k = 0; k < count; k++)
      out_add(o, "    case %uu: { if (i < arrayLength(&W%u)) { o = atomicLoad(&W%u[i]);\n"
                 "      for (var n = 0u; n < %uu && still < %uu; n = n + 1u) {\n"
                 "        if (atomicCompareExchangeWeak(&W%u[i], o, atom_new(op, size, o, v)).exchanged) { break; }\n"
                 "        let l = atomicLoad(&W%u[i]); still = select(0u, still + 1u, l == o); o = l;\n      } } }\n",
              k, window_binding(t, k), window_binding(t, k), ATOM_MAX_ROUNDS, ATOM_STILL_ROUNDS, window_binding(t, k),
              window_binding(t, k));
    out_add(o, "    default: {}\n  }\n  return o;\n}\n");
  }
  if (!t->uses_cas) return;
  out_add(o, "fn wcas(a: vec2<u32>, c: u32, v: u32) -> u32 {\n  let i = a.y >> 2u;\n  switch (a.x) {\n");
  for (uint32_t k = 0; k < count; k++)
    out_add(o, "    case %uu: { if (i < arrayLength(&W%u)) {\n      for (var n = 0u; n < %uu; n = n + 1u) {\n"
               "        if (atomicCompareExchangeWeak(&W%u[i], c, v).exchanged) { break; }\n"
               "        let l = atomicLoad(&W%u[i]); if (l != c) { return l; }\n      }\n      return c; } }\n",
            k, window_binding(t, k), ATOM_STILL_ROUNDS, window_binding(t, k), window_binding(t, k));
  out_add(o, "    default: {}\n  }\n  return 0u;\n}\n");
}

/* LDG from buffer k: the 64-bit address relative to its base, in range,
 * read from its copy in the pool P, or with t->windows from its mirror
 * W<k>; zeros outside (wgsl_find_globals). In window mode a pixel
 * program's STG stores the same way (nothing outside). */
static void emit_ldg(Tr *t, const Sm_Insn *in, uint32_t pc) {
  const uint64_t w = in->raw;
  const bool store = in->op == SM_OP_STG;
  const uint32_t k = t->globals.buffer_of[pc];
  if (k == 0xffu) {
    fail(t, "global memory (%s): %s", store ? "STG" : "LDG", t->globals.why[0] ? t->globals.why : "not traced");
    return;
  }
  t->uses_globals = true;
  const uint32_t size = BITS(w, 48, 3), n = access_bytes(size), table = t->vertex ? WGSL_DRAW_GLOBALS : WGSL_DRAW_PS_GLOBALS;
  if (store && n < 4u) {
    fail(t, "sub-word STG");
    return;
  }
  const int32_t off = (int32_t)(BITS(w, 20, 24) << 8) >> 8;
  const uint32_t ra = REG_A(w), dr = REG_D(w);
  EMIT("{ let a0 = %s; let ga = a0 + 0x%xu; let gh = %s %s; var gok = false; var gat = 0u; var gk = 0u; ", reg(t, ra).s,
       (uint32_t)off, reg(t, (ra + 1u) & 0xffu).s, off >= 0 ? "+ select(0u, 1u, ga < a0)" : "- select(0u, 1u, ga > a0)");
  /* The buffer the address falls in: the traced one, then any candidates. */
  const uint32_t candidates = (1u << k) | t->globals.also[pc];
  for (uint32_t c = 0; c < WGSL_MAX_GLOBALS; c++) {
    if (!(candidates & (1u << c))) continue;
    const uint32_t gb = table + WGSL_GLOBAL_WORDS * c;
    EMIT("{ let rel = ga - D[%uu]; let rh = gh - D[%uu] - select(0u, 1u, ga < D[%uu]); ", gb, gb + 1u, gb);
    EMIT("if (!gok && rh == 0u && rel <= D[%uu] && D[%uu] - rel >= %uu) { gok = true; gat = D[%uu] + rel; gk = %uu; } } ",
         gb + 2u, gb + 2u, n, gb + 3u, c);
  }
  if (store) {
    for (uint32_t i = 0; i < n / 4u; i++)
      EMIT("if (gok) { wst(gk, gat + %uu, %s); } ", 4u * i,
           dr == SM_RZ || ((dr + i) & 0xffu) == SM_RZ ? "0u" : reg(t, dr + i).s);
    EMIT("} ");
    return;
  }
  const char *word = t->windows ? "wword(gk, " : "gword(";
  if (n < 4u) {
    if (dr != SM_RZ) {
      const Ex d = reg_dst(t, dr);
      EMIT("%s = select(0u, %sgat) & 0x%xu, gok); ", d.s, word, n == 1u ? 0xffu : 0xffffu);
      sign_extend_small(t, size, &d);
    }
  } else {
    for (uint32_t i = 0; i < n / 4u; i++) {
      if (dr == SM_RZ || ((dr + i) & 0xffu) == SM_RZ) continue;
      EMIT("%s = select(0u, %sgat + %uu), gok); ", reg_dst(t, dr + i).s, word, 4u * i);
    }
  }
  EMIT("} ");
}

/* Window mode's reads and writes of mirror k at byte b (unaligned reads
 * as gword's; a store's word is b's). */
static void emit_window_head(const Tr *t, Out *o) {
  const uint32_t base = t->vertex ? WGSL_VS_WINDOW_BINDING_BASE : WGSL_PS_WINDOW_BINDING_BASE;
  const uint32_t table = t->vertex ? WGSL_DRAW_GLOBALS : WGSL_DRAW_PS_GLOBALS;
  const bool write = wgsl_window_writes(t->p, t->d), atomic = t->uses_atomics;
  for (uint32_t k = 0; k < t->globals.count; k++)
    if (window_binding(t, k) == k)
      out_add(o, "@group(0) @binding(%u) var<storage, %s> W%u: array<%s>;\n", base + k, write ? "read_write" : "read", k,
              atomic ? "atomic<u32>" : "u32");
  out_add(o, "fn wload(k: u32, i: u32) -> u32 {\n  switch (k) {\n");
  for (uint32_t k = 0; k < t->globals.count; k++)
    out_add(o, atomic ? "    case %uu: { if (i < arrayLength(&W%u)) { return atomicLoad(&W%u[i]); } }\n"
                      : "    case %uu: { if (i < arrayLength(&W%u)) { return W%u[i]; } }\n", k, window_binding(t, k), window_binding(t, k));
  out_add(o, "    default: {}\n  }\n  return 0u;\n}\n");
  out_add(o, "fn wword(k: u32, b: u32) -> u32 {\n"
             "  let s = (b & 3u) * 8u; let lo = wload(k, b >> 2u);\n"
             "  if (s == 0u) { return lo; }\n"
             "  return (lo >> s) | (wload(k, (b >> 2u) + 1u) << (32u - s));\n}\n");
  if (!write) return;
  out_add(o, "fn wst(k: u32, b: u32, v: u32) {\n  let i = b >> 2u;\n  switch (k) {\n");
  for (uint32_t k = 0; k < t->globals.count; k++)
    out_add(o, atomic ? "    case %uu: { if (i < arrayLength(&W%u)) { atomicStore(&W%u[i], v); } }\n"
                      : "    case %uu: { if (i < arrayLength(&W%u)) { W%u[i] = v; } }\n", k, window_binding(t, k), window_binding(t, k));
  out_add(o, "    default: {}\n  }\n}\n");
  if (!atomic) return;
  /* (window, byte offset in its mirror) of the word at hi:lo, or window ~0. */
  out_add(o, "fn wfind(lo: u32, hi: u32) -> vec2<u32> {\n");
  for (uint32_t k = 0; k < t->globals.count; k++) {
    const uint32_t b = table + WGSL_GLOBAL_WORDS * k;
    out_add(o, "  { let rel = lo - D[%uu]; let rh = hi - D[%uu] - select(0u, 1u, lo < D[%uu]);\n"
               "    if (rh == 0u && rel <= D[%uu] && D[%uu] - rel >= 4u) { return vec2<u32>(%uu, D[%uu] + rel); } }\n",
            b, b + 1u, b, b + 2u, b + 2u, k, b + 3u);
  }
  out_add(o, "  return vec2<u32>(0xffffffffu, 0u);\n}\n");
  emit_window_updates(t, o);
}

static const char k_gword[] =
    "fn gword(b: u32) -> u32 {\n"
    "  let s = (b & 3u) * 8u; let lo = P[b >> 2u];\n"
    "  if (s == 0u) { return lo; }\n"
    "  return (lo >> s) | (P[(b >> 2u) + 1u] << (32u - s));\n"
    "}\n";

const char *wgsl_vertex_pull_source(void) { return k_vertex_pull; }

static void emit_vertex_io(Out *o, const Wgsl_Program_Desc *d) {
  if (d->vertex_pull) {
    out_add(o, "@group(0) @binding(%u) var<storage, read> R: array<u32>;\n", WGSL_VS_RESIDENT_BINDING);
    out_add(o, "%s", k_vertex_pull);
    out_add(o, "struct VIn {\n  @builtin(vertex_index) vi: u32,\n  @builtin(instance_index) ii: u32,\n}\n");
  } else {
    out_add(o, "struct VIn {\n  @location(%u) ids: vec4<u32>,\n", WGSL_VERTEX_ID_LOCATION);
    for (uint32_t i = 0; i < d->input_count; i++) out_add(o, "  @location(%u) a%u: vec4<u32>,\n", i + 1u, i);
    out_add(o, "}\n");
  }
  emit_vout(o, d);
}

/* The stream-output form's declarations and entry point: one invocation a
 * vertex, R (the buffer its streams are in) also written. */
static void emit_stream_out_head(Out *o) {
  out_add(o, "@group(0) @binding(%u) var<storage, read_write> R: array<u32>;\n", WGSL_CS_WINDOW_BINDING_BASE);
  out_add(o, "%s", k_vertex_pull);
  out_add(o, "@compute @workgroup_size(%u)\nfn cs(@builtin(global_invocation_id) gid: vec3<u32>) {\n", WGSL_SO_WORKGROUP);
  out_add(o, "  if (gid.x >= D[%uu]) { return; }\n", WGSL_SO_VERTICES);
  out_add(o, "  let vid = D[%uu] + gid.x; let iid = D[%uu];\n", WGSL_SO_FIRST, WGSL_DRAW_VS_INSTANCE);
}

static void emit_stream_out_epilogue(Out *o, const Wgsl_Program_Desc *d) {
  for (uint32_t b = 0, w = 0; b < WGSL_SO_BUFFERS; w += d->so_comps[b++]) {
    if (!d->so_comps[b]) continue;
    const uint32_t at = WGSL_SO_BUFFER(b);
    out_add(o, "  for (var k = 0u; k < %uu; k++) {\n    let q = %uu + %uu * k; let i = D[q] + gid.x * D[%uu]; let lo = D[q + 1u]; "
               "let hi = D[q + 2u];\n",
            WGSL_SO_PLACES, at + 1u, WGSL_SO_PLACE_WORDS, at);
    for (uint32_t c = 0; c < d->so_comps[b]; c++)
      out_add(o, "    if (i + %uu >= lo && i + %uu < hi) { R[i + %uu] = aout[%uu]; }\n", c, c, c, (uint32_t)d->so_word[w + c]);
    out_add(o, "  }\n");
  }
}

static void emit_vertex_epilogue(Out *o, const Wgsl_Program_Desc *d) {
  const uint32_t vp = WGSL_DRAW_VIEWPORT, pw = SM_ATTR_POSITION / 4u;
  out_add(o, "  var o: VOut;\n");
  out_add(o, "  let vp_clip = vec4<f32>(F(aout[%uu]), F(aout[%uu]), F(aout[%uu]), F(aout[%uu]));\n", pw, pw + 1u, pw + 2u,
          pw + 3u);
  /* The viewport swizzle: a signed copy of one clip-space component each. */
  out_add(o, "  let vp_sw = D[%uu];\n", vp + WGSL_VP_SWIZZLE);
  static const char comp_name[4] = {'x', 'y', 'z', 'w'};
  for (uint32_t c = 0; c < 4u; c++)
    out_add(o, "  let %c = select(1.0, -1.0, ((vp_sw >> %uu) & %uu) != 0u) * vp_clip[(vp_sw >> %uu) & 3u];\n", comp_name[c],
            c * WGSL_VP_SWIZZLE_SHIFT, WGSL_VP_SWIZZLE_NEGATE, c * WGSL_VP_SWIZZLE_SHIFT + 1u);
  /* Window coordinates times w (no division until the GPU's). */
  out_add(o, "  var xw = x; var yw = y; var zw = z;\n");
  out_add(o, "  if ((D[%uu] & %uu) != 0u) { xw = x * F(D[%uu]) + F(D[%uu]) * w; yw = y * F(D[%uu]) + F(D[%uu]) * w; "
             "zw = z * F(D[%uu]) + F(D[%uu]) * w; }\n",
          vp + WGSL_VP_FLAGS, WGSL_VP_TRANSFORM, vp + WGSL_VP_SCALE, vp + WGSL_VP_OFFSET, vp + WGSL_VP_SCALE + 1u,
          vp + WGSL_VP_OFFSET + 1u, vp + WGSL_VP_SCALE + 2u, vp + WGSL_VP_OFFSET + 2u);
  out_add(o, "  if ((D[%uu] & %uu) != 0u) { yw = F(D[%uu]) * w - yw; }\n", WGSL_DRAW_FLAGS, WGSL_DRAW_LOWER_LEFT,
          WGSL_DRAW_SURFACE_HEIGHT);
  out_add(o, "  o.pos = vec4<f32>(xw / F(D[%uu]) * 2.0 - w, w - yw / F(D[%uu]) * 2.0, zw, w);\n",
          vp + WGSL_VP_TARGET, vp + WGSL_VP_TARGET + 1u);
  for (uint32_t l = 0; l < d->varying_count; l++) {
    const bool flat = (d->flat_mask >> l) & 1u;
    char comp[4][48];
    for (uint32_t c = 0; c < 4u; c++) {
      const uint16_t word = d->output_word[l][c];
      const bool persp = (d->perspective[l] >> c) & 1u;
      if (word >= SM_ATTRIBUTE_WORDS) snprintf(comp[c], sizeof(comp[c]), flat ? "0u" : "0.0");
      else if (flat) snprintf(comp[c], sizeof(comp[c]), "aout[%uu]", word);
      else snprintf(comp[c], sizeof(comp[c]), persp ? "F(aout[%uu])" : "F(aout[%uu]) * w", word);
    }
    out_add(o, "  o.v%u = vec4<%s>(%s, %s, %s, %s);\n", l, flat ? "u32" : "f32", comp[0], comp[1], comp[2], comp[3]);
  }
  for (uint32_t k = 0, n = 0; k < SM_CLIP_PLANES; k++) { /* the enabled planes, packed */
    if (!((d->clip_planes >> k) & 1u)) continue;
    const uint32_t word = SM_ATTR_CLIP_DISTANCE / 4u + k;
    if (d->clip_varyings) out_add(o, "  o.cd%u[%u] = F(aout[%uu]);\n", n / 4u, n % 4u, word);
    else out_add(o, "  o.cd[%u] = F(aout[%uu]);\n", n, word);
    n++;
  }
  out_add(o, "  return o;\n");
}

/* "fn quad_read": quad lane k's value of `v` (SHFL in a quad). */
static const char k_quad[] =
    /* Bit-exact neighbour reads: each 16-bit half is an exact small float,
     * so its derivative is the exact difference to the neighbour. */
    "fn quad_x_(v: u32, ql: u32) -> u32 {\n"
    "  let lo = f32(v & 0xffffu); let hi = f32(v >> 16u); let s = select(1.0, -1.0, (ql & 1u) != 0u);\n"
    "  return u32(lo + s * dpdxFine(lo)) | (u32(hi + s * dpdxFine(hi)) << 16u);\n"
    "}\n"
    "fn quad_y_(v: u32, ql: u32) -> u32 {\n"
    "  let lo = f32(v & 0xffffu); let hi = f32(v >> 16u); let s = select(1.0, -1.0, (ql & 2u) != 0u);\n"
    "  return u32(lo + s * dpdyFine(lo)) | (u32(hi + s * dpdyFine(hi)) << 16u);\n"
    "}\n"
    /* Quad lane k's value of v, read from lane ql. */
    "fn quad_read_(v: u32, k: u32, ql: u32) -> u32 {\n"
    "  let x = quad_x_(v, ql); let y = quad_y_(v, ql); let xy = quad_y_(x, ql); let d = k ^ ql;\n"
    "  return select(select(v, x, d == 1u), select(y, xy, d == 3u), d >= 2u);\n"
    "}\n";

static void emit_outputs(Tr *t, Out *o) {
  const Sm_Header *h = &t->p->header;
  uint8_t color_reg[WGSL_MAX_TARGETS][4];
  uint32_t r = 0;
  memset(color_reg, 0xff, sizeof(color_reg));
  for (uint32_t tg = 0; tg < WGSL_MAX_TARGETS; tg++)
    for (uint32_t c = 0; c < 4; c++)
      if ((h->omap_target >> (4u * tg + c)) & 1u) color_reg[tg][c] = (uint8_t)r++;
  const uint32_t depth_reg = r + SM_DEPTH_OUTPUT_SKIP; /* past the sample mask's register (raster3d.c setup_state) */
  /* Alpha test against target 0's alpha (output_pixel). */
  const uint8_t ar = color_reg[0][3];
  out_add(o, "  if (D[%uu] != 0u && !tcmp(D[%uu] - 1u, %s, F(D[%uu]))) { discard; }\n", WGSL_DRAW_ALPHA_FUNC,
          WGSL_DRAW_ALPHA_FUNC, ar == 0xffu ? "1.0" : ex("F(%s)", reg(t, ar).s).s, WGSL_DRAW_ALPHA_REF);
  const bool depth = h->omap_depth && !t->d->drop_depth;
  if (!t->d->target_count && !depth) return;
  out_add(o, "  var fo: FOut;\n");
  const uint32_t outputs = t->d->dual_source ? 2u : t->d->target_count; /* dual source: target 1's colour is the second */
  for (uint32_t tg = 0; tg < outputs && tg < WGSL_MAX_TARGETS; tg++) {
    const uint32_t src = t->d->mrt || t->d->dual_source ? tg : 0u;
    const uint32_t target = t->d->dual_source ? 0u : tg;
    const bool unorm = (t->d->target_unorm_mask >> target) & 1u, snorm = (t->d->target_snorm_mask >> target) & 1u;
    Ex comp[4];
    for (uint32_t c = 0; c < 4; c++) {
      const uint8_t cr = color_reg[src][c];
      comp[c] = cr == 0xffu ? ex(c == 3u ? "0x3f800000u" : "0u") : reg(t, cr);
      if (cr != 0xffu && unorm) comp[c] = ex("U(sat(F(%s)))", comp[c].s);
      if (cr != 0xffu && snorm) comp[c] = ex("U(select(clamp(F(%s), -1.0, 1.0), 0.0, isnan_(F(%s))))", comp[c].s, comp[c].s);
    }
    out_add(o, "  fo.c%u = bitcast<%s>(vec4<u32>(%s, %s, %s, %s));\n", tg, target_type(t->d, tg), comp[0].s, comp[1].s,
            comp[2].s, comp[3].s);
  }
  if (depth) out_add(o, "  fo.depth = F(%s);\n", reg(t, depth_reg).s);
  out_add(o, "  return fo;\n");
}

/* A compute program's declarations and entry point: the global-memory
 * windows and their lookup, shared memory, the barrier bookkeeping. */
static void emit_compute_head(const Tr *t, Out *o) {
  const Wgsl_Program_Desc *d = t->d;
  for (uint32_t k = 0; k < d->window_count; k++)
    out_add(o, "@group(0) @binding(%u) var<storage, read_write> G%u: array<%s>;\n", WGSL_CS_WINDOW_BINDING_BASE + k, k,
            t->uses_atomics ? "atomic<u32>" : "u32");
  if (t->uses_globals) {
    /* (window, byte offset) of an n-byte access at hi:lo, or window ~0. */
    out_add(o, "fn gfind(lo: u32, hi: u32, n: u32) -> vec2<u32> {\n");
    /* The uniform buffers are numbered after every window, and looked into
     * first: a window is its whole mirror, wider than its storage buffer. */
    for (uint32_t w = 0; w < d->window_count + d->uniform_count; w++) {
      const uint32_t k = w < d->uniform_count ? WGSL_CS_MAX_WINDOWS + w : w - d->uniform_count;
      const uint32_t b = WGSL_CS_WINDOWS + WGSL_CS_WINDOW_WORDS * k;
      out_add(o, "  { let rel = lo - D[%uu]; let rh = hi - D[%uu] - select(0u, 1u, lo < D[%uu]);\n"
                 "    if (rh == 0u && rel <= D[%uu] && D[%uu] - rel >= n) { return vec2<u32>(%uu, rel); } }\n",
              b, b + 1u, b, b + 2u, b + 2u, k);
    }
    out_add(o, "  return vec2<u32>(0xffffffffu, 0u);\n}\n");
    out_add(o, "fn gld(a: vec2<u32>) -> u32 {\n  let i = a.y >> 2u;\n  switch (a.x) {\n");
    for (uint32_t k = 0; k < d->window_count; k++)
      out_add(o, t->uses_atomics ? "    case %uu: { if (i < arrayLength(&G%u)) { return atomicLoad(&G%u[i]); } }\n"
                                 : "    case %uu: { if (i < arrayLength(&G%u)) { return G%u[i]; } }\n", k, k, k);
    for (uint32_t k = 0; k < d->uniform_count; k++)
      out_add(o, "    case %uu: { return D[D[%uu] + i]; }\n", WGSL_CS_MAX_WINDOWS + k,
              WGSL_CS_UNIFORMS + WGSL_CS_WINDOW_WORDS * k + 3u);
    out_add(o, "    default: {}\n  }\n  return 0u;\n}\n");
    out_add(o, "fn gst(a: vec2<u32>, v: u32) {\n  let i = a.y >> 2u;\n  switch (a.x) {\n");
    for (uint32_t k = 0; k < d->window_count; k++)
      out_add(o, t->uses_atomics ? "    case %uu: { if (i < arrayLength(&G%u)) { atomicStore(&G%u[i], v); } }\n"
                                 : "    case %uu: { if (i < arrayLength(&G%u)) { G%u[i] = v; } }\n", k, k, k);
    out_add(o, "    default: {}\n  }\n}\n");
    if (t->uses_atomics) {
      emit_atom_new(o);
      /* The old word; a compare-exchange loop: each round one lane wins, and
       * compute has no helper invocations, so it ends (satomic's as well). */
      out_add(o, "fn gatomic(a: vec2<u32>, op: u32, size: u32, v: u32) -> u32 {\n  let i = a.y >> 2u;\n  switch (a.x) {\n");
      for (uint32_t k = 0; k < d->window_count; k++)
        out_add(o, "    case %uu: { if (i < arrayLength(&G%u)) { loop { let o = atomicLoad(&G%u[i]); "
                   "if (atomicCompareExchangeWeak(&G%u[i], o, atom_new(op, size, o, v)).exchanged) { return o; } } } }\n",
                k, k, k, k);
      out_add(o, "    default: {}\n  }\n  return 0u;\n}\n");
      if (t->uses_cas) emit_compute_cas(o, d->window_count);
    }
  }
  if (t->uses_shared)
    out_add(o, "var<workgroup> sh: array<%s, %u>;\n", t->shared_atomics ? "atomic<u32>" : "u32", d->shared_bytes / 4u);
  if (t->uses_shared_loop) {
    if (!t->uses_atomics) emit_atom_new(o); /* else written with the windows' */
    out_add(o, "fn satomic(i: u32, op: u32, size: u32, v: u32) -> u32 {\n  var o = 0u;\n  loop {\n    o = atomicLoad(&sh[i]);\n"
               "    if (atomicCompareExchangeWeak(&sh[i], o, atom_new(op, size, o, v)).exchanged) { break; }\n  }\n  return o;\n}\n");
  }
  out_add(o, "var<workgroup> cs_wait: atomic<u32>;\nvar<workgroup> cs_count: u32;\n");
  out_add(o, "@compute @workgroup_size(%u, %u, %u)\nfn cs(@builtin(local_invocation_id) lid: vec3<u32>, "
             "@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lidx: u32%s) {\n",
          d->block[0], d->block[1], d->block[2], t->uses_subgroups ? ", @builtin(subgroup_invocation_id) sgl: u32" : "");
}

/* ---- unused helpers ----------------------------------------------- */

/* The prelude and texture helpers are written whole, and a program calls
 * few of them: in TOTK's shaders 28% of the text was functions nothing
 * reaches. Chrome's GPU process keeps ~115 bytes per byte of WGSL for
 * each live module, and parses and compiles them all, so they are taken
 * out of the finished text. Top-level items open at a line starting in
 * column 0 (not a closing brace or a comment); an attribute line without
 * a ';' (the compute entry point's) belongs to the line after it. */
#define PRUNE_MAX_ITEMS 512u

typedef struct Prune_Item {
  uint32_t start, end;
  uint32_t name, name_len; /* of "fn NAME(" (name_len 0: not a function - always kept) */
  bool live;
} Prune_Item;

static bool opens_item(char c) { return c != ' ' && c != '\t' && c != '}' && c != '/' && c != '\n'; }
static bool ident_char(char c) { return isalnum((unsigned char)c) || c == '_'; }

/* Marks the functions item `k` calls live; returns how many it marked. */
static uint32_t mark_calls(const char *text, Prune_Item *items, uint32_t count, uint32_t k) {
  uint32_t marked = 0;
  for (uint32_t at = items[k].start; at < items[k].end; at++) {
    if (!ident_char(text[at]) || (at > items[k].start && ident_char(text[at - 1]))) continue;
    uint32_t end = at;
    while (end < items[k].end && ident_char(text[end])) end++;
    if (end < items[k].end && text[end] == '(') {
      for (uint32_t f = 0; f < count; f++) {
        if (items[f].live || items[f].name_len != end - at || memcmp(text + items[f].name, text + at, end - at) != 0) continue;
        items[f].live = true;
        marked++;
      }
    }
    at = end;
  }
  return marked;
}

/* Removes the functions no entry point reaches from `text`; returns its new length. */
static size_t prune_unused_functions(char *text, size_t len) {
  static _Thread_local Prune_Item items[PRUNE_MAX_ITEMS];
  uint32_t count = 0;
  for (size_t at = 0; at < len;) {
    if (count == PRUNE_MAX_ITEMS) return len; /* not a shape this pass knows: keep it all */
    Prune_Item *item = &items[count++];
    item->start = (uint32_t)at;
    item->name = item->name_len = 0;
    const char *eol = memchr(text + at, '\n', len - at);
    size_t next = eol ? (size_t)(eol - text) + 1u : len;
    if (text[at] == '@' && memchr(text + at, ';', next - at) == NULL && next < len) {
      eol = memchr(text + next, '\n', len - next); /* the entry point's attributes: one item with it */
      next = eol ? (size_t)(eol - text) + 1u : len;
    } else if (!strncmp(text + at, "fn ", 3)) {
      uint32_t end = (uint32_t)at + 3u;
      while (end < len && ident_char(text[end])) end++;
      item->name = (uint32_t)at + 3u;
      item->name_len = end - item->name;
    }
    while (next < len && !opens_item(text[next])) {
      eol = memchr(text + next, '\n', len - next);
      next = eol ? (size_t)(eol - text) + 1u : len;
    }
    item->end = (uint32_t)next;
    item->live = item->name_len == 0;
    at = next;
  }
  /* Live: everything but functions, then whatever live items call. */
  for (bool grew = true; grew;) {
    grew = false;
    for (uint32_t k = 0; k < count; k++) {
      if (items[k].live && mark_calls(text, items, count, k)) grew = true;
    }
  }
  size_t out = 0;
  for (uint32_t k = 0; k < count; k++) {
    if (!items[k].live) continue;
    memmove(text + out, text + items[k].start, items[k].end - items[k].start);
    out += items[k].end - items[k].start;
  }
  text[out] = '\0';
  return out;
}

/* Whether `program` uses its warp only to share out atomic adds: every
 * lane votes true, the lane the ballot elects (its highest bit, FLO) adds
 * the ballot's count to a counter, and SHFL hands each lane that lane's
 * result, to which it adds its rank in the ballot. NVIDIA's compiler makes
 * this of `atomicAdd(counter, 1)`. Which lanes run together at a vote is
 * the hardware's business, so a warp whose lanes all came apart is a valid
 * run: each lane then votes for, elects and reads itself, whatever the
 * control flow around it, and no subgroup is needed. Pokemon Scarlet's
 * per-frame culling (0xdfda7f73) appends to its lists this way in nested
 * branches; untranslated it took the CPU 10 ms a frame. */
#define VOTE_TRUE_MASK ((7ull << 39) | (1ull << 42))
#define VOTE_TRUE (7ull << 39) /* the vote is PT, not negated */
#define FLO_PLAIN_MASK ((0xffffull << 48) | (1ull << 41) | (1ull << 40))
#define FLO_PLAIN (0x5c30ull << 48) /* FLO.U32 Rd, Rb: neither signed, .SH nor inverted */
#define POPC_PLAIN_MASK ((0xffffull << 48) | (1ull << 40))
#define POPC_PLAIN (0x5c08ull << 48) /* POPC Rd, Rb: not inverted */
#define SHFL_ELECTED_MASK ((3ull << 30) | (1ull << 29) | (1ull << 28) | (0x1fffull << 34))
#define SHFL_ELECTED ((1ull << 29) | (0x1full << 34)) /* SHFL.IDX, lane in a register, the whole warp */
#define ANY_PREDICATE 16u /* guards: P0-PT, each plain or negated */

/* The VOTE whose ballot `op` (a plain FLO or POPC) at `pc` reads, or -1. */
static int32_t ballot_of(const Sm_Program *program, const bool *targeted, int32_t pc, uint16_t op, uint64_t mask, uint64_t plain) {
  if (pc < 0 || program->insns[pc].op != op || (program->insns[pc].raw & mask) != plain) return -1;
  const int32_t vote = last_def_pred(program, targeted, (uint32_t)pc, REG_B(program->insns[pc].raw), SM_PT);
  return vote >= 0 && program->insns[vote].op == SM_OP_VOTE ? vote : -1;
}

/* The VOTE of the election the SHFL at `pc` ends, or -1: its lane is the
 * ballot's highest, its value the result of an ATOM.ADD.U32 (guarded: the
 * elected lane's) of the ballot's count. */
static int32_t election_of(const Sm_Program *program, const bool *targeted, uint32_t pc) {
  const Sm_Insn *in = &program->insns[pc];
  if ((in->raw & SHFL_ELECTED_MASK) != SHFL_ELECTED) return -1;
  const int32_t flo = last_def_pred(program, targeted, pc, REG_B(in->raw), SM_PT);
  const int32_t vote = ballot_of(program, targeted, flo, SM_OP_FLO, FLO_PLAIN_MASK, FLO_PLAIN);
  if (vote < 0) return -1;
  int32_t atom = -1;
  for (uint32_t guard = 0; guard < ANY_PREDICATE && atom < 0; guard++)
    if (guard != SM_PT) atom = last_def_pred(program, targeted, pc, REG_A(in->raw), guard);
  if (atom < 0) return -1;
  const Sm_Insn *add = &program->insns[atom];
  if (add->op != SM_OP_ATOM || add->pred == SM_PT || BITS(add->raw, 49, 3) != SM_ATOM_U32 || BITS(add->raw, 52, 4) != SM_ATOM_ADD) return -1;
  const int32_t count = last_def_pred(program, targeted, (uint32_t)atom, REG_B(add->raw), SM_PT);
  return ballot_of(program, targeted, count, SM_OP_POPC, POPC_PLAIN_MASK, POPC_PLAIN) == vote ? vote : -1;
}

static bool elects_lanes(const Sm_Program *program, const Wgsl_Program_Desc *desc) {
  static _Thread_local bool targeted[SM_MAX_WORDS + 1u], elects[SM_MAX_WORDS + 1u];
  bool indirect = false, any = false;
  memset(targeted, 0, sizeof(targeted));
  memset(elects, 0, sizeof(elects));
  for (uint32_t pc = 0; pc < program->word_count; pc++) {
    const Sm_Insn *in = &program->insns[pc];
    if (in->target >= 0 && (uint32_t)in->target < SM_MAX_WORDS) targeted[in->target] = targeted[norm_pc((uint32_t)in->target)] = true;
    indirect = indirect || in->op == SM_OP_BRX;
  }
  if (indirect && !desc->brx_known) return false; /* a jump may land anywhere */
  for (uint32_t k = 0; indirect && k < desc->brx_target_count; k++) targeted[desc->brx_target[k]] = true;
  for (uint32_t pc = 0; pc < program->word_count; pc++) {
    const Sm_Insn *in = &program->insns[pc];
    if (in->op != SM_OP_SHFL) continue;
    const int32_t vote = in->pred == SM_PT ? election_of(program, targeted, pc) : -1;
    if (vote < 0) return false;
    elects[vote] = any = true;
  }
  /* A ballot used for anything else might be compared between lanes. */
  for (uint32_t pc = 0; pc < program->word_count; pc++) {
    const Sm_Insn *in = &program->insns[pc];
    if (in->op == SM_OP_VOTE && (!elects[pc] || in->pred != SM_PT || (in->raw & VOTE_TRUE_MASK) != VOTE_TRUE)) return false;
  }
  return any;
}

static bool diverges(const Sm_Program *program) {
  for (uint32_t pc = 0; pc < program->word_count; pc++)
    if (is_conditional_flow(&program->insns[pc])) return true;
  return false;
}

Wgsl_Result wgsl_translate(const Sm_Program *program, const Wgsl_Program_Desc *desc, char *buffer, size_t capacity) {
  Wgsl_Result res;
  memset(&res, 0, sizeof(res));
  res.text = buffer;
  if (capacity) buffer[0] = '\0';
  static _Thread_local Tr tr;
  Tr *t = &tr;
  memset(t, 0, sizeof(*t));
  t->p = program;
  t->d = desc;
  t->ok = true;
  t->vertex = desc->stage == SM_STAGE_VERTEX;
  t->compute = desc->stage == SM_STAGE_COMPUTE;
  t->cbt = t->vertex ? WGSL_DRAW_VS_CBUF_TABLE : WGSL_DRAW_CBUF_TABLE;
  t->windows = desc->global_windows && !t->compute;
  memset(t->globals.buffer_of, 0xff, sizeof(t->globals.buffer_of));
  if (t->vertex && wgsl_reads_globals(program) && !wgsl_find_globals(program, &t->globals))
    memset(t->globals.buffer_of, 0xff, sizeof(t->globals.buffer_of)); /* its LDGs stay untranslated */
  /* A pixel program with atomics alone binds buffers in window mode only. */
  if (!t->vertex && !t->compute && (wgsl_reads_globals(program) || (t->windows && program->global_atomics)) &&
      !wgsl_find_pixel_globals(program, &t->globals))
    memset(t->globals.buffer_of, 0xff, sizeof(t->globals.buffer_of));
  const uint8_t want_stage = t->compute ? SM_STAGE_COMPUTE : t->vertex ? SM_STAGE_VERTEX : SM_STAGE_PIXEL;
  if (program->header.stage != want_stage)
    fail(t, t->compute ? "not a compute program" : t->vertex ? "not a vertex program" : "not a pixel program");
  /* A compute program: lanes are workgroup invocations - no quads, no
   * attributes, no textures yet; warp votes and shuffles have no WGSL
   * equivalent without subgroups. */
  if (t->compute) {
    if (!desc->block[0] || !desc->block[1] || !desc->block[2] ||
        (uint32_t)desc->block[0] * desc->block[1] * desc->block[2] > WGSL_CS_MAX_INVOCATIONS)
      fail(t, "workgroup %ux%ux%u", desc->block[0], desc->block[1], desc->block[2]);
    if (desc->window_count > WGSL_CS_MAX_WINDOWS) fail(t, "%u windows", desc->window_count);
    if (desc->uniform_count > WGSL_CS_MAX_UNIFORMS) fail(t, "%u uniform buffers by address", desc->uniform_count);
    if (desc->shared_bytes > WGSL_CS_MAX_SHARED_BYTES) fail(t, "%u bytes of shared memory", desc->shared_bytes);
    t->lone_lanes = (!desc->subgroups || diverges(program)) && elects_lanes(program, desc);
    for (uint32_t pc = 0; pc < program->word_count && t->ok; pc++) {
      const uint16_t op = program->insns[pc].op;
      if (sm_is_shared_atomic(op)) t->shared_atomics = true;
      if (op == SM_OP_KIL || op == SM_OP_IPA || op == SM_OP_FSWZADD || op == SM_OP_ALD || op == SM_OP_AST ||
          op == SM_OP_OUT || op == SM_OP_LD || op == SM_OP_ST || sm_is_bindless_texture_op(op) ||
          op == SM_OP_TMML) /* textures sample level 0, as a vertex stage's */
        fail(t, "%s in a compute program", sm_op_name((Sm_Op)op));
      /* Warp shuffles and votes: through subgroups, unpredicated, where no
       * control transfer is conditional - every lane then reaches each one
       * in the same dispatch-loop round, and the subgroup is the warp. */
      if ((op == SM_OP_SHFL || op == SM_OP_VOTE) && !t->lone_lanes) {
        if (!desc->subgroups) fail(t, "%s without subgroups", sm_op_name((Sm_Op)op));
        else if ((program->insns[pc].pred & 7u) != SM_PT || (program->insns[pc].pred & 8u))
          fail(t, "predicated %s", sm_op_name((Sm_Op)op));
        for (uint32_t f = 0; f < program->word_count && t->ok; f++) {
          const Sm_Insn *fi = &program->insns[f];
          if (is_conditional_flow(fi))
            fail(t, "%s with divergent control flow (%s at %u)", sm_op_name((Sm_Op)op), sm_op_name((Sm_Op)fi->op), f);
        }
      }
    }
  }
  if (t->vertex && desc->input_count + 1u > (desc->vertex_pull ? WGSL_VSI_MAX : 16u))
    fail(t, "%u vertex inputs", desc->input_count);
  /* A vertex stage has no quads (derivatives, discard) or pixel inputs;
   * its texture reads take level 0 (TEX.B, ... and TMML stay on the CPU path:
   * a bindless handle needs a shaded probe, and TMML derivatives). */
  for (uint32_t pc = 0; t->vertex && pc < program->word_count && t->ok; pc++) {
    const uint16_t op = program->insns[pc].op;
    if (op == SM_OP_KIL || op == SM_OP_IPA || op == SM_OP_SHFL || op == SM_OP_FSWZADD ||
        sm_is_bindless_texture_op(op) || op == SM_OP_TMML)
      fail(t, "%s in a vertex program", sm_op_name((Sm_Op)op));
  }
  if (desc->stream_out) {
    uint32_t words = 0;
    for (uint32_t b = 0; b < WGSL_SO_BUFFERS; b++) words += desc->so_comps[b];
    if (!t->vertex || !desc->vertex_pull) fail(t, "stream output of a program that is not a pulled vertex program");
    else if (!words || words > WGSL_SO_MAX_WORDS) fail(t, "%u words streamed out a vertex", words);
    else if (t->globals.count || wgsl_reads_globals(program)) fail(t, "stream output of a program reading global memory");
  }
  if (desc->varying_count > WGSL_MAX_VARYINGS) fail(t, "%u varyings", desc->varying_count);
  if (desc->dual_source && (desc->target_count != 1u || desc->target_int_mask)) fail(t, "dual-source blending of %u targets", desc->target_count);
  if (desc->target_count > WGSL_MAX_TARGETS) fail(t, "%u targets", desc->target_count);
  if (capacity < 4096u) fail(t, "buffer too small");
  if (!t->ok) {
    res.ok = false;
    memcpy(res.reason, t->reason, sizeof(res.reason));
    return res;
  }
  /* The body is built in the back half of the buffer, then the header
   * (declarations, which depend on what the body used) in the front, and
   * the body is moved up behind it. */
  const size_t half = capacity / 2u;
  t->body.buf = buffer + half;
  t->body.cap = capacity - half;
  find_blocks(t);
  find_indirect_blocks(t);
  t->straight = !t->compute; /* compute: the barrier phases need the dispatch loop */
  /* A compute program without a barrier has one phase: it can be
   * structured like a graphics program (most of Tears of the Kingdom's:
   * 10 of 11 in its opening), which Apple's compiler takes about half as
   * long over (wgsl.c's structured flow). */
  bool cs_bars = false;
  for (uint32_t pc = 0; pc < program->word_count && t->compute; pc++)
    if (t->reached[pc] && is_bar_sync(&program->insns[pc])) cs_bars = true;
  for (uint32_t pc = 0; pc < program->word_count; pc++)
    if (t->reached[pc] && is_flow(program->insns[pc].op)) t->straight = false;
  t->straight_live = true;
  t->uniform_flow = t->straight;
  t->structured = false;
  static _Thread_local Sc sc;
  t->sc = &sc;
  sc.why = !sc_enabled() ? "VOLAND_WGSL_DISPATCH" : (cs_bars ? "a compute program with a barrier" : "BRX with unknown targets");
  if (!t->straight && !cs_bars && (!t->indirect || desc->brx_known) && sc_enabled()) {
    t->structured = sc_build(t) && sc_loops(t) && sc_regions(t);
    if (t->structured) t->structured = sc_emit(t) && !t->body.overflow; /* set while emitting: lod_expr reads it */
    if (!t->structured) { /* what it emitted goes: the dispatch loop instead */
      t->body.len = 0;
      t->body.overflow = false;
      t->quad_live = false;
    }
  }
  for (uint32_t pc = 0; pc < program->word_count && t->ok && !t->structured && (!t->straight || t->straight_live); pc++)
    if (t->leader[pc] && t->reached[pc]) emit_block(t, pc);
  Out head = {buffer, half, 0, false};
  /* Outputs reference registers too: emit them into a scratch tail first
   * by running them against the header buffer later; they only add to
   * reg_used, so collect that before writing declarations. */
  if (!t->vertex && !t->compute) {
    char scratch[2048];
    Out probe = {scratch, sizeof(scratch), 0, false};
    emit_outputs(t, &probe);
  }
  if (!t->ok) {
    res.ok = false;
    memcpy(res.reason, t->reason, sizeof(res.reason));
    buffer[0] = '\0';
    return res;
  }
  /* Directives first: subgroup operations, which run where every lane
   * follows the same path (the compute check) - beyond what WGSL's
   * uniformity analysis can see through the dispatch loop. */
  if (t->uses_subgroups || t->quad_live) out_add(&head, "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n");
  if (desc->dual_source) out_add(&head, "enable dual_source_blending;\n");
  if (t->vertex && desc->clip_planes && !desc->clip_varyings) out_add(&head, "enable clip_distances;\n");
  for (size_t i = 0; i < sizeof(k_prelude) / sizeof(k_prelude[0]); i++)
    out_add(&head, k_prelude[i], t->cbt, t->cbt, cbuf_array(t), t->cbt);
  if (!t->compute) out_add(&head, "@group(0) @binding(%u) var<storage, read> P: array<u32>;\n", WGSL_POOL_BINDING);
  if (!t->vertex && !t->compute) out_add(&head, "%s", k_quad);
  if (t->uses_globals && !t->compute && !t->windows) out_add(&head, "%s", k_gword);
  if (t->uses_globals && t->windows) emit_window_head(t, &head);
  if (t->uses_image)
    out_add(&head, "@group(0) @binding(%u) var<storage, read_write> I0: array<atomic<u32>>;\n", WGSL_PS_IMAGE_BINDING);
  for (uint32_t k = 0; k < WGSL_CS_MAX_IMAGES; k++)
    if ((t->images_used >> k) & 1u)
      out_add(&head, "@group(0) @binding(%u) var image%u: texture_storage_2d_array<%s, write>;\n", WGSL_CS_IMAGE_BINDING_BASE + k, k,
              wgsl_storage_format(desc->image_format[k], true));
  if (t->quad_live) out_add(&head, "%s", k_quad_live);
  bool cubes = false;
  for (uint32_t i = 0; i < desc->texture_count && i < WGSL_MAX_TEXTURES; i++)
    cubes |= ((t->textures_used >> i) & 1u) && hw_cube(desc, i);
  if (cubes) out_add(&head, "%s", k_cubev);
  for (uint32_t i = 0; i < desc->texture_count && i < WGSL_MAX_TEXTURES; i++) {
    if (!((t->textures_used >> i) & 1u)) continue;
    const Tex_Extra extra = {(desc->folded_mask >> i) & 1u, (t->textures_offset >> i) & 1u,
                             (t->textures_gather_offsets >> i) & 1u, (t->textures_grad >> i) & 1u,
                             (t->textures_dims_level >> i) & 1u, t->quad_live};
    if (hw_cube(desc, i)) {
      emit_cube_helpers(&head, i, (desc->cube_array_mask >> i) & 1u, &extra);
      continue;
    }
    emit_texture_helpers(&head, i, desc->sample_type[i],
                         ((desc->hw_sample_mask >> i) & 1u) && desc->sample_type[i] == WGSL_SAMPLE_FLOAT && !extra.folded,
                         (desc->planar_mask >> i) & 1u, (t->textures_shadow >> i) & 1u, &extra);
  }
  if (t->compute) {
    emit_compute_head(t, &head);
  } else if (t->vertex) {
    /* A pulled record may make several instances (GPU_DRAW_INSTANCES_SHIFT). */
    if (desc->stream_out) emit_stream_out_head(&head);
    else emit_vertex_io(&head, desc);
    if (desc->stream_out) {
      /* The entry point is open. */
    } else if (desc->vertex_pull)
      out_add(&head, "@vertex fn vs(vin: VIn) -> VOut {\n  let vid = vin.vi; let iid = D[%uu] + vin.ii;\n", WGSL_DRAW_VS_INSTANCE);
    else
      out_add(&head, "@vertex fn vs(vin: VIn) -> VOut {\n  let vid = vin.ids.x; let iid = vin.ids.y;\n");
    /* No quads in a vertex stage: lane id, lane masks and votes see lane 0
     * of a one-lane warp. */
    out_add(&head, "  let ql = 0u;\n");
    out_add(&head, "  var ain: array<u32, %u>; var aout: array<u32, %u>;\n  aout[%uu] = 0x3f800000u;\n",
            SM_ATTRIBUTE_WORDS, SM_ATTRIBUTE_WORDS, SM_ATTR_POSITION / 4u + 3u);
    /* A generic output the program does not write reads as (0, 0, 0, 1):
     * Pokemon Scarlet's sky pass divides by the w of a position its
     * full-screen vertex program writes only x and y of (0 made the whole
     * sky one colour, black). */
    for (uint32_t l = 0; l < desc->varying_count; l++)
      for (uint32_t c = 0; c < 4u; c++) {
        const uint16_t word = desc->output_word[l][c];
        if (word >= SM_ATTR_GENERIC / 4u && word < SM_ATTR_GENERIC / 4u + 4u * SM_ATTR_GENERIC_COUNT && (word & 3u) == 3u)
          out_add(&head, "  aout[%uu] = 0x3f800000u;\n", word);
      }
    for (uint32_t i = 0; desc->stream_out && i < WGSL_SO_MAX_WORDS; i++) { /* likewise */
      const uint8_t word = desc->so_word[i];
      if (word >= SM_ATTR_GENERIC / 4u && word < SM_ATTR_GENERIC / 4u + 4u * SM_ATTR_GENERIC_COUNT && (word & 3u) == 3u)
        out_add(&head, "  aout[%uu] = 0x3f800000u;\n", (uint32_t)word);
    }
    for (uint32_t v = 0; v < SM_ATTR_GENERIC_COUNT; v++) {
      const uint8_t loc = desc->input_location[v];
      if (loc == 0xffu || loc >= desc->input_count) continue;
      if (desc->vertex_pull) {
        out_add(&head, "  { let a = vfetch(%uu, vid, %s);", WGSL_DRAW_VS_INPUTS + WGSL_VSI_WORDS * loc,
                desc->stream_out ? "0u" : "vin.ii");
        for (uint32_t c = 0; c < 4u; c++) out_add(&head, " ain[%uu] = a[%u];", SM_ATTR_GENERIC / 4u + 4u * v + c, c);
        out_add(&head, " }\n");
      } else {
        for (uint32_t c = 0; c < 4u; c++)
          out_add(&head, "  ain[%uu] = vin.a%u[%u];\n", SM_ATTR_GENERIC / 4u + 4u * v + c, loc, c);
      }
    }
  } else {
    const bool depth = program->header.omap_depth && !desc->drop_depth;
    emit_io(&head, desc, depth);
    const bool has_out = desc->target_count || depth;
    out_add(&head, "@fragment fn fs(fin: VOut, @builtin(front_facing) ff: bool%s)%s {\n",
            t->quad_live ? ", @builtin(subgroup_invocation_id) sgl: u32" : "", has_out ? " -> FOut" : "");
    if (t->quad_live) out_add(&head, "  qnx = 1u << quadSwapX(sgl); qny = 1u << quadSwapY(sgl); qhl = ~subgroupBallot(true).x;\n");
    for (uint32_t k = 0; desc->clip_varyings && k < WGSL_CLIP_VECTORS(desc->clip_planes); k++)
      out_add(&head, "  if (any(fin.cd%u < vec4<f32>(0.0))) { discard; }\n", k); /* behind a user clip plane */
    out_add(&head, "  let ql = (u32(fin.pos.x) & 1u) | ((u32(fin.pos.y) & 1u) << 1u);\n");
    out_add(&head, "  let fy = select(fin.pos.y, F(D[%uu]) - fin.pos.y, (D[%uu] & %uu) != 0u);\n",
            WGSL_DRAW_SURFACE_HEIGHT, WGSL_DRAW_FLAGS, WGSL_DRAW_LOWER_LEFT);
  }
  for (uint32_t r = 0; r < SM_RZ; r++)
    if ((t->reg_used[r / 8u] >> (r % 8u)) & 1u) out_add(&head, "  var r%u: u32;\n", r);
  out_add(&head, "  var _d: u32;\n  var p0: bool; var p1: bool; var p2: bool; var p3: bool; var p4: bool; var p5: bool; "
                 "var p6: bool;\n  var ccz: bool; var ccs: bool; var ccc: bool; var cco: bool;\n");
  out_add(&head, "  let %s = D[%uu] >> 1u;\n", ROUNDED, WGSL_DRAW_FLAGS); /* zero, opaque (ROUNDED) */
  for (uint32_t s = 0; s < SM_CBUF_SLOTS; s++)
    if ((t->cbuf_slots >> s) & 1u)
      out_add(&head, "  let cbB%u = D[%uu]; let cbN%u = D[%uu];\n", s, t->cbt + 2u * s, s, t->cbt + 2u * s + 1u);
  if (t->uses_local) out_add(&head, "  var lm: array<u32, %u>;\n", LOCAL_WORDS);
  if (t->kill_helpers) out_add(&head, "  var kd = false;\n");
  if (t->straight) {
    out_add(&head, "  loop {\n");
  } else if (t->structured) {
    out_add(&head, "  var xd = false; var xf = false; var steps = 0u;\n  loop {\n");
  } else {
    out_add(&head, "  var fsk: array<u32, %u>; var fst: array<u32, %u>; var fsd = 0u;\n", FLOW_DEPTH, FLOW_DEPTH);
    out_add(&head, "  var cst: array<u32, %u>; var csd = 0u;\n", SM_STACK_DEPTH);
    out_add(&head, "  var pc = %uu; var steps = 0u;\n", norm_pc(1u));
    if (t->compute)
      out_add(&head, "  var bar = false;\n  loop {\n  bar = false; steps = 0u;\n  loop {\n    if (pc >= %uu || bar) { break; }\n", PC_FAULT);
    else if (t->vertex) out_add(&head, "  loop {\n    if (pc >= %uu) { break; }\n", PC_FAULT);
    else out_add(&head, "  loop {\n    if (pc >= %uu) { if (pc != %uu) { discard; } break; }\n", PC_FAULT, PC_DONE);
    out_add(&head, "    steps = steps + 1u; if (steps > %uu) { pc = %uu; continue; }\n", MAX_BLOCK_STEPS, PC_FAULT);
    out_add(&head, "    switch (pc) {\n");
  }
  if (head.overflow || t->body.overflow || head.len + t->body.len + 4096u > capacity) {
    res.ok = false;
    snprintf(res.reason, sizeof(res.reason), "WGSL exceeds %zu bytes", capacity);
    buffer[0] = '\0';
    return res;
  }
  memmove(buffer + head.len, t->body.buf, t->body.len);
  head.len += t->body.len;
  head.cap = capacity;
  if (t->straight) out_add(&head, "%s  }\n", t->straight_live ? "    break;\n" : "");
  else if (t->structured) out_add(&head, t->vertex || t->compute ? "    break;\n  }\n" : "    break;\n  }\n  if (xf) { discard; }\n");
  else out_add(&head, "    default: { pc = %uu; }\n    }\n  }\n", PC_FAULT);
  if (t->compute && t->structured) {
    /* One phase: nothing to meet for. */
  } else if (t->compute) {
    /* Every invocation is at a barrier or done: the workgroup meets (in
     * uniform control flow), and another phase runs while any is waiting. */
    out_add(&head, "  if (bar) { atomicAdd(&cs_wait, 1u); }\n  workgroupBarrier();\n"
                   "  if (lidx == 0u) { cs_count = atomicExchange(&cs_wait, 0u); }\n"
                   "  if (workgroupUniformLoad(&cs_count) == 0u) { break; }\n  }\n");
  } else if (desc->stream_out) {
    emit_stream_out_epilogue(&head, desc);
  } else if (t->vertex) {
    emit_vertex_epilogue(&head, desc);
  } else {
    if (t->kill_helpers) out_add(&head, "  if (kd) { discard; }\n");
    emit_outputs(t, &head);
  }
  out_add(&head, "}\n");
  if (head.overflow) {
    res.ok = false;
    snprintf(res.reason, sizeof(res.reason), "WGSL exceeds %zu bytes", capacity);
    buffer[0] = '\0';
    return res;
  }
  res.ok = true;
  res.length = prune_unused_functions(buffer, head.len);
  res.cbuf_slots = t->cbuf_slots;
  res.dispatch = !t->straight && !t->structured;
  res.dispatch_why = res.dispatch ? t->sc->why : NULL;
  return res;
}

static bool is_texture_op(uint16_t op) {
  return sm_is_texture_op(op);
}

_Static_assert(offsetof(Wgsl_Program_Desc, binding_of) == 0 &&
                   offsetof(Wgsl_Program_Desc, texture_count) == sizeof(((Wgsl_Program_Desc *)0)->binding_of),
               "wgsl_default_desc zeroes the fields after binding_of from texture_count on");
void wgsl_clear_bindings(Wgsl_Program_Desc *desc, const Sm_Program *program) {
  if (sm_texture_pcs_complete(program)) { /* a translation and its hash read these entries only */
    for (uint32_t k = 0; k < program->texture_pc_count; k++) desc->binding_of[program->texture_pcs[k]] = WGSL_NO_BINDING;
    return;
  }
  memset(desc->binding_of, WGSL_NO_BINDING, program->word_count < SM_MAX_WORDS ? program->word_count : SM_MAX_WORDS);
}

void wgsl_default_desc(const Sm_Program *program, Wgsl_Program_Desc *desc, uint32_t max_varyings) {
  if (max_varyings > WGSL_MAX_VARYINGS) max_varyings = WGSL_MAX_VARYINGS;
  /* Every field after binding_of (the first) zeroed; binding_of only as far as the program reaches. */
  memset(&desc->texture_count, 0, sizeof(*desc) - offsetof(Wgsl_Program_Desc, texture_count));
  wgsl_clear_bindings(desc, program);
  memset(desc->varying_location, 0xff, sizeof(desc->varying_location));
  const Sm_Header *h = &program->header;
  for (uint32_t v = 0; v < SM_ATTR_GENERIC_COUNT && desc->varying_count < max_varyings; v++) {
    bool used = false, flat = true;
    for (uint32_t c = 0; c < 4u; c++) {
      const uint8_t mode = h->input_interp[v * 4u + c];
      if (mode == SM_INTERP_UNUSED) continue;
      used = true;
      if (mode != SM_INTERP_CONSTANT) flat = false;
    }
    if (!used) continue;
    if (flat) desc->flat_mask |= 1u << desc->varying_count;
    desc->varying_location[v] = (uint8_t)desc->varying_count++;
  }
  if (sm_texture_pcs_complete(program)) {
    for (uint32_t k = 0; k < program->texture_pc_count && desc->texture_count < WGSL_MAX_TEXTURES; k++) {
      desc->binding_of[program->texture_pcs[k]] = (uint8_t)desc->texture_count;
      desc->sample_type[desc->texture_count++] = WGSL_SAMPLE_FLOAT;
    }
  } else {
    for (uint32_t pc = 0; pc < program->word_count && pc < SM_MAX_WORDS; pc++) {
      if (!is_texture_op(program->insns[pc].op) || desc->texture_count >= WGSL_MAX_TEXTURES) continue;
      desc->binding_of[pc] = (uint8_t)desc->texture_count;
      desc->sample_type[desc->texture_count++] = WGSL_SAMPLE_FLOAT;
    }
  }
  for (uint32_t t = 0; t < WGSL_MAX_TARGETS; t++)
    if ((h->omap_target >> (4u * t)) & 0xfu) desc->target_count = t + 1u;
  desc->mrt = h->mrt_enable;
  desc->stage = h->stage == SM_STAGE_VERTEX ? SM_STAGE_VERTEX : SM_STAGE_PIXEL;
  memset(desc->input_location, 0xff, sizeof(desc->input_location));
  memset(desc->output_word, 0xff, sizeof(desc->output_word));
  if (desc->stage != SM_STAGE_VERTEX) return;
  /* A vertex program alone: every input vector it reads is supplied, and
   * each output vector becomes the next varying, interpolated with
   * perspective (tests and diagnostics; draws use the pixel program's). */
  desc->varying_count = 0;
  desc->flat_mask = 0;
  for (uint32_t v = 0; v < SM_ATTR_GENERIC_COUNT; v++) {
    if ((h->input_generic[v / 8u] >> ((v % 8u) * 4u)) & 0xfu) desc->input_location[v] = (uint8_t)desc->input_count++;
    if (!((h->output_generic[v / 8u] >> ((v % 8u) * 4u)) & 0xfu) || desc->varying_count >= max_varyings) continue;
    const uint32_t l = desc->varying_count++;
    for (uint32_t c = 0; c < 4u; c++) {
      desc->output_word[l][c] = (uint16_t)(SM_ATTR_GENERIC / 4u + 4u * v + c);
      desc->perspective[l] |= (uint8_t)(1u << c);
    }
  }
}

void wgsl_desc_defaults(const Sm_Program *program, Wgsl_Desc_Defaults *defaults, uint32_t max_varyings) {
  Wgsl_Program_Desc desc;
  wgsl_default_desc(program, &desc, max_varyings);
  memcpy(defaults->tail, &desc.texture_count, sizeof(defaults->tail));
}

void wgsl_default_desc_from(const Sm_Program *program, const Wgsl_Desc_Defaults *defaults, Wgsl_Program_Desc *desc,
                            uint32_t max_varyings) {
  if (!sm_texture_pcs_complete(program)) {
    wgsl_default_desc(program, desc, max_varyings);
    return;
  }
  memcpy(&desc->texture_count, defaults->tail, sizeof(defaults->tail));
  wgsl_clear_bindings(desc, program);
  /* As wgsl_default_desc numbers them (its texture_count is in the tail). */
  for (uint32_t k = 0; k < program->texture_pc_count && k < WGSL_MAX_TEXTURES; k++)
    desc->binding_of[program->texture_pcs[k]] = (uint8_t)k;
}

/* FNV-1a over 8-byte words (a binding table hashed whole is up to 4096
 * bytes), then the tail bytewise; wgsl_desc_hash finishes with an
 * avalanche so the low bits (the shader table slot) see every input bit. */
#define DESC_HASH_PRIME 0x100000001b3ull
static uint64_t desc_mix(uint64_t h, const void *data, size_t n) {
  const uint8_t *b = (const uint8_t *)data;
  size_t i = 0;
  for (; i + 8u <= n; i += 8u) {
    uint64_t w;
    memcpy(&w, b + i, sizeof(w));
    h = (h ^ w) * DESC_HASH_PRIME;
  }
  for (; i < n; i++) h = (h ^ b[i]) * DESC_HASH_PRIME;
  return h;
}

/* ---- BRX jump tables ---------------------------------------------- */

#define BRX_LOOKBACK 24u      /* instructions searched back for a register's definition */
#define BRX_SCAN_ENTRIES 64u  /* a table without a clamp: words read until one is no target */
#define LDC_SIZE_32 4u
#define BRX_INDEX_SHIFT 2u    /* index * 4: one word per entry */

/* Whether `in` might write register `r` in a way the search cannot follow:
 * wide destinations (loads, textures) cover up to four registers from D. */
static bool brx_clobbers(const Sm_Insn *in, uint32_t r) {
  const uint32_t d = REG_D(in->raw);
  if (d == r) return true;
  const bool wide = sm_is_texture_op(in->op) || in->op == SM_OP_LDC || in->op == SM_OP_LD || in->op == SM_OP_LDG ||
                    in->op == SM_OP_ALD || in->op == SM_OP_LDL || in->op == SM_OP_SHFL || in->op == SM_OP_SULD ||
                    in->op == SM_OP_SUATOM || in->op == SM_OP_ATOM_CAS || sm_is_shared_atomic(in->op);
  return wide && d != SM_RZ && d < r && r - d < 4u;
}

/* The instruction defining register `r` for word `pc`: searched back over
 * straight-line code, -1 when a branch, a wide write or the budget comes
 * first. */
static int32_t brx_def(const Sm_Program *p, uint32_t pc, uint32_t r) {
  uint32_t seen = 0;
  while (pc > 0 && seen < BRX_LOOKBACK) {
    pc--;
    if (pc % 4u == 0) continue; /* scheduling words */
    const Sm_Insn *in = &p->insns[pc];
    seen++;
    if (is_control(in->op) || in->op == SM_OP_SSY || in->op == SM_OP_PBK || in->op == SM_OP_PCNT) return -1;
    if (!brx_clobbers(in, r)) continue;
    return REG_D(in->raw) == r && (in->pred & 7u) == SM_PT && !(in->pred & 8u) ? (int32_t)pc : -1;
  }
  return -1;
}

void wgsl_find_brx_tables(const Sm_Program *program, Wgsl_Brx_Tables *out) {
  memset(out, 0, sizeof(*out));
  out->resolvable = true;
  for (uint32_t pc = 0; pc < program->word_count && pc < SM_MAX_WORDS; pc++) {
    const Sm_Insn *in = &program->insns[pc];
    if (pc % 4u == 0 || in->op != SM_OP_BRX) continue;
    if (out->count >= WGSL_MAX_BRX) {
      out->resolvable = false;
      return;
    }
    /* LDC Rt = c[slot][Ri + first] (32 bits) defines the BRX register. */
    const int32_t ldc = brx_def(program, pc, REG_A(in->raw));
    const Sm_Insn *l = ldc >= 0 ? &program->insns[ldc] : NULL;
    if (!l || l->op != SM_OP_LDC || BITS(l->raw, 48, 3) != LDC_SIZE_32 || BITS(l->raw, 36, 5) >= SM_CBUF_SLOTS ||
        sm_ldc_segmented(l->raw)) {
      out->resolvable = false;
      return;
    }
    const uint32_t k = out->count++;
    out->pc[k] = (uint16_t)pc;
    out->slot[k] = (uint8_t)BITS(l->raw, 36, 5);
    out->first[k] = (uint16_t)BITS(l->raw, 20, 16);
    out->entries[k] = 0;
    /* Ri = SHL(IMNMX.U32(x, bound), 2): bound + 1 entries. */
    const int32_t shl = brx_def(program, (uint32_t)ldc, REG_A(l->raw));
    const Sm_Insn *sh = shl >= 0 ? &program->insns[shl] : NULL;
    if (!sh || sh->op != SM_OP_SHL || sh->form != SM_FORM_IMM || sh->imm != BRX_INDEX_SHIFT) continue;
    const int32_t mn = brx_def(program, (uint32_t)shl, REG_A(sh->raw));
    const Sm_Insn *m = mn >= 0 ? &program->insns[mn] : NULL;
    /* Unsigned, and the minimum (predicate PT): index in [0, bound]. */
    if (!m || m->op != SM_OP_IMNMX || (m->form != SM_FORM_IMM && m->form != SM_FORM_IMM32) || BIT(m->raw, 48) ||
        BITS(m->raw, 39, 3) != SM_PT || BIT(m->raw, 42) || m->imm >= WGSL_MAX_BRX_TARGETS)
      continue;
    out->entries[k] = (uint16_t)(m->imm + 1u);
  }
}

void wgsl_resolve_brx(const Sm_Program *program, const Wgsl_Brx_Tables *tables, const uint8_t *const *cbuf,
                      const uint32_t *cbuf_size, Wgsl_Program_Desc *desc) {
  desc->brx_known = false;
  desc->brx_count = 0;
  desc->brx_target_count = 0;
  if (!tables->resolvable || !tables->count) return;
  uint32_t n = 0;
  for (uint32_t k = 0; k < tables->count; k++) {
    const uint32_t slot = tables->slot[k];
    const Sm_Insn *in = &program->insns[tables->pc[k]];
    if (!cbuf[slot]) return;
    const uint32_t entries = tables->entries[k] ? tables->entries[k] : BRX_SCAN_ENTRIES;
    const uint32_t first = n;
    uint32_t e = 0;
    for (; e < entries; e++) {
      const uint32_t at = tables->first[k] + 4u * e;
      if (at + 4u > cbuf_size[slot]) break;
      uint32_t word;
      memcpy(&word, cbuf[slot] + at, sizeof(word));
      const int64_t to = sm_brx_target(in, tables->pc[k], word);
      if (to < 0 || (uint64_t)to >= program->word_count || norm_pc((uint32_t)to) >= program->word_count) break;
      const uint16_t target = (uint16_t)norm_pc((uint32_t)to);
      bool seen = false;
      for (uint32_t i = first; i < n && !seen; i++) seen = desc->brx_target[i] == target;
      if (seen) continue;
      if (n >= WGSL_MAX_BRX_TARGETS) return;
      desc->brx_target[n++] = target;
    }
    /* A clamped table must be whole; an unclamped one must end before the scan's budget. */
    if (tables->entries[k] ? e < entries : e == entries || e == 0) return;
    desc->brx_pc[k] = tables->pc[k];
    desc->brx_first[k] = (uint16_t)first;
    desc->brx_n[k] = (uint16_t)(n - first);
  }
  desc->brx_count = (uint8_t)tables->count;
  desc->brx_target_count = (uint16_t)n;
  desc->brx_known = true;
}

uint64_t wgsl_desc_hash(const Wgsl_Program_Desc *desc, const Sm_Program *program) {
  uint64_t h = 0xcbf29ce484222325ull;
#define MIX(ptr, n) (h = desc_mix(h, (ptr), (size_t)(n)))
  MIX(&program->hash, sizeof(program->hash));
  MIX(&program->byte_size, sizeof(program->byte_size));
  /* The translation reads a binding only at a texture instruction: with
   * the program's list of them complete, those entries are the table. */
  if (sm_texture_pcs_complete(program)) {
    for (uint32_t k = 0; k < program->texture_pc_count; k++) MIX(&desc->binding_of[program->texture_pcs[k]], 1u);
  } else {
    MIX(desc->binding_of, program->word_count < SM_MAX_WORDS ? program->word_count : SM_MAX_WORDS);
  }
  MIX(&desc->texture_count, sizeof(desc->texture_count));
  MIX(desc->sample_type, WGSL_BASE_TEXTURES * sizeof(desc->sample_type[0]));
  if (desc->texture_count > WGSL_BASE_TEXTURES) /* only where used: other descriptors keep their hash */
    MIX(desc->sample_type + WGSL_BASE_TEXTURES, (WGSL_MAX_TEXTURES - WGSL_BASE_TEXTURES) * sizeof(desc->sample_type[0]));
  MIX(desc->varying_location, sizeof(desc->varying_location));
  MIX(&desc->varying_count, sizeof(desc->varying_count));
  MIX(&desc->flat_mask, sizeof(desc->flat_mask));
  MIX(&desc->target_count, sizeof(desc->target_count));
  MIX(&desc->target_int_mask, sizeof(desc->target_int_mask));
  MIX(&desc->target_sint_mask, sizeof(desc->target_sint_mask));
  MIX(&desc->mrt, sizeof(desc->mrt));
  if (desc->target_unorm_mask | desc->target_snorm_mask) { /* only where set: other descriptors keep their hash */
    MIX(&desc->target_unorm_mask, sizeof(desc->target_unorm_mask));
    MIX(&desc->target_snorm_mask, sizeof(desc->target_snorm_mask));
  }
  if (desc->drop_depth) MIX(&desc->drop_depth, sizeof(desc->drop_depth));
  /* Mixed only where one is set: other descriptors keep their hash. */
  if (desc->dual_source || desc->point_coord || desc->clip_planes) {
    const uint8_t rare[4] = {desc->dual_source, desc->point_coord, desc->clip_planes, desc->clip_varyings};
    MIX(rare, sizeof(rare));
  }
  MIX(&desc->hw_sample_mask, sizeof(desc->hw_sample_mask));
  MIX(&desc->planar_mask, sizeof(desc->planar_mask));
  if (desc->folded_mask) MIX(&desc->folded_mask, sizeof(desc->folded_mask));
  if (desc->hw_cube_mask) {
    MIX(&desc->hw_cube_mask, sizeof(desc->hw_cube_mask));
    MIX(&desc->cube_array_mask, sizeof(desc->cube_array_mask));
  }
  MIX(&desc->stage, sizeof(desc->stage));
  if (desc->stage == SM_STAGE_VERTEX) {
    MIX(&desc->vertex_pull, sizeof(desc->vertex_pull));
    MIX(desc->input_location, sizeof(desc->input_location));
    MIX(&desc->input_count, sizeof(desc->input_count));
    MIX(desc->output_word, sizeof(desc->output_word));
    MIX(desc->perspective, sizeof(desc->perspective));
    if (desc->stream_out) { /* only where set: other descriptors keep their hash */
      MIX(&desc->stream_out, sizeof(desc->stream_out));
      MIX(desc->so_comps, sizeof(desc->so_comps));
      MIX(desc->so_word, sizeof(desc->so_word));
    }
  }
  if (desc->stage == SM_STAGE_COMPUTE) { /* the bindings and workgroup the translation declares */
    MIX(&desc->window_count, sizeof(desc->window_count));
    if (desc->uniform_count) MIX(&desc->uniform_count, sizeof(desc->uniform_count));
    if (desc->image_count) {
      MIX(&desc->image_count, sizeof(desc->image_count));
      MIX(&desc->image_stores, sizeof(desc->image_stores));
      MIX(desc->image_format, sizeof(desc->image_format));
      MIX(desc->image_of, sizeof(desc->image_of));
    }
    MIX(desc->block, sizeof(desc->block));
    MIX(&desc->shared_bytes, sizeof(desc->shared_bytes));
    MIX(&desc->subgroups, sizeof(desc->subgroups));
  }
  if (desc->stage != SM_STAGE_COMPUTE) MIX(&desc->global_windows, sizeof(desc->global_windows));
  for (uint32_t k = 1; k < WGSL_MAX_GLOBALS; k++) /* only where set: other descriptors keep their hash */
    if (desc->window_shares[k]) {
      MIX(desc->window_shares, sizeof(desc->window_shares));
      break;
    }
  if (desc->stage == SM_STAGE_PIXEL && desc->subgroups) MIX(&desc->subgroups, sizeof(desc->subgroups));
  if (desc->image_store) MIX(&desc->image_store, sizeof(desc->image_store));
  if (desc->brx_known) {
    MIX(&desc->brx_count, sizeof(desc->brx_count));
    MIX(desc->brx_pc, sizeof(desc->brx_pc[0]) * desc->brx_count);
    MIX(desc->brx_first, sizeof(desc->brx_first[0]) * desc->brx_count);
    MIX(desc->brx_n, sizeof(desc->brx_n[0]) * desc->brx_count);
    MIX(&desc->brx_target_count, sizeof(desc->brx_target_count));
    MIX(desc->brx_target, sizeof(desc->brx_target[0]) * desc->brx_target_count);
  }
#undef MIX
  h ^= h >> 33; /* avalanche (murmur3's finalizer) */
  h *= 0xff51afd7ed558ccdull;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ull;
  h ^= h >> 33;
  return h;
}

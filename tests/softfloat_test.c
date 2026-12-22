/**
 * softfloat's host arithmetic (softfloat.c host_arith, host_mul_add,
 * host_step) against its integer arithmetic: bits and FPSR.
 *
 * The host path needs FPSR.IXC set, so the same call with IXC clear is the
 * integer path's answer (which a64_diff_test holds against an ARM64 CPU);
 * the two may differ in IXC alone. Operands are the edges of each format,
 * their neighbours, and random encodings biased towards the results where
 * the flags are decided: overflow, underflow, the smallest normal, and the
 * midpoints of two singles.
 */
#include "cpu/backends/interpreter/softfloat.h"

#include <inttypes.h>
#include <stdio.h>

#define RANDOM_ROUNDS 3000000u
#define EDGES 40u

typedef enum Op { OP_ADD, OP_SUB, OP_MUL, OP_MULX, OP_DIV, OP_MUL_ADD, OP_RECIP_STEP, OP_RSQRT_STEP, OPS } Op;
static const char *const k_op_names[OPS] = {"add", "sub", "mul", "mulx", "div", "mul_add", "recip_step", "rsqrt_step"};
static const uint32_t k_fpcr[] = {0, FPCR_FZ, FPCR_DN, FPCR_FZ | FPCR_DN, 1u << FPCR_RMODE_SHIFT, 3u << FPCR_RMODE_SHIFT | FPCR_FZ};
#define FPCRS (sizeof(k_fpcr) / sizeof(k_fpcr[0]))
static const uint32_t k_flags[] = {0, FPSR_UFC, FPSR_IOC | FPSR_DZC | FPSR_OFC | FPSR_UFC | FPSR_IDC};
#define FLAG_SETS (sizeof(k_flags) / sizeof(k_flags[0]))

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint64_t next_random(void) {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 7;
  g_rng ^= g_rng << 17;
  return g_rng;
}

static uint64_t run(Op op, FP_Format format, uint64_t a, uint64_t b, uint64_t c, FP_Env *env) {
  switch (op) {
  case OP_ADD: return fp_add(format, a, b, env);
  case OP_SUB: return fp_sub(format, a, b, env);
  case OP_MUL: return fp_mul(format, a, b, env);
  case OP_MULX: return fp_mulx(format, a, b, env);
  case OP_DIV: return fp_div(format, a, b, env);
  case OP_MUL_ADD: return fp_mul_add(format, c, a, b, env);
  case OP_RECIP_STEP: return fp_recip_step(format, a, b, env);
  default: return fp_rsqrt_step(format, a, b, env);
  }
}

static uint32_t g_failures;
static void check(FP_Format format, uint64_t a, uint64_t b, uint64_t c, uint32_t fpcr, uint32_t flags) {
  for (Op op = OP_ADD; op < OPS; op++) {
    uint32_t host_flags = flags | FPSR_IXC, integer_flags = flags;
    FP_Env host = {fpcr, &host_flags}, integer = {fpcr, &integer_flags};
    const uint64_t got = run(op, format, a, b, c, &host), want = run(op, format, a, b, c, &integer);
    if (got == want && host_flags == (integer_flags | FPSR_IXC)) continue;
    if (g_failures++ < 20u) {
      printf("FAIL %s %s a %" PRIx64 " b %" PRIx64 " c %" PRIx64 " fpcr %x flags %x: %" PRIx64 " fpsr %x, want %" PRIx64 " fpsr %x\n",
             format == FP_SINGLE ? "single" : "double", k_op_names[op], a, b, c, fpcr, flags, got, host_flags, want,
             integer_flags | FPSR_IXC);
    }
  }
}

/* Zero, the subnormals' and normals' ends, 1, 2, 3, powers around the
 * square root of the range (products at its edges), infinity and NaNs, each
 * with both signs. */
static uint32_t edges(FP_Format format, uint64_t out[EDGES]) {
  const uint32_t frac = format == FP_SINGLE ? 23u : 52u, top = format == FP_SINGLE ? 31u : 63u;
  const uint64_t one = (uint64_t)(format == FP_SINGLE ? 127u : 1023u) << frac, ulp = 1u, min_normal = 1ull << frac;
  const uint64_t infinity = (uint64_t)(format == FP_SINGLE ? 0xFFu : 0x7FFu) << frac, half_range = (uint64_t)(format == FP_SINGLE ? 63u : 511u) << frac;
  const uint64_t values[EDGES / 2u] = {
      0, ulp, min_normal - ulp, min_normal, min_normal + ulp, min_normal + min_normal, one - ulp, one, one + ulp,
      one + min_normal, one + min_normal + (min_normal >> 1), one - half_range, one - half_range - ulp, one + half_range,
      one + half_range + ulp, infinity - ulp, infinity, infinity + ulp, infinity + (min_normal >> 1), infinity + (min_normal >> 1) + ulp};
  for (uint32_t i = 0; i < EDGES / 2u; i++) {
    out[2u * i] = values[i];
    out[2u * i + 1u] = values[i] | (1ull << top);
  }
  return EDGES;
}

/* Mostly exponents whose sums, products and quotients stay near the edge. */
static uint64_t random_operand(FP_Format format, const uint64_t *edge, uint32_t edge_count) {
  const uint64_t r = next_random();
  const uint32_t frac = format == FP_SINGLE ? 23u : 52u;
  const uint64_t mask = format == FP_SINGLE ? 0xFFFFFFFFull : ~0ull;
  switch (r & 7u) {
  case 0: return edge[(r >> 8) % edge_count];
  case 1: return (edge[(r >> 8) % edge_count] + ((r >> 32) & 15u) - 8u) & mask;
  case 2: return next_random() & mask & ~((1ull << (frac - 8u)) - 1u); /* few fraction bits: exact results, midpoints */
  case 3: return next_random() & mask & ~((1ull << (frac / 2u)) - 1u);
  default: return next_random() & mask;
  }
}

int main(void) {
  static const FP_Format formats[2] = {FP_SINGLE, FP_DOUBLE};
  for (uint32_t f = 0; f < 2u; f++) {
    uint64_t edge[EDGES];
    const uint32_t count = edges(formats[f], edge);
    for (uint32_t i = 0; i < count; i++) {
      for (uint32_t j = 0; j < count; j++) {
        for (uint32_t k = 0; k < count; k++) {
          for (uint32_t m = 0; m < FPCRS; m++) {
            for (uint32_t g = 0; g < FLAG_SETS; g++) check(formats[f], edge[i], edge[j], edge[k], k_fpcr[m], k_flags[g]);
          }
        }
      }
    }
    for (uint32_t n = 0; n < RANDOM_ROUNDS; n++) {
      const uint64_t a = random_operand(formats[f], edge, count), b = random_operand(formats[f], edge, count);
      uint64_t c = random_operand(formats[f], edge, count);
      if ((n & 3u) == 0) { /* an addend near the product: cancellation, and sums on a midpoint */
        uint32_t flags = 0;
        FP_Env env = {0, &flags};
        c = fp_mul(formats[f], a, b, &env) ^ (formats[f] == FP_SINGLE ? 0x80000000ull : 0x8000000000000000ull);
        c += next_random() & 3u;
        if (formats[f] == FP_SINGLE) c &= 0xFFFFFFFFull;
      }
      check(formats[f], a, b, c, k_fpcr[n % FPCRS], k_flags[(n / FPCRS) % FLAG_SETS]);
    }
  }
  printf("softfloat_test: %u failures\n", g_failures);
  return g_failures ? 1 : 0;
}

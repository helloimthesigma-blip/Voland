/**
 * 3D reference renderer (gpu/raster3d) end to end over a synthetic GPU
 * address space: hand-assembled vertex and pixel programs, a vertex
 * buffer, a texture header/sampler pool, and pitch / block-linear render
 * targets. Checks clears, coverage (top-left fill, scissor), alpha
 * blending, texture sampling and the write-back to guest memory.
 */
#define _POSIX_C_SOURCE 200809L /* setenv under -std=c11 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "gpu/block_linear.h"
#include "gpu/gpu_channel.h"
#include "gpu/gpu_mirror.h"
#include "gpu/gpu_records.h"
#include "gpu/gpu_stream.h"
#include "gpu/page_kind.h"
#include "gpu/raster3d.h"
#include "gpu/wgsl.h"

static int g_failures;

#define CHECK(cond, ...)                \
  do {                                  \
    if (!(cond)) {                      \
      fprintf(stderr, "FAIL: ");        \
      fprintf(stderr, __VA_ARGS__);     \
      fprintf(stderr, "\n");            \
      g_failures++;                     \
    }                                   \
  } while (0)

/* ---- synthetic GPU memory: one flat window at GPU_BASE ------------- */

#define GPU_BASE 0x100000ull
#define GPU_BYTES 0x285000u /* past 2 MiB: a vertex stream across a 1 MiB boundary; a triangle wider than a data window; PS_SHARED_OFFSET, as far as it is read */
#define PROGRAM_REGION GPU_BASE
#define VS_OFFSET 0x0u
#define PS_OFFSET 0x800u
#define PS_TEX_OFFSET 0x1000u
#define PS_CUBE_OFFSET 0x269000u /* colour = the cube map along (generic0.xy, 1) */
#define PS_CUBE_ARRAY_OFFSET 0x269400u /* ... of layer 0 of an array of them */
#define PS_CUBE_MIXED_OFFSET 0x269800u /* ... and then the same texture as a 2D one */
#define VS_CUBE_OFFSET 0x269c00u /* position = attr0, generic0 = the cube map along attr1.xyz */
#define PS_DERIV_OFFSET 0x1800u
#define VS_TEX_OFFSET 0x3000u /* a vertex program that samples a texture */
#define VS_LDG_OFFSET 0x3800u /* a vertex program that reads a storage buffer */
#define PS_LDG_OFFSET 0x2800u /* a pixel program that reads a storage buffer */
#define PS_LDG_STG_OFFSET 0x2a00u /* the same, then a store to it */
#define PS_LDG_MOV_OFFSET 0x2c00u /* the same, its address moved straight from c[0] */
#define PS_LDG_TWO_OFFSET 0x3400u /* its address from one of two descriptors (predicated MOVs) */
#define PS_STORE_TWO_OFFSET 0x26a000u /* stores to the storage buffer and to a second one, SSBO_DESC + 0x20 */
#define PS_LDG_BRANCH_OFFSET 0x3c00u /* its address loaded before a branch over other code */
#define PS_LDG_ENTRY_OFFSET 0x3e00u  /* ... but a branch from before the load reaches the LDG */
#define PS_BUFFER_OFFSET 0x2e00u /* a pixel program that fetches one texel of a buffer texture */
#define BUFFER_TEXELS (GPU_BASE + 0x200000u)
#define BUFFER_WIDTH 70000u /* past 16 bits, and past a 2D texture's width */
#define BUFFER_TEXEL 66000u /* the one it reads */
#define PS_STORE_OFFSET 0x1c00u /* a pixel program whose only output is a store to the storage buffer */
#define PS_DEPTH_OUT_OFFSET 0x1d00u
#define PS_SUST_OFFSET 0x2600u /* stores STORED_WORD to the texel (3, 2) of image 1, and nothing else */
#define PS_SULD_OFFSET 0x2700u /* colour = the texel (1, 0) of image 0 */
#define PS_RT1_OFFSET 0x1e00u     /* colour = generic0 into RT1 only: RT0 is in no output */
#define PS_RT1_TEX_OFFSET 0x1f00u /* ... colour = texture(generic0.xy) */
#define PS_LDC_OFFSET 0x2400u /* a pixel program whose colour is c[1][0..12], indexed */ /* a pixel program writing depth only: 0.75 in R1 (0.25 in R0) */
#define STORED_WORD 0x5a5a5a5au
#define SSBO_DESC 0x110u      /* the storage buffer's descriptor in c[0] (NVN) */
#define SSBO (GPU_BASE + 0xC000u)
#define VS_BIG_GLOBAL_BYTES (512u << 10) /* past a draw's copied global memory (256 KiB) */
#define TOTK_POINTER_NOT_SIZE 0x10206f09u /* the word after Tears of the Kingdom's terrain pointer */
#define VERTICES (GPU_BASE + 0x4000u)
#define VERTICES_COPIED 0x100u /* the first eight vertices */
#define VERTICES_CROSSING (0x200000ull - 0x40u)
#define INDICES (GPU_BASE + 0x80000u)
#define BIG_INDEXED_DRAW 3000u /* past the first batch of indices */
#define WIDE_STRIDE 4000u /* a vertex stride that puts WIDE_ID past a data window (2 MiB) from id 0 */
#define WIDE_ID 600u
#define REG_INDEX_BUFFER_TEST 0x5f2u /* raster3d.c REG_INDEX_BUFFER: address hi, lo */
#define CBUF (GPU_BASE + 0x6000u)
#define TIC_POOL (GPU_BASE + 0x7000u)
#define TSC_POOL (GPU_BASE + 0x7400u)
#define TEXELS (GPU_BASE + 0x7800u)
#define RT (GPU_BASE + 0x10000u)
#define RT_BL (GPU_BASE + 0x30000u)
#define RT_SIZE 64u
#define REG_VERTEX_ATTRIB_TEST 0x458u /* raster3d.c REG_VERTEX_ATTRIB */
#define REG_CULL_ENABLE_TEST 0x646u
#define REG_FRONT_FACE_TEST 0x647u
#define REG_CULL_FACE_TEST 0x648u
#define REG_VIEW_VOLUME_CLIP_CONTROL_TEST 0x64fu
#define CLIP_CONTROL_CLAMP_NEAR_TEST (1u << 3)
#define CLIP_CONTROL_XYZ_CLIP_TEST 0x181du /* BOTW / TOTK: x/y/z clip (most draws) */
#define CLIP_CONTROL_XY_CLIP_CLAMP_TEST 0x101au /* x/y clip, depth clamped (heightfield, shadows) */
#define REG_DEPTH_MODE_TEST 0x35fu /* bit 0: z in [0, 1] */
#define CULL_BACK_REG 0x405u
#define FRONT_CW_REG 0x900u
#define FRONT_CCW_REG 0x901u

static uint8_t g_gpu[GPU_BYTES];
/* What a guest thread writes just after a read of [va, va + size). */
static struct {
  uint64_t va, size, write;
  uint32_t bytes;
  uint8_t value;
} g_write_after_read;

/* A second window for a target larger than the first (NULL: none). */
#define BIG_BASE 0x10000000ull
static uint8_t *g_big;
static uint64_t g_big_bytes;
static uint8_t *big_at(uint64_t va, uint64_t size) {
  return g_big && va >= BIG_BASE && va + size <= BIG_BASE + g_big_bytes ? g_big + (va - BIG_BASE) : NULL;
}

static uint64_t g_unreadable; /* a read that covers this address fails (0: none) */
static uint64_t g_unreadable_from; /* one that reaches this address does (0: none) */
static bool mem_read(void *user, uint64_t va, void *out, uint64_t size) {
  (void)user;
  if (g_unreadable && va <= g_unreadable && g_unreadable < va + size) return false;
  if (g_unreadable_from && va + size > g_unreadable_from) return false;
  const uint8_t *big = big_at(va, size);
  if (big) {
    memcpy(out, big, size);
    return true;
  }
  if (va < GPU_BASE || va + size > GPU_BASE + GPU_BYTES) return false;
  memcpy(out, g_gpu + (va - GPU_BASE), size);
  if (g_write_after_read.size && va == g_write_after_read.va && size == g_write_after_read.size) {
    memset(g_gpu + (g_write_after_read.write - GPU_BASE), g_write_after_read.value, g_write_after_read.bytes);
    g_write_after_read.size = 0;
  }
  return true;
}

/* The memory hashed where it lies. Now and then it cannot be, halfway
 * through: the renderer reads it then, and has to get the same hash. A
 * guest thread may write a page just after (g_late_write). */
#define HASH_REFUSES_EVERY 5u
static uint64_t g_late_write; /* the word to change once its page was hashed (0: none) */
static bool mem_hash(void *user, uint64_t va, uint64_t size, Page_Hash *hash) {
  (void)user;
  static uint32_t calls;
  if (va < GPU_BASE || va + size > GPU_BASE + GPU_BYTES) return false;
  const bool late = g_late_write >= va && g_late_write < va + size;
  const bool refuse = !late && ++calls % HASH_REFUSES_EVERY == 0u;
  page_hash_add(hash, g_gpu + (va - GPU_BASE), refuse ? size / 2u : size);
  if (late) {
    uint32_t word = 0;
    memcpy(&word, g_gpu + (g_late_write - GPU_BASE), sizeof(word));
    word ^= UINT32_MAX;
    memcpy(g_gpu + (g_late_write - GPU_BASE), &word, sizeof(word));
    g_late_write = 0;
  }
  return !refuse;
}

static bool mem_write(void *user, uint64_t va, const void *src, uint64_t size) {
  (void)user;
  uint8_t *big = big_at(va, size);
  if (big) {
    memcpy(big, src, size);
    return true;
  }
  if (va < GPU_BASE || va + size > GPU_BASE + GPU_BYTES) return false;
  memcpy(g_gpu + (va - GPU_BASE), src, size);
  return true;
}

static uint64_t mem_extent(void *user, uint64_t va) {
  (void)user;
  return va >= GPU_BASE && va < GPU_BASE + GPU_BYTES ? GPU_BASE + GPU_BYTES - va : 0u;
}

static void put32(uint64_t va, uint32_t v) { memcpy(g_gpu + (va - GPU_BASE), &v, 4); }
static void putf(uint64_t va, float f) { memcpy(g_gpu + (va - GPU_BASE), &f, 4); }

/* ---- programs ----------------------------------------------------- */

#define GUARD (7ull << 16)
#define RZ 0xffull

static uint64_t ALD(uint32_t d, uint32_t addr, uint32_t n) {
  return (0xefd8ull << 48) | GUARD | ((uint64_t)(n - 1u) << 47) | (RZ << 39) | ((uint64_t)addr << 20) | (RZ << 8) | d;
}
static uint64_t AST(uint32_t s, uint32_t addr, uint32_t n) {
  return (0xeff0ull << 48) | GUARD | ((uint64_t)(n - 1u) << 47) | (RZ << 39) | ((uint64_t)addr << 20) | (RZ << 8) | s;
}
static uint64_t IPA(uint32_t d, uint32_t addr, uint32_t mode) {
  return (0xe000ull << 48) | GUARD | ((uint64_t)mode << 54) | (7ull << 47) | ((uint64_t)addr << 28) | (RZ << 39) |
         (RZ << 20) | (RZ << 8) | d;
}
static uint64_t TEXS_RGBA(uint32_t d0, uint32_t d1, uint32_t a, uint32_t b) {
  return (0xd800ull << 48) | GUARD | (1ull << 53) | (4ull << 50) | ((uint64_t)d1 << 28) | ((uint64_t)b << 20) |
         ((uint64_t)a << 8) | d0;
}
/* MOV Rd = c[0][offset]; TEX.B.2D Rd (rgba) = Ra, Ra + 1 of the handle in Rb. */
static uint64_t MOV_C0(uint32_t d, uint32_t offset) {
  return (0x4c98ull << 48) | GUARD | (0xfull << 39) | ((uint64_t)(offset / 4u) << 20) | d;
}
static uint64_t TEX_B_RGBA(uint32_t d, uint32_t a, uint32_t b) {
  return (0xdeb8ull << 48) | GUARD | (0xfull << 31) | (1ull << 29) | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}
/* IADD Rd = Ra + c[0][offset]: the low half (carry out) and the high half
 * (RZ + carry in) of a storage buffer address; LDG.E.128 Rd, [Ra]. */
static uint64_t IADD_C_CC(uint32_t d, uint32_t a, uint32_t offset) {
  return (0x4c10ull << 48) | (1ull << 47) | GUARD | ((uint64_t)(offset / 4u) << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t IADD_C_X(uint32_t d, uint32_t offset) {
  return (0x4c10ull << 48) | (1ull << 43) | GUARD | ((uint64_t)(offset / 4u) << 20) | (RZ << 8) | d;
}
static uint64_t LDG_E128(uint32_t d, uint32_t a) {
  return (0xeed0ull << 48) | (6ull << 48) | (1ull << 45) | GUARD | ((uint64_t)a << 8) | d;
}
/* LDC Rd = c[slot][Ra + offset] (32-bit). */
static uint64_t LDC(uint32_t d, uint32_t a, uint32_t slot, uint32_t offset) {
  return (0xef90ull << 48) | GUARD | (4ull << 48) | ((uint64_t)slot << 36) | ((uint64_t)offset << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t EXIT(void) { return (0xe300ull << 48) | GUARD | 0xfull; }
/* @P0 BRA forward by `words` instruction words (past the next one). */
static uint64_t BRA_P0(uint32_t words) {
  return ((0xe240ull << 48) | GUARD | ((uint64_t)(words * 8u) << 20) | 0xfull) & ~(7ull << 16);
}
/* The word write_program puts code[i] at (a scheduling word before each three). */
static uint32_t code_word(uint32_t i) { return i + i / 3u + 1u; }
static uint64_t MOV32I(uint32_t d, uint32_t imm) { return (0x0100ull << 48) | GUARD | ((uint64_t)imm << 20) | (0xfull << 12) | d; }
/* SHFL.BFLY within a quad (segment mask 0x1c, clamp 3), and FSWZADD:
 * Ra is the neighbour and Rb the lane's own value, as nouveau emits
 * dFdx / dFdy (this test once had them, and operations 1 and 2, swapped). */
static uint64_t SHFL_BFLY(uint32_t d, uint32_t a, uint32_t lane) {
  return (0xef10ull << 48) | (7ull << 48) | GUARD | (3ull << 30) | (3ull << 28) | (0x1c03ull << 34) |
         ((uint64_t)lane << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t FSWZADD(uint32_t d, uint32_t a, uint32_t b, uint32_t mask) {
  return (0x50f8ull << 48) | GUARD | ((uint64_t)mask << 28) | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}
#define QUAD_DFDX 0x99u /* nouveau's QUADOP(SUB, SUBR, SUB, SUBR) */
#define QUAD_DFDY 0xA5u /* QUADOP(SUB, SUB, SUBR, SUBR) */

/* SUST / SULD on a 2D surface, coordinates in Ra, Ra + 1, the handle in
 * Rh; `field` is the .P mask or (SURFACE_RAW) the .D size. */
#define SUST_TOP 0xeb20ull
#define SULD_TOP 0xeb00ull
#define SURFACE_RAW 0x10ull /* bit 52 */
#define SURFACE_B32 4u
#define SURFACE_RGBA 0xfu
#define SURFACE_2D (3ull << 33)
static uint64_t SURFACE(uint64_t top, uint32_t d, uint32_t a, uint32_t h, uint32_t field) {
  return (top << 48) | SURFACE_2D | GUARD | ((uint64_t)h << 39) | ((uint64_t)field << 20) | ((uint64_t)a << 8) | d;
}

static void write_program(uint32_t offset, const uint8_t sph[SM_SPH_BYTES], const uint64_t *code, uint32_t count) {
  uint8_t *p = g_gpu + (PROGRAM_REGION - GPU_BASE) + offset;
  memcpy(p, sph, SM_SPH_BYTES);
  uint32_t w = 0;
  for (uint32_t i = 0; i < count; i++) {
    if (w % 4u == 0) {
      const uint64_t sched = 0x001f8000fc0007e0ull;
      memcpy(p + SM_SPH_BYTES + 8u * w++, &sched, 8);
    }
    memcpy(p + SM_SPH_BYTES + 8u * w++, &code[i], 8);
  }
  /* end marker: BRA to self */
  if (w % 4u == 0) w++;
  const uint64_t bra = (0xe240ull << 48) | GUARD | (0xfffff8ull << 20) | 0xfull;
  memcpy(p + SM_SPH_BYTES + 8u * w, &bra, 8);
}

#define SPH_MRT_BYTE 1u     /* the header's bit 14: MrtEnable */
#define SPH_MRT_BIT 0x40u
static void build_programs(void) {
  /* VS: position = attr0, generic0 = attr1. */
  uint8_t vs_sph[SM_SPH_BYTES];
  memset(vs_sph, 0, sizeof(vs_sph));
  const uint32_t vs0 = (1u << 10) | (3u << 5) | 1u;
  memcpy(vs_sph, &vs0, 4);
  vs_sph[0x18] = 0xff; /* inputs: generic 0 and 1, xyzw */
  vs_sph[0x35] = 0xf0; /* outputs: position xyzw */
  vs_sph[0x36] = 0x0f; /* outputs: generic 0 xyzw */
  const uint64_t vs[] = {ALD(0, 0x80, 4), AST(0, 0x70, 4), ALD(4, 0x90, 4), AST(4, 0x80, 4), EXIT()};
  write_program(VS_OFFSET, vs_sph, vs, 5);
  /* VS: position = attr0, generic0 = texture(attr1.xy) - a vertex texture fetch. */
  const uint64_t vst[] = {ALD(0, 0x80, 4), ALD(4, 0x90, 4), TEXS_RGBA(8, 10, 4, 5), AST(0, 0x70, 4), AST(8, 0x80, 4),
                          EXIT()};
  write_program(VS_TEX_OFFSET, vs_sph, vst, 6);
  /* VS: position = attr0, generic0 = the storage buffer's first four words. */
  const uint64_t vsg[] = {MOV32I(12, 0), IADD_C_CC(4, 12, SSBO_DESC), IADD_C_X(5, SSBO_DESC + 4u), LDG_E128(8, 4),
                          ALD(0, 0x80, 4), AST(0, 0x70, 4), AST(8, 0x80, 4), EXIT()};
  write_program(VS_LDG_OFFSET, vs_sph, vsg, 8);
  /* PS: colour = generic0 (screen-linear). */
  uint8_t ps_sph[SM_SPH_BYTES];
  memset(ps_sph, 0, sizeof(ps_sph));
  const uint32_t ps0 = (5u << 10) | (3u << 5) | 2u;
  memcpy(ps_sph, &ps0, 4);
  ps_sph[0x18] = 0xff; /* generic 0: xyzw screen-linear (3) */
  ps_sph[0x48] = 0x0f; /* RT0 rgba */
  const uint64_t ps[] = {IPA(0, 0x80, 3), IPA(1, 0x84, 3), IPA(2, 0x88, 3), IPA(3, 0x8c, 3), EXIT()};
  write_program(PS_OFFSET, ps_sph, ps, 5);
  /* PS: colour = texture(generic0.xy). */
  ps_sph[0x18] = 0x0f; /* generic 0: xy screen-linear */
  const uint64_t pst[] = {IPA(0, 0x80, 3), IPA(1, 0x84, 3), TEXS_RGBA(0, 2, 0, 1), EXIT()};
  write_program(PS_TEX_OFFSET, ps_sph, pst, 4);
  /* PS: colour = (dFdx(u), dFdy(u), dFdy(v), 1) of generic0.xy. */
  const uint32_t one = 0x3f800000u;
  const uint64_t psd[] = {IPA(4, 0x80, 3), IPA(5, 0x84, 3), SHFL_BFLY(6, 4, 1), FSWZADD(0, 6, 4, QUAD_DFDX),
                          SHFL_BFLY(7, 4, 2), FSWZADD(1, 7, 4, QUAD_DFDY), SHFL_BFLY(8, 5, 2),
                          FSWZADD(2, 8, 5, QUAD_DFDY), MOV32I(3, one), EXIT()};
  write_program(PS_DERIV_OFFSET, ps_sph, psd, 10);
  /* PS: colour = the storage buffer's first four words; the second one
   * then also stores R0 back to it (STG.E.32). */
  const uint64_t stg_e32 = (0xeed8ull << 48) | (4ull << 48) | (1ull << 45) | GUARD | (4ull << 8) | 0u;
  const uint64_t psg[] = {MOV32I(12, 0), IADD_C_CC(4, 12, SSBO_DESC), IADD_C_X(5, SSBO_DESC + 4u), LDG_E128(0, 4),
                          EXIT()};
  write_program(PS_LDG_OFFSET, ps_sph, psg, 5);
  const uint64_t psgs[] = {MOV32I(12, 0), IADD_C_CC(4, 12, SSBO_DESC), IADD_C_X(5, SSBO_DESC + 4u), LDG_E128(0, 4),
                           stg_e32, EXIT()};
  write_program(PS_LDG_STG_OFFSET, ps_sph, psgs, 6);
  /* PS: colour = c[1][R6 + 0..12] - indexed, so the whole slot is wanted. */
  const uint64_t psc[] = {MOV32I(6, 0), LDC(0, 6, 1, 0), LDC(1, 6, 1, 4), LDC(2, 6, 1, 8), LDC(3, 6, 1, 12), EXIT()};
  write_program(PS_LDC_OFFSET, ps_sph, psc, 6);
  /* MOV R4 = c[0][desc], MOV R5 = c[0][desc + 4]; LDG.E.128 R0, [R4]. */
  const uint64_t mov_lo = (0x4c98ull << 48) | (0xfull << 39) | GUARD | ((uint64_t)(SSBO_DESC / 4u) << 20) | 4u;
  const uint64_t mov_hi = (0x4c98ull << 48) | (0xfull << 39) | GUARD | ((uint64_t)((SSBO_DESC + 4u) / 4u) << 20) | 5u;
  const uint64_t psm[] = {mov_lo, mov_hi, LDG_E128(0, 4), EXIT()};
  write_program(PS_LDG_MOV_OFFSET, ps_sph, psm, 4);
  /* The same descriptor's halves, or (@P0) a second descriptor's at +0x20. */
  const uint64_t p0 = ~(7ull << 16); /* GUARD -> @P0 */
  const uint64_t mov_lo2 = ((0x4c98ull << 48) | (0xfull << 39) | GUARD | ((uint64_t)((SSBO_DESC + 0x20u) / 4u) << 20) | 4u) & p0;
  const uint64_t mov_hi2 = ((0x4c98ull << 48) | (0xfull << 39) | GUARD | ((uint64_t)((SSBO_DESC + 0x24u) / 4u) << 20) | 5u) & p0;
  const uint64_t ps2[] = {mov_lo, mov_hi, mov_lo2, mov_hi2, LDG_E128(0, 4), EXIT()};
  write_program(PS_LDG_TWO_OFFSET, ps_sph, ps2, 6);
  /* R4/R5 written before (so neither the block nor a sole write traces
   * them), then the descriptor, then @P0 BRA over a MOV to the LDG: every
   * path to the LDG runs the descriptor load. */
  const uint64_t ps_b[] = {MOV32I(4, 0x1234u), MOV32I(5, 0), mov_lo, mov_hi, BRA_P0(code_word(6) - code_word(4) - 1u),
                           MOV32I(1, 0), LDG_E128(0, 4), EXIT()};
  write_program(PS_LDG_BRANCH_OFFSET, ps_sph, ps_b, 8);
  /* The branch comes from before the descriptor load: R4/R5 may still
   * hold 0x1234 / 0 at the LDG, so it stays untranslated. */
  const uint64_t ps_e[] = {MOV32I(4, 0x1234u), MOV32I(5, 0), BRA_P0(code_word(6) - code_word(2) - 1u), mov_lo, mov_hi,
                           MOV32I(1, 0), LDG_E128(0, 4), EXIT()};
  write_program(PS_LDG_ENTRY_OFFSET, ps_sph, ps_e, 8);
  /* Stores STORED_WORD to the storage buffer's first word, and nothing else. */
  const uint64_t pss[] = {MOV32I(12, 0), IADD_C_CC(4, 12, SSBO_DESC), IADD_C_X(5, SSBO_DESC + 4u), MOV32I(0, STORED_WORD),
                          stg_e32, EXIT()};
  write_program(PS_STORE_OFFSET, ps_sph, pss, 6);
  const uint64_t pss2[] = {MOV32I(12, 0), IADD_C_CC(4, 12, SSBO_DESC), IADD_C_X(5, SSBO_DESC + 4u), MOV32I(0, STORED_WORD),
                           stg_e32, IADD_C_CC(4, 12, SSBO_DESC + 0x20u), IADD_C_X(5, SSBO_DESC + 0x24u), stg_e32, EXIT()};
  write_program(PS_STORE_TWO_OFFSET, ps_sph, pss2, 9);
  const uint64_t psu[] = {MOV32I(4, 3), MOV32I(5, 2), MOV32I(6, 1), MOV32I(0, STORED_WORD),
                          SURFACE(SUST_TOP | SURFACE_RAW, 0, 4, 6, SURFACE_B32), EXIT()};
  write_program(PS_SUST_OFFSET, ps_sph, psu, 6);
  const uint64_t psl[] = {MOV32I(4, 1), MOV32I(5, 0), MOV32I(6, 0), SURFACE(SULD_TOP, 0, 4, 6, SURFACE_RGBA), EXIT()};
  write_program(PS_SULD_OFFSET, ps_sph, psl, 5);
  /* Depth only: no colour output; depth follows the sample mask's
   * reserved register, so R1 - R0 holds a decoy. */
  uint8_t pd_sph[SM_SPH_BYTES];
  memcpy(pd_sph, ps_sph, sizeof(pd_sph));
  pd_sph[0x48] = 0;    /* no colour components */
  pd_sph[0x4c] = 0x02; /* depth */
  const uint64_t psz[] = {MOV32I(0, 0x3e800000u), MOV32I(1, 0x3f400000u), EXIT()};
  write_program(PS_DEPTH_OUT_OFFSET, pd_sph, psz, 3);
  /* Output map RT1 only: R0-R3 go to the second target, the first is
   * bound but written by no output. */
  uint8_t p1_sph[SM_SPH_BYTES];
  memcpy(p1_sph, ps_sph, sizeof(p1_sph));
  p1_sph[0x18] = 0xff;
  p1_sph[0x48] = 0xf0;
  p1_sph[SPH_MRT_BYTE] |= SPH_MRT_BIT; /* an output for each target */
  write_program(PS_RT1_OFFSET, p1_sph, ps, 5);
  p1_sph[0x18] = 0x0f;
  write_program(PS_RT1_TEX_OFFSET, p1_sph, pst, 4);
}

/* ---- register state ----------------------------------------------- */

#define REG_SURFACE_CLIP_H_TEST 0x3fdu /* SURFACE_CLIP horizontal, then vertical */
#define REG_VIEWPORT_CLIP_TEST 0x300u  /* VIEWPORT_CLIP horizontal, then vertical */
static uint32_t g_regs[GPU_3D_REGISTER_WORDS];
#define REG_RASTER_ENABLE_TEST 0x0dfu /* raster3d.c REG_RASTER_ENABLE */
#define REG_BASE_INSTANCE_TEST 0x50eu /* raster3d.c REG_BASE_INSTANCE */
#define REG_STREAM_INSTANCED_TEST 0x620u /* raster3d.c REG_STREAM_INSTANCED */
static uint32_t g_vs_offset = VS_OFFSET; /* base_state's vertex program */
static uint64_t g_vertices = VERTICES;   /* base_state's vertex stream */
static uint32_t g_vertex_stride = 32u;   /* ... its stride (vertex() writes the first 32 bytes) */
static Raster3d_Bindings g_bindings;
static uint32_t g_rt_format = 0xD5;      /* base_state's RT0 format (A8B8G8R8) */
static uint32_t g_rt_width = RT_SIZE;    /* base_state's RT0 size */
static uint32_t g_rt_height = RT_SIZE;
static uint32_t g_rt_pitch;             /* its bytes per row, pitch linear (0: four per pixel) */

static void base_state(uint64_t rt, bool block_linear, uint32_t ps_offset) {
  memset(g_regs, 0, sizeof(g_regs));
  memset(&g_bindings, 0, sizeof(g_bindings));
  /* RT0 64x64 A8B8G8R8 */
  g_regs[0x200] = (uint32_t)(rt >> 32);
  g_regs[0x201] = (uint32_t)rt;
  g_regs[0x202] = block_linear ? g_rt_width : g_rt_pitch ? g_rt_pitch : g_rt_width * 4u;
  g_regs[0x203] = g_rt_height;
  g_regs[0x204] = g_rt_format;
  g_regs[0x205] = block_linear ? (1u << 4) : (1u << 12);
  g_regs[REG_RASTER_ENABLE_TEST] = 1;
  g_regs[0x487] = 1;           /* CT_SELECT: one target, RT0 */
  g_regs[0x680] = 0x1111;      /* CT_WRITE(0) */
  /* viewport 0: [-1,1] -> [0,64] */
  const float scale = RT_SIZE / 2.0f;
  memcpy(&g_regs[0x280], &scale, 4);
  memcpy(&g_regs[0x281], &scale, 4);
  const float half = 0.5f;
  memcpy(&g_regs[0x282], &half, 4);
  memcpy(&g_regs[0x283], &scale, 4);
  memcpy(&g_regs[0x284], &scale, 4);
  memcpy(&g_regs[0x285], &half, 4);
  g_regs[0x286] = 0x6420;       /* viewport swizzle: +x +y +z +w */
  g_regs[0x64b] = 1;           /* viewport transform on */
  g_regs[0x582] = (uint32_t)(PROGRAM_REGION >> 32);
  g_regs[0x583] = (uint32_t)PROGRAM_REGION;
  g_regs[0x800 + 16u * 1u] = 1u | (1u << 4); /* vertex B */
  g_regs[0x801 + 16u * 1u] = g_vs_offset;
  g_regs[0x804 + 16u * 1u] = 0;
  g_regs[0x800 + 16u * 5u] = 1u | (5u << 4); /* pixel */
  g_regs[0x801 + 16u * 5u] = ps_offset;
  g_regs[0x804 + 16u * 5u] = 4;
  /* attr0: pos (4 x f32 @0), attr1: colour/uv (4 x f32 @16), stream 0 */
  g_regs[0x458] = (0x01u << 21) | (7u << 27);
  g_regs[0x459] = (16u << 7) | (0x01u << 21) | (7u << 27);
  g_regs[0x700] = g_vertex_stride | (1u << 12);
  g_regs[0x701] = (uint32_t)(g_vertices >> 32);
  g_regs[0x702] = (uint32_t)g_vertices;
}

static void vertex(uint32_t i, float x, float y, float r, float g, float b, float a) {
  const uint64_t at = VERTICES + (uint64_t)g_vertex_stride * i;
  putf(at, x);
  putf(at + 4, y);
  putf(at + 8, 0.0f);
  putf(at + 12, 1.0f);
  putf(at + 16, r);
  putf(at + 20, g);
  putf(at + 24, b);
  putf(at + 28, a);
}

static const uint8_t *pixel(uint64_t rt, bool block_linear, uint32_t x, uint32_t y) {
  const uint64_t off = block_linear ? block_linear_offset(x * 4u, y, RT_SIZE * 4u, 1) : (uint64_t)y * RT_SIZE * 4u + x * 4u;
  return g_gpu + (rt - GPU_BASE) + off;
}

static bool rgba_is(const uint8_t *p, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
  const int tolerance = 1;
  return abs(p[0] - r) <= tolerance && abs(p[1] - g) <= tolerance && abs(p[2] - b) <= tolerance &&
         abs(p[3] - a) <= tolerance;
}

static Gpu_Memory k_mem = {NULL, mem_read, mem_write, NULL, NULL, NULL, NULL, mem_hash, NULL}; /* extent: per test */

static void clear_to(Raster3d *r, float red, float green, float blue, float alpha) {
  memcpy(&g_regs[0x360], &red, 4);
  memcpy(&g_regs[0x361], &green, 4);
  memcpy(&g_regs[0x362], &blue, 4);
  memcpy(&g_regs[0x363], &alpha, 4);
  raster3d_clear(r, g_regs, &k_mem, 0x3cu);
}

static void draw_arrays(Raster3d *r, uint32_t topology, uint32_t count) {
  Raster3d_Draw d;
  memset(&d, 0, sizeof(d));
  d.kind = RASTER_DRAW_ARRAYS;
  d.topology = topology;
  d.count = count;
  raster3d_draw(r, g_regs, &g_bindings, &k_mem, &d);
}

static uint32_t g_index_mod; /* draw_indexed: ids i % this (0: i) */
static const uint32_t *g_index_ids; /* draw_indexed: these ids instead */

/* Ids 0..count-1 (or i % g_index_mod) as `size`-byte indices at INDICES, drawn indexed. */
static void draw_indexed(Raster3d *r, uint32_t topology, uint32_t count, uint32_t size) {
  for (uint32_t i = 0; i < count; i++) {
    const uint32_t id = g_index_ids ? g_index_ids[i] : g_index_mod ? i % g_index_mod : i;
    memcpy(g_gpu + (INDICES - GPU_BASE) + (size_t)i * size, &id, size);
  }
  g_regs[REG_INDEX_BUFFER_TEST] = (uint32_t)(INDICES >> 32);
  g_regs[REG_INDEX_BUFFER_TEST + 1u] = (uint32_t)INDICES;
  Raster3d_Draw d;
  memset(&d, 0, sizeof(d));
  d.kind = RASTER_DRAW_INDEXED;
  d.topology = topology;
  d.count = count;
  d.index_size = size;
  raster3d_draw(r, g_regs, &g_bindings, &k_mem, &d);
}

static void test_triangle_and_blend(Raster3d *r, bool block_linear) {
  const uint64_t rt = block_linear ? RT_BL : RT;
  base_state(rt, block_linear, PS_OFFSET);
  raster3d_begin_submission(r);
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  /* Lower-left half (y down): x + y < 64. */
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(rt, block_linear, 10, 10), 255, 0, 0, 255), "inside is red (%s)", block_linear ? "BL" : "pitch");
  CHECK(rgba_is(pixel(rt, block_linear, 60, 60), 0, 0, 255, 255), "outside is the clear colour");
  /* The diagonal x + y = 63 has centres at x+y+1 = 64: exactly on the
   * edge, owned by exactly one side - not covered here. */
  uint32_t covered = 0;
  for (uint32_t y = 0; y < RT_SIZE; y++)
    for (uint32_t x = 0; x < RT_SIZE; x++)
      if (pixel(rt, block_linear, x, y)[0] == 255) covered++;
  CHECK(covered == 64u * 63u / 2u, "half-space coverage %u", covered);
  /* Scissor: only x < 8. */
  g_regs[0x380] = 1;
  g_regs[0x381] = 8u << 16;
  g_regs[0x382] = 64u << 16;
  /* 50% green over everything. */
  g_regs[0x4d8] = 1;
  g_regs[0x4d0] = 0x8006; g_regs[0x4d1] = 0x4302; g_regs[0x4d2] = 0x4303;
  g_regs[0x4d3] = 0x8006; g_regs[0x4d4] = 0x4302; g_regs[0x4d6] = 0x4303;
  vertex(0, -1.0f, -1.0f, 0, 1, 0, 0.5f);
  vertex(1, 3.0f, -1.0f, 0, 1, 0, 0.5f);
  vertex(2, -1.0f, 3.0f, 0, 1, 0, 0.5f);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(rt, block_linear, 4, 10), 128, 128, 0, 191), "blended red+green (%u %u %u %u)",
        pixel(rt, block_linear, 4, 10)[0], pixel(rt, block_linear, 4, 10)[1], pixel(rt, block_linear, 4, 10)[2],
        pixel(rt, block_linear, 4, 10)[3]);
  CHECK(rgba_is(pixel(rt, block_linear, 20, 10), 255, 0, 0, 255), "scissored pixel untouched");
  /* The alpha equation comes from its own registers even with the
   * "separate alpha" word 0 (FFL clears its Mii mask's alpha this way):
   * colour ONE/ZERO, alpha ZERO/ZERO. */
  g_regs[0x4cf] = 0;
  g_regs[0x4d1] = 0x4001; g_regs[0x4d2] = 0x4000;
  g_regs[0x4d4] = 0x4000; g_regs[0x4d6] = 0x4000;
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(rt, block_linear, 4, 10), 0, 255, 0, 0), "alpha from the alpha registers (%u %u %u %u)",
        pixel(rt, block_linear, 4, 10)[0], pixel(rt, block_linear, 4, 10)[1], pixel(rt, block_linear, 4, 10)[2],
        pixel(rt, block_linear, 4, 10)[3]);
  /* Frame skip: neither draws nor clears touch a target the last drawn
   * frame drew, nor count. */
  raster3d_set_skip(r, true);
  const uint64_t draws = r->stats.draws, clears = r->stats.clears;
  clear_to(r, 1, 1, 1, 1);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(r->stats.draws == draws && r->stats.clears == clears, "skipped draws are not counted");
  CHECK(rgba_is(pixel(rt, block_linear, 20, 10), 255, 0, 0, 255), "a skipped frame leaves the target alone");
  /* A target the last drawn frame did not draw (render-to-texture done now
   * and then, like a colour-grading LUT) is drawn even in a skipped frame. */
  const uint64_t once = GPU_BASE + 0x60000u;
  g_regs[0x200] = (uint32_t)(once >> 32);
  g_regs[0x201] = (uint32_t)once;
  clear_to(r, 1, 1, 1, 1);
  raster3d_flush(r, &k_mem);
  CHECK(r->stats.clears == clears + 1u && rgba_is(pixel(once, block_linear, 20, 10), 255, 255, 255, 255),
        "a skipped frame still clears a target the last drawn frame did not use");
  g_regs[0x200] = (uint32_t)(rt >> 32);
  g_regs[0x201] = (uint32_t)rt;
  raster3d_set_skip(r, false);
}

/* A clear's layer bits (10-25) pick a layer of an array target: layer 1
 * is ARRAY_PITCH * 4 bytes on, and layer 0 keeps its colour. A layer past
 * the target's last clears nothing. */
#define CLEAR_LAYER_1 (1u << 10)
#define CLEAR_LAYER_2 (2u << 10)
#define LAYER_BYTES (RT_SIZE * RT_SIZE * 4u)
static void test_clear_layer(Raster3d *r) {
  base_state(RT, false, PS_OFFSET);
  g_regs[0x206] = 2;                 /* two layers */
  g_regs[0x207] = LAYER_BYTES >> 2;  /* ARRAY_PITCH */
  raster3d_begin_submission(r);
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  const float red = 1.0f, zero = 0.0f;
  memcpy(&g_regs[0x360], &red, 4);
  memcpy(&g_regs[0x362], &zero, 4);
  raster3d_clear(r, g_regs, &k_mem, 0x3cu | CLEAR_LAYER_1);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT + LAYER_BYTES, false, 5, 5), 255, 0, 0, 255), "layer 1 takes the clear");
  CHECK(rgba_is(pixel(RT, false, 5, 5), 0, 0, 255, 255), "layer 0 keeps its colour");
  memcpy(&g_regs[0x361], &red, 4);
  raster3d_clear(r, g_regs, &k_mem, 0x3cu | CLEAR_LAYER_2);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 5, 5), 0, 0, 255, 255) && rgba_is(pixel(RT + LAYER_BYTES, false, 5, 5), 255, 0, 0, 255),
        "a layer past the last clears nothing");
}

/* A clear writes the components its bits 2-5 name, whatever the draws'
 * colour write mask says: Super Mario Odyssey clears its particle buffer
 * whole with CT_WRITE red only from the pass before. Masked, green and
 * blue kept the old smoke (cyan). */
static void test_clear_ignores_write_mask(Raster3d *r) {
  base_state(RT, false, PS_OFFSET);
  raster3d_begin_submission(r);
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  g_regs[0x680] = 0x0001; /* CT_WRITE(0): red */
  clear_to(r, 1.0f, 0.0f, 0.0f, 1.0f);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 5, 5), 255, 0, 0, 255), "a clear writes every component it names");
  g_regs[0x680] = 0x1111;
}

/* A triangle over the whole target, `red` in its first colour component. */
static void cover_target(Raster3d *r, float red) {
  vertex(0, -1.0f, -1.0f, red, 0, 0, 1);
  vertex(1, 3.0f, -1.0f, red, 0, 0, 1);
  vertex(2, -1.0f, 3.0f, red, 0, 0, 1);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
}

/* Output 0 goes to every target unless the program's header (MrtEnable) and
 * SET_CT_MRT_ENABLE both say that each has its own. The register is on from
 * the start: a program that writes one colour still fills both targets. */
static void test_one_colour_for_all_targets(Raster3d *r) {
  const uint64_t second = GPU_BASE + 0x60000u;
  uint8_t *header = g_gpu + (PROGRAM_REGION - GPU_BASE) + PS_OFFSET;
  static const struct {
    uint32_t enable;
    bool header, second_drawn;
  } k_cases[] = {{1, false, true}, {1, true, false}, {0, true, true}, {0, false, true}};
  for (uint32_t i = 0; i < sizeof(k_cases) / sizeof(k_cases[0]); i++) {
    header[SPH_MRT_BYTE] = (uint8_t)((header[SPH_MRT_BYTE] & ~SPH_MRT_BIT) | (k_cases[i].header ? SPH_MRT_BIT : 0u));
    base_state(second, false, PS_OFFSET);
    raster3d_begin_submission(r);
    clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
    base_state(RT, false, PS_OFFSET);
    clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
    memcpy(&g_regs[0x210], &g_regs[0x200], 6u * sizeof(g_regs[0])); /* RT1: as RT0, elsewhere */
    g_regs[0x210] = (uint32_t)(second >> 32);
    g_regs[0x211] = (uint32_t)second;
    g_regs[0x487] = 2u | (0u << 4) | (1u << 7); /* CT_SELECT: RT0, RT1 */
    g_regs[0x681] = 0x1111;
    g_regs[0x3eb] = k_cases[i].enable;
    cover_target(r, 1.0f);
    CHECK(rgba_is(pixel(RT, false, 5, 5), 255, 0, 0, 255), "MRT %u, header %u: the first target drawn", k_cases[i].enable, k_cases[i].header);
    CHECK(rgba_is(pixel(second, false, 5, 5), k_cases[i].second_drawn ? 255 : 0, 0, k_cases[i].second_drawn ? 0 : 255, 255),
          "MRT %u, header %u: the second one %s", k_cases[i].enable, k_cases[i].header, k_cases[i].second_drawn ? "drawn too" : "kept");
  }
  header[SPH_MRT_BYTE] &= (uint8_t)~SPH_MRT_BIT;
}

/* An attribute nobody set up reads (0, 0, 0, 1.0) whatever type its word
 * names, as on the GPU (test_gpu_unwritten_attribute). */
#define ATTRIBUTE_AT_POWER_ON 0x25E00040u /* inactive, four 8-bit integers */
static void test_unwritten_attribute(Raster3d *r) {
  static const struct {
    uint32_t word;
    bool stream;
  } k_cases[] = {{ATTRIBUTE_AT_POWER_ON, true}, {ATTRIBUTE_AT_POWER_ON & ~(1u << 6), false}, {(1u << 6) | (0x01u << 21) | (7u << 27), true}};
  for (uint32_t i = 0; i < sizeof(k_cases) / sizeof(k_cases[0]); i++) {
    base_state(RT, false, PS_OFFSET);
    raster3d_begin_submission(r);
    clear_to(r, 0.0f, 0.0f, 1.0f, 0.0f);
    g_regs[REG_VERTEX_ATTRIB_TEST + 1u] = k_cases[i].word | (k_cases[i].stream ? 0u : 1u); /* stream 1 is off */
    cover_target(r, 1.0f);
    const uint8_t *p = pixel(RT, false, 5, 5);
    CHECK(rgba_is(p, 0, 0, 0, 255), "attribute word %x: (%u %u %u %u)", g_regs[REG_VERTEX_ATTRIB_TEST + 1u], p[0], p[1], p[2], p[3]);
  }
}

/* Viewport swizzle NEGATIVE_Y (OpenGL titles' y flip): the lower-left
 * triangle (y down) lands in the upper-left half instead. */
static void test_viewport_swizzle(Raster3d *r) {
  base_state(RT, false, PS_OFFSET);
  g_regs[0x286] = 0x6430;
  raster3d_begin_submission(r);
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 10, 53), 255, 0, 0, 255), "NEGATIVE_Y: the flipped triangle is red");
  CHECK(rgba_is(pixel(RT, false, 10, 10), 0, 0, 255, 255), "NEGATIVE_Y: its mirror image is the clear colour");
  /* WINDOW_ORIGIN flip y swaps the facing: the same triangle (clockwise on
   * screen) is a front face under FRONT_FACE CW, a back face with flip y. */
  g_regs[0x286] = 0x6420;
  g_regs[REG_CULL_ENABLE_TEST] = 1;
  g_regs[REG_CULL_FACE_TEST] = CULL_BACK_REG;
  g_regs[REG_FRONT_FACE_TEST] = FRONT_CW_REG;
  const uint64_t drawn = r->stats.triangles;
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(r->stats.triangles == drawn + 1u, "front face CW: drawn");
  g_regs[0x4eb] = 0x10;
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(r->stats.triangles == drawn + 1u, "front face CW with flip y: culled");
  /* A negative y scale is the flip itself: the facing stands (SSBU's
   * full-screen passes - FRONT_FACE CCW, cull back, flip y). The triangle
   * is counter-clockwise on screen once the scale flips it. */
  const float flipped = -(RT_SIZE / 2.0f);
  memcpy(&g_regs[0x281], &flipped, 4);
  g_regs[REG_FRONT_FACE_TEST] = FRONT_CCW_REG;
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(r->stats.triangles == drawn + 2u, "front face CCW, flip y, negative y scale: drawn");
  g_regs[REG_FRONT_FACE_TEST] = FRONT_CW_REG;
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(r->stats.triangles == drawn + 2u, "front face CW, flip y, negative y scale: culled");
  const float scale = RT_SIZE / 2.0f;
  memcpy(&g_regs[0x281], &scale, 4);
  g_regs[0x4eb] = 0;
}

/* A 2x2 A8B8G8R8 pitch texture (32-byte rows): red, green / blue, white;
 * TIC/TSC 0, bound through handle 0 in c[0] of the pixel stage. */
static uint32_t g_tic_rt_bl_width; /* texture_state: sample RT_BL's target at this width (0: TEXELS) */
static uint32_t g_tic_rt_bl_height = RT_SIZE;
static uint32_t g_tic_rt_bl_depth; /* ... as a 3D texture this deep (0: 2D) */
static uint32_t g_tic_rt_bl_cube_levels; /* ... as a cube map with this many levels (0: not a cube) */
static uint32_t g_tic_rt_bl_levels, g_tic_rt_bl_base; /* ... as a 2D mip chain, from this level (0 levels: no chain) */
static uint32_t g_tic_min_lod;           /* ... that cube or chain with this MIN_LOD_CLAMP (4.8 fixed point) */
static uint32_t g_tsc_cube_interface;    /* texture_state: CUBEMAP_INTERFACE_FILTERING */
static bool g_tic_rt_bl_pitch;           /* ... through a pitch header (RT_SIZE * 4-byte rows) */
static uint32_t g_tic_word0; /* texture_state: this format, data types and swizzle (0: A8B8G8R8 UNORM) */
static bool g_tic_srgb;      /* texture_state: the sRGB bit */
static bool g_tic_buffer;    /* texture_state: a buffer texture of BUFFER_WIDTH texels at BUFFER_TEXELS */
static const uint32_t *g_tic_override; /* texture_state: this header instead (NULL: its own) */
static void texture_state(void) {
  uint32_t tic[8];
  memset(tic, 0, sizeof(tic));
  tic[0] = 0x08u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) | (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
  if (g_tic_word0) tic[0] = g_tic_word0;
  tic[1] = (uint32_t)TEXELS & ~0x1fu;
  tic[2] = (uint32_t)(TEXELS >> 32) | (2u << 21); /* header version: pitch */
  tic[3] = 32u >> 5;                               /* pitch, in 32-byte units */
  tic[4] = (2u - 1u) | (1u << 23);                 /* width-1, 2D */
  tic[5] = (2u - 1u) | (1u << 31);                 /* height-1, normalized */
  if (g_tic_rt_bl_width) { /* RT_BL's target, block linear, this wide */
    tic[1] = (uint32_t)RT_BL & ~0x1ffu;
    tic[2] = (uint32_t)(RT_BL >> 32) | (3u << 21); /* header version: block linear */
    tic[3] = (1u << 3) | (1u << 6);                 /* block height 2 GOBs, as base_state's targets; depth 2 */
    tic[4] = (g_tic_rt_bl_width - 1u) | ((g_tic_rt_bl_depth ? 2u : 1u) << 23); /* 3D / 2D */
    tic[5] = (g_tic_rt_bl_height - 1u) | (1u << 31);
    if (g_tic_rt_bl_depth) tic[5] |= (g_tic_rt_bl_depth - 1u) << 16;
    if (g_tic_rt_bl_pitch) {
      tic[2] = (uint32_t)(RT_BL >> 32) | (2u << 21); /* header version: pitch */
      tic[3] = RT_SIZE * 4u >> 5;
    }
    if (g_tic_rt_bl_cube_levels) {
      tic[4] = (tic[4] & ~(15u << 23)) | (3u << 23); /* cube */
      tic[3] |= (g_tic_rt_bl_cube_levels - 1u) << 28; /* levels - 1 */
      /* The view's last level (RES_VIEW_MAX_MIP_LEVEL), which says how many
       * of the chain's a shader sees: left 0, that is level 0 alone. */
      tic[7] = ((g_tic_rt_bl_cube_levels - 1u) << 4) | (g_tic_min_lod << 12);
    }
    if (g_tic_rt_bl_levels) { /* a 2D mip chain, viewed whole or from its level g_tic_rt_bl_base on */
      tic[3] = (1u << 3) | ((g_tic_rt_bl_levels - 1u) << 28);
      tic[7] = g_tic_rt_bl_base | ((g_tic_rt_bl_levels - 1u) << 4) | (g_tic_min_lod << 12);
    }
  }
  if (g_tic_srgb) tic[4] |= 1u << 22;
  if (g_tic_buffer) { /* header version 0 (TEXHEAD_1D): the width - 1 in halves */
    tic[1] = (uint32_t)BUFFER_TEXELS;
    tic[2] = (uint32_t)(BUFFER_TEXELS >> 32);
    tic[3] = (BUFFER_WIDTH - 1u) >> 16;
    tic[4] = ((BUFFER_WIDTH - 1u) & 0xffffu) | (6u << 23); /* ONE_D_BUFFER */
    tic[5] = 0;
  }
  memcpy(g_gpu + (TIC_POOL - GPU_BASE), g_tic_override ? g_tic_override : tic, sizeof(tic));
  const uint32_t rows[2][8] = {{0xff0000ffu, 0xff00ff00u}, {0xffff0000u, 0xffffffffu}};
  memcpy(g_gpu + (TEXELS - GPU_BASE), rows[0], 8);
  memcpy(g_gpu + (TEXELS - GPU_BASE) + 32, rows[1], 8);
  uint32_t tsc[8];
  memset(tsc, 0, sizeof(tsc));
  tsc[0] = 2u | (2u << 3); /* clamp to edge */
  tsc[1] = 1u | (g_tsc_cube_interface << 8); /* nearest */
  memcpy(g_gpu + (TSC_POOL - GPU_BASE), tsc, sizeof(tsc));
  g_regs[0x55d] = (uint32_t)(TIC_POOL >> 32);
  g_regs[0x55e] = (uint32_t)TIC_POOL;
  g_regs[0x557] = (uint32_t)(TSC_POOL >> 32);
  g_regs[0x558] = (uint32_t)TSC_POOL;
  g_regs[0x982] = 0;       /* bound textures: c[0] */
  put32(CBUF, 0x00000000u); /* handle 0: TIC 0, TSC 0 */
  g_bindings.address[4][0] = CBUF;
  g_bindings.size[4][0] = 0x200;
  g_bindings.address[0][0] = CBUF; /* the vertex stage's texture handles too */
  g_bindings.size[0][0] = 0x200;
}

/* texture_state's binding, its TIC an 8x8 DXT1 (BC1) pitch texture: 2x2
 * blocks of 8 bytes, rows 32 bytes apart, each block's bytes its index. */
static uint32_t g_bc1_size = 8u; /* texture_state_bc1's width and height */
static void texture_state_bc1(void) {
  texture_state();
  uint32_t tic[8];
  memcpy(tic, g_gpu + (TIC_POOL - GPU_BASE), sizeof(tic));
  tic[0] = (tic[0] & ~0x7fu) | 0x24u;   /* DXT1 */
  tic[4] = (g_bc1_size - 1u) | (1u << 23); /* width-1, 2D */
  tic[5] = (g_bc1_size - 1u) | (1u << 31); /* height-1, normalized */
  memcpy(g_gpu + (TIC_POOL - GPU_BASE), tic, sizeof(tic));
  for (uint32_t b = 0; b < 4u; b++) memset(g_gpu + (TEXELS - GPU_BASE) + (b / 2u) * 32u + (b % 2u) * 8u, (int)(b + 1u), 8);
}

/* SET_VIEWPORT_SCALE_OFFSET disabled: positions are pixels, the viewport's
 * registers are not read (an OpenGL driver's glGenerateMipmap: one
 * triangle over the whole level). */
static void window_triangle(float extent) {
  vertex(0, 0.0f, 0.0f, 1, 0, 0, 1);
  vertex(1, extent, 0.0f, 1, 0, 0, 1);
  vertex(2, 0.0f, extent, 1, 0, 0, 1);
}
#define WINDOW_CORNER_TEST 32u      /* a triangle over a part of the target */
#define WINDOW_BEYOND_TEST 20000.0f /* one far past the target's edges */
static void test_window_positions(Raster3d *r) {
  static const float k_extent[] = {RT_SIZE * 2.0f, WINDOW_BEYOND_TEST};
  for (uint32_t i = 0; i < 2u; i++) {
    base_state(RT, false, PS_OFFSET);
    g_regs[0x64b] = 0;
    g_regs[REG_SURFACE_CLIP_H_TEST] = RT_SIZE << 16;
    g_regs[REG_SURFACE_CLIP_H_TEST + 1u] = RT_SIZE << 16;
    g_regs[REG_VIEWPORT_CLIP_TEST] = RT_SIZE << 16;
    g_regs[REG_VIEWPORT_CLIP_TEST + 1u] = RT_SIZE << 16;
    raster3d_begin_submission(r);
    clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
    window_triangle(k_extent[i]);
    draw_arrays(r, 4, 3);
    raster3d_flush(r, &k_mem);
    uint32_t filled = 0;
    for (uint32_t y = 0; y < RT_SIZE; y++)
      for (uint32_t x = 0; x < RT_SIZE; x++) filled += rgba_is(pixel(RT, false, x, y), 255, 0, 0, 255);
    CHECK(filled == RT_SIZE * RT_SIZE, "positions in pixels, a triangle of %g: %u of %u pixels", (double)k_extent[i], filled,
          RT_SIZE * RT_SIZE);
  }
  raster3d_begin_submission(r);
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  window_triangle((float)WINDOW_CORNER_TEST);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 5, 5), 255, 0, 0, 255), "positions in pixels: the top left corner is drawn");
  CHECK(rgba_is(pixel(RT, false, WINDOW_CORNER_TEST + 4u, 5), 0, 0, 255, 255), "positions in pixels: right of the triangle is not");
  CHECK(rgba_is(pixel(RT, false, 5, RT_SIZE - 5u), 0, 0, 255, 255), "positions in pixels: below the triangle is not");
}

/* ... and past the clip-space guard band (4096): a target wider than that. */
#define WIDE_WIDTH_TEST 8192u
#define WIDE_HEIGHT_TEST 4u
static void test_window_guard_band(Raster3d *r) {
  const uint32_t width = g_rt_width, height = g_rt_height;
  g_rt_width = WIDE_WIDTH_TEST;
  g_rt_height = WIDE_HEIGHT_TEST;
  base_state(RT, false, PS_OFFSET);
  g_regs[0x64b] = 0;
  raster3d_begin_submission(r);
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  window_triangle(WINDOW_BEYOND_TEST);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  uint32_t filled = 0;
  for (uint32_t x = 0; x < WIDE_WIDTH_TEST; x++) filled += rgba_is(g_gpu + (RT - GPU_BASE) + x * 4u, 255, 0, 0, 255);
  CHECK(filled == WIDE_WIDTH_TEST, "positions in pixels, a target %u wide: %u pixels of its first row", WIDE_WIDTH_TEST, filled);
  g_rt_width = width;
  g_rt_height = height;
}

/* A clear with the transform off, as Super Mario Odyssey's clear macro
 * leaves it for its own clear: the clear covers the target all the same,
 * and the next draw, with the transform on again, is in clip space. */
static void test_clear_transform_off(Raster3d *r) {
  static const uint32_t k_control[] = {0x101u, 0x1101u}; /* the game's; limited to the viewport clip too */
  for (uint32_t i = 0; i < 2u; i++) {
    base_state(RT, false, PS_OFFSET);
    raster3d_begin_submission(r);
    clear_to(r, 0.0f, 1.0f, 0.0f, 1.0f);
    g_regs[0x64b] = 0;
    g_regs[0x43e] = k_control[i];
    g_regs[REG_VIEWPORT_CLIP_TEST] = g_regs[REG_VIEWPORT_CLIP_TEST + 1u] = 0xffffu << 16; /* wide open, as the macro sets it */
    clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
    raster3d_flush(r, &k_mem);
    uint32_t cleared = 0;
    for (uint32_t y = 0; y < RT_SIZE; y++)
      for (uint32_t x = 0; x < RT_SIZE; x++) cleared += rgba_is(pixel(RT, false, x, y), 0, 0, 255, 255);
    CHECK(cleared == RT_SIZE * RT_SIZE, "a clear with the transform off, control 0x%x: %u of %u pixels", k_control[i], cleared, RT_SIZE * RT_SIZE);
    g_regs[0x64b] = 1;
    vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
    vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
    vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
    draw_arrays(r, 4, 3);
    raster3d_flush(r, &k_mem);
    CHECK(rgba_is(pixel(RT, false, 10, RT_SIZE / 2u), 255, 0, 0, 255), "the draw after it is in clip space");
    CHECK(rgba_is(pixel(RT, false, RT_SIZE - 5u, RT_SIZE - 5u), 0, 0, 255, 255), "the draw after it leaves the other corner");
  }
  g_regs[0x43e] = 0;
}

/* The viewport clip and the scissor count their rows from the bottom with a
 * lower-left window origin, as the viewport itself (Cassette Beasts: a 1280x720
 * viewport in a 1920x1080 target lost its lower half). */
#define ORIGIN_VIEW_TEST 40u /* the viewport's and its clip's size */
static void origin_state(uint32_t origin) {
  base_state(RT, false, PS_OFFSET);
  const float half = ORIGIN_VIEW_TEST / 2.0f;
  for (uint32_t c = 0; c < 2u; c++) {
    memcpy(&g_regs[0x280 + c], &half, 4);
    memcpy(&g_regs[0x283 + c], &half, 4);
  }
  g_regs[REG_VIEWPORT_CLIP_TEST] = ORIGIN_VIEW_TEST << 16;
  g_regs[REG_VIEWPORT_CLIP_TEST + 1u] = ORIGIN_VIEW_TEST << 16;
  g_regs[0x4eb] = origin;
  for (uint32_t i = 0; i < 4u; i++) vertex(i, i & 1u ? 1.0f : -1.0f, i & 2u ? 1.0f : -1.0f, 1, 0, 0, 1);
}
/* A scissor over some of its rows (Dead Cells' map: 26 to 166 of 720). */
#define ORIGIN_SCISSOR_X0_TEST 8u
#define ORIGIN_SCISSOR_X1_TEST 32u
#define ORIGIN_SCISSOR_Y0_TEST 4u
#define ORIGIN_SCISSOR_Y1_TEST 16u
static void origin_scissor(void) {
  g_regs[0x380] = 1u;
  g_regs[0x381] = ORIGIN_SCISSOR_X1_TEST << 16 | ORIGIN_SCISSOR_X0_TEST;
  g_regs[0x382] = ORIGIN_SCISSOR_Y1_TEST << 16 | ORIGIN_SCISSOR_Y0_TEST;
}
static void test_window_origin_scissor(Raster3d *r) {
  for (uint32_t origin = 0; origin < 2u; origin++) {
    const uint32_t top = origin ? RT_SIZE - ORIGIN_SCISSOR_Y1_TEST : ORIGIN_SCISSOR_Y0_TEST;
    const uint32_t end = top + ORIGIN_SCISSOR_Y1_TEST - ORIGIN_SCISSOR_Y0_TEST;
    for (uint32_t clear = 0; clear < 2u; clear++) {
      origin_state(origin);
      raster3d_begin_submission(r);
      clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
      origin_scissor();
      g_regs[0x43e] = 0x100u; /* SET_CLEAR_SURFACE_CONTROL: the scissor */
      if (clear) clear_to(r, 1.0f, 0.0f, 0.0f, 1.0f);
      else draw_arrays(r, 5, 4);
      raster3d_flush(r, &k_mem);
      uint32_t wrong = 0;
      for (uint32_t y = 0; y < RT_SIZE; y++)
        for (uint32_t x = 0; x < RT_SIZE; x++) {
          const bool in = x >= ORIGIN_SCISSOR_X0_TEST && x < ORIGIN_SCISSOR_X1_TEST && y >= top && y < end;
          wrong += !rgba_is(pixel(RT, false, x, y), in ? 255 : 0, 0, in ? 0 : 255, 255);
        }
      CHECK(!wrong, "window origin %u, the scissor of %s: %u pixels wrong", origin, clear ? "a clear" : "a draw", wrong);
      g_regs[0x43e] = 0;
    }
  }
  g_regs[0x4eb] = g_regs[0x380] = 0;
}
/* A texture 40 texels wide whose rows are padded to 64: tiles of two GOBs,
 * blocks of two, over the memory of the targets drawn at RT_BL. */
#define PADDED_WIDTH 40u
#define PADDED_ROW 64u
static void padded_header(uint32_t tic[8]) {
  memset(tic, 0, sizeof(uint32_t) * 8u);
  tic[0] = 0x08u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) | (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
  tic[1] = (uint32_t)RT_BL;
  tic[2] = (uint32_t)(RT_BL >> 32) | (3u << 21); /* block linear */
  tic[3] = (1u << 3) | (1u << 10);                /* blocks and tiles of two GOBs */
  tic[4] = (PADDED_WIDTH - 1u) | (1u << 23);
  tic[5] = (RT_SIZE - 1u) | (1u << 31);
}
/* The textured rectangle (0x1080 to 0x10ac): the texture's texels, red and
 * green over blue and white, over some of the target. */
#define RECTANGLE_REG 0x420u
#define RECTANGLE_ONE 4096
typedef struct Rectangle_Case {
  const char *name;
  uint32_t origin;       /* 1: the window's lower left */
  int32_t x, y, w, h;    /* its destination, pixels */
  float u, v, du, dv;    /* its first texel, and texels to a pixel */
  int32_t top;           /* its first row in the target, from the top */
} Rectangle_Case;
static const Rectangle_Case k_rectangles[] = {
    {"the whole texture, 32 times as large", 0, 0, 0, 64, 64, 0.0f, 0.0f, 1.0f / 32, 1.0f / 32, 0},
    {"turned over", 0, 0, 0, 64, 64, 0.0f, 2.0f, 1.0f / 32, -1.0f / 32, 0},
    {"turned over both ways, in the middle", 0, 16, 8, 32, 16, 2.0f, 2.0f, -1.0f / 16, -1.0f / 8, 8},
    {"its right half only", 0, 0, 0, 64, 64, 1.0f, 0.0f, 1.0f / 64, 1.0f / 32, 0},
    {"its size kept", 0, 5, 7, 2, 2, 0.0f, 0.0f, 1.0f, 1.0f, 7},
    {"past the target's edges", 0, -32, -32, 128, 128, 0.0f, 0.0f, 1.0f / 64, 1.0f / 64, -32},
    {"from the lower left, the whole target", 1, 0, 64, 64, 64, 0.0f, 0.0f, 1.0f / 32, 1.0f / 32, 0},
    /* Cassette Beasts': 1280x720 in a window of 1920x1080, Y 720. */
    {"from the lower left, turned over", 1, 0, 40, 32, 40, 0.0f, 2.0f, 1.0f / 16, -1.0f / 20, 24},
};
static void rectangle_state(const Rectangle_Case *c) {
  base_state(RT, false, PS_OFFSET);
  texture_state();
  g_regs[0x4eb] = c->origin;
  uint32_t *w = &g_regs[RECTANGLE_REG];
  w[0] = (uint32_t)(c->x * RECTANGLE_ONE);
  w[1] = (uint32_t)(c->y * RECTANGLE_ONE);
  w[2] = (uint32_t)(c->w * RECTANGLE_ONE);
  w[3] = (uint32_t)(c->h * RECTANGLE_ONE);
  const uint64_t du = (uint64_t)(int64_t)((double)c->du * 4294967296.0), dv = (uint64_t)(int64_t)((double)c->dv * 4294967296.0);
  w[4] = (uint32_t)du;
  w[5] = (uint32_t)(du >> 32);
  w[6] = (uint32_t)dv;
  w[7] = (uint32_t)(dv >> 32);
  w[8] = w[9] = 0; /* sampler, texture */
  w[10] = (uint32_t)(int32_t)(c->u * RECTANGLE_ONE);
  w[11] = (uint32_t)(int32_t)(c->v * RECTANGLE_ONE);
}
/* The target's pixels that are not what `c` makes them, over black. */
static uint32_t rectangle_wrong(const Rectangle_Case *c, uint32_t scissor_x1) {
  static const uint8_t k_texel[2][2][3] = {{{255, 0, 0}, {0, 255, 0}}, {{0, 0, 255}, {255, 255, 255}}};
  uint32_t wrong = 0;
  for (int32_t y = 0; y < (int32_t)RT_SIZE; y++)
    for (int32_t x = 0; x < (int32_t)RT_SIZE; x++) {
      const bool in = x >= c->x && x < c->x + c->w && y >= c->top && y < c->top + c->h && (uint32_t)x < scissor_x1;
      const float u = c->u + ((float)(x - c->x) + 0.5f) * c->du, v = c->v + ((float)(y - c->top) + 0.5f) * c->dv;
      const uint8_t *t = k_texel[v >= 1.0f][u >= 1.0f];
      wrong += !rgba_is(pixel(RT, false, (uint32_t)x, (uint32_t)y), in ? t[0] : 0, in ? t[1] : 0, in ? t[2] : 0, 255);
    }
  return wrong;
}
static void rectangle_draw(Raster3d *r) {
  raster3d_begin_submission(r);
  clear_to(r, 0.0f, 0.0f, 0.0f, 1.0f);
  raster3d_draw_rectangle(r, g_regs, &k_mem);
  raster3d_flush(r, &k_mem);
}
/* A gradual target of 16x16 for the tests below, at `rt`, cleared to a colour. */
#define SMALL_TARGET 16u
#define SMALL_TARGETS_VA (GPU_BASE + 0x210000u)
#define SMALL_TARGET_STRIDE 0x1000u
static void small_target(Raster3d *r, uint64_t rt, float red, float blue) {
  g_rt_width = g_rt_height = SMALL_TARGET;
  base_state(rt, false, PS_OFFSET);
  g_rt_width = g_rt_height = RT_SIZE;
  clear_to(r, red, 0.0f, blue, 1.0f);
}
/* The rectangle where a target is involved twice over: its layers, one the
 * texture also is, one whose place in the table the texture's pixels had,
 * and one whose rows are shorter than the texture's. */
static void test_rectangle_targets(Raster3d *r) {
  const Rectangle_Case *whole = &k_rectangles[0];
  /* A layer of an array: the target's first one, and the draw's. */
  for (uint32_t base = 0; base < 2u; base++) {
    memset(g_gpu + (RT - GPU_BASE), 0, 2u * RT_SIZE * RT_SIZE * 4u);
    rectangle_state(whole);
    g_regs[0x206] = 2u;                    /* layers */
    g_regs[0x207] = RT_SIZE * RT_SIZE * 4u >> 2; /* from one to the next */
    g_regs[0x208] = base;
    g_regs[0x573] = 1u - base; /* SET_RT_LAYER */
    raster3d_begin_submission(r);
    raster3d_draw_rectangle(r, g_regs, &k_mem);
    raster3d_flush(r, &k_mem);
    const uint64_t second = RT + RT_SIZE * RT_SIZE * 4u;
    CHECK(rgba_is(pixel(RT, false, 5, 5), 0, 0, 0, 0) && rgba_is(pixel(second, false, 5, 5), 255, 0, 0, 255),
          "a rectangle into layer 1 (first layer %u, the draw's %u)", base, 1u - base);
  }
  const uint32_t missed = log_gap_hits(LOG_GAP_RECTANGLE);
  rectangle_state(whole);
  g_regs[0x206] = 2u;
  g_regs[0x208] = 2u; /* one there is not */
  rectangle_draw(r);
  CHECK(log_gap_hits(LOG_GAP_RECTANGLE) == missed + 1u, "a rectangle into a layer the target does not have");
  /* A target into itself. */
  uint32_t tic[8];
  rectangle_state(whole);
  memcpy(tic, g_gpu + (TIC_POOL - GPU_BASE), sizeof(tic));
  tic[1] = (uint32_t)RT;
  tic[3] = RT_SIZE * 4u >> 5;
  tic[4] = (RT_SIZE - 1u) | (1u << 23);
  tic[5] = (RT_SIZE - 1u) | (1u << 31);
  g_tic_override = tic;
  Rectangle_Case itself = {"itself, turned over", 0, 0, 0, RT_SIZE, RT_SIZE, 0.0f, (float)RT_SIZE, 1.0f, -1.0f, 0};
  rectangle_state(&itself);
  rectangle_draw(r);
  CHECK(log_gap_hits(LOG_GAP_RECTANGLE) == missed + 2u, "a target into itself is said");
  /* The oldest target of a full table as the texture, into one not in it. */
  for (uint32_t i = 0; i < SMALL_TARGET * SMALL_TARGET; i++) put32(RT + i * 4u, 0xffff0000u); /* blue */
  tic[1] = (uint32_t)SMALL_TARGETS_VA;
  tic[2] = (uint32_t)(SMALL_TARGETS_VA >> 32) | (2u << 21);
  tic[3] = SMALL_TARGET * 4u >> 5;
  tic[4] = (SMALL_TARGET - 1u) | (1u << 23);
  tic[5] = (SMALL_TARGET - 1u) | (1u << 31);
  raster3d_begin_submission(r);
  for (uint32_t i = 0; i < RASTER_SURFACES; i++)
    small_target(r, SMALL_TARGETS_VA + i * SMALL_TARGET_STRIDE, i ? 0.0f : 1.0f, i ? 1.0f : 0.0f);
  const Rectangle_Case from_oldest = {"the oldest target", 0, 0, 0, SMALL_TARGET, SMALL_TARGET, 0.0f, 0.0f, 1.0f, 1.0f, 0};
  rectangle_state(&from_oldest);
  raster3d_draw_rectangle(r, g_regs, &k_mem);
  raster3d_flush(r, &k_mem);
  uint32_t wrong = 0;
  for (uint32_t y = 0; y < SMALL_TARGET; y++)
    for (uint32_t x = 0; x < SMALL_TARGET; x++) wrong += !rgba_is(pixel(RT, false, x, y), 255, 0, 0, 255);
  CHECK(!wrong, "a rectangle from the oldest target: %u pixels wrong", wrong);
  /* A padded texture at a target as wide as it, whose rows are shorter:
   * read from guest memory. Its last blocks lie past the target. */
  for (uint32_t at = 0; at < PADDED_ROW * RT_SIZE * 4u; at += 4u) put32(RT_BL + at, 0xffff0000u);
  g_tic_override = NULL;
  raster3d_begin_submission(r);
  g_rt_width = PADDED_WIDTH;
  base_state(RT_BL, true, PS_OFFSET);
  g_rt_width = RT_SIZE;
  clear_to(r, 1.0f, 0.0f, 0.0f, 1.0f);
  padded_header(tic);
  g_tic_override = tic;
  const Rectangle_Case from_padded = {"a padded texture", 0, 0, 0, PADDED_WIDTH, RT_SIZE, 0.0f, 0.0f, 1.0f, 1.0f, 0};
  rectangle_state(&from_padded);
  raster3d_draw_rectangle(r, g_regs, &k_mem);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 5, 5), 255, 0, 0, 255) && rgba_is(pixel(RT, false, 5, RT_SIZE - 1u), 0, 0, 255, 255),
        "a padded texture is not a target of shorter rows");
  g_tic_override = NULL;
  g_regs[0x206] = g_regs[0x207] = g_regs[0x208] = g_regs[0x573] = 0;
  r->stats.texture_misses = 0;
}
static void test_rectangle(Raster3d *r) {
  const uint32_t gaps = log_gap_hits(LOG_GAP_RECTANGLE) + log_gap_hits(LOG_GAP_RECTANGLE_STATE);
  for (uint32_t i = 0; i < sizeof(k_rectangles) / sizeof(k_rectangles[0]); i++) {
    const Rectangle_Case *c = &k_rectangles[i];
    rectangle_state(c);
    rectangle_draw(r);
    const uint32_t wrong = rectangle_wrong(c, RT_SIZE);
    CHECK(!wrong, "textured rectangle, %s: %u pixels wrong", c->name, wrong);
  }
  /* The scissor cuts it; no colour written leaves the target as it was. */
  rectangle_state(&k_rectangles[1]);
  g_regs[0x380] = 1u;
  g_regs[0x381] = 24u << 16;
  g_regs[0x382] = RT_SIZE << 16;
  rectangle_draw(r);
  CHECK(!rectangle_wrong(&k_rectangles[1], 24u), "a textured rectangle under a scissor");
  g_regs[0x380] = 0;
  g_regs[0x680] = 0;
  rectangle_draw(r);
  CHECK(!rectangle_wrong(&k_rectangles[1], 0u), "a textured rectangle under an empty colour mask");
  CHECK(log_gap_hits(LOG_GAP_RECTANGLE) + log_gap_hits(LOG_GAP_RECTANGLE_STATE) == gaps, "nothing was left out");
  /* What is not carried out is said: no target, no texture header, one of
   * no 2D kind, a format there is not; blending is left out of the drawing. */
  const uint32_t missed = log_gap_hits(LOG_GAP_RECTANGLE), state = log_gap_hits(LOG_GAP_RECTANGLE_STATE);
  rectangle_state(&k_rectangles[0]);
  g_regs[0x487] = 0;
  raster3d_draw_rectangle(r, g_regs, &k_mem);
  CHECK(log_gap_hits(LOG_GAP_RECTANGLE) == missed + 1u, "a rectangle without a target");
  rectangle_state(&k_rectangles[0]);
  g_regs[0x55d] = g_regs[0x55e] = 0;
  rectangle_draw(r);
  CHECK(log_gap_hits(LOG_GAP_RECTANGLE) == missed + 2u && !rectangle_wrong(&k_rectangles[0], 0u), "a rectangle without a texture");
  rectangle_state(&k_rectangles[0]);
  uint32_t tic[8];
  memcpy(tic, g_gpu + (TIC_POOL - GPU_BASE), sizeof(tic));
  tic[4] = (tic[4] & ~(15u << 23)) | (2u << 23); /* 3D */
  memcpy(g_gpu + (TIC_POOL - GPU_BASE), tic, sizeof(tic));
  rectangle_draw(r);
  CHECK(log_gap_hits(LOG_GAP_RECTANGLE) == missed + 3u && !rectangle_wrong(&k_rectangles[0], 0u), "a rectangle of a 3D texture");
  rectangle_state(&k_rectangles[0]);
  memcpy(tic, g_gpu + (TIC_POOL - GPU_BASE), sizeof(tic));
  tic[0] |= 0x7fu; /* no format */
  memcpy(g_gpu + (TIC_POOL - GPU_BASE), tic, sizeof(tic));
  rectangle_draw(r);
  CHECK(log_gap_hits(LOG_GAP_RECTANGLE) == missed + 4u && !rectangle_wrong(&k_rectangles[0], 0u), "a rectangle of an unknown format");
  CHECK(log_gap_hits(LOG_GAP_RECTANGLE_STATE) == state, "no state was left out of those");
  rectangle_state(&k_rectangles[0]);
  g_regs[0x4d8] = 1u; /* SET_BLEND(0) */
  rectangle_draw(r);
  CHECK(log_gap_hits(LOG_GAP_RECTANGLE_STATE) == state + 1u && !rectangle_wrong(&k_rectangles[0], RT_SIZE), "a rectangle with blending on");
  g_regs[0x4d8] = 0;
  g_regs[0x4eb] = 0;
  r->stats.texture_misses = 0; /* the unknown format's: later tests count theirs from none */
}

static void test_window_origin(Raster3d *r) {
  for (uint32_t origin = 0; origin < 2u; origin++) {
    const uint32_t top = origin ? RT_SIZE - ORIGIN_VIEW_TEST : 0u;
    for (uint32_t clear = 0; clear < 2u; clear++) { /* a draw; a clear limited to the viewport clip */
      origin_state(origin);
      raster3d_begin_submission(r);
      clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
      g_regs[0x43e] = 0x1000u; /* SET_CLEAR_SURFACE_CONTROL: the viewport clip */
      if (clear) clear_to(r, 1.0f, 0.0f, 0.0f, 1.0f);
      else draw_arrays(r, 5, 4);
      raster3d_flush(r, &k_mem);
      uint32_t wrong = 0;
      for (uint32_t y = 0; y < RT_SIZE; y++)
        for (uint32_t x = 0; x < RT_SIZE; x++) {
          const bool in = x < ORIGIN_VIEW_TEST && y >= top && y < top + ORIGIN_VIEW_TEST;
          wrong += !rgba_is(pixel(RT, false, x, y), in ? 255 : 0, 0, in ? 0 : 255, 255);
        }
      CHECK(!wrong, "window origin %u, %s: %u pixels wrong", origin, clear ? "a clear" : "a draw", wrong);
    }
  }
  g_regs[0x4eb] = g_regs[0x43e] = 0;
}

static void test_texture(Raster3d *r) {
  base_state(RT, false, PS_TEX_OFFSET);
  raster3d_begin_submission(r);
  texture_state();
  clear_to(r, 0, 0, 0, 1);
  /* Full-screen quad as a strip, uv 0..1 in generic0.xy. */
  vertex(0, -1.0f, -1.0f, 0, 0, 0, 0);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 0);
  vertex(2, -1.0f, 1.0f, 0, 1, 0, 0);
  vertex(3, 1.0f, 1.0f, 1, 1, 0, 0);
  draw_arrays(r, 5, 4);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 10, 10), 255, 0, 0, 255), "texel (0,0) red: %08x", *(const uint32_t *)(const void *)pixel(RT, false, 10, 10));
  CHECK(rgba_is(pixel(RT, false, 50, 10), 0, 255, 0, 255), "texel (1,0) green");
  CHECK(rgba_is(pixel(RT, false, 10, 50), 0, 0, 255, 255), "texel (0,1) blue");
  CHECK(rgba_is(pixel(RT, false, 50, 50), 255, 255, 255, 255), "texel (1,1) white");
  CHECK(r->stats.texture_misses == 0, "no texture misses (%llu)", (unsigned long long)r->stats.texture_misses);
}

/* Render-to-texture inside one submission: a texture already sampled
 * (and so validated for this submission) is re-read after the GPU draws
 * into its memory again - SDL_FontCache draws glyphs this way. Reuses
 * test_texture's pools and bindings. */
static void set_target(uint64_t rt) {
  g_regs[0x200] = (uint32_t)(rt >> 32);
  g_regs[0x201] = (uint32_t)rt;
}

static void test_render_to_texture(Raster3d *r) {
  const uint64_t target = RT_BL; /* a 64x64 pitch surface, sampled as a texture */
  uint32_t tic[8];
  memset(tic, 0, sizeof(tic));
  tic[0] = 0x08u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) | (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
  tic[1] = (uint32_t)target;
  tic[2] = (uint32_t)(target >> 32) | (2u << 21);
  tic[3] = (RT_SIZE * 4u) >> 5;
  tic[4] = (RT_SIZE - 1u) | (1u << 23);
  tic[5] = (RT_SIZE - 1u) | (1u << 31);
  memcpy(g_gpu + (TIC_POOL - GPU_BASE), tic, sizeof(tic));
  raster3d_begin_submission(r);
  set_target(target);
  clear_to(r, 1, 0, 0, 1);
  set_target(RT);
  draw_arrays(r, 5, 4);
  set_target(target);
  clear_to(r, 0, 1, 0, 1);
  set_target(RT);
  draw_arrays(r, 5, 4);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 30, 30), 0, 255, 0, 255), "second draw samples the re-rendered texture: %08x",
        *(const uint32_t *)(const void *)pixel(RT, false, 30, 30));
}

/* Stencil, the way NanoVG fills a path: a colour-masked pass counts
 * coverage with two-sided INCR/DECR_WRAP, then a cover pass draws where
 * the count is non-zero and zeroes it. T1 (lower-left half) is drawn
 * twice one way and once the other (net +-1); T2 (upper-right half)
 * once each way (net 0). */
#define ZT (GPU_BASE + 0x40000u)
#define ZT_Z24S8 0x14u
#define ZT_Z16 0x13u
#define OP_KEEP 0x1e00u
#define OP_ZERO 0x0u
#define OP_INCR_WRAP 0x8507u
#define OP_DECR_WRAP 0x8508u
#define FUNC_EQUAL 0x202u
#define FUNC_ALWAYS 0x207u
#define FUNC_NOTEQUAL 0x205u

static void stencil_ops(uint32_t base, uint32_t fail, uint32_t zfail, uint32_t zpass, uint32_t func) {
  g_regs[base] = fail;
  g_regs[base + 1u] = zfail;
  g_regs[base + 2u] = zpass;
  g_regs[base + 3u] = func;
}

static void triangle(float ax, float ay, float bx, float by, float cx, float cy) {
  vertex(0, ax, ay, 1, 0, 0, 1);
  vertex(1, bx, by, 1, 0, 0, 1);
  vertex(2, cx, cy, 1, 0, 0, 1);
}

/* Texture change detection: a 64x64 texture (past the size hashed whole
 * each frame) changed everywhere between frames is caught by its sampled
 * hash at once, and is watched from then on: a change in bytes between the
 * samples shows through its stripes within RASTER_TEXTURE_STRIPES frames
 * (Pokemon Scarlet's font atlas: a first glyph caught by the samples left
 * later ones to the periodic whole hash, seconds late). */
#define TEX_CHANGE (GPU_BASE + 0xF0000u)
#define TEX_CHANGE_SIZE 64u
#define TEX_CHANGE_ROW_BYTES (TEX_CHANGE_SIZE * 4u)
#define TIC_SWIZZLE_W_SHIFT 28u
#define TIC_SWIZZLE_MASK 7u
#define TIC_SWIZZLE_ONE_FLOAT 7u
#define TEX_CHANGE_ROW 2u /* its bytes [512, 768) lie between two samples */
#define TEX_CHANGE_ROW2 6u /* [1536, 1792): between two samples too */
static void fill_rows(uint32_t first, uint32_t count, uint32_t rgba) {
  for (uint32_t y = first; y < first + count; y++)
    for (uint32_t x = 0; x < TEX_CHANGE_SIZE; x++) put32(TEX_CHANGE + y * TEX_CHANGE_ROW_BYTES + x * 4u, rgba);
}
static void draw_textured_quad(Raster3d *r) {
  raster3d_begin_submission(r);
  clear_to(r, 0, 0, 0, 1);
  vertex(0, -1.0f, -1.0f, 0, 0, 0, 0);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 0);
  vertex(2, -1.0f, 1.0f, 0, 1, 0, 0);
  vertex(3, 1.0f, 1.0f, 1, 1, 0, 0);
  draw_arrays(r, 5, 4);
  raster3d_flush(r, &k_mem);
}
static void test_texture_change(Raster3d *r) {
  _Static_assert(TEX_CHANGE_SIZE * TEX_CHANGE_ROW_BYTES > RASTER_TEXTURE_SAMPLES * RASTER_TEXTURE_SAMPLE_BYTES,
                 "the texture is checked by samples");
  base_state(RT, false, PS_TEX_OFFSET);
  texture_state();
  uint32_t tic[8];
  memcpy(tic, g_gpu + (TIC_POOL - GPU_BASE), sizeof(tic));
  tic[1] = (uint32_t)TEX_CHANGE;
  tic[2] = (uint32_t)(TEX_CHANGE >> 32) | (2u << 21); /* pitch */
  tic[3] = TEX_CHANGE_ROW_BYTES >> 5;
  tic[4] = (TEX_CHANGE_SIZE - 1u) | (1u << 23);
  tic[5] = (TEX_CHANGE_SIZE - 1u) | (1u << 31);
  memcpy(g_gpu + (TIC_POOL - GPU_BASE), tic, sizeof(tic));
  const uint32_t red = 0xff0000ffu, green = 0xff00ff00u, blue = 0xffff0000u;
  fill_rows(0, TEX_CHANGE_SIZE, red);
  draw_textured_quad(r);
  CHECK(rgba_is(pixel(RT, false, 30, 30), 255, 0, 0, 255), "texture change: first frame red");
  /* Pitch-linear: memory the CPU writes. Its very first change shows in the
   * next frame, though no sample sees it and nothing changed before. */
  r->fixed_frame_us = RASTER_TEXTURE_WATCH_US_MAX;
  raster3d_end_frame(r);
  draw_textured_quad(r);
  fill_rows(TEX_CHANGE_ROW, 1, blue);
  raster3d_end_frame(r);
  draw_textured_quad(r);
  CHECK(rgba_is(pixel(RT, false, 30, TEX_CHANGE_ROW), 0, 0, 255, 255),
        "texture change: the first change to a pitch-linear texture shows in the next frame");
  /* Unused for a few frames and changed meanwhile: right in its first frame
   * back, however short the frames. */
  r->fixed_frame_us = 1u;
  for (uint32_t i = 0; i < RASTER_TEXTURE_STRIPES; i++) {
    raster3d_end_frame(r);
    draw_textured_quad(r);
    raster3d_end_frame(r);
    raster3d_end_frame(r);
    fill_rows(TEX_CHANGE_ROW2, 1, i & 1u ? red : green);
    draw_textured_quad(r);
    CHECK(rgba_is(pixel(RT, false, 30, TEX_CHANGE_ROW2), i & 1u ? 255 : 0, i & 1u ? 0 : 255, 0, 255),
          "texture change: changed while it was not drawn, right in its first frame back, %u", i);
  }
  r->fixed_frame_us = 0;
  raster3d_end_frame(r);
  fill_rows(0, TEX_CHANGE_SIZE, green);
  draw_textured_quad(r);
  CHECK(rgba_is(pixel(RT, false, 30, 30), 0, 255, 0, 255), "texture change: rewritten whole, green the next frame");
  _Static_assert(RASTER_TEXTURE_STRIPES < RASTER_TEXTURE_FULL_EVERY, "a watched texture's stripes come round first");
  fill_rows(TEX_CHANGE_ROW, 1, blue);
  bool seen = false;
  for (uint32_t f = 0; f < RASTER_TEXTURE_STRIPES && !seen; f++) {
    raster3d_end_frame(r);
    draw_textured_quad(r);
    seen = rgba_is(pixel(RT, false, 30, TEX_CHANGE_ROW), 0, 0, 255, 255);
  }
  CHECK(seen, "texture change: watched since it changed, a row between the samples shows within %u frames", RASTER_TEXTURE_STRIPES);
  CHECK(rgba_is(pixel(RT, false, 30, 30), 0, 255, 0, 255), "texture change: the other rows stay green");
  /* And the next one, again before a whole hash comes round (a font atlas
   * the game writes glyphs into). */
  fill_rows(TEX_CHANGE_ROW2, 1, red);
  seen = false;
  for (uint32_t f = 0; f < RASTER_TEXTURE_STRIPES && !seen; f++) {
    raster3d_end_frame(r);
    draw_textured_quad(r);
    seen = rgba_is(pixel(RT, false, 30, TEX_CHANGE_ROW2), 255, 0, 0, 255);
  }
  CHECK(seen, "texture change: watched, a second row between the samples shows within %u frames", RASTER_TEXTURE_STRIPES);
  /* Frames long enough to hash all of it: every such change shows in the
   * very next one (the letters a message uses for the first time). */
  r->fixed_frame_us = RASTER_TEXTURE_WATCH_US_MAX;
  raster3d_end_frame(r);
  draw_textured_quad(r);
  for (uint32_t i = 0; i < RASTER_TEXTURE_STRIPES; i++) {
    fill_rows(TEX_CHANGE_ROW, 1, i & 1u ? red : blue);
    raster3d_end_frame(r);
    draw_textured_quad(r);
    CHECK(rgba_is(pixel(RT, false, 30, TEX_CHANGE_ROW), i & 1u ? 255 : 0, 0, i & 1u ? 0 : 255, 255),
          "texture change: long frames, change %u shows in the next frame", i);
  }
  /* A second row written just after the first one's change was read: not in
   * what was decoded, so it shows in the frame after. */
  for (uint32_t i = 0; i < RASTER_TEXTURE_STRIPES; i++) {
    const uint8_t late = i & 1u ? 0xffu : 0x40u;
    g_write_after_read.va = TEX_CHANGE;
    g_write_after_read.size = TEX_CHANGE_SIZE * TEX_CHANGE_ROW_BYTES;
    g_write_after_read.write = TEX_CHANGE + TEX_CHANGE_ROW2 * TEX_CHANGE_ROW_BYTES;
    g_write_after_read.bytes = TEX_CHANGE_ROW_BYTES;
    g_write_after_read.value = late;
    fill_rows(TEX_CHANGE_ROW, 1, i & 1u ? red : blue);
    raster3d_end_frame(r);
    draw_textured_quad(r);
    CHECK(!g_write_after_read.size, "texture change: written while it was read, %u", i);
    raster3d_end_frame(r);
    draw_textured_quad(r);
    CHECK(pixel(RT, false, 30, TEX_CHANGE_ROW2)[0] == late, "texture change: a row written while the texture was read shows in the next frame, %u", i);
  }
  /* The same bytes through a second descriptor (its alpha reads as one),
   * new: they are known to change, so a row written after its first draw
   * shows in the next frame. */
  put32(TIC_POOL, (tic[0] & ~(TIC_SWIZZLE_MASK << TIC_SWIZZLE_W_SHIFT)) | (TIC_SWIZZLE_ONE_FLOAT << TIC_SWIZZLE_W_SHIFT));
  fill_rows(TEX_CHANGE_ROW, 1, green);
  raster3d_end_frame(r);
  draw_textured_quad(r);
  fill_rows(TEX_CHANGE_ROW, 1, blue);
  raster3d_end_frame(r);
  draw_textured_quad(r);
  CHECK(rgba_is(pixel(RT, false, 30, TEX_CHANGE_ROW), 0, 0, 255, 255),
        "texture change: a second descriptor of changing bytes shows a row in the next frame");
  r->fixed_frame_us = 0;
  CHECK(r->stats.texture_misses == 0, "texture change: no misses");
  texture_state(); /* the 2x2 texture again for later tests */
}

static void test_stencil(Raster3d *r) {
  base_state(RT, false, PS_OFFSET);
  g_regs[0x3f8] = (uint32_t)(ZT >> 32);
  g_regs[0x3f9] = (uint32_t)ZT;
  g_regs[0x3fa] = ZT_Z24S8;
  g_regs[0x3fb] = 0;              /* block height 1 GOB */
  g_regs[0x48a] = RT_SIZE;
  g_regs[0x48b] = RT_SIZE;
  g_regs[0x54e] = 1;              /* zeta enabled */
  memset(g_gpu + (ZT - GPU_BASE), 0xA5, RT_SIZE * RT_SIZE * 4u);
  raster3d_begin_submission(r);
  g_regs[0x368] = 0;              /* stencil clear value */
  g_regs[0x4e7] = 0xff;           /* stencil write mask (clears use it too) */
  memcpy(&g_regs[0x360], &(float){0.0f}, 4);
  memcpy(&g_regs[0x361], &(float){0.0f}, 4);
  memcpy(&g_regs[0x362], &(float){1.0f}, 4);
  memcpy(&g_regs[0x363], &(float){1.0f}, 4);
  raster3d_clear(r, g_regs, &k_mem, 0x3cu | 2u);
  /* Pass 1: count. */
  g_regs[0x680] = 0;              /* colour writes off */
  g_regs[0x4e0] = 1;
  stencil_ops(0x4e1, OP_KEEP, OP_KEEP, OP_INCR_WRAP, FUNC_ALWAYS);
  g_regs[0x4e5] = 0;
  g_regs[0x4e6] = 0xff;
  g_regs[0x565] = 1;              /* two-sided */
  stencil_ops(0x566, OP_KEEP, OP_KEEP, OP_DECR_WRAP, FUNC_ALWAYS);
  g_regs[0x3d5] = 0;
  g_regs[0x3d6] = 0xff;
  g_regs[0x3d7] = 0xff;
  triangle(-1, -1, 1, -1, -1, 1);
  draw_arrays(r, 4, 3);
  draw_arrays(r, 4, 3);
  triangle(-1, -1, -1, 1, 1, -1);
  draw_arrays(r, 4, 3);
  triangle(1, 1, 1, -1, -1, 1);
  draw_arrays(r, 4, 3);
  triangle(1, 1, -1, 1, 1, -1);
  draw_arrays(r, 4, 3);
  CHECK(r->stats.skipped_draws == 0, "stencil-only draws are not skipped (%llu)", (unsigned long long)r->stats.skipped_draws);
  /* Pass 2: cover where non-zero, zeroing. */
  g_regs[0x680] = 0x1111;
  g_regs[0x565] = 0;
  stencil_ops(0x4e1, OP_KEEP, OP_KEEP, OP_ZERO, FUNC_NOTEQUAL);
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  vertex(3, 1.0f, 1.0f, 1, 0, 0, 1);
  draw_arrays(r, 5, 4);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 10, 10), 255, 0, 0, 255), "non-zero count is covered");
  CHECK(rgba_is(pixel(RT, false, 60, 60), 0, 0, 255, 255), "zero count is not");
  const uint8_t *zt = g_gpu + (ZT - GPU_BASE);
  const uint32_t at10 = (uint32_t)block_linear_offset(10u * 4u, 10, RT_SIZE * 4u, 0);
  const uint32_t at60 = (uint32_t)block_linear_offset(60u * 4u, 60, RT_SIZE * 4u, 0);
  CHECK(zt[at10] == 0 && zt[at60] == 0, "stencil zeroed by the cover pass (%u %u)", zt[at10], zt[at60]);
  /* Depth bits were cleared? No - only stencil was cleared: they keep the
   * guest's bytes. */
  CHECK(zt[at10 + 3u] == 0xA5, "depth bytes untouched by a stencil-only clear");
  g_regs[0x4e0] = 0;
  g_regs[0x54e] = 0;
}

/* Under flip y with a negative y scale the stencil takes the back face's
 * state for a triangle the cull keeps as a front face (SSBU's title logo
 * mask: front write mask 0, back 0xff, REPLACE). */
#define OP_REPLACE 0x1e01u

static void test_stencil_flip_y(Raster3d *r) {
  base_state(RT, false, PS_OFFSET);
  g_regs[0x3f8] = (uint32_t)(ZT >> 32);
  g_regs[0x3f9] = (uint32_t)ZT;
  g_regs[0x3fa] = ZT_Z24S8;
  g_regs[0x3fb] = 0;
  g_regs[0x48a] = RT_SIZE;
  g_regs[0x48b] = RT_SIZE;
  g_regs[0x54e] = 1;
  raster3d_begin_submission(r);
  g_regs[0x368] = 0;
  g_regs[0x4e7] = 0xff;
  raster3d_clear(r, g_regs, &k_mem, 2u);
  g_regs[0x680] = 0;
  g_regs[0x4eb] = 0x10;           /* flip y */
  const float flipped = -(RT_SIZE / 2.0f);
  memcpy(&g_regs[0x281], &flipped, 4);
  g_regs[REG_FRONT_FACE_TEST] = FRONT_CCW_REG;
  g_regs[0x4e0] = 1;
  stencil_ops(0x4e1, OP_REPLACE, OP_REPLACE, OP_REPLACE, FUNC_ALWAYS);
  g_regs[0x4e5] = 1;
  g_regs[0x4e6] = 0xff;
  g_regs[0x4e7] = 0;              /* front: writes nothing */
  g_regs[0x565] = 1;
  stencil_ops(0x566, OP_REPLACE, OP_REPLACE, OP_REPLACE, FUNC_ALWAYS);
  g_regs[0x3d5] = 1;
  g_regs[0x3d6] = 0xff;           /* back: writes */
  g_regs[0x3d7] = 0xff;
  triangle(-1, -1, 1, -1, -1, 1);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  const uint8_t *zt = g_gpu + (ZT - GPU_BASE);
  const uint32_t at = (uint32_t)block_linear_offset(10u * 4u, 53, RT_SIZE * 4u, 0);
  CHECK(zt[at] == 1, "flip y, negative y scale: the back stencil state writes (%u)", zt[at]);
  const float scale = RT_SIZE / 2.0f;
  memcpy(&g_regs[0x281], &scale, 4);
  g_regs[0x4eb] = 0;
  g_regs[0x565] = 0;
  g_regs[0x4e0] = 0;
  g_regs[0x4e7] = 0xff;
  g_regs[0x680] = 0x1111;
  g_regs[0x54e] = 0;
}

/* DEPTH_WRITE without DEPTH_TEST writes nothing (GL's and Vulkan's rule):
 * MK8DX draws a full-screen quad that way between its depth pre-pass and
 * the passes that read the depth. With the test on (ALWAYS), the same
 * draw writes. */
static void test_depth_write_needs_test(Raster3d *r) {
  base_state(RT, false, PS_OFFSET);
  g_regs[0x3f8] = (uint32_t)(ZT >> 32);
  g_regs[0x3f9] = (uint32_t)ZT;
  g_regs[0x3fa] = ZT_Z24S8;
  g_regs[0x3fb] = 0;              /* block height 1 GOB */
  g_regs[0x48a] = RT_SIZE;
  g_regs[0x48b] = RT_SIZE;
  g_regs[0x54e] = 1;              /* zeta enabled */
  raster3d_begin_submission(r);
  memcpy(&g_regs[0x364], &(float){1.0f}, 4); /* depth clear value */
  raster3d_clear(r, g_regs, &k_mem, 1u);
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  vertex(3, 1.0f, 1.0f, 1, 0, 0, 1);
  g_regs[0x4b3] = 0;              /* depth test off */
  g_regs[0x4ba] = 1;              /* depth write on */
  draw_arrays(r, 5, 4);
  raster3d_flush(r, &k_mem);
  const uint8_t *zt = g_gpu + (ZT - GPU_BASE);
  const uint32_t at = (uint32_t)block_linear_offset(20u * 4u, 20, RT_SIZE * 4u, 0);
  uint8_t cleared[3];
  memcpy(cleared, zt + at + 1u, sizeof(cleared));
  CHECK(cleared[0] == 0xff && cleared[1] == 0xff && cleared[2] == 0xff, "depth keeps the clear without a depth test (%02x%02x%02x)",
        cleared[2], cleared[1], cleared[0]);
  raster3d_begin_submission(r);
  g_regs[0x4b3] = 1;              /* depth test on */
  g_regs[0x4c3] = FUNC_ALWAYS;
  draw_arrays(r, 5, 4);
  raster3d_flush(r, &k_mem);
  CHECK(memcmp(zt + at + 1u, cleared, sizeof(cleared)) != 0, "the same draw writes depth with the test on");
  g_regs[0x4b3] = 0;
  g_regs[0x4ba] = 0;
  g_regs[0x54e] = 0;
}

/* Polygon offset (SET_POLY_OFFSET_FILL + SET_DEPTH_BIAS): a flat quad
 * drawn again with a constant offset of 4 units lands 4 steps of the
 * 24-bit depth further; with the fill offset off, the bias registers do
 * nothing. Shadow passes rely on it (Animal Crossing's lit surfaces
 * speckled without it). */
static uint32_t depth24_at(uint32_t x, uint32_t y) {
  const uint8_t *zt = g_gpu + (ZT - GPU_BASE);
  const uint32_t at = (uint32_t)block_linear_offset(x * 4u, y, RT_SIZE * 4u, 0);
  return (uint32_t)zt[at + 1u] | (uint32_t)zt[at + 2u] << 8 | (uint32_t)zt[at + 3u] << 16;
}

/* test_window_positions with depth: stored as it is, not by the viewport's scale. One before
 * 0 is clamped or cut by PIXEL_MIN_Z, whatever the geometry clip. */
#define REG_CLIP_CONTROL_TEST 0x64fu
#define CLIP_XYZ_CUT_TEST (3u << 11)            /* the geometry is clipped in x, y and z; pixels out of range are cut */
#define CLIP_XYZ_CLAMP_TEST ((3u << 11) | 0x18u) /* ... or clamped, near and far */
static void depth_target(uint32_t height) {
  g_regs[0x3f8] = (uint32_t)(ZT >> 32);
  g_regs[0x3f9] = (uint32_t)ZT;
  g_regs[0x3fa] = ZT_Z24S8;
  g_regs[0x3fb] = 0;
  g_regs[0x48a] = RT_SIZE;
  g_regs[0x48b] = height;
  g_regs[0x54e] = 1;
  g_regs[0x4e7] = 0xffu;
}
static void test_window_depth(Raster3d *r) {
  static const struct {
    uint32_t clip;
    float z, want; /* want < 0: not drawn */
  } k_cases[] = {{CLIP_XYZ_CLAMP_TEST, 0.25f, 0.25f}, {CLIP_XYZ_CUT_TEST, 0.25f, 0.25f}, {CLIP_XYZ_CLAMP_TEST, -0.5f, 0.0f},
                 {CLIP_XYZ_CUT_TEST, -0.5f, -1.0f}};
  for (uint32_t i = 0; i < sizeof(k_cases) / sizeof(k_cases[0]); i++) {
    base_state(RT, false, PS_OFFSET);
    depth_target(RT_SIZE);
    raster3d_begin_submission(r);
    memcpy(&g_regs[0x364], &(float){1.0f}, 4);
    clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
    raster3d_clear(r, g_regs, &k_mem, 1u);
    g_regs[0x64b] = 0;
    g_regs[REG_CLIP_CONTROL_TEST] = k_cases[i].clip;
    g_regs[0x4b3] = g_regs[0x4ba] = 1;
    g_regs[0x4c3] = FUNC_ALWAYS;
    window_triangle(RT_SIZE * 2.0f);
    for (uint32_t v = 0; v < 3u; v++) putf(VERTICES + (uint64_t)g_vertex_stride * v + 8u, k_cases[i].z);
    draw_arrays(r, 4, 3);
    raster3d_flush(r, &k_mem);
    const bool drawn = k_cases[i].want >= 0.0f;
    const uint32_t got = depth24_at(20, 20), want = drawn ? (uint32_t)(k_cases[i].want * 0xffffff) : 0xffffffu;
    CHECK(rgba_is(pixel(RT, false, 20, 20), drawn ? 255 : 0, 0, drawn ? 0 : 255, 255), "depth %g in pixels, clip 0x%x: %s", (double)k_cases[i].z,
          k_cases[i].clip, drawn ? "drawn" : "cut");
    CHECK(got + 2u >= want && got <= want + 2u, "depth %g in pixels, clip 0x%x: stored %06x, not %06x", (double)k_cases[i].z, k_cases[i].clip,
          got, want);
  }
  g_regs[0x54e] = g_regs[0x4b3] = g_regs[0x4ba] = 0;
}

/* A colour and a depth target of different heights: a clear flips the
 * viewport clip about the line the draws after it do, whichever of the two
 * it clears. With the surface clip set, about its lower edge. */
#define UNEQUAL_LOW_TEST 48u
#define UNEQUAL_HIGH_TEST 72u
/* The scissor of a clear counts from the same line: with the depth target
 * the shorter one, an open scissor leaves the colour target's rows past it. */
static void test_window_origin_scissor_heights(Raster3d *r) {
  static const uint32_t k_rows[][2] = {{0, 0xffffu}, {ORIGIN_SCISSOR_Y0_TEST, ORIGIN_SCISSOR_Y1_TEST}}; /* first, end */
  for (uint32_t i = 0; i < sizeof(k_rows) / sizeof(k_rows[0]); i++) {
    origin_state(1u);
    depth_target(UNEQUAL_LOW_TEST);
    g_regs[REG_SURFACE_CLIP_H_TEST] = g_regs[REG_SURFACE_CLIP_H_TEST + 1u] = 0;
    raster3d_begin_submission(r);
    memcpy(&g_regs[0x364], &(float){1.0f}, 4);
    g_regs[0x43e] = 0;
    clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
    raster3d_clear(r, g_regs, &k_mem, 1u);
    g_regs[0x380] = 1u;
    g_regs[0x381] = RT_SIZE << 16;
    g_regs[0x382] = k_rows[i][1] << 16 | k_rows[i][0];
    g_regs[0x43e] = 0x100u;
    memcpy(&g_regs[0x364], &(float){0.0f}, 4);
    clear_to(r, 0.0f, 1.0f, 0.0f, 1.0f); /* the scissor's rows: green, depth 0 */
    raster3d_clear(r, g_regs, &k_mem, 1u);
    raster3d_flush(r, &k_mem);
    const uint32_t end = UNEQUAL_LOW_TEST - k_rows[i][0];
    const uint32_t top = k_rows[i][1] > UNEQUAL_LOW_TEST ? 0u : UNEQUAL_LOW_TEST - k_rows[i][1];
    uint32_t wrong = 0;
    for (uint32_t y = 0; y < RT_SIZE; y++) {
      const bool in = y >= top && y < end;
      wrong += !rgba_is(pixel(RT, false, 4, y), 0, in ? 255 : 0, in ? 0 : 255, 255);
      if (y < UNEQUAL_LOW_TEST) wrong += (depth24_at(4, y) == 0) != in;
    }
    CHECK(!wrong, "scissor from row %u, unequal heights: %u rows cleared wrong", k_rows[i][0], wrong);
  }
  g_regs[0x4eb] = g_regs[0x43e] = g_regs[0x54e] = g_regs[0x380] = 0;
}
static void test_window_origin_heights(Raster3d *r) {
  static const struct {
    uint32_t depth_rows, surface_clip, lines; /* lines: the rows the origin counts from */
  } k_cases[] = {{UNEQUAL_HIGH_TEST, 0, RT_SIZE}, {UNEQUAL_HIGH_TEST, RT_SIZE, RT_SIZE}, {UNEQUAL_LOW_TEST, 0, UNEQUAL_LOW_TEST},
                 {UNEQUAL_LOW_TEST, UNEQUAL_LOW_TEST, UNEQUAL_LOW_TEST}, {RT_SIZE, UNEQUAL_LOW_TEST, UNEQUAL_LOW_TEST}};
  for (uint32_t i = 0; i < sizeof(k_cases) / sizeof(k_cases[0]); i++) {
    origin_state(1u);
    depth_target(k_cases[i].depth_rows);
    g_regs[REG_SURFACE_CLIP_H_TEST] = k_cases[i].surface_clip ? RT_SIZE << 16 : 0u;
    g_regs[REG_SURFACE_CLIP_H_TEST + 1u] = k_cases[i].surface_clip << 16;
    const uint32_t top = k_cases[i].lines - ORIGIN_VIEW_TEST;
    raster3d_begin_submission(r);
    memcpy(&g_regs[0x364], &(float){1.0f}, 4);
    g_regs[0x43e] = 0;
    clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
    raster3d_clear(r, g_regs, &k_mem, 1u);
    g_regs[0x43e] = 0x1000u;
    memcpy(&g_regs[0x364], &(float){0.0f}, 4);
    clear_to(r, 0.0f, 1.0f, 0.0f, 1.0f); /* the viewport clip's rows: green, depth 0 */
    raster3d_clear(r, g_regs, &k_mem, 1u);
    raster3d_flush(r, &k_mem);
    uint32_t wrong = 0;
    for (uint32_t y = 0; y < RT_SIZE; y++) {
      const bool in = y >= top && y < top + ORIGIN_VIEW_TEST;
      wrong += !rgba_is(pixel(RT, false, 4, y), 0, in ? 255 : 0, in ? 0 : 255, 255);
      if (y < k_cases[i].depth_rows) wrong += (depth24_at(4, y) == 0) != in;
    }
    CHECK(!wrong, "heights case %u: %u rows cleared wrong", i, wrong);
    g_regs[0x4b3] = 1;
    g_regs[0x4c3] = FUNC_ALWAYS; /* the draw: over exactly the rows cleared */
    draw_arrays(r, 5, 4);
    raster3d_flush(r, &k_mem);
    wrong = 0;
    for (uint32_t y = 0; y < RT_SIZE; y++) {
      const bool in = y >= top && y < top + ORIGIN_VIEW_TEST;
      wrong += !rgba_is(pixel(RT, false, 4, y), in ? 255 : 0, 0, in ? 0 : 255, 255);
    }
    CHECK(!wrong, "heights case %u: %u rows drawn wrong", i, wrong);
    g_regs[0x4b3] = 0;
  }
  g_regs[0x4eb] = g_regs[0x43e] = g_regs[0x54e] = 0;
}

/* A pixel program's depth output register: past its colour outputs and the
 * sample mask's reserved register - R1 with no colour (Tears of the
 * Kingdom's light-tile depth). In both renderers. */
static void test_depth_output(Raster3d *r) {
  base_state(RT, false, PS_DEPTH_OUT_OFFSET);
  g_regs[0x680] = 0; /* no colour written */
  g_regs[0x3f8] = (uint32_t)(ZT >> 32);
  g_regs[0x3f9] = (uint32_t)ZT;
  g_regs[0x3fa] = ZT_Z24S8;
  g_regs[0x3fb] = 0;
  g_regs[0x48a] = RT_SIZE;
  g_regs[0x48b] = RT_SIZE;
  g_regs[0x54e] = 1;
  raster3d_begin_submission(r);
  memcpy(&g_regs[0x364], &(float){1.0f}, 4);
  raster3d_clear(r, g_regs, &k_mem, 1u);
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  vertex(3, 1.0f, 1.0f, 1, 0, 0, 1);
  g_regs[0x4b3] = 1;
  g_regs[0x4ba] = 1;
  g_regs[0x4c3] = FUNC_ALWAYS;
  draw_arrays(r, 5, 4);
  raster3d_flush(r, &k_mem);
  const uint32_t z = depth24_at(20, 20), want = (uint32_t)(0.75 * 0xffffff);
  CHECK(z + 2u >= want && z <= want + 2u, "depth output from R1: 0x%06x (0x%06x wanted)", z, want);
  g_regs[0x4b3] = 0;
  g_regs[0x4ba] = 0;
  g_regs[0x54e] = 0;
  /* The WGSL writes frag_depth from R1 too. */
  static Sm_Program prog;
  const uint32_t bytes = SM_SPH_BYTES + 8u * 8u;
  sm_program_decode(g_gpu + (PROGRAM_REGION - GPU_BASE) + PS_DEPTH_OUT_OFFSET, bytes, PROGRAM_REGION + PS_DEPTH_OUT_OFFSET,
                    &prog);
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&prog, &desc, WGSL_BASE_VARYINGS);
  static char text[1 << 18];
  const Wgsl_Result res = wgsl_translate(&prog, &desc, text, sizeof(text));
  CHECK(res.ok && strstr(text, "fo.depth = F(r1)") != NULL, "WGSL depth output from R1 (%s)", res.ok ? "translated" : res.reason);
}

static void test_depth_bias(Raster3d *r) {
  base_state(RT, false, PS_OFFSET);
  g_regs[0x3f8] = (uint32_t)(ZT >> 32);
  g_regs[0x3f9] = (uint32_t)ZT;
  g_regs[0x3fa] = ZT_Z24S8;
  g_regs[0x3fb] = 0;
  g_regs[0x48a] = RT_SIZE;
  g_regs[0x48b] = RT_SIZE;
  g_regs[0x54e] = 1;
  g_regs[0x4b3] = 1;
  g_regs[0x4ba] = 1;
  g_regs[0x4c3] = FUNC_ALWAYS;
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  vertex(3, 1.0f, 1.0f, 1, 0, 0, 1);
  raster3d_begin_submission(r);
  draw_arrays(r, 5, 4);
  raster3d_flush(r, &k_mem);
  const uint32_t plain = depth24_at(20, 20);
  memcpy(&g_regs[0x56f], &(float){4.0f}, 4); /* SET_DEPTH_BIAS */
  raster3d_begin_submission(r);
  draw_arrays(r, 5, 4);
  raster3d_flush(r, &k_mem);
  CHECK(depth24_at(20, 20) == plain, "bias registers alone change nothing (%06x vs %06x)", depth24_at(20, 20), plain);
  g_regs[0x372] = 1; /* SET_POLY_OFFSET_FILL */
  raster3d_begin_submission(r);
  draw_arrays(r, 5, 4);
  raster3d_flush(r, &k_mem);
  const uint32_t biased = depth24_at(20, 20);
  CHECK(biased >= plain + 3u && biased <= plain + 5u, "a 4-unit offset moves depth 4 steps (%06x -> %06x)", plain, biased);
  g_regs[0x372] = 0;
  g_regs[0x56f] = 0;
  g_regs[0x4b3] = 0;
  g_regs[0x4ba] = 0;
  g_regs[0x54e] = 0;
}

/* Derivatives through the rasterizer's quads: u = x and v = y in pixels,
 * so dFdx(u) = dFdy(v) = 1 and dFdy(u) = 0 at every covered pixel -
 * including along the diagonal edge, whose quads need helper lanes. A
 * flat triangle's derivatives are exactly zero. */
static void test_derivatives(Raster3d *r) {
  base_state(RT, false, PS_DERIV_OFFSET);
  raster3d_begin_submission(r);
  clear_to(r, 0, 1, 0, 1);
  vertex(0, -1.0f, -1.0f, 0.0f, 0.0f, 0, 1);
  vertex(1, 1.0f, -1.0f, 64.0f, 0.0f, 0, 1);
  vertex(2, -1.0f, 1.0f, 0.0f, 64.0f, 0, 1);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  uint32_t covered = 0, wrong = 0;
  for (uint32_t y = 0; y < RT_SIZE; y++)
    for (uint32_t x = 0; x < RT_SIZE; x++) {
      const uint8_t *p = pixel(RT, false, x, y);
      if (rgba_is(p, 0, 255, 0, 255)) continue; /* the clear colour: not covered */
      covered++;
      if (!rgba_is(p, 255, 0, 255, 255)) wrong++;
    }
  CHECK(covered == 64u * 63u / 2u && wrong == 0, "derivatives: %u covered, %u wrong", covered, wrong);
  /* Flat: every input constant -> derivatives 0 -> (0, 0, 0, 1). */
  raster3d_begin_submission(r);
  vertex(0, -1.0f, -1.0f, -5.0f, -7.0f, 0, 1); /* negative: a stale neighbour shows as a positive slope */
  vertex(1, 1.0f, -1.0f, -5.0f, -7.0f, 0, 1);
  vertex(2, -1.0f, 1.0f, -5.0f, -7.0f, 0, 1);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 10, 10), 0, 0, 0, 255), "flat triangle: zero derivatives %08x", *(const uint32_t *)(const void *)pixel(RT, false, 10, 10));
}

/* Pixel work is split over row bands (raster3d_set_workers): the output
 * must not depend on the worker count. One draw of overlapping, blended
 * triangles (order-sensitive) queues more than the parallel threshold,
 * then the derivative program (2x2 quads across band edges) draws over
 * half of it. */
static uint32_t render_scene(Raster3d *r, uint32_t workers, uint8_t out[RT_SIZE * RT_SIZE * 4u]) {
  raster3d_set_workers(r, workers);
  const uint64_t pixels_before = r->stats.pixels;
  base_state(RT, false, PS_OFFSET);
  raster3d_begin_submission(r);
  clear_to(r, 0.1f, 0.2f, 0.3f, 1.0f);
  g_regs[0x4d8] = 1; /* src alpha / one-minus-src alpha */
  g_regs[0x4d0] = 0x8006; g_regs[0x4d1] = 0x4302; g_regs[0x4d2] = 0x4303;
  g_regs[0x4d3] = 0x8006; g_regs[0x4d4] = 0x4302; g_regs[0x4d6] = 0x4303;
  for (uint32_t t = 0; t < 8u; t++) {
    const float k = (float)t / 8.0f;
    vertex(3u * t + 0u, -1.0f + k * 0.2f, -1.0f, k, 1.0f - k, 0.5f, 0.6f);
    vertex(3u * t + 1u, 1.0f, -1.0f + k * 0.3f, 1.0f - k, k, 0.25f, 0.4f);
    vertex(3u * t + 2u, -1.0f + k, 1.0f, 0.5f, k, 1.0f - k, 0.7f);
  }
  draw_arrays(r, 4, 24);
  base_state(RT, false, PS_DERIV_OFFSET);
  vertex(0, -1.0f, -1.0f, 0.0f, 0.0f, 0, 1);
  vertex(1, 1.0f, -1.0f, 64.0f, 0.0f, 0, 1);
  vertex(2, -1.0f, 1.0f, 0.0f, 64.0f, 0, 1);
  draw_arrays(r, 4, 3); /* the upper-left half; the blended scene shows in the rest */
  raster3d_flush(r, &k_mem);
  memcpy(out, g_gpu + (RT - GPU_BASE), RT_SIZE * RT_SIZE * 4u);
  return (uint32_t)(r->stats.pixels - pixels_before);
}

static void test_worker_count_invariance(Raster3d *r) {
  static uint8_t serial[RT_SIZE * RT_SIZE * 4u], parallel[RT_SIZE * RT_SIZE * 4u];
  const uint32_t serial_pixels = render_scene(r, 1u, serial);
  CHECK(r->workers.count == 1u, "serial renderer");
  CHECK(serial_pixels > 4096u, "the scene is big enough to go parallel (%u pixels)", serial_pixels);
  static const uint32_t counts[] = {4u, 3u};
  for (uint32_t i = 0; i < sizeof(counts) / sizeof(counts[0]); i++) {
    const uint32_t pixels = render_scene(r, counts[i], parallel);
    CHECK(pixels == serial_pixels, "%u workers: %u pixels, serial %u", r->workers.count, pixels, serial_pixels);
    CHECK(memcmp(serial, parallel, sizeof(serial)) == 0, "%u workers: identical image", r->workers.count);
  }
  raster3d_set_workers(r, workers_default_count());
}

/* ---- GPU mode: the vertex stage on the GPU ------------------------- */

#define GPU_RING_BYTES (1u << 20)
#define SEEN_INDICES 12u
#define TOPOLOGY_STRIP_TEST 5u /* Maxwell TRIANGLE_STRIP */
#define STRIP_TEST_VERTICES 6u
#define STRIP_TEST_TRIANGLES (STRIP_TEST_VERTICES - 2u)
#define STRIP_TEST_INDICES (3u * STRIP_TEST_TRIANGLES)
#define REG_PROVOKING_VERTEX_TEST 0x5a1u
#define REG_PRIMITIVE_RESTART_TEST 0x591u /* ... and the restart index after it */
#define RESTART_TEST_INDEX 0xFFFFu
/* An indexed strip with a restart, and its triangles as the assembler
 * gives them, the provoking (first) vertex first. Every other one is
 * flipped by swapping its last two: triangle i's provoking vertex is i
 * under PROVOKING_VERTEX FIRST (Vulkan's {i, i + 2, i + 1}). This list held
 * {2, 1, 3}, the winding right but vertex 2 provoking. */
#define STRIP_RESTART_IDS 9u
#define STRIP_RESTART_LIST 12u
static const uint32_t g_strip_restart_ids[STRIP_RESTART_IDS] = {0, 1, 2, 3, RESTART_TEST_INDEX, 2, 3, 4, 5};
static const uint32_t g_strip_restart_list[STRIP_RESTART_LIST] = {0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4};
#define TOPOLOGY_POINTS_TEST 0u
#define REG_BLEND_ENABLE_TEST 0x4d8u /* raster3d.c REG_BLEND_ENABLE, one word per target */
#define REG_POINT_SIZE_TEST 0x546u /* raster3d.c REG_POINT_SIZE (f32) */

static _Alignas(64) uint8_t g_stream_header[GPU_STREAM_HEADER_BYTES]; /* atomics: an unaligned header faults on ARM64 */
static uint64_t g_stream_ring[GPU_RING_BYTES / 8u];

/* test_gpu_big_target: the uploaded rows against the pattern in guest memory. */
#define BIG_WIDTH 2560u /* Kirby and the Forgotten Land's menu board */
#define BIG_HEIGHT 1376u
#define BIG_ROW (BIG_WIDTH * 4u)
#define BIG_BLOCK_HEIGHT_LOG2 1u /* base_state's */
static uint32_t g_big_rows, g_big_wrong;
static uint32_t big_texel(uint32_t x, uint32_t y) { return 0xff000000u | (y << 12) | x; }
static void big_check_rows(const Gpu_Rec_Texture_Write *w, const uint8_t *rows) {
  if (w->width != BIG_WIDTH || w->bytes_per_row != BIG_ROW) return;
  for (uint32_t y = 0; y < w->height; y++)
    for (uint32_t x = 0; x < BIG_WIDTH; x++) {
      uint32_t v;
      memcpy(&v, rows + (size_t)y * BIG_ROW + x * 4u, sizeof(v));
      g_big_wrong += v != big_texel(x, w->y + y);
    }
  g_big_rows += w->height;
}

/* What else a test checks of each TEXTURE_WRITE (NULL: nothing). */
static void (*g_write_check)(const Gpu_Rec_Texture_Write *w, const uint8_t *rows);

typedef struct Seen_Draw {
  uint32_t count;
  Gpu_Rec_Draw last;
  uint32_t raw[12]; /* the last draw's first vertex: ids, then two input vectors (0: it brings none) */
  uint32_t indices[SEEN_INDICES];
  uint32_t index_count; /* of the indices in its record: none when they are pooled */
  uint32_t last_index; /* the record's last index (0: none) */
  uint32_t unpulled; /* draws of a vertex stage with fetched inputs (no GPU_DRAW_VERTEX_PULL) */
  bool vertex_shader;
  uint32_t data_bytes;          /* the data binding (constants, constant buffers, pulled streams) */
  /* Stream version 6: compute and the buffers mirroring guest memory. */
  bool compute_shader;
  uint32_t computes, buffer_creates, buffer_writes;
  uint32_t buffer_copies, buffer_destroys;
  Gpu_Rec_Buffer_Copy buffer_copy; /* the last one */
  uint32_t unread_writes; /* of buffer_writes: GPU_BUFFER_WRITE_UNREAD */
  uint32_t resident_binding;    /* the last draw's BUFFER binding (its buffer id), 0: none */
  uint32_t buffer_slot, buffer_flags; /* ... its binding number and flags (stream version 14) */
  uint32_t writable_buffers; /* the last draw's BUFFER bindings with GPU_BIND_WRITABLE */
  /* Stream version 8: compressed textures uploaded as they are. */
  uint32_t last_texture_format, level_writes;
  uint32_t last_texture_width, last_texture_height;
  Gpu_Rec_Texture_Write_Level first_level_write;
  uint8_t first_level_bytes[16];
  /* Stream version 9: the pool holding draws' constant buffers and global memory. */
  uint32_t pool_writes, pool_wraps;
  uint32_t pool_writes_before_last; /* POOL_WRITEs between the previous draw and the last one */
  /* Stream version 11: render targets re-described over the same bytes. */
  uint32_t reinterprets, reinterpret_src, reinterpret_dst;
  uint32_t texture_writes, last_texture_id, destroyed_id;
  uint32_t gathers_created, destroys; /* TEXTURE_CREATEs of more than one level or layer; TEXTURE_DESTROYs */
  Gpu_Rec_Texture_Write last_write;
  uint32_t write_layers;         /* bit per TEXTURE_WRITE destination layer */
  uint8_t first_write_bytes[16]; /* the first TEXTURE_WRITE's first texels */
  uint32_t image_id, image_slot, image_row_bytes; /* the last draw's IMAGE binding (stream version 27), 0: none */
  uint32_t sampled_id; /* ... its last TEXTURE binding's texture */
  uint32_t samplers; /* the last draw's hardware samplers (GPU_BIND_SAMPLER) */
  uint32_t textures, texture_slot, sampler_slot; /* ... its TEXTURE bindings; the last ones' binding numbers */
  uint32_t compute_samplers, compute_texture_flags; /* the dispatches', the last one's */
  uint32_t sampler_state, texture_flags; /* ... the last one's state, its last texture binding's GPU_BIND_* flags */
  /* Stream version 12: copies into layers and levels (gathered cube maps). */
  uint32_t copies, copy_layers, copy_levels; /* bit per destination layer / level */
  uint32_t last_texture_levels;
  Gpu_Rec_Copy last_copy;
} Seen_Draw;
#define SEEN_DATA_BYTES (256u * 1024u)
static uint8_t g_seen_data[SEEN_DATA_BYTES];
/* How often two words went up in BUFFER_WRITEs. */
static uint32_t g_watched_words[2], g_watched_uploads[2];
static uint8_t g_seen_pool[GPU_POOL_BYTES]; /* what the POOL_WRITEs built */
static uint32_t g_pool_writes_since_draw;

/* The last COMPUTE record and its data; every record as it came, for
 * tools/stream-out-vectors.mjs (g_record_file: u32 type, u32 bytes, payload). */
static Gpu_Rec_Compute g_seen_compute;
/* What a dispatch's constants may hold here: the fixed words, then constant and uniform buffers. */
#define SEEN_COMPUTE_WORDS (WGSL_DRAW_CONSTANT_WORDS + 0x4000u)
static uint32_t g_seen_compute_data[SEEN_COMPUTE_WORDS];
static uint32_t g_seen_compute_buffer;
/* The last dispatch's last GPU_BIND_STORE: the texture, and its slices' targets. */
#define SEEN_SLICES 8u
static uint32_t g_seen_store_id, g_seen_store_count, g_seen_store[SEEN_SLICES], g_seen_stores;
static Gpu_Rec_Buffer_Write g_seen_buffer_write;
static FILE *g_record_file;
static void (*g_level_check)(const Gpu_Rec_Texture_Write_Level *w, const uint8_t *rows);

/* What the consumer's buffers hold, for a test that sets g_shadow: the first
 * word of each 256 bytes, in the buffer of each id. */
#define SHADOW_BUFFERS 64u /* by id, modulo */
#define SHADOW_BLOCK_BYTES 256u
#define SHADOW_BLOCKS ((8u << 20) / SHADOW_BLOCK_BYTES)
typedef struct Shadow {
  uint32_t id[SHADOW_BUFFERS];
  uint32_t word[SHADOW_BUFFERS][SHADOW_BLOCKS];
} Shadow;
static Shadow *g_shadow;

static void shadow_record(const Gpu_Stream_Record *rec) {
  if (rec->type == GPU_REC_BUFFER_CREATE) {
    uint32_t id;
    memcpy(&id, rec->payload, sizeof(id));
    g_shadow->id[id % SHADOW_BUFFERS] = id;
    memset(g_shadow->word[id % SHADOW_BUFFERS], 0, sizeof(g_shadow->word[0]));
  } else if (rec->type == GPU_REC_BUFFER_DESTROY) {
    uint32_t id;
    memcpy(&id, rec->payload, sizeof(id));
    g_shadow->id[id % SHADOW_BUFFERS] = 0;
  } else if (rec->type == GPU_REC_BUFFER_WRITE) {
    Gpu_Rec_Buffer_Write w;
    memcpy(&w, rec->payload, sizeof(w));
    CHECK(g_shadow->id[w.id % SHADOW_BUFFERS] == w.id, "a write to a live buffer (%u)", w.id);
    for (uint32_t at = 0; at < w.bytes; at += SHADOW_BLOCK_BYTES)
      memcpy(&g_shadow->word[w.id % SHADOW_BUFFERS][(w.offset + at) / SHADOW_BLOCK_BYTES], rec->payload + sizeof(w) + at, sizeof(uint32_t));
  } else if (rec->type == GPU_REC_BUFFER_COPY) {
    Gpu_Rec_Buffer_Copy c;
    memcpy(&c, rec->payload, sizeof(c));
    CHECK(g_shadow->id[c.source % SHADOW_BUFFERS] == c.source && g_shadow->id[c.destination % SHADOW_BUFFERS] == c.destination,
          "a copy between live buffers (%u -> %u)", c.source, c.destination);
    memcpy(&g_shadow->word[c.destination % SHADOW_BUFFERS][c.destination_offset / SHADOW_BLOCK_BYTES],
           &g_shadow->word[c.source % SHADOW_BUFFERS][c.source_offset / SHADOW_BLOCK_BYTES],
           c.bytes / SHADOW_BLOCK_BYTES * sizeof(uint32_t));
  }
}

static void stream_drain(Seen_Draw *seen) {
  Gpu_Stream_Record rec;
  while (gpu_stream_read(g_stream_header, &rec)) {
    if (g_shadow) shadow_record(&rec);
    if (g_record_file) {
      const uint32_t head[2] = {rec.type, (uint32_t)rec.payload_bytes};
      fwrite(head, sizeof(head), 1, g_record_file);
      fwrite(rec.payload, rec.payload_bytes, 1, g_record_file);
    }
    if (rec.type == GPU_REC_TEXTURE_CREATE) {
      Gpu_Rec_Texture_Create c;
      memcpy(&c, rec.payload, sizeof(c));
      seen->last_texture_format = c.format;
      seen->last_texture_width = c.width;
      seen->last_texture_height = c.height;
      seen->last_texture_id = c.id;
      seen->last_texture_levels = c.levels;
      seen->gathers_created += c.levels > 1u || c.layers > 1u;
    }
    if (rec.type == GPU_REC_COPY && rec.payload_bytes >= sizeof(Gpu_Rec_Copy)) {
      Gpu_Rec_Copy c;
      memcpy(&c, rec.payload, sizeof(c));
      seen->copies++;
      seen->last_copy = c;
      seen->copy_layers |= 1u << (c.dst_layer & 31u);
      seen->copy_levels |= 1u << (c.dst_level & 31u);
    }
    if (rec.type == GPU_REC_TEXTURE_WRITE) {
      if (!seen->texture_writes && rec.payload_bytes >= sizeof(Gpu_Rec_Texture_Write) + 16u)
        memcpy(seen->first_write_bytes, rec.payload + sizeof(Gpu_Rec_Texture_Write), 16u);
      seen->texture_writes++;
      Gpu_Rec_Texture_Write w;
      memcpy(&w, rec.payload, sizeof(w));
      seen->last_write = w;
      if (g_big) big_check_rows(&w, rec.payload + sizeof(w));
      if (g_write_check) g_write_check(&w, rec.payload + sizeof(w));
      seen->write_layers |= 1u << (w.layer & 31u);
    }
    if (rec.type == GPU_REC_TEXTURE_DESTROY) {
      memcpy(&seen->destroyed_id, rec.payload, sizeof(uint32_t));
      seen->destroys++;
    }
    if (rec.type == GPU_REC_TEXTURE_REINTERPRET) {
      seen->reinterprets++;
      memcpy(&seen->reinterpret_src, rec.payload, sizeof(uint32_t));
      memcpy(&seen->reinterpret_dst, rec.payload + sizeof(uint32_t), sizeof(uint32_t));
    }
    if (rec.type == GPU_REC_TEXTURE_WRITE_LEVEL && rec.payload_bytes >= sizeof(Gpu_Rec_Texture_Write_Level) + 16u) {
      if (g_level_check) {
        Gpu_Rec_Texture_Write_Level w;
        memcpy(&w, rec.payload, sizeof(w));
        g_level_check(&w, rec.payload + sizeof(w));
      }
      if (!seen->level_writes++) {
        memcpy(&seen->first_level_write, rec.payload, sizeof(seen->first_level_write));
        memcpy(seen->first_level_bytes, rec.payload + sizeof(Gpu_Rec_Texture_Write_Level), 16u);
      }
    }
    if (rec.type == GPU_REC_SHADER && rec.payload_bytes > 8u) {
      const char *text = (const char *)rec.payload + 8u;
      const size_t length = rec.payload_bytes - 8u;
      /* RASTER3D_TEST_WGSL=DIR: every shader sent, for tools/validate-wgsl.mjs. */
      if (getenv("RASTER3D_TEST_WGSL")) {
        static unsigned shader_files;
        char path[512];
        snprintf(path, sizeof(path), "%s/s%03u.wgsl", getenv("RASTER3D_TEST_WGSL"), shader_files++);
        FILE *f = fopen(path, "w");
        if (f) {
          fwrite(text, 1, length, f);
          fclose(f);
        }
      }
      static const char k_entry[] = "@vertex fn vs(vin: VIn)";
      const size_t n = sizeof(k_entry) - 1u;
      for (size_t i = 0; i + n <= length && !seen->vertex_shader; i++)
        seen->vertex_shader = memcmp(text + i, k_entry, n) == 0;
      static const char k_compute[] = "@compute @workgroup_size";
      for (size_t i = 0; i + sizeof(k_compute) - 1u <= length && !seen->compute_shader; i++)
        seen->compute_shader = memcmp(text + i, k_compute, sizeof(k_compute) - 1u) == 0;
    }
    if (rec.type == GPU_REC_POOL_WRITE && rec.payload_bytes >= sizeof(Gpu_Rec_Pool_Write)) {
      Gpu_Rec_Pool_Write w;
      memcpy(&w, rec.payload, sizeof(w));
      if (w.offset + w.bytes <= GPU_POOL_BYTES && sizeof(w) + w.bytes <= rec.payload_bytes)
        memcpy(g_seen_pool + w.offset, rec.payload + sizeof(w), w.bytes);
      seen->pool_writes++;
      if (w.flags & GPU_POOL_WRAP) seen->pool_wraps++;
      g_pool_writes_since_draw++;
    }
    if (rec.type == GPU_REC_COMPUTE) {
      seen->computes++;
      Gpu_Rec_Compute compute;
      memcpy(&compute, rec.payload, sizeof(compute));
      g_seen_compute = compute;
      const uint8_t *b = rec.payload + sizeof(compute);
      for (uint32_t i = 0; i < compute.binding_count; i++) {
        Gpu_Rec_Binding binding;
        memcpy(&binding, b, sizeof(binding));
        if (binding.kind == GPU_BIND_DATA) {
          CHECK(binding.bytes <= sizeof(g_seen_compute_data), "a dispatch's constants fit the test's copy (%u bytes)", binding.bytes);
          memcpy(g_seen_compute_data, b + sizeof(binding),
                 binding.bytes < sizeof(g_seen_compute_data) ? binding.bytes : sizeof(g_seen_compute_data));
        }
        if (binding.kind == GPU_BIND_BUFFER) g_seen_compute_buffer = binding.texture_id;
        if (binding.kind == GPU_BIND_STORE) {
          CHECK(binding.bytes <= sizeof(g_seen_store) && binding.binding == WGSL_CS_IMAGE_BINDING_BASE,
                "a dispatch's image: %u bytes of targets at %u", binding.bytes, binding.binding);
          g_seen_stores++;
          g_seen_store_id = binding.texture_id;
          g_seen_store_count = binding.bytes / 4u;
          memcpy(g_seen_store, b + sizeof(binding), binding.bytes);
        }
        b += sizeof(binding) + (binding.kind == GPU_BIND_DATA || binding.kind == GPU_BIND_STORE ? binding.bytes : 0u);
        if (binding.kind == GPU_BIND_TEXTURE) seen->compute_texture_flags = binding.bytes;
        if (binding.kind == GPU_BIND_SAMPLER) seen->compute_samplers++;
      }
    }
    if (rec.type == GPU_REC_BUFFER_CREATE) seen->buffer_creates++;
    if (rec.type == GPU_REC_BUFFER_DESTROY) seen->buffer_destroys++;
    if (rec.type == GPU_REC_BUFFER_COPY) {
      memcpy(&seen->buffer_copy, rec.payload, sizeof(seen->buffer_copy));
      seen->buffer_copies++;
    }
    if (rec.type == GPU_REC_BUFFER_WRITE) {
      Gpu_Rec_Buffer_Write w;
      memcpy(&w, rec.payload, sizeof(w));
      seen->buffer_writes++;
      g_seen_buffer_write = w;
      for (uint32_t at = (uint32_t)sizeof(w); at + 4u <= rec.payload_bytes; at += 4u) {
        uint32_t word = 0;
        memcpy(&word, rec.payload + at, sizeof(word));
        for (uint32_t i = 0; i < 2u; i++) g_watched_uploads[i] += word == g_watched_words[i];
      }
      if (w.flags & GPU_BUFFER_WRITE_UNREAD) seen->unread_writes++;
    }
    if (rec.type == GPU_REC_DRAW) {
      memcpy(&seen->last, rec.payload, sizeof(Gpu_Rec_Draw));
      seen->count++;
      seen->unpulled += seen->last.vs_shader_id && !(seen->last.flags & GPU_DRAW_VERTEX_PULL);
      seen->pool_writes_before_last = g_pool_writes_since_draw;
      g_pool_writes_since_draw = 0;
      Gpu_Rec_Binding data;
      memcpy(&data, rec.payload + sizeof(Gpu_Rec_Draw), sizeof(data));
      seen->data_bytes = data.bytes < SEEN_DATA_BYTES ? data.bytes : SEEN_DATA_BYTES;
      memcpy(g_seen_data, rec.payload + sizeof(Gpu_Rec_Draw) + sizeof(data), seen->data_bytes);
      seen->resident_binding = 0;
      seen->writable_buffers = 0;
      seen->samplers = seen->sampler_state = seen->texture_flags = 0;
      seen->textures = seen->texture_slot = seen->sampler_slot = 0;
      seen->image_id = seen->image_slot = seen->image_row_bytes = seen->sampled_id = 0;
      const uint8_t *b = rec.payload + sizeof(Gpu_Rec_Draw) + sizeof(data) + data.bytes;
      for (uint32_t i = 1; i < seen->last.binding_count; i++, b += sizeof(Gpu_Rec_Binding)) {
        Gpu_Rec_Binding other;
        memcpy(&other, b, sizeof(other));
        if (other.kind == GPU_BIND_BUFFER) {
          seen->resident_binding = other.texture_id;
          seen->buffer_slot = other.binding;
          seen->buffer_flags = other.bytes;
          seen->writable_buffers += other.bytes == GPU_BIND_WRITABLE;
        }
        if (other.kind == GPU_BIND_TEXTURE) {
          seen->texture_flags = other.bytes;
          seen->textures++;
          seen->texture_slot = other.binding;
          seen->sampled_id = other.texture_id;
        }
        if (other.kind == GPU_BIND_IMAGE) {
          seen->image_id = other.texture_id;
          seen->image_slot = other.binding;
          seen->image_row_bytes = other.bytes;
        }
        if (other.kind == GPU_BIND_SAMPLER) {
          seen->samplers++;
          seen->sampler_slot = other.binding;
          seen->sampler_state = other.texture_id;
        }
      }
      /* Bindings: the data binding's bytes follow it; vertices come last. */
      const uint32_t vertex_bytes = seen->last.vs_shader_id ? 16u * (1u + seen->last.vertex_input_count) : 0u;
      /* A pulled draw brings no vertices and a pooled one no indices: what
       * lies behind the record is not this draw's, and may be past the ring. */
      const uint32_t indices = (seen->last.flags & GPU_DRAW_POOLED_INDICES) ? 0u : seen->last.index_count;
      const uint32_t index_bytes = indices * 4u;
      /* Records are padded to 8 bytes after the indices. */
      const uint32_t tail = seen->last.vertex_count * vertex_bytes + index_bytes + (8u - index_bytes % 8u) % 8u;
      memset(seen->raw, 0, sizeof(seen->raw));
      memset(seen->indices, 0, sizeof(seen->indices));
      seen->index_count = seen->last_index = 0;
      if (vertex_bytes && tail <= rec.payload_bytes) {
        const uint8_t *vertices = rec.payload + rec.payload_bytes - tail;
        const uint8_t *ids = vertices + seen->last.vertex_count * vertex_bytes;
        if (seen->last.vertex_count) memcpy(seen->raw, vertices, vertex_bytes < sizeof(seen->raw) ? vertex_bytes : sizeof(seen->raw));
        seen->index_count = indices < SEEN_INDICES ? indices : SEEN_INDICES;
        memcpy(seen->indices, ids, seen->index_count * 4u);
        if (indices) memcpy(&seen->last_index, ids + index_bytes - 4u, 4u);
      }
    }
    gpu_stream_consume(g_stream_header, &rec);
  }
}

static void stream_wait(void *user, volatile int32_t *word, int32_t expected) {
  (void)word;
  (void)expected;
  stream_drain((Seen_Draw *)user);
}

/* Bytes no draw sends, in the whole ring: read from behind a record, they show. */
#define RING_POISON 0xa5
static void ring_poison(void) { memset(g_stream_ring, RING_POISON, sizeof(g_stream_ring)); }
static bool no_vertex_seen(const Seen_Draw *seen) {
  uint32_t any = 0;
  for (uint32_t i = 0; i < sizeof(seen->raw) / sizeof(seen->raw[0]); i++) any |= seen->raw[i];
  return any == 0;
}

/* The 32-bit word at byte `offset` of the last draw's pooled pixel-stage
 * constant buffer `slot` (its pool offset is in the data's CBUF_TABLE). */
static uint32_t pooled_cbuf_word(uint32_t slot, uint32_t offset) {
  uint32_t at = 0, word = 0;
  memcpy(&at, g_seen_data + 4u * (WGSL_DRAW_CBUF_TABLE + 2u * slot), sizeof(at));
  at *= 4u; /* the table holds word offsets */
  if (at + offset + 4u <= GPU_POOL_BYTES) memcpy(&word, g_seen_pool + at + offset, sizeof(word));
  return word;
}

/* Float `index` of the pixel stage's first storage buffer, as pooled. */
static float pooled_ps_global(uint32_t index) {
  uint32_t desc[WGSL_GLOBAL_WORDS];
  float value = 0.0f;
  memcpy(desc, g_seen_data + 4u * WGSL_DRAW_PS_GLOBALS, sizeof(desc));
  if (desc[3] + 4u * (index + 1u) <= GPU_POOL_BYTES) memcpy(&value, g_seen_pool + desc[3] + 4u * index, sizeof(value));
  return value;
}

/* One culled-state triangle in GPU mode; what the stream carries. */
static Seen_Draw gpu_draw_topology(Raster3d *r, uint32_t front_face_reg, uint32_t topology, uint32_t count);
static Seen_Draw gpu_draw_once(Raster3d *r, uint32_t front_face_reg) {
  return gpu_draw_topology(r, front_face_reg, 4, 3);
}
static bool g_gpu_textured; /* gpu_draw_topology: the texturing pixel program */
static bool g_unexported_rt0; /* gpu_draw_topology: RT0 bound but in no output of the pixel program (g_ps_override's) */
static bool g_unexported_blend; /* ... with blending on for RT0 and RT1 (a G-buffer decal) */
static bool g_bc1_texture;  /* ... sampling texture_state_bc1's texture */
static uint32_t g_ps_override; /* gpu_draw_topology: this pixel program instead (0: none) */
static bool g_draw_twice;      /* gpu_draw_topology: the same draw again */
static bool g_twice_resubmit;  /* ... in a new submission */
static uint64_t g_twice_poke;  /* ... after this guest address took 7.0f (0: none) */
static bool g_twice_present;   /* ... after a present of the target */
static bool g_twice_noted;     /* ... and the poke reported as a GPU-side write (raster3d_note_gpu_write) */
static uint32_t g_twice_word;  /* ... this 32-bit word instead of 7.0f (0: the float) */
static uint32_t g_twice_ps;    /* ... with this pixel program, every channel written (0: the same draw) */
static bool g_gpu_rt_bl;       /* gpu_draw_topology: into RT_BL (block linear) instead of RT */
static uint32_t g_gpu_rt_block_depth_log2; /* RT_BL is a slice of a 3D target this deep (blocks) */
static uint64_t g_gpu_rt_offset; /* ... this far past RT_BL */
static uint32_t g_base_instance; /* gpu_draw_topology: REG_BASE_INSTANCE */
static bool g_masked_targets;    /* gpu_draw_topology: every colour channel masked (CT_WRITE 0) */
static uint32_t g_clip_control;  /* gpu_draw_topology: SET_VIEW_VOLUME_CLIP_CONTROL */
static float g_point_size;       /* gpu_draw_topology: POINT_SIZE */
static uint32_t g_index_size;    /* gpu_draw_topology: an indexed draw of ids 0..count-1 this wide (0: arrays) */
static uint32_t g_depth_func;    /* gpu_draw_topology: a depth target, tested with this function, not written (0: none) */
static uint32_t g_zeta_size;     /* gpu_draw_topology: the depth target's width and height (0: RT_SIZE) */
static uint32_t g_provoking_vertex; /* gpu_draw_topology: PROVOKING_VERTEX (1: the last) */
static uint32_t g_restart_index;    /* gpu_draw_topology: primitive restart on, at this index (0: off) */
static uint32_t g_attribute1;       /* gpu_draw_topology: the second attribute's word (0: base_state's) */
static Seen_Draw gpu_draw_topology(Raster3d *r, uint32_t front_face_reg, uint32_t topology, uint32_t count) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  base_state(g_gpu_rt_bl ? RT_BL + g_gpu_rt_offset : RT, g_gpu_rt_bl, g_ps_override ? g_ps_override : g_gpu_textured ? PS_TEX_OFFSET : PS_OFFSET);
  g_regs[0x205] |= g_gpu_rt_block_depth_log2 << 8; /* MEMORY: block depth (bits 8-11) */
  g_regs[REG_PROVOKING_VERTEX_TEST] = g_provoking_vertex;
  g_regs[REG_PRIMITIVE_RESTART_TEST] = g_restart_index != 0;
  g_regs[REG_PRIMITIVE_RESTART_TEST + 1u] = g_restart_index;
  if (g_gpu_textured) texture_state();
  if (g_unexported_rt0) { /* RT0 = RT_BL's target, RT1 = RT; separate outputs */
    g_regs[0x210] = (uint32_t)(RT >> 32);
    g_regs[0x211] = (uint32_t)RT;
    g_regs[0x212] = RT_SIZE * 4u;
    g_regs[0x213] = RT_SIZE;
    g_regs[0x214] = g_regs[0x204];
    g_regs[0x215] = 1u << 12;
    g_regs[0x487] = 2u | (0u << 4) | (1u << 7); /* CT_SELECT: RT0, RT1 */
    g_regs[0x681] = 0x1111;
    g_regs[0x3eb] = 1; /* CT_MRT_ENABLE */
    if (g_unexported_blend) g_regs[REG_BLEND_ENABLE_TEST] = g_regs[REG_BLEND_ENABLE_TEST + 1u] = 1;
  }
  if (g_bc1_texture) texture_state_bc1();
  g_regs[REG_BASE_INSTANCE_TEST] = g_base_instance;
  if (g_attribute1) g_regs[REG_VERTEX_ATTRIB_TEST + 1u] = g_attribute1;
  if (g_masked_targets) g_regs[0x680] = 0;
  g_regs[REG_VIEW_VOLUME_CLIP_CONTROL_TEST] = g_clip_control;
  memcpy(&g_regs[REG_POINT_SIZE_TEST], &g_point_size, sizeof(g_point_size));
  g_regs[REG_CULL_ENABLE_TEST] = 1;
  g_regs[REG_CULL_FACE_TEST] = CULL_BACK_REG;
  g_regs[REG_FRONT_FACE_TEST] = front_face_reg;
  if (g_depth_func) {
    g_regs[0x3f8] = (uint32_t)(ZT >> 32);
    g_regs[0x3f9] = (uint32_t)ZT;
    g_regs[0x3fa] = ZT_Z24S8;
    g_regs[0x48a] = g_zeta_size ? g_zeta_size : RT_SIZE;
    g_regs[0x48b] = g_zeta_size ? g_zeta_size : RT_SIZE;
    g_regs[0x54e] = 1;              /* zeta enabled */
    g_regs[0x4b3] = 1;              /* depth test on */
    g_regs[0x4c3] = g_depth_func;
  }
  /* Clockwise on screen (y down): (0,0) -> (64,0) -> (0,64). */
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  vertex(3, 1.0f, 1.0f, 1, 0, 0, 1);
  raster3d_begin_submission(r);
  if (g_index_size) draw_indexed(r, topology, count, g_index_size);
  else draw_arrays(r, topology, count);
  if (g_draw_twice) {
    if (g_twice_resubmit) raster3d_begin_submission(r);
    if (g_twice_present) {
      const int32_t whole[4] = {0, 0, 0, 0};
      CHECK(raster3d_gpu_present(r, RT, RT_SIZE, RT_SIZE, whole, 0), "a present between the draws");
    }
    if (g_twice_poke && g_twice_word) put32(g_twice_poke, g_twice_word);
    else if (g_twice_poke) putf(g_twice_poke, 7.0f);
    if (g_twice_poke && g_twice_noted) raster3d_note_gpu_write(r, g_twice_poke, 4u);
    if (g_twice_ps) {
      g_regs[0x801 + 16u * 5u] = g_twice_ps;
      g_regs[0x680] = 0x1111;
    }
    draw_arrays(r, topology, count);
  }
  raster3d_flush(r, &k_mem);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  raster3d_set_gpu(r, NULL);
  return seen;
}

/* GPU mode: a target drawn again at an address where a re-described view
 * of it also lives (made by a full clear, which loads nothing and so keeps
 * the old view) is found as it is; the other view stays, rather than being
 * taken as a carry-over and dropped without its texture's destroy (Super
 * Mario Odyssey leaked a 640x720 target a frame that way). */
#define VIEWS_RT_OFFSET 0x20000u /* RT_BL + this: bytes no earlier test drew */
static void test_gpu_surface_views_kept(Raster3d *r) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  const uint64_t at = RT_BL + VIEWS_RT_OFFSET;
  base_state(at, true, PS_OFFSET);
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  raster3d_begin_submission(r);
  draw_arrays(r, 4, 3);                 /* A8B8G8R8 view */
  g_regs[0x204] = 0xDE;                 /* R16G16_FLOAT: same bytes */
  clear_to(r, 0.0f, 0.0f, 0.0f, 0.0f);  /* full clear: made without loading, so both views live */
  g_regs[0x204] = 0xD5;
  draw_arrays(r, 4, 3);                 /* the A8B8G8R8 view again */
  raster3d_flush(r, &k_mem);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  raster3d_set_gpu(r, NULL);
  uint32_t live = 0, orphans = 0;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) {
    const Raster3d_Gpu_Surface *g = &r->gpu_surfaces[i];
    if (g->address != at) continue;
    live += g->in_use;
    orphans += !g->in_use && g->id != 0;
  }
  CHECK(live == 2u && orphans == 0u, "surface views: %u live, %u dropped without a destroy", live, orphans);
}

/* GPU mode: the 2D engine copies a depth buffer, named as colour of its
 * texel size, to an address no draw ever bound as a target (Pokemon Scarlet's
 * half and quarter size depth): one COPY into a new depth texture of the
 * destination's size, taken again for the next copy. The CPU's copy read
 * guest memory the depth never reached. A destination of another texel
 * size is the caller's. */
#define DEPTH_COPY_DST (GPU_BASE + 0x50000u)
#define DEPTH_COPY_R11G11B10F 0xE0u
#define PLAIN_RGBA8 0xD5u
#define SRGB_RGBA8 0xD6u
#define DEPTH_COPY_RGBA16F 0xCAu
#define SLICE_COPY_DST (GPU_BASE + 0x58000u)
static void test_gpu_depth_copy(Raster3d *r) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  base_state(RT, false, PS_OFFSET);
  g_regs[0x3f8] = (uint32_t)(ZT >> 32);
  g_regs[0x3f9] = (uint32_t)ZT;
  g_regs[0x3fa] = ZT_Z24S8;
  g_regs[0x3fb] = 0;
  g_regs[0x48a] = RT_SIZE;
  g_regs[0x48b] = RT_SIZE;
  g_regs[0x54e] = 1;
  raster3d_begin_submission(r);
  memcpy(&g_regs[0x364], &(float){1.0f}, 4);
  raster3d_clear(r, g_regs, &k_mem, 1u);
  uint32_t depth_id = 0;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++)
    if (r->gpu_surfaces[i].in_use && r->gpu_surfaces[i].address == ZT && r->gpu_surfaces[i].depth) depth_id = r->gpu_surfaces[i].id;
  CHECK(depth_id != 0, "depth copy: the depth buffer is a GPU surface");
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  memset(&seen, 0, sizeof(seen));
  const uint32_t half = RT_SIZE / 2u;
  const Raster3d_Surface_Ref src = {ZT, RT_SIZE, RT_SIZE, DEPTH_COPY_R11G11B10F, true, 0, 0, 0};
  Raster3d_Surface_Ref dst = {DEPTH_COPY_DST, half, half, DEPTH_COPY_R11G11B10F, true, 0, 0, 0};
  const int32_t from[4] = {0, 0, (int32_t)RT_SIZE, (int32_t)RT_SIZE}, to[4] = {0, 0, (int32_t)half, (int32_t)half};
  CHECK(raster3d_gpu_copy(r, &k_mem, &src, &dst, from, to, false), "depth copy: taken by the GPU");
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  const uint32_t made = seen.last_texture_id;
  CHECK(seen.copies == 1u && seen.last_copy.src_id == depth_id && made && seen.last_copy.dst_id == made &&
            seen.last_texture_format == GPU_FMT_DEPTH24_STENCIL8 && seen.last_texture_width == half && seen.last_texture_height == half,
        "depth copy: %u copies, %u -> %u; made texture %u format %u %ux%u", seen.copies, seen.last_copy.src_id, seen.last_copy.dst_id, made,
        seen.last_texture_format, seen.last_texture_width, seen.last_texture_height);
  CHECK(!memcmp(seen.last_copy.src_rect, from, sizeof(from)) && !memcmp(seen.last_copy.dst_rect, to, sizeof(to)), "depth copy: its rectangles");
  memset(&seen, 0, sizeof(seen));
  CHECK(raster3d_gpu_copy(r, &k_mem, &src, &dst, from, to, false), "depth copy: taken again");
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(seen.copies == 1u && seen.last_copy.dst_id == made && !seen.last_texture_id, "depth copy: the same texture again (made %u)", seen.last_texture_id);
  dst.format = DEPTH_COPY_RGBA16F;
  CHECK(!raster3d_gpu_copy(r, &k_mem, &src, &dst, from, to, false), "depth copy: another texel size is the caller's");
  /* A colour target of that size drawn there since (transient memory): the
   * depth copy gets its depth texture back all the same. */
  base_state(DEPTH_COPY_DST, true, PS_OFFSET);
  g_regs[0x202] = g_regs[0x203] = half;
  raster3d_clear(r, g_regs, &k_mem, 0x3cu);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  memset(&seen, 0, sizeof(seen));
  dst.format = DEPTH_COPY_R11G11B10F;
  CHECK(raster3d_gpu_copy(r, &k_mem, &src, &dst, from, to, false), "depth copy: over a colour target");
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(seen.copies == 1u && seen.last_copy.dst_id == made, "depth copy: into the depth texture (%u, not %u)", made, seen.last_copy.dst_id);
  /* A slice of a deep-blocked 3D texture becomes a target laid out so. */
  const Raster3d_Surface_Ref colour = {DEPTH_COPY_DST, half, half, PLAIN_RGBA8, true, 1, 0, 0};
  Raster3d_Surface_Ref slice = {SLICE_COPY_DST, half, half, PLAIN_RGBA8, true, 1, 0, 2};
  raster3d_clear(r, g_regs, &k_mem, 0x3cu);
  CHECK(raster3d_gpu_copy(r, &k_mem, &colour, &slice, to, to, false), "copy into a slice: taken by the GPU");
  uint64_t slice_bytes = 0;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++)
    if (r->gpu_surfaces[i].in_use && r->gpu_surfaces[i].address == SLICE_COPY_DST) slice_bytes = r->gpu_surfaces[i].guest_bytes;
  CHECK(slice_bytes == block_linear_size_d(half * 4u, half, 1u, 2u), "copy into a slice: %llu guest bytes", (unsigned long long)slice_bytes);
  raster3d_set_gpu(r, NULL);
  g_regs[0x54e] = 0;
}

/* The 2D engine copies colours between the formats a blit names: from an
 * sRGB one to a plain one it decodes (Pokemon Scarlet's Gym Badge photo),
 * the other way it encodes, and between formats alike it keeps the bytes. */
static void test_gpu_copy_converts(Raster3d *r) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  base_state(RT, false, PS_OFFSET);
  raster3d_begin_submission(r);
  raster3d_clear(r, g_regs, &k_mem, 0x3cu);
  static const struct { uint32_t from, to, convert; } k_cases[] = {
      {PLAIN_RGBA8, PLAIN_RGBA8, GPU_COPY_AS_IT_IS}, {SRGB_RGBA8, SRGB_RGBA8, GPU_COPY_AS_IT_IS},
      {SRGB_RGBA8, PLAIN_RGBA8, GPU_COPY_TO_LINEAR}, {PLAIN_RGBA8, SRGB_RGBA8, GPU_COPY_TO_SRGB}};
  const int32_t rect[4] = {0, 0, (int32_t)RT_SIZE, (int32_t)RT_SIZE};
  for (uint32_t i = 0; i < sizeof(k_cases) / sizeof(k_cases[0]); i++) {
    const Raster3d_Surface_Ref src = {RT, RT_SIZE, RT_SIZE, k_cases[i].from, true, 0, 0, 0};
    const Raster3d_Surface_Ref dst = {DEPTH_COPY_DST, RT_SIZE, RT_SIZE, k_cases[i].to, true, 0, 0, 0};
    memset(&seen, 0, sizeof(seen));
    const bool taken = raster3d_gpu_copy(r, &k_mem, &src, &dst, rect, rect, false);
    gpu_stream_publish(&stream);
    stream_drain(&seen);
    CHECK(taken && seen.copies == 1u && seen.last_copy.convert == k_cases[i].convert, "copy 0x%x -> 0x%x: taken %d, %u copies, conversion %u",
          k_cases[i].from, k_cases[i].to, taken, seen.copies, seen.last_copy.convert);
  }
  raster3d_set_gpu(r, NULL);
}

/* GPU mode: the textured rectangle is a copy, its source's height negative
 * when it is turned over, cut where the target ends. */
static void gpu_rectangle(Raster3d *r, Gpu_Stream *stream, Seen_Draw *seen) {
  gpu_stream_init(stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, seen);
  raster3d_set_gpu(r, stream);
  raster3d_begin_submission(r);
  memset(seen, 0, sizeof(*seen));
  raster3d_draw_rectangle(r, g_regs, &k_mem);
  gpu_stream_publish(stream);
  stream_drain(seen);
}
static void test_gpu_rectangle(Raster3d *r) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  static const struct {
    uint32_t rectangle, target; /* of k_rectangles; the target's format */
    bool srgb, linear;
    int32_t src[4], dst[4];
    uint32_t convert;
  } k_cases[] = {
      {0, PLAIN_RGBA8, false, false, {0, 0, 2, 2}, {0, 0, 64, 64}, GPU_COPY_AS_IT_IS},
      {1, PLAIN_RGBA8, false, true, {0, 2, 2, -2}, {0, 0, 64, 64}, GPU_COPY_AS_IT_IS},
      {2, PLAIN_RGBA8, false, false, {2, 2, -2, -2}, {16, 8, 32, 16}, GPU_COPY_AS_IT_IS},
      {3, PLAIN_RGBA8, true, false, {1, 0, 1, 2}, {0, 0, 64, 64}, GPU_COPY_TO_LINEAR},
      {6, SRGB_RGBA8, false, false, {0, 0, 2, 2}, {0, 0, 64, 64}, GPU_COPY_TO_SRGB},
      {7, SRGB_RGBA8, true, false, {0, 2, 2, -2}, {0, 24, 32, 40}, GPU_COPY_AS_IT_IS},
  };
  for (uint32_t i = 0; i < sizeof(k_cases) / sizeof(k_cases[0]); i++) {
    rectangle_state(&k_rectangles[k_cases[i].rectangle]);
    g_regs[0x204] = k_cases[i].target;
    uint32_t tic[8], tsc[8];
    memcpy(tic, g_gpu + (TIC_POOL - GPU_BASE), sizeof(tic));
    if (k_cases[i].srgb) tic[4] |= 1u << 22;
    memcpy(g_gpu + (TIC_POOL - GPU_BASE), tic, sizeof(tic));
    memcpy(tsc, g_gpu + (TSC_POOL - GPU_BASE), sizeof(tsc));
    if (k_cases[i].linear) tsc[1] = 2u;
    memcpy(g_gpu + (TSC_POOL - GPU_BASE), tsc, sizeof(tsc));
    raster3d_begin_submission(r);
    memset(&seen, 0, sizeof(seen));
    raster3d_draw_rectangle(r, g_regs, &k_mem);
    gpu_stream_publish(&stream);
    stream_drain(&seen);
    const Gpu_Rec_Copy *c = &seen.last_copy;
    CHECK(seen.copies == 1u && !memcmp(c->src_rect, k_cases[i].src, sizeof(c->src_rect)) &&
              !memcmp(c->dst_rect, k_cases[i].dst, sizeof(c->dst_rect)) && c->convert == k_cases[i].convert &&
              c->filter == (k_cases[i].linear ? 1u : 0u) && c->src_id && c->dst_id && c->src_id != c->dst_id,
          "GPU rectangle, %s: %u copies, %d,%d %dx%d to %d,%d %dx%d, conversion %u, filter %u",
          k_rectangles[k_cases[i].rectangle].name, seen.copies, c->src_rect[0], c->src_rect[1], c->src_rect[2], c->src_rect[3],
          c->dst_rect[0], c->dst_rect[1], c->dst_rect[2], c->dst_rect[3], c->convert, c->filter);
  }
  /* Into a layer: another texture than the first's. */
  const uint32_t first = seen.last_copy.dst_id;
  rectangle_state(&k_rectangles[0]);
  g_regs[0x204] = SRGB_RGBA8;
  g_regs[0x206] = 2u;
  g_regs[0x207] = RT_SIZE * RT_SIZE * 4u >> 2;
  g_regs[0x208] = 1u;
  gpu_rectangle(r, &stream, &seen);
  CHECK(seen.copies == 1u && seen.last_copy.dst_id && seen.last_copy.dst_id != first, "GPU rectangle into layer 1: texture %u, layer 0's %u",
        seen.last_copy.dst_id, first);
  g_regs[0x206] = g_regs[0x207] = g_regs[0x208] = 0;
  /* Steps no texture has. */
  const uint32_t missed = log_gap_hits(LOG_GAP_RECTANGLE);
  for (uint32_t k = 0; k < 2u; k++) {
    rectangle_state(&k_rectangles[0]);
    g_regs[RECTANGLE_REG + 5u + 2u * k] = INT32_MAX;
    g_regs[RECTANGLE_REG + 10u + k] = 5u * RECTANGLE_ONE;
    gpu_rectangle(r, &stream, &seen);
    CHECK(!seen.copies && log_gap_hits(LOG_GAP_RECTANGLE) == missed + k + 1u, "GPU rectangle, a step past any texture: %u copies", seen.copies);
  }
  /* An sRGB texture decoded to linear numbers here (X8B8G8R8's bytes). */
  uint32_t tic[8];
  rectangle_state(&k_rectangles[0]);
  memcpy(tic, g_gpu + (TIC_POOL - GPU_BASE), sizeof(tic));
  tic[0] = (tic[0] & ~0x7fu) | 0x07u;
  tic[4] |= 1u << 22;
  g_tic_override = tic;
  for (uint32_t k = 0; k < 2u; k++) {
    rectangle_state(&k_rectangles[0]);
    g_regs[0x204] = k ? SRGB_RGBA8 : PLAIN_RGBA8;
    gpu_rectangle(r, &stream, &seen);
    CHECK(seen.copies == 1u && seen.last_texture_format == (k ? seen.last_texture_format : GPU_FMT_RGBA32_FLOAT) &&
              seen.last_copy.convert == (k ? GPU_COPY_TO_SRGB : GPU_COPY_AS_IT_IS),
          "GPU rectangle, linear numbers into target %u: format %u, conversion %u", k, seen.last_texture_format, seen.last_copy.convert);
  }
  /* Within one texture, seen as the target in another format: its texels
   * go to a new texture, and the old one is no source any more. */
  g_tic_override = NULL;
  rectangle_state(&k_rectangles[0]);
  g_regs[0x201] = (uint32_t)SMALL_TARGETS_VA;
  gpu_rectangle(r, &stream, &seen);
  CHECK(seen.copies == 1u, "GPU rectangle into a new target: %u copies", seen.copies);
  rectangle_state(&k_rectangles[4]);
  memcpy(tic, g_gpu + (TIC_POOL - GPU_BASE), sizeof(tic));
  tic[1] = (uint32_t)SMALL_TARGETS_VA;
  tic[3] = RT_SIZE * 4u >> 5;
  tic[4] = (RT_SIZE - 1u) | (1u << 23);
  tic[5] = (RT_SIZE - 1u) | (1u << 31);
  g_tic_override = tic;
  rectangle_state(&k_rectangles[4]);
  g_regs[0x201] = (uint32_t)SMALL_TARGETS_VA;
  g_regs[0x204] = SRGB_RGBA8;
  const uint32_t itself = log_gap_hits(LOG_GAP_RECTANGLE);
  gpu_rectangle(r, &stream, &seen);
  CHECK(!seen.copies && seen.reinterprets == 1u && log_gap_hits(LOG_GAP_RECTANGLE) == itself + 1u,
        "GPU rectangle within one texture: %u copies, %u carried over", seen.copies, seen.reinterprets);
  /* Filtered at the edge of a texture in a larger target: said. */
  g_tic_override = NULL;
  raster3d_set_gpu(r, NULL);
  g_gpu_rt_bl = true;
  Seen_Draw drawn = gpu_draw_once(r, FRONT_CW_REG);
  g_gpu_rt_bl = false;
  g_tic_rt_bl_width = RT_SIZE - 4u;
  for (uint32_t k = 0; k < 2u; k++) {
    const uint32_t state = log_gap_hits(LOG_GAP_RECTANGLE_STATE);
    Rectangle_Case edge = {"to the edge", 0, 0, 0, 30, 32, 30.0f, 0.0f, 0.5f, 1.0f, 0};
    if (!k) edge.du = 1.0f; /* its size kept: each pixel is one texel */
    else edge.w = 64, edge.u = (float)(RT_SIZE - 4u - 32u);
    rectangle_state(&edge);
    put32(TSC_POOL + 4u, 2u); /* linear */
    gpu_rectangle(r, &stream, &seen);
    CHECK(seen.copies == 1u && seen.last_copy.src_id == drawn.last.targets[0].id && log_gap_hits(LOG_GAP_RECTANGLE_STATE) == state + k,
          "GPU rectangle, filtered to the edge of a part of a target (%u): %u gaps", k, log_gap_hits(LOG_GAP_RECTANGLE_STATE) - state);
  }
  g_tic_rt_bl_width = 0;
  raster3d_set_gpu(r, NULL);
  g_regs[0x4eb] = 0;
}

/* GPU mode: render targets past the byte budget evict the least recently
 * used idle ones (Super Mario Odyssey drew a 640x720 target at a new
 * address every frame and kept ~2000 of them, gigabytes, alive), but never
 * one used within RASTER_GPU_SURFACE_IDLE_FRAMES. */
#define BUDGET_TARGETS 3u
static void test_gpu_surface_budget(Raster3d *r) {
  const uint64_t target_bytes = (uint64_t)RT_SIZE * RT_SIZE * 4u;
  r->gpu_surface_budget = r->gpu_surface_bytes + BUDGET_TARGETS * target_bytes; /* room for three more */
  g_gpu_rt_bl = true;
  uint32_t destroys_young = 0, destroys_old = 0;
  for (uint32_t k = 0; k < BUDGET_TARGETS + 2u; k++) { /* five new targets in one frame: none idle */
    g_gpu_rt_offset = 0x10000u + k * 0x1000u * 4u;
    const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
    destroys_young += seen.destroyed_id != 0;
  }
  for (uint32_t f = 0; f < RASTER_GPU_SURFACE_IDLE_FRAMES; f++) raster3d_end_frame(r);
  g_gpu_rt_offset = 0x10000u + (BUDGET_TARGETS + 2u) * 0x1000u * 4u; /* a new one, the others long idle */
  const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  destroys_old += seen.destroyed_id != 0;
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  CHECK(destroys_young == 0 && destroys_old == 1 && r->gpu_surface_bytes <= r->gpu_surface_budget + target_bytes,
        "surface budget: %u evicted while in use, %u once idle, %llu bytes live", destroys_young, destroys_old,
        (unsigned long long)r->gpu_surface_bytes);
  r->gpu_surface_budget = RASTER_GPU_SURFACE_BUDGET;
}

/* GPU mode: a render target loaded from guest memory keeps its bytes. Only
 * a pad byte (X8B8G8R8) reads as alpha 1; R11G11B10 uses all four bytes,
 * and forcing the top one to 0xFF made every texel's blue NaN (Tears of
 * the Kingdom's cube-map mips: blotches spread from them into the light). */
#define NO_PAD_RT_OFFSET 0x30000u /* RT_BL + this: bytes no earlier test drew */
static void test_gpu_upload_keeps_bytes(Raster3d *r) {
  uint8_t *bytes = g_gpu + (RT_BL + NO_PAD_RT_OFFSET - GPU_BASE);
  const uint32_t one = 0x3c0u | (0x3c0u << 11) | (0x1e0u << 22); /* 1.0 in each channel */
  for (uint32_t i = 0; i < RT_SIZE * RT_SIZE; i++) memcpy(bytes + 4u * i, &one, 4);
  g_rt_format = 0xE0; /* R11G11B10_FLOAT */
  g_gpu_rt_bl = true;
  g_gpu_rt_offset = NO_PAD_RT_OFFSET;
  const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_rt_format = 0xD5;
  uint32_t first, second;
  memcpy(&first, seen.first_write_bytes, 4);
  memcpy(&second, seen.first_write_bytes + 4, 4);
  CHECK(seen.count == 1 && seen.texture_writes >= 1 && first == one && second == one,
        "R11G11B10 upload: %u draw(s), %u write(s), texels 0x%08x 0x%08x (0x%08x wanted)", seen.count, seen.texture_writes,
        first, second, one);
}

/* GPU mode: a target larger than the software renderer's surfaces is drawn
 * into, its guest bytes go up whole and a save state's texels come back
 * whole. Kirby and the Forgotten Land draws a menu board into a 2560x1376
 * RGBA8 target; it was refused at 10 MiB and the board showed what its
 * memory held before. */
#define BIG_FILL 0x5au
static void test_gpu_big_target(Raster3d *r) {
  const uint64_t bytes = block_linear_size(BIG_ROW, BIG_HEIGHT, BIG_BLOCK_HEIGHT_LOG2);
  uint8_t *rows = (uint8_t *)malloc((size_t)BIG_ROW * BIG_HEIGHT);
  g_big = (uint8_t *)malloc(bytes);
  g_big_bytes = bytes;
  CHECK(rows && g_big, "memory for the big target");
  if (!rows || !g_big) {
    free(rows);
    free(g_big);
    g_big = NULL;
    return;
  }
  for (uint32_t y = 0; y < BIG_HEIGHT; y++)
    for (uint32_t x = 0; x < BIG_WIDTH; x++) {
      const uint32_t v = big_texel(x, y);
      memcpy(rows + (size_t)y * BIG_ROW + x * 4u, &v, sizeof(v));
    }
  pitch_to_block_linear(rows, BIG_ROW, g_big, BIG_ROW, BIG_HEIGHT, BIG_BLOCK_HEIGHT_LOG2);
  g_rt_width = BIG_WIDTH;
  g_rt_height = BIG_HEIGHT;
  g_gpu_rt_bl = true;
  g_gpu_rt_offset = BIG_BASE - RT_BL;
  const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1u, "a 2560x1376 target is drawn into (%u draws)", seen.count);
  CHECK(g_big_rows == BIG_HEIGHT && !g_big_wrong, "its guest bytes go up (%u rows, %u wrong texels)", g_big_rows, g_big_wrong);

  static Raster3d_Writeback list[RASTER_GPU_SURFACES];
  const uint32_t count = raster3d_writeback_list(r, list, RASTER_GPU_SURFACES);
  uint32_t id = 0;
  for (uint32_t i = 0; i < count; i++)
    if (list[i].width == BIG_WIDTH && list[i].height == BIG_HEIGHT) id = list[i].id;
  CHECK(id != 0, "a save state asks for it");
  memset(g_big, BIG_FILL, bytes);
  CHECK(id && raster3d_writeback(r, &k_mem, id, rows, (uint64_t)BIG_ROW * BIG_HEIGHT), "its texels come back");
  uint32_t wrong = 0;
  for (uint32_t y = 0; y < BIG_HEIGHT; y++)
    for (uint32_t x = 0; x < BIG_WIDTH; x++) {
      uint32_t v;
      memcpy(&v, g_big + block_linear_offset(x * 4u, y, BIG_ROW, BIG_BLOCK_HEIGHT_LOG2), sizeof(v));
      wrong += v != big_texel(x, y);
    }
  CHECK(!wrong, "guest memory holds them (%u wrong)", wrong);

  /* The software renderer has no room for it: nothing is drawn or written. */
  memset(g_big, BIG_FILL, bytes);
  base_state(BIG_BASE, true, PS_OFFSET);
  raster3d_begin_submission(r);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  wrong = 0;
  for (uint64_t i = 0; i < bytes; i++) wrong += g_big[i] != BIG_FILL;
  CHECK(!wrong, "the software renderer leaves it alone (%u bytes changed)", wrong);

  const uint32_t before = log_limit_hits(LOG_LIMIT_TARGET);
  g_rt_width = RASTER_MAX_TARGET_SIDE + 1u;
  g_rt_height = RT_SIZE;
  const Seen_Draw refused = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(refused.count == 0u && log_limit_hits(LOG_LIMIT_TARGET) > before, "a target past the limit is refused and said so (%u draws)",
        refused.count);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_rt_width = g_rt_height = RT_SIZE;
  free(g_big);
  g_big = NULL;
  free(rows);
}

/* GPU mode, save states: an R16_UNORM target (the GPU keeps it as
 * RGBA16F) is listed with half-float texels and written back converted
 * to the guest's 16 bits (Breath of the Wild's terrain heightmaps). */
#define WRITEBACK_R16_OFFSET 0x80000u /* RT_BL + this: bytes no earlier test drew */
#define UPLOAD_R16_OFFSET 0xa0000u    /* likewise */
#define EXACT_R16_OFFSET 0xb0000u     /* likewise */
#define R16_UNORM_FORMAT 0xEEu
#define NORM16_RT_OFFSET 0x80000u /* RT_BL + this, a target every NORM16_RT_STEP */
#define NORM16_RT_STEP 0x8000u
#define HALF_TEXEL_BYTES_TEST 8u
#define HALF_ONE 0x3c00u
#define HALF_HALF 0x3800u
#define UNORM16_HALF 0x8000u /* 0.5 rounds to 32768 */
#define UNORM16_ONE 0xffffu
static void test_gpu_writeback_r16(Raster3d *r) {
  g_rt_format = R16_UNORM_FORMAT;
  g_gpu_rt_bl = true;
  g_gpu_rt_offset = WRITEBACK_R16_OFFSET;
  (void)gpu_draw_once(r, FRONT_CW_REG);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_rt_format = 0xD5;
  const uint64_t at = RT_BL + WRITEBACK_R16_OFFSET;
  static Raster3d_Writeback list[RASTER_GPU_SURFACES];
  const uint32_t count = raster3d_writeback_list(r, list, RASTER_GPU_SURFACES);
  uint32_t id = 0;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++)
    if (r->gpu_surfaces[i].in_use && r->gpu_surfaces[i].address == at && !r->gpu_surfaces[i].depth) id = r->gpu_surfaces[i].id;
  bool listed = false;
  for (uint32_t i = 0; i < count; i++) listed |= list[i].id == id && list[i].bytes_per_pixel == HALF_TEXEL_BYTES_TEST;
  CHECK(id && listed, "an R16_UNORM target is listed with RGBA16F texels (id %u)", id);
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) { /* one too large to convert is left out, and that is said */
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    if (s->id != id) continue;
    const uint32_t height = s->height, said = log_limit_hits(LOG_LIMIT_SAVE_STATE);
    s->height = (uint32_t)(RASTER_READBACK_BYTES / (s->width * sizeof(uint16_t))) + 1u;
    CHECK(raster3d_writeback_list(r, list, RASTER_GPU_SURFACES) == count - 1u && log_limit_hits(LOG_LIMIT_SAVE_STATE) == said + 1u,
          "an R16_UNORM target over the read-back buffer is left out of a state, said once");
    s->height = height;
    break;
  }
  static uint16_t halves[RT_SIZE * RT_SIZE * 4u];
  for (uint32_t i = 0; i < RT_SIZE * RT_SIZE; i++) {
    halves[4u * i] = (i & 1u) ? HALF_ONE : HALF_HALF;
    halves[4u * i + 1u] = halves[4u * i + 2u] = 0u;
    halves[4u * i + 3u] = HALF_ONE;
  }
  CHECK(!raster3d_writeback(r, &k_mem, id, (const uint8_t *)halves, sizeof(halves) / 2u), "a guest-sized R16 writeback is refused");
  CHECK(raster3d_writeback(r, &k_mem, id, (const uint8_t *)halves, sizeof(halves)), "the R16 writeback is accepted");
  bool same = true;
  for (uint32_t y = 0; y < RT_SIZE && same; y++)
    for (uint32_t x = 0; x < RT_SIZE && same; x++) {
      uint16_t v;
      memcpy(&v, g_gpu + (at - GPU_BASE) + block_linear_offset(x * 2u, y, RT_SIZE * 2u, 1), sizeof(v));
      same = v == (((y * RT_SIZE + x) & 1u) ? UNORM16_ONE : UNORM16_HALF);
    }
  CHECK(same, "guest memory holds the R16 texels converted from half floats");
  /* And back: what a loaded state does with every target (the whole of it
   * stale), then a target made anew over the same bytes elsewhere. */
  static const uint16_t k_wanted[8] = {HALF_HALF, 0u, 0u, HALF_ONE, HALF_ONE, 0u, 0u, HALF_ONE};
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) {
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    if (s->id != id) continue;
    s->stale = true;
    s->stale_lo = 0;
    s->stale_hi = s->guest_bytes;
    memcpy(g_gpu + (RT_BL + UPLOAD_R16_OFFSET - GPU_BASE), g_gpu + (at - GPU_BASE), s->guest_bytes);
  }
  for (uint32_t anew = 0; anew < 2u; anew++) {
    g_rt_format = R16_UNORM_FORMAT;
    g_gpu_rt_bl = true;
    g_gpu_rt_offset = anew ? UPLOAD_R16_OFFSET : WRITEBACK_R16_OFFSET;
    const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
    g_gpu_rt_bl = false;
    g_gpu_rt_offset = 0;
    g_rt_format = 0xD5;
    CHECK(seen.texture_writes >= 1 && memcmp(seen.first_write_bytes, k_wanted, sizeof(k_wanted)) == 0,
          "an R16_UNORM target is filled from its guest bytes (%s): %u write(s)", anew ? "made anew" : "stale", seen.texture_writes);
  }
  /* Where the device has the format, the texels go over as they are. */
  const uint32_t saved_mask = r->gpu_compression;
  raster3d_set_gpu_compression(r, GPU_DEVICE_NORM16);
  memcpy(g_gpu + (RT_BL + EXACT_R16_OFFSET - GPU_BASE), g_gpu + (at - GPU_BASE), RT_SIZE * RT_SIZE * sizeof(uint16_t));
  g_rt_format = R16_UNORM_FORMAT;
  g_gpu_rt_bl = true;
  g_gpu_rt_offset = EXACT_R16_OFFSET;
  const Seen_Draw exact = gpu_draw_once(r, FRONT_CW_REG);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_rt_format = 0xD5;
  raster3d_set_gpu_compression(r, saved_mask);
  static const uint16_t k_exact[2] = {UNORM16_HALF, UNORM16_ONE};
  CHECK(exact.last_texture_format == GPU_FMT_R16_UNORM && memcmp(exact.first_write_bytes, k_exact, sizeof(k_exact)) == 0,
        "an R16_UNORM target is kept exact (GPU format %u)", exact.last_texture_format);
  /* So are the others: Super Smash Bros. Ultimate's shadow map is an
   * R16G16_UNORM, and half floats left black specks all over a fight. */
  static const struct { uint32_t guest, gpu; } k_norm16[] = {
      {0xDAu, GPU_FMT_RG16_UNORM}, {0xEFu, GPU_FMT_R16_SNORM}, {0xDBu, GPU_FMT_RG16_SNORM}, {0xC7u, GPU_FMT_RGBA16_SNORM}};
  for (uint32_t i = 0; i < sizeof(k_norm16) / sizeof(k_norm16[0]); i++) {
    for (uint32_t have = 0; have < 2u; have++) {
      raster3d_set_gpu_compression(r, have ? GPU_DEVICE_NORM16 : 0u);
      g_rt_format = k_norm16[i].guest;
      g_gpu_rt_bl = true;
      g_gpu_rt_offset = NORM16_RT_OFFSET + (2u * i + have) * NORM16_RT_STEP;
      const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
      CHECK(seen.last_texture_format == (have ? k_norm16[i].gpu : (uint32_t)GPU_FMT_RGBA16_FLOAT),
            "target format 0x%X, exact formats %s: GPU format %u", k_norm16[i].guest, have ? "offered" : "missing", seen.last_texture_format);
    }
  }
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_rt_format = 0xD5;
  raster3d_set_gpu_compression(r, saved_mask);
}

/* GPU mode, save states: a drawn target is listed for writeback, and its
 * texels handed back land in guest memory in the target's own layout
 * (block linear here); a size that does not fit is refused. */
#define WRITEBACK_RT_OFFSET 0x40000u /* RT_BL + this: bytes no earlier test drew */
static void test_gpu_writeback(Raster3d *r) {
  g_gpu_rt_bl = true;
  g_gpu_rt_offset = WRITEBACK_RT_OFFSET;
  (void)gpu_draw_once(r, FRONT_CW_REG);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  const uint64_t at = RT_BL + WRITEBACK_RT_OFFSET;
  static Raster3d_Writeback list[RASTER_GPU_SURFACES];
  const uint32_t count = raster3d_writeback_list(r, list, RASTER_GPU_SURFACES);
  uint32_t id = 0;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++)
    if (r->gpu_surfaces[i].in_use && r->gpu_surfaces[i].address == at && !r->gpu_surfaces[i].depth) id = r->gpu_surfaces[i].id;
  bool listed = false;
  for (uint32_t i = 0; i < count; i++)
    listed |= list[i].id == id && list[i].width == RT_SIZE && list[i].height == RT_SIZE && list[i].bytes_per_pixel == 4u;
  CHECK(id && listed, "the drawn target is listed for writeback (id %u, %u listed)", id, count);
  /* A list too short for every target keeps the most recently drawn
   * (cut at the table's first slots, Super Mario Odyssey's environment
   * probes were left out of states for long-dead boot targets). */
  Raster3d_Writeback newest;
  CHECK(count < 2u || (raster3d_writeback_list(r, &newest, 1u) == 1u && newest.id == list[count - 1u].id),
        "a list of one keeps the most recently drawn (%u listed)", count);
  static uint8_t texels[RT_SIZE * RT_SIZE * 4u];
  for (uint32_t y = 0; y < RT_SIZE; y++)
    for (uint32_t x = 0; x < RT_SIZE; x++) {
      uint8_t *t = texels + (y * RT_SIZE + x) * 4u;
      t[0] = (uint8_t)x; t[1] = (uint8_t)y; t[2] = 0xab; t[3] = 0xcd;
    }
  CHECK(!raster3d_writeback(r, &k_mem, id, texels, sizeof(texels) - 4u), "a writeback of the wrong size is refused");
  CHECK(raster3d_writeback(r, &k_mem, id, texels, sizeof(texels)), "the writeback is accepted");
  bool same = true;
  for (uint32_t y = 0; y < RT_SIZE && same; y++)
    for (uint32_t x = 0; x < RT_SIZE && same; x++) {
      const uint8_t *g = pixel(at, true, x, y);
      same = g[0] == x && g[1] == y && g[2] == 0xab && g[3] == 0xcd;
    }
  CHECK(same, "guest memory holds the written-back texels, block linear");
}

/* A slice of a 3D target 4 GOBs deep (Super Mario Odyssey's lighting
 * volumes are 16): its texels written back land block after block 4
 * blocks apart, and the other slices' GOBs in between keep their bytes. */
#define SLICE_RT_OFFSET 0x150000u /* RT_BL + this: bytes no earlier test drew */
#define SLICE_DEPTH_LOG2 2u
#define SLICE_KEEP 0x5au
static void test_gpu_writeback_volume_slice(Raster3d *r) {
  const uint64_t at = RT_BL + SLICE_RT_OFFSET;
  const uint64_t span = block_linear_size_d(RT_SIZE * 4u, RT_SIZE, 1, SLICE_DEPTH_LOG2);
  CHECK(at + span <= GPU_BASE + GPU_BYTES, "the slice fits the test's memory");
  g_gpu_rt_bl = true;
  g_gpu_rt_offset = SLICE_RT_OFFSET;
  g_gpu_rt_block_depth_log2 = SLICE_DEPTH_LOG2;
  (void)gpu_draw_once(r, FRONT_CW_REG);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_gpu_rt_block_depth_log2 = 0;
  uint32_t id = 0;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++)
    if (r->gpu_surfaces[i].in_use && r->gpu_surfaces[i].address == at && !r->gpu_surfaces[i].depth) id = r->gpu_surfaces[i].id;
  CHECK(id != 0, "the slice target is a GPU surface");
  memset(g_gpu + (at - GPU_BASE), SLICE_KEEP, (size_t)span);
  static uint8_t texels[RT_SIZE * RT_SIZE * 4u];
  for (uint32_t y = 0; y < RT_SIZE; y++)
    for (uint32_t x = 0; x < RT_SIZE; x++) {
      uint8_t *t = texels + (y * RT_SIZE + x) * 4u;
      t[0] = (uint8_t)x; t[1] = (uint8_t)y; t[2] = 0x12; t[3] = 0x34;
    }
  CHECK(raster3d_writeback(r, &k_mem, id, texels, sizeof(texels)), "the slice's writeback is accepted");
  bool same = true;
  for (uint32_t y = 0; y < RT_SIZE && same; y++)
    for (uint32_t x = 0; x < RT_SIZE && same; x++) {
      const uint8_t *g = g_gpu + (at - GPU_BASE) + block_linear_offset_d(x * 4u, y, RT_SIZE * 4u, 1, SLICE_DEPTH_LOG2);
      same = g[0] == x && g[1] == y && g[2] == 0x12 && g[3] == 0x34;
    }
  CHECK(same, "the slice's texels land in the 3D layout");
  const uint64_t other_slice = BLOCK_LINEAR_GOB_BYTES << 1; /* slice 1 of the first block */
  CHECK(g_gpu[at - GPU_BASE + other_slice] == SLICE_KEEP && g_gpu[at - GPU_BASE + span - 1u] != SLICE_KEEP,
        "the other slices keep their bytes; the slice reaches its last block");
}

/* GPU mode, copies out of a render target (raster3d_gpu_read_back, stream
 * version 20): with a consumer that answers readbacks, a target drawn
 * since its last readback is read back once - its texels land in guest
 * memory in its own layout - and not again until drawn again; without
 * such a consumer nothing is asked. The consumer here answers each
 * GPU_REC_READBACK with a known pattern. */
#define READBACK_RT_OFFSET 0x50000u /* RT_BL + this: bytes no earlier test drew */
static uint32_t g_readbacks;
static void readback_consumer(void *user, volatile int32_t *word, int32_t expected) {
  (void)user;
  (void)word;
  (void)expected;
  Gpu_Stream_Record rec;
  while (gpu_stream_read(g_stream_header, &rec)) {
    if (rec.type == GPU_REC_READBACK && rec.payload_bytes >= sizeof(Gpu_Rec_Readback)) {
      Gpu_Rec_Readback rb;
      memcpy(&rb, rec.payload, sizeof(rb));
      uint8_t *dest = (uint8_t *)(uintptr_t)rb.dest;
      for (uint32_t y = 0; y < rb.height; y++)
        for (uint32_t x = 0; x < rb.width; x++) {
          uint8_t *t = dest + GPU_READBACK_PIXELS + ((uint64_t)y * rb.width + x) * rb.bytes_per_pixel;
          t[0] = (uint8_t)x; t[1] = (uint8_t)y; t[2] = 0x5a; t[3] = (uint8_t)(0x70u + g_readbacks);
        }
      const uint32_t ok = GPU_READBACK_OK;
      memcpy(dest, &ok, sizeof(ok));
      __atomic_store_n((int32_t *)(void *)(g_stream_header + GPU_STREAM_OFF_READBACK_SIGNAL), rb.sequence, __ATOMIC_RELEASE);
      g_readbacks++;
    }
    gpu_stream_consume(g_stream_header, &rec);
  }
}

static bool readback_pattern(uint64_t at, uint32_t generation) {
  for (uint32_t y = 0; y < RT_SIZE; y++)
    for (uint32_t x = 0; x < RT_SIZE; x++) {
      const uint8_t *g = pixel(at, true, x, y);
      if (g[0] != x || g[1] != y || g[2] != 0x5a || g[3] != 0x70u + generation) return false;
    }
  return true;
}

static void test_gpu_read_back(Raster3d *r) {
  g_gpu_rt_bl = true;
  g_gpu_rt_offset = READBACK_RT_OFFSET;
  (void)gpu_draw_once(r, FRONT_CW_REG);
  const uint64_t at = RT_BL + READBACK_RT_OFFSET, bytes = RT_SIZE * RT_SIZE * 4u;
  static Gpu_Stream stream;
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
  raster3d_set_gpu(r, &stream);
  g_readbacks = 0;
  raster3d_gpu_read_back(r, &k_mem, at, bytes);
  CHECK(g_readbacks == 0, "no readback without a consumer that offers it (%u)", g_readbacks);
  const uint32_t features = GPU_CONSUMER_READBACK;
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_gpu_read_back(r, &k_mem, at + 64u, 16u); /* any byte of the target */
  CHECK(g_readbacks == 1 && readback_pattern(at, 0), "the drawn target is read back into guest memory, block linear (%u)",
        g_readbacks);
  raster3d_gpu_read_back(r, &k_mem, at, bytes);
  CHECK(g_readbacks == 1, "not read back again while not drawn (%u)", g_readbacks);
  raster3d_set_gpu(r, NULL);
  (void)gpu_draw_once(r, FRONT_CW_REG); /* drawn again (gpu_draw_once makes its own stream) */
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, &stream);
  raster3d_gpu_read_back(r, &k_mem, at, bytes);
  CHECK(g_readbacks == 2 && readback_pattern(at, 1), "drawn again: read back again (%u)", g_readbacks);
  raster3d_gpu_read_back(r, &k_mem, at + bytes + 0x10000u, 16u);
  CHECK(g_readbacks == 2, "bytes past the target ask for nothing (%u)", g_readbacks);
  raster3d_set_gpu(r, NULL);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
}

/* GPU mode, copies into part of a target the GPU drew: the rows a copy
 * touches are uploaded again from guest memory, so what was drawn beside it
 * there is read back first, once - and nothing is read back for a copy of
 * whole block rows, a second copy (also after the GPU sampled the target
 * with the first one in it), or one in another layout. A 2D copy out of
 * the middle of a target reads what was drawn. */
#define KEEP_RT_OFFSET 0x90000u /* RT_BL + this: bytes no earlier test drew */
#define KEEP_SRC SSBO
#define KEEP_OUT (GPU_BASE + 0x2000u) /* over programs: put back after */
#define KEEP_X 16u /* texels */
#define KEEP_Y 20u
#define KEEP_W 8u
#define KEEP_H 4u
#define KEEP_BLOCK_ROWS 16u
#define KEEP_WRITTEN 0xc7u
static Gpu_Channel g_copy_channel;
static bool g_copy_kinds; /* the target at RT_BL + KEEP_RT_OFFSET lies in pages of a block-linear kind */
static bool copy_page_kind(void *user, uint64_t va, uint32_t *kind, uint64_t *bytes) {
  (void)user;
  const uint64_t at = RT_BL + KEEP_RT_OFFSET, end = at + RT_SIZE * RT_SIZE * 4u;
  *kind = va >= at && va < end ? PAGE_KIND_GENERIC_16BX2 : PAGE_KIND_PITCH;
  *bytes = va < at ? at - va : va < end ? end - va : GPU_BYTES;
  return true;
}
static void copy_method(Raster3d *r, uint32_t subchannel, uint32_t byte_offset, const uint32_t *data, uint32_t n) {
  Gpu_Memory mem = k_mem;
  mem.renderer = r;
  if (g_copy_kinds) mem.page_kind = copy_page_kind;
  for (uint32_t i = 0; i < n; i++) gpu_channel_method(&g_copy_channel, &mem, subchannel, byte_offset / 4u + i, data[i]);
}

/* A rectangle of KEEP_SRC's bytes into the target at `at`, by the copy
 * engine or inline. */
static void copy_into(Raster3d *r, uint64_t at, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t block_height_log2,
                      bool inline_data) {
  const uint32_t row = RT_SIZE * 4u;
  if (inline_data) {
    const uint32_t setup[13] = {w * 4u, h, (uint32_t)(at >> 32), (uint32_t)at, 0, block_height_log2 << 4, row, RT_SIZE, 1, 0, x * 4u, y, 0};
    copy_method(r, 0, 0x180, setup, 13);
    const uint32_t word = KEEP_WRITTEN * 0x01010101u;
    for (uint32_t i = 0; i < w * h; i++) copy_method(r, 0, 0x1b4, &word, 1);
    return;
  }
  const uint32_t lines[8] = {(uint32_t)(KEEP_SRC >> 32), (uint32_t)KEEP_SRC, (uint32_t)(at >> 32), (uint32_t)at, w * 4u, 0, w * 4u, h};
  const uint32_t dst[6] = {block_height_log2 << 4, row, RT_SIZE, 1, 0, (x * 4u) | (y << 16)};
  const uint32_t launch = 2u | (1u << 7) | (1u << 9);
  copy_method(r, 1, 0x400, lines, 8);
  copy_method(r, 1, 0x70c, dst, 6);
  copy_method(r, 1, 0x300, &launch, 1);
}

static void test_gpu_copies_into_target(Raster3d *r) {
  const uint64_t at = RT_BL + KEEP_RT_OFFSET;
  static uint8_t saved_src[RT_SIZE * RT_SIZE * 4u], saved_out[RT_SIZE * RT_SIZE * 4u];
  memcpy(saved_src, g_gpu + (KEEP_SRC - GPU_BASE), sizeof(saved_src));
  memcpy(saved_out, g_gpu + (KEEP_OUT - GPU_BASE), sizeof(saved_out));
  memset(g_gpu + (KEEP_SRC - GPU_BASE), KEEP_WRITTEN, sizeof(saved_src));
  gpu_channel_init(&g_copy_channel);
  g_copy_channel.subchannel_class[0] = GPU_CLASS_3D;
  g_copy_channel.subchannel_class[1] = GPU_CLASS_DMA;
  g_copy_channel.subchannel_class[2] = GPU_CLASS_2D;
  static Gpu_Stream stream;
  const uint32_t features = GPU_CONSUMER_READBACK;
  const uint64_t block_row = (uint64_t)RT_SIZE * 4u * KEEP_BLOCK_ROWS;
  for (uint32_t inline_data = 0; inline_data < 2u; inline_data++) {
    g_gpu_rt_bl = true;
    g_gpu_rt_offset = KEEP_RT_OFFSET;
    (void)gpu_draw_once(r, FRONT_CW_REG);
    memset(g_gpu + (at - GPU_BASE), 0, RT_SIZE * RT_SIZE * 4u);
    gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
    memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
    raster3d_set_gpu(r, &stream);
    g_readbacks = 0;
    Raster3d_Gpu_Surface *s = NULL;
    for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++)
      if (r->gpu_surfaces[i].in_use && r->gpu_surfaces[i].address == at && !r->gpu_surfaces[i].depth) s = &r->gpu_surfaces[i];
    CHECK(s != NULL, "copy into a target: it is a GPU surface");
    if (!s) break;
    copy_into(r, at, KEEP_X, KEEP_Y, KEEP_W, KEEP_H, 0, inline_data); /* one-GOB blocks: not the target's layout */
    s->stale = false;
    copy_into(r, at, 0, 0, RT_SIZE, KEEP_BLOCK_ROWS, 1, inline_data);
    CHECK(g_readbacks == 0, "a copy of whole block rows, or in another layout, waits for nothing (%u, inline %u)", g_readbacks, inline_data);
    CHECK(s->stale && s->stale_lo == 0 && s->stale_hi == block_row, "only the block rows written are stale: %llx-%llx",
          (unsigned long long)s->stale_lo, (unsigned long long)s->stale_hi);
    copy_into(r, at, KEEP_X, KEEP_Y, KEEP_W, KEEP_H, 1, inline_data);
    CHECK(g_readbacks == 1, "the drawn texels beside a smaller copy are read back (%u, inline %u)", g_readbacks, inline_data);
    CHECK(s->stale && s->stale_lo >= block_row && s->stale_hi <= 2u * block_row, "its block row alone is stale: %llx-%llx",
          (unsigned long long)s->stale_lo, (unsigned long long)s->stale_hi);
    uint32_t right = 0;
    for (uint32_t y = 0; y < RT_SIZE; y++)
      for (uint32_t x = 0; x < RT_SIZE; x++) {
        const uint8_t *g = pixel(at, true, x, y);
        const bool written = x >= KEEP_X && x < KEEP_X + KEEP_W && y >= KEEP_Y && y < KEEP_Y + KEEP_H;
        right += written ? g[0] == KEEP_WRITTEN && g[3] == KEEP_WRITTEN : g[0] == x && g[1] == y && g[2] == 0x5a;
      }
    CHECK(right == RT_SIZE * RT_SIZE, "guest memory has the copy and what was drawn around it: %u texels (inline %u)", right, inline_data);
    copy_into(r, at, KEEP_X, 2u * KEEP_Y, KEEP_W, KEEP_H, 1, inline_data);
    /* The GPU reads the target: the copies go up to it. */
    const Raster3d_Surface_Ref src = {at, RT_SIZE, RT_SIZE, PLAIN_RGBA8, true, 1, 0, 0};
    const Raster3d_Surface_Ref dst = {DEPTH_COPY_DST, RT_SIZE, RT_SIZE, PLAIN_RGBA8, true, 1, 0, 0};
    const int32_t rect[4] = {0, 0, (int32_t)RT_SIZE, (int32_t)RT_SIZE};
    CHECK(raster3d_gpu_copy(r, &k_mem, &src, &dst, rect, rect, false) && !s->stale, "the GPU reads the target");
    copy_into(r, at, KEEP_X, KEEP_Y, KEEP_W, KEEP_H, 1, inline_data);
    CHECK(g_readbacks == 1, "not drawn since: not read back again (%u, inline %u)", g_readbacks, inline_data);
    /* Written whole, then in part: all of it is the guest's. */
    s->written = ++r->tick;
    copy_into(r, at, 0, 0, RT_SIZE, RT_SIZE, 1, inline_data);
    copy_into(r, at, KEEP_X, KEEP_Y, KEEP_W, KEEP_H, 1, inline_data);
    CHECK(g_readbacks == 1, "nothing drawn is left in a target written whole (%u, inline %u)", g_readbacks, inline_data);
    raster3d_set_gpu(r, NULL);
  }
  /* A 2D copy out of the target's second block row, named by its own
   * address: guest memory is all it can read. */
  (void)gpu_draw_once(r, FRONT_CW_REG);
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, &stream);
  const uint64_t inside = at + block_row;
  const uint32_t from[10] = {PLAIN_RGBA8, 0, 1u << 4, 1, 0, 0, RT_SIZE, KEEP_BLOCK_ROWS, (uint32_t)(inside >> 32), (uint32_t)inside};
  const uint32_t to[10] = {PLAIN_RGBA8, 1, 0, 1, 0, RT_SIZE * 4u, RT_SIZE, KEEP_BLOCK_ROWS, (uint32_t)(KEEP_OUT >> 32), (uint32_t)KEEP_OUT};
  const uint32_t whole[12] = {0, 0, RT_SIZE, KEEP_BLOCK_ROWS, 0, 1, 0, 1, 0, 0, 0, 0}, srccopy = 3u, corner = 1u;
  copy_method(r, 2, 0x230, from, 10);
  copy_method(r, 2, 0x200, to, 10);
  copy_method(r, 2, 0x2ac, &srccopy, 1);
  copy_method(r, 2, 0x88c, &corner, 1);
  copy_method(r, 2, 0x8b0, whole, 12);
  uint32_t right = 0;
  for (uint32_t i = 0; i < RT_SIZE * KEEP_BLOCK_ROWS; i++) {
    const uint8_t *g = g_gpu + (KEEP_OUT - GPU_BASE) + i * 4u;
    right += g[0] == i % RT_SIZE && g[1] == KEEP_BLOCK_ROWS + i / RT_SIZE && g[2] == 0x5a;
  }
  CHECK(right == RT_SIZE * KEEP_BLOCK_ROWS && g_copy_channel.faults == 0, "a 2D copy out of a target's middle reads what was drawn: %u texels", right);
  raster3d_set_gpu(r, NULL);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  memcpy(g_gpu + (KEEP_SRC - GPU_BASE), saved_src, sizeof(saved_src));
  memcpy(g_gpu + (KEEP_OUT - GPU_BASE), saved_out, sizeof(saved_out));
}

/* `bytes` plain ones of KEEP_SRC to `to`, by the copy engine or inline. */
static void plain_into(Raster3d *r, uint64_t to, uint32_t bytes, bool inline_data) {
  if (inline_data) {
    const uint32_t setup[13] = {bytes, 1, (uint32_t)(to >> 32), (uint32_t)to, 0, 0, 0, 0, 0, 0, 0, 0, 1u};
    const uint32_t word = KEEP_WRITTEN * 0x01010101u;
    copy_method(r, 0, 0x180, setup, 13);
    for (uint32_t i = 0; i < bytes / 4u; i++) copy_method(r, 0, 0x1b4, &word, 1);
    return;
  }
  const uint32_t lines[8] = {(uint32_t)(KEEP_SRC >> 32), (uint32_t)KEEP_SRC, (uint32_t)(to >> 32), (uint32_t)to, 0, 0, bytes, 1};
  const uint32_t launch = 2u | (1u << 7) | (1u << 8);
  copy_method(r, 1, 0x400, lines, 8);
  copy_method(r, 1, 0x300, &launch, 1);
}

/* GPU mode: plain bytes into a drawn target's memory, in pages of a
 * block-linear kind. A piece from its start on is a piece of the target:
 * what was drawn beside it is kept. All of it, or a piece that begins
 * elsewhere: nothing is waited for, and no old picture goes over bytes the
 * CPU may have put there since. */
static void test_gpu_plain_bytes_into_target(Raster3d *r) {
  const uint64_t at = RT_BL + KEEP_RT_OFFSET;
  const uint32_t whole = RT_SIZE * RT_SIZE * 4u, piece = 256u, features = GPU_CONSUMER_READBACK;
  static uint8_t saved_src[RT_SIZE * RT_SIZE * 4u];
  static Gpu_Stream stream;
  memcpy(saved_src, g_gpu + (KEEP_SRC - GPU_BASE), sizeof(saved_src));
  memset(g_gpu + (KEEP_SRC - GPU_BASE), KEEP_WRITTEN, sizeof(saved_src));
  for (uint32_t inline_data = 0; inline_data < 2u; inline_data++) {
    g_gpu_rt_bl = true;
    g_gpu_rt_offset = KEEP_RT_OFFSET;
    (void)gpu_draw_once(r, FRONT_CW_REG);
    memset(g_gpu + (at - GPU_BASE), 0x11, whole);
    gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
    memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
    raster3d_set_gpu(r, &stream);
    g_readbacks = 0;
    g_copy_kinds = true;
    Raster3d_Gpu_Surface *s = NULL;
    for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++)
      if (r->gpu_surfaces[i].in_use && r->gpu_surfaces[i].address == at && !r->gpu_surfaces[i].depth) s = &r->gpu_surfaces[i];
    CHECK(s != NULL, "plain bytes into a target: it is a GPU surface");
    if (!s) break;
    uint32_t kept = 0;
    plain_into(r, at + 0x1000u, piece, inline_data);
    for (uint32_t i = 0; i < whole; i++) kept += g_gpu[at - GPU_BASE + i] == 0x11;
    CHECK(g_readbacks == 0 && kept == whole - piece, "a piece from elsewhere on: no old picture over it (%u, %u bytes, inline %u)",
          g_readbacks, kept, inline_data);
    s->stale = false;
    plain_into(r, at, whole, inline_data);
    CHECK(g_readbacks == 0, "all of the target: nothing to wait for (%u, inline %u)", g_readbacks, inline_data);
    s->stale = false;
    for (uint32_t n = 1; n <= 2u; n++) { /* two pieces of 4 rows of the first GOB */
      plain_into(r, at + (n - 1u) * piece, piece, inline_data);
      uint32_t right = 0;
      for (uint32_t y = 0; y < RT_SIZE; y++)
        for (uint32_t x = 0; x < RT_SIZE; x++) {
          const uint8_t *g = pixel(at, true, x, y);
          right += x < 16u && y < 4u * n ? g[0] == KEEP_WRITTEN && g[3] == KEEP_WRITTEN : g[0] == x && g[1] == y && g[2] == 0x5a;
        }
      CHECK(g_readbacks == 1u && right == RT_SIZE * RT_SIZE, "piece %u and what was drawn around it: %u texels, %u read back (inline %u)", n,
            right, g_readbacks, inline_data);
    }
    g_copy_kinds = false;
    raster3d_set_gpu(r, NULL);
  }
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  memcpy(g_gpu + (KEEP_SRC - GPU_BASE), saved_src, sizeof(saved_src));
}

/* GPU mode: a Z16 target whose bytes the guest wrote over, then the
 * destination of a depth copy: the copy is the newest there, so it is what
 * a copy out of the target reads back - whether a draw sampled it between
 * the two or not. */
static void test_gpu_depth_copy_after_write(Raster3d *r) {
  static Gpu_Stream stream;
  const uint32_t features = GPU_CONSUMER_READBACK;
  const uint64_t bytes = RT_SIZE * RT_SIZE * 2u;
  const Raster3d_Surface_Ref src = {ZT, RT_SIZE, RT_SIZE, R16_UNORM_FORMAT, true, 1, 0, 0};
  const Raster3d_Surface_Ref dst = {RT_BL, RT_SIZE, RT_SIZE, R16_UNORM_FORMAT, true, 1, 0, 0};
  const int32_t rect[4] = {0, 0, (int32_t)RT_SIZE, (int32_t)RT_SIZE};
  for (uint32_t sampled = 0; sampled < 2u; sampled++) {
    gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
    raster3d_set_gpu(r, &stream);
    base_state(RT, false, PS_OFFSET);
    g_regs[0x3f8] = (uint32_t)(ZT >> 32);
    g_regs[0x3f9] = (uint32_t)ZT;
    g_regs[0x3fa] = ZT_Z16;
    g_regs[0x3fb] = 1u << 4; /* blocks two GOBs high */
    g_regs[0x48a] = RT_SIZE;
    g_regs[0x48b] = RT_SIZE;
    g_regs[0x54e] = 1;
    raster3d_begin_submission(r);
    raster3d_clear(r, g_regs, &k_mem, 1u);
    CHECK(raster3d_gpu_copy(r, &k_mem, &src, &dst, rect, rect, false), "Z16 copy: makes the target");
    raster3d_sync_range(r, &k_mem, RT_BL, bytes, true);
    CHECK(raster3d_gpu_copy(r, &k_mem, &src, &dst, rect, rect, false), "Z16 copy: over the guest's bytes");
    raster3d_set_gpu(r, NULL);
    if (sampled) {
      g_gpu_textured = true;
      g_tic_rt_bl_width = RT_SIZE;
      const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
      g_tic_rt_bl_width = 0;
      g_gpu_textured = false;
      CHECK(seen.count == 1u, "Z16 copy: sampled by a draw");
    }
    gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
    memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
    raster3d_set_gpu(r, &stream);
    memset(g_gpu + (RT_BL - GPU_BASE), 0, bytes);
    g_readbacks = 0;
    raster3d_gpu_read_back(r, &k_mem, RT_BL, bytes);
    uint32_t right = 0;
    for (uint32_t y = 0; y < RT_SIZE; y++)
      for (uint32_t x = 0; x < RT_SIZE; x++) {
        const uint8_t *g = g_gpu + (RT_BL - GPU_BASE) + block_linear_offset(x * 2u, y, RT_SIZE * 2u, 1);
        right += g[0] == x && g[1] == y;
      }
    CHECK(g_readbacks == 1u && right == RT_SIZE * RT_SIZE, "Z16 copy: read back (%u readbacks, %u texels, sampled %u)", g_readbacks, right,
          sampled);
    raster3d_set_gpu(r, NULL);
  }
  g_regs[0x54e] = 0;
}

/* GPU mode: render targets aliasing the same bytes are read back in the
 * order they were drawn, so the guest bytes hold the last one drawn: A
 * (64x64), then B (32x32) over its start, then A again - A's texels win.
 * Byte 2048 is A's texel (32, 0) and B's texel (0, 16). */
#define ALIAS_SMALL_SIZE 32u
#define ALIAS_CHECK_X 32u
static void test_gpu_read_back_aliases(Raster3d *r) {
  g_gpu_rt_bl = true;
  g_gpu_rt_offset = READBACK_RT_OFFSET;
  (void)gpu_draw_once(r, FRONT_CW_REG); /* A */
  g_rt_width = g_rt_height = ALIAS_SMALL_SIZE;
  (void)gpu_draw_once(r, FRONT_CW_REG); /* B */
  g_rt_width = g_rt_height = RT_SIZE;
  (void)gpu_draw_once(r, FRONT_CW_REG); /* A again */
  const uint64_t at = RT_BL + READBACK_RT_OFFSET;
  static Gpu_Stream stream;
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
  const uint32_t features = GPU_CONSUMER_READBACK;
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, &stream);
  const uint32_t before = g_readbacks;
  raster3d_gpu_read_back(r, &k_mem, at, RT_SIZE * RT_SIZE * 4u);
  const uint8_t *g = pixel(at, true, ALIAS_CHECK_X, 0);
  CHECK(g_readbacks - before == 2u, "both aliasing targets read back (%u)", g_readbacks - before);
  CHECK(g[0] == ALIAS_CHECK_X && g[1] == 0 && g[3] == 0x70u + g_readbacks - 1u,
        "the one drawn last read back last: A's texel (%u, 0) is %u, %u, readback %u", ALIAS_CHECK_X, g[0], g[1],
        (uint32_t)g[3] - 0x70u);
  raster3d_set_gpu(r, NULL);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
}

/* GPU mode, small colour targets (stream version 21): drawn in a frame,
 * the end of the submission that drew them asks for their texels, and the
 * answers go into guest memory in order - unless the guest wrote those
 * bytes meanwhile. The target is Breath of the Wild's reduced actor
 * buffer: 16x4 RGBA16_UNORM, kept exact with GPU_DEVICE_NORM16. */
#define SMALL_RT_OFFSET 0x60000u /* RT_BL + this */
#define SMALL_RT_WIDTH 16u
#define SMALL_RT_HEIGHT 4u
#define SMALL_RT_FORMAT 0xC6u /* R16G16B16A16_UNORM */
#define SMALL_RT_BPP 8u
#define SMALL_RT_ROW (SMALL_RT_WIDTH * SMALL_RT_BPP)
#define SMALL_LAG_FRAMES 3u /* raster3d.c SMALL_TARGET_LAG: tiled answers are waited for this old */
static uint32_t g_small_asks;
static bool g_small_hold; /* each answer one more than the last */
/* Answers what `stream` holds; `status` 0: leaves the answers out. */
static void small_consumer(Gpu_Stream *stream, uint32_t status, uint8_t fill) {
  gpu_stream_publish(stream);
  Gpu_Stream_Record rec;
  while (gpu_stream_read(g_stream_header, &rec)) {
    Gpu_Rec_Readback rb;
    if (rec.type == GPU_REC_READBACK && rec.payload_bytes >= sizeof(rb)) {
      memcpy(&rb, rec.payload, sizeof(rb));
      g_small_asks++;
      CHECK(rb.flags == GPU_READBACK_LATER && rb.width == SMALL_RT_WIDTH && rb.height == SMALL_RT_HEIGHT &&
                rb.bytes_per_pixel == SMALL_RT_BPP,
            "a small target is asked for as it is (%ux%u, %u bytes, flags %u)", rb.width, rb.height, rb.bytes_per_pixel, rb.flags);
      uint8_t *dest = (uint8_t *)(uintptr_t)rb.dest;
      if (status) {
        memset(dest + GPU_READBACK_PIXELS, fill, SMALL_RT_ROW * SMALL_RT_HEIGHT);
        if (g_small_hold) fill++;
        memcpy(dest + GPU_READBACK_SEQUENCE, &rb.sequence, sizeof(rb.sequence));
        __atomic_store_n((uint32_t *)(void *)dest, status, __ATOMIC_RELEASE);
      }
    }
    gpu_stream_consume(g_stream_header, &rec);
  }
}

static uint8_t *small_target_byte(uint32_t x, uint32_t y) { /* tiled in RT_BL, or plain rows in RT */
  return g_gpu_rt_bl ? &g_gpu[RT_BL + SMALL_RT_OFFSET - GPU_BASE + block_linear_offset(x, y, SMALL_RT_ROW, 1)]
                     : &g_gpu[RT - GPU_BASE + y * SMALL_RT_ROW + x];
}

static bool small_target_holds(uint8_t value) {
  for (uint32_t y = 0; y < SMALL_RT_HEIGHT; y++)
    for (uint32_t x = 0; x < SMALL_RT_ROW; x++)
      if (*small_target_byte(x, y) != value) return false;
  return true;
}

static void small_target_fill(uint8_t value) {
  for (uint32_t y = 0; y < SMALL_RT_HEIGHT; y++)
    for (uint32_t x = 0; x < SMALL_RT_ROW; x++)
      *small_target_byte(x, y) = value;
}

/* One submission drawing the target. */
static void small_submission(Raster3d *r) {
  draw_arrays(r, 4, 3);
  raster3d_fence(r, &k_mem);
}

/* The consumer answers while the producer waits for it: with what
 * g_small_answer says, after the guest wrote g_small_guest (0: nothing). */
static uint32_t g_small_waits;
static uint32_t g_small_status;
static uint8_t g_small_answer, g_small_guest;
static void small_wait(void *user, volatile int32_t *word, int32_t expected) {
  (void)word;
  (void)expected;
  g_small_waits++;
  if (g_small_guest) small_target_fill(g_small_guest);
  if (g_small_status) small_consumer((Gpu_Stream *)user, g_small_status, g_small_answer);
}

/* One frame of the title: draws the target, ends the frame, and the next
 * frame's first fence. */
static void small_frame(Raster3d *r) {
  small_submission(r);
  (void)raster3d_end_frame(r);
  raster3d_fence(r, &k_mem);
}

/* Plain rows: the CPU reads these. The answer is not waited for at its own
 * fence but lands a frame later; vi waits for the count raster3d_end_frame
 * gave (raster3d_linear_landed) before the title's next frame. */
static void small_targets_in_rows(Raster3d *r, Gpu_Stream *stream) {
  g_gpu_rt_bl = false;
  g_rt_pitch = SMALL_RT_ROW;
  small_target_fill(0);
  (void)gpu_draw_once(r, FRONT_CW_REG); /* through a stream of its own, over the same ring */
  gpu_stream_init(stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, NULL, NULL);
  raster3d_set_gpu(r, stream);
  const uint32_t features = GPU_CONSUMER_READBACK | GPU_CONSUMER_READBACK_LATER;
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  g_small_asks = 0;
  stream->wait = small_wait;
  stream->wait_user = stream;
  g_small_waits = 0;
  g_small_status = GPU_READBACK_OK;
  g_small_answer = 0x5a;
  small_submission(r);
  CHECK(g_small_waits == 0 && small_target_holds(0), "not waited for at its own fence (%u waits)", g_small_waits);
  const uint32_t asked = raster3d_end_frame(r);
  CHECK(!raster3d_linear_landed(r, asked), "the frame's count is not landed yet");
  raster3d_fence(r, &k_mem);
  CHECK(g_small_asks == 1 && g_small_waits == 1 && small_target_holds(0x5a),
        "it lands at the next frame's first fence (%u asks, %u waits)", g_small_asks, g_small_waits);
  CHECK(raster3d_linear_landed(r, asked), "and the frame's count is landed");
  CHECK(raster3d_linear_landed(r, asked + 1u), "a count not yet asked for is never waited for");
  raster3d_fence(r, &k_mem);
  CHECK(g_small_asks == 1 && g_small_waits == 1, "nothing drawn: nothing asked, nothing waited for (%u, %u)", g_small_asks, g_small_waits);
  /* An answer already there lands at the next fence, with no wait. */
  small_submission(r);
  small_consumer(stream, GPU_READBACK_OK, 0x5b);
  raster3d_fence(r, &k_mem);
  CHECK(g_small_waits == 1 && small_target_holds(0x5b), "an answer already there lands without a wait (%u waits)", g_small_waits);
  /* A title reading one texel a frame through one target gets every one. */
  g_small_asks = 0;
  for (uint8_t v = 0x61; v < 0x64; v++) {
    g_small_answer = v;
    small_frame(r);
    CHECK(small_target_holds(v), "each drawing lands, a frame later (%02x)", v);
  }
  CHECK(g_small_asks == 3, "and is asked for once (%u)", g_small_asks);
  g_small_guest = 0x77; /* the guest reuses the memory */
  small_frame(r);
  CHECK(small_target_holds(0x77), "bytes the guest wrote meanwhile stay");
  g_small_guest = 0;
  g_small_status = GPU_READBACK_FAILED;
  small_frame(r);
  CHECK(small_target_holds(0x77), "a failed answer writes nothing");
  /* No answer: the wait ends, and the answer is not taken for a later one. */
  g_small_status = 0;
  g_small_waits = 0;
  small_submission(r);
  const uint32_t missing = raster3d_end_frame(r);
  raster3d_fence(r, &k_mem);
  CHECK(g_small_waits > 1 && small_target_holds(0x77), "a missing answer is given up (%u waits)", g_small_waits);
  CHECK(raster3d_linear_landed(r, missing), "and counts as landed: vi does not wait for it");
  small_consumer(stream, GPU_READBACK_OK, 0x13);
  raster3d_fence(r, &k_mem);
  CHECK(small_target_holds(0x77), "and does not land late");
  g_small_status = GPU_READBACK_OK;
  g_small_answer = 0x44;
  small_frame(r);
  CHECK(small_target_holds(0x44), "the next one lands");
  CHECK(raster3d_small_targets_read(r), "the title has targets its CPU reads");
  g_rt_pitch = 0;
}

/* GPU mode, targets over the small ones' size: one in plain rows is the
 * CPU's to read (Breath of the Wild's grass map). Its texels are asked for
 * at the fence of the submission that drew it, once per drawing, and
 * waited for only in the next frame; a tiled one is not asked for. */
#define ROWS_RT_BYTES (RT_SIZE * RT_SIZE * 4u)
static uint32_t g_rows_asks, g_rows_waits;
static uint8_t g_rows_answer; /* 0: what is asked for gets no answer */
static void rows_consumer(Gpu_Stream *stream) {
  gpu_stream_publish(stream);
  Gpu_Stream_Record rec;
  while (gpu_stream_read(g_stream_header, &rec)) {
    Gpu_Rec_Readback rb;
    if (rec.type == GPU_REC_READBACK && rec.payload_bytes >= sizeof(rb)) {
      memcpy(&rb, rec.payload, sizeof(rb));
      g_rows_asks++;
      CHECK(rb.flags == GPU_READBACK_LATER, "a target in rows is asked for without waiting (flags %u)", rb.flags);
      uint8_t *dest = (uint8_t *)(uintptr_t)rb.dest;
      if (g_rows_answer) {
        memset(dest + GPU_READBACK_PIXELS, g_rows_answer, (size_t)rb.width * rb.height * rb.bytes_per_pixel);
        memcpy(dest + GPU_READBACK_SEQUENCE, &rb.sequence, sizeof(rb.sequence));
        __atomic_store_n((uint32_t *)(void *)dest, GPU_READBACK_OK, __ATOMIC_RELEASE);
      }
    }
    gpu_stream_consume(g_stream_header, &rec);
  }
}

static void rows_wait(void *user, volatile int32_t *word, int32_t expected) {
  (void)word;
  (void)expected;
  g_rows_waits++;
  rows_consumer((Gpu_Stream *)user);
}

static bool rows_target_holds(uint8_t value) {
  const uint8_t *at = &g_gpu[RT - GPU_BASE];
  for (uint32_t i = 0; i < ROWS_RT_BYTES; i++)
    if (at[i] != value) return false;
  return true;
}

/* A 512x512 A8B8G8R8 target in plain rows (1 MiB) is written back too:
 * Breath of the Wild's CPU reads its grass colours from one, which tint the
 * blades a sword cuts (black while only 256 KiB were covered). It spans
 * other fixtures' memory, which is put back after. */
#define ROWS_LARGE_SIZE 512u
#define ROWS_LARGE_BYTES (ROWS_LARGE_SIZE * ROWS_LARGE_SIZE * 4u)
#define ROWS_LARGE_ANSWER 0x5cu
static uint8_t g_rows_large_saved[ROWS_LARGE_BYTES];
static void test_gpu_rows_target_large(Raster3d *r, Gpu_Stream *stream, uint32_t features) {
  uint8_t *at = &g_gpu[RT - GPU_BASE];
  memcpy(g_rows_large_saved, at, ROWS_LARGE_BYTES);
  g_rt_width = g_rt_height = ROWS_LARGE_SIZE;
  (void)gpu_draw_once(r, FRONT_CW_REG);
  gpu_stream_init(stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, NULL, NULL);
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, stream);
  stream->wait = rows_wait;
  stream->wait_user = stream;
  g_rows_asks = 0;
  g_rows_answer = ROWS_LARGE_ANSWER;
  small_submission(r);
  rows_consumer(stream);
  raster3d_fence(r, &k_mem);
  CHECK(g_rows_asks == 1, "a 1 MiB target in rows is asked for (%u asks)", g_rows_asks);
  bool holds = true;
  for (uint32_t i = 0; i < ROWS_LARGE_BYTES && holds; i++) holds = at[i] == ROWS_LARGE_ANSWER;
  CHECK(holds, "and its texels reach guest memory");
  raster3d_set_gpu(r, NULL);
  g_rt_width = g_rt_height = RT_SIZE;
  memcpy(at, g_rows_large_saved, ROWS_LARGE_BYTES);
}

static void test_gpu_rows_targets(Raster3d *r) {
  static Gpu_Stream stream;
  g_gpu_rt_bl = false;
  (void)gpu_draw_once(r, FRONT_CW_REG);
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, NULL, NULL);
  const uint32_t features = GPU_CONSUMER_READBACK | GPU_CONSUMER_READBACK_LATER;
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, &stream);
  stream.wait = rows_wait;
  stream.wait_user = &stream;
  g_rows_answer = 0x11;
  for (uint32_t k = 0; k < 4u; k++) { /* and whatever earlier tests left in rows */
    small_submission(r);
    rows_consumer(&stream);
    raster3d_fence(r, &k_mem);
  }
  CHECK(rows_target_holds(0x11), "a target in rows is written to guest memory");

  g_rows_asks = g_rows_waits = 0;
  g_rows_answer = 0x22;
  small_submission(r);
  CHECK(g_rows_waits == 0 && rows_target_holds(0x11), "its own fence waits for nothing (%u)", g_rows_waits);
  rows_consumer(&stream);
  CHECK(g_rows_asks == 1, "one drawing is asked for once (%u)", g_rows_asks);
  raster3d_fence(r, &k_mem);
  CHECK(g_rows_waits == 0 && rows_target_holds(0x22), "an answer that is there lands at the next fence (%u waits)", g_rows_waits);
  raster3d_fence(r, &k_mem);
  rows_consumer(&stream);
  CHECK(g_rows_asks == 1, "nothing drawn since: nothing asked (%u)", g_rows_asks);

  g_rows_answer = 0x33;
  small_submission(r);
  raster3d_end_frame(r);
  raster3d_fence(r, &k_mem);
  CHECK(g_rows_waits == 1 && rows_target_holds(0x33), "a frame later it is waited for (%u waits)", g_rows_waits);

  /* Two drawings on their way: both land, the later one last. */
  g_rows_answer = 0x44;
  small_submission(r);
  rows_consumer(&stream);
  draw_arrays(r, 4, 3); /* lands the first */
  CHECK(rows_target_holds(0x44), "an answer lands at a draw too");
  raster3d_fence(r, &k_mem);
  small_submission(r);
  g_rows_answer = 0x55;
  rows_consumer(&stream);
  raster3d_fence(r, &k_mem);
  CHECK(rows_target_holds(0x55), "two on their way both land");

  small_submission(r);
  rows_consumer(&stream);
  memset(&g_gpu[RT - GPU_BASE], 0x77, ROWS_RT_BYTES); /* the guest reuses the memory */
  raster3d_fence(r, &k_mem);
  CHECK(rows_target_holds(0x77), "bytes the guest wrote meanwhile stay");

  g_rows_answer = 0; /* none comes: given up, and the next one lands */
  small_submission(r);
  raster3d_end_frame(r);
  raster3d_fence(r, &k_mem);
  CHECK(rows_target_holds(0x77), "a missing answer writes nothing");
  g_rows_answer = 0x66;
  small_submission(r);
  rows_consumer(&stream);
  raster3d_fence(r, &k_mem);
  CHECK(rows_target_holds(0x66), "the next one lands");

  raster3d_set_gpu(r, NULL);
  g_gpu_rt_bl = true;
  g_gpu_rt_offset = READBACK_RT_OFFSET;
  (void)gpu_draw_once(r, FRONT_CW_REG);
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, NULL, NULL);
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, &stream);
  g_rows_asks = 0;
  small_submission(r);
  rows_consumer(&stream);
  CHECK(g_rows_asks == 0, "a tiled target stays on the GPU (%u asks)", g_rows_asks);
  raster3d_set_gpu(r, NULL);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  test_gpu_rows_target_large(r, &stream, features);
}

static void test_gpu_small_targets(Raster3d *r) {
  const uint32_t saved_mask = r->gpu_compression;
  raster3d_set_gpu_compression(r, GPU_DEVICE_NORM16);
  g_gpu_rt_bl = true;
  g_gpu_rt_offset = SMALL_RT_OFFSET;
  g_rt_format = SMALL_RT_FORMAT;
  g_rt_width = SMALL_RT_WIDTH;
  g_rt_height = SMALL_RT_HEIGHT;
  small_target_fill(0);
  const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.last_texture_format == GPU_FMT_RGBA16_UNORM, "RGBA16_UNORM is kept exact (GPU format %u)", seen.last_texture_format);
  static Gpu_Stream stream;
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, NULL, NULL);
  raster3d_set_gpu(r, &stream);
  g_small_asks = 0;
  small_submission(r);
  small_consumer(&stream, GPU_READBACK_OK, 0x11);
  CHECK(g_small_asks == 0, "nothing is asked of a consumer that does not offer it (%u)", g_small_asks);
  const uint32_t features = GPU_CONSUMER_READBACK | GPU_CONSUMER_READBACK_LATER;
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  small_submission(r);
  small_consumer(&stream, GPU_READBACK_OK, 0x5a);
  CHECK(g_small_asks == 1 && small_target_holds(0), "the submission's end asks once, and waits for nothing (%u)", g_small_asks);
  raster3d_fence(r, &k_mem);
  small_consumer(&stream, 0, 0);
  CHECK(g_small_asks == 1 && small_target_holds(0x5a), "the answer is in guest memory, nothing drawn is not asked for (%u)", g_small_asks);
  /* Two answers on their way: both land, in order (a title reading one
   * texel a frame through one target gets every one). */
  small_submission(r);
  small_consumer(&stream, GPU_READBACK_OK, 0x61);
  g_small_hold = true;
  small_submission(r); /* lands 0x61 */
  small_submission(r);
  CHECK(small_target_holds(0x61), "the first answer lands while later ones are asked for");
  small_consumer(&stream, GPU_READBACK_OK, 0x62);
  g_small_hold = false;
  CHECK(g_small_asks == 4, "each drawing is asked for, answers on their way or not (%u)", g_small_asks);
  raster3d_fence(r, &k_mem);
  CHECK(small_target_holds(0x63), "both landed, the later one last");
  small_submission(r);
  raster3d_set_gpu(r, &stream); /* forgets that one */
  small_consumer(&stream, 0, 0);
  small_submission(r);
  small_consumer(&stream, GPU_READBACK_OK, 0x6b);
  small_target_fill(0x77); /* the guest reuses the memory */
  raster3d_fence(r, &k_mem);
  CHECK(small_target_holds(0x77), "bytes the guest wrote meanwhile stay");
  small_submission(r);
  small_consumer(&stream, GPU_READBACK_FAILED, 0);
  raster3d_fence(r, &k_mem);
  CHECK(small_target_holds(0x77), "a failed answer writes nothing");
  /* An answer SMALL_LAG_FRAMES old is waited for (the GPU worker sends
   * the copies with the rest of its stream: a frame was too soon). */
  stream.wait = small_wait;
  stream.wait_user = &stream;
  g_small_waits = 0;
  g_small_status = GPU_READBACK_OK;
  g_small_answer = 0x44;
  small_submission(r);
  CHECK(g_small_waits == 0 && small_target_holds(0x77), "not waited for in its own frame (%u)", g_small_waits);
  for (uint32_t f = 1; f < SMALL_LAG_FRAMES; f++) {
    (void)raster3d_end_frame(r);
    raster3d_fence(r, &k_mem);
    CHECK(g_small_waits == 0 && small_target_holds(0x77), "nor %u frame(s) later (%u)", f, g_small_waits);
  }
  (void)raster3d_end_frame(r);
  raster3d_fence(r, &k_mem);
  CHECK(g_small_waits == 1 && small_target_holds(0x44), "waited for %u frames later (%u)", SMALL_LAG_FRAMES, g_small_waits);
  CHECK(!raster3d_small_targets_read(r), "no CPU reads a tiled one where it lies");
  stream.wait = NULL;
  small_targets_in_rows(r, &stream);
  raster3d_set_gpu(r, NULL);
  raster3d_set_gpu_compression(r, saved_mask);
  g_rt_format = 0xD5;
  g_rt_width = g_rt_height = RT_SIZE;
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
}

/* GPU mode: a render target re-described over the same bytes in another
 * format with the same texel size starts from the old view's texels
 * (REINTERPRET, stream version 11), not from guest memory - GPU drawing
 * never writes it back, so those bytes are stale. A different texel size
 * loads from guest memory as before. */
static void test_gpu_reinterpret(Raster3d *r) {
  Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1, "reinterpret: first draw"); /* an A8B8G8R8 target (earlier tests may have made it) */
  g_rt_format = 0xDE; /* R16G16_FLOAT: 4 bytes, like A8B8G8R8 */
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.last_texture_format == GPU_FMT_RG16_FLOAT, "reinterpret: RG16F view created");
  CHECK(seen.reinterprets == 1 && seen.reinterpret_src != 0 && seen.reinterpret_dst == seen.last_texture_id,
        "reinterpret: %u records, %u -> %u (new %u)", seen.reinterprets, seen.reinterpret_src, seen.reinterpret_dst,
        seen.last_texture_id);
  CHECK(seen.destroyed_id == seen.reinterpret_src && seen.texture_writes == 0, "reinterpret: old view destroyed (%u), no upload (%u)",
        seen.destroyed_id, seen.texture_writes);
  g_rt_format = 0xCA; /* R16G16B16A16_FLOAT: 8 bytes - another layout */
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.reinterprets == 0 && seen.texture_writes == 1, "reinterpret: 8-byte view loads (%u, %u)",
        seen.reinterprets, seen.texture_writes);
  g_rt_format = 0xD5;
}

/* GPU mode: the descriptor of an attribute nobody set up is empty, its type
 * included, for which vfetch (wgsl.c) gives (0, 0, 0, 1.0). */
static void test_gpu_unwritten_attribute(Raster3d *r) {
  static const uint32_t k_words[] = {ATTRIBUTE_AT_POWER_ON, (ATTRIBUTE_AT_POWER_ON & ~(1u << 6)) | 1u /* stream 1 is off */};
  for (uint32_t i = 0; i < 2u; i++) {
    g_attribute1 = k_words[i];
    const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
    uint32_t input[2][WGSL_VSI_WORDS];
    memcpy(input, g_seen_data + 4u * WGSL_DRAW_VS_INPUTS, sizeof(input));
    CHECK(seen.count == 1u && (seen.last.flags & GPU_DRAW_VERTEX_PULL) && input[0][1] && !input[1][1] && !input[1][2],
          "attribute word %x: %u draws, descriptor %x %x", k_words[i], seen.count, input[1][1], input[1][2]);
  }
  g_attribute1 = 0;
}

/* GPU mode: a bound target the pixel program has no output for still
 * takes the draw (the shader's default colour) - Tears of the Kingdom's
 * floor and wall G-buffer draws leave out its flag target, and keeping
 * the old contents kept old scenes' flags (dark blocks, cyan legs). A
 * draw that samples that target keeps it as it is: it is bound only to
 * be read (TOTK's half-res lighting binds the depth it samples). */
static void test_gpu_unexported_target(Raster3d *r) {
  g_gpu_rt_bl = true;
  g_unexported_rt0 = true;
  g_ps_override = PS_RT1_OFFSET;
  Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.last.target_count == 2u, "unexported: drawn (%u targets)", seen.last.target_count);
  CHECK(seen.last.targets[0].id != 0u && seen.last.targets[0].write_mask == 0xfu && seen.last.targets[1].id != 0u,
        "unexported: RT0 still written (id %u, mask %x)", seen.last.targets[0].id, seen.last.targets[0].write_mask);
  /* Breath of the Wild's tint on food in a lit cooking pot: a blended decal
   * over albedo and material id that outputs only the albedo. The id stays. */
  g_unexported_blend = true;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.last.targets[0].id == 0u && seen.last.targets[0].write_mask == 0u,
        "unexported + blended: RT0 kept (id %u, mask %x)", seen.last.targets[0].id, seen.last.targets[0].write_mask);
  CHECK(seen.last.targets[1].id != 0u && seen.last.targets[1].write_mask != 0u && seen.last.targets[1].blend == 1u,
        "unexported + blended: RT1 blended (blend %u)", seen.last.targets[1].blend);
  g_unexported_blend = false;
  g_gpu_textured = true;
  g_tic_rt_bl_width = RT_SIZE; /* the draw samples RT0's target */
  g_ps_override = PS_RT1_TEX_OFFSET;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1, "unexported + sampled: drawn");
  CHECK(seen.last.targets[0].id == 0u && seen.last.targets[0].write_mask == 0u && seen.last.targets[1].id != 0u,
        "unexported + sampled: RT0 kept (id %u, mask %x)", seen.last.targets[0].id, seen.last.targets[0].write_mask);
  g_tic_rt_bl_width = 0;
  g_gpu_textured = false;
  g_ps_override = 0;
  g_unexported_rt0 = false;
  g_gpu_rt_bl = false;
}

/* GPU mode: a depth test of EQUAL without depth writes goes to the GPU as
 * EQUAL. Tears of the Kingdom writes each pixel's material class as its
 * depth and draws each lighting variant's tiles at its class's depth with
 * EQUAL; as LESS_EQUAL, a variant lit every higher class too (a white sky
 * and a black horizon band high above Hyrule). */
static void test_gpu_depth_equal(Raster3d *r) {
  g_depth_func = FUNC_EQUAL;
  const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.last.depth_test == 1u && seen.last.depth_write == 0u, "depth EQUAL: drawn, tested, not written");
  CHECK(seen.last.depth_compare == GPU_CMP_EQUAL, "depth EQUAL without writes stays EQUAL (%u)", seen.last.depth_compare);
  g_depth_func = 0;
}

/* GPU mode: a depth buffer larger than the colour target is bound, and
 * the draw keeps the colour target's size (Tears of the Kingdom's weapon
 * icons: 144x144 colour over a 160x144 depth buffer, which its light
 * volumes test against). A smaller one is bound too (Breath of the Wild's
 * 96x45 sun-shaft slices over an 80x45 depth buffer); the consumer draws
 * only over the overlap. */
#define ZETA_LARGER (RT_SIZE + 16u)
#define ZETA_SMALLER (RT_SIZE / 2u)
static void test_gpu_depth_larger(Raster3d *r) {
  g_depth_func = FUNC_EQUAL;
  g_zeta_size = ZETA_LARGER;
  Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.last.depth_id != 0u && seen.last.depth_test == 1u, "larger depth buffer: bound and tested");
  CHECK(seen.last.scissor[2] <= (int32_t)RT_SIZE && seen.last.scissor[3] <= (int32_t)RT_SIZE,
        "larger depth buffer: the draw keeps the colour size (scissor %dx%d)", seen.last.scissor[2], seen.last.scissor[3]);
  g_zeta_size = ZETA_SMALLER;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.last.depth_id != 0u && seen.last.depth_test == 1u &&
            seen.last.scissor[2] <= (int32_t)RT_SIZE && seen.last.scissor[3] <= (int32_t)RT_SIZE,
        "smaller depth buffer: bound, the draw keeps the colour size");
  g_zeta_size = 0;
  g_depth_func = 0;
}

/* GPU mode: a block-linear target sampled narrower than its GOB-padded
 * GPU texture (Super Mario Odyssey's 2x1 sun colour in a 16-wide target)
 * is sampled at its own size by the shader's filtering - a hardware
 * sampler would filter and clamp across the padding. */
static void test_gpu_padded_target(Raster3d *r) {
  g_gpu_rt_bl = true;
  Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1, "padded target: drawn");
  g_gpu_rt_bl = false;
  g_gpu_textured = true;
  g_tic_rt_bl_width = RT_SIZE - 4u; /* one GOB (16 texels) short of whole: padded to RT_SIZE */
  seen = gpu_draw_once(r, FRONT_CW_REG);
  uint32_t size_word;
  memcpy(&size_word, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_SIZE), sizeof(size_word));
  CHECK(seen.count == 1 && size_word == ((RT_SIZE - 4u) | (RT_SIZE << 16)), "padded target: sampled at %ux%u (size word %08x)",
        RT_SIZE - 4u, RT_SIZE, size_word);
  CHECK(seen.samplers == 0u, "padded target: no hardware sampler (%u)", seen.samplers);
  g_tic_rt_bl_width = RT_SIZE; /* the whole target: the hardware sampler */
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.samplers == 1u, "whole target: a hardware sampler (%u)", seen.samplers);
  /* The sRGB conversion is the header's, whatever the target was drawn as. */
  CHECK(seen.texture_flags == GPU_BIND_FILTERED, "plain target, plain header: read as drawn (flags %x)", seen.texture_flags);
  g_tic_srgb = true;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.texture_flags == (GPU_BIND_FILTERED | GPU_BIND_OTHER_GAMMA), "plain target, sRGB header: decoded (flags %x)", seen.texture_flags);
  /* The same target drawn as sRGB (its bytes carried over). */
  g_gpu_textured = false;
  g_gpu_rt_bl = true;
  g_rt_format = 0xD6; /* A8B8G8R8_SRGB */
  seen = gpu_draw_once(r, FRONT_CW_REG);
  g_rt_format = 0xD5;
  g_gpu_rt_bl = false;
  g_gpu_textured = true;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.texture_flags == GPU_BIND_FILTERED, "sRGB target, sRGB header: read as drawn (flags %x)", seen.texture_flags);
  g_tic_srgb = false;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.texture_flags == (GPU_BIND_FILTERED | GPU_BIND_OTHER_GAMMA), "sRGB target, plain header: its bytes (flags %x)", seen.texture_flags);
  g_tic_word0 = 0x07u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) | (2u << 19) | (3u << 22) | (4u << 25) | (7u << 28); /* X8B8G8R8 */
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.texture_flags == (GPU_BIND_FILTERED | GPU_BIND_OTHER_GAMMA), "sRGB target, plain header without alpha: its bytes (flags %x)", seen.texture_flags);
  /* A target with blue lowest, read as the bytes blue, green, red, alpha put
   * in order by the header's swizzle: the GPU texture has them in order. */
  g_gpu_textured = false;
  g_gpu_rt_bl = true;
  g_rt_format = 0xCF; /* A8R8G8B8 */
  (void)gpu_draw_once(r, FRONT_CW_REG);
  g_rt_format = 0xD5;
  g_gpu_rt_bl = false;
  g_gpu_textured = true;
  g_tic_word0 = 0x08u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) | (4u << 19) | (3u << 22) | (2u << 25) | (5u << 28); /* B, G, R, A */
  seen = gpu_draw_once(r, FRONT_CW_REG);
  g_tic_word0 = 0;
  uint32_t swizzle_word;
  memcpy(&swizzle_word, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_SWIZZLE), sizeof(swizzle_word));
  CHECK(seen.count == 1 && seen.samplers == 1u && swizzle_word == 0x5432u, "blue-lowest target: read in order (swizzle %04x)", swizzle_word);
  g_gpu_textured = false; /* plain again for what follows */
  g_gpu_rt_bl = true;
  (void)gpu_draw_once(r, FRONT_CW_REG);
  g_gpu_rt_bl = false;
  g_gpu_textured = true;
  /* A 4x2 texture at the target's base fits one GOB (16 bytes by 2 rows):
   * the target's top-left texels, not guest memory (Tears of the Kingdom's
   * 1x1 view of its 8x1 brightness target). */
  g_tic_rt_bl_width = 4u;
  g_tic_rt_bl_height = 2u;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  memcpy(&size_word, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_SIZE), sizeof(size_word));
  CHECK(seen.count == 1 && size_word == (4u | (2u << 16)), "corner view: the target sampled at 4x2 (size word %08x)",
        size_word);
  /* Through a pitch header only row 0's first 16 bytes are the target's
   * (the GOB's first sector): a 4x1 view samples it, a 4x2 one does not. */
  g_tic_rt_bl_pitch = true;
  g_tic_rt_bl_height = 1u;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  memcpy(&size_word, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_SIZE), sizeof(size_word));
  CHECK(seen.count == 1 && size_word == (4u | (1u << 16)), "pitch corner view: the target sampled at 4x1 (size word %08x)",
        size_word);
  g_tic_rt_bl_height = 2u;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  memcpy(&size_word, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_SIZE), sizeof(size_word));
  CHECK(seen.count == 1 && size_word == 0u, "pitch 4x2 view: guest memory, not the target (size word %08x)", size_word);
  g_tic_rt_bl_pitch = false;
  g_tic_rt_bl_height = RT_SIZE;
  g_tic_rt_bl_width = 0;
  /* An 8x8x2 volume whose slices are 16x8 targets one block (two GOBs,
   * 1 KB) apart: gathered into one 16-wide GPU texture, sampled at 8x8
   * by the shader too (SMO's colour-grading LUT). */
  g_gpu_textured = false;
  g_rt_width = 16u;
  g_rt_height = 8u;
  g_gpu_rt_bl = true;
  for (uint32_t k = 0; k < 2u; k++) {
    g_gpu_rt_offset = k * 1024u;
    seen = gpu_draw_once(r, FRONT_CW_REG);
    CHECK(seen.count == 1, "volume slice %u drawn", k);
  }
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_rt_width = g_rt_height = RT_SIZE;
  g_gpu_textured = true;
  g_tic_rt_bl_width = 8u;
  g_tic_rt_bl_height = 8u;
  g_tic_rt_bl_depth = 2u;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  memcpy(&size_word, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_SIZE), sizeof(size_word));
  uint32_t flags;
  memcpy(&flags, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_FLAGS), sizeof(flags));
  CHECK(seen.count == 1 && (flags & WGSL_TEXP_3D) && size_word == (8u | (8u << 16)),
        "gathered volume: 3D (flags %x), sampled at 8x8 (size word %08x)", flags, size_word);
  CHECK(seen.samplers == 0u, "gathered volume: no hardware sampler (%u)", seen.samplers);
  g_tic_rt_bl_width = 0;
  g_tic_rt_bl_height = RT_SIZE;
  g_tic_rt_bl_depth = 0;
  g_gpu_textured = false;
}

/* A 16x16 RGBA8 cube map with 2 levels whose faces and levels are render
 * targets (SMO's environment probes): level 0 of face k at k * 2 KB (the
 * layer stride: 1 KB + 512 bytes, block aligned), level 1 (8x8, a 16-wide
 * padded target) 1 KB after it. Sampled as a cube, the 12 targets are
 * copied into the layers and levels of one GPU texture - once, until a
 * source is drawn again. */
#define CUBE_LAYER_STRIDE 2048u
#define CUBE_LEVEL1_OFFSET 1024u

/* TEXS of a cube map at the automatic level (target 12): (a, a + 1, b), RGBA to d0.. and d1... */
static uint64_t TEXS_CUBE(uint32_t d0, uint32_t d1, uint32_t a, uint32_t b) {
  return (TEXS_RGBA(d0, d1, a, b) & ~(15ull << 53)) | (12ull << 53);
}
/* TEX.LZ of an array of cube maps: the layer in a, the direction after it. */
static uint64_t TEX_CUBE_ARRAY(uint32_t d, uint32_t a) {
  return (0xc038ull << 48) | GUARD | (1ull << 55) | (15ull << 31) | (3ull << 29) | (1ull << 28) | (RZ << 20) |
         ((uint64_t)a << 8) | d;
}
/* The sampler clamps at a face's edge, where a device does not cross it. */
#define CUBE_SAMPLER_WRAPS \
  ((2u << GPU_SAMPLER_WRAP_SHIFT(0)) | (2u << GPU_SAMPLER_WRAP_SHIFT(1)) | (2u << GPU_SAMPLER_WRAP_SHIFT(2)))

/* Which cube maps the device samples as such, and what their record says:
 * the gathered one of test_gpu_gathered_cube. */
static void test_cube_samplers(Raster3d *r) {
  uint8_t sph[SM_SPH_BYTES];
  const uint32_t one = 0x3f800000u;
  memcpy(sph, g_gpu + (PROGRAM_REGION - GPU_BASE) + PS_TEX_OFFSET, sizeof(sph)); /* generic 0 xy, RT0 */
  const uint64_t cube[] = {IPA(4, 0x80, 3), IPA(5, 0x84, 3), MOV32I(6, one), TEXS_CUBE(0, 2, 4, 6), EXIT()};
  write_program(PS_CUBE_OFFSET, sph, cube, 5);
  const uint64_t array[] = {MOV32I(4, 0), IPA(5, 0x80, 3), IPA(6, 0x84, 3), MOV32I(7, one), TEX_CUBE_ARRAY(0, 4), EXIT()};
  write_program(PS_CUBE_ARRAY_OFFSET, sph, array, 6);
  const uint64_t mixed[] = {IPA(4, 0x80, 3), IPA(5, 0x84, 3),        MOV32I(6, one), TEXS_CUBE(8, 10, 4, 6),
                            TEXS_RGBA(0, 2, 4, 5), EXIT()};
  write_program(PS_CUBE_MIXED_OFFSET, sph, mixed, 6);
  uint8_t vs_sph[SM_SPH_BYTES];
  memcpy(vs_sph, g_gpu + (PROGRAM_REGION - GPU_BASE) + VS_TEX_OFFSET, sizeof(vs_sph));
  const uint64_t vs[] = {ALD(0, 0x80, 4), ALD(4, 0x90, 4), TEXS_CUBE(8, 10, 4, 6), AST(0, 0x70, 4), AST(8, 0x80, 4), EXIT()};
  write_program(VS_CUBE_OFFSET, vs_sph, vs, 6);
  const uint32_t one_cube = GPU_BIND_FILTERED | GPU_BIND_CUBE;
  const struct {
    const char *name;
    uint32_t ps, vs, interface, min_lod, flags;
  } cases[] = {
      {"across its seams", PS_CUBE_OFFSET, VS_OFFSET, TEX_CUBE_CROSS_SEAM, 0, one_cube},
      {"across its seams, spanning", PS_CUBE_OFFSET, VS_OFFSET, TEX_CUBE_SPAN_SEAM, 0, one_cube},
      {"from level 1.5 on", PS_CUBE_OFFSET, VS_OFFSET, TEX_CUBE_CROSS_SEAM, 0x180u, one_cube},
      {"of an array", PS_CUBE_ARRAY_OFFSET, VS_OFFSET, TEX_CUBE_CROSS_SEAM, 0, one_cube | GPU_BIND_CUBE_ARRAY},
      {"in the vertex stage too", PS_CUBE_OFFSET, VS_CUBE_OFFSET, TEX_CUBE_CROSS_SEAM, 0, one_cube},
      {"with the sampler's wraps", PS_CUBE_OFFSET, VS_OFFSET, TEX_CUBE_USE_WRAP, 0, 0},
      {"face by face", PS_CUBE_OFFSET, VS_OFFSET, TEX_CUBE_OVERRIDE_WRAP, 0, 0},
      {"and as a 2D texture", PS_CUBE_MIXED_OFFSET, VS_OFFSET, TEX_CUBE_CROSS_SEAM, 0, 0},
      {"and as one in the vertex stage", PS_CUBE_OFFSET, VS_TEX_OFFSET, TEX_CUBE_CROSS_SEAM, 0, 0},
  };
  uint32_t programs[sizeof(cases) / sizeof(cases[0])];
  for (uint32_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    g_ps_override = cases[i].ps;
    g_vs_offset = cases[i].vs;
    g_tsc_cube_interface = cases[i].interface;
    g_tic_min_lod = cases[i].min_lod;
    const uint64_t hw = r->gpu_stats.tex_hw, sw = r->gpu_stats.tex_sw_cube;
    const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
    programs[i] = seen.last.shader_id;
    CHECK(seen.count == 1u && seen.last.vs_shader_id != 0u && seen.texture_flags == cases[i].flags,
          "a cube map sampled %s: %u draws, flags %x, not %x", cases[i].name, seen.count, seen.texture_flags, cases[i].flags);
    CHECK(seen.samplers == (cases[i].flags ? 1u : 0u) && (!cases[i].flags || seen.sampler_state == CUBE_SAMPLER_WRAPS),
          "... %u samplers, state %x", seen.samplers, seen.sampler_state);
    CHECK(r->gpu_stats.tex_hw - hw == (cases[i].flags ? 1u : 0u) && r->gpu_stats.tex_sw_cube - sw == (cases[i].flags ? 0u : 1u),
          "... counted");
    float min_lod;
    memcpy(&min_lod, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_MIN_LOD), sizeof(min_lod));
    CHECK(min_lod == (float)cases[i].min_lod / 256.0f, "... from level %f", (double)min_lod);
  }
  CHECK(programs[0] == programs[1] && programs[0] == programs[2], "one program for them");
  CHECK(programs[0] != programs[5] && programs[5] == programs[6], "another where the shader filters");
  g_ps_override = 0;
  g_vs_offset = VS_OFFSET;
  g_tsc_cube_interface = TEX_CUBE_USE_WRAP;
  g_tic_min_lod = 0;
}
static void test_gpu_gathered_cube(Raster3d *r) {
  g_gpu_rt_bl = true;
  for (uint32_t k = 0; k < 6u; k++)
    for (uint32_t v = 0; v < 2u; v++) {
      g_rt_width = 16u;
      g_rt_height = v ? 8u : 16u;
      g_gpu_rt_offset = k * CUBE_LAYER_STRIDE + (v ? CUBE_LEVEL1_OFFSET : 0u);
      const Seen_Draw face = gpu_draw_once(r, FRONT_CW_REG);
      CHECK(face.count == 1, "cube face %u level %u drawn", k, v);
    }
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_rt_width = g_rt_height = RT_SIZE;
  g_gpu_textured = true;
  g_tic_rt_bl_width = g_tic_rt_bl_height = 16u;
  g_tic_rt_bl_cube_levels = 2u;
  Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  uint32_t flags;
  memcpy(&flags, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_FLAGS), sizeof(flags));
  CHECK(seen.count == 1 && (flags & WGSL_TEXP_CUBE), "gathered cube: drawn as a cube (flags %x)", flags);
  CHECK(seen.copies == 12u && seen.copy_layers == 0x3fu && seen.copy_levels == 3u,
        "gathered cube: 12 copies (%u) into layers %x, levels %x", seen.copies, seen.copy_layers, seen.copy_levels);
  CHECK(seen.last_texture_levels == 2u, "gathered cube: a 2-level texture (%u)", seen.last_texture_levels);
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.copies == 0u, "gathered cube unchanged: no copies (%u)", seen.copies);
  /* A seamless sampler and a view that starts at level 1.5. */
  g_tsc_cube_interface = TEX_CUBE_CROSS_SEAM;
  g_tic_min_lod = 0x180u;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  g_tsc_cube_interface = TEX_CUBE_USE_WRAP;
  g_tic_min_lod = 0;
  uint32_t params[WGSL_TEX_PARAM_WORDS];
  float min_lod, max_lod;
  memcpy(params, g_seen_data + 4u * WGSL_DRAW_TEXTURE_PARAMS, sizeof(params));
  memcpy(&min_lod, &params[WGSL_TEXP_MIN_LOD], sizeof(min_lod));
  memcpy(&max_lod, &params[WGSL_TEXP_MAX_LOD], sizeof(max_lod));
  CHECK(params[WGSL_TEXP_WRAP] == 0x222u, "seamless cube: its faces' edges clamp (%x)", params[WGSL_TEXP_WRAP]);
  CHECK(seen.samplers == 0u && seen.texture_flags == 0u, "... in the shader, which samples it as 2D: %u samplers, flags %x",
        seen.samplers, seen.texture_flags);
  CHECK(min_lod == 1.5f && max_lod >= 1.5f, "MIN_LOD_CLAMP 1.5: levels %f to %f", (double)min_lod, (double)max_lod);
  test_cube_samplers(r);
  /* Face 3's level 1 drawn again: copied again, it alone (all twelve were,
   * each time one changed). */
  g_gpu_textured = false;
  g_gpu_rt_bl = true;
  g_rt_width = 16u;
  g_rt_height = 8u;
  g_gpu_rt_offset = 3u * CUBE_LAYER_STRIDE + CUBE_LEVEL1_OFFSET;
  (void)gpu_draw_once(r, FRONT_CW_REG);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_rt_width = g_rt_height = RT_SIZE;
  g_gpu_textured = true;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.copies == 1u && seen.copy_layers == 1u << 3 && seen.copy_levels == 1u << 1,
        "gathered cube after a face was drawn: it is copied again (%u, layers %x, levels %x)", seen.copies, seen.copy_layers,
        seen.copy_levels);
  /* A save state loaded: each target holds the last session's texels.
   * All are filled from guest memory, not the first face alone. */
  uint32_t stale = 0;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) {
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    if (!s->in_use || s->depth || s->address < RT_BL || s->address >= RT_BL + 6u * CUBE_LAYER_STRIDE || s->width != 16u) continue;
    s->stale = true;
    s->stale_lo = 0;
    s->stale_hi = s->guest_bytes;
    stale++;
  }
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(stale >= 12u && seen.texture_writes == 12u && seen.copies == 12u,
        "gathered cube, %u stale targets: %u filled, %u copied", stale, seen.texture_writes, seen.copies);
  /* Two faces drawn in a fresh page: the other four come from guest memory. */
  raster3d_gpu_forget(r);
  g_gpu_textured = false;
  g_gpu_rt_bl = true;
  g_rt_width = g_rt_height = 16u;
  for (uint32_t k = 0; k < 2u; k++) {
    g_gpu_rt_offset = k * CUBE_LAYER_STRIDE;
    (void)gpu_draw_once(r, FRONT_CW_REG);
  }
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_rt_width = g_rt_height = RT_SIZE;
  g_gpu_textured = true;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.copy_layers == 3u && (seen.write_layers & 0x3cu) == 0x3cu,
        "gathered cube, two faces drawn: layers %x copied, %x from guest memory", seen.copy_layers, seen.write_layers);
  /* No targets left (a state loaded in a fresh page): the cube loads from
   * guest memory with its own levels, not level 0 alone - Super Mario
   * Odyssey's probes keep the light it prefilters into their small levels. */
  raster3d_gpu_forget(r);
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.copies == 0u && seen.last_texture_levels == 2u &&
            seen.last_texture_format == GPU_FMT_RGBA8_UNORM,
        "cube from guest memory: %u copies, a %u-level texture of format %u", seen.copies, seen.last_texture_levels,
        seen.last_texture_format);
  test_cube_samplers(r);
  g_tic_rt_bl_width = 0;
  g_tic_rt_bl_height = RT_SIZE;
  g_tic_rt_bl_cube_levels = 0;
  g_gpu_textured = false;
}

/* A 2D texture's mip chain drawn level by level, then sampled at a level
 * the shader picks (a bloom pyramid): the levels are gathered. 16x16 RGBA8
 * in blocks two GOBs high: level 1 is 1 KiB in, one GOB (512 bytes), level
 * 2 behind it. */
#define CHAIN_LEVEL1_OFFSET 1024u
#define CHAIN_RT_OFFSET 0u
static Seen_Draw draw_chain_level(Raster3d *r, uint32_t level, bool sampling) {
  g_gpu_rt_bl = true;
  g_gpu_textured = sampling;
  g_rt_width = 16u; /* level 1 is 8 wide in a target as wide as a GOB */
  g_rt_height = level ? 8u : 16u;
  g_gpu_rt_offset = CHAIN_RT_OFFSET + (level ? CHAIN_LEVEL1_OFFSET : 0u);
  const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_rt_width = g_rt_height = RT_SIZE;
  g_gpu_textured = true;
  return seen;
}
static void test_gpu_gathered_chain(Raster3d *r) {
  raster3d_gpu_forget(r);
  (void)draw_chain_level(r, 0, false);
  (void)draw_chain_level(r, 1, false);
  g_tic_rt_bl_width = g_tic_rt_bl_height = 16u;
  /* A one-level texture over the same target: the target itself. */
  Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.copies == 0u, "one level: no copies (%u)", seen.copies);
  g_tic_rt_bl_levels = 3u;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.copies == 2u && seen.copy_levels == 3u && seen.last_texture_levels == 2u,
        "chain: %u copies into levels %x of %u (level 2 was never drawn)", seen.copies, seen.copy_levels, seen.last_texture_levels);
  CHECK(seen.last_copy.dst_rect[2] == 8 && seen.last_copy.dst_rect[3] == 8, "chain: level 1 is 8x8 (%dx%d)",
        seen.last_copy.dst_rect[2], seen.last_copy.dst_rect[3]);
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.copies == 0u, "chain unchanged: no copies (%u)", seen.copies);
  /* Level 1 drawn from the chain: level 0 alone is copied, not the level
   * drawn to; the next draw that samples it copies that one. */
  (void)draw_chain_level(r, 0, false);
  seen = draw_chain_level(r, 1, true);
  CHECK(seen.count == 1 && seen.copies == 1u && seen.copy_levels == 1u, "chain into its level 1: %u copies, levels %x",
        seen.copies, seen.copy_levels);
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.copies == 1u && seen.copy_levels == 2u, "after it: %u copies, levels %x", seen.copies, seen.copy_levels);
  /* Level 0 drawn from the chain: sampled as it is (the consumer's own copy). */
  seen = draw_chain_level(r, 0, true);
  CHECK(seen.count == 1 && seen.copies == 0u, "chain into its level 0: no copies (%u)", seen.copies);
  /* A view of level 1 on is level 1's target, 8x8 of it. */
  g_tic_rt_bl_levels = 2u;
  g_tic_rt_bl_base = 1u;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  uint32_t size;
  memcpy(&size, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_SIZE), sizeof(size));
  CHECK(seen.count == 1 && seen.copies == 0u && size == (8u | (8u << 16)), "a view of level 1: %u copies, size %x", seen.copies, size);
  g_tic_rt_bl_base = 0;
  g_tic_rt_bl_levels = 0;
  g_tic_rt_bl_width = 0;
  g_tic_rt_bl_height = RT_SIZE;
  g_gpu_textured = false;
  raster3d_gpu_forget(r);
}

/* A 64x64 RGBA8 pyramid in RT_BL, two GOBs to a block: its levels' places. */
#define PYRAMID_LEVELS 4u
#define PYRAMID_WIDTH_ALIGN 16u /* texels in a GOB's width */
static const uint32_t k_pyramid_offset[PYRAMID_LEVELS] = {0, 16384u, 20480u, 21504u};
static Seen_Draw draw_pyramid_level(Raster3d *r, uint32_t level, bool sampling) {
  const uint32_t size = RT_SIZE >> level;
  g_gpu_rt_bl = true;
  g_gpu_textured = sampling;
  g_rt_width = size < PYRAMID_WIDTH_ALIGN ? PYRAMID_WIDTH_ALIGN : size;
  g_rt_height = size;
  g_gpu_rt_offset = k_pyramid_offset[level];
  const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_rt_width = g_rt_height = RT_SIZE;
  g_gpu_textured = true;
  return seen;
}
static uint32_t live_gathers(const Raster3d *r, uint64_t address) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < RASTER_GPU_GATHERS; i++) n += r->gpu_gathers[i].id && r->gpu_gathers[i].address == address;
  return n;
}
static float texture_param(uint32_t word) {
  float f;
  memcpy(&f, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + word), sizeof(f));
  return f;
}

/* The process ended: what the next one draws at the same GPU address is
 * another target, and the consumer keeps nothing of the last one's. */
static void test_gpu_process_ended(Raster3d *r) {
  raster3d_gpu_forget(r);
  g_gpu_rt_bl = true;
  g_gpu_textured = true;
  (void)gpu_draw_once(r, FRONT_CW_REG);
  const uint64_t made = r->gpu_stats.surfaces;
  Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && r->gpu_stats.surfaces == made, "same process: the target is kept");
  uint32_t held = 0, left = 0, destroys = 0;
  for (uint32_t i = 0; i < r->texture_slots; i++) held += r->textures[i].gpu_id != 0;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) held += r->gpu_surfaces[i].in_use;
  static Gpu_Stream stream;
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  raster3d_process_ended(r);
  raster3d_set_gpu(r, NULL);
  Gpu_Stream_Record rec;
  while (gpu_stream_read(g_stream_header, &rec)) {
    destroys += rec.type == GPU_REC_TEXTURE_DESTROY;
    gpu_stream_consume(g_stream_header, &rec);
  }
  for (uint32_t i = 0; i < r->texture_slots; i++) left += r->textures[i].gpu_id != 0 || r->textures[i].valid;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) left += r->gpu_surfaces[i].in_use;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(held >= 2u && left == 0u && seen.count == 1 && r->gpu_stats.surfaces == made + 1u && destroys >= held,
        "next process: %u held, %u left, %llu made, %u destroyed", held, left,
        (unsigned long long)(r->gpu_stats.surfaces - made), destroys);
  g_gpu_rt_bl = false;
}

/* Each level drawn from the whole chain, all in one frame: one more level
 * is a target at each draw. One gathered texture is left, as deep as the
 * chain, and serves the views of fewer levels too. */
static void test_gpu_gathered_pyramid(Raster3d *r) {
  raster3d_gpu_forget(r);
  g_tic_rt_bl_width = RT_SIZE;
  g_tic_rt_bl_levels = PYRAMID_LEVELS;
  const uint32_t frame = r->texture_epoch;
  (void)draw_pyramid_level(r, 0, false);
  Seen_Draw seen;
  uint32_t created = 0, destroyed = 0;
  for (uint32_t v = 1; v < PYRAMID_LEVELS; v++) {
    seen = draw_pyramid_level(r, v, true);
    CHECK(seen.count == 1 && !(seen.copy_levels >> v & 1u) && seen.copies == v, "pyramid level %u: %u copies, levels %x", v,
          seen.copies, seen.copy_levels);
    created += seen.gathers_created;
    destroyed += seen.destroys;
    CHECK(live_gathers(r, RT_BL) == 1u, "pyramid level %u: %u gathered textures", v, live_gathers(r, RT_BL));
  }
  CHECK(r->texture_epoch == frame && created - destroyed == 1u, "pyramid: %u gathered textures made, %u destroyed", created, destroyed);
  g_tic_min_lod = 0x280u; /* level 2.5 */
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.copies == 1u && seen.copy_levels == 1u << (PYRAMID_LEVELS - 1u) && !seen.gathers_created &&
            texture_param(WGSL_TEXP_MIN_LOD) == 2.5f,
        "whole pyramid: %u copies, levels %x, from level %f", seen.copies, seen.copy_levels, (double)texture_param(WGSL_TEXP_MIN_LOD));
  /* A view of two levels and the whole one, in turns: neither is made or copied again. */
  for (uint32_t turn = 0; turn < 4u; turn++) {
    const uint32_t levels = turn & 1u ? PYRAMID_LEVELS : 2u;
    g_tic_rt_bl_levels = levels;
    seen = gpu_draw_once(r, FRONT_CW_REG);
    CHECK(seen.count == 1 && !seen.copies && !seen.gathers_created && !seen.destroys, "view of %u levels: %u copies, %u made", levels,
          seen.copies, seen.gathers_created);
    if (levels == 2u)
      CHECK(texture_param(WGSL_TEXP_MIN_LOD) == 1.0f && texture_param(WGSL_TEXP_MAX_LOD) == 1.0f,
            "view of 2 levels: levels %f to %f of a deeper texture", (double)texture_param(WGSL_TEXP_MIN_LOD),
            (double)texture_param(WGSL_TEXP_MAX_LOD));
  }
  /* The shallow view alone after its level changed: the others wait. */
  (void)draw_pyramid_level(r, 1, false);
  (void)draw_pyramid_level(r, 2, false);
  g_tic_rt_bl_levels = 2u;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.copies == 1u && seen.copy_levels == 1u << 1, "view of 2 levels, 1 and 2 drawn: levels %x copied", seen.copy_levels);
  g_tic_rt_bl_levels = PYRAMID_LEVELS;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.copies == 1u && seen.copy_levels == 1u << 2, "then the whole one: levels %x copied", seen.copy_levels);
  g_tic_min_lod = 0;
  /* Every slot taken: the texture sampled longest ago goes, not the first. */
  const uint32_t old = RASTER_GPU_GATHERS / 2u;
  raster3d_gpu_forget(r);
  (void)draw_pyramid_level(r, 0, false);
  (void)draw_pyramid_level(r, 1, false);
  for (uint32_t i = 0; i < RASTER_GPU_GATHERS; i++) {
    r->gpu_gathers[i].id = UINT32_MAX - i;
    r->gpu_gathers[i].address = GPU_BASE + GPU_BYTES;
    r->gpu_gathers[i].draw = r->draw_serial - (i == old ? 2u : 1u);
  }
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.destroys == 1u && seen.destroyed_id == UINT32_MAX - old && r->gpu_gathers[old].address == RT_BL,
        "no free slot: %u destroyed, id %x", seen.destroys, seen.destroyed_id);
  /* 65 texels wide in an 80 wide target: level 1 is 32 wide, less than
   * half the padded width. */
  raster3d_gpu_forget(r);
  g_gpu_textured = false;
  g_gpu_rt_bl = true;
  g_rt_width = 80u;
  g_rt_height = 16u;
  (void)gpu_draw_once(r, FRONT_CW_REG);
  g_rt_width = 32u;
  g_rt_height = 8u;
  g_gpu_rt_offset = 5u * 1024u; /* five GOBs by two */
  (void)gpu_draw_once(r, FRONT_CW_REG);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_rt_width = g_rt_height = RT_SIZE;
  g_gpu_textured = true;
  g_tic_rt_bl_width = 65u;
  g_tic_rt_bl_height = 16u;
  g_tic_rt_bl_levels = 2u;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.copies == 2u && seen.copy_levels == 3u && seen.last_texture_width == 80u && seen.last_copy.dst_rect[2] == 32 &&
            seen.last_copy.dst_rect[3] == 8,
        "padded level 0: %u copies, levels %x, level 1 %dx%d", seen.copies, seen.copy_levels, seen.last_copy.dst_rect[2],
        seen.last_copy.dst_rect[3]);
  g_tic_rt_bl_levels = 0;
  g_tic_rt_bl_width = 0;
  g_tic_rt_bl_height = RT_SIZE;
  g_gpu_textured = false;
  raster3d_gpu_forget(r);
}

/* GPU mode: an R32F texture (ZF32, a depth surface sampled as a float -
 * Tears of the Kingdom's most bound) is filtered in the shader unless the device
 * filters 32-bit floats (float32-filterable), then by its sampler. */
#define TIC_R32F (0x2Fu | (7u << 7) | (7u << 10) | (7u << 13) | (7u << 16) | (2u << 19) | (7u << 28))
static void test_gpu_float32_filter(Raster3d *r) {
  g_gpu_textured = true;
  g_tic_word0 = TIC_R32F;
  raster3d_set_gpu_compression(r, 0);
  Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.last_texture_format == GPU_FMT_R32_FLOAT && seen.samplers == 0u,
        "R32F: format %u, %u samplers (filtered in the shader)", seen.last_texture_format, seen.samplers);
  raster3d_set_gpu_compression(r, GPU_DEVICE_FLOAT32_FILTERABLE);
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && seen.samplers == 1u, "R32F, float32-filterable device: %u samplers", seen.samplers);
  raster3d_set_gpu_compression(r, 0);
  g_tic_word0 = 0;
  g_gpu_textured = false;
}

/* GPU mode with BCn sampled by the device: a DXT1 texture is created as
 * BC1 and its blocks stream as they are (one level, rows of blocks); with
 * the device lacking BCn it is decoded (an RGBA texture, no level writes). */
static void test_gpu_compressed_upload(Raster3d *r) {
  g_gpu_textured = true;
  g_bc1_texture = true;
  raster3d_set_gpu_compression(r, GPU_COMPRESSION_BC);
  Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.last_texture_format == GPU_FMT_BC1_UNORM, "BCn device: BC1 texture (format %u)", seen.last_texture_format);
  CHECK(seen.level_writes == 1u, "BCn device: one level write (%u)", seen.level_writes);
  CHECK(seen.samplers == 1u, "BCn device: the device's sampler filters BC1 (%u samplers)", seen.samplers);
  const Gpu_Rec_Texture_Write_Level *w = &seen.first_level_write;
  CHECK(w->level == 0 && w->layer == 0 && w->y == 0 && w->width == 8u && w->height == 8u && w->bytes_per_row == 16u &&
            w->data_bytes == 32u,
        "level write: level %u layer %u y %u %ux%u, %u bytes a row, %u bytes", w->level, w->layer, w->y, w->width,
        w->height, w->bytes_per_row, w->data_bytes);
  CHECK(seen.first_level_bytes[0] == 1u && seen.first_level_bytes[8] == 2u, "blocks as they are (%u %u)",
        seen.first_level_bytes[0], seen.first_level_bytes[8]);
  uint32_t whole_size;
  memcpy(&whole_size, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_SIZE), sizeof(whole_size));
  CHECK(seen.last_texture_width == 8u && seen.last_texture_height == 8u && whole_size == 0u,
        "whole blocks: an 8x8 texture at the GPU texture's size (%ux%u, size word %08x)", seen.last_texture_width,
        seen.last_texture_height, whole_size);
  /* A 6x6 image is not whole 4x4 blocks: an 8x8 BC1 texture (the guest's
   * blocks cover it), sampled as 6x6, with the shader's filtering. */
  g_bc1_size = 6u;
  memset(g_gpu + (TEXELS - GPU_BASE), 3, 8);
  seen = gpu_draw_once(r, FRONT_CW_REG);
  uint32_t size_word;
  memcpy(&size_word, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_SIZE), sizeof(size_word));
  CHECK(seen.last_texture_format == GPU_FMT_BC1_UNORM && seen.last_texture_width == 8u &&
            seen.last_texture_height == 8u && seen.first_level_write.width == 8u,
        "6x6 BC1: BC1 texture %ux%u (format %u), level write %u wide", seen.last_texture_width,
        seen.last_texture_height, seen.last_texture_format, seen.first_level_write.width);
  CHECK(size_word == (6u | (6u << 16)), "6x6 BC1: sampled at 6x6 (size word %08x)", size_word);
  CHECK(seen.samplers == 0u, "6x6 BC1: padded, filtered in the shader (%u samplers)", seen.samplers);
  g_bc1_size = 8u;
  /* The same texture changed, on a device without BCn: decoded. */
  memset(g_gpu + (TEXELS - GPU_BASE), 9, 8);
  raster3d_set_gpu_compression(r, 0);
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.level_writes == 0u && seen.last_texture_format != GPU_FMT_BC1_UNORM, "no BCn: decoded (format %u, %u level writes)",
        seen.last_texture_format, seen.level_writes);
  g_gpu_textured = false;
  g_bc1_texture = false;
}

/* A compressed texture whose rows of blocks are padded to a tile width
 * (Octopath Traveler's portraits): 76x140 DXT1, two levels, tiles of two
 * GOBs. Level 0 is 3 GOBs wide in rows of 4, level 1 just one tile. Each
 * block holds its level, column and row. */
#define TILE_TEXELS (RT_BL + 0x40000u)
#define TILE_WIDTH 76u
#define TILE_HEIGHT 140u
static uint32_t g_tile_blocks, g_tile_wrong;
static uint32_t tile_block(uint32_t level, uint32_t x, uint32_t y) { return 0x51000000u | (level << 16) | (y << 8) | x; }
static void tile_check(const Gpu_Rec_Texture_Write_Level *w, const uint8_t *rows) {
  for (uint32_t y = 0; y < w->height / 4u; y++)
    for (uint32_t x = 0; x < w->width / 4u; x++) {
      uint32_t v;
      memcpy(&v, rows + (size_t)y * w->bytes_per_row + x * 8u, sizeof(v));
      g_tile_wrong += v != tile_block(w->level, x, w->y / 4u + y);
      g_tile_blocks++;
    }
}
static void test_gpu_tile_width(Raster3d *r) {
  static uint32_t tic[8];
  memset(tic, 0, sizeof(tic));
  tic[0] = 0x24u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) | (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
  tic[1] = (uint32_t)TILE_TEXELS;
  tic[2] = (uint32_t)(TILE_TEXELS >> 32) | (3u << 21);
  tic[3] = (1u << 3) | (1u << 10) | (1u << 28); /* blocks of two GOBs, tiles of two, two levels */
  tic[4] = (TILE_WIDTH - 1u) | (1u << 23);
  tic[5] = (TILE_HEIGHT - 1u) | (1u << 31);
  tic[7] = 1u << 4; /* both seen */
  const uint32_t cols[2] = {19u, 10u}, rows[2] = {35u, 18u}, row_bytes[2] = {256u, 128u};
  const uint64_t offset[2] = {0u, block_linear_size(256u, 35u, 1u)};
  for (uint32_t level = 0; level < 2u; level++)
    for (uint32_t y = 0; y < rows[level]; y++)
      for (uint32_t x = 0; x < cols[level]; x++) {
        const uint32_t v = tile_block(level, x, y);
        memcpy(g_gpu + (TILE_TEXELS - GPU_BASE) + offset[level] + block_linear_offset(x * 8u, y, row_bytes[level], 1u), &v, sizeof(v));
      }
  g_gpu_textured = true;
  g_tic_override = tic;
  g_level_check = tile_check;
  raster3d_set_gpu_compression(r, GPU_COMPRESSION_BC);
  const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1u && seen.last_texture_format == GPU_FMT_BC1_UNORM && seen.last_texture_levels == 2u,
        "padded BC1: format %u, %u levels", seen.last_texture_format, seen.last_texture_levels);
  CHECK(g_tile_blocks == 19u * 35u + 10u * 18u && !g_tile_wrong, "padded BC1: %u blocks sent, %u wrong", g_tile_blocks, g_tile_wrong);
  raster3d_set_gpu_compression(r, 0);
  g_level_check = NULL;
  g_tic_override = NULL;
  g_gpu_textured = false;
}
/* GPU mode: a padded texture is a target's only where their rows are the
 * same: not one as wide as it (its rows are shorter), one as wide as its
 * padded rows. In a single row of blocks either will do. Blocks of a
 * compressed picture are no target's, however wide. */
static void test_gpu_padded_match(Raster3d *r) {
  static const struct {
    uint32_t target_width, height; /* the target's, the texture's */
    bool bc1, matches;
  } k_cases[] = {
      {PADDED_WIDTH, RT_SIZE, false, false},
      {PADDED_ROW, RT_SIZE, false, true},
      {PADDED_WIDTH, 16u, false, true},
      {PADDED_ROW, 16u, false, true},
      {128u, RT_SIZE, true, false}, /* 24 blocks of 8 bytes in rows of 32: as many texels as the target is wide */
  };
  static uint32_t tic[8];
  for (uint32_t k = 0; k < sizeof(k_cases) / sizeof(k_cases[0]); k++) {
    g_gpu_rt_bl = true;
    g_rt_width = k_cases[k].target_width;
    const Seen_Draw target = gpu_draw_once(r, FRONT_CW_REG);
    g_gpu_rt_bl = false;
    g_rt_width = RT_SIZE;
    padded_header(tic);
    tic[5] = (k_cases[k].height - 1u) | (1u << 31);
    if (k_cases[k].bc1) {
      tic[0] = (tic[0] & ~0x7fu) | 0x24u;
      tic[4] = (96u - 1u) | (1u << 23);
    }
    g_gpu_textured = true;
    g_tic_override = tic;
    const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
    g_tic_override = NULL;
    g_gpu_textured = false;
    uint32_t size_word;
    memcpy(&size_word, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_SIZE), sizeof(size_word));
    CHECK(target.count == 1u && seen.count == 1u && seen.sampled_id && (seen.sampled_id == target.last.targets[0].id) == k_cases[k].matches,
          "a padded texture %u high at a target %u wide: texture %u, the target's %u", k_cases[k].height, k_cases[k].target_width,
          seen.sampled_id, target.last.targets[0].id);
    CHECK(!k_cases[k].matches || size_word == (PADDED_WIDTH | (k_cases[k].height << 16)), "a padded texture in a target: sampled as %08x", size_word);
  }
}

/* Packed formats WebGPU samples as they are (ZF32, R11G11B10F, unsigned
 * normalized A2B10G10R10) upload undecoded, BCn device or not: 4 bytes a
 * texel, not the 16 of RGBA32F. An sRGB A2B10G10R10 is decoded. */
static void test_gpu_packed_upload(Raster3d *r) {
  g_gpu_textured = true;
  raster3d_set_gpu_compression(r, 0);
  const uint32_t swizzle = (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
  g_tic_word0 = 0x2fu | (7u << 7) | (7u << 10) | (7u << 13) | (7u << 16) | swizzle; /* ZF32, FLOAT */
  Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.last_texture_format == GPU_FMT_R32_FLOAT && seen.level_writes == 1u &&
            seen.first_level_write.bytes_per_row == 8u && seen.first_level_bytes[0] == 0xffu,
        "ZF32: an r32float texture, texels as they are (format %u, %u level writes, %u bytes a row)",
        seen.last_texture_format, seen.level_writes, seen.first_level_write.bytes_per_row);
  g_tic_word0 = 0x09u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) | swizzle; /* A2B10G10R10, UNORM */
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.last_texture_format == GPU_FMT_RGB10A2_UNORM, "A2B10G10R10: rgb10a2unorm (format %u)", seen.last_texture_format);
  g_tic_srgb = true;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.last_texture_format == GPU_FMT_RGBA32_FLOAT && seen.level_writes == 0u,
        "sRGB A2B10G10R10: decoded (format %u)", seen.last_texture_format);
  g_tic_srgb = false;
  g_tic_word0 = 0;
  g_gpu_textured = false;
}

/* Render targets of different layouts over the same memory (a game
 * reusing it within a frame) each keep their GPU surface: drawing to the
 * first again creates nothing and uploads nothing. */
static void test_gpu_aliased_targets(Raster3d *r) {
  Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1, "64x64 target drawn");
  const uint64_t created = r->gpu_stats.surfaces;
  g_rt_height = RT_SIZE / 2u;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && r->gpu_stats.surfaces == created + 1u, "64x32 at the same address: its own surface");
  g_rt_height = RT_SIZE;
  const uint64_t uploaded = r->gpu_stats.surface_upload_bytes;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1 && r->gpu_stats.surfaces == created + 1u && r->gpu_stats.surface_upload_bytes == uploaded,
        "64x64 again: the kept surface (%llu created, %llu bytes uploaded)",
        (unsigned long long)(r->gpu_stats.surfaces - created), (unsigned long long)(r->gpu_stats.surface_upload_bytes - uploaded));
}

static void test_gpu_vertex_stage(Raster3d *r) {
  /* Software vertices: the reference culls on the CPU - a clockwise
   * triangle is a back face under FRONT_FACE CCW, drawn under CW. */
  r->cpu_vertices = true;
  Seen_Draw cpu = gpu_draw_once(r, FRONT_CCW_REG);
  CHECK(cpu.count == 0, "CPU vertices: the back face is culled (%u draws)", cpu.count);
  cpu = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(cpu.count == 1 && cpu.last.vs_shader_id == 0 && cpu.last.vertex_count == 3u,
        "CPU vertices: the front face is drawn pre-transformed");
  /* GPU vertices: the triangle goes out raw; the pipeline culls with the
   * same winding rule (WebGPU's front face is judged in framebuffer
   * coordinates, y down - the CPU's screen space). Decoded inputs first. */
  r->cpu_vertices = false;
  r->no_vertex_pull = true;
  g_base_instance = 5u; /* moves instanced attributes, not the id */
  Seen_Draw gpu = gpu_draw_once(r, FRONT_CW_REG);
  g_base_instance = 0;
  CHECK(gpu.count == 1 && gpu.last.vs_shader_id != 0, "GPU vertices: a vertex stage is used");
  uint32_t iid;
  memcpy(&iid, g_seen_data + 4u * WGSL_DRAW_VS_INSTANCE, sizeof(iid));
  CHECK(iid == 0u, "a decoded-input vertex stage reads its draw's instance id (%u), as a pulled one does", iid);
  CHECK(gpu.vertex_shader, "the vertex stage's WGSL is streamed");
  CHECK(gpu.last.cull_mode == GPU_CULL_BACK, "cull mode back (%u)", gpu.last.cull_mode);
  CHECK(gpu.last.front_face == GPU_FRONT_CW, "front face CW on screen -> GPU_FRONT_CW (%u)", gpu.last.front_face);
  CHECK(gpu.last.vertex_input_count == 2u && gpu.last.vertex_count == 3u, "raw vertices: %u inputs, %u vertices",
        gpu.last.vertex_input_count, gpu.last.vertex_count);
  float x, w, red;
  memcpy(&x, &gpu.raw[4], 4);
  memcpy(&w, &gpu.raw[7], 4);
  memcpy(&red, &gpu.raw[8], 4);
  CHECK(gpu.raw[0] == 0u && x == -1.0f && w == 1.0f && red == 1.0f, "the first vertex is raw: id 0, attributes as fetched");
  CHECK(gpu.last.index_count == 3u && gpu.indices[0] == 0u && gpu.indices[1] == 1u && gpu.indices[2] == 2u,
        "one triangle: three indices over three vertices");
  gpu = gpu_draw_once(r, FRONT_CCW_REG);
  CHECK(gpu.count == 1 && gpu.last.front_face == GPU_FRONT_CCW, "front face CCW -> GPU_FRONT_CCW (%u)",
        gpu.last.front_face);
  /* A strip of two triangles shares two vertices: four sent, six indices. */
  r->cpu_vertices = false;
  const Seen_Draw strip = gpu_draw_topology(r, FRONT_CW_REG, TOPOLOGY_STRIP_TEST, 4);
  CHECK(strip.count == 1 && strip.last.vertex_count == 4u && strip.last.index_count == 6u,
        "triangle strip: %u vertices, %u indices", strip.last.vertex_count, strip.last.index_count);
  bool in_range = true;
  for (uint32_t i = 0; i < strip.index_count; i++) in_range = in_range && strip.indices[i] < 4u;
  CHECK(in_range, "indices address the record's vertices");
  /* One-pixel points: a point list on the GPU vertex stage, one index per
   * point (a program sampling GPU-drawn textures must not shade them on
   * the CPU). Larger points stay CPU-shaded quads, two triangles each. */
  const Seen_Draw points = gpu_draw_topology(r, FRONT_CW_REG, TOPOLOGY_POINTS_TEST, 3);
  CHECK(points.count == 1 && points.last.vs_shader_id != 0 && (points.last.flags & GPU_DRAW_POINTS) &&
            points.last.index_count == 3u && points.last.cull_mode == GPU_CULL_NONE,
        "points: vertex stage %u, flags 0x%x, %u indices, cull %u", points.last.vs_shader_id, points.last.flags,
        points.last.index_count, points.last.cull_mode);
  g_point_size = 4.0f;
  const Seen_Draw big = gpu_draw_topology(r, FRONT_CW_REG, TOPOLOGY_POINTS_TEST, 3);
  g_point_size = 0.0f;
  CHECK(big.count == 1 && big.last.vs_shader_id == 0 && !(big.last.flags & GPU_DRAW_POINTS) && big.last.vertex_count == 18u,
        "4-pixel points: CPU quads (vertex stage %u, %u vertices)", big.last.vs_shader_id, big.last.vertex_count);

  /* Vertex pulling: no vertices; the indices are vertex ids and the data
   * binding carries each input's descriptor and its stream's bytes (the
   * vertex pool off; it is tested below). */
  r->no_vertex_pull = false;
  r->no_vertex_pool = true;
  ring_poison();
  gpu = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(gpu.count == 1 && (gpu.last.flags & GPU_DRAW_VERTEX_PULL) && gpu.last.vertex_count == 0u &&
            gpu.last.index_count == 3u && gpu.last.vertex_input_count == 2u,
        "pulled: flags %u, %u vertices, %u indices, %u inputs", gpu.last.flags, gpu.last.vertex_count,
        gpu.last.index_count, gpu.last.vertex_input_count);
  CHECK(gpu.indices[0] == 0u && gpu.indices[1] == 1u && gpu.indices[2] == 2u, "pulled indices are the vertex ids");
  CHECK(no_vertex_seen(&gpu), "a pulled draw's record holds no vertex (%x ...)", gpu.raw[0]);
  uint32_t vsi[WGSL_VSI_WORDS];
  memcpy(vsi, g_seen_data + 4u * WGSL_DRAW_VS_INPUTS, sizeof(vsi));
  const uint32_t attrib = g_regs[REG_VERTEX_ATTRIB_TEST];
  CHECK((vsi[1] & WGSL_VSI_ACTIVE) && !(vsi[1] & WGSL_VSI_INSTANCED) && vsi[2] == attrib && vsi[3] == 0u,
        "input 0's descriptor: active, the attribute word, first id 0");
  float px = 0.0f;
  const uint32_t at = vsi[0] + (vsi[1] & WGSL_VSI_STRIDE_MASK) * 1u + ((attrib >> 7) & 0x3fffu); /* vertex 1's position */
  CHECK(at + 4u <= gpu.data_bytes, "the stream's bytes are in the data binding (%u of %u)", at, gpu.data_bytes);
  memcpy(&px, g_seen_data + at, 4);
  CHECK(px == 1.0f, "vertex 1's x is copied as stored (%f)", (double)px);
  const Seen_Draw pulled_strip = gpu_draw_topology(r, FRONT_CW_REG, TOPOLOGY_STRIP_TEST, 4);
  CHECK(pulled_strip.count == 1 && pulled_strip.last.vertex_count == 0u && pulled_strip.last.index_count == 6u,
        "pulled strip: %u vertices, %u indices", pulled_strip.last.vertex_count, pulled_strip.last.index_count);
  /* A longer strip: its first triangle prepares the draw through the
   * assembler, the rest go in bulk. Each comes out as the assembler would
   * give it - every other one flipped to keep the winding - with its
   * provoking vertex first (triangle i's is i, or under PROVOKING_VERTEX 1
   * i + 2; as for g_strip_restart_list, this expected i + 1 for the odd
   * ones under 0). */
  static const uint32_t strip_first[STRIP_TEST_INDICES] = {0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4};
  static const uint32_t strip_last[STRIP_TEST_INDICES] = {2, 0, 1, 3, 2, 1, 4, 2, 3, 5, 4, 3};
  for (uint32_t last = 0; last < 2u; last++) {
    g_provoking_vertex = last;
    const uint64_t bulk_before = r->gpu_stats.bulk_triangles;
    const Seen_Draw long_strip = gpu_draw_topology(r, FRONT_CW_REG, TOPOLOGY_STRIP_TEST, STRIP_TEST_VERTICES);
    const uint32_t *want = last ? strip_last : strip_first;
    bool same = long_strip.index_count == STRIP_TEST_INDICES;
    for (uint32_t i = 0; same && i < STRIP_TEST_INDICES; i++) same = long_strip.indices[i] == want[i];
    CHECK(same && r->gpu_stats.bulk_triangles - bulk_before == STRIP_TEST_TRIANGLES - 1u,
          "pulled strip, provoking %s: %u indices in the assembler's order, %llu triangles in bulk", last ? "last" : "first",
          long_strip.index_count, (unsigned long long)(r->gpu_stats.bulk_triangles - bulk_before));
  }
  g_provoking_vertex = 0;
  /* An indexed strip with a primitive restart: each run between restarts
   * goes in bulk after its first two ids (before, any restart in a batch
   * sent all of it triangle by triangle). */
  const uint32_t *restart_want = g_strip_restart_list;
  const uint32_t restart_count = STRIP_RESTART_IDS, restart_wanted = STRIP_RESTART_LIST;
  g_index_ids = g_strip_restart_ids;
  g_index_size = 2u;
  g_restart_index = RESTART_TEST_INDEX;
  const uint64_t restart_bulk_before = r->gpu_stats.bulk_triangles;
  const Seen_Draw restarted = gpu_draw_topology(r, FRONT_CW_REG, TOPOLOGY_STRIP_TEST, restart_count);
  g_restart_index = 0;
  g_index_size = 0;
  g_index_ids = NULL;
  bool restart_same = restarted.index_count == restart_wanted;
  for (uint32_t i = 0; restart_same && i < restart_wanted; i++) restart_same = restarted.indices[i] == restart_want[i];
  CHECK(restart_same && r->gpu_stats.bulk_triangles - restart_bulk_before == 3u,
        "restarted strip: %u indices in the assembler's order, %llu triangles in bulk", restarted.index_count,
        (unsigned long long)(r->gpu_stats.bulk_triangles - restart_bulk_before));

  /* The vertex pool: the stream is read from the pool buffer (resident),
   * its page uploaded once; unchanged in the next submission, nothing is
   * uploaded; a byte changed in the page, the page again. */
  r->no_vertex_pool = false;
  raster3d_begin_submission(r);
  Seen_Draw pooled = gpu_draw_once(r, FRONT_CW_REG);
  memcpy(vsi, g_seen_data + 4u * WGSL_DRAW_VS_INPUTS, sizeof(vsi));
  CHECK(pooled.count == 1 && (vsi[1] & WGSL_VSI_RESIDENT) && pooled.resident_binding != 0u &&
            pooled.buffer_creates == 1u && pooled.buffer_writes == 1u,
        "pooled: resident %u, buffer %x, %u created, %u writes", vsi[1] & WGSL_VSI_RESIDENT, pooled.resident_binding,
        pooled.buffer_creates, pooled.buffer_writes);
  g_draw_twice = g_twice_resubmit = true;
  pooled = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(pooled.count == 2 && pooled.buffer_writes == 1u, "pooled, unchanged in the next submission: no second upload (%u writes)",
        pooled.buffer_writes);
  g_twice_poke = VERTICES + 32u * 40u; /* the same page, past the triangle */
  pooled = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(pooled.count == 2 && pooled.buffer_writes == 2u, "pooled, the page changed: uploaded again (%u writes)",
        pooled.buffer_writes);
  /* Bytes no draw of the frame read may go in ahead of its draws; bytes
   * one read may not, nor anything after such a write until the PRESENT. */
  CHECK(pooled.unread_writes == 2u, "pooled, changed past what was read: unread (%u of %u)", pooled.unread_writes, pooled.buffer_writes);
  g_twice_poke = VERTICES;
  g_twice_word = 0x3f000000u; /* 0.5f: not the vertex's own */
  uint32_t vertex_word;
  memcpy(&vertex_word, g_gpu + (VERTICES - GPU_BASE), sizeof(vertex_word));
  pooled = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(pooled.count == 2 && pooled.buffer_writes == 2u && pooled.unread_writes == 1u,
        "pooled, a byte an earlier draw read changed: in order (%u of %u unread)", pooled.unread_writes, pooled.buffer_writes);
  g_twice_poke = VERTICES + 32u * 40u;
  g_twice_word = 0x40000000u;
  pooled = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(pooled.buffer_writes == 2u && pooled.unread_writes == 0u,
        "pooled, after a write in order: in order until the present (%u of %u unread)", pooled.unread_writes, pooled.buffer_writes);
  g_twice_present = true;
  g_twice_poke = VERTICES;
  g_twice_word = 0x3e800000u; /* 0.25f */
  pooled = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(pooled.buffer_writes == 2u && pooled.unread_writes == 1u,
        "pooled, a byte read before the present changed after it: unread (%u of %u)", pooled.unread_writes, pooled.buffer_writes);
  g_twice_present = false;
  memcpy(g_gpu + (VERTICES - GPU_BASE), &vertex_word, sizeof(vertex_word));
  g_twice_word = 0u;
  g_draw_twice = g_twice_resubmit = false;
  g_twice_poke = 0;
  /* A stream across a 1 MiB boundary is pooled too (both pages). */
  memcpy(g_gpu + (VERTICES_CROSSING - GPU_BASE), g_gpu + (VERTICES - GPU_BASE), VERTICES_COPIED);
  g_vertices = VERTICES_CROSSING;
  raster3d_begin_submission(r);
  pooled = gpu_draw_once(r, FRONT_CW_REG);
  g_vertices = VERTICES;
  memcpy(vsi, g_seen_data + 4u * WGSL_DRAW_VS_INPUTS, sizeof(vsi));
  CHECK(pooled.count == 1 && (vsi[1] & WGSL_VSI_RESIDENT) && pooled.buffer_writes == 2u,
        "pooled across 1 MiB: resident %u, %u writes", vsi[1] & WGSL_VSI_RESIDENT, pooled.buffer_writes);
  /* An indexed triangle list: the record reads the guest's 16-bit indices
   * from the pool instead of carrying them. */
  g_index_size = 2u;
  raster3d_begin_submission(r);
  ring_poison();
  pooled = gpu_draw_topology(r, FRONT_CW_REG, 4, 6);
  CHECK(pooled.count == 1 && (pooled.last.flags & GPU_DRAW_POOLED_INDICES) && (pooled.last.flags & GPU_DRAW_INDEX16) &&
            pooled.last.index_count == 6u && pooled.last.index_buffer != 0u &&
            pooled.last.index_buffer != pooled.resident_binding && /* the index pool, not the vertex pool */
            pooled.last.index_offset % 2u == 0u && pooled.last.base_vertex == 0,
        "pooled indices: flags 0x%x, %u indices, buffer %x (resident %x), offset %u", pooled.last.flags,
        pooled.last.index_count, pooled.last.index_buffer, pooled.resident_binding, pooled.last.index_offset);
  CHECK(no_vertex_seen(&pooled) && pooled.index_count == 0u && pooled.indices[0] == 0u && pooled.last_index == 0u,
        "a pooled draw's record holds neither vertex nor index (%x ..., %u indices)", pooled.raw[0], pooled.index_count);
  /* Past the first batch the indices are taken by their range alone (no
   * id through the assembler); without the pool they are read back into
   * the record. */
  g_index_mod = 3u;
  const uint64_t fast_before = r->gpu_stats.fast_index_draws;
  pooled = gpu_draw_topology(r, FRONT_CW_REG, 4, BIG_INDEXED_DRAW);
  CHECK(pooled.count == 1 && (pooled.last.flags & GPU_DRAW_POOLED_INDICES) && pooled.last.index_count == BIG_INDEXED_DRAW &&
            r->gpu_stats.fast_index_draws == fast_before + 1u,
        "big pooled draw: flags 0x%x, %u indices, %llu fast", pooled.last.flags, pooled.last.index_count,
        (unsigned long long)(r->gpu_stats.fast_index_draws - fast_before));
  /* An indexed strip restarting at 0xFFFF, as WebGPU's 16-bit strips do:
   * the record draws the guest's indices as a strip from the pool; without
   * the pool they come back as the assembler's triangle list. */
  g_index_mod = 0;
  g_index_ids = g_strip_restart_ids;
  g_restart_index = RESTART_TEST_INDEX;
  pooled = gpu_draw_topology(r, FRONT_CW_REG, TOPOLOGY_STRIP_TEST, STRIP_RESTART_IDS);
  CHECK(pooled.count == 1 && (pooled.last.flags & GPU_DRAW_POOLED_INDICES) && (pooled.last.flags & GPU_DRAW_STRIP) &&
            (pooled.last.flags & GPU_DRAW_INDEX16) && pooled.last.index_count == STRIP_RESTART_IDS,
        "pooled strip: flags 0x%x, %u indices", pooled.last.flags, pooled.last.index_count);
  r->no_vertex_pool = true;
  pooled = gpu_draw_topology(r, FRONT_CW_REG, TOPOLOGY_STRIP_TEST, STRIP_RESTART_IDS);
  bool strip_list = !(pooled.last.flags & GPU_DRAW_STRIP) && pooled.index_count == STRIP_RESTART_LIST;
  for (uint32_t i = 0; strip_list && i < STRIP_RESTART_LIST; i++) strip_list = pooled.indices[i] == g_strip_restart_list[i];
  CHECK(strip_list, "strip without the pool: flags 0x%x, %u indices as the assembler's list", pooled.last.flags,
        pooled.index_count);
  r->no_vertex_pool = false;
  g_restart_index = 0;
  g_index_ids = NULL;
  g_index_mod = 3u;
  r->no_vertex_pool = true;
  pooled = gpu_draw_topology(r, FRONT_CW_REG, 4, BIG_INDEXED_DRAW);
  bool ids_ok = pooled.index_count == SEEN_INDICES;
  for (uint32_t i = 0; i < pooled.index_count && ids_ok; i++) ids_ok = pooled.indices[i] == i % 3u;
  ids_ok = ids_ok && pooled.last_index == (BIG_INDEXED_DRAW - 1u) % 3u; /* read back from guest memory */
  CHECK(pooled.count == 1 && !(pooled.last.flags & GPU_DRAW_POOLED_INDICES) && pooled.last.index_count == BIG_INDEXED_DRAW &&
            ids_ok,
        "big draw without the pool: %u indices carried, ids ok %d", pooled.last.index_count, ids_ok);
  g_index_mod = 0;
  pooled = gpu_draw_topology(r, FRONT_CW_REG, 4, 6);
  CHECK(pooled.count == 1 && !(pooled.last.flags & GPU_DRAW_POOLED_INDICES) && pooled.index_count == 6u &&
            pooled.indices[5] == 5u,
        "no pool: the indices ride in the record (flags 0x%x, %u)", pooled.last.flags, pooled.index_count);
  g_index_size = 0;
  r->no_vertex_pool = true;

  /* A triangle list of two: the first through the assembler (it prepares
   * the draw), the second in bulk - the ids as the guest ordered them. */
  const uint64_t bulk_before = r->gpu_stats.bulk_triangles;
  const Seen_Draw list = gpu_draw_topology(r, FRONT_CW_REG, 4, 6);
  CHECK(r->gpu_stats.bulk_triangles - bulk_before == 1u, "the second triangle went in bulk");
  bool in_order = list.index_count == 6u;
  for (uint32_t i = 0; i < list.index_count && in_order; i++) in_order = list.indices[i] == i;
  CHECK(list.count == 1 && list.last.vertex_count == 0u && list.last.index_count == 6u && in_order,
        "pulled list: %u indices, in order %d", list.last.index_count, in_order);

  /* A triangle whose own ids span more than a record's data window goes
   * alone into a record of fetched inputs, and the triangles after it are
   * pulled again (Tears of the Kingdom's cave: stopping pulling there
   * fetched the rest of the draw on the CPU). */
  static const uint32_t wide_ids[] = {0u, 1u, 2u, 0u, 1u, WIDE_ID, 1u, 3u, 2u};
  g_vertex_stride = WIDE_STRIDE;
  vertex(WIDE_ID, -1.0f, 1.0f, 1, 0, 0, 1);
  g_index_ids = wide_ids;
  g_index_size = 4u;
  const uint64_t wide_before = r->gpu_stats.wide_primitives;
  const Seen_Draw wide = gpu_draw_topology(r, FRONT_CW_REG, 4, sizeof(wide_ids) / sizeof(wide_ids[0]));
  CHECK(r->gpu_stats.wide_primitives - wide_before == 1u && wide.count == 3u && wide.unpulled == 1u &&
            (wide.last.flags & GPU_DRAW_VERTEX_PULL) && wide.last.index_count == 3u && wide.indices[0] == 1u,
        "a too-wide triangle: %llu wide, %u records (%u unpulled), last flags 0x%x with %u indices",
        (unsigned long long)(r->gpu_stats.wide_primitives - wide_before), wide.count, wide.unpulled, wide.last.flags,
        wide.last.index_count);
  g_index_ids = NULL;
  g_index_size = 0;
  g_vertex_stride = 32u;

  /* A texturing pixel program (bound handle, no TEX.B): its texture comes
   * from the constant buffer without shading a first triangle on the CPU. */
  g_gpu_textured = true;
  const uint64_t threads_before = r->stats.shader_faults, probes_before = r->gpu_stats.probe_runs;
  const Seen_Draw textured = gpu_draw_once(r, FRONT_CW_REG);
  g_gpu_textured = false;
  CHECK(r->gpu_stats.probe_runs == probes_before, "the handles came without a probe run");
  CHECK(textured.count == 1 && textured.last.binding_count >= 2u, "textured: %u draws, %u bindings (data + texture)",
        textured.count, textured.last.binding_count);
  CHECK(r->stats.shader_faults == threads_before, "no faults");

  /* A vertex program that samples a texture runs on the GPU too: it shares
   * the draw's texture binding (the pixel program samples the same one). */
  g_gpu_textured = true;
  g_vs_offset = VS_TEX_OFFSET;
  const Seen_Draw vs_tex = gpu_draw_once(r, FRONT_CW_REG);
  g_vs_offset = VS_OFFSET;
  g_gpu_textured = false;
  CHECK(vs_tex.count == 1 && vs_tex.last.vs_shader_id != 0 && vs_tex.last.binding_count >= 2u,
        "texturing vertex program on the GPU: %u draws, vs %u, %u bindings", vs_tex.count, vs_tex.last.vs_shader_id,
        vs_tex.last.binding_count);

  /* A vertex program that reads a storage buffer runs on the GPU: the
   * buffer (its NVN descriptor in c[0]) is copied into the draw's data. */
  const float ssbo[4] = {0.25f, 0.5f, 0.75f, 1.0f};
  memcpy(g_gpu + (SSBO - GPU_BASE), ssbo, sizeof(ssbo));
  g_gpu_textured = true; /* binds c[0] for both stages */
  g_vs_offset = VS_LDG_OFFSET;
  put32(CBUF + SSBO_DESC, (uint32_t)SSBO);
  put32(CBUF + SSBO_DESC + 4u, (uint32_t)(SSBO >> 32));
  put32(CBUF + SSBO_DESC + 8u, sizeof(ssbo));
  const Seen_Draw vs_ldg = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(vs_ldg.count == 1 && vs_ldg.last.vs_shader_id != 0, "storage-buffer vertex program on the GPU: %u draws, vs %u",
        vs_ldg.count, vs_ldg.last.vs_shader_id);
  uint32_t gdesc[WGSL_GLOBAL_WORDS];
  memcpy(gdesc, g_seen_data + 4u * WGSL_DRAW_GLOBALS, sizeof(gdesc));
  float copied[4] = {0};
  if (gdesc[3] + sizeof(copied) <= GPU_POOL_BYTES) memcpy(copied, g_seen_pool + gdesc[3], sizeof(copied));
  CHECK(gdesc[0] == (uint32_t)SSBO && gdesc[1] == 0u && gdesc[2] == sizeof(ssbo) && copied[0] == 0.25f &&
            copied[3] == 1.0f,
        "the buffer's descriptor (0x%x, %u bytes at pool %u) in the data, its bytes in the pool", gdesc[0], gdesc[2],
        gdesc[3]);
  /* An unbound buffer (size 0) keeps the vertices on the CPU. */
  put32(CBUF + SSBO_DESC + 8u, 0);
  const Seen_Draw vs_ldg_cpu = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(vs_ldg_cpu.count == 1 && vs_ldg_cpu.last.vs_shader_id == 0, "an empty buffer: CPU vertices (vs %u)",
        vs_ldg_cpu.last.vs_shader_id);
  /* A buffer too big to copy into the draw's data is read through a mirror
   * (window mode) - not shaded on the CPU. */
  put32(CBUF + SSBO_DESC + 8u, VS_BIG_GLOBAL_BYTES);
  const Seen_Draw vs_ldg_big = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(vs_ldg_big.count == 1 && vs_ldg_big.last.vs_shader_id != 0 && vs_ldg_big.buffer_creates == 1u &&
            vs_ldg_big.resident_binding != 0u,
        "a %u-byte buffer: GPU vertices through a mirror (vs %u, %u buffers made, binding %u)", VS_BIG_GLOBAL_BYTES,
        vs_ldg_big.last.vs_shader_id, vs_ldg_big.buffer_creates, vs_ldg_big.resident_binding);
  /* A raw pointer in a constant buffer of the game's own has no size word:
   * the word after it is other data (Tears of the Kingdom's Depths terrain:
   * "270 MB", past the mapping). With the mapping known it is read through
   * a mirror of what is mapped; without, the vertices stay on the CPU. */
  put32(CBUF + SSBO_DESC + 8u, TOTK_POINTER_NOT_SIZE);
  const Seen_Draw vs_ldg_nosize_cpu = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(vs_ldg_nosize_cpu.count == 1 && vs_ldg_nosize_cpu.last.vs_shader_id == 0,
        "a size word past what can be mirrored, mapping unknown: CPU vertices (vs %u)",
        vs_ldg_nosize_cpu.last.vs_shader_id);
  k_mem.extent = mem_extent;
  const Seen_Draw vs_ldg_nosize = gpu_draw_once(r, FRONT_CW_REG);
  k_mem.extent = NULL;
  CHECK(vs_ldg_nosize.count == 1 && vs_ldg_nosize.last.vs_shader_id != 0 && vs_ldg_nosize.resident_binding != 0u,
        "a size word past the mapping: GPU vertices through a mirror (vs %u, binding %u)",
        vs_ldg_nosize.last.vs_shader_id, vs_ldg_nosize.resident_binding);
  /* A pixel program that reads a storage buffer is translated too, its
   * buffer copied at WGSL_DRAW_PS_GLOBALS. */
  put32(CBUF + SSBO_DESC + 8u, sizeof(ssbo));
  g_vs_offset = VS_OFFSET;
  g_ps_override = PS_LDG_OFFSET;
  const Seen_Draw ps_ldg = gpu_draw_once(r, FRONT_CW_REG);
  memcpy(gdesc, g_seen_data + 4u * WGSL_DRAW_PS_GLOBALS, sizeof(gdesc));
  memset(copied, 0, sizeof(copied));
  if (gdesc[3] + sizeof(copied) <= GPU_POOL_BYTES) memcpy(copied, g_seen_pool + gdesc[3], sizeof(copied));
  CHECK(ps_ldg.count == 1 && ps_ldg.last.shader_id != 0 && gdesc[0] == (uint32_t)SSBO && gdesc[2] == sizeof(ssbo) &&
            copied[1] == 0.5f,
        "storage-buffer pixel program on the GPU: %u draws, shader %u, buffer 0x%x (%u bytes)", ps_ldg.count,
        ps_ldg.last.shader_id, gdesc[0], gdesc[2]);
  /* The pool: a new stream's first chunk wraps; the same draw again finds
   * its chunks unchanged and writes nothing; changed memory is written. */
  CHECK(ps_ldg.pool_writes >= 1u && ps_ldg.pool_wraps == 1u, "pool: %u writes, %u wraps on a new stream",
        ps_ldg.pool_writes, ps_ldg.pool_wraps);
  g_draw_twice = true;
  const Seen_Draw ps_again = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(ps_again.count == 2u && ps_again.pool_writes_before_last == 0u,
        "pool: the same draw again writes nothing (%u draws, %u writes before the second)", ps_again.count,
        ps_again.pool_writes_before_last);
  /* Constant buffers read once per submission: a second draw finds the
   * descriptor's bytes held (the guest CPU writes between submissions),
   * unless a GPU-side write reported the change. */
  g_twice_poke = CBUF + SSBO_DESC; /* the buffer's address: 4 bytes on */
  g_twice_word = (uint32_t)SSBO + 4u;
  const Seen_Draw held = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(held.count == 2u && pooled_cbuf_word(0u, SSBO_DESC) == (uint32_t)SSBO, "cbuf held within a submission (%x)",
        pooled_cbuf_word(0u, SSBO_DESC));
  put32(CBUF + SSBO_DESC, (uint32_t)SSBO);
  g_twice_noted = true;
  const Seen_Draw noted = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(noted.count == 2u && pooled_cbuf_word(0u, SSBO_DESC) == (uint32_t)SSBO + 4u,
        "cbuf read again after a GPU-side write (%x)", pooled_cbuf_word(0u, SSBO_DESC));
  put32(CBUF + SSBO_DESC, (uint32_t)SSBO);
  g_twice_noted = false;
  g_twice_word = 0;
  /* Storage buffers likewise: held within a submission, read again after
   * a GPU-side write to them. */
  g_twice_poke = SSBO + 4u;
  const Seen_Draw global_held = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(global_held.count == 2u && pooled_ps_global(1u) == 0.5f, "storage buffer held within a submission (%.2f)",
        pooled_ps_global(1u));
  putf(SSBO + 4u, 0.5f);
  g_twice_noted = true;
  const Seen_Draw global_noted = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(global_noted.count == 2u && pooled_ps_global(1u) == 7.0f,
        "storage buffer read again after a GPU-side write (%.2f)", pooled_ps_global(1u));
  putf(SSBO + 4u, 0.5f);
  g_twice_noted = false;
  g_twice_poke = 0;
  g_draw_twice = false;
  const float changed = 0.75f;
  memcpy(g_gpu + (SSBO - GPU_BASE) + 4u, &changed, sizeof(changed));
  const Seen_Draw ps_changed = gpu_draw_once(r, FRONT_CW_REG);
  memcpy(gdesc, g_seen_data + 4u * WGSL_DRAW_PS_GLOBALS, sizeof(gdesc));
  memcpy(copied, g_seen_pool + gdesc[3], sizeof(copied));
  CHECK(ps_changed.count == 1u && copied[1] == 0.75f, "pool: changed global memory is written (%.2f)", copied[1]);
  g_ps_override = PS_LDG_MOV_OFFSET;
  const Seen_Draw ps_mov = gpu_draw_once(r, FRONT_CW_REG);
  memcpy(gdesc, g_seen_data + 4u * WGSL_DRAW_PS_GLOBALS, sizeof(gdesc));
  CHECK(ps_mov.count == 1 && ps_mov.last.shader_id != 0 && gdesc[0] == (uint32_t)SSBO,
        "MOV-addressed storage-buffer pixel program on the GPU: %u draws, shader %u", ps_mov.count, ps_mov.last.shader_id);
  /* Two candidate descriptors: both buffers are copied, the shader picks. */
  put32(CBUF + SSBO_DESC + 0x20u, (uint32_t)SSBO);
  put32(CBUF + SSBO_DESC + 0x24u, (uint32_t)(SSBO >> 32));
  put32(CBUF + SSBO_DESC + 0x28u, sizeof(ssbo));
  g_ps_override = PS_LDG_TWO_OFFSET;
  const Seen_Draw ps_two = gpu_draw_once(r, FRONT_CW_REG);
  uint32_t gdesc2[WGSL_GLOBAL_WORDS];
  memcpy(gdesc, g_seen_data + 4u * WGSL_DRAW_PS_GLOBALS, sizeof(gdesc));
  memcpy(gdesc2, g_seen_data + 4u * (WGSL_DRAW_PS_GLOBALS + WGSL_GLOBAL_WORDS), sizeof(gdesc2));
  CHECK(ps_two.count == 1 && ps_two.last.shader_id != 0 && gdesc[0] == (uint32_t)SSBO && gdesc2[0] == (uint32_t)SSBO,
        "two-descriptor storage-buffer pixel program on the GPU: %u draws, shader %u, buffers 0x%x 0x%x", ps_two.count,
        ps_two.last.shader_id, gdesc[0], gdesc2[0]);
  /* The descriptor loaded before a branch: traced across it. */
  g_ps_override = PS_LDG_BRANCH_OFFSET;
  const Seen_Draw ps_branch = gpu_draw_once(r, FRONT_CW_REG);
  memcpy(gdesc, g_seen_data + 4u * WGSL_DRAW_PS_GLOBALS, sizeof(gdesc));
  CHECK(ps_branch.count == 1 && ps_branch.last.shader_id != 0 && gdesc[0] == (uint32_t)SSBO,
        "storage-buffer address across a branch on the GPU: %u draws, shader %u", ps_branch.count, ps_branch.last.shader_id);
  g_ps_override = PS_LDG_ENTRY_OFFSET;
  const Seen_Draw ps_entry = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(ps_entry.count == 0, "a branch into the LDG past the descriptor load: untranslated (%u draws)", ps_entry.count);
  g_ps_override = 0;
  g_gpu_textured = false;
}

/* A pixel program whose only effect is a store, every target channel
 * masked (Tears of the Kingdom's 320x180 store passes): it still runs over
 * the target's area - on the CPU in GPU mode too - and draws nothing.
 * VOLAND_STORES_ONLY_DRAWS=0 skips it. */
static uint32_t ssbo_word(void) {
  uint32_t v = 0;
  memcpy(&v, g_gpu + (SSBO - GPU_BASE), 4);
  return v;
}

static void test_stores_only(Raster3d *r) {
  put32(CBUF + SSBO_DESC, (uint32_t)SSBO);
  put32(CBUF + SSBO_DESC + 4u, (uint32_t)(SSBO >> 32));
  put32(CBUF + SSBO_DESC + 8u, 16u);
  base_state(RT, false, PS_STORE_OFFSET);
  texture_state(); /* binds c[0] */
  raster3d_begin_submission(r);
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  g_regs[0x680] = 0;
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  put32(SSBO, 0);
  setenv("VOLAND_STORES_ONLY_DRAWS", "0", 1);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  unsetenv("VOLAND_STORES_ONLY_DRAWS");
  CHECK(ssbo_word() == 0, "VOLAND_STORES_ONLY_DRAWS=0 skips the store pass (0x%x)", ssbo_word());
  const uint64_t before = r->stats.stores_only_draws;
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(ssbo_word() == STORED_WORD && r->stats.stores_only_draws == before + 1u,
        "a store-only pixel program runs with every channel masked (0x%x)", ssbo_word());
  CHECK(rgba_is(pixel(RT, false, 10, 10), 0, 0, 255, 255), "... and draws nothing");
  /* GPU mode: drawn on the GPU into the masked target, the buffer bound as
   * a writable mirror (stream version 14); guest memory is not written. */
  put32(SSBO, 0);
  g_masked_targets = true;
  g_gpu_textured = true;
  g_ps_override = PS_STORE_OFFSET;
  const Seen_Draw gpu = gpu_draw_once(r, FRONT_CW_REG);
  uint32_t gdesc[WGSL_GLOBAL_WORDS];
  memcpy(gdesc, g_seen_data + 4u * WGSL_DRAW_PS_GLOBALS, sizeof(gdesc));
  CHECK(gpu.count == 1 && gpu.last.target_count == 1u && gpu.last.targets[0].write_mask == 0u &&
            gpu.buffer_slot == WGSL_PS_WINDOW_BINDING_BASE && gpu.buffer_flags == GPU_BIND_WRITABLE &&
            gdesc[0] == (uint32_t)SSBO && gdesc[2] == 16u && ssbo_word() == 0u,
        "GPU mode: a GPU draw storing to its mirror (%u draws, %u targets, mask %u, binding %u flags %u, buffer 0x%x)",
        gpu.count, gpu.last.target_count, gpu.last.targets[0].write_mask, gpu.buffer_slot, gpu.buffer_flags, gdesc[0]);
  /* A draw reading that buffer after it: the mirror, read-only (window mode). */
  g_draw_twice = true;
  g_twice_ps = PS_LDG_MOV_OFFSET; /* loads only */
  const Seen_Draw reader = gpu_draw_once(r, FRONT_CW_REG);
  g_twice_ps = 0;
  g_draw_twice = false;
  CHECK(reader.count == 2u && reader.buffer_slot == WGSL_PS_WINDOW_BINDING_BASE && reader.buffer_flags == 0u &&
            reader.resident_binding != 0u,
        "a reader of the stored buffer binds its mirror read-only (binding %u flags %u, buffer %u)", reader.buffer_slot,
        reader.buffer_flags, reader.resident_binding);
  /* Two buffers stored to: in one mirror they share its binding (WebGPU
   * refuses a buffer in two writable ones), each with its own place in it;
   * in two mirrors each has its own. */
  g_ps_override = PS_STORE_TWO_OFFSET;
  static const uint64_t k_second[2] = {SSBO + 0x100u, SSBO + 2u * GPU_MIRROR_WINDOW_BYTES};
  for (uint32_t far = 0; far < 2u; far++) {
    put32(CBUF + SSBO_DESC + 0x20u, (uint32_t)k_second[far]);
    put32(CBUF + SSBO_DESC + 0x24u, (uint32_t)(k_second[far] >> 32));
    put32(CBUF + SSBO_DESC + 0x28u, 16u);
    const Seen_Draw two = gpu_draw_once(r, FRONT_CW_REG);
    uint32_t g2[2][WGSL_GLOBAL_WORDS];
    memcpy(g2, g_seen_data + 4u * WGSL_DRAW_PS_GLOBALS, sizeof(g2));
    CHECK(two.count == 1 && two.writable_buffers == 1u + far && two.buffer_slot == WGSL_PS_WINDOW_BINDING_BASE + far &&
              (far || g2[1][3] - g2[0][3] == g2[1][0] - g2[0][0]) && g2[0][0] != g2[1][0],
          "two stored buffers, %s: %u draws, %u writable bindings, the last %u, offsets 0x%x 0x%x",
          far ? "two mirrors" : "one mirror", two.count, two.writable_buffers, two.buffer_slot, g2[0][3], g2[1][3]);
  }
  g_ps_override = PS_STORE_OFFSET;
  /* A buffer too large to mirror: shaded on the CPU instead. */
  put32(CBUF + SSBO_DESC + 8u, GPU_MIRROR_WINDOW_BYTES + 4u);
  const uint64_t cpu_before = r->gpu_stats.cpu_store_draws;
  const Seen_Draw cpu = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(cpu.count == 0 && ssbo_word() == STORED_WORD && r->gpu_stats.cpu_store_draws == cpu_before + 1u,
        "GPU mode, no mirror: shaded on the CPU (%u GPU draws, 0x%x)", cpu.count, ssbo_word());
  put32(CBUF + SSBO_DESC + 8u, 16u);
  g_ps_override = 0;
  g_gpu_textured = false;
  g_masked_targets = false;
}

/* GPU mode: a colour draw whose pixel program also stores, into targets
 * no larger than GPU_COLOUR_STORES_MAX_SIDE (Tears of the Kingdom's weapon
 * icons store each tile's light classes from the G-buffer pass), draws
 * with its buffer bound as a writable mirror - the store is not dropped -
 * and a later reader binds that mirror. */
static void test_gpu_colour_stores(Raster3d *r) {
  put32(CBUF + SSBO_DESC, (uint32_t)SSBO);
  put32(CBUF + SSBO_DESC + 4u, (uint32_t)(SSBO >> 32));
  put32(CBUF + SSBO_DESC + 8u, 16u);
  put32(SSBO, 0);
  g_gpu_textured = true;
  g_ps_override = PS_LDG_STG_OFFSET;
  const Seen_Draw gpu = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(gpu.count == 1 && gpu.last.target_count == 1u && gpu.last.targets[0].write_mask != 0u &&
            gpu.buffer_slot == WGSL_PS_WINDOW_BINDING_BASE && gpu.buffer_flags == GPU_BIND_WRITABLE && ssbo_word() == 0u,
        "a colour draw storing to its mirror (%u draws, mask %u, binding %u flags %u)", gpu.count,
        gpu.last.targets[0].write_mask, gpu.buffer_slot, gpu.buffer_flags);
  g_draw_twice = true;
  g_twice_ps = PS_LDG_MOV_OFFSET; /* loads only */
  const Seen_Draw reader = gpu_draw_once(r, FRONT_CW_REG);
  g_twice_ps = 0;
  g_draw_twice = false;
  CHECK(reader.count == 2u && reader.buffer_slot == WGSL_PS_WINDOW_BINDING_BASE && reader.buffer_flags == 0u &&
            reader.resident_binding != 0u,
        "a reader after it binds the mirror read-only (binding %u flags %u, buffer %u)", reader.buffer_slot,
        reader.buffer_flags, reader.resident_binding);
  g_ps_override = 0;
  g_gpu_textured = false;
}

/* A triangle in front of the near plane (z -0.5, depth range [0, 1]) is
 * clipped away, unless SET_VIEW_VOLUME_CLIP_CONTROL clamps depth there:
 * then it draws. In GPU mode the draw asks for unclipped depth. Only a
 * geometry clip mode without z (bits 11-13 not 3 or 5) with PIXEL_MIN_Z
 * clamp (bit 3) clamps: 0x101a (x/y clip) does, 0x181d (x/y/z) clips. */
static void test_depth_clamp(Raster3d *r) {
  base_state(RT, false, PS_OFFSET);
  g_regs[REG_DEPTH_MODE_TEST] = 1;
  raster3d_begin_submission(r);
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 3.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 3.0f, 1, 0, 0, 1);
  for (uint32_t i = 0; i < 3u; i++) putf(VERTICES + 32u * i + 8u, -0.5f);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 10, 10), 0, 0, 255, 255), "in front of the near plane: clipped");
  g_regs[REG_VIEW_VOLUME_CLIP_CONTROL_TEST] = CLIP_CONTROL_CLAMP_NEAR_TEST;
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 10, 10), 255, 0, 0, 255), "depth clamped at the near plane: drawn");
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  g_regs[REG_VIEW_VOLUME_CLIP_CONTROL_TEST] = CLIP_CONTROL_XYZ_CLIP_TEST;
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 10, 10), 0, 0, 255, 255), "0x181d: clipped at the near plane");
  g_regs[REG_VIEW_VOLUME_CLIP_CONTROL_TEST] = CLIP_CONTROL_XY_CLIP_CLAMP_TEST;
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 10, 10), 255, 0, 0, 255), "0x101a: clamped at the near plane, drawn");
  g_regs[REG_VIEW_VOLUME_CLIP_CONTROL_TEST] = 0;
  for (uint32_t i = 0; i < 3u; i++) putf(VERTICES + 32u * i + 8u, 0.0f);
  g_clip_control = CLIP_CONTROL_CLAMP_NEAR_TEST;
  const Seen_Draw clamped = gpu_draw_once(r, FRONT_CW_REG);
  g_clip_control = 0;
  const Seen_Draw clipped = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(clamped.count == 1 && (clamped.last.flags & GPU_DRAW_UNCLIPPED_DEPTH) && clipped.count == 1 &&
            !(clipped.last.flags & GPU_DRAW_UNCLIPPED_DEPTH),
        "GPU mode: unclipped depth with the clamp (flags 0x%x / 0x%x)", clamped.last.flags, clipped.last.flags);
  g_clip_control = CLIP_CONTROL_XY_CLIP_CLAMP_TEST;
  const Seen_Draw xy_clamped = gpu_draw_once(r, FRONT_CW_REG);
  g_clip_control = CLIP_CONTROL_XYZ_CLIP_TEST;
  const Seen_Draw xyz_clipped = gpu_draw_once(r, FRONT_CW_REG);
  g_clip_control = 0;
  CHECK(xy_clamped.count == 1 && (xy_clamped.last.flags & GPU_DRAW_UNCLIPPED_DEPTH) && xyz_clipped.count == 1 &&
            !(xyz_clipped.last.flags & GPU_DRAW_UNCLIPPED_DEPTH),
        "GPU mode: unclipped only without a z clip (0x101a flags 0x%x, 0x181d flags 0x%x)", xy_clamped.last.flags,
        xyz_clipped.last.flags);
}

/* ---- compute: a block of two lane groups meeting at BAR.SYNC --------- */

#define COMPUTE_CODE 0x2000u     /* program region offset of the (header-less) code */
#define COMPUTE_OUT (GPU_BASE + 0x8000u)
#define COMPUTE_THREADS 64u
#define SR_TID_X 0x21u
#define SR_CTAID_X 0x25u
#define COMPUTE_BLOCKS 8u
#define LDST_32 4u /* 32-bit access */

static uint64_t S2R(uint32_t d, uint32_t sr) { return (0xf0c8ull << 48) | GUARD | ((uint64_t)sr << 20) | (RZ << 8) | d; }
static uint64_t SHL_I(uint32_t d, uint32_t a, uint32_t s) { return (0x3848ull << 48) | GUARD | ((uint64_t)s << 20) | ((uint64_t)a << 8) | d; }
static uint64_t IADD_R(uint32_t d, uint32_t a, uint32_t b, bool neg_a) {
  return (0x5c10ull << 48) | GUARD | ((uint64_t)neg_a << 49) | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t SHARED(uint64_t top, uint32_t d, uint32_t a) { return (top << 48) | GUARD | ((uint64_t)LDST_32 << 48) | ((uint64_t)a << 8) | d; }
static uint64_t STG(uint32_t d, uint32_t a) { return (0xeed8ull << 48) | GUARD | ((uint64_t)LDST_32 << 48) | ((uint64_t)a << 8) | d; }
static uint64_t BAR_SYNC(void) { return (0xf0a8ull << 48) | GUARD; }

static void qmd_set(uint32_t *qmd, uint32_t lo, uint32_t width, uint32_t value) {
  for (uint32_t b = 0; b < width; b++) {
    const uint32_t bit = lo + b;
    if ((value >> b) & 1u) qmd[bit / 32u] |= 1u << (bit % 32u);
  }
}

/* A constant buffer bound wider than its mapping (a program's own
 * constants, bound 64 KiB just before the end of the pool) binds what is
 * mapped instead of nothing. */
#define CBUF_TAIL (GPU_BASE + GPU_BYTES - 0x100u)
#define CBUF_BOUND_BYTES 0x10000u

static void test_cbuf_past_mapping(Raster3d *r) {
  const Gpu_Memory mem = {NULL, mem_read, mem_write, NULL, NULL, NULL, mem_extent, NULL, NULL};
  base_state(RT, false, PS_LDC_OFFSET);
  const float colour[4] = {0.0f, 1.0f, 0.0f, 1.0f};
  memcpy(g_gpu + (CBUF_TAIL - GPU_BASE), colour, sizeof(colour));
  g_bindings.address[4][1] = CBUF_TAIL;
  g_bindings.size[4][1] = CBUF_BOUND_BYTES;
  raster3d_begin_submission(r);
  memcpy(&g_regs[0x360], &colour[0], 4); /* clear to black first */
  raster3d_clear(r, g_regs, &mem, 0x3cu);
  vertex(0, -1.0f, -1.0f, 0, 0, 0, 0);
  vertex(1, 3.0f, -1.0f, 0, 0, 0, 0);
  vertex(2, -1.0f, 3.0f, 0, 0, 0, 0);
  Raster3d_Draw d;
  memset(&d, 0, sizeof(d));
  d.kind = RASTER_DRAW_ARRAYS;
  d.topology = 4;
  d.count = 3;
  raster3d_draw(r, g_regs, &g_bindings, &mem, &d);
  raster3d_flush(r, &mem);
  CHECK(rgba_is(pixel(RT, false, 10, 10), 0, 255, 0, 255), "a cbuf bound past its mapping is read: %08x",
        *(const uint32_t *)(const void *)pixel(RT, false, 10, 10));
}

/* In GPU mode the workers share a dispatch whose blocks meet in atomics:
 * every thread adds 1 to one word, and none is lost. */
#define ATOMIC_BLOCKS 256u
#define ATOMIC_REPEATS 8u
static uint64_t RED_ADD_U32(uint32_t v, uint32_t a) { return (0xebf8ull << 48) | GUARD | ((uint64_t)a << 8) | v; }
static void test_compute_atomics_shared(Raster3d *r) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  const uint64_t code[] = {MOV32I(6, (uint32_t)COMPUTE_OUT), MOV32I(9, 1), RED_ADD_U32(9, 6), EXIT()};
  write_program(COMPUTE_CODE, no_sph, code, sizeof(code) / sizeof(code[0]));
  uint32_t qmd[COMPUTE_QMD_WORDS];
  memset(qmd, 0, sizeof(qmd));
  qmd_set(qmd, 256, 32, COMPUTE_CODE + SM_SPH_BYTES);
  qmd_set(qmd, 384, 32, ATOMIC_BLOCKS);
  qmd_set(qmd, 416, 16, 1);
  qmd_set(qmd, 432, 16, 1);
  qmd_set(qmd, 592, 16, COMPUTE_THREADS);
  qmd_set(qmd, 608, 16, 1);
  qmd_set(qmd, 624, 16, 1);
  Compute_Launch launch;
  CHECK(compute_qmd_parse(qmd, &launch), "QMD parses");
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  cregs[COMPUTE_METHOD_PROGRAM_REGION] = (uint32_t)(PROGRAM_REGION >> 32);
  cregs[COMPUTE_METHOD_PROGRAM_REGION + 1u] = (uint32_t)PROGRAM_REGION;
  raster3d_set_workers(r, 4u);
  raster3d_set_gpu(r, &stream);
  const bool no_gpu_compute = r->no_gpu_compute;
  r->no_gpu_compute = true;
  memset(g_gpu + (COMPUTE_OUT - GPU_BASE), 0, 4u);
  for (uint32_t i = 0; i < ATOMIC_REPEATS; i++) {
    raster3d_begin_submission(r);
    raster3d_compute(r, &launch, cregs, &k_mem);
  }
  uint32_t total;
  memcpy(&total, g_gpu + (COMPUTE_OUT - GPU_BASE), sizeof(total));
  CHECK(total == ATOMIC_REPEATS * ATOMIC_BLOCKS * COMPUTE_THREADS, "no atomic add is lost on 4 workers (%u of %u)", total,
        ATOMIC_REPEATS * ATOMIC_BLOCKS * COMPUTE_THREADS);
  r->no_gpu_compute = no_gpu_compute;
  raster3d_set_gpu(r, NULL);
  stream_drain(&seen);
}

/* Images of compute programs: 32-bit unsigned texels in plain rows. */
#define IMAGE_A (GPU_BASE + 0x9000u) /* texture headers 1 and 2 */
#define IMAGE_B (GPU_BASE + 0x9800u)
#define IMAGE_ROW_BYTES 256u
#define IMAGE_WIDTH 64u
#define IMAGE_HEIGHT 8u
#define TIC_R32_UINT (0x0fu | (4u << 7) | (4u << 10) | (4u << 13) | (4u << 16) | (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28))
static void image_header(uint32_t index, uint64_t address) {
  uint32_t tic[8];
  memset(tic, 0, sizeof(tic));
  tic[0] = TIC_R32_UINT;
  tic[1] = (uint32_t)address;
  tic[2] = (uint32_t)(address >> 32) | (2u << 21); /* header version: pitch */
  tic[3] = IMAGE_ROW_BYTES >> 5;
  tic[4] = (IMAGE_WIDTH - 1u) | (1u << 23); /* 2D */
  tic[5] = (IMAGE_HEIGHT - 1u) | (1u << 31);
  memcpy(g_gpu + (TIC_POOL - GPU_BASE) + index * sizeof(tic), tic, sizeof(tic));
}
static uint32_t image_word(uint64_t address, uint32_t x, uint32_t y) {
  uint32_t v;
  memcpy(&v, g_gpu + (address - GPU_BASE) + y * IMAGE_ROW_BYTES + 4u * x, 4);
  return v;
}

static void compute_launch(Compute_Launch *launch, uint32_t blocks, uint32_t shared_bytes, uint32_t cregs[COMPUTE_REGISTER_WORDS]) {
  uint32_t qmd[COMPUTE_QMD_WORDS];
  memset(qmd, 0, sizeof(qmd));
  qmd_set(qmd, 256, 32, COMPUTE_CODE + SM_SPH_BYTES);
  qmd_set(qmd, 384, 32, blocks);
  qmd_set(qmd, 416, 16, 1);
  qmd_set(qmd, 432, 16, 1);
  qmd_set(qmd, 544, 18, shared_bytes);
  qmd_set(qmd, 592, 16, COMPUTE_THREADS);
  qmd_set(qmd, 608, 16, 1);
  qmd_set(qmd, 624, 16, 1);
  CHECK(compute_qmd_parse(qmd, launch), "QMD parses");
  memset(cregs, 0, COMPUTE_REGISTER_WORDS * sizeof(cregs[0]));
  cregs[COMPUTE_METHOD_PROGRAM_REGION] = (uint32_t)(PROGRAM_REGION >> 32);
  cregs[COMPUTE_METHOD_PROGRAM_REGION + 1u] = (uint32_t)PROGRAM_REGION;
  cregs[COMPUTE_METHOD_TEX_HEADER_POOL] = (uint32_t)(TIC_POOL >> 32);
  cregs[COMPUTE_METHOD_TEX_HEADER_POOL + 1u] = (uint32_t)TIC_POOL;
}

/* Thread x of block y: SUST.D n = 64 y + x + 1 to A(x, y), SULD.P and
 * SULD.D it back, SUST.P their sum; SUATOM.ADD 1 to B(0, 0). The same on
 * one worker, on four, and in GPU mode (where it stays on the CPU); never
 * from the memo, or B's count would stand still. */
#define SUATOM_ADD_U32 (0xea60ull << 48)
static void test_compute_surfaces(Raster3d *r) {
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  const uint64_t code[] = {
      S2R(4, SR_TID_X), S2R(5, SR_CTAID_X), SHL_I(2, 5, 6), IADD_R(2, 2, 4, false), MOV32I(9, 1), IADD_R(2, 2, 9, false),
      MOV32I(20, 1), MOV32I(21, 2), MOV32I(10, 0), MOV32I(11, 0),
      SURFACE(SUST_TOP | SURFACE_RAW, 2, 4, 20, SURFACE_B32),
      SURFACE(SULD_TOP, 6, 4, 20, 1u), SURFACE(SULD_TOP | SURFACE_RAW, 7, 4, 20, SURFACE_B32), IADD_R(6, 6, 7, false),
      SURFACE(SUST_TOP, 6, 4, 20, 1u),
      SUATOM_ADD_U32 | SURFACE_2D | GUARD | (21ull << 39) | (9ull << 20) | (10ull << 8) | 12u, EXIT()};
  write_program(COMPUTE_CODE, no_sph, code, sizeof(code) / sizeof(code[0]));
  image_header(1, IMAGE_A);
  image_header(2, IMAGE_B);
  Compute_Launch launch;
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  compute_launch(&launch, IMAGE_HEIGHT, 0, cregs);
  memset(g_gpu + (IMAGE_B - GPU_BASE), 0, 4u);
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  const uint32_t passes = 8u, first_gpu = 4u; /* GPU mode learns a program for a few dispatches first */
  for (uint32_t pass = 0; pass < passes; pass++) {
    raster3d_set_workers(r, pass & 1u ? 4u : 1u);
    if (pass == first_gpu) raster3d_set_gpu(r, &stream);
    memset(g_gpu + (IMAGE_A - GPU_BASE), 0xee, IMAGE_ROW_BYTES * IMAGE_HEIGHT);
    raster3d_begin_submission(r);
    raster3d_compute(r, &launch, cregs, &k_mem);
    uint32_t wrong = 0;
    for (uint32_t y = 0; y < IMAGE_HEIGHT; y++)
      for (uint32_t x = 0; x < IMAGE_WIDTH; x++) wrong += image_word(IMAGE_A, x, y) != 2u * (IMAGE_WIDTH * y + x + 1u);
    CHECK(wrong == 0, "pass %u: surface stores and loads (%u wrong, A(0,0) %x)", pass, wrong, image_word(IMAGE_A, 0, 0));
    CHECK(image_word(IMAGE_B, 0, 0) == (pass + 1u) * COMPUTE_THREADS * IMAGE_HEIGHT, "pass %u: SUATOM.ADD count %u", pass,
          image_word(IMAGE_B, 0, 0));
    stream_drain(&seen);
  }
  raster3d_set_gpu(r, NULL);
  stream_drain(&seen);
  CHECK(r->stats.compute_faults == 0, "no compute faults");
}

/* ATOMS: every thread adds 1 to shared[0]; past the barrier all read the
 * block's thread count - alone on four workers (its lane groups must not
 * be shared out: nothing guards the word) and with other blocks. */
#define SHARED_ATOMIC_REPEATS 32u
static uint64_t ATOMS_ADD_U32(uint32_t d, uint32_t a, uint32_t b) {
  return (0xec00ull << 48) | GUARD | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}
static void test_compute_shared_atomics(Raster3d *r) {
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  const uint64_t code[] = {
      S2R(0, SR_TID_X), S2R(1, SR_CTAID_X), SHL_I(1, 1, 6), IADD_R(0, 0, 1, false), SHL_I(0, 0, 2), MOV32I(2, 0), MOV32I(3, 1),
      ATOMS_ADD_U32(4, 2, 3), ATOMS_ADD_U32(4, 2, 3), BAR_SYNC(), SHARED(0xef48, 5, 2),
      MOV32I(6, (uint32_t)COMPUTE_OUT), IADD_R(7, 0, 6, false), STG(5, 7), EXIT()};
  write_program(COMPUTE_CODE, no_sph, code, sizeof(code) / sizeof(code[0]));
  Compute_Launch launch;
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  compute_launch(&launch, 1u, 16u, cregs);
  raster3d_set_workers(r, 4u);
  const bool no_memo = r->no_compute_memo;
  r->no_compute_memo = true;
  uint32_t wrong = 0;
  raster3d_begin_submission(r);
  for (uint32_t i = 0; i < SHARED_ATOMIC_REPEATS; i++) {
    launch.grid[0] = i & 1u ? COMPUTE_BLOCKS : 1u;
    memset(g_gpu + (COMPUTE_OUT - GPU_BASE), 0xee, COMPUTE_BLOCKS * COMPUTE_THREADS * 4u);
    raster3d_compute(r, &launch, cregs, &k_mem);
    for (uint32_t k = 0; k < launch.grid[0] * COMPUTE_THREADS; k++) {
      uint32_t v;
      memcpy(&v, g_gpu + (COMPUTE_OUT - GPU_BASE) + 4u * k, 4);
      wrong += v != 2u * COMPUTE_THREADS;
    }
  }
  r->no_compute_memo = no_memo;
  CHECK(wrong == 0, "no shared atomic is lost on 4 workers (%u wrong)", wrong);
}

/* Surfaces in pixel programs: a store alone runs on the CPU in both modes;
 * a load gives the colour in software mode, and in GPU mode the draw is
 * still made (its loads read 0 there). */
static void test_pixel_surfaces(Raster3d *r) {
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  base_state(RT, false, PS_SULD_OFFSET);
  texture_state();
  raster3d_begin_submission(r);
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 10, 10), 0, 255, 0, 255), "SULD.P gives the colour: %08x",
        *(const uint32_t *)(const void *)pixel(RT, false, 10, 10));
  base_state(RT, false, PS_SUST_OFFSET);
  texture_state();
  image_header(1, IMAGE_A);
  memset(g_gpu + (IMAGE_A - GPU_BASE), 0, IMAGE_ROW_BYTES * IMAGE_HEIGHT);
  raster3d_begin_submission(r);
  g_regs[0x680] = 0; /* every channel masked */
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(image_word(IMAGE_A, 3, 2) == STORED_WORD && image_word(IMAGE_A, 2, 2) == 0u, "a pixel program's SUST.D (%x)",
        image_word(IMAGE_A, 3, 2));
  memset(g_gpu + (IMAGE_A - GPU_BASE), 0, IMAGE_ROW_BYTES * IMAGE_HEIGHT);
  g_masked_targets = true;
  g_gpu_textured = true;
  g_ps_override = PS_SUST_OFFSET;
  const uint64_t cpu_before = r->gpu_stats.cpu_store_draws;
  const Seen_Draw stores = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(stores.count == 0 && image_word(IMAGE_A, 3, 2) == STORED_WORD && r->gpu_stats.cpu_store_draws == cpu_before + 1u,
        "GPU mode: a surface store pass is shaded on the CPU (%u GPU draws, %x)", stores.count, image_word(IMAGE_A, 3, 2));
  g_masked_targets = false;
  g_ps_override = PS_SULD_OFFSET;
  const Seen_Draw loads = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(loads.count == 1 && loads.last.shader_id != 0, "GPU mode: a colour draw with a SULD is still drawn (%u)", loads.count);
  g_ps_override = 0;
  g_gpu_textured = false;
}

/* A pass whose every pixel stores to an image, on one worker and on
 * several: its threads store without the workers' lock, each noting what
 * it wrote. The image is the same, and a texture over it, cached before
 * the pass, shows all of it afterwards. */
#define PS_STORE_ALL_OFFSET 0x266800u /* SUST.D 64 y + x + 1 to texel (x, y) of image 1; generic 0 = the pixel's position */
#define STORE_ALL_IMAGE RT_BL
static uint64_t F2I_S32(uint32_t d, uint32_t b) {
  return (0x5cb0ull << 48) | GUARD | (3ull << 39) | (1ull << 12) | (2ull << 10) | (2ull << 8) | ((uint64_t)b << 20) | d;
}
/* Two triangles over the target, generic 0 from (0, 0) to (`span`, `span`) in window order. */
static void square_with_span(float span) {
  static const float corner[6][2] = {{-1, -1}, {1, -1}, {-1, 1}, {1, -1}, {1, 1}, {-1, 1}};
  for (uint32_t v = 0; v < 6u; v++)
    vertex(v, corner[v][0], corner[v][1], (corner[v][0] + 1.0f) * 0.5f * span, (corner[v][1] + 1.0f) * 0.5f * span, 0, 1);
}
static void test_pixel_stores_on_workers(Raster3d *r) {
  uint8_t sph[SM_SPH_BYTES];
  memcpy(sph, g_gpu + (PROGRAM_REGION - GPU_BASE) + PS_TEX_OFFSET, sizeof(sph)); /* generic 0 xy, RT0 */
  const uint64_t code[] = {IPA(2, 0x80, 3), IPA(3, 0x84, 3), F2I_S32(4, 2), F2I_S32(5, 3), SHL_I(7, 5, 6), IADD_R(0, 7, 4, false),
                           MOV32I(8, 1), IADD_R(0, 0, 8, false), MOV32I(6, 1),
                           SURFACE(SUST_TOP | SURFACE_RAW, 0, 4, 6, SURFACE_B32), EXIT()};
  write_program(PS_STORE_ALL_OFFSET, sph, code, sizeof(code) / sizeof(code[0]));
  static uint8_t shown[2][RT_SIZE * RT_SIZE * 4u];
  static const uint32_t counts[] = {1u, 4u, 3u};
  const uint32_t image_bytes = RT_SIZE * RT_SIZE * 4u;
  for (uint32_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++) {
    raster3d_set_workers(r, counts[c]);
    memset(g_gpu + (STORE_ALL_IMAGE - GPU_BASE), 0, image_bytes);
    raster3d_sync_range(r, &k_mem, STORE_ALL_IMAGE, image_bytes, true); /* that write */
    raster3d_begin_submission(r);
    for (uint32_t pass = 0; pass < 3u; pass++) { /* sampled, stored to, sampled */
      const bool stores = pass == 1u;
      square_with_span(stores ? (float)RT_SIZE : 1.0f);
      base_state(RT, false, stores ? PS_STORE_ALL_OFFSET : PS_TEX_OFFSET);
      texture_state();
      image_header(1, STORE_ALL_IMAGE);
      uint32_t tic[8];
      memcpy(tic, g_gpu + (TIC_POOL - GPU_BASE) + sizeof(tic), sizeof(tic));
      tic[5] = (RT_SIZE - 1u) | (1u << 31);
      memcpy(g_gpu + (TIC_POOL - GPU_BASE) + sizeof(tic), tic, sizeof(tic));
      tic[0] = 0x08u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) | (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28); /* RGBA8 */
      memcpy(g_gpu + (TIC_POOL - GPU_BASE), tic, sizeof(tic));
      if (stores) g_regs[0x680] = 0; /* every channel masked */
      draw_arrays(r, 4, 6);
      if (pass == 0) {
        raster3d_flush(r, &k_mem);
        CHECK(*(const uint32_t *)(const void *)pixel(RT, false, 9, 5) == 0u, "the empty image is sampled first");
      }
    }
    raster3d_flush(r, &k_mem);
    uint32_t wrong = 0;
    for (uint32_t y = 0; y < RT_SIZE; y++)
      for (uint32_t x = 0; x < RT_SIZE; x++) wrong += image_word(STORE_ALL_IMAGE, x, y) != RT_SIZE * y + x + 1u;
    CHECK(wrong == 0, "%u workers: every pixel's store lands (%u wrong)", counts[c], wrong);
    memcpy(shown[c ? 1 : 0], g_gpu + (RT - GPU_BASE), image_bytes);
    CHECK(!memcmp(shown[c ? 1 : 0], g_gpu + (STORE_ALL_IMAGE - GPU_BASE), image_bytes),
          "%u workers: the texture over the image shows the stores", counts[c]);
  }
  CHECK(!memcmp(shown[0], shown[1], image_bytes), "one worker and several show the same");
  raster3d_set_workers(r, workers_default_count());
}

/* Pixel programs that count their pixels, each pixel for itself: over a
 * 64x64 square of two triangles, 4096 on one worker and on four (where the
 * bands race for the word), with inputs that vary or not, and with quads
 * (SHFL), whose helper pixels along the diagonal do not count. In GPU
 * mode a program whose only access is a RED draws there, its buffer bound
 * writable (wgsl_compute_test has its text). */
#define PS_COUNT_OFFSET 0x266000u
#define PIXEL_COUNT_REPEATS 4u
#define COUNT_WORD SSBO
static uint64_t LDG32(uint32_t d, uint32_t a) { return (0xeed0ull << 48) | GUARD | ((uint64_t)LDST_32 << 48) | ((uint64_t)a << 8) | d; }
static uint64_t ATOM_CAS_U32(uint32_t d, uint32_t a, uint32_t b) {
  return (0xeef0ull << 48) | GUARD | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t ISETP_NE_P0(uint32_t a, uint32_t b) {
  return (0x5b60ull << 48) | GUARD | (5ull << 49) | (7ull << 39) | ((uint64_t)b << 20) | ((uint64_t)a << 8) | 7u;
}
/* @P0 BRA from code[from] back to code[to]. */
static uint64_t BRA_P0_BACK(uint32_t from, uint32_t to) {
  return (0xe240ull << 48) | ((uint64_t)((code_word(to) - code_word(from) - 1u) * 8u & 0xffffffu) << 20) | 0xfull;
}
static void test_pixel_counts(Raster3d *r) {
  uint8_t sph[SM_SPH_BYTES];
  memcpy(sph, g_gpu + (PROGRAM_REGION - GPU_BASE) + PS_TEX_OFFSET, sizeof(sph)); /* generic 0 xy, RT0 */
  const uint64_t suatom = SUATOM_ADD_U32 | SURFACE_2D | GUARD | (21ull << 39) | (9ull << 20) | (10ull << 8) | 12u;
  const uint64_t count_image[] = {IPA(16, 0x80, 3), MOV32I(9, 1), MOV32I(10, 0), MOV32I(11, 0), MOV32I(21, 2), suatom, EXIT()};
  const uint64_t count_red[] = {IPA(16, 0x80, 3), MOV32I(6, (uint32_t)COUNT_WORD), MOV32I(9, 1), RED_ADD_U32(9, 6), EXIT()};
  const uint64_t count_cas[] = {IPA(16, 0x80, 3), MOV32I(6, (uint32_t)COUNT_WORD), MOV32I(9, 1), LDG32(0, 6),
                                IADD_R(1, 0, 9, false), /* again with the value found, until it was the one compared */
                                ATOM_CAS_U32(2, 6, 0), ISETP_NE_P0(2, 0), IADD_R(0, 2, (uint32_t)RZ, false), BRA_P0_BACK(8, 4),
                                EXIT()};
  const struct {
    const char *name;
    const uint64_t *code;
    uint32_t count;
    uint64_t at;
  } programs[] = {{"SUATOM.ADD", count_image, sizeof(count_image) / 8u, IMAGE_B},
                  {"RED.ADD", count_red, sizeof(count_red) / 8u, COUNT_WORD},
                  {"ATOM.CAS", count_cas, sizeof(count_cas) / 8u, COUNT_WORD}};
  for (uint32_t i = 0; i < 24u; i++) {
    const uint32_t program = i % 3u;
    const bool quads = (i / 3u) & 1u, varying = (i / 6u) & 1u, parallel = (i / 12u) & 1u;
    uint64_t code[16];
    uint32_t count = programs[program].count;
    memcpy(code, programs[program].code, count * sizeof(code[0]));
    if (quads) { /* the EXIT, after a derivative */
      code[count - 1u] = SHFL_BFLY(17, 16, 1);
      code[count++] = EXIT();
    }
    write_program(PS_COUNT_OFFSET, sph, code, count);
    static const float corner[6][2] = {{-1, -1}, {1, -1}, {-1, 1}, {1, -1}, {1, 1}, {-1, 1}};
    for (uint32_t v = 0; v < 6u; v++) vertex(v, corner[v][0], corner[v][1], varying ? corner[v][0] : 1.0f, 0, 0, 1);
    base_state(RT, false, PS_COUNT_OFFSET);
    texture_state();
    image_header(2, IMAGE_B);
    g_regs[0x680] = 0; /* every channel masked */
    raster3d_set_workers(r, parallel ? 4u : 1u);
    put32(programs[program].at, 0);
    const uint64_t faults = r->stats.shader_faults;
    for (uint32_t k = 0; k < PIXEL_COUNT_REPEATS; k++) {
      raster3d_begin_submission(r);
      draw_arrays(r, 4, 6);
      raster3d_flush(r, &k_mem);
    }
    uint32_t counted;
    memcpy(&counted, g_gpu + (programs[program].at - GPU_BASE), sizeof(counted));
    CHECK(counted == PIXEL_COUNT_REPEATS * RT_SIZE * RT_SIZE && r->stats.shader_faults == faults,
          "%s counts every pixel once (%s%s, %u workers): %u of %u", programs[program].name, varying ? "varying" : "flat",
          quads ? ", quads" : "", parallel ? 4u : 1u, counted, PIXEL_COUNT_REPEATS * RT_SIZE * RT_SIZE);
  }
  const uint64_t red_e = RED_ADD_U32(9, 4) | (1ull << 48); /* a 64-bit address */
  const uint64_t traced[] = {MOV32I(12, 0), IADD_C_CC(4, 12, SSBO_DESC), IADD_C_X(5, SSBO_DESC + 4u), MOV32I(9, 1), red_e, EXIT()};
  write_program(PS_COUNT_OFFSET, sph, traced, sizeof(traced) / sizeof(traced[0]));
  put32(CBUF + SSBO_DESC, (uint32_t)SSBO);
  put32(CBUF + SSBO_DESC + 4u, (uint32_t)(SSBO >> 32));
  put32(CBUF + SSBO_DESC + 8u, 16u);
  g_masked_targets = g_gpu_textured = true;
  g_ps_override = PS_COUNT_OFFSET;
  const uint64_t cpu_before = r->gpu_stats.cpu_store_draws;
  const Seen_Draw gpu = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(gpu.count == 1u && r->gpu_stats.cpu_store_draws == cpu_before && gpu.buffer_slot == WGSL_PS_WINDOW_BINDING_BASE &&
            gpu.buffer_flags == GPU_BIND_WRITABLE,
        "GPU mode: a RED alone draws with its buffer writable (%u draws, binding %u flags %u)", gpu.count, gpu.buffer_slot,
        gpu.buffer_flags);
  g_masked_targets = g_gpu_textured = false;
  g_ps_override = 0;
}

/* GPU mode: a pass without output that loads an image by a bound handle and
 * runs on the CPU finds what the GPU drew there: the target is read back
 * first (once), and its SUATOM adds to those texels. */
#define PS_ACCUMULATE_OFFSET 0x266400u /* SUATOM.ADD 1 to texel (0, 0) of the image the handle at c[0][4] names */
#define ACCUMULATE_HANDLE_WORD 1u
#define ACCUMULATE_RT RT_BL            /* the masked pass's own target */
#define HALF_SQUARE_PIXELS (RT_SIZE * (RT_SIZE - 1u) / 2u) /* the triangle's; its long edge's centres belong to the other half */
static void test_pixel_surface_reads_back(Raster3d *r) {
  uint8_t sph[SM_SPH_BYTES];
  memcpy(sph, g_gpu + (PROGRAM_REGION - GPU_BASE) + PS_TEX_OFFSET, sizeof(sph));
  const uint64_t code[] = {MOV32I(9, 1), MOV32I(10, 0), MOV32I(11, 0),
                           (0xea00ull << 48) | SURFACE_2D | GUARD | ((uint64_t)ACCUMULATE_HANDLE_WORD << 36) | (9ull << 20) |
                               (10ull << 8) | 12u,
                           EXIT()};
  write_program(PS_ACCUMULATE_OFFSET, sph, code, sizeof(code) / sizeof(code[0]));
  static Gpu_Stream stream;
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
  const uint32_t features = GPU_CONSUMER_READBACK;
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_workers(r, 4u);
  raster3d_set_gpu(r, &stream);
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  raster3d_begin_submission(r);
  base_state(RT, false, PS_OFFSET);
  draw_arrays(r, 4, 3);
  memset(g_gpu + (RT - GPU_BASE), 0, 4u); /* what guest memory held before */
  const uint32_t before = g_readbacks;
  const uint64_t cpu_before = r->gpu_stats.cpu_store_draws;
  base_state(ACCUMULATE_RT, true, PS_ACCUMULATE_OFFSET);
  texture_state();
  image_header(1, RT);
  put32(CBUF + 4u * ACCUMULATE_HANDLE_WORD, 1u);
  g_regs[0x680] = 0;
  draw_arrays(r, 4, 3);
  const uint32_t drawn = 0x005a0000u | (0x70u + before) << 24; /* readback_consumer's texel (0, 0) */
  const uint32_t counted = image_word(RT, 0, 0) - drawn;
  CHECK(r->gpu_stats.cpu_store_draws == cpu_before + 1u && g_readbacks == before + 1u,
        "the pass runs on the CPU, its image read back once (%u readbacks)", g_readbacks - before);
  CHECK(counted == HALF_SQUARE_PIXELS, "its SUATOM adds to what the GPU drew: texel %x, %u added", image_word(RT, 0, 0), counted);
  raster3d_flush(r, &k_mem);
  raster3d_set_gpu(r, NULL);
}

/* Image passes (stream version 27): a pass without output that stores to an
 * image through a handle in the constant buffer. Pokemon Scarlet clears its
 * reflections with SUST and gathers them with SURED.MAX; the GPU makes the
 * reductions, and the plain stores to an image that has them. */
#define PS_IMAGE_SUST_OFFSET 0x266a00u  /* SUST.D IMAGE_CLEARED to texel (3, 2) of the image the handle c[0][4] names */
#define PS_IMAGE_LARGE_OFFSET 0x266c00u /* SURED.MAX IMAGE_LARGE there */
#define PS_IMAGE_SMALL_OFFSET 0x266e00u /* SURED.MAX IMAGE_SMALL there */
#define PS_IMAGE_STG_OFFSET 0x267000u   /* SURED.MAX, and STORED_WORD to the storage buffer */
#define SURED_TOP 0xeb50ull
#define SURED_MAX_U32 (2u << 4)
#define IMAGE_CLEARED 0x11u
#define IMAGE_LARGE 0x30005u
#define IMAGE_SMALL 0x20007u
#define IMAGE_X 3u
#define IMAGE_Y 2u
#define IMAGE_FULL_MASK 0x1111u
static uint32_t g_image_tic[8];     /* image_pass_draw: header 1, once image_header has made it */
static bool g_image_tic_set;
static uint64_t g_image_rt;         /* ... RT0 (0: RT) */
static uint32_t g_image_instances;  /* ... this many instances in one record (0: one) */
static uint32_t g_image_ct_write;   /* ... CT_WRITE(0) */
static Seen_Draw g_image_seen;
static Gpu_Stream g_image_stream;

/* One draw of `ps` with image 1 at IMAGE_A; r keeps its GPU state between them. */
static const Seen_Draw *image_pass_draw(Raster3d *r, uint32_t ps) {
  memset(&g_image_seen, 0, sizeof(g_image_seen));
  base_state(g_image_rt ? g_image_rt : RT, false, ps);
  texture_state();
  image_header(1, IMAGE_A);
  if (g_image_tic_set) memcpy(g_gpu + (TIC_POOL - GPU_BASE) + sizeof(g_image_tic), g_image_tic, sizeof(g_image_tic));
  put32(CBUF + 4u, 1u);
  g_regs[0x680] = g_image_ct_write;
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  raster3d_begin_submission(r);
  Raster3d_Draw d;
  memset(&d, 0, sizeof(d));
  d.kind = RASTER_DRAW_ARRAYS;
  d.topology = 4u;
  d.count = 3u;
  d.instances = g_image_instances;
  raster3d_draw(r, g_regs, &g_bindings, &k_mem, &d);
  raster3d_flush(r, &k_mem);
  if (r->gpu) {
    gpu_stream_publish(&g_image_stream);
    stream_drain(&g_image_seen);
  }
  return &g_image_seen;
}

static const Raster3d_Gpu_Surface *gpu_surface_of(const Raster3d *r, uint64_t address) {
  const Raster3d_Gpu_Surface *best = NULL;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) {
    const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    if (s->in_use && s->address == address && (!best || s->written > best->written)) best = s;
  }
  return best;
}

static void test_image_passes(Raster3d *r) {
  uint8_t sph[SM_SPH_BYTES];
  memcpy(sph, g_gpu + (PROGRAM_REGION - GPU_BASE) + PS_TEX_OFFSET, sizeof(sph));
  const uint64_t sured = SURFACE(SURED_TOP, 0, 4, 6, SURED_MAX_U32);
  const struct {
    uint32_t at, value;
    uint64_t store;
  } programs[] = {{PS_IMAGE_SUST_OFFSET, IMAGE_CLEARED, SURFACE(SUST_TOP | SURFACE_RAW, 0, 4, 6, SURFACE_B32)},
                  {PS_IMAGE_LARGE_OFFSET, IMAGE_LARGE, sured},
                  {PS_IMAGE_SMALL_OFFSET, IMAGE_SMALL, sured}};
  for (uint32_t i = 0; i < 3u; i++) {
    const uint64_t code[] = {MOV32I(4, IMAGE_X), MOV32I(5, IMAGE_Y), MOV_C0(6, 4), MOV32I(0, programs[i].value), programs[i].store, EXIT()};
    write_program(programs[i].at, sph, code, sizeof(code) / sizeof(code[0]));
  }
  const uint64_t stg_e32 = (0xeed8ull << 48) | (4ull << 48) | (1ull << 45) | GUARD | (8ull << 8) | 0u; /* STG.E [R8] = R0 */
  const uint64_t both[] = {MOV32I(4, IMAGE_X), MOV32I(5, IMAGE_Y), MOV_C0(6, 4), MOV32I(12, 0), IADD_C_CC(8, 12, SSBO_DESC),
                           IADD_C_X(9, SSBO_DESC + 4u), MOV32I(0, STORED_WORD), sured, stg_e32, EXIT()};
  write_program(PS_IMAGE_STG_OFFSET, sph, both, sizeof(both) / sizeof(both[0]));
  put32(CBUF + SSBO_DESC, (uint32_t)SSBO);
  put32(CBUF + SSBO_DESC + 4u, (uint32_t)(SSBO >> 32));
  put32(CBUF + SSBO_DESC + 8u, 16u);
  memset(g_gpu + (IMAGE_A - GPU_BASE), 0, IMAGE_ROW_BYTES * IMAGE_HEIGHT);

  /* The software renderer: the larger value stays. */
  image_pass_draw(r, PS_IMAGE_SUST_OFFSET);
  CHECK(image_word(IMAGE_A, IMAGE_X, IMAGE_Y) == IMAGE_CLEARED, "software: SUST.D (%x)", image_word(IMAGE_A, IMAGE_X, IMAGE_Y));
  image_pass_draw(r, PS_IMAGE_LARGE_OFFSET);
  image_pass_draw(r, PS_IMAGE_SMALL_OFFSET);
  CHECK(image_word(IMAGE_A, IMAGE_X, IMAGE_Y) == IMAGE_LARGE, "software: SURED.MAX (%x)", image_word(IMAGE_A, IMAGE_X, IMAGE_Y));

  gpu_stream_init(&g_image_stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &g_image_seen);
  raster3d_set_gpu(r, &g_image_stream);
  uint64_t cpu = r->gpu_stats.cpu_store_draws;
  const Seen_Draw *seen = image_pass_draw(r, PS_IMAGE_SUST_OFFSET);
  CHECK(seen->count == 0 && r->gpu_stats.cpu_store_draws == cpu + 1u && image_word(IMAGE_A, IMAGE_X, IMAGE_Y) == IMAGE_CLEARED,
        "a SUST pass no reduction shares an image with: on the CPU (%u draws, %x)", seen->count,
        image_word(IMAGE_A, IMAGE_X, IMAGE_Y));
  /* RT0 as a colour draw leaves it. */
  g_image_ct_write = IMAGE_FULL_MASK;
  seen = image_pass_draw(r, PS_OFFSET);
  g_image_ct_write = 0;
  const Raster3d_Gpu_Surface *rt = gpu_surface_of(r, RT);
  CHECK(seen->count == 1u && rt, "a colour draw into RT");
  const uint32_t rt_id = rt->id, rt_written = rt->written, rt_changed = rt->changed;
  cpu = r->gpu_stats.cpu_store_draws;
  seen = image_pass_draw(r, PS_IMAGE_LARGE_OFFSET);
  const uint32_t image_id = seen->image_id;
  uint32_t params[WGSL_IMAGE_WORDS];
  memcpy(params, g_seen_data + 4u * WGSL_DRAW_IMAGE_PARAMS(0u), sizeof(params));
  CHECK(seen->count == 1u && r->gpu_stats.cpu_store_draws == cpu && image_id && seen->image_slot == WGSL_PS_IMAGE_BINDING &&
            seen->image_row_bytes == GPU_IMAGE_ROW_ALIGN,
        "a SURED pass is a GPU draw with its image (%u draws, image %u, binding %u, %u bytes a row)", seen->count, image_id,
        seen->image_slot, seen->image_row_bytes);
  CHECK(params[0] == IMAGE_WIDTH && params[1] == IMAGE_HEIGHT && params[2] == IMAGE_ROW_BYTES / 4u, "the image's words: %u %u %u",
        params[0], params[1], params[2]);
  CHECK(seen->last.target_count == 1u && seen->last.targets[0].id == rt_id && !seen->last.targets[0].write_mask,
        "its target stays, masked");
  CHECK(seen->texture_writes && seen->last_write.id == image_id && image_word(IMAGE_A, IMAGE_X, IMAGE_Y) == IMAGE_CLEARED,
        "the guest's texels go up first, and guest memory stays as it was");
  rt = gpu_surface_of(r, RT);
  CHECK(rt && rt->id == rt_id && rt->written == rt_written && rt->changed == rt_changed, "RT0 does not look drawn into");
  seen = image_pass_draw(r, PS_IMAGE_SUST_OFFSET);
  CHECK(seen->count == 1u && seen->image_id == image_id && !seen->texture_writes && r->gpu_stats.cpu_store_draws == cpu,
        "a SUST pass on that image is on the GPU too (%u draws, image %u)", seen->count, seen->image_id);
  /* Sampled: the texture the passes stored to. */
  g_image_ct_write = IMAGE_FULL_MASK;
  image_header(0, IMAGE_A);
  uint32_t header[8];
  memcpy(header, g_gpu + (TIC_POOL - GPU_BASE), sizeof(header));
  g_tic_word0 = 0;
  memset(&g_image_seen, 0, sizeof(g_image_seen));
  base_state(RT_BL, true, PS_TEX_OFFSET);
  texture_state();
  memcpy(g_gpu + (TIC_POOL - GPU_BASE), header, sizeof(header));
  raster3d_begin_submission(r);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  gpu_stream_publish(&g_image_stream);
  stream_drain(&g_image_seen);
  g_image_ct_write = 0;
  CHECK(g_image_seen.count == 1u && g_image_seen.sampled_id == image_id, "a draw samples the image itself (texture %u, image %u)",
        g_image_seen.sampled_id, image_id);
  /* The CPU writes the image: it goes up again before the next pass. */
  raster3d_sync_range(r, &k_mem, IMAGE_A, IMAGE_ROW_BYTES * IMAGE_HEIGHT, true);
  seen = image_pass_draw(r, PS_IMAGE_LARGE_OFFSET);
  CHECK(seen->count == 1u && seen->texture_writes && seen->last_write.id == seen->image_id, "a CPU write goes up again");
  /* What an image pass is not: a SURED pass is skipped, never shaded over
   * what guest memory last held. */
  uint32_t tic[8];
  memcpy(tic, g_gpu + (TIC_POOL - GPU_BASE) + sizeof(tic), sizeof(tic));
  const struct {
    const char *name;
    uint32_t word, value;
    uint32_t pitch_units; /* TIC word 3 */
  } refused[] = {{"over the texel limit", 4, 1023u | (1u << 23), 4096u >> 5},
                 {"over 2048 wide", 4, 2048u | (1u << 23), 8224u >> 5},
                 {"a pitch under a row", 4, tic[4], 128u >> 5},
                 {"a float format", 0, (tic[0] & ~(0xfffu << 7)) | (7u << 7) | (7u << 10) | (7u << 13) | (7u << 16), tic[3]}};
  for (uint32_t i = 0; i < sizeof(refused) / sizeof(refused[0]); i++) {
    memcpy(g_image_tic, tic, sizeof(tic));
    g_image_tic[refused[i].word] = refused[i].value;
    g_image_tic[3] = refused[i].pitch_units;
    if (i == 0) g_image_tic[5] = 511u | (1u << 31); /* 1024 x 512 */
    g_image_tic_set = true;
    const uint64_t skipped = r->stats.skipped_draws;
    seen = image_pass_draw(r, PS_IMAGE_LARGE_OFFSET);
    CHECK(seen->count == 0u && r->stats.skipped_draws == skipped + 1u && r->gpu_stats.cpu_store_draws == cpu, "%s: skipped (%u draws)",
          refused[i].name, seen->count);
  }
  g_image_tic_set = false;
  g_image_instances = 2u;
  uint64_t skipped = r->stats.skipped_draws;
  seen = image_pass_draw(r, PS_IMAGE_LARGE_OFFSET);
  g_image_instances = 0;
  CHECK(seen->count == 0u && r->stats.skipped_draws > skipped, "two instances: skipped (%u draws)", seen->count);
  g_image_rt = IMAGE_A; /* the image is also the colour target */
  skipped = r->stats.skipped_draws;
  seen = image_pass_draw(r, PS_IMAGE_LARGE_OFFSET);
  CHECK(seen->count == 0u && r->stats.skipped_draws == skipped + 1u, "RT0 at the image: a SURED pass is skipped");
  cpu = r->gpu_stats.cpu_store_draws;
  seen = image_pass_draw(r, PS_IMAGE_SUST_OFFSET);
  CHECK(seen->count == 0u && r->gpu_stats.cpu_store_draws == cpu + 1u, "... and a SUST pass runs on the CPU");
  g_image_rt = 0;
  /* With the switch off, as before image passes; a program that also stores
   * to a buffer keeps its GPU draw either way. */
  for (uint32_t off = 0; off < 2u; off++) {
    if (off) setenv("VOLAND_IMAGE_PASSES", "0", 1);
    cpu = r->gpu_stats.cpu_store_draws;
    seen = image_pass_draw(r, PS_IMAGE_STG_OFFSET);
    CHECK(seen->count == 1u && !seen->image_id && seen->buffer_slot == WGSL_PS_WINDOW_BINDING_BASE &&
              seen->buffer_flags == GPU_BIND_WRITABLE && r->gpu_stats.cpu_store_draws == cpu,
          "SURED with a STG: drawn, its buffer writable (switch %u, %u draws, image %u)", !off, seen->count, seen->image_id);
  }
  skipped = r->stats.skipped_draws;
  seen = image_pass_draw(r, PS_IMAGE_LARGE_OFFSET);
  CHECK(seen->count == 0u && r->stats.skipped_draws == skipped + 1u && r->gpu_stats.cpu_store_draws == cpu, "switched off: SURED skipped");
  seen = image_pass_draw(r, PS_IMAGE_SUST_OFFSET);
  CHECK(seen->count == 0u && r->gpu_stats.cpu_store_draws == cpu + 1u, "switched off: SUST on the CPU");
  unsetenv("VOLAND_IMAGE_PASSES");
  raster3d_set_gpu(r, NULL);
  /* A CPU store to an image the GPU reduced into: its texels come back first. */
  static Gpu_Stream stream;
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
  const uint32_t features = GPU_CONSUMER_READBACK;
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, &stream);
  base_state(RT, false, PS_IMAGE_LARGE_OFFSET);
  texture_state();
  image_header(1, IMAGE_A);
  put32(CBUF + 4u, 1u);
  g_regs[0x680] = 0;
  raster3d_begin_submission(r);
  draw_arrays(r, 4, 3);
  memset(g_gpu + (IMAGE_A - GPU_BASE), 0, IMAGE_ROW_BYTES * IMAGE_HEIGHT); /* what guest memory held before */
  g_regs[0x801 + 16u * 5u] = PS_IMAGE_SUST_OFFSET;
  Raster3d_Draw d;
  memset(&d, 0, sizeof(d));
  d.kind = RASTER_DRAW_ARRAYS;
  d.topology = 4u;
  d.count = 3u;
  d.instances = 2u; /* no image pass */
  const uint32_t before = g_readbacks;
  raster3d_draw(r, g_regs, &g_bindings, &k_mem, &d);
  CHECK(g_readbacks == before + 1u && image_word(IMAGE_A, 0, 0) != 0u && image_word(IMAGE_A, IMAGE_X, IMAGE_Y) == IMAGE_CLEARED,
        "a CPU store beside reductions: %u readbacks, texel (0, 0) %x, the stored one %x", g_readbacks - before,
        image_word(IMAGE_A, 0, 0), image_word(IMAGE_A, IMAGE_X, IMAGE_Y));
  raster3d_flush(r, &k_mem);
  raster3d_set_gpu(r, NULL);
}

static void test_compute(Raster3d *r) {
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  const uint64_t code[] = {
      S2R(0, SR_TID_X), SHL_I(1, 0, 2),            /* r1 = tid * 4 */
      SHARED(0xef58, 0, 1),                        /* shared[tid] = tid */
      BAR_SYNC(),
      MOV32I(4, (COMPUTE_THREADS - 1u) * 4u), IADD_R(3, 1, 4, true), /* r3 = (63 - tid) * 4 */
      SHARED(0xef48, 5, 3),                        /* r5 = shared[63 - tid] */
      S2R(8, SR_CTAID_X), IADD_R(5, 5, 8, false),  /* + the block number */
      SHL_I(9, 8, 8),                              /* r9 = block * 64 threads * 4 */
      MOV32I(6, (uint32_t)COMPUTE_OUT), IADD_R(7, 1, 6, false), IADD_R(7, 7, 9, false),
      STG(5, 7),                                   /* out[block * 64 + tid] = r5 */
      EXIT()};
  /* write_program puts a header first: the code starts SM_SPH_BYTES in. */
  write_program(COMPUTE_CODE, no_sph, code, sizeof(code) / sizeof(code[0]));
  uint32_t qmd[COMPUTE_QMD_WORDS];
  memset(qmd, 0, sizeof(qmd));
  qmd_set(qmd, 256, 32, COMPUTE_CODE + SM_SPH_BYTES); /* PROGRAM_OFFSET */
  qmd_set(qmd, 384, 32, COMPUTE_BLOCKS);              /* CTA_RASTER_WIDTH */
  qmd_set(qmd, 416, 16, 1);
  qmd_set(qmd, 432, 16, 1);
  qmd_set(qmd, 544, 18, COMPUTE_THREADS * 4u);        /* SHARED_MEMORY_SIZE */
  qmd_set(qmd, 592, 16, COMPUTE_THREADS);             /* CTA_THREAD_DIMENSION0..2 */
  qmd_set(qmd, 608, 16, 1);
  qmd_set(qmd, 624, 16, 1);
  qmd_set(qmd, 640 + 3, 1, 1);                        /* constant buffer 3 */
  qmd_set(qmd, 928 + 3 * 64, 32, (uint32_t)CBUF);
  qmd_set(qmd, 975 + 3 * 64, 17, 0x100u);
  Compute_Launch launch;
  CHECK(compute_qmd_parse(qmd, &launch), "QMD parses");
  CHECK(launch.program_offset == COMPUTE_CODE + SM_SPH_BYTES && launch.grid[0] == COMPUTE_BLOCKS && launch.grid[1] == 1u &&
            launch.block[0] == COMPUTE_THREADS && launch.shared_bytes == COMPUTE_THREADS * 4u,
        "QMD fields");
  CHECK(launch.cbuf_valid == 1u << 3 && launch.cbuf_address[3] == CBUF && launch.cbuf_size[3] == 0x100u,
        "QMD constant buffer");
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  cregs[COMPUTE_METHOD_PROGRAM_REGION] = (uint32_t)(PROGRAM_REGION >> 32);
  cregs[COMPUTE_METHOD_PROGRAM_REGION + 1u] = (uint32_t)PROGRAM_REGION;
  /* Serially, on four workers (blocks shared out), and one block on four
   * workers (its lane groups shared out between barriers): the same output. */
  const uint32_t worker_counts[3] = {1u, 4u, 4u}, block_counts[3] = {COMPUTE_BLOCKS, COMPUTE_BLOCKS, 1u};
  for (uint32_t pass = 0; pass < 3u; pass++) {
    raster3d_set_workers(r, worker_counts[pass]);
    launch.grid[0] = block_counts[pass];
    memset(g_gpu + (COMPUTE_OUT - GPU_BASE), 0xee, COMPUTE_BLOCKS * COMPUTE_THREADS * 4u);
    const uint64_t before = r->stats.compute_threads;
    raster3d_compute(r, &launch, cregs, &k_mem);
    CHECK(r->stats.compute_threads - before == block_counts[pass] * COMPUTE_THREADS, "every thread of every block ran");
    uint32_t wrong = 0;
    for (uint32_t b = 0; b < block_counts[pass]; b++) {
      for (uint32_t i = 0; i < COMPUTE_THREADS; i++) {
        uint32_t v;
        memcpy(&v, g_gpu + (COMPUTE_OUT - GPU_BASE) + 4u * (b * COMPUTE_THREADS + i), 4);
        if (v != COMPUTE_THREADS - 1u - i + b) {
          if (wrong < 4u) fprintf(stderr, "  %u workers: out[%u][%u] = %08x\n", worker_counts[pass], b, i, v);
          wrong++;
        }
      }
    }
    CHECK(wrong == 0, "out[block][tid] = shared[63 - tid] (other lane group, before the barrier) + block, %u workers, %u blocks (%u wrong)",
          worker_counts[pass], block_counts[pass], wrong);
  }
  CHECK(r->stats.compute_faults == 0, "no compute faults");
}

/* GPU mode: a program's first dispatches run here (they learn which
 * storage buffer it writes); then it runs on the GPU - mirrors of its
 * buffers, a COMPUTE record - and a pulled draw whose vertices it wrote
 * reads them from the mirror (the guest copy is stale). */
#define GPU_CS_OUT (GPU_BASE + 0x42000u)
#define GPU_CS_OTHER_CODE 0x60000u  /* program region offset of the other programs' copies */
#define GPU_CS_OTHER_STRIDE 0x400u
#define GPU_CS_OTHER_PROGRAMS 100u  /* more than the 64 profiles that used to be kept */
#define GPU_CS_DRAIN_EVERY 16u
#define QMD_PROGRAM_OFFSET_BIT 256u
#define CS_SSBO_DESC 0x310u
static uint64_t LDG_E32(uint32_t d, uint32_t a) {
  return (0xeed0ull << 48) | ((uint64_t)LDST_32 << 48) | (1ull << 45) | GUARD | ((uint64_t)a << 8) | d;
}
static uint64_t STG_E32(uint32_t d, uint32_t a) {
  return (0xeed8ull << 48) | ((uint64_t)LDST_32 << 48) | (1ull << 45) | GUARD | ((uint64_t)a << 8) | d;
}

/* Compute mirrors: a page unchanged through several syncs is hashed only
 * on some syncs, and a guest write to it still uploads within the stride
 * (gpu_mirror.c COLD_AFTER_SYNCS / COLD_STRIDE: 8 each). */
#define MIRROR_TEST_VA (GPU_BASE + 0x40000u)
#define MIRROR_TEST_PAGES 16u
#define MIRROR_WARM_SYNCS 24u
#define MIRROR_STRIDE_SYNCS 8u
#define MIRROR_NEAR_VA GPU_BASE
#define MIRROR_FAR_VA (GPU_BASE + (2u << 20))
#define MIRROR_WIDE_BYTES (3u << 20)
#define MIRROR_ALTERNATIONS 6u
#define MIRROR_TAKEN_VA (GPU_BASE + (5u << 19)) /* 2.5 MB: inside both */
static void test_gpu_mirror_cold_pages(void) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  gpu_mirror_reset(&stream);
  const uint32_t bytes = MIRROR_TEST_PAGES * GPU_MIRROR_PAGE_BYTES;
  uint32_t submission = 0, offset = 0;
  for (uint32_t i = 0; i < MIRROR_WARM_SYNCS; i++) {
    CHECK(gpu_mirror_window(&stream, &k_mem, MIRROR_TEST_VA, bytes, submission++, &offset) != 0, "mirrored");
    stream_drain(&seen);
  }
  const Gpu_Mirror_Stats before = *gpu_mirror_stats();
  CHECK(gpu_mirror_window(&stream, &k_mem, MIRROR_TEST_VA, bytes, submission++, &offset) != 0, "mirrored");
  const uint64_t hashed = gpu_mirror_stats()->pages_hashed - before.pages_hashed;
  CHECK(hashed < MIRROR_TEST_PAGES, "cold pages wait their turn (%llu hashed)", (unsigned long long)hashed);
  put32(MIRROR_TEST_VA + 5u * GPU_MIRROR_PAGE_BYTES, 0xC0FFEEu);
  bool uploaded = false;
  for (uint32_t i = 0; i < MIRROR_STRIDE_SYNCS && !uploaded; i++) {
    CHECK(gpu_mirror_window(&stream, &k_mem, MIRROR_TEST_VA, bytes, submission++, &offset) != 0, "mirrored");
    uploaded = gpu_mirror_stats()->pages_uploaded > before.pages_uploaded;
  }
  stream_drain(&seen);
  CHECK(uploaded, "a write to a cold page uploads within the stride");
  /* A page written between its hash and its copy, and then put back: it is
   * known by what went up, so the old bytes go up again. */
  gpu_mirror_reset(&stream);
  const uint64_t word = MIRROR_TEST_VA + 3u * GPU_MIRROR_PAGE_BYTES + 64u;
  g_late_write = word;
  CHECK(gpu_mirror_window(&stream, &k_mem, MIRROR_TEST_VA, bytes, submission++, &offset) != 0 && !g_late_write, "mirrored");
  uint32_t value = 0;
  memcpy(&value, g_gpu + (word - GPU_BASE), sizeof(value));
  put32(word, ~value);
  const uint64_t sent = gpu_mirror_stats()->pages_uploaded;
  CHECK(gpu_mirror_window(&stream, &k_mem, MIRROR_TEST_VA, bytes, submission++, &offset) != 0, "mirrored");
  CHECK(gpu_mirror_stats()->pages_uploaded == sent + 1u, "a page written while it was checked: %llu uploads",
        (unsigned long long)(gpu_mirror_stats()->pages_uploaded - sent));
  stream_drain(&seen);
  gpu_mirror_reset(&stream);
}

/* A dispatch wrote two pages, and never runs again. What the guest writes
 * there since goes up before a draw reads it, beside the dispatch's bytes
 * (Pokemon Scarlet puts a quad's vertices where a dispatch had written: the
 * draw read the old bytes). A page written most of is the guest's again. */
#define MIRROR_DRAW_BYTES 512u /* a draw's range, at the start of the first page */
#define MIRROR_BLOCK_BYTES 256u /* gpu_mirror.c BLOCK_BYTES */
static void test_gpu_mirror_refresh(void) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  gpu_mirror_reset(&stream);
  const uint32_t bytes = 2u * GPU_MIRROR_PAGE_BYTES;
  uint32_t submission = 0, offset = 0, id = 0;
  const uint32_t made = gpu_mirror_window(&stream, &k_mem, MIRROR_TEST_VA, bytes, submission++, &offset);
  CHECK(made != 0, "mirrored");
  gpu_mirror_take(&k_mem, &made, 1, MIRROR_TEST_VA, bytes, 0);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  const Gpu_Mirror_Stats before = *gpu_mirror_stats();
  const uint32_t writes = seen.buffer_writes;
  put32(MIRROR_TEST_VA + MIRROR_DRAW_BYTES, 0xC0FFEEu);
  for (uint32_t twice = 0; twice < 2u; twice++) gpu_mirror_refresh(&stream, &k_mem, MIRROR_TEST_VA, MIRROR_DRAW_BYTES, 0, submission);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(gpu_mirror_resident(MIRROR_TEST_VA, MIRROR_DRAW_BYTES, 0, &id, &offset) && seen.buffer_writes == writes + 1u &&
            gpu_mirror_stats()->pages_uploaded == before.pages_uploaded,
        "a write beside the range: that block goes up, once (%u writes)", seen.buffer_writes - writes);
  CHECK(gpu_mirror_stats()->pages_hashed == before.pages_hashed + 1u, "a page is compared once a submission");
  put32(MIRROR_TEST_VA + MIRROR_DRAW_BYTES - 4u, 0xC0FFEEu);
  gpu_mirror_refresh(&stream, &k_mem, MIRROR_TEST_VA, MIRROR_DRAW_BYTES, 0, ++submission);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(!gpu_mirror_resident(MIRROR_TEST_VA, MIRROR_DRAW_BYTES, 0, &id, &offset) && !gpu_mirror_owned(MIRROR_TEST_VA, MIRROR_DRAW_BYTES, &id) &&
            seen.buffer_writes == writes + 1u + MIRROR_DRAW_BYTES / MIRROR_BLOCK_BYTES,
        "a write into the range: all of it goes up, and is the guest's (%u writes)", seen.buffer_writes - writes);
  CHECK(gpu_mirror_resident(MIRROR_TEST_VA, GPU_MIRROR_PAGE_BYTES, 0, &id, &offset), "the rest of the page is still the dispatch's");
  /* A sync finds one block of a draw's range changed: the draw's others are the guest's too. */
  const uint64_t half = MIRROR_TEST_VA + GPU_MIRROR_PAGE_BYTES / 2u;
  put32(half, 0xC0FFEEu);
  for (uint32_t i = 0; i < MIRROR_STRIDE_SYNCS; i++) (void)gpu_mirror_window(&stream, &k_mem, MIRROR_TEST_VA, bytes, ++submission, &offset);
  CHECK(gpu_mirror_resident(half, MIRROR_DRAW_BYTES, 0, &id, &offset), "the block beside it looks unwritten");
  gpu_mirror_refresh(&stream, &k_mem, half, MIRROR_DRAW_BYTES, 0, submission);
  CHECK(!gpu_mirror_resident(half, MIRROR_DRAW_BYTES, 0, &id, &offset), "a draw's range is one thing's");
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  /* Most of the page changed, but not what this draw reads: that is the dispatch's yet. */
  const uint64_t beside = MIRROR_TEST_VA + GPU_MIRROR_PAGE_BYTES;
  for (uint32_t at = MIRROR_DRAW_BYTES; at < GPU_MIRROR_PAGE_BYTES; at += MIRROR_BLOCK_BYTES) put32(beside + at, 0xF00Du + at);
  gpu_mirror_refresh(&stream, &k_mem, beside, MIRROR_DRAW_BYTES, 0, ++submission);
  CHECK(gpu_mirror_resident(beside, MIRROR_DRAW_BYTES, 0, &id, &offset) &&
            !gpu_mirror_resident(beside + MIRROR_DRAW_BYTES, MIRROR_DRAW_BYTES, 0, &id, &offset),
        "a draw keeps what the guest did not write");
  for (uint32_t at = 0; at < GPU_MIRROR_PAGE_BYTES; at += MIRROR_BLOCK_BYTES) put32(MIRROR_TEST_VA + at, 0xF00Du + at);
  gpu_mirror_refresh(&stream, &k_mem, MIRROR_TEST_VA, MIRROR_DRAW_BYTES, 0, ++submission);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(!gpu_mirror_resident(MIRROR_TEST_VA, MIRROR_DRAW_BYTES, 0, &id, &offset) &&
            gpu_mirror_stats()->pages_returned == before.pages_returned + 1u,
        "a page mostly rewritten is the guest's again");
  CHECK(gpu_mirror_resident(MIRROR_TEST_VA, bytes, 0, &id, &offset), "the next page is still the dispatch's");
  /* What lies beside a dispatch's page in the mirror is as old as the last
   * dispatch: a range over both is read there, once it is brought up to date. */
  gpu_mirror_take(&k_mem, &made, 1, beside, GPU_MIRROR_PAGE_BYTES, 0);
  const uint64_t refreshed = gpu_mirror_stats()->pages_refreshed, sent = gpu_mirror_stats()->pages_uploaded;
  put32(MIRROR_TEST_VA, 0xBEEFu);
  gpu_mirror_refresh(&stream, &k_mem, MIRROR_TEST_VA, bytes, 0, ++submission);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(gpu_mirror_resident(MIRROR_TEST_VA, bytes, 0, &id, &offset) && gpu_mirror_stats()->pages_refreshed == refreshed + 1u &&
            gpu_mirror_stats()->pages_uploaded == sent + 1u,
        "a page of the guest's in the range goes up again");
  gpu_mirror_reset(&stream);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
}

/* The CPU side writes a few bytes into a dispatch's page (a DMA copy, an
 * inline upload): only those blocks are the guest's, and go up though their
 * bytes are what guest memory held before (a counter back to 0). */
#define MIRROR_COUNTER_VA (MIRROR_TEST_VA + 5u * MIRROR_BLOCK_BYTES)
#define MIRROR_COPY_BLOCKS 12u /* most of a page */
static void test_gpu_mirror_cpu_wrote(void) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  gpu_mirror_reset(&stream);
  const uint32_t bytes = 2u * GPU_MIRROR_PAGE_BYTES;
  uint32_t submission = 0, offset = 0, writer = 0;
  for (uint32_t by_draw = 0; by_draw < 2u; by_draw++) { /* found by a dispatch's sync, by a draw */
    const uint32_t made = gpu_mirror_window(&stream, &k_mem, MIRROR_TEST_VA, bytes, submission, &offset);
    gpu_mirror_take(&k_mem, &made, 1, MIRROR_TEST_VA, bytes, 0);
    gpu_stream_publish(&stream);
    stream_drain(&seen);
    gpu_mirror_cpu_wrote(MIRROR_COUNTER_VA, 4u);
    gpu_mirror_cpu_wrote(MIRROR_COUNTER_VA, 4u); /* noted twice: a dispatch on the CPU does */
    CHECK(!gpu_mirror_owned(MIRROR_COUNTER_VA, 4u, &writer) && gpu_mirror_owned(MIRROR_COUNTER_VA + MIRROR_BLOCK_BYTES, 4u, &writer) &&
              gpu_mirror_owned(MIRROR_TEST_VA, 4u, &writer),
          "the rest of the page is still the dispatch's");
    for (uint32_t twice = 0; twice < 2u; twice++) {
      const uint32_t writes = seen.buffer_writes;
      if (by_draw) gpu_mirror_refresh(&stream, &k_mem, MIRROR_TEST_VA, GPU_MIRROR_PAGE_BYTES, 0, submission);
      else (void)gpu_mirror_window(&stream, &k_mem, MIRROR_TEST_VA, bytes, submission, &offset);
      gpu_stream_publish(&stream);
      stream_drain(&seen);
      CHECK(seen.buffer_writes == writes + !twice && g_seen_buffer_write.bytes == MIRROR_BLOCK_BYTES &&
                g_seen_buffer_write.offset == offset + (uint32_t)(MIRROR_COUNTER_VA - MIRROR_TEST_VA),
            "its block goes up in the same submission, once (%u writes, %u bytes)", seen.buffer_writes - writes, g_seen_buffer_write.bytes);
      submission += twice;
    }
  }
  const uint64_t next = MIRROR_TEST_VA + GPU_MIRROR_PAGE_BYTES, copied = MIRROR_COPY_BLOCKS * MIRROR_BLOCK_BYTES;
  for (uint32_t b = 0; b < MIRROR_COPY_BLOCKS; b++) put32(next + b * MIRROR_BLOCK_BYTES, 0xD0Au + b);
  gpu_mirror_cpu_wrote(next, copied);
  (void)gpu_mirror_window(&stream, &k_mem, MIRROR_TEST_VA, bytes, submission++, &offset);
  CHECK(!gpu_mirror_owned(next, copied, &writer) && gpu_mirror_owned(next + copied, 4u, &writer), "nor does a large copy take the rest of a page");
  gpu_mirror_cpu_wrote(next, GPU_MIRROR_PAGE_BYTES);
  CHECK(!gpu_mirror_owned(next, GPU_MIRROR_PAGE_BYTES, &writer), "a page written whole is the guest's");
  gpu_mirror_reset(&stream);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
}

/* A window over the end of a mirror: a larger one takes its place, and what
 * a dispatch wrote is copied into it. */
#define MIRROR_GROWN_AT (GPU_MIRROR_CHUNK_BYTES - GPU_MIRROR_PAGE_BYTES) /* the page the dispatch wrote, a chunk's last */
static void test_gpu_mirror_grows(void) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  gpu_mirror_reset(&stream);
  const uint64_t page = GPU_BASE + MIRROR_GROWN_AT, before = page - GPU_MIRROR_PAGE_BYTES;
  const uint32_t bytes = 2u * GPU_MIRROR_PAGE_BYTES;
  uint32_t submission = 0, offset = 0, id = 0;
  const uint32_t small = gpu_mirror_window(&stream, &k_mem, before, bytes, submission++, &offset);
  gpu_mirror_take(&k_mem, &small, 1, page, GPU_MIRROR_PAGE_BYTES, 0);
  const uint32_t large = gpu_mirror_window(&stream, &k_mem, page, bytes, submission++, &offset);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  const Gpu_Rec_Buffer_Copy *c = &seen.buffer_copy;
  CHECK(small && large && small != large && gpu_mirror_bytes(large) == 2u * GPU_MIRROR_CHUNK_BYTES, "a larger mirror: %u, %u", small, large);
  CHECK(seen.buffer_copies == 1u && c->source == small && c->destination == large && c->bytes == GPU_MIRROR_PAGE_BYTES &&
            c->source_offset == MIRROR_GROWN_AT && c->destination_offset == c->source_offset,
        "the dispatch's page is copied: %u copies, %u -> %u, %u bytes", seen.buffer_copies, c->source, c->destination, c->bytes);
  CHECK(gpu_mirror_resident(page, GPU_MIRROR_PAGE_BYTES, 0, &id, &offset) && id == large, "and is read there");
  CHECK(!gpu_mirror_resident(before, GPU_MIRROR_PAGE_BYTES, 0, &id, &offset), "the page before it is the guest's");
  gpu_mirror_reset(&stream);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
}

/* The guest, dispatches and draws at random over mirrors that overlap, merge
 * and stand side by side: a draw reads what was written last, be it from a
 * mirror or from guest memory. Dispatches and the guest write whole blocks,
 * the guest at most half of a page's (more is another use of the page). */
#define FUZZ_ROUNDS 12u
#define FUZZ_STEPS 220u
#define FUZZ_VA (GPU_BASE + 2u * GPU_MIRROR_CHUNK_BYTES - FUZZ_PAGES / 2u * GPU_MIRROR_PAGE_BYTES) /* over the end of a chunk */
#define FUZZ_PAGES 10u
#define FUZZ_PAGE_BLOCKS (GPU_MIRROR_PAGE_BYTES / SHADOW_BLOCK_BYTES)
#define FUZZ_BLOCKS (FUZZ_PAGES * FUZZ_PAGE_BLOCKS)
#define FUZZ_SEED 0x2545F491u
#define FUZZ_LEAST_CHECKED 800u
#define FUZZ_WINDOWS 3u /* at most, of a dispatch */
#define FUZZ_NEAR_BYTES ((uint32_t)(FUZZ_VA - MIRROR_NEAR_VA) + FUZZ_PAGES * GPU_MIRROR_PAGE_BYTES)
static uint32_t g_fuzz;
static uint32_t fuzz_below(uint32_t n) {
  g_fuzz ^= g_fuzz << 13;
  g_fuzz ^= g_fuzz >> 17;
  g_fuzz ^= g_fuzz << 5;
  return g_fuzz % n;
}
static void test_gpu_mirror_fuzz(void) {
  static Gpu_Stream stream;
  static Shadow shadow;
  uint32_t want[FUZZ_BLOCKS], tag = 1u, submission = 0, offset = 0, checked = 0, from_mirror = 0, wrong = 0;
  bool by_gpu[FUZZ_BLOCKS], placed[FUZZ_BLOCKS]; /* placed: the CPU side wrote it, and said so */
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  gpu_mirror_reset(&stream);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  memset(&shadow, 0, sizeof(shadow));
  g_shadow = &shadow;
  g_fuzz = FUZZ_SEED;
  for (uint32_t round = 0; round < FUZZ_ROUNDS; round++) {
    gpu_mirror_reset(&stream);
    for (uint32_t b = 0; b < FUZZ_BLOCKS; b++) {
      want[b] = tag++;
      by_gpu[b] = placed[b] = false;
      put32(FUZZ_VA + b * SHADOW_BLOCK_BYTES, want[b]);
    }
    const uint32_t layout = round % 3u;
    const uint64_t wide_va[2] = {MIRROR_NEAR_VA, layout == 2u ? FUZZ_VA : MIRROR_FAR_VA};
    const uint32_t wide_bytes[2] = {layout == 2u ? FUZZ_NEAR_BYTES : MIRROR_WIDE_BYTES,
                                    layout == 2u ? GPU_MIRROR_WINDOW_BYTES : MIRROR_WIDE_BYTES};
    if (layout) { /* two side by side */
      gpu_mirror_window(&stream, &k_mem, wide_va[0], wide_bytes[0], ++submission, &offset);
      const uint32_t second = gpu_mirror_window(&stream, &k_mem, wide_va[1], wide_bytes[1], submission, &offset);
      if (layout == 2u) { /* the second grows, until they are too large to be one */
        const uint64_t end = wide_va[1] + wide_bytes[1] - GPU_MIRROR_PAGE_BYTES;
        gpu_mirror_take(&k_mem, &second, 1, end, GPU_MIRROR_PAGE_BYTES, 0);
        gpu_mirror_window(&stream, &k_mem, end, MIRROR_WIDE_BYTES, submission, &offset);
      }
    }
    for (uint32_t step = 0; step < FUZZ_STEPS; step++) {
      const uint32_t what = fuzz_below(9u), first = fuzz_below(FUZZ_BLOCKS);
      const uint32_t most = FUZZ_BLOCKS - first < 2u * FUZZ_PAGE_BLOCKS ? FUZZ_BLOCKS - first : 2u * FUZZ_PAGE_BLOCKS;
      uint32_t count = 1u + fuzz_below(most);
      const uint64_t va = FUZZ_VA + first * SHADOW_BLOCK_BYTES;
      submission++;
      if (what == 0u && fuzz_below(4u) == 0u) { /* the guest puts a page to another use */
        const uint32_t page = first / FUZZ_PAGE_BLOCKS * FUZZ_PAGE_BLOCKS;
        for (uint32_t b = page; b < page + FUZZ_PAGE_BLOCKS; b++) {
          want[b] = tag++;
          by_gpu[b] = placed[b] = false;
          put32(FUZZ_VA + b * SHADOW_BLOCK_BYTES, want[b]);
        }
      } else if (what == 8u) { /* a DMA copy, or a dispatch on the CPU */
        for (uint32_t b = first; b < first + count; b++) {
          want[b] = tag++;
          by_gpu[b] = false;
          placed[b] = true;
          put32(FUZZ_VA + b * SHADOW_BLOCK_BYTES, want[b]);
        }
        gpu_mirror_cpu_wrote(va, count * SHADOW_BLOCK_BYTES);
      } else if (what < 2u) { /* the guest writes a few blocks of a page's first half */
        const uint32_t page = first / FUZZ_PAGE_BLOCKS * FUZZ_PAGE_BLOCKS;
        for (uint32_t i = 0; i < 3u; i++) {
          const uint32_t b = page + fuzz_below(FUZZ_PAGE_BLOCKS / 2u);
          want[b] = tag++;
          by_gpu[b] = placed[b] = false;
          put32(FUZZ_VA + b * SHADOW_BLOCK_BYTES, want[b]);
        }
      } else if (what < 5u) { /* a dispatch: in step with the guest first (a cold page waits its turn) */
        uint64_t win[FUZZ_WINDOWS], mirror_va[FUZZ_WINDOWS];
        uint32_t size[FUZZ_WINDOWS], bound[FUZZ_WINDOWS], bounds = 0;
        const uint32_t windows = 1u + fuzz_below(FUZZ_WINDOWS);
        for (uint32_t k = 0; k < windows; k++) { /* the first is written; others may be wide */
          const uint32_t at = k ? fuzz_below(FUZZ_BLOCKS - count + 1u) : first;
          const uint32_t kind = k && layout ? fuzz_below(4u) : 0u;
          const bool wide = kind == 1u || kind == 2u;
          win[k] = wide ? wide_va[kind - 1u] : FUZZ_VA + at * SHADOW_BLOCK_BYTES;
          size[k] = wide ? wide_bytes[kind - 1u] : count * SHADOW_BLOCK_BYTES;
        }
        for (uint32_t k = windows; k > 1u && fuzz_below(2u); k = 0) { /* or the last */
          const uint64_t w = win[0];
          const uint32_t n = size[0];
          win[0] = win[k - 1u];
          size[0] = size[k - 1u];
          win[k - 1u] = w;
          size[k - 1u] = n;
        }
        for (uint32_t i = 0; i <= MIRROR_STRIDE_SYNCS; i++, submission++) {
          uint64_t before = gpu_mirror_changes() + 1u;
          while (before != gpu_mirror_changes()) { /* as compute_on_gpu */
            before = gpu_mirror_changes();
            bounds = 0;
            for (uint32_t k = 0; k < windows; k++) {
              const uint32_t id = gpu_mirror_window(&stream, &k_mem, win[k], size[k], submission, &offset);
              uint32_t m = 0;
              while (m < bounds && bound[m] != id) m++;
              if (m < bounds) continue;
              bound[bounds] = id;
              mirror_va[bounds++] = win[k] - offset;
            }
            for (uint32_t k = 0; k < windows; k++)
              for (uint32_t m = 0; m < bounds; m++) gpu_mirror_sync(&stream, &k_mem, bound[m], win[k], size[k], submission);
            gpu_stream_publish(&stream);
            stream_drain(&seen);
          }
        }
        for (uint32_t b = 0; b < count; b++) {
          const uint64_t at = va + b * SHADOW_BLOCK_BYTES;
          uint32_t m = 0; /* the program's lookup: the first bound mirror with the address */
          while (m < bounds && (at < mirror_va[m] || at >= mirror_va[m] + gpu_mirror_bytes(bound[m]))) m++;
          if (m == bounds) {
            wrong++;
            continue;
          }
          uint32_t *word = &shadow.word[bound[m] % SHADOW_BUFFERS][(at - mirror_va[m]) / SHADOW_BLOCK_BYTES];
          CHECK(*word == want[first + b], "a dispatch reads what was written last");
          if (fuzz_below(3u) == 0u) continue; /* not all of its window */
          *word = want[first + b] = tag++;
          by_gpu[first + b] = true;
          placed[first + b] = false;
        }
        gpu_mirror_take(&k_mem, bound, bounds, va, count * SHADOW_BLOCK_BYTES, 0);
      } else { /* a draw reads what one of them wrote */
        uint32_t id = 0, n = 0, one = first;
        while (one < first + count - 1u && placed[one]) one++; /* placed blocks go with either's */
        while (n < count && (placed[first + n] || by_gpu[first + n] == by_gpu[one])) n++;
        count = n;
        const uint32_t bytes = count * SHADOW_BLOCK_BYTES;
        bool resident = gpu_mirror_resident(va, bytes, 0, &id, &offset);
        if (resident) {
          gpu_mirror_refresh(&stream, &k_mem, va, bytes, id, submission);
          resident = gpu_mirror_resident(va, bytes, id, &id, &offset);
        }
        gpu_stream_publish(&stream);
        stream_drain(&seen);
        uint32_t writer = 0;
        if (!resident && gpu_mirror_owned(va, bytes, &writer)) continue; /* across two mirrors: neither has it all */
        for (uint32_t b = 0; b < count; b++) {
          uint32_t word = 0;
          if (resident) word = shadow.word[id % SHADOW_BUFFERS][offset / SHADOW_BLOCK_BYTES + b];
          else memcpy(&word, g_gpu + (va - GPU_BASE) + b * SHADOW_BLOCK_BYTES, sizeof(word));
          wrong += word != want[first + b];
        }
        checked++;
        from_mirror += resident;
      }
    }
  }
  CHECK(!wrong && checked > FUZZ_LEAST_CHECKED && from_mirror > checked / 4u && seen.buffer_copies,
        "draws read what was written last: %u blocks wrong, %u draws, %u from mirrors, %u copies", wrong, checked, from_mirror,
        seen.buffer_copies);
  g_shadow = NULL;
  gpu_mirror_reset(&stream);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
}

/* Mirrors too far apart to merge (their union is past GPU_MIRROR_WINDOW_BYTES)
 * live side by side, until a dispatch writes what both hold: they are one
 * then. Past GPU_MIRROR_MAX_BYTES they stay two, and copy it. */
static void test_gpu_mirror_neighbours(void) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  gpu_mirror_reset(&stream);
  stream_drain(&seen);
  const Gpu_Mirror_Stats before = *gpu_mirror_stats();
  uint32_t submission = 0, offset = 0, near = 0, far = 0;
  bool stable = true;
  for (uint32_t i = 0; i < MIRROR_ALTERNATIONS; i++) {
    const uint32_t a = gpu_mirror_window(&stream, &k_mem, MIRROR_NEAR_VA, MIRROR_WIDE_BYTES, submission, &offset);
    stream_drain(&seen);
    const uint32_t b = gpu_mirror_window(&stream, &k_mem, MIRROR_FAR_VA, MIRROR_WIDE_BYTES, submission++, &offset);
    stream_drain(&seen);
    if (!i) {
      near = a;
      far = b;
    }
    stable = stable && a == near && b == far && a && b;
  }
  const uint64_t made = gpu_mirror_stats()->created - before.created;
  CHECK(stable && near != far && made == 2u, "neighbours side by side: %llu mirrors made, ids %u %u (stable %d)",
        (unsigned long long)made, near, far, stable);
  const uint32_t bound[2] = {far, near}; /* the program's order: its store goes to the first that holds the address */
  gpu_mirror_take(&k_mem, bound, 2, MIRROR_TAKEN_VA, GPU_MIRROR_PAGE_BYTES, 0);
  uint32_t id = 0;
  CHECK(gpu_mirror_resident(MIRROR_TAKEN_VA, GPU_MIRROR_PAGE_BYTES, 0, &id, &offset) && id == far, "written in the mirror bound first (%u)", id);
  const uint32_t both = gpu_mirror_window(&stream, &k_mem, MIRROR_NEAR_VA, MIRROR_WIDE_BYTES, submission++, &offset);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(both != near && both != far && gpu_mirror_window(&stream, &k_mem, MIRROR_FAR_VA, MIRROR_WIDE_BYTES, submission++, &offset) == both,
        "one mirror from there on (%u)", both);
  CHECK(seen.buffer_copies == 1u && seen.buffer_copy.source == far && seen.buffer_copy.destination == both &&
            seen.buffer_copy.bytes == GPU_MIRROR_PAGE_BYTES &&
            seen.buffer_copy.source_offset == (uint32_t)(MIRROR_TAKEN_VA - MIRROR_FAR_VA) &&
            seen.buffer_copy.destination_offset == (uint32_t)(MIRROR_TAKEN_VA - MIRROR_NEAR_VA),
        "with the dispatch's page (%u copies, %u -> %u)", seen.buffer_copies, seen.buffer_copy.source, seen.buffer_copy.destination);
  stream_drain(&seen);

  /* The largest mirror, and a window over its end. */
  gpu_mirror_take(&k_mem, &both, 1, MIRROR_NEAR_VA, MIRROR_WIDE_BYTES, 0);
  const uint64_t next = MIRROR_FAR_VA + MIRROR_WIDE_BYTES - GPU_MIRROR_PAGE_BYTES; /* 5 MB less a page */
  gpu_mirror_take(&k_mem, &both, 1, next, GPU_MIRROR_PAGE_BYTES, 0);
  const uint32_t large = gpu_mirror_window(&stream, &k_mem, next, MIRROR_WIDE_BYTES, submission++, &offset); /* 8 MB less a page */
  const uint64_t end = next + MIRROR_WIDE_BYTES - GPU_MIRROR_PAGE_BYTES;
  const uint32_t past = gpu_mirror_window(&stream, &k_mem, end, MIRROR_WIDE_BYTES, submission++, &offset);
  CHECK(large && past && large != past && gpu_mirror_bytes(large) + gpu_mirror_bytes(past) > GPU_MIRROR_MAX_BYTES, "too large to be one: %u, %u", large, past);
  gpu_mirror_take(&k_mem, &large, 1, end, GPU_MIRROR_PAGE_BYTES, 0);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  seen.buffer_copies = 0;
  for (uint32_t again = 0; again < 2u; again++) {
    CHECK(gpu_mirror_window(&stream, &k_mem, end, MIRROR_WIDE_BYTES, submission++, &offset) == past, "the neighbour stays");
    gpu_stream_publish(&stream);
    stream_drain(&seen);
  }
  CHECK(seen.buffer_copies == 1u && seen.buffer_copy.source == large && seen.buffer_copy.destination == past,
        "and copies the page once (%u copies, %u -> %u)", seen.buffer_copies, seen.buffer_copy.source, seen.buffer_copy.destination);
  /* Both have it now: a draw may ask for the one its other streams are in. */
  CHECK(gpu_mirror_resident(end, GPU_MIRROR_PAGE_BYTES, past, &id, &offset) && id == past &&
            gpu_mirror_resident(end, GPU_MIRROR_PAGE_BYTES, large, &id, &offset) && id == large,
        "either can be read");
  uint32_t writer = 0;
  for (uint32_t at = 0; at < GPU_MIRROR_PAGE_BYTES; at += MIRROR_BLOCK_BYTES) put32(MIRROR_TAKEN_VA - GPU_MIRROR_PAGE_BYTES + at, 0xF00Du + at);
  (void)gpu_mirror_window(&stream, &k_mem, MIRROR_NEAR_VA, MIRROR_WIDE_BYTES, submission++, &offset);
  CHECK(!gpu_mirror_owned(MIRROR_TAKEN_VA - GPU_MIRROR_PAGE_BYTES, GPU_MIRROR_PAGE_BYTES, &writer), "a page the guest took back is no mirror's");
  gpu_mirror_reset(&stream);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
}

/* A full-size window off a page boundary, GPU-written, and a window on its
 * last page: one mirror holds both, and stays (replacing each other's, as
 * they once did, lost the written pages at every dispatch). A read by the
 * CPU of written pages names the program that wrote them. */
#define MIRROR_OFF_PAGE 0x180u
#define MIRROR_WRITER 0xdfda7f73u
static void test_gpu_mirror_shared_page(void) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  gpu_mirror_reset(&stream);
  stream_drain(&seen);
  const uint64_t wide = GPU_BASE + MIRROR_OFF_PAGE, after = wide + GPU_MIRROR_WINDOW_BYTES;
  uint32_t offset = 0, submission = 0, writer = 0;
  const uint32_t first = gpu_mirror_window(&stream, &k_mem, wide, GPU_MIRROR_WINDOW_BYTES, submission, &offset);
  CHECK(first && offset == MIRROR_OFF_PAGE,
        "a full window off a page boundary is mirrored (offset 0x%x)", offset);
  stream_drain(&seen);
  gpu_mirror_take(&k_mem, &first, 1, wide, GPU_MIRROR_WINDOW_BYTES, MIRROR_WRITER);
  const uint32_t both = gpu_mirror_window(&stream, &k_mem, after, GPU_MIRROR_PAGE_BYTES, submission, &offset);
  stream_drain(&seen);
  gpu_mirror_take(&k_mem, &both, 1, wide, GPU_MIRROR_WINDOW_BYTES, MIRROR_WRITER);
  const uint64_t made = gpu_mirror_stats()->created;
  bool same = both != 0;
  for (uint32_t i = 0; i < MIRROR_ALTERNATIONS; i++) {
    submission++;
    same = same && gpu_mirror_window(&stream, &k_mem, wide, GPU_MIRROR_WINDOW_BYTES, submission, &offset) == both;
    same = same && gpu_mirror_window(&stream, &k_mem, after, GPU_MIRROR_PAGE_BYTES, submission, &offset) == both;
    stream_drain(&seen);
  }
  CHECK(same && gpu_mirror_stats()->created == made, "one mirror holds both windows");
  CHECK(gpu_mirror_owned(wide + 4u, 4u, &writer) && writer == MIRROR_WRITER, "written by %08x", writer);
  CHECK(!gpu_mirror_owned(after + 2u * GPU_MIRROR_PAGE_BYTES, 4u, &writer), "nothing written past it");
  CHECK(gpu_mirror_uniform(wide, GPU_MIRROR_WINDOW_BYTES) && !gpu_mirror_uniform(wide - GPU_MIRROR_PAGE_BYTES, GPU_MIRROR_WINDOW_BYTES) &&
            gpu_mirror_uniform(after + 2u * GPU_MIRROR_PAGE_BYTES, 4u),
        "written pages, those and unwritten ones, unwritten ones");
  gpu_mirror_cpu_wrote(wide, GPU_MIRROR_WINDOW_BYTES);
  CHECK(!gpu_mirror_owned(wide, GPU_MIRROR_WINDOW_BYTES, &writer), "the guest's own writes take the pages back");
  gpu_mirror_reset(&stream);
  stream_drain(&seen);
}

static void test_gpu_compute(Raster3d *r) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  /* out[tid] = in[tid]: the vertices (in) copied to GPU_CS_OUT. */
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  const uint64_t code[] = {S2R(0, SR_TID_X), SHL_I(2, 0, 2), IADD_C_CC(4, 2, CS_SSBO_DESC), IADD_C_X(5, CS_SSBO_DESC + 4u),
                           IADD_C_CC(6, 2, CS_SSBO_DESC + 16u), IADD_C_X(7, CS_SSBO_DESC + 20u),
                           LDG_E32(8, 4), STG_E32(8, 6), EXIT()};
  write_program(COMPUTE_CODE, no_sph, code, sizeof(code) / sizeof(code[0]));
  const uint32_t desc_in[3] = {(uint32_t)VERTICES, (uint32_t)(VERTICES >> 32), 0x100u};
  const uint32_t desc_out[3] = {(uint32_t)GPU_CS_OUT, (uint32_t)(GPU_CS_OUT >> 32), 0x100u};
  memcpy(g_gpu + (CBUF - GPU_BASE) + CS_SSBO_DESC, desc_in, sizeof(desc_in));
  memcpy(g_gpu + (CBUF - GPU_BASE) + CS_SSBO_DESC + 16u, desc_out, sizeof(desc_out));
  uint32_t qmd[COMPUTE_QMD_WORDS];
  memset(qmd, 0, sizeof(qmd));
  qmd_set(qmd, 256, 32, COMPUTE_CODE + SM_SPH_BYTES);
  qmd_set(qmd, 384, 32, 1);
  qmd_set(qmd, 416, 16, 1);
  qmd_set(qmd, 432, 16, 1);
  qmd_set(qmd, 592, 16, 64);
  qmd_set(qmd, 608, 16, 1);
  qmd_set(qmd, 624, 16, 1);
  qmd_set(qmd, 640 + 0, 1, 1); /* constant buffer 0 */
  qmd_set(qmd, 928, 32, (uint32_t)CBUF);
  qmd_set(qmd, 975, 17, 0x400u);
  Compute_Launch launch;
  CHECK(compute_qmd_parse(qmd, &launch), "QMD parses");
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  cregs[COMPUTE_METHOD_PROGRAM_REGION] = (uint32_t)(PROGRAM_REGION >> 32);
  cregs[COMPUTE_METHOD_PROGRAM_REGION + 1u] = (uint32_t)PROGRAM_REGION;
  /* Texture handles elsewhere: the program's copy of c[0] ends where its
   * reads do, before the second descriptor's size - read from memory. */
  cregs[COMPUTE_METHOD_BINDLESS_TEXTURE] = 1;
  base_state(RT, false, PS_OFFSET);
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  const uint64_t before = r->gpu_stats.gpu_dispatches;
  for (uint32_t i = 0; i < 3u; i++) {
    raster3d_begin_submission(r);
    raster3d_compute(r, &launch, cregs, &k_mem);
  }
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(r->gpu_stats.gpu_dispatches - before == 1u, "two dispatches profile on the CPU, the third runs on the GPU (%llu)",
        (unsigned long long)(r->gpu_stats.gpu_dispatches - before));
  CHECK(seen.compute_shader && seen.computes == 1u, "a compute shader and one COMPUTE record (%u)", seen.computes);
  CHECK(seen.buffer_creates == 1u && seen.buffer_writes >= 2u, "a mirror of both buffers, near each other, uploaded (%u created, %u writes)",
        seen.buffer_creates, seen.buffer_writes);
  /* The copy the CPU runs made is in guest memory; the GPU's is in the mirror. */
  CHECK(!memcmp(g_gpu + (GPU_CS_OUT - GPU_BASE), g_gpu + (VERTICES - GPU_BASE), 3u * 32u), "the CPU runs copied");
  /* A pulled draw from the written buffer binds its mirror. */
  r->cpu_vertices = false;
  r->no_vertex_pull = false;
  base_state(RT, false, PS_OFFSET);
  g_regs[0x701] = (uint32_t)(GPU_CS_OUT >> 32);
  g_regs[0x702] = (uint32_t)GPU_CS_OUT;
  const uint64_t resident_before = r->gpu_stats.resident_streams;
  raster3d_begin_submission(r);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(r->gpu_stats.resident_streams > resident_before && seen.resident_binding != 0u,
        "the pulled stream reads the mirror (binding buffer %u)", seen.resident_binding);
  const uint32_t mirror = seen.resident_binding;
  uint32_t vsi[WGSL_VSI_WORDS];
  memcpy(vsi, g_seen_data + 4u * WGSL_DRAW_VS_INPUTS, sizeof(vsi));
  CHECK((vsi[1] & WGSL_VSI_RESIDENT) && vsi[0] == GPU_CS_OUT % GPU_MIRROR_CHUNK_BYTES, "input 0 is resident at its place in the mirror (0x%x, %u)", vsi[1], vsi[0]);
  /* Instances read it from there too, also those past the dispatch's. */
  g_regs[REG_STREAM_INSTANCED_TEST] = 1u;
  g_regs[0x703] = 1u;
  for (uint32_t past = 0; past < 2u; past++) {
    const uint64_t at = GPU_CS_OUT + (past ? GPU_MIRROR_PAGE_BYTES - g_vertex_stride : 0u);
    g_regs[0x702] = (uint32_t)at;
    Raster3d_Draw two;
    memset(&two, 0, sizeof(two));
    two.kind = RASTER_DRAW_ARRAYS;
    two.topology = 4;
    two.count = 3;
    two.instances = 2;
    memset(&seen, 0, sizeof(seen));
    raster3d_draw(r, g_regs, &g_bindings, &k_mem, &two);
    gpu_stream_publish(&stream);
    stream_drain(&seen);
    CHECK(seen.count == 1u && (seen.last.flags >> GPU_DRAW_INSTANCES_SHIFT) == 1u,
          "%s: %u records", past ? "elements partly the dispatch's" : "elements all the dispatch's", seen.count);
  }
  g_regs[REG_STREAM_INSTANCED_TEST] = 0u;
  g_regs[0x703] = 0u;
  /* The guest writes beside the vertices, then over them, with no dispatch
   * after: what it wrote is in the mirror before the draw, which reads
   * vertices that are all the guest's from guest memory again. */
  g_regs[0x702] = (uint32_t)GPU_CS_OUT;
  for (uint32_t over = 0; over < 2u; over++) {
    const uint64_t word = GPU_CS_OUT + (over ? 0u : GPU_MIRROR_PAGE_BYTES / 2u);
    uint32_t value = 0;
    memcpy(&value, g_gpu + (word - GPU_BASE), sizeof(value));
    put32(word, value ^ 1u);
    memset(&seen, 0, sizeof(seen));
    raster3d_begin_submission(r);
    draw_arrays(r, 4, 3);
    raster3d_flush(r, &k_mem);
    gpu_stream_publish(&stream);
    stream_drain(&seen);
    CHECK(mirror && seen.count == 1u && (seen.resident_binding == mirror) == !over && g_seen_buffer_write.id == mirror &&
              g_seen_buffer_write.bytes < GPU_MIRROR_PAGE_BYTES,
          "the guest wrote %s a dispatch's vertices: %u bytes to buffer %x, read from %x (the mirror: %x)", over ? "over" : "beside",
          g_seen_buffer_write.bytes, g_seen_buffer_write.id, seen.resident_binding, mirror);
  }
  /* Many other programs later, the profiled one still runs on the GPU: a
   * forgotten profile ran it on the CPU again, against the guest copy of
   * what dispatches wrote on the GPU. */
  for (uint32_t i = 0; i < GPU_CS_OTHER_PROGRAMS; i++) {
    /* Each its own program: the copy with R9 = i (unused) before EXIT. */
    const uint32_t at = GPU_CS_OTHER_CODE + i * GPU_CS_OTHER_STRIDE;
    const uint64_t other_code[] = {S2R(0, SR_TID_X), SHL_I(2, 0, 2), IADD_C_CC(4, 2, CS_SSBO_DESC), IADD_C_X(5, CS_SSBO_DESC + 4u),
                                   IADD_C_CC(6, 2, CS_SSBO_DESC + 16u), IADD_C_X(7, CS_SSBO_DESC + 20u),
                                   LDG_E32(8, 4), STG_E32(8, 6), MOV32I(9, i), EXIT()};
    write_program(at, no_sph, other_code, sizeof(other_code) / sizeof(other_code[0]));
    qmd[QMD_PROGRAM_OFFSET_BIT / 32u] = 0; /* qmd_set only sets bits */
    qmd_set(qmd, QMD_PROGRAM_OFFSET_BIT, 32, at + SM_SPH_BYTES);
    Compute_Launch other;
    CHECK(compute_qmd_parse(qmd, &other), "QMD parses");
    raster3d_begin_submission(r);
    raster3d_compute(r, &other, cregs, &k_mem);
    if (i % GPU_CS_DRAIN_EVERY == 0u) {
      gpu_stream_publish(&stream);
      stream_drain(&seen);
    }
  }
  const uint64_t dispatches_before = r->gpu_stats.gpu_dispatches;
  raster3d_begin_submission(r);
  raster3d_compute(r, &launch, cregs, &k_mem);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(r->gpu_stats.gpu_dispatches - dispatches_before == 1u,
        "after %u other programs the first still runs on the GPU (%llu GPU dispatches)", GPU_CS_OTHER_PROGRAMS,
        (unsigned long long)(r->gpu_stats.gpu_dispatches - dispatches_before));
  raster3d_set_gpu(r, NULL);
}

/* A program that stores to a volume (Kirby and the Forgotten Land lights its
 * fog that way): on the GPU it stores into the texture a draw then samples,
 * and each slice is a render target that takes its layer - read back, or
 * given what the guest wrote there, as any other. */
#define VOLUME_WIDTH 64u
#define VOLUME_HEIGHT 32u
#define VOLUME_DEPTH 4u /* two slabs, two slices to a block */
#define VOLUME_DEEP 32u
#define VOLUME_OTHER_CODE GPU_CS_OTHER_CODE /* used again after this test */
#define VOLUME_BYTES (VOLUME_WIDTH * VOLUME_HEIGHT * VOLUME_DEPTH * 4u)
#define VOLUME_HANDLE_WORD 0x1f0u /* c[0]: the image's handle */
#define VOLUME_TIC 1u
#define VOLUME_SURED_TOP 0xeb50ull
#define SUST_BOUND (1ull << 51)
#define SUST_3D (5ull << 33)
static void volume_header(uint32_t width, uint32_t height, uint32_t depth) {
  uint32_t tic[8];
  memset(tic, 0, sizeof(tic));
  tic[0] = 0x08u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) | (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
  tic[1] = (uint32_t)RT_BL & ~0x1ffu;
  tic[2] = (uint32_t)(RT_BL >> 32) | (3u << 21); /* header version: block linear */
  tic[3] = (1u << 3) | (1u << 6);                 /* blocks of 2 GOBs by 2 */
  tic[4] = (width - 1u) | (2u << 23);             /* 3D */
  tic[5] = (height - 1u) | ((depth - 1u) << 16) | (1u << 31);
  memcpy(g_gpu + (TIC_POOL - GPU_BASE) + VOLUME_TIC * sizeof(tic), tic, sizeof(tic));
}

/* The volume's texels that are not (0xff, 0, 0x80, 0xff), as guest memory has them. */
static uint32_t volume_wrong(void) {
  uint32_t wrong = 0;
  const uint64_t slab = block_linear_size(VOLUME_WIDTH * 4u, VOLUME_HEIGHT, 1) << 1;
  for (uint32_t z = 0; z < VOLUME_DEPTH; z++)
    for (uint32_t y = 0; y < VOLUME_HEIGHT; y++)
      for (uint32_t x = 0; x < VOLUME_WIDTH; x++) {
        static const uint8_t want[4] = {0xff, 0, 0x80, 0xff};
        const uint64_t at = (z >> 1) * slab + (z & 1u) * (BLOCK_LINEAR_GOB_BYTES << 1) +
                            block_linear_offset_d(x * 4u, y, VOLUME_WIDTH * 4u, 1, 1);
        wrong += memcmp(g_gpu + (RT_BL - GPU_BASE) + at, want, sizeof(want)) != 0;
      }
  return wrong;
}

static void test_gpu_compute_volume(Raster3d *r) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  const uint64_t code[] = {S2R(4, SR_TID_X), S2R(5, SR_CTAID_X + 1u), S2R(6, SR_CTAID_X + 2u), MOV32I(0, 0x3f800000u), MOV32I(1, 0),
                           MOV32I(2, 0x3f008081u) /* 128 / 255 */, MOV32I(3, 0x3f800000u),
                           (SUST_TOP << 48) | GUARD | SUST_BOUND | SUST_3D | ((uint64_t)(VOLUME_HANDLE_WORD / 4u) << 36) |
                               ((uint64_t)SURFACE_RGBA << 20) | (4ull << 8),
                           EXIT()};
  write_program(COMPUTE_CODE, no_sph, code, sizeof(code) / sizeof(code[0]));
  static uint8_t kept[2][0x400]; /* the headers and constants of the tests after this one */
  memcpy(kept[0], g_gpu + (TIC_POOL - GPU_BASE), sizeof(kept[0]));
  memcpy(kept[1], g_gpu + (CBUF - GPU_BASE), sizeof(kept[1]));
  const uint32_t handle = VOLUME_TIC;
  memcpy(g_gpu + (CBUF - GPU_BASE) + VOLUME_HANDLE_WORD, &handle, sizeof(handle));
  volume_header(VOLUME_WIDTH, VOLUME_HEIGHT, VOLUME_DEPTH);
  Compute_Launch launch;
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  compute_launch(&launch, 1u, 0, cregs);
  cregs[COMPUTE_METHOD_BINDLESS_TEXTURE] = 0; /* handles in c[0] */
  launch.cbuf_valid = 1u;
  launch.cbuf_address[0] = CBUF;
  launch.cbuf_size[0] = 0x400u;
  launch.grid[1] = VOLUME_HEIGHT;
  launch.grid[2] = VOLUME_DEPTH;
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  uint64_t before = r->gpu_stats.gpu_dispatches;
  g_seen_stores = 0;
  uint32_t slices[VOLUME_DEPTH], id = 0;
  for (uint32_t pass = 0; pass < 4u; pass++) {
    /* (Or it would only rewrite what is there, and is left out: the memo.) */
    if (pass < 3u) memset(g_gpu + (RT_BL - GPU_BASE), 0x11, VOLUME_BYTES);
    memset(&seen, 0, sizeof(seen));
    raster3d_begin_submission(r);
    raster3d_compute(r, &launch, cregs, &k_mem);
    gpu_stream_publish(&stream);
    stream_drain(&seen);
    if (pass < 2u) {
      CHECK(seen.computes == 0u && volume_wrong() == 0u, "pass %u: on the CPU, into guest memory (%u wrong)", pass, volume_wrong());
      continue;
    }
    CHECK(seen.computes == 1u && g_seen_stores == pass - 1u && g_seen_store_count == VOLUME_DEPTH && g_seen_store_id,
          "pass %u: %u dispatches, %u images, %u slices", pass, seen.computes, g_seen_stores, g_seen_store_count);
    if (pass == 2u) {
      CHECK(seen.compute_shader && seen.copies == VOLUME_DEPTH && seen.copy_layers == (1u << VOLUME_DEPTH) - 1u,
            "its slices, uploaded, gathered into it first (%u copies)", seen.copies);
      memcpy(slices, g_seen_store, sizeof(slices));
      id = g_seen_store_id;
      for (uint32_t k = 0; k < VOLUME_DEPTH; k++)
        CHECK(slices[k] && slices[k] != id && (!k || slices[k] != slices[k - 1u]), "slice %u is a target of its own (%u)", k, slices[k]);
    } else {
      CHECK(id == g_seen_store_id && !memcmp(slices, g_seen_store, sizeof(slices)) && !seen.copies && !seen.texture_writes,
            "again: the same textures, nothing copied or uploaded (%u, %u)", seen.copies, seen.texture_writes);
    }
  }
  CHECK(r->gpu_stats.gpu_dispatches - before == 2u, "two of four dispatches on the GPU");
  /* The guest writes a row of slice 2: it is there before the next dispatch. */
  const uint64_t slab = block_linear_size(VOLUME_WIDTH * 4u, VOLUME_HEIGHT, 1) << 1;
  raster3d_sync_range(r, &k_mem, RT_BL + slab, 64u, true);
  memset(&seen, 0, sizeof(seen));
  raster3d_begin_submission(r);
  raster3d_compute(r, &launch, cregs, &k_mem);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(seen.computes == 1u && seen.texture_writes == 1u && seen.last_write.id == slices[2] && seen.copies == 1u && seen.last_copy.dst_layer == 2u,
        "a slice the guest wrote is uploaded and gathered again, alone (%u writes, %u copies)", seen.texture_writes, seen.copies);
  /* A draw samples the texture the dispatch stored into. */
  g_gpu_textured = true;
  g_tic_rt_bl_width = VOLUME_WIDTH;
  g_tic_rt_bl_height = VOLUME_HEIGHT;
  g_tic_rt_bl_depth = VOLUME_DEPTH;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1u && seen.sampled_id == id && seen.copies == 0u, "a draw samples what was stored (texture %u, stored into %u, %u copies)",
        seen.sampled_id, id, seen.copies);
  g_gpu_textured = false;
  g_tic_rt_bl_width = 0;
  g_tic_rt_bl_height = RT_SIZE;
  g_tic_rt_bl_depth = 0;
  /* A deep one, on the GPU: whoever reads its bytes gets every slice. */
  raster3d_set_gpu(r, NULL);
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
  const uint32_t features = GPU_CONSUMER_READBACK;
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, &stream);
  volume_header(VOLUME_WIDTH, VOLUME_HEIGHT, VOLUME_DEEP);
  before = r->gpu_stats.gpu_dispatches;
  g_readbacks = 0;
  raster3d_begin_submission(r);
  raster3d_compute(r, &launch, cregs, &k_mem);
  raster3d_gpu_read_back(r, &k_mem, RT_BL, VOLUME_BYTES / VOLUME_DEPTH * VOLUME_DEEP);
  uint32_t read = 0;
  for (uint32_t i = 0; i < r->gpu_surface_end; i++) {
    const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    read += s->in_use && s->image_reduced && s->width == VOLUME_WIDTH && s->height == VOLUME_HEIGHT && s->read_back == s->written;
  }
  CHECK(r->gpu_stats.gpu_dispatches == before + 1u && read == VOLUME_DEEP && g_readbacks >= VOLUME_DEEP, "%u of %u slices read back", read,
        VOLUME_DEEP);
  /* On the CPU: a small image, one level of a chain (its smaller levels
   * would stay behind), and one whose slices do not fit the staging buffer. */
  raster3d_set_gpu(r, NULL);
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  before = r->gpu_stats.gpu_dispatches;
  const uint64_t tic_word3 = TIC_POOL - GPU_BASE + VOLUME_TIC * 32u + 12u;
  for (uint32_t n = 0; n < 3u; n++) {
    volume_header(n == 0u ? 16u : n == 1u ? VOLUME_WIDTH : 1024u, n == 0u ? 16u : n == 1u ? VOLUME_HEIGHT : 1024u, n == 2u ? 32u : 2u);
    uint32_t word;
    memcpy(&word, g_gpu + tic_word3, sizeof(word));
    if (n == 1u) word |= 1u << 28; /* two levels, of which the view (word 7: 0) has the first */
    if (n == 2u) word = (4u << 3) | (5u << 6); /* blocks of 16 GOBs by 32 */
    memcpy(g_gpu + tic_word3, &word, sizeof(word));
    launch.grid[1] = launch.grid[2] = 1; /* (one row: the image reaches past the test's memory) */
    raster3d_begin_submission(r);
    raster3d_compute(r, &launch, cregs, &k_mem);
    CHECK(r->gpu_stats.gpu_dispatches == before, "image %u is stored to on the CPU", n);
  }
  launch.grid[1] = VOLUME_HEIGHT;
  launch.grid[2] = VOLUME_DEPTH;
  /* Programs of two instructions on images: a second handle of the same
   * memory, a store of red alone after a whole one, a reduction beside the
   * store. None is the GPU's. */
  volume_header(VOLUME_WIDTH, VOLUME_HEIGHT, VOLUME_DEPTH);
  memcpy(g_gpu + (TIC_POOL - GPU_BASE) + (VOLUME_TIC + 1u) * 32u, g_gpu + (TIC_POOL - GPU_BASE) + VOLUME_TIC * 32u, 32u);
  const uint32_t second = VOLUME_TIC + 1u;
  memcpy(g_gpu + (CBUF - GPU_BASE) + VOLUME_HANDLE_WORD + 4u, &second, sizeof(second));
  const uint64_t store = code[7];
  const uint64_t beside[3] = {store + (1ull << 36), store & ~((uint64_t)(SURFACE_RGBA & ~1u) << 20),
                              SURFACE(VOLUME_SURED_TOP, 0, 4, 9, 2u << 4)};
  for (uint32_t n = 0; n < 3u; n++) {
    uint64_t both[sizeof(code) / sizeof(code[0]) + 1u];
    memcpy(both, code, sizeof(code));
    both[8] = beside[n];
    both[9] = code[8];
    write_program(VOLUME_OTHER_CODE + 0x800u * n, no_sph, both, sizeof(both) / sizeof(both[0]));
    launch.program_offset = VOLUME_OTHER_CODE + 0x800u * n + SM_SPH_BYTES;
    before = r->gpu_stats.gpu_dispatches;
    for (uint32_t pass = 0; pass < 4u; pass++) {
      memset(g_gpu + (RT_BL - GPU_BASE), 0x11, VOLUME_BYTES);
      raster3d_begin_submission(r);
      raster3d_compute(r, &launch, cregs, &k_mem);
    }
    CHECK(r->gpu_stats.gpu_dispatches == before, "program %u with two image instructions runs on the CPU", n);
  }
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  memcpy(g_gpu + (TIC_POOL - GPU_BASE), kept[0], sizeof(kept[0]));
  memcpy(g_gpu + (CBUF - GPU_BASE), kept[1], sizeof(kept[1]));
  raster3d_set_gpu(r, NULL);
}

/* What the first dispatches, on the CPU, tell of a program (each its own
 * code). Every program: storage buffer k is CS_BUFFER(k), a page each;
 * c[0][CS_COUNT] is what it has to do, and nothing (0) to begin with. */
#define CS_BUFFER(k) (GPU_CS_OUT + (k) * GPU_MIRROR_PAGE_BYTES)
#define CS_BUFFER_BYTES 0x100u
#define CS_COUNT 0x200u
#define CS_POINTER 0x280u /* an address in c[0] that is no storage buffer's */
#define CS_BUFFERS 7u     /* one more than there are windows */
#define CS_PROFILE_RUNS 2u
#define CS_IDLE_RUNS 32u /* raster3d.c COMPUTE_PROFILE_IDLE_RUNS */
#define CS_STORE_BUFFER(k) IADD_C_CC(6, 2, CS_SSBO_DESC + 16u * (k)), IADD_C_X(7, CS_SSBO_DESC + 16u * (k) + 4u)
static uint64_t if_p0(uint64_t code) { return code & ~(7ull << 16); }
static void cs_profile_begin(Compute_Launch *launch, uint32_t *cregs, uint32_t buffers) {
  uint32_t qmd[COMPUTE_QMD_WORDS];
  memset(qmd, 0, sizeof(qmd));
  qmd_set(qmd, QMD_PROGRAM_OFFSET_BIT, 32, COMPUTE_CODE + SM_SPH_BYTES);
  qmd_set(qmd, 384, 32, 1);
  qmd_set(qmd, 416, 16, 1);
  qmd_set(qmd, 432, 16, 1);
  qmd_set(qmd, 592, 16, 64);
  qmd_set(qmd, 608, 16, 1);
  qmd_set(qmd, 624, 16, 1);
  qmd_set(qmd, 640 + 0, 1, 1);
  qmd_set(qmd, 928, 32, (uint32_t)CBUF);
  qmd_set(qmd, 975, 17, 0x400u);
  CHECK(compute_qmd_parse(qmd, launch), "QMD parses");
  memset(cregs, 0, COMPUTE_REGISTER_WORDS * sizeof(cregs[0]));
  cregs[COMPUTE_METHOD_PROGRAM_REGION] = (uint32_t)(PROGRAM_REGION >> 32);
  cregs[COMPUTE_METHOD_PROGRAM_REGION + 1u] = (uint32_t)PROGRAM_REGION;
  cregs[COMPUTE_METHOD_BINDLESS_TEXTURE] = 1;
  memset(g_gpu + (CBUF - GPU_BASE), 0, 0x400u);
  for (uint32_t k = 0; k < CS_BUFFERS; k++) {
    if (!((buffers >> k) & 1u)) continue;
    const uint32_t desc[3] = {(uint32_t)CS_BUFFER(k), (uint32_t)(CS_BUFFER(k) >> 32), CS_BUFFER_BYTES};
    memcpy(g_gpu + (CBUF - GPU_BASE) + CS_SSBO_DESC + 16u * k, desc, sizeof(desc));
  }
}
/* `runs` dispatches; how many of them the GPU ran. */
static uint32_t cs_profile_run(Raster3d *r, const Compute_Launch *launch, const uint32_t *cregs, uint32_t runs, Seen_Draw *seen) {
  const uint64_t before = r->gpu_stats.gpu_dispatches;
  for (uint32_t i = 0; i < runs; i++) {
    raster3d_begin_submission(r);
    raster3d_compute(r, launch, cregs, &k_mem);
    gpu_stream_publish(r->gpu);
    stream_drain(seen);
  }
  return (uint32_t)(r->gpu_stats.gpu_dispatches - before);
}
static bool cs_buffer_on_gpu(uint32_t k) {
  uint32_t writer;
  return gpu_mirror_owned(CS_BUFFER(k), CS_BUFFER_BYTES, &writer);
}
static void test_gpu_compute_profile(Raster3d *r) {
  static Gpu_Stream stream;
  static uint8_t saved[GPU_BYTES];
  memcpy(saved, g_gpu, sizeof(saved));
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  const bool no_memo = r->no_compute_memo;
  r->no_compute_memo = true; /* else the same dispatch again does nothing */
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  Compute_Launch launch;
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  const uint64_t start[] = {S2R(0, SR_TID_X), SHL_I(2, 0, 2), MOV_C0(9, CS_COUNT), ISETP_NE_P0(9, (uint32_t)RZ)};
#define CS_PROGRAM(...)                                                                \
  do {                                                                                 \
    const uint64_t rest_[] = {__VA_ARGS__, EXIT()};                                    \
    uint64_t code_[32];                                                                \
    memcpy(code_, start, sizeof(start));                                               \
    memcpy((uint8_t *)code_ + sizeof(start), rest_, sizeof(rest_));                    \
    write_program(COMPUTE_CODE, no_sph, code_, (sizeof(start) + sizeof(rest_)) / 8u);  \
  } while (0)
  /* A buffer past an unbound one, only written: it is a window too. */
  cs_profile_begin(&launch, cregs, 1u << 0 | 1u << 2);
  CS_PROGRAM(CS_STORE_BUFFER(0u), STG_E32(0, 6), CS_STORE_BUFFER(2u), STG_E32(0, 6), MOV32I(20, 1));
  uint32_t on_gpu = cs_profile_run(r, &launch, cregs, CS_PROFILE_RUNS + 1u, &seen);
  CHECK(on_gpu == 1u && cs_buffer_on_gpu(0) && cs_buffer_on_gpu(2) && !cs_buffer_on_gpu(1),
        "a buffer past an unbound one is written on the GPU (%u dispatches there)", on_gpu);
  /* A store no storage buffer holds would be lost there. */
  cs_profile_begin(&launch, cregs, 1u << 0);
  CS_PROGRAM(CS_STORE_BUFFER(0u), STG_E32(0, 6), MOV32I(8, (uint32_t)CS_BUFFER(3u)), IADD_R(8, 8, 2, false), STG(9, 8), MOV32I(20, 2));
  for (uint32_t i = 1; i <= CS_PROFILE_RUNS + 2u; i++) {
    put32(CBUF + CS_COUNT, i);
    on_gpu = cs_profile_run(r, &launch, cregs, 1u, &seen);
    uint32_t word = 0;
    memcpy(&word, g_gpu + (CS_BUFFER(3u) - GPU_BASE), sizeof(word));
    CHECK(!on_gpu && word == i, "a store outside the storage buffers stays on the CPU (dispatch %u: %x)", i, word);
  }
  /* ... unless its input is what a dispatch wrote there: from guest memory's
   * old copy all it writes would be wrong, not that store alone. */
  uint32_t offset;
  gpu_mirror_reset(&stream);
  cs_profile_begin(&launch, cregs, 1u << 0 | 1u << 1);
  CS_PROGRAM(IADD_C_CC(6, 2, CS_SSBO_DESC), IADD_C_X(7, CS_SSBO_DESC + 4u), LDG_E32(10, 6), CS_STORE_BUFFER(1u), STG_E32(10, 6),
             MOV32I(8, (uint32_t)CS_BUFFER(3u)), IADD_R(8, 8, 2, false), STG(9, 8), MOV32I(20, 9));
  on_gpu = cs_profile_run(r, &launch, cregs, CS_PROFILE_RUNS + 1u, &seen);
  CHECK(!on_gpu, "it stays on the CPU while its input is the guest's (%u dispatches on the GPU)", on_gpu);
  const uint32_t input = gpu_mirror_window(&stream, &k_mem, CS_BUFFER(0u), CS_BUFFER_BYTES, r->submission, &offset);
  gpu_mirror_take(&k_mem, &input, 1, CS_BUFFER(0u), CS_BUFFER_BYTES, 1u);
  on_gpu = cs_profile_run(r, &launch, cregs, 1u, &seen);
  CHECK(on_gpu == 1u && cs_buffer_on_gpu(1), "it follows its input to the GPU");
  /* A store to a buffer past the windows, though no run got to it. */
  gpu_mirror_reset(&stream);
  cs_profile_begin(&launch, cregs, 1u << 0 | 1u << 6);
  CS_PROGRAM(CS_STORE_BUFFER(0u), STG_E32(0, 6), CS_STORE_BUFFER(6u), if_p0(STG_E32(0, 6)), MOV32I(20, 10));
  on_gpu = cs_profile_run(r, &launch, cregs, CS_PROFILE_RUNS + 1u, &seen);
  CHECK(!on_gpu, "a store to a seventh storage buffer stays on the CPU (%u dispatches on the GPU)", on_gpu);
  /* Five buffers, one more than are traced; four of them not written yet. */
  cs_profile_begin(&launch, cregs, 0x1fu);
  CS_PROGRAM(CS_STORE_BUFFER(0u), STG_E32(0, 6), CS_STORE_BUFFER(1u), if_p0(STG_E32(0, 6)), CS_STORE_BUFFER(2u), if_p0(STG_E32(0, 6)),
             CS_STORE_BUFFER(3u), if_p0(STG_E32(0, 6)), CS_STORE_BUFFER(4u), if_p0(STG_E32(0, 6)), MOV32I(20, 11));
  on_gpu = cs_profile_run(r, &launch, cregs, CS_PROFILE_RUNS + 1u, &seen);
  CHECK(on_gpu == 1u && cs_buffer_on_gpu(1) && cs_buffer_on_gpu(4), "the fifth buffer stored to counts as written (%u dispatches on the GPU)",
        on_gpu);
  /* Nothing to do in the first runs: they do not count. */
  gpu_mirror_reset(&stream);
  cs_profile_begin(&launch, cregs, 1u << 0 | 1u << 1);
  CS_PROGRAM(CS_STORE_BUFFER(1u), if_p0(STG_E32(0, 6)), MOV32I(20, 3));
  on_gpu = cs_profile_run(r, &launch, cregs, CS_PROFILE_RUNS + 2u, &seen);
  put32(CBUF + CS_COUNT, 1u);
  on_gpu += cs_profile_run(r, &launch, cregs, CS_PROFILE_RUNS, &seen);
  CHECK(!on_gpu, "runs that write nothing tell nothing (%u dispatches on the GPU)", on_gpu);
  on_gpu = cs_profile_run(r, &launch, cregs, 1u, &seen);
  CHECK(on_gpu == 1u && cs_buffer_on_gpu(1) && !cs_buffer_on_gpu(0), "two that wrote do");
  /* It never has: it goes to the GPU in the end, where the buffers its
   * stores name, or any if one names none (its address a constant, or a
   * pointer from elsewhere), count as written. */
  for (uint32_t kind = 0; kind < 3u; kind++) {
    const bool traced = kind == 0u;
    gpu_mirror_reset(&stream);
    cs_profile_begin(&launch, cregs, 1u << 0 | 1u << 1);
    if (traced) CS_PROGRAM(CS_STORE_BUFFER(1u), if_p0(STG_E32(0, 6)), MOV32I(20, 4));
    else if (kind == 1u) CS_PROGRAM(MOV32I(8, (uint32_t)CS_BUFFER(1u)), if_p0(STG(0, 8)), MOV32I(20, 5));
    else CS_PROGRAM(IADD_C_CC(6, 2, CS_POINTER), IADD_C_X(7, CS_POINTER + 4u), if_p0(STG_E32(0, 6)), MOV32I(20, 12));
    on_gpu = cs_profile_run(r, &launch, cregs, CS_IDLE_RUNS + CS_PROFILE_RUNS, &seen);
    CHECK(on_gpu == 1u && cs_buffer_on_gpu(1) && cs_buffer_on_gpu(0) == !traced,
          "a program that never writes moves to the GPU in the end (%u dispatches there, its store %s)", on_gpu,
          traced ? "traced" : "untraced");
  }
  /* One buffer written each time, the other when there is something to do. */
  gpu_mirror_reset(&stream);
  cs_profile_begin(&launch, cregs, 1u << 0 | 1u << 1);
  CS_PROGRAM(CS_STORE_BUFFER(0u), STG_E32(0, 6), CS_STORE_BUFFER(1u), if_p0(STG_E32(0, 6)), MOV32I(20, 6));
  on_gpu = cs_profile_run(r, &launch, cregs, CS_PROFILE_RUNS + 1u, &seen);
  CHECK(on_gpu == 1u && cs_buffer_on_gpu(0) && cs_buffer_on_gpu(1), "a buffer its stores name counts as written (%u dispatches on the GPU)", on_gpu);
  /* Idle on the old copy of what another dispatch wrote: it does not wait. */
  gpu_mirror_reset(&stream);
  CS_PROGRAM(CS_STORE_BUFFER(1u), if_p0(STG_E32(0, 6)), MOV32I(20, 7));
  const uint32_t id = gpu_mirror_window(&stream, &k_mem, CS_BUFFER(0u), CS_BUFFER_BYTES, r->submission, &offset);
  gpu_mirror_take(&k_mem, &id, 1, CS_BUFFER(0u), CS_BUFFER_BYTES, 1u);
  on_gpu = cs_profile_run(r, &launch, cregs, CS_PROFILE_RUNS + 1u, &seen);
  CHECK(on_gpu == 1u && cs_buffer_on_gpu(1), "a program that reads a dispatch's output moves after two runs (%u dispatches on the GPU)", on_gpu);
  /* What a CPU run writes here and there leaves the dispatch's bytes between. */
  gpu_mirror_reset(&stream);
  CS_PROGRAM(MOV32I(8, (uint32_t)CS_BUFFER(0u)), STG(0, 8), MOV32I(8, (uint32_t)CS_BUFFER(0u) + 0x800u), STG(0, 8), MOV32I(20, 8));
  const uint32_t page = gpu_mirror_window(&stream, &k_mem, CS_BUFFER(0u), GPU_MIRROR_PAGE_BYTES, r->submission, &offset);
  gpu_mirror_take(&k_mem, &page, 1, CS_BUFFER(0u), GPU_MIRROR_PAGE_BYTES, 1u);
  (void)cs_profile_run(r, &launch, cregs, 1u, &seen);
  uint32_t writer;
  CHECK(!gpu_mirror_owned(CS_BUFFER(0u), 4u, &writer) && !gpu_mirror_owned(CS_BUFFER(0u) + 0x800u, 4u, &writer) &&
            gpu_mirror_owned(CS_BUFFER(0u) + 0x400u, 4u, &writer),
        "between a CPU run's stores the page is still the dispatch's");
#undef CS_PROGRAM
  r->no_compute_memo = no_memo;
  raster3d_set_gpu(r, NULL);
  memcpy(g_gpu, saved, sizeof(saved));
}

/* What of the GPU's buffers outlives what. A save state's load goes on with
 * the same stream, whose consumer is told to drop the mirrors (each load
 * left hundreds of MB behind). A closed game's profiles are forgotten: the
 * next one, or the same one again, may have another program there. */
static void test_gpu_buffers_let_go(Raster3d *r) {
  static Gpu_Stream stream, other;
  static uint8_t saved[GPU_BYTES];
  memcpy(saved, g_gpu, sizeof(saved));
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  const bool no_memo = r->no_compute_memo;
  r->no_compute_memo = true;
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  Compute_Launch launch;
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  cs_profile_begin(&launch, cregs, 1u << 0);
  const uint64_t code[] = {S2R(0, SR_TID_X), SHL_I(2, 0, 2), CS_STORE_BUFFER(0u), STG_E32(0, 6), MOV32I(20, 0x1E7), EXIT()};
  write_program(COMPUTE_CODE, no_sph, code, sizeof(code) / sizeof(code[0]));
  CHECK(cs_profile_run(r, &launch, cregs, CS_PROFILE_RUNS + 1u, &seen) == 1u && cs_buffer_on_gpu(0), "the program runs on the GPU");
  const uint32_t held = seen.buffer_creates - seen.buffer_destroys;
  CHECK(held >= 1u, "with a mirror (%u buffers)", held);

  raster3d_set_gpu(r, &stream);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(seen.buffer_creates == seen.buffer_destroys, "a state's load drops the mirrors (%u made, %u dropped)", seen.buffer_creates,
        seen.buffer_destroys);
  CHECK(cs_profile_run(r, &launch, cregs, 1u, &seen) == 1u, "and keeps what is known of the program");
  raster3d_process_ended(r);
  stream_drain(&seen);
  CHECK(seen.buffer_creates == seen.buffer_destroys, "a closed game leaves no buffer (%u made, %u dropped)", seen.buffer_creates,
        seen.buffer_destroys);
  CHECK(cs_profile_run(r, &launch, cregs, 1u, &seen) == 0u, "and the next one's programs start on the CPU");

  /* Another stream's consumer knows none of them. */
  (void)cs_profile_run(r, &launch, cregs, CS_PROFILE_RUNS, &seen);
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&other, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &other);
  raster3d_process_ended(r);
  stream_drain(&seen);
  CHECK(!seen.buffer_destroys, "nothing is dropped of what it never made (%u)", seen.buffer_destroys);
  r->no_compute_memo = no_memo;
  raster3d_set_gpu(r, NULL);
  memcpy(g_gpu, saved, sizeof(saved));
}

/* A dispatch whose image's handle is a constant past every other one it
 * reads: skipped when nothing changed, but not when that word did. */
static void test_compute_memo_bound_handle(Raster3d *r) {
  static uint8_t saved[GPU_BYTES];
  memcpy(saved, g_gpu, sizeof(saved));
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  const uint64_t image = SURFACE(SUST_TOP | SURFACE_RAW, 2, 4, 0, SURFACE_B32) | SUST_BOUND;
  const uint64_t store = (image & ~(0x1fffull << 36)) | ((uint64_t)(VOLUME_HANDLE_WORD / 4u) << 36);
  for (uint32_t reads = 0; reads < 2u; reads++) { /* the second program reads c[0][0] as well */
    const uint64_t code[] = {S2R(4, SR_TID_X), S2R(5, SR_CTAID_X), MOV32I(2, STORED_WORD),
                             reads ? LDC(3, (uint32_t)RZ, 0, 0) : MOV32I(3, 0), store, EXIT()};
    write_program(COMPUTE_CODE, no_sph, code, sizeof(code) / sizeof(code[0]));
    Compute_Launch launch;
    static uint32_t cregs[COMPUTE_REGISTER_WORDS];
    compute_launch(&launch, IMAGE_HEIGHT, 0, cregs);
    cregs[COMPUTE_METHOD_BINDLESS_TEXTURE] = 0;
    launch.cbuf_valid = 1u;
    launch.cbuf_address[0] = CBUF;
    launch.cbuf_size[0] = 0x400u;
    image_header(1, IMAGE_A);
    image_header(2, IMAGE_B);
    put32(IMAGE_A, 0u);
    put32(IMAGE_B, 0u);
    const uint64_t hits = r->stats.compute_memo_hits;
    for (uint32_t i = 0; i < 3u; i++) { /* the first image, again, the second */
      put32(CBUF + VOLUME_HANDLE_WORD, i < 2u ? 1u : 2u);
      raster3d_begin_submission(r);
      raster3d_compute(r, &launch, cregs, &k_mem);
      if (i == 1u) CHECK(r->stats.compute_memo_hits == hits + 1u, "program %u: the same dispatch again is skipped", reads);
    }
    CHECK(image_word(IMAGE_A, 0, 0) == STORED_WORD, "program %u: the first image is filled (%x)", reads, image_word(IMAGE_A, 0, 0));
    CHECK(r->stats.compute_memo_hits == hits + 1u && image_word(IMAGE_B, 0, 0) == STORED_WORD,
          "program %u: the image another handle names is filled (%x)", reads, image_word(IMAGE_B, 0, 0));
  }
  memcpy(g_gpu, saved, sizeof(saved));
}

/* The memo of a dispatch that stores to an image: skipped when nothing
 * changed, but not when its handle names another image; and in GPU mode what
 * the GPU drew, or a dispatch wrote, over its output since is replaced. */
static void test_compute_memo_shows(Raster3d *r) {
  static uint8_t saved[GPU_BYTES];
  memcpy(saved, g_gpu, sizeof(saved));
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  const uint64_t code[] = {S2R(4, SR_TID_X), S2R(5, SR_CTAID_X), MOV32I(2, STORED_WORD), MOV32I(20, 1), MOV32I(21, 1),
                           SURFACE(SUST_TOP | SURFACE_RAW, 2, 4, 20, SURFACE_B32), EXIT()};
  write_program(COMPUTE_CODE, no_sph, code, sizeof(code) / sizeof(code[0]));
  Compute_Launch launch;
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  compute_launch(&launch, IMAGE_HEIGHT, 0, cregs);
  const uint64_t hits = r->stats.compute_memo_hits;
  image_header(1, IMAGE_A);
  for (uint32_t i = 0; i < 2u; i++) {
    raster3d_begin_submission(r);
    raster3d_compute(r, &launch, cregs, &k_mem);
  }
  CHECK(r->stats.compute_memo_hits == hits + 1u, "the same dispatch again is skipped");
  put32(IMAGE_B, 0u);
  image_header(1, IMAGE_B);
  raster3d_begin_submission(r);
  raster3d_compute(r, &launch, cregs, &k_mem);
  CHECK(r->stats.compute_memo_hits == hits + 1u && image_word(IMAGE_B, 0, 0) == STORED_WORD,
        "another image under the same handle is filled (%x)", image_word(IMAGE_B, 0, 0));
  /* Over a render target. */
  raster3d_set_gpu(r, &stream);
  image_header(1, RT);
  base_state(RT, false, PS_OFFSET);
  for (uint32_t i = 0; i < 3u; i++) {
    raster3d_begin_submission(r);
    raster3d_compute(r, &launch, cregs, &k_mem);
    memset(&seen, 0, sizeof(seen));
    draw_arrays(r, 4, 3);
    raster3d_flush(r, &k_mem);
    stream_drain(&seen);
    CHECK(r->stats.compute_memo_hits == hits + 1u + i && seen.texture_writes, "frame %u: the target starts from the dispatch's output (%u uploads)",
          i, seen.texture_writes);
  }
  /* Over what a dispatch wrote. */
  const uint64_t fill[] = {MOV32I(8, (uint32_t)GPU_CS_OUT), MOV32I(9, 0), STG(9, 8), EXIT()};
  write_program(COMPUTE_CODE, no_sph, fill, sizeof(fill) / sizeof(fill[0]));
  for (uint32_t i = 0; i < 2u; i++) {
    raster3d_begin_submission(r);
    uint32_t offset, writer;
    const uint32_t id = gpu_mirror_window(&stream, &k_mem, GPU_CS_OUT, GPU_MIRROR_PAGE_BYTES, r->submission, &offset);
    gpu_mirror_take(&k_mem, &id, 1, GPU_CS_OUT, GPU_MIRROR_PAGE_BYTES, 1u);
    raster3d_compute(r, &launch, cregs, &k_mem);
    stream_drain(&seen);
    CHECK(r->stats.compute_memo_hits == hits + 3u + i && !gpu_mirror_owned(GPU_CS_OUT, 4u, &writer), "frame %u: a counter is reset", i);
  }
  raster3d_set_gpu(r, NULL);
  memcpy(g_gpu, saved, sizeof(saved));
}

/* A program reading a uniform buffer by address (NVN's compiler, past the
 * eight a compute program binds): it runs on the GPU, the buffer's bytes go
 * with each dispatch. One that reads memory no descriptor names stays here. */
#define UBO_DESC_TEST 0x210u
#define UBO_BY_ADDRESS (GPU_BASE + 0x60000u)
#define UBO_BY_ADDRESS_BYTES 0x100u
#define UBO_READABLE_BYTES 0x80u /* of a buffer twice as long, at the end of memory */
#define UBO_TEST_DISPATCHES 4u
static void test_gpu_compute_uniforms(Raster3d *r) {
  static Gpu_Stream stream;
  static uint8_t saved[GPU_BYTES];
  memcpy(saved, g_gpu, sizeof(saved));
  Seen_Draw seen;
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  const uint32_t ubo = UBO_DESC_TEST + 16u * 6u;
  const uint32_t descs[][4] = {{ubo, (uint32_t)UBO_BY_ADDRESS, (uint32_t)(UBO_BY_ADDRESS >> 32), UBO_BY_ADDRESS_BYTES},
                               {UBO_DESC_TEST, (uint32_t)CBUF, (uint32_t)(CBUF >> 32), 0x400u}, /* bound: not sent again */
                               {CS_SSBO_DESC, (uint32_t)GPU_CS_OUT, (uint32_t)(GPU_CS_OUT >> 32), 0x100u}};
  memset(g_gpu + (CBUF - GPU_BASE), 0, 0x400u);
  for (uint32_t i = 0; i < 3u; i++) memcpy(g_gpu + (CBUF - GPU_BASE) + descs[i][0], &descs[i][1], 12u);
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  cregs[COMPUTE_METHOD_PROGRAM_REGION] = (uint32_t)(PROGRAM_REGION >> 32);
  cregs[COMPUTE_METHOD_PROGRAM_REGION + 1u] = (uint32_t)PROGRAM_REGION;
  cregs[COMPUTE_METHOD_BINDLESS_TEXTURE] = 1;
  for (uint32_t astray = 0; astray < 2u; astray++) {
    /* out[tid] = uniform[tid]; the second program reads past its buffer. */
    const uint64_t code[] = {S2R(0, SR_TID_X), SHL_I(2, 0, 2), IADD_C_CC(4, 2, ubo), IADD_C_X(5, ubo + 4u),
                             IADD_C_CC(6, 2, CS_SSBO_DESC), IADD_C_X(7, CS_SSBO_DESC + 4u),
                             LDG_E32(8, 4), STG_E32(8, 6), EXIT()};
    if (astray) put32(CBUF + ubo + 8u, UBO_BY_ADDRESS_BYTES / 2u);
    const uint32_t at = COMPUTE_CODE + astray * GPU_CS_OTHER_STRIDE;
    write_program(at, no_sph, code, sizeof(code) / sizeof(code[0]));
    uint32_t qmd[COMPUTE_QMD_WORDS];
    memset(qmd, 0, sizeof(qmd));
    qmd_set(qmd, QMD_PROGRAM_OFFSET_BIT, 32, at + SM_SPH_BYTES);
    qmd_set(qmd, 384, 32, 1);
    qmd_set(qmd, 416, 16, 1);
    qmd_set(qmd, 432, 16, 1);
    qmd_set(qmd, 592, 16, 64);
    qmd_set(qmd, 608, 16, 1);
    qmd_set(qmd, 624, 16, 1);
    qmd_set(qmd, 640 + 0, 1, 1);
    qmd_set(qmd, 928, 32, (uint32_t)CBUF);
    qmd_set(qmd, 975, 17, 0x400u);
    Compute_Launch launch;
    CHECK(compute_qmd_parse(qmd, &launch), "QMD parses");
    const uint64_t before = r->gpu_stats.gpu_dispatches;
    memset(&seen, 0, sizeof(seen));
    for (uint32_t i = 0; i < UBO_TEST_DISPATCHES; i++) {
      put32(UBO_BY_ADDRESS + 4u * 7u, 0x1000u + i); /* the guest updates it before each */
      raster3d_begin_submission(r);
      raster3d_compute(r, &launch, cregs, &k_mem);
      gpu_stream_publish(&stream);
      stream_drain(&seen);
    }
    const uint64_t on_gpu = r->gpu_stats.gpu_dispatches - before;
    if (astray) {
      CHECK(on_gpu == 0u && seen.computes == 0u, "reads past a uniform buffer: %llu dispatches on the GPU", (unsigned long long)on_gpu);
      continue;
    }
    CHECK(on_gpu == UBO_TEST_DISPATCHES - 2u && seen.computes == UBO_TEST_DISPATCHES - 2u,
          "a uniform buffer read by address: %llu dispatches on the GPU", (unsigned long long)on_gpu);
    uint32_t w[2u * WGSL_CS_WINDOW_WORDS], word = 0;
    memcpy(w, (const uint8_t *)g_seen_compute_data + 4u * WGSL_CS_UNIFORMS, sizeof(w));
    CHECK((w[0] | (uint64_t)w[1] << 32) == UBO_BY_ADDRESS && w[2] == UBO_BY_ADDRESS_BYTES && !w[4] && !w[6],
          "the buffer read by address alone goes along (%08x %08x %u, then %08x)", w[1], w[0], w[2], w[4]);
    memcpy(&word, (const uint8_t *)g_seen_compute_data + 4u * (w[3] + 7u), sizeof(word));
    CHECK(word == 0x1000u + UBO_TEST_DISPATCHES - 1u, "as the guest has it at the dispatch (%x)", word);
    /* Later dispatches bind other buffers there: one that is bound as a
     * constant buffer too, one that outruns readable memory (its start goes
     * along), and one inside the storage buffer (read there). */
    const uint64_t end = GPU_BASE + GPU_BYTES;
    const struct { uint64_t va; uint32_t bytes; bool sent; } later[] = {
        {CBUF, 0x400u, true}, {end - UBO_READABLE_BYTES, 2u * UBO_READABLE_BYTES, true}, {GPU_CS_OUT, 0x100u, false}};
    put32(end - UBO_READABLE_BYTES, 0x600du);
    for (uint32_t i = 0; i < sizeof(later) / sizeof(later[0]); i++) {
      put32(CBUF + ubo, (uint32_t)later[i].va);
      put32(CBUF + ubo + 4u, (uint32_t)(later[i].va >> 32));
      put32(CBUF + ubo + 8u, later[i].bytes);
      memset(&seen, 0, sizeof(seen));
      raster3d_begin_submission(r);
      raster3d_compute(r, &launch, cregs, &k_mem);
      gpu_stream_publish(&stream);
      stream_drain(&seen);
      memcpy(w, (const uint8_t *)g_seen_compute_data + 4u * WGSL_CS_UNIFORMS, sizeof(w));
      const uint64_t va = later[i].sent ? later[i].va : 0u;
      CHECK(seen.computes == 1u && (w[0] | (uint64_t)w[1] << 32) == va && w[2] == (later[i].sent ? later[i].bytes : 0u) && !w[4],
            "uniform buffer %u of the later ones: %08x%08x, %u bytes", i, w[1], w[0], w[2]);
      if (later[i].va + later[i].bytes <= end) continue;
      uint32_t first = 0, past = 1;
      memcpy(&first, (const uint8_t *)g_seen_compute_data + 4u * w[3], sizeof(first));
      memcpy(&past, (const uint8_t *)g_seen_compute_data + 4u * w[3] + UBO_READABLE_BYTES, sizeof(past));
      CHECK(first == 0x600du && !past, "a uniform buffer past readable memory: %x, then %x", first, past);
    }
    put32(CBUF + ubo, (uint32_t)UBO_BY_ADDRESS);
    put32(CBUF + ubo + 4u, (uint32_t)(UBO_BY_ADDRESS >> 32));
  }
  raster3d_set_gpu(r, NULL);
  memcpy(g_gpu, saved, sizeof(saved));
}

/* A dispatch that samples a cube map across its seams: the device's
 * sampler too. */
#define CUBE_DISPATCHES 4u
#define CUBE_DISPATCHES_ON_CPU 2u /* the first of them, which profile the program */
static void test_gpu_compute_cube(Raster3d *r) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  const uint64_t code[] = {MOV32I(4, 0x3f800000u), MOV32I(5, 0), MOV32I(6, 0), TEXS_CUBE(8, 10, 4, 6), S2R(0, SR_TID_X),
                           SHL_I(2, 0, 2), IADD_C_CC(12, 2, CS_SSBO_DESC + 16u), IADD_C_X(13, CS_SSBO_DESC + 20u),
                           STG_E32(8, 12), EXIT()};
  write_program(COMPUTE_CODE, no_sph, code, sizeof(code) / sizeof(code[0]));
  uint32_t qmd[COMPUTE_QMD_WORDS];
  memset(qmd, 0, sizeof(qmd));
  qmd_set(qmd, 256, 32, COMPUTE_CODE + SM_SPH_BYTES);
  qmd_set(qmd, 384, 32, 1);
  qmd_set(qmd, 416, 16, 1);
  qmd_set(qmd, 432, 16, 1);
  qmd_set(qmd, 592, 16, 64);
  qmd_set(qmd, 608, 16, 1);
  qmd_set(qmd, 624, 16, 1);
  qmd_set(qmd, 640 + 0, 1, 1); /* constant buffer 0: the texture handle, the output's descriptor */
  qmd_set(qmd, 928, 32, (uint32_t)CBUF);
  qmd_set(qmd, 975, 17, 0x400u);
  Compute_Launch launch;
  CHECK(compute_qmd_parse(qmd, &launch), "QMD parses");
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  cregs[COMPUTE_METHOD_PROGRAM_REGION] = (uint32_t)(PROGRAM_REGION >> 32);
  cregs[COMPUTE_METHOD_PROGRAM_REGION + 1u] = (uint32_t)PROGRAM_REGION;
  cregs[COMPUTE_METHOD_TEX_HEADER_POOL] = (uint32_t)(TIC_POOL >> 32);
  cregs[COMPUTE_METHOD_TEX_HEADER_POOL + 1u] = (uint32_t)TIC_POOL;
  cregs[COMPUTE_METHOD_TEX_SAMPLER_POOL] = (uint32_t)(TSC_POOL >> 32);
  cregs[COMPUTE_METHOD_TEX_SAMPLER_POOL + 1u] = (uint32_t)TSC_POOL;
  g_tic_rt_bl_width = g_tic_rt_bl_height = 16u;
  g_tic_rt_bl_cube_levels = 1u;
  for (uint32_t i = 0; i < CUBE_DISPATCHES; i++) {
    const uint32_t seams = i % 2u; /* by turns: the same dispatch again would do nothing */
    g_tsc_cube_interface = seams ? TEX_CUBE_CROSS_SEAM : TEX_CUBE_OVERRIDE_WRAP;
    texture_state();
    memset(&seen, 0, sizeof(seen));
    raster3d_begin_submission(r);
    raster3d_compute(r, &launch, cregs, &k_mem);
    gpu_stream_publish(&stream);
    stream_drain(&seen);
    if (i < CUBE_DISPATCHES_ON_CPU) continue;
    CHECK(seen.computes == 1u && seen.compute_texture_flags == (seams ? GPU_BIND_FILTERED | GPU_BIND_CUBE : 0u) &&
              seen.compute_samplers == seams,
          "a cube map in a dispatch, seams %u: %u dispatches, flags %x, %u samplers", seams, seen.computes,
          seen.compute_texture_flags, seen.compute_samplers);
  }
  g_tic_rt_bl_width = 0;
  g_tic_rt_bl_height = RT_SIZE;
  g_tic_rt_bl_cube_levels = 0;
  g_tsc_cube_interface = TEX_CUBE_USE_WRAP;
  raster3d_set_gpu(r, NULL);
}

/* GPU mode: a compute program run on the CPU that samples a GPU render
 * target reads it back first - its first run too - and sees what the GPU
 * drew, not the guest copy nor its own cached texture of it. (Tears of the
 * Kingdom's splash particles collide this way with a heightfield drawn
 * each frame, Breath of the Wild's with its terrain heights.)
 * The consumer answers with readback_consumer's pattern: texel (x, y) is
 * bytes x, y, 0x5a, 0x70 + the readback's number. */
#define CS_TEX_OUT (GPU_CS_OUT + 0x100u)
#define CS_TEX_X 5u
#define CS_TEX_Y 3u
#define UNORM8_MAX 255.0f
static uint32_t float_word(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  return u;
}
static uint64_t compute_over_target(Raster3d *r, Compute_Launch *launch, uint32_t *cregs) {
  g_gpu_rt_bl = true;
  g_gpu_rt_offset = READBACK_RT_OFFSET;
  (void)gpu_draw_once(r, FRONT_CW_REG); /* the target: RT_BL + READBACK_RT_OFFSET */
  const uint64_t target = RT_BL + READBACK_RT_OFFSET;
  g_tic_rt_bl_width = RT_SIZE;
  texture_state(); /* TIC 0 over RT_BL's target, moved to this one */
  g_tic_rt_bl_width = 0;
  put32(TIC_POOL + 4u, (uint32_t)target & ~0x1ffu);
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  /* One thread: out[0] = red, out[1] = alpha of texel (CS_TEX_X, CS_TEX_Y). */
  const uint64_t code[] = {MOV32I(0, float_word((CS_TEX_X + 0.5f) / (float)RT_SIZE)),
                           MOV32I(1, float_word((CS_TEX_Y + 0.5f) / (float)RT_SIZE)), TEXS_RGBA(4, 6, 0, 1),
                           MOV32I(8, (uint32_t)CS_TEX_OUT), STG(4, 8), MOV32I(9, (uint32_t)CS_TEX_OUT + 4u), STG(7, 9), EXIT()};
  write_program(COMPUTE_CODE, no_sph, code, sizeof(code) / sizeof(code[0]));
  uint32_t qmd[COMPUTE_QMD_WORDS];
  memset(qmd, 0, sizeof(qmd));
  qmd_set(qmd, 256, 32, COMPUTE_CODE + SM_SPH_BYTES);
  qmd_set(qmd, 384, 32, 1);
  qmd_set(qmd, 416, 16, 1);
  qmd_set(qmd, 432, 16, 1);
  qmd_set(qmd, 592, 16, 1);
  qmd_set(qmd, 608, 16, 1);
  qmd_set(qmd, 624, 16, 1);
  qmd_set(qmd, 640 + 0, 1, 1); /* constant buffer 0: the texture handle */
  qmd_set(qmd, 928, 32, (uint32_t)CBUF);
  qmd_set(qmd, 975, 17, 0x200u);
  CHECK(compute_qmd_parse(qmd, launch), "QMD parses");
  cregs[COMPUTE_METHOD_PROGRAM_REGION] = (uint32_t)(PROGRAM_REGION >> 32);
  cregs[COMPUTE_METHOD_PROGRAM_REGION + 1u] = (uint32_t)PROGRAM_REGION;
  cregs[COMPUTE_METHOD_TEX_HEADER_POOL] = (uint32_t)(TIC_POOL >> 32);
  cregs[COMPUTE_METHOD_TEX_HEADER_POOL + 1u] = (uint32_t)TIC_POOL;
  cregs[COMPUTE_METHOD_TEX_SAMPLER_POOL] = (uint32_t)(TSC_POOL >> 32);
  cregs[COMPUTE_METHOD_TEX_SAMPLER_POOL + 1u] = (uint32_t)TSC_POOL;
  cregs[COMPUTE_METHOD_BINDLESS_TEXTURE] = 0; /* handles in c[0] */
  return target;
}

static void test_gpu_compute_reads_back(Raster3d *r) {
  Compute_Launch launch;
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  const uint64_t target = compute_over_target(r, &launch, cregs);
  static Gpu_Stream stream;
  const uint32_t features = GPU_CONSUMER_READBACK;
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, &stream);
  g_readbacks = 0;
  raster3d_begin_submission(r);
  memset(g_gpu + (target - GPU_BASE), 0, RT_SIZE * RT_SIZE * 4u); /* the guest copy says nothing */
  raster3d_compute(r, &launch, cregs, &k_mem);
  float out[2];
  memcpy(out, g_gpu + (CS_TEX_OUT - GPU_BASE), sizeof(out));
  CHECK(g_readbacks == 1u, "the first CPU run reads the target back (%u readbacks)", g_readbacks);
  CHECK((uint32_t)(out[0] * UNORM8_MAX + 0.5f) == CS_TEX_X && (uint32_t)(out[1] * UNORM8_MAX + 0.5f) == 0x70u,
        "and samples what the GPU drew (red %.4f, alpha %.4f)", (double)out[0], (double)out[1]);
  raster3d_set_gpu(r, NULL);
  (void)gpu_draw_once(r, FRONT_CW_REG); /* drawn again on the GPU */
  memset(g_gpu + (target - GPU_BASE), 0, RT_SIZE * RT_SIZE * 4u); /* the guest copy says nothing */
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, &stream);
  const uint32_t readbacks_before = g_readbacks;
  raster3d_begin_submission(r);
  raster3d_compute(r, &launch, cregs, &k_mem);
  memcpy(out, g_gpu + (CS_TEX_OUT - GPU_BASE), sizeof(out));
  const uint32_t number = g_readbacks - 1u;
  CHECK(g_readbacks == readbacks_before + 1u, "the second CPU run reads the target back (%u readbacks)", g_readbacks - readbacks_before);
  CHECK((uint32_t)(out[0] * UNORM8_MAX + 0.5f) == CS_TEX_X && (uint32_t)(out[1] * UNORM8_MAX + 0.5f) == 0x70u + number,
        "and samples what the GPU drew (red %.4f, alpha %.4f)", (double)out[0], (double)out[1]);
  raster3d_set_gpu(r, NULL);
  put32(CBUF, 0x00000000u);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
}

/* The same with a consumer that answers without being waited for
 * (GPU_CONSUMER_READBACK_LATER): the first run waits for the target, later
 * ones sample the texels of the frame before while this frame's are on
 * their way. Alpha says which drawing a run sampled. */
static uint32_t g_lag_asks, g_lag_syncs, g_lag_waits;
static uint8_t g_lag_alpha; /* the next answer's texels */
static bool g_lag_hold;     /* of two asked for, only the first is answered; the other once this is off */
static Gpu_Rec_Readback g_lag_held;
static void lag_answer(const Gpu_Rec_Readback *rb) {
  uint8_t *dest = (uint8_t *)(uintptr_t)rb->dest;
  memset(dest + GPU_READBACK_PIXELS, g_lag_alpha, (size_t)rb->width * rb->height * rb->bytes_per_pixel);
  if (rb->flags & GPU_READBACK_LATER) memcpy(dest + GPU_READBACK_SEQUENCE, &rb->sequence, sizeof(rb->sequence));
  __atomic_store_n((uint32_t *)(void *)dest, GPU_READBACK_OK, __ATOMIC_RELEASE);
}
static void lag_consumer(Gpu_Stream *stream) {
  gpu_stream_publish(stream);
  Gpu_Stream_Record rec;
  while (gpu_stream_read(g_stream_header, &rec)) {
    Gpu_Rec_Readback rb;
    if (rec.type == GPU_REC_READBACK && rec.payload_bytes >= sizeof(rb)) {
      memcpy(&rb, rec.payload, sizeof(rb));
      const bool later = (rb.flags & GPU_READBACK_LATER) != 0;
      if (later) g_lag_asks++;
      else g_lag_syncs++;
      if (g_lag_hold && later && g_lag_asks == 2u) g_lag_held = rb;
      else lag_answer(&rb);
      if (!later)
        __atomic_store_n((int32_t *)(void *)(g_stream_header + GPU_STREAM_OFF_READBACK_SIGNAL), rb.sequence, __ATOMIC_RELEASE);
    }
    gpu_stream_consume(g_stream_header, &rec);
  }
}

static void lag_wait(void *user, volatile int32_t *word, int32_t expected) {
  (void)word;
  (void)expected;
  g_lag_waits++;
  lag_consumer((Gpu_Stream *)user);
}

/* Draws the target again (`draw`), runs the program: the alpha it sampled. */
static uint32_t lag_run(Raster3d *r, const Compute_Launch *launch, const uint32_t *cregs, bool draw) {
  if (draw) draw_arrays(r, 4, 3);
  raster3d_begin_submission(r);
  raster3d_compute(r, launch, cregs, &k_mem);
  float out[2];
  memcpy(out, g_gpu + (CS_TEX_OUT - GPU_BASE), sizeof(out));
  return (uint32_t)(out[1] * UNORM8_MAX + 0.5f);
}

static void test_gpu_compute_lag(Raster3d *r) {
  Compute_Launch launch;
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  const uint64_t target = compute_over_target(r, &launch, cregs);
  const bool gpu_compute_was_off = r->no_gpu_compute;
  r->no_gpu_compute = true; /* as a program that cannot run there */
  static Gpu_Stream stream;
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, lag_wait, &stream);
  const uint32_t features = GPU_CONSUMER_READBACK | GPU_CONSUMER_READBACK_LATER;
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, &stream);
  for (uint32_t k = 0; k < 4u; k++) raster3d_end_frame(r); /* whatever guest memory holds is old */
  g_lag_asks = g_lag_syncs = g_lag_waits = 0;

  g_lag_alpha = 0x21;
  uint32_t seen = lag_run(r, &launch, cregs, true);
  CHECK(seen == 0x21u && g_lag_syncs == 1u && g_lag_asks == 0u, "the first run waits for the target (0x%x, %u waited for, %u asked)",
        seen, g_lag_syncs, g_lag_asks);

  raster3d_end_frame(r);
  g_lag_waits = 0;
  g_lag_alpha = 0x22;
  seen = lag_run(r, &launch, cregs, true);
  CHECK(seen == 0x21u && g_lag_syncs == 1u && g_lag_waits == 0u,
        "the next frame's samples the frame before, waiting for nothing (0x%x, %u, %u)", seen, g_lag_syncs, g_lag_waits);
  (void)lag_run(r, &launch, cregs, false);
  lag_consumer(&stream);
  CHECK(g_lag_asks == 1u, "one drawing is asked for once (%u)", g_lag_asks);
  seen = lag_run(r, &launch, cregs, false);
  CHECK(seen == 0x22u && g_lag_waits == 0u, "an answer that is there is used at once (0x%x, %u waits)", seen, g_lag_waits);

  raster3d_end_frame(r);
  g_lag_alpha = 0x23;
  seen = lag_run(r, &launch, cregs, true); /* asked for, not answered yet */
  CHECK(seen == 0x22u && g_lag_waits == 0u, "and so on, frame by frame (0x%x, %u waits)", seen, g_lag_waits);
  raster3d_end_frame(r);
  seen = lag_run(r, &launch, cregs, false);
  CHECK(seen == 0x23u && g_lag_waits > 0u && g_lag_syncs == 1u, "a frame later its answer is waited for (0x%x, %u waits, %u)",
        seen, g_lag_waits, g_lag_syncs);

  for (uint32_t k = 0; k < 3u; k++) raster3d_end_frame(r); /* no run for a while */
  g_lag_alpha = 0x24;
  seen = lag_run(r, &launch, cregs, true);
  CHECK(seen == 0x24u && g_lag_syncs == 2u, "texels older than a frame are not used (0x%x, %u)", seen, g_lag_syncs);

  raster3d_end_frame(r);
  g_lag_alpha = 0x25;
  (void)lag_run(r, &launch, cregs, true);
  lag_consumer(&stream);
  const uint64_t dropped = r->gpu_stats.compute_dropped;
  memset(g_gpu + (target - GPU_BASE), 0x77, RT_SIZE * RT_SIZE * 4u); /* the guest reuses the memory */
  (void)lag_run(r, &launch, cregs, false);
  CHECK(r->gpu_stats.compute_dropped == dropped + 1u && g_gpu[target - GPU_BASE] == 0x77,
        "bytes the guest wrote meanwhile stay (0x%x)", g_gpu[target - GPU_BASE]);

  raster3d_end_frame(r);
  raster3d_end_frame(r);
  g_lag_alpha = 0x26;
  seen = lag_run(r, &launch, cregs, true);
  CHECK(seen == 0x26u && g_lag_syncs == 3u, "and a later frame waits again (0x%x, %u)", seen, g_lag_syncs);

  /* An answer overtaken by a read that waited is not put over it. */
  raster3d_end_frame(r);
  g_lag_alpha = 0x27;
  (void)lag_run(r, &launch, cregs, true);
  lag_consumer(&stream);
  g_lag_alpha = 0x28;
  draw_arrays(r, 4, 3);
  raster3d_gpu_read_back(r, &k_mem, target, RT_SIZE * RT_SIZE * 4u);
  (void)lag_run(r, &launch, cregs, false);
  CHECK(g_gpu[target - GPU_BASE] == 0x28, "newer texels stay (0x%x)", g_gpu[target - GPU_BASE]);

  /* Two asked for in one frame land together, the later drawing last. */
  raster3d_end_frame(r);
  g_lag_asks = 0;
  g_lag_hold = true;
  g_lag_alpha = 0x29;
  (void)lag_run(r, &launch, cregs, true);
  (void)lag_run(r, &launch, cregs, true);
  lag_consumer(&stream); /* the first is answered */
  CHECK(g_lag_asks == 2u, "each drawing is asked for (%u)", g_lag_asks);
  (void)lag_run(r, &launch, cregs, false);
  CHECK(g_gpu[target - GPU_BASE] == 0x28, "one of them alone does not land (0x%x)", g_gpu[target - GPU_BASE]);
  g_lag_hold = false;
  g_lag_alpha = 0x2a;
  lag_answer(&g_lag_held);
  seen = lag_run(r, &launch, cregs, false);
  CHECK(seen == 0x2au, "both land once both are there (0x%x)", seen);

  raster3d_set_gpu(r, NULL);
  r->no_gpu_compute = gpu_compute_was_off;
  put32(CBUF, 0x00000000u);
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
}

/* GPU mode: a recording mark forgets what the consumer holds, so every
 * texture and render target is destroyed before the mark. Forgetting alone
 * left them all in the GPU worker at each recording (Tears of the
 * Kingdom's textures: ~800 MB to 3.9 GB over six). */
static void test_gpu_record_destroys(Raster3d *r) {
  const Seen_Draw drawn = gpu_draw_once(r, FRONT_CW_REG);
  const Raster3d_Gpu_Surface *rt = NULL;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) {
    const Raster3d_Gpu_Surface *c = &r->gpu_surfaces[i];
    if (c->in_use && !c->depth && c->cpu_address == RT) rt = c;
  }
  const uint32_t rt_id = rt ? rt->id : 0;
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  raster3d_gpu_record(r);
  const int32_t whole[4] = {0, 0, 0, 0};
  const bool presented = rt && raster3d_gpu_present(r, RT, rt->width, rt->height, whole, 0);
  raster3d_set_gpu(r, NULL);
  uint32_t destroys = 0, marks = 0;
  bool rt_destroyed = false;
  Gpu_Stream_Record rec;
  while (gpu_stream_read(g_stream_header, &rec)) {
    if (rec.type == GPU_REC_TEXTURE_DESTROY && !marks) {
      uint32_t id;
      memcpy(&id, rec.payload, sizeof(id));
      destroys++;
      rt_destroyed |= id == rt_id;
    }
    if (rec.type == GPU_REC_MARK) marks++;
    gpu_stream_consume(g_stream_header, &rec);
  }
  CHECK(drawn.count == 1 && presented && rt_id && rt_destroyed && marks == 1,
        "record: %u destroys before the mark (render target %u %s), %u marks", destroys, rt_id,
        rt_destroyed ? "destroyed" : "kept", marks);
}

/* Stream output (transform feedback): with SET_STREAM_OUTPUT on, the
 * vertex program's outputs the layout selects land in each enabled buffer,
 * primitive by primitive (a strip as separate triangles), from the load
 * write pointer, a vertex every STRIDE bytes, until the buffer is full.
 * Pokemon Scarlet skins its characters this way. */
#define SO_BUF0 (GPU_BASE + 0x260000u)
#define SO_BUF1 (GPU_BASE + 0x261000u)
#define SO_SENTINEL 0xdeadbeefu
#define REG_SO_BUFFER 0x0e0u  /* + 8 * buffer: enable, address hi, lo, size, load write pointer */
#define REG_SO_CONTROL 0x1c0u /* + 4 * buffer: stream, components, stride */
#define REG_SO_ENABLE 0x1d1u
#define REG_SO_LAYOUT 0xa00u  /* + 32 * buffer: an attribute word index a byte */
#define REG_BASE_VERTEX_TEST 0x50du

static uint32_t so_word(uint64_t va) {
  uint32_t w;
  memcpy(&w, g_gpu + (va - GPU_BASE), 4);
  return w;
}

static float so_float(uint64_t va) {
  float f;
  memcpy(&f, g_gpu + (va - GPU_BASE), 4);
  return f;
}

static void so_fill(uint64_t va, uint32_t words) {
  for (uint32_t i = 0; i < words; i++) {
    const uint32_t s = SO_SENTINEL;
    memcpy(g_gpu + (va - GPU_BASE) + 4u * i, &s, 4);
  }
}

static void so_buffer(uint32_t b, uint64_t va, uint32_t size, uint32_t start, uint32_t comps, uint32_t stride,
                      const uint8_t *layout) {
  g_regs[REG_SO_BUFFER + 8u * b] = 1u;
  g_regs[REG_SO_BUFFER + 8u * b + 1u] = (uint32_t)(va >> 32);
  g_regs[REG_SO_BUFFER + 8u * b + 2u] = (uint32_t)va;
  g_regs[REG_SO_BUFFER + 8u * b + 3u] = size;
  g_regs[REG_SO_BUFFER + 8u * b + 4u] = start;
  g_regs[REG_SO_CONTROL + 4u * b] = 0u;
  g_regs[REG_SO_CONTROL + 4u * b + 1u] = comps;
  g_regs[REG_SO_CONTROL + 4u * b + 2u] = stride;
  for (uint32_t k = 0; k < comps; k++) {
    uint32_t *w = &g_regs[REG_SO_LAYOUT + 32u * b + k / 4u];
    *w = (*w & ~(0xffu << (8u * (k % 4u)))) | ((uint32_t)layout[k] << (8u * (k % 4u)));
  }
}

static void test_stream_out(Raster3d *r) {
  base_state(RT, false, PS_OFFSET);
  raster3d_begin_submission(r);
  /* Vertex i: position (i, 10 + i), colour (100 + i, 200 + i, 300 + i, 400 + i). */
  for (uint32_t i = 0; i < 4u; i++)
    vertex(i, (float)i, 10.0f + (float)i, 100.0f + (float)i, 200.0f + (float)i, 300.0f + (float)i, 400.0f + (float)i);
  const uint8_t colour_xyz[] = {0x20, 0x21, 0x22}; /* generic 0 .xyz */
  const uint8_t y_and_w[] = {0x1d, 0x23};          /* position .y, generic 0 .w */
  so_fill(SO_BUF0, 64);
  so_fill(SO_BUF1, 64);
  /* Buffer 0 packed (12 bytes a vertex), room for 5 of the strip's 6;
   * buffer 1 with gaps (16 bytes a vertex for 8 of data), from byte 8. */
  so_buffer(0, SO_BUF0, 5u * 12u, 0, 3, 12, colour_xyz);
  so_buffer(1, SO_BUF1, 0x100u, 8, 2, 16, y_and_w);
  g_regs[REG_SO_ENABLE] = 1u;
  draw_arrays(r, 5 /* triangle strip */, 4);
  /* The strip's triangles: 0 1 2, then 2 1 3 (odd: first two swapped). */
  const uint32_t order[] = {0, 1, 2, 2, 1, 3};
  for (uint32_t o = 0; o < 5u; o++)
    CHECK(so_float(SO_BUF0 + 12u * o) == 100.0f + (float)order[o] && so_float(SO_BUF0 + 12u * o + 4u) == 200.0f + (float)order[o] &&
              so_float(SO_BUF0 + 12u * o + 8u) == 300.0f + (float)order[o],
          "stream out: buffer 0 vertex %u is source vertex %u's colour .xyz (%g %g %g)", o, order[o], so_float(SO_BUF0 + 12u * o),
          so_float(SO_BUF0 + 12u * o + 4u), so_float(SO_BUF0 + 12u * o + 8u));
  CHECK(so_word(SO_BUF0 + 60u) == SO_SENTINEL, "stream out: nothing written past a full buffer");
  CHECK(so_word(SO_BUF1) == SO_SENTINEL && so_word(SO_BUF1 + 4u) == SO_SENTINEL, "stream out: writes start at the load write pointer");
  for (uint32_t o = 0; o < 6u; o++) {
    const uint64_t at = SO_BUF1 + 8u + 16u * o;
    CHECK(so_float(at) == 10.0f + (float)order[o] && so_float(at + 4u) == 400.0f + (float)order[o],
          "stream out: buffer 1 vertex %u is position .y, colour .w (%g %g)", o, so_float(at), so_float(at + 4u));
    CHECK(so_word(at + 8u) == SO_SENTINEL && so_word(at + 12u) == SO_SENTINEL, "stream out: the stride's gap is left alone");
  }
  /* Indexed, with a base vertex: ids 2 0 1 + 1 stream out vertices 3 1 2. */
  so_fill(SO_BUF0, 64);
  g_regs[REG_SO_BUFFER + 8u] = 0u; /* buffer 1 off */
  g_regs[REG_SO_BUFFER + 3u] = 0x100u;
  g_regs[REG_BASE_VERTEX_TEST] = 1u;
  const uint32_t ids[] = {2, 0, 1};
  g_index_ids = ids;
  draw_indexed(r, 4 /* triangles */, 3, 2);
  g_index_ids = NULL;
  g_regs[REG_BASE_VERTEX_TEST] = 0u;
  const uint32_t want[] = {3, 1, 2};
  for (uint32_t o = 0; o < 3u; o++)
    CHECK(so_float(SO_BUF0 + 12u * o) == 100.0f + (float)want[o], "stream out: indexed vertex %u is source vertex %u (%g)", o, want[o],
          so_float(SO_BUF0 + 12u * o));
  CHECK(so_word(SO_BUF0 + 36u) == SO_SENTINEL, "stream out: an indexed list writes its vertices only");
  /* Stream output off: the buffers are untouched. */
  so_fill(SO_BUF0, 64);
  g_regs[REG_SO_ENABLE] = 0u;
  draw_arrays(r, 4, 3);
  CHECK(so_word(SO_BUF0) == SO_SENTINEL, "stream out: off, nothing is written");
  raster3d_flush(r, &k_mem);
}

/* A long indexed list streams the same bytes whether its vertices are shaded
 * by one thread or shared with the workers, each distinct vertex shaded
 * once: a grid's triangles name its vertices up to six times. The first
 * buffer is packed, the second strided and full before the end. */
#define SO_GRID 40u /* vertices a side */
#define SO_GRID_INDICES (6u * (SO_GRID - 1u) * (SO_GRID - 1u))
#define SO_GRID_VERTICES (SO_GRID * SO_GRID)
#define SO_GRID_VB (GPU_BASE + 0x200000u)
#define SO_GRID_OUT0 (GPU_BASE + 0x210000u)
#define SO_GRID_OUT0_BYTES (SO_GRID_INDICES * 12u)
#define SO_GRID_OUT1 (GPU_BASE + 0x230000u)
#define SO_GRID_ROOM 9000u /* vertices the second buffer has room for */
#define SO_GRID_OUT1_BYTES (SO_GRID_ROOM * 16u)
static void test_stream_out_shared(Raster3d *r) {
  static uint8_t saved[SO_GRID_OUT1 + SO_GRID_OUT1_BYTES + 64u - SO_GRID_VB];
  static uint8_t serial[sizeof(saved)];
  static uint32_t ids[SO_GRID_INDICES];
  uint8_t *const area = g_gpu + (SO_GRID_VB - GPU_BASE);
  memcpy(saved, area, sizeof(saved));
  uint32_t n = 0;
  for (uint32_t y = 0; y + 1u < SO_GRID; y++)
    for (uint32_t x = 0; x + 1u < SO_GRID; x++) {
      const uint32_t v = y * SO_GRID + x, quad[] = {v, v + 1u, v + SO_GRID, v + SO_GRID, v + 1u, v + SO_GRID + 1u};
      memcpy(ids + n, quad, sizeof(quad));
      n += 6u;
    }
  const uint8_t colour_xyz[] = {0x20, 0x21, 0x22}, y_and_w[] = {0x1d, 0x23};
  for (uint32_t workers = 1; workers <= 4u; workers += 3u) {
    raster3d_set_workers(r, workers);
    g_vertices = SO_GRID_VB;
    base_state(RT, false, PS_OFFSET);
    raster3d_begin_submission(r);
    for (uint32_t i = 0; i < SO_GRID_VERTICES; i++) { /* position, colour */
      const float v[8] = {(float)i, 0.5f * (float)i, 0.0f, 1.0f, 1.0f + (float)i, 2.0f * (float)i, 3.0f * (float)i, 4.0f + (float)i};
      memcpy(area + i * sizeof(v), v, sizeof(v));
    }
    memset(area + (SO_GRID_OUT0 - SO_GRID_VB), 0xa5, SO_GRID_OUT1 + SO_GRID_OUT1_BYTES + 64u - SO_GRID_OUT0);
    so_buffer(0, SO_GRID_OUT0, SO_GRID_OUT0_BYTES, 0, 3, 12, colour_xyz);
    so_buffer(1, SO_GRID_OUT1, SO_GRID_OUT1_BYTES, 0, 2, 16, y_and_w);
    g_regs[REG_SO_ENABLE] = 1u;
    const uint64_t shaded = r->stats.stream_out_shaded, streamed = r->stats.stream_out_vertices, shared = r->stats.stream_out_shared;
    g_index_ids = ids;
    draw_indexed(r, 4 /* triangles */, n, 2);
    g_index_ids = NULL;
    raster3d_flush(r, &k_mem);
    CHECK(r->stats.stream_out_vertices - streamed == n && r->stats.stream_out_shaded - shaded == SO_GRID_VERTICES,
          "stream out: %u vertices from %llu shader runs", n, (unsigned long long)(r->stats.stream_out_shaded - shaded));
    CHECK(r->stats.stream_out_shared - shared == (r->workers.count > 1u ? 1u : 0u), "stream out: shared with the workers");
    if (workers == 1u) {
      memcpy(serial, area, sizeof(serial));
      uint32_t wrong = 0;
      for (uint32_t o = 0; o < n; o++) {
        wrong += so_float(SO_GRID_OUT0 + 12u * o) != 1.0f + (float)ids[o] || so_float(SO_GRID_OUT0 + 12u * o + 8u) != 3.0f * (float)ids[o];
        if (o < SO_GRID_ROOM)
          wrong += so_float(SO_GRID_OUT1 + 16u * o) != 0.5f * (float)ids[o] || so_word(SO_GRID_OUT1 + 16u * o + 8u) != 0xa5a5a5a5u;
      }
      CHECK(!wrong && so_word(SO_GRID_OUT1 + SO_GRID_OUT1_BYTES) == 0xa5a5a5a5u, "stream out: %u vertices of a long list wrong", wrong);
    } else {
      CHECK(!memcmp(serial, area, sizeof(serial)), "stream out: %u workers write the same bytes", r->workers.count);
    }
  }
  raster3d_set_workers(r, workers_default_count());
  g_vertices = VERTICES;
  g_regs[REG_SO_ENABLE] = 0u;
  memcpy(area, saved, sizeof(saved));
}

/* Layered rendering: a vertex program that writes the layer (here the
 * instance id) draws each instance into that layer of an array target.
 * Pokemon Scarlet renders its 32-slice colour-grading LUT this way; with
 * every slice drawn into layer 0, its cutscenes graded to black. */
#define VS_LAYER_OFFSET 0x262000u
#define PS_LAYER_OFFSET 0x262400u /* colour = (layer input, 0, 0, 1) */
#define VOLUME_RT (GPU_BASE + 0x270000u) /* bytes no earlier test drew */
#define GOB_TEST_BYTES 512u
#define LAYER_INPUT 0x64u
#define ONE_F32 0x3f800000u
static uint64_t I2F_S32(uint32_t d, uint32_t b) { return (0x5cb8ull << 48) | GUARD | ((uint64_t)b << 20) | (0x2aull << 8) | d; }
#define RT_LAYER_BYTES (RT_SIZE * RT_SIZE * 4u)
#define REG_RT_LAYERS_TEST 0x206u      /* RT0 LAYERS */
#define REG_RT_ARRAY_PITCH_TEST 0x207u /* RT0 ARRAY_PITCH, 4-byte units */
#define CLEAR_LAYER_SHIFT_TEST 10u

static void draw_instance(Raster3d *r, uint32_t instance) {
  Raster3d_Draw d;
  memset(&d, 0, sizeof(d));
  d.kind = RASTER_DRAW_ARRAYS;
  d.topology = 4;
  d.count = 3;
  d.instance = instance;
  raster3d_draw(r, g_regs, &g_bindings, &k_mem, &d);
}

/* Instanced draws, one draw method per instance (gpu_channel.c run_draw):
 * consecutive instances with nothing in between are one GPU record that
 * makes them all; anything in between, or anything the instances do not
 * share, keeps them apart. */
#define PS_BINDLESS_OFFSET 0x264000u /* colour = TEX.B(generic0.xy) of the handle c[0][0] */
#define PS_MANY_OFFSET 0x265000u     /* ... after 15, and 16, bound textures */
#define PS_MANY_STRIDE 0x400u
#define MANY_HANDLES_WORD 64u /* their handles in c[0] */
#define PS_SHARED_OFFSET 0x281000u   /* many texture instructions that share one texture, and a last one with its own */
#define SHARED_INSTRUCTIONS 1000u
#define VS_INSTANCE_OFFSET 0x263000u /* generic 0 = the instance id */
#define REG_BEGIN_TEST 0x586u
#define REG_END_TEST 0x585u
#define REG_ARRAY_START_TEST 0x35du
#define REG_ARRAY_COUNT_TEST 0x35eu
#define REG_BLEND_CONST_TEST 0x4c7u
#define BEGIN_FIRST 4u                       /* triangles, instance 0 */
#define BEGIN_SUBSEQUENT (4u | (1u << 26))   /* the next instance */
#define CB_LOAD_TEST 0x8e4u
#define INSTANCES 5u
#define REG_COMPACT_FIRST_TEST 0x485u
#define REG_COMPACT_NEXT_TEST 0x486u
#define REG_DRAW_INDEXED_TEST 0x5f8u
static Gpu_Channel g_instance_channel;
static uint32_t g_instance_mode; /* the render condition, on SSBO (0: always) */
static uint32_t g_instance_words[256], g_instance_count;

static void method3d(uint32_t method, uint32_t data) {
  g_instance_words[g_instance_count++] = (1u << 29) | (1u << 16) | method; /* one word, subchannel 0 */
  g_instance_words[g_instance_count++] = data;
}

static void draw_methods(uint32_t instance, uint32_t vertices) {
  method3d(REG_BEGIN_TEST, instance ? BEGIN_SUBSEQUENT : BEGIN_FIRST);
  method3d(REG_ARRAY_COUNT_TEST, vertices);
  method3d(REG_END_TEST, 0);
}

/* Runs the collected methods as one submission on a channel with the
 * test's registers; the records it made. */
static Seen_Draw submit_methods(Raster3d *r, Gpu_Stream *stream) {
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  stream->wait_user = &seen;
  gpu_channel_init(&g_instance_channel);
  const uint32_t enable = g_instance_channel.engine3d[0x556];
  memcpy(g_instance_channel.engine3d, g_regs, sizeof(g_instance_channel.engine3d));
  g_instance_channel.engine3d[0x554] = (uint32_t)(SSBO >> 32);
  g_instance_channel.engine3d[0x555] = (uint32_t)SSBO;
  g_instance_channel.engine3d[0x556] = g_instance_mode ? g_instance_mode : enable;
  g_instance_channel.engine3d[REG_ARRAY_START_TEST] = 0;
  g_instance_channel.bindings = g_bindings;
  g_instance_channel.subchannel_class[0] = GPU_CLASS_3D;
  g_instance_channel.subchannel_class[1] = GPU_CLASS_2D;
  Gpu_Memory mem = k_mem;
  mem.renderer = r;
  const uint64_t entry = (uint64_t)g_instance_count << 42;
  gpu_channel_submit_words(&g_instance_channel, &mem, &entry, 1, g_instance_words, false);
  gpu_stream_publish(stream);
  stream_drain(&seen);
  g_instance_count = 0;
  return seen;
}

static uint32_t record_instances(const Seen_Draw *seen) { return (seen->last.flags >> GPU_DRAW_INSTANCES_SHIFT) + 1u; }
static uint32_t record_instance_id(void) {
  uint32_t id;
  memcpy(&id, g_seen_data + 4u * WGSL_DRAW_VS_INSTANCE, sizeof(id));
  return id;
}

/* Word 3 of the first input's descriptor, and the bytes of streams the
 * record carries (r->no_vertex_pool set, or they are in the pool). */
#define INSTANCED_END 16u /* the one attribute read of an element */
#define BIG_RING_BYTES (8u * 1024u * 1024u)
static uint32_t record_input_step(void) {
  uint32_t step;
  memcpy(&step, g_seen_data + 4u * (WGSL_DRAW_VS_INPUTS + 3u), sizeof(step));
  return step;
}
static uint32_t instanced_data_bytes(const Seen_Draw *seen) {
  uint32_t at;
  memcpy(&at, g_seen_data + 4u * WGSL_DRAW_VS_INPUTS, sizeof(at));
  return (seen->data_bytes - at) & ~7u;
}

static void test_instances_merged(Raster3d *r) {
  const bool pool_was_off = r->no_vertex_pool;
  r->no_vertex_pool = true; /* the streams in the record */
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  uint8_t sph[SM_SPH_BYTES];
  memset(sph, 0, sizeof(sph));
  const uint32_t sph0 = (1u << 10) | (3u << 5) | 1u;
  memcpy(sph, &sph0, 4);
  sph[0x18] = 0x0f; /* inputs: generic 0 */
  sph[0x35] = 0xf0; /* outputs: position */
  sph[0x36] = 0x0f; /* outputs: generic 0 */
  const uint64_t code[] = {ALD(0, 0x80, 4), AST(0, 0x70, 4), ALD(8, 0x2f8, 1), AST(8, 0x80, 1), EXIT()};
  write_program(VS_INSTANCE_OFFSET, sph, code, 5);
  raster3d_set_gpu(r, &stream);
  r->cpu_vertices = false;
  r->no_vertex_pull = false;
  g_vs_offset = VS_INSTANCE_OFFSET;
  base_state(RT, false, PS_OFFSET);
  g_vs_offset = VS_OFFSET;
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  /* One record for them all, from the first instance's id. */
  const uint64_t merged_before = r->gpu_stats.merged_instances;
  for (uint32_t i = 0; i < INSTANCES; i++) draw_methods(i, 3);
  seen = submit_methods(r, &stream);
  CHECK(seen.count == 1u && record_instances(&seen) == INSTANCES && (seen.last.flags & GPU_DRAW_VERTEX_PULL) &&
            record_instance_id() == 0u,
        "%u instances in one record (%u records, %u instances, id %u)", INSTANCES, seen.count, record_instances(&seen),
        record_instance_id());
  CHECK(g_instance_channel.draws == INSTANCES && r->gpu_stats.merged_instances - merged_before == INSTANCES - 1u,
        "each draw method counted (%llu)", (unsigned long long)g_instance_channel.draws);
  /* A pixel program with a bindless texture whose handle is a word of a
   * constant buffer: it is known without shading a triangle of each
   * instance, which would keep them apart (Breath of the Wild). */
  uint8_t ps_sph[SM_SPH_BYTES];
  memcpy(ps_sph, g_gpu + (PROGRAM_REGION - GPU_BASE) + PS_TEX_OFFSET, sizeof(ps_sph)); /* generic 0 xy, RT0 */
  const uint64_t bindless[] = {IPA(0, 0x80, 3), IPA(1, 0x84, 3), MOV_C0(4, 0), TEX_B_RGBA(0, 0, 4), EXIT()};
  write_program(PS_BINDLESS_OFFSET, ps_sph, bindless, 5);
  g_regs[0x801 + 16u * 5u] = PS_BINDLESS_OFFSET;
  texture_state();
  const uint64_t probes = r->gpu_stats.probe_runs;
  for (uint32_t i = 0; i < INSTANCES; i++) draw_methods(i, 3);
  seen = submit_methods(r, &stream);
  CHECK(seen.count == 1u && record_instances(&seen) == INSTANCES && r->gpu_stats.probe_runs == probes && seen.last.binding_count >= 2u,
        "a bindless texture: %u records of %u instances, %llu probes, %u bindings", seen.count, record_instances(&seen),
        (unsigned long long)(r->gpu_stats.probe_runs - probes), seen.last.binding_count);
  /* With more textures than a draw binds, a shaded pixel says which come
   * first: the bindless one, last in the list, would be left out. A device
   * with more textures a stage binds twice as many (the ground of Kirby and
   * the Forgotten Land takes 17, and the 17th read as black); those past the
   * first 16 have no sampler and bind after everything else. */
  for (uint32_t c = 0; c < 4u; c++) {
    const uint32_t full = c & 1u, limit = c >= 2u ? WGSL_MAX_TEXTURES : WGSL_BASE_TEXTURES;
    raster3d_set_gpu_compression(r, c >= 2u ? GPU_DEVICE_MORE_TEXTURES : 0u);
    const uint32_t bound = limit - 1u + full;
    uint64_t many[WGSL_MAX_TEXTURES + 5u];
    uint32_t n = 0;
    many[n++] = IPA(0, 0x80, 3);
    many[n++] = IPA(1, 0x84, 3);
    for (uint32_t i = 0; i < bound; i++) {
      const uint32_t handle = (i + 1u) << 20; /* a sampler of its own */
      memcpy(g_gpu + (CBUF - GPU_BASE) + 4u * (MANY_HANDLES_WORD + i), &handle, sizeof(handle));
      many[n++] = TEXS_RGBA(4, 6, 0, 1) | ((uint64_t)(MANY_HANDLES_WORD + i) << 36);
    }
    many[n++] = MOV_C0(4, 0);
    many[n++] = TEX_B_RGBA(0, 0, 4);
    many[n++] = EXIT();
    write_program(PS_MANY_OFFSET + c * PS_MANY_STRIDE, ps_sph, many, n);
    g_regs[0x801 + 16u * 5u] = PS_MANY_OFFSET + c * PS_MANY_STRIDE;
    const uint64_t runs = r->gpu_stats.probe_runs;
    draw_methods(0, 3);
    seen = submit_methods(r, &stream);
    CHECK(seen.count == 1u && (r->gpu_stats.probe_runs != runs) == (full != 0u), "%u textures and a bindless one: %u records, %llu probes",
          bound, seen.count, (unsigned long long)(r->gpu_stats.probe_runs - runs));
    CHECK(seen.textures == limit && seen.texture_slot == WGSL_TEXTURE_BINDING(limit - 1u) && seen.samplers == WGSL_BASE_TEXTURES &&
              seen.sampler_slot == WGSL_SAMPLER_BINDING_BASE + WGSL_BASE_TEXTURES - 1u,
          "%u textures bound (the last at %u), %u samplers (the last at %u)", seen.textures, seen.texture_slot, seen.samplers,
          seen.sampler_slot);
  }
  raster3d_set_gpu_compression(r, 0);
  /* Many instructions may share few textures: what counts is the textures.
   * Past 64 instructions the others read 0 (Octopath Traveler), whatever
   * was free. Only past what two programs' lists hold are they left out,
   * and that is said. */
  static const struct {
    uint32_t shared, bound;
  } k_shared[] = {{63u, 2u}, {64u, 2u}, {70u, 2u}, {255u, 2u}, {300u, 2u}, {SHARED_INSTRUCTIONS, 1u}};
  for (uint32_t i = 0; i < 2u; i++) {
    const uint32_t handle = (i + 1u) << 20;
    memcpy(g_gpu + (CBUF - GPU_BASE) + 4u * (MANY_HANDLES_WORD + i), &handle, sizeof(handle));
  }
  for (uint32_t c = 0; c < sizeof(k_shared) / sizeof(k_shared[0]); c++) {
    static uint64_t code[SHARED_INSTRUCTIONS + 4u];
    uint32_t n = 0;
    code[n++] = IPA(0, 0x80, 3);
    code[n++] = IPA(1, 0x84, 3);
    for (uint32_t i = 0; i < k_shared[c].shared; i++) code[n++] = TEXS_RGBA(4, 6, 0, 1) | ((uint64_t)MANY_HANDLES_WORD << 36);
    code[n++] = TEXS_RGBA(0, 2, 0, 1) | ((uint64_t)(MANY_HANDLES_WORD + 1u) << 36);
    code[n++] = EXIT();
    write_program(PS_SHARED_OFFSET, ps_sph, code, n);
    g_regs[0x801 + 16u * 5u] = PS_SHARED_OFFSET;
    const uint32_t said = log_limit_hits(LOG_LIMIT_TEXTURE_BINDINGS);
    draw_methods(0, 3);
    seen = submit_methods(r, &stream);
    CHECK(seen.count == 1u && seen.textures == k_shared[c].bound &&
              (log_limit_hits(LOG_LIMIT_TEXTURE_BINDINGS) != said) == (k_shared[c].bound == 1u),
          "%u instructions of one texture and one of another: %u draws, %u textures, limit said %u times", k_shared[c].shared,
          seen.count, seen.textures, log_limit_hits(LOG_LIMIT_TEXTURE_BINDINGS) - said);
  }
  g_regs[0x801 + 16u * 5u] = PS_OFFSET;
  /* The base instance is not part of the id: a program that wants it adds
   * it from the driver's constants. One instance is as before. */
  g_regs[REG_BASE_INSTANCE_TEST] = 7u;
  draw_methods(0, 3);
  seen = submit_methods(r, &stream);
  g_regs[REG_BASE_INSTANCE_TEST] = 0u;
  CHECK(seen.count == 1u && !(seen.last.flags >> GPU_DRAW_INSTANCES_SHIFT) && record_instance_id() == 0u,
        "one instance: flags 0x%x, id %u", seen.last.flags, record_instance_id());
  /* Another vertex count, an instance that starts over, a state change, a
   * constant buffer load and a host method each end the run. */
  for (uint32_t c = 0; c < 5u; c++) {
    draw_methods(0, 3);
    draw_methods(1, 3);
    if (c == 2u) method3d(REG_BLEND_CONST_TEST, ONE_F32);
    if (c == 3u) method3d(CB_LOAD_TEST, 0);
    if (c == 4u) method3d(0x20u, 0); /* a host method */
    draw_methods(c == 1u ? 0u : 1u, c == 0u ? 6u : 3u);
    seen = submit_methods(r, &stream);
    CHECK(seen.count == 2u && record_instances(&seen) == 1u && record_instance_id() == (c == 1u ? 0u : 2u),
          "case %u: the run ends (%u records, the last %u instances from %u)", c, seen.count, record_instances(&seen),
          record_instance_id());
  }
  /* A state change after a draw: the draw is issued with the state before. */
  draw_methods(0, 3);
  draw_methods(1, 3);
  method3d(REG_BLEND_CONST_TEST, ONE_F32);
  seen = submit_methods(r, &stream);
  CHECK(seen.count == 1u && record_instances(&seen) == 2u && seen.last.blend_constant[0] == 0u,
        "issued before the later state (blend constant %x)", seen.last.blend_constant[0]);
  /* An instanced vertex stream: the record carries each element its
   * instances read, and which of them come before the first. */
  g_regs[REG_STREAM_INSTANCED_TEST] = 1u;
  g_regs[0x703] = 2u; /* a new element every 2 instances */
  for (uint32_t i = 0; i < INSTANCES; i++) draw_methods(i, 3);
  seen = submit_methods(r, &stream);
  CHECK(seen.count == 1u && record_instances(&seen) == INSTANCES && record_input_step() == 2u &&
            instanced_data_bytes(&seen) == 2u * g_vertex_stride + INSTANCED_END,
        "divisor 2: %u records of %u, step 0x%x, %u bytes", seen.count, record_instances(&seen), record_input_step(),
        instanced_data_bytes(&seen));
  Raster3d_Draw from1;
  memset(&from1, 0, sizeof(from1));
  from1.kind = RASTER_DRAW_ARRAYS;
  from1.topology = 4;
  from1.count = 3;
  from1.instance = 1; /* the second of element 0's two */
  from1.instances = 2;
  memset(&seen, 0, sizeof(seen));
  stream.wait_user = &seen;
  raster3d_draw(r, g_regs, &g_bindings, &k_mem, &from1);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(seen.count == 1u && record_instances(&seen) == 2u && record_input_step() == ((1u << WGSL_VSI_PHASE_SHIFT) | 2u) &&
            instanced_data_bytes(&seen) == g_vertex_stride + INSTANCED_END,
        "from the middle of an element: step 0x%x, %u bytes", record_input_step(), instanced_data_bytes(&seen));
  g_regs[0x703] = 1u;
  for (uint32_t i = 0; i < INSTANCES; i++) draw_methods(i, 3);
  seen = submit_methods(r, &stream);
  CHECK(seen.count == 1u && record_instances(&seen) == INSTANCES && record_input_step() == 1u &&
            instanced_data_bytes(&seen) == (INSTANCES - 1u) * g_vertex_stride + INSTANCED_END,
        "divisor 1: %u records, %u bytes", seen.count, instanced_data_bytes(&seen));
  draw_methods(0, 3);
  seen = submit_methods(r, &stream);
  CHECK(seen.count == 1u && record_input_step() == 0u && instanced_data_bytes(&seen) == INSTANCED_END,
        "one instance: one element (%u bytes)", instanced_data_bytes(&seen));
  /* The third element cannot be read: it reads as zeros, the others stay. */
  {
    const uint64_t last_two = GPU_BASE + GPU_BYTES - 2u * (uint64_t)g_vertex_stride;
    uint8_t kept[2][INSTANCED_END], element[INSTANCED_END], zeros[INSTANCED_END];
    memset(zeros, 0, sizeof(zeros));
    uint32_t at;
    for (uint32_t e = 0; e < 2u; e++) {
      uint8_t *p = g_gpu + (last_two - GPU_BASE) + e * g_vertex_stride;
      memcpy(kept[e], p, INSTANCED_END);
      memset(p, (int)(0x31u + e), INSTANCED_END);
    }
    g_regs[0x701] = (uint32_t)(last_two >> 32);
    g_regs[0x702] = (uint32_t)last_two;
    for (uint32_t i = 0; i < 3u; i++) draw_methods(i, 3);
    seen = submit_methods(r, &stream);
    memcpy(&at, g_seen_data + 4u * WGSL_DRAW_VS_INPUTS, sizeof(at));
    bool right = seen.count == 1u && record_instances(&seen) == 3u;
    for (uint32_t e = 0; e < 3u && right; e++) {
      memset(element, (int)(0x31u + e), sizeof(element));
      right = !memcmp(g_seen_data + at + e * g_vertex_stride, e < 2u ? element : zeros, INSTANCED_END);
    }
    CHECK(right, "an unreadable element: zeros, beside the readable ones (%u records)", seen.count);
    for (uint32_t e = 0; e < 2u; e++) memcpy(g_gpu + (last_two - GPU_BASE) + e * g_vertex_stride, kept[e], INSTANCED_END);
    g_regs[0x701] = (uint32_t)(g_vertices >> 32);
    g_regs[0x702] = (uint32_t)g_vertices;
  }
  /* More elements than a record's data window holds: several records. */
  {
    static _Alignas(64) uint8_t big_header[GPU_STREAM_HEADER_BYTES];
    static uint64_t big_ring[BIG_RING_BYTES / 8u];
    static Gpu_Stream big;
    gpu_stream_init(&big, big_header, (uint8_t *)big_ring, BIG_RING_BYTES, stream_wait, &seen);
    raster3d_set_gpu(r, &big);
    raster3d_begin_submission(r);
    const uint32_t layout = g_regs[0x700];
    g_regs[0x700] = 0xfffu | (1u << 12);
    from1.instance = 0;
    from1.instances = 700u; /* 2.7 MiB of elements */
    raster3d_draw(r, g_regs, &g_bindings, &k_mem, &from1);
    gpu_stream_publish(&big);
    g_regs[0x700] = layout;
    uint32_t records = 0, made = 0, most = 0;
    Gpu_Stream_Record rec;
    while (gpu_stream_read(big_header, &rec)) {
      if (rec.type == GPU_REC_DRAW) {
        Gpu_Rec_Draw d;
        Gpu_Rec_Binding data;
        memcpy(&d, rec.payload, sizeof(d));
        memcpy(&data, rec.payload + sizeof(d), sizeof(data));
        records++;
        made += (d.flags >> GPU_DRAW_INSTANCES_SHIFT) + 1u;
        if (data.bytes > most) most = data.bytes;
      }
      gpu_stream_consume(big_header, &rec);
    }
    CHECK(records == 2u && made == 700u && most <= 2u * 1024u * 1024u, "a data window each: %u records, %u instances, %u bytes at most",
          records, made, most);
    raster3d_set_gpu(r, &stream);
    raster3d_begin_submission(r);
  }
  /* A step too long for the descriptor: the instances that share an element. */
  g_regs[0x703] = 0x10000u;
  from1.instance = 0xfffeu;
  from1.instances = 4;
  memset(&seen, 0, sizeof(seen));
  raster3d_draw(r, g_regs, &g_bindings, &k_mem, &from1);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(seen.count == 2u && record_instances(&seen) == 2u && record_input_step() == 0u && record_instance_id() == 0x10000u,
        "divisor 65536: %u records, the last of %u from 0x%x", seen.count, record_instances(&seen), record_instance_id());
  g_regs[REG_STREAM_INSTANCED_TEST] = 0u;
  g_regs[0x703] = 0u;
  /* Vertices shaded on the CPU carry one instance's id: a record each. */
  r->cpu_vertices = true;
  for (uint32_t i = 0; i < INSTANCES; i++) draw_methods(i, 3);
  seen = submit_methods(r, &stream);
  CHECK(seen.count == INSTANCES && record_instances(&seen) == 1u, "CPU vertices: a record each (%u)", seen.count);
  r->cpu_vertices = false;
  /* So do vertices fetched on the CPU for the GPU's vertex stage. */
  r->no_vertex_pull = true;
  for (uint32_t i = 0; i < INSTANCES; i++) draw_methods(i, 3);
  seen = submit_methods(r, &stream);
  CHECK(seen.count == INSTANCES && seen.last.vs_shader_id && record_instances(&seen) == 1u,
        "fetched vertices: a record each (%u, vertex stage %x)", seen.count, seen.last.vs_shader_id);
  r->no_vertex_pull = false;
  /* The compact methods name topology, first vertex and count in one word:
   * the run goes on only while they stay. */
  const uint32_t compact = (3u << 16) | (4u << 28); /* 3 vertices from 0, triangles */
  method3d(REG_COMPACT_FIRST_TEST, compact);
  method3d(REG_COMPACT_NEXT_TEST, compact);
  method3d(REG_COMPACT_NEXT_TEST, compact);
  seen = submit_methods(r, &stream);
  CHECK(seen.count == 1u && record_instances(&seen) == 3u, "compact draws: one record (%u)", seen.count);
  for (uint32_t c = 0; c < 2u; c++) {
    method3d(REG_COMPACT_FIRST_TEST, compact);
    method3d(REG_COMPACT_NEXT_TEST, c ? (3u << 16) | (5u << 28) : compact | 1u); /* a strip; from vertex 1 */
    seen = submit_methods(r, &stream);
    CHECK(seen.count == 2u && record_instances(&seen) == 1u, "compact draws that differ (%u): %u records", c, seen.count);
  }
  /* A method of another engine between two instances. */
  draw_methods(0, 3);
  g_instance_words[g_instance_count++] = (1u << 29) | (1u << 16) | (1u << 13) | 0x100u; /* subchannel 1 */
  g_instance_words[g_instance_count++] = 0;
  draw_methods(1, 3);
  seen = submit_methods(r, &stream);
  CHECK(seen.count == 2u && record_instances(&seen) == 1u, "another engine's method ends the run (%u)", seen.count);
  /* A condition is read for each draw. */
  g_instance_mode = 3u; /* render if equal: the two payloads are */
  for (uint32_t i = 0; i < 8u; i++) put32(SSBO + 4u * i, 0);
  for (uint32_t i = 0; i < INSTANCES; i++) draw_methods(i, 3);
  seen = submit_methods(r, &stream);
  g_instance_mode = 0;
  CHECK(seen.count == INSTANCES && record_instances(&seen) == 1u, "under a condition: a record each (%u)", seen.count);
  /* Indexed. */
  for (uint32_t i = 0; i < 3u; i++) put32(INDICES + 4u * i, i);
  g_regs[REG_INDEX_BUFFER_TEST] = (uint32_t)(INDICES >> 32);
  g_regs[REG_INDEX_BUFFER_TEST + 1u] = (uint32_t)INDICES;
  g_regs[REG_INDEX_BUFFER_TEST + 4u] = 2u; /* 32-bit */
  for (uint32_t i = 0; i < INSTANCES; i++) {
    method3d(REG_BEGIN_TEST, i ? BEGIN_SUBSEQUENT : BEGIN_FIRST);
    method3d(REG_DRAW_INDEXED_TEST, 3u);
    method3d(REG_END_TEST, 0);
  }
  seen = submit_methods(r, &stream);
  CHECK(seen.count == 1u && record_instances(&seen) == INSTANCES && seen.last.index_count == 3u,
        "indexed: one record (%u records, %u instances)", seen.count, record_instances(&seen));
  /* Stream output happens for every instance (each pass writes it). */
  {
    const uint8_t colour_x[] = {0x20};
    so_buffer(0, SO_BUF0, 0x100u, 0, 1, 4, colour_x);
    g_regs[REG_SO_ENABLE] = 1u;
    draw_methods(0, 3);
    draw_methods(1, 3);
    seen = submit_methods(r, &stream);
    CHECK(seen.count == 2u && record_instances(&seen) == 1u && so_word(SO_BUF0) == 1u,
          "stream output: a pass each (%u records, instance %u wrote last)", seen.count, so_word(SO_BUF0));
    g_regs[REG_SO_ENABLE] = 0u;
    g_regs[REG_SO_BUFFER] = 0u;
  }
  /* Two inputs over the same bytes, a new element every 1 and every 2. */
  base_state(RT, false, PS_OFFSET);
  for (uint32_t w = 0; w < 3u; w++) g_regs[0x704 + w] = g_regs[0x700 + w]; /* stream 1 = stream 0 */
  g_regs[0x459] |= 1u; /* attribute 1 from stream 1 */
  g_regs[REG_STREAM_INSTANCED_TEST] = g_regs[REG_STREAM_INSTANCED_TEST + 1u] = 1u;
  g_regs[0x703] = 1u;
  g_regs[0x707] = 2u;
  raster3d_begin_submission(r);
  for (uint32_t i = 0; i < INSTANCES; i++) draw_methods(i, 3);
  seen = submit_methods(r, &stream);
  uint32_t step1;
  memcpy(&step1, g_seen_data + 4u * (WGSL_DRAW_VS_INPUTS + WGSL_VSI_WORDS + 3u), sizeof(step1));
  CHECK(seen.count == 1u && record_input_step() == 1u && step1 == 2u, "a divisor each: %u and %u", record_input_step(), step1);
  /* A texture alone does not stop the run; the draw's own target does. */
  for (uint32_t own = 0; own < 2u; own++) {
    g_vs_offset = VS_INSTANCE_OFFSET;
    base_state(RT, false, PS_TEX_OFFSET);
    g_vs_offset = VS_OFFSET;
    texture_state();
    if (own) {
      uint32_t tic[8];
      memcpy(tic, g_gpu + (TIC_POOL - GPU_BASE), sizeof(tic));
      tic[1] = (uint32_t)RT;
      tic[2] = (uint32_t)(RT >> 32) | (2u << 21); /* pitch */
      tic[3] = (RT_SIZE * 4u) >> 5;
      tic[4] = (RT_SIZE - 1u) | (1u << 23);
      tic[5] = (RT_SIZE - 1u) | (1u << 31);
      memcpy(g_gpu + (TIC_POOL - GPU_BASE), tic, sizeof(tic));
    }
    raster3d_begin_submission(r);
    for (uint32_t i = 0; i < INSTANCES; i++) draw_methods(i, 3);
    seen = submit_methods(r, &stream);
    CHECK(seen.count == (own ? INSTANCES : 1u) && record_instances(&seen) == (own ? 1u : INSTANCES),
          "%s: %u records", own ? "sampling its own target" : "textured", seen.count);
  }
  /* A pixel program that stores to guest memory. */
  put32(CBUF + SSBO_DESC, (uint32_t)SSBO);
  put32(CBUF + SSBO_DESC + 4u, (uint32_t)(SSBO >> 32));
  put32(CBUF + SSBO_DESC + 8u, 16u);
  g_vs_offset = VS_INSTANCE_OFFSET;
  base_state(RT, false, PS_LDG_STG_OFFSET);
  g_vs_offset = VS_OFFSET;
  texture_state(); /* binds c[0] */
  raster3d_begin_submission(r);
  for (uint32_t i = 0; i < INSTANCES; i++) draw_methods(i, 3);
  seen = submit_methods(r, &stream);
  CHECK(seen.count == INSTANCES && record_instances(&seen) == 1u, "a storing pixel program: a record each (%u)", seen.count);
  /* A program that writes the layer: each instance into its own target. */
  g_vs_offset = VS_LAYER_OFFSET;
  base_state(RT, false, PS_OFFSET);
  g_vs_offset = VS_OFFSET;
  g_regs[REG_RT_LAYERS_TEST] = 2u;
  g_regs[REG_RT_ARRAY_PITCH_TEST] = RT_LAYER_BYTES / 4u;
  raster3d_begin_submission(r);
  draw_methods(0, 3);
  seen = submit_methods(r, &stream);
  const uint32_t layer0 = seen.last.targets[0].id;
  draw_methods(0, 3);
  draw_methods(1, 3);
  seen = submit_methods(r, &stream);
  CHECK(seen.count == 2u && record_instances(&seen) == 1u && seen.last.targets[0].id != layer0,
        "layers: a record and a target each (%u records, target %x after %x)", seen.count, seen.last.targets[0].id, layer0);
  r->no_vertex_pool = pool_was_off;
  raster3d_set_gpu(r, NULL);
}

static void test_layered(Raster3d *r) {
  uint8_t sph[SM_SPH_BYTES];
  memset(sph, 0, sizeof(sph));
  const uint32_t sph0 = (1u << 10) | (3u << 5) | 1u;
  memcpy(sph, &sph0, 4);
  sph[0x18] = 0xff; /* inputs: generic 0 and 1 */
  sph[0x35] = 0xf0; /* outputs: position */
  sph[0x36] = 0x0f; /* outputs: generic 0 */
  const uint64_t code[] = {ALD(0, 0x80, 4), AST(0, 0x70, 4), ALD(4, 0x90, 4), AST(4, 0x80, 4),
                           ALD(8, 0x2f8, 1) /* instance id */, AST(8, 0x64, 1) /* layer */, EXIT()};
  write_program(VS_LAYER_OFFSET, sph, code, 7);
  g_vs_offset = VS_LAYER_OFFSET;
  base_state(RT, false, PS_OFFSET);
  g_vs_offset = VS_OFFSET;
  g_regs[REG_RT_LAYERS_TEST] = 2u;
  g_regs[REG_RT_ARRAY_PITCH_TEST] = RT_LAYER_BYTES / 4u;
  raster3d_begin_submission(r);
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  raster3d_clear(r, g_regs, &k_mem, 0x3cu | (1u << CLEAR_LAYER_SHIFT_TEST)); /* layer 1 too */
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 3.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 3.0f, 1, 0, 0, 1);
  draw_instance(r, 1);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT + RT_LAYER_BYTES, false, 10, 10), 255, 0, 0, 255), "layer 1: instance 1's triangle");
  CHECK(rgba_is(pixel(RT, false, 10, 10), 0, 0, 255, 255), "layer 0: untouched by instance 1");
  for (uint32_t i = 0; i < 3u; i++) {
    putf(VERTICES + 32u * i + 16u, 0.0f);
    putf(VERTICES + 32u * i + 20u, 1.0f);
  }
  draw_instance(r, 0);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 10, 10), 0, 255, 0, 255), "layer 0: instance 0's triangle");
  CHECK(rgba_is(pixel(RT + RT_LAYER_BYTES, false, 10, 10), 255, 0, 0, 255), "layer 1: untouched by instance 0");
  /* Both as one draw of two instances: each still picks its own layer. */
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  raster3d_clear(r, g_regs, &k_mem, 0x3cu | (1u << CLEAR_LAYER_SHIFT_TEST));
  Raster3d_Draw both;
  memset(&both, 0, sizeof(both));
  both.kind = RASTER_DRAW_ARRAYS;
  both.topology = 4;
  both.count = 3;
  both.instances = 2;
  raster3d_draw(r, g_regs, &g_bindings, &k_mem, &both);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 10, 10), 0, 255, 0, 255) && rgba_is(pixel(RT + RT_LAYER_BYTES, false, 10, 10), 0, 255, 0, 255),
        "two instances in one draw: a layer each");
  /* The pixel program reads the layer it is drawn into (gl_Layer). */
  uint8_t ps_sph[SM_SPH_BYTES];
  memset(ps_sph, 0, sizeof(ps_sph));
  const uint32_t ps0 = (5u << 10) | (3u << 5) | 2u;
  memcpy(ps_sph, &ps0, 4);
  ps_sph[0x48] = 0x0f; /* RT0 rgba */
  const uint64_t ps[] = {IPA(0, LAYER_INPUT, 0), I2F_S32(0, 0), MOV32I(1, 0), MOV32I(2, 0), MOV32I(3, ONE_F32), EXIT()};
  write_program(PS_LAYER_OFFSET, ps_sph, ps, 6);
  g_vs_offset = VS_LAYER_OFFSET;
  base_state(RT, false, PS_LAYER_OFFSET);
  g_vs_offset = VS_OFFSET;
  g_regs[REG_RT_LAYERS_TEST] = 2u;
  g_regs[REG_RT_ARRAY_PITCH_TEST] = RT_LAYER_BYTES / 4u;
  raster3d_begin_submission(r);
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  raster3d_clear(r, g_regs, &k_mem, 0x3cu | (1u << CLEAR_LAYER_SHIFT_TEST));
  draw_instance(r, 1);
  draw_instance(r, 0);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT + RT_LAYER_BYTES, false, 10, 10), 255, 0, 0, 255), "layer input: 1 in layer 1");
  CHECK(rgba_is(pixel(RT, false, 10, 10), 0, 0, 0, 255), "layer input: 0 in layer 0");
  /* A volume by its MEMORY word, LAYERS' volume bit clear (Scarlet's
   * grading volume): the layers are slices, one GOB stack apart, whatever
   * ARRAY_PITCH says. */
  {
    const uint32_t depth_log2 = 2u, height_log2 = 1u;
    const uint64_t slice = (uint64_t)GOB_TEST_BYTES << height_log2;
    base_state(VOLUME_RT, true, PS_LAYER_OFFSET);
    g_vs_offset = VS_LAYER_OFFSET;
    base_state(VOLUME_RT, true, PS_LAYER_OFFSET);
    g_vs_offset = VS_OFFSET;
    g_regs[0x205] |= (depth_log2 << 8) | (1u << 16); /* RT0 MEMORY: block depth; the third dimension is depth */
    g_regs[REG_RT_LAYERS_TEST] = 4u;
    g_regs[REG_RT_ARRAY_PITCH_TEST] = 0x10000u / 4u; /* the volume's size: not used */
    memset(g_gpu + (VOLUME_RT - GPU_BASE), 0, GPU_BYTES - (VOLUME_RT - GPU_BASE));
    raster3d_begin_submission(r);
    draw_instance(r, 1);
    raster3d_flush(r, &k_mem);
    const uint8_t *p = g_gpu + (VOLUME_RT - GPU_BASE) + slice +
                       block_linear_offset_d(10u * 4u, 10u, RT_SIZE * 4u, height_log2, depth_log2);
    CHECK(rgba_is(p, 255, 0, 0, 255), "volume by MEMORY: slice 1 drawn");
    const uint8_t *q = g_gpu + (VOLUME_RT - GPU_BASE) + 0x10000u;
    CHECK(q[0] == 0 && q[3] == 0, "volume by MEMORY: nothing at ARRAY_PITCH");
    /* A layer past the last is layer 0; the pixel program still reads the
     * number written (4: red, where layer 0 itself draws black). */
    const uint8_t *first = p - slice;
    CHECK(first[3] == 0, "slice 0: not drawn yet");
    draw_instance(r, 4);
    raster3d_flush(r, &k_mem);
    CHECK(rgba_is(first, 255, 0, 0, 255), "layer 4 of 4: drawn to slice 0 (%u %u %u %u)", first[0], first[1], first[2], first[3]);
    CHECK((p + slice)[3] == 0, "layer 4 of 4: slice 2 untouched");
  }
}

/* ---- fixed-function state: clip planes, points, blending, stencil faces ---- */

#define VS_CLIP_OFFSET 0x264000u        /* position = attr0, generic0 = attr1, clip distance 0 = attr1.w */
#define VS_POINT_OFFSET 0x264400u       /* ... point size = attr1.w instead */
#define PS_FLAT_OFFSET 0x264800u        /* colour = generic0, not interpolated */
#define PS_POINT_OFFSET 0x264c00u       /* colour = (point coordinate s, t, 0, 1) */
#define PS_POINT_W_OFFSET 0x265000u     /* ... through IPA.MULTIPLY by w = 2 */
#define PS_DUAL_OFFSET 0x265400u        /* colour 0 = generic0, colour 1 = (0.5, 0.25, 1, 0.25) */
#define VS_CLIP_TEX_OFFSET 0x265800u    /* VS_TEX_OFFSET's; clip distances 0-4 = attr1.x, y, z, w, w */
#define PS_WIDE_OFFSET 0x268000u        /* reads generics 0 .. WGSL_BASE_VARYINGS - 1 */
#define PS_WIDE_LESS_OFFSET 0x268800u   /* ... all but the last of them */
#define REG_USER_CLIP_ENABLE_TEST 0x544u
#define REG_USER_CLIP_OP_TEST 0x650u
#define REG_ATTRIBUTE_POINT_SIZE_TEST 0x644u
#define REG_POINT_SPRITE_TEST 0x548u
#define REG_POINT_SPRITE_SELECT_TEST 0x581u
#define POINT_SPRITE_ORIGIN_TOP_TEST 4u
#define REG_DEPTH_BOUNDS_TEST_TEST 0x66fu
#define REG_DEPTH_BOUNDS_MIN_TEST 0x3e7u
#define REG_BLEND_CONST_TEST 0x4c7u
#define TOPOLOGY_LIST_TEST 4u
#define CULL_FRONT_REG 0x404u
#define FACTOR_ONE 0x4001u
#define FACTOR_ZERO 0x4000u
#define FACTOR_SRC_ALPHA 0x4302u
#define FACTOR_INV_SRC_ALPHA 0x4303u
#define FACTOR_CONST_COLOR 0xC001u
#define FACTOR_INV_CONST_COLOR 0xC002u
#define FACTOR_CONST_ALPHA 0xC003u
#define FACTOR_INV_CONST_ALPHA 0xC004u
#define FACTOR_INV_SRC1_COLOR 0xC901u
#define FACTOR_SRC1_ALPHA 0xC902u

static void build_state_programs(void) {
  uint8_t vs_sph[SM_SPH_BYTES], ps_sph[SM_SPH_BYTES];
  memset(vs_sph, 0, sizeof(vs_sph));
  const uint32_t vs0 = (1u << 10) | (3u << 5) | 1u, ps0 = (5u << 10) | (3u << 5) | 2u;
  memcpy(vs_sph, &vs0, 4);
  vs_sph[0x18] = 0xff;
  vs_sph[0x35] = 0xf0;
  vs_sph[0x36] = 0x0f;
  const uint64_t clip[] = {ALD(0, 0x80, 4), AST(0, 0x70, 4), ALD(4, 0x90, 4), AST(4, 0x80, 4), AST(7, 0x2c0, 1), EXIT()};
  write_program(VS_CLIP_OFFSET, vs_sph, clip, 6);
  const uint64_t point[] = {ALD(0, 0x80, 4), AST(0, 0x70, 4), ALD(4, 0x90, 4), AST(4, 0x80, 4), AST(7, 0x6c, 1), EXIT()};
  write_program(VS_POINT_OFFSET, vs_sph, point, 6);
  const uint64_t clip_tex[] = {ALD(0, 0x80, 4), ALD(4, 0x90, 4), TEXS_RGBA(8, 10, 4, 5), AST(0, 0x70, 4), AST(8, 0x80, 4),
                               AST(4, 0x2c0, 4), AST(7, 0x2d0, 1), EXIT()};
  write_program(VS_CLIP_TEX_OFFSET, vs_sph, clip_tex, 8);
  for (uint32_t less = 0; less < 2u; less++) {
    uint64_t wide[WGSL_BASE_VARYINGS + 1u];
    const uint32_t n = WGSL_BASE_VARYINGS - less;
    memset(ps_sph, 0, sizeof(ps_sph));
    memcpy(ps_sph, &ps0, 4);
    ps_sph[0x48] = 0x0f;
    memset(ps_sph + 0x18, 0x03, n); /* x, screen-linear */
    for (uint32_t v = 0; v < n; v++) wide[v] = IPA(v % 4u, 0x80u + 16u * v, 3);
    wide[n] = EXIT();
    write_program(less ? PS_WIDE_LESS_OFFSET : PS_WIDE_OFFSET, ps_sph, wide, n + 1u);
  }
  memset(ps_sph, 0, sizeof(ps_sph));
  memcpy(ps_sph, &ps0, 4);
  ps_sph[0x48] = 0x0f;
  ps_sph[0x18] = 0x55; /* generic 0: xyzw constant (1) */
  const uint64_t flat[] = {IPA(0, 0x80, 2), IPA(1, 0x84, 2), IPA(2, 0x88, 2), IPA(3, 0x8c, 2), EXIT()};
  write_program(PS_FLAT_OFFSET, ps_sph, flat, 5);
  ps_sph[0x18] = 0;
  const uint32_t one = 0x3f800000u, two = 0x40000000u;
  const uint64_t coord[] = {IPA(0, 0x2e0, 0), IPA(1, 0x2e4, 0), MOV32I(2, 0), MOV32I(3, one), EXIT()};
  write_program(PS_POINT_OFFSET, ps_sph, coord, 5);
  const uint64_t by_r4 = (RZ ^ 4ull) << 20; /* IPA's multiplier: R4, not RZ */
  const uint64_t coord_w[] = {MOV32I(4, two), IPA(0, 0x2e0, 1) ^ by_r4, IPA(1, 0x2e4, 1) ^ by_r4, MOV32I(2, 0), MOV32I(3, one), EXIT()};
  write_program(PS_POINT_W_OFFSET, ps_sph, coord_w, 6);
  ps_sph[0x18] = 0xff;
  ps_sph[0x48] = 0xff; /* RT0 and RT1 rgba */
  const uint64_t dual[] = {IPA(0, 0x80, 3), IPA(1, 0x84, 3), IPA(2, 0x88, 3), IPA(3, 0x8c, 3), MOV32I(4, 0x3f000000u),
                           MOV32I(5, 0x3e800000u), MOV32I(6, one), MOV32I(7, 0x3e800000u), EXIT()};
  write_program(PS_DUAL_OFFSET, ps_sph, dual, 9);
}

static void set_float(uint32_t reg, float v) { memcpy(&g_regs[reg], &v, sizeof(v)); }

static void state_with(uint32_t vs, uint32_t ps) {
  g_vs_offset = vs;
  base_state(RT, false, ps);
  g_vs_offset = VS_OFFSET;
}

/* A strip over the whole target, red; attr1.w = `left` at x -1 and `right` at x 1. */
static void full_quad(float left, float right) {
  vertex(0, -1.0f, -1.0f, 1, 0, 0, left);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, right);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, left);
  vertex(3, 1.0f, 1.0f, 1, 0, 0, right);
}

static uint32_t red_pixels(void) {
  uint32_t n = 0;
  for (uint32_t y = 0; y < RT_SIZE; y++)
    for (uint32_t x = 0; x < RT_SIZE; x++) n += pixel(RT, false, x, y)[0] >= 128u;
  return n;
}

static uint32_t clip_quad(Raster3d *r, uint32_t enable, uint32_t op, float left, float right) {
  state_with(VS_CLIP_OFFSET, PS_OFFSET);
  g_regs[REG_USER_CLIP_ENABLE_TEST] = enable;
  g_regs[REG_USER_CLIP_OP_TEST] = op;
  raster3d_begin_submission(r);
  clear_to(r, 0, 0, 0, 1);
  full_quad(left, right);
  draw_arrays(r, TOPOLOGY_STRIP_TEST, 4);
  raster3d_flush(r, &k_mem);
  return red_pixels();
}

/* User clip planes: a distance of -1 at the left edge and 1 at the right
 * one is 0 in the middle, x = 32: the pixels whose centres lie right of it
 * stay. CULL (the op's bit 0) drops a primitive with every distance
 * negative and clips nothing. */
static void test_user_clip(Raster3d *r) {
  const uint32_t all = RT_SIZE * RT_SIZE;
  uint32_t n = clip_quad(r, 1u, 0u, -1.0f, 1.0f);
  CHECK(n == all / 2u && pixel(RT, false, 31, 20)[0] == 0 && pixel(RT, false, 32, 20)[0] == 255,
        "clip plane 0: the right half stays (%u pixels)", n);
  n = clip_quad(r, 1u, 0u, 1.0f, -0.5f); /* 0 at x = 2/3 of 64 = 42.67 */
  CHECK(n == 43u * RT_SIZE && pixel(RT, false, 41, 5)[0] == 255 && pixel(RT, false, 43, 5)[0] == 0,
        "clip plane 0: up to x = 42.67 (%u pixels)", n);
  n = clip_quad(r, 0u, 0u, -1.0f, 1.0f);
  CHECK(n == all, "plane off: nothing clipped (%u)", n);
  n = clip_quad(r, 2u, 0u, -1.0f, 1.0f);
  CHECK(n == all, "a plane the program does not write clips nothing (%u)", n);
  n = clip_quad(r, 1u, 0u, -1.0f, -0.5f);
  CHECK(n == 0, "behind the plane: nothing (%u)", n);
  n = clip_quad(r, 1u, 1u, -1.0f, 1.0f);
  CHECK(n == all, "cull plane: a primitive partly in front is whole (%u)", n);
  n = clip_quad(r, 1u, 1u, -1.0f, -0.5f);
  CHECK(n == 0, "cull plane: a primitive behind it is gone (%u)", n);
}

/* A point at the target's centre with attr1.w = 8. */
static void draw_centre_point(Raster3d *r, float w) {
  raster3d_begin_submission(r);
  clear_to(r, 0, 0, 0, 0);
  vertex(0, 0.0f, 0.0f, 1, 0, 0, 8.0f);
  putf(VERTICES + 12u, w);
  draw_arrays(r, TOPOLOGY_POINTS_TEST, 1);
  raster3d_flush(r, &k_mem);
}

static uint32_t alpha_pixels(void) {
  uint32_t n = 0;
  for (uint32_t y = 0; y < RT_SIZE; y++)
    for (uint32_t x = 0; x < RT_SIZE; x++) n += pixel(RT, false, x, y)[3] != 0;
  return n;
}

/* An 8-pixel point at (32, 32) covers [28, 36) both ways; its coordinate at
 * a pixel's centre is (x + 0.5 - 28) / 8: 1/16 at 28, 15/16 at 35. */
#define COORD_FIRST 16u  /* 255 / 16 */
#define COORD_LAST 239u  /* 255 * 15 / 16 */
static void test_point_size_and_coord(Raster3d *r) {
  state_with(VS_POINT_OFFSET, PS_OFFSET);
  g_regs[REG_ATTRIBUTE_POINT_SIZE_TEST] = 1;
  draw_centre_point(r, 1.0f);
  CHECK(alpha_pixels() == 64u && pixel(RT, false, 28, 28)[0] == 255 && pixel(RT, false, 35, 35)[0] == 255 &&
            pixel(RT, false, 27, 30)[0] == 0 && pixel(RT, false, 36, 30)[0] == 0,
        "the program's point size: 8 x 8 pixels (%u)", alpha_pixels());
  g_regs[REG_ATTRIBUTE_POINT_SIZE_TEST] = 0;
  set_float(REG_POINT_SIZE_TEST, 4.0f);
  draw_centre_point(r, 1.0f);
  CHECK(alpha_pixels() == 16u, "ATTRIBUTE_POINT_SIZE off: the register's size (%u)", alpha_pixels());
  g_regs[0x801 + 16u] = VS_OFFSET;
  g_regs[REG_ATTRIBUTE_POINT_SIZE_TEST] = 1;
  draw_centre_point(r, 1.0f);
  CHECK(alpha_pixels() == 16u, "a program that writes no size: the register's (%u)", alpha_pixels());

  static const uint32_t programs[2] = {PS_POINT_OFFSET, PS_POINT_W_OFFSET};
  for (uint32_t k = 0; k < 2u; k++) {
    state_with(VS_POINT_OFFSET, programs[k]);
    g_regs[REG_ATTRIBUTE_POINT_SIZE_TEST] = 1;
    g_regs[REG_POINT_SPRITE_TEST] = 1;
    g_regs[REG_POINT_SPRITE_SELECT_TEST] = POINT_SPRITE_ORIGIN_TOP_TEST;
    const float w = k ? 2.0f : 1.0f; /* the second program multiplies by the vertex's w */
    draw_centre_point(r, w);
    CHECK(rgba_is(pixel(RT, false, 28, 28), COORD_FIRST, COORD_FIRST, 0, 255) &&
              rgba_is(pixel(RT, false, 35, 28), COORD_LAST, COORD_FIRST, 0, 255) &&
              rgba_is(pixel(RT, false, 28, 35), COORD_FIRST, COORD_LAST, 0, 255),
          "point coordinates from the top left, program %u (%u %u, %u %u)", k, pixel(RT, false, 28, 28)[0],
          pixel(RT, false, 28, 28)[1], pixel(RT, false, 35, 28)[0], pixel(RT, false, 28, 35)[1]);
    set_float(0x281, -(RT_SIZE / 2.0f)); /* y up: the origin is the target's, not the viewport's */
    draw_centre_point(r, w);
    CHECK(rgba_is(pixel(RT, false, 28, 28), COORD_FIRST, COORD_FIRST, 0, 255), "... with a flipped viewport, program %u", k);
    g_regs[REG_POINT_SPRITE_SELECT_TEST] = 0;
    draw_centre_point(r, w);
    CHECK(rgba_is(pixel(RT, false, 28, 28), COORD_FIRST, COORD_LAST, 0, 255), "... from the bottom left, program %u", k);
  }
  /* No points, no coordinates - even after some. */
  state_with(VS_OFFSET, PS_POINT_OFFSET);
  g_regs[REG_POINT_SPRITE_TEST] = 1;
  full_quad(1, 1);
  draw_arrays(r, TOPOLOGY_STRIP_TEST, 4);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 40, 40), 0, 0, 0, 255), "triangles: the point coordinate is 0");
}

/* The depth bounds test compares the depth already stored (0.5) with
 * [min, max], whatever the pixel's own depth, with no depth test on. */
static void test_depth_bounds(Raster3d *r) {
  static const struct { float min, max; bool drawn; } cases[] = {
      {0.25f, 0.75f, true}, {0.6f, 1.0f, false}, {0.0f, 0.4f, false}};
  for (uint32_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    base_state(RT, false, PS_OFFSET);
    g_regs[0x3f8] = (uint32_t)(ZT >> 32);
    g_regs[0x3f9] = (uint32_t)ZT;
    g_regs[0x3fa] = ZT_Z24S8;
    g_regs[0x48a] = RT_SIZE;
    g_regs[0x48b] = RT_SIZE;
    g_regs[0x54e] = 1;
    raster3d_begin_submission(r);
    clear_to(r, 0, 0, 1, 1);
    set_float(0x364, 0.5f);
    raster3d_clear(r, g_regs, &k_mem, 1u);
    g_regs[REG_DEPTH_BOUNDS_TEST_TEST] = 1;
    set_float(REG_DEPTH_BOUNDS_MIN_TEST, cases[i].min);
    set_float(REG_DEPTH_BOUNDS_MIN_TEST + 1u, cases[i].max);
    full_quad(1, 1);
    draw_arrays(r, TOPOLOGY_STRIP_TEST, 4);
    raster3d_flush(r, &k_mem);
    CHECK((pixel(RT, false, 20, 20)[0] == 255) == cases[i].drawn, "depth bounds [%g, %g] against 0.5: %u",
          (double)cases[i].min, (double)cases[i].max, pixel(RT, false, 20, 20)[0]);
  }
}

static void blend_factors(uint32_t color_src, uint32_t color_dst, uint32_t alpha_src, uint32_t alpha_dst) {
  g_regs[REG_BLEND_ENABLE_TEST] = 1;
  g_regs[0x4d0] = g_regs[0x4d3] = 0x8006; /* ADD */
  g_regs[0x4d1] = color_src;
  g_regs[0x4d2] = color_dst;
  g_regs[0x4d4] = alpha_src;
  g_regs[0x4d6] = alpha_dst;
}

/* Dual-source blending: the factor SRC1 is the program's second colour,
 * (0.5, 0.25, 1, 0.25). */
static void test_dual_source(Raster3d *r) {
  state_with(VS_OFFSET, PS_DUAL_OFFSET);
  raster3d_begin_submission(r);
  clear_to(r, 1, 1, 1, 1);
  for (uint32_t i = 0; i < 4u; i++) vertex(i, i & 1u ? 1.0f : -1.0f, i & 2u ? 1.0f : -1.0f, 0.2f, 0.125f, 0, 1);
  blend_factors(FACTOR_ONE, FACTOR_INV_SRC1_COLOR, FACTOR_ONE, FACTOR_ZERO);
  draw_arrays(r, TOPOLOGY_STRIP_TEST, 4);
  raster3d_flush(r, &k_mem);
  /* 0.2 + 0.5, 0.125 + 0.75, 0 + 0, 1. */
  const uint8_t *p = pixel(RT, false, 20, 20);
  CHECK(rgba_is(p, 179, 223, 0, 255), "ONE, INV_SRC1_COLOR (%u %u %u %u)", p[0], p[1], p[2], p[3]);
  /* Ordinary alpha blending of the colour with SRC1_ALPHA in the alpha
   * equation (the RGBA8 shortcut does not know it): alpha 0.5 * 0.25. */
  clear_to(r, 1, 1, 1, 1);
  for (uint32_t i = 0; i < 4u; i++) vertex(i, i & 1u ? 1.0f : -1.0f, i & 2u ? 1.0f : -1.0f, 1, 0, 0, 0.5f);
  blend_factors(FACTOR_SRC_ALPHA, FACTOR_INV_SRC_ALPHA, FACTOR_SRC1_ALPHA, FACTOR_ZERO);
  draw_arrays(r, TOPOLOGY_STRIP_TEST, 4);
  raster3d_flush(r, &k_mem);
  p = pixel(RT, false, 20, 20);
  CHECK(rgba_is(p, 255, 128, 128, 32), "SRC1_ALPHA in the alpha equation (%u %u %u %u)", p[0], p[1], p[2], p[3]);
}

/* Which vertex of a strip's triangles colours them flat: triangle i's
 * first is vertex i, its last i + 2. */
static void test_strip_provoking(Raster3d *r) {
  for (uint32_t last = 0; last < 2u; last++) {
    state_with(VS_OFFSET, PS_FLAT_OFFSET);
    g_regs[REG_PROVOKING_VERTEX_TEST] = last;
    raster3d_begin_submission(r);
    clear_to(r, 0, 0, 0, 1);
    vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
    vertex(1, 1.0f, -1.0f, 0, 1, 0, 1);
    vertex(2, -1.0f, 1.0f, 0, 0, 1, 1);
    vertex(3, 1.0f, 1.0f, 1, 1, 1, 1);
    draw_arrays(r, TOPOLOGY_STRIP_TEST, 4);
    raster3d_flush(r, &k_mem);
    const uint8_t *a = pixel(RT, false, 5, 5), *b = pixel(RT, false, 60, 60);
    CHECK(last ? rgba_is(a, 0, 0, 255, 255) : rgba_is(a, 255, 0, 0, 255), "strip triangle 0, provoking %u (%u %u %u)", last,
          a[0], a[1], a[2]);
    CHECK(last ? rgba_is(b, 255, 255, 255, 255) : rgba_is(b, 0, 255, 0, 255), "strip triangle 1, provoking %u (%u %u %u)",
          last, b[0], b[1], b[2]);
  }
}

/* ---- ... on the GPU path ---- */

#define STATE_RECORDS 4u
#define STATE_TEXT_BYTES (256u * 1024u)
#define STATE_VERTEX_FLOATS 48u
typedef struct State_Draws {
  uint32_t count;
  Gpu_Rec_Draw draw[STATE_RECORDS];
  float vertices[STATE_VERTEX_FLOATS]; /* the first CPU-vertex record's */
  float viewport[WGSL_VP_FLAGS];       /* the last draw's scale, offset and target size */
  Gpu_Rec_Clear clear; /* the last one */
} State_Draws;
static char g_state_ps[STATE_TEXT_BYTES], g_state_vs[STATE_TEXT_BYTES]; /* the last pixel / vertex module */

static void state_drain(void *user, volatile int32_t *word, int32_t expected) {
  (void)word;
  (void)expected;
  State_Draws *seen = (State_Draws *)user;
  Gpu_Stream_Record rec;
  while (gpu_stream_read(g_stream_header, &rec)) {
    if (rec.type == GPU_REC_SHADER && rec.payload_bytes > 8u && rec.payload_bytes - 8u < STATE_TEXT_BYTES) {
      const char *text = (const char *)rec.payload + 8u;
      static char copy[STATE_TEXT_BYTES];
      memcpy(copy, text, rec.payload_bytes - 8u);
      copy[rec.payload_bytes - 8u] = '\0';
      strcpy(strstr(copy, "@fragment") ? g_state_ps : g_state_vs, copy);
      if (getenv("RASTER3D_TEST_WGSL")) { /* as stream_drain */
        static unsigned files;
        char path[512];
        snprintf(path, sizeof(path), "%s/state%03u.wgsl", getenv("RASTER3D_TEST_WGSL"), files++);
        FILE *f = fopen(path, "w");
        if (f) {
          fputs(copy, f);
          fclose(f);
        }
      }
    }
    if (rec.type == GPU_REC_DRAW) {
      Gpu_Rec_Draw d;
      memcpy(&d, rec.payload, sizeof(d));
      if (!seen->count && !d.vs_shader_id) { /* they come last, padded to 8 bytes: 16-byte vectors need none */
        const uint32_t bytes = d.vertex_count * (16u + 16u * d.varying_count);
        memcpy(seen->vertices, rec.payload + rec.payload_bytes - bytes, bytes < sizeof(seen->vertices) ? bytes : sizeof(seen->vertices));
      }
      const uint8_t *b = rec.payload + sizeof(d);
      for (uint32_t i = 0; i < d.binding_count; i++) {
        Gpu_Rec_Binding binding;
        memcpy(&binding, b, sizeof(binding));
        b += sizeof(binding);
        if (binding.kind != GPU_BIND_DATA) continue;
        if (binding.bytes >= 4u * (WGSL_DRAW_VIEWPORT + WGSL_VP_WORDS)) memcpy(seen->viewport, b + 4u * WGSL_DRAW_VIEWPORT, sizeof(seen->viewport));
        b += binding.bytes;
      }
      if (seen->count < STATE_RECORDS) seen->draw[seen->count] = d;
      seen->count++;
    }
    if (rec.type == GPU_REC_CLEAR) memcpy(&seen->clear, rec.payload, sizeof(seen->clear));
    gpu_stream_consume(g_stream_header, &rec);
  }
}

/* gpu_state_draw: this page of guest memory (0: none) was written by a
 * dispatch, and the ids are drawn through indices. */
static uint64_t g_state_written_va;
static bool g_state_indexed;
static const float *g_state_clear; /* ... cleared to this colour first (NULL: not) */

/* The draw g_regs and the vertices describe, in GPU mode on a device with
 * `features`; its shaders are sent anew. */
static State_Draws gpu_state_draw(Raster3d *r, uint32_t features, uint32_t topology, uint32_t count) {
  static Gpu_Stream stream;
  State_Draws seen;
  memset(&seen, 0, sizeof(seen));
  g_state_ps[0] = g_state_vs[0] = '\0';
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, state_drain, &seen);
  const uint32_t saved = r->gpu_compression;
  raster3d_gpu_forget(r);
  raster3d_set_gpu_compression(r, features);
  raster3d_set_gpu(r, &stream);
  raster3d_begin_submission(r);
  if (g_state_written_va) {
    uint32_t offset;
    const uint32_t id = gpu_mirror_window(&stream, &k_mem, g_state_written_va, GPU_MIRROR_PAGE_BYTES, r->submission, &offset);
    CHECK(id != 0u, "mirrored");
    gpu_mirror_take(&k_mem, &id, 1, g_state_written_va, GPU_MIRROR_PAGE_BYTES, 0);
  }
  if (g_state_clear) clear_to(r, g_state_clear[0], g_state_clear[1], g_state_clear[2], g_state_clear[3]);
  if (g_state_indexed) draw_indexed(r, topology, count, 4u);
  else draw_arrays(r, topology, count);
  raster3d_flush(r, &k_mem);
  gpu_stream_publish(&stream);
  state_drain(&seen, NULL, 0);
  raster3d_set_gpu(r, NULL);
  raster3d_set_gpu_compression(r, saved);
  raster3d_gpu_forget(r);
  return seen;
}

/* test_window_positions and test_window_origin in the GPU path's records. */
static void test_gpu_window_space(Raster3d *r) {
  base_state(RT, false, PS_OFFSET);
  g_regs[0x64b] = 0;
  window_triangle(RT_SIZE * 2.0f);
  const bool cpu_vertices = r->cpu_vertices;
  r->cpu_vertices = true; /* the record has the positions */
  State_Draws seen = gpu_state_draw(r, 0, 4, 3);
  r->cpu_vertices = cpu_vertices;
  const uint32_t stride = 4u + 4u * seen.draw[0].varying_count;
  static const float k_corner[3][2] = {{-1.0f, 1.0f}, {3.0f, 1.0f}, {-1.0f, -3.0f}}; /* WebGPU's: +y up, the target -1..1 */
  CHECK(seen.count == 1u && !seen.draw[0].vs_shader_id, "positions in pixels: %u records", seen.count);
  for (uint32_t i = 0; i < 3u; i++) {
    const float *v = seen.vertices + i * stride;
    CHECK(v[0] == k_corner[i][0] && v[1] == k_corner[i][1] && v[2] == 0.0f, "positions in pixels: vertex %u is at (%g, %g), depth %g", i,
          (double)v[0], (double)v[1], (double)v[2]);
  }
  /* The GPU vertex stage has the same as constants. */
  seen = gpu_state_draw(r, 0, 4, 3);
  static const float k_window[WGSL_VP_FLAGS] = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, RT_SIZE, RT_SIZE};
  CHECK(seen.count == 1u && seen.draw[0].vs_shader_id && !memcmp(seen.viewport, k_window, sizeof(k_window)),
        "positions in pixels, GPU vertex stage: scale %g %g %g offset %g %g %g target %g %g", (double)seen.viewport[0],
        (double)seen.viewport[1], (double)seen.viewport[2], (double)seen.viewport[3], (double)seen.viewport[4],
        (double)seen.viewport[5], (double)seen.viewport[6], (double)seen.viewport[7]);
  /* A depth before 0, by PIXEL_MIN_Z: WebGPU clamps it or cuts it, as the software renderer. */
  for (uint32_t clamp = 0; clamp < 2u; clamp++) {
    g_regs[REG_CLIP_CONTROL_TEST] = clamp ? CLIP_XYZ_CLAMP_TEST : CLIP_XYZ_CUT_TEST;
    seen = gpu_state_draw(r, 0, 4, 3);
    CHECK(seen.count == 1u && !(seen.draw[0].flags & GPU_DRAW_UNCLIPPED_DEPTH) == !clamp, "positions in pixels, near clamp %u: flags %x",
          clamp, seen.draw[0].flags);
  }
  for (uint32_t origin = 0; origin < 2u; origin++) {
    origin_state(origin);
    seen = gpu_state_draw(r, 0, 5, 4);
    const int32_t top = origin ? (int32_t)(RT_SIZE - ORIGIN_VIEW_TEST) : 0;
    const int32_t *s = seen.draw[0].scissor;
    CHECK(seen.count == 1u && s[0] == 0 && s[1] == top && s[2] == (int32_t)ORIGIN_VIEW_TEST && s[3] == (int32_t)ORIGIN_VIEW_TEST,
          "window origin %u: the draw's rectangle is %d,%d %dx%d", origin, s[0], s[1], s[2], s[3]);
  }
  /* The scissor of a clear and of the draw after it. */
  static const float k_blue[4] = {0.0f, 0.0f, 1.0f, 1.0f};
  for (uint32_t origin = 0; origin < 2u; origin++) {
    origin_state(origin);
    origin_scissor();
    g_regs[0x43e] = 0x100u;
    g_state_clear = k_blue;
    seen = gpu_state_draw(r, 0, 5, 4);
    g_state_clear = NULL;
    const int32_t want[4] = {(int32_t)ORIGIN_SCISSOR_X0_TEST,
                             (int32_t)(origin ? RT_SIZE - ORIGIN_SCISSOR_Y1_TEST : ORIGIN_SCISSOR_Y0_TEST),
                             (int32_t)(ORIGIN_SCISSOR_X1_TEST - ORIGIN_SCISSOR_X0_TEST),
                             (int32_t)(ORIGIN_SCISSOR_Y1_TEST - ORIGIN_SCISSOR_Y0_TEST)};
    const int32_t *s = seen.draw[0].scissor, *c = seen.clear.rect;
    CHECK(seen.count == 1u && !memcmp(s, want, sizeof(want)), "window origin %u, scissor: the draw's rectangle is %d,%d %dx%d", origin,
          s[0], s[1], s[2], s[3]);
    CHECK(!memcmp(c, want, sizeof(want)), "window origin %u, scissor: the clear's rectangle is %d,%d %dx%d", origin, c[0], c[1], c[2],
          c[3]);
  }
  g_regs[0x4eb] = g_regs[0x43e] = g_regs[0x380] = 0;
}

#define CLIP_LARGE_VERTICES 4098u /* past raster3d.c GPU_CPU_CLIP_VERTICES */
static void test_gpu_user_clip(Raster3d *r) {
  state_with(VS_CLIP_OFFSET, PS_OFFSET);
  full_quad(-1.0f, 1.0f);
  g_regs[REG_USER_CLIP_ENABLE_TEST] = 1;
  /* a[0x2c0] is attribute word 176. With the device's clip distances: in
   * the vertex module, the pixel module as ever. */
  State_Draws s = gpu_state_draw(r, GPU_DEVICE_CLIP_DISTANCES, TOPOLOGY_STRIP_TEST, 4);
  CHECK(s.count == 1 && s.draw[0].vs_shader_id && !strncmp(g_state_vs, "enable clip_distances;\n", 23) &&
            strstr(g_state_vs, "@builtin(clip_distances) cd: array<f32, 1>") && strstr(g_state_vs, "o.cd[0] = F(aout[176u]);") &&
            !strstr(g_state_ps, "cd0") && !strstr(g_state_ps, "clip_distances"),
        "clip plane on a device with clip distances (%u records)", s.count);
  /* Without: one more varying after generic 0's (location 1), and a discard. */
  s = gpu_state_draw(r, 0, TOPOLOGY_STRIP_TEST, 4);
  CHECK(s.count == 1 && s.draw[0].vs_shader_id && !strstr(g_state_vs, "enable") &&
            strstr(g_state_vs, "@location(2) @interpolate(perspective) cd0: vec4<f32>") &&
            strstr(g_state_vs, "o.cd0[0] = F(aout[176u]);") &&
            strstr(g_state_ps, "@location(2) @interpolate(perspective) cd0: vec4<f32>") &&
            strstr(g_state_ps, "if (any(fin.cd0 < vec4<f32>(0.0))) { discard; }"),
        "clip plane on a device without them (%u records)", s.count);
  g_regs[REG_USER_CLIP_ENABLE_TEST] = 2; /* not written by the program */
  s = gpu_state_draw(r, GPU_DEVICE_CLIP_DISTANCES, TOPOLOGY_STRIP_TEST, 4);
  CHECK(s.count == 1 && s.draw[0].vs_shader_id && !strstr(g_state_vs, "clip_distances"), "a plane not written: no clip distances");
  /* A cull plane: the CPU's clipper, whole triangles kept or dropped. */
  g_regs[REG_USER_CLIP_ENABLE_TEST] = 1;
  g_regs[REG_USER_CLIP_OP_TEST] = 1;
  s = gpu_state_draw(r, GPU_DEVICE_CLIP_DISTANCES, TOPOLOGY_STRIP_TEST, 4);
  CHECK(s.count == 1 && !s.draw[0].vs_shader_id && s.draw[0].vertex_count == 6u, "cull plane: CPU vertices (%u)",
        s.draw[0].vertex_count);
  full_quad(-1.0f, -0.5f);
  s = gpu_state_draw(r, GPU_DEVICE_CLIP_DISTANCES, TOPOLOGY_STRIP_TEST, 4);
  CHECK(s.count == 0, "cull plane, all behind: nothing drawn (%u)", s.count);
  /* Where the CPU would read stale copies of what the GPU wrote (streams,
   * textures), and for a large mesh, the vertices stay on the GPU. */
  const uint64_t resident_before = r->gpu_stats.resident_streams;
  g_state_written_va = VERTICES;
  s = gpu_state_draw(r, GPU_DEVICE_CLIP_DISTANCES, TOPOLOGY_STRIP_TEST, 4);
  g_state_written_va = 0;
  CHECK(s.count == 1 && s.draw[0].vs_shader_id && r->gpu_stats.resident_streams > resident_before,
        "cull plane, a stream the GPU wrote: GPU vertices from its mirror (%u records)", s.count);
  g_state_indexed = true;
  g_index_mod = 4u;
  s = gpu_state_draw(r, GPU_DEVICE_CLIP_DISTANCES, TOPOLOGY_LIST_TEST, CLIP_LARGE_VERTICES);
  g_index_mod = 0u;
  g_state_indexed = false;
  CHECK(s.count == 1 && s.draw[0].vs_shader_id, "cull plane, a large mesh: GPU vertices (%u records)", s.count);
  state_with(VS_CLIP_TEX_OFFSET, PS_OFFSET);
  texture_state();
  g_regs[REG_USER_CLIP_ENABLE_TEST] = 3;
  g_regs[REG_USER_CLIP_OP_TEST] = 1;
  s = gpu_state_draw(r, GPU_DEVICE_CLIP_DISTANCES, TOPOLOGY_STRIP_TEST, 4);
  CHECK(s.count == 1 && s.draw[0].vs_shader_id && strstr(g_state_vs, "@builtin(clip_distances) cd: array<f32, 1>") &&
            strstr(g_state_vs, "o.cd[0] = F(aout[177u]);"),
        "a texture-reading vertex program: GPU vertices, clipped at plane 1, not culled at plane 0");
  /* No varying to spare: five planes take two vectors. */
  static const struct { uint32_t vs, ps; const char *last; } full[] = {
      {VS_CLIP_TEX_OFFSET, PS_WIDE_LESS_OFFSET, "o.cd0[3] = F(aout[179u]);"}, {VS_CLIP_TEX_OFFSET, PS_WIDE_OFFSET, NULL}, {VS_CLIP_OFFSET, PS_WIDE_OFFSET, NULL}};
  for (uint32_t i = 0; i < sizeof(full) / sizeof(full[0]); i++) {
    state_with(full[i].vs, full[i].ps);
    texture_state();
    full_quad(1.0f, 1.0f);
    g_regs[REG_USER_CLIP_ENABLE_TEST] = 0x1f;
    s = gpu_state_draw(r, 0, TOPOLOGY_STRIP_TEST, 4);
    CHECK(s.count == 1 && (s.draw[0].vs_shader_id != 0u) == (full[i].vs == VS_CLIP_TEX_OFFSET) && !strstr(g_state_vs, "cd1") &&
              (full[i].last ? strstr(g_state_vs, full[i].last) != NULL : !strstr(g_state_vs, "cd0")),
          "clip planes past the varyings, case %u: %u varyings, vertex stage %u", i, s.draw[0].varying_count, s.draw[0].vs_shader_id);
  }
}

static void test_gpu_points(Raster3d *r) {
  state_with(VS_POINT_OFFSET, PS_POINT_OFFSET);
  vertex(0, 0.0f, 0.0f, 1, 0, 0, 8.0f);
  g_regs[REG_ATTRIBUTE_POINT_SIZE_TEST] = 1;
  g_regs[REG_POINT_SPRITE_TEST] = 1;
  g_regs[REG_POINT_SPRITE_SELECT_TEST] = POINT_SPRITE_ORIGIN_TOP_TEST;
  State_Draws s = gpu_state_draw(r, 0, TOPOLOGY_POINTS_TEST, 1);
  CHECK(s.count == 1 && !s.draw[0].vs_shader_id && s.draw[0].vertex_count == 6u && s.draw[0].varying_count == 1u &&
            strstr(g_state_ps, "F(U(fin.v0[0] * fin.pos.w))") && strstr(g_state_ps, "F(U(fin.v0[1] * fin.pos.w))"),
        "a sized point: a quad with its coordinates (%u vertices, %u varyings)", s.draw[0].vertex_count, s.draw[0].varying_count);
  /* Each corner {x, y (up), z, 1/w, s, t}: [28, 36) of 64 pixels is +-1/8. */
  bool corners = true;
  for (uint32_t i = 0; i < 6u; i++) {
    const float *v = s.vertices + 8u * i;
    corners = corners && fabsf(v[0]) == 0.125f && fabsf(v[1]) == 0.125f && v[4] == (v[0] > 0.0f ? 1.0f : 0.0f) &&
              v[5] == (v[1] < 0.0f ? 1.0f : 0.0f);
  }
  CHECK(corners, "the quad's corners and coordinates (%g %g %g %g)", (double)s.vertices[0], (double)s.vertices[1],
        (double)s.vertices[4], (double)s.vertices[5]);
  /* Points a dispatch wrote on the GPU: a one-pixel list from its mirror,
   * not quads around the guest's stale copy. By the ids drawn: a page of the
   * stream they do not reach leaves them quads. */
  static const uint32_t near_id = 3u, far_id = GPU_MIRROR_PAGE_BYTES / 32u + 1u;
  vertex(near_id, 0.0f, 0.0f, 1, 0, 0, 8.0f);
  vertex(far_id, 0.0f, 0.0f, 1, 0, 0, 8.0f);
  for (uint32_t i = 0; i < 4u; i++) {
    const uint32_t *const ids[2] = {&near_id, &far_id};
    const bool written = (i & 1u) == (i >> 1u);
    const uint64_t before = r->gpu_stats.resident_streams;
    g_index_ids = ids[i & 1u];
    g_state_indexed = true;
    g_state_written_va = VERTICES + (i >> 1u) * GPU_MIRROR_PAGE_BYTES;
    s = gpu_state_draw(r, 0, TOPOLOGY_POINTS_TEST, 1);
    g_state_written_va = 0;
    g_state_indexed = false;
    g_index_ids = NULL;
    CHECK(s.count == 1 && (s.draw[0].vs_shader_id != 0u) == written && ((s.draw[0].flags & GPU_DRAW_POINTS) != 0u) == written &&
              (r->gpu_stats.resident_streams > before) == written && (strstr(g_state_ps, "F(0x3f000000u)") != NULL) == written,
          "point %u, page %u written by the GPU: vertex stage %u, flags 0x%x", ids[i & 1u][0], i >> 1u, s.draw[0].vs_shader_id,
          s.draw[0].flags);
  }
  g_regs[REG_POINT_SPRITE_TEST] = 0;
  s = gpu_state_draw(r, 0, TOPOLOGY_POINTS_TEST, 1);
  CHECK(s.count == 1 && s.draw[0].varying_count == 0u && !strstr(g_state_ps, "fin.v0"), "no point sprites: no coordinates");
  /* A vertex program that samples textures (perhaps drawn on the GPU) keeps
   * its one-pixel point list; the coordinate there is the point's centre. */
  state_with(VS_TEX_OFFSET, PS_POINT_OFFSET);
  texture_state();
  g_regs[REG_POINT_SPRITE_TEST] = 1;
  s = gpu_state_draw(r, 0, TOPOLOGY_POINTS_TEST, 1);
  CHECK(s.count == 1 && s.draw[0].vs_shader_id && (s.draw[0].flags & GPU_DRAW_POINTS) && strstr(g_state_ps, "F(0x3f000000u)"),
        "a texture-reading vertex program: a point list, centre coordinates (flags 0x%x)", s.draw[0].flags);
}

static void test_gpu_blend_state(Raster3d *r) {
  state_with(VS_OFFSET, PS_DUAL_OFFSET);
  full_quad(1, 1);
  /* The constant alpha is the constant colour's every component. */
  static const float constant[4] = {0.125f, 0.25f, 0.75f, 0.5f};
  for (uint32_t c = 0; c < 4u; c++) set_float(REG_BLEND_CONST_TEST + c, constant[c]);
  blend_factors(FACTOR_CONST_ALPHA, FACTOR_INV_CONST_ALPHA, FACTOR_CONST_ALPHA, FACTOR_ZERO);
  State_Draws s = gpu_state_draw(r, 0, TOPOLOGY_STRIP_TEST, 4);
  bool same = s.count == 1;
  for (uint32_t c = 0; c < 4u; c++) same = same && s.draw[0].blend_constant[c] == 0x3f000000u;
  CHECK(same && s.draw[0].targets[0].color_src == GPU_BF_CONSTANT && s.draw[0].targets[0].color_dst == GPU_BF_ONE_MINUS_CONSTANT,
        "constant alpha: 0.5 in every component");
  blend_factors(FACTOR_CONST_COLOR, FACTOR_INV_CONST_COLOR, FACTOR_CONST_ALPHA, FACTOR_ZERO);
  s = gpu_state_draw(r, 0, TOPOLOGY_STRIP_TEST, 4);
  CHECK(s.count == 1 && !memcmp(s.draw[0].blend_constant, constant, sizeof(constant)), "constant colour: as it is");
  /* Dual source, with and without the device's support. */
  blend_factors(FACTOR_ONE, FACTOR_INV_SRC1_COLOR, FACTOR_SRC1_ALPHA, FACTOR_ZERO);
  s = gpu_state_draw(r, GPU_DEVICE_DUAL_SOURCE, TOPOLOGY_STRIP_TEST, 4);
  CHECK(s.count == 1 && s.draw[0].targets[0].color_src == GPU_BF_ONE &&
            s.draw[0].targets[0].color_dst == GPU_BF_ONE_MINUS_SRC1 && s.draw[0].targets[0].alpha_src == GPU_BF_SRC1_ALPHA &&
            !strncmp(g_state_ps, "enable dual_source_blending;\n", 29) && strstr(g_state_ps, "@location(0) @blend_src(1) c1: vec4<f32>") &&
            strstr(g_state_ps, "fo.c1 = bitcast<vec4<f32>>(vec4<u32>(r4, r5, r6, r7));"),
        "dual source: factors %u %u, alpha %u", s.draw[0].targets[0].color_src, s.draw[0].targets[0].color_dst,
        s.draw[0].targets[0].alpha_src);
  s = gpu_state_draw(r, 0, TOPOLOGY_STRIP_TEST, 4);
  CHECK(s.count == 1 && s.draw[0].targets[0].color_dst == GPU_BF_ONE && !strstr(g_state_ps, "blend_src"),
        "no dual source on the device: ONE");
}

static void stencil_state(uint32_t front_ref, uint32_t front_write, uint32_t back_ref, uint32_t back_write) {
  g_regs[0x3f8] = (uint32_t)(ZT >> 32);
  g_regs[0x3f9] = (uint32_t)ZT;
  g_regs[0x3fa] = ZT_Z24S8;
  g_regs[0x48a] = RT_SIZE;
  g_regs[0x48b] = RT_SIZE;
  g_regs[0x54e] = 1;
  g_regs[0x4e0] = 1;
  stencil_ops(0x4e1, OP_KEEP, OP_KEEP, OP_REPLACE, FUNC_ALWAYS);
  g_regs[0x4e5] = front_ref;
  g_regs[0x4e6] = 0xff;
  g_regs[0x4e7] = front_write;
  g_regs[0x565] = 1;
  stencil_ops(0x566, OP_KEEP, OP_KEEP, OP_REPLACE, FUNC_ALWAYS);
  g_regs[0x3d5] = back_ref;
  g_regs[0x3d6] = back_write;
  g_regs[0x3d7] = 0xff;
}

/* WebGPU has one stencil reference and one pair of masks: a record takes
 * those of the face it draws, and both faces with values of their own take
 * two records. */
static void test_gpu_stencil_faces(Raster3d *r) {
  state_with(VS_OFFSET, PS_OFFSET);
  full_quad(1, 1);
  stencil_state(1, 0x0f, 2, 0xf0);
  g_regs[REG_FRONT_FACE_TEST] = FRONT_CW_REG;
  State_Draws s = gpu_state_draw(r, 0, TOPOLOGY_STRIP_TEST, 4);
  CHECK(s.count == 2 && s.draw[0].stencil_ref == 1u && s.draw[0].stencil_write_mask == 0x0fu &&
            s.draw[0].cull_mode == GPU_CULL_BACK && s.draw[1].stencil_ref == 2u && s.draw[1].stencil_write_mask == 0xf0u &&
            s.draw[1].cull_mode == GPU_CULL_FRONT && s.draw[0].index_count == 6u && s.draw[1].index_count == 6u,
        "both faces: %u records, references %u %u, culls %u %u", s.count, s.draw[0].stencil_ref, s.draw[1].stencil_ref,
        s.draw[0].cull_mode, s.draw[1].cull_mode);
  g_regs[REG_CULL_ENABLE_TEST] = 1;
  g_regs[REG_CULL_FACE_TEST] = CULL_FRONT_REG;
  s = gpu_state_draw(r, 0, TOPOLOGY_STRIP_TEST, 4);
  CHECK(s.count == 1 && s.draw[0].stencil_ref == 2u && s.draw[0].stencil_write_mask == 0xf0u, "front culled: the back face's (%u, 0x%x)",
        s.draw[0].stencil_ref, s.draw[0].stencil_write_mask);
  g_regs[REG_CULL_FACE_TEST] = CULL_BACK_REG;
  s = gpu_state_draw(r, 0, TOPOLOGY_STRIP_TEST, 4);
  CHECK(s.count == 1 && s.draw[0].stencil_ref == 1u && s.draw[0].stencil_write_mask == 0x0fu, "back culled: the front face's");
  g_regs[REG_CULL_ENABLE_TEST] = 0;
  /* The front face only keeps: it uses neither the reference nor the write mask. */
  stencil_ops(0x4e1, OP_KEEP, OP_KEEP, OP_KEEP, FUNC_ALWAYS);
  s = gpu_state_draw(r, 0, TOPOLOGY_STRIP_TEST, 4);
  CHECK(s.count == 1 && s.draw[0].stencil_ref == 2u && s.draw[0].stencil_write_mask == 0xf0u && s.draw[0].cull_mode == GPU_CULL_NONE,
        "one face's values are enough: %u records, reference %u", s.count, s.draw[0].stencil_ref);
  /* Nor does a face with write mask 0, whatever its operations (Super Smash
   * Bros. Ultimate's title): one record, that face keeping. */
  for (uint32_t back = 0; back < 2u; back++) {
    stencil_state(1, back ? 0xff : 0, 2, back ? 0 : 0xff);
    s = gpu_state_draw(r, 0, TOPOLOGY_STRIP_TEST, 4);
    const Gpu_Rec_Stencil_Face *writes = back ? &s.draw[0].stencil_front : &s.draw[0].stencil_back,
                               *keeps = back ? &s.draw[0].stencil_back : &s.draw[0].stencil_front;
    CHECK(s.count == 1 && s.draw[0].stencil_ref == (back ? 1u : 2u) && s.draw[0].stencil_write_mask == 0xffu &&
              s.draw[0].cull_mode == GPU_CULL_NONE && writes->pass == GPU_SOP_REPLACE && keeps->pass == GPU_SOP_KEEP,
          "write mask 0 on face %u: %u records, reference %u, mask 0x%x", back, s.count, s.draw[0].stencil_ref,
          s.draw[0].stencil_write_mask);
  }
  stencil_state(1, 0x0f, 2, 0xf0);
  /* Triangles transformed on the CPU: a record per run of one facing, in order. */
  stencil_ops(0x4e1, OP_KEEP, OP_KEEP, OP_REPLACE, FUNC_ALWAYS);
  static const uint8_t corners[9] = {0, 1, 2, 0, 2, 1, 0, 1, 2}; /* clockwise (front), back, front */
  for (uint32_t i = 0; i < 9u; i++) vertex(i, corners[i] == 1u ? 1.0f : -1.0f, corners[i] == 2u ? 1.0f : -1.0f, 1, 0, 0, 1);
  const bool saved = r->cpu_vertices;
  r->cpu_vertices = true;
  s = gpu_state_draw(r, 0, TOPOLOGY_LIST_TEST, 9);
  r->cpu_vertices = saved;
  CHECK(s.count == 3 && s.draw[0].stencil_ref == 1u && s.draw[1].stencil_ref == 2u && s.draw[2].stencil_ref == 1u &&
            s.draw[0].vertex_count == 3u && s.draw[1].vertex_count == 3u,
        "CPU vertices: %u records, references %u %u %u", s.count, s.draw[0].stencil_ref, s.draw[1].stencil_ref,
        s.draw[2].stencil_ref);
}

/* Points and lines have no faces: never culled, whichever way their quads
 * wind, always the front face's stencil state, no FILL polygon offset. */
#define TOPOLOGY_LINES_TEST 1u
#define TOPOLOGY_LINE_STRIP_TEST 3u
#define REG_POLY_OFFSET_FILL_TEST 0x372u
static void zeta_test_state(void) { /* a depth target, tested ALWAYS and written */
  g_regs[0x3f8] = (uint32_t)(ZT >> 32);
  g_regs[0x3f9] = (uint32_t)ZT;
  g_regs[0x3fa] = ZT_Z24S8;
  g_regs[0x48a] = RT_SIZE;
  g_regs[0x48b] = RT_SIZE;
  g_regs[0x54e] = 1;
  g_regs[0x4b3] = 1;
  g_regs[0x4ba] = 1;
  g_regs[0x4c3] = FUNC_ALWAYS;
}

static void test_points_and_lines_have_no_faces(Raster3d *r) {
  static const uint32_t fronts[2] = {FRONT_CW_REG, FRONT_CCW_REG}, topologies[3] = {TOPOLOGY_POINTS_TEST, TOPOLOGY_LINES_TEST,
                                                                                    TOPOLOGY_LINE_STRIP_TEST};
  for (uint32_t i = 0; i < 12u; i++) {
    const uint32_t front = fronts[i & 1u], topology = topologies[i >> 2u];
    const bool cull_front = (i & 2u) != 0;
    state_with(VS_OFFSET, PS_OFFSET);
    zeta_test_state();
    stencil_state(1, 0xff, 2, 0xff);
    set_float(REG_POINT_SIZE_TEST, 8.0f);
    g_regs[REG_CULL_ENABLE_TEST] = 1;
    g_regs[REG_CULL_FACE_TEST] = cull_front ? CULL_FRONT_REG : CULL_BACK_REG;
    g_regs[REG_FRONT_FACE_TEST] = front;
    g_regs[REG_POLY_OFFSET_FILL_TEST] = 1;
    set_float(0x56f, 64.0f); /* SET_DEPTH_BIAS */
    raster3d_begin_submission(r);
    clear_to(r, 0, 0, 0, 0);
    vertex(0, 0.0f, 0.0f, 1, 0, 0, 1);
    vertex(1, 0.5f, 0.0f, 1, 0, 0, 1);
    draw_arrays(r, topology, 2);
    raster3d_flush(r, &k_mem);
    const uint32_t drawn = red_pixels(), z = depth24_at(33, 32);
    const uint8_t stencil = g_gpu[(ZT - GPU_BASE) + block_linear_offset(33u * 4u, 32, RT_SIZE * 4u, 0)];
    CHECK(drawn >= 15u && stencil == 1u && z >= 0x7ffffeu && z <= 0x800001u,
          "topology %u, front 0x%x, cull front %d: %u pixels, stencil %u, depth %06x", topology, front, cull_front, drawn, stencil, z);
    const State_Draws s = gpu_state_draw(r, 0, topology, 2);
    CHECK(s.count == 1 && s.draw[0].vertex_count == (topology == TOPOLOGY_POINTS_TEST ? 12u : 6u) && s.draw[0].stencil_ref == 1u &&
              s.draw[0].depth_bias == 0,
          "... on the GPU: %u records, %u vertices, stencil reference %u, depth bias %d", s.count, s.draw[0].vertex_count,
          s.draw[0].stencil_ref, s.draw[0].depth_bias);
  }
  /* A one-pixel point list: WebGPU refuses a pipeline with a bias on points. */
  set_float(REG_POINT_SIZE_TEST, 1.0f);
  const State_Draws s = gpu_state_draw(r, 0, TOPOLOGY_POINTS_TEST, 2);
  CHECK(s.count == 1 && (s.draw[0].flags & GPU_DRAW_POINTS) && s.draw[0].depth_id && s.draw[0].depth_bias == 0 &&
            s.draw[0].cull_mode == GPU_CULL_NONE,
        "a point list has no depth bias (%d)", s.draw[0].depth_bias);
  full_quad(1, 1);
  const State_Draws t = gpu_state_draw(r, 0, TOPOLOGY_STRIP_TEST, 4);
  CHECK(t.count == 1 && t.draw[0].depth_bias == 64, "triangles keep theirs (%d)", t.draw[0].depth_bias);
}

/* A draw with its pixel stage off writes depth and stencil, no colour; with
 * neither to write it is skipped. SET_RASTER_ENABLE 0 draws nothing. */
static void test_no_pixel_stage(Raster3d *r) {
  for (uint32_t discard = 0; discard < 2u; discard++) {
    state_with(VS_OFFSET, PS_OFFSET);
    zeta_test_state();
    memset(g_gpu + (ZT - GPU_BASE), 0xff, RT_SIZE * RT_SIZE * 4u);
    raster3d_begin_submission(r);
    clear_to(r, 0, 0, 1, 1);
    full_quad(1, 1);
    g_regs[0x800 + 16u * 5u] &= ~1u; /* the pixel stage */
    g_regs[REG_RASTER_ENABLE_TEST] = !discard;
    const uint64_t skipped = r->stats.skipped_draws;
    draw_arrays(r, TOPOLOGY_STRIP_TEST, 4);
    raster3d_flush(r, &k_mem);
    const uint32_t z = depth24_at(20, 20);
    CHECK(discard ? z == 0xffffffu : z >= 0x7ffffeu && z <= 0x800001u, "no pixel program, discard %u: depth %06x", discard, z);
    CHECK(rgba_is(pixel(RT, false, 20, 20), 0, 0, 255, 255) && r->stats.skipped_draws == skipped, "... and the colour stays");
    const State_Draws s = gpu_state_draw(r, 0, TOPOLOGY_STRIP_TEST, 4);
    CHECK(s.count == !discard, "... on the GPU: %u records", s.count);
    if (discard) continue;
    CHECK(s.draw[0].target_count == 0u && s.draw[0].depth_id && s.draw[0].depth_write && s.draw[0].vs_shader_id &&
              strstr(g_state_ps, "@fragment") && !strstr(g_state_ps, "FOut"),
          "... with a depth target alone (%u targets)", s.draw[0].target_count);
    g_regs[0x4ba] = 0; /* depth tested, not written */
    draw_arrays(r, TOPOLOGY_STRIP_TEST, 4);
    CHECK(r->stats.skipped_draws == skipped + 1u, "nothing to write: skipped");
    stencil_state(3, 0xff, 3, 0xff);
    draw_arrays(r, TOPOLOGY_STRIP_TEST, 4);
    raster3d_flush(r, &k_mem);
    CHECK(g_gpu[ZT - GPU_BASE] == 3u && r->stats.skipped_draws == skipped + 1u, "stencil alone is written (%u)", g_gpu[ZT - GPU_BASE]);
  }
  /* With the pixel stage on, discard as well. */
  state_with(VS_OFFSET, PS_OFFSET);
  raster3d_begin_submission(r);
  clear_to(r, 0, 0, 1, 1);
  g_regs[REG_RASTER_ENABLE_TEST] = 0;
  draw_arrays(r, TOPOLOGY_STRIP_TEST, 4);
  raster3d_flush(r, &k_mem);
  CHECK(red_pixels() == 0u, "rasterizer discard: no colour (%u)", red_pixels());
}

/* A fixed-point target the GPU keeps as floats takes its colours clamped by
 * the program, and its clear colour clamped; others' programs do not change. */
static void test_gpu_fixed_as_float(Raster3d *r) {
  static const struct {
    uint32_t format;
    bool unorm, snorm;
    float cleared[2]; /* from 4 and -4 */
  } cases[] = {{0xDA, true, false, {1.0f, 0.0f}},    /* RG16_UNORM */
               {0xDB, false, true, {1.0f, -1.0f}},   /* RG16_SNORM */
               {0xDE, false, false, {4.0f, -4.0f}},  /* RG16_FLOAT */
               {0xD5, false, false, {1.0f, 0.0f}}};  /* RGBA8_UNORM: the GPU clamps it */
  static const float colour[4] = {4.0f, -4.0f, 0.0f, 1.0f};
  for (uint32_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    g_rt_format = cases[i].format;
    state_with(VS_OFFSET, PS_OFFSET);
    full_quad(1, 1);
    g_state_clear = colour;
    const State_Draws s = gpu_state_draw(r, 0, TOPOLOGY_STRIP_TEST, 4);
    g_state_clear = NULL;
    CHECK(s.count == 1 && (strstr(g_state_ps, "vec4<u32>(U(sat(F(") != NULL) == cases[i].unorm &&
              (strstr(g_state_ps, "vec4<u32>(U(select(clamp(F(") != NULL) == cases[i].snorm,
          "format 0x%x: colours clamped by the program", cases[i].format);
    float cleared[2];
    memcpy(cleared, s.clear.color, sizeof(cleared));
    CHECK(cleared[0] == cases[i].cleared[0] && cleared[1] == cases[i].cleared[1], "format 0x%x: cleared to %g %g", cases[i].format,
          (double)cleared[0], (double)cleared[1]);
  }
  g_rt_format = 0xD5;
}

/* A buffer texture: one row of up to 2^32 texels. The CPU reads it as it
 * is; the GPU's copy is folded into rows a 2D texture can have, its whole
 * width in WGSL_TEXP_SIZE. */
static void test_buffer_texture(Raster3d *r) {
  uint8_t sph[SM_SPH_BYTES];
  memset(sph, 0, sizeof(sph));
  const uint32_t sph0 = (5u << 10) | (3u << 5) | 2u;
  memcpy(sph, &sph0, 4);
  sph[0x48] = 0x0f; /* RT0 rgba */
  const uint64_t tld = (0xdc38ull << 48) | GUARD | (15ull << 31) | (0xffull << 20) | (4ull << 8) | 0u; /* 1D, level 0 */
  const uint64_t code[] = {MOV32I(4, BUFFER_TEXEL), tld, EXIT()};
  write_program(PS_BUFFER_OFFSET, sph, code, 3);
  memset(g_gpu + (BUFFER_TEXELS - GPU_BASE), 0, BUFFER_WIDTH * 4u);
  put32(BUFFER_TEXELS + 4u * BUFFER_TEXEL, 0xff40c020u);
  g_tic_buffer = true;
  base_state(RT, false, PS_BUFFER_OFFSET);
  raster3d_begin_submission(r);
  texture_state();
  vertex(0, -1.0f, -1.0f, 0, 0, 0, 0);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 0);
  vertex(2, -1.0f, 1.0f, 0, 1, 0, 0);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 10, 10), 0x20, 0xc0, 0x40, 0xff), "texel %u of a buffer texture: %08x", BUFFER_TEXEL,
        *(const uint32_t *)(const void *)pixel(RT, false, 10, 10));
  g_gpu_textured = true;
  g_ps_override = PS_BUFFER_OFFSET;
  const uint32_t rows = (BUFFER_WIDTH + WGSL_BUFFER_ROW - 1u) / WGSL_BUFFER_ROW, tail = BUFFER_WIDTH % WGSL_BUFFER_ROW;
  for (uint32_t c = 0; c < 2u; c++) {
    /* RGBA8 as it is, then R32 UINT as four words a texel. */
    if (c) g_tic_word0 = 0x0fu | (4u << 7) | (4u << 10) | (4u << 13) | (4u << 16) | (2u << 19);
    Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
    uint32_t size = 0;
    memcpy(&size, g_seen_data + 4u * (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEXP_SIZE), sizeof(size));
    CHECK(seen.count == 1u && seen.last_texture_format == (c ? GPU_FMT_RGBA32_UINT : GPU_FMT_RGBA8_UNORM) &&
              seen.last_texture_width == WGSL_BUFFER_ROW && seen.last_texture_height == rows && size == BUFFER_WIDTH,
          "a wide buffer on the GPU: %ux%u, format %u, size word %u", seen.last_texture_width, seen.last_texture_height,
          seen.last_texture_format, size);
    CHECK(seen.last_write.y == rows - 1u && seen.last_write.width == tail && seen.last_write.height == 1u &&
              seen.last_write.bytes_per_row == tail * (c ? 16u : 4u) && seen.samplers == 0u,
          "its last row: %u texels at %u", seen.last_write.width, seen.last_write.y);
  }
  g_tic_word0 = 0;
  g_ps_override = 0;
  g_gpu_textured = false;
  g_tic_buffer = false;
}

/* The registers that say which layer a draw or a clear goes to, colour and
 * depth, and the viewport a vertex program picks. */
#define REG_RT_BASE_LAYER_TEST 0x208u /* SET_COLOR_TARGET_LAYER(0) */
#define REG_ZT_ARRAY_PITCH_TEST 0x3fcu
#define REG_ZT_SIZE_C_TEST 0x48cu /* layers; bit 16: not an array */
#define REG_ZT_LAYER_TEST 0x5e7u
#define REG_RT_LAYER_TEST 0x573u /* layer; bit 16: the program's */
#define RT_LAYER_FROM_PROGRAM_TEST (1u << 16)
#define ZT_NOT_AN_ARRAY_TEST (1u << 16)
#define ZT_ZF32 0x0au
#define ZT_LAYER_BYTES (RT_SIZE * RT_SIZE * 4u) /* four GOBs by eight, blocks one GOB high */
#define CLEAR_DEPTH_TEST 1u
#define VS_VIEWPORT_OFFSET 0x263800u /* viewport index = the instance id */
static float depth_at(uint32_t layer, uint32_t x, uint32_t y) {
  float z;
  memcpy(&z, g_gpu + (ZT - GPU_BASE) + layer * ZT_LAYER_BYTES + block_linear_offset(x * 4u, y, RT_SIZE * 4u, 0), sizeof(z));
  return z;
}
static void depth_layers(uint32_t layers) {
  g_regs[0x3f8] = (uint32_t)(ZT >> 32);
  g_regs[0x3f9] = (uint32_t)ZT;
  g_regs[0x3fa] = ZT_ZF32;
  g_regs[0x48a] = RT_SIZE;
  g_regs[0x48b] = RT_SIZE;
  g_regs[REG_ZT_SIZE_C_TEST] = layers;
  g_regs[REG_ZT_ARRAY_PITCH_TEST] = ZT_LAYER_BYTES / 4u;
  g_regs[0x54e] = 1;       /* zeta enabled */
  g_regs[0x4b3] = 1;       /* depth test on */
  g_regs[0x4ba] = 1;       /* depth write on */
  g_regs[0x4c3] = 0x201u;  /* less */
}
static void depth_clear(Raster3d *r, uint32_t layer, float z) {
  memcpy(&g_regs[0x364], &z, 4);
  raster3d_clear(r, g_regs, &k_mem, CLEAR_DEPTH_TEST | (layer << CLEAR_LAYER_SHIFT_TEST));
}
static void layered_state(uint32_t vs, uint32_t ps) {
  g_vs_offset = vs;
  base_state(RT, false, ps);
  g_vs_offset = VS_OFFSET;
  g_regs[REG_RT_LAYERS_TEST] = 2u;
  g_regs[REG_RT_ARRAY_PITCH_TEST] = RT_LAYER_BYTES / 4u;
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1); /* the whole viewport, red, at depth 0.5 */
  vertex(1, 3.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 3.0f, 1, 0, 0, 1);
}
static void clear_layers(Raster3d *r) { /* blue */
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  raster3d_clear(r, g_regs, &k_mem, 0x3cu | (1u << CLEAR_LAYER_SHIFT_TEST));
}
static bool layer_is_red(uint32_t layer) { return rgba_is(pixel(RT + layer * RT_LAYER_BYTES, false, 10, 10), 255, 0, 0, 255); }
static bool layer_is_blue(uint32_t layer) { return rgba_is(pixel(RT + layer * RT_LAYER_BYTES, false, 10, 10), 0, 0, 255, 255); }

static void test_target_layers(Raster3d *r) {
  /* A shadow map's layers: depth alone, each cleared and drawn by itself. */
  layered_state(VS_LAYER_OFFSET, PS_OFFSET);
  depth_layers(2u);
  g_regs[0x487] = 0; /* CT_SELECT: no colour target */
  raster3d_begin_submission(r);
  depth_clear(r, 0, 1.0f);
  depth_clear(r, 1, 0.75f);
  raster3d_flush(r, &k_mem);
  CHECK(depth_at(0, 10, 10) == 1.0f && depth_at(1, 10, 10) == 0.75f, "depth clears: %f in layer 0, %f in layer 1",
        (double)depth_at(0, 10, 10), (double)depth_at(1, 10, 10));
  depth_clear(r, 2, 0.0f); /* past the last: nothing */
  draw_instance(r, 1);
  raster3d_flush(r, &k_mem);
  CHECK(depth_at(0, 10, 10) == 1.0f && depth_at(1, 10, 10) == 0.5f, "depth only, layer 1: %f in layer 0, %f in layer 1",
        (double)depth_at(0, 10, 10), (double)depth_at(1, 10, 10));
  /* Colour and depth: each layer tests its own depth. */
  layered_state(VS_LAYER_OFFSET, PS_OFFSET);
  depth_layers(2u);
  raster3d_begin_submission(r);
  clear_layers(r);
  depth_clear(r, 0, 0.0f); /* nothing passes in layer 0 */
  depth_clear(r, 1, 1.0f);
  draw_instance(r, 1);
  draw_instance(r, 0);
  raster3d_flush(r, &k_mem);
  CHECK(layer_is_red(1) && layer_is_blue(0), "colour and depth: layer 1 passes its own test, layer 0 fails its own");
  CHECK(depth_at(0, 10, 10) == 0.0f && depth_at(1, 10, 10) == 0.5f, "colour and depth: layer 1's depth written");
  /* A depth target that is no array is every layer's. */
  g_regs[REG_ZT_SIZE_C_TEST] = 1u | ZT_NOT_AN_ARRAY_TEST;
  clear_layers(r);
  depth_clear(r, 0, 1.0f);
  draw_instance(r, 1);
  raster3d_flush(r, &k_mem);
  CHECK(layer_is_red(1) && layer_is_blue(0) && depth_at(0, 10, 10) == 0.5f, "one depth target for every layer");
  /* The base layers: a framebuffer whose attachments are layer 1. */
  layered_state(VS_OFFSET, PS_OFFSET);
  depth_layers(2u);
  raster3d_begin_submission(r);
  clear_layers(r);
  depth_clear(r, 0, 0.0f);
  g_regs[REG_RT_BASE_LAYER_TEST] = 1u;
  g_regs[REG_ZT_LAYER_TEST] = 1u;
  depth_clear(r, 0, 1.0f); /* its layer 0: layer 1 of the array */
  draw_instance(r, 0);
  raster3d_flush(r, &k_mem);
  CHECK(layer_is_red(1) && layer_is_blue(0), "base layer 1: the draw's layer 0 is layer 1");
  CHECK(depth_at(0, 10, 10) == 0.0f && depth_at(1, 10, 10) == 0.5f, "base layer 1: so is the depth's (%f, %f)",
        (double)depth_at(0, 10, 10), (double)depth_at(1, 10, 10));
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  raster3d_flush(r, &k_mem);
  CHECK(layer_is_blue(1), "base layer 1: a clear's layer 0 too");
  /* LAYERS counts from the first layer: base 1 + layer 1 of 2 is past it,
   * so the draw goes to the view's layer 0, layer 1 of the array. */
  g_regs[0x4b3] = 0;
  g_regs[0x801 + 16u * 1u] = VS_LAYER_OFFSET;
  draw_instance(r, 1);
  raster3d_flush(r, &k_mem);
  CHECK(layer_is_blue(0) && !layer_is_blue(1), "base layer 1, layer 1 of 2: the view's layer 0");
  /* SET_RT_LAYER names the layer, or leaves it to the program. */
  layered_state(VS_OFFSET, PS_OFFSET);
  raster3d_begin_submission(r);
  clear_layers(r);
  g_regs[REG_RT_LAYER_TEST] = 1u;
  draw_instance(r, 0);
  raster3d_flush(r, &k_mem);
  CHECK(layer_is_red(1) && layer_is_blue(0), "SET_RT_LAYER 1: layer 1");
  layered_state(VS_LAYER_OFFSET, PS_OFFSET);
  clear_layers(r);
  g_regs[REG_RT_LAYER_TEST] = 1u | RT_LAYER_FROM_PROGRAM_TEST;
  draw_instance(r, 0);
  raster3d_flush(r, &k_mem);
  CHECK(layer_is_red(0) && layer_is_blue(1), "SET_RT_LAYER from the program: its layer 0");
  /* A clear of a volume's slice: one GOB stack apart inside a block. */
  base_state(VOLUME_RT, true, PS_OFFSET);
  g_regs[0x205] |= (2u << 8) | (1u << 16); /* blocks four deep; the third dimension is depth */
  g_regs[REG_RT_LAYERS_TEST] = 4u;
  memset(g_gpu + (VOLUME_RT - GPU_BASE), 0, GPU_BYTES - (VOLUME_RT - GPU_BASE));
  raster3d_begin_submission(r);
  const float one = 1.0f;
  memcpy(&g_regs[0x360], &one, 4);
  memcpy(&g_regs[0x363], &one, 4);
  raster3d_clear(r, g_regs, &k_mem, 0x3cu | (1u << CLEAR_LAYER_SHIFT_TEST));
  raster3d_flush(r, &k_mem);
  const uint8_t *slice0 = g_gpu + (VOLUME_RT - GPU_BASE) + block_linear_offset_d(10u * 4u, 10u, RT_SIZE * 4u, 1u, 2u);
  CHECK(rgba_is(slice0 + ((size_t)GOB_TEST_BYTES << 1), 255, 0, 0, 255) && slice0[0] == 0, "a clear of slice 1 of a volume");
}

/* The same in GPU mode: a depth-only layered draw's record names a depth
 * target of its own per layer, as do the clears. */
static void test_gpu_target_layers(Raster3d *r) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  layered_state(VS_LAYER_OFFSET, PS_OFFSET);
  depth_layers(2u);
  g_regs[0x487] = 0; /* no colour target */
  raster3d_begin_submission(r);
  uint32_t depth_id[2];
  for (uint32_t layer = 0; layer < 2u; layer++) {
    draw_instance(r, layer);
    raster3d_flush(r, &k_mem);
    gpu_stream_publish(&stream);
    stream_drain(&seen);
    depth_id[layer] = seen.last.depth_id;
  }
  CHECK(seen.count == 2u && depth_id[0] && depth_id[1] && depth_id[0] != depth_id[1], "GPU: a depth target per layer (%x, %x, %u draws)",
        depth_id[0], depth_id[1], seen.count);
  uint64_t at = 0;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++)
    if (r->gpu_surfaces[i].in_use && r->gpu_surfaces[i].id == depth_id[1]) at = r->gpu_surfaces[i].address;
  CHECK(at == ZT + ZT_LAYER_BYTES, "GPU: layer 1's lies one ARRAY_PITCH on");
  raster3d_set_gpu(r, NULL);
}

/* A depth pyramid (ZF32 targets sampled as R32F): a texture of two levels,
 * each copied whole. */
static void test_gpu_depth_chain(Raster3d *r) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  raster3d_gpu_forget(r);
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  raster3d_begin_submission(r);
  for (uint32_t v = 0; v < 2u; v++) {
    layered_state(VS_OFFSET, PS_OFFSET);
    depth_layers(1u);
    g_regs[0x487] = 0; /* no colour target */
    g_regs[0x3f8] = (uint32_t)((RT_BL + k_pyramid_offset[v]) >> 32);
    g_regs[0x3f9] = (uint32_t)(RT_BL + k_pyramid_offset[v]);
    g_regs[0x48a] = g_regs[0x48b] = RT_SIZE >> v;
    draw_instance(r, 0);
  }
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(seen.count == 2u, "depth chain: %u levels drawn", seen.count);
  g_gpu_textured = true;
  g_tic_word0 = TIC_R32F;
  g_tic_rt_bl_width = RT_SIZE;
  g_tic_rt_bl_levels = 2u;
  seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.copies == 2u && seen.copy_levels == 3u && seen.last_texture_levels == 2u &&
            seen.last_texture_format == GPU_FMT_DEPTH32F && seen.last_copy.dst_rect[2] == (int32_t)(RT_SIZE / 2u),
        "depth chain: %u copies, levels %x of %u, format %u", seen.copies, seen.copy_levels, seen.last_texture_levels,
        seen.last_texture_format);
  g_tic_rt_bl_levels = 0;
  g_tic_rt_bl_width = 0;
  g_tic_word0 = 0;
  g_gpu_textured = false;
  raster3d_gpu_forget(r);
}

/* A program that writes the viewport index: its instances are one record
 * unless a viewport it could pick differs from viewport 0. */
#define VS_VIEWPORT_ZERO_OFFSET 0x263400u /* viewport index = RZ */
#define RZ_TEST 255u
#define VIEWPORTS_TEST 16u
static uint32_t viewport_records(Raster3d *r, Gpu_Stream *stream) {
  for (uint32_t i = 0; i < 3u; i++) draw_methods(i, 3);
  return submit_methods(r, stream).count;
}
static void copy_viewports(void) { /* viewport 0's, in every other */
  for (uint32_t v = 1; v < VIEWPORTS_TEST; v++) {
    memcpy(&g_regs[0x280 + 8u * v], &g_regs[0x280], 8u * sizeof(uint32_t));
    memcpy(&g_regs[0x300 + 4u * v], &g_regs[0x300], 4u * sizeof(uint32_t));
    memcpy(&g_regs[0x380 + 4u * v], &g_regs[0x380], 3u * sizeof(uint32_t));
  }
}
static void test_gpu_viewport_merge(Raster3d *r) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  const bool pool_was_off = r->no_vertex_pool, cpu_vertices = r->cpu_vertices, no_pull = r->no_vertex_pull;
  r->no_vertex_pool = true;
  r->cpu_vertices = r->no_vertex_pull = false;
  raster3d_set_gpu(r, &stream);
  uint8_t sph[SM_SPH_BYTES];
  memset(sph, 0, sizeof(sph));
  const uint32_t sph0 = (1u << 10) | (3u << 5) | 1u;
  memcpy(sph, &sph0, 4);
  sph[0x18] = 0xff; /* inputs: generic 0 and 1 */
  sph[0x35] = 0xf0; /* outputs: position */
  sph[0x36] = 0x0f; /* outputs: generic 0 */
  const uint64_t zero[] = {ALD(0, 0x80, 4), AST(0, 0x70, 4), ALD(4, 0x90, 4), AST(4, 0x80, 4), AST(RZ_TEST, 0x68, 1), EXIT()};
  write_program(VS_VIEWPORT_ZERO_OFFSET, sph, zero, 6);
  layered_state(VS_VIEWPORT_OFFSET, PS_OFFSET);
  g_regs[0x300] = g_regs[0x301] = RT_SIZE << 16;
  g_regs[0x380] = 1u;
  g_regs[0x381] = g_regs[0x382] = RT_SIZE << 16;
  uint32_t n = viewport_records(r, &stream);
  CHECK(n == 1u, "viewport 0 alone set up: %u records", n);
  /* Their scissors as a driver leaves them at first: still never set up. */
  for (uint32_t v = 1; v < VIEWPORTS_TEST; v++) {
    g_regs[0x380 + 4u * v] = 1u;
    g_regs[0x381 + 4u * v] = g_regs[0x382 + 4u * v] = 0xffffu << 16;
  }
  n = viewport_records(r, &stream);
  CHECK(n == 1u, "viewports 1-15 without a transform: %u records", n);
  copy_viewports();
  n = viewport_records(r, &stream);
  CHECK(n == 1u, "every viewport the same: %u records", n);
  g_regs[0x380 + 4u * 15u] = 0; /* the last one: no scissor */
  n = viewport_records(r, &stream);
  CHECK(n == 3u, "viewport 15's scissor differs: %u records", n);
  copy_viewports();
  g_regs[0x300 + 4u] = (RT_SIZE / 2u) << 16;
  n = viewport_records(r, &stream);
  CHECK(n == 3u, "viewport 1's clip rectangle differs: %u records", n);
  g_regs[0x801 + 16u * 1u] = VS_VIEWPORT_ZERO_OFFSET;
  n = viewport_records(r, &stream);
  CHECK(n == 1u, "a program that always stores index 0: %u records", n);
  /* The transform off: x and y of its registers are not read. */
  g_regs[0x801 + 16u * 1u] = VS_VIEWPORT_OFFSET;
  copy_viewports();
  g_regs[0x64b] = 0;
  g_regs[0x288] = ONE_F32;
  n = viewport_records(r, &stream);
  CHECK(n == 1u, "transform off, viewport 1's scale differs: %u records", n);
  g_regs[0x64b] = 1;
  n = viewport_records(r, &stream);
  CHECK(n == 3u, "transform on: %u records", n);
  r->no_vertex_pool = pool_was_off;
  r->cpu_vertices = cpu_vertices;
  r->no_vertex_pull = no_pull;
  raster3d_set_gpu(r, NULL);
}

/* Stream output as a dispatch (version 30): the vertex program runs on the
 * GPU over the vertex pool, guest memory keeps its bytes, later draws read
 * the vertices from the pool, and what the guest changes beside them goes up
 * alone. The records go to VOLAND_SO_VECTORS (a directory) with the vertices
 * the interpreter makes of the same draws: tools/stream-out-vectors.mjs runs
 * them on WebGPU and compares. */
#define SO_GPU_POINTS 100u
#define SO_GPU_FIRST 3u
#define SO_GPU_OUT0 (GPU_BASE + 0x1ffe04u) /* 508 bytes, then across a chunk's end: two places */
#define SO_GPU_OUT1 (GPU_BASE + 0x260104u)
#define SO_GPU_STRIDE0 12u
#define SO_GPU_STRIDE1 20u
#define SO_GPU_CBUF_WORD 0x20u
#define SO_GPU_VS 0x3c00u
#define SO_GPU_SHORT 60u          /* vertices of a shorter stream output: past the first page */
#define SO_GPU_PAGES_VA (GPU_BASE + 0x200000u)
#define SO_GPU_PAGES 0x10u       /* pages to stream into, one after another */
#define SO_GPU_KEEP_FRAMES 9u    /* past raster3d.c's VPOOL_OUT_KEEP_FRAMES */
static void so_gpu_draw_points(Raster3d *r, uint32_t points) {
  Raster3d_Draw d;
  memset(&d, 0, sizeof(d));
  d.kind = RASTER_DRAW_ARRAYS;
  d.first = SO_GPU_FIRST;
  d.count = points; /* topology 0: points */
  raster3d_draw(r, g_regs, &g_bindings, &k_mem, &d);
}

static void so_gpu_draw(Raster3d *r) { so_gpu_draw_points(r, SO_GPU_POINTS); }

static void so_gpu_submit(Raster3d *r, Gpu_Stream *stream, Seen_Draw *seen) {
  memset(seen, 0, sizeof(*seen));
  gpu_stream_publish(stream);
  stream_drain(seen);
  raster3d_begin_submission(r);
}

/* A vertex stream too long for a slot of the pool (1.5 MiB) is kept in a run
 * of them: its pages go up once, then only what changed, and the draws do
 * not carry it. One with vertices only a dispatch wrote stays out. */
#define RUN_STRIDE 0xffcu
#define RUN_VERTICES 414u
#define RUN_VA (GPU_BASE + 0x1010u)
#define RUN_OUT_VA (GPU_BASE + 0x180100u) /* in the run's second slot; the vertices streamed there fit its page */
#define RUN_FAR_VA (GPU_BASE + 0x10000000u) /* nothing is mapped there: a run is taken, its pages cannot be read */
#define RUN_FAR_STEP 0x400000u
#define RUN_MANY 45u     /* runs of two slots, for a pool of 80 */
#define RUN_PRESENTS 60u /* raster3d.c's VPOOL_GROW_PRESENTS */
static void run_state(uint64_t va) {
  base_state(RT, false, PS_OFFSET);
  g_regs[REG_SO_ENABLE] = 0u;
  g_regs[0x801 + 16u * 1u] = g_vs_offset;
  g_regs[0x700] = RUN_STRIDE | (1u << 12);
  g_regs[0x701] = (uint32_t)(va >> 32);
  g_regs[0x702] = (uint32_t)va;
  g_regs[0x458] = g_regs[0x459] = (0x02u << 21) | (7u << 27); /* xyz32f */
}

static void test_vertex_pool_run(Raster3d *r) {
  static uint8_t saved[GPU_BYTES];
  memcpy(saved, g_gpu, sizeof(saved));
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  const bool pool_was_off = r->no_vertex_pool, cpu_vertices = r->cpu_vertices, no_pull = r->no_vertex_pull;
  r->no_vertex_pool = r->cpu_vertices = r->no_vertex_pull = false;
  raster3d_set_gpu(r, &stream);
  run_state(RUN_VA);
  raster3d_begin_submission(r);
  const uint32_t bytes = (RUN_VERTICES - 1u) * RUN_STRIDE + 12u;
  const uint32_t pages = (uint32_t)((RUN_VA + bytes - 1u) / 0x1000u - RUN_VA / 0x1000u + 1u);
  Raster3d_Gpu_Stats before = r->gpu_stats;
  draw_arrays(r, 4, RUN_VERTICES);
  so_gpu_submit(r, &stream, &seen);
  uint32_t vsi[WGSL_VSI_WORDS];
  memcpy(vsi, g_seen_data + 4u * WGSL_DRAW_VS_INPUTS, sizeof(vsi));
  const uint32_t place = vsi[0];
  CHECK(seen.count == 1u && (vsi[1] & WGSL_VSI_RESIDENT) &&
            r->gpu_stats.vpool_upload_bytes - before.vpool_upload_bytes == pages * 0x1000u &&
            r->gpu_stats.vpool_runs > before.vpool_runs && r->gpu_stats.inline_crossing == before.inline_crossing,
        "vertex pool run: resident %u, %llu bytes of %u pages up, %llu inline", vsi[1] & WGSL_VSI_RESIDENT,
        (unsigned long long)(r->gpu_stats.vpool_upload_bytes - before.vpool_upload_bytes), pages,
        (unsigned long long)(r->gpu_stats.inline_crossing - before.inline_crossing));
  CHECK(g_seen_buffer_write.offset == place - (uint32_t)(RUN_VA % 0x1000u) + (pages - 1u) * 0x1000u,
        "vertex pool run: its pages lie one after another (the last at %u, the stream at %u)", g_seen_buffer_write.offset, place);
  /* The next submission, and a range within it: nothing goes up. */
  draw_arrays(r, 4, RUN_VERTICES);
  so_gpu_submit(r, &stream, &seen);
  CHECK(seen.count == 1u && seen.buffer_writes == 0u, "vertex pool run: unchanged, %u uploads", seen.buffer_writes);
  /* A word past the first slot's end changes: its page alone. */
  const uint64_t late = RUN_VA + (uint64_t)(RUN_VERTICES - 1u) * RUN_STRIDE;
  put32(late, 0x3f000000u);
  draw_arrays(r, 4, RUN_VERTICES);
  so_gpu_submit(r, &stream, &seen);
  CHECK(seen.count == 1u && seen.buffer_writes == 1u && g_seen_buffer_write.offset == place - (uint32_t)(RUN_VA % 0x1000u) + (pages - 1u) * 0x1000u,
        "vertex pool run: %u uploads for a changed word, at %u", seen.buffer_writes, g_seen_buffer_write.offset);
  /* Changed again, and once more between the page's hash and its copy: what
   * went up counts, so the bytes it was hashed with go up when they are back. */
  put32(late, 0x3f400000u);
  g_late_write = late;
  draw_arrays(r, 4, RUN_VERTICES);
  so_gpu_submit(r, &stream, &seen);
  CHECK(!g_late_write && seen.buffer_writes == 1u, "vertex pool run: %u uploads for a page written while it was checked", seen.buffer_writes);
  put32(late, 0x3f400000u);
  draw_arrays(r, 4, RUN_VERTICES);
  so_gpu_submit(r, &stream, &seen);
  CHECK(seen.buffer_writes == 1u, "vertex pool run: %u uploads once it is as it was hashed", seen.buffer_writes);
  put32(late, 0x3f000000u);
  draw_arrays(r, 4, RUN_VERTICES);
  so_gpu_submit(r, &stream, &seen);
  /* A chunk inside it is another slot's: a run is not taken for one. */
  before = r->gpu_stats;
  g_regs[0x702] = (uint32_t)(GPU_BASE + 0x100000u);
  g_regs[0x700] = 12u | (1u << 12);
  draw_arrays(r, 4, 3);
  so_gpu_submit(r, &stream, &seen);
  memcpy(vsi, g_seen_data + 4u * WGSL_DRAW_VS_INPUTS, sizeof(vsi));
  CHECK((vsi[1] & WGSL_VSI_RESIDENT) && r->gpu_stats.vpool_chunk_loads - before.vpool_chunk_loads == 1u &&
            r->gpu_stats.vpool_runs == before.vpool_runs,
        "vertex pool run: a short stream has a slot of its own");
  put32(late, 0u);
  /* The run is found again after the short stream's slot was taken. */
  before = r->gpu_stats;
  g_regs[0x702] = (uint32_t)RUN_VA;
  g_regs[0x700] = RUN_STRIDE | (1u << 12);
  draw_arrays(r, 4, RUN_VERTICES);
  so_gpu_submit(r, &stream, &seen);
  memcpy(vsi, g_seen_data + 4u * WGSL_DRAW_VS_INPUTS, sizeof(vsi));
  CHECK(vsi[0] == place && r->gpu_stats.vpool_chunk_loads == before.vpool_chunk_loads && seen.buffer_writes == 1u,
        "vertex pool run: kept beside the short stream's slot (%u uploads)", seen.buffer_writes);
  /* The CPU streams vertices into the range between two draws of one
   * submission: the second has them. */
  uint8_t sph[SM_SPH_BYTES];
  memset(sph, 0, sizeof(sph));
  const uint32_t sph0 = (1u << 10) | (3u << 5) | 1u;
  memcpy(sph, &sph0, 4);
  sph[0x18] = 0x0f; /* inputs: generic 0 */
  sph[0x35] = 0xf0; /* outputs: position */
  sph[0x36] = 0x0f; /* outputs: generic 0 */
  const uint64_t code[] = {ALD(0, 0x80, 4), AST(0, 0x70, 4), AST(0, 0x80, 4), EXIT()};
  const uint8_t colour_xyz[] = {0x20, 0x21, 0x22};
  draw_arrays(r, 4, RUN_VERTICES);
  base_state(RT, false, PS_OFFSET);
  write_program(SO_GPU_VS, sph, code, sizeof(code) / sizeof(code[0]));
  for (uint32_t i = 0; i < SO_GPU_FIRST + SO_GPU_POINTS; i++) vertex(i, 5.0f + (float)i, 6.0f, 1, 0, 0, 1);
  g_regs[0x801 + 16u * 1u] = SO_GPU_VS;
  so_fill(RUN_OUT_VA, SO_GPU_POINTS * 3u);
  so_buffer(0, RUN_OUT_VA, SO_GPU_POINTS * 12u, 0, 3, 12u, colour_xyz);
  g_regs[REG_SO_ENABLE] = 1u;
  r->stream_out_cpu = true;
  so_gpu_draw(r);
  r->stream_out_cpu = false;
  CHECK(so_word(RUN_OUT_VA) != SO_SENTINEL, "vertex pool run: the CPU streamed out");
  run_state(RUN_VA);
  before = r->gpu_stats;
  draw_arrays(r, 4, RUN_VERTICES);
  raster3d_flush(r, &k_mem);
  CHECK(r->gpu_stats.vpool_upload_bytes - before.vpool_upload_bytes == 0x1000u,
        "vertex pool run: %llu bytes up after a stream output on the CPU",
        (unsigned long long)(r->gpu_stats.vpool_upload_bytes - before.vpool_upload_bytes));
  so_gpu_submit(r, &stream, &seen);
  /* A pool that cannot grow and loads more than it holds goes without runs. */
  const int32_t whole[4] = {0, 0, 0, 0};
  before = r->gpu_stats;
  for (uint32_t f = 0; f < RUN_PRESENTS + 1u; f++) {
    for (uint32_t k = 0; k < RUN_MANY; k++) {
      run_state(RUN_FAR_VA + (uint64_t)k * RUN_FAR_STEP);
      draw_arrays(r, 4, RUN_VERTICES);
    }
    raster3d_gpu_present(r, RT, RT_SIZE, RT_SIZE, whole, 0);
    so_gpu_submit(r, &stream, &seen);
  }
  const uint64_t taken = r->gpu_stats.vpool_chunk_loads;
  CHECK(taken > before.vpool_chunk_loads, "vertex pool run: far runs took slots");
  run_state(RUN_FAR_VA + (uint64_t)RUN_MANY * RUN_FAR_STEP); /* a range it does not hold */
  draw_arrays(r, 4, RUN_VERTICES);
  so_gpu_submit(r, &stream, &seen);
  CHECK(r->gpu_stats.vpool_chunk_loads == taken, "vertex pool run: none taken after a pool that cannot grow was too small");
  raster3d_set_gpu(r, NULL);
  r->no_vertex_pool = pool_was_off;
  r->cpu_vertices = cpu_vertices;
  r->no_vertex_pull = no_pull;
  memcpy(g_gpu, saved, sizeof(saved));
  base_state(RT, false, PS_OFFSET);
}

/* A frame with more textures than 2048 (Pokemon Scarlet's city keeps 2,466)
 * finds them all again in the next: none is loaded twice. */
#define MANY_TEXTURES 3000u
#define MANY_TEXELS (GPU_BASE + 0x100000u) /* a pitch texture of 2x2 every 64 bytes */
static void test_many_textures(Raster3d *r) {
  static uint8_t saved[GPU_BYTES];
  memcpy(saved, g_gpu, sizeof(saved));
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  base_state(RT, false, PS_TEX_OFFSET);
  texture_state();
  vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
  vertex(1, 1.0f, -1.0f, 1, 0, 0, 1);
  vertex(2, -1.0f, 1.0f, 1, 0, 0, 1);
  uint64_t loaded[2];
  for (uint32_t f = 0; f < 2u; f++) {
    const uint64_t before = r->gpu_stats.texture_uploads;
    for (uint32_t i = 0; i < MANY_TEXTURES; i++) {
      const uint64_t va = MANY_TEXELS + i * 64u;
      put32(va, i);
      put32(TIC_POOL + 4u, (uint32_t)va);
      raster3d_begin_submission(r);
      draw_arrays(r, 4, 3);
      raster3d_flush(r, &k_mem);
    }
    so_gpu_submit(r, &stream, &seen);
    loaded[f] = r->gpu_stats.texture_uploads - before;
  }
  CHECK(loaded[0] == MANY_TEXTURES && loaded[1] == 0u, "%u textures: %llu loaded, then %llu again", MANY_TEXTURES,
        (unsigned long long)loaded[0], (unsigned long long)loaded[1]);
  /* Long unused, they make room for new ones; no slot is added. */
  const uint32_t slots = r->texture_slots;
  for (uint32_t f = 0; f <= RASTER_TEXTURE_IDLE_FRAMES; f++) {
    raster3d_sync_range(r, &k_mem, MANY_TEXELS, 64u, true); /* the oldest one's memory is written each frame: still unused */
    raster3d_end_frame(r);
  }
  for (uint32_t i = 0; i < MANY_TEXTURES; i++) {
    put32(TIC_POOL + 4u, (uint32_t)(MANY_TEXELS + i * 64u + 32u));
    raster3d_begin_submission(r);
    draw_arrays(r, 4, 3);
    raster3d_flush(r, &k_mem);
  }
  so_gpu_submit(r, &stream, &seen);
  CHECK(slots >= MANY_TEXTURES && r->texture_slots == slots, "idle textures make room: %u slots, then %u", slots, r->texture_slots);
  raster3d_set_gpu(r, NULL);
  memcpy(g_gpu, saved, sizeof(saved));
  base_state(RT, false, PS_OFFSET);
}

static void so_vector(FILE *f, const char *what, uint32_t offset, uint64_t va, uint32_t bytes, bool last) {
  fprintf(f, "{\"what\":\"%s\",\"offset\":%u,\"words\":[", what, offset);
  for (uint32_t i = 0; i < bytes / 4u; i++) fprintf(f, "%s%u", i ? "," : "", so_word(va + 4u * i));
  fprintf(f, "]}%s\n", last ? "" : ",");
}

static void test_stream_out_gpu(Raster3d *r) {
  static uint8_t saved[GPU_BYTES];
  memcpy(saved, g_gpu, sizeof(saved));
  static Gpu_Stream stream;
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  const char *dir = getenv("VOLAND_SO_VECTORS");
  char path[1024];
  if (dir) {
    snprintf(path, sizeof(path), "%s/stream_out.bin", dir);
    g_record_file = fopen(path, "wb");
    CHECK(g_record_file != NULL, "stream out vectors: %s", path);
  }
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  const bool pool_was_off = r->no_vertex_pool, cpu_vertices = r->cpu_vertices, no_pull = r->no_vertex_pull;
  r->no_vertex_pool = r->cpu_vertices = r->no_vertex_pull = false;
  raster3d_set_gpu(r, &stream);
  r->stream_out_cpu = false;
  r->stream_out_at_once = true;
  /* Position and generic 0 pass through, a constant added to generic 0.x;
   * generic 1.x is the vertex id, its .w never written (reads 1). */
  uint8_t sph[SM_SPH_BYTES];
  memset(sph, 0, sizeof(sph));
  const uint32_t sph0 = (1u << 10) | (3u << 5) | 1u;
  memcpy(sph, &sph0, 4);
  sph[0x18] = 0xff; /* inputs: generic 0 and 1 */
  sph[0x35] = 0xf0; /* outputs: position */
  sph[0x36] = 0x1f; /* outputs: generic 0, generic 1.x */
  const uint64_t code[] = {ALD(0, 0x80, 4), AST(0, 0x70, 4), ALD(4, 0x90, 4), MOV_C0(8, SO_GPU_CBUF_WORD), IADD_R(4, 4, 8, false),
                           AST(4, 0x80, 4), ALD(9, 0x2fc, 1), AST(9, 0x90, 1), EXIT()};
  write_program(SO_GPU_VS, sph, code, sizeof(code) / sizeof(code[0]));
  base_state(RT, false, PS_OFFSET);
  texture_state();
  g_regs[0x801 + 16u * 1u] = SO_GPU_VS;
  put32(CBUF + SO_GPU_CBUF_WORD, 0x100u);
  for (uint32_t i = 0; i < SO_GPU_FIRST + SO_GPU_POINTS; i++)
    vertex(i, (float)i, 10.0f + (float)i, 100.0f + (float)i, 200.0f + (float)i, 300.0f + (float)i, 400.0f + (float)i);
  const uint8_t colour_xyz[] = {0x20, 0x21, 0x22}, mixed[] = {0x24, 0x27, 0x1d}; /* id, unwritten w, position .y */
  const uint32_t bytes0 = SO_GPU_POINTS * SO_GPU_STRIDE0, bytes1 = (SO_GPU_POINTS - 1u) * SO_GPU_STRIDE1 + 12u;
  so_fill(SO_GPU_OUT0, bytes0 / 4u);
  so_fill(SO_GPU_OUT1, SO_GPU_POINTS * SO_GPU_STRIDE1 / 4u);
  so_buffer(0, SO_GPU_OUT0, bytes0, 0, 3, SO_GPU_STRIDE0, colour_xyz);
  so_buffer(1, SO_GPU_OUT1 - 8u, 0x1000u, 8, 3, SO_GPU_STRIDE1, mixed);
  g_regs[REG_SO_ENABLE] = 1u;
  raster3d_begin_submission(r);
  /* A draw from the end of the first chunk loads its slot, with the page of
   * buffer 1 (the next chunk's) in its tail. The guest changes that page
   * before a dispatch first writes there: every slot has the change. */
  g_regs[REG_SO_ENABLE] = 0u;
  g_regs[0x801 + 16u * 1u] = g_vs_offset;
  const uint32_t stream_regs[3] = {g_regs[0x700], g_regs[0x701], g_regs[0x702]};
  const uint32_t attribs[2] = {g_regs[0x458], g_regs[0x459]};
  g_regs[0x700] = 0xffcu | (1u << 12);
  g_regs[0x701] = (uint32_t)((GPU_BASE + 0x1ff000u) >> 32);
  g_regs[0x702] = (uint32_t)(GPU_BASE + 0x1ff000u);
  g_regs[0x458] = g_regs[0x459] = (0x02u << 21) | (7u << 27);
  draw_arrays(r, 4, 0x63u); /* 99 vertices 4 KiB apart: up to 0x261e74 */
  so_gpu_submit(r, &stream, &seen);
  put32(SO_GPU_OUT1 - 0x40u, 0x77777777u);
  g_regs[0x700] = stream_regs[0];
  g_regs[0x701] = stream_regs[1];
  g_regs[0x702] = stream_regs[2];
  g_regs[0x458] = attribs[0];
  g_regs[0x459] = attribs[1];
  g_regs[REG_SO_ENABLE] = 1u;
  g_regs[0x801 + 16u * 1u] = SO_GPU_VS;
  Raster3d_Gpu_Stats before = r->gpu_stats;
  const uint64_t shaded = r->stats.stream_out_shaded;
  so_gpu_draw(r);
  so_gpu_submit(r, &stream, &seen);
  const uint32_t *w0 = g_seen_compute_data + WGSL_SO_BUFFER(0), *w1 = g_seen_compute_data + WGSL_SO_BUFFER(1);
  CHECK(seen.computes == 1u && r->gpu_stats.stream_out_dispatches - before.stream_out_dispatches == 1u &&
            r->stats.stream_out_shaded == shaded,
        "stream out on the GPU: %u dispatches", seen.computes);
  CHECK(g_seen_compute.grid[0] == 2u && g_seen_compute.grid[1] == 1u && g_seen_compute.binding_count == 2u && g_seen_compute_buffer != 0u,
        "stream out on the GPU: %u workgroups for %u vertices, buffer %x", g_seen_compute.grid[0], SO_GPU_POINTS, g_seen_compute_buffer);
  CHECK(g_seen_compute_data[WGSL_SO_VERTICES] == SO_GPU_POINTS && g_seen_compute_data[WGSL_SO_FIRST] == SO_GPU_FIRST,
        "stream out on the GPU: vertices %u from %u", g_seen_compute_data[WGSL_SO_VERTICES], g_seen_compute_data[WGSL_SO_FIRST]);
  CHECK(w0[0] == 3u && w0[1] == w0[2] && w0[3] - w0[2] == bytes0 / 4u && w0[5] < w0[6] && w0[5] - w0[4] == 0x1fcu / 4u &&
            w0[6] - w0[5] == bytes0 / 4u - 0x1fcu / 4u,
        "stream out on the GPU: a buffer across a chunk's end has two places (%u: %u %u %u, %u %u %u)", w0[0], w0[1], w0[2], w0[3],
        w0[4], w0[5], w0[6]);
  CHECK(w1[0] == 5u && w1[1] == w1[2] && w1[3] - w1[2] == bytes1 / 4u, "stream out on the GPU: a strided buffer (%u: %u %u %u)", w1[0],
        w1[1], w1[2], w1[3]);
  CHECK(so_word(SO_GPU_OUT0) == SO_SENTINEL && so_word(SO_GPU_OUT1) == SO_SENTINEL, "stream out on the GPU: guest memory keeps its bytes");
  const uint32_t place0 = w0[1], place1 = w1[1], tail = w0[5], before1 = w1[4];
  CHECK(w1[5] < w1[6], "stream out on the GPU: buffer 1 is in the slot before too");
  /* Again next frame: nothing is uploaded, the vertices are not lost. */
  before = r->gpu_stats;
  so_gpu_draw(r);
  so_gpu_submit(r, &stream, &seen);
  CHECK(seen.computes == 1u && seen.buffer_writes == 0u, "stream out on the GPU: again, %u uploads", seen.buffer_writes);
  /* A draw reading the vertices finds them in the pool, where the dispatch put them. */
  g_regs[REG_SO_ENABLE] = 0u;
  g_regs[0x801 + 16u * 1u] = g_vs_offset;
  g_regs[0x700] = SO_GPU_STRIDE0 | (1u << 12);
  g_regs[0x701] = (uint32_t)(SO_GPU_OUT0 >> 32);
  g_regs[0x702] = (uint32_t)SO_GPU_OUT0;
  g_regs[0x458] = g_regs[0x459] = (0x02u << 21) | (7u << 27); /* xyz32f */
  draw_arrays(r, 4 /* triangles */, 3);
  so_gpu_submit(r, &stream, &seen);
  uint32_t vsi[WGSL_VSI_WORDS];
  memcpy(vsi, g_seen_data + 4u * WGSL_DRAW_VS_INPUTS, sizeof(vsi));
  CHECK(seen.count == 1u && (vsi[1] & WGSL_VSI_RESIDENT) && vsi[0] == place0 * 4u && seen.buffer_writes == 0u &&
            seen.resident_binding == g_seen_compute_buffer,
        "stream out on the GPU: read back from %u, written at %u, %u uploads", vsi[0], place0 * 4u, seen.buffer_writes);
  /* The guest writes just before the vertices, in their page: those bytes alone go up. */
  put32(SO_GPU_OUT0 - 8u, 0x12345678u);
  put32(SO_GPU_OUT0 - 4u, 0x9abcdef0u);
  draw_arrays(r, 4, 3);
  so_gpu_submit(r, &stream, &seen);
  CHECK(seen.buffer_writes == 1u && g_seen_buffer_write.offset == place0 * 4u - 8u && g_seen_buffer_write.bytes == 8u &&
            !(g_seen_buffer_write.flags & GPU_BUFFER_WRITE_UNREAD),
        "stream out on the GPU: %u uploads beside the vertices, %u bytes at %u", seen.buffer_writes, g_seen_buffer_write.bytes,
        g_seen_buffer_write.offset);
  CHECK(r->gpu_stats.stream_out_pages_changed - before.stream_out_pages_changed == 1u &&
            r->gpu_stats.stream_out_pages_lost == before.stream_out_pages_lost && r->gpu_stats.stream_out_stale == before.stream_out_stale,
        "stream out on the GPU: no vertices lost");
  /* The guest writes between the vertices of the strided buffer: its words go up, the vertices around them stay. */
  before = r->gpu_stats;
  for (uint32_t i = 0; i + 1u < SO_GPU_POINTS; i++) put32(SO_GPU_OUT1 + i * SO_GPU_STRIDE1 + 12u, 0x51000000u + i);
  put32(SO_GPU_OUT1 + SO_GPU_POINTS * SO_GPU_STRIDE1, 0x52000000u);
  g_regs[0x700] = SO_GPU_STRIDE1 | (1u << 12);
  g_regs[0x701] = (uint32_t)(SO_GPU_OUT1 >> 32);
  g_regs[0x702] = (uint32_t)SO_GPU_OUT1;
  draw_arrays(r, 4, 99);
  so_gpu_submit(r, &stream, &seen);
  CHECK(seen.buffer_writes == 2u * SO_GPU_POINTS && /* the page is in two slots */
            g_seen_buffer_write.bytes == 4u && r->gpu_stats.stream_out_stale == before.stream_out_stale,
        "stream out on the GPU: %u uploads between the vertices, %u bytes the last", seen.buffer_writes, g_seen_buffer_write.bytes);
  if (g_record_file) fclose(g_record_file);
  g_record_file = NULL;
  /* The same draw on the CPU: guest memory gets the vertices, and the pool
   * them too, though a dispatch wrote those pages before. */
  base_state(RT, false, PS_OFFSET);
  texture_state();
  g_regs[0x801 + 16u * 1u] = SO_GPU_VS;
  g_regs[REG_SO_ENABLE] = 1u;
  so_buffer(0, SO_GPU_OUT0, bytes0, 0, 3, SO_GPU_STRIDE0, colour_xyz);
  so_buffer(1, SO_GPU_OUT1 - 8u, 0x1000u, 8, 3, SO_GPU_STRIDE1, mixed);
  r->stream_out_cpu = true;
  so_gpu_draw(r);
  so_gpu_submit(r, &stream, &seen);
  CHECK(seen.computes == 0u && so_word(SO_GPU_OUT0) == 0x42ce0100u && so_word(SO_GPU_OUT1) == SO_GPU_FIRST &&
            so_word(SO_GPU_OUT1 + 4u) == ONE_F32,
        "stream out off the GPU: the CPU writes (%x %x %x)", so_word(SO_GPU_OUT0), so_word(SO_GPU_OUT1), so_word(SO_GPU_OUT1 + 4u));
  r->stream_out_cpu = false;
  if (dir) {
    snprintf(path, sizeof(path), "%s/stream_out.json", dir);
    FILE *f = fopen(path, "w");
    CHECK(f != NULL, "stream out vectors: %s", path);
    fprintf(f, "{\"buffer\":%u,\"pool_bytes\":%u,\"expected\":[\n", g_seen_compute_buffer, GPU_POOL_BYTES);
    so_vector(f, "packed, after the guest wrote beside it", place0 - 2u, SO_GPU_OUT0 - 8u, bytes0 + 8u, false);
    so_vector(f, "its end in the next chunk's slot", tail, SO_GPU_OUT0 + 0x1fcu, bytes0 - 0x1fcu, false);
    so_vector(f, "strided, the guest's words in the gaps", place1, SO_GPU_OUT1, bytes1, false);
    so_vector(f, "the same in the slot before, with what the guest wrote ahead of it", before1 - 16u, SO_GPU_OUT1 - 0x40u, bytes1 + 0x40u,
              true);
    fprintf(f, "]}\n");
    fclose(f);
  }
  g_regs[REG_SO_ENABLE] = 0u;
  g_regs[0x801 + 16u * 1u] = g_vs_offset;
  g_regs[0x700] = SO_GPU_STRIDE0 | (1u << 12);
  g_regs[0x701] = (uint32_t)(SO_GPU_OUT0 >> 32);
  g_regs[0x702] = (uint32_t)SO_GPU_OUT0;
  g_regs[0x458] = g_regs[0x459] = (0x02u << 21) | (7u << 27);
  draw_arrays(r, 4, SO_GPU_POINTS - 1u);
  so_gpu_submit(r, &stream, &seen);
  CHECK(seen.buffer_writes >= 1u && r->gpu_stats.stream_out_pages_changed > before.stream_out_pages_changed + 1u,
        "stream out off the GPU: the vertices go up (%u uploads)", seen.buffer_writes);
  /* Both buffers on the GPU again, then on the CPU with the same vertices
   * the guest's copy holds by now: they still go up, in this submission. */
  base_state(RT, false, PS_OFFSET);
  texture_state();
  g_regs[0x801 + 16u * 1u] = SO_GPU_VS;
  g_regs[REG_SO_ENABLE] = 1u;
  so_buffer(0, SO_GPU_OUT0, bytes0, 0, 3, SO_GPU_STRIDE0, colour_xyz);
  so_buffer(1, SO_GPU_OUT1 - 8u, 0x1000u, 8, 3, SO_GPU_STRIDE1, mixed);
  so_gpu_draw(r);
  r->stream_out_cpu = true;
  so_gpu_draw(r);
  r->stream_out_cpu = false;
  g_regs[REG_SO_ENABLE] = 0u;
  g_regs[0x801 + 16u * 1u] = g_vs_offset;
  g_regs[0x700] = SO_GPU_STRIDE0 | (1u << 12);
  g_regs[0x701] = (uint32_t)(SO_GPU_OUT0 >> 32);
  g_regs[0x702] = (uint32_t)SO_GPU_OUT0;
  g_regs[0x458] = g_regs[0x459] = (0x02u << 21) | (7u << 27);
  draw_arrays(r, 4, SO_GPU_POINTS - 1u);
  so_gpu_submit(r, &stream, &seen);
  CHECK(seen.computes == 1u && seen.buffer_writes >= 1u && g_seen_buffer_write.offset + g_seen_buffer_write.bytes > place0 * 4u,
        "stream out off the GPU after on: %u dispatches, %u uploads", seen.computes, seen.buffer_writes);
  /* A copy reads streamed-out vertices: the guest's are old. The program goes back to the CPU. */
  g_regs[REG_SO_ENABLE] = 1u;
  g_regs[0x801 + 16u * 1u] = SO_GPU_VS;
  so_gpu_draw(r);
  before = r->gpu_stats;
  raster3d_gpu_read_back(r, &k_mem, SO_GPU_OUT0 - 8u, 8u);
  CHECK(r->gpu_stats.stream_out_stale == before.stream_out_stale, "stream out: a copy of the bytes beside the vertices is no reader of them");
  so_gpu_draw(r);
  CHECK(r->gpu_stats.stream_out_dispatches - before.stream_out_dispatches == 1u, "stream out: still on the GPU");
  so_fill(SO_GPU_OUT1, SO_GPU_POINTS * SO_GPU_STRIDE1 / 4u); /* SO_SENTINEL */
  raster3d_gpu_read_back(r, &k_mem, SO_GPU_OUT1, bytes1);
  CHECK(r->gpu_stats.stream_out_stale == before.stream_out_stale, "stream out: what the guest wrote over is the guest's");
  raster3d_gpu_read_back(r, &k_mem, SO_GPU_OUT0 + 16u, 8u);
  CHECK(r->gpu_stats.stream_out_stale - before.stream_out_stale == 1u, "stream out: a copy of the vertices is seen");
  before = r->gpu_stats;
  so_gpu_draw(r);
  CHECK(r->gpu_stats.stream_out_dispatches == before.stream_out_dispatches && r->gpu_stats.stream_out_cpu[5] - before.stream_out_cpu[5] == 1u &&
            so_word(SO_GPU_OUT1) == SO_GPU_FIRST,
        "stream out: a program whose vertices are copied runs on the CPU");
  so_gpu_submit(r, &stream, &seen);
  /* The guest puts other data where vertices were streamed out, some of it
   * the very words that were there before: all of it is the guest's. */
  raster3d_set_gpu(r, &stream); /* forgets the program above */
  r->stream_out_cpu = false;
  so_fill(SO_GPU_OUT0, bytes0 / 4u);
  g_regs[0x458] = (0x02u << 21) | (7u << 27);
  g_regs[0x700] = SO_GPU_STRIDE1 | (1u << 12);
  g_regs[0x701] = (uint32_t)(SO_GPU_OUT1 >> 32);
  g_regs[0x702] = (uint32_t)SO_GPU_OUT1;
  so_gpu_draw(r);
  so_gpu_submit(r, &stream, &seen);
  CHECK(seen.computes == 1u, "stream out: on the GPU after a reset");
  put32(SO_GPU_OUT0 + 0x200u, 1u); /* the other words again: SO_SENTINEL */
  uint64_t uploaded = r->gpu_stats.vpool_upload_bytes;
  g_regs[REG_SO_ENABLE] = 0u;
  g_regs[0x801 + 16u * 1u] = g_vs_offset;
  g_regs[0x700] = SO_GPU_STRIDE0 | (1u << 12);
  g_regs[0x701] = (uint32_t)(SO_GPU_OUT0 >> 32);
  g_regs[0x702] = (uint32_t)SO_GPU_OUT0;
  g_regs[0x459] = g_regs[0x458];
  draw_arrays(r, 4, SO_GPU_POINTS - 1u);
  so_gpu_submit(r, &stream, &seen);
  CHECK(r->gpu_stats.vpool_upload_bytes - uploaded >= bytes0, "stream out: memory the guest uses again goes up whole, %llu bytes",
        (unsigned long long)(r->gpu_stats.vpool_upload_bytes - uploaded));
  /* The same with only the buffer's first page changed: the rest of the
   * buffer, past the page's end, holds the words it held before, and is the
   * guest's all the same. */
  g_regs[REG_SO_ENABLE] = 1u;
  g_regs[0x801 + 16u * 1u] = SO_GPU_VS;
  g_regs[0x459] = attribs[1];
  so_gpu_draw(r);
  so_gpu_submit(r, &stream, &seen);
  put32(SO_GPU_OUT0 + 4u, 2u);
  CHECK((SO_GPU_OUT0 ^ (SO_GPU_OUT0 + bytes0)) >> 12u, "stream out: buffer 0 is in two pages");
  uploaded = r->gpu_stats.vpool_upload_bytes;
  g_regs[REG_SO_ENABLE] = 0u;
  g_regs[0x801 + 16u * 1u] = g_vs_offset;
  g_regs[0x459] = g_regs[0x458];
  draw_arrays(r, 4, 3); /* of the first page alone */
  so_gpu_submit(r, &stream, &seen);
  CHECK(r->gpu_stats.vpool_upload_bytes - uploaded >= bytes0, "stream out: a buffer the guest uses again goes up in all its pages, %llu bytes",
        (unsigned long long)(r->gpu_stats.vpool_upload_bytes - uploaded));
  /* A shorter one at the same address: what the guest writes into the rest of the old one leaves its vertices alone. */
  g_regs[REG_SO_ENABLE] = 1u;
  g_regs[0x801 + 16u * 1u] = SO_GPU_VS;
  g_regs[0x459] = attribs[1];
  so_fill(SO_GPU_OUT0, bytes0 / 4u);
  before = r->gpu_stats;
  so_gpu_draw(r);
  so_gpu_submit(r, &stream, &seen);
  so_gpu_draw_points(r, SO_GPU_SHORT);
  so_gpu_submit(r, &stream, &seen);
  CHECK(r->gpu_stats.stream_out_dispatches - before.stream_out_dispatches == 2u, "stream out: a longer and a shorter one, %llu dispatches",
        (unsigned long long)(r->gpu_stats.stream_out_dispatches - before.stream_out_dispatches));
  put32(SO_GPU_OUT0 + SO_GPU_SHORT * SO_GPU_STRIDE0, 3u);
  before = r->gpu_stats;
  g_regs[REG_SO_ENABLE] = 0u;
  g_regs[0x801 + 16u * 1u] = g_vs_offset;
  g_regs[0x459] = g_regs[0x458];
  draw_arrays(r, 4, 99); /* of both pages */
  so_gpu_submit(r, &stream, &seen);
  uploaded = r->gpu_stats.vpool_upload_bytes - before.vpool_upload_bytes;
  /* Both slots of the pages may have them. */
  CHECK(uploaded >= bytes0 - SO_GPU_SHORT * SO_GPU_STRIDE0 && uploaded <= 2u * (bytes0 - SO_GPU_SHORT * SO_GPU_STRIDE0),
        "stream out: the rest of a longer buffer goes up alone, %llu bytes", (unsigned long long)uploaded);
  /* A page whose entry another one takes is loaded again: nothing tells its
   * vertices from the guest's words any more. Page after page, with room for
   * a few, frames apart. */
  r->stream_out_one_set = true;
  raster3d_set_gpu(r, &stream);
  r->stream_out_cpu = false;
  const int32_t whole[4] = {0, 0, RT_SIZE, RT_SIZE};
  const uint64_t lost = r->gpu_stats.stream_out_pages_lost;
  g_regs[0x801 + 16u * 1u] = SO_GPU_VS;
  g_regs[0x459] = attribs[1];
  g_regs[REG_SO_ENABLE] = 1u;
  g_regs[REG_SO_BUFFER + 8u] = 0u; /* buffer 0 alone */
  uint64_t taken = 0, first_page = 0;
  for (uint32_t k = 0; k < SO_GPU_PAGES && !taken; k++) {
    const uint64_t at = SO_GPU_PAGES_VA + (uint64_t)k * 0x1000u;
    so_fill(at, bytes0 / 4u);
    so_buffer(0, at, bytes0, 0, 3, SO_GPU_STRIDE0, colour_xyz);
    so_gpu_draw(r);
    for (uint32_t f = 0; f < SO_GPU_KEEP_FRAMES; f++) raster3d_gpu_present(r, RT, RT_SIZE, RT_SIZE, whole, 0);
    so_gpu_submit(r, &stream, &seen);
    if (r->gpu_stats.stream_out_pages_lost != lost) taken = at;
    else if (!first_page) first_page = at;
  }
  CHECK(taken != 0, "stream out: a page's entry goes to another page");
  g_regs[REG_SO_ENABLE] = 0u;
  g_regs[0x801 + 16u * 1u] = g_vs_offset;
  g_regs[0x459] = g_regs[0x458];
  uint32_t reloaded = 0;
  for (uint64_t at = first_page; at < taken; at += 0x1000u) {
    g_regs[0x701] = (uint32_t)(at >> 32);
    g_regs[0x702] = (uint32_t)at;
    draw_arrays(r, 4, 3);
    so_gpu_submit(r, &stream, &seen);
    if (seen.buffer_writes && g_seen_buffer_write.bytes == 0x1000u) reloaded++;
  }
  CHECK(reloaded == 1u, "stream out: %u pages loaded again of the one whose entry went", reloaded);
  r->stream_out_one_set = false;
  raster3d_set_gpu(r, &stream);
  r->stream_out_cpu = false;
  base_state(RT, false, PS_OFFSET);
  texture_state();
  g_regs[REG_SO_ENABLE] = 1u;
  g_regs[0x801 + 16u * 1u] = SO_GPU_VS;
  so_buffer(0, SO_GPU_OUT0, bytes0, 0, 3, SO_GPU_STRIDE0, colour_xyz);
  /* A buffer's first stream output is the CPU's: guest memory has what the
   * game may write only once. The next frame's is the GPU's, and one after a
   * long while is a first one again. */
  r->stream_out_at_once = false;
  static const struct { uint32_t presents, dispatches; } turns[] = {{0, 0}, {1, 1}, {1, 1}, {SO_GPU_KEEP_FRAMES, 0}, {2, 1}};
  for (uint32_t k = 0; k < sizeof(turns) / sizeof(turns[0]); k++) {
    for (uint32_t f = 0; f < turns[k].presents; f++) raster3d_gpu_present(r, RT, RT_SIZE, RT_SIZE, whole, 0);
    before = r->gpu_stats;
    so_fill(SO_GPU_OUT0, bytes0 / 4u);
    so_gpu_draw(r);
    CHECK(r->gpu_stats.stream_out_dispatches - before.stream_out_dispatches == turns[k].dispatches &&
              (so_word(SO_GPU_OUT0) == SO_SENTINEL) == (turns[k].dispatches != 0u),
          "stream out: turn %u is the %s's", k, turns[k].dispatches ? "GPU" : "CPU");
    so_gpu_submit(r, &stream, &seen);
  }
  /* A first one that reads what a dispatch wrote is the GPU's: guest memory has old vertices. */
  before = r->gpu_stats;
  g_regs[0x700] = SO_GPU_STRIDE0 | (1u << 12);
  g_regs[0x701] = (uint32_t)(SO_GPU_OUT0 >> 32);
  g_regs[0x702] = (uint32_t)SO_GPU_OUT0;
  g_regs[0x458] = g_regs[0x459] = (0x02u << 21) | (7u << 27); /* xyz32f */
  so_buffer(0, SO_GPU_PAGES_VA + SO_GPU_PAGES * 0x1000u, bytes0, 0, 3, SO_GPU_STRIDE0, colour_xyz);
  so_gpu_draw(r);
  CHECK(r->gpu_stats.stream_out_dispatches - before.stream_out_dispatches == 1u && r->gpu_stats.stream_out_stale == before.stream_out_stale,
        "stream out: a first one from a dispatch's vertices is the GPU's");
  so_gpu_submit(r, &stream, &seen);
  base_state(RT, false, PS_OFFSET);
  texture_state();
  g_regs[0x801 + 16u * 1u] = SO_GPU_VS;
  so_buffer(0, SO_GPU_OUT0, bytes0, 0, 3, SO_GPU_STRIDE0, colour_xyz);
  /* What the GPU form does not do stays on the CPU: a strip streams out as triangles. */
  before = r->gpu_stats;
  g_regs[REG_SO_ENABLE] = 1u;
  draw_arrays(r, 5, 4);
  so_gpu_submit(r, &stream, &seen);
  CHECK(seen.computes == 0u && r->gpu_stats.stream_out_cpu[0] - before.stream_out_cpu[0] == 1u, "stream out: a strip runs on the CPU");
  /* A page a dispatch wrote is loaded into a second slot, and a guest thread
   * writes a word of it just after it was hashed: what goes up is what the
   * hash is of, or the word put back later would never go up. */
  raster3d_set_gpu(r, NULL);
  raster3d_set_gpu(r, &stream);
  r->stream_out_cpu = false;
  r->stream_out_at_once = true;
  base_state(RT, false, PS_OFFSET);
  texture_state();
  g_regs[0x801 + 16u * 1u] = SO_GPU_VS;
  so_buffer(0, SO_GPU_OUT0, bytes0, 0, 3, SO_GPU_STRIDE0, colour_xyz);
  so_buffer(1, SO_GPU_OUT1 - 8u, 0x1000u, 8, 3, SO_GPU_STRIDE1, mixed);
  g_regs[REG_SO_BUFFER] = 0u; /* buffer 1 alone: buffer 0 loads the slot before */
  g_regs[REG_SO_ENABLE] = 1u;
  g_watched_words[0] = 0x5a5a1234u;
  g_watched_words[1] = ~g_watched_words[0];
  put32(SO_GPU_OUT1 - 0x40u, g_watched_words[0]);
  so_gpu_draw(r);
  so_gpu_submit(r, &stream, &seen);
  CHECK(seen.computes == 1u, "stream out: a dispatch before the page's second slot");
  g_regs[REG_SO_ENABLE] = 0u;
  g_regs[0x801 + 16u * 1u] = g_vs_offset;
  g_regs[0x700] = 0xffcu | (1u << 12);
  g_regs[0x701] = (uint32_t)((GPU_BASE + 0x1ff000u) >> 32);
  g_regs[0x702] = (uint32_t)(GPU_BASE + 0x1ff000u);
  g_regs[0x458] = g_regs[0x459] = (0x02u << 21) | (7u << 27);
  g_watched_uploads[0] = g_watched_uploads[1] = 0;
  g_late_write = SO_GPU_OUT1 - 0x40u;
  draw_arrays(r, 4, 0x63u);
  so_gpu_submit(r, &stream, &seen);
  CHECK(!g_late_write && g_watched_uploads[0] == 1u && !g_watched_uploads[1],
        "stream out: a page written while its second slot loads goes up as hashed (%u, %u)", g_watched_uploads[0], g_watched_uploads[1]);
  g_late_write = 0;
  draw_arrays(r, 4, 0x63u);
  so_gpu_submit(r, &stream, &seen);
  CHECK(g_watched_uploads[1] == 2u, "stream out: the word written meanwhile goes to both slots (%u)", g_watched_uploads[1]);
  r->no_vertex_pool = pool_was_off;
  r->cpu_vertices = cpu_vertices;
  r->no_vertex_pull = no_pull;
  raster3d_set_gpu(r, NULL);
  memcpy(g_gpu, saved, sizeof(saved));
}

static void test_viewport_index(Raster3d *r) {
  uint8_t sph[SM_SPH_BYTES];
  memset(sph, 0, sizeof(sph));
  const uint32_t sph0 = (1u << 10) | (3u << 5) | 1u;
  memcpy(sph, &sph0, 4);
  sph[0x18] = 0xff; /* inputs: generic 0 and 1 */
  sph[0x35] = 0xf0; /* outputs: position */
  sph[0x36] = 0x0f; /* outputs: generic 0 */
  const uint64_t code[] = {ALD(0, 0x80, 4), AST(0, 0x70, 4), ALD(4, 0x90, 4), AST(4, 0x80, 4),
                           ALD(8, 0x2f8, 1) /* instance id */, AST(8, 0x68, 1) /* viewport index */, EXIT()};
  write_program(VS_VIEWPORT_OFFSET, sph, code, 7);
  layered_state(VS_VIEWPORT_OFFSET, PS_OFFSET);
  /* Viewport 0: the left half. Viewport 1: the right half, scissored to
   * its upper half (rows 0-31); its clip rectangle leaves columns 32-55. */
  const float quarter = RT_SIZE / 4.0f, half = RT_SIZE / 2.0f, right = RT_SIZE * 0.75f;
  memcpy(&g_regs[0x280], &quarter, 4);
  memcpy(&g_regs[0x283], &quarter, 4);
  memcpy(&g_regs[0x288], &g_regs[0x280], 8u * sizeof(uint32_t));
  memcpy(&g_regs[0x288 + 3u], &right, 4);
  memcpy(&g_regs[0x288 + 4u], &half, 4);
  g_regs[0x300] = (RT_SIZE / 2u) << 16;
  g_regs[0x301] = RT_SIZE << 16;
  g_regs[0x304] = 32u | (24u << 16);
  g_regs[0x305] = RT_SIZE << 16;
  g_regs[0x384] = 1u;
  g_regs[0x385] = RT_SIZE << 16;
  g_regs[0x386] = (RT_SIZE / 2u) << 16;
  raster3d_begin_submission(r);
  clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
  draw_instance(r, 1);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 40, 10), 255, 0, 0, 255), "viewport 1: its transform");
  CHECK(rgba_is(pixel(RT, false, 10, 10), 0, 0, 255, 255), "viewport 1: nothing in viewport 0's half");
  CHECK(rgba_is(pixel(RT, false, 40, 40), 0, 0, 255, 255), "viewport 1: its scissor");
  CHECK(rgba_is(pixel(RT, false, 60, 10), 0, 0, 255, 255), "viewport 1: its clip rectangle");
  draw_instance(r, 0);
  raster3d_flush(r, &k_mem);
  CHECK(rgba_is(pixel(RT, false, 10, 40), 255, 0, 0, 255), "viewport 0: no scissor");
}

/* Copies of a program at many addresses, as a game that keeps one a
 * material has them: decoded once. A copy whose bytes change is the other
 * program from the next submission on; the rest stay. */
#define PS_COPIES_OFFSET 0x26b000u
#define PS_COPIES_STRIDE 0x100u
#define PS_COPIES 48u
static uint32_t g_decodes;
static void count_decode(void *user, const Sm_Program *program) {
  (void)user;
  (void)program;
  g_decodes++;
}
/* The colour, one component of three, that copy `i` draws. */
static bool copy_draws(Raster3d *r, uint32_t i, uint32_t component) {
  base_state(RT, false, PS_COPIES_OFFSET + i * PS_COPIES_STRIDE);
  clear_to(r, 0.0f, 0.0f, 0.0f, 1.0f);
  vertex(0, -1.0f, -1.0f, 1, 1, 1, 1);
  vertex(1, 3.0f, -1.0f, 1, 1, 1, 1);
  vertex(2, -1.0f, 3.0f, 1, 1, 1, 1);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  return rgba_is(pixel(RT, false, 32, 32), component == 0u ? 255 : 0, component == 1u ? 255 : 0, component == 2u ? 255 : 0, 255);
}
static void write_copy(uint32_t i, uint32_t component) {
  uint8_t sph[SM_SPH_BYTES];
  memcpy(sph, g_gpu + (PROGRAM_REGION - GPU_BASE) + PS_OFFSET, sizeof(sph));
  const uint64_t code[] = {MOV32I(7, 0x5ca1ab1eu) /* (no other test's program) */, MOV32I(0, component == 0u ? 0x3f800000u : 0u),
                           MOV32I(1, component == 1u ? 0x3f800000u : 0u), MOV32I(2, component == 2u ? 0x3f800000u : 0u),
                           MOV32I(3, 0x3f800000u), EXIT()};
  memset(g_gpu + (PROGRAM_REGION - GPU_BASE) + PS_COPIES_OFFSET + i * PS_COPIES_STRIDE, 0, PS_COPIES_STRIDE);
  write_program(PS_COPIES_OFFSET + i * PS_COPIES_STRIDE, sph, code, sizeof(code) / sizeof(code[0]));
}

/* A geometry stage is not run: the draw is as without it. It is decoded
 * once, for the log and the shader dump - also when it could not be read at
 * first, and when more of them than are described cannot be read at all. */
#define GS_OFFSET 0x26e000u
static Sm_Stage g_decoded_stage;
static bool g_decoded_layer;
static void note_decode(void *user, const Sm_Program *program) {
  (void)user;
  if (program->address != PROGRAM_REGION + GS_OFFSET) return;
  g_decodes++;
  g_decoded_stage = program->header.stage;
  g_decoded_layer = program->writes_layer;
}
static void test_geometry_stage_logged(Raster3d *r) {
  uint8_t sph[SM_SPH_BYTES];
  memcpy(sph, g_gpu + (PROGRAM_REGION - GPU_BASE) + VS_OFFSET, sizeof(sph));
  uint32_t word0 = 0;
  memcpy(&word0, sph, sizeof(word0));
  word0 = (word0 & ~(0xfu << 10)) | ((uint32_t)SM_STAGE_GEOMETRY << 10);
  memcpy(sph, &word0, sizeof(word0));
  const uint64_t code[] = {MOV32I(0, 1u), AST(0, SM_ATTR_LAYER, 1), EXIT()};
  write_program(GS_OFFSET, sph, code, 3);
  r->on_program_decoded = note_decode;
  g_decodes = 0;
  for (uint32_t i = 0; i < 8u; i++) {
    base_state(RT, false, PS_OFFSET);
    g_regs[0x800 + 16u * 4u] = 1u | ((uint32_t)SM_STAGE_GEOMETRY << 4);
    g_regs[0x801 + 16u * 4u] = i < 5u ? GPU_BYTES + 0x1000u * i : GS_OFFSET;
    g_unreadable = i == 5u ? PROGRAM_REGION + GS_OFFSET : 0;
    raster3d_begin_submission(r);
    clear_to(r, 0.0f, 0.0f, 0.0f, 1.0f);
    vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
    vertex(1, 3.0f, -1.0f, 1, 0, 0, 1);
    vertex(2, -1.0f, 3.0f, 1, 0, 0, 1);
    draw_arrays(r, 4, 3);
    raster3d_flush(r, &k_mem);
    CHECK(rgba_is(pixel(RT, false, 32, 32), 255, 0, 0, 255), "draw %u is drawn without its geometry stage", i);
    CHECK(g_decodes == (i > 5u), "draw %u: decoded %u times", i, g_decodes);
  }
  CHECK(g_decodes == 1u && g_decoded_stage == SM_STAGE_GEOMETRY && g_decoded_layer, "decoded %u times (stage %u, layer %d)", g_decodes,
        (uint32_t)g_decoded_stage, g_decoded_layer);
  r->on_program_decoded = NULL;
  g_regs[0x800 + 16u * 4u] = 0;
}

/* Programs that end just before memory that is not there. They are read a
 * piece at a time, each larger than the one before: the piece that reaches
 * past the end must still give what lies before it. */
#define EDGE_FILLER_MAX 700u
#define EDGE_BYTES 0x3000u     /* at the end of the test's memory: the largest, and room */
#define EDGE_ALIGN 64u
static uint32_t edge_program(const uint8_t *sph, const uint64_t *before, uint32_t before_count, uint32_t filler, const uint64_t *after,
                             uint32_t after_count) {
  static uint64_t code[EDGE_FILLER_MAX + 16u];
  uint32_t n = 0;
  for (uint32_t i = 0; i < before_count; i++) code[n++] = before[i];
  for (uint32_t i = 0; i < filler; i++) code[n++] = MOV32I(40, i);
  for (uint32_t i = 0; i < after_count; i++) code[n++] = after[i];
  const uint32_t words = n + (n + 2u) / 3u + 2u; /* a scheduling word for every three, and the end marker with its own */
  const uint32_t bytes = SM_SPH_BYTES + 8u * words;
  const uint32_t offset = (uint32_t)(GPU_BASE + GPU_BYTES - PROGRAM_REGION - bytes) & ~(EDGE_ALIGN - 1u);
  write_program(offset, sph, code, n);
  return offset;
}
static void test_program_at_the_end(Raster3d *r) {
  static uint8_t saved[EDGE_BYTES];
  uint8_t *tail = g_gpu + GPU_BYTES - EDGE_BYTES;
  memcpy(saved, tail, sizeof(saved));
  uint8_t vs_sph[SM_SPH_BYTES], ps_sph[SM_SPH_BYTES], no_sph[SM_SPH_BYTES];
  memcpy(vs_sph, g_gpu + (PROGRAM_REGION - GPU_BASE) + VS_OFFSET, sizeof(vs_sph));
  memcpy(ps_sph, g_gpu + (PROGRAM_REGION - GPU_BASE) + PS_OFFSET, sizeof(ps_sph));
  memset(no_sph, 0, sizeof(no_sph));
  const uint64_t position[] = {ALD(0, 0x80, 4), AST(0, 0x70, 4)}, colour[] = {ALD(4, 0x90, 4), AST(4, 0x80, 4), EXIT()};
  const uint64_t green[] = {MOV32I(0, 0), MOV32I(1, 0x3f800000u), MOV32I(2, 0), MOV32I(3, 0x3f800000u), EXIT()};
  const uint64_t store[] = {MOV32I(6, (uint32_t)COMPUTE_OUT), MOV32I(9, 1), RED_ADD_U32(9, 6), EXIT()};
  /* Less than the first read, more than it, and more than the second. */
  static const uint32_t k_filler[] = {1u, 300u, EDGE_FILLER_MAX};
  for (uint32_t c = 0; c < 3u * sizeof(k_filler) / sizeof(k_filler[0]); c++) {
    const uint32_t filler = k_filler[c / 3u], stage = c % 3u;
    memset(tail, 0xee, EDGE_BYTES);
    base_state(RT, false, PS_OFFSET);
    raster3d_begin_submission(r);
    if (stage == 2u) {
      const uint32_t offset = edge_program(no_sph, NULL, 0, filler, store, 4);
      Compute_Launch launch;
      static uint32_t cregs[COMPUTE_REGISTER_WORDS];
      compute_launch(&launch, 1u, 0u, cregs);
      launch.program_offset = offset + SM_SPH_BYTES;
      memset(g_gpu + (COMPUTE_OUT - GPU_BASE), 0, 4u);
      const bool no_memo = r->no_compute_memo;
      r->no_compute_memo = true;
      raster3d_compute(r, &launch, cregs, &k_mem);
      r->no_compute_memo = no_memo;
      uint32_t total;
      memcpy(&total, g_gpu + (COMPUTE_OUT - GPU_BASE), sizeof(total));
      CHECK(total == COMPUTE_THREADS, "a compute program of %u words before the end runs (%u)", filler, total);
      continue;
    }
    const uint32_t offset = stage ? edge_program(ps_sph, NULL, 0, filler, green, 5) : edge_program(vs_sph, position, 2, filler, colour, 3);
    g_regs[0x801 + 16u * (stage ? 5u : 1u)] = offset;
    clear_to(r, 0.0f, 0.0f, 0.0f, 1.0f);
    vertex(0, -1.0f, -1.0f, 0, 1, 0, 1);
    vertex(1, 3.0f, -1.0f, 0, 1, 0, 1);
    vertex(2, -1.0f, 3.0f, 0, 1, 0, 1);
    draw_arrays(r, 4, 3);
    raster3d_flush(r, &k_mem);
    CHECK(rgba_is(pixel(RT, false, 32, 32), 0, 255, 0, 255), "a %s program of %u words before the end draws (%08x)",
          stage ? "pixel" : "vertex", filler, *(const uint32_t *)(const void *)pixel(RT, false, 32, 32));
  }
  /* One that has no end there is cut off, and that is said. (As a geometry
   * program: decoded, not run.) */
  static char events[LOG_EVENT_LINES * 512u];
  (void)log_take_events(events, sizeof(events));
  const uint32_t endless = GPU_BYTES - 0x1000u;
  for (uint32_t w = 0; w < (0x1000u - SM_SPH_BYTES) / 8u; w++) {
    const uint64_t word = w % 4u ? MOV32I(40, w) : 0x001f8000fc0007e0ull;
    memcpy(g_gpu + endless + SM_SPH_BYTES + 8u * w, &word, sizeof(word));
  }
  memcpy(g_gpu + endless, vs_sph, SM_SPH_BYTES);
  base_state(RT, false, PS_OFFSET);
  g_regs[0x800 + 16u * 4u] = 1u | ((uint32_t)SM_STAGE_GEOMETRY << 4);
  g_regs[0x801 + 16u * 4u] = (uint32_t)(GPU_BASE - PROGRAM_REGION) + endless;
  raster3d_begin_submission(r);
  draw_arrays(r, 4, 3);
  (void)log_take_events(events, sizeof(events));
  CHECK(strstr(events, "runs on into memory that cannot be read") != NULL, "a program without an end is said to be cut");
  g_regs[0x800 + 16u * 4u] = 0;
  memcpy(tail, saved, sizeof(saved));
}

/* A program that ran on into memory that was not there is read again once
 * it is, though the bytes seen before are the same. */
static void test_program_completed(Raster3d *r) {
  static uint8_t saved[EDGE_BYTES];
  uint8_t *tail = g_gpu + GPU_BYTES - EDGE_BYTES;
  memcpy(saved, tail, sizeof(saved));
  uint8_t sph[SM_SPH_BYTES];
  memcpy(sph, g_gpu + (PROGRAM_REGION - GPU_BASE) + PS_OFFSET, sizeof(sph));
  static uint64_t code[EDGE_FILLER_MAX];
  const uint64_t green[] = {MOV32I(0, 0), MOV32I(1, 0x3f800000u), MOV32I(2, 0), MOV32I(3, 0x3f800000u), EXIT()};
  for (uint32_t i = 0; i < EDGE_FILLER_MAX - 105u; i++) code[i] = MOV32I(40, i);
  memcpy(code + EDGE_FILLER_MAX - 105u, green, sizeof(green));
  const uint64_t cut = GPU_BASE + GPU_BYTES - EDGE_BYTES + 0x1000u; /* a page's end */
  const uint64_t faults = r->stats.shader_faults;
  for (uint32_t c = 0; c < 2u; c++) { /* cut in the first 2 KiB, and after */
    const uint32_t offset = (uint32_t)(cut - PROGRAM_REGION) - (c ? 0xc00u : 0x400u);
    write_program(offset, sph, code, EDGE_FILLER_MAX - 100u);
    for (uint32_t i = 0; i < 3u; i++) {
      base_state(RT, false, PS_OFFSET);
      g_regs[0x801 + 16u * 5u] = offset;
      g_unreadable_from = i ? 0 : cut;
      raster3d_begin_submission(r);
      clear_to(r, 0.0f, 0.0f, 0.0f, 1.0f);
      vertex(0, -1.0f, -1.0f, 1, 0, 0, 1);
      vertex(1, 3.0f, -1.0f, 1, 0, 0, 1);
      vertex(2, -1.0f, 3.0f, 1, 0, 0, 1);
      draw_arrays(r, 4, 3);
      raster3d_flush(r, &k_mem);
      CHECK(rgba_is(pixel(RT, false, 32, 32), 0, 255, 0, 255) == (i > 0), "draw %u of a program that was cut (%u)", i, c);
    }
  }
  memcpy(tail, saved, sizeof(saved));
  r->stats.shader_faults = faults; /* the cut one ran off its end */
}

/* A geometry stage that hands each triangle on and only chooses its layer,
 * as Unreal Engine 4 fills the slices of a volume: one draw, an instance a
 * slice, each slice another colour. Written the way the compiler does: the
 * number of a vertex from the primitive's, a test that the primitive has
 * it, its place, its inputs. */
#define GS_COPY_OFFSET 0x26f000u
#define VS_SLICE_OFFSET 0x26f800u
#define GS_COPY_SLICES 4u
#define GS_INFO_REG 10u
#define GS_LAYER_FROM 0x94u
#define S2R_INFO(d) (0xf0c8000001d70000ull | (d))
#define MOVE(d, b) (0x5c98078000070000ull | (uint64_t)(b) << 20 | (d))
#define VMAD_NUMBER(d, a, c) (0x5f04000020070000ull | (uint64_t)(c) << 39 | (uint64_t)(a) << 20 | (uint64_t)(a) << 8 | (d))
#define VSETP_ABSENT(p, a, b) (0x50f41ba060070007ull | (uint64_t)(b) << 20 | (uint64_t)(a) << 8 | (uint64_t)(p) << 3)
#define ISBERD(d, a) (0xefd0000000070000ull | (uint64_t)(a) << 8 | (d))
#define MOV32I_IF(p, d, v) (0x010000000000f000ull | (uint64_t)(v) << 20 | (uint64_t)(p) << 16 | (d))
#define ALD_OF(d, at, n, v) (0xefd800000007ff00ull | (uint64_t)((n) - 1u) << 47 | (uint64_t)(v) << 39 | (uint64_t)(at) << 20 | (d))
#define AST_TO(d, at, n) (0xeff000000007ff00ull | (uint64_t)((n) - 1u) << 47 | (uint64_t)(at) << 20 | (d))
#define OUT_EMIT() 0xfbe000800ff70000ull
#define QUARTER_OF(d, a) (0x1e00000000070000ull | 0x3e800000ull << 20 | (uint64_t)(a) << 8 | (d)) /* FMUL32I */
/* The program; `odd`: 0 as it should be, else one thing is different. */
static uint32_t layer_copy_code(uint64_t *code, uint32_t odd) {
  uint32_t n = 0;
  code[n++] = S2R_INFO(GS_INFO_REG);
  code[n++] = MOVE(0, 255);
  for (uint32_t k = 0; k < 3u; k++) {
    const uint32_t v = odd == 1u ? 2u - k : k; /* the triangle turned round */
    code[n++] = MOV32I(11, v);
    code[n++] = VMAD_NUMBER(12, GS_INFO_REG, 11);
    code[n++] = VSETP_ABSENT(0, GS_INFO_REG, 11);
    code[n++] = ISBERD(4, 12);
    code[n++] = MOV32I_IF(0, 4, 0x80000000u);
    code[n++] = ALD_OF(16, 0x70, 4, 4);
    code[n++] = ALD_OF(20, 0x80, 4, 4);
    code[n++] = ALD_OF(24, 0x90, 2, 4);
    if (odd == 2u && k == 1u) code[n++] = MOVE(20, 21); /* a colour that is no copy */
    code[n++] = AST_TO(16, 0x70, 4);
    code[n++] = AST_TO(20, 0x80, odd == 3u ? 3 : 4);     /* a colour left out */
    code[n++] = AST_TO(25, odd == 4u && k == 2u ? 0x94 : 0x64, 1); /* no layer for one vertex */
    code[n++] = OUT_EMIT();
  }
  code[n++] = EXIT();
  return n;
}
static void layer_copy_state(uint32_t odd) {
  uint8_t sph[SM_SPH_BYTES];
  uint32_t words[SM_SPH_BYTES / 4u];
  memcpy(sph, g_gpu + (PROGRAM_REGION - GPU_BASE) + VS_OFFSET, sizeof(sph));
  sph[0x36] = 0xff; /* the vertex program writes generic 0 and 1 */
  const uint64_t vs[] = {ALD(0, 0x80, 4), AST(0, 0x70, 4), ALD(4, 0x90, 4), ALD(8, 0x2f8, 1), I2F_S32(9, 8), QUARTER_OF(9, 9),
                         AST(9, 0x80, 1) /* red: a quarter an instance */, AST(5, 0x84, 3), AST(4, 0x90, 1), AST(8, GS_LAYER_FROM, 1), EXIT()};
  write_program(VS_SLICE_OFFSET, sph, vs, sizeof(vs) / sizeof(vs[0]));
  memcpy(words, sph, sizeof(words));
  words[0] = (words[0] & ~(0xfu << 10)) | ((uint32_t)SM_STAGE_GEOMETRY << 10);
  words[2] = 1u << 24;                             /* run once a triangle */
  words[3] = (words[3] & ~(0xfu << 24)) | 7u << 24; /* a triangle strip */
  words[4] = (words[4] & ~0xfffu) | 3u;
  memcpy(sph, words, sizeof(sph));
  static uint64_t code[64];
  write_program(GS_COPY_OFFSET, sph, code, layer_copy_code(code, odd));
  g_vs_offset = VS_SLICE_OFFSET;
  base_state(RT, false, PS_OFFSET);
  g_vs_offset = VS_OFFSET;
  g_regs[0x800 + 16u * 4u] = 1u | ((uint32_t)SM_STAGE_GEOMETRY << 4);
  g_regs[0x801 + 16u * 4u] = GS_COPY_OFFSET;
  g_regs[REG_RT_LAYERS_TEST] = GS_COPY_SLICES;
  g_regs[REG_RT_ARRAY_PITCH_TEST] = RT_LAYER_BYTES / 4u;
  g_regs[0x487] = 0x0fac6881u;
  for (uint32_t i = 0; i < 4u; i++) vertex(i, i & 1u ? 1.0f : -1.0f, i & 2u ? 1.0f : -1.0f, 0, 1, 0, 1);
}
static void draw_slices(Raster3d *r) {
  Raster3d_Draw d;
  memset(&d, 0, sizeof(d));
  d.kind = RASTER_DRAW_ARRAYS;
  d.topology = TOPOLOGY_STRIP_TEST;
  d.count = 4;
  d.instances = GS_COPY_SLICES;
  raster3d_draw(r, g_regs, &g_bindings, &k_mem, &d);
}
static void test_layer_copy(Raster3d *r) {
  const uint32_t slice[2] = {10, 50};
  static const uint8_t k_red[GS_COPY_SLICES] = {0, 64, 128, 191};
  for (uint32_t odd = 0; odd < 5u; odd++) { /* only the first is what it should be */
    layer_copy_state(odd);
    raster3d_begin_submission(r);
    clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
    for (uint32_t i = 1; i < GS_COPY_SLICES; i++) raster3d_clear(r, g_regs, &k_mem, 0x3cu | (i << CLEAR_LAYER_SHIFT_TEST));
    draw_slices(r);
    raster3d_flush(r, &k_mem);
    for (uint32_t i = 0; i < GS_COPY_SLICES; i++)
      for (uint32_t k = 0; k < 2u; k++) { /* (both triangles) */
        const uint8_t *p = pixel(RT + i * RT_LAYER_BYTES, false, slice[k], slice[k]);
        if (!odd) CHECK(rgba_is(p, k_red[i], 255, 0, 255), "slice %u at %u: %08x", i, slice[k], *(const uint32_t *)(const void *)p);
        else if (i) CHECK(rgba_is(p, 0, 0, 255, 255), "program %u: slice %u is left alone (%08x)", odd, i, *(const uint32_t *)(const void *)p);
      }
  }
  static Sm_Program known;
  layer_copy_state(0);
  sm_program_decode(g_gpu + (PROGRAM_REGION - GPU_BASE) + GS_COPY_OFFSET, SM_SPH_BYTES + 8u * 64u, PROGRAM_REGION + GS_COPY_OFFSET, &known);
  CHECK(known.layer_from == GS_LAYER_FROM && known.copied_generic[0] == 0xfu && !known.unknown_ops,
        "recognised: the layer from 0x%x, copies 0x%x, %u words not known", known.layer_from, known.copied_generic[0], known.unknown_ops);
  /* The GPU path: a record an instance, each into another target. */
  static Gpu_Stream stream;
  layer_copy_state(0);
  Seen_Draw seen;
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  raster3d_begin_submission(r);
  uint32_t ids[GS_COPY_SLICES] = {0};
  draw_slices(r);
  raster3d_flush(r, &k_mem);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  uint32_t found = 0;
  for (uint32_t i = 0; i < GS_COPY_SLICES; i++)
    for (uint32_t k = 0; k < RASTER_GPU_SURFACES; k++) {
      const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[k];
      if (!s->in_use || s->address != RT + i * RT_LAYER_BYTES) continue;
      ids[i] = s->id;
      found++;
      break;
    }
  CHECK(seen.count == GS_COPY_SLICES && found == GS_COPY_SLICES && seen.last.targets[0].id == ids[GS_COPY_SLICES - 1u],
        "GPU: a record and a slice an instance (%u records, %u slices, the last into %x of %x)", seen.count, found, seen.last.targets[0].id,
        ids[GS_COPY_SLICES - 1u]);
  raster3d_set_gpu(r, NULL);
  raster3d_gpu_forget(r);
  g_regs[0x800 + 16u * 4u] = 0;
}

/* A clear is limited to the clear rectangle and to viewport 0's clip as the
 * register says, depth and stencil as well as colour. */
#define CLEAR_CLIP_TEST 16u
static void test_clear_limits(Raster3d *r) {
  static const struct {
    uint32_t control, rows, columns; /* the register; what it limits */
  } k_cases[] = {{0x1000u, 0, 1}, {0x10u, 1, 0}, {0x1010u, 1, 1}, {0u, 0, 0}};
  for (size_t i = 0; i < sizeof(k_cases) / sizeof(k_cases[0]); i++) {
    base_state(RT, false, PS_OFFSET);
    g_regs[0x3f8] = (uint32_t)(ZT >> 32);
    g_regs[0x3f9] = (uint32_t)ZT;
    g_regs[0x3fa] = ZT_Z24S8;
    g_regs[0x3fb] = 0;
    g_regs[0x48a] = g_regs[0x48b] = RT_SIZE;
    g_regs[0x54e] = 1;
    g_regs[0x4e7] = 0xffu;
    raster3d_begin_submission(r);
    memcpy(&g_regs[0x364], &(float){1.0f}, 4);
    g_regs[0x43e] = 0;
    clear_to(r, 0.0f, 0.0f, 1.0f, 1.0f);
    raster3d_clear(r, g_regs, &k_mem, 1u);
    g_regs[0x300] = CLEAR_CLIP_TEST << 16; /* viewport 0's clip: the left columns */
    g_regs[0x301] = (uint32_t)RT_SIZE << 16;
    g_regs[0x35b] = (uint32_t)RT_SIZE << 16; /* the clear rectangle: the top rows */
    g_regs[0x35c] = CLEAR_CLIP_TEST << 16;
    g_regs[0x43e] = k_cases[i].control;
    memcpy(&g_regs[0x364], &(float){0.0f}, 4);
    clear_to(r, 1.0f, 0.0f, 0.0f, 1.0f);
    raster3d_clear(r, g_regs, &k_mem, 1u);
    raster3d_flush(r, &k_mem);
    for (uint32_t p = 0; p < 4u; p++) {
      const uint32_t x = p & 1u ? 40u : 4u, y = p & 2u ? 40u : 4u;
      const bool in = !(k_cases[i].columns && x >= CLEAR_CLIP_TEST) && !(k_cases[i].rows && y >= CLEAR_CLIP_TEST);
      CHECK(rgba_is(pixel(RT, false, x, y), in ? 255 : 0, 0, in ? 0 : 255, 255), "control 0x%x: colour at %u,%u", k_cases[i].control, x, y);
      CHECK((depth24_at(x, y) == 0) == in, "control 0x%x: depth at %u,%u is %06x", k_cases[i].control, x, y, depth24_at(x, y));
    }
    /* The records of the GPU path: the colour's, then the depth's (the last, which `seen` keeps). */
    static Gpu_Stream stream;
    static State_Draws seen;
    memset(&seen, 0, sizeof(seen));
    gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, state_drain, &seen);
    raster3d_gpu_forget(r);
    raster3d_set_gpu(r, &stream);
    raster3d_clear(r, g_regs, &k_mem, 0x3cu | 1u);
    gpu_stream_publish(&stream);
    state_drain(&seen, NULL, 0);
    raster3d_set_gpu(r, NULL);
    const Gpu_Rec_Clear *c = &seen.clear;
    CHECK((c->flags & GPU_CLEAR_DEPTH) && c->rect[0] == 0 && c->rect[1] == 0 &&
              c->rect[2] == (k_cases[i].columns ? CLEAR_CLIP_TEST : RT_SIZE) && c->rect[3] == (k_cases[i].rows ? CLEAR_CLIP_TEST : RT_SIZE),
          "control 0x%x: the GPU's depth clear is %dx%d", k_cases[i].control, c->rect[2], c->rect[3]);
  }
  g_regs[0x43e] = g_regs[0x300] = g_regs[0x301] = g_regs[0x35b] = g_regs[0x35c] = 0;
  g_regs[0x54e] = 0;
}

static void test_program_copies(Raster3d *r) {
  for (uint32_t i = 0; i < PS_COPIES; i++) write_copy(i, i & 1u);
  raster3d_begin_submission(r);
  CHECK(copy_draws(r, 0, 0u) && copy_draws(r, 1, 1u), "the two programs"); /* (and the vertex program is known) */
  r->on_program_decoded = count_decode;
  g_decodes = 0;
  uint32_t wrong = 0;
  for (uint32_t pass = 0; pass < 2u; pass++) {
    raster3d_begin_submission(r);
    for (uint32_t i = 0; i < PS_COPIES; i++) wrong += !copy_draws(r, i, i & 1u);
  }
  CHECK(!wrong && !g_decodes, "%u copies draw as the two programs they are (%u wrong), none decoded again (%u)", PS_COPIES, wrong, g_decodes);
  write_copy(4, 1u); /* the other known program */
  write_copy(6, 2u); /* a new one */
  raster3d_begin_submission(r);
  CHECK(copy_draws(r, 4, 1u) && g_decodes == 0u, "a copy that became the other program (%u decoded)", g_decodes);
  CHECK(copy_draws(r, 6, 2u) && g_decodes == 1u, "a copy that became a new program (%u decoded)", g_decodes);
  CHECK(copy_draws(r, 2, 0u) && copy_draws(r, 8, 0u) && copy_draws(r, 0, 0u) && g_decodes == 1u, "the others are what they were");
  write_copy(6, 0u);
  raster3d_begin_submission(r);
  CHECK(copy_draws(r, 6, 0u) && g_decodes == 1u, "... and back (%u decoded)", g_decodes);
  /* A compute program is known by its address too: its profile goes by it. */
  static uint32_t cregs[COMPUTE_REGISTER_WORDS];
  Compute_Launch launch;
  uint8_t no_sph[SM_SPH_BYTES];
  memset(no_sph, 0, sizeof(no_sph));
  const uint64_t code[] = {MOV32I(7, 0x5ca1ab1eu), EXIT()};
  g_decodes = 0;
  for (uint32_t i = 0; i < 4u; i++) {
    const uint32_t at = PS_COPIES_OFFSET + (i & 1u) * PS_COPIES_STRIDE;
    memset(g_gpu + (PROGRAM_REGION - GPU_BASE) + at, 0, PS_COPIES_STRIDE);
    write_program(at, no_sph, code, sizeof(code) / sizeof(code[0]));
    compute_launch(&launch, 1u, 0, cregs);
    launch.program_offset = at + SM_SPH_BYTES;
    raster3d_begin_submission(r);
    raster3d_compute(r, &launch, cregs, &k_mem);
  }
  CHECK(g_decodes == 2u, "two copies of a compute program are two (%u decoded)", g_decodes);
  r->on_program_decoded = NULL;
}

/* ---- limits: what is past them, and what no longer is ---- */

/* A window of `bytes` at BIG_BASE for one test; false without the memory. */
static bool big_open(uint64_t bytes) {
  g_big = (uint8_t *)calloc(1, bytes);
  g_big_bytes = g_big ? bytes : 0;
  CHECK(g_big, "memory for a large target or texture");
  return g_big != NULL;
}
static void big_close(void) {
  free(g_big);
  g_big = NULL;
  g_write_check = NULL;
  g_gpu_rt_bl = false;
  g_gpu_rt_offset = 0;
  g_rt_width = g_rt_height = RT_SIZE;
}

/* A target past the 64 MiB its guest bytes go through at once: drawn into,
 * and they go up in bands. It cannot be read back, which is said. */
#define HUGE_SIZE 4224u /* squared, at 4 bytes: 68 MiB */
static uint32_t g_huge_rows, g_huge_wrong;
static void huge_check(const Gpu_Rec_Texture_Write *w, const uint8_t *rows) {
  if (w->width != HUGE_SIZE) return;
  for (uint32_t y = 0; y < w->height; y++)
    for (uint32_t x = 0; x < HUGE_SIZE; x++) {
      uint32_t v;
      memcpy(&v, rows + (size_t)y * w->bytes_per_row + x * 4u, sizeof(v));
      g_huge_wrong += v != big_texel(x, w->y + y);
    }
  g_huge_rows += w->height;
}
static void test_gpu_huge_target(Raster3d *r) {
  static Gpu_Stream stream;
  if (!big_open(block_linear_size(HUGE_SIZE * 4u, HUGE_SIZE, BIG_BLOCK_HEIGHT_LOG2))) return;
  for (uint32_t y = 0; y < HUGE_SIZE; y++)
    for (uint32_t x = 0; x < HUGE_SIZE; x++) {
      const uint32_t v = big_texel(x, y);
      memcpy(g_big + block_linear_offset(x * 4u, y, HUGE_SIZE * 4u, BIG_BLOCK_HEIGHT_LOG2), &v, sizeof(v));
    }
  g_rt_width = g_rt_height = HUGE_SIZE;
  g_gpu_rt_bl = true;
  g_gpu_rt_offset = BIG_BASE - RT_BL;
  g_huge_rows = g_huge_wrong = 0;
  g_write_check = huge_check;
  const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
  CHECK(seen.count == 1u, "a 68 MiB target is drawn into (%u draws)", seen.count);
  CHECK(g_huge_rows == HUGE_SIZE && !g_huge_wrong, "its guest bytes go up in bands (%u rows, %u wrong texels)", g_huge_rows,
        g_huge_wrong);
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
  const uint32_t features = GPU_CONSUMER_READBACK, before = log_limit_hits(LOG_LIMIT_READBACK);
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, &stream);
  raster3d_gpu_read_back(r, &k_mem, BIG_BASE, 16u);
  CHECK(log_limit_hits(LOG_LIMIT_READBACK) > before, "it is too large to read back, and that is said");
  raster3d_set_gpu(r, NULL);
  big_close();
}

/* A copy out of a target past 4 MiB (Raster3d.readback) reads what was drawn. */
static void test_gpu_read_back_large(Raster3d *r) {
  static Gpu_Stream stream;
  if (!big_open(block_linear_size(BIG_ROW, BIG_HEIGHT, BIG_BLOCK_HEIGHT_LOG2))) return;
  g_rt_width = BIG_WIDTH;
  g_rt_height = BIG_HEIGHT;
  g_gpu_rt_bl = true;
  g_gpu_rt_offset = BIG_BASE - RT_BL;
  (void)gpu_draw_once(r, FRONT_CW_REG);
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, readback_consumer, NULL);
  const uint32_t features = GPU_CONSUMER_READBACK;
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, &stream);
  g_readbacks = 0;
  raster3d_gpu_read_back(r, &k_mem, BIG_BASE, 16u);
  uint32_t wrong = 0;
  for (uint32_t y = 0; y < BIG_HEIGHT; y++)
    for (uint32_t x = 0; x < BIG_WIDTH; x++) {
      const uint8_t *g = g_big + block_linear_offset(x * 4u, y, BIG_ROW, BIG_BLOCK_HEIGHT_LOG2);
      wrong += g[0] != (uint8_t)x || g[1] != (uint8_t)y || g[2] != 0x5a || g[3] != 0x70u;
    }
  CHECK(g_readbacks == 1u && !wrong, "a 2560x1376 target is read back whole (%u asks, %u wrong texels)", g_readbacks, wrong);
  raster3d_gpu_read_back(r, &k_mem, BIG_BASE, 16u);
  CHECK(g_readbacks == 1u, "and once (%u)", g_readbacks);
  raster3d_set_gpu(r, NULL);
  big_close();
}

/* Targets in plain rows past 4 MiB: 1920x1080 at 4 and 8 bytes a texel take
 * two and four of the ring's eight slots side by side, whatever came before. */
#define ROWS_FULL_WIDTH 1920u
#define ROWS_FULL_HEIGHT 1080u
#define ROWS_FULL_BYTES (ROWS_FULL_WIDTH * ROWS_FULL_HEIGHT * 4u)
#define ROWS_FULL_TARGETS 3u
#define RGBA16F_FORMAT_TEST 0xCAu
static bool rows_full_holds(uint32_t k, uint64_t bytes, uint8_t value) {
  const uint8_t *at = g_big + (uint64_t)k * ROWS_FULL_BYTES;
  for (uint64_t i = 0; i < bytes; i++)
    if (at[i] != value) return false;
  return true;
}
static void test_gpu_rows_target_full(Raster3d *r) {
  static Gpu_Stream stream;
  if (!big_open((uint64_t)ROWS_FULL_TARGETS * ROWS_FULL_BYTES)) return;
  const uint32_t features = GPU_CONSUMER_READBACK | GPU_CONSUMER_READBACK_LATER, format = g_rt_format;
  g_rt_width = ROWS_FULL_WIDTH;
  g_rt_height = ROWS_FULL_HEIGHT;
  (void)gpu_draw_once(r, FRONT_CW_REG); /* the vertices, and a target like those below */
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, rows_wait, &stream);
  memcpy(g_stream_header + GPU_STREAM_OFF_CONSUMER, &features, sizeof(features));
  raster3d_set_gpu(r, &stream);
  g_rows_answer = 0x01;
  for (uint32_t k = 0; k < 4u; k++) { /* and whatever earlier tests left in rows */
    small_submission(r);
    raster3d_end_frame(r);
    raster3d_fence(r, &k_mem);
  }
  g_rows_asks = 0;
  /* Three in one submission are six slots; again, they wrap around the end. */
  for (uint32_t round = 0; round < 3u; round++) {
    g_rows_answer = (uint8_t)(0x21u + round);
    raster3d_begin_submission(r);
    for (uint32_t k = 0; k < ROWS_FULL_TARGETS; k++) {
      base_state(BIG_BASE + (uint64_t)k * ROWS_FULL_BYTES, false, PS_OFFSET);
      draw_arrays(r, 4, 3);
    }
    for (uint32_t f = 0; f < 3u; f++) {
      raster3d_fence(r, &k_mem);
      raster3d_end_frame(r);
    }
    raster3d_fence(r, &k_mem);
    for (uint32_t k = 0; k < ROWS_FULL_TARGETS; k++)
      CHECK(rows_full_holds(k, ROWS_FULL_BYTES, g_rows_answer), "1080p target %u in rows reaches guest memory (round %u)", k, round);
  }
  CHECK(g_rows_asks == 3u * ROWS_FULL_TARGETS, "each drawing asked for once (%u asks)", g_rows_asks);
  /* At 8 bytes a texel: four slots, the second time past the ring's end. */
  g_rows_asks = 0;
  g_rt_format = RGBA16F_FORMAT_TEST;
  g_rt_pitch = ROWS_FULL_WIDTH * 8u;
  for (uint32_t round = 0; round < 2u; round++) {
    g_rows_answer = (uint8_t)(0x3cu + round);
    raster3d_begin_submission(r);
    base_state(BIG_BASE, false, PS_OFFSET);
    draw_arrays(r, 4, 3);
    for (uint32_t f = 0; f < 3u; f++) {
      raster3d_fence(r, &k_mem);
      raster3d_end_frame(r);
    }
    CHECK(g_rows_asks == round + 1u && rows_full_holds(0, 2u * (uint64_t)ROWS_FULL_BYTES, g_rows_answer),
          "one of 16 MiB does too (%u asks)", g_rows_asks);
  }
  raster3d_set_gpu(r, NULL);
  g_rt_format = format;
  g_rt_pitch = 0;
  big_close();
}

/* A second colour target and a depth target past the size that goes through
 * the buffers at once are drawn into beside a small first one. Left out,
 * a pass kept what they held before, and nothing said so. */
#define EXTRA_SIZE 4096u
#define R8_UNORM_FORMAT_TEST 0xF3u
#define ZT_ZF32_X24S8 0x19u /* 8 bytes: 128 MiB here */
static void test_gpu_large_extra_targets(Raster3d *r) {
  static Gpu_Stream stream;
  Seen_Draw seen;
  (void)gpu_draw_once(r, FRONT_CW_REG); /* the vertices */
  memset(&seen, 0, sizeof(seen));
  gpu_stream_init(&stream, g_stream_header, (uint8_t *)g_stream_ring, GPU_RING_BYTES, stream_wait, &seen);
  raster3d_set_gpu(r, &stream);
  g_rt_width = g_rt_height = EXTRA_SIZE;
  base_state(BIG_BASE, true, PS_OFFSET);
  g_rt_width = g_rt_height = RT_SIZE;
  g_regs[0x204] = R8_UNORM_FORMAT_TEST;
  g_regs[0x210] = 1u; /* RT1: RGBA16F, 128 MiB */
  g_regs[0x211] = 0;
  g_regs[0x212] = g_regs[0x213] = EXTRA_SIZE;
  g_regs[0x214] = RGBA16F_FORMAT_TEST;
  g_regs[0x215] = 1u << 4;
  g_regs[0x487] = 2u | (0u << 4) | (1u << 7);
  g_regs[0x681] = 0x1111;
  g_regs[0x3f8] = 2u;
  g_regs[0x3f9] = 0;
  g_regs[0x3fa] = ZT_ZF32_X24S8;
  g_regs[0x48a] = g_regs[0x48b] = EXTRA_SIZE;
  g_regs[0x54e] = 1;
  g_regs[0x4b3] = g_regs[0x4ba] = 1; /* depth test and write */
  g_regs[0x4c3] = 0x207; /* always */
  raster3d_begin_submission(r);
  draw_arrays(r, 4, 3);
  raster3d_flush(r, &k_mem);
  gpu_stream_publish(&stream);
  stream_drain(&seen);
  CHECK(seen.count == 1u && seen.last.targets[0].id && seen.last.targets[1].id, "both colour targets are drawn into (%u draws, ids %u %u)",
        seen.count, seen.last.targets[0].id, seen.last.targets[1].id);
  CHECK(seen.last.depth_id, "and the depth target");
  raster3d_set_gpu(r, NULL);
}

/* Textures past the 64 MiB read buffer go up in pieces: an array a layer at
 * a time, a 3D one a row of blocks deep at a time. Every texel against the
 * decoder's, given the whole texture at once. */
#define PIECE_SIZE 1024u
#define PIECE_LAYERS 17u /* 4 MiB each */
#define PIECE_DEPTH_LOG2 2u
static uint8_t *g_pieces; /* the decoded texture */
static uint32_t g_piece_rows, g_piece_wrong;
static void piece_check(const Gpu_Rec_Texture_Write *w, const uint8_t *rows) {
  if (w->width != PIECE_SIZE) return;
  const size_t row = PIECE_SIZE * 4u;
  for (uint32_t y = 0; y < w->height; y++)
    g_piece_wrong += w->bytes_per_row != row || w->layer >= PIECE_LAYERS ||
                     memcmp(rows + y * row, g_pieces + ((size_t)w->layer * PIECE_SIZE + w->y + y) * row, row) != 0;
  g_piece_rows += w->height;
}
static void test_gpu_texture_pieces(Raster3d *r) {
  g_pieces = (uint8_t *)malloc((size_t)PIECE_SIZE * PIECE_SIZE * 4u * PIECE_LAYERS * 2u); /* and the decoder's rows */
  CHECK(g_pieces, "memory for the decoded texture");
  if (!g_pieces) return;
  for (uint32_t volume = 0; volume < 2u; volume++) {
    uint32_t tic[8] = {0};
    tic[0] = 0x08u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) | (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
    tic[1] = (uint32_t)BIG_BASE;
    tic[2] = (uint32_t)(BIG_BASE >> 32) | (3u << 21); /* block linear */
    tic[3] = (4u << 3) | (volume ? PIECE_DEPTH_LOG2 << 6 : 0u);
    tic[4] = (PIECE_SIZE - 1u) | ((volume ? 2u : 5u) << 23); /* 3D / 2D array */
    tic[5] = (PIECE_SIZE - 1u) | ((PIECE_LAYERS - 1u) << 16) | (1u << 31);
    Tex_Header h;
    tex_header_parse(tic, &h);
    const uint64_t raw = tex_read_bytes(&h);
    CHECK(raw > RASTER_TEXTURE_RAW_BYTES, "a texture past the read buffer (%llu bytes)", (unsigned long long)raw);
    if (!big_open(raw)) break;
    uint32_t v = 0x12345678u;
    for (uint64_t i = 0; i + 4u <= raw; i += 4u) {
      v = v * 1664525u + 1013904223u;
      memcpy(g_big + i, &v, sizeof(v));
    }
    Tex_Image image;
    CHECK(tex_decode(&h, g_big, g_pieces, &image) && image.layers == PIECE_LAYERS, "the decoder takes it whole");
    g_piece_rows = g_piece_wrong = 0;
    g_write_check = piece_check;
    g_tic_override = tic;
    g_gpu_textured = true;
    const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
    g_gpu_textured = false;
    g_tic_override = NULL;
    CHECK(seen.count == 1u && seen.textures == 1u, "%s of 68 MiB is sampled (%u draws, %u textures)",
          volume ? "a 3D texture" : "an array", seen.count, seen.textures);
    CHECK(g_piece_rows == PIECE_SIZE * PIECE_LAYERS && !g_piece_wrong, "every texel goes up where it belongs (%u rows, %u wrong)",
          g_piece_rows, g_piece_wrong);
    big_close();
  }
  free(g_pieces);
  g_pieces = NULL;
}

/* What cannot go up in pieces is refused from its header, at every draw
 * that binds it: nothing hashed, read or created, and said so. */
#define TIC_ASTC_4X4 0x40u
#define TIC_RGBA8 0x08u
#define REFUSED_MEMORY_BYTES (640ull << 20) /* the largest of them */
static uint32_t g_refused_writes;
static void refused_check(const Gpu_Rec_Texture_Write *w, const uint8_t *rows) {
  (void)w;
  (void)rows;
  g_refused_writes++;
}
static void test_gpu_texture_refused(Raster3d *r) {
  static const struct {
    const char *what;
    uint32_t format, type, width, height, depth, compression;
  } k_cases[] = {
      {"an array of 300 layers past the read buffer", TIC_RGBA8, 5u, 256u, 256u, 300u, 0},
      {"an array of 300 small layers", TIC_RGBA8, 5u, 64u, 64u, 300u, 0},
      {"a 3D texture of 300 slices", TIC_RGBA8, 2u, 64u, 64u, 300u, 0},
      {"an array of 544 MiB on the GPU", TIC_RGBA8, 5u, 2048u, 2048u, 34u, 0},
      {"an ASTC array on a device with only BCn", TIC_ASTC_4X4, 5u, 1024u, 1024u, 70u, GPU_COMPRESSION_BC},
  };
  if (!big_open(REFUSED_MEMORY_BYTES)) return; /* any read of it that is not refused finds memory */
  const uint32_t compression = r->gpu_compression;
  for (uint32_t i = 0; i < sizeof(k_cases) / sizeof(k_cases[0]); i++) {
    uint32_t tic[8] = {0};
    tic[0] = k_cases[i].format | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) | (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
    tic[1] = (uint32_t)BIG_BASE;
    tic[2] = (uint32_t)(BIG_BASE >> 32) | (3u << 21); /* block linear */
    tic[3] = 4u << 3;
    tic[4] = (k_cases[i].width - 1u) | (k_cases[i].type << 23);
    tic[5] = (k_cases[i].height - 1u) | ((k_cases[i].depth - 1u) << 16) | (1u << 31);
    raster3d_set_gpu_compression(r, k_cases[i].compression);
    const uint64_t hashed = r->gpu_stats.hashed_bytes, full = r->gpu_stats.full_hashes;
    const uint32_t before = log_limit_hits(LOG_LIMIT_TEXTURE);
    g_refused_writes = 0;
    g_write_check = refused_check;
    g_tic_override = tic;
    g_gpu_textured = true;
    (void)gpu_draw_once(r, FRONT_CW_REG);
    (void)gpu_draw_once(r, FRONT_CW_REG);
    g_gpu_textured = false;
    g_tic_override = NULL;
    CHECK(!g_refused_writes, "%s: nothing of it goes up (%u writes)", k_cases[i].what, g_refused_writes);
    CHECK(r->gpu_stats.hashed_bytes == hashed && r->gpu_stats.full_hashes == full, "%s: refused before it is read (%llu bytes hashed)",
          k_cases[i].what, (unsigned long long)(r->gpu_stats.hashed_bytes - hashed));
    CHECK(log_limit_hits(LOG_LIMIT_TEXTURE) >= before + 2u, "%s: said so at both draws", k_cases[i].what);
  }
  raster3d_set_gpu_compression(r, compression);
  big_close();
}

/* A program that runs on past the words the decoder takes is not drawn, and
 * said so; one that ends before them, with more after it, is. */
#define LONG_PROGRAM_WORDS 6000u
#define LONG_PROGRAM_END 4000u /* an instruction word of its bundle */
#define EXIT_WORD 0xe30000000007000full
#define NOP_WORD 0x50b0000000070f00ull
static void test_long_program(Raster3d *r) {
  if (!big_open(SM_SPH_BYTES + LONG_PROGRAM_WORDS * 8u)) return;
  for (uint32_t ends = 0; ends < 2u; ends++) {
    memset(g_big, 0, g_big_bytes);
    memcpy(g_big, &g_gpu[PROGRAM_REGION + PS_OFFSET - GPU_BASE], SM_SPH_BYTES + 32u); /* its header and first bundle */
    for (uint32_t i = 4; i < LONG_PROGRAM_WORDS; i++) {
      const uint64_t word = i % 4u == 0 ? 0u : i + 1u == LONG_PROGRAM_WORDS || (ends && i == LONG_PROGRAM_END + 1u) ? EXIT_WORD : NOP_WORD;
      memcpy(g_big + SM_SPH_BYTES + i * 8u, &word, sizeof(word));
    }
    for (uint32_t i = 1; i < 4u; i++) { /* the first bundle may end the program */
      const uint64_t word = NOP_WORD;
      memcpy(g_big + SM_SPH_BYTES + i * 8u, &word, sizeof(word));
    }
    const uint32_t before = log_limit_hits(LOG_LIMIT_SHADER);
    raster3d_begin_submission(r);
    g_ps_override = (uint32_t)(BIG_BASE - PROGRAM_REGION);
    const Seen_Draw seen = gpu_draw_once(r, FRONT_CW_REG);
    g_ps_override = 0;
    const bool said = log_limit_hits(LOG_LIMIT_SHADER) > before;
    CHECK(seen.count == ends && said == !ends, "a program of %u words %s (%u draws, %s)", ends ? LONG_PROGRAM_END : LONG_PROGRAM_WORDS,
          ends ? "with more after its end is drawn" : "is left out, not cut", seen.count, said ? "warned" : "no warning");
  }
  big_close();
}

int main(void) {
  const size_t bytes = raster3d_storage_bytes();
  uint8_t *storage = (uint8_t *)malloc(bytes + 64u);
  if (!storage) {
    fprintf(stderr, "raster3d_test: no memory\n");
    return 1;
  }
  static Raster3d r;
  raster3d_init(&r, (uint8_t *)(((uintptr_t)storage + 63u) & ~(uintptr_t)63u), bytes);
  CHECK(r.ready, "renderer initialises");
  build_programs();
  test_triangle_and_blend(&r, false);
  test_triangle_and_blend(&r, true);
  test_clear_layer(&r);
  test_clear_ignores_write_mask(&r);
  test_one_colour_for_all_targets(&r);
  test_unwritten_attribute(&r);
  test_viewport_swizzle(&r);
  test_window_positions(&r);
  test_window_depth(&r);
  test_window_guard_band(&r);
  test_clear_transform_off(&r);
  test_window_origin(&r);
  test_window_origin_scissor(&r);
  test_window_origin_heights(&r);
  test_window_origin_scissor_heights(&r);
  test_rectangle(&r);
  test_rectangle_targets(&r);
  test_texture(&r);
  test_render_to_texture(&r);
  test_texture_change(&r);
  test_stencil(&r);
  test_stencil_flip_y(&r);
  test_depth_write_needs_test(&r);
  test_depth_bias(&r);
  test_depth_output(&r);
  test_derivatives(&r);
  test_worker_count_invariance(&r);
  test_gpu_vertex_stage(&r);
  test_stores_only(&r);
  test_gpu_colour_stores(&r);
  test_depth_clamp(&r);
  test_stream_out(&r);
  test_stream_out_shared(&r);
  test_vertex_pool_run(&r);
  test_many_textures(&r);
  test_stream_out_gpu(&r);
  test_layered(&r);
  test_target_layers(&r);
  test_viewport_index(&r);
  test_gpu_target_layers(&r);
  test_gpu_depth_chain(&r);
  test_gpu_viewport_merge(&r);
  test_instances_merged(&r);
  test_gpu_aliased_targets(&r);
  test_gpu_packed_upload(&r);
  test_gpu_compressed_upload(&r);
  test_gpu_tile_width(&r);
  test_gpu_padded_match(&r);
  test_gpu_float32_filter(&r);
  test_gpu_padded_target(&r);
  test_gpu_unexported_target(&r);
  test_gpu_unwritten_attribute(&r);
  test_gpu_depth_equal(&r);
  test_gpu_depth_larger(&r);
  test_gpu_gathered_cube(&r);
  test_gpu_gathered_chain(&r);
  test_gpu_process_ended(&r);
  test_gpu_gathered_pyramid(&r);
  test_gpu_reinterpret(&r);
  test_gpu_upload_keeps_bytes(&r);
  test_gpu_big_target(&r);
  test_gpu_writeback(&r);
  test_gpu_writeback_r16(&r);
  test_gpu_writeback_volume_slice(&r);
  test_gpu_read_back(&r);
  test_gpu_read_back_aliases(&r);
  test_gpu_copies_into_target(&r);
  test_gpu_plain_bytes_into_target(&r);
  test_gpu_huge_target(&r);
  test_gpu_read_back_large(&r);
  test_gpu_rows_target_full(&r);
  test_gpu_large_extra_targets(&r);
  test_gpu_texture_pieces(&r);
  test_gpu_texture_refused(&r);
  test_long_program(&r);
  test_gpu_rows_targets(&r); /* first: it reads back what earlier tests drew in rows */
  test_gpu_small_targets(&r);
  test_gpu_surface_budget(&r);
  test_gpu_surface_views_kept(&r);
  test_gpu_depth_copy(&r);
  test_gpu_depth_copy_after_write(&r);
  test_gpu_copy_converts(&r);
  test_cbuf_past_mapping(&r);
  test_compute(&r);
  test_compute_surfaces(&r);
  test_compute_shared_atomics(&r);
  test_pixel_surfaces(&r);
  test_pixel_stores_on_workers(&r);
  test_pixel_counts(&r);
  test_pixel_surface_reads_back(&r);
  test_image_passes(&r);
  test_compute_atomics_shared(&r);
  test_gpu_compute(&r);
  test_gpu_compute_volume(&r);
  test_program_copies(&r);
  test_layer_copy(&r);
  test_clear_limits(&r);
  test_geometry_stage_logged(&r);
  test_program_at_the_end(&r);
  test_program_completed(&r);
  test_gpu_compute_uniforms(&r);
  test_gpu_compute_profile(&r);
  test_gpu_buffers_let_go(&r);
  test_compute_memo_bound_handle(&r);
  test_compute_memo_shows(&r);
  test_gpu_compute_cube(&r);
  test_gpu_compute_reads_back(&r);
  test_gpu_compute_lag(&r);
  test_gpu_record_destroys(&r);
  build_state_programs();
  test_user_clip(&r);
  test_point_size_and_coord(&r);
  test_depth_bounds(&r);
  test_dual_source(&r);
  test_strip_provoking(&r);
  test_gpu_window_space(&r);
  test_gpu_user_clip(&r);
  test_gpu_points(&r);
  test_gpu_blend_state(&r);
  test_gpu_stencil_faces(&r);
  test_points_and_lines_have_no_faces(&r);
  test_no_pixel_stage(&r);
  test_gpu_fixed_as_float(&r);
  test_gpu_mirror_cold_pages();
  test_gpu_mirror_refresh();
  test_gpu_mirror_cpu_wrote();
  test_gpu_mirror_grows();
  test_gpu_mirror_neighbours();
  test_gpu_mirror_fuzz();
  test_gpu_mirror_shared_page();
  test_buffer_texture(&r);
  test_gpu_rectangle(&r);
  CHECK(r.stats.shader_faults == 0, "no shader faults");
  raster3d_shutdown(&r);
  free(storage);
  if (g_failures) {
    fprintf(stderr, "raster3d_test: %d failure(s)\n", g_failures);
    return 1;
  }
  printf("raster3d_test: ok\n");
  return 0;
}

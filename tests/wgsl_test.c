/**
 * Maxwell -> WGSL translator (gpu/wgsl): structural checks here, and
 * differential vectors for the browser.
 *
 * Each vector is a hand-assembled pixel program run once through the
 * interpreter (maxwell_shader.c, the reference) with fixed inputs - flat
 * varyings, 1/w, constant buffers, a small RGBA8 texture sampled through
 * texture.c - and its translation. `wgsl_test DIR` writes DIR/<name>.wgsl
 * and DIR/<name>.json (inputs + the interpreter's output registers, or
 * "killed"); platform/web/tools/wgsl-vectors.mjs renders each on WebGPU
 * and compares. Without DIR only the structural checks run (ctest).
 */
#define CHECK_NAME "wgsl_test"
#include "check.h"

#include <stdio.h>
#include <string.h>

#include "gpu/maxwell_shader.h"
#include "gpu/texture.h"

#include <math.h>
#include "gpu/raster3d.h"
#include "gpu/wgsl.h"

/* ---- assembler (field layouts as tests/maxwell_shader_test.c) ----- */

#define PT 7ull
#define RZ 0xffull
#define GUARD (PT << 16)

static uint64_t f_bits(float f) {
  uint32_t v;
  memcpy(&v, &f, sizeof(v));
  return v;
}

static uint64_t op_top(uint64_t top16) { return top16 << 48; }
static uint64_t rd(uint64_t r) { return r; }
static uint64_t ra(uint64_t r) { return r << 8; }
static uint64_t rb(uint64_t r) { return r << 20; }
static uint64_t rc(uint64_t r) { return r << 39; }
static uint64_t cbuf(uint64_t slot, uint64_t offset) { return (slot << 34) | ((offset / 4u) << 20); }
static uint64_t branch(int32_t byte_offset) { return ((uint64_t)(uint32_t)byte_offset & 0xffffffull) << 20; }

static uint64_t MOV32I(uint32_t d, uint32_t imm) { return op_top(0x0100) | GUARD | ((uint64_t)imm << 20) | (0xfull << 12) | rd(d); }
static uint64_t FADD_R(uint32_t d, uint32_t a, uint32_t b) { return op_top(0x5c58) | GUARD | rb(b) | ra(a) | rd(d); }
static uint64_t FMUL_C(uint32_t d, uint32_t a, uint32_t slot, uint32_t off) { return op_top(0x4c68) | GUARD | cbuf(slot, off) | ra(a) | rd(d); }
static uint64_t FFMA_RR(uint32_t d, uint32_t a, uint32_t b, uint32_t c) { return op_top(0x5980) | GUARD | rc(c) | rb(b) | ra(a) | rd(d); }
static uint64_t IADD_R(uint32_t d, uint32_t a, uint32_t b) { return op_top(0x5c10) | GUARD | rb(b) | ra(a) | rd(d); }
static uint64_t IADD32I(uint32_t d, uint32_t a, uint32_t imm) { return op_top(0x1c00) | GUARD | ((uint64_t)imm << 20) | ra(a) | rd(d); }
/* IMNMX.U32 Rd = min(Ra, imm) (predicate PT selects the minimum). */
static uint64_t IMNMX_MIN_I(uint32_t d, uint32_t a, uint32_t imm) {
  return op_top(0x3820) | GUARD | (PT << 39) | ((uint64_t)imm << 20) | ra(a) | rd(d);
}
static uint64_t SHL_I(uint32_t d, uint32_t a, uint32_t s) { return op_top(0x3848) | GUARD | ((uint64_t)s << 20) | ra(a) | rd(d); }
static uint64_t LOP_R(uint32_t d, uint32_t a, uint32_t b, uint32_t op) { return op_top(0x5c40) | GUARD | (PT << 48) | ((uint64_t)op << 41) | rb(b) | ra(a) | rd(d); }
static uint64_t XMAD_R(uint32_t d, uint32_t a, uint32_t b, uint32_t c) { return op_top(0x5b00) | GUARD | rc(c) | rb(b) | ra(a) | rd(d); }
static uint64_t I2F_R(uint32_t d, uint32_t b) { return op_top(0x5cb8) | GUARD | (1ull << 13) | (2ull << 10) | (2ull << 8) | rb(b) | rd(d); }
static uint64_t F2I_R(uint32_t d, uint32_t b) { return op_top(0x5cb0) | GUARD | (3ull << 39) | (1ull << 12) | (2ull << 10) | (2ull << 8) | rb(b) | rd(d); }
/* I2I (register): sizes are log2 bytes; sel picks the byte/half. */
static uint64_t I2I_R(uint32_t d, uint32_t b, uint32_t ssize, bool ss, uint32_t dsize, bool ds, uint32_t sel, bool ab,
                      bool ng, bool sat) {
  return op_top(0x5ce0) | GUARD | ((uint64_t)sat << 50) | ((uint64_t)ab << 49) | ((uint64_t)ng << 45) |
         ((uint64_t)sel << 41) | ((uint64_t)ss << 13) | ((uint64_t)ds << 12) | ((uint64_t)ssize << 10) |
         ((uint64_t)dsize << 8) | rb(b) | rd(d);
}
static uint64_t MUFU(uint32_t d, uint32_t a, uint32_t fn) { return op_top(0x5080) | GUARD | ((uint64_t)fn << 20) | ra(a) | rd(d); }
static uint64_t ISETP_C(uint32_t pd, uint32_t a, uint32_t slot, uint32_t off, uint32_t cond) {
  return op_top(0x4b60) | GUARD | ((uint64_t)cond << 49) | (PT << 39) | cbuf(slot, off) | ra(a) | ((uint64_t)pd << 3) | PT;
}
static uint64_t FSETP_R(uint32_t pd, uint32_t a, uint32_t b, uint32_t cond) {
  return op_top(0x5bb0) | GUARD | ((uint64_t)cond << 48) | (PT << 39) | rb(b) | ra(a) | ((uint64_t)pd << 3) | PT;
}
static uint64_t PSET(uint32_t d, uint32_t pa, uint32_t pb, uint32_t pc, uint32_t bop1, uint32_t bop2, bool bf) {
  return op_top(0x5088) | GUARD | ((uint64_t)bop2 << 45) | ((uint64_t)bf << 44) | ((uint64_t)pc << 39) |
         ((uint64_t)pb << 29) | ((uint64_t)bop1 << 24) | ((uint64_t)pa << 12) | rd(d);
}
static uint64_t SEL_R(uint32_t d, uint32_t a, uint32_t b, uint32_t p) { return op_top(0x5ca0) | GUARD | ((uint64_t)p << 39) | rb(b) | ra(a) | rd(d); }
static uint64_t BRA(int32_t off, uint32_t p, bool negate) {
  return op_top(0xe240) | ((uint64_t)p << 16) | ((uint64_t)negate << 19) | branch(off) | 0xfull;
}
static uint64_t SSY(int32_t off) { return op_top(0xe290) | branch(off); }
static uint64_t SYNC(void) { return op_top(0xf0f8) | GUARD | 0xfull; }
static uint64_t PBK(int32_t off) { return op_top(0xe2a0) | branch(off); }
static uint64_t BRK(uint32_t p, bool negate) { return op_top(0xe340) | ((uint64_t)p << 16) | ((uint64_t)negate << 19) | 0xfull; }
static uint64_t EXIT(void) { return op_top(0xe300) | GUARD | 0xfull; }
static uint64_t EXIT_P(uint32_t p, bool negate) { return op_top(0xe300) | ((uint64_t)p << 16) | ((uint64_t)negate << 19) | 0xfull; }
static uint64_t BRX(uint32_t a, int32_t off) { return op_top(0xe250) | GUARD | branch(off) | ra(a) | 0xfull; }
static uint64_t KIL_P(uint32_t p) { return op_top(0xe330) | ((uint64_t)p << 16) | 0xfull; }
static uint64_t ALD(uint32_t d, uint32_t addr, uint32_t n) { return op_top(0xefd8) | GUARD | ((uint64_t)(n - 1u) << 47) | rc(RZ) | ((uint64_t)addr << 20) | ra(RZ) | rd(d); }
static uint64_t IPA(uint32_t d, uint32_t addr, uint32_t mode, uint32_t mul) {
  return op_top(0xe000) | GUARD | ((uint64_t)mode << 54) | (PT << 47) | ((uint64_t)addr << 28) | rc(RZ) | rb(mul) | ra(RZ) | rd(d);
}
static uint64_t TEXS(uint32_t d0, uint32_t d1, uint32_t a, uint32_t b, uint32_t target, uint32_t mask, uint32_t tex) {
  return op_top(0xd800) | GUARD | ((uint64_t)target << 53) | ((uint64_t)mask << 50) | ((uint64_t)tex << 36) |
         ((uint64_t)d1 << 28) | rb(b) | ra(a) | rd(d0);
}
/* TLDS: TEXS's fields under its own opcode; TLD: the vector form. */
static uint64_t TLDS(uint32_t d0, uint32_t d1, uint32_t a, uint32_t b, uint32_t target, uint32_t mask, uint32_t tex) {
  return (TEXS(d0, d1, a, b, target, mask, tex) & ~(0xfe00ull << 48)) | (op_top(0xda00) & (0xfe00ull << 48)) |
         (((uint64_t)target << 53) & (0x01ull << 56));
}
#define TLD_OFFSET_BIT 35u
#define TLD_LEVEL_BIT 55u
#define TLD_ALL_COMPONENTS (0xfull << 31)
static uint64_t TLD(uint32_t d, uint32_t a, uint32_t b, uint32_t dims, bool offset, bool level, uint32_t tex) {
  return op_top(0xdc38) | GUARD | ((uint64_t)level << TLD_LEVEL_BIT) | ((uint64_t)tex << 36) |
         ((uint64_t)offset << TLD_OFFSET_BIT) | TLD_ALL_COMPONENTS | ((uint64_t)(dims - 1u) << 29) | rb(b) | ra(a) | rd(d);
}
/* TEXS with bit 59 clear: the results as packed halves. */
static uint64_t TEXS_HALF(uint32_t d0, uint32_t d1, uint32_t a, uint32_t b, uint32_t target, uint32_t mask, uint32_t tex) {
  return TEXS(d0, d1, a, b, target, mask, tex) & ~(1ull << SM_TEXS_F32_BIT);
}
/* IADD3 (register): negations a/b/c (bits 2/1/0 of `neg`), A+B shift mode, halves of a/b/c. */
static uint64_t IADD3_R(uint32_t d, uint32_t a, uint32_t b, uint32_t c, uint32_t neg, uint32_t mode, uint32_t ha,
                        uint32_t hb, uint32_t hc) {
  return op_top(0x5cc0) | GUARD | ((uint64_t)((neg >> 2) & 1u) << IADD3_NEG_A_BIT) |
         ((uint64_t)((neg >> 1) & 1u) << IADD3_NEG_B_BIT) | ((uint64_t)(neg & 1u) << IADD3_NEG_C_BIT) | rc(c) |
         ((uint64_t)mode << IADD3_MODE_BIT) | ((uint64_t)ha << IADD3_HEIGHT_A_BIT) | ((uint64_t)hb << IADD3_HEIGHT_B_BIT) |
         ((uint64_t)hc << IADD3_HEIGHT_C_BIT) | rb(b) | ra(a) | rd(d);
}
static uint64_t LDC(uint32_t d, uint32_t a, uint32_t slot, uint32_t off) {
  return op_top(0xef90) | GUARD | (4ull << 48) | ((uint64_t)slot << 36) | ((uint64_t)off << 20) | ra(a) | rd(d);
}

/* SHFL Rd, Ra, Rb, Rc (register lane operands), mode 0 IDX .. 3 BFLY, Pd. */
static uint64_t SHFL_RR(uint32_t d, uint32_t a, uint32_t b, uint32_t c, uint32_t mode, uint32_t pd) {
  return op_top(0xef10) | GUARD | ((uint64_t)pd << 48) | rc(c) | ((uint64_t)mode << 30) | rb(b) | ra(a) | rd(d);
}

/* LDG.E Rd, [Ra]: 32 bits of global memory at the address in Ra, Ra+1. */
static uint64_t LDG_E32(uint32_t d, uint32_t a) {
  return op_top(0xeed0) | GUARD | (4ull << 48) | (1ull << 45) | ra(a) | rd(d);
}

#define BUILDER_WORDS 1024u /* room for brx_nested's ~200 bundles */
typedef struct Builder {
  uint8_t bytes[SM_SPH_BYTES + 8u * BUILDER_WORDS];
  uint32_t words;
} Builder;

/* A pixel program writing target 0's RGBA from R0-R3; generic vectors
 * 0 and 1 read flat (constant) in all components. */
static void begin(Builder *b) {
  memset(b, 0, sizeof(*b));
  const uint32_t sph0 = ((uint32_t)SM_STAGE_PIXEL << 10) | (3u << 5) | 1u;
  memcpy(b->bytes, &sph0, 4);
  b->bytes[0x48] = 0x0f;
  b->bytes[0x18] = 0x55; /* vector 0: constant x4 */
  b->bytes[0x19] = 0x55; /* vector 1 */
}

static void emit(Builder *b, uint64_t insn) {
  if (b->words % 4u == 0) {
    const uint64_t sched = 0x001f8000fc0007e0ull;
    memcpy(b->bytes + SM_SPH_BYTES + 8u * b->words, &sched, 8);
    b->words++;
  }
  memcpy(b->bytes + SM_SPH_BYTES + 8u * b->words, &insn, 8);
  b->words++;
}

static uint32_t next_index(const Builder *b) { return b->words % 4u == 0 ? b->words + 1u : b->words; }
static int32_t offset_to(uint32_t from_index, uint32_t to_index) { return ((int32_t)to_index - (int32_t)from_index - 1) * 8; }
/* Rewrites the instruction at `at` (forward branches, once their target is known). */
static void patch(Builder *b, uint32_t at, uint64_t insn) { memcpy(b->bytes + SM_SPH_BYTES + 8u * at, &insn, 8); }

/* ---- the reference run -------------------------------------------- */

#define CB_SLOT 3u
#define CB_WORDS 16u
#define TEX_W 2u
#define TEX_H 2u

static Sm_Program g_prog;
static Sm_Thread g_thread;
static uint32_t g_cb[CB_WORDS];
static uint8_t g_texels[TEX_W * TEX_H * 4u] = {
    255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 64, 255, 255, 255, 0,
};
static Tex_Image g_image;
/* The level vectors' texture: 4x4 texels, each its own colour, and level 1's 2x2 box. */
#define LEVEL_TEX 4u
#define LEVEL1_TEX (LEVEL_TEX / 2u)
static uint8_t g_texels4[LEVEL_TEX * LEVEL_TEX * 4u];
/* The 3D vector's texture: 2x2 texels in TEX_DEPTH slices, each slice its own colours. */
#define TEX_DEPTH 4u
static uint8_t g_texels3d[TEX_W * TEX_H * 4u * TEX_DEPTH];
static bool g_vector_3d;
static bool g_vector_array; /* the 3D texels as an array of 2D layers */
/* The cube vectors' texture: CUBE_COUNT cube maps of six 2x2 faces. */
#define CUBE_FACES 6u
#define CUBE_COUNT 2u
static uint8_t g_texels_cube[TEX_W * TEX_H * 4u * CUBE_FACES * CUBE_COUNT];
static uint32_t g_vector_cubes; /* how many the vector binds (0: no cube map) */
/* At a corner three texels meet, and WebGPU leaves what a device makes of
 * the fourth open. The reference takes their mean, as weighing the three
 * alone does right at the corner; one of them twice is up to 0.075 off
 * (at cube_corner_hw, one face alone 0.15). */
#define CUBE_CORNER_TOLERANCE 0.08f
static float g_tolerance; /* the next vectors', where not the tool's own (0) */
static Tex_Sampler g_sampler;
static uint32_t g_varying[2][4];
static float g_inv_w = 0.5f;

static void fake_texture(void *user, const Sm_Tex_Request *req, uint32_t out[4]) {
  (void)user;
  if (req->kind == SM_TEX_FETCH) {
    tex_fetch(&g_image, req->icoords, req->offset, req->ilod, (int32_t)req->layer, out);
    return;
  }
  if (req->kind == SM_TEX_QUERY_DIMS) {
    tex_query_dims(&g_image, (uint32_t)req->ilod, out);
    return;
  }
  const int32_t *offset = req->has_offset ? req->offset : NULL;
  if (req->kind == SM_TEX_GATHER) {
    if (req->has_texel_offsets)
      tex_gather_offsets(&g_image, &g_sampler, req->coords, req->layer, req->gather_component, req->dref, req->shadow,
                         req->texel_offset, out);
    else
      tex_gather(&g_image, &g_sampler, req->coords, req->layer, req->gather_component, req->dref, req->shadow, offset, out);
    return;
  }
  tex_sample(&g_image, &g_sampler, req->coords, req->layer, req->dref, req->shadow, offset, out);
}

static void setup_image(void) {
  memset(&g_image, 0, sizeof(g_image));
  g_image.header.type = TEX_TYPE_2D;
  g_image.header.normalized = true;
  g_image.header.swizzle[0] = TEX_SOURCE_R;
  g_image.header.swizzle[1] = TEX_SOURCE_G;
  g_image.header.swizzle[2] = TEX_SOURCE_B;
  g_image.header.swizzle[3] = TEX_SOURCE_A;
  for (uint32_t c = 0; c < 4; c++) g_image.header.data_type[c] = TEX_DATA_UNORM;
  g_image.bytes_per_texel = 4;
  g_image.width = TEX_W;
  g_image.height = TEX_H;
  g_image.layers = 1;
  g_image.row_bytes = TEX_W * 4u;
  g_image.layer_bytes = TEX_W * TEX_H * 4u;
  g_image.texels = g_texels;
  g_image.rgba8 = true;
  g_image.valid = true;
  memset(&g_sampler, 0, sizeof(g_sampler));
  g_sampler.wrap[0] = g_sampler.wrap[1] = g_sampler.wrap[2] = 2; /* clamp to edge */
  g_sampler.mag_filter = 2;
  g_sampler.min_filter = 2;
}

/* Runs the program for the pixel at (0.5, 0.5); false when it was killed. */
static bool reference(uint32_t out[4]) {
  Sm_Env env;
  memset(&env, 0, sizeof(env));
  env.cbuf[CB_SLOT] = (const uint8_t *)g_cb;
  env.cbuf_size[CB_SLOT] = sizeof(g_cb);
  env.texture = fake_texture;
  sm_thread_reset(&g_thread, 1);
  g_thread.attr_in[SM_ATTR_POSITION / 4u][0] = (uint32_t)f_bits(0.5f);
  g_thread.attr_in[SM_ATTR_POSITION / 4u + 1u][0] = (uint32_t)f_bits(0.5f);
  g_thread.attr_in[SM_ATTR_POSITION / 4u + 2u][0] = (uint32_t)f_bits(0.25f);
  g_thread.attr_in[SM_ATTR_POSITION / 4u + 3u][0] = (uint32_t)f_bits(g_inv_w);
  for (uint32_t v = 0; v < 2; v++)
    for (uint32_t c = 0; c < 4; c++) g_thread.attr_in[SM_ATTR_GENERIC / 4u + 4u * v + c][0] = g_varying[v][c];
  g_thread.front_facing = SM_ALL_LANES;
  const bool ok = sm_run(&g_prog, &env, &g_thread);
  if (!ok) fprintf(stderr, "[wgsl_test] the interpreter faulted\n");
  CHECK(ok);
  for (uint32_t c = 0; c < 4; c++) out[c] = g_thread.r[c][0];
  return !(g_thread.killed & 1u);
}

/* ---- vectors ------------------------------------------------------ */

static const char *g_dir;
static char g_text[1u << 20];
static uint32_t g_vectors;

static uint32_t g_hw_sample_mask; /* the next vector's hardware-sampled textures */
static uint32_t g_hw_cube_mask, g_cube_array_mask; /* ... of them the cube maps */
/* The next vector samples a 2-level texture (level 1 = the 2x2 box of
 * level 0) with the sampler's level clamps at [0, 1]: the expected output
 * is level 1's texel, not the interpreter's (level 0 only - the WebGPU
 * renderer's mip chains are a deliberate improvement, DESIGN.md §13). */
static bool g_mip_vector;
static uint32_t g_mip_texel;          /* ... which of level 1's */
static const uint32_t *g_level_want; /* ... or these registers (a query's answer) */
/* The next vector is drawn as a quad of 2x2 pixels on a device with
 * subgroups: each varying's change from one pixel to the next, across and
 * down. The expected output is that of the pixel g_quad_pixel, which has the
 * varyings as given. */
static bool g_quad_vector;
static uint32_t g_quad_pixel[2];
static float g_quad_step[2][2][4];

/* wgsl_default_desc_from (per-program defaults, as draws use them) gives
 * wgsl_default_desc's descriptor, over a binding table another program
 * left behind. */
static Wgsl_Program_Desc g_desc_from;
static bool g_brx_known; /* the last vector's BRX targets came from its jump tables */
static void check_desc_from(const Wgsl_Program_Desc *desc) {
  Wgsl_Desc_Defaults defaults;
  wgsl_desc_defaults(&g_prog, &defaults, WGSL_BASE_VARYINGS);
  memset(&g_desc_from, 0x5a, sizeof(g_desc_from));
  wgsl_default_desc_from(&g_prog, &defaults, &g_desc_from, WGSL_BASE_VARYINGS);
  CHECK(memcmp(&g_desc_from.texture_count, &desc->texture_count, sizeof(defaults.tail)) == 0);
  for (uint32_t k = 0; k < g_prog.texture_pc_count && k < SM_MAX_TEXTURE_PCS; k++)
    CHECK(g_desc_from.binding_of[g_prog.texture_pcs[k]] == desc->binding_of[g_prog.texture_pcs[k]]);
  CHECK(wgsl_desc_hash(&g_desc_from, &g_prog) == wgsl_desc_hash(desc, &g_prog));
}

static void finish(const Builder *b, const char *name, bool float_compare) {
  sm_program_decode(b->bytes, SM_SPH_BYTES + 8u * b->words, 0, &g_prog);
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  check_desc_from(&desc);
  desc.target_int_mask = 1u; /* raw register bits out (rgba32uint) */
  desc.hw_sample_mask = g_hw_sample_mask;
  desc.hw_cube_mask = g_hw_cube_mask;
  desc.cube_array_mask = g_cube_array_mask;
  g_hw_sample_mask = g_hw_cube_mask = g_cube_array_mask = 0;
  desc.subgroups = g_quad_vector;
  desc.planar_mask = g_vector_3d ? 0u : ~0u; /* as a draw's: only a 3D texture's samples blend slices */
  /* Jump tables from the constant buffer, as program_desc reads them for a draw. */
  Wgsl_Brx_Tables tables;
  wgsl_find_brx_tables(&g_prog, &tables);
  const uint8_t *cbufs[SM_CBUF_SLOTS] = {0};
  uint32_t cbuf_sizes[SM_CBUF_SLOTS] = {0};
  cbufs[CB_SLOT] = (const uint8_t *)g_cb;
  cbuf_sizes[CB_SLOT] = sizeof(g_cb);
  if (tables.count) wgsl_resolve_brx(&g_prog, &tables, cbufs, cbuf_sizes, &desc);
  g_brx_known = desc.brx_known;
  const Wgsl_Result r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  if (!r.ok) fprintf(stderr, "[wgsl_test] %s: %s\n", name, r.reason);
  CHECK(r.ok);
  CHECK(r.length == strlen(g_text));
  CHECK(strstr(g_text, "@fragment fn fs") != NULL && strstr(g_text, "@vertex fn vs") != NULL);
  uint32_t out[4];
  fprintf(stderr, "[wgsl_test] %s\n", name);
  const bool alive = reference(out);
  g_vectors++;
  if (!g_dir) return;
  char path[1024];
  snprintf(path, sizeof(path), "%s/%s.wgsl", g_dir, name);
  FILE *f = fopen(path, "w");
  CHECK(f != NULL);
  fwrite(r.text, 1, r.length, f);
  fclose(f);
  snprintf(path, sizeof(path), "%s/%s.json", g_dir, name);
  f = fopen(path, "w");
  CHECK(f != NULL);
  fprintf(f, "{\"name\":\"%s\",\"float\":%s,\"inv_w\":%u,\"cbuf_slot\":%u,\"cbuf\":[", name,
          float_compare ? "true" : "false", (uint32_t)f_bits(g_inv_w), CB_SLOT);
  for (uint32_t i = 0; i < CB_WORDS; i++) fprintf(f, "%s%u", i ? "," : "", g_cb[i]);
  fprintf(f, "],\"varyings\":[");
  for (uint32_t v = 0; v < desc.varying_count; v++)
    fprintf(f, "%s[%u,%u,%u,%u]", v ? "," : "", g_varying[v][0], g_varying[v][1], g_varying[v][2], g_varying[v][3]);
  const uint32_t width = g_image.width, height = g_image.height;
  const uint32_t layers = g_vector_3d || g_vector_array ? TEX_DEPTH : g_vector_cubes ? CUBE_FACES * g_vector_cubes : 1u;
  fprintf(f, "],\"texture\":{\"width\":%u,\"height\":%u,\"layers\":%u,\"is3d\":%s,\"rgba8\":[", width, height, layers,
          g_vector_3d ? "true" : "false");
  const uint8_t *texels = g_image.texels;
  const uint32_t texel_bytes = width * height * 4u * layers;
  for (uint32_t i = 0; i < texel_bytes; i++) fprintf(f, "%s%u", i ? "," : "", texels[i]);
  fprintf(f, "],\"wrap\":%u,\"linear\":%s,\"textures\":%u", 0x222u, "true", desc.texture_count);
  if (g_vector_cubes) fprintf(f, ",\"flags\":%u", WGSL_TEXP_CUBE);
  if (g_mip_vector) {
    fprintf(f, ",\"levels\":2,\"mip1\":[");
    const uint32_t per_layer = width / 2u * (height / 2u);
    for (uint32_t i = 0; i < per_layer * layers; i++) { /* each layer's box after the other */
      const uint32_t k = i % per_layer;
      const uint8_t *from = texels + 4u * (i / per_layer * width * height + k / (width / 2u) * 2u * width + k % (width / 2u) * 2u);
      for (uint32_t c = 0; c < 4; c++) {
        const uint32_t mip1 = (from[c] + from[4u + c] + from[4u * width + c] + from[4u * width + 4u + c] + 2u) / 4u;
        if (i == g_mip_texel) out[c] = (uint32_t)f_bits((float)mip1 / 255.0f);
        fprintf(f, "%s%u", i + c ? "," : "", mip1);
      }
    }
    fprintf(f, "],\"lod\":[0,0,1]");
    if (g_level_want) memcpy(out, g_level_want, sizeof(out));
  }
  fprintf(f, "},");
  if (g_quad_vector) {
    fprintf(f, "\"quad\":[");
    for (uint32_t d = 0; d < 2; d++) {
      fprintf(f, "%s[", d ? "," : "");
      for (uint32_t i = 0; i < 4u * desc.varying_count; i++)
        fprintf(f, "%s%g", i ? "," : "", (double)g_quad_step[d][i / 4u][i % 4u]);
      fprintf(f, "]");
    }
    fprintf(f, "],\"pixel\":[%u,%u],", g_quad_pixel[0], g_quad_pixel[1]);
  }
  if (g_tolerance > 0.0f) fprintf(f, "\"tolerance\":%g,", (double)g_tolerance);
  if (alive) fprintf(f, "\"expected\":[%u,%u,%u,%u]}\n", out[0], out[1], out[2], out[3]);
  else fprintf(f, "\"expected\":\"killed\"}\n");
  fclose(f);
}

/* finish() for a vector of the mip chain (g_mip_vector). */
static void finish_level(const Builder *b, const char *name, bool float_compare) {
  g_mip_vector = true;
  finish(b, name, float_compare);
  g_mip_vector = false;
  g_mip_texel = 0;
  g_level_want = NULL;
}

static void put_varying(uint32_t v, float x, float y, float z, float w) {
  g_varying[v][0] = (uint32_t)f_bits(x);
  g_varying[v][1] = (uint32_t)f_bits(y);
  g_varying[v][2] = (uint32_t)f_bits(z);
  g_varying[v][3] = (uint32_t)f_bits(w);
}

/* TEXS 3D (target 10): r between two slices blends them (texture.c's
 * tex_sample 3D path and wgsl.c's t_sample on the slices-as-layers copy). */
static void vector_texture_3d(void) {
  for (uint32_t i = 0; i < sizeof(g_texels3d); i++) g_texels3d[i] = (uint8_t)(i * 37u + 11u);
  g_image.header.type = TEX_TYPE_3D;
  g_image.layers = TEX_DEPTH;
  g_image.texels = g_texels3d;
  g_vector_3d = true;
  Builder b;
  begin(&b);
  put_varying(0, 0.3f, 0.6f, 0.45f, 0.0f); /* r = 0.45: slices 1 and 2, mostly 1 */
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, IPA(6, SM_ATTR_GENERIC + 8u, 0, (uint32_t)RZ));
  emit(&b, TEXS(0, 2, 4, 6, 10, 4, 0)); /* 3D: x, y in r4, r5; z in r6 */
  emit(&b, EXIT());
  finish(&b, "texture_3d", true);
  g_vector_3d = false;
  g_image.header.type = TEX_TYPE_2D;
  g_image.layers = 1;
  g_image.texels = g_texels;
}

/* A cube vector as the draws make one: with seams its texture is the
 * device's cube map (`array`: of an array of them), without them the
 * shader's taps clamp at the face's edge - in the reference as well.
 * `red`: what the interpreter must return (NO_COLOUR: integers, for the
 * vector alone to compare; ANY_COLOUR: another level's). */
#define ANY_COLOUR (-1.0f)
#define NO_COLOUR (-2.0f)
static void finish_cube(const Builder *b, const char *name, bool array, float red) {
  const bool hw = g_sampler.cube_interface >= TEX_CUBE_SPAN_SEAM;
  if (hw) {
    g_hw_sample_mask = g_hw_cube_mask = 1u;
    g_cube_array_mask = array ? 1u : 0u;
  }
  finish(b, name, red != NO_COLOUR);
  CHECK((strstr(g_text, "fn cubev(") != NULL) == (strstr(g_text, "textureSampleLevel(") != NULL));
  CHECK((strstr(g_text, "textureSampleLevel(") == NULL || hw) && (strstr(g_text, ": texture_2d_array<f32>;") == NULL) == hw);
  CHECK(!hw || strstr(g_text, array ? "var T0: texture_cube_array<f32>;" : "var T0: texture_cube<f32>;") != NULL);
  if (red < 0.0f) return;
  uint32_t out[4];
  CHECK(reference(out));
  float got;
  memcpy(&got, &out[0], sizeof(got));
  CHECK(fabsf(got * 255.0f - red) < 0.01f);
}

/* TEXS of a cube map (target 12) along (x, y, z). */
static void vector_cube(const char *name, float x, float y, float z, float red) {
  Builder b;
  begin(&b);
  put_varying(0, x, y, z, 0.0f);
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, IPA(6, SM_ATTR_GENERIC + 8u, 0, (uint32_t)RZ));
  emit(&b, TEXS(0, 2, 4, 6, 12, 4, 0)); /* cube: x, y in r4, r5; z in r6 */
  emit(&b, EXIT());
  finish_cube(&b, name, false, red);
  /* At the automatic level, from the direction's derivatives; the shader's
   * own taps stay at level 0 (coordinates on a face jump at its edges). */
  const bool hw = g_sampler.cube_interface >= TEX_CUBE_SPAN_SEAM;
  CHECK((strstr(g_text, "vec2<i32>(0), t0_lod(tc, tl)); ") != NULL) == hw && (strstr(g_text, "vec2<i32>(0), 0.0); ") != NULL) != hw);
}
/* The image as `cubes` cube maps (0: the plain one again), filtered across
 * their seams or not. */
static void cube_image(uint32_t cubes, bool seams) {
  static const uint8_t face_red[CUBE_FACES * CUBE_COUNT] = {30, 210, 60, 150, 120, 180, 90, 240, 10, 200, 40, 70};
  for (uint32_t i = 0; i < sizeof(g_texels_cube); i++)
    g_texels_cube[i] = i % 4u ? (uint8_t)(i * 37u + 11u) : face_red[i / sizeof(g_texels)];
  g_image.header.type = cubes > 1u ? TEX_TYPE_CUBE_ARRAY : cubes ? TEX_TYPE_CUBE : TEX_TYPE_2D;
  g_image.layers = cubes ? CUBE_FACES * cubes : 1u;
  g_image.texels = cubes ? g_texels_cube : g_texels;
  g_image.header.levels = 1u;
  g_sampler.cube_interface = !cubes ? TEX_CUBE_USE_WRAP : seams ? TEX_CUBE_CROSS_SEAM : TEX_CUBE_OVERRIDE_WRAP;
  g_vector_cubes = cubes;
}
static void vector_cubes(void) {
  cube_image(1u, true);
  /* At an edge and at a corner: the texels past them are the neighbouring faces'. */
  vector_cube("cube_edge_hw", 1.0f, 0.0f, 1.0f, 75.0f);      /* +x and +z */
  vector_cube("cube_edge_y_hw", 0.0f, -1.0f, -1.0f, 165.0f); /* -y and -z */
  g_tolerance = CUBE_CORNER_TOLERANCE;
  vector_cube("cube_corner_hw", 1.0f, 1.0f, 1.0f, 70.0f);         /* +x, +y and +z */
  vector_cube("cube_corner_far_hw", -1.0f, -1.0f, -1.0f, 180.0f); /* -x, -y and -z */
  g_tolerance = 0.0f;
  /* Inside each face, nearest to one of its texels: its layer and its axes. */
  static const struct { const char *name; float dir[3], red; } inside[CUBE_FACES] = {
      {"cube_face_px", {1.0f, 0.3f, 0.4f}, 30.0f},  {"cube_face_nx", {-1.0f, 0.3f, 0.4f}, 210.0f},
      {"cube_face_py", {0.3f, 1.0f, 0.4f}, 60.0f},  {"cube_face_ny", {0.3f, -1.0f, 0.4f}, 150.0f},
      {"cube_face_pz", {0.3f, 0.4f, 1.0f}, 120.0f}, {"cube_face_nz", {0.3f, 0.4f, -1.0f}, 180.0f}};
  for (uint32_t hw = 0; hw < 2u; hw++) {
    cube_image(1u, hw != 0u);
    for (uint32_t f = 0; f < CUBE_FACES; f++) {
      char name[32];
      snprintf(name, sizeof(name), "%s%s", inside[f].name, hw ? "_hw" : "");
      vector_cube(name, inside[f].dir[0], inside[f].dir[1], inside[f].dir[2], inside[f].red);
    }
  }
  vector_cube("cube_zero_hw", 0.0f, 0.0f, 0.0f, 30.0f); /* no direction: the middle of +x */
  cube_image(1u, false);
  vector_cube("cube_edge", 1.0f, 0.0f, 1.0f, 30.0f); /* no seams: +x alone */
  cube_image(0, false);
}

/* A packed texel offset (AOFFI): signed nibbles, x lowest. */
static uint32_t aoffi(int32_t x, int32_t y, int32_t z) {
  return ((uint32_t)x & 15u) | ((uint32_t)y & 15u) << 4 | ((uint32_t)z & 15u) << 8;
}

/* Texel fetches (TLD, TLDS): the offset operand, a 3D texture's slice, an
 * explicit level. `want` is the texel (x + y * 2 + slice * 4) that must
 * come back, so a renderer that ignores an operand fails here on its own. */
static void operand_program(Builder *b, uint64_t op, const uint32_t *args, uint32_t count) {
  begin(b);
  put_varying(0, 0.0f, 0.0f, 0.0f, 0.0f);
  emit(b, IPA(3, SM_ATTR_GENERIC, 0, (uint32_t)RZ)); /* a varying, as every vector has */
  for (uint32_t i = 0; i < count; i++) emit(b, MOV32I(4u + i, args[i]));
  emit(b, op);
  emit(b, EXIT());
}
static void vector_fetch(const char *name, uint64_t op, const uint32_t args[6], const uint8_t *want) {
  Builder b;
  operand_program(&b, op, args, 6u);
  if (want) finish(&b, name, true);
  else finish_level(&b, name, true);
  uint32_t out[4];
  CHECK(reference(out));
  for (uint32_t c = 0; c < 4u && want; c++) CHECK(out[c] == (uint32_t)f_bits((float)want[c] / 255.0f));
}

static void vector_fetches(void) {
  /* r4.. are Ra's arguments; Rb's start at r6 (r8 for a vector 3D fetch). */
  const uint32_t up_right[6] = {0, 1, aoffi(1, -1, 0), 0, 0, 0}; /* (0, 1) + (1, -1) = (1, 0) */
  vector_fetch("fetch_tlds_offset", TLDS(0, 2, 4, 6, 4, 4, 0), up_right, &g_texels[4u * 1u]);
  vector_fetch("fetch_tld_offset", TLD(0, 4, 6, 2, true, false, 0), up_right, &g_texels[4u * 1u]);
  const uint32_t outside[6] = {1, 1, aoffi(1, 0, 0), 0, 0, 0}; /* past the edge: zeros */
  static const uint8_t zero[4] = {0};
  vector_fetch("fetch_tlds_offset_outside", TLDS(0, 2, 4, 6, 4, 4, 0), outside, zero);
  /* Level 1 of a texture with one level: the texel at the same place. */
  const uint32_t level1[6] = {0, 0, 1, aoffi(0, 0, 0), 0, 0};
  vector_fetch("fetch_tlds_level_offset", TLDS(0, 2, 4, 6, 12, 4, 0), level1, &g_texels[0]);
  const uint32_t level1_past[6] = {0, 0, 1, aoffi(1, 0, 0), 0, 0}; /* x = 1 of a level one texel wide */
  vector_fetch("fetch_tlds_level_past", TLDS(0, 2, 4, 6, 12, 4, 0), level1_past, zero);
  /* and of one with two: its own texel */
  vector_fetch("fetch_tld_level", TLD(0, 4, 6, 2, false, true, 0), level1, NULL);

  g_image.header.type = TEX_TYPE_3D;
  g_image.layers = TEX_DEPTH;
  g_image.texels = g_texels3d;
  g_vector_3d = true;
  const uint32_t slice2[6] = {1, 0, 2, 0, 0, 0};
  vector_fetch("fetch_tlds_3d", TLDS(0, 2, 4, 6, 7, 4, 0), slice2, &g_texels3d[4u * (2u * 4u + 1u)]);
  const uint32_t slice3[6] = {1, 0, 2, 0, aoffi(-1, 1, 1), 0}; /* (0, 1, 3) */
  vector_fetch("fetch_tld_3d_offset", TLD(0, 4, 8, 3, true, false, 0), slice3, &g_texels3d[4u * (3u * 4u + 2u)]);
  g_vector_3d = false;

  /* TLDS of a 2D array: the layer alone in Ra, x and y in Rb and Rb+1 (TEXS
   * has the layer and x in Ra, y in Rb). r5 is no operand. */
  g_image.header.type = TEX_TYPE_2D_ARRAY;
  g_vector_array = true;
  const uint32_t layer2[6] = {2, 0, 1, 0, 0, 0}; /* layer 2, (1, 0) */
  vector_fetch("fetch_tlds_array", TLDS(0, 2, 4, 6, 8, 4, 0), layer2, &g_texels3d[4u * (2u * 4u + 1u)]);
  const uint32_t layer3[6] = {3, 0, 0, 1, 0, 0}; /* layer 3, (0, 1) */
  vector_fetch("fetch_tlds_array_y", TLDS(0, 2, 4, 6, 8, 4, 0), layer3, &g_texels3d[4u * (3u * 4u + 2u)]);
  g_vector_array = false;
  g_image.header.type = TEX_TYPE_2D;
  g_image.layers = 1;
  g_image.texels = g_texels;
}

static void vector_float(void) {
  Builder b;
  begin(&b);
  g_cb[0] = (uint32_t)f_bits(3.0f);
  put_varying(0, 0.25f, -1.5f, 7.0f, 0.125f);
  emit(&b, IPA(4, 0x7c, 0, (uint32_t)RZ)); /* 1/w */
  emit(&b, MUFU(5, 4, 4));                 /* w */
  emit(&b, IPA(0, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(1, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, IPA(2, SM_ATTR_GENERIC + 8u, 0, (uint32_t)RZ));
  emit(&b, FFMA_RR(0, 0, 5, 1));           /* 0.25 * 2 + -1.5 */
  emit(&b, FMUL_C(1, 1, CB_SLOT, 0));      /* -1.5 * 3 */
  emit(&b, FADD_R(2, 2, 5));               /* 7 + 2 */
  emit(&b, MUFU(3, 2, 5));                 /* rsqrt(9) */
  emit(&b, EXIT());
  finish(&b, "float", true);
}

/* The FMZ multiply mode: inf * 0 is 0 (FFMA leaves c, FMUL gives 0) where
 * IEEE gives NaN. */
static void vector_fmz(void) {
  Builder b;
  begin(&b);
  emit(&b, MOV32I(4, 0x7f800000u));         /* inf */
  emit(&b, MOV32I(5, 0));
  emit(&b, MOV32I(6, (uint32_t)f_bits(1.0f)));
  emit(&b, FFMA_RR(0, 4, 5, 6) | ((uint64_t)MUL_MODE_FMZ << FFMA_MODE_BIT)); /* 1 */
  emit(&b, (op_top(0x5c68) | GUARD | rb(5) | ra(4) | rd(1)) | ((uint64_t)MUL_MODE_FMZ << FMUL_MODE_BIT)); /* 0 */
  emit(&b, MOV32I(2, 0));
  emit(&b, MOV32I(3, 0));
  emit(&b, EXIT());
  finish(&b, "fmz", true);
  CHECK(strstr(g_text, "fmul_fmz(") != NULL);
  /* Helpers nothing calls are left out of the text (64-bit multiply, byte permute). */
  CHECK(strstr(g_text, "fn mul64(") == NULL && strstr(g_text, "fn prmt_(") == NULL);
  CHECK(strstr(g_text, "fn F(") != NULL);
}

static void vector_integer(void) {
  Builder b;
  begin(&b);
  g_cb[1] = 5;
  emit(&b, MOV32I(4, 0x12345678u));
  emit(&b, MOV32I(5, 0x0f0f0f0fu));
  emit(&b, LOP_R(0, 4, 5, 0));             /* and */
  emit(&b, SHL_I(1, 5, 4));
  emit(&b, IADD_R(1, 1, 4));
  emit(&b, XMAD_R(2, 4, 5, 0));
  emit(&b, MOV32I(6, (uint32_t)f_bits(-37.75f)));
  emit(&b, F2I_R(7, 6));                   /* trunc -> -37 */
  emit(&b, I2F_R(3, 7));
  emit(&b, IADD32I(3, 3, 0x10u));
  emit(&b, EXIT());
  finish(&b, "integer", false);
}

/* IADD3: RZ - b - c (SSBU's form), the shift modes and the 16-bit halves. */
static void vector_iadd3(void) {
  Builder b;
  begin(&b);
  emit(&b, MOV32I(4, 0x12345678u));
  emit(&b, MOV32I(5, 0x0f0f0f0fu));
  emit(&b, MOV32I(6, 0x00010003u));
  emit(&b, IADD3_R(0, (uint32_t)RZ, 4, 5, 3, 0, 0, 0, 0));          /* -(r4 + r5) */
  emit(&b, IADD3_R(1, 4, 5, 6, 0, IADD3_MODE_RIGHT_SHIFT, IADD3_HEIGHT_UPPER, IADD3_HEIGHT_LOWER, 0));
  emit(&b, IADD3_R(2, 4, 6, 5, 4, IADD3_MODE_LEFT_SHIFT, 0, 0, IADD3_HEIGHT_LOWER));
  emit(&b, IADD3_R(3, 4, 5, 6, 5, 0, IADD3_HEIGHT_LOWER, IADD3_HEIGHT_UPPER, 0));
  emit(&b, EXIT());
  finish(&b, "iadd3", false);
}

static void vector_i2i_abs_neg(void) {
  Builder b;
  begin(&b);
  emit(&b, MOV32I(4, 0x80000000u));
  emit(&b, MOV32I(5, 0x12345678u));
  emit(&b, MOV32I(6, 0xfffffff0u));
  emit(&b, MOV32I(7, 0x0000ff80u));
  emit(&b, I2I_R(0, 4, 2, true, 2, true, 0, true, false, true));   /* |INT_MIN| saturated: 0x7fffffff */
  emit(&b, I2I_R(1, 6, 2, true, 2, true, 0, false, true, false));  /* -(-16) */
  emit(&b, I2I_R(2, 5, 2, false, 2, false, 0, false, true, false)); /* -0x12345678 as U32, wrapping */
  emit(&b, I2I_R(3, 7, 0, false, 1, true, 1, false, true, true));  /* -(byte 1 = 255) as S16: sign-extended */
  emit(&b, EXIT());
  finish(&b, "i2i_abs_neg", false);
}

static void vector_branches(void) {
  /* r0 = sum of 1..4 through a BRA loop; r1 via SSY/SYNC around a skipped
   * block; r2 from a PBK/BRK loop. */
  Builder b;
  begin(&b);
  g_cb[2] = 4;
  emit(&b, MOV32I(0, 0));
  emit(&b, MOV32I(4, 1));
  const uint32_t loop = next_index(&b);
  emit(&b, IADD_R(0, 0, 4));
  emit(&b, IADD32I(4, 4, 1));
  emit(&b, ISETP_C(0, 4, CB_SLOT, 8, 3)); /* p0 = r4 <= 4 */
  const uint32_t bra = next_index(&b);
  emit(&b, BRA(offset_to(bra, loop), 0, false));
  /* SSY: skip the MOV when p0 is false (it is now). */
  const uint32_t ssy = next_index(&b);
  emit(&b, SSY(0)); /* patched below */
  emit(&b, MOV32I(1, 11));
  const uint32_t bra2 = next_index(&b);
  emit(&b, BRA(0, 0, true)); /* patched: @!P0 BRA to sync */
  emit(&b, MOV32I(1, 22));
  const uint32_t sync = next_index(&b);
  emit(&b, SYNC());
  const uint32_t after = next_index(&b);
  /* PBK loop: r2 counts to 3, then BRK. */
  const uint32_t pbk = next_index(&b);
  emit(&b, PBK(0)); /* patched */
  emit(&b, MOV32I(2, 0));
  const uint32_t loop2 = next_index(&b);
  emit(&b, IADD32I(2, 2, 1));
  emit(&b, ISETP_C(1, 2, CB_SLOT, 8, 1)); /* p1 = r2 < 4 */
  emit(&b, BRK(1, true));                 /* @!P1 BRK */
  const uint32_t bra3 = next_index(&b);
  emit(&b, BRA(offset_to(bra3, loop2), (uint32_t)PT, false));
  const uint32_t end = next_index(&b);
  emit(&b, MOV32I(3, 0x99));
  emit(&b, EXIT());
  /* Patch the forward targets. */
  uint64_t w;
  w = SSY(offset_to(ssy, after));
  memcpy(b.bytes + SM_SPH_BYTES + 8u * ssy, &w, 8);
  w = BRA(offset_to(bra2, sync), 0, true);
  memcpy(b.bytes + SM_SPH_BYTES + 8u * bra2, &w, 8);
  w = PBK(offset_to(pbk, end));
  memcpy(b.bytes + SM_SPH_BYTES + 8u * pbk, &w, 8);
  finish(&b, "branches", false);
}

/* Structured control flow (wgsl.c, Sc): if / else nested two deep through
 * SSY/SYNC, with no dispatch loop. */
static void vector_nested_ifs(void) {
  Builder b;
  begin(&b);
  g_cb[0] = 4;
  g_cb[1] = 2;
  emit(&b, MOV32I(4, 3));
  emit(&b, ISETP_C(0, 4, CB_SLOT, 0, 3)); /* p0 = 3 <= 4 */
  emit(&b, ISETP_C(1, 4, CB_SLOT, 4, 1)); /* p1 = 3 < 2: false */
  const uint32_t ssy1 = next_index(&b);
  emit(&b, SSY(0));
  const uint32_t bra1 = next_index(&b);
  emit(&b, BRA(0, 0, true));
  emit(&b, MOV32I(0, 1));
  const uint32_t ssy2 = next_index(&b);
  emit(&b, SSY(0));
  const uint32_t bra2 = next_index(&b);
  emit(&b, BRA(0, 1, true));
  emit(&b, MOV32I(1, 10));
  emit(&b, SYNC());
  const uint32_t else2 = next_index(&b);
  emit(&b, MOV32I(1, 20));
  emit(&b, SYNC());
  const uint32_t end2 = next_index(&b);
  emit(&b, MOV32I(2, 100));
  emit(&b, SYNC());
  const uint32_t else1 = next_index(&b);
  emit(&b, MOV32I(0, 2));
  emit(&b, SYNC());
  const uint32_t end1 = next_index(&b);
  emit(&b, MOV32I(3, 7));
  emit(&b, EXIT());
  patch(&b, ssy1, SSY(offset_to(ssy1, end1)));
  patch(&b, bra1, BRA(offset_to(bra1, else1), 0, true));
  patch(&b, ssy2, SSY(offset_to(ssy2, end2)));
  patch(&b, bra2, BRA(offset_to(bra2, else2), 1, true));
  finish(&b, "nested_ifs", false);
  CHECK(strstr(g_text, "switch (pc)") == NULL);
}

/* `if (p0 && p1)`: both conditions branch to one else block, which the
 * structured form emits in both arms. */
static void vector_short_circuit(void) {
  Builder b;
  begin(&b);
  g_cb[0] = 4;
  g_cb[1] = 2;
  emit(&b, MOV32I(4, 3));
  emit(&b, ISETP_C(0, 4, CB_SLOT, 0, 3)); /* p0 = 3 <= 4 */
  emit(&b, ISETP_C(1, 4, CB_SLOT, 4, 1)); /* p1 = 3 < 2: false */
  emit(&b, MOV32I(0, 5));
  emit(&b, MOV32I(2, 6));
  const uint32_t ssy = next_index(&b);
  emit(&b, SSY(0));
  const uint32_t bra1 = next_index(&b);
  emit(&b, BRA(0, 0, true));
  const uint32_t bra2 = next_index(&b);
  emit(&b, BRA(0, 1, true));
  emit(&b, MOV32I(1, 1));
  emit(&b, SYNC());
  const uint32_t els = next_index(&b);
  emit(&b, MOV32I(1, 2));
  emit(&b, IADD32I(0, 0, 1));
  emit(&b, SYNC());
  const uint32_t end = next_index(&b);
  emit(&b, MOV32I(3, 9));
  emit(&b, EXIT());
  patch(&b, ssy, SSY(offset_to(ssy, end)));
  patch(&b, bra1, BRA(offset_to(bra1, els), 0, true));
  patch(&b, bra2, BRA(offset_to(bra2, els), 1, true));
  finish(&b, "short_circuit", false);
  CHECK(strstr(g_text, "switch (pc)") == NULL);
}

/* EXIT inside a loop: out of the loop and the program. */
static void vector_loop_exit(void) {
  Builder b;
  begin(&b);
  g_cb[0] = 3;
  emit(&b, MOV32I(0, 0));
  emit(&b, MOV32I(1, 7));
  emit(&b, MOV32I(2, 8));
  emit(&b, MOV32I(3, 9));
  const uint32_t loop = next_index(&b);
  emit(&b, IADD32I(0, 0, 1));
  emit(&b, ISETP_C(0, 0, CB_SLOT, 0, 1)); /* p0 = r0 < 3 */
  emit(&b, EXIT_P(0, true));              /* @!P0 EXIT */
  emit(&b, IADD32I(1, 1, 1));
  const uint32_t bra = next_index(&b);
  emit(&b, BRA(offset_to(bra, loop), (uint32_t)PT, false));
  finish(&b, "loop_exit", false);
  CHECK(strstr(g_text, "switch (pc)") == NULL && strstr(g_text, "xd = true;") != NULL);
  /* The step guard leaves only its own loop (macOS 13's Metal compiler). */
  CHECK(strstr(g_text, "if (steps > 1048576u) { xf = true; break; }") != NULL);
}

/* KIL inside an if: the pixel is discarded. */
static void vector_kill_in_if(void) {
  Builder b;
  begin(&b);
  put_varying(0, 1.0f, 0.0f, 0.0f, 0.0f);
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, FSETP_R(0, 4, 5, 4)); /* p0 = 1 > 0 */
  emit(&b, MOV32I(0, 1));
  const uint32_t ssy = next_index(&b);
  emit(&b, SSY(0));
  const uint32_t bra = next_index(&b);
  emit(&b, BRA(0, 0, true));
  emit(&b, KIL_P((uint32_t)PT));
  emit(&b, SYNC());
  const uint32_t skip = next_index(&b);
  emit(&b, MOV32I(0, 2));
  emit(&b, SYNC());
  const uint32_t end = next_index(&b);
  emit(&b, MOV32I(1, 3));
  emit(&b, EXIT());
  patch(&b, ssy, SSY(offset_to(ssy, end)));
  patch(&b, bra, BRA(offset_to(bra, skip), 0, true));
  finish(&b, "kill_in_if", false);
  CHECK(strstr(g_text, "switch (pc)") == NULL && strstr(g_text, "discard;") != NULL);
}

/* The layer input (gl_Layer, attribute 0x64) is the draw's layer word,
 * read as integer bits (a float round trip would make them a denormal). */
static void vector_layer_input(void) {
  Builder b;
  begin(&b);
  emit(&b, IPA(0, SM_ATTR_LAYER, 0, RZ));
  emit(&b, I2F_R(1, 0));
  emit(&b, EXIT());
  finish(&b, "layer_input", false);
  char want[32];
  snprintf(want, sizeof(want), "r0 = D[%uu];", WGSL_DRAW_LAYER);
  CHECK(strstr(g_text, want) != NULL);
}

/* An automatic-LOD sample inside a structured branch takes its level from
 * derivatives (t0_lod) as in straight code; one pixel, so level 0 here. */
static void vector_branch_texture(void) {
  Builder b;
  begin(&b);
  put_varying(0, 0.25f, 0.75f, 0.6f, 0.0f);
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, FSETP_R(0, 4, 5, 1)); /* p0 = 0.25 < 0.75 */
  emit(&b, MOV32I(0, 0));
  emit(&b, MOV32I(1, 0));
  emit(&b, MOV32I(2, 0));
  emit(&b, MOV32I(3, 0));
  const uint32_t ssy = next_index(&b);
  emit(&b, SSY(0));
  const uint32_t bra = next_index(&b);
  emit(&b, BRA(0, 0, true));
  emit(&b, TEXS(0, 2, 4, 5, 1, 4, 0)); /* automatic LOD */
  emit(&b, SYNC());
  const uint32_t skip = next_index(&b);
  emit(&b, MOV32I(3, 5));
  emit(&b, SYNC());
  const uint32_t end = next_index(&b);
  emit(&b, EXIT());
  patch(&b, ssy, SSY(offset_to(ssy, end)));
  patch(&b, bra, BRA(offset_to(bra, skip), 0, true));
  finish(&b, "branch_texture", true);
  CHECK(strstr(g_text, "switch (pc)") == NULL && strstr(g_text, "t0_lod(") != NULL);
}

/* An automatic level inside a branch one pixel of the quad did not take:
 * its coordinates are only computed in there, so the level must come from
 * the pixels that did (`across` or down is the way to the other pixel;
 * neither: the whole quad takes the branch, and its coordinates are 30 texels
 * apart - level 1). */
#define QUAD_FAR 30.0f
static void vector_quad_parts(bool across, bool down, uint32_t x, uint32_t y, const char *name) {
  Builder b;
  begin(&b);
  b.bytes[0x18] = b.bytes[0x19] = 0xff; /* generics 0 and 1: screen-linear, not flat */
  put_varying(0, QUAD_FAR, QUAD_FAR, 0.0f, 0.0f); /* far from the 0 the other pixel's registers hold */
  put_varying(1, -1.0f, 0.0f, 0.0f, 0.0f);
  emit(&b, IPA(7, SM_ATTR_GENERIC + 16u, 0, (uint32_t)RZ));
  emit(&b, FSETP_R(0, 7, RZ, 4)); /* p0 = the second varying > 0 */
  for (uint32_t k = 0; k < 6u; k++) emit(&b, MOV32I(k, 0));
  const uint32_t ssy = next_index(&b);
  emit(&b, SSY(0));
  const uint32_t bra = next_index(&b);
  emit(&b, BRA(0, 0, false));
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, TEXS(0, 2, 4, 5, 1, 4, 0)); /* automatic LOD */
  emit(&b, SYNC());
  const uint32_t skip = next_index(&b);
  emit(&b, SYNC());
  const uint32_t end = next_index(&b);
  emit(&b, EXIT());
  patch(&b, ssy, SSY(offset_to(ssy, end)));
  patch(&b, bra, BRA(offset_to(bra, skip), 0, false));
  const bool parts = across || down;
  memset(g_quad_step, 0, sizeof(g_quad_step));
  g_quad_pixel[0] = x;
  g_quad_pixel[1] = y;
  if (across) g_quad_step[0][1][0] = x ? -2.0f : 2.0f; /* + for the pixel beside: it skips the sample */
  if (down) g_quad_step[1][1][0] = y ? -2.0f : 2.0f;
  if (!parts) g_quad_step[0][0][0] = QUAD_FAR / (float)TEX_W;
  uint32_t level0[4];
  g_quad_vector = true;
  sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
  CHECK(reference(level0)); /* level 0's texel, where the quad parts */
  if (parts) g_level_want = level0;
  finish_level(&b, name, true);
  g_quad_vector = false;
  CHECK(strstr(g_text, "enable subgroups;") != NULL && strstr(g_text, "let ql = qlive(") != NULL);
  /* The lane number takes the place of a varying: with all of them in use, no subgroups. */
  static Wgsl_Program_Desc full;
  wgsl_default_desc(&g_prog, &full, WGSL_MAX_VARYINGS);
  const uint64_t hash = wgsl_desc_hash(&full, &g_prog);
  full.subgroups = true;
  CHECK(wgsl_desc_hash(&full, &g_prog) != hash);
  full.varying_count = WGSL_MAX_VARYINGS - 1u;
  CHECK(wgsl_translate(&g_prog, &full, g_text, sizeof(g_text)).ok && strstr(g_text, "qlive(") != NULL);
  full.varying_count = WGSL_MAX_VARYINGS;
  CHECK(wgsl_translate(&g_prog, &full, g_text, sizeof(g_text)).ok && strstr(g_text, "subgroup") == NULL);
  /* Without subgroups the text is the plain one. */
  finish(&b, "quad_plain", true);
  CHECK(strstr(g_text, "subgroup") == NULL && strstr(g_text, "let r = max(dot(dx, dx), dot(dy, dy));") != NULL);
}

/* A sample every pixel takes, in a program with a branch before it: the
 * lanes are together again, and the text asks for no subgroups. */
static void vector_quad_whole(void) {
  Builder b;
  begin(&b);
  put_varying(0, 0.3f, 0.6f, 0.0f, 0.0f);
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, FSETP_R(0, 4, RZ, 4));
  const uint32_t ssy = next_index(&b);
  emit(&b, SSY(0));
  const uint32_t bra = next_index(&b);
  emit(&b, BRA(0, 0, true));
  emit(&b, MOV32I(6, 1));
  emit(&b, SYNC());
  const uint32_t skip = next_index(&b);
  emit(&b, SYNC());
  const uint32_t join = next_index(&b);
  emit(&b, TEXS(0, 2, 4, 5, 1, 4, 0)); /* automatic LOD */
  emit(&b, EXIT());
  patch(&b, ssy, SSY(offset_to(ssy, join)));
  patch(&b, bra, BRA(offset_to(bra, skip), 0, true));
  memset(g_quad_step, 0, sizeof(g_quad_step));
  g_quad_pixel[0] = g_quad_pixel[1] = 0;
  g_quad_vector = true;
  finish(&b, "quad_whole", true);
  g_quad_vector = false;
  CHECK(strstr(g_text, "switch (pc)") == NULL && strstr(g_text, "t0_lod(tc") != NULL && strstr(g_text, "subgroup") == NULL);
}

/* A PBK/BRK loop inside another; with `two_level`, the inner loop also
 * branches straight out of both - a jump the structured form cannot make
 * (the dispatch loop runs it). */
static void nested_loops(bool two_level) {
  Builder b;
  begin(&b);
  g_cb[0] = 3;
  g_cb[1] = 4;
  emit(&b, MOV32I(0, 0));
  emit(&b, MOV32I(1, 0));
  emit(&b, MOV32I(3, 0));
  const uint32_t pbk1 = next_index(&b);
  emit(&b, PBK(0));
  const uint32_t outer = next_index(&b);
  emit(&b, MOV32I(2, 0));
  const uint32_t pbk2 = next_index(&b);
  emit(&b, PBK(0));
  const uint32_t inner = next_index(&b);
  emit(&b, IADD32I(2, 2, 1));
  emit(&b, IADD32I(1, 1, 1));
  emit(&b, ISETP_C(1, 2, CB_SLOT, 0, 1)); /* p1 = r2 < 3 */
  emit(&b, ISETP_C(2, 1, CB_SLOT, 4, 4)); /* p2 = r1 > 4 */
  const uint32_t out = next_index(&b);
  if (two_level) emit(&b, BRA(0, 2, false)); /* @P2 BRA outer_end */
  emit(&b, BRK(1, true));                    /* @!P1 BRK */
  const uint32_t bra_inner = next_index(&b);
  emit(&b, BRA(offset_to(bra_inner, inner), (uint32_t)PT, false));
  const uint32_t inner_end = next_index(&b);
  emit(&b, IADD32I(0, 0, 1));
  emit(&b, ISETP_C(0, 0, CB_SLOT, 0, 1)); /* p0 = r0 < 3 */
  emit(&b, BRK(0, true));                 /* @!P0 BRK */
  const uint32_t bra_outer = next_index(&b);
  emit(&b, BRA(offset_to(bra_outer, outer), (uint32_t)PT, false));
  const uint32_t outer_end = next_index(&b);
  emit(&b, MOV32I(3, 0x55));
  emit(&b, EXIT());
  patch(&b, pbk1, PBK(offset_to(pbk1, outer_end)));
  patch(&b, pbk2, PBK(offset_to(pbk2, inner_end)));
  if (two_level) patch(&b, out, BRA(offset_to(out, outer_end), 2, false));
  finish(&b, two_level ? "two_level_break" : "nested_loops", false);
  CHECK((strstr(g_text, "switch (pc)") != NULL) == two_level);
}

static void vector_select_texture(void) {
  Builder b;
  begin(&b);
  put_varying(0, 0.25f, 0.75f, 0.6f, 0.0f);
  put_varying(1, 1.0f, 2.0f, 0.0f, 0.0f);
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, TEXS(0, 2, 4, 5, 1, 4, 0)); /* RGBA -> r0, r1, r2, r3 */
  emit(&b, IPA(6, SM_ATTR_GENERIC + 16u, 0, (uint32_t)RZ));
  emit(&b, IPA(7, SM_ATTR_GENERIC + 20u, 0, (uint32_t)RZ));
  emit(&b, FSETP_R(2, 6, 7, 1));      /* p2 = 1 < 2 */
  emit(&b, SEL_R(3, 6, 7, 2));        /* r3 = p2 ? r6 : r7 */
  emit(&b, EXIT());
  finish(&b, "texture", true);
}

/* ALU forms: R4.. preset, up to four results in R0..R3. `want` is worked
 * out by hand from the instructions' definitions (as
 * maxwell_shader_test's test_alu_cases) and checked on the interpreter
 * here, on the translation by wgsl-vectors.mjs. */
#define CC_BIT (1ull << 47)
#define PT48 (PT << 48)
#define F32_1 0x3f800000u
#define CC_EQ 2u
#define CC_GT 4u
#define CC_NEU 13u
#define CC_SFT 21u
#define CC_HS 22u
#define CC_OFT 23u
#define ALU_INSNS 9u
static uint64_t CSET(uint32_t d, uint32_t cond) { return op_top(0x5098) | GUARD | (PT << 39) | ((uint64_t)cond << 8) | rd(d); }
static uint64_t CSETP(uint32_t pd, uint32_t cond) {
  return op_top(0x50a0) | GUARD | (PT << 39) | ((uint64_t)cond << 8) | ((uint64_t)pd << 3) | PT;
}
/* Rd = Pp ? ~0 : 0. */
static uint64_t P_TO_R(uint32_t d, uint32_t p) { return PSET(d, p, (uint32_t)PT, (uint32_t)PT, 0, 0, false); }
static uint64_t I2I_CC(uint32_t d, uint32_t b) { return I2I_R(d, b, 2, false, 2, false, 0, false, false, false) | CC_BIT; }

typedef struct Alu_Vector {
  const char *name;
  uint32_t in[4];              /* R4..R7 */
  uint64_t code[ALU_INSNS];    /* up to the first 0 */
  uint32_t want[4];
} Alu_Vector;

static void vector_alu(void) {
#define ABD(d, a, b) (GUARD | rb(b) | ra(a) | rd(d))
#define IADD_SUB(d, a, b) (op_top(0x5c10) | (1ull << 48) | ABD(d, a, b))
#define IADD_X (1ull << 43)
#define IADD_SAT (1ull << 50)
#define IADD32I_SUBR(d, a, imm) (IADD32I(d, a, imm) | (1ull << 56)) /* imm - Ra */
#define XM_SIGNED ((1ull << XMAD_SIGNED_A_BIT) | (1ull << XMAD_SIGNED_B_BIT))
#define XM_CSFU ((uint64_t)XMAD_CSFU << 50)
#define LOP3_AND(d, a, b, c) (op_top(0x5be0) | rc(c) | (0x80ull << 28) | ABD(d, a, b)) /* a & b & c */
#define LEA_S4(d, a, b) (op_top(0x5bd0) | PT48 | (4ull << 39) | ABD(d, a, b))
#define TO_P1(w) (((w) & ~PT48) | (1ull << 48))
#define LEA_NEG (1ull << 45)
#define LEA_X (1ull << 46)
#define LEA_HI_S4(d, a, b, c) (op_top(0x5bd8) | PT48 | (4ull << 28) | rc(c) | ABD(d, a, b))
#define LEA_HI_NEG (1ull << 37)
#define LEA_HI_X (1ull << 38)
#define VMAD(d, a, b, c, pa, pb) (op_top(0x5f04) | rc(c) | ((uint64_t)(pa) << 36) | ((uint64_t)(pb) << 28) | ABD(d, a, b))
#define V_SIGNED (3ull << 48)
  const uint32_t rz = (uint32_t)RZ;
  const Alu_Vector vectors[] = {
      /* a + b, a - b, b - a, b, in every quad lane */
      {"fswzadd", {(uint32_t)f_bits(5.0f), (uint32_t)f_bits(3.0f)},
       {op_top(0x50f8) | ABD(0, 4, 5), op_top(0x50f8) | (0x55ull << 28) | ABD(1, 4, 5),
        op_top(0x50f8) | (0xaaull << 28) | ABD(2, 4, 5), op_top(0x50f8) | (0xffull << 28) | ABD(3, 4, 5)},
       {(uint32_t)f_bits(8.0f), (uint32_t)f_bits(2.0f), (uint32_t)f_bits(-2.0f), (uint32_t)f_bits(3.0f)}},
      /* NVN's boolean test (the real CSETP word), then GT after 5 - 3 and 3 - 5 */
      {"csetp_neu", {0, 7, 5, 3},
       {I2I_CC(rz, 4), 0x50a0038000070d17ull, P_TO_R(0, 2), I2I_CC(rz, 5), 0x50a0038000070d17ull, P_TO_R(1, 2),
        IADD_SUB(rz, 6, 7) | CC_BIT, CSETP(1, CC_GT), P_TO_R(2, 1)},
       {0, 0xffffffffu, 0xffffffffu, 0}},
      {"cset", {3, 5}, {IADD_SUB(rz, 4, 5) | CC_BIT, CSET(0, CC_GT), CSET(1, CC_SFT) | (1ull << 44), CSET(2, CC_HS), CSET(3, CC_NEU)},
       {0, F32_1, 0, 0xffffffffu}},
      {"pset_cc", {0}, {PSET(0, 7, 7, 7, 0, 0, false) | (1ull << 15) | CC_BIT, CSET(1, CC_EQ), PSET(2, 7, 7, 7, 0, 0, true) | CC_BIT, CSET(3, CC_EQ)},
       {0, 0xffffffffu, F32_1, 0}},
      /* 64-bit subtractions: 0x5_00000000 - 1, then 0 - 0 (which does not borrow) */
      {"iadd_sub64", {0, 5, 1, 0},
       {IADD_SUB(0, 4, 6) | CC_BIT, IADD_SUB(1, 5, 7) | IADD_X, IADD_SUB(2, 4, 7) | CC_BIT, IADD_SUB(3, 5, 7) | IADD_X},
       {0xffffffffu, 4, 0, 5}},
      {"iadd_po_sat", {0x7fffffffu, 0, 0x80000000u, 4},
       {IADD_R(0, 7, 7) | (3ull << 48), IADD_SUB(1, 5, 6) | IADD_SAT, IADD_SUB(rz, 5, 5) | CC_BIT, IADD_R(2, 4, 5) | IADD_X | IADD_SAT,
        IADD32I(3, 7, 10) | (3ull << 55)},
       {9, 0x7fffffffu, 0x7fffffffu, 15}},
      {"iadd32i_x", {3, 0}, {IADD32I_SUBR(0, 5, 10) | (1ull << 52), IADD32I_SUBR(1, 4, 10) | (1ull << 53), IADD_R(rz, 5, 5) | CC_BIT,
                             IADD32I_SUBR(2, 4, 10) | (1ull << 53), IADD32I_SUBR(3, 4, 10)},
       {10, 7, 6, 7}},
      /* 0 + 0 - 0 carries; the high half then does not borrow; R3 = 33-bit (a + b) >> 16 */
      {"iadd3_x", {0, 7, 2, 0xffffffffu},
       {IADD3_R(0, 4, 4, 4, 1, 0, 0, 0, 0) | CC_BIT, IADD3_R(1, 5, 6, 4, 2, 0, 0, 0, 0) | (1ull << IADD3_X_BIT),
        IADD_R(rz, 4, 4) | CC_BIT, IADD3_R(2, 5, 6, 4, 2, 0, 0, 0, 0) | (1ull << IADD3_X_BIT),
        IADD3_R(3, 7, 7, 4, 0, IADD3_MODE_RIGHT_SHIFT, 0, 0, 0)},
       {0, 5, 4, 0x1ffffu}},
      {"xmad_signed", {0xffffu, 3, 0xfffeu, 10},
       {XMAD_R(0, 4, 5, 7) | XM_SIGNED, XMAD_R(1, 4, 6, rz) | (1ull << XMAD_SIGNED_A_BIT), XMAD_R(2, 4, 4, 7) | XM_SIGNED | XM_CSFU,
        XMAD_R(3, 4, rz, 7) | XM_SIGNED | XM_CSFU},
       {7, 0xffff0002u, 0xfffe000bu, 10}},
      /* 0xffff * 0xffff + 0x1ffff = 1_00000000: 0, carry; .X adds it to 2 * 3 */
      {"xmad_cc_x", {0xffffu, 0x1ffffu, 2, 3},
       {XMAD_R(0, 4, 4, 5) | CC_BIT, CSET(1, CC_EQ), XMAD_R(2, 6, 7, rz) | (1ull << XMAD_X_BIT), CSET(3, CC_OFT)},
       {0, 0xffffffffu, 7, 0}},
      {"lop_test", {3, 1, 2}, {TO_P1(LOP_R(rz, 5, 6, 0)) | (2ull << LOP_TEST_BIT), P_TO_R(0, 1),
                               TO_P1(LOP_R(1, 4, 5, 0)), P_TO_R(2, 1),
                               TO_P1(LOP_R(rz, 5, 6, 0)) | (1ull << LOP_TEST_BIT), P_TO_R(3, 1)},
       {0xffffffffu, 1, 0, 0xffffffffu}},
      /* a | (0xff & c), a & -16 & c; then a & b & c tested into P1 */
      {"lop3_imm_pred", {0x100u, 0x1234u, 0xffffffffu, 0x40u},
       {op_top(0x3cf8) | GUARD | rc(5) | (0xffull << 20) | ra(4) | rd(0), op_top(0x3d80) | GUARD | rc(6) | (0x7fff0ull << 20) | ra(5) | rd(1),
        LOP3_AND(rz, 4, 5, 6) | (1ull << 48) | (2ull << LOP3_TEST_BIT), P_TO_R(2, 1), LOP3_AND(rz, 4, 5, 6) | PT48 | CC_BIT, CSET(3, CC_EQ)},
       {0x134u, 0x1230u, 0xffffffffu, 0xffffffffu}},
      /* (R7:0) >> 4: the high word unsigned (type 2), signed (3) and the low word by 36 */
      {"shf_types", {4, 36, 0, 0x80000000u},
       {op_top(0x5cf8) | rc(7) | (1ull << 48) | (2ull << 37) | ABD(0, 6, 4), op_top(0x5cf8) | rc(7) | (1ull << 48) | (3ull << 37) | ABD(1, 6, 4),
        op_top(0x5cf8) | rc(7) | (2ull << 37) | ABD(2, 6, 5), op_top(0x5cf8) | rc(7) | (3ull << 37) | ABD(3, 6, 5)},
       {0x08000000u, 0xf8000000u, 0x08000000u, 0xf8000000u}},
      /* f16 2.0 : 1.0 */
      {"f2i_h1_shr_brev", {0x40003c00u, 1, 4},
       {(F2I_R(0, 4) & ~(3ull << 10)) | (1ull << 10), (F2I_R(1, 4) & ~(3ull << 10)) | (1ull << 10) | (1ull << F2I_H1_BIT),
        op_top(0x5c28) | (1ull << SHR_BREV_BIT) | ABD(2, 5, 6), op_top(0x5c29) | (1ull << SHR_BREV_BIT) | ABD(3, 5, 6)},
       {1, 2, 0x08000000u, 0xf8000000u}},
      /* -(0 << 4) + 0 carries; .X adds it: (1 << 4) + 0x20 + 1; ~(1 << 4) + 0x20 without a carry */
      {"lea_cc_x", {0, 1, 0x20u}, {TO_P1(LEA_S4(0, 4, 4)) | LEA_NEG | CC_BIT, P_TO_R(1, 1), LEA_S4(2, 5, 6) | LEA_X,
                                   IADD_R(rz, 4, 4) | CC_BIT, LEA_S4(3, 5, 6) | LEA_NEG | LEA_X},
       {0, 0xffffffffu, 0x31u, 0xfu}},
      /* The high word of (1:80000000) << 4 = 0x18, + 0x100 */
      {"lea_hi", {0x80000000u, 0x100u, 1, 0},
       {IADD_SUB(rz, 7, 7) | CC_BIT, LEA_HI_S4(0, 4, 5, 6), LEA_HI_S4(1, 4, 5, 6) | LEA_HI_X,
        LEA_HI_S4(2, 4, 5, 6) | LEA_HI_NEG, (LEA_HI_S4(3, 4, 5, 6) & ~(0x1full << 28))},
       {0x118u, 0x119u, 0xe8u, 0x101u}},
      /* (3 << 2) - 0 carries out, (0 << 2) - 7 does not, -(0 << 2) + 3 does */
      {"iscadd_cc_neg", {3, 0, 7},
       {op_top(0x5c18) | (2ull << 39) | (1ull << 48) | CC_BIT | ABD(rz, 4, 5), IADD_R(0, 5, 5) | IADD_X,
        op_top(0x5c18) | (2ull << 39) | (1ull << 48) | CC_BIT | ABD(1, 5, 6), IADD_R(2, 5, 5) | IADD_X,
        op_top(0x5c18) | (2ull << 39) | (1ull << 49) | CC_BIT | ABD(rz, 5, 4), IADD_R(3, 5, 5) | IADD_X},
       {1, 0xfffffff9u, 0, 1}},
      {"al2p_iscadd32i", {0x10u, 3, 0x80000000u},
       {op_top(0xefa0) | GUARD | (PT << 44) | (0x80ull << AL2P_ADDRESS_BIT) | ra(4) | rd(0),
        op_top(0x1400) | GUARD | (4ull << ISCADD32I_SHIFT_BIT) | (0x100000ull << 20) | ra(5) | rd(1),
        op_top(0x1400) | GUARD | (1ull << ISCADD32I_CC_BIT) | (0x80000000ull << 20) | ra(6) | rd(2), CSET(3, CC_OFT)},
       {0x90u, 0x100030u, 0, 0xffffffffu}},
      /* max(max(a.B2, b.B3), 0) */
      {"vmnmx_bytes", {0x00450000u, 0x12ffffffu, 0x00770000u},
       {op_top(0x3b34) | rc(RZ) | (2ull << 36) | (3ull << 28) | ABD(0, 4, 5), op_top(0x3b34) | rc(RZ) | (2ull << 36) | (2ull << 28) | ABD(1, 5, 6),
        op_top(0x3b34) | rc(RZ) | (5ull << 36) | (4ull << 28) | ABD(2, 4, 4), op_top(0x3b34) | rc(RZ) | (6ull << 36) | (6ull << 28) | ABD(3, 4, 6)},
       {0x45u, 0xffu, 0x45u, 0x00770000u}},
      /* -2 * 3 + 10; 128 * 64 + 128 >> 7; -32768 * 1 >> 15 */
      {"vmad", {0xfffe0080u, 0x00030040u, 10, 0x00018000u},
       {VMAD(0, 4, 5, 6, 5, 5) | V_SIGNED, VMAD(1, 4, 5, 4, 4, 4) | (1ull << 51), VMAD(2, 7, 7, rz, 4, 5) | V_SIGNED | (2ull << 51),
        VMAD(3, 4, 5, 6, 0, 0)},
       {4, 0x01fffc41u, 0xffffffffu, 0x200au}},
      /* Saturation: signed high and low, unsigned; the last wraps */
      {"vmad_sat", {0x80007fffu, 0x7fffffffu, 0x80000000u, 0xffffffffu},
       {VMAD(0, 4, 4, 5, 4, 4) | V_SIGNED | (1ull << 55), VMAD(1, 4, 4, 6, 5, 4) | V_SIGNED | (1ull << 55),
        VMAD(2, 7, 7, 7, 4, 4) | (1ull << 55), VMAD(3, 7, 7, 7, 4, 4)},
       {0x7fffffffu, 0x80000000u, 0xffffffffu, 0xfffe0000u}},
  };
  for (uint32_t i = 0; i < sizeof(vectors) / sizeof(vectors[0]); i++) {
    const Alu_Vector *v = &vectors[i];
    Builder b;
    begin(&b);
    for (uint32_t r = 0; r < 4u; r++) emit(&b, MOV32I(r, 0));
    for (uint32_t r = 0; r < 4u; r++) emit(&b, MOV32I(4u + r, v->in[r]));
    for (uint32_t k = 0; k < ALU_INSNS && v->code[k]; k++) emit(&b, v->code[k]);
    emit(&b, EXIT());
    finish(&b, v->name, false);
    CHECK(g_prog.unknown_ops == 0);
    for (uint32_t c = 0; c < 4u; c++) {
      if (g_thread.r[c][0] != v->want[c])
        fprintf(stderr, "[wgsl_test] %s r%u: %08x, want %08x\n", v->name, c, g_thread.r[c][0], v->want[c]);
      CHECK(g_thread.r[c][0] == v->want[c]);
    }
  }
}

/* The constant-buffer forms, whose .X, .NEG and shift sit elsewhere; and
 * SYNC's condition code: SYNC.EQ after a nonzero I2I.CC falls through. */
static void vector_alu_cbuf(void) {
  Builder b;
  begin(&b);
  g_cb[1] = 0x100u;
  emit(&b, MOV32I(4, 0x80000000u));
  emit(&b, MOV32I(5, 1));
  emit(&b, IADD_SUB((uint32_t)RZ, 5, 5) | CC_BIT); /* C = 1, Z = 1 */
  const uint64_t lea_hi_c = op_top(0x1800) | GUARD | PT48 | (4ull << 51) | rc(5) | cbuf(CB_SLOT, 4) | ra(4);
  emit(&b, lea_hi_c | (1ull << 57) | rd(0));
  emit(&b, lea_hi_c | (1ull << 56) | rd(1));
  emit(&b, op_top(0x4e00) | GUARD | (1ull << XMAD_CBUF_X_BIT) | rc(5) | cbuf(CB_SLOT, 4) | ra(5) | rd(2)); /* 1 * 0x100 + 1 + C */
  const uint32_t ssy = next_index(&b);
  emit(&b, SSY(0));
  emit(&b, MOV32I(3, 1));
  emit(&b, I2I_CC((uint32_t)RZ, 5));
  emit(&b, op_top(0xf0f8) | GUARD | CC_EQ);
  emit(&b, MOV32I(3, 2));
  emit(&b, SYNC());
  const uint64_t target = SSY(offset_to(ssy, next_index(&b)));
  memcpy(b.bytes + SM_SPH_BYTES + 8u * ssy, &target, 8);
  emit(&b, EXIT());
  finish(&b, "alu_cbuf_sync_cc", false);
  CHECK(g_prog.unknown_ops == 0);
  CHECK(g_thread.r[0][0] == 0x119u && g_thread.r[1][0] == 0xe8u && g_thread.r[2][0] == 0x102u && g_thread.r[3][0] == 2u);
}

/* PSET: predicates to registers (all-ones / 1.0 / 0). */
static void vector_pset(void) {
  Builder b;
  begin(&b);
  put_varying(0, 1.0f, 2.0f, 0.0f, 0.0f);
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, FSETP_R(1, 4, 5, 1));                                  /* p1 = 1 < 2 */
  emit(&b, FSETP_R(2, 5, 4, 1));                                  /* p2 = 2 < 1 */
  emit(&b, PSET(0, 1, (uint32_t)PT, (uint32_t)PT, 0, 0, false));  /* ~0 */
  emit(&b, PSET(1, 1, 2, (uint32_t)PT, 0, 0, true));              /* 0 */
  emit(&b, PSET(2, 1, 2, (uint32_t)PT, 1, 0, true));              /* 1.0 */
  emit(&b, PSET(3, 2, (uint32_t)PT, (uint32_t)PT, 0, 0, false));  /* 0 */
  emit(&b, EXIT());
  finish(&b, "pset", false);
}

/* Sampling at a NaN or infinite coordinate: the hardware's fixed-point
 * conversion makes NaN 0 and saturates infinities (texture.c
 * sample_coord); the translation's scoord() must match, not filter with NaN
 * weights (Tears of the Kingdom's Zora splash particles sampled at NaN). */
static void vector_texture_bad_coord(float u, const char *name) {
  Builder b;
  begin(&b);
  put_varying(0, u, 0.75f, 0.0f, 0.0f);
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, TEXS(0, 2, 4, 5, 1, 4, 0)); /* RGBA -> r0, r1, r2, r3 */
  emit(&b, EXIT());
  finish(&b, name, true);
  CHECK(strstr(g_text, "scoord(s)") != NULL); /* the coordinates pass scoord() */
}

/* TEXS writing packed halves: (r, g) in r0 and (b, a) in r2. */
static void vector_texture_half(void) {
  Builder b;
  begin(&b);
  put_varying(0, 0.25f, 0.75f, 0.0f, 0.0f);
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, MOV32I(1, 0x11111111u));
  emit(&b, MOV32I(3, 0x33333333u));
  emit(&b, TEXS_HALF(0, 2, 4, 5, 1, 4, 0)); /* RGBA -> halves in r0, r2; r1, r3 kept */
  emit(&b, EXIT());
  finish(&b, "texture_half", false);
}

/* The same sample through a hardware sampler (bilinear weights differ in
 * the last bits: compared as floats). */
static void vector_texture_hw(void) {
  Builder b;
  begin(&b);
  put_varying(0, 0.3f, 0.6f, 0.0f, 0.0f);
  put_varying(1, 1.0f, 2.0f, 0.0f, 0.0f);
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, TEXS(0, 2, 4, 5, 1, 4, 0));
  emit(&b, EXIT());
  g_hw_sample_mask = 1u;
  finish(&b, "texture_hw", true);
}

/* TEXS 2D DC beside a hardware sampler: a sample with a depth reference
 * is filtered in the shader (the sampler here compares nothing, so the
 * texel comes back as it is). */
static void vector_texture_hw_shadow(void) {
  Builder b;
  begin(&b);
  put_varying(0, 0.3f, 0.6f, 0.0f, 0.0f);
  put_varying(1, 1.0f, 2.0f, 0.0f, 0.0f);
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, IPA(6, SM_ATTR_GENERIC + 16u, 0, (uint32_t)RZ)); /* depth reference 1.0 */
  emit(&b, TEXS(0, 2, 4, 6, 4, 4, 0));
  emit(&b, EXIT());
  g_hw_sample_mask = 1u;
  finish(&b, "texture_hw_shadow", true);
}

/* TEXS 2D LL: the explicit level picks level 1 (see g_mip_vector). */
static void vector_texture_lod(void) {
  Builder b;
  begin(&b);
  put_varying(0, 0.3f, 0.6f, 0.0f, 0.0f);
  put_varying(1, 1.0f, 2.0f, 0.0f, 0.0f);
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, IPA(6, SM_ATTR_GENERIC + 16u, 0, (uint32_t)RZ)); /* lod 1.0 */
  emit(&b, TEXS(0, 2, 4, 6, 3, 4, 0));
  emit(&b, EXIT());
  finish_level(&b, "texture_lod", true);
}

/* ---- offsets, gradients and queries (TLD4, TXD, TEX, TXQ, TMML) ----- */

/* The vector forms' fields (envytools gm107, NAK sm50.rs): array 28, dimension 29-30, mask 31-34, TLD4's
 * offset mode 54-55 and component 56-57, TXD's offset 35, TEX's offset 54 and LOD mode 55-56. */
#define TEX_2D (1ull << 29)
#define TEX_3D (2ull << 29)
#define TEX_CUBE (3ull << 29)
#define TEX_ARRAY_BIT (1ull << 28)
#define TEX_MASK(m) ((uint64_t)(m) << 31)
#define TEX_DC_BIT (1ull << 50)
#define TLD4_AOFFI (1ull << 54)
#define TLD4_PTP (2ull << 54)
#define TLD4_COMP(c) ((uint64_t)(c) << 56)
#define TXD_OFFSET_BIT (1ull << 35)
#define TEX_OFFSET_BIT (1ull << 54)
#define TEX_LZ (1ull << 55)
#define TEX_LL (3ull << 55)
#define TXQ_DIMENSION (1ull << 22)
static uint64_t TEX_OP(uint64_t top, uint64_t fields, uint32_t d, uint32_t a, uint32_t b) {
  return op_top(top) | GUARD | fields | rb(b) | ra(a) | rd(d);
}

static void vector_operands(const char *name, uint64_t op, const uint32_t *args, uint32_t count, const uint32_t want[4],
                            bool float_compare) {
  Builder b;
  operand_program(&b, op, args, count);
  finish(&b, name, float_compare);
  uint32_t out[4];
  CHECK(reference(out));
  for (uint32_t c = 0; c < 4u; c++) CHECK(out[c] == want[c]);
}

/* The alpha of the 2x2 texture's texels (0,0), (1,0), (0,1), (1,1) as a gather returns it. */
static uint32_t alpha_of(uint32_t texel) { return (uint32_t)f_bits((float)g_texels[4u * texel + 3u] / 255.0f); }
static void vector_gather(const char *name, uint64_t mode, float u, float v, uint32_t o0, uint32_t o1, const uint32_t texel[4]) {
  const uint32_t args[6] = {(uint32_t)f_bits(u), (uint32_t)f_bits(v), o0, o1, 0, 0};
  const uint32_t want[4] = {alpha_of(texel[0]), alpha_of(texel[1]), alpha_of(texel[2]), alpha_of(texel[3])};
  vector_operands(name, TEX_OP(0xc838, mode | TEX_2D | TEX_MASK(15) | TLD4_COMP(3), 0, 4, 6), args, 6u, want, true);
}

/* TLD4: a gather returns (i0,j1), (i1,j1), (i1,j0), (i0,j0). Its offset is
 * a signed byte per axis (TEX's are nibbles); PTP gives each result its
 * own, applied to (i0, j0), four (x, y) byte pairs in two registers. */
static void vector_gathers(void) {
  static const uint32_t plain[4] = {2, 3, 1, 0}, down[4] = {2, 3, 3, 2}, corner[4] = {3, 3, 3, 3}, first[4] = {0, 0, 0, 0};
  vector_gather("gather", 0, 0.5f, 0.5f, 0, 0, plain);
  vector_gather("gather_offset_y", TLD4_AOFFI, 0.5f, 0.5f, 0x0100u, 0, down); /* (0, 1), clamped at the edge */
  vector_gather("gather_offset_xy", TLD4_AOFFI, 0.5f, 0.5f, 0x0101u, 0, corner);
  vector_gather("gather_offset_negative", TLD4_AOFFI, 0.5f, 0.5f, 0xffffu, 0, first);
  vector_gather("gather_offset_far", TLD4_AOFFI, -4.0f, 0.5f, 0x0009u, 0, plain); /* texels -9, -8, moved by 9 */
  static const uint32_t each[4] = {1, 2, 3, 0}, back[4] = {0, 2, 1, 3};
  vector_gather("gather_offsets", TLD4_PTP, 0.5f, 0.5f, 0x01000001u, 0x00000101u, each); /* (1,0) (0,1); (1,1) (0,0) */
  /* From (i0, j0) = (1, 1): (-1,-1) (-1,0); (0,-1) (0,0). */
  vector_gather("gather_offsets_negative", TLD4_PTP, 1.0f, 1.0f, 0x00ffffffu, 0x0000ff00u, back);
}

static void level_image(bool on) {
  for (uint32_t i = 0; i < sizeof(g_texels4); i++) g_texels4[i] = (uint8_t)(i * 29u + 7u);
  const uint32_t size = on ? LEVEL_TEX : TEX_W;
  g_image.width = g_image.height = size;
  g_image.row_bytes = size * 4u;
  g_image.layer_bytes = size * size * 4u;
  g_image.texels = on ? g_texels4 : g_texels;
  g_image.header.levels = on ? 2u : 1u;
}

/* TXD: the coordinates first, then the array index and the offset in one
 * register; (d/dx, d/dy) per axis in Rb. */
static void vector_gradients(void) {
  uint32_t want[4];
  for (uint32_t c = 0; c < 4u; c++) want[c] = (uint32_t)f_bits((float)g_texels[4u + c] / 255.0f); /* texel (1, 0) */
  const uint32_t quarter = (uint32_t)f_bits(0.25f);
  const uint32_t offset[7] = {quarter, quarter, 1u << 16, 0, 0, 0, 0}; /* layer 0, offset (1, 0) */
  vector_operands("txd_array_offset", TEX_OP(0xde38, TEX_2D | TEX_ARRAY_BIT | TXD_OFFSET_BIT | TEX_MASK(15), 0, 4, 7), offset, 7u,
                  want, true);
  /* A step of (1.2, 1.2) texels a pixel in x is 2^0.76: level 1. Read as
   * (dx.x, dx.y, dy.x, dy.y) it would be 2^0.26: level 0. */
  const uint32_t step = (uint32_t)f_bits(0.6f);
  const uint32_t grad[6] = {(uint32_t)f_bits(0.3f), step, step, 0, step, 0};
  Builder b;
  operand_program(&b, TEX_OP(0xde38, TEX_2D | TEX_MASK(15), 0, 4, 6), grad, 6u);
  finish_level(&b, "txd_level", true);
  CHECK(strstr(g_text, "fn t0_glod(") != NULL && strstr(g_text, "dpdx") == NULL);
  /* The only sample of a cube, at the edge of +x and +z (as cube_edge). */
  const uint32_t one = (uint32_t)f_bits(1.0f);
  const uint32_t edge[9] = {one, 0, one, 0, 0, 0, 0, 0, 0};
  operand_program(&b, TEX_OP(0xde38, TEX_CUBE | TEX_MASK(15), 0, 4, 7), edge, 9u);
  cube_image(1u, true);
  finish_cube(&b, "txd_cube_edge_hw", false, 75.0f);
  cube_image(1u, false);
  finish_cube(&b, "txd_cube_edge", false, 30.0f);
  cube_image(0, false);
}

/* What else a hardware cube map takes: the layer of an array of them, a
 * level, a query. */
static void vector_cube_operands(void) {
  const uint32_t one = (uint32_t)f_bits(1.0f), minus = (uint32_t)f_bits(-1.0f);
  Builder b;
  /* The second cube map at the edge of its +x and +z. */
  const uint32_t layer[4] = {1, one, 0, one};
  operand_program(&b, TEX_OP(0xc038, TEX_CUBE | TEX_ARRAY_BIT | TEX_LZ | TEX_MASK(15), 0, 4, (uint32_t)RZ), layer, 4u);
  cube_image(CUBE_COUNT, true);
  finish_cube(&b, "cube_array_edge_hw", true, 65.0f);
  /* Level 1 (one texel a face) in the middle of -x. */
  const uint32_t level[4] = {minus, 0, 0, one};
  operand_program(&b, TEXS(0, 2, 4, 6, 13, 4, 0), level, 4u);
  cube_image(1u, true);
  g_mip_texel = 1u;
  g_mip_vector = true;
  finish_cube(&b, "cube_level_hw", false, ANY_COLOUR);
  g_mip_vector = false;
  g_mip_texel = 0;
  CHECK(strstr(g_text, "t0_sample(tc, tl, 0.0, false, vec2<i32>(0), F(r7))") != NULL);
  /* A query counts faces. */
  for (uint32_t cubes = 1; cubes <= CUBE_COUNT; cubes++) {
    const uint32_t zero = 0;
    operand_program(&b, TEX_OP(0xdf48, TXQ_DIMENSION | TEX_MASK(15), 0, (uint32_t)RZ, 0), &zero, 1u);
    cube_image(cubes, true);
    finish_cube(&b, cubes > 1u ? "txq_cube_array_hw" : "txq_cube_hw", cubes > 1u, NO_COLOUR);
    uint32_t out[4];
    CHECK(reference(out) && out[0] == TEX_W && out[1] == TEX_H && out[2] == CUBE_FACES * cubes && out[3] == 1u);
  }
  cube_image(0, false);
}

/* Which instructions a hardware cube map takes, and that the translator
 * refuses the others rather than write WGSL that does not compile. */
static void cube_uses(void) {
  const struct { uint64_t op; Wgsl_Cube_Use use; } forms[] = {
      {TEXS(0, 2, 4, 6, 12, 4, 0), WGSL_CUBE_ONE},
      {TEXS(0, 2, 4, 6, 13, 4, 0), WGSL_CUBE_ONE},
      {TEXS(0, 2, 4, 6, 1, 4, 0), WGSL_CUBE_NONE},  /* 2D */
      {TEXS(0, 2, 4, 6, 10, 4, 0), WGSL_CUBE_NONE}, /* 3D */
      {TEX_OP(0xc038, TEX_CUBE | TEX_MASK(15), 0, 4, 8), WGSL_CUBE_ONE},
      {TEX_OP(0xc038, TEX_CUBE | TEX_ARRAY_BIT | TEX_LL | TEX_MASK(15), 0, 4, 8), WGSL_CUBE_ARRAY},
      {TEX_OP(0xc038, TEX_CUBE | TEX_DC_BIT | TEX_MASK(15), 0, 4, 8), WGSL_CUBE_NONE},
      {TEX_OP(0xc038, TEX_CUBE | TEX_OFFSET_BIT | TEX_MASK(15), 0, 4, 8), WGSL_CUBE_NONE},
      {TEX_OP(0xc038, TEX_2D | TEX_MASK(15), 0, 4, 8), WGSL_CUBE_NONE},
      {TEX_OP(0xde38, TEX_CUBE | TEX_MASK(15), 0, 4, 10), WGSL_CUBE_ONE},
      {TEX_OP(0xde38, TEX_CUBE | TXD_OFFSET_BIT | TEX_MASK(15), 0, 4, 10), WGSL_CUBE_NONE},
      {TEX_OP(0xde78, TEX_CUBE | TEX_MASK(15), 0, 4, 10), WGSL_CUBE_ONE}, /* TXD.B */
      {TEX_OP(0xdf58, TEX_CUBE | TEX_MASK(3), 0, 4, 6), WGSL_CUBE_ONE},   /* TMML */
      {TEX_OP(0xdf48, TXQ_DIMENSION | TEX_MASK(15), 0, 4, 0), WGSL_CUBE_ANY},
      {TEX_OP(0xc838, TEX_CUBE | TEX_MASK(15), 0, 4, 6), WGSL_CUBE_NONE}, /* TLD4 */
      {TLD(0, 4, 6, 2, false, false, 0), WGSL_CUBE_NONE},
  };
  for (uint32_t i = 0; i < sizeof(forms) / sizeof(forms[0]); i++) {
    Builder b;
    begin(&b);
    emit(&b, forms[i].op);
    emit(&b, EXIT());
    sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
    const Wgsl_Cube_Use use = wgsl_cube_use(&g_prog.insns[1]);
    if (use != forms[i].use) fprintf(stderr, "[wgsl_test] form %u: cube use %u, not %u\n", i, use, forms[i].use);
    CHECK(use == forms[i].use);
    Wgsl_Program_Desc desc;
    wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
    desc.planar_mask = desc.hw_sample_mask = 1u;
    const uint64_t flat = wgsl_desc_hash(&desc, &g_prog);
    desc.hw_cube_mask = 1u;
    const uint64_t cube = wgsl_desc_hash(&desc, &g_prog);
    desc.cube_array_mask = use == WGSL_CUBE_ARRAY ? 1u : 0u;
    CHECK(flat != cube && (use != WGSL_CUBE_ARRAY || wgsl_desc_hash(&desc, &g_prog) != cube));
    const Wgsl_Result r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
    CHECK(r.ok == (use != WGSL_CUBE_NONE));
    CHECK(r.ok || strstr(r.reason, "of a hardware cube map") != NULL);
    /* No tap of the shader's own, whose functions texture_cube lacks. */
    CHECK(!r.ok || (strstr(g_text, "textureLoad(") == NULL && strstr(g_text, "texture_2d_array") == NULL));
    if (use != WGSL_CUBE_ARRAY) continue;
    desc.cube_array_mask = 0;
    CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  }
}

/* TEX with an offset at level 1: one texel of that level, from its texel
 * (0, 0) to (1, 1) - half a texel short of it as two of level 0's. */
static void vector_level_offset(const char *name, bool hw) {
  const uint32_t quarter = (uint32_t)f_bits(0.25f);
  const uint32_t args[4] = {quarter, quarter, (uint32_t)f_bits(1.0f), aoffi(1, 1, 0)};
  Builder b;
  operand_program(&b, TEX_OP(0xc038, TEX_2D | TEX_LL | TEX_OFFSET_BIT | TEX_MASK(15), 0, 4, 6), args, 4u);
  level_image(true);
  g_mip_texel = LEVEL1_TEX + 1u;
  if (hw) g_hw_sample_mask = 1u;
  finish_level(&b, name, true);
  level_image(false);
  CHECK((strstr(g_text, "textureDimensions(T0, u32(floor(lf + 0.5)))") != NULL) == hw);
}

/* TXQ of level 1, and TMML: a coordinate moving a whole texture (4 texels)
 * a pixel is level 2.0, clamped to the sampler's and the texture's 1.0,
 * both in 1/256ths. The reference has no derivatives and answers 0. */
static void vector_queries(void) {
  level_image(true);
  static const uint32_t dims[4] = {2, 2, 1, 2};
  const uint32_t one = 1;
  Builder b;
  operand_program(&b, TEX_OP(0xdf48, TXQ_DIMENSION | TEX_MASK(15), 0, 4, 0), &one, 1u);
  g_level_want = dims;
  finish_level(&b, "txq_level", false);
  uint32_t out[4];
  CHECK(reference(out));
  for (uint32_t c = 0; c < 4u; c++) CHECK(out[c] == dims[c]);
  static const uint32_t levels[4] = {512, 256, 0, 0};
  begin(&b);
  put_varying(0, 0.0f, 0.0f, 0.0f, 0.0f);
  emit(&b, IPA(3, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(4, SM_ATTR_POSITION, 0, (uint32_t)RZ));
  emit(&b, MOV32I(5, (uint32_t)f_bits(0.5f)));
  emit(&b, MOV32I(3, 0));
  emit(&b, TEX_OP(0xdf58, TEX_2D | TEX_MASK(3), 0, 4, (uint32_t)RZ));
  emit(&b, EXIT());
  g_level_want = levels;
  finish_level(&b, "tmml", false);
  CHECK(strstr(g_text, "t0_lod(vec3<f32>(F(r4), F(r5), F(0u)), 0.0)") != NULL);
  CHECK(reference(out));
  for (uint32_t c = 0; c < 4u; c++) CHECK(out[c] == 0u);
  level_image(false);
}

/* Translates one instruction as a pixel program; `hw`: hardware sampled. */
static const char *translate_op(uint64_t op, bool hw, bool folded) {
  Builder b;
  begin(&b);
  emit(&b, op);
  emit(&b, EXIT());
  sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.hw_sample_mask = hw ? 1u : 0u;
  desc.planar_mask = 1u;
  desc.folded_mask = folded ? 1u : 0u;
  const Wgsl_Result r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok);
  return strstr(g_text, "@fragment");
}

/* Register numbers and helpers of the forms the vectors cannot run. */
static void texture_forms(void) {
  /* PTP with a depth reference: it follows both offset registers. */
  const char *fs = translate_op(TEX_OP(0xc838, TLD4_PTP | TEX_2D | TEX_DC_BIT | TEX_MASK(15), 0, 4, 6), false, false);
  CHECK(strstr(fs, "t0_gathero(vec3<f32>(F(r4), F(r5), F(0u)), f32(0u), 0u, F(r8), true, r6, r7)") != NULL);
  /* The bindless forms: the handle first in Rb (r6), in Ra (r4) for TXD and TXQ. */
  fs = translate_op(TEX_OP(0xdef8, (1ull << 36) | (2ull << 38) | TEX_2D | TEX_DC_BIT | TEX_MASK(15), 0, 4, 6), false, false);
  CHECK(g_prog.insns[1].op == SM_OP_TLD4_B && g_prog.uses_bindless_textures);
  CHECK(strstr(fs, "t0_gather(vec3<f32>(F(r4), F(r5), F(0u)), f32(0u), 2u, F(r8), true, vec2<i32>(i32(r7 << 24u)") != NULL);
  fs = translate_op(TEX_OP(0xdd38, (1ull << 55) | (1ull << 35) | TEX_2D | TEX_MASK(15), 0, 4, 6), false, false);
  CHECK(g_prog.insns[1].op == SM_OP_TLD_B);
  CHECK(strstr(fs, "t0_fetchl(i32(r4) + (i32(r8 << 28u) >> 28u), i32(r5) + (i32(r8 << 24u) >> 28u), ") != NULL &&
        strstr(fs, "clamp(i32(r7), 0") != NULL);
  fs = translate_op(TEX_OP(0xde78, TEX_ARRAY_BIT | TEX_2D | TEX_MASK(15), 0, 4, 10), false, false);
  CHECK(g_prog.insns[1].op == SM_OP_TXD_B);
  CHECK(strstr(fs, "vec3<f32>(F(r5), F(r6), F(0u)); let tl = f32(r7 & 0xffffu); ") != NULL);
  CHECK(strstr(fs, "gx = vec3<f32>(F(r10), F(r12), F(0u)); let gy = vec3<f32>(F(r11), F(r13), F(0u)); ") != NULL);
  fs = translate_op(TEX_OP(0xdf50, TXQ_DIMENSION | TEX_MASK(15), 0, 4, 0), false, false);
  CHECK(g_prog.insns[1].op == SM_OP_TXQ_B && strstr(fs, "t0_dimsl(r5)") != NULL);
  fs = translate_op(TEX_OP(0xdf60, TEX_2D | TEX_MASK(3), 0, 4, 6), false, false);
  CHECK(g_prog.insns[1].op == SM_OP_TMML_B && g_prog.uses_bindless_textures && strstr(fs, "t0_lod(vec3<f32>(F(r4), ") != NULL);
  /* Predicated, TMML has no derivatives: 0. */
  fs = translate_op(TEX_OP(0xdf58, TEX_2D | TEX_MASK(3), 0, 4, 6) & ~(0xfull << 16), false, false);
  CHECK(strstr(fs, "let tx = vec4<u32>(0u); ") != NULL && strstr(g_text, "var T0:") == NULL);
  /* TXD of a cube: its gradients; of a 3D texture (one level): none. */
  fs = translate_op(TEX_OP(0xde38, TEX_CUBE | TEX_MASK(15), 0, 4, 10), true, false);
  CHECK(strstr(fs, "gy = vec3<f32>(F(r11), F(r13), F(r15)); ") != NULL && strstr(fs, "t0_glod(tc, gx, gy)") != NULL);
  (void)translate_op(TEX_OP(0xde78, TEX_CUBE | TEX_MASK(15), 0, 4, 10), false, false);
  CHECK(g_prog.insns[1].op == SM_OP_TXD_B);
  fs = translate_op(TEX_OP(0xde38, TEX_3D | TEX_MASK(15), 0, 4, 10), true, false);
  CHECK(strstr(fs, "vec2<i32>(0), 0.0); ") != NULL && strstr(g_text, "glod") == NULL);
  /* Text programs already have: level 0 of a query, an offset at level 0. */
  fs = translate_op(TEX_OP(0xdf48, TXQ_DIMENSION | TEX_MASK(15), 0, (uint32_t)RZ, 0), false, false);
  CHECK(strstr(fs, "t0_dims()") != NULL && strstr(g_text, "dimsl") == NULL);
  (void)translate_op(TEX_OP(0xc038, TEX_2D | TEX_LZ | TEX_OFFSET_BIT | TEX_MASK(15), 0, 4, 6), true, false);
  CHECK(strstr(g_text, "let uv = (q0.xy + vec2<f32>(off)) / vec2<f32>(textureDimensions(T0));") != NULL);
  /* ... at an automatic level: the depth-comparing form scales it too. */
  (void)translate_op(TEX_OP(0xc038, TEX_2D | TEX_OFFSET_BIT | TEX_DC_BIT | TEX_MASK(15), 0, 4, 6), true, false);
  CHECK(strstr(g_text, "vec2<f32>(off) * dt / vec2<f32>(textureDimensions(T0, lv))") != NULL);
  /* A wide buffer: rows of WGSL_BUFFER_ROW texels. */
  fs = translate_op(TLD(0, 4, 6, 1, false, false, 0), false, true);
  CHECK(strstr(fs, "t0_fetch(i32(r4), i32(0u), ") != NULL);
  CHECK(strstr(g_text, "textureLoad(T0, vec2<i32>(x & 8191, x >> 13u), ") != NULL);
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  const uint64_t key = wgsl_desc_hash(&desc, &g_prog);
  desc.folded_mask = 1u;
  CHECK(key != wgsl_desc_hash(&desc, &g_prog));
}

/* SHFL with lane operands in registers, for the one lane the reference
 * runs (quad lane 0): IDX 0 and BFLY 0 read the lane itself, UP 1 is out
 * of range (own value, predicate false). */
static void vector_shfl(void) {
  Builder b;
  begin(&b);
  emit(&b, MOV32I(4, 0));            /* lane operand 0 */
  emit(&b, MOV32I(5, 0x12345678u));  /* the value (not a float: exactness) */
  emit(&b, MOV32I(6, 0x1f));         /* c: no segment, clamp 31 */
  emit(&b, MOV32I(7, 1));            /* lane operand 1 */
  emit(&b, SHFL_RR(0, 5, 4, 6, 0, 0));     /* IDX: p0 = true */
  emit(&b, SHFL_RR(1, 5, 4, 6, 3, 1));     /* BFLY 0: p1 = true */
  emit(&b, SHFL_RR(2, 5, 7, 6, 1, 2));     /* UP 1: lane -1, p2 = false */
  emit(&b, SEL_R(3, 7, 4, 2));             /* r3 = p2 ? 1 : 0 */
  emit(&b, EXIT());
  finish(&b, "shfl", false);
}

/* KIL before a sample at the automatic level: the lane goes on as a helper
 * (nothing leaves the program at the KIL) and the pixel is discarded at the
 * end; a pixel that is not killed is as ever. */
static void vector_kill_helper(bool killed, const char *name) {
  Builder b;
  begin(&b);
  put_varying(0, 0.3f, 0.6f, 0.0f, 0.0f);
  put_varying(1, killed ? 1.0f : -1.0f, 0.0f, 0.0f, 0.0f);
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(6, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, IPA(7, SM_ATTR_GENERIC + 16u, 0, (uint32_t)RZ));
  emit(&b, FSETP_R(0, 7, RZ, 4)); /* p0 = the second varying > 0 */
  emit(&b, KIL_P(0));
  emit(&b, TEXS(0, 2, 4, 6, 1, 4, 0));
  emit(&b, EXIT());
  finish(&b, name, true);
  const char *mark = strstr(g_text, "kd = true;"), *discard = strstr(g_text, "if (kd) { discard; }");
  CHECK(mark && discard && strstr(mark, "t0_lod(") && strstr(mark, "t0_lod(") < discard);
  CHECK(strncmp(mark, "kd = true; }", 12) == 0); /* no break beside it */
}

static void vector_kill(void) {
  Builder b;
  begin(&b);
  put_varying(0, 1.0f, 0.0f, 0.0f, 0.0f);
  emit(&b, IPA(4, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, IPA(5, SM_ATTR_GENERIC + 4u, 0, (uint32_t)RZ));
  emit(&b, FSETP_R(0, 4, 5, 4));      /* p0 = 1 > 0 */
  emit(&b, KIL_P(0));
  emit(&b, MOV32I(0, 1));
  emit(&b, EXIT());
  finish(&b, "kill", false);
}

static void vector_ldc(void) {
  Builder b;
  begin(&b);
  for (uint32_t i = 0; i < CB_WORDS; i++) g_cb[i] = 0x1000u + i;
  emit(&b, MOV32I(4, 8));
  emit(&b, LDC(0, 4, CB_SLOT, 4));    /* c[3][12] */
  emit(&b, LDC(1, (uint32_t)RZ, CB_SLOT, 60)); /* last word */
  emit(&b, LDC(2, (uint32_t)RZ, CB_SLOT, 64)); /* out of range: 0 */
  emit(&b, MOV32I(3, 7));
  emit(&b, EXIT());
  finish(&b, "ldc", false);
}

/* BRX to a bundle start: jump tables hold the scheduling word's address
 * (TOTK's subtitle vertex program), and the bundle's first instruction
 * runs next - the WGSL used to fault there (2026-11-11). */
static void vector_brx_bundle(void) {
  Builder b;
  begin(&b);
  emit(&b, MOV32I(1, 0x44));
  emit(&b, MOV32I(2, 0x55));
  emit(&b, MOV32I(3, 7));
  const uint32_t mov = next_index(&b);
  emit(&b, MOV32I(4, 0)); /* patched: the target's offset */
  const uint32_t brx = next_index(&b);
  emit(&b, BRX(4, 0));
  do emit(&b, MOV32I(0, 0x11)); /* skipped */
  while (b.words % 4u != 0);
  const uint32_t bundle = b.words; /* the scheduling word emit writes next */
  emit(&b, MOV32I(0, 0x22));
  emit(&b, EXIT());
  const uint64_t w = MOV32I(4, (uint32_t)offset_to(brx, bundle));
  memcpy(b.bytes + SM_SPH_BYTES + 8u * mov, &w, 8);
  finish(&b, "brx_bundle", false);
  CHECK(g_thread.r[0][0] == 0x22u); /* the bundle's first instruction ran, the skipped MOV did not */
  /* Only bundle starts are blocks: word 2 runs on from word 1 (one case
   * per word made switches Apple's compiler took minutes over). */
  CHECK(strstr(g_text, "case 1u: {\n") != NULL);
  CHECK(strstr(g_text, "case 2u: {\n") == NULL);
}

/* A BRX past ~200 bundles still lands on its bundle (a nested dispatch
 * switch for such programs ran wrong on an M1's Metal, wgsl.c). */
#define BRX_MANY_SKIPPED 600u
static void vector_brx_nested(void) {
  Builder b;
  begin(&b);
  const uint32_t mov = next_index(&b);
  emit(&b, MOV32I(4, 0)); /* patched: the target's offset */
  const uint32_t brx = next_index(&b);
  emit(&b, BRX(4, 0));
  for (uint32_t i = 0; i < BRX_MANY_SKIPPED; i++) emit(&b, MOV32I(0, 0x11)); /* skipped */
  while (b.words % 4u != 0) emit(&b, MOV32I(0, 0x11));
  const uint32_t bundle = b.words;
  emit(&b, MOV32I(0, 0x33));
  emit(&b, EXIT());
  const uint64_t w = MOV32I(4, (uint32_t)offset_to(brx, bundle));
  memcpy(b.bytes + SM_SPH_BYTES + 8u * mov, &w, 8);
  finish(&b, "brx_nested", false);
  CHECK(g_thread.r[0][0] == 0x33u);
}

/* A switch as NVN compiles it (Pokemon Scarlet's lighting pass): the case
 * index - 2, clamped to [0, 2] (IMNMX.U32), times 4, the offset from a jump
 * table in a constant buffer (LDC), BRX; each case SYNCs to the join. The
 * table read at draw time gives the targets, and the translation is an
 * if-chain in structured flow, not the dispatch loop (727 cases, ~280 ms a
 * frame on an M1). `select` 103 is clamped to the last case. */
#define BRX_TABLE_WORD 8u  /* g_cb words 8..10 */
#define BRX_TABLE_BIAS 64  /* the BRX's immediate: -64, so entries are offsets + 64 */
static void vector_brx_table(uint32_t select, uint32_t want_r0, uint32_t want_r3, const char *name) {
  Builder b;
  begin(&b);
  emit(&b, MOV32I(6, select));
  emit(&b, MOV32I(1, 0x44));
  emit(&b, MOV32I(2, 0x55));
  emit(&b, MOV32I(3, 7));
  const uint32_t ssy = next_index(&b);
  emit(&b, SSY(0)); /* patched: the join */
  emit(&b, IADD32I(5, 6, 0xfffffffeu));
  emit(&b, IMNMX_MIN_I(5, 5, 2));
  emit(&b, SHL_I(5, 5, 2));
  emit(&b, LDC(5, 5, CB_SLOT, 4u * BRX_TABLE_WORD));
  const uint32_t brx = next_index(&b);
  emit(&b, BRX(5, -BRX_TABLE_BIAS));
  uint32_t cases[3];
  for (uint32_t k = 0; k < 3u; k++) {
    while (b.words % 4u != 0) emit(&b, MOV32I(0, 0x11)); /* not run */
    cases[k] = b.words; /* a bundle start, as the tables hold */
    emit(&b, MOV32I(0, 0x10u * (k + 1u)));
    if (k == 1u) emit(&b, MOV32I(3, 9));
    emit(&b, SYNC());
  }
  const uint32_t join = next_index(&b);
  emit(&b, IADD32I(2, 2, 1));
  emit(&b, EXIT());
  const uint64_t w = SSY(offset_to(ssy, join));
  memcpy(b.bytes + SM_SPH_BYTES + 8u * ssy, &w, 8);
  for (uint32_t k = 0; k < 3u; k++) g_cb[BRX_TABLE_WORD + k] = (uint32_t)(offset_to(brx, cases[k]) + BRX_TABLE_BIAS);
  finish(&b, name, false);
  CHECK(g_brx_known);
  CHECK(g_thread.r[0][0] == want_r0 && g_thread.r[2][0] == 0x56u && g_thread.r[3][0] == want_r3);
  CHECK(strstr(g_text, "switch (pc)") == NULL && strstr(g_text, "let bt") != NULL);
}

/* ---- structural ---------------------------------------------------- */

static void structural(void) {
  Builder b;
  /* Not a pixel program. */
  begin(&b);
  uint32_t sph0 = ((uint32_t)SM_STAGE_VERTEX << 10) | (3u << 5) | 1u;
  memcpy(b.bytes, &sph0, 4);
  emit(&b, EXIT());
  sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  CHECK(desc.stage == SM_STAGE_VERTEX);
  desc.stage = SM_STAGE_PIXEL; /* a vertex program translated as pixel: refused */
  Wgsl_Result r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(!r.ok && strstr(r.reason, "pixel") != NULL);
  /* As a vertex program it translates: a `vs` entry, attribute arrays, the
   * viewport epilogue, and no fragment stage or quad helpers. */
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok && strstr(g_text, "@vertex fn vs(vin: VIn) -> VOut") && strstr(g_text, "var aout: array<u32, 256>"));
  CHECK(strstr(g_text, "@fragment") == NULL && strstr(g_text, "dpdxFine") == NULL && strstr(g_text, "discard") == NULL);
  /* A varying's w the program never writes reads as 1, the hardware's
   * default (Pokemon Scarlet's sky divides by it). */
  desc.varying_count = 1;
  for (uint32_t c = 0; c < 4u; c++) desc.output_word[0][c] = (uint16_t)(SM_ATTR_GENERIC / 4u + c);
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  {
    char want[64];
    snprintf(want, sizeof(want), "aout[%uu] = 0x3f800000u;", SM_ATTR_GENERIC / 4u + 3u);
    CHECK(r.ok && strstr(g_text, want) != NULL);
  }
  /* Clip distances: planes 0 and 5 are the device's first two, else the first
   * two components of a varying after the last one. */
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  const uint64_t plain = wgsl_desc_hash(&desc, &g_prog);
  desc.clip_planes = 0x21u;
  CHECK(wgsl_desc_hash(&desc, &g_prog) != plain);
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok && !strncmp(g_text, "enable clip_distances;\n", 23) && strstr(g_text, "cd: array<f32, 2>"));
  CHECK(strstr(g_text, "o.cd[0] = F(aout[176u]);") && strstr(g_text, "o.cd[1] = F(aout[181u]);") && !strstr(g_text, "aout[177u]"));
  desc.clip_varyings = true;
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok && !strstr(g_text, "clip_distances") && strstr(g_text, "o.cd0[0] = F(aout[176u]);") &&
        strstr(g_text, "o.cd0[1] = F(aout[181u]);"));
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  /* Its position is invariant: a depth pre-pass and the colour pass testing
   * against it compute the same depth in different programs. */
  CHECK(strstr(g_text, "@invariant @builtin(position) pos: vec4<f32>") != NULL);
  /* A pulled record may make several instances: the program adds WebGPU's
   * instance_index to the record's instance id. The form with fetched
   * vertices has no instances of its own. */
  for (uint32_t c = 0; c < 6u; c++) {
    const bool pulled = (c & 1u) != 0, reads = c >= 2u, indexed = c >= 4u; /* indexed: a[R1 + ...] */
    Builder ib;
    begin(&ib);
    memcpy(ib.bytes, &sph0, 4);
    const uint64_t word = reads ? 0x2f8u : 0x2fcu; /* a[instance id] or a[vertex id] */
    emit(&ib, op_top(0xefd8) | GUARD | rd(0) | ((indexed ? 1ull : 0xffull) << 8) | (word << 20) | (0xffull << 39)); /* ALD R0 */
    emit(&ib, EXIT());
    sm_program_decode(ib.bytes, SM_SPH_BYTES + 8u * ib.words, 0, &g_prog);
    wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
    desc.vertex_pull = pulled;
    r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
    const bool counted = strstr(g_text, "@builtin(instance_index)") != NULL && strstr(g_text, "+ vin.ii") != NULL;
    CHECK(!pulled || desc.input_count == 0 || strstr(g_text, ", vid, vin.ii);") != NULL);
    CHECK(r.ok && strstr(g_text, reads ? "= iid;" : "= vid;") != NULL && counted == pulled);
  }
  /* A vertex program reading its lane id (S2R SR_LANEID: TOTK's outdoor
   * vertex programs) sees lane 0 of a one-lane warp - `ql` is declared. */
  begin(&b);
  memcpy(b.bytes, &sph0, 4);
  emit(&b, op_top(0xf0c8) | GUARD | rd(0)); /* S2R R0, SR_LANEID */
  emit(&b, EXIT());
  sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok && strstr(g_text, "let ql = 0u;") != NULL && strstr(g_text, "r0 = ql;") != NULL);
  /* A pixel program writing depth with no depth target bound: the depth
   * output is dropped (WebGPU refuses a pipeline writing frag_depth without
   * a depth attachment), and only then does its cache key change. */
  begin(&b);
  b.bytes[0x4c] |= 2u; /* omap: depth */
  emit(&b, MOV32I(0, 1));
  emit(&b, EXIT());
  sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
  CHECK(g_prog.header.omap_depth);
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  const uint64_t with_depth = wgsl_desc_hash(&desc, &g_prog);
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok && strstr(g_text, "@builtin(frag_depth)") != NULL && strstr(g_text, "fo.depth") != NULL);
  desc.drop_depth = true;
  CHECK(with_depth != wgsl_desc_hash(&desc, &g_prog));
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok && strstr(g_text, "frag_depth") == NULL && strstr(g_text, "fo.depth") == NULL &&
        strstr(g_text, "fo.c0") != NULL);
  /* A fixed-point target kept as floats: its colour is clamped, the other's
   * is not, and only then does the cache key change. */
  begin(&b);
  b.bytes[0x48] = 0x0f; /* RT0 rgba */
  emit(&b, EXIT());
  sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.target_count = 2u;
  const uint64_t unclamped = wgsl_desc_hash(&desc, &g_prog);
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok && strstr(g_text, "fo.c0 = bitcast<vec4<f32>>(vec4<u32>(r0, r1, r2, r3));") != NULL);
  desc.target_unorm_mask = 1u;
  const uint64_t unorm = wgsl_desc_hash(&desc, &g_prog);
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok && unorm != unclamped &&
        strstr(g_text, "fo.c0 = bitcast<vec4<f32>>(vec4<u32>(U(sat(F(r0))), U(sat(F(r1))), U(sat(F(r2))), U(sat(F(r3)))));") != NULL);
  desc.target_unorm_mask = 0;
  desc.target_snorm_mask = 2u;
  CHECK(wgsl_desc_hash(&desc, &g_prog) != unclamped && wgsl_desc_hash(&desc, &g_prog) != unorm);
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok && strstr(g_text, "fo.c0 = bitcast<vec4<f32>>(vec4<u32>(r0, ") != NULL &&
        strstr(g_text, "fo.c1 = bitcast<vec4<f32>>(vec4<u32>(U(select(clamp(F(r0), -1.0, 1.0), 0.0, isnan_(F(r0)))), ") != NULL);
  /* More texture instructions than bindings: the first WGSL_MAX_TEXTURES
   * get one each, the rest none - from the per-program defaults too. */
  begin(&b);
  for (uint32_t i = 0; i < WGSL_MAX_TEXTURES + 4u; i++) emit(&b, TEXS(0, 2, 4, 5, 1, 4, i));
  emit(&b, EXIT());
  sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  CHECK(g_prog.texture_pc_count == WGSL_MAX_TEXTURES + 4u && desc.texture_count == WGSL_MAX_TEXTURES);
  CHECK(desc.binding_of[g_prog.texture_pcs[WGSL_MAX_TEXTURES]] == WGSL_NO_BINDING);
  check_desc_from(&desc);
  /* The first WGSL_BASE_TEXTURES bind as they always did; the rest after
   * every other binding, clear of the samplers. Their kinds are part of the
   * program's hash. */
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok && strstr(g_text, "@binding(16) var T15: ") && strstr(g_text, "@binding(54) var T16: ") &&
        strstr(g_text, "@binding(69) var T31: ") && !strstr(g_text, "var T32: "));
  const uint64_t floats = wgsl_desc_hash(&desc, &g_prog);
  desc.sample_type[WGSL_MAX_TEXTURES - 1u] = WGSL_SAMPLE_UINT;
  CHECK(wgsl_desc_hash(&desc, &g_prog) != floats);
  desc.sample_type[WGSL_MAX_TEXTURES - 1u] = WGSL_SAMPLE_FLOAT;
  /* Unsupported in a pixel program: reported, nothing emitted. */
  begin(&b);
  emit(&b, ALD(0, 0x80, 1));
  emit(&b, EXIT());
  sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(!r.ok && strstr(r.reason, "ALD") != NULL && g_text[0] == '\0');
  /* A buffer too small fails cleanly. */
  begin(&b);
  emit(&b, MOV32I(0, 1));
  emit(&b, EXIT());
  sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  static char small[6000];
  r = wgsl_translate(&g_prog, &desc, small, sizeof(small));
  CHECK(!r.ok && small[0] == '\0');
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok);
  /* The default descriptor: flat vectors 0 and 1, one target. */
  CHECK(desc.varying_count == 2 && desc.flat_mask == 3u && desc.varying_location[0] == 0 &&
        desc.varying_location[1] == 1 && desc.varying_location[2] == 0xff && desc.target_count == 1);
  {
    /* A pixel program reading more generic vectors than WGSL_BASE_VARYINGS:
     * the rest get no location (read 0) unless the device is wide. */
    enum { READ_VECTORS = 20 };
    Builder wide;
    begin(&wide);
    memset(wide.bytes + 0x18, 0x55, READ_VECTORS); /* vectors 0-19: constant x4 */
    emit(&wide, EXIT());
    static Sm_Program prog;
    sm_program_decode(wide.bytes, SM_SPH_BYTES + 8u * wide.words, 0, &prog);
    Wgsl_Program_Desc d;
    wgsl_default_desc(&prog, &d, WGSL_BASE_VARYINGS);
    CHECK(d.varying_count == WGSL_BASE_VARYINGS && d.varying_location[WGSL_BASE_VARYINGS] == 0xff);
    wgsl_default_desc(&prog, &d, WGSL_MAX_VARYINGS);
    CHECK(d.varying_count == READ_VECTORS && d.varying_location[READ_VECTORS - 1] == READ_VECTORS - 1);
    CHECK(wgsl_translate(&prog, &d, g_text, sizeof(g_text)).ok);
    CHECK(strstr(g_text, "@location(20) @interpolate(flat) v19: vec4<u32>") != NULL);
  }
  /* The cache key follows the descriptor. */
  const uint64_t h = wgsl_desc_hash(&desc, &g_prog);
  CHECK(h == wgsl_desc_hash(&desc, &g_prog));
  desc.target_int_mask = 1u;
  CHECK(h != wgsl_desc_hash(&desc, &g_prog));
  /* A compute translation declares its windows and workgroup: dispatches
   * of one program with two and three windows need two shaders (one
   * translated for three bound with two fails to make a pipeline). */
  desc.stage = SM_STAGE_COMPUTE;
  desc.window_count = 2u;
  const uint64_t two = wgsl_desc_hash(&desc, &g_prog);
  desc.window_count = 3u;
  CHECK(two != wgsl_desc_hash(&desc, &g_prog));
  desc.block[0] = 64u;
  const uint64_t wide = wgsl_desc_hash(&desc, &g_prog);
  desc.block[0] = 32u;
  CHECK(wide != wgsl_desc_hash(&desc, &g_prog));
}

/* The stream-output form (Wgsl_Program_Desc.stream_out): a compute program
 * over the pool it pulls its streams from, storing the words asked for. What
 * it computes is compared on WebGPU by tools/stream-out-vectors.mjs. */
static void stream_out_form(void) {
  Builder b;
  begin(&b);
  const uint32_t sph0 = ((uint32_t)SM_STAGE_VERTEX << 10) | (3u << 5) | 1u;
  memcpy(b.bytes, &sph0, 4);
  emit(&b, EXIT());
  sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.vertex_pull = true;
  const uint64_t drawn = wgsl_desc_hash(&desc, &g_prog);
  /* Words of the form say nothing while it is off: a draw's key stays the one the shader caches hold. */
  desc.so_comps[0] = 2u;
  desc.so_word[0] = SM_ATTR_GENERIC / 4u;
  desc.so_word[1] = SM_ATTR_GENERIC / 4u + 3u;
  CHECK(wgsl_desc_hash(&desc, &g_prog) == drawn);
  desc.stream_out = true;
  const uint64_t streamed = wgsl_desc_hash(&desc, &g_prog);
  CHECK(streamed != drawn);
  Wgsl_Result r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok && strstr(g_text, "fn cs(@builtin(global_invocation_id)") && strstr(g_text, "var<storage, read_write> R: array<u32>;"));
  CHECK(strstr(g_text, "@vertex") == NULL && strstr(g_text, "VOut") == NULL && strstr(g_text, "vin.") == NULL);
  char want[64];
  snprintf(want, sizeof(want), "R[i + 1u] = aout[%uu];", SM_ATTR_GENERIC / 4u + 3u);
  CHECK(strstr(g_text, want) != NULL && strstr(g_text, "R[i + 2u]") == NULL);
  snprintf(want, sizeof(want), "aout[%uu] = 0x3f800000u;", SM_ATTR_GENERIC / 4u + 3u);
  CHECK(strstr(g_text, want) != NULL); /* a w never written reads as 1 */
  /* Another word, or the words split over two buffers, is another shader. */
  desc.so_word[1]--;
  CHECK(wgsl_desc_hash(&desc, &g_prog) != streamed);
  desc.so_word[1]++;
  desc.so_comps[0] = desc.so_comps[1] = 1u;
  CHECK(wgsl_desc_hash(&desc, &g_prog) != streamed);
  /* Refused: no words, too many, streams that are not pulled, global memory. */
  desc.so_comps[0] = desc.so_comps[1] = 0;
  CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  desc.so_comps[0] = WGSL_SO_MAX_WORDS;
  desc.so_comps[1] = 1u;
  CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  desc.so_comps[0] = 2u;
  desc.so_comps[1] = 0;
  desc.vertex_pull = false;
  CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  begin(&b);
  memcpy(b.bytes, &sph0, 4);
  emit(&b, LDG_E32(4, 2));
  emit(&b, EXIT());
  sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.vertex_pull = desc.stream_out = true;
  desc.so_comps[0] = 1u;
  desc.so_word[0] = SM_ATTR_GENERIC / 4u;
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(!r.ok && strstr(r.reason, "global memory") != NULL);
}

/* Level selection (the WebGPU renderer's mip chains): TEXS 2D picks its
 * level from derivatives in uniform control flow, LZ takes level 0, LL
 * its register; a predicated sample has no derivatives (level 0). */
static void lod_selection(void) {
  Builder b;
  Wgsl_Program_Desc desc;
  begin(&b);
  emit(&b, TEXS(0, 2, 4, 5, 1, 4, 0));            /* 2D: automatic */
  emit(&b, TEXS(6, 8, 4, 5, 2, 4, 0));            /* 2D LZ */
  emit(&b, TEXS(10, 12, 4, 5, 3, 4, 0));          /* 2D LL: the level in the second operand pair */
  emit(&b, EXIT());
  sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  Wgsl_Result r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok);
  CHECK(strstr(g_text, "fn t0_lod(") != NULL);
  CHECK(strstr(g_text, "vec2<i32>(0), t0_lod(tc, tl)); ") != NULL);
  CHECK(strstr(g_text, "vec2<i32>(0), 0.0); ") != NULL);
  CHECK(strstr(g_text, "vec2<i32>(0), F(r") != NULL);
  /* Predicated: no derivatives. */
  begin(&b);
  emit(&b, TEXS(0, 2, 4, 5, 1, 4, 0) & ~(0xfull << 16)); /* @P0 */
  emit(&b, EXIT());
  sm_program_decode(b.bytes, SM_SPH_BYTES + 8u * b.words, 0, &g_prog);
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok);
  CHECK(strstr(g_text, "t0_lod(tc") == NULL && strstr(g_text, "vec2<i32>(0), 0.0); ") != NULL);
}

/* ---- vertex pulling: the WGSL decoder against raster3d's ------------ */

/* Every attribute format and number type (and the BGRA swap) on one
 * element of a 20-byte stride, at unaligned offsets; the expected words
 * come from raster3d_decode_attribute (the CPU path's decoder).
 * tools/vertex-pull-vectors.mjs runs wgsl_vertex_pull_source on WebGPU. */
#define VP_STRIDE 20u
#define VP_ELEMENTS 2u
static uint32_t vp_rand(uint32_t *state) {
  *state = *state * 1664525u + 1013904223u;
  return *state >> 8;
}
static uint16_t vp_half(uint32_t *state) { /* finite: exponent below 31 */
  return (uint16_t)((vp_rand(state) & 0x83ffu) | ((vp_rand(state) % 31u) << 10));
}
static void vertex_pull_vectors(void) {
  static const uint32_t sizes[] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x0A, 0x0F, 0x12, 0x13, 0x18, 0x1B, 0x1D,
                                   0x2F, 0x30, 0x31, 0x32, 0x33, 0x34};
  const uint32_t n_sizes = sizeof(sizes) / sizeof(sizes[0]);
  enum { TYPES = 7, CASES_MAX = 18 * 7 * 2 + 2 + 5 };
  static uint32_t words[WGSL_VSI_WORDS * CASES_MAX + (CASES_MAX * VP_STRIDE * VP_ELEMENTS) / 4u + 16u];
  static uint32_t expected[CASES_MAX][4];
  static uint32_t vid[CASES_MAX], ulps[CASES_MAX], instance[CASES_MAX];
  uint32_t cases = 0, state = 12345u;
  const uint32_t blob_word = WGSL_VSI_WORDS * CASES_MAX;
  uint8_t *blob = (uint8_t *)(words + blob_word);
  for (uint32_t si = 0; si < n_sizes; si++) {
    for (uint32_t type = 1; type <= TYPES; type++) {
      for (uint32_t swap = 0; swap < 2u; swap++) {
        const uint32_t c = cases++;
        const uint32_t offset = c % 4u;           /* the attribute's offset in its element */
        uint8_t *element = blob + c * VP_STRIDE * VP_ELEMENTS;
        for (uint32_t i = 0; i < VP_STRIDE * VP_ELEMENTS; i++) element[i] = (uint8_t)vp_rand(&state);
        uint8_t *raw = element + VP_STRIDE + offset; /* element 1 */
        if (type == 7u) { /* floats: finite values only (NaN payloads are not compared) */
          for (uint32_t k = 0; k < 8u; k++) {
            const uint16_t h = vp_half(&state);
            memcpy(raw + 2u * k, &h, 2);
          }
          if (sizes[si] == 0x01 || sizes[si] == 0x02 || sizes[si] == 0x04 || sizes[si] == 0x12) {
            for (uint32_t k = 0; k < 4u; k++) {
              const float f = (float)(int32_t)(vp_rand(&state) % 2001u) / 7.0f - 140.0f;
              memcpy(raw + 4u * k, &f, 4);
            }
          }
        }
        const uint32_t a = (swap << 31) | (type << 27) | (sizes[si] << 21) | (offset << 7);
        uint32_t *d = words + WGSL_VSI_WORDS * c;
        d[0] = (uint32_t)(blob_word * 4u + c * VP_STRIDE * VP_ELEMENTS);
        d[1] = VP_STRIDE | WGSL_VSI_ACTIVE;
        d[2] = a;
        d[3] = 7u; /* the first element's id: vertex 8 is element 1 */
        vid[c] = 8u;
        uint8_t padded[RASTER_ATTRIBUTE_BYTES];
        memcpy(padded, raw, sizeof(padded));
        raster3d_decode_attribute(a, padded, expected[c]);
        /* WGSL's f32 division need not round correctly (2.5 ULP). */
        ulps[c] = (type == 1u || type == 2u) ? 3u : 0u;
      }
    }
  }
  /* Instanced (element 0 whatever the id) and inactive (the defaults). */
  {
    const uint32_t c = cases++;
    uint32_t *d = words + WGSL_VSI_WORDS * c;
    uint8_t *element = blob + c * VP_STRIDE * VP_ELEMENTS;
    const float v[4] = {1.5f, -2.0f, 3.25f, 4.0f};
    memcpy(element, v, sizeof(v));
    d[0] = (uint32_t)(blob_word * 4u + c * VP_STRIDE * VP_ELEMENTS);
    d[1] = VP_STRIDE | WGSL_VSI_ACTIVE | WGSL_VSI_INSTANCED;
    d[2] = (7u << 27) | (0x01u << 21);
    d[3] = 0;
    vid[c] = 1234u;
    raster3d_decode_attribute(d[2], element, expected[c]);
    ulps[c] = 0;
    const uint32_t i = cases++;
    uint32_t *e = words + WGSL_VSI_WORDS * i;
    e[0] = 0;
    e[1] = 0; /* not active */
    e[2] = (4u << 27) | (0x0Au << 21);
    e[3] = 0;
    vid[i] = 0;
    expected[i][0] = expected[i][1] = expected[i][2] = 0;
    expected[i][3] = 1u; /* integer default w */
    ulps[i] = 0;
  }
  /* A record of several instances: instance i reads element (phase + i) / divisor. */
  static const struct { uint32_t phase, divisor, instance, element; } steps[] = {
      {0, 1, 0, 0}, {0, 1, 1, 1}, {1, 2, 0, 0}, {1, 2, 1, 1}, {0, 3, 2, 0}};
  for (uint32_t s = 0; s < sizeof(steps) / sizeof(steps[0]); s++) {
    const uint32_t c = cases++;
    uint32_t *d = words + WGSL_VSI_WORDS * c;
    uint8_t *elements = blob + c * VP_STRIDE * VP_ELEMENTS;
    for (uint32_t e = 0; e < VP_ELEMENTS; e++) {
      const float v[4] = {(float)(s + 1u), (float)e, -2.0f, 1.0f};
      memcpy(elements + VP_STRIDE * e, v, sizeof(v));
    }
    d[0] = (uint32_t)(blob_word * 4u + c * VP_STRIDE * VP_ELEMENTS);
    d[1] = VP_STRIDE | WGSL_VSI_ACTIVE | WGSL_VSI_INSTANCED;
    d[2] = (7u << 27) | (0x01u << 21);
    d[3] = (steps[s].phase << WGSL_VSI_PHASE_SHIFT) | steps[s].divisor;
    vid[c] = 99u;
    instance[c] = steps[s].instance;
    raster3d_decode_attribute(d[2], elements + VP_STRIDE * steps[s].element, expected[c]);
    ulps[c] = 0;
  }
  g_vectors++;
  if (!g_dir) return;
  char path[1024];
  snprintf(path, sizeof(path), "%s/vertex_pull.json", g_dir);
  FILE *f = fopen(path, "w");
  CHECK(f != NULL);
  const uint32_t word_count = blob_word + (cases * VP_STRIDE * VP_ELEMENTS + 3u) / 4u + 4u;
  fprintf(f, "{\"words\":[");
  for (uint32_t i = 0; i < word_count; i++) fprintf(f, "%s%u", i ? "," : "", words[i]);
  fprintf(f, "],\"cases\":[");
  for (uint32_t c = 0; c < cases; c++)
    fprintf(f, "%s[%u,%u,%u,%u,%u,%u,%u,%u]", c ? "," : "", WGSL_VSI_WORDS * c, vid[c], expected[c][0], expected[c][1],
            expected[c][2], expected[c][3], ulps[c], instance[c]);
  fprintf(f, "]}\n");
  fclose(f);
  snprintf(path, sizeof(path), "%s/vertex_pull.wgsl", g_dir);
  f = fopen(path, "w");
  CHECK(f != NULL);
  fputs(wgsl_vertex_pull_source(), f);
  fclose(f);
}

int main(int argc, char **argv) {
  g_dir = argc > 1 ? argv[1] : NULL;
  tex_init_tables();
  setup_image();
  structural();
  lod_selection();
  vector_float();
  vector_fmz();
  vector_integer();
  vector_iadd3();
  vector_i2i_abs_neg();
  vector_alu();
  vector_alu_cbuf();
  stream_out_form();
  vertex_pull_vectors();
  vector_branches();
  CHECK(strstr(g_text, "switch (pc)") == NULL); /* if / loop, not the dispatch loop */
  vector_select_texture();
  vector_texture_half();
  vector_texture_bad_coord(NAN, "texture_nan_coord");
  vector_texture_bad_coord(INFINITY, "texture_inf_coord");
  vector_pset();
  vector_texture_3d();
  CHECK(strstr(g_text, "cubev") == NULL); /* for hardware cube maps only */
  vector_cubes();
  vector_fetches();
  vector_texture_hw();
  vector_texture_hw_shadow();
  vector_gathers();
  vector_gradients();
  vector_cube_operands();
  cube_uses();
  vector_level_offset("tex_level_offset", false);
  vector_level_offset("tex_level_offset_hw", true);
  vector_queries();
  texture_forms();
  vector_texture_lod();
  vector_shfl();
  vector_kill();
  vector_kill_helper(true, "kill_helper");
  vector_kill_helper(false, "kill_helper_live");
  vector_ldc();
  vector_brx_bundle();
  vector_brx_nested();
  vector_brx_table(3, 0x20u, 9u, "brx_table");
  vector_brx_table(103, 0x30u, 7u, "brx_table_clamp");
  vector_nested_ifs();
  vector_short_circuit();
  vector_loop_exit();
  vector_kill_in_if();
  vector_layer_input();
  vector_branch_texture();
  vector_quad_parts(true, false, 0, 0, "quad_across");
  vector_quad_parts(false, true, 0, 0, "quad_down");
  vector_quad_parts(true, false, 1, 1, "quad_across_back");
  vector_quad_parts(false, true, 1, 1, "quad_down_back");
  vector_quad_parts(true, true, 1, 0, "quad_both");
  vector_quad_parts(false, false, 0, 1, "quad_together");
  vector_quad_whole();
  nested_loops(false);
  nested_loops(true);
  printf("[wgsl_test] passed (%u vectors%s%s)\n", g_vectors, g_dir ? " written to " : "", g_dir ? g_dir : "");
  return 0;
}

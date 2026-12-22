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
/* The 3D vector's texture: 2x2 texels in TEX_DEPTH slices, each slice its own colours. */
#define TEX_DEPTH 4u
static uint8_t g_texels3d[TEX_W * TEX_H * 4u * TEX_DEPTH];
static bool g_vector_3d;
static Tex_Sampler g_sampler;
static uint32_t g_varying[2][4];
static float g_inv_w = 0.5f;

static void fake_texture(void *user, const Sm_Tex_Request *req, uint32_t out[4]) {
  (void)user;
  if (req->kind == SM_TEX_FETCH) {
    tex_fetch(&g_image, req->icoords, req->offset, req->ilod, (int32_t)req->layer, out);
    return;
  }
  tex_sample(&g_image, &g_sampler, req->coords, req->layer, req->dref, req->shadow, NULL, out);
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
/* The next vector samples a 2-level texture (level 1 = the 2x2 box of
 * level 0) with the sampler's level clamps at [0, 1]: the expected output
 * is level 1's texel, not the interpreter's (level 0 only - the WebGPU
 * renderer's mip chains are a deliberate improvement, DESIGN.md §13). */
static bool g_mip_vector;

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
  g_hw_sample_mask = 0;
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
  fprintf(f, "],\"texture\":{\"width\":%u,\"height\":%u,\"layers\":%u,\"is3d\":%s,\"rgba8\":[", TEX_W, TEX_H,
          g_vector_3d ? TEX_DEPTH : 1u, g_vector_3d ? "true" : "false");
  const uint8_t *texels = g_vector_3d ? g_texels3d : g_texels;
  const uint32_t texel_bytes = g_vector_3d ? (uint32_t)sizeof(g_texels3d) : (uint32_t)sizeof(g_texels);
  for (uint32_t i = 0; i < texel_bytes; i++) fprintf(f, "%s%u", i ? "," : "", texels[i]);
  fprintf(f, "],\"wrap\":%u,\"linear\":%s,\"textures\":%u", 0x222u, "true", desc.texture_count);
  if (g_mip_vector) {
    uint32_t mip1[4];
    for (uint32_t c = 0; c < 4; c++) {
      uint32_t sum = 0;
      for (uint32_t i = 0; i < TEX_W * TEX_H; i++) sum += g_texels[4u * i + c];
      mip1[c] = (sum + 2u) / 4u;
      out[c] = (uint32_t)f_bits((float)mip1[c] / 255.0f);
    }
    fprintf(f, ",\"levels\":2,\"mip1\":[%u,%u,%u,%u],\"lod\":[0,0,1]", mip1[0], mip1[1], mip1[2], mip1[3]);
    g_mip_vector = false;
  }
  fprintf(f, "},");
  if (alive) fprintf(f, "\"expected\":[%u,%u,%u,%u]}\n", out[0], out[1], out[2], out[3]);
  else fprintf(f, "\"expected\":\"killed\"}\n");
  fclose(f);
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

/* A packed texel offset (AOFFI): signed nibbles, x lowest. */
static uint32_t aoffi(int32_t x, int32_t y, int32_t z) {
  return ((uint32_t)x & 15u) | ((uint32_t)y & 15u) << 4 | ((uint32_t)z & 15u) << 8;
}

/* Texel fetches (TLD, TLDS): the offset operand, a 3D texture's slice, an
 * explicit level. `want` is the texel (x + y * 2 + slice * 4) that must
 * come back, so a renderer that ignores an operand fails here on its own. */
static void vector_fetch(const char *name, uint64_t op, const uint32_t args[6], const uint8_t *want) {
  Builder b;
  begin(&b);
  put_varying(0, 0.0f, 0.0f, 0.0f, 0.0f);
  emit(&b, IPA(3, SM_ATTR_GENERIC, 0, (uint32_t)RZ)); /* a varying, as every vector has */
  for (uint32_t i = 0; i < 6u; i++) emit(&b, MOV32I(4u + i, args[i]));
  emit(&b, op);
  emit(&b, EXIT());
  finish(&b, name, true);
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
  g_mip_vector = true; /* and of one with two: its own texel */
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
  g_mip_vector = true;
  finish(&b, "texture_lod", true);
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
  vertex_pull_vectors();
  vector_branches();
  CHECK(strstr(g_text, "switch (pc)") == NULL); /* if / loop, not the dispatch loop */
  vector_select_texture();
  vector_texture_half();
  vector_texture_bad_coord(NAN, "texture_nan_coord");
  vector_texture_bad_coord(INFINITY, "texture_inf_coord");
  vector_pset();
  vector_texture_3d();
  vector_fetches();
  vector_texture_hw();
  vector_texture_hw_shadow();
  vector_texture_lod();
  vector_shfl();
  vector_kill();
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
  nested_loops(false);
  nested_loops(true);
  printf("[wgsl_test] passed (%u vectors%s%s)\n", g_vectors, g_dir ? " written to " : "", g_dir ? g_dir : "");
  return 0;
}

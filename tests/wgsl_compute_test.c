/**
 * Maxwell compute programs -> WGSL (gpu/wgsl, desc->stage SM_STAGE_COMPUTE):
 * structural checks here, and differential vectors for the browser.
 *
 * Each vector is a compute program run through the interpreter
 * (maxwell_shader.c, the reference: lane groups of a block interleaved at
 * BAR.SYNC, as raster3d_compute runs them) over global-memory windows and
 * constant buffers, and its translation. `wgsl_compute_test DIR` writes
 * DIR/<name>.wgsl and DIR/<name>.json (the data buffer, the windows before,
 * the windows the interpreter left); platform/web/tools/compute-vectors.mjs
 * dispatches each on WebGPU and compares. Without DIR only the structural
 * checks run (ctest).
 *
 * `wgsl_compute_test DIR DUMP BLOCK GRID [SHARED]...` adds a program dumped
 * by voland-cli --dump-shaders (a title's compute program, run locally on
 * random data; not part of the repository).
 */
#define CHECK_NAME "wgsl_compute_test"
#include "check.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu/gpu_records.h"
#include "gpu/maxwell_shader.h"
#include "gpu/texture.h"
#include "gpu/wgsl.h"

/* ---- assembler (field layouts as tests/raster3d_test.c) ----------- */

#define GUARD (7ull << 16)
#define RZ 0xffull
#define LDST_32 4ull
#define LDST_64 5ull
#define LDST_128 6ull
#define SR_TID_X 0x21u
#define SR_CTAID_X 0x25u

static uint64_t S2R(uint32_t d, uint32_t sr) { return (0xf0c8ull << 48) | GUARD | ((uint64_t)sr << 20) | (RZ << 8) | d; }
static uint64_t SHL_I(uint32_t d, uint32_t a, uint32_t s) {
  return (0x3848ull << 48) | GUARD | ((uint64_t)s << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t IADD_R(uint32_t d, uint32_t a, uint32_t b) {
  return (0x5c10ull << 48) | GUARD | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t MOV32I(uint32_t d, uint32_t imm) {
  return (0x0100ull << 48) | GUARD | ((uint64_t)imm << 20) | (0xfull << 12) | d;
}
/* IADD Rd = Ra + c[slot][offset] with carry out / RZ + c[slot][offset] + carry. */
static uint64_t IADD_C_CC(uint32_t d, uint32_t a, uint32_t slot, uint32_t offset) {
  return (0x4c10ull << 48) | (1ull << 47) | GUARD | ((uint64_t)slot << 34) | ((uint64_t)(offset / 4u) << 20) |
         ((uint64_t)a << 8) | d;
}
static uint64_t IADD_C_X(uint32_t d, uint32_t slot, uint32_t offset) {
  return (0x4c10ull << 48) | (1ull << 43) | GUARD | ((uint64_t)slot << 34) | ((uint64_t)(offset / 4u) << 20) |
         (RZ << 8) | d;
}
/* LDG/STG .E (64-bit address in Ra, Ra + 1) of `size`, with a byte offset. */
static uint64_t LDG_E(uint64_t size, uint32_t d, uint32_t a, uint32_t offset) {
  return (0xeed0ull << 48) | (size << 48) | (1ull << 45) | GUARD | ((uint64_t)(offset & 0xffffffu) << 20) |
         ((uint64_t)a << 8) | d;
}
static uint64_t STG_E(uint64_t size, uint32_t d, uint32_t a, uint32_t offset) {
  return (0xeed8ull << 48) | (size << 48) | (1ull << 45) | GUARD | ((uint64_t)(offset & 0xffffffu) << 20) |
         ((uint64_t)a << 8) | d;
}
static uint64_t SHARED(uint64_t top, uint32_t d, uint32_t a) {
  return (top << 48) | GUARD | (LDST_32 << 48) | ((uint64_t)a << 8) | d;
}
static uint64_t FADD_R(uint32_t d, uint32_t a, uint32_t b) {
  return (0x5c58ull << 48) | GUARD | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t FMUL_R(uint32_t d, uint32_t a, uint32_t b) {
  return (0x5c68ull << 48) | GUARD | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t BAR_SYNC(void) { return (0xf0a8ull << 48) | GUARD; }
static uint64_t DEPBAR(void) { return 0xf0f0000034170000ull; }
static uint64_t EXIT(void) { return (0xe300ull << 48) | GUARD | 0xfull; }
/* RED.E (op, size) [Ra + offset], Rv; SHFL.BFLY Rd, Ra, lane (whole warp:
 * clamp 31, no segments); VOTE.ANY Rd (ballot), P0; ISETP.LT.S32 P0, Ra, RZ;
 * IMNMX.S32 max. */
static uint64_t RED_E(uint32_t op, uint32_t size, uint32_t v, uint32_t a, uint32_t offset) {
  return (0xebf8ull << 48) | (1ull << 48) | GUARD | ((uint64_t)(offset & 0xfffffu) << 28) | ((uint64_t)op << 23) |
         ((uint64_t)size << 20) | ((uint64_t)a << 8) | v;
}
#define SHFL_WARP 0x1fu
static uint64_t SHFL_BFLY(uint32_t d, uint32_t a, uint32_t lane) {
  return (0xef10ull << 48) | (7ull << 48) | GUARD | (3ull << 30) | (1ull << 29) | (1ull << 28) |
         ((uint64_t)SHFL_WARP << 34) | ((uint64_t)lane << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t VOTE_ANY_P0(uint32_t d) { return (0x50d8ull << 48) | (1ull << 48) | GUARD | (7ull << 45) | d; }
static uint64_t ISETP_LT0(uint32_t a) {
  return (0x5b60ull << 48) | (1ull << 48) | (1ull << 49) | GUARD | (7ull << 39) | (RZ << 20) | ((uint64_t)a << 8) | 7u;
}
static uint64_t IMNMX_MAX_S(uint32_t d, uint32_t a, uint32_t b) {
  return (0x5c20ull << 48) | (1ull << 48) | GUARD | (1ull << 42) | (7ull << 39) | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}

/* ---- programs ------------------------------------------------------ */

static Sm_Program g_prog;
static uint8_t g_bytes[SM_SPH_BYTES + 8u * SM_MAX_WORDS];

/* A header-less compute program (gpu/compute.h): scheduling words every
 * fourth, as compute_program_get decodes. */
static void build(const uint64_t *code, uint32_t count) {
  memset(g_bytes, 0, sizeof(g_bytes));
  uint32_t w = 0;
  for (uint32_t i = 0; i < count; i++) {
    if (w % 4u == 0) {
      const uint64_t sched = 0x001f8000fc0007e0ull;
      memcpy(g_bytes + SM_SPH_BYTES + 8u * w++, &sched, 8);
    }
    memcpy(g_bytes + SM_SPH_BYTES + 8u * w++, &code[i], 8);
  }
  if (w % 4u == 0) w++;
  const uint64_t bra = (0xe240ull << 48) | GUARD | (0xfffff8ull << 20) | 0xfull;
  memcpy(g_bytes + SM_SPH_BYTES + 8u * w++, &bra, 8);
  sm_program_decode(g_bytes, SM_SPH_BYTES + 8u * ((w + 3u) & ~3u), 0, &g_prog);
  g_prog.header.stage = SM_STAGE_COMPUTE;
}

/* ---- the reference run --------------------------------------------- */

#define WINDOWS 3u            /* the synthetic vectors' */
#define WINDOW_BYTES (64u * 1024u)
#define WINDOW_BASE 0x1a3400000ull /* GPU VAs above 4 GiB, as SSBU's */
#define WINDOW_STRIDE 0x100000ull
#define MAX_WINDOW_BYTES (4u << 20) /* a capture's */
#define CBUF_BYTES 0x400u
#define MAX_CBUF_BYTES 0x10000u
#define DATA_WORDS (WGSL_DRAW_CONSTANT_WORDS + SM_CBUF_SLOTS * (MAX_CBUF_BYTES / 4u))
#define MAX_GROUPS (WGSL_CS_MAX_INVOCATIONS / SM_LANES)
#define SHARED_MAX WGSL_CS_MAX_SHARED_BYTES

static uint8_t g_window[WGSL_CS_MAX_WINDOWS][MAX_WINDOW_BYTES];
static uint8_t g_window_before[WGSL_CS_MAX_WINDOWS][MAX_WINDOW_BYTES];
static uint64_t g_window_base[WGSL_CS_MAX_WINDOWS];
static uint32_t g_window_bytes[WGSL_CS_MAX_WINDOWS];
static uint32_t g_windows;
static uint8_t g_cbuf[SM_CBUF_SLOTS][MAX_CBUF_BYTES];
static uint32_t g_cbuf_bytes[SM_CBUF_SLOTS];
static uint32_t g_cbuf_used; /* bit per slot bound */
static uint8_t g_shared[SHARED_MAX];

/* Uniform buffers the program reads by address (desc.uniform_count). */
#define UNIFORM_BYTES 200u
#define UNIFORM_BASE 0x2b4400100ull
#define UNIFORM_STRIDE 0x10000ull
static uint8_t g_uniform[WGSL_CS_MAX_UNIFORMS][UNIFORM_BYTES];
static uint32_t g_uniforms;

static uint64_t window_base(uint32_t k) { return WINDOW_BASE + WINDOW_STRIDE * k; }

static bool window_at(uint64_t va, uint32_t size, uint32_t *k, uint32_t *rel) {
  for (uint32_t i = 0; i < g_windows; i++) {
    if (va >= g_window_base[i] && va + size <= g_window_base[i] + g_window_bytes[i]) {
      *k = i;
      *rel = (uint32_t)(va - g_window_base[i]);
      return true;
    }
  }
  return false;
}

static uint64_t g_read_misses, g_last_read_miss;
static bool g_read(void *user, uint64_t va, void *out, uint32_t size) {
  (void)user;
  uint32_t k, rel;
  for (uint32_t i = 0; i < g_uniforms; i++) {
    const uint64_t base = UNIFORM_BASE + UNIFORM_STRIDE * i;
    if (va < base || va + size > base + UNIFORM_BYTES) continue;
    memcpy(out, g_uniform[i] + (va - base), size);
    return true;
  }
  if (!window_at(va, size, &k, &rel)) {
    g_read_misses++;
    g_last_read_miss = va;
    return false;
  }
  memcpy(out, g_window[k] + rel, size);
  return true;
}

static uint64_t g_writes, g_write_misses, g_last_miss;
static bool g_write(void *user, uint64_t va, const void *src, uint32_t size) {
  (void)user;
  uint32_t k, rel;
  g_writes++;
  if (!window_at(va, size, &k, &rel)) {
    g_write_misses++;
    g_last_miss = va;
    return false;
  }
  memcpy(g_window[k] + rel, src, size);
  return true;
}

/* A capture's textures (VCC2): decoded for the reference, and written to
 * the vector as RGBA32 layers for WebGPU. */
#define MAX_TEXTURES 16u
#define TEX_CBUF_INDEX_SHIFT 36u /* a texture instruction's handle word in the texture constant buffer */
#define TEX_CBUF_INDEX_MASK 0x1fffu
typedef struct Capture_Texture {
  uint32_t handle;
  Tex_Header header;
  Tex_Sampler sampler;
  Tex_Image image;
  uint8_t *decoded;
} Capture_Texture;
static Capture_Texture g_tex[MAX_TEXTURES];
static uint32_t g_tex_count, g_tex_slot;

static const Capture_Texture *texture_of(uint32_t handle) {
  for (uint32_t i = 0; i < g_tex_count; i++)
    if (g_tex[i].handle == handle && g_tex[i].image.valid) return &g_tex[i];
  return NULL;
}

/* raster3d's texture_request on a captured texture. */
static void capture_texture(void *user, const Sm_Tex_Request *req, uint32_t out[4]) {
  (void)user;
  const Capture_Texture *t = texture_of(req->handle);
  out[0] = out[1] = out[2] = 0;
  out[3] = 0x3f800000u;
  if (!t) return;
  const Tex_Image *img = &t->image;
  switch (req->kind) {
  case SM_TEX_FETCH: tex_fetch(img, req->icoords, req->offset, req->ilod, (int32_t)req->layer, out); break;
  case SM_TEX_GATHER:
    if (req->has_texel_offsets) {
      tex_gather_offsets(img, &t->sampler, req->coords, req->layer, req->gather_component, req->dref, req->shadow,
                         req->texel_offset, out);
      break;
    }
    tex_gather(img, &t->sampler, req->coords, req->layer, req->gather_component, req->dref, req->shadow,
               req->has_offset ? req->offset : NULL, out);
    break;
  case SM_TEX_QUERY_DIMS: tex_query_dims(img, (uint32_t)req->ilod, out); break;
  case SM_TEX_QUERY_LOD: out[0] = out[1] = out[2] = out[3] = 0; break;
  default:
    tex_sample(img, &t->sampler, req->coords, req->layer, req->dref, req->shadow, req->has_offset ? req->offset : NULL,
               out);
    break;
  }
}

/* The images a vector's SUSTs store to: texels in rows, the slices one
 * after another, as copyTextureToBuffer gives them. */
#define MAX_IMAGE_BYTES (64u * 1024u)
typedef struct Store_Image {
  uint32_t handle, format, gpu_format, texel_bytes;
  uint8_t type; /* TEX_DATA_* of every component */
  uint32_t width, height, layers;
  uint8_t texels[MAX_IMAGE_BYTES];
} Store_Image;
static Store_Image g_images[WGSL_CS_MAX_IMAGES];
static uint32_t g_image_count;
static uint8_t g_image_of[WGSL_CS_MAX_IMAGE_STORES];
static uint32_t g_image_stores;

static void image_store(void *user, uint32_t handle, uint32_t target, const uint32_t coords[3], const uint32_t data[4],
                        uint32_t mask, uint32_t raw_bytes) {
  (void)user;
  (void)target;
  CHECK(!raw_bytes);
  for (uint32_t k = 0; k < g_image_count; k++) {
    Store_Image *i = &g_images[k];
    if (i->handle != handle || coords[0] >= i->width || coords[1] >= i->height || coords[2] >= i->layers) continue;
    const uint8_t types[4] = {i->type, i->type, i->type, i->type};
    uint8_t texel[16], keep[16];
    CHECK(tex_encode_texel(i->format, types, data, mask, texel, keep));
    memcpy(i->texels + ((coords[2] * i->height + coords[1]) * i->width + coords[0]) * i->texel_bytes, texel, i->texel_bytes);
  }
}

static Sm_Thread g_groups[MAX_GROUPS];
static Sm_Group_State g_states[MAX_GROUPS];

/* Every block of the grid, lane groups interleaved at barriers. */
static void reference(const uint32_t block[3], const uint32_t grid[3], uint32_t shared_bytes) {
  Sm_Env env;
  memset(&env, 0, sizeof(env));
  for (uint32_t s = 0; s < SM_CBUF_SLOTS; s++) {
    if (!((g_cbuf_used >> s) & 1u)) continue;
    env.cbuf[s] = g_cbuf[s];
    env.cbuf_size[s] = g_cbuf_bytes[s];
  }
  env.global_read = g_read;
  env.global_write = g_write;
  env.texture = capture_texture;
  env.surface_store = image_store;
  env.texture_cbuf_slot = g_tex_slot;
  env.shared = g_shared;
  env.shared_bytes = shared_bytes;
  const uint32_t threads = block[0] * block[1] * block[2], groups = (threads + SM_LANES - 1u) / SM_LANES;
  for (uint32_t b = 0; b < grid[0] * grid[1] * grid[2]; b++) {
    memset(g_shared, 0, sizeof(g_shared));
    bool running[MAX_GROUPS];
    for (uint32_t g = 0; g < groups; g++) {
      Sm_Thread *t = &g_groups[g];
      const uint32_t first = g * SM_LANES, lanes = threads - first < SM_LANES ? threads - first : SM_LANES;
      sm_thread_reset(t, lanes);
      for (uint32_t l = 0; l < lanes; l++) {
        const uint32_t id = first + l;
        t->tid[0][l] = id % block[0];
        t->tid[1][l] = (id / block[0]) % block[1];
        t->tid[2][l] = id / (block[0] * block[1]);
      }
      t->ctaid[0] = b % grid[0];
      t->ctaid[1] = (b / grid[0]) % grid[1];
      t->ctaid[2] = b / (grid[0] * grid[1]);
      sm_group_begin(&g_states[g], t);
      running[g] = true;
    }
    for (bool any = true; any;) {
      any = false;
      for (uint32_t g = 0; g < groups; g++) {
        if (!running[g]) continue;
        const Sm_Group_Status st = sm_group_run(&g_prog, &env, &g_groups[g], &g_states[g]);
        CHECK(st != SM_GROUP_FAULT);
        running[g] = st == SM_GROUP_BARRIER;
        any = any || running[g];
      }
    }
  }
}

/* ---- vectors -------------------------------------------------------- */

static const char *g_dir;
static bool g_after_given; /* a capture: the windows already hold the result the title's run left */
static char g_text[1u << 21];
static uint32_t g_vectors;
static uint32_t g_data[DATA_WORDS];

/* The data buffer as raster3d lays it out: constants (the window table),
 * then each bound constant buffer, located by the table. */
static void build_data(void) {
  memset(g_data, 0, sizeof(g_data));
  uint32_t at = WGSL_DRAW_CONSTANT_WORDS;
  for (uint32_t s = 0; s < SM_CBUF_SLOTS; s++) {
    if (!((g_cbuf_used >> s) & 1u)) continue;
    memcpy(g_data + at, g_cbuf[s], g_cbuf_bytes[s]);
    g_data[WGSL_DRAW_CBUF_TABLE + 2u * s] = at;
    g_data[WGSL_DRAW_CBUF_TABLE + 2u * s + 1u] = g_cbuf_bytes[s] / 4u;
    at += g_cbuf_bytes[s] / 4u;
  }
  for (uint32_t k = 0; k < g_windows; k++) {
    uint32_t *w = g_data + WGSL_CS_WINDOWS + WGSL_CS_WINDOW_WORDS * k;
    w[0] = (uint32_t)g_window_base[k];
    w[1] = (uint32_t)(g_window_base[k] >> 32);
    w[2] = g_window_bytes[k];
  }
  for (uint32_t k = 0; k < g_uniforms; k++) {
    uint32_t *w = g_data + WGSL_CS_UNIFORMS + WGSL_CS_WINDOW_WORDS * k;
    const uint64_t base = UNIFORM_BASE + UNIFORM_STRIDE * k;
    w[0] = (uint32_t)base;
    w[1] = (uint32_t)(base >> 32);
    w[2] = UNIFORM_BYTES;
    w[3] = at;
    memcpy(g_data + at, g_uniform[k], UNIFORM_BYTES);
    at += UNIFORM_BYTES / 4u;
  }
}

static void write_words(FILE *f, const uint8_t *bytes, uint32_t n) {
  fprintf(f, "[");
  for (uint32_t i = 0; i < n / 4u; i++) {
    uint32_t v;
    memcpy(&v, bytes + 4u * i, 4);
    fprintf(f, "%s%u", i ? "," : "", v);
  }
  fprintf(f, "]");
}

static bool g_subgroups; /* the next vector's desc.subgroups (32-lane WebGPU subgroups) */

static void finish(const char *name, const uint32_t block[3], const uint32_t grid[3], uint32_t shared_bytes,
                   uint32_t ulps) {
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.stage = SM_STAGE_COMPUTE;
  desc.subgroups = g_subgroups;
  for (uint32_t i = 0; i < 3u; i++) desc.block[i] = (uint16_t)block[i];
  desc.shared_bytes = shared_bytes;
  desc.window_count = g_windows;
  desc.uniform_count = g_uniforms;
  desc.image_count = g_image_count;
  desc.image_stores = g_image_stores;
  for (uint32_t k = 0; k < g_image_count; k++) desc.image_format[k] = (uint8_t)g_images[k].gpu_format;
  memcpy(desc.image_of, g_image_of, sizeof(desc.image_of));
  /* Textures: one binding per captured handle, as compute_on_gpu binds
   * them (no hardware samplers: RGBA32 layers); without one, unbound on
   * both sides, (0, 0, 0, 1). */
  memset(desc.binding_of, WGSL_NO_BINDING, sizeof(desc.binding_of));
  desc.texture_count = 0;
  desc.hw_sample_mask = 0;
  uint32_t bound[MAX_TEXTURES];
  for (uint32_t pc = 0; pc < g_prog.word_count && g_tex_slot < SM_CBUF_SLOTS; pc++) {
    const uint32_t op = g_prog.insns[pc].op;
    if (op < SM_OP_TEX || op > SM_OP_TXD) continue;
    const uint32_t offset = (uint32_t)((g_prog.insns[pc].raw >> TEX_CBUF_INDEX_SHIFT) & TEX_CBUF_INDEX_MASK) * 4u;
    uint32_t handle = 0;
    if (offset + 4u <= g_cbuf_bytes[g_tex_slot]) memcpy(&handle, g_cbuf[g_tex_slot] + offset, 4);
    const Capture_Texture *t = texture_of(handle);
    if (!t) continue;
    uint32_t b = 0;
    while (b < desc.texture_count && bound[b] != (uint32_t)(t - g_tex)) b++;
    if (b == desc.texture_count) {
      bound[b] = (uint32_t)(t - g_tex);
      const uint8_t type = t->header.data_type[0];
      desc.sample_type[b] = type == TEX_DATA_UINT ? WGSL_SAMPLE_UINT : type == TEX_DATA_SINT ? WGSL_SAMPLE_SINT : WGSL_SAMPLE_FLOAT;
      desc.texture_count++;
    }
    desc.binding_of[pc] = (uint8_t)b;
  }
  const Wgsl_Result r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  if (!r.ok) fprintf(stderr, "[wgsl_compute_test] %s: %s\n", name, r.reason);
  CHECK(r.ok);
  CHECK(strstr(g_text, "@compute @workgroup_size") != NULL);
  for (uint32_t k = 0; k < g_windows; k++) memcpy(g_window_before[k], g_window[k], g_window_bytes[k]);
  if (!g_after_given) reference(block, grid, shared_bytes);
  build_data();
  for (uint32_t b = 0; b < desc.texture_count; b++) { /* gpu_bind_texture's parameter words */
    const Tex_Header *h = &g_tex[bound[b]].header;
    const Tex_Sampler *sm = &g_tex[bound[b]].sampler;
    uint32_t *pw = g_data + WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEX_PARAM_WORDS * b;
    const bool cube = h->type == TEX_TYPE_CUBE || h->type == TEX_TYPE_CUBE_ARRAY;
    pw[WGSL_TEXP_FLAGS] = ((h->normalized || cube) ? WGSL_TEXP_SCALE : 0u) |
                          (sm->mag_filter == 2u && desc.sample_type[b] == WGSL_SAMPLE_FLOAT ? WGSL_TEXP_LINEAR : 0u) |
                          (cube ? WGSL_TEXP_CUBE : 0u) | (sm->depth_compare ? WGSL_TEXP_DEPTH_COMPARE : 0u) |
                          (h->type == TEX_TYPE_3D ? WGSL_TEXP_3D : 0u);
    pw[WGSL_TEXP_WRAP] = (uint32_t)sm->wrap[0] | ((uint32_t)sm->wrap[1] << 4) | ((uint32_t)sm->wrap[2] << 8);
    pw[WGSL_TEXP_SWIZZLE] = (uint32_t)h->swizzle[0] | ((uint32_t)h->swizzle[1] << 4) | ((uint32_t)h->swizzle[2] << 8) |
                            ((uint32_t)h->swizzle[3] << 12);
    pw[WGSL_TEXP_LEVELS] = h->levels;
    pw[WGSL_TEXP_COMPARE] = sm->compare_func;
    float f = sm->lod_bias;
    memcpy(&pw[WGSL_TEXP_LOD_BIAS], &f, 4);
    for (uint32_t c = 0; c < 4u; c++) memcpy(&pw[WGSL_TEXP_BORDER + c], &sm->border[c], 4);
  }
  g_vectors++;
  fprintf(stderr, "[wgsl_compute_test] %s\n", name);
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
  fprintf(f, "{\"name\":\"%s\",\"block\":[%u,%u,%u],\"grid\":[%u,%u,%u],\"ulps\":%u,\"window_binding\":%u,\"data\":", name,
          block[0], block[1], block[2], grid[0], grid[1], grid[2], ulps, WGSL_CS_WINDOW_BINDING_BASE);
  write_words(f, (const uint8_t *)g_data, sizeof(g_data));
  fprintf(f, ",\"windows\":[");
  for (uint32_t k = 0; k < g_windows; k++) {
    if (k) fprintf(f, ",");
    write_words(f, g_window_before[k], g_window_bytes[k]);
  }
  fprintf(f, "],\"textures\":[");
  for (uint32_t b = 0; b < desc.texture_count; b++) {
    const Tex_Image *img = &g_tex[bound[b]].image;
    static const char *const kinds[] = {"float", "uint", "sint"};
    fprintf(f, "%s{\"binding\":%u,\"kind\":\"%s\",\"width\":%u,\"height\":%u,\"layers\":%u,\"texels\":[", b ? "," : "",
            WGSL_TEXTURE_BINDING_BASE + b, kinds[desc.sample_type[b]], img->width, img->height, img->layers);
    for (uint32_t l = 0; l < img->layers; l++)
      for (uint32_t y = 0; y < img->height; y++)
        for (uint32_t x = 0; x < img->width; x++) {
          uint32_t texel[4];
          tex_texel(img, x, y, l, texel);
          fprintf(f, "%s%u,%u,%u,%u", l || y || x ? "," : "", texel[0], texel[1], texel[2], texel[3]);
        }
    fprintf(f, "]}");
  }
  fprintf(f, "],\"images\":[");
  for (uint32_t k = 0; k < g_image_count; k++) {
    const Store_Image *i = &g_images[k];
    fprintf(f, "%s{\"binding\":%u,\"format\":\"%s\",\"texel\":%u,\"width\":%u,\"height\":%u,\"layers\":%u,\"bytes\":[", k ? "," : "",
            WGSL_CS_IMAGE_BINDING_BASE + k, wgsl_storage_format(i->gpu_format, true), i->texel_bytes, i->width, i->height, i->layers);
    for (uint32_t b = 0; b < i->width * i->height * i->layers * i->texel_bytes; b++) fprintf(f, "%s%u", b ? "," : "", i->texels[b]);
    fprintf(f, "]}");
  }
  fprintf(f, "],\"expected\":[");
  for (uint32_t k = 0; k < g_windows; k++) {
    if (k) fprintf(f, ",");
    write_words(f, g_window[k], g_window_bytes[k]);
  }
  fprintf(f, "]}\n");
  fclose(f);
}

/* c[0][0x310 + 16 k]: storage buffer k's base and size, as NVN lays out a
 * compute program's descriptors. */
#define SSBO_DESC 0x310u
#define SSBO_DESC_BYTES 16u

static void reset_inputs(uint32_t seed) {
  g_uniforms = 0;
  g_image_count = g_image_stores = 0;
  g_tex_count = 0;
  g_tex_slot = SM_CBUF_SLOTS;
  memset(g_cbuf, 0, sizeof(g_cbuf));
  for (uint32_t s2 = 0; s2 < SM_CBUF_SLOTS; s2++) g_cbuf_bytes[s2] = CBUF_BYTES;
  g_cbuf_used = 1u;
  g_windows = WINDOWS;
  for (uint32_t k = 0; k < WINDOWS; k++) {
    g_window_base[k] = window_base(k);
    g_window_bytes[k] = WINDOW_BYTES;
  }
  for (uint32_t k = 0; k < WINDOWS; k++) {
    const uint64_t base = window_base(k);
    const uint32_t desc[3] = {(uint32_t)base, (uint32_t)(base >> 32), WINDOW_BYTES};
    memcpy(g_cbuf[0] + SSBO_DESC + SSBO_DESC_BYTES * k, desc, sizeof(desc));
  }
  srand(seed);
  for (uint32_t k = 0; k < WINDOWS; k++) {
    for (uint32_t i = 0; i < WINDOW_BYTES / 4u; i++) {
      /* Ordinary floats (and small integers in the low bits' view). */
      const float v = (float)((rand() % 4001) - 2000) / 256.0f;
      memcpy(g_window[k] + 4u * i, &v, 4);
    }
  }
}

/* out[tid] = the sum of word tid of two uniform buffers read by address
 * (64 threads, 50 words: past the end they read 0), and a store into one of
 * them, which goes nowhere. */
#define UBO_DESC 0x210u
static void vector_uniforms(void) {
  reset_inputs(77);
  g_uniforms = 2;
  for (uint32_t k = 0; k < g_uniforms; k++) {
    const uint64_t base = UNIFORM_BASE + UNIFORM_STRIDE * k;
    const uint32_t desc[3] = {(uint32_t)base, (uint32_t)(base >> 32), UNIFORM_BYTES};
    memcpy(g_cbuf[0] + UBO_DESC + SSBO_DESC_BYTES * (5u + k), desc, sizeof(desc));
    for (uint32_t i = 0; i < UNIFORM_BYTES / 4u; i++) {
      const float v = (float)(i * 3u + 100u * k) / 8.0f;
      memcpy(g_uniform[k] + 4u * i, &v, 4);
    }
  }
  const uint32_t first = UBO_DESC + SSBO_DESC_BYTES * 5u, second = first + SSBO_DESC_BYTES;
  const uint64_t code[] = {
      S2R(0, SR_TID_X), SHL_I(2, 0, 2), IADD_C_CC(4, 2, 0, first), IADD_C_X(5, 0, first + 4u),
      IADD_C_CC(6, 2, 0, second), IADD_C_X(7, 0, second + 4u), LDG_E(LDST_32, 8, 4, 0), LDG_E(LDST_32, 9, 6, 0), DEPBAR(),
      STG_E(LDST_32, 0, 6, 0), LDG_E(LDST_32, 12, 6, 0), DEPBAR(), FADD_R(8, 8, 9), FADD_R(8, 8, 12),
      IADD_C_CC(6, 2, 0, SSBO_DESC), IADD_C_X(7, 0, SSBO_DESC + 4u), STG_E(LDST_32, 8, 6, 0), EXIT()};
  build(code, sizeof(code) / sizeof(code[0]));
  const uint32_t block[3] = {64, 1, 1}, grid[3] = {1, 1, 1};
  const uint64_t misses = g_read_misses, writes = g_write_misses;
  finish("cs_uniforms", block, grid, 0, 0);
  float sum;
  memcpy(&sum, g_window[0] + 4u * 10u, 4);
  CHECK(sum == (30.0f + 130.0f + 130.0f) / 8.0f);
  CHECK(g_read_misses - misses == 3u * (64u - UNIFORM_BYTES / 4u) && g_write_misses - writes == 64u);
  g_uniforms = 0;
}

/* out[tid] = in[tid] + in[tid] * in[tid]: per-thread global memory through
 * the NVN storage-buffer address pattern, two blocks (CTAID). */
static void vector_global(void) {
  reset_inputs(1);
  const uint64_t code[] = {
      S2R(0, SR_TID_X), S2R(1, SR_CTAID_X), SHL_I(1, 1, 6), IADD_R(0, 0, 1), /* r0 = block * 64 + tid */
      SHL_I(2, 0, 2),                                                         /* r2 = r0 * 4 */
      IADD_C_CC(4, 2, 0, SSBO_DESC), IADD_C_X(5, 0, SSBO_DESC + 4u),         /* r4:r5 = in + r2 */
      IADD_C_CC(6, 2, 0, SSBO_DESC + SSBO_DESC_BYTES), IADD_C_X(7, 0, SSBO_DESC + SSBO_DESC_BYTES + 4u),
      LDG_E(LDST_32, 8, 4, 0), FMUL_R(9, 8, 8), FADD_R(9, 9, 8), DEPBAR(),
      STG_E(LDST_32, 9, 6, 0), EXIT()};
  build(code, sizeof(code) / sizeof(code[0]));
  const uint32_t block[3] = {64, 1, 1}, grid[3] = {2, 1, 1};
  finish("cs_global", block, grid, 0, 0);
}

/* 128-bit loads and stores at an offset, and a load outside every window
 * (reads zeros) stored back. */
static void vector_wide(void) {
  reset_inputs(2);
  const uint64_t code[] = {
      S2R(0, SR_TID_X), SHL_I(2, 0, 4), /* r2 = tid * 16 */
      IADD_C_CC(4, 2, 0, SSBO_DESC), IADD_C_X(5, 0, SSBO_DESC + 4u),
      IADD_C_CC(6, 2, 0, SSBO_DESC + 2u * SSBO_DESC_BYTES), IADD_C_X(7, 0, SSBO_DESC + 2u * SSBO_DESC_BYTES + 4u),
      LDG_E(LDST_128, 8, 4, 0x40), STG_E(LDST_128, 8, 6, 0x10),
      MOV32I(12, 0x10), MOV32I(13, 0), LDG_E(LDST_64, 14, 12, 0), /* unmapped: zeros */
      STG_E(LDST_64, 14, 6, 0), EXIT()};
  build(code, sizeof(code) / sizeof(code[0]));
  const uint32_t block[3] = {32, 1, 1}, grid[3] = {1, 1, 1};
  finish("cs_wide", block, grid, 0, 0);
}

/* shared[tid] = tid; BAR.SYNC; out[tid] = shared[63 - tid] - across lane
 * groups, so only a working barrier gives the expected values. */
static void vector_shared_barrier(void) {
  reset_inputs(3);
  const uint32_t threads = 64;
  const uint64_t code[] = {
      S2R(0, SR_TID_X), SHL_I(1, 0, 2),     /* r1 = tid * 4 */
      SHARED(0xef58, 0, 1),                 /* shared[tid] = tid */
      BAR_SYNC(),
      MOV32I(4, (threads - 1u) * 4u), (0x5c10ull << 48) | GUARD | (1ull << 49) | (4ull << 20) | (1ull << 8) | 3ull, /* r3 = r4 - r1 */
      SHARED(0xef48, 5, 3),                 /* r5 = shared[63 - tid] */
      IADD_C_CC(6, 1, 0, SSBO_DESC + SSBO_DESC_BYTES), IADD_C_X(7, 0, SSBO_DESC + SSBO_DESC_BYTES + 4u),
      STG_E(LDST_32, 5, 6, 0), EXIT()};
  build(code, sizeof(code) / sizeof(code[0]));
  const uint32_t block[3] = {threads, 1, 1}, grid[3] = {1, 1, 1};
  finish("cs_shared_barrier", block, grid, threads * 4u, 0);
}

/* Every thread of two blocks folds its input word into window 1 with
 * RED: a count (ADD), signed MIN and MAX, XOR - the same result in any
 * order, so the GPU's atomics must match the interpreter's exactly. */
static void vector_atomic(void) {
  reset_inputs(5);
  const uint64_t code[] = {
      S2R(0, SR_TID_X), S2R(1, SR_CTAID_X), SHL_I(1, 1, 6), IADD_R(0, 0, 1), SHL_I(2, 0, 2),
      IADD_C_CC(4, 2, 0, SSBO_DESC), IADD_C_X(5, 0, SSBO_DESC + 4u), LDG_E(LDST_32, 8, 4, 0), /* r8 = in[g] */
      IADD_C_CC(6, (uint32_t)RZ, 0, SSBO_DESC + SSBO_DESC_BYTES), IADD_C_X(7, 0, SSBO_DESC + SSBO_DESC_BYTES + 4u),
      MOV32I(9, 1), RED_E(SM_ATOM_ADD, SM_ATOM_U32, 9, 6, 0), RED_E(SM_ATOM_MIN, SM_ATOM_S32, 8, 6, 4),
      RED_E(SM_ATOM_MAX, SM_ATOM_S32, 8, 6, 8), RED_E(SM_ATOM_XOR, SM_ATOM_U32, 8, 6, 12), EXIT()};
  build(code, sizeof(code) / sizeof(code[0]));
  const uint32_t block[3] = {64, 1, 1}, grid[3] = {2, 1, 1};
  finish("cs_atomic", block, grid, 0, 0);
}

#define CC_NE_TEST 5u /* the condition NE */
#define SSY_TO_EXIT 0x30ull /* from instruction 1 (word 2) to 6 (word 9) */
/* A warp-wide signed max through SHFL.BFLY 16..1 (each lane ends with its
 * warp's maximum), and VOTE.ANY's ballot of in[g] < 0: out[g], out[256 + g]. */
static void vector_subgroup(void) {
  reset_inputs(6);
  const uint64_t code[] = {
      S2R(0, SR_TID_X), S2R(1, SR_CTAID_X), SHL_I(1, 1, 6), IADD_R(0, 0, 1), SHL_I(2, 0, 2),
      IADD_C_CC(4, 2, 0, SSBO_DESC), IADD_C_X(5, 0, SSBO_DESC + 4u), LDG_E(LDST_32, 8, 4, 0),
      SHFL_BFLY(9, 8, 16), IMNMX_MAX_S(8, 8, 9), SHFL_BFLY(9, 8, 8), IMNMX_MAX_S(8, 8, 9),
      SHFL_BFLY(9, 8, 4), IMNMX_MAX_S(8, 8, 9), SHFL_BFLY(9, 8, 2), IMNMX_MAX_S(8, 8, 9),
      SHFL_BFLY(9, 8, 1), IMNMX_MAX_S(8, 8, 9),
      LDG_E(LDST_32, 10, 4, 0), ISETP_LT0(10), VOTE_ANY_P0(11),
      IADD_C_CC(6, 2, 0, SSBO_DESC + SSBO_DESC_BYTES), IADD_C_X(7, 0, SSBO_DESC + SSBO_DESC_BYTES + 4u),
      STG_E(LDST_32, 8, 6, 0), STG_E(LDST_32, 11, 6, 0x400), EXIT()};
  build(code, sizeof(code) / sizeof(code[0]));
  const uint32_t block[3] = {64, 1, 1}, grid[3] = {2, 1, 1};
  g_subgroups = true;
  finish("cs_subgroup", block, grid, 0, 0);
  g_subgroups = false;
  /* Without subgroups, or behind a conditional branch, it stays untranslated. */
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.stage = SM_STAGE_COMPUTE;
  desc.block[0] = 64;
  desc.block[1] = desc.block[2] = 1;
  desc.window_count = WINDOWS;
  CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  desc.subgroups = true;
  CHECK(wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  const uint64_t branchy[] = {S2R(0, SR_TID_X), ISETP_LT0(0), (0xe240ull << 48) | (0ull << 16) | (8ull << 20) | 0xfull,
                              SHFL_BFLY(9, 0, 1), EXIT()};
  build(branchy, sizeof(branchy) / sizeof(branchy[0]));
  CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok); /* @P0 BRA: divergent */
  /* SSY ; I2I.CC RZ, R0 ; SYNC, BRK or BRA on a condition ; SHFL ; SYNC: the
   * lanes that left would be missing from the shuffle. On CC.T all do. */
  static const uint64_t leaves[] = {0xf0f8ull << 48, 0xe340ull << 48, (0xe240ull << 48) | (8ull << 20)};
  for (uint32_t k = 0; k < sizeof(leaves) / sizeof(leaves[0]); k++) {
    for (uint32_t always = 0; always < 2u; always++) {
      const uint64_t cc_flow[] = {S2R(0, SR_TID_X), (0xe290ull << 48) | (SSY_TO_EXIT << 20), 0x5ce0800000070affull,
                                  leaves[k] | GUARD | (always ? SM_CC_TRUE : CC_NE_TEST), SHFL_BFLY(9, 0, 1),
                                  (0xf0f8ull << 48) | GUARD | SM_CC_TRUE, EXIT()};
      build(cc_flow, sizeof(cc_flow) / sizeof(cc_flow[0]));
      CHECK(g_prog.insns[2].op == SM_OP_SSY && g_prog.insns[3].op == SM_OP_I2I && sm_tests_cc(g_prog.insns[5].op));
      CHECK(wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok == (always != 0u));
    }
  }
}

/* ATOM.CAS.E Rd, [Ra:Ra+1 + offset], Rb (compared), Rb+1 (new). */
static uint64_t ATOM_CAS_E(uint32_t d, uint32_t a, uint32_t b, uint32_t offset) {
  return (0xeef1ull << 48) | GUARD | ((uint64_t)offset << 28) | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}

/* `atomicAdd(counter, 1)` as NVIDIA's compiler makes it: all lanes vote
 * true, the elected one adds the count, SHFL shares its result. */
static uint64_t VOTE_ALL_TRUE(uint32_t d) { return (0x50d8ull << 48) | (7ull << 45) | (7ull << 39) | GUARD | d; }
static uint64_t FLO_U32(uint32_t d, uint32_t b) { return (0x5c30ull << 48) | GUARD | ((uint64_t)b << 20) | d; }
static uint64_t POPC(uint32_t d, uint32_t b) { return (0x5c08ull << 48) | GUARD | ((uint64_t)b << 20) | d; }
static uint64_t ISETP_EQ_P0(uint32_t a, uint32_t b) {
  return (0x5b64ull << 48) | (7ull << 39) | GUARD | ((uint64_t)b << 20) | ((uint64_t)a << 8) | 7ull;
}
static uint64_t ATOM_ADD_P0(uint32_t d, uint32_t a, uint32_t b) { /* @P0 ATOM.ADD.U32 Rd, [Ra:Ra+1], Rb */
  return (0xed01ull << 48) | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t LOP_AND(uint32_t d, uint32_t a, uint32_t b) {
  return (0x5c47ull << 48) | GUARD | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t SHFL_IDX_R(uint32_t d, uint32_t a, uint32_t lane) {
  return (0xef17ull << 48) | ((uint64_t)SHFL_WARP << 34) | (1ull << 29) | GUARD | ((uint64_t)lane << 20) | ((uint64_t)a << 8) | d;
}
#define SR_LANE_ID 0x00u
#define SR_LANEMASK_LT 0x39u
/* The words between instruction `from` and `to` of build()'s code (one
 * scheduling word before each three): a BRA's offset. */
static uint64_t code_word(uint32_t i) { return 1u + i + i / 3u; }
static uint64_t BRA_NOT_P0(uint32_t from, uint32_t to) {
  return (0xe240ull << 48) | (((code_word(to) - code_word(from) - 1u) * 8u) << 20) | (8ull << 16) | 0xfull;
}

/* Lanes whose in[g] is negative append to a list: out[0] counts them, and
 * each adds 1 at its own slot, so a slot given twice or skipped shows. */
static void vector_elected(void) {
  reset_inputs(7);
#define ELECTED_BRANCH 11u
#define ELECTED_EXIT 27u
  const uint64_t code[] = {
      S2R(0, SR_TID_X), S2R(1, SR_CTAID_X), SHL_I(1, 1, 6), IADD_R(0, 0, 1), SHL_I(2, 0, 2),
      IADD_C_CC(4, 2, 0, SSBO_DESC), IADD_C_X(5, 0, SSBO_DESC + 4u), LDG_E(LDST_32, 8, 4, 0),
      IADD_C_CC(6, (uint32_t)RZ, 0, SSBO_DESC + SSBO_DESC_BYTES), IADD_C_X(7, 0, SSBO_DESC + SSBO_DESC_BYTES + 4u),
      ISETP_LT0(8), BRA_NOT_P0(ELECTED_BRANCH, ELECTED_EXIT),
      VOTE_ALL_TRUE(16), S2R(17, SR_LANE_ID), FLO_U32(18, 16), POPC(19, 16), ISETP_EQ_P0(18, 17),
      ATOM_ADD_P0(20, 6, 19), S2R(21, SR_LANEMASK_LT), LOP_AND(21, 21, 16), POPC(21, 21),
      SHFL_IDX_R(22, 20, 18), IADD_R(22, 22, 21),
      SHL_I(22, 22, 2), IADD_R(6, 6, 22), MOV32I(9, 1), RED_E(SM_ATOM_ADD, SM_ATOM_U32, 9, 6, 4), EXIT()};
  const uint32_t n = sizeof(code) / sizeof(code[0]);
  CHECK(n == ELECTED_EXIT + 1u);
  build(code, n);
  const uint32_t block[3] = {64, 1, 1}, grid[3] = {2, 1, 1};
  memset(g_window[1], 0, WINDOW_BYTES); /* the list is empty */
  finish("cs_elected", block, grid, 0, 0); /* no subgroups */
  uint32_t listed = 0, appended;
  memcpy(&appended, g_window[1], 4);
  for (uint32_t i = 1; i <= 128u; i++) {
    uint32_t v;
    memcpy(&v, g_window[1] + 4u * i, 4);
    listed += v == 1u && i <= appended;
  }
  CHECK(appended > 0u && listed == appended);
  CHECK(!strstr(g_text, "subgroup"));
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.stage = SM_STAGE_COMPUTE;
  desc.block[0] = 64;
  desc.block[1] = desc.block[2] = 1;
  desc.window_count = WINDOWS;
  desc.subgroups = true;
  /* No election: a shuffle from another lane, a vote on a condition, a lane
   * or a count of another word, a value no atomic gave, a ballot besides. */
  const struct { uint32_t at; uint64_t word; } other[] = {
      {21u, SHFL_IDX_R(22, 20, 17)}, {12u, VOTE_ANY_P0(16)}, {14u, FLO_U32(18, 19)},
      {15u, POPC(19, 17)}, {21u, SHFL_IDX_R(22, 16, 18)}, {26u, VOTE_ALL_TRUE(23)}};
  for (uint32_t k = 0; k < sizeof(other) / sizeof(other[0]); k++) {
    uint64_t changed[sizeof(code) / sizeof(code[0])];
    memcpy(changed, code, sizeof(code));
    changed[other[k].at] = other[k].word;
    build(changed, n);
    CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  }
}

static uint32_t window_word(uint32_t k, uint32_t i) {
  uint32_t v;
  memcpy(&v, g_window[k] + 4u * i, 4);
  return v;
}

/* ATOMS on the block's shared memory: every thread of two blocks folds its
 * input into words 0-7 (order-independent operations: ADD and the unsigned
 * extremes have WGSL atomics, signed MIN / MAX, INC and DEC do not), one of
 * them swaps word 8 from 0 to 7, and word 9 hands out a slot per thread;
 * past the barrier each thread stores one of the ten. */
#define SHARED_ATOMIC_WORDS 16u
static uint64_t ATOMS(uint32_t d, uint32_t a, uint32_t b, uint32_t op, uint32_t size, uint32_t word) {
  return (0xec00ull << 48) | GUARD | ((uint64_t)op << 52) | ((uint64_t)word << 30) | ((uint64_t)size << 28) |
         ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t ATOMS_CAS(uint32_t d, uint32_t a, uint32_t b, uint32_t word) {
  return (0xee40ull << 48) | GUARD | ((uint64_t)word << 30) | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}
static void vector_shared_atomic(void) {
  reset_inputs(8);
  const uint64_t code[] = {
      S2R(20, SR_TID_X), S2R(1, SR_CTAID_X), SHL_I(1, 1, 6), IADD_R(0, 20, 1), SHL_I(2, 0, 2),
      IADD_C_CC(4, 2, 0, SSBO_DESC), IADD_C_X(5, 0, SSBO_DESC + 4u), LDG_E(LDST_32, 8, 4, 0), /* r8 = in[g] */
      MOV32I(9, 1), MOV32I(10, 9), MOV32I(12, 0), MOV32I(13, 7),
      ATOMS((uint32_t)RZ, (uint32_t)RZ, 9, SM_ATOM_ADD, 0, 0), ATOMS((uint32_t)RZ, (uint32_t)RZ, 8, SM_ATOM_MIN, 1, 1),
      ATOMS((uint32_t)RZ, (uint32_t)RZ, 8, SM_ATOM_MAX, 1, 2), ATOMS((uint32_t)RZ, (uint32_t)RZ, 8, SM_ATOM_XOR, 0, 3),
      ATOMS((uint32_t)RZ, (uint32_t)RZ, 10, SM_ATOM_INC, 0, 4), ATOMS((uint32_t)RZ, (uint32_t)RZ, 10, SM_ATOM_DEC, 0, 5),
      ATOMS((uint32_t)RZ, (uint32_t)RZ, 8, SM_ATOM_MAX, 0, 6), ATOMS((uint32_t)RZ, (uint32_t)RZ, 8, SM_ATOM_OR, 0, 7),
      ATOMS_CAS((uint32_t)RZ, (uint32_t)RZ, 12, 8), ATOMS(14, (uint32_t)RZ, 9, SM_ATOM_ADD, 0, 9),
      IADD_R(14, 14, 1), SHL_I(14, 14, 2),                                                   /* the slot, per block */
      IADD_C_CC(6, 14, 0, SSBO_DESC + 2u * SSBO_DESC_BYTES), IADD_C_X(7, 0, SSBO_DESC + 2u * SSBO_DESC_BYTES + 4u),
      STG_E(LDST_32, 13, 6, 0), BAR_SYNC(),
      MOV32I(15, SHARED_ATOMIC_WORDS - 1u), LOP_AND(15, 20, 15), SHL_I(15, 15, 2), SHARED(0xef48, 16, 15),
      IADD_C_CC(6, 2, 0, SSBO_DESC + SSBO_DESC_BYTES), IADD_C_X(7, 0, SSBO_DESC + SSBO_DESC_BYTES + 4u),
      STG_E(LDST_32, 16, 6, 0), EXIT()};
  build(code, sizeof(code) / sizeof(code[0]));
  const uint32_t block[3] = {64, 1, 1}, grid[3] = {2, 1, 1};
  finish("cs_shared_atomic", block, grid, SHARED_ATOMIC_WORDS * 4u, 0);
  for (uint32_t b = 0; b < 2u; b++) { /* the fold, worked out here */
    int32_t low = 0, high = 0;
    uint32_t bits = 0, most = 0, any = 0;
    for (uint32_t i = 0; i < 64u; i++) {
      uint32_t v;
      memcpy(&v, g_window[0] + 4u * (64u * b + i), 4);
      if ((int32_t)v < low) low = (int32_t)v;
      if ((int32_t)v > high) high = (int32_t)v;
      if (v > most) most = v;
      bits ^= v;
      any |= v;
    }
    /* INC by 9 counts 0..9 (ten values), DEC from 0 wraps to 9. */
    const uint32_t want[10] = {64, (uint32_t)low, (uint32_t)high, bits, 64u % 10u, (10u - 64u % 10u) % 10u, most, any, 7, 64};
    for (uint32_t i = 0; i < 64u; i++) {
      const uint32_t w = i % SHARED_ATOMIC_WORDS;
      CHECK(window_word(1, 64u * b + i) == (w < 10u ? want[w] : 0u));
      CHECK(window_word(2, 64u * b + i) == 7u); /* every slot once */
    }
  }
  CHECK(strstr(g_text, "var<workgroup> sh: array<atomic<u32>, 16>") != NULL);
  CHECK(strstr(g_text, "atomicAdd(&sh[") != NULL && strstr(g_text, "fn satomic(") != NULL);
  /* 64-bit shared atomics have no WGSL form: the CPU runs them. */
  const uint64_t wide[] = {ATOMS(4, (uint32_t)RZ, 8, SM_ATOM_ADD, SM_ATOM_U64, 0), EXIT()};
  build(wide, 2);
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.stage = SM_STAGE_COMPUTE;
  desc.block[0] = 32;
  desc.block[1] = desc.block[2] = 1;
  desc.shared_bytes = 64;
  CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
}

/* ATOM.CAS on global memory: window 1 holds i at word i; each thread swaps
 * its word from its number with bit 0 cleared (so only even ones) to g +
 * 1000, and stores the old value in window 2. Every thread also swaps word
 * 512 from 0 to 7. */
#define CAS_ADDED 1000u
#define CAS_SHARED_WORD 512u
static void vector_cas(void) {
  reset_inputs(9);
  for (uint32_t i = 0; i < WINDOW_BYTES / 4u; i++) {
    const uint32_t v = i == CAS_SHARED_WORD ? 0u : i;
    memcpy(g_window[1] + 4u * i, &v, 4);
  }
  const uint64_t code[] = {
      S2R(0, SR_TID_X), S2R(1, SR_CTAID_X), SHL_I(1, 1, 6), IADD_R(0, 0, 1), SHL_I(2, 0, 2),
      IADD_C_CC(4, 2, 0, SSBO_DESC + SSBO_DESC_BYTES), IADD_C_X(5, 0, SSBO_DESC + SSBO_DESC_BYTES + 4u),
      MOV32I(8, 0xfffffffeu), LOP_AND(8, 0, 8), MOV32I(9, CAS_ADDED), IADD_R(9, 9, 0), ATOM_CAS_E(10, 4, 8, 0),
      IADD_C_CC(6, 2, 0, SSBO_DESC + 2u * SSBO_DESC_BYTES), IADD_C_X(7, 0, SSBO_DESC + 2u * SSBO_DESC_BYTES + 4u),
      STG_E(LDST_32, 10, 6, 0),
      IADD_C_CC(4, (uint32_t)RZ, 0, SSBO_DESC + SSBO_DESC_BYTES), IADD_C_X(5, 0, SSBO_DESC + SSBO_DESC_BYTES + 4u),
      MOV32I(12, 0), MOV32I(13, 7), ATOM_CAS_E((uint32_t)RZ, 4, 12, 4u * CAS_SHARED_WORD), EXIT()};
  build(code, sizeof(code) / sizeof(code[0]));
  const uint32_t block[3] = {64, 1, 1}, grid[3] = {2, 1, 1};
  finish("cs_cas", block, grid, 0, 0);
  for (uint32_t i = 0; i < 128u; i++) {
    CHECK(window_word(1, i) == (i & 1u ? i : i + CAS_ADDED));
    CHECK(window_word(2, i) == i);
  }
  CHECK(window_word(1, CAS_SHARED_WORD) == 7u);
  CHECK(strstr(g_text, "fn gcas(") != NULL);
}

/* LDC.IS: thread t reads c[1 + t][0x20 + 4 t] - a buffer each; slots 6 on
 * are not bound and slots past 17 do not exist: 0. And a byte of it. */
#define LDC_IS (2ull << 44)
#define LDC_U8 0ull
#define LDC_BOUND 5u
static uint64_t LDC_AT(uint64_t size, uint32_t d, uint32_t a, uint32_t slot, uint32_t offset) {
  return (0xef90ull << 48) | (size << 48) | GUARD | ((uint64_t)slot << 36) | ((uint64_t)offset << 20) | ((uint64_t)a << 8) | d;
}
static void vector_ldc_segment(void) {
  reset_inputs(10);
  for (uint32_t s = 1; s <= LDC_BOUND; s++) {
    g_cbuf_used |= 1u << s;
    for (uint32_t i = 0; i < CBUF_BYTES / 4u; i++) {
      const uint32_t v = (s << 24) | (i * 0x101u);
      memcpy(g_cbuf[s] + 4u * i, &v, 4);
    }
  }
  const uint64_t code[] = {
      S2R(0, SR_TID_X), SHL_I(1, 0, 16), SHL_I(2, 0, 2), IADD_R(1, 1, 2), LDC_AT(LDST_64, 8, 1, 1, 0x20) | LDC_IS,
      LDC_AT(LDC_U8, 10, 1, 1, 0x23) | LDC_IS, SHL_I(3, 0, 4),
      IADD_C_CC(6, 3, 0, SSBO_DESC + SSBO_DESC_BYTES), IADD_C_X(7, 0, SSBO_DESC + SSBO_DESC_BYTES + 4u),
      STG_E(LDST_64, 8, 6, 0), STG_E(LDST_32, 10, 6, 8), EXIT()};
  build(code, sizeof(code) / sizeof(code[0]));
  const uint32_t block[3] = {32, 1, 1}, grid[3] = {1, 1, 1};
  finish("cs_ldc_segment", block, grid, 0, 0);
  for (uint32_t t = 0; t < 32u; t++) {
    const bool bound = t < LDC_BOUND;
    const uint32_t i = 8u + t;
    CHECK(window_word(1, 4u * t) == (bound ? ((t + 1u) << 24) | (i * 0x101u) : 0u));
    CHECK(window_word(1, 4u * t + 1u) == (bound ? ((t + 1u) << 24) | ((i + 1u) * 0x101u) : 0u));
    CHECK(window_word(1, 4u * t + 2u) == (bound ? t + 1u : 0u));
  }
  /* A plain LDC keeps its own text. */
  const uint64_t plain[] = {S2R(0, SR_TID_X), LDC_AT(LDST_32, 8, 0, 1, 0), EXIT()};
  build(plain, 3);
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.stage = SM_STAGE_COMPUTE;
  desc.block[0] = 32;
  desc.block[1] = desc.block[2] = 1;
  const Wgsl_Result r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  CHECK(r.ok && strstr(g_text, "let ls = ") == NULL);
}

/* Surface instructions stay on the CPU in compute; in a pixel program the
 * draw is kept: stores are dropped, loads read 0. */
static void surfaces_untranslated(void) {
  const uint64_t tops[] = {0xeb20ull, 0xeb30ull, 0xeb00ull, 0xeb10ull, 0xea60ull, 0xeac0ull, 0xea00ull, 0xea80ull};
  for (uint32_t k = 0; k < sizeof(tops) / sizeof(tops[0]); k++) {
    const uint64_t code[] = {(tops[k] << 48) | GUARD | (3ull << 33) | (1ull << 20) | (4ull << 8) | 8ull, EXIT()};
    build(code, 2);
    CHECK(g_prog.uses_surfaces && sm_is_surface_op(g_prog.insns[1].op));
    Wgsl_Program_Desc desc;
    wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
    desc.stage = SM_STAGE_COMPUTE;
    desc.block[0] = 32;
    desc.block[1] = desc.block[2] = 1;
    CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
    g_prog.header.stage = SM_STAGE_PIXEL;
    wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
    CHECK(wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  }
}

/* A pixel program that reduces into an image, as Pokemon Scarlet's
 * reflection pass does: a KIL on the way, the handle from c2[0x128] through
 * a register that held something else before. */
#define IMAGE_HANDLE_SLOT 2u
#define IMAGE_HANDLE_OFFSET 0x128u
#define SURED_MAX_TOP (0xeb50ull << 48)
#define SUST_P_TOP (0xeb20ull << 48)
static uint32_t image_program(uint64_t store) {
  const uint64_t code[] = {MOV32I(1, 7), MOV32I(9, 3), ISETP_LT0(9), (0xe330ull << 48) | 0xfull /* @P0 KIL */,
                           MOV32I(10, 5), MOV32I(11, 6), MOV32I(0, 0x60005u),
                           (0x4c98ull << 48) | GUARD | (0xfull << 39) | ((uint64_t)IMAGE_HANDLE_SLOT << 34) |
                               ((uint64_t)(IMAGE_HANDLE_OFFSET / 4u) << 20) | 1u, /* MOV R1, c2[0x128] */
                           store, EXIT()};
  build(code, sizeof(code) / sizeof(code[0]));
  g_prog.header.stage = SM_STAGE_PIXEL;
  for (uint32_t pc = 0; pc < g_prog.word_count; pc++)
    if (sm_is_surface_op(g_prog.insns[pc].op)) return pc;
  CHECK(false);
  return 0;
}

static void image_stores(void) {
  const uint64_t fields = GUARD | (3ull << 33) | (1ull << 39) | (10ull << 8);
  const uint64_t sured = SURED_MAX_TOP | (2ull << 24) | fields, sust = SUST_P_TOP | (1ull << 20) | fields;
  const uint64_t stores[2] = {sured, sust};
  const char *const writes[2] = {"atomicMax(&I0[", "atomicStore(&I0["};
  char binding[64], width[32], row[32];
  snprintf(binding, sizeof(binding), "@binding(%u) var<storage, read_write> I0", WGSL_PS_IMAGE_BINDING);
  Wgsl_Program_Desc desc;
  for (uint32_t k = 0; k < 2u; k++) {
    const uint32_t pc = image_program(stores[k]);
    uint32_t slot = 0, offset = 0;
    CHECK(wgsl_trace_handle(&g_prog, pc, &slot, &offset) && slot == IMAGE_HANDLE_SLOT && offset == IMAGE_HANDLE_OFFSET);
    /* Any other pixel program: drawn, the store dropped. */
    wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
    CHECK(wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
    CHECK(!strstr(g_text, "I0"));
    const uint64_t plain = wgsl_desc_hash(&desc, &g_prog);
    desc.image_store = true;
    CHECK(wgsl_desc_hash(&desc, &g_prog) != plain);
    for (uint32_t textures = 0; textures < 2u; textures++) {
      desc.texture_count = textures;
      CHECK(wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
      snprintf(width, sizeof(width), "ix < D[%uu]", WGSL_DRAW_CONSTANTS_FOR(textures));
      snprintf(row, sizeof(row), "iy * D[%uu]", WGSL_DRAW_CONSTANTS_FOR(textures) + 2u);
      const char *store = strstr(g_text, writes[k]), *mark = strstr(g_text, " = true; break;"); /* the KIL */
      CHECK(strstr(g_text, binding) && strstr(g_text, width) && strstr(g_text, row) && store);
      CHECK(mark && mark < store && strstr(store, "{ discard; }") && !strstr(g_text, "discard; break;"));
    }
  }
  /* A form that is no word store: not as an image pass. */
  (void)image_program(sured | (1ull << 20)); /* S32 */
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  CHECK(wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  desc.image_store = true;
  CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  /* In the other stages SURED does nothing. */
  const uint64_t alone[] = {MOV32I(10, 5), MOV32I(11, 6), MOV32I(0, 1), MOV32I(1, 2), sured, EXIT()};
  build(alone, sizeof(alone) / sizeof(alone[0]));
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.stage = SM_STAGE_COMPUTE;
  desc.block[0] = 32;
  desc.block[1] = desc.block[2] = 1;
  CHECK(wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok && !strstr(g_text, "I0"));
  g_prog.header.stage = SM_STAGE_VERTEX;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  CHECK(wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok && !strstr(g_text, "I0"));
}

static void structural(void) {
  reset_inputs(4);
  const uint64_t code[] = {S2R(0, SR_TID_X), EXIT()};
  build(code, 2);
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.stage = SM_STAGE_COMPUTE;
  desc.block[0] = 512;
  desc.block[1] = desc.block[2] = 1;
  CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok); /* over WebGPU's 256 invocations */
  desc.block[0] = 32;
  desc.window_count = WGSL_CS_MAX_WINDOWS + 1u;
  CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  desc.window_count = 1;
  const Wgsl_Result r = wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text));
  /* No barrier: one phase, structured (no dispatch loop, no meeting). */
  CHECK(r.ok && strstr(g_text, "switch (pc)") == NULL && strstr(g_text, "workgroupBarrier") == NULL);
  /* A texture instruction binds its texture and samples level 0 (no
   * derivatives in compute); TMML stays on the CPU. */
  const uint64_t tex[] = {(0xd800ull << 48) | GUARD | (1ull << 53) | (4ull << 50), EXIT()};
  build(tex, 2);
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.stage = SM_STAGE_COMPUTE;
  desc.block[0] = 32;
  desc.block[1] = desc.block[2] = 1;
  desc.window_count = 1;
  CHECK(wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  CHECK(strstr(g_text, "var T0: texture_2d_array<f32>") != NULL);
  const char *entry = strstr(g_text, "@compute");
  CHECK(entry != NULL && strstr(entry, "t0_lod(") == NULL);
  const uint64_t tmml[] = {(0xdf58ull << 48) | GUARD, EXIT()};
  build(tmml, 2);
  CHECK(g_prog.insns[1].op == SM_OP_TMML);
  CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
}

/* A storage-buffer address loaded far above its LDG (beyond the backward
 * search, so the dominating write decides) survives texture results
 * written next to it: a vector texture op writes one register per mask
 * bit, the scalar forms Rd, Rd + 1 and Rd2, Rd2 + 1. TOTK's lighting
 * passes (TEXS into R27, TEX mask 1 into R29 under an address in R30/R31)
 * went untranslated while every texture op counted as four registers.
 * A result that does land on the address still fails. KIL's condition
 * code (0xf) is no write of R15. */
#define TEX_GLOBALS_DESC 0x550u
#define TEX_GLOBALS_FILL 80u
static uint64_t TEXS_D(uint32_t d, uint32_t d2) {
  return (0xd800ull << 48) | GUARD | (1ull << 53) | (4ull << 50) | ((uint64_t)d2 << 28) | (RZ << 8) | d;
}
static uint64_t TEX_D(uint32_t d, uint32_t mask) {
  return (0xc038ull << 48) | GUARD | ((uint64_t)mask << 31) | (RZ << 8) | d;
}
static uint64_t KIL(void) { return (0xe330ull << 48) | 0xfull; }
static bool globals_past(uint64_t op, uint32_t address) {
  static uint64_t code[TEX_GLOBALS_FILL + 8u];
  uint32_t n = 0;
  code[n++] = IADD_C_CC(address, (uint32_t)RZ, 0, TEX_GLOBALS_DESC);
  code[n++] = IADD_C_X(address + 1u, 0, TEX_GLOBALS_DESC + 4u);
  code[n++] = op;
  for (uint32_t i = 0; i < TEX_GLOBALS_FILL; i++) code[n++] = FADD_R(1, 1, 1);
  code[n++] = LDG_E(LDST_32, 8, address, 0);
  code[n++] = EXIT();
  build(code, n);
  Wgsl_Globals globals;
  return wgsl_find_globals(&g_prog, &globals) && globals.count == 1u && globals.offset[0] == TEX_GLOBALS_DESC;
}
static bool tex_globals(uint64_t texture_op) { return globals_past(texture_op, 30); }

static void texture_writes_and_globals(void) {
  CHECK(tex_globals(TEXS_D(27, (uint32_t)RZ)));          /* R27, R28 */
  CHECK(g_prog.insns[3].op == SM_OP_TEXS);
  CHECK(tex_globals(TEX_D(29, 1)));                       /* R29 */
  CHECK(g_prog.insns[3].op == SM_OP_TEX);
  CHECK(tex_globals(TEX_D(26, 0xf)));                     /* R26-R29 */
  CHECK(!tex_globals(TEXS_D(27, 30)));                    /* Rd2 = R30 */
  CHECK(!tex_globals(TEX_D(29, 3)));                      /* R29, R30 */
  CHECK(!tex_globals(TEXS_D(29, (uint32_t)RZ)));          /* R29, R30 */
  CHECK(globals_past(KIL(), 14));
  CHECK(g_prog.insns[3].op == SM_OP_KIL);
}

/* An address copied before its LDG (MOV Rlo = Rx, MOV Rhi = Ry: SSBU's
 * fighter vertex programs) is traced through the copies to the IADD pair
 * that read its descriptor; a copy of an untraced register still fails. */
static uint64_t MOV_R(uint32_t d, uint32_t b) { return (0x5c98ull << 48) | GUARD | (0xfull << 39) | ((uint64_t)b << 20) | d; }
static void globals_through_copies(void) {
  uint64_t code[8];
  uint32_t n = 0;
  code[n++] = IADD_C_CC(2, (uint32_t)RZ, 0, TEX_GLOBALS_DESC);
  code[n++] = IADD_C_X(3, 0, TEX_GLOBALS_DESC + 4u);
  code[n++] = MOV_R(8, 2);
  code[n++] = MOV_R(9, 3);
  code[n++] = LDG_E(LDST_32, 10, 8, 0);
  code[n++] = EXIT();
  build(code, n);
  CHECK(g_prog.insns[3].op == SM_OP_MOV && g_prog.insns[3].form == SM_FORM_REG);
  Wgsl_Globals globals;
  CHECK(wgsl_find_globals(&g_prog, &globals) && globals.count == 1u && globals.offset[0] == TEX_GLOBALS_DESC);
  n = 0;
  code[n++] = S2R(2, SR_TID_X); /* not a descriptor */
  code[n++] = S2R(3, SR_TID_X);
  code[n++] = MOV_R(8, 2);
  code[n++] = MOV_R(9, 3);
  code[n++] = LDG_E(LDST_32, 10, 8, 0);
  code[n++] = EXIT();
  build(code, n);
  CHECK(!wgsl_find_globals(&g_prog, &globals));
}

/* Where a bindless texture instruction's handle comes from: TMML.B with
 * its handle in R6 after `setup` (Breath of the Wild, Super Mario Odyssey:
 * a constant), a word of c[HANDLE_SLOT] or none. */
#define HANDLE_SLOT 2u
#define HANDLE_AT 0x48u
#define TMML_B_R6 ((0xdf60ull << 48) | GUARD | (3ull << 31) | (1ull << 29) | (6ull << 20) | (4ull << 8) | 0ull)
static uint64_t LDC_C(uint32_t size, uint32_t d, uint32_t a, uint32_t offset) {
  return (0xef90ull << 48) | GUARD | ((uint64_t)size << 48) | ((uint64_t)HANDLE_SLOT << 36) | ((uint64_t)offset << 20) | ((uint64_t)a << 8) | d;
}
static uint64_t MOV_C(uint32_t d, uint32_t offset) {
  return (0x4c98ull << 48) | GUARD | (0xfull << 39) | ((uint64_t)HANDLE_SLOT << 34) | ((uint64_t)(offset / 4u) << 20) | d;
}
static uint64_t BRA_FROM(uint32_t from, uint32_t to) { return BRA_NOT_P0(from, to) | GUARD; } /* always */
#define BRX_R9 ((0xe250ull << 48) | GUARD | (9ull << 8) | 0xfull)
static bool handle_traced(const uint64_t *setup, uint32_t count) {
  uint64_t code[16];
  CHECK(count + 2u <= sizeof(code) / sizeof(code[0]));
  memcpy(code, setup, count * sizeof(code[0]));
  code[count] = TMML_B_R6;
  code[count + 1u] = EXIT();
  build(code, count + 2u);
  uint32_t pc = 0, slot = 0, offset = 0;
  while (pc < g_prog.word_count && g_prog.insns[pc].op != SM_OP_TMML_B) pc++;
  CHECK(pc < g_prog.word_count && sm_bindless_handle_reg(&g_prog.insns[pc]) == 6u);
  return wgsl_trace_handle(&g_prog, pc, &slot, &offset) && slot == HANDLE_SLOT && offset == HANDLE_AT;
}
static void bindless_handles(void) {
  const uint64_t rz = RZ;
#define TRACED(...) handle_traced((const uint64_t[]){__VA_ARGS__}, sizeof((const uint64_t[]){__VA_ARGS__}) / sizeof(uint64_t))
  CHECK(TRACED(MOV_C(6, HANDLE_AT)));
  CHECK(TRACED(LDC_C(LDST_32, 6, (uint32_t)rz, HANDLE_AT)));
  CHECK(TRACED(LDC_C(LDST_64, 6, (uint32_t)rz, HANDLE_AT)));      /* its first register */
  CHECK(TRACED(LDC_C(LDST_64, 5, (uint32_t)rz, HANDLE_AT - 4u))); /* its second */
  CHECK(TRACED(MOV_C(9, HANDLE_AT), MOV_R(6, 9)));
  CHECK(TRACED(LDC_C(LDST_64, 8, (uint32_t)rz, HANDLE_AT), MOV_R(6, 8)));
  CHECK(TRACED(MOV_C(6, 0), MOV_C(6, HANDLE_AT)));                /* the last write counts */
  CHECK(!TRACED(MOV_C(6, HANDLE_AT), MOV_C(6, 0)));
  CHECK(!TRACED(LDC_C(LDST_32, 6, 4, HANDLE_AT)));                /* indexed */
  CHECK(!TRACED(MOV_C(6, HANDLE_AT), IADD_R(6, 6, 4)));           /* computed */
  CHECK(!TRACED(MOV_C(6, 0), MOV_C(6, HANDLE_AT) & ~GUARD));      /* @P0: either */
  CHECK(!TRACED(LDC_C(LDST_64, 6, (uint32_t)rz, 0), LDC_C(LDST_64, 6, (uint32_t)rz, HANDLE_AT) & ~GUARD));
  CHECK(!TRACED(S2R(6, SR_TID_X)));
  /* Two arms: the same word of the buffer, or one each. */
  CHECK(TRACED(BRA_NOT_P0(0, 3), LDC_C(LDST_32, 6, (uint32_t)rz, HANDLE_AT), BRA_FROM(2, 4), LDC_C(LDST_32, 6, (uint32_t)rz, HANDLE_AT)));
  CHECK(!TRACED(BRA_NOT_P0(0, 3), LDC_C(LDST_32, 6, (uint32_t)rz, HANDLE_AT), BRA_FROM(2, 4), LDC_C(LDST_32, 6, (uint32_t)rz, 0x60u)));
  CHECK(!TRACED(BRA_NOT_P0(0, 3), MOV_C(6, HANDLE_AT), BRA_FROM(2, 4), MOV_C(6, 0x60u)));
  CHECK(!TRACED(MOV_C(2, HANDLE_AT), MOV_C(3, 0), BRA_NOT_P0(2, 5), MOV_R(6, 2), BRA_FROM(4, 6), MOV_R(6, 3)));
  CHECK(!TRACED(MOV_C(2, HANDLE_AT), BRA_NOT_P0(1, 4), MOV_R(6, 2), BRA_FROM(3, 6), MOV_C(2, 0), MOV_R(6, 2))); /* the same copy, of another value */
  /* A register used for something else before: the write every path runs. */
  CHECK(TRACED(LDC_C(LDST_32, 6, (uint32_t)rz, 0), LDC_C(LDST_32, 6, (uint32_t)rz, HANDLE_AT), BRA_NOT_P0(2, 4), S2R(8, SR_TID_X)));
  /* A jump table's arms may begin anywhere, so also at the TMML.B. */
  CHECK(!TRACED(MOV_C(6, 0), BRX_R9, MOV_C(6, HANDLE_AT)));
  CHECK(!TRACED(LDC_C(LDST_64, 6, (uint32_t)rz, 0), BRX_R9, LDC_C(LDST_64, 6, (uint32_t)rz, HANDLE_AT)));
  CHECK(TRACED(MOV_C(6, HANDLE_AT), BRX_R9, S2R(8, SR_TID_X)));
#undef TRACED
}

/* R2, R3 = 0x1000 ; @P0 MOV R2, R3 = a descriptor's address ;
 * LOP.AND.NZ Pn, RZ, R4, 1 ; @P0 LDG [R2]: with n = 0 the MOVs may have run
 * for other lanes than the LDG, which then read 0x1000. LOP into PT leaves
 * P0. */
static void globals_past_predicate(void) {
  const uint64_t mov = (0x4c98ull << 48) | (0xfull << 39), lop = (0x3840ull << 48) | GUARD | (2ull << 44) | (1ull << 20) | (4ull << 8) | RZ;
  const uint64_t ldg = LDG_E(LDST_32, 5, 2, 0) & ~GUARD; /* @P0 */
  for (uint32_t kept = 0; kept < 2u; kept++) {
    const uint64_t code[] = {S2R(4, SR_TID_X), MOV32I(2, 0x1000u), MOV32I(3, 0), mov | ((TEX_GLOBALS_DESC / 4ull) << 20) | 2u,
                             mov | ((TEX_GLOBALS_DESC / 4ull + 1u) << 20) | 3u, lop | ((kept ? 7ull : 0ull) << 48), ldg, EXIT()};
    build(code, sizeof(code) / sizeof(code[0]));
    CHECK(g_prog.insns[5].op == SM_OP_MOV && g_prog.insns[7].op == SM_OP_LOP && g_prog.insns[9].op == SM_OP_LDG);
    Wgsl_Globals globals;
    CHECK((wgsl_find_globals(&g_prog, &globals) && globals.count == 1u && globals.offset[0] == TEX_GLOBALS_DESC) == (kept != 0u));
  }
}

/* A pixel program's RED at a descriptor's base plus a constant (Tears of
 * the Kingdom's Depths, these words): MOV R8 = c[s][o], IADD32I.CC R8 =
 * R8 + 0x14, IADD.X R9 = RZ + c[s][o + 4], RED.E [R8]. Traced to the
 * descriptor, so the draw stores on the GPU; it was untraced, and every
 * draw was shaded on the CPU (0.6 fps). A carry-in on the IADD32I is not
 * the shape; other stages leave RED untraced, as before. */
#define TOTK_RED_MOV 0x4c98078014470008ull
#define TOTK_RED_IADD32I 0x1c10000001470808ull
#define TOTK_RED_IADD_X 0x4c1008001457ff09ull
#define TOTK_RED 0xebf900000002080dull
#define IADD32I_CARRY_IN (1ull << 53)
static int32_t red_pc(void) {
  for (uint32_t pc = 0; pc < g_prog.word_count; pc++)
    if (g_prog.insns[pc].op == SM_OP_RED) return (int32_t)pc;
  return -1;
}
/* The pixel program `code`, whose one global access is an atomic, in window
 * mode: its buffer is bound writable, the address is looked up in it, and
 * the word is updated there by `function`, through `update`. (Without the
 * binding the lookup finds nothing and the update is lost, with the same
 * calls in the text.) A helper pixel's exchange may never succeed, so no
 * function that exchanges may loop without a count. Outside window mode the
 * atomic is dropped and nothing is bound. */
#define PIXEL_ATOMIC_FUNCTION_BYTES 1024u
#define PIXEL_ATOMIC_EXCHANGE "atomicCompareExchangeWeak(&W0[i], "
static void pixel_atomic_reaches_buffer(const uint64_t *code, uint32_t count, const char *name, const char *update) {
  char call[64], function[64];
  snprintf(call, sizeof(call), "let old = %s(gw, ", name);
  snprintf(function, sizeof(function), "fn %s(", name);
  build(code, count);
  g_prog.header.stage = SM_STAGE_PIXEL;
  CHECK(g_prog.global_atomics && !wgsl_reads_globals(&g_prog));
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.global_windows = true;
  CHECK(wgsl_window_writes(&g_prog, &desc));
  CHECK(wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  char bound[128], found[64], body[PIXEL_ATOMIC_FUNCTION_BYTES];
  snprintf(bound, sizeof(bound), "@group(0) @binding(%u) var<storage, read_write> W0: array<atomic<u32>>;",
           WGSL_PS_WINDOW_BINDING_BASE);
  snprintf(found, sizeof(found), "return vec2<u32>(0u, D[%uu] + rel);", WGSL_DRAW_PS_GLOBALS + 3u);
  CHECK(strstr(g_text, bound) != NULL && strstr(g_text, "W1") == NULL);
  CHECK(strstr(g_text, found) != NULL);
  CHECK(strstr(g_text, "let gw = wfind(ga, gh); ") != NULL && strstr(g_text, call) != NULL);
  const char *at = strstr(g_text, function), *end = at ? strstr(at, "\n}\n") : NULL;
  CHECK(end != NULL && (size_t)(end - at) < sizeof(body));
  snprintf(body, sizeof(body), "%.*s", end ? (int)(end - at) : 0, at ? at : "");
  CHECK(strstr(body, "case 0u: ") != NULL && strstr(body, update) != NULL);
  CHECK(strstr(body, "loop {") == NULL && strstr(body, "while") == NULL);
  /* The only exchanges are this function's, each in a counted loop. */
  const char *exchange = strstr(g_text, PIXEL_ATOMIC_EXCHANGE), *counted = strstr(body, "for (var n = 0u; n < ");
  CHECK((exchange != NULL) == !strcmp(update, PIXEL_ATOMIC_EXCHANGE));
  if (exchange) {
    CHECK(exchange > at && exchange < end && strstr(exchange + 1, "atomicCompareExchangeWeak(") == NULL);
    CHECK(counted != NULL && counted < strstr(body, PIXEL_ATOMIC_EXCHANGE));
  }
  desc.global_windows = false;
  CHECK(wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  CHECK(strstr(g_text, "W0") == NULL && strstr(g_text, "wfind") == NULL);
}

/* ATOM.ADD.U32 Rd, [Ra (64-bit)], Rb */
static uint64_t ATOM_ADD_E(uint32_t d, uint32_t a, uint32_t b) {
  return (0xed00ull << 48) | (1ull << 48) | GUARD | ((uint64_t)b << 20) | ((uint64_t)a << 8) | d;
}

/* Every 32-bit operation of a pixel program's ATOM and RED: WGSL's own
 * atomic where it has one, else watomic's counted loop, which gives up only
 * on a word that keeps still. ATOM.CAS answers the word it reads after a
 * refused exchange, or the compared value, never the exchange's own result.
 * A program that also loads (LDG) gets the same functions. */
static void pixel_atomics_end(void) {
  static const struct {
    uint32_t op, size;
    const char *name, *update;
  } want[] = {
      {SM_ATOM_ADD, SM_ATOM_U32, "watomicAdd", "return atomicAdd(&W0[i], v);"},
      {SM_ATOM_ADD, SM_ATOM_S32, "watomicAdd", "return atomicAdd(&W0[i], v);"},
      {SM_ATOM_ADD, SM_ATOM_F32, "watomic", PIXEL_ATOMIC_EXCHANGE},
      {SM_ATOM_MIN, SM_ATOM_U32, "watomicMin", "return atomicMin(&W0[i], v);"},
      {SM_ATOM_MIN, SM_ATOM_S32, "watomic", PIXEL_ATOMIC_EXCHANGE},
      {SM_ATOM_MAX, SM_ATOM_U32, "watomicMax", "return atomicMax(&W0[i], v);"},
      {SM_ATOM_MAX, SM_ATOM_S32, "watomic", PIXEL_ATOMIC_EXCHANGE},
      {SM_ATOM_INC, SM_ATOM_U32, "watomic", PIXEL_ATOMIC_EXCHANGE},
      {SM_ATOM_DEC, SM_ATOM_U32, "watomic", PIXEL_ATOMIC_EXCHANGE},
      {SM_ATOM_AND, SM_ATOM_U32, "watomicAnd", "return atomicAnd(&W0[i], v);"},
      {SM_ATOM_OR, SM_ATOM_U32, "watomicOr", "return atomicOr(&W0[i], v);"},
      {SM_ATOM_XOR, SM_ATOM_S32, "watomicXor", "return atomicXor(&W0[i], v);"},
      {SM_ATOM_EXCH, SM_ATOM_U32, "watomicExchange", "return atomicExchange(&W0[i], v);"},
  };
  uint64_t code[] = {TOTK_RED_MOV, TOTK_RED_IADD32I, TOTK_RED_IADD_X, 0, EXIT()};
  const uint32_t words = sizeof(code) / sizeof(code[0]);
  for (uint32_t i = 0; i < sizeof(want) / sizeof(want[0]); i++) {
    code[3] = ATOM_ADD_E(13, 8, 2) | ((uint64_t)want[i].op << 52) | ((uint64_t)want[i].size << 49);
    pixel_atomic_reaches_buffer(code, words, want[i].name, want[i].update);
    if (want[i].op == SM_ATOM_EXCH) continue; /* RED has no exchange */
    code[3] = RED_E(want[i].op, want[i].size, 13, 8, 0);
    pixel_atomic_reaches_buffer(code, words, want[i].name, want[i].update);
  }
  code[3] = ATOM_CAS_E(13, 8, 2, 0);
  pixel_atomic_reaches_buffer(code, words, "wcas", PIXEL_ATOMIC_EXCHANGE);

  const uint64_t mixed[] = {TOTK_RED_MOV, TOTK_RED_IADD32I, TOTK_RED_IADD_X, LDG_E(LDST_32, 2, 8, 0),
                            RED_E(SM_ATOM_ADD, SM_ATOM_U32, 2, 8, 0), RED_E(SM_ATOM_MAX, SM_ATOM_S32, 2, 8, 4),
                            ATOM_CAS_E(13, 8, 2, 8), EXIT()};
  build(mixed, sizeof(mixed) / sizeof(mixed[0]));
  g_prog.header.stage = SM_STAGE_PIXEL;
  CHECK(wgsl_reads_globals(&g_prog));
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.global_windows = true;
  CHECK(wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  CHECK(strstr(g_text, "return atomicAdd(&W0[i], v);") != NULL);
  CHECK(strstr(g_text, "n < 65536u && still < 64u;") != NULL && strstr(g_text, "still = select(0u, still + 1u, l == o); o = l;") != NULL);
  CHECK(strstr(g_text, "if (atomicCompareExchangeWeak(&W0[i], c, v).exchanged) { break; }\n"
                       "        let l = atomicLoad(&W0[i]); if (l != c) { return l; }\n      }\n      return c; }") != NULL);
  CHECK(strstr(g_text, "old_value") == NULL);
  if (!g_dir) return;
  char path[4096]; /* for a WGSL validator; no buffers, so no vector */
  snprintf(path, sizeof(path), "%s/pixel_atomics.wgsl", g_dir);
  FILE *f = fopen(path, "wb");
  CHECK(f != NULL && fputs(g_text, f) >= 0 && fclose(f) == 0);
}

static void globals_red_base_plus_constant(void) {
  uint64_t code[] = {TOTK_RED_MOV, TOTK_RED_IADD32I, TOTK_RED_IADD_X, TOTK_RED, EXIT()};
  build(code, sizeof(code) / sizeof(code[0]));
  g_prog.header.stage = SM_STAGE_PIXEL;
  const int32_t red = red_pc();
  CHECK(red >= 0);
  Wgsl_Globals globals;
  CHECK(wgsl_find_pixel_globals(&g_prog, &globals) && globals.count == 1u);
  CHECK(red >= 0 && globals.buffer_of[red] == 0u);
  CHECK(globals.offset[0] == g_prog.insns[1].imm);
  /* An ATOM.CAS there is traced and swapped in the mirror the same way. */
  code[3] = ATOM_CAS_E(13, 8, 2, 0);
  build(code, sizeof(code) / sizeof(code[0]));
  g_prog.header.stage = SM_STAGE_PIXEL;
  CHECK(wgsl_find_pixel_globals(&g_prog, &globals) && globals.count == 1u && globals.buffer_of[red] == 0u);
  pixel_atomic_reaches_buffer(code, sizeof(code) / sizeof(code[0]), "wcas", PIXEL_ATOMIC_EXCHANGE);
  code[3] = ATOM_ADD_E(13, 8, 2);
  pixel_atomic_reaches_buffer(code, sizeof(code) / sizeof(code[0]), "watomicAdd", "return atomicAdd(&W0[i], v);");
  code[3] = TOTK_RED;
  pixel_atomic_reaches_buffer(code, sizeof(code) / sizeof(code[0]), "watomicAdd", "return atomicAdd(&W0[i], v);");
  build(code, sizeof(code) / sizeof(code[0]));
  /* Not for a vertex or compute program: RED stays untraced. */
  g_prog.header.stage = SM_STAGE_COMPUTE;
  CHECK(wgsl_find_globals(&g_prog, &globals) && globals.count == 0u);
  /* IADD32I.X (a carry in): not a base plus a constant. */
  code[1] |= IADD32I_CARRY_IN;
  build(code, sizeof(code) / sizeof(code[0]));
  g_prog.header.stage = SM_STAGE_PIXEL;
  CHECK(wgsl_find_pixel_globals(&g_prog, &globals) && red_pc() >= 0 && globals.buffer_of[red_pc()] == 0xffu);
}

/* The same address used again past an SSY's reconvergence point, the SSY
 * pushed before the address was written: every path to the point ran the
 * write unless a SYNC lies between the push and it. (build() puts a
 * scheduling word at every fourth slot: the words are placed by hand.) */
#define SSY_WORD(bytes) ((0xe290ull << 48) | ((uint64_t)(bytes) << 20))
#define SYNC_WORD 0xf0f800000007000full
static int32_t last_red_pc(void) {
  int32_t last = -1;
  for (uint32_t pc = 0; pc < g_prog.word_count; pc++)
    if (g_prog.insns[pc].op == SM_OP_RED) last = (int32_t)pc;
  return last;
}
static void globals_red_past_reconvergence(void) {
  /* w1 SSY -> w9, w2 MOV, w3 IADD32I, w5 IADD.X, w6 RED, w7 SYNC, w9 RED. */
  const uint64_t code[] = {SSY_WORD((9u - 2u) * 8u), TOTK_RED_MOV, TOTK_RED_IADD32I, TOTK_RED_IADD_X, TOTK_RED,
                           SYNC_WORD, TOTK_RED, EXIT()};
  build(code, sizeof(code) / sizeof(code[0]));
  g_prog.header.stage = SM_STAGE_PIXEL;
  CHECK(g_prog.insns[1].op == SM_OP_SSY && g_prog.insns[1].target == 9);
  Wgsl_Globals globals;
  CHECK(wgsl_find_pixel_globals(&g_prog, &globals) && globals.count == 1u);
  CHECK(last_red_pc() == 9 && globals.buffer_of[9] == 0u);
  /* A SYNC between the push and the write: the point is reached without it. */
  /* w1 SSY -> w10, w2 SYNC, w3 MOV, w5 IADD32I, w6 IADD.X, w7 RED, w9 SYNC, w10 RED. */
  const uint64_t early[] = {SSY_WORD((10u - 2u) * 8u), SYNC_WORD, TOTK_RED_MOV, TOTK_RED_IADD32I, TOTK_RED_IADD_X,
                            TOTK_RED, SYNC_WORD, TOTK_RED, EXIT()};
  build(early, sizeof(early) / sizeof(early[0]));
  g_prog.header.stage = SM_STAGE_PIXEL;
  CHECK(g_prog.insns[1].op == SM_OP_SSY && g_prog.insns[1].target == 10);
  CHECK(wgsl_find_pixel_globals(&g_prog, &globals) && last_red_pc() == 10 && globals.buffer_of[10] == 0xffu);
}

/* A dumped program (voland-cli --dump-shaders): "N OP ... raw HEX" lines
 * after a "stage 6 words N" line. */
static bool load_dump(const char *path) {
  FILE *f = fopen(path, "r");
  if (!f) return false;
  static uint64_t words[SM_MAX_WORDS];
  memset(words, 0, sizeof(words));
  char line[512];
  uint32_t max = 0;
  if (!fgets(line, sizeof(line), f)) {
    fclose(f);
    return false;
  }
  while (fgets(line, sizeof(line), f)) {
    unsigned idx;
    char op[32];
    const char *r = strstr(line, "raw ");
    if (!r || sscanf(line, "%u %31s", &idx, op) != 2 || idx >= SM_MAX_WORDS) continue;
    words[idx] = strtoull(r + 4, NULL, 16);
    if (idx + 1u > max) max = idx + 1u;
  }
  fclose(f);
  memset(g_bytes, 0, sizeof(g_bytes));
  memcpy(g_bytes + SM_SPH_BYTES, words, 8u * ((max + 3u) & ~3u));
  sm_program_decode(g_bytes, SM_SPH_BYTES + 8u * ((max + 3u) & ~3u), 0, &g_prog);
  g_prog.header.stage = SM_STAGE_COMPUTE;
  return true;
}

/* Random inputs for a title's program: every constant buffer small
 * integers (offsets and counts stay small), the storage-buffer
 * descriptors at c[0][0x310] pointing at the windows. */
static void dump_vector(const char *path, uint32_t threads, uint32_t blocks, uint32_t shared_bytes, uint32_t index) {
  CHECK(load_dump(path));
  reset_inputs(100u + index);
  g_cbuf_used = 0;
  for (uint32_t s = 0; s < SM_CBUF_SLOTS; s++) {
    if (!((g_prog.cbuf_used >> s) & 1u)) continue;
    g_cbuf_used |= 1u << s;
    for (uint32_t i = 0; i < CBUF_BYTES / 4u; i++) {
      const uint32_t v = (uint32_t)(rand() % 16);
      memcpy(g_cbuf[s] + 4u * i, &v, 4);
    }
  }
  g_cbuf_used |= 1u;
  for (uint32_t k = 0; k < WINDOWS; k++) {
    const uint64_t base = window_base(k);
    const uint32_t desc[3] = {(uint32_t)base, (uint32_t)(base >> 32), WINDOW_BYTES};
    memcpy(g_cbuf[0] + SSBO_DESC + SSBO_DESC_BYTES * k, desc, sizeof(desc));
  }
  char name[64];
  snprintf(name, sizeof(name), "cs_dump%u", index);
  const uint32_t block[3] = {threads, 1, 1}, grid[3] = {blocks, 1, 1};
  finish(name, block, grid, shared_bytes, 4u); /* MUFU and friends: a few ULPs */
}

/* A dispatch captured by voland-cli (VOLAND_COMPUTE_CAPTURE): the
 * interpreter is replayed on the captured inputs and must reproduce the
 * captured result exactly; then the vector is written with it. */
static bool read_exact(FILE *f, void *out, size_t n) { return fread(out, 1, n, f) == n; }
#define CAPTURE_SENTINEL 0x7fc0deadu


static void capture_vector(const char *path, uint32_t index) {
  FILE *f = fopen(path, "rb");
  CHECK(f != NULL);
  char magic[4];
  uint32_t head[8];
  CHECK(read_exact(f, magic, 4) && (!memcmp(magic, "VCC1", 4) || !memcmp(magic, "VCC2", 4)) &&
        read_exact(f, head, sizeof(head)));
  static uint8_t code[0x8000];
  CHECK(head[7] <= sizeof(code) && read_exact(f, code, head[7]));
  memset(g_bytes, 0, sizeof(g_bytes));
  memcpy(g_bytes + SM_SPH_BYTES, code, head[7]);
  const uint32_t extent = sm_program_extent(g_bytes, SM_SPH_BYTES + head[7]);
  sm_program_decode(g_bytes, extent ? extent : SM_SPH_BYTES + head[7], 0, &g_prog);
  g_prog.header.stage = SM_STAGE_COMPUTE;
  memset(g_cbuf_bytes, 0, sizeof(g_cbuf_bytes));
  g_cbuf_used = 0;
  uint32_t slots = 0;
  CHECK(read_exact(f, &slots, 4));
  for (uint32_t i = 0; i < slots; i++) {
    uint32_t s2 = 0, bytes = 0;
    CHECK(read_exact(f, &s2, 4) && read_exact(f, &bytes, 4) && s2 < SM_CBUF_SLOTS && bytes <= MAX_CBUF_BYTES);
    CHECK(read_exact(f, g_cbuf[s2], bytes));
    g_cbuf_bytes[s2] = bytes;
    g_cbuf_used |= 1u << s2;
  }
  for (uint32_t i = 0; i < g_tex_count; i++) free(g_tex[i].decoded);
  memset(g_tex, 0, sizeof(g_tex));
  g_tex_count = 0;
  g_tex_slot = SM_CBUF_SLOTS;
  if (!memcmp(magic, "VCC2", 4)) { /* the textures it names: handle, header, sampler, guest bytes */
    uint32_t count = 0;
    CHECK(read_exact(f, &g_tex_slot, 4) && read_exact(f, &count, 4) && count <= MAX_TEXTURES);
    tex_init_tables();
    for (uint32_t i = 0; i < count; i++) {
      Capture_Texture *t = &g_tex[g_tex_count++];
      uint32_t tic[8], tsc[8], n = 0;
      CHECK(read_exact(f, &t->handle, 4) && read_exact(f, tic, sizeof(tic)) && read_exact(f, tsc, sizeof(tsc)) &&
            read_exact(f, &n, 4));
      uint8_t *raw = malloc(n ? n : 1u);
      CHECK(raw != NULL && read_exact(f, raw, n));
      tex_header_parse(tic, &t->header);
      tex_sampler_parse(tsc, &t->sampler);
      t->decoded = malloc((size_t)tex_decoded_bytes(&t->header) + 1u);
      CHECK(t->decoded != NULL);
      if (!n || !tex_decode(&t->header, raw, t->decoded, &t->image)) t->image.valid = false;
      fprintf(stderr, "[wgsl_compute_test] texture %08x: type %u %ux%ux%u fmt 0x%x%s\n", t->handle, t->header.type,
              t->header.width, t->header.height, t->header.depth, t->header.format, t->image.valid ? "" : " (not decoded)");
      free(raw);
    }
  }
  static uint8_t after[WGSL_CS_MAX_WINDOWS][MAX_WINDOW_BYTES];
  for (uint32_t pass = 0; pass < 2u; pass++) {
    uint32_t count = 0;
    CHECK(read_exact(f, &count, 4) && count <= WGSL_CS_MAX_WINDOWS);
    g_windows = count;
    for (uint32_t k = 0; k < count; k++) {
      CHECK(read_exact(f, &g_window_base[k], 8) && read_exact(f, &g_window_bytes[k], 4));
      CHECK(g_window_bytes[k] <= MAX_WINDOW_BYTES);
      CHECK(read_exact(f, pass ? after[k] : g_window[k], g_window_bytes[k]));
    }
  }
  fclose(f);
  const uint32_t block[3] = {head[0], head[1], head[2]}, grid[3] = {head[3], head[4], head[5]};
  /* The interpreter on the captured inputs gives the captured result. */
  for (uint32_t k = 0; k < g_windows; k++) memcpy(g_window_before[k], g_window[k], g_window_bytes[k]);
  reference(block, grid, head[6]);
  fprintf(stderr, "[wgsl_compute_test] capture: %llu writes, %llu outside the windows (last 0x%llx), %llu reads outside (last 0x%llx); windows:",
          (unsigned long long)g_writes, (unsigned long long)g_write_misses, (unsigned long long)g_last_miss,
          (unsigned long long)g_read_misses, (unsigned long long)g_last_read_miss);
  for (uint32_t k = 0; k < g_windows; k++) {
    uint32_t changed = 0, vs_title = 0;
    for (uint32_t i = 0; i < g_window_bytes[k]; i += 4u) {
      changed += memcmp(g_window[k] + i, g_window_before[k] + i, 4) != 0;
      vs_title += memcmp(g_window[k] + i, after[k] + i, 4) != 0;
    }
    fprintf(stderr, " 0x%llx+0x%x (%u words changed, %u differ from the title's)", (unsigned long long)g_window_base[k],
            g_window_bytes[k], changed, vs_title);
  }
  fprintf(stderr, "\n");
  /* (Not when its textures were not captured: they read unbound.) */
  bool samples = false;
  for (uint32_t i = 0; i < g_prog.word_count; i++)
    samples = samples || (g_prog.insns[i].op >= SM_OP_TEX && g_prog.insns[i].op <= SM_OP_TXD);
  for (uint32_t k = 0; k < g_windows && (!samples || g_tex_count); k++) CHECK(!memcmp(g_window[k], after[k], g_window_bytes[k]));
  /* The title's run left this frame's result where last frame's already
   * was: the windows the program writes start filled with a sentinel
   * instead, so every word it writes shows. */
  bool written[WGSL_CS_MAX_WINDOWS] = {false};
  /* A program that samples textures (its replay differs from the title's
   * anyway) starts from the captured windows: particle buffers are read
   * and rewritten, and a sentinel would change what it does. */
  for (uint32_t k = 0; k < g_windows && !samples; k++) {
    for (uint32_t j = 0; j < g_windows; j++) memcpy(g_window[j], g_window_before[j], g_window_bytes[j]);
    for (uint32_t i = 0; i < g_window_bytes[k] / 4u; i++) memcpy(g_window[k] + 4u * i, &(uint32_t){CAPTURE_SENTINEL}, 4);
    reference(block, grid, head[6]);
    for (uint32_t i = 0; i < g_window_bytes[k] / 4u && !written[k]; i++) {
      uint32_t v;
      memcpy(&v, g_window[k] + 4u * i, 4);
      written[k] = v != CAPTURE_SENTINEL;
    }
  }
  for (uint32_t k = 0; k < g_windows; k++) {
    memcpy(g_window[k], g_window_before[k], g_window_bytes[k]);
    if (!written[k]) continue;
    for (uint32_t i = 0; i < g_window_bytes[k] / 4u; i++) memcpy(g_window[k] + 4u * i, &(uint32_t){CAPTURE_SENTINEL}, 4);
  }
  char name[64];
  snprintf(name, sizeof(name), "cs_capture%u", index);
  finish(name, block, grid, head[6], 4u);
}

/* SUST.P Rd.. to the image whose handle is in Rh, at Ra... */
#define SUST_P_2D 3ull
#define SUST_P_3D 5ull
static uint64_t SUST_P(uint32_t d, uint32_t a, uint32_t h, uint64_t target, uint32_t mask) {
  return (0xeb20ull << 48) | GUARD | ((uint64_t)h << 39) | (target << 33) | ((uint64_t)mask << 20) | ((uint64_t)a << 8) | d;
}

/* Every thread of a 16x16x8 grid stores window 0's word 4 (x + 16 y + 256 z)
 * and those after it into a 13x11x7 volume, and the ones at z = 0 into a
 * 13x11 image: what lies outside is dropped. One vector a format. */
static void vector_images(void) {
  static const struct {
    const char *name;
    uint32_t format, gpu_format, texel_bytes;
    uint8_t type;
  } k_formats[] = {
      {"cs_image_rgba16f", 0x03, GPU_FMT_RGBA16_FLOAT, 8, TEX_DATA_FLOAT},   {"cs_image_rgba32f", 0x01, GPU_FMT_RGBA32_FLOAT, 16, TEX_DATA_FLOAT},
      {"cs_image_rgba8", 0x08, GPU_FMT_RGBA8_UNORM, 4, TEX_DATA_UNORM},      {"cs_image_rgba8ui", 0x08, GPU_FMT_RGBA8_UINT, 4, TEX_DATA_UINT},
      {"cs_image_rgba16ui", 0x03, GPU_FMT_RGBA16_UINT, 8, TEX_DATA_UINT},    {"cs_image_rgba16i", 0x03, GPU_FMT_RGBA16_SINT, 8, TEX_DATA_SINT},
      {"cs_image_r32ui", 0x0f, GPU_FMT_R32_UINT, 4, TEX_DATA_UINT},          {"cs_image_rg32f", 0x04, GPU_FMT_RG32_FLOAT, 8, TEX_DATA_FLOAT},
      {"cs_image_r11g11b10f", 0x21, GPU_FMT_RG11B10_UFLOAT, 4, TEX_DATA_FLOAT}, {"cs_image_rg16f", 0x0c, GPU_FMT_RG16_FLOAT, 4, TEX_DATA_FLOAT},
      {"cs_image_r8", 0x1d, GPU_FMT_R8_UNORM, 1, TEX_DATA_UNORM},
  };
  const uint32_t block[3] = {8, 8, 4}, grid[3] = {2, 2, 2};
  const uint32_t volume = 0x123u, flat = 0x456u;
  const uint64_t code[] = {
      S2R(0, SR_TID_X), S2R(4, SR_CTAID_X), SHL_I(4, 4, 3), IADD_R(0, 0, 4),                /* x */
      S2R(1, SR_TID_X + 1u), S2R(4, SR_CTAID_X + 1u), SHL_I(4, 4, 3), IADD_R(1, 1, 4),      /* y */
      S2R(2, SR_TID_X + 2u), S2R(4, SR_CTAID_X + 2u), SHL_I(4, 4, 2), IADD_R(2, 2, 4),      /* z */
      SHL_I(4, 1, 4), IADD_R(5, 0, 4), SHL_I(4, 2, 8), IADD_R(4, 5, 4), SHL_I(4, 4, 4), SHL_I(5, 5, 4),
      IADD_C_CC(6, 4, 0, SSBO_DESC), IADD_C_X(7, 0, SSBO_DESC + 4u), LDG_E(LDST_128, 8, 6, 0),
      IADD_C_CC(6, 5, 0, SSBO_DESC), IADD_C_X(7, 0, SSBO_DESC + 4u), LDG_E(LDST_128, 12, 6, 0), DEPBAR(),
      MOV32I(16, volume), MOV32I(17, flat), SUST_P(8, 0, 16, SUST_P_3D, 0xfu), SUST_P(12, 0, 17, SUST_P_2D, 0xfu), EXIT()};
  for (uint32_t i = 0; i < sizeof(k_formats) / sizeof(k_formats[0]); i++) {
    reset_inputs(90u + i);
    if (k_formats[i].type == TEX_DATA_UINT || k_formats[i].type == TEX_DATA_SINT) /* some in range, some not */
      for (uint32_t w = 0; w < WINDOW_BYTES / 4u; w++) {
        const uint32_t v = w % 3u ? w % 5u ? w * 7u % 300u : 0u - w % 200u : w * 0x9e3779b9u;
        memcpy(g_window[0] + 4u * w, &v, 4);
      }
    build(code, sizeof(code) / sizeof(code[0]));
    g_image_count = 2;
    g_image_stores = 2;
    g_image_of[0] = 0;
    g_image_of[1] = 1;
    for (uint32_t k = 0; k < g_image_count; k++) {
      Store_Image *image = &g_images[k];
      memset(image, 0, sizeof(*image));
      image->handle = k ? flat : volume;
      image->format = k_formats[i].format;
      image->gpu_format = k_formats[i].gpu_format;
      image->texel_bytes = k_formats[i].texel_bytes;
      image->type = k_formats[i].type;
      image->width = 13;
      image->height = 11;
      image->layers = k ? 1u : 7u;
    }
    finish(k_formats[i].name, block, grid, 0, 0);
    CHECK(strstr(g_text, "var image0: texture_storage_2d_array<") && strstr(g_text, "var image1: texture_storage_2d_array<"));
  }
  /* Beside a texture with a sampler of its own (as Kirby's fog has): one
   * more vector, sampled at each texel and stored. */
  reset_inputs(120);
  g_tex_slot = 1u;
  g_cbuf_used |= 2u;
  const uint64_t sampled[] = {S2R(0, SR_TID_X), S2R(1, SR_TID_X + 1u), S2R(2, SR_TID_X + 2u), MOV32I(16, volume), MOV32I(8, 0), MOV32I(9, 0),
                              (0xd800ull << 48) | GUARD | (1ull << 53) | (4ull << 50) | (1ull << 28) | (RZ << 20) | (8ull << 8) | 10u,
                              SUST_P(10, 0, 16, SUST_P_3D, 0xfu), EXIT()};
  build(sampled, sizeof(sampled) / sizeof(sampled[0]));
  Wgsl_Program_Desc both;
  wgsl_default_desc(&g_prog, &both, WGSL_BASE_VARYINGS);
  both.stage = SM_STAGE_COMPUTE;
  both.block[0] = both.block[1] = both.block[2] = 1;
  both.window_count = 1;
  both.hw_sample_mask = 1u;
  both.image_count = both.image_stores = 1;
  both.image_format[0] = GPU_FMT_RGBA16_FLOAT;
  CHECK(wgsl_translate(&g_prog, &both, g_text, sizeof(g_text)).ok);
  const char *sampler = strstr(g_text, "var S0: sampler"), *stored = strstr(g_text, "var image0: texture_storage_2d_array<rgba16float, write>");
  CHECK(sampler && stored && !strstr(sampler + 1, "var S0") && !strstr(stored + 1, "var image0"));
  g_tex_slot = SM_CBUF_SLOTS;
  build(code, sizeof(code) / sizeof(code[0]));
  /* A store of no known image, or into a format the device cannot store, does not translate. */
  g_image_stores = 1;
  Wgsl_Program_Desc desc;
  wgsl_default_desc(&g_prog, &desc, WGSL_BASE_VARYINGS);
  desc.stage = SM_STAGE_COMPUTE;
  desc.block[0] = desc.block[1] = desc.block[2] = 1;
  desc.window_count = 1;
  desc.image_count = desc.image_stores = 1;
  desc.image_format[0] = GPU_FMT_RGBA16_FLOAT;
  CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  desc.image_stores = 2;
  CHECK(wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  const uint64_t hash = wgsl_desc_hash(&desc, &g_prog);
  desc.image_format[0] = GPU_FMT_RGBA8_UNORM;
  CHECK(wgsl_desc_hash(&desc, &g_prog) != hash);
  desc.image_format[0] = GPU_FMT_RGBA8_SRGB;
  CHECK(!wgsl_translate(&g_prog, &desc, g_text, sizeof(g_text)).ok);
  g_image_count = g_image_stores = 0;
}

int main(int argc, char **argv) {
  g_dir = argc > 1 ? argv[1] : NULL;
  structural();
  texture_writes_and_globals();
  bindless_handles();
  globals_through_copies();
  globals_past_predicate();
  globals_red_base_plus_constant();
  pixel_atomics_end();
  globals_red_past_reconvergence();
  vector_global();
  vector_uniforms();
  vector_wide();
  vector_shared_barrier();
  vector_atomic();
  vector_subgroup();
  vector_elected();
  vector_shared_atomic();
  vector_cas();
  vector_ldc_segment();
  vector_images();
  surfaces_untranslated();
  image_stores();
  for (int i = 2; i + 1 < argc && !strcmp(argv[i], "capture"); i += 2) capture_vector(argv[i + 1], (uint32_t)(i - 2) / 2u);
  for (int i = 2; i + 2 < argc && strcmp(argv[i], "capture"); i += 4) {
    const uint32_t shared_bytes = i + 3 < argc ? (uint32_t)atoi(argv[i + 3]) : 0u;
    dump_vector(argv[i], (uint32_t)atoi(argv[i + 1]), (uint32_t)atoi(argv[i + 2]), shared_bytes, (uint32_t)(i - 2) / 4u);
  }
  printf("[wgsl_compute_test] passed (%u vectors%s%s)\n", g_vectors, g_dir ? " written to " : "", g_dir ? g_dir : "");
  return 0;
}

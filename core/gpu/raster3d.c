#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 */
/**
 * Maxwell 3D reference renderer. See raster3d.h.
 *
 * Register words are B197 method byte offsets / 4 (NVIDIA clb197.h).
 */
#include "gpu/raster3d.h"

#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "common/log.h"
#include "common/timeline.h"
#include "gpu/bc_encode.h"
#include "gpu/block_linear.h"
#include "gpu/gpu_channel.h"
#include "gpu/gpu_mirror.h"
#include "gpu/gpu_records.h"
#include "gpu/gpu_stream.h"
#include "gpu/wgsl.h"

/* ---- B197 register words ------------------------------------------ */

#define REG_MANDATED_EARLY_Z 0x084u    /* SET_API_MANDATED_EARLY_Z: bit 0 */
#define REG_RASTER_ENABLE 0x0dfu
#define REG_STREAM_OUT_BUFFER 0x0e0u   /* + 8 * buffer: ENABLE, ADDRESS_A, ADDRESS_B, SIZE, LOAD_WRITE_POINTER */
#define REG_STREAM_OUT_BUFFER_STRIDE 8u
#define REG_STREAM_OUT_CONTROL 0x1c0u  /* + 4 * buffer: STREAM, COMPONENT_COUNT, STRIDE */
#define REG_STREAM_OUT_CONTROL_STRIDE 4u
#define REG_STREAM_OUTPUT 0x1d1u       /* SET_STREAM_OUTPUT: bit 0 enables */
#define REG_STREAM_OUT_LAYOUT 0xa00u   /* + 32 * buffer: one attribute word index a byte */
#define REG_STREAM_OUT_LAYOUT_STRIDE 32u
#define REG_RT 0x200u               /* + 16 * target: A, B, WIDTH, HEIGHT, FORMAT, MEMORY, LAYERS, ARRAY_PITCH */
#define REG_RT_STRIDE 16u
#define RT_WORD_MEMORY 5u           /* block width 0-3, height 4-7, depth 8-11, pitch 12, volume 16 */
#define RT_WORD_LAYERS 6u           /* layers (bits 0-15); bit 16: a volume (slices, not layers) */
#define RT_WORD_ARRAY_PITCH 7u      /* bytes from one layer to the next, in 4-byte units */
#define RT_WORD_BASE_LAYER 8u       /* SET_COLOR_TARGET_LAYER: the layer a draw's or clear's layer 0 is */
#define RT_LAYER_COUNT_MASK 0xffffu
#define RT_LAYERS_VOLUME (1u << 16)
#define RT_MEMORY_VOLUME (1u << 16) /* RT word 5 (MEMORY): the third dimension is depth (a volume), not array layers */
#define RT_ARRAY_PITCH_SHIFT 2u
#define RT_MEMORY_BLOCK_DEPTH_SHIFT 8u /* RT word 5 (MEMORY): block width 0-3, height 4-7, depth 8-11, pitch 12 */
#define BLOCK_DEPTH_LOG2_MAX 5u
#define REG_VIEWPORT 0x280u         /* + 8 * viewport: scale x/y/z, offset x/y/z, swizzle, snap */
#define VIEWPORT_WORDS 8u
enum { VIEWPORT_SCALE_X, VIEWPORT_SCALE_Y, VIEWPORT_SCALE_Z, VIEWPORT_OFFSET_X, VIEWPORT_OFFSET_Y, VIEWPORT_OFFSET_Z, VIEWPORT_SWIZZLE };
#define VIEWPORTS 16u
#define REG_VIEWPORT_SWIZZLE 0x286u /* viewport 0's swizzle (WGSL_VP_SWIZZLE layout) */
#define REG_VIEWPORT_CLIP 0x300u    /* + 4 * viewport: horizontal, vertical, min z, max z */
#define VIEWPORT_CLIP_WORDS 4u
#define REG_CLEAR_RECT_H 0x35bu
#define REG_CLEAR_RECT_V 0x35cu
#define REG_VERTEX_ARRAY_START 0x35du
#define REG_Z_CLIP_RANGE 0x35fu
#define REG_CLEAR_COLOR 0x360u
#define REG_Z_CLEAR 0x364u
#define REG_STENCIL_CLEAR 0x368u
#define REG_BACK_STENCIL_REF 0x3d5u      /* ref, write mask, func mask */
#define REG_STENCIL_ENABLE 0x4e0u
#define REG_STENCIL_FRONT 0x4e1u         /* op fail, zfail, zpass, func, ref, func mask, write mask */
#define REG_STENCIL_TWO_SIDED 0x565u
#define REG_STENCIL_BACK 0x566u          /* op fail, zfail, zpass, func */
#define REG_SCISSOR 0x380u          /* + 4 * viewport: enable, horizontal, vertical */
#define SCISSOR_STRIDE 4u
#define SCISSOR_WORDS 3u
#define REG_SINGLE_CT_WRITE 0x3e4u
#define REG_DEPTH_BOUNDS_MIN 0x3e7u /* f32, then the maximum */
#define REG_CT_MRT_ENABLE 0x3ebu
#define REG_ZT_A 0x3f8u
#define REG_ZT_B 0x3f9u
#define REG_ZT_FORMAT 0x3fau
#define REG_ZT_BLOCK 0x3fbu
#define REG_ZT_ARRAY_PITCH 0x3fcu   /* as RT_WORD_ARRAY_PITCH */
#define REG_SURFACE_CLIP_H 0x3fdu
#define REG_SURFACE_CLIP_V 0x3feu
#define REG_CLEAR_CONTROL 0x43eu
#define REG_VERTEX_ATTRIB 0x458u
#define REG_CT_SELECT 0x487u
#define REG_ZT_SIZE_A 0x48au
#define REG_ZT_SIZE_B 0x48bu
#define REG_ZT_SIZE_C 0x48cu        /* layers (bits 0-15) */
#define ZT_ARRAY_SIZE_IS_ONE (1u << 16) /* ... not an array: every layer is the one */
#define REG_SAMPLER_BINDING 0x48du
#define REG_DEPTH_TEST 0x4b3u
#define REG_BLEND_PER_TARGET 0x4b9u
#define REG_DEPTH_WRITE 0x4bau
#define REG_ALPHA_TEST 0x4bbu
#define REG_DEPTH_FUNC 0x4c3u
/* Polygon offset (SET_POLY_OFFSET_FILL, SET_SLOPE_SCALE_DEPTH_BIAS,
 * SET_DEPTH_BIAS, SET_DEPTH_BIAS_CLAMP): shadow passes push their depth
 * away so the lit pass's compare does not hit the surface itself. */
#define REG_POLY_OFFSET_FILL 0x372u
#define REG_SLOPE_SCALE_DEPTH_BIAS 0x55bu
#define REG_DEPTH_BIAS 0x56fu
#define REG_RT_LAYER 0x573u         /* SET_RT_LAYER: the draw's layer (bits 0-15) unless ... */
#define RT_LAYER_FROM_PROGRAM (1u << 16) /* ... the last vertex stage names it */
#define REG_ZT_LAYER 0x5e7u         /* SET_ZT_LAYER, as RT_WORD_BASE_LAYER */
#define REG_DEPTH_BIAS_CLAMP 0x61fu
#define REG_ALPHA_REF 0x4c4u
#define REG_ALPHA_FUNC 0x4c5u
#define REG_BLEND_CONST 0x4c7u
#define REG_BLEND_COLOR_OP 0x4d0u
#define REG_BLEND_COLOR_SRC 0x4d1u
#define REG_BLEND_COLOR_DST 0x4d2u
#define REG_BLEND_ALPHA_OP 0x4d3u
#define REG_BLEND_ALPHA_SRC 0x4d4u
#define REG_BLEND_ALPHA_DST 0x4d6u
#define REG_BLEND_ENABLE 0x4d8u
#define REG_WINDOW_ORIGIN 0x4ebu
#define WINDOW_ORIGIN_LOWER_LEFT 0x1u
#define WINDOW_ORIGIN_FLIP_Y 0x10u /* swaps the facing under a positive y scale (OpenGL drivers, with a NEGATIVE_Y swizzle) */
#define REG_BASE_VERTEX 0x50du
#define REG_BASE_INSTANCE 0x50eu
#define REG_USER_CLIP_ENABLE 0x544u /* bit per user clip plane */
#define USER_CLIP_ENABLE_MASK 0xffu
#define REG_POINT_SIZE 0x546u
#define REG_POINT_SPRITE 0x548u     /* bit 0: points get coordinates (gl_PointCoord) */
#define REG_ZT_SELECT 0x54eu
#define REG_ALPHA_CONTROL 0x54fu    /* SET_ANTI_ALIAS_ALPHA_CONTROL: bit 0 alpha to coverage */
#define REG_SAMPLER_POOL 0x557u
#define TIC_INDEX_MASK 0xfffffu /* a texture handle's header index; the sampler sits above */
#define REG_TEX_HEADER_POOL 0x55du
#define REG_POINT_SPRITE_SELECT 0x581u
#define POINT_SPRITE_ORIGIN_TOP (1u << 2) /* t is 0 at the top (else the bottom) */
#define REG_PROGRAM_REGION 0x582u
#define REG_PRIMITIVE_RESTART 0x591u
#define REG_PRIMITIVE_RESTART_INDEX 0x592u
#define REG_PROVOKING_VERTEX 0x5a1u
#define REG_INDEX_BUFFER 0x5f2u     /* A hi, B lo, C/D limit, E size, F first */
#define REG_STREAM_INSTANCED 0x620u
#define REG_ATTRIBUTE_POINT_SIZE 0x644u /* bit 0: the vertex program sizes the points */
#define REG_CULL_ENABLE 0x646u
#define REG_FRONT_FACE 0x647u
#define REG_CULL_FACE 0x648u
#define CULL_FACE_FRONT 0x404u
#define CULL_FACE_BACK 0x405u
#define CULL_FACE_BOTH 0x408u
#define REG_VIEWPORT_SCALE_OFFSET 0x64bu
/* SET_VIEW_VOLUME_CLIP_CONTROL (NVIDIA's SET_VIEWPORT_CLIP_CONTROL):
 * bit 1 (PIXEL_MIN_Z) and bit 2 (PIXEL_MAX_Z) say whether a pixel past
 * the near / far plane is culled (1) or has its depth clamped (0). A
 * register never written (0) keeps clipping at both. */
#define REG_VIEW_VOLUME_CLIP_CONTROL 0x64fu
/* SET_VIEWPORT_CLIP_CONTROL, per NVIDIA's class headers: bits 11-13 pick
 * the planes geometry is clipped against; only FRUSTUM_XYZ (3) and
 * FRUSTUM_Z (5) include z. Past a plane geometry is not clipped at, bit 3
 * (PIXEL_MIN_Z) / bit 4 (PIXEL_MAX_Z) clamp the pixel's depth (1) or
 * discard it (0). Bits 1-2 are the z guardband, not a cull switch. Breath
 * of the Wild and Tears of the Kingdom draw their heightfield around the
 * player with 0x101a (x/y clip, clamp): hills above it write the near
 * depth, which is what keeps sun shafts out of BOTW's underground shrine. */
#define CLIP_CONTROL_PIXEL_MIN_Z_CLAMP (1u << 3)
#define CLIP_CONTROL_PIXEL_MAX_Z_CLAMP (1u << 4)
#define CLIP_CONTROL_GEOMETRY_SHIFT 11u
#define CLIP_CONTROL_GEOMETRY_MASK 7u
#define CLIP_GEOMETRY_FRUSTUM_XYZ 3u
#define CLIP_GEOMETRY_FRUSTUM_Z 5u
#define REG_USER_CLIP_OP 0x650u     /* 4 bits per plane: bit 0 culls (whole primitives), else clips */
#define USER_CLIP_OP_SHIFT 4u
#define REG_DEPTH_BOUNDS_TEST 0x66fu /* bit 0 */
#define REG_CT_WRITE 0x680u
#define REG_STREAM 0x700u           /* + 4j: format, address hi, lo, frequency */
#define REG_BLEND_TARGET 0x780u     /* + 8j: separate, color op/src/dst, alpha op/src/dst */
#define REG_STREAM_LIMIT 0x7c0u
#define REG_PIPELINE 0x800u         /* + 16j: shader, program, -, regs, binding */
#define REG_PIPELINE_STRIDE 16u
#define REG_BINDLESS_TEXTURE 0x982u

#define PIPELINE_STAGES 6u
#define MAX_TARGETS 8u
#define TARGET_HEIGHT_MASK 0x1ffffu
#define SPAN_MIN_PIXELS 1024 /* bounding box at which a blend table pays off */
#define SUBPIXEL_BITS 8
#define SUBPIXEL_ONE (1 << SUBPIXEL_BITS)
#define GUARD_BAND 4096.0f          /* clip-space x/y limit, in w units */
#define GUARD_BAND_WINDOW 65536.0f  /* the same for positions given in pixels */
#define FIXED_CLIP_PLANES 7u        /* plane_distance's own; user clip plane k is FIXED_CLIP_PLANES + k */
#define MAX_POLY 20u                /* a triangle's corners, and one more per clip plane */
#define VERTEX_CACHE 1024u /* direct-mapped by index; covers a prefetched chunk */
#define INDEX_BATCH 1024u
#define TRIANGLE_INDICES 3u
#define CBUF_SLOT_BYTES 0x10000u
#define CBUF_READ_PAGE 0x1000u /* a guest page: a constant buffer outrunning readable memory binds what precedes the gap */
#define MAX_VARYINGS (SM_ATTR_GENERIC_COUNT * 4u)
/* A vertex's words: the generic outputs, then the point coordinates its
 * corner of a point has (draw_point). */
#define POINT_COORD_WORD MAX_VARYINGS
#define VERTEX_WORDS (MAX_VARYINGS + 2u)
#define VERTEX_VECTORS (SM_ATTR_GENERIC_COUNT + 1u)
#define TOPOLOGY_POINTS 0u
#define TOPOLOGY_LINES 1u
#define TOPOLOGY_LINE_LOOP 2u
#define TOPOLOGY_LINE_STRIP 3u
#define TOPOLOGY_TRIANGLES 4u
#define TOPOLOGY_TRIANGLE_STRIP 5u
#define TOPOLOGY_TRIANGLE_FAN 6u
#define TOPOLOGY_QUADS 7u
#define TOPOLOGY_QUAD_STRIP 8u
#define TOPOLOGY_POLYGON 9u

static float f32(uint32_t v) {
  float f;
  memcpy(&f, &v, sizeof(f));
  return f;
}

static uint32_t u32f(float f) {
  uint32_t v;
  memcpy(&v, &f, sizeof(v));
  return v;
}

static uint64_t addr40(uint32_t hi, uint32_t lo) { return ((uint64_t)(hi & 0xffu) << 32) | lo; }

static float g_unorm8[256]; /* byte -> [0,1] */

static float clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }

/* ---- storage ------------------------------------------------------ */

#define STAGING_OFFSET 0u
#define SURFACE_OFFSET(i) (RASTER_MAX_SURFACE_BYTES * (1u + (i)))
#define PROGRAMS_OFFSET (RASTER_MAX_SURFACE_BYTES * (1u + RASTER_SURFACES))
#define GPU_ROWS_OFFSET (STAGING_OFFSET + RASTER_MAX_GPU_TARGET_BYTES) /* over the software surfaces */
_Static_assert(GPU_ROWS_OFFSET + GPU_READBACK_PIXELS + RASTER_MAX_GPU_TARGET_BYTES <= PROGRAMS_OFFSET, "GPU mode's target buffers outgrow the software surfaces");
#define PROGRAM_BYTES_OFFSET (PROGRAMS_OFFSET + sizeof(Raster3d_Program) * RASTER_PROGRAMS)
#define TEXTURE_POOL_OFFSET (PROGRAM_BYTES_OFFSET + RASTER_PROGRAM_READ_BYTES)
#define TEXTURE_RAW_OFFSET (TEXTURE_POOL_OFFSET + RASTER_TEXTURE_POOL_BYTES)
#define CBUF_OFFSET (TEXTURE_RAW_OFFSET + RASTER_TEXTURE_RAW_BYTES)
#define CBUF_BYTES ((size_t)2 * SM_CBUF_SLOTS * CBUF_SLOT_BYTES)
#define THREAD_OFFSET (CBUF_OFFSET + CBUF_BYTES)
#define THREAD_BYTES ((sizeof(Sm_Thread) + 63u) & ~(size_t)63u)
#define GPU_SHADERS_OFFSET (THREAD_OFFSET + THREAD_BYTES * WORKERS_MAX)
#define GPU_SHADERS_BYTES (((sizeof(Raster3d_Gpu_Shader) * RASTER_GPU_SHADERS) + 63u) & ~(size_t)63u)
#define GPU_WGSL_OFFSET (GPU_SHADERS_OFFSET + GPU_SHADERS_BYTES)
#define GPU_WGSL_STORAGE ((size_t)1 << 20)
#define GPU_VERTICES_OFFSET (GPU_WGSL_OFFSET + GPU_WGSL_STORAGE)
#define GPU_VERTICES_STORAGE ((size_t)768 * 1024)
#define GPU_DATA_OFFSET (GPU_VERTICES_OFFSET + GPU_VERTICES_STORAGE)
/* Both stages' constant buffers (a GPU vertex stage reads its own). */
/* Global memory a GPU vertex program reads (wgsl_find_globals) is copied
 * into the draw's data, all buffers together at most this many bytes. */
#define GPU_GLOBAL_BYTES (256u << 10)
#define RASTER_GLOBALS_UNKNOWN 0u /* Raster3d_Program.globals_state */
#define RASTER_GLOBALS_NONE 1u
#define RASTER_GLOBALS_FOUND 2u
#define RASTER_GLOBALS_REFUSED 3u
#define RASTER_HANDLES_UNKNOWN 0u /* Raster3d_Program.handles_state */
#define RASTER_HANDLES_TRACED 1u  /* every bindless handle is a constant-buffer word */
#define RASTER_HANDLES_REFUSED 2u /* one is not: the draw's first triangle is shaded for them */
#define RASTER_IMAGE_UNKNOWN 0u /* Raster3d_Program.image_state */
#define RASTER_IMAGE_NONE 1u
#define RASTER_IMAGE_ONE 2u /* every image instruction stores a word in one image, its handle a constant-buffer word */
#define GPU_DATA_STORAGE                                                                                           \
  (((size_t)WGSL_DRAW_CONSTANT_WORDS + (size_t)2u * SM_CBUF_SLOTS * (CBUF_SLOT_BYTES / 4u) + 2u) * 4u +            \
   GPU_GLOBAL_BYTES + 2u * 4u * WGSL_MAX_GLOBALS * 4u)
#define GPU_POOL_OFFSET ((GPU_DATA_OFFSET + GPU_DATA_STORAGE + 63u) & ~(size_t)63u)
#define READBACK_OFFSET ((GPU_POOL_OFFSET + GPU_POOL_BYTES + 63u) & ~(size_t)63u)
/* Small targets written back (small_targets_send). */
#define SMALL_TARGET_BYTES 1024u /* the texels as the GPU keeps them */
#define SMALL_TARGET_MAX_HEIGHT 64u
#define SMALL_TARGET_GUEST_BYTES (16u << 10) /* with its block padding */
/* A larger target in plain rows (rows_targets_send). Breath of the Wild's
 * CPU reads a 512x512 RGBA8 one (1 MiB): the grass colours under Link,
 * which tint the blades a sword cuts; unread, they flew up black. Pokemon
 * Scarlet draws the player's enrollment photo into two 1280x720 RGBA8 ones
 * (3.5 MiB each) and compresses it on the CPU: under a 1 MiB limit the
 * photo on the application form was black. */
#define ROWS_SLOT_BYTES RASTER_READBACK_BYTES
/* The largest: it fills slots in a row (a 1920x1080 RGBA8 one two). */
#define ROWS_TARGET_BYTES ((size_t)RASTER_ROWS_SLOTS_MAX * RASTER_READBACK_BYTES)
#define ROWS_TARGET_LAG 1u /* frames its answer may take */
/* One over this many texel bytes not drawn the frame before (a photo, not
 * a map redrawn every frame) is waited for at the fence of the submission
 * that drew it: Scarlet's CPU reads the photo right after that fence. */
#define ROWS_WAIT_BYTES (1u << 20)
#define SMALL_TARGET_STRIDE (GPU_READBACK_PIXELS + SMALL_TARGET_BYTES + 56u) /* a multiple of 64 */
#define SMALL_READBACK_OFFSET ((READBACK_OFFSET + GPU_READBACK_PIXELS + RASTER_READBACK_BYTES + 63u) & ~(size_t)63u)
#define SMALL_READBACK_STORAGE ((size_t)RASTER_SMALL_READBACKS * SMALL_TARGET_STRIDE)
#define ROWS_TARGET_STRIDE (GPU_READBACK_PIXELS + ROWS_SLOT_BYTES + 56u) /* a multiple of 64 */
#define ROWS_READBACK_OFFSET (SMALL_READBACK_OFFSET + SMALL_READBACK_STORAGE)
#define ROWS_READBACK_STORAGE ((size_t)RASTER_ROWS_READBACKS * ROWS_TARGET_STRIDE)
/* The layer the current draw renders into (raster3d_draw's layered draws;
 * 0 otherwise): the pixel program's layer input on the GPU. */
static uint32_t g_draw_layer;

/* Targets a compute program running on the CPU samples (compute_read_back). */
#define COMPUTE_TARGET_BYTES (((size_t)1 << 20) + ((size_t)64 << 10)) /* 736x720 Z16: Tears of the Kingdom's ground */
#define COMPUTE_TARGET_LAG 1u /* frames its texels may be old */
#define COMPUTE_TARGET_STRIDE (GPU_READBACK_PIXELS + COMPUTE_TARGET_BYTES + 56u) /* a multiple of 64 */
#define COMPUTE_READBACK_OFFSET (ROWS_READBACK_OFFSET + ROWS_READBACK_STORAGE)
#define COMPUTE_READBACK_STORAGE ((size_t)RASTER_COMPUTE_READBACKS * COMPUTE_TARGET_STRIDE)
#define STORAGE_BYTES (COMPUTE_READBACK_OFFSET + COMPUTE_READBACK_STORAGE + 64u)

size_t raster3d_storage_bytes(void) { return STORAGE_BYTES; }

static void cbuf_held_reset(void);

void raster3d_init(Raster3d *r, uint8_t *storage, size_t bytes) {
  memset(r, 0, sizeof(*r));
  cbuf_held_reset(); /* a new renderer counts submissions from 0 again */
  r->gpu_surface_budget = RASTER_GPU_SURFACE_BUDGET;
  if (!storage || bytes < STORAGE_BYTES) return;
  /* Align the base for the structs carved out of it. */
  const uintptr_t base = ((uintptr_t)storage + 63u) & ~(uintptr_t)63u;
  uint8_t *s = (uint8_t *)base;
  r->staging = s + STAGING_OFFSET;
  r->gpu_rows = s + GPU_ROWS_OFFSET;
  for (uint32_t i = 0; i < RASTER_SURFACES; i++) r->surfaces[i].pixels = s + SURFACE_OFFSET(i);
  r->programs = (Raster3d_Program *)(void *)(s + PROGRAMS_OFFSET);
  for (uint32_t i = 0; i < RASTER_PROGRAMS; i++) r->programs[i].valid = false;
  r->program_bytes = s + PROGRAM_BYTES_OFFSET;
  r->texture_pool = s + TEXTURE_POOL_OFFSET;
  r->texture_raw = s + TEXTURE_RAW_OFFSET;
  r->cbuf_data = s + CBUF_OFFSET;
  for (uint32_t i = 0; i < WORKERS_MAX; i++) r->band_threads[i] = (Sm_Thread *)(void *)(s + THREAD_OFFSET + THREAD_BYTES * i);
  r->thread = r->band_threads[0];
  r->gpu_shaders = (Raster3d_Gpu_Shader *)(void *)(s + GPU_SHADERS_OFFSET);
  memset(r->gpu_shaders, 0, GPU_SHADERS_BYTES);
  r->gpu_wgsl = (char *)(s + GPU_WGSL_OFFSET);
  r->gpu_vertices = s + GPU_VERTICES_OFFSET;
  r->gpu_data = (uint32_t *)(void *)(s + GPU_DATA_OFFSET);
  r->gpu_pool = (uint32_t *)(void *)(s + GPU_POOL_OFFSET);
  r->readback = s + READBACK_OFFSET;
  r->small_texels = s + SMALL_READBACK_OFFSET;
  r->rows_texels = s + ROWS_READBACK_OFFSET;
  r->compute_texels = s + COMPUTE_READBACK_OFFSET;
  for (uint32_t i = 0; i < 256u; i++) g_unorm8[i] = (float)i / 255.0f;
  tex_init_tables(); /* before any worker samples */
  workers_start(&r->workers, workers_default_count());
  log_info("[gpu] reference renderer: %u pixel worker(s)", r->workers.count);
  r->gpu_mipmaps = true;
  r->ready = true;
}

void raster3d_set_workers(Raster3d *r, uint32_t count) {
  if (count == r->workers.count) return;
  workers_stop(&r->workers);
  workers_start(&r->workers, count);
}

void raster3d_shutdown(Raster3d *r) { workers_stop(&r->workers); }

void raster3d_restart_workers_after_fork(Raster3d *r) {
  r->workers.impl = NULL; /* the parent's: no threads here to join */
  r->workers.count = 1u;
  workers_start(&r->workers, workers_default_count());
}

void raster3d_begin_submission(Raster3d *r) {
  if (!r->ready) return;
  r->submission++; /* programs re-validate on first use in a submission; textures per frame (raster3d_end_frame) */
}

/* The address a draw or clear writes: its first colour target, else its
 * depth target (0: none). */
static uint64_t frame_target(const uint32_t *regs, uint32_t mrt) {
  if ((regs[REG_CT_SELECT] & 0xfu) > mrt) {
    const uint32_t *rt = regs + REG_RT + ((regs[REG_CT_SELECT] >> (4u + 3u * mrt)) & 7u) * REG_RT_STRIDE;
    return addr40(rt[0], rt[1]);
  }
  return (regs[REG_ZT_SELECT] & 1u) ? addr40(regs[REG_ZT_A], regs[REG_ZT_B]) : 0;
}

/* Frame skip (raster3d_set_skip): whether to drop a draw or clear into
 * `target`. A drawn frame notes its targets; a skipped one drops only
 * those the last drawn frame drew. */
static bool frame_skips(Raster3d *r, uint64_t target) {
  if (!target) return r->skip_draws;
  const uint32_t set = r->skip_draws ? 1u : 0u;
  for (uint32_t i = 0; i < r->frame_target_count[set]; i++)
    if (r->frame_targets[set][i] == target) return r->skip_draws;
  if (!r->skip_draws && r->frame_target_count[0] < RASTER_FRAME_TARGETS)
    r->frame_targets[0][r->frame_target_count[0]++] = target;
  return false;
}

void raster3d_set_skip(Raster3d *r, bool skip) {
  if (!r) return;
  if (!r->skip_draws) { /* a drawn frame ended: its targets are the ones to skip */
    memcpy(r->frame_targets[1], r->frame_targets[0], sizeof(r->frame_targets[0]));
    r->frame_target_count[1] = r->frame_target_count[0];
    r->frame_target_count[0] = 0;
  }
  r->skip_draws = skip;
}

/* A frame's textures are checked: the next one's watch budget is its time
 * (RASTER_TEXTURE_WATCH_BYTES_PER_US). */
static void end_texture_epoch(Raster3d *r) {
  r->texture_epoch++;
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  const uint64_t us = (uint64_t)now.tv_sec * 1000000u + (uint64_t)now.tv_nsec / 1000u, length = us - r->frame_end_us;
  r->frame_end_us = us;
  r->frame_us = r->fixed_frame_us ? r->fixed_frame_us
                                  : length < RASTER_TEXTURE_WATCH_US_MAX ? (uint32_t)length : RASTER_TEXTURE_WATCH_US_MAX;
  r->watched_bytes_last = r->watched_bytes;
  r->watched_bytes = 0;
}

uint32_t raster3d_end_frame(Raster3d *r) {
  if (r && r->ready && r->on_frame_end) r->on_frame_end(r->on_frame_end_user, r);
  if (r && r->ready) end_texture_epoch(r);
  return r ? r->linear_asked : 0u;
}

/* ---- colour formats ----------------------------------------------- */

typedef enum Color_Kind { KIND_UNORM, KIND_SNORM, KIND_UINT, KIND_SINT, KIND_FLOAT, KIND_SRGB, KIND_R11G11B10F } Color_Kind;

#define CH_PAD 4u

typedef struct Color_Format {
  uint8_t format;
  uint8_t bytes;
  uint8_t kind;
  uint8_t count;
  uint8_t channel[4]; /* low bits first; CH_PAD = unused padding */
  uint8_t bits[4];
} Color_Format;

static const Color_Format k_color_formats[] = {
    {0xC0, 16, KIND_FLOAT, 4, {0, 1, 2, 3}, {32, 32, 32, 32}}, {0xC1, 16, KIND_SINT, 4, {0, 1, 2, 3}, {32, 32, 32, 32}},
    {0xC2, 16, KIND_UINT, 4, {0, 1, 2, 3}, {32, 32, 32, 32}}, {0xC3, 16, KIND_FLOAT, 4, {0, 1, 2, CH_PAD}, {32, 32, 32, 32}},
    {0xC4, 16, KIND_SINT, 4, {0, 1, 2, CH_PAD}, {32, 32, 32, 32}}, {0xC5, 16, KIND_UINT, 4, {0, 1, 2, CH_PAD}, {32, 32, 32, 32}},
    {0xC6, 8, KIND_UNORM, 4, {0, 1, 2, 3}, {16, 16, 16, 16}}, {0xC7, 8, KIND_SNORM, 4, {0, 1, 2, 3}, {16, 16, 16, 16}},
    {0xC8, 8, KIND_SINT, 4, {0, 1, 2, 3}, {16, 16, 16, 16}}, {0xC9, 8, KIND_UINT, 4, {0, 1, 2, 3}, {16, 16, 16, 16}},
    {0xCA, 8, KIND_FLOAT, 4, {0, 1, 2, 3}, {16, 16, 16, 16}}, {0xCB, 8, KIND_FLOAT, 2, {0, 1}, {32, 32}},
    {0xCC, 8, KIND_SINT, 2, {0, 1}, {32, 32}}, {0xCD, 8, KIND_UINT, 2, {0, 1}, {32, 32}},
    {0xCE, 8, KIND_FLOAT, 4, {0, 1, 2, CH_PAD}, {16, 16, 16, 16}}, {0xCF, 4, KIND_UNORM, 4, {2, 1, 0, 3}, {8, 8, 8, 8}},
    {0xD0, 4, KIND_SRGB, 4, {2, 1, 0, 3}, {8, 8, 8, 8}}, {0xD1, 4, KIND_UNORM, 4, {0, 1, 2, 3}, {10, 10, 10, 2}},
    {0xD2, 4, KIND_UINT, 4, {0, 1, 2, 3}, {10, 10, 10, 2}}, {0xD5, 4, KIND_UNORM, 4, {0, 1, 2, 3}, {8, 8, 8, 8}},
    {0xD6, 4, KIND_SRGB, 4, {0, 1, 2, 3}, {8, 8, 8, 8}}, {0xD7, 4, KIND_SNORM, 4, {0, 1, 2, 3}, {8, 8, 8, 8}},
    {0xD8, 4, KIND_SINT, 4, {0, 1, 2, 3}, {8, 8, 8, 8}}, {0xD9, 4, KIND_UINT, 4, {0, 1, 2, 3}, {8, 8, 8, 8}},
    {0xDA, 4, KIND_UNORM, 2, {0, 1}, {16, 16}}, {0xDB, 4, KIND_SNORM, 2, {0, 1}, {16, 16}},
    {0xDC, 4, KIND_SINT, 2, {0, 1}, {16, 16}}, {0xDD, 4, KIND_UINT, 2, {0, 1}, {16, 16}},
    {0xDE, 4, KIND_FLOAT, 2, {0, 1}, {16, 16}}, {0xDF, 4, KIND_UNORM, 4, {2, 1, 0, 3}, {10, 10, 10, 2}},
    {0xE0, 4, KIND_R11G11B10F, 3, {0, 1, 2}, {11, 11, 10}},
    {0xE3, 4, KIND_SINT, 1, {0}, {32}}, {0xE4, 4, KIND_UINT, 1, {0}, {32}}, {0xE5, 4, KIND_FLOAT, 1, {0}, {32}},
    {0xE6, 4, KIND_UNORM, 4, {2, 1, 0, CH_PAD}, {8, 8, 8, 8}}, {0xE7, 4, KIND_SRGB, 4, {2, 1, 0, CH_PAD}, {8, 8, 8, 8}},
    {0xE8, 2, KIND_UNORM, 3, {2, 1, 0}, {5, 6, 5}}, {0xE9, 2, KIND_UNORM, 4, {2, 1, 0, 3}, {5, 5, 5, 1}},
    {0xEA, 2, KIND_UNORM, 2, {0, 1}, {8, 8}}, {0xEB, 2, KIND_SNORM, 2, {0, 1}, {8, 8}},
    {0xEC, 2, KIND_SINT, 2, {0, 1}, {8, 8}}, {0xED, 2, KIND_UINT, 2, {0, 1}, {8, 8}},
    {0xEE, 2, KIND_UNORM, 1, {0}, {16}}, {0xEF, 2, KIND_SNORM, 1, {0}, {16}}, {0xF0, 2, KIND_SINT, 1, {0}, {16}},
    {0xF1, 2, KIND_UINT, 1, {0}, {16}}, {0xF2, 2, KIND_FLOAT, 1, {0}, {16}},
    {0xF3, 1, KIND_UNORM, 1, {0}, {8}}, {0xF4, 1, KIND_SNORM, 1, {0}, {8}}, {0xF5, 1, KIND_SINT, 1, {0}, {8}},
    {0xF6, 1, KIND_UINT, 1, {0}, {8}}, {0xF7, 1, KIND_UNORM, 1, {3}, {8}},
    {0xF8, 2, KIND_UNORM, 4, {2, 1, 0, CH_PAD}, {5, 5, 5, 1}}, {0xF9, 4, KIND_UNORM, 4, {0, 1, 2, CH_PAD}, {8, 8, 8, 8}},
    {0xFA, 4, KIND_SRGB, 4, {0, 1, 2, CH_PAD}, {8, 8, 8, 8}}, {0xFB, 2, KIND_UNORM, 4, {2, 1, 0, CH_PAD}, {5, 5, 5, 1}},
    {0xFC, 2, KIND_UNORM, 4, {2, 1, 0, CH_PAD}, {5, 5, 5, 1}}, {0xFD, 4, KIND_UNORM, 4, {2, 1, 0, CH_PAD}, {8, 8, 8, 8}},
    {0xFE, 4, KIND_UNORM, 4, {2, 1, 0, CH_PAD}, {8, 8, 8, 8}}, {0xFF, 4, KIND_FLOAT, 1, {0}, {32}},
};

static const Color_Format *color_format(uint32_t format) {
  for (uint32_t i = 0; i < sizeof(k_color_formats) / sizeof(k_color_formats[0]); i++)
    if (k_color_formats[i].format == format) return &k_color_formats[i];
  return NULL;
}

/* Zeta formats (SET_ZT_FORMAT). */
#define ZT_ZF32 0x0Au
#define ZT_Z16 0x13u
#define ZT_Z24S8 0x14u
#define ZT_X8Z24 0x15u
#define ZT_S8Z24 0x16u
#define ZT_V8Z24 0x18u
#define ZT_ZF32_X24S8 0x19u
#define ZT_S8 0x17u
#define ZT_NO_STENCIL 0xffu

static uint32_t zeta_bytes(uint32_t format) {
  switch (format) {
  case ZT_S8: return 1;
  case ZT_Z16: return 2;
  case ZT_ZF32_X24S8: return 8;
  case ZT_ZF32: case ZT_Z24S8: case ZT_X8Z24: case ZT_S8Z24: case ZT_V8Z24: return 4;
  default: return 0;
  }
}

/* The smallest depth step the format resolves near `z` (the polygon
 * offset's unit): fixed for UNORM depth, one mantissa step of the largest
 * depth for float depth. */
#define DEPTH_UNORM16_BITS 16
#define DEPTH_UNORM24_BITS 24
#define FLOAT_MANTISSA_BITS 23
static float depth_resolution(uint32_t format, float z) {
  switch (format) {
  case ZT_Z16: return ldexpf(1.0f, -DEPTH_UNORM16_BITS);
  case ZT_ZF32: case ZT_ZF32_X24S8: {
    int exponent = 0;
    (void)frexpf(z, &exponent);
    return ldexpf(1.0f, exponent - 1 - FLOAT_MANTISSA_BITS);
  }
  default: return ldexpf(1.0f, -DEPTH_UNORM24_BITS);
  }
}

static float read_depth(uint32_t format, const uint8_t *p) {
  uint32_t v = 0;
  switch (format) {
  case ZT_Z16: memcpy(&v, p, 2); return (float)v / 65535.0f;
  case ZT_Z24S8: memcpy(&v, p, 4); return (float)(v >> 8) / 16777215.0f;
  case ZT_ZF32: case ZT_ZF32_X24S8: memcpy(&v, p, 4); return f32(v);
  default: memcpy(&v, p, 4); return (float)(v & 0xffffffu) / 16777215.0f;
  }
}

static void write_depth(uint32_t format, uint8_t *p, float z) {
  uint32_t v = 0;
  z = clamp01(z);
  switch (format) {
  case ZT_Z16: v = (uint32_t)lrintf(z * 65535.0f); memcpy(p, &v, 2); return;
  case ZT_Z24S8: memcpy(&v, p, 4); v = (v & 0xffu) | ((uint32_t)lrintf(z * 16777215.0f) << 8); memcpy(p, &v, 4); return;
  case ZT_ZF32: case ZT_ZF32_X24S8: v = u32f(z); memcpy(p, &v, 4); return;
  default: memcpy(&v, p, 4); v = (v & 0xff000000u) | ((uint32_t)lrintf(z * 16777215.0f) & 0xffffffu); memcpy(p, &v, 4); return;
  }
}

/* Byte of a zeta texel holding stencil, or ZT_NO_STENCIL. */
static uint32_t stencil_byte(uint32_t format) {
  switch (format) {
  case ZT_Z24S8: case ZT_S8: return 0;
  case ZT_S8Z24: return 3;
  case ZT_ZF32_X24S8: return 4;
  default: return ZT_NO_STENCIL;
  }
}

/* Stencil operations, OGL and D3D enums (NVB197_SET_STENCIL_OP_*). */
static uint8_t stencil_apply(uint32_t op, uint8_t value, uint8_t ref) {
  switch (op) {
  case 0x0000: case 2: return 0;                                     /* ZERO */
  case 0x1e01: case 3: return ref;                                   /* REPLACE */
  case 0x1e02: case 4: return value == 0xffu ? value : (uint8_t)(value + 1u); /* INCR_SAT */
  case 0x1e03: case 5: return value == 0 ? value : (uint8_t)(value - 1u);    /* DECR_SAT */
  case 0x150a: case 6: return (uint8_t)~value;                       /* INVERT */
  case 0x8507: case 7: return (uint8_t)(value + 1u);                 /* INCR (wrap) */
  case 0x8508: case 8: return (uint8_t)(value - 1u);                 /* DECR (wrap) */
  default: return value;                                             /* KEEP */
  }
}

static float half_to_float(uint32_t h) {
  const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu;
  float v;
  if (exp == 0) v = ldexpf((float)mant, -24);
  else if (exp == 31) v = mant ? NAN : INFINITY;
  else v = ldexpf((float)(mant | 0x400u), (int)exp - 25);
  return sign ? -v : v;
}

static uint32_t float_to_half(float f) {
  const uint32_t v = u32f(f);
  const uint32_t sign = (v >> 16) & 0x8000u;
  const int32_t exp = (int32_t)((v >> 23) & 0xffu) - 127 + 15;
  const uint32_t mant = v & 0x7fffffu;
  if (((v >> 23) & 0xffu) == 0xffu) return sign | 0x7c00u | (mant ? 0x200u : 0u);
  if (exp >= 31) return sign | 0x7c00u;
  if (exp <= 0) {
    if (exp < -10) return sign;
    const uint32_t m = mant | 0x800000u;
    return sign | (m >> (uint32_t)(14 - exp));
  }
  return sign | ((uint32_t)exp << 10) | (mant >> 13);
}

static float srgb_encode(float c) {
  c = clamp01(c);
  return c <= 0.0031308f ? c * 12.92f : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

static float srgb_decode(float c) { return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f); }

/* n (<= 32) bits starting at bit `bit` of a little-endian byte string. */
static uint64_t bits_at(const uint8_t *p, uint32_t bit, uint32_t n) {
  if ((bit % 8u) == 0) {
    const uint8_t *b = p + bit / 8u;
    switch (n) {
    case 8: return b[0];
    case 16: return (uint64_t)b[0] | ((uint64_t)b[1] << 8);
    case 32: return (uint64_t)b[0] | ((uint64_t)b[1] << 8) | ((uint64_t)b[2] << 16) | ((uint64_t)b[3] << 24);
    default: break;
    }
  }
  /* Byte by byte over the bytes the field touches (at most five), not bit
   * by bit: 10:10:10:2 normals took 32 steps each. */
  const uint8_t *b = p + bit / 8u;
  const uint32_t shift = bit % 8u, bytes = (shift + n + 7u) / 8u;
  uint64_t v = 0;
  for (uint32_t k = 0; k < bytes; k++) v |= (uint64_t)b[k] << (8u * k);
  return (v >> shift) & ((1ull << n) - 1ull);
}

static void put_bits(uint8_t *p, uint32_t bit, uint32_t n, uint64_t v) {
  if ((bit % 8u) == 0 && (n % 8u) == 0 && n <= 32u) {
    for (uint32_t k = 0; k < n / 8u; k++) p[bit / 8u + k] = (uint8_t)(v >> (8u * k));
    return;
  }
  for (uint32_t k = 0; k < n; k++) {
    const uint32_t at = bit + k;
    if ((v >> k) & 1u) p[at / 8u] |= (uint8_t)(1u << (at % 8u));
    else p[at / 8u] &= (uint8_t)~(1u << (at % 8u));
  }
}

static bool is_unorm8x4(const Color_Format *f) {
  return f->kind == KIND_UNORM && f->bytes == 4u && f->count == 4u && f->bits[0] == 8u && f->bits[1] == 8u &&
         f->bits[2] == 8u && f->bits[3] == 8u;
}

static uint8_t to_unorm8(float v) {
  if (!(v > 0.0f)) return 0;
  if (v >= 1.0f) return 255;
  return (uint8_t)(v * 255.0f + 0.5f);
}

/* Packs a colour (floats, or integer bits for integer kinds). */
static void encode_color(const Color_Format *f, const uint32_t color[4], uint8_t *out) {
  if (is_unorm8x4(f)) {
    for (uint32_t i = 0; i < 4u; i++) out[i] = f->channel[i] == CH_PAD ? 0xffu : to_unorm8(f32(color[f->channel[i]]));
    return;
  }
  if (f->kind == KIND_R11G11B10F) {
    /* Unsigned small floats: drop to half, then trim mantissas. */
    const uint32_t r = float_to_half(fmaxf(f32(color[0]), 0.0f)) >> 4;
    const uint32_t g = float_to_half(fmaxf(f32(color[1]), 0.0f)) >> 4;
    const uint32_t b = float_to_half(fmaxf(f32(color[2]), 0.0f)) >> 5;
    const uint32_t v = (r & 0x7ffu) | ((g & 0x7ffu) << 11) | ((b & 0x3ffu) << 22);
    memcpy(out, &v, 4);
    return;
  }
  uint8_t buf[16];
  memset(buf, 0, sizeof(buf));
  uint32_t bit = 0;
  for (uint32_t i = 0; i < f->count; i++) {
    const uint32_t n = f->bits[i], ch = f->channel[i];
    uint64_t v = 0;
    if (ch != CH_PAD) {
      const uint32_t raw = color[ch];
      const uint64_t max = n >= 32u ? 0xffffffffull : ((1ull << n) - 1ull);
      switch (f->kind) {
      case KIND_UNORM: v = (uint64_t)llrintf(clamp01(f32(raw)) * (float)max); break;
      case KIND_SRGB: v = (uint64_t)llrintf((ch == 3u ? clamp01(f32(raw)) : srgb_encode(f32(raw))) * (float)max); break;
      case KIND_SNORM: {
        float x = f32(raw);
        x = x < -1.0f ? -1.0f : (x > 1.0f ? 1.0f : x);
        v = (uint64_t)(int64_t)llrintf(x * (float)(max >> 1)) & max;
        break;
      }
      case KIND_FLOAT: v = n == 32u ? raw : (n == 16u ? float_to_half(f32(raw)) : 0u); break;
      default: v = raw & max; break; /* UINT / SINT */
      }
    }
    put_bits(buf, bit, n, v);
    bit += n;
  }
  memcpy(out, buf, f->bytes);
}

static void decode_color(const Color_Format *f, const uint8_t *p, float out[4]) {
  out[0] = out[1] = out[2] = 0.0f;
  out[3] = 1.0f;
  if (is_unorm8x4(f)) {
    for (uint32_t i = 0; i < 4u; i++)
      if (f->channel[i] != CH_PAD) out[f->channel[i]] = g_unorm8[p[i]];
    return;
  }
  if (f->kind == KIND_R11G11B10F) {
    uint32_t v;
    memcpy(&v, p, 4);
    out[0] = half_to_float((v & 0x7ffu) << 4);
    out[1] = half_to_float(((v >> 11) & 0x7ffu) << 4);
    out[2] = half_to_float(((v >> 22) & 0x3ffu) << 5);
    return;
  }
  uint32_t bit = 0;
  for (uint32_t i = 0; i < f->count; i++) {
    const uint32_t n = f->bits[i], ch = f->channel[i];
    const uint64_t v = bits_at(p, bit, n);
    bit += n;
    if (ch == CH_PAD) continue;
    const uint64_t max = n >= 32u ? 0xffffffffull : ((1ull << n) - 1ull);
    switch (f->kind) {
    case KIND_UNORM: out[ch] = (float)v / (float)max; break;
    case KIND_SRGB: out[ch] = ch == 3u ? (float)v / (float)max : srgb_decode((float)v / (float)max); break;
    case KIND_SNORM: {
      const int64_t s = (int64_t)(v << (64u - n)) >> (64u - n);
      const float x = (float)s / (float)(max >> 1);
      out[ch] = x < -1.0f ? -1.0f : x;
      break;
    }
    case KIND_FLOAT: out[ch] = n == 32u ? f32((uint32_t)v) : half_to_float((uint32_t)v); break;
    default: out[ch] = f32((uint32_t)v); break;
    }
  }
}

/* ---- surfaces ----------------------------------------------------- */

typedef struct Surface_Desc {
  uint64_t address;
  uint32_t width, height;
  uint32_t format;
  uint32_t bytes_per_pixel;
  bool block_linear;
  uint32_t block_height_log2;
  uint32_t block_depth_log2; /* a 3D target's slice: its blocks lie this many GOBs deep apart */
  uint32_t pitch;
  bool depth;
} Surface_Desc;

static uint64_t surface_guest_bytes(const Surface_Desc *d) {
  if (d->block_linear)
    return block_linear_size_d(d->width * d->bytes_per_pixel, d->height, d->block_height_log2, d->block_depth_log2);
  return (uint64_t)d->pitch * d->height;
}

/* Whether a target's texels and its guest bytes fit the buffers they go through. */
static bool surface_fits(const Raster3d *r, const Surface_Desc *d) {
  const size_t limit = r->gpu ? RASTER_MAX_GPU_TARGET_BYTES : RASTER_MAX_SURFACE_BYTES;
  return surface_guest_bytes(d) <= limit && (uint64_t)d->width * d->height * d->bytes_per_pixel <= limit;
}

/* Whether a target can be drawn into. On the GPU it only passes through
 * those buffers for what guest memory has to give or get. */
static bool target_fits(const Raster3d *r, const Surface_Desc *d) {
  const uint64_t bytes = (uint64_t)d->width * d->height * d->bytes_per_pixel;
  if (r->gpu ? d->width <= RASTER_MAX_TARGET_SIDE && d->height <= RASTER_MAX_TARGET_SIDE && bytes <= RASTER_MAX_GPU_DRAW_BYTES
             : surface_fits(r, d))
    return true;
  log_limit(LOG_LIMIT_TARGET, "%s target %ux%u format 0x%x at %llx is left out of its draws and clears", d->depth ? "depth" : "colour",
            d->width, d->height, d->format, (unsigned long long)d->address);
  return false;
}

static bool color_target_desc(const Raster3d *r, const uint32_t *regs, uint32_t target, Surface_Desc *out) {
  const uint32_t *rt = regs + REG_RT + target * REG_RT_STRIDE;
  memset(out, 0, sizeof(*out));
  out->address = addr40(rt[0], rt[1]);
  out->format = rt[4] & 0xffu;
  const Color_Format *f = color_format(out->format);
  if (!out->address || !f) return false;
  out->bytes_per_pixel = f->bytes;
  out->block_linear = ((rt[5] >> 12) & 1u) == 0;
  out->block_height_log2 = (rt[5] >> 4) & 0xfu;
  /* A slice of a 3D target (Super Mario Odyssey's lighting volumes, 16
   * GOBs deep): its blocks lie apart by the block depth. */
  out->block_depth_log2 = out->block_linear ? (rt[5] >> RT_MEMORY_BLOCK_DEPTH_SHIFT) & 0xfu : 0u;
  if (out->block_depth_log2 > BLOCK_DEPTH_LOG2_MAX) out->block_depth_log2 = BLOCK_DEPTH_LOG2_MAX;
  if (out->block_linear) {
    out->width = rt[2] & 0xfffffffu;
  } else {
    out->pitch = rt[2] & 0xfffffffu;
    out->width = out->pitch / f->bytes;
  }
  out->height = rt[3] & TARGET_HEIGHT_MASK;
  if (out->block_height_log2 > 5u) out->block_height_log2 = 5u;
  if (!out->width || !out->height) return false;
  return target_fits(r, out);
}

/* Moves `d` (colour target `target`) to the layer `layer` past the
 * target's base layer: an array's layers lie ARRAY_PITCH apart, a volume's
 * slices as gpu_gather finds them (block-deep slices a GOB stack apart,
 * slabs of the block depth beyond). False past the last layer (LAYERS
 * counts from the first, not from the base). */
static bool color_layer(const uint32_t *regs, uint32_t target, uint32_t layer, Surface_Desc *d) {
  const uint32_t *rt = regs + REG_RT + target * REG_RT_STRIDE;
  layer += rt[RT_WORD_BASE_LAYER] & RT_LAYER_COUNT_MASK;
  if (!layer) return true;
  if (layer >= (rt[RT_WORD_LAYERS] & RT_LAYER_COUNT_MASK)) return false;
  /* A volume by its MEMORY word: Pokemon Scarlet renders its 32x32x32
   * grading volume with that bit set (LAYERS' bit clear) and ARRAY_PITCH
   * the whole volume's size; as array layers its slices landed past the
   * volume. */
  if ((rt[RT_WORD_LAYERS] & RT_LAYERS_VOLUME) || (rt[RT_WORD_MEMORY] & RT_MEMORY_VOLUME)) {
    if (!d->block_linear) return false;
    const uint32_t depth_log2 = d->block_depth_log2;
    d->address += ((uint64_t)(layer & ((1u << depth_log2) - 1u)) * BLOCK_LINEAR_GOB_BYTES << d->block_height_log2) +
                  (uint64_t)(layer >> depth_log2) *
                      (block_linear_size(d->width * d->bytes_per_pixel, d->height, d->block_height_log2) << depth_log2);
  } else {
    d->address += (uint64_t)layer * ((uint64_t)rt[RT_WORD_ARRAY_PITCH] << RT_ARRAY_PITCH_SHIFT);
  }
  return true;
}

/* CLEAR_SURFACE's target: colour target `target`'s layer from bits 10-25
 * (the target is an array of LAYERS layers ARRAY_PITCH apart). Mario Kart
 * 8 Deluxe accumulates light into a two-layer array and clears each layer
 * by itself; clearing layer 0 for both left layer 1's light adding up every
 * frame until the storm in Cloudtop Cruise turned white. A layer past the
 * last clears nothing. */
#define CLEAR_LAYER_SHIFT 10u
#define CLEAR_LAYER_MASK 0xffffu
/* CLEAR_COMPONENTS: bits 2-5 name the red, green, blue and alpha a clear
 * writes, and they alone - the colour write masks (CT_WRITE) are the
 * draws'. Super Mario Odyssey clears its particle buffer whole with
 * CT_WRITE still red only from the pass before; masked, green and blue
 * kept every earlier frame's smoke, which came out cyan. */
#define CLEAR_COMPONENTS_SHIFT 2u
#define CLEAR_COMPONENTS_MASK 0xfu
static bool clear_target_desc(const Raster3d *r, const uint32_t *regs, uint32_t target, uint32_t clear, Surface_Desc *out) {
  return color_target_desc(r, regs, target, out) && color_layer(regs, target, (clear >> CLEAR_LAYER_SHIFT) & CLEAR_LAYER_MASK, out);
}

static bool zeta_desc(const Raster3d *r, const uint32_t *regs, Surface_Desc *out) {
  memset(out, 0, sizeof(*out));
  if (!(regs[REG_ZT_SELECT] & 1u)) return false;
  out->address = addr40(regs[REG_ZT_A], regs[REG_ZT_B]);
  out->format = regs[REG_ZT_FORMAT] & 0x1fu;
  out->bytes_per_pixel = zeta_bytes(out->format);
  out->block_linear = true;
  out->block_height_log2 = (regs[REG_ZT_BLOCK] >> 4) & 0xfu;
  if (out->block_height_log2 > 5u) out->block_height_log2 = 5u;
  out->width = regs[REG_ZT_SIZE_A] & 0xfffffffu;
  out->height = regs[REG_ZT_SIZE_B] & TARGET_HEIGHT_MASK;
  out->depth = true;
  if (!out->address || !out->bytes_per_pixel || !out->width || !out->height) return false;
  return target_fits(r, out);
}

/* color_layer for the depth target. */
static bool zeta_layer(const uint32_t *regs, uint32_t layer, Surface_Desc *d) {
  const uint32_t size = regs[REG_ZT_SIZE_C];
  layer += regs[REG_ZT_LAYER] & RT_LAYER_COUNT_MASK;
  if (!layer || (size & ZT_ARRAY_SIZE_IS_ONE)) return true;
  if (layer >= (size & RT_LAYER_COUNT_MASK)) return false;
  d->address += (uint64_t)layer * ((uint64_t)regs[REG_ZT_ARRAY_PITCH] << RT_ARRAY_PITCH_SHIFT);
  return true;
}

/* CLEAR_SURFACE's depth target (clear_target_desc). */
static bool clear_zeta_desc(const Raster3d *r, const uint32_t *regs, uint32_t clear, Surface_Desc *out) {
  return zeta_desc(r, regs, out) && zeta_layer(regs, (clear >> CLEAR_LAYER_SHIFT) & CLEAR_LAYER_MASK, out);
}

static void surface_write_back(Raster3d *r, Raster3d_Surface *s, const Gpu_Memory *mem) {
  if (!s->in_use || !s->dirty) return;
  const uint32_t row = s->width * s->bytes_per_pixel;
  if (s->block_linear) {
    /* Keep the padding the guest had: start from its bytes when known. */
    if (s->block_depth_log2 && !mem->read(mem->user, s->address, r->staging, s->guest_bytes)) return; /* the other slices */
    pitch_to_block_linear_d(s->pixels, row, r->staging, row, s->height, s->block_height_log2, s->block_depth_log2);
    (void)mem->write(mem->user, s->address, r->staging, s->guest_bytes);
  } else {
    for (uint32_t y = 0; y < s->height; y++)
      (void)mem->write(mem->user, s->address + (uint64_t)y * s->pitch, s->pixels + (uint64_t)y * row, row);
  }
  s->dirty = false;
}

static void surface_load(Raster3d *r, Raster3d_Surface *s, const Gpu_Memory *mem) {
  if (s->loaded) return;
  const uint32_t row = s->width * s->bytes_per_pixel;
  if (s->block_linear) {
    if (mem->read(mem->user, s->address, r->staging, s->guest_bytes))
      block_linear_to_pitch_d(r->staging, s->pixels, row, row, s->height, s->block_height_log2, s->block_depth_log2);
    else
      memset(s->pixels, 0, (size_t)row * s->height);
  } else {
    for (uint32_t y = 0; y < s->height; y++)
      if (!mem->read(mem->user, s->address + (uint64_t)y * s->pitch, s->pixels + (uint64_t)y * row, row))
        memset(s->pixels + (uint64_t)y * row, 0, row);
  }
  s->loaded = true;
}

/* Render-to-texture: a decoded texture over memory the GPU is about to
 * draw into is re-checked against guest memory at its next use, even
 * within the submission that already validated it. */
#define INVALIDATE_LOG_LIMIT 300u /* debug lines describing forced re-hashes */
static void textures_invalidate(Raster3d *r, uint64_t address, uint64_t bytes) {
  static uint32_t logged;
  for (uint32_t i = 0; i < r->texture_slots; i++) {
    if (r->texture_span[i][0] >= address + bytes || address >= r->texture_span[i][1]) continue;
    Raster3d_Texture *t = &r->textures[i];
    if (t->valid && t->address < address + bytes && address < t->address + t->raw_bytes) {
      if (r->gpu && !t->forced && logged < INVALIDATE_LOG_LIMIT) {
        logged++;
        log_debug("[gpu] write %llx+%llx forces texture %llx+%llx (%ux%u fmt 0x%02x levels %u layers %u)",
                  (unsigned long long)address, (unsigned long long)bytes, (unsigned long long)t->address,
                  (unsigned long long)t->raw_bytes, t->image.width, t->image.height, t->image.header.format,
                  t->image.header.levels, t->image.layers);
      }
      t->validated = r->texture_epoch - 1u;
      t->full_epoch = r->texture_epoch - RASTER_TEXTURE_FULL_EVERY; /* a whole hash next time */
      t->forced = true;
    }
  }
}

/* Finds or creates the cached copy of a surface, which the caller then
 * draws into. `load`: fetch guest contents now (false when the caller
 * overwrites all of it). */
static Raster3d_Surface g_gpu_placeholder; /* GPU mode: setup_state's targets (present, never rasterised here) */

static Raster3d_Surface *surface_get(Raster3d *r, const Surface_Desc *d, const Gpu_Memory *mem, bool load) {
  if (r->gpu) return &g_gpu_placeholder;
  Raster3d_Surface *victim = NULL;
  r->tick++;
  textures_invalidate(r, d->address, surface_guest_bytes(d));
  for (uint32_t i = 0; i < RASTER_SURFACES; i++) {
    Raster3d_Surface *s = &r->surfaces[i];
    if (s->in_use && s->address == d->address) {
      if (s->width == d->width && s->height == d->height && s->format == d->format && s->depth == d->depth &&
          s->block_linear == d->block_linear && s->block_height_log2 == d->block_height_log2 &&
          s->block_depth_log2 == d->block_depth_log2) {
        s->last_used = r->tick;
        if (load) surface_load(r, s, mem);
        return s;
      }
      surface_write_back(r, s, mem); /* re-described: retire the old view */
      s->in_use = false;
    }
  }
  for (uint32_t i = 0; i < RASTER_SURFACES; i++) {
    Raster3d_Surface *s = &r->surfaces[i];
    if (!s->in_use) {
      victim = s;
      break;
    }
    if (!victim || s->last_used < victim->last_used) victim = s;
  }
  surface_write_back(r, victim, mem);
  uint8_t *pixels = victim->pixels;
  memset(victim, 0, sizeof(*victim));
  victim->pixels = pixels;
  victim->in_use = true;
  victim->address = d->address;
  victim->width = d->width;
  victim->height = d->height;
  victim->format = d->format;
  victim->bytes_per_pixel = d->bytes_per_pixel;
  victim->block_linear = d->block_linear;
  victim->block_height_log2 = d->block_height_log2;
  victim->block_depth_log2 = d->block_depth_log2;
  victim->pitch = d->pitch;
  victim->depth = d->depth;
  victim->guest_bytes = surface_guest_bytes(d);
  victim->last_used = r->tick;
  if (load) surface_load(r, victim, mem);
  return victim;
}

void raster3d_flush(Raster3d *r, const Gpu_Memory *mem) {
  if (!r || !r->ready) return;
  if (r->gpu) {
    gpu_stream_publish(r->gpu);
    return;
  }
  for (uint32_t i = 0; i < RASTER_SURFACES; i++) surface_write_back(r, &r->surfaces[i], mem);
  /* The guest may change these before the next submission. */
  for (uint32_t i = 0; i < RASTER_SURFACES; i++) r->surfaces[i].loaded = r->surfaces[i].in_use ? false : r->surfaces[i].loaded;
}

#define STALE_LOG_LIMIT 40u
#define PRESENT_MISS_LOG_LIMIT 8u
#define VS_FAULT_LOG_LIMIT 16u
#define STAGE_LOG_LIMIT 16u
#define SURFACE_LOG_LIMIT 8u

void raster3d_sync_range(Raster3d *r, const Gpu_Memory *mem, uint64_t address, uint64_t bytes, bool write) {
  if (!r || !r->ready || !bytes) return;
  if (r->gpu) {
    /* GPU surfaces cannot be read back; written ones re-upload at their
     * next use. */
    if (!write) return;
    gpu_mirror_cpu_wrote(address, bytes); /* mirrors take the guest's copy again */
    for (uint32_t i = 0; i < r->gpu_surface_end; i++) {
      if (r->gpu_surface_span[i][0] >= address + bytes || address >= r->gpu_surface_span[i][1]) continue;
      Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
      if (!s->in_use || s->address >= address + bytes || address >= s->address + s->guest_bytes) continue;
      /* Only the rows written re-upload: the rest of the target holds what
       * the GPU drew, which guest memory never received (MK8's race-start
       * loader writes next to its targets; a whole re-upload blacked out
       * the GPU's pixels in block-linear staircases). */
      const uint64_t lo = (address > s->address ? address : s->address) - s->address;
      const uint64_t hi = (address + bytes < s->address + s->guest_bytes ? address + bytes : s->address + s->guest_bytes) - s->address;
      {
        static uint32_t logged;
        if (logged++ < STALE_LOG_LIMIT)
          log_debug("[gpu] write %llx+%llx over GPU surface %ux%u fmt 0x%02x @%llx (%llu bytes): its bytes %llx-%llx", (unsigned long long)address,
                   (unsigned long long)bytes, s->width, s->height, s->format, (unsigned long long)s->address,
                   (unsigned long long)s->guest_bytes, (unsigned long long)lo, (unsigned long long)hi);
      }
      if (!s->stale || lo < s->stale_lo) s->stale_lo = lo;
      if (!s->stale || hi > s->stale_hi) s->stale_hi = hi;
      s->stale = true;
    }
    textures_invalidate(r, address, bytes);
    return;
  }
  for (uint32_t i = 0; i < RASTER_SURFACES; i++) {
    Raster3d_Surface *s = &r->surfaces[i];
    if (!s->in_use || s->address >= address + bytes || address >= s->address + s->guest_bytes) continue;
    surface_write_back(r, s, mem);
    if (write) s->loaded = false; /* reload what the copy leaves there */
  }
  if (write) textures_invalidate(r, address, bytes);
}

/* ---- clip rectangle ----------------------------------------------- */

typedef struct Rect {
  int32_t x0, y0, x1, y1; /* [x0, x1) x [y0, y1) */
} Rect;

static void rect_intersect(Rect *a, int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
  if (x0 > a->x0) a->x0 = x0;
  if (y0 > a->y0) a->y0 = y0;
  if (x1 < a->x1) a->x1 = x1;
  if (y1 < a->y1) a->y1 = y1;
}

/* With a lower-left window origin the scissor's rows count from the bottom
 * (`height`: window_rows), as the viewport's do: Dead Cells' map, in the
 * lower right corner, has the rows 26 to 166 of 720. */
static void rect_scissor(Rect *rect, const uint32_t *regs, int32_t height) {
  if (!(regs[REG_SCISSOR] & 1u)) return;
  const uint32_t h = regs[REG_SCISSOR + 1u], v = regs[REG_SCISSOR + 2u];
  const int32_t first = (int32_t)(v & 0xffffu), end = (int32_t)(v >> 16);
  const bool lower_left = (regs[REG_WINDOW_ORIGIN] & WINDOW_ORIGIN_LOWER_LEFT) != 0;
  rect_intersect(rect, (int32_t)(h & 0xffffu), lower_left ? height - end : first, (int32_t)(h >> 16), lower_left ? height - first : end);
}

/* The rows a lower-left window origin counts from the bottom of, for draws
 * and clears alike: the surface clip's bottom edge when one is set inside
 * the target (`rows` rows: the smallest a draw has, or the one cleared),
 * else the smallest height among the targets bound. The registers alone
 * decide wherever they can, so that a clear and the draws after it flip
 * about the same line when colour and depth differ in height. Which of the
 * two the console takes is not known: they were equal in every game seen. */
static int32_t window_rows(const uint32_t *regs, int32_t rows) {
  const uint32_t select = regs[REG_CT_SELECT], count = (select & 0xfu) < MAX_TARGETS ? (select & 0xfu) : MAX_TARGETS;
  uint32_t lowest = 0, highest = 0;
  for (uint32_t i = 0; i <= count; i++) { /* the colour targets, then depth */
    const uint32_t *rt = regs + REG_RT + ((select >> (4u + 3u * i)) & 7u) * REG_RT_STRIDE;
    const bool depth = i == count;
    if (depth ? !(regs[REG_ZT_SELECT] & 1u) || !addr40(regs[REG_ZT_A], regs[REG_ZT_B]) : !addr40(rt[0], rt[1])) continue;
    const uint32_t bound = (depth ? regs[REG_ZT_SIZE_B] : rt[3]) & TARGET_HEIGHT_MASK;
    if (!bound) continue;
    if (!lowest || bound < lowest) lowest = bound;
    if (bound > highest) highest = bound;
  }
  const uint32_t clip = regs[REG_SURFACE_CLIP_V], bottom = (clip & 0xffffu) + (clip >> 16);
  if ((clip >> 16) && (regs[REG_SURFACE_CLIP_H] >> 16) && bottom <= highest) return (int32_t)bottom;
  return lowest ? (int32_t)lowest : rows;
}

/* The clip rectangle is in the viewport's own window space: with a
 * lower-left window origin its rows count from the bottom, as the
 * viewport's do (`height`: window_rows). */
static void rect_viewport_clip(Rect *rect, const uint32_t *regs, int32_t height) {
  const uint32_t h = regs[REG_VIEWPORT_CLIP], v = regs[REG_VIEWPORT_CLIP + 1u];
  if (!h && !v) return;
  const int32_t x0 = (int32_t)(h & 0xffffu), rows = (int32_t)(v >> 16);
  int32_t y0 = (int32_t)(v & 0xffffu);
  if (regs[REG_WINDOW_ORIGIN] & WINDOW_ORIGIN_LOWER_LEFT) y0 = height - y0 - rows;
  rect_intersect(rect, x0, y0, x0 + (int32_t)(h >> 16), y0 + rows);
}

/* Whether the clear and surface clip rectangles count from the bottom too
 * with a lower-left window origin is not known: no game here has shown one
 * that would tell. They are taken from the top; the first that would differ
 * is logged. */
static void note_lower_left_rect(const uint32_t *regs, int32_t y0, int32_t y1, int32_t height, const char *what) {
  static bool noted;
  if (y1 > height) y1 = height;
  if (noted || !(regs[REG_WINDOW_ORIGIN] & WINDOW_ORIGIN_LOWER_LEFT) || y0 == height - y1) return;
  noted = true;
  log_warn("[gpu] a %s of rows %d to %d of %d with a lower-left window origin: counted from the top", what, y0, y1, height);
}

/* A clear whose target is taller than the line the origin counts from
 * (window_rows): its scissor stops there, as the draws do. That is Voland's
 * choice, no game has shown it: the first is logged. */
static void note_lower_left_clear(const uint32_t *regs, int32_t rows, int32_t height) {
  static bool noted;
  if (noted || !(regs[REG_SCISSOR] & 1u) || !(regs[REG_WINDOW_ORIGIN] & WINDOW_ORIGIN_LOWER_LEFT) || height >= rows) return;
  noted = true;
  log_warn("[gpu] a clear's scissor of rows %u to %u with a lower-left window origin: counted from row %d of its target's %d",
           regs[REG_SCISSOR + 2u] & 0xffffu, regs[REG_SCISSOR + 2u] >> 16, height, rows);
}

/* ---- clears ------------------------------------------------------- */

/* What a clear is limited to, colour, depth and stencil alike (SET_CLEAR_SURFACE_CONTROL). */
#define CLEAR_IN_RECT 0x10u
#define CLEAR_IN_SCISSOR 0x100u
#define CLEAR_IN_VIEWPORT_CLIP 0x1000u
static void rect_clear(Rect *rect, const uint32_t *regs) {
  const int32_t height = window_rows(regs, rect->y1);
  const uint32_t control = regs[REG_CLEAR_CONTROL];
  if (control & CLEAR_IN_SCISSOR) {
    note_lower_left_clear(regs, rect->y1, height);
    rect_scissor(rect, regs, height);
  }
  if (control & CLEAR_IN_RECT) {
    const uint32_t h = regs[REG_CLEAR_RECT_H], v = regs[REG_CLEAR_RECT_V];
    rect_intersect(rect, (int32_t)(h & 0xffffu), (int32_t)(v & 0xffffu), (int32_t)(h >> 16), (int32_t)(v >> 16));
    note_lower_left_rect(regs, (int32_t)(v & 0xffffu), (int32_t)(v >> 16), height, "clear rectangle");
  }
  if (control & CLEAR_IN_VIEWPORT_CLIP) rect_viewport_clip(rect, regs, height);
}

static void gpu_clear(Raster3d *r, const uint32_t *regs, const Gpu_Memory *mem, uint32_t clear);

void raster3d_clear(Raster3d *r, const uint32_t *regs, const Gpu_Memory *mem, uint32_t clear) {
  if (!r || !r->ready || frame_skips(r, frame_target(regs, (clear >> 6) & 0xfu))) return;
  r->stats.clears++;
  if (r->trace_draws) { /* VOLAND_TRACE_DRAWS: clears in draw order */
    const uint32_t *rt = regs + REG_RT;
    const uint32_t mrt = (clear >> 6) & 0xfu, target = mrt < 8u ? (regs[REG_CT_SELECT] >> (4u + 3u * mrt)) & 7u : 0u;
    const uint32_t *trt = rt + target * REG_RT_STRIDE; /* the target the clear writes */
    log_info("[gpu] clear %llu: bits 0x%x control 0x%x rt0 %llx %ux%u target %u %llx %ux%u select 0x%x scissor 0x%x 0x%x "
             "value %08x %08x %08x %08x",
             (unsigned long long)r->stats.clears, clear, regs[REG_CLEAR_CONTROL], (unsigned long long)addr40(rt[0], rt[1]),
             rt[2], rt[3], target, (unsigned long long)addr40(trt[0], trt[1]), trt[2], trt[3], regs[REG_CT_SELECT],
             regs[REG_SCISSOR + 1u],
             regs[REG_SCISSOR + 2u], regs[REG_CLEAR_COLOR], regs[REG_CLEAR_COLOR + 1u], regs[REG_CLEAR_COLOR + 2u],
             regs[REG_CLEAR_COLOR + 3u]);
    log_info("[gpu]   zeta sel %u %llx %ux%u fmt 0x%x zclear %08x scissor enable %u", regs[REG_ZT_SELECT] & 1u,
             (unsigned long long)addr40(regs[REG_ZT_A], regs[REG_ZT_B]), regs[REG_ZT_SIZE_A], regs[REG_ZT_SIZE_B],
             regs[REG_ZT_FORMAT], regs[REG_Z_CLEAR], regs[REG_SCISSOR] & 1u);
  }
  if (r->gpu) {
    gpu_clear(r, regs, mem, clear);
    return;
  }
  const bool color = (clear & 0x3cu) != 0;
  const bool depth = (clear & 1u) != 0;
  const bool stencil = (clear & 2u) != 0;
  if (color) {
    const uint32_t mrt = (clear >> 6) & 0xfu;
    const uint32_t select = regs[REG_CT_SELECT];
    const uint32_t target = mrt < 8u ? (select >> (4u + 3u * mrt)) & 7u : 0u;
    Surface_Desc d;
    const Color_Format *f;
    if (clear_target_desc(r, regs, target, clear, &d) && (f = color_format(d.format)) != NULL) {
      Rect rect = {0, 0, (int32_t)d.width, (int32_t)d.height};
      rect_clear(&rect, regs);
      /* The clear's own component bits only: the colour write masks are
       * the draws' (CLEAR_COMPONENTS). */
      const uint32_t comps = (clear >> CLEAR_COMPONENTS_SHIFT) & CLEAR_COMPONENTS_MASK;
      if (rect.x0 < rect.x1 && rect.y0 < rect.y1 && comps) {
        const bool full = rect.x0 == 0 && rect.y0 == 0 && rect.x1 == (int32_t)d.width && rect.y1 == (int32_t)d.height &&
                          comps == 0xfu;
        Raster3d_Surface *s = surface_get(r, &d, mem, !full);
        if (full) s->loaded = true;
        uint32_t value[4];
        for (uint32_t c = 0; c < 4; c++) value[c] = regs[REG_CLEAR_COLOR + c];
        uint8_t px[16];
        const uint32_t bpp = s->bytes_per_pixel, row = s->width * bpp;
        if (comps == 0xfu) {
          /* Whole pixels: build the first row (doubling copies), then
           * copy it down the rectangle. */
          encode_color(f, value, px);
          const size_t span = (size_t)(rect.x1 - rect.x0) * bpp;
          uint8_t *first = s->pixels + (uint64_t)rect.y0 * row + (uint64_t)rect.x0 * bpp;
          memcpy(first, px, bpp);
          for (size_t done = bpp; done < span;) {
            const size_t n = done < span - done ? done : span - done;
            memcpy(first + done, first, n);
            done += n;
          }
          for (int32_t y = rect.y0 + 1; y < rect.y1; y++) memcpy(first + (uint64_t)(y - rect.y0) * row, first, span);
        } else {
          for (int32_t y = rect.y0; y < rect.y1; y++) {
            uint8_t *line = s->pixels + (uint64_t)y * row;
            for (int32_t x = rect.x0; x < rect.x1; x++) {
              uint8_t *p = line + (uint64_t)x * bpp;
              float cur[4];
              decode_color(f, p, cur);
              uint32_t merged[4];
              for (uint32_t c = 0; c < 4; c++) merged[c] = (comps >> c) & 1u ? value[c] : u32f(cur[c]);
              encode_color(f, merged, p);
            }
          }
        }
        s->dirty = true;
      }
    }
  }
  if (depth || stencil) {
    Surface_Desc d;
    if (clear_zeta_desc(r, regs, clear, &d)) {
      Rect rect = {0, 0, (int32_t)d.width, (int32_t)d.height};
      rect_clear(&rect, regs);
      const uint32_t sbyte = stencil_byte(d.format);
      const bool has_depth = d.format != ZT_S8;
      const bool clear_depth = depth && has_depth;
      /* Stencil clears go through the front write mask. */
      const uint8_t smask = (uint8_t)regs[REG_STENCIL_FRONT + 6u];
      const bool clear_stencil = stencil && sbyte != ZT_NO_STENCIL && smask;
      const bool full = rect.x0 == 0 && rect.y0 == 0 && rect.x1 == (int32_t)d.width && rect.y1 == (int32_t)d.height &&
                        (clear_depth || !has_depth) && (clear_stencil ? smask == 0xffu : sbyte == ZT_NO_STENCIL);
      if (clear_depth || clear_stencil) {
        Raster3d_Surface *s = surface_get(r, &d, mem, !full);
        if (full) s->loaded = true;
        const float z = f32(regs[REG_Z_CLEAR]);
        const uint8_t sv = (uint8_t)regs[REG_STENCIL_CLEAR];
        for (int32_t y = rect.y0; y < rect.y1; y++)
          for (int32_t x = rect.x0; x < rect.x1; x++) {
            uint8_t *p = s->pixels + ((uint64_t)y * s->width + (uint64_t)x) * s->bytes_per_pixel;
            if (clear_depth) write_depth(s->format, p, z);
            if (clear_stencil) p[sbyte] = (uint8_t)((p[sbyte] & ~smask) | (sv & smask));
          }
        s->dirty = true;
      }
    }
  }
}

/* ---- programs ----------------------------------------------------- */

/* Says once when a program uses an LDC mode whose rule is not known, and
 * names a program's undecoded words: each distinct opcode (top 16 bits)
 * with its first full word, so one warning shows all that is missing. */
#define UNKNOWN_OPS_LISTED 6u
static void warn_program_gaps(const char *kind, const Sm_Program *p) {
  const uint32_t local = sm_program_local_bytes(p);
  if (local > SM_LOCAL_BYTES)
    log_limit(LOG_LIMIT_LOCAL_MEMORY, "%s @%llx has %u bytes of local memory, %u are kept: past them it reads 0", kind,
              (unsigned long long)p->address, local, SM_LOCAL_BYTES);
  static bool ldc_logged;
  for (uint32_t i = 0; i < p->word_count && !ldc_logged; i++) {
    if (p->insns[i].op != SM_OP_LDC || !(sm_ldc_mode(p->insns[i].raw) & SM_LDC_LINEAR)) continue;
    ldc_logged = true;
    log_warn("[gpu] %s @%llx: LDC in a linear index mode (%016llx): past a buffer's end it reads 0", kind,
             (unsigned long long)p->address, (unsigned long long)p->insns[i].raw);
  }
  if (!p->unknown_ops) return;
  uint16_t tops[UNKNOWN_OPS_LISTED];
  uint64_t first[UNKNOWN_OPS_LISTED];
  uint32_t n = 0;
  for (uint32_t i = 0; i < p->word_count && n < UNKNOWN_OPS_LISTED; i++) {
    if (p->insns[i].op != SM_OP_INVALID) continue;
    const uint16_t top = (uint16_t)(p->insns[i].raw >> 48);
    bool seen = false;
    for (uint32_t k = 0; k < n && !seen; k++) seen = tops[k] == top;
    if (seen) continue;
    tops[n] = top;
    first[n++] = p->insns[i].raw;
  }
  char list[UNKNOWN_OPS_LISTED * 20u + 1u];
  size_t at = 0;
  for (uint32_t k = 0; k < n; k++) at += (size_t)snprintf(list + at, sizeof(list) - at, " %016llx", (unsigned long long)first[k]);
  list[at] = '\0';
  log_warn("[gpu] %s @%llx: %u undecoded instruction(s):%s", kind, (unsigned long long)p->address, p->unknown_ops, list);
}

static uint64_t bytes_content_hash(const uint8_t *p, uint64_t n);

/* What is known of the program at `address` (compute: of the compute one),
 * in one of the address's RASTER_PROGRAM_PLACE_WAYS places. A new address
 * takes the place used longest ago: whoever loses his is read and hashed
 * again, not decoded. */
static Raster3d_Program_Place *program_place(Raster3d *r, uint64_t address, bool compute) {
  const uint64_t key = address * 2u + (compute ? 1u : 0u);
  const uint32_t own = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 32);
  Raster3d_Program_Place *oldest = NULL;
  for (uint32_t way = 0; way < RASTER_PROGRAM_PLACE_WAYS; way++) {
    Raster3d_Program_Place *place = &r->program_places[(own + way) & (RASTER_PROGRAM_PLACES - 1u)];
    if (place->byte_size && place->key == key) return place;
    if (!oldest || (oldest->byte_size && (!place->byte_size || place->last_used < oldest->last_used))) oldest = place;
  }
  memset(oldest, 0, sizeof(*oldest));
  oldest->key = key;
  return oldest;
}

/* Whether slot `p` holds the decoded form of these bytes. A game may keep a
 * copy of a graphics program for every material that uses it (Kirby and the
 * Forgotten Land's first street: ~250 programs at well over 1024 addresses,
 * 1000 decoded again each frame): they share a slot, whose program.address
 * is the first one's. A compute program's profile goes by its address, so
 * those keep a slot each. */
static bool program_holds(const Raster3d_Program *p, uint64_t content_hash, uint32_t bytes, uint64_t address, bool compute) {
  return p->valid && p->content_hash == content_hash && p->program.byte_size == bytes &&
         (p->program.header.stage == SM_STAGE_COMPUTE) == compute && (!compute || p->program.address == address);
}

/* The program at `address` if it was decoded before and its bytes have not
 * changed since, else NULL and, in `*place`, where to note it. */
static Raster3d_Program *program_known(Raster3d *r, uint64_t address, bool compute, const Gpu_Memory *mem,
                                       Raster3d_Program_Place **place_out) {
  Raster3d_Program_Place *place = program_place(r, address, compute);
  *place_out = place;
  if (!place->byte_size) return NULL;
  Raster3d_Program *slot = &r->programs[place->slot];
  if (!program_holds(slot, place->content_hash, place->byte_size, address, compute)) return NULL; /* the slot went to another since */
  if (place->validated != r->submission) {
    /* Most submissions: the same bytes up to its end, so the end marker is
     * where it was. One read and a fast hash. (A compute program's bytes
     * follow a zeroed header.) */
    const uint32_t head = compute ? SM_SPH_BYTES : 0u;
    uint8_t next;
    if (place->cut && mem->read(mem->user, address + place->byte_size - head, &next, sizeof(next))) return NULL;
    memset(r->program_bytes, 0, head);
    if (place->byte_size <= head || !mem->read(mem->user, address, r->program_bytes + head, place->byte_size - head) ||
        bytes_content_hash(r->program_bytes, place->byte_size) != place->content_hash)
      return NULL;
    place->validated = r->submission;
  }
  place->last_used = slot->last_used = r->tick;
  return slot;
}

/* The slot for the `bytes` bytes at r->program_bytes, read from `address`:
 * the one that holds them decoded, else a free one or the one used longest
 * ago, they to be decoded into it (`*decoded` false). Noted in `place`;
 * `cut` with no end in them, because what follows could not be read. */
static Raster3d_Program *program_slot(Raster3d *r, uint64_t address, uint32_t bytes, bool cut, bool compute,
                                      Raster3d_Program_Place *place, bool *decoded) {
  const uint64_t content_hash = bytes_content_hash(r->program_bytes, bytes);
  Raster3d_Program *slot = NULL;
  *decoded = false;
  for (uint32_t i = 0; i < RASTER_PROGRAMS && !*decoded; i++) /* (the slots are 100 KB apart) */
    if (r->program_contents[i] == content_hash && program_holds(&r->programs[i], content_hash, bytes, address, compute)) {
      slot = &r->programs[i];
      *decoded = true;
    }
  for (uint32_t i = 0; i < RASTER_PROGRAMS && !*decoded; i++) {
    Raster3d_Program *p = &r->programs[i];
    if (!p->valid) {
      slot = p;
      break;
    }
    if (!slot || p->last_used < slot->last_used) slot = p;
  }
  const uint32_t index = (uint32_t)(slot - r->programs);
  slot->content_hash = r->program_contents[index] = content_hash;
  slot->last_used = r->tick;
  *place = (Raster3d_Program_Place){.key = place->key, .content_hash = content_hash, .byte_size = bytes,
                                    .validated = r->submission, .last_used = r->tick, .slot = index, .cut = cut};
  return slot;
}

/* The sizes a program is read in until its end shows: doubled up to all the decoder takes. */
#define PROGRAM_FIRST_READ 0x800u
static uint32_t program_next_read(uint32_t read) {
  if (read >= RASTER_PROGRAM_READ_BYTES) return 0;
  return 2u * read < RASTER_PROGRAM_READ_BYTES ? 2u * read : (uint32_t)RASTER_PROGRAM_READ_BYTES;
}

/* Whether a program runs on past the words the decoder takes: not run at
 * all then, instead of cut off in its middle. (One without an end marker
 * whose code ends before them is whole.) */
static bool program_too_long(const Sm_Program *p, uint32_t extent, uint32_t got) {
  if (extent < got || got < RASTER_PROGRAM_READ_BYTES || !sm_program_runs_past(p)) return false;
  log_limit(LOG_LIMIT_SHADER, "%s program %llx is longer than %u words: not translated, what it draws or computes is left out",
            p->header.stage == SM_STAGE_PIXEL ? "pixel" : p->header.stage == SM_STAGE_VERTEX ? "vertex"
            : p->header.stage == SM_STAGE_GEOMETRY ? "geometry" : "compute",
            (unsigned long long)p->address, SM_MAX_WORDS);
  return true;
}

static uint32_t read_prefix(const Gpu_Memory *mem, uint64_t va, uint8_t *dst, uint32_t bytes);

/* Reads the program at `address` to bytes + head, more at a time until its
 * end shows; `*extent` is head and program together. Returns how much was
 * read, `head` included. A program may lie at the end of its memory, closer
 * than the next read reaches: what is there is read then. Failing the whole
 * read left a program out if it lay within the first 2 KiB of the end, and
 * cut a longer one where the read before had ended. */
static uint32_t program_read(const Gpu_Memory *mem, uint64_t address, uint8_t *bytes, uint32_t head, uint32_t *extent) {
  uint32_t got = head;
  *extent = 0;
  for (uint32_t want = PROGRAM_FIRST_READ; want; want = program_next_read(want)) {
    const uint32_t n = read_prefix(mem, address + (got - head), bytes + got, want - got);
    if (!n) break;
    got += n;
    *extent = sm_program_extent(bytes, got);
    if (*extent < got || got < want) break;
  }
  return got;
}

/* Whether the read stopped at memory that is not there with no end seen. */
static bool program_cut(uint32_t extent, uint32_t got) { return extent >= got && got < RASTER_PROGRAM_READ_BYTES; }

/* A program that runs on into memory that cannot be read (said once). */
static void warn_program_cut(const Sm_Program *p, uint32_t extent, uint32_t got) {
  static bool logged;
  if (logged || !program_cut(extent, got) || !sm_program_runs_past(p)) return;
  logged = true;
  log_warn("[gpu] program %llx runs on into memory that cannot be read: cut off after %u words", (unsigned long long)p->address,
           p->word_count);
}

static const Sm_Program *program_get(Raster3d *r, uint64_t address, const Gpu_Memory *mem) {
  r->tick++;
  Raster3d_Program_Place *place;
  Raster3d_Program *slot = program_known(r, address, false, mem, &place);
  if (slot) return slot->too_long ? NULL : &slot->program;
  /* (Re)read, up to the end marker or the limit. */
  uint32_t extent;
  const uint32_t got = program_read(mem, address, r->program_bytes, 0, &extent);
  if (got <= SM_SPH_BYTES) return NULL;
  bool decoded;
  slot = program_slot(r, address, extent, program_cut(extent, got), false, place, &decoded);
  if (decoded) return slot->too_long ? NULL : &slot->program;
  sm_program_decode(r->program_bytes, extent, address, &slot->program);
  slot->too_long = program_too_long(&slot->program, extent, got);
  warn_program_cut(&slot->program, extent, got);
  slot->globals_state = RASTER_GLOBALS_UNKNOWN;
  slot->handles_state = RASTER_HANDLES_UNKNOWN;
  slot->image_state = RASTER_IMAGE_UNKNOWN;
  slot->desc_ready = false;
  if (r->on_program_decoded) r->on_program_decoded(r->on_program_user, &slot->program);
  slot->valid = true;
  if (slot->too_long) return NULL;
  r->stats.unknown_ops += slot->program.unknown_ops;
  warn_program_gaps("shader", &slot->program);
  if (r->gpu && slot->program.uses_surfaces && slot->program.header.stage == SM_STAGE_PIXEL) {
    static uint32_t surfaces_logged;
    if (surfaces_logged++ < SURFACE_LOG_LIMIT)
      log_warn("[gpu] pixel program %llx uses surfaces (SUST, SULD, SUATOM, SURED): drawn on the GPU, its stores are dropped "
               "and its loads read 0; without colour or depth output it is an image pass or runs on the CPU", (unsigned long long)address);
  }
  return &slot->program;
}

/* What a draw with its pixel stage off runs: no inputs, no outputs, EXIT.
 * In a cache entry of its own, as every program (program_desc). */
static const Sm_Program *no_pixel_program(void) {
  static Raster3d_Program entry;
  if (!entry.valid) {
    static const uint64_t code[2] = {0, 0xe30000000007000full}; /* the scheduling word, EXIT */
    const uint32_t sph0 = (uint32_t)SM_STAGE_PIXEL << 10;
    uint8_t bytes[SM_SPH_BYTES + sizeof(code)] = {0};
    memcpy(bytes, &sph0, sizeof(sph0));
    memcpy(bytes + SM_SPH_BYTES, code, sizeof(code));
    sm_program_decode(bytes, sizeof(bytes), 0, &entry.program);
    entry.valid = true;
  }
  return &entry.program;
}

/* ---- textures ----------------------------------------------------- */

#define RESOLVED_TEXTURES 16u

/* Per-draw handle -> texture resolution, one per shading thread (the
 * vertex stage's in the Draw_Context, each pixel band's in its state):
 * hits need no lock; a miss loads under the workers' lock. Shaders' Sm_Env
 * `user` points here. */
typedef struct Tex_Resolver {
  struct Draw_Context *ctx;
  uint32_t handle[RESOLVED_TEXTURES];
  Raster3d_Texture *texture[RESOLVED_TEXTURES];
  Tex_Sampler sampler[RESOLVED_TEXTURES];
  uint32_t count;
} Tex_Resolver;

typedef struct Draw_Context {
  Raster3d *r;
  const uint32_t *regs;
  const Gpu_Memory *mem;
  Sm_Env env[2];         /* 0 vertex, 1 pixel */
  const Sm_Program *vs;
  const Sm_Program *ps;
  bool no_pixel_stage;   /* ps is no_pixel_program's: depth and stencil only */
  uint32_t instance;
  Sm_Thread *thread;     /* the vertex stage's */
  Tex_Resolver resolver; /* the vertex stage's (and the pixel template's) */
  uint64_t cbuf_address[2][SM_CBUF_SLOTS]; /* each stage's bound constant buffers (0: none) */
  /* vertex fetch windows */
  uint64_t window_base[RASTER_STREAMS];
  uint32_t window_size[RASTER_STREAMS];
  uint8_t window[RASTER_STREAMS][RASTER_STREAM_WINDOW];
} Draw_Context;

/* Change detection for decoded textures (not cryptographic): four
 * independent multiply-xorshift lanes over 32-byte blocks, so the CPU
 * overlaps them; streamed, so guest memory is hashed in place-sized
 * chunks without staging the whole texture. */
#define HASH_MUL 0xFF51AFD7ED558CCDull
#define HASH_CHUNK_BYTES 0x10000u

typedef struct Content_Hash {
  uint64_t lane[4];
  uint64_t length;
} Content_Hash;

static void content_hash_begin(Content_Hash *h, uint64_t length) {
  h->lane[0] = 0x9E3779B97F4A7C15ull ^ length;
  h->lane[1] = 0xC2B2AE3D27D4EB4Full;
  h->lane[2] = 0x165667B19E3779F9ull;
  h->lane[3] = 0x27D4EB2F165667C5ull;
  h->length = length;
}

/* `n` must be a multiple of 32 except for the last call. */
static void content_hash_update(Content_Hash *h, const uint8_t *p, uint64_t n) {
  uint64_t a = h->lane[0], b = h->lane[1], c = h->lane[2], d = h->lane[3];
  uint64_t i = 0;
  for (; i + 32u <= n; i += 32u) {
    uint64_t v[4];
    memcpy(v, p + i, sizeof(v));
    a = (a ^ v[0]) * HASH_MUL;
    b = (b ^ v[1]) * HASH_MUL;
    c = (c ^ v[2]) * HASH_MUL;
    d = (d ^ v[3]) * HASH_MUL;
    a ^= a >> 32;
    b ^= b >> 32;
    c ^= c >> 32;
    d ^= d >> 32;
  }
  for (; i < n; i++) a = (a ^ p[i]) * 0x100000001B3ull;
  h->lane[0] = a;
  h->lane[1] = b;
  h->lane[2] = c;
  h->lane[3] = d;
}

static uint64_t content_hash_end(const Content_Hash *h) {
  uint64_t x = h->lane[0] ^ (h->lane[1] * 31u) ^ (h->lane[2] * 1009u) ^ (h->lane[3] * 65537u) ^ h->length;
  x = (x ^ (x >> 33)) * HASH_MUL;
  return x ^ (x >> 33);
}

static uint64_t bytes_content_hash(const uint8_t *p, uint64_t n) {
  Content_Hash h;
  content_hash_begin(&h, n);
  content_hash_update(&h, p, n);
  return content_hash_end(&h);
}

/* A cheap per-frame check: RASTER_TEXTURE_SAMPLES spans spread over the
 * texture's guest bytes. A change it misses is caught by the whole-texture
 * hash every RASTER_TEXTURE_FULL_EVERY frames; copy-engine writes force one
 * at once (textures_invalidate). */
static bool guest_sample_hash(const Gpu_Memory *mem, uint64_t va, uint64_t n, uint64_t *out) {
  uint8_t span[RASTER_TEXTURE_SAMPLE_BYTES];
  Page_Hash h;
  page_hash_begin(&h, n);
  if (n <= (uint64_t)RASTER_TEXTURE_SAMPLES * RASTER_TEXTURE_SAMPLE_BYTES) {
    *out = 0;
    return false; /* small: the whole hash is as cheap */
  }
  const uint64_t step = n / RASTER_TEXTURE_SAMPLES;
  for (uint32_t i = 0; i < RASTER_TEXTURE_SAMPLES; i++) {
    if (!mem->read(mem->user, va + (uint64_t)i * step, span, sizeof(span))) return false;
    page_hash_add(&h, span, sizeof(span));
  }
  *out = page_hash_end(&h);
  return true;
}

/* Hashes guest GPU memory [va, va + n): where it lies if it can be, else
 * copied in chunks (callers hold the pool lock, so one buffer serves). */
static bool guest_hash(const Gpu_Memory *mem, uint64_t va, uint64_t n, uint64_t *out) {
  static uint8_t chunk[HASH_CHUNK_BYTES];
  Page_Hash h;
  page_hash_begin(&h, n);
  if (!mem->hash || !mem->hash(mem->user, va, n, &h)) {
    page_hash_begin(&h, n);
    for (uint64_t done = 0; done < n;) {
      const uint64_t len = n - done < HASH_CHUNK_BYTES ? n - done : HASH_CHUNK_BYTES;
      if (!mem->read(mem->user, va + done, chunk, len)) return false;
      page_hash_add(&h, chunk, len);
      done += len;
    }
  }
  *out = page_hash_end(&h);
  return true;
}

/* Stripe `k` of RASTER_TEXTURE_STRIPES over `n` bytes at `va` (the last
 * takes the remainder). */
static bool guest_stripe_hash(const Gpu_Memory *mem, uint64_t va, uint64_t n, uint32_t k, uint64_t *out) {
  const uint64_t stripe = n / RASTER_TEXTURE_STRIPES;
  const uint64_t len = k + 1u == RASTER_TEXTURE_STRIPES ? n - stripe * k : stripe;
  return guest_hash(mem, va + stripe * k, len, out);
}

/* Diagnostics (VOLAND_VERTEX_PAGE_STATS; docs/NEXT.md 3, "measure first"):
 * each guest page a vertex stream or index buffer is read from, hashed
 * once per frame and compared with the frame it was last read in. */
#define VERTEX_PAGE_SLOTS (1u << 16)
#define VERTEX_PAGE_PROBES 8u
#define VERTEX_PAGE_BYTES 4096u
typedef struct Vertex_Page {
  uint64_t page, hash, frame;
} Vertex_Page;
static Vertex_Page g_vertex_pages[VERTEX_PAGE_SLOTS];
static int g_vertex_page_stats = -1;

static void vertex_pages_note(Raster3d *r, const Gpu_Memory *mem, uint64_t va, uint64_t bytes) {
  if (g_vertex_page_stats < 0) g_vertex_page_stats = getenv("VOLAND_VERTEX_PAGE_STATS") ? 1 : 0;
  if (!g_vertex_page_stats || !bytes) return;
  const uint64_t frame = (uint64_t)r->texture_epoch + 1u; /* 0 = an empty slot's */
  for (uint64_t page = va / VERTEX_PAGE_BYTES; page <= (va + bytes - 1u) / VERTEX_PAGE_BYTES; page++) {
    Vertex_Page *e = NULL;
    for (uint32_t k = 0; k < VERTEX_PAGE_PROBES && !e; k++) {
      Vertex_Page *c = &g_vertex_pages[(uint32_t)((page * 0x9E3779B97F4A7C15ull) >> 48) + k & (VERTEX_PAGE_SLOTS - 1u)];
      if (c->page == page || !c->frame) e = c;
    }
    if (!e) e = &g_vertex_pages[(uint32_t)((page * 0x9E3779B97F4A7C15ull) >> 48) & (VERTEX_PAGE_SLOTS - 1u)];
    if (e->page == page && e->frame == frame) continue;
    uint64_t h = 0;
    if (!guest_hash(mem, page * VERTEX_PAGE_BYTES, VERTEX_PAGE_BYTES, &h)) continue;
    r->gpu_stats.vertex_pages++;
    if (e->page != page || !e->frame) r->gpu_stats.vertex_pages_new++;
    else if (e->hash != h) r->gpu_stats.vertex_pages_changed++;
    e->page = page;
    e->hash = h;
    e->frame = frame;
  }
}

/* The vertex pool (docs/NEXT.md 3): pulled vertex streams read from one
 * GPU buffer of slots that mirror guest memory, instead of riding in
 * every draw's data. A slot holds a 1 MiB aligned chunk and the first
 * half of the next, so a stream starting in the chunk may run past its end
 * (Tears of the Kingdom's meshes, ~400 KB each, crossed chunk ends 8,000
 * times in 20 s: 3.2 GB copied into draws). A slot's pages are read and
 * hashed at their first use in a submission and uploaded (BUFFER_WRITE)
 * only when they changed - Super Mario Odyssey rewrites ~1.4% of them per
 * frame. A stream that runs past the slot has a run of neighbouring slots
 * (vpool_run); one whose pages cannot be read rides inline. Slots are
 * reused least recently used first.
 * Guest index buffers have a pool of their own (GPU_DRAW_POOLED_INDICES):
 * in the vertex pool they evicted Super Mario Odyssey's vertex chunks
 * (19,000 loads and 2 GB uploaded per 600 frames, against 0 before). */
#define VPOOL_CHUNK_BYTES (1u << 20)
#define VPOOL_SLOT_BYTES (VPOOL_CHUNK_BYTES + VPOOL_CHUNK_BYTES / 2u)
#define VPOOL_CHUNKS 80u /* the vertex buffer stays under WebGPU's default 128 MiB binding limit */
#define IPOOL_CHUNKS 48u /* bound as an index buffer only: no binding limit */
#define VPOOL_CHUNKS_LARGE (GPU_LARGE_BUFFER_BYTES / VPOOL_SLOT_BYTES) /* a pool grown on a GPU_DEVICE_LARGE_BUFFERS device */
#define VPOOL_GROW_MARGIN 4u /* a grown pool holds the chunks a frame used plus a quarter */
#define VPOOL_GROW_PRESENTS 60u /* a pool that loaded more chunks than it holds over this many presents thrashes */
/* The longest run of slots one stream may take, 24 MiB. Pokemon Scarlet's
 * academy hall draws ranges of 1.7 MiB 35 times a frame: 59 MiB a frame
 * copied into draws. */
#define VPOOL_RUN_SLOTS 16u
#define VPOOL_RUNS_REST 3600u /* frames without runs, after a pool that cannot grow loaded more than it holds with them */
#define VPOOL_RUNS_MISSED 16u /* runs a frame found no room for that count towards the pool's growth */
#define VPOOL_PAGE_BYTES 4096u
#define VPOOL_PAGES (VPOOL_SLOT_BYTES / VPOOL_PAGE_BYTES)
_Static_assert(VPOOL_PAGE_BYTES % PAGE_HASH_BLOCK_BYTES == 0, "page_hash takes whole blocks");
_Static_assert(HASH_CHUNK_BYTES % PAGE_HASH_BLOCK_BYTES == 0 && RASTER_TEXTURE_SAMPLE_BYTES % PAGE_HASH_BLOCK_BYTES == 0,
               "page_hash_add takes whole blocks but in the last call");
#define VPOOL_BUFFER_ID 0x7fff0000u /* above gpu_mirror's ids, which count up from 1 */
#define IPOOL_BUFFER_ID 0x7fff0001u

typedef struct Vpool_Chunk {
  uint64_t va;        /* 1 MiB aligned, but for the later slots of a run */
  uint64_t last_used; /* Vpool.tick */
  bool used;
  uint16_t run;       /* the slots of the run this one is the first of, 0: none */
  uint16_t run_first; /* 1 + the first slot of the run this one is part of, 0: none (the slot holds a chunk) */
  uint64_t page_hash[VPOOL_PAGES];
  uint32_t page_sync[VPOOL_PAGES]; /* submission + 1 it was last synced in; 0 = never uploaded */
  /* What draws of the frame `page_frame` (Vpool.frame) read of the slot's
   * page: the bytes from page_from up to page_to (VPOOL_IN_ORDER: an upload
   * waits in order behind some of them). */
  uint32_t page_frame[VPOOL_PAGES];
  uint16_t page_from[VPOOL_PAGES], page_to[VPOOL_PAGES];
  uint32_t out_frame; /* the last frame a dispatch wrote vertices into the slot (vpool_out); 0: none has */
} Vpool_Chunk;

#define VPOOL_IN_ORDER (VPOOL_PAGE_BYTES + 1u)

/* The last uploads' bytes, to see which ones the next upload to the same
 * place changes (vpool_unread). */
#define VPOOL_KEPT_PAGES 512u
#define VPOOL_KEPT_STEP 61u /* moves each slot's, and each pool's, pages to other entries: the same page of two rarely share one */
typedef struct Vpool_Kept {
  uint32_t buffer_id, offset; /* buffer_id 0: none */
  uint8_t bytes[VPOOL_PAGE_BYTES];
} Vpool_Kept;
static Vpool_Kept g_vpool_kept[VPOOL_KEPT_PAGES];

/* Hints from a chunk's address to its slot, checked before use: the scan
 * of every slot on each lookup was 6% of Super Mario Odyssey's GPU thread. */
#define VPOOL_HINTS 256u
_Static_assert(VPOOL_CHUNKS_LARGE < UINT16_MAX && IPOOL_CHUNKS <= VPOOL_CHUNKS && VPOOL_CHUNKS <= VPOOL_CHUNKS_LARGE,
               "a hint holds slot + 1 in 16 bits");

typedef struct Vpool {
  uint32_t buffer_id, chunk_count;
  bool created;
  bool on_gpu;              /* the consumer holds a buffer of this id (also while `created` asks for a larger one) */
  uint64_t tick;
  uint64_t frame_tick;      /* `tick` at this frame's start (vpool_frame) */
  uint64_t draw_tick;       /* `tick` at this draw's start (its first window) */
  uint64_t draw_serial;     /* Raster3d.draw_serial of that draw */
  uint32_t frame;           /* counts PRESENT records, from 1 */
  uint32_t loads, presents; /* chunks loaded over the last `presents` (vpool_frame) */
  uint32_t frame_used;      /* chunks this frame has used so far */
  uint32_t most_used;       /* the most a frame used over the last `presents` */
  uint32_t missed_count;    /* the runs this frame had no room for: their first chunks */
  uint64_t missed[VPOOL_RUNS_MISSED];
  uint32_t runs_from;       /* the first frame that may use runs (vpool_frame) */
  Vpool_Chunk chunks[VPOOL_CHUNKS_LARGE];
  uint16_t hint[VPOOL_HINTS]; /* slot + 1, 0: none */
} Vpool;

static Vpool g_vpool = {.buffer_id = VPOOL_BUFFER_ID, .chunk_count = VPOOL_CHUNKS, .frame = 1u};
static Vpool g_ipool = {.buffer_id = IPOOL_BUFFER_ID, .chunk_count = IPOOL_CHUNKS, .frame = 1u};
static int g_vpool_env_off = -1; /* VOLAND_NO_VPOOL; -1: not read yet */
static uint8_t g_vpool_page[VPOOL_PAGE_BYTES];

/* Pages of the vertex pool a stream-output dispatch wrote (vpool_out): for
 * the words in `written` the pool holds the vertices, and guest memory what
 * it held before. `shadow` is the guest's copy as last seen. A word that
 * differs from it the guest wrote since: those go up alone, and are the
 * guest's again. A game's stream-output buffers share pages with each other
 * and with what the CPU writes, so each word names its buffer: when the
 * guest changed one word of a buffer, it uses the memory for something else,
 * and what it wrote over the rest of it may equal what was there (zeros). */
#define VPOOL_PAGE_WORDS (VPOOL_PAGE_BYTES / 4u)
#define VPOOL_OUT_WAYS 8u
#define VPOOL_OUT_SETS 512u /* with its ways, 16 MiB of pages: Pokemon Scarlet's classroom streams into 3.6 */
#define VPOOL_OUT_SET_SHIFT 55u /* the top 9 bits of a page number times the multiplier (2^64 / the golden ratio) */
#define VPOOL_OUT_SET_MUL 0x9e3779b97f4a7c15ull
_Static_assert(VPOOL_OUT_SETS == 1u << (64u - VPOOL_OUT_SET_SHIFT), "the shift leaves a set's index");
#define VPOOL_OUT_PIN_FRAMES 600u /* a slot written this lately is not reused: its vertices exist nowhere else */
/* An entry of a page written or drawn from this lately is not reused. An
 * older one is, when its set is full: after a change of scene the pages of
 * the one before would keep the new one's vertices on the CPU (Pokemon
 * Scarlet's cafeteria after its classroom). Nothing knows its vertices from
 * the guest's words then: its next use loads the guest's copy. */
#define VPOOL_OUT_KEEP_FRAMES 8u
#define VPOOL_OUT_GAP_WORDS 16u   /* fewer unchanged words between two changed runs go up with them, if the pool's are not newer */
#define VPOOL_OUT_LIVE_FRAMES 2u  /* a page not written for longer is no reason to stream out on the CPU: its memory may be reused */
#define VPOOL_OUT_BUFFERS 32u     /* buffers told apart in a page: a mask has a bit for each */
#define VPOOL_SYNC_OLD UINT32_MAX /* page_sync of an uploaded page to be compared again, whatever the submission */
#define VPOOL_PAGE_SLOTS 2u       /* a page can be in its own chunk's slot and in the one before's */
typedef struct Vpool_Out_Page {
  uint64_t va, hash; /* va 0: none */
  uint32_t frame; /* Vpool.frame of the last dispatch into it */
  uint32_t frame_used; /* ... or draw from it */
  bool recheck;   /* compare the words though the hash is the same */
  uint8_t buffers; /* the next of buffer_va to use */
  uint32_t give;  /* buffers to hand back to the guest: in g_vpool_out_queue (vpool_out_changed) */
  uint32_t shadow[VPOOL_PAGE_WORDS];
  uint32_t written[VPOOL_PAGE_WORDS / 32u];
  uint8_t buffer_of[VPOOL_PAGE_WORDS]; /* of a written word: its buffer's place in the two below */
  uint64_t buffer_va[VPOOL_OUT_BUFFERS];
  /* A shorter one, or one of another stride, at the same address is another buffer: the rest of the old one is not its. */
  uint32_t buffer_bytes[VPOOL_OUT_BUFFERS], buffer_stride[VPOOL_OUT_BUFFERS];
  uint32_t buffer_writer[VPOOL_OUT_BUFFERS]; /* the hash of the vertex program that wrote it last */
} Vpool_Out_Page;
static Vpool_Out_Page g_vpool_out[VPOOL_OUT_SETS * VPOOL_OUT_WAYS];
static uint32_t g_vpool_out_count; /* entries in use */
static Vpool_Out_Page *g_vpool_out_queue[VPOOL_OUT_SETS * VPOOL_OUT_WAYS]; /* each entry at most once */
static uint64_t g_vpool_out_mul = VPOOL_OUT_SET_MUL; /* 0: every page is in the first set (Raster3d.stream_out_one_set) */

/* Vertex programs whose stream output stays on the CPU: something other
 * than a pooled vertex stream read what they wrote (stream_out_elsewhere). */
#define STREAM_OUT_CPU_PROGRAMS 64u
#define STREAM_OUT_CPU_FRAMES 600u /* how long, when the reader was itself only on the CPU for want of room in the pool */
typedef struct Stream_Out_Cpu_Program {
  uint32_t hash;
  uint32_t until; /* Vpool.frame; 0: for good */
} Stream_Out_Cpu_Program;
static Stream_Out_Cpu_Program g_stream_out_cpu_program[STREAM_OUT_CPU_PROGRAMS];
static uint32_t g_stream_out_cpu_programs;

/* The buffers stream output went to lately. One not written in the frames
 * before (a body's shape made once at a load, say, that the skinning then
 * reads every frame) goes through the CPU, into guest memory: were its
 * vertices only in the pool, losing them there would lose them for good.
 * Unless its own vertices are only there: the CPU would read old ones.
 * What a dispatch writes is what the game writes again within frames. */
#define STREAM_OUT_AGAIN_FRAMES 8u
#define STREAM_OUT_AGAIN_WAYS 8u /* a classroom full of bodies streams into thousands of buffers */
#define STREAM_OUT_AGAIN_SETS 4096u
#define STREAM_OUT_AGAIN_SHIFT 52u /* the top 12 bits of an address times VPOOL_OUT_SET_MUL */
_Static_assert(STREAM_OUT_AGAIN_SETS == 1u << (64u - STREAM_OUT_AGAIN_SHIFT), "the shift leaves a set's index");
typedef struct Stream_Out_Again {
  uint64_t va; /* 0: none */
  uint32_t frame; /* Vpool.frame of the last stream output to it */
  bool again;     /* ... which had one in the frames before it */
} Stream_Out_Again;
static Stream_Out_Again g_stream_out_again[STREAM_OUT_AGAIN_SETS * STREAM_OUT_AGAIN_WAYS];

/* Notes a stream output to the buffer at `va`; whether the game writes it every few frames. */
static bool stream_out_again(uint64_t va) {
  Stream_Out_Again *set = &g_stream_out_again[((va * VPOOL_OUT_SET_MUL) >> STREAM_OUT_AGAIN_SHIFT) * STREAM_OUT_AGAIN_WAYS];
  Stream_Out_Again *e = NULL;
  for (uint32_t w = 0; w < STREAM_OUT_AGAIN_WAYS && !e; w++)
    if (set[w].va == va) e = &set[w];
  if (!e) {
    e = &set[0];
    for (uint32_t w = 1; w < STREAM_OUT_AGAIN_WAYS && e->va; w++)
      if (!set[w].va || (int32_t)(set[w].frame - e->frame) < 0) e = &set[w];
    *e = (Stream_Out_Again){va, g_vpool.frame, false};
    return false;
  }
  if (e->frame != g_vpool.frame) e->again = g_vpool.frame - e->frame <= STREAM_OUT_AGAIN_FRAMES;
  e->frame = g_vpool.frame;
  return e->again;
}

static Vpool_Out_Page *vpool_out_set(uint64_t page_va) {
  return &g_vpool_out[((page_va / VPOOL_PAGE_BYTES * g_vpool_out_mul) >> VPOOL_OUT_SET_SHIFT) * VPOOL_OUT_WAYS];
}

static Vpool_Out_Page *vpool_out_page(uint64_t page_va) {
  if (!g_vpool_out_count || !page_va) return NULL;
  Vpool_Out_Page *set = vpool_out_set(page_va);
  for (uint32_t w = 0; w < VPOOL_OUT_WAYS; w++)
    if (set[w].va == page_va) return &set[w];
  return NULL;
}

/* Whether the pool's copy of any of the page's words [from, to) is newer than the guest's. */
static bool vpool_out_written(const Vpool_Out_Page *own, uint32_t from, uint32_t to) {
  for (uint32_t w = from; w < to; w++) {
    if (!(w % 32u) && to - w >= 32u) {
      if (own->written[w / 32u]) return true;
      w += 31u;
    } else if ((own->written[w / 32u] >> (w % 32u)) & 1u) {
      return true;
    }
  }
  return false;
}

/* The buffers (a mask) the guest has written into since: `now` is its copy of the page. */
static uint32_t vpool_out_reused(const Vpool_Out_Page *own, const uint32_t *now) {
  uint32_t reused = 0;
  for (uint32_t w = 0; w < VPOOL_PAGE_WORDS; w++)
    if (now[w] != own->shadow[w] && ((own->written[w / 32u] >> (w % 32u)) & 1u)) reused |= 1u << own->buffer_of[w];
  return reused;
}

/* Whether a dispatch wrote vertices in [va, va + bytes) that the guest has
 * not written over: the CPU would read an old copy. `live`: in the last
 * VPOOL_OUT_LIVE_FRAMES frames only. `writer`: the hash of the vertex
 * program. */
static bool vpool_out_page_owns(const Gpu_Memory *mem, const Vpool_Out_Page *own, uint64_t va, uint64_t bytes, bool live, uint32_t *writer) {
  static uint32_t now[VPOOL_PAGE_WORDS];
  const uint64_t page = own->va;
  if (live && g_vpool.frame - own->frame > VPOOL_OUT_LIVE_FRAMES) return false;
  const uint32_t from = va > page ? (uint32_t)(va - page) / 4u : 0u;
  const uint32_t to = va + bytes < page + VPOOL_PAGE_BYTES ? (uint32_t)(va + bytes - page + 3u) / 4u : VPOOL_PAGE_WORDS;
  if (!vpool_out_written(own, from, to) || !mem->read(mem->user, page, now, VPOOL_PAGE_BYTES)) return false;
  const uint32_t reused = vpool_out_reused(own, now);
  for (uint32_t w = from; w < to; w++) {
    if (!((own->written[w / 32u] >> (w % 32u)) & 1u) || ((reused >> own->buffer_of[w]) & 1u)) continue;
    *writer = own->buffer_writer[own->buffer_of[w]];
    return true;
  }
  return false;
}

static bool vpool_out_owns(const Gpu_Memory *mem, uint64_t va, uint64_t bytes, bool live, uint32_t *writer) {
  if (!g_vpool_out_count || !bytes) return false;
  const uint32_t entries = VPOOL_OUT_SETS * VPOOL_OUT_WAYS;
  const uint64_t first = va & ~(uint64_t)(VPOOL_PAGE_BYTES - 1u);
  if (bytes / VPOOL_PAGE_BYTES > entries) { /* a compute program's window can have any size */
    for (uint32_t i = 0; i < entries; i++) {
      const Vpool_Out_Page *own = &g_vpool_out[i];
      if (own->va >= first && own->va && own->va < va + bytes && vpool_out_page_owns(mem, own, va, bytes, live, writer)) return true;
    }
    return false;
  }
  for (uint64_t page = first; page < va + bytes; page += VPOOL_PAGE_BYTES) {
    const Vpool_Out_Page *own = vpool_out_page(page);
    if (own && vpool_out_page_owns(mem, own, va, bytes, live, writer)) return true;
  }
  return false;
}

static void vpool_out_reset(void) {
  for (uint32_t i = 0; g_vpool_out_count && i < VPOOL_OUT_SETS * VPOOL_OUT_WAYS; i++) g_vpool_out[i].va = 0;
  g_vpool_out_count = 0;
  g_stream_out_cpu_programs = 0;
  memset(g_stream_out_again, 0, sizeof(g_stream_out_again));
}

static void vpool_reset(void) {
  vpool_out_reset();
  Vpool *pools[2] = {&g_vpool, &g_ipool};
  for (uint32_t k = 0; k < 2u; k++) {
    pools[k]->created = false;
    for (uint32_t c = 0; c < pools[k]->chunk_count; c++) pools[k]->chunks[c].used = false;
    memset(pools[k]->hint, 0, sizeof(pools[k]->hint));
    pools[k]->runs_from = 0;
    pools[k]->loads = pools[k]->presents = pools[k]->most_used = pools[k]->frame_used = pools[k]->missed_count = 0;
  }
}

/* The pools of a closed game: the next one starts at the usual size (Tears
 * of the Kingdom grows them to 384 MiB each), nothing held in between. */
static void vpool_process_ended(Gpu_Stream *stream) {
  Vpool *pools[2] = {&g_vpool, &g_ipool};
  const uint32_t chunks[2] = {VPOOL_CHUNKS, IPOOL_CHUNKS};
  for (uint32_t k = 0; k < 2u; k++) {
    if (pools[k]->on_gpu) gpu_stream_write(stream, GPU_REC_BUFFER_DESTROY, &pools[k]->buffer_id, sizeof(pools[k]->buffer_id));
    pools[k]->on_gpu = false;
    pools[k]->chunk_count = chunks[k];
  }
}

/* The entry the bytes at `offset` of `pool`'s buffer are kept in. */
static Vpool_Kept *vpool_kept(const Vpool *pool, uint32_t offset) {
  const uint32_t place = 2u * (offset / VPOOL_SLOT_BYTES) + (pool == &g_ipool);
  return &g_vpool_kept[((offset % VPOOL_SLOT_BYTES) / VPOOL_PAGE_BYTES + place * VPOOL_KEPT_STEP) % VPOOL_KEPT_PAGES];
}

/* Whether an upload of `now` to `chunk`'s page p, at `offset` of the pool's
 * buffer, changes no byte that a draw since the last PRESENT read
 * (GPU_BUFFER_WRITE_UNREAD). A game fills a page of draw data bit by bit, a
 * submission at a time: each upload only adds to what the draws before it
 * read. In order, each one splits the consumer's render pass (Pokemon
 * Scarlet: about 60 a frame, one of them needed). */
static bool vpool_unread(const Vpool *pool, const Vpool_Chunk *chunk, uint32_t p, uint32_t offset, const uint8_t *now) {
  if (chunk->page_frame[p] != pool->frame) return true;
  if (chunk->page_to[p] == VPOOL_IN_ORDER) return false;
  const Vpool_Kept *kept = vpool_kept(pool, offset);
  if (kept->buffer_id != pool->buffer_id || kept->offset != offset) return false;
  const uint32_t from = chunk->page_from[p], to = chunk->page_to[p];
  return memcmp(kept->bytes + from, now + from, to - from) == 0;
}

/* Uploads `now` as `chunk`'s page p at `offset` of the pool's buffer. */
static void vpool_upload(const Vpool *pool, Raster3d *r, Vpool_Chunk *chunk, uint32_t p, uint32_t offset, const uint8_t *now) {
  const bool unread = vpool_unread(pool, chunk, p, offset, now);
  const Gpu_Rec_Buffer_Write head = {pool->buffer_id, offset, VPOOL_PAGE_BYTES, unread ? GPU_BUFFER_WRITE_UNREAD : 0u};
  uint8_t *rec = gpu_stream_begin(r->gpu, GPU_REC_BUFFER_WRITE, (uint32_t)sizeof(head) + VPOOL_PAGE_BYTES);
  memcpy(rec, &head, sizeof(head));
  memcpy(rec + sizeof(head), now, VPOOL_PAGE_BYTES);
  gpu_stream_end(r->gpu);
  r->gpu_stats.vpool_upload_bytes += VPOOL_PAGE_BYTES;
  Vpool_Kept *kept = vpool_kept(pool, offset);
  kept->buffer_id = pool->buffer_id;
  kept->offset = offset;
  memcpy(kept->bytes, now, VPOOL_PAGE_BYTES);
  if (!unread) { /* the consumer puts it in after the records before it: the frame's later ones follow in order too */
    chunk->page_frame[p] = pool->frame;
    chunk->page_from[p] = 0u;
    chunk->page_to[p] = VPOOL_IN_ORDER;
  }
}

/* Notes that a draw reads bytes [from, to) of `chunk`'s page p. */
static void vpool_note_read(const Vpool *pool, Vpool_Chunk *chunk, uint32_t p, uint32_t from, uint32_t to) {
  if (chunk->page_frame[p] != pool->frame) {
    chunk->page_frame[p] = pool->frame;
    chunk->page_from[p] = (uint16_t)from;
    chunk->page_to[p] = (uint16_t)to;
    return;
  }
  if (from < chunk->page_from[p]) chunk->page_from[p] = (uint16_t)from;
  if (to > chunk->page_to[p]) chunk->page_to[p] = (uint16_t)to;
}

/* Whether the slot holds the chunk at `base`. A run's slots do not: they
 * have the guest's bytes alone, never vertices a dispatch wrote. */
static bool vpool_holds(const Vpool_Chunk *chunk, uint64_t base) { return chunk->used && !chunk->run_first && chunk->va == base; }

/* The slot of `pool` holding the chunk at `base` (1 MiB aligned), or NULL. */
static Vpool_Chunk *vpool_loaded(Vpool *pool, uint64_t base) {
  uint16_t *hint = &pool->hint[(base / VPOOL_CHUNK_BYTES) % VPOOL_HINTS];
  if (*hint && vpool_holds(&pool->chunks[*hint - 1u], base)) return &pool->chunks[*hint - 1u];
  for (uint32_t c = 0; c < pool->chunk_count; c++)
    if (vpool_holds(&pool->chunks[c], base)) {
      *hint = (uint16_t)(c + 1u);
      return &pool->chunks[c];
    }
  return NULL;
}

/* Slot k (of VPOOL_PAGE_SLOTS) of the vertex pool that holds the guest page
 * at `page_va`, as its page *p; NULL: not loaded. */
static Vpool_Chunk *vpool_page_slot(uint64_t page_va, uint32_t k, uint32_t *p) {
  const uint64_t chunk_va = (page_va & ~(uint64_t)(VPOOL_CHUNK_BYTES - 1u)) - (uint64_t)k * VPOOL_CHUNK_BYTES;
  if (page_va - chunk_va >= VPOOL_SLOT_BYTES) return NULL;
  *p = (uint32_t)(page_va - chunk_va) / VPOOL_PAGE_BYTES;
  return vpool_loaded(&g_vpool, chunk_va);
}

/* Whether the slot has vertices that exist nowhere else. */
static bool vpool_pinned(const Vpool *pool, const Vpool_Chunk *chunk) {
  return chunk->used && chunk->out_frame && pool->frame - chunk->out_frame < VPOOL_OUT_PIN_FRAMES;
}

static uint32_t vpool_offset(const Vpool *pool, const Vpool_Chunk *chunk, uint32_t p) {
  return (uint32_t)(chunk - pool->chunks) * VPOOL_SLOT_BYTES + p * VPOOL_PAGE_BYTES;
}

/* An upload into page p of `chunk` goes in after the records before it: the frame's later ones follow in order too. */
static void vpool_in_order(const Vpool *pool, Vpool_Chunk *chunk, uint32_t p) {
  chunk->page_frame[p] = pool->frame;
  chunk->page_from[p] = 0u;
  chunk->page_to[p] = VPOOL_IN_ORDER;
}

/* Words [from, to) of `now`, the guest's page at `page_va`, into every slot
 * of the vertex pool that holds the page. */
static void vpool_out_upload(Raster3d *r, uint64_t page_va, const uint32_t *now, uint32_t from, uint32_t to) {
  for (uint32_t k = 0; k < VPOOL_PAGE_SLOTS; k++) {
    uint32_t p = 0;
    Vpool_Chunk *chunk = vpool_page_slot(page_va, k, &p);
    if (!chunk || !chunk->page_sync[p]) continue;
    const uint32_t at = vpool_offset(&g_vpool, chunk, p);
    const bool unread = chunk->page_frame[p] != g_vpool.frame ||
                        (chunk->page_to[p] != VPOOL_IN_ORDER && (to * 4u <= chunk->page_from[p] || from * 4u >= chunk->page_to[p]));
    const Gpu_Rec_Buffer_Write head = {g_vpool.buffer_id, at + from * 4u, (to - from) * 4u, unread ? GPU_BUFFER_WRITE_UNREAD : 0u};
    const uint32_t bytes = (uint32_t)sizeof(head) + head.bytes;
    uint8_t *rec = gpu_stream_begin(r->gpu, GPU_REC_BUFFER_WRITE, (bytes + 7u) & ~7u);
    memcpy(rec, &head, sizeof(head));
    memcpy(rec + sizeof(head), now + from, head.bytes);
    memset(rec + bytes, 0, ((bytes + 7u) & ~7u) - bytes);
    gpu_stream_end(r->gpu);
    r->gpu_stats.vpool_upload_bytes += head.bytes;
    if (!unread) vpool_in_order(&g_vpool, chunk, p);
    Vpool_Kept *kept = vpool_kept(&g_vpool, at);
    if (kept->buffer_id == g_vpool.buffer_id && kept->offset == at) memcpy(kept->bytes + from * 4u, now + from, head.bytes);
  }
}

/* The page's place for buffer `of` of the page `from`, as a mask; 0: none of its words are vertices of it. */
static uint32_t vpool_out_holds(const Vpool_Out_Page *own, const Vpool_Out_Page *from, uint32_t of) {
  for (uint32_t b = 0; b < VPOOL_OUT_BUFFERS; b++) {
    if (own->buffer_va[b] != from->buffer_va[of] || own->buffer_bytes[b] != from->buffer_bytes[of] ||
        own->buffer_stride[b] != from->buffer_stride[of])
      continue;
    for (uint32_t w = 0; w < VPOOL_PAGE_WORDS; w++)
      if (own->buffer_of[w] == b && ((own->written[w / 32u] >> (w % 32u)) & 1u)) return 1u << b;
  }
  return 0;
}

/* The guest's copy of a page dispatches wrote is `words` (its hash `hash`):
 * what the guest changed since goes up, and all of a buffer it wrote into,
 * or that `give` has. A page with no vertices left is an ordinary one again.
 * Returns the buffers handed back. */
static uint32_t vpool_out_give(Raster3d *r, Vpool_Out_Page *own, const uint32_t *words, uint64_t hash) {
  const uint32_t n = VPOOL_PAGE_WORDS;
  const uint64_t page_va = own->va;
  const uint32_t reused = own->give | vpool_out_reused(own, words);
  own->give = 0;
  uint32_t from = n, to = 0;
  for (uint32_t i = 0; i < n; i++) {
    const bool back = ((own->written[i / 32u] >> (i % 32u)) & 1u) && ((reused >> own->buffer_of[i]) & 1u);
    if (!back && words[i] == own->shadow[i]) continue;
    if (from < n && (i - to > VPOOL_OUT_GAP_WORDS || vpool_out_written(own, to, i))) {
      vpool_out_upload(r, page_va, words, from, to);
      from = n;
    }
    own->written[i / 32u] &= ~(1u << (i % 32u));
    if (from == n) from = i;
    to = i + 1u;
  }
  if (from < n) {
    vpool_out_upload(r, page_va, words, from, to);
    r->gpu_stats.stream_out_pages_changed++;
  }
  memcpy(own->shadow, words, sizeof(own->shadow));
  own->hash = hash;
  own->recheck = false;
  if (!vpool_out_written(own, 0, n)) {
    for (uint32_t k = 0; k < VPOOL_PAGE_SLOTS; k++) {
      uint32_t p = 0;
      Vpool_Chunk *chunk = vpool_page_slot(page_va, k, &p);
      if (chunk && chunk->page_sync[p]) chunk->page_hash[p] = hash;
    }
    if (own->frame != g_vpool.frame) {
      own->va = 0;
      g_vpool_out_count--;
    }
  }
  return reused;
}

/* The guest changed the page: it gets its words back, and the buffers it
 * wrote into in their other pages too. Those may show other buffers changed,
 * and so on: a queue, for the web's stack is small. */
static void vpool_out_changed(Raster3d *r, const Gpu_Memory *mem, Vpool_Out_Page *own) {
  static uint32_t words[VPOOL_PAGE_WORDS];
  const uint32_t size = VPOOL_OUT_SETS * VPOOL_OUT_WAYS;
  uint32_t head = 0, waiting = 1;
  g_vpool_out_queue[0] = own;
  while (waiting) {
    Vpool_Out_Page *e = g_vpool_out_queue[head];
    head = (head + 1u) % size;
    waiting--;
    if (!mem->read(mem->user, e->va, words, VPOOL_PAGE_BYTES)) {
      e->give = 0;
      continue;
    }
    const uint32_t gone = vpool_out_give(r, e, words, page_hash((const uint8_t *)words, VPOOL_PAGE_BYTES));
    for (uint32_t b = 0; b < VPOOL_OUT_BUFFERS; b++) { /* e's buffers keep their names, in use or not */
      if (!((gone >> b) & 1u)) continue;
      const uint64_t end = e->buffer_va[b] + e->buffer_bytes[b];
      for (uint64_t page = e->buffer_va[b] & ~(uint64_t)(VPOOL_PAGE_BYTES - 1u); page < end; page += VPOOL_PAGE_BYTES) {
        Vpool_Out_Page *other = vpool_out_page(page);
        const uint32_t held = other ? vpool_out_holds(other, e, b) : 0u;
        if (!held) continue;
        if (!other->give) g_vpool_out_queue[(head + waiting++) % size] = other;
        other->give |= held;
      }
    }
  }
}

/* Page p of `chunk` as guest memory has it now, but for the vertices
 * dispatches wrote into it. False: the guest's page cannot be read. */
static bool vpool_sync_page(Vpool *pool, Raster3d *r, const Gpu_Memory *mem, Vpool_Chunk *chunk, uint32_t p) {
  const uint32_t stamp = r->submission + 1u;
  if (chunk->page_sync[p] == stamp) return true;
  const uint64_t page_va = chunk->va + (uint64_t)p * VPOOL_PAGE_BYTES;
  uint64_t hash = 0;
  if (!guest_hash(mem, page_va, VPOOL_PAGE_BYTES, &hash)) return false;
  Vpool_Out_Page *own = pool == &g_vpool && !chunk->run_first ? vpool_out_page(page_va) : NULL;
  if (own) own->frame_used = g_vpool.frame;
  if (own && (own->recheck || own->hash != hash)) {
    vpool_out_changed(r, mem, own);
    if (!own->va) own = NULL;
  }
  if (own && !chunk->page_sync[p] && vpool_out_written(own, 0, VPOOL_PAGE_WORDS)) {
    /* Dispatches wrote the page while another slot held it, or before this one was reused: this one does without. */
    r->gpu_stats.stream_out_pages_lost++;
    uint32_t other_p = 0;
    const Vpool_Chunk *other = vpool_page_slot(page_va, chunk->va + VPOOL_CHUNK_BYTES > page_va ? 1u : 0u, &other_p);
    if (!other || !other->page_sync[other_p]) memset(own->written, 0, sizeof(own->written)); /* and so do all */
  }
  if (own && own->recheck) return false; /* vpool_out_changed could not read it */
  if (own) hash = own->hash;
  if (!chunk->page_sync[p] || (!own && chunk->page_hash[p] != hash)) {
    /* What goes up is what the hash is of: a guest thread may have gone on
     * writing since. The entry holds the page as it hashed it. */
    const void *now = own ? (const void *)own->shadow : (const void *)g_vpool_page;
    if (!own) {
      if (!mem->read(mem->user, page_va, g_vpool_page, VPOOL_PAGE_BYTES)) return false;
      hash = page_hash(g_vpool_page, VPOOL_PAGE_BYTES);
    }
    vpool_upload(pool, r, chunk, p, vpool_offset(pool, chunk, p), now);
  }
  chunk->page_hash[p] = hash;
  chunk->page_sync[p] = stamp;
  return true;
}

/* Whether `pool` can be used for the draw's stream of `bytes`; creates its buffer. */
static bool vpool_ready(Vpool *pool, Raster3d *r, uint64_t bytes) {
  if (g_vpool_env_off < 0) g_vpool_env_off = getenv("VOLAND_NO_VPOOL") ? 1 : 0;
  if (g_vpool_env_off || r->no_vertex_pool || !r->gpu || !bytes) return false;
  if (!pool->created) {
    const uint32_t create[2] = {pool->buffer_id, VPOOL_SLOT_BYTES * pool->chunk_count};
    gpu_stream_write(r->gpu, GPU_REC_BUFFER_CREATE, create, sizeof(create));
    pool->created = pool->on_gpu = true;
  }
  if (pool->draw_serial != r->draw_serial) {
    pool->draw_serial = r->draw_serial;
    pool->draw_tick = pool->tick;
  }
  return true;
}

/* The slots of the run that starts at `first` hold nothing any more. */
static void vpool_run_free(Vpool_Chunk *first) {
  for (uint32_t c = first->run; c-- > 0;) {
    first[c].used = false;
    first[c].run_first = 0;
    first[c].run = 0;
  }
}

/* The slot is about to hold guest memory from `va` on: nothing of it is
 * uploaded yet. The run it was part of is no more. */
static void vpool_take(Vpool *pool, Raster3d *r, Vpool_Chunk *chunk, uint64_t va) {
  if (chunk->used && chunk->run_first) vpool_run_free(&pool->chunks[chunk->run_first - 1u]);
  chunk->used = true;
  chunk->va = va;
  chunk->run = chunk->run_first = 0;
  chunk->out_frame = 0;
  memset(chunk->page_sync, 0, sizeof(chunk->page_sync));
  r->gpu_stats.vpool_chunk_loads++;
  pool->loads++;
}

/* The slot for guest [va, va + bytes), given a chunk if it has none; its
 * pages are not synced yet. NULL: read it inline. */
static Vpool_Chunk *vpool_slot(Vpool *pool, Raster3d *r, uint64_t va, uint64_t bytes) {
  const uint64_t base = va & ~(uint64_t)(VPOOL_CHUNK_BYTES - 1u);
  if (va + bytes > base + VPOOL_SLOT_BYTES || !vpool_ready(pool, r, bytes)) return NULL;
  Vpool_Chunk *chunk = NULL, *victim = NULL, *latest = NULL;
  uint16_t *hint = &pool->hint[(base / VPOOL_CHUNK_BYTES) % VPOOL_HINTS];
  if (*hint && vpool_holds(&pool->chunks[*hint - 1u], base)) chunk = &pool->chunks[*hint - 1u];
  /* The victim: an unused slot, else the least recently used one not used
   * this frame. When the frame has used every slot, the most recently used
   * one an earlier draw used (never one this draw's other streams sit in):
   * least recently used first would evict, under a frame's cyclic reuse of
   * more chunks than the pool holds, each chunk just before the next frame
   * needs it again - all of them reloaded every frame. */
  for (uint32_t c = 0; c < pool->chunk_count && !chunk; c++) {
    Vpool_Chunk *e = &pool->chunks[c];
    if (vpool_holds(e, base)) chunk = e;
    else if (vpool_pinned(pool, e)) continue;
    else if (!e->used || e->last_used <= pool->frame_tick) {
      if (!victim || !e->used || (victim->used && e->last_used < victim->last_used)) victim = e;
    } else if (e->last_used <= pool->draw_tick && (!latest || e->last_used > latest->last_used)) {
      latest = e;
    }
  }
  if (!chunk) {
    chunk = victim ? victim : latest;
    if (!chunk) return NULL; /* every slot holds this draw's own streams, or streamed-out vertices: inline */
    vpool_take(pool, r, chunk, base);
    pool->frame_used++;
  } else if (chunk->last_used <= pool->frame_tick) {
    pool->frame_used++;
  }
  chunk->last_used = ++pool->tick;
  *hint = (uint16_t)(chunk - pool->chunks + 1);
  return chunk;
}

/* No room for a run at `base`: counts it once a frame as what a pool with
 * room would have loaded, for vpool_frame to grow this one. (Many draws of a
 * frame read the same range.) */
static void vpool_run_missed(Vpool *pool, uint64_t base, uint32_t slots) {
  for (uint32_t k = 0; k < pool->missed_count; k++)
    if (pool->missed[k] == base) return;
  if (pool->missed_count == VPOOL_RUNS_MISSED) return;
  pool->missed[pool->missed_count++] = base;
  pool->loads += slots;
  pool->frame_used += slots;
}

/* The CPU wrote guest [va, va + bytes) in the middle of a submission: the
 * next draw that reads its pages, in either pool, compares them again. */
static void vpool_compare_again(uint64_t va, uint64_t bytes) {
  Vpool *pools[2] = {&g_vpool, &g_ipool};
  for (uint32_t k = 0; bytes && k < 2u; k++)
    for (uint32_t c = 0; c < pools[k]->chunk_count; c++) {
      Vpool_Chunk *e = &pools[k]->chunks[c];
      if (!e->used || e->va >= va + bytes || va >= e->va + VPOOL_SLOT_BYTES) continue;
      const uint32_t from = va > e->va ? (uint32_t)((va - e->va) / VPOOL_PAGE_BYTES) : 0u;
      const uint64_t end = va + bytes - e->va;
      const uint32_t to = end < VPOOL_SLOT_BYTES ? (uint32_t)((end - 1u) / VPOOL_PAGE_BYTES) + 1u : VPOOL_PAGES;
      for (uint32_t p = from; p < to; p++)
        if (e->page_sync[p]) e->page_sync[p] = VPOOL_SYNC_OLD;
    }
}

/* The offset in `pool`'s buffer of guest [va, va + bytes), too long for one
 * slot, in a run of them, synced. False: read it inline. */
static bool vpool_run(Vpool *pool, Raster3d *r, const Gpu_Memory *mem, uint64_t va, uint64_t bytes, uint32_t *offset) {
  const uint64_t base = va & ~(uint64_t)(VPOOL_CHUNK_BYTES - 1u);
  uint32_t writer = 0;
  if (pool->frame < pool->runs_from || bytes > (uint64_t)VPOOL_RUN_SLOTS * VPOOL_SLOT_BYTES - VPOOL_CHUNK_BYTES || !vpool_ready(pool, r, bytes) ||
      (pool == &g_vpool && vpool_out_owns(mem, va, bytes, false, &writer)))
    return false;
  Vpool_Chunk *first = NULL;
  for (uint32_t c = 0; c < pool->chunk_count && !first; c++) {
    Vpool_Chunk *e = &pool->chunks[c];
    if (e->used && e->run && e->va <= va && va + bytes <= e->va + (uint64_t)e->run * VPOOL_SLOT_BYTES) first = e;
  }
  if (!first) {
    /* The neighbours whose latest use is the longest ago, none of them this frame's. */
    const uint32_t slots = (uint32_t)((va + bytes - base + VPOOL_SLOT_BYTES - 1u) / VPOOL_SLOT_BYTES);
    uint64_t best = UINT64_MAX;
    for (uint32_t c = 0; c + slots <= pool->chunk_count; c++) {
      uint64_t latest = 0;
      uint32_t k = 0;
      for (; k < slots; k++) {
        const Vpool_Chunk *e = &pool->chunks[c + k];
        if (e->used && (e->last_used > pool->frame_tick || vpool_pinned(pool, e))) break;
        if (e->used && e->last_used > latest) latest = e->last_used;
      }
      if (k < slots || latest >= best) continue;
      best = latest;
      first = &pool->chunks[c];
    }
    if (!first) {
      vpool_run_missed(pool, base, slots);
      return false;
    }
    for (uint32_t k = 0; k < slots; k++) vpool_take(pool, r, &first[k], base + (uint64_t)k * VPOOL_SLOT_BYTES);
    for (uint32_t k = 0; k < slots; k++) first[k].run_first = (uint16_t)(first - pool->chunks + 1);
    first->run = (uint16_t)slots;
    pool->frame_used += slots;
  } else if (first->last_used <= pool->frame_tick) {
    pool->frame_used += first->run;
  }
  pool->tick++;
  for (uint32_t k = 0; k < first->run; k++) first[k].last_used = pool->tick;
  const uint64_t from = va - first->va, end = from + bytes;
  for (uint64_t page = from / VPOOL_PAGE_BYTES; page <= (end - 1u) / VPOOL_PAGE_BYTES; page++) {
    Vpool_Chunk *chunk = &first[page / VPOOL_PAGES];
    const uint32_t p = (uint32_t)(page % VPOOL_PAGES);
    const uint64_t at = page * VPOOL_PAGE_BYTES;
    if (!vpool_sync_page(pool, r, mem, chunk, p)) return false;
    vpool_note_read(pool, chunk, p, from > at ? (uint32_t)(from - at) : 0u,
                    end - at < VPOOL_PAGE_BYTES ? (uint32_t)(end - at) : VPOOL_PAGE_BYTES);
  }
  r->gpu_stats.vpool_runs++;
  *offset = (uint32_t)(first - pool->chunks) * VPOOL_SLOT_BYTES + (uint32_t)from;
  return true;
}

/* The offset in `pool`'s buffer of guest [va, va + bytes), synced; false:
 * read it inline. */
static bool vpool_window(Vpool *pool, Raster3d *r, const Gpu_Memory *mem, uint64_t va, uint64_t bytes, uint32_t *offset) {
  if (va + bytes > (va & ~(uint64_t)(VPOOL_CHUNK_BYTES - 1u)) + VPOOL_SLOT_BYTES) return vpool_run(pool, r, mem, va, bytes, offset);
  Vpool_Chunk *chunk = vpool_slot(pool, r, va, bytes);
  if (!chunk) return false;
  const uint32_t first = (uint32_t)(va - chunk->va), end = first + (uint32_t)bytes;
  for (uint32_t p = first / VPOOL_PAGE_BYTES; p <= (end - 1u) / VPOOL_PAGE_BYTES; p++) {
    const uint32_t at = p * VPOOL_PAGE_BYTES;
    if (!vpool_sync_page(pool, r, mem, chunk, p)) return false;
    vpool_note_read(pool, chunk, p, first > at ? first - at : 0u, end - at < VPOOL_PAGE_BYTES ? end - at : VPOOL_PAGE_BYTES);
  }
  *offset = (uint32_t)(chunk - pool->chunks) * VPOOL_SLOT_BYTES + first;
  return true;
}

/* Where in the pool's buffer guest memory lies: byte `at` stands for the
 * first byte asked for (it wraps when the place starts further on), and
 * bytes [lo, hi) are the place's own. */
typedef struct Vpool_Place {
  uint32_t at, lo, hi;
} Vpool_Place;

/* `own`'s entry goes to another page: where the pool holds vertices, its page is loaded again when next used. */
static void vpool_out_forget(Raster3d *r, const Vpool_Out_Page *own) {
  if (!vpool_out_written(own, 0, VPOOL_PAGE_WORDS)) return;
  r->gpu_stats.stream_out_pages_lost++;
  for (uint32_t k = 0; k < VPOOL_PAGE_SLOTS; k++) {
    uint32_t p = 0;
    Vpool_Chunk *chunk = vpool_page_slot(own->va, k, &p);
    if (chunk) chunk->page_sync[p] = 0; /* never uploaded */
  }
}

/* The guest page at `page_va`, about to be written by a dispatch: every slot
 * holding it has the guest's bytes as of the same moment, but for vertices,
 * and an entry remembers those. NULL: the page cannot be read, or its set is
 * full of pages written in the last frames. */
static Vpool_Out_Page *vpool_out_take(Raster3d *r, const Gpu_Memory *mem, uint64_t page_va) {
  Vpool_Out_Page *own = vpool_out_page(page_va);
  const bool known = own != NULL;
  if (!known) {
    Vpool_Out_Page *set = vpool_out_set(page_va);
    for (uint32_t w = 0; w < VPOOL_OUT_WAYS; w++) {
      Vpool_Out_Page *e = &set[w];
      if (e->va && g_vpool.frame - e->frame_used < VPOOL_OUT_KEEP_FRAMES) continue;
      if (!own || (own->va && (!e->va || (int32_t)(e->frame_used - own->frame_used) < 0))) own = e;
    }
    if (!own || !mem->read(mem->user, page_va, g_vpool_page, VPOOL_PAGE_BYTES)) return NULL;
    if (own->va) vpool_out_forget(r, own);
    else g_vpool_out_count++;
    own->va = page_va;
    own->hash = page_hash(g_vpool_page, VPOOL_PAGE_BYTES);
    own->recheck = false;
    own->buffers = 0;
    own->give = 0;
    memset(own->buffer_va, 0, sizeof(own->buffer_va));
    memcpy(own->shadow, g_vpool_page, sizeof(own->shadow));
    memset(own->written, 0, sizeof(own->written));
  }
  own->frame = own->frame_used = g_vpool.frame;
  for (uint32_t k = 0; k < VPOOL_PAGE_SLOTS; k++) {
    uint32_t p = 0;
    Vpool_Chunk *chunk = vpool_page_slot(page_va, k, &p);
    if (!chunk) continue;
    if (known) {
      if (!chunk->page_sync[p] && !vpool_sync_page(&g_vpool, r, mem, chunk, p)) return NULL;
    } else {
      if (!chunk->page_sync[p] || chunk->page_hash[p] != own->hash)
        vpool_upload(&g_vpool, r, chunk, p, vpool_offset(&g_vpool, chunk, p), g_vpool_page);
      chunk->page_hash[p] = own->hash;
      chunk->page_sync[p] = r->submission + 1u;
    }
    /* What the CPU uploads there this frame goes in after the dispatch. */
    vpool_in_order(&g_vpool, chunk, p);
  }
  return own;
}

/* The place of the buffer of `bytes` at `va`, its vertices `stride` apart, among those of the page. */
static uint8_t vpool_out_buffer(Vpool_Out_Page *own, uint64_t va, uint32_t bytes, uint32_t stride, uint32_t writer) {
  uint32_t b = 0;
  while (b < VPOOL_OUT_BUFFERS && (own->buffer_va[b] != va || own->buffer_bytes[b] != bytes || own->buffer_stride[b] != stride)) b++;
  if (b == VPOOL_OUT_BUFFERS) { /* a place no vertex names, else the next in turn */
    uint32_t named = 0;
    for (uint32_t w = 0; w < VPOOL_PAGE_WORDS; w++)
      if ((own->written[w / 32u] >> (w % 32u)) & 1u) named |= 1u << own->buffer_of[w];
    b = ~named ? (uint32_t)__builtin_ctz(~named) : own->buffers;
    own->buffers = (uint8_t)((b + 1u) % VPOOL_OUT_BUFFERS);
    own->buffer_va[b] = va;
    own->buffer_bytes[b] = bytes;
    own->buffer_stride[b] = stride;
  }
  own->buffer_writer[b] = writer;
  return (uint8_t)b;
}

/* A dispatch of vertex program `writer` stores `words` words a vertex,
 * `stride` bytes apart, from guest `va` on, in pages taken (vpool_out): they
 * are newer than the guest's, whatever it wrote there until now. */
static bool vpool_out_mark(const Gpu_Memory *mem, uint64_t va, uint32_t vertices, uint32_t stride, uint32_t words, uint32_t writer) {
  const uint64_t end = va + (uint64_t)(vertices - 1u) * stride + words * 4u;
  static uint32_t now[VPOOL_PAGE_WORDS];
  Vpool_Out_Page *own = NULL;
  uint64_t page = 0;
  uint8_t buffer = 0;
  for (uint32_t i = 0; i < vertices; i++) {
    for (uint32_t c = 0; c < words; c++) {
      const uint64_t at = va + (uint64_t)i * stride + c * 4u;
      if (!own || at - page >= VPOOL_PAGE_BYTES) {
        page = at & ~(uint64_t)(VPOOL_PAGE_BYTES - 1u);
        own = vpool_out_page(page);
        const uint64_t to = end < page + VPOOL_PAGE_BYTES ? end : page + VPOOL_PAGE_BYTES;
        if (!own || !mem->read(mem->user, at, now + (at - page) / 4u, (uint32_t)(to - at))) return false;
        buffer = vpool_out_buffer(own, va, (uint32_t)(end - va), stride, writer);
      }
      const uint32_t w = (uint32_t)(at - page) / 4u;
      if (own->shadow[w] != now[w]) own->recheck = true; /* `hash` is of what the shadow was */
      own->shadow[w] = now[w];
      own->buffer_of[w] = buffer;
      own->written[w / 32u] |= 1u << (w % 32u);
    }
  }
  return true;
}

/* The places guest [va, va + bytes) has in the vertex pool, for a dispatch
 * to write: its own chunk's slot, and either the slot before, when that one
 * is loaded and runs on over it, or the next chunk's when it runs into it
 * (a draw reading the vertices from there on finds them in that slot).
 * Unused places are empty (lo = hi). False: the CPU writes guest memory. */
static bool vpool_out(Raster3d *r, const Gpu_Memory *mem, uint64_t va, uint64_t bytes, Vpool_Place place[WGSL_SO_PLACES]) {
  memset(place, 0, sizeof(*place) * WGSL_SO_PLACES);
  const uint64_t base = va & ~(uint64_t)(VPOOL_CHUNK_BYTES - 1u), end = va + bytes;
  Vpool_Chunk *before = va - base < VPOOL_SLOT_BYTES - VPOOL_CHUNK_BYTES ? vpool_loaded(&g_vpool, base - VPOOL_CHUNK_BYTES) : NULL;
  const bool runs_on = end > base + VPOOL_CHUNK_BYTES;
  if (before && runs_on) return false; /* three places */
  Vpool_Chunk *chunks[WGSL_SO_PLACES] = {vpool_slot(&g_vpool, r, va, bytes), before};
  if (!chunks[0]) return false;
  if (runs_on) chunks[1] = vpool_slot(&g_vpool, r, base + VPOOL_CHUNK_BYTES, end - base - VPOOL_CHUNK_BYTES);
  if (runs_on && !chunks[1]) return false;
  for (uint32_t k = 0; k < WGSL_SO_PLACES; k++) {
    Vpool_Chunk *chunk = chunks[k];
    if (!chunk || (k && !chunk->used)) continue;
    const uint64_t lo = va > chunk->va ? va : chunk->va;
    const uint64_t hi = end < chunk->va + VPOOL_SLOT_BYTES ? end : chunk->va + VPOOL_SLOT_BYTES;
    if (lo >= hi) continue;
    chunk->out_frame = g_vpool.frame;
    const uint32_t slot = (uint32_t)(chunk - g_vpool.chunks) * VPOOL_SLOT_BYTES;
    place[k].at = slot + (uint32_t)va - (uint32_t)chunk->va;
    place[k].lo = slot + (uint32_t)(lo - chunk->va);
    place[k].hi = slot + (uint32_t)(hi - chunk->va);
  }
  for (uint64_t page = va & ~(uint64_t)(VPOOL_PAGE_BYTES - 1u); page < end; page += VPOOL_PAGE_BYTES)
    if (!vpool_out_take(r, mem, page)) return false;
  return true;
}

/* The CPU streamed vertices into guest [va, va + bytes): the next use of
 * those pages compares them again, in this submission too, and where a
 * dispatch had written, the CPU's go up though the guest's copy may have
 * held the same words all along. */
static void vpool_out_cpu_wrote(const Gpu_Memory *mem, uint64_t va, uint64_t bytes) {
  static uint32_t now[VPOOL_PAGE_WORDS];
  vpool_compare_again(va, bytes);
  for (uint64_t page = va & ~(uint64_t)(VPOOL_PAGE_BYTES - 1u); bytes && page < va + bytes; page += VPOOL_PAGE_BYTES) {
    Vpool_Out_Page *own = vpool_out_page(page);
    if (!own || !mem->read(mem->user, page, now, VPOOL_PAGE_BYTES)) continue;
    const uint32_t from = va > page ? (uint32_t)(va - page) / 4u : 0u;
    const uint32_t to = va + bytes < page + VPOOL_PAGE_BYTES ? (uint32_t)(va + bytes - page + 3u) / 4u : VPOOL_PAGE_WORDS;
    for (uint32_t w = from; w < to; w++)
      if ((own->written[w / 32u] >> (w % 32u)) & 1u) own->shadow[w] = ~now[w];
    own->recheck = true;
  }
}

/* Whether the stream output of the vertex program with this hash stays on the CPU. */
static bool stream_out_kept_on_cpu(uint32_t hash) {
  for (uint32_t i = 0; i < g_stream_out_cpu_programs; i++) {
    Stream_Out_Cpu_Program *e = &g_stream_out_cpu_program[i];
    if (e->hash != hash) continue;
    if (!e->until || (int32_t)(e->until - g_vpool.frame) > 0) return true;
    *e = g_stream_out_cpu_program[--g_stream_out_cpu_programs];
    return false;
  }
  return false;
}

/* Something other than a pooled vertex stream is about to read guest [va,
 * va + bytes): the CPU, a mirror, a copy. Where the vertices there are only
 * in the pool, the program that streamed them out runs on the CPU from now
 * on (`passing`: for a while): this read sees an old copy, the next ones do
 * not (as raster3d_cpu_reads does for compute programs). */
static bool stream_out_cpu_for_good(uint32_t hash) {
  for (uint32_t i = 0; i < g_stream_out_cpu_programs; i++)
    if (g_stream_out_cpu_program[i].hash == hash) return !g_stream_out_cpu_program[i].until;
  return false;
}

static void stream_out_elsewhere(Raster3d *r, const Gpu_Memory *mem, uint64_t va, uint64_t bytes, bool passing, const char *reader) {
  uint32_t writer = 0;
  if (!vpool_out_owns(mem, va, bytes, true, &writer)) return;
  r->gpu_stats.stream_out_stale++;
  if (stream_out_kept_on_cpu(writer)) return;
  for (uint32_t i = g_stream_out_cpu_programs; g_stream_out_cpu_programs == STREAM_OUT_CPU_PROGRAMS && i-- > 0;) {
    const uint32_t until = g_stream_out_cpu_program[i].until; /* full: programs whose time is over make room */
    if (until && (int32_t)(until - g_vpool.frame) <= 0) g_stream_out_cpu_program[i] = g_stream_out_cpu_program[--g_stream_out_cpu_programs];
  }
  if (g_stream_out_cpu_programs == STREAM_OUT_CPU_PROGRAMS) return;
  g_stream_out_cpu_program[g_stream_out_cpu_programs++] =
      (Stream_Out_Cpu_Program){writer, passing ? (g_vpool.frame + STREAM_OUT_CPU_FRAMES) | 1u : 0u};
  log_warn("[gpu] vertex program %08x streams out on the CPU %s: %s reads what it wrote (0x%llx, %llu bytes)", writer,
           passing ? "for a while" : "from now on", reader, (unsigned long long)va, (unsigned long long)bytes);
}

/* At a present: a pool that loaded more chunks than it holds over the last
 * VPOOL_GROW_PRESENTS presents thrashes. Once Lookout Landing in Tears of
 * the Kingdom has streamed in, a frame touches more than 80 chunks: ~1,000
 * chunk loads a frame, each page a 4 KiB buffer write that ended the render
 * pass using its slot - the GPU worker spent 82% of its time collecting
 * garbage and the game fell from 8.6 to 4-5 fps over ten minutes. On a
 * GPU_DEVICE_LARGE_BUFFERS device such a pool grows, up to
 * VPOOL_CHUNKS_LARGE, to the most chunks a frame used plus
 * VPOOL_GROW_MARGIN (Lookout Landing: ~275 vertex and ~245 index chunks):
 * its buffer is created again, larger, with what the old one held. Past the cap
 * the victims vpool_window picks keep the reloads to about the chunks a
 * frame uses past the pool's size. */
static void vpool_frame(Raster3d *r) {
  Vpool *pools[2] = {&g_vpool, &g_ipool};
  for (uint32_t k = 0; k < 2u; k++) {
    Vpool *pool = pools[k];
    /* Slots kept for the vertices in them are no use to other chunks: a frame needs those besides. */
    for (uint32_t c = 0; g_vpool_out_count && pool == &g_vpool && c < pool->chunk_count; c++) {
      const Vpool_Chunk *e = &pool->chunks[c];
      if (vpool_pinned(pool, e) && e->last_used <= pool->frame_tick)
        pool->frame_used++;
    }
    pool->frame_tick = pool->tick;
    pool->frame++;
    if (pool->frame_used > pool->most_used) pool->most_used = pool->frame_used;
    pool->frame_used = 0;
    pool->missed_count = 0;
    if (++pool->presents < VPOOL_GROW_PRESENTS) continue;
    const uint32_t loads = pool->loads, used = pool->most_used;
    pool->presents = 0;
    pool->loads = 0;
    pool->most_used = 0;
    if (loads <= pool->chunk_count || used <= pool->chunk_count) continue;
    if (pool->chunk_count >= VPOOL_CHUNKS_LARGE || !(r->gpu_compression & GPU_DEVICE_LARGE_BUFFERS)) {
      /* Uploading short streams' chunks every frame costs more than copying the long ones into draws. */
      pool->runs_from = pool->frame + VPOOL_RUNS_REST;
      for (uint32_t c = 0; c < pool->chunk_count; c++)
        if (pool->chunks[c].used && pool->chunks[c].run) vpool_run_free(&pool->chunks[c]);
      continue;
    }
    const uint32_t grown = used + used / VPOOL_GROW_MARGIN < VPOOL_CHUNKS_LARGE ? used + used / VPOOL_GROW_MARGIN : VPOOL_CHUNKS_LARGE;
    log_warn("[gpu] the %s pool grows from %u to %u chunks (%u MiB): it loaded more than it holds in %u presents",
             pool == &g_vpool ? "vertex" : "index", pool->chunk_count, grown, grown * (VPOOL_SLOT_BYTES >> 20) + grown / 2u,
             VPOOL_GROW_PRESENTS);
    /* The consumer copies the old buffer into the new one: the slots stay as they are. */
    for (uint32_t c = pool->chunk_count; c < grown; c++) pool->chunks[c].used = false;
    pool->chunk_count = grown;
    pool->created = false;
  }
}

#define RT_FORMAT_A8B8G8R8_UNORM 0xD5u
#define TEX_FORMAT_A8B8G8R8 0x08u
#define RT_FORMAT_R32_UINT 0xE4u
#define TEX_FORMAT_R32 0x0Fu
/* An image pass on the GPU: at most this many texels, in the image and in
 * the area it draws, and this many a side. Scene-sized fragment stores
 * faulted an M1's GPU once (GPU_COLOUR_STORES_MAX_SIDE); Pokemon Scarlet's
 * reflections are 480x270. */
#define GPU_IMAGE_PASS_MAX_TEXELS (960u * 540u)
#define GPU_IMAGE_PASS_MAX_SIDE 2048u

/* Render-to-texture without the round trip: a texture that is exactly a
 * render target the renderer holds (same address and size, RGBA8 unorm
 * 2D, one level) samples its host pixels in place - no write-back, read,
 * hash and decode per pass. NULL: not such a texture. */
static Raster3d_Texture *surface_view(Raster3d *r, const uint32_t tic[8]) {
  Tex_Header h;
  tex_header_parse(tic, &h);
  if (h.format != TEX_FORMAT_A8B8G8R8 || h.srgb || h.type != TEX_TYPE_2D || h.levels > 1u || tex_tile_padded(&h)) return NULL;
  for (uint32_t c = 0; c < 4u; c++)
    if (h.data_type[c] != TEX_DATA_UNORM) return NULL;
  for (uint32_t i = 0; i < RASTER_SURFACES; i++) {
    const Raster3d_Surface *s = &r->surfaces[i];
    if (!s->in_use || !s->loaded || s->depth || s->address != h.address || s->format != RT_FORMAT_A8B8G8R8_UNORM ||
        s->width != h.width || s->height != h.height)
      continue;
    for (uint32_t k = 0; k < r->surface_view_count; k++) {
      Raster3d_Texture *v = &r->surface_views[k];
      if (v->image.texels == s->pixels && memcmp(v->tic, tic, sizeof(v->tic)) == 0) return v;
    }
    if (r->surface_view_count >= RASTER_SURFACE_VIEWS) return NULL; /* the round trip instead */
    /* Filled before any worker can see it (callers hold the pool lock and
     * publish it through their own resolver). */
    Raster3d_Texture *v = &r->surface_views[r->surface_view_count++];
    memset(v, 0, sizeof(*v));
    memcpy(v->tic, tic, sizeof(v->tic));
    v->address = h.address;
    v->valid = true;
    v->image.header = h;
    v->image.format = TEX_FORMAT_A8B8G8R8;
    v->image.bytes_per_texel = 4u;
    v->image.width = h.width;
    v->image.height = h.height;
    v->image.layers = 1u;
    v->image.row_bytes = h.width * 4u;
    v->image.layer_bytes = (uint64_t)h.width * h.height * 4u;
    v->image.texels = s->pixels;
    v->image.rgba8 = true;
    v->image.valid = true;
    return v;
  }
  return NULL;
}

/* ---- texture cache ------------------------------------------------ */

#define RASTER_REHASH_LOG_BYTES ((uint64_t)4 * 1024 * 1024) /* whole hashes this large are logged (debug) */

/* The least recently used texture the current draw has not touched (its
 * workers may be sampling every texture it has), or NULL. */
static Raster3d_Texture *texture_victim(Raster3d *r) {
  Raster3d_Texture *victim = NULL;
  for (uint32_t i = 0; i < r->texture_slots; i++) {
    Raster3d_Texture *t = &r->textures[i];
    if (t->valid && t->last_used != r->draw_serial && (!victim || t->last_used < victim->last_used)) victim = t;
  }
  return victim;
}

/* A slot for a new texture: an empty one, else the victim's. Past
 * RASTER_TEXTURES_KEPT slots an idle victim goes before one more slot is
 * used: a larger table is for frames that need it, not for the textures of
 * places left behind. */
static Raster3d_Texture *texture_slot_take(Raster3d *r) {
  for (uint32_t i = 0; i < r->texture_slots; i++)
    if (!r->textures[i].valid) return &r->textures[i];
  Raster3d_Texture *victim = r->texture_slots < RASTER_TEXTURES_KEPT ? NULL : texture_victim(r);
  if (r->texture_slots == RASTER_TEXTURES || (victim && r->texture_epoch - victim->used_epoch > RASTER_TEXTURE_IDLE_FRAMES))
    return victim;
  return &r->textures[r->texture_slots++];
}

/* First-fit block of `bytes` in the pool, evicting least recently used
 * textures until one exists. SIZE_MAX: none (the current draw holds the
 * rest). */
static size_t pool_allocate(Raster3d *r, size_t bytes) {
  if (bytes > RASTER_TEXTURE_POOL_BYTES) return SIZE_MAX;
  for (;;) {
    /* Blocks in use, by offset (insertion sort; GPU mode's uploaded
     * textures hold none). */
    size_t *start = r->pool_starts, *size = r->pool_sizes;
    uint32_t n = 0;
    for (uint32_t i = 0; i < r->texture_slots; i++) {
      const Raster3d_Texture *t = &r->textures[i];
      if (!t->valid || !t->pool_bytes) continue;
      uint32_t k = n++;
      for (; k > 0 && start[k - 1u] > t->pool_offset; k--) {
        start[k] = start[k - 1u];
        size[k] = size[k - 1u];
      }
      start[k] = t->pool_offset;
      size[k] = t->pool_bytes;
    }
    size_t cursor = 0;
    for (uint32_t k = 0; k <= n; k++) {
      const size_t next = k < n ? start[k] : RASTER_TEXTURE_POOL_BYTES;
      if (next >= cursor && next - cursor >= bytes) return cursor;
      if (k < n && start[k] + size[k] > cursor) cursor = start[k] + size[k];
    }
    Raster3d_Texture *victim = texture_victim(r);
    if (!victim) return SIZE_MAX;
    victim->valid = false;
  }
}

#define MISS_FORMATS_LOGGED 32u
static void texture_miss(Raster3d *r, const Tex_Header *h, const char *why) {
  /* Each format's first miss (one bad format must not hide another). */
  static uint32_t seen[MISS_FORMATS_LOGGED];
  static uint32_t seen_count;
  bool first = true;
  for (uint32_t i = 0; i < seen_count; i++) first = first && seen[i] != h->format;
  if (first && seen_count < MISS_FORMATS_LOGGED) seen[seen_count++] = h->format;
  if (first)
    log_warn("[gpu] texture %ux%u format 0x%02x layout %u type %u at %llx: %s", h->width, h->height, h->format, h->layout,
             h->type, (unsigned long long)h->address, why);
  r->stats.texture_misses++;
}

/* A texture Voland has no room for: `kind` says which limit. */
static void texture_over(Raster3d *r, const Tex_Header *h, Log_Limit kind, const char *why) {
  log_limit(kind, "texture %ux%u x%u format 0x%02x layout %u type %u at %llx is not sampled: %s", h->width, h->height, h->depth,
            h->format, h->layout, h->type, (unsigned long long)h->address, why);
  r->stats.texture_misses++;
}

/* The texture-descriptor index: open addressing on a hash of the eight
 * words. Buckets name a slot that once held the descriptor; a slot reused
 * since fails the compare (stale entries only lengthen probes, and the
 * index is rebuilt from the valid slots when half full). */
static uint32_t tic_bucket(const uint32_t tic[8]) {
  uint64_t h = 0x9E3779B97F4A7C15ull;
  for (uint32_t i = 0; i < 8u; i++) h = (h ^ tic[i]) * 0x100000001B3ull;
  return (uint32_t)(h >> 32) & (RASTER_TEXTURE_BUCKETS - 1u);
}

static Raster3d_Texture *texture_find(Raster3d *r, const uint32_t tic[8]) {
  for (uint32_t b = tic_bucket(tic), probes = 0; probes < RASTER_TEXTURE_BUCKETS;
       b = (b + 1u) & (RASTER_TEXTURE_BUCKETS - 1u), probes++) {
    const uint32_t entry = r->texture_buckets[b];
    if (!entry) return NULL;
    Raster3d_Texture *t = &r->textures[entry - 1u];
    if (t->valid && memcmp(t->tic, tic, sizeof(t->tic)) == 0) return t;
  }
  return NULL;
}

static void texture_index_put(Raster3d *r, const uint32_t tic[8], uint32_t slot) {
  for (uint32_t b = tic_bucket(tic);; b = (b + 1u) & (RASTER_TEXTURE_BUCKETS - 1u)) {
    if (r->texture_buckets[b]) continue;
    r->texture_buckets[b] = (uint16_t)(slot + 1u);
    r->texture_bucket_count++;
    return;
  }
}

/* `slot` now holds `tic`: indexed (rebuilt first if half full). */
static void texture_index_add(Raster3d *r, uint32_t slot) {
  if (r->texture_bucket_count >= RASTER_TEXTURE_BUCKETS / 2u) {
    memset(r->texture_buckets, 0, sizeof(r->texture_buckets));
    r->texture_bucket_count = 0;
    for (uint32_t i = 0; i < r->texture_slots; i++)
      if (r->textures[i].valid && i != slot) texture_index_put(r, r->textures[i].tic, i);
  }
  texture_index_put(r, r->textures[slot].tic, slot);
}

static uint32_t gpu_native_format(const Raster3d *r, const Tex_Header *h);
static bool gpu_texture_native(Raster3d *r, Raster3d_Texture *t, const Tex_Header *h, const Gpu_Memory *mem,
                               uint32_t format);
static const char *gpu_texture_pieces_over(const Raster3d *r, const Tex_Header *h);
static uint32_t texture_slices(const Tex_Header *h);
static bool gpu_texture_pieces(Raster3d *r, Raster3d_Texture *t, const Tex_Header *h, const Gpu_Memory *mem, uint64_t hash);

/* `texels`: the caller samples on the CPU (GPU mode releases decoded
 * copies once uploaded; this decodes again where needed). GPU mode uploads
 * block-compressed textures the device samples as they are, undecoded
 * (gpu_texture_native), unless `texels`. */
/* The compute program running on the CPU while its textures load (0: a
 * draw's work) - names the reader in texture_load's stale-copy warning. */
static uint32_t g_cpu_compute_hash;
static uint64_t g_draw_programs[2]; /* the draw being prepared: vertex, pixel program (diagnostics) */

/* Whether this frame's periodic whole hashes have room for `bytes` more
 * (counted if so); the first always does, however large. */
static bool periodic_room(Raster3d *r, uint64_t bytes) {
  if (r->periodic_epoch != r->texture_epoch) {
    r->periodic_epoch = r->texture_epoch;
    r->periodic_bytes = 0;
  }
  if (r->periodic_bytes && r->periodic_bytes + bytes > RASTER_TEXTURE_PERIODIC_BYTES) return false;
  r->periodic_bytes += bytes;
  return true;
}

/* Hashes this frame's stripes of a watched texture - every one if `all` -:
 * whether they are what they were when it was decoded. */
static bool watched_stripes_same(Raster3d *r, Raster3d_Texture *t, const Gpu_Memory *mem, bool all) {
  const uint64_t budget = (uint64_t)r->frame_us * RASTER_TEXTURE_WATCH_BYTES_PER_US;
  const uint64_t shared = r->watched_bytes_last > t->raw_bytes ? r->watched_bytes_last : t->raw_bytes;
  uint64_t stripes = budget * RASTER_TEXTURE_STRIPES / shared;
  if (stripes < 1u) stripes = 1u;
  if (all || stripes > RASTER_TEXTURE_STRIPES) stripes = RASTER_TEXTURE_STRIPES;
  r->watched_bytes += t->raw_bytes;
  bool same = true;
  for (uint64_t i = 0; i < stripes && same; i++) {
    const uint32_t k = t->stripe_next;
    uint64_t stripe = 0;
    same = guest_stripe_hash(mem, t->address, t->raw_bytes, k, &stripe) && stripe == t->stripe_hash[k];
    r->gpu_stats.hashed_stripes += t->raw_bytes / RASTER_TEXTURE_STRIPES;
    t->stripe_next = (k + 1u) % RASTER_TEXTURE_STRIPES;
  }
  return same;
}

/* Whether a texture of exactly [address, address + bytes) was seen changing
 * (not any it overlaps: a heap's reused blocks would all count). */
static bool watched_range(const Raster3d *r, uint64_t address, uint64_t bytes) {
  for (uint32_t i = 0; i < RASTER_TEXTURE_WATCHED_RANGES; i++)
    if (r->watched_ranges[i][0] == address && r->watched_ranges[i][1] == address + bytes) return true;
  return false;
}

static void watched_range_add(Raster3d *r, uint64_t address, uint64_t bytes) {
  if (watched_range(r, address, bytes)) return;
  uint64_t *range = r->watched_ranges[r->watched_range_next];
  range[0] = address;
  range[1] = address + bytes;
  r->watched_range_next = (r->watched_range_next + 1u) % RASTER_TEXTURE_WATCHED_RANGES;
}

static Raster3d_Texture *texture_load(Raster3d *r, const uint32_t tic[8], const Gpu_Memory *mem, bool texels) {
  Raster3d_Texture *view = surface_view(r, tic);
  if (view) return view;
  Raster3d_Texture *t = texture_find(r, tic);
  /* Not drawn in the last frame: what was written since shows at once. */
  const bool returned = t && r->texture_epoch - t->used_epoch > 1u;
  if (t) {
    t->last_used = r->draw_serial;
    t->used_epoch = r->texture_epoch;
  }
  const bool usable = t && (!texels || t->image.texels);
  if (usable && t->validated == r->texture_epoch) return t;
  Tex_Header h;
  tex_header_parse(tic, &h);
  const uint64_t raw_bytes = tex_read_bytes(&h);
  const uint64_t decoded = tex_decoded_bytes(&h);
  const size_t decoded_aligned = (size_t)((decoded + 63u) & ~63ull);
  if (!raw_bytes || !decoded) {
    texture_miss(r, &h, "unsupported format");
    return NULL;
  }
  if (tex_tile_unsure(&h))
    log_gap(LOG_GAP_TILE_WIDTH, "%ux%ux%u, type %u, %u levels, blocks of %u GOBs by %u, tiles of %u: taken as padded, not known to be", h.width,
            h.height, h.depth, (unsigned)h.type, h.levels, 1u << h.block_height_log2, 1u << h.block_depth_log2, 1u << h.tile_width_log2);
  const uint32_t native = texels ? GPU_FMT_NONE : gpu_native_format(r, &h);
  if (r->gpu && !texels && texture_slices(&h) > GPU_MAX_ARRAY_LAYERS) {
    texture_over(r, &h, LOG_LIMIT_TEXTURE, "more layers or slices than a WebGPU texture has");
    return NULL;
  }
  /* Too large to decode whole: in pieces, straight to the GPU. What cannot
   * go is refused here, from the header: a refusal is not remembered, and
   * every draw that binds the texture asks again. */
  const bool pieces = !native && (raw_bytes > RASTER_TEXTURE_RAW_BYTES || decoded_aligned > RASTER_TEXTURE_POOL_BYTES);
  const char *over = native ? (tex_layer_stride(&h) > RASTER_TEXTURE_RAW_BYTES ? "a layer of it is larger than the read buffer" : NULL)
                     : !pieces ? NULL
                     : texels  ? "too large to decode for the CPU"
                               : gpu_texture_pieces_over(r, &h);
  if (over) {
    texture_over(r, &h, LOG_LIMIT_TEXTURE, over);
    return NULL;
  }
  /* A texture the GPU just rendered: write those pixels back first. */
  for (uint32_t i = 0; i < RASTER_SURFACES; i++) {
    Raster3d_Surface *s = &r->surfaces[i];
    if (s->in_use && s->dirty && s->address < h.address + raw_bytes && h.address < s->address + s->guest_bytes)
      surface_write_back(r, s, mem);
  }
  /* Unchanged since it was decoded? Between whole hashes, a sampled one
   * decides (most frames); a sample that differs, or none, falls through. */
  uint64_t sample = 0;
  const bool sampled = guest_sample_hash(mem, h.address, raw_bytes, &sample);
  /* Watched: this frame's stripes too. */
  const bool stripe_changed = usable && t->watched && sampled && t->raw_bytes == raw_bytes && t->sample_hash == sample &&
                              !watched_stripes_same(r, t, mem, returned);
  /* A whole hash overdue past the frame budget is taken anyway: a texture
   * drawn after the scene's (a font atlas) otherwise found the budget spent
   * every frame. */
  const bool overdue = usable && r->texture_epoch - t->full_epoch >= RASTER_TEXTURE_OVERDUE;
  if (usable && sampled && t->raw_bytes == raw_bytes && t->sample_hash == sample && !stripe_changed &&
      (r->texture_epoch - t->full_epoch < RASTER_TEXTURE_FULL_EVERY || (!t->forced && !overdue && !periodic_room(r, raw_bytes)))) {
    t->validated = r->texture_epoch;
    return t;
  }
  /* Hashed in place: the whole texture is staged only to decode it. */
  uint64_t hash = 0;
  Raster3d_Gpu_Stats *gs = &r->gpu_stats;
  gs->hashed_bytes += raw_bytes;
  gs->full_hashes++;
  if (!usable) gs->hashed_new += raw_bytes;
  else if (t->forced) gs->hashed_forced += raw_bytes;
  else if (!sampled || t->raw_bytes != raw_bytes) gs->hashed_unsampled += raw_bytes;
  else if (t->sample_hash != sample || stripe_changed) gs->hashed_changed += raw_bytes;
  else gs->hashed_periodic += raw_bytes;
  if (raw_bytes >= RASTER_REHASH_LOG_BYTES)
    log_debug("[gpu] texture @%llx: whole hash of %llu KB (%s)", (unsigned long long)h.address,
              (unsigned long long)(raw_bytes >> 10),
              !usable ? "new" : t->forced ? "forced" : (!sampled || t->raw_bytes != raw_bytes) ? "unsampled"
                      : t->sample_hash != sample ? "sample changed" : stripe_changed ? "stripe changed" : "periodic");
  const bool was_forced = t && t->forced;
  if (t) t->forced = false;
  if (!guest_hash(mem, h.address, raw_bytes, &hash)) {
    texture_miss(r, &h, "unreadable");
    return NULL;
  }
  if (usable && t->raw_hash == hash) {
    t->validated = r->texture_epoch;
    t->full_epoch = r->texture_epoch;
    t->sample_hash = sample;
    return t;
  }
  /* Its contents changed: watch it from now on - also when the samples
   * saw the change, as the next one may land where they do not look (Pokemon
   * Scarlet's font atlas: its first glyphs hit a sample, later ones stayed
   * blank for seconds). A forced re-hash (the GPU wrote there) does not. */
  bool watch = usable && t->raw_bytes == raw_bytes && (t->watched || !was_forced);
  if (watch && sampled) watched_range_add(r, h.address, raw_bytes);
  /* Loaded anew over bytes known to change: from its first frame. So is a
   * pitch-linear texture: games give that layout to memory the CPU writes,
   * font atlases above all, whose first new letters stayed blank for up to
   * RASTER_TEXTURE_OVERDUE frames (Animal Crossing's keyboard). */
  if (!usable && sampled) watch = h.layout == TEX_LAYOUT_PITCH || watched_range(r, h.address, raw_bytes);
  /* Its stripes are hashed before its texels are read: what the guest writes
   * from here on differs from them, and shows next frame. Hashed after, they
   * took in letters the texels had missed (Pokemon Scarlet's "ok dex"),
   * which then waited for the periodic whole hash. */
  uint64_t stripes[RASTER_TEXTURE_STRIPES] = {0};
  for (uint32_t k = 0; watch && k < RASTER_TEXTURE_STRIPES; k++) watch = guest_stripe_hash(mem, h.address, raw_bytes, k, &stripes[k]);
  if (native || pieces) {
    /* Uploaded as it is, or a piece at a time: no decoded copy, no pool block kept. */
    if (!t) {
      t = texture_slot_take(r);
      if (!t) {
        texture_over(r, &h, LOG_LIMIT_TEXTURE_CACHE, "every cached texture is in use");
        return NULL;
      }
      t->valid = false;
      t->pool_bytes = 0;
    }
    if (!(native ? gpu_texture_native(r, t, &h, mem, native) : gpu_texture_pieces(r, t, &h, mem, hash))) {
      t->valid = false;
      r->stats.texture_misses++;
      return NULL;
    }
  }
  if (native) {
    memset(&t->image, 0, sizeof(t->image));
    t->image.header = h;
    t->image.format = h.format;
    t->image.width = h.width;
    t->image.height = h.height;
    t->image.layers = tex_layer_count(&h);
  } else if (!pieces) {
  uint8_t *raw = r->texture_raw;
  if (!mem->read(mem->user, h.address, raw, raw_bytes)) {
    texture_miss(r, &h, "unreadable");
    return NULL;
  }
  /* A changed texture decodes into its own block (same descriptor, same
   * size) - unless GPU mode released it after uploading; a new one takes a
   * free slot and block, evicting as needed. */
  if (t && t->pool_bytes < decoded_aligned) {
    const size_t offset = pool_allocate(r, decoded_aligned);
    if (offset == SIZE_MAX) {
      texture_over(r, &h, LOG_LIMIT_TEXTURE_CACHE, "the texture cache is full");
      return NULL;
    }
    t->pool_offset = offset;
    t->pool_bytes = decoded_aligned;
  }
  if (!t) {
    t = texture_slot_take(r);
    if (!t) {
      texture_over(r, &h, LOG_LIMIT_TEXTURE_CACHE, "every cached texture is in use");
      return NULL;
    }
    t->valid = false;
    t->native = false;
    const size_t offset = pool_allocate(r, decoded_aligned);
    if (offset == SIZE_MAX) {
      texture_over(r, &h, LOG_LIMIT_TEXTURE_CACHE, "the texture cache is full");
      return NULL;
    }
    t->pool_offset = offset;
    t->pool_bytes = decoded_aligned;
  }
  if (!tex_decode(&h, raw, r->texture_pool + t->pool_offset, &t->image)) {
    t->valid = false;
    r->stats.texture_misses++;
    return NULL;
  }
  if (t->native) { /* decoded for the CPU: its GPU copy follows the change too */
    const uint32_t format = gpu_native_format(r, &h);
    if (!format || !gpu_texture_native(r, t, &h, mem, format)) t->native = false;
  }
  }
  log_debug("[gpu] texture %ux%u fmt 0x%02x types %u%u%u%u swizzle %u%u%u%u layout %u type %u srgb %d @%llx%s",
            h.width, h.height, h.format, h.data_type[0], h.data_type[1], h.data_type[2], h.data_type[3], h.swizzle[0],
            h.swizzle[1], h.swizzle[2], h.swizzle[3], h.layout, h.type, h.srgb, (unsigned long long)h.address,
            native ? " (compressed upload)" : "");
  const bool indexed = t->valid && memcmp(t->tic, tic, sizeof(t->tic)) == 0;
  memcpy(t->tic, tic, sizeof(t->tic));
  t->address = h.address;
  t->raw_bytes = raw_bytes;
  t->raw_hash = hash;
  t->sample_hash = sample;
  t->full_epoch = r->texture_epoch;
  t->validated = r->texture_epoch;
  t->watched = watch;
  if (watch) memcpy(t->stripe_hash, stripes, sizeof(t->stripe_hash));
  t->last_used = r->draw_serial;
  t->used_epoch = r->texture_epoch;
  t->forced = false; /* the slot's last texture may have been */
  t->valid = true;
  r->texture_span[t - r->textures][0] = h.address;
  r->texture_span[t - r->textures][1] = h.address + raw_bytes;
  if (!indexed) texture_index_add(r, (uint32_t)(t - r->textures));
  if (r->on_texture_decoded && t->image.texels) r->on_texture_decoded(r->on_texture_user, &t->image, h.address);
  /* The CPU samples what the GPU drew (CPU compute, CPU vertices, probes):
   * GPU surfaces never reach guest memory, so it reads a stale copy
   * (diagnostics; Tears of the Kingdom's unlit scenes). */
  if (r->gpu && texels) {
    static uint32_t logged;
    for (uint32_t i = 0; i < RASTER_GPU_SURFACES && logged < STALE_LOG_LIMIT; i++) {
      const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
      if (!s->in_use || s->address >= h.address + raw_bytes || h.address >= s->address + s->guest_bytes) continue;
      logged++;
      if (g_cpu_compute_hash)
        log_warn("[gpu] the CPU samples %ux%u fmt 0x%02x @%llx, drawn on the GPU (%ux%u fmt 0x%02x): a stale guest copy "
                 "(compute program %08x)", h.width, h.height, h.format, (unsigned long long)h.address, s->width,
                 s->height, s->format, g_cpu_compute_hash);
      else
        log_warn("[gpu] the CPU samples %ux%u fmt 0x%02x @%llx, drawn on the GPU (%ux%u fmt 0x%02x): a stale guest copy "
                 "(a draw: vertex program %llx, pixel program %llx)", h.width, h.height, h.format,
                 (unsigned long long)h.address, s->width, s->height, s->format, (unsigned long long)g_draw_programs[0],
                 (unsigned long long)g_draw_programs[1]);
      break;
    }
  }
  return t;
}

/* A compute program running on the CPU is about to sample the texture
 * `tic`: render targets over it, drawn since they were last read back, are
 * read back now. compute_read_back_targets covers those its last run
 * sampled; this one covers its first run, and any target it did not sample
 * before. (Breath of the Wild's particles collide with the terrain heights
 * the GPU drew: their first dispatches saw stale bytes.) */
static void compute_read_back(Raster3d *r, const Gpu_Memory *mem, uint64_t address, uint64_t bytes);
static void read_back_now(Raster3d *r, const Gpu_Memory *mem, uint64_t address, uint64_t bytes);
static void compute_read_back_texture(Raster3d *r, const Gpu_Memory *mem, const uint32_t tic[8]) {
  if (!r->gpu) return;
  Tex_Header h;
  tex_header_parse(tic, &h);
  const uint64_t bytes = tex_read_bytes(&h);
  if (bytes) compute_read_back(r, mem, h.address, bytes);
}

/* Finds `handle`'s texture and sampler; caches it in `res`. A full cache
 * still resolves (uncached). */
static bool resolve_texture(Tex_Resolver *res, uint32_t handle, Raster3d_Texture **tex, Tex_Sampler *sampler) {
  for (uint32_t i = 0; i < res->count; i++) {
    if (res->handle[i] == handle) {
      *tex = res->texture[i];
      *sampler = res->sampler[i];
      return *tex != NULL;
    }
  }
  Draw_Context *ctx = res->ctx;
  const uint32_t *regs = ctx->regs;
  const uint32_t tic_index = handle & 0xfffffu;
  const uint32_t tsc_index = (regs[REG_SAMPLER_BINDING] & 1u) ? tic_index : (handle >> 20) & 0xfffu;
  const uint64_t tic_pool = addr40(regs[REG_TEX_HEADER_POOL], regs[REG_TEX_HEADER_POOL + 1u]);
  const uint64_t tsc_pool = addr40(regs[REG_SAMPLER_POOL], regs[REG_SAMPLER_POOL + 1u]);
  uint32_t tic[8], tsc[8];
  Raster3d_Texture *t = NULL;
  Tex_Sampler s;
  memset(&s, 0, sizeof(s));
  s.mag_filter = 1;
  /* The texture pool and guest reads are shared with the other bands. */
  workers_lock(&ctx->r->workers);
  if (tic_pool && ctx->mem->read(ctx->mem->user, tic_pool + (uint64_t)tic_index * TEX_HEADER_BYTES, tic, sizeof(tic))) {
    if (g_cpu_compute_hash) compute_read_back_texture(ctx->r, ctx->mem, tic);
    t = texture_load(ctx->r, tic, ctx->mem, true);
  }
  if (tsc_pool && ctx->mem->read(ctx->mem->user, tsc_pool + (uint64_t)tsc_index * TEX_SAMPLER_BYTES, tsc, sizeof(tsc)))
    tex_sampler_parse(tsc, &s);
  workers_unlock(&ctx->r->workers);
  if (res->count < RESOLVED_TEXTURES) {
    res->handle[res->count] = handle;
    res->texture[res->count] = t;
    res->sampler[res->count] = s;
    res->count++;
  }
  *tex = t;
  *sampler = s;
  return t != NULL;
}

/* One texture request against a resolved texture (NULL: unresolved). */
static void texture_request(const Raster3d_Texture *t, const Tex_Sampler *s, const Sm_Tex_Request *req,
                            uint32_t out[4]) {
  if (!t) {
    out[0] = out[1] = out[2] = 0;
    out[3] = u32f(1.0f);
    return;
  }
  const Tex_Image *img = &t->image;
  switch (req->kind) {
  case SM_TEX_FETCH:
    tex_fetch(img, req->icoords, req->offset, req->ilod, (int32_t)req->layer, out);
    break;
  case SM_TEX_GATHER:
    if (req->has_texel_offsets) {
      tex_gather_offsets(img, s, req->coords, req->layer, req->gather_component, req->dref, req->shadow,
                         req->texel_offset, out);
      break;
    }
    tex_gather(img, s, req->coords, req->layer, req->gather_component, req->dref, req->shadow,
               req->has_offset ? req->offset : NULL, out);
    break;
  case SM_TEX_QUERY_DIMS:
    tex_query_dims(img, (uint32_t)req->ilod, out);
    break;
  case SM_TEX_QUERY_LOD: /* no derivatives here: the caller answers 0 */
    break;
  default:
    tex_sample(img, s, req->coords, req->layer, req->dref, req->shadow, req->has_offset ? req->offset : NULL, out);
    break;
  }
}

static void env_texture(void *user, const Sm_Tex_Request *req, uint32_t out[4]) {
  Raster3d_Texture *t = NULL;
  Tex_Sampler sampler;
  const bool ok = resolve_texture((Tex_Resolver *)user, req->handle, &t, &sampler);
  texture_request(ok ? t : NULL, &sampler, req, out);
}

/* A texture instruction's lanes: the handle is resolved once per run of
 * equal handles (usually the whole instruction). */
/* A plain 2D sample (layer 0, no offset, no compare): tex_sample_batch's. */
static bool plain_2d_sample(const Sm_Tex_Request *req) {
  return req->kind == SM_TEX_SAMPLE && req->dims == 2u && !req->array && !req->cube && !req->shadow && !req->has_offset;
}

static void env_texture_batch(void *user, const Sm_Tex_Request *requests, Sm_Mask lanes, uint32_t (*out)[4]) {
  Tex_Resolver *res = (Tex_Resolver *)user;
  bool have = false, ok = false;
  uint32_t handle = 0;
  Raster3d_Texture *t = NULL;
  Tex_Sampler sampler;
  /* The common case: every lane a plain 2D sample of one texture. */
  uint32_t first = 0;
  while (first < SM_LANES && !((lanes >> first) & 1u)) first++;
  if (first < SM_LANES && requests[first].kind == SM_TEX_QUERY_LOD) return; /* reads 0: no texture to load */
  if (first < SM_LANES) {
    const uint32_t h = requests[first].handle;
    bool uniform = true;
    for (uint32_t l = first; l < SM_LANES && uniform; l++)
      if ((lanes >> l) & 1u) uniform = requests[l].handle == h && plain_2d_sample(&requests[l]);
    if (uniform) {
      if (!resolve_texture(res, h, &t, &sampler)) {
        for (uint32_t l = first; l < SM_LANES; l++) {
          if (!((lanes >> l) & 1u)) continue;
          out[l][0] = out[l][1] = out[l][2] = 0;
          out[l][3] = u32f(1.0f);
        }
        return;
      }
      float u[SM_LANES], v[SM_LANES];
      uint32_t lane[SM_LANES], n = 0;
      uint32_t result[SM_LANES][4];
      for (uint32_t l = first; l < SM_LANES; l++) {
        if (!((lanes >> l) & 1u)) continue;
        u[n] = requests[l].coords[0];
        v[n] = requests[l].coords[1];
        lane[n++] = l;
      }
      tex_sample_batch(&t->image, &sampler, u, v, n, result);
      for (uint32_t i = 0; i < n; i++) memcpy(out[lane[i]], result[i], sizeof(result[i]));
      return;
    }
  }
  for (uint32_t l = 0; l < SM_LANES; l++) {
    if (!((lanes >> l) & 1u)) continue;
    const Sm_Tex_Request *req = &requests[l];
    if (!have || req->handle != handle) {
      handle = req->handle;
      ok = resolve_texture(res, handle, &t, &sampler);
      have = true;
    }
    texture_request(ok ? t : NULL, &sampler, req, out[l]);
  }
}

/* Shader global memory (LDG/STG): guest memory is shared with the other
 * bands, so accesses are serialised. */
static void compute_note_read(uint64_t va, uint32_t size);

static bool env_global_read(void *user, uint64_t va, void *out, uint32_t size) {
  const Draw_Context *ctx = ((const Tex_Resolver *)user)->ctx;
  compute_note_read(va, size);
  workers_lock(&ctx->r->workers);
  const bool ok = ctx->mem->read(ctx->mem->user, va, out, size);
  workers_unlock(&ctx->r->workers);
  return ok;
}

static bool env_global_write(void *user, uint64_t va, const void *src, uint32_t size) {
  const Draw_Context *ctx = ((const Tex_Resolver *)user)->ctx;
  workers_lock(&ctx->r->workers);
  const bool ok = ctx->mem->write(ctx->mem->user, va, src, size);
  workers_unlock(&ctx->r->workers);
  return ok;
}

/* Recent compute dispatches' write ranges (diagnostics): draws count the
 * inputs they read from them (gpu_stats.compute_fed_*). */
#define COMPUTE_OUTPUTS 64u
static uint64_t g_compute_out_lo[COMPUTE_OUTPUTS], g_compute_out_hi[COMPUTE_OUTPUTS];
static uint32_t g_compute_out_next;

static void compute_output_note(uint64_t lo, uint64_t hi) {
  g_compute_out_lo[g_compute_out_next % COMPUTE_OUTPUTS] = lo;
  g_compute_out_hi[g_compute_out_next % COMPUTE_OUTPUTS] = hi;
  g_compute_out_next++;
}

static bool compute_output_overlaps(uint64_t lo, uint64_t hi) {
  for (uint32_t i = 0; i < COMPUTE_OUTPUTS && i < g_compute_out_next; i++)
    if (lo < g_compute_out_hi[i] && hi > g_compute_out_lo[i]) return true;
  return false;
}

static void env_surface_store(void *user, uint32_t handle, uint32_t target, const uint32_t coords[3],
                              const uint32_t data[4], uint32_t mask, uint32_t raw_bytes);
static void env_surface_load(void *user, uint32_t handle, uint32_t target, const uint32_t coords[3], uint32_t raw_bytes,
                             uint32_t out[4]);
static uint64_t env_surface_atomic(void *user, uint32_t handle, uint32_t target, const uint32_t coords[3], uint32_t op,
                                   uint32_t size, uint64_t src, uint64_t compare);
static void surfaces_begin(void);
static void surface_band_begin(uint32_t index, bool stores_alone);
static void surface_band_end(void);
static void surface_bands_join(uint32_t count);
static void draw_surfaces_begin(Raster3d *r, const Gpu_Memory *mem);
static void draw_surfaces_end(Raster3d *r, const Gpu_Memory *mem);
static void draw_surfaces_read_back(const Draw_Context *ctx, const Sm_Program *program);
static const Tex_Header *surface_header(const Draw_Context *ctx, uint32_t handle);

/* Binds the constant buffers `program` reads from `group`. */
/* What each stage's constant-buffer slot holds in r->cbuf_data: the bytes
 * of GPU address `va`, `size` long, read in submission `submission` (va
 * 0: nothing). Within a submission only GPU-side writes change them
 * (raster3d_note_gpu_write drops the slots they overlap); the guest CPU
 * may write between submissions. Re-reading every bound constant buffer
 * each draw was ~10 GB per 600 frames in Super Mario Odyssey. */
typedef struct Cbuf_Held {
  uint64_t va;
  uint32_t size, submission;
  uint32_t asked; /* the bytes asked for: more than size when the binding outran readable memory */
  uint64_t reads; /* reads into this slot so far: its bytes are unchanged while this is */
} Cbuf_Held;
static Cbuf_Held g_cbuf_held[2][SM_CBUF_SLOTS];
/* The same for the storage buffers a draw copies into the pool
 * (gpu_copy_globals), one per pool key from GPU_POOL_KEY_VS_GLOBALS on:
 * the bytes of `va`, `size` long, as read in `submission`. Tears of the
 * Kingdom's cave copied ~3.5 GB of them per 600k draws, 99.6% read
 * already in the same submission. */
#define GLOBALS_HELD (2u * RASTER_GPU_POOL_GLOBALS)
static Cbuf_Held g_globals_held[GLOBALS_HELD];

static void cbuf_held_reset(void) {
  memset(g_cbuf_held, 0, sizeof(g_cbuf_held));
  memset(g_globals_held, 0, sizeof(g_globals_held));
}

static void held_drop(Cbuf_Held *h, uint64_t va, uint64_t size) {
  const uint64_t held = __atomic_load_n(&h->va, __ATOMIC_RELAXED);
  if (held && va < held + h->size && held < va + size) __atomic_store_n(&h->va, 0u, __ATOMIC_RELAXED);
}

void raster3d_note_gpu_write(Raster3d *r, uint64_t va, uint64_t size) {
  (void)r;
  for (uint32_t stage = 0; stage < 2u; stage++)
    for (uint32_t slot = 0; slot < SM_CBUF_SLOTS; slot++) held_drop(&g_cbuf_held[stage][slot], va, size);
  for (uint32_t i = 0; i < GLOBALS_HELD; i++) held_drop(&g_globals_held[i], va, size);
}

/* Held over one ATOM, ATOM.CAS or RED: pixel bands and compute blocks run
 * on several workers (Sm_Env.atomics). */
static atomic_flag g_global_atomics = ATOMIC_FLAG_INIT;

/* Reads [va, va + bytes) into `dst`, or as much of its start as can be read,
 * a page at a time; how much that was. A constant buffer may outrun readable
 * memory (the tail then reads 0): a program's own constants sit just after
 * its code, bound 64 KiB wide; failing the whole read left the slot unbound,
 * and Animal Crossing's vertex program 6950030 then read a zero jump-table
 * offset and looped. The GPU mapping's extent is no guide: Tears of the
 * Kingdom's Autobuild previews map the whole 64 KiB over guest pages that end
 * sooner, so the class-0 light pass's vertex program looped the same way and
 * the previews drew unlit (black). */
static uint32_t read_prefix(const Gpu_Memory *mem, uint64_t va, uint8_t *dst, uint32_t bytes) {
  if (mem->read(mem->user, va, dst, bytes)) return bytes;
  uint32_t got = 0;
  while (got < bytes) {
    const uint32_t to_page = CBUF_READ_PAGE - (uint32_t)((va + got) & (CBUF_READ_PAGE - 1u));
    const uint32_t n = to_page < bytes - got ? to_page : bytes - got;
    if (!mem->read(mem->user, va + got, dst + got, n)) break;
    got += n;
  }
  return got;
}

static void env_setup(Draw_Context *ctx, uint32_t stage, const Sm_Program *program, const Raster3d_Bindings *b,
                      uint32_t group) {
  Sm_Env *env = &ctx->env[stage];
  memset(env, 0, sizeof(*env));
  memset(ctx->cbuf_address[stage], 0, sizeof(ctx->cbuf_address[stage]));
  env->user = &ctx->resolver;
  env->texture = env_texture;
  env->texture_batch = env_texture_batch;
  env->global_read = env_global_read;
  env->global_write = env_global_write;
  env->surface_store = env_surface_store;
  env->surface_load = env_surface_load;
  env->surface_atomic = env_surface_atomic;
  if (program->global_atomics && program->header.stage == SM_STAGE_PIXEL) env->atomics = &g_global_atomics;
  env->texture_cbuf_slot = ctx->regs[REG_BINDLESS_TEXTURE] & 0x1fu;
  uint32_t used = program->cbuf_used | (1u << env->texture_cbuf_slot);
  for (uint32_t slot = 0; slot < SM_CBUF_SLOTS; slot++) {
    if (!(used & (1u << slot)) || group >= RASTER_BIND_GROUPS || !b->address[group][slot]) continue;
    ctx->cbuf_address[stage][slot] = b->address[group][slot];
    uint32_t size = b->size[group][slot];
    if (size > CBUF_SLOT_BYTES) size = CBUF_SLOT_BYTES;
    uint32_t want = program->cbuf_extent[slot];
    if (slot == env->texture_cbuf_slot || !want || want > size) want = size;
    uint8_t *dst = ctx->r->cbuf_data + ((size_t)stage * SM_CBUF_SLOTS + slot) * CBUF_SLOT_BYTES;
    Cbuf_Held *held = &g_cbuf_held[stage][slot];
    if (__atomic_load_n(&held->va, __ATOMIC_RELAXED) == b->address[group][slot] &&
        (held->size >= want || held->asked >= want) && held->submission == ctx->r->submission) {
      const uint32_t have = want < held->size ? want : held->size;
      ctx->r->gpu_stats.cbuf_held_bytes += have;
      env->cbuf[slot] = dst;
      env->cbuf_size[slot] = have;
      continue;
    }
    __atomic_store_n(&held->va, 0u, __ATOMIC_RELAXED); /* dst changes now */
    held->reads++;
    held->asked = want;
    want = read_prefix(ctx->mem, b->address[group][slot], dst, want);
    if (!want) continue;
    if (g_compute_out_next && compute_output_overlaps(b->address[group][slot], b->address[group][slot] + want))
      ctx->r->gpu_stats.compute_fed_cbufs++;
    env->cbuf[slot] = dst;
    env->cbuf_size[slot] = want;
    held->size = want;
    held->submission = ctx->r->submission;
    __atomic_store_n(&held->va, b->address[group][slot], __ATOMIC_RELAXED);
    ctx->r->gpu_stats.cbuf_read_bytes += want;
    if (slot == env->texture_cbuf_slot) ctx->r->gpu_stats.cbuf_texture_slot_bytes += want;
  }
}

/* ---- vertex fetch ------------------------------------------------- */

static bool stream_read(Draw_Context *ctx, uint32_t stream, uint64_t address, uint8_t *out, uint32_t size) {
  if (stream >= RASTER_STREAMS) return false;
  if (address >= ctx->window_base[stream] && address + size <= ctx->window_base[stream] + ctx->window_size[stream]) {
    memcpy(out, ctx->window[stream] + (address - ctx->window_base[stream]), size);
    return true;
  }
  /* Refill: the window starts at this element. */
  uint32_t want = RASTER_STREAM_WINDOW;
  if (!ctx->mem->read(ctx->mem->user, address, ctx->window[stream], want)) {
    /* Near the end of a mapping: try exactly what is needed. */
    if (!ctx->mem->read(ctx->mem->user, address, ctx->window[stream], size)) return false;
    want = size;
  }
  ctx->window_base[stream] = address;
  ctx->window_size[stream] = want;
  memcpy(out, ctx->window[stream], size);
  return true;
}

typedef struct Attrib_Layout {
  uint8_t count;
  uint8_t bits[4];
  uint8_t bytes;
} Attrib_Layout;

static bool attrib_layout(uint32_t size, Attrib_Layout *out) {
  memset(out, 0, sizeof(*out));
  switch (size) {
  case 0x01: *out = (Attrib_Layout){4, {32, 32, 32, 32}, 16}; return true;
  case 0x02: *out = (Attrib_Layout){3, {32, 32, 32, 0}, 12}; return true;
  case 0x03: *out = (Attrib_Layout){4, {16, 16, 16, 16}, 8}; return true;
  case 0x04: *out = (Attrib_Layout){2, {32, 32, 0, 0}, 8}; return true;
  case 0x05: *out = (Attrib_Layout){3, {16, 16, 16, 0}, 6}; return true;
  case 0x0A: case 0x2F: *out = (Attrib_Layout){4, {8, 8, 8, 8}, 4}; return true;
  case 0x0F: *out = (Attrib_Layout){2, {16, 16, 0, 0}, 4}; return true;
  case 0x12: *out = (Attrib_Layout){1, {32, 0, 0, 0}, 4}; return true;
  case 0x13: case 0x33: *out = (Attrib_Layout){3, {8, 8, 8, 0}, size == 0x33 ? 4 : 3}; return true;
  case 0x18: case 0x32: *out = (Attrib_Layout){2, {8, 8, 0, 0}, 2}; return true;
  case 0x1B: *out = (Attrib_Layout){1, {16, 0, 0, 0}, 2}; return true;
  case 0x1D: *out = (Attrib_Layout){1, {8, 0, 0, 0}, 1}; return true;
  case 0x30: *out = (Attrib_Layout){4, {10, 10, 10, 2}, 4}; return true;
  case 0x31: *out = (Attrib_Layout){3, {11, 11, 10, 0}, 4}; return true;
  case 0x34: *out = (Attrib_Layout){1, {8, 0, 0, 0}, 1}; return true;
  default: return false;
  }
}

#define NUM_SNORM 1u
#define NUM_UNORM 2u
#define NUM_SINT 3u
#define NUM_UINT 4u
#define NUM_USCALED 5u
#define NUM_SSCALED 6u
#define NUM_FLOAT 7u

void raster3d_decode_attribute(uint32_t a, const uint8_t raw[RASTER_ATTRIBUTE_BYTES], uint32_t out[4]) {
  const uint32_t type = (a >> 27) & 7u;
  const bool integer = type == NUM_SINT || type == NUM_UINT;
  out[0] = out[1] = out[2] = 0;
  out[3] = integer ? 1u : u32f(1.0f);
  Attrib_Layout layout;
  if (!attrib_layout((a >> 21) & 0x3fu, &layout)) return;
  if (type == NUM_FLOAT && layout.bits[0] == 32u && !((a >> 31) & 1u)) { /* 32-bit floats: the bytes as they are */
    memcpy(out, raw, (size_t)layout.count * 4u);
    return;
  }
  uint32_t bit = 0;
  for (uint32_t c = 0; c < layout.count; c++) {
    const uint32_t n = layout.bits[c];
    const uint64_t v = bits_at(raw, bit, n);
    bit += n;
    const uint64_t max = n >= 32u ? 0xffffffffull : ((1ull << n) - 1ull);
    const int64_t sv = n >= 64u ? (int64_t)v : (int64_t)(v << (64u - n)) >> (64u - n);
    uint32_t value;
    switch (type) {
    case NUM_SNORM: {
      const float x = (float)sv / (float)(max >> 1);
      value = u32f(x < -1.0f ? -1.0f : x);
      break;
    }
    case NUM_UNORM: value = u32f((float)((double)v / (double)max)); break;
    case NUM_SINT: value = (uint32_t)sv; break;
    case NUM_UINT: value = (uint32_t)v; break;
    case NUM_USCALED: value = u32f((float)v); break;
    case NUM_SSCALED: value = u32f((float)sv); break;
    default: /* FLOAT */
      if (n == 32u) value = (uint32_t)v;
      else if (n == 16u) value = u32f(half_to_float((uint32_t)v));
      else if (n == 11u) value = u32f(half_to_float((uint32_t)v << 4));
      else if (n == 10u) value = u32f(half_to_float((uint32_t)v << 5));
      else value = 0;
      break;
    }
    out[c] = value;
  }
  if (((a >> 21) & 0x3fu) == 0x34u) { /* A8: alpha only */
    out[3] = out[0];
    out[0] = 0;
  }
  if ((a >> 31) & 1u) {
    const uint32_t t = out[0];
    out[0] = out[2];
    out[2] = t;
  }
}

static void fetch_attribute(Draw_Context *ctx, uint32_t attrib, uint32_t vertex, uint32_t out[4]) {
  const uint32_t *regs = ctx->regs;
  const uint32_t a = regs[REG_VERTEX_ATTRIB + attrib];
  const uint32_t type = (a >> 27) & 7u;
  out[0] = out[1] = out[2] = 0;
  /* Inactive, or its stream is off: (0, 0, 0, 1.0) whatever its type, as
   * the pulled path gives (its zeroed descriptor, vfetch in wgsl.c). An
   * attribute nobody set up starts as an inactive integer one. */
  out[3] = u32f(1.0f);
  if ((a >> 6) & 1u) return;
  const uint32_t stream = a & 0x1fu;
  const uint32_t *st = regs + REG_STREAM + 4u * stream;
  if (!((st[0] >> 12) & 1u)) return;
  if (type == NUM_SINT || type == NUM_UINT) out[3] = 1u;
  Attrib_Layout layout;
  if (!attrib_layout((a >> 21) & 0x3fu, &layout)) return;
  const uint32_t stride = st[0] & 0xfffu;
  uint32_t element = vertex;
  if (regs[REG_STREAM_INSTANCED + stream] & 1u) {
    const uint32_t divisor = st[3] ? st[3] : 1u;
    element = ctx->instance / divisor + regs[REG_BASE_INSTANCE];
  }
  const uint64_t address = addr40(st[1], st[2]) + (uint64_t)element * stride + ((a >> 7) & 0x3fffu);
  uint8_t raw[RASTER_ATTRIBUTE_BYTES];
  memset(raw, 0, sizeof(raw));
  if (!stream_read(ctx, stream, address, raw, layout.bytes)) return;
  raster3d_decode_attribute(a, raw, out);
}

/* ---- vertices ----------------------------------------------------- */

typedef struct Vertex {
  float pos[4];                  /* clip space */
  uint32_t varying[VERTEX_WORDS];
  float point_size;              /* the program's a[0x6c] */
  float clip[SM_CLIP_PLANES];    /* user clip distances, where the program writes any */
} Vertex;

typedef struct Varying_Set {
  uint32_t count;
  uint8_t word[VERTEX_WORDS];    /* generic component index (vector * 4 + comp), or POINT_COORD_WORD + 0 / 1 */
  uint8_t attribute[VERTEX_WORDS]; /* the pixel program's input attribute word */
  uint8_t interp[VERTEX_WORDS];
} Varying_Set;

typedef struct Vertex_Cache {
  uint32_t index[VERTEX_CACHE];
  bool valid[VERTEX_CACHE];
  Vertex vertex[VERTEX_CACHE];
} Vertex_Cache;

/* GPU vertex stage (gpu_choose_vertex_stage): vertices are not shaded
 * here; the cache keeps their raw input vectors (varying[4 * v + c], the
 * same 128 words) and ids (pos[0] vertex, pos[1] instance, as bits). */
static bool gpu_raw_vertices(void);
#define RAW_VERTEX_ID(v) f32_bits((v)->pos[0])

static uint32_t f32_bits(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  return u;
}

/* The instance id a shader reads (InstanceId): the draw's instance alone.
 * The base instance moves only the instanced attributes; a program that
 * wants it adds it from the constant buffer the driver keeps it in (every
 * Pokemon Scarlet program that reads the id does, and looks its scenery up
 * in a list by the sum). */
static uint32_t shader_instance_id(const Draw_Context *ctx) { return ctx->instance; }

static void raw_vertices(Draw_Context *ctx, const uint32_t *indices, uint32_t n, Vertex *const *out) {
  const Sm_Header *h = &ctx->vs->header;
  for (uint32_t l = 0; l < n; l++) {
    const uint32_t ids[2] = {indices[l], shader_instance_id(ctx)};
    memcpy(&out[l]->pos[0], &ids[0], 4);
    memcpy(&out[l]->pos[1], &ids[1], 4);
  }
  for (uint32_t v = 0; v < SM_ATTR_GENERIC_COUNT; v++) {
    if (!((h->input_generic[v / 8u] >> ((v % 8u) * 4u)) & 0xfu)) continue;
    for (uint32_t l = 0; l < n; l++) fetch_attribute(ctx, v, indices[l], out[l]->varying + 4u * v);
  }
}

static bool shade_vertices(Draw_Context *ctx, const uint32_t *indices, uint32_t n, Vertex *const *out);

/* Shades `n` (<= SM_LANES) vertices at once, one per lane. */
static bool run_vertices(Draw_Context *ctx, const uint32_t *indices, uint32_t n, Vertex *const *out) {
  if (gpu_raw_vertices()) {
    raw_vertices(ctx, indices, n, out);
    return true;
  }
  return shade_vertices(ctx, indices, n, out);
}

/* The viewport swizzle (after the vertex program, before clipping): each
 * output component is a signed copy of one clip-space component. OpenGL
 * titles flip y with it (NEGATIVE_Y). */
static void viewport_swizzle(uint32_t swizzle, float pos[4]) {
  const float in[4] = {pos[0], pos[1], pos[2], pos[3]};
  for (uint32_t c = 0; c < 4u; c++) {
    const uint32_t sel = swizzle >> (c * WGSL_VP_SWIZZLE_SHIFT);
    const float v = in[(sel >> 1u) & 3u];
    pos[c] = (sel & WGSL_VP_SWIZZLE_NEGATE) ? -v : v;
  }
}

/* Runs the draw's vertex program for n vertices (their ids in indices):
 * the outputs are left in the context's thread (attr_out). Touches only
 * the context, so stream output runs it on several threads. */
static bool vertex_program_exec(Draw_Context *ctx, const uint32_t *indices, uint32_t n) {
  Sm_Thread *t = ctx->thread;
  sm_thread_reset(t, n);
  const Sm_Header *h = &ctx->vs->header;
  for (uint32_t v = 0; v < SM_ATTR_GENERIC_COUNT; v++) {
    const uint32_t mask = (h->input_generic[v / 8u] >> ((v % 8u) * 4u)) & 0xfu;
    const uint32_t base = (SM_ATTR_GENERIC / 4u) + v * 4u;
    if (!mask) continue;
    for (uint32_t l = 0; l < n; l++) {
      uint32_t value[4];
      fetch_attribute(ctx, v, indices[l], value);
      for (uint32_t c = 0; c < 4; c++) t->attr_in[base + c][l] = value[c];
    }
  }
  memset(t->attr_out, 0, sizeof(t->attr_out));
  /* Outputs the program does not write read as (0, 0, 0, 1) (wgsl.c). */
  for (uint32_t v = 0; v < SM_ATTR_GENERIC_COUNT; v++)
    for (uint32_t l = 0; l < n; l++) t->attr_out[SM_ATTR_GENERIC / 4u + 4u * v + 3u][l] = u32f(1.0f);
  for (uint32_t l = 0; l < n; l++) {
    t->attr_out[(SM_ATTR_POSITION / 4u) + 3u][l] = u32f(1.0f);
    t->vertex_id[l] = indices[l];
    t->instance_id[l] = shader_instance_id(ctx);
  }
  return sm_run(ctx->vs, &ctx->env[0], t);
}

/* Counts a vertex program's fault; logs each program's first. */
static void vertex_program_fault(Draw_Context *ctx) {
  ctx->r->stats.shader_faults++;
  static uint64_t faulted[VS_FAULT_LOG_LIMIT];
  static uint32_t faulted_count;
  for (uint32_t i = 0; i < faulted_count; i++)
    if (faulted[i] == ctx->vs->address) return;
  if (faulted_count == VS_FAULT_LOG_LIMIT) return;
  faulted[faulted_count++] = ctx->vs->address;
  log_warn("[gpu] vertex program %llx faults in the interpreter: its draws are dropped", (unsigned long long)ctx->vs->address);
}

static bool vertex_program_run(Draw_Context *ctx, const uint32_t *indices, uint32_t n) {
  if (vertex_program_exec(ctx, indices, n)) return true;
  vertex_program_fault(ctx);
  return false;
}

static bool shade_vertices(Draw_Context *ctx, const uint32_t *indices, uint32_t n, Vertex *const *out) {
  Sm_Thread *t = ctx->thread;
  if (!vertex_program_run(ctx, indices, n)) return false;
  if (ctx->r->vertex_capture) ctx->r->vertex_capture(ctx->r->vertex_capture_user, ctx->vs, &ctx->env[0], t);
  const uint32_t swizzle = ctx->regs[REG_VIEWPORT_SWIZZLE];
  for (uint32_t l = 0; l < n; l++) {
    for (uint32_t c = 0; c < 4; c++) out[l]->pos[c] = f32(t->attr_out[SM_ATTR_POSITION / 4u + c][l]);
    if (swizzle != WGSL_VP_SWIZZLE_IDENTITY) viewport_swizzle(swizzle, out[l]->pos);
    for (uint32_t i = 0; i < MAX_VARYINGS; i++) out[l]->varying[i] = t->attr_out[SM_ATTR_GENERIC / 4u + i][l];
    out[l]->varying[POINT_COORD_WORD] = out[l]->varying[POINT_COORD_WORD + 1u] = 0u;
    out[l]->point_size = f32(t->attr_out[SM_ATTR_POINT_SIZE / 4u][l]);
    for (uint32_t k = 0; ctx->vs->clip_distances && k < SM_CLIP_PLANES; k++)
      out[l]->clip[k] = f32(t->attr_out[SM_ATTR_CLIP_DISTANCE / 4u + k][l]);
  }
  return true;
}

static const Vertex *vertex_get(Draw_Context *ctx, Vertex_Cache *cache, uint32_t index, bool *ok) {
  const uint32_t slot = index % VERTEX_CACHE;
  if (cache->valid[slot] && cache->index[slot] == index) return &cache->vertex[slot];
  Vertex *out = &cache->vertex[slot];
  cache->valid[slot] = run_vertices(ctx, &index, 1u, &out);
  cache->index[slot] = index;
  *ok = cache->valid[slot];
  return &cache->vertex[slot];
}

/* Shades the not-yet-cached vertices among `indices` (a chunk the
 * assembler is about to consume) SM_LANES at a time. Indices that collide
 * in the cache are left to vertex_get. */
static void vertex_prefetch(Draw_Context *ctx, Vertex_Cache *cache, const uint32_t *indices, uint32_t count) {
  uint32_t batch[SM_LANES];
  Vertex *out[SM_LANES];
  uint32_t n = 0;
  for (uint32_t i = 0; i <= count; i++) {
    if (i < count) {
      const uint32_t index = indices[i], slot = index % VERTEX_CACHE;
      if (cache->valid[slot] && cache->index[slot] == index) continue;
      bool queued = false;
      for (uint32_t k = 0; k < n && !queued; k++) queued = batch[k] == index || batch[k] % VERTEX_CACHE == slot;
      if (queued) continue;
      batch[n] = index;
      out[n] = &cache->vertex[slot];
      n++;
    }
    if (n == SM_LANES || (i == count && n)) {
      const bool ok = run_vertices(ctx, batch, n, out);
      for (uint32_t k = 0; k < n; k++) {
        const uint32_t slot = batch[k] % VERTEX_CACHE;
        cache->valid[slot] = ok;
        cache->index[slot] = batch[k];
      }
      n = 0;
    }
  }
}

/* ---- per-draw raster state ---------------------------------------- */

typedef struct Target {
  Raster3d_Surface *surface;
  const Color_Format *format;
  bool rgba8;                    /* 4 x 8-bit UNORM */
  bool alpha_blend;              /* colour = src*srcA + dst*(1-srcA) */
  uint32_t write_mask;           /* bit per component */
  uint32_t unexported_mask;      /* a target the pixel program does not output: its own write mask (write_mask is 0) */
  bool blend;
  bool dual;                     /* a factor is the pixel program's second colour (BF_SRC1_*) */
  uint32_t color_op, color_src, color_dst, alpha_op, alpha_src, alpha_dst;
  uint32_t rgba8_blend;          /* RGBA8_BLEND_*: a common blend on an RGBA8 target, done inline */
  float blend_const[4];          /* the draw's blend constant, clamped like the colour (target_color) */
} Target;

typedef struct Raster_State {
  Draw_Context *ctx;
  Target targets[MAX_TARGETS];
  uint32_t target_count;
  bool mrt;
  /* No target or depth to write, but the pixel program stores to memory:
   * shaded on the CPU in GPU mode too (setup_state). */
  bool stores_only;
  bool stores_cpu; /* GPU mode: a stores-only draw its mirrors cannot take, shaded on the CPU */
  bool image_pass; /* GPU mode: a stores-only draw storing to `image` on the GPU */
  Surface_Desc image;
  Raster3d_Surface *depth;
  bool depth_test, depth_write;
  uint32_t depth_func;
  bool depth_bias; /* filled triangles take the polygon offset */
  float bias_units, bias_slope, bias_clamp;
  bool depth_bounds; /* pixels whose stored depth is outside [depth_min, depth_max] are dropped */
  float depth_min, depth_max;
  bool alpha_test;
  uint32_t alpha_func;
  float alpha_ref;
  /* Stencil (front = [0], back = [1]); `front` is the current triangle's facing. */
  bool stencil;
  uint32_t stencil_byte;
  uint32_t stencil_op_fail[2], stencil_op_zfail[2], stencil_op_zpass[2], stencil_func[2];
  uint8_t stencil_ref[2], stencil_func_mask[2], stencil_write_mask[2];
  bool front;
  float blend_const[4];
  Rect clip;
  int32_t surface_height;
  float vp_scale[3], vp_offset[3];
  float guard_band;  /* GUARD_BAND, or GUARD_BAND_WINDOW with the transform off */
  uint32_t viewport_swizzle;
  bool lower_left;
  uint32_t layer; /* the layer the draw renders into: the pixel program's layer input */
  bool z_zero_to_one;
  bool clamp_near, clamp_far; /* depth clamped there, not clipped */
  uint8_t clip_planes, cull_planes; /* user planes enabled and written: clipped at, or whole primitives culled */
  bool program_point_size;          /* points take Vertex.point_size, not REG_POINT_SIZE */
  bool no_faces; /* points or lines: front facing, never culled, no fill offset - whichever way their quads wind */
  bool cull;
  uint32_t cull_face;
  bool front_ccw;
  uint32_t provoking_last;
  Varying_Set varyings;
  /* the pixel program's colour register layout */
  uint8_t color_reg[MAX_TARGETS][4]; /* 0xff = not written */
  uint32_t depth_reg;                /* 0xff = none */
  uint32_t out_regs;                 /* output registers R0..R(out_regs-1) */
  /* Flat triangles over plain RGBA8 targets fill whole spans (§13
   * reference renderer): one shader result, so every target's output
   * byte is a function of the destination byte alone - a lookup table
   * when blending, a constant otherwise. */
  bool span_ok;                      /* draw state allows span fills */
  bool span_blend[MAX_TARGETS];
  uint32_t span_word[MAX_TARGETS];
  uint8_t span_lut[MAX_TARGETS][4][256];
  /* Pixel work: the rows this state shades now ([row_begin, row_end), one
   * band at a time), its shader state, texture resolver and statistics.
   * Each worker has its own copy. */
  int64_t row_begin, row_end;
  Sm_Thread *thread;
  Sm_Env ps_env;
  Tex_Resolver resolver;
  Raster3d_Stats stats;
  bool traced_triangle; /* VOLAND_TRACE_DRAWS logged this draw's first triangle */
} Raster_State;

/* One pixel-program result, reused across a triangle whose inputs do not
 * vary. */
typedef struct Frag_Result {
  bool valid;
  bool killed;
  uint32_t regs[MAX_TARGETS * 4u + 1u];
} Frag_Result;

/* Blend factors and ops, OGL and D3D enums folded together. */
typedef enum Blend_Factor {
  BF_ZERO, BF_ONE, BF_SRC_COLOR, BF_INV_SRC_COLOR, BF_SRC_ALPHA, BF_INV_SRC_ALPHA, BF_DST_ALPHA, BF_INV_DST_ALPHA,
  BF_DST_COLOR, BF_INV_DST_COLOR, BF_SRC_ALPHA_SAT, BF_CONST_COLOR, BF_INV_CONST_COLOR, BF_CONST_ALPHA,
  BF_INV_CONST_ALPHA, BF_SRC1_COLOR, BF_INV_SRC1_COLOR, BF_SRC1_ALPHA, BF_INV_SRC1_ALPHA,
} Blend_Factor;

static Blend_Factor blend_factor(uint32_t v) {
  switch (v) {
  case 0x4000: case 1: return BF_ZERO;
  case 0x4001: case 2: return BF_ONE;
  case 0x4300: case 3: return BF_SRC_COLOR;
  case 0x4301: case 4: return BF_INV_SRC_COLOR;
  case 0x4302: case 5: return BF_SRC_ALPHA;
  case 0x4303: case 6: return BF_INV_SRC_ALPHA;
  case 0x4304: case 7: return BF_DST_ALPHA;
  case 0x4305: case 8: return BF_INV_DST_ALPHA;
  case 0x4306: case 9: return BF_DST_COLOR;
  case 0x4307: case 10: return BF_INV_DST_COLOR;
  case 0x4308: case 11: return BF_SRC_ALPHA_SAT;
  case 0xC001: case 14: return BF_CONST_COLOR;
  case 0xC002: case 15: return BF_INV_CONST_COLOR;
  case 0xC003: return BF_CONST_ALPHA;
  case 0xC004: return BF_INV_CONST_ALPHA;
  case 0xC900: case 16: return BF_SRC1_COLOR;
  case 0xC901: case 17: return BF_INV_SRC1_COLOR;
  case 0xC902: case 18: return BF_SRC1_ALPHA;
  case 0xC903: case 19: return BF_INV_SRC1_ALPHA;
  default: return BF_ONE;
  }
}

static bool factor_is_src1(uint32_t f) {
  return f == BF_SRC1_COLOR || f == BF_INV_SRC1_COLOR || f == BF_SRC1_ALPHA || f == BF_INV_SRC1_ALPHA;
}

#define BOP_ADD 0u
#define BOP_SUB 1u
#define BOP_REV_SUB 2u
#define BOP_MIN 3u
#define BOP_MAX 4u

static uint32_t blend_op(uint32_t v) {
  switch (v) {
  case 0x800A: case 2: return BOP_SUB;
  case 0x800B: case 3: return BOP_REV_SUB;
  case 0x8007: case 4: return BOP_MIN;
  case 0x8008: case 5: return BOP_MAX;
  default: return BOP_ADD;
  }
}

static bool color_is_fixed(const Color_Format *f) {
  return f && (f->kind == KIND_UNORM || f->kind == KIND_SRGB || f->kind == KIND_SNORM);
}

/* `v` clamped to a fixed-point format's range (unchanged for float and
 * integer formats). */
static float clamp_fixed(const Color_Format *f, float v) {
  switch (f->kind) {
  case KIND_UNORM: case KIND_SRGB: return v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f;
  case KIND_SNORM: return v > -1.0f ? (v < 1.0f ? v : 1.0f) : (v <= -1.0f ? -1.0f : 0.0f);
  default: return v;
  }
}

/* `src1`: the pixel program's second colour (only the SRC1 factors read it). */
static float factor_value(Blend_Factor f, uint32_t c, const float src[4], const float dst[4], const float k[4],
                          const float src1[4]) {
  switch (f) {
  case BF_ZERO: return 0.0f;
  case BF_ONE: return 1.0f;
  case BF_SRC_COLOR: return src[c];
  case BF_INV_SRC_COLOR: return 1.0f - src[c];
  case BF_SRC_ALPHA: return src[3];
  case BF_INV_SRC_ALPHA: return 1.0f - src[3];
  case BF_DST_ALPHA: return dst[3];
  case BF_INV_DST_ALPHA: return 1.0f - dst[3];
  case BF_DST_COLOR: return dst[c];
  case BF_INV_DST_COLOR: return 1.0f - dst[c];
  case BF_SRC_ALPHA_SAT: return c == 3u ? 1.0f : fminf(src[3], 1.0f - dst[3]);
  case BF_CONST_COLOR: return k[c];
  case BF_INV_CONST_COLOR: return 1.0f - k[c];
  case BF_CONST_ALPHA: return k[3];
  case BF_SRC1_COLOR: return src1[c];
  case BF_INV_SRC1_COLOR: return 1.0f - src1[c];
  case BF_SRC1_ALPHA: return src1[3];
  case BF_INV_SRC1_ALPHA: return 1.0f - src1[3];
  default: return 1.0f - k[3];
  }
}

static float apply_op(uint32_t op, float s, float d) {
  switch (op) {
  case BOP_SUB: return s - d;
  case BOP_REV_SUB: return d - s;
  case BOP_MIN: return fminf(s, d);
  case BOP_MAX: return fmaxf(s, d);
  default: return s + d;
  }
}

static bool depth_compare(uint32_t func, float incoming, float stored) {
  /* OGL 0x200-0x207 (NEVER..ALWAYS) or D3D 1-8. */
  uint32_t f = func >= 0x200u ? func - 0x200u : (func >= 1u ? func - 1u : 7u);
  switch (f & 7u) {
  case 0: return false;
  case 1: return incoming < stored;
  case 2: return incoming == stored;
  case 3: return incoming <= stored;
  case 4: return incoming > stored;
  case 5: return incoming != stored;
  case 6: return incoming >= stored;
  default: return true;
  }
}

/* Whether a fragment at `z` passes `func` against the stored texel at `p`.
 * The fragment is compared at the buffer's precision, as the hardware does:
 * a depth pre-pass followed by an EQUAL colour pass only matches when both
 * sides are quantised the same way. */
static bool depth_passes(uint32_t func, uint32_t format, float z, const uint8_t *p) {
  if (format == ZT_ZF32 || format == ZT_ZF32_X24S8) return depth_compare(func, clamp01(z), read_depth(format, p));
  uint8_t q[sizeof(uint64_t)];
  memcpy(q, p, zeta_bytes(format));
  write_depth(format, q, z);
  return depth_compare(func, read_depth(format, q), read_depth(format, p));
}

/* Blends output_pixel does inline on RGBA8 targets: the same float
 * operations as its generic path (products and sum as separate
 * expressions, so nothing contracts differently), without the per-channel
 * factor and op dispatch. Unity draws sprites premultiplied. */
#define RGBA8_BLEND_GENERIC 0u
#define RGBA8_BLEND_PREMULTIPLIED 1u /* ONE, ONE_MINUS_SRC_ALPHA, ADD (colour and alpha) */
#define RGBA8_BLEND_ADDITIVE 2u      /* ONE, ONE, ADD */

static uint32_t rgba8_blend_kind(const Target *t) {
  if (!t->rgba8 || !t->blend || t->write_mask != 0xfu || t->color_op != BOP_ADD || t->alpha_op != BOP_ADD) return RGBA8_BLEND_GENERIC;
  if (t->color_src != BF_ONE || t->alpha_src != BF_ONE) return RGBA8_BLEND_GENERIC;
  if (t->color_dst == BF_INV_SRC_ALPHA && t->alpha_dst == BF_INV_SRC_ALPHA) return RGBA8_BLEND_PREMULTIPLIED;
  if (t->color_dst == BF_ONE && t->alpha_dst == BF_ONE) return RGBA8_BLEND_ADDITIVE;
  return RGBA8_BLEND_GENERIC;
}

static void output_rgba8_blend(const Target *tg, const uint32_t color[4], uint8_t *p) {
  float dst[4] = {0.0f, 0.0f, 0.0f, 1.0f};
  for (uint32_t i2 = 0; i2 < 4u; i2++)
    if (tg->format->channel[i2] != CH_PAD) dst[tg->format->channel[i2]] = g_unorm8[p[i2]];
  float out[4];
  const float df = tg->rgba8_blend == RGBA8_BLEND_PREMULTIPLIED ? 1.0f - f32(color[3]) : 1.0f;
  for (uint32_t c = 0; c < 4u; c++) {
    const float s = f32(color[c]) * 1.0f;
    const float d = dst[c] * df;
    out[c] = s + d;
  }
  for (uint32_t i2 = 0; i2 < 4u; i2++) p[i2] = tg->format->channel[i2] == CH_PAD ? 0xffu : to_unorm8(out[tg->format->channel[i2]]);
}

static bool stores_only_draws(void) {
  const char *v = getenv("VOLAND_STORES_ONLY_DRAWS");
  return !v || strcmp(v, "0") != 0;
}

/* VOLAND_IMAGE_PASSES=0: no image passes on the GPU. Read on each call, so
 * that a loaded state sees the switch. */
static bool image_passes(void) {
  const char *v = getenv("VOLAND_IMAGE_PASSES");
  return !v || strcmp(v, "0") != 0;
}

static void swap_u32(uint32_t v[2]) {
  const uint32_t t = v[0];
  v[0] = v[1];
  v[1] = t;
}

static void swap_u8(uint8_t v[2]) {
  const uint8_t t = v[0];
  v[0] = v[1];
  v[1] = t;
}

static void stencil_swap_faces(Raster_State *rs) {
  swap_u32(rs->stencil_op_fail);
  swap_u32(rs->stencil_op_zfail);
  swap_u32(rs->stencil_op_zpass);
  swap_u32(rs->stencil_func);
  swap_u8(rs->stencil_ref);
  swap_u8(rs->stencil_func_mask);
  swap_u8(rs->stencil_write_mask);
}

static bool setup_state(Draw_Context *ctx, Raster_State *rs, uint32_t topology) {
  Raster3d *r = ctx->r;
  const uint32_t *regs = ctx->regs;
  memset(rs, 0, offsetof(Raster_State, span_lut)); /* the tables are rebuilt per triangle */
  rs->ctx = ctx;
  rs->no_faces = topology == TOPOLOGY_POINTS || topology == TOPOLOGY_LINES || topology == TOPOLOGY_LINE_LOOP ||
                 topology == TOPOLOGY_LINE_STRIP;
  const uint32_t select = regs[REG_CT_SELECT];
  const uint32_t count = select & 0xfu;
  /* An output of its own for each target when the pixel program's header
   * asks for it and SET_CT_MRT_ENABLE, on from the start, allows it; else
   * output 0 goes to every target (NVIDIA's Shader Program Header, "MrtEnable").
   * MK8DX draws its 3D LUT's eight slices as eight targets by the header:
   * output 0 in all of them made every slice the blue = 0 one. */
  rs->mrt = (regs[REG_CT_MRT_ENABLE] & 1u) != 0 && ctx->ps && ctx->ps->header.mrt_enable;
  const bool per_target = (regs[REG_BLEND_PER_TARGET] & 1u) != 0;
  int32_t width = 0x7fffffff, height = 0x7fffffff;
  int32_t masked_width = 0x7fffffff, masked_height = 0x7fffffff; /* targets with every channel masked */
  uint32_t masked_count = 0; /* through the first of them */
  for (uint32_t i = 0; i < count && i < MAX_TARGETS; i++) {
    const uint32_t target = (select >> (4u + 3u * i)) & 7u;
    Surface_Desc d;
    Target *t = &rs->targets[i];
    if (!color_target_desc(r, regs, target, &d)) continue;
    if ((int32_t)d.width < masked_width) masked_width = (int32_t)d.width;
    if ((int32_t)d.height < masked_height) masked_height = (int32_t)d.height;
    if (!masked_count) masked_count = i + 1u;
    t->format = color_format(d.format);
    const uint32_t write = (regs[REG_SINGLE_CT_WRITE] & 1u) ? regs[REG_CT_WRITE] : regs[REG_CT_WRITE + i];
    for (uint32_t c = 0; c < 4; c++)
      if ((write >> (4u * c)) & 1u) t->write_mask |= 1u << c;
    /* A target the pixel program writes no component of (its header's
     * output map) keeps its contents. Tears of the Kingdom's half-res
     * lighting pass binds its depth as target 7 while sampling it, and
     * writing (0, 0, 0, 1) there put every pixel at infinite distance:
     * NaN on characters, the whole picture over-bright. */
    const uint32_t src = rs->mrt ? i : 0u;
    if (ctx->ps && !((ctx->ps->header.omap_target >> (4u * src)) & 0xfu)) {
      /* A blended overlay leaves it alone: Breath of the Wild tints food in
       * a lit cooking pot with a decal over two G-buffer targets that only
       * outputs the albedo. Writing the other, the material id, left the
       * food out of every lighting pass: pitch black. */
      t->unexported_mask = (regs[REG_BLEND_ENABLE + i] & 1u) ? 0u : t->write_mask;
      t->write_mask = 0;
    }
    if (!t->write_mask) continue;
    t->surface = surface_get(r, &d, ctx->mem, true);
    t->blend = (regs[REG_BLEND_ENABLE + i] & 1u) != 0 && t->format->kind != KIND_UINT && t->format->kind != KIND_SINT;
    /* The alpha equation always comes from its own registers; the
     * "separate alpha" word does not gate them. FFL (MK8DX's Mii icons)
     * leaves it 0 while clearing the mask's alpha with ZERO/ZERO and
     * building it with MAX ONE/ONE - the colour factors there gave an
     * opaque black mask over every face. */
    if (per_target) {
      const uint32_t *b = regs + REG_BLEND_TARGET + 8u * i;
      t->color_op = blend_op(b[1]);
      t->color_src = blend_factor(b[2]);
      t->color_dst = blend_factor(b[3]);
      t->alpha_op = blend_op(b[4]);
      t->alpha_src = blend_factor(b[5]);
      t->alpha_dst = blend_factor(b[6]);
    } else {
      t->color_op = blend_op(regs[REG_BLEND_COLOR_OP]);
      t->color_src = blend_factor(regs[REG_BLEND_COLOR_SRC]);
      t->color_dst = blend_factor(regs[REG_BLEND_COLOR_DST]);
      t->alpha_op = blend_op(regs[REG_BLEND_ALPHA_OP]);
      t->alpha_src = blend_factor(regs[REG_BLEND_ALPHA_SRC]);
      t->alpha_dst = blend_factor(regs[REG_BLEND_ALPHA_DST]);
    }
    t->dual = t->blend && (factor_is_src1(t->color_src) || factor_is_src1(t->color_dst) || factor_is_src1(t->alpha_src) ||
                           factor_is_src1(t->alpha_dst));
    t->rgba8 = is_unorm8x4(t->format);
    t->alpha_blend = t->blend && !t->dual && t->color_op == BOP_ADD && t->color_src == BF_SRC_ALPHA && t->color_dst == BF_INV_SRC_ALPHA;
    t->rgba8_blend = rgba8_blend_kind(t);
    if ((int32_t)d.width < width) width = (int32_t)d.width;
    if ((int32_t)d.height < height) height = (int32_t)d.height;
    rs->target_count = i + 1u;
  }
  Surface_Desc zd;
  if (zeta_desc(r, regs, &zd)) {
    rs->depth_test = (regs[REG_DEPTH_TEST] & 1u) != 0;
    /* A disabled depth test writes no depth either (as GL's, and Vulkan's
     * depthTestEnable): MK8DX's linear-depth pass draws a quad with the
     * test off and DEPTH_WRITE on, which must not wipe the pre-pass. */
    rs->depth_write = rs->depth_test && (regs[REG_DEPTH_WRITE] & 1u) != 0;
    rs->depth_func = regs[REG_DEPTH_FUNC];
    rs->depth_bias = (regs[REG_POLY_OFFSET_FILL] & 1u) != 0 && !rs->no_faces;
    rs->bias_units = f32(regs[REG_DEPTH_BIAS]);
    rs->bias_slope = f32(regs[REG_SLOPE_SCALE_DEPTH_BIAS]);
    rs->bias_clamp = f32(regs[REG_DEPTH_BIAS_CLAMP]);
    rs->stencil_byte = stencil_byte(zd.format);
    rs->stencil = (regs[REG_STENCIL_ENABLE] & 1u) != 0 && rs->stencil_byte != ZT_NO_STENCIL;
    if (rs->stencil) {
      const bool two_sided = (regs[REG_STENCIL_TWO_SIDED] & 1u) != 0;
      for (uint32_t f = 0; f < 2u; f++) {
        const uint32_t *ops = (f == 1u && two_sided) ? regs + REG_STENCIL_BACK : regs + REG_STENCIL_FRONT;
        rs->stencil_op_fail[f] = ops[0];
        rs->stencil_op_zfail[f] = ops[1];
        rs->stencil_op_zpass[f] = ops[2];
        rs->stencil_func[f] = ops[3];
        const bool back = f == 1u && two_sided;
        rs->stencil_ref[f] = (uint8_t)(back ? regs[REG_BACK_STENCIL_REF] : regs[REG_STENCIL_FRONT + 4u]);
        rs->stencil_write_mask[f] = (uint8_t)(back ? regs[REG_BACK_STENCIL_REF + 1u] : regs[REG_STENCIL_FRONT + 6u]);
        rs->stencil_func_mask[f] = (uint8_t)(back ? regs[REG_BACK_STENCIL_REF + 2u] : regs[REG_STENCIL_FRONT + 5u]);
      }
    }
    /* Compares the depth stored there, not the pixel's; independent of the
     * depth test. WebGPU has no such test: note_unhandled_state. */
    rs->depth_bounds = (regs[REG_DEPTH_BOUNDS_TEST] & 1u) != 0 && !r->gpu && zd.format != ZT_S8;
    rs->depth_min = f32(regs[REG_DEPTH_BOUNDS_MIN]);
    rs->depth_max = f32(regs[REG_DEPTH_BOUNDS_MIN + 1u]);
    if (ctx->no_pixel_stage && !rs->depth_write && !rs->stencil) return false; /* it would change nothing */
    if (rs->depth_test || rs->depth_write || rs->stencil || rs->depth_bounds) {
      rs->depth = surface_get(r, &zd, ctx->mem, true);
      if ((int32_t)zd.width < width) width = (int32_t)zd.width;
      if ((int32_t)zd.height < height) height = (int32_t)zd.height;
    }
  }
  if (!rs->target_count && !rs->depth) {
    /* Every channel masked still runs the pixel program over the targets'
     * area: its memory stores are the pass's whole output (Tears of the
     * Kingdom's 320x180 passes that only store to memory).
     * VOLAND_STORES_ONLY_DRAWS=0 skips them (A/B). */
    if (!ctx->ps->stores_memory || masked_width == 0x7fffffff || !stores_only_draws()) return false;
    rs->stores_only = true;
    width = masked_width;
    height = masked_height;
    rs->target_count = masked_count; /* attached, every channel masked: GPU mode needs an attachment */
  }
  rs->alpha_test = (regs[REG_ALPHA_TEST] & 1u) != 0;
  rs->alpha_func = regs[REG_ALPHA_FUNC];
  rs->alpha_ref = f32(regs[REG_ALPHA_REF]);
  for (uint32_t c = 0; c < 4; c++) rs->blend_const[c] = f32(regs[REG_BLEND_CONST + c]);
  for (uint32_t i = 0; i < rs->target_count; i++) {
    Target *t = &rs->targets[i];
    for (uint32_t c = 0; c < 4; c++) t->blend_const[c] = t->format ? clamp_fixed(t->format, rs->blend_const[c]) : rs->blend_const[c];
  }
  rs->lower_left = (regs[REG_WINDOW_ORIGIN] & WINDOW_ORIGIN_LOWER_LEFT) != 0;
  rs->surface_height = rs->lower_left ? window_rows(regs, height) : height; /* (read for that origin only) */
  rs->clip = (Rect){0, 0, width, height};
  rect_scissor(&rs->clip, regs, rs->surface_height);
  rect_viewport_clip(&rs->clip, regs, rs->surface_height);
  {
    const uint32_t h = regs[REG_SURFACE_CLIP_H], v = regs[REG_SURFACE_CLIP_V];
    if (h >> 16 && v >> 16) {
      note_lower_left_rect(regs, (int32_t)(v & 0xffffu), (int32_t)(v & 0xffffu) + (int32_t)(v >> 16), height, "surface clip");
      rect_intersect(&rs->clip, (int32_t)(h & 0xffffu), (int32_t)(v & 0xffffu), (int32_t)(h & 0xffffu) + (int32_t)(h >> 16),
                     (int32_t)(v & 0xffffu) + (int32_t)(v >> 16));
    }
  }
  if (rs->clip.x0 >= rs->clip.x1 || rs->clip.y0 >= rs->clip.y1) return false;
  for (uint32_t c = 0; c < 3; c++) {
    rs->vp_scale[c] = f32(regs[REG_VIEWPORT + c]);
    rs->vp_offset[c] = f32(regs[REG_VIEWPORT + 3u + c]);
  }
  const bool in_pixels = !(regs[REG_VIEWPORT_SCALE_OFFSET] & 1u);
  rs->guard_band = in_pixels ? GUARD_BAND_WINDOW : GUARD_BAND;
  if (in_pixels) {
    /* SET_VIEWPORT_SCALE_OFFSET disabled: positions are in pixels and depth
     * as stored, nothing is scaled. OpenGL drivers fill smaller texture
     * levels this way (glGenerateMipmap in Cassette Beasts). */
    for (uint32_t c = 0; c < 3; c++) {
      rs->vp_scale[c] = 1.0f;
      rs->vp_offset[c] = 0.0f;
    }
  }
  rs->viewport_swizzle = regs[REG_VIEWPORT_SWIZZLE];
  rs->layer = g_draw_layer;
  rs->z_zero_to_one = (regs[REG_Z_CLIP_RANGE] & 1u) != 0;
  const uint32_t clip_control = regs[REG_VIEW_VOLUME_CLIP_CONTROL];
  const uint32_t geometry_clip = (clip_control >> CLIP_CONTROL_GEOMETRY_SHIFT) & CLIP_CONTROL_GEOMETRY_MASK;
  const bool z_clipped = geometry_clip == CLIP_GEOMETRY_FRUSTUM_XYZ || geometry_clip == CLIP_GEOMETRY_FRUSTUM_Z;
  rs->clamp_near = !z_clipped && (clip_control & CLIP_CONTROL_PIXEL_MIN_Z_CLAMP) != 0u;
  rs->clamp_far = !z_clipped && (clip_control & CLIP_CONTROL_PIXEL_MAX_Z_CLAMP) != 0u;
  if (in_pixels && !rs->z_zero_to_one && !rs->clamp_near) {
    /* Unscaled, the depths -w to 0 lie before WebGPU's range, 0 to 1. What
     * the console does with them is not known; PIXEL_MIN_Z says whether a
     * pixel out of range is clamped or cut, so it decides here, for both
     * renderers. A clamp there is one at both ends (WebGPU's only one). */
    rs->clamp_near = rs->clamp_far = (clip_control & CLIP_CONTROL_PIXEL_MIN_Z_CLAMP) != 0u;
    rs->z_zero_to_one = !rs->clamp_near;
  }
  /* A plane the program writes no distance for clips nothing. */
  for (uint32_t k = 0; k < SM_CLIP_PLANES; k++) {
    if (!((regs[REG_USER_CLIP_ENABLE] & USER_CLIP_ENABLE_MASK & ctx->vs->clip_distances) >> k & 1u)) continue;
    if ((regs[REG_USER_CLIP_OP] >> (USER_CLIP_OP_SHIFT * k)) & 1u) rs->cull_planes |= (uint8_t)(1u << k);
    else rs->clip_planes |= (uint8_t)(1u << k);
  }
  rs->program_point_size = (regs[REG_ATTRIBUTE_POINT_SIZE] & 1u) != 0 && ctx->vs->writes_point_size;
  rs->cull = (regs[REG_CULL_ENABLE] & 1u) != 0 && !rs->no_faces;
  rs->cull_face = regs[REG_CULL_FACE];
  /* Flip y swaps the facing when the y flip happens outside the viewport
   * (Celeste: a NEGATIVE_Y swizzle, positive scale). Under a negative y
   * scale the viewport is the flip itself and the facing stands (SSBU's
   * full-screen passes: FRONT_FACE CCW, cull back, flip y, scale -360). */
  const bool flip_facing = (regs[REG_WINDOW_ORIGIN] & WINDOW_ORIGIN_FLIP_Y) != 0 && !(rs->vp_scale[1] < 0.0f);
  rs->front_ccw = (regs[REG_FRONT_FACE] == 0x901u) != flip_facing;
  /* The stencil faces follow flip y even where the cull facing does not:
   * SSBU's title masks its "SUPER SMASH BROS." letters with two-sided
   * stencil (front write mask 0, back 0xff) under flip y and scale -360,
   * and its mask quads face the same way as the full-screen passes that
   * cull back - so the stencil takes them as back faces. */
  if (rs->stencil && !rs->no_faces && (regs[REG_WINDOW_ORIGIN] & WINDOW_ORIGIN_FLIP_Y) && !flip_facing) stencil_swap_faces(rs);
  rs->provoking_last = regs[REG_PROVOKING_VERTEX] & 1u;
  /* Varyings the pixel program reads, and how. */
  const Sm_Header *ph = &ctx->ps->header;
  for (uint32_t i = 0; i < MAX_VARYINGS; i++) {
    if (ph->input_interp[i] == SM_INTERP_UNUSED) continue;
    rs->varyings.word[rs->varyings.count] = (uint8_t)i;
    rs->varyings.attribute[rs->varyings.count] = (uint8_t)(SM_ATTR_GENERIC / 4u + i);
    rs->varyings.interp[rs->varyings.count] = ph->input_interp[i];
    rs->varyings.count++;
  }
  for (uint32_t i = 0; ctx->ps->reads_point_coord && i < 2u; i++) { /* 0 unless the primitives are points */
    rs->varyings.word[rs->varyings.count] = (uint8_t)(POINT_COORD_WORD + i);
    rs->varyings.attribute[rs->varyings.count] = (uint8_t)(SM_ATTR_POINT_COORD / 4u + i);
    rs->varyings.interp[rs->varyings.count] = ctx->ps->point_coord_multiplied ? SM_INTERP_PERSPECTIVE : SM_INTERP_SCREEN_LINEAR;
    rs->varyings.count++;
  }
  /* Output registers: colour components in target order, then the sample
   * mask's register - reserved whether or not the program writes it - then
   * depth (as nouveau's nvc0 lays them out: depth is the last colour
   * register + 2). Tears of the Kingdom's light-tile depth pass, no colour
   * output, computes its depth in R1. */
  uint32_t reg = 0;
  memset(rs->color_reg, 0xff, sizeof(rs->color_reg));
  for (uint32_t t = 0; t < MAX_TARGETS; t++)
    for (uint32_t c = 0; c < 4; c++)
      if ((ph->omap_target >> (4u * t + c)) & 1u) rs->color_reg[t][c] = (uint8_t)reg++;
  rs->depth_reg = ph->omap_depth ? reg + SM_DEPTH_OUTPUT_SKIP : 0xffu;
  rs->out_regs = reg + (ph->omap_depth ? SM_DEPTH_OUTPUT_SKIP + 1u : 0u);
  return true;
}

/* ---- triangle rasterization --------------------------------------- */

typedef struct Screen_Vertex {
  float x, y, z, inv_w;
  int64_t fx, fy;
  const Vertex *src;
  float varying[VERTEX_WORDS];   /* pre-divided per interpolation mode */
} Screen_Vertex;

typedef struct Plane {
  float a, b, c; /* value = a*(x - x0) + b*(y - y0) + c */
} Plane;

static void plane_setup(Plane *p, const Screen_Vertex *v0, const Screen_Vertex *v1, const Screen_Vertex *v2, float f0,
                        float f1, float f2, float inv_area2) {
  const float dx1 = v1->x - v0->x, dy1 = v1->y - v0->y, dx2 = v2->x - v0->x, dy2 = v2->y - v0->y;
  const float df1 = f1 - f0, df2 = f2 - f0;
  p->a = (df1 * dy2 - df2 * dy1) * inv_area2;
  p->b = (df2 * dx1 - df1 * dx2) * inv_area2;
  p->c = f0;
}

static float plane_at(const Plane *p, float dx, float dy) { return p->a * dx + p->b * dy + p->c; }

/* Loads one pixel's inputs into lane `l`. */
static void setup_lane(const Raster_State *rs, Sm_Thread *t, uint32_t l, int32_t px, int32_t py, float depth,
                       const Plane *planes, const Plane *inv_w, float x0, float y0, const Screen_Vertex *provoking) {
  const float cx = (float)px + 0.5f, cy = (float)py + 0.5f;
  const float dx = cx - x0, dy = cy - y0;
  const float fy = rs->lower_left ? (float)rs->surface_height - cy : cy;
  t->attr_in[SM_ATTR_POSITION / 4u + 0u][l] = u32f(cx);
  t->attr_in[SM_ATTR_POSITION / 4u + 1u][l] = u32f(fy);
  t->attr_in[SM_ATTR_POSITION / 4u + 2u][l] = u32f(depth);
  t->attr_in[SM_ATTR_POSITION / 4u + 3u][l] = u32f(plane_at(inv_w, dx, dy));
  t->attr_in[SM_ATTR_LAYER / 4u][l] = rs->layer;
  for (uint32_t i = 0; i < rs->varyings.count; i++) {
    const uint32_t word = rs->varyings.attribute[i];
    if (rs->varyings.interp[i] == SM_INTERP_CONSTANT)
      t->attr_in[word][l] = provoking->src->varying[rs->varyings.word[i]];
    else
      t->attr_in[word][l] = u32f(plane_at(&planes[i], dx, dy));
  }
}

static bool early_depth_reject(const Raster_State *rs, int32_t px, int32_t py, float depth) {
  if (!rs->depth || !rs->depth_test || rs->depth_reg != 0xffu || rs->stencil) return false;
  const uint8_t *zp = rs->depth->pixels + ((uint64_t)py * rs->depth->width + (uint64_t)px) * rs->depth->bytes_per_pixel;
  return !depth_passes(rs->depth_func, rs->depth->format, depth, zp);
}

static void output_pixel(Raster_State *rs, int32_t px, int32_t py, float depth, const uint32_t *out_regs);

/* Runs the pixel program once for a flat triangle, into `shared` (never one
 * that stores: `uniform` in raster_triangle_now). */
static void shade_shared(Raster_State *rs, int32_t px, int32_t py, float depth, const Plane *planes, const Plane *inv_w,
                         float x0, float y0, bool front, const Screen_Vertex *provoking, Frag_Result *shared) {
  Sm_Thread *t = rs->thread;
  /* A program that reads its quad neighbours gets a whole quad of the
   * same pixel: its derivatives are then exactly zero, as they are on a
   * triangle whose inputs do not vary. */
  const uint32_t lanes = rs->ctx->ps->uses_quads ? 4u : 1u;
  sm_thread_reset_light(t, lanes);
  t->front_facing = front ? SM_ALL_LANES : 0;
  for (uint32_t l = 0; l < lanes; l++)
    setup_lane(rs, t, l, px, py, depth < 0.0f ? 0.0f : (depth > 1.0f ? 1.0f : depth), planes, inv_w, x0, y0, provoking);
  const bool ok = sm_run(rs->ctx->ps, &rs->ps_env, t);
  if (!ok) rs->stats.shader_faults++;
  shared->killed = !ok || (t->killed & 1u);
  for (uint32_t i = 0; i < rs->out_regs; i++) shared->regs[i] = t->r[i][0];
  shared->valid = true;
}

/* Shades one pixel, or reuses `shared` (a flat triangle's one result). */
static void shade_pixel(Raster_State *rs, int32_t px, int32_t py, float depth, const Plane *planes, const Plane *inv_w,
                        float x0, float y0, bool front, const Screen_Vertex *provoking, Frag_Result *shared) {
  if (early_depth_reject(rs, px, py, depth)) return;
  if (!shared->valid) shade_shared(rs, px, py, depth, planes, inv_w, x0, y0, front, provoking, shared);
  if (!shared->killed) output_pixel(rs, px, py, depth, shared->regs);
}

/* Pixels waiting to be shaded together. */
typedef struct Pixel_Batch {
  uint32_t count;
  uint32_t live;                 /* lanes that are covered pixels (others: quad helpers) */
  int32_t x[SM_LANES], y[SM_LANES];
  float z[SM_LANES];
} Pixel_Batch;

static void shade_batch(Raster_State *rs, Pixel_Batch *b, const Plane *planes, const Plane *inv_w, float x0, float y0,
                        bool front, const Screen_Vertex *provoking) {
  if (!b->count) return;
  Sm_Thread *t = rs->thread;
  sm_thread_reset_light(t, b->count);
  t->front_facing = front ? SM_ALL_LANES : 0;
  t->helpers = ~b->live;
  for (uint32_t l = 0; l < b->count; l++) setup_lane(rs, t, l, b->x[l], b->y[l], b->z[l], planes, inv_w, x0, y0, provoking);
  const bool ok = sm_run(rs->ctx->ps, &rs->ps_env, t);
  if (!ok) rs->stats.shader_faults++;
  for (uint32_t l = 0; ok && l < b->count; l++) {
    if ((t->killed >> l) & 1u || !((b->live >> l) & 1u)) continue;
    uint32_t regs[MAX_TARGETS * 4u + 1u];
    for (uint32_t i = 0; i < rs->out_regs; i++) regs[i] = t->r[i][l];
    output_pixel(rs, b->x[l], b->y[l], b->z[l], regs);
  }
  b->count = 0;
  b->live = 0;
}

static bool target_is_plain_rgba8(const Target *tg) {
  return tg->rgba8 && tg->write_mask == 0xfu && (!tg->blend || tg->alpha_blend);
}

/* RGBA8 colour write, unblended or alpha-blended (target_is_plain_rgba8).
 * Each output byte depends only on the same byte of `p`: colour channels
 * blend with their own destination value, alpha with destination alpha. */
static void output_rgba8(const Raster_State *rs, const Target *tg, const uint32_t color[4], uint8_t *p) {
  float src[4], dst[4];
  for (uint32_t c = 0; c < 4; c++) src[c] = f32(color[c]);
  if (tg->blend) {
    for (uint32_t i2 = 0; i2 < 4u; i2++)
      if (tg->format->channel[i2] != CH_PAD) dst[tg->format->channel[i2]] = g_unorm8[p[i2]];
    dst[3] = tg->format->channel[3] == CH_PAD ? 1.0f : dst[3];
    const float a = src[3], ia = 1.0f - src[3];
    for (uint32_t c = 0; c < 3u; c++) src[c] = src[c] * a + dst[c] * ia;
    const float sf = factor_value((Blend_Factor)tg->alpha_src, 3, src, dst, tg->blend_const, NULL);
    const float df = factor_value((Blend_Factor)tg->alpha_dst, 3, src, dst, tg->blend_const, NULL);
    src[3] = (tg->alpha_op == BOP_MIN || tg->alpha_op == BOP_MAX) ? apply_op(tg->alpha_op, a, dst[3])
                                                                   : apply_op(tg->alpha_op, a * sf, dst[3] * df);
  }
  for (uint32_t i2 = 0; i2 < 4u; i2++)
    p[i2] = tg->format->channel[i2] == CH_PAD ? 0xffu : to_unorm8(src[tg->format->channel[i2]]);
}

/* The colour a target receives from one shader result (output_pixel's
 * register selection). Fixed-point targets (UNORM, sRGB, SNORM) receive it
 * clamped to their range before blending, as the hardware (and every
 * graphics API, WebGPU included) does; NaN becomes 0. */
static void output_color(const Raster_State *rs, uint32_t target, uint32_t src_target, const uint32_t *out_regs,
                         uint32_t color[4]) {
  const Color_Format *f = rs->targets[target].format;
  for (uint32_t c = 0; c < 4; c++) {
    const uint8_t reg = rs->color_reg[src_target][c];
    color[c] = reg == 0xffu ? (c == 3u ? u32f(1.0f) : 0u) : out_regs[reg];
    if (color_is_fixed(f))
      color[c] = u32f(clamp_fixed(f, f32(color[c]))); /* integer and float targets: the bits as they are */
  }
}

static void target_color(const Raster_State *rs, uint32_t target, const uint32_t *out_regs, uint32_t color[4]) {
  output_color(rs, target, rs->mrt ? target : 0u, out_regs, color);
}

/* Whether this draw's fixed-function state lets flat triangles fill spans:
 * no depth or alpha test, no depth write, every bound target plain RGBA8. */
static bool span_state_ok(const Raster_State *rs) {
  if (rs->alpha_test || rs->stencil || rs->depth_bounds || (rs->depth && (rs->depth_test || rs->depth_write))) return false;
  for (uint32_t i = 0; i < rs->target_count; i++)
    if (rs->targets[i].surface && !target_is_plain_rgba8(&rs->targets[i])) return false;
  return true;
}

/* Builds the per-target fill for one flat triangle's shader result. */
static void span_prepare(Raster_State *rs, const uint32_t *out_regs) {
  for (uint32_t i = 0; i < rs->target_count; i++) {
    const Target *tg = &rs->targets[i];
    if (!tg->surface) continue;
    uint32_t color[4];
    target_color(rs, i, out_regs, color);
    rs->span_blend[i] = tg->blend;
    if (!tg->blend) {
      uint8_t bytes[4] = {0, 0, 0, 0};
      output_rgba8(rs, tg, color, bytes);
      memcpy(&rs->span_word[i], bytes, 4);
      continue;
    }
    for (uint32_t v = 0; v < 256u; v++) {
      uint8_t bytes[4] = {(uint8_t)v, (uint8_t)v, (uint8_t)v, (uint8_t)v};
      output_rgba8(rs, tg, color, bytes);
      for (uint32_t b = 0; b < 4u; b++) rs->span_lut[i][b][v] = bytes[b];
    }
  }
}

/* Pixels [x0, x1] of row y from the prepared fill. */
static void span_fill(Raster_State *rs, int32_t y, int32_t x0, int32_t x1) {
  const uint32_t n = (uint32_t)(x1 - x0 + 1);
  rs->stats.pixels += n;
  for (uint32_t i = 0; i < rs->target_count; i++) {
    Target *tg = &rs->targets[i];
    if (!tg->surface) continue;
    uint8_t *p = tg->surface->pixels + ((uint64_t)y * tg->surface->width + (uint64_t)x0) * 4u;
    if (!rs->span_blend[i]) {
      for (uint32_t k = 0; k < n; k++) memcpy(p + 4u * k, &rs->span_word[i], 4);
    } else {
      const uint8_t (*lut)[256] = rs->span_lut[i];
      for (uint32_t k = 0; k < n; k++, p += 4) {
        p[0] = lut[0][p[0]];
        p[1] = lut[1][p[1]];
        p[2] = lut[2][p[2]];
        p[3] = lut[3][p[3]];
      }
    }
    tg->surface->dirty = true;
  }
}

/* Depth, alpha test, blending and the colour write for one shaded pixel. */
static void output_pixel(Raster_State *rs, int32_t px, int32_t py, float depth, const uint32_t *out_regs) {
  uint8_t *zp = rs->depth ? rs->depth->pixels + ((uint64_t)py * rs->depth->width + (uint64_t)px) * rs->depth->bytes_per_pixel
                          : NULL;
  if (rs->alpha_test) {
    const uint8_t reg = rs->color_reg[0][3];
    const float alpha = reg == 0xffu ? 1.0f : f32(out_regs[reg]);
    if (!depth_compare(rs->alpha_func, alpha, rs->alpha_ref)) return;
  }
  if (rs->depth_reg != 0xffu) depth = f32(out_regs[rs->depth_reg]);
  if (rs->depth_bounds) { /* before the stencil test: a pixel outside changes nothing */
    const float stored = read_depth(rs->depth->format, zp);
    if (!(stored >= rs->depth_min && stored <= rs->depth_max)) return;
  }
  if (rs->stencil) {
    /* Stencil test, then depth; each outcome applies its op through the
     * write mask, and a failure discards the fragment. */
    const uint32_t f = rs->front ? 0u : 1u;
    uint8_t *sp = zp + rs->stencil_byte;
    const uint8_t stored = *sp, mask = rs->stencil_func_mask[f], ref = rs->stencil_ref[f];
    uint32_t op;
    bool pass = depth_compare(rs->stencil_func[f], (float)(ref & mask), (float)(stored & mask));
    if (!pass) {
      op = rs->stencil_op_fail[f];
    } else if (rs->depth_test && !depth_passes(rs->depth_func, rs->depth->format, depth, zp)) {
      op = rs->stencil_op_zfail[f];
      pass = false;
    } else {
      op = rs->stencil_op_zpass[f];
    }
    const uint8_t wmask = rs->stencil_write_mask[f];
    const uint8_t next = (uint8_t)((stored & ~wmask) | (stencil_apply(op, stored, ref) & wmask));
    if (next != stored) {
      *sp = next;
      rs->depth->dirty = true;
    }
    if (!pass) return;
    if (rs->depth_write && zeta_bytes(rs->depth->format) > 1u) {
      write_depth(rs->depth->format, zp, depth);
      rs->depth->dirty = true;
    }
  } else if (rs->depth) {
    if (rs->depth_test && rs->depth_reg != 0xffu &&
        !depth_passes(rs->depth_func, rs->depth->format, depth, zp))
      return;
    if (rs->depth_write) {
      write_depth(rs->depth->format, zp, depth);
      rs->depth->dirty = true;
    }
  }
  rs->stats.pixels++;
  for (uint32_t i = 0; i < rs->target_count; i++) {
    Target *tg = &rs->targets[i];
    if (!tg->surface) continue;
    uint32_t color[4];
    target_color(rs, i, out_regs, color);
    uint8_t *p = tg->surface->pixels + ((uint64_t)py * tg->surface->width + (uint64_t)px) * tg->surface->bytes_per_pixel;
    if (target_is_plain_rgba8(tg)) {
      output_rgba8(rs, tg, color, p);
      tg->surface->dirty = true;
      continue;
    }
    if (tg->rgba8_blend != RGBA8_BLEND_GENERIC) {
      output_rgba8_blend(tg, color, p);
      tg->surface->dirty = true;
      continue;
    }
    if (tg->blend || tg->write_mask != 0xfu) {
      float dst[4];
      decode_color(tg->format, p, dst);
      float src[4];
      for (uint32_t c = 0; c < 4; c++) src[c] = f32(color[c]);
      float src1[4] = {0.0f, 0.0f, 0.0f, 1.0f};
      if (tg->dual) { /* the second source: colour output 1 */
        uint32_t second[4];
        output_color(rs, i, 1u, out_regs, second);
        for (uint32_t c = 0; c < 4; c++) src1[c] = f32(second[c]);
      }
      float out[4];
      for (uint32_t c = 0; c < 4; c++) {
        if (tg->blend) {
          const bool alpha = c == 3u;
          const float sf = factor_value((Blend_Factor)(alpha ? tg->alpha_src : tg->color_src), c, src, dst, tg->blend_const, src1);
          const float df = factor_value((Blend_Factor)(alpha ? tg->alpha_dst : tg->color_dst), c, src, dst, tg->blend_const, src1);
          const uint32_t op = alpha ? tg->alpha_op : tg->color_op;
          out[c] = (op == BOP_MIN || op == BOP_MAX) ? apply_op(op, src[c], dst[c]) : apply_op(op, src[c] * sf, dst[c] * df);
        } else {
          out[c] = src[c];
        }
        if (!((tg->write_mask >> c) & 1u)) out[c] = dst[c];
      }
      if (tg->format->kind == KIND_UINT || tg->format->kind == KIND_SINT) {
        for (uint32_t c = 0; c < 4; c++) color[c] = ((tg->write_mask >> c) & 1u) ? color[c] : u32f(dst[c]);
      } else {
        for (uint32_t c = 0; c < 4; c++) color[c] = u32f(out[c]);
      }
    }
    encode_color(tg->format, color, p);
    tg->surface->dirty = true;
  }
}

static void to_screen(const Raster_State *rs, const Vertex *v, Screen_Vertex *out) {
  const float w = v->pos[3];
  const float iw = 1.0f / w;
  float x = v->pos[0] * iw, y = v->pos[1] * iw, z = v->pos[2] * iw;
  x = x * rs->vp_scale[0] + rs->vp_offset[0];
  y = y * rs->vp_scale[1] + rs->vp_offset[1];
  z = z * rs->vp_scale[2] + rs->vp_offset[2];
  if (rs->lower_left) y = (float)rs->surface_height - y;
  out->x = x;
  out->y = y;
  out->z = z;
  out->inv_w = iw;
  out->fx = (int64_t)llrintf(x * (float)SUBPIXEL_ONE);
  out->fy = (int64_t)llrintf(y * (float)SUBPIXEL_ONE);
  out->src = v;
  for (uint32_t i = 0; i < rs->varyings.count; i++) {
    const float a = f32(v->varying[rs->varyings.word[i]]);
    out->varying[i] = rs->varyings.interp[i] == SM_INTERP_PERSPECTIVE ? a * iw : a;
  }
}

/* Pixel work is split into bands of BAND_ROWS rows that workers take in
 * turn (dynamically: host cores differ in speed). Even-sized and
 * even-aligned, so a 2x2 quad never straddles two bands; a band runs
 * every queued triangle in order, so each pixel still sees the draw's
 * triangles in order - the result does not depend on the worker count. */
#define BAND_ROWS 8

static bool row_owned(const Raster_State *rs, int64_t y) { return y >= rs->row_begin && y < rs->row_end; }

/* Whether any row in [y0, y1] is in this state's band. */
static bool rows_owned(const Raster_State *rs, int64_t y0, int64_t y1) { return y1 >= rs->row_begin && y0 < rs->row_end; }

static void raster_triangle_now(Raster_State *rs, const Vertex *a, const Vertex *b, const Vertex *c,
                                const Vertex *provoking) {
  Screen_Vertex sv[3];
  to_screen(rs, a, &sv[0]);
  to_screen(rs, b, &sv[1]);
  to_screen(rs, c, &sv[2]);
  int64_t area = (sv[1].fx - sv[0].fx) * (sv[2].fy - sv[0].fy) - (sv[1].fy - sv[0].fy) * (sv[2].fx - sv[0].fx);
  if (area == 0) return;
  /* Facing: positive area is clockwise on screen (y down). */
  const bool clockwise = area > 0;
  const bool front = rs->no_faces || (rs->front_ccw ? !clockwise : clockwise);
  rs->front = front;
  if (rs->cull) {
    if (rs->cull_face == CULL_FACE_BOTH) return;
    if (rs->cull_face == CULL_FACE_FRONT && front) return;
    if (rs->cull_face == CULL_FACE_BACK && !front) return;
  }
  if (area < 0) {
    const Screen_Vertex t = sv[1];
    sv[1] = sv[2];
    sv[2] = t;
    area = -area;
  }
  /* Bounding box in pixels whose centres may be covered. */
  int64_t minx = sv[0].fx, maxx = sv[0].fx, miny = sv[0].fy, maxy = sv[0].fy;
  for (uint32_t i = 1; i < 3; i++) {
    if (sv[i].fx < minx) minx = sv[i].fx;
    if (sv[i].fx > maxx) maxx = sv[i].fx;
    if (sv[i].fy < miny) miny = sv[i].fy;
    if (sv[i].fy > maxy) maxy = sv[i].fy;
  }
  const int64_t half = SUBPIXEL_ONE / 2;
  int64_t x0 = (minx - half + SUBPIXEL_ONE - 1) >> SUBPIXEL_BITS, x1 = (maxx - half) >> SUBPIXEL_BITS;
  int64_t y0 = (miny - half + SUBPIXEL_ONE - 1) >> SUBPIXEL_BITS, y1 = (maxy - half) >> SUBPIXEL_BITS;
  if (x0 < rs->clip.x0) x0 = rs->clip.x0;
  if (y0 < rs->clip.y0) y0 = rs->clip.y0;
  if (x1 > rs->clip.x1 - 1) x1 = rs->clip.x1 - 1;
  if (y1 > rs->clip.y1 - 1) y1 = rs->clip.y1 - 1;
  if (x0 > x1 || y0 > y1 || !rows_owned(rs, y0, y1)) return;
  if (row_owned(rs, y0)) rs->stats.triangles++; /* once: in the band of its first row */
  /* Edge functions E_ij(p) = (xj-xi)(py-yi) - (yj-yi)(px-xi), all >= 0
   * inside; a pixel exactly on an edge belongs to it when the edge is a
   * "top-left" one (here: dy < 0, or dy == 0 and dx > 0). */
  int64_t ex[3], ey[3], bias[3], e_row[3];
  const int64_t pcx = x0 * SUBPIXEL_ONE + half, pcy = y0 * SUBPIXEL_ONE + half;
  for (uint32_t i = 0; i < 3; i++) {
    const Screen_Vertex *p = &sv[i], *q = &sv[(i + 1u) % 3u];
    const int64_t dx = q->fx - p->fx, dy = q->fy - p->fy;
    ex[i] = -dy * SUBPIXEL_ONE; /* step +1 pixel in x */
    ey[i] = dx * SUBPIXEL_ONE;  /* step +1 pixel in y */
    bias[i] = (dy < 0 || (dy == 0 && dx > 0)) ? 0 : -1;
    e_row[i] = dx * (pcy - p->fy) - dy * (pcx - p->fx) + bias[i];
  }
  /* Interpolation planes (relative to vertex 0). */
  const float area2 = (sv[1].x - sv[0].x) * (sv[2].y - sv[0].y) - (sv[1].y - sv[0].y) * (sv[2].x - sv[0].x);
  if (area2 == 0.0f) return;
  const float inv_area2 = 1.0f / area2;
  Plane planes[VERTEX_WORDS];
  for (uint32_t i = 0; i < rs->varyings.count; i++)
    plane_setup(&planes[i], &sv[0], &sv[1], &sv[2], sv[0].varying[i], sv[1].varying[i], sv[2].varying[i], inv_area2);
  Plane zp, wp;
  plane_setup(&zp, &sv[0], &sv[1], &sv[2], sv[0].z, sv[1].z, sv[2].z, inv_area2);
  if (rs->depth_bias && rs->depth) {
    const float max_z = fmaxf(fabsf(sv[0].z), fmaxf(fabsf(sv[1].z), fabsf(sv[2].z)));
    float offset = rs->bias_slope * fmaxf(fabsf(zp.a), fabsf(zp.b)) +
                   rs->bias_units * depth_resolution(rs->depth->format, max_z);
    if (rs->bias_clamp > 0.0f) offset = fminf(offset, rs->bias_clamp);
    if (rs->bias_clamp < 0.0f) offset = fmaxf(offset, rs->bias_clamp);
    zp.c += offset;
  }
  plane_setup(&wp, &sv[0], &sv[1], &sv[2], sv[0].inv_w, sv[1].inv_w, sv[2].inv_w, inv_area2);
  Screen_Vertex prov;
  prov.src = provoking;
  /* Inputs constant over the triangle: shade once - unless the program
   * stores, which every pixel does for itself (an atomic counts them). */
  bool uniform = !rs->ctx->ps->reads_fragcoord_xy && !rs->ctx->ps->stores_memory && wp.a == 0.0f && wp.b == 0.0f &&
                 (!rs->ctx->ps->reads_fragcoord_z || (zp.a == 0.0f && zp.b == 0.0f));
  for (uint32_t i = 0; uniform && i < rs->varyings.count; i++)
    if (planes[i].a != 0.0f || planes[i].b != 0.0f) uniform = false;
  Frag_Result shared;
  shared.valid = false;
  Pixel_Batch batch;
  batch.count = 0;
  /* Flat and large enough to amortise a blend table: fill spans. */
  const int64_t box = (x1 - x0 + 1) * (y1 - y0 + 1);
  if (uniform && rs->span_ok && box >= SPAN_MIN_PIXELS) {
    bool prepared = false;
    for (int64_t y = y0; y <= y1; y++) {
      int64_t e0 = e_row[0], e1 = e_row[1], e2 = e_row[2];
      int64_t first = -1, last = -1;
      e_row[0] += ey[0];
      e_row[1] += ey[1];
      e_row[2] += ey[2];
      if (!row_owned(rs, y)) continue;
      for (int64_t x = x0; x <= x1; x++) {
        if ((e0 | e1 | e2) >= 0) {
          if (first < 0) first = x;
          last = x;
        } else if (first >= 0) {
          break; /* convex: the run has ended */
        }
        e0 += ex[0];
        e1 += ex[1];
        e2 += ex[2];
      }
      if (first < 0) continue;
      if (!shared.valid) {
        const float dx = (float)first + 0.5f - sv[0].x, dy = (float)y + 0.5f - sv[0].y;
        shade_shared(rs, (int32_t)first, (int32_t)y, plane_at(&zp, dx, dy), planes, &wp, sv[0].x, sv[0].y, front, &prov,
                     &shared);
      }
      if (shared.killed) return;
      if (!prepared) {
        span_prepare(rs, shared.regs);
        prepared = true;
      }
      span_fill(rs, (int32_t)y, (int32_t)first, (int32_t)last);
    }
    return;
  }
  batch.live = 0;
  if (!uniform && rs->ctx->ps->uses_quads) {
    /* 2x2 quads: every quad with a live pixel shades all four lanes. */
    const int64_t e_base[3] = {e_row[0], e_row[1], e_row[2]};
    for (int64_t by = y0 & ~(int64_t)1; by <= y1; by += 2) {
      if (!row_owned(rs, by)) continue;
      for (int64_t bx = x0 & ~(int64_t)1; bx <= x1; bx += 2) {
        uint32_t live = 0;
        float zq[4];
        for (uint32_t q = 0; q < 4u; q++) {
          const int64_t px = bx + (int64_t)(q & 1u), py = by + (int64_t)(q >> 1);
          const float dx = (float)px + 0.5f - sv[0].x, dy = (float)py + 0.5f - sv[0].y;
          float z = plane_at(&zp, dx, dy);
          zq[q] = z < 0.0f ? 0.0f : (z > 1.0f ? 1.0f : z);
          if (px < x0 || px > x1 || py < y0 || py > y1) continue;
          const int64_t e0 = e_base[0] + (px - x0) * ex[0] + (py - y0) * ey[0];
          const int64_t e1 = e_base[1] + (px - x0) * ex[1] + (py - y0) * ey[1];
          const int64_t e2 = e_base[2] + (px - x0) * ex[2] + (py - y0) * ey[2];
          if ((e0 | e1 | e2) >= 0 && !early_depth_reject(rs, (int32_t)px, (int32_t)py, zq[q])) live |= 1u << q;
        }
        if (!live) continue;
        for (uint32_t q = 0; q < 4u; q++) {
          batch.x[batch.count] = (int32_t)(bx + (int64_t)(q & 1u));
          batch.y[batch.count] = (int32_t)(by + (int64_t)(q >> 1));
          batch.z[batch.count] = zq[q];
          if ((live >> q) & 1u) batch.live |= 1u << batch.count;
          batch.count++;
        }
        if (batch.count == SM_LANES) shade_batch(rs, &batch, planes, &wp, sv[0].x, sv[0].y, front, &prov);
      }
    }
    shade_batch(rs, &batch, planes, &wp, sv[0].x, sv[0].y, front, &prov);
    return;
  }
  for (int64_t y = y0; y <= y1; y++) {
    int64_t e0 = e_row[0], e1 = e_row[1], e2 = e_row[2];
    e_row[0] += ey[0];
    e_row[1] += ey[1];
    e_row[2] += ey[2];
    if (!row_owned(rs, y)) continue;
    for (int64_t x = x0; x <= x1; x++) {
      if ((e0 | e1 | e2) >= 0) {
        const float dx = (float)x + 0.5f - sv[0].x, dy = (float)y + 0.5f - sv[0].y;
        float z = plane_at(&zp, dx, dy);
        z = z < 0.0f ? 0.0f : (z > 1.0f ? 1.0f : z);
        if (uniform) {
          shade_pixel(rs, (int32_t)x, (int32_t)y, z, planes, &wp, sv[0].x, sv[0].y, front, &prov, &shared);
        } else if (!early_depth_reject(rs, (int32_t)x, (int32_t)y, z)) {
          batch.x[batch.count] = (int32_t)x;
          batch.y[batch.count] = (int32_t)y;
          batch.z[batch.count] = z;
          batch.live |= 1u << batch.count;
          if (++batch.count == SM_LANES) shade_batch(rs, &batch, planes, &wp, sv[0].x, sv[0].y, front, &prov);
        }
      }
      e0 += ex[0];
      e1 += ex[1];
      e2 += ex[2];
    }
  }
  shade_batch(rs, &batch, planes, &wp, sv[0].x, sv[0].y, front, &prov);
}

/* ---- parallel pixel work ------------------------------------------ */

/* Clipped triangles wait here until the draw ends (or the queue fills);
 * then every worker rasterises all of them over its own bands. Small
 * batches stay on the caller - a fork-join costs more than they do. */
#define TRIANGLE_QUEUE 256u
#define PARALLEL_MIN_PIXELS 4096u

typedef struct Queued_Triangle {
  Vertex v[3];
  Vertex provoking;
  int64_t y_min, y_max; /* conservative screen rows it can touch */
} Queued_Triangle;

static Queued_Triangle g_queue[TRIANGLE_QUEUE];
static uint32_t g_queue_count;
static uint64_t g_queue_pixels; /* bounding-box estimate of the queued work */
static Raster_State g_band_state[WORKERS_MAX];

typedef struct Band_Job {
  const Raster_State *master;
  int64_t first_row;  /* band 0's first row (BAND_ROWS-aligned) */
  uint32_t bands;
  uint32_t next;      /* the next band to take (workers_take) */
} Band_Job;

static void band_task(void *user, uint32_t index, uint32_t count) {
  Band_Job *job = (Band_Job *)user;
  const Raster_State *master = job->master;
  Raster3d *r = master->ctx->r;
  Raster_State *w = &g_band_state[index];
  memcpy(w, master, sizeof(*w));
  w->thread = r->band_threads[index];
  w->ps_env.user = &w->resolver;
  memset(&w->stats, 0, sizeof(w->stats));
  const Sm_Program *ps = master->ctx->ps;
  if (ps->uses_surfaces) surface_band_begin(index, !ps->loads_surfaces);
  for (;;) {
    const uint32_t band = count > 1u ? workers_take(&r->workers, &job->next) : job->next++;
    if (band >= job->bands) break;
    w->row_begin = job->first_row + (int64_t)band * BAND_ROWS;
    w->row_end = job->bands == 1u ? INT64_MAX : w->row_begin + BAND_ROWS;
    for (uint32_t i = 0; i < g_queue_count; i++) {
      const Queued_Triangle *q = &g_queue[i];
      if (q->y_max < w->row_begin || q->y_min >= w->row_end) continue;
      raster_triangle_now(w, &q->v[0], &q->v[1], &q->v[2], &q->provoking);
    }
  }
  if (ps->uses_surfaces) surface_band_end();
}

static void flush_triangles(Raster_State *rs) {
  if (!g_queue_count) return;
  Raster3d *r = rs->ctx->r;
  const uint32_t n = g_queue_pixels >= PARALLEL_MIN_PIXELS ? r->workers.count : 1u;
  Band_Job job;
  job.master = rs;
  job.next = 0;
  if (n == 1u) {
    job.first_row = INT64_MIN / 2;
    job.bands = 1u; /* every row in one pass */
  } else {
    job.first_row = ((int64_t)rs->clip.y0 / BAND_ROWS) * BAND_ROWS;
    job.bands = (uint32_t)(((int64_t)rs->clip.y1 - job.first_row + BAND_ROWS - 1) / BAND_ROWS);
  }
  workers_run(&r->workers, n, band_task, &job);
  if (rs->ctx->ps->uses_surfaces) surface_bands_join(n);
  for (uint32_t i = 0; i < n && i < WORKERS_MAX; i++) {
    r->stats.triangles += g_band_state[i].stats.triangles;
    r->stats.pixels += g_band_state[i].stats.pixels;
    r->stats.shader_faults += g_band_state[i].stats.shader_faults;
  }
  g_queue_count = 0;
  g_queue_pixels = 0;
}

/* Screen-space bounding box of a clipped triangle, clamped to the clip
 * rectangle: its area in pixels (the parallel-or-not estimate) and a
 * conservative row range (a row of margin each side). */
static uint64_t triangle_extent(const Raster_State *rs, const Vertex *const v[3], int64_t *y_min, int64_t *y_max) {
  float x0 = 0.0f, x1 = 0.0f, y0 = 0.0f, y1 = 0.0f;
  for (uint32_t i = 0; i < 3u; i++) {
    const float iw = 1.0f / v[i]->pos[3];
    const float x = v[i]->pos[0] * iw * rs->vp_scale[0] + rs->vp_offset[0];
    float y = v[i]->pos[1] * iw * rs->vp_scale[1] + rs->vp_offset[1];
    if (rs->lower_left) y = (float)rs->surface_height - y;
    if (i == 0 || x < x0) x0 = x;
    if (i == 0 || x > x1) x1 = x;
    if (i == 0 || y < y0) y0 = y;
    if (i == 0 || y > y1) y1 = y;
  }
  /* NaN or huge coordinates: claim every row. */
  *y_min = (y0 > (float)rs->clip.y0) ? (int64_t)y0 - 1 : rs->clip.y0;
  *y_max = (y1 < (float)rs->clip.y1) ? (int64_t)y1 + 1 : rs->clip.y1;
  if (!(y0 > -1e9f && y1 < 1e9f)) {
    *y_min = rs->clip.y0;
    *y_max = rs->clip.y1;
  }
  const float w = fminf(x1, (float)rs->clip.x1) - fmaxf(x0, (float)rs->clip.x0);
  const float h = fminf(y1, (float)rs->clip.y1) - fmaxf(y0, (float)rs->clip.y0);
  if (!(w > 0.0f) || !(h > 0.0f)) return 0;
  return (uint64_t)(w + 1.0f) * (uint64_t)(h + 1.0f);
}

static void gpu_triangle(Raster_State *rs, const Vertex *a, const Vertex *b, const Vertex *c, const Vertex *provoking);

static void raster_triangle(Raster_State *rs, const Vertex *a, const Vertex *b, const Vertex *c, const Vertex *provoking) {
  if (rs->ctx->r->gpu && !rs->stores_cpu) {
    gpu_triangle(rs, a, b, c, provoking);
    return;
  }
  if (g_queue_count == TRIANGLE_QUEUE) flush_triangles(rs);
  Queued_Triangle *q = &g_queue[g_queue_count++];
  q->v[0] = *a;
  q->v[1] = *b;
  q->v[2] = *c;
  q->provoking = *provoking;
  const Vertex *const v[3] = {a, b, c};
  g_queue_pixels += triangle_extent(rs, v, &q->y_min, &q->y_max);
}

/* ---- clipping ----------------------------------------------------- */

static float plane_distance(const Raster_State *rs, const Vertex *v, uint32_t plane) {
  const float x = v->pos[0], y = v->pos[1], z = v->pos[2], w = v->pos[3];
  switch (plane) {
  /* A clamped plane clips nothing: the pixels' depth is clamped. */
  case 0: return rs->clamp_near ? w : (rs->z_zero_to_one ? z : z + w); /* near */
  case 1: return rs->clamp_far ? w : w - z;                            /* far */
  case 2: return rs->guard_band * w - x;
  case 3: return rs->guard_band * w + x;
  case 4: return rs->guard_band * w - y;
  case 5: return rs->guard_band * w + y;
  case 6: return w - 1e-6f;                      /* w > 0 */
  default: {                                     /* a user clip plane */
    const uint32_t k = plane - FIXED_CLIP_PLANES;
    return (rs->clip_planes >> k) & 1u ? v->clip[k] : 0.0f;
  }
  }
}

static void lerp_vertex(const Raster_State *rs, const Vertex *a, const Vertex *b, float t, Vertex *out) {
  for (uint32_t c = 0; c < 4; c++) out->pos[c] = a->pos[c] + (b->pos[c] - a->pos[c]) * t;
  for (uint32_t i = 0; i < VERTEX_WORDS; i++) {
    const float va = f32(a->varying[i]), vb = f32(b->varying[i]);
    out->varying[i] = u32f(va + (vb - va) * t);
  }
  for (uint32_t k = 0; rs->clip_planes && k < SM_CLIP_PLANES; k++) out->clip[k] = a->clip[k] + (b->clip[k] - a->clip[k]) * t;
}

/* The planes this draw clips at, plane_distance's numbers below it. */
static uint32_t clip_plane_count(const Raster_State *rs) {
  return rs->clip_planes ? FIXED_CLIP_PLANES + SM_CLIP_PLANES : FIXED_CLIP_PLANES;
}

/* Behind a CULL user plane with every corner: the whole primitive goes. */
static bool user_culled(const Raster_State *rs, const Vertex *a, const Vertex *b, const Vertex *c) {
  for (uint32_t k = 0; k < SM_CLIP_PLANES; k++)
    if (((rs->cull_planes >> k) & 1u) && a->clip[k] < 0.0f && b->clip[k] < 0.0f && c->clip[k] < 0.0f) return true;
  return false;
}

static bool needs_clip(const Raster_State *rs, const Vertex *v) {
  const uint32_t planes = clip_plane_count(rs);
  for (uint32_t p = 0; p < planes; p++)
    if (plane_distance(rs, v, p) < 0.0f) return true;
  return false;
}

static void gpu_vs_triangle(Raster_State *rs, const Vertex *a, const Vertex *b, const Vertex *c, const Vertex *provoking);

static void draw_triangle(Raster_State *rs, const Vertex *a, const Vertex *b, const Vertex *c, const Vertex *provoking) {
  if (gpu_raw_vertices()) { /* the GPU clips, culls and transforms */
    gpu_vs_triangle(rs, a, b, c, provoking);
    return;
  }
  if (rs->cull_planes && user_culled(rs, a, b, c)) return;
  if (!needs_clip(rs, a) && !needs_clip(rs, b) && !needs_clip(rs, c)) {
    raster_triangle(rs, a, b, c, provoking);
    return;
  }
  static Vertex extra[MAX_POLY * FIXED_CLIP_PLANES];
  uint32_t extra_used = 0;
  const Vertex *in[MAX_POLY];
  const Vertex *out[MAX_POLY];
  uint32_t n = 3;
  in[0] = a;
  in[1] = b;
  in[2] = c;
  const uint32_t planes = clip_plane_count(rs);
  for (uint32_t p = 0; p < planes && n >= 3u; p++) {
    uint32_t m = 0;
    for (uint32_t i = 0; i < n; i++) {
      const Vertex *cur = in[i], *next = in[(i + 1u) % n];
      const float dc = plane_distance(rs, cur, p), dn = plane_distance(rs, next, p);
      if (dc >= 0.0f && m < MAX_POLY) out[m++] = cur;
      if ((dc >= 0.0f) != (dn >= 0.0f) && m < MAX_POLY && extra_used < MAX_POLY * FIXED_CLIP_PLANES) {
        Vertex *v = &extra[extra_used++];
        lerp_vertex(rs, cur, next, dc / (dc - dn), v);
        out[m++] = v;
      }
    }
    n = m;
    for (uint32_t i = 0; i < n; i++) in[i] = out[i];
  }
  for (uint32_t i = 1; i + 1u < n; i++) raster_triangle(rs, in[0], in[i], in[i + 1u], provoking);
}

/* Points and lines become small screen-aligned quads in clip space. */
static void draw_point(Raster_State *rs, const Vertex *v) {
  if (v->pos[3] <= 0.0f) return;
  const uint32_t *regs = rs->ctx->regs;
  const float size = rs->program_point_size ? v->point_size : f32(regs[REG_POINT_SIZE]);
  const float half = (size > 0.0f ? size : 1.0f) * 0.5f;
  const float hx = half / fabsf(rs->vp_scale[0] != 0.0f ? rs->vp_scale[0] : 1.0f) * v->pos[3];
  const float hy = half / fabsf(rs->vp_scale[1] != 0.0f ? rs->vp_scale[1] : 1.0f) * v->pos[3];
  /* gl_PointCoord: s from the left edge on screen, t from the top or the
   * bottom one, 0 to 1 over the quad. */
  const bool coords = rs->ctx->ps->reads_point_coord && (regs[REG_POINT_SPRITE] & 1u);
  const bool x_right = !(rs->vp_scale[0] < 0.0f), y_down = (rs->vp_scale[1] < 0.0f) == rs->lower_left;
  const bool from_top = (regs[REG_POINT_SPRITE_SELECT] & POINT_SPRITE_ORIGIN_TOP) != 0;
  Vertex q[4];
  for (uint32_t i = 0; i < 4; i++) {
    const bool plus_x = i == 1u || i == 2u, plus_y = i >= 2u;
    q[i] = *v;
    q[i].pos[0] += plus_x ? hx : -hx;
    q[i].pos[1] += plus_y ? hy : -hy;
    if (!coords) continue;
    q[i].varying[POINT_COORD_WORD] = u32f(plus_x == x_right ? 1.0f : 0.0f);
    q[i].varying[POINT_COORD_WORD + 1u] = u32f((plus_y == y_down) == from_top ? 1.0f : 0.0f);
  }
  draw_triangle(rs, &q[0], &q[1], &q[2], v);
  draw_triangle(rs, &q[0], &q[2], &q[3], v);
}

static void draw_line(Raster_State *rs, const Vertex *a, const Vertex *b) {
  if (a->pos[3] <= 0.0f || b->pos[3] <= 0.0f) return;
  const float sx = rs->vp_scale[0] != 0.0f ? fabsf(rs->vp_scale[0]) : 1.0f;
  const float sy = rs->vp_scale[1] != 0.0f ? fabsf(rs->vp_scale[1]) : 1.0f;
  float dx = (b->pos[0] / b->pos[3] - a->pos[0] / a->pos[3]) * sx;
  float dy = (b->pos[1] / b->pos[3] - a->pos[1] / a->pos[3]) * sy;
  const float len = sqrtf(dx * dx + dy * dy);
  if (len == 0.0f) return;
  /* Half-pixel offset along the normal, in NDC per vertex. */
  const float nx = -dy / len * 0.5f / sx, ny = dx / len * 0.5f / sy;
  Vertex q[4];
  q[0] = *a; q[1] = *b; q[2] = *b; q[3] = *a;
  q[0].pos[0] += nx * a->pos[3]; q[0].pos[1] += ny * a->pos[3];
  q[1].pos[0] += nx * b->pos[3]; q[1].pos[1] += ny * b->pos[3];
  q[2].pos[0] -= nx * b->pos[3]; q[2].pos[1] -= ny * b->pos[3];
  q[3].pos[0] -= nx * a->pos[3]; q[3].pos[1] -= ny * a->pos[3];
  draw_triangle(rs, &q[0], &q[1], &q[2], b);
  draw_triangle(rs, &q[0], &q[2], &q[3], b);
}

/* ---- primitive assembly ------------------------------------------- */

typedef struct Assembler {
  uint32_t topology;
  uint32_t n;            /* vertices seen since restart */
  uint32_t first;        /* first index (fans, loops, polygons) */
  uint32_t prev[3];
} Assembler;

static void gpu_vs_primitive_ids(Raster_State *rs, const uint32_t *ids, uint32_t count, uint32_t provoking);

/* `n` guest indices of `size` bytes (1, 2 or 4) widened into `out`. One
 * loop per size: a memcpy of a variable size per index was a call and a
 * stalled reload each, about a sixth of Tears of the Kingdom's GPU
 * thread. */
static void read_indices(const uint8_t *batch, uint32_t n, uint32_t size, uint32_t *out) {
  if (size == 1u) {
    for (uint32_t i = 0; i < n; i++) out[i] = batch[i];
  } else if (size == 2u) {
    for (uint32_t i = 0; i < n; i++) {
      uint16_t v;
      memcpy(&v, batch + (size_t)i * 2u, sizeof(v));
      out[i] = v;
    }
  } else {
    memcpy(out, batch, (size_t)n * sizeof(uint32_t));
  }
}

static void emit_triangle(Raster_State *rs, Vertex_Cache *cache, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t prov) {
  if (gpu_raw_vertices()) { /* the GPU vertex stage needs only the ids */
    const uint32_t ids[3] = {i0, i1, i2};
    gpu_vs_primitive_ids(rs, ids, 3u, prov);
    return;
  }
  bool ok = true;
  const Vertex *a = vertex_get(rs->ctx, cache, i0, &ok);
  Vertex va = *a;
  const Vertex *b = vertex_get(rs->ctx, cache, i1, &ok);
  Vertex vb = *b;
  const Vertex *c = vertex_get(rs->ctx, cache, i2, &ok);
  Vertex vc = *c;
  if (rs->ctx->r->trace_draws && !rs->traced_triangle) { /* VOLAND_TRACE_DRAWS: the draw's first triangle */
    rs->traced_triangle = true;
    log_info("[gpu]   triangle %u %u %u%s: (%g %g %g %g) (%g %g %g %g) (%g %g %g %g)", i0, i1, i2, ok ? "" : " (unshaded)",
             (double)va.pos[0], (double)va.pos[1], (double)va.pos[2], (double)va.pos[3], (double)vb.pos[0], (double)vb.pos[1],
             (double)vb.pos[2], (double)vb.pos[3], (double)vc.pos[0], (double)vc.pos[1], (double)vc.pos[2], (double)vc.pos[3]);
    Screen_Vertex sv[3];
    to_screen(rs, &va, &sv[0]);
    to_screen(rs, &vb, &sv[1]);
    to_screen(rs, &vc, &sv[2]);
    log_info("[gpu]   on screen (%g %g) (%g %g) (%g %g); viewport %s scale %g %g offset %g %g, lower-left %d, cull %d face 0x%x "
             "front %s (FRONT_FACE 0x%x WINDOW_ORIGIN 0x%x swizzle 0x%x)",
             (double)sv[0].x, (double)sv[0].y, (double)sv[1].x, (double)sv[1].y, (double)sv[2].x, (double)sv[2].y,
             (rs->ctx->regs[REG_VIEWPORT_SCALE_OFFSET] & 1u) ? "on" : "off", (double)rs->vp_scale[0], (double)rs->vp_scale[1], (double)rs->vp_offset[0],
             (double)rs->vp_offset[1], rs->lower_left, rs->cull, rs->cull_face, rs->front_ccw ? "ccw" : "cw",
             rs->ctx->regs[REG_FRONT_FACE], rs->ctx->regs[REG_WINDOW_ORIGIN], rs->ctx->regs[REG_VIEWPORT_SWIZZLE]);
  }
  if (!ok) return;
  const Vertex *p = prov == 0 ? &va : (prov == 1 ? &vb : &vc);
  draw_triangle(rs, &va, &vb, &vc, p);
}

static void emit_line(Raster_State *rs, Vertex_Cache *cache, uint32_t i0, uint32_t i1) {
  bool ok = true;
  Vertex a = *vertex_get(rs->ctx, cache, i0, &ok);
  Vertex b = *vertex_get(rs->ctx, cache, i1, &ok);
  if (ok) draw_line(rs, &a, &b);
}

static void assemble(Raster_State *rs, Vertex_Cache *cache, Assembler *as, uint32_t index) {
  const uint32_t last = rs->provoking_last ? 2u : 0u;
  const uint32_t n = as->n++;
  if (n == 0) as->first = index;
  switch (as->topology) {
  case TOPOLOGY_POINTS: {
    if (gpu_raw_vertices()) { /* a one-pixel point for the GPU vertex stage's point list */
      gpu_vs_primitive_ids(rs, &index, 1u, 0);
      break;
    }
    bool ok = true;
    Vertex v = *vertex_get(rs->ctx, cache, index, &ok);
    if (ok) draw_point(rs, &v);
    break;
  }
  case TOPOLOGY_LINES:
    if (n % 2u == 1u) emit_line(rs, cache, as->prev[0], index);
    break;
  case TOPOLOGY_LINE_STRIP:
  case TOPOLOGY_LINE_LOOP:
    if (n >= 1u) emit_line(rs, cache, as->prev[0], index);
    break;
  case TOPOLOGY_TRIANGLES:
    if (n % 3u == 2u) emit_triangle(rs, cache, as->prev[1], as->prev[0], index, last);
    break;
  case TOPOLOGY_TRIANGLE_STRIP:
    if (n >= 2u) {
      if (n % 2u == 0) emit_triangle(rs, cache, as->prev[1], as->prev[0], index, last);
      else emit_triangle(rs, cache, as->prev[0], as->prev[1], index, rs->provoking_last ? 2u : 1u); /* its first vertex is second */
    }
    break;
  case TOPOLOGY_TRIANGLE_FAN:
  case TOPOLOGY_POLYGON:
    if (n >= 2u) emit_triangle(rs, cache, as->first, as->prev[0], index, rs->provoking_last ? 2u : 1u);
    break;
  case TOPOLOGY_QUADS:
    if (n % 4u == 3u) {
      emit_triangle(rs, cache, as->prev[2], as->prev[1], as->prev[0], 2u);
      emit_triangle(rs, cache, as->prev[2], as->prev[0], index, 2u);
    }
    break;
  case TOPOLOGY_QUAD_STRIP:
    if (n >= 3u && n % 2u == 1u) {
      emit_triangle(rs, cache, as->prev[2], as->prev[1], index, 2u);
      emit_triangle(rs, cache, as->prev[2], index, as->prev[0], 2u);
    }
    break;
  default:
    break;
  }
  as->prev[2] = as->prev[1];
  as->prev[1] = as->prev[0];
  as->prev[0] = index;
}

static uint32_t gpu_pull_bulk(Raster_State *rs, const uint32_t *ids, uint32_t count);
static uint32_t gpu_pull_bulk_ordered(Raster_State *rs, const uint32_t *ids, uint32_t count, uint32_t provoking);
static bool gpu_draw_prepared(void);

/* A strip's triangles from ids[0..count) for the GPU vertex stage, each in
 * the order assemble gives emit_triangle, then rotated so its provoking
 * vertex is first, as gpu_vs_primitive_ids does: Tears of the Kingdom draws ~36%
 * of its ids as strips, and the assembler's per-triangle path was ~10% of
 * its GPU thread at Gerudo Town. Returns the ids consumed. */
static uint32_t g_bulk_triangles[TRIANGLE_INDICES * INDEX_BATCH];
static uint32_t assemble_bulk_strip(Raster_State *rs, Assembler *as, const uint32_t *ids, uint32_t count) {
  const uint32_t provoking = rs->provoking_last ? 2u : 0u;
  uint32_t a = as->prev[1], b = as->prev[0];
  for (uint32_t k = 0; k < count; k++) {
    uint32_t t[TRIANGLE_INDICES];
    if ((as->n + k) % 2u == 0) {
      t[0] = a;
      t[1] = b;
    } else if (rs->provoking_last) {
      t[0] = b;
      t[1] = a;
    } else { /* the same winding from its first vertex, the provoking one */
      t[0] = a;
      t[1] = ids[k];
    }
    t[2] = !rs->provoking_last && (as->n + k) % 2u ? b : ids[k];
    memcpy(g_bulk_triangles + TRIANGLE_INDICES * k, t, sizeof(t));
    a = b;
    b = ids[k];
  }
  const uint32_t took = gpu_pull_bulk_ordered(rs, g_bulk_triangles, TRIANGLE_INDICES * count, provoking) / TRIANGLE_INDICES;
  for (uint32_t k = 0; k < took; k++) { /* the assembler's state after them */
    as->prev[2] = as->prev[1];
    as->prev[1] = as->prev[0];
    as->prev[0] = ids[k];
  }
  as->n += took;
  return took;
}

/* Triangles of a list or strip from ids[0..count): the assembler until
 * the draw is prepared (and, for a list, at a triangle boundary; for a
 * strip, two ids in), then whole triangles in bulk (gpu_pull_bulk).
 * Returns how many ids were consumed; the caller assembles the rest. */
static uint32_t assemble_bulk(Raster_State *rs, Vertex_Cache *cache, Assembler *as, const uint32_t *ids, uint32_t count) {
  uint32_t i = 0;
  if (as->topology == TOPOLOGY_TRIANGLE_STRIP) {
    while (i < count && (!gpu_draw_prepared() || as->n < 2u)) assemble(rs, cache, as, ids[i++]);
    return i + assemble_bulk_strip(rs, as, ids + i, count - i);
  }
  while (i < count && (!gpu_draw_prepared() || as->n % 3u != 0)) assemble(rs, cache, as, ids[i++]);
  const uint32_t took = gpu_pull_bulk(rs, ids + i, count - i);
  as->n += took;
  return i + took;
}

static void assemble_end(Raster_State *rs, Vertex_Cache *cache, Assembler *as) {
  if (as->topology == TOPOLOGY_LINE_LOOP && as->n >= 2u) emit_line(rs, cache, as->prev[0], as->first);
  as->n = 0;
}

/* ---- GPU mode (§13: the WebGPU renderer) -------------------------- */

/* Everything up to the rasteriser runs here as in software mode; each
 * triangle that survives clipping and culling goes into the draw's vertex
 * list in WebGPU NDC (gpu_records.h), and the draw becomes one DRAW record:
 * attachments, fixed-function state, the pixel program as WGSL, its
 * textures and its constant buffers. Render targets exist only as GPU
 * textures (Raster3d_Gpu_Surface); textures are decoded here, uploaded
 * once and re-uploaded when their guest bytes change. */

#define GPU_SHADER_FAILED UINT32_MAX
#define GPU_WGSL_BYTES ((size_t)1 << 20)
#define GPU_DISPATCH_LOGS 24u /* programs logged keeping the dispatch loop */
#define GPU_VERTEX_BYTES ((size_t)768 * 1024)
#define GPU_DATA_WORDS (WGSL_DRAW_CONSTANT_WORDS + 2u * SM_CBUF_SLOTS * (CBUF_SLOT_BYTES / 4u))
/* What one draw's data may hold: the GPU worker binds it through a 2 MiB
 * window (gpu-executor.ts DATA_WINDOW_BYTES). */
#define GPU_DATA_WINDOW_WORDS ((2u << 20) / 4u)
#define GPU_POOL_WORDS (GPU_POOL_BYTES / 4u)
#define GPU_VERTEX_HEADER_BYTES (GPU_VERTEX_HEADER_WORDS * 4u)

/* 16-bit normalized targets are kept exact (GPU_DEVICE_NORM16). */
static bool g_norm16_targets;

void raster3d_set_gpu_compression(Raster3d *r, uint32_t mask) {
  const uint32_t compression = mask & (GPU_COMPRESSION_BC | GPU_COMPRESSION_ASTC);
  if (r->gpu_compression != mask) {
    log_info("[gpu] compressed textures upload as they are: %s%s", (mask & GPU_COMPRESSION_BC) ? "BCn " : "",
             (mask & GPU_COMPRESSION_ASTC) ? "ASTC" : compression ? "" : "none");
    if (mask & GPU_DEVICE_SUBGROUPS) log_info("[gpu] 32-lane subgroups: compute shuffles and votes run on the GPU");
    if (mask & GPU_DEVICE_FLOAT32_FILTERABLE) log_info("[gpu] 32-bit float textures filter in the sampler");
    if (mask & GPU_DEVICE_NORM16) log_info("[gpu] 16-bit normalized colour targets are exact");
    if (mask & GPU_DEVICE_WIDE_VARYINGS) log_info("[gpu] up to %u varyings a draw", WGSL_MAX_VARYINGS);
    if (mask & GPU_DEVICE_CLIP_DISTANCES) log_info("[gpu] user clip planes clip in the rasteriser");
    if (mask & GPU_DEVICE_DUAL_SOURCE) log_info("[gpu] dual-source blending");
    if (mask & GPU_DEVICE_MORE_TEXTURES) log_info("[gpu] up to %u textures a draw", WGSL_MAX_TEXTURES);
  }
  r->gpu_compression = mask;
  g_norm16_targets = (mask & GPU_DEVICE_NORM16) != 0;
}

static bool g_stale_reads;

static void small_targets_reset(Raster3d *r) { /* the answers went to another stream */
  memset(r->small, 0, sizeof(r->small));
  r->small_head = r->small_tail = 0;
  r->small_linear = 0;
  __atomic_store_n(&r->linear_landed, r->linear_asked, __ATOMIC_RELEASE); /* none will */
  __atomic_store_n(&r->small_linear_read, false, __ATOMIC_RELAXED);
  r->small_due = false;
  memset(r->rows, 0, sizeof(r->rows));
  r->rows_head = r->rows_tail = 0;
  r->rows_due = false;
  memset(r->compute, 0, sizeof(r->compute));
  r->compute_head = r->compute_tail = 0;
}

void raster3d_set_gpu(Raster3d *r, Gpu_Stream *stream) {
  if (!r->ready) return;
  /* The same stream goes on (a save state's load): its consumer still holds
   * the mirrors' buffers. Another one's went with the old stream. */
  const bool same = stream && r->gpu == stream;
  gpu_mirror_reset(same ? stream : NULL);
  if (!same) g_vpool.on_gpu = g_ipool.on_gpu = false;
  r->gpu = stream;
  small_targets_reset(r);
  vpool_reset();
  cbuf_held_reset(); /* a restore replaced guest memory */
  r->gpu_pool_used = GPU_POOL_WORDS; /* the next draw starts a new epoch */
  g_stale_reads = stream && getenv("VOLAND_STALE_READS");
  r->stream_out_cpu = getenv("VOLAND_STREAM_OUT_CPU") != NULL;
  g_vpool_out_mul = r->stream_out_one_set ? 0u : VPOOL_OUT_SET_MUL; /* the pages were forgotten above */
  if (stream) log_info("[gpu] WebGPU renderer: draws stream to the GPU worker");
}

static void gpu_vertex_map_reset(void);

void raster3d_gpu_forget(Raster3d *r) {
  if (!r->ready) return;
  for (uint32_t i = 0; i < r->texture_slots; i++) {
    Raster3d_Texture *t = &r->textures[i];
    t->gpu_id = 0;
    t->gpu_bytes = 0;
    t->valid = false;
  }
  r->gpu_texture_bytes = 0;
  small_targets_reset(r);
  memset(r->gpu_surfaces, 0, sizeof(r->gpu_surfaces));
  memset(r->gpu_surface_head, 0, sizeof(r->gpu_surface_head));
  memset(r->gpu_surface_next, 0, sizeof(r->gpu_surface_next));
  r->gpu_surface_bytes = 0;
  memset(r->gpu_gathers, 0, sizeof(r->gpu_gathers));
  memset(r->gpu_shaders, 0, GPU_SHADERS_BYTES);
  gpu_vertex_map_reset();
}

/* The pool (gpu_records.h): a draw's chunks all fit in the epoch they
 * start in when this much room is left (both stages' constant buffers and
 * global buffers at their largest). */
#define GPU_POOL_DRAW_WORDS ((uint32_t)(GPU_DATA_STORAGE / 4u))
_Static_assert(GPU_POOL_DRAW_WORDS * 2u <= GPU_POOL_WORDS, "a pool epoch holds at least two draws");
_Static_assert(WGSL_MAX_GLOBALS <= RASTER_GPU_POOL_GLOBALS, "a pool key per global buffer");
#define GPU_POOL_KEY_VS_CBUF SM_CBUF_SLOTS
#define GPU_POOL_KEY_VS_GLOBALS (2u * SM_CBUF_SLOTS)
#define GPU_POOL_KEY_PS_GLOBALS (2u * SM_CBUF_SLOTS + RASTER_GPU_POOL_GLOBALS)

/* Called before a draw's chunks: a new epoch from offset 0 if they might
 * not fit. Chunks of the old epoch are never found again. */
static void gpu_pool_reserve(Raster3d *r) {
  if (r->gpu_pool_used + GPU_POOL_DRAW_WORDS <= GPU_POOL_WORDS) return;
  r->gpu_pool_used = 0;
  r->gpu_pool_epoch++;
}

/* The pool word offset of `n` words: where key's last chunk is when they
 * are the same, else appended (a POOL_WRITE; the first of an epoch wraps). */
/* Whether `n` words are equal, eight at a time (a vector compare under
 * wasm SIMD): Emscripten's memcmp goes a byte at a time, and the compare
 * of each draw's constant buffers with the last chunk was ~15% of Tears
 * of the Kingdom's GPU thread in the browser. */
#define WORDS_EQUAL_STEP 8u
static bool words_equal(const uint32_t *a, const uint32_t *b, uint32_t n) {
  uint32_t i = 0;
  for (; i + WORDS_EQUAL_STEP <= n; i += WORDS_EQUAL_STEP) {
    uint32_t diff = 0;
    for (uint32_t k = 0; k < WORDS_EQUAL_STEP; k++) diff |= a[i + k] ^ b[i + k];
    if (diff) return false;
  }
  for (; i < n; i++)
    if (a[i] != b[i]) return false;
  return true;
}

static uint32_t gpu_pool_put(Raster3d *r, uint32_t key, const uint32_t *words, uint32_t n) {
  Raster3d_Gpu_Stats *st = &r->gpu_stats;
  const uint64_t bytes = (uint64_t)n * 4u;
  if (r->gpu_pool_last[key].epoch == r->gpu_pool_epoch && r->gpu_pool_last[key].words == n &&
      words_equal(r->gpu_pool + r->gpu_pool_last[key].at, words, n)) {
    st->pool_reused_bytes += bytes;
    return r->gpu_pool_last[key].at;
  }
  const uint32_t at = r->gpu_pool_used;
  memcpy(r->gpu_pool + at, words, (size_t)bytes);
  r->gpu_pool_used += n;
  r->gpu_pool_last[key].epoch = r->gpu_pool_epoch;
  r->gpu_pool_last[key].at = at;
  r->gpu_pool_last[key].words = n;
  r->gpu_pool_last[key].source = 0; /* gpu_pool_put_cbuf names the source */
  st->pool_bytes += bytes;
  if (r->gpu) {
    const Gpu_Rec_Pool_Write head = {at * 4u, (uint32_t)bytes, at == 0 ? GPU_POOL_WRAP : 0u, 0u};
    uint8_t *p = gpu_stream_begin(r->gpu, GPU_REC_POOL_WRITE, (uint32_t)(sizeof(head) + bytes));
    memcpy(p, &head, sizeof(head));
    memcpy(p + sizeof(head), words, (size_t)bytes);
    gpu_stream_end(r->gpu);
  }
  return at;
}

/* gpu_pool_put for constant-buffer slot `slot` of `stage`: when the slot
 * was not read again since the key's last chunk came from it (it was
 * held, env_setup), that chunk is still its contents - no compare. The
 * compare of every bound constant buffer per draw was 9% of Tears of the
 * Kingdom's GPU thread. */
static uint32_t gpu_pool_put_cbuf(Raster3d *r, uint32_t key, uint32_t stage, uint32_t slot, const uint32_t *words, uint32_t n) {
  const uint64_t source = g_cbuf_held[stage][slot].reads + 1u; /* +1: 0 means unknown */
  if (r->gpu_pool_last[key].source == source && r->gpu_pool_last[key].epoch == r->gpu_pool_epoch &&
      r->gpu_pool_last[key].words == n) {
    r->gpu_stats.pool_reused_bytes += (uint64_t)n * 4u;
    return r->gpu_pool_last[key].at;
  }
  const uint32_t at = gpu_pool_put(r, key, words, n);
  r->gpu_pool_last[key].source = source;
  return at;
}

static uint32_t gpu_new_id(Raster3d *r) {
  if (++r->gpu_next_id == 0 || r->gpu_next_id == GPU_SHADER_FAILED) r->gpu_next_id = 1;
  return r->gpu_next_id;
}

/* The GPU format for a render-target format, and whether guest bytes
 * upload unchanged (same layout). */
static uint32_t gpu_color_format(uint32_t format, bool *direct) {
  *direct = true;
  switch (format) {
  case 0xC0: return GPU_FMT_RGBA32_FLOAT;
  case 0xC1: return GPU_FMT_RGBA32_SINT;
  case 0xC2: return GPU_FMT_RGBA32_UINT;
  case 0xC6:
    if (g_norm16_targets) return GPU_FMT_RGBA16_UNORM;
    break;
  /* Breath of the Wild's terrain heights: half floats made 10 cm steps of
   * its slopes (striped grass), 40 cm ones in its mountains. */
  case 0xEE:
    if (g_norm16_targets) return GPU_FMT_R16_UNORM;
    break;
  /* Super Smash Bros. Ultimate's shadow map: a depth and its square, whose
   * difference it trusts to 0.0001. Half floats step by 0.0005 there, and
   * lit pixels all over the fighters and the stage came out black. */
  case 0xDA:
    if (g_norm16_targets) return GPU_FMT_RG16_UNORM;
    break;
  case 0xC7:
    if (g_norm16_targets) return GPU_FMT_RGBA16_SNORM;
    break;
  case 0xDB:
    if (g_norm16_targets) return GPU_FMT_RG16_SNORM;
    break;
  case 0xEF:
    if (g_norm16_targets) return GPU_FMT_R16_SNORM;
    break;
  case 0xC8: return GPU_FMT_RGBA16_SINT;
  case 0xC9: return GPU_FMT_RGBA16_UINT;
  case 0xCA: return GPU_FMT_RGBA16_FLOAT;
  case 0xCB: return GPU_FMT_RG32_FLOAT;
  case 0xCD: return GPU_FMT_RG32_UINT;
  case 0xCF: case 0xE6: return GPU_FMT_BGRA8_UNORM;
  case 0xD0: case 0xE7: return GPU_FMT_BGRA8_SRGB;
  case 0xD1: return GPU_FMT_RGB10A2_UNORM;
  case 0xD5: case 0xF9: return GPU_FMT_RGBA8_UNORM;
  case 0xD6: case 0xFA: return GPU_FMT_RGBA8_SRGB;
  case 0xD9: return GPU_FMT_RGBA8_UINT;
  case 0xDE: return GPU_FMT_RG16_FLOAT;
  case 0xE0: return GPU_FMT_RG11B10_UFLOAT;
  case 0xE3: return GPU_FMT_R32_SINT;
  case 0xE4: return GPU_FMT_R32_UINT;
  case 0xE5: case 0xFF: return GPU_FMT_R32_FLOAT;
  case 0xEA: return GPU_FMT_RG8_UNORM;
  case 0xF2: return GPU_FMT_R16_FLOAT;
  case 0xF3: return GPU_FMT_R8_UNORM;
  default: break;
  }
  *direct = false;
  const Color_Format *f = color_format(format);
  if (f && f->kind == KIND_UINT) return GPU_FMT_RGBA32_UINT;
  if (f && f->kind == KIND_SINT) return GPU_FMT_RGBA32_SINT;
  return GPU_FMT_RGBA16_FLOAT;
}

static uint32_t gpu_zeta_format(uint32_t format) {
  switch (format) {
  case ZT_ZF32: return GPU_FMT_DEPTH32F;
  case ZT_Z16: return GPU_FMT_DEPTH16;
  case ZT_ZF32_X24S8: return GPU_FMT_DEPTH32F_STENCIL8;
  case ZT_S8: return GPU_FMT_STENCIL8;
  default: return GPU_FMT_DEPTH24_STENCIL8;
  }
}

/* A colour format without an alpha channel (X8 and padded formats): the
 * reference stores and reads alpha as 1 there. */
static bool format_lacks_alpha(uint32_t format) {
  const Color_Format *f = color_format(format);
  if (!f) return false;
  for (uint32_t i = 0; i < f->count; i++)
    if (f->channel[i] == 3u) return false;
  return true;
}

/* A 4-byte format whose fourth byte is padding (X8B8G8R8 and kin): uploaded
 * as RGBA8, so that byte must read as alpha 1. Not formats that merely
 * have no alpha - R11G11B10, R32F, RG16F use all four bytes, and forcing
 * the top one to 0xFF made every texel's blue (R11G11B10) or value
 * (R32F, RG16F's green) NaN or wild. */
static bool format_has_pad_byte(uint32_t format) {
  const Color_Format *f = color_format(format);
  return f && f->bytes == 4u && f->count == 4u && f->channel[3] == CH_PAD && f->bits[3] == 8u;
}

static bool gpu_format_is_int(uint32_t f, bool *is_signed) {
  *is_signed = f == GPU_FMT_RGBA16_SINT || f == GPU_FMT_RGBA32_SINT || f == GPU_FMT_R32_SINT;
  return *is_signed || f == GPU_FMT_RGBA32_UINT || f == GPU_FMT_RGBA16_UINT || f == GPU_FMT_RGBA8_UINT ||
         f == GPU_FMT_RG32_UINT || f == GPU_FMT_R32_UINT;
}

/* Formats a WebGPU filtering sampler accepts without optional features:
 * also the block-compressed ones (BCn, ASTC) uploaded as they are, whose
 * shader taps (textureLoad) read the same decoded texels the sampler
 * filters - Super Mario Odyssey filtered most of its texture samples in
 * the shader before they were listed. */
static bool gpu_format_filterable(const Raster3d *r, uint32_t f) {
  if (f >= GPU_FMT_BC1_UNORM && f <= GPU_FMT_BC7_SRGB) return true;
  /* Tears of the Kingdom's R32F textures were 94% of the shader-filtered
   * bindings (1.7 M per 600 frames). */
  if ((f == GPU_FMT_R32_FLOAT || f == GPU_FMT_RG32_FLOAT || f == GPU_FMT_RGBA32_FLOAT) &&
      (r->gpu_compression & GPU_DEVICE_FLOAT32_FILTERABLE))
    return true;
  if (f >= GPU_FMT_ASTC_FIRST && f <= GPU_FMT_ASTC_LAST) return true;
  switch (f) {
  case GPU_FMT_RGBA8_UNORM: case GPU_FMT_RGBA8_SRGB: case GPU_FMT_BGRA8_UNORM: case GPU_FMT_BGRA8_SRGB:
  case GPU_FMT_RGBA16_FLOAT: case GPU_FMT_R8_UNORM: case GPU_FMT_RG8_UNORM: case GPU_FMT_R16_FLOAT:
  case GPU_FMT_RG16_FLOAT: case GPU_FMT_RG11B10_UFLOAT: case GPU_FMT_RGB10A2_UNORM:
    return true;
  default:
    return false;
  }
}

static void gpu_destroy(Raster3d *r, uint32_t id) {
  if (id) gpu_stream_write(r->gpu, GPU_REC_TEXTURE_DESTROY, &id, sizeof(id));
}

static void gpu_create(Raster3d *r, uint32_t id, uint32_t format, uint32_t width, uint32_t height, uint32_t layers,
                       uint32_t usage, uint32_t levels) {
  const Gpu_Rec_Texture_Create c = {id, format, width, height, layers, usage, levels, 0};
  gpu_stream_write(r->gpu, GPU_REC_TEXTURE_CREATE, &c, sizeof(c));
}

/* `t`'s new GPU copy holds `bytes`: counted, then least recently used
 * copies dropped (dead slots' first) until the total fits the budget. A
 * dropped texture's slot is invalidated, so its next use loads it again.
 * Never `t` itself or a texture the current draw samples. */
static void gpu_texture_account(Raster3d *r, Raster3d_Texture *t, uint64_t bytes) {
  r->gpu_texture_bytes = r->gpu_texture_bytes - t->gpu_bytes + bytes;
  t->gpu_bytes = bytes;
  while (r->gpu_texture_bytes > RASTER_GPU_TEXTURE_BUDGET_BYTES) {
    Raster3d_Texture *victim = NULL;
    uint32_t victim_age = 0;
    for (uint32_t i = 0; i < r->texture_slots; i++) {
      Raster3d_Texture *v = &r->textures[i];
      if (v == t || !v->gpu_id || (v->valid && v->last_used == r->draw_serial)) continue;
      const uint32_t age = v->valid ? v->last_used : 0u;
      if (!victim || age < victim_age) {
        victim = v;
        victim_age = age;
      }
    }
    if (!victim) return; /* the current draw holds the rest */
    gpu_destroy(r, victim->gpu_id);
    victim->gpu_id = 0;
    victim->valid = false;
    r->gpu_texture_bytes -= victim->gpu_bytes;
    victim->gpu_bytes = 0;
    r->gpu_stats.texture_budget_drops++;
  }
}

/* Uploads rows of tightly packed texels in records that fit the stream. */
/* Rows [y0, y0 + height) of texture `id` from `rows` (row 0 = y0). */
static void gpu_write_rows_at(Raster3d *r, uint32_t id, uint32_t width, uint32_t y0, uint32_t height, uint32_t layer,
                              uint32_t bytes_per_row, const uint8_t *rows) {
  const uint64_t budget = gpu_stream_max_payload(r->gpu) - sizeof(Gpu_Rec_Texture_Write);
  uint32_t per_record = (uint32_t)(budget / bytes_per_row);
  if (per_record == 0) per_record = 1;
  for (uint32_t y = 0; y < height; y += per_record) {
    const uint32_t n = height - y < per_record ? height - y : per_record;
    const uint32_t data = n * bytes_per_row;
    const uint32_t padded = (data + 7u) & ~7u;
    uint8_t *p = gpu_stream_begin(r->gpu, GPU_REC_TEXTURE_WRITE, (uint32_t)sizeof(Gpu_Rec_Texture_Write) + padded);
    const Gpu_Rec_Texture_Write w = {id, 0, y0 + y, width, n, layer, bytes_per_row, data};
    memcpy(p, &w, sizeof(w));
    memcpy(p + sizeof(w), rows + (uint64_t)y * bytes_per_row, data);
    gpu_stream_end(r->gpu);
    r->gpu_stats.upload_bytes += data;
  }
}

static void gpu_write_rows(Raster3d *r, uint32_t id, uint32_t width, uint32_t height, uint32_t layer,
                           uint32_t bytes_per_row, const uint8_t *rows) {
  gpu_write_rows_at(r, id, width, 0, height, layer, bytes_per_row, rows);
}

/* ---- block-compressed textures uploaded as they are ---------------- */

#define TEX_FORMAT_BC6H_SF16 0x10u
#define TEX_FORMAT_BC6H_UF16 0x11u
#define TEX_FORMAT_BC7U 0x17u
#define TEX_FORMAT_DXT1 0x24u
#define TEX_FORMAT_DXT23 0x25u
#define TEX_FORMAT_DXT45 0x26u
#define TEX_FORMAT_DXN1 0x27u
#define TEX_FORMAT_DXN2 0x28u

/* Maxwell's ASTC format codes in WebGPU's footprint order (gpu_records.h). */
static const uint8_t k_astc_formats[GPU_ASTC_FOOTPRINTS] = {0x40, 0x50, 0x41, 0x51, 0x42, 0x55, 0x52,
                                                            0x44, 0x56, 0x57, 0x53, 0x45, 0x54, 0x46};

/* Packed formats WebGPU samples as they are, giving what tex_decode_texel
 * does (missing components 0, alpha 1) - 4 bytes a texel instead of the
 * 16 of the decoded RGBA32F copy. */
#define TEX_FORMAT_A2B10G10R10 0x09u
#define TEX_FORMAT_BF10GF11RF11 0x21u
#define TEX_FORMAT_ZF32 0x2fu

static uint32_t gpu_packed_format(const Tex_Header *h) {
  switch (h->format) {
  case TEX_FORMAT_ZF32: return GPU_FMT_R32_FLOAT;              /* the decoder reads the float as it is */
  case TEX_FORMAT_BF10GF11RF11: return GPU_FMT_RG11B10_UFLOAT; /* likewise, whatever the data types */
  case TEX_FORMAT_A2B10G10R10:
    if (h->srgb) return GPU_FMT_NONE; /* no sRGB variant */
    for (uint32_t c = 0; c < 4u; c++)
      if (h->data_type[c] != TEX_DATA_UNORM) return GPU_FMT_NONE;
    return GPU_FMT_RGB10A2_UNORM;
  default: return GPU_FMT_NONE;
  }
}

/* The GPU format a texture uploads to undecoded, or GPU_FMT_NONE: the
 * packed formats above, BCn / ASTC the device samples; 2D (array, cube)
 * images, LDR ASTC only. An image that is not whole blocks gets a GPU
 * texture that is (WebGPU's rule; gpu_texture_native), sampled at the
 * image's own size. */
static uint32_t gpu_native_format(const Raster3d *r, const Tex_Header *h) {
  if (!r->gpu) return GPU_FMT_NONE;
  if (h->type != TEX_TYPE_2D && h->type != TEX_TYPE_2D_NO_MIPMAP && h->type != TEX_TYPE_2D_ARRAY &&
      h->type != TEX_TYPE_CUBE && h->type != TEX_TYPE_CUBE_ARRAY)
    return GPU_FMT_NONE;
  if (h->layout != TEX_LAYOUT_BLOCK_LINEAR && h->layout != TEX_LAYOUT_PITCH) return GPU_FMT_NONE;
  /* An RGBA8 cube map with mip levels: as it is, the guest's own levels.
   * Decoded, a cube keeps level 0 alone (rendered mips are 2D only), and
   * Super Mario Odyssey's environment probes - rendered level by level,
   * the small levels prefiltered light the world is lit by - loaded from
   * a save state in a fresh page lit the world dark. */
  if ((h->type == TEX_TYPE_CUBE || h->type == TEX_TYPE_CUBE_ARRAY) && h->levels > 1u && h->format == TEX_FORMAT_A8B8G8R8) {
    bool unorm = true;
    for (uint32_t c = 0; c < 4u; c++) unorm &= h->data_type[c] == TEX_DATA_UNORM;
    if (unorm) return h->srgb ? GPU_FMT_RGBA8_SRGB : GPU_FMT_RGBA8_UNORM;
  }
  const uint32_t packed = gpu_packed_format(h);
  if (packed != GPU_FMT_NONE || !r->gpu_compression) return packed;
  uint32_t bytes = 0, bw = 0, bh = 0;
  if (!tex_format_info(h->format, &bytes, &bw, &bh) || bw == 1u) return GPU_FMT_NONE;
  const bool bc = (r->gpu_compression & GPU_COMPRESSION_BC) != 0, srgb = h->srgb;
  const bool snorm = h->data_type[0] == TEX_DATA_SNORM;
  switch (h->format) {
  case TEX_FORMAT_DXT1: return bc ? (srgb ? GPU_FMT_BC1_SRGB : GPU_FMT_BC1_UNORM) : GPU_FMT_NONE;
  case TEX_FORMAT_DXT23: return bc ? (srgb ? GPU_FMT_BC2_SRGB : GPU_FMT_BC2_UNORM) : GPU_FMT_NONE;
  case TEX_FORMAT_DXT45: return bc ? (srgb ? GPU_FMT_BC3_SRGB : GPU_FMT_BC3_UNORM) : GPU_FMT_NONE;
  case TEX_FORMAT_DXN1: return bc ? (snorm ? GPU_FMT_BC4_SNORM : GPU_FMT_BC4_UNORM) : GPU_FMT_NONE;
  case TEX_FORMAT_DXN2: return bc ? (snorm ? GPU_FMT_BC5_SNORM : GPU_FMT_BC5_UNORM) : GPU_FMT_NONE;
  case TEX_FORMAT_BC6H_SF16: return bc ? GPU_FMT_BC6H_FLOAT : GPU_FMT_NONE;
  case TEX_FORMAT_BC6H_UF16: return bc ? GPU_FMT_BC6H_UFLOAT : GPU_FMT_NONE;
  case TEX_FORMAT_BC7U: return bc ? (srgb ? GPU_FMT_BC7_SRGB : GPU_FMT_BC7_UNORM) : GPU_FMT_NONE;
  default: break;
  }
  if (!(r->gpu_compression & GPU_COMPRESSION_ASTC)) return GPU_FMT_NONE;
  if (h->data_type[0] != TEX_DATA_UNORM) {
    log_debug("[gpu] texture %ux%u fmt 0x%02x: data type %u, decoded", h->width, h->height, h->format, h->data_type[0]);
    return GPU_FMT_NONE;
  }
  for (uint32_t i = 0; i < GPU_ASTC_FOOTPRINTS; i++)
    if (k_astc_formats[i] == h->format) return GPU_FMT_ASTC_FIRST + 2u * i + (srgb ? 1u : 0u);
  return GPU_FMT_NONE;
}

/* An ASTC void-extent block: constant RGBA 0 (transparent black). */
static const uint8_t k_astc_transparent_block[16] = {0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0};

/* All-zero ASTC blocks (untouched texture memory) become transparent
 * black, as the CPU decoder treats them, not the GPU's error colour. */
static void astc_clear_zero_blocks(uint8_t *blocks, uint64_t bytes) {
  static const uint8_t zero[16];
  for (uint64_t at = 0; at + 16u <= bytes; at += 16u)
    if (memcmp(blocks + at, zero, 16) == 0) memcpy(blocks + at, k_astc_transparent_block, 16);
}

/* Rows [y0, y0 + rows) of blocks of one level (row 0 = y0) in records
 * that fit the stream. */
static void gpu_write_level_rows(Raster3d *r, uint32_t id, uint32_t level, uint32_t layer, uint32_t block_w,
                                 uint32_t block_h, uint32_t cols, uint32_t y0, uint32_t rows, uint32_t row_bytes,
                                 const uint8_t *data) {
  const uint64_t budget = gpu_stream_max_payload(r->gpu) - sizeof(Gpu_Rec_Texture_Write_Level);
  uint32_t per_record = (uint32_t)(budget / row_bytes);
  if (per_record == 0) per_record = 1;
  for (uint32_t y = 0; y < rows; y += per_record) {
    const uint32_t n = rows - y < per_record ? rows - y : per_record;
    const uint32_t bytes = n * row_bytes, padded = (bytes + 7u) & ~7u;
    uint8_t *p = gpu_stream_begin(r->gpu, GPU_REC_TEXTURE_WRITE_LEVEL, (uint32_t)sizeof(Gpu_Rec_Texture_Write_Level) + padded);
    const Gpu_Rec_Texture_Write_Level w = {id, level, layer, (y0 + y) * block_h, cols * block_w, n * block_h, row_bytes,
                                           bytes};
    memcpy(p, &w, sizeof(w));
    memcpy(p + sizeof(w), data + (size_t)y * row_bytes, bytes);
    gpu_stream_end(r->gpu);
    r->gpu_stats.upload_bytes += bytes;
  }
}

/* A block-compressed texture's GPU copy: every level of every layer, the
 * blocks as they are (deswizzled one GOB block row at a time through the
 * staging buffer). False when its guest bytes are unreadable. */
static bool gpu_texture_native(Raster3d *r, Raster3d_Texture *t, const Tex_Header *h, const Gpu_Memory *mem,
                               uint32_t format) {
  uint32_t element = 0, bw = 0, bh = 0;
  if (!tex_format_info(h->format, &element, &bw, &bh)) return false;
  const uint32_t layers = tex_layer_count(h);
  uint32_t full = 1;
  for (uint32_t size = h->width > h->height ? h->width : h->height; size > 1u; size >>= 1) full++;
  uint32_t levels = h->levels ? h->levels : 1u;
  if (levels > full) levels = full;
  if (h->layout == TEX_LAYOUT_PITCH || h->type == TEX_TYPE_2D_NO_MIPMAP) levels = 1;
  Tex_Level_Layout last;
  if (!tex_level_layout(h, levels - 1u, &last)) return false;
  const uint64_t chain = last.block_linear
                             ? last.offset + block_linear_size(last.row_bytes, last.rows, last.block_height_log2)
                             : (uint64_t)last.pitch * last.rows;
  const uint64_t stride = tex_layer_stride(h);
  const bool same = t->gpu_id && t->native && t->gpu_width == h->width && t->gpu_height == h->height &&
                    t->gpu_layers == layers && t->gpu_format == format && t->gpu_levels == levels;
  if (!same) {
    /* Whole blocks: the guest's blocks cover the padding too (they hold
     * the image's edge region). The shader samples the image's own size
     * (WGSL_TEXP_SIZE), so the padding is never addressed. */
    const uint32_t width = (h->width + bw - 1u) / bw * bw, height = (h->height + bh - 1u) / bh * bh;
    gpu_destroy(r, t->gpu_id);
    t->gpu_id = gpu_new_id(r);
    gpu_create(r, t->gpu_id, format, width, height, layers, GPU_USAGE_SAMPLED, levels);
    gpu_texture_account(r, t, stride * layers);
    t->gpu_padded = width != h->width || height != h->height;
    t->gpu_width = h->width;
    t->gpu_height = h->height;
    t->gpu_layers = layers;
    t->gpu_format = format;
    t->gpu_levels = levels;
  }
  t->native = true;
  const bool astc = format >= GPU_FMT_ASTC_FIRST && format <= GPU_FMT_ASTC_LAST;
  uint8_t *raw = r->texture_raw;
  for (uint32_t l = 0; l < layers; l++) {
    if (!mem->read(mem->user, h->address + stride * l, raw, chain)) return false;
    for (uint32_t level = 0; level < levels; level++) {
      Tex_Level_Layout m;
      if (!tex_level_layout(h, level, &m)) return false;
      const uint32_t row_bytes = m.cols * element;
      if (!m.block_linear) {
        for (uint32_t y = 0; y < m.rows; y++) memcpy(r->staging + (size_t)y * row_bytes, raw + (size_t)y * m.pitch, row_bytes);
        if (astc) astc_clear_zero_blocks(r->staging, (uint64_t)m.rows * row_bytes);
        gpu_write_level_rows(r, t->gpu_id, level, l, bw, bh, m.cols, 0, m.rows, row_bytes, r->staging);
        continue;
      }
      /* One GOB block row (2^bh GOBs of 8 rows) at a time. */
      const uint32_t band_rows = BLOCK_LINEAR_GOB_HEIGHT << m.block_height_log2;
      const uint64_t band_bytes = block_linear_size(m.row_bytes, band_rows, m.block_height_log2);
      for (uint32_t y = 0; y < m.rows; y += band_rows) {
        const uint32_t n = m.rows - y < band_rows ? m.rows - y : band_rows;
        if ((uint64_t)n * row_bytes > RASTER_MAX_SURFACE_BYTES) {
          log_limit(LOG_LIMIT_TEXTURE, "compressed texture %ux%u format 0x%02x at %llx is not sampled: a row of its blocks is over %zu MiB",
                    h->width, h->height, h->format, (unsigned long long)h->address, RASTER_MAX_SURFACE_BYTES >> 20);
          return false;
        }
        block_linear_to_pitch_wide(raw + m.offset + band_bytes * (y / band_rows), r->staging, row_bytes, row_bytes, m.row_bytes, n,
                                   m.block_height_log2, 0);
        if (astc) astc_clear_zero_blocks(r->staging, (uint64_t)n * row_bytes);
        gpu_write_level_rows(r, t->gpu_id, level, l, bw, bh, m.cols, y, n, row_bytes, r->staging);
      }
    }
  }
  r->gpu_stats.texture_uploads++;
  return true;
}

#define HALF_TEXEL_BYTES 8u
#define HALF_CHANNEL_BYTES 2u
#define UNORM16_MAX 65535.0f
#define SNORM16_MAX 32767.0f
#define NORM16_BITS 16u
/* The 16-bit normalized format of a colour target the GPU keeps as RGBA16F
 * (R16_UNORM and kin, gpu_color_format), NULL for any other. */
static const Color_Format *norm16_kept_as_half(const Raster3d_Gpu_Surface *s) {
  if (s->depth || s->gpu_format != GPU_FMT_RGBA16_FLOAT) return NULL;
  bool direct = false;
  (void)gpu_color_format(s->format, &direct);
  const Color_Format *f = direct ? NULL : color_format(s->format);
  if (!f || (f->kind != KIND_UNORM && f->kind != KIND_SNORM)) return NULL;
  for (uint32_t c = 0; c < f->count; c++)
    if (f->bits[c] != NORM16_BITS) return NULL;
  return f;
}

/* The half float nearest to `v` in [-1, 1] (float_to_half cuts): a value
 * half_texels_to_norm16 made from a half comes back as that half. */
static uint16_t nearest_half(float v) {
  const uint32_t h = float_to_half(v);
  return (uint16_t)(fabsf(half_to_float(h + 1u) - v) < fabsf(half_to_float(h) - v) ? h + 1u : h);
}

/* `count` guest texels in `f` at the start of `pixels`, to RGBA16F in
 * place (last texel first: they only grow). Channels the format lacks
 * read 0, alpha 1. */
static void norm16_texels_to_half(uint8_t *pixels, uint64_t count, const Color_Format *f) {
  const uint16_t one = (uint16_t)float_to_half(1.0f);
  for (uint64_t i = count; i-- > 0u;) {
    uint16_t texel[4] = {0, 0, 0, one};
    for (uint32_t c = 0; c < f->count; c++) {
      if (f->channel[c] == CH_PAD) continue;
      uint16_t q;
      memcpy(&q, pixels + i * f->bytes + c * sizeof(q), sizeof(q));
      const float v = f->kind == KIND_UNORM ? (float)q / UNORM16_MAX : fmaxf((float)(int16_t)q / SNORM16_MAX, -1.0f);
      texel[f->channel[c]] = nearest_half(v);
    }
    memcpy(pixels + i * HALF_TEXEL_BYTES, texel, sizeof(texel));
  }
}

/* Whether a colour surface's guest bytes can be given to its GPU texture:
 * as they are, or (`*norm16` set) as half floats. Breath of the Wild's
 * terrain height atlas is R16_UNORM and drawn a tile at a time: created
 * over bytes a save state restored and not filled from them, every tile
 * not drawn again lay at height 0, and a camp hung in the air. */
static bool gpu_surface_uploads(const Raster3d_Gpu_Surface *s, const Color_Format **norm16) {
  bool direct = false;
  (void)gpu_color_format(s->format, &direct);
  *norm16 = norm16_kept_as_half(s);
  return direct || *norm16;
}

/* `rows` rows of guest texels in `pixels` to a layer of the GPU texture, from row y0. */
static void gpu_surface_write_texels(Raster3d *r, const Raster3d_Gpu_Surface *s, const Color_Format *norm16, uint8_t *pixels,
                                     uint32_t y0, uint32_t rows, uint32_t layer) {
  uint32_t row = s->width * s->bytes_per_pixel;
  if (format_has_pad_byte(s->format)) /* the pad byte: alpha 1 */
    for (uint64_t i = 3; i < (uint64_t)row * rows; i += 4u) pixels[i] = 0xffu;
  if (norm16) {
    norm16_texels_to_half(pixels, (uint64_t)s->width * rows, norm16);
    row = s->width * HALF_TEXEL_BYTES;
  }
  gpu_write_rows_at(r, s->id, s->width, y0, rows, layer, row, pixels);
  r->gpu_stats.surface_upload_bytes += (uint64_t)row * rows;
}

/* A live surface's GPU bytes (its texels; RASTER_GPU_SURFACE_BUDGET). */
static uint64_t gpu_surface_size(const Raster3d_Gpu_Surface *s) {
  return (uint64_t)s->width * s->height * s->bytes_per_pixel;
}

/* The guest bytes of a row of blocks (a 3D target's slice: with the block
 * depth's other slices between them), and its lines. */
static uint64_t gpu_surface_block_row(const Raster3d_Gpu_Surface *s, uint32_t *lines) {
  const uint64_t gobs_x = ((uint64_t)s->width * s->bytes_per_pixel + BLOCK_LINEAR_GOB_WIDTH - 1u) / BLOCK_LINEAR_GOB_WIDTH;
  *lines = BLOCK_LINEAR_GOB_HEIGHT << s->block_height_log2;
  return (gobs_x * BLOCK_LINEAR_GOB_WIDTH * *lines) << s->block_depth_log2;
}

/* Rows [y0, y1) of guest memory into a layer of the GPU texture, as many at
 * a time as the staging buffers hold; y0 begins a row of blocks. */
static void gpu_surface_upload_rows(Raster3d *r, const Raster3d_Gpu_Surface *s, const Gpu_Memory *mem, const Color_Format *norm16,
                                    uint32_t y0, uint32_t y1, uint32_t layer) {
  const uint32_t row = s->width * s->bytes_per_pixel;
  const uint32_t texel = norm16 && s->bytes_per_pixel < HALF_TEXEL_BYTES ? HALF_TEXEL_BYTES : s->bytes_per_pixel;
  uint8_t *pixels = r->gpu_rows;
  uint32_t lines = 1;
  const uint64_t block_row = s->block_linear ? gpu_surface_block_row(s, &lines) : 0u;
  uint64_t band = s->height;
  if (gpu_surface_size(s) / s->bytes_per_pixel * texel > RASTER_MAX_GPU_TARGET_BYTES ||
      (s->block_linear && s->guest_bytes > RASTER_MAX_GPU_TARGET_BYTES)) {
    band = RASTER_MAX_GPU_TARGET_BYTES / ((uint64_t)s->width * texel);
    if (s->block_linear) {
      const uint64_t staged = RASTER_MAX_GPU_TARGET_BYTES / block_row * lines;
      band = (band < staged ? band : staged) / lines * lines;
    }
  }
  if (!band) {
    log_limit(LOG_LIMIT_TARGET_UPLOAD, "target %ux%u format 0x%x at %llx starts without its guest bytes", s->width, s->height,
              s->format, (unsigned long long)s->address);
    return;
  }
  for (uint32_t n; y0 < y1; y0 += n) {
    n = y1 - y0 < band ? y1 - y0 : (uint32_t)band;
    if (s->block_linear) {
      const uint64_t start = y0 / lines * block_row, whole = (uint64_t)((n + lines - 1u) / lines) * block_row;
      if (start >= s->guest_bytes) return;
      const uint64_t bytes = whole < s->guest_bytes - start ? whole : s->guest_bytes - start;
      if (!mem->read(mem->user, s->address + start, r->staging, bytes)) continue;
      block_linear_to_pitch_d(r->staging, pixels, row, row, n, s->block_height_log2, s->block_depth_log2);
    } else {
      for (uint32_t y = 0; y < n; y++)
        if (!mem->read(mem->user, s->address + (uint64_t)(y0 + y) * s->pitch, pixels + (uint64_t)y * row, row))
          memset(pixels + (uint64_t)y * row, 0, row);
    }
    gpu_surface_write_texels(r, s, norm16, pixels, y0, n, layer);
  }
}

/* Uploads the guest contents of `s` (formats gpu_surface_uploads takes)
 * into a layer of its GPU texture. */
static void gpu_surface_upload_layer(Raster3d *r, const Raster3d_Gpu_Surface *s, const Gpu_Memory *mem, uint32_t layer) {
  const Color_Format *norm16;
  if (s->depth || !gpu_surface_uploads(s, &norm16)) return;
  gpu_surface_upload_rows(r, s, mem, norm16, 0, s->height, layer);
}

static void gpu_surface_upload(Raster3d *r, Raster3d_Gpu_Surface *s, const Gpu_Memory *mem) {
  if (s->depth) return;
  s->written = s->changed = ++r->tick;
  gpu_surface_upload_layer(r, s, mem, 0);
}

/* Re-uploads the rows of a surface that hold guest bytes [lo, hi) (from
 * its address): whole block rows for block-linear surfaces. */
static void gpu_surface_upload_range(Raster3d *r, Raster3d_Gpu_Surface *s, const Gpu_Memory *mem, uint64_t lo, uint64_t hi) {
  const Color_Format *norm16;
  if (s->depth) return;
  s->written = s->changed = ++r->tick;
  if (hi <= lo || !gpu_surface_uploads(s, &norm16)) return;
  uint64_t y0, y1;
  if (s->block_linear) {
    uint32_t lines;
    const uint64_t block_row = gpu_surface_block_row(s, &lines);
    y0 = lo / block_row * lines;
    y1 = (hi + block_row - 1u) / block_row * lines;
  } else {
    y0 = lo / s->pitch;
    y1 = (hi + s->pitch - 1u) / s->pitch;
  }
  if (y1 > s->height) y1 = s->height;
  if (y0 < y1) gpu_surface_upload_rows(r, s, mem, norm16, (uint32_t)y0, (uint32_t)y1, 0);
}

/* Whether guest memory has every texel of `s`: read back since it was last
 * drawn, or written whole over it. */
static bool gpu_surface_guest_holds(const Raster3d_Gpu_Surface *s) {
  return s->read_back == s->written || (s->stale && !s->stale_lo && s->stale_hi >= s->guest_bytes);
}

/* Before the GPU reads a target's texels: the guest bytes written over
 * them since (a CPU or copy-engine write, a loaded save state) first. */
static void gpu_surface_refresh(Raster3d *r, Raster3d_Gpu_Surface *s, const Gpu_Memory *mem) {
  if (!s->stale) return;
  const bool held = gpu_surface_guest_holds(s);
  gpu_surface_upload_range(r, s, mem, s->stale_lo, s->stale_hi);
  if (held) s->read_back = s->written; /* and still does */
  s->stale = false;
}

/* Save states: a surface's texels exist only on the GPU while it is
 * current (guest memory never sees GPU drawing). A depth target only in
 * Z16, whose GPU texels (depth16unorm) are the guest's bytes. */
static int64_t g_readback_all = -1; /* VOLAND_READBACK_ALL (raster3d_draw) */
static bool g_readback_all_due;
static bool gpu_surface_writes_back(const Raster3d_Gpu_Surface *s) {
  bool direct = false;
  if (!s->in_use || s->stale || !s->cpu_address) return false;
  if (s->depth) direct = s->gpu_format == GPU_FMT_DEPTH16 || (g_readback_all > 0 && s->gpu_format == GPU_FMT_DEPTH32F);
  else (void)gpu_color_format(s->format, &direct);
  return direct && (uint64_t)s->width * s->height * s->bytes_per_pixel <= RASTER_MAX_GPU_TARGET_BYTES;
}

/* Save states: a 16-bit normalized colour target the GPU keeps as RGBA16F
 * (R16_UNORM and kin have no exact WebGPU twin) is read back as half
 * floats and converted to the guest's channels. Breath of the Wild draws
 * its terrain heightmaps into R16_UNORM targets once, as terrain streams
 * in; a state without them loaded to a white screen (the sun shafts found
 * no terrain above the Shrine of Resurrection). The GPU texels hold 11
 * bits of each 16-bit value, so a loaded state keeps that precision. */
static const Color_Format *writes_back_from_half(const Raster3d_Gpu_Surface *s) {
  if (!s->in_use || s->stale || !s->cpu_address) return NULL;
  const Color_Format *f = norm16_kept_as_half(s);
  if (!f) return NULL;
  /* The converted texels go through the readback buffer. */
  const uint64_t bytes = (uint64_t)s->width * s->height * f->bytes;
  return bytes <= RASTER_READBACK_BYTES ? f : NULL;
}

/* `pixels` RGBA16F texels into `out` in format `f` (16-bit normalized). */
static void half_texels_to_norm16(const uint8_t *pixels, uint64_t count, const Color_Format *f, uint8_t *out) {
  for (uint64_t i = 0; i < count; i++) {
    for (uint32_t c = 0; c < f->count; c++) {
      float v = 0.0f;
      if (f->channel[c] != CH_PAD) {
        uint16_t h;
        memcpy(&h, pixels + i * HALF_TEXEL_BYTES + f->channel[c] * HALF_CHANNEL_BYTES, sizeof(h));
        v = half_to_float(h);
        if (v != v) v = 0.0f; /* NaN */
      }
      uint16_t q;
      if (f->kind == KIND_UNORM) q = (uint16_t)lrintf((v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f) * UNORM16_MAX);
      else q = (uint16_t)(int16_t)lrintf((v > -1.0f ? (v < 1.0f ? v : 1.0f) : -1.0f) * SNORM16_MAX);
      memcpy(out + i * f->bytes + c * sizeof(q), &q, sizeof(q));
    }
  }
}

/* A save state cannot keep `s`'s GPU-only texels: logged, so a state
 * that loads wrong points at the target it left out. One too large is
 * Voland's own limit, and a warning. */
#define WRITEBACK_SKIP_LOG_MAX 24u
static void log_writeback_skip(const Raster3d_Gpu_Surface *s, uint32_t *logged) {
  if (!s->in_use || s->stale || !s->cpu_address || *logged >= WRITEBACK_SKIP_LOG_MAX) return;
  (*logged)++;
  if ((uint64_t)s->width * s->height * s->bytes_per_pixel > RASTER_MAX_GPU_TARGET_BYTES || norm16_kept_as_half(s)) {
    log_limit(LOG_LIMIT_SAVE_STATE, "a save state leaves out %s target %ux%u format 0x%x at %llx: too large",
              s->depth ? "depth" : "colour", s->width, s->height, s->format, (unsigned long long)s->address);
    return;
  }
  log_info("[gpu] save state leaves out %s target 0x%llx %ux%u format 0x%x (GPU format %u), not stored byte for byte",
           s->depth ? "depth" : "colour", (unsigned long long)s->cpu_address, s->width, s->height, s->format, s->gpu_format);
}

/* Writeback order: least recently drawn first, by slot on a tie. */
static const Raster3d *g_writeback_order_of;
static int writeback_order(const void *a, const void *b) {
  const Raster3d_Gpu_Surface *x = &g_writeback_order_of->gpu_surfaces[*(const uint32_t *)a];
  const Raster3d_Gpu_Surface *y = &g_writeback_order_of->gpu_surfaces[*(const uint32_t *)b];
  if (x->written != y->written) return x->written < y->written ? -1 : 1;
  return *(const uint32_t *)a < *(const uint32_t *)b ? -1 : 1;
}

uint32_t raster3d_writeback_list(const Raster3d *r, Raster3d_Writeback *out, uint32_t max) {
  static uint32_t slots[RASTER_GPU_SURFACES]; /* the CPU thread's, with the GPU thread drained */
  uint32_t count = 0, logged = 0;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) {
    if (!gpu_surface_writes_back(&r->gpu_surfaces[i]) && !writes_back_from_half(&r->gpu_surfaces[i])) {
      log_writeback_skip(&r->gpu_surfaces[i], &logged);
      continue;
    }
    slots[count++] = i;
  }
  /* By last drawn: of two surfaces over the same bytes, the newer one's
   * texels are written last. Past `max`, the most recently drawn are
   * kept (a list cut at the table's first slots held Super Mario
   * Odyssey's long-dead boot targets, and left out the environment
   * probes it lights the world with: a state loaded in a fresh page
   * drew a black world). */
  g_writeback_order_of = r;
  qsort(slots, count, sizeof(slots[0]), writeback_order);
  const uint32_t first = count > max ? count - max : 0u;
  if (first) log_warn("[gpu] save state: %u of %u GPU surfaces left out (list of %u)", first, count, max);
  for (uint32_t i = first; i < count; i++) {
    const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[slots[i]];
    /* A converted one is read back as the GPU keeps it (raster3d_writeback converts). */
    const uint32_t bpp = gpu_surface_writes_back(s) ? s->bytes_per_pixel : HALF_TEXEL_BYTES;
    out[i - first] = (Raster3d_Writeback){s->id, s->width, s->height, bpp};
  }
  return count - first;
}

/* Texels (rows of width * bytes_per_pixel, top first) into `s`'s guest
 * memory, laid out as the guest reads it. */
static bool write_surface_texels(Raster3d *r, const Gpu_Memory *mem, const Raster3d_Gpu_Surface *s,
                                 const uint8_t *pixels, uint64_t bytes) {
  const uint32_t row = s->width * s->bytes_per_pixel;
  if (bytes != (uint64_t)row * s->height) return false;
  if (!s->block_linear) {
    for (uint32_t y = 0; y < s->height; y++)
      if (!mem->write(mem->user, s->address + (uint64_t)y * s->pitch, pixels + (uint64_t)y * row, row)) return false;
    return true;
  }
  /* The guest's own bytes first: block padding past the image keeps them. */
  if (s->guest_bytes > RASTER_MAX_GPU_TARGET_BYTES || !mem->read(mem->user, s->address, r->staging, s->guest_bytes))
    return false;
  pitch_to_block_linear_d(pixels, row, r->staging, row, s->height, s->block_height_log2, s->block_depth_log2);
  return mem->write(mem->user, s->address, r->staging, s->guest_bytes);
}

bool raster3d_writeback(Raster3d *r, const Gpu_Memory *mem, uint32_t id, const uint8_t *pixels, uint64_t bytes) {
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) {
    const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    if (s->id != id) continue;
    if (gpu_surface_writes_back(s)) return write_surface_texels(r, mem, s, pixels, bytes);
    const Color_Format *f = writes_back_from_half(s);
    const uint64_t count = (uint64_t)s->width * s->height;
    if (!f || bytes != count * HALF_TEXEL_BYTES) return false;
    uint8_t *converted = r->readback + GPU_READBACK_PIXELS;
    half_texels_to_norm16(pixels, count, f, converted);
    return write_surface_texels(r, mem, s, converted, count * f->bytes);
  }
  return false;
}

/* Targets over one range read back by one call. Where targets alias (a
 * title reusing transient memory within a frame) they are read back in the
 * order they were drawn, so the guest bytes end as the last one left them:
 * Tears of the Kingdom puts a 384x376 Z16 target over its 736x720 Z16
 * heightfield. */
#define READBACK_MAX_SURFACES 256u /* a volume's slices, all of them (COMPUTE_IMAGE_MAX_LAYERS) */
/* Kinds of target a copy's read-back had to leave stale, logged once each. */
#define READBACK_SKIP_LOG_LIMIT 16u

/* Logs (once per kind) a target drawn since its last readback that a copy
 * reads but the readback cannot cover: the copy then reads the stale bytes
 * guest memory holds. */
static void log_readback_skip(const Raster3d_Gpu_Surface *s, uint64_t address, uint64_t bytes, const char *why) {
  static uint64_t logged[READBACK_SKIP_LOG_LIMIT];
  static uint32_t kinds;
  const uint64_t kind = ((uint64_t)(uint8_t)why[0] << 56) | ((uint64_t)s->format << 40) | ((uint64_t)s->depth << 39) |
                        ((uint64_t)s->width << 20) | s->height;
  for (uint32_t k = 0; k < kinds; k++)
    if (logged[k] == kind) return;
  if (kinds >= READBACK_SKIP_LOG_LIMIT) return;
  logged[kinds++] = kind;
  log_info("[gpu] readback: a copy of %llx+%llx reads %s target %ux%u format 0x%x at %llx, left stale: %s",
           (unsigned long long)address, (unsigned long long)bytes, s->depth ? "depth" : "colour", s->width, s->height,
           s->format, (unsigned long long)s->address, why);
}

/* What the CPU or a copy reads there is what guest memory held before the target was drawn. */
static void log_readback_size(const Raster3d_Gpu_Surface *s) {
  log_limit(LOG_LIMIT_READBACK, "%s target %ux%u format 0x%x%s at %llx is not read back: its guest bytes stay old",
            s->depth ? "depth" : "colour", s->width, s->height, s->format, s->block_linear ? "" : " in rows",
            (unsigned long long)s->address);
}

/* The targets over [address, address + bytes) drawn since guest memory last
 * had their texels, oldest drawn first; returns how many. */
static uint32_t read_back_list(const Raster3d *r, uint64_t address, uint64_t bytes, uint32_t order[READBACK_MAX_SURFACES]) {
  uint32_t count = 0;
  for (uint32_t i = 0; i < r->gpu_surface_end; i++) {
    if (r->gpu_surface_span[i][0] >= address + bytes || address >= r->gpu_surface_span[i][1]) continue;
    const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    if (!s->in_use || s->read_back == s->written) continue;
    if (!gpu_surface_writes_back(s)) {
      if (s->stale || !s->cpu_address) continue;
      if (gpu_surface_size(s) > RASTER_MAX_GPU_TARGET_BYTES) log_readback_size(s);
      else log_readback_skip(s, address, bytes, "format not written back");
      continue;
    }
    if (count == READBACK_MAX_SURFACES) {
      log_limit(LOG_LIMIT_READBACK_COUNT, "a copy of %llx+%llx lies over more than %u drawn targets: the others keep their old bytes",
                (unsigned long long)address, (unsigned long long)bytes, READBACK_MAX_SURFACES);
      break;
    }
    uint32_t k = count++;
    for (; k > 0u && (int32_t)(r->gpu_surfaces[order[k - 1u]].written - s->written) > 0; k--) order[k] = order[k - 1u]; /* ticks wrap */
    order[k] = i;
  }
  return count;
}

/* One target's texels into guest memory, waited for (only a GPU worker that
 * is gone leaves the copy with what guest memory holds); [address, address +
 * bytes) is what the copy asked for (the log). */
static void surface_read_back(Raster3d *r, const Gpu_Memory *mem, Raster3d_Gpu_Surface *s, uint64_t address, uint64_t bytes) {
  const uint64_t texel_bytes = (uint64_t)s->width * s->height * s->bytes_per_pixel;
  if (texel_bytes > RASTER_MAX_GPU_TARGET_BYTES || (s->block_linear && s->guest_bytes > RASTER_MAX_GPU_TARGET_BYTES)) {
    log_readback_size(s);
    return;
  }
  /* A large one through the upload's buffer, idle while this waits. */
  uint8_t *answer = texel_bytes > RASTER_READBACK_BYTES ? r->gpu_rows : r->readback;
  const Gpu_Rec_Readback rec = {s->id, s->width, s->height, s->bytes_per_pixel,
                                (uint64_t)(uintptr_t)answer, ++r->readback_sequence, 0u};
  const uint32_t pending = 0u;
  memcpy(answer, &pending, sizeof(pending));
  gpu_stream_write(r->gpu, GPU_REC_READBACK, &rec, sizeof(rec));
  uint32_t status = 0;
  if (gpu_stream_wait_readback(r->gpu, rec.sequence)) memcpy(&status, answer, sizeof(status));
  if (status != GPU_READBACK_OK ||
      !write_surface_texels(r, mem, s, answer + GPU_READBACK_PIXELS, texel_bytes)) {
    log_readback_skip(s, address, bytes, status != GPU_READBACK_OK ? "read back failed" : "guest write failed");
    r->gpu_stats.readback_failures++;
    return;
  }
  s->read_back = s->written;
  s->guest_epoch = r->texture_epoch + 1u;
  r->gpu_stats.readbacks++;
  r->gpu_stats.readback_bytes += texel_bytes;
}

void raster3d_gpu_read_back(Raster3d *r, const Gpu_Memory *mem, uint64_t address, uint64_t bytes) {
  if (!r || !r->gpu || !bytes) return;
  stream_out_elsewhere(r, mem, address, bytes, false, "a copy or a texture");
  if (!gpu_stream_consumer_has(r->gpu, GPU_CONSUMER_READBACK)) return;
  uint32_t order[READBACK_MAX_SURFACES];
  const uint32_t count = read_back_list(r, address, bytes, order);
  for (uint32_t n = 0; n < count; n++) surface_read_back(r, mem, &r->gpu_surfaces[order[n]], address, bytes);
}

/* ---- small targets written back ----
 *
 * On the Switch the CPU reads a render target where it lies; here it
 * exists only on the GPU. Titles reduce a frame to a few texels and read
 * those: Breath of the Wild draws every actor's pointer as four 16-bit
 * channels, shrinks that buffer to one texel, and its Magnesis and Stasis
 * take the object under the reticle from it - with zeros there neither
 * rune ever grabbed anything. So every colour target of at most
 * SMALL_TARGET_BYTES is copied into guest memory before the next fence
 * the guest can see is released (raster3d_fence).
 *
 * The answers are a queue, oldest first, several per target: the same game
 * reads its water table (tint and depth scales of each kind of water) out
 * of a texture one texel a frame through one such target, and an answer
 * left out or late shifted the table - the plateau's ponds were white.
 * A target in plain rows (pitch linear) is laid out for the CPU to read.
 * The game checks no fence for the table's texels, it counts frames, so
 * vi.c keeps the GPU within a frame of a title with such targets and
 * waits for the frame's answers to have landed (wait_for_last_frame,
 * raster3d_linear_landed). The GPU thread itself lands them a frame late
 * like the tiled ones: waiting at their own fence put 6.5 ms on the
 * critical path of Hateno village's frames (VOLAND_LINEAR_AT_FENCE=1
 * brings it back). Tiled ones
 * are mostly the last levels of a mip chain or of a bloom, which no CPU
 * reads; waiting for Super Mario Odyssey's, about a hundred beside two in
 * rows, cost it 15% of its frame rate, so they are waited for once
 * SMALL_TARGET_LAG frames old (VOLAND_SMALL_LAG). A frame was too little:
 * the GPU worker sends the copies with the rest of its stream, so an
 * answer comes about a frame and the GPU's time later, and Mario Kart 8
 * Deluxe, which draws about a hundred 16x16 probe faces a frame, kept its
 * GPU thread 70% waiting for them (34.5 fps; 41 at three frames). The
 * answers land oldest first, so while one in plain rows waits behind
 * them, each is waited for a frame old (SMALL_LINEAR_LAG), as vi.c counts
 * on for those.
 *
 * Guest bytes that changed since the target was bound are someone else's
 * by then, and keep what they hold. VOLAND_SMALL_READBACK=0 turns it off. */
#define SMALL_TARGET_LAG 3u /* frames, tiled targets */
#define SMALL_LINEAR_LAG 1u /* frames, every one while a pitch-linear one is asked for */
#define SMALL_TARGET_LOG_LIMIT 24u
_Static_assert(SMALL_TARGET_STRIDE % 64u == 0u, "small target slots are cache-line aligned");
_Static_assert(ROWS_TARGET_STRIDE % 64u == 0u, "and those of larger targets in rows");
_Static_assert(COMPUTE_TARGET_STRIDE % 64u == 0u, "and those of targets CPU compute samples");
_Static_assert((RASTER_COMPUTE_READBACKS & (RASTER_COMPUTE_READBACKS - 1u)) == 0u, "theirs too");
_Static_assert((RASTER_ROWS_READBACKS & (RASTER_ROWS_READBACKS - 1u)) == 0u, "their ring wraps by its mask");
_Static_assert((RASTER_SMALL_READBACKS & (RASTER_SMALL_READBACKS - 1u)) == 0u, "the answers' ring wraps by its mask");

static int32_t g_small_readback = -1; /* VOLAND_SMALL_READBACK */
static uint32_t g_small_lag;          /* VOLAND_SMALL_LAG */
static bool g_linear_at_fence;        /* VOLAND_LINEAR_AT_FENCE */

static bool small_targets_on(const Raster3d *r) {
  if (g_small_readback < 0) {
    const char *v = getenv("VOLAND_SMALL_READBACK");
    const char *lag = getenv("VOLAND_SMALL_LAG");
    g_small_lag = lag ? (uint32_t)strtoul(lag, NULL, 0) : SMALL_TARGET_LAG;
    g_linear_at_fence = getenv("VOLAND_LINEAR_AT_FENCE") && getenv("VOLAND_LINEAR_AT_FENCE")[0] == '1';
    g_small_readback = v && v[0] == '0' ? 0 : 1;
  }
  return g_small_readback && r->gpu && gpu_stream_consumer_has(r->gpu, GPU_CONSUMER_READBACK_LATER);
}

/* The bytes per texel `s` is read back with, 0 when it is not a small
 * target that can be; `*norm16`: they convert to this format after. */
static uint32_t small_target_bpp(const Raster3d_Gpu_Surface *s, const Color_Format **norm16) {
  *norm16 = NULL;
  if (!s->in_use || s->depth || s->height > SMALL_TARGET_MAX_HEIGHT || s->guest_bytes > SMALL_TARGET_GUEST_BYTES ||
      (uint64_t)s->width * s->height > SMALL_TARGET_BYTES)
    return 0;
  uint32_t bpp = 0;
  if (gpu_surface_writes_back(s)) bpp = s->bytes_per_pixel;
  else if ((*norm16 = writes_back_from_half(s)) != NULL) bpp = HALF_TEXEL_BYTES;
  return (uint64_t)s->width * s->height * bpp <= SMALL_TARGET_BYTES ? bpp : 0u;
}

static bool small_target_hash(Raster3d *r, const Raster3d_Gpu_Surface *s, const Gpu_Memory *mem, uint64_t *hash) {
  if (!mem->read(mem->user, s->address, r->staging, s->guest_bytes)) return false;
  *hash = bytes_content_hash(r->staging, s->guest_bytes);
  return true;
}

/* `s` is bound to be written. */
static void small_target_bound(Raster3d *r, Raster3d_Gpu_Surface *s, const Gpu_Memory *mem) {
  if (!s->block_linear) r->rows_due = true; /* rows_targets_send picks */
  const Color_Format *norm16;
  if (!small_targets_on(r) || !small_target_bpp(s, &norm16)) return;
  if (!small_target_hash(r, s, mem, &s->guest_hash)) s->small_sent = s->written; /* unreadable: never asked for */
  r->small_due = true;
}

static uint8_t *small_answer(const Raster3d *r, uint32_t n) {
  return r->small_texels + (size_t)(n % RASTER_SMALL_READBACKS) * SMALL_TARGET_STRIDE;
}

/* Asks for every small target drawn since it was last asked for. */
static void small_targets_send(Raster3d *r, const Gpu_Memory *mem) {
  static uint32_t logged;
  r->small_due = false;
  if (!small_targets_on(r)) return;
  bool asked = false;
  for (uint32_t i = 0; i < r->gpu_surface_end; i++) {
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    const Color_Format *norm16;
    if (s->small_sent == s->written) continue;
    const uint32_t bpp = small_target_bpp(s, &norm16);
    if (!bpp) continue;
    if (r->small_tail - r->small_head == RASTER_SMALL_READBACKS) { /* the rest next time */
      r->small_due = true;
      break;
    }
    s->small_sent = s->written;
    uint64_t hash = 0;
    if (!small_target_hash(r, s, mem, &hash) || hash != s->guest_hash) {
      r->gpu_stats.small_dropped++;
      continue;
    }
    uint8_t *dest = small_answer(r, r->small_tail);
    const Gpu_Rec_Readback rec = {s->id, s->width, s->height, bpp, (uint64_t)(uintptr_t)dest, ++r->readback_sequence,
                                  GPU_READBACK_LATER};
    memset(dest, 0, GPU_READBACK_PIXELS);
    gpu_stream_write(r->gpu, GPU_REC_READBACK, &rec, sizeof(rec));
    r->small[r->small_tail % RASTER_SMALL_READBACKS] =
        (Raster3d_Small_Readback){i, s->id, s->written, rec.sequence, r->texture_epoch, hash, !s->block_linear, 1u};
    r->small_tail++;
    if (!s->block_linear) {
      r->small_linear++;
      __atomic_store_n(&r->linear_asked, r->linear_asked + 1u, __ATOMIC_RELAXED);
    }
    r->gpu_stats.small_asked++;
    asked = true;
    if (logged < SMALL_TARGET_LOG_LIMIT) {
      logged++;
      log_debug("[gpu] small target %ux%u format 0x%x at %llx: written back each time it is drawn", s->width, s->height,
                s->format, (unsigned long long)s->address);
    }
  }
  if (asked) gpu_stream_publish(r->gpu);
}

/* An answer arrived (or was given up): its texels go to guest memory. */
static bool small_target_land(Raster3d *r, const Gpu_Memory *mem, const Raster3d_Small_Readback *b, const uint8_t *answer) {
  Raster3d_Gpu_Surface *s = &r->gpu_surfaces[b->surface];
  const Color_Format *norm16;
  const uint32_t bpp = s->id == b->id ? small_target_bpp(s, &norm16) : 0u;
  uint64_t hash = 0;
  if (!bpp || !small_target_hash(r, s, mem, &hash) || hash != b->guest_hash) return false;
  const uint64_t count = (uint64_t)s->width * s->height;
  const uint8_t *texels = answer + GPU_READBACK_PIXELS;
  if (norm16) {
    half_texels_to_norm16(texels, count, norm16, r->readback + GPU_READBACK_PIXELS);
    texels = r->readback + GPU_READBACK_PIXELS;
  }
  if (!write_surface_texels(r, mem, s, texels, count * s->bytes_per_pixel)) return false;
  s->read_back = b->written;
  /* Bound or asked for again meanwhile over the same bytes: these are ours. */
  if (!small_target_hash(r, s, mem, &hash)) return true;
  if (s->guest_hash == b->guest_hash) s->guest_hash = hash;
  for (uint32_t n = r->small_head + 1u; n != r->small_tail; n++) {
    Raster3d_Small_Readback *later = &r->small[n % RASTER_SMALL_READBACKS];
    if (later->id == b->id && later->guest_hash == b->guest_hash) later->guest_hash = hash;
  }
  return true;
}

/* The status of the answer to `sequence`; 0 when it is not there, after
 * waiting for it (counted in *waited) if `overdue`. */
static int32_t later_answer(Raster3d *r, uint8_t *answer, int32_t sequence, bool overdue, uint64_t *waited) {
  volatile int32_t *status = (volatile int32_t *)(uintptr_t)answer;
  Gpu_Stream_Patience patience = {0};
  for (bool first = true;; first = false) {
    int32_t got = __atomic_load_n(status, __ATOMIC_ACQUIRE), answered = 0;
    memcpy(&answered, answer + GPU_READBACK_SEQUENCE, sizeof(answered));
    if (got && answered != sequence) { /* a late answer to the slot's last user */
      __atomic_store_n(status, 0, __ATOMIC_RELEASE);
      got = 0;
    }
    if (got || !overdue || !gpu_stream_patient(r->gpu, &patience)) return got;
    if (first) {
      gpu_stream_publish(r->gpu);
      (*waited)++;
    }
    timeline_note(TIMELINE_LAND, 1, 0);
    r->gpu->wait(r->gpu->wait_user, status, 0);
    timeline_note(TIMELINE_LAND, 0, 0);
  }
}

/* Writes the answers that are there into guest memory, oldest first. Waits
 * for those asked for SMALL_TARGET_LAG frames ago, SMALL_LINEAR_LAG while
 * a pitch-linear one is among them. */
static void small_targets_land(Raster3d *r, const Gpu_Memory *mem) {
  while (r->small_head != r->small_tail) {
    const Raster3d_Small_Readback b = r->small[r->small_head % RASTER_SMALL_READBACKS];
    uint8_t *answer = small_answer(r, r->small_head);
    const uint32_t lag = r->small_linear ? SMALL_LINEAR_LAG : g_small_lag;
    const bool overdue = (r->small_linear && g_linear_at_fence) || r->texture_epoch - b.epoch >= lag;
    const int32_t got = later_answer(r, answer, b.sequence, overdue, &r->gpu_stats.small_waited);
    if (!got && !overdue) return;
    if (got == (int32_t)GPU_READBACK_OK && small_target_land(r, mem, &b, answer)) r->gpu_stats.small_landed++;
    else r->gpu_stats.small_dropped++;
    if (b.linear) {
      r->small_linear--;
      __atomic_store_n(&r->linear_landed, r->linear_landed + 1u, __ATOMIC_RELEASE);
      __atomic_store_n(&r->small_linear_read, true, __ATOMIC_RELAXED);
    }
    r->small_head++;
  }
}

/* ---- larger targets in plain rows ----
 *
 * The GPU draws fastest into tiled targets; a title lays one out in plain
 * rows for its CPU to read. Breath of the Wild keeps the map it plants
 * grass from that way (16-bit, up to 256x256), over SMALL_TARGET_BYTES:
 * without the texels its CPU found no grass anywhere, and whole fields
 * were bare after a normal start. Each up to ROWS_TARGET_BYTES is asked
 * for at the fence of the submission that drew it, and its answer waited
 * for only ROWS_TARGET_LAG frames later: waiting at the fence for Super
 * Mario Odyssey's, 60 a second, kept its GPU thread 93-94% busy in an A/B
 * where it was 69-81% without; this way there is no difference.
 * Guest bytes that changed since are someone else's and stay.
 * VOLAND_ROWS_READBACK=0 turns it off, VOLAND_ROWS_LAG=0 waits at once. */
static int32_t g_rows_readback = -1; /* VOLAND_ROWS_READBACK */
static uint32_t g_rows_lag;          /* VOLAND_ROWS_LAG */

static bool rows_targets_on(const Raster3d *r) {
  if (g_rows_readback < 0) {
    const char *v = getenv("VOLAND_ROWS_READBACK");
    const char *lag = getenv("VOLAND_ROWS_LAG");
    g_rows_lag = lag ? (uint32_t)strtoul(lag, NULL, 0) : ROWS_TARGET_LAG;
    g_rows_readback = v && v[0] == '0' ? 0 : 1;
  }
  return g_rows_readback && r->gpu && gpu_stream_consumer_has(r->gpu, GPU_CONSUMER_READBACK_LATER);
}

static uint64_t rows_target_texel_bytes(const Raster3d_Gpu_Surface *s) {
  return (uint64_t)s->width * s->height * s->bytes_per_pixel;
}

static bool rows_target(const Raster3d_Gpu_Surface *s) {
  if (!s->in_use || s->depth || s->block_linear || rows_target_texel_bytes(s) <= SMALL_TARGET_BYTES) return false;
  if (s->guest_bytes > ROWS_TARGET_BYTES || rows_target_texel_bytes(s) > ROWS_TARGET_BYTES) {
    if (!s->stale && s->cpu_address) log_readback_size(s); /* a copy of it still waits for it (surface_read_back) */
    return false;
  }
  return gpu_surface_writes_back(s);
}

static uint32_t rows_target_slots(const Raster3d_Gpu_Surface *s) {
  return (uint32_t)((GPU_READBACK_PIXELS + rows_target_texel_bytes(s) + ROWS_TARGET_STRIDE - 1u) / ROWS_TARGET_STRIDE);
}

static uint8_t *rows_answer(const Raster3d *r, uint32_t n) {
  return r->rows_texels + (size_t)(n % RASTER_ROWS_READBACKS) * ROWS_TARGET_STRIDE;
}

static void rows_targets_send(Raster3d *r, const Gpu_Memory *mem) {
  r->rows_due = false;
  if (!rows_targets_on(r)) return;
  bool asked = false;
  for (uint32_t i = 0; i < r->gpu_surface_end; i++) {
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    if (s->small_sent == s->written || s->read_back == s->written || !rows_target(s)) continue;
    /* Its slots lie side by side: those left at the ring's end are skipped. */
    const uint32_t slots = rows_target_slots(s), left = RASTER_ROWS_READBACKS - r->rows_tail % RASTER_ROWS_READBACKS;
    const uint32_t skipped = left < slots ? left : 0u;
    if (r->rows_tail - r->rows_head + skipped + slots > RASTER_ROWS_READBACKS) { /* the rest next time */
      r->rows_due = true;
      break;
    }
    s->small_sent = s->written;
    uint64_t hash = 0;
    if (!small_target_hash(r, s, mem, &hash)) continue;
    const bool every_frame = s->rows_epoch && r->texture_epoch + 1u - s->rows_epoch <= 1u;
    const bool wait = rows_target_texel_bytes(s) > ROWS_WAIT_BYTES && !every_frame;
    s->rows_epoch = r->texture_epoch + 1u;
    for (uint32_t k = 0; k < skipped; k++) r->rows[r->rows_tail++ % RASTER_ROWS_READBACKS] = (Raster3d_Small_Readback){0};
    uint8_t *dest = rows_answer(r, r->rows_tail);
    const Gpu_Rec_Readback rec = {s->id, s->width, s->height, s->bytes_per_pixel, (uint64_t)(uintptr_t)dest,
                                  ++r->readback_sequence, GPU_READBACK_LATER};
    memset(dest, 0, GPU_READBACK_PIXELS);
    gpu_stream_write(r->gpu, GPU_REC_READBACK, &rec, sizeof(rec));
    r->rows[r->rows_tail++ % RASTER_ROWS_READBACKS] =
        (Raster3d_Small_Readback){i, s->id, s->written, rec.sequence, r->texture_epoch, hash, wait, slots};
    for (uint32_t k = 1; k < slots; k++) r->rows[r->rows_tail++ % RASTER_ROWS_READBACKS] = (Raster3d_Small_Readback){0};
    asked = true;
  }
  if (asked) gpu_stream_publish(r->gpu);
}

static bool rows_target_land(Raster3d *r, const Gpu_Memory *mem, const Raster3d_Small_Readback *b, const uint8_t *answer) {
  Raster3d_Gpu_Surface *s = &r->gpu_surfaces[b->surface];
  uint64_t hash = 0;
  if (s->id != b->id || !rows_target(s) || !small_target_hash(r, s, mem, &hash) || hash != b->guest_hash) return false;
  if (!write_surface_texels(r, mem, s, answer + GPU_READBACK_PIXELS, rows_target_texel_bytes(s))) return false;
  s->read_back = b->written;
  if (!small_target_hash(r, s, mem, &hash)) return true;
  for (uint32_t n = r->rows_head + 1u; n != r->rows_tail; n++) { /* asked for again meanwhile: these bytes are ours */
    Raster3d_Small_Readback *later = &r->rows[n % RASTER_ROWS_READBACKS];
    if (later->id == b->id && later->guest_hash == b->guest_hash) later->guest_hash = hash;
  }
  return true;
}

static void rows_targets_land(Raster3d *r, const Gpu_Memory *mem) {
  /* Up to the last one waited for at its fence, all are (they land in order). */
  uint32_t wait_through = r->rows_head;
  for (uint32_t n = r->rows_head; n != r->rows_tail; n++)
    if (r->rows[n % RASTER_ROWS_READBACKS].linear) wait_through = n + 1u;
  while (r->rows_head != r->rows_tail) {
    const Raster3d_Small_Readback b = r->rows[r->rows_head % RASTER_ROWS_READBACKS];
    if (!b.slots) { /* skipped at the ring's end */
      r->rows_head++;
      continue;
    }
    uint8_t *answer = rows_answer(r, r->rows_head);
    const bool overdue = (int32_t)(wait_through - r->rows_head) > 0 || r->texture_epoch - b.epoch >= g_rows_lag;
    const int32_t got = later_answer(r, answer, b.sequence, overdue, &r->gpu_stats.rows_waited);
    if (!got && !overdue) return;
    if (got == (int32_t)GPU_READBACK_OK && rows_target_land(r, mem, &b, answer)) r->gpu_stats.rows_read++;
    else r->gpu_stats.rows_dropped++;
    r->rows_head += b.slots;
  }
}

/* ---- targets CPU compute samples ----
 *
 * A compute program that runs on the CPU samples guest memory, so a target
 * it reads is read back first. Reading it back where the stream stands
 * waits for the GPU to finish everything before it: Breath of the Wild's
 * particles collide with the ground's heights (three 384x360 R16 layers,
 * drawn every frame), and that wait was ~17 ms of each ~76 ms frame on an
 * M1. Such a program reads the target every frame, so its texels are asked
 * for without waiting, and the program samples those of the frame before
 * (COMPUTE_TARGET_LAG) meanwhile. A target guest memory never had, or
 * holds an older frame of, is waited for as before.
 * VOLAND_COMPUTE_LAG=0 always waits. */
static int32_t g_compute_lag = -1; /* VOLAND_COMPUTE_LAG */

static bool compute_lag_on(const Raster3d *r) {
  if (g_compute_lag < 0) {
    const char *v = getenv("VOLAND_COMPUTE_LAG");
    g_compute_lag = v ? (int32_t)(strtoul(v, NULL, 0) & INT32_MAX) : (int32_t)COMPUTE_TARGET_LAG;
  }
  return g_compute_lag > 0 && gpu_stream_consumer_has(r->gpu, GPU_CONSUMER_READBACK_LATER);
}

static uint8_t *compute_answer(const Raster3d *r, uint32_t n) {
  return r->compute_texels + (size_t)(n % RASTER_COMPUTE_READBACKS) * COMPUTE_TARGET_STRIDE;
}

/* Whether guest memory is still as it was: samples of a large target, all
 * of a small one. */
static bool compute_target_hash(const Raster3d_Gpu_Surface *s, const Gpu_Memory *mem, uint64_t *hash) {
  return guest_sample_hash(mem, s->address, s->guest_bytes, hash) || guest_hash(mem, s->address, s->guest_bytes, hash);
}

/* An answer arrived: its texels go to guest memory, unless the guest wrote
 * there since they were asked for or newer ones are there. */
static bool compute_target_land(Raster3d *r, const Gpu_Memory *mem, const Raster3d_Small_Readback *b, const uint8_t *answer) {
  Raster3d_Gpu_Surface *s = &r->gpu_surfaces[b->surface];
  uint64_t hash = 0;
  if (!b->id || s->id != b->id || !s->in_use || (s->guest_epoch && (int32_t)(b->written - s->read_back) <= 0) ||
      !compute_target_hash(s, mem, &hash) || hash != b->guest_hash)
    return false;
  /* The later ones over these bytes still find them as they were asked for. */
  bool ours[RASTER_COMPUTE_READBACKS] = {false};
  for (uint32_t n = r->compute_head + 1u; n != r->compute_tail; n++) {
    const Raster3d_Small_Readback *later = &r->compute[n % RASTER_COMPUTE_READBACKS];
    const Raster3d_Gpu_Surface *o = &r->gpu_surfaces[later->surface];
    ours[n % RASTER_COMPUTE_READBACKS] = later->id && o->id == later->id && o->address < s->address + s->guest_bytes &&
                                         s->address < o->address + o->guest_bytes && compute_target_hash(o, mem, &hash) &&
                                         hash == later->guest_hash;
  }
  if (!write_surface_texels(r, mem, s, answer + GPU_READBACK_PIXELS, rows_target_texel_bytes(s))) return false;
  s->read_back = b->written;
  s->guest_epoch = b->epoch + 1u;
  textures_invalidate(r, s->address, s->guest_bytes);
  for (uint32_t n = r->compute_head + 1u; n != r->compute_tail; n++) {
    Raster3d_Small_Readback *later = &r->compute[n % RASTER_COMPUTE_READBACKS];
    if (ours[n % RASTER_COMPUTE_READBACKS] && compute_target_hash(&r->gpu_surfaces[later->surface], mem, &hash))
      later->guest_hash = hash;
  }
  return true;
}

/* Whether every target asked for in the oldest one's frame has its answer. */
static bool compute_frame_answered(Raster3d *r) {
  const uint32_t epoch = r->compute[r->compute_head % RASTER_COMPUTE_READBACKS].epoch;
  for (uint32_t n = r->compute_head; n != r->compute_tail; n++) {
    const Raster3d_Small_Readback *b = &r->compute[n % RASTER_COMPUTE_READBACKS];
    if (b->epoch != epoch) break;
    if (!later_answer(r, compute_answer(r, n), b->sequence, false, &r->gpu_stats.compute_waited)) return false;
  }
  return true;
}

/* The answers that are there, oldest first; those asked for
 * VOLAND_COMPUTE_LAG frames ago are waited for. A frame's land together:
 * they may be layers of one texture, or share memory the title reuses
 * within a frame (Tears of the Kingdom), where the last one drawn counts. */
static void compute_targets_land(Raster3d *r, const Gpu_Memory *mem) {
  bool together = false;
  uint32_t epoch = 0;
  while (r->compute_head != r->compute_tail) {
    const Raster3d_Small_Readback b = r->compute[r->compute_head % RASTER_COMPUTE_READBACKS];
    uint8_t *answer = compute_answer(r, r->compute_head);
    const bool overdue = r->texture_epoch - b.epoch >= (uint32_t)g_compute_lag;
    if (!overdue && !(together && b.epoch == epoch)) {
      if (!compute_frame_answered(r)) return;
      together = true;
      epoch = b.epoch;
    }
    const int32_t got = later_answer(r, answer, b.sequence, overdue, &r->gpu_stats.compute_waited);
    if (got == (int32_t)GPU_READBACK_OK && compute_target_land(r, mem, &b, answer)) r->gpu_stats.compute_read++;
    else r->gpu_stats.compute_dropped++;
    r->compute_head++;
  }
}

/* Asks for `s` as it is drawn now; nothing waits. */
static void compute_target_send(Raster3d *r, const Gpu_Memory *mem, uint32_t surface) {
  Raster3d_Gpu_Surface *s = &r->gpu_surfaces[surface];
  uint64_t hash = 0;
  if (r->compute_tail - r->compute_head == RASTER_COMPUTE_READBACKS || !compute_target_hash(s, mem, &hash)) return;
  s->compute_sent = s->written;
  uint8_t *dest = compute_answer(r, r->compute_tail);
  const Gpu_Rec_Readback rec = {s->id, s->width, s->height, s->bytes_per_pixel, (uint64_t)(uintptr_t)dest,
                                ++r->readback_sequence, GPU_READBACK_LATER};
  memset(dest, 0, GPU_READBACK_PIXELS);
  gpu_stream_write(r->gpu, GPU_REC_READBACK, &rec, sizeof(rec));
  r->compute[r->compute_tail % RASTER_COMPUTE_READBACKS] =
      (Raster3d_Small_Readback){surface, s->id, s->written, rec.sequence, r->texture_epoch, hash, false, 1u};
  r->compute_tail++;
}

/* A compute program is about to sample guest memory [address, address +
 * bytes) on the CPU: the targets there reach it first. */
static void compute_read_back(Raster3d *r, const Gpu_Memory *mem, uint64_t address, uint64_t bytes) {
  const bool lag = compute_lag_on(r);
  if (lag && r->compute_head != r->compute_tail) compute_targets_land(r, mem);
  uint32_t order[READBACK_MAX_SURFACES];
  const uint32_t count = read_back_list(r, address, bytes, order);
  if (!count) return;
  bool recent = lag && count <= RASTER_COMPUTE_READBACKS; /* (more are not all sent) */
  for (uint32_t n = 0; n < count && recent; n++) {
    const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[order[n]];
    recent = s->guest_epoch && r->texture_epoch + 1u - s->guest_epoch <= (uint32_t)g_compute_lag &&
             rows_target_texel_bytes(s) <= COMPUTE_TARGET_BYTES;
  }
  if (recent) {
    const uint32_t tail = r->compute_tail;
    for (uint32_t n = 0; n < count; n++)
      if (r->gpu_surfaces[order[n]].compute_sent != r->gpu_surfaces[order[n]].written) compute_target_send(r, mem, order[n]);
    if (r->compute_tail != tail) gpu_stream_publish(r->gpu);
    return;
  }
  read_back_now(r, mem, address, bytes);
}

/* The targets at [address, address + bytes) reach guest memory before this
 * returns. */
static void read_back_now(Raster3d *r, const Gpu_Memory *mem, uint64_t address, uint64_t bytes) {
  /* What was asked for here is older than what is read now. */
  for (uint32_t n = r->compute_head; n != r->compute_tail; n++) {
    Raster3d_Small_Readback *b = &r->compute[n % RASTER_COMPUTE_READBACKS];
    if (r->gpu_surface_span[b->surface][0] < address + bytes && address < r->gpu_surface_span[b->surface][1]) b->id = 0;
  }
  const uint64_t before = r->gpu_stats.readbacks;
  raster3d_gpu_read_back(r, mem, address, bytes);
  if (r->gpu_stats.readbacks != before) textures_invalidate(r, address, bytes);
}

bool raster3d_small_targets_read(const Raster3d *r) {
  return r && __atomic_load_n(&r->small_linear_read, __ATOMIC_RELAXED);
}

bool raster3d_linear_landed(const Raster3d *r, uint32_t asked) {
  if (!r) return true;
  const uint32_t landed = __atomic_load_n(&r->linear_landed, __ATOMIC_ACQUIRE);
  /* A count from before a reset or a state load is past: never wait for it. */
  const uint32_t now = __atomic_load_n(&r->linear_asked, __ATOMIC_RELAXED);
  return (int32_t)(landed - asked) >= 0 || (int32_t)(asked - now) > 0;
}

void raster3d_fence(Raster3d *r, const Gpu_Memory *mem) {
  if (!r || !r->ready || !r->gpu) return;
  if (r->small_due) small_targets_send(r, mem);
  if (r->rows_due) rows_targets_send(r, mem);
  if (r->small_head != r->small_tail) small_targets_land(r, mem);
  if (r->rows_head != r->rows_tail) rows_targets_land(r, mem);
}

#define SURFACE_DROP_LOG_LIMIT 16u /* "table full" warnings (a title cycling targets drops old ones steadily) */

/* The address index over gpu_surfaces (Raster3d.gpu_surface_head). */
#define SURFACE_HASH_MULTIPLIER 0x9E3779B97F4A7C15ull
#define SURFACE_HASH_SHIFT 51u /* 64 - log2(RASTER_GPU_SURFACE_BUCKETS) */
#define SURFACE_ADDRESS_GRAIN 8u /* targets start at least 256 bytes apart */
static uint32_t surface_bucket(uint64_t address) {
  return (uint32_t)(((address >> SURFACE_ADDRESS_GRAIN) * SURFACE_HASH_MULTIPLIER) >> SURFACE_HASH_SHIFT);
}

static void surface_index_add(Raster3d *r, uint32_t slot) {
  const uint32_t b = surface_bucket(r->gpu_surfaces[slot].address);
  r->gpu_surface_next[slot] = r->gpu_surface_head[b];
  r->gpu_surface_head[b] = (uint16_t)(slot + 1u);
}

static void surface_index_remove(Raster3d *r, uint32_t slot) {
  uint16_t *link = &r->gpu_surface_head[surface_bucket(r->gpu_surfaces[slot].address)];
  while (*link && *link != slot + 1u) link = &r->gpu_surface_next[*link - 1u];
  if (*link) *link = r->gpu_surface_next[slot];
}

/* Whether render target `s`, re-described as `d`, covers the same bytes
 * texel for texel in a format whose GPU texels are its guest bytes: the
 * new view then starts from the old one's texels. GPU drawing never writes
 * guest memory, so loading the bytes there instead reads what the CPU last
 * left (Animal Crossing's water buffer shares memory with an rg11b10
 * target; the stale RGBA8 bytes there read as NaN and blacked out the sea). */
static bool surface_same_bytes(const Raster3d_Gpu_Surface *s, const Surface_Desc *d) {
  bool old_direct = false, new_direct = false;
  if (s->depth || d->depth || s->stale) return false;
  (void)gpu_color_format(s->format, &old_direct);
  (void)gpu_color_format(d->format, &new_direct);
  return old_direct && new_direct && s->width == d->width && s->height == d->height &&
         s->bytes_per_pixel == d->bytes_per_pixel && s->block_linear == d->block_linear &&
         (s->block_linear ? s->block_height_log2 == d->block_height_log2 && s->block_depth_log2 == d->block_depth_log2
                          : s->pitch == d->pitch);
}

/* Destroys every texture, render target and gathered texture the
 * consumer holds, before raster3d_gpu_forget drops their ids: forgetting
 * alone left them all in the GPU worker at each recording mark (Tears of
 * the Kingdom's textures went from ~800 MB to 3.9 GB over six). */
static void gpu_destroy_all(Raster3d *r) {
  for (uint32_t i = 0; i < r->texture_slots; i++) gpu_destroy(r, r->textures[i].gpu_id);
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) gpu_destroy(r, r->gpu_surfaces[i].id);
  for (uint32_t i = 0; i < RASTER_GPU_GATHERS; i++) gpu_destroy(r, r->gpu_gathers[i].id);
}

/* The consumer holds nothing of this renderer's any more, and the renderer
 * knows of nothing there: draws create what they need again. */
static void gpu_drop_everything(Raster3d *r) {
  gpu_mirror_reset(r->gpu);
  gpu_destroy_all(r);
  raster3d_gpu_forget(r);
  vpool_reset();
  cbuf_held_reset();
  r->gpu_pool_used = GPU_POOL_WORDS;
}

/* Drops surface `slot` (its GPU texture too). */
static void gpu_surface_drop(Raster3d *r, uint32_t slot) {
  Raster3d_Gpu_Surface *s = &r->gpu_surfaces[slot];
  r->gpu_stats.surface_drops++;
  gpu_destroy(r, s->id);
  surface_index_remove(r, slot);
  r->gpu_surface_bytes -= gpu_surface_size(s);
  memset(s, 0, sizeof(*s));
}

/* Before a surface of `bytes` is made: while the live ones would pass
 * RASTER_GPU_SURFACE_BUDGET, the least recently used one idle for at least
 * RASTER_GPU_SURFACE_IDLE_FRAMES goes (none idle that long: over budget it
 * is - a frame's own targets are never dropped). */
#define SURFACE_EVICT_LOG_LIMIT 4u
static void gpu_surface_budget(Raster3d *r, uint64_t bytes) {
  static uint32_t logged;
  while (r->gpu_surface_bytes + bytes > r->gpu_surface_budget) {
    int32_t oldest = -1;
    for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) {
      const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
      if (!s->in_use || r->texture_epoch - s->last_frame < RASTER_GPU_SURFACE_IDLE_FRAMES) continue;
      if (oldest < 0 || s->last_used < r->gpu_surfaces[oldest].last_used) oldest = (int32_t)i;
    }
    if (oldest < 0) return;
    if (logged++ < SURFACE_EVICT_LOG_LIMIT)
      log_info("[gpu] render targets over %llu MB: dropping idle %ux%u @%llx", (unsigned long long)(r->gpu_surface_budget >> 20),
               r->gpu_surfaces[oldest].width, r->gpu_surfaces[oldest].height, (unsigned long long)r->gpu_surfaces[oldest].address);
    if (!gpu_surface_guest_holds(&r->gpu_surfaces[oldest]))
      log_limit(LOG_LIMIT_TARGET_BUDGET, "idle targets go once they pass %llu MB: what was drawn into %ux%u format 0x%x at %llx is lost",
                (unsigned long long)(r->gpu_surface_budget >> 20), r->gpu_surfaces[oldest].width, r->gpu_surfaces[oldest].height,
                r->gpu_surfaces[oldest].format, (unsigned long long)r->gpu_surfaces[oldest].address);
    gpu_surface_drop(r, (uint32_t)oldest);
  }
}

/* The GPU surface for a render target, created on first use. `load`:
 * its current guest contents matter (not about to be fully overwritten). */
static Raster3d_Gpu_Surface *gpu_surface_get(Raster3d *r, const Surface_Desc *d, const Gpu_Memory *mem, bool load) {
  r->tick++;
  uint32_t carried = 0; /* a re-described view whose texels the new one takes */
  /* No textures_invalidate: GPU drawing never changes guest memory, so a
   * texture over a render target's bytes hashes the same before and after
   * (one that is the target samples it through gpu_surface_at). Forcing
   * a whole re-hash per bound target cost SSBU ~1.5 GB hashed per frame. */
  Raster3d_Gpu_Surface *victim = NULL;
  /* This very description first: a re-described view below must not be
   * taken (and freed) when the target itself is here too - its texture
   * was then never destroyed, and Super Mario Odyssey, which has both at
   * one address, leaked a 640x720 target a frame (gigabytes in minutes). */
  for (uint32_t at = r->gpu_surface_head[surface_bucket(d->address)]; at;) {
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[at - 1u];
    at = r->gpu_surface_next[at - 1u];
    if (s->in_use && s->address == d->address && s->width == d->width && s->height == d->height &&
        s->format == d->format && s->depth == d->depth) {
      s->last_used = s->written = s->bound = r->tick;
      if (!s->depth) s->changed = r->tick; /* a depth target: by those that write it */
      s->last_frame = r->texture_epoch;
      if (s->stale && load) gpu_surface_upload_range(r, s, mem, s->stale_lo, s->stale_hi);
      s->stale = false;
      small_target_bound(r, s, mem);
      return s;
    }
  }
  for (uint32_t at = r->gpu_surface_head[surface_bucket(d->address)]; at;) {
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[at - 1u];
    const uint32_t slot = at - 1u;
    at = r->gpu_surface_next[slot];
    if (!s->in_use || s->address != d->address) continue;
    /* Another description of the same bytes (format view): its texels
     * carry over. A different layout at the same address is memory the
     * game reuses within a frame (Super Mario Odyssey: three targets at
     * one address, a downsample chain at another) - kept, so each target
     * lives on instead of being rebuilt and re-uploaded every frame. */
    if (!load || carried || !surface_same_bytes(s, d)) continue;
    carried = s->id;
    surface_index_remove(r, slot);
    r->gpu_surface_bytes -= gpu_surface_size(s);
    s->in_use = false;
  }
  gpu_surface_budget(r, (uint64_t)d->width * d->height * d->bytes_per_pixel);
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) {
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    if (!s->in_use) {
      victim = s;
      break;
    }
    if (!victim || s->last_used < victim->last_used) victim = s;
  }
  const uint32_t victim_slot = (uint32_t)(victim - r->gpu_surfaces);
  if (victim->in_use) {
    static uint32_t dropped;
    if (dropped++ < SURFACE_DROP_LOG_LIMIT)
      log_warn("[gpu] GPU surface table full: dropping %ux%u @%llx (least recently used)", victim->width, victim->height,
               (unsigned long long)victim->address);
    gpu_surface_drop(r, victim_slot);
  }
  memset(victim, 0, sizeof(*victim));
  victim->in_use = true;
  victim->id = gpu_new_id(r);
  victim->address = d->address;
  surface_index_add(r, victim_slot);
  victim->cpu_address = d->address;
  if (mem->translate && !mem->translate(mem->user, d->address, &victim->cpu_address)) victim->cpu_address = 0;
  victim->width = d->width;
  victim->height = d->height;
  victim->format = d->format;
  victim->depth = d->depth;
  victim->bytes_per_pixel = d->bytes_per_pixel;
  victim->block_linear = d->block_linear;
  victim->block_height_log2 = d->block_height_log2;
  victim->block_depth_log2 = d->block_depth_log2;
  victim->pitch = d->pitch;
  victim->guest_bytes = surface_guest_bytes(d);
  r->gpu_surface_span[victim_slot][0] = victim->address;
  r->gpu_surface_span[victim_slot][1] = victim->address + victim->guest_bytes;
  if (victim_slot >= r->gpu_surface_end) r->gpu_surface_end = victim_slot + 1u;
  victim->last_used = victim->written = victim->changed = victim->bound = r->tick;
  victim->last_frame = r->texture_epoch;
  r->gpu_surface_bytes += gpu_surface_size(victim);
  bool direct = false;
  victim->gpu_format = d->depth ? gpu_zeta_format(d->format) : gpu_color_format(d->format, &direct);
  gpu_create(r, victim->id, victim->gpu_format, d->width, d->height, 1, GPU_USAGE_SAMPLED | GPU_USAGE_RENDER, 1);
  r->gpu_stats.surfaces++;
  log_debug("[gpu] GPU surface %u: %ux%u fmt 0x%02x%s @%llx", victim->id, d->width, d->height, d->format,
            d->depth ? " (zeta)" : "", (unsigned long long)d->address);
  if (carried) {
    const uint32_t ids[2] = {carried, victim->id};
    gpu_stream_write(r->gpu, GPU_REC_TEXTURE_REINTERPRET, ids, sizeof(ids));
    gpu_destroy(r, carried);
    r->gpu_stats.surface_carries++;
  } else if (load) {
    gpu_surface_upload(r, victim, mem);
  }
  small_target_bound(r, victim, mem);
  return victim;
}

/* A texture read from guest memory that overlaps a GPU-only render
 * target without naming it (another base, width or view): the guest's
 * bytes there are stale, so the draw samples what was there before the
 * target was drawn. Logged (a few lines) - each such shape is a missing
 * surface view. */
#define PARTIAL_SURFACE_LOG_LIMIT 32u
#define PARTIAL_SURFACE_CHECKED_SLOTS 1024u
#define PARTIAL_SURFACE_ADDRESS_SHIFT 8u /* textures start at 256-byte (and coarser) boundaries */
#define PARTIAL_SURFACE_SCAN_LIMIT 8192u
static void gpu_note_partial_surface(Raster3d *r, const Tex_Header *h) {
  static uint64_t seen[PARTIAL_SURFACE_LOG_LIMIT]; /* one line per shape pair */
  static uint32_t logged, scans;
  if (logged >= PARTIAL_SURFACE_LOG_LIMIT || scans >= PARTIAL_SURFACE_SCAN_LIMIT) return;
  /* Each texture address once (diagnostics): the surface scan per bind was
   * a tenth of Super Mario Odyssey's GPU thread. A scene with more texture
   * addresses than slots (its Sand Kingdom) evicts them in turn, so the
   * scans are counted too. */
  static uint64_t checked[PARTIAL_SURFACE_CHECKED_SLOTS];
  uint64_t *slot = &checked[(h->address >> PARTIAL_SURFACE_ADDRESS_SHIFT) % PARTIAL_SURFACE_CHECKED_SLOTS];
  if (*slot == h->address) return;
  *slot = h->address;
  scans++;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) {
    const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    if (!s->in_use || h->address < s->address || h->address >= s->address + s->guest_bytes) continue;
    const uint64_t shape = ((uint64_t)h->width << 48) ^ ((uint64_t)h->height << 32) ^ ((uint64_t)h->format << 24) ^
                           ((uint64_t)s->width << 12) ^ s->height ^ ((uint64_t)s->format << 40) ^ (h->address - s->address);
    for (uint32_t k = 0; k < logged; k++)
      if (seen[k] == shape) return;
    seen[logged++] = shape;
    log_warn("[gpu] texture %ux%u fmt 0x%02x type %u levels %u @%llx samples inside target %ux%u fmt 0x%02x @%llx (+0x%llx)",
             h->width, h->height, h->format, (unsigned)h->type, h->levels, (unsigned long long)h->address, s->width, s->height,
             s->format, (unsigned long long)s->address, (unsigned long long)(h->address - s->address));
    return;
  }
}

#define GOB_WIDTH_BYTES 64u
/* A render target `s` holds a texture `width` wide at its base: the same
 * width, or the width the guest rounded up to whole GOBs when it bound
 * the target (NVN declares small and odd-sized targets padded; the
 * texture keeps the true width). */
static bool surface_width_matches(const Raster3d_Gpu_Surface *s, uint32_t width) {
  if (!width || s->width == width) return true;
  if (!s->block_linear || !s->bytes_per_pixel || width > s->width) return false;
  const uint32_t per_gob = GOB_WIDTH_BYTES / s->bytes_per_pixel;
  return per_gob && (width + per_gob - 1u) / per_gob * per_gob == s->width;
}

static Raster3d_Gpu_Surface *gpu_surface_at(Raster3d *r, uint64_t address, uint32_t width);
static Raster3d_Gpu_Surface *gpu_image_target(Raster3d *r, const Tex_Header *h, uint64_t address);
static Raster3d_Gpu_Surface *gpu_level_surface(Raster3d *r, const Tex_Header *h, uint64_t address, const Tex_Level_Layout *l);
static void gpu_create(Raster3d *r, uint32_t id, uint32_t format, uint32_t width, uint32_t height, uint32_t layers,
                       uint32_t usage, uint32_t levels);
static void gpu_destroy(Raster3d *r, uint32_t id);
static uint32_t gpu_new_id(Raster3d *r);

/* A block-linear 3D texture whose slices are GPU render targets: a guest
 * that renders a volume (MK8DX's colour-grading LUT) binds each slice as
 * its own target, slice k at base + k GOB columns of one block (512 bytes
 * << block height) when the volume fits one block deep. A cube map whose
 * faces and mip levels are targets: Super Mario Odyssey renders its
 * environment probes one face and one level at a time, and samples them
 * at a level its roughness picks. A 2D array whose layers are targets:
 * TOTK's deferred lighting draws diffuse and specular light as two of one
 * pass's targets and samples them as the two layers of one array (the
 * first alone made layer 1 a copy of layer 0, and caves washed out in
 * torch light). Those surfaces are copied into the
 * layers (and levels) of one GPU texture, which the draw samples (3D
 * textures are layered, WGSL_TEXP_3D blends slices; cube faces are layers
 * too). A 2D texture's mip chain drawn level by level (a downsample or
 * bloom pyramid sampled at a level the shader names) is gathered the same
 * way, as far as its levels are targets; alone, its first target served
 * every level. A source is copied again only once it changed; a level's all
 * when one of them was re-created. Each source is refreshed first where guest memory was written
 * over it, and a layer that is no target is filled from guest memory:
 * Breath of the Wild keeps its terrain heights as layers drawn once, and
 * with only the first refreshed, a save state loaded far from where the
 * session was drew the old place's ground.
 * 0: not such a texture (the first surface alone serves it). */
#define GOB_BYTES 512u
#define CUBE_FACES GPU_CUBE_FACES
#define GATHER_MAX_LEVELS RASTER_GPU_GATHER_LEVELS
#define FNV64_PRIME 1099511628211ull
/* A volume whose first slice no draw wrote: its second slice's target, the
 * template gpu_gather builds the volume from (the first then comes from
 * guest memory). Pokemon Scarlet keeps blue level k of its grading volume
 * in slice k + 1 (its vertex program writes the layer plus one, its pixel
 * program reads the layer less one, its composite samples a slice on);
 * slice 0 is never drawn, and with no target there the composite sampled
 * the volume from guest memory, all zeros, and cutscenes were black. */
static Raster3d_Gpu_Surface *gpu_volume_slice(Raster3d *r, const Tex_Header *h) {
  if (h->type != TEX_TYPE_3D || h->depth < 2u || h->layout != TEX_LAYOUT_BLOCK_LINEAR || !h->block_depth_log2) return NULL;
  return gpu_image_target(r, h, h->address + ((uint64_t)GOB_BYTES << h->block_height_log2));
}

/* Where slice `k` of a block-linear 3D texture begins: slices past the
 * block's depth lie a whole slab - the level's blocks that deep - further on. */
static uint64_t gpu_slice_offset(const Tex_Header *h, uint32_t texel_bytes, uint32_t k) {
  uint32_t row_bytes = tex_guest_row_bytes(h);
  if (!row_bytes) row_bytes = h->width * texel_bytes;
  const uint64_t slab = block_linear_size(row_bytes, h->height, h->block_height_log2) << h->block_depth_log2;
  return (uint64_t)(k >> h->block_depth_log2) * slab +
         (uint64_t)(k & ((1u << h->block_depth_log2) - 1u)) * ((uint64_t)GOB_BYTES << h->block_height_log2);
}

static bool gpu_draw_changes(const Raster3d_Gpu_Surface *s);
static uint32_t gpu_draw_start(void);

static uint32_t level_extent(uint32_t size, uint32_t level) { return size >> level ? size >> level : 1u; }

/* The texels level `v` (`l`) of a gathered texture `width` by `height` at
 * level 0 takes from the target `s`. Its levels halve the size of level 0's
 * target, padding and all: 40 texels at level 1 of a texture 65 wide in an
 * 80 wide target, whose own level 1 target is 32 wide and holds the guest's
 * whole level. So a colour target gives what both have; a depth one is as
 * large as the level or gives nothing (depth copies are whole). */
static bool gpu_level_size(const Raster3d_Gpu_Surface *s, uint32_t width, uint32_t height, uint32_t v, const Tex_Level_Layout *l,
                           int32_t size[2]) {
  const uint32_t w = level_extent(width, v), h = level_extent(height, v);
  if (!v || s->depth) {
    if (s->width != w || s->height != h) return false;
  } else if (s->width < l->width || s->height < l->height) {
    return false;
  }
  size[0] = (int32_t)(s->width < w ? s->width : w);
  size[1] = (int32_t)(s->height < h ? s->height : h);
  return true;
}

/* Whether level `v` (`l`) at `address` is a target gpu_gather can copy
 * into a texture as large as `first`: its format, and its size. */
#define LEVEL_CUT_LOG_LIMIT 4u
static bool gpu_level_target(Raster3d *r, const Tex_Header *h, const Raster3d_Gpu_Surface *first, uint64_t address, uint32_t v,
                             const Tex_Level_Layout *l) {
  const Raster3d_Gpu_Surface *s = gpu_level_surface(r, h, address, l);
  int32_t size[2];
  if (!s || s->gpu_format != first->gpu_format) return false;
  if (gpu_level_size(s, first->width, first->height, v, l, size)) return true;
  static uint32_t logged;
  if (logged++ < LEVEL_CUT_LOG_LIMIT)
    log_warn("[gpu] the %ux%u target @%llx is level %u (%ux%u) of the %ux%u target @%llx, but not its size: levels end before it",
             s->width, s->height, (unsigned long long)address, v, l->width, l->height, first->width, first->height,
             (unsigned long long)first->address);
  return false;
}

/* The slot a gathered texture new to its address takes: a free one, else
 * the one sampled longest ago - never one the current draw samples, and
 * not the next in turn: a layer whose target was evicted has its texels in
 * its gathered texture only. */
static uint32_t gpu_gather_victim(const Raster3d *r) {
  uint32_t victim = 0, oldest = 0;
  for (uint32_t i = 0; i < RASTER_GPU_GATHERS; i++) {
    if (!r->gpu_gathers[i].id) return i;
    const uint32_t age = r->draw_serial - r->gpu_gathers[i].draw; /* wraps */
    if (age <= oldest) continue;
    oldest = age;
    victim = i;
  }
  return victim;
}

/* `levels_out`: the view's levels; `deeper`: the texture has more. */
static uint32_t gpu_gather(Raster3d *r, const Tex_Header *h, const Raster3d_Gpu_Surface *first, const Gpu_Memory *mem,
                           uint32_t *levels_out, bool *deeper) {
  if (h->layout != TEX_LAYOUT_BLOCK_LINEAR) return 0;
  uint32_t layers = 0, levels = 1;
  uint64_t layer_stride = 0, slab = 0;
  uint32_t slab_log2 = 32u; /* layers per slab: a 3D texture's block depth (none: one slab) */
  uint32_t level_limit = h->levels < GATHER_MAX_LEVELS ? h->levels : GATHER_MAX_LEVELS;
  while (level_limit > 1u && !((h->width | h->height) >> (level_limit - 1u))) level_limit--;
  if (h->type == TEX_TYPE_3D && h->depth >= 2u) {
    layers = h->depth;
    layer_stride = (uint64_t)GOB_BYTES << h->block_height_log2;
    /* Deeper than one block (Super Mario Odyssey's 32-deep lighting
     * volumes, 16 to a block): slices past the block's depth lie a whole
     * slab - the level's blocks that deep - further on. */
    uint32_t element = 0, bw = 0, bh = 0;
    slab_log2 = h->block_depth_log2;
    if (h->depth > (1u << slab_log2)) {
      if (!tex_format_info(h->format, &element, &bw, &bh) || bw != 1u || bh != 1u) return 0;
      slab = block_linear_size(tex_guest_row_bytes(h), h->height, h->block_height_log2) << slab_log2;
    }
  } else if (h->type == TEX_TYPE_CUBE && tex_layer_count(h) == CUBE_FACES) {
    layers = CUBE_FACES;
    layer_stride = tex_layer_stride(h);
    if (!layer_stride || !gpu_image_target(r, h, h->address + layer_stride)) return 0; /* not drawn face by face */
    Tex_Level_Layout l;
    while (levels < h->levels && levels < GATHER_MAX_LEVELS && tex_level_layout(h, levels, &l) &&
           gpu_level_surface(r, h, h->address + l.offset, &l))
      levels++;
  } else if ((h->type == TEX_TYPE_2D_ARRAY || h->type == TEX_TYPE_CUBE_ARRAY) && tex_layer_count(h) >= 2u) {
    layers = tex_layer_count(h);
    layer_stride = tex_layer_stride(h);
    if (!layer_stride || !gpu_image_target(r, h, h->address + layer_stride)) return 0; /* not drawn layer by layer */
    Tex_Level_Layout l;
    for (bool all = h->type == TEX_TYPE_2D_ARRAY; all && levels < level_limit && tex_level_layout(h, levels, &l);) {
      for (uint32_t k = 0; k < layers && all; k++)
        all = gpu_level_target(r, h, first, h->address + k * layer_stride + l.offset, levels, &l);
      if (all) levels++;
    }
  } else if (h->type == TEX_TYPE_2D && h->levels > 1u && first->address == h->address &&
             first->gpu_format != GPU_FMT_DEPTH24_STENCIL8 && first->gpu_format != GPU_FMT_DEPTH32F_STENCIL8) {
    /* Not beside the first level drawn to: it is sampled as it is. */
    Tex_Level_Layout l;
    while (levels < level_limit && tex_level_layout(h, levels, &l) &&
           gpu_level_target(r, h, first, h->address + l.offset, levels, &l))
      levels++;
    if (levels == 1u || gpu_draw_changes(first)) return 0;
    layers = 1;
  } else {
    return 0;
  }
  /* Each level's place, once (not per layer: every draw sampling a cube
   * map comes here). */
  Tex_Level_Layout level_at[GATHER_MAX_LEVELS];
  memset(level_at, 0, sizeof(level_at)); /* level 0 is the header's own */
  bool level_ok[GATHER_MAX_LEVELS] = {true};
  for (uint32_t v = 1; v < levels; v++) level_ok[v] = tex_level_layout(h, v, &level_at[v]);
#define GATHER_LAYER_AT(k) \
  (slab_log2 < 32u ? ((uint64_t)(k) >> slab_log2) * slab + ((uint64_t)(k) & ((1u << slab_log2) - 1u)) * layer_stride \
                   : (uint64_t)(k) * layer_stride)
  /* The sources: when one of a level last changed, which surfaces they are
   * now, and whether the draw changes one. */
  uint32_t changed[GATHER_MAX_LEVELS] = {0};
  bool own = false, skipped = false;
  uint64_t sources[GATHER_MAX_LEVELS] = {0};
  for (uint32_t k = 0; k < layers; k++)
    for (uint32_t v = 0; v < levels; v++) {
      if (!level_ok[v]) continue;
      const Tex_Level_Layout l = level_at[v];
      Raster3d_Gpu_Surface *s = v ? gpu_level_surface(r, h, h->address + GATHER_LAYER_AT(k) + l.offset, &l)
                                  : gpu_image_target(r, h, h->address + GATHER_LAYER_AT(k));
      if (!s) continue;
      sources[v] = sources[v] * FNV64_PRIME + s->id; /* an order-dependent mix */
      gpu_surface_refresh(r, s, mem);
      if (!changed[v] || (int32_t)(s->changed - changed[v]) > 0) changed[v] = s->changed; /* ticks wrap */
      if (!gpu_draw_changes(s)) continue;
      if (h->type == TEX_TYPE_2D) skipped = true; /* a level drawn from the others: not sampled by this draw */
      else own = true;
    }
  /* Its slot: one texture serves the views of a chain, with the levels of
   * the deepest, so views of several depths in a frame do not make each
   * other's again, and a pyramid built through a view of the whole chain
   * (a level more is a target at each draw) leaves no shallower texture
   * behind. It is made again to grow - not one this draw samples already.
   * Another shape's slot at the address goes when this frame has not
   * sampled it. */
  uint32_t slot = RASTER_GPU_GATHERS, shallow = RASTER_GPU_GATHERS, idle = RASTER_GPU_GATHERS;
  bool found = false;
  for (uint32_t i = 0; i < RASTER_GPU_GATHERS && !found; i++) {
    const __typeof__(r->gpu_gathers[0]) *c = &r->gpu_gathers[i];
    if (!c->id || c->address != h->address) continue;
    if (c->width == first->width && c->height == first->height && c->layers == layers && c->gpu_format == first->gpu_format) {
      found = c->levels >= levels;
      if (found) slot = i;
      else if (c->draw != r->draw_serial) shallow = i;
    } else if (c->epoch != r->texture_epoch && idle == RASTER_GPU_GATHERS) {
      idle = i;
    }
  }
  if (!found) slot = shallow < RASTER_GPU_GATHERS ? shallow : idle < RASTER_GPU_GATHERS ? idle : gpu_gather_victim(r);
  __typeof__(r->gpu_gathers[0]) *g = &r->gpu_gathers[slot];
  g->own = own || (found && g->own && g->draw == r->draw_serial); /* two views of it in one draw */
  g->epoch = r->texture_epoch;
  g->draw = r->draw_serial;
  *levels_out = levels;
  *deeper = found && g->levels > levels;
  bool stale = !found;
  if (!found) {
    if (g->id) gpu_destroy(r, g->id);
    g->id = gpu_new_id(r);
    g->address = h->address;
    g->width = first->width;
    g->height = first->height;
    g->layers = layers;
    g->levels = levels;
    g->gpu_format = first->gpu_format;
    memset(g->gathered, 0, sizeof(g->gathered));
    memset(g->sources, 0, sizeof(g->sources));
    gpu_create(r, g->id, g->gpu_format, g->width, g->height, g->layers, GPU_USAGE_SAMPLED | GPU_USAGE_RENDER, levels);
  }
  for (uint32_t v = 0; v < levels && !stale; v++)
    stale = (int32_t)(g->gathered[v] - changed[v]) < 0 || g->sources[v] != sources[v];
  if (!stale) return g->id;
  /* A new texture, or a save state was loaded: the layers that are no
   * target hold guest bytes. Not later - a layer whose target was evicted
   * since has its texels only here. */
  const bool fill = g->sources[0] == 0;
  for (uint32_t k = 0; k < layers; k++)
    for (uint32_t v = 0; v < levels; v++) {
      if (!level_ok[v]) continue;
      const Tex_Level_Layout l = level_at[v];
      const Raster3d_Gpu_Surface *s = v ? gpu_level_surface(r, h, h->address + GATHER_LAYER_AT(k) + l.offset, &l)
                                  : gpu_image_target(r, h, h->address + GATHER_LAYER_AT(k));
      if (!s && !v && fill) {
        Raster3d_Gpu_Surface layer = *first;
        layer.id = g->id;
        layer.address = h->address + GATHER_LAYER_AT(k);
        gpu_surface_upload_layer(r, &layer, mem, k);
      }
      int32_t size[2];
      if (!s || s->gpu_format != g->gpu_format || !gpu_level_size(s, g->width, g->height, v, &l, size)) continue;
      if (g->sources[v] == sources[v] && (int32_t)(g->gathered[v] - s->changed) >= 0) continue;
      if (skipped && gpu_draw_changes(s)) continue;
      Gpu_Rec_Copy c;
      memset(&c, 0, sizeof(c));
      c.src_id = s->id;
      c.dst_id = g->id;
      c.src_rect[2] = c.dst_rect[2] = size[0];
      c.src_rect[3] = c.dst_rect[3] = size[1];
      c.dst_layer = k;
      c.dst_level = v;
      gpu_stream_write(r->gpu, GPU_REC_COPY, &c, sizeof(c));
    }
  /* What the draw itself changes, it changes after these copies. */
  for (uint32_t v = 0; v < levels; v++) {
    g->gathered[v] = own || skipped ? gpu_draw_start() : r->tick;
    g->sources[v] = sources[v];
  }
  return g->id;
}
#undef GATHER_LAYER_AT

/* A surface found for sampling (or a copy, or a present) is in use too:
 * the table's least-recently-used eviction must not drop a target that is
 * drawn once and then only read. MK8DX renders its colour-grading LUT's
 * slices at the start of a race and gathers them every frame; once they
 * aged out, the re-created LUT read zeros and the world went black. */
static Raster3d_Gpu_Surface *gpu_surface_touch(Raster3d *r, Raster3d_Gpu_Surface *s) {
  s->last_used = ++r->tick;
  s->last_frame = r->texture_epoch;
  return s;
}

/* Of the targets at `address` (several descriptions of reused memory can
 * live there), the one written last. */
static Raster3d_Gpu_Surface *gpu_surface_at(Raster3d *r, uint64_t address, uint32_t width) {
  const uint32_t head = r->gpu_surface_head[surface_bucket(address)];
  Raster3d_Gpu_Surface *best = NULL;
  for (uint32_t at = head; at; at = r->gpu_surface_next[at - 1u]) {
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[at - 1u];
    if (s->in_use && s->address == address && (!width || s->width == width) && (!best || s->written > best->written)) best = s;
  }
  /* A GOB-padded target: of those too the one written last (Breath of the
   * Wild draws its 16x12 and 4x3 exposure levels into 32-wide targets at
   * one address; the first found was last frame's 4x3, so the 8x6 level
   * averaged stale texels - after a state load, garbage: a white screen). */
  for (uint32_t at = best ? 0u : head; at; at = r->gpu_surface_next[at - 1u]) {
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[at - 1u];
    if (s->in_use && s->address == address && surface_width_matches(s, width) && (!best || s->written > best->written)) best = s;
  }
  return best ? gpu_surface_touch(r, best) : NULL;
}
/* The target that holds a texture's texels at `address`, or a level's.
 * One padded to a tile width lies as a target of the same rows does, not
 * as one of its own width; any other as gpu_surface_at finds it. */
static Raster3d_Gpu_Surface *gpu_rows_target(Raster3d *r, const Tex_Header *h, uint64_t address, uint32_t width, uint32_t height,
                                             uint32_t row_bytes) {
  if (!tex_level_padded(h, width, row_bytes)) return gpu_surface_at(r, address, width);
  Raster3d_Gpu_Surface *best = NULL;
  for (uint32_t at = r->gpu_surface_head[surface_bucket(address)]; at; at = r->gpu_surface_next[at - 1u]) {
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[at - 1u];
    if (!s->in_use || s->address != address || !s->block_linear || (best && s->written <= best->written)) continue;
    const uint32_t row = (s->width * s->bytes_per_pixel + GOB_WIDTH_BYTES - 1u) / GOB_WIDTH_BYTES * GOB_WIDTH_BYTES;
    if (tex_padded_as_target(h, width, height, row_bytes, row, s->bytes_per_pixel)) best = s;
  }
  return best ? gpu_surface_touch(r, best) : NULL;
}
static Raster3d_Gpu_Surface *gpu_image_target(Raster3d *r, const Tex_Header *h, uint64_t address) {
  if (!h->tile_width_log2) return gpu_surface_at(r, address, h->width);
  return gpu_rows_target(r, h, address, h->width, h->height, tex_guest_row_bytes(h));
}
static Raster3d_Gpu_Surface *gpu_level_surface(Raster3d *r, const Tex_Header *h, uint64_t address, const Tex_Level_Layout *l) {
  return gpu_rows_target(r, h, address, l->width, l->height, l->row_bytes);
}

/* What was drawn into `s` to guest memory, before a copy writes part of it. */
static void target_keep_drawn(Raster3d *r, Raster3d_Gpu_Surface *s, const Gpu_Memory *mem) {
  gpu_surface_refresh(r, s, mem); /* the rows an earlier copy wrote are the guest's */
  if (gpu_surface_writes_back(s)) surface_read_back(r, mem, s, s->address, s->guest_bytes);
  else log_readback_skip(s, s->address, s->guest_bytes, "format not written back");
}

void raster3d_gpu_read_back_target(Raster3d *r, const Gpu_Memory *mem, uint64_t address, uint32_t width_bytes,
                                   uint32_t block_height_log2, uint32_t block_depth_log2) {
  if (!r || !r->gpu || !gpu_stream_consumer_has(r->gpu, GPU_CONSUMER_READBACK)) return;
  Raster3d_Gpu_Surface *s = gpu_surface_at(r, address, 0);
  if (!s || s->depth || !s->block_linear || s->block_height_log2 != block_height_log2 ||
      s->block_depth_log2 != block_depth_log2 || gpu_surface_guest_holds(s))
    return;
  /* Rows are whole GOBs: a target bound padded has the texture's layout. */
  if ((s->width * s->bytes_per_pixel + BLOCK_LINEAR_GOB_WIDTH - 1u) / BLOCK_LINEAR_GOB_WIDTH !=
      (width_bytes + BLOCK_LINEAR_GOB_WIDTH - 1u) / BLOCK_LINEAR_GOB_WIDTH)
    return;
  target_keep_drawn(r, s, mem);
}

void raster3d_gpu_read_back_piece(Raster3d *r, const Gpu_Memory *mem, uint64_t address, uint64_t bytes) {
  if (!r || !r->gpu || !bytes || !gpu_stream_consumer_has(r->gpu, GPU_CONSUMER_READBACK)) return;
  Raster3d_Gpu_Surface *s = gpu_surface_at(r, address, 0);
  if (s && !s->depth && s->block_linear && bytes < s->guest_bytes && !gpu_surface_guest_holds(s)) target_keep_drawn(r, s, mem);
}

/* The surface of a colour target a draw only attaches, every channel
 * masked: one that is there, not marked as written (gpu_surface_at takes
 * the last one written, and this target's registers may name memory used
 * for something else since). A new one counts as never drawn into. */
static Raster3d_Gpu_Surface *gpu_surface_attach(Raster3d *r, const Surface_Desc *d, const Gpu_Memory *mem) {
  Raster3d_Gpu_Surface *best = NULL;
  for (uint32_t at = r->gpu_surface_head[surface_bucket(d->address)]; at; at = r->gpu_surface_next[at - 1u]) {
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[at - 1u];
    if (s->in_use && !s->depth && s->address == d->address && s->width == d->width && s->height == d->height &&
        (!best || s->written > best->written))
      best = s;
  }
  if (best) return gpu_surface_touch(r, best);
  best = gpu_surface_get(r, d, mem, true);
  best->written = best->changed = 0;
  return best;
}

/* Mip levels for a texture's GPU copy: the guest's count, within the
 * full chain, for float 2D (array) textures - the consumer builds them
 * from level 0 (gpu_records.h). Integer, cube and 3D textures: level 0. */
static uint32_t gpu_texture_levels(const Raster3d *r, const Tex_Image *img, bool is_int) {
  const Tex_Type type = img->header.type;
  if (!r->gpu_mipmaps || is_int || img->header.levels <= 1u || (type != TEX_TYPE_2D && type != TEX_TYPE_2D_ARRAY))
    return 1u;
  uint32_t full = 1;
  for (uint32_t size = img->width > img->height ? img->width : img->height; size > 1u; size >>= 1) full++;
  return img->header.levels < full ? img->header.levels : full;
}

/* A decoded texture's GPU copy: RGBA8 as it is, anything else as the
 * 32-bit RGBA texels sampling sees (tex_texel). */
#define TEX_FORMAT_R16G16B16A16 0x03u
#define TEX_FORMAT_A8B8G8R8 0x08u

/* RGBA16F texels (BC6H decodes to them) upload as they are: half the
 * bytes of the RGBA32F conversion, the same values once sampled. */
static bool image_is_srgb8(const Tex_Image *img) {
  if (!img->header.srgb || img->format != TEX_FORMAT_A8B8G8R8 || img->bytes_per_texel != 4u) return false;
  for (uint32_t c = 0; c < 4u; c++)
    if (img->header.data_type[c] != TEX_DATA_UNORM) return false;
  return true;
}

static bool image_is_rgba16f(const Tex_Image *img) {
  if (img->rgba8 || img->format != TEX_FORMAT_R16G16B16A16) return false;
  for (uint32_t c = 0; c < 4u; c++)
    if (img->header.data_type[c] != TEX_DATA_FLOAT) return false;
  return true;
}

/* A decoded texture's GPU size: its texels, a third more for a mip chain. */
static uint64_t gpu_decoded_bytes(uint32_t format, uint32_t width, uint32_t height, uint32_t layers, uint32_t levels) {
  const uint64_t texel = format == GPU_FMT_RGBA16_FLOAT                                ? 8u
                         : format == GPU_FMT_RGBA32_FLOAT || format == GPU_FMT_RGBA32_UINT ||
                                   format == GPU_FMT_RGBA32_SINT                       ? 16u
                                                                                       : 4u;
  const uint64_t base = texel * width * height * layers;
  return levels > 1u ? base + base / 3u : base;
}

/* ---- ASTC re-encoded as BC (a device with BCn but not ASTC) ---- */

#define BC_BAND_BYTES ((size_t)1 << 20) /* encoded block rows per batch of records */
#define RGBA8_BYTES 4u
static uint8_t g_bc_band[BC_BAND_BYTES];

static bool image_is_astc(const Tex_Image *img) {
  for (uint32_t i = 0; i < GPU_ASTC_FOOTPRINTS; i++)
    if (k_astc_formats[i] == img->header.format) return true;
  return false;
}

/* The device samples BCn but not ASTC: ASTC goes up as BC (gpu_texture_bc). */
static bool gpu_reencodes_astc(const Raster3d *r) {
  return (r->gpu_compression & GPU_COMPRESSION_BC) && !(r->gpu_compression & GPU_COMPRESSION_ASTC);
}

/* `src` (w x h RGBA8, rows of `stride` bytes) at half size, each texel the
 * mean of its 2x2 (edges repeat), packed into `dst`. */
static void box_half(const uint8_t *src, uint32_t w, uint32_t h, size_t stride, uint8_t *dst) {
  const uint32_t dw = w > 1u ? w / 2u : 1u, dh = h > 1u ? h / 2u : 1u;
  for (uint32_t y = 0; y < dh; y++)
    for (uint32_t x = 0; x < dw; x++)
      for (uint32_t c = 0; c < RGBA8_BYTES; c++) {
        uint32_t sum = 0;
        for (uint32_t j = 0; j < 2u; j++)
          for (uint32_t i = 0; i < 2u; i++) {
            const uint32_t sx = 2u * x + i < w ? 2u * x + i : w - 1u, sy = 2u * y + j < h ? 2u * y + j : h - 1u;
            sum += src[(size_t)sy * stride + (size_t)sx * RGBA8_BYTES + c];
          }
        dst[((size_t)y * dw + x) * RGBA8_BYTES + c] = (uint8_t)((sum + 2u) / 4u);
      }
}

/* One level as BC1 (opaque) or BC3 blocks, written a band of block rows at
 * a time. */
static void bc_encode_level(Raster3d *r, uint32_t id, uint32_t level, uint32_t layer, const uint8_t *src, uint32_t w,
                            uint32_t h, size_t stride, bool alpha) {
  const uint32_t cols = (w + BC_BLOCK_DIM - 1u) / BC_BLOCK_DIM, rows = (h + BC_BLOCK_DIM - 1u) / BC_BLOCK_DIM;
  const uint32_t block = alpha ? BC3_BLOCK_BYTES : BC1_BLOCK_BYTES, row_bytes = cols * block;
  uint32_t band = (uint32_t)(BC_BAND_BYTES / row_bytes);
  if (band == 0) band = 1;
  for (uint32_t by0 = 0; by0 < rows; by0 += band) {
    const uint32_t n = rows - by0 < band ? rows - by0 : band;
    for (uint32_t by = 0; by < n; by++)
      for (uint32_t bx = 0; bx < cols; bx++) {
        uint8_t px[BC_BLOCK_TEXELS][4];
        for (uint32_t j = 0; j < BC_BLOCK_DIM; j++)
          for (uint32_t i = 0; i < BC_BLOCK_DIM; i++) {
            const uint32_t x = bx * BC_BLOCK_DIM + i, y = (by0 + by) * BC_BLOCK_DIM + j;
            memcpy(px[j * BC_BLOCK_DIM + i], src + (size_t)(y < h ? y : h - 1u) * stride + (size_t)(x < w ? x : w - 1u) * RGBA8_BYTES,
                   RGBA8_BYTES);
          }
        uint8_t *out = g_bc_band + (size_t)by * row_bytes + (size_t)bx * block;
        if (alpha) bc3_encode_block(px, out);
        else bc1_encode_block(px, out);
      }
    gpu_write_level_rows(r, id, level, layer, BC_BLOCK_DIM, BC_BLOCK_DIM, cols, by0, n, row_bytes, g_bc_band);
  }
}

/* An ASTC texture decoded here (the device samples BCn but not ASTC),
 * re-encoded as BC1 when opaque, else BC3: an eighth or a quarter of an
 * RGBA8 copy. Tears of the Kingdom's ASTC set as RGBA8 passed
 * RASTER_GPU_TEXTURE_BUDGET_BYTES every frame - 2 GB of uploads a frame,
 * 1 fps. The levels below 0 are box-filtered here (the consumer builds no
 * mips for block formats). 0: not such a texture (the RGBA8 path). */
static uint32_t gpu_texture_bc(Raster3d *r, Raster3d_Texture *t, bool srgb8) {
  const Tex_Image *img = &t->image;
  const Tex_Type type = img->header.type;
  if (!gpu_reencodes_astc(r) || !image_is_astc(img) ||
      !(img->rgba8 || srgb8) || img->width % BC_BLOCK_DIM || img->height % BC_BLOCK_DIM ||
      (type != TEX_TYPE_2D && type != TEX_TYPE_2D_NO_MIPMAP && type != TEX_TYPE_2D_ARRAY && type != TEX_TYPE_CUBE &&
       type != TEX_TYPE_CUBE_ARRAY))
    return 0;
  const uint32_t levels = gpu_texture_levels(r, img, false), layers = img->layers ? img->layers : 1u;
  /* Two levels of mips at a time in the staging buffer (level k from k - 1). */
  const uint32_t w1 = img->width > 1u ? img->width / 2u : 1u, h1 = img->height > 1u ? img->height / 2u : 1u;
  const size_t l1_bytes = (size_t)w1 * h1 * RGBA8_BYTES;
  if (levels > 1u && l1_bytes + l1_bytes / 4u + RGBA8_BYTES > RASTER_MAX_SURFACE_BYTES) return 0;
  /* Uploaded and unchanged: its decoded copy was released, so this comes
   * before anything reads the texels. */
  const bool bc_format = t->gpu_format == GPU_FMT_BC1_UNORM || t->gpu_format == GPU_FMT_BC1_SRGB ||
                         t->gpu_format == GPU_FMT_BC3_UNORM || t->gpu_format == GPU_FMT_BC3_SRGB;
  if (t->gpu_id && bc_format && t->gpu_hash == t->raw_hash && t->gpu_width == img->width && t->gpu_height == img->height &&
      t->gpu_layers == layers && t->gpu_levels == levels)
    return t->gpu_id;
  if (!img->texels) return 0;
  bool alpha = false;
  for (uint32_t l = 0; l < layers && !alpha; l++)
    for (uint32_t y = 0; y < img->height && !alpha; y++) {
      const uint8_t *row = img->texels + img->layer_bytes * l + (size_t)y * img->row_bytes;
      for (uint32_t x = 0; x < img->width; x++)
        if (row[x * RGBA8_BYTES + 3u] != UINT8_MAX) {
          alpha = true;
          break;
        }
    }
  const uint32_t format = alpha ? (srgb8 ? GPU_FMT_BC3_SRGB : GPU_FMT_BC3_UNORM) : (srgb8 ? GPU_FMT_BC1_SRGB : GPU_FMT_BC1_UNORM);
  const bool same = t->gpu_id && t->gpu_width == img->width && t->gpu_height == img->height && t->gpu_layers == layers &&
                    t->gpu_format == format && t->gpu_levels == levels;
  if (same && t->gpu_hash == t->raw_hash) return t->gpu_id;
  if (!same) {
    uint64_t bytes = 0;
    for (uint32_t v = 0; v < levels; v++) {
      const uint32_t w = img->width >> v ? img->width >> v : 1u, h = img->height >> v ? img->height >> v : 1u;
      bytes += (uint64_t)((w + BC_BLOCK_DIM - 1u) / BC_BLOCK_DIM) * ((h + BC_BLOCK_DIM - 1u) / BC_BLOCK_DIM) *
               (alpha ? BC3_BLOCK_BYTES : BC1_BLOCK_BYTES);
    }
    gpu_destroy(r, t->gpu_id);
    t->gpu_id = gpu_new_id(r);
    gpu_create(r, t->gpu_id, format, img->width, img->height, layers, GPU_USAGE_SAMPLED, levels);
    gpu_texture_account(r, t, bytes * layers);
    t->gpu_width = img->width;
    t->gpu_height = img->height;
    t->gpu_layers = layers;
    t->gpu_format = format;
    t->gpu_levels = levels;
  }
  uint8_t *buf[2] = {r->staging, r->staging + ((l1_bytes + RGBA8_BYTES - 1u) & ~(size_t)(RGBA8_BYTES - 1u))};
  for (uint32_t l = 0; l < layers; l++) {
    const uint8_t *src = img->texels + img->layer_bytes * l;
    size_t stride = img->row_bytes;
    uint32_t w = img->width, h = img->height;
    bc_encode_level(r, t->gpu_id, 0, l, src, w, h, stride, alpha);
    for (uint32_t v = 1; v < levels; v++) {
      uint8_t *dst = buf[(v - 1u) % 2u];
      box_half(src, w, h, stride, dst);
      w = w > 1u ? w / 2u : 1u;
      h = h > 1u ? h / 2u : 1u;
      src = dst;
      stride = (size_t)w * RGBA8_BYTES;
      bc_encode_level(r, t->gpu_id, v, l, src, w, h, stride, alpha);
    }
  }
  t->gpu_hash = t->raw_hash;
  r->gpu_stats.texture_uploads++;
  r->gpu_stats.textures_bc_encoded++;
  t->pool_bytes = 0;
  t->image.texels = NULL;
  return t->gpu_id;
}

/* A buffer texture wider than a 2D texture may be goes up in rows of
 * WGSL_BUFFER_ROW texels (Wgsl_Program_Desc.folded_mask finds them). */
static bool gpu_buffer_folds(const Tex_Header *h) { return h->layout == TEX_LAYOUT_BUFFER && h->width > WGSL_BUFFER_ROW; }

/* Its upload: `direct` texels as they are, else as 4 x 32 bits. */
#define RGBA32_BYTES 16u
static void gpu_write_folded(Raster3d *r, uint32_t id, const Tex_Image *img, bool direct) {
  const uint32_t texel = direct ? img->bytes_per_texel : RGBA32_BYTES;
  const uint32_t band = (uint32_t)(RASTER_MAX_SURFACE_BYTES / (WGSL_BUFFER_ROW * texel)); /* rows at a time */
  for (uint32_t x0 = 0; x0 < img->width;) {
    const uint32_t left = img->width - x0, width = left < WGSL_BUFFER_ROW ? left : WGSL_BUFFER_ROW;
    const uint32_t rows = left / width < band ? left / width : band, count = rows * width;
    const uint8_t *from = direct ? img->texels + (size_t)x0 * texel : r->staging;
    uint32_t *to = (uint32_t *)(void *)r->staging;
    for (uint32_t i = 0; i < count && !direct; i++) tex_texel(img, x0 + i, 0, 0, to + (size_t)i * 4u);
    gpu_write_rows_at(r, id, width, x0 >> WGSL_BUFFER_ROW_SHIFT, rows, 0, width * texel, from);
    x0 += count;
  }
}

/* The decoded layers of `img` into texture `id`, from layer `first` on:
 * `direct` as they are, else as the 32-bit texels sampling sees. */
static void gpu_write_layers(Raster3d *r, uint32_t id, const Tex_Image *img, uint32_t first, bool direct) {
  for (uint32_t l = 0; l < img->layers; l++) {
    if (direct) {
      gpu_write_rows(r, id, img->width, img->height, first + l, img->row_bytes,
                     img->texels + img->layer_bytes * l);
      continue;
    }
    /* Convert a band of rows at a time through the staging buffer. */
    const uint32_t row = img->width * 16u;
    const uint32_t band = (uint32_t)(RASTER_MAX_SURFACE_BYTES / row);
    for (uint32_t y0 = 0; y0 < img->height; y0 += band) {
      const uint32_t n = img->height - y0 < band ? img->height - y0 : band;
      uint32_t *out = (uint32_t *)(void *)r->staging;
      for (uint32_t y = 0; y < n; y++)
        for (uint32_t x = 0; x < img->width; x++) tex_texel(img, x, y0 + y, l, out + ((size_t)y * img->width + x) * 4u);
      /* gpu_write_rows writes from row 0 of what it is given: offset ids. */
      const uint64_t budget = gpu_stream_max_payload(r->gpu) - sizeof(Gpu_Rec_Texture_Write);
      uint32_t per_record = (uint32_t)(budget / row);
      if (per_record == 0) per_record = 1;
      for (uint32_t y = 0; y < n; y += per_record) {
        const uint32_t m = n - y < per_record ? n - y : per_record;
        uint8_t *p = gpu_stream_begin(r->gpu, GPU_REC_TEXTURE_WRITE, (uint32_t)sizeof(Gpu_Rec_Texture_Write) + m * row);
        const Gpu_Rec_Texture_Write w = {id, 0, y0 + y, img->width, m, first + l, row, m * row};
        memcpy(p, &w, sizeof(w));
        memcpy(p + sizeof(w), r->staging + (size_t)y * row, (size_t)m * row);
        gpu_stream_end(r->gpu);
        r->gpu_stats.upload_bytes += (uint64_t)m * row;
      }
    }
  }
}

static bool image_is_int(const Tex_Image *img) {
  return img->header.data_type[0] == TEX_DATA_UINT || img->header.data_type[0] == TEX_DATA_SINT;
}

/* The GPU format of a decoded texture's copy (gpu_texture); `*direct`: its
 * texels go up as they are. sRGB A8B8G8R8 (and BCn/ASTC expanded to it) are:
 * decoded to linear by the sampler, not by tex_texel into RGBA32F. */
static uint32_t gpu_decoded_format(const Tex_Image *img, bool *direct) {
  const uint32_t type = img->header.data_type[0];
  const bool half = image_is_rgba16f(img), srgb8 = !img->rgba8 && image_is_srgb8(img);
  *direct = img->rgba8 || half || srgb8;
  if (img->rgba8) return GPU_FMT_RGBA8_UNORM;
  if (srgb8) return GPU_FMT_RGBA8_SRGB;
  if (half) return GPU_FMT_RGBA16_FLOAT;
  if (type == TEX_DATA_UINT) return GPU_FMT_RGBA32_UINT;
  return type == TEX_DATA_SINT ? GPU_FMT_RGBA32_SINT : GPU_FMT_RGBA32_FLOAT;
}

/* A texture's layers, or a 3D one's slices. */
static uint32_t texture_slices(const Tex_Header *h) { return h->type == TEX_TYPE_3D ? h->depth : tex_layer_count(h); }

/* A texture's guest bytes a piece at a time: one layer, or of a 3D one a
 * row of blocks deep, whose slices lie between each other. False past the
 * last piece. */
static bool texture_piece(const Tex_Header *h, uint32_t first, Tex_Header *piece) {
  const uint32_t layers = texture_slices(h);
  if (first >= layers) return false;
  *piece = *h;
  uint32_t n = 1;
  if (h->type == TEX_TYPE_3D && h->layout == TEX_LAYOUT_BLOCK_LINEAR) {
    n = 1u << h->block_depth_log2;
    piece->depth = n;
    piece->address = h->address + tex_read_bytes(piece) * (first >> h->block_depth_log2);
    if (n > layers - first) n = layers - first;
    piece->depth = n;
  } else {
    piece->address = h->address + tex_layer_stride(h) * first;
    piece->type = TEX_TYPE_2D_ARRAY;
    piece->depth = 1;
  }
  return true;
}

/* Why a texture too large to decode whole cannot go up in pieces either
 * (NULL: it can), from its header alone. Each piece has to fit the buffers,
 * the GPU copy a part of its budget. ASTC a device with only BCn cannot
 * sample stays out as before: a piece would skip the BC re-encoding
 * (gpu_texture_bc), and a few such arrays as RGBA8 fill the budget. */
#define PIECES_GPU_BYTES (RASTER_GPU_TEXTURE_BUDGET_BYTES / 4u)
static const char *gpu_texture_pieces_over(const Raster3d *r, const Tex_Header *h) {
  Tex_Header piece;
  Tex_Image whole;
  if (!r->gpu || h->type == TEX_TYPE_1D_BUFFER || !texture_piece(h, 0, &piece) || !tex_decoded_desc(h, &whole))
    return "too large to decode";
  if (h->width > RASTER_MAX_TARGET_SIDE || h->height > RASTER_MAX_TARGET_SIDE) return "wider or higher than any device takes";
  if (tex_read_bytes(&piece) > RASTER_TEXTURE_RAW_BYTES || tex_decoded_bytes(&piece) > RASTER_TEXTURE_POOL_BYTES / 2u)
    return "a layer of it is too large to decode";
  if (image_is_astc(&whole) && gpu_reencodes_astc(r)) return "too large to encode again for a device without ASTC";
  bool direct;
  const uint32_t format = gpu_decoded_format(&whole, &direct);
  const uint32_t levels = gpu_texture_levels(r, &whole, image_is_int(&whole));
  if (gpu_decoded_bytes(format, h->width, h->height, texture_slices(h), levels) > PIECES_GPU_BYTES)
    return "its GPU copy would take too much memory";
  return NULL;
}

/* Decodes and uploads such a texture piece by piece, through one pool block. */
static bool gpu_texture_pieces(Raster3d *r, Raster3d_Texture *t, const Tex_Header *h, const Gpu_Memory *mem, uint64_t hash) {
  const uint32_t layers = texture_slices(h);
  Tex_Header piece;
  if (!texture_piece(h, 0, &piece)) return false;
  const size_t block = pool_allocate(r, (size_t)((tex_decoded_bytes(&piece) + 63u) & ~63ull));
  if (block == SIZE_MAX) {
    texture_over(r, h, LOG_LIMIT_TEXTURE_CACHE, "the texture cache is full");
    return false;
  }
  for (uint32_t first = 0; texture_piece(h, first, &piece); first += t->image.layers) {
    if (!mem->read(mem->user, piece.address, r->texture_raw, tex_read_bytes(&piece)) ||
        !tex_decode(&piece, r->texture_raw, r->texture_pool + block, &t->image))
      return false;
    const Tex_Image *img = &t->image;
    bool direct;
    const uint32_t format = gpu_decoded_format(img, &direct);
    if (!first) {
      Tex_Image whole = *img;
      whole.header.type = h->type;
      const uint32_t levels = gpu_texture_levels(r, &whole, image_is_int(img));
      gpu_destroy(r, t->gpu_id);
      t->gpu_id = gpu_new_id(r);
      gpu_create(r, t->gpu_id, format, img->width, img->height, layers, GPU_USAGE_SAMPLED, levels);
      gpu_texture_account(r, t, gpu_decoded_bytes(format, img->width, img->height, layers, levels));
      t->gpu_width = img->width;
      t->gpu_height = img->height;
      t->gpu_layers = layers;
      t->gpu_format = format;
      t->gpu_levels = levels;
    }
    gpu_write_layers(r, t->gpu_id, img, first, direct);
  }
  /* What gpu_texture sees: whole, uploaded, its decoded copy released. */
  t->native = false;
  t->pool_bytes = 0;
  t->image.header.type = h->type;
  t->image.header.depth = h->depth;
  t->image.header.address = h->address;
  t->image.layers = layers;
  t->image.texels = NULL;
  t->gpu_hash = hash;
  r->gpu_stats.texture_uploads++;
  return true;
}

static uint32_t gpu_texture(Raster3d *r, Raster3d_Texture *t) {
  if (t->native) return t->gpu_id; /* gpu_texture_native uploaded it with the load */
  const Tex_Image *img = &t->image;
  const uint32_t layers = img->layers ? img->layers : 1u;
  const uint32_t bc = gpu_texture_bc(r, t, !img->rgba8 && image_is_srgb8(img));
  if (bc) return bc;
  bool direct;
  const uint32_t format = gpu_decoded_format(img, &direct);
  const uint32_t levels = gpu_texture_levels(r, img, image_is_int(img));
  const bool folded = gpu_buffer_folds(&img->header);
  const uint32_t width = folded ? WGSL_BUFFER_ROW : img->width;
  const uint32_t height = folded ? (img->width + WGSL_BUFFER_ROW - 1u) / WGSL_BUFFER_ROW : img->height;
  const bool same = t->gpu_id && t->gpu_width == width && t->gpu_height == height && t->gpu_layers == layers &&
                    t->gpu_format == format && t->gpu_levels == levels;
  if (same && t->gpu_hash == t->raw_hash) return t->gpu_id;
  if (!same) {
    gpu_destroy(r, t->gpu_id);
    t->gpu_id = gpu_new_id(r);
    gpu_create(r, t->gpu_id, format, width, height, layers, GPU_USAGE_SAMPLED, levels);
    gpu_texture_account(r, t, gpu_decoded_bytes(format, width, height, layers, levels));
    t->gpu_width = width;
    t->gpu_height = height;
    t->gpu_layers = layers;
    t->gpu_format = format;
    t->gpu_levels = levels;
  }
  if (folded) gpu_write_folded(r, t->gpu_id, img, direct);
  else gpu_write_layers(r, t->gpu_id, img, 0, direct);
  t->gpu_hash = t->raw_hash;
  r->gpu_stats.texture_uploads++;
  /* The GPU holds it now: release the decoded copy (the pool is then free
   * for the working set; a change re-decodes into a new block). */
  t->pool_bytes = 0;
  t->image.texels = NULL;
  return t->gpu_id;
}

/* ---- the draw ---- */

/* A draw's texture instructions with their handles: the pixel program's
 * (those a shaded pixel reached can be listed twice, gpu_prepare) and the
 * GPU vertex stage's, each as many as a program lists. Several may share a
 * texture, so this is no limit on textures; a draw in Octopath Traveler has
 * more than 64. Only the entries in use cost a draw anything. */
#define GPU_MAX_PROBE_TEXTURES (3u * SM_MAX_TEXTURE_PCS)

typedef struct Gpu_Probe {
  uint32_t count;
  uint32_t pc[GPU_MAX_PROBE_TEXTURES];
  uint32_t handle[GPU_MAX_PROBE_TEXTURES];
  bool vertex[GPU_MAX_PROBE_TEXTURES]; /* the GPU vertex stage's instruction (else the pixel program's) */
  void *resolver; /* the draw's Tex_Resolver, for global reads */
} Gpu_Probe;

static void probe_add(Gpu_Probe *probe, uint32_t pc, uint32_t handle, bool vertex) {
  if (probe->count == GPU_MAX_PROBE_TEXTURES) {
    log_limit(LOG_LIMIT_TEXTURE_BINDINGS, "a draw or dispatch has more than %u texture instructions: the others read 0",
              GPU_MAX_PROBE_TEXTURES);
    return;
  }
  probe->pc[probe->count] = pc;
  probe->handle[probe->count] = handle;
  probe->vertex[probe->count] = vertex;
  probe->count++;
}

static void probe_copy(Gpu_Probe *out, const Gpu_Probe *from) {
  out->count = from->count;
  out->resolver = from->resolver;
  memcpy(out->pc, from->pc, from->count * sizeof(from->pc[0]));
  memcpy(out->handle, from->handle, from->count * sizeof(from->handle[0]));
  memcpy(out->vertex, from->vertex, from->count * sizeof(from->vertex[0]));
}

/* A probe run reads global memory like the draw would, and drops its
 * writes: the real invocations make them. */
static bool gpu_probe_global_read(void *user, uint64_t va, void *out, uint32_t size) {
  return env_global_read(((Gpu_Probe *)user)->resolver, va, out, size);
}

static bool gpu_probe_global_write(void *user, uint64_t va, const void *src, uint32_t size) {
  (void)user;
  (void)va;
  (void)src;
  (void)size;
  return true;
}

static void gpu_probe_texture(void *user, const Sm_Tex_Request *requests, Sm_Mask lanes, uint32_t (*out)[4]) {
  Gpu_Probe *p = (Gpu_Probe *)user;
  for (uint32_t l = 0; l < SM_LANES; l++) {
    if (!((lanes >> l) & 1u)) continue;
    const Sm_Tex_Request *q = &requests[l];
    bool seen = false;
    for (uint32_t i = 0; i < p->count && !seen; i++) seen = p->pc[i] == q->pc;
    if (!seen) probe_add(p, q->pc, q->handle, false);
    (void)out;
  }
}

typedef struct Gpu_Draw {
  bool active;      /* raster3d_draw in GPU mode is assembling into this */
  bool prepared;    /* the shader and bindings are known (first triangle) */
  bool prepared_shaded; /* ...from the first triangle shaded on the CPU (a bindless pixel program's probe) */
  bool dead;        /* the draw cannot be expressed: its triangles are dropped */
  uint32_t instances;  /* the record's, set for the last one (gpu_draw_end); 0: one */
  uint32_t start_tick; /* Raster3d.tick when it began */
  uint32_t width, height;
  uint32_t target_id[MAX_TARGETS];
  uint32_t target_format[MAX_TARGETS];
  bool target_no_alpha[MAX_TARGETS]; /* format_lacks_alpha: alpha writes masked */
  bool target_unexported[MAX_TARGETS]; /* bound, not output by the pixel program (Target.unexported_mask) */
  uint32_t depth_id;
  uint32_t depth_format;
  bool depth_writes; /* ... and the draw may change it */
  /* varyings: word (vector * 4 + component) -> rs->varyings index; per location its vector */
  uint8_t varying_index[VERTEX_VECTORS * 4u];
  uint8_t location_vector[WGSL_MAX_VARYINGS];
  uint32_t locations;
  uint32_t flat_mask;
  uint32_t stride;
  uint32_t vertex_bytes;
  uint32_t vertices;
  uint32_t index_count; /* vertex stage: indices into the distinct vertices (g_gpu_indices) */
  uint32_t shader_id;
  uint32_t texture_count;
  uint32_t texture_id[WGSL_MAX_TEXTURES];
  uint32_t sampler_state[WGSL_MAX_TEXTURES]; /* GPU_SAMPLER_*, for hardware-sampled bindings */
  uint32_t data_words;
  /* A GPU vertex stage (gpu_draw_begin decides): the cache holds each
   * vertex's raw inputs (vertex_raw), triangles go out untransformed. */
  bool vs_mode;
  uint32_t vs_shader_id;
  uint32_t input_count;
  uint8_t input_vector[WGSL_MAX_VARYINGS + 2u]; /* vertex input i + 1 -> generic vector */
  uint32_t cull_mode, front_face;
  bool points; /* a point list (GPU_DRAW_POINTS): one index per point */
  /* WebGPU has one stencil reference and one pair of masks for both faces.
   * stencil_split: both faces are drawn and need their own, so a record
   * holds the triangles of one, stencil_face (0 front, 1 back). */
  bool stencil_split;
  uint32_t stencil_face;
  /* Vertex pulling (vs_desc.vertex_pull): records carry the ids and each
   * stream's raw bytes over the ids' span [id_lo, id_hi]; the WGSL decodes
   * the inputs. pull_bytes_per_id and pull_fixed_bytes size that copy. */
  bool pull;
  uint32_t wide_primitives; /* primitives too wide to pull, each sent in a record of its own (gpu_pull_primitive) */
  uint32_t id_lo, id_hi;
  uint64_t pull_bytes_per_id, pull_fixed_bytes;
  /* A pulled indexed triangle list whose one record holds every index in
   * the guest's order: the record reads them from the vertex pool
   * (GPU_DRAW_POOLED_INDICES) instead of carrying them. index_va 0: not
   * such a draw (yet); records: emitted so far in this draw. */
  uint64_t index_va;
  uint32_t index_size, index_total, records;
  int32_t base_vertex;
  uint32_t ids_from; /* g_gpu_indices holds ids up to here; the rest only in guest memory (gpu_index_fast) */
  /* The record is the guest's indexed triangle strip as it is
   * (gpu_index_fast_strip, GPU_DRAW_STRIP): index_count strip indices,
   * none in g_gpu_indices; strip_provoking is the provoking corner they
   * would take as a list (gpu_index_materialize). */
  bool strip;
  uint32_t strip_provoking;
  /* The vertex program's global memory (wgsl_find_globals): copied whole. */
  uint32_t global_count;
  uint64_t global_base[WGSL_MAX_GLOBALS];
  uint32_t global_size[WGSL_MAX_GLOBALS];
  /* The pixel program's (wgsl_find_pixel_globals), the same way. */
  uint32_t ps_global_count;
  uint64_t ps_global_base[WGSL_MAX_GLOBALS];
  uint32_t ps_global_size[WGSL_MAX_GLOBALS];
  /* Window mode (desc.global_windows): a stage's global memory is its
   * buffers' GPU mirrors - when a draw or dispatch on the GPU wrote them,
   * or the pixel program stores (stores-only draws). window_id[stage][k]:
   * buffer k's mirror; the pixel program's STGs write its own. */
  bool vs_windows, ps_windows, ps_window_writes;
  uint32_t image_id, image_row_bytes; /* an image pass's image (0: none) */
  uint32_t window_id[2][WGSL_MAX_GLOBALS];
  Wgsl_Program_Desc desc;
  Wgsl_Program_Desc vs_desc;
} Gpu_Draw;

static Gpu_Draw g_gpu_draw;

/* Whether the draw being assembled changes the surface `s`. */
static bool gpu_draw_changes(const Raster3d_Gpu_Surface *s) {
  const Gpu_Draw *g = &g_gpu_draw;
  if (!g->active) return false;
  if (s->depth) return s->id == g->depth_id && g->depth_writes;
  for (uint32_t i = 0; i < MAX_TARGETS; i++)
    if (s->id == g->target_id[i]) return true;
  return false;
}

static uint32_t gpu_draw_start(void) { return g_gpu_draw.start_tick; }


/* A vertex-stage draw sends each distinct vertex once and a triangle list
 * of indices: guest vertex id -> slot in the record, per record (a stamp
 * per entry instead of clearing the table). */
#define GPU_MAX_INDICES 65536u
#define GPU_VERTEX_MAP 65536u /* power of two, over twice the most vertices a record holds */
static uint32_t g_gpu_indices[GPU_MAX_INDICES];
static uint32_t g_vertex_map_key[GPU_VERTEX_MAP], g_vertex_map_slot[GPU_VERTEX_MAP], g_vertex_map_stamp[GPU_VERTEX_MAP];
static uint32_t g_vertex_map_now = 1;

static void gpu_vertex_map_reset(void) {
  if (++g_vertex_map_now == 0) { /* wrapped: clear once */
    memset(g_vertex_map_stamp, 0, sizeof(g_vertex_map_stamp));
    g_vertex_map_now = 1;
  }
}

static bool gpu_raw_vertices(void) { return g_gpu_draw.active && g_gpu_draw.vs_mode; }

/* `dual`: the pixel program writes its second colour (desc.dual_source). */
static uint32_t gpu_blend_factor(uint32_t f, bool dual) {
  switch ((Blend_Factor)f) {
  case BF_ZERO: return GPU_BF_ZERO;
  case BF_ONE: return GPU_BF_ONE;
  case BF_SRC_COLOR: return GPU_BF_SRC;
  case BF_INV_SRC_COLOR: return GPU_BF_ONE_MINUS_SRC;
  case BF_SRC_ALPHA: return GPU_BF_SRC_ALPHA;
  case BF_INV_SRC_ALPHA: return GPU_BF_ONE_MINUS_SRC_ALPHA;
  case BF_DST_ALPHA: return GPU_BF_DST_ALPHA;
  case BF_INV_DST_ALPHA: return GPU_BF_ONE_MINUS_DST_ALPHA;
  case BF_DST_COLOR: return GPU_BF_DST;
  case BF_INV_DST_COLOR: return GPU_BF_ONE_MINUS_DST;
  case BF_SRC_ALPHA_SAT: return GPU_BF_SRC_ALPHA_SATURATED;
  case BF_CONST_COLOR: case BF_CONST_ALPHA: return GPU_BF_CONSTANT; /* gpu_blend_constant */
  case BF_SRC1_COLOR: return dual ? GPU_BF_SRC1 : GPU_BF_ONE;
  case BF_INV_SRC1_COLOR: return dual ? GPU_BF_ONE_MINUS_SRC1 : GPU_BF_ONE;
  case BF_SRC1_ALPHA: return dual ? GPU_BF_SRC1_ALPHA : GPU_BF_ONE;
  case BF_INV_SRC1_ALPHA: return dual ? GPU_BF_ONE_MINUS_SRC1_ALPHA : GPU_BF_ONE;
  default: return GPU_BF_ONE_MINUS_CONSTANT;
  }
}

/* WebGPU has no constant-alpha factor: its constant colour is the alpha in
 * every component, unless a colour equation reads the colour itself too
 * (that keeps the colour, logged once). The alpha equation's constant is
 * the alpha either way. */
static void gpu_blend_constant(const Raster_State *rs, uint32_t out[4]) {
  bool color = false, alpha = false;
  for (uint32_t i = 0; i < rs->target_count; i++) {
    const Target *t = &rs->targets[i];
    if (!t->blend) continue;
    const uint32_t factors[2] = {t->color_src, t->color_dst};
    for (uint32_t k = 0; k < 2u; k++) {
      color |= factors[k] == BF_CONST_COLOR || factors[k] == BF_INV_CONST_COLOR;
      alpha |= factors[k] == BF_CONST_ALPHA || factors[k] == BF_INV_CONST_ALPHA;
    }
  }
  static bool logged;
  if (color && alpha && !logged) {
    logged = true;
    log_warn("[gpu] a draw blends with both the constant colour and the constant alpha: the alpha reads as the colour");
  }
  for (uint32_t c = 0; c < 4u; c++) out[c] = u32f(rs->blend_const[alpha && !color ? 3u : c]);
}

/* OGL 0x200-0x207 or D3D 1-8 -> NEVER .. ALWAYS (depth_compare's rule). */
static uint32_t gpu_compare(uint32_t func) { return (func >= 0x200u ? func - 0x200u : (func >= 1u ? func - 1u : 7u)) & 7u; }

static uint32_t gpu_stencil_op(uint32_t op) {
  switch (op) {
  case 0x0000: case 2: return GPU_SOP_ZERO;
  case 0x1e01: case 3: return GPU_SOP_REPLACE;
  case 0x1e02: case 4: return GPU_SOP_INCREMENT_CLAMP;
  case 0x1e03: case 5: return GPU_SOP_DECREMENT_CLAMP;
  case 0x150a: case 6: return GPU_SOP_INVERT;
  case 0x8507: case 7: return GPU_SOP_INCREMENT_WRAP;
  case 0x8508: case 8: return GPU_SOP_DECREMENT_WRAP;
  default: return GPU_SOP_KEEP;
  }
}

/* The stencil reference and masks of a record. */
typedef struct Stencil_Values {
  uint8_t ref, func_mask, write_mask;
} Stencil_Values;

/* The value that serves both faces, one a face does not use counting for
 * neither; false when both use it and differ. */
static bool stencil_value_merged(const uint8_t v[2], const bool used[2], uint8_t *out) {
  *out = used[1] && !used[0] ? v[1] : v[0];
  return !(used[0] && used[1]) || v[0] == v[1];
}

/* A face whose write mask is 0 writes nothing: its operations use neither
 * the reference nor the mask (Super Smash Bros. Ultimate's title letters
 * have write mask 0 in front, 0xff behind). */
static bool stencil_values_merged(const Raster_State *rs, Stencil_Values *out) {
  bool compares[2], reads_ref[2], writes[2];
  for (uint32_t f = 0; f < 2u; f++) {
    const uint32_t func = gpu_compare(rs->stencil_func[f]);
    const uint32_t ops[3] = {gpu_stencil_op(rs->stencil_op_fail[f]), gpu_stencil_op(rs->stencil_op_zfail[f]),
                             gpu_stencil_op(rs->stencil_op_zpass[f])};
    compares[f] = func != GPU_CMP_NEVER && func != GPU_CMP_ALWAYS;
    reads_ref[f] = compares[f];
    writes[f] = false;
    for (uint32_t k = 0; rs->stencil_write_mask[f] && k < 3u; k++) {
      reads_ref[f] |= ops[k] == GPU_SOP_REPLACE;
      writes[f] |= ops[k] != GPU_SOP_KEEP;
    }
  }
  const bool ref = stencil_value_merged(rs->stencil_ref, reads_ref, &out->ref);
  const bool func_mask = stencil_value_merged(rs->stencil_func_mask, compares, &out->func_mask);
  const bool write_mask = stencil_value_merged(rs->stencil_write_mask, writes, &out->write_mask);
  return ref && func_mask && write_mask;
}

/* Attachments for the draw; false when it cannot be expressed. */
static uint32_t gpu_shader_for(Raster3d *r, const Sm_Program *program, const Wgsl_Program_Desc *desc);

/* Topologies a GPU vertex stage draws (the assembler still makes the
 * triangles); points and lines become quads on the CPU path. */
static bool vs_topology(uint32_t topology) {
  return topology == TOPOLOGY_TRIANGLES || topology == TOPOLOGY_TRIANGLE_STRIP || topology == TOPOLOGY_TRIANGLE_FAN ||
         topology == TOPOLOGY_POLYGON || topology == TOPOLOGY_QUADS || topology == TOPOLOGY_QUAD_STRIP;
}

/* The vertex program on the GPU when it translates for this draw's pixel
 * program: its outputs feed the pixel program's locations exactly as
 * gpu_put_vertex would (perspective-divided where interpolated so). */
/* ---- vertex pulling ------------------------------------------------ */

/* One stream a pulled draw copies: where its elements are and how much
 * of each its attributes read. */
typedef struct Pull_Stream {
  uint64_t address;   /* element 0 (non-instanced) or the draw's element (instanced) */
  uint32_t stride;
  uint32_t end;       /* bytes of an element the attributes read */
  bool instanced;
  uint32_t divisor, phase; /* instanced: instances an element lasts, and how many of them came before the draw's */
} Pull_Stream;

/* The bytes `instances` instances read of an instanced stream. */
static uint64_t pull_instanced_bytes(const Pull_Stream *s, uint32_t instances) {
  return (uint64_t)((s->phase + instances - 1u) / s->divisor) * s->stride + s->end;
}

/* The streams the translated program's inputs read (input location l ->
 * stream_of[l], 0xff: the input is inactive and reads its default). False
 * when an input cannot be pulled (a format the WGSL does not decode). */
static bool pull_streams(const Draw_Context *ctx, const Gpu_Draw *g, Pull_Stream streams[RASTER_STREAMS],
                         uint8_t stream_of[WGSL_VSI_MAX], uint32_t *count) {
  const uint32_t *regs = ctx->regs;
  *count = 0;
  for (uint32_t l = 0; l < g->vs_desc.input_count && l < WGSL_VSI_MAX; l++) {
    stream_of[l] = 0xffu;
    const uint32_t a = regs[REG_VERTEX_ATTRIB + g->input_vector[l]];
    if ((a >> 6) & 1u) continue; /* inactive: constant default */
    const uint32_t stream = a & 0x1fu;
    const uint32_t *st = regs + REG_STREAM + 4u * stream;
    if (!((st[0] >> 12) & 1u)) continue;
    Attrib_Layout layout;
    if (!attrib_layout((a >> 21) & 0x3fu, &layout)) return false;
    const bool instanced = (regs[REG_STREAM_INSTANCED + stream] & 1u) != 0;
    uint64_t address = addr40(st[1], st[2]);
    const uint32_t stride = st[0] & 0xfffu;
    const uint32_t divisor = instanced && st[3] ? st[3] : 1u;
    if (instanced) {
      address += (uint64_t)(ctx->instance / divisor + regs[REG_BASE_INSTANCE]) * stride;
    }
    const uint32_t end = ((a >> 7) & 0x3fffu) + layout.bytes;
    uint32_t k = 0;
    while (k < *count && !(streams[k].address == address && streams[k].stride == stride && streams[k].instanced == instanced &&
                           streams[k].divisor == divisor))
      k++;
    if (k == *count) {
      streams[k] = (Pull_Stream){address, stride, end, instanced, divisor, ctx->instance % divisor};
      (*count)++;
    } else if (end > streams[k].end) {
      streams[k].end = end;
    }
    stream_of[l] = (uint8_t)k;
  }
  return true;
}

/* Whether this draw's inputs can be pulled, and the copy's size terms. */
static bool gpu_pull_plan(const Draw_Context *ctx, Gpu_Draw *g) {
  Pull_Stream streams[RASTER_STREAMS];
  uint8_t stream_of[WGSL_VSI_MAX];
  uint32_t count = 0;
  if (g->vs_desc.input_count > WGSL_VSI_MAX || !pull_streams(ctx, g, streams, stream_of, &count)) return false;
  g->pull_bytes_per_id = 0;
  g->pull_fixed_bytes = 0;
  for (uint32_t k = 0; k < count; k++) {
    if (!streams[k].instanced) g->pull_bytes_per_id += streams[k].stride;
    g->pull_fixed_bytes += ((uint64_t)streams[k].end + 7u) & ~(uint64_t)7u;
  }
  return true;
}

/* Draws that kept CPU vertices for points/lines or an overflowing constant
 * window: each reason is logged on its first draw (diagnostics). */
static uint64_t g_vs_cpu_topology, g_vs_cpu_window;
static uint64_t g_vs_list_points; /* ... and points kept a one-pixel list */

static uint32_t cbuf_words_read(const Sm_Program *program, const Sm_Env *env, uint32_t slot) {
  if (!((program->cbuf_used >> slot) & 1u)) return 0;
  const uint32_t extent = program->cbuf_extent[slot];
  const uint32_t bytes = extent < env->cbuf_size[slot] ? extent : env->cbuf_size[slot];
  return (bytes + 3u) / 4u;
}

/* A graphics program's storage buffers, from the per-program cache
 * (Raster3d_Program; ctx->vs / ctx->ps come from program_get): NULL when
 * it reads none, else the cache entry with globals_state FOUND or
 * REFUSED (addresses not traced to a constant buffer). The analysis scans
 * the whole program, too slow to repeat per draw. */
_Static_assert(RASTER_PROGRAM_GLOBALS == WGSL_MAX_GLOBALS, "the program cache holds every global buffer");

_Static_assert(WGSL_MAX_VARYINGS + 1u <= GPU_WIDE_VARYINGS_LIMIT, "the varyings and 1/w fit a wide device");
/* How many textures the device's draws and dispatches bind (GPU_DEVICE_MORE_TEXTURES). */
static uint32_t gpu_texture_limit(const Raster3d *r) {
  return (r->gpu_compression & GPU_DEVICE_MORE_TEXTURES) ? WGSL_MAX_TEXTURES : WGSL_BASE_TEXTURES;
}

/* How many varyings the device's pipelines may pass (GPU_DEVICE_WIDE_VARYINGS). */
static uint32_t gpu_max_varyings(const Raster3d *r) {
  return (r->gpu_compression & GPU_DEVICE_WIDE_VARYINGS) ? WGSL_MAX_VARYINGS : WGSL_BASE_VARYINGS;
}

/* wgsl_default_desc of a graphics program (ctx->vs / ctx->ps, from
 * program_get), from the defaults its cache entry keeps. */
/* `env`: the stage's bound constant buffers, where BRX jump tables are read. */
static void program_desc(const Raster3d *r, const Sm_Program *program, const Sm_Env *env, Wgsl_Program_Desc *desc) {
  Raster3d_Program *p = (Raster3d_Program *)((uint8_t *)(uintptr_t)program - offsetof(Raster3d_Program, program));
  if (!p->desc_ready) {
    wgsl_desc_defaults(program, &p->desc_defaults, gpu_max_varyings(r));
    wgsl_find_brx_tables(program, &p->brx);
    p->desc_ready = true;
  }
  wgsl_default_desc_from(program, &p->desc_defaults, desc, gpu_max_varyings(r));
  if (p->brx.count) wgsl_resolve_brx(program, &p->brx, env->cbuf, env->cbuf_size, desc);
}

/* A pixel program's global stores: STG, and ATOM / RED (they update the
 * same mirrors in window mode). A program with only atomics (Tears of the
 * Kingdom's Depths: a 1130-word pixel program of REDs) was taken to have no
 * global memory, could not store on the GPU, and every one of its draws
 * was shaded on the CPU: 0.6 fps. */
static bool pixel_store_op(uint16_t op, bool pixel) {
  return op == SM_OP_STG || (pixel && sm_is_global_atomic(op));
}

static const Raster3d_Program *program_globals(const Sm_Program *program) {
  Raster3d_Program *p = (Raster3d_Program *)((uint8_t *)(uintptr_t)program - offsetof(Raster3d_Program, program));
  if (p->globals_state == RASTER_GLOBALS_UNKNOWN) {
    p->globals_state = RASTER_GLOBALS_NONE;
    const bool pixel = program->header.stage == SM_STAGE_PIXEL;
    if (wgsl_reads_globals(program) || (pixel && program->global_atomics)) {
      static Wgsl_Globals found; /* draws are prepared on one thread */
      const bool ok = pixel ? wgsl_find_pixel_globals(program, &found) : wgsl_find_globals(program, &found);
      p->globals_state = ok ? RASTER_GLOBALS_FOUND : RASTER_GLOBALS_REFUSED;
      p->global_count = ok ? (uint8_t)found.count : 0u;
      p->stores_traced = ok;
      for (uint32_t pc = 0; pc < program->word_count; pc++)
        if (pixel_store_op(program->insns[pc].op, pixel) && found.buffer_of[pc] == 0xffu) p->stores_traced = false;
      for (uint32_t k = 0; k < p->global_count; k++) {
        p->global_slot[k] = found.slot[k];
        p->global_offset[k] = found.offset[k];
      }
    }
  }
  return p->globals_state == RASTER_GLOBALS_NONE ? NULL : p;
}

/* What `program`'s image instructions are, worked out at its first
 * stores-only draw (one thread prepares draws). */
static Raster3d_Program *program_image(const Sm_Program *program) {
  Raster3d_Program *p = (Raster3d_Program *)((uint8_t *)(uintptr_t)program - offsetof(Raster3d_Program, program));
  if (p->image_state != RASTER_IMAGE_UNKNOWN) return p;
  p->image_reduces = p->image_other_access = false;
  p->image_other_stores = program->global_atomics;
  bool one = !wgsl_reads_globals(program) && !program->global_atomics, found = false;
  for (uint32_t pc = 0; pc < program->word_count; pc++) {
    const Sm_Insn *in = &program->insns[pc];
    if (in->op == SM_OP_STG || in->op == SM_OP_ST || in->op == SM_OP_SUST || in->op == SM_OP_SUATOM) p->image_other_stores = true;
    if (!sm_is_surface_op(in->op)) continue;
    if (in->op == SM_OP_SURED) p->image_reduces = true;
    else p->image_other_access = true;
    Sm_Image_Store store;
    uint32_t slot = 0, offset = 0;
    if (!sm_image_store(in, &store) || !wgsl_trace_handle(program, pc, &slot, &offset) ||
        (found && (slot != p->image_slot || offset != p->image_offset))) {
      one = false;
      continue;
    }
    p->image_slot = (uint8_t)slot;
    p->image_offset = offset;
    found = true;
  }
  p->image_state = one && found ? RASTER_IMAGE_ONE : RASTER_IMAGE_NONE;
  log_info("[gpu] pixel program %llx stores to an image: %s", (unsigned long long)program->address,
           p->image_state == RASTER_IMAGE_ONE ? "can be a GPU image pass" : "not a form a GPU image pass has");
  return p;
}

/* Each storage buffer the vertex program reads: NVN's descriptor in the
 * constant buffer is {address low, address high, size}. Too large or
 * unbound buffers keep the vertices on the CPU (env_global_read). */
/* Whether a buffer of `count` has pages a GPU draw or dispatch wrote (the
 * guest copy is stale): its program reads the mirrors (window mode). */
static bool globals_resident(uint32_t count, const uint64_t *base, const uint32_t *size) {
  for (uint32_t k = 0; k < count; k++) {
    uint32_t id = 0, offset = 0;
    if (gpu_mirror_resident(base[k], size[k], 0, &id, &offset)) return true;
  }
  return false;
}

/* The buffers' bytes, up to the most a draw's window has, are read from mirrors or copied. */
static void globals_elsewhere(const Draw_Context *ctx, uint32_t count, const uint64_t *base, const uint32_t *size) {
  for (uint32_t k = 0; g_vpool_out_count && k < count; k++)
    stream_out_elsewhere(ctx->r, ctx->mem, base[k], size[k] < GPU_MIRROR_WINDOW_BYTES ? size[k] : GPU_MIRROR_WINDOW_BYTES,
                         false, "a draw's storage buffer");
}

static uint64_t g_vs_cpu_globals;

/* A draw's global buffer bytes from its descriptor's size word. A program
 * reading a raw pointer from a constant buffer of its own has no size
 * word: the word after the pointer is other data (Tears of the Kingdom's
 * Depths terrain reads c6 = {pointer, packed fields}, "270 MB", more than
 * its mapping holds). Refused, its 5 million triangles a frame were shaded
 * on the CPU (0.5 fps). A size too large to mirror and past its mapping
 * is no size: up to GPU_UNSIZED_GLOBAL_BYTES of the mapping (the
 * terrain's reads stay within 1 MB of the pointer). Other sizes are kept,
 * 0 (an unbound buffer) too. Not a whole mirror's worth: every terrain
 * tile has its own pointer, and 4 MB windows from pointers a few MB apart
 * cannot share a mirror - the 32 filled and were evicted and re-uploaded
 * every frame. Half that merges pointers within 2 MB. */
#define GPU_UNSIZED_GLOBAL_BYTES (GPU_MIRROR_WINDOW_BYTES / 2u)
static uint32_t global_buffer_bytes(const Gpu_Memory *mem, uint64_t base, uint32_t size) {
  if (!base || !mem->extent || size <= GPU_MIRROR_WINDOW_BYTES) return size;
  const uint64_t mapped = mem->extent(mem->user, base);
  if (size <= mapped) return size;
  return (uint32_t)(mapped < GPU_UNSIZED_GLOBAL_BYTES ? mapped : GPU_UNSIZED_GLOBAL_BYTES);
}

static bool gpu_plan_globals(Draw_Context *ctx, Gpu_Draw *g, uint64_t *words) {
  g->global_count = 0;
  const Raster3d_Program *found = program_globals(ctx->vs);
  if (!found) return true;
  if (found->globals_state != RASTER_GLOBALS_FOUND) {
    if (!g_vs_cpu_globals++) {
      static Wgsl_Globals why; /* the analysis again, for its reason (logged once) */
      (void)wgsl_find_globals(ctx->vs, &why);
      log_warn("[gpu] vertices on the CPU: program %llx reads global memory through addresses not traced to a "
               "constant buffer (%s)", (unsigned long long)ctx->vs->address, why.why[0] ? why.why : "?");
    }
    return false;
  }
  uint64_t total = 0;
  for (uint32_t k = 0; k < found->global_count; k++) {
    const uint64_t at = ctx->cbuf_address[0][found->global_slot[k]];
    uint32_t desc[3];
    if (!at || !ctx->mem->read(ctx->mem->user, at + found->global_offset[k], desc, sizeof(desc))) return false;
    g->global_base[k] = (uint64_t)desc[0] | (uint64_t)desc[1] << 32;
    g->global_size[k] = global_buffer_bytes(ctx->mem, g->global_base[k], desc[2]);
  }
  /* GPU-written memory, or more than a draw's data can copy: read from
   * mirrors (synced from guest memory a page at a time), nothing copied.
   * Tears of the Kingdom's skinned meshes read a 1.4 MB buffer - copied,
   * their vertices were shaded on the CPU (gigabytes a second). */
  uint64_t copied = 0;
  for (uint32_t k = 0; k < found->global_count; k++) copied += ((uint64_t)g->global_size[k] + 7u) & ~(uint64_t)3u;
  globals_elsewhere(ctx, found->global_count, g->global_base, g->global_size);
  g->vs_windows = copied > GPU_GLOBAL_BYTES || globals_resident(found->global_count, g->global_base, g->global_size);
  for (uint32_t k = 0; k < found->global_count; k++) {
    const uint32_t size = g->global_size[k];
    total += ((uint64_t)size + 7u) & ~(uint64_t)3u;
    if (!g->global_base[k] || !size || (g->vs_windows ? size > GPU_MIRROR_WINDOW_BYTES : total > GPU_GLOBAL_BYTES)) {
      g->vs_windows = false;
      if (!g_vs_cpu_globals++)
        log_warn("[gpu] vertices on the CPU: program %llx: global buffer of %u bytes at 0x%llx (c%u[0x%x])",
                 (unsigned long long)ctx->vs->address, size, (unsigned long long)g->global_base[k],
                 found->global_slot[k], found->global_offset[k]);
      return false;
    }
  }
  g->global_count = found->global_count;
  if (!g->vs_windows) *words += total / 4u;
  return true;
}

/* The pixel program's storage buffers, as gpu_plan_globals; they share
 * GPU_GLOBAL_BYTES with the vertex program's. False keeps the draw
 * untranslated (the reason is logged once per program). */
static uint64_t g_ps_globals_refused;

static bool gpu_plan_pixel_globals(Draw_Context *ctx, Gpu_Draw *g, bool stores) {
  g->ps_global_count = 0;
  g->ps_windows = false;
  const Raster3d_Program *found = program_globals(ctx->ps);
  if (!found || found->globals_state != RASTER_GLOBALS_FOUND) return !stores; /* the translation reports it */
  /* Only atomics (no LDG / STG): outside window mode they are dropped, so
   * nothing to copy - as before they were traced. */
  if (!stores && !wgsl_reads_globals(ctx->ps)) return true;
  uint64_t total = 0;
  if (!g->vs_windows)
    for (uint32_t k = 0; k < g->global_count; k++) total += ((uint64_t)g->global_size[k] + 7u) & ~(uint64_t)3u;
  for (uint32_t k = 0; k < found->global_count; k++) {
    const uint64_t at = ctx->cbuf_address[1][found->global_slot[k]];
    uint32_t desc[3];
    if (!at || !ctx->mem->read(ctx->mem->user, at + found->global_offset[k], desc, sizeof(desc))) return false;
    g->ps_global_base[k] = (uint64_t)desc[0] | (uint64_t)desc[1] << 32;
    g->ps_global_size[k] = global_buffer_bytes(ctx->mem, g->ps_global_base[k], desc[2]);
  }
  /* Stores, or GPU-written memory: its mirrors (window mode). */
  globals_elsewhere(ctx, found->global_count, g->ps_global_base, g->ps_global_size);
  const bool windows = stores || globals_resident(found->global_count, g->ps_global_base, g->ps_global_size);
  for (uint32_t k = 0; k < found->global_count; k++) {
    const uint32_t size = g->ps_global_size[k];
    total += ((uint64_t)size + 7u) & ~(uint64_t)3u;
    if (!g->ps_global_base[k] || !size || (windows ? size > GPU_MIRROR_WINDOW_BYTES : total > GPU_GLOBAL_BYTES)) {
      if (g->ps_global_base[k] && size)
        log_limit(LOG_LIMIT_GLOBAL_BUFFER, "pixel program %llx is not drawn: a storage buffer of %u bytes at %llx, %llu with the others",
                  (unsigned long long)ctx->ps->address, size, (unsigned long long)g->ps_global_base[k], (unsigned long long)total);
      if (!g_ps_globals_refused++)
        log_warn("[gpu] pixel program %llx not drawn: its global buffer of %u bytes at 0x%llx (c%u[0x%x]) does not fit",
                 (unsigned long long)ctx->ps->address, size, (unsigned long long)g->ps_global_base[k],
                 found->global_slot[k], found->global_offset[k]);
      return false;
    }
  }
  g->ps_global_count = found->global_count;
  g->ps_windows = windows;
  return true;
}

/* Colour draws whose pixel program also stores (STG) store on the GPU,
 * through writable mirrors, when their targets are at most this many texels
 * a side: Tears of the Kingdom's weapon icons (144x144) store each tile's
 * light-class record from the G-buffer pass, and the lighting pass reads
 * them; dropped, every icon tile was culled and the weapons drew unlit.
 * The scene-sized ones (320x180 up to 1280x720) are not enabled: turning
 * them all on faulted an M1's GPU once (2026-12-04, docs/NEXT.md section
 * 5), and their stores have no reader known to be wrong without them. */
#define GPU_COLOUR_STORES_MAX_SIDE 256u

/* VOLAND_LOG_PS_STORES=1 (diagnostics): each pixel program that stores to
 * memory, once - its targets' size, where its stores go (GPU mirrors, or
 * dropped: a colour draw over GPU_COLOUR_STORES_MAX_SIDE) and its buffers.
 * Guest code reading what such a program stored sees nothing on the GPU
 * path (no write-back). */
#define PS_STORES_LOGGED_MAX 256u
static void log_pixel_stores(const Draw_Context *ctx, const Gpu_Draw *g, bool stores_only, bool colour_stores) {
  static int on = -1;
  static uint64_t seen[PS_STORES_LOGGED_MAX];
  static uint32_t seen_count;
  if (on < 0) on = getenv("VOLAND_LOG_PS_STORES") != NULL;
  if (!on) return;
  for (uint32_t i = 0; i < seen_count; i++)
    if (seen[i] == ctx->ps->address) return;
  if (seen_count < PS_STORES_LOGGED_MAX) seen[seen_count++] = ctx->ps->address;
  char line[512];
  int at = snprintf(line, sizeof(line), "[gpu] pixel stores: program %llx, %ux%u, %s, %u buffer(s):",
                    (unsigned long long)ctx->ps->address, g->width, g->height,
                    stores_only ? "stores-only (GPU mirrors)" : colour_stores ? "colour + stores (GPU mirrors)"
                                                                              : "colour, stores DROPPED",
                    g->ps_global_count);
  for (uint32_t k = 0; k < g->ps_global_count && at > 0 && at < (int)sizeof(line); k++)
    at += snprintf(line + at, sizeof(line) - (size_t)at, " 0x%llx+%u", (unsigned long long)g->ps_global_base[k],
                   g->ps_global_size[k]);
  log_info("%s", line);
}

/* Whether a draw's pixel program can store on the GPU: every STG traced
 * to a buffer, each buffer bound and small enough to mirror. */
static uint64_t g_stores_cpu_logged;
static uint64_t g_vs_window_shared; /* draws whose vertex stage lost its mirrors to the pixel program's writes */

static bool gpu_stores_fit(Draw_Context *ctx) {
  const Raster3d_Program *found = program_globals(ctx->ps);
  if (!found || found->globals_state != RASTER_GLOBALS_FOUND || !found->stores_traced) {
    if (!g_stores_cpu_logged++)
      log_warn("[gpu] pixel program %llx cannot store on the GPU: its stores are not all traced to a buffer",
               (unsigned long long)ctx->ps->address);
    return false;
  }
  for (uint32_t k = 0; k < found->global_count; k++) {
    const uint64_t at = ctx->cbuf_address[1][found->global_slot[k]];
    uint32_t desc[3] = {0, 0, 0};
    if (!at || !ctx->mem->read(ctx->mem->user, at + found->global_offset[k], desc, sizeof(desc))) return false;
    if (!(desc[0] | desc[1]) || !desc[2] || desc[2] > GPU_MIRROR_WINDOW_BYTES) {
      if (!g_stores_cpu_logged++)
        log_warn("[gpu] pixel program %llx cannot store on the GPU: buffer c%u[0x%x] of %u bytes at 0x%llx",
                 (unsigned long long)ctx->ps->address, found->global_slot[k], found->global_offset[k], desc[2],
                 (unsigned long long)((uint64_t)desc[0] | (uint64_t)desc[1] << 32));
      return false;
    }
  }
  return true;
}

/* Words the pixel program's storage buffers will take in the draw's data
 * (gpu_plan_pixel_globals plans them later): its descriptors' sizes. */
static uint64_t pixel_global_words(Draw_Context *ctx) {
  const Raster3d_Program *found = program_globals(ctx->ps);
  if (!found || found->globals_state != RASTER_GLOBALS_FOUND || !wgsl_reads_globals(ctx->ps)) return 0;
  uint64_t words = 0;
  for (uint32_t k = 0; k < found->global_count; k++) {
    const uint64_t at = ctx->cbuf_address[1][found->global_slot[k]];
    uint32_t desc[3] = {0, 0, 0};
    if (at) (void)ctx->mem->read(ctx->mem->user, at + found->global_offset[k], desc, sizeof(desc));
    words += (uint64_t)desc[2] / 4u + 2u;
  }
  return words;
}

/* Copies global buffers into the draw's data at `*words`, filling their
 * descriptor words at `table` (WGSL_DRAW_GLOBALS / _PS_GLOBALS): each
 * buffer's bytes and a word of slack (gword reads two words at an
 * unaligned address). */
/* Each global buffer's copy goes to the pool (read through `scratch`, one
 * word past its end for unaligned reads); its table entry has the offset. */
static void gpu_copy_globals(Draw_Context *ctx, uint32_t *data, uint32_t *scratch, uint32_t table, uint32_t key,
                             uint32_t count, const uint64_t *base, const uint32_t *size) {
  for (uint32_t k = 0; k < count; k++) {
    uint32_t *at = data + table + WGSL_GLOBAL_WORDS * k;
    at[0] = (uint32_t)base[k];
    at[1] = (uint32_t)(base[k] >> 32);
    at[2] = size[k];
    const uint32_t n = (size[k] + 3u) / 4u + 1u;
    Raster3d *r = ctx->r;
    Cbuf_Held *held = &g_globals_held[key + k - GPU_POOL_KEY_VS_GLOBALS];
    /* Read already this submission, and the key's chunk still from that read. */
    if (__atomic_load_n(&held->va, __ATOMIC_RELAXED) == base[k] && held->size == size[k] &&
        held->submission == r->submission && r->gpu_pool_last[key + k].source == held->reads + 1u &&
        r->gpu_pool_last[key + k].epoch == r->gpu_pool_epoch && r->gpu_pool_last[key + k].words == n) {
      r->gpu_stats.globals_held_bytes += size[k];
      at[3] = r->gpu_pool_last[key + k].at * 4u;
      continue;
    }
    __atomic_store_n(&held->va, 0u, __ATOMIC_RELAXED);
    held->reads++;
    memset(scratch, 0, (size_t)n * 4u);
    if (!ctx->mem->read(ctx->mem->user, base[k], scratch, size[k]))
      memset(scratch, 0, (size_t)n * 4u); /* unreadable: the loads read zeros */
    at[3] = gpu_pool_put(r, key + k, scratch, n) * 4u;
    r->gpu_pool_last[key + k].source = held->reads + 1u;
    held->size = size[k];
    held->submission = r->submission;
    __atomic_store_n(&held->va, base[k], __ATOMIC_RELAXED);
  }
}

/* Window mode's table words: each buffer's base, size and byte offset in
 * its mirror (created and synced as needed; g->window_id). A later buffer's
 * mirror may replace an earlier overlapping one, so the ids hold once a pass
 * over the buffers of both stages changed none. False: one cannot be mirrored,
 * or they keep replacing each other's. */
static bool gpu_window_globals(Raster3d *r, const Gpu_Memory *mem, Gpu_Draw *g, uint32_t *data) {
  for (uint32_t pass = 0; pass <= 2u * WGSL_MAX_GLOBALS; pass++) {
    const uint64_t before = gpu_mirror_changes();
    for (uint32_t stage = 0; stage < 2u; stage++) {
      const bool on = stage ? g->ps_windows : g->vs_mode && g->vs_windows;
      const uint32_t count = stage ? g->ps_global_count : g->global_count;
      const uint64_t *base = stage ? g->ps_global_base : g->global_base;
      const uint32_t *size = stage ? g->ps_global_size : g->global_size;
      const uint32_t table = stage ? WGSL_DRAW_PS_GLOBALS : WGSL_DRAW_GLOBALS;
      for (uint32_t k = 0; on && k < count; k++) {
        uint32_t offset = 0;
        const uint32_t id = gpu_mirror_window(r->gpu, mem, base[k], size[k], r->submission, &offset);
        if (!id) return false;
        uint32_t *at = data + table + WGSL_GLOBAL_WORDS * k;
        at[0] = (uint32_t)base[k];
        at[1] = (uint32_t)(base[k] >> 32);
        at[2] = size[k];
        at[3] = offset;
        g->window_id[stage][k] = id;
      }
    }
    if (before == gpu_mirror_changes()) return true;
  }
  return false;
}

/* Which of a storing pixel program's buffers lie in the mirror of an
 * earlier one (Wgsl_Program_Desc.window_shares), from g->window_id. */
static void gpu_window_shares(const Gpu_Draw *g, uint8_t shares[WGSL_MAX_GLOBALS]) {
  memset(shares, 0, WGSL_MAX_GLOBALS);
  for (uint32_t k = 1; g->ps_window_writes && k < g->ps_global_count; k++)
    for (uint32_t j = 0; j < k && !shares[k]; j++)
      if (g->window_id[1][j] == g->window_id[1][k]) shares[k] = (uint8_t)(j + 1u);
}

static bool gpu_pixel_writes(const Gpu_Draw *g, uint32_t id) {
  for (uint32_t k = 0; g->ps_window_writes && k < g->ps_global_count; k++)
    if (g->window_id[1][k] == id) return true;
  return false;
}

/* A vertex program whose constants (or global memory) are large costs a
 * copy per draw on the GPU; below one vertex per this many bytes of them
 * shading on the CPU is cheaper (2-triangle quads of a program indexing a
 * 64 KiB constant buffer). */
#define GPU_VS_BYTES_PER_VERTEX 4096u

/* VOLAND_GPU_VS_BYTES_PER_VERTEX overrides it (tuning; 0 = never small).
 * Not a speed switch yet: with 0, Tears of the Kingdom's subtitle glyphs
 * (quads indexing a large constant buffer) render garbled on the GPU path
 * (2026-11-08), and its fps did not clearly change (7.8 vs 6.2 median of 4,
 * noisy). */
static uint64_t gpu_vs_bytes_per_vertex(void) {
  static int parsed;
  static uint64_t value = GPU_VS_BYTES_PER_VERTEX;
  if (!parsed) {
    parsed = 1;
    const char *spec = getenv("VOLAND_GPU_VS_BYTES_PER_VERTEX");
    if (spec) value = strtoull(spec, NULL, 0);
    if (spec) log_info("[gpu] vertex constants per vertex before shading on the CPU: %llu bytes%s",
                       (unsigned long long)value, value ? "" : " (never)");
  }
  return value;
}
static uint64_t g_vs_cpu_small;

/* The lowest and highest vertex id the draw fetches, from its index buffer
 * where it has one; false when that cannot be read or holds only restarts. */
static bool draw_vertex_span(const Draw_Context *ctx, const Raster3d_Draw *draw, uint32_t *lo, uint32_t *hi) {
  if (draw->kind == RASTER_DRAW_ARRAYS) {
    *lo = draw->first;
    *hi = draw->first + draw->count - 1u;
    return true;
  }
  const uint32_t *regs = ctx->regs;
  const bool inline_indices = draw->kind == RASTER_DRAW_INLINE;
  const uint32_t size = inline_indices ? 4u : draw->index_size;
  if (size != 1u && size != 2u && size != 4u) return false;
  const uint64_t base = addr40(regs[REG_INDEX_BUFFER], regs[REG_INDEX_BUFFER + 1u]) + (uint64_t)draw->first * size;
  const bool restart = (regs[REG_PRIMITIVE_RESTART] & 1u) != 0;
  const uint32_t restart_value = regs[REG_PRIMITIVE_RESTART_INDEX] & (size == 4u ? UINT32_MAX : (1u << (8u * size)) - 1u);
  static uint8_t batch[INDEX_BATCH * 4u];
  static uint32_t ids[INDEX_BATCH];
  *lo = UINT32_MAX;
  *hi = 0;
  bool any = false;
  for (uint32_t done = 0; done < draw->count;) {
    const uint32_t n = draw->count - done < INDEX_BATCH ? draw->count - done : INDEX_BATCH;
    if (inline_indices) memcpy(batch, draw->inline_indices + done, (size_t)n * size);
    else if (!ctx->mem->read(ctx->mem->user, base + (uint64_t)done * size, batch, (uint64_t)n * size)) return false;
    read_indices(batch, n, size, ids);
    for (uint32_t i = 0; i < n; i++) {
      if (restart && ids[i] == restart_value) continue;
      const uint32_t id = ids[i] + regs[REG_BASE_VERTEX];
      *lo = id < *lo ? id : *lo;
      *hi = id > *hi ? id : *hi;
      any = true;
    }
    done += n;
  }
  return any;
}

typedef struct Stream_Range {
  uint64_t from, bytes;
} Stream_Range;

/* The guest memory each attribute of the draw's vertices is read from. */
static uint32_t draw_stream_ranges(const Draw_Context *ctx, const Raster3d_Draw *draw, Stream_Range range[SM_ATTR_GENERIC_COUNT]) {
  const uint32_t *regs = ctx->regs;
  const Sm_Header *h = &ctx->vs->header;
  uint32_t lo = 0, hi = 0, count = 0;
  bool spanned = false;
  for (uint32_t v = 0; v < SM_ATTR_GENERIC_COUNT; v++) {
    if (!((h->input_generic[v / 8u] >> ((v % 8u) * 4u)) & 0xfu)) continue;
    const uint32_t a = regs[REG_VERTEX_ATTRIB + v]; /* its fields: fetch_attribute */
    const uint32_t stream = a & 0x1fu;
    const uint32_t *st = regs + REG_STREAM + 4u * stream;
    Attrib_Layout layout;
    if (((a >> 6) & 1u) || !((st[0] >> 12) & 1u) || !attrib_layout((a >> 21) & 0x3fu, &layout)) continue;
    uint32_t first, last;
    if (regs[REG_STREAM_INSTANCED + stream] & 1u) {
      first = last = ctx->instance / (st[3] ? st[3] : 1u) + regs[REG_BASE_INSTANCE];
    } else {
      if (!spanned && !draw_vertex_span(ctx, draw, &lo, &hi)) return 0;
      spanned = true;
      first = lo;
      last = hi;
    }
    const uint32_t stride = st[0] & 0xfffu;
    range[count].from = addr40(st[1], st[2]) + (uint64_t)first * stride;
    range[count++].bytes = (uint64_t)(last - first) * stride + ((a >> 7) & 0x3fffu) + layout.bytes;
  }
  return count;
}

/* Whether the draw pulls a vertex stream from memory the GPU wrote (a
 * compute dispatch's particles): gpu_emit_record binds its mirror, while
 * the guest copy, all the CPU could read, is stale. */
static bool draw_streams_resident(const Draw_Context *ctx, const Raster3d_Draw *draw) {
  if (ctx->r->no_vertex_pull) return false; /* the guest copy either way */
  Stream_Range range[SM_ATTR_GENERIC_COUNT];
  const uint32_t count = draw_stream_ranges(ctx, draw, range);
  for (uint32_t k = 0; k < count; k++) {
    uint32_t id, offset;
    if (gpu_mirror_resident(range[k].from, range[k].bytes, 0, &id, &offset) ||
        vpool_out_owns(ctx->mem, range[k].from, range[k].bytes, false, &id))
      return true;
  }
  return false;
}

/* Whether a dispatch wrote vertices the draw reads: guest memory has old ones. */
static bool draw_streams_in_pool(const Draw_Context *ctx, const Raster3d_Draw *draw) {
  if (!g_vpool_out_count) return false;
  Stream_Range range[SM_ATTR_GENERIC_COUNT];
  const uint32_t count = draw_stream_ranges(ctx, draw, range);
  uint32_t writer;
  for (uint32_t k = 0; k < count; k++)
    if (vpool_out_owns(ctx->mem, range[k].from, range[k].bytes, false, &writer)) return true;
  return false;
}

/* The draw's vertices are fetched from guest memory after all. */
static void draw_streams_elsewhere(const Draw_Context *ctx, const Raster3d_Draw *draw, bool passing, const char *reader) {
  if (!g_vpool_out_count) return;
  Stream_Range range[SM_ATTR_GENERIC_COUNT];
  const uint32_t count = draw_stream_ranges(ctx, draw, range);
  for (uint32_t k = 0; k < count; k++) stream_out_elsewhere(ctx->r, ctx->mem, range[k].from, range[k].bytes, passing, reader);
}

/* Above this many vertices a draw keeps the GPU's vertex stage and does
 * without the user clip planes that stage cannot take: interpreted, they
 * would cost milliseconds (Tears of the Kingdom's Depths terrain, 5
 * million triangles a frame on the CPU, ran at 0.5 fps). */
#define GPU_CPU_CLIP_VERTICES 4096u

static void gpu_choose_vertex_stage(Draw_Context *ctx, Raster_State *rs, const Raster3d_Draw *draw) {
  Gpu_Draw *g = &g_gpu_draw;
  const uint32_t topology = draw->topology, vertex_count = draw->count;
  if (ctx->r->cpu_vertices) return;
  Raster3d_Gpu_Stats *st = &ctx->r->gpu_stats;
  /* One-pixel points draw as WebGPU's point list; larger ones stay quads
   * shaded on the CPU (draw_point). On the CPU a program sampling what
   * the GPU drew reads stale guest copies (Tears of the Kingdom measures
   * its scene's brightness with 25 such points). */
  bool points = topology == TOPOLOGY_POINTS && f32(ctx->regs[REG_POINT_SIZE]) <= 1.0f;
  bool resident = false; /* its streams, where that decides the stage */
  if (points && (rs->program_point_size || ctx->ps->reads_point_coord)) {
    /* Sized by the program, or with coordinates across them: quads too -
     * but not for a program whose inputs may be the GPU's, as above. */
    resident = draw_streams_resident(ctx, draw);
    points = resident || ctx->vs->texture_pc_count > 0 || wgsl_reads_globals(ctx->vs);
    if (points && !g_vs_list_points++)
      log_warn("[gpu] vertex program %llx reads memory, textures or vertices the GPU wrote: its points are drawn one pixel large",
               (unsigned long long)ctx->vs->address);
  }
  if (!vs_topology(topology) && !points) {
    st->cpu_vs_topology++;
    if (!g_vs_cpu_topology++) log_warn("[gpu] vertices on the CPU: topology %u", topology);
    return;
  }
  /* User clip planes clip on the GPU: a cull plane, or no room to pass the
   * distances, leaves them to the CPU's clipper - not for a program whose
   * inputs may be the GPU's, as above, or a large mesh: those go without. */
  uint8_t clip_planes = rs->clip_planes;
  const uint32_t passed = g->locations + (points ? 1u : 0u), most = gpu_max_varyings(ctx->r);
  const uint32_t room = most > passed ? most - passed : 0u;
  if (rs->cull_planes || WGSL_CLIP_VECTORS(clip_planes) > room) {
    const bool few = vertex_count <= GPU_CPU_CLIP_VERTICES;
    resident = resident || (few && draw_streams_resident(ctx, draw));
    const bool on_cpu = few && !resident && !ctx->vs->texture_pc_count && !wgsl_reads_globals(ctx->vs);
    static bool logged[2];
    if (!logged[on_cpu]) {
      logged[on_cpu] = true;
      log_warn("[gpu] vertex program %llx: user cull planes 0x%x, clip planes 0x%x, %u varyings, %u vertices: %s",
               (unsigned long long)ctx->vs->address, rs->cull_planes, clip_planes, g->locations, vertex_count,
               on_cpu ? "vertices on the CPU" : "on the GPU, not culled, clipped at the planes that fit");
    }
    if (on_cpu) return;
    for (uint32_t k = SM_CLIP_PLANES; WGSL_CLIP_VECTORS(clip_planes) > room; k--) clip_planes &= (uint8_t)~(1u << (k - 1u));
  }
  /* Both stages' constant buffers must fit the GPU's data window. */
  uint64_t words = WGSL_DRAW_CONSTANT_WORDS + 2u;
  for (uint32_t s = 0; s < SM_CBUF_SLOTS; s++) {
    if (ctx->env[0].cbuf[s]) words += ctx->env[0].cbuf_size[s] / 4u;
    if (ctx->env[1].cbuf[s]) words += ctx->env[1].cbuf_size[s] / 4u;
  }
  if (ctx->vs->uses_bindless_textures) { /* its handles need a shaded probe: the CPU path */
    st->cpu_vs_bindless++;
    return;
  }
  if (!gpu_plan_globals(ctx, g, &words)) {
    st->cpu_vs_globals++;
    return;
  }
  uint64_t vs_words = 0;
  for (uint32_t s = 0; s < SM_CBUF_SLOTS; s++)
    if (ctx->env[0].cbuf[s]) vs_words += cbuf_words_read(ctx->vs, &ctx->env[0], s);
  for (uint32_t k = 0; k < g->global_count; k++) vs_words += g->global_size[k] / 4u;
  const uint64_t per_vertex = gpu_vs_bytes_per_vertex();
  /* Not for a program sampling textures or reading GPU-written memory: on
   * the CPU it would read stale guest copies of what the GPU drew (Tears
   * of the Kingdom's light-tile quads sample its 320x180 depth bounds). */
  const bool reads_gpu = ctx->vs->texture_pc_count > 0 || g->vs_windows || resident;
  if (per_vertex && !reads_gpu && vs_words * 4u > (uint64_t)vertex_count * per_vertex &&
      !(g_vpool_out_count && draw_streams_resident(ctx, draw))) { /* asked last: it may read every index */
    st->cpu_vs_small++;
    if (!g_vs_cpu_small++)
      log_warn("[gpu] vertices on the CPU: %u vertices, %llu bytes of vertex constants", vertex_count,
               (unsigned long long)vs_words * 4u);
    return;
  }
  /* Room for the pixel program's global buffers (planned later). */
  words += pixel_global_words(ctx);
  if (words > GPU_DATA_WINDOW_WORDS) {
    st->cpu_vs_window++;
    if (!g_vs_cpu_window++) log_warn("[gpu] vertices on the CPU: constant buffers of %llu words", (unsigned long long)words);
    return;
  }
  Wgsl_Program_Desc *d = &g->vs_desc;
  program_desc(ctx->r, ctx->vs, &ctx->env[0], d);
  /* Texture bindings come with the pixel program's (gpu_prepare_textures). */
  wgsl_clear_bindings(d, ctx->vs);
  d->texture_count = 0;
  d->hw_sample_mask = 0;
  d->hw_cube_mask = 0;
  d->cube_array_mask = 0;
  d->planar_mask = 0;
  d->folded_mask = 0;
  d->varying_count = g->locations;
  d->flat_mask = g->flat_mask;
  memset(d->perspective, 0, sizeof(d->perspective));
  memset(d->output_word, 0xff, sizeof(d->output_word));
  for (uint32_t l = 0; l < g->locations; l++) {
    for (uint32_t c = 0; c < 4u; c++) {
      const uint32_t word = 4u * g->location_vector[l] + c;
      const uint8_t i = g->varying_index[word];
      if (i == 0xffu) continue;
      d->output_word[l][c] = (uint16_t)(SM_ATTR_GENERIC / 4u + word);
      if (rs->varyings.interp[i] == SM_INTERP_PERSPECTIVE) d->perspective[l] |= (uint8_t)(1u << c);
    }
  }
  g->input_count = d->input_count;
  for (uint32_t v = 0; v < SM_ATTR_GENERIC_COUNT; v++)
    if (d->input_location[v] < d->input_count) g->input_vector[d->input_location[v]] = (uint8_t)v;
  d->global_windows = g->vs_windows;
  d->clip_planes = clip_planes;
  d->clip_varyings = clip_planes && !(ctx->r->gpu_compression & GPU_DEVICE_CLIP_DISTANCES);
  uint32_t id = GPU_SHADER_FAILED;
  if (!ctx->r->no_vertex_pull && gpu_pull_plan(ctx, g)) {
    d->vertex_pull = true;
    id = gpu_shader_for(ctx->r, ctx->vs, d);
    g->pull = id != GPU_SHADER_FAILED;
  }
  if (!g->pull) {
    d->vertex_pull = false;
    id = gpu_shader_for(ctx->r, ctx->vs, d);
    st->unpulled_draws++;
  }
  if (id == GPU_SHADER_FAILED) return;
  g->vs_mode = true;
  if (d->clip_varyings) { /* the pixel program discards behind the planes */
    g->desc.clip_varyings = true;
    g->desc.clip_planes = (uint8_t)((1u << (uint32_t)__builtin_popcount(clip_planes)) - 1u);
  }
  g->vs_shader_id = id;
  g->stride = 16u * (1u + g->input_count);
  /* Culling moves to the pipeline. WebGPU judges winding in framebuffer
   * coordinates (y down) - the screen space gpu_triangle's area uses. */
  g->front_face = rs->front_ccw ? GPU_FRONT_CCW : GPU_FRONT_CW;
  g->cull_mode = GPU_CULL_NONE;
  g->points = points;
  if (rs->cull) {
    if (rs->cull_face == CULL_FACE_BOTH) g->dead = true; /* nothing to draw */
    else g->cull_mode = rs->cull_face == CULL_FACE_FRONT ? GPU_CULL_FRONT : GPU_CULL_BACK;
  }
}

/* The image's bytes drawn since as a target of another format (a clear, say):
 * its own older surface goes, and gpu_surface_get carries the newer texels over. */
static void image_view_supersede(Raster3d *r, const Surface_Desc *d) {
  const Raster3d_Gpu_Surface *newest = gpu_surface_at(r, d->address, 0);
  if (!newest || newest->format == d->format || !surface_same_bytes(newest, d)) return;
  for (uint32_t at = r->gpu_surface_head[surface_bucket(d->address)]; at; at = r->gpu_surface_next[at - 1u]) {
    const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[at - 1u];
    if (s->in_use && !s->depth && s->address == d->address && s->format == d->format && s->width == d->width &&
        s->height == d->height) {
      gpu_surface_drop(r, at - 1u);
      return;
    }
  }
}

static bool gpu_draw_begin(Draw_Context *ctx, Raster_State *rs, const Raster3d_Draw *draw) {
  Raster3d *r = ctx->r;
  Gpu_Draw *g = &g_gpu_draw;
  memset(g, 0, offsetof(Gpu_Draw, desc));
  g->ids_from = UINT32_MAX; /* every id the record holds is in g_gpu_indices */
  g->start_tick = r->tick;
  const uint32_t *regs = ctx->regs;
  const uint32_t select = regs[REG_CT_SELECT];
  for (uint32_t i = 0; i < rs->target_count; i++) {
    if (!rs->targets[i].surface && !rs->stores_only && !rs->targets[i].unexported_mask) continue;
    Surface_Desc d;
    if (!color_target_desc(r, regs, (select >> (4u + 3u * i)) & 7u, &d)) continue;
    if (rs->image_pass && d.address == rs->image.address) { /* one view would drop the other's texture */
      static bool logged;
      if (!logged) log_warn("[gpu] image pass %llx: its image at 0x%llx is also its colour target",
                            (unsigned long long)ctx->ps->address, (unsigned long long)d.address);
      logged = true;
      return false;
    }
    if (g->width && (d.width != g->width || d.height != g->height)) {
      log_debug("[gpu] draw target %u is %ux%u, not %ux%u: left out", i, d.width, d.height, g->width, g->height);
      continue;
    }
    Raster3d_Gpu_Surface *s = rs->image_pass ? gpu_surface_attach(r, &d, ctx->mem) : gpu_surface_get(r, &d, ctx->mem, true);
    g->width = d.width;
    g->height = d.height;
    g->target_id[i] = s->id;
    g->target_format[i] = s->gpu_format;
    g->target_no_alpha[i] = format_lacks_alpha(d.format);
    g->target_unexported[i] = !rs->image_pass && !rs->targets[i].surface && rs->targets[i].unexported_mask;
  }
  if (rs->depth) {
    Surface_Desc zd;
    /* A depth buffer of another size than the colour targets is legal on
     * the console (the pass covers their overlap): Tears of the Kingdom's
     * weapon icons draw 144x144 colour over a 160x144 depth buffer, Breath
     * of the Wild's sun shafts 96x45 over 80x45. The draw keeps the colour
     * size; the consumer tests against the depth buffer's corner and draws
     * only where both are (gpu-executor.ts, depth proxies). */
    if (zeta_desc(r, regs, &zd)) {
      Raster3d_Gpu_Surface *s = gpu_surface_get(r, &zd, ctx->mem, true);
      if (!g->width) {
        g->width = zd.width;
        g->height = zd.height;
      }
      g->depth_writes = rs->depth_write || rs->stencil;
      if (g->depth_writes) s->changed = s->written;
      g->depth_id = s->id;
      g->depth_format = s->gpu_format;
    }
  }
  if (!g->width) return false;
  if (rs->image_pass) { /* loaded: texels the draw does not store to stay */
    image_view_supersede(r, &rs->image);
    Raster3d_Gpu_Surface *s = gpu_surface_get(r, &rs->image, ctx->mem, true);
    if (program_image(ctx->ps)->image_reduces) s->image_reduced = true;
    g->image_id = s->id;
    g->image_row_bytes =
        (rs->image.width * rs->image.bytes_per_pixel + GPU_IMAGE_ROW_ALIGN - 1u) & ~(GPU_IMAGE_ROW_ALIGN - 1u);
  }
  /* Varying locations: each generic vector the pixel program reads. */
  memset(g->varying_index, 0xff, sizeof(g->varying_index));
  for (uint32_t i = 0; i < rs->varyings.count; i++) g->varying_index[rs->varyings.word[i]] = (uint8_t)i;
  program_desc(r, ctx->ps, &ctx->env[1], &g->desc);
  g->desc.subgroups = (r->gpu_compression & GPU_DEVICE_SUBGROUPS) != 0;
  for (uint32_t v = 0; v < SM_ATTR_GENERIC_COUNT; v++) {
    const uint8_t loc = g->desc.varying_location[v];
    if (loc != 0xffu && loc < WGSL_MAX_VARYINGS) g->location_vector[loc] = (uint8_t)v;
  }
  g->locations = g->desc.varying_count;
  g->flat_mask = g->desc.flat_mask;
  g->stride = GPU_VERTEX_HEADER_BYTES + 16u * g->locations;
  g->active = true;
  gpu_vertex_map_reset();
  gpu_choose_vertex_stage(ctx, rs, draw);
  if (!g->vs_mode || !g->pull) draw_streams_elsewhere(ctx, draw, false, "a draw with its vertices fetched on the CPU");
  if (draw->topology == TOPOLOGY_POINTS && ctx->ps->reads_point_coord && (regs[REG_POINT_SPRITE] & 1u)) {
    if (g->vs_mode) {
      g->desc.point_coord = WGSL_POINT_COORD_CENTRE;
    } else if (g->desc.varying_count < gpu_max_varyings(r)) { /* one more varying, as any other (gpu_put_vertex) */
      g->location_vector[g->desc.varying_count] = (uint8_t)(POINT_COORD_WORD / 4u);
      g->desc.point_coord = (uint8_t)++g->desc.varying_count;
      g->locations = g->desc.varying_count;
      g->stride = GPU_VERTEX_HEADER_BYTES + 16u * g->locations;
    }
  }
  if (rs->stencil && !rs->no_faces) {
    Stencil_Values v;
    g->stencil_split = !rs->cull && !stencil_values_merged(rs, &v);
    g->stencil_face = rs->cull && rs->cull_face == CULL_FACE_FRONT ? 1u : 0u;
  }
  return true;
}

/* Mip levels of the GPU texture `id` (a render target has one). */
/* Layers of the GPU texture `id` (diagnostics; a surface: 1). */
static uint32_t gpu_texture_layers_of(const Raster3d *r, const Raster3d_Gpu_Surface *surface, uint32_t id) {
  if (surface || !id) return 1u;
  for (uint32_t i = 0; i < r->texture_slots; i++)
    if (r->textures[i].valid && r->textures[i].gpu_id == id) return r->textures[i].gpu_layers;
  return 0u;
}

/* Runs the pixel program once (one lane, at a vertex) to learn which
 * texture handle each texture instruction uses - bindless handles come
 * from registers - then builds the WGSL descriptor, the shader and the
 * draw's data. */
/* The GPU shader for `program` under `desc`: translated (and sent as a
 * SHADER record) the first time, cached by the descriptor hash after.
 * GPU_SHADER_FAILED when it does not translate. */
/* A translation this slow is logged (it stalls the GPU thread). */
#define SLOW_TRANSLATE_MS 50.0
#define MS_PER_SECOND 1000.0
#define NS_PER_MS_F 1e6
static uint32_t gpu_shader_for(Raster3d *r, const Sm_Program *program, const Wgsl_Program_Desc *desc) {
  _Static_assert((RASTER_GPU_SHADERS & (RASTER_GPU_SHADERS - 1u)) == 0, "RASTER_GPU_SHADERS is a power of two");
  const uint64_t key = wgsl_desc_hash(desc, program);
  const uint32_t slot = (uint32_t)key & (RASTER_GPU_SHADERS - 1u);
  Raster3d_Gpu_Shader *entry = NULL;
  for (uint32_t probe_i = 0; probe_i < RASTER_GPU_SHADER_PROBES; probe_i++) {
    Raster3d_Gpu_Shader *e = &r->gpu_shaders[(slot + probe_i) & (RASTER_GPU_SHADERS - 1u)];
    if (e->id == 0 || e->key == key) {
      entry = e;
      break;
    }
  }
  if (!entry) { /* a crowded run of slots: replace its first (the GPU side keeps its pipelines by id) */
    entry = &r->gpu_shaders[slot];
    entry->id = 0;
  }
  if (entry->id == 0) {
    entry->key = key;
    struct timespec from, to;
    timespec_get(&from, TIME_UTC);
    const Wgsl_Result res = wgsl_translate(program, desc, r->gpu_wgsl, GPU_WGSL_BYTES);
    timespec_get(&to, TIME_UTC);
    const double ms = (double)(to.tv_sec - from.tv_sec) * MS_PER_SECOND + (double)(to.tv_nsec - from.tv_nsec) / NS_PER_MS_F;
    if (ms >= SLOW_TRANSLATE_MS) /* the GPU thread (and the guest waiting on it) stood still that long */
      log_warn("[gpu] slow translation: %s program %llx, %u words, %zu bytes of WGSL%s, %.0f ms",
               desc->stage == SM_STAGE_VERTEX ? "vertex" : "pixel", (unsigned long long)program->address,
               program->word_count, res.ok ? res.length : 0, res.dispatch ? " (dispatch loop)" : "", ms);
    if (!res.ok) {
      if (desc->stage == SM_STAGE_VERTEX)
        log_warn("[gpu] vertex program %llx stays on the CPU: %s", (unsigned long long)program->address, res.reason);
      else
        log_warn("[gpu] pixel program %llx not translated: %s", (unsigned long long)program->address, res.reason);
      entry->id = GPU_SHADER_FAILED;
    } else {
      entry->id = gpu_new_id(r);
      const uint32_t padded = ((uint32_t)res.length + 7u) & ~7u;
      uint8_t *p = gpu_stream_begin(r->gpu, GPU_REC_SHADER, 8u + padded);
      const uint32_t head[2] = {entry->id, (uint32_t)res.length};
      memcpy(p, head, sizeof(head));
      memcpy(p + 8u, res.text, res.length);
      memset(p + 8u + res.length, ' ', padded - res.length);
      gpu_stream_end(r->gpu);
      r->gpu_stats.shaders++;
      if (res.dispatch) {
        /* Branches the translator could not structure (wgsl.c): the first few, and why. */
        if (r->gpu_stats.shaders_dispatch++ < GPU_DISPATCH_LOGS)
          log_info("[gpu] %s program %llx keeps the dispatch loop: %s", desc->stage == SM_STAGE_VERTEX ? "vertex" : "pixel",
                   (unsigned long long)program->address, res.dispatch_why);
      }
    }
  }
  return entry->id;
}

/* The words of constant buffer `slot` a program can read: none if it
 * never touches the slot, up to the last byte it can reach, or the whole
 * bound buffer when it indexes it without a clamp (cbuf_extent). An unread tail reads 0
 * in WGSL - the same as the program never reading it. */

static bool gpu_prepare_textures(Raster_State *rs, const Gpu_Probe *probe);
static bool gpu_static_probe_append(const Sm_Program *program, const Sm_Env *env, bool vertex, bool partial, Gpu_Probe *probe);
static int g_static_probe_extra = -1; /* VOLAND_STATIC_PROBE_EXTRA=0: the shaded probe alone (A/B) */

static bool gpu_prepare(Raster_State *rs, const Screen_Vertex *at, const Vertex *provoking, bool front) {
  Draw_Context *ctx = rs->ctx;
  Sm_Thread *t = rs->thread;
  sm_thread_reset_light(t, 1u);
  t->front_facing = front ? SM_ALL_LANES : 0;
  t->attr_in[SM_ATTR_POSITION / 4u + 0u][0] = u32f(at->x);
  t->attr_in[SM_ATTR_POSITION / 4u + 1u][0] = u32f(rs->lower_left ? (float)rs->surface_height - at->y : at->y);
  t->attr_in[SM_ATTR_POSITION / 4u + 2u][0] = u32f(at->z);
  t->attr_in[SM_ATTR_POSITION / 4u + 3u][0] = u32f(at->inv_w);
  t->attr_in[SM_ATTR_LAYER / 4u][0] = rs->layer;
  for (uint32_t i = 0; i < rs->varyings.count; i++) {
    const uint32_t word = rs->varyings.attribute[i];
    t->attr_in[word][0] = rs->varyings.interp[i] == SM_INTERP_CONSTANT ? provoking->varying[rs->varyings.word[i]]
                                                                       : u32f(at->varying[i]);
  }
  static Gpu_Probe probe;
  probe.count = 0;
  Sm_Env env = ctx->env[1];
  env.texture = NULL;
  env.texture_batch = gpu_probe_texture;
  env.global_read = gpu_probe_global_read;
  env.global_write = gpu_probe_global_write;
  env.surface_store = NULL; /* a probe leaves no trace, and names textures only */
  env.surface_load = NULL;
  env.surface_atomic = NULL;
  probe.resolver = &ctx->resolver;
  env.user = &probe;
  (void)sm_run(ctx->ps, &env, t);
  ctx->r->gpu_stats.probe_runs++;
  /* The one pixel shaded above reaches only its own branches' texture
   * instructions; the others' handles come from the constant buffer
   * (all but the bindless forms'), or they would read (0, 0, 0, 1) on the GPU (32 of
   * the 40 in Tears of the Kingdom's tiled-light programs). The shaded
   * ones come first, so they keep their bindings if more than
   * gpu_texture_limit are wanted. */
  if (g_static_probe_extra < 0) {
    const char *v = getenv("VOLAND_STATIC_PROBE_EXTRA");
    g_static_probe_extra = v && v[0] == '0' ? 0 : 1;
  }
  if (g_static_probe_extra) (void)gpu_static_probe_append(ctx->ps, &ctx->env[1], false, true, &probe);
  return gpu_prepare_textures(rs, &probe);
}

/* A drawing program's bindless handles, traced at its first use: Breath of
 * the Wild and Super Mario Odyssey have a TMML.B whose handle is a word of
 * a constant buffer; shading a triangle of each instance for it kept their
 * instances from merging (Breath of the Wild, Korok Forest: 1.68 million
 * merges refused where 17 thousand are). */
static const Raster3d_Program *program_handles(const Sm_Program *program) {
  Raster3d_Program *p = (Raster3d_Program *)((uint8_t *)(uintptr_t)program - offsetof(Raster3d_Program, program));
  if (p->handles_state != RASTER_HANDLES_UNKNOWN) return p;
  p->handles_state = RASTER_HANDLES_TRACED;
  p->handle_count = 0;
  for (uint32_t pc = 0; pc < program->word_count; pc++) {
    if (!sm_is_bindless_texture_op(program->insns[pc].op)) continue;
    uint32_t slot = 0, offset = 0;
    if (p->handle_count == RASTER_PROGRAM_HANDLES || !wgsl_trace_handle(program, pc, &slot, &offset)) {
      p->handles_state = RASTER_HANDLES_REFUSED;
      log_info("[gpu] program %llx: the handle of %s at %u is not a constant: found by shading a triangle",
               (unsigned long long)program->address, sm_op_name((Sm_Op)program->insns[pc].op), pc);
      break;
    }
    p->handle_pc[p->handle_count] = (uint16_t)pc;
    p->handle_slot[p->handle_count] = (uint8_t)slot;
    p->handle_offset[p->handle_count] = offset;
    p->handle_count++;
  }
  return p;
}

/* The constant-buffer word at `offset` of `slot`; 0 outside it. */
static uint32_t cbuf_word(const Sm_Env *env, uint32_t slot, uint32_t offset) {
  uint32_t word = 0;
  if (slot < SM_CBUF_SLOTS && env->cbuf[slot] && offset + sizeof(word) <= env->cbuf_size[slot])
    memcpy(&word, env->cbuf[slot] + offset, sizeof(word));
  return word;
}

/* The image of an image pass as a colour target; false: not one. */
static bool gpu_image_desc(const Draw_Context *ctx, const Raster3d_Program *p, const Raster3d_Draw *draw, const Rect *clip,
                           Surface_Desc *d) {
  if (p->image_state != RASTER_IMAGE_ONE || !image_passes()) return false;
  if (draw->instance || draw->instances > 1u) return false; /* each instance would copy the image twice */
  const Tex_Header *h = surface_header(ctx, cbuf_word(&ctx->env[1], p->image_slot, p->image_offset));
  if (!h || !h->address || h->format != TEX_FORMAT_R32 || h->data_type[0] != TEX_DATA_UINT || h->levels != 1u ||
      h->depth != 1u || (h->type != TEX_TYPE_2D && h->type != TEX_TYPE_2D_NO_MIPMAP) ||
      (h->layout != TEX_LAYOUT_BLOCK_LINEAR && h->layout != TEX_LAYOUT_PITCH) || tex_tile_padded(h))
    return false;
  if (h->width > GPU_IMAGE_PASS_MAX_SIDE || h->height > GPU_IMAGE_PASS_MAX_SIDE ||
      (uint64_t)h->width * h->height > GPU_IMAGE_PASS_MAX_TEXELS ||
      (uint64_t)(clip->x1 - clip->x0) * (uint64_t)(clip->y1 - clip->y0) > GPU_IMAGE_PASS_MAX_TEXELS)
    return false;
  memset(d, 0, sizeof(*d));
  d->address = h->address;
  d->width = h->width;
  d->height = h->height;
  d->format = RT_FORMAT_R32_UINT;
  d->bytes_per_pixel = sizeof(uint32_t);
  d->block_linear = h->layout == TEX_LAYOUT_BLOCK_LINEAR;
  if (d->block_linear) {
    d->block_height_log2 = h->block_height_log2;
    d->block_depth_log2 = h->block_depth_log2;
  } else {
    d->pitch = h->pitch;
    if (d->pitch < d->width * d->bytes_per_pixel) return false; /* rows would overlap when written back */
  }
  if (!surface_fits(ctx->r, d)) return false;
  if (p->image_reduces) return true;
  /* A plain store reaches guest memory from the CPU, where the guest and
   * views of other formats read it: on the GPU only where a SURED pass
   * keeps the image there already. */
  const Raster3d_Gpu_Surface *s = gpu_surface_at(ctx->r, d->address, d->width);
  return s && s->image_reduced && s->format == d->format && s->width == d->width && s->height == d->height;
}

static void texture_bindings_over(const Raster3d *r) {
  log_limit(LOG_LIMIT_TEXTURE_BINDINGS, "a draw or dispatch samples more than the %u textures this device binds: the others read 0",
            gpu_texture_limit(r));
}

/* A texture instruction's handle is a word of the texture constant buffer
 * at an index it names, a bindless one's (TEX.B, ...) mostly a word of a
 * constant buffer too (program_handles): the probe needs no shading, and
 * covers instructions on every path. Appends the program's texture
 * instructions to `probe`; false when a bindless handle is no constant,
 * unless `partial`: then those the trace found, and all the others.
 * `program` is a program_get one where it has bindless forms (a compute
 * program with one stays on the CPU). */
static bool gpu_static_probe_append(const Sm_Program *program, const Sm_Env *env, bool vertex, bool partial,
                                    Gpu_Probe *probe) {
  const Raster3d_Program *handles = program->uses_bindless_textures ? program_handles(program) : NULL;
  if (handles && handles->handles_state != RASTER_HANDLES_TRACED && !partial) return false;
  const uint32_t slot = env->texture_cbuf_slot;
  const bool listed = sm_texture_pcs_complete(program);
  const uint32_t n = listed ? program->texture_pc_count : program->word_count;
  for (uint32_t k = 0; k < n; k++) {
    const uint32_t pc = listed ? program->texture_pcs[k] : k;
    const Sm_Insn *in = &program->insns[pc];
    if (!sm_is_texture_op(in->op) || sm_is_bindless_texture_op(in->op)) continue;
    probe_add(probe, pc, cbuf_word(env, slot, (uint32_t)((in->raw >> 36) & 0x1fffu) * 4u), vertex);
  }
  for (uint32_t k = 0; handles && k < handles->handle_count; k++)
    probe_add(probe, handles->handle_pc[k], cbuf_word(env, handles->handle_slot[k], handles->handle_offset[k]), vertex);
  return true;
}

/* Whether the probe names more textures than a draw can bind. */
static bool probe_overflows(const Gpu_Probe *probe, uint32_t limit) {
  uint32_t handles[WGSL_MAX_TEXTURES], count = 0;
  for (uint32_t i = 0; i < probe->count; i++) {
    uint32_t b = 0;
    while (b < count && handles[b] != probe->handle[i]) b++;
    if (b < count) continue;
    if (count == limit) return true;
    handles[count++] = probe->handle[i];
  }
  return false;
}

/* A program with bindless forms that names more textures than fit is left
 * to gpu_prepare, which binds those a shaded pixel reads first: here the
 * bindless ones, listed last, would go without. */
static bool gpu_static_probe(const Draw_Context *ctx, Gpu_Probe *probe) {
  probe->count = 0;
  if (!gpu_static_probe_append(ctx->ps, &ctx->env[1], false, false, probe)) return false;
  if (!ctx->ps->uses_bindless_textures || !probe_overflows(probe, gpu_texture_limit(ctx->r))) return true;
  probe->count = 0;
  return false;
}

/* Whether the GPU vertex stage's program samples textures (its handles
 * join the draw's bindings; gpu_choose_vertex_stage keeps TEX.B on the CPU). */
static bool vs_samples_textures(const Sm_Program *vs) {
  if (sm_texture_pcs_complete(vs)) return vs->texture_pc_count > 0;
  for (uint32_t pc = 0; pc < vs->word_count; pc++)
    if (sm_is_texture_op(vs->insns[pc].op)) return true;
  return false;
}

/* A small 2D texture at a target's base whose texels are the target's
 * top-left ones whatever either's width: inside one GOB when both are
 * block linear (a texel's address there does not depend on the width),
 * else one row inside the GOB's first sector (row 0's first 16 bytes are
 * the same bytes pitch or block linear). Tears of the Kingdom samples its
 * measured brightness as a 1x1 RGBA32F pitch texture over the first texel
 * of an 8x1 target. NULL: not such a view. */
#define GOB_SECTOR_BYTES 16u
static Raster3d_Gpu_Surface *gpu_surface_corner(Raster3d *r, const Tex_Header *h) {
  uint32_t bytes = 0, bw = 0, bh = 0;
  if ((h->layout != TEX_LAYOUT_BLOCK_LINEAR && h->layout != TEX_LAYOUT_PITCH) ||
      (h->type != TEX_TYPE_2D && h->type != TEX_TYPE_2D_NO_MIPMAP) || !tex_format_info(h->format, &bytes, &bw, &bh) ||
      bw != 1u || bh != 1u)
    return NULL;
  Raster3d_Gpu_Surface *s = gpu_surface_at(r, h->address, 0);
  if (!s || s->bytes_per_pixel != bytes || h->width > s->width || h->height > s->height) return NULL;
  const uint64_t row_bytes = (uint64_t)h->width * bytes;
  const bool both_block_linear = s->block_linear && h->layout == TEX_LAYOUT_BLOCK_LINEAR;
  if (both_block_linear ? row_bytes > GOB_WIDTH_BYTES || h->height > BLOCK_LINEAR_GOB_HEIGHT
                        : row_bytes > GOB_SECTOR_BYTES || h->height != 1u)
    return NULL;
  return s;
}

/* VOLAND_HW_CUBES=0: every cube map is filtered in the shader (A/B). */
static bool hw_cubes_wanted(void) {
  static int32_t wanted = -1;
  if (wanted < 0) {
    const char *v = getenv("VOLAND_HW_CUBES");
    wanted = v && v[0] == '0' ? 0 : 1;
  }
  return wanted != 0;
}

#define TEX_FORMAT_X8B8G8R8 0x07u
/* Whether header `h` reads a target of `gpu_format` the other way about sRGB
 * than the target was drawn (GPU_BIND_OTHER_GAMMA): the conversion is the
 * header's, not the memory's. Pokemon Scarlet draws a Pokemon for its Pokedex
 * into an sRGB target and pastes the plain bytes into the page. */
static bool reads_other_gamma(uint32_t gpu_format, const Tex_Header *h) {
  if (h->format != TEX_FORMAT_A8B8G8R8 && h->format != TEX_FORMAT_X8B8G8R8) return false;
  for (uint32_t c = 0; c < 3u; c++) /* alpha is never converted (tex_decode_texel) */
    if (h->data_type[c] != TEX_DATA_UNORM) return false;
  switch (gpu_format) {
  case GPU_FMT_RGBA8_SRGB: case GPU_FMT_BGRA8_SRGB: return !h->srgb;
  case GPU_FMT_RGBA8_UNORM: case GPU_FMT_BGRA8_UNORM: return h->srgb;
  default: return false;
  }
}

/* A header's swizzle names stored components, low bits first; a colour
 * target's GPU texture has the logical ones. Where the format stores them in
 * another order (A8R8G8B8 has blue lowest; A8 has alpha alone), `swizzle` is
 * put in terms of the texture's: else red and blue come out swapped. */
static void swizzle_of_target(uint32_t format, uint8_t swizzle[4]) {
  const Color_Format *f = color_format(format);
  if (!f || f->channel[0] == 0u) return; /* red lowest: the same order */
  for (uint32_t c = 0; c < 4u; c++) {
    if (swizzle[c] < TEX_SOURCE_R || swizzle[c] > TEX_SOURCE_A) continue;
    const uint32_t stored = swizzle[c] - TEX_SOURCE_R;
    const uint32_t channel = stored < f->count ? f->channel[stored] : CH_PAD;
    swizzle[c] = channel != CH_PAD      ? (uint8_t)(TEX_SOURCE_R + channel)
                 : stored == 3u ? TEX_SOURCE_ONE_FLOAT /* no alpha there: 1 */
                                : TEX_SOURCE_ZERO;
  }
}

/* Binds texture `handle` (its TIC/TSC from the pools in `regs`) as binding
 * `b`: its GPU texture and sampler, sample type and parameter words in
 * `data`. False when it cannot be bound (no header, an unsupported format). */
static bool gpu_bind_texture(Raster3d *r, const Gpu_Memory *mem, const uint32_t *regs, uint32_t handle, uint32_t b,
                             Wgsl_Program_Desc *desc, uint32_t *data, uint32_t *texture_id, uint32_t *sampler_state) {
  const uint64_t tic_pool = addr40(regs[REG_TEX_HEADER_POOL], regs[REG_TEX_HEADER_POOL + 1u]);
  const uint64_t tsc_pool = addr40(regs[REG_SAMPLER_POOL], regs[REG_SAMPLER_POOL + 1u]);
  const uint32_t tic_index = handle & 0xfffffu;
  const uint32_t tsc_index = (regs[REG_SAMPLER_BINDING] & 1u) ? tic_index : (handle >> 20) & 0xfffu;
  uint32_t tic[8], tsc[8];
  if (!tic_pool || !mem->read(mem->user, tic_pool + (uint64_t)tic_index * TEX_HEADER_BYTES, tic, sizeof(tic)))
    return false;
  Tex_Header h;
  tex_header_parse(tic, &h);
  Tex_Sampler s;
  memset(&s, 0, sizeof(s));
  s.mag_filter = 1;
  if (tsc_pool && mem->read(mem->user, tsc_pool + (uint64_t)tsc_index * TEX_SAMPLER_BYTES, tsc, sizeof(tsc)))
    tex_sampler_parse(tsc, &s);
  uint32_t id = 0, sample_type = WGSL_SAMPLE_FLOAT, gpu_format = 0, levels = 1; /* levels: the GPU texture's */
  bool padded = false; /* the image fills only part of its GPU texture (TEXP_SIZE) */
  bool stencil = false; /* bound as its stencil (GPU_BIND_STENCIL) */
  bool folded = false;  /* a wide buffer in rows (gpu_buffer_folds) */
  uint32_t layers = 1;  /* the GPU texture's */
  Raster3d_Gpu_Surface *surf = gpu_image_target(r, &h, h.address);
  if (!surf) surf = gpu_surface_corner(r, &h);
  Raster3d_Gpu_Surface *slice = surf ? NULL : gpu_volume_slice(r, &h);
  if (slice) surf = slice;
  /* Sampled after a CPU / copy-engine write (SSBU copies each movie
   * frame into textures it once cleared as targets): the written
   * rows first, or the draw samples the old GPU contents. */
  if (surf) gpu_surface_refresh(r, surf, mem);
  bool deeper = false; /* the GPU texture has levels past the view's */
  const uint32_t gathered = surf ? gpu_gather(r, &h, surf, mem, &levels, &deeper) : 0u;
  if (slice && !gathered) surf = NULL; /* a slice alone is no volume */
  if (surf) {
    /* Gathered slices keep the target's GPU format: an integer target
     * (Pokemon Scarlet's rgba32uint 1024x1024, sampled as float) is
     * declared as one in the program, or the device refuses the pipeline. */
    bool is_signed = false;
    id = gathered ? gathered : surf->id;
    if (gathered) layers = tex_layer_count(&h);
    gpu_format = surf->gpu_format;
    if (gpu_format_is_int(surf->gpu_format, &is_signed)) sample_type = is_signed ? WGSL_SAMPLE_SINT : WGSL_SAMPLE_UINT;
    if (!surf->depth) swizzle_of_target(surf->format, h.swizzle);
    /* A depth-stencil target sampled: which component is its depth and
     * which its stencil. R typed UINT, R is the stencil byte and G the
     * depth, as Z24S8's bits lie (Pokemon Scarlet's lighting reads the
     * stencil as R of a G24R8 view of its depth buffer, the depth as G of
     * a Z24S8 one); otherwise R is the depth and G the stencil
     * (tex_decode_texel's order). The stencil is bound as a view of its
     * own: a depth view gave depth bits for it, and random pixels went
     * unlit. */
    if (!gathered && (surf->gpu_format == GPU_FMT_DEPTH24_STENCIL8 || surf->gpu_format == GPU_FMT_DEPTH32F_STENCIL8)) {
      const bool stencil_r = h.data_type[0] == TEX_DATA_UINT;
      const uint8_t stencil_src = stencil_r ? TEX_SOURCE_R : TEX_SOURCE_G;
      const uint8_t keep = h.swizzle[0] == stencil_src ? stencil_src : stencil_r ? TEX_SOURCE_G : TEX_SOURCE_R;
      stencil = keep == stencil_src;
      if (stencil) sample_type = WGSL_SAMPLE_UINT;
      if (keep != TEX_SOURCE_R || stencil) {
        for (uint32_t c = 0; c < 4u; c++) { /* the view's one component is R */
          if (h.swizzle[c] == keep) h.swizzle[c] = TEX_SOURCE_R;
          else if (h.swizzle[c] >= TEX_SOURCE_R && h.swizzle[c] <= TEX_SOURCE_A) h.swizzle[c] = TEX_SOURCE_ZERO;
        }
      }
    }
  } else {
    gpu_note_partial_surface(r, &h);
    Raster3d_Texture *tex = texture_load(r, tic, mem, false);
    if (!tex) return false;
    id = gpu_texture(r, tex);
    levels = tex->gpu_levels ? tex->gpu_levels : 1u;
    layers = tex->gpu_layers;
    folded = gpu_buffer_folds(&h);
    padded = folded || (tex->native && tex->gpu_padded);
    gpu_format = tex->gpu_format;
    if (h.data_type[0] == TEX_DATA_UINT) sample_type = WGSL_SAMPLE_UINT;
    if (h.data_type[0] == TEX_DATA_SINT) sample_type = WGSL_SAMPLE_SINT;
  }
  /* A target sampled smaller than it was drawn, or slices gathered from
   * such targets (Super Mario Odyssey's 2x1 sun colour and 8x8x8 grading
   * LUT, in 16-wide GPU textures): the image fills part of the texture. */
  if (surf && (surf->width != h.width || surf->height != h.height)) padded = true;
  /* A hardware sampler where it gives the reference's result (not on a
   * padded texture: it would filter, wrap and clamp across the padding). */
  const bool cube_map = h.type == TEX_TYPE_CUBE || h.type == TEX_TYPE_CUBE_ARRAY;
  /* A cube map's faces have edges of their own (tex_sample's rules). One
   * filtered across them is the device's to sample, which does just that in
   * one read (in the shader it is up to eight, and more code to compile;
   * Super Mario Odyssey lights half its draws from one). Its view needs
   * square faces, whole cube maps of them; gpu_settle_cubes looks at the
   * instructions. Without seams, or where the device cannot, the shader's
   * taps clamp. */
  if (cube_map && s.cube_interface != TEX_CUBE_USE_WRAP) s.wrap[0] = s.wrap[1] = s.wrap[2] = TEX_WRAP_CLAMP_TO_EDGE;
  const bool sampler = b < WGSL_BASE_TEXTURES; /* the rest have none (WGSL_MAX_TEXTURES) */
  const bool hw_cube = cube_map && sampler && s.cube_interface >= TEX_CUBE_SPAN_SEAM && sample_type == WGSL_SAMPLE_FLOAT && !padded &&
                       gpu_format_filterable(r, gpu_format) && h.width == h.height && layers >= CUBE_FACES &&
                       layers % CUBE_FACES == 0u && hw_cubes_wanted();
  Raster3d_Gpu_Stats *ts = &r->gpu_stats;
  if (sample_type != WGSL_SAMPLE_FLOAT) ts->tex_sw_int++;
  else if (cube_map && !hw_cube) ts->tex_sw_cube++;
  else if (padded) ts->tex_sw_padded++;
  else if (!gpu_format_filterable(r, gpu_format)) {
    ts->tex_sw_format++;
    /* Which formats miss the hardware sampler: shader-side filtering is
     * what a first draw's pipeline compile spends its time on. Once per
     * GPU format. */
    static uint64_t logged[(GPU_FMT_COUNT + 63u) / 64u];
    if (gpu_format < GPU_FMT_COUNT && !(logged[gpu_format / 64u] >> (gpu_format % 64u) & 1u)) {
      logged[gpu_format / 64u] |= 1ull << (gpu_format % 64u);
      log_info("[gpu] shader-filtered texture format: gpu %u, guest components 0x%x types %u/%u/%u/%u, %ux%u, "
               "filters mag %u min %u mip %u", gpu_format, h.format, h.data_type[0], h.data_type[1], h.data_type[2],
               h.data_type[3], h.width, h.height, s.mag_filter, s.min_filter, s.mip_filter);
    }
  } else if (s.wrap[0] > 2u || s.wrap[1] > 2u) ts->tex_sw_wrap++;
  else if (!sampler) ts->tex_sw_more++;
  else ts->tex_hw++;
  if (sampler && sample_type == WGSL_SAMPLE_FLOAT && (!cube_map || hw_cube) && !padded && gpu_format_filterable(r, gpu_format) &&
      s.wrap[0] <= 2u && s.wrap[1] <= 2u) {
    desc->hw_sample_mask |= 1u << b;
    if (hw_cube) desc->hw_cube_mask |= 1u << b;
    if (hw_cube && h.type == TEX_TYPE_CUBE_ARRAY) desc->cube_array_mask |= 1u << b;
    /* Minification follows magnification on one level (the
     * reference's single filter); mip chains use the TSC's own. */
    const bool mips = levels > 1u;
    const bool min_linear = mips ? s.min_filter == 2u : s.mag_filter == 2u;
    sampler_state[b] = (s.mag_filter == 2u ? GPU_SAMPLER_LINEAR : 0u) | (min_linear ? GPU_SAMPLER_MIN_LINEAR : 0u) |
                          (s.mip_filter == TEX_MIP_LINEAR ? GPU_SAMPLER_MIP_LINEAR : 0u) |
                          ((uint32_t)s.wrap[0] << GPU_SAMPLER_WRAP_SHIFT(0)) |
                          ((uint32_t)s.wrap[1] << GPU_SAMPLER_WRAP_SHIFT(1)) |
                          ((uint32_t)(s.wrap[2] <= 2u ? s.wrap[2] : 2u) << GPU_SAMPLER_WRAP_SHIFT(2));
  }
  texture_id[b] = id;
  desc->sample_type[b] = (uint8_t)sample_type;
  if (stencil) desc->stencil_mask |= 1u << b;
  if (surf && reads_other_gamma(gpu_format, &h)) desc->other_gamma_mask |= 1u << b;
  if (h.type != TEX_TYPE_3D) desc->planar_mask |= 1u << b;
  if (folded) desc->folded_mask |= 1u << b;
  uint32_t *p = data + WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEX_PARAM_WORDS * b;
  p[WGSL_TEXP_FLAGS] = ((h.normalized || cube_map) ? WGSL_TEXP_SCALE : 0u) |
                       (s.mag_filter == 2u && sample_type == WGSL_SAMPLE_FLOAT ? WGSL_TEXP_LINEAR : 0u) |
                       (cube_map ? WGSL_TEXP_CUBE : 0u) | (s.depth_compare ? WGSL_TEXP_DEPTH_COMPARE : 0u) |
                       (h.type == TEX_TYPE_3D ? WGSL_TEXP_3D : 0u) |
                       (s.depth_compare && tex_format_unorm_depth(h.format) ? WGSL_TEXP_DREF_CLAMP : 0u);
  p[WGSL_TEXP_WRAP] = (uint32_t)s.wrap[0] | ((uint32_t)s.wrap[1] << 4) | ((uint32_t)s.wrap[2] << 8);
  p[WGSL_TEXP_SWIZZLE] = (uint32_t)h.swizzle[0] | ((uint32_t)h.swizzle[1] << 4) | ((uint32_t)h.swizzle[2] << 8) |
                         ((uint32_t)h.swizzle[3] << 12);
  p[WGSL_TEXP_LEVELS] = h.levels;
  p[WGSL_TEXP_COMPARE] = s.compare_func;
  /* Sampled inside a GOB-padded target or a whole-block compressed
   * texture: the texture's own size. */
  p[WGSL_TEXP_SIZE] = folded ? h.width : padded ? (h.width & 0xffffu) | ((h.height & 0xffffu) << 16) : 0u;
  /* Level selection (textures with a mip chain only; the shader
   * clamps to the levels the GPU texture has). */
  if (s.mip_filter > TEX_MIP_NONE && s.min_filter == 2u) p[WGSL_TEXP_FLAGS] |= WGSL_TEXP_MIN_LINEAR;
  p[WGSL_TEXP_LOD_BIAS] = u32f(s.lod_bias);
  p[WGSL_TEXP_MIN_LOD] = u32f(s.mip_filter > TEX_MIP_NONE ? s.min_lod : 0.0f);
  p[WGSL_TEXP_MAX_LOD] = u32f(s.mip_filter > TEX_MIP_NONE ? s.max_lod : 0.0f);
  /* The view's own clamp, whatever the sampler's (its first levels are not
   * loaded yet). The software renderer has level 0 only. */
  if (h.min_lod > 0.0f) {
    const float lo = f32(p[WGSL_TEXP_MIN_LOD]), hi = f32(p[WGSL_TEXP_MAX_LOD]);
    p[WGSL_TEXP_MIN_LOD] = u32f(lo > h.min_lod ? lo : h.min_lod);
    p[WGSL_TEXP_MAX_LOD] = u32f(hi > f32(p[WGSL_TEXP_MIN_LOD]) ? hi : f32(p[WGSL_TEXP_MIN_LOD]));
    if (s.min_filter == TEX_FILTER_LINEAR) p[WGSL_TEXP_FLAGS] |= WGSL_TEXP_MIN_LINEAR;
  }
  if (deeper) { /* the shader clamps to the GPU texture's levels: here to the view's */
    const float last = (float)(levels - 1u), hi = f32(p[WGSL_TEXP_MAX_LOD]) < last ? f32(p[WGSL_TEXP_MAX_LOD]) : last;
    p[WGSL_TEXP_MAX_LOD] = u32f(hi);
    if (f32(p[WGSL_TEXP_MIN_LOD]) > hi) p[WGSL_TEXP_MIN_LOD] = u32f(hi);
  }
  for (uint32_t c = 0; c < 4; c++) p[WGSL_TEXP_BORDER + c] = u32f(s.border[c]);
  return true;
}

/* The cube maps gpu_bind_texture gave to the device's sampler (`desc`), by
 * the instructions that sample them: one that WGSL's texture_cube has no
 * function for (wgsl_cube_use) keeps its texture on the shader's taps, one
 * that names a layer makes it an array. `vs`: the vertex program of a draw
 * whose GPU vertex stage shares the bindings (its own table: `vs_desc`). */
#define SHADER_CUBE_LOG_LIMIT 8u
static void gpu_settle_cubes(Raster3d *r, const Gpu_Probe *probe, const Sm_Program *program, const Sm_Program *vs,
                             const Wgsl_Program_Desc *vs_desc, Wgsl_Program_Desc *desc) {
  for (uint32_t i = 0; i < probe->count && desc->hw_cube_mask; i++) {
    const uint32_t pc = probe->pc[i], b = (probe->vertex[i] ? vs_desc : desc)->binding_of[pc];
    if (b == WGSL_NO_BINDING || !((desc->hw_cube_mask >> b) & 1u)) continue;
    const Sm_Program *from = probe->vertex[i] ? vs : program;
    const Wgsl_Cube_Use use = wgsl_cube_use(&from->insns[pc]);
    if (use == WGSL_CUBE_ARRAY) desc->cube_array_mask |= 1u << b;
    if (use != WGSL_CUBE_NONE) continue;
    desc->hw_cube_mask &= ~(1u << b);
    desc->cube_array_mask &= ~(1u << b);
    desc->hw_sample_mask &= ~(1u << b);
    r->gpu_stats.tex_hw--;
    r->gpu_stats.tex_sw_cube++;
    static uint32_t logged;
    if (logged < SHADER_CUBE_LOG_LIMIT) {
      logged++;
      log_info("[gpu] program %llx: a cube map is filtered in the shader, clamped at its faces' edges, for the %s at %u",
               (unsigned long long)from->address, sm_op_name((Sm_Op)from->insns[pc].op), pc);
    }
  }
}

/* A TEXTURE binding's flags (Gpu_Rec_Binding.bytes). */
static uint32_t gpu_texture_flags(const Wgsl_Program_Desc *desc, uint32_t b) {
  return ((desc->hw_sample_mask >> b) & 1u ? GPU_BIND_FILTERED : 0u) | ((desc->stencil_mask >> b) & 1u ? GPU_BIND_STENCIL : 0u) |
         ((desc->hw_cube_mask >> b) & 1u ? GPU_BIND_CUBE : 0u) | ((desc->cube_array_mask >> b) & 1u ? GPU_BIND_CUBE_ARRAY : 0u) |
         ((desc->other_gamma_mask >> b) & 1u ? GPU_BIND_OTHER_GAMMA : 0u);
}

/* The draw's textures, shader, constants and constant buffers from the
 * texture instructions' handles (probe). */
static bool gpu_prepare_textures(Raster_State *rs, const Gpu_Probe *pixel_probe) {
  Draw_Context *ctx = rs->ctx;
  Raster3d *r = ctx->r;
  Gpu_Draw *g = &g_gpu_draw;
  /* A GPU vertex stage's textures share the bindings (one table per draw). */
  static Gpu_Probe combined;
  probe_copy(&combined, pixel_probe);
  const bool vs_textures = g->vs_mode && vs_samples_textures(ctx->vs);
  if (vs_textures) {
    wgsl_clear_bindings(&g->vs_desc, ctx->vs);
    (void)gpu_static_probe_append(ctx->vs, &ctx->env[0], true, false, &combined);
  }
  const Gpu_Probe *probe = &combined;
  /* One binding per distinct handle. */
  Wgsl_Program_Desc *desc = &g->desc;
  wgsl_clear_bindings(desc, ctx->ps);
  desc->texture_count = 0;
  desc->hw_sample_mask = 0;
  desc->hw_cube_mask = 0;
  desc->cube_array_mask = 0;
  desc->stencil_mask = 0;
  desc->other_gamma_mask = 0;
  desc->planar_mask = 0;
  desc->folded_mask = 0;
  uint32_t *data = r->gpu_data;
  /* (The parameter words of the textures that may be bound; those past them are not sent.) */
  memset(data, 0, WGSL_DRAW_CONSTANTS_FOR(probe->count < WGSL_MAX_TEXTURES ? probe->count : WGSL_MAX_TEXTURES) * 4u);
  uint32_t handles[WGSL_MAX_TEXTURES];
  for (uint32_t i = 0; i < probe->count; i++) {
    uint32_t b = 0;
    while (b < desc->texture_count && handles[b] != probe->handle[i]) b++;
    if (b == desc->texture_count) {
      if (b >= gpu_texture_limit(r)) {
        texture_bindings_over(r);
        continue;
      }
      const uint32_t handle = probe->handle[i];
      if (!gpu_bind_texture(r, ctx->mem, ctx->regs, handle, b, desc, data, g->texture_id, g->sampler_state)) continue;
      handles[b] = handle;
      desc->texture_count++;
    }
    if (probe->vertex[i]) g->vs_desc.binding_of[probe->pc[i]] = (uint8_t)b;
    else desc->binding_of[probe->pc[i]] = (uint8_t)b;
  }
  if (desc->hw_cube_mask) gpu_settle_cubes(r, probe, ctx->ps, ctx->vs, &g->vs_desc, desc);
  g->texture_count = desc->texture_count;
  if (vs_textures) { /* the vertex program again, with the draw's bindings */
    g->vs_desc.texture_count = desc->texture_count;
    memcpy(g->vs_desc.sample_type, desc->sample_type, sizeof(desc->sample_type));
    g->vs_desc.hw_sample_mask = desc->hw_sample_mask;
    g->vs_desc.hw_cube_mask = desc->hw_cube_mask;
    g->vs_desc.cube_array_mask = desc->cube_array_mask;
    g->vs_desc.planar_mask = desc->planar_mask;
    g->vs_desc.folded_mask = desc->folded_mask;
    g->vs_shader_id = gpu_shader_for(r, ctx->vs, &g->vs_desc);
    if (g->vs_shader_id == GPU_SHADER_FAILED) return false;
  }
  /* Targets. */
  desc->target_count = rs->target_count;
  desc->target_int_mask = desc->target_sint_mask = 0;
  desc->target_unorm_mask = desc->target_snorm_mask = 0;
  for (uint32_t i = 0; i < rs->target_count; i++) {
    const Color_Format *f = rs->targets[i].format;
    if (g->target_id[i] && g->target_format[i] == GPU_FMT_RGBA16_FLOAT && color_is_fixed(f)) {
      if (f->kind == KIND_SNORM) desc->target_snorm_mask |= 1u << i;
      else desc->target_unorm_mask |= 1u << i;
    }
    bool is_signed = false;
    if (g->target_id[i] && gpu_format_is_int(g->target_format[i], &is_signed)) {
      desc->target_int_mask |= 1u << i;
      if (is_signed) desc->target_sint_mask |= 1u << i;
    }
  }
  desc->mrt = rs->mrt;
  desc->dual_source = false;
  for (uint32_t i = 0; i < rs->target_count; i++) {
    if (!rs->targets[i].dual) continue;
    static bool logged;
    if ((r->gpu_compression & GPU_DEVICE_DUAL_SOURCE) && rs->target_count == 1u && g->target_id[0] && !desc->target_int_mask) {
      desc->dual_source = true;
    } else if (!logged) {
      logged = true;
      log_warn("[gpu] dual-source blending (%u targets, device support: %s) not possible: the second colour counts as 1",
               rs->target_count, (r->gpu_compression & GPU_DEVICE_DUAL_SOURCE) ? "yes" : "no");
    }
  }
  desc->drop_depth = ctx->ps->header.omap_depth && !g->depth_id;
  /* Its global memory, copied with the draw's data. */
  /* Stores: a stores-only draw's, or a small colour draw's (GPU_COLOUR_STORES_MAX_SIDE). */
  const bool colour_stores = !rs->stores_only && ctx->ps->stores_memory && g->width <= GPU_COLOUR_STORES_MAX_SIDE &&
                             g->height <= GPU_COLOUR_STORES_MAX_SIDE && gpu_stores_fit(ctx);
  if (!gpu_plan_pixel_globals(ctx, g, (rs->stores_only && !rs->image_pass) || colour_stores)) return false;
  if (ctx->ps->stores_memory) log_pixel_stores(ctx, g, rs->stores_only, colour_stores);
  /* The shader. */
  desc->global_windows = g->ps_windows;
  desc->image_store = rs->image_pass;
  g->ps_window_writes = wgsl_window_writes(ctx->ps, desc);
  if (g->ps_window_writes && g->ps_global_count > 1u) {
    if (!gpu_window_globals(r, ctx->mem, g, r->gpu_data)) return false;
    gpu_window_shares(g, desc->window_shares);
  }
  g->shader_id = gpu_shader_for(r, ctx->ps, desc);
  if (g->shader_id == GPU_SHADER_FAILED) return false;
  /* A mirror the pixel program writes cannot be read by the vertex stage
   * in the same draw (WebGPU: a writable usage excludes any other in one
   * pass, and vertex stages cannot write): that vertex program reads a
   * pool copy instead - the guest's, stale where the GPU wrote. */
  if (g->vs_mode && g->vs_windows && g->ps_window_writes) {
    if (!gpu_window_globals(r, ctx->mem, g, r->gpu_data)) return false;
    bool shared = false;
    for (uint32_t i = 0; i < g->global_count; i++)
      for (uint32_t k = 0; k < g->ps_global_count; k++) shared |= g->window_id[0][i] == g->window_id[1][k];
    if (shared) {
      if (!g_vs_window_shared++)
        log_warn("[gpu] vertex program %llx reads a buffer its pixel program %llx writes: it reads the guest copy",
                 (unsigned long long)ctx->vs->address, (unsigned long long)ctx->ps->address);
      g->vs_windows = false;
      g->vs_desc.global_windows = false;
      g->vs_shader_id = gpu_shader_for(r, ctx->vs, &g->vs_desc);
      if (g->vs_shader_id == GPU_SHADER_FAILED) return false;
    }
  }
  /* Draw constants and the constant buffers the program reads. */
  data[WGSL_DRAW_SURFACE_HEIGHT] = u32f((float)rs->surface_height);
  data[WGSL_DRAW_FLAGS] = rs->lower_left ? WGSL_DRAW_LOWER_LEFT : 0u;
  data[WGSL_DRAW_ALPHA_FUNC] = rs->alpha_test ? 1u + gpu_compare(rs->alpha_func) : 0u;
  data[WGSL_DRAW_ALPHA_REF] = u32f(rs->alpha_ref);
  /* Constant buffers and global memory go to the pool (stream version 9).
   * The constants end with the textures bound (WGSL_DRAW_CONSTANTS_FOR). */
  uint32_t words = WGSL_DRAW_CONSTANTS_FOR(g->texture_count);
  if (rs->image_pass) { /* WGSL_DRAW_IMAGE_PARAMS, WGSL_IMAGE_WORDS words */
    data[words++] = rs->image.width;
    data[words++] = rs->image.height;
    data[words++] = g->image_row_bytes / (uint32_t)sizeof(uint32_t);
  }
  uint32_t *scratch = data + words;
  gpu_pool_reserve(r);
  const Sm_Env *penv = &ctx->env[1];
  for (uint32_t s = 0; s < SM_CBUF_SLOTS; s++) {
    if (!penv->cbuf[s] || !penv->cbuf_size[s]) continue;
    const uint32_t n = cbuf_words_read(ctx->ps, penv, s);
    if (!n) continue;
    data[WGSL_DRAW_CBUF_TABLE + 2u * s] = gpu_pool_put_cbuf(r, s, 1u, s, (const uint32_t *)(const void *)penv->cbuf[s], n);
    data[WGSL_DRAW_CBUF_TABLE + 2u * s + 1u] = n;
  }
  if (g->vs_mode) {
    /* The vertex stage's constant buffers and the viewport to_screen applies. */
    const Sm_Env *venv = &ctx->env[0];
    for (uint32_t s = 0; s < SM_CBUF_SLOTS; s++) {
      if (!venv->cbuf[s] || !venv->cbuf_size[s]) continue;
      const uint32_t n = cbuf_words_read(ctx->vs, venv, s);
      if (!n) continue;
      data[WGSL_DRAW_VS_CBUF_TABLE + 2u * s] =
          gpu_pool_put_cbuf(r, GPU_POOL_KEY_VS_CBUF + s, 0u, s, (const uint32_t *)(const void *)venv->cbuf[s], n);
      data[WGSL_DRAW_VS_CBUF_TABLE + 2u * s + 1u] = n;
    }
    if (!g->vs_windows)
      gpu_copy_globals(ctx, data, scratch, WGSL_DRAW_GLOBALS, GPU_POOL_KEY_VS_GLOBALS, g->global_count, g->global_base,
                       g->global_size);
    uint32_t *vp = data + WGSL_DRAW_VIEWPORT;
    for (uint32_t c = 0; c < 3u; c++) {
      vp[WGSL_VP_SCALE + c] = u32f(rs->vp_scale[c]);
      vp[WGSL_VP_OFFSET + c] = u32f(rs->vp_offset[c]);
    }
    vp[WGSL_VP_TARGET] = u32f((float)g->width);
    vp[WGSL_VP_TARGET + 1u] = u32f((float)g->height);
    vp[WGSL_VP_FLAGS] = WGSL_VP_TRANSFORM; /* off: scale 1, offset 0 (setup_state) */
    vp[WGSL_VP_SWIZZLE] = rs->viewport_swizzle;
    /* Every vertex stage reads its instance id here (wgsl.c's iid), pulled
     * or not: gpu_data outlives the draw, so an unset word is the last
     * pulled draw's - every instance of an instanced draw at one place. */
    data[WGSL_DRAW_VS_INSTANCE] = shader_instance_id(ctx);
  }
  data[WGSL_DRAW_LAYER] = g_draw_layer;
  if (!g->ps_windows)
    gpu_copy_globals(ctx, data, scratch, WGSL_DRAW_PS_GLOBALS, GPU_POOL_KEY_PS_GLOBALS, g->ps_global_count,
                     g->ps_global_base, g->ps_global_size);
  if ((g->vs_mode && g->vs_windows) || g->ps_windows) {
    if (!gpu_window_globals(r, ctx->mem, g, data)) return false;
    uint8_t shares[WGSL_MAX_GLOBALS]; /* a texture bound since may have changed a mirror */
    gpu_window_shares(g, shares);
    if (memcmp(shares, desc->window_shares, sizeof(shares)) != 0) return false;
  }
  if (words & 1u) data[words++] = 0; /* records stay 8-aligned */
  g->data_words = words;
  return true;
}

static void gpu_index_materialize(const Gpu_Memory *mem);

/* A stream that cannot be read whole: an instanced one element by element.
 * What is unreadable reads as zeros. */
static void pull_read_elements(const Gpu_Memory *mem, const Pull_Stream *s, uint64_t from, uint8_t *out, uint64_t bytes) {
  memset(out, 0, (size_t)bytes);
  if (!s->instanced || !s->stride || bytes <= s->end) return;
  /* Elements overlap where the attributes reach past the stride: last
   * first, and a failed one clears only what no later one covers. */
  const uint64_t last = (bytes - s->end) / s->stride;
  for (uint64_t e = last + 1u; e-- > 0;) {
    const uint64_t at = e * s->stride;
    if (!mem->read(mem->user, from + at, out + at, s->end))
      memset(out + at, 0, e == last || s->end < s->stride ? s->end : s->stride);
  }
}

static void gpu_emit_record(Raster_State *rs) {
  Raster3d *r = rs->ctx->r;
  Gpu_Draw *g = &g_gpu_draw;
  if (!g->vertices && !(g->pull && g->index_count)) return;
  uint32_t samplers = 0;
  for (uint32_t i = 0; i < g->texture_count; i++) samplers += (g->desc.hw_sample_mask >> i) & 1u;
  uint32_t bindings = 1u + g->texture_count + samplers;
  /* Pulled: each stream's bytes over the record's ids follow the data. */
  Pull_Stream streams[RASTER_STREAMS];
  uint8_t stream_of[WGSL_VSI_MAX];
  uint32_t stream_count = 0;
  uint64_t stream_at[RASTER_STREAMS], stream_bytes[RASTER_STREAMS], pull_bytes = 0;
  const uint32_t instances = g->instances ? g->instances : 1u;
  /* Streams a compute dispatch wrote on the GPU are read from its mirror
   * (one per draw), not copied: the guest copy is stale. */
  uint32_t resident_id = 0, prefer = 0, resident_offset[RASTER_STREAMS];
  bool resident[RASTER_STREAMS];
  if (g->pull) {
    if (!pull_streams(rs->ctx, g, streams, stream_of, &stream_count)) stream_count = 0;
    for (uint32_t k = 0; k < stream_count; k++) {
      stream_bytes[k] = streams[k].instanced ? pull_instanced_bytes(&streams[k], instances)
                                             : (uint64_t)(g->id_hi - g->id_lo) * streams[k].stride + streams[k].end;
      const uint64_t from = streams[k].address + (streams[k].instanced ? 0u : (uint64_t)g->id_lo * streams[k].stride);
      vertex_pages_note(r, rs->ctx->mem, from, stream_bytes[k]);
      uint32_t id = 0;
      resident[k] = gpu_mirror_resident(from, stream_bytes[k], prefer, &id, &resident_offset[k]);
      if (resident[k]) { /* unless the game has put something else there since */
        gpu_mirror_refresh(r->gpu, rs->ctx->mem, from, stream_bytes[k], id, r->submission);
        resident[k] = gpu_mirror_resident(from, stream_bytes[k], id, &id, &resident_offset[k]);
      }
      if (resident[k] && gpu_pixel_writes(g, id)) { /* WebGPU: not in one pass (gpu_plan_pixel) */
        static bool logged;
        if (!logged) log_warn("[gpu] a draw's vertices lie in a buffer its pixel program writes: they are the guest copy's");
        logged = true;
        resident[k] = false;
      }
      if (resident[k] && resident_id && resident_id != id) {
        resident[k] = false;
        if (!prefer) { /* again, all from this one if it holds them */
          prefer = id;
          resident_id = 0;
          k = UINT32_MAX; /* + 1: the first */
          continue;
        }
      }
      if (resident[k]) {
        resident_id = id;
        stream_at[k] = 0;
        r->gpu_stats.resident_streams++;
      }
    }
    /* No stream on a GPU-written mirror: the vertex pool, where it holds
     * them (one resident buffer per draw). */
    for (uint32_t k = 0; k < stream_count; k++) {
      const uint64_t from = streams[k].address + (streams[k].instanced ? 0u : (uint64_t)g->id_lo * streams[k].stride);
      if (resident[k]) continue;
      if ((!resident_id || resident_id == VPOOL_BUFFER_ID) &&
          vpool_window(&g_vpool, r, rs->ctx->mem, from, stream_bytes[k], &resident_offset[k])) {
        resident[k] = true;
        resident_id = VPOOL_BUFFER_ID;
        stream_at[k] = 0;
        r->gpu_stats.vpool_streams++;
        continue;
      }
      const uint64_t chunk = from & ~(uint64_t)(VPOOL_CHUNK_BYTES - 1u);
      const bool no_room = from + stream_bytes[k] <= chunk + VPOOL_SLOT_BYTES && (!resident_id || resident_id == VPOOL_BUFFER_ID);
      stream_out_elsewhere(r, rs->ctx->mem, from, stream_bytes[k], no_room /* this time */, "a draw whose streams are copied");
      if (resident_id && resident_id != VPOOL_BUFFER_ID) r->gpu_stats.inline_mirror++;
      else if (from + stream_bytes[k] > chunk + VPOOL_SLOT_BYTES) {
        r->gpu_stats.inline_crossing++;
        r->gpu_stats.inline_crossing_bytes += stream_bytes[k];
      } else r->gpu_stats.inline_other++;
      stream_at[k] = pull_bytes;
      pull_bytes += (stream_bytes[k] + 7u) & ~(uint64_t)7u;
    }
    if (g->data_words & 1u) pull_bytes += 4u; /* the data stays a multiple of 8 bytes */
  }
  if (resident_id) bindings++;
  /* The guest's index buffer from the vertex pool, when this record is the
   * whole draw in the guest's order (each triangle's vertices may start at
   * another corner: without flat varyings that draws the same). */
  uint32_t index_offset = 0;
  const bool pooled_indices = g->index_va && !g->records && g->index_count == g->index_total && !g->flat_mask &&
                              vpool_window(&g_ipool, r, rs->ctx->mem, g->index_va, (uint64_t)g->index_total * g->index_size,
                                           &index_offset) &&
                              index_offset % g->index_size == 0u;
  if (!pooled_indices && g->ids_from < g->index_count) gpu_index_materialize(rs->ctx->mem);
  const uint32_t carried_indices = pooled_indices ? 0u : g->index_count;
  const uint32_t vs_windows = g->vs_mode && g->vs_windows ? g->global_count : 0u;
  const uint32_t ps_windows = g->ps_windows ? g->ps_global_count : 0u;
  bindings += vs_windows + ps_windows;
  for (uint32_t k = 0; k < ps_windows; k++) bindings -= g->desc.window_shares[k] != 0;
  if (g->image_id) bindings++;
  const uint64_t data_bytes = (uint64_t)g->data_words * 4u + pull_bytes;
  const uint64_t bytes = sizeof(Gpu_Rec_Draw) + sizeof(Gpu_Rec_Binding) * bindings + data_bytes + g->vertex_bytes +
                         (uint64_t)carried_indices * sizeof(uint32_t);
  if (bytes > gpu_stream_max_payload(r->gpu)) {
    log_warn("[gpu] draw of %u bytes exceeds the stream's record limit: dropped", (uint32_t)bytes);
    g->vertices = g->vertex_bytes = g->index_count = 0;
    gpu_vertex_map_reset();
    return;
  }
  uint8_t *p = gpu_stream_begin(r->gpu, GPU_REC_DRAW, (uint32_t)bytes);
  Gpu_Rec_Draw d;
  memset(&d, 0, sizeof(d));
  d.shader_id = g->shader_id;
  d.target_count = rs->target_count;
  for (uint32_t i = 0; i < rs->target_count && i < GPU_MAX_TARGETS; i++) {
    const Target *t = &rs->targets[i];
    Gpu_Rec_Target *o = &d.targets[i];
    o->id = g->target_id[i];
    uint32_t mask = t->write_mask;
    /* A bound target the pixel program does not output still takes the
     * draw's (default) colour - Tears of the Kingdom's G-buffer draws for
     * floors and walls leave out its flag target, and keeping it left old
     * scenes' flags there (cyan legs in the cave, dark blocks at Lookout
     * Landing). Unless the draw samples it too: then it is bound only to
     * be read - the half-res lighting pass binds the depth it samples as
     * target 7 - and keeps its contents. */
    if (g->target_unexported[i]) {
      mask = t->unexported_mask;
      for (uint32_t k = 0; k < g->texture_count; k++)
        if (g->texture_id[k] == o->id) mask = 0;
      if (!mask) o->id = 0;
    }
    o->write_mask = g->target_no_alpha[i] ? mask & 7u : mask;
    o->blend = t->blend ? 1u : 0u;
    o->color_op = t->color_op;
    o->alpha_op = t->alpha_op;
    const bool dual = g->desc.dual_source;
    o->color_src = gpu_blend_factor(t->color_src, dual);
    o->color_dst = gpu_blend_factor(t->color_dst, dual);
    o->alpha_src = gpu_blend_factor(t->alpha_src, dual);
    o->alpha_dst = gpu_blend_factor(t->alpha_dst, dual);
  }
  d.depth_id = g->depth_id;
  d.depth_test = rs->depth_test ? 1u : 0u;
  d.depth_write = rs->depth_write ? 1u : 0u;
  /* EQUAL stays EQUAL. Tears of the Kingdom sorts its lighting tiles by
   * depth: one pass writes each pixel's material class as its depth, and
   * each lighting variant draws its tiles at its own class's depth with
   * EQUAL. LESS_EQUAL let a variant light every pixel of a higher class -
   * a white sky and a black horizon band high above Hyrule. */
  d.depth_compare = rs->depth_test ? gpu_compare(rs->depth_func) : GPU_CMP_ALWAYS;
  if (rs->depth_bias && rs->depth) {
    d.depth_bias = (int32_t)lroundf(rs->bias_units);
    d.depth_bias_slope = u32f(rs->bias_slope);
    d.depth_bias_clamp = u32f(rs->bias_clamp);
  }
  d.stencil = rs->stencil ? 1u : 0u;
  if (rs->stencil) {
    /* The drawn face's reference and masks, or what suits both. */
    const uint32_t face = g->stencil_face;
    Stencil_Values v = {rs->stencil_ref[face], rs->stencil_func_mask[face], rs->stencil_write_mask[face]};
    const bool both = !rs->cull && !rs->no_faces && !g->stencil_split;
    if (both) (void)stencil_values_merged(rs, &v);
    Gpu_Rec_Stencil_Face *faces[2] = {&d.stencil_front, &d.stencil_back};
    for (uint32_t f = 0; f < 2u; f++) {
      /* A face with write mask 0 in a record with the other's mask. */
      const bool keeps = both && v.write_mask && !rs->stencil_write_mask[f];
      faces[f]->fail = keeps ? GPU_SOP_KEEP : gpu_stencil_op(rs->stencil_op_fail[f]);
      faces[f]->depth_fail = keeps ? GPU_SOP_KEEP : gpu_stencil_op(rs->stencil_op_zfail[f]);
      faces[f]->pass = keeps ? GPU_SOP_KEEP : gpu_stencil_op(rs->stencil_op_zpass[f]);
      faces[f]->compare = gpu_compare(rs->stencil_func[f]);
    }
    d.stencil_read_mask = v.func_mask;
    d.stencil_write_mask = v.write_mask;
    d.stencil_ref = v.ref;
  }
  gpu_blend_constant(rs, d.blend_constant);
  d.scissor[0] = rs->clip.x0;
  d.scissor[1] = rs->clip.y0;
  d.scissor[2] = rs->clip.x1 - rs->clip.x0;
  d.scissor[3] = rs->clip.y1 - rs->clip.y0;
  d.varying_count = g->locations;
  d.flat_mask = g->flat_mask;
  d.binding_count = bindings;
  d.vertex_count = g->vertices;
  if (g->vs_mode) {
    d.vs_shader_id = g->vs_shader_id;
    d.vertex_input_count = g->input_count;
    d.cull_mode = g->cull_mode;
    d.front_face = g->front_face;
    d.index_count = g->index_count;
    if (g->pull) d.flags = GPU_DRAW_VERTEX_PULL;
    if (g->points) d.flags |= GPU_DRAW_POINTS;
    if (pooled_indices) {
      d.flags |= GPU_DRAW_POOLED_INDICES | (g->index_size == 2u ? GPU_DRAW_INDEX16 : 0u) | (g->strip ? GPU_DRAW_STRIP : 0u);
      d.index_buffer = IPOOL_BUFFER_ID;
      d.index_offset = index_offset;
      d.base_vertex = g->base_vertex;
    }
  }
  /* WebGPU clamps at both planes or at neither: a near clamp asks for
   * both, a far clamp alone for neither. Either way the far plane only
   * differs for a pixel past it, at the far value, which seldom passes a
   * depth test against a buffer cleared to that value. */
  if (rs->clamp_near) d.flags |= GPU_DRAW_UNCLIPPED_DEPTH;
  if (g->instances > 1u) d.flags |= (g->instances - 1u) << GPU_DRAW_INSTANCES_SHIFT;
  memcpy(p, &d, sizeof(d));
  p += sizeof(d);
  Gpu_Rec_Binding b = {GPU_BIND_DATA, WGSL_DATA_BINDING, (uint32_t)data_bytes, 0};
  memcpy(p, &b, sizeof(b));
  p += sizeof(b);
  memcpy(p, r->gpu_data, (size_t)g->data_words * 4u);
  if (g->pull) {
    /* The input descriptors (WGSL_DRAW_VS_INPUTS), then the streams. */
    uint32_t *words = (uint32_t *)(void *)p;
    for (uint32_t l = 0; l < g->input_count && l < WGSL_VSI_MAX; l++) {
      uint32_t *at = words + WGSL_DRAW_VS_INPUTS + WGSL_VSI_WORDS * l;
      const uint8_t k = stream_of[l];
      if (k == 0xffu || k >= stream_count) {
        at[0] = at[1] = at[2] = at[3] = 0;
        continue;
      }
      at[0] = resident[k] ? resident_offset[k] : (uint32_t)((uint64_t)g->data_words * 4u + stream_at[k]);
      at[1] = (streams[k].stride & WGSL_VSI_STRIDE_MASK) | WGSL_VSI_ACTIVE | (streams[k].instanced ? WGSL_VSI_INSTANCED : 0u) |
              (resident[k] ? WGSL_VSI_RESIDENT : 0u);
      at[2] = rs->ctx->regs[REG_VERTEX_ATTRIB + g->input_vector[l]];
      at[3] = !streams[k].instanced ? g->id_lo
              : instances > 1u && streams[k].divisor <= WGSL_VSI_DIVISOR_MASK
                  ? (streams[k].phase << WGSL_VSI_PHASE_SHIFT) | streams[k].divisor
                  : 0u;
    }
    uint8_t *blob = p + (size_t)g->data_words * 4u;
    memset(blob, 0, (size_t)pull_bytes);
    for (uint32_t k = 0; k < stream_count; k++) {
      if (resident[k]) continue;
      const uint64_t from = streams[k].address + (streams[k].instanced ? 0u : (uint64_t)g->id_lo * streams[k].stride);
      if (!rs->ctx->mem->read(rs->ctx->mem->user, from, blob + stream_at[k], stream_bytes[k]))
        pull_read_elements(rs->ctx->mem, &streams[k], from, blob + stream_at[k], stream_bytes[k]);
      if (g_compute_out_next && compute_output_overlaps(from, from + stream_bytes[k])) {
        r->gpu_stats.compute_fed_streams++;
        r->gpu_stats.compute_fed_stream_bytes += stream_bytes[k];
      }
    }
  }
  p += (size_t)data_bytes;
  if (resident_id) {
    const Gpu_Rec_Binding rb = {GPU_BIND_BUFFER, WGSL_VS_RESIDENT_BINDING, 0, resident_id};
    memcpy(p, &rb, sizeof(rb));
    p += sizeof(rb);
  }
  for (uint32_t k = 0; k < vs_windows + ps_windows; k++) { /* window mode's mirrors */
    const bool ps = k >= vs_windows;
    const uint32_t i = ps ? k - vs_windows : k;
    if (ps && g->desc.window_shares[i]) continue;
    const Gpu_Rec_Binding wb = {GPU_BIND_BUFFER, (ps ? WGSL_PS_WINDOW_BINDING_BASE : WGSL_VS_WINDOW_BINDING_BASE) + i,
                                ps && g->ps_window_writes ? GPU_BIND_WRITABLE : 0u, g->window_id[ps ? 1 : 0][i]};
    memcpy(p, &wb, sizeof(wb));
    p += sizeof(wb);
  }
  if (g->image_id) {
    const Gpu_Rec_Binding ib = {GPU_BIND_IMAGE, WGSL_PS_IMAGE_BINDING, g->image_row_bytes, g->image_id};
    memcpy(p, &ib, sizeof(ib));
    p += sizeof(ib);
  }
  for (uint32_t i = 0; i < g->texture_count; i++) {
    const bool hw = (g->desc.hw_sample_mask >> i) & 1u;
    const Gpu_Rec_Binding tb = {GPU_BIND_TEXTURE, WGSL_TEXTURE_BINDING(i), gpu_texture_flags(&g->desc, i), g->texture_id[i]};
    memcpy(p, &tb, sizeof(tb));
    p += sizeof(tb);
    if (!hw) continue;
    const Gpu_Rec_Binding sb = {GPU_BIND_SAMPLER, WGSL_SAMPLER_BINDING_BASE + i, 0, g->sampler_state[i]};
    memcpy(p, &sb, sizeof(sb));
    p += sizeof(sb);
  }
  memcpy(p, r->gpu_vertices, g->vertex_bytes);
  p += g->vertex_bytes;
  memcpy(p, g_gpu_indices, (size_t)carried_indices * sizeof(uint32_t));
  gpu_stream_end(r->gpu);
  g->records++;
  /* What the pixel program stored is the GPU's now: readers bind the mirrors. */
  for (uint32_t k = 0; g->ps_window_writes && k < ps_windows; k++)
    gpu_mirror_take(rs->ctx->mem, &g->window_id[1][k], 1, g->ps_global_base[k], g->ps_global_size[k], 0);
  r->gpu_stats.draws++;
  r->gpu_stats.draw_data_bytes += (uint64_t)g->data_words * 4u;
  r->gpu_stats.pulled_bytes += pull_bytes;
  r->gpu_stats.vertex_bytes += g->vertex_bytes;
  r->gpu_stats.index_bytes += (uint64_t)carried_indices * sizeof(uint32_t);
  if (pooled_indices) r->gpu_stats.pooled_index_bytes += (uint64_t)g->index_total * g->index_size;
  g->vertices = 0;
  g->vertex_bytes = 0;
  g->index_count = 0;
  g->ids_from = UINT32_MAX;
  g->strip = false;
  gpu_vertex_map_reset();
}

/* The draw's primitives so far as a record - two where the GPU transforms
 * the vertices and the stencil needs each face's own values: the front
 * faces, then the back faces (the pipeline culls the others). */
static void gpu_emit_draw(Raster_State *rs) {
  Gpu_Draw *g = &g_gpu_draw;
  if (!g->vs_mode || !g->stencil_split) {
    gpu_emit_record(rs);
    return;
  }
  const uint32_t vertices = g->vertices, vertex_bytes = g->vertex_bytes, index_count = g->index_count, ids_from = g->ids_from;
  const uint32_t records = g->records;
  const bool strip = g->strip;
  g->stencil_face = 0;
  g->cull_mode = GPU_CULL_BACK;
  gpu_emit_record(rs);
  g->vertices = vertices;
  g->vertex_bytes = vertex_bytes;
  g->index_count = index_count;
  g->ids_from = ids_from;
  g->strip = strip;
  g->records = records;
  g->stencil_face = 1u;
  g->cull_mode = GPU_CULL_FRONT;
  gpu_emit_record(rs);
  g->cull_mode = GPU_CULL_NONE;
}

static void gpu_put_vertex(Raster_State *rs, const Screen_Vertex *v, const Vertex *provoking) {
  Gpu_Draw *g = &g_gpu_draw;
  uint8_t *p = rs->ctx->r->gpu_vertices + g->vertex_bytes;
  const float head[4] = {v->x / (float)g->width * 2.0f - 1.0f, 1.0f - v->y / (float)g->height * 2.0f, v->z, v->inv_w};
  memcpy(p, head, sizeof(head));
  uint32_t *vary = (uint32_t *)(void *)(p + GPU_VERTEX_HEADER_BYTES);
  for (uint32_t l = 0; l < g->locations; l++) {
    const uint32_t vec = g->location_vector[l];
    for (uint32_t c = 0; c < 4u; c++) {
      const uint32_t word = vec * 4u + c;
      const uint8_t i = g->varying_index[word];
      uint32_t value = 0;
      if (i != 0xffu) value = rs->varyings.interp[i] == SM_INTERP_CONSTANT ? provoking->varying[word] : u32f(v->varying[i]);
      vary[l * 4u + c] = value;
    }
  }
  g->vertex_bytes += g->stride;
  g->vertices++;
}

/* GPU mode's raster_triangle: culls, then queues the triangle in NDC with
 * front faces counter-clockwise (y up). */
/* One vertex for a GPU vertex stage: ids, then the input vectors the
 * translated program reads, fetched straight into the record. */
static void gpu_put_raw(Raster_State *rs, uint32_t id) {
  Gpu_Draw *g = &g_gpu_draw;
  uint32_t *p = (uint32_t *)(void *)(rs->ctx->r->gpu_vertices + g->vertex_bytes);
  p[0] = id;
  p[1] = shader_instance_id(rs->ctx);
  p[2] = p[3] = 0;
  for (uint32_t i = 0; i < g->input_count; i++) fetch_attribute(rs->ctx, g->input_vector[i], id, p + 4u + 4u * i);
  g->vertex_bytes += g->stride;
  g->vertices++;
}

/* The record's slot for guest vertex `id`: appended the first time the
 * draw uses it. */
static uint32_t gpu_vertex_slot(Raster_State *rs, uint32_t id) {
  Gpu_Draw *g = &g_gpu_draw;
  for (uint32_t i = (id * 2654435761u) & (GPU_VERTEX_MAP - 1u);; i = (i + 1u) & (GPU_VERTEX_MAP - 1u)) {
    if (g_vertex_map_stamp[i] != g_vertex_map_now) {
      g_vertex_map_stamp[i] = g_vertex_map_now;
      g_vertex_map_key[i] = id;
      g_vertex_map_slot[i] = g->vertices;
      gpu_put_raw(rs, id);
      return g_vertex_map_slot[i];
    }
    if (g_vertex_map_key[i] == id) return g_vertex_map_slot[i];
  }
}

/* The bytes a pulled record copies for ids [lo, hi], and what one draw's
 * data window leaves for them. */
static uint64_t pull_copy_bytes(const Gpu_Draw *g, uint32_t lo, uint32_t hi) {
  return (uint64_t)(hi - lo) * g->pull_bytes_per_id + g->pull_fixed_bytes;
}
#define PULL_ALIGN_SLACK (8u * (RASTER_STREAMS + 1u)) /* each stream's 8-byte alignment, and the data's */
static uint64_t pull_budget(const Gpu_Draw *g) {
  return (uint64_t)GPU_DATA_WINDOW_WORDS * 4u - (uint64_t)g->data_words * 4u - PULL_ALIGN_SLACK;
}

/* The rest of the draw takes decoded inputs (ids too far apart to copy
 * the span between them): the program translated without pulling. */
static void gpu_pull_off(Raster_State *rs) {
  Gpu_Draw *g = &g_gpu_draw;
  g->pull = false;
  Wgsl_Program_Desc d = g->vs_desc;
  d.vertex_pull = false;
  g->vs_shader_id = gpu_shader_for(rs->ctx->r, rs->ctx->vs, &d);
  if (g->vs_shader_id == GPU_SHADER_FAILED) g->dead = true;
}

/* Appends a pulled primitive's `count` ids (provoking first). A record
 * ends where its ids' span would outgrow the data window. A primitive
 * whose own span does goes alone into a record of fetched inputs and the
 * draw pulls again after it (Tears of the Kingdom's cave has a triangle
 * spanning 75k vertices: stopping pulling there fetched the remaining 46k
 * vertices of its draw on the CPU). Past GPU_WIDE_PRIMITIVES of them the
 * draw stops pulling: false then, and the caller adds the primitive. */
#define GPU_WIDE_PRIMITIVES 16u
static bool gpu_pull_primitive(Raster_State *rs, const uint32_t *ids, uint32_t count, uint32_t provoking) {
  Gpu_Draw *g = &g_gpu_draw;
  uint32_t lo = ids[0], hi = ids[0];
  for (uint32_t k = 1; k < count; k++) {
    if (ids[k] < lo) lo = ids[k];
    if (ids[k] > hi) hi = ids[k];
  }
  if (pull_copy_bytes(g, lo, hi) > pull_budget(g)) {
    rs->ctx->r->gpu_stats.wide_primitives++;
    gpu_emit_draw(rs);
    const uint32_t pulled_shader = g->vs_shader_id;
    gpu_pull_off(rs);
    if (g->dead || ++g->wide_primitives > GPU_WIDE_PRIMITIVES) return !g->dead;
    for (uint32_t k = 0; k < count; k++) g_gpu_indices[g->index_count++] = gpu_vertex_slot(rs, ids[(provoking + k) % count]);
    gpu_emit_draw(rs);
    g->pull = true;
    g->vs_shader_id = pulled_shader;
    return true;
  }
  if (g->index_count) {
    const uint32_t span_lo = lo < g->id_lo ? lo : g->id_lo, span_hi = hi > g->id_hi ? hi : g->id_hi;
    if (pull_copy_bytes(g, span_lo, span_hi) > pull_budget(g) || g->index_count + count > GPU_MAX_INDICES) {
      gpu_emit_draw(rs);
    } else {
      lo = span_lo;
      hi = span_hi;
    }
  }
  g->id_lo = lo;
  g->id_hi = hi;
  for (uint32_t k = 0; k < count; k++) g_gpu_indices[g->index_count++] = ids[(provoking + k) % count];
  return true;
}

/* A triangle (count 3) or point (count 1) for the GPU vertex stage, by
 * guest vertex ids: untransformed, provoking vertex (ids[provoking]) first
 * - WebGPU's flat interpolation takes the first; the rotation keeps the
 * winding. The draw is prepared from the first primitive shaded on the
 * CPU once - the pixel program's texture probe reads its varyings. */
static void gpu_vs_primitive_ids(Raster_State *rs, const uint32_t *ids, uint32_t count, uint32_t provoking) {
  Gpu_Draw *g = &g_gpu_draw;
  if (!g->active || g->dead) return;
  if (!g->prepared) {
    g->prepared = true;
    /* Handles known without shading: no first triangle on the CPU. */
    static Gpu_Probe static_probe;
    if (gpu_static_probe(rs->ctx, &static_probe)) {
      if (!gpu_prepare_textures(rs, &static_probe)) {
        g->dead = true;
        rs->ctx->r->gpu_stats.untranslated_draws++;
        return;
      }
    }
  }
  if (!g->prepared_shaded && !g->shader_id) {
    g->prepared_shaded = true;
    static Vertex shaded[3];
    Vertex *outs[3] = {&shaded[0], &shaded[1], &shaded[2]};
    const uint32_t shade_ids[3] = {ids[0], ids[count > 1u ? 1u : 0u], ids[count > 2u ? 2u : 0u]}; /* a point: thrice */
    bool ok = shade_vertices(rs->ctx, shade_ids, 3u, outs);
    Screen_Vertex sv[3];
    bool front = true;
    if (ok) {
      for (uint32_t i = 0; i < 3u; i++) to_screen(rs, &shaded[i], &sv[i]);
      const int64_t area = (sv[1].fx - sv[0].fx) * (sv[2].fy - sv[0].fy) - (sv[1].fy - sv[0].fy) * (sv[2].fx - sv[0].fx);
      const bool clockwise = area > 0;
      front = rs->no_faces || (rs->front_ccw ? !clockwise : clockwise);
    }
    if (!ok || !gpu_prepare(rs, &sv[provoking], &shaded[provoking], front)) {
      g->dead = true;
      rs->ctx->r->gpu_stats.untranslated_draws++;
      return;
    }
  }
  if (g->pull && !gpu_pull_primitive(rs, ids, count, provoking)) return;
  if (g->pull) {
    rs->ctx->r->gpu_stats.triangles++;
    return;
  }
  if (g->vertex_bytes + count * g->stride > GPU_VERTEX_BYTES || g->index_count + count > GPU_MAX_INDICES) gpu_emit_draw(rs);
  for (uint32_t k = 0; k < count; k++) g_gpu_indices[g->index_count++] = gpu_vertex_slot(rs, ids[(provoking + k) % count]);
  rs->ctx->r->gpu_stats.triangles++;
}

static bool gpu_draw_prepared(void) { return g_gpu_draw.prepared; }

/* Whole triangles appended in bulk, each already in the order the record
 * takes: `provoking` (0, 1 or 2) rotates each triangle's provoking vertex
 * to the front, as gpu_vs_primitive_ids does (WebGPU's flat
 * interpolation takes the first). Returns how many ids it took (whole
 * triangles; 0 until the draw is prepared, or when it does not pull) -
 * the rest go through the assembler. */
static uint32_t gpu_pull_bulk_ordered(Raster_State *rs, const uint32_t *ids, uint32_t count, uint32_t provoking) {
  Gpu_Draw *g = &g_gpu_draw;
  if (!g->active || g->dead || !g->pull || !g->prepared || !g->shader_id) return 0;
  count -= count % 3u;
  uint32_t taken = 0;
  while (taken < count) {
    uint32_t n = count - taken;
    const uint32_t room = (GPU_MAX_INDICES - g->index_count) / 3u * 3u;
    if (!room) {
      gpu_emit_draw(rs);
      continue;
    }
    if (n > room) n = room;
    uint32_t lo = g->index_count ? g->id_lo : ids[taken], hi = g->index_count ? g->id_hi : ids[taken];
    for (uint32_t i = taken; i < taken + n; i++) {
      if (ids[i] < lo) lo = ids[i];
      if (ids[i] > hi) hi = ids[i];
    }
    if (pull_copy_bytes(g, lo, hi) > pull_budget(g)) {
      if (g->index_count) { /* this record is full: the next one may hold the chunk */
        gpu_emit_draw(rs);
        continue;
      }
      return taken; /* the chunk's own span is too wide: triangle by triangle */
    }
    if (provoking == 0) {
      memcpy(g_gpu_indices + g->index_count, ids + taken, (size_t)n * sizeof(uint32_t));
    } else {
      for (uint32_t i = 0; i < n; i += TRIANGLE_INDICES) {
        for (uint32_t v = 0; v < TRIANGLE_INDICES; v++)
          g_gpu_indices[g->index_count + i + v] = ids[taken + i + (provoking + v) % TRIANGLE_INDICES];
      }
    }
    g->index_count += n;
    g->id_lo = lo;
    g->id_hi = hi;
    rs->ctx->r->gpu_stats.triangles += n / 3u;
    rs->ctx->r->gpu_stats.bulk_triangles += n / 3u;
    taken += n;
  }
  return taken;
}

/* A pulled triangle list's whole triangles in bulk. Without flat varyings
 * neither the order within a triangle nor its provoking vertex matters,
 * so the ids go into the record as they are; with them, each triangle's
 * provoking vertex goes first. */
static uint32_t gpu_pull_bulk(Raster_State *rs, const uint32_t *ids, uint32_t count) {
  const uint32_t provoking = g_gpu_draw.flat_mask && rs->provoking_last ? 2u : 0u;
  return gpu_pull_bulk_ordered(rs, ids, count, provoking);
}

/* The rest of a pooled-index triangle list, [done, count), at once: the
 * record reads the indices from the index pool, so only their range is
 * needed here - a min/max over the guest's bytes instead of each id
 * through the assembler (Super Mario Odyssey pools ~1.3 M indices a
 * frame; walking them was most of the GPU thread's run_draw). False when
 * the record cannot take them so (a restart, a span past the data window):
 * the caller assembles them as before. */
#define INDEX_SCAN_BATCH 4096u
static bool gpu_index_fast(Raster_State *rs, const Gpu_Memory *mem, uint32_t done, uint32_t count, bool restart,
                           uint32_t restart_value) {
  Gpu_Draw *g = &g_gpu_draw;
  if (!g->index_va || !g->active || g->dead || !g->pull || !g->prepared || !g->shader_id || g->flat_mask || g->records ||
      g->index_count != done || done % 3u || count % 3u || count != g->index_total)
    return false;
  static uint8_t bytes[INDEX_SCAN_BATCH * 4u];
  const uint32_t size = g->index_size;
  uint32_t lo = UINT32_MAX, hi = 0;
  for (uint32_t at = done; at < count;) {
    const uint32_t n = count - at < INDEX_SCAN_BATCH ? count - at : INDEX_SCAN_BATCH;
    if (!mem->read(mem->user, g->index_va + (uint64_t)at * size, bytes, (uint64_t)n * size)) return false;
    if (size == 2u) {
      const uint16_t *v = (const uint16_t *)(const void *)bytes;
      for (uint32_t i = 0; i < n; i++) {
        if (restart && v[i] == restart_value) return false;
        lo = v[i] < lo ? v[i] : lo;
        hi = v[i] > hi ? v[i] : hi;
      }
    } else {
      const uint32_t *v = (const uint32_t *)(const void *)bytes;
      for (uint32_t i = 0; i < n; i++) {
        if (restart && v[i] == restart_value) return false;
        lo = v[i] < lo ? v[i] : lo;
        hi = v[i] > hi ? v[i] : hi;
      }
    }
    at += n;
  }
  lo += (uint32_t)g->base_vertex;
  hi += (uint32_t)g->base_vertex;
  if (g->index_count) {
    lo = g->id_lo < lo ? g->id_lo : lo;
    hi = g->id_hi > hi ? g->id_hi : hi;
  }
  if (pull_copy_bytes(g, lo, hi) > pull_budget(g)) return false;
  g->id_lo = lo;
  g->id_hi = hi;
  g->ids_from = done;
  g->index_count = count;
  rs->ctx->r->gpu_stats.triangles += (count - done) / 3u;
  rs->ctx->r->gpu_stats.bulk_triangles += (count - done) / 3u;
  rs->ctx->r->gpu_stats.fast_index_draws++;
  return true;
}

/* The all-ones index a strip of this index format restarts at in WebGPU
 * (stripIndexFormat). */
static uint32_t strip_restart_index(uint32_t size) { return size == 2u ? 0xFFFFu : 0xFFFFFFFFu; }

/* A whole pulled indexed triangle strip as the guest's own indices, drawn
 * as a strip (GPU_DRAW_STRIP): Tears of the Kingdom's strips are 16-bit
 * and restart at 0xFFFF, as WebGPU's do, so nothing is read into
 * triangles here and the record carries no indices. Its first triangle
 * prepared the draw through the assembler (done == 3). Without flat
 * varyings: a strip's triangles start at another corner than the
 * assembler's. False when the record cannot take it so; the caller goes
 * on as for any strip. */
static bool gpu_index_fast_strip(Raster_State *rs, const Gpu_Memory *mem, uint32_t done, uint32_t count, bool restart,
                                 uint32_t restart_value) {
  Gpu_Draw *g = &g_gpu_draw;
  const uint32_t size = g->index_size;
  const uint32_t all_ones = strip_restart_index(size);
  if (!g->index_va || !g->active || g->dead || !g->pull || !g->prepared || !g->shader_id || g->flat_mask || g->records ||
      done != TRIANGLE_INDICES || g->index_count != TRIANGLE_INDICES || count != g->index_total ||
      (uint64_t)count * TRIANGLE_INDICES > GPU_MAX_INDICES || (restart && restart_value != all_ones))
    return false;
  static uint8_t bytes[INDEX_SCAN_BATCH * 4u];
  uint32_t lo = UINT32_MAX, hi = 0, triangles = 0, run = 0;
  for (uint32_t at = 0; at < count;) {
    const uint32_t n = count - at < INDEX_SCAN_BATCH ? count - at : INDEX_SCAN_BATCH;
    if (!mem->read(mem->user, g->index_va + (uint64_t)at * size, bytes, (uint64_t)n * size)) return false;
    for (uint32_t i = 0; i < n; i++) {
      const uint32_t v = size == 2u ? ((const uint16_t *)(const void *)bytes)[i] : ((const uint32_t *)(const void *)bytes)[i];
      if (v == all_ones) {
        if (!restart) return false; /* WebGPU would restart there; the guest does not */
        run = 0;
        continue;
      }
      lo = v < lo ? v : lo;
      hi = v > hi ? v : hi;
      if (++run >= TRIANGLE_INDICES) triangles++;
    }
    at += n;
  }
  if (lo > hi) return false; /* restarts only */
  lo += (uint32_t)g->base_vertex;
  hi += (uint32_t)g->base_vertex;
  lo = g->id_lo < lo ? g->id_lo : lo;
  hi = g->id_hi > hi ? g->id_hi : hi;
  if (pull_copy_bytes(g, lo, hi) > pull_budget(g)) return false;
  g->id_lo = lo;
  g->id_hi = hi;
  g->ids_from = 0;
  g->index_count = count;
  g->strip = true;
  g->strip_provoking = rs->provoking_last ? 2u : 0u;
  rs->ctx->r->gpu_stats.triangles += triangles - 1u; /* the first one was counted as it prepared the draw */
  rs->ctx->r->gpu_stats.bulk_triangles += triangles - 1u;
  rs->ctx->r->gpu_stats.fast_index_draws++;
  return true;
}

/* gpu_index_fast_strip's strip into g_gpu_indices as a triangle list, as
 * the assembler would have given it: the record carries it after all. */
static void gpu_index_materialize_strip(const Gpu_Memory *mem) {
  Gpu_Draw *g = &g_gpu_draw;
  static uint8_t bytes[INDEX_SCAN_BATCH * 4u];
  const uint32_t size = g->index_size, all_ones = strip_restart_index(size);
  uint32_t out = 0, run = 0, a = 0, b = 0;
  for (uint32_t at = 0; at < g->index_count;) {
    const uint32_t n = g->index_count - at < INDEX_SCAN_BATCH ? g->index_count - at : INDEX_SCAN_BATCH;
    if (!mem->read(mem->user, g->index_va + (uint64_t)at * size, bytes, (uint64_t)n * size)) memset(bytes, 0, sizeof(bytes));
    for (uint32_t i = 0; i < n; i++) {
      const uint32_t v = size == 2u ? ((const uint16_t *)(const void *)bytes)[i] : ((const uint32_t *)(const void *)bytes)[i];
      if (v == all_ones) {
        run = 0;
        continue;
      }
      const uint32_t id = v + (uint32_t)g->base_vertex;
      if (run >= 2u) {
        /* As assemble_bulk_strip: an odd triangle's first vertex is a. */
        const bool odd = run % 2u != 0, first = g->strip_provoking == 0;
        const uint32_t t[TRIANGLE_INDICES] = {odd && !first ? b : a, !odd ? b : first ? id : a, odd && first ? b : id};
        for (uint32_t k = 0; k < TRIANGLE_INDICES; k++) g_gpu_indices[out++] = t[(g->strip_provoking + k) % TRIANGLE_INDICES];
      }
      a = b;
      b = id;
      run++;
    }
    at += n;
  }
  g->index_count = out;
  g->ids_from = out;
  g->strip = false;
}

/* The ids gpu_index_fast left in guest memory, into g_gpu_indices: the
 * record carries them after all (the index pool could not take them). */
static void gpu_index_materialize(const Gpu_Memory *mem) {
  Gpu_Draw *g = &g_gpu_draw;
  if (g->strip) {
    gpu_index_materialize_strip(mem);
    return;
  }
  static uint8_t bytes[INDEX_SCAN_BATCH * 4u];
  const uint32_t size = g->index_size;
  for (uint32_t at = g->ids_from; at < g->index_count;) {
    const uint32_t n = g->index_count - at < INDEX_SCAN_BATCH ? g->index_count - at : INDEX_SCAN_BATCH;
    if (!mem->read(mem->user, g->index_va + (uint64_t)at * size, bytes, (uint64_t)n * size)) memset(bytes, 0, sizeof(bytes));
    read_indices(bytes, n, size, g_gpu_indices + at);
    for (uint32_t i = 0; i < n; i++) g_gpu_indices[at + i] += (uint32_t)g->base_vertex;
    at += n;
  }
  g->ids_from = g->index_count;
}

static void gpu_vs_triangle(Raster_State *rs, const Vertex *a, const Vertex *b, const Vertex *c, const Vertex *provoking) {
  const uint32_t ids[3] = {RAW_VERTEX_ID(a), RAW_VERTEX_ID(b), RAW_VERTEX_ID(c)};
  gpu_vs_primitive_ids(rs, ids, 3u, provoking == b ? 1u : (provoking == c ? 2u : 0u));
}

static void gpu_triangle(Raster_State *rs, const Vertex *a, const Vertex *b, const Vertex *c, const Vertex *provoking) {
  Gpu_Draw *g = &g_gpu_draw;
  if (!g->active || g->dead) return;
  Screen_Vertex sv[3];
  to_screen(rs, a, &sv[0]);
  to_screen(rs, b, &sv[1]);
  to_screen(rs, c, &sv[2]);
  const int64_t area = (sv[1].fx - sv[0].fx) * (sv[2].fy - sv[0].fy) - (sv[1].fy - sv[0].fy) * (sv[2].fx - sv[0].fx);
  if (area == 0) return;
  const bool clockwise = area > 0; /* on screen, y down */
  const bool front = rs->no_faces || (rs->front_ccw ? !clockwise : clockwise);
  if (rs->cull) {
    if (rs->cull_face == CULL_FACE_BOTH) return;
    if (rs->cull_face == CULL_FACE_FRONT && front) return;
    if (rs->cull_face == CULL_FACE_BACK && !front) return;
  }
  if (!g->prepared) {
    g->prepared = true;
    if (!gpu_prepare(rs, &sv[0], provoking, front)) {
      g->dead = true;
      rs->ctx->r->gpu_stats.untranslated_draws++;
      return;
    }
  }
  if (g->stencil_split && g->stencil_face != (front ? 0u : 1u)) { /* the other face's triangles: a record of their own, in order */
    gpu_emit_draw(rs);
    g->stencil_face = front ? 0u : 1u;
  }
  if (g->vertex_bytes + 3u * g->stride > GPU_VERTEX_BYTES) gpu_emit_draw(rs);
  /* Clockwise on screen (y down) is counter-clockwise in NDC (y up): the
   * front face winds that way. */
  const bool keep = clockwise == front;
  gpu_put_vertex(rs, &sv[0], provoking);
  gpu_put_vertex(rs, keep ? &sv[1] : &sv[2], provoking);
  gpu_put_vertex(rs, keep ? &sv[2] : &sv[1], provoking);
  rs->ctx->r->gpu_stats.triangles++;
}

/* Whether a texture the draw samples holds what the draw itself changes:
 * each instance then samples what the ones before it drew. */
static bool gpu_samples_own_target(const Raster_State *rs) {
  const Raster3d *r = rs->ctx->r;
  const Gpu_Draw *g = &g_gpu_draw;
  for (uint32_t k = 0; k < g->texture_count; k++) {
    const uint32_t id = g->texture_id[k];
    if (!id) continue;
    if (id == g->depth_id && (rs->depth_write || rs->stencil)) return true;
    for (uint32_t i = 0; i < rs->target_count && i < MAX_TARGETS; i++)
      if (id == g->target_id[i]) return true;
    /* A volume, cube or array with one of its targets among its sources. */
    for (uint32_t i = 0; i < RASTER_GPU_GATHERS; i++)
      if (r->gpu_gathers[i].id == id && r->gpu_gathers[i].own) return true;
  }
  return false;
}

/* How many of the `wanted` instances the draw's record can make: more than
 * one only when it is the draw's only record, its vertices are pulled, and
 * nothing but the instance id and the instanced streams' elements differs
 * between them. */
static uint32_t gpu_merge_count(const Raster_State *rs, uint32_t wanted) {
  const Gpu_Draw *g = &g_gpu_draw;
  if (wanted < 2u) return 1;
  Raster3d_Gpu_Stats *stats = &rs->ctx->r->gpu_stats;
  if (!g->active || g->dead || !g->vs_mode || !g->pull || !g->index_count || g->records || g->prepared_shaded ||
      rs->stores_only || g->ps_window_writes || g->stencil_split || gpu_samples_own_target(rs)) {
    stats->merge_refused_other++;
    return 1;
  }
  uint32_t n = wanted < GPU_DRAW_MAX_INSTANCES ? wanted : GPU_DRAW_MAX_INSTANCES;
  /* The record carries the elements its instances read of each instanced
   * stream: as many as fit its data, and a descriptor's divisor. */
  Pull_Stream streams[RASTER_STREAMS];
  uint8_t stream_of[WGSL_VSI_MAX];
  uint32_t count = 0;
  if (!pull_streams(rs->ctx, g, streams, stream_of, &count)) return 1;
  uint64_t strides = 0;
  for (uint32_t k = 0; k < count; k++) {
    if (!streams[k].instanced) continue;
    strides += streams[k].stride;
    if (streams[k].divisor > WGSL_VSI_DIVISOR_MASK && streams[k].divisor - streams[k].phase < n)
      n = streams[k].divisor - streams[k].phase; /* one element */
  }
  const uint64_t copied = pull_copy_bytes(g, g->id_lo, g->id_hi), budget = pull_budget(g);
  if (strides && copied + (uint64_t)(n - 1u) * strides > budget) n = copied < budget ? (uint32_t)((budget - copied) / strides) + 1u : 1u;
  /* Elements a dispatch wrote are read from its mirror (which must hold
   * them all): guest memory has an old copy. */
  for (uint32_t k = 0; k < count && n > 1u; k++)
    if (streams[k].instanced && !gpu_mirror_uniform(streams[k].address, pull_instanced_bytes(&streams[k], n))) n = 1;
  if (n < 2u) stats->merge_refused_stream++;
  return n;
}

/* Ends the draw; how many instances (of `wanted`) its record made. */
static uint32_t gpu_draw_end(Raster_State *rs, uint32_t wanted) {
  Gpu_Draw *g = &g_gpu_draw;
  uint32_t made = 1;
  if (g->active && !g->dead) {
    g->instances = gpu_merge_count(rs, wanted);
    gpu_emit_draw(rs);
    if (g->instances > 1u && g->records == 1u) {
      made = g->instances;
      rs->ctx->r->gpu_stats.merged_draws++;
      rs->ctx->r->gpu_stats.merged_instances += made - 1u;
    }
  }
  g->active = false;
  return made;
}

/* ---- clears, presents, copies ---- */

static void gpu_clear(Raster3d *r, const uint32_t *regs, const Gpu_Memory *mem, uint32_t clear) {
  const bool color = (clear & 0x3cu) != 0;
  const bool depth = (clear & 1u) != 0;
  const bool stencil = (clear & 2u) != 0;
  Gpu_Rec_Clear c;
  memset(&c, 0, sizeof(c));
  Rect rect = {0, 0, 0, 0};
  if (color) {
    const uint32_t mrt = (clear >> 6) & 0xfu;
    const uint32_t select = regs[REG_CT_SELECT];
    const uint32_t target = mrt < 8u ? (select >> (4u + 3u * mrt)) & 7u : 0u;
    Surface_Desc d;
    if (clear_target_desc(r, regs, target, clear, &d)) {
      rect = (Rect){0, 0, (int32_t)d.width, (int32_t)d.height};
      rect_clear(&rect, regs);
      c.color_mask = (clear >> CLEAR_COMPONENTS_SHIFT) & CLEAR_COMPONENTS_MASK; /* CLEAR_COMPONENTS */
      if (rect.x0 < rect.x1 && rect.y0 < rect.y1 && c.color_mask) {
        const bool full = rect.x0 == 0 && rect.y0 == 0 && rect.x1 == (int32_t)d.width && rect.y1 == (int32_t)d.height &&
                          c.color_mask == 0xfu;
        Raster3d_Gpu_Surface *s = gpu_surface_get(r, &d, mem, !full);
        c.color_id = s->id;
        for (uint32_t i = 0; i < 4; i++) c.color[i] = regs[REG_CLEAR_COLOR + i];
        if (format_lacks_alpha(d.format)) { /* alpha reads as 1 there */
          c.color[3] = u32f(1.0f);
          c.color_mask |= 8u;
        }
        /* Integer targets hold what encode_color stores: each channel's low
         * bits (sign-extended for SINT, as sampling reads them back). */
        const Color_Format *f = color_format(d.format);
        if (f && (f->kind == KIND_UINT || f->kind == KIND_SINT)) {
          for (uint32_t i = 0; i < f->count; i++) {
            const uint32_t ch = f->channel[i], n = f->bits[i];
            if (ch == CH_PAD || n >= 32u) continue;
            const uint32_t mask = (1u << n) - 1u;
            uint32_t v = c.color[ch] & mask;
            if (f->kind == KIND_SINT && (v >> (n - 1u)) & 1u) v |= ~mask;
            c.color[ch] = v;
          }
        } else if (color_is_fixed(f)) { /* a format kept as floats (gpu_color_format) would hold more */
          for (uint32_t i = 0; i < 4u; i++) c.color[i] = u32f(clamp_fixed(f, f32(c.color[i])));
        }
        c.flags |= GPU_CLEAR_COLOR;
      }
    }
  }
  if (depth || stencil) {
    Surface_Desc d;
    if (clear_zeta_desc(r, regs, clear, &d)) {
      Rect zr = {0, 0, (int32_t)d.width, (int32_t)d.height};
      rect_clear(&zr, regs);
      const uint32_t sbyte = stencil_byte(d.format);
      const bool clear_depth = depth && d.format != ZT_S8;
      const uint8_t smask = (uint8_t)regs[REG_STENCIL_FRONT + 6u];
      const bool clear_stencil = stencil && sbyte != ZT_NO_STENCIL && smask;
      if ((clear_depth || clear_stencil) && zr.x0 < zr.x1 && zr.y0 < zr.y1) {
        if (c.flags) { /* a colour clear too: one record each */
          c.rect[0] = rect.x0;
          c.rect[1] = rect.y0;
          c.rect[2] = rect.x1 - rect.x0;
          c.rect[3] = rect.y1 - rect.y0;
          gpu_stream_write(r->gpu, GPU_REC_CLEAR, &c, sizeof(c));
          memset(&c, 0, sizeof(c));
        }
        Raster3d_Gpu_Surface *s = gpu_surface_get(r, &d, mem, false);
        s->changed = s->written;
        c.depth_id = s->id;
        if (clear_depth) c.flags |= GPU_CLEAR_DEPTH;
        if (clear_stencil) c.flags |= GPU_CLEAR_STENCIL;
        c.depth = regs[REG_Z_CLEAR];
        c.stencil = regs[REG_STENCIL_CLEAR] & 0xffu;
        c.stencil_mask = smask;
        rect = zr;
      }
    }
  }
  if (!c.flags) return;
  c.rect[0] = rect.x0;
  c.rect[1] = rect.y0;
  c.rect[2] = rect.x1 - rect.x0;
  c.rect[3] = rect.y1 - rect.y0;
  gpu_stream_write(r->gpu, GPU_REC_CLEAR, &c, sizeof(c));
}

bool raster3d_gpu_present(Raster3d *r, uint64_t cpu_address, uint32_t width, uint32_t height, const int32_t crop[4],
                          uint32_t flags) {
  if (!r || !r->gpu) return false;
  g_readback_all_due = true;
  Raster3d_Gpu_Surface *s = NULL;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES && !s; i++) {
    Raster3d_Gpu_Surface *c = &r->gpu_surfaces[i];
    if (c->in_use && !c->depth && c->cpu_address == cpu_address && c->width >= width) s = c;
  }
  if (!s) {
    static uint32_t missed; /* after the first GPU present: before it, guest memory is the picture */
    if (r->gpu_stats.presents && missed++ < PRESENT_MISS_LOG_LIMIT) {
      uint32_t live = 0, near = 0;
      for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) {
        const Raster3d_Gpu_Surface *c = &r->gpu_surfaces[i];
        if (!c->in_use) continue;
        live++;
        if (c->cpu_address == cpu_address) near = i + 1u;
      }
      const Raster3d_Gpu_Surface *n = near ? &r->gpu_surfaces[near - 1u] : NULL;
      log_warn("[gpu] present of 0x%llx (%ux%u): no render target there (%u live%s%ux%u%s)",
               (unsigned long long)cpu_address, width, height, live, n ? "; one there is " : "",
               n ? n->width : 0u, n ? n->height : 0u, n ? (n->depth ? " depth" : " colour") : "");
    }
    return false;
  }
  gpu_surface_touch(r, s);
  Gpu_Rec_Present p;
  memset(&p, 0, sizeof(p));
  p.id = s->id;
  p.rect[0] = crop[2] ? crop[0] : 0;
  p.rect[1] = crop[2] ? crop[1] : 0;
  p.rect[2] = crop[2] ? crop[2] : (int32_t)width;
  p.rect[3] = crop[2] ? crop[3] : (int32_t)(height < s->height ? height : s->height);
  p.flags = flags;
  gpu_stream_write(r->gpu, GPU_REC_PRESENT, &p, sizeof(p));
  vpool_frame(r);
  __atomic_fetch_add((uint32_t *)(void *)(r->gpu->header + GPU_STREAM_OFF_PRESENTS), 1u, __ATOMIC_RELAXED);
  if (__atomic_exchange_n(&r->gpu_record_requested, 0u, __ATOMIC_ACQ_REL)) {
    /* The old resources' destroys come before the mark, the new ones' creates after it. */
    gpu_drop_everything(r);
    const uint32_t kind = GPU_MARK_RECORDING;
    gpu_stream_write(r->gpu, GPU_REC_MARK, &kind, sizeof(kind));
    log_info("[gpu] recording mark after present %llu", (unsigned long long)r->gpu_stats.presents + 1u);
  }
  gpu_stream_publish(r->gpu);
  r->gpu_stats.presents++;
  return true;
}

static void compute_profiles_reset(void);

void raster3d_process_ended(Raster3d *r) {
  if (!r->ready) return;
  compute_profiles_reset();
  for (uint32_t i = 0; i < r->texture_slots; i++) r->textures[i].valid = false;
  r->surface_view_count = 0;
  for (uint32_t i = 0; i < RASTER_SURFACES; i++) {
    r->surfaces[i].in_use = false;
    r->surfaces[i].loaded = false;
    r->surfaces[i].dirty = false;
  }
  r->skip_draws = false; /* frame skip knows frames by their targets' addresses */
  r->frame_target_count[0] = r->frame_target_count[1] = 0;
  cbuf_held_reset();
  if (!r->gpu) { /* no consumer holds anything */
    raster3d_gpu_forget(r);
    return;
  }
  gpu_drop_everything(r);
  vpool_process_ended(r->gpu);
  gpu_stream_publish(r->gpu);
}

void raster3d_gpu_record(Raster3d *r) { __atomic_store_n(&r->gpu_record_requested, 1u, __ATOMIC_RELEASE); }

bool raster3d_gpu_copy(Raster3d *r, const Gpu_Memory *mem, const Raster3d_Surface_Ref *src,
                       const Raster3d_Surface_Ref *dst, const int32_t src_rect[4], const int32_t dst_rect[4],
                       bool linear) {
  if (!r || !r->gpu) return false;
  Raster3d_Gpu_Surface *from = gpu_surface_at(r, src->address, src->width);
  if (!from) return false;
  const Color_Format *f = color_format(dst->format);
  if (!f) return false;
  if (from->depth) {
    /* A depth buffer copied as colour of its texel size: Pokemon Scarlet
     * keeps full, half and quarter size copies of its depth each frame
     * this way (and samples them as Z24S8). Done on the CPU, row by row,
     * it took a seventh of the GPU thread's frame outdoors - and copied
     * stale bytes, as a GPU depth buffer is never read back into guest
     * memory. The GPU copy carries depth only: a shader cannot write
     * stencil. */
    Raster3d_Gpu_Surface *to = gpu_surface_at(r, dst->address, dst->width);
    if (from->bytes_per_pixel != f->bytes) return false;
    /* Never bound as a target (only sampled), or last as one of another
     * kind: a colour target in transient memory the depth copy reuses. */
    if (!to || !to->depth || to->bytes_per_pixel != f->bytes) {
      Surface_Desc z;
      memset(&z, 0, sizeof(z));
      z.address = dst->address;
      z.width = dst->width;
      z.height = dst->height;
      z.format = from->format;
      z.bytes_per_pixel = from->bytes_per_pixel;
      z.block_linear = dst->block_linear;
      z.block_height_log2 = dst->block_height_log2;
      z.block_depth_log2 = dst->block_depth_log2;
      z.pitch = dst->pitch;
      z.depth = true;
      to = gpu_surface_get(r, &z, mem, false);
    }
    if (to == from) return false;
    Gpu_Rec_Copy c;
    memset(&c, 0, sizeof(c));
    c.src_id = from->id;
    c.dst_id = to->id;
    memcpy(c.src_rect, src_rect, sizeof(c.src_rect));
    memcpy(c.dst_rect, dst_rect, sizeof(c.dst_rect));
    to->last_used = to->written = to->changed = ++r->tick;
    to->stale = false; /* the copy is newer than what the guest wrote there */
    to->last_frame = r->texture_epoch;
    gpu_stream_write(r->gpu, GPU_REC_COPY, &c, sizeof(c));
    r->gpu_stats.copies++;
    r->gpu_stats.depth_copies++;
    return true;
  }
  Surface_Desc d;
  memset(&d, 0, sizeof(d));
  d.address = dst->address;
  d.width = dst->width;
  d.height = dst->height;
  d.format = dst->format;
  d.bytes_per_pixel = f->bytes;
  d.block_linear = dst->block_linear;
  d.block_height_log2 = dst->block_height_log2;
  d.block_depth_log2 = dst->block_depth_log2;
  d.pitch = dst->pitch;
  /* A slice's guest bytes go through the staging buffer with those between them. */
  if (d.block_depth_log2 && surface_guest_bytes(&d) > RASTER_MAX_GPU_TARGET_BYTES) return false;
  gpu_surface_refresh(r, from, mem);
  const bool full = dst_rect[0] == 0 && dst_rect[1] == 0 && dst_rect[2] == (int32_t)dst->width &&
                    dst_rect[3] == (int32_t)dst->height;
  Raster3d_Gpu_Surface *to = gpu_surface_get(r, &d, mem, !full);
  Gpu_Rec_Copy c;
  memset(&c, 0, sizeof(c));
  c.src_id = from->id;
  c.dst_id = to->id;
  memcpy(c.src_rect, src_rect, sizeof(c.src_rect));
  memcpy(c.dst_rect, dst_rect, sizeof(c.dst_rect));
  c.filter = linear ? 1u : 0u;
  /* By the formats the blit names, whatever the source was drawn as.
   * Pokemon Scarlet photographs the screen this way (sRGB to plain) and
   * shows the photo as linear colour: with the bytes kept, the picture on
   * a new Gym Badge's page came out pale. */
  const Color_Format *source = color_format(src->format);
  if (source && (source->kind == KIND_SRGB) != (f->kind == KIND_SRGB))
    c.convert = f->kind == KIND_SRGB ? GPU_COPY_TO_SRGB : GPU_COPY_TO_LINEAR;
  gpu_stream_write(r->gpu, GPU_REC_COPY, &c, sizeof(c));
  r->gpu_stats.copies++;
  return true;
}

/* ---- draws -------------------------------------------------------- */

static Draw_Context g_draw_context; /* large (vertex windows); one draw at a time */
#define SKIP_LOG_PROGRAMS 64u /* skipped draws: the pixel programs logged */

/* Diagnostics: VOLAND_READBACK_ALL=BYTES reads every GPU target of at
 * most BYTES drawn since back into guest memory once a frame (the first
 * draw after a present), for a guest CPU that reads a render target
 * directly. Slow. Logs the first READBACK_ALL_LOG_LIMIT surfaces read. */
#define READBACK_ALL_LOG_LIMIT 256u
#define READBACK_ALL_PASS_LOG_LIMIT 5u
#define READBACK_ALL_PASS_LOG_EVERY 500u
/* VOLAND_READBACK_ONLY=WxH:FORMAT[,WxH:FORMAT...] (format in hex; 0 for any
 * of the three) narrows the pass to those kinds, to find the one a title
 * reads back (a list halves the candidates per run). */
#define READBACK_ONLY_MAX_KINDS 16u
static bool readback_only_allows(const Raster3d_Gpu_Surface *s) {
  static int kinds = -1;
  static unsigned width[READBACK_ONLY_MAX_KINDS], height[READBACK_ONLY_MAX_KINDS], format[READBACK_ONLY_MAX_KINDS];
  if (kinds < 0) {
    kinds = 0;
    const char *v = getenv("VOLAND_READBACK_ONLY");
    for (const char *at = v; at && *at && kinds < (int)READBACK_ONLY_MAX_KINDS;) {
      if (sscanf(at, "%ux%u:%x", &width[kinds], &height[kinds], &format[kinds]) != 3) {
        log_warn("[gpu] VOLAND_READBACK_ONLY=%s: want WxH:FORMAT[,...], reading every kind", v);
        kinds = 0;
        break;
      }
      kinds++;
      at = strchr(at, ',');
      if (at) at++;
    }
  }
  if (!kinds) return true;
  for (int k = 0; k < kinds; k++)
    if ((!width[k] || s->width == width[k]) && (!height[k] || s->height == height[k]) && (!format[k] || s->format == format[k])) return true;
  return false;
}

static void readback_all(Raster3d *r, const Gpu_Memory *mem) {
  static uint32_t logged[2], passes;
  uint32_t used = 0, fresh = 0, small = 0, read = 0;
  g_readback_all_due = false;
  for (uint32_t i = 0; i < r->gpu_surface_end; i++) {
    const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    const uint64_t bytes = (uint64_t)s->width * s->height * s->bytes_per_pixel;
    if (!s->in_use || !s->cpu_address) continue;
    used++;
    if (s->read_back == s->written) continue;
    fresh++;
    if (bytes > (uint64_t)g_readback_all || !gpu_surface_writes_back(s)) {
      /* What this pass cannot cover: one line per kind (a target the CPU
       * reads among them would still read stale bytes). */
      static uint64_t uncovered[READBACK_ALL_LOG_LIMIT];
      static uint32_t kinds;
      const uint64_t kind = ((uint64_t)s->format << 40) | ((uint64_t)s->depth << 39) | ((uint64_t)s->width << 20) | s->height;
      bool known = false;
      for (uint32_t k = 0; k < kinds; k++) known = known || uncovered[k] == kind;
      if (!known && kinds < READBACK_ALL_LOG_LIMIT) {
        uncovered[kinds++] = kind;
        log_info("[gpu] readback-all: NOT covered %s %ux%u format 0x%x (gpu fmt %u, %u B/px) at gpu %llx: %s",
                 s->depth ? "depth" : "colour", s->width, s->height, s->format, s->gpu_format, s->bytes_per_pixel,
                 (unsigned long long)s->address,
                 bytes > RASTER_MAX_GPU_TARGET_BYTES || bytes > (uint64_t)g_readback_all ? "too big" : "format not written back");
      }
      continue;
    }
    small++;
    const bool chosen = readback_only_allows(s);
    /* One line per kind and layout: a title draws some every frame. Those
     * read and those left out count apart, so a long list of the second
     * cannot hide a target read late (one drawn as an area loads). */
    static uint64_t seen[2][READBACK_ALL_LOG_LIMIT];
    const uint64_t kind = ((uint64_t)s->format << 41) | ((uint64_t)s->block_linear << 40) | ((uint64_t)s->width << 20) | s->height;
    bool known = false;
    for (uint32_t k = 0; k < logged[chosen]; k++) known = known || seen[chosen][k] == kind;
    if (!known && logged[chosen] < READBACK_ALL_LOG_LIMIT) {
      seen[chosen][logged[chosen]++] = kind;
      log_info("[gpu] readback-all: %s %s %ux%u %s format 0x%x at gpu %llx (cpu %llx)", chosen ? "reads" : "leaves out",
               s->depth ? "depth" : "colour", s->width, s->height, s->block_linear ? "tiled" : "in rows", s->format,
               (unsigned long long)s->address, (unsigned long long)s->cpu_address);
    }
    if (!chosen) continue;
    const uint64_t before = r->gpu_stats.readbacks;
    raster3d_gpu_read_back(r, mem, s->address, s->guest_bytes);
    if (r->gpu_stats.readbacks == before) continue;
    read++;
    textures_invalidate(r, s->address, s->guest_bytes);
  }
  if (passes < READBACK_ALL_PASS_LOG_LIMIT || passes % READBACK_ALL_PASS_LOG_EVERY == 0)
    log_info("[gpu] readback-all pass %u: %u surfaces, %u drawn since read, %u small enough, %u read (%llu failures)",
             passes, used, fresh, small, read, (unsigned long long)r->gpu_stats.readback_failures);
  passes++;
}

/* Diagnostics: VOLAND_FIND_REPEAT_CB=SLOT logs (once per address) each
 * constant buffer in SLOT, any stage, that holds REPEAT_CB_ENTRIES vec4s
 * sharing one non-zero xyz with different w - Tears of the Kingdom's
 * ability highlights all at one point - with its guest CPU address. */
#define REPEAT_CB_ENTRIES 6u
#define REPEAT_CB_LOG_LIMIT 24u
static int32_t g_find_repeat_cb = -2;
static void find_repeat_cb(const Raster3d_Bindings *bindings, const Gpu_Memory *mem) {
  static uint64_t seen[REPEAT_CB_LOG_LIMIT];
  static uint32_t logged;
  if (logged >= REPEAT_CB_LOG_LIMIT) return;
  for (uint32_t g = 0; g < RASTER_BIND_GROUPS; g++) {
    const uint64_t va = bindings->address[g][g_find_repeat_cb];
    uint32_t w[REPEAT_CB_ENTRIES * 4u];
    if (!va || bindings->size[g][g_find_repeat_cb] < sizeof(w) || !mem->read(mem->user, va, w, sizeof(w))) continue;
    bool repeat = (w[0] | w[1] | w[2]) != 0u, differs = false;
    for (uint32_t k = 1; k < REPEAT_CB_ENTRIES && repeat; k++) {
      repeat = w[4u * k] == w[0] && w[4u * k + 1u] == w[1] && w[4u * k + 2u] == w[2];
      differs = differs || w[4u * k + 3u] != w[3];
    }
    if (!repeat || !differs) continue;
    bool known = false;
    for (uint32_t i = 0; i < logged; i++) known = known || seen[i] == va;
    if (known) continue;
    seen[logged++] = va;
    uint64_t cpu = 0;
    if (!mem->translate || !mem->translate(mem->user, va, &cpu)) cpu = 0;
    float f[4];
    memcpy(f, w, sizeof(f));
    log_info("[gpu] repeat cb%d (stage %u) at gpu %llx cpu %llx: %.3f %.3f %.3f w %.4f", g_find_repeat_cb, g,
             (unsigned long long)va, (unsigned long long)cpu, (double)f[0], (double)f[1], (double)f[2], (double)f[3]);
  }
}

/* ---- stream output (transform feedback) ---------------------------- */

#define STREAM_OUT_BUFFERS 4u
#define STREAM_OUT_MAX_COMPONENTS (REG_STREAM_OUT_LAYOUT_STRIDE * 4u) /* a layout byte each */
#define STREAM_OUT_MAX_SOURCE 65536u /* vertices one draw streams out */
#define STREAM_OUT_LOG_LIMIT 8u

/* The source vertex the o-th streamed vertex comes from: primitives are
 * written whole, one after another, strips and fans as separate ones. */
static uint32_t stream_out_source(uint32_t topology, const uint32_t *src, uint32_t o) {
  const uint32_t k = o / TRIANGLE_INDICES, j = o % TRIANGLE_INDICES;
  switch (topology) {
  case TOPOLOGY_LINE_STRIP: return src[o / 2u + o % 2u];
  case TOPOLOGY_TRIANGLE_STRIP: return (k & 1u) && j < 2u ? src[k + 1u - j] : src[k + j];
  case TOPOLOGY_TRIANGLE_FAN: return j ? src[k + j] : src[0];
  default: return src[o];
  }
}

/* How many vertices n source vertices stream out as. */
static uint32_t stream_out_count(uint32_t topology, uint32_t n) {
  switch (topology) {
  case TOPOLOGY_LINES: return n - n % 2u;
  case TOPOLOGY_LINE_STRIP: return n >= 2u ? 2u * (n - 1u) : 0u;
  case TOPOLOGY_TRIANGLES: return n - n % TRIANGLE_INDICES;
  case TOPOLOGY_TRIANGLE_STRIP:
  case TOPOLOGY_TRIANGLE_FAN: return n >= TRIANGLE_INDICES ? TRIANGLE_INDICES * (n - 2u) : 0u;
  default: return n;
  }
}

/* The draw's vertex program and its constant-buffer group, or NULL. */
static const Sm_Program *draw_vertex_program(Raster3d *r, const uint32_t *regs, const Gpu_Memory *mem, uint32_t *group) {
  const uint64_t region = addr40(regs[REG_PROGRAM_REGION], regs[REG_PROGRAM_REGION + 1u]);
  for (uint32_t j = 0; j < PIPELINE_STAGES; j++) {
    const uint32_t *p = regs + REG_PIPELINE + j * REG_PIPELINE_STRIDE;
    const uint32_t type = (p[0] >> 4) & 0xfu;
    if (!(p[0] & 1u) || (type != SM_STAGE_VERTEX && type != 0u)) continue;
    *group = p[4] & 7u;
    return program_get(r, region + p[1], mem);
  }
  return NULL;
}

/* The draw context set up to run vertex program `vs` alone
 * (vertex_program_run) before the draw itself. */
static Draw_Context *vertex_context(Raster3d *r, const uint32_t *regs, const Raster3d_Bindings *bindings, const Gpu_Memory *mem,
                                    const Raster3d_Draw *draw, const Sm_Program *vs, uint32_t vs_group) {
  Draw_Context *ctx = &g_draw_context;
  ctx->r = r;
  ctx->regs = regs;
  ctx->mem = mem;
  ctx->instance = draw->instance;
  ctx->thread = r->thread;
  ctx->resolver.ctx = ctx;
  ctx->resolver.count = 0;
  ctx->vs = vs;
  ctx->ps = NULL;
  memset(ctx->window_size, 0, sizeof(ctx->window_size));
  env_setup(ctx, 0, vs, bindings, vs_group);
  return ctx;
}

#define STREAM_OUT_SHADED 4096u                       /* distinct vertices shaded at a time */
#define STREAM_OUT_ROW_WORDS (STREAM_OUT_SHADED * 16u) /* ...and the outputs kept of them */
#define STREAM_OUT_SEGMENT 16384u                     /* vertices streamed out at a time */
#define STREAM_OUT_SLOTS 8192u                        /* vertex id -> row: a power of two over STREAM_OUT_SHADED */
#define STREAM_OUT_SLOT_SHIFT 19u                     /* 32 - log2(STREAM_OUT_SLOTS) */
#define STREAM_OUT_SLOT_MUL 0x9E3779B1u
#define STREAM_OUT_STAGING_WORDS 4096u
#define STREAM_OUT_SHARE (2u * SM_LANES)              /* vertices a worker takes at a time */
#define STREAM_OUT_SHARED_MIN (4u * STREAM_OUT_SHARE) /* fewer are not worth waking the helpers for */

/* Where each streamed vertex goes, and which outputs. */
typedef struct Stream_Out_Buffers {
  uint64_t va[STREAM_OUT_BUFFERS];
  uint32_t limit[STREAM_OUT_BUFFERS], start[STREAM_OUT_BUFFERS], comps[STREAM_OUT_BUFFERS], stride[STREAM_OUT_BUFFERS];
  uint32_t first[STREAM_OUT_BUFFERS]; /* the buffer's words within a vertex's row */
  uint32_t row;                       /* words a vertex keeps */
  uint8_t layout[STREAM_OUT_BUFFERS][STREAM_OUT_MAX_COMPONENTS];
} Stream_Out_Buffers;

static struct {
  uint32_t id[STREAM_OUT_SHADED];       /* the distinct vertices, by row */
  uint32_t rows[STREAM_OUT_ROW_WORDS];  /* their outputs */
  uint16_t row_of[STREAM_OUT_SEGMENT];  /* each streamed vertex's row */
  uint16_t slot[STREAM_OUT_SLOTS];      /* row + 1; 0: free */
  uint32_t staging[STREAM_OUT_STAGING_WORDS];
} g_stream_out;
static Draw_Context g_stream_out_contexts[WORKERS_MAX - 1u]; /* the helpers' */

typedef struct Stream_Out_Job {
  Draw_Context *caller;
  Workers *workers;
  const Stream_Out_Buffers *to;
  uint32_t vertices;
  uint32_t next;    /* workers_take: shares of STREAM_OUT_SHARE */
  uint32_t faulted; /* atomic */
} Stream_Out_Job;

static bool compute_read_unlocked(void *user, uint64_t va, void *out, uint32_t size);
static bool program_keeps_groups_serial(const Sm_Program *program);
static const char *program_cpu_only_reason(const Sm_Program *program);

/* Shades shares of the distinct vertices into their rows. Guest memory is
 * only read: the caller writes the buffers after the join. */
static void stream_out_task(void *user, uint32_t index, uint32_t count) {
  (void)count;
  Stream_Out_Job *job = (Stream_Out_Job *)user;
  Draw_Context *ctx = index ? &g_stream_out_contexts[index - 1u] : job->caller;
  const Stream_Out_Buffers *to = job->to;
  const Sm_Thread *t = ctx->thread;
  for (;;) {
    const uint32_t first = workers_take(job->workers, &job->next) * STREAM_OUT_SHARE;
    if (first >= job->vertices || __atomic_load_n(&job->faulted, __ATOMIC_RELAXED)) return;
    const uint32_t end = job->vertices - first < STREAM_OUT_SHARE ? job->vertices : first + STREAM_OUT_SHARE;
    for (uint32_t v = first; v < end; v += SM_LANES) {
      const uint32_t lanes = end - v < SM_LANES ? end - v : SM_LANES;
      if (!vertex_program_exec(ctx, g_stream_out.id + v, lanes)) {
        __atomic_store_n(&job->faulted, 1u, __ATOMIC_RELAXED);
        return;
      }
      for (uint32_t b = 0; b < STREAM_OUT_BUFFERS; b++)
        for (uint32_t k = 0; k < to->comps[b]; k++) {
          const uint32_t *from = t->attr_out[to->layout[b][k]];
          uint32_t *out = g_stream_out.rows + (size_t)v * to->row + to->first[b] + k;
          for (uint32_t l = 0; l < lanes; l++) out[(size_t)l * to->row] = from[l];
        }
    }
  }
}

/* A helper's own context for the caller's draw: its own thread, vertex
 * windows and texture cache; the constant buffers are shared. */
static void stream_out_context(Draw_Context *ctx, const Draw_Context *from, Sm_Thread *thread) {
  memcpy(ctx, from, offsetof(Draw_Context, window_base));
  memset(ctx->window_size, 0, sizeof(ctx->window_size));
  ctx->thread = thread;
  ctx->resolver.ctx = ctx;
  ctx->env[0].user = &ctx->resolver;
}

/* Shades g_stream_out.id[0..vertices), on the idle workers too when
 * `shared`. False on a fault. */
static bool stream_out_shade(Raster3d *r, Draw_Context *ctx, const Stream_Out_Buffers *to, uint32_t vertices, bool shared) {
  Stream_Out_Job job = {ctx, &r->workers, to, vertices, 0, 0};
  uint32_t n = 1;
  if (shared && vertices >= STREAM_OUT_SHARED_MIN) {
    const uint32_t shares = (vertices + STREAM_OUT_SHARE - 1u) / STREAM_OUT_SHARE;
    n = r->workers.count < shares ? r->workers.count : shares;
  }
  if (n > 1u) {
    /* Reads need no lock (compute's workers read this way too). */
    ctx->env[0].global_read = compute_read_unlocked;
    for (uint32_t i = 1; i < n; i++) stream_out_context(&g_stream_out_contexts[i - 1u], ctx, r->band_threads[i]);
    r->stats.stream_out_shared++;
    workers_run(&r->workers, n, stream_out_task, &job);
  } else {
    stream_out_task(&job, 0, 1);
  }
  if (job.faulted) vertex_program_fault(ctx);
  r->stats.stream_out_shaded += vertices;
  return !job.faulted;
}

/* Writes streamed vertices [o, o + count), whose rows are row_of, to
 * buffer b as far as it has room. */
static void stream_out_write(const Gpu_Memory *mem, const Stream_Out_Buffers *to, uint32_t b, uint32_t o, uint32_t count) {
  const uint32_t comps = to->comps[b], stride = to->stride[b], bytes = comps * 4u;
  if (!comps || (uint64_t)to->start[b] + bytes > to->limit[b]) return;
  const uint32_t room = (to->limit[b] - to->start[b] - bytes) / stride + 1u; /* vertices the buffer holds */
  if (o >= room) return;
  const uint32_t fit = room - o < count ? room - o : count;
  const uint64_t at = to->va[b] + to->start[b] + (uint64_t)o * stride;
  const uint32_t *rows = g_stream_out.rows + to->first[b];
  if (stride != bytes) {
    for (uint32_t i = 0; i < fit; i++)
      (void)mem->write(mem->user, at + (uint64_t)i * stride, rows + (size_t)g_stream_out.row_of[i] * to->row, bytes);
    return;
  }
  const uint32_t batch = STREAM_OUT_STAGING_WORDS / comps;
  for (uint32_t i = 0; i < fit; i += batch) {
    const uint32_t n = fit - i < batch ? fit - i : batch;
    for (uint32_t j = 0; j < n; j++)
      memcpy(g_stream_out.staging + (size_t)j * comps, rows + (size_t)g_stream_out.row_of[i + j] * to->row, bytes);
    (void)mem->write(mem->user, at + (uint64_t)i * bytes, g_stream_out.staging, (uint64_t)n * bytes);
  }
}

/* The program changes guest memory as it runs. */
static bool program_writes_memory(const Sm_Program *program) {
  for (uint32_t i = 0; i < program->word_count; i++) {
    const uint32_t op = program->insns[i].op;
    if (op == SM_OP_ST || op == SM_OP_STG || sm_is_global_atomic((uint16_t)op) || op == SM_OP_SUST || op == SM_OP_SUATOM ||
        op == SM_OP_SURED)
      return true;
  }
  return false;
}

/* Why a stream-output draw runs on the CPU: Raster3d_Gpu_Stats.stream_out_cpu's entries. */
typedef enum Stream_Out_Cpu {
  STREAM_OUT_CPU_DRAW,    /* indexed, or its primitives stream out as others */
  STREAM_OUT_CPU_PROGRAM, /* samples, reads or writes memory, or does not translate */
  STREAM_OUT_CPU_BUFFERS, /* not whole words, or too full for the draw */
  STREAM_OUT_CPU_POOL,    /* streams or buffers the vertex pool cannot hold */
  STREAM_OUT_CPU_ONCE,    /* a buffer the game has not written in the frames before (stream_out_again) */
  STREAM_OUT_CPU_READ,    /* its vertices are read other than as pooled streams (stream_out_elsewhere) */
  STREAM_OUT_CPU_REASONS,
} Stream_Out_Cpu;
_Static_assert(STREAM_OUT_CPU_REASONS == RASTER_STREAM_OUT_CPU_REASONS, "a counter for each reason");
_Static_assert(STREAM_OUT_BUFFERS == WGSL_SO_BUFFERS, "the GPU form has the buffers of the registers");

/* The draw's stream output as a compute dispatch: its vertex program over
 * vertices [first, first + n), reading its streams from the vertex pool and
 * storing the outputs there, where the draws that follow read them. Guest
 * memory keeps its old bytes, as after a compute dispatch (gpu_mirror.h).
 * False, with the reason counted: the CPU does it. */
static bool stream_out_on_gpu(Raster3d *r, Draw_Context *ctx, const Raster3d_Draw *draw, const Stream_Out_Buffers *to, uint32_t n) {
  const Sm_Program *vs = ctx->vs;
  uint64_t *cpu = r->gpu_stats.stream_out_cpu;
  if (!r->gpu || r->stream_out_cpu || r->cpu_vertices || r->no_vertex_pull) return false;
  if (draw->kind != RASTER_DRAW_ARRAYS || stream_out_count(draw->topology, n) != n || draw->topology == TOPOLOGY_LINE_STRIP ||
      draw->topology == TOPOLOGY_TRIANGLE_STRIP || draw->topology == TOPOLOGY_TRIANGLE_FAN) {
    cpu[STREAM_OUT_CPU_DRAW]++;
    return false;
  }
  if (vs->texture_pc_count || wgsl_reads_globals(vs) || program_writes_memory(vs) || program_cpu_only_reason(vs)) {
    cpu[STREAM_OUT_CPU_PROGRAM]++;
    return false;
  }
  for (uint32_t b = 0; b < STREAM_OUT_BUFFERS; b++) {
    if (!to->comps[b]) continue;
    if (((to->va[b] + to->start[b]) & 3u) || (to->stride[b] & 3u) || to->stride[b] < to->comps[b] * 4u ||
        to->row > WGSL_SO_MAX_WORDS ||
        (uint64_t)to->start[b] + (uint64_t)(n - 1u) * to->stride[b] + to->comps[b] * 4u > to->limit[b]) {
      cpu[STREAM_OUT_CPU_BUFFERS]++;
      return false;
    }
  }
  /* The program's stream-output form (g_gpu_draw is between draws). */
  bool again = true;
  for (uint32_t b = 0; b < STREAM_OUT_BUFFERS; b++)
    if (to->comps[b] && !stream_out_again(to->va[b] + to->start[b])) again = false;
  if (!again && !r->stream_out_at_once && !draw_streams_in_pool(ctx, draw)) {
    cpu[STREAM_OUT_CPU_ONCE]++;
    return false;
  }
  if (stream_out_kept_on_cpu(vs->hash)) {
    cpu[STREAM_OUT_CPU_READ]++;
    return false;
  }
  Gpu_Draw *g = &g_gpu_draw;
  Wgsl_Program_Desc *d = &g->vs_desc;
  program_desc(r, vs, &ctx->env[0], d);
  d->texture_count = 0;
  d->varying_count = 0;
  d->flat_mask = 0;
  d->hw_sample_mask = 0;
  d->hw_cube_mask = 0;
  d->cube_array_mask = 0;
  d->planar_mask = 0;
  d->folded_mask = 0;
  memset(d->perspective, 0, sizeof(d->perspective));
  memset(d->output_word, 0xff, sizeof(d->output_word));
  d->vertex_pull = true;
  d->stream_out = true;
  for (uint32_t b = 0; b < STREAM_OUT_BUFFERS; b++) {
    d->so_comps[b] = (uint8_t)to->comps[b];
    if (to->comps[b]) memcpy(d->so_word + to->first[b], to->layout[b], to->comps[b]);
  }
  for (uint32_t v = 0; v < SM_ATTR_GENERIC_COUNT; v++)
    if (d->input_location[v] < d->input_count) g->input_vector[d->input_location[v]] = (uint8_t)v;
  Pull_Stream streams[RASTER_STREAMS];
  uint8_t stream_of[WGSL_VSI_MAX];
  uint32_t stream_count = 0;
  const bool pulls = d->input_count <= WGSL_VSI_MAX && pull_streams(ctx, g, streams, stream_of, &stream_count);
  const uint32_t shader = pulls ? gpu_shader_for(r, vs, d) : GPU_SHADER_FAILED;
  if (shader == GPU_SHADER_FAILED) {
    cpu[STREAM_OUT_CPU_PROGRAM]++;
    return false;
  }
  uint32_t *data = r->gpu_data;
  memset(data, 0, WGSL_DRAW_CONSTANTS_FOR(0u) * 4u);
  uint32_t offset[RASTER_STREAMS];
  for (uint32_t k = 0; k < stream_count; k++) {
    const uint64_t from = streams[k].address + (streams[k].instanced ? 0u : (uint64_t)draw->first * streams[k].stride);
    const uint64_t bytes = (streams[k].instanced ? 0u : (uint64_t)(n - 1u) * streams[k].stride) + streams[k].end;
    if (!vpool_window(&g_vpool, r, ctx->mem, from, bytes, &offset[k])) {
      cpu[STREAM_OUT_CPU_POOL]++;
      return false;
    }
  }
  for (uint32_t b = 0; b < STREAM_OUT_BUFFERS; b++) {
    if (!to->comps[b]) continue;
    Vpool_Place place[WGSL_SO_PLACES];
    const uint64_t bytes = (uint64_t)(n - 1u) * to->stride[b] + to->comps[b] * 4u;
    if (!vpool_out(r, ctx->mem, to->va[b] + to->start[b], bytes, place)) {
      cpu[STREAM_OUT_CPU_POOL]++;
      return false;
    }
    uint32_t *w = data + WGSL_SO_BUFFER(b);
    *w++ = to->stride[b] / 4u;
    for (uint32_t k = 0; k < WGSL_SO_PLACES; k++) {
      *w++ = (uint32_t)((int32_t)place[k].at / 4);
      *w++ = place[k].lo / 4u;
      *w++ = place[k].hi / 4u;
    }
  }
  for (uint32_t l = 0; l < d->input_count; l++) {
    const uint8_t k = stream_of[l];
    if (k == 0xffu || k >= stream_count) continue; /* reads its default */
    uint32_t *at = data + WGSL_DRAW_VS_INPUTS + WGSL_VSI_WORDS * l;
    at[0] = offset[k];
    at[1] = (streams[k].stride & WGSL_VSI_STRIDE_MASK) | WGSL_VSI_ACTIVE | WGSL_VSI_RESIDENT |
            (streams[k].instanced ? WGSL_VSI_INSTANCED : 0u);
    at[2] = ctx->regs[REG_VERTEX_ATTRIB + g->input_vector[l]];
    at[3] = streams[k].instanced ? 0u : draw->first;
  }
  for (uint32_t b = 0; b < STREAM_OUT_BUFFERS; b++) { /* once every buffer is in the pool */
    if (!to->comps[b]) continue;
    const uint64_t va = to->va[b] + to->start[b], bytes = (uint64_t)(n - 1u) * to->stride[b] + to->comps[b] * 4u;
    if (!vpool_out_mark(ctx->mem, va, n, to->stride[b], to->comps[b], vs->hash)) {
      cpu[STREAM_OUT_CPU_POOL]++;
      return false;
    }
    uint32_t mirrored = 0;
    if (gpu_mirror_owned(va, bytes, &mirrored)) gpu_mirror_cpu_wrote(va, bytes); /* a dispatch's older output there is over */
  }
  data[WGSL_DRAW_VS_INSTANCE] = shader_instance_id(ctx);
  data[WGSL_SO_VERTICES] = n;
  data[WGSL_SO_FIRST] = draw->first;
  gpu_pool_reserve(r);
  for (uint32_t s = 0; s < SM_CBUF_SLOTS; s++) {
    if (!ctx->env[0].cbuf[s]) continue;
    const uint32_t words = cbuf_words_read(vs, &ctx->env[0], s);
    if (!words) continue;
    data[WGSL_DRAW_VS_CBUF_TABLE + 2u * s] =
        gpu_pool_put_cbuf(r, GPU_POOL_KEY_VS_CBUF + s, 0u, s, (const uint32_t *)(const void *)ctx->env[0].cbuf[s], words);
    data[WGSL_DRAW_VS_CBUF_TABLE + 2u * s + 1u] = words;
  }
  const uint32_t data_bytes = ((WGSL_DRAW_CONSTANTS_FOR(0u) + 1u) & ~1u) * 4u;
  data[WGSL_DRAW_CONSTANTS_FOR(0u)] = 0;
  uint8_t *p = gpu_stream_begin(r->gpu, GPU_REC_COMPUTE, (uint32_t)(sizeof(Gpu_Rec_Compute) + 2u * sizeof(Gpu_Rec_Binding)) + data_bytes);
  const Gpu_Rec_Compute c = {shader, {(n + WGSL_SO_WORKGROUP - 1u) / WGSL_SO_WORKGROUP, 1u, 1u}, 2u};
  memcpy(p, &c, sizeof(c));
  p += sizeof(c);
  const Gpu_Rec_Binding db = {GPU_BIND_DATA, WGSL_DATA_BINDING, data_bytes, 0};
  memcpy(p, &db, sizeof(db));
  p += sizeof(db);
  memcpy(p, data, data_bytes);
  p += data_bytes;
  const Gpu_Rec_Binding rb = {GPU_BIND_BUFFER, WGSL_CS_WINDOW_BINDING_BASE, 0, VPOOL_BUFFER_ID};
  memcpy(p, &rb, sizeof(rb));
  gpu_stream_end(r->gpu);
  r->gpu_stats.stream_out_dispatches++;
  return true;
}

/* A draw with stream output on (SET_STREAM_OUTPUT) writes the vertex
 * program's outputs the layout selects into each enabled buffer, one
 * vertex every STRIDE bytes from its load write pointer, until the buffer
 * is full - whether or not the draw rasterizes. Pokemon Scarlet skins its
 * models this way and draws them from the buffers (left unwritten, every
 * character was a heap of zero-position triangles). The vertex program
 * runs here on the interpreter, for every draw, skipped frames included:
 * the buffers are guest memory that later draws read.
 *
 * An indexed list names most vertices several times. A vertex program's
 * outputs depend only on the vertex, so each distinct one is shaded once
 * and its outputs written wherever it is streamed; the shading is shared
 * with the renderer's workers, idle in GPU mode (VOLAND_GPU_HELPERS=0: not).
 * A program that writes memory runs for every vertex, in order. */
static void stream_out(Raster3d *r, const uint32_t *regs, const Raster3d_Bindings *bindings, const Gpu_Memory *mem,
                       const Raster3d_Draw *draw) {
  static uint32_t logged;
  uint32_t vs_group = 0;
  const Sm_Program *vs = draw_vertex_program(r, regs, mem, &vs_group);
  if (!vs) return;
  /* The source vertices, in draw order. */
  static uint32_t src[STREAM_OUT_MAX_SOURCE];
  uint32_t n = draw->count < STREAM_OUT_MAX_SOURCE ? draw->count : STREAM_OUT_MAX_SOURCE;
  if (n < draw->count && logged++ < STREAM_OUT_LOG_LIMIT)
    log_warn("[gpu] stream output: a draw of %u vertices streams out only its first %u", draw->count, n);
  if (draw->kind == RASTER_DRAW_ARRAYS) {
    for (uint32_t i = 0; i < n; i++) src[i] = draw->first + i;
  } else {
    const bool inline_indices = draw->kind == RASTER_DRAW_INLINE;
    const uint32_t size = inline_indices ? 4u : draw->index_size;
    if (size != 1u && size != 2u && size != 4u) return;
    const uint64_t base = addr40(regs[REG_INDEX_BUFFER], regs[REG_INDEX_BUFFER + 1u]) + (uint64_t)draw->first * size;
    static uint8_t batch[INDEX_BATCH * 4u];
    for (uint32_t done = 0; done < n;) {
      const uint32_t m = n - done < INDEX_BATCH ? n - done : INDEX_BATCH;
      if (inline_indices) memcpy(batch, draw->inline_indices + done, (size_t)m * 4u);
      else if (!mem->read(mem->user, base + (uint64_t)done * size, batch, (uint64_t)m * size)) return;
      read_indices(batch, m, size, src + done);
      done += m;
    }
    for (uint32_t i = 0; i < n; i++) src[i] += regs[REG_BASE_VERTEX];
    if ((regs[REG_PRIMITIVE_RESTART] & 1u) && logged++ < STREAM_OUT_LOG_LIMIT)
      log_warn("[gpu] stream output: a draw with primitive restart streams out as one primitive run");
  }
  const uint32_t total = stream_out_count(draw->topology, n);
  if (draw->topology > TOPOLOGY_TRIANGLE_FAN && logged++ < STREAM_OUT_LOG_LIMIT)
    log_warn("[gpu] stream output: topology %u streams out its vertices in draw order", draw->topology);
  Stream_Out_Buffers to;
  to.row = 0;
  for (uint32_t b = 0; b < STREAM_OUT_BUFFERS; b++) {
    const uint32_t *buf = regs + REG_STREAM_OUT_BUFFER + b * REG_STREAM_OUT_BUFFER_STRIDE;
    const uint32_t *ctl = regs + REG_STREAM_OUT_CONTROL + b * REG_STREAM_OUT_CONTROL_STRIDE;
    to.comps[b] = 0;
    /* A vertex program feeds stream 0 only. */
    if (!(buf[0] & 1u) || ctl[0] != 0u || !ctl[1] || !ctl[2]) continue;
    to.va[b] = addr40(buf[1], buf[2]);
    to.limit[b] = buf[3];
    to.start[b] = buf[4];
    to.comps[b] = ctl[1] < STREAM_OUT_MAX_COMPONENTS ? ctl[1] : STREAM_OUT_MAX_COMPONENTS;
    to.stride[b] = ctl[2];
    to.first[b] = to.row;
    to.row += to.comps[b];
    for (uint32_t k = 0; k < to.comps[b]; k++)
      to.layout[b][k] = (uint8_t)(regs[REG_STREAM_OUT_LAYOUT + b * REG_STREAM_OUT_LAYOUT_STRIDE + k / 4u] >> (8u * (k % 4u)));
  }
  if (!to.row || !total) return;
  Draw_Context *ctx = vertex_context(r, regs, bindings, mem, draw, vs, vs_group);
  uint64_t refused_for_now = 0; /* the reasons from STREAM_OUT_CPU_POOL on pass */
  for (uint32_t k = STREAM_OUT_CPU_POOL; k < STREAM_OUT_CPU_REASONS; k++) refused_for_now += r->gpu_stats.stream_out_cpu[k];
  if (stream_out_on_gpu(r, ctx, draw, &to, n)) {
    r->stats.stream_out_vertices += total;
    return;
  }
  /* Kept here by what it is, or only this time (no room in the pool, a reader of its own). */
  uint64_t for_now = 0;
  for (uint32_t k = STREAM_OUT_CPU_POOL; k < STREAM_OUT_CPU_REASONS; k++) for_now += r->gpu_stats.stream_out_cpu[k];
  const bool passing = for_now != refused_for_now && !stream_out_cpu_for_good(vs->hash);
  draw_streams_elsewhere(ctx, draw, passing, "a stream output on the CPU");
  static int helpers = -1;
  if (helpers < 0) {
    const char *set = getenv("VOLAND_GPU_HELPERS");
    helpers = !(set && set[0] == '0');
  }
  const bool pure = !program_writes_memory(vs);
  const bool shared = helpers && pure && !program_keeps_groups_serial(vs); /* the texture cache is not shared */
  const uint32_t most = STREAM_OUT_ROW_WORDS / to.row < STREAM_OUT_SHADED ? STREAM_OUT_ROW_WORDS / to.row : STREAM_OUT_SHADED;
  for (uint32_t o = 0; o < total;) {
    uint32_t vertices = 0, count = 0;
    if (pure) memset(g_stream_out.slot, 0, sizeof(g_stream_out.slot));
    for (; o + count < total && count < STREAM_OUT_SEGMENT; count++) {
      const uint32_t id = stream_out_source(draw->topology, src, o + count);
      uint32_t at = (id * STREAM_OUT_SLOT_MUL) >> STREAM_OUT_SLOT_SHIFT;
      while (pure && g_stream_out.slot[at] && g_stream_out.id[g_stream_out.slot[at] - 1u] != id) at = (at + 1u) % STREAM_OUT_SLOTS;
      if (pure && g_stream_out.slot[at]) {
        g_stream_out.row_of[count] = (uint16_t)(g_stream_out.slot[at] - 1u);
        continue;
      }
      if (vertices == most) break;
      g_stream_out.id[vertices] = id;
      g_stream_out.row_of[count] = (uint16_t)vertices++;
      if (pure) g_stream_out.slot[at] = (uint16_t)vertices;
    }
    if (!stream_out_shade(r, ctx, &to, vertices, shared)) return;
    for (uint32_t b = 0; b < STREAM_OUT_BUFFERS; b++) stream_out_write(mem, &to, b, o, count);
    o += count;
  }
  for (uint32_t b = 0; b < STREAM_OUT_BUFFERS; b++) {
    if (!r->gpu || !to.comps[b] || to.limit[b] <= to.start[b]) continue;
    const uint64_t bytes = (uint64_t)total * to.stride[b];
    const uint32_t room = to.limit[b] - to.start[b];
    vpool_out_cpu_wrote(mem, to.va[b] + to.start[b], bytes < room ? bytes : room);
  }
  r->stats.stream_out_vertices += total;
}

/* ---- layered rendering --------------------------------------------- */

#define LAYER_LOG_LIMIT_DRAWS 8u

/* Vertex `which` of the draw (0 first, 1 last): its id as the vertex
 * program sees it. */
static bool draw_vertex_id(const Raster3d_Draw *draw, const uint32_t *regs, const Gpu_Memory *mem, uint32_t which, uint32_t *id) {
  const uint32_t at = which ? draw->count - 1u : 0u;
  if (draw->kind == RASTER_DRAW_ARRAYS) {
    *id = draw->first + at;
    return true;
  }
  if (draw->kind == RASTER_DRAW_INLINE) {
    *id = draw->inline_indices[at] + regs[REG_BASE_VERTEX];
    return true;
  }
  const uint32_t size = draw->index_size;
  if (size != 1u && size != 2u && size != 4u) return false;
  uint8_t raw[4] = {0, 0, 0, 0};
  const uint64_t va = addr40(regs[REG_INDEX_BUFFER], regs[REG_INDEX_BUFFER + 1u]) + (uint64_t)(draw->first + at) * size;
  if (!mem->read(mem->user, va, raw, size)) return false;
  read_indices(raw, 1, size, id);
  *id += regs[REG_BASE_VERTEX];
  return true;
}

/* The vertex program's output `a` at the draw's first vertex (lane 0); one
 * that differs at the last (lane 1) is logged. */
static uint32_t draw_output(const Sm_Thread *t, uint32_t a, const char *what, const Sm_Program *vs) {
  const uint32_t *lanes = t->attr_out[a / 4u];
  static uint32_t logged;
  if (lanes[1] != lanes[0] && logged++ < LAYER_LOG_LIMIT_DRAWS)
    log_warn("[gpu] vertex program %llx changes the %s within a draw (%u, then %u): the first is used",
             (unsigned long long)vs->address, what, lanes[0], lanes[1]);
  return lanes[0];
}

/* The draw's geometry program, if it is one that passes the triangles
 * through and takes their layer from an output of the vertex program `vs`
 * (Sm_Program.layer_from), and the draw is as without it but for that. */
static const Sm_Program *draw_layer_copy(Raster3d *r, const uint32_t *regs, const Gpu_Memory *mem, const Raster3d_Draw *draw,
                                         const Sm_Program *vs) {
  const uint64_t region = addr40(regs[REG_PROGRAM_REGION], regs[REG_PROGRAM_REGION + 1u]);
  const Sm_Program *gs = NULL, *ps = NULL;
  uint32_t geometry = 0, pixel = 0;
  for (uint32_t j = 0; j < PIPELINE_STAGES; j++) {
    const uint32_t *p = regs + REG_PIPELINE + j * REG_PIPELINE_STRIDE, type = (p[0] >> 4) & 0xfu;
    if (!(p[0] & 1u)) continue;
    if (type == SM_STAGE_GEOMETRY) geometry = j;
    else if (type == SM_STAGE_PIXEL) pixel = j;
    else if (type != SM_STAGE_VERTEX && type != 0u) return NULL; /* tessellation */
  }
  if (!geometry || !vs || vs->writes_layer || vs->writes_viewport_index || (regs[REG_STREAM_OUTPUT] & 1u)) return NULL;
  if (draw->topology != TOPOLOGY_TRIANGLES && draw->topology != TOPOLOGY_TRIANGLE_STRIP && draw->topology != TOPOLOGY_TRIANGLE_FAN) return NULL;
  gs = program_get(r, region + regs[REG_PIPELINE + geometry * REG_PIPELINE_STRIDE + 1u], mem);
  if (!gs || !gs->layer_from) return NULL;
  if (!pixel) return gs;
  ps = program_get(r, region + regs[REG_PIPELINE + pixel * REG_PIPELINE_STRIDE + 1u], mem);
  for (uint32_t w = 0; ps && w < SM_ATTR_GENERIC_COUNT * 4u; w++) /* (one it reads and the stage leaves out has no value) */
    if (ps->header.input_interp[w] != SM_INTERP_UNUSED && !((gs->copied_generic[w / 32u] >> (w % 32u)) & 1u)) return NULL;
  return gs;
}

/* A draw whose vertex program writes the layer (gl_Layer; `layer_at` is
 * SM_ATTR_LAYER, or the output its geometry stage makes the layer of; 0:
 * no layer) or the viewport index (`viewport` not NULL): those its first
 * vertex names, from the program run here for that vertex alone.
 * Each instance is its own draw, so a layer per instance (Pokemon
 * Scarlet's colour-grading LUT: 32 slices, one instance each, layer =
 * instance + a base) is followed exactly; a layer that changes within an
 * instance is not (logged; the first vertex's is used). */
static void draw_layer(Raster3d *r, const uint32_t *regs, const Raster3d_Bindings *bindings, const Gpu_Memory *mem,
                       const Raster3d_Draw *draw, const Sm_Program *vs, uint32_t vs_group, uint32_t layer_at, uint32_t *layer,
                       uint32_t *viewport) {
  uint32_t ids[2];
  if (!draw_vertex_id(draw, regs, mem, 0, &ids[0]) || !draw_vertex_id(draw, regs, mem, 1, &ids[1])) return;
  Draw_Context *ctx = vertex_context(r, regs, bindings, mem, draw, vs, vs_group);
  if (!vertex_program_run(ctx, ids, 2)) return;
  if (layer_at) *layer = draw_output(r->thread, layer_at, "layer", vs);
  if (viewport) *viewport = draw_output(r->thread, SM_ATTR_VIEWPORT_INDEX, "viewport index", vs);
}

/* The layer a draw to `layer` lands in, of a target with `count` layers
 * from `base` on: a layer past the last is layer 0. Pokemon Scarlet's
 * grading volume has its brightest blue there: instance i draws layer
 * i + 1 of 32, and the lookup repeats past slice 31. Left out, the
 * brightest highlights came out black. The pixel program still reads the
 * number the vertex program wrote. */
static uint32_t drawn_layer(uint32_t layer, uint32_t base, uint32_t count) {
  return layer + (base & RT_LAYER_COUNT_MASK) < (count & RT_LAYER_COUNT_MASK) ? layer : 0u;
}

/* `regs` with every target the draw writes moved to its layer `layer`:
 * the colour targets, and the depth target when the draw tests or writes
 * it (a shadow cascade rendered in one layered pass has no other). False
 * when a target has not even its base layer: the draw writes nothing. */
static bool layer_targets(const Raster3d *r, const uint32_t *regs, uint32_t layer, uint32_t *out) {
  memcpy(out, regs, sizeof(uint32_t) * GPU_3D_REGISTER_WORDS);
  const uint32_t select = regs[REG_CT_SELECT];
  const uint32_t targets = (select & 0xfu) < MAX_TARGETS ? (select & 0xfu) : MAX_TARGETS;
  uint64_t va[MAX_TARGETS];
  bool moved[MAX_TARGETS] = {false};
  for (uint32_t i = 0; i < targets; i++) {
    const uint32_t j = (select >> (4u + 3u * i)) & 7u; /* the RT slot output i writes */
    Surface_Desc d;
    if (!color_target_desc(r, regs, j, &d)) continue;
    const uint32_t *rt = regs + REG_RT + j * REG_RT_STRIDE;
    if (!color_layer(regs, j, drawn_layer(layer, rt[RT_WORD_BASE_LAYER], rt[RT_WORD_LAYERS]), &d)) return false;
    va[j] = d.address;
    moved[j] = true;
  }
  Surface_Desc zd;
  if (((regs[REG_DEPTH_TEST] | regs[REG_STENCIL_ENABLE]) & 1u) && zeta_desc(r, regs, &zd)) {
    if (!zeta_layer(regs, drawn_layer(layer, regs[REG_ZT_LAYER], regs[REG_ZT_SIZE_C]), &zd)) {
      static uint32_t logged;
      if (!logged++) log_warn("[gpu] a draw to layer %u: the depth target has %u, nothing is drawn", layer, regs[REG_ZT_SIZE_C] & RT_LAYER_COUNT_MASK);
      return false;
    }
    out[REG_ZT_A] = (uint32_t)(zd.address >> 32);
    out[REG_ZT_B] = (uint32_t)zd.address;
  }
  for (uint32_t j = 0; j < MAX_TARGETS; j++) {
    if (!moved[j]) continue;
    out[REG_RT + j * REG_RT_STRIDE] = (uint32_t)(va[j] >> 32);
    out[REG_RT + j * REG_RT_STRIDE + 1u] = (uint32_t)va[j];
  }
  return true;
}

/* Whether a target the draw writes starts past its first layer (a view of
 * an array's layers: a framebuffer with one layer attached). */
static bool targets_have_base(const uint32_t *regs) {
  const uint32_t select = regs[REG_CT_SELECT];
  const uint32_t targets = (select & 0xfu) < MAX_TARGETS ? (select & 0xfu) : MAX_TARGETS;
  uint32_t base = regs[REG_ZT_SELECT] & 1u ? regs[REG_ZT_LAYER] : 0u;
  for (uint32_t i = 0; i < targets; i++)
    base |= regs[REG_RT + ((select >> (4u + 3u * i)) & 7u) * REG_RT_STRIDE + RT_WORD_BASE_LAYER];
  return (base & RT_LAYER_COUNT_MASK) != 0;
}

/* Whether a program that writes the viewport index could pick a viewport
 * that differs from viewport 0. If not, its draws need no vertex run here
 * and their instances still merge (Super Smash Bros. Ultimate has such a
 * program). Compared is what the renderer reads: the transform (only while
 * SET_VIEWPORT_SCALE_OFFSET is on), the swizzle, the clip rectangle, the
 * scissor.
 * Assumed: a program picks no viewport the guest left unset, which would
 * draw nothing: one with a zero x or y scale, or with the transform off an
 * empty clip rectangle. An index that names one all the same draws with
 * viewport 0. */
static bool viewports_differ(const uint32_t *regs) {
  const bool transform = (regs[REG_VIEWPORT_SCALE_OFFSET] & 1u) != 0;
  const uint32_t *vp0 = regs + REG_VIEWPORT, *clip0 = regs + REG_VIEWPORT_CLIP, *scissor0 = regs + REG_SCISSOR;
  for (uint32_t v = 1; v < VIEWPORTS; v++) {
    const uint32_t *vp = vp0 + v * VIEWPORT_WORDS, *clip = clip0 + v * VIEWPORT_CLIP_WORDS, *scissor = scissor0 + v * SCISSOR_STRIDE;
    if (transform ? f32(vp[VIEWPORT_SCALE_X]) == 0.0f || f32(vp[VIEWPORT_SCALE_Y]) == 0.0f : !(clip[0] >> 16) || !(clip[1] >> 16)) continue;
    if (transform && (vp[VIEWPORT_SCALE_X] != vp0[VIEWPORT_SCALE_X] || vp[VIEWPORT_SCALE_Y] != vp0[VIEWPORT_SCALE_Y] ||
                      vp[VIEWPORT_OFFSET_X] != vp0[VIEWPORT_OFFSET_X] || vp[VIEWPORT_OFFSET_Y] != vp0[VIEWPORT_OFFSET_Y] ||
                      vp[VIEWPORT_SCALE_Z] != vp0[VIEWPORT_SCALE_Z] || vp[VIEWPORT_OFFSET_Z] != vp0[VIEWPORT_OFFSET_Z]))
      return true;
    if (vp[VIEWPORT_SWIZZLE] != vp0[VIEWPORT_SWIZZLE] || clip[0] != clip0[0] || clip[1] != clip0[1]) return true;
    if ((scissor[0] ^ scissor0[0]) & 1u) return true;
    if ((scissor[0] & 1u) && (scissor[1] != scissor0[1] || scissor[2] != scissor0[2])) return true;
  }
  return false;
}

/* Viewport `v`'s transform, clip and scissor in the place of viewport 0's. */
static void select_viewport(uint32_t *regs, uint32_t v) {
  memcpy(regs + REG_VIEWPORT, regs + REG_VIEWPORT + v * VIEWPORT_WORDS, VIEWPORT_WORDS * sizeof(uint32_t));
  memcpy(regs + REG_VIEWPORT_CLIP, regs + REG_VIEWPORT_CLIP + v * VIEWPORT_CLIP_WORDS, VIEWPORT_CLIP_WORDS * sizeof(uint32_t));
  memcpy(regs + REG_SCISSOR, regs + REG_SCISSOR + v * SCISSOR_STRIDE, SCISSOR_WORDS * sizeof(uint32_t));
}

/* Draw state nothing here honours: each kind is logged once, on the first
 * draw that uses it. */
static void note_unhandled_state(const Raster3d *r, const uint32_t *regs, const Sm_Program *ps) {
  static bool coverage, early_z, bounds;
  if ((regs[REG_ALPHA_CONTROL] & 1u) && !coverage) {
    coverage = true;
    log_warn("[gpu] a draw uses alpha to coverage (pixel program %llx): not honoured", (unsigned long long)ps->address);
  }
  if ((regs[REG_MANDATED_EARLY_Z] & 1u) && !early_z && (ps->stores_memory || ps->header.kills_pixels)) {
    early_z = true;
    log_warn("[gpu] a draw tests depth before its pixel program %llx, which %s: not honoured", (unsigned long long)ps->address,
             ps->stores_memory ? "stores to memory" : "discards");
  }
  if ((regs[REG_DEPTH_BOUNDS_TEST] & 1u) && r->gpu && !bounds) {
    bounds = true;
    log_warn("[gpu] a draw uses the depth bounds test (%g to %g): not honoured", (double)f32(regs[REG_DEPTH_BOUNDS_MIN]),
             (double)f32(regs[REG_DEPTH_BOUNDS_MIN + 1u]));
  }
}

/* What a geometry stage does, once per program - only one that passes the
 * triangles through and names their layer is done here (draw_layer_copy):
 * its header's fields (NVIDIA's shader program header: common words 2, 3
 * and 4), whether it names a layer or a viewport, and the target it draws
 * into. It is decoded for that too, so VOLAND_DUMP_SHADERS has it. One
 * that cannot be read is said too, and tried again at its next draws. */
#define GEOMETRY_PROGRAMS_LOGGED 4u
#define GEOMETRY_READS_FAILED_MAX 65536u
#define SPH_GEOMETRY_THREADS(words) ((words)[2] >> 24)
#define SPH_GEOMETRY_TOPOLOGY(words) (((words)[3] >> 24) & 0xfu)
#define SPH_GEOMETRY_VERTICES(words) ((words)[4] & 0xfffu)
#define GEOMETRY_POINT_LIST 1u
#define GEOMETRY_LINE_STRIP 6u
#define GEOMETRY_TRIANGLE_STRIP 7u
static void log_geometry_stage(Raster3d *r, const uint32_t *regs, const Gpu_Memory *mem, const Raster3d_Draw *draw, uint64_t address) {
  static uint64_t seen[GEOMETRY_PROGRAMS_LOGGED], unread[GEOMETRY_PROGRAMS_LOGGED];
  static uint32_t count, unread_count, failures;
  for (uint32_t i = 0; i < count; i++)
    if (seen[i] == address) return;
  if (count == GEOMETRY_PROGRAMS_LOGGED || failures == GEOMETRY_READS_FAILED_MAX) return;
  const Sm_Program *p = program_get(r, address, mem);
  if (!p) {
    failures++;
    for (uint32_t i = 0; i < unread_count; i++)
      if (unread[i] == address) return;
    if (unread_count == GEOMETRY_PROGRAMS_LOGGED) return;
    unread[unread_count++] = address;
    log_warn("[gpu] geometry program %llx cannot be described: its memory cannot be read, or it is too long", (unsigned long long)address);
    return;
  }
  seen[count++] = address;
  const uint32_t *sph = p->header.words, out = SPH_GEOMETRY_TOPOLOGY(sph);
  log_info("[gpu] geometry program %llx: %u words (%u undecoded); %s, at most %u vertices, run %u times a primitive; writes %s; "
           "drawn with %u vertices of topology %u, %u instance(s)",
           (unsigned long long)address, p->word_count, p->unknown_ops,
           out == GEOMETRY_POINT_LIST       ? "points"
           : out == GEOMETRY_LINE_STRIP     ? "line strips"
           : out == GEOMETRY_TRIANGLE_STRIP ? "triangle strips"
                                            : "an unknown topology",
           SPH_GEOMETRY_VERTICES(sph), SPH_GEOMETRY_THREADS(sph),
           p->writes_layer ? (p->writes_viewport_index ? "layer and viewport" : "the layer")
                           : (p->writes_viewport_index ? "the viewport" : "no layer"),
           draw->count, draw->topology, draw->instances > 1u ? draw->instances : 1u);
  if (p->layer_from) log_info("[gpu] ... it passes each triangle through, into the layer its vertices have in a[0x%x]", p->layer_from);
  const uint32_t *rt = regs + REG_RT + ((regs[REG_CT_SELECT] >> 4) & 7u) * REG_RT_STRIDE;
  const bool volume = (rt[RT_WORD_LAYERS] & RT_LAYERS_VOLUME) || (rt[RT_WORD_MEMORY] & RT_MEMORY_VOLUME);
  log_info("[gpu] ... %u colour target(s), the first %ux%u format 0x%x, %u %s from %u; layer register 0x%x; depth target %s, its size word 0x%x",
           regs[REG_CT_SELECT] & 0xfu, rt[2], rt[3], rt[4], rt[RT_WORD_LAYERS] & RT_LAYER_COUNT_MASK, volume ? "slice(s)" : "layer(s)",
           rt[RT_WORD_BASE_LAYER] & RT_LAYER_COUNT_MASK, regs[REG_RT_LAYER], (regs[REG_ZT_SELECT] & 1u) ? "on" : "off",
           regs[REG_ZT_SIZE_C]);
}

/* One pass over a draw: its instance draw->instance, and as many after it
 * (of draw->instances) as one GPU record can make. Returns how many. */
static uint32_t draw_pass(Raster3d *r, const uint32_t *regs, const Raster3d_Bindings *bindings, const Gpu_Memory *mem,
                          const Raster3d_Draw *draw) {
  /* Stream output and the layer drawn to are each instance's own. */
  uint32_t wanted = (regs[REG_STREAM_OUTPUT] & 1u) ? 1u : draw->instances;
  uint32_t made = 1;
  bool passes_through = false; /* the draw's geometry stage only chooses the layer: done here */
  if (g_find_repeat_cb == -2) {
    const char *v = getenv("VOLAND_FIND_REPEAT_CB");
    g_find_repeat_cb = v && (uint32_t)atoi(v) < SM_CBUF_SLOTS ? atoi(v) : -1;
  }
  if (g_find_repeat_cb >= 0) find_repeat_cb(bindings, mem);
  surfaces_begin();
  if (r && r->ready && draw->count && (regs[REG_STREAM_OUTPUT] & 1u)) stream_out(r, regs, bindings, mem, draw);
  g_draw_layer = 0;
  if (r && r->ready && draw->count) {
    uint32_t vs_group = 0;
    const Sm_Program *vs = draw_vertex_program(r, regs, mem, &vs_group);
    uint32_t layer = 0, viewport = 0;
    const bool picks_viewport = vs && vs->writes_viewport_index && viewports_differ(regs);
    if (picks_viewport) {
      static bool logged;
      if (!logged) log_info("[gpu] vertex program %llx picks its viewport: run here for each instance", (unsigned long long)vs->address);
      logged = true;
    }
    const Sm_Program *copy = vs ? draw_layer_copy(r, regs, mem, draw, vs) : NULL;
    passes_through = copy != NULL;
    if (vs && (vs->writes_layer || copy || picks_viewport)) {
      wanted = 1;
      draw_layer(r, regs, bindings, mem, draw, vs, vs_group, copy ? copy->layer_from : vs->writes_layer ? SM_ATTR_LAYER : 0u, &layer,
                 picks_viewport ? &viewport : NULL);
    }
    /* A layer the registers name; 0 is also a SET_RT_LAYER never sent. */
    const uint32_t fixed = regs[REG_RT_LAYER];
    if (!(fixed & RT_LAYER_FROM_PROGRAM) && (fixed & RT_LAYER_COUNT_MASK)) layer = fixed & RT_LAYER_COUNT_MASK;
    static uint32_t layered[GPU_3D_REGISTER_WORDS];
    if (layer || targets_have_base(regs)) {
      if (!layer_targets(r, regs, layer, layered)) return 1;
      regs = layered;
      g_draw_layer = layer;
    }
    if (viewport && viewport < VIEWPORTS) {
      if (regs != layered) memcpy(layered, regs, sizeof(layered));
      select_viewport(layered, viewport);
      regs = layered;
    }
  }
  if (!r || !r->ready || !draw->count || frame_skips(r, frame_target(regs, 0))) return 1;
  if (g_readback_all < 0) {
    const char *v = getenv("VOLAND_READBACK_ALL");
    g_readback_all = v ? (int64_t)strtoull(v, NULL, 0) : 0;
  }
  if (g_readback_all && g_readback_all_due && r->gpu) readback_all(r, mem);
  if (r->small_head != r->small_tail) small_targets_land(r, mem);
  if (r->rows_head != r->rows_tail) rows_targets_land(r, mem);
  if (!(regs[REG_RASTER_ENABLE] & 1u)) return 1;
  r->stats.draws++;
  r->surface_view_count = 0; /* no worker holds last draw's views */
  r->draw_serial++;          /* textures this draw touches are not evicted during it */
  Draw_Context *ctx = &g_draw_context;
  ctx->r = r;
  ctx->regs = regs;
  ctx->mem = mem;
  ctx->instance = draw->instance;
  ctx->thread = r->thread;
  ctx->resolver.ctx = ctx;
  ctx->resolver.count = 0;
  ctx->vs = NULL;
  ctx->ps = NULL;
  memset(ctx->window_size, 0, sizeof(ctx->window_size));
  const uint64_t region = addr40(regs[REG_PROGRAM_REGION], regs[REG_PROGRAM_REGION + 1u]);
  uint32_t vs_group = 0, ps_group = 4;
  ctx->no_pixel_stage = true;
  for (uint32_t j = 0; j < PIPELINE_STAGES; j++) {
    const uint32_t *p = regs + REG_PIPELINE + j * REG_PIPELINE_STRIDE;
    if (!(p[0] & 1u)) continue;
    const uint32_t type = (p[0] >> 4) & 0xfu;
    const uint32_t group = p[4] & 7u;
    if (type == SM_STAGE_VERTEX || type == 0u) {
      ctx->vs = program_get(r, region + p[1], mem);
      vs_group = group;
    } else if (type == SM_STAGE_PIXEL) {
      ctx->no_pixel_stage = false;
      ctx->ps = program_get(r, region + p[1], mem);
      ps_group = group;
    } else {
      static uint32_t logged;
      if (!passes_through && logged++ < STAGE_LOG_LIMIT)
        log_warn("[gpu] draw enables pipeline stage %u of type %u (program %llx): not run", j, type,
                 (unsigned long long)(region + p[1]));
      if (type == SM_STAGE_GEOMETRY) log_geometry_stage(r, regs, mem, draw, region + p[1]);
    }
  }
  if (ctx->no_pixel_stage) ctx->ps = no_pixel_program();
  if (!ctx->vs || !ctx->ps) {
    if (!r->stats.skipped_draws) {
      for (uint32_t j = 0; j < PIPELINE_STAGES; j++) {
        const uint32_t *p = regs + REG_PIPELINE + j * REG_PIPELINE_STRIDE;
        log_warn("[gpu] draw skipped (no %s program): pipeline %u ctl 0x%x offset 0x%x group %u region %llx",
                 ctx->vs ? "pixel" : "vertex", j, p[0], p[1], p[4] & 7u, (unsigned long long)region);
      }
    }
    r->stats.skipped_draws++;
    return 1;
  }
  env_setup(ctx, 0, ctx->vs, bindings, vs_group);
  env_setup(ctx, 1, ctx->ps, bindings, ps_group);
  g_draw_programs[0] = ctx->vs->address;
  g_draw_programs[1] = ctx->ps->address;
  const bool surfaces = ctx->vs->uses_surfaces || ctx->ps->uses_surfaces;
  if (surfaces) draw_surfaces_begin(r, mem);
  static Raster_State rs;
  if (!setup_state(ctx, &rs, draw->topology)) {
    /* Each pixel program's first skipped draw (up to SKIP_LOG_PROGRAMS):
     * an empty clip or no target drops what may be a full-screen pass. */
    static uint64_t skip_logged[SKIP_LOG_PROGRAMS];
    static uint32_t skip_logged_count;
    bool seen = false;
    for (uint32_t i = 0; i < skip_logged_count && !seen; i++) seen = skip_logged[i] == ctx->ps->address;
    if (!seen && skip_logged_count < SKIP_LOG_PROGRAMS) {
      skip_logged[skip_logged_count++] = ctx->ps->address;
      if (r->stats.skipped_draws) /* (the first is logged below) */
        log_warn("[gpu] draw skipped: vertex program %llx, pixel program %llx, %u targets, depth %s, clip %d,%d-%d,%d, CT_WRITE 0x%x; "
                 "RT0 %ux%u, zeta %ux%u, scissor %s 0x%x 0x%x, viewport clip 0x%x 0x%x, surface clip 0x%x 0x%x",
                 (unsigned long long)ctx->vs->address, (unsigned long long)ctx->ps->address, rs.target_count,
                 rs.depth ? "on" : "off", rs.clip.x0, rs.clip.y0, rs.clip.x1, rs.clip.y1, regs[REG_CT_WRITE],
                 regs[REG_RT + 2], regs[REG_RT + 3],
                 regs[REG_ZT_SIZE_A], regs[REG_ZT_SIZE_B], (regs[REG_SCISSOR] & 1u) ? "on" : "off",
                 regs[REG_SCISSOR + 1u], regs[REG_SCISSOR + 2u], regs[REG_VIEWPORT_CLIP], regs[REG_VIEWPORT_CLIP + 1u],
                 regs[REG_SURFACE_CLIP_H], regs[REG_SURFACE_CLIP_V]);
    }
    if (!r->stats.skipped_draws) {
      Surface_Desc d;
      const bool has_rt = color_target_desc(r, regs, 0, &d);
      log_warn("[gpu] draw skipped: RT0 %s (fmt 0x%02x %ux%u @%llx), CT_SELECT 0x%x, CT_WRITE 0x%x, zeta %s, clip %d,%d-%d,%d",
               has_rt ? "ok" : "unusable", regs[REG_RT + 4], regs[REG_RT + 2], regs[REG_RT + 3],
               (unsigned long long)(((uint64_t)regs[REG_RT] << 32) | regs[REG_RT + 1]), regs[REG_CT_SELECT],
               regs[REG_CT_WRITE], (regs[REG_ZT_SELECT] & 1u) ? "on" : "off", rs.clip.x0, rs.clip.y0, rs.clip.x1, rs.clip.y1);
    }
    r->stats.skipped_draws++;
    return 1;
  }
  if (ctx->no_pixel_stage) {
    static bool logged;
    if (!logged)
      log_info("[gpu] vertex program %llx draws without a pixel program: depth write %d, stencil %d, %dx%d",
               (unsigned long long)ctx->vs->address, rs.depth_write, rs.stencil, rs.clip.x1 - rs.clip.x0, rs.clip.y1 - rs.clip.y0);
    logged = true;
  }
  note_unhandled_state(r, regs, ctx->ps);
  if (rs.stores_only) r->stats.stores_only_draws++;
  /* GPU mode: a stores-only draw stores into its buffers' mirrors on the
   * GPU (what it samples was drawn there); one they cannot take is shaded
   * on the CPU, its texture reads perhaps stale. */
  /* Image stores go through guest memory, shaded on the CPU too, but for
   * those an image pass can take (gpu_image_desc). SURED alone does not
   * send a pass to the CPU: what it samples was drawn on the GPU, so its
   * other stores go to their mirrors without it. */
  Raster3d_Program *image = r->gpu && rs.stores_only && ctx->ps->uses_surfaces ? program_image(ctx->ps) : NULL;
  const bool only_reduces = image && image->image_reduces && !image->image_other_stores;
  rs.image_pass = image && gpu_image_desc(ctx, image, draw, &rs.clip, &rs.image);
  rs.stores_cpu = r->gpu && rs.stores_only && !rs.image_pass &&
                  (only_reduces || (image && image->image_other_access) || !gpu_stores_fit(ctx));
  if (r->gpu && !rs.stores_cpu && !gpu_draw_begin(ctx, &rs, draw)) {
    if (!rs.stores_only) {
      r->stats.skipped_draws++;
      return 1;
    }
    rs.stores_cpu = true;
    rs.image_pass = false;
  }
  if (rs.stores_cpu && only_reduces) { /* on the CPU it would reduce over stale depth */
    r->stats.skipped_draws++;
    return 1;
  }
  if (rs.stores_cpu) r->gpu_stats.cpu_store_draws++;
  if (rs.stores_cpu && ctx->ps->uses_surfaces) draw_surfaces_read_back(ctx, ctx->ps);
  rs.span_ok = span_state_ok(&rs);
  rs.row_begin = INT64_MIN;
  rs.row_end = INT64_MAX;
  rs.thread = r->thread;
  rs.ps_env = ctx->env[1];
  rs.resolver = ctx->resolver;
  rs.ps_env.user = &rs.resolver;
  memset(&rs.stats, 0, sizeof(rs.stats));
  rs.traced_triangle = false;
  static Vertex_Cache cache;
  memset(cache.valid, 0, sizeof(cache.valid));
  Assembler as;
  memset(&as, 0, sizeof(as));
  as.topology = draw->topology;
  const bool restart = (regs[REG_PRIMITIVE_RESTART] & 1u) != 0;
  const uint32_t restart_index = regs[REG_PRIMITIVE_RESTART_INDEX];
  const uint32_t base_vertex = regs[REG_BASE_VERTEX];
  /* Each chunk's vertices are shaded SM_LANES at a time before the
   * assembler consumes it; RESTART marks a primitive restart. */
#define RESTART UINT32_MAX
  static uint32_t chunk[INDEX_BATCH], vertices[INDEX_BATCH];
  /* A pulled triangle list: whole triangles skip the assembler. */
  const bool bulk =
      r->gpu && (draw->topology == TOPOLOGY_TRIANGLES || draw->topology == TOPOLOGY_TRIANGLE_STRIP) && gpu_raw_vertices();
  const bool list = draw->topology == TOPOLOGY_TRIANGLES;
  switch (draw->kind) {
  case RASTER_DRAW_ARRAYS:
    for (uint32_t done = 0; done < draw->count;) {
      const uint32_t n = draw->count - done < INDEX_BATCH ? draw->count - done : INDEX_BATCH;
      for (uint32_t i = 0; i < n; i++) chunk[i] = draw->first + done + i;
      if (!gpu_raw_vertices()) vertex_prefetch(ctx, &cache, chunk, n);
      uint32_t i = 0;
      if (bulk) i = assemble_bulk(&rs, &cache, &as, chunk, n);
      for (; i < n; i++) assemble(&rs, &cache, &as, chunk[i]);
      done += n;
    }
    break;
  default: {
    const bool inline_indices = draw->kind == RASTER_DRAW_INLINE;
    const uint32_t size = inline_indices ? 4u : draw->index_size;
    if (size != 1u && size != 2u && size != 4u) break; /* the invalid fourth format: no draw */
    const uint64_t base = addr40(regs[REG_INDEX_BUFFER], regs[REG_INDEX_BUFFER + 1u]) + (uint64_t)draw->first * size;
    if (r->gpu && !inline_indices) vertex_pages_note(r, mem, base, (uint64_t)draw->count * size);
    /* A whole triangle list the record can take from the guest's index
     * buffer: its first triangle prepares the draw through the assembler,
     * gpu_index_fast the rest by range (most of Super Mario Odyssey's
     * draws have fewer indices than a batch: walking each through the
     * first batch was the largest part of its GPU thread's run_draw). */
    bool fast = bulk && !inline_indices && (size == 2u || size == 4u) &&
                (uint64_t)draw->count * (list ? 1u : TRIANGLE_INDICES) <= GPU_MAX_INDICES;
    if (fast) {
      g_gpu_draw.index_va = base;
      g_gpu_draw.index_size = size;
      g_gpu_draw.index_total = draw->count;
      g_gpu_draw.base_vertex = (int32_t)base_vertex;
    }
    const uint32_t restart_value = size == 4u ? restart_index : (restart_index & ((1u << (8u * size)) - 1u));
    static uint8_t batch[INDEX_BATCH * 4u];
    for (uint32_t done = 0; done < draw->count;) {
      /* After the first triangle prepared the draw: the rest by range
       * alone (after a failure, batch by batch). */
      if (done && fast) {
        if (list ? gpu_index_fast(&rs, mem, done, draw->count, restart, restart_value)
                 : gpu_index_fast_strip(&rs, mem, done, draw->count, restart, restart_value))
          break;
        fast = false;
      }
      uint32_t n = draw->count - done < INDEX_BATCH ? draw->count - done : INDEX_BATCH;
      if (fast && !done && n > TRIANGLE_INDICES) n = TRIANGLE_INDICES;
      if (bulk && list && n < draw->count - done) n -= n % 3u; /* whole triangles, so the next batch starts on one */
      if (inline_indices) memcpy(batch, draw->inline_indices + done, (size_t)n * 4u);
      else if (!mem->read(mem->user, base + (uint64_t)done * size, batch, (uint64_t)n * size)) break;
      read_indices(batch, n, size, chunk);
      uint32_t vertex_count = 0;
      for (uint32_t i = 0; i < n; i++) {
        const uint32_t index = chunk[i];
        chunk[i] = (restart && index == restart_value) ? RESTART : index + base_vertex;
        if (chunk[i] != RESTART) vertices[vertex_count++] = chunk[i];
      }
      if (!gpu_raw_vertices()) vertex_prefetch(ctx, &cache, vertices, vertex_count);
      if (vertex_count != n) g_gpu_draw.index_va = 0; /* restarts: the guest's list is not a triangle list */
      /* In bulk, each run of ids between restarts (strips restart a lot:
       * Tears of the Kingdom's went triangle by triangle without this). */
      for (uint32_t i = 0; i < n;) {
        uint32_t end = i;
        while (end < n && chunk[end] != RESTART) end++;
        if (bulk) i += assemble_bulk(&rs, &cache, &as, chunk + i, end - i);
        for (; i < end; i++) assemble(&rs, &cache, &as, chunk[i]);
        if (end < n) {
          assemble_end(&rs, &cache, &as);
          i = end + 1u;
        }
      }
      done += n;
    }
    break;
  }
  }
#undef RESTART
  const uint64_t pixels_before = r->stats.pixels, triangles_before = r->stats.triangles;
  assemble_end(&rs, &cache, &as);
  flush_triangles(&rs);
  if (r->gpu) made = gpu_draw_end(&rs, wanted);
  /* It did not translate or bind: the CPU (or the skip) from the next draw
   * on. `prepared`: not merely culled whole. */
  if (rs.image_pass && g_gpu_draw.dead && g_gpu_draw.prepared) image->image_state = RASTER_IMAGE_NONE;
  if (surfaces) draw_surfaces_end(r, mem);
  r->stats.draws += made - 1u;
  if (r->trace_draws) {
    const Target *t0 = &rs.targets[0];
    log_info("[gpu] draw %llu: topo %u count %u vs %llx ps %llx | rt0 %llx fmt 0x%02x %ux%u targets %u mask %x | "
             "blend %d op %u/%u src %u/%u dst %u/%u | depth %d/%d func %u | cull %d face 0x%x front 0x%x origin 0x%x vp-y %g clip 0x%x | tris %llu px %llu",
             (unsigned long long)r->stats.draws, draw->topology, draw->count, (unsigned long long)ctx->vs->address,
             (unsigned long long)ctx->ps->address, (unsigned long long)(t0->surface ? t0->surface->address : 0),
             t0->surface ? t0->surface->format : 0u, t0->surface ? t0->surface->width : 0u,
             t0->surface ? t0->surface->height : 0u, rs.target_count, t0->write_mask, t0->blend, t0->color_op,
             t0->alpha_op, t0->color_src, t0->alpha_src, t0->color_dst, t0->alpha_dst, rs.depth_test, rs.depth_write,
             rs.depth_func, rs.cull, rs.cull_face, regs[REG_FRONT_FACE], regs[REG_WINDOW_ORIGIN], (double)rs.vp_scale[1],
             regs[REG_VIEW_VOLUME_CLIP_CONTROL],
             (unsigned long long)(r->stats.triangles - triangles_before),
             (unsigned long long)(r->stats.pixels - pixels_before));
    log_info("[gpu]   zeta sel %u %llx %ux%u fmt 0x%x", regs[REG_ZT_SELECT] & 1u,
             (unsigned long long)addr40(regs[REG_ZT_A], regs[REG_ZT_B]), regs[REG_ZT_SIZE_A], regs[REG_ZT_SIZE_B],
             regs[REG_ZT_FORMAT]);
    for (uint32_t k = 0; k < 2u * SM_CBUF_SLOTS; k++) { /* the constants each program reads */
      const uint32_t stage = k < SM_CBUF_SLOTS ? 1u : 0u, slot = k % SM_CBUF_SLOTS;
      const Sm_Program *prog = stage ? ctx->ps : ctx->vs;
      const Sm_Env *pe = &ctx->env[stage];
      if (!(prog->cbuf_used & (1u << slot)) || !pe->cbuf[slot]) continue;
      const uint32_t n = prog->cbuf_extent[slot] < pe->cbuf_size[slot] ? prog->cbuf_extent[slot] : pe->cbuf_size[slot];
      char line[1536];
      size_t at = 0;
      for (uint32_t o = 0; o + 4u <= n && o < 320u && at + 12u < sizeof(line); o += 4u) {
        float f;
        memcpy(&f, pe->cbuf[slot] + o, 4);
        at += (size_t)snprintf(line + at, sizeof(line) - at, " %g", (double)f);
      }
      line[at] = '\0';
      log_info("[gpu]   %s c%u @%llx (%u bytes):%s", stage ? "ps" : "vs", slot,
               (unsigned long long)ctx->cbuf_address[stage][slot], n, line);
    }
    const Tex_Resolver *res = &g_band_state[0].resolver;
    for (uint32_t i = 0; i < res->count; i++) {
      const Raster3d_Texture *t = res->texture[i];
      log_info("[gpu]   texture %08x: %ux%u fmt 0x%02x @%llx", res->handle[i], t ? t->image.width : 0u,
               t ? t->image.height : 0u, t ? t->image.header.format : 0u, (unsigned long long)(t ? t->address : 0));
    }
  }
  return made;
}

void raster3d_draw(Raster3d *r, const uint32_t *regs, const Raster3d_Bindings *bindings, const Gpu_Memory *mem,
                   const Raster3d_Draw *draw) {
  Raster3d_Draw pass = *draw;
  const uint32_t instances = draw->instances ? draw->instances : 1u;
  for (uint32_t i = 0; i < instances;) {
    pass.instance = draw->instance + i;
    pass.instances = instances - i;
    i += draw_pass(r, regs, bindings, mem, &pass);
  }
}

/* ---- the textured rectangle --------------------------------------- */

/* Its words (RASTER_REG_RECTANGLE). The destination and the source's start
 * are signed, in 1/4096 of a pixel or texel; the steps are signed 32.32,
 * texels to a pixel, the low word first. The header names none of them:
 * this is how Cassette Beasts' values read (DESIGN.md 13). */
#define RECT_X 0u
#define RECT_Y 1u
#define RECT_WIDTH 2u
#define RECT_HEIGHT 3u
#define RECT_DU 4u
#define RECT_DV 6u
#define RECT_SAMPLER 8u
#define RECT_TEXTURE 9u
#define RECT_U 10u
#define RECT_V 11u
#define RECT_ONE 4096
#define RECT_STEP_ONE 4294967296.0
#define RECT_EXACT (1.0 / 256.0) /* how far from whole texels a source may lie */
#define RECT_REACH 1048576.0     /* how far from a texture's corner: past any texture, and safe as int32 */
#define COLOR_MASK_RGB 0x0111u   /* SET_CT_WRITE's bits for red, green and blue */
#define COLOR_MASK_ALPHA 0x1000u

/* The first pixel whose centre lies at or after `edge`. */
static int32_t rect_pixel(int64_t edge) { return (int32_t)((edge + RECT_ONE / 2 - 1) >> 12); }

typedef struct Rectangle {
  Rect clip;             /* the pixels it covers, from the target's top left */
  double x, y;           /* its own corner there, clipped or not */
  double u, v, du, dv;   /* the texel at that corner, and texels to a pixel */
  double from[2], to[2]; /* the texels its clipped pixels start and end at: x, y */
} Rectangle;

/* False: it covers no pixel. */
static bool rectangle_parse(const uint32_t *regs, const Surface_Desc *d, Rectangle *out) {
  const uint32_t *w = regs + RASTER_REG_RECTANGLE;
  int64_t x = (int32_t)w[RECT_X], y = (int32_t)w[RECT_Y];
  const int32_t rows = window_rows(regs, (int32_t)d->height);
  /* A lower-left window origin: Y is the rectangle's upper edge, counted
   * from the bottom. The first row is still the one that samples V. */
  if (regs[REG_WINDOW_ORIGIN] & WINDOW_ORIGIN_LOWER_LEFT) y = (int64_t)rows * RECT_ONE - y;
  out->x = (double)x / RECT_ONE;
  out->y = (double)y / RECT_ONE;
  out->u = (double)(int32_t)w[RECT_U] / RECT_ONE;
  out->v = (double)(int32_t)w[RECT_V] / RECT_ONE;
  out->du = (double)(int64_t)((uint64_t)w[RECT_DU + 1u] << 32 | w[RECT_DU]) / RECT_STEP_ONE;
  out->dv = (double)(int64_t)((uint64_t)w[RECT_DV + 1u] << 32 | w[RECT_DV]) / RECT_STEP_ONE;
  out->clip = (Rect){0, 0, (int32_t)d->width, (int32_t)d->height};
  rect_intersect(&out->clip, rect_pixel(x), rect_pixel(y), rect_pixel(x + (int32_t)w[RECT_WIDTH]),
                 rect_pixel(y + (int32_t)w[RECT_HEIGHT]));
  rect_scissor(&out->clip, regs, rows);
  const uint32_t h = regs[REG_SURFACE_CLIP_H], v = regs[REG_SURFACE_CLIP_V];
  if (h >> 16 && v >> 16)
    rect_intersect(&out->clip, (int32_t)(h & 0xffffu), (int32_t)(v & 0xffffu), (int32_t)(h & 0xffffu) + (int32_t)(h >> 16),
                   (int32_t)(v & 0xffffu) + (int32_t)(v >> 16));
  out->from[0] = out->u + (out->clip.x0 - out->x) * out->du;
  out->to[0] = out->u + (out->clip.x1 - out->x) * out->du;
  out->from[1] = out->v + (out->clip.y0 - out->y) * out->dv;
  out->to[1] = out->v + (out->clip.y1 - out->y) * out->dv;
  return out->clip.x0 < out->clip.x1 && out->clip.y0 < out->clip.y1;
}

/* What a GPU texture made from a header holds: false when its texels were
 * decoded to linear numbers on the way (gpu_decoded_format), so that the
 * header's sRGB bit no longer tells how to read them. */
static bool gpu_texture_keeps_curve(const Raster3d_Texture *t) {
  return t->native || (t->gpu_format != GPU_FMT_RGBA32_FLOAT && t->gpu_format != GPU_FMT_RGBA16_FLOAT);
}

/* GPU mode: a copy of the texture's texels, scaled and turned over as the
 * rectangle says. False: it cannot be one (logged). */
static bool gpu_draw_rectangle(Raster3d *r, const uint32_t tic[8], Tex_Header *h, const Tex_Sampler *s, const Rectangle *rect,
                               const Surface_Desc *d, const Color_Format *f, const Gpu_Memory *mem) {
  Raster3d_Gpu_Surface *from = gpu_image_target(r, h, h->address);
  uint32_t id = 0, gpu_format = 0;
  bool srgb = h->srgb, larger = false; /* the GPU texture goes on past the image */
  if (from) {
    gpu_surface_refresh(r, from, mem);
    swizzle_of_target(from->format, h->swizzle);
    id = from->id;
    gpu_format = from->gpu_format;
    larger = from->width != h->width || from->height != h->height;
  } else {
    Raster3d_Texture *t = texture_load(r, tic, mem, false);
    if (t) {
      id = gpu_texture(r, t);
      gpu_format = t->gpu_format;
      srgb = srgb && gpu_texture_keeps_curve(t);
      larger = t->native && t->gpu_padded;
    }
  }
  bool is_signed = false, direct = false;
  if (!id || (from && from->depth) || gpu_format_is_int(gpu_format, &is_signed) ||
      gpu_format_is_int(gpu_color_format(d->format, &direct), &is_signed)) {
    log_gap(LOG_GAP_RECTANGLE, "a %ux%u texture of format 0x%02x into a target of format 0x%02x is not drawn", h->width, h->height,
            h->format, d->format);
    return false;
  }
  if (h->swizzle[0] != TEX_SOURCE_R || h->swizzle[1] != TEX_SOURCE_G || h->swizzle[2] != TEX_SOURCE_B || h->swizzle[3] != TEX_SOURCE_A)
    log_gap(LOG_GAP_RECTANGLE_STATE, "a texture of format 0x%02x with its channels in another order (%u %u %u %u)", h->format,
            h->swizzle[0], h->swizzle[1], h->swizzle[2], h->swizzle[3]);
  const double u0 = rect->from[0], u1 = rect->to[0], v0 = rect->from[1], v1 = rect->to[1];
  const bool linear = s->mag_filter == TEX_FILTER_LINEAR;
  const bool scaled = fabs(rect->du) != 1.0 || fabs(rect->dv) != 1.0; /* else each pixel is one texel, at its middle */
  if (linear && larger && scaled && (fmax(u0, u1) > h->width - 0.5 || fmax(v0, v1) > h->height - 0.5))
    log_gap(LOG_GAP_RECTANGLE_STATE, "a filtered %ux%u texture in a larger target: its last row and column take texels from beyond it",
            h->width, h->height);
  if (fabs(u0 - rint(u0)) > RECT_EXACT || fabs(u1 - rint(u1)) > RECT_EXACT || fabs(v0 - rint(v0)) > RECT_EXACT ||
      fabs(v1 - rint(v1)) > RECT_EXACT)
    log_gap(LOG_GAP_RECTANGLE_STATE, "a source from %.3f,%.3f to %.3f,%.3f is taken to whole texels", u0, v0, u1, v1);
  const bool whole = rect->clip.x0 == 0 && rect->clip.y0 == 0 && rect->clip.x1 == (int32_t)d->width && rect->clip.y1 == (int32_t)d->height;
  Raster3d_Gpu_Surface *to = gpu_surface_get(r, d, mem, !whole || h->address == d->address);
  /* The source again: the target may be that very memory described anew,
   * whose old texture is gone now, or have taken its place in the table. */
  if (from) {
    const Raster3d_Gpu_Surface *now = gpu_image_target(r, h, h->address);
    if (now == to || !now || now->id != id) {
      log_gap(LOG_GAP_RECTANGLE, "%s", now == to ? "a target into itself is not drawn" : "its texture went when the target was made");
      return false;
    }
  }
  Gpu_Rec_Copy c;
  memset(&c, 0, sizeof(c));
  c.src_id = id;
  c.dst_id = to->id;
  c.src_rect[0] = (int32_t)rint(u0);
  c.src_rect[1] = (int32_t)rint(v0);
  c.src_rect[2] = (int32_t)rint(u1) - c.src_rect[0];
  c.src_rect[3] = (int32_t)rint(v1) - c.src_rect[1];
  c.dst_rect[0] = rect->clip.x0;
  c.dst_rect[1] = rect->clip.y0;
  c.dst_rect[2] = rect->clip.x1 - rect->clip.x0;
  c.dst_rect[3] = rect->clip.y1 - rect->clip.y0;
  c.filter = linear ? 1u : 0u;
  /* Sampled and written as a draw does: an sRGB texture's colours are
   * linear once read, an sRGB target encodes what it is given. */
  if (srgb != (f->kind == KIND_SRGB)) c.convert = srgb ? GPU_COPY_TO_LINEAR : GPU_COPY_TO_SRGB;
  gpu_stream_write(r->gpu, GPU_REC_COPY, &c, sizeof(c));
  r->gpu_stats.copies++;
  return true;
}

void raster3d_draw_rectangle(Raster3d *r, const uint32_t *regs, const Gpu_Memory *mem) {
  if (!r || !r->ready || frame_skips(r, frame_target(regs, 0))) return;
  const uint32_t *w = regs + RASTER_REG_RECTANGLE;
  const uint32_t select = regs[REG_CT_SELECT], target = (select >> 4u) & 7u;
  Surface_Desc d;
  const Color_Format *f = NULL;
  if (!(select & 0xfu) || !color_target_desc(r, regs, target, &d) || !(f = color_format(d.format))) {
    log_gap(LOG_GAP_RECTANGLE, "no colour target to draw it into");
    return;
  }
  /* The layer the registers name, from the target's first: as a draw's. */
  const uint32_t *rt = regs + REG_RT + target * REG_RT_STRIDE, fixed = regs[REG_RT_LAYER];
  const uint32_t layer = fixed & RT_LAYER_FROM_PROGRAM ? 0u : fixed & RT_LAYER_COUNT_MASK;
  if (!color_layer(regs, target, drawn_layer(layer, rt[RT_WORD_BASE_LAYER], rt[RT_WORD_LAYERS]), &d)) {
    log_gap(LOG_GAP_RECTANGLE, "the target does not have its layer %u", rt[RT_WORD_BASE_LAYER] & RT_LAYER_COUNT_MASK);
    return;
  }
  Rectangle rect;
  if (!rectangle_parse(regs, &d, &rect)) return;
  if (fabs(rect.from[0]) > RECT_REACH || fabs(rect.to[0]) > RECT_REACH || fabs(rect.from[1]) > RECT_REACH ||
      fabs(rect.to[1]) > RECT_REACH) {
    log_gap(LOG_GAP_RECTANGLE, "a source from %.0f,%.0f to %.0f,%.0f, past any texture", rect.from[0], rect.from[1], rect.to[0], rect.to[1]);
    return;
  }
  const uint64_t tic_pool = addr40(regs[REG_TEX_HEADER_POOL], regs[REG_TEX_HEADER_POOL + 1u]);
  const uint64_t tsc_pool = addr40(regs[REG_SAMPLER_POOL], regs[REG_SAMPLER_POOL + 1u]);
  uint32_t tic[8], tsc[8];
  if (!tic_pool || !mem->read(mem->user, tic_pool + (uint64_t)(w[RECT_TEXTURE] & TIC_INDEX_MASK) * TEX_HEADER_BYTES, tic, sizeof(tic))) {
    log_gap(LOG_GAP_RECTANGLE, "texture %u has no header", w[RECT_TEXTURE]);
    return;
  }
  Tex_Header h;
  tex_header_parse(tic, &h);
  if (!h.address || (h.type != TEX_TYPE_2D && h.type != TEX_TYPE_2D_NO_MIPMAP)) {
    log_gap(LOG_GAP_RECTANGLE, "texture %u is of type %u, not a 2D one", w[RECT_TEXTURE], (unsigned)h.type);
    return;
  }
  Tex_Sampler s;
  memset(&s, 0, sizeof(s));
  s.mag_filter = 1;
  if (tsc_pool && mem->read(mem->user, tsc_pool + (uint64_t)w[RECT_SAMPLER] * TEX_SAMPLER_BYTES, tsc, sizeof(tsc)))
    tex_sampler_parse(tsc, &s);
  const uint32_t mask = regs[REG_CT_WRITE]; /* the first target's, with one mask for all or one each */
  if (!(mask & (COLOR_MASK_RGB | COLOR_MASK_ALPHA))) return;
  if ((mask & COLOR_MASK_RGB) != COLOR_MASK_RGB) {
    log_gap(LOG_GAP_RECTANGLE, "not drawn under the colour mask 0x%x", mask);
    return;
  }
  if (!(mask & COLOR_MASK_ALPHA)) log_gap(LOG_GAP_RECTANGLE_STATE, "its alpha is written though the colour mask leaves it out");
  if (regs[REG_BLEND_ENABLE] & 1u) log_gap(LOG_GAP_RECTANGLE_STATE, "blending is on: drawn without it");
  if ((select & 0xfu) > 1u) log_gap(LOG_GAP_RECTANGLE_STATE, "%u colour targets: drawn into the first", select & 0xfu);
  if (r->gpu) {
    (void)gpu_draw_rectangle(r, tic, &h, &s, &rect, &d, f, mem);
    return;
  }
  /* The target first: it may take the place of the surface used longest
   * ago, and a texture that is a target reads that one's pixels. */
  Raster3d_Surface *to = surface_get(r, &d, mem, true);
  Raster3d_Texture *t = texture_load(r, tic, mem, true);
  if (t && t->image.texels == to->pixels) {
    log_gap(LOG_GAP_RECTANGLE, "a target into itself is not drawn");
    return;
  }
  if (!t || f->kind == KIND_UINT || f->kind == KIND_SINT || h.data_type[0] == TEX_DATA_UINT || h.data_type[0] == TEX_DATA_SINT) {
    log_gap(LOG_GAP_RECTANGLE, "a %ux%u texture of format 0x%02x into a target of format 0x%02x is not drawn", h.width, h.height,
            h.format, d.format);
    return;
  }
  const double su = h.normalized ? 1.0 / h.width : 1.0, sv = h.normalized ? 1.0 / h.height : 1.0;
  for (int32_t y = rect.clip.y0; y < rect.clip.y1; y++) {
    uint8_t *line = to->pixels + (uint64_t)y * to->width * to->bytes_per_pixel;
    const float v = (float)((rect.v + (y + 0.5 - rect.y) * rect.dv) * sv);
    for (int32_t x = rect.clip.x0; x < rect.clip.x1; x++) {
      const float at[3] = {(float)((rect.u + (x + 0.5 - rect.x) * rect.du) * su), v, 0.0f};
      uint32_t color[4];
      tex_sample(&t->image, &s, at, 0.0f, 0.0f, false, NULL, color);
      encode_color(f, color, line + (uint64_t)x * to->bytes_per_pixel);
    }
  }
  to->dirty = true;
}

/* ---- compute ------------------------------------------------------ */

#define COMPUTE_GROUPS (COMPUTE_MAX_BLOCK_THREADS / SM_LANES)
#define COMPUTE_REGS 0x1000u /* a 3D-layout register file for the texture resolver */

/* A compute program: code from `address`, no shader program header (the
 * decoder is given a zeroed one in front). Cached apart from graphics
 * programs by its stage. */
static const Sm_Program *compute_program_get(Raster3d *r, uint64_t address, const Gpu_Memory *mem) {
  r->tick++;
  Raster3d_Program_Place *place;
  Raster3d_Program *slot = program_known(r, address, true, mem, &place);
  if (slot) return slot->too_long ? NULL : &slot->program;
  uint8_t *bytes = r->program_bytes;
  memset(bytes, 0, SM_SPH_BYTES);
  uint32_t extent;
  const uint32_t got = program_read(mem, address, bytes, SM_SPH_BYTES, &extent);
  if (got <= SM_SPH_BYTES) return NULL;
  bool decoded;
  slot = program_slot(r, address, extent, program_cut(extent, got), true, place, &decoded);
  if (decoded) return slot->too_long ? NULL : &slot->program;
  sm_program_decode(bytes, extent, address, &slot->program);
  slot->too_long = program_too_long(&slot->program, extent, got);
  warn_program_cut(&slot->program, extent, got);
  slot->program.header.stage = SM_STAGE_COMPUTE;
  if (r->on_program_decoded) r->on_program_decoded(r->on_program_user, &slot->program);
  slot->valid = true;
  if (slot->too_long) return NULL;
  r->stats.unknown_ops += slot->program.unknown_ops;
  warn_program_gaps("compute program", &slot->program);
  return &slot->program;
}

/* Global writes of the dispatch, as a few merged ranges, so what is
 * cached over them is checked again afterwards (raster3d_sync_range) -
 * without one span reaching over unrelated render targets. */
#define COMPUTE_WRITE_RANGES 32u
#define COMPUTE_WRITE_MERGE_GAP 4096u /* ranges closer than this merge */
/* A dispatch's, until it has too many: what lies between its writes may be
 * another dispatch's output on the GPU, which the mirrors keep by block. */
#define COMPUTE_WRITE_FINE_GAP (GPU_MIRROR_BLOCK_BYTES - 1u)
typedef struct Compute_Writes {
  uint64_t lo[COMPUTE_WRITE_RANGES], hi[COMPUTE_WRITE_RANGES];
  uint32_t count;
  uint32_t gap; /* ranges at most this far apart merge */
} Compute_Writes;
static Compute_Writes g_compute_writes;
/* A compute worker's own list while it runs blocks (compute_parallel). */
static _Thread_local Compute_Writes *t_compute_writes;

static void compute_writes_begin(Compute_Writes *w, uint32_t gap) {
  w->count = 0;
  w->gap = gap;
}

static void compute_writes_add(Compute_Writes *w, uint64_t va, uint64_t end) {
  for (uint32_t i = 0; i < w->count; i++) {
    if (va <= w->hi[i] + w->gap && end + w->gap >= w->lo[i]) {
      if (va < w->lo[i]) w->lo[i] = va;
      if (end > w->hi[i]) w->hi[i] = end;
      return;
    }
  }
  if (w->count < COMPUTE_WRITE_RANGES) {
    w->lo[w->count] = va;
    w->hi[w->count] = end;
    w->count++;
    return;
  }
  if (w->gap < COMPUTE_WRITE_MERGE_GAP) { /* scattered: fewer, wider ranges from here on */
    const Compute_Writes fine = *w;
    compute_writes_begin(w, COMPUTE_WRITE_MERGE_GAP);
    for (uint32_t i = 0; i < fine.count; i++) compute_writes_add(w, fine.lo[i], fine.hi[i]);
    compute_writes_add(w, va, end);
    return;
  }
  /* Full: widen the last range (a rare dispatch scattering widely). */
  if (va < w->lo[w->count - 1u]) w->lo[w->count - 1u] = va;
  if (end > w->hi[w->count - 1u]) w->hi[w->count - 1u] = end;
}

static void compute_note_write(uint64_t va, uint64_t end) {
  compute_writes_add(t_compute_writes ? t_compute_writes : &g_compute_writes, va, end);
}

static void compute_note_store(uint64_t va, uint32_t size);

static bool compute_global_write(void *user, uint64_t va, const void *src, uint32_t size) {
  const bool ok = env_global_write(user, va, src, size);
  compute_note_write(va, va + size);
  if (ok) compute_note_store(va, size);
  return ok;
}

/* ---- surfaces (SUST, SULD, SUATOM) --------------------------------------
 *
 * A surface is a texture header in the pool (handle = its index); a texel
 * is converted to or from its format in guest memory, so textures over it
 * re-validate like any compute output. Pixel programs run on several
 * threads: each access holds the workers' lock, SUATOM's read and write
 * being one step - except a whole texel's store by a program that only
 * stores (t_stores_alone), whose threads have nothing to share. With the
 * lock taken for every pixel, one such pass of Pokemon Scarlet's kept the
 * GPU thread waiting for 46% of its time. Compute programs with surfaces
 * run serially anyway (compute_blocks_shared,
 * program_keeps_groups_serial). */
#define SURFACE_HEADERS 8u /* parsed headers kept, by handle */
#define SURFACE_TEXEL_BYTES 16u
typedef struct Surface_Header {
  uint64_t pool;
  uint32_t handle, epoch;
  Tex_Header header;
} Surface_Header;
static _Thread_local Surface_Header t_surface_headers[SURFACE_HEADERS]; /* read again in each epoch */
static _Thread_local bool t_stores_alone; /* a band of a program that stores to surfaces and does not read them */
static Compute_Writes g_band_writes[WORKERS_MAX]; /* each band thread's stores (surface_bands_join) */
static bool g_cpu_compute_loads; /* the dispatch running here loads from surfaces, in GPU mode */
static bool g_cpu_compute_stores; /* ... or only stores to them */

/* An image that GPU programs store into (image passes, dispatches) is newer
 * there than in guest memory, and what the CPU stores to it sends whole rows of guest memory
 * up: those texels come back first. Any other image, guest memory has. */
static void reduced_image_read_back(const Draw_Context *ctx, const Tex_Header *h) {
  Raster3d *r = ctx->r;
  const uint64_t end = h->address + tex_read_bytes(h);
  bool newer = false;
  for (uint32_t i = 0; i < r->gpu_surface_end; i++) { /* (a volume: each of its slices) */
    if (r->gpu_surface_span[i][0] >= end || h->address >= r->gpu_surface_span[i][1]) continue;
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    if (!s->in_use || !s->image_reduced || s->read_back == s->written) continue; /* (read back since it was last drawn into) */
    gpu_surface_refresh(r, s, ctx->mem); /* what the CPU wrote since; a stale target is not read back */
    newer = true;
  }
  if (newer) read_back_now(r, ctx->mem, h->address, end - h->address);
}
static uint32_t g_surface_epoch = 1; /* counts draws and dispatches: headers are read again in each */
/* The images the dispatch running here names, for its memo; one more than
 * fit: there are others. (Programs with surfaces run on one thread.) */
#define COMPUTE_IMAGES 8u
static uint32_t g_cpu_compute_image[COMPUTE_IMAGES], g_cpu_compute_images;

static void compute_note_image(uint32_t handle) {
  for (uint32_t i = 0; i < g_cpu_compute_images && i < COMPUTE_IMAGES; i++)
    if (g_cpu_compute_image[i] == handle) return;
  if (g_cpu_compute_images < COMPUTE_IMAGES) g_cpu_compute_image[g_cpu_compute_images] = handle;
  if (g_cpu_compute_images <= COMPUTE_IMAGES) g_cpu_compute_images++;
}

/* A draw or dispatch starts: none of its writes noted yet. */
static void surfaces_begin(void) {
  g_surface_epoch++;
  compute_writes_begin(&g_compute_writes, COMPUTE_WRITE_MERGE_GAP);
}

/* Around a band thread's triangles, and after all of them have returned:
 * each notes its stores in a list of its own. */
static void surface_band_begin(uint32_t index, bool stores_alone) {
  compute_writes_begin(&g_band_writes[index], COMPUTE_WRITE_MERGE_GAP);
  t_compute_writes = &g_band_writes[index];
  t_stores_alone = stores_alone;
}

static void surface_band_end(void) {
  t_compute_writes = NULL;
  t_stores_alone = false;
}

static void surface_bands_join(uint32_t count) {
  for (uint32_t i = 0; i < count && i < WORKERS_MAX; i++) {
    const Compute_Writes *w = &g_band_writes[i];
    for (uint32_t k = 0; k < w->count; k++) compute_note_write(w->lo[k], w->hi[k]);
  }
}

/* The surface `handle` names, NULL when its header cannot be read. */
static const Tex_Header *surface_header(const Draw_Context *ctx, uint32_t handle) {
  const uint64_t pool = addr40(ctx->regs[REG_TEX_HEADER_POOL], ctx->regs[REG_TEX_HEADER_POOL + 1u]);
  handle &= 0xfffffu;
  Surface_Header *s = &t_surface_headers[handle % SURFACE_HEADERS];
  if (s->epoch == g_surface_epoch && s->pool == pool && s->handle == handle) return &s->header;
  if (g_cpu_compute_hash) compute_note_image(handle);
  uint32_t words[8];
  if (!pool || !ctx->mem->read(ctx->mem->user, pool + (uint64_t)handle * TEX_HEADER_BYTES, words, sizeof(words))) return NULL;
  tex_header_parse(words, &s->header);
  /* An image a dispatch loads from may hold what the GPU drew: read back
   * now, before the dispatch's own stores, as the textures it samples. */
  const uint64_t image_bytes = tex_read_bytes(&s->header);
  if (g_cpu_compute_loads && image_bytes) compute_read_back(ctx->r, ctx->mem, s->header.address, image_bytes);
  else if (g_cpu_compute_stores && image_bytes) reduced_image_read_back(ctx, &s->header);
  s->pool = pool;
  s->handle = handle;
  s->epoch = g_surface_epoch;
  return &s->header;
}

/* Where the texel at `coords` lies (`bytes`: the format's texel size). */
static bool surface_texel(const Tex_Header *h, uint32_t target, const uint32_t coords[3], uint64_t *va, uint32_t *bytes) {
  uint64_t offset = 0;
  uint32_t x = coords[0], within = 0, bw = 0, bh = 0;
  if (target & SM_SURFACE_BYTE_X) {
    if (!tex_format_info(h->format, bytes, &bw, &bh)) return false;
    within = x % *bytes;
    x /= *bytes;
  }
  if (!tex_texel_address(h, x, coords[1], coords[2], &offset, bytes)) return false;
  *va = h->address + offset + within;
  return true;
}

static void env_surface_store(void *user, uint32_t handle, uint32_t target, const uint32_t coords[3],
                              const uint32_t data[4], uint32_t mask, uint32_t raw_bytes) {
  const Draw_Context *ctx = ((const Tex_Resolver *)user)->ctx;
  bool locked = !t_stores_alone;
  if (locked) workers_lock(&ctx->r->workers);
  const Tex_Header *h = surface_header(ctx, handle);
  uint64_t va = 0;
  uint32_t bytes = 0;
  if (h && surface_texel(h, target, coords, &va, &bytes)) {
    uint8_t texel[SURFACE_TEXEL_BYTES], keep[SURFACE_TEXEL_BYTES];
    bool ok = true;
    if (raw_bytes) {
      bytes = raw_bytes;
      memcpy(texel, data, bytes);
      memset(keep, 0xff, bytes);
    } else {
      ok = tex_encode_texel(h->format, h->data_type, data, mask, texel, keep);
    }
    if (ok && bytes <= sizeof(texel)) {
      bool partial = false;
      for (uint32_t i = 0; i < bytes; i++) partial = partial || keep[i] != 0xffu;
      if (partial && !locked) { /* reads what it keeps: one step with its write */
        workers_lock(&ctx->r->workers);
        locked = true;
      }
      uint8_t old[SURFACE_TEXEL_BYTES];
      if (partial && ctx->mem->read(ctx->mem->user, va, old, bytes))
        for (uint32_t i = 0; i < bytes; i++) texel[i] = (uint8_t)((texel[i] & keep[i]) | (old[i] & ~keep[i]));
      (void)ctx->mem->write(ctx->mem->user, va, texel, bytes);
      compute_note_write(va, va + bytes);
    }
  }
  if (locked) workers_unlock(&ctx->r->workers);
}

static void env_surface_load(void *user, uint32_t handle, uint32_t target, const uint32_t coords[3], uint32_t raw_bytes,
                             uint32_t out[4]) {
  const Draw_Context *ctx = ((const Tex_Resolver *)user)->ctx;
  workers_lock(&ctx->r->workers);
  const Tex_Header *h = surface_header(ctx, handle);
  uint64_t va = 0;
  uint32_t bytes = 0;
  if (h && surface_texel(h, target, coords, &va, &bytes)) {
    uint8_t texel[SURFACE_TEXEL_BYTES];
    if (raw_bytes) bytes = raw_bytes;
    if (bytes <= sizeof(texel) && ctx->mem->read(ctx->mem->user, va, texel, bytes)) {
      if (raw_bytes) memcpy(out, texel, bytes);
      else tex_load_texel(h, texel, out);
    }
  }
  workers_unlock(&ctx->r->workers);
}

static uint64_t env_surface_atomic(void *user, uint32_t handle, uint32_t target, const uint32_t coords[3], uint32_t op,
                                   uint32_t size, uint64_t src, uint64_t compare) {
  const Draw_Context *ctx = ((const Tex_Resolver *)user)->ctx;
  uint64_t old = 0, va = 0;
  uint32_t bytes = 0;
  workers_lock(&ctx->r->workers);
  const Tex_Header *h = surface_header(ctx, handle);
  if (h && surface_texel(h, target, coords, &va, &bytes)) {
    if (size == SM_ATOM_SD32) size = h->data_type[0] == TEX_DATA_SINT ? SM_ATOM_S32 : SM_ATOM_U32;
    if (size == SM_ATOM_SD64) size = h->data_type[0] == TEX_DATA_SINT ? SM_ATOM_S64 : SM_ATOM_U64;
    bytes = size == SM_ATOM_U64 || size == SM_ATOM_S64 ? sizeof(uint64_t) : sizeof(uint32_t);
    if (ctx->mem->read(ctx->mem->user, va, &old, bytes)) {
      const uint64_t result = op != SM_ATOM_CAS ? sm_atomic(op, size, old, src) : old == compare ? src : old;
      (void)ctx->mem->write(ctx->mem->user, va, &result, bytes);
      compute_note_write(va, va + bytes);
    }
  }
  workers_unlock(&ctx->r->workers);
  return old;
}

/* Before a draw whose programs use surfaces: what is drawn so far reaches
 * guest memory, where they read and write (in GPU mode it stays on the
 * GPU: draw_surfaces_read_back). */
static void draw_surfaces_begin(Raster3d *r, const Gpu_Memory *mem) {
  if (r->gpu) return;
  for (uint32_t i = 0; i < RASTER_SURFACES; i++) surface_write_back(r, &r->surfaces[i], mem);
}

/* GPU mode, a pass shaded on the CPU: the images its SULDs and SUATOMs name
 * may hold what the GPU drew or cleared. They reach guest memory here, on
 * the draw's thread, before any band runs. A handle from a register is not
 * known yet: that image is read as guest memory has it. */
static void draw_surfaces_read_back(const Draw_Context *ctx, const Sm_Program *program) {
  for (uint32_t pc = 0; pc < program->word_count; pc++) {
    const Sm_Insn *in = &program->insns[pc];
    if (!sm_is_surface_op(in->op)) continue;
    uint32_t handle, slot, offset;
    if (!sm_surface_bound_handle(&ctx->env[1], in, &handle)) {
      if (!wgsl_trace_handle(program, pc, &slot, &offset)) continue;
      handle = cbuf_word(&ctx->env[1], slot, offset);
    }
    const Tex_Header *h = surface_header(ctx, handle);
    const uint64_t bytes = h ? tex_read_bytes(h) : 0u;
    if (!bytes) continue;
    if (in->op == SM_OP_SUST) reduced_image_read_back(ctx, h);
    else read_back_now(ctx->r, ctx->mem, h->address, bytes);
  }
}

/* After it: what is cached over the images it wrote is checked again. */
static void draw_surfaces_end(Raster3d *r, const Gpu_Memory *mem) {
  for (uint32_t i = 0; i < g_compute_writes.count; i++) {
    if (r->gpu) vpool_compare_again(g_compute_writes.lo[i], g_compute_writes.hi[i] - g_compute_writes.lo[i]);
    raster3d_sync_range(r, mem, g_compute_writes.lo[i], g_compute_writes.hi[i] - g_compute_writes.lo[i], true);
  }
  g_compute_writes.count = 0;
}

/* ---- compute blocks on the renderer's workers ---------------------- */

/* Blocks (CTAs) are independent, so a dispatch's blocks are shared out
 * among the renderer's workers, each with its own groups and shared
 * memory. GPU memory access is thread-safe below the workers' lock (nvdrv
 * translation and the vmm only read their tables). Programs that sample
 * textures stay serial: the texture cache is not. */
#define COMPUTE_WORKER_GROUPS 8u /* blocks of up to 256 threads */
typedef struct Compute_Worker {
  Sm_Thread groups[COMPUTE_WORKER_GROUPS];
  Sm_Group_State states[COMPUTE_WORKER_GROUPS];
  uint8_t shared[COMPUTE_MAX_SHARED_BYTES];
  Sm_Env env;
  Compute_Writes writes;
  bool faulted;
  bool used;
} Compute_Worker;
static Compute_Worker g_compute_workers[WORKERS_MAX];

typedef struct Compute_Job {
  const Sm_Program *program;
  const Compute_Launch *launch;
  const Sm_Env *env;
  Workers *workers;
  uint32_t threads, group_count, blocks;
  uint32_t next_block; /* workers_take */
} Compute_Job;

static bool compute_read_unlocked(void *user, uint64_t va, void *out, uint32_t size) {
  const Draw_Context *ctx = ((const Tex_Resolver *)user)->ctx;
  compute_note_read(va, size);
  return ctx->mem->read(ctx->mem->user, va, out, size);
}

static bool compute_write_unlocked(void *user, uint64_t va, const void *src, uint32_t size) {
  const Draw_Context *ctx = ((const Tex_Resolver *)user)->ctx;
  const bool ok = ctx->mem->write(ctx->mem->user, va, src, size);
  compute_note_write(va, va + size);
  if (ok) compute_note_store(va, size);
  return ok;
}

/* What keeps a compute program off the GPU among its instructions, or NULL.
 * Formatted stores to images do not (compute_images). */
static const char *program_cpu_only_reason(const Sm_Program *program) {
  bool tex = false, bindless = false, surfaces = false, reduces = false, stores = false;
  for (uint32_t i = 0; i < program->word_count; i++) {
    const uint32_t op = program->insns[i].op;
    if (op >= SM_OP_TEX && op <= SM_OP_TXD) tex = true;
    if (sm_is_bindless_texture_op((uint16_t)op)) bindless = true;
    Sm_Surface_Store store;
    if (op == SM_OP_SURED) reduces = true;
    else if (sm_surface_store(&program->insns[i], &store)) stores = true;
    else if (sm_is_surface_op((uint16_t)op)) surfaces = true;
  }
  if (surfaces) return "it loads from images or stores raw bytes (SULD, SUATOM, SUST.D)";
  if (reduces && stores) return "it stores to images and reduces into them (SUST, SURED)";
  static bool logged;
  if (reduces && !logged) {
    logged = true;
    log_warn("[gpu] compute program %llx reduces into an image (SURED): on the GPU that does nothing",
             (unsigned long long)program->address);
  }
  if (bindless) return "it samples bindless textures (TEX.B, ...)";
  (void)tex; /* plain sampling binds the textures (compute_on_gpu) */
  return NULL;
}

/* Whether a block's lane groups must run on one thread: textures and
 * surfaces (their caches), atomics - ATOMS too, whose shared memory the
 * groups update a word at a time without a lock. */
static bool program_keeps_groups_serial(const Sm_Program *program) {
  if (program->uses_surfaces) return true;
  for (uint32_t i = 0; i < program->word_count; i++) {
    const uint16_t op = program->insns[i].op;
    if (sm_is_texture_op(op) || sm_is_global_atomic(op) || sm_is_shared_atomic(op)) return true;
  }
  return false;
}

/* Whether the workers may share a dispatch's blocks. Blocks with atomics
 * meet in an order that varies from run to run, as on hardware (a list
 * appended to comes out in another order); the software renderer, whose
 * output is the same for every worker count, runs those in order. ATOMS
 * stay within their block, which one worker runs. */
static bool compute_blocks_shared(const Raster3d *r, const Sm_Program *program) {
  if (program->uses_surfaces) return false;
  for (uint32_t i = 0; i < program->word_count; i++)
    if (sm_is_texture_op(program->insns[i].op)) return false;
  return r->gpu || !program->global_atomics;
}

/* Runs block `b` of the dispatch on `groups`; false on a fault. */
static bool compute_block(const Compute_Job *job, const Sm_Env *env, uint32_t b, Sm_Thread *groups,
                          Sm_Group_State *states) {
  const Compute_Launch *launch = job->launch;
  const uint32_t bx = b % launch->grid[0], by = (b / launch->grid[0]) % launch->grid[1],
                 bz = b / (launch->grid[0] * launch->grid[1]);
  memset(env->shared, 0, env->shared_bytes);
  bool running[COMPUTE_GROUPS];
  for (uint32_t g = 0; g < job->group_count; g++) {
    Sm_Thread *t = &groups[g];
    const uint32_t first = g * SM_LANES, lanes = job->threads - first < SM_LANES ? job->threads - first : SM_LANES;
    sm_thread_reset(t, lanes);
    for (uint32_t l = 0; l < lanes; l++) {
      const uint32_t id = first + l;
      t->tid[0][l] = id % launch->block[0];
      t->tid[1][l] = (id / launch->block[0]) % launch->block[1];
      t->tid[2][l] = id / (launch->block[0] * launch->block[1]);
    }
    t->ctaid[0] = bx;
    t->ctaid[1] = by;
    t->ctaid[2] = bz;
    sm_group_begin(&states[g], t);
    running[g] = true;
  }
  /* Every group to the next barrier (or its end), then again. */
  for (bool any = true; any;) {
    any = false;
    for (uint32_t g = 0; g < job->group_count; g++) {
      if (!running[g]) continue;
      const Sm_Group_Status status = sm_group_run(job->program, env, &groups[g], &states[g]);
      if (status == SM_GROUP_FAULT) return false;
      running[g] = status == SM_GROUP_BARRIER;
      any = any || running[g];
    }
  }
  return true;
}

/* One block's lane groups shared out among the workers, from barrier to
 * barrier (a dispatch of a single large block - SSBU's are 256 threads,
 * eight groups - would otherwise run on one thread). The groups share
 * the block's shared memory, as warps do; between barriers they are
 * independent. */
typedef struct Block_Phase {
  const Compute_Job *job;
  const Sm_Env *env;
  Sm_Thread *groups;
  Sm_Group_State *states;
  bool *running;
} Block_Phase;

static void block_phase_task(void *user, uint32_t index, uint32_t count) {
  const Block_Phase *phase = (const Block_Phase *)user;
  Compute_Worker *w = &g_compute_workers[index];
  if (!w->used) { /* the first phase of the block */
    w->env = *phase->env;
    w->env.global_read = compute_read_unlocked;
    w->env.global_write = compute_write_unlocked;
    compute_writes_begin(&w->writes, COMPUTE_WRITE_FINE_GAP);
    w->faulted = false;
    w->used = true;
  }
  t_compute_writes = &w->writes;
  for (uint32_t g = index; g < phase->job->group_count; g += count) {
    if (!phase->running[g]) continue;
    const Sm_Group_Status status = sm_group_run(phase->job->program, &w->env, &phase->groups[g], &phase->states[g]);
    if (status == SM_GROUP_FAULT) w->faulted = true;
    phase->running[g] = status == SM_GROUP_BARRIER;
  }
  t_compute_writes = NULL;
}

/* compute_block with the groups on the workers; false on a fault. */
static bool compute_block_split(const Compute_Job *job, const Sm_Env *env, Sm_Thread *groups, Sm_Group_State *states) {
  const Compute_Launch *launch = job->launch;
  memset(env->shared, 0, env->shared_bytes);
  bool running[COMPUTE_GROUPS];
  for (uint32_t g = 0; g < job->group_count; g++) {
    Sm_Thread *t = &groups[g];
    const uint32_t first = g * SM_LANES, lanes = job->threads - first < SM_LANES ? job->threads - first : SM_LANES;
    sm_thread_reset(t, lanes);
    for (uint32_t l = 0; l < lanes; l++) {
      const uint32_t id = first + l;
      t->tid[0][l] = id % launch->block[0];
      t->tid[1][l] = (id / launch->block[0]) % launch->block[1];
      t->tid[2][l] = id / (launch->block[0] * launch->block[1]);
    }
    t->ctaid[0] = t->ctaid[1] = t->ctaid[2] = 0;
    sm_group_begin(&states[g], t);
    running[g] = true;
  }
  for (uint32_t i = 0; i < WORKERS_MAX; i++) g_compute_workers[i].used = false;
  Block_Phase phase = {job, env, groups, states, running};
  const uint32_t n = job->group_count < job->workers->count ? job->group_count : job->workers->count;
  for (bool any = true; any;) {
    workers_run(job->workers, n, block_phase_task, &phase);
    any = false;
    for (uint32_t g = 0; g < job->group_count; g++) any = any || running[g];
    for (uint32_t i = 0; i < n; i++)
      if (g_compute_workers[i].faulted) any = false;
  }
  bool faulted = false;
  for (uint32_t i = 0; i < WORKERS_MAX; i++) {
    const Compute_Worker *w = &g_compute_workers[i];
    if (!w->used) continue;
    faulted = faulted || w->faulted;
    for (uint32_t k = 0; k < w->writes.count; k++) compute_note_write(w->writes.lo[k], w->writes.hi[k]);
  }
  return !faulted;
}

static void compute_task(void *user, uint32_t index, uint32_t count) {
  (void)count;
  Compute_Job *job = (Compute_Job *)user;
  Compute_Worker *w = &g_compute_workers[index];
  w->env = *job->env;
  w->env.shared = w->shared;
  w->env.global_read = compute_read_unlocked;
  w->env.global_write = compute_write_unlocked;
  w->env.atomics = &g_global_atomics;
  compute_writes_begin(&w->writes, COMPUTE_WRITE_FINE_GAP);
  w->faulted = false;
  w->used = true;
  t_compute_writes = &w->writes;
  for (;;) {
    const uint32_t b = workers_take(job->workers, &job->next_block);
    if (b >= job->blocks) break;
    if (!compute_block(job, &w->env, b, w->groups, w->states)) w->faulted = true;
  }
  t_compute_writes = NULL;
}

/* ---- compute on the GPU (stream version 6) ------------------------------
 *
 * A dispatch's global memory is its storage buffers: NVN puts each one's
 * {address, size} at c[0][0x310 + 16 k]. They become windows the WGSL looks
 * addresses up in (gpu/wgsl.h), bound as GPU mirrors of that memory
 * (gpu/gpu_mirror.h). The first COMPUTE_PROFILE_RUNS dispatches of a
 * program run here on the CPU and record which windows it writes; after
 * that its dispatches go to the GPU, and the windows it writes become
 * GPU-owned (draws pulling vertices from them bind the mirror). A run that
 * wrote nothing (no particle alive yet) shows nothing, and does not count
 * until there were COMPUTE_PROFILE_IDLE_RUNS of them; and the windows its
 * stores are seen to name count as written, whether or not a run got there
 * (compute_store_windows).
 *
 * A profile is kept for as long as it can be: a program forgotten is
 * profiled again, on the CPU, slowly and against a guest copy of memory
 * other dispatches may have written on the GPU. 64 profiles taken in turn
 * forgot Tears of the Kingdom's programs every ~65 submissions;
 * COMPUTE_PROFILE_SETS sets of COMPUTE_PROFILE_WAYS, least recently used
 * out, hold them all. */
#define COMPUTE_PROFILE_RUNS 2u
#define COMPUTE_PROFILE_IDLE_RUNS 32u /* runs without a write until they count: some never write */
#define COMPUTE_TARGETS_HELD 4u /* render targets one CPU-run program samples that are read back for it */
#define COMPUTE_PROFILE_SETS 128u
#define COMPUTE_PROFILE_WAYS 8u
#define COMPUTE_PROFILE_HASH_SHIFT 32u
#define COMPUTE_PROFILE_MIX 0xff51afd7ed558ccdull /* murmur3 fmix64 */
#define COMPUTE_PROFILE_MIX_SHIFT 33u
#define COMPUTE_SSBO_DESC 0x310u
#define COMPUTE_SSBO_DESC_BYTES 16u
#define COMPUTE_SSBOS_ALL ((1u << WGSL_CS_MAX_WINDOWS) - 1u)
#define COMPUTE_UBO_DESC 0x210u /* the uniform buffers' descriptors, the same form, up to the storage buffers' */
#define COMPUTE_UNSIZED_BYTES (1u << 20) /* a storage buffer left unsized: up to this much of its mapping */

typedef struct Compute_Profile {
  uint64_t address;
  uint32_t hash, bytes;
  uint32_t cpu_runs;
  uint32_t idle_runs; /* those that wrote nothing */
  uint32_t written;  /* bit per storage buffer it writes: the CPU runs did, or a store names it */
  uint32_t used;     /* bit per storage buffer a CPU run accessed, or a store names (compute_windows) */
  bool stores_traced; /* compute_store_windows ran */
  Wgsl_Brx_Tables brx; /* its jump tables, once brx_ready */
  bool brx_ready;
  bool gpu_failed;   /* does not translate, or cannot be bound */
  bool mirror_logged; /* a window could not be mirrored (said once) */
  bool textures_logged; /* its textures were described (once) */
  bool images_logged;   /* why a dispatch of it that stores to images ran on the CPU was said (once) */
  bool reads_outside;   /* a CPU run read global memory outside its windows and uniform buffers */
  bool writes_outside;  /* ... or wrote it outside its windows, or a store names a buffer past them */
  bool outside_logged;  /* that was said (once) */
  bool reads_uniforms;  /* a CPU run read a uniform buffer by its address (compute_uniforms) */
  uint64_t last_used;   /* g_compute_profile_clock at the last lookup (least recently used goes) */
  /* GPU render targets its last CPU run sampled: read back before the next
   * (compute_read_back_targets). */
  uint64_t target[COMPUTE_TARGETS_HELD], target_bytes[COMPUTE_TARGETS_HELD];
  uint32_t target_count;
} Compute_Profile;
static Compute_Profile g_compute_profiles[COMPUTE_PROFILE_SETS][COMPUTE_PROFILE_WAYS];
static uint64_t g_compute_profile_clock;

/* The game was closed. Started again it gets the same addresses, and a
 * program found profiled there went to the GPU at its first dispatch: what
 * it left stayed off guest memory, where the first start had it. (A save
 * state's load keeps them: profiled in mid-game, a program would run on the
 * CPU against guest memory the GPU is ahead of.) */
static void compute_profiles_reset(void) {
  memset(g_compute_profiles, 0, sizeof(g_compute_profiles));
  g_compute_profile_clock = 0;
}

static Compute_Profile *compute_profile(const Sm_Program *program) {
  /* The set: address and hash mixed (murmur3's 64-bit finalizer), so that
   * programs a page apart, or one program at several addresses, spread. */
  uint64_t key = program->address ^ ((uint64_t)program->hash << COMPUTE_PROFILE_HASH_SHIFT);
  key ^= key >> COMPUTE_PROFILE_MIX_SHIFT;
  key *= COMPUTE_PROFILE_MIX;
  key ^= key >> COMPUTE_PROFILE_MIX_SHIFT;
  Compute_Profile *set = g_compute_profiles[key % COMPUTE_PROFILE_SETS];
  Compute_Profile *oldest = &set[0];
  for (uint32_t i = 0; i < COMPUTE_PROFILE_WAYS; i++) {
    Compute_Profile *p = &set[i];
    if (p->address == program->address && p->hash == program->hash && p->bytes == program->byte_size) {
      p->last_used = ++g_compute_profile_clock;
      return p;
    }
    if (p->last_used < oldest->last_used) oldest = p;
  }
  memset(oldest, 0, sizeof(*oldest));
  oldest->address = program->address;
  oldest->hash = program->hash;
  oldest->bytes = program->byte_size;
  oldest->last_used = ++g_compute_profile_clock;
  return oldest;
}

/* The CPU is about to read [va, va + bytes) of guest memory. If a compute
 * program's output there is only in a GPU buffer, the program runs on the
 * CPU from now on: this read sees an old copy, the next ones do not. */
void raster3d_cpu_reads(Raster3d *r, uint64_t va, uint64_t bytes) {
  uint32_t writer = 0;
  if (!r->gpu || !gpu_mirror_owned(va, bytes, &writer) || !writer) return;
  for (uint32_t s = 0; s < COMPUTE_PROFILE_SETS; s++)
    for (uint32_t i = 0; i < COMPUTE_PROFILE_WAYS; i++) {
      Compute_Profile *p = &g_compute_profiles[s][i];
      if (p->hash != writer || p->gpu_failed || !p->bytes) continue;
      p->gpu_failed = true;
      log_info("[gpu] compute program %08x goes back to the CPU: the CPU reads what it writes (0x%llx, %llu bytes)", writer,
               (unsigned long long)va, (unsigned long long)bytes);
    }
}

typedef struct Compute_Window {
  uint64_t base;
  uint32_t bytes;
  uint32_t slot; /* a storage buffer's number */
} Compute_Window;

/* The descriptors come from guest memory, not the program's copy of
 * c[0]: that holds only what the program reads (a buffer's address, often
 * not its size). Those past an empty one are listed if they are in `used`
 * (a bit each), which the program is known to access: any other may be left
 * from an earlier program. */
static uint32_t compute_windows(const Compute_Launch *launch, const Gpu_Memory *mem, uint32_t used, Compute_Window *w) {
  uint32_t n = 0;
  bool gap = false;
  if (!(launch->cbuf_valid & 1u)) return 0;
  for (uint32_t k = 0; k < WGSL_CS_MAX_WINDOWS; k++) {
    const uint32_t at = COMPUTE_SSBO_DESC + COMPUTE_SSBO_DESC_BYTES * k;
    if (at + 12u > launch->cbuf_size[0]) break;
    uint32_t d[3];
    if (!mem->read(mem->user, launch->cbuf_address[0] + at, d, sizeof(d))) break;
    const uint64_t base = (uint64_t)d[0] | (uint64_t)d[1] << 32;
    gap = gap || !base;
    if (!base || (gap && !((used >> k) & 1u))) continue;
    uint64_t bytes = d[2];
    if (!bytes) {
      const uint64_t extent = mem->extent ? mem->extent(mem->user, base) : COMPUTE_UNSIZED_BYTES;
      bytes = extent < COMPUTE_UNSIZED_BYTES ? extent : COMPUTE_UNSIZED_BYTES;
    }
    w[n].base = base;
    w[n].bytes = (uint32_t)bytes;
    w[n].slot = k;
    n++;
  }
  return n;
}

/* The launch's uniform buffers that are not bound as constant buffers. The
 * console binds eight at most to a compute program; NVN's compiler reads
 * the others by address, from descriptors it keeps with the storage
 * buffers' (Pokemon Scarlet's particle programs: four of them). False: they
 * are too many or too large to go with a dispatch. */
static bool compute_uniforms(const Compute_Launch *launch, const Gpu_Memory *mem, Compute_Window *w, uint32_t *count) {
  *count = 0;
  if (!(launch->cbuf_valid & 1u)) return true;
  uint32_t desc[(COMPUTE_SSBO_DESC - COMPUTE_UBO_DESC) / 4u];
  if (launch->cbuf_size[0] < COMPUTE_SSBO_DESC || !mem->read(mem->user, launch->cbuf_address[0] + COMPUTE_UBO_DESC, desc, sizeof(desc)))
    return true;
  for (uint32_t at = 0; at < sizeof(desc) / 4u; at += COMPUTE_SSBO_DESC_BYTES / 4u) {
    const uint32_t *d = desc + at;
    const uint64_t base = (uint64_t)d[0] | (uint64_t)d[1] << 32;
    bool bound = false, sent = false;
    for (uint32_t i = 0; i < COMPUTE_CBUFS; i++)
      bound = bound || (((launch->cbuf_valid >> i) & 1u) && launch->cbuf_address[i] == base);
    /* A second descriptor of a bound buffer may be one that is read by address. */
    for (uint32_t e = 0; e < at; e += COMPUTE_SSBO_DESC_BYTES / 4u) bound = bound && (desc[e] != d[0] || desc[e + 1u] != d[1]);
    for (uint32_t k = 0; k < *count; k++) sent = sent || (w[k].base == base && w[k].bytes >= d[2]);
    if (!base || !d[2] || bound || sent) continue;
    if (*count == WGSL_CS_MAX_UNIFORMS || d[2] > CBUF_SLOT_BYTES) return false;
    w[(*count)++] = (Compute_Window){base, d[2], 0};
  }
  return true;
}

/* While a profiled dispatch runs here: its windows and uniform buffers,
 * which windows it accessed (a bit per storage buffer), whether it read a
 * uniform buffer by address, and whether it read global memory outside them
 * all or wrote it outside the windows - on the GPU such reads see zeros, and
 * such writes are lost. */
static const Compute_Window *g_read_windows, *g_read_uniforms;
static uint32_t g_read_window_count, g_read_uniform_count;
static atomic_uint g_windows_used;
static atomic_bool g_read_outside, g_read_uniform, g_write_outside;

static bool compute_window_holds(const Compute_Window *w, uint32_t count, uint64_t va, uint32_t size) {
  for (uint32_t k = 0; k < count; k++)
    if (va >= w[k].base && va + size <= w[k].base + w[k].bytes) return true;
  return false;
}

static void compute_window_used(uint32_t slot) {
  if (!((atomic_load_explicit(&g_windows_used, memory_order_relaxed) >> slot) & 1u)) atomic_fetch_or(&g_windows_used, 1u << slot);
}

/* A profiled dispatch wrote [va, va + size). One that runs over a window's
 * end is that window's: a mirror holds whole pages. */
static void compute_note_store(uint64_t va, uint32_t size) {
  if (!g_read_windows) return;
  for (uint32_t k = 0; k < g_read_window_count; k++) {
    const Compute_Window *w = &g_read_windows[k];
    if (va >= w->base + w->bytes || va + size <= w->base) continue;
    compute_window_used(w->slot);
    return;
  }
  atomic_store(&g_write_outside, true);
}

/* VOLAND_STALE_READS (diagnostics, GPU mode): the CPU side's reads of
 * memory a GPU draw or dispatch wrote - a stale guest copy - logged with
 * the program reading it. */
static atomic_uint g_stale_reads_logged;

static void compute_note_read(uint64_t va, uint32_t size) {
  if (g_stale_reads && atomic_load(&g_stale_reads_logged) < STALE_LOG_LIMIT) {
    uint32_t id = 0, offset = 0;
    if (gpu_mirror_resident(va, size, 0, &id, &offset) && atomic_fetch_add(&g_stale_reads_logged, 1u) < STALE_LOG_LIMIT)
      log_warn("[gpu] the CPU reads 0x%llx (%u bytes), written on the GPU: a stale guest copy (%s %08x, vertex "
               "program %llx, pixel program %llx)", (unsigned long long)va, size,
               g_cpu_compute_hash ? "compute program" : "no compute", g_cpu_compute_hash,
               (unsigned long long)g_draw_programs[0], (unsigned long long)g_draw_programs[1]);
  }
  if (!g_read_windows) return;
  for (uint32_t k = 0; k < g_read_window_count; k++) {
    if (!compute_window_holds(&g_read_windows[k], 1u, va, size)) continue;
    compute_window_used(g_read_windows[k].slot);
    return;
  }
  atomic_store(compute_window_holds(g_read_uniforms, g_read_uniform_count, va, size) ? &g_read_uniform : &g_read_outside, true);
}

static uint32_t cbuf_words_read(const Sm_Program *program, const Sm_Env *env, uint32_t slot);
static uint32_t gpu_shader_for(Raster3d *r, const Sm_Program *program, const Wgsl_Program_Desc *desc);

/* Whether `handle` names a header with no texels to sample, for the CPU either. */
static bool texture_handle_empty(const uint32_t *regs, const Gpu_Memory *mem, uint32_t handle) {
  const uint64_t pool = addr40(regs[REG_TEX_HEADER_POOL], regs[REG_TEX_HEADER_POOL + 1u]);
  uint32_t tic[8];
  if (!pool || !mem->read(mem->user, pool + (uint64_t)(handle & TIC_INDEX_MASK) * TEX_HEADER_BYTES, tic, sizeof(tic))) return true;
  Tex_Header h;
  tex_header_parse(tic, &h);
  return !tex_read_bytes(&h) || !tex_decoded_bytes(&h);
}

/* The log's account of the images a program stores to and loads from (once
 * a program): what a GPU path for it would need. */
static void compute_describe_images(Raster3d *r, const Sm_Program *program, const Compute_Launch *launch, const Sm_Env *env,
                                    const uint32_t *regs, const Gpu_Memory *mem) {
  const uint64_t pool = addr40(regs[REG_TEX_HEADER_POOL], regs[REG_TEX_HEADER_POOL + 1u]);
  for (uint32_t pc = 0; pc < program->word_count; pc++) {
    const Sm_Insn *in = &program->insns[pc];
    if (!sm_is_surface_op(in->op)) continue;
    uint32_t handle, slot, offset, tic[8];
    if (!sm_surface_bound_handle(env, in, &handle)) {
      if (!wgsl_trace_handle(program, pc, &slot, &offset)) {
        log_info("[gpu] compute program %08x: %s at %u (%016llx) through a computed handle", program->hash, sm_op_name((Sm_Op)in->op),
                 pc, (unsigned long long)in->raw);
        continue;
      }
      handle = cbuf_word(env, slot, offset);
    }
    if (!pool || !mem->read(mem->user, pool + (uint64_t)(handle & TIC_INDEX_MASK) * TEX_HEADER_BYTES, tic, sizeof(tic))) continue;
    Tex_Header h;
    tex_header_parse(tic, &h);
    const Raster3d_Gpu_Surface *s = gpu_image_target(r, &h, h.address);
    log_info("[gpu] compute program %08x: %s at %u (%016llx): type %u %ux%ux%u fmt 0x%x data %u levels %u layout %u @%llx%s; grid "
             "%ux%ux%u of %ux%ux%u",
             program->hash, sm_op_name((Sm_Op)in->op), pc, (unsigned long long)in->raw, h.type, h.width, h.height, h.depth, h.format,
             h.data_type[0], h.levels, h.layout, (unsigned long long)h.address, s ? " a render target" : "", launch->grid[0],
             launch->grid[1], launch->grid[2], launch->block[0], launch->block[1], launch->block[2]);
  }
}

/* Whether a dispatch's output, which guest memory never had, lies in one
 * of these windows. */
static bool compute_windows_on_gpu(const Compute_Window *w, uint32_t count) {
  uint32_t writer;
  for (uint32_t k = 0; k < count; k++)
    if (gpu_mirror_owned(w[k].base, w[k].bytes, &writer)) return true;
  return false;
}

/* Once the CPU runs are over: the storage buffers `program`'s stores and
 * atomics name count as written, though no run may have got to them; one
 * past the windows is a store outside them. Where a store names none, any
 * may be written if the program never wrote, or names as many as are
 * traced: that store's may be one more. */
static void compute_store_windows(const Sm_Program *program, Compute_Profile *prof) {
  static Wgsl_Globals found;
  wgsl_find_store_globals(program, &found);
  uint32_t buffers = 0, slots = 0;
  bool untraced = false;
  for (uint32_t pc = 0; pc < program->word_count; pc++) {
    const uint16_t op = program->insns[pc].op;
    if (op != SM_OP_STG && op != SM_OP_ST && !sm_is_global_atomic(op)) continue;
    if (found.buffer_of[pc] < WGSL_MAX_GLOBALS) buffers |= 1u << found.buffer_of[pc] | found.also[pc];
    else untraced = true;
  }
  const bool more = untraced && found.count == WGSL_MAX_GLOBALS;
  for (uint32_t k = 0; k < found.count; k++) {
    if (!((buffers >> k) & 1u)) continue;
    const uint32_t at = found.offset[k] - COMPUTE_SSBO_DESC;
    if (found.slot[k] != 0u || found.offset[k] < COMPUTE_SSBO_DESC || at % COMPUTE_SSBO_DESC_BYTES != 0u)
      untraced = true; /* a pointer from elsewhere */
    else if (at / COMPUTE_SSBO_DESC_BYTES < WGSL_CS_MAX_WINDOWS) slots |= 1u << (at / COMPUTE_SSBO_DESC_BYTES);
    else prof->writes_outside = true;
  }
  prof->written |= slots;
  prof->used |= slots;
  if (more || (untraced && !prof->written)) prof->written = COMPUTE_SSBOS_ALL;
  prof->stores_traced = true;
}

/* An image a dispatch stores to on the GPU. Its slices are render targets
 * (Raster3d_Gpu_Surface), as if the guest had drawn it one by one: who
 * samples, copies or reads it back finds them as any target. The program
 * stores into the texture gpu_gather makes of them, which is also the one a
 * later draw samples, and each slice's target takes its layer after the
 * dispatch (GPU_BIND_STORE). An image of one layer is its target. */
#define COMPUTE_IMAGE_MAX_LAYERS 256u
/* Smaller ones stay on the CPU, in guest memory: a measured brightness or a
 * histogram, which the guest may well read. */
#define COMPUTE_IMAGE_MIN_TEXELS (64u * 64u)
#define TARGET_FORMAT_NONE 0u
/* Texture header word 3: the chain's last level, whatever level the view starts at. */
#define TIC_LEVELS_WORD 3u
#define TIC_LEVELS_SHIFT 28u
static const char k_partial_store[] = "a store of some of an image's components";
typedef struct Compute_Image {
  uint32_t handle;
  uint32_t id;     /* the texture the program stores into */
  uint32_t layers; /* 1: `id` is the target itself */
  uint32_t slice[COMPUTE_IMAGE_MAX_LAYERS]; /* gpu_surfaces slots */
  uint32_t gpu_format;
  uint32_t components; /* the format's own, as a store's mask */
  uint64_t address, end; /* its guest bytes */
} Compute_Image;

/* The render-target format of the texels a store through header `h` writes,
 * where the GPU has both; its components in `*mask`. */
static uint32_t image_target_format(const Tex_Header *h, uint32_t *mask) {
  static const struct {
    uint8_t format, type, target, components;
  } k_formats[] = {
      {0x01, TEX_DATA_FLOAT, 0xC0, 4}, {0x01, TEX_DATA_SINT, 0xC1, 4},  {0x01, TEX_DATA_UINT, 0xC2, 4}, /* R32G32B32A32 */
      {0x03, TEX_DATA_FLOAT, 0xCA, 4}, {0x03, TEX_DATA_SINT, 0xC8, 4},  {0x03, TEX_DATA_UINT, 0xC9, 4}, /* R16G16B16A16 */
      {0x04, TEX_DATA_FLOAT, 0xCB, 2}, {0x04, TEX_DATA_UINT, 0xCD, 2},                                  /* R32G32 */
      {0x08, TEX_DATA_UNORM, 0xD5, 4}, {0x08, TEX_DATA_UINT, 0xD9, 4},                                  /* A8B8G8R8 */
      {0x0C, TEX_DATA_FLOAT, 0xDE, 2},                                                                  /* R16G16 */
      {0x0F, TEX_DATA_FLOAT, 0xE5, 1}, {0x0F, TEX_DATA_SINT, 0xE3, 1},  {0x0F, TEX_DATA_UINT, 0xE4, 1}, /* R32 */
      {0x18, TEX_DATA_UNORM, 0xEA, 2}, {0x1B, TEX_DATA_FLOAT, 0xF2, 1}, {0x1D, TEX_DATA_UNORM, 0xF3, 1}, /* G8R8, R16, R8 */
      {0x21, TEX_DATA_FLOAT, 0xE0, 3},                                                                  /* BF10GF11RF11 */
  };
  for (uint32_t i = 0; i < sizeof(k_formats) / sizeof(k_formats[0]); i++) {
    if (k_formats[i].format != h->format) continue;
    bool same = !h->srgb;
    for (uint32_t c = 0; c < k_formats[i].components; c++) same = same && h->data_type[c] == k_formats[i].type;
    if (!same) continue;
    *mask = (1u << k_formats[i].components) - 1u;
    return k_formats[i].target;
  }
  return TARGET_FORMAT_NONE;
}

/* The target that is `d`, made if there is none, its texels as they are now
 * (what guest memory got since included). Not counted as drawn into. */
static Raster3d_Gpu_Surface *compute_image_target(Raster3d *r, const Surface_Desc *d, const Gpu_Memory *mem) {
  Raster3d_Gpu_Surface *s = gpu_surface_at(r, d->address, d->width);
  const bool same = s && !s->depth && s->format == d->format && s->width == d->width && s->height == d->height &&
                    s->block_linear == d->block_linear && s->block_height_log2 == d->block_height_log2 &&
                    s->block_depth_log2 == d->block_depth_log2;
  if (!same) {
    image_view_supersede(r, d); /* drawn since as another format: those texels, not this view's old ones */
    return gpu_surface_get(r, d, mem, true);
  }
  gpu_surface_refresh(r, s, mem);
  return s;
}

/* The image `handle` names, stored to by `store`, into images[k] (those
 * before it are the dispatch's others); NULL, or why it cannot be. Nothing
 * is made or uploaded for one that is refused for what it is. */
static const char *compute_image_bind(Raster3d *r, const uint32_t *regs, const Gpu_Memory *mem, uint32_t handle,
                                      const Sm_Surface_Store *store, Compute_Image *images, uint32_t k_image) {
  Compute_Image *image = &images[k_image];
  const uint64_t pool = addr40(regs[REG_TEX_HEADER_POOL], regs[REG_TEX_HEADER_POOL + 1u]);
  uint32_t tic[8];
  if (!pool || !mem->read(mem->user, pool + (uint64_t)(handle & TIC_INDEX_MASK) * TEX_HEADER_BYTES, tic, sizeof(tic)))
    return "an image without a header";
  Tex_Header h;
  tex_header_parse(tic, &h);
  const bool volume = h.type == TEX_TYPE_3D;
  if ((!volume && h.type != TEX_TYPE_2D && h.type != TEX_TYPE_2D_NO_MIPMAP) || volume != store->volume || store->layered != volume)
    return "an image that is neither 2D nor 3D";
  /* A view of one level of a chain too: the smaller levels would stay behind on the CPU, where no draw looks for them. */
  if (h.levels != 1u || (tic[TIC_LEVELS_WORD] >> TIC_LEVELS_SHIFT) || h.layout != TEX_LAYOUT_BLOCK_LINEAR || !h.address)
    return "an image with levels, or in plain rows";
  if (tex_tile_padded(&h)) return "an image padded to a tile width";
  Surface_Desc d;
  memset(&d, 0, sizeof(d));
  uint32_t bw = 0, bh = 0;
  bool direct = false;
  d.format = image_target_format(&h, &image->components);
  if (d.format == TARGET_FORMAT_NONE || !tex_format_info(h.format, &d.bytes_per_pixel, &bw, &bh)) return "an image of a format it cannot";
  image->gpu_format = gpu_color_format(d.format, &direct);
  if (!wgsl_storage_format(image->gpu_format, (r->gpu_compression & GPU_DEVICE_NORM16) != 0)) return "an image of a format it cannot";
  if (image->components & ~store->mask) return k_partial_store;
  image->layers = volume ? h.depth : 1u;
  if (!h.width || !h.height || !image->layers || image->layers > COMPUTE_IMAGE_MAX_LAYERS || (volume && h.depth < 2u))
    return "an image too deep";
  if ((uint64_t)h.width * h.height * image->layers < COMPUTE_IMAGE_MIN_TEXELS) return "a small image, which the guest may read";
  image->handle = handle;
  d.width = h.width;
  d.height = h.height;
  d.block_linear = true;
  d.block_height_log2 = h.block_height_log2;
  d.block_depth_log2 = volume ? h.block_depth_log2 : 0u;
  /* What the CPU reads of it later has to fit the way back, and a slice's bytes (with those between them) the staging buffer. */
  if ((uint64_t)d.width * d.height * d.bytes_per_pixel > RASTER_READBACK_BYTES || surface_guest_bytes(&d) > RASTER_MAX_GPU_TARGET_BYTES)
    return "an image too large to read back";
  /* WebGPU takes a texture once, and a second format's view of the same bytes would take the first one's target away. */
  image->address = h.address;
  image->end = h.address + tex_read_bytes(&h);
  for (uint32_t other = 0; other < k_image; other++)
    if (images[other].address < image->end && image->address < images[other].end) return "images that share memory";
  Raster3d_Gpu_Surface *first = NULL;
  for (uint32_t k = 0; k < image->layers; k++) {
    d.address = h.address + (volume ? gpu_slice_offset(&h, d.bytes_per_pixel, k) : 0u);
    Raster3d_Gpu_Surface *s = compute_image_target(r, &d, mem);
    if (!k) first = s;
    image->slice[k] = (uint32_t)(s - r->gpu_surfaces);
  }
  for (uint32_t k = 0; k < image->layers; k++) /* a full table took one for another */
    if (!r->gpu_surfaces[image->slice[k]].in_use || r->gpu_surfaces[image->slice[k]].width != h.width) return "a full table of targets";
  uint32_t levels = 1;
  bool deeper = false;
  image->id = volume ? gpu_gather(r, &h, first, mem, &levels, &deeper) : first->id;
  return image->id && levels == 1u && !deeper ? NULL : "an image that cannot be gathered";
}

/* The images `program` stores to, for `desc` (image_count, image_format,
 * image_of) and the dispatch's record; NULL, or why it runs on the CPU. */
static const char *compute_images(Raster3d *r, const Sm_Program *program, const Sm_Env *env, const uint32_t *regs,
                                  const Gpu_Memory *mem, Wgsl_Program_Desc *desc, Compute_Image *images) {
  if (!program->uses_surfaces) return NULL;
  for (uint32_t pc = 0; pc < program->word_count; pc++) {
    const Sm_Insn *in = &program->insns[pc];
    if (in->op != SM_OP_SUST) continue;
    Sm_Surface_Store store;
    uint32_t handle, slot, offset;
    if (!sm_surface_store(in, &store)) return "a raw store to an image";
    if (!sm_surface_bound_handle(env, in, &handle)) {
      if (!wgsl_trace_handle(program, pc, &slot, &offset)) return "an image it picks as it runs";
      handle = cbuf_word(env, slot, offset);
    }
    if (desc->image_stores == WGSL_CS_MAX_IMAGE_STORES) return "too many stores to images";
    uint32_t k = 0;
    while (k < desc->image_count && images[k].handle != handle) k++;
    if (k == desc->image_count) {
      if (k == WGSL_CS_MAX_IMAGES) return "too many images";
      const char *why = compute_image_bind(r, regs, mem, handle, &store, images, k);
      if (why) return why;
      desc->image_format[k] = (uint8_t)images[k].gpu_format;
      desc->image_count++;
    }
    if (images[k].components & ~store.mask) return k_partial_store;
    desc->image_of[desc->image_stores++] = (uint8_t)k;
  }
  return NULL;
}

/* A dispatch stored to `image`: its targets, and the texture gathered of
 * them, are as new as each other. */
static void compute_image_stored(Raster3d *r, const Compute_Image *image) {
  r->tick++;
  for (uint32_t k = 0; k < image->layers; k++) {
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[image->slice[k]];
    s->last_used = s->written = s->bound = s->changed = r->tick;
    s->last_frame = r->texture_epoch;
    s->image_reduced = true;
  }
  for (uint32_t i = 0; i < RASTER_GPU_GATHERS; i++)
    if (r->gpu_gathers[i].id == image->id) r->gpu_gathers[i].gathered[0] = r->tick;
}

/* The dispatch on the GPU; false: it runs here. */
static bool compute_on_gpu(Raster3d *r, const Sm_Program *program, const Compute_Launch *launch, const Sm_Env *env,
                           const uint32_t *regs, const Gpu_Memory *mem, Compute_Profile *prof) {
  if (!r->gpu || r->no_gpu_compute || prof->gpu_failed || prof->cpu_runs < COMPUTE_PROFILE_RUNS) return false;
  const uint32_t threads = launch->block[0] * launch->block[1] * launch->block[2];
  if (threads > WGSL_CS_MAX_INVOCATIONS || launch->shared_bytes > WGSL_CS_MAX_SHARED_BYTES ||
      program_cpu_only_reason(program)) {
    log_info("[gpu] compute program %08x stays on the CPU: %s", program->hash,
             threads > WGSL_CS_MAX_INVOCATIONS        ? "too many threads per block"
             : launch->shared_bytes > WGSL_CS_MAX_SHARED_BYTES ? "too much shared memory"
                                                               : program_cpu_only_reason(program));
    if (program->uses_surfaces) compute_describe_images(r, program, launch, env, regs, mem);
    prof->gpu_failed = true;
    return false;
  }
  if (prof->reads_outside) {
    log_info("[gpu] compute program %08x stays on the CPU: it reads global memory outside its storage and uniform buffers",
             program->hash);
    prof->gpu_failed = true;
    return false;
  }
  if (!prof->stores_traced) compute_store_windows(program, prof);
  Compute_Window win[WGSL_CS_MAX_WINDOWS], uniform[WGSL_CS_MAX_UNIFORMS];
  uint32_t uniforms = 0;
  if (prof->reads_uniforms && !compute_uniforms(launch, mem, uniform, &uniforms)) return false;
  const uint32_t n = compute_windows(launch, mem, prof->used, win);
  if (prof->writes_outside) {
    /* Such a store is lost on the GPU: it runs here, unless what it uses is
     * a dispatch's output, whose old copy would spoil everything it writes. */
    const bool here = !compute_windows_on_gpu(win, n);
    if (!prof->outside_logged)
      log_info("[gpu] compute program %08x writes global memory outside its storage buffers: %s", program->hash,
               here ? "it stays on the CPU while no dispatch's output is in them" : "lost on the GPU, where its input is");
    prof->outside_logged = true;
    if (here) return false;
    log_limit(LOG_LIMIT_COMPUTE_STORES, "compute program %08x stores outside its storage buffers: lost", program->hash);
  }
  for (uint32_t k = 0; k < n; k++) stream_out_elsewhere(r, mem, win[k].base, win[k].bytes, false, "a compute program");
  /* Mirrors first: a window that cannot be mirrored keeps the CPU path.
   * Each mirror is bound once, as a whole (WebGPU refuses one buffer in
   * two writable bindings), however many windows lie in it. */
  uint32_t ids[WGSL_CS_MAX_WINDOWS], mirrors = 0;
  uint64_t mirror_va[WGSL_CS_MAX_WINDOWS];
  uint32_t mirror_bytes[WGSL_CS_MAX_WINDOWS];
  /* A later window may grow (replace) an earlier one's mirror: the ids
   * hold once a pass changed none. */
  uint64_t before = gpu_mirror_changes() + 1u;
  for (uint32_t pass = 0; before != gpu_mirror_changes(); pass++) {
    if (pass > 2u * n) return false; /* the windows keep replacing each other's mirrors */
    before = gpu_mirror_changes();
    mirrors = 0;
    for (uint32_t k = 0; k < n; k++) {
      uint32_t offset = 0;
      const uint32_t id = gpu_mirror_window(r->gpu, mem, win[k].base, win[k].bytes, r->submission, &offset);
      if (!id) {
        if (!prof->mirror_logged)
          log_info("[gpu] compute program %08x runs on the CPU: window %u (0x%llx, %u bytes) cannot be mirrored",
                   program->hash, k, (unsigned long long)win[k].base, win[k].bytes);
        prof->mirror_logged = true;
        return false;
      }
      uint32_t m = 0;
      while (m < mirrors && ids[m] != id) m++;
      if (m < mirrors) continue;
      ids[m] = id;
      mirror_va[m] = win[k].base - offset;
      mirror_bytes[m] = gpu_mirror_bytes(id);
      mirrors++;
    }
    for (uint32_t k = 0; mirrors > 1u && k < n; k++)
      for (uint32_t m = 0; m < mirrors; m++) gpu_mirror_sync(r->gpu, mem, ids[m], win[k].base, win[k].bytes, r->submission);
  }
  /* The program looks into the uniform buffers first: a mirror is whole pages,
   * and one next to a storage buffer would be read from the mirror, which
   * may lag behind. One that is storage too is read there, as it may be
   * written. */
  uint32_t kept = 0;
  for (uint32_t k = 0; k < uniforms; k++) {
    const uint64_t from = uniform[k].base, to = from + uniform[k].bytes;
    bool stored = false, mirrored = false;
    for (uint32_t i = 0; i < n; i++) stored = stored || (from < win[i].base + win[i].bytes && win[i].base < to);
    for (uint32_t m = 0; m < mirrors; m++) mirrored = mirrored || (from >= mirror_va[m] && to <= mirror_va[m] + mirror_bytes[m]);
    if (stored && !mirrored) return false; /* partly there: it runs here */
    if (!stored) uniform[kept++] = uniform[k];
  }
  uniforms = kept;
  static Wgsl_Program_Desc desc;
  wgsl_default_desc(program, &desc, WGSL_BASE_VARYINGS); /* compute: no varyings */
  desc.stage = SM_STAGE_COMPUTE;
  for (uint32_t i = 0; i < 3u; i++) desc.block[i] = (uint16_t)launch->block[i];
  desc.shared_bytes = launch->shared_bytes;
  desc.window_count = mirrors;
  desc.uniform_count = uniforms;
  desc.subgroups = (r->gpu_compression & GPU_DEVICE_SUBGROUPS) != 0;
  static Compute_Image images[WGSL_CS_MAX_IMAGES];
  const char *no_image = compute_images(r, program, env, regs, mem, &desc, images);
  if (no_image) { /* this dispatch: another may store to an image the GPU takes */
    if (!prof->images_logged) {
      log_info("[gpu] compute program %08x runs on the CPU: it has %s", program->hash, no_image);
      compute_describe_images(r, program, launch, env, regs, mem);
    }
    prof->images_logged = true;
    return false;
  }
  if (!prof->brx_ready) {
    wgsl_find_brx_tables(program, &prof->brx);
    prof->brx_ready = true;
  }
  if (prof->brx.count) wgsl_resolve_brx(program, &prof->brx, env->cbuf, env->cbuf_size, &desc);
  /* The data: texture parameters, the window table (each window as its
   * whole mirror, so the WGSL's offsets index the bound buffer), then the
   * constant buffers. */
  uint32_t *data = r->gpu_data;
  memset(data, 0, WGSL_DRAW_CONSTANT_WORDS * 4u);
  /* Textures: one binding per distinct handle, as a draw's. */
  static Gpu_Probe probe;
  probe.count = 0;
  (void)gpu_static_probe_append(program, env, false, false, &probe);
  wgsl_clear_bindings(&desc, program);
  desc.texture_count = 0;
  desc.hw_sample_mask = 0;
  desc.hw_cube_mask = 0;
  desc.cube_array_mask = 0;
  desc.stencil_mask = 0;
  desc.other_gamma_mask = 0;
  desc.planar_mask = 0;
  desc.folded_mask = 0;
  uint32_t handles[WGSL_MAX_TEXTURES], texture_id[WGSL_MAX_TEXTURES], sampler_state[WGSL_MAX_TEXTURES];
  for (uint32_t i = 0; i < probe.count; i++) {
    uint32_t b = 0;
    while (b < desc.texture_count && handles[b] != probe.handle[i]) b++;
    if (b == desc.texture_count) {
      if (b >= gpu_texture_limit(r)) {
        texture_bindings_over(r);
        continue;
      }
      sampler_state[b] = 0;
      if (!gpu_bind_texture(r, mem, regs, probe.handle[i], b, &desc, data, texture_id, sampler_state)) {
        /* No texture there (Pokemon Scarlet's particle programs leave slots
         * they do not use empty): the constant it reads unbound is what the
         * CPU gives too. One the CPU could sample: it does. */
        if (texture_handle_empty(regs, mem, probe.handle[i])) continue;
        return false;
      }
      handles[b] = probe.handle[i];
      desc.texture_count++;
    }
    desc.binding_of[probe.pc[i]] = (uint8_t)b;
  }
  if (desc.hw_cube_mask) gpu_settle_cubes(r, &probe, program, NULL, NULL, &desc);
  for (uint32_t k = 0; k < desc.image_count; k++)
    for (uint32_t b = 0; b < desc.texture_count; b++)
      if (texture_id[b] == images[k].id) { /* WebGPU has no texture both ways in one dispatch */
        if (!prof->images_logged) log_info("[gpu] compute program %08x runs on the CPU: it samples an image it stores to", program->hash);
        prof->images_logged = true;
        return false;
      }
  if (desc.texture_count && !prof->textures_logged) {
    prof->textures_logged = true;
    const uint64_t tic_pool = addr40(regs[REG_TEX_HEADER_POOL], regs[REG_TEX_HEADER_POOL + 1u]);
    for (uint32_t i = 0; i < probe.count; i++) {
      const uint32_t b = desc.binding_of[probe.pc[i]];
      if (b == WGSL_NO_BINDING) continue;
      uint32_t tic[8] = {0};
      (void)mem->read(mem->user, tic_pool + (uint64_t)(probe.handle[i] & TIC_INDEX_MASK) * TEX_HEADER_BYTES, tic, sizeof(tic));
      Tex_Header h;
      tex_header_parse(tic, &h);
      const Raster3d_Gpu_Surface *surf = gpu_image_target(r, &h, h.address);
      log_info("[gpu] compute program %08x (at %llx) on the GPU: %s at %u, binding %u: type %u %ux%ux%u fmt 0x%x levels %u "
               "@%llx layout %u%s%s id %u layers %u",
               program->hash, (unsigned long long)program->address, sm_op_name((Sm_Op)program->insns[probe.pc[i]].op), probe.pc[i],
               b, h.type, h.width, h.height, h.depth, h.format, h.levels,
               (unsigned long long)h.address, h.layout,
               (desc.hw_sample_mask >> b) & 1u ? " (sampler)" : "", surf ? " SURFACE" : "", texture_id[b],
               gpu_texture_layers_of(r, surf, texture_id[b]));
    }
  }
  const uint32_t shader = gpu_shader_for(r, program, &desc);
  if (shader == GPU_SHADER_FAILED) {
    log_info("[gpu] compute program %08x stays on the CPU: its WGSL does not translate", program->hash);
    prof->gpu_failed = true;
    return false;
  }
  for (uint32_t m = 0; m < mirrors; m++) {
    uint32_t *w = data + WGSL_CS_WINDOWS + WGSL_CS_WINDOW_WORDS * m;
    w[0] = (uint32_t)mirror_va[m];
    w[1] = (uint32_t)(mirror_va[m] >> 32);
    w[2] = mirror_bytes[m];
  }
  uint32_t words = WGSL_DRAW_CONSTANTS_FOR(desc.texture_count);
  for (uint32_t s = 0; s < SM_CBUF_SLOTS; s++) {
    if (!env->cbuf[s] || !env->cbuf_size[s]) continue;
    const uint32_t count = cbuf_words_read(program, env, s);
    if (!count) continue;
    memcpy(data + words, env->cbuf[s], (size_t)count * 4u);
    data[WGSL_DRAW_CBUF_TABLE + 2u * s] = words;
    data[WGSL_DRAW_CBUF_TABLE + 2u * s + 1u] = count;
    words += count;
  }
  for (uint32_t k = 0; k < uniforms; k++) {
    uint32_t *w = data + WGSL_CS_UNIFORMS + WGSL_CS_WINDOW_WORDS * k;
    const uint32_t count = (uniform[k].bytes + 3u) / 4u;
    const uint32_t got = read_prefix(mem, uniform[k].base, (uint8_t *)(data + words), uniform[k].bytes);
    if (!got) continue;
    memset((uint8_t *)(data + words) + got, 0, (size_t)count * 4u - got); /* the rest reads 0, as here */
    w[0] = (uint32_t)uniform[k].base;
    w[1] = (uint32_t)(uniform[k].base >> 32);
    w[2] = uniform[k].bytes;
    w[3] = words;
    words += count;
  }
  if (words & 1u) data[words++] = 0;
  const uint32_t textures = desc.texture_count;
  uint32_t samplers = 0;
  for (uint32_t i = 0; i < textures; i++) samplers += (desc.hw_sample_mask >> i) & 1u;
  const uint32_t binding_count = 1u + mirrors + textures + samplers + desc.image_count;
  uint32_t slices = 0;
  for (uint32_t k = 0; k < desc.image_count; k++) slices += images[k].layers > 1u ? images[k].layers : 0u;
  const uint32_t bytes = (uint32_t)sizeof(Gpu_Rec_Compute) + (uint32_t)sizeof(Gpu_Rec_Binding) * binding_count +
                         (words + slices) * 4u;
  uint8_t *p = gpu_stream_begin(r->gpu, GPU_REC_COMPUTE, bytes);
  const Gpu_Rec_Compute c = {shader, {launch->grid[0], launch->grid[1], launch->grid[2]}, binding_count};
  memcpy(p, &c, sizeof(c));
  p += sizeof(c);
  const Gpu_Rec_Binding db = {GPU_BIND_DATA, WGSL_DATA_BINDING, words * 4u, 0};
  memcpy(p, &db, sizeof(db));
  p += sizeof(db);
  memcpy(p, data, (size_t)words * 4u);
  p += (size_t)words * 4u;
  for (uint32_t m = 0; m < mirrors; m++) {
    const Gpu_Rec_Binding wb = {GPU_BIND_BUFFER, WGSL_CS_WINDOW_BINDING_BASE + m, 0, ids[m]};
    memcpy(p, &wb, sizeof(wb));
    p += sizeof(wb);
  }
  for (uint32_t i = 0; i < textures; i++) {
    const bool hw = (desc.hw_sample_mask >> i) & 1u;
    const Gpu_Rec_Binding tb = {GPU_BIND_TEXTURE, WGSL_TEXTURE_BINDING(i), gpu_texture_flags(&desc, i), texture_id[i]};
    memcpy(p, &tb, sizeof(tb));
    p += sizeof(tb);
    if (!hw) continue;
    const Gpu_Rec_Binding sb = {GPU_BIND_SAMPLER, WGSL_SAMPLER_BINDING_BASE + i, 0, sampler_state[i]};
    memcpy(p, &sb, sizeof(sb));
    p += sizeof(sb);
  }
  for (uint32_t k = 0; k < desc.image_count; k++) {
    const uint32_t ids_bytes = images[k].layers > 1u ? images[k].layers * 4u : 0u;
    const Gpu_Rec_Binding ib = {GPU_BIND_STORE, WGSL_CS_IMAGE_BINDING_BASE + k, ids_bytes, images[k].id};
    memcpy(p, &ib, sizeof(ib));
    p += sizeof(ib);
    for (uint32_t s = 0; s * 4u < ids_bytes; s++, p += 4u) memcpy(p, &r->gpu_surfaces[images[k].slice[s]].id, 4u);
  }
  gpu_stream_end(r->gpu);
  for (uint32_t k = 0; k < desc.image_count; k++) compute_image_stored(r, &images[k]);
  for (uint32_t k = 0; k < n; k++)
    if ((prof->written >> win[k].slot) & 1u) gpu_mirror_take(mem, ids, mirrors, win[k].base, win[k].bytes, program->hash);
  r->gpu_stats.gpu_dispatches++;
  return true;
}

/* A program run on the CPU samples guest memory, where GPU drawing never
 * lands: the render targets its last run sampled are read back first
 * (raster3d_gpu_read_back: only those drawn since), and textures over
 * them re-checked. Tears of the Kingdom's splash particles run on the CPU
 * and collide with a Z16 heightfield drawn on the GPU every frame. */
static void compute_read_back_targets(Raster3d *r, const Gpu_Memory *mem, const Compute_Profile *prof) {
  for (uint32_t i = 0; i < prof->target_count; i++) compute_read_back(r, mem, prof->target[i], prof->target_bytes[i]);
}

/* After a CPU run: which of the textures it sampled are GPU render targets. */
static void compute_note_targets(const Raster3d *r, const Tex_Resolver *resolver, Compute_Profile *prof) {
  for (uint32_t i = 0; i < resolver->count && prof->target_count < COMPUTE_TARGETS_HELD; i++) {
    const Raster3d_Texture *t = resolver->texture[i];
    if (!t) continue;
    bool known = false;
    for (uint32_t k = 0; k < prof->target_count; k++) known = known || prof->target[k] == t->address;
    if (known) continue;
    for (uint32_t k = 0; k < r->gpu_surface_end; k++) {
      const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[k];
      if (!s->in_use || s->address != t->address) continue;
      prof->target[prof->target_count] = t->address;
      prof->target_bytes[prof->target_count] = t->raw_bytes; /* what it samples: every target over it reads back */
      prof->target_count++;
      break;
    }
  }
}

/* After a dispatch ran here: which windows it wrote (the profile), and
 * the mirrors learn the guest copy changed. */
static void compute_cpu_wrote(const Compute_Launch *launch, const Gpu_Memory *mem, const Sm_Program *program, Compute_Profile *prof) {
  Compute_Window win[WGSL_CS_MAX_WINDOWS];
  const uint32_t n = compute_windows(launch, mem, prof->used, win);
  for (uint32_t i = 0; i < g_compute_writes.count; i++) {
    const uint64_t lo = g_compute_writes.lo[i], hi = g_compute_writes.hi[i];
    gpu_mirror_cpu_wrote(lo, hi - lo);
    for (uint32_t k = 0; k < n; k++)
      if (lo < win[k].base + win[k].bytes && hi > win[k].base) prof->written |= 1u << win[k].slot;
  }
  if (!g_compute_writes.count && prof->cpu_runs < COMPUTE_PROFILE_RUNS && program_writes_memory(program)) {
    /* Nothing written: the next runs may show more. Not where a dispatch on
     * the GPU wrote what it reads, whose old copy it saw: they would be the same. */
    if (!compute_windows_on_gpu(win, n) && ++prof->idle_runs < COMPUTE_PROFILE_IDLE_RUNS) return;
  }
  prof->cpu_runs++;
}

/* ---- compute memo -------------------------------------------------------
 * A CPU dispatch whose program reads only its constant buffers and
 * statically bound textures (no global loads, clocks or bindless
 * handles) computes the same output from the same inputs. Engines re-run
 * some every frame unchanged - Unity bakes its colour-grading LUT that
 * way (32^3 threads through the shader interpreter, every frame). The
 * memo keys a dispatch on the program, the launch, every constant buffer
 * it reads, the contents of the textures it samples and the headers of the
 * images it stores to, and remembers the ranges it wrote with their
 * contents' hash: the same key with those ranges unchanged skips the
 * dispatch. */
#define COMPUTE_MEMOS 16u
#define COMPUTE_MEMO_POSITIONS 16u
#define COMPUTE_MEMO_CBUF_BYTES 0x10000u /* a constant buffer at most (indirect reads: the whole of it) */
#define SR_CLOCK_FIRST 0x50u /* SR_CLOCKLO .. SR_GLOBALTIMERHI */
#define SR_CLOCK_LAST 0x53u
typedef struct Compute_Memo {
  uint64_t program_address, key, out_hash, last_used;
  uint64_t lo[COMPUTE_WRITE_RANGES], hi[COMPUTE_WRITE_RANGES];
  uint32_t ranges;
  uint32_t handles[RESOLVED_TEXTURES]; /* the texture handles the dispatch sampled */
  uint32_t handle_count;
  uint32_t image[COMPUTE_IMAGES], images; /* the handles of those it stored to */
  uint32_t ran;                           /* the renderer's tick when it last ran, or was skipped */
  /* Where those handles' header indices sit in the constant buffers: a
   * later dispatch's handles are rebuilt from the same words. */
  uint8_t pos_slot[COMPUTE_MEMO_POSITIONS], pos_handle[COMPUTE_MEMO_POSITIONS];
  uint16_t pos_word[COMPUTE_MEMO_POSITIONS];
  uint32_t positions;
  bool valid;
} Compute_Memo;
static Compute_Memo g_compute_memo[COMPUTE_MEMOS];
static uint64_t g_compute_memo_tick;
static int g_memo_verify = -1; /* VOLAND_COMPUTE_MEMO_VERIFY: run hits anyway and compare (diagnostics) */

static bool compute_memoizable(const Sm_Program *p) {
  if (p->unknown_ops) return false;
  for (uint32_t pc = 0; pc < p->word_count; pc++) {
    const Sm_Insn *in = &p->insns[pc];
    if (in->op == SM_OP_LDG || in->op == SM_OP_LD || sm_is_global_atomic(in->op)) return false;
    if (in->op == SM_OP_SULD || in->op == SM_OP_SUATOM || in->op == SM_OP_SURED) return false; /* the key does not hash the images it reads */
    if (in->op == SM_OP_S2R || in->op == SM_OP_CS2R) {
      const uint32_t id = (uint32_t)(in->raw >> 20) & 0xffu;
      if (id >= SR_CLOCK_FIRST && id <= SR_CLOCK_LAST) return false;
    }
  }
  return true;
}

/* The inputs' hash: the program, the launch, every constant buffer the
 * program can read, and the textures behind `handles`. Texture handles
 * come from constants and constant buffers only (no global loads), so
 * equal buffers mean the dispatch samples those same handles again.
 * False when a texture cannot be resolved. */
/* With `record`, finds where m->handles' header indices sit in the
 * constant buffers (m->pos_*); otherwise rebuilds the current handles
 * from those words. Either way the key then counts each such word as
 * "texture i" and each texture by its contents. */
static bool compute_memo_key(Draw_Context *ctx, const Sm_Program *p, const Compute_Launch *launch, const Sm_Env *env,
                             Compute_Memo *m, bool record, uint64_t *out) {
  uint32_t handles[RESOLVED_TEXTURES];
  memcpy(handles, m->handles, sizeof(uint32_t) * m->handle_count);
  if (record) m->positions = 0;
  for (uint32_t k = 0; !record && k < m->positions; k++) {
    const uint32_t slot = m->pos_slot[k], at = 4u * m->pos_word[k];
    uint32_t word = 0;
    if (!env->cbuf[slot] || at + 4u > env->cbuf_size[slot]) return false;
    memcpy(&word, env->cbuf[slot] + at, sizeof(word));
    handles[m->pos_handle[k]] = (m->handles[m->pos_handle[k]] & ~TIC_INDEX_MASK) | (word & TIC_INDEX_MASK);
  }
  Content_Hash h;
  content_hash_begin(&h, p->byte_size);
  content_hash_update(&h, (const uint8_t *)&p->hash, sizeof(p->hash));
  const uint32_t shape[9] = {launch->grid[0], launch->grid[1], launch->grid[2], launch->block[0], launch->block[1],
                             launch->block[2], launch->shared_bytes, launch->local_bytes, env->texture_cbuf_slot};
  content_hash_update(&h, (const uint8_t *)shape, sizeof(shape));
  /* The constant bytes the program can read (cbuf_extent), its bound
   * textures' and images' handles too (handle_extent). Engines sample
   * a fresh copy of the same texture each frame (another handle, another
   * address), so handle words count by position and textures by content. */
  static uint32_t words[COMPUTE_MEMO_CBUF_BYTES / 4u];
  for (uint32_t slot = 0; slot < SM_CBUF_SLOTS; slot++) {
    uint32_t bytes = p->cbuf_extent[slot];
    if (slot == env->texture_cbuf_slot && bytes < p->handle_extent) bytes = p->handle_extent;
    if (!bytes || !env->cbuf[slot]) continue;
    if (bytes > env->cbuf_size[slot]) bytes = env->cbuf_size[slot];
    if (bytes > sizeof(words)) bytes = sizeof(words);
    memcpy(words, env->cbuf[slot], bytes);
    if (record) {
      for (uint32_t w = 0; w < bytes / 4u; w++)
        for (uint32_t i = 0; i < m->handle_count; i++)
          if (words[w] && (words[w] == handles[i] || words[w] == (handles[i] & TIC_INDEX_MASK))) {
            if (m->positions >= COMPUTE_MEMO_POSITIONS) return false;
            m->pos_slot[m->positions] = (uint8_t)slot;
            m->pos_word[m->positions] = (uint16_t)w;
            m->pos_handle[m->positions] = (uint8_t)i;
            m->positions++;
            break;
          }
    }
    for (uint32_t k = 0; k < m->positions; k++)
      if (m->pos_slot[k] == slot && 4u * m->pos_word[k] + 4u <= bytes) words[m->pos_word[k]] = m->pos_handle[k] + 1u;
    content_hash_update(&h, (const uint8_t *)&slot, sizeof(slot));
    content_hash_update(&h, (const uint8_t *)words, bytes);
  }
  for (uint32_t i = 0; i < m->handle_count; i++) {
    Raster3d_Texture *t = NULL;
    Tex_Sampler sampler;
    if (!resolve_texture(&ctx->resolver, handles[i], &t, &sampler) || !t) return false;
    const Tex_Header *th = &t->image.header;
    const uint32_t shape_t[6] = {th->format, th->width, th->height, th->depth, th->levels, (uint32_t)th->type};
    content_hash_update(&h, (const uint8_t *)shape_t, sizeof(shape_t));
    content_hash_update(&h, (const uint8_t *)&t->raw_hash, sizeof(t->raw_hash));
    content_hash_update(&h, (const uint8_t *)&sampler, sizeof(sampler));
  }
  /* A handle may name another image by now. */
  const uint64_t pool = addr40(ctx->regs[REG_TEX_HEADER_POOL], ctx->regs[REG_TEX_HEADER_POOL + 1u]);
  for (uint32_t i = 0; i < m->images; i++) {
    uint8_t header[TEX_HEADER_BYTES];
    if (!ctx->mem->read(ctx->mem->user, pool + (uint64_t)m->image[i] * TEX_HEADER_BYTES, header, sizeof(header))) return false;
    content_hash_update(&h, header, sizeof(header));
  }
  *out = content_hash_end(&h);
  return true;
}

static bool compute_ranges_hash(const Gpu_Memory *mem, const uint64_t *lo, const uint64_t *hi, uint32_t n, uint64_t *out) {
  uint64_t acc = 0x9E3779B97F4A7C15ull;
  for (uint32_t i = 0; i < n; i++) {
    uint64_t one = 0;
    if (!guest_hash(mem, lo[i], hi[i] - lo[i], &one)) return false;
    acc = (acc ^ one) * 0x100000001B3ull;
  }
  *out = acc;
  return true;
}

/* After a dispatch ran: what it read and what it wrote. */
static void compute_memo_store(Draw_Context *ctx, uint64_t program_address, const Sm_Program *p,
                               const Compute_Launch *launch, const Sm_Env *env, const Gpu_Memory *mem) {
  static Compute_Memo fresh;
  memset(&fresh, 0, sizeof(fresh));
  Compute_Memo *m = &fresh;
  const Tex_Resolver *res = &ctx->resolver;
  if (res->count >= RESOLVED_TEXTURES) return; /* the resolver may have stopped recording handles */
  if (!g_compute_writes.count || g_compute_writes.count > COMPUTE_WRITE_RANGES) return;
  if (g_cpu_compute_images > COMPUTE_IMAGES) return;
  m->handle_count = res->count;
  memcpy(m->handles, res->handle, sizeof(uint32_t) * res->count);
  m->images = g_cpu_compute_images;
  memcpy(m->image, g_cpu_compute_image, sizeof(uint32_t) * m->images);
  m->ran = ctx->r->tick;
  if (!compute_memo_key(ctx, p, launch, env, m, true, &m->key)) return;
  m->ranges = g_compute_writes.count;
  memcpy(m->lo, g_compute_writes.lo, sizeof(uint64_t) * m->ranges);
  memcpy(m->hi, g_compute_writes.hi, sizeof(uint64_t) * m->ranges);
  if (!compute_ranges_hash(mem, m->lo, m->hi, m->ranges, &m->out_hash)) return;
  m->program_address = program_address;
  m->last_used = ++g_compute_memo_tick;
  m->valid = true;
  /* Same program and inputs: refresh that entry; else the least recently used. */
  Compute_Memo *slot = NULL;
  for (uint32_t i = 0; i < COMPUTE_MEMOS && !slot; i++)
    if (g_compute_memo[i].valid && g_compute_memo[i].program_address == program_address && g_compute_memo[i].key == m->key)
      slot = &g_compute_memo[i];
  for (uint32_t i = 0; i < COMPUTE_MEMOS && !slot; i++)
    if (!g_compute_memo[i].valid) slot = &g_compute_memo[i];
  if (!slot) {
    slot = &g_compute_memo[0];
    for (uint32_t i = 1; i < COMPUTE_MEMOS; i++)
      if (g_compute_memo[i].last_used < slot->last_used) slot = &g_compute_memo[i];
  }
  *slot = *m;
}

/* Whether this dispatch would only rewrite what is already there. */
static bool compute_memo_hit(Draw_Context *ctx, Compute_Memo *m, const Sm_Program *p, const Compute_Launch *launch,
                             const Sm_Env *env, const Gpu_Memory *mem) {
  uint64_t key = 0, now = 0;
  if (!compute_memo_key(ctx, p, launch, env, m, false, &key) || key != m->key) return false;
  if (!compute_ranges_hash(mem, m->lo, m->hi, m->ranges, &now) || now != m->out_hash) return false;
  /* An image it stores to that a dispatch on the GPU has stored to since: it
   * runs, and what is only there is read back first (compute_memo_show would
   * send whole rows of guest memory over it). */
  const Raster3d *r = ctx->r;
  for (uint32_t k = 0; r->gpu && k < r->gpu_surface_end; k++) {
    const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[k];
    if (!s->in_use || !s->image_reduced || s->read_back == s->written || (int32_t)(s->bound - m->ran) <= 0) continue;
    for (uint32_t i = 0; i < m->ranges; i++)
      if (s->address < m->hi[i] && m->lo[i] < s->address + s->guest_bytes) return false;
  }
  m->last_used = ++g_compute_memo_tick;
  return true;
}

/* GPU mode, a dispatch skipped for its memo: guest memory still holds its
 * output, but what the GPU drew or wrote over that since does not show
 * there. As after a run, the GPU takes those bytes from guest memory again. */
static void compute_memo_show(Raster3d *r, Compute_Memo *m, const Gpu_Memory *mem) {
  for (uint32_t i = 0; i < m->ranges; i++) {
    uint32_t writer;
    bool over = gpu_mirror_owned(m->lo[i], m->hi[i] - m->lo[i], &writer);
    for (uint32_t k = 0; k < r->gpu_surface_end && !over; k++) {
      const Raster3d_Gpu_Surface *s = &r->gpu_surfaces[k];
      over = s->in_use && s->address < m->hi[i] && m->lo[i] < s->address + s->guest_bytes && (int32_t)(s->bound - m->ran) > 0;
    }
    if (over) raster3d_sync_range(r, mem, m->lo[i], m->hi[i] - m->lo[i], true);
  }
  m->ran = r->tick;
}

void raster3d_compute(Raster3d *r, const Compute_Launch *launch, const uint32_t *cregs, const Gpu_Memory *mem) {
  if (!r->ready) return;
  static uint32_t regs[COMPUTE_REGS];
  static Draw_Context ctx;
  static Sm_Thread groups[COMPUTE_GROUPS];
  static Sm_Group_State states[COMPUTE_GROUPS];
  static uint8_t shared[COMPUTE_MAX_SHARED_BYTES];
  memset(regs, 0, sizeof(regs));
  regs[REG_TEX_HEADER_POOL] = cregs[COMPUTE_METHOD_TEX_HEADER_POOL];
  regs[REG_TEX_HEADER_POOL + 1u] = cregs[COMPUTE_METHOD_TEX_HEADER_POOL + 1u];
  regs[REG_SAMPLER_POOL] = cregs[COMPUTE_METHOD_TEX_SAMPLER_POOL];
  regs[REG_SAMPLER_POOL + 1u] = cregs[COMPUTE_METHOD_TEX_SAMPLER_POOL + 1u];
  regs[REG_BINDLESS_TEXTURE] = cregs[COMPUTE_METHOD_BINDLESS_TEXTURE];
  const uint64_t address = addr40(cregs[COMPUTE_METHOD_PROGRAM_REGION], cregs[COMPUTE_METHOD_PROGRAM_REGION + 1u]) +
                           launch->program_offset;
  const Sm_Program *program = compute_program_get(r, address, mem);
  if (!program) {
    r->stats.compute_faults++;
    return;
  }
  ctx.r = r;
  ctx.regs = regs;
  ctx.mem = mem;
  ctx.resolver.ctx = &ctx;
  ctx.resolver.count = 0;
  static Raster3d_Bindings bindings;
  memset(&bindings, 0, sizeof(bindings));
  for (uint32_t i = 0; i < COMPUTE_CBUFS && i < SM_CBUF_SLOTS; i++) {
    if (!((launch->cbuf_valid >> i) & 1u)) continue;
    bindings.address[0][i] = launch->cbuf_address[i];
    bindings.size[0][i] = launch->cbuf_size[i];
  }
  env_setup(&ctx, 0, program, &bindings, 0);
  Sm_Env *env = &ctx.env[0];
  env->global_write = compute_global_write;
  env->shared = shared;
  env->shared_bytes = launch->shared_bytes < sizeof(shared) ? launch->shared_bytes : (uint32_t)sizeof(shared);
  surfaces_begin();
  g_compute_writes.gap = COMPUTE_WRITE_FINE_GAP;
  g_cpu_compute_images = 0;
  /* Software surfaces the program may read: in guest memory first. */
  if (!r->gpu)
    for (uint32_t i = 0; i < RASTER_SURFACES; i++) surface_write_back(r, &r->surfaces[i], mem);
  const uint32_t threads = launch->block[0] * launch->block[1] * launch->block[2];
  const uint32_t group_count = (threads + SM_LANES - 1u) / SM_LANES;
  const uint32_t blocks = launch->grid[0] * launch->grid[1] * launch->grid[2];
  if (r->compute_capture) r->compute_capture(r->compute_capture_user, launch, address, env, addr40(regs[REG_TEX_HEADER_POOL], regs[REG_TEX_HEADER_POOL + 1u]),
                         addr40(regs[REG_SAMPLER_POOL], regs[REG_SAMPLER_POOL + 1u]), mem, false);
  Compute_Profile *prof = compute_profile(program);
  if (compute_on_gpu(r, program, launch, env, regs, mem, prof)) {
    r->stats.compute_threads += (uint64_t)threads * blocks;
    r->stats.compute_dispatches++;
    return;
  }
  /* Before the memo, whose key hashes the textures it samples. */
  if (r->gpu) compute_read_back_targets(r, mem, prof);
  /* The memo (compute_memo): a dispatch that would rewrite what it wrote last time is skipped. */
  Compute_Memo *verify = NULL;
  if (!r->no_compute_memo && compute_memoizable(program)) {
    if (g_memo_verify < 0) g_memo_verify = getenv("VOLAND_COMPUTE_MEMO_VERIFY") ? 1 : 0;
    for (uint32_t i = 0; i < COMPUTE_MEMOS; i++) {
      Compute_Memo *memo = &g_compute_memo[i];
      if (!memo->valid || memo->program_address != address) continue;
      if (compute_memo_hit(&ctx, memo, program, launch, env, mem)) {
        r->stats.compute_memo_hits++;
        if (r->gpu) compute_memo_show(r, memo, mem);
        if (!g_memo_verify) {
          r->stats.compute_dispatches++;
          return;
        }
        verify = memo; /* diagnostics: run it anyway, then compare */
        break;
      }
    }
  }
  ctx.resolver.count = 0; /* from here it records what the dispatch itself samples */
  Compute_Window read_windows[WGSL_CS_MAX_WINDOWS];
  if (r->gpu && g_vpool_out_count) {
    const uint32_t windows = compute_windows(launch, mem, prof->used, read_windows);
    for (uint32_t k = 0; k < windows; k++)
      stream_out_elsewhere(r, mem, read_windows[k].base, read_windows[k].bytes, false, "a compute program on the CPU");
  }
  const bool profiling = r->gpu && prof->cpu_runs < COMPUTE_PROFILE_RUNS;
  if (profiling) {
    static Compute_Window read_uniforms[WGSL_CS_MAX_UNIFORMS];
    g_read_window_count = compute_windows(launch, mem, COMPUTE_SSBOS_ALL, read_windows);
    (void)compute_uniforms(launch, mem, read_uniforms, &g_read_uniform_count);
    g_read_uniforms = read_uniforms;
    atomic_store(&g_read_outside, false);
    atomic_store(&g_read_uniform, false);
    atomic_store(&g_write_outside, false);
    atomic_store(&g_windows_used, 0u);
    g_read_windows = read_windows;
  }
  Compute_Job job = {program, launch, env, &r->workers, threads, group_count, blocks, 0};
  bool faulted = false;
  g_cpu_compute_hash = program->hash;
  g_cpu_compute_loads = r->gpu && program->loads_surfaces;
  g_cpu_compute_stores = r->gpu && program->uses_surfaces;
  if (r->workers.count > 1u && blocks > 1u && group_count <= COMPUTE_WORKER_GROUPS && compute_blocks_shared(r, program)) {
    for (uint32_t i = 0; i < WORKERS_MAX; i++) g_compute_workers[i].used = false;
    workers_run(&r->workers, blocks < r->workers.count ? blocks : r->workers.count, compute_task, &job);
    for (uint32_t i = 0; i < WORKERS_MAX; i++) {
      const Compute_Worker *w = &g_compute_workers[i];
      if (!w->used) continue;
      faulted = faulted || w->faulted;
      for (uint32_t k = 0; k < w->writes.count; k++) compute_note_write(w->writes.lo[k], w->writes.hi[k]);
    }
  } else if (blocks == 1u && group_count > 1u && r->workers.count > 1u && !program_keeps_groups_serial(program)) {
    faulted = !compute_block_split(&job, env, groups, states);
  } else {
    for (uint32_t b = 0; b < blocks && !faulted; b++) faulted = !compute_block(&job, env, b, groups, states);
  }
  g_cpu_compute_hash = 0;
  g_cpu_compute_loads = g_cpu_compute_stores = false;
  if (r->gpu) compute_note_targets(r, &ctx.resolver, prof);
  if (profiling) {
    g_read_windows = NULL;
    if (atomic_load(&g_read_outside)) prof->reads_outside = true;
    if (atomic_load(&g_read_uniform)) prof->reads_uniforms = true;
    if (atomic_load(&g_write_outside)) prof->writes_outside = true;
    prof->used |= atomic_load(&g_windows_used);
  }
  if (r->compute_capture) r->compute_capture(r->compute_capture_user, launch, address, env, addr40(regs[REG_TEX_HEADER_POOL], regs[REG_TEX_HEADER_POOL + 1u]),
                         addr40(regs[REG_SAMPLER_POOL], regs[REG_SAMPLER_POOL + 1u]), mem, true);
  r->stats.compute_threads += (uint64_t)threads * blocks;
  r->stats.compute_dispatches++;
  if (faulted) r->stats.compute_faults++;
  if (r->trace_compute && r->stats.compute_dispatches <= 60u)
    log_warn("[gpu] compute @%llx (%u words): grid %ux%ux%u block %ux%ux%u shared %u, %u write range(s), first 0x%llx+0x%llx",
             (unsigned long long)address, program->word_count, launch->grid[0], launch->grid[1], launch->grid[2],
             launch->block[0], launch->block[1], launch->block[2], launch->shared_bytes, g_compute_writes.count,
             (unsigned long long)(g_compute_writes.count ? g_compute_writes.lo[0] : 0),
             (unsigned long long)(g_compute_writes.count ? g_compute_writes.hi[0] - g_compute_writes.lo[0] : 0));
  if (verify) {
    uint64_t now = 0;
    const bool same = compute_ranges_hash(mem, verify->lo, verify->hi, verify->ranges, &now) && now == verify->out_hash &&
                      g_compute_writes.count == verify->ranges;
    if (!same) log_warn("[gpu] compute memo @%llx: the dispatch wrote something else than its memo", (unsigned long long)address);
  } else if (!faulted && !r->no_compute_memo && compute_memoizable(program)) {
    compute_memo_store(&ctx, address, program, launch, env, mem);
  }
  if (r->gpu) compute_cpu_wrote(launch, mem, program, prof);
  for (uint32_t i = 0; i < g_compute_writes.count; i++) {
    compute_output_note(g_compute_writes.lo[i], g_compute_writes.hi[i]);
    if (r->gpu) vpool_compare_again(g_compute_writes.lo[i], g_compute_writes.hi[i] - g_compute_writes.lo[i]);
    raster3d_sync_range(r, mem, g_compute_writes.lo[i], g_compute_writes.hi[i] - g_compute_writes.lo[i], true);
  }
}

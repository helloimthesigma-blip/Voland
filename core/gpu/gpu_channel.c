/**
 * GPU channel: GPFIFO / pushbuffer decode, host methods, and the Maxwell
 * DMA copy engine. See gpu_channel.h.
 */
#include "gpu/gpu_channel.h"

#include "common/log.h"
#include "gpu/block_linear.h"
#include "gpu/page_kind.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* GP entry. */
#define GP_VA_MASK 0xFFFFFFFFFCull
#define GP_LENGTH_SHIFT 42u
#define GP_LENGTH_MASK 0x1FFFFFu

/* Method header. */
#define MH_METHOD(w) ((w) & 0x1FFFu)
#define MH_SUBCHANNEL(w) (((w) >> 13) & 7u)
#define MH_COUNT(w) (((w) >> 16) & 0x1FFFu)
#define MH_OP(w) ((w) >> 29)
#define OP_INCREMENTING 1u
#define OP_NON_INCREMENTING 3u
#define OP_IMMEDIATE 4u
#define OP_INCREMENT_ONCE 5u
#define OP_END_PB_SEGMENT 7u /* control entry: the rest of the segment is not decoded */
/* The older header forms, still accepted next to the new ones: secondary
 * opcode 0 (with tertiary 0 and a nonzero count; 0x00000000 is the NOP) is
 * an incrementing header, 2 a non-incrementing one, both with an 11-bit
 * count at 28:18 and the method's word address at 12:2. */
#define OP_OLD_NON_INCREMENTING 2u
#define MH_OLD_COUNT(w) (((w) >> 18) & 0x7FFu)
#define MH_OLD_METHOD(w) (((w) >> 2) & 0x7FFu)
#define MH_TERT_OP(w) (((w) >> 16) & 3u)

/* Host methods (word addresses). */
#define HOST_METHODS 0x40u
#define HOST_BIND 0x00u
#define HOST_SEMAPHORE_HI 0x04u
#define HOST_SEMAPHORE_LO 0x05u
#define HOST_SEMAPHORE_PAYLOAD 0x06u
#define HOST_SEMAPHORE_EXECUTE 0x07u
#define HOST_SYNCPOINT_OP 0x1Du
#define SEMAPHORE_OP_MASK 7u
#define SEMAPHORE_OP_RELEASE 2u
#define SEMAPHORE_RELEASE_4BYTE (1u << 24)
#define SYNCPOINT_OP_INCREMENT 1u
#define SYNCPOINT_ID(d) (((d) >> 8) & 0xFFFu)
#define CLASS_MASK 0xFFFFu

/* B0B5 registers (byte offset / 4). */
#define DMA_SEMAPHORE_A (0x240u / 4u)
#define DMA_SEMAPHORE_B (0x244u / 4u)
#define DMA_SEMAPHORE_PAYLOAD (0x248u / 4u)
#define DMA_LAUNCH (0x300u / 4u)
#define DMA_OFFSET_IN_UPPER (0x400u / 4u)
#define DMA_OFFSET_IN_LOWER (0x404u / 4u)
#define DMA_OFFSET_OUT_UPPER (0x408u / 4u)
#define DMA_OFFSET_OUT_LOWER (0x40Cu / 4u)
#define DMA_PITCH_IN (0x410u / 4u)
#define DMA_PITCH_OUT (0x414u / 4u)
#define DMA_LINE_LENGTH_IN (0x418u / 4u)
#define DMA_LINE_COUNT (0x41Cu / 4u)
#define DMA_REMAP_CONST_A (0x700u / 4u)
#define DMA_REMAP_CONST_B (0x704u / 4u)
#define DMA_REMAP_COMPONENTS (0x708u / 4u)
#define DMA_DST_BLOCK_SIZE (0x70Cu / 4u)
#define DMA_DST_WIDTH (0x710u / 4u)
#define DMA_DST_HEIGHT (0x714u / 4u)
#define DMA_DST_LAYER (0x71Cu / 4u)
#define DMA_DST_ORIGIN (0x720u / 4u)
#define DMA_SRC_BLOCK_SIZE (0x728u / 4u)
#define DMA_SRC_WIDTH (0x72Cu / 4u)
#define DMA_SRC_HEIGHT (0x730u / 4u)
#define DMA_SRC_LAYER (0x738u / 4u)
#define DMA_SRC_ORIGIN (0x73Cu / 4u)

/* B197 (word addresses; NVIDIA clb197.h byte offsets / 4). */
#define M3D_LOAD_MME_INSTRUCTION_RAM_POINTER 0x45u
#define M3D_LOAD_MME_INSTRUCTION_RAM 0x46u
#define M3D_LOAD_MME_START_ADDRESS_RAM_POINTER 0x47u
#define M3D_LOAD_MME_START_ADDRESS_RAM 0x48u
/* What the shadow RAM does with a method (macros use it to change state and
 * put it back): keep its value, leave the shadow alone, or run the method
 * with the value kept, not its own. */
#define M3D_MME_SHADOW_RAM_CONTROL 0x49u
#define M3D_SHADOW_MODE_MASK 3u
#define M3D_SHADOW_PASSTHROUGH 2u /* below it: METHOD_TRACK, METHOD_TRACK_WITH_FILTER */
#define M3D_SHADOW_REPLAY 3u
#define M3D_CB_SELECTOR_SIZE 0x8E0u
#define M3D_CB_SELECTOR_ADDRESS_HI 0x8E1u
#define M3D_CB_SELECTOR_ADDRESS_LO 0x8E2u
#define M3D_CB_LOAD_OFFSET 0x8E3u
#define M3D_CB_LOAD_FIRST 0x8E4u
#define M3D_CB_LOAD_LAST 0x8F3u
#define M3D_MACRO_FIRST 0xE00u
/* SET_FALCON04: the GPU's firmware writes one of its internal registers
 * (its address the method's data, value and mask in scratch registers 1
 * and 2) and says so with a 1 in scratch register 0. NVN's macro polls for
 * that: 29 calls while Kirby starts. */
#define M3D_SET_FALCON04 0x8C4u
#define M3D_MME_SHADOW_SCRATCH0 0xD00u
#define M3D_FALCON_DONE 1u
#define M3D_SYNCPT_ACTION 0xB2u
#define M3D_REPORT_SEMAPHORE_A 0x6C0u
#define M3D_REPORT_SEMAPHORE_B 0x6C1u
#define M3D_REPORT_SEMAPHORE_C 0x6C2u
#define M3D_REPORT_SEMAPHORE_D 0x6C3u
#define I2M_LINE_LENGTH 0x0u   /* offsets from GPU_I2M_FIRST */
#define I2M_LINE_COUNT 0x1u
#define I2M_OFFSET_UPPER 0x2u
#define I2M_OFFSET 0x3u
#define I2M_PITCH 0x4u
#define I2M_BLOCK_SIZE 0x5u
#define I2M_WIDTH 0x6u
#define I2M_HEIGHT 0x7u
#define I2M_LAYER 0x9u
#define I2M_ORIGIN_X 0xAu
#define I2M_ORIGIN_Y 0xBu
#define I2M_LAUNCH 0xCu
#define I2M_DATA 0xDu
#define I2M_LAYOUT_PITCH 1u
#define M3D_VERTEX_ARRAY_START 0x35Du
#define M3D_DRAW_VERTEX_ARRAY 0x35Eu
#define M3D_DRAW_VERTEX_ARRAY_FIRST 0x485u       /* ..._BEGIN_END_INSTANCE_FIRST */
#define M3D_DRAW_VERTEX_ARRAY_SUBSEQUENT 0x486u
#define M3D_DRAW_INLINE_INDEX 0x57Au
#define M3D_DRAW_INLINE_INDEX2X16 0x57Cu
#define M3D_END 0x585u
#define M3D_BEGIN 0x586u
#define M3D_INDEX_BUFFER_E 0x5F6u
#define M3D_INDEX_BUFFER_F 0x5F7u
#define M3D_DRAW_INDEX_BUFFER 0x5F8u
#define M3D_DRAW_INDEX32_FIRST 0x5F9u             /* 32/16/8-bit FIRST, then SUBSEQUENT */
#define M3D_DRAW_INDEX8_SUBSEQUENT 0x5FEu
#define M3D_CLEAR_SURFACE 0x674u
#define M3D_RASTER_ENABLE 0xdfu                   /* 0: primitives go no further than stream output */
#define M3D_RECTANGLE_DRAW (RASTER_REG_RECTANGLE + RASTER_RECTANGLE_WORDS - 1u) /* its last word draws the textured rectangle */
#define M3D_RENDER_ENABLE_A 0x554u                /* address of the condition's semaphores, high bits */
#define M3D_RENDER_ENABLE_B 0x555u                /* low bits */
#define M3D_RENDER_ENABLE_C 0x556u                /* mode */
#define M3D_RENDER_ENABLE_MODE_MASK 7u
#define M3D_RENDER_NEVER 0u
#define M3D_RENDER_ALWAYS 1u
#define M3D_RENDER_IF_NONZERO 2u                  /* the first semaphore's payload is nonzero */
#define M3D_RENDER_IF_EQUAL 3u                    /* the two semaphores' payloads match */
#define M3D_RENDER_IF_NOT_EQUAL 4u
#define M3D_RENDER_SEMAPHORE_BYTES 16u            /* payload, then timestamp */
#define M3D_BIND_GROUP_CB 0x904u                  /* + 8 * group */
#define M3D_BIND_GROUP_STRIDE 8u
#define M3D_BEGIN_TOPOLOGY(d) ((d) & 0xFFFFu)
#define M3D_BEGIN_INSTANCE(d) (((d) >> 26) & 3u)  /* 0 first, 1 subsequent, 2 unchanged */
#define M3D_COMPACT_FIRST(d) ((d) & 0xFFFFu)
#define M3D_COMPACT_COUNT(d) (((d) >> 16) & 0xFFFu)
#define M3D_COMPACT_TOPOLOGY(d) ((d) >> 28)
#define M3D_SYNCPT_ID(d) ((d) & 0xFFFFu)
#define M3D_SYNCPT_INCREMENT (1u << 16)
#define M3D_REPORT_OPERATION_MASK 3u
#define M3D_REPORT_RELEASE 0u
#define M3D_REPORT_COUNTER 2u
#define M3D_REPORT_ONE_WORD (1u << 28)

/* LAUNCH_DMA fields. */
#define LAUNCH_TRANSFER_MASK 3u
#define LAUNCH_SEMAPHORE_SHIFT 3u
#define LAUNCH_SEMAPHORE_MASK 3u
#define LAUNCH_SEMAPHORE_ONE_WORD 1u
#define LAUNCH_SEMAPHORE_FOUR_WORD 2u
#define LAUNCH_SRC_PITCH (1u << 7)
#define LAUNCH_DST_PITCH (1u << 8)
#define LAUNCH_MULTI_LINE (1u << 9)
#define LAUNCH_REMAP (1u << 10)

/* Remap component selectors. */
#define REMAP_CONST_A 4u
#define REMAP_CONST_B 5u
#define REMAP_NO_WRITE 6u
#define REMAP_MAX_COMPONENTS 4u

#define BLOCK_HEIGHT_LOG2(reg) (((reg) >> 4) & 0xFu)
#define BLOCK_DEPTH_LOG2(reg) (((reg) >> 8) & 0xFu)
#define ORIGIN_X(reg) ((reg) & 0xFFFFu)
#define ORIGIN_Y(reg) ((reg) >> 16)
#define GOB_RUN 16u
#define SEMAPHORE_FOUR_WORD_BYTES 16u
#define SEMAPHORE_TIMESTAMP_OFFSET 8u

/* SET_PIPELINE_BINDING(j) power-on values: each program stage reads the
 * bind group of its pipeline stage (vertex A/B -> 0, tessellation init
 * -> 1, tessellation -> 2, geometry -> 3, pixel -> 4). Drivers that bind
 * constant buffers per stage (nouveau's) never write these. */
#define M3D_PIPELINE_BINDING(j) (0x804u + 16u * (j))
#define M3D_PIPELINE_SHADER(j) (0x800u + 16u * (j))
#define M3D_PIPELINE_TYPE_SHIFT 4u
#define M3D_PIPELINE_VERTEX 1u
#define M3D_PIPELINE_PIXEL 5u
static const uint8_t k_default_binding_group[6] = {0, 0, 1, 2, 3, 4};
/* VIEWPORT_SWIZZLE(i) power-on value: +x, +y, +z, +w. Only OpenGL-style
 * drivers write it (NEGATIVE_Y flips y). */
#define M3D_VIEWPORT_SWIZZLE(i) (0x286u + 8u * (i))
#define M3D_VIEWPORTS 16u
#define M3D_VIEWPORT_SWIZZLE_IDENTITY 0x6420u

/* Registers the renderer reads that do not start at 0, as Linux's nouveau
 * driver lists them for this GPU family (ctxgm107.c). Every game leaves
 * some of them alone; Sonic Mania and Baba Is You the colour mask. */
typedef struct Power_On_Value {
  uint16_t method;
  uint8_t count;  /* registers ... */
  uint8_t stride; /* ... this far apart */
  uint32_t value;
} Power_On_Value;

static const Power_On_Value k_power_on[] = {
    {0x202u, 8u, 16u, 0x400u},       /* SET_COLOR_TARGET_WIDTH(i); without an address there is no target */
    {0x203u, 8u, 16u, 0x300u},       /* ... HEIGHT(i) */
    {0x204u, 1u, 1u, 0xCFu},         /* ... FORMAT(0): B8G8R8A8; the others none */
    {0x205u, 8u, 16u, 0x40u},        /* ... MEMORY(i): blocks of 16 GOBs */
    {0x206u, 8u, 16u, 1u},           /* ... THIRD_DIMENSION(i): one layer */
    {0x35Bu, 2u, 1u, 0xFFFF0000u},   /* SET_CLEAR_RECT_HORIZONTAL, _VERTICAL: everything */
    {0x381u, 16u, 4u, 0xFFFF0000u},  /* SET_SCISSOR_HORIZONTAL(i): everything */
    {0x382u, 16u, 4u, 0xFFFF0000u},  /* SET_SCISSOR_VERTICAL(i) */
    {0x3EBu, 1u, 1u, 1u},            /* SET_CT_MRT_ENABLE */
    {0x3FAu, 1u, 1u, 0x14u},         /* SET_ZT_FORMAT: Z24S8 */
    {0x3FBu, 1u, 1u, 0x40u},         /* SET_ZT_BLOCK_SIZE: 16 GOBs */
    {0x43Eu, 1u, 1u, 0x1010u},       /* SET_CLEAR_SURFACE_CONTROL: inside the clear rectangle and viewport 0's clip */
    {0x458u, 32u, 1u, 0x25E00040u},  /* SET_VERTEX_ATTRIBUTE_A(i): inactive */
    {0x487u, 1u, 1u, 0x0FAC6881u},   /* SET_CT_SELECT: one target, each its own number */
    {0x48Au, 1u, 1u, 0x400u},        /* SET_ZT_SIZE_A, _B, _C: 1024 x 768, one layer */
    {0x48Bu, 1u, 1u, 0x300u},
    {0x48Cu, 1u, 1u, 0x10001u},
    {0x4C3u, 1u, 1u, 1u},            /* SET_DEPTH_FUNC: never */
    {0x4C5u, 1u, 1u, 1u},            /* SET_ALPHA_FUNC: never */
    {0x4D0u, 1u, 1u, 1u},            /* SET_BLEND_COLOR_OP: add */
    {0x4D1u, 1u, 1u, 2u},            /* SET_BLEND_COLOR_SOURCE_COEFF: one */
    {0x4D2u, 2u, 1u, 1u},            /* ... DEST_COEFF: zero; SET_BLEND_ALPHA_OP: add */
    {0x4D4u, 1u, 1u, 2u},            /* SET_BLEND_ALPHA_SOURCE_COEFF: one */
    {0x4D6u, 1u, 1u, 1u},            /* SET_BLEND_ALPHA_DEST_COEFF: zero */
    {0x4E1u, 4u, 1u, 1u},            /* SET_STENCIL_OP_FAIL, _ZFAIL, _ZPASS: keep; _FUNC: never */
    {0x54Eu, 1u, 1u, 1u},            /* SET_ZT_SELECT: a depth target, once it has an address */
    {0x566u, 4u, 1u, 1u},            /* SET_BACK_STENCIL_OP_...: the same */
    {0x5F6u, 1u, 1u, 2u},            /* SET_INDEX_BUFFER_E: 32-bit indices */
    {0x644u, 1u, 1u, 0x290u},        /* SET_ATTRIBUTE_POINT_SIZE: off */
    {0x647u, 1u, 1u, 0x900u},        /* OGL_SET_FRONT_FACE: clockwise */
    {0x648u, 1u, 1u, 0x405u},        /* OGL_SET_CULL_FACE: back */
    {0x64Bu, 1u, 1u, 1u},            /* SET_VIEWPORT_SCALE_OFFSET: on */
    {0x64Fu, 1u, 1u, 0x2C1Cu},       /* SET_VIEWPORT_CLIP_CONTROL: geometry clipped in z */
    {0x680u, 1u, 1u, 0x1111u},       /* SET_CT_WRITE(0): red, green, blue and alpha; the others 0 */
    {0x780u, 8u, 8u, 1u},            /* SET_BLEND_PER_TARGET_SEPARATE_FOR_ALPHA(i) */
    {0x781u, 8u, 8u, 1u},            /* ... colour: add, one, zero */
    {0x782u, 8u, 8u, 2u},
    {0x783u, 8u, 8u, 1u},
    {0x784u, 8u, 8u, 1u},            /* ... alpha: the same */
    {0x785u, 8u, 8u, 2u},
    {0x786u, 8u, 8u, 1u},
};

void gpu_channel_init(Gpu_Channel *channel) {
  memset(channel, 0, sizeof(*channel));
  for (uint32_t j = 0; j < 6u; j++) channel->engine3d[M3D_PIPELINE_BINDING(j)] = k_default_binding_group[j];
  /* SET_PIPELINE_SHADER(j) power-on values: each slot's own stage type
   * (bits 7:4), with the vertex stage (slot 1) and the pixel stage (slot 5)
   * enabled. NVN writes the other slots but never slot 1's control word -
   * it relies on this. */
  for (uint32_t j = 0; j < 6u; j++)
    channel->engine3d[M3D_PIPELINE_SHADER(j)] = (j << M3D_PIPELINE_TYPE_SHIFT) | (j == M3D_PIPELINE_VERTEX || j == M3D_PIPELINE_PIXEL ? 1u : 0u);
  for (uint32_t i = 0; i < M3D_VIEWPORTS; i++) channel->engine3d[M3D_VIEWPORT_SWIZZLE(i)] = M3D_VIEWPORT_SWIZZLE_IDENTITY;
  /* Rendering is enabled at power-on: most titles never write SET_RENDER_ENABLE_C. */
  channel->engine3d[M3D_RENDER_ENABLE_C] = M3D_RENDER_ALWAYS;
  /* So is rasterization: a driver need not write SET_RASTER_ENABLE. */
  channel->engine3d[M3D_RASTER_ENABLE] = 1u;
  for (uint32_t i = 0; i < sizeof(k_power_on) / sizeof(k_power_on[0]); i++)
    for (uint32_t n = 0; n < k_power_on[i].count; n++)
      channel->engine3d[k_power_on[i].method + n * k_power_on[i].stride] = k_power_on[i].value;
  memcpy(channel->shadow3d, channel->engine3d, sizeof(channel->shadow3d));
}

static uint64_t addr40(uint32_t upper, uint32_t lower) { return ((uint64_t)(upper & 0xFFu) << 32) | lower; }

/* ------------------------------------------------------------------ */
/* DMA engine.                                                         */
/* ------------------------------------------------------------------ */

typedef struct Dma_Surface {
  uint64_t base;         /* of the slice copied, for a 3D texture */
  bool pitch_linear;
  uint32_t pitch;        /* pitch layout */
  uint32_t width_bytes;  /* block-linear layout */
  uint32_t height;
  uint32_t block_height_log2;
  uint32_t block_depth_log2;
  uint32_t origin_x;     /* bytes */
  uint32_t origin_y;
  Pitch_Order order;     /* pitch layout: how its pages hold the bytes */
} Dma_Surface;

/* The guest memory `lines` lines of `bytes` each span in pitch layout. */
static uint64_t pitch_span(const Dma_Surface *s, uint32_t lines, uint64_t bytes) {
  return (uint64_t)s->pitch * (lines - 1u) + bytes;
}

/* Whether the page at `va` holds GOBs; a kind nothing names is said once
 * and taken as plain. */
static bool page_holds_gobs(const Gpu_Memory *mem, uint64_t va, uint64_t *bytes, bool *mapped) {
  uint32_t kind = PAGE_KIND_PITCH;
  *mapped = mem->page_kind(mem->user, va, &kind, bytes) && *bytes;
  if (!*mapped) return false;
  const Page_Order order = page_kind_order(kind);
  if (order == PAGE_ORDER_UNKNOWN) log_gap(LOG_GAP_PAGE_KIND, "0x%x, copied as plain bytes", kind);
  return order == PAGE_ORDER_GOB;
}

/* How the pages under `lines` lines of `bytes` each hold a pitch surface:
 * one look at each mapping they are in, so one for nearly every copy.
 * Memory that is not mapped ends the copy where a line reaches it; between
 * two lines it does not, and the next line's is looked at. */
static Pitch_Order pitch_order(const Gpu_Memory *mem, const Dma_Surface *s, uint32_t lines, uint64_t bytes) {
  if (!s->pitch_linear || !mem->page_kind || !lines || !bytes) return PITCH_PLAIN;
  const uint64_t span = pitch_span(s, lines, bytes);
  bool plain = false, gobs = false;
  for (uint64_t at = 0, run = 0; at < span && !(plain && gobs); at += run) {
    bool mapped = false;
    if (page_holds_gobs(mem, s->base + at, &run, &mapped)) gobs = true;
    else if (mapped) plain = true;
    if (mapped) continue;
    const uint64_t line = s->pitch ? at / s->pitch : 0u;
    if (at - line * s->pitch < bytes) break;
    run = (line + 1u) * s->pitch - at;
  }
  return !gobs ? PITCH_PLAIN : plain ? PITCH_MIXED : PITCH_GOBS;
}

/* Where byte `at` of a GOB's 512 lies when they are counted row by row. */
static uint32_t gob_row_order(uint32_t at) {
  return (uint32_t)block_linear_offset(at % BLOCK_LINEAR_GOB_WIDTH, at / BLOCK_LINEAR_GOB_WIDTH, BLOCK_LINEAR_GOB_WIDTH, 0u);
}

static bool memory_move(const Gpu_Memory *mem, uint64_t va, uint8_t *buffer, uint32_t bytes, bool write) {
  return write ? mem->write(mem->user, va, buffer, bytes) : mem->read(mem->user, va, buffer, bytes);
}

/* Moves plain bytes to or from pages of a block-linear kind: a GOB that is
 * covered whole at once, the rest in the runs of 16 bytes that lie
 * together - nothing beside them is read and written back, the CPU may be
 * writing there. */
static bool gob_pages_move(const Gpu_Memory *mem, Pitch_Order order, uint64_t va, uint8_t *buffer, uint32_t bytes, bool write) {
  for (uint32_t done = 0, n; done < bytes; done += n) {
    const uint32_t at = (uint32_t)((va + done) % BLOCK_LINEAR_GOB_BYTES);
    const uint64_t gob = va + done - at;
    n = BLOCK_LINEAR_GOB_BYTES - at < bytes - done ? BLOCK_LINEAR_GOB_BYTES - at : bytes - done;
    uint64_t run = 0;
    bool mapped = true;
    if (order == PITCH_MIXED && !page_holds_gobs(mem, gob, &run, &mapped)) {
      if (!memory_move(mem, va + done, buffer + done, n, write)) return false;
      continue;
    }
    if (write) log_gap(LOG_GAP_PAGE_KIND_WRITE, "%u bytes at 0x%llx, stored in GOB order", bytes, (unsigned long long)va);
    if (n == BLOCK_LINEAR_GOB_BYTES) {
      uint8_t whole[BLOCK_LINEAR_GOB_BYTES];
      if (!write && !mem->read(mem->user, gob, whole, sizeof(whole))) return false;
      for (uint32_t i = 0; i < BLOCK_LINEAR_GOB_BYTES; i += GOB_RUN) {
        if (write) memcpy(whole + gob_row_order(i), buffer + done + i, GOB_RUN);
        else memcpy(buffer + done + i, whole + gob_row_order(i), GOB_RUN);
      }
      if (write && !mem->write(mem->user, gob, whole, sizeof(whole))) return false;
      continue;
    }
    for (uint32_t i = 0, piece; i < n; i += piece) {
      piece = GOB_RUN - (at + i) % GOB_RUN < n - i ? GOB_RUN - (at + i) % GOB_RUN : n - i;
      if (!memory_move(mem, gob + gob_row_order(at + i), buffer + done + i, piece, write)) return false;
    }
  }
  return true;
}

/* Moves `bytes` of line `y` of `s` from/to `buffer`. Block-linear lines
 * go in runs that stay inside one 16-byte GOB span. */
static bool surface_line(Gpu_Channel *ch, const Gpu_Memory *mem, const Dma_Surface *s, uint32_t y, uint8_t *buffer,
                         uint32_t bytes, bool write) {
  if (s->pitch_linear) {
    const uint64_t va = s->base + (uint64_t)y * s->pitch;
    return s->order == PITCH_PLAIN ? memory_move(mem, va, buffer, bytes, write)
                                   : gob_pages_move(mem, s->order, va, buffer, bytes, write);
  }
  (void)ch;
  for (uint32_t done = 0; done < bytes;) {
    const uint32_t x = s->origin_x + done;
    const uint32_t run = GOB_RUN - x % GOB_RUN < bytes - done ? GOB_RUN - x % GOB_RUN : bytes - done;
    const uint64_t va =
        s->base + block_linear_offset_d(x, s->origin_y + y, s->width_bytes, s->block_height_log2, s->block_depth_log2);
    const bool ok = write ? mem->write(mem->user, va, buffer + done, run) : mem->read(mem->user, va, buffer + done, run);
    if (!ok) return false;
    done += run;
  }
  return true;
}

/* Moves `s` to slice `layer` of the block-linear 3D texture it describes:
 * the slices of one block lie a stack of GOBs apart, slabs of the block
 * depth beyond (raster3d.c color_layer). */
static void surface_slice(Dma_Surface *s, uint32_t layer) {
  if (s->pitch_linear || !layer) return;
  const uint64_t slab = block_linear_size(s->width_bytes, s->height, s->block_height_log2) << s->block_depth_log2;
  s->base += ((uint64_t)(layer & ((1u << s->block_depth_log2) - 1u)) * BLOCK_LINEAR_GOB_BYTES << s->block_height_log2) +
             (uint64_t)(layer >> s->block_depth_log2) * slab;
}

/* Moves `s` on by `bytes` of its lines. */
static void surface_advance(Dma_Surface *s, uint32_t bytes) {
  if (s->pitch_linear) s->base += bytes;
  else s->origin_x += bytes;
}

/* The guest memory `lines` lines of `bytes` each take in `s`, from `*first`
 * on: whole blocks of a block-linear one, whole GOBs of a pitch one on
 * pages that hold them. */
static uint64_t surface_range(const Dma_Surface *s, uint32_t lines, uint64_t bytes, uint64_t *first) {
  *first = s->base;
  if (!lines || !bytes) return 0;
  if (s->pitch_linear) {
    const uint64_t span = pitch_span(s, lines, bytes);
    if (s->order == PITCH_PLAIN) return span;
    const uint64_t before = s->base % BLOCK_LINEAR_GOB_BYTES;
    *first -= before;
    return (before + span + BLOCK_LINEAR_GOB_BYTES - 1u) / BLOCK_LINEAR_GOB_BYTES * BLOCK_LINEAR_GOB_BYTES;
  }
  const uint64_t block = (uint64_t)BLOCK_LINEAR_GOB_BYTES << s->block_height_log2;
  const uint32_t x1 = s->origin_x + (uint32_t)bytes - 1u, y1 = s->origin_y + lines - 1u;
  const uint64_t lo = block_linear_offset_d(s->origin_x, s->origin_y, s->width_bytes, s->block_height_log2, s->block_depth_log2) / block;
  const uint64_t hi = block_linear_offset_d(x1, y1, s->width_bytes, s->block_height_log2, s->block_depth_log2) / block;
  *first += lo * block;
  return (hi - lo + 1u) * block;
}

/* Before a copy writes `lines` lines of `bytes` each into a surface the
 * GPU may have drawn into: a target takes back every block row the copy
 * touches (raster3d_sync_range), so what was drawn beside the copy in
 * those rows has to be in guest memory first. A copy of whole block rows
 * leaves nothing beside it, and waits for nothing. Plain bytes into pages
 * of a block-linear kind name no layout: they count as a piece of the
 * target that begins where they do and is larger. */
static void surface_keep_drawn(const Gpu_Memory *mem, const Dma_Surface *s, uint32_t lines, uint64_t bytes) {
  if (mem->renderer && s->pitch_linear && s->order != PITCH_PLAIN) {
    uint64_t first = 0;
    const uint64_t span = surface_range(s, lines, bytes, &first);
    raster3d_gpu_read_back_piece(mem->renderer, mem, first, span);
    return;
  }
  if (!mem->renderer || s->pitch_linear || !lines || !bytes) return;
  const uint32_t rows = BLOCK_LINEAR_GOB_HEIGHT << s->block_height_log2, end = s->origin_y + lines;
  const bool whole = !s->origin_x && bytes >= s->width_bytes && s->origin_y % rows == 0u && (end % rows == 0u || end >= s->height);
  if (!whole) raster3d_gpu_read_back_target(mem->renderer, mem, s->base, s->width_bytes, s->block_height_log2, s->block_depth_log2);
}

static Dma_Surface surface_of(const Gpu_Channel *ch, bool source, uint32_t launch, uint32_t element) {
  const uint32_t *r = ch->dma;
  Dma_Surface s;
  memset(&s, 0, sizeof(s));
  if (source) {
    s.base = addr40(r[DMA_OFFSET_IN_UPPER], r[DMA_OFFSET_IN_LOWER]);
    s.pitch_linear = (launch & LAUNCH_SRC_PITCH) != 0;
    s.pitch = r[DMA_PITCH_IN];
    s.width_bytes = r[DMA_SRC_WIDTH] * element;
    s.height = r[DMA_SRC_HEIGHT];
    s.block_height_log2 = BLOCK_HEIGHT_LOG2(r[DMA_SRC_BLOCK_SIZE]);
    s.block_depth_log2 = BLOCK_DEPTH_LOG2(r[DMA_SRC_BLOCK_SIZE]);
    s.origin_x = ORIGIN_X(r[DMA_SRC_ORIGIN]) * element;
    s.origin_y = ORIGIN_Y(r[DMA_SRC_ORIGIN]);
  } else {
    s.base = addr40(r[DMA_OFFSET_OUT_UPPER], r[DMA_OFFSET_OUT_LOWER]);
    s.pitch_linear = (launch & LAUNCH_DST_PITCH) != 0;
    s.pitch = r[DMA_PITCH_OUT];
    s.width_bytes = r[DMA_DST_WIDTH] * element;
    s.height = r[DMA_DST_HEIGHT];
    s.block_height_log2 = BLOCK_HEIGHT_LOG2(r[DMA_DST_BLOCK_SIZE]);
    s.block_depth_log2 = BLOCK_DEPTH_LOG2(r[DMA_DST_BLOCK_SIZE]);
    s.origin_x = ORIGIN_X(r[DMA_DST_ORIGIN]) * element;
    s.origin_y = ORIGIN_Y(r[DMA_DST_ORIGIN]);
  }
  surface_slice(&s, r[source ? DMA_SRC_LAYER : DMA_DST_LAYER]);
  return s;
}

/* Whether a remapped copy uses its source at all: a buffer clear is one
 * of constants alone, and leaves OFFSET_IN at whatever it was. */
static bool remap_reads_source(const Gpu_Channel *ch) {
  const uint32_t rc = ch->dma[DMA_REMAP_COMPONENTS];
  const uint32_t src_n = ((rc >> 20) & 3u) + 1u, dst_n = ((rc >> 24) & 3u) + 1u;
  for (uint32_t i = 0; i < dst_n; i++)
    if (((rc >> (4u * i)) & 7u) < src_n) return true;
  return false;
}

/* Rebuilds each element from source components / constants. */
static void remap_line(const Gpu_Channel *ch, const uint8_t *in, uint8_t *out, uint32_t elements) {
  const uint32_t rc = ch->dma[DMA_REMAP_COMPONENTS];
  const uint32_t comp = ((rc >> 16) & 3u) + 1u;
  const uint32_t src_n = ((rc >> 20) & 3u) + 1u, dst_n = ((rc >> 24) & 3u) + 1u;
  for (uint32_t e = 0; e < elements; e++) {
    const uint8_t *src = in + (uint64_t)e * comp * src_n;
    uint8_t *dst = out + (uint64_t)e * comp * dst_n;
    for (uint32_t i = 0; i < dst_n && i < REMAP_MAX_COMPONENTS; i++) {
      const uint32_t select = (rc >> (4u * i)) & 7u;
      if (select < src_n) memcpy(dst + i * comp, src + select * comp, comp);
      else if (select == REMAP_CONST_A) memcpy(dst + i * comp, &ch->dma[DMA_REMAP_CONST_A], comp);
      else if (select == REMAP_CONST_B) memcpy(dst + i * comp, &ch->dma[DMA_REMAP_CONST_B], comp);
      /* NO_WRITE and out-of-range selectors leave the byte as it was. */
    }
  }
}

/* Before a fence the CPU can see is released: what the CPU may read once
 * it is, the small render targets drawn so far, goes to guest memory. */
static void fence_release(const Gpu_Memory *mem) {
  if (mem->renderer) raster3d_fence(mem->renderer, mem);
}

/* A semaphore release that could not be written: the guest waiting on it
 * would spin forever, so it is worth a line (the first few). */
#define SEMAPHORE_FAULTS_LOGGED 8u
static void semaphore_fault(Gpu_Channel *ch, const char *kind, uint64_t va, uint32_t payload) {
  static uint32_t logged;
  ch->faults++;
  if (logged < SEMAPHORE_FAULTS_LOGGED) {
    logged++;
    log_warn("[gpu] %s semaphore release of 0x%x to unmapped GPU VA 0x%llx", kind, payload, (unsigned long long)va);
  }
}

/* The GPU clock every four-word release and report carries. It grows with
 * each one, by the least it can: games time their GPU work with pairs of
 * them, and one that scales its picture by that time must see a GPU with
 * time to spare. At 1 us a report Pokemon Scarlet's ~500 a frame (occlusion
 * queries) made it draw its world at 832x467 instead of 1280x720. All
 * engines share the clock: a pair may start on one and end on another. */
#define TIMESTAMP_STEP 1u /* ns */
static uint64_t timestamp_next(Gpu_Channel *ch) {
  ch->report_time += TIMESTAMP_STEP;
  return ch->report_time;
}

/* Four words: payload, reserved (or a 64-bit payload), 64-bit timestamp. */
static void release_stamp(Gpu_Channel *ch, uint8_t release[SEMAPHORE_FOUR_WORD_BYTES]) {
  const uint64_t now = timestamp_next(ch);
  memcpy(release + SEMAPHORE_TIMESTAMP_OFFSET, &now, sizeof(now));
}

static void dma_semaphore(Gpu_Channel *ch, const Gpu_Memory *mem, uint32_t launch) {
  const uint32_t type = (launch >> LAUNCH_SEMAPHORE_SHIFT) & LAUNCH_SEMAPHORE_MASK;
  if (type != LAUNCH_SEMAPHORE_ONE_WORD && type != LAUNCH_SEMAPHORE_FOUR_WORD) return;
  const uint64_t va = addr40(ch->dma[DMA_SEMAPHORE_A], ch->dma[DMA_SEMAPHORE_B]);
  uint8_t release[SEMAPHORE_FOUR_WORD_BYTES];
  memset(release, 0, sizeof(release));
  memcpy(release, &ch->dma[DMA_SEMAPHORE_PAYLOAD], 4);
  release_stamp(ch, release);
  fence_release(mem);
  if (!mem->write(mem->user, va, release, type == LAUNCH_SEMAPHORE_ONE_WORD ? 4u : sizeof(release)))
    semaphore_fault(ch, "DMA", va, ch->dma[DMA_SEMAPHORE_PAYLOAD]);
}

/* A surface's layout in log lines. */
static const char *surface_name(const Dma_Surface *s) {
  return !s->pitch_linear ? "block" : s->order == PITCH_PLAIN ? "pitch" : "pitch on block-linear pages";
}

#define DMA_FAULT_LOG_LIMIT 8u

/* A copy that stopped part way: the first few are logged (a texture left
 * partly unwritten shows as garbage or magenta later). */
static void dma_fault(Gpu_Channel *ch, const char *what, const Dma_Surface *src, const Dma_Surface *dst, uint32_t length,
                      uint32_t lines, uint32_t at_line) {
  static uint32_t logged;
  ch->faults++;
  if (logged++ >= DMA_FAULT_LOG_LIMIT) return;
  log_warn("[gpu] copy engine stopped (%s) at line %u of %u: %llx (%s, pitch %u, width %u, origin %u,%u) -> %llx (%s, "
           "pitch %u, width %u, origin %u,%u), %u bytes a line",
           what, at_line, lines, (unsigned long long)src->base, src->pitch_linear ? "pitch" : "block", src->pitch,
           src->width_bytes, src->origin_x, src->origin_y, (unsigned long long)dst->base, dst->pitch_linear ? "pitch" : "block",
           dst->pitch, dst->width_bytes, dst->origin_x, dst->origin_y, length);
}

/* Bytes per element on each side: 1, or the remapped component size times
 * the side's component count. */
static void dma_elements(const Gpu_Channel *ch, uint32_t launch, uint32_t *src_elem, uint32_t *dst_elem) {
  const bool remap = (launch & LAUNCH_REMAP) != 0;
  const uint32_t rc = ch->dma[DMA_REMAP_COMPONENTS];
  const uint32_t comp = ((rc >> 16) & 3u) + 1u;
  *src_elem = remap ? comp * (((rc >> 20) & 3u) + 1u) : 1u;
  *dst_elem = remap ? comp * (((rc >> 24) & 3u) + 1u) : 1u;
}

uint64_t gpu_channel_dma_dst_span(const Gpu_Channel *ch, const Gpu_Memory *mem, uint32_t launch, uint64_t *first) {
  uint32_t src_elem, dst_elem;
  dma_elements(ch, launch, &src_elem, &dst_elem);
  const uint32_t lines = (launch & LAUNCH_MULTI_LINE) ? ch->dma[DMA_LINE_COUNT] : 1u;
  const uint64_t bytes = (uint64_t)ch->dma[DMA_LINE_LENGTH_IN] * dst_elem;
  Dma_Surface dst = surface_of(ch, false, launch, dst_elem);
  dst.order = pitch_order(mem, &dst, lines, bytes);
  return surface_range(&dst, lines, bytes, first);
}

static void dma_launch(Gpu_Channel *ch, const Gpu_Memory *mem, uint32_t launch) {
  if (mem->renderer) {
    /* The copy may read what the 3D engine drew, or overwrite what it
     * cached (textures, render targets, shader code). */
    raster3d_flush(mem->renderer, mem);
    raster3d_begin_submission(mem->renderer);
  }
  if (launch & LAUNCH_TRANSFER_MASK) {
    const bool remap = (launch & LAUNCH_REMAP) != 0;
    const bool reads = !remap || remap_reads_source(ch);
    uint32_t src_elem, dst_elem;
    dma_elements(ch, launch, &src_elem, &dst_elem);
    const uint32_t length = ch->dma[DMA_LINE_LENGTH_IN];
    const uint32_t lines = (launch & LAUNCH_MULTI_LINE) ? ch->dma[DMA_LINE_COUNT] : 1u;
    Dma_Surface src = surface_of(ch, true, launch, src_elem);
    Dma_Surface dst = surface_of(ch, false, launch, dst_elem);
    if (reads) src.order = pitch_order(mem, &src, lines, (uint64_t)length * src_elem);
    dst.order = pitch_order(mem, &dst, lines, (uint64_t)length * dst_elem);
    log_debug("[gpu] dma: %llx (%s) -> %llx (%s) %u x %u lines%s", (unsigned long long)src.base, surface_name(&src),
              (unsigned long long)dst.base, surface_name(&dst), length, lines, remap ? " remap" : "");
    if (mem->renderer) {
      uint64_t first = 0;
      if (reads) {
        /* GPU mode: a copy out of a render target reads what the GPU drew
         * (Tears of the Kingdom copies its weapon icons out to save them). */
        const uint64_t span = surface_range(&src, lines, (uint64_t)length * src_elem, &first);
        raster3d_gpu_read_back(mem->renderer, mem, first, span);
      }
      surface_keep_drawn(mem, &dst, lines, (uint64_t)length * dst_elem);
      /* Decoded textures over the destination re-validate. */
      const uint64_t span = surface_range(&dst, lines, (uint64_t)length * dst_elem, &first);
      raster3d_sync_range(mem->renderer, mem, first, span, true);
    }
    /* A line may exceed the staging one (a buffer copied or cleared is one
     * line): pieces of as many whole elements as it holds. */
    const uint32_t piece = GPU_LINE_BYTES / (src_elem > dst_elem ? src_elem : dst_elem);
    bool ok = true;
    for (uint32_t done = 0, n; done < length && ok; done += n) {
      n = length - done < piece ? length - done : piece;
      const uint32_t src_bytes = n * src_elem, dst_bytes = n * dst_elem;
      for (uint32_t y = 0; y < lines; y++) {
        if (reads && !surface_line(ch, mem, &src, y, ch->line, src_bytes, false)) {
          dma_fault(ch, "source unmapped", &src, &dst, length, lines, y);
          ok = false;
          break;
        }
        uint8_t *out = ch->line;
        if (remap) {
          /* NO_WRITE components keep the destination's bytes. */
          if (!surface_line(ch, mem, &dst, y, ch->line_out, dst_bytes, false)) memset(ch->line_out, 0, dst_bytes);
          remap_line(ch, ch->line, ch->line_out, n);
          out = ch->line_out;
        }
        if (!surface_line(ch, mem, &dst, y, out, dst_bytes, true)) {
          dma_fault(ch, "destination unmapped", &src, &dst, length, lines, y);
          ok = false;
          break;
        }
      }
      surface_advance(&src, src_bytes);
      surface_advance(&dst, dst_bytes);
    }
    ch->dma_copies++;
  }
  dma_semaphore(ch, mem, launch);
}

/* ------------------------------------------------------------------ */
/* 2D engine (Fermi 2D, 902D): PIXELS_FROM_MEMORY surface copies.      */
/* Register offsets per NVIDIA's public cl902d.h (open-gpu-doc). NVN    */
/* uploads textures from CPU-written pitch buffers into block-linear    */
/* images with these, and Unity copies presented frames back.           */
/* ------------------------------------------------------------------ */

#define T2D_DST_FORMAT (0x200u / 4u)       /* then layout, block size, depth, layer, pitch, width, height, offset hi/lo */
#define T2D_SRC_FORMAT (0x230u / 4u)       /* same order; 0x240 is an invalidate, pitch at 0x244 */
#define T2D_LAYOUT_PITCH 1u
#define T2D_OPERATION (0x2ACu / 4u)
#define T2D_SAMPLE_MODE (0x88Cu / 4u)
#define T2D_SAMPLE_ORIGIN_CORNER 1u
#define T2D_SAMPLE_FILTER_BILINEAR (1u << 4)
#define T2D_DST_X0 (0x8B0u / 4u)           /* then y0, width, height */
#define T2D_DU_DX_FRAC (0x8C0u / 4u)       /* then du/dx int, dv/dy frac, dv/dy int */
#define T2D_SRC_X0_FRAC (0x8D0u / 4u)      /* then x0 int, y0 frac */
#define T2D_SRC_Y0_INT (0x8DCu / 4u)       /* writing it launches the copy */
#define T2D_OP_SRCCOPY 3u

typedef struct Blit_Surface {
  uint32_t format;
  uint32_t bytes_per_pixel;
  uint32_t width, height;
  Dma_Surface s;
} Blit_Surface;

/* Bytes per pixel of a 2D-engine colour format (cl902d.h SET_DST_FORMAT);
 * 0 = not one. */
static uint32_t t2d_format_bytes(uint32_t format) {
  switch (format) {
  case 0xC0: case 0xC3: return 16u;
  case 0xC6: case 0xC7: case 0xCA: case 0xCB: case 0xCE: return 8u;
  case 0xCF: case 0xD0: case 0xD1: case 0xD5: case 0xD6: case 0xD7: case 0xDA: case 0xDB: case 0xDE: case 0xDF:
  case 0xE0: case 0xE5: case 0xE6: case 0xE7: case 0xF9: case 0xFA: case 0xFD: case 0xFE: case 0xFF: return 4u;
  case 0xE8: case 0xE9: case 0xEA: case 0xEB: case 0xEE: case 0xEF: case 0xF2: case 0xF8: case 0xFB: case 0xFC: return 2u;
  case 0x1C: case 0xF3: case 0xF4: case 0xF7: return 1u;
  default: return 0u;
  }
}

/* A8R8G8B8-family and A8B8G8R8-family formats differ only in R/B order. */
static bool t2d_is_bgra(uint32_t format) { return format == 0xCF || format == 0xD0 || format == 0xE6 || format == 0xE7; }
static bool t2d_is_rgba(uint32_t format) { return format == 0xD5 || format == 0xD6 || format == 0xF9 || format == 0xFA; }

/* A8R8G8B8 / X8R8G8B8 and A8B8G8R8 / X8B8G8R8 with sRGB colour. */
static bool t2d_is_srgb(uint32_t format) { return format == 0xD0 || format == 0xD6 || format == 0xE7 || format == 0xFA; }

/* A row's 8-bit colours from sRGB to linear (or back, `encode`): the engine
 * copies colours between the formats a blit names, not bytes. Alpha is
 * linear in both. */
#define T2D_LEVELS 256u
#define T2D_COLOR_CHANNELS 3u
#define T2D_RGBA_BYTES 4u
static void t2d_convert_row(uint8_t *row, uint32_t count, bool encode) {
  static uint8_t table[2][T2D_LEVELS]; /* to linear, to sRGB */
  static bool ready;
  if (!ready) {
    const float top = (float)(T2D_LEVELS - 1u);
    for (uint32_t i = 0; i < T2D_LEVELS; i++) {
      const float c = (float)i / top;
      const float linear = c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
      const float srgb = c <= 0.0031308f ? c * 12.92f : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
      table[0][i] = (uint8_t)lrintf(linear * top);
      table[1][i] = (uint8_t)lrintf(srgb * top);
    }
    ready = true;
  }
  const uint8_t *t = table[encode ? 1 : 0];
  for (uint32_t i = 0; i < count; i++)
    for (uint32_t c = 0; c < T2D_COLOR_CHANNELS; c++) row[i * T2D_RGBA_BYTES + c] = t[row[i * T2D_RGBA_BYTES + c]];
}

static Blit_Surface t2d_surface(const uint32_t *r, uint32_t first) {
  Blit_Surface b;
  memset(&b, 0, sizeof(b));
  b.format = r[first] & 0xFFu;
  b.bytes_per_pixel = t2d_format_bytes(b.format);
  b.width = r[first + 6u];
  b.height = r[first + 7u];
  b.s.base = addr40(r[first + 8u], r[first + 9u]);
  b.s.pitch_linear = (r[first + 1u] & 1u) == T2D_LAYOUT_PITCH;
  b.s.pitch = r[first + 5u];
  b.s.width_bytes = b.width * b.bytes_per_pixel;
  b.s.height = b.height;
  b.s.block_height_log2 = (r[first + 2u] >> 4) & 7u;
  b.s.block_depth_log2 = (r[first + 2u] >> 8) & 7u;
  /* The source has no layer register: its offset names the slice. */
  if (first == T2D_DST_FORMAT) surface_slice(&b.s, r[first + 4u]);
  return b;
}

/* Guest bytes a surface spans (the range a copy reads or writes). */
static uint64_t t2d_bytes(const Blit_Surface *b) {
  if (b->s.pitch_linear) return (uint64_t)b->s.pitch * b->height;
  return block_linear_size_d(b->s.width_bytes, b->height, b->s.block_height_log2, b->s.block_depth_log2);
}

/* Rows move through one block row at a time: a block row (every block
 * across the width, 8 << block_height_log2 rows) is contiguous in memory,
 * so it is one guest access, swizzled locally - not one per 16-byte run. */
#define T2D_STAGING_BYTES ((size_t)4 * 1024 * 1024)
static uint8_t g_t2d_src[T2D_STAGING_BYTES], g_t2d_dst[T2D_STAGING_BYTES];

typedef struct Block_Rows {
  const Blit_Surface *b;
  uint8_t *buffer;
  uint32_t rows;        /* rows per block row; 0: the surface is pitch-linear, too wide to stage or a slice of deep blocks */
  uint64_t bytes;       /* one block row */
  int64_t loaded;       /* block row in `buffer`, or -1 */
  bool dirty;
} Block_Rows;

static Block_Rows block_rows(const Blit_Surface *b, uint8_t *buffer) {
  Block_Rows r;
  memset(&r, 0, sizeof(r));
  r.b = b;
  r.buffer = buffer;
  r.loaded = -1;
  if (b->s.pitch_linear || b->s.block_depth_log2) return r;
  const uint32_t rows = BLOCK_LINEAR_GOB_HEIGHT << b->s.block_height_log2;
  const uint64_t bytes = block_linear_size(b->s.width_bytes, rows, b->s.block_height_log2);
  if (bytes <= T2D_STAGING_BYTES) {
    r.rows = rows;
    r.bytes = bytes;
  }
  return r;
}

static bool block_rows_flush(Block_Rows *r, const Gpu_Memory *mem) {
  if (r->loaded < 0 || !r->dirty) return true;
  r->dirty = false;
  return mem->write(mem->user, r->b->s.base + (uint64_t)r->loaded * r->bytes, r->buffer, r->bytes);
}

/* Makes row y's block row current; `whole`: the caller overwrites all of
 * it, so it is not read first. */
static bool block_rows_load(Block_Rows *r, const Gpu_Memory *mem, uint32_t y, bool whole) {
  const int64_t index = y / r->rows;
  if (index == r->loaded) return true;
  if (!block_rows_flush(r, mem)) return false;
  r->loaded = index;
  return whole || mem->read(mem->user, r->b->s.base + (uint64_t)index * r->bytes, r->buffer, r->bytes);
}

/* Reads (or writes) `count` pixels of row y from x on. */
static bool t2d_row(Gpu_Channel *ch, const Gpu_Memory *mem, Block_Rows *br, uint32_t x, uint32_t y, uint8_t *buffer,
                    uint32_t count, bool write, bool whole_block_row) {
  const Blit_Surface *b = br->b;
  if (br->rows) {
    if (!block_rows_load(br, mem, y, whole_block_row)) return false;
    const uint32_t row = y % br->rows;
    for (uint32_t done = 0; done < count * b->bytes_per_pixel;) {
      const uint32_t bx = x * b->bytes_per_pixel + done;
      const uint32_t run = 16u - bx % 16u < count * b->bytes_per_pixel - done ? 16u - bx % 16u : count * b->bytes_per_pixel - done;
      uint8_t *p = br->buffer + block_linear_offset(bx, row, b->s.width_bytes, b->s.block_height_log2);
      if (write) memcpy(p, buffer + done, run);
      else memcpy(buffer + done, p, run);
      done += run;
    }
    if (write) br->dirty = true;
    return true;
  }
  Dma_Surface s = b->s;
  if (s.pitch_linear) s.base += (uint64_t)x * b->bytes_per_pixel;
  else s.origin_x = x * b->bytes_per_pixel;
  return surface_line(ch, mem, &s, y, buffer, count * b->bytes_per_pixel, write);
}

static int64_t fixed32(uint32_t integer, uint32_t fraction) { return (int64_t)(((uint64_t)integer << 32) | fraction); }

static void t2d_blit(Gpu_Channel *ch, const Gpu_Memory *mem) {
  static bool warned;
  const uint32_t *r = ch->engine2d;
  const Blit_Surface src = t2d_surface(r, T2D_SRC_FORMAT), dst = t2d_surface(r, T2D_DST_FORMAT);
  const uint32_t bpp = dst.bytes_per_pixel;
  if (mem->renderer && mem->renderer->gpu) {
    /* GPU mode: a blit from a GPU surface stays on the GPU. */
    const int64_t du_dx = fixed32(r[T2D_DU_DX_FRAC + 1u], r[T2D_DU_DX_FRAC]);
    const int64_t dv_dy = fixed32(r[T2D_DU_DX_FRAC + 3u], r[T2D_DU_DX_FRAC + 2u]);
    const uint32_t w = r[T2D_DST_X0 + 2u], h = r[T2D_DST_X0 + 3u];
    const Raster3d_Surface_Ref sref = {src.s.base, src.width, src.height, src.format, !src.s.pitch_linear,
                                       src.s.block_height_log2, src.s.pitch, src.s.block_depth_log2};
    const Raster3d_Surface_Ref dref = {dst.s.base, dst.width, dst.height, dst.format, !dst.s.pitch_linear,
                                       dst.s.block_height_log2, dst.s.pitch, dst.s.block_depth_log2};
    const int32_t src_rect[4] = {(int32_t)r[T2D_SRC_X0_FRAC + 1u], (int32_t)r[T2D_SRC_Y0_INT],
                                 (int32_t)(((int64_t)w * du_dx) >> 32), (int32_t)(((int64_t)h * dv_dy) >> 32)};
    const int32_t dst_rect[4] = {(int32_t)r[T2D_DST_X0], (int32_t)r[T2D_DST_X0 + 1u], (int32_t)w, (int32_t)h};
    if (raster3d_gpu_copy(mem->renderer, mem, &sref, &dref, src_rect, dst_rect,
                          (r[T2D_SAMPLE_MODE] & T2D_SAMPLE_FILTER_BILINEAR) != 0))
      return;
  }
  const bool swap_rb = (t2d_is_bgra(src.format) && t2d_is_rgba(dst.format)) || (t2d_is_rgba(src.format) && t2d_is_bgra(dst.format));
  const bool convertible = src.format == dst.format || swap_rb || (t2d_is_rgba(src.format) && t2d_is_rgba(dst.format)) ||
                           (t2d_is_bgra(src.format) && t2d_is_bgra(dst.format));
  if (!bpp || src.bytes_per_pixel != bpp || !convertible) {
    if (!warned) log_warn("[gpu] 2D blit format 0x%02x -> 0x%02x not supported", src.format, dst.format);
    warned = true;
    ch->faults++;
    return;
  }
  if ((r[T2D_OPERATION] != T2D_OP_SRCCOPY || (r[T2D_SAMPLE_MODE] & T2D_SAMPLE_FILTER_BILINEAR)) && !warned) {
    log_warn("[gpu] 2D blit operation %u / sample mode 0x%x: copied as point-sampled SRCCOPY", r[T2D_OPERATION],
             r[T2D_SAMPLE_MODE]);
    warned = true;
  }
  const uint32_t dx0 = r[T2D_DST_X0], dy0 = r[T2D_DST_X0 + 1u];
  const uint32_t w = r[T2D_DST_X0 + 2u], h = r[T2D_DST_X0 + 3u];
  const int64_t du = fixed32(r[T2D_DU_DX_FRAC + 1u], r[T2D_DU_DX_FRAC]);
  const int64_t dv = fixed32(r[T2D_DU_DX_FRAC + 3u], r[T2D_DU_DX_FRAC + 2u]);
  int64_t u0 = fixed32(r[T2D_SRC_X0_FRAC + 1u], r[T2D_SRC_X0_FRAC]);
  int64_t v0 = fixed32(r[T2D_SRC_Y0_INT], r[T2D_SRC_X0_FRAC + 2u]);
  if (!(r[T2D_SAMPLE_MODE] & T2D_SAMPLE_ORIGIN_CORNER)) { /* centre origin: sample at each pixel's centre */
    u0 += du / 2;
    v0 += dv / 2;
  }
  if ((uint64_t)w * bpp > GPU_LINE_BYTES || (uint64_t)src.width * bpp > GPU_LINE_BYTES || !src.width || !src.height) {
    if (src.width && src.height)
      log_limit(LOG_LIMIT_BLIT, "a 2D copy of %ux%u out of rows of %u texels at %u bytes each is left out", w, h, src.width, bpp);
    ch->faults++;
    return;
  }
  if (mem->renderer) {
    /* What the 3D engine drew into the source; what it cached over the
     * destination. In GPU mode a source still here may lie in a target it
     * names by another base or width. One in rows is an upload the CPU
     * wrote: nothing to wait for. */
    raster3d_sync_range(mem->renderer, mem, src.s.base, t2d_bytes(&src), false);
    if (!src.s.pitch_linear) raster3d_gpu_read_back(mem->renderer, mem, src.s.base, t2d_bytes(&src));
    Dma_Surface to = dst.s;
    if (to.pitch_linear) to.base += (uint64_t)dy0 * to.pitch;
    else to.origin_y = dy0;
    surface_advance(&to, dx0 * bpp);
    surface_keep_drawn(mem, &to, h, (uint64_t)w * bpp);
    uint64_t first = 0;
    const uint64_t span = surface_range(&to, h, (uint64_t)w * bpp, &first);
    raster3d_sync_range(mem->renderer, mem, first, span, true);
  }
  Block_Rows src_rows = block_rows(&src, g_t2d_src), dst_rows = block_rows(&dst, g_t2d_dst);
  if (src.s.base < dst.s.base + t2d_bytes(&dst) && dst.s.base < src.s.base + t2d_bytes(&src)) {
    src_rows.rows = dst_rows.rows = 0; /* overlapping: no staged rows, every access direct */
  }
  /* A destination block row the copy covers entirely is not read first. */
  const bool full_width = dx0 == 0 && (uint64_t)w * bpp >= dst.s.width_bytes;
  const int64_t one = (int64_t)1 << 32;
  const bool unit = du == one && (u0 >> 32) >= 0 && (uint64_t)(u0 >> 32) + w <= src.width;
  bool ok = true;
  for (uint32_t j = 0; j < h && ok; j++) {
    int64_t sy = (v0 + dv * (int64_t)j) >> 32;
    if (sy < 0) sy = 0;
    if (sy >= (int64_t)src.height) sy = (int64_t)src.height - 1;
    if (unit) {
      ok = t2d_row(ch, mem, &src_rows, (uint32_t)(u0 >> 32), (uint32_t)sy, ch->line_out, w, false, false);
    } else {
      ok = t2d_row(ch, mem, &src_rows, 0, (uint32_t)sy, ch->line, src.width, false, false);
      for (uint32_t i = 0; ok && i < w; i++) {
        int64_t sx = (u0 + du * (int64_t)i) >> 32;
        if (sx < 0) sx = 0;
        if (sx >= (int64_t)src.width) sx = (int64_t)src.width - 1;
        memcpy(ch->line_out + (size_t)i * bpp, ch->line + (size_t)sx * bpp, bpp);
      }
    }
    if (ok && swap_rb) {
      for (uint32_t i = 0; i < w; i++) {
        uint8_t *p = ch->line_out + (size_t)i * bpp;
        const uint8_t t = p[0];
        p[0] = p[2];
        p[2] = t;
      }
    }
    if (ok && t2d_is_srgb(src.format) != t2d_is_srgb(dst.format)) t2d_convert_row(ch->line_out, w, t2d_is_srgb(dst.format));
    const uint32_t y = dy0 + j;
    bool whole = false;
    if (dst_rows.rows && full_width) {
      const uint32_t first = y - y % dst_rows.rows;
      whole = first >= dy0 && first + dst_rows.rows <= dy0 + h;
    }
    if (ok) ok = t2d_row(ch, mem, &dst_rows, dx0, y, ch->line_out, w, true, whole);
  }
  if (ok) ok = block_rows_flush(&dst_rows, mem);
  if (!ok) {
    ch->faults++;
    return;
  }
  ch->blits++;
}

/* ------------------------------------------------------------------ */
/* Methods.                                                            */
/* ------------------------------------------------------------------ */

static void host_method(Gpu_Channel *ch, const Gpu_Memory *mem, uint32_t subchannel, uint32_t method, uint32_t data) {
  ch->host[method] = data;
  switch (method) {
  case HOST_BIND:
    ch->subchannel_class[subchannel] = data & CLASS_MASK;
    break;
  case HOST_SEMAPHORE_EXECUTE:
    if ((data & SEMAPHORE_OP_MASK) == SEMAPHORE_OP_RELEASE) {
      const uint64_t va = addr40(ch->host[HOST_SEMAPHORE_HI], ch->host[HOST_SEMAPHORE_LO]);
      uint8_t release[SEMAPHORE_FOUR_WORD_BYTES];
      memset(release, 0, sizeof(release));
      memcpy(release, &ch->host[HOST_SEMAPHORE_PAYLOAD], 4);
      release_stamp(ch, release);
      fence_release(mem);
      if (!mem->write(mem->user, va, release, (data & SEMAPHORE_RELEASE_4BYTE) ? 4u : sizeof(release)))
        semaphore_fault(ch, "host", va, ch->host[HOST_SEMAPHORE_PAYLOAD]);
    }
    break; /* acquires are satisfied: work completes in order */
  case HOST_SYNCPOINT_OP:
    if ((data & SYNCPOINT_OP_INCREMENT) && mem->syncpoint_increment) {
      fence_release(mem);
      mem->syncpoint_increment(mem->user, SYNCPOINT_ID(data));
    }
    break;
  default:
    break;
  }
}

/* REPORT_SEMAPHORE (the 3D engine's, and the compute engine's releases):
 * semaphore is its address and payload registers. Releases write the
 * payload; counter reports write the counter. As one word, or {u64 payload
 * or counter, u64 timestamp}. Acquires are satisfied.
 *
 * Counters are not measured. Sample counts (ZPASS_PIXEL_CNT, occlusion
 * queries) grow by M3D_ZPASS_STEP with every report, so a query's
 * end - begin is always positive: everything tested is visible. Reading
 * 0 made MK8DX cull its track, stands and the player's kart. Other
 * counters read 0. */
#define M3D_REPORT_TYPE(op) (((op) >> 23) & 0x1Fu)
#define M3D_REPORT_ZPASS_PIXEL_CNT 0x02u
#define M3D_REPORT_ZPASS_PIXEL_CNT64 0x15u
#define M3D_ZPASS_STEP 0x10000u        /* "samples" per report: any visible amount */
/* Diagnostics: VOLAND_ZPASS_STEP=N reports N samples per query instead
 * (0: everything tested is hidden); VOLAND_LOG_ZPASS=N logs the first N
 * sample-count reports. */
#define M3D_ZPASS_LOG_DEFAULT 0u
static int64_t g_zpass_step = -1;
static uint32_t g_zpass_log_left;
static uint64_t zpass_step(void) {
  if (g_zpass_step < 0) {
    const char *v = getenv("VOLAND_ZPASS_STEP");
    g_zpass_step = v ? (int64_t)strtoull(v, NULL, 0) : (int64_t)M3D_ZPASS_STEP;
    const char *l = getenv("VOLAND_LOG_ZPASS");
    g_zpass_log_left = l ? (uint32_t)strtoul(l, NULL, 0) : M3D_ZPASS_LOG_DEFAULT;
  }
  return (uint64_t)g_zpass_step;
}
static void report_semaphore(Gpu_Channel *ch, const Gpu_Memory *mem, const uint32_t semaphore[3], uint32_t operation,
                             const char *engine) {
  const uint32_t op = operation & M3D_REPORT_OPERATION_MASK;
  if (op != M3D_REPORT_RELEASE && op != M3D_REPORT_COUNTER) return;
  const uint64_t va = addr40(semaphore[0], semaphore[1]);
  uint8_t release[SEMAPHORE_FOUR_WORD_BYTES];
  memset(release, 0, sizeof(release));
  if (op == M3D_REPORT_RELEASE) {
    memcpy(release, &semaphore[2], 4);
    fence_release(mem);
  }
  if (op == M3D_REPORT_COUNTER) {
    const uint32_t type = M3D_REPORT_TYPE(operation);
    if (type == M3D_REPORT_ZPASS_PIXEL_CNT || type == M3D_REPORT_ZPASS_PIXEL_CNT64) {
      ch->zpass_samples += zpass_step();
      memcpy(release, &ch->zpass_samples, sizeof(ch->zpass_samples));
      if (g_zpass_log_left) {
        g_zpass_log_left--;
        log_info("[gpu] zpass report type 0x%x at %llx (%s) = %llu", type, (unsigned long long)va,
                 (operation & M3D_REPORT_ONE_WORD) ? "one word" : "four words", (unsigned long long)ch->zpass_samples);
      }
    }
  }
  release_stamp(ch, release);
  if (!mem->write(mem->user, va, release, (operation & M3D_REPORT_ONE_WORD) ? 4u : sizeof(release)))
    semaphore_fault(ch, engine, va, semaphore[2]);
}

/* ------------------------------------------------------------------ */
/* Macro Method Expander.                                              */
/* ------------------------------------------------------------------ */

#define MME_REGS 8u
#define MME_STEP_LIMIT 0x100000u
#define MME_MAX_DEPTH 8u /* macros that call macros; one that calls itself would never end */
#define MME_OP_ALU 0u
#define MME_OP_ADD_IMMEDIATE 1u
#define MME_OP_MERGE 2u
#define MME_OP_BFE_LSL_IMMEDIATE 3u
#define MME_OP_BFE_LSL_REGISTER 4u
#define MME_OP_STATE 5u
#define MME_OP_BRANCH 7u
#define MME_METHOD_ADDRESS_MASK 0xFFFu
#define MME_METHOD_INCREMENT_SHIFT 12u
#define MME_METHOD_INCREMENT_MASK 0x3Fu

typedef struct Mme_Run {
  uint32_t r[MME_REGS]; /* r[0] reads as zero */
  uint32_t carry;
  uint32_t method;      /* word address of the next emit */
  uint32_t increment;
  bool has_method;
  const uint32_t *params;
  uint32_t param_count, param_next;
} Mme_Run;

static void engine3d_method(Gpu_Channel *ch, const Gpu_Memory *mem, uint32_t method, uint32_t data);
static void held_flush(Gpu_Channel *ch, const Gpu_Memory *mem);
static void constant_buffer_flush(Gpu_Channel *ch, const Gpu_Memory *mem);

/* How many 3D methods from each on only set their register (most words a
 * game sends, two or three to a header): they are stored without
 * engine3d_method's checks. All 0 until the first submission, and when the
 * fast paths are off. */
static uint16_t g_plain_run[GPU_3D_REGISTER_WORDS];
static bool g_fast_methods, g_fast_methods_ready;

/* `count` words for the methods from `method` on, all plain: stored as
 * engine3d_method does. */
static void plain_store(Gpu_Channel *ch, const Gpu_Memory *mem, uint32_t method, const uint32_t *words, uint32_t count) {
  held_flush(ch, mem);
  constant_buffer_flush(ch, mem);
  const uint32_t mode = ch->engine3d[M3D_MME_SHADOW_RAM_CONTROL] & M3D_SHADOW_MODE_MASK;
  uint32_t *regs = &ch->engine3d[method], *shadow = &ch->shadow3d[method];
  ch->ignored_methods += count; /* rendering state: the GPU worker's, later */
  if (mode < M3D_SHADOW_PASSTHROUGH) {
    for (uint32_t i = 0; i < count; i++) regs[i] = shadow[i] = words[i];
    return;
  }
  if (mode == M3D_SHADOW_REPLAY) words = shadow;
  for (uint32_t i = 0; i < count; i++) regs[i] = words[i];
}

static uint32_t mme_fetch(Mme_Run *m) { return m->param_next < m->param_count ? m->params[m->param_next++] : 0u; }

static void mme_store(Mme_Run *m, uint32_t reg, uint32_t value) {
  if (reg) m->r[reg] = value;
}

static uint32_t mme_mask(uint32_t size) { return size >= 32u ? 0xFFFFFFFFu : (1u << size) - 1u; }

static uint32_t mme_bfe_lsl(uint32_t value, uint32_t src_bit, uint32_t dst_bit, uint32_t size) {
  if (src_bit > 31u || dst_bit > 31u) return 0;
  return ((value >> src_bit) & mme_mask(size)) << dst_bit;
}

static int32_t mme_immediate(uint32_t insn) { return (int32_t)(insn >> 14 << 14) >> 14; } /* 18-bit signed */

static void mme_unknown(Gpu_Channel *ch, uint32_t insn) {
  if (!ch->mme_faults++) log_warn("[gpu] macro instruction %08x not implemented: its result is 0", insn);
}

/* The non-branch operations' result. */
static uint32_t mme_evaluate(Gpu_Channel *ch, Mme_Run *m, uint32_t insn) {
  const uint32_t x = m->r[(insn >> 11) & 7u], y = m->r[(insn >> 14) & 7u];
  const uint32_t src_bit = (insn >> 17) & 0x1Fu, size = (insn >> 22) & 0x1Fu, dst_bit = (insn >> 27) & 0x1Fu;
  switch (insn & 7u) {
  case MME_OP_ALU: {
    uint32_t result = 0;
    switch ((insn >> 17) & 0x1Fu) {
    case 0: result = x + y; m->carry = result < x; break;                 /* ADD */
    case 1: result = x + y + m->carry; m->carry = result < x; break;      /* ADDC */
    case 2: result = x - y; m->carry = result > x; break;                 /* SUB */
    case 3: result = x - y - m->carry; m->carry = result > x; break;      /* SUBB */
    case 8: result = x ^ y; break;
    case 9: result = x | y; break;
    case 10: result = x & y; break;
    case 11: result = x & ~y; break;
    case 12: result = ~(x & y); break;
    default: mme_unknown(ch, insn); break;
    }
    return result;
  }
  case MME_OP_ADD_IMMEDIATE: return x + (uint32_t)mme_immediate(insn);
  case MME_OP_MERGE: return (x & ~(mme_mask(size) << dst_bit)) | (((y >> src_bit) & mme_mask(size)) << dst_bit);
  case MME_OP_BFE_LSL_IMMEDIATE: return mme_bfe_lsl(y, x, dst_bit, size);
  case MME_OP_BFE_LSL_REGISTER: return mme_bfe_lsl(y, src_bit, x, size);
  case MME_OP_STATE: return ch->engine3d[(x + (uint32_t)mme_immediate(insn)) & (GPU_3D_REGISTER_WORDS - 1u)];
  default: mme_unknown(ch, insn); return 0;
  }
}

static void mme_set_method(Mme_Run *m, uint32_t value) {
  m->method = value & MME_METHOD_ADDRESS_MASK;
  m->increment = (value >> MME_METHOD_INCREMENT_SHIFT) & MME_METHOD_INCREMENT_MASK;
  m->has_method = true;
}

/* VOLAND_WATCH_METHOD=0xNNN (diagnostics): every write to that 3D method
 * is logged, and whether a macro emitted it. */
static int64_t g_watch_method = -2;
static bool g_watch_from_macro;

static void mme_emit(Gpu_Channel *ch, const Gpu_Memory *mem, Mme_Run *m, uint32_t value) {
  if (!m->has_method) return;
  if (g_plain_run[m->method]) {
    plain_store(ch, mem, m->method, &value, 1u);
  } else {
    g_watch_from_macro = true;
    engine3d_method(ch, mem, m->method, value);
    g_watch_from_macro = false;
  }
  m->method = (m->method + m->increment) & MME_METHOD_ADDRESS_MASK;
}

/* One instruction; returns the branch target (or -1). */
static int32_t mme_step(Gpu_Channel *ch, const Gpu_Memory *mem, Mme_Run *m, uint32_t insn, uint32_t ip) {
  if ((insn & 7u) == MME_OP_BRANCH) {
    const uint32_t value = m->r[(insn >> 11) & 7u];
    const bool not_zero = (insn >> 4) & 1u;
    if ((value != 0) == not_zero) return (int32_t)ip + mme_immediate(insn);
    return -1;
  }
  const uint32_t result = mme_evaluate(ch, m, insn), dst = (insn >> 8) & 7u;
  switch ((insn >> 4) & 7u) {
  case 0: mme_store(m, dst, mme_fetch(m)); break;                                     /* fetch */
  case 1: mme_store(m, dst, result); break;                                           /* move */
  case 2: mme_store(m, dst, result); mme_set_method(m, result); break;                /* move, set method */
  case 3: mme_store(m, dst, mme_fetch(m)); mme_emit(ch, mem, m, result); break;       /* fetch, send */
  case 4: mme_store(m, dst, result); mme_emit(ch, mem, m, result); break;             /* move, send */
  case 5: mme_store(m, dst, mme_fetch(m)); mme_set_method(m, result); break;          /* fetch, set method */
  case 6: mme_store(m, dst, result); mme_set_method(m, result); mme_emit(ch, mem, m, mme_fetch(m)); break;
  default:                                                                            /* set method, send bits */
    mme_store(m, dst, result);
    mme_set_method(m, result);
    mme_emit(ch, mem, m, (result >> MME_METHOD_INCREMENT_SHIFT) & MME_METHOD_INCREMENT_MASK);
    break;
  }
  return -1;
}

/* Runs macro `macro` with its parameters: r1 starts as the first, the
 * rest are fetched in order. Branches have a delay slot unless marked
 * no-delay; an exit executes the next instruction before stopping. */
static void mme_run(Gpu_Channel *ch, const Gpu_Memory *mem, uint32_t macro, const uint32_t *params, uint32_t count) {
  Mme_Run m;
  memset(&m, 0, sizeof(m));
  m.params = params;
  m.param_count = count;
  m.r[1] = mme_fetch(&m);
  uint32_t ip = ch->mme_start[macro % GPU_MME_MACROS];
  int32_t pending_target = -1; /* a delayed branch, taken after the slot */
  bool exiting = false;
  ch->mme_runs++;
  for (uint32_t steps = 0; steps < MME_STEP_LIMIT; steps++) {
    if (ip >= GPU_MME_CODE_WORDS) break;
    const uint32_t insn = ch->mme_code[ip];
    const bool end = (insn >> 7) & 1u, is_branch = (insn & 7u) == MME_OP_BRANCH;
    const int32_t target = mme_step(ch, mem, &m, insn, ip);
    if (exiting) return; /* that was the exit's delay slot */
    /* The delay slot of a taken branch cannot exit: deko3d's counted
     * loops put the exit-flagged write there and rely on it repeating
     * until the branch falls through. */
    const bool taken_branch_slot = pending_target >= 0;
    uint32_t next = ip + 1u;
    if (pending_target >= 0) { /* this instruction was a branch's delay slot */
      next = (uint32_t)pending_target;
      pending_target = -1;
    }
    if (target >= 0) {
      if ((insn >> 5) & 1u) next = (uint32_t)target; /* no delay slot */
      else pending_target = target;
    }
    /* An exit flag on a delayed branch (taken or not) is ignored. */
    const bool delayed_branch = is_branch && !((insn >> 5) & 1u);
    if (end && !delayed_branch && !taken_branch_slot) exiting = true;
    ip = next;
  }
  if (ip >= GPU_MME_CODE_WORDS) log_limit(LOG_LIMIT_MACRO, "macro %u runs past the %u words of macro code", macro, GPU_MME_CODE_WORDS);
  else log_limit(LOG_LIMIT_MACRO, "macro %u stopped after %u instructions", macro, MME_STEP_LIMIT);
  ch->mme_faults++;
}

void gpu_channel_flush_macro(Gpu_Channel *ch, const Gpu_Memory *mem) {
  if (!ch->mme_pending) return;
  ch->mme_pending = false;
  if (ch->mme_depth == MME_MAX_DEPTH) {
    log_limit(LOG_LIMIT_MACRO, "macro %u is left out: %u call each other already", ch->mme_macro, MME_MAX_DEPTH);
    ch->mme_faults++;
    return;
  }
  ch->mme_depth++;
  mme_run(ch, mem, ch->mme_macro, ch->mme_params, ch->mme_param_count);
  ch->mme_depth--;
}

/* CALL_MME_MACRO(j) starts collecting, CALL_MME_DATA(j) appends. */
static void macro_method(Gpu_Channel *ch, const Gpu_Memory *mem, uint32_t method, uint32_t data) {
  const uint32_t macro = (method - M3D_MACRO_FIRST) >> 1;
  if (((method - M3D_MACRO_FIRST) & 1u) == 0) {
    gpu_channel_flush_macro(ch, mem);
    ch->mme_pending = true;
    ch->mme_macro = macro;
    ch->mme_param_count = 0;
  } else if (!ch->mme_pending || ch->mme_macro != macro) {
    return; /* data without its call */
  }
  if (ch->mme_param_count < GPU_MME_MAX_PARAMS) {
    ch->mme_params[ch->mme_param_count++] = data;
    return;
  }
  log_limit(LOG_LIMIT_MACRO, "macro %u gets only its first %u parameters", macro, GPU_MME_MAX_PARAMS);
  ch->mme_faults++;
}

/* LOAD_CONSTANT_BUFFER(i): a word into the selected buffer at the load
 * offset, which then advances. */
/* The constant buffer words LOAD_CONSTANT_BUFFER collected, written. A
 * word at a time, the write (its translation, the renderer's check of
 * the constant buffers it holds) cost more than the data. */
static void constant_buffer_flush(Gpu_Channel *ch, const Gpu_Memory *mem) {
  if (!ch->cb_pending_count) return;
  if (!mem->write(mem->user, ch->cb_pending_va, ch->cb_pending, (uint64_t)ch->cb_pending_count * 4u)) ch->faults++;
  ch->cb_pending_count = 0;
}

static void constant_buffer_load(Gpu_Channel *ch, const Gpu_Memory *mem, uint32_t data) {
  const uint32_t offset = ch->engine3d[M3D_CB_LOAD_OFFSET];
  if (offset + 4u <= ch->engine3d[M3D_CB_SELECTOR_SIZE]) {
    const uint64_t va = addr40(ch->engine3d[M3D_CB_SELECTOR_ADDRESS_HI], ch->engine3d[M3D_CB_SELECTOR_ADDRESS_LO]) + offset;
    if (ch->cb_pending_count &&
        (ch->cb_pending_count == GPU_CB_PENDING_WORDS || va != ch->cb_pending_va + (uint64_t)ch->cb_pending_count * 4u))
      constant_buffer_flush(ch, mem);
    if (!ch->cb_pending_count) ch->cb_pending_va = va;
    ch->cb_pending[ch->cb_pending_count++] = data;
  }
  ch->engine3d[M3D_CB_LOAD_OFFSET] = offset + 4u;
}

/* LOAD_CONSTANT_BUFFER's words, `count` of them at once: as
 * constant_buffer_load would take them one by one. */
static void constant_buffer_load_run(Gpu_Channel *ch, const Gpu_Memory *mem, const uint32_t *words, uint32_t count) {
  const uint32_t size = ch->engine3d[M3D_CB_SELECTOR_SIZE];
  const uint64_t base = addr40(ch->engine3d[M3D_CB_SELECTOR_ADDRESS_HI], ch->engine3d[M3D_CB_SELECTOR_ADDRESS_LO]);
  uint32_t offset = ch->engine3d[M3D_CB_LOAD_OFFSET];
  while (count) {
    const uint32_t room = offset < size ? (size - offset) / 4u : 0u;
    if (!room) { /* past the end: dropped, the offset still moves */
      offset += count * 4u;
      break;
    }
    const uint64_t va = base + offset;
    if (ch->cb_pending_count &&
        (ch->cb_pending_count == GPU_CB_PENDING_WORDS || va != ch->cb_pending_va + (uint64_t)ch->cb_pending_count * 4u))
      constant_buffer_flush(ch, mem);
    if (!ch->cb_pending_count) ch->cb_pending_va = va;
    uint32_t n = GPU_CB_PENDING_WORDS - ch->cb_pending_count;
    if (n > room) n = room;
    if (n > count) n = count;
    memcpy(&ch->cb_pending[ch->cb_pending_count], words, (size_t)n * 4u);
    ch->cb_pending_count += n;
    words += n;
    count -= n;
    offset += n * 4u;
  }
  ch->engine3d[M3D_CB_LOAD_OFFSET] = offset;
}

/* ---- inline to memory ----------------------------------------------- */

/* The destination of an upload. */
static Dma_Surface i2m_surface(const Gpu_Channel *ch) {
  Dma_Surface s;
  memset(&s, 0, sizeof(s));
  s.base = addr40(ch->i2m[I2M_OFFSET_UPPER], ch->i2m[I2M_OFFSET]);
  s.pitch_linear = (ch->i2m[I2M_LAUNCH] & I2M_LAYOUT_PITCH) != 0;
  s.pitch = ch->i2m[I2M_PITCH];
  s.order = ch->i2m_order;
  s.width_bytes = ch->i2m[I2M_WIDTH];
  s.height = ch->i2m[I2M_HEIGHT];
  s.block_height_log2 = BLOCK_HEIGHT_LOG2(ch->i2m[I2M_BLOCK_SIZE]);
  s.block_depth_log2 = BLOCK_DEPTH_LOG2(ch->i2m[I2M_BLOCK_SIZE]);
  s.origin_x = ch->i2m[I2M_ORIGIN_X];
  s.origin_y = ch->i2m[I2M_ORIGIN_Y];
  surface_slice(&s, ch->i2m[I2M_LAYER]);
  return s;
}

static void i2m_method(Gpu_Channel *ch, const Gpu_Memory *mem, uint32_t index, uint32_t data) {
  if (index == I2M_DATA) {
    if (!ch->i2m_active) return;
    const uint32_t line_length = ch->i2m[I2M_LINE_LENGTH];
    const uint64_t total = (uint64_t)line_length * ch->i2m[I2M_LINE_COUNT];
    if (!line_length) {
      ch->i2m_active = false;
      return;
    }
    /* A whole word inside a line, as nearly all are: no byte of it ends the
     * line or the upload, so none needs its place worked out. */
    if (line_length <= GPU_LINE_BYTES && ch->i2m_line_fill + sizeof(data) < line_length && ch->i2m_received + sizeof(data) < total) {
      memcpy(ch->line + ch->i2m_line_fill, &data, sizeof(data));
      ch->i2m_line_fill += (uint32_t)sizeof(data);
      ch->i2m_received += sizeof(data);
      return;
    }
    for (uint32_t b = 0; b < 4u && ch->i2m_received < total; b++) {
      const uint32_t line = (uint32_t)(ch->i2m_received / line_length), at = (uint32_t)(ch->i2m_received % line_length);
      ch->line[ch->i2m_line_fill++] = (uint8_t)(data >> (8u * b));
      ch->i2m_received++;
      if (at + 1u < line_length && ch->i2m_line_fill < GPU_LINE_BYTES) continue;
      /* The line's end, or as much of a longer one as the buffer holds. */
      Dma_Surface dst = i2m_surface(ch);
      surface_advance(&dst, at + 1u - ch->i2m_line_fill);
      if (!surface_line(ch, mem, &dst, line, ch->line, ch->i2m_line_fill, true)) ch->faults++;
      ch->i2m_line_fill = 0;
    }
    if (ch->i2m_received >= total) {
      ch->i2m_active = false;
      ch->i2m_uploads++;
      /* Shader code and textures may have changed under the renderer. */
      if (mem->renderer) {
        raster3d_begin_submission(mem->renderer);
        const Dma_Surface dst = i2m_surface(ch);
        uint64_t first = 0;
        const uint64_t span = surface_range(&dst, ch->i2m[I2M_LINE_COUNT], line_length, &first);
        raster3d_sync_range(mem->renderer, mem, first, span, true);
      }
    }
    return;
  }
  ch->i2m[index] = data;
  if (index == I2M_LAUNCH) {
    const uint32_t lines = ch->i2m[I2M_LINE_COUNT], line_length = ch->i2m[I2M_LINE_LENGTH];
    ch->i2m_active = true;
    ch->i2m_received = 0;
    ch->i2m_line_fill = 0;
    ch->i2m_order = PITCH_PLAIN;
    Dma_Surface dst = i2m_surface(ch);
    dst.order = ch->i2m_order = pitch_order(mem, &dst, lines, line_length);
    log_debug("[gpu] i2m: -> %llx (%s) %u x %u lines", (unsigned long long)dst.base, surface_name(&dst), line_length, lines);
    surface_keep_drawn(mem, &dst, lines, line_length);
  }
}

static bool is_i2m_method(uint32_t method) { return method >= GPU_I2M_FIRST && method < GPU_I2M_FIRST + GPU_I2M_WORDS; }

/* Conditional rendering (SET_RENDER_ENABLE): whether draws and clears run
 * now. The condition compares the 64-bit payloads of one or two semaphore
 * reports in guest memory, read when the work executes. */
static bool render_enabled(Gpu_Channel *ch, const Gpu_Memory *mem) {
  const uint32_t mode = ch->engine3d[M3D_RENDER_ENABLE_C] & M3D_RENDER_ENABLE_MODE_MASK;
  if (mode == M3D_RENDER_ALWAYS) return true;
  if (mode == M3D_RENDER_NEVER) return false;
  const uint64_t va = addr40(ch->engine3d[M3D_RENDER_ENABLE_A], ch->engine3d[M3D_RENDER_ENABLE_B]);
  uint64_t payload[2] = {0, 0};
  if (!mem->read(mem->user, va, &payload[0], sizeof(payload[0])) ||
      !mem->read(mem->user, va + M3D_RENDER_SEMAPHORE_BYTES, &payload[1], sizeof(payload[1]))) {
    ch->faults++;
    return true;
  }
  switch (mode) {
  case M3D_RENDER_IF_NONZERO: return payload[0] != 0;
  case M3D_RENDER_IF_EQUAL: return payload[0] == payload[1];
  case M3D_RENDER_IF_NOT_EQUAL: return payload[0] != payload[1];
  default: return true;
  }
}

/* A draw held back while the next instances of it arrive: the guest makes
 * an instanced draw one instance at a time (a macro's BEGIN, draw, END),
 * thousands a frame outdoors in Pokemon Scarlet. Any method but those
 * issues it first, and nothing is held between submissions, which run one
 * at a time: one static is enough, and save states never see it. */
static struct {
  Raster3d_Draw draw;
  uint32_t instances; /* 0: nothing held */
} g_held;

static void held_flush(Gpu_Channel *ch, const Gpu_Memory *mem) {
  if (!g_held.instances) return;
  Raster3d_Draw draw = g_held.draw;
  draw.instances = g_held.instances;
  g_held.instances = 0;
  raster3d_draw(mem->renderer, ch->engine3d, &ch->bindings, mem, &draw);
}

/* The methods a held draw may wait through. */
static bool held_through(uint32_t method) {
  return method == M3D_BEGIN || method == M3D_END || method == M3D_DRAW_VERTEX_ARRAY || method == M3D_DRAW_VERTEX_ARRAY_FIRST ||
         method == M3D_DRAW_VERTEX_ARRAY_SUBSEQUENT || (method >= M3D_DRAW_INDEX_BUFFER && method <= M3D_DRAW_INDEX8_SUBSEQUENT);
}

/* VOLAND_MERGE_INSTANCES=0: every instance its own draw (measurement). */
static bool merge_instances(void) {
  static int on = -1;
  if (on < 0) {
    const char *v = getenv("VOLAND_MERGE_INSTANCES");
    on = v && !strcmp(v, "0") ? 0 : 1;
  }
  return on != 0;
}

static void run_draw(Gpu_Channel *ch, const Gpu_Memory *mem, Raster3d_Draw_Kind kind, uint32_t topology,
                     uint32_t first, uint32_t count, uint32_t index_size) {
  ch->draws++;
  /* Under a condition each draw reads it for itself. */
  const bool hold = kind != RASTER_DRAW_INLINE && (ch->engine3d[M3D_RENDER_ENABLE_C] & M3D_RENDER_ENABLE_MODE_MASK) == M3D_RENDER_ALWAYS &&
                    merge_instances();
  if (hold && g_held.instances && g_held.draw.kind == kind && g_held.draw.topology == topology && g_held.draw.first == first &&
      g_held.draw.count == count && g_held.draw.index_size == index_size &&
      ch->draw_instance == g_held.draw.instance + g_held.instances) {
    g_held.instances++;
    return;
  }
  held_flush(ch, mem);
  if (!render_enabled(ch, mem)) {
    ch->conditional_skips++;
    return;
  }
  if (!mem->renderer) return;
  Raster3d_Draw draw;
  memset(&draw, 0, sizeof(draw));
  draw.kind = kind;
  draw.topology = topology;
  draw.first = first;
  draw.count = count;
  draw.index_size = index_size;
  draw.instance = ch->draw_instance;
  draw.inline_indices = ch->inline_indices;
  if (hold) {
    g_held.draw = draw;
    g_held.instances = 1;
    return;
  }
  raster3d_draw(mem->renderer, ch->engine3d, &ch->bindings, mem, &draw);
}

static void inline_index(Gpu_Channel *ch, uint32_t index) {
  if (ch->inline_count < GPU_INLINE_INDICES) ch->inline_indices[ch->inline_count++] = index;
}

/* Clears, draws and the draw-time state that is not plain registers.
 * Returns true when `method` was one of them. */
static bool draw_method(Gpu_Channel *ch, const Gpu_Memory *mem, uint32_t method, uint32_t data) {
  if (method >= M3D_BIND_GROUP_CB && method < M3D_BIND_GROUP_CB + RASTER_BIND_GROUPS * M3D_BIND_GROUP_STRIDE &&
      (method - M3D_BIND_GROUP_CB) % M3D_BIND_GROUP_STRIDE == 0) {
    const uint32_t group = (method - M3D_BIND_GROUP_CB) / M3D_BIND_GROUP_STRIDE;
    const uint32_t slot = (data >> 4) & 0x1Fu;
    if (slot < SM_CBUF_SLOTS) {
      const bool valid = (data & 1u) != 0;
      ch->bindings.address[group][slot] =
          valid ? addr40(ch->engine3d[M3D_CB_SELECTOR_ADDRESS_HI], ch->engine3d[M3D_CB_SELECTOR_ADDRESS_LO]) : 0u;
      ch->bindings.size[group][slot] = valid ? ch->engine3d[M3D_CB_SELECTOR_SIZE] : 0u;
    }
    return true;
  }
  switch (method) {
  case M3D_BEGIN:
    ch->draw_topology = M3D_BEGIN_TOPOLOGY(data);
    if (M3D_BEGIN_INSTANCE(data) == 0) ch->draw_instance = 0;
    else if (M3D_BEGIN_INSTANCE(data) == 1) ch->draw_instance++;
    ch->inline_count = 0;
    return true;
  case M3D_END:
    if (ch->inline_count) run_draw(ch, mem, RASTER_DRAW_INLINE, ch->draw_topology, 0, ch->inline_count, 4);
    ch->inline_count = 0;
    return true;
  case M3D_DRAW_INLINE_INDEX:
    inline_index(ch, data);
    return true;
  case M3D_DRAW_INLINE_INDEX2X16:
    inline_index(ch, data & 0xFFFFu);
    inline_index(ch, data >> 16);
    return true;
  case M3D_DRAW_VERTEX_ARRAY:
    run_draw(ch, mem, RASTER_DRAW_ARRAYS, ch->draw_topology, ch->engine3d[M3D_VERTEX_ARRAY_START], data, 0);
    return true;
  case M3D_DRAW_VERTEX_ARRAY_FIRST:
  case M3D_DRAW_VERTEX_ARRAY_SUBSEQUENT:
    ch->draw_instance = method == M3D_DRAW_VERTEX_ARRAY_FIRST ? 0u : ch->draw_instance + 1u;
    run_draw(ch, mem, RASTER_DRAW_ARRAYS, M3D_COMPACT_TOPOLOGY(data), M3D_COMPACT_FIRST(data), M3D_COMPACT_COUNT(data), 0);
    return true;
  case M3D_DRAW_INDEX_BUFFER:
    run_draw(ch, mem, RASTER_DRAW_INDEXED, ch->draw_topology, ch->engine3d[M3D_INDEX_BUFFER_F], data,
             1u << (ch->engine3d[M3D_INDEX_BUFFER_E] & 3u));
    return true;
  case M3D_CLEAR_SURFACE:
    if (!render_enabled(ch, mem)) ch->conditional_skips++;
    else if (mem->renderer) raster3d_clear(mem->renderer, ch->engine3d, mem, data);
    return true;
  case M3D_RECTANGLE_DRAW:
    ch->draws++;
    if (!render_enabled(ch, mem)) ch->conditional_skips++;
    else if (mem->renderer) raster3d_draw_rectangle(mem->renderer, ch->engine3d, mem);
    return true;
  default:
    break;
  }
  if (method >= M3D_DRAW_INDEX32_FIRST && method <= M3D_DRAW_INDEX8_SUBSEQUENT) {
    const uint32_t k = method - M3D_DRAW_INDEX32_FIRST; /* 0-2 first (32/16/8), 3-5 subsequent */
    ch->draw_instance = k < 3u ? 0u : ch->draw_instance + 1u;
    static const uint32_t sizes[3] = {4, 2, 1};
    run_draw(ch, mem, RASTER_DRAW_INDEXED, M3D_COMPACT_TOPOLOGY(data), M3D_COMPACT_FIRST(data), M3D_COMPACT_COUNT(data),
             sizes[k % 3u]);
    return true;
  }
  return false;
}

static void watch_method_load(void) {
  if (g_watch_method != -2) return;
  const char *spec = getenv("VOLAND_WATCH_METHOD");
  g_watch_method = spec ? (int64_t)strtoul(spec, NULL, 0) : -1;
}

/* Whether engine3d_method or draw_method does more for it than store it. */
static bool method_acts(uint32_t method) {
  if (method < HOST_METHODS || method >= M3D_MACRO_FIRST || is_i2m_method(method) || held_through(method)) return true;
  if (method >= M3D_CB_LOAD_FIRST && method <= M3D_CB_LOAD_LAST) return true;
  if (method >= M3D_BIND_GROUP_CB && method < M3D_BIND_GROUP_CB + RASTER_BIND_GROUPS * M3D_BIND_GROUP_STRIDE) return true;
  switch (method) {
  case M3D_LOAD_MME_INSTRUCTION_RAM:
  case M3D_LOAD_MME_START_ADDRESS_RAM:
  case M3D_MME_SHADOW_RAM_CONTROL:
  case M3D_SYNCPT_ACTION:
  case M3D_REPORT_SEMAPHORE_D:
  case M3D_SET_FALCON04:
  case M3D_DRAW_INLINE_INDEX:
  case M3D_DRAW_INLINE_INDEX2X16:
  case M3D_RECTANGLE_DRAW:
  case M3D_CLEAR_SURFACE: return true;
  default: return false;
  }
}

void gpu_channel_fast_methods(bool on) {
  watch_method_load();
  g_fast_methods = on && g_watch_method < 0; /* a watched method is logged by the slow path */
  g_fast_methods_ready = true;
  uint16_t run = 0;
  for (uint32_t m = GPU_3D_REGISTER_WORDS; m-- > 0;) {
    run = g_fast_methods && !method_acts(m) ? (uint16_t)(run + 1u) : 0u;
    g_plain_run[m] = run;
  }
}

static void engine3d_method(Gpu_Channel *ch, const Gpu_Memory *mem, uint32_t method, uint32_t data) {
  method &= GPU_3D_REGISTER_WORDS - 1u;
  watch_method_load();
  if ((int64_t)method == g_watch_method)
    log_info("[gpu] method 0x%x = 0x%x%s", method, data, g_watch_from_macro ? " (from a macro)" : "");
  if (method >= M3D_MACRO_FIRST) {
    macro_method(ch, mem, method, data);
    return;
  }
  if (method != M3D_MME_SHADOW_RAM_CONTROL) {
    const uint32_t mode = ch->engine3d[M3D_MME_SHADOW_RAM_CONTROL] & M3D_SHADOW_MODE_MASK;
    if (mode < M3D_SHADOW_PASSTHROUGH) ch->shadow3d[method] = data;
    else if (mode == M3D_SHADOW_REPLAY) data = ch->shadow3d[method];
  }
  if (!held_through(method)) held_flush(ch, mem);
  if (method >= M3D_CB_LOAD_FIRST && method <= M3D_CB_LOAD_LAST) {
    constant_buffer_load(ch, mem, data);
    return;
  }
  constant_buffer_flush(ch, mem); /* (a macro's methods come here directly) */
  if (is_i2m_method(method)) {
    ch->engine3d[method] = data;
    i2m_method(ch, mem, method - GPU_I2M_FIRST, data);
    return;
  }
  if (method == M3D_LOAD_MME_INSTRUCTION_RAM) {
    const uint32_t at = ch->engine3d[M3D_LOAD_MME_INSTRUCTION_RAM_POINTER]++;
    if (at < GPU_MME_CODE_WORDS) ch->mme_code[at] = data;
    return;
  }
  if (method == M3D_LOAD_MME_START_ADDRESS_RAM) {
    const uint32_t at = ch->engine3d[M3D_LOAD_MME_START_ADDRESS_RAM_POINTER]++;
    if (at < GPU_MME_MACROS) ch->mme_start[at] = data;
    return;
  }
  ch->engine3d[method] = data;
  if (draw_method(ch, mem, method, data)) return;
  if (method == M3D_SYNCPT_ACTION) {
    if ((data & M3D_SYNCPT_INCREMENT) && mem->syncpoint_increment) {
      fence_release(mem);
      mem->syncpoint_increment(mem->user, M3D_SYNCPT_ID(data));
    }
  } else if (method == M3D_REPORT_SEMAPHORE_D) {
    report_semaphore(ch, mem, &ch->engine3d[M3D_REPORT_SEMAPHORE_A], data, "3D report");
  } else if (method == M3D_SET_FALCON04) {
    ch->engine3d[M3D_MME_SHADOW_SCRATCH0] = M3D_FALCON_DONE; /* none of those registers is kept */
  } else {
    ch->ignored_methods++; /* rendering state: the GPU worker's, later */
  }
}

/* SEND_SIGNALING_PCAS_B (schedule): the QMD SEND_PCAS_A names, run by
 * the renderer (gpu/compute.h). */
static void compute_launch(Gpu_Channel *ch, const Gpu_Memory *mem) {
  const uint64_t qmd_address = (uint64_t)ch->compute[COMPUTE_METHOD_SEND_PCAS_A] << COMPUTE_QMD_ADDRESS_SHIFT;
  uint32_t qmd[COMPUTE_QMD_WORDS];
  if (!mem->read(mem->user, qmd_address, qmd, sizeof(qmd))) {
    ch->faults++;
    return;
  }
  Compute_Launch launch;
  if (!compute_qmd_parse(qmd, &launch)) {
    log_debug("[gpu] compute QMD @%llx: nothing to run", (unsigned long long)qmd_address);
    return;
  }
  ch->compute_launches++;
  if (mem->renderer) raster3d_compute(mem->renderer, &launch, ch->compute, mem);
}

void gpu_channel_method(Gpu_Channel *ch, const Gpu_Memory *mem, uint32_t subchannel, uint32_t method, uint32_t data) {
  ch->methods++;
  subchannel &= GPU_SUBCHANNELS - 1u;
  if (ch->cb_pending_count && !(ch->subchannel_class[subchannel] == GPU_CLASS_3D && method >= M3D_CB_LOAD_FIRST &&
                                method <= M3D_CB_LOAD_LAST))
    constant_buffer_flush(ch, mem); /* every other method sees the words written */
  if (method < HOST_METHODS || ch->subchannel_class[subchannel] != GPU_CLASS_3D) {
    /* A macro's call has no end marker: this method, which is none of its
     * data, comes after what it draws or writes. */
    gpu_channel_flush_macro(ch, mem);
    held_flush(ch, mem);
  }
  if (method < HOST_METHODS) {
    host_method(ch, mem, subchannel, method, data);
    return;
  }
  if (ch->subchannel_class[subchannel] == GPU_CLASS_DMA && method < GPU_DMA_REGISTER_WORDS) {
    ch->dma[method] = data;
    if (method == DMA_LAUNCH) dma_launch(ch, mem, data);
    return;
  }
  if (ch->subchannel_class[subchannel] == GPU_CLASS_3D && method < GPU_3D_REGISTER_WORDS) {
    /* Any method that is not this call's data ends the call. */
    if (ch->mme_pending && method != M3D_MACRO_FIRST + 2u * ch->mme_macro + 1u) gpu_channel_flush_macro(ch, mem);
    engine3d_method(ch, mem, method, data);
    return;
  }
  const uint32_t cls = ch->subchannel_class[subchannel];
  if (cls == GPU_CLASS_2D && method < GPU_2D_REGISTER_WORDS) {
    ch->engine2d[method] = data;
    if (method == T2D_SRC_Y0_INT) t2d_blit(ch, mem);
    return;
  }
  if ((cls == GPU_CLASS_COMPUTE || cls == GPU_CLASS_I2M) && is_i2m_method(method)) {
    i2m_method(ch, mem, method - GPU_I2M_FIRST, data);
    return;
  }
  if (cls == GPU_CLASS_COMPUTE && method < COMPUTE_REGISTER_WORDS) {
    ch->compute[method] = data;
    if (method == COMPUTE_METHOD_SEND_SIGNALING_PCAS_B && (data & COMPUTE_PCAS_B_SCHEDULE)) compute_launch(ch, mem);
    if (method == COMPUTE_METHOD_REPORT_SEMAPHORE_D && (data & M3D_REPORT_OPERATION_MASK) == M3D_REPORT_RELEASE)
      report_semaphore(ch, mem, &ch->compute[COMPUTE_METHOD_REPORT_SEMAPHORE_A], data, "compute report");
    return;
  }
  log_debug("[gpu] ignored: class %04x method 0x%x = 0x%x", cls, method * 4u, data);
  ch->ignored_methods++;
}

/* ------------------------------------------------------------------ */
/* Pushbuffer decode.                                                  */
/* ------------------------------------------------------------------ */

/* Decodes one pushbuffer word; false once an END_PB_SEGMENT control entry
 * ends the segment (nothing after it in that GPFIFO entry is decoded). */
static bool decode_word(Gpu_Channel *ch, const Gpu_Memory *mem, Gpu_Decoder *d, uint32_t word) {
  if (d->remaining) {
    gpu_channel_method(ch, mem, d->subchannel, d->method, word);
    d->remaining--;
    if (d->op == OP_INCREMENTING) d->method++;
    else if (d->op == OP_INCREMENT_ONCE) d->op = OP_NON_INCREMENTING, d->method++;
    return true;
  }
  const uint32_t op = MH_OP(word);
  if (op == OP_END_PB_SEGMENT) return false;
  if ((op == 0u && MH_TERT_OP(word) == 0u) || op == OP_OLD_NON_INCREMENTING) {
    d->method = MH_OLD_METHOD(word);
    d->subchannel = MH_SUBCHANNEL(word);
    d->op = op == 0u ? OP_INCREMENTING : OP_NON_INCREMENTING;
    d->remaining = MH_OLD_COUNT(word);
    return true;
  }
  d->method = MH_METHOD(word);
  d->subchannel = MH_SUBCHANNEL(word);
  if (op == OP_IMMEDIATE) {
    gpu_channel_method(ch, mem, d->subchannel, d->method, MH_COUNT(word));
    return true;
  }
  if (op == OP_INCREMENTING || op == OP_NON_INCREMENTING || op == OP_INCREMENT_ONCE) {
    d->op = op;
    d->remaining = MH_COUNT(word);
  }
  /* Anything else (including 0: a NOP word) carries no data. */
  return true;
}

/* Data words of the decoder's method that need no per-word dispatch: plain
 * 3D methods in a row, constant buffer data, or a macro call's parameters.
 * Returns how many of `count` were taken (0: decode_word's turn). */
static uint32_t decode_run(Gpu_Channel *ch, const Gpu_Memory *mem, Gpu_Decoder *d, const uint32_t *words, uint32_t count) {
  const uint32_t method = d->method;
  if (!g_fast_methods || ch->subchannel_class[d->subchannel & (GPU_SUBCHANNELS - 1u)] != GPU_CLASS_3D ||
      method >= GPU_3D_REGISTER_WORDS || method < HOST_METHODS)
    return 0;
  if (count > d->remaining) count = d->remaining;
  const bool steps = d->op == OP_INCREMENTING;
  if (!steps && d->op != OP_NON_INCREMENTING) return 0;
  if (steps && g_plain_run[method]) {
    if (count > g_plain_run[method]) count = g_plain_run[method];
    gpu_channel_flush_macro(ch, mem); /* none of its data */
    if (ch->mme_pending) count = 1; /* it called another, which the next word ends */
    plain_store(ch, mem, method, words, count);
  } else if (method >= M3D_CB_LOAD_FIRST && method <= M3D_CB_LOAD_LAST) {
    if (steps && count > M3D_CB_LOAD_LAST + 1u - method) count = M3D_CB_LOAD_LAST + 1u - method;
    gpu_channel_flush_macro(ch, mem);
    const uint32_t mode = ch->engine3d[M3D_MME_SHADOW_RAM_CONTROL] & M3D_SHADOW_MODE_MASK;
    if (mode == M3D_SHADOW_REPLAY) words = &ch->shadow3d[method];
    if (mode == M3D_SHADOW_REPLAY || ch->mme_pending) count = 1; /* (as above) */
    held_flush(ch, mem);
    constant_buffer_load_run(ch, mem, words, count);
    if (mode < M3D_SHADOW_PASSTHROUGH) {
      if (steps) memcpy(&ch->shadow3d[method], words, (size_t)count * 4u);
      else ch->shadow3d[method] = words[count - 1u];
    }
  } else if (!steps && ch->mme_pending && method == M3D_MACRO_FIRST + 2u * ch->mme_macro + 1u &&
             count <= GPU_MME_MAX_PARAMS - ch->mme_param_count) {
    constant_buffer_flush(ch, mem);
    memcpy(&ch->mme_params[ch->mme_param_count], words, (size_t)count * 4u);
    ch->mme_param_count += count;
  } else {
    return 0;
  }
  ch->methods += count;
  if (steps) d->method += count;
  d->remaining -= count;
  return count;
}

/* decode_word over `count` words; false once a segment's end is met. */
static bool decode_words(Gpu_Channel *ch, const Gpu_Memory *mem, Gpu_Decoder *d, const uint32_t *words, uint32_t count) {
  for (uint32_t w = 0; w < count;) {
    if (d->remaining) {
      const uint32_t taken = decode_run(ch, mem, d, words + w, count - w);
      w += taken;
      if (taken) continue;
    } else if (MH_OP(words[w]) == OP_IMMEDIATE) { /* its data is in the header: half of all headers */
      const uint32_t method = MH_METHOD(words[w]), subchannel = MH_SUBCHANNEL(words[w]), data = MH_COUNT(words[w]);
      if (method < GPU_3D_REGISTER_WORDS && g_plain_run[method] && ch->subchannel_class[subchannel] == GPU_CLASS_3D) {
        gpu_channel_flush_macro(ch, mem);
        plain_store(ch, mem, method, &data, 1u);
        ch->methods++;
        d->method = method;
        d->subchannel = subchannel;
        w++;
        continue;
      }
    }
    if (!decode_word(ch, mem, d, words[w++])) return false;
  }
  return true;
}

uint32_t gpu_channel_entry_words(uint64_t entry) { return (uint32_t)((entry >> GP_LENGTH_SHIFT) & GP_LENGTH_MASK); }

bool gpu_channel_capture(const Gpu_Memory *mem, const uint64_t *entries, uint32_t count, uint32_t *out, uint32_t capacity) {
  uint32_t at = 0;
  for (uint32_t i = 0; i < count; i++) {
    const uint32_t words = gpu_channel_entry_words(entries[i]);
    if (words > capacity - at) return false;
    if (words && !mem->read(mem->user, entries[i] & GP_VA_MASK, out + at, (uint64_t)words * 4u)) return false;
    at += words;
  }
  return true;
}

/* Whether an entry of `words` words is the data the method before it still
 * lacks: an indirect draw's arguments, which stay where a compute program
 * writes them (Pokemon Scarlet's scenery: a macro call's header, then an
 * entry of exactly its 5 words). Otherwise the entry starts a fresh
 * method: NVN abandons a method that does not fit at the end of a command
 * memory chunk (its header and part of its data stay behind) and writes it
 * again, whole - so longer than what was lacking - at the start of the
 * next one. */
static bool entry_is_arguments(const Gpu_Decoder *d, uint32_t words) { return d->remaining && words == d->remaining; }

/* Arguments are read when their turn comes, not when they were captured:
 * a dispatch earlier in the same submission may have just written them. */
static void submit_arguments(Gpu_Channel *ch, const Gpu_Memory *mem, Gpu_Decoder *d, uint64_t va, uint32_t words) {
  constant_buffer_flush(ch, mem);
  held_flush(ch, mem);
  if (mem->renderer) raster3d_cpu_reads(mem->renderer, va, (uint64_t)words * 4u);
  for (uint32_t at = 0; at < words;) {
    const uint32_t n = words - at < GPU_FETCH_WORDS ? words - at : GPU_FETCH_WORDS;
    if (!mem->read(mem->user, va + (uint64_t)at * 4u, ch->fetch, (uint64_t)n * 4u)) {
      ch->faults++;
      return;
    }
    (void)decode_words(ch, mem, d, ch->fetch, n); /* data only: no segment ends in it */
    at += n;
  }
}

void gpu_channel_submit_words(Gpu_Channel *ch, const Gpu_Memory *mem, const uint64_t *entries, uint32_t count,
                              const uint32_t *captured, bool more) {
  if (!g_fast_methods_ready) gpu_channel_fast_methods(true);
  if (mem->renderer) raster3d_begin_submission(mem->renderer);
  const uint32_t *next = captured;
  Gpu_Decoder *d = &ch->decoder; /* as the submission's last piece left it */
  for (uint32_t i = 0; i < count; i++) {
    const uint64_t va = entries[i] & GP_VA_MASK;
    const uint32_t words = gpu_channel_entry_words(entries[i]);
    if (entry_is_arguments(d, words)) {
      submit_arguments(ch, mem, d, va, words);
      if (captured) next += words;
      continue;
    }
    memset(d, 0, sizeof(*d));
    if (captured) {
      (void)decode_words(ch, mem, d, next, words);
      next += words;
      continue;
    }
    for (uint32_t at = 0; at < words;) {
      const uint32_t n = words - at < GPU_FETCH_WORDS ? words - at : GPU_FETCH_WORDS;
      held_flush(ch, mem); /* its stream output may be these words */
      if (!mem->read(mem->user, va + (uint64_t)at * 4u, ch->fetch, (uint64_t)n * 4u)) {
        ch->faults++;
        break;
      }
      if (!decode_words(ch, mem, d, ch->fetch, n)) break; /* END_PB_SEGMENT: the rest of this entry is not decoded */
      at += n;
    }
  }
  if (!more) {
    gpu_channel_flush_macro(ch, mem);
    memset(d, 0, sizeof(*d));
  }
  constant_buffer_flush(ch, mem);
  held_flush(ch, mem);
  if (mem->renderer) raster3d_flush(mem->renderer, mem);
}

void gpu_channel_submit(Gpu_Channel *ch, const Gpu_Memory *mem, const uint64_t *entries, uint32_t count) {
  gpu_channel_submit_words(ch, mem, entries, count, NULL, false);
}

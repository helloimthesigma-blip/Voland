/**
 * Texture headers, samplers and texel decoding. See texture.h.
 */
#include "gpu/texture.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "common/log.h"
#include "gpu/astc.h"
#include "gpu/bc7.h"
#include "gpu/block_linear.h"

/* MW(hi:lo) field of the 256-bit header. */
static uint32_t mw(const uint32_t words[8], uint32_t lo, uint32_t n) {
  const uint32_t word = lo / 32u, bit = lo % 32u;
  uint64_t v = words[word];
  if (word + 1u < 8u) v |= (uint64_t)words[word + 1u] << 32;
  return (uint32_t)((v >> bit) & ((1ull << n) - 1ull));
}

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

static void view_levels(Tex_Header *h, uint32_t last_level);

#define LOD_CLAMP_ONE 256.0f /* 4.8 fixed point */

void tex_header_parse(const uint32_t words[8], Tex_Header *out) {
  memset(out, 0, sizeof(*out));
  memcpy(out->words, words, sizeof(out->words));
  out->format = mw(words, 0, 7);
  for (uint32_t c = 0; c < 4; c++) out->data_type[c] = (uint8_t)mw(words, 7u + 3u * c, 3);
  for (uint32_t c = 0; c < 4; c++) out->swizzle[c] = (uint8_t)mw(words, 19u + 3u * c, 3);
  const uint32_t version = mw(words, 85, 3);
  out->width = mw(words, 128, 16) + 1u;
  out->height = mw(words, 160, 16) + 1u;
  out->depth = mw(words, 176, 14) + 1u;
  out->type = (Tex_Type)mw(words, 151, 4);
  out->srgb = mw(words, 150, 1) != 0;
  out->normalized = mw(words, 191, 1) != 0;
  out->levels = mw(words, 124, 4) + 1u;
  switch (version) {
  case 3: /* block linear */
  case 4: /* block linear, colour key */
    out->layout = TEX_LAYOUT_BLOCK_LINEAR;
    out->address = ((uint64_t)mw(words, 41, 23) << 9) | ((uint64_t)mw(words, 64, 16) << 32);
    out->block_height_log2 = mw(words, 99, 3);
    out->block_depth_log2 = mw(words, 102, 3);
    out->tile_width_log2 = mw(words, 106, 3);
    break;
  case 2: /* pitch */
  case 1: /* pitch, colour key */
    out->layout = TEX_LAYOUT_PITCH;
    out->address = ((uint64_t)mw(words, 37, 27) << 5) | ((uint64_t)mw(words, 64, 16) << 32);
    out->pitch = mw(words, 96, 16) << 5;
    out->levels = 1;
    break;
  default: /* 1D buffer: a 32-bit width in halves (TEXHEAD_1D WIDTH_MINUS_ONE_BITS31TO16 @96, _BITS15TO0 @128) */
    out->layout = TEX_LAYOUT_BUFFER;
    out->address = (uint64_t)words[1] | ((uint64_t)mw(words, 64, 16) << 32);
    out->width = (mw(words, 96, 16) << 16 | mw(words, 128, 16)) + 1u;
    out->height = 1;
    out->depth = 1;
    out->levels = 1;
    break;
  }
  if (out->type == TEX_TYPE_1D || out->type == TEX_TYPE_1D_ARRAY || out->type == TEX_TYPE_1D_BUFFER) out->height = 1;
  if (out->type == TEX_TYPE_CUBE) out->depth = 6;
  if (out->type == TEX_TYPE_CUBE_ARRAY) out->depth *= 6u;
  /* Level 0's GOB block height is the header's, shrunk to the image as
   * every level's is (bl_level_bytes): a 512x512 ASTC 12x12 texture (6
   * GOBs of block rows) whose header says 16 GOBs is laid out in blocks
   * of 8 (Nine Sols' speech-bubble atlas read garbage past column 23). */
  if (out->layout == TEX_LAYOUT_BLOCK_LINEAR && out->type != TEX_TYPE_3D) {
    uint32_t bytes = 0, bw = 0, bh = 0;
    if (tex_format_info(out->format, &bytes, &bw, &bh)) {
      const uint32_t rows = (out->height + bh - 1u) / bh;
      const uint32_t gob_rows = (rows + BLOCK_LINEAR_GOB_HEIGHT - 1u) / BLOCK_LINEAR_GOB_HEIGHT;
      while (out->block_height_log2 > 0 && (1u << (out->block_height_log2 - 1u)) >= gob_rows) out->block_height_log2--;
    }
  }
  out->base_level = mw(words, 224, 4); /* RES_VIEW_MIN_MIP_LEVEL */
  if (out->layout == TEX_LAYOUT_BLOCK_LINEAR && out->levels > 1u) {
    out->min_lod = (float)mw(words, 236, 12) / LOD_CLAMP_ONE;
    view_levels(out, mw(words, 228, 4)); /* RES_VIEW_MAX_MIP_LEVEL */
  }
}

void tex_sampler_parse(const uint32_t words[8], Tex_Sampler *out) {
  memset(out, 0, sizeof(*out));
  out->wrap[0] = (uint8_t)(words[0] & 7u);
  out->wrap[1] = (uint8_t)((words[0] >> 3) & 7u);
  out->wrap[2] = (uint8_t)((words[0] >> 6) & 7u);
  out->depth_compare = ((words[0] >> 9) & 1u) != 0;
  out->compare_func = (uint8_t)((words[0] >> 10) & 7u);
  out->mag_filter = (uint8_t)(words[1] & 7u);
  out->min_filter = (uint8_t)((words[1] >> 4) & 3u);
  out->mip_filter = (uint8_t)((words[1] >> 6) & 3u);
  out->cube_interface = (uint8_t)((words[1] >> 8) & 3u);
  out->lod_bias = (float)((int32_t)(((words[1] >> 12) & 0x1fffu) << 19) >> 19) / 256.0f; /* signed 5.8 */
  out->min_lod = (float)(words[2] & 0xfffu) / 256.0f;                                    /* unsigned 4.8 */
  out->max_lod = (float)((words[2] >> 12) & 0xfffu) / 256.0f;
  for (uint32_t c = 0; c < 4; c++) out->border[c] = f32(words[4u + c]);
}

/* ---- formats ------------------------------------------------------ */

#define FMT_R32_G32_B32_A32 0x01u
#define FMT_R32_G32_B32 0x02u
#define FMT_R16_G16_B16_A16 0x03u
#define FMT_R32_G32 0x04u
#define FMT_X8B8G8R8 0x07u
#define FMT_A8B8G8R8 0x08u
#define FMT_A2B10G10R10 0x09u
#define FMT_R16_G16 0x0cu
#define FMT_G8R24 0x0du
#define FMT_G24R8 0x0eu
#define FMT_R32 0x0fu
#define FMT_BC6H_SF16 0x10u
#define FMT_BC6H_UF16 0x11u
#define FMT_A4B4G4R4 0x12u
#define FMT_A5B5G5R1 0x13u
#define FMT_A1B5G5R5 0x14u
#define FMT_B5G6R5 0x15u
#define FMT_B6G5R5 0x16u
#define FMT_BC7U 0x17u
#define FMT_G8R8 0x18u
#define FMT_R16 0x1bu
#define FMT_Y8_VIDEO 0x1cu
#define FMT_R8 0x1du
#define FMT_G4R4 0x1eu
#define FMT_E5B9G9R9 0x20u
#define FMT_BF10GF11RF11 0x21u
#define FMT_DXT1 0x24u
#define FMT_DXT23 0x25u
#define FMT_DXT45 0x26u
#define FMT_DXN1 0x27u
#define FMT_DXN2 0x28u
#define FMT_Z24S8 0x29u
#define FMT_X8Z24 0x2au
#define FMT_S8Z24 0x2bu
#define FMT_ZF32 0x2fu
#define FMT_ZF32_X24S8 0x30u
#define FMT_Z16 0x3au

#define ASTC_ERRORS_LOGGED 8u
#define ASTC_SUMMARIES_LOGGED 16u /* textures with error blocks summarized */
#define ASTC_SUMMARY_ROWS 8u      /* block rows whose first error column is listed */
static uint32_t g_astc_errors; /* diagnostics only: racy counts are fine */
static uint32_t g_astc_summaries;

typedef struct Format_Info {
  uint8_t format;
  uint8_t bytes;
  uint8_t bw, bh; /* block footprint: 1x1, 4x4 (BCn), ASTC sizes */
  uint8_t bits[4];
} Format_Info;

static const Format_Info k_formats[] = {
    {FMT_R32_G32_B32_A32, 16, 1, 1, {32, 32, 32, 32}}, {FMT_R32_G32_B32, 12, 1, 1, {32, 32, 32, 0}},
    {FMT_R16_G16_B16_A16, 8, 1, 1, {16, 16, 16, 16}}, {FMT_R32_G32, 8, 1, 1, {32, 32, 0, 0}},
    {FMT_X8B8G8R8, 4, 1, 1, {8, 8, 8, 0}}, {FMT_A8B8G8R8, 4, 1, 1, {8, 8, 8, 8}},
    {FMT_A2B10G10R10, 4, 1, 1, {10, 10, 10, 2}}, {FMT_R16_G16, 4, 1, 1, {16, 16, 0, 0}},
    {FMT_G8R24, 4, 1, 1, {24, 8, 0, 0}}, {FMT_G24R8, 4, 1, 1, {8, 24, 0, 0}}, {FMT_R32, 4, 1, 1, {32, 0, 0, 0}},
    {FMT_A4B4G4R4, 2, 1, 1, {4, 4, 4, 4}}, {FMT_A5B5G5R1, 2, 1, 1, {1, 5, 5, 5}}, {FMT_A1B5G5R5, 2, 1, 1, {5, 5, 5, 1}},
    {FMT_B5G6R5, 2, 1, 1, {5, 6, 5, 0}}, {FMT_B6G5R5, 2, 1, 1, {5, 5, 6, 0}}, {FMT_G8R8, 2, 1, 1, {8, 8, 0, 0}},
    {FMT_R16, 2, 1, 1, {16, 0, 0, 0}}, {FMT_Y8_VIDEO, 1, 1, 1, {8, 0, 0, 0}}, {FMT_R8, 1, 1, 1, {8, 0, 0, 0}},
    {FMT_G4R4, 1, 1, 1, {4, 4, 0, 0}}, {FMT_E5B9G9R9, 4, 1, 1, {0}}, {FMT_BF10GF11RF11, 4, 1, 1, {0}},
    {FMT_DXT1, 8, 4, 4, {0}}, {FMT_DXT23, 16, 4, 4, {0}}, {FMT_DXT45, 16, 4, 4, {0}}, {FMT_DXN1, 8, 4, 4, {0}},
    {FMT_DXN2, 16, 4, 4, {0}}, {FMT_BC7U, 16, 4, 4, {0}}, {FMT_BC6H_SF16, 16, 4, 4, {0}}, {FMT_BC6H_UF16, 16, 4, 4, {0}},
    {FMT_Z24S8, 4, 1, 1, {0}}, {FMT_X8Z24, 4, 1, 1, {0}}, {FMT_S8Z24, 4, 1, 1, {0}}, {FMT_ZF32, 4, 1, 1, {0}},
    {FMT_ZF32_X24S8, 8, 1, 1, {0}}, {FMT_Z16, 2, 1, 1, {0}},
    /* ASTC: 16-byte blocks of various footprints. */
    {0x40, 16, 4, 4, {0}}, {0x50, 16, 5, 4, {0}}, {0x41, 16, 5, 5, {0}}, {0x51, 16, 6, 5, {0}},
    {0x42, 16, 6, 6, {0}}, {0x55, 16, 8, 5, {0}}, {0x52, 16, 8, 6, {0}}, {0x44, 16, 8, 8, {0}},
    {0x56, 16, 10, 5, {0}}, {0x57, 16, 10, 6, {0}}, {0x53, 16, 10, 8, {0}}, {0x45, 16, 10, 10, {0}},
    {0x54, 16, 12, 10, {0}}, {0x46, 16, 12, 12, {0}},
};

static const Format_Info *format_info(uint32_t format) {
  for (uint32_t i = 0; i < sizeof(k_formats) / sizeof(k_formats[0]); i++)
    if (k_formats[i].format == format) return &k_formats[i];
  return NULL;
}

bool tex_format_info(uint32_t format, uint32_t *bytes_per_element, uint32_t *block_width, uint32_t *block_height) {
  const Format_Info *f = format_info(format);
  if (!f) return false;
  *bytes_per_element = f->bytes;
  *block_width = f->bw;
  *block_height = f->bh;
  return true;
}

static uint32_t max1(uint32_t v) { return v ? v : 1u; }

/* A block of 2^`log2` GOBs (or slices), shrunk as the hardware shrinks it
 * for a level only `extent` of them high (or deep). */
static uint32_t shrunk_block(uint32_t log2, uint32_t extent) {
  while (log2 > 0 && (1u << (log2 - 1u)) >= extent) log2--;
  return log2;
}

/* A row of `cols` blocks of texels in guest memory: padded to the header's
 * tile width (TEXHEAD_BL_TILE_WIDTH_IN_GOBS), a power of two of GOBs.
 * Octopath Traveler's pictures have 8: a 189 texel wide one of 4 bytes, 12
 * GOBs, lies in rows of 16. An image narrower than one tile is not padded:
 * its 512x512 texture's levels of 8, 4 and 2 GOBs, tiles of 16, take those. */
static uint32_t tex_row_bytes(const Tex_Header *h, const Format_Info *f, uint32_t cols) {
  const uint32_t tile = BLOCK_LINEAR_GOB_WIDTH << h->tile_width_log2, bytes = cols * f->bytes;
  const uint32_t unit = bytes > tile ? tile : BLOCK_LINEAR_GOB_WIDTH;
  return (bytes + unit - 1u) / unit * unit;
}

uint32_t tex_guest_row_bytes(const Tex_Header *h) {
  const Format_Info *f = format_info(h->format);
  return f ? tex_row_bytes(h, f, (h->width + f->bw - 1u) / f->bw) : 0u;
}

bool tex_tile_padded(const Tex_Header *h) {
  const Format_Info *f = format_info(h->format);
  if (!f || h->layout != TEX_LAYOUT_BLOCK_LINEAR) return false;
  const uint32_t cols = (h->width + f->bw - 1u) / f->bw;
  return tex_row_bytes(h, f, cols) != (cols * f->bytes + BLOCK_LINEAR_GOB_WIDTH - 1u) / BLOCK_LINEAR_GOB_WIDTH * BLOCK_LINEAR_GOB_WIDTH;
}

static uint32_t whole_gobs(uint32_t bytes) {
  return (bytes + BLOCK_LINEAR_GOB_WIDTH - 1u) / BLOCK_LINEAR_GOB_WIDTH * BLOCK_LINEAR_GOB_WIDTH;
}

bool tex_level_padded(const Tex_Header *h, uint32_t width, uint32_t row_bytes) {
  const Format_Info *f = format_info(h->format);
  return f && h->tile_width_log2 && h->layout == TEX_LAYOUT_BLOCK_LINEAR && row_bytes > whole_gobs((width + f->bw - 1u) / f->bw * f->bytes);
}

bool tex_padded_as_target(const Tex_Header *h, uint32_t width, uint32_t height, uint32_t row_bytes, uint32_t target_row_bytes,
                          uint32_t texel_bytes) {
  const Format_Info *f = format_info(h->format);
  if (!f || f->bw != 1u || f->bytes != texel_bytes) return false; /* no target holds texels of another size, or blocks */
  const bool one_row = height <= BLOCK_LINEAR_GOB_HEIGHT << h->block_height_log2;
  return target_row_bytes == row_bytes || (one_row && target_row_bytes == whole_gobs(width * f->bytes));
}

bool tex_tile_unsure(const Tex_Header *h) {
  if (!h->tile_width_log2 || h->layout != TEX_LAYOUT_BLOCK_LINEAR) return false;
  const Format_Info *f = format_info(h->format);
  if (!f) return false;
  /* The whole texture, from its words: a view's address counts the levels
   * before it (view_levels). */
  const bool volume = h->type == TEX_TYPE_3D, flat = h->type == TEX_TYPE_1D || h->type == TEX_TYPE_1D_ARRAY;
  const uint32_t width = mw(h->words, 128, 16) + 1u, height = flat ? 1u : mw(h->words, 160, 16) + 1u;
  const uint32_t depth = volume ? mw(h->words, 176, 14) + 1u : 1u, levels = mw(h->words, 124, 4) + 1u;
  const uint32_t block_rows = BLOCK_LINEAR_GOB_HEIGHT << mw(h->words, 99, 3), block_depth = volume ? 1u << mw(h->words, 102, 3) : 1u;
  const bool layered = tex_layer_count(h) > 1u;
  for (uint32_t level = 0; level < levels; level++) {
    const uint32_t cols = (max1(width >> level) + f->bw - 1u) / f->bw, rows = (max1(height >> level) + f->bh - 1u) / f->bh;
    const uint32_t slices = max1(depth >> level);
    if (tex_row_bytes(h, f, cols) == whole_gobs(cols * f->bytes)) continue; /* not padded */
    if (slices < block_depth) return true;
    if (rows <= block_rows && (layered || level + 1u < levels || slices > block_depth)) return true;
  }
  return false;
}

static uint64_t bl_level_bytes(const Tex_Header *h, const Format_Info *f, uint32_t level) {
  const uint32_t w = max1(h->width >> level), ht = max1(h->height >> level);
  const uint32_t cols = (w + f->bw - 1u) / f->bw, rows = (ht + f->bh - 1u) / f->bh;
  uint32_t bh = h->block_height_log2;
  const uint32_t gob_rows = (rows + BLOCK_LINEAR_GOB_HEIGHT - 1u) / BLOCK_LINEAR_GOB_HEIGHT;
  while (bh > 0 && (1u << (bh - 1u)) >= gob_rows) bh--;
  return block_linear_size(tex_row_bytes(h, f, cols), rows, bh);
}

static bool is_bl3d(const Tex_Header *h) { return h->type == TEX_TYPE_3D && h->layout == TEX_LAYOUT_BLOCK_LINEAR; }
static uint64_t bl3d_bytes(uint32_t width_bytes, uint32_t height, uint32_t depth, uint32_t bh_log2, uint32_t bd_log2);

/* The levels a texture header's RES_VIEW_MIN / MAX_MIP_LEVEL select of its
 * chain, which the GPU never reads outside: `base_level` becomes level 0 -
 * its address, size and (shrunk) block - and `last_level` the last
 * (texture streaming: Unity points at the full chain while only the small
 * levels are loaded; a probe or pyramid filtered level by level reads one
 * level through a view of it alone). Layers stay the whole chain apart. */
static void view_levels(Tex_Header *h, uint32_t last_level) {
  const Format_Info *f = format_info(h->format);
  const uint32_t base = h->base_level < h->levels ? h->base_level : 0u;
  if (!f) return;
  if (last_level >= h->levels || last_level < base) last_level = h->levels - 1u;
  if (!base && last_level == h->levels - 1u) return;
  if (tex_layer_count(h) > 1u) h->layer_stride = tex_layer_stride(h);
  uint64_t skip = 0;
  uint32_t bh = h->block_height_log2, bd = h->block_depth_log2;
  for (uint32_t level = 0; level < base; level++) {
    if (!is_bl3d(h)) {
      skip += bl_level_bytes(h, f, level);
      continue;
    }
    const uint32_t cols = (max1(h->width >> level) + f->bw - 1u) / f->bw, rows = (max1(h->height >> level) + f->bh - 1u) / f->bh;
    const uint32_t slices = max1(h->depth >> level);
    if (level) { /* level 0's block is the header's (tex_read_bytes) */
      bh = shrunk_block(bh, (rows + BLOCK_LINEAR_GOB_HEIGHT - 1u) / BLOCK_LINEAR_GOB_HEIGHT);
      bd = shrunk_block(bd, slices);
    }
    skip += bl3d_bytes(tex_row_bytes(h, f, cols), rows, slices, bh, bd);
  }
  h->address += skip;
  h->levels = last_level - base + 1u;
  if (!base) return;
  h->width = max1(h->width >> base);
  h->height = max1(h->height >> base);
  const uint32_t rows = (h->height + f->bh - 1u) / f->bh;
  h->block_height_log2 = shrunk_block(h->block_height_log2, (rows + BLOCK_LINEAR_GOB_HEIGHT - 1u) / BLOCK_LINEAR_GOB_HEIGHT);
  if (is_bl3d(h)) {
    h->depth = max1(h->depth >> base);
    h->block_depth_log2 = shrunk_block(h->block_depth_log2, h->depth);
  }
}

uint64_t tex_level0_bytes(const Tex_Header *h) {
  const Format_Info *f = format_info(h->format);
  if (!f) return 0;
  const uint32_t cols = (h->width + f->bw - 1u) / f->bw, rows = (h->height + f->bh - 1u) / f->bh;
  switch (h->layout) {
  case TEX_LAYOUT_BLOCK_LINEAR: return bl_level_bytes(h, f, 0);
  case TEX_LAYOUT_PITCH: return (uint64_t)h->pitch * rows;
  default: return (uint64_t)cols * f->bytes;
  }
}

uint64_t tex_layer_stride(const Tex_Header *h) {
  const Format_Info *f = format_info(h->format);
  if (!f) return 0;
  if (h->layout != TEX_LAYOUT_BLOCK_LINEAR) return tex_level0_bytes(h);
  if (h->layer_stride) return h->layer_stride;
  uint64_t total = 0;
  for (uint32_t level = 0; level < h->levels && level < 16u; level++) total += bl_level_bytes(h, f, level);
  const uint64_t align = (uint64_t)BLOCK_LINEAR_GOB_BYTES << h->block_height_log2;
  return (total + align - 1u) / align * align;
}

static uint32_t layer_count(const Tex_Header *h) {
  switch (h->type) {
  case TEX_TYPE_1D_ARRAY:
  case TEX_TYPE_2D_ARRAY:
  case TEX_TYPE_CUBE:
  case TEX_TYPE_CUBE_ARRAY:
  case TEX_TYPE_3D: /* slices decode like layers; sampling filters between them */
    return h->depth;
  default:
    return 1;
  }
}

/* 3D block-linear: blocks of one GOB across, 2^block_height GOBs down and
 * 2^block_depth slices deep, in x, then y, then z order; inside a block
 * the GOBs go down y first, then through the slices. */
static uint64_t bl3d_offset(uint32_t xb, uint32_t y, uint32_t z, uint32_t width_bytes, uint32_t height,
                            uint32_t bh_log2, uint32_t bd_log2) {
  const uint32_t gobs_x = (width_bytes + BLOCK_LINEAR_GOB_WIDTH - 1u) / BLOCK_LINEAR_GOB_WIDTH;
  const uint32_t bh = 1u << bh_log2, bd = 1u << bd_log2, block_rows = BLOCK_LINEAR_GOB_HEIGHT * bh;
  const uint32_t blocks_y = (height + block_rows - 1u) / block_rows;
  const uint64_t block_bytes = (uint64_t)BLOCK_LINEAR_GOB_BYTES * bh * bd;
  const uint64_t block = xb / BLOCK_LINEAR_GOB_WIDTH + (uint64_t)gobs_x * (y / block_rows + (uint64_t)blocks_y * (z / bd));
  const uint32_t gob = (z % bd) * bh + (y % block_rows) / BLOCK_LINEAR_GOB_HEIGHT;
  return block * block_bytes + (uint64_t)gob * BLOCK_LINEAR_GOB_BYTES +
         block_linear_offset(xb % BLOCK_LINEAR_GOB_WIDTH, y % BLOCK_LINEAR_GOB_HEIGHT, BLOCK_LINEAR_GOB_WIDTH, 0);
}

static uint64_t bl3d_bytes(uint32_t width_bytes, uint32_t height, uint32_t depth, uint32_t bh_log2, uint32_t bd_log2) {
  const uint32_t gobs_x = (width_bytes + BLOCK_LINEAR_GOB_WIDTH - 1u) / BLOCK_LINEAR_GOB_WIDTH;
  const uint32_t bh = 1u << bh_log2, bd = 1u << bd_log2, block_rows = BLOCK_LINEAR_GOB_HEIGHT * bh;
  const uint32_t blocks_y = (height + block_rows - 1u) / block_rows, blocks_z = (depth + bd - 1u) / bd;
  return (uint64_t)gobs_x * blocks_y * blocks_z * BLOCK_LINEAR_GOB_BYTES * bh * bd;
}

#define BL3D_RUN_BYTES 16u /* contiguous bytes of a GOB row */

uint64_t tex_read_bytes(const Tex_Header *h) {
  if (is_bl3d(h)) {
    const Format_Info *f = format_info(h->format);
    if (!f) return 0;
    const uint32_t cols = (h->width + f->bw - 1u) / f->bw, rows = (h->height + f->bh - 1u) / f->bh;
    return bl3d_bytes(tex_row_bytes(h, f, cols), rows, h->depth, h->block_height_log2, h->block_depth_log2);
  }
  const uint32_t layers = layer_count(h);
  return tex_layer_stride(h) * (layers - 1u) + tex_level0_bytes(h);
}

static bool block_is_zero(const uint8_t *block) {
  for (uint32_t i = 0; i < ASTC_BLOCK_BYTES; i++)
    if (block[i]) return false;
  return true;
}

uint32_t tex_layer_count(const Tex_Header *h) { return is_bl3d(h) ? 1u : layer_count(h); }

bool tex_level_layout(const Tex_Header *h, uint32_t level, Tex_Level_Layout *out) {
  const Format_Info *f = format_info(h->format);
  if (!f || level >= h->levels || is_bl3d(h)) return false;
  memset(out, 0, sizeof(*out));
  out->width = max1(h->width >> level);
  out->height = max1(h->height >> level);
  out->cols = (out->width + f->bw - 1u) / f->bw;
  out->rows = (out->height + f->bh - 1u) / f->bh;
  out->element_bytes = f->bytes;
  if (h->layout == TEX_LAYOUT_BLOCK_LINEAR) {
    for (uint32_t k = 0; k < level; k++) out->offset += bl_level_bytes(h, f, k);
    uint32_t bh = h->block_height_log2;
    const uint32_t gob_rows = (out->rows + BLOCK_LINEAR_GOB_HEIGHT - 1u) / BLOCK_LINEAR_GOB_HEIGHT;
    while (bh > 0 && (1u << (bh - 1u)) >= gob_rows) bh--; /* as bl_level_bytes */
    out->block_linear = true;
    out->block_height_log2 = bh;
    out->row_bytes = tex_row_bytes(h, f, out->cols);
    return true;
  }
  if (h->layout != TEX_LAYOUT_PITCH || level != 0) return false; /* pitch textures have one level */
  out->pitch = h->pitch;
  return true;
}

/* 8-bit UNORM formats sampled through an RGBA8 copy. */
static bool expands_to_rgba8(const Tex_Header *h) {
  uint32_t comps;
  switch (h->format) {
  case FMT_R8: comps = 1; break;
  case FMT_G8R8: comps = 2; break;
  case FMT_A8B8G8R8: comps = 4; break;
  case FMT_X8B8G8R8: comps = 3; break;
  default: return false;
  }
  if (h->srgb) return false;
  for (uint32_t c = 0; c < comps; c++)
    if (h->data_type[c] != TEX_DATA_UNORM) return false;
  return true;
}

/* Two-channel or one-channel blocks holding signed values. */
static bool bc_is_snorm(const Tex_Header *h) {
  return (h->format == FMT_DXN1 || h->format == FMT_DXN2) && h->data_type[0] == TEX_DATA_SNORM;
}

static bool is_bc6h(uint32_t format) { return format == FMT_BC6H_SF16 || format == FMT_BC6H_UF16; }

#define RGBA16F_TEXEL_BYTES 8u
static uint32_t expanded_texel_bytes(const Tex_Header *h) { return is_bc6h(h->format) ? RGBA16F_TEXEL_BYTES : 4u; }

uint64_t tex_decoded_bytes(const Tex_Header *h) {
  const Format_Info *f = format_info(h->format);
  if (!f) return 0;
  const uint32_t layers = layer_count(h);
  const uint32_t cols = (h->width + f->bw - 1u) / f->bw, rows = (h->height + f->bh - 1u) / f->bh;
  const uint64_t linear = (uint64_t)cols * f->bytes * rows * layers;
  if (f->bw == 1u && !expands_to_rgba8(h)) return linear;
  /* Expanded RGBA8 (BC6H: RGBA16F) plus the linear compressed staging. */
  return (uint64_t)h->width * h->height * expanded_texel_bytes(h) * layers + linear;
}

/* ---- BCn ---------------------------------------------------------- */

static void rgb565(uint32_t v, uint8_t out[3]) {
  const uint32_t r = (v >> 11) & 31u, g = (v >> 5) & 63u, b = v & 31u;
  out[0] = (uint8_t)((r << 3) | (r >> 2));
  out[1] = (uint8_t)((g << 2) | (g >> 4));
  out[2] = (uint8_t)((b << 3) | (b >> 2));
}

/* BC1 colour block -> 16 RGBA texels. */
static void bc1_colors(const uint8_t *block, bool force_four, uint8_t out[][4]) {
  const uint32_t c0 = block[0] | (block[1] << 8), c1 = block[2] | (block[3] << 8);
  uint8_t pal[4][4];
  rgb565(c0, pal[0]);
  rgb565(c1, pal[1]);
  pal[0][3] = pal[1][3] = 255;
  if (c0 > c1 || force_four) {
    for (uint32_t c = 0; c < 3; c++) {
      pal[2][c] = (uint8_t)((2u * pal[0][c] + pal[1][c]) / 3u);
      pal[3][c] = (uint8_t)((pal[0][c] + 2u * pal[1][c]) / 3u);
    }
    pal[2][3] = pal[3][3] = 255;
  } else {
    for (uint32_t c = 0; c < 3; c++) {
      pal[2][c] = (uint8_t)((pal[0][c] + pal[1][c]) / 2u);
      pal[3][c] = 0;
    }
    pal[2][3] = 255;
    pal[3][3] = 0;
  }
  const uint32_t bits = block[4] | (block[5] << 8) | (block[6] << 16) | ((uint32_t)block[7] << 24);
  for (uint32_t i = 0; i < 16u; i++) memcpy(out[i], pal[(bits >> (2u * i)) & 3u], 4);
}

/* BC4-style 8-byte alpha/red block -> 16 values. */
static void bc4_values(const uint8_t *block, uint8_t out[16]) {
  const uint32_t a0 = block[0], a1 = block[1];
  uint32_t pal[8];
  pal[0] = a0;
  pal[1] = a1;
  if (a0 > a1) {
    for (uint32_t i = 1; i < 7u; i++) pal[i + 1u] = ((7u - i) * a0 + i * a1) / 7u;
  } else {
    for (uint32_t i = 1; i < 5u; i++) pal[i + 1u] = ((5u - i) * a0 + i * a1) / 5u;
    pal[6] = 0;
    pal[7] = 255;
  }
  uint64_t bits = 0;
  for (uint32_t i = 0; i < 6u; i++) bits |= (uint64_t)block[2u + i] << (8u * i);
  for (uint32_t i = 0; i < 16u; i++) out[i] = (uint8_t)pal[(bits >> (3u * i)) & 7u];
}

/* The signed form (BC4/BC5 SNORM): two's-complement endpoints, -128
 * standing for -127, and the six-value mode's extremes -127 and 127. The
 * values come out as the bytes of signed 8-bit texels. */
#define BC4_SNORM_MIN (-127)
#define BC4_SNORM_MAX 127
static void bc4_values_signed(const uint8_t *block, uint8_t out[16]) {
  int32_t a0 = (int8_t)block[0], a1 = (int8_t)block[1];
  if (a0 < BC4_SNORM_MIN) a0 = BC4_SNORM_MIN;
  if (a1 < BC4_SNORM_MIN) a1 = BC4_SNORM_MIN;
  int32_t pal[8];
  pal[0] = a0;
  pal[1] = a1;
  if (a0 > a1) {
    for (int32_t i = 1; i < 7; i++) pal[i + 1] = ((7 - i) * a0 + i * a1) / 7;
  } else {
    for (int32_t i = 1; i < 5; i++) pal[i + 1] = ((5 - i) * a0 + i * a1) / 5;
    pal[6] = BC4_SNORM_MIN;
    pal[7] = BC4_SNORM_MAX;
  }
  uint64_t bits = 0;
  for (uint32_t i = 0; i < 6u; i++) bits |= (uint64_t)block[2u + i] << (8u * i);
  for (uint32_t i = 0; i < 16u; i++) out[i] = (uint8_t)(int8_t)pal[(bits >> (3u * i)) & 7u];
}

static void decode_bc_block(uint32_t format, bool snorm, const uint8_t *block, uint8_t out[][4]) {
  void (*const red_values)(const uint8_t *, uint8_t[16]) = snorm ? bc4_values_signed : bc4_values;
  uint8_t v[16];
  switch (format) {
  case FMT_DXT1:
    bc1_colors(block, false, out);
    break;
  case FMT_DXT23:
    bc1_colors(block + 8, true, out);
    for (uint32_t i = 0; i < 16u; i++) {
      const uint32_t a = (block[i / 2u] >> ((i % 2u) * 4u)) & 0xfu;
      out[i][3] = (uint8_t)(a * 17u);
    }
    break;
  case FMT_DXT45:
    bc1_colors(block + 8, true, out);
    bc4_values(block, v);
    for (uint32_t i = 0; i < 16u; i++) out[i][3] = v[i];
    break;
  case FMT_DXN1:
    red_values(block, v);
    for (uint32_t i = 0; i < 16u; i++) {
      out[i][0] = v[i];
      out[i][1] = out[i][2] = 0;
      out[i][3] = 255;
    }
    break;
  case FMT_DXN2:
    red_values(block, v);
    for (uint32_t i = 0; i < 16u; i++) out[i][0] = v[i];
    red_values(block + 8, v);
    for (uint32_t i = 0; i < 16u; i++) {
      out[i][1] = v[i];
      out[i][2] = 0;
      out[i][3] = 255;
    }
    break;
  case FMT_BC7U:
    bc7_decode_block(block, out);
    break;
  default: /* BC6H and others: unsupported - magenta marks it */
    for (uint32_t i = 0; i < 16u; i++) {
      out[i][0] = 255;
      out[i][1] = 0;
      out[i][2] = 255;
      out[i][3] = 255;
    }
    break;
  }
}

bool tex_decoded_desc(const Tex_Header *h, Tex_Image *out) {
  memset(out, 0, sizeof(*out));
  const Format_Info *f = format_info(h->format);
  if (!f) return false;
  out->header = *h;
  out->width = h->width;
  out->height = h->height;
  out->layers = layer_count(h);
  const bool expand = expands_to_rgba8(h);
  if (f->bw == 1u && !expand) {
    out->format = h->format;
    out->bytes_per_texel = f->bytes;
  } else if (is_bc6h(h->format)) { /* HDR blocks: half-float RGBA texels */
    out->format = FMT_R16_G16_B16_A16;
    out->bytes_per_texel = RGBA16F_TEXEL_BYTES;
    for (uint32_t c = 0; c < 4u; c++) out->header.data_type[c] = TEX_DATA_FLOAT;
  } else {
    out->format = FMT_A8B8G8R8;
    out->bytes_per_texel = 4;
    out->rgba8 = expand;
    if (!expand) { /* blocks */
      const bool snorm = bc_is_snorm(h);
      for (uint32_t c = 0; c < 4u; c++) out->header.data_type[c] = TEX_DATA_UNORM;
      if (snorm) out->header.data_type[0] = out->header.data_type[1] = TEX_DATA_SNORM; /* blue 0, alpha 255: UNORM */
      out->rgba8 = !h->srgb && !snorm;
    }
  }
  out->row_bytes = h->width * out->bytes_per_texel;
  out->layer_bytes = (uint64_t)out->row_bytes * h->height;
  return true;
}

bool tex_decode(const Tex_Header *h, const uint8_t *raw, uint8_t *dst, Tex_Image *out) {
  if (!tex_decoded_desc(h, out)) return false;
  const Format_Info *f = format_info(h->format);
  const uint32_t layers = out->layers;
  const uint32_t cols = (h->width + f->bw - 1u) / f->bw, rows = (h->height + f->bh - 1u) / f->bh;
  const uint32_t row_bytes = cols * f->bytes;
  const uint64_t linear_layer = (uint64_t)row_bytes * rows;
  const uint64_t stride = tex_layer_stride(h);
  const bool expand = expands_to_rgba8(h);
  uint8_t *linear =
      (f->bw == 1u && !expand) ? dst : dst + (uint64_t)h->width * h->height * expanded_texel_bytes(h) * layers;
  for (uint32_t layer = 0; layer < layers; layer++) {
    const uint8_t *src = raw + stride * layer;
    uint8_t *to = linear + linear_layer * layer;
    if (is_bl3d(h)) { /* slice `layer` of a 3D block-linear texture, 16 bytes (a GOB run) at a time */
      for (uint32_t y = 0; y < rows; y++)
        for (uint32_t xb = 0; xb < row_bytes; xb += BL3D_RUN_BYTES) {
          const uint32_t n = row_bytes - xb < BL3D_RUN_BYTES ? row_bytes - xb : BL3D_RUN_BYTES;
          memcpy(to + (uint64_t)y * row_bytes + xb,
                 raw + bl3d_offset(xb, y, layer, tex_row_bytes(h, f, cols), rows, h->block_height_log2, h->block_depth_log2), n);
        }
      continue;
    }
    switch (h->layout) {
    case TEX_LAYOUT_BLOCK_LINEAR:
      block_linear_to_pitch_wide(src, to, row_bytes, row_bytes, tex_row_bytes(h, f, cols), rows, h->block_height_log2, 0);
      break;
    case TEX_LAYOUT_PITCH:
      for (uint32_t y = 0; y < rows; y++) memcpy(to + (uint64_t)y * row_bytes, src + (uint64_t)y * h->pitch, row_bytes);
      break;
    default:
      memcpy(to, src, row_bytes);
      break;
    }
  }
  out->texels = dst;
  out->valid = true;
  if (expand) {
    const uint32_t bpp = f->bytes;
    for (uint32_t layer = 0; layer < layers; layer++) {
      const uint8_t *from = linear + linear_layer * layer;
      uint8_t *to = dst + (uint64_t)h->width * h->height * 4u * layer;
      for (uint64_t i = 0; i < (uint64_t)h->width * h->height; i++) {
        const uint8_t *p = from + i * bpp;
        uint8_t *q = to + i * 4u;
        q[0] = p[0];
        q[1] = bpp > 1u ? p[1] : 0u;
        q[2] = bpp > 2u ? p[2] : 0u;
        q[3] = (bpp > 3u && h->format != FMT_X8B8G8R8) ? p[3] : 255u;
      }
    }
    return true;
  }
  if (f->bw == 1u) return true;
  if (is_bc6h(h->format)) { /* HDR blocks: half-float RGBA texels */
    const uint32_t out_row = h->width * RGBA16F_TEXEL_BYTES;
    for (uint32_t layer = 0; layer < layers; layer++) {
      const uint8_t *blocks = linear + linear_layer * layer;
      uint8_t *texels = dst + (uint64_t)out_row * h->height * layer;
      for (uint32_t by = 0; by < rows; by++)
        for (uint32_t bx = 0; bx < cols; bx++) {
          uint16_t px[BC7_TEXELS][4];
          bc6h_decode_block(blocks + (uint64_t)by * row_bytes + (uint64_t)bx * f->bytes, h->format == FMT_BC6H_SF16, px);
          for (uint32_t i = 0; i < BC7_TEXELS; i++) {
            const uint32_t x = bx * f->bw + i % f->bw, y = by * f->bh + i / f->bw;
            if (x >= h->width || y >= h->height) continue;
            memcpy(texels + (uint64_t)y * out_row + (uint64_t)x * RGBA16F_TEXEL_BYTES, px[i], RGBA16F_TEXEL_BYTES);
          }
        }
    }
    return true;
  }
  /* Expand blocks to A8B8G8R8 (signed red/green for BC4/BC5 SNORM). */
  const uint32_t out_row = h->width * 4u;
  const bool bc_snorm = bc_is_snorm(h);
  const bool astc = f->bytes == ASTC_BLOCK_BYTES && h->format >= 0x40u;
  /* Error blocks per texture (diagnostics): how many, and where each of
   * the first rows starts going bad - a partial upload stops at one
   * offset, a wrong row width fails the same column on every row. */
  uint32_t astc_bad = 0;
  int32_t astc_first_bad[ASTC_SUMMARY_ROWS];
  for (uint32_t r = 0; r < ASTC_SUMMARY_ROWS; r++) astc_first_bad[r] = -1;
  for (uint32_t layer = 0; layer < layers; layer++) {
    const uint8_t *blocks = linear + linear_layer * layer;
    uint8_t *texels = dst + (uint64_t)out_row * h->height * layer;
    for (uint32_t by = 0; by < rows; by++) {
      for (uint32_t bx = 0; bx < cols; bx++) {
        uint8_t px[ASTC_MAX_FOOTPRINT * ASTC_MAX_FOOTPRINT][4];
        const uint8_t *block = blocks + (uint64_t)by * row_bytes + (uint64_t)bx * f->bytes;
        if (astc && block_is_zero(block)) {
          /* Untouched texture memory (Nine Sols' speech-bubble atlas leaves
           * its unused space all zero, and samples it): transparent black,
           * not the error colour - the game shows nothing there on the
           * console. */
          memset(px, 0, sizeof(px));
        } else if (astc) {
          const bool decoded = astc_decode_block(block, f->bw, f->bh, h->srgb, px);
          if (!decoded) {
            astc_bad++;
            if (layer == 0 && by < ASTC_SUMMARY_ROWS && astc_first_bad[by] < 0) astc_first_bad[by] = (int32_t)bx;
          }
          if (!decoded && g_astc_errors < ASTC_ERRORS_LOGGED) {
            g_astc_errors++;
            log_warn("[gpu] ASTC %ux%u block at (%u,%u) of %ux%u @%llx (base level %u, TIC w7 %08x) decodes to the error colour: "
                     "%02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x",
                     f->bw, f->bh, bx, by, h->width, h->height, (unsigned long long)h->address, h->base_level, h->words[7], block[0], block[1], block[2], block[3], block[4],
                     block[5], block[6], block[7], block[8], block[9], block[10], block[11], block[12], block[13],
                     block[14], block[15]);
          }
        } else {
          decode_bc_block(h->format, bc_snorm, block, px);
        }
        for (uint32_t i = 0; i < (uint32_t)f->bw * f->bh; i++) {
          const uint32_t x = bx * f->bw + i % f->bw, y = by * f->bh + i / f->bw;
          if (x >= h->width || y >= h->height) continue;
          memcpy(texels + (uint64_t)y * out_row + (uint64_t)x * 4u, px[i], 4);
        }
      }
    }
  }
  if (astc_bad && g_astc_summaries < ASTC_SUMMARIES_LOGGED) {
    g_astc_summaries++;
    char rows_text[ASTC_SUMMARY_ROWS * 8u];
    uint32_t at = 0;
    for (uint32_t r = 0; r < ASTC_SUMMARY_ROWS && r < rows; r++)
      at += (uint32_t)snprintf(rows_text + at, sizeof(rows_text) - at, " %d", astc_first_bad[r]);
    log_warn("[gpu] ASTC %ux%u texture %ux%u @%llx: %u of %u blocks are errors; first bad column per row:%s "
             "(TIC %08x %08x %08x %08x %08x %08x %08x %08x)",
             f->bw, f->bh, h->width, h->height, (unsigned long long)h->address, astc_bad, rows * cols * layers, rows_text,
             h->words[0], h->words[1], h->words[2], h->words[3], h->words[4], h->words[5], h->words[6], h->words[7]);
  }
  return true;
}

/* ---- texel decode ------------------------------------------------- */

static float half_to_float(uint32_t h) {
  const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu;
  float v;
  if (exp == 0) v = ldexpf((float)mant, -24);
  else if (exp == 31) v = mant ? NAN : INFINITY;
  else v = ldexpf((float)(mant | 0x400u), (int)exp - 25);
  return sign ? -v : v;
}

static float small_float(uint32_t v, uint32_t mant_bits) {
  const uint32_t exp = v >> mant_bits, mant = v & ((1u << mant_bits) - 1u);
  if (exp == 0) return ldexpf((float)mant, -14 - (int)mant_bits);
  if (exp == 31) return mant ? NAN : INFINITY;
  return ldexpf((float)(mant | (1u << mant_bits)), (int)exp - 15 - (int)mant_bits);
}

static float srgb_to_linear(float c) {
  if (c <= 0.04045f) return c / 12.92f;
  return powf((c + 0.055f) / 1.055f, 2.4f);
}

static uint32_t extract_bits(const uint8_t *texel, uint32_t bit, uint32_t n) {
  uint64_t v = 0;
  const uint32_t first = bit / 8u, last = (bit + n + 7u) / 8u;
  for (uint32_t i = first; i < last && i - first < 8u; i++) v |= (uint64_t)texel[i] << (8u * (i - first));
  v >>= bit % 8u;
  return n >= 32u ? (uint32_t)v : (uint32_t)(v & ((1ull << n) - 1ull));
}

static uint32_t convert_component(uint32_t v, uint32_t bits, uint32_t type) {
  switch (type) {
  case TEX_DATA_SNORM:
  case TEX_DATA_SNORM_FORCE_FP16: {
    const int32_t s = bits >= 32u ? (int32_t)v : (int32_t)(v << (32u - bits)) >> (32u - bits);
    const float m = (float)((1ull << (bits - 1u)) - 1u);
    float f = (float)s / m;
    return u32f(f < -1.0f ? -1.0f : f);
  }
  case TEX_DATA_SINT:
    return bits >= 32u ? v : (uint32_t)((int32_t)(v << (32u - bits)) >> (32u - bits));
  case TEX_DATA_UINT:
    return v;
  case TEX_DATA_FLOAT:
    if (bits == 32u) return v;
    if (bits == 16u) return u32f(half_to_float(v));
    return 0;
  default: /* UNORM */
    return u32f(bits >= 32u ? (float)((double)v / 4294967295.0) : (float)v / (float)((1u << bits) - 1u));
  }
}

void tex_decode_texel(uint32_t format, const uint8_t data_type[4], bool srgb, const uint8_t *texel, uint32_t out[4]) {
  out[0] = out[1] = out[2] = 0;
  out[3] = u32f(1.0f);
  switch (format) {
  case FMT_BF10GF11RF11: {
    const uint32_t v = extract_bits(texel, 0, 32);
    out[0] = u32f(small_float(v & 0x7ffu, 6));
    out[1] = u32f(small_float((v >> 11) & 0x7ffu, 6));
    out[2] = u32f(small_float((v >> 22) & 0x3ffu, 5));
    return;
  }
  case FMT_E5B9G9R9: {
    const uint32_t v = extract_bits(texel, 0, 32);
    const float scale = ldexpf(1.0f, (int)(v >> 27) - 15 - 9);
    out[0] = u32f((float)(v & 0x1ffu) * scale);
    out[1] = u32f((float)((v >> 9) & 0x1ffu) * scale);
    out[2] = u32f((float)((v >> 18) & 0x1ffu) * scale);
    return;
  }
  case FMT_Z24S8:
    /* R typed UINT: R is the stencil byte, G the depth, as the bits lie
     * (Pokemon Scarlet's lighting); otherwise depth first. */
    if (data_type[0] == TEX_DATA_UINT) {
      out[0] = extract_bits(texel, 0, 8);
      out[1] = u32f((float)(extract_bits(texel, 8, 24)) / 16777215.0f);
      return;
    }
    out[0] = u32f((float)(extract_bits(texel, 8, 24)) / 16777215.0f);
    out[1] = extract_bits(texel, 0, 8);
    return;
  case FMT_S8Z24:
  case FMT_X8Z24:
    out[0] = u32f((float)(extract_bits(texel, 0, 24)) / 16777215.0f);
    out[1] = extract_bits(texel, 24, 8);
    return;
  case FMT_ZF32:
  case FMT_ZF32_X24S8:
    out[0] = extract_bits(texel, 0, 32);
    return;
  case FMT_Z16:
    out[0] = u32f((float)extract_bits(texel, 0, 16) / 65535.0f);
    return;
  default:
    break;
  }
  const Format_Info *f = format_info(format);
  if (!f || f->bw != 1u) {
    static uint32_t warned[8]; /* diagnostics: the first formats seen, racy is fine */
    bool seen = false;
    for (uint32_t i = 0; i < 8u && warned[i] && !seen; i++) seen = warned[i] == format + 1u;
    for (uint32_t i = 0; i < 8u && !seen; i++)
      if (!warned[i]) {
        warned[i] = format + 1u;
        log_warn("[gpu] texel format 0x%x unsupported: sampled as magenta", format);
        break;
      }
    out[0] = out[2] = u32f(1.0f); /* magenta: unsupported */
    return;
  }
  uint32_t bit = 0;
  for (uint32_t c = 0; c < 4; c++) {
    const uint32_t n = f->bits[c];
    if (n == 0) continue;
    out[c] = convert_component(extract_bits(texel, bit, n), n, data_type[c]);
    bit += n;
  }
  if (format == FMT_X8B8G8R8) out[3] = u32f(1.0f);
  if (srgb) {
    for (uint32_t c = 0; c < 3; c++)
      if (data_type[c] == TEX_DATA_UNORM) out[c] = u32f(srgb_to_linear(f32(out[c])));
  }
}

/* ---- texel stores (SUST) ------------------------------------------ */

static uint32_t float_to_half(float f) {
  uint32_t x;
  memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = x & 0x7fffffu;
  if (((x >> 23) & 0xffu) == 0xffu) return sign | 0x7c00u | (mant ? 0x200u : 0u); /* Inf, NaN */
  if (exp >= 31) return sign | 0x7c00u;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant |= 0x800000u;
    const uint32_t shift = (uint32_t)(14 - exp);
    uint32_t h = mant >> shift;
    if ((mant >> (shift - 1u)) & 1u) h++; /* round half up */
    return sign | h;
  }
  uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
  if (mant & 0x1000u) h++; /* round half up (carries into the exponent) */
  return h;
}

/* small_float's inverse: 5 exponent bits, no sign. As GL converts (4.6,
 * 2.3.4.3): negatives to 0, infinity and NaN kept, a finite value past the
 * largest to the largest; between two, the nearest. */
static uint32_t float_to_small(float f, uint32_t mant_bits) {
  const uint32_t infinity = 0x1fu << mant_bits, largest = infinity - 1u;
  if (f != f) return infinity | (1u << (mant_bits - 1u));
  if (!(f > 0.0f)) return 0;
  if (isinf(f)) return infinity;
  int exp = 0;
  (void)frexpf(f, &exp);              /* f = m * 2^exp, m in [0.5, 1) */
  exp = exp - 1 < -14 ? -14 : exp - 1; /* below 2^-14: subnormal, 2^-14's spacing */
  if (exp > 15) return largest;
  /* f in units of its last place; the leading 1 of a normal one (or a
   * carry of the rounding) counts the exponent up. */
  const uint32_t units = (uint32_t)(ldexpf(f, (int)mant_bits - exp) + 0.5f);
  const uint32_t v = ((uint32_t)(exp + 14) << mant_bits) + units;
  return v > largest ? largest : v;
}

static uint32_t encode_component(uint32_t v, uint32_t bits, uint32_t type) {
  const uint32_t max = bits >= 32u ? 0xffffffffu : (1u << bits) - 1u;
  switch (type) {
  case TEX_DATA_FLOAT:
    return bits == 32u ? v : bits == 16u ? float_to_half(f32(v)) : 0u;
  case TEX_DATA_UNORM:
  case TEX_DATA_UNORM_FORCE_FP16: {
    float f = f32(v);
    f = f != f ? 0.0f : f < 0.0f ? 0.0f : f > 1.0f ? 1.0f : f;
    return (uint32_t)(f * (float)max + 0.5f);
  }
  case TEX_DATA_SNORM:
  case TEX_DATA_SNORM_FORCE_FP16: {
    float f = f32(v);
    f = f != f ? 0.0f : f < -1.0f ? -1.0f : f > 1.0f ? 1.0f : f;
    const float scale = (float)(max >> 1);
    return (uint32_t)(int32_t)(f * scale + (f < 0.0f ? -0.5f : 0.5f)) & max;
  }
  case TEX_DATA_SINT: {
    const int32_t lo = bits >= 32u ? INT32_MIN : -(int32_t)(1u << (bits - 1u)), hi = (int32_t)(max >> 1);
    const int32_t i = (int32_t)v;
    return (uint32_t)(i < lo ? lo : i > hi ? hi : i) & max;
  }
  default: /* UINT */
    return v > max ? max : v;
  }
}

bool tex_encode_texel(uint32_t format, const uint8_t data_type[4], const uint32_t in[4], uint32_t mask, uint8_t *out,
                      uint8_t *write_mask) {
  const Format_Info *f = format_info(format);
  if (!f || f->bw != 1u || f->bytes > 16u) return false;
  if (format == FMT_BF10GF11RF11) {
    static const uint8_t shift[3] = {0, 11, 22}, mant_bits[3] = {6, 6, 5};
    uint32_t v = 0, keep = 0;
    for (uint32_t c = 0; c < 3u; c++) {
      if (!((mask >> c) & 1u)) continue;
      v |= float_to_small(f32(in[c]), mant_bits[c]) << shift[c];
      keep |= ((0x20u << mant_bits[c]) - 1u) << shift[c];
    }
    memcpy(out, &v, sizeof(v));
    memcpy(write_mask, &keep, sizeof(keep));
    return true;
  }
  uint32_t bit = 0, defined = 0;
  for (uint32_t c = 0; c < 4u; c++) defined += f->bits[c];
  if (!defined) return false; /* shared-exponent and depth formats: not stored */
  memset(out, 0, f->bytes);
  memset(write_mask, 0, f->bytes);
  for (uint32_t c = 0; c < 4u; c++) {
    const uint32_t n = f->bits[c];
    if (!n) continue;
    if ((mask >> c) & 1u) {
      const uint32_t v = encode_component(in[c], n, data_type[c]);
      for (uint32_t b = 0; b < n; b++) {
        const uint32_t at = bit + b;
        out[at / 8u] |= (uint8_t)(((v >> b) & 1u) << (at % 8u));
        write_mask[at / 8u] |= (uint8_t)(1u << (at % 8u));
      }
    }
    bit += n;
  }
  return true;
}

void tex_load_texel(const Tex_Header *h, const uint8_t *texel, uint32_t out[4]) {
  const Format_Info *f = format_info(h->format);
  tex_decode_texel(h->format, h->data_type, false, texel, out);
  const bool is_int = h->data_type[0] == TEX_DATA_SINT || h->data_type[0] == TEX_DATA_UINT;
  if (f && f->bits[0] && !f->bits[3] && is_int) out[3] = 1u;
}

bool tex_texel_address(const Tex_Header *h, uint32_t x, uint32_t y, uint32_t z, uint64_t *offset, uint32_t *bytes) {
  const Format_Info *f = format_info(h->format);
  if (!f || f->bw != 1u || x >= h->width || y >= h->height || z >= h->depth) return false;
  *bytes = f->bytes;
  const uint32_t row_bytes = h->width * f->bytes;
  if (h->layout == TEX_LAYOUT_PITCH) {
    *offset = (uint64_t)y * h->pitch + (uint64_t)x * f->bytes;
    return true;
  }
  if (h->layout != TEX_LAYOUT_BLOCK_LINEAR) {
    *offset = ((uint64_t)z * h->height + y) * row_bytes + (uint64_t)x * f->bytes;
    return true;
  }
  const uint32_t guest_row = tex_row_bytes(h, f, h->width);
  if (h->type == TEX_TYPE_3D) {
    *offset = bl3d_offset(x * f->bytes, y, z, guest_row, h->height, h->block_height_log2, h->block_depth_log2);
    return true;
  }
  *offset = (uint64_t)z * tex_layer_stride(h) + bl3d_offset(x * f->bytes, y, 0, guest_row, h->height, h->block_height_log2, 0);
  return true;
}

/* ---- sampling ----------------------------------------------------- */

#define WRAP_REPEAT 0u
#define WRAP_MIRROR 1u
#define WRAP_CLAMP_TO_EDGE 2u
#define WRAP_BORDER 3u
#define WRAP_CLAMP_OGL 4u
#define WRAP_MIRROR_ONCE_CLAMP_TO_EDGE 5u
#define WRAP_MIRROR_ONCE_BORDER 6u
#define WRAP_MIRROR_ONCE_CLAMP_OGL 7u

/* Returns -1 for "border". */
static int32_t wrap_index(int32_t i, int32_t size, uint32_t mode) {
  switch (mode) {
  case WRAP_REPEAT: {
    int32_t m = i % size;
    return m < 0 ? m + size : m;
  }
  case WRAP_MIRROR: {
    const int32_t period = size * 2;
    int32_t m = i % period;
    if (m < 0) m += period;
    return m < size ? m : period - 1 - m;
  }
  case WRAP_BORDER:
    return (i < 0 || i >= size) ? -1 : i;
  case WRAP_MIRROR_ONCE_BORDER: {
    const int32_t m = i < 0 ? -1 - i : i;
    return m >= size ? -1 : m;
  }
  case WRAP_MIRROR_ONCE_CLAMP_TO_EDGE:
  case WRAP_MIRROR_ONCE_CLAMP_OGL: {
    const int32_t m = i < 0 ? -1 - i : i;
    return m >= size ? size - 1 : m;
  }
  default: /* clamp to edge / clamp (OGL) */
    return i < 0 ? 0 : (i >= size ? size - 1 : i);
  }
}

static bool is_integer_type(uint32_t type) { return type == TEX_DATA_SINT || type == TEX_DATA_UINT; }

/* One texel (unswizzled), honouring the border. */
/* byte -> [0,1] for RGBA8 texels */
static float g_unorm8_table[256];
static bool g_tables_ready;

void tex_init_tables(void) {
  if (g_tables_ready) return;
  for (uint32_t i = 0; i < 256u; i++) g_unorm8_table[i] = (float)i / 255.0f;
  g_tables_ready = true;
}

static const float *unorm8_table(void) {
  tex_init_tables(); /* raster3d_init runs this before samplers go parallel */
  return g_unorm8_table;
}

static void texel_at(const Tex_Image *img, const Tex_Sampler *s, int32_t x, int32_t y, uint32_t layer, uint32_t out[4]) {
  const int32_t wx = wrap_index(x, (int32_t)img->width, s ? s->wrap[0] : WRAP_CLAMP_TO_EDGE);
  const int32_t wy = wrap_index(y, (int32_t)img->height, s ? s->wrap[1] : WRAP_CLAMP_TO_EDGE);
  if (wx < 0 || wy < 0) {
    for (uint32_t c = 0; c < 4; c++) out[c] = u32f(s ? s->border[c] : 0.0f);
    return;
  }
  if (layer >= img->layers) layer = img->layers - 1u;
  const uint8_t *p = img->texels + img->layer_bytes * layer + (uint64_t)wy * img->row_bytes +
                     (uint64_t)wx * img->bytes_per_texel;
  if (img->rgba8) {
    const float *table = unorm8_table();
    for (uint32_t c = 0; c < 4u; c++) out[c] = u32f(table[p[c]]);
    return;
  }
  tex_decode_texel(img->format, img->header.data_type, img->header.srgb && img->format == img->header.format, p, out);
  if (img->header.srgb && img->format != img->header.format) { /* expanded BCn */
    for (uint32_t c = 0; c < 3; c++) out[c] = u32f(srgb_to_linear(f32(out[c])));
  }
}

static uint32_t swizzle_one(const uint32_t texel[4], uint32_t source) {
  switch (source) {
  case TEX_SOURCE_R: return texel[0];
  case TEX_SOURCE_G: return texel[1];
  case TEX_SOURCE_B: return texel[2];
  case TEX_SOURCE_A: return texel[3];
  case TEX_SOURCE_ONE_INT: return 1u;
  case TEX_SOURCE_ONE_FLOAT: return u32f(1.0f);
  default: return 0;
  }
}

static void apply_swizzle(const Tex_Image *img, const uint32_t texel[4], uint32_t out[4]) {
  const uint8_t *sw = img->header.swizzle;
  if (sw[0] == TEX_SOURCE_R && sw[1] == TEX_SOURCE_G && sw[2] == TEX_SOURCE_B && sw[3] == TEX_SOURCE_A) {
    memcpy(out, texel, 4u * sizeof(uint32_t)); /* the common identity */
    return;
  }
  for (uint32_t c = 0; c < 4; c++) out[c] = swizzle_one(texel, sw[c]);
}

bool tex_format_unorm_depth(uint32_t format) {
  return format == FMT_Z16 || format == FMT_Z24S8 || format == FMT_X8Z24 || format == FMT_S8Z24;
}

/* The compare's reference (tex_format_unorm_depth: clamped). */
static float compare_ref(const Tex_Image *img, float dref) {
  return tex_format_unorm_depth(img->header.format) ? fminf(fmaxf(dref, 0.0f), 1.0f) : dref;
}

static bool compare(uint32_t func, float ref, float value) {
  switch (func & 7u) {
  case 0: return false;
  case 1: return ref < value;
  case 2: return ref == value;
  case 3: return ref <= value;
  case 4: return ref > value;
  case 5: return ref != value;
  case 6: return ref >= value;
  default: return true;
  }
}

/* Cube direction -> face (layer offset) and 2D coordinates in [0,1]. */
static uint32_t cube_face(const float c[3], float *s, float *t) {
  const float ax = fabsf(c[0]), ay = fabsf(c[1]), az = fabsf(c[2]);
  float sc, tc, ma;
  uint32_t face;
  if (ax >= ay && ax >= az) {
    face = c[0] >= 0 ? 0u : 1u;
    ma = ax;
    sc = c[0] >= 0 ? -c[2] : c[2];
    tc = -c[1];
  } else if (ay >= az) {
    face = c[1] >= 0 ? 2u : 3u;
    ma = ay;
    sc = c[0];
    tc = c[1] >= 0 ? c[2] : -c[2];
  } else {
    face = c[2] >= 0 ? 4u : 5u;
    ma = az;
    sc = c[2] >= 0 ? c[0] : -c[0];
    tc = -c[1];
  }
  if (ma == 0.0f) ma = 1.0f;
  *s = 0.5f * (sc / ma + 1.0f);
  *t = 0.5f * (tc / ma + 1.0f);
  return face;
}

/* The inverse of cube_face: the direction of (sc, tc) in [-1, 1] on `face`. */
static void cube_direction(uint32_t face, float sc, float tc, float c[3]) {
  const float d[6][3] = {{1.0f, -tc, -sc}, {-1.0f, -tc, sc}, {sc, 1.0f, tc}, {sc, -1.0f, -tc}, {sc, -tc, 1.0f}, {-sc, -tc, -1.0f}};
  memcpy(c, d[face], sizeof(d[face]));
}

/* A texel coordinate as an integer, saturated well inside int32 so the
 * +1 of a bilinear tap and the wrap arithmetic cannot overflow; NaN is 0.
 * (A shader's huge or NaN coordinates once overflowed x0 + 1 past the
 * bounds check below and read far outside the texture.) */
#define TEXEL_COORD_LIMIT 1073741824.0f /* 2^30 */
static int32_t texel_coord(float f) {
  if (!(f == f)) return 0;
  if (f > TEXEL_COORD_LIMIT) return (int32_t)TEXEL_COORD_LIMIT;
  if (f < -TEXEL_COORD_LIMIT) return -(int32_t)TEXEL_COORD_LIMIT;
  return (int32_t)f;
}

/* A sampling coordinate as the hardware sees it: converted to fixed point,
 * NaN becomes 0 and infinities saturate. A NaN or infinite coordinate still
 * fetches a texel; here NaN would also make the bilinear weights NaN
 * (x - floorf(x)), and the sample NaN. TOTK's Zora's Domain splash
 * particles sample with NaN coordinates (a matrix lookup past the emitter's
 * one matrix) and kept the NaN sample in particle memory: white slabs. */
static float sample_coord(float f) {
  if (!(f == f)) return 0.0f;
  if (f > TEXEL_COORD_LIMIT) return TEXEL_COORD_LIMIT;
  if (f < -TEXEL_COORD_LIMIT) return -TEXEL_COORD_LIMIT;
  return f;
}

static void resolve_coords(const Tex_Image *img, const float coords[3], float layer, float *u, float *v, uint32_t *lay) {
  float s = coords[0], t = img->height > 1u ? coords[1] : 0.0f;
  layer = sample_coord(layer);
  uint32_t l = layer < 0.0f ? 0u : (uint32_t)(layer + 0.5f);
  if (img->header.type == TEX_TYPE_CUBE || img->header.type == TEX_TYPE_CUBE_ARRAY) {
    l = l * 6u + cube_face(coords, &s, &t);
  }
  if (img->header.normalized || img->header.type == TEX_TYPE_CUBE || img->header.type == TEX_TYPE_CUBE_ARRAY) {
    s *= (float)img->width;
    t *= (float)img->height;
  }
  *u = sample_coord(s);
  *v = sample_coord(t);
  *lay = l;
}

static void tex_sample_layer(const Tex_Image *img, const Tex_Sampler *s, const float coords[3], float layer, float dref,
                             bool shadow, const int32_t offset[3], uint32_t out[4]);

/* 3D textures: the two slices around r, each sampled in 2D, blended
 * (linear), or the nearest slice. */
void tex_sample(const Tex_Image *img, const Tex_Sampler *s, const float coords[3], float layer, float dref,
                bool shadow, const int32_t offset[3], uint32_t out[4]) {
  if (!img || !img->valid || img->header.type != TEX_TYPE_3D) {
    tex_sample_layer(img, s, coords, layer, dref, shadow, offset, out);
    return;
  }
  const float flat[3] = {coords[0], coords[1], 0.0f};
  const int32_t slices = (int32_t)img->layers;
  const uint32_t wrap = s ? s->wrap[2] : WRAP_CLAMP_TO_EDGE;
  const float w = sample_coord(img->header.normalized ? coords[2] * (float)slices : coords[2]);
  const bool linear = s && s->mag_filter == 2u && !is_integer_type(img->header.data_type[0]);
  if (!linear) {
    const int32_t z = wrap_index(texel_coord(floorf(w)), slices, wrap);
    tex_sample_layer(img, s, flat, (float)(z < 0 ? 0 : z), dref, shadow, offset, out);
    return;
  }
  const float z = w - 0.5f, z0f = floorf(z), az = z - z0f;
  int32_t z0 = wrap_index(texel_coord(z0f), slices, wrap), z1 = wrap_index(texel_coord(z0f) + 1, slices, wrap);
  if (z0 < 0) z0 = 0; /* border slices: the nearest one */
  if (z1 < 0) z1 = slices - 1;
  uint32_t a[4], b[4];
  tex_sample_layer(img, s, flat, (float)z0, dref, shadow, offset, a);
  tex_sample_layer(img, s, flat, (float)z1, dref, shadow, offset, b);
  for (uint32_t c = 0; c < 4u; c++) out[c] = u32f(f32(a[c]) + (f32(b[c]) - f32(a[c])) * az);
}

static bool is_cube(const Tex_Image *img) {
  return img->header.type == TEX_TYPE_CUBE || img->header.type == TEX_TYPE_CUBE_ARRAY;
}

/* A cube face's edge follows the wrap modes only if the sampler says so:
 * else `edge` is `s` with its edges clamped. */
static const Tex_Sampler *cube_sampler(const Tex_Image *img, const Tex_Sampler *s, Tex_Sampler *edge) {
  if (!s || !is_cube(img) || s->cube_interface == TEX_CUBE_USE_WRAP) return s;
  *edge = *s;
  for (uint32_t c = 0; c < 3u; c++) edge->wrap[c] = TEX_WRAP_CLAMP_TO_EDGE;
  return edge;
}

/* The texel at (x, y) of a cube's layer, at most one past an edge: there
 * it is the neighbouring face's, from the direction a quarter texel past
 * the edge (well inside that face's first row, whatever rounding does). */
#define SEAM_REACH 0.25f
static void seam_texel(const Tex_Image *img, const Tex_Sampler *s, int32_t x, int32_t y, uint32_t layer, uint32_t out[4]) {
  const float n = (float)img->width;
  const float u = fminf(fmaxf((float)x + 0.5f, -SEAM_REACH), n + SEAM_REACH), v = fminf(fmaxf((float)y + 0.5f, -SEAM_REACH), n + SEAM_REACH);
  float c[3], fs, ft;
  cube_direction(layer % 6u, 2.0f * u / n - 1.0f, 2.0f * v / n - 1.0f, c);
  const uint32_t face = cube_face(c, &fs, &ft);
  texel_at(img, s, (int32_t)(fs * n), (int32_t)(ft * n), layer - layer % 6u + face, out);
}

static void tex_sample_layer(const Tex_Image *img, const Tex_Sampler *s, const float coords[3], float layer, float dref,
                             bool shadow, const int32_t offset[3], uint32_t out[4]) {
  if (!img || !img->valid) {
    out[0] = out[1] = out[2] = 0;
    out[3] = u32f(1.0f);
    return;
  }
  Tex_Sampler edge;
  s = cube_sampler(img, s, &edge);
  float u, v;
  uint32_t lay;
  resolve_coords(img, coords, layer, &u, &v, &lay);
  const int32_t ox = offset ? offset[0] : 0, oy = offset ? offset[1] : 0;
  const bool linear = s && s->mag_filter == 2u && !is_integer_type(img->header.data_type[0]);
  const bool do_compare = shadow && s && s->depth_compare;
  const float ref = compare_ref(img, dref);
  uint32_t texel[4];
  if (!linear) {
    texel_at(img, s, texel_coord(floorf(u)) + ox, texel_coord(floorf(v)) + oy, lay, texel);
    if (do_compare) {
      texel[0] = u32f(compare(s->compare_func, ref, f32(texel[0])) ? 1.0f : 0.0f);
      texel[1] = texel[2] = texel[0];
    }
    apply_swizzle(img, texel, out);
    return;
  }
  const float x = u - 0.5f, y = v - 0.5f;
  const float fx = floorf(x), fy = floorf(y);
  const float ax = x - fx, ay = y - fy;
  const int32_t x0 = texel_coord(fx) + ox, y0 = texel_coord(fy) + oy;
  if (img->rgba8 && !do_compare && x0 >= 0 && y0 >= 0 && x0 + 1 < (int32_t)img->width &&
      y0 + 1 < (int32_t)img->height && lay < img->layers) {
    /* All four taps inside an RGBA8 image: no wrapping, direct reads
     * (the same arithmetic as the general path below). */
    const float *table = unorm8_table();
    const uint8_t *p00 = img->texels + img->layer_bytes * lay + (uint64_t)y0 * img->row_bytes + (uint64_t)x0 * 4u;
    const uint8_t *p01 = p00 + img->row_bytes;
    for (uint32_t c = 0; c < 4; c++) {
      const float a = table[p00[c]], b = table[p00[4u + c]], cc = table[p01[c]], d = table[p01[4u + c]];
      const float top = a + (b - a) * ax, bottom = cc + (d - cc) * ax;
      texel[c] = u32f(top + (bottom - top) * ay);
    }
    apply_swizzle(img, texel, out);
    return;
  }
  uint32_t t00[4], t10[4], t01[4], t11[4];
  const int32_t last = (int32_t)img->width - 1;
  const bool past_x = x0 < 0 || x0 >= last, past_y = y0 < 0 || y0 >= last;
  const bool seam = s->cube_interface >= TEX_CUBE_SPAN_SEAM && is_cube(img) && (past_x || past_y);
  void (*const texel_of)(const Tex_Image *, const Tex_Sampler *, int32_t, int32_t, uint32_t, uint32_t *) = seam ? seam_texel : texel_at;
  texel_of(img, s, x0, y0, lay, t00);
  texel_of(img, s, x0 + 1, y0, lay, t10);
  texel_of(img, s, x0, y0 + 1, lay, t01);
  texel_of(img, s, x0 + 1, y0 + 1, lay, t11);
  if (img->height <= 1u && !seam) {
    memcpy(t01, t00, sizeof(t01));
    memcpy(t11, t10, sizeof(t11));
  }
  for (uint32_t c = 0; c < 4; c++) {
    float a = f32(t00[c]), b = f32(t10[c]), cc = f32(t01[c]), d = f32(t11[c]);
    if (do_compare) {
      a = compare(s->compare_func, ref, f32(t00[0])) ? 1.0f : 0.0f;
      b = compare(s->compare_func, ref, f32(t10[0])) ? 1.0f : 0.0f;
      cc = compare(s->compare_func, ref, f32(t01[0])) ? 1.0f : 0.0f;
      d = compare(s->compare_func, ref, f32(t11[0])) ? 1.0f : 0.0f;
    }
    if (seam && past_x && past_y) { /* a cube's corner: three texels meet, the fourth is their mean */
      float *const none = y0 < 0 ? (x0 < 0 ? &a : &b) : (x0 < 0 ? &cc : &d);
      *none = 0.0f;
      *none = (a + b + cc + d) / 3.0f;
    }
    const float top = a + (b - a) * ax, bottom = cc + (d - cc) * ax;
    texel[c] = u32f(top + (bottom - top) * ay);
  }
  apply_swizzle(img, texel, out);
}

void tex_sample_batch(const Tex_Image *img, const Tex_Sampler *s, const float *u, const float *v, uint32_t count,
                      uint32_t (*out)[4]) {
  const bool fast = img && img->valid && img->rgba8 && s && s->mag_filter == 2u &&
                    !is_integer_type(img->header.data_type[0]) && img->height > 1u && img->layers > 0u &&
                    img->header.type != TEX_TYPE_CUBE && img->header.type != TEX_TYPE_CUBE_ARRAY;
  if (!fast) {
    for (uint32_t i = 0; i < count; i++) {
      const float coords[3] = {u[i], v[i], 0.0f};
      tex_sample(img, s, coords, 0.0f, 0.0f, false, NULL, out[i]);
    }
    return;
  }
  /* tex_sample's RGBA8 bilinear interior path, hoisted; any other texel
   * (an edge, the border) takes tex_sample itself. */
  const float *table = unorm8_table();
  const float sx = img->header.normalized ? (float)img->width : 1.0f, sy = img->header.normalized ? (float)img->height : 1.0f;
  const bool scale = img->header.normalized;
  const int32_t max_x = (int32_t)img->width - 1, max_y = (int32_t)img->height - 1;
  const uint8_t *texels = img->texels;
  const uint64_t row_bytes = img->row_bytes;
  const uint8_t *sw = img->header.swizzle;
  const bool identity = sw[0] == TEX_SOURCE_R && sw[1] == TEX_SOURCE_G && sw[2] == TEX_SOURCE_B && sw[3] == TEX_SOURCE_A;
  for (uint32_t i = 0; i < count; i++) {
    const float x = (scale ? u[i] * sx : u[i]) - 0.5f, y = (scale ? v[i] * sy : v[i]) - 0.5f;
    const float fx = floorf(x), fy = floorf(y);
    if (!(fx >= 0.0f && fy >= 0.0f && fx < (float)max_x && fy < (float)max_y)) { /* also NaN */
      const float coords[3] = {u[i], v[i], 0.0f};
      tex_sample(img, s, coords, 0.0f, 0.0f, false, NULL, out[i]);
      continue;
    }
    const int32_t x0 = (int32_t)fx, y0 = (int32_t)fy;
    const float ax = x - fx, ay = y - fy;
    const uint8_t *p00 = texels + (uint64_t)y0 * row_bytes + (uint64_t)x0 * 4u;
    const uint8_t *p01 = p00 + row_bytes;
    uint32_t texel[4];
    for (uint32_t c = 0; c < 4; c++) {
      const float a = table[p00[c]], b = table[p00[4u + c]], cc = table[p01[c]], d = table[p01[4u + c]];
      const float top = a + (b - a) * ax, bottom = cc + (d - cc) * ax;
      texel[c] = u32f(top + (bottom - top) * ay);
    }
    if (identity) memcpy(out[i], texel, sizeof(texel));
    else apply_swizzle(img, texel, out[i]);
  }
}

/* The first of the two texels a gather reads along one axis. The GPU holds
 * a texel coordinate in fixed point with 8 fraction bits, so one aimed at
 * a texel's centre picks the same texels on either side of it. Games count
 * on that: The Legend of Zelda: Breath of the Wild reads a pixel's depth
 * and its neighbours' with one coordinate, and whole rows of its shadow
 * mask came out dark where interpolation had left it a hair short. */
#define GATHER_STEPS 256.0f /* per texel */
static int32_t gather_corner(float c) {
  return texel_coord(floorf((floorf(c * GATHER_STEPS + 0.5f) - 0.5f * GATHER_STEPS) / GATHER_STEPS));
}

/* The four results of a gather, from texels (x0, y0) + at[i]. */
static void gather_texels(const Tex_Image *img, const Tex_Sampler *s, const float coords[3], float layer,
                          uint32_t component, float dref, bool shadow, const int32_t at[4][2], uint32_t out[4]) {
  if (!img || !img->valid) {
    out[0] = out[1] = out[2] = out[3] = 0;
    return;
  }
  Tex_Sampler edge;
  s = cube_sampler(img, s, &edge);
  float u, v;
  uint32_t lay;
  resolve_coords(img, coords, layer, &u, &v, &lay);
  const int32_t x0 = gather_corner(u), y0 = gather_corner(v);
  for (uint32_t i = 0; i < 4; i++) {
    uint32_t texel[4], sw[4];
    texel_at(img, s, x0 + at[i][0], y0 + at[i][1], lay, texel);
    apply_swizzle(img, texel, sw);
    out[i] = sw[component & 3u];
    if (shadow && s && s->depth_compare)
      out[i] = u32f(compare(s->compare_func, compare_ref(img, dref), f32(texel[0])) ? 1.0f : 0.0f);
  }
}

void tex_gather(const Tex_Image *img, const Tex_Sampler *s, const float coords[3], float layer, uint32_t component,
                float dref, bool shadow, const int32_t offset[3], uint32_t out[4]) {
  const int32_t x = offset ? offset[0] : 0, y = offset ? offset[1] : 0;
  /* GL order: (x0,y1), (x1,y1), (x1,y0), (x0,y0). */
  const int32_t at[4][2] = {{x, y + 1}, {x + 1, y + 1}, {x + 1, y}, {x, y}};
  gather_texels(img, s, coords, layer, component, dref, shadow, at, out);
}

void tex_gather_offsets(const Tex_Image *img, const Tex_Sampler *s, const float coords[3], float layer,
                        uint32_t component, float dref, bool shadow, const int8_t offsets[4][2], uint32_t out[4]) {
  int32_t at[4][2];
  for (uint32_t i = 0; i < 4; i++) {
    at[i][0] = offsets[i][0];
    at[i][1] = offsets[i][1];
  }
  gather_texels(img, s, coords, layer, component, dref, shadow, at, out);
}

#define QUERY_LEVEL_MAX 15u /* MAX_MIP_LEVEL has four bits */
void tex_query_dims(const Tex_Image *img, uint32_t level, uint32_t out[4]) {
  const uint32_t shift = level < QUERY_LEVEL_MAX ? level : QUERY_LEVEL_MAX;
  const bool volume = img->header.type == TEX_TYPE_3D;
  out[0] = max1(img->width >> shift);
  out[1] = max1(img->height >> shift);
  out[2] = volume ? max1(img->header.depth >> shift) : img->layers;
  out[3] = img->header.levels;
}

void tex_texel(const Tex_Image *img, uint32_t x, uint32_t y, uint32_t layer, uint32_t out[4]) {
  texel_at(img, NULL, (int32_t)x, (int32_t)y, layer, out);
}

/* Mip levels of a texture never go past this (16384 texels: level 14). */
#define FETCH_LEVEL_MAX 14
void tex_fetch(const Tex_Image *img, const int32_t coords[3], const int32_t offset[3], int32_t level, int32_t layer,
               uint32_t out[4]) {
  out[0] = out[1] = out[2] = out[3] = 0;
  if (!img || !img->valid) return;
  const int32_t shift = level < 0 ? 0 : level > FETCH_LEVEL_MAX ? FETCH_LEVEL_MAX : level;
  const int64_t x = ((int64_t)coords[0] + offset[0]) * ((int64_t)1 << shift);
  const int64_t y = ((int64_t)coords[1] + offset[1]) * ((int64_t)1 << shift);
  if (x < 0 || y < 0 || x >= (int64_t)img->width || y >= (int64_t)img->height) return;
  const int32_t slice = img->header.type == TEX_TYPE_3D ? coords[2] + offset[2] : layer;
  uint32_t texel[4];
  texel_at(img, NULL, (int32_t)x, (int32_t)y, slice < 0 ? 0u : (uint32_t)slice, texel);
  apply_swizzle(img, texel, out);
}

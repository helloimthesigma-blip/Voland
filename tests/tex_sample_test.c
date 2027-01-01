/**
 * core/gpu/texture tex_sample: shader coordinates that are huge or NaN
 * sample safely (clamped/wrapped like any other coordinate) instead of
 * reading outside the texture - SSBU's first match once crashed the
 * reference renderer this way (x0 saturated to INT32_MAX, x0 + 1 wrapped
 * negative and passed the fast path's bounds check).
 *
 * Their samples are texels too, never NaN: NaN coordinates once made the
 * bilinear weights NaN (TOTK's Zora's Domain splash particles).
 *
 * Also: a BC6H (unsigned) texture decodes to half-float RGBA texels that
 * read back as its block's values (SSBU lights with BC6H cube maps).
 *
 * Also: a depth compare against fixed-point depth (Z16, Z24) clamps its
 * reference to [0, 1]; against ZF32 it does not. TOTK's water past its
 * nearest shadow cascade compared 1.65 <= 1.0 (the border) and was black.
 *
 * Also: a gather at a texel's centre reads the same four texels whichever
 * side of the centre rounding left the coordinate on (dark rows in Breath
 * of the Wild's shadows).
 *
 * Also: the levels a header's view selects, in array, cube and 3D chains,
 * and samples across a cube map's edges.
 */
#define CHECK_NAME "tex_sample_test"
#include "check.h"

#include "gpu/bc7.h"
#include "gpu/block_linear.h"
#include "gpu/texture.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define SIDE 4u
#define BC6H_UF16_FORMAT 0x11u
#define DXN2_FORMAT 0x28u /* BC5 */
#define ZF32_FORMAT 0x2fu
#define Z16_FORMAT 0x3au
#define COMPARE_LEQUAL 3u

/* One cleared texel (depth 1.0) of `format` compared LEQUAL against `dref`. */
static float compare_cleared(uint32_t format, float dref) {
  static const uint16_t z16 = 0xffffu;
  static const float zf32 = 1.0f;
  Tex_Image img;
  memset(&img, 0, sizeof(img));
  img.header.type = TEX_TYPE_2D;
  img.header.format = format;
  for (uint32_t c = 0; c < 4u; c++) img.header.swizzle[c] = (uint8_t)(TEX_SOURCE_R + c);
  img.format = format;
  img.width = img.height = img.layers = 1;
  img.bytes_per_texel = format == Z16_FORMAT ? sizeof(z16) : sizeof(zf32);
  img.row_bytes = img.bytes_per_texel;
  img.layer_bytes = img.bytes_per_texel;
  img.texels = format == Z16_FORMAT ? (const uint8_t *)&z16 : (const uint8_t *)&zf32;
  img.valid = true;
  Tex_Sampler s;
  memset(&s, 0, sizeof(s));
  s.depth_compare = true;
  s.compare_func = COMPARE_LEQUAL;
  const float centre[3] = {0.5f, 0.5f, 0.0f};
  uint32_t out[4];
  tex_sample(&img, &s, centre, 0.0f, dref, true, NULL, out);
  float r;
  memcpy(&r, &out[0], sizeof(r));
  return r;
}

static uint8_t g_texels[SIDE * SIDE * 4u];

static bool finite_texel(const uint32_t texel[4]) {
  for (uint32_t c = 0; c < 4u; c++) {
    float f;
    memcpy(&f, &texel[c], sizeof(f));
    if (!isfinite(f)) return false;
  }
  return true;
}

/* The red channel (u8) of the texel a gather at (u, v) returns fourth: (x0, y0). */
static uint32_t gather_first(const Tex_Image *img, const Tex_Sampler *s, float u, float v) {
  const float coords[3] = {u, v, 0.0f};
  uint32_t out[4];
  float red;
  tex_gather(img, s, coords, 0.0f, 0u, 0.0f, false, NULL, out);
  memcpy(&red, &out[3], sizeof(red));
  return (uint32_t)(red * 255.0f + 0.5f);
}

static void check_gather(const Tex_Image *img, const Tex_Sampler *s) {
  const float hair = 1.0f / 4096.0f; /* far less than the hardware's 1/256 texel */
  const uint32_t centre = g_texels[(1u * SIDE + 1u) * 4u];
  CHECK(gather_first(img, s, 1.5f, 1.5f) == centre);
  CHECK(gather_first(img, s, 1.5f - hair, 1.5f + hair) == centre);
  CHECK(gather_first(img, s, 1.5f + hair, 1.5f - hair) == centre);
  /* A whole step short of the centre is the texel before. */
  CHECK(gather_first(img, s, 1.5f - 1.0f / 256.0f, 1.5f) == g_texels[(1u * SIDE + 0u) * 4u]);
  CHECK(gather_first(img, s, 2.0f, 2.0f) == centre);
}

/* A block-linear RGBA8 header: `levels` in the chain, viewed from `base`
 * to `last` (RES_VIEW_MIN / MAX_MIP_LEVEL, bits 224-231). */
#define VIEW_ADDRESS 0x10000u
#define TIC_TYPE_3D 2u
#define TIC_TYPE_CUBE 3u
#define TIC_TYPE_2D_ARRAY 5u
static Tex_Header view_header(uint32_t type, uint32_t size, uint32_t depth, uint32_t bh_log2, uint32_t bd_log2, uint32_t levels,
                              uint32_t base, uint32_t last) {
  uint32_t tic[8] = {0};
  tic[0] = 0x08u; /* A8B8G8R8 */
  tic[1] = VIEW_ADDRESS;
  tic[2] = 3u << 21; /* block linear */
  tic[3] = (bh_log2 << 3) | (bd_log2 << 6) | ((levels - 1u) << 28);
  tic[4] = (size - 1u) | (type << 23);
  tic[5] = (size - 1u) | ((depth - 1u) << 16) | (1u << 31);
  tic[7] = base | (last << 4) | (0x180u << 12); /* MIN_LOD_CLAMP 1.5 */
  Tex_Header h;
  tex_header_parse(tic, &h);
  return h;
}

/* A tile width (TEXHEAD_BL_TILE_WIDTH_IN_GOBS) pads a row of blocks to a
 * multiple of 2^it GOBs. The sizes are Octopath Traveler's: 189 texels of
 * 4 bytes, 12 GOBs, in rows of 16. */
#define PAD_SIDE 189u
#define PAD_TILE_LOG2 3u
#define PAD_ROW_BYTES 1024u /* 16 GOBs */
#define PAD_BLOCK_LOG2 4u   /* 128 rows: two rows of blocks */
#define PAD_BYTES (2u * 16u * 16u * 512u)
#define TIC_TYPE_2D 1u
static uint32_t pad_texel(uint32_t x, uint32_t y) { return (x * 2654435761u) ^ (y * 40503u) ^ 0x5a5a5a5au; }

static void check_tile_width(void) {
  Tex_Header h = view_header(TIC_TYPE_2D, PAD_SIDE, 1u, PAD_BLOCK_LOG2, 0u, 1u, 0u, 0u);
  const uint64_t plain = tex_read_bytes(&h);
  CHECK(h.tile_width_log2 == 0u && plain == 2u * 12u * 16u * 512u && !tex_tile_padded(&h) && tex_guest_row_bytes(&h) == 768u);
  uint32_t tic[8];
  memcpy(tic, h.words, sizeof(tic));
  for (uint32_t c = 0; c < 4u; c++) tic[0] |= (TEX_DATA_UNORM << (7u + 3u * c)) | ((TEX_SOURCE_R + c) << (19u + 3u * c));
  tic[3] |= PAD_TILE_LOG2 << 10;
  tex_header_parse(tic, &h);
  CHECK(h.tile_width_log2 == PAD_TILE_LOG2 && h.block_height_log2 == PAD_BLOCK_LOG2);
  CHECK(tex_tile_padded(&h) && tex_guest_row_bytes(&h) == PAD_ROW_BYTES);
  CHECK(tex_read_bytes(&h) == PAD_BYTES && tex_layer_stride(&h) == PAD_BYTES);
  static uint8_t raw[PAD_BYTES], decoded[PAD_SIDE * PAD_SIDE * 8u];
  uint32_t wrong_address = 0;
  for (uint32_t y = 0; y < PAD_SIDE; y++)
    for (uint32_t x = 0; x < PAD_SIDE; x++) {
      const uint32_t texel = pad_texel(x, y);
      const uint64_t at = block_linear_offset(x * 4u, y, PAD_ROW_BYTES, PAD_BLOCK_LOG2);
      uint64_t got = 0;
      uint32_t bytes = 0;
      memcpy(raw + at, &texel, sizeof(texel));
      wrong_address += !tex_texel_address(&h, x, y, 0, &got, &bytes) || got != at || bytes != 4u;
    }
  CHECK(wrong_address == 0u);
  CHECK(tex_decoded_bytes(&h) <= sizeof(decoded));
  Tex_Image img;
  CHECK(tex_decode(&h, raw, decoded, &img));
  uint32_t wrong = 0;
  for (uint32_t y = 0; y < PAD_SIDE; y++)
    for (uint32_t x = 0; x < PAD_SIDE; x++) {
      const uint32_t texel = pad_texel(x, y);
      wrong += memcmp(img.texels + y * img.row_bytes + x * 4u, &texel, sizeof(texel)) != 0;
    }
  CHECK(wrong == 0u);
  /* The target that lies as it does has its rows and its texels' size;
   * in one row of blocks (128 rows) the texture's own rows do as well. One
   * picture several blocks high leaves nothing unsure. */
  CHECK(tex_level_padded(&h, PAD_SIDE, PAD_ROW_BYTES) && !tex_level_padded(&h, PAD_SIDE, 768u));
  CHECK(tex_padded_as_target(&h, PAD_SIDE, PAD_SIDE, PAD_ROW_BYTES, PAD_ROW_BYTES, 4u));
  CHECK(!tex_padded_as_target(&h, PAD_SIDE, PAD_SIDE, PAD_ROW_BYTES, 768u, 4u));
  CHECK(!tex_padded_as_target(&h, PAD_SIDE, PAD_SIDE, PAD_ROW_BYTES, PAD_ROW_BYTES, 8u));
  CHECK(tex_padded_as_target(&h, PAD_SIDE, 128u, PAD_ROW_BYTES, 768u, 4u) && !tex_padded_as_target(&h, PAD_SIDE, 129u, PAD_ROW_BYTES, 768u, 4u));
  CHECK(!tex_tile_unsure(&h));
  /* One row of blocks: nothing lies elsewhere, but for what follows it. */
  uint32_t low[8];
  memcpy(low, tic, sizeof(low));
  low[5] = (low[5] & ~0xffffu) | (100u - 1u);
  tex_header_parse(low, &h);
  CHECK(tex_tile_padded(&h) && !tex_tile_unsure(&h));
  low[4] = (low[4] & ~(15u << 23)) | ((uint32_t)TIC_TYPE_2D_ARRAY << 23);
  low[5] |= 1u << 16; /* two layers */
  tex_header_parse(low, &h);
  CHECK(tex_layer_count(&h) == 2u && tex_tile_unsure(&h));
  /* An image as wide as its rows is not padded. */
  tic[4] = (tic[4] & ~0xffffu) | (PAD_ROW_BYTES / 4u - 1u);
  tex_header_parse(tic, &h);
  CHECK(!tex_tile_padded(&h) && tex_guest_row_bytes(&h) == PAD_ROW_BYTES);
  /* A chain of levels, as wide as 20, 10 and 5 GOBs, tiles of 8: rows of
   * 24, 16 and 5. The last is narrower than a tile. */
  h = view_header(TIC_TYPE_2D, 320u, 1u, 1u, 0u, 3u, 0u, 2u);
  memcpy(tic, h.words, sizeof(tic));
  tic[3] |= PAD_TILE_LOG2 << 10;
  tex_header_parse(tic, &h);
  /* 320, 160 and 80 rows: 20, 10 and 5 blocks of two GOBs. */
  const uint64_t level0 = 24ull * 20u * 2u * 512u, level1 = 16ull * 10u * 2u * 512u, level2 = 5ull * 5u * 2u * 512u;
  Tex_Level_Layout l;
  CHECK(tex_level_layout(&h, 0u, &l) && l.row_bytes == 24u * 64u);
  CHECK(tex_level_layout(&h, 1u, &l) && l.offset == level0 && l.row_bytes == 16u * 64u);
  CHECK(tex_level_layout(&h, 2u, &l) && l.offset == level0 + level1 && l.row_bytes == 5u * 64u);
  CHECK(tex_read_bytes(&h) == level0 && tex_layer_stride(&h) == level0 + level1 + level2);
  /* A volume: its slices lie in blocks as wide. */
  h = view_header(TIC_TYPE_3D, 200u, 4u, 0u, 2u, 1u, 0u, 0u);
  memcpy(tic, h.words, sizeof(tic));
  tic[3] |= PAD_TILE_LOG2 << 10;
  tex_header_parse(tic, &h);
  uint64_t at = 0;
  uint32_t bytes = 0;
  CHECK(tex_read_bytes(&h) == 25u * 16u * 4u * 512u); /* 200 rows: 25 blocks down, 13 GOBs across in rows of 16, 4 slices */
  CHECK(tex_texel_address(&h, 0u, 8u, 1u, &at, &bytes) && at == (16u * 4u + 1u) * 512u);
  CHECK(!tex_tile_unsure(&h));
  tic[5] = (tic[5] & ~(0x3fffu << 16)) | (1u << 16); /* two slices in blocks of four */
  tex_header_parse(tic, &h);
  CHECK(h.depth == 2u && tex_tile_unsure(&h));
  /* One row of blocks and two slabs of them. */
  h = view_header(TIC_TYPE_3D, 200u, 8u, 1u, 2u, 1u, 0u, 0u);
  memcpy(tic, h.words, sizeof(tic));
  tic[3] |= PAD_TILE_LOG2 << 10;
  tic[5] = (tic[5] & ~0xffffu) | (16u - 1u);
  tex_header_parse(tic, &h);
  CHECK(h.depth == 8u && h.height == 16u && tex_tile_unsure(&h));
  tic[5] = (tic[5] & ~0xffffu) | (17u - 1u);
  tex_header_parse(tic, &h);
  CHECK(!tex_tile_unsure(&h));
  /* A view of a chain past its first level, which is one row of blocks. */
  h = view_header(TIC_TYPE_2D, 200u, 1u, 4u, 0u, 2u, 1u, 1u);
  memcpy(tic, h.words, sizeof(tic));
  tic[3] |= PAD_TILE_LOG2 << 10;
  tic[5] = (tic[5] & ~0xffffu) | (100u - 1u);
  tex_header_parse(tic, &h);
  CHECK(h.levels == 1u && h.width == 100u && tex_tile_unsure(&h));
}

static void check_views(void) {
  /* 64x64, blocks two GOBs high: levels of 32, 8 and 2 GOBs. */
  const uint32_t level0 = 32u * 512u, chain = 42u * 512u;
  Tex_Header h = view_header(TIC_TYPE_2D_ARRAY, 64u, 3u, 1u, 0u, 3u, 0u, 2u);
  CHECK(h.type == TEX_TYPE_2D_ARRAY && h.levels == 3u && h.address == VIEW_ADDRESS && tex_layer_stride(&h) == chain);
  CHECK(h.min_lod == 1.5f);
  h = view_header(TIC_TYPE_2D_ARRAY, 64u, 3u, 1u, 0u, 3u, 1u, 1u);
  CHECK(h.address == VIEW_ADDRESS + level0 && h.width == 32u && h.height == 32u && h.depth == 3u && h.levels == 1u);
  CHECK(tex_layer_stride(&h) == chain); /* the layers stay whole chains apart */
  uint64_t at = 0;
  uint32_t bytes = 0;
  CHECK(tex_texel_address(&h, 0, 0, 2, &at, &bytes) && at == 2u * chain);
  Tex_Level_Layout l;
  h = view_header(TIC_TYPE_CUBE, 64u, 1u, 1u, 0u, 3u, 1u, 2u);
  CHECK(h.address == VIEW_ADDRESS + level0 && h.levels == 2u && tex_layer_stride(&h) == chain);
  CHECK(tex_level_layout(&h, 1, &l) && l.offset == 8u * 512u && l.width == 16u);
  h = view_header(TIC_TYPE_CUBE, 64u, 1u, 1u, 0u, 3u, 0u, 0u); /* level 0 alone, its faces still chains apart */
  CHECK(h.address == VIEW_ADDRESS && h.width == 64u && h.levels == 1u && tex_layer_stride(&h) == chain);
  /* 16x16x16 in blocks two GOBs high and four slices deep: level 0 is four
   * blocks of 8 GOBs; level 1 (8x8x8) two blocks of one GOB by four. */
  h = view_header(TIC_TYPE_3D, 16u, 16u, 1u, 2u, 3u, 1u, 2u);
  CHECK(h.address == VIEW_ADDRESS + 32u * 512u && h.width == 8u && h.depth == 8u && h.levels == 2u);
  CHECK(h.block_height_log2 == 0u && h.block_depth_log2 == 2u);
  h = view_header(TIC_TYPE_3D, 16u, 16u, 1u, 2u, 3u, 2u, 2u);
  CHECK(h.address == VIEW_ADDRESS + 40u * 512u && h.width == 4u && h.height == 4u && h.depth == 4u && h.levels == 1u);
}

/* A cube map's edges: bilinear samples there per
 * CUBEMAP_INTERFACE_FILTERING (TSC bits 40-41). */
#define CUBE_FACES 6u
static uint8_t g_cube[CUBE_FACES * SIDE * SIDE * 4u];
static float cube_red(const Tex_Image *img, const Tex_Sampler *s, float x, float y, float z) {
  const float coords[3] = {x, y, z};
  uint32_t out[4];
  float red;
  tex_sample(img, s, coords, 0.0f, 0.0f, false, NULL, out);
  memcpy(&red, &out[0], sizeof(red));
  return red * 255.0f;
}
static void check_cube_edges(void) {
  Tex_Image img;
  memset(&img, 0, sizeof(img));
  img.header.type = TEX_TYPE_CUBE;
  img.header.normalized = true;
  for (uint32_t c = 0; c < 4u; c++) img.header.swizzle[c] = (uint8_t)(TEX_SOURCE_R + c);
  img.width = img.height = SIDE;
  img.layers = CUBE_FACES;
  img.bytes_per_texel = 4;
  img.row_bytes = SIDE * 4u;
  img.layer_bytes = SIDE * SIDE * 4u;
  img.texels = g_cube;
  img.rgba8 = true;
  img.valid = true;
  uint32_t tsc[8] = {0};
  tsc[1] = 2u | (2u << 4); /* linear; repeat wraps */
  Tex_Sampler s[4];
  for (uint32_t i = 0; i < 4u; i++) {
    tsc[1] = (tsc[1] & ~(3u << 8)) | (i << 8);
    tex_sampler_parse(tsc, &s[i]);
    CHECK(s[i].cube_interface == i);
  }
  /* +x 30, last column of its rows 90; the rest by face: +y 60, +z 120. */
  static const uint8_t face_red[CUBE_FACES] = {30, 200, 60, 200, 120, 200};
  for (uint32_t i = 0; i < CUBE_FACES * SIDE * SIDE; i++) g_cube[4u * i] = face_red[i / (SIDE * SIDE)];
  for (uint32_t y = 0; y < SIDE; y++) g_cube[4u * (y * SIDE + SIDE - 1u)] = 90; /* +x's far column: next to -z */
  const float near = 0.01f;
  /* The edge of +x and +z: half of each when seamless; +x's own texel when
   * only overridden; its opposite column (90) through a repeat. */
  CHECK(fabsf(cube_red(&img, &s[TEX_CUBE_CROSS_SEAM], 1.0f, 0.0f, 1.0f) - 75.0f) < near);
  CHECK(fabsf(cube_red(&img, &s[TEX_CUBE_SPAN_SEAM], 1.0f, 0.0f, 1.0f) - 75.0f) < near);
  CHECK(fabsf(cube_red(&img, &s[TEX_CUBE_OVERRIDE_WRAP], 1.0f, 0.0f, 1.0f) - 30.0f) < near);
  CHECK(fabsf(cube_red(&img, &s[TEX_CUBE_USE_WRAP], 1.0f, 0.0f, 1.0f) - 60.0f) < near);
  /* The corner of +x, +y and +z: a third of each. */
  CHECK(fabsf(cube_red(&img, &s[TEX_CUBE_CROSS_SEAM], 1.0f, 1.0f, 1.0f) - 70.0f) < near);
  /* Every edge, every face with texels of its own: a sample just on one
   * side is the sample just on the other. */
  for (uint32_t i = 0; i < sizeof(g_cube); i++) g_cube[i] = (uint8_t)((i * 2654435761u) >> 24);
  const float past = 1.0f + 1e-5f;
  for (uint32_t axis = 0; axis < 3u; axis++)
    for (uint32_t signs = 0; signs < 4u; signs++)
      for (uint32_t k = 0; k <= 2u * SIDE; k++) {
        float d[2][3];
        const uint32_t a = (axis + 1u) % 3u, b = (axis + 2u) % 3u;
        for (uint32_t side = 0; side < 2u; side++) {
          d[side][axis] = ((float)k / (float)SIDE - 1.0f) * 0.99f;
          d[side][a] = (signs & 1u ? 1.0f : -1.0f) * (side ? past : 1.0f);
          d[side][b] = (signs & 2u ? 1.0f : -1.0f) * (side ? 1.0f : past);
        }
        CHECK(fabsf(cube_red(&img, &s[TEX_CUBE_CROSS_SEAM], d[0][0], d[0][1], d[0][2]) -
                    cube_red(&img, &s[TEX_CUBE_CROSS_SEAM], d[1][0], d[1][1], d[1][2])) < 0.05f);
      }
}

int main(void) {
  tex_init_tables();
  check_views();
  check_tile_width();
  check_cube_edges();
  for (uint32_t i = 0; i < sizeof(g_texels); i++) g_texels[i] = (uint8_t)(i * 7u);
  Tex_Image img;
  memset(&img, 0, sizeof(img));
  img.header.type = TEX_TYPE_2D;
  img.header.normalized = false;
  for (uint32_t c = 0; c < 4u; c++) img.header.swizzle[c] = (uint8_t)(TEX_SOURCE_R + c);
  img.width = img.height = SIDE;
  img.layers = 1;
  img.bytes_per_texel = 4;
  img.row_bytes = SIDE * 4u;
  img.layer_bytes = sizeof(g_texels);
  img.texels = g_texels;
  img.rgba8 = true;
  img.valid = true;
  Tex_Sampler s;
  memset(&s, 0, sizeof(s));
  s.mag_filter = s.min_filter = 2u; /* linear: the fast path */
  const float bad[][2] = {{3.0e9f, 1.0f}, {1.0f, 3.0e9f}, {-3.0e9f, 2.0f}, {NAN, NAN}, {INFINITY, -INFINITY},
                          {2147483520.0f, 2147483520.0f}};
  for (uint32_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
    const float coords[3] = {bad[i][0], bad[i][1], 0.0f};
    uint32_t out[4] = {0};
    /* A texel, as on the hardware (NaN is 0, infinities saturate): never
     * a NaN sample, which TOTK kept in particle memory (white slabs). */
    tex_sample(&img, &s, coords, 0.0f, 0.0f, false, NULL, out);
    CHECK(finite_texel(out));
    s.mag_filter = 1u; /* and the nearest path */
    tex_sample(&img, &s, coords, 0.0f, 0.0f, false, NULL, out);
    CHECK(finite_texel(out));
    s.mag_filter = 2u;
  }
  { /* A NaN layer is layer 0. */
    const float coords[3] = {1.5f, 1.5f, 0.0f};
    uint32_t out[4] = {0}, want[4] = {0};
    tex_sample(&img, &s, coords, NAN, 0.0f, false, NULL, out);
    tex_sample(&img, &s, coords, 0.0f, 0.0f, false, NULL, want);
    CHECK(memcmp(out, want, sizeof(out)) == 0);
  }
  check_gather(&img, &s);
  /* An ordinary coordinate still reads the right texel. */
  s.mag_filter = 1u;
  const float centre[3] = {1.5f, 2.5f, 0.0f};
  uint32_t out[4];
  tex_sample(&img, &s, centre, 0.0f, 0.0f, false, NULL, out);
  float red;
  memcpy(&red, &out[0], sizeof(red));
  CHECK(fabsf(red - (float)g_texels[(2u * SIDE + 1u) * 4u] / 255.0f) < 1e-6f);
  /* BC6H: one 4x4 block, pitch layout. */
  {
    static const uint8_t block[BC7_BLOCK_BYTES] = {0x03, 0x91, 0x4c, 0x2e, 0x7a, 0x15, 0xc8, 0x63,
                                                   0x0f, 0xb2, 0x55, 0x19, 0xe4, 0x87, 0x3d, 0xa6};
    Tex_Header h;
    memset(&h, 0, sizeof(h));
    h.format = BC6H_UF16_FORMAT;
    h.width = h.height = SIDE;
    h.type = TEX_TYPE_2D;
    h.layout = TEX_LAYOUT_PITCH;
    h.pitch = BC7_BLOCK_BYTES;
    h.levels = 1;
    for (uint32_t c = 0; c < 4u; c++) h.data_type[c] = TEX_DATA_FLOAT;
    static uint8_t decoded[4096];
    CHECK(tex_decoded_bytes(&h) <= sizeof(decoded));
    Tex_Image bc6;
    CHECK(tex_decode(&h, block, decoded, &bc6));
    CHECK(bc6.bytes_per_texel == 8u && !bc6.rgba8);
    uint16_t want[BC7_TEXELS][4];
    bc6h_decode_block(block, false, want);
    uint32_t differ = 0;
    for (uint32_t t = 0; t < BC7_TEXELS; t++) {
      uint32_t texel[4];
      tex_texel(&bc6, t % SIDE, t / SIDE, 0, texel);
      for (uint32_t c = 0; c < 4u; c++) {
        const uint32_t h16 = want[t][c], exponent = (h16 >> 10) & 0x1fu, mantissa = h16 & 0x3ffu;
        const float expect = exponent ? ldexpf((float)(mantissa | 0x400u), (int)exponent - 25) : ldexpf((float)mantissa, -24);
        float got;
        memcpy(&got, &texel[c], sizeof(got));
        if (got != expect) differ++;
      }
    }
    CHECK(differ == 0);
  }
  /* BC5 SNORM: signed endpoints. Red 127 / -127 (eight-value mode) with
   * texels 0 and 1 on the endpoints; green 0 / 64 (six-value mode) with
   * texels 0 and 1 on its fixed -127 and 127. Decoded as unsigned these
   * would read about 0.5 and 0.5, not 1 and -1. */
  {
    static const uint8_t block[16] = {0x7f, 0x81, 0x08, 0, 0, 0, 0, 0, 0x00, 0x40, 0x3e, 0, 0, 0, 0, 0};
    Tex_Header h;
    memset(&h, 0, sizeof(h));
    h.format = DXN2_FORMAT;
    h.width = h.height = SIDE;
    h.type = TEX_TYPE_2D;
    h.layout = TEX_LAYOUT_PITCH;
    h.pitch = sizeof(block);
    h.levels = 1;
    for (uint32_t c = 0; c < 4u; c++) h.data_type[c] = TEX_DATA_SNORM;
    static uint8_t decoded[4096];
    CHECK(tex_decoded_bytes(&h) <= sizeof(decoded));
    Tex_Image bc5;
    CHECK(tex_decode(&h, block, decoded, &bc5));
    CHECK(!bc5.rgba8);
    uint32_t t0[4], t1[4];
    tex_texel(&bc5, 0, 0, 0, t0);
    tex_texel(&bc5, 1, 0, 0, t1);
    float r0, r1, g0, g1, a0;
    memcpy(&r0, &t0[0], 4);
    memcpy(&g0, &t0[1], 4);
    memcpy(&a0, &t0[3], 4);
    memcpy(&r1, &t1[0], 4);
    memcpy(&g1, &t1[1], 4);
    CHECK(r0 == 1.0f && r1 == -1.0f && g0 == -1.0f && g1 == 1.0f && a0 == 1.0f);
  }
  /* Z24S8 (0x29): depth first, unless R is typed UINT - then R is the
   * stencil byte and G the depth, as the bits lie (Pokemon Scarlet's
   * lighting reads its depth buffer's stencil so). */
  {
    static const uint8_t unorm4[4] = {TEX_DATA_UNORM, TEX_DATA_UNORM, TEX_DATA_UNORM, TEX_DATA_UNORM};
    static const uint8_t uint_r[4] = {TEX_DATA_UINT, TEX_DATA_UNORM, TEX_DATA_UNORM, TEX_DATA_UNORM};
    const uint8_t texel[4] = {0x41u, 0xffu, 0xffu, 0xffu}; /* stencil 0x41, depth 1.0 */
    uint32_t depth_first[4], stencil_first[4];
    tex_decode_texel(0x29u, unorm4, false, texel, depth_first);
    tex_decode_texel(0x29u, uint_r, false, texel, stencil_first);
    float d0, d1;
    memcpy(&d0, &depth_first[0], 4);
    memcpy(&d1, &stencil_first[1], 4);
    CHECK(d0 == 1.0f && depth_first[1] == 0x41u);
    CHECK(stencil_first[0] == 0x41u && d1 == 1.0f);
  }
  /* SUST encoding: what tex_encode_texel stores, tex_decode_texel reads
   * back (RGBA16F, RGBA8 UNORM, a masked write), and 3D block-linear
   * addresses stay inside the image's bytes and never collide. */
  {
    static const uint8_t float4[4] = {TEX_DATA_FLOAT, TEX_DATA_FLOAT, TEX_DATA_FLOAT, TEX_DATA_FLOAT};
    static const uint8_t unorm4[4] = {TEX_DATA_UNORM, TEX_DATA_UNORM, TEX_DATA_UNORM, TEX_DATA_UNORM};
    const float in_f[4] = {0.25f, -2.0f, 1024.0f, 1.0f};
    uint32_t in[4], back[4];
    memcpy(in, in_f, sizeof(in));
    uint8_t texel[16], keep[16];
    CHECK(tex_encode_texel(0x03u /* R16G16B16A16 */, float4, in, 0xfu, texel, keep));
    tex_decode_texel(0x03u, float4, false, texel, back);
    CHECK(memcmp(back, in, sizeof(in)) == 0);
    const float in8[4] = {0.0f, 0.5f, 1.5f, 1.0f};
    memcpy(in, in8, sizeof(in));
    CHECK(tex_encode_texel(0x08u /* A8B8G8R8 */, unorm4, in, 0x5u, texel, keep));
    CHECK(texel[0] == 0u && texel[2] == 255u && keep[0] == 0xffu && keep[1] == 0u && keep[2] == 0xffu && keep[3] == 0u);
    CHECK(!tex_encode_texel(0x40u /* ASTC */, unorm4, in, 0xfu, texel, keep));
    /* R11G11B10F (GL 4.6, 2.3.4.3-4): no sign, 5 exponent bits (bias 15),
     * 6 / 6 / 5 mantissa bits. */
    static const struct { float v; uint32_t r11, b10; } packed[] = {
        {0.0f, 0u, 0u},
        {1.0f, 15u << 6, 15u << 5},
        {1.5f, (15u << 6) | 32u, (15u << 5) | 16u},
        {-1.0f, 0u, 0u},
        {65024.0f, (30u << 6) | 63u, (30u << 5) | 31u}, /* the 11-bit maximum; the 10-bit one is 64512 */
        {1e9f, (30u << 6) | 63u, (30u << 5) | 31u},
        {INFINITY, 31u << 6, 31u << 5},
        {-INFINITY, 0u, 0u},
        {0x1p-14f, 1u << 6, 1u << 5},                   /* the smallest normal */
        {0x1p-15f, 32u, 16u},                           /* subnormals: units of 2^-20, 2^-19 */
        {0x1p-20f, 1u, 1u},                             /* 2^-20 is half a 10-bit unit: up */
        {0x1.fffffep-15f, 1u << 6, 1u << 5},            /* rounds up into the normals */
        {0x1.ffp0f, 16u << 6, 16u << 5},                /* 1.996: nearer 2 than 1.984 */
    };
    for (uint32_t i = 0; i < sizeof(packed) / sizeof(packed[0]); i++) {
      for (uint32_t c = 0; c < 4u; c++) memcpy(&in[c], &packed[i].v, 4);
      CHECK(tex_encode_texel(0x21u /* BF10GF11RF11 */, float4, in, 0xfu, texel, keep));
      uint32_t word, kept;
      memcpy(&word, texel, 4);
      memcpy(&kept, keep, 4);
      CHECK(word == (packed[i].r11 | (packed[i].r11 << 11) | (packed[i].b10 << 22)) && kept == 0xffffffffu);
    }
    const float nan_v = NAN;
    memcpy(&in[0], &nan_v, 4);
    CHECK(tex_encode_texel(0x21u, float4, in, 0x1u, texel, keep)); /* R alone */
    uint32_t word, kept;
    memcpy(&word, texel, 4);
    memcpy(&kept, keep, 4);
    CHECK(kept == 0x7ffu && (word >> 6) == 0x1fu && (word & 0x3fu) != 0u);
    /* Every value the format holds comes back as itself. */
    for (uint32_t v = 0; v < 31u << 6; v++) {
      const uint32_t b10 = v < 31u << 5 ? v : 0u, stored = v | (v << 11) | (b10 << 22);
      tex_decode_texel(0x21u, float4, false, (const uint8_t *)&stored, back);
      CHECK(tex_encode_texel(0x21u, float4, back, 0xfu, texel, keep));
      memcpy(&word, texel, 4);
      CHECK(word == stored);
    }
    /* A surface load: no alpha in the format reads 1, integers the integer 1. */
    {
      static const uint8_t uint4[4] = {TEX_DATA_UINT, TEX_DATA_UINT, TEX_DATA_UINT, TEX_DATA_UINT};
      Tex_Header hl;
      memset(&hl, 0, sizeof(hl));
      const uint32_t stored = 0xfffffffbu;
      hl.format = 0x0fu; /* R32 */
      memcpy(hl.data_type, uint4, 4);
      tex_load_texel(&hl, (const uint8_t *)&stored, back);
      CHECK(back[0] == stored && back[1] == 0u && back[2] == 0u && back[3] == 1u);
      memcpy(hl.data_type, float4, 4);
      tex_load_texel(&hl, (const uint8_t *)&in8[1], back);
      const float one = 1.0f;
      CHECK(memcmp(&back[0], &in8[1], 4) == 0 && memcmp(&back[3], &one, 4) == 0);
    }
    Tex_Header h3;
    memset(&h3, 0, sizeof(h3));
    h3.format = 0x03u;
    h3.type = TEX_TYPE_3D;
    h3.layout = TEX_LAYOUT_BLOCK_LINEAR;
    h3.width = h3.height = h3.depth = 16u;
    h3.levels = 1;
    h3.block_height_log2 = 1;
    h3.block_depth_log2 = 1;
    static uint8_t seen[16u * 16u * 16u * 8u];
    memset(seen, 0, sizeof(seen));
    uint32_t bad_address = 0;
    for (uint32_t z = 0; z < 16u; z++)
      for (uint32_t y = 0; y < 16u; y++)
        for (uint32_t x = 0; x < 16u; x++) {
          uint64_t off = 0;
          uint32_t bytes = 0;
          if (!tex_texel_address(&h3, x, y, z, &off, &bytes) || bytes != 8u || off + 8u > sizeof(seen) || seen[off]) {
            bad_address++;
            continue;
          }
          seen[off] = 1;
        }
    CHECK(bad_address == 0);
    uint64_t off = 0;
    uint32_t bytes = 0;
    CHECK(!tex_texel_address(&h3, 16u, 0, 0, &off, &bytes));
  }
  /* A buffer texture's width is 32 bits in halves of two words (clb197tex.h
   * TEXHEAD_1D), beside the sRGB bit and the texture type in the second. */
  {
    const uint32_t width = 0x12345u, texel = 0x12000u;
    uint32_t words[8] = {0x1du | (TEX_DATA_UNORM << 7) | (TEX_DATA_UNORM << 10) | (TEX_DATA_UNORM << 13) |
                             (TEX_DATA_UNORM << 16) | (TEX_SOURCE_R << 19) | (TEX_SOURCE_ONE_FLOAT << 28), /* R8 */
                         0x89abcde1u, 0x12u, 0xffff0000u | ((width - 1u) >> 16), ((width - 1u) & 0xffffu) | (6u << 23)};
    Tex_Header h1;
    tex_header_parse(words, &h1);
    CHECK(h1.layout == TEX_LAYOUT_BUFFER && h1.type == TEX_TYPE_1D_BUFFER && h1.width == width && h1.height == 1u);
    CHECK(h1.address == 0x1289abcde1ull && tex_read_bytes(&h1) == width);
    static uint8_t raw[0x12345u], decoded[0x12345u * 5u];
    raw[texel] = 255u;
    CHECK(tex_decoded_bytes(&h1) <= sizeof(decoded));
    Tex_Image buffer;
    CHECK(tex_decode(&h1, raw, decoded, &buffer));
    const int32_t at[3] = {(int32_t)texel, 0, 0}, past[3] = {(int32_t)width, 0, 0}, none[3] = {0, 0, 0};
    uint32_t got[4];
    tex_fetch(&buffer, at, none, 0, 0, got);
    CHECK(got[0] == 0x3f800000u && got[3] == 0x3f800000u);
    tex_fetch(&buffer, past, none, 0, 0, got);
    CHECK(got[0] == 0u && got[3] == 0u);
    uint32_t dims[4];
    tex_query_dims(&buffer, 0, dims);
    CHECK(dims[0] == width && dims[1] == 1u && dims[2] == 1u && dims[3] == 1u);
  }
  /* TXQ's sizes: halved per level, never 0; a 3D texture's depth too, an array's layers not. */
  {
    Tex_Image size;
    memset(&size, 0, sizeof(size));
    size.width = 20;
    size.height = 4;
    size.layers = size.header.depth = 6;
    size.header.levels = 5;
    size.header.type = TEX_TYPE_2D_ARRAY;
    uint32_t dims[4];
    tex_query_dims(&size, 3, dims);
    CHECK(dims[0] == 2u && dims[1] == 1u && dims[2] == 6u && dims[3] == 5u);
    size.header.type = TEX_TYPE_3D;
    tex_query_dims(&size, 1, dims);
    CHECK(dims[0] == 10u && dims[1] == 2u && dims[2] == 3u && dims[3] == 5u);
  }
  printf("[tex_sample_test] passed\n");
  /* The compare's reference: clamped for fixed-point depth only. */
  CHECK(tex_format_unorm_depth(Z16_FORMAT) && !tex_format_unorm_depth(ZF32_FORMAT));
  CHECK(compare_cleared(Z16_FORMAT, 1.65f) == 1.0f);
  CHECK(compare_cleared(Z16_FORMAT, 0.5f) == 1.0f);
  CHECK(compare_cleared(ZF32_FORMAT, 1.65f) == 0.0f);
  CHECK(compare_cleared(ZF32_FORMAT, 0.5f) == 1.0f);
  return 0;
}

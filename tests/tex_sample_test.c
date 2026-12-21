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
 */
#define CHECK_NAME "tex_sample_test"
#include "check.h"

#include "gpu/bc7.h"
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

int main(void) {
  tex_init_tables();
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
  printf("[tex_sample_test] passed\n");
  /* The compare's reference: clamped for fixed-point depth only. */
  CHECK(tex_format_unorm_depth(Z16_FORMAT) && !tex_format_unorm_depth(ZF32_FORMAT));
  CHECK(compare_cleared(Z16_FORMAT, 1.65f) == 1.0f);
  CHECK(compare_cleared(Z16_FORMAT, 0.5f) == 1.0f);
  CHECK(compare_cleared(ZF32_FORMAT, 1.65f) == 0.0f);
  CHECK(compare_cleared(ZF32_FORMAT, 0.5f) == 1.0f);
  return 0;
}

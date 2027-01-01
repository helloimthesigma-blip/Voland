/**
 * Maxwell texture headers (TIC), samplers (TSC) and texel decoding
 * (§13), for the reference rasterizer. Layouts per NVIDIA's open-gpu-doc
 * clb197tex.h (TEXHEAD_BL / TEXHEAD_PITCH / TEXSAMP0-7); the code is
 * Voland's own.
 *
 * An image is decoded from guest memory once (block-linear -> linear,
 * BCn -> RGBA8) into a Tex_Image, then sampled any number of times.
 * Mipmaps: level 0 only (the reference path has no derivatives - see
 * maxwell_shader.h); explicit LODs clamp to level 0. The sampler's mip
 * fields are parsed for the WebGPU renderer, which builds mip chains.
 */
#ifndef SWITCH_GPU_TEXTURE_H
#define SWITCH_GPU_TEXTURE_H

#include <stdbool.h>
#include <stdint.h>

#define TEX_HEADER_BYTES 32u
#define TEX_SAMPLER_BYTES 32u

typedef enum Tex_Type {
  TEX_TYPE_1D = 0,
  TEX_TYPE_2D = 1,
  TEX_TYPE_3D = 2,
  TEX_TYPE_CUBE = 3,
  TEX_TYPE_1D_ARRAY = 4,
  TEX_TYPE_2D_ARRAY = 5,
  TEX_TYPE_1D_BUFFER = 6,
  TEX_TYPE_2D_NO_MIPMAP = 7,
  TEX_TYPE_CUBE_ARRAY = 8,
} Tex_Type;

typedef enum Tex_Layout {
  TEX_LAYOUT_BUFFER = 0,
  TEX_LAYOUT_PITCH = 2,
  TEX_LAYOUT_BLOCK_LINEAR = 3,
} Tex_Layout;

/* TEXHEAD component data types. */
#define TEX_DATA_SNORM 1u
#define TEX_DATA_UNORM 2u
#define TEX_DATA_SINT 3u
#define TEX_DATA_UINT 4u
#define TEX_DATA_SNORM_FORCE_FP16 5u
#define TEX_DATA_UNORM_FORCE_FP16 6u
#define TEX_DATA_FLOAT 7u

/* Swizzle sources. */
#define TEX_SOURCE_ZERO 0u
#define TEX_SOURCE_R 2u
#define TEX_SOURCE_G 3u
#define TEX_SOURCE_B 4u
#define TEX_SOURCE_A 5u
#define TEX_SOURCE_ONE_INT 6u
#define TEX_SOURCE_ONE_FLOAT 7u

typedef struct Tex_Header {
  uint32_t words[8];
  uint32_t format;          /* COMPONENTS (TEXHEAD0_COMPONENT_SIZES values) */
  uint8_t data_type[4];     /* R, G, B, A */
  uint8_t swizzle[4];       /* X, Y, Z, W sources */
  Tex_Layout layout;
  uint64_t address;
  uint32_t pitch;           /* PITCH layout */
  uint32_t block_height_log2;
  uint32_t block_depth_log2;
  uint32_t tile_width_log2; /* block linear: a row of blocks is a multiple of 2^this GOBs wide (tex_row_bytes) */
  uint32_t width, height, depth; /* depth: layers for arrays, slices for 3D */
  uint32_t levels;
  uint32_t base_level;      /* the view's first level (RES_VIEW_MIN_MIP_LEVEL); block-linear headers already start there */
  uint64_t layer_stride;    /* a view of some of the chain's levels: the whole chain's layer stride (0: the levels here) */
  float min_lod;            /* MIN_LOD_CLAMP, levels from the view's first: finer ones are never sampled */
  Tex_Type type;
  bool srgb;
  bool normalized;
} Tex_Header;

#define TEX_FILTER_LINEAR 2u /* TEXSAMP1_MIN_FILTER, MAG_FILTER */
/* TEXSAMP1_MIP_FILTER values. */
#define TEX_MIP_NONE 1u
#define TEX_MIP_POINT 2u
#define TEX_MIP_LINEAR 3u

/* TEXSAMP1_CUBEMAP_INTERFACE_FILTERING values: a cube face's edge follows
 * the wrap modes, or not; from SPAN_SEAM on, a bilinear footprint that
 * crosses it goes on across the neighbouring face. */
#define TEX_CUBE_USE_WRAP 0u
#define TEX_CUBE_OVERRIDE_WRAP 1u
#define TEX_CUBE_SPAN_SEAM 2u
#define TEX_CUBE_CROSS_SEAM 3u

#define TEX_WRAP_CLAMP_TO_EDGE 2u

typedef struct Tex_Sampler {
  uint8_t wrap[3];
  bool depth_compare;
  uint8_t compare_func;     /* 0 NEVER .. 7 ALWAYS */
  uint8_t mag_filter;       /* 1 point, 2 linear */
  uint8_t min_filter;       /* 1 point, 2 linear */
  uint8_t mip_filter;       /* 1 none, 2 point, 3 linear (TEXSAMP1_MIP_FILTER) */
  float lod_bias;           /* TEXSAMP1_MIP_LOD_BIAS, levels */
  float min_lod, max_lod;   /* TEXSAMP2_MIN/MAX_LOD_CLAMP, levels */
  uint8_t cube_interface;   /* TEXSAMP1_CUBEMAP_INTERFACE_FILTERING: TEX_CUBE_* */
  bool srgb_border;
  float border[4];
} Tex_Sampler;

/* A decoded level-0 image: linear rows of `bytes_per_texel` elements
 * (BCn images are expanded to A8B8G8R8). */
typedef struct Tex_Image {
  Tex_Header header;
  uint32_t format;          /* the format the texels are stored in now */
  uint32_t bytes_per_texel;
  uint32_t width, height, layers;
  uint32_t row_bytes;
  uint64_t layer_bytes;
  const uint8_t *texels;
  bool rgba8;               /* texels are 4-byte R,G,B,A UNORM (fast path) */
  bool valid;
} Tex_Image;

void tex_header_parse(const uint32_t words[8], Tex_Header *out);
void tex_sampler_parse(const uint32_t words[8], Tex_Sampler *out);

/* Builds the sampling lookup tables. Idempotent; call once before
 * sampling from several threads (raster3d_init does). */
void tex_init_tables(void);

/* Bytes per element and block size (1x1, or 4x4 for BCn). Returns false
 * for unsupported formats. */
bool tex_format_info(uint32_t format, uint32_t *bytes_per_element, uint32_t *block_width, uint32_t *block_height);
/* Fixed-point depth (Z16 and the Z24 formats, not ZF32): a depth compare
 * clamps its reference to [0, 1] first, as GL and Vulkan specify for
 * UNORM depth (a reference past the far plane compares as 1.0). */
bool tex_format_unorm_depth(uint32_t format);

/* Size in guest memory of level 0 of one layer, and the layer stride
 * (the whole mip chain, block aligned). */
uint64_t tex_level0_bytes(const Tex_Header *header);
uint64_t tex_layer_stride(const Tex_Header *header);

/* Guest-memory size the decoder must read (all layers' level 0). */
uint64_t tex_read_bytes(const Tex_Header *header);

/* Layers (array layers, cube faces) the header's image has. */
uint32_t tex_layer_count(const Tex_Header *header);

/* Where one mip level of one layer sits in guest memory, in elements
 * (blocks for compressed formats): `offset` from the layer's start
 * (tex_layer_stride apart), `cols` x `rows` elements of `element_bytes`,
 * block-linear with `block_height_log2` (the level's own, shrunk for
 * small levels) or pitch-linear rows `pitch` apart. False for an
 * unsupported format, a level past the chain, or 3D block-linear. */
typedef struct Tex_Level_Layout {
  uint64_t offset;
  uint32_t width, height; /* texels */
  uint32_t cols, rows, element_bytes;
  bool block_linear;
  uint32_t block_height_log2;
  uint32_t row_bytes; /* block linear: a row in guest memory, its padding included (tex_row_bytes) */
  uint32_t pitch;
} Tex_Level_Layout;
bool tex_level_layout(const Tex_Header *header, uint32_t level, Tex_Level_Layout *out);
/* A block-linear texture's row of texel blocks in guest memory (level 0),
 * its padding to whole GOBs and to the tile width included. 0 for a format
 * the decoder does not know. */
uint32_t tex_guest_row_bytes(const Tex_Header *header);
/* Whether the tile width makes those rows wider than whole GOBs. Render
 * targets have no such padding: one holds the same bytes only if it is as
 * wide as the padded row, or if both are a single row of blocks. */
bool tex_tile_padded(const Tex_Header *header);
/* The same of a level `width` texels wide with rows of `row_bytes`. */
bool tex_level_padded(const Tex_Header *header, uint32_t width, uint32_t row_bytes);
/* Whether a block-linear target with rows of `target_row_bytes` (whole
 * GOBs) and texels of `texel_bytes` lies as such a padded image or level
 * of `height` rows does: its rows are as long, or there is but one row of
 * blocks, where a texel's address does not depend on their length. */
bool tex_padded_as_target(const Tex_Header *header, uint32_t width, uint32_t height, uint32_t row_bytes, uint32_t target_row_bytes,
                          uint32_t texel_bytes);
/* Whether something of the texture lies elsewhere if hardware does not pad
 * an image of one row of blocks, or a volume shallower than one block (its
 * levels past the view's included): no texture seen settles it
 * (docs/DESIGN.md 13). */
bool tex_tile_unsure(const Tex_Header *header);

/* Decodes `raw` (tex_read_bytes of guest memory at header->address) into
 * `dst` (tex_decoded_bytes long). */
uint64_t tex_decoded_bytes(const Tex_Header *header);
/* What tex_decode makes of a texture - format, sizes, rgba8 - without its
 * texels (texels NULL, valid false). False for an unsupported format. */
bool tex_decoded_desc(const Tex_Header *header, Tex_Image *out);
bool tex_decode(const Tex_Header *header, const uint8_t *raw, uint8_t *dst, Tex_Image *out);

/* Sampling. Results follow the header swizzle; integer formats return
 * raw integers, everything else floats (as bits). */
/* Many plain samples of one texture (layer 0, no offset, no compare):
 * out[i] = tex_sample(image, sampler, {u[i], v[i], 0}, 0, ...), with the
 * per-image decisions made once - the shader's texture instructions,
 * a lane at a time. */
void tex_sample_batch(const Tex_Image *image, const Tex_Sampler *sampler, const float *u, const float *v, uint32_t count,
                      uint32_t (*out)[4]);
void tex_sample(const Tex_Image *image, const Tex_Sampler *sampler, const float coords[3], float layer,
                float dref, bool shadow, const int32_t offset[3], uint32_t out[4]);
void tex_gather(const Tex_Image *image, const Tex_Sampler *sampler, const float coords[3], float layer,
                uint32_t component, float dref, bool shadow, const int32_t offset[3], uint32_t out[4]);
/* textureGatherOffsets (TLD4 PTP): result i is the gather footprint's
 * first texel (i0, j0) moved by offsets[i] (x, y). */
void tex_gather_offsets(const Tex_Image *image, const Tex_Sampler *sampler, const float coords[3], float layer,
                        uint32_t component, float dref, bool shadow, const int8_t offsets[4][2], uint32_t out[4]);
/* TXQ's dimension query: `level`'s width and height, its depth (3D) or
 * the layers, and how many levels the texture has. */
void tex_query_dims(const Tex_Image *image, uint32_t level, uint32_t out[4]);
/* One texel of mip level `level` by integer coordinates plus `offset`
 * (TLD / TLDS; coords[2] is a 3D texture's slice). Level 0 is all a
 * Tex_Image holds: a deeper level reads the texel its own would average. */
void tex_fetch(const Tex_Image *image, const int32_t coords[3], const int32_t offset[3], int32_t level, int32_t layer,
               uint32_t out[4]);

/* The texel at (x, y, layer) of a valid image as sampling sees it before
 * the swizzle: floats (as bits) or raw integers (the WebGPU renderer's
 * upload of formats it has no direct equivalent for). */
void tex_texel(const Tex_Image *image, uint32_t x, uint32_t y, uint32_t layer, uint32_t out[4]);

/* One texel, unswizzled, as floats (or integer bits): R, G, B, A. */
void tex_decode_texel(uint32_t format, const uint8_t data_type[4], bool srgb, const uint8_t *texel, uint32_t out[4]);
/* A formatted surface store (SUST.P): the components `mask` selects of
 * `in` (float bits for float/normalized types, integers otherwise)
 * converted into one texel of `format` at `out`, with `write_mask` the
 * bits to write (unselected components keep memory's). False for
 * formats it cannot store (block-compressed, shared-exponent, depth). */
bool tex_encode_texel(uint32_t format, const uint8_t data_type[4], const uint32_t in[4], uint32_t mask, uint8_t *out,
                      uint8_t *write_mask);
/* A formatted surface load (SULD.P): the texel's R, G, B, A, components
 * the format lacks 0 and an alpha of 1 (the integer for integer formats).
 * No swizzle and no sRGB conversion, as the stores. */
void tex_load_texel(const Tex_Header *h, const uint8_t *texel, uint32_t out[4]);
/* Byte offset of level-0 texel (x, y, z) from the image's address - z is
 * the slice of a 3D image or the layer of an array - and the texel size.
 * False outside the image or for block-compressed formats. */
bool tex_texel_address(const Tex_Header *h, uint32_t x, uint32_t y, uint32_t z, uint64_t *offset, uint32_t *bytes);

#endif /* SWITCH_GPU_TEXTURE_H */

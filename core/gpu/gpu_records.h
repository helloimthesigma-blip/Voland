/**
 * GPU stream record types and payloads (gpu_stream.h carries them).
 * Mirrored by platform/web/workers/gpu-records.ts; docs/GPU_COMMAND_STREAM.md
 * describes them. All fields u32 little-endian unless noted; ids are the
 * producer's (0 = none). Bump GPU_STREAM_VERSION on any change.
 *
 * The producer (raster3d's GPU mode) does vertex work, assembly, clipping
 * and the viewport transform on the CPU and sends screen-space triangles:
 * each vertex is {x, y in WebGPU NDC, z in [0, 1], 1/w} as f32, then the
 * pixel program's varyings (4 x u32 each, already divided by w where the
 * program interpolates them perspective-correct - so every varying is
 * interpolated screen-linearly, flat ones not at all). Pixel programs
 * arrive as WGSL (gpu/wgsl.h) with a matching pass-through vertex stage.
 */
#ifndef SWITCH_GPU_GPU_RECORDS_H
#define SWITCH_GPU_GPU_RECORDS_H

#include <stdint.h>

enum {
  GPU_REC_TEXTURE_CREATE = 1, /* Gpu_Rec_Texture_Create */
  GPU_REC_TEXTURE_DESTROY,    /* u32 id */
  GPU_REC_TEXTURE_WRITE,      /* Gpu_Rec_Texture_Write + rows */
  GPU_REC_SHADER,             /* u32 id, u32 bytes, WGSL text */
  GPU_REC_CLEAR,              /* Gpu_Rec_Clear */
  GPU_REC_DRAW,               /* Gpu_Rec_Draw + bindings + vertices */
  GPU_REC_COPY,               /* Gpu_Rec_Copy */
  GPU_REC_PRESENT,            /* Gpu_Rec_Present */
  /* Version 6: storage buffers that mirror guest GPU memory, and compute
   * dispatches on them (core/gpu/gpu_mirror.h). */
  GPU_REC_BUFFER_CREATE,      /* u32 id, u32 bytes (a multiple of 4); an id that exists (version 30): remade with what it held */
  GPU_REC_BUFFER_DESTROY,     /* u32 id */
  GPU_REC_BUFFER_WRITE,       /* Gpu_Rec_Buffer_Write, then the bytes (multiples of 4) */
  GPU_REC_COMPUTE,            /* Gpu_Rec_Compute + bindings */
  /* Version 8: one mip level of a texture, as it is (compressed formats:
   * rows of blocks; the consumer builds no mips for these). */
  GPU_REC_TEXTURE_WRITE_LEVEL, /* Gpu_Rec_Texture_Write_Level + rows */
  /* Version 9: constant buffers and global memory of draws live in one
   * pool buffer, each chunk written once while it stays the same. */
  GPU_REC_POOL_WRITE, /* Gpu_Rec_Pool_Write + bytes */
  /* Version 11: a render target re-described over the same bytes (another
   * format, same size and texel bytes) takes the old one's texels bit for
   * bit, as the guest's memory would hold them. */
  GPU_REC_TEXTURE_REINTERPRET, /* u32 source id, u32 destination id */
  /* Version 17: a point in the stream the consumer does nothing at
   * (GPU_MARK_*), for tools that watch the stream. */
  GPU_REC_MARK, /* u32 GPU_MARK_* */
  /* Version 20: a render target's texels back into linear memory, for a
   * copy the guest reads on the CPU (Tears of the Kingdom's weapon icons:
   * drawn, copied by the DMA engine, saved as PNGs). The producer waits
   * for the answer (gpu_stream_wait_readback). */
  GPU_REC_READBACK, /* Gpu_Rec_Readback */
  /* Version 32: bytes of one buffer into another, in stream order. */
  GPU_REC_BUFFER_COPY, /* Gpu_Rec_Buffer_Copy */
};

/* The texture `id`'s texels (rows of width * bytes_per_pixel, no padding)
 * at linear-memory offset dest + GPU_READBACK_PIXELS, a GPU_READBACK_*
 * status at dest, then the stream header's readback signal = sequence. */
typedef struct Gpu_Rec_Readback {
  uint32_t id, width, height, bytes_per_pixel;
  uint64_t dest;
  int32_t sequence;
  uint32_t flags; /* GPU_READBACK_LATER (version 21) */
} Gpu_Rec_Readback;
_Static_assert(sizeof(Gpu_Rec_Readback) == 32u, "Gpu_Rec_Readback layout");
#define GPU_READBACK_PIXELS 8u /* the texels' offset from dest */
#define GPU_READBACK_OK 1u
#define GPU_READBACK_FAILED 2u
/* Flag: the producer does not wait yet. The consumer copies the texels where
 * the record stands, goes on, and answers once they are mapped: the texels
 * as above, the sequence at dest + GPU_READBACK_SEQUENCE, the status last.
 * The header's readback signal is not touched; the status word is notified,
 * for a producer that waits for an overdue answer. */
#define GPU_READBACK_LATER 1u
#define GPU_READBACK_SEQUENCE 4u

/* GPU_REC_MARK kinds. RECORDING: what follows creates again everything it
 * uses, so the stream from here replays on its own (a browser recording
 * starts here: raster3d_gpu_record). */
enum { GPU_MARK_RECORDING = 1 };

/* The pool (version 9): a read-only storage buffer of GPU_POOL_BYTES every
 * draw binds at WGSL_POOL_BINDING. Its writes only ever append, from offset
 * 0 again after GPU_POOL_WRAP: the consumer submits what it holds before
 * applying a wrapping write, since those commands read the old contents. */
#define GPU_POOL_BYTES (16u << 20)
#define GPU_POOL_WRAP 1u
typedef struct Gpu_Rec_Pool_Write {
  uint32_t offset; /* bytes, a multiple of 4 */
  uint32_t bytes;  /* a multiple of 4 */
  uint32_t flags;  /* GPU_POOL_WRAP */
  uint32_t reserved;
} Gpu_Rec_Pool_Write;

/* Texture formats (the WebGPU format each maps to, in gpu-records.ts). */
enum {
  GPU_FMT_NONE = 0,
  GPU_FMT_RGBA8_UNORM,
  GPU_FMT_RGBA8_SRGB,
  GPU_FMT_BGRA8_UNORM,
  GPU_FMT_RGBA16_FLOAT,
  GPU_FMT_RGBA32_FLOAT,
  GPU_FMT_R8_UNORM,
  GPU_FMT_RG8_UNORM,
  GPU_FMT_R16_FLOAT,
  GPU_FMT_RG16_FLOAT,
  GPU_FMT_R32_FLOAT,
  GPU_FMT_RG32_FLOAT,
  GPU_FMT_RG11B10_UFLOAT,
  GPU_FMT_RGB10A2_UNORM,
  GPU_FMT_R32_UINT,
  GPU_FMT_RG32_UINT,
  GPU_FMT_RGBA32_UINT,
  GPU_FMT_RGBA16_UINT,
  GPU_FMT_RGBA8_UINT,
  GPU_FMT_DEPTH16,
  GPU_FMT_DEPTH24_STENCIL8,
  GPU_FMT_DEPTH32F,
  GPU_FMT_DEPTH32F_STENCIL8,
  GPU_FMT_BGRA8_SRGB,
  GPU_FMT_STENCIL8,
  GPU_FMT_RGBA16_SINT,
  GPU_FMT_RGBA32_SINT,
  GPU_FMT_R32_SINT,
  /* Version 8: block-compressed formats, uploaded as they are where the
   * device supports them (texture-compression-bc / -astc). */
  GPU_FMT_BC1_UNORM,
  GPU_FMT_BC1_SRGB,
  GPU_FMT_BC2_UNORM,
  GPU_FMT_BC2_SRGB,
  GPU_FMT_BC3_UNORM,
  GPU_FMT_BC3_SRGB,
  GPU_FMT_BC4_UNORM,
  GPU_FMT_BC4_SNORM,
  GPU_FMT_BC5_UNORM,
  GPU_FMT_BC5_SNORM,
  GPU_FMT_BC6H_UFLOAT,
  GPU_FMT_BC6H_FLOAT,
  GPU_FMT_BC7_UNORM,
  GPU_FMT_BC7_SRGB,
  /* ASTC footprints in WebGPU's order (4x4, 5x4, 5x5, 6x5, 6x6, 8x5, 8x6,
   * 8x8, 10x5, 10x6, 10x8, 10x10, 12x10, 12x12), each UNORM then sRGB. */
  GPU_FMT_ASTC_FIRST,
  GPU_FMT_ASTC_LAST = GPU_FMT_ASTC_FIRST + 27,
  GPU_FMT_RGBA16_UNORM, /* version 21; only with GPU_DEVICE_NORM16 */
  GPU_FMT_R16_UNORM,    /* version 22; likewise */
  GPU_FMT_RG16_UNORM,   /* version 33; likewise, and the three after it */
  GPU_FMT_R16_SNORM,
  GPU_FMT_RG16_SNORM,
  GPU_FMT_RGBA16_SNORM,
  GPU_FMT_COUNT,
};
#define GPU_ASTC_FOOTPRINTS 14u
/* The layers a texture may have on any WebGPU device (maxTextureArrayLayers'
 * default). Creating one with more fails, and with it every submission that
 * binds it. */
#define GPU_MAX_ARRAY_LAYERS 256u

/* Device support for the compressed formats (raster3d_set_gpu_compression),
 * and 32-lane subgroups (WebGPU "subgroups" with a subgroup size of 32:
 * compute programs' warp shuffles and votes run on the GPU). */
#define GPU_COMPRESSION_BC 1u
#define GPU_COMPRESSION_ASTC 2u
#define GPU_DEVICE_SUBGROUPS 4u
/* WebGPU "float32-filterable": R32/RG32/RGBA32 float take the hardware
 * sampler's filtering instead of the shader's. */
#define GPU_DEVICE_FLOAT32_FILTERABLE 8u
/* Storage buffer bindings and buffers of GPU_LARGE_BUFFER_BYTES: a vertex
 * pool that thrashes may grow to that size (raster3d.c vpool_frame). */
#define GPU_DEVICE_LARGE_BUFFERS 16u
/* 28 inter-stage vectors and vertex attributes: draws pass up to
 * WGSL_MAX_VARYINGS varyings (else WGSL_BASE_VARYINGS). */
#define GPU_DEVICE_WIDE_VARYINGS 32u
#define GPU_WIDE_VARYINGS_LIMIT 28u
/* WebGPU "texture-formats-tier1": 16-bit normalized render targets (r16,
 * rg16 and rgba16, unorm and snorm), exact where a half float keeps 11 of
 * the 16 bits. */
#define GPU_DEVICE_NORM16 64u
/* WebGPU "clip-distances": a vertex stage's user clip planes clip in the
 * rasteriser (else its pixel program discards behind them). */
#define GPU_DEVICE_CLIP_DISTANCES 128u
/* WebGPU "dual-source-blending": the GPU_BF_SRC1 factors. */
#define GPU_DEVICE_DUAL_SOURCE 256u
/* GPU_MORE_TEXTURES_LIMIT sampled textures a shader stage: draws and
 * dispatches bind up to WGSL_MAX_TEXTURES (else WGSL_BASE_TEXTURES). */
#define GPU_DEVICE_MORE_TEXTURES 512u
#define GPU_MORE_TEXTURES_LIMIT 32u
#define GPU_LARGE_BUFFER_BYTES (384u << 20)

#define GPU_USAGE_SAMPLED 1u
#define GPU_USAGE_RENDER 2u /* render attachment (also copy source / destination) */

/* levels: mip levels (1 = none). The producer uploads level 0; the
 * consumer builds the rest from it (a box filter) after each upload
 * (version 2; a version-1 record ends after `usage`, one level). */
typedef struct Gpu_Rec_Texture_Create {
  uint32_t id, format, width, height, layers, usage, levels, reserved;
} Gpu_Rec_Texture_Create;

typedef struct Gpu_Rec_Texture_Write {
  uint32_t id, x, y, width, height, layer, bytes_per_row, data_bytes; /* then data_bytes of rows */
} Gpu_Rec_Texture_Write;

/* Texels [y, y + height) of level `level` (whole rows; width and height
 * in texels, rounded up to whole blocks; y a multiple of the block
 * height); bytes_per_row is one row of blocks. */
typedef struct Gpu_Rec_Texture_Write_Level {
  uint32_t id, level, layer, y, width, height, bytes_per_row, data_bytes; /* then data_bytes of rows */
} Gpu_Rec_Texture_Write_Level;

#define GPU_CLEAR_COLOR 1u
#define GPU_CLEAR_DEPTH 2u
#define GPU_CLEAR_STENCIL 4u

typedef struct Gpu_Rec_Clear {
  uint32_t color_id;     /* 0: no colour target */
  uint32_t color_mask;   /* RGBA write bits */
  uint32_t color[4];     /* f32 bits (or raw integers for integer formats) */
  uint32_t depth_id;     /* 0: no depth target */
  uint32_t flags;        /* GPU_CLEAR_* */
  uint32_t depth;        /* f32 bits */
  uint32_t stencil;
  uint32_t stencil_mask; /* bits of the stencil value written */
  int32_t rect[4];       /* x, y, width, height */
} Gpu_Rec_Clear;

/* Blend factors / ops / compare functions: WebGPU's, by index into the
 * tables in gpu-records.ts. */
enum {
  GPU_BF_ZERO, GPU_BF_ONE, GPU_BF_SRC, GPU_BF_ONE_MINUS_SRC, GPU_BF_SRC_ALPHA, GPU_BF_ONE_MINUS_SRC_ALPHA,
  GPU_BF_DST, GPU_BF_ONE_MINUS_DST, GPU_BF_DST_ALPHA, GPU_BF_ONE_MINUS_DST_ALPHA, GPU_BF_SRC_ALPHA_SATURATED,
  GPU_BF_CONSTANT, GPU_BF_ONE_MINUS_CONSTANT,
  /* Version 25, only with GPU_DEVICE_DUAL_SOURCE: the pixel program's second colour. */
  GPU_BF_SRC1, GPU_BF_ONE_MINUS_SRC1, GPU_BF_SRC1_ALPHA, GPU_BF_ONE_MINUS_SRC1_ALPHA,
};
enum { GPU_BOP_ADD, GPU_BOP_SUBTRACT, GPU_BOP_REVERSE_SUBTRACT, GPU_BOP_MIN, GPU_BOP_MAX };
enum {
  GPU_CMP_NEVER, GPU_CMP_LESS, GPU_CMP_EQUAL, GPU_CMP_LESS_EQUAL, GPU_CMP_GREATER, GPU_CMP_NOT_EQUAL,
  GPU_CMP_GREATER_EQUAL, GPU_CMP_ALWAYS,
};
enum {
  GPU_SOP_KEEP, GPU_SOP_ZERO, GPU_SOP_REPLACE, GPU_SOP_INVERT, GPU_SOP_INCREMENT_CLAMP, GPU_SOP_DECREMENT_CLAMP,
  GPU_SOP_INCREMENT_WRAP, GPU_SOP_DECREMENT_WRAP,
};

#define GPU_MAX_TARGETS 8u

typedef struct Gpu_Rec_Target {
  uint32_t id;
  uint32_t write_mask;   /* RGBA bits */
  uint32_t blend;        /* 0 / 1 */
  uint32_t color_op, color_src, color_dst, alpha_op, alpha_src, alpha_dst;
} Gpu_Rec_Target;

typedef struct Gpu_Rec_Stencil_Face {
  uint32_t fail, depth_fail, pass, compare;
} Gpu_Rec_Stencil_Face;

#define GPU_VARYING_MAX 16u

typedef struct Gpu_Rec_Draw {
  uint32_t shader_id;
  uint32_t target_count;
  Gpu_Rec_Target targets[GPU_MAX_TARGETS];
  uint32_t depth_id;
  uint32_t depth_test, depth_write, depth_compare;
  uint32_t stencil;      /* 0 / 1 */
  Gpu_Rec_Stencil_Face stencil_front, stencil_back;
  uint32_t stencil_read_mask, stencil_write_mask, stencil_ref;
  uint32_t blend_constant[4]; /* f32 bits */
  int32_t scissor[4];         /* x, y, width, height */
  uint32_t varying_count;     /* vec4 varyings after the position and 1/w */
  uint32_t flat_mask;         /* bit per varying: not interpolated (u32) */
  uint32_t binding_count;     /* Gpu_Rec_Binding entries follow */
  uint32_t vertex_count;      /* vertices (a triangle list) follow the bindings */
  /* Version 3: a GPU vertex stage. vs_shader_id 0: vertices are already
   * transformed (GPU_VERTEX_HEADER_WORDS + varyings each; cullMode none).
   * Otherwise each vertex is (1 + vertex_input_count) x vec4<u32> - the
   * vertex and instance id, then the program's input vectors - run through
   * shader vs_shader_id's `vs`, with cull_mode (GPU_CULL_*) and front_face
   * (GPU_FRONT_*) for the pipeline. */
  uint32_t vs_shader_id;
  uint32_t vertex_input_count;
  uint32_t cull_mode;
  uint32_t front_face;
  /* Version 4: with a vertex stage, index_count > 0 means the vertex_count
   * vertices are each draw's distinct ones and index_count u32 indices into
   * them (a triangle list, each triangle's provoking vertex first) follow
   * the vertices. */
  uint32_t index_count;
  /* Version 5: GPU_DRAW_VERTEX_PULL - no vertices; the index_count indices
   * are guest vertex ids (the shader's vertex_index) and the vertex stage
   * decodes its inputs from vertex buffer bytes in the data binding
   * (gpu/wgsl.h WGSL_DRAW_VS_INPUTS). */
  uint32_t flags;
  /* Version 10: polygon offset for filled triangles (all 0: none) - the
   * constant in units of the depth format's resolution, the slope factor
   * and the clamp (f32 bits), as WebGPU's depthBias* take them. */
  int32_t depth_bias;
  uint32_t depth_bias_slope;
  uint32_t depth_bias_clamp;
  /* Version 16: with GPU_DRAW_POOLED_INDICES, no indices follow: the
   * index_count indices (u32, or u16 with GPU_DRAW_INDEX16) are the guest's
   * own, at byte index_offset of buffer index_buffer, each plus base_vertex
   * (drawIndexed's baseVertex) the guest vertex id. */
  uint32_t index_buffer;
  uint32_t index_offset;
  int32_t base_vertex;
} Gpu_Rec_Draw;
_Static_assert(sizeof(Gpu_Rec_Draw) % 8u == 0u, "a draw's tail data starts aligned");

#define GPU_DRAW_VERTEX_PULL 1u
/* Version 13: depth is clamped at the near and far planes, not clipped
 * there (SET_VIEW_VOLUME_CLIP_CONTROL's clamp bits): WebGPU's
 * unclippedDepth. */
#define GPU_DRAW_UNCLIPPED_DEPTH 2u
/* Version 15: a vertex-stage draw whose indices are one-pixel points (a
 * point list), not triangles. */
#define GPU_DRAW_POINTS 4u
/* Version 16: the indices are read from a buffer (index_buffer). */
#define GPU_DRAW_POOLED_INDICES 8u
/* Version 24: bits 16-31 of flags hold the instances the draw makes, less
 * one; more than one only with GPU_DRAW_VERTEX_PULL. The vertex stage adds
 * WebGPU's instance_index (from 0) to the instance id in its constants. */
#define GPU_DRAW_INSTANCES_SHIFT 16u
#define GPU_DRAW_MAX_INSTANCES 65536u
#define GPU_DRAW_INDEX16 16u
/* Version 19: with GPU_DRAW_POOLED_INDICES, the indices are a triangle
 * strip (WebGPU's triangle-strip), restarted at the index format's
 * all-ones value (stripIndexFormat) - not a triangle list. */
#define GPU_DRAW_STRIP 32u

#define GPU_CULL_NONE 0u
#define GPU_CULL_FRONT 1u
#define GPU_CULL_BACK 2u
#define GPU_FRONT_CCW 0u
#define GPU_FRONT_CW 1u

#define GPU_BIND_DATA 1u    /* read-only storage buffer: Gpu_Rec_Binding, then `bytes` of data (a multiple of 8) */
#define GPU_BIND_TEXTURE 2u /* texture_2d_array, or a cube map's view (gpu/wgsl.h); `bytes` = GPU_BIND_* flags below */
#define GPU_BIND_SAMPLER 3u /* filtering sampler; `texture_id` = GPU_SAMPLER_* state */
#define GPU_BIND_BUFFER 4u  /* read-write storage buffer: `texture_id` = a BUFFER_CREATE id, whole (version 6) */
#define GPU_BIND_FILTERED 1u
/* A TEXTURE binding of a depth-stencil texture's stencil (version 23): a
 * stencil-only view, sampled as uint. */
#define GPU_BIND_STENCIL 2u
/* A TEXTURE binding sampled as a cube map (version 26), always with
 * GPU_BIND_FILTERED: a view of dimension "cube" over the texture's first
 * GPU_CUBE_FACES layers, or with GPU_BIND_CUBE_ARRAY "cube-array" over its
 * whole cube maps. The program declares it texture_cube(_array)<f32>. */
#define GPU_BIND_CUBE 4u
#define GPU_BIND_CUBE_ARRAY 8u
#define GPU_CUBE_FACES 6u
/* A TEXTURE binding read the other way about sRGB than its texture was made
 * (version 29): an 8-bit sRGB texture through a view of its plain format (the
 * bytes as they are), a plain one through its sRGB format (decoded). */
#define GPU_BIND_OTHER_GAMMA 16u
/* A BUFFER binding (stream version 14) the shader writes: read-write
 * storage (else read-only). */
#define GPU_BIND_WRITABLE 1u
/* An image the pixel program stores to (version 27): `texture_id` a 32-bit
 * uint render texture of one layer and level, `bytes` its bytes per row in
 * the storage buffer the program sees (a multiple of GPU_IMAGE_ROW_ALIGN).
 * The consumer copies the texture there before the draw and back after it;
 * the draw has a render pass of its own. */
#define GPU_BIND_IMAGE 5u
#define GPU_IMAGE_ROW_ALIGN 256u
/* An image a compute program stores to (version 34): `texture_id` a colour
 * texture of one level, bound write-only as a storage texture of all its
 * layers. `bytes` of texture ids follow the binding, one u32 a layer: after
 * the dispatch layer k is copied to texture ids[k], the render target that
 * is that slice (0: to none). No ids: the texture itself is the image. */
#define GPU_BIND_STORE 6u
/* Sampler state: bit 0 magnification linear (else nearest), then 2 bits per
 * axis u, v, w: 0 repeat, 1 mirror-repeat, 2 clamp-to-edge; bit 7
 * minification linear, bit 8 linear between mip levels (version 2). */
#define GPU_SAMPLER_LINEAR 1u
#define GPU_SAMPLER_WRAP_SHIFT(axis) (1u + 2u * (axis))
#define GPU_SAMPLER_MIN_LINEAR (1u << 7)
#define GPU_SAMPLER_MIP_LINEAR (1u << 8)

typedef struct Gpu_Rec_Binding {
  uint32_t kind;
  uint32_t binding;
  uint32_t bytes;        /* DATA, STORE: data bytes that follow; TEXTURE: GPU_BIND_FILTERED, _STENCIL, _CUBE, _CUBE_ARRAY, _OTHER_GAMMA or 0; IMAGE: bytes per row */
  uint32_t texture_id;   /* TEXTURE, IMAGE, STORE: the texture; SAMPLER: its state */
} Gpu_Rec_Binding;

/* Vertex: x, y (WebGPU NDC), z, 1/w (f32), then varying_count x 4 u32.
 * Front-facing triangles wind counter-clockwise in NDC (y up), back-facing
 * ones clockwise: the producer has culled already (cullMode none), the
 * winding only feeds @builtin(front_facing). */
#define GPU_VERTEX_HEADER_WORDS 4u

/* A BUFFER_WRITE's flag (version 28): no record since the last PRESENT reads
 * the bytes this write changes, so it may go in ahead of them - the consumer
 * need not end its render pass to put it in between. */
#define GPU_BUFFER_WRITE_UNREAD 1u

typedef struct Gpu_Rec_Buffer_Write {
  uint32_t id, offset, bytes;
  uint32_t flags; /* GPU_BUFFER_WRITE_* */
} Gpu_Rec_Buffer_Write;

/* What the GPU wrote to a mirror that a larger one replaces: guest memory
 * never had it. Offsets and bytes are multiples of 4. */
typedef struct Gpu_Rec_Buffer_Copy {
  uint32_t source, destination, source_offset, destination_offset, bytes;
} Gpu_Rec_Buffer_Copy;

/* A compute dispatch: shader_id is a SHADER record holding a compute
 * program (gpu/wgsl.h, @compute fn cs); one DATA binding (binding 0, its
 * bytes inline as a draw's), then BUFFER bindings for its global-memory
 * windows. Ordered with draws as the stream orders them. Version 30: a
 * program that declares the constant pool (P) is bound it, as a draw's is -
 * a vertex program that streams its outputs out (WGSL_SO_VERTICES).
 * Version 34: STORE bindings for the images it stores to. */
typedef struct Gpu_Rec_Compute {
  uint32_t shader_id;
  uint32_t grid[3];
  uint32_t binding_count;
} Gpu_Rec_Compute;

/* A COPY's conversion (version 31). The 2D engine moves colours, not bytes:
 * it decodes a source named with an sRGB format and encodes for a
 * destination named with one. With both or neither, what the texels hold
 * is kept. */
#define GPU_COPY_AS_IT_IS 0u
#define GPU_COPY_TO_LINEAR 1u /* an sRGB source, a plain destination */
#define GPU_COPY_TO_SRGB 2u   /* a plain source, an sRGB destination */
typedef struct Gpu_Rec_Copy {
  uint32_t src_id, dst_id;
  int32_t src_rect[4], dst_rect[4]; /* x, y, width, height; a negative source size reads backwards */
  uint32_t filter;                  /* 0 nearest, 1 linear (when scaling) */
  uint32_t dst_layer;               /* version 7: the destination's array layer (a 3D texture's slice) */
  uint32_t dst_level;               /* version 12: the destination's mip level (a cube map's) */
  uint32_t convert;                 /* version 31: GPU_COPY_* */
} Gpu_Rec_Copy;

#define GPU_PRESENT_FLIP_X 1u
#define GPU_PRESENT_FLIP_Y 2u

typedef struct Gpu_Rec_Present {
  uint32_t id;
  int32_t rect[4];  /* the source rectangle shown */
  uint32_t flags;   /* GPU_PRESENT_FLIP_* */
} Gpu_Rec_Present;

#endif /* SWITCH_GPU_GPU_RECORDS_H */

/**
 * Maxwell pixel programs -> WGSL (§13, the WebGPU renderer).
 *
 * The CPU does everything up to the rasteriser (vertex programs, assembly,
 * clipping, the viewport transform) and sends screen-space triangles whose
 * varyings are already divided by w where the program interpolates them
 * perspective-correct (gpu_records.h); the generated vertex stage passes
 * them on times w (the GPU interpolates perspective-correct), and the fragment stage is the pixel program translated
 * instruction by instruction with the interpreter's semantics
 * (maxwell_shader.c is the reference):
 *
 *   - registers, predicates and condition codes are function variables;
 *   - straight-line programs translate directly; anything with branches,
 *     SSY/SYNC, PBK/BRK, PCNT/CONT or CAL/RET runs in a pc-dispatch loop
 *     (one invocation is one lane, so the flow stacks are plain arrays);
 *   - IPA reads the screen-linear varyings (as attr_in does): each
 *     perspective-interpolated varying times the fragment's 1/w; position
 *     x/y come from @builtin(position) (pixel centres), z likewise, w is
 *     its 1/w;
 *   - quad operations (SHFL.BFLY 1/2, FSWZADD) become dpdxFine/dpdyFine on
 *     the quad's pixel parity;
 *   - textures are bound per draw: each texture instruction reads the
 *     binding the caller resolved for it (Wgsl_Program_Desc.binding_of).
 *     Every texture is a texture_2d_array (cube faces and 3D slices are
 *     layers, as the reference decodes them) read with textureLoad; wrap,
 *     border, bilinear filtering, depth compare and the swizzle are done
 *     in the shader from the draw constants, exactly as texture.c does,
 *     so sampler state never changes the WGSL (level 0, as the reference).
 *     Where the descriptor allows (hw_sample_mask), plain samples use a
 *     hardware sampler instead - one tap rather than four loads. A cube map
 *     whose sampler filters across its faces' edges is then a texture_cube
 *     (hw_cube_mask), sampled by its direction.
 *
 * Bindings (group 0): 0 = the draw's data (one read-only storage buffer of
 * u32: the draw constants below, then the constant buffers the program
 * reads, wherever the constant-buffer table says - one binding however many
 * slots are used, under WebGPU's 8-storage-buffer default);
 * WGSL_TEXTURE_BINDING(i) = texture i.
 *
 * Draw constants (u32 words):
 *   0 surface height (f32)   1 flags (WGSL_DRAW_LOWER_LEFT)
 *   2 alpha test: 0 off, else 1 + function (0 NEVER .. 7 ALWAYS: alpha OP ref)
 *   3 alpha reference (f32)
 *   WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEX_PARAM_WORDS * i: texture i's sampler
 *   state - flags (WGSL_TEXP_*), wrap (TSC modes, 4 bits each: u, v, p),
 *   swizzle (TEX_SOURCE_* 4 bits each: x, y, z, w), mip levels, compare
 *   function (0 NEVER .. 7 ALWAYS: ref OP texel), LOD bias, min LOD, max LOD
 *   (f32), border (f32 x 4), size (width | height << 16; 0: the GPU texture's).
 *   WGSL_DRAW_CBUF_TABLE + 2 * slot: constant buffer `slot`'s first word in
 *   this buffer and its size in words (0: unbound, reads 0).
 */
#ifndef SWITCH_GPU_WGSL_H
#define SWITCH_GPU_WGSL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gpu/maxwell_shader.h"

/* Textures of a draw or dispatch: WGSL_BASE_TEXTURES (WebGPU's default per
 * stage), or on a GPU_DEVICE_MORE_TEXTURES device as many as the guest's own
 * 32 per stage: Kirby and the Forgotten Land's terrain blends four ground
 * layers with 17. No device has more than 16 samplers a stage, so those past
 * the base are always filtered in the shader (never in hw_sample_mask), and
 * bind after everything else (WGSL_TEXTURE_BINDING). */
#define WGSL_BASE_TEXTURES 16u
#define WGSL_MAX_TEXTURES 32u
#define WGSL_DATA_BINDING 0u
#define WGSL_TEXTURE_BINDING_BASE 1u
#define WGSL_SAMPLER_BINDING_BASE (WGSL_TEXTURE_BINDING_BASE + WGSL_BASE_TEXTURES) /* + i: texture i's sampler */
#define WGSL_NO_BINDING 0xffu
#define WGSL_POINT_COORD_CENTRE 0xffu
#define WGSL_CLIP_VECTORS(planes) (((uint32_t)__builtin_popcount(planes) + 3u) / 4u) /* inter-stage vectors clip distances take */
#define WGSL_MAX_TARGETS 8u
#define WGSL_DRAW_SURFACE_HEIGHT 0u /* draw-constant words */
#define WGSL_DRAW_FLAGS 1u
#define WGSL_DRAW_ALPHA_FUNC 2u
#define WGSL_DRAW_ALPHA_REF 3u
#define WGSL_DRAW_CBUF_TABLE 4u
/* Vertex programs on the GPU (WGSL_STAGE vertex): their own constant
 * buffer table, then the viewport the CPU path applies in to_screen. */
#define WGSL_DRAW_VS_CBUF_TABLE (WGSL_DRAW_CBUF_TABLE + 2u * SM_CBUF_SLOTS)
#define WGSL_DRAW_VIEWPORT (WGSL_DRAW_VS_CBUF_TABLE + 2u * SM_CBUF_SLOTS)
#define WGSL_VP_SCALE 0u      /* f32 x, y, z */
#define WGSL_VP_OFFSET 3u     /* f32 x, y, z */
#define WGSL_VP_TARGET 6u     /* f32 target width, height (the NDC mapping) */
#define WGSL_VP_FLAGS 8u      /* WGSL_VP_TRANSFORM */
#define WGSL_VP_SWIZZLE 9u    /* the guest's viewport swizzle: per component c, bits 4c..4c+2
                                 hold (source component << 1) | negate */
#define WGSL_VP_WORDS 10u
#define WGSL_VP_TRANSFORM 1u  /* the viewport transform is enabled */
#define WGSL_VP_SWIZZLE_SHIFT 4u
#define WGSL_VP_SWIZZLE_NEGATE 1u
#define WGSL_VP_SWIZZLE_IDENTITY 0x6420u /* +x, +y, +z, +w */
/* Vertex pulling (Wgsl_Program_Desc.vertex_pull): per vertex input location
 * l, words WGSL_DRAW_VS_INPUTS + 4 l: the byte offset in this buffer of its
 * stream's first copied element, the stride (bits 0-11) | WGSL_VSI_ACTIVE |
 * WGSL_VSI_INSTANCED, the guest's VERTEX_ATTRIB word (offset, size, type,
 * BGRA swap), and the vertex id of the first copied element (an instanced
 * input: see WGSL_VSI_DIVISOR_MASK). Then the instance id, the first
 * instance's in a record of several. */
#define WGSL_DRAW_VS_INPUTS (WGSL_DRAW_VIEWPORT + WGSL_VP_WORDS)
#define WGSL_VSI_WORDS 4u
#define WGSL_VSI_MAX 16u
#define WGSL_VSI_STRIDE_MASK 0xfffu
#define WGSL_VSI_ACTIVE 0x40000000u    /* else the input reads (0, 0, 0, 1) */
#define WGSL_VSI_INSTANCED 0x80000000u /* the elements of the draw's instances; word 3 says which is whose */
/* Word 3 of an instanced input: 0 when every instance reads the first
 * element copied, else instance i of the record reads element
 * (phase + i) / divisor. */
#define WGSL_VSI_DIVISOR_MASK 0xffffu
#define WGSL_VSI_PHASE_SHIFT 16u
#define WGSL_VSI_RESIDENT 0x20000000u  /* the stream is read from R (a GPU mirror), at word 0's byte offset */
#define WGSL_DRAW_VS_INSTANCE (WGSL_DRAW_VS_INPUTS + WGSL_VSI_WORDS * WGSL_VSI_MAX)
/* The layer the draw renders into (raster3d's layered draws): what a pixel
 * program reads as its layer input (gl_Layer). */
#define WGSL_DRAW_LAYER (WGSL_DRAW_VS_INSTANCE + 1u)
/* Global memory a vertex program reads (wgsl_find_globals): per buffer k,
 * words WGSL_DRAW_GLOBALS + 4 k hold its base address (low, high), its size
 * and the byte offset in this buffer where its bytes were copied. */
#define WGSL_MAX_GLOBALS 4u
/* BRX jump tables (Wgsl_Brx_Tables): instructions per program, targets in all. */
#define WGSL_MAX_BRX 16u
#define WGSL_MAX_BRX_TARGETS 256u
#define WGSL_GLOBAL_WORDS 4u
#define WGSL_DRAW_GLOBALS (WGSL_DRAW_VS_INSTANCE + 2u)
/* The pixel program's global memory, the same four words per buffer. */
#define WGSL_DRAW_PS_GLOBALS (WGSL_DRAW_GLOBALS + WGSL_GLOBAL_WORDS * WGSL_MAX_GLOBALS)
/* Each bound texture's parameter words, last: a draw's constants end after
 * the textures it binds (WGSL_DRAW_CONSTANTS_FOR), not after all
 * WGSL_MAX_TEXTURES - Tears of the Kingdom sent ~1.5 KB of constants a draw,
 * most of them for textures no program bound. */
#define WGSL_DRAW_TEXTURE_PARAMS (WGSL_DRAW_PS_GLOBALS + WGSL_GLOBAL_WORDS * WGSL_MAX_GLOBALS)
#define WGSL_TEX_PARAM_WORDS 13u
#define WGSL_DRAW_CONSTANTS_FOR(textures) (WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEX_PARAM_WORDS * (textures))
#define WGSL_DRAW_CONSTANT_WORDS WGSL_DRAW_CONSTANTS_FOR(WGSL_MAX_TEXTURES)
/* Compute programs (desc->stage SM_STAGE_COMPUTE): global memory is a few
 * windows of GPU virtual memory, window k bound at
 * WGSL_CS_WINDOW_BINDING_BASE + k as a read-write array<u32>. Words
 * WGSL_CS_WINDOWS + 4 k hold its base address (low, high) and size in
 * bytes; an LDG/STG address inside no window reads 0 / writes nothing (the
 * interpreter's unmapped memory). The constant-buffer table is
 * WGSL_DRAW_CBUF_TABLE's. */
#define WGSL_CS_MAX_WINDOWS 6u /* with the data buffer, WebGPU's 8 storage buffers per stage minus one */
#define WGSL_CS_WINDOW_WORDS 4u
#define WGSL_CS_WINDOWS WGSL_DRAW_VS_INPUTS
/* Then the uniform buffers the program reads by address (desc->uniform_count;
 * a compute program has eight constant buffers to bind, and NVN's compiler
 * reads the rest as global memory): base address, size, and the word of this
 * buffer their bytes were copied to. Read only. */
#define WGSL_CS_UNIFORMS (WGSL_CS_WINDOWS + WGSL_CS_WINDOW_WORDS * WGSL_CS_MAX_WINDOWS)
#define WGSL_CS_MAX_UNIFORMS 10u
_Static_assert(WGSL_CS_UNIFORMS + WGSL_CS_WINDOW_WORDS * WGSL_CS_MAX_UNIFORMS <= WGSL_DRAW_VS_INSTANCE,
               "the windows and uniform buffers fit the vertex inputs' table");
#define WGSL_CS_WINDOW_BINDING_BASE (WGSL_SAMPLER_BINDING_BASE + WGSL_BASE_TEXTURES)
/* A pulled vertex program's second source: a GPU mirror holding vertex
 * streams a compute dispatch wrote (WGSL_VSI_RESIDENT inputs read it). */
#define WGSL_VS_RESIDENT_BINDING (WGSL_CS_WINDOW_BINDING_BASE + WGSL_CS_MAX_WINDOWS)
/* Draws (stream version 9): their constant buffers and global memory, read
 * as `P` - the constant-buffer table's offsets and WGSL_GLOBAL_WORDS' copy
 * offsets index this pool, not the data. Compute keeps them in the data. */
#define WGSL_POOL_BINDING (WGSL_VS_RESIDENT_BINDING + 1u)
/* Draws whose global memory is GPU mirrors (desc->global_windows, stream
 * version 14): buffer k of the vertex / pixel program bound here + k. */
#define WGSL_VS_WINDOW_BINDING_BASE (WGSL_POOL_BINDING + 1u)
#define WGSL_PS_WINDOW_BINDING_BASE (WGSL_VS_WINDOW_BINDING_BASE + WGSL_MAX_GLOBALS)
/* An image pass (desc->image_store): after the texture parameters, the
 * image's width, height and words per row; its texels are buffer I0. */
#define WGSL_DRAW_IMAGE_PARAMS(textures) WGSL_DRAW_CONSTANTS_FOR(textures)
#define WGSL_IMAGE_WORDS 3u
#define WGSL_PS_IMAGE_BINDING (WGSL_PS_WINDOW_BINDING_BASE + WGSL_MAX_GLOBALS)
_Static_assert(WGSL_PS_IMAGE_BINDING == 49u, "PS_IMAGE_BINDING in platform/web/bindings/gpu-records.ts");
/* The images a compute program stores to (desc->image_count): write-only
 * storage textures image0.., image k bound here + k. */
#define WGSL_CS_IMAGE_BINDING_BASE (WGSL_PS_IMAGE_BINDING + 1u)
#define WGSL_CS_MAX_IMAGES 4u        /* WebGPU's default maxStorageTexturesPerShaderStage */
#define WGSL_MORE_TEXTURES_BINDING_BASE (WGSL_CS_IMAGE_BINDING_BASE + WGSL_CS_MAX_IMAGES) /* texture WGSL_BASE_TEXTURES (version 35) */
_Static_assert(WGSL_MORE_TEXTURES_BINDING_BASE == 54u, "MORE_TEXTURES_BINDING_BASE in platform/web/bindings/gpu-records.ts");
#define WGSL_TEXTURE_BINDING(i) \
  ((i) < WGSL_BASE_TEXTURES ? WGSL_TEXTURE_BINDING_BASE + (i) : WGSL_MORE_TEXTURES_BINDING_BASE + (i) - WGSL_BASE_TEXTURES)
#define WGSL_CS_MAX_IMAGE_STORES 64u /* SUSTs of a program */
/* Stream output on the GPU (Wgsl_Program_Desc.stream_out): a pulled vertex
 * program as a compute program, one invocation a vertex, its outputs stored
 * into the buffer it also pulls its streams from (R, at
 * WGSL_CS_WINDOW_BINDING_BASE, read-write). Words WGSL_SO_VERTICES and
 * WGSL_SO_FIRST: how many vertices, and the first one's id. Then for each
 * buffer b, at WGSL_SO_BUFFER(b): the words from one vertex to the next, and
 * WGSL_SO_PLACES places the outputs go to - the word index in R the first
 * vertex has there, and the words [low, high) of R that place owns (a store
 * outside is dropped; low = high: no such place). They take the room of the
 * global-memory table, which such a program has no use for. */
#define WGSL_SO_BUFFERS 4u
#define WGSL_SO_MAX_WORDS 32u /* a vertex's words over all buffers */
#define WGSL_SO_PLACES 2u
#define WGSL_SO_PLACE_WORDS 3u
#define WGSL_SO_VERTICES WGSL_DRAW_GLOBALS
#define WGSL_SO_FIRST (WGSL_SO_VERTICES + 1u)
#define WGSL_SO_BUFFER_WORDS (1u + WGSL_SO_PLACES * WGSL_SO_PLACE_WORDS)
#define WGSL_SO_BUFFER(b) (WGSL_SO_FIRST + 1u + WGSL_SO_BUFFER_WORDS * (b))
#define WGSL_SO_WORKGROUP 64u
_Static_assert(WGSL_SO_BUFFER(WGSL_SO_BUFFERS) <= WGSL_DRAW_TEXTURE_PARAMS, "the stream-output words fit the global-memory table");
#define WGSL_CS_MAX_INVOCATIONS 256u   /* WebGPU's default maxComputeInvocationsPerWorkgroup */
#define WGSL_CS_MAX_SHARED_BYTES 16384u /* its default maxComputeWorkgroupStorageSize */
#define WGSL_VERTEX_ID_LOCATION 0u /* vertex input: vec4<u32>(vertex id, instance id, 0, 0) */
/* Varyings: WGSL_BASE_VARYINGS + 1/w fit WebGPU's default 16 inter-stage
 * vectors; a GPU_DEVICE_WIDE_VARYINGS device (28 inter-stage vectors and
 * vertex attributes, as Apple GPUs offer) takes WGSL_MAX_VARYINGS. A pixel
 * program reading more generic vectors reads 0 from the rest (Tears of the
 * Kingdom's campfire smoke, 15 and more, was black at 14). */
#define WGSL_BASE_VARYINGS 14u
#define WGSL_MAX_VARYINGS 27u
#define WGSL_DRAW_LOWER_LEFT 1u /* position y counts from the bottom */

/* Texture parameter words. */
#define WGSL_TEXP_FLAGS 0u
#define WGSL_TEXP_WRAP 1u
#define WGSL_TEXP_SWIZZLE 2u
#define WGSL_TEXP_LEVELS 3u
#define WGSL_TEXP_COMPARE 4u
#define WGSL_TEXP_LOD_BIAS 5u /* f32: the sampler's bias, in levels */
#define WGSL_TEXP_MIN_LOD 6u  /* f32: the sampler's level clamps (0, 0: level 0 only) */
#define WGSL_TEXP_MAX_LOD 7u
#define WGSL_TEXP_BORDER 8u
#define WGSL_TEXP_SIZE 12u   /* u32: the texture's width | height << 16 inside a larger GPU texture (a
                              * GOB-padded render target); 0: the GPU texture's own size */
/* Buffer textures past this width are folded into rows of it: the 2D size
 * every WebGPU device has (maxTextureDimension2D's default). */
#define WGSL_BUFFER_ROW_SHIFT 13u
#define WGSL_BUFFER_ROW (1u << WGSL_BUFFER_ROW_SHIFT)
#define WGSL_TEXP_SCALE 1u   /* coordinates are normalized (scale by the size) */
#define WGSL_TEXP_LINEAR 2u  /* bilinear (float formats only) */
#define WGSL_TEXP_CUBE 4u    /* cube map: direction -> face layer */
#define WGSL_TEXP_DEPTH_COMPARE 8u /* the sampler compares (shadow instructions) */
#define WGSL_TEXP_MIN_LINEAR 16u   /* bilinear below level 0 (minified, with a mip chain) */
#define WGSL_TEXP_3D 32u           /* a 3D texture: its slices are layers, r picks and blends them */
#define WGSL_TEXP_DREF_CLAMP 64u   /* fixed-point depth: compares clamp the reference to [0, 1] */

typedef enum Wgsl_Sample_Type {
  WGSL_SAMPLE_FLOAT,
  WGSL_SAMPLE_UINT,
  WGSL_SAMPLE_SINT,
} Wgsl_Sample_Type;

/* Everything the WGSL depends on beyond the program itself; equal
 * descriptors give equal text (the caller caches by it). */
typedef struct Wgsl_Program_Desc {
  /* Texture instruction at word w samples binding binding_of[w]
   * (WGSL_NO_BINDING: reads 0, 0, 0, 1). */
  uint8_t binding_of[SM_MAX_WORDS];
  uint32_t texture_count;
  uint8_t sample_type[WGSL_MAX_TEXTURES]; /* Wgsl_Sample_Type per texture */
  /* Bit per texture: plain samples (no depth compare) go through a
   * hardware sampler at WGSL_SAMPLER_BINDING_BASE + i - the texture is
   * filterable and its wrap modes are WebGPU's (repeat, mirror, clamp to
   * edge), so the result is the reference's (filtering weights aside). */
  uint32_t hw_sample_mask;
  /* Bit per texture, of hw_sample_mask's: a cube map the device samples as
   * one (GPU_BIND_CUBE), across its faces' edges; every instruction on it
   * is one wgsl_cube_use allows. cube_array_mask, of those: an array of
   * cube maps (GPU_BIND_CUBE_ARRAY). */
  uint32_t hw_cube_mask;
  uint32_t cube_array_mask;
  /* Textures bound as their stencil (GPU_BIND_STENCIL): not part of the
   * program, which sees them as uint textures (sample_type). */
  uint32_t stencil_mask;
  /* Textures read with the other sRGB conversion than their GPU format's
   * (GPU_BIND_OTHER_GAMMA): not part of the program either. */
  uint32_t other_gamma_mask;
  /* Bit per texture: not a 3D texture (WGSL_TEXP_3D never set for it), so
   * its samples carry no slice blend - a third of the code otherwise, and
   * of the time the GPU's compiler takes over the pipeline. */
  uint32_t planar_mask;
  /* Bit per texture: a buffer texture wider than a 2D texture may be, in
   * rows of WGSL_BUFFER_ROW texels (its width whole in WGSL_TEXP_SIZE). */
  uint32_t folded_mask;
  /* Varyings: generic input vector v arrives at location varying_location[v]
   * (0xff: not passed); flat_mask bit per location (not interpolated). */
  uint8_t varying_location[SM_ATTR_GENERIC_COUNT];
  uint32_t varying_count;
  uint32_t flat_mask;
  /* Render targets: target t receives colour (0 = no target), as integers
   * when target_int bit t is set. */
  uint32_t target_count;
  uint32_t target_int_mask;
  uint32_t target_sint_mask;
  /* Bit per target: a fixed-point format kept as floats, which clamp nothing:
   * its colour is clamped here, to 0..1 (unorm) or -1..1 (snorm), NaN to 0. */
  uint32_t target_unorm_mask;
  uint32_t target_snorm_mask;
  bool mrt;               /* each target gets its own colour (else target 0's) */
  bool drop_depth;        /* no depth target: a depth output is dropped (WebGPU rejects frag_depth without one) */
  /* Dual-source blending (WebGPU "dual-source-blending", one float target):
   * the colour outputs of target 1 are the second source of target 0. */
  bool dual_source;
  /* A pixel program's point coordinates: 1 + the location (counted in
   * varying_count) whose x, y are s, t; WGSL_POINT_COORD_CENTRE: a
   * one-pixel point's, its centre; 0: they read 0. */
  uint8_t point_coord;
  /* User clip distances of a vertex stage: bit per plane its program
   * writes and the draw enables. clip_varyings false: WebGPU's
   * clip_distances built-in ("clip-distances"), in the vertex module only.
   * True: vec4 varyings after the last one, in both stages' modules, and
   * the pixel program drops what lies behind a plane (its clip_planes: as
   * many low bits as the vertex stage has planes). */
  uint8_t clip_planes;
  bool clip_varyings;
  /* The stage: SM_STAGE_PIXEL, or SM_STAGE_VERTEX for a vertex program run
   * on the GPU. A vertex program's outputs must match its pixel program's
   * inputs: varying_count and flat_mask are the pixel program's, and
   * output_word[l][c] is the attribute word (SM_ATTRIBUTE_WORDS index)
   * feeding location l component c (0xffff: 0), sent as it is where
   * perspective[l] bit c is set and times w elsewhere, so IPA's value is
   * to_screen's (see emit_vout). Generic
   * input vector v arrives at vertex input input_location[v] (0xff: not
   * supplied; reads 0); input 0 is the vertex and instance id. */
  uint8_t stage;
  /* Vertex programs: the inputs are decoded in WGSL from raw vertex
   * buffer bytes in the data buffer (WGSL_DRAW_VS_INPUTS), with the vertex
   * id from @builtin(vertex_index); else they arrive as vertex attributes. */
  bool vertex_pull;
  uint8_t input_location[SM_ATTR_GENERIC_COUNT];
  uint32_t input_count;
  uint16_t output_word[WGSL_MAX_VARYINGS][4];
  uint8_t perspective[WGSL_MAX_VARYINGS];
  /* Vertex programs, pulled: the stream-output form (WGSL_SO_VERTICES). A
   * vertex stores so_comps[b] words to buffer b: the attribute words
   * so_word, the buffers' one after another. */
  bool stream_out;
  uint8_t so_comps[WGSL_SO_BUFFERS];
  uint8_t so_word[WGSL_SO_MAX_WORDS];
  /* Compute programs: the block (workgroup) size, the block's shared
   * memory, and how many global-memory windows are bound. */
  uint16_t block[3];
  uint32_t shared_bytes;
  uint32_t window_count;
  uint32_t uniform_count; /* uniform buffers read as global memory (WGSL_CS_UNIFORMS) */
  /* The images its SUSTs store to: each one's GPU_FMT_*, and the image of
   * each SUST, in the program's order. */
  uint32_t image_count, image_stores;
  uint8_t image_format[WGSL_CS_MAX_IMAGES];
  uint8_t image_of[WGSL_CS_MAX_IMAGE_STORES];
  /* Compute: the device runs 32-lane subgroups (WebGPU "subgroups"), so
   * warp shuffles and votes translate - in programs whose control flow
   * never diverges, where a subgroup is one warp at every instruction.
   * Pixel: ... so an automatic texture level inside a branch leaves out
   * the quad's lanes that went another way. */
  bool subgroups;
  /* Draws: the program's global memory (wgsl_find_globals' buffers) is GPU
   * mirrors bound at WGSL_VS_ / WGSL_PS_WINDOW_BINDING_BASE + k, not copies
   * in the pool: buffer k's words at WGSL_DRAW_GLOBALS / _PS_GLOBALS + 4 k
   * hold its base (low, high), size and byte offset in its mirror. A pixel
   * program's STGs then store there (read-write); else they are dropped. */
  bool global_windows;
  /* Two of a storing pixel program's buffers in one mirror: WebGPU refuses
   * a buffer in two writable bindings, so buffer k goes through the binding
   * of buffer window_shares[k] - 1, an earlier one with a binding of its
   * own; 0: buffer k has its own. */
  uint8_t window_shares[WGSL_MAX_GLOBALS];
  /* A pixel program whose SUSTs and SUREDs, all sm_image_store forms on one
   * image, go to I0; else they are dropped. */
  bool image_store;
  /* BRX jump tables as the bound constant buffers hold them
   * (wgsl_resolve_brx): the words each BRX can reach (bundle starts
   * already moved on to their first instruction); the structured
   * translation makes a BRX an if-chain over them. brx_known false:
   * every bundle start is a block - Pokemon Scarlet's 1,937-word lighting
   * pass became a dispatch switch of 727 cases, ~280 ms a frame on an M1. */
  bool brx_known;
  uint8_t brx_count;                  /* BRX instructions, each with its own targets: */
  uint16_t brx_pc[WGSL_MAX_BRX];      /* its word */
  uint16_t brx_first[WGSL_MAX_BRX];   /* its targets: brx_target[first .. first + n), distinct, table order */
  uint16_t brx_n[WGSL_MAX_BRX];
  uint16_t brx_target_count;
  uint16_t brx_target[WGSL_MAX_BRX_TARGETS];
} Wgsl_Program_Desc;

/* Each BRX's jump table, worked out from the program once: the offset
 * comes from LDC Rt = c[slot][Ri + first] just before it, Ri clamped by
 * IMNMX to entries - 1 (0: no clamp found; the table then runs until a
 * word is no target). resolvable false: some BRX does not follow that. */
typedef struct Wgsl_Brx_Tables {
  bool resolvable;
  uint32_t count;
  uint16_t pc[WGSL_MAX_BRX];
  uint8_t slot[WGSL_MAX_BRX];
  uint16_t first[WGSL_MAX_BRX];
  uint16_t entries[WGSL_MAX_BRX];
} Wgsl_Brx_Tables;
void wgsl_find_brx_tables(const Sm_Program *program, Wgsl_Brx_Tables *out);
/* desc->brx_known and the targets, from the tables' words in the bound
 * constant buffers (cbuf / cbuf_size per slot, as Sm_Env holds them). */
void wgsl_resolve_brx(const Sm_Program *program, const Wgsl_Brx_Tables *tables, const uint8_t *const *cbuf,
                      const uint32_t *cbuf_size, Wgsl_Program_Desc *desc);

/* The storage buffers a vertex program's LDGs read: each LDG's 64-bit
 * address is a buffer base from a constant buffer plus an offset -
 * IADD Rlo = Rx + c[slot][offset] (carry out), IADD.X Rhi = RZ +
 * c[slot][offset + 4] - as NVN's storage buffers compile; the buffer's
 * size is the word after (c[slot][offset + 8]). buffer_of[pc] is each
 * LDG's buffer (0xff: not an LDG). False when an LDG does not follow the
 * pattern, or the program writes global memory. */
typedef struct Wgsl_Globals {
  uint32_t count;
  uint8_t slot[WGSL_MAX_GLOBALS];
  uint16_t offset[WGSL_MAX_GLOBALS];
  uint8_t buffer_of[SM_MAX_WORDS];
  /* LDGs whose address registers are set differently on different
   * branches: bit k set = buffer k is a candidate too (the WGSL picks the
   * buffer the address falls in). */
  uint8_t also[SM_MAX_WORDS];
  char why[80]; /* when false: which LDG did not follow the pattern, and how */
} Wgsl_Globals;
bool wgsl_find_globals(const Sm_Program *program, Wgsl_Globals *out);
/* The WGSL texel format of a storage texture of `gpu_format` (GPU_FMT_*),
 * NULL where there is none. `tier1`: the device has WebGPU's
 * "texture-formats-tier1" (GPU_DEVICE_NORM16). */
const char *wgsl_storage_format(uint32_t gpu_format, bool tier1);
/* Where the handle of the bindless texture instruction at `pc` comes from:
 * a word of constant buffer `slot` at byte `offset`, when its register
 * holds that word on every path (loaded by MOV or LDC at a fixed place,
 * perhaps copied). False when it is computed, indexed or depends on the
 * path: only running the program tells it then. */
bool wgsl_trace_handle(const Sm_Program *program, uint32_t pc, uint32_t *slot, uint32_t *offset);
/* Pixel programs: as wgsl_find_globals, but STG is allowed - its address
 * traced like an LDG's where it can be (buffer_of; stores to an untraced
 * address keep a window-mode translation on the CPU), dropped in pool mode
 * (like ATOM / RED) so the draw renders; generic LD / ST still refuse. */
bool wgsl_find_pixel_globals(const Sm_Program *program, Wgsl_Globals *out);
/* Compute programs: the buffers its stores and atomics alone write
 * (buffer_of and `also` of each; 0xff: not traced). */
void wgsl_find_store_globals(const Sm_Program *program, Wgsl_Globals *out);
bool wgsl_reads_globals(const Sm_Program *program);
/* Whether `program` translated with `desc` stores to its windows: a pixel
 * program with STG in window mode (its mirrors bind read-write). */
bool wgsl_window_writes(const Sm_Program *program, const Wgsl_Program_Desc *desc);

/* The vertex-pulling decoder's WGSL (vword, vconv, vfetch over a global
 * `D: array<u32>`), as pulled vertex programs include it - for tests. */
const char *wgsl_vertex_pull_source(void);

typedef struct Wgsl_Result {
  char *text;          /* NUL-terminated; in the caller's buffer */
  size_t length;
  bool ok;             /* false: the program uses something not translated */
  char reason[160];    /* why not, when !ok */
  uint32_t cbuf_slots; /* bit per constant buffer the WGSL reads */
  bool dispatch;       /* its branches run in the dispatch loop, not as if / loop (wgsl.c) */
  const char *dispatch_why; /* ... because of this (a constant string), when dispatch */
} Wgsl_Result;

/* Translates `program` (a pixel program, or a vertex program when
 * desc->stage is SM_STAGE_VERTEX) for `desc` into `buffer`. A vertex
 * module's entry point is `vs`: its VOut is the pixel module's input, its
 * clip position reproduces to_screen's window coordinates once divided
 * by w, and its varyings are what gpu_put_vertex would have sent. */
Wgsl_Result wgsl_translate(const Sm_Program *program, const Wgsl_Program_Desc *desc, char *buffer, size_t capacity);

/* A descriptor from the program alone (tests, diagnostics, and the start
 * of a draw's): every generic input vector the SPH reads gets the next
 * location (flat when all its used components are constant-interpolated),
 * each texture instruction its own float binding while they last, and one
 * float target per render target the output map writes. At most
 * max_varyings vectors get a location (WGSL_BASE_VARYINGS or, on a wide
 * device, WGSL_MAX_VARYINGS). */
void wgsl_default_desc(const Sm_Program *program, Wgsl_Program_Desc *desc, uint32_t max_varyings);
/* wgsl_default_desc's fields after binding_of, worked out once per
 * program: per-draw setup (two descriptors a draw, ~3000 draws a frame in
 * Super Mario Odyssey's New Donk City) copies them instead, and
 * wgsl_default_desc_from gives the same descriptor as wgsl_default_desc. */
typedef struct Wgsl_Desc_Defaults {
  uint8_t tail[sizeof(Wgsl_Program_Desc) - offsetof(Wgsl_Program_Desc, texture_count)];
} Wgsl_Desc_Defaults;
void wgsl_desc_defaults(const Sm_Program *program, Wgsl_Desc_Defaults *defaults, uint32_t max_varyings);
void wgsl_default_desc_from(const Sm_Program *program, const Wgsl_Desc_Defaults *defaults, Wgsl_Program_Desc *desc,
                            uint32_t max_varyings);
/* What a texture instruction asks of a cube map the device samples
 * (Wgsl_Program_Desc.hw_cube_mask). */
typedef enum Wgsl_Cube_Use {
  WGSL_CUBE_NONE,  /* not possible: another dimension, a depth compare, a gather, a fetch, a texel offset */
  WGSL_CUBE_ANY,   /* a query of the texture itself: either form */
  WGSL_CUBE_ONE,   /* sampled as one cube map */
  WGSL_CUBE_ARRAY, /* sampled as an array of them */
} Wgsl_Cube_Use;
Wgsl_Cube_Use wgsl_cube_use(const Sm_Insn *in);

/* desc->binding_of over `program`'s words (all a translation or hash of it
 * reads) to WGSL_NO_BINDING: the whole 4 KB array, cleared several times
 * per draw, was ~240 MB of memset per frame in Tears of the Kingdom. With
 * the program's texture instructions all listed (sm_texture_pcs_complete)
 * only their entries: the only ones a translation or its hash reads. */
void wgsl_clear_bindings(Wgsl_Program_Desc *desc, const Sm_Program *program);

/* FNV-1a over the descriptor's meaningful bytes (the WGSL cache key, with
 * the program's hash). */
uint64_t wgsl_desc_hash(const Wgsl_Program_Desc *desc, const Sm_Program *program);

#endif /* SWITCH_GPU_WGSL_H */

/**
 * Maxwell 3D reference renderer (§13): executes CLEAR_SURFACE and draws
 * from the B197 register file in software, rendering straight into the
 * guest's render targets (block-linear or pitch, in guest memory), so
 * the existing vi/compositor present path shows the result and the CLI
 * can hash frames. Deviation from §13's "GPU worker translates to
 * WebGPU": this is the correctness oracle that path will be checked
 * against, and the path real homebrew uses today.
 *
 * Pipeline: index/vertex fetch (SET_VERTEX_ATTRIBUTE_A, vertex streams,
 * index buffer / vertex array / inline indices) -> vertex program
 * (maxwell_shader) -> clip (near/far and a wide guard band) -> viewport
 * transform -> half-space rasterizer (8 subpixel bits, top-left rule,
 * scissor / viewport clip / surface clip) -> pixel program -> depth test
 * -> blend (OGL and D3D factor/op enums) -> colour write mask -> render
 * target. Tessellation and geometry stages are not run; stencil is not
 * applied; textures sample level 0.
 *
 * Render targets live in a small cache of host-linear copies, loaded on
 * first use and written back by raster3d_flush (end of each submission,
 * and before anything else reads guest memory the GPU may have written:
 * DMA copies).
 */
#ifndef SWITCH_GPU_RASTER3D_H
#define SWITCH_GPU_RASTER3D_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common/workers.h"
#include "gpu/compute.h"
#include "gpu/maxwell_shader.h"
#include "gpu/texture.h"
#include "gpu/wgsl.h"

struct Gpu_Memory;
struct Gpu_Stream;

#define RASTER_BIND_GROUPS 5u
#define RASTER_SURFACES 12u
#define RASTER_MAX_SURFACE_BYTES ((size_t)2048 * 1280 * 4)
/* In GPU mode the software surfaces stand idle, and their storage holds a
 * target's guest bytes and its rows instead (Raster3d.staging, .gpu_rows):
 * room for 4096x4096 at 4 bytes. Kirby and the Forgotten Land draws a menu
 * board into a 2560x1376 RGBA8 target (14 MB); refused, it showed what its
 * memory held before. */
#define RASTER_MAX_GPU_TARGET_BYTES ((size_t)64 << 20)
/* The largest target drawn into in GPU mode. Its texels are on the GPU
 * alone; its guest bytes go up a band of rows at a time through the buffers
 * above. One over RASTER_MAX_GPU_TARGET_BYTES cannot come back: a read-back
 * is one piece (docs/NEXT.md, "read-back in pieces"). */
#define RASTER_MAX_GPU_DRAW_BYTES ((uint64_t)256 << 20)
#define RASTER_MAX_TARGET_SIDE 16384u /* the console's GPU has no larger */
/* The buffer of a render target read back for the guest's copies
 * (raster3d_gpu_read_back): 1280x720 RGBA8 fits. A larger one, up to
 * RASTER_MAX_GPU_TARGET_BYTES, comes back through Raster3d.gpu_rows. */
#define RASTER_READBACK_BYTES ((size_t)4 << 20)
/* Decoded shader programs (~100 KB each; a slot costs memory only once
 * used). Super Mario Odyssey's levels use ~600: at 160 the cache thrashed,
 * decoding a program in about one draw in five. */
#define RASTER_PROGRAMS 1024u
#define RASTER_PROGRAM_PLACES 8192u /* the addresses programs were read from (program_place) */
#define RASTER_PROGRAM_PLACE_WAYS 4u /* places an address may use: its own and the next three */
/* Cached texture descriptors. GPU mode keeps only the GPU copy of an
 * uploaded texture, so this count - not the pool - bounds the working
 * set: MK8DX's races sample well over 256 a frame (at 256 every texture
 * was evicted, re-decoded and re-uploaded about once a frame). Pokemon
 * Scarlet's city does the same to 2048: 1,200 textures and 110 MiB
 * uploaded a frame, 4.7 fps. Slots are filled from the first on and the
 * scans stop at the last used one (texture_slots). */
#define RASTER_TEXTURES 8192u
#define RASTER_TEXTURES_KEPT 2048u /* this many stay cached however long they are not used */
#define RASTER_TEXTURE_IDLE_FRAMES 300u
/* Descriptor-hash index (raster3d.c texture_find), rebuilt when half full:
 * four a slot, so that a full table is rebuilt once per RASTER_TEXTURES new
 * textures and not for each (Pokemon Scarlet's outdoors fill it). */
#define RASTER_TEXTURE_BUCKETS (RASTER_TEXTURES * 4u)
#define RASTER_SURFACE_VIEWS 32u
/* Decoded textures. A commercial scene's working set reaches ~500MB
 * (Silksong's first room: 29 textures, one a 64MB 4096x4096 atlas) - a
 * smaller pool re-decodes it every frame. The web heap is what remains of
 * the fixed linear memory beside guest RAM (§4), so it gets the most that
 * leaves the rest headroom. */
#ifdef __EMSCRIPTEN__
/* Web: GPU mode (the default) frees each decoded copy once it is uploaded,
 * so the pool only holds the textures being decoded now (the largest is a
 * 64MB atlas); 256MB leaves the fixed heap room for the game's own
 * allocations (512MB ran Node builds out of heap at Silksong's thread
 * creation). The software renderer evicts more at this size. */
#define RASTER_TEXTURE_POOL_BYTES ((size_t)256 * 1024 * 1024)
#else
#define RASTER_TEXTURE_POOL_BYTES ((size_t)1024 * 1024 * 1024)
#endif
/* Texture change detection: a sampled hash each frame, the whole texture
 * every RASTER_TEXTURE_FULL_EVERY frames. Each span is one guest read:
 * 16 of 256 bytes cost a quarter of the reads 64 of 64 did, for the same
 * bytes (a thousand textures checked per frame in Super Mario Odyssey's
 * New Donk City). */
#define RASTER_TEXTURE_SAMPLES 16u
#define RASTER_TEXTURE_SAMPLE_BYTES 256u
#define RASTER_TEXTURE_FULL_EVERY 30u
/* What a frame spends on those periodic whole hashes; a texture past it
 * keeps its sampled check until a later frame has room. Textures a level
 * loads together came due together every 30th frame: Super Mario
 * Odyssey's ~70 MB took one frame. */
#define RASTER_TEXTURE_PERIODIC_BYTES ((uint64_t)4 * 1024 * 1024)
/* A texture whose whole hash once found a change its samples missed (a
 * font atlas the game writes glyphs into) is watched: each frame one of
 * RASTER_TEXTURE_STRIPES stripes is hashed too, so a change shows within
 * that many frames, not when the periodic budget comes round (Tears of the
 * Kingdom's 8 MB atlas, drawn after the scene: up to 141 frames). More of
 * them when frames are long: RASTER_TEXTURE_WATCH_BYTES_PER_US of the last
 * frame's time, shared by the watched textures. Sixteen frames of Pokemon
 * Scarlet are over a second, in which a battle's messages missed the
 * letters they used first ("ue  used ackle!"); its 4 MB atlas is now
 * hashed whole every frame, while Super Smash Bros. Ultimate's 20 MB at 60
 * fps still take one or two stripes. */
#define RASTER_TEXTURE_STRIPES 16u
#define RASTER_TEXTURE_WATCH_BYTES_PER_US 128u
/* Pitch-linear textures are watched from their first frame: games give
 * that layout to memory the CPU writes, font atlases above all (Animal
 * Crossing, Tears of the Kingdom, Smash, Scarlet). A watched texture that
 * was not drawn in the last frame has every stripe hashed at once. */
/* The latest guest ranges a texture was seen changing in: one loaded anew
 * over the same bytes, by whatever descriptor, is watched from its first
 * frame. Pokemon Scarlet's font atlas, loaded anew, missed the letters
 * written just after for 30 frames ("ere, I'll open up a shortcut"). */
#define RASTER_TEXTURE_WATCHED_RANGES 64u
#define RASTER_TEXTURE_WATCH_US_MAX 100000u /* a longer frame was a stall */
/* A whole hash this many frames late is taken past the periodic budget
 * (a texture drawn after the scene's found it spent every frame). */
#define RASTER_TEXTURE_OVERDUE (4u * RASTER_TEXTURE_FULL_EVERY)
#define RASTER_TEXTURE_RAW_BYTES ((size_t)64 * 1024 * 1024) /* a 4096x4096 RGBA8 texture */
#define RASTER_INLINE_INDICES 0x10000u
#define RASTER_STREAMS 32u
#define RASTER_STREAM_WINDOW 0x1000u
#define RASTER_PROGRAM_READ_BYTES (SM_SPH_BYTES + SM_MAX_WORDS * 8u)
/* GPU mode (raster3d_set_gpu): render targets as GPU textures, shaders. */
/* Render targets live only on the GPU: dropping one loses its pixels.
 * MK8DX keeps well over 64 (light-probe faces and their mips at 32x32
 * and below, plus the frame's 1080p targets) - in a race over 2048, which
 * dropped and re-made ~800 targets a second at that size. Super Mario
 * Odyssey's Metro Kingdom keeps ~7000 (small probe targets): at 4096 it
 * dropped and re-made ~5000 a window and ran at 0.16 fps. */
#define RASTER_GPU_SURFACES 16384u
/* GPU mode: render targets' bytes past which a new one first evicts the
 * least recently used targets idle for RASTER_GPU_SURFACE_IDLE_FRAMES. A
 * game that draws a frame's target at a new address each frame (Super Mario
 * Odyssey's 640x720 R11G11B10, from a rotating pool) otherwise kept up to
 * the whole table alive - gigabytes - and the browser ran out of memory. */
#define RASTER_GPU_SURFACE_BUDGET ((uint64_t)1536u << 20)
#define RASTER_GPU_SURFACE_IDLE_FRAMES 120u
/* GPU mode: the most bytes sampled textures' GPU copies may hold. Past it
 * the least recently used copies are dropped (re-uploaded from guest
 * memory if sampled again). A guard, not a squeeze: on Apple silicon GPU
 * memory is system memory, and 2048 cached textures are unbounded in
 * bytes. TOTK's first scenes keep ~1.5GB (223 textures); at a 1GB budget
 * they re-uploaded 20x as much (21.7GB per 300 presents vs 1.1GB).
 * Render targets are not counted: they hold pixels nothing else has. */
#define RASTER_GPU_TEXTURE_BUDGET_BYTES ((uint64_t)2048 * 1024 * 1024)
#define RASTER_GPU_SURFACE_BUCKETS 8192u /* the address index over them (a power of two) */
/* Translated GPU shaders by descriptor hash (a power of two), probed at
 * most RASTER_GPU_SHADER_PROBES slots; past that one entry is replaced.
 * Tears of the Kingdom reaches ~1300 descriptors in its first minutes at
 * Lookout Landing: 1024 slots filled, were cleared and everything was
 * translated again: ~3000 translations for ~1300 shaders, 2.7 s of the
 * GPU thread against 1.5 s with one translation each. */
#define RASTER_GPU_SHADERS 8192u
#define RASTER_GPU_SHADER_PROBES 32u
/* 3D textures and cube maps assembled from render targets. Mario Kart 8
 * Deluxe's later courses use more than 32 a frame: a 32-slot ring rebuilt
 * one GPU texture per miss, ~26000 in under a minute. */
#define RASTER_GPU_GATHERS 128u
#define RASTER_GPU_GATHER_LEVELS 16u /* mip levels of a gathered texture at most */
/* Pool chunk keys: each stage's constant-buffer slots, then each stage's
 * global buffers (at least WGSL_MAX_GLOBALS; raster3d.c checks). */
#define RASTER_GPU_POOL_GLOBALS 8u
#define RASTER_GPU_POOL_KEYS (2u * SM_CBUF_SLOTS + 2u * RASTER_GPU_POOL_GLOBALS)

typedef struct Raster3d_Bindings {
  uint64_t address[RASTER_BIND_GROUPS][SM_CBUF_SLOTS];
  uint32_t size[RASTER_BIND_GROUPS][SM_CBUF_SLOTS];
} Raster3d_Bindings;

typedef struct Raster3d_Surface {
  bool in_use;
  bool loaded;      /* pixels hold the guest contents */
  bool dirty;       /* pixels differ from guest memory */
  bool depth;       /* a zeta surface */
  uint64_t address;
  uint32_t width, height;
  uint32_t format;
  uint32_t bytes_per_pixel;
  bool block_linear;
  uint32_t block_height_log2;
  uint32_t block_depth_log2; /* a 3D surface's slice (block_linear.h block_linear_size_d) */
  uint32_t pitch;   /* guest row pitch (pitch layout) */
  uint64_t guest_bytes;
  uint32_t last_used;
  uint8_t *pixels;  /* width * bytes_per_pixel per row */
} Raster3d_Surface;

#define RASTER_PROGRAM_GLOBALS 4u /* = WGSL_MAX_GLOBALS */
#define RASTER_PROGRAM_HANDLES 32u /* a draw's bindings (WGSL_MAX_TEXTURES) */

typedef struct Raster3d_Program {
  bool valid;
  bool too_long; /* past what the decoder takes: never run (program_too_long) */
  uint32_t last_used;
  /* Its storage buffers (wgsl_find_globals / _pixel_globals), worked out
   * once per decode: RASTER_GLOBALS_* state, then descriptor slots and
   * offsets in the constant buffers. */
  uint8_t globals_state;
  uint8_t global_count;
  uint8_t global_slot[RASTER_PROGRAM_GLOBALS];
  uint16_t global_offset[RASTER_PROGRAM_GLOBALS];
  /* Its bindless texture instructions' handles (wgsl_trace_handle), once
   * per decode: RASTER_HANDLES_* state, then each one's word index and
   * the constant-buffer word the handle is read from. */
  uint8_t handles_state;
  uint8_t handle_count;
  uint8_t handle_slot[RASTER_PROGRAM_HANDLES];
  uint16_t handle_pc[RASTER_PROGRAM_HANDLES];
  uint32_t handle_offset[RASTER_PROGRAM_HANDLES];
  /* Its image instructions (program_image), once per decode: RASTER_IMAGE_*
   * state and, for ONE, the constant-buffer word of the image's handle. */
  uint8_t image_state, image_slot;
  uint32_t image_offset;
  bool image_reduces;      /* it has a SURED */
  bool image_other_access; /* ... a SUST, SULD or SUATOM */
  bool image_other_stores; /* ... a store other than SURED: SUST, SUATOM, STG, ST, a global atomic */
  bool stores_traced; /* a pixel program's every STG address traced to a buffer (window mode can store) */
  /* Its bytes' content hash: programs are looked up by it (program_holds). */
  uint64_t content_hash;
  /* Its wgsl_default_desc past the binding table, worked out at its first
   * draw after a decode (program_desc): every draw starts from it. */
  bool desc_ready;
  Wgsl_Desc_Defaults desc_defaults;
  /* Its BRX jump tables (wgsl_find_brx_tables), found with the defaults. */
  Wgsl_Brx_Tables brx;
  Sm_Program program;
} Raster3d_Program;

/* An address a program was read from, and what it held then: a later
 * submission reads byte_size bytes once and compares their hash, instead of
 * growing the read and finding the end again. */
typedef struct Raster3d_Program_Place {
  uint64_t key;          /* the address * 2, + 1 for a compute program */
  uint64_t content_hash;
  uint32_t byte_size;    /* 0: nothing noted */
  uint32_t validated;    /* submission counter when last compared */
  uint32_t last_used;
  uint32_t slot;         /* of Raster3d.programs, if that still holds it */
  bool cut;              /* no end found up to memory that could not be read: looked at again when it can */
} Raster3d_Program_Place;

typedef struct Raster3d_Texture {
  bool valid;
  uint32_t tic[8];
  uint64_t raw_hash;     /* of the guest bytes it was decoded from */
  uint32_t validated;    /* epoch (frame) it was last checked against guest memory */
  uint32_t full_epoch;   /* epoch of its last whole-texture hash (between those, a sampled hash) */
  bool forced;           /* textures_invalidate asked for a whole hash */
  uint64_t sample_hash;  /* hash of RASTER_TEXTURE_SAMPLES spans of its guest bytes */
  bool watched;          /* its samples once missed a change: stripes are hashed each frame */
  uint32_t stripe_next;  /* watched: the stripe to hash next */
  uint64_t stripe_hash[RASTER_TEXTURE_STRIPES]; /* watched: each stripe's hash when it was decoded */
  uint64_t address;      /* guest bytes it was decoded from */
  uint64_t raw_bytes;
  size_t pool_offset;    /* its decoded texels' block in the texture pool */
  size_t pool_bytes;
  uint32_t last_used;    /* draw serial; the current draw's textures are never evicted */
  uint32_t used_epoch;   /* the frame of last_used (`validated` also moves when its memory is written) */
  Tex_Image image;
  /* GPU mode: the GPU texture holding it (0 = none) and what was uploaded. */
  bool native;           /* uploaded as it is (block-compressed); image.texels decode on demand */
  uint32_t gpu_id;
  uint64_t gpu_hash;
  uint32_t gpu_width, gpu_height, gpu_layers, gpu_format, gpu_levels;
  uint64_t gpu_bytes;    /* its GPU copy's size (RASTER_GPU_TEXTURE_BUDGET_BYTES) */
  bool gpu_padded;       /* native, and its GPU texture is whole blocks larger than the image */
} Raster3d_Texture;

/* GPU mode: a render target that lives only on the GPU (its guest memory
 * is not written: presents and copies of it become stream records). */
typedef struct Raster3d_Gpu_Surface {
  bool in_use;
  bool depth;
  bool stale;           /* guest memory was written by someone else: re-upload before use */
  uint64_t stale_lo, stale_hi; /* which bytes (from address): only their rows re-upload */
  uint32_t id;
  uint64_t address;     /* GPU virtual address */
  uint64_t cpu_address; /* the guest address it maps to (presents name buffers by it) */
  uint32_t width, height;
  uint32_t format;      /* the render-target (or zeta) format */
  uint32_t gpu_format;  /* GPU_FMT_* */
  uint32_t bytes_per_pixel;
  bool block_linear;
  uint32_t block_height_log2;
  uint32_t block_depth_log2; /* a 3D surface's slice (block_linear.h block_linear_size_d) */
  uint32_t pitch;
  uint64_t guest_bytes;
  uint32_t last_used;
  uint32_t written;     /* tick when last bound as a target or uploaded */
  uint32_t bound;       /* tick when last bound as a target alone (compute_memo_show) */
  uint32_t changed;     /* the same, but not when bound for a depth test alone (gpu_gather copies again after) */
  uint32_t read_back;   /* `written` when its texels were last read back into guest memory */
  uint32_t small_sent;  /* `written` when last asked for by small_targets_send */
  uint32_t compute_sent; /* `written` when last asked for by compute_read_back */
  uint32_t rows_epoch;  /* 1 + the frame (texture_epoch) it was last asked for by rows_targets_send; 0: never */
  uint32_t guest_epoch; /* 1 + the frame (texture_epoch) whose texels guest memory was last given; 0: never */
  uint64_t guest_hash;  /* a small target's guest bytes when last bound (small_targets_send) */
  uint32_t last_frame;  /* texture_epoch when last drawn or read (budget eviction: idle frames) */
  bool image_reduced;   /* a SURED pass or a dispatch stores into it on the GPU: plain image stores to it go there too */
} Raster3d_Gpu_Surface;

/* A small colour target's texels on their way back to guest memory
 * (GPU_READBACK_LATER; raster3d.c small_targets_send). */
typedef struct Raster3d_Small_Readback {
  uint32_t surface;    /* gpu_surfaces slot */
  uint32_t id, written; /* that surface's when asked */
  int32_t sequence;
  uint32_t epoch;      /* texture_epoch when asked */
  uint64_t guest_hash; /* its guest bytes when asked: changed since, the answer is dropped */
  bool linear;         /* a pitch-linear small target, or a large target in rows drawn now and then: waited for at its fence */
  uint32_t slots;      /* rows only: slots from this one on that its texels fill (0: another's, or skipped at the ring's end) */
} Raster3d_Small_Readback;
#define RASTER_SMALL_READBACKS 64u /* a power of two. Breath of the Wild asks for ~14 a frame; each takes a frame or two */
#define RASTER_COMPUTE_READBACKS 8u /* targets CPU compute samples, a power of two: Breath of the Wild has 3 a frame, Tears of the Kingdom 5 */
#define RASTER_ROWS_SLOTS_MAX 4u /* of the slots below, what one target may fill: 1920x1080 at 8 bytes a texel, two of them at once */
#define RASTER_ROWS_READBACKS 8u /* larger targets in plain rows, a power of two: Super Mario Odyssey draws 2-3 a frame */

typedef struct Raster3d_Gpu_Shader {
  uint64_t key;         /* wgsl_desc_hash */
  uint32_t id;          /* 0: free; UINT32_MAX: did not translate */
} Raster3d_Gpu_Shader;

#define RASTER_STREAM_OUT_CPU_REASONS 6u
typedef struct Raster3d_Gpu_Stats {
  uint64_t draws;
  uint64_t triangles;
  uint64_t shaders;
  uint64_t untranslated_draws;
  uint64_t texture_uploads;
  uint64_t surface_upload_bytes;
  /* VOLAND_VERTEX_PAGE_STATS (docs/NEXT.md 3): guest pages read for vertex
   * streams and index buffers, once per frame each; of those, changed since
   * the frame they were last read, and first seen. */
  uint64_t vertex_pages, vertex_pages_changed, vertex_pages_new;
  uint64_t vpool_streams, vpool_upload_bytes, vpool_chunk_loads; /* the vertex pool (raster3d.c) */
  uint64_t vpool_runs; /* streams and index buffers too long for a slot, read from a run of them */
  /* Pulled streams copied into draws instead: across a pool chunk's end,
   * beside a stream on a GPU-written mirror, or otherwise (unreadable). */
  uint64_t inline_crossing, inline_mirror, inline_other, inline_crossing_bytes;
  uint64_t pooled_index_bytes; /* guest index bytes draws read from the index pool */
  uint64_t fast_index_draws;   /* of those, the indices past the first batch taken by range alone */
  uint64_t cbuf_read_bytes, cbuf_texture_slot_bytes; /* constant buffers read per draw (env_setup); of those, the bindless texture slot */
  uint64_t cbuf_held_bytes; /* bytes a draw found already read this submission (not read again) */
  uint64_t readbacks, readback_bytes, readback_failures; /* raster3d_gpu_read_back */
  uint64_t rows_read, rows_waited, rows_dropped; /* larger targets in plain rows (rows_targets_send) */
  uint64_t compute_read, compute_waited, compute_dropped; /* targets CPU compute samples, a frame late (compute_read_back) */
  uint64_t small_asked, small_landed, small_dropped;     /* small targets written back (small_targets_land) */
  uint64_t small_waited;                                 /* answers the GPU thread waited for */
  uint64_t globals_held_bytes; /* storage-buffer bytes likewise (gpu_copy_globals) */
  /* Texture bindings by how they are filtered: the device's sampler, or the
   * shader's taps because the sample is integer, a cube (one with seams
   * may go to the sampler), padded, the format unfilterable, or a wrap mode beyond the sampler's. */
  uint64_t tex_hw, tex_sw_int, tex_sw_cube, tex_sw_padded, tex_sw_format, tex_sw_wrap, tex_sw_more;
  uint64_t shaders_dispatch; /* ... of them with the dispatch loop (wgsl.c's structured flow could not apply) */ /* render targets re-uploaded from guest memory (gpu_surface_upload*) */
  uint64_t texture_budget_drops; /* GPU copies dropped for RASTER_GPU_TEXTURE_BUDGET_BYTES */
  uint64_t textures_bc_encoded;  /* decoded ASTC textures re-encoded as BC1/BC3 (gpu_texture_bc) */
  uint64_t upload_bytes;
  uint64_t surfaces;
  uint64_t presents;
  uint64_t copies;
  uint64_t depth_copies; /* ...of them a depth buffer onto another (raster3d_gpu_copy) */
  uint64_t hashed_bytes; /* guest texture bytes re-hashed to detect changes */
  /* ...by reason: first sight (or evicted), too small or unreadable to
   * sample, the sampled hash changed, the periodic whole hash, forced by
   * a write over it (textures_invalidate); and the whole hashes done.
   * Stripes: watched textures' per-frame stripe hashes (RASTER_TEXTURE_STRIPES). */
  uint64_t hashed_new, hashed_unsampled, hashed_changed, hashed_periodic, hashed_forced, hashed_stripes;
  uint64_t full_hashes;
  /* Draw record bytes by part: per-draw data (constants and constant
   * buffers), pulled vertex streams, vertices, indices. */
  uint64_t draw_data_bytes, pulled_bytes, vertex_bytes, index_bytes;
  uint64_t pool_bytes, pool_reused_bytes; /* chunks written to the pool / found there unchanged */
  uint64_t probe_runs;   /* draws whose pixel program ran once on the CPU to find its textures */
  uint64_t cpu_store_draws; /* stores-only draws shaded on the CPU (their buffers cannot be mirrored) */
  uint64_t bulk_triangles; /* pulled list triangles that skipped the assembler */
  /* Draw inputs a compute dispatch wrote (diagnostics: where compute output goes) */
  uint64_t compute_fed_streams, compute_fed_stream_bytes, compute_fed_cbufs;
  /* Compute dispatches sent to the GPU (stream version 6), and pulled
   * streams read from GPU-written mirror pages. */
  uint64_t gpu_dispatches, resident_streams;
  /* Stream output (transform feedback) run as compute dispatches; draws left
   * to the CPU by reason (raster3d.c Stream_Out_Cpu); pages dispatches wrote
   * that the guest changed since, and that were loaded again without the
   * vertices; vertex streams of streamed-out vertices read from the guest's
   * old copy (wrong ones). */
  uint64_t stream_out_dispatches, stream_out_cpu[RASTER_STREAM_OUT_CPU_REASONS];
  uint64_t stream_out_pages_changed, stream_out_pages_lost, stream_out_stale;
  /* Instanced draws sent as one record: records, and the instances past
   * each one's first; records of one instance while more followed, for an
   * instanced vertex stream or for anything else gpu_merge_count refuses
   * (stream output and layers are not counted). */
  uint64_t merged_draws, merged_instances, merge_refused_stream, merge_refused_other;
  /* Draws whose vertices were shaded on the CPU, by reason: points or
   * lines, bindless textures in the vertex program, unplannable global
   * buffers, constants large for the vertex count, the data window. */
  uint64_t cpu_vs_topology, cpu_vs_bindless, cpu_vs_globals, cpu_vs_small, cpu_vs_window;
  /* GPU vertex-stage draws whose inputs the CPU fetched into the record
   * (no pull plan for their streams), and pulled primitives whose ids
   * spread too far apart for the data window. */
  uint64_t unpulled_draws, wide_primitives;
  uint64_t surface_drops, surface_carries; /* surfaces destroyed (evicted / re-described), diagnostics */
} Raster3d_Gpu_Stats;

typedef struct Raster3d_Stats {
  uint64_t draws;
  uint64_t clears;
  uint64_t triangles;
  uint64_t pixels;
  uint64_t skipped_draws;   /* no programs / no targets / unsupported */
  uint64_t stores_only_draws; /* no target written, the pixel program stores to memory (shaded on the CPU) */
  uint64_t shader_faults;
  uint64_t stream_out_vertices; /* vertices written to stream-output (transform feedback) buffers */
  uint64_t stream_out_shaded;   /* ...vertex program runs for them: each distinct vertex once */
  uint64_t stream_out_shared;   /* ...times the workers shared that shading */
  uint64_t compute_dispatches; /* compute launches run (raster3d_compute) */
  uint64_t compute_threads;
  uint64_t compute_faults;
  uint64_t compute_memo_hits; /* dispatches skipped: same inputs, output untouched (compute_memo) */
  uint64_t unknown_ops;     /* undecodable words seen in loaded programs */
  uint64_t texture_misses;  /* pool full / unreadable */
} Raster3d_Stats;

#define RASTER_FRAME_TARGETS 64u /* render targets one frame draws, tracked for frame skip */

typedef struct Raster3d {
  bool ready;
  uint32_t submission;
  uint32_t tick;
  Raster3d_Surface surfaces[RASTER_SURFACES];
  uint8_t *staging;         /* RASTER_MAX_SURFACE_BYTES, guest-layout copy; GPU mode: RASTER_MAX_GPU_TARGET_BYTES */
  uint8_t *gpu_rows;        /* GPU mode: RASTER_MAX_GPU_TARGET_BYTES, a target's rows on their way to the GPU */
  uint8_t *readback;        /* GPU_READBACK_PIXELS + RASTER_READBACK_BYTES: the consumer's answers */
  int32_t readback_sequence; /* the last GPU_REC_READBACK sent */
  uint8_t *small_texels;     /* RASTER_SMALL_READBACKS answers of GPU_READBACK_LATER */
  Raster3d_Small_Readback small[RASTER_SMALL_READBACKS];
  uint32_t small_head, small_tail; /* the asked ones: small[head..tail), wrapping */
  uint32_t small_linear;           /* how many of them are pitch linear */
  uint32_t linear_asked;           /* pitch-linear ones asked for, ever (atomic: raster3d_linear_landed) */
  uint32_t linear_landed;          /* and landed or given up, ever (atomic) */
  bool small_linear_read;          /* one ever was (raster3d_small_targets_read) */
  bool small_due;            /* a small target was bound since the last small_targets_send */
  bool rows_due;             /* a pitch-linear one was bound since the last rows_targets_send */
  uint8_t *rows_texels;      /* RASTER_ROWS_READBACKS answers: larger targets in plain rows */
  Raster3d_Small_Readback rows[RASTER_ROWS_READBACKS];
  uint32_t rows_head, rows_tail; /* the asked ones, as small_head and small_tail */
  uint8_t *compute_texels;   /* RASTER_COMPUTE_READBACKS answers: targets CPU compute samples */
  Raster3d_Small_Readback compute[RASTER_COMPUTE_READBACKS];
  uint32_t compute_head, compute_tail; /* the asked ones, as small_head and small_tail */
  Raster3d_Program *programs; /* RASTER_PROGRAMS */
  uint64_t program_contents[RASTER_PROGRAMS]; /* each slot's content_hash, for a quick search */
  Raster3d_Program_Place program_places[RASTER_PROGRAM_PLACES];
  uint8_t *program_bytes;   /* RASTER_PROGRAM_READ_BYTES */
  Raster3d_Texture textures[RASTER_TEXTURES];
  /* Each texture slot's guest bytes [lo, hi) when it last became valid:
   * the write-invalidation scan reads these instead of the large slots
   * (a slot no longer valid keeps a stale range, which the scan checks). */
  uint64_t texture_span[RASTER_TEXTURES][2];
  uint16_t texture_buckets[RASTER_TEXTURE_BUCKETS]; /* slot + 1 by descriptor hash; 0 empty; may be stale */
  uint32_t texture_bucket_count;                     /* filled buckets, stale ones included */
  uint32_t texture_slots;                            /* 1 + the last slot of `textures` ever used */
  size_t pool_starts[RASTER_TEXTURES], pool_sizes[RASTER_TEXTURES]; /* pool_allocate's scratch */
  /* Render targets sampled in place: built once per (surface, descriptor)
   * per draw and never rewritten while the draw's workers may read them. */
  Raster3d_Texture surface_views[RASTER_SURFACE_VIEWS];
  uint32_t surface_view_count;
  uint8_t *texture_pool;    /* RASTER_TEXTURE_POOL_BYTES: decoded texels, LRU-evicted blocks */
  uint8_t *texture_raw;     /* RASTER_TEXTURE_RAW_BYTES: one texture's guest bytes while it decodes */
  uint32_t draw_serial;
  uint64_t gpu_texture_bytes; /* sum of the cached textures' gpu_bytes */
  uint32_t texture_epoch;    /* decoded textures re-validate against guest memory once per epoch (frame) */
  uint32_t periodic_epoch;   /* the epoch periodic_bytes counts in */
  uint64_t periodic_bytes;   /* whole periodic hashes this epoch (RASTER_TEXTURE_PERIODIC_BYTES) */
  uint64_t frame_end_us;     /* host time of the last raster3d_end_frame */
  uint32_t frame_us;         /* the last frame's length, at most RASTER_TEXTURE_WATCH_US_MAX */
  uint32_t fixed_frame_us;   /* tests: taken for every frame's length (0: measured) */
  uint64_t watched_ranges[RASTER_TEXTURE_WATCHED_RANGES][2]; /* start, end (RASTER_TEXTURE_WATCHED_RANGES) */
  uint32_t watched_range_next;                               /* the one replaced next */
  uint64_t watched_bytes, watched_bytes_last; /* watched textures checked this frame, and in the last one */
  uint8_t *cbuf_data;       /* 2 stages x SM_CBUF_SLOTS x 64 KiB */
  Sm_Thread *thread;        /* one invocation's state (vertex work; band 0) */
  /* Pixel work runs in parallel over interleaved row bands (§13): one
   * shader state per worker; band_threads[0] is `thread`. */
  Workers workers;
  Sm_Thread *band_threads[WORKERS_MAX];
  Raster3d_Stats stats;
  bool trace_draws;          /* log every draw's state and result (diagnostics) */
  bool trace_compute; /* log the first dispatches (voland-cli: VOLAND_COMPUTE_TRACE) */
  /* Diagnostics (voland-cli VOLAND_COMPUTE_CAPTURE): called before and
   * after a dispatch runs, to record its inputs and outputs (with its
   * texture header and sampler pools' GPU addresses). */
  void (*compute_capture)(void *user, const Compute_Launch *launch, uint64_t program_address,
                          const struct Sm_Env *env, uint64_t tic_pool, uint64_t tsc_pool,
                          const struct Gpu_Memory *mem, bool after);
  void *compute_capture_user;
  bool skip_draws;           /* frame skip: draws and clears are not rasterised (raster3d_set_skip) */
  /* Frame skip drops only draws into targets the last drawn frame drew
   * too (raster3d_set_skip): [0] this drawn frame's, [1] the last one's. */
  uint64_t frame_targets[2][RASTER_FRAME_TARGETS];
  uint32_t frame_target_count[2];
  /* Diagnostics: called with every newly decoded texture (may be NULL). */
  void (*on_texture_decoded)(void *user, const Tex_Image *image, uint64_t address);
  void *on_texture_user;
  /* Diagnostics: called with every newly decoded shader program (may be NULL). */
  void (*on_program_decoded)(void *user, const Sm_Program *program);
  void *on_program_user;
  /* Diagnostics (voland-cli VOLAND_VS_CAPTURE): called after the CPU
   * shades vertices, with the vertex program, its environment and the
   * thread whose lanes hold each vertex's inputs and outputs (may be NULL). */
  void (*vertex_capture)(void *user, const Sm_Program *program, const struct Sm_Env *env, const Sm_Thread *thread);
  void *vertex_capture_user;
  /* Diagnostics: called at every frame end (raster3d_end_frame), before
   * the epoch advances (may be NULL). */
  void (*on_frame_end)(void *user, const struct Raster3d *r);
  void *on_frame_end_user;
  /* GPU mode (§13 WebGPU renderer): set by raster3d_set_gpu. */
  struct Gpu_Stream *gpu;
  uint32_t gpu_compression; /* GPU_COMPRESSION_* the device samples (raster3d_set_gpu_compression) */
  uint32_t gpu_next_id;
  Raster3d_Gpu_Surface gpu_surfaces[RASTER_GPU_SURFACES];
  uint64_t gpu_surface_bytes;  /* the live surfaces' bytes */
  uint64_t gpu_surface_budget; /* RASTER_GPU_SURFACE_BUDGET (tests lower it) */
  /* gpu_surfaces in use, by address: bucket heads and chains of slot + 1
   * (0 ends a chain). Texture bindings look up every draw. */
  uint16_t gpu_surface_head[RASTER_GPU_SURFACE_BUCKETS];
  uint16_t gpu_surface_next[RASTER_GPU_SURFACES];
  /* The same for gpu_surfaces, and one past the highest slot ever used
   * (slots are taken lowest first): raster3d_sync_range's scan of every
   * slot per guest write was ~4% of Tears of the Kingdom's GPU thread. */
  uint64_t gpu_surface_span[RASTER_GPU_SURFACES][2];
  uint32_t gpu_surface_end;
  /* A 3D texture whose slices, or a cube map whose faces and levels, the
   * guest drew as separate render targets (raster3d.c gpu_gather): copied
   * into one layered GPU texture before a draw samples it, and each source
   * again once it changed (`gathered`: the tick then; `sources`: their
   * ids, both per level; `epoch` and `draw`: the frame and the draw_serial
   * it was last sampled in; `own`: that draw draws to one of the
   * sources). Views of fewer levels share the texture of the deepest. */
  struct {
    uint64_t address;
    uint32_t id, width, height, layers, levels, gpu_format;
    uint32_t epoch, draw;
    uint32_t gathered[RASTER_GPU_GATHER_LEVELS];
    uint64_t sources[RASTER_GPU_GATHER_LEVELS];
    bool own;
  } gpu_gathers[RASTER_GPU_GATHERS];
  Raster3d_Gpu_Shader *gpu_shaders;  /* RASTER_GPU_SHADERS, open addressing */
  char *gpu_wgsl;                    /* translation buffer */
  uint8_t *gpu_vertices;             /* the current draw's vertices */
  uint32_t *gpu_data;                /* the current draw's constants (+ compute's constant buffers) */
  /* The GPU pool's contents (GPU_POOL_BYTES, gpu_records.h): appended to,
   * restarted at 0 in a new epoch when a draw might not fit. */
  uint32_t *gpu_pool;
  uint32_t gpu_pool_used; /* words */
  uint32_t gpu_record_requested; /* atomic: raster3d_gpu_record */
  uint32_t gpu_pool_epoch;
  struct {
    uint32_t epoch, at, words;
    uint64_t source; /* constant-buffer keys: the slot's read count it came from (0: unknown) */
  } gpu_pool_last[RASTER_GPU_POOL_KEYS]; /* each constant-buffer slot's / global buffer's last chunk */
  Raster3d_Gpu_Stats gpu_stats;
  /* GPU mode: mipmapped textures get mip chains and pixel programs pick
   * the level from derivatives (a deliberate improvement over the
   * reference's level 0, §13). Off: level 0 only, as the reference. */
  bool gpu_mipmaps;
  /* GPU mode: vertex programs run on the CPU for every draw (the path
   * before GPU vertex stages; diagnostics and comparison). */
  bool cpu_vertices;
  bool no_vertex_pull; /* GPU vertex stages take decoded inputs (the CPU fetches them) */
  bool stream_out_cpu; /* stream output on the CPU, not as dispatches (VOLAND_STREAM_OUT_CPU) */
  bool stream_out_at_once; /* tests: a buffer's first stream output goes to the GPU too */
  bool stream_out_one_set; /* tests: room for only a few streamed-out pages (from raster3d_set_gpu on) */
  bool no_vertex_pool; /* pulled streams ride in each draw's data, not the vertex pool (VOLAND_NO_VPOOL) */
  bool no_gpu_compute; /* compute dispatches stay on the CPU (stream version 6 off; diagnostics) */
  bool no_compute_memo;      /* run every CPU compute dispatch (diagnostics; compute_memo) */
} Raster3d;

/* Bytes of backing storage raster3d_init needs (one allocation). */
size_t raster3d_storage_bytes(void);
void raster3d_init(Raster3d *r, uint8_t *storage, size_t bytes);

/* Sets how many workers shade pixels (1 = serial; clamped to the host's
 * cores and WORKERS_MAX). raster3d_init starts workers_default_count().
 * Output is identical for every count. */
void raster3d_set_workers(Raster3d *r, uint32_t count);

/* After fork(): the parent's helper threads do not exist in this process;
 * forget them (without joining) and start new ones. Diagnostics only. */
void raster3d_restart_workers_after_fork(Raster3d *r);

/* Joins the workers (emulator tear-down). */
void raster3d_shutdown(Raster3d *r);

/* Per-draw inputs the register file does not hold. */
typedef enum Raster3d_Draw_Kind {
  RASTER_DRAW_ARRAYS,   /* first, count */
  RASTER_DRAW_INDEXED,  /* first (index buffer element), count, index_size */
  RASTER_DRAW_INLINE,   /* inline indices */
} Raster3d_Draw_Kind;

typedef struct Raster3d_Draw {
  Raster3d_Draw_Kind kind;
  uint32_t topology;
  uint32_t first;
  uint32_t count;
  uint32_t index_size;       /* bytes: 1, 2, 4 */
  uint32_t instance;
  uint32_t instances;        /* consecutive instances from `instance`, one draw each; 0 and 1: one */
  const uint32_t *inline_indices;
} Raster3d_Draw;

void raster3d_begin_submission(Raster3d *r);

/* The CPU is about to read guest memory a compute program may have written
 * on the GPU (an indirect draw's arguments): that program then runs on the
 * CPU from its next dispatch on. */
void raster3d_cpu_reads(Raster3d *r, uint64_t va, uint64_t bytes);
/* GPU-side work (an inline upload, a copy, a report) wrote guest memory at
 * GPU address `va`: constant buffers held from it are read again. */
void raster3d_note_gpu_write(Raster3d *r, uint64_t va, uint64_t size);
void raster3d_clear(Raster3d *r, const uint32_t *regs, const struct Gpu_Memory *mem, uint32_t clear);
/* A compute dispatch (gpu/compute.h) on the interpreter: every block of
 * the grid, its groups interleaved at barriers, global memory through
 * `mem`. `regs` is the compute class's register file (program region,
 * texture pools, bindless slot). */
void raster3d_compute(Raster3d *r, const Compute_Launch *launch, const uint32_t *regs, const struct Gpu_Memory *mem);
/* The twelve registers of the 3D engine's textured rectangle, which NVIDIA's
 * header leaves without names (docs/DESIGN.md 13). */
#define RASTER_REG_RECTANGLE 0x420u
#define RASTER_RECTANGLE_WORDS 12u
/* Draws that rectangle as the registers have it, without any program: the
 * last of its words was written. OpenGL games show their finished picture
 * so (glBlitFramebuffer into the window: Cassette Beasts). */
void raster3d_draw_rectangle(Raster3d *r, const uint32_t *regs, const struct Gpu_Memory *mem);
void raster3d_draw(Raster3d *r, const uint32_t *regs, const Raster3d_Bindings *bindings,
                   const struct Gpu_Memory *mem, const Raster3d_Draw *draw);
/* A copy engine is about to read (write = false) or overwrite (write =
 * true) guest GPU memory [address, address + bytes): cached render targets
 * over it are written back, and when it is written, they reload and
 * decoded textures over it re-validate at their next use. */
void raster3d_sync_range(Raster3d *r, const struct Gpu_Memory *mem, uint64_t address, uint64_t bytes, bool write);

/* The guest presented a frame: decoded textures re-validate (re-read and
 * hash their guest bytes) at their first use after it - catching what the
 * CPU wrote. GPU-side writes (render targets, copy engines via
 * raster3d_sync_range) invalidate exactly what they touch at once. */
uint32_t raster3d_end_frame(Raster3d *r);

/* Frame skip: whether the next frame's draws and clears are skipped. A
 * skipped frame still runs those into targets the last drawn frame did
 * not draw - render-to-texture done once or now and then (a colour-grading
 * LUT), which no later frame would redo; only targets every frame redraws
 * are skipped. */
void raster3d_set_skip(Raster3d *r, bool skip);

/* GPU mode, for save states: render targets whose texels only the GPU
 * holds (colour, in a format whose bytes the GPU keeps as the guest lays
 * them out, current - not overwritten in guest memory since). The host
 * reads each back and hands it to raster3d_writeback. */
typedef struct Raster3d_Writeback {
  uint32_t id;
  uint32_t width;
  uint32_t height;
  uint32_t bytes_per_pixel;
} Raster3d_Writeback;
/* Up to `max` into `out` (the most recently drawn, when there are more),
 * least recently drawn first (aliases: the newest lands last); returns
 * how many. A `max` of RASTER_GPU_SURFACES never leaves one out. */
uint32_t raster3d_writeback_list(const Raster3d *r, Raster3d_Writeback *out, uint32_t max);
/* Writes GPU surface `id`'s texels (rows of width * bytes_per_pixel, top
 * first) into its guest memory, laid out as the guest reads it. False
 * when `id` is no such surface or the bytes do not fit it. */
bool raster3d_writeback(Raster3d *r, const struct Gpu_Memory *mem, uint32_t id, const uint8_t *pixels, uint64_t bytes);

/* GPU mode, before something reads guest memory [address, address +
 * bytes) - the DMA engine copying out of a render target: every GPU
 * surface there drawn since its last readback, up to RASTER_READBACK_BYTES,
 * is read back from the consumer (GPU_REC_READBACK; the caller waits) and
 * written into guest memory, so the reader sees what the GPU drew. Nothing
 * without a consumer that offers GPU_CONSUMER_READBACK. */
void raster3d_gpu_read_back(Raster3d *r, const struct Gpu_Memory *mem, uint64_t address, uint64_t bytes);

/* GPU mode, before a copy overwrites part of the block-linear surface at
 * `address` (its slice's own, for a 3D one): when that is a colour target of
 * this very layout, drawn since guest memory last had its texels, they are
 * read back, so the rows the copy touches keep what was drawn beside it. A
 * target of another layout there is memory the guest reuses: left alone. */
void raster3d_gpu_read_back_target(Raster3d *r, const struct Gpu_Memory *mem, uint64_t address, uint32_t width_bytes,
                                   uint32_t block_height_log2, uint32_t block_depth_log2);

/* The same before plain bytes go to [address, address + bytes) in pages of
 * a block-linear kind. They name no layout, so it is the block-linear
 * colour target drawn last of those that begin at `address`, and only when
 * it is larger: one written whole needs nothing back, and one that begins
 * elsewhere may be long gone from memory the CPU has filled again. */
void raster3d_gpu_read_back_piece(Raster3d *r, const struct Gpu_Memory *mem, uint64_t address, uint64_t bytes);

/* GPU mode, after a submission's commands and before its fence is
 * reached: asks for the texels of the small colour targets it drew, waits
 * for those of pitch-linear ones and writes the answers that are there
 * into guest memory (raster3d.c, "small targets written back"). Larger
 * pitch-linear ones are asked for there too, and waited for a frame later
 * ("larger targets in plain rows"). */
void raster3d_fence(Raster3d *r, const struct Gpu_Memory *mem);

/* Whether this title has small targets its CPU reads where they lie:
 * pitch-linear ones have been written back (any thread). */
bool raster3d_small_targets_read(const Raster3d *r);
/* Whether every pitch-linear small target asked for by the time
 * raster3d_end_frame returned `asked` has landed in guest memory (or was
 * given up). Any thread; vi waits on it (wait_for_last_frame). */
bool raster3d_linear_landed(const Raster3d *r, uint32_t asked);

/* Writes every dirty render target back to guest memory (GPU mode:
 * publishes the stream). */
void raster3d_flush(Raster3d *r, const struct Gpu_Memory *mem);

/* GPU mode: draws, clears and copies become records on `stream` for the
 * GPU worker's WebGPU renderer instead of being rasterised here; vertex
 * work, assembly, clipping and culling stay on this side, pixel programs
 * are translated to WGSL (gpu/wgsl.h). NULL returns to software. */
void raster3d_set_gpu(Raster3d *r, struct Gpu_Stream *stream);
/* GPU mode: forgets every texture, render target and shader the stream's
 * consumer holds, so a new stream (a recording started mid-run) re-creates
 * them all. Render targets reload from guest memory. */
void raster3d_gpu_forget(Raster3d *r);
/* The process whose memory it drew from is gone (no GPU thread call is
 * queued): render targets, textures and buffers are dropped, here and on
 * the stream's consumer. They are known by GPU addresses, which the next
 * process gives to other memory: kept, its draws went into the last one's
 * targets, and presents found no picture at the address they name. */
void raster3d_process_ended(Raster3d *r);
/* At the next present: everything the consumer holds is forgotten (and
 * created again as draws need it) and a GPU_MARK_RECORDING follows, so a
 * tool can record the stream from there and replay it alone. Any thread. */
void raster3d_gpu_record(Raster3d *r);
/* GPU mode: block-compressed formats (GPU_COMPRESSION_* of gpu_records.h)
 * the GPU samples itself - textures in them upload as they are, every mip
 * level, instead of being decoded on the CPU. */
void raster3d_set_gpu_compression(Raster3d *r, uint32_t mask);

/* One vertex attribute decoded from its element's bytes (raw: the bytes
 * at the attribute's offset) under VERTEX_ATTRIB word `attrib`: the four
 * words a vertex program reads (float bits, or integers), defaults (0, 0,
 * 0, 1) where the format has fewer components. The vertex-pulling WGSL
 * (wgsl.c vfetch) must agree with it. */
#define RASTER_ATTRIBUTE_BYTES 16u
void raster3d_decode_attribute(uint32_t attrib, const uint8_t raw[RASTER_ATTRIBUTE_BYTES], uint32_t out[4]);

/* GPU mode: the guest presents the buffer at `address` (width x height,
 * QueueBuffer's crop rectangle x, y, w, h - w 0 for all - and
 * GPU_PRESENT_FLIP_* flags). True when a GPU surface holds it and a
 * PRESENT record went out; false: the caller presents guest memory. */
bool raster3d_gpu_present(Raster3d *r, uint64_t cpu_address, uint32_t width, uint32_t height, const int32_t crop[4],
                          uint32_t flags);

/* A surface a copy engine names (the 2D engine's source / destination). */
typedef struct Raster3d_Surface_Ref {
  uint64_t address;
  uint32_t width, height;
  uint32_t format;        /* render-target colour format */
  bool block_linear;
  uint32_t block_height_log2;
  uint32_t pitch;
  uint32_t block_depth_log2; /* `address` is one slice of a 3D texture whose blocks are this deep */
} Raster3d_Surface_Ref;

/* GPU mode: a 2D-engine blit. True when the source is a GPU surface and a
 * COPY record went out (the destination becomes one); false: the caller
 * copies guest memory. Rectangles are x, y, w, h. */
bool raster3d_gpu_copy(Raster3d *r, const struct Gpu_Memory *mem, const Raster3d_Surface_Ref *src,
                       const Raster3d_Surface_Ref *dst, const int32_t src_rect[4], const int32_t dst_rect[4],
                       bool linear);

#endif /* SWITCH_GPU_RASTER3D_H */

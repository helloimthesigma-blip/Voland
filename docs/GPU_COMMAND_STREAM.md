# GPU command stream (version 35)

The CPU worker's records for the GPU worker's WebGPU renderer (DESIGN.md
§13). Producer: `core/gpu/raster3d.c` in GPU mode (`raster3d_set_gpu`,
turned on by `emulator_set_gpu_mode`). Consumer: `platform/web/workers/
gpu.worker.ts` through `gpu-executor.ts`. C definitions:
`core/gpu/gpu_stream.h` (transport) and `core/gpu/gpu_records.h` (records);
TypeScript mirror: `platform/web/bindings/gpu-records.ts`. Any change bumps
`GPU_STREAM_VERSION` and this document.

## Division of labour

The CPU side does everything up to the rasteriser, exactly as the software
reference renderer does: index/vertex fetch, the vertex program (Maxwell
interpreter), primitive assembly, clipping, the viewport transform and face
culling. What crosses is screen-space triangles plus the pixel program
translated to WGSL (`core/gpu/wgsl.h`). The GPU rasterises, runs the pixel
program, and does depth/stencil, blending and the colour write mask.

Render targets exist only as GPU textures: their guest memory is not
written, except where the guest's CPU is known or likely to read it
("Readbacks" below). The guest's presents of them become PRESENT records, and 2D-engine
blits from them become COPY records. Textures are decoded on the CPU
(block-linear, BCn, ASTC) and uploaded once, then again only when their
guest bytes change.

## Transport

A single-producer / single-consumer byte ring in linear memory. In the web
build both the header and the ring live in the layout's `gpu_ring` region:
the header is at its base and the ring starts at +64. In `voland-cli
--gpu-stream` the ring is a static buffer.

| Offset | Field |
|---|---|
| +0 | u32 magic `VGPU` (0x55504756) |
| +4 | u32 version (6) |
| +8 | u64 ring base (linear-memory offset) |
| +16 | u64 ring capacity |
| +24 | u64 write position (monotonic bytes; release-stored on publish) |
| +32 | u64 read position (monotonic; advanced by the consumer) |
| +40 | i32 write signal (bumped + `memory.atomic.notify` on publish) |
| +44 | i32 read signal (bumped + `Atomics.notify` by the consumer) |
| +48 | u32 presents (PRESENT records written; the frame-rate meter reads it) |
| +52 | i32 readback signal: the last READBACK sequence answered (stored + `Atomics.notify` by the consumer; version 20) |
| +56 | u32 consumer features: 1 = it answers READBACK (version 20), 2 = also READBACK with the LATER flag (version 21); set by the consumer when it attaches |

- **Records.** Each record is `u32 type, u32 size` (header included, a
  multiple of 8), then the payload. A record never straddles the ring's
  end: the producer writes a PAD record (type 0) to the end and continues
  at offset 0.
- **Producer.** Publishes at the end of every submission and at every
  present. When the ring is full it waits on the read signal
  (`memory.atomic.wait32`, 20 ms slices).
- **Consumer.** Waits on the write signal with `Atomics.waitAsync`. It
  executes records in place and advances the read position after each one.
- **Size limit.** A record is at most half the ring (`gpu_stream_max_payload`).
  Large uploads are split into row chunks; a draw with more vertices than
  fit is split into several DRAW records.

## Records

All fields are u32 little-endian unless noted. Ids are the producer's; 0
means none.

| Type | Name | Payload |
|---|---|---|
| 1 | TEXTURE_CREATE | id, format (`GPU_FMT_*`), width, height, layers, usage (1 sampled, 2 render target), mip levels, reserved |
| 2 | TEXTURE_DESTROY | id |
| 3 | TEXTURE_WRITE | id, x, y, width, height, layer, bytes per row, data bytes; then the rows |
| 4 | SHADER | id, byte count, WGSL text (padded) |
| 5 | CLEAR | colour id, colour write mask, colour[4] (f32 bits or integers), depth id, flags (1 colour, 2 depth, 4 stencil), depth (f32), stencil, stencil mask, rect x, y, w, h |
| 6 | DRAW | `Gpu_Rec_Draw`, then its bindings, then the vertices |
| 9 | BUFFER_CREATE | id, bytes (version 6). An id that exists is made again with what it held, up to the smaller size (version 30: a vertex pool that grew) |
| 10 | BUFFER_DESTROY | id |
| 11 | BUFFER_WRITE | id, byte offset, bytes, flags (`GPU_BUFFER_WRITE_UNREAD`, version 28), then the bytes |
| 18 | BUFFER_COPY | source id, destination id, source offset, destination offset, bytes (version 32) |
| 12 | COMPUTE | `Gpu_Rec_Compute` (shader id, grid x/y/z, binding count), then its bindings |
| 7 | COPY | source id, destination id, source rect, destination rect, filter, destination layer (version 7), destination mip level (version 12), sRGB conversion (version 31) |
| 8 | PRESENT | id, rect, flags (1 flip x, 2 flip y) |
| 13 | TEXTURE_WRITE_LEVEL | id, mip level, layer, y, width, height (texels, whole blocks), bytes per block row, data bytes; then the block rows (version 8) |
| 14 | POOL_WRITE | byte offset, bytes, flags (`GPU_POOL_WRAP`), reserved; then the bytes, appended to the pool (version 9) |
| 15 | TEXTURE_REINTERPRET | source id, destination id: the destination takes the source's texels bit for bit (version 11) |
| 16 | MARK | u32 kind: the consumer does nothing; MARK_RECORDING (1) = everything used after it is created again after it (version 17) |
| 17 | READBACK | texture id, width, height, bytes per pixel, u64 dest, i32 sequence, u32 flags: the texels to linear memory, the producer waiting (version 20) unless flags has 1 = LATER (version 21) |

### DRAW

`Gpu_Rec_Draw` contains:

- **Shader:** the shader id.
- **Colour targets:** up to 8, each with its id, write mask, blend enable,
  and the colour and alpha op, source and destination factors. Factors,
  ops and compare functions are indices into WebGPU's enums.
- **Depth/stencil:** the depth target id, depth test, write and compare,
  stencil enable, front and back stencil faces, and the read mask, write
  mask and reference.
- **Fixed-function extras:** the blend constant and the scissor rectangle.
  WebGPU has no constant-alpha factor, so where the colour equation uses
  the guest's, the blend constant is its alpha in every component.
- **Counts:** varying count, flat mask, binding count and vertex count.
- **Vertex stage (version 3):** the vertex shader id (0: none), the vertex
  input count, the cull mode (0 none, 1 front, 2 back) and the front face
  (0 counter-clockwise, 1 clockwise).

Bindings follow the header:

- **DATA** (kind 1, binding 0): its bytes follow the binding entry. They
  are the draw constants of `wgsl.h` (surface height, flags, alpha test,
  the constant-buffer table, then per-texture sampler state - since
  version 18 only for the textures bound). Before version 9
  the constant buffers the program reads followed them; they are in the
  pool now (below).
- **TEXTURE** (kind 2, binding 1 + i for the first 16; version 35: 54 + i - 16
  for those after them, below): texture id. The pixel program reads
  it with `textureLoad` and does wrap, border, filtering, depth compare
  and swizzle itself, from the draw constants. A compare against
  fixed-point depth (Z16, Z24; flag `WGSL_TEXP_DREF_CLAMP`) clamps its
  reference to [0, 1] first, as GL and Vulkan do; ZF32 does not.
  `bytes` = 2 (`GPU_BIND_STENCIL`, version 23): the texture is a
  depth-stencil target bound as its stencil, a stencil-only view sampled
  as uint (the program declares it `u32`). The producer sets it when the
  texture's first component reads the stencil: R when R is typed UINT
  (R is then the stencil byte and G the depth, as Z24S8's bits lie; Pokemon
  Scarlet's lighting reads the stencil as R of a G24R8 view of its depth
  buffer), else G. A depth view read depth bits in its place.
  `bytes` = 1 (`GPU_BIND_FILTERED`): a SAMPLER binding follows and the
  program samples through it. With it, 4 (`GPU_BIND_CUBE`) and 8
  (`GPU_BIND_CUBE_ARRAY`) say the texture is bound as a cube map (below).
  `bytes` with 16 (`GPU_BIND_OTHER_GAMMA`, version 29): an 8-bit texture
  read the other way about sRGB than its format, through a view of the
  sibling format. The conversion belongs to the texture header, not to the
  memory: Pokemon Scarlet draws a Pokemon for its Pokedex into an sRGB
  target and pastes the bytes as they are into the page; decoded, it was
  much too dark. The producer sets it for render targets only (it creates
  other textures in the header's own format).
- **SAMPLER** (kind 3, binding 17 + i, i < 16): a hardware sampler for texture i
  where that gives the reference's result; its state word is bit 0
  magnification linear, 2 bits per axis u, v, w (0 repeat, 1 mirror, 2
  clamp to edge) from bit 1, bit 7 minification linear and bit 8 linear
  between mip levels.
- **IMAGE** (kind 5, binding 49, version 27): the image an image pass's
  pixel program stores to (below). `texture_id` is an `r32uint` render
  texture of one layer and level; `bytes` its bytes per row in the buffer
  the program sees, a multiple of 256.
- **STORE** (kind 6, binding 50 + k, version 34): image k a compute program
  stores to, a colour texture of one level bound write-only as a storage
  texture (`texture_storage_2d_array`). `bytes` of render target ids follow
  inline, one u32 a layer: after the dispatch layer k is copied to the
  target ids[k] (0: to none). Below, "Images".

### More than 16 textures (version 35)

A guest stage may bind 32 textures; WebGPU promises 16. A consumer whose
device samples 32 a stage (`maxSampledTexturesPerShaderStage`; Apple GPUs in
Chrome: 48) reports `GPU_DEVICE_MORE_TEXTURES`, and draws and dispatches then
bind up to 32 (`WGSL_MAX_TEXTURES`), else 16 (`WGSL_BASE_TEXTURES`). Samplers
stay at 16 a stage on every device, so textures 16 and up never have one: the
program filters them itself. They bind from 54 on
(`WGSL_MORE_TEXTURES_BINDING_BASE`), after every other binding, so the
programs, and the players' shader caches, of all other draws are what they
were. A texture past the limit reads (0, 0, 0, 1).

### Mip levels (version 2)

A sampled texture whose guest header has a mip chain is created with
`levels` > 1 (float 2D and 2D-array textures only). The producer uploads
level 0. The consumer rebuilds the other levels from it with a 2x2 box
filter, before the next draw that samples a texture written since. Pixel
programs choose the level per pixel: from derivatives of the texel-space
coordinates in uniform control flow, from the instruction's explicit LOD
(LL), or level 0 (LZ, and wherever derivatives are undefined). They then
apply the sampler's bias and its min/max LOD clamps (draw constants,
`wgsl.h`). A one-level texture samples exactly as in version 1.
`VOLAND_GPU_MIPMAPS=0 voland-cli ...` records level 0 only, which matches
the software reference.

Version 1 streams still replay: a 24-byte TEXTURE_CREATE has one level.

Vertices form a triangle list. Each vertex is x, y in WebGPU NDC, z, 1/w
(f32), then `varying_count` × 4 u32. Varyings are already divided by w
where the program interpolates them perspective-correct, so the GPU
interpolates screen-linearly; flat ones are the provoking vertex's.
Front-facing triangles wind counter-clockwise in NDC. Culling is already
done, so the pipeline uses `cullMode: none`, and the winding only feeds
`@builtin(front_facing)`.

### Vertex stage (version 3)

When `vs_shader_id` is not 0, the vertices are not transformed. Each one is
`1 + vertex_input_count` × vec4<u32>: (vertex id, instance id, 0, 0), then
the vertex program's input vectors as fetched (locations 0..count). They
go through the `vs` entry point of shader `vs_shader_id`. That entry
point is a translated Maxwell vertex program whose epilogue applies the
viewport (the DATA binding's viewport words and its own constant-buffer
table, `wgsl.h`) and emits the pixel program's varyings. The provoking
vertex comes first in each triangle. The pipeline culls with `cull_mode`
and `front_face`. WebGPU judges winding in framebuffer coordinates (y
down), so `front_face` is the guest's winding on screen.

### Indexed vertex-stage draws (version 4)

`Gpu_Rec_Draw.index_count` (then a flags word, version 5) follows `front_face`.
When a vertex-stage draw has `index_count` > 0, its `vertex_count`
vertices are the draw's distinct vertices: each guest vertex once per
record, in first-use order. They are followed by `index_count` u32
indices, a triangle list with each triangle's provoking vertex first,
and then the record's padding. The consumer stages the indices after the
vertices in the same buffer and calls `drawIndexed`. Silksong's 250k-slice
stream shrinks from 197 to 128 MB, and an SSBU fight's vertex data was
about 27 MB per frame before this.

### Re-described render targets (version 11)

GPU drawing never writes guest memory, so the bytes under a GPU-only
render target are whatever the CPU last left there. When the guest binds
the same address as a target in another format, the producer used to
load the new view from those bytes; on the Switch it would see what the
previous view drew. Animal Crossing renders its water buffer (RG16F) into
memory an RG11B10 target uses later in the frame: the stale bytes were an
RGBA8 clear, which read as NaN, and the sea drew black.

Now, when the new view covers the same bytes texel for texel (same width,
height, bytes per texel and layout; colour formats whose GPU texels are
the guest bytes; the old view not stale), the producer creates the new
texture, sends TEXTURE_REINTERPRET from the old one, then destroys the
old one. The consumer copies through a buffer (a texture copy keeps the
format). Any other re-description loads from guest memory as before.

### Polygon offset (version 10)

`Gpu_Rec_Draw` ends with `depth_bias` (i32), `depth_bias_slope` and
`depth_bias_clamp` (f32 bits): the guest's SET_DEPTH_BIAS,
SET_SLOPE_SCALE_DEPTH_BIAS and SET_DEPTH_BIAS_CLAMP while
SET_POLY_OFFSET_FILL is on, all 0 otherwise. The consumer passes them as
the pipeline's `depthBias`, `depthBiasSlopeScale` and `depthBiasClamp`.
Shadow passes rely on them: without the offset, Animal Crossing's lit
surfaces compare against themselves in the shadow map and speckle.
The WebGPU consumer rounds the slope factor to 4 significant bits
(within 1/32) first: the offset is pipeline state, and TOTK derives its
shadow passes' slope from the camera, so exact values built a new pipeline
every few frames (1519 pipelines after ten minutes; 354 rounded). The
stream itself carries the exact value.

### Pooled indices (version 16)

`Gpu_Rec_Draw` ends with `index_buffer`, `index_offset` and `base_vertex`
(i32), replacing the reserved word. With `GPU_DRAW_POOLED_INDICES` in
`flags` (pulled vertex-stage draws only), no indices follow the record:
its `index_count` indices are the guest's own index buffer, u32 or u16
(`GPU_DRAW_INDEX16`), at byte `index_offset` of buffer `index_buffer` (an
index pool beside the vertex pool, synced the same way; sharing the vertex
pool evicted Super Mario Odyssey's vertex chunks).
Each index plus `base_vertex` is the guest vertex id, as `drawIndexed`'s
`baseVertex` adds it; the consumer creates mirror buffers with INDEX usage
to allow this. The producer uses it for a pulled triangle list when one
record holds the whole draw in the guest's order, without restarts or flat
varyings; anything else carries u32 ids as before. Tears of the Kingdom's
records carried about 4 GB of indices per 20 s before this.

### Points (version 15)

`GPU_DRAW_POINTS` in `Gpu_Rec_Draw.flags` (vertex-stage draws only): each
index is a point, drawn by a `point-list` pipeline - WebGPU points are one
pixel, so only draws whose point size (POINT_SIZE, 0x546) is at most 1
come this way; larger points stay quads of CPU-shaded vertices, and so do
points whose vertex program writes their size or whose pixel program reads
its place in them (version 25). Before,
every point went through the CPU, where a vertex program sampling what the
GPU drew read stale guest copies: Tears of the Kingdom measures its scene's
brightness with 25 such points, blended into one pixel of an 8x1 target.

### Unclipped depth (version 13)

`GPU_DRAW_UNCLIPPED_DEPTH` in `Gpu_Rec_Draw.flags`: the game set
SET_VIEW_VOLUME_CLIP_CONTROL to clamp depth at the near plane instead of
culling there. The pipeline takes `unclippedDepth` (the
`depth-clip-control` feature; without it the draw is clipped as before).
Tears of the Kingdom draws its light tiles' depth as quads at z = -1 this
way; clipped, its lights failed their depth test.

SET_VIEWPORT_CLIP_CONTROL's fields (NVIDIA's open-gpu-doc class headers):
bit 0 MIN_Z_ZERO_MAX_Z_ONE, bits 1-2 GEOMETRY_GUARDBAND_Z, bit 3
PIXEL_MIN_Z and bit 4 PIXEL_MAX_Z (0 clip, 1 clamp), bits 11-13
GEOMETRY_CLIP (0 WZERO, 1 PASSTHRU, 2 FRUSTUM_XY, 3 FRUSTUM_XYZ,
4 WZERO_NO_Z_CULL, 5 FRUSTUM_Z, 6 WZERO_TRI_FILL_OR_CLIP). Depth is
clamped at a plane only when the geometry clip mode has no z (not 3 or 5)
and that plane's PIXEL_*_Z says clamp. WebGPU has one switch for both
planes, so only a near clamp sets the flag, and the far plane then clamps
too. Breath of the Wild and Tears of the Kingdom use 0x181d (x/y/z clip)
on most draws and 0x101a (x/y clip, both planes clamped) for a 736x720 Z16
heightfield of the ground around the player: hills above that volume
write the near depth. Breath of the Wild's sun shafts test against it, so
clipped (as Voland read bits 1/2 as cull switches from 2026-12-06 to
2026-12-14) the underground Shrine of Resurrection filled with sunlit haze.

### Vertex pulling (version 5)

With `GPU_DRAW_VERTEX_PULL` in `Gpu_Rec_Draw.flags` a vertex-stage draw
has no vertices (`vertex_count` 0). Its `index_count` u32 indices are
guest vertex ids, the vertex stage's `@builtin(vertex_index)`, and the
pipeline has no vertex buffers. The vertex program decodes its inputs
itself (`vfetch` in `core/gpu/wgsl.c`). It reads them from the draw's
data binding, which carries after the constants and constant buffers:

- per input location l, four words at `WGSL_DRAW_VS_INPUTS + 4 l`
  (`core/gpu/wgsl.h`):
  - the byte offset in the binding of its stream's first copied element;
  - the stride | `WGSL_VSI_ACTIVE` | `WGSL_VSI_INSTANCED`;
  - the guest's VERTEX_ATTRIB word (offset, size, number type, BGRA swap);
  - the vertex id of the first copied element; for an instanced input
    (since version 24) 0 when every instance of the record reads the
    first copied element, else phase << 16 | divisor: instance i reads
    element (phase + i) / divisor;
- the instance id at `WGSL_DRAW_VS_INSTANCE`;
- each stream's bytes over the record's id span (an instanced stream:
  the elements the record's instances read), 8-byte aligned.

A record ends where its ids' span would no longer fit the 2 MiB data
window. A triangle whose own ids are too far apart switches the rest of
the draw to the version-4 form, with decoded inputs from the CPU.

The CPU's work per vertex goes away: no attribute fetch, no format
decoding and no per-record vertex map. In an SSBU fight, `fetch_attribute`
and its vertex window refills were about a third of the CPU worker before.
`voland-cli --no-vertex-pull` keeps the version-4 form.

### Compressed textures as they are (version 8)

Where the GPU worker's device samples block-compressed formats
(`texture-compression-bc`, `texture-compression-astc`; the worker reports
them, the CPU worker passes them to the core with
`emulator_set_gpu_compression_ffi`), raster3d uploads BCn and LDR ASTC
textures undecoded: TEXTURE_CREATE names one of the `GPU_FMT_BC*` /
`GPU_FMT_ASTC_*` formats (appended after `GPU_FMT_R32_SINT`, in
gpu-records.ts' order), and every mip level of every layer arrives as
TEXTURE_WRITE_LEVEL records of deswizzled block rows. The consumer builds
no mips for these (it cannot render to them). 2D, 2D-array and cube
images qualify. WebGPU only creates whole-block textures, so an image
that is not whole blocks gets a GPU texture rounded up to them (the
guest's blocks cover the padding); its draws sample at the image's own
size (`WGSL_TEXP_SIZE`) with no hardware sampler, so wrap and clamp happen
at the image's edge. Every texture the CPU itself samples is still
decoded. `?compressed=0`
turns it off. Version 7 consumers ignore record 13 and never see the new
formats unless a device reported them.

### The pool (version 9)

A draw's constant buffers and the global memory its programs read
(`wgsl_find_globals`) no longer ride in its data. They live in one pool,
a read-only storage buffer of `GPU_POOL_BYTES` (16 MiB) that every draw
binds at `WGSL_POOL_BINDING`, where its programs read it as `P`:

- **POOL_WRITE** (record 14): `Gpu_Rec_Pool_Write` {offset, bytes, flags,
  reserved}, then the bytes. Offsets and sizes are multiples of 4.
- **Tables.** The constant-buffer tables' offsets (`WGSL_DRAW_CBUF_TABLE`,
  `WGSL_DRAW_VS_CBUF_TABLE`) are words into the pool, and each global
  buffer's copy offset (word 3 of `WGSL_GLOBAL_WORDS`) is bytes into it.
  The draw constants themselves stay in the data. Compute is unchanged:
  its constant buffers are still in its data.
- **Reuse.** raster3d keeps the pool's contents and, for each
  constant-buffer slot and global buffer of each stage, where its last
  chunk is. A chunk equal to that one is not written again; the draw
  points at it. Tears of the Kingdom repeats 96% of its constant-buffer
  bytes and 99.7% of its global-memory bytes from one draw to the next,
  which had been ~38 MB a frame.
- **Epochs.** Writes only append. Before a draw, if its chunks at their
  largest might not fit, the pool starts again at offset 0 and nothing
  older is reused. The first write of an epoch has `GPU_POOL_WRAP`: the
  consumer submits the commands it holds before applying it, since they
  read the old contents. Within an epoch nothing is overwritten, so other
  pool writes go straight to the queue.
- A new stream (`raster3d_set_gpu`) starts a new epoch.

### Slices into layers (version 7)

COPY carries the destination's array layer. A guest that renders a 3D
texture binds each slice as its own render target; before a draw samples
the volume, raster3d copies those slice targets into the layers of one GPU
texture (`gpu_gather`), and the shader blends between layers as for
any 3D texture. Mario Kart 8 Deluxe draws its colour-grading LUT this way.
Version 6 copies have no layer word, and parse as layer 0.

### Depth buffer to depth buffer

A COPY whose source and destination are both depth textures moves depth
between their rectangles, point sampled when they differ in size: a pass
that writes `frag_depth`, as WebGPU copies depth24plus only whole. The
destination keeps its stencil (no shader writes stencil). Pokemon Scarlet
makes full, half and quarter size copies of its depth each frame with the
2D engine, naming both as a colour format of the same texel size; raster3d
sends a COPY for those (`raster3d_gpu_copy`), as the depth itself never
reaches guest memory.

### Copies between sRGB and plain formats (version 31)

The 2D engine moves colours, not bytes: a blit that names an sRGB format
for its source and a plain one for its destination decodes the curve, and
the other way round it encodes. COPY's last word says so
(`GPU_COPY_TO_LINEAR`, `GPU_COPY_TO_SRGB`); 0 keeps what the texels hold,
whatever formats the two textures have on the GPU. The formats the blit
names decide, not the one the source was last drawn as. Pokemon Scarlet
takes the picture on a new Gym Badge's page this way (sRGB to plain) and
shows it as linear colour; with the bytes kept it was one sRGB curve too
bright. The CPU path (`t2d_blit`) converts likewise. Version 30 copies have
no such word, and parse as 0.

A COPY's source rectangle may have a negative width or height: it is read
from its far edge back, so the picture comes out turned over. The 3D
engine's textured rectangle (docs/DESIGN.md) sends such copies.

### Cube maps from targets (version 12)

COPY carries the destination's mip level too. Super Mario Odyssey renders
its environment probes one face and one mip level at a time, each its own
render target, and samples them as cube maps with an explicit level
(roughness picks it). Before a draw samples such a cube, raster3d copies
the 6 faces x levels targets into the layers and levels of one GPU
texture (`gpu_gather`); bound alone, the first face's level 0 read as
garbage for most directions and levels (bright speckles over the ground).
Gathers copy a source target again only when it was drawn into, cleared or
uploaded since, and all of a level's when one of them was re-created. Version 11 copies have no level word and parse as
level 0. A copy into a level above 0 must be a plain texture copy (same
format and size); other copies draw into level 0.

### Array layers from targets

No format change: the same gather serves a 2D (or cube) array whose layers
are separate render targets, one layer stride apart. TOTK's deferred
lighting draws diffuse and specular light as two targets of one pass and
samples them as the two layers of one array; bound alone, the first target
served both layers and torch light washed cave walls out.

### Mip chains from targets

No format change: a 2D texture whose mip levels are separate render targets
(a downsample or bloom pyramid) is gathered into the levels of one GPU
texture, as far as its levels are targets of its format, and an array's
levels where every layer has one. A level the draw itself renders to is not
copied for that draw; a draw into level 0 samples that target as it is, as
does a depth-stencil chain. The consumer creates a gathered texture (usage
render) with the levels asked for in any format, depth and integer ones
too: they arrive by copies alone, and it never builds a depth or integer
texture's levels. Depth sources are copied whole, any depth format into the
same one, at any layer and level, so a depth chain ends before a level whose
target is not exactly level 0's size halved; a colour level is copied as far
as its target and the texture's level both reach.

One gathered texture serves every view of a chain, with as many levels as
the deepest asked for; a view of fewer lowers its LOD clamp (draw constants).
When a view finds more levels than it has, the texture is destroyed and
created again with them.

### Draw constants by bound textures (version 18)

The per-texture sampler state moved to the end of the draw constants
(`WGSL_DRAW_TEXTURE_PARAMS`, after the pixel program's globals), and a
draw's DATA carries the constants only up to its last bound texture
(`WGSL_DRAW_CONSTANTS_FOR(texture count)`), not all `WGSL_MAX_TEXTURES`.
Whatever follows (pulled streams, compute's constant buffers) starts
there. Tears of the Kingdom's draws had sent 1,568 bytes of constants
each, most of them sampler state for textures no program bound.

### Several instances in one draw (version 24)

Bits 16-31 of a draw's `flags` (`GPU_DRAW_INSTANCES_SHIFT`) hold the
instances it makes, less one; the consumer passes the count to WebGPU's
draw. A record without them, as in older recordings, makes one. More than
one comes only with `GPU_DRAW_VERTEX_PULL`: a pulled vertex program takes
WebGPU's `instance_index`, which counts from 0. It adds it to
`WGSL_DRAW_VS_INSTANCE`, the first instance's id, and picks each instanced
input's element with it.

The guest issues an instanced draw one instance at a time (a macro's
BEGIN, draw, END), so `gpu_channel.c` holds a draw back while the next
methods only repeat it for the next instance; any other method issues it
first, and a submission's end does too. Draws under a render condition and
draws with inline indices are never held. The renderer then makes one
record of the run only where nothing but the instance id and the elements
of instanced streams differs, and otherwise draws one instance and carries on from the next:

- the record is the draw's only one, and its vertices are pulled;
- its textures were found without shading a vertex;
- the draw samples none of its own colour targets, nor a depth target it
  writes, nor a volume or array gathered from one of them;
- its pixel program does not write guest memory;
- the program writes no layer, and no viewport index while viewports 1-15
  differ from viewport 0, and stream output is
  off;
- the elements the instances read of each instanced vertex stream fit the
  record's data window (a run stops where they do not), and all of them
  are read from the same place: guest memory, or one mirror whose pages
  the GPU wrote. A divisor above 65535 ends the run with its element.

Outdoors in Pokemon Scarlet this turns 5.1 million draws of a run into 0.9
million records; Super Mario Odyssey's New Donk City, whose instances read
their transforms from an instanced stream, makes half as many. `VOLAND_MERGE_INSTANCES=0` turns the holding off, for
measurement.

### Clip distances, dual-source blending, point coordinates (version 25)

The records' layout is unchanged; what their values and shaders may hold is
not:

- **Blend factors** 13-16 are WebGPU's `src1`, `one-minus-src1`,
  `src1-alpha` and `one-minus-src1-alpha`. They come only to a device that
  reported `GPU_DEVICE_DUAL_SOURCE` (`dual-source-blending`), in draws with
  one float colour target; the pixel program then writes `@blend_src(0)` and
  `@blend_src(1)`, the second from the guest's colour output 1. Elsewhere
  such a factor is `one`, with a log line.
- **User clip planes** (USER_CLIP_ENABLE, where the vertex program writes
  the plane's distance): with `GPU_DEVICE_CLIP_DISTANCES`
  (`clip-distances`) the vertex module writes `@builtin(clip_distances)`
  and its pixel module is as ever. Without it, the distances are vec4
  varyings after the last one and the pixel module discards where one is
  negative. `varying_count` does not count them. A plane that culls whole
  primitives (USER_CLIP_OP), or a draw with no varying to spare, takes the
  CPU's clipper and transformed vertices - unless its vertex program
  samples textures, reads memory or pulls a stream the GPU wrote (the CPU
  would read stale copies), or it has more than 4096 vertices: such a draw
  stays on the GPU, not culled and clipped only at the planes that fit,
  with a log line.
- **Point coordinates** (a[0x2E0], a[0x2E4], under POINT_SPRITE): the x and
  y of one more varying of the transformed vertices, counted in
  `varying_count`. In a point list (a vertex program that samples textures,
  reads memory or pulls a stream the GPU wrote keeps it) they read 0.5, the
  point's centre.
- **Stencil faces.** WebGPU has one reference and one pair of masks for
  both faces. A record carries those of the face it draws. A draw of both
  faces whose values differ, where both use them, takes two records: with a
  vertex stage, the front faces (`cull_mode` back) and then the back faces
  (`cull_mode` front); with transformed vertices, one record per run of
  triangles facing the same way. A face with write mask 0 uses neither the
  reference nor the write mask for its operations: beside a face that
  writes, its operations are sent as `keep`.

### Hardware cube maps (version 26)

A cube map with a seam mode (CUBEMAP_INTERFACE_FILTERING) is filtered
across its faces' edges. The device's sampler does that for a cube view, so
such a texture is bound as one: `bytes` = `GPU_BIND_FILTERED |
GPU_BIND_CUBE`, a view of dimension `cube` over its first six layers,
declared `texture_cube<f32>`; with `GPU_BIND_CUBE_ARRAY` too, a `cube-array`
view over its whole cube maps, declared `texture_cube_array<f32>`. The
program passes the guest's direction as it is (both number the faces and
turn their axes alike) with the level of detail it computes for any
texture. The view and the program come from one descriptor
(`Wgsl_Program_Desc.hw_cube_mask`, `cube_array_mask`), and the pipeline's
key says "C" or "A" for the binding where a 2D-array one says "F".

The producer (`gpu_bind_texture`, `gpu_settle_cubes`) sets it when the
texture is float, filterable, unpadded and square with a multiple of six
layers, and every instruction that names it is one WGSL has a cube function
for: TEXS, TEX and TXD of a cube map without texel offset or depth compare,
TMML, TXQ. A cube map whose faces clamp or wrap keeps its taps in the
shader, and so does one that fails the list; those clamp at the edges
whatever the seam mode. The consumer skips a draw whose texture cannot be
viewed as the flags say, and logs it once.

Super Mario Odyssey lights about half its draws from a cube map; reading the
neighbouring faces in the shader instead takes up to eight reads a sample.
`VOLAND_HW_CUBES=0` keeps every cube map on the shader's taps, for
measurement.

### Triangle strips from the index pool (version 19)

`GPU_DRAW_STRIP` (flag 32) is only set together with
`GPU_DRAW_POOLED_INDICES`. It means the draw's `index_count` pooled
indices are a triangle strip, which the consumer draws with WebGPU's
`triangle-strip` topology and the matching `stripIndexFormat`, so the
format's all-ones index (0xFFFF or 0xFFFFFFFF) restarts the strip.

The producer sets it for a pulled, indexed strip under these conditions:
- the indices are 16 or 32 bits;
- primitive restart is off, or restarts at exactly that all-ones value;
- no all-ones index appears when restart is off;
- the pixel program has no flat varyings (a strip's triangles start at
  another corner than the assembler's).

Any other strip goes as before, as a triangle list in the assembler's
order with each triangle's provoking vertex first.

At Tears of the Kingdom's Gerudo Town, 99% of the strip indices were
16-bit with restart at 0xFFFF, and ~36% of all assembled ids were strips.
Each strip index used to become about three u32 list indices in the
stream.

### Image passes (version 27)

A pass without colour or depth output whose pixel program stores 32-bit
words in one image: SUST, or SURED (a reduction without a result, such as
the maximum). Pokemon Scarlet makes its water reflections this way: it
clears a 480x270 image, then each pixel's program works out where that
pixel is mirrored and reduces its own position into the texel there, and a
later pass draws the pixel each texel names. The reduction samples depth,
which only the GPU has, so it cannot run on the CPU.

WebGPU has no atomics on storage textures. A buffer stands in for the
image: before the draw the consumer copies the texture into it, the
program updates it as `I0: array<atomic<u32>>` (binding 49), and after the
draw it is copied back. The draw has a render pass of its own, its colour
targets bound with an empty write mask, and is never skipped while its
pipeline builds. After the texture parameters the constants hold the
image's width, height and words per row (`WGSL_DRAW_IMAGE_PARAMS`); a store
outside the image does nothing. A KIL in such a program marks the pixel
and the `discard` follows its loop.

The producer takes such a pass when
- every image instruction names the same image, its handle a word of a
  constant buffer (`wgsl_trace_handle`), and nothing else is stored or
  read from global memory;
- the image is 2D, 32-bit uint, of one level and layer, at most 2048 a side
  and 960x540 texels in all, as is the area drawn;
- the draw is one instance, and none of its colour targets is the image.

A pass that only stores (SUST) goes to the GPU where a SURED pass keeps the
image there already; else the CPU shades it, as guest memory may be what
reads it. The CPU's stores to an image GPU passes reduce into read its
texels back first. A pass the GPU cannot take goes one of three ways:
- its only stores are SUREDs: skipped, since the CPU would reduce over
  stale depth;
- it also has SUST, SULD or SUATOM: shaded on the CPU, reductions
  included;
- it also stores to global memory: drawn on the GPU without the reduction,
  or on the CPU if its buffers do not fit in mirrors.

In colour draws, vertex and compute programs on the GPU, SURED does
nothing. `VOLAND_IMAGE_PASSES=0`
(`?env=VOLAND_IMAGE_PASSES=0`) turns image passes off.

### Recording marks (version 17)

MARK is a record the consumer skips. `raster3d_gpu_record` asks for
MARK_RECORDING after the next PRESENT: raster3d then forgets every texture,
surface, gather and shader it had sent and destroys its mirrors (those
destroys come before the mark), so the records after the mark create
again everything they use. The browser's GPU worker records from there
(`tools/perf.mjs` drive command `gpurecord FILE N`, posted to a local
server in pieces) into the file layout `tools/replay-gpu-stream.mjs`
replays - a recording of the browser's own run, with whatever the guest
read back from the GPU, where a native recording runs without a GPU.
The file does not name its version: replay a recording with the build that
made it (before version 28 a BUFFER_WRITE's header was 4 bytes shorter).

### Readbacks (version 20)

In GPU mode render targets live on the GPU: guest memory never sees what
is drawn into them. A guest that copies a target out with the DMA engine
and reads the copy on the CPU - Tears of the Kingdom renders each fused
weapon into a 256x144 target, copies it out and saves it as the
inventory's icon PNG - would copy stale bytes. `dma_launch` calls
`raster3d_gpu_read_back` on its source first: each GPU surface there that
was drawn since its last readback, at most `RASTER_MAX_GPU_TARGET_BYTES`
(64 MiB; one over `RASTER_READBACK_BYTES`, 4 MiB, is answered into the
buffer its own upload goes through), gets a READBACK record, and the producer waits (`gpu_stream_wait_readback`) for
the answer. It gives up only on a consumer that reads nothing for
`GPU_STREAM_GONE_WAITS` waits (~10 s): with a limit of 2 s, a weapon menu
opened with a cold shader cache (4.7 s of pipelines in one frame) copied
out a stale piece of the scene as an icon, and the game saved it. The consumer executes everything before it,
copies the texture to a buffer, maps it, writes the texels (rows of width
x bytes per pixel, no padding) to `dest + 8` and a status to `dest` (1
ok, 2 failed), then stores the sequence in the header's readback signal
and notifies. The producer writes the texels into guest memory in the
target's layout (`write_surface_texels`, the save states' writeback) and
the copy proceeds. A consumer that does not set feature bit 1 is never
asked: a native run writing the stream to a file has none.

A copy into part of a drawn block-linear target (copy engine, 2D engine on the CPU, inline upload) reads that target back too (`raster3d_gpu_read_back_target`), as the block rows it touches are uploaded again from guest memory. Copies of whole block rows, and into targets guest memory already holds, do not wait. Plain (pitch) bytes copied or uploaded into pages of a block-linear kind (DESIGN.md, "Page kinds in the copy engine") name no layout: the colour target drawn last of those that begin where the bytes do is read back (`raster3d_gpu_read_back_piece`), unless they cover all of it; one that begins elsewhere is left alone. A block-linear source of a 2D copy done on the CPU is read back like the DMA engine's.

A compute program that runs on the CPU (its first profiling runs, or one
that cannot run on the GPU) samples textures from guest memory too. Each
run notes which of the textures it sampled are GPU render targets (up to
`COMPUTE_TARGETS_HELD` per program, kept in its profile), and before the
next run - before the memo, whose key hashes those textures - each is
read back the same way and the textures over it re-checked. Z16 depth
targets read back as well (`depth16unorm` texels are the guest's bytes);
other depth formats do not. Tears of the Kingdom's splash particles,
which read memory outside their storage buffers and so always run on the
CPU, collide with a Z16 heightfield of the ground drawn on the GPU every
frame; without the readback they saw a heightfield of zeros.

Such a readback waits for the GPU to finish all it was given before, and
a program that collides with the ground does so every frame. So the
producer (`compute_read_back`) asks for these targets with
`GPU_READBACK_LATER` (version 21, below) when it can, and the program
samples the texels of the frame before while this frame's are on their
way: the ground is then one frame old for its particles. It waits, as
above, for a target guest memory never had, for one it holds an older
frame of (`COMPUTE_TARGET_LAG`), and for one over `COMPUTE_TARGET_BYTES`.
What is asked for in one frame lands together, oldest drawn first: those
targets may be the layers of one texture, or share memory. An answer is
dropped when the guest wrote there meanwhile (by the texture cache's
sampled hash) or newer texels are there. `VOLAND_COMPUTE_LAG=0` always
waits; the "stream detail" log line counts them ("for CPU compute").

Where targets alias the same bytes (a title reusing transient memory
within a frame), one readback call takes them oldest drawn first (the
surfaces' `written` ticks), so the guest bytes end as the last one drawn
left them, as the save states' writeback already does. Tears of the
Kingdom's heightfield is a 720x720 array of four layers, each drawn as
its own 736x720 Z16 target 0x114000 bytes apart, in memory it reuses for
384x376, 512x512 and 1024x1024 Z16 targets elsewhere in the frame; in
surface-slot order an older one could land last.

### Small targets, read back without waiting (version 21)

A guest CPU also reads render targets in place, with no copy to hook.
Breath of the Wild finds the object under the Magnesis and Stasis
reticle that way: it draws every actor's 64-bit pointer as four 16-bit
channels into an RGBA16_UNORM buffer, shrinks that to one texel, and
reads the texel. With zeros there neither rune ever took hold of
anything. Three things make it work:

- every colour target whose texels take at most 1 KiB
  (`SMALL_TARGET_BYTES`) is asked for before the next fence the guest can
  see (semaphore release, syncpoint increment, end of submission), with
  `GPU_READBACK_LATER`: the
  consumer copies the texture where the record stands, carries on, and
  answers once the copy is mapped - the texels at `dest + 8`, the
  sequence at `dest + 4`, the status at `dest` last (the header's signal
  is not used; `dest` is notified). The producer writes what has arrived
  into guest memory, oldest first, and waits for an answer only once it
  is three frames old (`SMALL_TARGET_LAG`, `VOLAND_SMALL_LAG`), or a
  frame old while a pitch-linear one is among those asked for
  (`SMALL_LINEAR_LAG`: they land in order). Waiting
  for every one cost Super Mario Odyssey, whose small targets are nearly
  all tiled, 15% of its frame rate. A frame was too short: the consumer
  sends the copies with the rest of its stream, so an answer comes about
  a frame and the GPU's time later. Mario Kart 8 Deluxe draws about a
  hundred 16x16 probe faces a frame and its GPU thread spent 70% of its
  time waiting for them (95% busy, 36 fps on an M1); three frames take
  it to 41 fps with the GPU thread 34% busy. A pitch-linear target, which a title
  lays out in plain rows for its CPU to read, was waited for at its own
  fence until Hateno village showed that wait on the critical path of
  every frame (6.5 ms, twice in three frames; GPU thread 95% busy): the
  guest's QueueBuffer waits for those answers instead (below), +6.6% frame
  rate there. `VOLAND_LINEAR_AT_FENCE=1` brings the fence wait back.
  The guest bytes are hashed when the target is bound, and again when the
  texels are asked for and when they arrive: bytes that changed belong to
  someone else by then (reused memory) and are left alone.
  `VOLAND_SMALL_READBACK=0` turns this off;
- up to 64 answers are outstanding (`RASTER_SMALL_READBACKS`), several per
  target. Breath of the Wild loads its water table (tint, depth scales
  and offsets of eight kinds of water) from a texture one texel a frame
  through one small target. Asking a frame late, and only once per target
  until its answer came, gave most of the table the texel before: the
  Great Plateau's ponds were solid white. It checks no fence for these
  texels but reads each two frames after drawing it, so for a title with
  pitch-linear small targets QueueBuffer waits until the GPU thread
  has finished the frame before and that frame's pitch-linear answers
  have landed (`wait_for_last_frame`, vi.c: `raster3d_end_frame` returns
  how many were asked for by then, `raster3d_linear_landed` compares;
  `VOLAND_SMALL_FRAMES=0` turns that off). Without it the async GPU could
  trail by more, and 9 to 33 of the table's 56 entries were wrong, boot
  after boot; landing them a frame late with no such wait left 16 to 24
  wrong;
- RGBA16_UNORM targets are `rgba16unorm` textures (`GPU_FMT_RGBA16_UNORM`,
  after the ASTC formats) on a device with WebGPU's
  `texture-formats-tier1`, reported as `GPU_DEVICE_NORM16`. As
  `rgba16float`, which they remain elsewhere, 11 bits of each channel
  survive, which is no pointer. The format does not filter in the sampler,
  so a filtered sample of one takes the shader's filter. R16_UNORM targets
  are `r16unorm` in the same way since version 22 (`GPU_FMT_R16_UNORM`):
  Breath of the Wild keeps its terrain heights in one, and half floats
  made 10 cm steps of its slopes. Since version 33 so are the rest:
  RG16_UNORM and the three SNORM ones. Super Smash Bros. Ultimate's shadow
  map holds a depth and its square in an RG16_UNORM and adds 0.0001 to
  their variance; a half float is off by up to 0.0005 near 1, the variance
  came out 0 and lit pixels black, specks all over a fight. Without the
  feature all of them are half floats; their guest bytes are converted
  when a target is filled from guest memory, and back for a save state.

#### Larger targets in plain rows

A title draws into tiled targets unless its CPU is to read the result, so
a pitch-linear one over the small targets' size, up to 16 MiB
(`ROWS_TARGET_BYTES`: 1920x1080 at 8 bytes a texel), is written back too:
asked for with `GPU_READBACK_LATER` at the fence of the submission that
drew it, once per drawing. The answers go into 8 slots of 4 MiB
(`RASTER_ROWS_READBACKS`); a larger target takes up to four side by side,
so two of the largest or eight small ones are on their way at once. The answer lands at
the first draw or fence after it arrives and is waited for only once it is
a frame old (`ROWS_TARGET_LAG`, `VOLAND_ROWS_LAG`). Waiting at the fence
itself, 60 times a second in Super Mario Odyssey, kept its GPU thread
93-94% busy in an A/B where it was 69-81% without; asked for this way
there is no difference. Guest bytes that changed after the texels were
asked for are left alone. Breath of the Wild keeps maps around Link this
way, and without their texels its CPU planted no grass: whole fields were
bare after a normal start, and green only once a save state had written
the GPU's targets into guest memory. One of those maps is 512x512 RGBA8
(1 MiB): the grass colours, which tint the blades a sword cuts. Under
the first limit of 256 KiB it was never read back, and the blades flew
up black. Pokemon Scarlet draws the player's photo for the enrollment
form into two 1280x720 RGBA8 targets in rows (3.5 MiB each) and
compresses it to BC1 on the CPU; under a 1 MiB limit the form showed a
black box where the photo goes. Tiled targets over the small size are
still not read back. `VOLAND_ROWS_READBACK=0` turns this off; the "stream
detail" log line counts them ("targets in rows").

### Draws on GPU mirrors (version 14)

A draw's global memory (the storage buffers `wgsl_find_globals` traces)
is normally copied into the pool. Two cases bind the buffers' GPU
mirrors instead (`Wgsl_Program_Desc.global_windows`, "window mode"):

- a pixel program that only stores to memory (every colour channel
  masked, no depth: Tears of the Kingdom builds its light-tile list this
  way). It draws into its masked target with write mask 0 and its STGs
  write the mirror, whose pages then become GPU-owned;
- any vertex or pixel program reading a buffer with GPU-owned pages: the
  guest copy is stale, so it reads the mirror.

A vertex stream over GPU-owned pages is read from the mirror too. The game
may have put something else there since, with no dispatch after to find
out, so the pages a draw reads are compared with guest memory first, once a
submission (`gpu_mirror_refresh`). If it wrote any of the range, all the
range's bytes in that page go up.

Buffer k of the vertex / pixel program is a BUFFER binding at
`WGSL_VS_WINDOW_BINDING_BASE` / `WGSL_PS_WINDOW_BINDING_BASE` + k
(`core/gpu/wgsl.h`), with `GPU_BIND_WRITABLE` in its `bytes` word when the
pixel program writes it (read-write storage; else read-only). Its table
words (`WGSL_DRAW_GLOBALS` / `_PS_GLOBALS` + 4 k) hold the buffer's base,
size and byte offset in the mirror. The executor ends the render pass
before a draw that would read a buffer the pass writes, or the reverse:
one pass is one usage scope. A stores-only draw whose buffers cannot be
mirrored (over `GPU_MIRROR_MAX_BYTES`, or an STG not traced) is shaded on
the CPU, reading stale copies of what the GPU drew.

### Compute and storage buffers (version 6)

Compute dispatches run on the GPU (`raster3d_compute`,
`compute_on_gpu`). SSBU's compute programs skin its characters: what they
write is read back as vertex streams (269 of 276 MB in a fight).

- **Translation.** The program becomes a WGSL compute shader (`@compute
  fn cs`, one invocation per thread, the block as the workgroup;
  `core/gpu/wgsl.c`). Global memory (LDG/STG) is a few windows, looked
  up by address at run time: window k is bound read-write at
  `WGSL_CS_WINDOW_BINDING_BASE + k`, and its {base, size} is in the data at
  `WGSL_CS_WINDOWS + 4 k`. A miss reads 0 and writes nothing, as the
  interpreter does for unmapped memory. BAR.SYNC ends a phase: each
  invocation runs to the barrier or its end, the workgroup meets at
  `workgroupBarrier` in uniform control flow, and a `workgroupUniformLoad`
  count of the waiting invocations decides whether another phase runs.
  Shared memory (LDS/STS) is `var<workgroup>`, of `atomic<u32>` when the
  program has shared atomics (ATOMS, ATOMS.CAS; the 64-bit ones stay on
  the CPU). Warp votes and shuffles need 32-lane subgroups, else the CPU
  runs them. Loads from images (SULD, SUATOM), raw stores (SUST.D),
  bindless textures (TEX.B, ...) and TMML stay on the CPU path (SURED is
  dropped).
- **Images (version 34).** A formatted store (SUST.P) to a block-linear 2D,
  2D array or 3D image of one level goes to a storage texture. A volume's
  slices are render targets as ever (a game may draw, copy or read back
  each) and the texture is the one draws sample the volume through: the
  dispatch stores into that one, then its layers are copied to the slices.
  A program stores a texel's every component or runs on the CPU, as it does
  for an image under 4096 texels (copies would cost more than the program),
  over 256 layers, of a format WebGPU cannot store to, or one the program
  also samples. The decision is each dispatch's. Kirby and the Forgotten
  Land lights its fog in two such programs (80x45x32, RGBA16F): on the CPU
  they took 80% of the drawing thread.
- **Textures.** A program's texture instructions bind as a draw's do:
  their handles come from the texture constant buffer (the static probe),
  one TEXTURE binding per distinct handle at `WGSL_TEXTURE_BINDING_BASE + i`
  with its parameters at `WGSL_DRAW_TEXTURE_PARAMS`, and a SAMPLER
  binding where a hardware sampler applies. Compute has no derivatives,
  so implicit levels of detail take level 0, which is what the reference
  does for compute.
- **Reads outside the windows.** The profiling CPU runs also note global
  reads that land outside every window. A program that makes them stays
  on the CPU, because on the GPU those reads would see zeros. TOTK's
  particle programs read a buffer that no storage descriptor names, and
  their embers turned purple. A program that stores to memory in no window,
  or has a store naming a storage buffer past the sixth, runs there too: on
  the GPU the store would be lost. Only while one of its windows holds a
  dispatch's output does it run on the GPU without that store, because on
  the CPU it would work from an old copy of its input.
- **Windows.** NVN puts each storage buffer's {address, size} at
  c[0][0x310 + 16 k]. They are read from guest memory: the program's copy
  of c[0] ends where its reads end, which is often before a size. A size
  of 0 means up to 1 MiB of the buffer's mapping. A buffer past an unbound
  one is a window if the program is known to use it.
- **Mirrors.** Each window is bound as a GPU buffer mirroring that guest
  memory (`core/gpu/gpu_mirror.{h,c}`), bound once even when several
  windows lie in it. Pages are 4 KiB:
  - CPU-owned pages are hashed at most once per submission, where a window
    uses them, and changed ones are uploaded (BUFFER_WRITE).
  - Pages a dispatch writes become GPU-owned. The first two dispatches of
    a program run on the CPU and record which windows it writes. A run that
    wrote nothing (no particle alive yet) does not count, up to 32 of them,
    unless what the program reads is a dispatch's output, whose old copy it
    saw. A window that a store names (`wgsl_find_store_globals`) counts as
    written though no run got to it.
  - Where the guest copy of a GPU-owned page changes, the guest wrote
    there: those blocks of 256 bytes go up, beside the dispatch's bytes
    (Pokemon Scarlet writes small vertex runs into the pages its particle
    dispatches write), and are the guest's until the next dispatch. If more
    than half of the page changed at once, it was put to another use and
    becomes CPU-owned again. Of what a DMA copy, an inline upload or a
    dispatch on the CPU writes there, exactly the blocks it touches go up,
    changed or not.
  - A mirror is whole aligned chunks of 1 MiB, so small buffers near each
    other share one (at most 32 exist, and one destroyed to make room takes
    its GPU-owned pages with it: a Terastallizing Pokemon has more buffers).
    A window that no mirror holds whole gets a larger mirror over the ones
    it overlaps, up to a size; further ones stay beside it. A program looks
    an address up in the mirrors it has bound, in order, and its stores go
    to the first that holds it: that one owns the page. A mirror that holds
    it too becomes one with the owner at its next window, or if that would
    be larger than 8 MiB, copies the page. Either way the GPU's bytes move
    by BUFFER_COPY (version 32), as guest memory never had them.
- **Draws.** A pulled vertex stream in GPU-owned pages is read from the
  mirror: its descriptor has `WGSL_VSI_RESIDENT` and the byte offset in
  the mirror, and the draw binds the mirror (BUFFER binding) at
  `WGSL_VS_RESIDENT_BINDING`, where the vertex program reads it as `R`.
  Every pulled vertex program declares `R`; the executor binds an empty
  buffer when the draw names none.
- **Executor.** A BUFFER_WRITE to a buffer the unsubmitted commands use
  goes in behind them: the open render pass ends and the bytes are copied
  in from a staging buffer (a full one: the commands are submitted first).
  With `GPU_BUFFER_WRITE_UNREAD` (version 28) it is written at once and the
  pass stays open: no record since the last PRESENT reads the bytes it
  changes. A PRESENT always submits, also one that is dropped. When the ring
  runs dry while a render pass is open, the consumer waits up to 2 ms for
  more records before it submits (a submit there stores the pass's targets
  and loads them again), unless the commands have waited 8 ms already
  (`STREAM_HOLD_MS`, `STREAM_HOLD_MAX_MS`): 11 -> 4-5 submits a frame in
  Pokemon Scarlet's city, and 6% less GPU time. The producer
  knows it for the vertex and index pools (raster3d.c, `vpool_unread`): it
  notes which bytes of each 4 KiB page the frame's draws read, and keeps the
  last uploads (up to 512) to compare; a page a dispatch streamed vertices into always goes in order. Games fill a page of draw data over several
  submissions, so nearly every upload only adds to what was read: in Pokemon
  Scarlet one of about 100 a frame overlaps, and about 60 render passes a
  frame were split for the rest. After an upload that does overlap, the
  page's later ones follow in order too, until the next PRESENT. A COMPUTE record ends the open
  render pass, and its pipeline has an explicit layout: the data with a
  dynamic offset, one storage entry per window, then the textures and
  samplers as a draw's.
- **Stream output (version 30).** A draw's transform feedback is a COMPUTE
  record too: its vertex program in the stream-output form
  (`core/gpu/wgsl.h`, `WGSL_SO_VERTICES`), one invocation a vertex. Two
  bindings: the data (a draw's layout; the global-memory table's words hold
  the vertex count, the first id, and for each buffer its stride and up to
  two places) and the vertex pool, read-write at `WGSL_CS_WINDOW_BINDING_BASE`
  and named `R`: the program pulls its streams from it and stores the
  outputs into it. A buffer has two places when it lies in two of the pool's
  overlapping slots; a store outside a place's words is dropped. The
  constant buffers come from the constant pool, which the executor binds to
  a compute program that declares `P`. Dispatches that follow each other
  share a compute pass, and a bind group while their buffers are the same:
  Pokemon Scarlet sends hundreds a frame.
- **Checks.**
  - `tests/raster3d_test` writes the records of stream-output draws and the
    vertices the interpreter makes of them (`VOLAND_SO_VECTORS=DIR`);
    `tools/stream-out-vectors.mjs` runs the records on WebGPU and compares.
  - `tests/wgsl_compute_test` writes vectors, both synthetic (global
    memory, wide accesses, shared memory across a barrier) and, locally,
    dispatches captured from a title (`VOLAND_COMPUTE_CAPTURE`). A
    capture (VCC2) also holds the textures the program names: each
    handle's header, sampler and guest bytes. The interpreter samples
    them decoded, and the vector carries them as RGBA32 layers for
    WebGPU. Replaying a capture must reproduce the title's result
    exactly before its vector is written.
  - `tools/compute-vectors.mjs` runs the vectors on WebGPU and compares
    every window word with the interpreter's result.
  - `tools/vertex-pull-vectors.mjs` decodes every case from D and from R.
  - Vertex programs from a title: `voland-cli` with `VOLAND_VS_CAPTURE=DIR`
    writes the first CPU-shaded draw of each distinct vertex program
    (its WGSL with unpulled inputs, the constant buffers it reads, and
    per vertex the inputs and the interpreter's position and generic
    outputs). `tools/vertex-vectors.mjs DIR` runs each WGSL body in a
    compute shader and compares (relative 1e-3, absolute 1e-5). Global
    buffers traced to a constant buffer come in the pool, as a draw's do;
    programs that sample textures or read untraced global memory are
    listed as skipped. (TOTK's subtitle program reads global memory and
    jumps through a table (BRX) to bundle starts, which the WGSL treated
    as faults until 2026-11-11; `wgsl_test`'s brx_bundle covers it.)
  - `raster3d_test` profiles a program, runs it on the GPU and pulls a
    draw from its mirror.

## Verification

- `tests/wgsl_test.c` writes differential vectors (the interpreter is the
  oracle); `platform/web/tools/wgsl-vectors.mjs` renders them on WebGPU.
- It also writes `vertex_pull.json`: every attribute format, number type
  and BGRA swap at unaligned offsets, with raster3d's CPU decoder
  (`raster3d_decode_attribute`) as the oracle.
  `platform/web/tools/vertex-pull-vectors.mjs` runs the WGSL decoder in a
  compute shader on WebGPU and compares (259 cases on Metal, the last
  ones instances of one record).
- `voland-cli run X --gpu-stream F` records a stream. `node
  platform/web/tools/replay-gpu-stream.mjs F OUT [--adapter default]`
  replays it through the executor and writes the presented frames.
  Compare them with `voland-cli --dump-frame` from a software run of the
  same slice count: the runs are deterministic.
- `platform/web/tools/validate-wgsl.mjs DIR` compiles a corpus of
  translated programs (`VOLAND_DUMP_WGSL=DIR voland-cli run ...`).

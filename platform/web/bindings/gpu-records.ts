/**
 * Mirror of core/gpu/gpu_stream.h and core/gpu/gpu_records.h: the GPU
 * stream's header, record types and payload layouts (all little-endian
 * u32 unless noted). Keep in step with the C headers (GPU_STREAM_VERSION).
 */

export const GPU_STREAM_MAGIC = 0x55504756;
export const GPU_STREAM_VERSION = 35;
export const GPU_STREAM_HEADER_BYTES = 64;
export const GPU_STREAM_RECORD_HEADER_BYTES = 8;
export const OFF_MAGIC = 0;
export const OFF_VERSION = 4;
export const OFF_RING_BASE = 8;
export const OFF_CAPACITY = 16;
export const OFF_WRITE = 24;
export const OFF_READ = 32;
export const OFF_WRITE_SIGNAL = 40;
export const OFF_READ_SIGNAL = 44;
export const OFF_PRESENTS = 48;
/* Version 20: the last READBACK sequence answered (i32, notified), and the
 * consumer's features (CONSUMER_*), set when it attaches. */
export const OFF_READBACK_SIGNAL = 52;
export const OFF_CONSUMER = 56;
export const CONSUMER_READBACK = 1;
export const CONSUMER_READBACK_LATER = 2; /* version 21 */
/* Device support (gpu_records.h GPU_COMPRESSION_*, GPU_DEVICE_SUBGROUPS):
 * the mask the GPU worker reports and raster3d_set_gpu_compression takes. */
export const COMPRESSION_BC = 1;
export const COMPRESSION_ASTC = 2;
export const DEVICE_SUBGROUPS = 4;
/* gpu_records.h GPU_DEVICE_FLOAT32_FILTERABLE: the device has "float32-filterable". */
export const DEVICE_FLOAT32_FILTERABLE = 8;
/* gpu_records.h GPU_DEVICE_LARGE_BUFFERS: storage bindings and buffers of
 * LARGE_BUFFER_BYTES (a thrashing vertex pool may grow to that size). */
export const DEVICE_LARGE_BUFFERS = 16;
export const LARGE_BUFFER_BYTES = 384 * 1024 * 1024;
/* gpu_records.h GPU_DEVICE_WIDE_VARYINGS: WIDE_VARYINGS_LIMIT inter-stage vectors
 * and vertex attributes, so draws pass up to 27 varyings instead of 14. */
export const DEVICE_WIDE_VARYINGS = 32;
/* gpu_records.h GPU_DEVICE_NORM16: "texture-formats-tier1" (NORM16_FORMATS targets). */
export const DEVICE_NORM16 = 64;
/* gpu_records.h GPU_DEVICE_CLIP_DISTANCES: "clip-distances" (a vertex stage's user clip planes). */
export const DEVICE_CLIP_DISTANCES = 128;
/* gpu_records.h GPU_DEVICE_DUAL_SOURCE: "dual-source-blending" (the src1 blend factors). */
export const DEVICE_DUAL_SOURCE = 256;
/* gpu_records.h GPU_DEVICE_MORE_TEXTURES: MORE_TEXTURES_LIMIT sampled textures a shader stage. */
export const DEVICE_MORE_TEXTURES = 512;
export const MORE_TEXTURES_LIMIT = 32;
export const WIDE_VARYINGS_LIMIT = 28;

export const REC_PAD = 0;
export const REC_TEXTURE_CREATE = 1;
export const REC_TEXTURE_DESTROY = 2;
export const REC_TEXTURE_WRITE = 3;
export const REC_SHADER = 4;
export const REC_CLEAR = 5;
export const REC_DRAW = 6;
export const REC_COPY = 7;
export const REC_PRESENT = 8;
/* Version 6: storage buffers mirroring guest GPU memory, compute dispatches. */
export const REC_BUFFER_CREATE = 9;
export const REC_BUFFER_DESTROY = 10;
export const REC_BUFFER_WRITE = 11;
export const REC_COMPUTE = 12;
/* Version 8: one mip level as it is (block-compressed textures). */
export const REC_TEXTURE_WRITE_LEVEL = 13;
/* Version 9: draws' constant buffers and global memory, appended to one pool
 * (core/gpu/gpu_records.h Gpu_Rec_Pool_Write: offset, bytes, flags, reserved). */
export const REC_POOL_WRITE = 14;
export const POOL_WRITE_BYTES = 16;
export const POOL_BYTES = 16 * 1024 * 1024;
export const POOL_WRAP = 1; /* restarts at 0: submit what reads the old contents first */
/* Version 11: a render target re-described over the same bytes takes the
 * old one's texels bit for bit (u32 source id, u32 destination id). */
export const REC_TEXTURE_REINTERPRET = 15;
/* Version 17: a point the consumer does nothing at (u32 GPU_MARK_*); a
 * browser recording starts at MARK_RECORDING (gpu.worker.ts). */
export const REC_MARK = 16;
export const MARK_RECORDING = 1;
/* Version 20: a render target's texels into linear memory, for a copy the
 * guest reads on the CPU; the producer waits for the answer. Payload:
 * u32 id, width, height, bytes per pixel; u64 dest; i32 sequence. The
 * texels (rows, no padding) go to dest + READBACK_PIXELS, a READBACK_*
 * status to dest, then the header's readback signal = sequence. */
export const REC_READBACK = 17;
/* Version 32: bytes of one buffer into another, in stream order
 * (core/gpu/gpu_records.h Gpu_Rec_Buffer_Copy). */
export const REC_BUFFER_COPY = 18;
export const READBACK_PIXELS = 8;
export const READBACK_OK = 1;
export const READBACK_FAILED = 2;
/* Version 21, the last word of the payload: the producer does not wait.
 * The texels are copied where the record stands and land once mapped; the
 * sequence goes to dest + READBACK_SEQUENCE, the status to dest last, and
 * the header's signal stays as it is. */
export const READBACK_LATER = 1;
export const READBACK_SEQUENCE = 4;

/* GPU_FMT_* by index. */
export const FORMATS: readonly (GPUTextureFormat | null)[] = [
  null,
  "rgba8unorm",
  "rgba8unorm-srgb",
  "bgra8unorm",
  "rgba16float",
  "rgba32float",
  "r8unorm",
  "rg8unorm",
  "r16float",
  "rg16float",
  "r32float",
  "rg32float",
  "rg11b10ufloat",
  "rgb10a2unorm",
  "r32uint",
  "rg32uint",
  "rgba32uint",
  "rgba16uint",
  "rgba8uint",
  "depth16unorm",
  "depth24plus-stencil8",
  "depth32float",
  "depth32float-stencil8",
  "bgra8unorm-srgb",
  "stencil8",
  "rgba16sint",
  "rgba32sint",
  "r32sint",
  /* Version 8: block-compressed, uploaded as they are. */
  "bc1-rgba-unorm",
  "bc1-rgba-unorm-srgb",
  "bc2-rgba-unorm",
  "bc2-rgba-unorm-srgb",
  "bc3-rgba-unorm",
  "bc3-rgba-unorm-srgb",
  "bc4-r-unorm",
  "bc4-r-snorm",
  "bc5-rg-unorm",
  "bc5-rg-snorm",
  "bc6h-rgb-ufloat",
  "bc6h-rgb-float",
  "bc7-rgba-unorm",
  "bc7-rgba-unorm-srgb",
  "astc-4x4-unorm",
  "astc-4x4-unorm-srgb",
  "astc-5x4-unorm",
  "astc-5x4-unorm-srgb",
  "astc-5x5-unorm",
  "astc-5x5-unorm-srgb",
  "astc-6x5-unorm",
  "astc-6x5-unorm-srgb",
  "astc-6x6-unorm",
  "astc-6x6-unorm-srgb",
  "astc-8x5-unorm",
  "astc-8x5-unorm-srgb",
  "astc-8x6-unorm",
  "astc-8x6-unorm-srgb",
  "astc-8x8-unorm",
  "astc-8x8-unorm-srgb",
  "astc-10x5-unorm",
  "astc-10x5-unorm-srgb",
  "astc-10x6-unorm",
  "astc-10x6-unorm-srgb",
  "astc-10x8-unorm",
  "astc-10x8-unorm-srgb",
  "astc-10x10-unorm",
  "astc-10x10-unorm-srgb",
  "astc-12x10-unorm",
  "astc-12x10-unorm-srgb",
  "astc-12x12-unorm",
  "astc-12x12-unorm-srgb",
  "rgba16unorm", /* version 21; only with DEVICE_NORM16 */
  "r16unorm", /* version 22; likewise */
  "rg16unorm", /* version 33; likewise, and the three after it */
  "r16snorm",
  "rg16snorm",
  "rgba16snorm",
];

/** The 16-bit normalized formats: they need "texture-formats-tier1" and never filter in the sampler. */
export const NORM16_FORMATS: ReadonlySet<GPUTextureFormat> = new Set<GPUTextureFormat>([
  "r16unorm", "rg16unorm", "rgba16unorm", "r16snorm", "rg16snorm", "rgba16snorm",
]);

/** Block-compressed formats (uploaded by level, never rendered to). */
export function isCompressedFormat(f: GPUTextureFormat): boolean {
  return f.startsWith("bc") || f.startsWith("astc");
}

export const BLEND_FACTORS: readonly GPUBlendFactor[] = [
  "zero", "one", "src", "one-minus-src", "src-alpha", "one-minus-src-alpha", "dst", "one-minus-dst", "dst-alpha",
  "one-minus-dst-alpha", "src-alpha-saturated", "constant", "one-minus-constant",
  /* version 25; only with DEVICE_DUAL_SOURCE (TypeScript's DOM types do not name them yet) */
  "src1" as GPUBlendFactor, "one-minus-src1" as GPUBlendFactor, "src1-alpha" as GPUBlendFactor,
  "one-minus-src1-alpha" as GPUBlendFactor,
];
export const BLEND_OPS: readonly GPUBlendOperation[] = ["add", "subtract", "reverse-subtract", "min", "max"];
export const COMPARES: readonly GPUCompareFunction[] = [
  "never", "less", "equal", "less-equal", "greater", "not-equal", "greater-equal", "always",
];
export const STENCIL_OPS: readonly GPUStencilOperation[] = [
  "keep", "zero", "replace", "invert", "increment-clamp", "decrement-clamp", "increment-wrap", "decrement-wrap",
];

export const USAGE_SAMPLED = 1;
export const USAGE_RENDER = 2;
export const CLEAR_COLOR = 1;
export const CLEAR_DEPTH = 2;
export const CLEAR_STENCIL = 4;
export const BIND_DATA = 1;
export const BIND_TEXTURE = 2;
export const BIND_SAMPLER = 3;
export const BIND_BUFFER = 4; /* read-write storage buffer: texture_id = a BUFFER_CREATE id (version 6) */
/* core/gpu/wgsl.h WGSL_VS_RESIDENT_BINDING: a pulled vertex program's
 * second source R, a GPU mirror (or an empty buffer when none is bound). */
export const VS_RESIDENT_BINDING = 39;
/* core/gpu/wgsl.h WGSL_POOL_BINDING: the pool P every draw binds (version 9). */
export const POOL_BINDING = 40;
/* core/gpu/wgsl.h WGSL_VS_ / WGSL_PS_WINDOW_BINDING_BASE (version 14): a
 * draw's global memory as GPU mirrors, buffer k at the base + k. */
export const VS_WINDOW_BINDING_BASE = 41;
export const PS_WINDOW_BINDING_BASE = 45;
export const MAX_WINDOW_BINDINGS = 4;
export const BIND_FILTERED = 1;
/* A TEXTURE binding of a depth-stencil texture's stencil (version 23):
 * a stencil-only view, sampled as uint. */
export const BIND_STENCIL = 2;
/* A TEXTURE binding sampled as a cube map (version 26; with BIND_FILTERED):
 * a "cube" view of its first CUBE_FACES layers, or with BIND_CUBE_ARRAY a
 * "cube-array" view of its whole cube maps. */
export const BIND_CUBE = 4;
export const BIND_CUBE_ARRAY = 8;
/* A TEXTURE binding read the other way about sRGB than its 8-bit texture's
 * format (version 29): through a view of the sibling format. */
export const BIND_OTHER_GAMMA = 16;
/* An image the pixel program stores to (version 27): texture_id its
 * r32uint texture, bytes its bytes per row. */
export const BIND_IMAGE = 5;
/* An image a compute program stores to (version 34): `texture_id` a colour
 * texture bound write-only as a storage texture of its layers; `bytes` of
 * texture ids follow, layer k's texture for each layer (none: the texture is
 * the image itself), which take the layers' texels after the dispatch. */
export const BIND_STORE = 6;
/* core/gpu/wgsl.h WGSL_PS_IMAGE_BINDING. */
export const PS_IMAGE_BINDING = 49;
/* core/gpu/wgsl.h WGSL_BASE_TEXTURES: textures that may have a sampler, bound at 1 + BASE_TEXTURES + i. */
export const BASE_TEXTURES = 16;
/* core/gpu/wgsl.h WGSL_MORE_TEXTURES_BINDING_BASE: texture BASE_TEXTURES and those after it. */
export const MORE_TEXTURES_BINDING_BASE = 54;
/** core/gpu/wgsl.h WGSL_TEXTURE_BINDING: where texture `i` of a draw or dispatch binds. */
export function textureBinding(i: number): number {
  return i < BASE_TEXTURES ? 1 + i : MORE_TEXTURES_BINDING_BASE + i - BASE_TEXTURES;
}
export const CUBE_FACES = 6;
/* A BUFFER binding's bytes word: the shader writes it (read-write storage). */
export const BIND_WRITABLE = 1;
export const SAMPLER_LINEAR = 1;
export const SAMPLER_MIN_LINEAR = 1 << 7;
export const SAMPLER_MIP_LINEAR = 1 << 8;
export const SAMPLER_WRAPS: readonly GPUAddressMode[] = ["repeat", "mirror-repeat", "clamp-to-edge"];
export const PRESENT_FLIP_X = 1;
export const PRESENT_FLIP_Y = 2;
export const MAX_TARGETS = 8;
export const VERTEX_HEADER_BYTES = 16;

/* Byte sizes of the fixed parts. */
export const TEXTURE_CREATE_BYTES = 32; /* version 1: 24 (no levels) */
export const TEXTURE_WRITE_BYTES = 32;
export const CLEAR_BYTES = 60;
export const TARGET_BYTES = 36;
export const STENCIL_FACE_BYTES = 16;
/* Version 3 adds the GPU vertex stage's four words (vs shader, inputs, cull, front face);
 * version 4 the index count and a flags word (version 5: DRAW_VERTEX_PULL). */
export const DRAW_BYTES = 4 + 4 + TARGET_BYTES * MAX_TARGETS + 16 + 4 + STENCIL_FACE_BYTES * 2 + 12 + 16 + 16 + 16 + 16 + 8 + 24;
/** Where a draw record names its shaders, for a reader that wants no more of it. */
export const DRAW_SHADER_AT = 0;
export const DRAW_VS_SHADER_AT = 4 + 4 + TARGET_BYTES * MAX_TARGETS + 16 + 4 + STENCIL_FACE_BYTES * 2 + 12 + 16 + 16 + 16;
/* Draw flags: no vertices; the indices are guest vertex ids and the vertex
 * stage decodes its inputs from the data binding (core/gpu/gpu_records.h). */
export const DRAW_VERTEX_PULL = 1;
/* Version 13: depth clamped at the near and far planes, not clipped (unclippedDepth). */
export const DRAW_UNCLIPPED_DEPTH = 2;
/* Version 15: the indices are one-pixel points (a point list), not triangles. */
export const DRAW_POINTS = 4;
/* Version 16: the indices are read from a buffer (Draw.indexBuffer), u16 with DRAW_INDEX16. */
export const DRAW_POOLED_INDICES = 8;
export const DRAW_INDEX16 = 16;
/* Version 19: with DRAW_POOLED_INDICES, the indices are a triangle strip,
 * restarted at the index format's all-ones value (stripIndexFormat). */
export const DRAW_STRIP = 32;
/** Bits 16-31 of a draw's flags: the instances it makes, less one (version 24). */
export const DRAW_INSTANCES_SHIFT = 16;
export const CULL_NONE = 0;
export const CULL_FRONT = 1;
export const CULL_BACK = 2;
export const FRONT_CCW = 0;
export const BINDING_BYTES = 16;
export const COPY_BYTES = 44;
/** A copy's conversion (GPU_COPY_*, version 31). */
export const COPY_AS_IT_IS = 0;
export const COPY_TO_LINEAR = 1;
export const COPY_TO_SRGB = 2;
export const PRESENT_BYTES = 24;
export const COMPUTE_BYTES = 20; /* shader id, grid x/y/z, binding count */
export const BUFFER_WRITE_BYTES = 16; /* id, offset, bytes, flags */
export const BUFFER_WRITE_UNREAD = 1; /* GPU_BUFFER_WRITE_UNREAD (version 28) */

export interface Compute {
  readonly shaderId: number;
  readonly grid: readonly [number, number, number];
  readonly bindingCount: number;
}

export function parseCompute(v: DataView): Compute {
  return {
    shaderId: v.getUint32(0, true),
    grid: [v.getUint32(4, true), v.getUint32(8, true), v.getUint32(12, true)],
    bindingCount: v.getUint32(16, true),
  };
}

export interface TextureCreate {
  readonly id: number;
  readonly format: number;
  readonly width: number;
  readonly height: number;
  readonly layers: number;
  readonly usage: number;
  readonly levels: number;
}

export interface TextureWrite {
  readonly id: number;
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly layer: number;
  readonly bytesPerRow: number;
  readonly dataBytes: number;
}

export interface Clear {
  readonly colorId: number;
  readonly colorMask: number;
  readonly color: readonly number[]; /* raw u32 */
  readonly depthId: number;
  readonly flags: number;
  readonly depth: number;            /* f32 */
  readonly stencil: number;
  readonly stencilMask: number;
  readonly rect: readonly number[];
}

export interface Target {
  readonly id: number;
  readonly writeMask: number;
  readonly blend: boolean;
  readonly colorOp: number;
  readonly colorSrc: number;
  readonly colorDst: number;
  readonly alphaOp: number;
  readonly alphaSrc: number;
  readonly alphaDst: number;
}

export interface StencilFace {
  readonly fail: number;
  readonly depthFail: number;
  readonly pass: number;
  readonly compare: number;
}

export interface Draw {
  readonly shaderId: number;
  readonly targets: readonly Target[];
  readonly depthId: number;
  readonly depthTest: boolean;
  readonly depthWrite: boolean;
  readonly depthCompare: number;
  readonly stencil: boolean;
  readonly stencilFront: StencilFace;
  readonly stencilBack: StencilFace;
  readonly stencilReadMask: number;
  readonly stencilWriteMask: number;
  readonly stencilRef: number;
  readonly blendConstant: readonly number[];
  readonly scissor: readonly number[];
  readonly varyingCount: number;
  readonly flatMask: number;
  readonly bindingCount: number;
  readonly vertexCount: number;
  /** 0: vertices arrive transformed. Else the vertex stage's shader; each
   * vertex is (1 + vertexInputCount) x vec4<u32> (ids, then inputs). */
  readonly vsShaderId: number;
  readonly vertexInputCount: number;
  readonly cullMode: number;
  readonly frontFace: number;
  /** With a vertex stage: indexCount u32 indices into the vertexCount
   * distinct vertices follow them (0: the vertices are the triangle list). */
  readonly indexCount: number;
  /** DRAW_VERTEX_PULL, DRAW_UNCLIPPED_DEPTH, DRAW_POINTS. */
  readonly flags: number;
  /** Version 24: the instances drawn (bits 16-31 of flags, plus one). */
  readonly instances: number;
  /** Version 10: polygon offset (all 0: none) - constant in depth units, slope factor, clamp. */
  readonly depthBias: number;
  readonly depthBiasSlope: number;
  readonly depthBiasClamp: number;
  /** Version 16: with DRAW_POOLED_INDICES the indices are in buffer indexBuffer at
   * byte indexOffset (u32, or u16 with DRAW_INDEX16), each plus baseVertex. */
  readonly indexBuffer: number;
  readonly indexOffset: number;
  readonly baseVertex: number;
}

export interface Copy {
  readonly srcId: number;
  readonly dstId: number;
  readonly srcRect: readonly number[];
  readonly dstRect: readonly number[];
  readonly filter: number;
  /** Version 7: the destination's array layer (a 3D texture's slice). */
  readonly dstLayer: number;
  /** Version 12: the destination's mip level (a cube map's). */
  readonly dstLevel: number;
  /** Version 31: COPY_AS_IT_IS, COPY_TO_LINEAR or COPY_TO_SRGB. */
  readonly convert: number;
}

export interface Present {
  readonly id: number;
  readonly rect: readonly number[];
  readonly flags: number;
}

const u32 = (v: DataView, at: number): number => v.getUint32(at, true);
const i32 = (v: DataView, at: number): number => v.getInt32(at, true);
const u32s = (v: DataView, at: number, n: number): number[] => Array.from({ length: n }, (_, i) => u32(v, at + 4 * i));
const i32s = (v: DataView, at: number, n: number): number[] => Array.from({ length: n }, (_, i) => i32(v, at + 4 * i));

export function parseTextureCreate(v: DataView): TextureCreate {
  return {
    id: u32(v, 0), format: u32(v, 4), width: u32(v, 8), height: u32(v, 12), layers: u32(v, 16), usage: u32(v, 20),
    levels: v.byteLength >= 28 ? Math.max(1, u32(v, 24)) : 1,
  };
}

export interface TextureWriteLevel {
  readonly id: number;
  readonly level: number;
  readonly layer: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly bytesPerRow: number;
  readonly dataBytes: number;
}

export const TEXTURE_WRITE_LEVEL_BYTES = 32;

export function parseTextureWriteLevel(v: DataView): TextureWriteLevel {
  return {
    id: u32(v, 0), level: u32(v, 4), layer: u32(v, 8), y: u32(v, 12), width: u32(v, 16), height: u32(v, 20),
    bytesPerRow: u32(v, 24), dataBytes: u32(v, 28),
  };
}

export function parseTextureWrite(v: DataView): TextureWrite {
  return {
    id: u32(v, 0), x: u32(v, 4), y: u32(v, 8), width: u32(v, 12), height: u32(v, 16), layer: u32(v, 20),
    bytesPerRow: u32(v, 24), dataBytes: u32(v, 28),
  };
}

export function parseClear(v: DataView): Clear {
  return {
    colorId: u32(v, 0), colorMask: u32(v, 4), color: u32s(v, 8, 4), depthId: u32(v, 24), flags: u32(v, 28),
    depth: v.getFloat32(32, true), stencil: u32(v, 36), stencilMask: u32(v, 40), rect: i32s(v, 44, 4),
  };
}

function parseStencilFace(v: DataView, at: number): StencilFace {
  return { fail: u32(v, at), depthFail: u32(v, at + 4), pass: u32(v, at + 8), compare: u32(v, at + 12) };
}

export function parseDraw(v: DataView): Draw {
  const targetCount = Math.min(u32(v, 4), MAX_TARGETS);
  const targets: Target[] = [];
  for (let i = 0; i < targetCount; i++) {
    const at = 8 + TARGET_BYTES * i;
    targets.push({
      id: u32(v, at), writeMask: u32(v, at + 4), blend: u32(v, at + 8) !== 0, colorOp: u32(v, at + 12),
      colorSrc: u32(v, at + 16), colorDst: u32(v, at + 20), alphaOp: u32(v, at + 24), alphaSrc: u32(v, at + 28),
      alphaDst: u32(v, at + 32),
    });
  }
  let at = 8 + TARGET_BYTES * MAX_TARGETS;
  const depthId = u32(v, at);
  const depthTest = u32(v, at + 4) !== 0;
  const depthWrite = u32(v, at + 8) !== 0;
  const depthCompare = u32(v, at + 12);
  const stencil = u32(v, at + 16) !== 0;
  at += 20;
  const stencilFront = parseStencilFace(v, at);
  const stencilBack = parseStencilFace(v, at + STENCIL_FACE_BYTES);
  at += 2 * STENCIL_FACE_BYTES;
  return {
    shaderId: u32(v, 0), targets, depthId, depthTest, depthWrite, depthCompare, stencil, stencilFront, stencilBack,
    stencilReadMask: u32(v, at), stencilWriteMask: u32(v, at + 4), stencilRef: u32(v, at + 8),
    blendConstant: [v.getFloat32(at + 12, true), v.getFloat32(at + 16, true), v.getFloat32(at + 20, true), v.getFloat32(at + 24, true)],
    scissor: i32s(v, at + 28, 4), varyingCount: u32(v, at + 44), flatMask: u32(v, at + 48),
    bindingCount: u32(v, at + 52), vertexCount: u32(v, at + 56),
    vsShaderId: u32(v, at + 60), vertexInputCount: u32(v, at + 64), cullMode: u32(v, at + 68), frontFace: u32(v, at + 72),
    indexCount: u32(v, at + 76), flags: u32(v, at + 80), instances: (u32(v, at + 80) >>> DRAW_INSTANCES_SHIFT) + 1,
    depthBias: v.getInt32(at + 84, true), depthBiasSlope: v.getFloat32(at + 88, true),
    depthBiasClamp: v.getFloat32(at + 92, true),
    indexBuffer: u32(v, at + 96), indexOffset: u32(v, at + 100), baseVertex: v.getInt32(at + 104, true),
  };
}

type Mutable<T> = { -readonly [K in keyof T]: T[K] };

/** A Draw the executor parses every draw record into (parseDrawInto): one
 * object, its arrays and targets reused - a fresh Draw per record was a
 * quarter of the GPU worker's allocations (Super Mario Odyssey: ~110k
 * draws a second). Its contents last until the next record. */
export interface DrawScratch {
  readonly draw: Mutable<Draw>;
  readonly targetPool: Mutable<Target>[];
  /** targetsByCount[n]: the first n of targetPool, so a draw's target list
   * is never resized (an array cut to fewer elements gives back its store). */
  readonly targetsByCount: (readonly Target[])[];
}

function emptyTarget(): Mutable<Target> {
  return { id: 0, writeMask: 0, blend: false, colorOp: 0, colorSrc: 0, colorDst: 0, alphaOp: 0, alphaSrc: 0, alphaDst: 0 };
}

export function createDrawScratch(): DrawScratch {
  const targetPool = Array.from({ length: MAX_TARGETS }, emptyTarget);
  const targetsByCount = Array.from({ length: MAX_TARGETS + 1 }, (_, n) => targetPool.slice(0, n));
  const face = (): Mutable<StencilFace> => ({ fail: 0, depthFail: 0, pass: 0, compare: 0 });
  const draw: Mutable<Draw> = {
    shaderId: 0, targets: targetsByCount[0] ?? [], depthId: 0, depthTest: false, depthWrite: false, depthCompare: 0,
    stencil: false, stencilFront: face(), stencilBack: face(), stencilReadMask: 0, stencilWriteMask: 0, stencilRef: 0,
    blendConstant: [0, 0, 0, 0], scissor: [0, 0, 0, 0], varyingCount: 0, flatMask: 0, bindingCount: 0, vertexCount: 0,
    vsShaderId: 0, vertexInputCount: 0, cullMode: 0, frontFace: 0, indexCount: 0, flags: 0, instances: 1, depthBias: 0,
    depthBiasSlope: 0, depthBiasClamp: 0, indexBuffer: 0, indexOffset: 0, baseVertex: 0,
  };
  return { draw, targetPool, targetsByCount };
}

function readStencilFace(v: DataView, at: number, out: Mutable<StencilFace>): void {
  out.fail = u32(v, at);
  out.depthFail = u32(v, at + 4);
  out.pass = u32(v, at + 8);
  out.compare = u32(v, at + 12);
}

/** parseDraw into `scratch` (the executor's own, not an argument it shares). */
export function parseDrawInto(v: DataView, scratch: DrawScratch): Draw {
  const d = scratch.draw;
  const targetCount = Math.min(u32(v, 4), MAX_TARGETS);
  for (let i = 0; i < targetCount; i++) {
    const at = 8 + TARGET_BYTES * i;
    const t = scratch.targetPool[i] as Mutable<Target>;
    t.id = u32(v, at);
    t.writeMask = u32(v, at + 4);
    t.blend = u32(v, at + 8) !== 0;
    t.colorOp = u32(v, at + 12);
    t.colorSrc = u32(v, at + 16);
    t.colorDst = u32(v, at + 20);
    t.alphaOp = u32(v, at + 24);
    t.alphaSrc = u32(v, at + 28);
    t.alphaDst = u32(v, at + 32);
  }
  d.targets = scratch.targetsByCount[targetCount] ?? [];
  let at = 8 + TARGET_BYTES * MAX_TARGETS;
  d.shaderId = u32(v, 0);
  d.depthId = u32(v, at);
  d.depthTest = u32(v, at + 4) !== 0;
  d.depthWrite = u32(v, at + 8) !== 0;
  d.depthCompare = u32(v, at + 12);
  d.stencil = u32(v, at + 16) !== 0;
  at += 20;
  readStencilFace(v, at, d.stencilFront as Mutable<StencilFace>);
  readStencilFace(v, at + STENCIL_FACE_BYTES, d.stencilBack as Mutable<StencilFace>);
  at += 2 * STENCIL_FACE_BYTES;
  d.stencilReadMask = u32(v, at);
  d.stencilWriteMask = u32(v, at + 4);
  d.stencilRef = u32(v, at + 8);
  const blend = d.blendConstant as number[], scissor = d.scissor as number[];
  for (let i = 0; i < 4; i++) {
    blend[i] = v.getFloat32(at + 12 + 4 * i, true);
    scissor[i] = v.getInt32(at + 28 + 4 * i, true);
  }
  d.varyingCount = u32(v, at + 44);
  d.flatMask = u32(v, at + 48);
  d.bindingCount = u32(v, at + 52);
  d.vertexCount = u32(v, at + 56);
  d.vsShaderId = u32(v, at + 60);
  d.vertexInputCount = u32(v, at + 64);
  d.cullMode = u32(v, at + 68);
  d.frontFace = u32(v, at + 72);
  d.indexCount = u32(v, at + 76);
  d.flags = u32(v, at + 80);
  d.instances = (d.flags >>> DRAW_INSTANCES_SHIFT) + 1;
  d.depthBias = v.getInt32(at + 84, true);
  d.depthBiasSlope = v.getFloat32(at + 88, true);
  d.depthBiasClamp = v.getFloat32(at + 92, true);
  d.indexBuffer = u32(v, at + 96);
  d.indexOffset = u32(v, at + 100);
  d.baseVertex = v.getInt32(at + 104, true);
  return d;
}

export function parseCopy(v: DataView): Copy {
  return {
    srcId: u32(v, 0), dstId: u32(v, 4), srcRect: i32s(v, 8, 4), dstRect: i32s(v, 24, 4), filter: u32(v, 40),
    dstLayer: v.byteLength >= 48 ? u32(v, 44) : 0, dstLevel: v.byteLength >= 52 ? u32(v, 48) : 0,
    convert: v.byteLength >= 56 ? u32(v, 52) : COPY_AS_IT_IS,
  };
}

export interface BufferCopy {
  readonly source: number;
  readonly destination: number;
  readonly sourceOffset: number;
  readonly destinationOffset: number;
  readonly bytes: number;
}

export function parseBufferCopy(v: DataView): BufferCopy {
  return {
    source: v.getUint32(0, true), destination: v.getUint32(4, true),
    sourceOffset: v.getUint32(8, true), destinationOffset: v.getUint32(12, true), bytes: v.getUint32(16, true),
  };
}

export function parsePresent(v: DataView): Present {
  return { id: u32(v, 0), rect: i32s(v, 4, 4), flags: u32(v, 20) };
}

/** Texture-to-buffer copies start each row at a multiple of this. */
export const COPY_ROW_ALIGN = 256;
/** The largest target read back without the producer waiting: the core's
 * four 4 MiB slots (ROWS_TARGET_BYTES; 1920x1080 at 8 bytes a texel fits
 * them), and what padding its rows for the copy adds. */
export const LATER_MAX_BYTES = 20 * 1024 * 1024;

/** The bytes a texture-to-buffer copy of such a target takes. */
export function readbackBufferBytes(width: number, height: number, bytesPerPixel: number): number {
  return Math.ceil((width * bytesPerPixel) / COPY_ROW_ALIGN) * COPY_ROW_ALIGN * height;
}

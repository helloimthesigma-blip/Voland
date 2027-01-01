/**
 * Executes the GPU stream's records (bindings/gpu-records.ts, produced by
 * core/gpu/raster3d.c's GPU mode) on a WebGPU device. Shared by the GPU
 * worker (records from the shared-memory ring, presents to the canvas) and
 * tools/replay-gpu-stream.mjs (records from a file voland-cli wrote).
 *
 * Batching: draws accumulate in one command encoder; consecutive draws to
 * the same attachments share a render pass. Per-draw data (constants +
 * constant buffers) and vertices go to CPU staging arrays and reach their
 * GPU buffers with writeBuffer just before the encoder is submitted - the
 * queue orders that write after every earlier submission. The buffers
 * rotate (BUFFER_SETS) so that write does not stall on in-flight work.
 * Anything that must happen on the queue timeline
 * between draws (texture uploads) flushes the batch first.
 *
 * Full-surface clears are deferred: the next pass that attaches the
 * surface clears it as its load operation (one pass instead of two or
 * three per frame); any other use first performs the clear in a pass of
 * its own. Copies between equal formats and sizes are texture copies.
 *
 * Mipmapped textures (TEXTURE_CREATE levels > 1) receive level 0 only;
 * the rest of the chain is rebuilt from it (2x2 box filter, render passes
 * in the encoder) before the next draw samples a texture written since.
 */

import type { GpuReadbackSurface } from "@bindings/protocol";
import type { PassTimer } from "./gpu-pass-timer";
import { type CacheContents, type PipelineSpec, type ShaderCacheStore, roundBiasSlope, specKey, wgslHash } from "./shader-cache";
import { attachmentPlan } from "./attachment-sizes";
import { FreeBuffers } from "./free-buffers";
import { lruVictims } from "./pipeline-lru";
import { SKIP_HISTORY_MASK, skipAllowed } from "./skip-building";
import { FILTER_KEYS, type Filter, filterOf, gammaSteps, hwFiltered, siblingFormat, textureLayout } from "./texture-binding";
import { buildsMips, textureLevels } from "./texture-levels";
import {
  BIND_DATA,
  BIND_OTHER_GAMMA,
  BIND_STENCIL,
  BIND_BUFFER,
  BIND_IMAGE,
  BIND_STORE,
  BIND_WRITABLE,
  PS_IMAGE_BINDING,
  PS_WINDOW_BINDING_BASE,
  VS_RESIDENT_BINDING,
  POOL_BINDING,
  POOL_BYTES,
  POOL_WRAP,
  POOL_WRITE_BYTES,
  REC_POOL_WRITE,
  REC_TEXTURE_REINTERPRET,
  REC_MARK,
  REC_READBACK,
  BIND_SAMPLER,
  BIND_TEXTURE,
  BUFFER_WRITE_BYTES,
  BUFFER_WRITE_UNREAD,
  COMPUTE_BYTES,
  parseBufferCopy,
  parseCompute,
  REC_BUFFER_CREATE,
  REC_BUFFER_COPY,
  REC_BUFFER_DESTROY,
  REC_BUFFER_WRITE,
  REC_COMPUTE,
  BINDING_BYTES,
  BLEND_FACTORS,
  BLEND_OPS,
  NORM16_FORMATS,
  CLEAR_COLOR,
  CLEAR_DEPTH,
  CLEAR_STENCIL,
  COMPARES,
  type BufferCopy,
  type Clear,
  type Copy,
  CUBE_FACES,
  CULL_FRONT,
  CULL_NONE,
  DRAW_POINTS,
  DRAW_POOLED_INDICES,
  DRAW_STRIP,
  DRAW_INDEX16,
  DRAW_UNCLIPPED_DEPTH,
  DRAW_VERTEX_PULL,
  DRAW_BYTES,
  DRAW_SHADER_AT,
  DRAW_VS_SHADER_AT,
  FRONT_CCW,
  type Draw,
  type StencilFace,
  type Target,
  FORMATS,
  PRESENT_FLIP_X,
  PRESENT_FLIP_Y,
  type Present,
  REC_CLEAR,
  COPY_AS_IT_IS,
  REC_COPY,
  REC_DRAW,
  REC_PRESENT,
  REC_SHADER,
  REC_TEXTURE_CREATE,
  REC_TEXTURE_DESTROY,
  REC_TEXTURE_WRITE,
  REC_TEXTURE_WRITE_LEVEL,
  SAMPLER_LINEAR,
  SAMPLER_MIN_LINEAR,
  SAMPLER_MIP_LINEAR,
  SAMPLER_WRAPS,
  STENCIL_OPS,
  TEXTURE_WRITE_BYTES,
  TEXTURE_WRITE_LEVEL_BYTES,
  USAGE_RENDER,
  isCompressedFormat,
  VERTEX_HEADER_BYTES,
  parseClear,
  parseCopy,
  parseDrawInto,
  createDrawScratch,
  parsePresent,
  parseTextureCreate,
  parseTextureWrite,
  parseTextureWriteLevel,
  BASE_TEXTURES,
  textureBinding,
  COPY_ROW_ALIGN,
  LATER_MAX_BYTES,
  readbackBufferBytes,
} from "@bindings/gpu-records";

const VERTEX_BUFFER_BYTES = 16 * 1024 * 1024;
const DATA_BUFFER_BYTES = 16 * 1024 * 1024;
/* Batches rotate through this many buffer pairs, so writing the next
 * batch's data never waits for the GPU to finish reading the last one. */
const BUFFER_SETS = 3;
const DATA_ALIGN = 256;
/* Draw data binds through a dynamic offset into a window of this size
 * (the most a draw carries: constants + 18 constant buffers of 64 KB), so
 * one bind group serves every draw with the same textures and samplers. */
const DATA_WINDOW_BYTES = 2 * 1024 * 1024;
/** Room for buffer writes that land under pending commands (bufferWrite):
 * past it, the batch is submitted first. */
const WRITE_STAGING_BYTES = 4 * 1024 * 1024;
/** Pool chunks arrive back to back, a few hundred bytes each: they gather
 * here and go up in one write per run (a write is a trip to the GPU
 * process). A chunk larger than this goes up on its own. */
const POOL_GATHER_BYTES = 1024 * 1024;
const BIND_GROUP_CACHE_LIMIT = 4096;
/** Cached pipelines asked for at once while a title starts (usePersistentCache). */
const PREWARM_BATCH = 8;
/** The prewarm stops when a window this long built fewer than
 * PREWARM_MIN_RATE pipelines a second (usePersistentCache): the GPU
 * process is compiling them, not finding them in the system's cache. On
 * the M1, Tears of the Kingdom's 799 went at ~75 a second warm and ~4
 * cold. Judging single batches instead gave up on warm caches: the
 * game's own frames share the queue each batch waits on. A window, not
 * the average since the start, so a cold stretch after warm ones stops
 * it within seconds. */
const PREWARM_WINDOW_MS = 2000;
const PREWARM_MIN_RATE = 20;
/** Presents logged after a debug target dump (which ones the screen shows). */
const TRACE_PRESENTS = 6;
const TRACE_FRAME_PRESENTS = 2; /* a target dump traces draws to the second present: one whole frame */
const HISTORY_BITS = 32;
/** At most this many cached pipelines are prewarmed (the newest): under
 * PIPELINE_LIMIT, and far from the ~1,900 live pipelines that took
 * Chrome's GPU process down. 512 left a hundred of Mario Kart's 611 to
 * stall the race that first drew each (2026-11-23). */
const PREWARM_MAX = 1000;
/** Live render pipelines kept (least recently used go first). */
const PIPELINE_LIMIT = 1200;
/** How much of a refused pipeline's error the log keeps (Metal's compiler output follows its first line). */
const REFUSAL_MESSAGE_CHARS = 32768;
/** Shader modules kept alive (least recently used go first). Chrome's GPU
 * process holds ~115 bytes per byte of WGSL for each live module (TOTK's
 * 1085 Lookout Landing shaders: 6.3 GB), and frees it once the module is
 * dropped - pipelines built from it do not need it. Every shader's text
 * stays, so a module is made again for a new pipeline of an old shader. */
const LIVE_MODULE_LIMIT = 64;
/* Diagnostics (?shadersalt=N): each pixel shader opens with a branch on
 * the draw's flags word (core/gpu/wgsl.h WGSL_DRAW_FLAGS: a few low bits)
 * that is never taken, so the GPU's compiler has seen none of them. */
const SALT_WORD = 1;
const SALT_BASE = 0x5a000000;
/** Pipelines the stream is about to draw with are built ahead of the
 * draws (scanAhead), this many at a time: the GPU's compiler takes a
 * quarter of a second or more over a new pixel shader, one after another
 * when the draws ask - but several at once when asked ahead (Mario Kart's
 * courses: sixty new pipelines in 48 s one by one, 12 s six at a time). */
const AHEAD_IN_FLIGHT = 6;
/** No more than this many wait to be built ahead (the scan stops predicting). */
const AHEAD_PENDING_LIMIT = 256;
/** A shader the scan saw defined is watched for this many presents ... */
const AHEAD_SHADER_PRESENTS = 3;
/** ... and this many of its draws: their pipelines are the ones not built yet. */
const AHEAD_SHADER_DRAWS = 64;
/** What the scan remembers (textures made ahead) is dropped past this. */
const AHEAD_STATE_LIMIT = 4096;

export interface PresentTarget {
  readonly view: GPUTextureView;
  readonly format: GPUTextureFormat;
  readonly width: number;
  readonly height: number;
}

export interface ExecutorHost {
  /** Where a PRESENT of a `width` x `height` image goes (null: dropped). */
  presentTarget(width: number, height: number): PresentTarget | null;
  /** After the present's commands were submitted. */
  presented(width: number, height: number): void;
  log(level: "debug" | "info" | "warn" | "error", message: string): void;
}

export interface DebugTarget {
  readonly id: number;
  readonly format: string;
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
  /** Float formats: the unclamped RGBA values (debugging over-bright scenes). */
  readonly floats?: Float32Array | undefined;
}
/* A shadow taken for a copy, not a draw: no shader's series keeps it. */
const NO_SHADOW_SERIES = -1;
/* Save-state readback: surfaces per submit (bounds the staging buffers alive at once). */
const READBACK_BATCH = 16;
/* Small targets read back without the producer waiting (readbackLater)
 * share staging buffers of this size, kept for reuse once read; a larger
 * target gets a buffer of its own, up to LATER_MAX_BYTES. */
const LATER_BUFFER_BYTES = 64 * 1024;
interface LaterReadback {
  readonly offset: number;
  readonly row: number;
  readonly bytesPerRow: number;
  readonly height: number;
  readonly done: (pixels: Uint8Array | null) => void;
}
interface LaterBatch {
  readonly buffer: GPUBuffer;
  used: number;
  readonly reads: LaterReadback[];
}
/* Debug readback skips small targets (probes, LUTs): later scenes have thousands. */
const DEBUG_MIN_TEXELS = 256 * 256;
/* A pass end or texture creation slower than this is logged (SLOW_PASS_LOGS
 * of them), with the last RECENT_CREATES textures made. */
const SLOW_PASS_END_MS = 50;
const SLOW_PASS_LOGS = 20;
const RECENT_CREATES = 8;
/* A frame whose GPU work takes longer than this is logged (watchQueue). */
const SLOW_QUEUE_MS = 1000;
/* A memory report (textures by kind, storage buffers) every this many presents. */
const MEMORY_REPORT_PRESENTS = 300;
/* Render-target shapes the memory report names (the most numerous). */
const REPORT_SHAPES = 3;
/** Approximate bytes per texel of a format (block-compressed: per texel of its blocks). */
function texelBytes(format: GPUTextureFormat): number {
  if (format.startsWith("bc1") || format.startsWith("bc4")) return 0.5;
  if (isCompressedFormat(format)) return 1;
  if (format.startsWith("rgba32")) return 16;
  if (format.startsWith("rgba16") || format.startsWith("rg32")) return 8;
  if (format.startsWith("r8") && !format.startsWith("r8g")) return 1;
  if (format.startsWith("rg8") || format.startsWith("r16") || format === "depth16unorm") return 2;
  if (format === "depth32float-stencil8") return 8;
  return 4;
}
const DEBUG_TEXEL_BYTES: Readonly<Record<string, number>> = {
  "rgba8unorm": 4, "rgba8unorm-srgb": 4, "bgra8unorm": 4, "rgb10a2unorm": 4, "rgba16float": 8, "rg11b10ufloat": 4, "r16float": 2,
  "rgba32float": 16, "rgba16unorm": 8, "rg16unorm": 4, "r16unorm": 2, "rgba16snorm": 8, "rg16snorm": 4, "r16snorm": 2,
};
function debugHalf(h: number): number {
  const e = (h >> 10) & 31, m = h & 1023, sign = h & 0x8000 ? -1 : 1;
  if (e === 0) return sign * m * 2 ** -24;
  if (e === 31) return m ? NaN : sign * Infinity;
  return sign * (1 + m / 1024) * 2 ** (e - 15);
}
function debugSmall(bits: number, mantissa: number): number { /* unsigned 5-bit exponent floats (RG11B10) */
  const e = bits >> mantissa, m = bits & ((1 << mantissa) - 1);
  if (e === 0) return (m / (1 << mantissa)) * 2 ** -14;
  if (e === 31) return m ? NaN : Infinity;
  return (1 + m / (1 << mantissa)) * 2 ** (e - 15);
}
function debugByte(v: number): number {
  return Number.isFinite(v) ? Math.max(0, Math.min(255, Math.round(v * 255))) : v > 0 ? 255 : 0;
}

interface Tex {
  readonly texture: GPUTexture;
  readonly format: GPUTextureFormat;
  readonly width: number;
  readonly height: number;
  readonly layers: number;
  readonly levels: number;
  readonly sampleType: GPUTextureSampleType;
  readonly sampleView: GPUTextureView; /* 2d-array (cube: cubeOf), depth aspect for depth formats */
  readonly renderView: GPUTextureView | null;
  readonly fallback: boolean;          /* not the format the producer asked for: its uploads do not fit */
}

/** A draw's global memory as a GPU mirror (stream version 14). */
interface DrawWindow {
  readonly binding: number;
  readonly buffer: GPUBuffer;
  readonly writable: boolean;
}

/** What a pipeline's identity takes from a texture. */
interface TexKind {
  readonly format: GPUTextureFormat;
  readonly sampleType: GPUTextureSampleType;
  readonly render: boolean;
}

/** A shader the scan has seen defined (scanAhead). */
interface AheadShader {
  readonly hash: string;
  readonly present: number; /* the scan's present count when it was defined */
  draws: number;            /* draws still predicted for it */
}

interface CachedPipeline {
  readonly pipeline: GPURenderPipeline;
  readonly layout: GPUBindGroupLayout;
  /* GpuExecutor.pipelineUses when last used (eviction drops the oldest), and
   * whether evicted: a draw's fast lookup then needs no string-keyed map. */
  used?: number;
  evicted?: boolean;
}

export interface ExecutorStats {
  draws: number;
  /** Compute dispatches (stream version 6). */
  dispatches: number;
  passes: number;
  submits: number;
  pipelines: number;
  /** Pipelines built ahead of use from the persistent cache. */
  prewarmed: number;
  /** Pipelines built ahead of the draws the stream holds (scanAhead). */
  ahead: number;
  /** Live pipelines dropped to stay under PIPELINE_LIMIT. */
  pipelinesEvicted: number;
  /** Pipelines the device refused (their draws skipped). */
  pipelinesRefused: number;
  /** Shader modules made again for a shader whose module had been dropped (LIVE_MODULE_LIMIT). */
  modulesRemade: number;
  presents: number;
  errors: number;
  shadows: number;
  /** Draws that sampled a bound attachment from a copy still current (no new copy). */
  shadowsReused: number;
  copies: number;
}

/* Depth proxies: a depth buffer larger than the colour targets it is
 * bound with is legal on the console - the pass covers their overlap -
 * but WebGPU wants every attachment one size. Tears of the Kingdom binds
 * a 160x144 depth buffer with its 144x144 weapon-icon targets (96x72 with
 * 80x72 at half size); its light volumes are depth-tested against it, and
 * without it they lit the whole icon and wiped the background's alpha
 * (fused weapons sat on black squares in the inventory). Such a draw
 * tests against a proxy of the colour targets' size, filled from the
 * depth buffer's corner when its pass begins and written back when a pass
 * that wrote depth ends. A depth buffer smaller than the targets is legal
 * too: Breath of the Wild marches its 96x45 sun-shaft slices against an
 * 80x45 one; the pass then draws only over the overlap (the proxy's copies
 * and every scissor stop there). Without depth the march never stopped at
 * the walls and the Shrine of Resurrection filled with haze. WebGPU copies depth only as whole subresources,
 * so both copies are draws writing frag_depth. Ids from DEPTH_PROXY_ID_BASE
 * up never meet the producer's (which count up from 1). */
const DEPTH_PROXY_ID_BASE = 0x7f000000;
const DEPTH_COPY_WGSL = /* wgsl */ `
@group(0) @binding(0) var src: texture_depth_2d_array;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {
  return textureLoad(src, vec2<i32>(p.xy), 0, 0);
}`;
const DEPTH_COPY_VERTICES = 3;
/* Pipelines the executor makes for itself (and cached ones invalid here)
 * that the device refuses: the first few are logged with its message. */
const HELPER_REFUSALS_LOGGED = 8;

interface DepthProxy {
  readonly id: number;
  readonly source: number;
  readonly tex: Tex;
  dirty: boolean; /* a draw wrote depth into it since it was filled */
}

/* A depth-stencil buffer of another size than the colour targets, with the
 * stencil test on: stencil cannot be drawn into a depth proxy, so the
 * colour targets get proxies of the depth buffer's size instead. Each is
 * a copy of its target when its pass begins (the top-left corner both
 * hold), and the corner is copied back when the pass ends. Pokemon Scarlet draws its
 * characters into a 1280x840 target against the 1920x1080 depth buffer,
 * writing stencil (a value for each body part); without depth, the back
 * of the hair covered the face. Kirby and the Forgotten Land draws its
 * menu figures the other way round, a 1920x1080 target against a 1280x720
 * depth buffer: the viewport then is larger than the pass, which not every
 * browser takes (wideViewports). Ids from COLOR_PROXY_ID_BASE up. */
const COLOR_PROXY_ID_BASE = 0x7e000000;
const WIDE_VIEWPORT_PROBE = 2; /* the test viewport's sides, over a 1x1 attachment */

interface ColorProxy {
  readonly id: number;
  readonly source: number;
  readonly tex: Tex;
}

/* Whether a draw's stencil test can change the stencil buffer: a write
 * mask, and an operation other than keep on some face (Tears of the
 * Kingdom's deferred passes test stencil without writing it). */
function stencilWrites(d: Draw): boolean {
  if (!d.stencil || (d.stencilWriteMask & 0xff) === 0) return false;
  const writes = (f: StencilFace): boolean => f.fail !== 0 || f.depthFail !== 0 || f.pass !== 0; /* 0: STENCIL_OPS keep */
  return writes(d.stencilFront) || writes(d.stencilBack);
}

/* Records that may change a texture's contents: a copy of an attachment
 * made before one of them is not trusted after it. */
const TEXTURE_CHANGING_RECORDS: ReadonlySet<number> = new Set([
  REC_TEXTURE_CREATE, REC_TEXTURE_DESTROY, REC_TEXTURE_WRITE, REC_TEXTURE_WRITE_LEVEL, REC_CLEAR, REC_COPY, REC_PRESENT,
  REC_COMPUTE, REC_TEXTURE_REINTERPRET,
]);

const FULLSCREEN_VS = /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let c = array(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  return vec4<f32>(c[i], 0.0, 1.0);
}`;

/* Copies / presents: dst pixel -> src texel through the rectangles in P
 * (f32 sx, sy, sw, sh, dx, dy, dw, dh, then u32 flags: 1 flip x, 2 flip y,
 * 4 bilinear, 8 encode to sRGB, 16 decode from sRGB). */
function blitShader(filterable: boolean): string {
  return `${FULLSCREEN_VS}
@group(0) @binding(0) var<storage, read> P: array<u32>;
@group(0) @binding(1) var S: texture_2d_array<f32>;
${filterable ? "@group(0) @binding(2) var L: sampler;" : ""}
fn enc(c: f32) -> f32 { if (c <= 0.0031308) { return c * 12.92; } return 1.055 * pow(c, 1.0 / 2.4) - 0.055; }
fn dec(c: f32) -> f32 { if (c <= 0.04045) { return c / 12.92; } return pow((c + 0.055) / 1.055, 2.4); }
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let s = vec4<f32>(bitcast<f32>(P[0]), bitcast<f32>(P[1]), bitcast<f32>(P[2]), bitcast<f32>(P[3]));
  let d = vec4<f32>(bitcast<f32>(P[4]), bitcast<f32>(P[5]), bitcast<f32>(P[6]), bitcast<f32>(P[7]));
  let flags = P[8];
  var u = (pos.x - d.x) / d.z;
  var v = (pos.y - d.y) / d.w;
  if ((flags & 1u) != 0u) { u = 1.0 - u; }
  if ((flags & 2u) != 0u) { v = 1.0 - v; }
  let p = vec2<f32>(s.x + u * s.z, s.y + v * s.w);
  let dm = vec2<f32>(textureDimensions(S));
  var c = vec4<f32>(0.0);
  ${filterable
    ? "if ((flags & 4u) != 0u) { c = textureSampleLevel(S, L, p / dm, 0, 0.0); } else { c = textureLoad(S, vec2<i32>(clamp(floor(p), vec2<f32>(0.0), dm - 1.0)), 0, 0); }"
    : "c = textureLoad(S, vec2<i32>(clamp(floor(p), vec2<f32>(0.0), dm - 1.0)), 0, 0);"}
  if ((flags & 8u) != 0u) { c = vec4<f32>(enc(c.r), enc(c.g), enc(c.b), c.a); }
  if ((flags & 16u) != 0u) { c = vec4<f32>(dec(c.r), dec(c.g), dec(c.b), c.a); }
  if ((flags & 40u) == 40u) { c = vec4<f32>(enc(c.r), enc(c.g), enc(c.b), c.a); }
  if ((flags & 48u) == 48u) { c = vec4<f32>(dec(c.r), dec(c.g), dec(c.b), c.a); }
  return c;
}`;
}

/* Integer copies: nearest texels, raw values (no flips or conversions
 * apply between integer surfaces). */
function intBlitShader(type: "u32" | "i32"): string {
  return `${FULLSCREEN_VS}
@group(0) @binding(0) var<storage, read> P: array<u32>;
@group(0) @binding(1) var S: texture_2d_array<${type}>;
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<${type}> {
  let s = vec4<f32>(bitcast<f32>(P[0]), bitcast<f32>(P[1]), bitcast<f32>(P[2]), bitcast<f32>(P[3]));
  let d = vec4<f32>(bitcast<f32>(P[4]), bitcast<f32>(P[5]), bitcast<f32>(P[6]), bitcast<f32>(P[7]));
  let p = vec2<f32>(s.x + (pos.x - d.x) / d.z * s.z, s.y + (pos.y - d.y) / d.w * s.w);
  let dm = vec2<f32>(textureDimensions(S));
  return textureLoad(S, vec2<i32>(clamp(floor(p), vec2<f32>(0.0), dm - 1.0)), 0, 0);
}`;
}

/** A rect of a depth buffer into a rect of another, point sampled
 * (floor, as the 2D engine's copy samples): a pass writing frag_depth. */
const DEPTH_BLIT_SHADER = `${FULLSCREEN_VS}
@group(0) @binding(0) var<storage, read> P: array<u32>;
@group(0) @binding(1) var S: texture_depth_2d_array;
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
  let s = vec4<f32>(bitcast<f32>(P[0]), bitcast<f32>(P[1]), bitcast<f32>(P[2]), bitcast<f32>(P[3]));
  let d = vec4<f32>(bitcast<f32>(P[4]), bitcast<f32>(P[5]), bitcast<f32>(P[6]), bitcast<f32>(P[7]));
  let p = vec2<f32>(s.x + (pos.x - d.x) / d.z * s.z, s.y + (pos.y - d.y) / d.w * s.w);
  let dm = vec2<f32>(textureDimensions(S));
  return textureLoad(S, vec2<i32>(clamp(floor(p), vec2<f32>(0.0), dm - 1.0)), 0, 0);
}`;

function clearShader(type: "f32" | "u32" | "i32"): string {
  return `${FULLSCREEN_VS}
@group(0) @binding(0) var<storage, read> P: array<u32>;
@fragment fn fs() -> @location(0) vec4<${type}> { return bitcast<vec4<${type}>>(vec4<u32>(P[0], P[1], P[2], P[3])); }`;
}

/* One mip level from the one above: the 2x2 box (edge texels repeat for
 * odd sizes). */
const MIP_SHADER = `${FULLSCREEN_VS}
@group(0) @binding(0) var S: texture_2d<f32>;
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let m = vec2<i32>(textureDimensions(S)) - 1;
  let p = vec2<i32>(floor(pos.xy)) * 2;
  return 0.25 * (textureLoad(S, min(p, m), 0) + textureLoad(S, min(p + vec2<i32>(1, 0), m), 0) +
                 textureLoad(S, min(p + vec2<i32>(0, 1), m), 0) + textureLoad(S, min(p + vec2<i32>(1, 1), m), 0));
}`;

const DEPTH_CLEAR_SHADER = `${FULLSCREEN_VS}
@group(0) @binding(0) var<storage, read> P: array<u32>;
struct O { @builtin(frag_depth) depth: f32 }
@fragment fn fs() -> O { var o: O; o.depth = bitcast<f32>(P[0]); return o; }`;

function isDepthFormat(f: GPUTextureFormat): boolean {
  return f.startsWith("depth") || f === "stencil8";
}
function hasDepth(f: GPUTextureFormat): boolean {
  return f.startsWith("depth");
}
function hasStencil(f: GPUTextureFormat): boolean {
  return f === "depth24plus-stencil8" || f === "depth32float-stencil8" || f === "stencil8";
}
function isSrgb(f: GPUTextureFormat): boolean {
  return f.endsWith("-srgb");
}
function sampleTypeOf(f: GPUTextureFormat): GPUTextureSampleType {
  if (f === "stencil8") return "uint";
  if (f.endsWith("uint")) return "uint";
  if (f.endsWith("sint")) return "sint";
  return "unfilterable-float";
}
function filterable(f: GPUTextureFormat): boolean {
  return !isDepthFormat(f) && !f.endsWith("int") && !f.startsWith("r32float") && !f.startsWith("rg32float") &&
    !f.startsWith("rgba32float") && !NORM16_FORMATS.has(f);
}
function shaderType(f: GPUTextureFormat): "f32" | "u32" | "i32" {
  if (f.endsWith("uint")) return "u32";
  if (f.endsWith("sint")) return "i32";
  return "f32";
}

function f32Bits(v: number): number {
  const b = new DataView(new ArrayBuffer(4));
  b.setFloat32(0, v, true);
  return b.getUint32(0, true);
}

/** A render pass's state as the draws left it (GpuExecutor.drawState). */
interface DrawState {
  pass: GPURenderPassEncoder | null;
  pipeline: GPURenderPipeline | null;
  vertexBuffer: GPUBuffer | null;
  indexBuffer: GPUBuffer | null;
  blend: readonly number[];
  stencil: number;
  scissorOrigin: number;
  scissorSize: number;
}

function emptyDrawState(pass: GPURenderPassEncoder | null): DrawState {
  return { pass, pipeline: null, vertexBuffer: null, indexBuffer: null, blend: [NaN, NaN, NaN, NaN], stencil: -1,
    scissorOrigin: -1, scissorSize: -1 };
}

/* Per-draw lookups key on numbers, not strings or objects: SSBU fights
 * spent 60% of the GPU worker collecting per-draw garbage. Two 32-bit
 * FNV-style lanes make a 53-bit key. */
const KEY_SEED_A = 0x811c9dc5;
const KEY_SEED_B = 0x27d4eb2f;
const KEY_PRIME_A = 0x01000193;
const KEY_PRIME_B = 0x5bd1e995;
const KEY_HIGH_LANE = 2 ** 21; /* the second lane's low 21 bits under the first's 32 */
const KEY_LOW_MASK = KEY_HIGH_LANE - 1;
/** Fast pipeline keys kept (cleared when full: rebuilt from the string keys). */
const FAST_PIPELINE_LIMIT = 4 * 1200;
const FLOAT_BITS = new Float64Array(1);
const FLOAT_WORDS = new Uint32Array(FLOAT_BITS.buffer);
const NO_DATA = new Uint8Array(16);

interface ScratchWindow {
  binding: number;
  buffer: GPUBuffer;
  writable: boolean;
}

interface CachedBindGroup {
  readonly signature: readonly number[];
  readonly group: GPUBindGroup;
}



/* Debugging: texture k's parameter words in a draw's constants (core/gpu/wgsl.h:
 * WGSL_DRAW_TEXTURE_PARAMS + WGSL_TEX_PARAM_WORDS * k): flags (hex), swizzle as
 * four TEX_SOURCE_* digits x, y, z, w (0 zero, 2-5 r-a, 6-7 one), levels, and
 * the sampler's min/max LOD; wrap as hex digits u, v, w (TSC address modes). */
const TRACE_TEX_PARAMS = 184, TRACE_TEX_PARAM_WORDS = 13, TRACE_SWIZZLE_DIGITS = 4;
const TRACE_TEXP_FLAGS = 0, TRACE_TEXP_WRAP = 1, TRACE_TEXP_SWIZZLE = 2, TRACE_TEXP_LEVELS = 3, TRACE_TEXP_MIN_LOD = 6, TRACE_TEXP_MAX_LOD = 7;
function traceTexParams(data: Uint8Array | null, k: number): string {
  const base = 4 * (TRACE_TEX_PARAMS + TRACE_TEX_PARAM_WORDS * k);
  if (!data || base + 4 * TRACE_TEX_PARAM_WORDS > data.length) return "-";
  const dv = new DataView(data.buffer, data.byteOffset + base, 4 * TRACE_TEX_PARAM_WORDS);
  const word = (i: number): number => dv.getUint32(4 * i, true);
  let swz = "";
  for (let c = 0; c < TRACE_SWIZZLE_DIGITS; c++) swz += String((word(TRACE_TEXP_SWIZZLE) >>> (4 * c)) & 0xf);
  return `f${word(TRACE_TEXP_FLAGS).toString(16)}:w${word(TRACE_TEXP_WRAP).toString(16)}:${swz}:m${word(TRACE_TEXP_LEVELS)}:lod${dv.getFloat32(4 * TRACE_TEXP_MIN_LOD, true)}-${dv.getFloat32(4 * TRACE_TEXP_MAX_LOD, true)}`;
}

function sameNumbers(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

export class GpuExecutor {
  readonly stats: ExecutorStats = { draws: 0, dispatches: 0, passes: 0, submits: 0, pipelines: 0, prewarmed: 0, ahead: 0, pipelinesEvicted: 0, pipelinesRefused: 0, modulesRemade: 0, presents: 0, errors: 0, shadows: 0, shadowsReused: 0, copies: 0 };
  private readonly textures = new Map<number, Tex>();
  /* Depth proxies (DEPTH_PROXY_ID_BASE): by `${source}:${w}x${h}`, and by id. */
  private readonly depthProxies = new Map<string, DepthProxy>();
  private readonly proxyById = new Map<number, DepthProxy>();
  private nextProxyId = DEPTH_PROXY_ID_BASE;
  private readonly depthCopyPipelines = new Map<GPUTextureFormat, GPURenderPipeline>();
  private passProxy: DepthProxy | null = null; /* the open pass's depth attachment, when a proxy */
  /* Colour proxies (COLOR_PROXY_ID_BASE): by `${source}:${w}x${h}`, and by id. */
  private readonly colorProxies = new Map<string, ColorProxy>();
  private readonly colorProxyById = new Map<number, ColorProxy>();
  private nextColorProxyId = COLOR_PROXY_ID_BASE;
  private passColorProxies: ColorProxy[] = []; /* the open pass's colour attachments that are proxies */
  /* Per-session shader ids -> WGSL content hash; modules shared by hash. */
  private readonly shaderHashes = new Map<number, string>();
  private readonly codeByHash = new Map<string, string>();
  /* Each program's texture declarations (T0, T1, ...): u32, i32 or f32, by WGSL hash. */
  private readonly declaredTextures = new Map<string, readonly string[]>();
  private readonly tracedShaders = new Set<number>(); /* debugging: shaders whose WGSL a trace printed */
  private readonly liveModules = new Map<string, GPUShaderModule>(); /* LIVE_MODULE_LIMIT, oldest first */
  private readonly madeModules = new Set<string>(); /* hashes a module was ever made for */
  private cacheStore: ShaderCacheStore | null = null;
  private readonly pipelines = new Map<string, CachedPipeline>();
  private pipelineUses = 0;
  private readonly shadows = new Map<string, Tex>();
  /* Shadow copies (by key) still equal to their attachment: the attachment's
   * id. Mario Kart 8 Deluxe's later courses sample a bound attachment in ~900
   * draws a frame; a copy each, each ending the pass, made ~1000 passes a
   * frame and left Chrome's GPU process encoding passes. A draw that writes
   * the attachment, and any record that changes textures, ends the hold. */
  private readonly shadowHolds = new Map<string, number>();
  /* The shader of the draws a hold serves: their own writes keep it. Tears
   * of the Kingdom's tiled lighting draws 240 quads a frame with one shader,
   * each writing its tile of a target it samples - a copy (and a pass) per
   * quad was ~1 GB of copies and 270 pass breaks a frame. The tiles read
   * their own pixels, so the copy from before the first serves them all.
   * Kirby and the Forgotten Land's plants (960 draws a frame) look at the
   * depth buffer in their vertex program, to leave out those behind
   * something, and write it: what the others wrote could only hide more,
   * and the console draws them without waiting for one another too. */
  private readonly shadowSeries = new Map<string, number>();
  /* Copies older than their attachment: the series wrote it since. They serve no other shader. */
  private readonly shadowWritten = new Set<string>();
  /* Pixel programs that write the depth: what the next draw reads there may be meant for it. */
  private readonly writesFragDepth = new Set<number>();
  /* Diagnostics: why each shadow key's last hold ended, and new copies by that reason since the last report. */
  private readonly shadowReleased = new Map<string, string>();
  private readonly shadowCopiesBy = new Map<string, number>();
  /* Diagnostics (the memory report): render targets made and destroyed, and
   * destroys of ids never made (a lost or reordered create). */
  private renderCreates = 0;
  private renderDestroys = 0;
  private unknownDestroys = 0;
  private destroysSeen = 0;
  private readonly samplers = new Map<number, GPUSampler>();
  private readonly vertexBuffers: GPUBuffer[] = [];
  private readonly dataBuffers: GPUBuffer[] = [];
  private set = 0;
  private get vertexBuffer(): GPUBuffer { return this.vertexBuffers[this.set] as GPUBuffer; }
  private get dataBuffer(): GPUBuffer { return this.dataBuffers[this.set] as GPUBuffer; }
  /** Textures the unsubmitted commands read or write: a texture write must
   * flush them first (writes run on the queue, before the pending encoder). */
  private readonly touched = new Set<GPUTexture>();
  /** Storage buffers mirroring guest memory (BUFFER_CREATE), and those the
   * unsubmitted commands use: a BUFFER_WRITE to one waits behind them (bufferWrite). */
  private readonly buffers = new Map<number, GPUBuffer>();
  private readonly touchedBuffers = new Set<GPUBuffer>();
  private pendingBufferDestroy: GPUBuffer[] = [];
  private reinterpretBuffer: GPUBuffer | null = null; /* copyBuffer's, grown as needed */
  /* readbackLater: copies encoded but not submitted, and free buffers. */
  private laterBatches: LaterBatch[] = [];
  private readonly laterFree = new FreeBuffers<GPUBuffer>();
  private readonly computePipelines = new Map<string, { pipeline: GPUComputePipeline; layout: GPUBindGroupLayout }>();
  private readonly vertexStaging = new Uint8Array(VERTEX_BUFFER_BYTES);
  private readonly dataStaging = new Uint8Array(DATA_BUFFER_BYTES);
  private readonly linearSampler: GPUSampler;
  private vertexUsed = 0;
  private dataUsed = 0;
  private encoder: GPUCommandEncoder | null = null;
  private encoderBegan = 0; /* when it was made */
  /** GPU time per pass (?gputime=1), or null. */
  private passTimer: PassTimer | null = null;
  /** Buffer writes over contents pending commands still read: staged here
   * and copied in command order (bufferWrite), reset once submitted. */
  private readonly writeStaging: GPUBuffer;
  private writeStagingUsed = 0;
  private pass: GPURenderPassEncoder | null = null;
  /** Diagnostics: log each draw of the frame after a target dump, up to its present. */
  private traceFrame = false;
  private traceFramePresents = 0; /* presents that end the traced draws: the partial frame, then one whole frame */
  private tracePresents = 0; /* presents still to log after a target dump (diagnostics) */
  private passKey = "";
  /* Diagnostics: a pass end that blocks (the GPU process busy) is logged
   * with the textures made just before it. */
  private readonly recentCreates: string[] = new Array<string>(RECENT_CREATES).fill("");
  private recentCreateNext = 0;
  private slowPassLogs = 0;
  /* Buffers the open render pass binds as storage: true once written. A
   * buffer cannot be written and read in one pass (one usage scope). */
  private readonly passBuffers = new Map<GPUBuffer, boolean>();
  private passSize: readonly [number, number] = [0, 0];
  private wideViewports = false; /* a viewport may be larger than the pass (findWideViewports) */
  /** Settles once the device's answers are in (draws before it take the careful way). */
  readonly ready: Promise<void>;
  private pendingDestroy: GPUTexture[] = [];
  private readonly mipsStale = new Set<GPUTexture>(); /* level 0 written since the chain was built */
  /* Deferred full clears by texture id: colour value, or depth / stencil. */
  private readonly pendingColor = new Map<number, GPUColorDict>();
  private readonly pendingDepth = new Map<number, { depth: number | null; stencil: number | null }>();
  private readonly bindGroups = new Map<number, CachedBindGroup>();
  private bindGroupsMade = 0; /* since the last memory report: cache misses */
  /* Allocation-free per-draw lookups (see KEY_SEED_A). */
  private keyA = KEY_SEED_A;
  private keyB = KEY_SEED_B;
  private readonly fastPipelines = new Map<number, { readonly key: string; readonly made: CachedPipeline }>();
  private readonly shaderSerials = new Map<number, number>(); /* shader id -> its definition's serial */
  private shaderSerial = 0;
  private readonly stringCodes = new Map<string, number>(); /* formats and sample types as small numbers */
  private readonly signature: number[] = [];
  private readonly drawScratch = createDrawScratch();
  private readonly dynamicOffset = new Uint32Array(1);
  private readonly scratchTextureIds: number[] = [];
  private readonly scratchFiltered: Filter[] = [];
  private readonly scratchFlags: number[] = [];
  /* Depth-stencil textures' stencil-only views, as textures of their own
   * (BIND_STENCIL). */
  private readonly stencilViews = new WeakMap<Tex, Tex>();
  /* 8-bit textures in their sibling format, sRGB or plain
   * (BIND_OTHER_GAMMA), likewise. */
  private readonly gammaViews = new WeakMap<Tex, Tex>();
  /* Textures as cube maps and as arrays of them (BIND_CUBE), likewise. */
  private readonly cubeViews = new WeakMap<Tex, Tex>();
  private readonly cubeArrayViews = new WeakMap<Tex, Tex>();
  private readonly scratchSamplers: number[] = []; /* binding, sampler state pairs */
  private readonly scratchWindows: ScratchWindow[] = [];
  private readonly windowPool: ScratchWindow[] = [];
  private readonly scratchTextures: Tex[] = [];
  private readonly scratchColorIds: number[] = [];
  private readonly scratchColorFormats: (GPUTextureFormat | null)[] = [];
  /* The open pass's attachments when passFor began it (null: another kind of pass). */
  private passColorIds: number[] | null = null;
  private passDepthId = 0;
  private readonly objectIds = new WeakMap<object, number>();
  private nextObjectId = 1;
  private readonly warned = new Set<string>();
  private uploadedBytes = 0; /* texture queue writes since the last memory report */
  private bufferBytes = 0; /* buffer queue writes since the last memory report */
  private vertexBytes = 0; /* ... of them vertices and indices */
  private dataBytes = 0; /* ... draw data */
  private poolBytes = 0; /* ... pool chunks */
  private shaderBytes = 0; /* WGSL text of the modules created */
  private submits = 0;
  private bufferWrites = 0; /* writeBuffer calls: each is a round trip to the GPU process */
  /* Why open passes ended since the last memory report (diagnostics: a
   * pass is a Metal encoder in the GPU process). */
  private passEnds = new Map<string, number>();
  /* The stats at the last memory report: what the next one counts since. */
  private reportedStats: Pick<ExecutorStats, "draws" | "passes" | "copies" | "dispatches"> = { draws: 0, passes: 0, copies: 0, dispatches: 0 };
  /* Pipelines and shader modules first built since the last present: the
   * GPU process compiles them, which can hold up the page's frames. */
  private newPipelines = 0;
  private newModules = 0;
  private largestNewModule = 0; /* characters of WGSL, this frame */
  /* Look-ahead (scanAhead): the stream offset scanned to, what the records
   * between the executor and there define, and the pipelines being built. */
  private aheadAt = 0;
  private aheadPresents = 0;
  private readonly aheadShaders = new Map<number, AheadShader>();
  private readonly aheadTextures = new Map<number, TexKind | null>(); /* null: destroyed, or not creatable */
  private readonly aheadPending = new Map<string, Promise<void>>();
  /** Pipelines the device refused (the M1's Metal compiler fails on some
   * vertex programs under macOS 13): their draws are skipped, since one
   * invalid pipeline voids the whole command buffer, and so the frame. */
  private readonly refusedPipelines = new Set<string>();
  private helperRefused = 0; /* HELPER_REFUSALS_LOGGED */
  private aheadRunning = 0;
  private readonly aheadWaiters: (() => void)[] = [];
  private readonly aheadScratch = createDrawScratch();
  private aheadRing: DataView | null = null;
  private aheadBuilt = 0; /* since the last present, for the log */
  private aheadWaitMs = 0;
  /* ?skipbuilding=N (main.ts default 5; 0 off): a draw whose pipeline is still being
   * built is left out, rather than waited for, when every target it draws
   * into is redrawn each frame, so the loss is one frame of that draw.
   * 1: cleared whole this frame and drawn the frame before; 2: drawn in
   * each of the last 3 frames (cleared or not: a skipped draw leaves the
   * last frame's pixels); 3: drawn in half of the last 8; 4: drawn in
   * each of the last 2; 5: 4 or 3. Draws into anything else (a lookup
   * table baked once) wait as before: skipping those left Mario Kart's
   * race black for good. Per texture id: */
  private readonly skipBuilding = (globalThis as { SKIP_BUILDING?: number }).SKIP_BUILDING ?? 0;
  private readonly clearedAt = new Map<number, number>(); /* present count of its last whole clear */
  private readonly drawnAt = new Map<number, number>();   /* present count of its last pass */
  private readonly drawnHistory = new Map<number, number>(); /* bit k: drawn in frame drawnAt - k */
  private skippedDraws = 0; /* since the last present, for the log */
  private readonly unskippable = new Map<string, number>(); /* why waited draws were not skipped (the log) */
  /* Set by a draw whose pipeline is still being built: execute() hands it to the caller. */
  private awaiting: Promise<void> | null = null;
  /* Draws' constant buffers and global memory (stream version 9). */
  private readonly pool: GPUBuffer;
  /* Pool chunks not yet written: poolGather[0, poolGathered) for the pool at poolGatherAt. */
  private readonly poolGather = new Uint8Array(POOL_GATHER_BYTES);
  private poolGatherAt = 0;
  private poolGathered = 0;

  constructor(private readonly device: GPUDevice, private readonly host: ExecutorHost) {
    for (let i = 0; i < BUFFER_SETS; i++) {
      this.vertexBuffers.push(device.createBuffer({
        size: VERTEX_BUFFER_BYTES, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      }));
      this.dataBuffers.push(device.createBuffer({ size: DATA_BUFFER_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
    }
    this.linearSampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
    this.pool = device.createBuffer({ size: POOL_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.writeStaging = device.createBuffer({ size: WRITE_STAGING_BYTES, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.ready = this.findWideViewports();
  }

  /** Asks the device whether a viewport may be larger than its pass's
   * attachments (Chrome since 135): encodes one, never submitted. */
  private async findWideViewports(): Promise<void> {
    const texture = this.device.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.device.pushErrorScope("validation");
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: texture.createView(), loadOp: "clear", storeOp: "store" }] });
    pass.setViewport(0, 0, WIDE_VIEWPORT_PROBE, WIDE_VIEWPORT_PROBE, 0, 1);
    pass.end();
    encoder.finish();
    const refused = await this.device.popErrorScope().catch(() => true);
    texture.destroy();
    this.wideViewports = !refused;
  }

  /** queue.writeBuffer, counted (diagnostics: each call is a trip to the GPU process). */
  private writeBuffer(buffer: GPUBuffer, offset: number, data: Uint8Array | Float32Array | Uint32Array, dataOffset: number, size: number): void {
    this.bufferWrites++;
    this.device.queue.writeBuffer(buffer, offset, data, dataOffset, size);
  }

  /** A chunk appended to the pool. Unsubmitted commands never read where it
   * goes, except after a wrap: those are submitted first. */
  private poolWrite(v: DataView, payload: Uint8Array): void {
    const offset = v.getUint32(0, true), bytes = v.getUint32(4, true), flags = v.getUint32(8, true);
    if (offset + bytes > POOL_BYTES || POOL_WRITE_BYTES + bytes > payload.byteLength) {
      this.warnOnce("pool write", `pool write out of range (${offset}+${bytes})`);
      return;
    }
    if (flags & POOL_WRAP) this.flush();
    if (this.poolGathered && (offset !== this.poolGatherAt + this.poolGathered || this.poolGathered + bytes > POOL_GATHER_BYTES)) {
      this.writePoolGather();
    }
    if (bytes > POOL_GATHER_BYTES) {
      this.writeBuffer(this.pool, offset, payload, POOL_WRITE_BYTES, bytes);
    } else {
      if (!this.poolGathered) this.poolGatherAt = offset;
      this.poolGather.set(payload.subarray(POOL_WRITE_BYTES, POOL_WRITE_BYTES + bytes), this.poolGathered);
      this.poolGathered += bytes;
    }
    this.bufferBytes += bytes;
    this.poolBytes += bytes;
  }

  /** The gathered pool chunks, in one write. The queue orders it before
   * any later submission, so it lands before the draws that read it. */
  private writePoolGather(): void {
    if (!this.poolGathered) return;
    this.writeBuffer(this.pool, this.poolGatherAt, this.poolGather, 0, this.poolGathered);
    this.poolGathered = 0;
  }

  /** One record (the payload after the 8-byte record header). A promise:
   * the record is a draw whose pipeline is being built ahead (scanAhead)
   * and nothing was done - execute it again once the promise settles. */
  execute(type: number, payload: Uint8Array): Promise<void> | null {
    const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    if (TEXTURE_CHANGING_RECORDS.has(type) && this.shadowHolds.size) {
      for (const key of this.shadowHolds.keys()) this.shadowReleased.set(key, `record ${type}`);
      this.shadowHolds.clear();
    }
    switch (type) {
      case REC_TEXTURE_CREATE: this.textureCreate(view); break;
      case REC_TEXTURE_DESTROY: this.textureDestroy(view.getUint32(0, true)); break;
      case REC_TEXTURE_WRITE: this.textureWrite(view, payload); break;
      case REC_TEXTURE_WRITE_LEVEL: this.textureWriteLevel(view, payload); break;
      case REC_SHADER: this.shader(view, payload); break;
      case REC_CLEAR: this.clear(parseClear(view)); break;
      case REC_DRAW: this.draw(parseDrawInto(view, this.drawScratch), view, payload); break;
      case REC_COPY: this.copy(parseCopy(view)); break;
      case REC_PRESENT: this.present(parsePresent(view)); break;
      case REC_BUFFER_CREATE: this.bufferCreate(view.getUint32(0, true), view.getUint32(4, true)); break;
      case REC_BUFFER_DESTROY: this.bufferDestroy(view.getUint32(0, true)); break;
      case REC_BUFFER_WRITE: this.bufferWrite(view, payload); break;
      case REC_BUFFER_COPY: this.bufferCopy(parseBufferCopy(view)); break;
      case REC_COMPUTE: this.compute(view, payload); break;
      case REC_POOL_WRITE: this.poolWrite(view, payload); break;
      case REC_TEXTURE_REINTERPRET: this.textureReinterpret(view.getUint32(0, true), view.getUint32(4, true)); break;
      case REC_MARK: break; /* for the stream's watchers (a recording's start) */
      case REC_READBACK: break; /* answered by the GPU worker (gpu.worker.ts answerReadback) */
      default: this.warnOnce(`record ${type}`, `unknown GPU record type ${type}`); break;
    }
    const wait = this.awaiting;
    this.awaiting = null;
    return wait;
  }

  /** Submits everything recorded so far. */
  readonly prof = { write: 0, finish: 0, submit: 0 };
  /** The last flush's parts (ms) and the bytes it wrote, for the GPU worker's slow-flush warning. */
  lastFlush = { endPass: 0, write: 0, finish: 0, submit: 0, bytes: 0 };
  /** Debugging (perf.mjs --dump-targets-at): every colour render target (and
   * sampled rgba32float texture: a loaded state's half-float targets) as
   * RGBA8 (float formats clamped to [0, 1]), then every cube texture,
   * one image per mip level with its faces stacked (format "FORMAT-cube-mL").
   * Contents are as of wherever the stream is, usually mid-frame: a target
   * can hold this frame's clear over the last frame's draws.
   * Not on any per-frame path. */
  async debugTargets(minTexels = DEBUG_MIN_TEXELS): Promise<DebugTarget[]> {
    this.flush();
    this.traceFrame = true;
    this.traceFramePresents = TRACE_FRAME_PRESENTS;
    this.tracePresents = TRACE_PRESENTS;
    const out: DebugTarget[] = [];
    for (const [id, t] of this.textures) {
      /* Sampled-only rgba32float textures too: half-float targets the
       * guest's memory holds (a loaded save state's) arrive decoded so. */
      if ((!t.renderView && t.format !== "rgba32float") || !DEBUG_TEXEL_BYTES[t.format] || t.width * t.height < minTexels) continue;
      out.push(await this.debugRead(id, t.texture, t.format, 0, t.width, t.height, 1));
    }
    for (const [id, t] of this.textures) {
      if (!DEBUG_TEXEL_BYTES[t.format] || t.texture.depthOrArrayLayers !== CUBE_FACES) continue;
      for (let level = 0; level < t.texture.mipLevelCount; level++) {
        const w = Math.max(1, t.width >> level), h = Math.max(1, t.height >> level);
        const image = await this.debugRead(id, t.texture, t.format, level, w, h, CUBE_FACES);
        out.push({ ...image, format: `${t.format}-cube-m${level}` });
      }
    }
    return out;
  }

  /** One mip level of a texture's first `layers` layers, stacked top to bottom. */
  private async debugRead(id: number, texture: GPUTexture, format: GPUTextureFormat, mipLevel: number, width: number, layerHeight: number, layers: number): Promise<DebugTarget> {
    const texel = DEBUG_TEXEL_BYTES[format] ?? 4;
    const height = layerHeight * layers;
    const bytesPerRow = Math.ceil((width * texel) / COPY_ROW_ALIGN) * COPY_ROW_ALIGN;
    const buffer = this.device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture, mipLevel }, { buffer, bytesPerRow, rowsPerImage: layerHeight }, [width, layerHeight, layers]);
    this.device.queue.submit([enc.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const dv = new DataView(buffer.getMappedRange());
    const rgba = new Uint8Array(width * height * 4);
    const norm16 = NORM16_FORMATS.has(format), snorm = format.endsWith("snorm");
    const bytes4 = texel === 4 && format !== "rg11b10ufloat" && !norm16;
    const floats = bytes4 ? undefined : new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        const at = y * bytesPerRow + x * texel, o = (y * width + x) * 4;
        if (bytes4) {
          for (let k = 0; k < 4; k++) rgba[o + k] = dv.getUint8(at + k);
          continue;
        }
        let c: number[];
        if (format === "rgba16float") c = [0, 2, 4, 6].map((k) => debugHalf(dv.getUint16(at + k, true)));
        else if (norm16) {
          const read = (k: number): number => snorm ? Math.max(dv.getInt16(at + k, true) / 32767, -1) : dv.getUint16(at + k, true) / 65535;
          c = texel === 8 ? [read(0), read(2), read(4), read(6)] : texel === 4 ? [read(0), read(2), 0, 1] : [read(0), read(0), read(0), 1];
        }
        else if (format === "rgba32float") c = [0, 4, 8, 12].map((k) => dv.getFloat32(at + k, true));
        else if (format === "r16float") { const v = debugHalf(dv.getUint16(at, true)); c = [v, v, v, 1]; }
        else { const w = dv.getUint32(at, true); c = [debugSmall(w & 2047, 6), debugSmall((w >> 11) & 2047, 6), debugSmall(w >>> 22, 5), 1]; }
        for (let k = 0; k < 4; k++) {
          rgba[o + k] = debugByte(c[k] ?? 0);
          if (floats) floats[o + k] = c[k] ?? 0;
        }
      }
    buffer.unmap();
    buffer.destroy();
    return { id, format, width, height, rgba, floats };
  }

  /** Save states (gpu-readback): each surface's texels as rows of width *
   * bytesPerPixel, or null when no texture of that size holds them as is. */
  async readbackSurfaces(surfaces: readonly GpuReadbackSurface[]): Promise<(ArrayBuffer | null)[]> {
    for (const s of surfaces) this.materialize(s.id); /* a clear still deferred is part of its texels */
    this.flush();
    const out: (ArrayBuffer | null)[] = surfaces.map(() => null);
    const skipped = { missing: 0, fallback: 0, noRender: 0, size: 0, failed: 0 };
    for (let first = 0; first < surfaces.length; first += READBACK_BATCH) {
      const batch: { index: number; buffer: GPUBuffer; row: number; bytesPerRow: number; height: number }[] = [];
      const enc = this.device.createCommandEncoder();
      this.device.pushErrorScope("validation");
      for (let i = first; i < Math.min(first + READBACK_BATCH, surfaces.length); i++) {
        const s = surfaces[i];
        const t = s ? this.textures.get(s.id) : undefined;
        if (!s || !t) { skipped.missing++; continue; }
        if (t.fallback) { skipped.fallback++; continue; }
        if (!t.renderView) { skipped.noRender++; continue; }
        if (t.width !== s.width || t.height !== s.height) { skipped.size++; continue; }
        const row = s.width * s.bytesPerPixel;
        const bytesPerRow = Math.ceil(row / COPY_ROW_ALIGN) * COPY_ROW_ALIGN;
        const buffer = this.device.createBuffer({ size: bytesPerRow * s.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        enc.copyTextureToBuffer({ texture: t.texture }, { buffer, bytesPerRow }, [s.width, s.height]);
        batch.push({ index: i, buffer, row, bytesPerRow, height: s.height });
      }
      this.device.queue.submit([enc.finish()]);
      const error = await this.device.popErrorScope();
      if (error) this.host.log("warn", `save state readback: ${error.message}`);
      for (const b of batch) {
        try {
          if (error) throw error;
          await b.buffer.mapAsync(GPUMapMode.READ);
          const mapped = new Uint8Array(b.buffer.getMappedRange());
          const rows = new Uint8Array(b.row * b.height);
          for (let y = 0; y < b.height; y++) rows.set(mapped.subarray(y * b.bytesPerRow, y * b.bytesPerRow + b.row), y * b.row);
          out[b.index] = rows.buffer;
          b.buffer.unmap();
        } catch {
          skipped.failed++; /* left null: that surface keeps what guest memory holds */
        }
        b.buffer.destroy();
      }
    }
    const left = skipped.missing + skipped.fallback + skipped.noRender + skipped.size + skipped.failed;
    if (left) this.host.log("info", `save state readback: ${left} of ${surfaces.length} not read: ${skipped.missing} without a texture, ` +
      `${skipped.fallback} in a fallback format, ${skipped.noRender} not render targets, ${skipped.size} of another size, ${skipped.failed} failed`);
    return out;
  }

  /** Copies a small texture's texels out where the stream stands, and calls
   * `done` with them (rows of width * bytesPerPixel) once they are mapped,
   * or with null when no texture of that size holds them as they are.
   * Nothing waits and nothing is submitted early. */
  readbackLater(s: GpuReadbackSurface, done: (pixels: Uint8Array | null) => void): void {
    const t = this.textures.get(s.id);
    const row = s.width * s.bytesPerPixel;
    const bytesPerRow = Math.ceil(row / COPY_ROW_ALIGN) * COPY_ROW_ALIGN;
    const bytes = readbackBufferBytes(s.width, s.height, s.bytesPerPixel);
    if (!t || t.fallback || !t.renderView || t.width !== s.width || t.height !== s.height ||
        texelBytes(t.format) !== s.bytesPerPixel || bytes > LATER_MAX_BYTES) {
      done(null);
      return;
    }
    this.materialize(s.id);
    this.endPass("readback");
    let batch = this.laterBatches[this.laterBatches.length - 1];
    if (!batch || batch.used + bytes > batch.buffer.size) {
      const size = Math.max(LATER_BUFFER_BYTES, bytes);
      const buffer = this.laterFree.take(size) ??
        this.device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      batch = { buffer, used: 0, reads: [] };
      this.laterBatches.push(batch);
    }
    this.ensureEncoder().copyTextureToBuffer({ texture: t.texture }, { buffer: batch.buffer, offset: batch.used, bytesPerRow },
      [s.width, s.height]);
    this.touched.add(t.texture);
    batch.reads.push({ offset: batch.used, row, bytesPerRow, height: s.height, done });
    batch.used += bytes;
  }

  /** Once their copies are submitted: maps the batches and answers them. */
  private landLater(): void {
    const batches = this.laterBatches;
    this.laterBatches = [];
    for (const batch of batches) {
      batch.buffer.mapAsync(GPUMapMode.READ, 0, batch.used).then(() => {
        const mapped = new Uint8Array(batch.buffer.getMappedRange(0, batch.used));
        for (const r of batch.reads) {
          const rows = new Uint8Array(r.row * r.height);
          for (let y = 0; y < r.height; y++) {
            const at = r.offset + y * r.bytesPerRow;
            rows.set(mapped.subarray(at, at + r.row), y * r.row);
          }
          r.done(rows);
        }
        batch.buffer.unmap();
        this.laterFree.give(batch.buffer);
      }).catch(() => { /* the device went: nobody waits, but each gets its answer */
        for (const r of batch.reads) r.done(null);
      });
    }
  }

  /** Times every pass from now on (diagnostics). */
  timePasses(timer: PassTimer): void {
    this.passTimer = timer;
  }

  /** The pass timer's report, or "" without one. */
  passTimeReport(reset: boolean): string {
    return this.passTimer?.report(reset) ?? "";
  }

  /** Whether a render pass is being recorded. */
  inPass(): boolean {
    return this.pass !== null;
  }

  /** When the commands not yet submitted began. */
  pendingSince(): number {
    return this.encoderBegan;
  }

  flush(): void {
    const began = performance.now();
    this.endPass("flush");
    this.writePoolGather();
    if (!this.encoder) {
      this.destroyPending(); /* a closed game's: no command comes after them */
      return;
    }
    const t0 = performance.now();
    const bytes = this.vertexUsed + this.dataUsed;
    if (this.vertexUsed) this.writeBuffer(this.vertexBuffer, 0, this.vertexStaging, 0, this.vertexUsed);
    if (this.dataUsed) this.writeBuffer(this.dataBuffer, 0, this.dataStaging, 0, this.dataUsed);
    this.bufferBytes += this.vertexUsed + this.dataUsed;
    this.vertexBytes += this.vertexUsed;
    this.dataBytes += this.dataUsed;
    this.submits++;
    const timed = this.passTimer?.resolve(this.encoder) ?? null;
    const t1 = performance.now();
    const cb = this.encoder.finish();
    const t2 = performance.now();
    this.device.queue.submit([cb]);
    const t3 = performance.now();
    timed?.();
    if (this.laterBatches.length) this.landLater();
    this.prof.write += t1 - t0; this.prof.finish += t2 - t1; this.prof.submit += t3 - t2;
    this.lastFlush = { endPass: t0 - began, write: t1 - t0, finish: t2 - t1, submit: t3 - t2, bytes };
    this.stats.submits++;
    this.encoder = null;
    this.writeStagingUsed = 0; /* the queue orders later writes after this submission's copies */
    if (this.vertexUsed || this.dataUsed) this.set = (this.set + 1) % BUFFER_SETS;
    this.vertexUsed = 0;
    this.dataUsed = 0;
    this.touched.clear();
    this.touchedBuffers.clear();
    this.destroyPending();
  }

  /** What commands not yet submitted may have named: once there are none. */
  private destroyPending(): void {
    for (const t of this.pendingDestroy) t.destroy();
    this.pendingDestroy = [];
    for (const b of this.pendingBufferDestroy) b.destroy();
    this.pendingBufferDestroy = [];
  }

  private idOf(o: object): number {
    let id = this.objectIds.get(o);
    if (id === undefined) {
      id = this.nextObjectId++;
      this.objectIds.set(o, id);
    }
    return id;
  }

  /** Performs a deferred clear of texture `id` now (before it is read or
   * written other than as the next pass's attachment). */
  private materialize(id: number): void {
    const color = this.pendingColor.get(id);
    const depth = this.pendingDepth.get(id);
    if (!color && !depth) return;
    const t = this.textures.get(id);
    this.pendingColor.delete(id);
    this.pendingDepth.delete(id);
    if (!t || !t.renderView) return;
    this.touched.add(t.texture);
    if (color) {
      this.beginPass(`${id}|0`, [{ view: t.renderView, loadOp: "clear", storeOp: "store", clearValue: color }], null,
        [t.width, t.height]);
    } else if (depth) {
      this.beginPass(`|${id}`, [], this.depthAttachment(t, depth.depth, depth.stencil), [t.width, t.height]);
    }
    this.endPass("clear");
  }

  private warnOnce(key: string, message: string): void {
    if (this.warned.has(key)) return;
    this.warned.add(key);
    this.host.log("warn", message);
  }

  /* ---- resources ---- */

  private makeTex(format: GPUTextureFormat, width: number, height: number, layers: number, render: boolean,
                  fallback: boolean, levels = 1, otherGamma = render, stored = false): Tex {
    /* Mip chains are rendered (buildMips) - except compressed ones, whose
     * levels arrive as they are. */
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC |
      (render || (levels > 1 && !isCompressedFormat(format)) ? GPUTextureUsage.RENDER_ATTACHMENT : 0) |
      (stored ? GPUTextureUsage.STORAGE_BINDING : 0);
    /* A binding may read a target, or a copy of one, that way (gammaOf). Not
     * asked for on other textures: some GPUs compress those less then. */
    const other = otherGamma ? siblingFormat(format) : null;
    const texture = this.device.createTexture({
      size: [width, height, layers], format, usage, mipLevelCount: levels, viewFormats: other ? [other] : [],
    });
    const aspect: GPUTextureAspect = hasDepth(format) && hasStencil(format) ? "depth-only" : "all";
    return {
      texture, format, width, height, layers, levels, sampleType: sampleTypeOf(format), fallback,
      sampleView: texture.createView({ dimension: "2d-array", aspect }),
      renderView: render
        ? texture.createView({ dimension: "2d", baseArrayLayer: 0, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 })
        : null,
    };
  }

  /** Rebuilds `t`'s mip chain from level 0, in the encoder (after earlier
   * passes, before later ones). */
  private buildMips(t: Tex): void {
    for (const key of this.shadowHolds.keys()) this.shadowReleased.set(key, "mips");
    this.shadowHolds.clear();
    this.mipsStale.delete(t.texture);
    this.touched.add(t.texture);
    this.endPass("mips");
    const entries: GPUBindGroupLayoutEntry[] = [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
    ];
    const { pipeline, layout } = this.simplePipeline("mip", MIP_SHADER, t.format, 0xf, null, entries);
    const encoder = this.ensureEncoder();
    for (let layer = 0; layer < t.layers; layer++) {
      for (let level = 1; level < t.levels; level++) {
        const view = (mip: number): GPUTextureView => t.texture.createView({
          dimension: "2d", baseMipLevel: mip, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1,
        });
        const timestampWrites = this.passTimer?.writes(`mips ${t.width}x${t.height}`);
        const pass = encoder.beginRenderPass({
          colorAttachments: [{ view: view(level), loadOp: "clear", storeOp: "store" }],
          ...(timestampWrites ? { timestampWrites } : {}),
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, this.device.createBindGroup({ layout, entries: [{ binding: 0, resource: view(level - 1) }] }));
        pass.draw(3);
        pass.end();
        this.stats.passes++;
      }
    }
  }

  /** The format a texture asked for as `format` gets on this device. */
  private deviceFormat(format: GPUTextureFormat, usage: number): GPUTextureFormat {
    if (format === "rg11b10ufloat" && (usage & USAGE_RENDER) && !this.device.features.has("rg11b10ufloat-renderable")) return "rgba16float";
    if (NORM16_FORMATS.has(format) && !this.device.features.has("texture-formats-tier1")) return "rgba16float";
    if (format === "depth32float-stencil8" && !this.device.features.has("depth32float-stencil8")) return "depth24plus-stencil8";
    return format;
  }

  private textureCreate(v: DataView): void {
    const c = parseTextureCreate(v);
    let format = FORMATS[c.format] ?? null;
    if (!format) {
      this.warnOnce(`format ${c.format}`, `GPU texture format ${c.format} unknown`);
      return;
    }
    const asked = format;
    format = this.deviceFormat(asked, c.usage);
    const fallback = format !== asked;
    const old = this.textures.get(c.id);
    if (old) {
      this.pendingDestroy.push(old.texture);
      this.mipsStale.delete(old.texture);
    }
    this.pendingColor.delete(c.id);
    this.pendingDepth.delete(c.id);
    const width = Math.max(1, c.width), height = Math.max(1, c.height);
    const maxSize = this.device.limits.maxTextureDimension2D;
    if (width > maxSize || height > maxSize) { /* creating it would invalidate every command that binds it */
      this.warnOnce(`size ${width}x${height}`, `GPU texture ${width}x${height} exceeds the device's ${maxSize}`);
      return;
    }
    const maxLayers = this.device.limits.maxTextureArrayLayers;
    if (c.layers > maxLayers) {
      this.warnOnce(`layers ${c.layers}`, `GPU texture with ${c.layers} layers exceeds the device's ${maxLayers}`);
      return;
    }
    /* Mip chains: float formats the box filter can render (the producer
     * asks for them on sampled float textures), and any format gathered
     * from targets - those levels arrive by copies, version 12. */
    const levels = textureLevels(format, c.levels, width, height, (c.usage & USAGE_RENDER) !== 0);
    if (isCompressedFormat(format) && !this.device.features.has(format.startsWith("bc") ? "texture-compression-bc"
      : "texture-compression-astc")) {
      this.warnOnce(`format ${format}`, `GPU texture format ${format} needs a device feature this one lacks`);
      return;
    }
    if (this.textures.has(c.id)) this.textureDestroy(c.id); /* an id made again: the old texture goes */
    const t0 = performance.now();
    this.textures.set(c.id, this.makeTex(format, width, height, Math.max(1, c.layers), (c.usage & USAGE_RENDER) !== 0,
      fallback, levels));
    const took = performance.now() - t0;
    const made = `${c.id}(${format} ${width}x${height}x${Math.max(1, c.layers)} m${levels}${(c.usage & USAGE_RENDER) !== 0 ? " render" : ""})`;
    if (took > SLOW_PASS_END_MS && this.slowPassLogs++ < SLOW_PASS_LOGS) {
      this.host.log("warn", `[gpu] texture create took ${took.toFixed(0)} ms: ${made}; textures made before it: ${this.recentCreates.filter((t) => t).join(", ")}`);
    }
    this.recentCreates[this.recentCreateNext++ % RECENT_CREATES] = made;
    if ((c.usage & USAGE_RENDER) !== 0) this.renderCreates++;
  }

  /* ---- storage buffers and compute (stream version 6) ---- */

  private empty: GPUBuffer | null = null;
  /** The read-write storage bindings each compute shader declares. */
  private readonly computeWindows = new Map<number, number[]>();
  /** The storage textures each compute shader declares (version 34): binding and format. */
  private readonly computeImages = new Map<number, ReadonlyMap<number, string>>();
  /** Compute shaders that read the constant pool (stream output, version 30). */
  private readonly computePools = new Set<number>();
  /** The open compute pass: dispatches that follow each other share it. */
  private computePass: GPUComputePassEncoder | null = null;
  private computePassPipeline: GPUComputePipeline | null = null;
  private computePasses = 0; /* since the last memory report */
  /** The last bind group of a dispatch without textures, by compute shader. */
  private readonly computeGroups = new Map<number, { buffers: GPUBuffer[]; layout: GPUBindGroupLayout; group: GPUBindGroup }>();
  /** Stand-ins for windows a dispatch did not bind, one per binding (one
   * buffer may not back two writable bindings). */
  private readonly missingWindows = new Map<number, GPUBuffer>();
  /** A pulled draw with no mirror bound reads this from R (never, in fact). */
  private emptyStorage(): GPUBuffer {
    this.empty ??= this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    return this.empty;
  }

  private bufferCreate(id: number, bytes: number): void {
    const old = this.buffers.get(id);
    const made = this.device.createBuffer({
      size: Math.max(16, Math.ceil(bytes / 4) * 4),
      /* INDEX: the vertex pool also holds guest index buffers (DRAW_POOLED_INDICES). */
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | GPUBufferUsage.INDEX,
    });
    this.buffers.set(id, made);
    if (!old) return;
    /* Made again (a vertex pool that grew): it goes on with what it held.
     * Submitted at once, as an unordered write must not land before the copy. */
    this.pendingBufferDestroy.push(old);
    this.computeGroups.clear();
    this.endPass("buffer-grow");
    this.ensureEncoder().copyBufferToBuffer(old, 0, made, 0, Math.min(old.size, made.size));
    this.flush();
  }

  private bufferCopy(c: BufferCopy): void {
    const from = this.buffers.get(c.source), to = this.buffers.get(c.destination);
    if (!from || !to || c.sourceOffset + c.bytes > from.size || c.destinationOffset + c.bytes > to.size) {
      this.warnOnce("buffer copy", `buffer copy past an end, or with an unknown buffer (${c.source} -> ${c.destination}, ${c.bytes} bytes)`);
      return;
    }
    this.endPass("buffer-copy");
    this.ensureEncoder().copyBufferToBuffer(from, c.sourceOffset, to, c.destinationOffset, c.bytes);
    this.touchedBuffers.add(from); /* later writes to either go in after the copy */
    this.touchedBuffers.add(to);
  }

  private bufferDestroy(id: number): void {
    const b = this.buffers.get(id);
    if (!b) return;
    this.buffers.delete(id);
    this.computeGroups.clear();
    this.pendingBufferDestroy.push(b); /* pending commands may still use it */
  }

  private bufferWrite(v: DataView, payload: Uint8Array): void {
    const b = this.buffers.get(v.getUint32(0, true));
    if (!b) return;
    const offset = v.getUint32(4, true), bytes = v.getUint32(8, true);
    if (offset + bytes > b.size) {
      this.warnOnce(`buffer write ${b.size}`, `buffer write past the end (${offset}+${bytes} of ${b.size})`);
      return;
    }
    const unread = (v.getUint32(12, true) & BUFFER_WRITE_UNREAD) !== 0; /* none of them reads the bytes it changes */
    if (this.touchedBuffers.has(b) && !unread) {
      /* Earlier commands read the old contents: the new bytes go in by a
       * copy recorded after them (the vertex pool rewrites a page a few
       * times a frame; a submit for each doubled the submits). */
      if (this.encoder && this.writeStagingUsed + bytes <= WRITE_STAGING_BYTES &&
          !(globalThis as { NO_WRITE_STAGING?: boolean }).NO_WRITE_STAGING) {
        this.endPass("buffer-write");
        this.writeBuffer(this.writeStaging, this.writeStagingUsed, payload, BUFFER_WRITE_BYTES, bytes);
        this.encoder.copyBufferToBuffer(this.writeStaging, this.writeStagingUsed, b, offset, bytes);
        this.writeStagingUsed += bytes;
        this.bufferBytes += bytes;
        return;
      }
      this.flush();
    }
    this.writeBuffer(b, offset, payload, BUFFER_WRITE_BYTES, bytes);
    this.bufferBytes += bytes;
  }

  /** Texture `id` as a dispatch stores into it: made again with that usage
   * the first time (asked for on every target, some GPUs would compress
   * those less), its texels taken along. */
  private storable(id: number): Tex | null {
    const t = this.textures.get(id);
    if (!t || !t.renderView || t.levels !== 1) return null;
    this.materialize(id);
    if ((t.texture.usage & GPUTextureUsage.STORAGE_BINDING) !== 0) return t;
    const made = this.makeTex(t.format, t.width, t.height, t.layers, true, t.fallback, 1, true, true);
    this.endPass("image");
    this.ensureEncoder().copyTextureToTexture({ texture: t.texture }, { texture: made.texture }, [t.width, t.height, t.layers]);
    this.touched.add(t.texture);
    this.touched.add(made.texture);
    this.pendingDestroy.push(t.texture);
    this.textures.set(id, made);
    return made;
  }

  private compute(v: DataView, payload: Uint8Array): void {
    const c = parseCompute(v);
    const hash = this.shaderHashes.get(c.shaderId);
    if (hash === undefined) {
      this.warnOnce(`shader ${c.shaderId}`, `dispatch with unknown shader ${c.shaderId}`);
      return;
    }
    let at = COMPUTE_BYTES;
    let data: Uint8Array | null = null;
    const windows: { binding: number; buffer: GPUBuffer }[] = [];
    const textureIds: number[] = [];
    const filtered: Filter[] = [];
    const flags: number[] = []; /* BIND_* of each texture */
    const samplerStates = new Map<number, number>();
    const images: { readonly binding: number; readonly id: number; readonly slices: readonly number[] }[] = [];
    for (let i = 0; i < c.bindingCount; i++) {
      const kind = v.getUint32(at, true);
      const binding = v.getUint32(at + 4, true);
      const bytes = v.getUint32(at + 8, true);
      const id = v.getUint32(at + 12, true);
      at += BINDING_BYTES;
      if (kind === BIND_DATA) {
        data = payload.subarray(at, at + bytes);
        at += bytes;
      } else if (kind === BIND_STORE) {
        images.push({ binding, id, slices: Array.from({ length: bytes / 4 }, (_, k) => v.getUint32(at + 4 * k, true)) });
        at += bytes;
      } else if (kind === BIND_BUFFER) {
        const buffer = this.buffers.get(id);
        if (!buffer) {
          this.warnOnce(`buffer ${id}`, `dispatch binds unknown buffer ${id}`);
          return;
        }
        windows.push({ binding, buffer });
      } else if (kind === BIND_TEXTURE) {
        textureIds.push(id);
        filtered.push(filterOf(bytes));
        flags.push(bytes);
      } else if (kind === BIND_SAMPLER) {
        samplerStates.set(binding, id);
      }
    }
    /* Textures it samples, as a draw's (textureBinding, samplers after the base ones). */
    const textures: Tex[] = [];
    for (const id of textureIds) {
      const t = this.textures.get(id);
      if (!t) {
        this.warnOnce(`texture ${id}`, `dispatch samples unknown texture ${id}`);
        return;
      }
      if (this.mipsStale.has(t.texture)) this.buildMips(t);
      this.materialize(id);
      this.touched.add(t.texture);
      const bound = this.boundAs(t, filtered[textures.length] ?? "", flags[textures.length] ?? 0);
      if (!bound) return;
      textures.push(bound);
    }
    const kinds = textures.map((t, i) => filtered[i] || t.sampleType);
    /* The images it stores to, each in the format the shader names. */
    const stored: { readonly binding: number; readonly tex: Tex }[] = [];
    const declared = this.computeImages.get(c.shaderId);
    for (const image of images) {
      const format = declared?.get(image.binding);
      if (format === undefined) continue; /* a store the program never reaches */
      const tex = this.storable(image.id);
      if (!tex || tex.format !== format) {
        this.warnOnce(`image ${c.shaderId}:${image.binding}`,
          `dispatch of shader ${c.shaderId} stores ${format} into texture ${image.id} (${tex?.format ?? "none"})`);
        return;
      }
      this.releaseShadowHolds(image.id, "image");
      stored.push({ binding: image.binding, tex });
    }
    if (stored.length !== (declared?.size ?? 0)) {
      this.warnOnce(`images ${c.shaderId}`, `dispatch of shader ${c.shaderId} binds ${stored.length} of its ${declared?.size ?? 0} images`);
      return;
    }
    /* A window the shader declares but the dispatch does not bind would
     * fail the pipeline - and with it every command buffer using it (a
     * whole frame, black). Bind an empty stand-in and say so once. */
    for (const binding of this.computeWindows.get(c.shaderId) ?? []) {
      if (windows.some((w) => w.binding === binding)) continue;
      this.warnOnce(`window ${c.shaderId}:${binding}`, `dispatch of shader ${c.shaderId} binds no buffer at ${binding}`);
      let stand = this.missingWindows.get(binding);
      if (!stand) {
        stand = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
        this.missingWindows.set(binding, stand);
      }
      windows.push({ binding, buffer: stand });
    }
    windows.sort((a, b) => a.binding - b.binding);
    const pooled = this.computePools.has(c.shaderId);
    const key = `cs:${c.shaderId}:${windows.map((w) => w.binding).join(",")}:${kinds.join(",")}`; /* (its text names its images) */
    let cached = this.computePipelines.get(key);
    if (!cached) {
      const entries: GPUBindGroupLayoutEntry[] = [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage", hasDynamicOffset: true } },
        ...windows.map((w) => ({ binding: w.binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" as const } })),
      ];
      if (pooled) entries.push({ binding: POOL_BINDING, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } });
      kinds.forEach((kind, i) => {
        entries.push({ binding: textureBinding(i), visibility: GPUShaderStage.COMPUTE, texture: textureLayout(kind) });
        if (hwFiltered(kind)) entries.push({ binding: 1 + BASE_TEXTURES + i, visibility: GPUShaderStage.COMPUTE, sampler: { type: "filtering" } });
      });
      for (const s of stored) {
        entries.push({ binding: s.binding, visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: "write-only", format: s.tex.format, viewDimension: "2d-array" } });
      }
      const layout = this.device.createBindGroupLayout({ entries });
      const pipeline = this.watched(`compute program ${hash.slice(0, 8)}`, () => this.device.createComputePipeline({
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module: this.moduleFor(hash), entryPoint: "cs" },
      }));
      cached = { pipeline, layout };
      this.computePipelines.set(key, cached);
      this.stats.pipelines++;
      this.newPipelines++;
    }
    if (Math.ceil(this.dataUsed / DATA_ALIGN) * DATA_ALIGN + Math.max(data?.byteLength ?? 0, DATA_WINDOW_BYTES) > DATA_BUFFER_BYTES) {
      this.flush();
      for (const id of textureIds) { /* the new commands sample them (its buffers are noted below) */
        const t = this.textures.get(id);
        if (t) this.touched.add(t.texture);
      }
    }
    for (const s of stored) this.touched.add(s.tex.texture);
    const dataOffset = this.stageData(data ?? new Uint8Array(16), DATA_WINDOW_BYTES);
    if (this.pass) this.endPass("compute");
    /* Stream output is hundreds of dispatches a frame of a few programs, one
     * after another, on the same buffers: they share a pass and a bind group. */
    const buffers = [this.dataBuffer, ...windows.map((w) => w.buffer)];
    const shared = !textures.length && !stored.length; /* the buffers alone tell its bind group */
    const held = shared ? this.computeGroups.get(c.shaderId) : undefined;
    let group = held && held.layout === cached.layout && held.buffers.length === buffers.length &&
      held.buffers.every((b, i) => b === buffers[i]) ? held.group : null;
    if (!group) {
      group = this.device.createBindGroup({
        layout: cached.layout,
        entries: [
          { binding: 0, resource: { buffer: this.dataBuffer, offset: 0, size: DATA_WINDOW_BYTES } },
          ...windows.map((w) => ({ binding: w.binding, resource: { buffer: w.buffer } })),
          ...(pooled ? [{ binding: POOL_BINDING, resource: { buffer: this.pool } }] : []),
          ...textures.map((t, i) => ({ binding: textureBinding(i), resource: t.sampleView })),
          ...[...samplerStates].map(([binding, state]) => ({ binding, resource: this.sampler(state) })),
          ...stored.map((s) => ({ binding: s.binding, resource: s.tex.sampleView })),
        ],
      });
      this.bindGroupsMade++;
      if (shared) this.computeGroups.set(c.shaderId, { buffers, layout: cached.layout, group });
    }
    const timestampWrites = this.passTimer?.writes(`cs ${c.shaderId} ${c.grid.join("x")}`);
    if (timestampWrites) this.endComputePass(); /* timed one by one */
    if (!this.computePass) {
      this.computePass = this.ensureEncoder().beginComputePass(timestampWrites ? { timestampWrites } : undefined);
      this.computePassPipeline = null;
      this.computePasses++;
    }
    if (this.computePassPipeline !== cached.pipeline) {
      this.computePass.setPipeline(cached.pipeline);
      this.computePassPipeline = cached.pipeline;
    }
    this.computePass.setBindGroup(0, group, [dataOffset]);
    this.computePass.dispatchWorkgroups(c.grid[0], c.grid[1], c.grid[2]);
    if (timestampWrites) this.endComputePass();
    for (const w of windows) this.touchedBuffers.add(w.buffer);
    this.stats.dispatches++;
    for (const image of images) this.giveSlices(image.id, image.slices);
  }

  /** After a dispatch: each layer of image `id` to the render target that
   * is that slice of it. */
  private giveSlices(id: number, slices: readonly number[]): void {
    const from = this.textures.get(id);
    if (!from || !slices.length) return;
    this.endPass("image");
    for (const [layer, slice] of slices.entries()) {
      const to = this.textures.get(slice);
      if (!to || to.format !== from.format || to.width !== from.width || to.height !== from.height || layer >= from.layers) {
        this.warnOnce(`slice ${from.format}->${to?.format}`, `slice ${layer} of image ${id} has no ${from.format} ${from.width}x${from.height} target`);
        continue;
      }
      this.pendingColor.delete(slice); /* a clear it never saw: every texel comes from the image */
      this.releaseShadowHolds(slice, "image");
      this.touched.add(to.texture);
      this.ensureEncoder().copyTextureToTexture({ texture: from.texture, origin: { x: 0, y: 0, z: layer } }, { texture: to.texture },
        [from.width, from.height, 1]);
    }
  }

  private textureDestroy(id: number): void {
    const t = this.textures.get(id);
    this.destroysSeen++;
    if (!t) { this.unknownDestroys++; return; }
    if (t.renderView) this.renderDestroys++;
    if (this.depthProxies.size) this.dropDepthProxies(id);
    if (this.colorProxies.size) this.dropColorProxies(id);
    this.textures.delete(id);
    this.mipsStale.delete(t.texture);
    this.pendingColor.delete(id);
    this.pendingDepth.delete(id);
    this.clearedAt.delete(id);
    this.drawnAt.delete(id);
    this.drawnHistory.delete(id);
    this.pendingDestroy.push(t.texture);
  }

  /** Version 11: `srcId`'s texels into `dstId` bit for bit - a render
   * target re-described over the same bytes in another format, which
   * starts from what the old view left there (through a buffer: texture
   * copies keep the format). */
  private textureReinterpret(srcId: number, dstId: number): void {
    const src = this.textures.get(srcId), dst = this.textures.get(dstId);
    if (!src || !dst || src.fallback || dst.fallback || src.width !== dst.width || src.height !== dst.height ||
        isDepthFormat(src.format) || isDepthFormat(dst.format) || texelBytes(src.format) !== texelBytes(dst.format)) {
      this.warnOnce(`reinterpret ${src?.format}->${dst?.format}`,
        `GPU reinterpret ${src?.format ?? "?"} -> ${dst?.format ?? "?"} not supported`);
      return;
    }
    this.materialize(srcId);
    this.endPass("copy");
    const bytesPerRow = Math.ceil((src.width * texelBytes(src.format)) / COPY_ROW_ALIGN) * COPY_ROW_ALIGN;
    const size = bytesPerRow * src.height;
    const buffer = this.copyBuffer(size);
    const encoder = this.ensureEncoder();
    encoder.copyTextureToBuffer({ texture: src.texture }, { buffer, bytesPerRow }, [src.width, src.height, 1]);
    encoder.copyBufferToTexture({ buffer, bytesPerRow }, { texture: dst.texture }, [src.width, src.height, 1]);
    this.touched.add(src.texture);
    this.touched.add(dst.texture);
    this.stats.copies++;
  }

  /** The buffer texels pass through between two textures, or while a
   * program stores to an image: at least `size` bytes. */
  private copyBuffer(size: number): GPUBuffer {
    if (!this.reinterpretBuffer || this.reinterpretBuffer.size < size) {
      if (this.reinterpretBuffer) this.pendingBufferDestroy.push(this.reinterpretBuffer);
      this.reinterpretBuffer = this.device.createBuffer({
        size, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE,
      });
    }
    return this.reinterpretBuffer;
  }

  private textureWrite(v: DataView, payload: Uint8Array): void {
    const w = parseTextureWrite(v);
    const t = this.textures.get(w.id);
    if (!t || t.fallback || isDepthFormat(t.format)) return;
    this.materialize(w.id);
    if (this.touched.has(t.texture)) this.flush(); /* earlier commands use the old contents */
    this.device.queue.writeTexture(
      { texture: t.texture, origin: { x: w.x, y: w.y, z: w.layer } },
      payload.subarray(TEXTURE_WRITE_BYTES, TEXTURE_WRITE_BYTES + w.dataBytes),
      { bytesPerRow: w.bytesPerRow, rowsPerImage: w.height },
      { width: w.width, height: w.height, depthOrArrayLayers: 1 },
    );
    this.uploadedBytes += w.dataBytes;
    if (t.levels > 1 && buildsMips(t.format)) this.mipsStale.add(t.texture); /* others' levels are copies */
  }

  /** One mip level of a block-compressed texture, as it is (no mips are
   * built from it: every level arrives). */
  private textureWriteLevel(v: DataView, payload: Uint8Array): void {
    const w = parseTextureWriteLevel(v);
    const t = this.textures.get(w.id);
    if (!t || w.level >= t.levels) return;
    this.materialize(w.id);
    if (this.touched.has(t.texture)) this.flush();
    this.device.queue.writeTexture(
      { texture: t.texture, mipLevel: w.level, origin: { x: 0, y: w.y, z: w.layer } },
      payload.subarray(TEXTURE_WRITE_LEVEL_BYTES, TEXTURE_WRITE_LEVEL_BYTES + w.dataBytes),
      { bytesPerRow: w.bytesPerRow },
      { width: w.width, height: w.height, depthOrArrayLayers: 1 },
    );
    this.uploadedBytes += w.dataBytes;
  }

  /** A shader record's WGSL, as it is compiled (debug switches applied). */
  private shaderCode(v: DataView, payload: Uint8Array): string {
    const id = v.getUint32(0, true);
    const bytes = v.getUint32(4, true);
    let code = new TextDecoder().decode(payload.slice(8, 8 + bytes));
    if ((globalThis as { TRIVIAL_SHADERS?: boolean }).TRIVIAL_SHADERS) {
      code = code.replace(/@fragment fn fs\((.*?)\)( -> FOut)? \{[\s\S]*$/, (_m, args: string, ret: string | undefined) =>
        ret ? `@fragment fn fs(${args}) -> FOut { var fo: FOut; return fo; }` : `@fragment fn fs(${args}) { }`);
    }
    if ((globalThis as { SOLID_SHADERS?: number[] }).SOLID_SHADERS?.includes(id) && !code.includes("@builtin(frag_depth)")) {
      code = code.replace(/@fragment fn fs\((.*)\) -> FOut \{[\s\S]*$/, (_m, args: string) =>
        `@fragment fn fs(${args}) -> FOut { var fo: FOut; fo.c0 = vec4<f32>(1.0, 0.0, 1.0, 1.0); return fo; }`);
    }
    if ((globalThis as { DISCARD_SHADERS?: number[] }).DISCARD_SHADERS?.includes(id) && !code.includes("@builtin(frag_depth)")) {
      code = code.replace(/@fragment fn fs\((.*)\) -> FOut \{[\s\S]*$/, (_m, args: string) =>
        `@fragment fn fs(${args}) -> FOut { var fo: FOut; discard; return fo; }`);
    }
    const salt = (globalThis as { SHADER_SALT?: number }).SHADER_SALT;
    if (salt) {
      /* The vertex stage's branch reads a private variable, not D: a
       * module's own pass-through vs has no D in its layout (binding 0 is
       * fragment-only without a GPU vertex stage), and reading it there
       * made the pipeline invalid - every salted command buffer with one
       * was dropped (5146 in one Tears of the Kingdom run). */
      code = code.replace(/(@fragment fn fs\([^{]*\{\n)/, `$1  if (D[${SALT_WORD}u] == ${SALT_BASE + salt}u) { discard; }\n`)
        .replace(/(@vertex fn vs\([^{]*-> VOut \{\n)/, `$1  if (vsalt == ${SALT_BASE + salt}u) { return VOut(); }\n`);
      /* After the directives (enable subgroups; ...), which come first. */
      if (code.includes("vsalt")) code = code.replace(/^((?:(?:enable|diagnostic|requires)[^\n]*\n)*)/, "$1var<private> vsalt: u32 = 0u;\n");
    }
    return code;
  }

  /** Keeps WGSL `code` for its modules (one text per hash). */
  private noteCode(hash: string, code: string): void {
    if (this.codeByHash.has(hash)) return;
    this.codeByHash.set(hash, code);
    this.shaderBytes += code.length;
  }

  /** The module of the WGSL text `hash` names, made again if it was dropped. */
  private moduleFor(hash: string): GPUShaderModule {
    let module = this.liveModules.get(hash);
    if (module) {
      this.liveModules.delete(hash); /* most recently used last */
    } else {
      const code = this.codeByHash.get(hash);
      if (code === undefined) throw new Error(`no shader text ${hash}`);
      module = this.device.createShaderModule({ code });
      this.newModules++;
      this.largestNewModule = Math.max(this.largestNewModule, code.length);
      if (this.madeModules.has(hash)) this.stats.modulesRemade++;
      else this.madeModules.add(hash);
      if (this.liveModules.size >= LIVE_MODULE_LIMIT) {
        const oldest = this.liveModules.keys().next();
        if (!oldest.done) this.liveModules.delete(oldest.value);
      }
    }
    this.liveModules.set(hash, module);
    return module;
  }

  private shader(v: DataView, payload: Uint8Array): void {
    const id = v.getUint32(0, true);
    /* Debugging (replay-gpu-stream.mjs PATCH_SHADER, ?patchshader=): text substitutions ("|||"-separated
     * pairs) in one program - by id, or each whose text contains `contains` - e.g. to output intermediate
     * registers. */
    const patch = (globalThis as {
      PATCH_SHADER?: {
        id?: number; ids?: readonly number[]; contains?: string; find: string; replace: string; tag?: string;
      };
    }).PATCH_SHADER;
    const text = this.shaderCode(v, payload);
    const patched = patch !== undefined &&
      (patch.id === id || (patch.ids?.includes(id) ?? false) || (!!patch.contains && text.includes(patch.contains)));
    /* `tag` (PATCH_TAG): every occurrence of that text gets "dbg_tag = N.0; " in front, N counting from 1 -
     * which of several assignments last ran (declare dbg_tag through a find/replace). */
    let tags = 0;
    const tagged = patched && patch.tag ? text.split(patch.tag).reduce((c, part) => `${c}dbg_tag = ${++tags}.0; ${patch.tag}${part}`) : text;
    const finds = patched ? patch.find.split("|||") : [];
    const replaces = patch?.replace.split("|||") ?? [];
    const code = finds.reduce((c, f, k) => c.replace(f, replaces[k] ?? ""), tagged);
    if (patched && patch.contains) this.host.log("warn", `[gpu] shader ${id} patched (?patchshader)`);
    if ((globalThis as { PRINT_SHADER?: number }).PRINT_SHADER === id) console.log(`shader ${id}:\n${code}`);
    const hash = wgslHash(code);
    this.noteCode(hash, code);
    this.shaderHashes.set(id, hash);
    this.shaderSerials.set(id, ++this.shaderSerial);
    const windows = [...code.matchAll(/@binding\((\d+)\) var<storage, read_write>/g)].map((m) => Number(m[1]));
    if (code.includes("@builtin(frag_depth)")) this.writesFragDepth.add(id);
    else this.writesFragDepth.delete(id);
    if (windows.length) this.computeWindows.set(id, windows);
    else this.computeWindows.delete(id);
    const images = new Map([...code.matchAll(/@binding\((\d+)\) var image\d+: texture_storage_2d_array<(\w+), write>/g)]
      .map((m) => [Number(m[1]), m[2] ?? ""] as const));
    if (images.size) this.computeImages.set(id, images);
    else this.computeImages.delete(id);
    if (code.includes("@compute") && code.includes(`@binding(${POOL_BINDING}) var<storage, read> P`)) this.computePools.add(id);
    else this.computePools.delete(id);
    this.cacheStore?.recordShader(hash, code);
  }

  /* ---- persistent pipeline cache (shader-cache.ts) ---- */

  /** Another game starts: what it compiles is not the last one's. */
  detachPersistentCache(): void {
    this.cacheStore = null;
  }

  /** From now on, new shaders and pipelines are recorded in `store`; the
   * ones it already holds are built in the background, newest first, so
   * they are ready before the title draws with them. */
  usePersistentCache(store: ShaderCacheStore, contents: CacheContents): Promise<void> {
    this.cacheStore = store;
    const moduleFor = (hash: string): GPUShaderModule | undefined => {
      const code = contents.shaders.get(hash);
      if (code !== undefined) this.noteCode(hash, code);
      return this.codeByHash.has(hash) ? this.moduleFor(hash) : undefined;
    };
    const build = (spec: CacheContents["pipelines"][number]): void => {
      const key = specKey(spec);
      if (this.pipelines.has(key)) return;
      const module = moduleFor(spec.wgsl);
      const vsModule = spec.vs ? moduleFor(spec.vs.wgsl) : module;
      if (!module || !vsModule) return;
      const { desc, layout } = this.pipelineDescriptor(spec, module, vsModule);
      this.device.pushErrorScope("validation");
      this.device.pushErrorScope("internal");
      this.admitPipeline(key, { pipeline: this.device.createRenderPipeline(desc), layout });
      this.stats.prewarmed++;
      void this.device.popErrorScope().then((error) => {
        if (error) this.refuse(key, spec.wgsl, spec.vs?.wgsl ?? "", error.message);
      });
      void this.device.popErrorScope().then((error) => {
        if (!error) return;
        const p = this.pipelines.get(key);
        if (p) p.evicted = true;
        this.pipelines.delete(key); /* not valid here (another adapter's formats): built on demand */
        this.helperRefused++;
        if (this.helperRefused <= HELPER_REFUSALS_LOGGED) {
          this.host.log("warn", `[gpu] a cached pipeline is not valid here, built again on demand: ${error.message.split("\n")[0] ?? ""}`);
        }
      });
    };
    /* Synchronous creation, a batch at a time so the stream keeps
     * moving: createRenderPipelineAsync took Chrome's GPU
     * process down (exit code 5) in about one SSBU boot in three with a
     * full cache, all at once or four at a time. */
    /* The newest only: Chrome's GPU process fell over near 1,900 live
     * pipelines (and 2,000 modules), which a cache of every SSBU stage and
     * menu ever seen reaches during boot. */
    /* Newest (most recently used) first: when the system's cache is warm
     * for only some of them, those are the ones the last session drew. */
    const wanted = contents.pipelines.slice(-PREWARM_MAX).reverse();
    /* With the system's Metal cache cold (after a Chrome or macOS update)
     * every cached pipeline is compiled again, one after another in
     * Chrome's GPU process, and frames wait behind them:
     * Tears of the Kingdom's 584 stalled the M1 for 227 s before its first
     * frame. The rate tells which case this is; a cold cache stops the
     * prewarm and the rest are built when scenes ask (look-ahead). Building
     * the rest asynchronously, one at a time, was tried and was worse:
     * the title's first frame waited 224 s behind them. */
    return (async (): Promise<void> => {
      let windowStart = performance.now();
      let windowFirst = 0;
      for (let next = 0; next < wanted.length;) {
        if (this.cacheStore !== store) return; /* another game started */
        const end = Math.min(next + PREWARM_BATCH, wanted.length);
        for (; next < end; next++) build(wanted[next]!);
        await this.device.queue.onSubmittedWorkDone();
        const elapsed = performance.now() - windowStart;
        if (elapsed < PREWARM_WINDOW_MS) continue;
        const rate = ((next - windowFirst) * 1000) / elapsed;
        windowStart = performance.now();
        windowFirst = next;
        if (rate < PREWARM_MIN_RATE) {
          this.host.log("info", `shader cache: the system's shader cache is cold; ${wanted.length - next} pipeline(s) left to build on demand`);
          return;
        }
      }
    })();
  }

  /* ---- pipelines built ahead of their draws ---- */

  /** Reads the records the executor has yet to reach - stream offsets
   * [`read`, `write`) of the ring at `ringBase` - and starts building the
   * pipelines their draws will ask for: several build at once, where draws
   * that ask one by one each wait out the GPU's compiler (AHEAD_IN_FLIGHT).
   * Only draws with a shader defined in those records are looked at, so a
   * settled scene costs a walk over the record headers. A wrong guess
   * (the state it was made from changed before the draw) wastes one build;
   * a draw whose pipeline is not ready waits for it (execute()). */
  scanAhead(buffer: ArrayBufferLike, ringBase: number, capacity: number, read: number, write: number): void {
    if (read >= this.aheadAt) { /* caught up: the executor's own state is the stream's */
      this.aheadAt = read;
      this.aheadTextures.clear();
    }
    if (this.aheadTextures.size > AHEAD_STATE_LIMIT) this.aheadTextures.clear();
    if (!this.aheadRing || this.aheadRing.buffer !== buffer) this.aheadRing = new DataView(buffer);
    const ring = this.aheadRing;
    let at = this.aheadAt;
    while (at < write) {
      const record = ringBase + (at % capacity);
      const type = ring.getUint32(record, true);
      const size = ring.getUint32(record + 4, true);
      const body = record + 8;
      if (type === REC_DRAW) {
        if (this.aheadShaders.size && this.aheadPending.size < AHEAD_PENDING_LIMIT) {
          const fs = this.aheadShaders.get(ring.getUint32(body + DRAW_SHADER_AT, true));
          const vs = this.aheadShaders.get(ring.getUint32(body + DRAW_VS_SHADER_AT, true));
          if ((fs && fs.draws > 0) || (vs && vs.draws > 0)) {
            if (fs) fs.draws--;
            if (vs) vs.draws--;
            const payload = new Uint8Array(buffer, body, size - 8);
            this.predictDraw(new DataView(buffer, body, size - 8), payload);
          }
        }
      } else if (type === REC_SHADER) {
        const payload = new Uint8Array(buffer, body, size - 8);
        const view = new DataView(buffer, body, size - 8);
        const id = view.getUint32(0, true);
        const code = this.shaderCode(view, payload);
        const hash = wgslHash(code);
        this.aheadShaders.delete(id); /* newest last: the order they are dropped in */
        this.noteCode(hash, code);
        this.aheadShaders.set(id, { hash, present: this.aheadPresents, draws: AHEAD_SHADER_DRAWS });
      } else if (type === REC_TEXTURE_CREATE) {
        const c = parseTextureCreate(new DataView(buffer, body, size - 8));
        const asked = FORMATS[c.format];
        const format = asked ? this.deviceFormat(asked, c.usage) : null;
        this.aheadTextures.set(c.id, format ? { format, sampleType: sampleTypeOf(format), render: (c.usage & USAGE_RENDER) !== 0 } : null);
      } else if (type === REC_TEXTURE_DESTROY) {
        this.aheadTextures.set(ring.getUint32(body, true), null);
      } else if (type === REC_PRESENT) {
        this.aheadPresents++;
        for (const [id, s] of this.aheadShaders) {
          if (s.present + AHEAD_SHADER_PRESENTS > this.aheadPresents) break;
          this.aheadShaders.delete(id);
        }
      }
      at += size;
    }
    this.aheadAt = at;
  }

  /** Time the stream stood still for a pipeline being built ahead (the log's). */
  noteAheadWait(ms: number): void { this.aheadWaitMs += ms; }

  /** `t` as its stencil (a BIND_STENCIL binding): a stencil-only view,
   * sampled as uint. A texture with no stencil stays itself. */
  private stencilOf(t: Tex): Tex {
    if (!hasStencil(t.format) || !hasDepth(t.format)) return t;
    let s = this.stencilViews.get(t);
    if (!s) {
      s = { ...t, sampleType: "uint", sampleView: t.texture.createView({ dimension: "2d-array", aspect: "stencil-only" }) };
      this.stencilViews.set(t, s);
    }
    return s;
  }

  /** `t` with the other sRGB conversion (a BIND_OTHER_GAMMA binding): a
   * view of its sibling format. A texture without one stays itself. */
  private gammaOf(t: Tex): Tex {
    const format = siblingFormat(t.format);
    if (!format) return t;
    let g = this.gammaViews.get(t);
    if (!g) {
      g = { ...t, format, sampleView: t.texture.createView({ dimension: "2d-array", format,
        usage: GPUTextureUsage.TEXTURE_BINDING }) }; /* (an sRGB view of a storage texture may not be for storing) */
      this.gammaViews.set(t, g);
    }
    return g;
  }

  /** `t` as a cube map, or an array of them (a BIND_CUBE binding); null
   * where it has no such view (the producer binds only textures that do:
   * the view would be an error, and the frame's commands lost with it). */
  private cubeOf(t: Tex, array: boolean): Tex | null {
    const views = array ? this.cubeArrayViews : this.cubeViews;
    let c = views.get(t);
    if (!c) {
      if (t.layers < CUBE_FACES || t.width !== t.height) return null;
      c = { ...t, sampleView: t.texture.createView(array
        ? { format: t.format, dimension: "cube-array", arrayLayerCount: t.layers - t.layers % CUBE_FACES }
        : { format: t.format, dimension: "cube", arrayLayerCount: CUBE_FACES }) };
      views.set(t, c);
    }
    return c;
  }

  /** The view of `of` that `filter` and the binding's `flags` ask for;
   * null: none, said once. */
  private boundAs(of: Tex, filter: Filter, flags: number): Tex | null {
    const t = (flags & BIND_OTHER_GAMMA) !== 0 ? this.gammaOf(of) : of;
    if (filter !== "C" && filter !== "A") return (flags & BIND_STENCIL) !== 0 ? this.stencilOf(t) : t;
    const c = this.cubeOf(t, filter === "A");
    if (!c) this.warnOnce(`cube ${t.format} ${t.width}x${t.height}x${t.layers}`,
      `[gpu] skipped: samples a ${t.format} ${t.width}x${t.height} texture of ${t.layers} layers as a cube map`);
    return c;
  }

  /** Texture `id` as the scan knows it (undefined: no such texture). */
  private aheadKind(id: number): TexKind | undefined {
    const ahead = this.aheadTextures.get(id);
    if (ahead !== undefined) return ahead ?? undefined;
    const t = this.textures.get(id);
    return t ? { format: t.format, sampleType: t.sampleType, render: t.renderView !== null } : undefined;
  }

  /** Starts on the pipeline the draw record `v` will ask for, as draw()
   * and drawSpec() would name it once the records before it have run. */
  private predictDraw(v: DataView, payload: Uint8Array): void {
    const d = parseDrawInto(v, this.aheadScratch);
    const fs = this.aheadShaders.get(d.shaderId), vs = d.vsShaderId ? this.aheadShaders.get(d.vsShaderId) : undefined;
    const wgsl = fs?.hash ?? this.shaderHashes.get(d.shaderId);
    const vsWgsl = d.vsShaderId ? vs?.hash ?? this.shaderHashes.get(d.vsShaderId) : "";
    if (wgsl === undefined || vsWgsl === undefined) return;
    const textures: TexKind[] = [], filtered: Filter[] = [];
    const windows: { readonly binding: number; readonly writable: boolean }[] = [];
    let at = DRAW_BYTES;
    for (let i = 0; i < d.bindingCount && at + BINDING_BYTES <= payload.byteLength; i++) {
      const kind = v.getUint32(at, true);
      const binding = v.getUint32(at + 4, true);
      const bytes = v.getUint32(at + 8, true);
      const texture = v.getUint32(at + 12, true);
      at += BINDING_BYTES;
      if (kind === BIND_DATA) {
        at += bytes;
      } else if (kind === BIND_TEXTURE) {
        const t = this.aheadKind(texture);
        if (!t) return;
        textures.push((bytes & BIND_STENCIL) !== 0 && hasStencil(t.format) ? { ...t, sampleType: "uint" } : t);
        filtered.push(filterOf(bytes));
      } else if (kind === BIND_BUFFER && binding !== VS_RESIDENT_BINDING) {
        windows.push({ binding, writable: (bytes & BIND_WRITABLE) !== 0 });
      } else if (kind === BIND_IMAGE) {
        windows.push({ binding, writable: true });
      }
    }
    const attachment = (id: number): GPUTextureFormat | null => {
      const t = id ? this.aheadKind(id) : undefined;
      return t?.render ? t.format : null;
    };
    const spec = this.specOf(d, wgsl, vsWgsl, textures, filtered, d.targets.map((t) => attachment(t.id)),
      attachment(d.depthId) ?? undefined, windows);
    const key = specKey(spec);
    if (this.pipelines.has(key) || this.aheadPending.has(key)) return;
    this.buildAhead(key, spec, wgsl, vsWgsl);
  }

  /** Builds pipeline `key` in the background (AHEAD_IN_FLIGHT at a time);
   * its draws find it in `pipelines` once built. */
  private buildAhead(key: string, spec: PipelineSpec, wgsl: string, vsWgsl: string): void {
    const built = this.aheadSlot().then(() => {
      const module = this.moduleFor(wgsl);
      const { desc, layout } = this.pipelineDescriptor(spec, module, vsWgsl ? this.moduleFor(vsWgsl) : module);
      /* Chrome on macOS 13 resolved an M1 Metal compiler failure with an
       * invalid pipeline (the error uncaptured): the scopes catch that. */
      this.device.pushErrorScope("validation");
      this.device.pushErrorScope("internal");
      const made = this.device.createRenderPipelineAsync(desc);
      const errors = Promise.all([this.device.popErrorScope(), this.device.popErrorScope()]);
      return Promise.all([made, errors]).then(([pipeline, [internal, validation]]) => {
        const error = internal ?? validation;
        if (error) {
          this.refuse(key, wgsl, vsWgsl, error.message);
          return;
        }
        this.admitPipeline(key, { pipeline, layout });
        this.stats.pipelines++;
        this.stats.ahead++;
        this.newPipelines++;
        this.aheadBuilt++;
      }, (error: unknown) => this.refuse(key, wgsl, vsWgsl, error instanceof Error ? error.message : String(error)));
    }).catch(() => undefined) /* no module: the draw builds it, and the device says why */
      .then(() => {
        this.aheadPending.delete(key);
        this.aheadRelease();
      });
    this.aheadPending.set(key, built);
  }

  /** The texture declarations of program `hash` (parsed once). */
  private texturesDeclared(hash: string | undefined): readonly string[] {
    if (!hash) return [];
    let types = this.declaredTextures.get(hash);
    if (!types) {
      const found: string[] = [];
      const code = this.codeByHash.get(hash) ?? "";
      for (const m of code.matchAll(/var T(\d+): texture_(?:2d_array|cube|cube_array)<(u32|i32|f32)>/g)) found[Number(m[1])] = m[2] as string;
      types = found;
      this.declaredTextures.set(hash, types);
    }
    return types;
  }

  /** A description of the first texture whose sample type a program of draw
   * `d` declares otherwise, or null when all match. */
  private textureTypeMismatch(d: Draw, textures: readonly Tex[], ids: readonly number[]): string | null {
    const programs = [this.shaderHashes.get(d.shaderId), d.vsShaderId ? this.shaderHashes.get(d.vsShaderId) : undefined];
    for (const hash of programs) {
      const declared = this.texturesDeclared(hash);
      for (let i = 0; i < textures.length; i++) {
        const want = declared[i];
        const t = textures[i];
        if (!want || !t) continue;
        const have = t.sampleType === "uint" ? "u32" : t.sampleType === "sint" ? "i32" : "f32";
        if (have !== want) {
          return `${hash === programs[0] ? "pixel" : "vertex"} program declares texture ${i} ${want}, ` +
            `bound texture ${ids[i] ?? "?"} is ${t.format} ${t.width}x${t.height}`;
        }
      }
    }
    return null;
  }

  /** Pipeline `key` is not valid on this device: its draws are skipped from
   * now on. Each refusal is logged with the device's message, the first also
   * with its programs' WGSL (a compiler bug to work around). */
  private refuse(key: string, wgslHash: string, vsHash: string, message: string): void {
    if (this.refusedPipelines.has(key)) return;
    this.refusedPipelines.add(key);
    this.stats.pipelinesRefused++;
    const p = this.pipelines.get(key);
    if (p) p.evicted = true; /* the fast lookup no longer finds it */
    this.pipelines.delete(key);
    const code = this.codeByHash.get(vsHash || wgslHash) ?? "";
    this.host.log("warn", `[gpu] pipeline refused by the device, its draws skipped (vertex program ${code.length} B): ` +
      message.slice(0, REFUSAL_MESSAGE_CHARS));
    if (this.stats.pipelinesRefused === 1) {
      this.host.log("warn", `[gpu] refused vertex program:\n${code}`);
      if (vsHash) this.host.log("warn", `[gpu] refused pixel program:\n${this.codeByHash.get(wgslHash) ?? ""}`);
    }
  }

  /** Resolves when one more pipeline may build ahead (AHEAD_IN_FLIGHT at a time). */
  private aheadSlot(): Promise<void> {
    if (this.aheadRunning < AHEAD_IN_FLIGHT) {
      this.aheadRunning++;
      return Promise.resolve();
    }
    return new Promise((resolve) => this.aheadWaiters.push(resolve));
  }

  private aheadRelease(): void {
    const next = this.aheadWaiters.shift();
    if (next) next(); /* the slot passes to the next in line */
    else this.aheadRunning--;
  }

  /* ---- passes ---- */

  private ensureEncoder(): GPUCommandEncoder {
    this.endComputePass(); /* the encoder takes nothing else while a pass is open */
    if (!this.encoder) {
      this.encoder = this.device.createCommandEncoder();
      this.encoderBegan = performance.now();
    }
    return this.encoder;
  }

  /** Whether the open pass attaches texture `id`. */
  private attachedNow(id: number): boolean {
    if (!this.pass) return false;
    if (this.passColorProxies.some((p) => p.source === id)) return true;
    const [colors, depth] = this.passKey.split("|");
    return depth === String(id) || (colors ?? "").split(",").includes(String(id));
  }

  private endComputePass(): void {
    this.computePass?.end();
    this.computePass = null;
    this.computePassPipeline = null;
  }

  private endPass(reason: string): void {
    this.endComputePass();
    if (this.pass) {
      this.passEnds.set(reason, (this.passEnds.get(reason) ?? 0) + 1);
      const t0 = performance.now();
      this.pass.end();
      const took = performance.now() - t0;
      if (took > SLOW_PASS_END_MS && this.slowPassLogs++ < SLOW_PASS_LOGS) {
        const recent = this.recentCreates.filter((t) => t).join(", ");
        this.host.log("warn", `[gpu] pass end took ${took.toFixed(0)} ms (pass ${this.passKey}); textures made lately: ${recent}`);
      }
    }
    this.pass = null;
    this.passKey = "";
    this.passColorIds = null;
    /* Colour proxies: their corners back into their targets. */
    if (this.passColorProxies.length) {
      const proxies = this.passColorProxies;
      this.passColorProxies = [];
      for (const p of proxies) {
        const source = this.textures.get(p.source);
        if (source) this.copyCorner(p.tex, source);
      }
    }
    /* A proxy the pass wrote depth into: back into its depth buffer. */
    const proxy = this.passProxy;
    this.passProxy = null;
    if (proxy?.dirty) {
      proxy.dirty = false;
      const source = this.textures.get(proxy.source);
      if (source) this.blitDepth(proxy.tex, source, proxy.source, Math.min(proxy.tex.width, source.width), Math.min(proxy.tex.height, source.height));
    }
  }

  /** The proxy a draw tests against when its depth buffer `source` is not
   * its colour targets' size (DEPTH_PROXY_ID_BASE). */
  private depthProxyFor(sourceId: number, width: number, height: number, format: GPUTextureFormat): DepthProxy {
    const key = `${sourceId}:${width}x${height}`;
    let proxy = this.depthProxies.get(key);
    if (!proxy) {
      proxy = { id: this.nextProxyId++, source: sourceId, tex: this.makeTex(format, width, height, 1, true, false), dirty: false };
      this.depthProxies.set(key, proxy);
      this.proxyById.set(proxy.id, proxy);
      this.textures.set(proxy.id, proxy.tex);
    }
    return proxy;
  }

  /** The proxy a colour target is drawn through (ColorProxy). */
  private colorProxyFor(sourceId: number, width: number, height: number, format: GPUTextureFormat): ColorProxy {
    const key = `${sourceId}:${width}x${height}`;
    let proxy = this.colorProxies.get(key);
    if (!proxy) {
      proxy = { id: this.nextColorProxyId++, source: sourceId, tex: this.makeTex(format, width, height, 1, true, false) };
      this.colorProxies.set(key, proxy);
      this.colorProxyById.set(proxy.id, proxy);
      this.textures.set(proxy.id, proxy.tex);
    }
    return proxy;
  }

  /** Proxies of a colour target that is going away go with it. */
  private dropColorProxies(sourceId: number): void {
    for (const [key, proxy] of this.colorProxies) {
      if (proxy.source !== sourceId) continue;
      if (this.passColorProxies.includes(proxy)) this.endPass("colour-proxy");
      this.colorProxies.delete(key);
      this.colorProxyById.delete(proxy.id);
      this.textures.delete(proxy.id);
      this.pendingDestroy.push(proxy.tex.texture);
    }
  }

  /** `from`'s top-left corner (as much as both hold) into `to`, outside any pass. */
  private copyCorner(from: Tex, to: Tex): void {
    const width = Math.min(from.width, to.width), height = Math.min(from.height, to.height);
    this.touched.add(from.texture);
    this.touched.add(to.texture);
    this.ensureEncoder().copyTextureToTexture({ texture: from.texture }, { texture: to.texture }, [width, height, 1]);
  }

  /** Proxies of a depth buffer that is going away go with it. */
  private dropDepthProxies(sourceId: number): void {
    for (const [key, proxy] of this.depthProxies) {
      if (proxy.source !== sourceId) continue;
      if (this.passProxy === proxy) this.endPass("depth-proxy");
      this.depthProxies.delete(key);
      this.proxyById.delete(proxy.id);
      this.textures.delete(proxy.id);
      this.pendingDestroy.push(proxy.tex.texture);
    }
  }

  private depthCopyPipeline(format: GPUTextureFormat): GPURenderPipeline {
    let pipeline = this.depthCopyPipelines.get(format);
    if (!pipeline) {
      const module = this.device.createShaderModule({ code: DEPTH_COPY_WGSL });
      pipeline = this.watched(`depth copy (${format})`, () => this.device.createRenderPipeline({
        layout: "auto",
        vertex: { module, entryPoint: "vs" },
        fragment: { module, entryPoint: "fs", targets: [] },
        primitive: { topology: "triangle-list" },
        depthStencil: { format, depthWriteEnabled: true, depthCompare: "always" },
      }));
      this.depthCopyPipelines.set(format, pipeline);
    }
    return pipeline;
  }

  /** `from`'s depth into `to` over (0,0)-(width,height), in its own pass. */
  private blitDepth(from: Tex, to: Tex, toId: number, width: number, height: number): void {
    if (this.traceFrame) console.log(`trace draw depth-proxy copy ${from.width}x${from.height} ${from.format} -> ${toId} ${to.width}x${to.height} ${to.format} over ${width}x${height}`);
    const pipeline = this.depthCopyPipeline(to.format);
    const group = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: from.sampleView }] });
    this.touched.add(from.texture);
    this.touched.add(to.texture);
    const pass = this.beginPass(`|${toId}`, [], this.depthAttachment(to, null, null), [to.width, to.height]);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.setScissorRect(0, 0, width, height);
    pass.draw(DEPTH_COPY_VERTICES);
    this.endPass("depth-proxy");
  }

  private keyStart(): void {
    this.keyA = KEY_SEED_A;
    this.keyB = KEY_SEED_B;
  }

  private keyMix(x: number): void {
    this.keyA = Math.imul(this.keyA ^ (x | 0), KEY_PRIME_A);
    this.keyB = Math.imul((this.keyB ^ (x | 0)) + (this.keyB >>> 15), KEY_PRIME_B);
  }

  private keyMixFloat(x: number): void {
    FLOAT_BITS[0] = x;
    this.keyMix(FLOAT_WORDS[0] ?? 0);
    this.keyMix(FLOAT_WORDS[1] ?? 0);
  }

  private keyEnd(): number {
    return (this.keyA >>> 0) * KEY_HIGH_LANE + ((this.keyB >>> 0) & KEY_LOW_MASK);
  }

  private stringCode(value: string | null): number {
    if (value === null) return 0;
    let code = this.stringCodes.get(value);
    if (code === undefined) {
      code = this.stringCodes.size + 1;
      this.stringCodes.set(value, code);
    }
    return code;
  }

  private beginPass(key: string, colors: readonly (GPURenderPassColorAttachment | null)[],
                    depth: GPURenderPassDepthStencilAttachment | null, size: readonly [number, number]): GPURenderPassEncoder {
    this.endPass("targets");
    const desc: GPURenderPassDescriptor = { colorAttachments: [...colors] };
    if (depth) desc.depthStencilAttachment = depth;
    const timestampWrites = this.passTimer?.writes(`${size[0]}x${size[1]} ${key}`);
    if (timestampWrites) desc.timestampWrites = timestampWrites;
    this.pass = this.ensureEncoder().beginRenderPass(desc);
    this.passKey = key;
    this.passBuffers.clear();
    this.passSize = size;
    this.stats.passes++;
    return this.pass;
  }

  private depthAttachment(t: Tex, clearDepth: number | null, clearStencil: number | null): GPURenderPassDepthStencilAttachment {
    const view = t.renderView;
    if (!view) throw new Error("depth texture without a render view");
    const a: GPURenderPassDepthStencilAttachment = { view };
    if (hasDepth(t.format)) {
      a.depthLoadOp = clearDepth === null ? "load" : "clear";
      a.depthStoreOp = "store";
      if (clearDepth !== null) a.depthClearValue = clearDepth;
    }
    if (hasStencil(t.format)) {
      a.stencilLoadOp = clearStencil === null ? "load" : "clear";
      a.stencilStoreOp = "store";
      if (clearStencil !== null) a.stencilClearValue = clearStencil;
    }
    return a;
  }

  /** A pass rendering into these attachments (loading their contents).
   * `drawn` false: an image pass's, which writes none of them. */
  private passFor(colorIds: readonly number[], depthId: number, drawn = true): GPURenderPassEncoder | null {
    if (this.pass && this.passColorIds && this.passDepthId === depthId && sameNumbers(this.passColorIds, colorIds)) return this.pass;
    const key = `${colorIds.join(",")}|${depthId}`;
    if (this.pass && this.passKey === key) return this.pass;
    /* A depth proxy starts each pass as a copy of its depth buffer's corner. */
    const proxy = this.proxyById.get(depthId) ?? null;
    const proxySource = proxy ? this.textures.get(proxy.source) : undefined;
    if (proxy) {
      this.endPass("targets");
      if (proxySource) this.blitDepth(proxySource, proxy.tex, proxy.id, Math.min(proxy.tex.width, proxySource.width), Math.min(proxy.tex.height, proxySource.height));
    }
    /* Colour proxies start each pass as copies of their targets. */
    const colorProxies: ColorProxy[] = [];
    for (const id of colorIds) {
      const p = id ? this.colorProxyById.get(id) : undefined;
      if (p) colorProxies.push(p);
    }
    if (colorProxies.length) {
      this.endPass("targets");
      for (const p of colorProxies) {
        const source = this.textures.get(p.source);
        if (source) this.copyCorner(source, p.tex);
      }
    }
    let size: [number, number] | null = null;
    const colors: (GPURenderPassColorAttachment | null)[] = colorIds.map((id) => {
      const t = id ? this.textures.get(id) : undefined;
      if (!t || !t.renderView) return null;
      this.touched.add(t.texture);
      size = [t.width, t.height];
      const clear = this.pendingColor.get(id);
      this.pendingColor.delete(id);
      return clear ? { view: t.renderView, loadOp: "clear", storeOp: "store", clearValue: clear }
        : { view: t.renderView, loadOp: "load", storeOp: "store" };
    });
    const dt = depthId ? this.textures.get(depthId) : undefined;
    if (dt) this.touched.add(dt.texture);
    const pd = this.pendingDepth.get(depthId);
    this.pendingDepth.delete(depthId);
    const depth = dt && dt.renderView ? this.depthAttachment(dt, pd?.depth ?? null, pd?.stencil ?? null) : null;
    if (dt) size = [dt.width, dt.height];
    if (!size) return null;
    const pass = this.beginPass(key, colors, depth, size);
    /* A depth buffer smaller than the targets: the console draws only where both are (scissor()). */
    if (proxySource) this.passSize = [Math.min(this.passSize[0], proxySource.width), Math.min(this.passSize[1], proxySource.height)];
    /* Colour proxies: the pass draws only over their targets (scissor()),
     * and clip space spans the targets, not the proxies (the draws' NDC
     * are the targets'). */
    let target: Tex | undefined;
    for (const p of colorProxies) {
      const source = this.textures.get(p.source);
      if (!source) continue;
      this.passSize = [Math.min(this.passSize[0], source.width), Math.min(this.passSize[1], source.height)];
      target ??= source;
    }
    if (target) pass.setViewport(0, 0, target.width, target.height, 0, 1);
    this.passColorProxies = colorProxies;
    this.passColorIds = colorIds.slice();
    this.passDepthId = depthId;
    this.passProxy = proxy;
    if (this.skipBuilding && drawn) {
      for (const id of colorIds) this.noteDrawn(id);
      this.noteDrawn(depthId);
    }
    return pass;
  }

  private noteDrawn(id: number): void {
    if (!id) return;
    const now = this.stats.presents;
    const last = this.drawnAt.get(id);
    if (last === now) return;
    const gap = last === undefined ? HISTORY_BITS : now - last;
    const history = gap < HISTORY_BITS ? (this.drawnHistory.get(id) ?? 0) << gap : 0;
    this.drawnHistory.set(id, (history | 1) >>> 0);
    this.drawnAt.set(id, now);
  }

  /** Texture `id`'s frames before this one: bit j set when frame now-1-j drew into it. */
  private framesDrawnBefore(id: number): number {
    const now = this.stats.presents;
    const last = this.drawnAt.get(id);
    if (last === undefined) return 0;
    const history = this.drawnHistory.get(id) ?? 0;
    if (last === now) return history >>> 1;
    const shift = now - last - 1;
    return shift < HISTORY_BITS ? (history << shift) >>> 0 : 0;
  }

  /** Whether draw `d` only draws into targets redrawn every frame
   * (skipBuilding); `depth`: its depth target, if any. */
  private drawRedrawn(d: Draw, depth: Tex | undefined): boolean {
    const now = this.stats.presents;
    const why = (id: number, kind: string): string | null => {
      const t = this.textures.get(id);
      const size = t ? `${t.width}x${t.height}` : "?";
      if (this.skipBuilding === 1) {
        if (this.clearedAt.get(id) !== now) return `${kind} ${size} not cleared this frame`;
        if (!(this.framesDrawnBefore(id) & 1)) return `${kind} ${size} not drawn last frame`;
        return null;
      }
      const before = this.framesDrawnBefore(id);
      if (!skipAllowed(this.skipBuilding, before)) return `${kind} ${size} drawn ${(before & SKIP_HISTORY_MASK).toString(2).padStart(8, "0")}`;
      return null;
    };
    let any = false;
    for (let i = 0; i < d.targets.length; i++) {
      const id = (d.targets[i] as Target).id;
      if (!id || !this.textures.get(id)?.renderView) continue;
      const no = why(id, "colour");
      if (no) return this.noteUnskippable(no);
      any = true;
    }
    if (depth) {
      const no = why(d.depthId, "depth");
      if (no) return this.noteUnskippable(no);
      any = true;
    }
    return any || this.noteUnskippable("no target");
  }

  /** Draw `d` was skipped while its pipeline builds: its targets count as
   * drawn this frame. A pass whose draws were all skipped never begins
   * (passFor notes its targets), so the next frame found them "not drawn
   * last frame" and waited for the same pipeline: the skip bought one
   * frame (Smash Bros.' 960x540 effect target, "drawn 11111110", stalls
   * of 1.2-2.2 s). */
  private noteSkipped(d: Draw, depth: Tex | undefined): void {
    this.skippedDraws++;
    for (let i = 0; i < d.targets.length; i++) this.noteDrawn((d.targets[i] as Target).id);
    if (depth) this.noteDrawn(d.depthId);
  }

  private noteUnskippable(why: string): false {
    this.unskippable.set(why, (this.unskippable.get(why) ?? 0) + 1);
    return false;
  }

  /** Stages `bytes` at a DATA_ALIGN offset; `window`: the binding reads
   * that many bytes from the offset (they must lie inside the buffer). */
  private stageData(bytes: Uint8Array, window = 0): number {
    let at = Math.ceil(this.dataUsed / DATA_ALIGN) * DATA_ALIGN;
    if (at + Math.max(bytes.byteLength, window) > DATA_BUFFER_BYTES) {
      this.flush();
      at = 0;
    }
    this.dataStaging.set(bytes, at);
    this.dataUsed = at + bytes.byteLength;
    return at;
  }

  private stageWords(words: readonly number[]): number {
    const bytes = new Uint8Array(Math.max(16, words.length * 4));
    const v = new DataView(bytes.buffer);
    words.forEach((w, i) => v.setUint32(4 * i, w >>> 0, true));
    return this.stageData(bytes);
  }

  /* ---- pipelines ---- */

  /** `create()`'s object (a pipeline the executor makes for itself), its
   * validation or internal error logged with `what`: without a scope only
   * its later uses report, as "invalid due to a previous error", which
   * names nothing. */
  private watched<T>(what: string, create: () => T): T {
    this.device.pushErrorScope("validation");
    this.device.pushErrorScope("internal");
    const made = create();
    const report = (error: GPUError | null): void => {
      if (!error) return;
      this.helperRefused++;
      if (this.helperRefused <= HELPER_REFUSALS_LOGGED) this.host.log("warn", `[gpu] ${what}: the device refused it: ${error.message.split("\n")[0] ?? ""}`);
    };
    void this.device.popErrorScope().then(report);
    void this.device.popErrorScope().then(report);
    return made;
  }

  private cached(key: string, make: () => CachedPipeline): CachedPipeline {
    const hit = this.pipelines.get(key);
    if (hit) {
      hit.used = ++this.pipelineUses;
      return hit;
    }
    const made = make();
    this.admitPipeline(key, made);
    this.stats.pipelines++;
    this.newPipelines++;
    return made;
  }

  /** Chrome's GPU process fell over near 1,900 live pipelines: past
   * PIPELINE_LIMIT the least recently used go (rebuilt if drawn with again). */
  /** Puts `made` in as the most recently used (pipeline-lru.ts: unstamped,
   * a pipeline built ahead was the first evicted, and its draws were
   * skipped for good), then drops the least recently used down to
   * PIPELINE_LIMIT (rare: a sort only when over it). */
  private admitPipeline(key: string, made: CachedPipeline): void {
    made.used = ++this.pipelineUses;
    made.evicted = false;
    this.pipelines.set(key, made);
    for (const old of lruVictims(this.pipelines, PIPELINE_LIMIT, key)) {
      const p = this.pipelines.get(old);
      if (p) p.evicted = true;
      this.pipelines.delete(old);
      this.stats.pipelinesEvicted++;
    }
  }

  private sampler(state: number): GPUSampler {
    let s = this.samplers.get(state);
    if (!s) {
      const filter = (bit: number): GPUFilterMode => (state & bit ? "linear" : "nearest");
      const wrap = (axis: number): GPUAddressMode => SAMPLER_WRAPS[(state >> (1 + 2 * axis)) & 3] ?? "clamp-to-edge";
      s = this.device.createSampler({
        magFilter: filter(SAMPLER_LINEAR), minFilter: filter(SAMPLER_MIN_LINEAR), mipmapFilter: filter(SAMPLER_MIP_LINEAR),
        addressModeU: wrap(0), addressModeV: wrap(1), addressModeW: wrap(2),
      });
      this.samplers.set(state, s);
    }
    return s;
  }

  /** The spec (cache identity) of draw `d`'s pipeline. */
  private drawSpec(d: Draw, textures: readonly Tex[], filtered: readonly Filter[],
                   colorFormats: readonly (GPUTextureFormat | null)[], depth: Tex | undefined,
                   windows: readonly DrawWindow[]): PipelineSpec {
    return this.specOf(d, this.shaderHashes.get(d.shaderId) ?? `id${d.shaderId}`,
      d.vsShaderId ? this.shaderHashes.get(d.vsShaderId) ?? `id${d.vsShaderId}` : "", textures, filtered, colorFormats, depth?.format, windows);
  }

  /** ... of a draw with these shaders (their WGSL hashes), textures and attachment formats. */
  private specOf(d: Draw, wgsl: string, vsWgsl: string, textures: readonly Pick<Tex, "sampleType">[], filtered: readonly Filter[],
                 colorFormats: readonly (GPUTextureFormat | null)[], depthFormat: GPUTextureFormat | undefined,
                 windows: readonly Pick<DrawWindow, "binding" | "writable">[]): PipelineSpec {
    return {
      wgsl,
      vs: d.vsShaderId ? {
        wgsl: vsWgsl,
        inputs: d.vertexInputCount, cull: d.cullMode, front: d.frontFace,
        ...((d.flags & DRAW_VERTEX_PULL) !== 0 ? { pull: true } : {}),
      } : null,
      varyings: d.varyingCount,
      textures: textures.map((t, i) => filtered[i] || t.sampleType),
      targets: d.targets.map((t, i) => ({
        format: colorFormats[i] ?? null,
        writeMask: t.writeMask,
        blend: t.blend ? [t.colorOp, t.colorSrc, t.colorDst, t.alphaOp, t.alphaSrc, t.alphaDst] : null,
      })),
      depth: depthFormat ? {
        format: depthFormat, compare: (globalThis as { DEPTH_CMP?: Readonly<Record<number, number>> }).DEPTH_CMP?.[d.shaderId] ?? d.depthCompare,
        write: d.depthWrite,
        test: (globalThis as { DEPTH_OFF_SHADERS?: number[] }).DEPTH_OFF_SHADERS?.includes(d.shaderId) ? false : d.depthTest,
        stencil: d.stencil ? {
          front: [d.stencilFront.compare, d.stencilFront.fail, d.stencilFront.depthFail, d.stencilFront.pass],
          back: [d.stencilBack.compare, d.stencilBack.fail, d.stencilBack.depthFail, d.stencilBack.pass],
          readMask: d.stencilReadMask, writeMask: d.stencilWriteMask,
        } : null,
        ...(d.depthBias || d.depthBiasSlope || d.depthBiasClamp
          ? { bias: [d.depthBias, roundBiasSlope(d.depthBiasSlope), d.depthBiasClamp] } : {}),
      } : null,
      ...((d.flags & DRAW_UNCLIPPED_DEPTH) !== 0 && this.device.features.has("depth-clip-control") ? { unclippedDepth: true } : {}),
      ...((d.flags & DRAW_POINTS) !== 0 ? { points: true } : {}),
      ...((d.flags & DRAW_STRIP) !== 0 ? { strip: (d.flags & DRAW_INDEX16) !== 0 ? "uint16" as const : "uint32" as const } : {}),
      ...(windows.length ? { windows: windows.map((w) => `${w.binding}${w.writable ? "w" : ""}`) } : {}),
    };
  }

  /** What drawSpec would describe, as a number (null: debug overrides are
   * on, or a shader has no serial - take the slow path). */
  private drawPipelineKey(d: Draw, textures: readonly Tex[], filtered: readonly Filter[],
                          colorFormats: readonly (GPUTextureFormat | null)[], depth: Tex | undefined,
                          windows: readonly DrawWindow[]): number | null {
    const g = globalThis as { DEPTH_CMP?: unknown; DEPTH_OFF_SHADERS?: unknown };
    if (g.DEPTH_CMP !== undefined || g.DEPTH_OFF_SHADERS !== undefined) return null;
    const fs = this.shaderSerials.get(d.shaderId);
    const vs = d.vsShaderId ? this.shaderSerials.get(d.vsShaderId) : 0;
    if (fs === undefined || vs === undefined) return null;
    this.keyStart();
    this.keyMix(fs);
    this.keyMix(vs);
    if (d.vsShaderId) {
      this.keyMix(d.vertexInputCount);
      this.keyMix(d.cullMode);
      this.keyMix(d.frontFace);
      this.keyMix((d.flags & DRAW_VERTEX_PULL) !== 0 ? 1 : 0);
    }
    this.keyMix(d.varyingCount);
    this.keyMix(textures.length);
    for (let i = 0; i < textures.length; i++) {
      const f = filtered[i];
      this.keyMix(f ? FILTER_KEYS[f] : this.stringCode(textures[i]?.sampleType ?? null));
    }
    this.keyMix(d.targets.length);
    for (let i = 0; i < d.targets.length; i++) {
      const t = d.targets[i];
      if (!t) continue;
      this.keyMix(this.stringCode(colorFormats[i] ?? null));
      this.keyMix(t.writeMask);
      this.keyMix(t.blend ? 1 : 0);
      if (t.blend) {
        this.keyMix(t.colorOp); this.keyMix(t.colorSrc); this.keyMix(t.colorDst);
        this.keyMix(t.alphaOp); this.keyMix(t.alphaSrc); this.keyMix(t.alphaDst);
      }
    }
    this.keyMix(depth ? 1 : 0);
    if (depth) {
      this.keyMix(this.stringCode(depth.format));
      this.keyMix(d.depthCompare);
      this.keyMix(d.depthWrite ? 1 : 0);
      this.keyMix(d.depthTest ? 1 : 0);
      this.keyMix(d.stencil ? 1 : 0);
      if (d.stencil) {
        const f = d.stencilFront, b = d.stencilBack;
        this.keyMix(f.compare); this.keyMix(f.fail); this.keyMix(f.depthFail); this.keyMix(f.pass);
        this.keyMix(b.compare); this.keyMix(b.fail); this.keyMix(b.depthFail); this.keyMix(b.pass);
        this.keyMix(d.stencilReadMask);
        this.keyMix(d.stencilWriteMask);
      }
      this.keyMix(d.depthBias);
      this.keyMixFloat(roundBiasSlope(d.depthBiasSlope));
      this.keyMixFloat(d.depthBiasClamp);
    }
    this.keyMix((d.flags & DRAW_UNCLIPPED_DEPTH) !== 0 && this.device.features.has("depth-clip-control") ? 1 : 0);
    this.keyMix((d.flags & DRAW_POINTS) !== 0 ? 1 : 0);
    this.keyMix((d.flags & DRAW_STRIP) !== 0 ? ((d.flags & DRAW_INDEX16) !== 0 ? 1 : 2) : 0);
    this.keyMix(windows.length);
    for (let i = 0; i < windows.length; i++) {
      const w = windows[i];
      if (!w) continue;
      this.keyMix(w.binding);
      this.keyMix(w.writable ? 1 : 0);
    }
    return this.keyEnd();
  }

  private drawPipeline(d: Draw, textures: readonly Tex[], filtered: readonly Filter[],
                       colorFormats: readonly (GPUTextureFormat | null)[], depth: Tex | undefined,
                       windows: readonly DrawWindow[]): CachedPipeline | null {
    const fast = this.drawPipelineKey(d, textures, filtered, colorFormats, depth, windows);
    const hit = fast === null ? undefined : this.fastPipelines.get(fast);
    /* Per draw: no string-keyed lookup (Super Mario Odyssey's Seaside
     * Kingdom draws ~4800 times a frame; the map's reordering by its long
     * keys was the GPU worker's heaviest function). */
    if (hit && !hit.made.evicted) {
      hit.made.used = ++this.pipelineUses;
      return hit.made;
    }
    /* An image pass is never skipped: without the clear, a reduction runs
     * over last frame's image, and its targets' history says nothing of it. */
    const skips = this.skipBuilding !== 0 && !windows.some((w) => w.binding === PS_IMAGE_BINDING);
    const spec = this.drawSpec(d, textures, filtered, colorFormats, depth, windows);
    const key = specKey(spec);
    if (this.refusedPipelines.has(key)) return null;
    const pending = this.aheadPending.get(key);
    if (pending) { /* being built (scanAhead): the caller waits rather than have it built twice */
      if (skips && this.drawRedrawn(d, depth)) {
        this.noteSkipped(d, depth);
        return null;
      }
      this.awaiting = pending;
      return null;
    }
    if (skips && !this.pipelines.has(key) && this.drawRedrawn(d, depth)) {
      const wgsl = this.shaderHashes.get(d.shaderId);
      const vsWgsl = d.vsShaderId ? this.shaderHashes.get(d.vsShaderId) : "";
      if (wgsl !== undefined && vsWgsl !== undefined) {
        this.buildAhead(key, spec, wgsl, vsWgsl);
        this.noteSkipped(d, depth);
        return null;
      }
    }
    const made = this.slowDrawPipeline(d, spec, key);
    /* Used (built now, ahead or by the prewarm): kept as the newest. */
    if (this.shaderHashes.has(d.shaderId) && (!d.vsShaderId || this.shaderHashes.has(d.vsShaderId))) {
      this.cacheStore?.recordPipeline(spec);
    }
    if (fast !== null) {
      if (this.fastPipelines.size >= FAST_PIPELINE_LIMIT) this.fastPipelines.clear();
      this.fastPipelines.set(fast, { key, made });
    }
    return made;
  }

  private slowDrawPipeline(d: Draw, spec: PipelineSpec, key: string): CachedPipeline {
    return this.cached(key, () => {
      const vsHash = d.vsShaderId ? this.shaderHashes.get(d.vsShaderId) : undefined;
      if (d.vsShaderId && vsHash === undefined) throw new Error(`draw uses unknown vertex shader ${d.vsShaderId}`);
      const module = this.moduleFor(this.shaderHashes.get(d.shaderId) ?? "");
      const { desc, layout } = this.pipelineDescriptor(spec, module, vsHash === undefined ? module : this.moduleFor(vsHash));
      this.device.pushErrorScope("validation");
      this.device.pushErrorScope("internal");
      const made: CachedPipeline = { pipeline: this.device.createRenderPipeline(desc), layout };
      const refused = (error: GPUError | null): void => {
        if (!error) return;
        made.evicted = true;
        this.refuse(key, this.shaderHashes.get(d.shaderId) ?? "", vsHash ?? "", error.message);
      };
      void this.device.popErrorScope().then(refused);
      void this.device.popErrorScope().then(refused);
      return made;
    });
  }

  /** The descriptor (and its bind-group layout) `spec` stands for. */
  private pipelineDescriptor(spec: PipelineSpec, module: GPUShaderModule, vsModule: GPUShaderModule = module):
    { readonly desc: GPURenderPipelineDescriptor; readonly layout: GPUBindGroupLayout } {
    /* A GPU vertex stage reads the draw data too (its constant buffers, the viewport). */
    const dataVisibility = spec.vs ? GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT : GPUShaderStage.FRAGMENT;
    const entries: GPUBindGroupLayoutEntry[] = [
      { binding: 0, visibility: dataVisibility, buffer: { type: "read-only-storage", hasDynamicOffset: true } },
    ];
    spec.textures.forEach((kind, i) => {
      /* A GPU vertex stage may sample them too. */
      entries.push({ binding: textureBinding(i), visibility: dataVisibility, texture: textureLayout(kind) });
      if (hwFiltered(kind)) entries.push({ binding: 1 + BASE_TEXTURES + i, visibility: dataVisibility, sampler: { type: "filtering" } });
    });
    /* A pulled vertex stage's second source (stream version 6). */
    if (spec.vs?.pull) entries.push({ binding: VS_RESIDENT_BINDING, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } });
    entries.push({ binding: POOL_BINDING, visibility: dataVisibility, buffer: { type: "read-only-storage" } });
    /* Global memory in GPU mirrors (version 14): the vertex or the pixel stage's. */
    for (const w of spec.windows ?? []) {
      const binding = Number.parseInt(w, 10);
      entries.push({
        binding, visibility: binding >= PS_WINDOW_BINDING_BASE ? GPUShaderStage.FRAGMENT : GPUShaderStage.VERTEX,
        buffer: { type: w.endsWith("w") ? "storage" : "read-only-storage" },
      });
    }
    const layout = this.device.createBindGroupLayout({ entries });
    /* Transformed vertices (position, 1/w, varyings) or, for a GPU vertex
     * stage, the ids and input vectors - every one a vec4<u32>. */
    const attributes: GPUVertexAttribute[] = [];
    let stride: number;
    if (spec.vs?.pull) {
      stride = 0; /* the inputs come from the data binding */
    } else if (spec.vs) {
      for (let i = 0; i <= spec.vs.inputs; i++) attributes.push({ shaderLocation: i, offset: 16 * i, format: "uint32x4" });
      stride = 16 * (spec.vs.inputs + 1);
    } else {
      attributes.push({ shaderLocation: 0, offset: 0, format: "float32x4" });
      for (let i = 0; i < spec.varyings; i++) attributes.push({ shaderLocation: i + 1, offset: VERTEX_HEADER_BYTES + 16 * i, format: "uint32x4" });
      stride = VERTEX_HEADER_BYTES + 16 * spec.varyings;
    }
    const targets: (GPUColorTargetState | null)[] = spec.targets.map((t) => {
      const format = t.format as GPUTextureFormat | null;
      if (!format) return null;
      const state: GPUColorTargetState = { format, writeMask: t.writeMask };
      const [colorOp = 0, colorSrc = 0, colorDst = 0, alphaOp = 0, alphaSrc = 0, alphaDst = 0] = t.blend ?? [];
      /* 32-bit float targets blend only with float32-blendable; without it
       * the pipeline would be invalid (and every command buffer using it),
       * so they take the fragment's output unblended. */
      const blendable = !format.endsWith("int") && (!format.endsWith("32float") || this.device.features.has("float32-blendable"));
      if (t.blend && blendable) {
        const minmax = (op: number): boolean => op === 3 || op === 4;
        state.blend = {
          color: {
            operation: BLEND_OPS[colorOp] ?? "add",
            srcFactor: minmax(colorOp) ? "one" : BLEND_FACTORS[colorSrc] ?? "one",
            dstFactor: minmax(colorOp) ? "one" : BLEND_FACTORS[colorDst] ?? "zero",
          },
          alpha: {
            operation: BLEND_OPS[alphaOp] ?? "add",
            srcFactor: minmax(alphaOp) ? "one" : BLEND_FACTORS[alphaSrc] ?? "one",
            dstFactor: minmax(alphaOp) ? "one" : BLEND_FACTORS[alphaDst] ?? "zero",
          },
        };
      }
      return state;
    });
    const desc: GPURenderPipelineDescriptor = {
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module: vsModule, entryPoint: "vs", buffers: spec.vs?.pull ? [] : [{ arrayStride: stride, attributes }] },
      fragment: { module, entryPoint: "fs", targets },
      primitive: {
        topology: spec.points ? "point-list" : spec.strip ? "triangle-strip" : "triangle-list",
        ...(spec.strip ? { stripIndexFormat: spec.strip } : {}),
        frontFace: spec.vs && spec.vs.front !== FRONT_CCW ? "cw" : "ccw",
        cullMode: !spec.vs || spec.vs.cull === CULL_NONE || (globalThis as { NO_CULL?: boolean }).NO_CULL ? "none" : spec.vs.cull === CULL_FRONT ? "front" : "back",
        ...(spec.unclippedDepth ? { unclippedDepth: true } : {}),
      },
    };
    const depth = spec.depth;
    if (depth) {
      const format = depth.format as GPUTextureFormat;
      const ds: GPUDepthStencilState = { format };
      if (hasDepth(format)) {
        ds.depthWriteEnabled = depth.write;
        ds.depthCompare = depth.test ? COMPARES[depth.compare] ?? "always" : "always";
        if (depth.bias) {
          ds.depthBias = depth.bias[0] ?? 0;
          ds.depthBiasSlopeScale = depth.bias[1] ?? 0;
          ds.depthBiasClamp = depth.bias[2] ?? 0;
        }
      }
      if (depth.stencil && hasStencil(format)) {
        const face = (f: readonly number[]): GPUStencilFaceState => ({
          compare: COMPARES[f[0] ?? 0] ?? "always", failOp: STENCIL_OPS[f[1] ?? 0] ?? "keep",
          depthFailOp: STENCIL_OPS[f[2] ?? 0] ?? "keep", passOp: STENCIL_OPS[f[3] ?? 0] ?? "keep",
        });
        ds.stencilFront = face(depth.stencil.front);
        ds.stencilBack = face(depth.stencil.back);
        ds.stencilReadMask = depth.stencil.readMask;
        ds.stencilWriteMask = depth.stencil.writeMask;
      }
      desc.depthStencil = ds;
    }
    return { desc, layout };
  }

  private simplePipeline(kind: string, code: string, format: GPUTextureFormat | null, writeMask: number,
                         depth: GPUDepthStencilState | null, entries: GPUBindGroupLayoutEntry[]): CachedPipeline {
    return this.cached(`${kind}|${format ?? ""}|${writeMask}|${depth ? JSON.stringify(depth) : ""}`, () => {
      const module = this.device.createShaderModule({ code });
      const layout = this.device.createBindGroupLayout({ entries });
      const desc: GPURenderPipelineDescriptor = {
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        vertex: { module, entryPoint: "vs" },
        fragment: { module, entryPoint: "fs", targets: format ? [{ format, writeMask }] : [] },
        primitive: { topology: "triangle-list" },
      };
      if (depth) desc.depthStencil = depth;
      return { pipeline: this.watched(`${kind} (${format ?? "no colour"})`, () => this.device.createRenderPipeline(desc)), layout };
    });
  }

  /** A copy of attachment `t` for a draw that also samples it. */
  private shadowOf(id: number, t: Tex, shader: number): Tex {
    const key = `${t.format}:${t.width}x${t.height}x${t.layers}`;
    let s = this.shadows.get(key);
    if (s && this.shadowHolds.get(key) === id && (this.shadowSeries.get(key) === shader || !this.shadowWritten.has(key))) { /* still what the attachment holds: no copy, the pass goes on */
      if (this.shadowSeries.get(key) !== shader) this.shadowSeries.delete(key); /* another shader: a series ends */
      this.stats.shadowsReused++;
      return s;
    }
    const why = !s ? "first" : this.shadowHolds.has(key) ? "other attachment" : this.shadowReleased.get(key) ?? "record";
    const tag = `${why} (${key})`;
    this.shadowCopiesBy.set(tag, (this.shadowCopiesBy.get(tag) ?? 0) + 1);
    this.materialize(id);
    this.touched.add(t.texture);
    if (!s) {
      s = this.makeTex(t.format, t.width, t.height, t.layers, false, false, 1, true);
      this.shadows.set(key, s);
    }
    this.shadowHolds.set(key, id);
    this.shadowSeries.set(key, shader);
    this.shadowWritten.delete(key);
    this.endPass("shadow");
    this.stats.shadows++;
    this.ensureEncoder().copyTextureToTexture({ texture: t.texture }, { texture: s.texture }, [t.width, t.height, t.layers]);
    return s;
  }

  private releaseShadowHolds(id: number, why: string, shader?: number): void {
    for (const [key, held] of this.shadowHolds) {
      if (held !== id) continue;
      if (shader !== undefined && this.shadowSeries.get(key) === shader) { /* the series' own write */
        this.shadowWritten.add(key);
        continue;
      }
      this.shadowHolds.delete(key);
      this.shadowSeries.delete(key);
      this.shadowReleased.set(key, why);
    }
  }

  /* What the current pass already has set, so a draw sends only what
   * changed: draw-heavy titles (TOTK: ~25k draws a frame) are limited by
   * the commands each draw costs. Anything else that sets state on a pass
   * calls invalidateDrawState(). */
  private drawState: DrawState = emptyDrawState(null);

  private stateFor(pass: GPURenderPassEncoder): DrawState {
    if (this.drawState.pass !== pass) this.drawState = emptyDrawState(pass);
    return this.drawState;
  }

  private invalidateDrawState(): void { this.drawState = emptyDrawState(null); }

  private scissor(pass: GPURenderPassEncoder, rect: readonly number[]): boolean {
    const w = this.passSize[0], h = this.passSize[1];
    const x0 = Math.max(0, rect[0] ?? 0), y0 = Math.max(0, rect[1] ?? 0);
    const x1 = Math.min(w, (rect[0] ?? 0) + (rect[2] ?? 0)), y1 = Math.min(h, (rect[1] ?? 0) + (rect[3] ?? 0));
    if (x1 <= x0 || y1 <= y0) return false;
    const st = this.stateFor(pass);
    const origin = x0 + 65536 * y0, size = (x1 - x0) + 65536 * (y1 - y0);
    if (st.scissorOrigin === origin && st.scissorSize === size) return true;
    pass.setScissorRect(x0, y0, x1 - x0, y1 - y0);
    st.scissorOrigin = origin;
    st.scissorSize = size;
    return true;
  }

  /* ---- records ---- */

  private draw(d: Draw, v: DataView, payload: Uint8Array): void {
    if (!this.shaderHashes.has(d.shaderId)) {
      this.warnOnce(`shader ${d.shaderId}`, `draw with unknown shader ${d.shaderId}`);
      return;
    }
    /* Bindings, into the executor's scratch arrays (no per-draw garbage). */
    let at = DRAW_BYTES;
    let data: Uint8Array | null = null;
    const textureIds = this.scratchTextureIds, filtered = this.scratchFiltered, samplerStates = this.scratchSamplers;
    const windows = this.scratchWindows;
    const flags = this.scratchFlags;
    textureIds.length = 0;
    filtered.length = 0;
    flags.length = 0;
    samplerStates.length = 0;
    windows.length = 0;
    let resident: GPUBuffer | undefined;
    let image: Tex | undefined, imageBuffer: GPUBuffer | undefined, imageId = 0, imageRow = 0;
    for (let i = 0; i < d.bindingCount; i++) {
      const kind = v.getUint32(at, true);
      const binding = v.getUint32(at + 4, true);
      const bytes = v.getUint32(at + 8, true);
      const texture = v.getUint32(at + 12, true);
      at += BINDING_BYTES;
      if (kind === BIND_DATA) {
        data = payload.subarray(at, at + bytes);
        at += bytes;
      } else if (kind === BIND_TEXTURE) {
        textureIds.push(texture);
        filtered.push(filterOf(bytes));
        flags.push(bytes);
      } else if (kind === BIND_SAMPLER) {
        let k = 0;
        while (k < samplerStates.length && samplerStates[k] !== binding) k += 2;
        samplerStates[k] = binding; /* a later state for one binding replaces the earlier */
        samplerStates[k + 1] = texture;
      } else if (kind === BIND_BUFFER) {
        const buffer = this.buffers.get(texture);
        if (!buffer) this.warnOnce(`buffer ${texture}`, `draw binds unknown buffer ${texture}`);
        if (binding === VS_RESIDENT_BINDING) {
          resident = buffer;
        } else {
          const w = this.windowPool[windows.length] ?? { binding: 0, buffer: this.emptyStorage(), writable: false };
          this.windowPool[windows.length] = w;
          w.binding = binding;
          w.buffer = buffer ?? this.emptyStorage();
          w.writable = (bytes & BIND_WRITABLE) !== 0;
          windows.push(w);
        }
      } else if (kind === BIND_IMAGE) {
        const t = this.textures.get(texture);
        if (!t || t.fallback || t.format !== "r32uint" || bytes % COPY_ROW_ALIGN !== 0 || bytes < t.width * texelBytes(t.format)) {
          this.warnOnce(`image ${texture}`, `draw stores to unusable image ${texture}`);
          return;
        }
        image = t;
        imageId = texture;
        imageRow = bytes;
        imageBuffer = this.copyBuffer(bytes * t.height);
        const w = this.windowPool[windows.length] ?? { binding: 0, buffer: imageBuffer, writable: true };
        this.windowPool[windows.length] = w;
        w.binding = binding;
        w.buffer = imageBuffer;
        w.writable = true;
        windows.push(w);
      }
    }
    if (this.traceFrame) {
      const size = (id: number): string => { const t = this.textures.get(id); return t ? `${id}(${t.format} ${t.width}x${t.height}x${t.texture.depthOrArrayLayers} m${t.texture.mipLevelCount})` : `${id}(-)`; };
      console.log(`trace draw shader ${d.shaderId} vs ${d.vsShaderId} targets ${d.targets.map((t) => size(t.id)).join(",")} depth ${d.depthId ? size(d.depthId) : 0} test ${d.depthTest} write ${d.depthWrite} cmp ${d.depthCompare} tex ${textureIds.map(size).join(",")} masks ${d.targets.map((t) => t.writeMask).join(",")} blend ${d.targets.map((t) => t.blend ? [t.colorOp, t.colorSrc, t.colorDst, t.alphaOp, t.alphaSrc, t.alphaDst].join(":") : "-").join(",")} params ${textureIds.map((_, k) => traceTexParams(data, k)).join(",")}`);
      for (const id of [d.shaderId, d.vsShaderId]) { /* each traced shader's WGSL, once */
        const hash = id ? this.shaderHashes.get(id) : undefined;
        if (hash === undefined || this.tracedShaders.has(id)) continue;
        this.tracedShaders.add(id);
        console.log(`trace wgsl ${id} ${JSON.stringify(this.codeByHash.get(hash) ?? "")}`);
      }
    }
    const pulled = d.vsShaderId !== 0 && (d.flags & DRAW_VERTEX_PULL) !== 0;
    const second = pulled ? resident ?? this.emptyStorage() : null;
    if (resident) this.touchedBuffers.add(resident);
    for (let i = 0; i < windows.length; i++) this.touchedBuffers.add((windows[i] as ScratchWindow).buffer);
    const stride = d.vsShaderId ? 16 * (d.vertexInputCount + 1) : VERTEX_HEADER_BYTES + 16 * d.varyingCount;
    const vertices = payload.subarray(at, at + stride * d.vertexCount);
    const indexStart = at + stride * d.vertexCount;
    const pooledIndices = (d.flags & DRAW_POOLED_INDICES) !== 0 ? this.buffers.get(d.indexBuffer) : undefined;
    if ((d.flags & DRAW_POOLED_INDICES) !== 0) {
      if (!pooledIndices) {
        this.warnOnce(`buffer ${d.indexBuffer}`, `draw reads indices from unknown buffer ${d.indexBuffer}`);
        return;
      }
      this.touchedBuffers.add(pooledIndices);
    }
    const indices = d.indexCount && !pooledIndices ? payload.subarray(indexStart, indexStart + 4 * d.indexCount) : null;
    const indexBytes = indices ? Math.ceil(indices.byteLength / 16) * 16 : 0;
    const colorIds = this.scratchColorIds, colorFormats = this.scratchColorFormats;
    colorIds.length = 0;
    colorFormats.length = 0;
    let colorSize: Tex | undefined; /* the first drawable colour target */
    for (let i = 0; i < d.targets.length; i++) {
      const id = (d.targets[i] as Target).id;
      const t = id ? this.textures.get(id) : undefined;
      colorIds.push(t?.renderView ? id : 0);
      colorFormats.push(t?.renderView ? t.format : null);
      if (t?.renderView && !colorSize) colorSize = t;
    }
    let depthTex = d.depthId && !(globalThis as { NO_DEPTH?: boolean }).NO_DEPTH ? this.textures.get(d.depthId) : undefined;
    let depthId = depthTex?.renderView ? d.depthId : 0;
    /* A depth buffer of another size than the colour targets: a proxy their size. */
    if (depthId && depthTex && colorSize && (depthTex.width !== colorSize.width || depthTex.height !== colorSize.height)) {
      const plan = attachmentPlan(colorSize, depthTex, d.stencil, colorIds.every((id) => !id || this.textures.get(id)?.layers === 1), this.wideViewports);
      if (plan === "depth-proxy") {
        const proxy = this.depthProxyFor(depthId, colorSize.width, colorSize.height, depthTex.format);
        /* A clear of the depth buffer still pending lands before the proxy copies it. */
        if (this.pendingDepth.has(depthId)) {
          this.endPass("depth-proxy");
          this.materialize(depthId);
        }
        if (d.depthWrite) {
          proxy.dirty = true;
          if (this.shadowHolds.size) this.releaseShadowHolds(depthId, "depth write");
        }
        depthTex = proxy.tex;
        depthId = proxy.id;
      } else if (plan === "colour-proxy") {
        for (let i = 0; i < colorIds.length; i++) {
          const id = colorIds[i] as number;
          const t = id ? this.textures.get(id) : undefined;
          if (!t) continue;
          /* A clear still pending lands before the proxy copies the target. */
          if (this.pendingColor.has(id)) {
            this.endPass("colour-proxy");
            this.materialize(id);
          }
          colorIds[i] = this.colorProxyFor(id, depthTex.width, depthTex.height, t.format).id;
        }
      } else {
        this.warnOnce(`depth size ${depthTex.width}x${depthTex.height}:${colorSize.width}x${colorSize.height}`,
          `[gpu] depth ${depthTex.width}x${depthTex.height} with colour ${colorSize.width}x${colorSize.height}` +
          `${d.stencil ? " and stencil" : ""}: drawn without depth`);
        depthTex = undefined;
        depthId = 0;
      }
    }
    /* Textures; one that is also an attachment is sampled from a copy. */
    const textures = this.scratchTextures;
    textures.length = 0;
    for (let i = 0; i < textureIds.length; i++) {
      const id = textureIds[i] as number;
      const t = this.textures.get(id);
      if (!t) {
        this.warnOnce(`texture ${id}`, `draw samples unknown texture ${id}`);
        return;
      }
      if (this.mipsStale.has(t.texture)) this.buildMips(t);
      const attached = id === depthId || colorIds.includes(id);
      if (!attached) this.materialize(id);
      this.touched.add(t.texture);
      const sampled = attached ? this.shadowOf(id, t, d.shaderId) : t;
      const bound = this.boundAs(sampled, filtered[i] ?? "", flags[i] ?? 0);
      if (!bound) return;
      textures.push(bound);
    }
    /* A texture whose sample type is not the one its program declares: the
     * device refuses the pipeline, but only later (asynchronously), after
     * the pipeline is recorded, and the whole command buffer is lost with
     * it (every draw of the batch). Such a draw is skipped here instead. */
    const mismatch = this.textureTypeMismatch(d, textures, textureIds);
    if (mismatch) {
      this.warnOnce(`texture type ${mismatch}`, `[gpu] draw skipped: ${mismatch}`);
      return;
    }
    /* What this draw writes no longer matches a copy of it. */
    if (this.shadowHolds.size) {
      for (let i = 0; i < d.targets.length; i++) {
        const target = d.targets[i] as Target;
        if (target.writeMask !== 0 && colorIds[i]) this.releaseShadowHolds(target.id, "colour write", d.shaderId);
      }
      if (depthId && (d.depthWrite || stencilWrites(d))) {
        const own = textureIds.includes(depthId) && !this.writesFragDepth.has(d.shaderId); /* it looks at the depth itself */
        this.releaseShadowHolds(depthId, d.depthWrite ? "depth write" : "stencil write", own ? d.shaderId : undefined);
      }
    }
    const made = this.drawPipeline(d, textures, filtered, colorFormats, depthId ? depthTex : undefined, windows);
    if (!made) return; /* execute() says what to wait for; nothing of this draw is recorded yet */
    const { pipeline, layout } = made;
    /* Vertices and data (a flush may happen in between: stage both first). */
    if (this.vertexUsed + stride + Math.ceil(vertices.byteLength / 16) * 16 + indexBytes > VERTEX_BUFFER_BYTES ||
        Math.ceil(this.dataUsed / DATA_ALIGN) * DATA_ALIGN + Math.max(data?.byteLength ?? 0, DATA_WINDOW_BYTES) > DATA_BUFFER_BYTES) {
      this.flush();
      /* The new commands use what this draw reads: a write to it waits behind them. */
      if (resident) this.touchedBuffers.add(resident);
      if (pooledIndices) this.touchedBuffers.add(pooledIndices);
      for (let i = 0; i < windows.length; i++) this.touchedBuffers.add((windows[i] as ScratchWindow).buffer);
      for (let i = 0; i < textureIds.length; i++) {
        const t = this.textures.get(textureIds[i] as number);
        if (t) this.touched.add(t.texture);
      }
    }
    const dataOffset = this.stageData(data ?? NO_DATA, DATA_WINDOW_BYTES);
    /* Vertices start on a whole vertex, so the buffer stays bound for the
     * pass and the draw names its first vertex (pulled stages count from
     * vertex 0: they bind at the offset instead). */
    const vertexOffset = pulled ? this.vertexUsed : Math.ceil(this.vertexUsed / stride) * stride;
    this.vertexStaging.set(vertices, vertexOffset);
    this.vertexUsed = vertexOffset + Math.ceil(vertices.byteLength / 16) * 16;
    /* Indices ride in the same buffer, after this draw's vertices. */
    const indexOffset = this.vertexUsed;
    if (indices) this.vertexStaging.set(indices, indexOffset);
    this.vertexUsed += indexBytes;
    /* One buffer both read and written by this draw: WebGPU refuses it (and
     * the whole command buffer with it). The pulled vertex buffer is read. */
    for (let i = 0; i < windows.length; i++) {
      const w = windows[i] as ScratchWindow;
      let clash = second === w.buffer && w.writable;
      for (let j = 0; j < windows.length && !clash; j++) {
        const o = windows[j] as ScratchWindow;
        clash = o.buffer === w.buffer && o.writable !== w.writable;
      }
      if (clash) {
        this.warnOnce(`storage ${d.shaderId}`, `draw with shader ${d.shaderId} reads and writes one buffer: skipped`);
        return;
      }
    }
    if (image && imageBuffer) { /* version 27: its texels into the buffer the program stores to */
      this.materialize(imageId);
      this.endPass("image");
      this.ensureEncoder().copyTextureToBuffer({ texture: image.texture }, { buffer: imageBuffer, bytesPerRow: imageRow },
        [image.width, image.height, 1]);
      this.touched.add(image.texture);
    }
    /* Storage this draw writes that the open pass reads, or reads that it
     * writes: a new pass. */
    if (this.pass) {
      let conflict = second !== null && this.passBuffers.get(second) === true;
      for (let i = 0; i < windows.length && !conflict; i++) {
        const w = windows[i] as ScratchWindow;
        const used = this.passBuffers.get(w.buffer);
        conflict = used !== undefined && used !== w.writable;
      }
      if (conflict) this.endPass("storage");
    }
    const pass = this.passFor(colorIds, depthId, !image);
    if (!pass) return;
    this.passTimer?.draw(d.shaderId);
    for (let i = 0; i < windows.length; i++) {
      const w = windows[i] as ScratchWindow;
      this.passBuffers.set(w.buffer, w.writable || (this.passBuffers.get(w.buffer) ?? false));
    }
    if (second) this.passBuffers.set(second, this.passBuffers.get(second) ?? false);
    if (!this.scissor(pass, d.scissor)) {
      if (image) this.endPass("image"); /* its targets were not noted as drawn: no other draw joins it */
      return;
    }
    /* The bind group, found by a signature of what it binds. */
    const sig = this.signature;
    sig.length = 0;
    sig.push(this.idOf(layout), this.set, textures.length);
    for (let i = 0; i < textures.length; i++) sig.push(this.idOf((textures[i] as Tex).sampleView));
    sig.push(samplerStates.length);
    for (let k = 0; k < samplerStates.length; k += 2) {
      sig.push(samplerStates[k] as number, this.idOf(this.sampler(samplerStates[k + 1] as number)));
    }
    sig.push(second ? this.idOf(second) : 0, windows.length);
    for (let i = 0; i < windows.length; i++) {
      const w = windows[i] as ScratchWindow;
      sig.push(w.binding, this.idOf(w.buffer));
    }
    this.keyStart();
    for (let i = 0; i < sig.length; i++) this.keyMix(sig[i] as number);
    const groupKey = this.keyEnd();
    const cachedGroup = this.bindGroups.get(groupKey);
    let group: GPUBindGroup;
    if (cachedGroup && sameNumbers(cachedGroup.signature, sig)) {
      group = cachedGroup.group;
    } else {
      if (this.bindGroups.size >= BIND_GROUP_CACHE_LIMIT) this.bindGroups.clear();
      const entries: GPUBindGroupEntry[] = [
        { binding: 0, resource: { buffer: this.dataBuffer, offset: 0, size: DATA_WINDOW_BYTES } },
        { binding: POOL_BINDING, resource: { buffer: this.pool } },
      ];
      for (let i = 0; i < textures.length; i++) entries.push({ binding: textureBinding(i), resource: (textures[i] as Tex).sampleView });
      for (let k = 0; k < samplerStates.length; k += 2) {
        entries.push({ binding: samplerStates[k] as number, resource: this.sampler(samplerStates[k + 1] as number) });
      }
      if (second) entries.push({ binding: VS_RESIDENT_BINDING, resource: { buffer: second } });
      for (let i = 0; i < windows.length; i++) {
        const w = windows[i] as ScratchWindow;
        entries.push({ binding: w.binding, resource: { buffer: w.buffer } });
      }
      group = this.device.createBindGroup({ layout, entries });
      this.bindGroupsMade++;
      this.bindGroups.set(groupKey, { signature: sig.slice(), group });
    }
    const st = this.stateFor(pass);
    if (st.pipeline !== pipeline) {
      pass.setPipeline(pipeline);
      st.pipeline = pipeline;
    }
    this.dynamicOffset[0] = dataOffset;
    pass.setBindGroup(0, group, this.dynamicOffset, 0, 1); /* the data offset moves every draw */
    let firstVertex = 0;
    if (vertices.byteLength && pulled) {
      pass.setVertexBuffer(0, this.vertexBuffer, vertexOffset, vertices.byteLength);
      st.vertexBuffer = null;
    } else if (vertices.byteLength) {
      if (st.vertexBuffer !== this.vertexBuffer) {
        pass.setVertexBuffer(0, this.vertexBuffer);
        st.vertexBuffer = this.vertexBuffer;
      }
      firstVertex = vertexOffset / stride;
    }
    const b = d.blendConstant;
    if (st.blend[0] !== b[0] || st.blend[1] !== b[1] || st.blend[2] !== b[2] || st.blend[3] !== b[3]) {
      pass.setBlendConstant({ r: b[0] ?? 0, g: b[1] ?? 0, b: b[2] ?? 0, a: b[3] ?? 0 });
      st.blend = [b[0] ?? 0, b[1] ?? 0, b[2] ?? 0, b[3] ?? 0];
    }
    if (st.stencil !== d.stencilRef) {
      pass.setStencilReference(d.stencilRef);
      st.stencil = d.stencilRef;
    }
    if (pooledIndices) {
      pass.setIndexBuffer(pooledIndices, (d.flags & DRAW_INDEX16) !== 0 ? "uint16" : "uint32", d.indexOffset);
      st.indexBuffer = null; /* bound at an offset: the next draw binds its own */
      pass.drawIndexed(d.indexCount, d.instances, 0, d.baseVertex);
    } else if (indices) {
      if (st.indexBuffer !== this.vertexBuffer) {
        pass.setIndexBuffer(this.vertexBuffer, "uint32");
        st.indexBuffer = this.vertexBuffer;
      }
      pass.drawIndexed(d.indexCount, d.instances, indexOffset / 4, firstVertex);
    } else {
      pass.draw(d.vertexCount, 1, firstVertex);
    }
    this.stats.draws++;
    if (image && imageBuffer) { /* and back: the pass ends here, so the next draw sees the texture */
      this.endPass("image");
      this.ensureEncoder().copyBufferToTexture({ buffer: imageBuffer, bytesPerRow: imageRow }, { texture: image.texture },
        [image.width, image.height, 1]);
      this.touched.add(image.texture);
      if (this.shadowHolds.size) this.releaseShadowHolds(imageId, "image store");
      this.stats.copies += 2;
    }
  }

  private clear(c: Clear): void {
    if (this.traceFrame) console.log(`trace clear colour ${c.colorId} depth ${c.depthId} flags ${c.flags} rect ${c.rect.join(",")} mask ${c.colorMask} value ${c.color.join(",")}`);
    if (c.flags & CLEAR_COLOR) this.clearColor(c);
    if (c.flags & (CLEAR_DEPTH | CLEAR_STENCIL)) this.clearDepth(c);
  }

  private clearColor(c: Clear): void {
    const t = this.textures.get(c.colorId);
    if (!t || !t.renderView) return;
    const [x, y, w, h] = [c.rect[0] ?? 0, c.rect[1] ?? 0, c.rect[2] ?? 0, c.rect[3] ?? 0];
    const full = x <= 0 && y <= 0 && x + w >= t.width && y + h >= t.height && c.colorMask === 0xf;
    const type = shaderType(t.format);
    if (full) {
      const value = c.color.map((bits) => {
        if (type === "u32") return bits >>> 0;
        if (type === "i32") return bits | 0;
        return new DataView(new Uint32Array([bits]).buffer).getFloat32(0, true);
      });
      if (this.attachedNow(c.colorId)) this.endPass("clear-attached");
      this.clearedAt.set(c.colorId, this.stats.presents);
      this.pendingColor.set(c.colorId, { r: value[0] ?? 0, g: value[1] ?? 0, b: value[2] ?? 0, a: value[3] ?? 0 });
      return;
    }
    this.materialize(c.colorId);
    const pass = this.passFor([c.colorId], 0);
    if (!pass || !this.scissor(pass, c.rect)) return;
    const { pipeline, layout } = this.simplePipeline(`clear-${type}`, clearShader(type), t.format, c.colorMask, null,
      [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } }]);
    const offset = this.stageWords(c.color);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: this.dataBuffer, offset, size: 16 } }] }));
    pass.draw(3);
    this.invalidateDrawState();
  }

  private clearDepth(c: Clear): void {
    const t = this.textures.get(c.depthId);
    if (!t || !t.renderView) return;
    const [x, y, w, h] = [c.rect[0] ?? 0, c.rect[1] ?? 0, c.rect[2] ?? 0, c.rect[3] ?? 0];
    const whole = x <= 0 && y <= 0 && x + w >= t.width && y + h >= t.height;
    const depth = (c.flags & CLEAR_DEPTH) && hasDepth(t.format) ? c.depth : null;
    const stencil = (c.flags & CLEAR_STENCIL) && hasStencil(t.format) ? c.stencil : null;
    if (whole && (stencil === null || (c.stencilMask & 0xff) === 0xff)) {
      if (this.attachedNow(c.depthId)) this.endPass("clear-attached");
      this.clearedAt.set(c.depthId, this.stats.presents);
      const prev = this.pendingDepth.get(c.depthId);
      this.pendingDepth.set(c.depthId, { depth: depth ?? prev?.depth ?? null, stencil: stencil ?? prev?.stencil ?? null });
      return;
    }
    this.materialize(c.depthId);
    const pass = this.passFor([], c.depthId);
    if (!pass || !this.scissor(pass, c.rect)) return;
    const ds: GPUDepthStencilState = { format: t.format };
    if (hasDepth(t.format)) {
      ds.depthWriteEnabled = depth !== null;
      ds.depthCompare = "always";
    }
    if (stencil !== null) {
      const face: GPUStencilFaceState = { compare: "always", passOp: "replace", failOp: "keep", depthFailOp: "keep" };
      ds.stencilFront = face;
      ds.stencilBack = face;
      ds.stencilWriteMask = c.stencilMask;
    }
    const { pipeline, layout } = this.simplePipeline("clear-depth", DEPTH_CLEAR_SHADER, null, 0, ds,
      [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } }]);
    const offset = this.stageWords([f32Bits(depth ?? 0)]);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: this.dataBuffer, offset, size: 16 } }] }));
    if (stencil !== null) pass.setStencilReference(stencil);
    pass.draw(3);
    this.invalidateDrawState();
  }

  /** Draws `src`'s rectangle into a pass already targeting the destination. */
  private blit(pass: GPURenderPassEncoder, src: Tex, dstFormat: GPUTextureFormat, srcRect: readonly number[],
               dstRect: readonly number[], flags: number, writeMask: number = GPUColorWrite.ALL,
               convert: number = COPY_AS_IT_IS): void {
    const canFilter = filterable(src.format);
    const entries: GPUBindGroupLayoutEntry[] = [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: canFilter ? "float" : "unfilterable-float", viewDimension: "2d-array" } },
    ];
    if (canFilter) entries.push({ binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } });
    const { pipeline, layout } = this.simplePipeline(`blit-${canFilter}`, blitShader(canFilter), dstFormat, writeMask, null, entries);
    let f = flags;
    if (!canFilter) f &= ~4;
    const steps = gammaSteps(isSrgb(src.format), isSrgb(dstFormat), convert);
    if (steps > 0) f |= 8;
    if (steps < 0) f |= 16;
    if (Math.abs(steps) > 1) f |= 32;
    const words = [...srcRect.map(f32Bits), ...dstRect.map(f32Bits), f];
    const offset = this.stageWords(words);
    const bind: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: this.dataBuffer, offset, size: Math.max(16, words.length * 4) } },
      { binding: 1, resource: src.sampleView },
    ];
    if (canFilter) bind.push({ binding: 2, resource: this.linearSampler });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.device.createBindGroup({ layout, entries: bind }));
    pass.draw(3);
    this.invalidateDrawState();
  }

  private copy(c: Copy): void {
    let src = this.textures.get(c.srcId);
    const dst = this.textures.get(c.dstId);
    if (this.traceFrame) console.log(`trace copy ${c.srcId}(${src?.format ?? "-"}) -> ${c.dstId}(${dst?.format ?? "-"}) ${c.srcRect.join(",")} -> ${c.dstRect.join(",")}`);
    if (src && dst && isDepthFormat(src.format)) {
      this.copyDepth(c, src, dst);
      return;
    }
    if (!src || !dst || !dst.renderView || shaderType(dst.format) !== shaderType(src.format)) {
      this.warnOnce(`copy ${src?.format}->${dst?.format}`, `GPU copy ${src?.format ?? "?"} -> ${dst?.format ?? "?"} not supported`);
      return;
    }
    this.materialize(c.srcId);
    this.touched.add(src.texture);
    this.touched.add(dst.texture);
    const [sx, sy, sw, sh] = [c.srcRect[0] ?? 0, c.srcRect[1] ?? 0, c.srcRect[2] ?? 0, c.srcRect[3] ?? 0];
    const [dx, dy, dw, dh] = [c.dstRect[0] ?? 0, c.dstRect[1] ?? 0, c.dstRect[2] ?? 0, c.dstRect[3] ?? 0];
    /* The destination level's size (version 12: a cube map's levels). */
    const lw = Math.max(1, dst.width >> c.dstLevel), lh = Math.max(1, dst.height >> c.dstLevel);
    if (c.srcId !== c.dstId && c.convert === COPY_AS_IT_IS && src.format === dst.format && sw === dw && sh === dh && sw > 0 && sh > 0 && sx >= 0 &&
        sy >= 0 && dx >= 0 && dy >= 0 && sx + sw <= src.width && sy + sh <= src.height && dx + dw <= lw &&
        dy + dh <= lh && c.dstLevel < dst.texture.mipLevelCount) {
      this.materialize(c.dstId);
      this.endPass("copy-region");
      this.ensureEncoder().copyTextureToTexture({ texture: src.texture, origin: { x: sx, y: sy } },
        { texture: dst.texture, mipLevel: c.dstLevel, origin: { x: dx, y: dy, z: c.dstLayer } }, [sw, sh, 1]);
      this.stats.copies++;
      return;
    }
    if (c.dstLevel > 0) {
      this.warnOnce(`copy level ${src.format}->${dst.format}`, `GPU copy into a mip level must be a plain texture copy`);
      return;
    }
    if (c.srcId === c.dstId) src = this.shadowOf(c.srcId, src, NO_SHADOW_SERIES);
    const pass = this.passFor([c.dstId], 0);
    const type = shaderType(src.format);
    if (type !== "f32") {
      if (!pass || !this.scissor(pass, c.dstRect)) return;
      const entries: GPUBindGroupLayoutEntry[] = [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: type === "u32" ? "uint" : "sint", viewDimension: "2d-array" } },
      ];
      const { pipeline, layout } = this.simplePipeline(`blit-${type}`, intBlitShader(type), dst.format, 0xf, null, entries);
      const words = [...c.srcRect.map(f32Bits), ...c.dstRect.map(f32Bits)];
      const offset = this.stageWords(words);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.device.createBindGroup({ layout, entries: [
        { binding: 0, resource: { buffer: this.dataBuffer, offset, size: words.length * 4 } },
        { binding: 1, resource: src.sampleView },
      ] }));
      pass.draw(3);
      this.invalidateDrawState();
      return;
    }
    if (!pass || !this.scissor(pass, c.dstRect)) return;
    this.blit(pass, src, dst.format, c.srcRect, c.dstRect, c.filter ? 4 : 0, GPUColorWrite.ALL, c.convert);
  }

  /** A depth copy: WebGPU copies depth only whole (every texel of a
   * subresource) and between textures of one format - which is what
   * gathering Tears of the Kingdom's four 1024x1024 shadow cascades into
   * one array is, or a depth pyramid's levels into one mip chain. Any
   * other goes through a pass, which reaches layer 0, level 0 only. */
  private copyDepth(c: Copy, src: Tex, dst: Tex): void {
    const [sx, sy, sw, sh] = [c.srcRect[0] ?? 0, c.srcRect[1] ?? 0, c.srcRect[2] ?? 0, c.srcRect[3] ?? 0];
    const [dx, dy, dw, dh] = [c.dstRect[0] ?? 0, c.dstRect[1] ?? 0, c.dstRect[2] ?? 0, c.dstRect[3] ?? 0];
    const lw = Math.max(1, dst.width >> c.dstLevel), lh = Math.max(1, dst.height >> c.dstLevel);
    const whole = sx === 0 && sy === 0 && dx === 0 && dy === 0 && sw === src.width && sh === src.height &&
      dw === sw && dh === sh && lw === sw && lh === sh;
    const gathers = dst.texture.depthOrArrayLayers > 1 || dst.texture.mipLevelCount > 1;
    if (c.srcId !== c.dstId && isDepthFormat(dst.format) && dst.renderView && c.dstLevel === 0 && c.dstLayer === 0 &&
        ((dst.format !== "depth16unorm" && !gathers) || !whole || src.format !== dst.format)) {
      this.blitDepthRect(c, src, dst);
      return;
    }
    if (c.srcId === c.dstId || src.format !== dst.format || !whole ||
        c.dstLevel >= dst.texture.mipLevelCount) {
      this.warnOnce(`copy ${src.format}->${dst.format}`,
        `GPU copy ${src.format} ${sw}x${sh} -> ${dst.format} ${dw}x${dh} (level ${c.dstLevel}) not supported`);
      return;
    }
    this.materialize(c.srcId);
    this.materialize(c.dstId);
    this.touched.add(src.texture);
    this.touched.add(dst.texture);
    this.endPass("copy-depth");
    this.ensureEncoder().copyTextureToTexture({ texture: src.texture }, { texture: dst.texture, mipLevel: c.dstLevel,
      origin: { x: 0, y: 0, z: c.dstLayer } }, [sw, sh, 1]);
    this.stats.copies++;
  }

  /** One depth buffer's rect into another's, scaled (Pokemon Scarlet
   * halves its depth into a 960x540 one for its half-resolution passes):
   * a pass with the destination as its depth attachment, writing the
   * source's texels as frag_depth. Its stencil stays as it was (no shader
   * writes stencil). */
  private blitDepthRect(c: Copy, src: Tex, dst: Tex): void {
    this.materialize(c.srcId);
    this.touched.add(src.texture);
    const pass = this.passFor([], c.dstId);
    if (!pass || !this.scissor(pass, c.dstRect)) return;
    const entries: GPUBindGroupLayoutEntry[] = [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth", viewDimension: "2d-array" } },
    ];
    const { pipeline, layout } = this.simplePipeline("depth-blit", DEPTH_BLIT_SHADER, null, 0,
      { format: dst.format, depthWriteEnabled: true, depthCompare: "always" }, entries);
    const words = [...c.srcRect.map(f32Bits), ...c.dstRect.map(f32Bits)];
    const offset = this.stageWords(words);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.device.createBindGroup({ layout, entries: [
      { binding: 0, resource: { buffer: this.dataBuffer, offset, size: words.length * 4 } },
      { binding: 1, resource: src.sampleView },
    ] }));
    pass.draw(3);
    this.invalidateDrawState();
    this.stats.copies++;
  }

  /** A frame the GPU takes over SLOW_QUEUE_MS to finish holds the guest
   * up (its fences wait): said in the log with what was new in it - a
   * shader the driver takes seconds to compile shows here, not in this
   * thread (TOTK at Lookout Landing stalled ~10 s now and then). */
  /** What this frame has built so far, for the GPU worker's slow-record log. */
  builtThisFrame(): string {
    return `${this.newPipelines} pipelines, ${this.newModules} shader modules (largest ${this.largestNewModule} characters) ` +
      `so far in present ${this.stats.presents + 1}`;
  }

  private watchQueue(): void {
    const present = this.stats.presents, pipelines = this.newPipelines, modules = this.newModules;
    const largest = this.largestNewModule, submitted = performance.now();
    void this.device.queue.onSubmittedWorkDone().then(() => {
      const ms = performance.now() - submitted;
      if (ms < SLOW_QUEUE_MS) return;
      this.host.log("warn", `GPU queue: present ${present} done ${ms.toFixed(0)} ms after its submit ` +
        `(${pipelines} new pipelines, ${modules} new shader modules, largest ${largest} characters)`);
    });
  }

  private present(p: Present): void {
    const src = this.textures.get(p.id);
    const width = p.rect[2] ?? 0, height = p.rect[3] ?? 0;
    if (this.tracePresents > 0) {
      this.tracePresents--;
      this.host.log("info", `trace present ${p.id} ${src ? `${src.format} ${src.width}x${src.height}` : "missing"} rect ${p.rect.join(",")} flags ${p.flags}`);
    }
    if (this.traceFramePresents > 0) this.traceFramePresents--;
    this.traceFrame = this.traceFramePresents > 0;
    if (src && width > 0 && height > 0) this.materialize(p.id);
    const target = src && width > 0 && height > 0 ? this.host.presentTarget(width, height) : null;
    if (!src || !target) {
      this.flush(); /* a dropped one submits too: BUFFER_WRITE_UNREAD counts from it */
      return;
    }
    this.beginPass("present", [{ view: target.view, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      null, [target.width, target.height]);
    const pass = this.pass;
    if (!pass) return;
    const flags = ((p.flags & PRESENT_FLIP_X) ? 1 : 0) | ((p.flags & PRESENT_FLIP_Y) ? 2 : 0);
    /* Colour only: the screen has no alpha (the cleared 1 stays), or a
     * frame the guest leaves transparent shows the page behind it -
     * Animal Crossing's scene changes went white, its dialogs pale. */
    this.blit(pass, src, target.format, p.rect, [0, 0, target.width, target.height], flags,
      GPUColorWrite.RED | GPUColorWrite.GREEN | GPUColorWrite.BLUE);
    this.flush();
    this.stats.presents++;
    this.watchQueue();
    if (this.newPipelines || this.newModules) {
      /* Wall-clock time, to line a page stall up with a burst of builds. */
      this.host.log("info", `new GPU programs at ${((performance.timeOrigin + performance.now()) / 1000).toFixed(1)}: ` +
        `${this.newPipelines} pipelines, ${this.newModules} shader modules (present ${this.stats.presents})` +
        (this.aheadBuilt ? `; ${this.aheadBuilt} pipelines built ahead, ${(this.aheadWaitMs / 1000).toFixed(1)} s waiting for them` : "") +
        (this.skippedDraws ? `; ${this.skippedDraws} draws skipped while building` : "") +
        (this.unskippable.size ? `; waited because: ${[...this.unskippable].map(([w, n]) => `${w} x${n}`).join(", ")}` : ""));
      this.unskippable.clear();
      this.newPipelines = 0;
      this.newModules = 0;
      this.largestNewModule = 0;
      this.aheadBuilt = 0;
      this.aheadWaitMs = 0;
      this.skippedDraws = 0;
    }
    if (this.stats.presents % MEMORY_REPORT_PRESENTS === 0) this.reportMemory();
    this.host.presented(width, height);
  }

  /** Diagnostics: what the GPU holds (estimated from sizes and formats). */
  private reportMemory(): void {
    let render = 0, sampled = 0, renderCount = 0, sampledCount = 0;
    const byFormat = new Map<string, number>();
    const renderShapes = new Map<string, number>(); /* render targets by shape: a leak shows as one that keeps growing */
    for (const t of this.textures.values()) {
      const base = t.width * t.height * t.layers * texelBytes(t.format);
      const bytes = t.levels > 1 ? base + base / 3 : base;
      if (t.renderView) {
        render += bytes;
        renderCount++;
        const shape = `${t.format} ${t.width}x${t.height}${t.layers > 1 ? `x${t.layers}` : ""}`;
        renderShapes.set(shape, (renderShapes.get(shape) ?? 0) + 1);
        continue;
      }
      sampled += bytes;
      sampledCount++;
      const kind = t.format.startsWith("astc") ? "astc" : t.format.startsWith("bc") ? "bc" : t.format;
      byFormat.set(kind, (byFormat.get(kind) ?? 0) + bytes);
    }
    let buffers = 0;
    for (const b of this.buffers.values()) buffers += b.size;
    const mb = (n: number): string => (n / (1024 * 1024)).toFixed(0);
    const commonShapes = [...renderShapes.entries()].sort((x, y) => y[1] - x[1]).slice(0, REPORT_SHAPES)
      .map(([shape, n]) => `${n}x ${shape}`).join(", ");
    /* The largest by area: the resolution the game renders at (docked titles draw larger). */
    const area = (shape: string): number => {
      const [w, h] = (shape.split(" ")[1] ?? "").split("x").map(Number);
      return (w ?? 0) * (h ?? 0);
    };
    const largestShapes = [...renderShapes.keys()].sort((x, y) => area(y) - area(x)).slice(0, REPORT_SHAPES).join(", ");
    this.host.log("info", `GPU memory: render targets ${mb(render)} MB (${renderCount}; most: ${commonShapes}; largest: ${largestShapes}; ` +
      `${this.renderCreates} made, ${this.renderDestroys} destroyed, ${this.unknownDestroys} unknown of ${this.destroysSeen} destroys), textures ${mb(sampled)} MB ` +
      `(${sampledCount}), storage buffers ${mb(buffers)} MB (${this.buffers.size}), shadows ${this.shadows.size}, ` +
      `${this.pipelines.size} pipelines (${this.stats.pipelinesEvicted} evicted, ${this.stats.pipelinesRefused} refused), ${this.codeByHash.size} shaders (${mb(this.shaderBytes)} MB of WGSL, ${this.liveModules.size} live modules, ${this.stats.modulesRemade} made again); in the last ${MEMORY_REPORT_PRESENTS} ` +
      `presents ${mb(this.uploadedBytes)} MB texture uploads, ${mb(this.bufferBytes)} MB buffer uploads (vertices ${mb(this.vertexBytes)}, data ${mb(this.dataBytes)}, ` +
      `pool ${mb(this.poolBytes)}; ${this.bufferWrites} writes), ${this.submits} submits, ${this.bindGroupsMade} bind groups made, ` +
      `${this.stats.draws - this.reportedStats.draws} draws, ${this.stats.passes - this.reportedStats.passes} passes, ` +
      `${this.stats.copies - this.reportedStats.copies} copies, ${this.stats.shadowsReused} shadows reused in all, ${this.stats.dispatches - this.reportedStats.dispatches} dispatches in ${this.computePasses} passes ` +
      `(passes ended by ${[...this.passEnds].sort((a, b) => b[1] - a[1]).map(([r, n]) => `${r} ${n}`).join(", ")}; ` +
      `shadow copies after ${[...this.shadowCopiesBy].sort((a, b) => b[1] - a[1]).map(([r, n]) => `${r} ${n}`).join(", ")}); textures by format: ` +
      [...byFormat].sort((a, b) => b[1] - a[1]).map(([f, n]) => `${f} ${mb(n)} MB`).join(", "));
    this.passEnds.clear();
    this.shadowCopiesBy.clear();
    this.reportedStats = { draws: this.stats.draws, passes: this.stats.passes, copies: this.stats.copies, dispatches: this.stats.dispatches };
    this.uploadedBytes = 0;
    this.bufferBytes = 0;
    this.vertexBytes = 0;
    this.dataBytes = 0;
    this.poolBytes = 0;
    this.submits = 0;
    this.bindGroupsMade = 0;
    this.computePasses = 0;
    this.bufferWrites = 0;
  }
}

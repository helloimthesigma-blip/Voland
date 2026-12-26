/**
 * GPU worker (§6, §13, §16). Phase 3: consumes the framebuffer-slot
 * handoff - parks in Atomics.waitAsync on the publish counter, uploads the
 * newest published slot into a texture and draws it with a fullscreen
 * triangle, then advances the consume counter so the CPU side may reuse
 * the slot. The GPU command ring (Maxwell work) replaces the blit as the
 * main path from Phase 4; the slots stay for final presentation.
 */

import {
  CONSUME_INDEX,
  FRAMEBUFFER_FORMAT_RGBA8,
  FRAMEBUFFER_HEADER_BYTES,
  PUBLISH_INDEX,
  type PublishedFrame,
  newestFrame,
} from "@bindings/framebuffer";
import {
  COMPRESSION_ASTC,
  COMPRESSION_BC,
  CONSUMER_READBACK,
  CONSUMER_READBACK_LATER,
  DEVICE_SUBGROUPS,
  DEVICE_FLOAT32_FILTERABLE,
  DEVICE_LARGE_BUFFERS,
  DEVICE_CLIP_DISTANCES,
  DEVICE_DUAL_SOURCE,
  DEVICE_MORE_TEXTURES,
  DEVICE_NORM16,
  DEVICE_WIDE_VARYINGS,
  GPU_STREAM_MAGIC,
  LARGE_BUFFER_BYTES,
  MORE_TEXTURES_LIMIT,
  WIDE_VARYINGS_LIMIT,
  OFF_CAPACITY,
  OFF_CONSUMER,
  OFF_MAGIC,
  OFF_READ,
  OFF_READBACK_SIGNAL,
  OFF_READ_SIGNAL,
  OFF_RING_BASE,
  OFF_WRITE,
  OFF_WRITE_SIGNAL,
  MARK_RECORDING,
  READBACK_FAILED,
  READBACK_LATER,
  READBACK_OK,
  READBACK_PIXELS,
  READBACK_SEQUENCE,
  REC_MARK,
  REC_PAD,
  REC_PRESENT,
  REC_READBACK,
} from "@bindings/gpu-records";
import { type MemoryLayout, toByteOffset } from "@bindings/layout";
import type { RawPicture } from "@bindings/picture";
import type { GPUToMainMessage, GpuReadbackSurface, MainToGPUMessage } from "@bindings/protocol";
import { GpuExecutor } from "./gpu-executor";
import { PassTimer } from "./gpu-pass-timer";
import { DeviceWatchdog } from "./device-watchdog";
import { ShaderCacheStore } from "./shader-cache";

const self: DedicatedWorkerGlobalScope =
  globalThis as unknown as DedicatedWorkerGlobalScope;

function log(level: "debug" | "info" | "warn" | "error", message: string): void {
  const msg: GPUToMainMessage = { type: "log", level, message };
  self.postMessage(msg);
}

/* After a gpu-trouble report, the same burst of failures stays quiet this long. */
const TROUBLE_REPORT_INTERVAL_MS = 5000;

const BLIT_SHADER = /* wgsl */ `
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var frame_sampler: sampler;

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
};

@vertex fn vs(@builtin(vertex_index) index: u32) -> VertexOut {
  var corners = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  let p = corners[index];
  var out: VertexOut;
  out.position = vec4f(p, 0.0, 1.0);
  out.uv = vec2f((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
  return out;
}

@fragment fn fs(in: VertexOut) -> @location(0) vec4f {
  return textureSample(frame, frame_sampler, in.uv);
}`;

/* Save states: how long a readback waits for the stream to catch up. */
const READBACK_WAIT_MS = 10000;
/* Fallback poll interval where Atomics.waitAsync is missing. */
const POLL_MS = 4;
/* Until the core turns GPU mode on, the stream header is all zeroes. */
const STREAM_IDLE_POLL_MS = 50;
/* Longest the stream loop runs without yielding to the event loop
 * (?busyyield=N overrides): the worker's requestAnimationFrame ticks -
 * the frame pacer's refreshes - only run between tasks. At the 500 ms it
 * was, a stream that never drained kept them waiting: Mario Kart 8
 * Deluxe's races measured a refresh of 18.6-22.9 ms, and frames the game
 * made in time were shown a refresh late. A tick that runs a few ms
 * after its frame's time can still miss the compositor: at 4 ms, 40-113
 * of ~1100 ticks in a race came a refresh late; at 1 ms, 23-65, and
 * 56.3 frames/s were shown against 55.0 (three alternating pairs). */
const STREAM_BUSY_YIELD_MS = 1;
let streamBusyYieldMs = STREAM_BUSY_YIELD_MS;
/* With no record left inside a render pass, the worker waits this long for
 * more before it submits: a submit there stores the pass's targets and loads
 * them again (Pokemon Scarlet's city: 11 submits a frame, 4-5 with the wait,
 * 6% less GPU time) ... */
const STREAM_HOLD_MS = 2;
/* ... but commands wait no longer than this for their submit. */
const STREAM_HOLD_MAX_MS = 8;

/* A yield with no timer clamp (setTimeout(0) waits 4 ms once timers nest):
 * a message to ourselves on a private channel, as cpu.worker.ts does. It
 * carries no data (§6: a scheduling signal only). */
const yieldChannel = new MessageChannel();
let yieldResume: (() => void) | null = null;
yieldChannel.port1.onmessage = () => {
  const resume = yieldResume;
  yieldResume = null;
  resume?.();
};
function yieldTask(): Promise<void> {
  return new Promise((resolve) => {
    yieldResume = resolve;
    yieldChannel.port2.postMessage(null);
  });
}
const OPTIONAL_FEATURES: readonly GPUFeatureName[] = [
  "rg11b10ufloat-renderable", "depth32float-stencil8", "float32-filterable", "float32-blendable",
  "texture-compression-bc", "texture-compression-astc", "depth-clip-control", "texture-formats-tier1",
  "clip-distances", "dual-source-blending",
];
/* Compute warp shuffles and votes need subgroups exactly a warp wide. */
/** Records consumed between publishing the read position to the producer. */
const READ_PUBLISH_RECORDS = 32;
/* A record whose execution (not counting waits for pipelines built ahead) takes this long is logged. */
const SLOW_RECORD_MS = 250;
/* A guest frame the GPU worker spends this long on is logged with where the time went. */
const SLOW_FRAME_MS = 1000;

/** Where the GPU worker's time went between two presents (the slow-frame log). */
class FrameTimes {
  private began = performance.now();
  execute = 0;
  scan = 0;
  flush = 0;
  ahead = 0;
  idle = 0;
  yielded = 0;
  records = 0;

  /** The breakdown of the frame just presented if it was slow, then a fresh count. */
  presented(): string | null {
    const now = performance.now(), total = now - this.began;
    const known = this.execute + this.scan + this.flush + this.ahead + this.idle + this.yielded;
    const report = total < SLOW_FRAME_MS ? null :
      `[gpu] the GPU worker spent ${total.toFixed(0)} ms on one frame: ${this.records} records executing ` +
      `${this.execute.toFixed(0)} ms, scanning ahead ${this.scan.toFixed(0)}, flushing ${this.flush.toFixed(0)}, ` +
      `waiting for pipelines ${this.ahead.toFixed(0)}, for records ${this.idle.toFixed(0)}, ` +
      `yielding ${this.yielded.toFixed(0)}, elsewhere ${(total - known).toFixed(0)}`;
    this.began = now;
    this.execute = this.scan = this.flush = this.ahead = this.idle = this.yielded = 0;
    this.records = 0;
    return report;
  }
}
const WARP_LANES = 32;

type WaitAsync = (a: Int32Array, i: number, v: number, timeout?: number) => { async: boolean; value: Promise<string> | string };
const waitAsync = (Atomics as unknown as { waitAsync?: WaitAsync }).waitAsync;

/** Waits at most `ms` for `word[index]` to leave `seen`; whether it did. */
async function changesWithin(word: Int32Array, index: number, seen: number, ms: number): Promise<boolean> {
  if (!waitAsync) return false;
  const waited = waitAsync(word, index, seen, ms);
  return (waited.async ? await waited.value : waited.value) !== "timed-out";
}

async function waitForChange(word: Int32Array, index: number, seen: number): Promise<void> {
  if (waitAsync) {
    const waited = waitAsync(word, index, seen);
    if (waited.async) await waited.value;
  } else {
    await new Promise((resolve) => setTimeout(resolve, POLL_MS));
  }
}

/**
 * The GPU stream (core/gpu/gpu_stream.h): GPU mode's draws, clears, copies
 * and presents, executed as they are published. Records are read in place
 * from the ring; the read position advances after each one (waking a
 * producer waiting for room).
 */
/* The persistent shader/pipeline cache attaches once both the executor
 * exists and the main thread has said which title is running. */
let activeExecutor: GpuExecutor | null = null;
let runningTitle: string | null = null;
let attachedTitle: string | null = null;
let cacheOff = false; /* ?shadersalt */

function attachShaderCache(): void {
  const executor = activeExecutor;
  const titleId = runningTitle;
  if (!executor || !titleId || cacheOff || attachedTitle === titleId) return;
  attachedTitle = titleId;
  executor.detachPersistentCache();
  void ShaderCacheStore.open(titleId).then(async (opened) => {
    if (!opened || runningTitle !== titleId) return; /* or yet another game started meanwhile */
    const { shaders, pipelines } = opened.contents;
    if (shaders.size > 0) log("info", `shader cache: ${shaders.size} shader(s), ${pipelines.length} pipeline(s) for ${titleId}; building them in the background`);
    const started = performance.now();
    await executor.usePersistentCache(opened.store, opened.contents);
    if (pipelines.length > 0) {
      log("info", `shader cache: ${executor.stats.prewarmed} pipeline(s) ready in ${((performance.now() - started) / 1000).toFixed(1)} s`);
    }
  }).catch((e: unknown) => log("warn", `shader cache unavailable: ${e instanceof Error ? e.message : String(e)}`));
}

/* Diagnostics (debug-gpu-record, tools/perf.mjs gpurecord): the records
 * from the next MARK_RECORDING until `presents` presents, in the replay
 * file's layout (u32 type, u32 payload bytes, the payload), POSTed to `url`
 * a piece at a time (?seq=N, &end=1 on the last). */
const RECORD_PIECE_BYTES = 32 << 20;
const RECORD_HEADER_BYTES = 8;

class StreamRecorder {
  private started = false;
  private seen = 0;
  private pieces: Uint8Array[] = [];
  private pieceBytes = 0;
  private seq = 0;
  private sent = 0;
  private error = "";
  private posting: Promise<void> = Promise.resolve();

  constructor(private readonly url: string, private readonly presents: number) {}

  /** One record; true once the recording has all its presents. */
  take(type: number, payload: Uint8Array): boolean {
    if (!this.started) {
      if (type !== REC_MARK || payload.length < 4 || new DataView(payload.buffer, payload.byteOffset, 4).getUint32(0, true) !== MARK_RECORDING) return false;
      this.started = true;
      log("info", `GPU recording: from the mark, ${this.presents} present(s)`);
    }
    const piece = new Uint8Array(RECORD_HEADER_BYTES + payload.length);
    const header = new DataView(piece.buffer);
    header.setUint32(0, type, true);
    header.setUint32(4, payload.length, true);
    piece.set(payload, RECORD_HEADER_BYTES);
    this.pieces.push(piece);
    this.pieceBytes += piece.length;
    const done = type === REC_PRESENT && ++this.seen >= this.presents;
    if (done || this.pieceBytes >= RECORD_PIECE_BYTES) this.post(done);
    return done;
  }

  private post(last: boolean): void {
    const pieces = this.pieces;
    const bytes = this.pieceBytes;
    const seq = this.seq++;
    this.pieces = [];
    this.pieceBytes = 0;
    this.posting = this.posting.then(async () => {
      if (this.error) return;
      const body = new Uint8Array(bytes);
      let at = 0;
      for (const p of pieces) {
        body.set(p, at);
        at += p.length;
      }
      const res = await fetch(`${this.url}?seq=${seq}${last ? "&end=1" : ""}`, { method: "POST", body, headers: { "content-type": "application/octet-stream" } });
      if (res.ok) this.sent += bytes;
      else this.error = `piece ${seq}: HTTP ${res.status}`;
    }).catch((e: unknown) => { this.error = e instanceof Error ? e.message : String(e); });
    if (!last) return;
    void this.posting.then(() => {
      log(this.error ? "warn" : "info", `GPU recording: ${this.sent} bytes${this.error ? `; ${this.error}` : ""}`);
      const reply: GPUToMainMessage = { type: "debug-gpu-recorded", bytes: this.sent, error: this.error };
      self.postMessage(reply);
    });
  }
}
let recorder: StreamRecorder | null = null;

/** How far the stream consumer has run (bytes; 0 before it starts). */
let streamRead = (): number => 0;

/* Save states: once the stream has run up to `after`, the surfaces' texels
 * (gpu-readback). Replies with nulls when there is no WebGPU executor. */
async function readbackSurfaces(after: number, surfaces: readonly GpuReadbackSurface[]): Promise<void> {
  const deadline = performance.now() + READBACK_WAIT_MS;
  while (streamRead() < after && performance.now() < deadline) await new Promise((resolve) => setTimeout(resolve, POLL_MS));
  const executor = activeExecutor;
  let pixels: (ArrayBuffer | null)[] = surfaces.map(() => null);
  if (!executor) log("warn", "save state: no WebGPU executor to read surfaces back from");
  else if (streamRead() < after) log("warn", "save state: the GPU stream did not catch up; surfaces not read back");
  else pixels = await executor.readbackSurfaces(surfaces);
  const reply: GPUToMainMessage = { type: "gpu-readback", pixels };
  self.postMessage(reply, pixels.filter((p): p is ArrayBuffer => p !== null));
}

/* Pipelines are built ahead of the draws the stream holds (?lookahead=0: as the draws ask). */
let lookAhead = true;

/* Frames on screen. A worker requestAnimationFrame tick is one screen
 * refresh. Unpaced (?framepace=0), a present draws straight into the
 * canvas and is shown at the next refresh. Paced (the default), a present draws into a held
 * texture, and a tick copies the oldest held frame to the canvas once
 * `cadence` refreshes have passed since the last one shown - the whole
 * number of refreshes nearest the recent time between the guest's frames
 * - or at once when another frame is waiting, so no latency builds up.
 * A 30 fps game whose frames land near a refresh boundary otherwise
 * alternates 1 and 3 refreshes (Animal Crossing's island: of 575 frames
 * 72 under 24 ms and 103 at 40-60 ms; paced 53 and 8, and 563 of 624 on
 * the 33 ms cadence). Mario Kart (60 fps) shows more of its frames - two
 * presents within one refresh lose one unpaced (50-53 shown/s vs 55-56);
 * Tears of the Kingdom's ~13 fps lands at 4 refreshes nearly every time.
 * Both modes keep a histogram of the times between frames shown
 * (debug-shown-frames; tools/perf.mjs prints it after each measure). */
const PACE_HELD = 3; /* one drawing, one waiting, one spare: never a wait on a copy */
const PACE_WAITING_MAX = PACE_HELD - 1;
const PACE_MAX_CADENCE = 4; /* refreshes; slower games show each frame as it comes */
const PACE_EMA = 0.1; /* weight of the newest interval in the running means */
const DEFAULT_REFRESH_MS = 1000 / 60;
const REFRESH_SANE_MS = 50; /* longer ticks are stalls, not the display's period */
const SHOWN_BUCKETS_MS = [24, 40, 60, 100, 250]; /* as tools/perf.mjs */
const SHOWN_GAP_MS = 50;
const TICK_MISSED_RATIO = 1.5; /* a tick more than this many refreshes after the last one: a refresh skipped */

/* The newest picture the game presented, for the Capture button. Its
 * texture is drawn over only within a present, which ends by setting this. */
let latestPicture: GPUTexture | null = null;

class FramePacer {
  private readonly held: (GPUTexture | null)[] = new Array<GPUTexture | null>(PACE_HELD).fill(null);
  private readonly waiting: number[] = [];
  private drawing = -1;
  private frameMs = 0;
  private lastArrival = 0;
  private refreshMs = DEFAULT_REFRESH_MS;
  private lastTick = 0;
  private ticks = 0;
  private shownTick = 0;
  private presents = 0;
  private seenPresents = 0;
  private lastShown = 0;
  private windowStart = performance.now();
  private shown = 0;
  private gaps = 0;
  private maxGapMs = 0;
  private histogram = new Array<number>(SHOWN_BUCKETS_MS.length + 1).fill(0);
  /* Refresh ticks in the window: how many, how many came a refresh or more
   * late (the worker busy, or no frame from the compositor), and how long
   * after its frame's time a tick's callback ran at most. */
  private windowTicks = 0;
  private missedTicks = 0;
  private tickLateMaxMs = 0;
  /* How long the GPU took to finish each shown frame's copy (it queues
   * behind the guest's work already submitted). */
  private copies = 0;
  private copyDoneSumMs = 0;
  private copyDoneMaxMs = 0;

  constructor(private readonly renderer: Renderer, private readonly paced: boolean) {
    const tick = (t: number): void => {
      this.tick(t);
      self.requestAnimationFrame(tick);
    };
    self.requestAnimationFrame(tick);
  }

  /** Where a present draws: the canvas, or (paced) a held texture. */
  target(width: number, height: number): { view: GPUTextureView; format: GPUTextureFormat; width: number; height: number } {
    const { renderer } = this;
    if (!this.paced) {
      resizeCanvas(renderer.canvas, width, height);
      return { view: renderer.context.getCurrentTexture().createView(), format: renderer.format, width, height };
    }
    if (this.waiting.length >= PACE_WAITING_MAX) this.waiting.shift(); /* the ticks fell behind: drop the oldest */
    let slot = 0;
    while (this.waiting.includes(slot)) slot++;
    let texture = this.held[slot] ?? null;
    if (!texture || texture.width !== width || texture.height !== height) {
      texture?.destroy();
      texture = renderer.device.createTexture({
        size: [width, height], format: renderer.format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      this.held[slot] = texture;
    }
    this.drawing = slot;
    return { view: texture.createView(), format: renderer.format, width, height };
  }

  /** A present was drawn and submitted. */
  presented(): void {
    this.presents++;
    latestPicture = this.paced ? this.held[this.drawing] ?? null : null; /* the canvas keeps nothing to copy */
    const now = performance.now();
    if (this.lastArrival) {
      const interval = now - this.lastArrival;
      this.frameMs = this.frameMs ? this.frameMs + PACE_EMA * (interval - this.frameMs) : interval;
    }
    this.lastArrival = now;
    if (this.paced && this.drawing >= 0) {
      this.waiting.push(this.drawing);
      this.drawing = -1;
    }
  }

  private cadence(): number {
    return Math.min(PACE_MAX_CADENCE, Math.max(1, Math.round(this.frameMs / this.refreshMs)));
  }

  private tick(t: number): void {
    if (this.lastTick) {
      const period = t - this.lastTick;
      if (period > 0 && period < REFRESH_SANE_MS) this.refreshMs += PACE_EMA * (period - this.refreshMs);
      if (period > TICK_MISSED_RATIO * DEFAULT_REFRESH_MS) this.missedTicks++;
    }
    this.lastTick = t;
    this.ticks++;
    this.windowTicks++;
    this.tickLateMaxMs = Math.max(this.tickLateMaxMs, performance.now() - t);
    if (!this.paced) {
      if (this.presents !== this.seenPresents) {
        this.seenPresents = this.presents;
        this.record(t);
      }
      return;
    }
    if (!this.waiting.length) return;
    if (this.ticks - this.shownTick < this.cadence() && this.waiting.length < PACE_WAITING_MAX) return;
    const slot = this.waiting.shift() ?? 0;
    const texture = this.held[slot];
    if (!texture) return;
    const { renderer } = this;
    resizeCanvas(renderer.canvas, texture.width, texture.height);
    const encoder = renderer.device.createCommandEncoder();
    encoder.copyTextureToTexture({ texture }, { texture: renderer.context.getCurrentTexture() },
      [texture.width, texture.height]);
    renderer.device.queue.submit([encoder.finish()]);
    const submitted = performance.now();
    void renderer.device.queue.onSubmittedWorkDone().then(() => {
      const ms = performance.now() - submitted;
      this.copies++;
      this.copyDoneSumMs += ms;
      this.copyDoneMaxMs = Math.max(this.copyDoneMaxMs, ms);
    });
    this.shownTick = this.ticks;
    this.record(t);
  }

  private record(t: number): void {
    if (this.lastShown) {
      const gap = t - this.lastShown;
      const bucket = SHOWN_BUCKETS_MS.findIndex((limit) => gap < limit);
      const index = bucket < 0 ? SHOWN_BUCKETS_MS.length : bucket;
      this.histogram[index] = (this.histogram[index] ?? 0) + 1;
      this.maxGapMs = Math.max(this.maxGapMs, gap);
      if (gap > SHOWN_GAP_MS) this.gaps++;
    }
    this.lastShown = t;
    this.shown++;
  }

  /** The frames shown since the last report (or reset). */
  report(reset: boolean): string {
    const seconds = (performance.now() - this.windowStart) / 1000;
    const text = `shown frames (${this.paced ? "paced" : "unpaced"}): ${(this.shown / Math.max(seconds, 1e-3)).toFixed(2)}/s` +
      ` | gaps > ${SHOWN_GAP_MS} ms: ${this.gaps} (max ${this.maxGapMs.toFixed(0)} ms)` +
      ` | shown frame times <24/24-40/40-60/60-100/100-250/250+ ms: ${this.histogram.join("/")}` +
      ` | refresh ${this.refreshMs.toFixed(1)} ms, guest frame ${this.frameMs.toFixed(1)} ms, cadence ${this.cadence()}` +
      ` | ticks ${this.windowTicks}, ${this.missedTicks} late, callback late max ${this.tickLateMaxMs.toFixed(1)} ms` +
      ` | copy done after ${(this.copyDoneSumMs / Math.max(this.copies, 1)).toFixed(1)} ms (max ${this.copyDoneMaxMs.toFixed(1)})`;
    if (reset) {
      this.copies = 0;
      this.copyDoneSumMs = 0;
      this.copyDoneMaxMs = 0;
      this.windowTicks = 0;
      this.missedTicks = 0;
      this.tickLateMaxMs = 0;
      this.windowStart = performance.now();
      this.shown = 0;
      this.gaps = 0;
      this.maxGapMs = 0;
      this.histogram = this.histogram.map(() => 0);
    }
    return text;
  }
}

function resizeCanvas(canvas: OffscreenCanvas, width: number, height: number): void {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
}

/* Pacing (init; ?framepace=0 turns it off) and the stream's pacer, for debug-shown-frames. */
let framePace = true;
let gpuTime = 0; /* ?gputime=N: passes listed (1: the timer's default), 0: off */
let pacer: FramePacer | null = null;

/* READBACK (stream version 20): the texture's texels into linear memory,
 * then the answer to the producer, which waits for it (a copy out of a
 * render target that the guest reads on the CPU). */
async function answerReadback(executor: GpuExecutor, buffer: ArrayBufferLike, words: Int32Array,
                              payload: Uint8Array): Promise<void> {
  const v = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  const surface = { id: v.getUint32(0, true), width: v.getUint32(4, true), height: v.getUint32(8, true),
                    bytesPerPixel: v.getUint32(12, true) };
  const dest = Number(v.getBigUint64(16, true));
  const sequence = v.getInt32(24, true);
  if (v.getUint32(28, true) & READBACK_LATER) {
    executor.readbackLater(surface, (pixels) => landReadback(buffer, dest, sequence, pixels));
    return;
  }
  const bytes = surface.width * surface.height * surface.bytesPerPixel;
  const [pixels] = await executor.readbackSurfaces([surface]);
  settleReadback(buffer, words, dest, sequence, bytes, pixels);
}

/** The answer to a READBACK_LATER: the status last, which the producer waits on once the answer is overdue. */
function landReadback(buffer: ArrayBufferLike, dest: number, sequence: number, pixels: Uint8Array | null): void {
  if (pixels) new Uint8Array(buffer, dest + READBACK_PIXELS, pixels.byteLength).set(pixels);
  const answer = new Int32Array(buffer, dest, READBACK_PIXELS / 4);
  answer[READBACK_SEQUENCE / 4] = sequence;
  Atomics.store(answer, 0, pixels ? READBACK_OK : READBACK_FAILED);
  Atomics.notify(answer, 0);
}

/** A READBACK record's answer: its pixels, or failed (null). */
function settleReadback(buffer: ArrayBufferLike, words: Int32Array, dest: number, sequence: number, bytes: number,
                        pixels: ArrayBuffer | null | undefined): void {
  const status = new DataView(buffer, dest, READBACK_PIXELS);
  if (pixels && pixels.byteLength === bytes) {
    new Uint8Array(buffer, dest + READBACK_PIXELS, bytes).set(new Uint8Array(pixels));
    status.setUint32(0, READBACK_OK, true);
  } else {
    status.setUint32(0, READBACK_FAILED, true);
  }
  Atomics.store(words, OFF_READBACK_SIGNAL / 4, sequence);
  Atomics.notify(words, OFF_READBACK_SIGNAL / 4);
}

/* The device-alive check's copy (workers/device-watchdog.ts). */
const WATCHDOG_WORD = 0xc0ffee;
const WATCHDOG_BYTES = 16;
const WATCHDOG_TICK_MS = 1000;

/** Copies a known word through the device; true when it reads back. */
async function deviceRunsWork(device: GPUDevice): Promise<boolean> {
  const src = device.createBuffer({ size: WATCHDOG_BYTES, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const dst = device.createBuffer({ size: WATCHDOG_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    device.queue.writeBuffer(src, 0, new Uint32Array([WATCHDOG_WORD, 0, 0, 0]));
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(src, 0, dst, 0, WATCHDOG_BYTES);
    device.queue.submit([encoder.finish()]);
    await dst.mapAsync(GPUMapMode.READ);
    const alive = new Uint32Array(dst.getMappedRange())[0] === WATCHDOG_WORD;
    dst.unmap();
    return alive;
  } finally {
    src.destroy();
    dst.destroy();
  }
}

/** The page's watchdog for this device: stalls are logged (test harnesses
 * stop the browser on that line) and reported to main (the guest pauses). */
function watchDevice(device: GPUDevice): DeviceWatchdog {
  const watchdog = new DeviceWatchdog({
    probe: () => deviceRunsWork(device),
    now: () => performance.now(),
    onStall: (detail) => {
      log("error", `[gpu] the GPU stopped running work (${detail}): nothing more is sent to it`);
      const msg: GPUToMainMessage = { type: "gpu-trouble", reason: "stalled", detail };
      self.postMessage(msg);
    },
    onSlow: (seconds) => log("warn", `[gpu] the device has not answered a check for ${seconds} s`),
  });
  const timer = setInterval(() => {
    watchdog.tick();
    if (watchdog.stalled) clearInterval(timer);
  }, WATCHDOG_TICK_MS);
  return watchdog;
}

let deviceWatchdog: DeviceWatchdog | null = null;
let captureDevice: GPUDevice | null = null;

const COPY_ROW_ALIGN = 256; /* WebGPU's for texture to buffer copies */
const PICTURE_TEXEL_BYTES = 4; /* RGBA8 and BGRA8 */

/** The newest picture's texels, or null (nothing shown yet, a stalled device). */
async function capturePicture(device: GPUDevice): Promise<RawPicture | null> {
  const texture = latestPicture;
  if (!texture || deviceWatchdog?.stalled) return null;
  const { width, height } = texture;
  const bytesPerRow = Math.ceil((width * PICTURE_TEXEL_BYTES) / COPY_ROW_ALIGN) * COPY_ROW_ALIGN;
  device.pushErrorScope("validation");
  const buffer = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height]);
  device.queue.submit([encoder.finish()]);
  const failed = device.popErrorScope();
  try {
    const error = await failed;
    if (error) throw new Error(error.message);
    await buffer.mapAsync(GPUMapMode.READ);
    return { pixels: buffer.getMappedRange().slice(0), width, height, bytesPerRow, bgra: texture.format.startsWith("bgra") };
  } finally {
    buffer.destroy();
  }
}

async function consumeStream(renderer: Renderer, memory: WebAssembly.Memory, headerBase: number): Promise<void> {
  const buffer = memory.buffer;
  const words = new Int32Array(buffer, headerBase, 16);
  const wide = new BigInt64Array(buffer, headerBase, 6);
  streamRead = () => Number(Atomics.load(wide, OFF_READ / 8));
  while (Atomics.load(words, OFF_MAGIC / 4) !== GPU_STREAM_MAGIC) {
    await new Promise((resolve) => setTimeout(resolve, STREAM_IDLE_POLL_MS));
  }
  const ringBase = Number(Atomics.load(wide, OFF_RING_BASE / 8));
  const capacity = Number(Atomics.load(wide, OFF_CAPACITY / 8));
  log("info", `GPU stream: ring 0x${ringBase.toString(16)} (${capacity >> 10} KiB)`);
  let presented = 0;
  const frames = new FramePacer(renderer, framePace);
  pacer = frames;
  if (framePace) log("info", "frame pacing on: frames shown on an even cadence");
  const times = new FrameTimes();
  const executor = new GpuExecutor(renderer.device, {
    presentTarget: (width, height) => frames.target(width, height),
    presented: (width, height) => {
      if (++presented === 1) log("info", `first WebGPU frame presented: ${width}x${height}`);
      webgpuPresents++;
      frames.presented();
      const slow = times.presented();
      if (slow) log("warn", slow);
    },
    log,
  });
  activeExecutor = executor;
  const watchdog = watchDevice(renderer.device);
  deviceWatchdog = watchdog;
  Atomics.or(words, OFF_CONSUMER / 4, CONSUMER_READBACK | CONSUMER_READBACK_LATER); /* this consumer answers READBACK records */
  if (gpuTime && renderer.device.features.has("timestamp-query")) {
    executor.timePasses(new PassTimer(renderer.device, gpuTime));
    log("info", "GPU time per pass on (timestamp queries)");
  }
  attachShaderCache();
  let yielded = performance.now();
  const ring = new DataView(buffer); /* record headers, read in place */
  for (;;) {
    const seen = Atomics.load(words, OFF_WRITE_SIGNAL / 4);
    let write = Number(Atomics.load(wide, OFF_WRITE / 8));
    let read = Number(Atomics.load(wide, OFF_READ / 8));
    let unpublished = 0;
    if (lookAhead) {
      const scanBegan = performance.now();
      executor.scanAhead(buffer, ringBase, capacity, read, write);
      times.scan += performance.now() - scanBegan;
    }
    while (read < write) {
      const at = ringBase + (read % capacity);
      const type = ring.getUint32(at, true);
      const size = ring.getUint32(at + 4, true);
      if (type !== REC_PAD && watchdog.stalled) {
        /* Nothing more goes to a device that stopped running work; the
         * producer still gets its space and its readbacks (failed). */
        if (type === REC_READBACK) {
          const v = new DataView(buffer, at + 8, size - 8);
          const dest = Number(v.getBigUint64(16, true)), sequence = v.getInt32(24, true);
          if (v.getUint32(28, true) & READBACK_LATER) landReadback(buffer, dest, sequence, null);
          else settleReadback(buffer, words, dest, sequence, 0, null);
        }
      } else if (type !== REC_PAD) {
        const payload = new Uint8Array(buffer, at + 8, size - 8);
        if (recorder?.take(type, payload)) recorder = null;
        if (type === REC_READBACK) await answerReadback(executor, buffer, words, payload);
        let began = performance.now(), spent = 0;
        for (let wait = executor.execute(type, payload); wait; wait = executor.execute(type, payload)) {
          spent += performance.now() - began;
          /* The draw's pipeline is being built (scanAhead). What came before
           * goes to the GPU, the producer gets its space - what it writes
           * meanwhile is scanned too, and builds alongside. */
          const flushBegan = performance.now();
          executor.flush();
          times.flush += performance.now() - flushBegan;
          Atomics.store(wide, OFF_READ / 8, BigInt(read));
          Atomics.add(words, OFF_READ_SIGNAL / 4, 1);
          Atomics.notify(words, OFF_READ_SIGNAL / 4);
          unpublished = 0;
          const waited = performance.now();
          await wait;
          yielded = performance.now();
          executor.noteAheadWait(yielded - waited);
          times.ahead += yielded - waited;
          write = Number(Atomics.load(wide, OFF_WRITE / 8));
          executor.scanAhead(buffer, ringBase, capacity, read, write);
          began = performance.now();
          times.scan += began - yielded;
        }
        spent += performance.now() - began;
        times.execute += spent;
        times.records++;
        if (type === REC_PRESENT) watchdog.check();
        if (spent >= SLOW_RECORD_MS) {
          log("warn", `[gpu] a ${size}-byte record of type ${type} took the GPU worker ${spent.toFixed(0)} ms ` +
            `(${executor.builtThisFrame()})`);
        }
      }
      read += size;
      const busy = performance.now() - yielded > streamBusyYieldMs;
      /* The producer learns of the space a few records at a time: a BigInt
       * and a notify per record were a GPU-worker cost of their own. */
      if (++unpublished >= READ_PUBLISH_RECORDS || read >= write || busy) {
        Atomics.store(wide, OFF_READ / 8, BigInt(read));
        Atomics.add(words, OFF_READ_SIGNAL / 4, 1);
        Atomics.notify(words, OFF_READ_SIGNAL / 4);
        unpublished = 0;
      }
      if (busy && read < write) { /* a refresh may be due: let its tick run */
        const yieldBegan = performance.now();
        await yieldTask();
        yielded = performance.now();
        times.yielded += yielded - yieldBegan;
      }
    }
    if (executor.inPass() && performance.now() - executor.pendingSince() < STREAM_HOLD_MAX_MS) {
      if (Number(Atomics.load(wide, OFF_WRITE / 8)) !== write) continue;
      const holdBegan = performance.now();
      const more = await changesWithin(words, OFF_WRITE_SIGNAL / 4, seen, STREAM_HOLD_MS);
      yielded = performance.now();
      times.idle += yielded - holdBegan;
      if (more) continue;
    }
    const flushBegan = performance.now();
    executor.flush();
    const flushed = performance.now() - flushBegan;
    times.flush += flushed;
    if (flushed >= SLOW_RECORD_MS) {
      const f = executor.lastFlush;
      log("warn", `[gpu] a flush took the GPU worker ${flushed.toFixed(0)} ms (pass end ${f.endPass.toFixed(0)}, ` +
        `writes ${f.write.toFixed(0)} for ${(f.bytes / 1048576).toFixed(1)} MiB, finish ${f.finish.toFixed(0)}, submit ${f.submit.toFixed(0)})`);
    }
    if (Number(Atomics.load(wide, OFF_WRITE / 8)) === write) {
      const idleBegan = performance.now();
      await waitForChange(words, OFF_WRITE_SIGNAL / 4, seen);
      yielded = performance.now();
      times.idle += yielded - idleBegan;
    } else if (performance.now() - yielded > streamBusyYieldMs) {
      /* An unpaced guest keeps the ring full and this loop never waits:
       * let refresh ticks and queued messages (debug-dump-targets) run. */
      const yieldBegan = performance.now();
      await yieldTask();
      yielded = performance.now();
      times.yielded += yielded - yieldBegan;
    }
  }
}

interface Renderer {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly context: GPUCanvasContext;
  readonly canvas: OffscreenCanvas;
  readonly pipeline: GPURenderPipeline;
  readonly sampler: GPUSampler;
  texture: GPUTexture | null;
  bindGroup: GPUBindGroup | null;
}

function present(renderer: Renderer, buffer: ArrayBufferLike, regionBase: number, frame: PublishedFrame): void {
  if (frame.format !== FRAMEBUFFER_FORMAT_RGBA8 || frame.width === 0 || frame.height === 0) return;
  const { device } = renderer;
  if (!renderer.texture || renderer.texture.width !== frame.width || renderer.texture.height !== frame.height) {
    renderer.texture?.destroy();
    renderer.texture = device.createTexture({
      size: { width: frame.width, height: frame.height },
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
    });
    renderer.bindGroup = device.createBindGroup({
      layout: renderer.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: renderer.texture.createView() },
        { binding: 1, resource: renderer.sampler },
      ],
    });
    renderer.canvas.width = frame.width;
    renderer.canvas.height = frame.height;
  }
  const pixels = new Uint8Array(buffer, regionBase + frame.pixelOffset, frame.stride * frame.height);
  device.queue.writeTexture({ texture: renderer.texture }, pixels,
    { bytesPerRow: frame.stride, rowsPerImage: frame.height }, { width: frame.width, height: frame.height });
  latestPicture = renderer.texture;

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: renderer.context.getCurrentTexture().createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
      loadOp: "clear",
      storeOp: "store",
    }],
  });
  if (renderer.bindGroup) {
    pass.setPipeline(renderer.pipeline);
    pass.setBindGroup(0, renderer.bindGroup);
    pass.draw(3);
  }
  pass.end();
  device.queue.submit([encoder.finish()]);
}

/* WebGPU presents so far (consumeStream), and software frames logged after them. */
let webgpuPresents = 0;
let mixedLogged = 0;
const MIXED_PRESENT_LOGS = 5;

async function consumeFrames(renderer: Renderer, memory: WebAssembly.Memory, regionBase: number): Promise<void> {
  const counters = new Int32Array(memory.buffer, regionBase, 2);
  const header = new DataView(memory.buffer, regionBase, FRAMEBUFFER_HEADER_BYTES);
  const waitAsync = (Atomics as unknown as {
    waitAsync?: (a: Int32Array, i: number, v: number) => { async: boolean; value: Promise<string> | string };
  }).waitAsync;
  let presented = 0;
  for (;;) {
    const published = Atomics.load(counters, PUBLISH_INDEX);
    if (published !== Atomics.load(counters, CONSUME_INDEX)) {
      const frame = newestFrame(header, published);
      if (frame) present(renderer, memory.buffer, regionBase, frame);
      Atomics.store(counters, CONSUME_INDEX, published);
      Atomics.notify(counters, CONSUME_INDEX);
      if (++presented === 1 && frame) log("info", `first frame presented: ${frame.width}x${frame.height}`);
      /* Both paths draw into one canvas: a software frame after WebGPU
       * ones replaces the GPU's picture (diagnostics, a few times). */
      if (frame && webgpuPresents > 0 && mixedLogged < MIXED_PRESENT_LOGS) {
        mixedLogged++;
        log("warn", `software frame presented after ${webgpuPresents} WebGPU frames: ${frame.width}x${frame.height}`);
      }
    }
    if (waitAsync) {
      const waited = waitAsync(counters, PUBLISH_INDEX, published);
      if (waited.async) await waited.value;
    } else {
      await new Promise((resolve) => setTimeout(resolve, POLL_MS));
    }
  }
}

async function init(canvas: OffscreenCanvas, memory: WebAssembly.Memory, layout: MemoryLayout): Promise<void> {
  const regionBase = toByteOffset(layout.framebufferSlotBase);
  log("debug", `layout handshake: framebufferSlotBase=0x${regionBase.toString(16)}`);

  if (!("gpu" in navigator)) {
    const err: GPUToMainMessage = { type: "error", message: "WebGPU unavailable inside worker" };
    self.postMessage(err);
    return;
  }
  const gpu = (navigator as Navigator & { gpu: GPU }).gpu;
  const adapter = await gpu.requestAdapter();
  if (!adapter) {
    const err: GPUToMainMessage = { type: "error", message: "requestAdapter() returned null" };
    self.postMessage(err);
    return;
  }
  const adapterInfo = (adapter as unknown as { info?: { subgroupMinSize?: number; subgroupMaxSize?: number } }).info;
  const warpSubgroups = adapter.features.has("subgroups") && adapterInfo?.subgroupMinSize === WARP_LANES &&
    adapterInfo.subgroupMaxSize === WARP_LANES;
  const requiredFeatures: GPUFeatureName[] = [
    ...OPTIONAL_FEATURES.filter((f) => adapter.features.has(f)),
    ...(warpSubgroups ? ["subgroups" as GPUFeatureName] : []),
    ...(gpuTime && adapter.features.has("timestamp-query") ? ["timestamp-query" as GPUFeatureName] : []),
  ];
  // Wider G-buffers than the default 32 bytes per sample: MK8DX binds six
  // RG11B10 targets (48 bytes). Take what the adapter offers.
  const requiredLimits: Record<string, number> = {
    maxColorAttachmentBytesPerSample: adapter.limits.maxColorAttachmentBytesPerSample,
    /* The default 8192 is below what titles allocate (Nine Sols: a
     * 4104x8196 texture); most adapters offer 16384. */
    maxTextureDimension2D: adapter.limits.maxTextureDimension2D,
    /* Above the default 128 / 256 MiB the vertex pool may grow when a
     * scene's meshes do not fit it (DEVICE_LARGE_BUFFERS). */
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize,
    /* Above the default 16, draws pass more varyings (DEVICE_WIDE_VARYINGS):
     * Tears of the Kingdom's smoke reads more than 14 vectors. */
    maxInterStageShaderVariables: adapter.limits.maxInterStageShaderVariables,
    maxVertexAttributes: adapter.limits.maxVertexAttributes,
    /* Above the default 16, draws sample more textures (DEVICE_MORE_TEXTURES):
     * Kirby and the Forgotten Land's terrain blends its layers from 17. */
    maxSampledTexturesPerShaderStage: adapter.limits.maxSampledTexturesPerShaderStage,
  };
  const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  /* One report per burst: an exhausted device fails every allocation. A
   * lost device is always reported (it often follows such a burst). */
  let lastTroubleMs = -Infinity;
  const reportTrouble = (reason: "out-of-memory" | "device-lost", detail: string): void => {
    if (reason === "out-of-memory" && performance.now() - lastTroubleMs < TROUBLE_REPORT_INTERVAL_MS) return;
    lastTroubleMs = performance.now();
    const msg: GPUToMainMessage = { type: "gpu-trouble", reason, detail };
    self.postMessage(msg);
  };
  device.addEventListener("uncapturederror", (e: Event) => {
    const error = (e as GPUUncapturedErrorEvent).error;
    log("error", `WebGPU: ${error.message.split("\n")[0] ?? ""}`);
    if (error instanceof GPUOutOfMemoryError) reportTrouble("out-of-memory", error.message.split("\n")[0] ?? "");
  });
  device.lost.then((info) => {
    log("error", `WebGPU device lost (${info.reason}): ${info.message}`);
    if (info.reason !== "destroyed") reportTrouble("device-lost", info.message);
  }).catch(() => undefined);
  const context = canvas.getContext("webgpu") as GPUCanvasContext | null;
  if (!context) {
    const err: GPUToMainMessage = { type: "error", message: "getContext('webgpu') returned null" };
    self.postMessage(err);
    return;
  }
  const format = gpu.getPreferredCanvasFormat();
  /* COPY_DST: FramePacer copies held frames in. */
  context.configure({ device, format, alphaMode: "opaque", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST });

  const module = device.createShaderModule({ code: BLIT_SHADER });
  const pipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: { module, entryPoint: "vs" },
    fragment: { module, entryPoint: "fs", targets: [{ format }] },
    primitive: { topology: "triangle-list" },
  });
  const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  const renderer: Renderer = { device, format, context, canvas, pipeline, sampler, texture: null, bindGroup: null };

  log("info", `WebGPU ready, format=${format}`);
  const ready: GPUToMainMessage = {
    type: "ready",
    adapterName: ((adapter as unknown as { info?: { vendor?: string } }).info?.vendor) ?? null,
    streamRenderer: true,
    textureCompression: (device.features.has("texture-compression-bc") ? COMPRESSION_BC : 0) |
      (device.features.has("texture-compression-astc") ? COMPRESSION_ASTC : 0) |
      (warpSubgroups && device.features.has("subgroups" as GPUFeatureName) ? DEVICE_SUBGROUPS : 0) |
      (device.features.has("float32-filterable") ? DEVICE_FLOAT32_FILTERABLE : 0) |
      (device.features.has("texture-formats-tier1") ? DEVICE_NORM16 : 0) |
      (device.features.has("clip-distances") ? DEVICE_CLIP_DISTANCES : 0) |
      (device.features.has("dual-source-blending") ? DEVICE_DUAL_SOURCE : 0) |
      (device.limits.maxStorageBufferBindingSize >= LARGE_BUFFER_BYTES && device.limits.maxBufferSize >= LARGE_BUFFER_BYTES
        ? DEVICE_LARGE_BUFFERS : 0) |
      (device.limits.maxInterStageShaderVariables >= WIDE_VARYINGS_LIMIT &&
        device.limits.maxVertexAttributes >= WIDE_VARYINGS_LIMIT ? DEVICE_WIDE_VARYINGS : 0) |
      (device.limits.maxSampledTexturesPerShaderStage >= MORE_TEXTURES_LIMIT ? DEVICE_MORE_TEXTURES : 0),
  };
  self.postMessage(ready);
  captureDevice = device;

  consumeFrames(renderer, memory, regionBase).catch((e: unknown) => {
    log("error", `frame consumer stopped: ${e instanceof Error ? e.message : String(e)}`);
  });
  consumeStream(renderer, memory, toByteOffset(layout.gpuRingBase)).catch((e: unknown) => {
    log("error", `GPU stream consumer stopped: ${e instanceof Error ? e.stack ?? e.message : String(e)}`);
  });
}

self.addEventListener("message", (event: MessageEvent<MainToGPUMessage>) => {
  if (event.data.type === "debug-nan-scan") {
    const executor = activeExecutor;
    if (!executor) return;
    executor.debugTargets(1).then((targets) => {
      const bad = targets.flatMap((t) => {
        if (!t.floats) return [];
        let n = 0;
        for (const v of t.floats) if (!Number.isFinite(v)) n++;
        return n ? [`${t.id} ${t.format} ${t.width}x${t.height}: ${n}`] : [];
      });
      const reply: GPUToMainMessage = { type: "debug-nan-scanned", report: `${targets.length} targets; ${bad.length ? bad.join("; ") : "no NaN"}` };
      self.postMessage(reply);
    }).catch((e: unknown) => log("error", `debug-nan-scan: ${String(e)}`));
    return;
  }
  if (event.data.type === "debug-gpu-record") {
    recorder = new StreamRecorder(event.data.url, event.data.presents);
    const reply: GPUToMainMessage = { type: "debug-gpu-record-armed" };
    self.postMessage(reply);
    return;
  }
  if (event.data.type === "debug-shown-frames") {
    const reply: GPUToMainMessage = {
      type: "debug-shown-frames",
      report: (pacer?.report(event.data.reset) ?? "shown frames: no WebGPU stream yet") +
        (gpuTime ? `\n${activeExecutor?.passTimeReport(event.data.reset) ?? ""}` : ""),
    };
    self.postMessage(reply);
    return;
  }
  if (event.data.type === "debug-dump-targets") {
    const executor = activeExecutor;
    log("info", `debug-dump-targets: ${executor ? "reading back" : "no WebGPU executor"}`);
    if (!executor) return;
    executor.debugTargets(event.data.minTexels).then((targets) => {
      log("info", `debug-dump-targets: ${targets.length} target(s)`);
      const reply: GPUToMainMessage = { type: "debug-targets", targets };
      self.postMessage(reply, targets.flatMap((t) => (t.floats ? [t.rgba.buffer, t.floats.buffer] : [t.rgba.buffer])));
    }).catch((e: unknown) => log("error", `debug-dump-targets: ${String(e)}`));
    return;
  }
  if (event.data.type === "gpu-readback") {
    readbackSurfaces(event.data.after, event.data.surfaces).catch((e: unknown) => {
      log("error", `save state readback: ${e instanceof Error ? e.message : String(e)}`);
      const reply: GPUToMainMessage = { type: "gpu-readback", pixels: [] };
      self.postMessage(reply);
    });
    return;
  }
  if (event.data.type === "capture") {
    const reply = (picture: RawPicture | null): void =>
      self.postMessage({ type: "captured", picture } satisfies GPUToMainMessage, picture ? [picture.pixels] : []);
    if (!captureDevice) reply(null);
    else capturePicture(captureDevice).then(reply, (e: unknown) => {
      log("warn", `capture: ${e instanceof Error ? e.message : String(e)}`);
      reply(null);
    });
    return;
  }
  if (event.data.type === "title") {
    runningTitle = event.data.titleId;
    attachShaderCache();
    return;
  }
  if (event.data.type === "init") {
    if (event.data.trivialShaders) (globalThis as { TRIVIAL_SHADERS?: boolean }).TRIVIAL_SHADERS = true;
    if (event.data.patchShader) (globalThis as { PATCH_SHADER?: unknown }).PATCH_SHADER = event.data.patchShader;
    if (event.data.noWriteStaging) (globalThis as { NO_WRITE_STAGING?: boolean }).NO_WRITE_STAGING = true;
    lookAhead = !event.data.noLookAhead;
    framePace = event.data.framePace;
    gpuTime = event.data.gpuTime;
    if (event.data.busyYieldMs > 0) streamBusyYieldMs = event.data.busyYieldMs;
    if (event.data.skipBuilding) (globalThis as { SKIP_BUILDING?: number }).SKIP_BUILDING = event.data.skipBuilding;
    if (event.data.shaderSalt) {
      (globalThis as { SHADER_SALT?: number }).SHADER_SALT = event.data.shaderSalt;
      cacheOff = true; /* a first visit every time: nothing kept, nothing built from what was */
    }
    init(event.data.canvas, event.data.memory, event.data.layout).catch((e: unknown) => {
      const err: GPUToMainMessage = {
        type: "error",
        message: `init threw: ${e instanceof Error ? e.message : String(e)}`,
      };
      self.postMessage(err);
    });
  }
});

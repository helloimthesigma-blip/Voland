/**
 * The §14 audio drainer: an AudioWorkletProcessor reading the core's
 * audio ring straight out of the shared WebAssembly memory on the
 * real-time audio thread. Never waits; outputs silence on underrun (and
 * counts it); resamples by the §14 PI-controlled ratio (ring-control.ts)
 * with linear interpolation. Below full speed (the core producing less
 * than real time), it time-stretches instead (slow-stretch.ts): continuous
 * sound at the original pitch instead of clicking bursts and gaps. While
 * the core is stopped (paused, loading) it is silent, and starts again once
 * the ring holds the setpoint's cushion of new sound.
 *
 * Ring (core/audio/audio_ring.h): +0 write index, +4 read index (u32
 * frames), +8 float32 stereo frames.
 */
import { nextRatio, nextSetpoint, type RateState, type SetpointState } from "./ring-control.ts";
import { PlaybackGate, type RingAccess, SlowStretch } from "./slow-stretch.ts";
import { SoundMeter } from "./sound-meter.ts";

/* The AudioWorkletGlobalScope surface this module uses (not in lib.dom). */
declare abstract class AudioWorkletProcessor {
  readonly port: MessagePort;
  constructor(options?: unknown);
  abstract process(inputs: Float32Array[][], outputs: Float32Array[][], parameters: Record<string, Float32Array>): boolean;
}
declare function registerProcessor(name: string, ctor: new (options: { processorOptions: RingOptions }) => AudioWorkletProcessor): void;

interface HeardReport {
  readonly blocks: number;
  readonly soundFrames: number;
  readonly peakLeft: number;
  readonly peakRight: number;
  readonly silentPieces: number;
  readonly sidesApart: number;
  readonly underruns: number;
  readonly dropouts: number;
}

export interface RingOptions {
  readonly memory: WebAssembly.Memory;
  readonly ringBase: number;
  readonly capacityFrames: number;
  /** A fixed fill for the rate controller to steer to, as a fraction of
   * the ring (?audiofill=F); without it the setpoint adapts (nextSetpoint). */
  readonly setpointFraction?: number;
}

/** The adaptive setpoint's range, as fractions of the ring (§14): ~43 ms
 * to ~85 ms of an 8192-frame ring, the rest headroom for bursts. */
const SETPOINT_BASE = 0.25;
const SETPOINT_MAX = 0.5;

const CHANNELS = 2;
const HEADER_WORDS = 2;
const REPORT_EVERY_BLOCKS = 94; // ~250ms of 128-frame blocks at 48kHz

class RingProcessor extends AudioWorkletProcessor {
  private readonly indices: Int32Array;
  private readonly frames: Float32Array;
  private readonly capacity: number;
  private rate: RateState = { integral: 0 };
  private phase = 0; // fractional position past the read index
  private underruns = 0;
  /** Runs of silence (each counted once, however many frames it lasts). */
  private dropouts = 0;
  private readonly meter = new SoundMeter();
  private starved = false;
  /** Sound has reached the setpoint once: dropouts before it are the boot's silence. */
  private primed = false;
  private setpoint: SetpointState;
  private readonly fixedSetpoint: boolean;
  private blocks = 0;
  private readonly gate = new PlaybackGate();
  private readonly stretch = new SlowStretch();
  private readonly ring: RingAccess;

  constructor(options: { processorOptions: RingOptions }) {
    super(options);
    const { memory, ringBase, capacityFrames, setpointFraction } = options.processorOptions;
    this.capacity = capacityFrames;
    this.fixedSetpoint = setpointFraction !== undefined;
    this.setpoint = { frames: Math.round(capacityFrames * (setpointFraction ?? SETPOINT_BASE)), quietBlocks: 0 };
    this.indices = new Int32Array(memory.buffer, ringBase, HEADER_WORDS);
    this.frames = new Float32Array(memory.buffer, ringBase + HEADER_WORDS * 4, capacityFrames * CHANNELS);
    const indices = this.indices;
    this.ring = {
      frames: this.frames,
      capacity: capacityFrames,
      writeIndex: () => Atomics.load(indices, 0) >>> 0,
      readIndex: () => Atomics.load(indices, 1) >>> 0,
      setReadIndex: (index) => { Atomics.store(indices, 1, index | 0); },
    };
  }

  /** The part every report has. */
  private heard(): HeardReport {
    const { peakLeft, peakRight, silentPieces, sidesApart, soundFrames } = this.meter;
    return { blocks: this.blocks, soundFrames, peakLeft, peakRight, silentPieces, sidesApart, underruns: this.underruns, dropouts: this.dropouts };
  }

  process(_inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    const out = outputs[0];
    const left = out?.[0];
    const right = out?.[1] ?? left;
    if (!left || !right) return true;
    const write = Atomics.load(this.indices, 0) >>> 0;
    const fill = (write - (Atomics.load(this.indices, 1) >>> 0)) >>> 0;
    /* Below full speed: stretch (no gaps or clicks). At full speed the
     * plain path below runs, adding no latency. */
    const before = this.gate.mode;
    const mode = this.gate.next(write, left.length, fill, this.setpoint.frames);
    if (before === "stretch" && mode !== "stretch") this.stretch.reset();
    if (mode === "stretch") {
      this.stretch.render(this.ring, left, right, this.gate.speed);
      this.meter.add(left, right);
      if (++this.blocks % REPORT_EVERY_BLOCKS === 0) {
        this.port.postMessage({ ...this.heard(), fill: (write - (Atomics.load(this.indices, 1) >>> 0)) >>> 0, ratio: 1, speed: this.gate.speed, stretching: true });
      }
      return true;
    }
    if (mode === "wait") {
      left.fill(0);
      right.fill(0);
      this.meter.add(left, right);
      /* What is left from before the stop was heard already (or is a scrap). */
      if (this.gate.stopped && fill > 0) this.ring.setReadIndex(write);
      if (++this.blocks % REPORT_EVERY_BLOCKS === 0) {
        this.port.postMessage({ ...this.heard(), fill, ratio: 1, setpoint: this.setpoint.frames });
      }
      return true;
    }
    let read = Atomics.load(this.indices, 1) >>> 0;
    const step = nextRatio(this.rate, fill, this.capacity, this.setpoint.frames);
    const dropoutsBefore = this.dropouts;
    this.rate = step.state;
    let available = fill;
    for (let i = 0; i < left.length; i++) {
      if (available < 2) { // need this frame and the next to interpolate
        left[i] = 0;
        right[i] = 0;
        this.underruns++;
        if (!this.starved) this.dropouts++;
        this.starved = true;
        continue;
      }
      this.starved = false;
      const a = (read % this.capacity) * CHANNELS;
      const b = ((read + 1) % this.capacity) * CHANNELS;
      const t = this.phase;
      left[i] = (this.frames[a] ?? 0) * (1 - t) + (this.frames[b] ?? 0) * t;
      right[i] = (this.frames[a + 1] ?? 0) * (1 - t) + (this.frames[b + 1] ?? 0) * t;
      this.phase += step.ratio;
      const whole = Math.floor(this.phase);
      this.phase -= whole;
      read = (read + whole) >>> 0;
      available -= whole;
    }
    Atomics.store(this.indices, 1, read | 0);
    this.meter.add(left, right);
    if (fill >= this.setpoint.frames) this.primed = true;
    if (!this.fixedSetpoint) {
      this.setpoint = nextSetpoint(this.setpoint, this.primed && this.dropouts > dropoutsBefore,
                                   Math.round(this.capacity * SETPOINT_BASE), Math.round(this.capacity * SETPOINT_MAX));
    }
    if (++this.blocks % REPORT_EVERY_BLOCKS === 0) {
      this.port.postMessage({ ...this.heard(), fill, ratio: step.ratio,
                              setpoint: this.setpoint.frames });
    }
    return true;
  }
}

registerProcessor("voland-audio-ring", RingProcessor);

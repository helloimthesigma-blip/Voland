/**
 * Test-only hook for the Playwright boot e2e (e2e/boot.spec.ts, CLAUDE.md's
 * `npm run e2e`). Exposes exactly the two pre-wasm boot milestones the e2e
 * spec needs to assert - crossOriginIsolated and the full shared-memory
 * allocation succeeding - without needing the compiled core.wasm to exist.
 * Not a general debugging API: see docs/DESIGN.md §23 for that (Phase 6+,
 * window.__VOLAND_MEMORY__ / __VOLAND_TRACE_METADATA__).
 */

export interface VolandE2EBootMilestone {
  readonly crossOriginIsolated: boolean;
  readonly allocatedMemoryBytes: number;
}

/** The audio worklet's latest report (src/audio/audio-output.ts). */
export interface VolandAudioReport {
  readonly blocks: number;
  readonly underruns: number;
  /** Frames (48 kHz) that held sound since the page started; a game that starts itself again
   * goes on in the same output (startAudioOutput), so all of these run on. */
  readonly soundFrames?: number;
  /** The loudest sample of each side since then, 0..1 (0: only silence so far). */
  readonly peakLeft?: number;
  readonly peakRight?: number;
  /** Holes torn into the sound (sound-meter.ts). */
  readonly silentPieces?: number;
  /** Frames whose two sides differ (sound-meter.ts). */
  readonly sidesApart?: number;
  /** Runs of silence (ring-processor.ts). */
  readonly dropouts?: number;
  readonly fill: number;
  /** The fill the rate controller steers to (frames; §14 adaptive setpoint). */
  readonly setpoint?: number;
  readonly ratio: number;
  /** Below full speed the worklet time-stretches (src/audio/slow-stretch.ts). */
  readonly stretching?: boolean;
  /** Frames the core produced per frame played (while stretching). */
  readonly speed?: number;
}

/** Once-a-second performance sample (main.ts frame-rate meter). */
export interface VolandStats {
  readonly fps: number;
  /** Frames presented since the page loaded (a game-progress clock that
   * wall-clock pacing does not distort; tools/perf.mjs --clock presents). */
  readonly presents: number;
}

/** Diagnostics for tools (tools/perf.mjs drive "threads"): log output only. */
export interface VolandDebug {
  /** Every guest thread's state, wait and (backtrace) frame chain to the log. */
  readonly dumpThreads: (backtrace: boolean) => void;
  /** The virtual CPU clock, % of the Switch's (as ?cpuspeed=N, but mid-run). */
  readonly setCpuSpeed: (percent: number) => void;
  /** Every controller reads as unplugged for `ms` (how a title takes a
   * controller leaving and coming back). */
  readonly unplugControllers: (ms: number) => void;
  /** A core debug environment variable (as ?env=NAME=VALUE, but mid-run;
   * VOLAND_LOG_LEVEL=debug|info switches the core's log level). */
  readonly setEnv: (name: string, value: string) => void;
  /** Frames presented so far, read from shared memory now (not the
   * once-a-second __VOLAND_STATS__): tools/perf.mjs times the gaps
   * between the game's frames with it. */
  readonly presentsNow: () => number;
}

declare global {
  interface Window {
    __VOLAND_DEBUG__?: VolandDebug;
    __VOLAND_E2E__?: VolandE2EBootMilestone;
    __VOLAND_STATS__?: VolandStats;
    __VOLAND_AUDIO__?: VolandAudioReport;
  }
}

export function publishBootMilestone(memory: WebAssembly.Memory): void {
  window.__VOLAND_E2E__ = {
    crossOriginIsolated: typeof crossOriginIsolated === "boolean" ? crossOriginIsolated : false,
    allocatedMemoryBytes: memory.buffer.byteLength,
  };
}

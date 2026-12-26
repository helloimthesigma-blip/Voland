/**
 * Typed message protocol between the main thread and the workers. See
 * docs/DESIGN.md section 16 ("Worker message protocol - lifecycle only").
 * Per-frame data (input, frames, audio, GPU commands) never travels over
 * postMessage - it lives in the single shared WebAssembly.Memory (§4) and
 * is addressed through MemoryLayout offsets. Phase 0 ships the minimum
 * lifecycle surface: init + log plumbing + halt. Phase 1 adds the game
 * load request/outcome pair; gamepad connection and save-state messages
 * arrive in later phases.
 *
 * `load-game` carries a `File`, not §16's `titleId + FileSystemFileHandle`:
 * `File` is what both the FSA path (`handle.getFile()`) and the
 * non-Chromium `<input type="file">` fallback (§15) produce, and the
 * title id is an output of parsing (main.npdm), not an input the main
 * thread could know. The worker reads it piecewise; it is never copied
 * into linear memory whole.
 */
import type { LoadFailure, RunState, SystemFileOutcome } from "./load";
import type { MemoryLayout } from "./layout";
import type { RawPicture } from "./picture";
import type { SpawnWorkerRequest } from "../workers/page-worker";

export type LogLevel = "trace" | "debug" | "info" | "warn" | "error";

export type MainToCPUMessage =
  | { readonly type: "init"; readonly memory: WebAssembly.Memory }
  /* The block-compressed texture formats the GPU worker's device samples
   * (GPU_COMPRESSION_* bits): textures in them upload as they are. */
  | { readonly type: "set-gpu-compression"; readonly mask: number }
  /* ?cpuspeed=N: the virtual CPU clock in percent of the Switch's (null:
   * the per-title default). */
  | { readonly type: "set-cpu-speed"; readonly percent: number | null }
  /* ?jitasync=1: the JIT compiles regions off-thread (docs/JIT.md "Sync vs
   * async compile"); before the first compile. */
  | { readonly type: "set-jit-async"; readonly on: boolean }
  /* `extras`: the other decrypted NCAs from the game's folder (src/game-folder.ts),
   * offered to the core like an update/DLC mod; empty for a lone file. */
  | { readonly type: "load-game"; readonly file: File; readonly extras: readonly File[] }
  /* Copy files onto the emulated SD card (§15): .nro files go to /switch/
   * (where homebrew menus look), anything else to the root. Answered by
   * exactly one sd-files-added. */
  | { readonly type: "sd-add-files"; readonly files: readonly File[] }
  /* Empty the SD card (and its stored copy). Answered by sd-files-added
   * with nothing added. */
  | { readonly type: "sd-clear" }
  /* "System files" (§1.6): store the user's own dump of a system archive
   * on the SD card, where fsp-srv looks first: single files, or a whole
   * decrypted firmware folder (only the archives games need are kept).
   * `id` names the archive for a lone bare RomFS (an NCA says which it is). Answered by system-file-added;
   * system-files-list by system-files-listed. */
  | { readonly type: "system-file-add"; readonly files: readonly File[]; readonly id: string | null }
  | { readonly type: "system-files-list" }
  /* Game saves (§15, workers/save-store.ts): a tar of every stored save,
   * answered by saves-exported; or a tar to store (and load into the
   * core), answered by saves-imported. */
  | { readonly type: "export-saves" }
  | { readonly type: "import-saves"; readonly tar: ArrayBuffer }
  /* The save browser (src/ui/SavesPanel.tsx): every stored save archive
   * (saves-listed); one archive to replace a save with, loaded into the
   * core and stored (save-put); a save to delete (save-deleted). */
  | { readonly type: "list-saves" }
  | { readonly type: "put-save"; readonly name: string; readonly archive: ArrayBuffer }
  | { readonly type: "delete-save"; readonly name: string }
  /* Save states (workers/savestate.ts): freeze the running game into a new
   * state (state-saved), resume one (state-loaded), list (states-listed)
   * or delete (state-deleted) them. */
  /* The compatibility report's core half (answered by compat-report). */
  | { readonly type: "compat-report" }
  | { readonly type: "save-state"; readonly auto: boolean }
  | { readonly type: "load-state"; readonly id: string }
  | { readonly type: "list-states" }
  | { readonly type: "delete-state"; readonly id: string }
  /* The GPU worker's answer to gpu-readback-request, relayed (a save
   * state's lifecycle): each surface's texels, or null when unreadable. */
  | { readonly type: "gpu-readback"; readonly pixels: readonly (ArrayBuffer | null)[] }
  /* §18: slot connect/disconnect is a lifecycle event; the state itself
   * travels through the input region, never postMessage. */
  | { readonly type: "controller-connected"; readonly index: number; readonly profileId: number }
  | { readonly type: "controller-disconnected"; readonly index: number }
  | { readonly type: "pause" }
  | { readonly type: "resume" }
  /* The player's answer to a text-input-request (software keyboard). */
  | { readonly type: "text-input-response"; readonly text: string; readonly accepted: boolean }
  /* The Capture button (src/captures.ts), one per press: what does it mean
   * to the title (capture-answer)? And: the picture on screen was saved. */
  | { readonly type: "capture-button" }
  /** No photo of the title's own came: it need not take one any more. */
  | { readonly type: "capture-withdraw" }
  | { readonly type: "capture-saved" }
  /* Frame skip, a user setting: rasterise one of every frames + 1 frames. */
  | { readonly type: "set-frame-skip"; readonly frames: number }
  /* Docked or handheld, a user setting: the operation mode titles see. */
  | { readonly type: "set-docked"; readonly docked: boolean }
  /* The console's language (core set.h SetLanguage), a user setting: what titles read as they start. */
  | { readonly type: "set-language"; readonly language: number }
  /* amiibo: a figure's tag dump goes on the virtual NFC reader (once, on
   * the player's tap; the core reads only its plain UID and figure id),
   * or comes off it. */
  | { readonly type: "amiibo-tap"; readonly name: string; readonly dump: ArrayBuffer }
  | { readonly type: "amiibo-remove" }
  /* The console clock: seconds added to the host clock when a game loads
   * (?date=YYYY-MM-DD - another season in Animal Crossing, say). */
  | { readonly type: "set-clock-offset"; readonly seconds: number }
  | { readonly type: "set-gpu-async"; readonly on: boolean }
  | { readonly type: "set-render-workers"; readonly count: number }
  | { readonly type: "dump-threads"; readonly backtrace: boolean }
  | { readonly type: "set-gpu-compute"; readonly on: boolean }
  /* Diagnostics (tools/perf.mjs gpurecord): the stream replays alone from the next present (raster3d_gpu_record). */
  | { readonly type: "debug-gpu-record" }
  /* The renderer: the GPU worker's WebGPU renderer (draws stream through the
   * gpu_ring region) or the software reference renderer. */
  | { readonly type: "set-gpu-mode"; readonly on: boolean }
  /* Host threads for guest threads (docs/PARALLEL.md; 0 = serial). */
  | { readonly type: "set-host-cores"; readonly cores: number }
  /* Poll coalescing (docs/PARALLEL.md "Polling threads"); on by default. */
  | { readonly type: "set-poll-coalescing"; readonly on: boolean }
  | { readonly type: "set-pin-ideal-cores"; readonly on: boolean }
  | { readonly type: "set-free-placement"; readonly on: boolean }
  | { readonly type: "set-env"; readonly name: string; readonly value: string }
  | { readonly type: "set-aslr"; readonly on: boolean }
  | { readonly type: "set-aslr-seed"; readonly seed: string }
  /* Mods (§19): toggle one of the running game's cheats (index into the
   * last "cheats" list). */
  | { readonly type: "set-cheat"; readonly index: number; readonly enabled: boolean }
  /* Free-running guest cores (docs/PARALLEL.md; prototype, off by default). */
  | { readonly type: "set-free-running"; readonly fromSlice: number } /* 0 = off */
  /* Wall-clock pacing (virtual time keeps up with wall time); on by default. */
  | { readonly type: "set-pacing"; readonly on: boolean }
  | { readonly type: "halt" };

/** A software-keyboard prompt (§12 library applets): a title waits for
 * text. Rare and user-paced - a lifecycle event, not per-frame data. */
export interface TextInputRequest {
  readonly header: string;
  readonly sub: string;
  readonly guide: string;
  readonly initial: string;
  readonly maxLength: number;
  readonly minLength: number;
  readonly password: boolean;
}

/** What the core knows about how a title is running (compatibility report). */
export interface CoreReport {
  readonly titleId: string | null;
  readonly backend: string;
  readonly slices: number;
  readonly virtualSeconds: number;
  readonly wallSeconds: number;
  /** "count<TAB>line" per distinct warning/error, first seen first. */
  readonly problems: string;
  /** emulator_render_stats_ffi's counters, by name. */
  readonly render: Readonly<Record<string, number>>;
}

/** One stored save state, as the UI lists it. */
export interface SavestateInfo {
  readonly id: string;
  readonly titleId: string;
  readonly createdAt: number;
  /** The game's virtual time when it was taken. */
  readonly virtualSeconds: number;
  readonly bytes: number;
  /** Taken by itself (src/autostate.ts), not by the player: one is kept
   * per game, the newest, for "Continue" and crash recovery. */
  readonly auto?: boolean;
  /** False: made by another build of Voland, which this one cannot load
   * (workers/savestate.ts buildMismatch). Absent: loadable, or not known. */
  readonly loadable?: boolean;
}

/** One stored save: its name ("SS-<attribute hex>") and archive bytes. */
export interface StoredSave {
  readonly name: string;
  readonly archive: ArrayBuffer;
}

export interface CheatInfo {
  readonly name: string;
  readonly enabled: boolean;
  /** A master code runs always and cannot be turned off. */
  readonly master: boolean;
}

export type CPUToMainMessage =
  | { readonly type: "layout"; readonly layout: MemoryLayout }
  | { readonly type: "ready"; readonly backendName: string; readonly backendVersion: string }
  | { readonly type: "log"; readonly level: LogLevel; readonly message: string }
  | { readonly type: "halted" }
  /* The page starts the core's threads (workers/page-worker.ts). */
  | SpawnWorkerRequest
  | { readonly type: "error"; readonly message: string }
  /* `title`/`icon`: from the game's control NCA when one came with it
   * (icon: JPEG bytes, transferred); null otherwise. */
  | { readonly type: "game-loaded"; readonly titleId: string; readonly entryPoint: bigint;
      readonly title: string | null; readonly icon: ArrayBuffer | null }
  /* Mods applied at the last load, and its cheats (§19). */
  | { readonly type: "cheats"; readonly titleId: string; readonly buildId: string; readonly mods: readonly string[]; readonly cheats: readonly CheatInfo[] }
  | { readonly type: "load-failed"; readonly failure: LoadFailure }
  | { readonly type: "sd-files-added"; readonly added: readonly string[]; readonly failed: readonly string[] }
  | { readonly type: "system-file-added"; readonly outcome: SystemFileOutcome }
  | { readonly type: "system-files-listed"; readonly ids: readonly string[] }
  | { readonly type: "saves-exported"; readonly tar: ArrayBuffer; readonly count: number }
  | { readonly type: "saves-imported"; readonly imported: number; readonly rejected: number }
  | { readonly type: "saves-listed"; readonly saves: readonly StoredSave[] }
  | { readonly type: "save-put"; readonly name: string; readonly ok: boolean }
  | { readonly type: "save-deleted"; readonly name: string; readonly ok: boolean }
  | { readonly type: "compat-report"; readonly report: CoreReport }
  | { readonly type: "state-saved"; readonly info: SavestateInfo | null; readonly error: string }
  | { readonly type: "state-loaded"; readonly ok: boolean; readonly error: string }
  | { readonly type: "states-listed"; readonly states: readonly SavestateInfo[] }
  | { readonly type: "state-deleted"; readonly id: string }
  /* A save state is being taken: the render targets only the GPU holds,
   * to read back once the GPU worker has run the stream up to `after`
   * (main relays it as gpu-readback). */
  | { readonly type: "gpu-readback-request"; readonly after: number; readonly surfaces: readonly GpuReadbackSurface[] }
  /* A running game's guest RAM use, every 30 s (src/memory-guard.ts). */
  | { readonly type: "memory-use"; readonly titleId: string; readonly guestRamBytes: number }
  /* Guest debug text (svcOutputDebugString) and run-state changes: both
   * happen at guest pace, never per frame (§6). */
  | { readonly type: "guest-output"; readonly text: string }
  /* `advice`: what the player can do about a stop, or empty. `relaunch`:
   * the title ended asking to be started again. */
  | { readonly type: "run-state"; readonly state: RunState; readonly detail: string; readonly advice: string; readonly relaunch?: boolean; readonly coreLost?: boolean }
  | { readonly type: "text-input-request"; readonly request: TextInputRequest }
  /* What the player has to see now, for `seconds` (0: until the next); no text takes it away. */
  | { readonly type: "player-note"; readonly text: string; readonly seconds: number }
  /* screen: the page saves the picture on screen; game: the title was told
   * and saves its own photo; refused: the title allows none now. */
  | { readonly type: "capture-answer"; readonly answer: "screen" | "game" | "refused" }
  /* A photo the title saves to its album (null: it asks for the picture on screen). */
  | { readonly type: "game-photo"; readonly picture: RawPicture | null };

/** A GPU surface (core/gpu/raster3d.h Raster3d_Writeback). */
export interface GpuReadbackSurface {
  readonly id: number;
  readonly width: number;
  readonly height: number;
  readonly bytesPerPixel: number;
}

export type MainToGPUMessage =
  | {
      readonly type: "init";
      readonly canvas: OffscreenCanvas;
      readonly memory: WebAssembly.Memory;
      readonly layout: MemoryLayout;
      /* Diagnostics (?trivialshaders=1): every pixel shader replaced by
       * one that writes nothing - is a title limited by GPU shading? */
      readonly trivialShaders: boolean;
      /* Diagnostics (?patchshader=JSON {contains, find, replace}): text
       * substitutions ("|||"-separated pairs) in the shaders whose WGSL
       * contains `contains` - ids differ run to run, the text does not. */
      readonly patchShader: { readonly contains: string; readonly find: string; readonly replace: string } | null;
      /* Diagnostics (?writestaging=0): buffer writes under pending commands
       * submit the batch first instead of copying in command order. */
      readonly noWriteStaging: boolean;
      /* Diagnostics (?lookahead=0): pipelines are built as the draws ask,
       * not ahead of them from the records the stream already holds. */
      readonly noLookAhead: boolean;
      /* ?skipbuilding=N (default 2, 0 off): a draw into targets redrawn
       * every frame skips a pipeline still being built (gpu-executor.ts). */
      readonly skipBuilding: number;
      /* Diagnostics (?shadersalt=N, N > 0): every shader is new to
       * the GPU's compiler and the persistent shader cache stays out of
       * it - a title's first visit to each scene, as often as wanted. */
      readonly shaderSalt: number;
      /* ?busyyield=N (ms; 0 = the default): longest the GPU worker's stream
       * loop runs before yielding to its event loop (refresh ticks). */
      readonly busyYieldMs: number;
      /* Guest frames reach the screen on an even cadence (gpu.worker.ts
       * FramePacer); ?framepace=0: at the first refresh after each is drawn. */
      readonly framePace: boolean;
      /* ?gputime=1: GPU time per pass (timestamp queries,
       * workers/gpu-pass-timer.ts), reported with the shown frames. */
      readonly gpuTime: number;
    }
  | { readonly type: "resize"; readonly width: number; readonly height: number }
  /* The title that just loaded (lifecycle): its persistent shader cache
   * is opened and pre-built (workers/shader-cache.ts). */
  | { readonly type: "title"; readonly titleId: string }
  /* Debugging only (perf.mjs --dump-targets-at): read back every render target. */
  | { readonly type: "debug-dump-targets"; readonly minTexels?: number }
  /* Diagnostics: render targets holding NaN or infinite texels (debug-nan-scanned). */
  | { readonly type: "debug-nan-scan" }
  /* Diagnostics (tools/perf.mjs measure): the times between frames shown
   * on screen since the last request (debug-shown-frames); reset: start over. */
  | { readonly type: "debug-shown-frames"; readonly reset: boolean }
  /* Diagnostics: records from the next recording mark until `presents` presents, POSTed to `url` in pieces. */
  | { readonly type: "debug-gpu-record"; readonly presents: number; readonly url: string }
  /* Save states: read back these surfaces after running the stream up to
   * `after` (gpu-readback-request, relayed). */
  | { readonly type: "gpu-readback"; readonly after: number; readonly surfaces: readonly GpuReadbackSurface[] }
  /* The Capture button: copy the newest picture (captured). */
  | { readonly type: "capture" };

export interface DebugTargetImage {
  readonly id: number;
  readonly format: string;
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
  /** Float formats: the unclamped RGBA values. */
  readonly floats?: Float32Array | undefined;
}

export type GPUToMainMessage =
  /* textureCompression: the block-compressed formats the device samples
   * (GPU_COMPRESSION_* bits of core/gpu/gpu_records.h), and its GPU_DEVICE_* bits. */
  | { readonly type: "ready"; readonly adapterName: string | null; readonly streamRenderer: boolean;
      readonly textureCompression: number }
  | { readonly type: "log"; readonly level: LogLevel; readonly message: string }
  | { readonly type: "error"; readonly message: string }
  /* The device ran out of memory or was lost: main pauses the guest and
   * says so instead of letting frames go black. */
  | { readonly type: "gpu-trouble"; readonly reason: "out-of-memory" | "device-lost" | "stalled"; readonly detail: string }
  | { readonly type: "debug-targets"; readonly targets: readonly DebugTargetImage[] }
  | { readonly type: "debug-gpu-record-armed" }
  | { readonly type: "debug-nan-scanned"; readonly report: string }
  | { readonly type: "debug-shown-frames"; readonly report: string }
  | { readonly type: "debug-gpu-recorded"; readonly bytes: number; readonly error: string }
  /* Rows of width * bytesPerPixel per surface, in request order (null: unreadable). */
  | { readonly type: "gpu-readback"; readonly pixels: readonly (ArrayBuffer | null)[] }
  /* The picture asked for (null: there is none, or it could not be read). */
  | { readonly type: "captured"; readonly picture: RawPicture | null };

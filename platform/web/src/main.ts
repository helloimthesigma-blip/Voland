/**
 * Boot sequence (docs/DESIGN.md section 16). The page loads as a
 * black screen with a boot log on the right; once the CPU and GPU workers
 * each report "ready" we dynamically import the Solid shell and fade the
 * boot overlay out. Keeping the Solid runtime out of the boot-critical
 * path means the black screen appears immediately and the UI chunk only
 * loads once the core has actually come up.
 *
 * There is no Audio Worker (§14) - the audio ring is drained directly by
 * an AudioWorkletProcessor once DSP HLE exists (Phase 4). Phase 0 only
 * needs the CPU and GPU workers to validate the boot path end to end.
 */

import type { AmiiboReader } from "./ui/AmiiboPanel";
import { inLauncherFrame } from "./blank-launch";
import { claimIsolationReload, isolationReached } from "./isolation-reload";
import { workersStarted } from "./worker-start";
import { GuestPause } from "./guest-pause";
import type { CPUToMainMessage, DebugTargetImage, GPUToMainMessage, MainToCPUMessage, MainToGPUMessage } from "@bindings/protocol";
import { AUDIO_RING_CAPACITY_FRAMES, type MemoryLayout, toByteOffset } from "@bindings/layout";
import type { GameLoadOutcome, SdImportOutcome, SystemFileOutcome, SystemFilesApi } from "@bindings/load";
import type { MainToVideoMessage, VideoToMainMessage } from "@bindings/video";
import { handleSavesMessage, registerSavesWorker, rememberTitleName } from "./saves";
import { handleSavestateMessage, registerSavestateWorker } from "./savestates";
import { startAutoStates } from "./autostate";
import { handleCaptureMessage, registerCaptureWorkers, takePicture } from "./captures";
import { recordMemoryUse } from "./memory-guard";
import { memoryFailureMessage } from "./device-support";
import { handleModsMessage, noteGameStarting, registerModsWorker } from "./mods";
import { handleReportMessage, registerReportWorker } from "./compat-report";
import { detectCapabilities, type PlatformCapabilities } from "./capabilities";
import { startPageWorker } from "./page-workers";
import { publishBootMilestone } from "./e2e-hooks";
import { PUBLISH_INDEX } from "@bindings/framebuffer";
import {
  COMPRESSION_ASTC, COMPRESSION_BC, DEVICE_CLIP_DISTANCES, DEVICE_DUAL_SOURCE, DEVICE_FLOAT32_FILTERABLE, DEVICE_MORE_TEXTURES,
  DEVICE_NORM16, DEVICE_SUBGROUPS,
  GPU_STREAM_HEADER_BYTES, OFF_PRESENTS,
} from "@bindings/gpu-records";
import { appendGuestOutput, getGuestConsole, resetGuestConsole, setGpuTrouble, setGuestFps, setGuestRunState } from "./guest-console";
import { clearGameNote, gameEndedNote, showGameNote } from "./game-note-store";
import { clearTextInput, showTextInput } from "./text-input-store";
import { setAudioMuted, startAudioOutput } from "./audio/audio-output";
import { startInputLoop } from "./input/input-loop";
import { getBindings } from "./input/bindings-store";
import { phoneVibrator } from "./input/rumble";
import { keyboardIsPlayer } from "./input/keyboard-player-setting";
import { rumblePlays } from "./input/rumble-setting";
import { effectiveLanguage, storedLanguageChoice } from "./console-language";
import { appendLogLine, setStatus } from "./log";
import { OWN_RESTARTS, ownRestart, restartGame } from "./restart";
import { createWirelessLink } from "./net/wireless.ts";
import type { WirelessLink } from "./net/wireless.ts";
import { readIceServers } from "./net/ice-servers.ts";

/**
 * Total shared linear memory: guest RAM + every layout.h region +
 * Emscripten's own data/stack/heap (~5.28GiB). Fixed at boot -
 * `initial === maximum`, growth disabled, so views never detach (§4).
 * This MUST equal CMakeLists.txt's INITIAL_MEMORY in bytes (with growth
 * disabled it is also the maximum; there is no separate MAXIMUM_MEMORY)
 * (5_670_699_008) or the core module fails to instantiate.
 */
const WASM_PAGE_BYTES = 65_536n;
const TOTAL_MEMORY_BYTES = 5_670_699_008n; // ~5.28GiB
const TOTAL_MEMORY_PAGES = TOTAL_MEMORY_BYTES / WASM_PAGE_BYTES; // 86528n

const WORKER_READY_TIMEOUT_MS = 10_000;
const MS_PER_SECOND = 1000;
/* A draw into targets drawn in each of the last 2 frames, or in half of
 * the last 8, skips a pipeline still being built instead of freezing the
 * game for it (gpu-executor.ts; ?skipbuilding=0 waits for every pipeline,
 * 4 asks for the last 2 frames only, 2 for 3 frames, 1 and 3 are other
 * rules). */
const DEFAULT_SKIP_BUILDING = "5";

function fatal(reason: string): void {
  setStatus(`fatal: ${reason}`);
  appendLogLine("error", reason);
}

function reportCapabilities(caps: PlatformCapabilities): void {
  const lines: string[] = [];
  (Object.keys(caps) as Array<keyof PlatformCapabilities>).forEach(key => {
    lines.push(`${key}=${caps[key] ? "yes" : "no"}`);
  });
  appendLogLine("debug", `capabilities: ${lines.join(", ")}`);
}

/** Guarded one-time reload so a fresh visit under SW-injected COOP/COEP
 * headers (rather than real server headers) gets a second pass once the
 * Service Worker actually controls the page (§16). */
async function reloadOnceForCrossOriginIsolation(): Promise<boolean> {
  if (!claimIsolationReload()) return false;
  if ("serviceWorker" in navigator) {
    await navigator.serviceWorker.ready;
  }
  location.reload();
  return true;
}

/**
 * lib.dom.d.ts's `WebAssembly.MemoryDescriptor` doesn't know about the
 * memory64 shape yet: `initial`/`maximum` are BigInt page counts, not
 * Number, once `address: "i64"` is present.
 */
interface Memory64Descriptor {
  readonly initial: bigint;
  readonly maximum: bigint;
  readonly shared: true;
  readonly address: "i64";
}

/** ?patchshader=JSON ({contains, find, replace}, all strings) for the GPU worker; null when absent or malformed. */
function parsePatchShader(param: string | null): { contains: string; find: string; replace: string } | null {
  if (!param) return null;
  try {
    const p: unknown = JSON.parse(param);
    if (typeof p !== "object" || p === null) return null;
    const { contains, find, replace } = p as Record<string, unknown>;
    if (typeof contains !== "string" || typeof find !== "string" || typeof replace !== "string") return null;
    return { contains, find, replace };
  } catch {
    appendLogLine("warn", "?patchshader is not JSON {contains, find, replace}");
    return null;
  }
}

function allocateSharedMemory(): WebAssembly.Memory | null {
  // Verified directly against this environment's V8 and against
  // Emscripten's own -m64 (wasm64) glue output: both use `address: "i64"`
  // with BigInt page counts, NOT `index: "i64"` with Number page counts.
  // The latter is silently accepted as an unrecognized property and falls
  // back to an ordinary 32-bit memory, which then throws RangeError the
  // moment page counts exceed the wasm32 cap of 65536 pages (4GiB) -
  // exactly this case. (docs/DESIGN.md's own §16 example uses `index`;
  // that's stale relative to what actually shipped - do not copy it.)
  const descriptor: Memory64Descriptor = {
    initial: TOTAL_MEMORY_PAGES,
    maximum: TOTAL_MEMORY_PAGES,
    shared: true,
    address: "i64",
  };
  try {
    return new WebAssembly.Memory(descriptor as unknown as WebAssembly.MemoryDescriptor);
  } catch (e) {
    appendLogLine("error", `WebAssembly.Memory allocation failed: ${(e as Error).message}`);
    return null;
  }
}

function attachWorkerLogRelay<TMessage extends { type: string }>(
  workerName: string,
  worker: Worker,
  readyHandler: (msg: TMessage) => void,
  failHandler: (reason: string) => void,
): void {
  worker.addEventListener("message", (event: MessageEvent<TMessage>) => {
    const msg = event.data;
    if (msg.type === "log") {
      const logMsg = msg as TMessage & { level: "debug" | "info" | "warn" | "error"; message: string };
      appendLogLine(logMsg.level, `${workerName}: ${logMsg.message}`);
      return;
    }
    if (msg.type === "error") {
      const errMsg = msg as TMessage & { message: string };
      appendLogLine("error", `${workerName} error: ${errMsg.message}`);
      failHandler(errMsg.message);
      return;
    }
    readyHandler(msg);
  });
  worker.addEventListener("error", (event: ErrorEvent) => {
    appendLogLine("error", `${workerName} uncaught: ${event.message}`);
    failHandler(event.message || "uncaught worker error");
  });
}

/* Video decode (§13): a WebCodecs worker reading the core's NVDEC
 * requests from the video region; lifecycle-only messages. */
function startVideoWorker(memory: WebAssembly.Memory, layout: MemoryLayout): void {
  const videoWorker = new Worker(new URL("../workers/video.worker.ts", import.meta.url), { type: "module" });
  attachWorkerLogRelay<VideoToMainMessage>("video", videoWorker, msg => {
    if (msg.type === "ready") appendLogLine("info", `video: WebCodecs ${msg.webCodecs ? "available" : "unavailable"}`);
  }, () => undefined);
  videoWorker.postMessage({ type: "init", memory, layout } satisfies MainToVideoMessage);
}

interface BootResult {
  readonly adapterLabel: string;
  readonly cpuBackend:   string;
  readonly guestRamMiB:  number;
  readonly loadGame:     (file: File, extras?: readonly File[]) => Promise<GameLoadOutcome>;
  readonly addToSdCard:  (files: readonly File[]) => Promise<SdImportOutcome>;
  readonly clearSdCard:  () => Promise<SdImportOutcome>;
  readonly systemFiles:  SystemFilesApi;
  readonly setFrameSkip: (frames: number) => void;
  readonly setDocked: (docked: boolean) => void;
  readonly setLanguage: (language: number) => void;
  readonly amiibo:       AmiiboReader;
  readonly setHostCores: (cores: number) => void;
  readonly setPaused:    (paused: boolean) => void;
  readonly respondText:  (text: string, accepted: boolean) => void;
  readonly wireless:     WirelessLink | null;
}

async function boot(): Promise<BootResult | null> {
  appendLogLine("info", "Voland web booting");

  if ("serviceWorker" in navigator) {
    // Vite serves sw.ts directly (on-the-fly transform) in dev; the
    // production build emits it as a stable, unhashed sw.js (vite.config.ts).
    const swUrl = `${import.meta.env.BASE_URL}${import.meta.env.DEV ? "sw.ts" : "sw.js"}`;
    try {
      await navigator.serviceWorker.register(swUrl, { type: "module" });
    } catch (e) {
      appendLogLine("warn", `Service Worker registration failed: ${(e as Error).message}`);
    }
  }

  if (!crossOriginIsolated) {
    const reloaded = await reloadOnceForCrossOriginIsolation();
    if (reloaded) return null; // navigation is in flight
    if (inLauncherFrame()) {
      /* In a frame, isolation comes from Document-Isolation-Policy (the
       * service worker adds it from the second load on): a browser
       * without it (not Chromium 137+) cannot run Voland in a frame. */
      fatal("Voland cannot run in this frame: this browser does not isolate framed pages " +
            "(Document-Isolation-Policy, Chrome/Edge 137 or newer). Open Voland directly (" + location.href + ").");
      return null;
    }
    fatal("Cross-origin isolation is not active. Ensure the server sets " +
          "COOP: same-origin and COEP: require-corp (§16).");
    return null;
  }
  isolationReached();

  const caps = detectCapabilities();
  reportCapabilities(caps);

  if (!caps.webGPU) {
    fatal("WebGPU is not available. Update your browser (WebGPU is Baseline " +
          "since Jan 2026: Chrome/Edge 113+, Safari 26+, Firefox 141+).");
    return null;
  }
  if (!caps.opfs) {
    fatal("Origin Private Filesystem (OPFS) is not available.");
    return null;
  }

  /* ONE memory. Guest RAM and every other shared region live inside it
   * (§4). No separate SharedArrayBuffers. */
  const memory = allocateSharedMemory();
  if (!memory) {
    fatal(memoryFailureMessage(navigator.userAgent, navigator.maxTouchPoints));
    return null;
  }
  appendLogLine("debug", `allocated shared memory: ${TOTAL_MEMORY_PAGES} pages (~5.28GiB)`);
  publishBootMilestone(memory);

  const canvas = document.getElementById("game") as HTMLCanvasElement | null;
  if (!canvas) {
    fatal("boot: #game canvas missing from index.html");
    return null;
  }
  const offscreen = canvas.transferControlToOffscreen();

  const cpuWorker = new Worker(new URL("../workers/cpu.worker.ts", import.meta.url), { type: "module" });
  registerSavesWorker(cpuWorker);
  registerSavestateWorker(cpuWorker);
  startAutoStates();
  registerModsWorker(cpuWorker);
  registerReportWorker(cpuWorker);
  const gpuWorker = new Worker(new URL("../workers/gpu.worker.ts", import.meta.url), { type: "module" });
  registerCaptureWorkers(gpuWorker, cpuWorker);

  type Slot = "pending" | "ready" | "failed";
  let cpuSlot: Slot = "pending";
  let gpuSlot: Slot = "pending";

  /* At most one load in flight: the worker answers each load-game with
   * exactly one game-loaded or load-failed, in order. */
  let pendingLoad: ((outcome: GameLoadOutcome) => void) | null = null;
  let ownRestarts: readonly number[] = []; /* when a game asked to be started again (restart.ts) */
  const guestPause = new GuestPause();
  let loadingFileName = "";
  /* SD imports queue in order; the worker answers each with one sd-files-added. */
  const pendingSd: ((outcome: SdImportOutcome) => void)[] = [];
  /* System-file requests, likewise answered in order. */
  const pendingSystemAdd: ((outcome: SystemFileOutcome) => void)[] = [];
  const pendingSystemList: ((ids: readonly string[]) => void)[] = [];

  let cpuBackend:   string | null = null;
  let adapterLabel: string | null = null;
  let layout:       MemoryLayout | null = null;

  function slotGlyph(slot: Slot): string {
    return slot === "ready" ? "ok" : slot === "failed" ? "fail" : "…";
  }
  function updateStatus(): void {
    setStatus([`cpu=${slotGlyph(cpuSlot)}`, `gpu=${slotGlyph(gpuSlot)}`].join(" · "));
  }
  updateStatus();

  const cpuReady = new Promise<void>((resolve) => {
    attachWorkerLogRelay<CPUToMainMessage>("cpu", cpuWorker, msg => {
      if (msg.type === "layout") {
        layout = msg.layout;
        appendLogLine("debug", `layout handshake: guestRamBase=0x${layout.guestRamBase.toString(16)}`);
        gpuWorker.postMessage(
          { type: "init", canvas: offscreen, memory, layout,
            trivialShaders: new URLSearchParams(location.search).get("trivialshaders") === "1",
            patchShader: parsePatchShader(new URLSearchParams(location.search).get("patchshader")),
            noWriteStaging: new URLSearchParams(location.search).get("writestaging") === "0",
            noLookAhead: new URLSearchParams(location.search).get("lookahead") === "0",
            skipBuilding: Number(new URLSearchParams(location.search).get("skipbuilding") ?? DEFAULT_SKIP_BUILDING) || 0,
            shaderSalt: Number(new URLSearchParams(location.search).get("shadersalt")) || 0,
            busyYieldMs: Number(new URLSearchParams(location.search).get("busyyield")) || 0,
            framePace: new URLSearchParams(location.search).get("framepace") !== "0",
            gpuTime: Number(new URLSearchParams(location.search).get("gputime")) || 0 } satisfies MainToGPUMessage,
          [offscreen],
        );
        startVideoWorker(memory, layout);
        return;
      }
      if (msg.type === "ready") {
        cpuBackend = `${msg.backendName} v${msg.backendVersion}`;
        appendLogLine("info", `cpu backend: ${cpuBackend}`);
        cpuSlot = "ready";
        updateStatus();
        resolve();
      } else if (msg.type === "spawn-worker") {
        startPageWorker(msg);
      } else if (msg.type === "halted") {
        appendLogLine("warn", "cpu halted");
      } else if (msg.type === "game-loaded") {
        appendLogLine("debug", `loaded title ${msg.titleId}, entry 0x${msg.entryPoint.toString(16)}`);
        if (msg.title) rememberTitleName(msg.titleId, msg.title);
        else if (loadingFileName) rememberTitleName(msg.titleId, loadingFileName);
        gpuWorker.postMessage({ type: "title", titleId: msg.titleId } satisfies MainToGPUMessage);
        clearTextInput(); /* the last game's */
        clearGameNote();
        unmuteWithFirstPicture();
        pendingLoad?.({ success: true, titleId: msg.titleId, entryPoint: msg.entryPoint, title: msg.title, icon: msg.icon });
        pendingLoad = null;
      } else if (msg.type === "gpu-readback-request") {
        /* A save state's lifecycle: the GPU worker reads back what only it holds. */
        gpuWorker.postMessage({ type: "gpu-readback", after: msg.after, surfaces: msg.surfaces } satisfies MainToGPUMessage);
      } else if (msg.type === "guest-output") {
        appendGuestOutput(msg.text);
      } else if (msg.type === "text-input-request") {
        showTextInput(msg.request);
      } else if (msg.type === "player-note") {
        showGameNote(msg.text, msg.seconds);
      } else if (msg.type === "run-state") {
        appendLogLine(msg.state === "crashed" ? "error" : "info", `guest ${msg.state}${msg.detail ? `: ${msg.detail}` : ""}`);
        setGuestRunState(msg.state, msg.detail, msg.advice, msg.coreLost);
        if (msg.state === "crashed" || msg.state === "exited") gameEndedNote();
        if (msg.state === "running" && guestPause.mustStop(document.hidden)) {
          cpuWorker.postMessage({ type: "pause" } satisfies MainToCPUMessage);
        }
        if (msg.state === "exited" && msg.relaunch) {
          /* Super Smash Bros. Ultimate after a change of its language. */
          const own = ownRestart(ownRestarts, performance.now());
          ownRestarts = own.times;
          if (own.allowed) {
            void restartGame().then((started) => {
              if (!started) appendLogLine("warn", "the game wants to be started again: open it once more");
            });
          } else {
            appendLogLine("warn", `the game started itself again ${OWN_RESTARTS} times in a few minutes and wants to once more: stopped`);
            showGameNote("The game keeps asking to be started again. Open it once more to go on.", 0);
          }
        }
      } else if (handleSavesMessage(msg)) {
        /* game-save backup replies (src/saves.ts) */
      } else if (handleReportMessage(msg)) {
        /* compatibility report (src/compat-report.ts) */
      } else if (msg.type === "memory-use") {
        recordMemoryUse(msg.titleId, msg.guestRamBytes);
      } else if (handleSavestateMessage(msg)) {
        /* save-state replies (src/savestates.ts) */
        if (msg.type === "state-loaded" && msg.ok) { /* those of the time left behind */
          clearTextInput();
          clearGameNote();
        }
      } else if (handleCaptureMessage(msg)) {
        /* the Capture button (src/captures.ts) */
      } else if (handleModsMessage(msg)) {
        /* applied mods and cheats (src/mods.ts) */
      } else if (msg.type === "system-file-added") {
        appendLogLine(msg.outcome.errors.length ? "warn" : "info",
          `system files: added ${msg.outcome.added.join(", ") || "none"}, skipped ${msg.outcome.skipped}` +
          (msg.outcome.errors.length ? `; ${msg.outcome.errors.join("; ")}` : ""));
        pendingSystemAdd.shift()?.(msg.outcome);
      } else if (msg.type === "system-files-listed") {
        pendingSystemList.shift()?.(msg.ids);
      } else if (msg.type === "sd-files-added") {
        appendLogLine(msg.failed.length ? "warn" : "info",
          `SD card: added ${msg.added.length} file(s)${msg.failed.length ? `, failed: ${msg.failed.join(", ")}` : ""}`);
        pendingSd.shift()?.({ added: msg.added, failed: msg.failed });
      } else if (msg.type === "load-failed") {
        appendLogLine("warn", `load failed (${msg.failure.reason}): ${msg.failure.message}`);
        clearTextInput();
        clearGameNote();
        pendingLoad?.({ success: false, failure: msg.failure });
        pendingLoad = null;
      }
    }, () => { cpuSlot = "failed"; updateStatus(); resolve(); });
  });

  /* Debugging (tools/perf.mjs --dump-targets-at): the GPU worker's render
   * targets, read back on request. Nothing calls it in normal use. */
  /* Diagnostics (__VOLAND_DEBUG__.unplugControllers): until then every
   * controller reads as unplugged. */
  let unpluggedUntil = 0;
  let debugTargetsResolve: ((targets: readonly DebugTargetImage[]) => void) | null = null;
  /* tools/perf.mjs gpurecord: the GPU worker arms first, then the core marks the stream at its next present. */
  let debugRecordResolve: ((result: { readonly bytes: number; readonly error: string }) => void) | null = null;
  let debugNanResolve: ((report: string) => void) | null = null;
  let debugShownResolve: ((report: string) => void) | null = null;
  (globalThis as unknown as {
    __volandDebug?: {
      dumpTargets: (minTexels?: number) => Promise<readonly DebugTargetImage[]>;
      recordGpu: (presents: number, url: string) => Promise<{ readonly bytes: number; readonly error: string }>;
      nanScan: () => Promise<string>;
      shownFrames: (reset: boolean) => Promise<string>;
    };
  }).__volandDebug = {
    dumpTargets: (minTexels?: number): Promise<readonly DebugTargetImage[]> =>
      new Promise((resolve) => {
        debugTargetsResolve = resolve;
        gpuWorker.postMessage((minTexels === undefined ? { type: "debug-dump-targets" } : { type: "debug-dump-targets", minTexels }) satisfies MainToGPUMessage);
      }),
    nanScan: (): Promise<string> =>
      new Promise((resolve) => {
        debugNanResolve = resolve;
        gpuWorker.postMessage({ type: "debug-nan-scan" } satisfies MainToGPUMessage);
      }),
    shownFrames: (reset: boolean): Promise<string> =>
      new Promise((resolve) => {
        debugShownResolve = resolve;
        gpuWorker.postMessage({ type: "debug-shown-frames", reset } satisfies MainToGPUMessage);
      }),
    recordGpu: (presents: number, url: string): Promise<{ readonly bytes: number; readonly error: string }> =>
      new Promise((resolve) => {
        debugRecordResolve = resolve;
        gpuWorker.postMessage({ type: "debug-gpu-record", presents, url } satisfies MainToGPUMessage);
      }),
  };

  const gpuReady = new Promise<void>((resolve) => {
    attachWorkerLogRelay<GPUToMainMessage>("gpu", gpuWorker, msg => {
      if (handleCaptureMessage(msg)) return;
      if (msg.type === "debug-targets") {
        debugTargetsResolve?.(msg.targets);
        debugTargetsResolve = null;
        return;
      }
      if (msg.type === "debug-nan-scanned") {
        debugNanResolve?.(msg.report);
        debugNanResolve = null;
        return;
      }
      if (msg.type === "debug-shown-frames") {
        debugShownResolve?.(msg.report);
        debugShownResolve = null;
        return;
      }
      if (msg.type === "debug-gpu-record-armed") {
        cpuWorker.postMessage({ type: "debug-gpu-record" } satisfies MainToCPUMessage);
        return;
      }
      if (msg.type === "debug-gpu-recorded") {
        debugRecordResolve?.({ bytes: msg.bytes, error: msg.error });
        debugRecordResolve = null;
        return;
      }
      if (msg.type === "gpu-readback") {
        const transfer = msg.pixels.filter((p): p is ArrayBuffer => p !== null);
        cpuWorker.postMessage({ type: "gpu-readback", pixels: msg.pixels } satisfies MainToCPUMessage, transfer);
        return;
      }
      if (msg.type === "gpu-trouble") {
        /* Running on would only draw black frames: stop the guest where it is
         * so the player can save-state or close other tabs first. */
        appendLogLine("error", `gpu: ${msg.reason}: ${msg.detail}`);
        guestPause.gpuTrouble(msg.reason);
        cpuWorker.postMessage({ type: "pause" } satisfies MainToCPUMessage);
        setGpuTrouble(msg.reason);
        return;
      }
      if (msg.type === "ready") {
        adapterLabel = msg.adapterName ?? "Software/Unknown";
        appendLogLine("info", `gpu adapter: ${adapterLabel}`);
        /* WebGPU renderer unless ?renderer=software asks for the reference. */
        const software = new URLSearchParams(location.search).get("renderer") === "software";
        if (msg.streamRenderer && !software) {
          cpuWorker.postMessage({ type: "set-gpu-mode", on: true } satisfies MainToCPUMessage);
          /* ?compressed=0: decode BCn / ASTC on the CPU even where the GPU samples them; =bc or =astc: that
           * family only (=bc is a desktop GPU's set: ASTC is decoded and re-encoded as BC). */
          const only = new URLSearchParams(location.search).get("compressed");
          const compressed = only !== "0";
          const dropped = only === "bc" ? COMPRESSION_ASTC : only === "astc" ? COMPRESSION_BC : 0;
          /* (The device bits - subgroups, float32-filterable, norm16, clip distances, dual source, more textures - stay either way.) */
          const deviceBits = msg.textureCompression & (DEVICE_SUBGROUPS | DEVICE_FLOAT32_FILTERABLE | DEVICE_NORM16 |
            DEVICE_CLIP_DISTANCES | DEVICE_DUAL_SOURCE | DEVICE_MORE_TEXTURES);
          cpuWorker.postMessage({ type: "set-gpu-compression", mask: compressed ? msg.textureCompression & ~dropped : deviceBits } satisfies
            MainToCPUMessage);
          if (compressed && msg.textureCompression) {
            appendLogLine("info", `textures upload compressed (${msg.textureCompression & 1 ? "BCn " : ""}${
              msg.textureCompression & 2 ? "ASTC" : ""})`);
          }
        }
        if (new URLSearchParams(location.search).get("jitasync") === "1") {
          cpuWorker.postMessage({ type: "set-jit-async", on: true } satisfies MainToCPUMessage);
        }
        /* ?cpuspeed=N: the virtual CPU clock, % of the Switch's. */
        const cpuSpeed = new URLSearchParams(location.search).get("cpuspeed");
        if (cpuSpeed !== null && Number.isFinite(Number(cpuSpeed))) {
          cpuWorker.postMessage({ type: "set-cpu-speed", percent: Number(cpuSpeed) } satisfies MainToCPUMessage);
        }
        /* ?date=YYYY-MM-DD: the console's clock starts on that day, at the
         * time of day it is here, and runs on from there. */
        const date = new URLSearchParams(location.search).get("date");
        if (date !== null && /^[0-9]{4}-[0-9]{2}-[0-9]{2}$/.test(date)) {
          const now = new Date();
          const [year, month, day] = date.split("-").map(Number);
          const then = new Date(now);
          then.setFullYear(year ?? now.getFullYear(), (month ?? 1) - 1, day ?? 1);
          if (Number.isFinite(then.getTime())) {
            const seconds = Math.round((then.getTime() - now.getTime()) / MS_PER_SECOND);
            cpuWorker.postMessage({ type: "set-clock-offset", seconds } satisfies MainToCPUMessage);
          }
        }
        /* ?cores=N: host threads for guest threads (0 = serial). */
        const cores = new URLSearchParams(location.search).get("cores");
        if (cores !== null && /^[0-9]+$/.test(cores)) {
          cpuWorker.postMessage({ type: "set-host-cores", cores: Number(cores) } satisfies MainToCPUMessage);
        }
        /* ?pincores=1|0: each guest thread only on its ideal core's host core
         * (docs/PARALLEL.md "Pinned cores"), or not; default by title. */
        const pincores = new URLSearchParams(location.search).get("pincores");
        if (pincores === "1" || pincores === "0") {
          cpuWorker.postMessage({ type: "set-pin-ideal-cores", on: pincores === "1" } satisfies MainToCPUMessage);
        }
        /* ?placement=free|strict: guest threads on any host core, or only
         * where their affinity allows (docs/PARALLEL.md "Free placement");
         * default by title. */
        const placement = new URLSearchParams(location.search).get("placement");
        if (placement === "free" || placement === "strict") {
          cpuWorker.postMessage({ type: "set-free-placement", on: placement === "free" } satisfies MainToCPUMessage);
        }
        /* ?env=NAME=VALUE;NAME=VALUE: the core's debug environment
         * variables (docs/PARALLEL.md tools), set before a game loads. */
        for (const pair of (new URLSearchParams(location.search).get("env") ?? "").split(";")) {
          const at = pair.indexOf("=");
          if (at > 0) cpuWorker.postMessage({ type: "set-env", name: pair.slice(0, at), value: pair.slice(at + 1) } satisfies MainToCPUMessage);
        }
        /* ?aslr=0: modules at fixed addresses, as voland-cli loads them -
         * for the PCs debug variables name. */
        /* ?aslrseed=N: that layout seed (the log names each run's). */
        const aslrSeed = new URLSearchParams(location.search).get("aslrseed");
        if (aslrSeed) cpuWorker.postMessage({ type: "set-aslr-seed", seed: aslrSeed } satisfies MainToCPUMessage);
        if (new URLSearchParams(location.search).get("aslr") === "0") {
          cpuWorker.postMessage({ type: "set-aslr", on: false } satisfies MainToCPUMessage);
        }
        /* ?polls=0: the plain scheduler (no poll coalescing), for A/B runs. */
        if (new URLSearchParams(location.search).get("polls") === "0") {
          cpuWorker.postMessage({ type: "set-poll-coalescing", on: false } satisfies MainToCPUMessage);
        }
        /* ?pacing=0: no wall-clock pacing (the game runs in slow motion when
         * the host is slower than the Switch). */
        window.__VOLAND_DEBUG__ = {
          dumpThreads: (backtrace: boolean) =>
            cpuWorker.postMessage({ type: "dump-threads", backtrace } satisfies MainToCPUMessage),
          setCpuSpeed: (percent: number) =>
            cpuWorker.postMessage({ type: "set-cpu-speed", percent } satisfies MainToCPUMessage),
          unplugControllers: (ms: number) => {
            unpluggedUntil = performance.now() + ms;
          },
          setEnv: (name: string, value: string) =>
            cpuWorker.postMessage({ type: "set-env", name, value } satisfies MainToCPUMessage),
          presentsNow: (): number => {
            const current = layout as MemoryLayout | null;
            return current ? publishedNow(current) : 0;
          },
        };
        /* ?gpucompute=0: compute dispatches stay on the CPU. */
        if (new URLSearchParams(location.search).get("gpucompute") === "0") {
          cpuWorker.postMessage({ type: "set-gpu-compute", on: false } satisfies MainToCPUMessage);
        }
        /* ?rworkers=N: the renderer's threads (tuning). */
        const rworkers = new URLSearchParams(location.search).get("rworkers");
        if (rworkers !== null && /^[0-9]+$/.test(rworkers)) {
          cpuWorker.postMessage({ type: "set-render-workers", count: Number(rworkers) } satisfies MainToCPUMessage);
        }
        /* ?gpuasync=0: GPU command processing back in the guest's ioctls. */
        const gpuAsyncParam = new URLSearchParams(location.search).get("gpuasync");
        if (gpuAsyncParam === "0" || gpuAsyncParam === "1") {
          cpuWorker.postMessage({ type: "set-gpu-async", on: gpuAsyncParam === "1" } satisfies MainToCPUMessage);
        }
        if (new URLSearchParams(location.search).get("pacing") === "0") {
          cpuWorker.postMessage({ type: "set-pacing", on: false } satisfies MainToCPUMessage);
        }
        /* ?free=N: free-running guest cores (the default, from the start)
         * from scheduler slice N on instead, so slice-counted warm-ups and
         * input recipes still mean what they did; ?free=0: slices only. */
        const free = new URLSearchParams(location.search).get("free");
        if (free !== null && /^[0-9]+$/.test(free)) {
          cpuWorker.postMessage({ type: "set-free-running", fromSlice: Number(free) } satisfies MainToCPUMessage);
        }
        gpuSlot = "ready";
        updateStatus();
        resolve();
      }
    }, () => { gpuSlot = "failed"; updateStatus(); resolve(); });
  });

  cpuWorker.postMessage({ type: "init", memory } satisfies MainToCPUMessage);
  /* The console language before any game can load (LanguageSetting changes it later). */
  cpuWorker.postMessage({ type: "set-language", language: effectiveLanguage(storedLanguageChoice(), navigator.language) } satisfies MainToCPUMessage);
  appendLogLine("debug", "cpu worker posted init message; awaiting layout handshake");

  await workersStarted({
    cpu: cpuReady,
    gpu: gpuReady,
    limitMs: WORKER_READY_TIMEOUT_MS,
    onCpuSlow: () => appendLogLine("warn", "still starting: downloading the emulator core and restoring your saves takes long (a slow connection or disk)"),
    onGpuSilent: () => {
      gpuSlot = "failed";
      appendLogLine("error", `gpu worker did not report within ${WORKER_READY_TIMEOUT_MS}ms`);
      updateStatus();
    },
  });

  /* Input (§18): written into the shared region every frame once the
   * layout is known; only connect/disconnect goes to the worker (§16). */
  const inputLayout = layout as MemoryLayout | null;
  if (inputLayout) {
    startInputLoop({
      buffer: memory.buffer,
      regionBase: toByteOffset(inputLayout.inputRegionBase),
      getGamepads: () => navigator.getGamepads(),
      touchTarget: canvas,
      guestFps: () => window.__VOLAND_STATS__?.fps ?? 0,
      bindings: getBindings,
      keyboardOwnPlayer: keyboardIsPlayer,
      rumble: () => rumblePlays(getGuestConsole().runState),
      onCapture: () => { void takePicture(); },
      phoneVibrator: phoneVibrator(),
      unplugged: () => performance.now() < unpluggedUntil,
      onConnectionChange: (change) => {
        const msg: MainToCPUMessage = change.connected
          ? { type: "controller-connected", index: change.slot, profileId: change.profileId }
          : { type: "controller-disconnected", index: change.slot };
        cpuWorker.postMessage(msg);
      },
    });
  }

  /* Wireless play (§20): the "Play together" tab's link to other players;
   * ?wireless=ROOM also joins this tab to the room's other tabs. Messages
   * cross the core through the network region. */
  const wireless = inputLayout
    ? createWirelessLink({ buffer: memory.buffer, regionBase: toByteOffset(inputLayout.networkRegionBase),
                           iceServers: readIceServers })
    : null;
  const wirelessRoom = new URLSearchParams(location.search).get("wireless");
  if (wireless && wirelessRoom) wireless.joinLocalRoom(wirelessRoom);

  /* rAF stops in hidden tabs, freezing input writes (§18); auto-pause
   * keeps the policy explicit instead of leaving it as a silent symptom. */
  document.addEventListener("visibilitychange", () => {
    const type = guestPause.onVisibility(document.hidden);
    if (type) cpuWorker.postMessage({ type } satisfies MainToCPUMessage);
  });

  // TypeScript's control flow analysis doesn't see assignments made inside
  // closures (the "layout" case above), so it treats `layout` as still
  // `null` here; the cast reasserts the declared type.
  const finalLayout = layout as MemoryLayout | null;

  /* Frame-rate meter: the framebuffer slots' publish counter, sampled once
   * a second straight from shared memory (no per-frame messages, §6). */
  let lastPublished = -1;
  const SPEED_STEP = 0.05;
  setInterval(() => {
    const current = layout as MemoryLayout | null;
    if (!current) return;
    const counters = new Int32Array(memory.buffer, toByteOffset(current.framebufferSlotBase), 2);
    /* Frames the WebGPU renderer presented count too (the GPU stream's counter). */
    const stream = new Int32Array(memory.buffer, toByteOffset(current.gpuRingBase), GPU_STREAM_HEADER_BYTES / 4);
    const published = (Atomics.load(counters, PUBLISH_INDEX) + Atomics.load(stream, OFF_PRESENTS / 4)) | 0;
    const fps = lastPublished < 0 ? 0 : (published - lastPublished) | 0;
    lastPublished = published;
    /* Slow motion: the audio worklet stretches what the core produced and
     * knows the game's speed; shown rounded to 5% so it does not flicker. */
    const audio = window.__VOLAND_AUDIO__;
    const speed = audio?.stretching === true && audio.speed !== undefined
      ? Math.max(SPEED_STEP, Math.round(Math.min(1, audio.speed) / SPEED_STEP) * SPEED_STEP) : 1;
    setGuestFps(fps, speed);
    window.__VOLAND_STATS__ = { fps, presents: published };
  }, 1000);

  /* Sound waits for the game's first picture after a load: the presented
   * frame counter, read straight from shared memory once an animation
   * frame until it moves (§6: nothing per frame crosses postMessage). */
  let soundWaitFrame = 0;
  const publishedNow = (current: MemoryLayout): number => {
    const counters = new Int32Array(memory.buffer, toByteOffset(current.framebufferSlotBase), 2);
    const stream = new Int32Array(memory.buffer, toByteOffset(current.gpuRingBase), GPU_STREAM_HEADER_BYTES / 4);
    return (Atomics.load(counters, PUBLISH_INDEX) + Atomics.load(stream, OFF_PRESENTS / 4)) | 0;
  };
  /* From the request on, while the game before it still draws... */
  function muteForLoad(): void {
    cancelAnimationFrame(soundWaitFrame);
    setAudioMuted(true);
  }
  /* ...until the new game, loaded by now, has drawn. */
  function unmuteWithFirstPicture(): void {
    const current = layout as MemoryLayout | null;
    if (!current) return;
    const before = publishedNow(current);
    const poll = (): void => {
      if (publishedNow(current) !== before) setAudioMuted(false);
      else soundWaitFrame = requestAnimationFrame(poll);
    };
    soundWaitFrame = requestAnimationFrame(poll);
  }

  function loadGame(file: File, extras: readonly File[] = []): Promise<GameLoadOutcome> {
    if (pendingLoad) {
      return Promise.resolve<GameLoadOutcome>({
        success: false,
        failure: { reason: "internal", message: "another game is still loading" },
      });
    }
    if (cpuSlot !== "ready") {
      return Promise.resolve<GameLoadOutcome>({
        success: false,
        failure: { reason: "internal", message: "the CPU worker is not running, so nothing can be loaded" },
      });
    }
    const refusal = guestPause.refuseLoad();
    if (refusal !== null) {
      return Promise.resolve<GameLoadOutcome>({ success: false, failure: { reason: "internal", message: refusal } });
    }
    muteForLoad();
    /* A load is a user gesture: the moment browsers allow audio to start. */
    if (finalLayout && memory) {
      /* ?audiofill=F: a fixed ring fill for the worklet to steer to, as a fraction (default: adaptive, §14). */
      const fill = Number(new URLSearchParams(location.search).get("audiofill"));
      void startAudioOutput(memory, toByteOffset(finalLayout.audioRingBase), AUDIO_RING_CAPACITY_FRAMES,
                            (message) => appendLogLine("info", message), fill > 0.1 && fill < 0.95 ? fill : undefined);
    }
    return new Promise<GameLoadOutcome>((resolve) => {
      pendingLoad = resolve;
      loadingFileName = file.name;
      resetGuestConsole();
      noteGameStarting();
      cpuWorker.postMessage({ type: "load-game", file, extras } satisfies MainToCPUMessage);
    });
  }

  function addToSdCard(files: readonly File[]): Promise<SdImportOutcome> {
    if (cpuSlot !== "ready") return Promise.resolve<SdImportOutcome>({ added: [], failed: files.map((f) => f.name) });
    return new Promise<SdImportOutcome>((resolve) => {
      pendingSd.push(resolve);
      cpuWorker.postMessage({ type: "sd-add-files", files } satisfies MainToCPUMessage);
    });
  }

  function respondText(text: string, accepted: boolean): void {
    clearTextInput();
    cpuWorker.postMessage({ type: "text-input-response", text, accepted } satisfies MainToCPUMessage);
  }

  function setFrameSkip(frames: number): void {
    cpuWorker.postMessage({ type: "set-frame-skip", frames } satisfies MainToCPUMessage);
  }

  function setDocked(docked: boolean): void {
    cpuWorker.postMessage({ type: "set-docked", docked } satisfies MainToCPUMessage);
  }

  function setLanguage(language: number): void {
    cpuWorker.postMessage({ type: "set-language", language } satisfies MainToCPUMessage);
  }

  /** amiibo (AmiiboPanel): a figure's tag dump on the virtual reader, or off it. */
  const amiibo: AmiiboReader = {
    tap(name: string, dump: ArrayBuffer): void {
      cpuWorker.postMessage({ type: "amiibo-tap", name, dump } satisfies MainToCPUMessage, [dump]);
    },
    remove(): void {
      cpuWorker.postMessage({ type: "amiibo-remove" } satisfies MainToCPUMessage);
    },
  };

  /** -1: the default host cores; 0: the serial scheduler (ThreadsSetting). */
  function setHostCores(cores: number): void {
    cpuWorker.postMessage({ type: "set-host-cores", cores } satisfies MainToCPUMessage);
  }

  function setPaused(paused: boolean): void {
    if (paused) guestPause.hold();
    else if (guestPause.release()) setGpuTrouble("");
    else return; /* the picture cannot come back: the note asking for a reload stays */
    cpuWorker.postMessage((paused ? { type: "pause" } : { type: "resume" }) satisfies MainToCPUMessage);
  }

  const systemFiles: SystemFilesApi = {
    add(files: readonly File[], id: string | null): Promise<SystemFileOutcome> {
      if (cpuSlot !== "ready") {
        return Promise.resolve<SystemFileOutcome>({ added: [], skipped: 0, errors: ["the emulator is not ready"] });
      }
      return new Promise<SystemFileOutcome>((resolve) => {
        pendingSystemAdd.push(resolve);
        cpuWorker.postMessage({ type: "system-file-add", files, id } satisfies MainToCPUMessage);
      });
    },
    list(): Promise<readonly string[]> {
      if (cpuSlot !== "ready") return Promise.resolve<readonly string[]>([]);
      return new Promise<readonly string[]>((resolve) => {
        pendingSystemList.push(resolve);
        cpuWorker.postMessage({ type: "system-files-list" } satisfies MainToCPUMessage);
      });
    },
  };

  function clearSdCard(): Promise<SdImportOutcome> {
    if (cpuSlot !== "ready") return Promise.resolve<SdImportOutcome>({ added: [], failed: [] });
    return new Promise<SdImportOutcome>((resolve) => {
      pendingSd.push(resolve);
      cpuWorker.postMessage({ type: "sd-clear" } satisfies MainToCPUMessage);
    });
  }

  return {
    adapterLabel: adapterLabel ?? "unavailable",
    cpuBackend:   cpuBackend   ?? "unavailable",
    guestRamMiB:  finalLayout ? Number(finalLayout.guestRamSize / (1024n * 1024n)) : 0,
    loadGame,
    addToSdCard,
    clearSdCard,
    systemFiles,
    setPaused,
    setFrameSkip,
    setDocked,
    setLanguage,
    amiibo,
    setHostCores,
    respondText,
    wireless,
  };
}

boot()
  .then(async result => {
    if (!result) return;
    appendLogLine("debug", "core online - mounting Solid shell");
    const { mountShell } = await import("./ui/mount");
    mountShell(result);
  })
  .catch(e => fatal(`unhandled boot error: ${(e as Error).message}`));

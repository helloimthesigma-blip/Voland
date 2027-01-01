/**
 * CPU emulation worker (docs/DESIGN.md section 16). Owns the core WASM
 * module instance and, once the Phase 2 scheduler exists, the guest
 * thread scheduler loop (§7).
 *
 * Instantiation contract: `emcmake cmake --build` (CPU_BACKEND=noop by
 * default, §24) emits `switch_core.js` + `switch_core.wasm` as an
 * EXPORT_ES6 module, and a POST_BUILD step in core/CMakeLists.txt stages
 * both into `platform/web/public/core/` so Vite serves them as static
 * assets. Without a web build the dynamic import below fails and this
 * worker reports a clear "error" message instead of a fake "ready" - the
 * boot path is meant to be exercised honestly, not stubbed into looking
 * alive.
 */

import type { AlbumPhotoHook, CpuBackendId, GameFileReadHook, GuestOutputHook, ModFileReadHook, SwitchCoreExports } from "@bindings/core";
import { enabledModFiles } from "./mod-store";
import { FeedFolder, playerNote, type StatusSample, statusLine } from "./log-feed";
import { CPU_BACKEND_DISPLAY_NAMES, backendVersionString } from "@bindings/core";
import { readMemoryLayout, toByteOffset } from "@bindings/layout";
import { OFF_WRITE } from "@bindings/gpu-records";
import { CoreResult, SYSTEM_FILES, formatTitleId, loadFailureFromResult, readCString, runStateAfterSlice, wantedSystemFileNote } from "@bindings/load";
import type { CheatInfo, CPUToMainMessage, MainToCPUMessage } from "@bindings/protocol";
import { clearSdFiles, diffManifests, parseManifest, persistSdFile, removeSdFile, restoreSdFiles } from "./sd-persistence";
import { canStoreSaves, isSaveName, loadSaveArchives, readTar, removeSaveArchive, saveNameOfTar, storeSaveArchive, tarNameOfSave, writeTar } from "./save-store";
import { describeSaveName, writeSaveArchive } from "@bindings/save-archive";
import {
  CHUNK_BYTES, type ChunkCodec, PLAN_BYTES, coreBuildKey, createStateFile, deleteState, listStates, newStateId, openStateFile, sweepUnfinishedStates,
  parsePlan, planMismatch,
  isWholeState, readState, readStoredPlan, stateInfo, withBuildKey, writeState, writeStateInfo,
} from "./savestate";
import { pageWorkerClass } from "./page-worker";
import { parseTextInputRequest } from "./text-input";
import { AMIIBO_AREA_RECORD_BYTES, amiiboNickname, loadAmiiboArea, storeAmiiboArea, uidKeyOfDump } from "./amiibo-store";
import { JIT_HOT_MAX_OFFSETS, hotListName, readHotList, writeHotList } from "./jit-hot-store";

const self: DedicatedWorkerGlobalScope =
  globalThis as unknown as DedicatedWorkerGlobalScope;

function log(level: "debug" | "info" | "warn" | "error", message: string): void {
  const msg: CPUToMainMessage = { type: "log", level, message };
  self.postMessage(msg);
}

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

/** Emscripten EXPORT_ES6+MODULARIZE factory shape: a default export that
 * takes an options object (the imported WebAssembly.Memory for
 * -sIMPORTED_MEMORY, plus the game-file read hook wasm_entry.c's EM_JS
 * looks up on `Module`) and resolves to the instantiated module's exports. */
interface CoreModuleOptions {
  readonly wasmMemory:         WebAssembly.Memory;
  readonly volandReadGameFile: GameFileReadHook;
  readonly volandReadModFile: ModFileReadHook;
  readonly volandGuestOutput:  GuestOutputHook;
  readonly volandAlbumPhoto:   AlbumPhotoHook;
}
type CoreModuleFactory = (options: CoreModuleOptions) => Promise<SwitchCoreExports>;

/* Under the app's base path (vite.config.ts `base`), so a build served
 * from a subdirectory (e.g. a GitHub Pages project site) finds its files. */
const CORE_MODULE_URL = `${import.meta.env.BASE_URL}core/switch_core.js`;
const CORE_WASM_URL = `${import.meta.env.BASE_URL}core/switch_core.wasm`;

/* pl:u's system font (§1.6: an openly licensed font - Noto Sans, SIL OFL
 * 1.1, see public/fonts/OFL.txt - never Nintendo's). */
const SHARED_FONT_URL = `${import.meta.env.BASE_URL}fonts/NotoSans-Regular.ttf`;

/** Upper bound on a core Error message (static strings, all short). */
const CORE_ERROR_MESSAGE_MAX_BYTES = 1024;
/** core/common/log.h LOG_RECENT_LINES x (LOG_RECENT_LINE_BYTES + 1). */
const RECENT_PROBLEMS_MAX_BYTES = 32 * 241;

let core: SwitchCoreExports | null = null;
let coreMemory: WebAssembly.Memory | null = null;

/* The loaded program's file. The core reads it while the program runs
 * (fsp-srv serves the RomFS from it, emulator.h), so it stays attached
 * until the next load replaces it. */
let activeGameFile: File | null = null;
const fileReader = new FileReaderSync();

/** byte_source.h `read` realized over FileReaderSync + `blob.slice()`
 * (§15): synchronous, exact-length, straight into linear memory. */
/* Game-file read-ahead. Each FileReaderSync read costs a fixed trip to
 * the browser's blob store (most of a small read's time), and the core
 * reads RomFS in small, mostly sequential pieces, so reads go through
 * READ_CHUNK_BYTES-aligned chunks kept in a small LRU (plain worker-heap
 * ArrayBuffers the core never sees; bytes are copied into linear memory). */
const READ_CHUNK_BYTES = 256 * 1024;
const READ_CACHE_CHUNKS = 512;
/** Reads bigger than this skip the cache (one direct read). */
const READ_DIRECT_BYTES = 4 * 1024 * 1024;
/** Chunk index -> bytes, in least- to most-recently used order. */
const readCache = new Map<number, Uint8Array>();

/** Chunks read at least once since the load (read amplification). */
const chunksSeen = new Set<number>();

function cacheChunk(index: number, bytes: Uint8Array): void {
  readCache.delete(index);
  readCache.set(index, bytes);
  if (readCache.size > READ_CACHE_CHUNKS) {
    const oldest = readCache.keys().next();
    if (!oldest.done) readCache.delete(oldest.value);
  }
}

function readChunk(file: File, index: number): Uint8Array {
  const cached = readCache.get(index);
  if (cached) {
    readCache.delete(index);
    readCache.set(index, cached);
    return cached;
  }
  const start = index * READ_CHUNK_BYTES;
  const bytes = new Uint8Array(fileReader.readAsArrayBuffer(file.slice(start, Math.min(file.size, start + READ_CHUNK_BYTES))));
  perf.fileReads++;
  chunksSeen.add(index);
  perf.fileChunks = chunksSeen.size;
  cacheChunk(index, bytes);
  return bytes;
}

/* Mods (§19, workers/mod-store.ts): the enabled mods' files for the game
 * being loaded, by the id the core was given for each. */
let modFiles: File[] = [];
let modNames: string[] = [];

const readModFile: ModFileReadHook = (id, offset, destination, size) => {
  const file = modFiles[id];
  if (!file || !coreMemory || offset + size > file.size) return false;
  try {
    const bytes = fileReader.readAsArrayBuffer(file.slice(offset, offset + size));
    if (bytes.byteLength !== size) return false;
    new Uint8Array(coreMemory.buffer, destination, size).set(new Uint8Array(bytes));
    return true;
  } catch {
    return false;
  }
};

const NCA_PROGRAM_ID_OFFSET = 0x210;
const SECONDS_PER_MINUTE = 60;
/* This tab's name to the others in wireless play (§20): random, never 0. */
const CONSOLE_ID: bigint = crypto.getRandomValues(new BigUint64Array(1))[0] || 1n;

/** A decrypted NCA's program id (header field 0x210) as 16 hex digits;
 * null for anything else (NRO homebrew has no mods). */
async function ncaProgramId(file: File): Promise<string | null> {
  if (file.size < 0x400) return null;
  const header = new DataView(await file.slice(0x200, 0x218).arrayBuffer());
  const magic = String.fromCharCode(header.getUint8(0), header.getUint8(1), header.getUint8(2), header.getUint8(3));
  if (magic !== "NCA3" && magic !== "NCA2") return null;
  return header.getBigUint64(NCA_PROGRAM_ID_OFFSET - 0x200, true).toString(16).padStart(16, "0");
}

/** The mod name a game folder's other NCAs go to the core under. */
const GAME_FOLDER_MOD = "(game folder)";

/** Lists the title's enabled mods into the core (before emulator_load),
 * then `extras`, the game folder's other NCAs (after the mods, so an
 * update installed as a mod wins over the folder's). */
async function prepareMods(file: File, extras: readonly File[]): Promise<void> {
  modFiles = [];
  modNames = [];
  const target = core;
  if (!target) return;
  target._emulator_mods_clear_ffi();
  let titleId: string | null = null;
  try {
    titleId = await ncaProgramId(file);
    if (!titleId) return;
    const files = await enabledModFiles(titleId);
    const used = new Set<string>();
    for (const entry of files) {
      withCString(entry.mod, (mod) => withCString(entry.path, (path) => {
        if (target._emulator_mods_add_ffi(mod, path, BigInt(`0x${titleId}`), BigInt(entry.file.size), modFiles.length) === 1) {
          modFiles.push(entry.file);
          used.add(entry.mod);
        }
      }));
    }
    modNames = [...used];
    if (modFiles.length > 0) log("info", `mods: ${modFiles.length} file(s) from ${modNames.join(", ")}`);
    let fromFolder = 0;
    for (const extra of extras) {
      withCString(GAME_FOLDER_MOD, (mod) => withCString(extra.name, (path) => {
        if (target._emulator_mods_add_ffi(mod, path, BigInt(`0x${titleId}`), BigInt(extra.size), modFiles.length) === 1) {
          modFiles.push(extra);
          fromFolder++;
        }
      }));
    }
    if (fromFolder > 0) log("info", `game folder: ${fromFolder} more NCA file(s) (control, update, DLC)`);
    else if (files.length > 0) log("warn", `mods: none of the ${files.length} file(s) in the enabled mods are romfs/, exefs/, cheats/ or patch files for ${titleId}`);
  } catch (e) {
    log("warn", `mods: could not read the installed mods: ${e instanceof Error ? e.message : String(e)}`);
  }
}

function cheatsMessage(titleId: string): CPUToMainMessage {
  const cheats: CheatInfo[] = [];
  if (core && coreMemory) {
    const count = core._emulator_cheat_count_ffi();
    for (let i = 0; i < count; i++) {
      const flags = core._emulator_cheat_flags_ffi(i);
      cheats.push({ name: readCString(coreMemory.buffer, Number(core._emulator_cheat_name_ffi(i)), 64),
                    enabled: (flags & 1) !== 0, master: (flags & 2) !== 0 });
    }
  }
  let buildId = "";
  if (core && coreMemory) {
    const at = Number(core._emulator_main_build_id_ffi());
    if (at) buildId = Array.from(new Uint8Array(coreMemory.buffer, at, 32), (b) => b.toString(16).padStart(2, "0")).join("");
  }
  return { type: "cheats", titleId, buildId, mods: modNames, cheats };
}

const readGameFile: GameFileReadHook = (offset, destination, size) => {
  if (!activeGameFile || !coreMemory) return false;
  const file = activeGameFile;
  const started = performance.now();
  try {
    if (offset + size > file.size) return false;
    const target = new Uint8Array(coreMemory.buffer, destination, size);
    if (size > READ_DIRECT_BYTES) {
      const bytes = fileReader.readAsArrayBuffer(file.slice(offset, offset + size));
      perf.fileReads++;
      if (bytes.byteLength !== size) return false;
      target.set(new Uint8Array(bytes));
      return true;
    }
    let done = 0;
    while (done < size) {
      const at = offset + done;
      const index = Math.floor(at / READ_CHUNK_BYTES);
      const chunk = readChunk(file, index);
      const within = at - index * READ_CHUNK_BYTES;
      const take = Math.min(size - done, chunk.byteLength - within);
      if (take <= 0) return false;
      target.set(chunk.subarray(within, within + take), done);
      done += take;
    }
    return true;
  } catch (e) {
    log("warn", `game file read failed at offset ${offset}: ${e instanceof Error ? e.message : String(e)}`);
    return false;
  } finally {
    perf.fileReadBytes += size;
    perf.fileReadMs += performance.now() - started;
  }
};

const guestOutput: GuestOutputHook = (address, length) => {
  if (!coreMemory) return;
  // slice() copies out of the shared buffer; TextDecoder rejects SAB views.
  const bytes = new Uint8Array(coreMemory.buffer, address, length).slice();
  const msg: CPUToMainMessage = { type: "guest-output", text: new TextDecoder().decode(bytes) };
  self.postMessage(msg);
};

/* The Capture button's core half (src/captures.ts). A title's photo is
 * copied and posted at once: the core waits for this call. */
const PHOTO_TEXEL_BYTES = 4;
const albumPhoto: AlbumPhotoHook = (address, width, height) => {
  if (!coreMemory) return;
  if (!address) {
    self.postMessage({ type: "game-photo", picture: null } satisfies CPUToMainMessage);
    return;
  }
  const bytesPerRow = width * PHOTO_TEXEL_BYTES;
  const pixels = new ArrayBuffer(bytesPerRow * height);
  new Uint8Array(pixels).set(new Uint8Array(coreMemory.buffer, address, pixels.byteLength));
  const picture = { pixels, width, height, bytesPerRow, bgra: false };
  self.postMessage({ type: "game-photo", picture } satisfies CPUToMainMessage, [pixels]);
};

/** Am_Capture (am.h), by value. */
const CAPTURE_ANSWERS = ["screen", "game", "refused"] as const;

/* ------------------------------------------------------------------ */
/* Run loop (§7): scheduler slices in ~12ms bursts, then yield so      */
/* lifecycle messages (pause, a new load) are handled promptly.        */
/* ------------------------------------------------------------------ */

const SLICE_CYCLES = 200_000n;

/** Run-loop counters, read by the perf harness (platform/web/tools/perf.mjs)
 * through the worker's global scope; nothing posts them. */
interface CpuPerf {
  /** performance.now() when the current game started running. */
  startedMs: number;
  slices: number;
  /** Time inside emulator_run_slice (includes file reads). */
  sliceMs: number;
  /** Time between bursts: the event loop, timers, messages. */
  yieldMs: number;
  bursts: number;
  fileReads: number;
  fileReadBytes: number;
  fileReadMs: number;
  /** Distinct chunks read (more reads than this are re-reads of evicted chunks). */
  fileChunks: number;
  /** Core counters (emulator_perf_counters_ffi), refreshed every burst. */
  ticks: number;
  svcs: number;
  gpuBytes: number;
  gpuStalls: number;
  /** Time the core waited for the GPU/video worker to drain a full ring. */
  streamWaitMs: number;
  /** Pictures the game presented (vi). */
  frames: number;
  /** Time guest ioctls waited for the GPU thread's lock (command processing). */
  gpuLockMs: number;
  /** Times the guest waited for the GPU thread to catch up (latency bound). */
  gpuLatencyStalls: number;
  /** JIT regions compiled, evicted, trimmed, code generations, stale regions, install ms. */
  jitCompiled: number;
  jitEvicted: number;
  jitTrimmed: number;
  jitGenerations: number;
  jitStale: number;
  jitInstallMs: number;
  /** Time the GPU thread spent running calls (against wall time: how busy it is). */
  gpuRunMs: number;
  /** Renderer counters (emulator_render_stats_ffi), by name. */
  render: Record<string, number>;
}
const perf: CpuPerf = {
  startedMs: 0, slices: 0, sliceMs: 0, yieldMs: 0, bursts: 0,
  fileReads: 0, fileReadBytes: 0, fileReadMs: 0, fileChunks: 0, ticks: 0, svcs: 0, gpuBytes: 0, gpuStalls: 0, streamWaitMs: 0, frames: 0, gpuLockMs: 0, gpuLatencyStalls: 0, jitCompiled: 0, jitEvicted: 0, jitTrimmed: 0, jitGenerations: 0, jitStale: 0,
  jitInstallMs: 0, gpuRunMs: 0, render: {},
};
(globalThis as unknown as { __VOLAND_CPU_PERF__: CpuPerf }).__VOLAND_CPU_PERF__ = perf;
const PERF_COUNTERS = 15;
let perfBuffer = 0;
let lastBurstEnd = 0;

/* Yielding between bursts: setTimeout(0) is clamped to 4 ms once timers
 * nest (HTML timer rules), which cost a quarter of the worker's time
 * against 12 ms bursts. A message to ourselves on a private channel runs
 * as the next task with no clamp, and still lets lifecycle messages and
 * timers in between. It carries no data (§6: a scheduling signal only). */
const yieldChannel = new MessageChannel();
/** One burst at a time, however often load/resume ask for one. */
let burstPending = false;
yieldChannel.port1.onmessage = () => {
  burstPending = false;
  runBurst();
};
function scheduleBurst(): void {
  if (burstPending) return;
  burstPending = true;
  yieldChannel.port2.postMessage(null);
}

function refreshCorePerf(): void {
  if (!core || !coreMemory) return;
  if (perfBuffer === 0) perfBuffer = core._malloc(PERF_COUNTERS * 8);
  if (perfBuffer === 0) return;
  const count = core._emulator_perf_counters_ffi(BigInt(perfBuffer), PERF_COUNTERS);
  const values = new BigUint64Array(coreMemory.buffer, perfBuffer, PERF_COUNTERS);
  if (count >= PERF_COUNTERS) {
    perf.ticks = Number(values[0] ?? 0n);
    perf.svcs = Number(values[1] ?? 0n);
    perf.gpuBytes = Number(values[2] ?? 0n);
    perf.gpuStalls = Number(values[3] ?? 0n);
    perf.streamWaitMs = Number(values[4] ?? 0n) / 1e6;
    perf.frames = Number(values[5] ?? 0n);
    perf.gpuLockMs = Number(values[6] ?? 0n) / 1e6;
    perf.gpuLatencyStalls = Number(values[7] ?? 0n);
    perf.jitCompiled = Number(values[8] ?? 0n);
    perf.jitEvicted = Number(values[9] ?? 0n);
    perf.jitTrimmed = Number(values[10] ?? 0n);
    perf.jitGenerations = Number(values[11] ?? 0n);
    perf.jitStale = Number(values[12] ?? 0n);
    perf.jitInstallMs = Number(values[13] ?? 0n) / 1e6;
    perf.gpuRunMs = Number(values[14] ?? 0n) / 1e6;
  }
  {
    const stats = new BigUint64Array(coreMemory.buffer, Number(core._emulator_render_stats_ffi()), RENDER_STAT_NAMES.length);
    perf.render = Object.fromEntries(RENDER_STAT_NAMES.map((name, i) => [name, Number(stats[i] ?? 0n)]));
  }
  pollEventFeed();
}

/* The readable event log (workers/log-feed.ts): the core's milestones and
 * first-seen problems, folded and explained, polled at most once a
 * second; a status line and the "N more" counts every STATUS_EVERY_MS. */
const FEED_POLL_MS = 1000;
const FEED_TEXT_MAX_BYTES = 64 * 1024;
const STATUS_EVERY_MS = 30_000;
const feed = new FeedFolder();
let lastFeedPoll = 0;
let lastStatusAt = 0;
let statusBase: StatusSample | null = null;
let statusPrevious: StatusSample | null = null;

function statusSample(now: number): StatusSample {
  return { wallSeconds: (now - perf.startedMs) / 1000, virtualSeconds: perf.ticks / TIMER_HZ, frames: perf.frames };
}

/** Logs the core's events since the last call. `tell`: and shows the
 * player's notes; without, those of a game (or a time) left behind go. */
function takeEventFeed(tell: boolean): void {
  if (!core || !coreMemory) return;
  const text = readCString(coreMemory.buffer, Number(core._emulator_take_log_events_ffi()), FEED_TEXT_MAX_BYTES);
  const lines = text.split("\n").filter((l) => l.length > 0);
  for (const entry of feed.take(lines)) log(entry.level, entry.message);
  if (!tell) return;
  for (const line of lines) {
    const note = playerNote(line);
    if (note) self.postMessage({ type: "player-note", text: note.text, seconds: note.seconds } satisfies CPUToMainMessage);
  }
}

function pollEventFeed(): void {
  if (!core || !coreMemory) return;
  const now = performance.now();
  if (now - lastFeedPoll < FEED_POLL_MS) return;
  lastFeedPoll = now;
  takeEventFeed(true);
  if (!running || paused) return;
  if (!statusBase) {
    statusBase = statusSample(now);
    statusPrevious = statusBase;
    lastStatusAt = now;
    return;
  }
  if (now - lastStatusAt < STATUS_EVERY_MS) return;
  lastStatusAt = now;
  const sample = statusSample(now);
  log("info", statusLine(statusPrevious ?? statusBase, sample));
  statusPrevious = sample;
  for (const entry of feed.summary()) log(entry.level, entry.message);
}
/* Host time per emulator_run_for call. Each call ends with the guest
 * cores parking while the slowest finishes its current run (up to one
 * SLICE_CYCLES budget, ~2 ms), so a short burst parks them for a large
 * share: at Tears of the Kingdom's Lookout Landing 12 ms bursts parked
 * each core ~16% of the time, 36 ms ones ~7% (9.46 vs 8.73 fps, 4 of 4
 * pairs; Silksong and MK8DX unchanged). Input reaches the cores through
 * linear memory, not messages, so it is not delayed by a longer burst;
 * only lifecycle messages (pause, save states, settings) wait for one. */
const BURST_MS = 36;
let running = false;
let loadedTitleId: string | null = null;
let paused = false;
/** The user's frame skip (set-frame-skip); applied to every core load. */
let frameSkip = 0;
/** Docked or handheld (set-docked); applied to every core load. */
let docked = false;
/** The console's language (set-language, a SetLanguage); applied to every core load. */
let consoleLanguage = 1; /* American English until the page says */
/** Seconds the console clock runs from the host's (set-clock-offset, ?date=). */
let clockOffsetSeconds = 0;

/** The console's clock now: Unix seconds. */
const consoleSeconds = (): bigint => BigInt(Math.floor(Date.now() / 1000) + clockOffsetSeconds);
/** The host's time zone, in seconds east of UTC. */
const utcOffsetSeconds = (): number => -new Date().getTimezoneOffset() * SECONDS_PER_MINUTE;
/** The renderer the main thread chose (set-gpu-mode); applied to every core load. */
let gpuMode = false;
/** Block-compressed formats the GPU samples (set-gpu-compression). */
let gpuCompression = 0;
/** Host threads running guest threads (docs/PARALLEL.md): the Switch's
 * three application cores where the machine has room for them besides the
 * page and the CPU and GPU workers (Silksong gameplay: 1.94x parallelism
 * on 3, 1.35x on 2). ?cores=N (set-host-cores) overrides; 0 is the serial
 * scheduler. Applied to every core load. */
const MAX_DEFAULT_HOST_CORES = 3;
const HOST_THREADS_RESERVED = 2;
const DEFAULT_HOST_CORES = Math.max(
  1, Math.min(MAX_DEFAULT_HOST_CORES, (self.navigator.hardwareConcurrency || 4) - HOST_THREADS_RESERVED));
/** Cores chosen with ?cores=N (set-host-cores); null = the default. */
let requestedHostCores: number | null = null;
/** Titles the default runs on the serial scheduler. None since the per-core
 * pick (docs/PARALLEL.md "Pollers and priority"); ?cores=0 if one misbehaves:
 * - Super Smash Bros. Ultimate was here (fights 18-22 fps serial, 9.5 on
 *   three cores); now three cores win: fights 22-27 fps vs 12-21 serial
 *   (random stages; pacing off), and the game runs faster.
 * - Tears of the Kingdom: ~3x serial's progress per virtual second on three
 *   cores; 3 of 3 browser runs clean (natively 7 of 9). */
const SERIAL_TITLES: ReadonlySet<string> = new Set();
/** The virtual CPU clock by title (percent of the Switch's 1.02 GHz): a
 * serial title whose threads share one core gets more instructions per
 * virtual second where the host keeps up. ?cpuspeed=N overrides. */
const TITLE_CPU_PERCENT: ReadonlyMap<string, number> = new Map();
/** ?cpuspeed=N (set-cpu-speed); null = the title's default. */
let requestedCpuPercent: number | null = null;

/** Guest registers a JIT region keeps in wasm locals, by title (others get
 * the core's default, 8; ?env=JIT_LOCAL_REGS=N overrides both):
 * - Super Mario Odyssey: 4. Its main thread is bound by compiled code, and
 *   with fewer registers live across a region V8 spills less: New Donk
 *   City +1.8%, Seaside +2.4%, Luncheon +1.4% (all nine rounds won;
 *   docs/JIT.md "Guest registers"). */
const TITLE_JIT_LOCAL_REGS: ReadonlyMap<string, number> = new Map([["0100000000010000", 4]]);

function applyJitLocalRegs(target: SwitchCoreExports): void {
  target._emulator_set_jit_local_regs_ffi((loadedTitleId !== null ? TITLE_JIT_LOCAL_REGS.get(loadedTitleId) : undefined) ?? 0);
}

function applyCpuSpeed(target: SwitchCoreExports): void {
  const percent = requestedCpuPercent ?? (loadedTitleId !== null ? TITLE_CPU_PERCENT.get(loadedTitleId) : undefined) ?? 100;
  target._emulator_set_cpu_percent_ffi(percent);
  if (percent !== 100) log("info", `virtual CPU at ${percent}% of the Switch's clock`);
}


/** Poll coalescing (set-poll-coalescing; ?polls=0 turns it off). */
let pollCoalescing = true;
/** Pinned cores (set-pin-ideal-cores; ?pincores=1|0): each guest thread
 * only on its ideal core's host core (docs/PARALLEL.md "Pinned cores").
 * null = the title's default. */
let requestedPinIdealCores: boolean | null = null;
/** Titles pinned by default (none: Animal Crossing's name-entry crash was
 * the browser enforcing no affinity at all, docs/PARALLEL.md "Affinity in
 * the browser"; with affinity it needs no pinning). */
const PINNED_TITLES: ReadonlySet<string> = new Set();
function applyPinning(target: SwitchCoreExports): void {
  const pinned = requestedPinIdealCores ?? (loadedTitleId !== null && PINNED_TITLES.has(loadedTitleId));
  target._emulator_set_pin_ideal_cores_ffi(pinned ? 1 : 0);
  if (pinned) log("info", "pinned cores: each guest thread only on its ideal core's host core");
}
/** Titles whose guest threads may run on any host core by default (free
 * placement, docs/PARALLEL.md "Free placement"). Most titles keep affinity:
 * the per-core pick keeps a guest core's threads in priority order, which
 * Tears of the Kingdom's loader needs (?placement=free|strict overrides).
 * Hollow Knight pins most of its threads to core 1, a priority-29 DSP
 * thread among them; on one host core that core falls behind and its
 * lower priorities starve (stall ~50 s in), while free placement reaches
 * the title at 22 fps. */
const FREE_PLACEMENT_TITLES: ReadonlySet<string> = new Set(["0100633007D48000"]);
/** ?placement=free|strict (set-free-placement); null = the title's default. */
let requestedFreePlacement: boolean | null = null;

function applyPlacement(target: SwitchCoreExports): void {
  const free = requestedFreePlacement ?? (loadedTitleId !== null && FREE_PLACEMENT_TITLES.has(loadedTitleId));
  target._emulator_set_free_placement_ffi(free ? 1 : 0);
  if (free) log("info", "free thread placement: any host core runs any guest thread");
}

/** Free-running guest cores (set-free-running; ?free=N): from slice N on,
 * one run_for call per burst instead of a loop of slices. 0 = off; on from
 * the start by default (docs/PARALLEL.md). null = the title's default. */
let requestedFreeFromSlice: number | null = null;
/** Titles that run in slices by default instead of free-running (none:
 * Tears of the Kingdom ran sliced until its skinned meshes moved to the
 * GPU; since then it is 14.3-14.7 fps free vs 11.1-11.4 sliced, where its
 * cores waited at slice barriers half the time - browser, 3 cores,
 * 2026-11-16). */
const SLICED_TITLES: ReadonlySet<string> = new Set();
function freeFromSlice(): number {
  if (requestedFreeFromSlice !== null) return requestedFreeFromSlice;
  return loadedTitleId !== null && SLICED_TITLES.has(loadedTitleId) ? 0 : 1;
}
/** Wall-clock pacing (set-pacing; ?pacing=0 turns it off): the game runs at
 * real speed with fewer frames instead of in slow motion. */
let pacing = true;
let freeRunning = false;
/** Asynchronous GPU (set-gpu-async; ?gpuasync=0 turns it off): GPU command
 * processing on its own thread beside the guest (docs/ASYNC_GPU.md). */
let gpuAsync = true;
/** The renderer's threads (set-render-workers; ?rworkers=N): 0 = as many as it starts with. */
let renderWorkers = 0;
/** Compute dispatches on the GPU (set-gpu-compute; ?gpucompute=0 turns it off). */
let gpuCompute = true;

function applyGpuAsync(target: SwitchCoreExports): void {
  const on = target._emulator_set_gpu_async_ffi(gpuAsync ? 1 : 0) === 1;
  log("info", `asynchronous GPU ${on ? "on" : gpuAsync ? "unavailable" : "off"}`);
}

function applyHostCores(target: SwitchCoreExports): void {
  const serialTitle = loadedTitleId !== null && SERIAL_TITLES.has(loadedTitleId);
  const hostCores = requestedHostCores ?? (serialTitle ? 0 : DEFAULT_HOST_CORES);
  const inEffect = target._emulator_set_host_cores_ffi(hostCores);
  log("info", `guest threads on ${inEffect === 0 ? "the serial scheduler" : `${inEffect} host core(s)`}`);
}

function postRunState(state: "running" | "exited" | "crashed" | "deadlock" | "paused", detail: string, advice = "", relaunch = false): void {
  const msg: CPUToMainMessage = { type: "run-state", state, detail, advice, relaunch };
  self.postMessage(msg);
}

/* A software keyboard is up (the guest is waiting on it): ask the player
 * once per request. */
const TEXT_REQUEST_BYTES = 8192;
let textRequestShown = false;

function pollTextInput(): void {
  if (!core || !coreMemory || textRequestShown) return;
  const buffer = core._malloc(TEXT_REQUEST_BYTES);
  if (buffer === 0) return;
  try {
    if (core._emulator_text_request_ffi(BigInt(buffer), TEXT_REQUEST_BYTES) !== 1) return;
    const bytes = new Uint8Array(coreMemory.buffer, buffer, TEXT_REQUEST_BYTES).slice();
    const end = bytes.indexOf(0);
    const request = parseTextInputRequest(new TextDecoder().decode(bytes.subarray(0, end < 0 ? bytes.length : end)));
    if (!request) return;
    textRequestShown = true;
    const msg: CPUToMainMessage = { type: "text-input-request", request };
    self.postMessage(msg);
  } finally {
    core._free(buffer);
  }
}

function runBurst(): void {
  if (!core || !running || paused || stateBusy) return; /* a save state awaits the GPU worker with the guest frozen */
  const burstStart = performance.now();
  if (lastBurstEnd > 0) perf.yieldMs += burstStart - lastBurstEnd;
  perf.bursts++;
  const deadline = burstStart + BURST_MS;
  let now = burstStart;
  while (now < deadline) {
    const fromSlice = freeFromSlice();
    if (!freeRunning && fromSlice > 0 && perf.slices >= fromSlice - 1) {
      freeRunning = true;
      core._emulator_set_free_running_ffi(1);
      log("debug", `free-running guest cores from slice ${perf.slices + 1}`);
    }
    const status = freeRunning
      ? core._emulator_run_for_ffi(Math.max(1, Math.ceil(deadline - now)), SLICE_CYCLES)
      : core._emulator_run_slice_ffi(SLICE_CYCLES);
    const after = performance.now();
    perf.slices++;
    perf.sliceMs += after - now;
    now = after;
    const finished = runStateAfterSlice(status);
    if (finished) {
      running = false;
      const ticks = core._emulator_virtual_ticks_ffi();
      const detail = finished === "crashed"
        ? `stopped at pc=0x${core._emulator_crash_pc_ffi().toString(16)}`
        : `virtual time ${ticks} ticks`;
      {
        /* The core's own recent warnings/errors (e.g. svcBreak's reason,
         * or what led a title to exit), which otherwise only reach the
         * developer console. */
        const recent = readCString((coreMemory as WebAssembly.Memory).buffer, Number(core._emulator_recent_problems_ffi()), RECENT_PROBLEMS_MAX_BYTES);
        for (const line of recent.split("\n").filter((l) => l.length > 0)) log("warn", `core: ${line}`);
      }
      takeEventFeed(true); /* its last words */
      const relaunch = finished === "exited" && core._emulator_relaunch_wanted_ffi() === 1;
      postRunState(finished, detail, wantedSystemFileNote(core._emulator_wanted_system_data_ffi()), relaunch);
      return;
    }
  }
  pollTextInput();
  refreshCorePerf();
  lastBurstEnd = performance.now();
  scheduleBurst();
}

function startRunning(): void {
  statusBase = null;
  statusPrevious = null;
  feed.reset();
  Object.assign(perf, { startedMs: performance.now(), slices: 0, sliceMs: 0, yieldMs: 0, bursts: 0,
                        fileReads: 0, fileReadBytes: 0, fileReadMs: 0, fileChunks: 0 });
  lastBurstEnd = 0;
  running = true;
  paused = false;
  core?._emulator_pacing_resync_ffi();
  postRunState("running", "");
  scheduleBurst();
}

async function loadCoreModule(memory: WebAssembly.Memory): Promise<SwitchCoreExports> {
  /* An absolute URL, not the bare root-relative path: Vite's dev server
   * appends `?import` to root-relative dynamic imports and then refuses
   * to serve files under public/ as modules ("can only be referenced via
   * HTML tags"). A full URL bypasses that rewrite in dev and is
   * equivalent in a production build. */
  const coreUrl = new URL(CORE_MODULE_URL, self.location.origin).href;
  const factory = (await import(/* @vite-ignore */ coreUrl)).default as CoreModuleFactory;
  /* The core's threads, now and later (page-worker.ts). */
  const threads = pageWorkerClass(
    (message, transfer) => self.postMessage(message satisfies CPUToMainMessage, transfer),
    ({ message, filename, lineno, colno }) => log("error", `a core thread stopped: ${message} (${filename}:${lineno}:${colno})`),
  );
  Object.defineProperty(self, "Worker", { value: threads, configurable: true, writable: true });
  return factory({ wasmMemory: memory, volandReadGameFile: readGameFile, volandReadModFile: readModFile, volandGuestOutput: guestOutput, volandAlbumPhoto: albumPhoto });
}

/** ?aslr=0 (set-aslr): load programs without address-space randomisation. */
let aslr = true;
/** ?aslrseed=N (set-aslr-seed): this seed instead of a random one - to
 * replay a layout a run logged (diagnostics). */
let fixedAslrSeed: bigint | null = null;

function randomAslrSeed(): bigint {
  if (!aslr) return 0n;
  const words = crypto.getRandomValues(new BigUint64Array(1));
  const random = words[0] ?? 1n;
  const seed = fixedAslrSeed ?? (random === 0n ? 1n : random); // 0 disables ASLR (address_space.h)
  log("info", `address-space layout seed ${seed} (?aslrseed=${seed} replays it)`);
  return seed;
}

/** Copies `bytes` into a fresh `_malloc` block; the caller owns it. */
function copyIntoCore(bytes: Uint8Array): number {
  if (!core || !coreMemory) return 0;
  const pointer = core._malloc(bytes.byteLength + 1);
  if (pointer === 0) return 0;
  const view = new Uint8Array(coreMemory.buffer, pointer, bytes.byteLength + 1);
  view.set(bytes);
  view[bytes.byteLength] = 0;
  return pointer;
}

/** Runs `fn` with `text` as a NUL-terminated C string in core memory. */
function withCString(text: string, fn: (pointer: bigint) => void): void {
  if (!core) return;
  const pointer = copyIntoCore(new TextEncoder().encode(text));
  if (pointer === 0) return;
  try {
    fn(BigInt(pointer));
  } finally {
    core._free(pointer);
  }
}

/** SD-card file name for a host file: path separators and control
 * characters are not allowed in a single component. */
function sdName(name: string): string {
  const cleaned = name.replace(/[\/\\:*?"<>|\u0000-\u001f]/g, "_");
  return cleaned.length > 0 ? cleaned : "program.nro";
}

async function loadSharedFont(): Promise<void> {
  if (!core) return;
  try {
    const response = await fetch(SHARED_FONT_URL);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    const pointer = copyIntoCore(bytes); // never freed: the core keeps using it
    if (pointer !== 0) core._emulator_set_shared_font_ffi(BigInt(pointer), bytes.byteLength);
  } catch (e) {
    log("warn", `no shared font (${SHARED_FONT_URL}): ${e instanceof Error ? e.message : String(e)}`);
  }
}

/* Largest file copied onto the SD card (it lives in core memory). */
const SD_MAX_FILE_BYTES = 64 * 1024 * 1024;

/** Writes `bytes` to the core's SD card at `path`. */
function writeSdFile(path: string, bytes: Uint8Array): boolean {
  if (!core || bytes.byteLength > SD_MAX_FILE_BYTES) return false;
  const sdCore = core;
  const data = copyIntoCore(bytes);
  if (data === 0) return false;
  let ok = false;
  withCString(path, (pathPointer) => {
    ok = sdCore._emulator_sd_write_file_ffi(pathPointer, BigInt(data), BigInt(bytes.byteLength)) === CoreResult.Ok;
  });
  sdCore._free(data);
  if (!ok) log("warn", `SD card: no room for ${path}`);
  return ok;
}

/** Adds a file of the player's, if game saves keep their room beside it. */
function addSdFile(path: string, bytes: Uint8Array): boolean {
  let room = false;
  if (core) {
    const sdCore = core;
    withCString(path, (at) => { room = sdCore._emulator_sd_has_room_ffi(at, bytes.byteLength) === 1; });
  }
  if (!room) log("warn", `SD card: no room for ${path} (some space is kept for game saves)`);
  return room && writeSdFile(path, bytes);
}

async function addToSdCard(files: readonly File[]): Promise<CPUToMainMessage> {
  const added: string[] = [];
  const failed: string[] = [];
  for (const file of files) {
    const name = sdName(file.name);
    const path = name.toLowerCase().endsWith(".nro") ? `/switch/${name}` : `/${name}`;
    let ok = false;
    try {
      const bytes = new Uint8Array(fileReader.readAsArrayBuffer(file));
      ok = addSdFile(path, bytes);
      if (ok && !(await persistSdFile(path, bytes))) log("warn", `SD card: ${path} will not survive a reload (no OPFS)`);
    } catch (e) {
      log("warn", `SD card: ${file.name}: ${e instanceof Error ? e.message : String(e)}`);
    }
    (ok ? added : failed).push(ok ? path : file.name);
  }
  return { type: "sd-files-added", added, failed };
}

/* ------------------------------------------------------------------ */
/* System files (§1.6): the user's own dumps of system archives.       */
/* ------------------------------------------------------------------ */

const SYSTEM_DATA_DIR = "/systemdata";
const SYSTEM_KIND_NCA = 1;
const SYSTEM_KIND_ROMFS = 2;
const SYSTEM_KIND_ENCRYPTED = 3;

/* How much of each file identification reads: an NCA's header is 0xC00
 * bytes, a RomFS's 0x50 (a firmware folder is scanned without reading
 * every file). */
const SYSTEM_HEAD_BYTES = 0x10000;

/** What one file is: [System_Data_Kind, data id in hex (data NCAs)]. */
function identifySystemFile(file: File): [number, string] {
  if (!core || !coreMemory) return [0, ""];
  const head = new Uint8Array(fileReader.readAsArrayBuffer(file.slice(0, SYSTEM_HEAD_BYTES)));
  const data = copyIntoCore(head);
  const out = core._malloc(8);
  if (data === 0 || out === 0) return [0, ""];
  try {
    const kind = core._emulator_identify_system_data_ffi(BigInt(data), BigInt(head.byteLength), file.size, BigInt(out));
    const id = new DataView(coreMemory.buffer).getBigUint64(out, true).toString(16).padStart(16, "0");
    return [kind, id];
  } finally {
    core._free(data);
    core._free(out);
  }
}

/** Stores one archive where fsp-srv looks for it first:
 * /systemdata/<id>.nca or .romfs (a new copy retires the other form). */
async function storeSystemFile(file: File, id: string, nca: boolean): Promise<string | null> {
  const bytes = new Uint8Array(fileReader.readAsArrayBuffer(file));
  const path = `${SYSTEM_DATA_DIR}/${id}.${nca ? "nca" : "romfs"}`;
  const other = `${SYSTEM_DATA_DIR}/${id}.${nca ? "romfs" : "nca"}`;
  if (!addSdFile(path, bytes)) return `could not store ${file.name} (too large or out of space)`;
  if (readSdManifest()?.has(other)) {
    withCString(other, (p) => { core?._emulator_sd_write_file_ffi(p, 0n, 0n); }); /* empty: the core skips it */
    await removeSdFile(other);
  }
  if (!(await persistSdFile(path, bytes))) log("warn", `system file ${path} will not survive a reload (no OPFS)`);
  return null;
}

/** "System files": single dumps, or a whole decrypted firmware folder of
 * which only the archives games need (SYSTEM_FILES) are kept. */
async function addSystemFiles(files: readonly File[], chosenId: string | null): Promise<CPUToMainMessage> {
  const added: string[] = [];
  const errors: string[] = [];
  let skipped = 0;
  let encrypted = 0;
  const single = files.length === 1;
  const wanted = new Set(SYSTEM_FILES.map((f) => f.id));
  for (const file of files) {
    try {
      const [kind, id] = identifySystemFile(file);
      if (kind === SYSTEM_KIND_ENCRYPTED) {
        encrypted++;
      } else if (kind === SYSTEM_KIND_NCA && wanted.has(id)) {
        const error = await storeSystemFile(file, id, true);
        if (error) errors.push(error);
        else if (!added.includes(id)) added.push(id);
      } else if (kind === SYSTEM_KIND_ROMFS && single && chosenId) {
        const error = await storeSystemFile(file, chosenId, false);
        if (error) errors.push(error);
        else added.push(chosenId);
      } else {
        if (single) {
          errors.push(kind === SYSTEM_KIND_NCA
            ? `${file.name} is system data ${id}, which no game here needs yet`
            : `${file.name} is not a decrypted system data NCA or a RomFS image`);
        }
        skipped++;
      }
    } catch (e) {
      errors.push(`could not read ${file.name}: ${e instanceof Error ? e.message : String(e)}`);
    }
  }
  if (encrypted > 0) {
    errors.push(single ? `${files[0]?.name ?? "the file"} is still encrypted: decrypt it with your own tools first, like your games`
                       : `${encrypted} file(s) are still encrypted (decrypt the firmware with your own tools first)`);
  }
  return { type: "system-file-added", outcome: { added, skipped: skipped + encrypted, errors } };
}

function listSystemFiles(): CPUToMainMessage {
  const ids = new Set<string>();
  for (const path of readSdManifest()?.keys() ?? []) {
    const m = /^\/systemdata\/([0-9a-f]{16})\.(nca|romfs)$/.exec(path);
    if (m?.[1]) ids.add(m[1]);
  }
  return { type: "system-files-listed", ids: [...ids] };
}

/* ------------------------------------------------------------------ */
/* Guest writes -> OPFS (§15): every SD_MIRROR_MS, if any filesystem    */
/* changed, diff the SD manifest and store / remove what changed.      */
/* ------------------------------------------------------------------ */

const SD_MIRROR_MS = 3000;

/* ------------------------------------------------------------------ */
/* amiibo application areas (workers/amiibo-store.ts): each area a game */
/* writes to a figure is stored, and comes back with the figure's tap.  */
/* ------------------------------------------------------------------ */
const AMIIBO_AREA_POLL_MS = 1000;
let amiiboAreaBuffer = 0;
let amiiboAreaSeq = 0;
let amiiboAreaSaving = false;

async function saveAmiiboArea(): Promise<void> {
  const c = core, memory = coreMemory;
  if (!c || !memory || amiiboAreaSaving) return;
  if (amiiboAreaBuffer === 0) amiiboAreaBuffer = c._malloc(AMIIBO_AREA_RECORD_BYTES);
  if (amiiboAreaBuffer === 0) return;
  const seq = c._emulator_amiibo_area_ffi(BigInt(amiiboAreaBuffer));
  if (seq === 0 || seq === amiiboAreaSeq) return;
  const record = new Uint8Array(memory.buffer, amiiboAreaBuffer, AMIIBO_AREA_RECORD_BYTES).slice();
  amiiboAreaSaving = true;
  try {
    if (await storeAmiiboArea(record)) {
      amiiboAreaSeq = seq;
      log("info", "amiibo: the figure's game data is stored for next time");
    } else log("warn", "amiibo: no browser storage - the figure's game data will not survive a reload");
  } catch (e) {
    log("warn", `amiibo: could not store the figure's game data: ${e instanceof Error ? e.message : String(e)}`);
  } finally {
    amiiboAreaSaving = false;
  }
}

/** How often a running game's guest RAM use goes to the page
 * (src/memory-guard.ts remembers each game's most, to warn next time). */
const MEMORY_REPORT_MS = 30_000;

/* ------------------------------------------------------------------ */
/* The JIT's hot list across sessions (workers/jit-hot-store.ts): read  */
/* when a game loads, written back while it runs once it has grown.     */
/* ------------------------------------------------------------------ */
const JIT_HOT_SAVE_MS = 30_000;
let jitHotName: string | null = null;
let jitHotSaved = 0;
let jitHotSaving = false;
let jitHotBuffer = 0;

/** A core buffer for JIT_HOT_MAX_OFFSETS u32 offsets (kept), or 0. */
function jitHotScratch(c: SwitchCoreExports): number {
  if (jitHotBuffer === 0) jitHotBuffer = c._malloc(JIT_HOT_MAX_OFFSETS * Uint32Array.BYTES_PER_ELEMENT);
  return jitHotBuffer;
}

async function attachJitHotList(c: SwitchCoreExports, memory: WebAssembly.Memory, titleId: string): Promise<void> {
  const name = hotListName(titleId, c._emulator_jit_hot_key_ffi());
  jitHotName = name;
  jitHotSaved = 0;
  if (!name) return;
  const offsets = await readHotList(name);
  if (jitHotName !== name || offsets.length === 0) return; /* another game since, or nothing stored */
  const at = jitHotScratch(c);
  if (at === 0) return;
  new Uint32Array(memory.buffer, at, offsets.length).set(offsets);
  const added = c._emulator_jit_hot_import_ffi(BigInt(at), offsets.length);
  jitHotSaved = offsets.length;
  log("info", `JIT: ${added} of ${offsets.length} region(s) hot in earlier sessions compile on first sight`);
}

async function saveJitHotList(): Promise<void> {
  const c = core, memory = coreMemory, name = jitHotName;
  if (!c || !memory || !name || jitHotSaving) return;
  const at = jitHotScratch(c);
  if (at === 0) return;
  const count = c._emulator_jit_hot_export_ffi(BigInt(at), JIT_HOT_MAX_OFFSETS);
  if (count <= jitHotSaved) return;
  const offsets = new Uint32Array(memory.buffer, at, count).slice();
  jitHotSaving = true;
  try {
    if (await writeHotList(name, offsets)) jitHotSaved = count;
  } finally {
    jitHotSaving = false;
  }
}

function reportMemoryUse(): void {
  if (!core || !running || !loadedTitleId) return;
  self.postMessage({ type: "memory-use", titleId: loadedTitleId,
                     guestRamBytes: Number(core._emulator_guest_ram_used_ffi()) } satisfies CPUToMainMessage);
}
let mirrorGeneration = -1;
let mirrorManifest: ReadonlyMap<string, string> = new Map();
let mirroring = false;

function readSdManifest(): ReadonlyMap<string, string> | null {
  if (!core) return null;
  const need = core._emulator_sd_manifest_ffi(0n, 0);
  const buffer = core._malloc(need + 1);
  if (buffer === 0) return null;
  try {
    const written = core._emulator_sd_manifest_ffi(BigInt(buffer), need + 1);
    if (!coreMemory || written > need + 1) return null;
    const text = new TextDecoder().decode(new Uint8Array(coreMemory.buffer, buffer, written).slice());
    return parseManifest(text);
  } finally {
    core._free(buffer);
  }
}

function readSdFile(path: string): Uint8Array | null {
  if (!core || !coreMemory) return null;
  const sdCore = core;
  let bytes: Uint8Array | null = null;
  withCString(path, (pathPointer) => {
    const size = sdCore._emulator_sd_read_file_ffi(pathPointer, 0n, 0);
    if (size < 0 || size > SD_MAX_FILE_BYTES) return;
    const buffer = sdCore._malloc(size || 1);
    if (buffer === 0 || !coreMemory) return;
    const read = sdCore._emulator_sd_read_file_ffi(pathPointer, BigInt(buffer), size);
    if (read === size) bytes = new Uint8Array(coreMemory.buffer, buffer, size).slice();
    sdCore._free(buffer);
  });
  return bytes;
}

/** A save state brought back the SD card of its moment (refreshSaves). */
let sdRolledBack = false;
let savesRolledBack = false; /* ... and every game's saves (or they were never read from storage) */

/** Records the current SD contents as already stored (after a restore). */
function baselineSdMirror(): void {
  if (!core) return;
  mirrorManifest = readSdManifest() ?? new Map();
  mirrorGeneration = core._emulator_sd_generation_ffi();
}

/** Stores what changed on the SD card since the last time; a call while
 * that is going on waits for it (it may miss the newest change: flushSd). */
let mirrorWork: Promise<boolean> = Promise.resolve(true);
function mirrorSdChanges(): Promise<boolean> {
  if (!mirroring) mirrorWork = storeSdChanges();
  return mirrorWork;
}

/** Stores every change of the SD card up to now; false: storage did not take it. */
async function flushSd(): Promise<boolean> {
  await mirrorSdChanges();
  return mirrorSdChanges();
}

async function storeSdChanges(): Promise<boolean> {
  if (!core || mirrorGeneration < 0) return true;
  const generation = core._emulator_sd_generation_ffi();
  if (generation === mirrorGeneration) return true;
  mirroring = true;
  try {
    const after = readSdManifest();
    if (!after) return false;
    const diff = diffManifests(mirrorManifest, after);
    /* Saves persist when the game commits them (mirrorCommittedSaves),
     * whole; the live save trees are not mirrored file by file. */
    const changed = diff.changed.filter((path) => !path.startsWith(SAVE_PATH_PREFIX));
    const removed = diff.removed.filter((path) => !path.startsWith(SAVE_PATH_PREFIX));
    for (const path of changed) {
      const bytes = readSdFile(path);
      if (bytes) await persistSdFile(path, bytes);
    }
    for (const path of removed) await removeSdFile(path);
    mirrorManifest = after;
    mirrorGeneration = generation;
    return true;
  } catch (e) {
    log("warn", `SD card: could not store guest changes: ${e instanceof Error ? e.message : String(e)}`);
    return false;
  } finally {
    mirroring = false;
  }
}

/* ------------------------------------------------------------------ */
/* Committed saves -> OPFS (§15, save-store.ts): whenever the game      */
/* commits a save, its whole archive is stored, atomically.            */
/* ------------------------------------------------------------------ */

const SAVE_PATH_PREFIX = "save:";
const COMMIT_PATH_PREFIX = "commit:/";
const SAVE_COMMIT_POLL_MS = 250;
let savedCommits = -1;
let savedArchives: ReadonlyMap<string, string> = new Map();
let savingCommits = false;

function readCommittedManifest(): ReadonlyMap<string, string> | null {
  if (!core || !coreMemory) return null;
  const need = core._emulator_save_committed_manifest_ffi(0n, 0);
  const buffer = core._malloc(need + 1);
  if (buffer === 0) return null;
  try {
    const written = core._emulator_save_committed_manifest_ffi(BigInt(buffer), need + 1);
    if (written > need + 1) return null;
    return parseManifest(new TextDecoder().decode(new Uint8Array(coreMemory.buffer, buffer, written).slice()));
  } finally {
    core._free(buffer);
  }
}

/** Records what the core holds as already stored (after a restore), but for the commits at the paths `pending`. */
function baselineCommittedSaves(pending: ReadonlySet<string> = new Set()): void {
  if (!core) return;
  savedArchives = new Map([...(readCommittedManifest() ?? new Map<string, string>())].filter(([path]) => !pending.has(path)));
  savedCommits = core._emulator_save_commits_ffi() - (pending.size > 0 ? 1 : 0); /* one behind: stored at the next look */
}

/** Records save `name` alone as stored, or not: the running game may have
 * committed another one meanwhile, which still has to be stored. */
function markSaveStored(name: string, stored: boolean): void {
  const path = COMMIT_PATH_PREFIX + name;
  const key = stored ? readCommittedManifest()?.get(path) : undefined;
  const others = [...savedArchives].filter(([other]) => other !== path);
  savedArchives = new Map(key === undefined ? others : [...others, [path, key]]);
}

/** Stores what the game committed since the last time. A call while that
 * is going on waits for it (it may miss the newest commit: flushSaves). */
let savingWork: Promise<void> = Promise.resolve();
function mirrorCommittedSaves(): Promise<void> {
  if (!savingCommits) savingWork = storeCommittedSaves();
  return savingWork;
}

/** Stores every commit made up to now; false: storage does not take them
 * (or the game commits faster than it does). */
const FLUSH_PASSES = 4;
async function flushSaves(): Promise<boolean> {
  for (let pass = 0; pass < FLUSH_PASSES; pass++) {
    await mirrorCommittedSaves();
    if (core?._emulator_save_commits_ffi() === savedCommits) return true;
  }
  return false;
}

/** The paths of the commits storage has not got: newer than what it has. */
function pendingCommits(): ReadonlySet<string> {
  if (core?._emulator_save_commits_ffi() === savedCommits) return new Set();
  return new Set([...(readCommittedManifest() ?? [])].filter(([path, key]) => savedArchives.get(path) !== key).map(([path]) => path));
}

async function storeCommittedSaves(): Promise<void> {
  if (!core || savedCommits < 0) return;
  const commits = core._emulator_save_commits_ffi();
  if (commits === savedCommits) return;
  savingCommits = true;
  try {
    const after = readCommittedManifest();
    if (!after) return;
    let stored = 0;
    for (const [path, key] of after) {
      if (savedArchives.get(path) === key || !path.startsWith(COMMIT_PATH_PREFIX)) continue;
      const bytes = readSdFile(path);
      const name = path.slice(COMMIT_PATH_PREFIX.length);
      if (bytes && !(await storeSaveArchive(name, bytes))) log("warn", "saves: no browser storage - progress will not survive a reload");
      else if (bytes) stored++;
    }
    /* One line per commit the game makes: what reached browser storage (an unchanged save is not rewritten). */
    log("info", `saves: the game committed (${commits - savedCommits} commit(s)); ${stored} save(s) changed and stored`);
    /* A save the core renamed (a title taking over an unkeyed save). */
    for (const path of savedArchives.keys()) {
      if (path.startsWith(COMMIT_PATH_PREFIX) && !after.has(path)) await removeSaveArchive(path.slice(COMMIT_PATH_PREFIX.length));
    }
    savedArchives = after;
    savedCommits = commits;
  } catch (e) {
    log("warn", `saves: could not store a commit: ${e instanceof Error ? e.message : String(e)}`);
  } finally {
    savingCommits = false;
  }
}

/** Loads one archive into the core's save `name`; on failure the core's stays as it is. */
function restoreSaveArchive(name: string, bytes: Uint8Array): number {
  if (!core || !coreMemory) return CoreResult.InvalidArgument;
  const saveCore = core;
  let code: number = CoreResult.OutOfMemory;
  withCString(name, (namePointer) => {
    const buffer = saveCore._malloc(bytes.byteLength || 1);
    if (buffer === 0 || !coreMemory) return;
    new Uint8Array(coreMemory.buffer, buffer, bytes.byteLength).set(bytes);
    code = saveCore._emulator_save_restore_archive_ffi(namePointer, BigInt(buffer), bytes.byteLength);
    saveCore._free(buffer);
  });
  return code;
}

/** The stored saves into the core, but for those whose last commit storage
 * has not got (`pending`, their paths); with `alone`, the core's others are
 * emptied first. Returns why, for each stored save the core has not got. */
async function restoreSaves(pending: ReadonlySet<string> = new Set(), alone = false): Promise<ReadonlyMap<string, string>> {
  const { archives, unreadable } = await loadSaveArchives();
  if (alone) dropSavesNotIn(new Set([...archives.keys(), ...unreadable]), pending);
  const missing = new Map([...unreadable].map((name) => [name, "the game's save is in this browser's storage, but could not be read. Reload the page, then try again"]));
  let restored = 0;
  let kept = 0;
  for (const [name, bytes] of archives) {
    if (pending.has(COMMIT_PATH_PREFIX + name)) {
      kept++;
      continue;
    }
    const code = restoreSaveArchive(name, bytes);
    if (code === CoreResult.Ok) restored++;
    else if (code === CoreResult.OutOfMemory && !sameBytes(readSdFile(COMMIT_PATH_PREFIX + name), bytes)) {
      missing.set(name, "there is no room for the game's save beside what is on the SD card. Remove files from the SD card (Settings, Advanced), then start the game again");
    }
  }
  if (restored > 0) log("info", `saves: restored ${restored} game save(s) from browser storage`);
  const failed = archives.size - restored - kept + unreadable.size;
  if (failed > 0) log("warn", `saves: ${failed} stored save(s) could not be loaded`);
  if (kept > 0) log("warn", `saves: ${kept} save(s) kept as this session has them: storage has not got the last commit`);
  return missing;
}

function sameBytes(a: Uint8Array | null, b: Uint8Array): boolean {
  return a !== null && a.byteLength === b.byteLength && a.every((byte, i) => byte === b[i]);
}

/** Before a game starts, with none loaded: the saves as browser storage has
 * them. The core's can be older - a save state brings back every game's
 * saves of its moment, not only its own game's, and another tab may have
 * played since this page opened - and the first save the game makes would
 * replace the newer one in storage. Returns why, for each the core has not
 * got; throws if its saves are old and storage cannot be read. */
async function refreshSaves(): Promise<ReadonlyMap<string, string>> {
  if (!core) return new Map();
  const saveCore = core;
  await flushSd();
  await flushSaves();
  const sdStored = saveCore._emulator_sd_generation_ffi() === mirrorGeneration;
  const pending = pendingCommits(); /* storage is full, say */
  const commits = savedCommits;
  savedCommits = -1; /* no mirror pass until all of it is as storage has it */
  if (sdRolledBack && sdStored) {
    /* The state's SD card goes first: what is no longer in storage would take the saves' room. */
    mirrorGeneration = -1;
    try {
      saveCore._emulator_sd_clear_ffi();
      const restored = await restoreSdFiles(writeSdFile);
      sdRolledBack = false;
      if (restored > 0) log("info", `SD card: restored ${restored} file(s) from browser storage`);
    } catch (e) {
      log("warn", `SD card: could not restore stored files: ${errorText(e)}`);
    }
    baselineSdMirror();
  }
  try {
    const missing = await restoreSaves(pending, savesRolledBack && (await canStoreSaves()));
    savesRolledBack = false;
    baselineCommittedSaves(pending);
    return missing;
  } catch (e) {
    savedCommits = commits;
    if (savesRolledBack && (await canStoreSaves())) throw new Error(`the stored saves could not be read (${errorText(e)}); try again`);
    log("warn", `saves: could not read them again from browser storage: ${errorText(e)}`);
    return new Map();
  }
}

/** Empties the saves of the save state's moment that were deleted since. */
function dropSavesNotIn(stored: ReadonlySet<string>, pending: ReadonlySet<string>): void {
  const gone = [...(readCommittedManifest()?.keys() ?? [])]
    .filter((path) => path.startsWith(COMMIT_PATH_PREFIX) && !pending.has(path))
    .map((path) => path.slice(COMMIT_PATH_PREFIX.length))
    .filter((name) => isSaveName(name) && !stored.has(name))
    .filter((name) => restoreSaveArchive(name, writeSaveArchive(new Map())) === CoreResult.Ok).length;
  if (gone > 0) log("info", `saves: ${gone} save(s) of the save state's time are not in browser storage any more: left out`);
}

async function exportSaves(): Promise<CPUToMainMessage> {
  await flushSaves(); /* the latest commit first */
  const { archives } = await loadSaveArchives();
  const files = new Map<string, Uint8Array>();
  for (const [name, bytes] of archives) files.set(tarNameOfSave(name), bytes);
  const tar = writeTar(files);
  return { type: "saves-exported", tar: tar.buffer as ArrayBuffer, count: archives.size };
}

async function importSaves(tarBytes: ArrayBuffer): Promise<CPUToMainMessage> {
  await flushSaves();
  let imported = 0;
  let rejected = 0;
  for (const [entry, bytes] of readTar(new Uint8Array(tarBytes))) {
    const name = saveNameOfTar(entry);
    if (!name) continue;
    /* Into the core first: it validates the archive; only good ones are stored. */
    if (await replaceSave(name, bytes)) imported++;
    else rejected++;
  }
  log("info", `saves: imported ${imported}${rejected ? `, ${rejected} rejected (damaged, or in use by the running game)` : ""}`);
  return { type: "saves-imported", imported, rejected };
}

/** Save `name` becomes `bytes`, in the core and then in storage. */
async function replaceSave(name: string, bytes: Uint8Array): Promise<boolean> {
  if (pendingCommits().has(COMMIT_PATH_PREFIX + name)) return false; /* what is edited is older than the core's */
  const before = readSdFile(COMMIT_PATH_PREFIX + name) ?? writeSaveArchive(new Map());
  if (restoreSaveArchive(name, bytes) !== CoreResult.Ok) return false;
  markSaveStored(name, true); /* before the await: a mirror pass meanwhile need not store it too */
  if (await storeSaveArchive(name, bytes).catch(() => false)) return true;
  if (restoreSaveArchive(name, before) === CoreResult.Ok) markSaveStored(name, true);
  return false;
}

/* The save browser: list, replace, delete (src/ui/SavesPanel.tsx). */
async function listSaves(): Promise<CPUToMainMessage> {
  await flushSaves(); /* the latest commit first */
  const { archives, unreadable } = await loadSaveArchives().catch((e: unknown) => {
    log("warn", `saves: could not read browser storage: ${errorText(e)}`);
    return { archives: new Map<string, Uint8Array>(), unreadable: new Set<string>() };
  });
  if (unreadable.size > 0) log("warn", `saves: ${unreadable.size} stored save(s) could not be read`);
  const saves = [...archives].map(([name, bytes]) => ({ name, archive: bytes.slice().buffer as ArrayBuffer }));
  return { type: "saves-listed", saves };
}

/** Replaces save `name` with `archive`: into the core first (which
 * validates it, and refuses while the running game has a file of the
 * save open), then into storage. */
async function putSave(name: string, archive: ArrayBuffer): Promise<CPUToMainMessage> {
  await flushSaves();
  const ok = isSaveName(name) && (await replaceSave(name, new Uint8Array(archive)));
  log(ok ? "info" : "warn", ok ? `saves: ${name.slice(0, 24)}… updated` : "saves: could not update a save (in use by the running game?)");
  return { type: "save-put", name, ok };
}

/** Deletes save `name`: the running session sees it empty, and it is no
 * longer stored, so it is gone after a reload. */
async function deleteSave(name: string): Promise<CPUToMainMessage> {
  await flushSaves();
  const ok = isSaveName(name) && restoreSaveArchive(name, writeSaveArchive(new Map())) === CoreResult.Ok;
  if (ok) {
    /* Marked first: a mirror running during the await would otherwise
     * see the emptied save as a new commit and store it back. */
    markSaveStored(name, true);
    await removeSaveArchive(name);
  }
  return { type: "save-deleted", name, ok };
}

/* ------------------------------------------------------------------ */
/* Save states (workers/savestate.ts): the machine frozen between       */
/* slices, its ranges copied synchronously.                             */
/* ------------------------------------------------------------------ */

let stateBusy = false;
/** Automatic states' ids start with this (their info says auto too). */
const AUTO_STATE_PREFIX = "auto-";

const RENDER_STAT_NAMES = [
  "draws", "skippedDraws", "shaderFaults", "unknownShaderOps", "textureMisses",
  "gpuDraws", "untranslatedGpuDraws", "translatedShaders", "textureUploads", "presents",
] as const;
const DISTINCT_PROBLEMS_MAX_BYTES = 256 * 1024;
const TIMER_HZ = 19_200_000;

function compatReport(): CPUToMainMessage {
  if (!core || !coreMemory) {
    return { type: "compat-report", report: { titleId: null, backend: "", slices: 0, virtualSeconds: 0, wallSeconds: 0, problems: "", render: {} } };
  }
  const buffer = coreMemory.buffer;
  const problems = readCString(buffer, Number(core._emulator_distinct_problems_ffi()), DISTINCT_PROBLEMS_MAX_BYTES);
  const stats = new BigUint64Array(buffer, Number(core._emulator_render_stats_ffi()), RENDER_STAT_NAMES.length);
  const render = Object.fromEntries(RENDER_STAT_NAMES.map((name, i) => [name, Number(stats[i] ?? 0n)]));
  return {
    type: "compat-report",
    report: {
      titleId: loadedTitleId,
      backend: CPU_BACKEND_DISPLAY_NAMES[core._cpu_backend_id_ffi() as CpuBackendId] ?? "unknown",
      slices: perf.slices,
      virtualSeconds: Number(core._emulator_virtual_ticks_ffi()) / TIMER_HZ,
      wallSeconds: perf.startedMs ? (performance.now() - perf.startedMs) / 1000 : 0,
      problems,
      render,
    },
  };
}

/** The running core's coreBuildKey, read once it has loaded (its module
 * comes from the HTTP cache again); 0 while or if that is not known. */
let buildKey: Promise<number> = Promise.resolve(0);
async function readBuildKey(): Promise<number> {
  try {
    const response = await fetch(new URL(CORE_WASM_URL, self.location.origin).href, { cache: "force-cache" });
    return response.ok ? coreBuildKey(new Uint8Array(await response.arrayBuffer())) : 0;
  } catch {
    return 0; /* offline and not cached: states are checked by their layout alone */
  }
}

function corePlan(address: number, key: number): ReturnType<typeof parsePlan> | null {
  if (!coreMemory || address === 0) return null;
  return parsePlan(withBuildKey(new Uint8Array(coreMemory.buffer, address, PLAN_BYTES).slice(), key));
}

function coreErrorMessage(): string {
  if (!core || !coreMemory) return "the core is not running";
  return readCString(coreMemory.buffer, Number(core._emulator_last_error_message_ffi()), CORE_ERROR_MESSAGE_MAX_BYTES);
}

/** `auto`: a state taken by itself (src/autostate.ts) - only of a running
 * game (never of a crash), and it replaces the game's previous one. */
async function saveState(auto: boolean): Promise<CPUToMainMessage> {
  const titleId = loadedTitleId;
  if (!core || !coreMemory || !titleId) return { type: "state-saved", info: null, error: "no game is running" };
  if (stateBusy) return { type: "state-saved", info: null, error: "another save state is in progress" };
  if (auto && !running) return { type: "state-saved", info: null, error: "the game is not running" };
  stateBusy = true;
  const createdAt = Date.now();
  const id = `${auto ? AUTO_STATE_PREFIX : ""}${newStateId(titleId, createdAt)}`;
  let file: FileSystemSyncAccessHandle | null = null;
  try {
    file = await createStateFile(id); /* before freezing: opening is asynchronous */
    const key = await buildKey;
    const started = performance.now();
    await writebackGpuSurfaces(core, coreMemory);
    if (loadedTitleId !== titleId) throw new Error("another game was started");
    const plan = corePlan(core._emulator_savestate_begin_save_ffi(), key);
    if (!plan) throw new Error(coreErrorMessage());
    let bytes = 0;
    try {
      bytes = writeState(file, coreMemory.buffer, plan, chunkCodec(core, coreMemory));
    } finally {
      core._emulator_savestate_end_save_ffi();
      core._emulator_pacing_resync_ffi(); /* the frozen moment does not count */
    }
    file.close();
    file = null;
    const info = stateInfo(id, titleId, plan, bytes, createdAt, auto);
    await writeStateInfo(info);
    if (auto) {
      /* The new one is stored: the older automatic states of this game go. */
      for (const old of await listStates()) if (old.auto && old.titleId === titleId && old.id !== id) await deleteState(old.id);
    }
    log("info", `save state: ${(bytes / 2 ** 20).toFixed(0)} MiB in ${((performance.now() - started) / 1000).toFixed(1)} s`);
    return { type: "state-saved", info, error: "" };
  } catch (e) {
    file?.close();
    await deleteState(id);
    const error = e instanceof Error ? e.message : String(e);
    log("warn", `save state failed: ${error}`);
    return { type: "state-saved", info: null, error };
  } finally {
    stateBusy = false;
    if (running && !paused) scheduleBurst(); /* bursts stood still for the readback */
  }
}

/* Save states in GPU mode: render targets only the GPU holds (guest memory
 * never sees GPU drawing) are read back and written into guest memory
 * first, or a state brings back stale texels - Animal Crossing's island
 * came back speckled. Main relays the request to the GPU worker, which
 * answers once its stream has caught up; a surface it cannot read keeps
 * what guest memory holds. */
let gpuRingHeader = 0;
let readbackResolve: ((pixels: readonly (ArrayBuffer | null)[]) => void) | null = null;
/* core/gpu/raster3d.h RASTER_GPU_SURFACES: the whole table (2048 left out
 * Super Mario Odyssey's environment probes, and a state loaded in a fresh
 * page drew a black world). */
const WRITEBACK_MAX_SURFACES = 16384;
const WRITEBACK_ENTRY_WORDS = 4;     /* Raster3d_Writeback: id, width, height, bytes per pixel */
const READBACK_TIMEOUT_MS = 30000;
async function writebackGpuSurfaces(c: SwitchCoreExports, memory: WebAssembly.Memory): Promise<void> {
  const listAt = c._malloc(WRITEBACK_MAX_SURFACES * WRITEBACK_ENTRY_WORDS * 4);
  if (listAt === 0) return;
  const count = c._emulator_gpu_writeback_list_ffi(BigInt(listAt), WRITEBACK_MAX_SURFACES);
  const words = new Uint32Array(memory.buffer, listAt, count * WRITEBACK_ENTRY_WORDS).slice();
  c._free(listAt);
  if (count === 0 || gpuRingHeader === 0) return;
  const surfaces = Array.from({ length: count }, (_, i) => ({
    id: words[i * WRITEBACK_ENTRY_WORDS] ?? 0,
    width: words[i * WRITEBACK_ENTRY_WORDS + 1] ?? 0,
    height: words[i * WRITEBACK_ENTRY_WORDS + 2] ?? 0,
    bytesPerPixel: words[i * WRITEBACK_ENTRY_WORDS + 3] ?? 0,
  }));
  const after = Number(Atomics.load(new BigInt64Array(memory.buffer, gpuRingHeader, 6), OFF_WRITE / 8));
  const started = performance.now();
  const pixels = await new Promise<readonly (ArrayBuffer | null)[]>((resolve) => {
    const timer = setTimeout(() => { readbackResolve = null; resolve([]); }, READBACK_TIMEOUT_MS);
    readbackResolve = (p) => { clearTimeout(timer); resolve(p); };
    const request: CPUToMainMessage = { type: "gpu-readback-request", after, surfaces };
    self.postMessage(request);
  });
  let written = 0, bytes = 0;
  /* The largest target may be 64 MiB: with no room for it, the smaller ones still go. */
  const sizes = [...new Set(pixels.map((p) => p?.byteLength ?? 0))].filter((n) => n > 0).sort((a, b) => b - a);
  let scratch = 0, room = 0;
  for (const size of sizes) {
    scratch = c._malloc(size);
    if (scratch !== 0) { room = size; break; }
    log("warn", `save state: no memory to write back a ${(size / 2 ** 20).toFixed(1)} MiB GPU surface`);
  }
  if (scratch !== 0) {
    pixels.forEach((p, i) => {
      const s = surfaces[i];
      if (!p || !s || p.byteLength > room) return;
      new Uint8Array(memory.buffer, scratch, p.byteLength).set(new Uint8Array(p));
      if (c._emulator_gpu_writeback_ffi(s.id, BigInt(scratch), p.byteLength) === CoreResult.Ok) {
        written++;
        bytes += p.byteLength;
      }
    });
    c._free(scratch);
  }
  log("info", `save state: ${written} of ${count} GPU surface(s) written back (${(bytes / 2 ** 20).toFixed(1)} MiB) in ` +
              `${((performance.now() - started) / 1000).toFixed(1)} s`);
}

/* amiibo-tap: the dump, its nickname (amiiboNickname) and the figure's
 * stored application area (amiibo-store) through a short-lived copy in
 * core memory (the core keeps only the UID, figure id, nickname, area). */
async function tapAmiibo(name: string, dump: ArrayBuffer): Promise<void> {
  const key = uidKeyOfDump(new Uint8Array(dump));
  const area = key ? await loadAmiiboArea(key).catch(() => null) : null;
  const c = core, memory = coreMemory;
  if (!c || !memory) {
    log("warn", `amiibo ${name}: no game running`);
    return;
  }
  const nickname = new TextEncoder().encode(amiiboNickname(name));
  const nameAt = dump.byteLength, areaAt = nameAt + nickname.byteLength + 1;
  const total = areaAt + (area ? area.byteLength : 0);
  const at = c._malloc(total);
  if (at === 0) return;
  const bytes = new Uint8Array(memory.buffer, at, total);
  bytes.set(new Uint8Array(dump));
  bytes.set(nickname, nameAt);
  bytes[nameAt + nickname.byteLength] = 0; /* NUL-terminated for the core */
  if (area) bytes.set(area, areaAt);
  const ok = c._emulator_amiibo_tap_ffi(BigInt(at), BigInt(dump.byteLength), BigInt(at + nameAt),
                                        area ? BigInt(at + areaAt) : 0n) === 1;
  c._free(at);
  log(ok ? "info" : "warn", ok ? `amiibo ${name} on the reader` : `amiibo ${name}: not a tag dump (${dump.byteLength} bytes)`);
}

/* Save-state chunks through the core's LZ4 (savestate.ts ChunkCodec): the
 * packed side goes through one scratch area in core memory, allocated on
 * first use and kept for the session. Without it chunks are stored as is. */
let chunkScratch = 0;
const RAW_CHUNKS: ChunkCodec = { compress: () => null, decompress: () => false };
function chunkCodec(c: SwitchCoreExports, memory: WebAssembly.Memory): ChunkCodec {
  const bound = c._emulator_lz4_bound_ffi(CHUNK_BYTES);
  if (chunkScratch === 0) chunkScratch = c._malloc(bound);
  if (chunkScratch === 0) return RAW_CHUNKS;
  const scratch = chunkScratch;
  return {
    compress(address, length) {
      const n = c._emulator_lz4_compress_ffi(BigInt(address), length, BigInt(scratch), bound);
      return n > 0 ? new Uint8Array(memory.buffer, scratch, n).slice() : null;
    },
    decompress(packed, address, length) {
      if (packed.byteLength > bound) return false;
      new Uint8Array(memory.buffer, scratch, packed.byteLength).set(packed);
      return c._emulator_lz4_decompress_ffi(BigInt(scratch), packed.byteLength, BigInt(address), length) === 1;
    },
  };
}

/* A state that broke off while it was written over the machine: the core's
 * memory is of no time at all. Nothing may run on it, start in it or store
 * a save from it, so it is let go of; a reload brings a new one. */
let coreLost = false;
const CORE_LOST = "loading a save state failed half-way: reload the page to go on";
function loseCore(): void {
  running = false;
  loadedTitleId = null;
  core = null;
  coreLost = true;
  self.postMessage({ type: "run-state", state: "crashed", detail: CORE_LOST, advice: "", coreLost: true } satisfies CPUToMainMessage);
}

async function loadState(id: string): Promise<CPUToMainMessage> {
  if (coreLost) return { type: "state-loaded", ok: false, error: CORE_LOST };
  if (!core || !coreMemory || !loadedTitleId) return { type: "state-loaded", ok: false, error: "start the game first, then load its state" };
  if (stateBusy) return { type: "state-loaded", ok: false, error: "another save state is in progress" };
  stateBusy = true;
  let file: FileSystemSyncAccessHandle | null = null;
  try {
    file = await openStateFile(id);
    /* What the game wrote is in storage before the core's copy goes back. */
    const sdStored = await flushSd();
    if (!(await flushSaves()) || !sdStored) {
      return { type: "state-loaded", ok: false, error: "what the game saved last is not in the browser's storage yet (is it full?), and loading a state now would lose it" };
    }
    const stored = readStoredPlan(file);
    if (!stored || !isWholeState(file, stored)) return { type: "state-loaded", ok: false, error: "the state file is damaged" };
    const key = await buildKey;
    const started = performance.now();
    const now = corePlan(core._emulator_savestate_begin_restore_ffi(), key);
    if (!now) return { type: "state-loaded", ok: false, error: coreErrorMessage() };
    const mismatch = planMismatch(stored, now);
    if (mismatch) {
      /* Which range moved, for the developer console. */
      stored.ranges.forEach((a, i) => {
        const b = now.ranges[i];
        if (!b || a.kind !== b.kind || a.address !== b.address || a.capacity !== b.capacity || a.bytes > b.capacity) {
          log("warn", `save state range ${i} (kind ${a.kind}): stored 0x${a.address.toString(16)}+${a.bytes}/${a.capacity}, ` +
                      (b ? `now 0x${b.address.toString(16)}+${b.bytes}/${b.capacity} (kind ${b.kind})` : "now absent"));
        }
      });
      core._emulator_savestate_finish_restore_ffi(0);
      return { type: "state-loaded", ok: false, error: `This state cannot be loaded: ${mismatch}.` };
    }
    takeEventFeed(false);
    let restored = false;
    try {
      restored = readState(file, coreMemory.buffer, stored, now, chunkCodec(core, coreMemory));
    } finally {
      if (!restored) loseCore();
    }
    if (!restored) return { type: "state-loaded", ok: false, error: CORE_LOST };
    const code = core._emulator_savestate_finish_restore_ffi(1);
    sdRolledBack = savesRolledBack = true;
    core._emulator_pacing_resync_ffi();
    core._emulator_catch_up_clock_ffi(consoleSeconds(), utcOffsetSeconds()); /* the state's is from when it was made */
    /* Rolled-back SD card and saves: the mirrors start from here. */
    baselineCommittedSaves();
    baselineSdMirror();
    log("info", `save state loaded in ${((performance.now() - started) / 1000).toFixed(1)} s`);
    if (code !== CoreResult.Ok) log("warn", `save state: ${coreErrorMessage()}`);
    textRequestShown = false; /* the page closed its keyboard: a request of the state's is asked anew */
    if (!running) startRunning(); /* e.g. back from a crash */
    return { type: "state-loaded", ok: true, error: "" };
  } catch (e) {
    return { type: "state-loaded", ok: false, error: e instanceof Error ? e.message : String(e) };
  } finally {
    file?.close();
    stateBusy = false;
    /* Bursts stood still while the load was busy (runBurst): a refused or
     * failed load resumes the game as it was, as a loaded one does. */
    if (running && !paused) scheduleBurst();
  }
}

async function clearSdCard(): Promise<CPUToMainMessage> {
  /* System files are not homebrew: they stay (they have their own list). */
  const kept: [string, Uint8Array][] = [];
  for (const path of readSdManifest()?.keys() ?? []) {
    const bytes = path.startsWith(`${SYSTEM_DATA_DIR}/`) ? readSdFile(path) : null;
    if (bytes && bytes.byteLength > 0) kept.push([path, bytes]);
  }
  if (core && core._emulator_sd_clear_ffi() !== CoreResult.Ok) log("warn", "SD card: a file is in use; reload to clear it");
  await clearSdFiles(SYSTEM_DATA_DIR.slice(1)); /* all of those stored: a save state may have rolled the core's back */
  for (const [path, bytes] of kept) writeSdFile(path, bytes);
  baselineSdMirror();
  return { type: "sd-files-added", added: [], failed: [] };
}

/** Upper bound on the control NCA's title (control.nacp's name field + NUL). */
const TITLE_NAME_MAX_BYTES = 0x201;

/** The loaded game's name and icon from its control NCA (core copies). */
function controlData(target: SwitchCoreExports, memory: WebAssembly.Memory): { title: string | null; icon: ArrayBuffer | null } {
  const name = Number(target._emulator_title_name_ffi());
  const title = name ? readCString(memory.buffer, name, TITLE_NAME_MAX_BYTES) : "";
  const at = Number(target._emulator_icon_ffi());
  const size = target._emulator_icon_size_ffi();
  const icon = at && size ? new Uint8Array(memory.buffer, at, size).slice().buffer : null;
  return { title: title || null, icon };
}

/** Closes the loaded game, if any (its saves' files with it). */
function unloadGame(): void {
  running = false;
  loadedTitleId = null;
  textRequestShown = false; /* the page closes a keyboard the game had open */
  core?._emulator_unload_program_ffi();
  takeEventFeed(false);
}

function loadGame(file: File): CPUToMainMessage {
  if (!core || !coreMemory) {
    return { type: "load-failed", failure: { reason: "internal", message: coreLost ? CORE_LOST : "the emulator core is not loaded" } };
  }
  log("info", `loading ${file.name} (${file.size} bytes)`);

  /* One program per Emulator (emulator.h): replace whatever was loaded. */
  unloadGame();

  activeGameFile = file;
  readCache.clear();
  chunksSeen.clear();
  const loadingCore = core;
  loadingCore._emulator_set_rtc_ffi(consoleSeconds());
  loadingCore._emulator_set_utc_offset_ffi(utcOffsetSeconds());
  loadingCore._emulator_set_console_id_ffi(CONSOLE_ID);
  loadingCore._emulator_set_frame_skip_ffi(frameSkip);
  loadingCore._emulator_set_docked_ffi(docked ? 1 : 0);
  loadingCore._emulator_set_language_ffi(consoleLanguage);
  loadingCore._emulator_set_gpu_mode_ffi(gpuMode ? 1 : 0);
  loadingCore._emulator_set_gpu_compression_ffi(gpuCompression);
  applyGpuAsync(loadingCore);
  loadingCore._emulator_set_gpu_compute_ffi(gpuCompute ? 1 : 0);
  applyHostCores(loadingCore);
  applyCpuSpeed(loadingCore);
  if (renderWorkers > 0) log("info", `renderer workers: ${loadingCore._emulator_set_render_workers_ffi(renderWorkers)}`);
  loadingCore._emulator_set_poll_coalescing_ffi(pollCoalescing ? 1 : 0);
  applyPinning(loadingCore);
  applyPlacement(loadingCore);
  freeRunning = false;
  loadingCore._emulator_set_free_running_ffi(0);
  loadingCore._emulator_set_pacing_ffi(pacing ? 1 : 0);
  withCString(`/${sdName(file.name)}`, (path) => loadingCore._emulator_set_program_path_ffi(path));
  const code = core._emulator_load_program_ffi(BigInt(file.size), randomAslrSeed());

  if (code !== CoreResult.Ok) {
    activeGameFile = null;
    const message = readCString(coreMemory.buffer, Number(core._emulator_last_error_message_ffi()),
                                CORE_ERROR_MESSAGE_MAX_BYTES);
    return { type: "load-failed", failure: loadFailureFromResult(code, message) };
  }

  loadedTitleId = formatTitleId(core._emulator_program_id_ffi());
  void attachJitHotList(core, coreMemory, loadedTitleId);
  applyJitLocalRegs(core); /* every load: a title loaded before may have set another count */
  if (requestedHostCores === null) applyHostCores(core); /* the default may depend on the title */
  if (requestedCpuPercent === null) applyCpuSpeed(core);
  if (requestedFreePlacement === null) applyPlacement(core);
  if (requestedPinIdealCores === null) applyPinning(core);
  if (requestedFreeFromSlice === null && freeFromSlice() === 0) log("info", "this title runs in scheduler slices (free-running off by default; ?free=1 to try it)");
  return {
    type: "game-loaded",
    titleId: loadedTitleId,
    entryPoint: core._cpu_get_pc_ffi(),
    ...controlData(core, coreMemory),
  };
}

async function init(memory: WebAssembly.Memory): Promise<void> {
  log("debug", "cpu.worker initialising");

  coreMemory = memory;
  try {
    core = await loadCoreModule(memory);
  } catch (e) {
    const err: CPUToMainMessage = {
      type: "error",
      message: `failed to load core module from ${CORE_MODULE_URL}: ${e instanceof Error ? e.message : String(e)}. ` +
        `Build it with cmake --preset web && cmake --build --preset web (docs/DESIGN.md §24); ` +
        `the build stages switch_core.{js,wasm} into platform/web/public/core/.`,
    };
    self.postMessage(err);
    return;
  }

  buildKey = readBuildKey();

  if (core._emulator_create_ffi() === 0) {
    const err: CPUToMainMessage = { type: "error", message: "emulator_create_ffi failed" };
    self.postMessage(err);
    return;
  }

  await loadSharedFont();
  try {
    const restored = await restoreSdFiles(writeSdFile);
    if (restored > 0) log("info", `SD card: restored ${restored} file(s) from browser storage`);
  } catch (e) {
    log("warn", `SD card: could not restore stored files: ${e instanceof Error ? e.message : String(e)}`);
  }
  try {
    await restoreSaves();
  } catch (e) {
    savesRolledBack = true; /* read before a game starts: it would begin a new save */
    log("warn", `saves: could not restore stored saves: ${errorText(e)}`);
  }
  baselineSdMirror();
  baselineCommittedSaves();
  void sweepUnfinishedStates().then((removed) => {
    if (removed > 0) log("info", `save states: removed ${removed} that never finished saving`);
  }).catch(() => undefined);
  setInterval(() => void mirrorSdChanges(), SD_MIRROR_MS);
  setInterval(() => void mirrorCommittedSaves(), SAVE_COMMIT_POLL_MS);
  setInterval(() => void saveAmiiboArea(), AMIIBO_AREA_POLL_MS);
  setInterval(reportMemoryUse, MEMORY_REPORT_MS);
  setInterval(() => void saveJitHotList(), JIT_HOT_SAVE_MS);

  const layoutPtr = core._layout_get_ffi();
  const layout = readMemoryLayout(memory, layoutPtr);
  gpuRingHeader = toByteOffset(layout.gpuRingBase);
  const layoutMsg: CPUToMainMessage = { type: "layout", layout };
  self.postMessage(layoutMsg);

  const backendId = core._cpu_backend_id_ffi() as CpuBackendId;
  const backendName = CPU_BACKEND_DISPLAY_NAMES[backendId] ?? `unknown(${backendId})`;
  log("debug", `guestRamSize=${layout.guestRamSize} bytes, backend=${backendName}`);

  const ready: CPUToMainMessage = {
    type: "ready",
    backendName,
    backendVersion: backendVersionString(core._cpu_backend_version_ffi()),
  };
  self.postMessage(ready);
}

/** Replaces the loaded game, if any, by `file`, with the saves as stored. */
async function startGame(file: File, extras: readonly File[]): Promise<CPUToMainMessage> {
  unloadGame();
  await prepareMods(file, extras);
  const missing = await refreshSaves();
  const outcome = loadGame(file);
  if (outcome.type !== "game-loaded") return outcome;
  const reason = [...missing].find(([name]) => describeSaveName(name)?.programId === outcome.titleId)?.[1];
  if (reason === undefined) return outcome;
  unloadGame(); /* it would start a new save, and store that over the old one */
  return { type: "load-failed", failure: { reason: "internal", message: reason } };
}

/* Starting a game, saving a state, loading one and editing saves or the SD
 * card take the machine as a whole and wait in between (GPU readbacks,
 * storage): one at a time, in the order asked for, which is also the order
 * the page expects the answers in (src/savestates.ts). Two at once stored a
 * new game's memory as the old one's state, and answered the player's save
 * with an automatic one's. */
let machineWork: Promise<void> = Promise.resolve();
let machineWaiting = 0;
let machineBusy = false;
function queueMachineWork(work: () => Promise<void>): void {
  machineWaiting++;
  machineBusy = true;
  machineWork = machineWork.then(work)
    .catch((e: unknown) => log("error", `internal: ${errorText(e)}`))
    .then(() => {
      machineWaiting--;
      machineBusy = machineWaiting > 0;
    });
}

self.addEventListener("message", (event: MessageEvent<MainToCPUMessage>) => {
  const msg = event.data;

  if (msg.type === "init") {
    init(msg.memory).catch((e: unknown) => {
      const err: CPUToMainMessage = {
        type: "error",
        message: `init threw: ${e instanceof Error ? e.message : String(e)}`,
      };
      self.postMessage(err);
    });
    return;
  }

  if (msg.type === "load-game") {
    const file = msg.file;
    queueMachineWork(async () => {
      const outcome = await startGame(file, msg.extras).catch((e: unknown): CPUToMainMessage =>
        ({ type: "load-failed", failure: { reason: "internal", message: errorText(e) } }));
      self.postMessage(outcome, outcome.type === "game-loaded" && outcome.icon ? [outcome.icon] : []);
      if (outcome.type === "game-loaded") {
        self.postMessage(cheatsMessage(outcome.titleId));
        startRunning();
      }
    });
    return;
  }

  if (msg.type === "set-cheat") {
    core?._emulator_cheat_set_enabled_ffi(msg.index, msg.enabled ? 1 : 0);
    if (loadedTitleId) self.postMessage(cheatsMessage(loadedTitleId));
    return;
  }

  if (msg.type === "sd-add-files") {
    queueMachineWork(async () => self.postMessage(await addToSdCard(msg.files)));
    return;
  }
  if (msg.type === "system-file-add") {
    queueMachineWork(async () => self.postMessage(await addSystemFiles(msg.files, msg.id)));
    return;
  }
  if (msg.type === "system-files-list") {
    self.postMessage(listSystemFiles());
    return;
  }
  if (msg.type === "sd-clear") {
    queueMachineWork(async () => self.postMessage(await clearSdCard()));
    return;
  }
  if (msg.type === "export-saves") {
    void exportSaves().then((reply) => self.postMessage(reply, reply.type === "saves-exported" ? [reply.tar] : []));
    return;
  }
  if (msg.type === "import-saves") {
    queueMachineWork(async () => self.postMessage(await importSaves(msg.tar)));
    return;
  }
  if (msg.type === "compat-report") {
    self.postMessage(compatReport());
    return;
  }
  if (msg.type === "gpu-readback") {
    readbackResolve?.(msg.pixels);
    readbackResolve = null;
    return;
  }
  if (msg.type === "save-state") {
    /* An automatic state gives way; the player's own waits its turn. */
    const late = msg.auto && machineBusy;
    queueMachineWork(async () => self.postMessage(late
      ? { type: "state-saved", info: null, error: "another save state is in progress" } satisfies CPUToMainMessage
      : await saveState(msg.auto)));
    return;
  }
  if (msg.type === "load-state") {
    queueMachineWork(async () => self.postMessage(await loadState(msg.id)));
    return;
  }
  if (msg.type === "list-states") {
    /* This build's identity marks the states it cannot load (before a game runs too). */
    void buildKey.then((key) => listStates(core ? corePlan(core._emulator_savestate_identity_ffi(), key) : null)).then((states) => self.postMessage({ type: "states-listed", states } satisfies CPUToMainMessage))
      .catch(() => self.postMessage({ type: "states-listed", states: [] } satisfies CPUToMainMessage));
    return;
  }
  if (msg.type === "delete-state") {
    void deleteState(msg.id).then(() => self.postMessage({ type: "state-deleted", id: msg.id } satisfies CPUToMainMessage));
    return;
  }
  if (msg.type === "list-saves") {
    void listSaves().then((reply) => self.postMessage(reply, reply.type === "saves-listed" ? reply.saves.map((s) => s.archive) : []));
    return;
  }
  if (msg.type === "put-save") {
    queueMachineWork(async () => self.postMessage(await putSave(msg.name, msg.archive)));
    return;
  }
  if (msg.type === "delete-save") {
    queueMachineWork(async () => self.postMessage(await deleteSave(msg.name)));
    return;
  }

  if (msg.type === "controller-connected") {
    log("info", `controller connected in slot ${msg.index} (profile ${msg.profileId})`);
    return;
  }
  if (msg.type === "controller-disconnected") {
    log("info", `controller disconnected from slot ${msg.index}`);
    return;
  }

  if (msg.type === "text-input-response") {
    if (core) {
      const sdCore = core;
      withCString(msg.text, (pointer) => sdCore._emulator_text_respond_ffi(pointer, msg.accepted ? 1 : 0));
    }
    textRequestShown = false;
    return;
  }

  if (msg.type === "capture-button") {
    /* While a save state copies the guest, as when paused: the title is not
     * told (a queued message would change it), but may still have refused. */
    const answer = core && running ? CAPTURE_ANSWERS[core._emulator_capture_button_ffi(paused || stateBusy ? 1 : 0)] : undefined;
    self.postMessage({ type: "capture-answer", answer: answer ?? "screen" } satisfies CPUToMainMessage);
    return;
  }

  if (msg.type === "capture-withdraw") {
    if (core && running && !stateBusy) core._emulator_capture_withdraw_ffi();
    return;
  }

  if (msg.type === "capture-saved") {
    if (core && running && !stateBusy) core._emulator_capture_saved_ffi();
    return;
  }

  if (msg.type === "set-jit-async") {
    (globalThis as { volandJitAsync?: boolean }).volandJitAsync = msg.on;
    log("info", `JIT compiles ${msg.on ? "off-thread" : "synchronously"}`);
    return;
  }

  if (msg.type === "set-cpu-speed") {
    requestedCpuPercent = msg.percent;
    if (core) applyCpuSpeed(core);
    return;
  }

  if (msg.type === "set-gpu-compression") {
    gpuCompression = msg.mask;
    core?._emulator_set_gpu_compression_ffi(gpuCompression);
    return;
  }

  if (msg.type === "set-gpu-mode") {
    gpuMode = msg.on;
    core?._emulator_set_gpu_mode_ffi(gpuMode ? 1 : 0);
    log("info", `renderer: ${gpuMode ? "WebGPU (GPU worker)" : "software reference"}`);
    return;
  }

  if (msg.type === "set-pacing") {
    pacing = msg.on;
    core?._emulator_set_pacing_ffi(pacing ? 1 : 0);
    log("info", `wall-clock pacing ${pacing ? "on" : "off"}`);
    return;
  }

  if (msg.type === "set-free-running") {
    requestedFreeFromSlice = msg.fromSlice;
    log("info", msg.fromSlice > 0 ? `free-running guest cores from slice ${msg.fromSlice}` : "free-running guest cores off");
    return;
  }

  if (msg.type === "set-aslr-seed") {
    fixedAslrSeed = /^[0-9]+$/.test(msg.seed) ? BigInt(msg.seed) : null;
    return;
  }

  if (msg.type === "set-aslr") {
    aslr = msg.on;
    return;
  }

  if (msg.type === "set-env") {
    withCString(msg.name, (name) => withCString(msg.value, (value) => core?._emulator_setenv_ffi(name, value)));
    log("info", `env ${msg.name}=${msg.value}`);
    return;
  }

  if (msg.type === "set-free-placement") {
    requestedFreePlacement = msg.on;
    if (core) applyPlacement(core);
    return;
  }

  if (msg.type === "set-pin-ideal-cores") {
    requestedPinIdealCores = msg.on;
    if (core) applyPinning(core);
    log("debug", `pinned cores ${msg.on ? "on" : "off"}`);
    return;
  }

  if (msg.type === "set-poll-coalescing") {
    pollCoalescing = msg.on;
    core?._emulator_set_poll_coalescing_ffi(pollCoalescing ? 1 : 0);
    log("debug", `poll coalescing ${pollCoalescing ? "on" : "off"}`);
    return;
  }

  if (msg.type === "set-host-cores") {
    requestedHostCores = msg.cores < 0 ? null : msg.cores; /* negative: back to the default */
    /* Takes effect between slices; a running game switches at once. */
    if (core) applyHostCores(core);
    return;
  }

  if (msg.type === "debug-gpu-record") {
    core?._emulator_gpu_record_ffi();
    log("info", "GPU recording: the stream is marked at the next present");
    return;
  }
  if (msg.type === "set-gpu-compute") {
    gpuCompute = msg.on;
    core?._emulator_set_gpu_compute_ffi(gpuCompute ? 1 : 0);
    log("info", `compute on the GPU ${gpuCompute ? "on" : "off"}`);
    return;
  }

  if (msg.type === "dump-threads") {
    core?._emulator_dump_threads_ffi(msg.backtrace ? 1 : 0);
    return;
  }

  if (msg.type === "set-render-workers") {
    renderWorkers = msg.count;
    if (core && renderWorkers > 0) log("info", `renderer workers: ${core._emulator_set_render_workers_ffi(renderWorkers)}`);
    return;
  }

  if (msg.type === "set-gpu-async") {
    gpuAsync = msg.on;
    if (core) applyGpuAsync(core);
    return;
  }

  if (msg.type === "set-clock-offset") {
    clockOffsetSeconds = msg.seconds;
    log("info", `console clock ${msg.seconds >= 0 ? "+" : ""}${msg.seconds} s from the host's (from the next load)`);
    return;
  }

  if (msg.type === "set-language") {
    consoleLanguage = msg.language;
    core?._emulator_set_language_ffi(consoleLanguage);
    return;
  }

  if (msg.type === "set-docked") {
    docked = msg.docked;
    core?._emulator_set_docked_ffi(docked ? 1 : 0);
    return;
  }

  if (msg.type === "amiibo-tap") {
    void tapAmiibo(msg.name, msg.dump);
    return;
  }

  if (msg.type === "amiibo-remove") {
    core?._emulator_amiibo_remove_ffi();
    log("info", "amiibo taken off the reader");
    return;
  }

  if (msg.type === "set-frame-skip") {
    frameSkip = msg.frames;
    core?._emulator_set_frame_skip_ffi(frameSkip);
    return;
  }

  if (msg.type === "pause") {
    if (running && !paused) postRunState("paused", "");
    paused = true;
    return;
  }
  if (msg.type === "resume") {
    if (paused && running) {
      paused = false;
      core?._emulator_pacing_resync_ffi(); /* paused time does not count... */
      core?._emulator_catch_up_clock_ffi(consoleSeconds(), utcOffsetSeconds()); /* ...but on the game's clock and calendar */
      postRunState("running", "");
      scheduleBurst();
    }
    paused = false;
    return;
  }

  if (msg.type === "halt") {
    const halted: CPUToMainMessage = { type: "halted" };
    self.postMessage(halted);
    return;
  }
});

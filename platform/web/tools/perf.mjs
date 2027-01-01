#!/usr/bin/env node
/**
 * Browser perf harness: boots a game in Chromium on the host's real GPU
 * and prints how fast the CPU worker runs it.
 *
 *   node tools/perf.mjs --game FILE [--warmup-slices N] [--seconds S]
 *                       [--profile S] [--port P] [--debug-port P] [--no-build] [--software]
 *                       [--url-params "a=1&b=2"] [--browser-arg ARG]...
 *                       [--press SLICE:KEY:SLICES]... [--shot FILE.png] [--shots-every SLICES DIR]
 *                       [--phases NAME:SLICE,NAME:SLICE,...,end:SLICE] [--json FILE]
 *                       [--restore-saves BACKUP.tar] [--user-data-dir DIR] [--system-file FILE]... [--mod DIR]... [--fake-pads N]
 *                       [--log-match REGEX] (also print the page's log lines that match)
 *                       [--dump-targets-at SLICE DIR] (every GPU render target as DIR/*.pam, once)
 *
 * - Builds the app (vite build; the core must already be staged by
 *   `cmake --build --preset web`) and serves it with `vite preview` on a
 *   free port (and a free DevTools port), so it never collides with
 *   another checkout running it.
 * - Loads FILE through the load panel, runs until the CPU worker has done
 *   --warmup-slices scheduler slices (default 860000: Silksong's title
 *   screen), then measures for --seconds (default 30).
 * - Prints slices/s, virtual ticks/s (and the speed against real time),
 *   SVCs/s, presented fps, and where the worker's wall time went (inside
 *   emulator_run_slice, in game-file reads, yielding to the event loop),
 *   plus GPU stream stalls (the producer waiting on the GPU worker).
 * - --profile S also samples the CPU worker with the CDP Profiler for S
 *   seconds after the measurement and prints the top functions by self
 *   time; the .cpuprofile goes to --out-dir (default: the OS temp dir).
 *   Build the core with -DVOLAND_WASM_PROFILING=ON for wasm function names.
 *
 * - --press holds keyboard KEY (a Playwright key name; "z" is the A
 *   button) from scheduler slice SLICE for SLICES slices, like
 *   voland-cli's --input. Silksong's gameplay recipe is
 *   --press 860000:z:3000 --press 940000:z:3000 --press 1020000:z:3000
 *   --press 3000000:z:3000 --press 3100000:z:3000 --press 3200000:z:3000
 *   with --warmup-slices 4800000. Presses land within ~250 ms of their
 *   slice, so a browser run is close to, not identical with, the CLI's.
 * - With --clock slices (the default) the page runs in scheduler slices
 *   (?free=0) unless --url-params sets free= itself, since free-running
 *   cores (the page's default) count a whole burst as one slice. With the
 *   other clocks it runs as it does for players. free=title (not a number:
 *   the page ignores it) asks for the title's own default with any clock.
 * - --clock slices|ticks|presents picks the unit of --warmup-slices and
 *   --press points (default slices). With wall-clock pacing on (the web
 *   default), slices and virtual ticks follow the wall clock rather than
 *   game progress, so slice-counted recipes mis-time: use presents (frames
 *   the game presented) - or pass --url-params pacing=0 to keep slices.
 *   No counter tracks game progress exactly under pacing (timed screens
 *   take fewer frames), so menus are best driven by --mash KEY:EVERY_MS:
 *   KEY is pressed (200 ms) every EVERY_MS during the warm-up. Silksong to
 *   gameplay under pacing: --clock presents --warmup-slices 6500 --mash z:4000
 *   (A through title, profile, New Game, the opening video and the bind
 *   prompt).
 * - --phases profiles the run from load in phases that start at the given
 *   slices (the last entry only ends the previous one), and prints per
 *   phase: worker time, slices, virtual time, file reads, GPU stream bytes,
 *   and the CPU worker's profile by code kind and top functions. Warmup
 *   then runs to the last slice. For load time, e.g.
 *   --phases boot:0,menus:860000,newgame:3200000,end:4800000
 * - CPU time: alongside wall time the harness samples the page's renderer
 *   process CPU seconds (ps; it hosts the CPU worker, the GPU worker and the
 *   core's pthreads), and reports CPU seconds per virtual second - a
 *   figure much less sensitive to a busy machine than wall time.
 * - --web-dir DIR builds and serves another checkout's platform/web (its
 *   core staged there), so this harness can measure older commits.
 * - --alloc S: after the measurement, samples the GPU worker's allocations
 *   (CDP HeapProfiler) for S seconds and prints the sites that allocate the
 *   most - what its garbage collector is busy with.
 * - --profile-top N (with --profile-all): each worker's N top functions, with their share.
 * - --profile-all (with --profile): also samples every other worker (the
 *   core's pthreads: parallel guest cores, renderer workers) and prints
 *   their merged self time - where parallel mode's time goes.
 * - --drive FILE: after the warm-up, take commands appended to FILE (one
 *   per line) before measuring - to steer a game by eye, e.g. through
 *   menus to the scene to profile: "press KEY MS" (hold KEY for MS wall
 *   milliseconds), "shot FILE.png", "slices N" (wait for N more guest slices), "presents N" (for N more presented frames), "threads" (guest threads to the log), "stats" (totals since load: slices, virtual time, presents, file reads, GPU waits), "click TESTID" (e.g.
 *   state-save, state-load), "status TESTID" (prints its text), "pad SLOT BUTTON MS" (hold
 *   standard-mapping BUTTON, 1 = A and 0 = B as bound by default, on a --fake-pads pad; "paddown" / "padup"
 *   SLOT BUTTON hold it across commands; "padaxis SLOT AXIS VALUE" sets a stick axis, -1..1),"select TESTID VALUE" (a
 *   setting, e.g. frame-skip 2), "cpuspeed PERCENT" (the virtual CPU
 *   clock, as ?cpuspeed=), "measure S" (fps and virtual-time rate over S
 *   wall seconds), "profile-start" / "profile-stop" (the CPU and GPU
 *   workers sampled between the two; top self times to the log), "profile-all-start" /
 *   "profile-all-stop" (every worker, the core's pthreads too: each one's busy share and top self times), "heap-start" / "heap-live" (the GPU
 *   worker's heap size, and its allocations since heap-start still alive, by site: what a leak keeps),
 *   "keydown KEY" / "keyup KEY" (a key held across the commands in between, e.g. a measure while driving),
 *   "trace-start" / "trace-stop FILE" (a Chrome trace of every process in between, the GPU process's Dawn work too), "cheat NAME" (switch on the running cheat whose name
 *   contains NAME, the rest of the line), "type TEXT" (answers the game's keyboard; alone, cancels it), "export-saves FILE" (the Saves
 *   panel's backup tar, for --restore-saves), "sleep MS", "go"
 *   (measure now). Each
 *   command prints "drive: N done ...". "targets DIR [PREFIX [MIN_TEXELS]]" writes every render target (of at least MIN_TEXELS, default 256x256) as .pam; "pageshot FILE" the whole page; "dom FILE" its HTML.
 *   "gpurecord FILE N": the GPU stream from the next present for N presents, as a file
 *   tools/replay-gpu-stream.mjs replays (the core re-creates everything it uses at the start).
 * - --headed: a visible browser window (someone can take over the game
 *   from a drive file that never says "go").
 * - --restore-saves BACKUP.tar imports a saves backup (the Saves panel's
 *   "Back up saves" file) before the game loads, so a run can start from
 *   any save point.
 * - --json FILE writes the results (measurement window and phases) as JSON
 *   (used by tools/perf-track.mjs).
 * - --browser-arg passes a Chromium switch (repeatable), e.g.
 *   --browser-arg=--js-flags=--no-liftoff for a V8 tiering experiment.
 * - --expect-jit-async fails the run unless the JIT installed modules it
 *   compiled asynchronously (WebAssembly.compile) and none failed.
 *
 * Slices are deterministic for a given game and input, so the same
 * --warmup-slices reaches the same point natively:
 *   voland-cli run FILE --backend interpreter --budget 200000 \
 *     --max-slices N --gpu-stream /dev/null
 */
import { execFileSync, spawn } from "node:child_process";
import { createServer as createHttpServer } from "node:http";
import { connect, createServer } from "node:net";
import { appendFileSync, existsSync, mkdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "@playwright/test";

import { countFrames, framesNow } from "./frame-count.mjs";
import { launchGuarded, requireSentinel, watchPageForGpuFaults } from "./run-guard.mjs";

/** The server port of runs with a persistent profile (see opts.port). */
const PROFILE_PORT = 4877;

let WEB_DIR = resolve(dirname(fileURLToPath(import.meta.url)), "..");
/* Virtual ticks per second (the Switch's 19.2 MHz counter). */
const TICKS_PER_SECOND = 19_200_000;
/* Screenshots wait for a composited frame; a title compiling a level's
 * shaders can hold one off for well over Playwright's default 30 s. */
const STALL_DUMP_MS = 60_000; /* frames stopped this long while warming up: dump threads once */
const SHOT_TIMEOUT_MS = 180_000;

/* The game screen to PATH. After a drive `click` or `export-saves` (the
 * Saves tab open below the screen) a page clip from the screen's bounding
 * box came out cropped (TOTK 962x131, the page header in it); the element's
 * own screenshot places it itself. */
async function screenShot(page, path) {
  await page.getByTestId("screen").screenshot({ path, timeout: SHOT_TIMEOUT_MS });
}
const ALLOC_SAMPLING_BYTES = 1024; /* --alloc: one sample per this many bytes allocated */
/** How long a drive command's click waits before the command is reported as failed. */
const DRIVE_CLICK_TIMEOUT_MS = 10_000;
/** The first line of what stopped a drive command, for its "done" line. */
const driveFailure = (e) => `failed: ${String(e).split("\n")[0]}`;
const DRIVE_PROFILE_INTERVAL_US = 1000; /* the drive file's "profile-start": the sampling interval */
const DRIVE_PROFILE_TOP = 14; /* ... and how many functions "profile-stop" lists per worker */
/* trace-start: the categories that show the GPU process's work (Dawn, its command buffers). */
const TRACE_CATEGORIES = ["toplevel", "gpu", "gpu.dawn", "disabled-by-default-gpu.dawn", "gpu.service", "gpu.angle", "viz",
                          "disabled-by-default-gpu.service", "disabled-by-default-gpu_cmd_queue"];
const PROFILE_ALL_TOP = 4; /* --profile-all: functions named per worker without --profile-top */
const HEAP_LIVE_SAMPLING_BYTES = 32768; /* "heap-start": one sample per this many bytes allocated */
const HEAP_LIVE_TOP = 20; /* "heap-live": allocation sites listed */
const BROWSER_CLOSE_WAIT_MS = 10_000;
const HARDWARE_GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"];
const SOFTWARE_GPU_ARGS = ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan"];

function parseArgs(argv) {
  const opts = {
    game: "", clock: "slices", warmupSlices: 860_000, seconds: 30, profile: 0, alloc: 0, port: 0, debugPort: 0,
    build: true, software: false, headed: false, urlParams: "", outDir: tmpdir(), browserArgs: [], presses: [], shot: "", restoreSaves: "", phases: [], json: "", expectJitAsync: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => argv[++i] ?? "";
    if (a === "--game") opts.game = next();
    else if (a === "--warmup-slices") opts.warmupSlices = Number(next());
    else if (a === "--clock") {
      opts.clock = next();
      if (!["slices", "ticks", "presents"].includes(opts.clock)) throw new Error("--clock wants slices, ticks or presents");
    }
    else if (a === "--mash") {
      const [key, every] = next().split(":");
      if (!key || !(Number(every) > 0)) throw new Error("--mash wants KEY:EVERY_MS");
      opts.mash = { key, every: Number(every), last: 0 };
    }
    else if (a === "--seconds") opts.seconds = Number(next());
    else if (a === "--profile") opts.profile = Number(next());
    else if (a === "--profile-all") opts.profileAll = true;
    else if (a === "--profile-top") opts.profileTop = Number(next());
    else if (a === "--alloc") opts.alloc = Number(next());
    else if (a === "--port") opts.port = Number(next());
    else if (a === "--debug-port") opts.debugPort = Number(next());
    else if (a === "--no-build") opts.build = false;
    else if (a === "--expect-jit-async") opts.expectJitAsync = true;
    else if (a === "--software") opts.software = true;
    else if (a === "--headed") opts.headed = true;
    else if (a === "--user-data-dir") opts.userDataDir = next();
    else if (a === "--url-params") opts.urlParams = next();
    else if (a === "--out-dir") opts.outDir = next();
    else if (a === "--shot") opts.shot = next();
    else if (a === "--memory-dump") opts.memoryDump = next();
    else if (a === "--shots-every") { opts.shotsEvery = Number(next()); opts.shotsDir = next(); }
    else if (a === "--dump-targets-at") { opts.dumpTargetsAt = Number(next()); opts.dumpTargetsDir = next(); }
    else if (a === "--drive") opts.drive = next();
    else if (a === "--restore-saves") opts.restoreSaves = next();
    else if (a === "--system-file") (opts.systemFiles ??= []).push(next());
    else if (a === "--mod") (opts.mods ??= []).push(next());
    else if (a === "--fake-pads") opts.fakePads = Number(next());
    else if (a === "--json") opts.json = next();
    else if (a === "--web-dir") WEB_DIR = resolve(next()); /* another checkout's platform/web */
    else if (a === "--phases") {
      opts.phases = next().split(",").map((entry) => {
        const [name, slice] = entry.split(":");
        if (!name || !Number.isFinite(Number(slice))) throw new Error("--phases wants NAME:SLICE,...");
        return { name, slice: Number(slice) };
      });
      if (opts.phases.length < 2) throw new Error("--phases needs at least a start and an end");
      opts.warmupSlices = opts.phases[opts.phases.length - 1].slice;
    }
    else if (a === "--browser-arg") opts.browserArgs.push(next());
    else if (a.startsWith("--browser-arg=")) opts.browserArgs.push(a.slice("--browser-arg=".length));
    else if (a === "--log-match") opts.logMatch = next();
    else if (a === "--press") {
      const [slice, key, hold] = next().split(":");
      if (!key || !Number.isFinite(Number(slice)) || !Number.isFinite(Number(hold))) throw new Error("--press wants SLICE:KEY:SLICES");
      opts.presses.push({ slice: Number(slice), key, hold: Number(hold), state: "pending" });
    }
    else throw new Error(`unknown argument ${a}`);
  }
  if (!opts.game || !existsSync(opts.game)) throw new Error("--game FILE is required (a decrypted NCA or an NRO)");
  return opts;
}

function run(command, args) {
  return new Promise((resolvePromise, reject) => {
    const child = spawn(command, args, { cwd: WEB_DIR, stdio: "inherit" });
    child.on("exit", (code) => (code === 0 ? resolvePromise() : reject(new Error(`${command} ${args.join(" ")} exited ${code}`))));
  });
}

/** Whether something already accepts connections on localhost:port. */
function portTaken(port) {
  return new Promise((resolvePort) => {
    const socket = connect({ host: "localhost", port });
    socket.once("connect", () => { socket.destroy(); resolvePort(true); });
    socket.once("error", () => resolvePort(false));
  });
}

async function waitForUrl(url, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(url);
      if (response.ok) return;
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`${url} did not come up`);
}

/* CPU seconds of the renderer process(es) under `browserPid` (ps TIME). */
function rendererCpuSeconds(browserPid) {
  const table = execFileSync("ps", ["-A", "-o", "pid=,ppid=,time=,command="], { encoding: "utf8", maxBuffer: 64 << 20 });
  let total = 0;
  for (const line of table.split("\n")) {
    const m = /^\s*(\d+)\s+(\d+)\s+(\S+)\s+(.*)$/.exec(line);
    if (!m || Number(m[2]) !== browserPid || !/--type=renderer/.test(m[4]) || /--extension-process/.test(m[4])) continue;
    const [clock, days] = m[3].split("-").reverse();
    const parts = clock.split(":").map(Number).reverse(); /* ss.cc, mm, hh */
    total += (parts[0] ?? 0) + 60 * (parts[1] ?? 0) + 3600 * (parts[2] ?? 0) + 86400 * Number(days ?? 0);
  }
  return total;
}

/* The browser process Playwright started: our child running Chromium. */
function chromiumChildPid() {
  const table = execFileSync("ps", ["-A", "-o", "pid=,ppid=,command="], { encoding: "utf8", maxBuffer: 64 << 20 });
  for (const line of table.split("\n")) {
    const m = /^\s*(\d+)\s+(\d+)\s+(.*)$/.exec(line);
    if (m && Number(m[2]) === process.pid && /chrom/i.test(m[3]) && !/--type=/.test(m[3])) return Number(m[1]);
  }
  return 0;
}

function loadAverage() {
  return execFileSync("sysctl", ["-n", "vm.loadavg"], { encoding: "utf8" }).replace(/[{}]/g, "").trim().split(/\s+/).map(Number)[0] ?? 0;
}

/* A free TCP port, so several checkouts can run the harness at once. */
function freePort() {
  return new Promise((resolvePort, reject) => {
    const server = createServer();
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address();
      server.close(() => resolvePort(port));
    });
  });
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/* ---- A minimal CDP client over the browser's WebSocket (flattened sessions),
 * because Playwright cannot open a CDP session on a dedicated worker. ---- */
class Cdp {
  constructor(socket) {
    this.socket = socket;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = [];
    socket.addEventListener("message", (event) => {
      const msg = JSON.parse(String(event.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolveCall, rejectCall } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) rejectCall(new Error(`${msg.error.message}`));
        else resolveCall(msg.result);
      } else if (msg.method) {
        for (const listener of this.listeners) listener(msg);
      }
    });
  }
  static async connect(debugPort) {
    const version = await (await fetch(`http://127.0.0.1:${debugPort}/json/version`)).json();
    const socket = new WebSocket(version.webSocketDebuggerUrl);
    await new Promise((r, j) => {
      socket.addEventListener("open", r, { once: true });
      socket.addEventListener("error", j, { once: true });
    });
    return new Cdp(socket);
  }
  send(method, params = {}, sessionId = undefined) {
    const id = this.nextId++;
    this.socket.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
    return new Promise((resolveCall, rejectCall) => this.pending.set(id, { resolveCall, rejectCall }));
  }
  close() {
    this.socket.close();
  }
}

/** gpurecord FILE N: the GPU worker POSTs the stream from the core's next
 * recording mark for N presents in pieces (?seq=K, &end=1 last) to a local
 * server here, which appends them to FILE. Resolves with the page's result. */
async function recordGpu(page, file, presents) {
  writeFileSync(file, Buffer.alloc(0));
  let expected = 0;
  const server = createHttpServer((req, res) => {
    const cors = { "access-control-allow-origin": "*", "access-control-allow-methods": "POST", "access-control-allow-headers": "content-type" };
    if (req.method === "OPTIONS") { res.writeHead(204, cors).end(); return; }
    const seq = Number(new URL(req.url ?? "/", "http://x").searchParams.get("seq"));
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      /* The worker sends one piece at a time, in order. */
      if (seq !== expected++) { res.writeHead(409, cors).end(); return; }
      appendFileSync(file, Buffer.concat(chunks));
      res.writeHead(200, cors).end();
    });
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const url = `http://127.0.0.1:${server.address().port}/stream`;
  try {
    return await page.evaluate(({ n, u }) => globalThis.__volandDebug.recordGpu(n, u), { n: presents, u: url });
  } finally {
    server.close();
  }
}

/* CDP sessions on the workers whose URLs match `patterns` (in order). */
/** Every GPU render target as DIR/PREFIX-tex<id>-<w>x<h>-<format>.pam (RGBA8; float formats clamped, and
 * unclamped as .f32). */
async function dumpTargets(page, dir, prefix, minTexels) {
  /* One target per round trip: all of them in one reply passed Node's
   * string limit (Super Mario Odyssey: 4,500 targets, float copies). */
  const count = await page.evaluate(async (min) => {
    const list = await globalThis.__volandDebug.dumpTargets(min);
    globalThis.__volandDumped = list;
    return list.length;
  }, minTexels);
  mkdirSync(dir, { recursive: true });
  for (let k = 0; k < count; k++) {
    const t = await page.evaluate((i) => {
      const d = globalThis.__volandDumped[i];
      let bin = "";
      for (let j = 0; j < d.rgba.length; j += 0x8000) bin += String.fromCharCode(...d.rgba.subarray(j, j + 0x8000));
      /* Float formats: the unclamped values too (DIR/*.f32, little-endian RGBA float32). */
      let fbin = "";
      const fbytes = d.floats ? new Uint8Array(d.floats.buffer, d.floats.byteOffset, d.floats.byteLength) : new Uint8Array(0);
      for (let j = 0; j < fbytes.length; j += 0x8000) fbin += String.fromCharCode(...fbytes.subarray(j, j + 0x8000));
      return { id: d.id, format: d.format, width: d.width, height: d.height, b64: btoa(bin), f64: btoa(fbin) };
    }, k);
    const header = `P7\nWIDTH ${t.width}\nHEIGHT ${t.height}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n`;
    writeFileSync(`${dir}/${prefix}-tex${t.id}-${t.width}x${t.height}-${t.format}.pam`,
      Buffer.concat([Buffer.from(header), Buffer.from(t.b64, "base64")]));
    if (t.f64) writeFileSync(`${dir}/${prefix}-tex${t.id}-${t.width}x${t.height}-${t.format}.f32`, Buffer.from(t.f64, "base64"));
  }
  await page.evaluate(() => { globalThis.__volandDumped = undefined; });
  return count;
}

async function attachToWorkers(cdp, pageUrl, patterns) {
  const { targetInfos } = await cdp.send("Target.getTargets");
  const pageTarget = targetInfos.find((t) => t.type === "page" && t.url.startsWith(pageUrl));
  if (!pageTarget) throw new Error("page target not found");
  const { sessionId: pageSession } = await cdp.send("Target.attachToTarget", { targetId: pageTarget.targetId, flatten: true });
  const sessions = patterns.map(() => null);
  const all = new Promise((resolveAll) => {
    cdp.listeners.push((msg) => {
      if (msg.method !== "Target.attachedToTarget") return;
      patterns.forEach((pattern, i) => {
        if (!sessions[i] && pattern.test(msg.params.targetInfo.url)) sessions[i] = msg.params.sessionId;
      });
      if (sessions.every(Boolean)) resolveAll(sessions);
    });
  });
  await cdp.send("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: false, flatten: true }, pageSession);
  return Promise.race([all, sleep(10_000).then(() => { throw new Error("worker targets not found"); })]);
}

/** Every worker target - the core's pthreads too (the workers a worker
 * started) - attached; their sessions after ATTACH_SETTLE_MS. */
const ATTACH_SETTLE_MS = 3000;
async function attachToAllWorkers(cdp, pageUrl) {
  const { targetInfos } = await cdp.send("Target.getTargets");
  const pageTarget = targetInfos.find((t) => t.type === "page" && t.url.startsWith(pageUrl));
  if (!pageTarget) throw new Error("page target not found");
  const { sessionId: pageSession } = await cdp.send("Target.attachToTarget", { targetId: pageTarget.targetId, flatten: true });
  const sessions = [];
  cdp.listeners.push((msg) => {
    if (msg.method !== "Target.attachedToTarget") return;
    sessions.push({ id: msg.params.sessionId, url: msg.params.targetInfo.url });
    void cdp.send("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: false, flatten: true },
                  msg.params.sessionId).catch(() => undefined);
  });
  await cdp.send("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: false, flatten: true }, pageSession);
  await sleep(ATTACH_SETTLE_MS);
  return sessions;
}

/** Each worker's busy share of `seconds` and its top self times (waits left out). */
function workerBusy(profile, seconds, top) {
  const byId = new Map(profile.nodes.map((n) => [n.id, n]));
  const own = new Map();
  let busy = 0;
  for (let k = 0; k < profile.samples.length; k++) {
    const name = byId.get(profile.samples[k])?.callFrame?.functionName || "(anonymous)";
    /* helper_main (common/workers.c) only waits for work itself: the
     * build inlines its condition wait, so its self time is idle. */
    if (name === "(idle)" || name === "(program)" || /futex_wait|atomic_wait|cond_timedwait|^helper_main$/.test(name)) continue;
    const us = profile.timeDeltas[k] ?? 0;
    own.set(name, (own.get(name) ?? 0) + us);
    busy += us;
  }
  const names = [...own.entries()].sort((a, b) => b[1] - a[1]).slice(0, top)
    .map(([n, us]) => `${n} ${((100 * us) / (seconds * 1e6)).toFixed(1)}%`).join(", ");
  return { busy, own, line: `busy ${((100 * busy) / (seconds * 1e6)).toFixed(0)}%${names ? `: ${names}` : ""}` };
}

async function attachToCpuWorker(cdp, pageUrl) {
  const { targetInfos } = await cdp.send("Target.getTargets");
  const pageTarget = targetInfos.find((t) => t.type === "page" && t.url.startsWith(pageUrl));
  if (!pageTarget) throw new Error("page target not found");
  const { sessionId: pageSession } = await cdp.send("Target.attachToTarget", { targetId: pageTarget.targetId, flatten: true });
  const found = new Promise((resolveFound) => {
    cdp.listeners.push((msg) => {
      if (msg.method === "Target.attachedToTarget" && /cpu\.worker/.test(msg.params.targetInfo.url)) {
        resolveFound(msg.params.sessionId);
      }
    });
  });
  await cdp.send("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: false, flatten: true }, pageSession);
  return Promise.race([found, sleep(10_000).then(() => { throw new Error("CPU worker target not found"); })]);
}

/** A sampled heap profile's bytes by allocation site, largest first, and the total. A builtin
 * (subarray, push: no url) is named with its caller - which code allocates is the question. */
function allocationSites(profile) {
  const bySite = new Map();
  let total = 0;
  const walk = (node, caller) => {
    const f = node.callFrame;
    const own = `${f.functionName || "(anonymous)"} ${f.url.split("/").pop()}:${f.lineNumber + 1}`;
    const site = f.url ? own : `${f.functionName || "(builtin)"} <- ${caller}`;
    bySite.set(site, (bySite.get(site) ?? 0) + node.selfSize);
    total += node.selfSize;
    for (const child of node.children) walk(child, f.url ? own : caller);
  };
  walk(profile.head, "(root)");
  return { sites: [...bySite.entries()].sort((a, b) => b[1] - a[1]), total };
}

function summariseProfile(profile, top) {
  const byId = new Map(profile.nodes.map((n) => [n.id, n]));
  const selfUs = new Map();
  for (let i = 0; i < profile.samples.length; i++) {
    const id = profile.samples[i];
    selfUs.set(id, (selfUs.get(id) ?? 0) + (profile.timeDeltas[i] ?? 0));
  }
  const byName = new Map();
  let total = 0;
  for (const [id, us] of selfUs) {
    const frame = byId.get(id)?.callFrame;
    const file = frame?.url ? frame.url.split("/").pop() : "";
    const name = `${frame?.functionName || "(anonymous)"}${file ? `  [${file}]` : ""}`;
    byName.set(name, (byName.get(name) ?? 0) + us);
    total += us;
  }
  return [...byName.entries()].sort((a, b) => b[1] - a[1]).slice(0, top)
    .map(([name, us]) => `${((100 * us) / total).toFixed(1).padStart(5)}%  ${(us / 1000).toFixed(0).padStart(7)} ms  ${name}`);
}

/* Self time by kind of code: the core module, wasm compiled at run time
 * (the JIT's modules), JS, and V8's own buckets. */
function categoriseProfile(profile) {
  const byId = new Map(profile.nodes.map((n) => [n.id, n]));
  const totals = new Map();
  let total = 0;
  for (let i = 0; i < profile.samples.length; i++) {
    const frame = byId.get(profile.samples[i])?.callFrame;
    const us = profile.timeDeltas[i] ?? 0;
    const name = frame?.functionName ?? "";
    const url = frame?.url ?? "";
    const kind = /^\((idle|program|garbage collector)\)$/.test(name) ? name
      : url.endsWith("switch_core.wasm") ? "core wasm"
      : url.startsWith("wasm://") || (url === "" && /^(\$|wasm-function)/.test(name)) ? "run-time wasm (JIT modules)"
      : url.endsWith("switch_core.js") ? "core JS glue"
      : "other JS";
    totals.set(kind, (totals.get(kind) ?? 0) + us);
    total += us;
  }
  return [...totals.entries()].sort((a, b) => b[1] - a[1])
    .map(([kind, us]) => `${((100 * us) / total).toFixed(1).padStart(5)}%  ${kind}`);
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  /* No test browser without the GPU sentinel (tools/run-guard.mjs). */
  requireSentinel("perf.mjs");
  /* A persistent profile (--user-data-dir) keeps the page's storage (OPFS:
   * saves, save states, caches) for the next run - but storage belongs to
   * the origin, port included, so such runs share one port unless --port
   * says otherwise (a random port each time hid the last run's states). */
  if (!opts.port) opts.port = opts.userDataDir ? PROFILE_PORT : await freePort();
  if (!opts.debugPort) opts.debugPort = await freePort();
  if (opts.build) await run("npx", ["vite", "build", "--logLevel", "warn"]);
  /* A server left on the port (a run killed by its time limit kept its
   * preview) would answer instead of this one, which --strictPort makes
   * exit: the run then measured another checkout's build. */
  if (await portTaken(opts.port)) {
    throw new Error(`port ${opts.port} already has a server (a leftover vite preview?): stop it, or pass --port`);
  }
  /* Its own process group: npx starts vite as a child, and killing npx
   * alone left vite serving. */
  const preview = spawn("npx", ["vite", "preview", "--port", String(opts.port), "--strictPort"],
                        { cwd: WEB_DIR, stdio: "ignore", detached: true });
  const stopPreview = () => {
    try {
      if (preview.pid) process.kill(-preview.pid, "SIGTERM");
    } catch {
      /* already gone */
    }
  };
  /* A time limit (perl alarm), Ctrl-C or kill skips the finally below: the server goes too. */
  for (const [signal, code] of [["SIGALRM", 142], ["SIGTERM", 143], ["SIGINT", 130], ["SIGHUP", 129]]) {
    process.once(signal, () => { stopPreview(); process.exit(code); });
  }
  const baseUrl = `http://localhost:${opts.port}/`;
  const launch = {
    channel: "chromium",
    headless: !opts.headed,
    args: [...(opts.software ? SOFTWARE_GPU_ARGS : HARDWARE_GPU_ARGS), `--remote-debugging-port=${opts.debugPort}`,
           ...opts.browserArgs],
  };
  /* --user-data-dir DIR: a persistent profile, so OPFS (saves, shader
   * cache) and IndexedDB carry over between runs. */
  const { browser, pids: browserPids } = await launchGuarded("perf.mjs", () => opts.userDataDir
    ? chromium.launchPersistentContext(opts.userDataDir, { ...launch, viewport: { width: 1280, height: 800 } })
    : chromium.launch(launch));
  const browserPid = browserPids[0] ?? chromiumChildPid();
  let disarmGpuWatch = () => undefined;
  const results = { loadAvgStart: loadAverage(), phases: [], window: null };
  try {
    await waitForUrl(baseUrl, 60_000);
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
    /* A stalled or lost GPU ends the run at once: browsers killed, exit 3. */
    disarmGpuWatch = watchPageForGpuFaults(page, browserPids, stopPreview);
    page.on("console", (m) => {
      /* The configuration actually in effect, as the CPU worker logs it. */
      const backend = /backend=(\w+)/.exec(m.text());
      if (backend) results.backend = backend[1];
      const cores = /guest threads on (?:the serial scheduler|(\d+) host core)/.exec(m.text());
      if (cores) results.hostCores = cores[1] ? Number(cores[1]) : 0;
      if ((m.type() === "error" && /\[(ERROR|WARN )\]|failed|crash/i.test(m.text())) || /core: |svcBreak|shader cache/.test(m.text()))
        console.log(`  console: ${m.text()}`);
      /* Parallel guest threads' periodic timing report (docs/PARALLEL.md "Measuring"). */
      if (/\[parallel\] |\[gpu\] (stream|render targets|compute mirrors|method 0x|conditional|the GPU worker spent|a flush took|a \d+-byte record|shader \d+ patched)|GPU memory:|new GPU programs|compile on first sight|frame presented|WebGPU frame|trace (present|draw|clear|wgsl)/.test(m.text())) console.log(`  ${m.text().replace(/^\[INFO \] /, "")}`);
      if (/^\[WARN \] \[threads\]/.test(m.text())) console.log(`  ${m.text()}`);
      if (opts.logMatch && new RegExp(opts.logMatch).test(m.text())) console.log(`  log: ${m.text()}`);
    });
    /* Free-running cores (the page's default) count a burst as one slice, so
     * a recipe whose clock is slices runs in slices unless --url-params says
     * free=. With another clock the page keeps the players' default. */
    const freeParam = opts.clock === "slices" ? "free=0" : "free=title";
    const sliced = /(^|&)free=/.test(opts.urlParams) ? opts.urlParams : [opts.urlParams, freeParam].filter(Boolean).join("&");
    /* No automatic save states: they freeze the game for a moment and
     * write hundreds of MB (src/autostate.ts). */
    const params = /(^|&)autostate=/.test(sliced) ? sliced : `${sliced}&autostate=0`;
    const pageUrl = `${baseUrl}?${params}`;
    /* Page responsiveness while the game runs (the owner's "lag"): long
     * main-thread tasks, gaps between animation frames, and how late a
     * 50 ms timer fires. Reset when the measured window opens. */
    /* --fake-pads N: N idle standard gamepads in slots 1..N behind the
     * keyboard (slot 0), for local multiplayer (split screen, the
     * controller applet); "pad SLOT BUTTON MS" presses one of their buttons. */
    if (opts.fakePads > 0) {
      await page.addInitScript((count) => {
        const BUTTONS = 18; /* bindings.ts DEFAULT_PAD_BINDINGS: 0-17 */
        const AXES = 4;
        const pads = [null];
        for (let i = 1; i <= count; i++) {
          pads.push({ id: `voland-fake-pad-${i} (STANDARD GAMEPAD)`, index: i, connected: true, mapping: "standard",
                      timestamp: 0, axes: Array.from({ length: AXES }, () => 0),
                      buttons: Array.from({ length: BUTTONS }, () => ({ pressed: false, touched: false, value: 0 })) });
        }
        window.__voland_fake_pads__ = pads;
        Object.defineProperty(navigator, "getGamepads", { value: () => pads, configurable: true });
      }, opts.fakePads);
    }
    await page.addInitScript(() => {
      const RESP_TICK_MS = 50;
      const GAPS_KEPT = 20;
      const PRESENT_GAP_MS = 50;
      const PRESENT_GAPS_KEPT = 400;
      const fresh = () => ({ longTasks: 0, longTaskMs: 0, longTaskMaxMs: 0, frames: 0, frameGapMaxMs: 0, slowFrames: 0, timerLateMaxMs: 0, timerLateSumMs: 0, timerTicks: 0, gaps: [],
                             presentGaps: [], presentGapMaxMs: 0, presentGapCount: 0, presentGapSumMs: 0, startMs: performance.now(),
                             presentHistogram: [0, 0, 0, 0, 0, 0] });
      /* Frame-to-frame times, bucketed: under 24 ms (on time at 60 Hz), 24-40 (one frame missed), 40-60, 60-100, 100-250, more. */
      const PRESENT_BUCKETS_MS = [24, 40, 60, 100, 250];
      let r = fresh();
      try {
        new PerformanceObserver((list) => {
          for (const e of list.getEntries()) {
            r.longTasks++;
            r.longTaskMs += e.duration;
            r.longTaskMaxMs = Math.max(r.longTaskMaxMs, e.duration);
          }
        }).observe({ type: "longtask", buffered: false });
      } catch { /* no longtask support */ }
      let lastFrame = 0, lastPresents = -1, lastPresentAt = 0;
      const frame = (t) => {
        /* The game's own frames (the owner's "freezes every few seconds"):
         * each gap between presents over PRESENT_GAP_MS, at its time in
         * seconds from the window's start, so a periodic stall shows its
         * period. Resolution is one animation frame. */
        const presents = window.__VOLAND_DEBUG__?.presentsNow?.() ?? -1;
        if (presents >= 0 && presents !== lastPresents) {
          if (lastPresents >= 0 && lastPresentAt) {
            const gap = t - lastPresentAt;
            const bucket = PRESENT_BUCKETS_MS.findIndex((limit) => gap < limit);
            r.presentHistogram[bucket < 0 ? PRESENT_BUCKETS_MS.length : bucket]++;
            r.presentGapMaxMs = Math.max(r.presentGapMaxMs, gap);
            if (gap > PRESENT_GAP_MS) {
              r.presentGapCount++;
              r.presentGapSumMs += gap;
              if (r.presentGaps.length < PRESENT_GAPS_KEPT) r.presentGaps.push(`${((t - r.startMs) / 1000).toFixed(2)}:${gap.toFixed(0)}`);
            }
          }
          lastPresents = presents;
          lastPresentAt = t;
        }
        if (lastFrame) {
          const gap = t - lastFrame;
          r.frames++;
          r.frameGapMaxMs = Math.max(r.frameGapMaxMs, gap);
          if (gap > 50) {
            r.slowFrames++;
            /* When (wall-clock seconds), so a pause can be matched with the game's log. */
            if (r.gaps.length < GAPS_KEPT) r.gaps.push(`${((performance.timeOrigin + lastFrame) / 1000).toFixed(1)}:${gap.toFixed(0)}ms`);
          }
        }
        lastFrame = t;
        requestAnimationFrame(frame);
      };
      requestAnimationFrame(frame);
      let due = performance.now() + RESP_TICK_MS;
      setInterval(() => {
        const now = performance.now();
        const late = Math.max(0, now - due);
        r.timerTicks++;
        r.timerLateSumMs += late;
        r.timerLateMaxMs = Math.max(r.timerLateMaxMs, late);
        due = now + RESP_TICK_MS;
      }, RESP_TICK_MS);
      window.__VOLAND_RESP__ = { reset: () => { r = fresh(); }, read: () => ({ ...r }) };
    });
    await page.goto(pageUrl);
    await page.getByTestId("load-panel").waitFor({ timeout: 30_000 });
    if (opts.restoreSaves) {
      await page.getByTestId("tab-saves").click(); /* the Saves tab */
      await page.getByTestId("saves-import-input").setInputFiles(opts.restoreSaves);
      const note = page.getByTestId("saves-note");
      await note.waitFor({ timeout: 30_000 });
      console.log(`restore saves: ${await note.textContent()}`);
    }
    for (const file of opts.systemFiles ?? []) { /* "System files": the user's own console dumps */
      await page.getByTestId("system-input").setInputFiles(file);
      const note = page.getByTestId("system-result");
      /* The note sits under Settings > Advanced (folded away): attached is enough. */
      await note.filter({ hasNotText: /Adding|Scanning/ }).waitFor({ state: "attached", timeout: 60_000 });
      console.log(`system file: ${await note.textContent()}`);
    }
    if (opts.mods?.length) { /* §19: install mod folders into OPFS for the game's title (as the Mods panel does) */
      const { readFileSync, readdirSync, statSync, openSync, readSync, closeSync } = await import("node:fs");
      const header = Buffer.alloc(8);
      const fd = openSync(opts.game, "r");
      readSync(fd, header, 0, 8, 0x210);
      closeSync(fd);
      const titleId = header.readBigUInt64LE(0).toString(16).padStart(16, "0");
      for (const dir of opts.mods) {
        const files = [];
        const walk = (d, rel) => {
          for (const name of readdirSync(d).sort()) {
            const full = `${d}/${name}`;
            const r = rel ? `${rel}/${name}` : name;
            if (statSync(full).isDirectory()) walk(full, r);
            else files.push({ path: r, b64: readFileSync(full).toString("base64") });
          }
        };
        walk(dir, "");
        const modName = dir.replace(/\/+$/, "").split("/").pop();
        await page.evaluate(async ({ titleId, modName, files }) => {
          const root = await navigator.storage.getDirectory();
          const mods = await root.getDirectoryHandle("mods", { create: true });
          const title = await mods.getDirectoryHandle(titleId, { create: true });
          await title.removeEntry(modName, { recursive: true }).catch(() => undefined);
          const mod = await title.getDirectoryHandle(modName, { create: true });
          for (const f of files) {
            const parts = f.path.split("/");
            const leaf = parts.pop();
            let at = mod;
            for (const p of parts) at = await at.getDirectoryHandle(p, { create: true });
            const w = await (await at.getFileHandle(leaf, { create: true })).createWritable();
            await w.write(Uint8Array.from(atob(f.b64), (c) => c.charCodeAt(0)));
            await w.close();
          }
        }, { titleId, modName, files });
        console.log(`mod: installed ${modName} (${files.length} file(s)) for ${titleId}`);
      }
    }
    await page.getByTestId("load-input").setInputFiles(opts.game);
    const refused = page.getByTestId("load-error");
    await page.getByTestId("load-success").or(refused).first().waitFor({ timeout: 600_000 });
    if (await refused.isVisible()) throw new Error(`the game did not load: ${(await refused.innerText()).replace(/\s+/g, " ")}`);
    const worker = await (async () => {
      for (let i = 0; i < 100; i++) {
        const w = page.workers().find((x) => /cpu\.worker/.test(x.url()));
        if (w) return w;
        await sleep(100);
      }
      throw new Error("CPU worker not found");
    })();
    /* Count run-time wasm compiles (the JIT's modules) inside the CPU worker:
     * wraps WebAssembly.Module/Instance there; read back with each sample. */
    await worker.evaluate(() => {
      const g = globalThis;
      if (g.__VOLAND_WASM_COMPILES__) return;
      const stats = { modules: 0, bytes: 0, moduleMs: 0, instanceMs: 0 };
      g.__VOLAND_WASM_COMPILES__ = stats;
      const RealModule = WebAssembly.Module, RealInstance = WebAssembly.Instance;
      const ModuleProxy = new Proxy(RealModule, { construct(target, args) {
        const t = performance.now();
        const m = Reflect.construct(target, args);
        stats.moduleMs += performance.now() - t;
        stats.modules++;
        stats.bytes += args[0]?.byteLength ?? 0;
        return m;
      } });
      const InstanceProxy = new Proxy(RealInstance, { construct(target, args) {
        const t = performance.now();
        const i = Reflect.construct(target, args);
        stats.instanceMs += performance.now() - t;
        return i;
      } });
      Object.defineProperty(WebAssembly, "Module", { value: ModuleProxy, configurable: true, writable: true });
      Object.defineProperty(WebAssembly, "Instance", { value: InstanceProxy, configurable: true, writable: true });
    });
    /* Diagnostics: the worker this harness reads, and what happens if it goes. */
    worker.on("close", () => {
      console.log(`CPU worker target closed (${worker.url()}); workers now: ${page.workers().map((w) => w.url().replace(/^.*\//, "")).join(", ")}`);
      void page.getByTestId("run-state").getAttribute("data-state").then((state) => console.log(`page run state: ${state}`),
        (e) => console.log(`page unreachable: ${e instanceof Error ? e.message : String(e)}`));
    });
    page.on("crash", () => console.log("page crashed (renderer process)"));
    const sample = async () => ({
      at: Date.now(),
      cpuS: browserPid ? rendererCpuSeconds(browserPid) : 0,
      perf: await worker.evaluate(() => {
        const c = globalThis.__VOLAND_WASM_COMPILES__ ?? { modules: 0, bytes: 0, moduleMs: 0, instanceMs: 0 };
        return { ...globalThis.__VOLAND_CPU_PERF__, wasmModules: c.modules, wasmBytes: c.bytes,
                 wasmModuleMs: c.moduleMs, wasmInstanceMs: c.instanceMs,
                 /* the JIT's asynchronous compiles (WebAssembly.compile, not counted above) */
                 jitAsyncInstalled: globalThis.volandJitAsyncInstalled ?? 0,
                 jitAsyncFailed: globalThis.volandJitAsyncFailed ?? 0 };
      }),
      fps: await page.evaluate(() => window.__VOLAND_STATS__?.fps ?? 0),
      presents: (await framesNow(page)).frames,
    });
    /* The recipe clock (--clock): what --warmup-slices and --press count. */
    const progress = (s) => opts.clock === "ticks" ? s.perf.ticks : opts.clock === "presents" ? s.presents : s.perf.slices;

    /* Scripted input: press and release keys at slice counts. */
    const servicePresses = async (slices) => {
      for (const press of opts.presses) {
        if (press.state === "pending" && slices >= press.slice) {
          await page.keyboard.down(press.key);
          press.state = "down";
          console.log(`press ${press.key} at slice ${slices}`);
        } else if (press.state === "down" && slices >= press.slice + press.hold) {
          await page.keyboard.up(press.key);
          press.state = "done";
        }
      }
    };

    /* Phase profiling: one CDP profile per phase, switched at slice counts. */
    const phaseState = { cdp: null, session: "", index: -1, startSample: null, rows: [] };
    if (opts.phases.length) {
      phaseState.cdp = await Cdp.connect(opts.debugPort);
      phaseState.session = await attachToCpuWorker(phaseState.cdp, baseUrl);
      await phaseState.cdp.send("Profiler.enable", {}, phaseState.session);
      await phaseState.cdp.send("Profiler.setSamplingInterval", { interval: 1000 }, phaseState.session);
    }
    const servicePhases = async (current) => {
      if (!opts.phases.length) return;
      while (phaseState.index + 1 < opts.phases.length && current.perf.slices >= opts.phases[phaseState.index + 1].slice) {
        const { cdp, session } = phaseState;
        if (phaseState.index >= 0) {
          const { profile } = await cdp.send("Profiler.stop", {}, session);
          const phase = opts.phases[phaseState.index];
          const a = phaseState.startSample.perf, b = current.perf;
          const file = join(opts.outDir, `phase-${phase.name}-${Date.now()}.cpuprofile`);
          mkdirSync(opts.outDir, { recursive: true });
          writeFileSync(file, JSON.stringify(profile));
          const workerS = (b.sliceMs + b.yieldMs - a.sliceMs - a.yieldMs) / 1000;
          phaseState.rows.push({
            name: phase.name, from: a.slices, to: b.slices, workerS,
            wallS: (current.at - phaseState.startSample.at) / 1000,
            cpuS: current.cpuS - phaseState.startSample.cpuS,
            virtualS: (b.ticks - a.ticks) / TICKS_PER_SECOND,
            fileReads: b.fileReads - a.fileReads, fileMiB: (b.fileReadBytes - a.fileReadBytes) / 1048576,
            fileS: (b.fileReadMs - a.fileReadMs) / 1000, gpuMiB: (b.gpuBytes - a.gpuBytes) / 1048576,
            gpuStalls: b.gpuStalls - a.gpuStalls, waitS: ((b.streamWaitMs ?? 0) - (a.streamWaitMs ?? 0)) / 1000,
            chunks: (b.fileChunks ?? 0) - (a.fileChunks ?? 0), modules: b.wasmModules - a.wasmModules,
            moduleMiB: (b.wasmBytes - a.wasmBytes) / 1048576,
            compileS: (b.wasmModuleMs + b.wasmInstanceMs - a.wasmModuleMs - a.wasmInstanceMs) / 1000,
            kinds: categoriseProfile(profile), top: summariseProfile(profile, 25), file,
          });
        }
        phaseState.index++;
        phaseState.startSample = current;
        if (phaseState.index + 1 < opts.phases.length) await cdp.send("Profiler.start", {}, session);
      }
    };

    /* Warm up to a known slice count. */
    let s = await sample();
    await servicePhases(s);
    let lastPrint = 0;
    let stallWatch = { presents: s.presents, since: s.at, dumped: false };
    while (progress(s) < opts.warmupSlices) {
      const state = await page.getByTestId("run-state").getAttribute("data-state");
      if (state === "crashed" || state === "deadlock" || state === "exited") {
        /* Where every guest thread stopped, into the log, before giving up. */
        await page.evaluate(() => window.__VOLAND_DEBUG__?.dumpThreads(true));
        await sleep(2000);
        throw new Error(`run state ${state}`);
      }
      if (s.at - lastPrint > 15_000) {
        lastPrint = s.at;
        console.log(`warmup: ${s.perf.slices} slices, ${(s.perf.ticks / TICKS_PER_SECOND).toFixed(1)} s virtual, ${s.presents} frames`);
      }
      /* Frames that stop while the guest runs: every thread's state, once,
       * into the log (--log-match "\\[threads\\]" prints it). */
      if (s.presents !== stallWatch.presents) {
        stallWatch = { presents: s.presents, since: s.at, dumped: false };
      } else if (!stallWatch.dumped && s.at - stallWatch.since > STALL_DUMP_MS) {
        stallWatch = { ...stallWatch, dumped: true };
        console.log(`stall: no new frame for ${STALL_DUMP_MS / 1000} s at ${s.presents} frames; dumping threads`);
        await page.evaluate(() => window.__VOLAND_DEBUG__?.dumpThreads(true));
      }
      await servicePresses(progress(s));
      /* --shots-every N DIR: the screen every N warm-up slices (to see where a recipe goes). */
      if (opts.shotsEvery && progress(s) >= (opts.nextShot ?? opts.shotsEvery)) {
        opts.nextShot = (Math.floor(progress(s) / opts.shotsEvery) + 1) * opts.shotsEvery;
        const box = await page.getByTestId("screen").boundingBox();
        if (box) await page.screenshot({ clip: box, path: `${opts.shotsDir}/w${progress(s)}.png`, timeout: SHOT_TIMEOUT_MS });
      }
      /* --dump-targets-at SLICE DIR: every GPU render target, once (debugging). */
      if (opts.dumpTargetsAt && !opts.dumpedTargets && progress(s) >= opts.dumpTargetsAt) {
        opts.dumpedTargets = true;
        const count = await dumpTargets(page, opts.dumpTargetsDir, `s${progress(s)}`);
        console.log(`dumped ${count} render targets at ${progress(s)} into ${opts.dumpTargetsDir}`);
      }
      if (opts.mash && Date.now() - opts.mash.last >= opts.mash.every) {
        opts.mash.last = Date.now();
        await page.keyboard.down(opts.mash.key);
        await sleep(200);
        await page.keyboard.up(opts.mash.key);
      }
      await sleep(250);
      s = await sample();
      await servicePhases(s);
    }
    if (opts.drive) {
      /* Commands appended to the drive file, until "go". */
      const { readFileSync } = await import("node:fs");
      let done = 0;
      let driveProfile = null; /* "profile-start": the CDP connection and its worker sessions */
      let driveHeap = null; /* "heap-start": the CDP connection and the GPU worker's session */
      let driveAll = null; /* "profile-all-start": the CDP connection, every worker's session, the start time */
      let driveTrace = null; /* "trace-start": the browser-level CDP connection tracing */
      console.log(`drive: waiting for commands in ${opts.drive}`);
      for (;;) {
        let lines = [];
        try { lines = readFileSync(opts.drive, "utf8").split("\n").map((l) => l.trim()).filter(Boolean); } catch { /* not yet */ }
        if (done >= lines.length) { await sleep(200); continue; }
        const [cmd, arg, arg2, arg3] = lines[done].split(/\s+/);
        let note = "";
        if (cmd === "press") {
          await page.keyboard.down(arg);
          await sleep(Number(arg2 ?? 150));
          await page.keyboard.up(arg);
        } else if (cmd === "pad" || cmd === "paddown" || cmd === "padup") {
          /* paddown / padup hold a button across later commands, as keydown / keyup. */
          const [, , , hold] = lines[done].split(/\s+/);
          const setButton = (pressed) => page.evaluate(([slot, button, down]) => {
            const pad = window.__voland_fake_pads__?.[slot];
            if (!pad) return false;
            pad.buttons[button] = { pressed: down, touched: down, value: down ? 1 : 0 };
            pad.timestamp = performance.now();
            return true;
          }, [Number(arg), Number(arg2), pressed]);
          if (!(await setButton(cmd !== "padup"))) note = `no fake pad in slot ${arg} (--fake-pads)`;
          if (cmd === "pad") {
            await sleep(Number(hold ?? 150));
            await setButton(false);
          }
        } else if (cmd === "padaxis") {
          /* padaxis SLOT AXIS VALUE: a --fake-pads stick axis (standard mapping: 0/1 left x/y, 2/3 right x/y;
           * -1..1, y down positive), held until set again. */
          const [, , , value] = lines[done].split(/\s+/);
          const ok = await page.evaluate(([slot, axis, v]) => {
            const pad = window.__voland_fake_pads__?.[slot];
            if (!pad || axis < 0 || axis >= pad.axes.length) return false;
            pad.axes[axis] = v;
            pad.timestamp = performance.now();
            return true;
          }, [Number(arg), Number(arg2), Number(value ?? 0)]);
          if (!ok) note = `no fake pad axis ${arg2} in slot ${arg} (--fake-pads)`;
        } else if (cmd === "keydown") {
          await page.keyboard.down(arg); /* held across later commands (a measure while driving) */
        } else if (cmd === "keyup") {
          await page.keyboard.up(arg);
        } else if (cmd === "shot") {
          await screenShot(page, arg);
        } else if (cmd === "sleep") {
          await sleep(Number(arg));
        } else if (cmd === "threads") {
          await page.evaluate(() => window.__VOLAND_DEBUG__?.dumpThreads(true));
          await sleep(500);
        } else if (cmd === "measure") {
          const before = await sample();
          await page.evaluate(() => window.__VOLAND_RESP__?.reset());
          await page.evaluate(() => globalThis.__volandDebug?.shownFrames?.(true));
          const startedAt = Date.now();
          const counted = await countFrames(page, Number(arg) * 1000, sleep);
          const after = await sample();
          const wall = (Date.now() - startedAt) / 1000;
          const virtual = (after.perf.ticks - before.perf.ticks) / TICKS_PER_SECOND;
          const gaps = await page.evaluate(() => window.__VOLAND_RESP__?.read() ?? null);
          const gpuRunMs = (after.perf.gpuRunMs ?? 0) - (before.perf.gpuRunMs ?? 0); /* 0: synchronous GPU, or an older core */
          note = `fps ${counted.fps.toFixed(2)} virtual ${(100 * virtual / wall).toFixed(1)}% of real time` +
                 (gpuRunMs > 0 ? ` | GPU thread busy ${(gpuRunMs / (10 * wall)).toFixed(0)}%` : "") +
                 (gaps ? ` | frame gaps > 50 ms: ${gaps.presentGapCount} (max ${gaps.presentGapMaxMs.toFixed(0)} ms)` +
                         ` | frame times <24/24-40/40-60/60-100/100-250/250+ ms: ${gaps.presentHistogram.join("/")}` : "");
          if (gaps?.presentGaps.length) console.log(`  frame gaps (s:ms): ${gaps.presentGaps.join(" ")}`);
          /* The frames the screen showed (the GPU worker's ticks), next to the game's own above. */
          const shown = await page.evaluate(() => globalThis.__volandDebug?.shownFrames?.(false) ?? null);
          if (shown) console.log(`  ${shown}`);
        } else if (cmd === "cheat") {
          const name = lines[done].slice(cmd.length).trim();
          const box = page.locator(".voland-cheats label", { hasText: name }).first().locator("input");
          await box.check();
          note = (await box.isChecked()) ? "on" : "off";
        } else if (cmd === "cpuspeed") {
          await page.evaluate((percent) => window.__VOLAND_DEBUG__?.setCpuSpeed(percent), Number(arg));
        } else if (cmd === "slices") {
          /* Guest progress rather than wall time: the same point in the game
           * whatever the host's speed. */
          const until = (await sample()).perf.slices + Number(arg);
          while ((await sample()).perf.slices < until) await sleep(100);
        } else if (cmd === "presents") {
          /* N more presented frames: game logic that steps once a frame (a
           * key held across "keydown" / "presents N" / "keyup" walks the
           * same distance at any host speed). */
          const presented = async () => (await framesNow(page)).frames;
          const until = (await presented()) + Number(arg);
          while ((await presented()) < until) await sleep(20);
        } else if (cmd === "select") {
          /* Settings sit on the Settings tab, which another tab hides in
           * play: waiting for a hidden control hung the drive until its
           * alarm. Open the tab, give up after 10 s, and take focus off the
           * control so later key presses reach the game. */
          const control = page.getByTestId(arg).locator("select");
          if (!(await control.isVisible())) await page.getByTestId("tab-settings").click();
          await control.selectOption(arg2 ?? "", { timeout: 10000 });
          await page.evaluate(() => (document.activeElement instanceof HTMLElement ? document.activeElement.blur() : undefined));
        } else if (cmd === "click") {
          try { await page.getByTestId(arg).first().click({ timeout: DRIVE_CLICK_TIMEOUT_MS }); } catch (e) { note = driveFailure(e); }
        } else if (cmd === "type") {
          /* type TEXT: answers the game's keyboard (ui/TextInputDialog.tsx); no TEXT cancels it. */
          const text = lines[done].slice(cmd.length).trim();
          try {
            if (text) await page.getByTestId("text-input-field").fill(text, { timeout: DRIVE_CLICK_TIMEOUT_MS });
            await page.getByTestId(text ? "text-input-ok" : "text-input-cancel").click({ timeout: DRIVE_CLICK_TIMEOUT_MS });
          } catch (e) {
            note = driveFailure(e);
          }
        } else if (cmd === "motion") {
          /* motion DX DY MS: right button held on the screen (mouse motion =
           * the gyro, src/input/motion.ts), the mouse moved DX, DY pixels in
           * even steps over MS milliseconds, then released. */
          const box = await page.getByTestId("screen").boundingBox();
          if (box) {
            const steps = Math.max(1, Math.round(Number(arg3 ?? 500) / 16));
            let x = box.x + box.width / 2, y = box.y + box.height / 2;
            await page.mouse.move(x, y);
            await page.mouse.down({ button: "right" });
            for (let i = 0; i < steps; i++) {
              x += Number(arg ?? 0) / steps; y += Number(arg2 ?? 0) / steps;
              await page.mouse.move(x, y);
              await page.waitForTimeout(16);
            }
            await page.mouse.up({ button: "right" });
          }
        } else if (cmd === "upload") {
          /* upload TESTID FILE: FILE into that file input (an amiibo dump, say). */
          await page.getByTestId(arg).first().setInputFiles(arg2 ?? "");
        } else if (cmd === "export-saves") {
          /* The Saves panel's backup, written to FILE (to edit or restore later). */
          try {
            await page.getByTestId("tab-saves").click({ timeout: DRIVE_CLICK_TIMEOUT_MS });
            /* With nothing stored the panel says so instead of downloading. */
            const none = page.getByTestId("saves-note").filter({ hasText: "No game saves" });
            const [outcome] = await Promise.all([
              Promise.race([page.waitForEvent("download"), none.waitFor().then(() => null)]),
              page.getByTestId("saves-export").click(),
            ]);
            if (outcome) await outcome.saveAs(arg);
            note = outcome ? arg : "no game saves stored";
          } catch (e) {
            note = driveFailure(e); /* a dialog in front, say: the run goes on */
          }
        } else if (cmd === "status") {
          note = (await page.getByTestId(arg).first().textContent().catch(() => "")) ?? "";
        } else if (cmd === "gpueval") {
          /* gpueval EXPR: an expression in the GPU worker (diagnostics). */
          const gw = page.workers().find((w) => /gpu\.worker/.test(w.url()));
          note = gw ? String(await gw.evaluate(async (expr) => { try { return String(await (0, eval)(expr)); } catch (e) { return `throws ${e}`; } },
            lines[done].slice(cmd.length).trim())).slice(0, 300) : "no GPU worker";
        } else if (cmd === "eval") {
          /* eval EXPR: a page expression's value (diagnostics, e.g. document.activeElement?.outerHTML). */
          note = String(await page.evaluate((expr) => { try { return String((0, eval)(expr)); } catch (e) { return `throws ${e}`; } }, lines[done].slice(cmd.length).trim())).slice(0, 300);
        } else if (cmd === "evalfile") { /* evalfile FILE EXPR - the whole value, to FILE */
          const text = String(await page.evaluate((expr) => { try { return (0, eval)(expr); } catch (e) { return `throws ${e}`; } }, lines[done].slice(cmd.length).trim().slice(arg.length).trim()));
          writeFileSync(arg, text);
          note = `${text.length} chars`;
        } else if (cmd === "dom") {
          writeFileSync(arg, await page.content());
        } else if (cmd === "pageshot") {
          await page.screenshot({ path: arg, fullPage: true, timeout: SHOT_TIMEOUT_MS });
        } else if (cmd === "nanscan") {
          /* nanscan: render targets holding NaN or infinite texels (diagnostics). */
          note = await page.evaluate(() => globalThis.__volandDebug.nanScan());
        } else if (cmd === "gpurecord") {
          const r = await recordGpu(page, arg, Number(arg2 ?? "6"));
          note = `${(r.bytes / 1048576).toFixed(0)} MiB${r.error ? ` (${r.error})` : ""}`;
        } else if (cmd === "targets") {
          note = `${await dumpTargets(page, arg, arg2 ?? "t", arg3 === undefined ? undefined : Number(arg3))} render targets`;
        } else if (cmd === "stats") {
          const now = await sample();
          /* Totals since load, so two "stats" bracket a stall: game-file
           * reads, the producer's waits on the GPU worker (a full ring, the
           * GPU thread's lock, times it was too far behind) and time
           * between bursts. */
          note = `slices ${now.perf.slices} virtual ${(now.perf.ticks / TICKS_PER_SECOND).toFixed(1)} s presents ${now.presents} ` +
                 `files ${now.perf.fileReads} reads ${(now.perf.fileReadBytes / 1048576).toFixed(0)} MiB ${(now.perf.fileReadMs / 1000).toFixed(1)} s ` +
                 `gpu waits ${now.perf.gpuStalls} ${((now.perf.streamWaitMs ?? 0) / 1000).toFixed(1)} s lock ${((now.perf.gpuLockMs ?? 0) / 1000).toFixed(1)} s ` +
                 `behind ${now.perf.gpuLatencyStalls ?? 0} yield ${(now.perf.yieldMs / 1000).toFixed(1)} s fps ${now.fps}`;
        } else if (cmd === "profile-start") {
          /* profile-start ... profile-stop: the CPU and GPU workers sampled
           * between the two, e.g. around the "press" that spans a load. */
          try {
            if (!driveProfile) {
              const cdp = await Cdp.connect(opts.debugPort);
              driveProfile = { cdp, sessions: await attachToWorkers(cdp, baseUrl, [/cpu\.worker/, /gpu\.worker/]) };
            }
            for (const session of driveProfile.sessions) {
              await driveProfile.cdp.send("Profiler.enable", {}, session);
              await driveProfile.cdp.send("Profiler.setSamplingInterval", { interval: DRIVE_PROFILE_INTERVAL_US }, session);
              await driveProfile.cdp.send("Profiler.start", {}, session);
            }
          } catch (e) {
            note = `failed: ${e}`; /* the run goes on unprofiled */
          }
        } else if (cmd === "profile-all-start") {
          /* profile-all-start ... profile-all-stop: every worker (the core's
           * pthreads too: guest cores, the GPU thread) sampled in between. */
          try {
            if (!driveAll) {
              const cdp = await Cdp.connect(opts.debugPort);
              driveAll = { cdp, sessions: await attachToAllWorkers(cdp, baseUrl), from: 0 };
            }
            for (const session of driveAll.sessions) {
              await driveAll.cdp.send("Profiler.enable", {}, session.id);
              await driveAll.cdp.send("Profiler.setSamplingInterval", { interval: DRIVE_PROFILE_INTERVAL_US }, session.id);
              await driveAll.cdp.send("Profiler.start", {}, session.id);
            }
            driveAll.from = Date.now();
          } catch (e) {
            note = `failed: ${e}`;
          }
        } else if (cmd === "profile-all-stop" && driveAll) {
          mkdirSync(opts.outDir, { recursive: true });
          const seconds = (Date.now() - driveAll.from) / 1000;
          console.log(`drive: every worker over ${seconds.toFixed(1)} s (self time; profiles in ${opts.outDir}):`);
          for (const [i, session] of driveAll.sessions.entries()) {
            const { profile } = await driveAll.cdp.send("Profiler.stop", {}, session.id);
            writeFileSync(join(opts.outDir, `drive-${done + 1}-worker-${i}.cpuprofile`), JSON.stringify(profile));
            console.log(`  worker ${i} (${session.url.split("/").pop()}): ${workerBusy(profile, seconds, DRIVE_PROFILE_TOP).line}`);
          }
        } else if (cmd === "trace-start") {
          /* trace-start ... trace-stop FILE: a Chrome trace of every process (the GPU process's
           * Dawn and command-buffer work too) - what a stall outside the page's workers is.
           * Over the debug port: a persistent context (--user-data-dir) has no browser session. */
          driveTrace = await Cdp.connect(opts.debugPort);
          await driveTrace.send("Tracing.start", { transferMode: "ReturnAsStream", traceConfig: { includedCategories: TRACE_CATEGORIES } });
        } else if (cmd === "trace-stop" && driveTrace) {
          const cdp = driveTrace;
          const complete = new Promise((resolve) => cdp.listeners.push((msg) => {
            if (msg.method === "Tracing.tracingComplete") resolve(msg.params);
          }));
          await cdp.send("Tracing.end");
          const { stream } = await complete;
          const parts = [];
          for (;;) {
            const chunk = await cdp.send("IO.read", { handle: stream });
            parts.push(chunk.base64Encoded ? Buffer.from(chunk.data, "base64").toString() : chunk.data);
            if (chunk.eof) break;
          }
          await cdp.send("IO.close", { handle: stream });
          writeFileSync(arg, parts.join(""));
          cdp.close();
          driveTrace = null;
          note = `${(parts.reduce((n, p) => n + p.length, 0) / 1048576).toFixed(0)} MiB`;
        } else if (cmd === "heap-start") {
          /* heap-start ... heap-live: the GPU worker's allocations sampled in between that are still
           * alive at heap-live (collected ones left out) - what a leak keeps, by allocation site. */
          try {
            driveHeap ??= await (async () => {
              const cdp = await Cdp.connect(opts.debugPort);
              const [session] = await attachToWorkers(cdp, baseUrl, [/gpu\.worker/]);
              return { cdp, session };
            })();
            await driveHeap.cdp.send("HeapProfiler.enable", {}, driveHeap.session);
            await driveHeap.cdp.send("HeapProfiler.startSampling", { samplingInterval: HEAP_LIVE_SAMPLING_BYTES, includeObjectsCollectedByMajorGC: false,
                                                                     includeObjectsCollectedByMinorGC: false }, driveHeap.session);
          } catch (e) {
            note = `failed: ${e}`;
          }
        } else if (cmd === "heap-live" && driveHeap) {
          const usage = await driveHeap.cdp.send("Runtime.getHeapUsage", {}, driveHeap.session);
          const { profile } = await driveHeap.cdp.send("HeapProfiler.getSamplingProfile", {}, driveHeap.session);
          const { sites, total } = allocationSites(profile);
          console.log(`drive: GPU worker heap ${(usage.usedSize / 1048576).toFixed(0)} of ${(usage.totalSize / 1048576).toFixed(0)} MiB; ` +
                      `${(total / 1048576).toFixed(0)} MiB sampled since heap-start still alive, by site:`);
          for (const [site, bytes] of sites.slice(0, HEAP_LIVE_TOP))
            console.log(`  ${(bytes / 1048576).toFixed(1).padStart(7)} MiB  ${site}`);
        } else if (cmd === "profile-stop" && driveProfile) {
          mkdirSync(opts.outDir, { recursive: true });
          for (const [i, worker] of ["cpu", "gpu"].entries()) {
            const { profile } = await driveProfile.cdp.send("Profiler.stop", {}, driveProfile.sessions[i]);
            const file = join(opts.outDir, `drive-${done + 1}-${worker}-worker.cpuprofile`);
            writeFileSync(file, JSON.stringify(profile));
            console.log(`drive: ${worker} worker profile (self time), saved to ${file}:`);
            for (const line of summariseProfile(profile, DRIVE_PROFILE_TOP)) console.log(`  ${line}`);
          }
        }
        done++;
        console.log(`drive: ${done} done ${lines[done - 1]} ${note}`);
        if (cmd === "go") {
          driveProfile?.cdp.close();
          driveAll?.cdp.close();
          driveHeap?.cdp.close();
          break;
        }
      }
      s = await sample();
    }
    const warm = s;
    {
      /* Responsiveness through boot and loading, then the window's own. */
      const boot = await page.evaluate(() => window.__VOLAND_RESP__?.read() ?? null);
      if (boot) console.log(`warmup page: ${boot.longTasks} long tasks (${boot.longTaskMs.toFixed(0)} ms, max ${boot.longTaskMaxMs.toFixed(0)} ms); ` +
                            `${boot.slowFrames} rAF gaps > 50 ms (max ${boot.frameGapMaxMs.toFixed(0)} ms); timer late max ${boot.timerLateMaxMs.toFixed(0)} ms` +
                            (boot.gaps.length ? `\n  gaps (start:length): ${boot.gaps.join(" ")}` : ""));
      await page.evaluate(() => window.__VOLAND_RESP__?.reset());
    }
    if (opts.phases.length) {
      phaseState.cdp.close();
      results.phases = phaseState.rows.map(({ kinds, top, ...row }) => row);
      console.log("");
      console.log("phase       slices                 worker s   wall s   CPU s  virtual s  file reads (MiB, s)     GPU MiB  stalls (s)  wasm modules (MiB, s)  new chunks");
      for (const r of phaseState.rows) {
        console.log(`${r.name.padEnd(10)}  ${String(r.from).padStart(8)}-${String(r.to).padEnd(9)}  ${r.workerS.toFixed(1).padStart(9)}  ${r.wallS.toFixed(1).padStart(7)}  ${r.cpuS.toFixed(1).padStart(6)}` +
                    `  ${r.virtualS.toFixed(1).padStart(9)}  ${String(r.fileReads).padStart(6)} (${r.fileMiB.toFixed(0)}, ${r.fileS.toFixed(1)})`.padEnd(26) +
                    `  ${r.gpuMiB.toFixed(0).padStart(8)}  ${String(r.gpuStalls).padStart(6)} (${r.waitS.toFixed(1)})  ${String(r.modules).padStart(6)} (${r.moduleMiB.toFixed(1)}, ${r.compileS.toFixed(1)})  ${String(r.chunks).padStart(6)}`);
      }
      for (const r of phaseState.rows) {
        console.log(`\n[${r.name}] profile (${r.file}):`);
        for (const line of r.kinds) console.log(`  ${line}`);
        for (const line of r.top) console.log(`    ${line}`);
      }
    }
    const warmupWallS = (warm.perf.sliceMs + warm.perf.yieldMs) / 1000;
    console.log(`warmup done: ${warm.perf.slices} slices in ${warmupWallS.toFixed(1)} s worker time ` +
                `(${(warm.perf.slices / warmupWallS).toFixed(0)} slices/s)`);

    const fpsSamples = [];
    let dumpedAfterCrash = false;
    for (let t = 0; t < opts.seconds; t++) {
      for (let q = 0; q < 4; q++) {
        await sleep(250);
        if (opts.presses.length) await servicePresses(progress(await sample()));
      }
      /* A crash while measuring: where every thread stopped, with frames
       * (logged as [threads] lines), once. */
      if (!dumpedAfterCrash && (await page.getByTestId("run-state").getAttribute("data-state")) === "crashed") {
        dumpedAfterCrash = true;
        await page.evaluate(() => window.__VOLAND_DEBUG__?.dumpThreads(true));
      }
      fpsSamples.push(await page.evaluate(() => window.__VOLAND_STATS__?.fps ?? 0));
    }
    const end = await sample();
    /* --memory-dump FILE: a detailed memory-infra trace of every process
     * (which allocators hold the GPU process's memory, for instance). */
    if (opts.memoryDump && typeof browser.newBrowserCDPSession === "function") {
      const cdp = await browser.newBrowserCDPSession();
      const complete = new Promise((resolve) => cdp.once("Tracing.tracingComplete", resolve));
      await cdp.send("Tracing.start", {
        transferMode: "ReturnAsStream",
        traceConfig: { includedCategories: ["disabled-by-default-memory-infra"], memoryDumpConfig: { triggers: [] } },
      });
      await cdp.send("Tracing.requestMemoryDump", { deterministic: true, levelOfDetail: "detailed" });
      await cdp.send("Tracing.end");
      const { stream } = await complete;
      const parts = [];
      for (;;) {
        const chunk = await cdp.send("IO.read", { handle: stream });
        parts.push(chunk.base64Encoded ? Buffer.from(chunk.data, "base64").toString() : chunk.data);
        if (chunk.eof) break;
      }
      await cdp.send("IO.close", { handle: stream });
      writeFileSync(opts.memoryDump, parts.join(""));
      console.log(`memory dump: ${opts.memoryDump}`);
    }
    if (opts.shot) await screenShot(page, opts.shot);
    const d = (k) => end.perf[k] - warm.perf[k];
    const wallMs = end.at - warm.at;
    const wallS = wallMs / 1000;
    const pct = (ms) => `${((100 * ms) / wallMs).toFixed(1)}%`;
    const fpsAvg = fpsSamples.reduce((a, b) => a + b, 0) / Math.max(1, fpsSamples.length);
    console.log("");
    console.log(`measured ${wallS.toFixed(1)} s from slice ${warm.perf.slices}:`);
    console.log(`  slices/s        ${(d("slices") / wallS).toFixed(0)}`);
    console.log(`  ticks/s         ${(d("ticks") / wallS / 1e6).toFixed(2)} M  (${((100 * d("ticks")) / wallS / TICKS_PER_SECOND).toFixed(1)}% of real time)`);
    console.log(`  SVCs/s          ${(d("svcs") / wallS).toFixed(0)}`);
    console.log(`  fps             ${fpsAvg.toFixed(2)}  [${fpsSamples.join(" ")}]`);
    console.log(`  in run_slice    ${pct(d("sliceMs"))}`);
    console.log(`    file reads    ${pct(d("fileReadMs"))}  (${d("fileReads")} reads, ${(d("fileReadBytes") / 1048576).toFixed(1)} MiB)`);
    console.log(`  yielding        ${pct(d("yieldMs"))}  (${d("bursts")} bursts)`);
    console.log(`  stream waits    ${(d("streamWaitMs") / 1000).toFixed(1)} s`);
    console.log(`  GPU stalls      ${d("gpuStalls")}  (${(d("gpuBytes") / 1048576 / wallS).toFixed(1)} MiB/s streamed)`);
    console.log(`  GPU lock waits  ${(d("gpuLockMs") / 1000).toFixed(2)} s; latency stalls ${d("gpuLatencyStalls")}`);
    console.log(`  JIT             ${d("jitCompiled")} regions compiled (${(d("jitInstallMs") / 1000).toFixed(2)} s installing), ` +
                `${d("jitEvicted")} evicted (${d("jitTrimmed")} trimmed), ${d("jitGenerations")} generations, ${d("jitStale")} stale`);
    const cpuS = end.cpuS - warm.cpuS;
    console.log(`  CPU s           ${cpuS.toFixed(1)} (${(cpuS / Math.max(1e-9, d("ticks") / TICKS_PER_SECOND)).toFixed(2)} CPU s per virtual s)`);
    const resp = await page.evaluate(() => window.__VOLAND_RESP__?.read() ?? null);
    if (resp) {
      console.log(`  page            ${resp.longTasks} long tasks (${resp.longTaskMs.toFixed(0)} ms, max ${resp.longTaskMaxMs.toFixed(0)} ms); ` +
                  `${(resp.frames / wallS).toFixed(1)} rAF/s, ${resp.slowFrames} gaps > 50 ms (max ${resp.frameGapMaxMs.toFixed(0)} ms); ` +
                  `timer late avg ${(resp.timerLateSumMs / Math.max(1, resp.timerTicks)).toFixed(1)} ms, max ${resp.timerLateMaxMs.toFixed(0)} ms`);
      console.log(`  frame gaps      ${resp.presentGapCount} gaps > 50 ms between presented frames (${resp.presentGapSumMs.toFixed(0)} ms in all, ` +
                  `max ${resp.presentGapMaxMs.toFixed(0)} ms)` + (resp.presentGaps.length ? `\n  frame gaps (s:ms): ${resp.presentGaps.join(" ")}` : ""));
      results.responsiveness = resp;
    }
    results.window = {
      fromSlice: warm.perf.slices, wallS, cpuS, slicesPerS: d("slices") / wallS, ticksPerS: d("ticks") / wallS,
      virtualS: d("ticks") / TICKS_PER_SECOND, fps: fpsAvg, wasmModules: d("wasmModules"),
    };
    results.warmupWorkerS = warmupWallS;
    console.log(`RESULT slices_per_s=${(d("slices") / wallS).toFixed(0)} ticks_per_s=${(d("ticks") / wallS).toFixed(0)} fps=${fpsAvg.toFixed(2)}`);
    {
      const finalPerf = (await sample()).perf;
      console.log(`JIT async compiles: ${finalPerf.jitAsyncInstalled} installed, ${finalPerf.jitAsyncFailed} failed`);
      if (finalPerf.render) {
        const r = finalPerf.render;
        console.log(`renderer: ${r.gpuDraws} GPU draws, ${r.untranslatedGpuDraws} untranslated (${(100 * r.untranslatedGpuDraws / Math.max(1, r.gpuDraws)).toFixed(1)}%), ` +
                    `${r.translatedShaders} shaders, ${r.draws} reference draws, ${r.presents} presents`);
      }
      if (opts.expectJitAsync && (finalPerf.jitAsyncInstalled === 0 || finalPerf.jitAsyncFailed > 0)) {
        console.error("FAIL: --expect-jit-async: the JIT's asynchronous compiles did not install cleanly");
        process.exitCode = 1;
      }
    }

    if (opts.alloc > 0) {
      const cdp = await Cdp.connect(opts.debugPort);
      try {
        const [gpuSession] = await attachToWorkers(cdp, baseUrl, [/gpu\.worker/]);
        await cdp.send("HeapProfiler.enable", {}, gpuSession);
        await cdp.send("HeapProfiler.startSampling", { samplingInterval: ALLOC_SAMPLING_BYTES, includeObjectsCollectedByMajorGC: true, includeObjectsCollectedByMinorGC: true }, gpuSession);
        await sleep(opts.alloc * 1000);
        const { profile } = await cdp.send("HeapProfiler.stopSampling", {}, gpuSession);
        const { sites, total } = allocationSites(profile);
        console.log(`\nGPU worker allocations (${opts.alloc} s, sampled; ${(total / 1048576).toFixed(0)} MiB sampled, collected included):`);
        for (const [site, bytes] of sites.slice(0, 25))
          console.log(`  ${((100 * bytes) / Math.max(total, 1)).toFixed(1).padStart(5)}%  ${site}`);
      } finally {
        cdp.close();
      }
    }

    if (opts.profile > 0 && opts.profileAll) {
      /* Every worker target (the pthreads too), sampled together. */
      const cdp = await Cdp.connect(opts.debugPort);
      try {
        const sessions = await attachToAllWorkers(cdp, baseUrl);
        for (const s of sessions) {
          await cdp.send("Profiler.enable", {}, s.id);
          await cdp.send("Profiler.setSamplingInterval", { interval: 1000 }, s.id);
          await cdp.send("Profiler.start", {}, s.id);
        }
        await sleep(opts.profile * 1000);
        const merged = new Map();
        let total = 0;
        const perWorker = []; /* each worker's busy share and top functions: a saturated thread shows here */
        mkdirSync(opts.outDir, { recursive: true });
        for (const [i, s] of sessions.entries()) {
          const { profile } = await cdp.send("Profiler.stop", {}, s.id);
          writeFileSync(join(opts.outDir, `worker-${i}-${Date.now()}.cpuprofile`), JSON.stringify(profile));
          const { busy, own, line } = workerBusy(profile, opts.profile, opts.profileTop ?? PROFILE_ALL_TOP);
          for (const [name, us] of own) merged.set(name, (merged.get(name) ?? 0) + us);
          total += busy;
          perWorker.push(`  worker ${i} (${s.url.split("/").pop()}): ${line}`);
        }
        console.log(`\nPer worker (${opts.profile} s):`);
        for (const line of perWorker) console.log(line);
        console.log(`\nAll ${sessions.length} workers (${opts.profile} s, busy self time, waits left out):`);
        for (const [name, us] of [...merged.entries()].sort((a, b) => b[1] - a[1]).slice(0, 40))
          console.log(`  ${((100 * us) / total).toFixed(1).padStart(5)}%  ${(us / 1000).toFixed(0).padStart(7)} ms  ${name}`);
      } finally {
        cdp.close();
      }
    } else if (opts.profile > 0) {
      const cdp = await Cdp.connect(opts.debugPort);
      try {
        /* The GPU worker runs beside the CPU worker: sampled at the same time. */
        const [session, gpuSession] = await attachToWorkers(cdp, baseUrl, [/cpu\.worker/, /gpu\.worker/]);
        for (const s of [session, gpuSession]) {
          await cdp.send("Profiler.enable", {}, s);
          await cdp.send("Profiler.setSamplingInterval", { interval: 500 }, s);
          await cdp.send("Profiler.start", {}, s);
        }
        await sleep(opts.profile * 1000);
        const { profile } = await cdp.send("Profiler.stop", {}, session);
        const { profile: gpuProfile } = await cdp.send("Profiler.stop", {}, gpuSession);
        const gpuFile = join(opts.outDir, `gpu-worker-${Date.now()}.cpuprofile`);
        mkdirSync(opts.outDir, { recursive: true });
        writeFileSync(gpuFile, JSON.stringify(gpuProfile));
        console.log(`\nGPU worker profile (${opts.profile} s, self time), saved to ${gpuFile}:`);
        for (const line of summariseProfile(gpuProfile, 15)) console.log(`  ${line}`);
        mkdirSync(opts.outDir, { recursive: true });
        const file = join(opts.outDir, `cpu-worker-${Date.now()}.cpuprofile`);
        writeFileSync(file, JSON.stringify(profile));
        console.log(`\nCPU worker profile (${opts.profile} s, self time), saved to ${file}:`);
        for (const line of categoriseProfile(profile)) console.log(`  ${line}`);
        console.log("");
        for (const line of summariseProfile(profile, 30)) console.log(`  ${line}`);
      } finally {
        cdp.close();
      }
    }
    results.loadAvgEnd = loadAverage();
    if (opts.json) writeFileSync(opts.json, JSON.stringify(results, null, 2));
  } finally {
    /* A crashed browser can leave close() waiting forever (a run then sat
     * until its time limit): give it a while, then go on. */
    disarmGpuWatch();
    await Promise.race([browser.close().catch(() => undefined), sleep(BROWSER_CLOSE_WAIT_MS)]);
    stopPreview();
  }
}

main().catch((e) => {
  console.error(e instanceof Error ? e.stack : e);
  process.exit(1);
});

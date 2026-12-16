/**
 * run-guard.mjs - every tool that starts a test browser goes through this.
 *
 * On 2026-12-04 a test page went on submitting work to the owner's M1 for
 * about ten minutes after its GPU faulted (`pkill -f` had failed quietly),
 * WindowServer hung in the GPU driver, and the owner lost their whole
 * desktop session. Three layers keep that from happening again:
 *
 *   1. requireSentinel(): on macOS no test browser starts unless
 *      gpu-sentinel.sh is running (it is started here if not) and has not
 *      tripped. The sentinel stops every test browser on the kernel's first
 *      GPU-restart message.
 *   2. guardBrowsers(): a detached reaper per browser kills its whole
 *      process group when this node process ends for any reason (a crash,
 *      SIGKILL, a closed terminal), and SIGINT/SIGTERM/SIGHUP stop the
 *      browsers before exiting.
 *   3. watchPageForGpuFaults(): the page's own device watchdog
 *      (workers/device-watchdog.ts) logs a stalled or lost GPU; on that line
 *      or a page crash the browsers are killed at once and the run fails.
 *
 * Browsers are killed by verified PID and process group (Playwright starts
 * Chrome as a group leader; its GPU and renderer helpers share the group),
 * never by name.
 */
import { execFileSync, spawn, spawnSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const SENTINEL = join(dirname(fileURLToPath(import.meta.url)), "gpu-sentinel.sh");
const TEST_BROWSER_PATH = process.env.VOLAND_TEST_BROWSER_PATH ?? "/Library/Caches/ms-playwright/";
const SENTINEL_TRIPPED = 2;
const SENTINEL_NOT_RUNNING = 1;
const EXIT_GPU_FAULT = 3;
const EXIT_REFUSED = 4;
const TERM_GRACE_MS = 2000;
const CLOSE_GRACE_MS = 5000;
const CRASH_HELPER = "/chrome_crashpad_handler";
const REAPER_POLL_S = 1;

/** Page log lines that mean the GPU stopped: stop the browser now. */
export const GPU_FAULT_LINE = /\[gpu\] the GPU stopped running work|WebGPU device lost \((?!destroyed)/;

/** Refuses to go on (exits) unless the GPU sentinel runs and has not tripped. */
export function requireSentinel(tool) {
  if (process.platform !== "darwin") return;
  const status = spawnSync(SENTINEL, ["status"], { encoding: "utf8" });
  if (status.status === SENTINEL_TRIPPED) {
    console.error(`${tool}: REFUSED - the GPU sentinel tripped (macOS reported a GPU fault):\n${status.stdout}` +
      `Find out why first (~/.voland-sentinel/log), then: ${SENTINEL} clear`);
    process.exit(EXIT_REFUSED);
  }
  if (status.status === SENTINEL_NOT_RUNNING) {
    const start = spawnSync(SENTINEL, ["start"], { encoding: "utf8" });
    if (start.status !== 0) {
      console.error(`${tool}: REFUSED - the GPU sentinel would not start: ${start.stdout}${start.stderr}`);
      process.exit(EXIT_REFUSED);
    }
    console.log(start.stdout.trim());
  } else if (status.status !== 0) {
    console.error(`${tool}: REFUSED - gpu-sentinel.sh status failed: ${status.stdout}${status.stderr}`);
    process.exit(EXIT_REFUSED);
  }
}

function processTable() {
  const out = execFileSync("ps", ["-A", "-o", "pid=,ppid=,comm="], { encoding: "utf8", maxBuffer: 64 << 20 });
  return out.split("\n").flatMap((line) => {
    const m = /^\s*(\d+)\s+(\d+)\s+(.*)$/.exec(line);
    return m ? [{ pid: Number(m[1]), ppid: Number(m[2]), exe: m[3] }] : [];
  });
}

const isTestBrowser = (exe) => exe.startsWith("/") && exe.includes(TEST_BROWSER_PATH);

/** The test browsers this process started (main processes, not helpers). */
export function testBrowserPids() {
  return processTable().filter((p) => p.ppid === process.pid && isTestBrowser(p.exe)).map((p) => p.pid);
}

/** The test browsers' crash reporters: Chrome starts them detached. */
function crashHelperPids() {
  return processTable().filter((p) => p.ppid === 1 && isTestBrowser(p.exe) && p.exe.endsWith(CRASH_HELPER)).map((p) => p.pid);
}

function stopCrashHelpers(pids) {
  const live = new Set(crashHelperPids());
  for (const pid of pids) {
    if (!live.has(pid)) continue;
    try { process.kill(pid, "SIGTERM"); } catch { /* gone */ }
  }
}

const guarded = new Set();
let signalsHooked = false;

/** Kills the browsers' process groups now: TERM, then KILL, then checks. */
export function stopBrowsers(pids, why) {
  const live = () => {
    const table = processTable();
    return pids.filter((pid) => table.some((p) => p.pid === pid && isTestBrowser(p.exe)));
  };
  const signalAll = (signal) => {
    for (const pid of live()) {
      try { process.kill(-pid, signal); } catch { try { process.kill(pid, signal); } catch { /* gone */ } }
    }
  };
  if (live().length === 0) return true;
  console.error(`run-guard: stopping test browser(s) ${pids.join(", ")}: ${why}`);
  signalAll("SIGTERM");
  spawnSync("sleep", [String(TERM_GRACE_MS / 1000)]);
  signalAll("SIGKILL");
  spawnSync("sleep", ["0.5"]);
  const left = live();
  if (left.length > 0) console.error(`run-guard: STILL ALIVE after SIGKILL: ${left.join(", ")} (stuck in the GPU driver? stop all GPU work on this Mac)`);
  return left.length === 0;
}

/**
 * Guards browsers this process started: a detached reaper kills each one's
 * process group once this process is gone, and signals stop them first.
 */
export function guardBrowsers(pids) {
  for (const pid of pids) {
    if (!pid || guarded.has(pid)) continue;
    guarded.add(pid);
    /* The reaper outlives this process: it waits for it to end, then - if
     * the PID is still a test browser - kills the group. */
    const script = `while kill -0 ${process.pid} 2>/dev/null; do sleep ${REAPER_POLL_S}; done
      if ps -o comm= -p ${pid} 2>/dev/null | grep -qF -- "$TEST_BROWSER_PATH"; then
        kill -TERM -${pid} 2>/dev/null || kill -TERM ${pid} 2>/dev/null; sleep 2
        kill -KILL -${pid} 2>/dev/null; kill -KILL ${pid} 2>/dev/null
      fi`;
    spawn("/bin/sh", ["-c", script], { detached: true, stdio: "ignore", env: { ...process.env, TEST_BROWSER_PATH } }).unref();
  }
  if (!signalsHooked) {
    signalsHooked = true;
    for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"]) {
      process.on(signal, () => {
        stopBrowsers([...guarded], `got ${signal}`);
        process.exit(128 + (signal === "SIGINT" ? 2 : signal === "SIGTERM" ? 15 : 1));
      });
    }
  }
}

/** Starts a browser through `launch` and guards the new browser process(es). */
export async function launchGuarded(tool, launch) {
  requireSentinel(tool);
  const before = new Set(testBrowserPids());
  const helpersBefore = new Set(crashHelperPids());
  const browser = await launch();
  const fresh = testBrowserPids().filter((pid) => !before.has(pid));
  guardBrowsers(fresh);
  /* Chrome's crash reporters leave the browser's process group and can
   * outlive it, holding its pipes: Playwright's close() then never returns
   * (2026-12-16: every run ended two minutes late). Ours go with it. */
  const helpers = crashHelperPids().filter((pid) => !helpersBefore.has(pid));
  const close = browser.close.bind(browser);
  browser.close = async (...args) => {
    const closing = close(...args);
    const late = new Promise((resolve) => { setTimeout(resolve, CLOSE_GRACE_MS, true).unref(); });
    if (await Promise.race([closing.then(() => false), late])) stopCrashHelpers(helpers);
    return closing;
  };
  return { browser, pids: fresh };
}

/**
 * Playwright's `chromium`, guarded: launch() and launchPersistentContext()
 * check the sentinel and guard the new browser (launchGuarded). A tool
 * imports it in place of the bare one:
 *   import { chromium as playwrightChromium } from "@playwright/test";
 *   const chromium = guardedChromium("tool.mjs", playwrightChromium);
 */
export function guardedChromium(tool, chromium) {
  return {
    launch: async (options) => (await launchGuarded(tool, () => chromium.launch(options))).browser,
    launchPersistentContext: async (dir, options) =>
      (await launchGuarded(tool, () => chromium.launchPersistentContext(dir, options))).browser,
  };
}

/**
 * Kills the browsers and ends the run (exit 3) when the page reports a GPU
 * that stopped running work, a lost device, or a crash. `onFault` tidies
 * up first (a preview server). Returns a disarm function: call it before
 * closing the browser on purpose, so the teardown is not taken for a fault.
 */
export function watchPageForGpuFaults(page, pids, onFault = () => undefined) {
  let armed = true;
  const fault = (why) => {
    if (!armed) return;
    armed = false;
    console.error(`run-guard: GPU FAULT - ${why}`);
    stopBrowsers(pids, why);
    try { onFault(why); } finally { process.exit(EXIT_GPU_FAULT); }
  };
  page.on("console", (m) => { if (GPU_FAULT_LINE.test(m.text())) fault(m.text()); });
  page.on("crash", () => fault("the page crashed"));
  return () => { armed = false; };
}

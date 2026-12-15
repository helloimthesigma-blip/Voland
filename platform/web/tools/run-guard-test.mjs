/**
 * run-guard-test.mjs - checks tools/run-guard.mjs with real headless test
 * browsers on about:blank (no GPU work, safe on any Mac):
 *   - a runner killed with SIGKILL leaves no browser behind (the reaper);
 *   - a page logging a GPU stall ends the run (exit 3) with the browser gone;
 *   - a sentinel trip (a `logger` line standing in for the kernel's GPU
 *     restart) kills a real browser, and the next launch is refused (exit 4).
 * The sentinel used here is a private one (its own state directory and
 * predicate), so the machine's real sentinel is not touched.
 * usage: node tools/run-guard-test.mjs     exit 0 = all checks passed
 */
import { execFileSync, spawn, spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const GUARD = pathToFileURL(join(HERE, "run-guard.mjs")).href;
const SENTINEL = join(HERE, "gpu-sentinel.sh");
const TAG = `voland-runguard-selftest-${process.pid}`;

/* The sentinel follows the macOS kernel log, and the guard asks for it on
 * macOS only: elsewhere there is nothing to check. */
if (process.platform !== "darwin") {
  console.log("skipped: the GPU sentinel and run guard are for macOS");
  process.exit(0);
}

/* This machine's own sentinel, once tripped by a real GPU fault, stops
 * every test browser until a person clears the trip - this test's too, at
 * a random point. Its checks mean nothing there, so it says so and skips. */
const MACHINE_TRIP = join(process.env.VOLAND_SENTINEL_DIR ?? join(homedir(), ".voland-sentinel"), "tripped");
if (existsSync(MACHINE_TRIP)) {
  console.log(`skipped: this machine's GPU sentinel is tripped (${MACHINE_TRIP}); it stops every test browser until the trip is cleared`);
  process.exit(0);
}
const state = mkdtempSync(join(tmpdir(), "run-guard-test-"));
const env = { ...process.env, VOLAND_SENTINEL_DIR: state, VOLAND_SENTINEL_PREDICATE: `eventMessage CONTAINS "${TAG}"` };
let failures = 0;

const check = (name, ok) => { console.log(`${ok ? "ok  " : "FAIL"} ${name}`); if (!ok) failures++; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const alive = (pid) => { try { process.kill(pid, 0); return true; } catch { return false; } };
async function gone(pids, ms) {
  for (let t = 0; t < ms; t += 250) { if (!pids.some(alive)) return true; await sleep(250); }
  return !pids.some(alive);
}
function browsersOf(parent) {
  return execFileSync("ps", ["-A", "-o", "pid=,ppid=,comm="], { encoding: "utf8" }).split("\n")
    .map((l) => /^\s*(\d+)\s+(\d+)\s+(.*)$/.exec(l)).filter((m) => m && Number(m[2]) === parent && m[3].includes("ms-playwright"))
    .map((m) => Number(m[1]));
}

/* A runner: launches a guarded browser, prints its PIDs, then does `then`. */
function runner(then) {
  const code = `
    import { chromium as raw } from "@playwright/test";
    import { guardedChromium, testBrowserPids, watchPageForGpuFaults } from "${GUARD}";
    const chromium = guardedChromium("run-guard-test", raw);
    const browser = await chromium.launch({ channel: "chromium", headless: true });
    const page = await browser.newPage();
    await page.goto("about:blank");
    console.log("PIDS " + JSON.stringify(testBrowserPids()));
    ${then}`;
  return spawn(process.execPath, ["--input-type=module", "-e", code], { cwd: join(HERE, ".."), env, stdio: ["ignore", "pipe", "pipe"] });
}
function pidsFrom(child) {
  return new Promise((resolve, reject) => {
    let out = "";
    child.stdout.on("data", (d) => { out += d; const m = /PIDS (\[.*\])/.exec(out); if (m) resolve(JSON.parse(m[1])); });
    child.stderr.on("data", (d) => { out += d; });
    child.on("exit", (code) => reject(new Error(`runner exited ${code} before launching: ${out}`)));
  });
}
const exitOf = (child) => new Promise((r) => { if (child.exitCode !== null) r(child.exitCode); else child.on("exit", (c) => r(c)); });

try {
  /* 1. The reaper. */
  const r1 = runner("await new Promise(() => {});");
  const p1 = await pidsFrom(r1);
  check("a guarded launch started the private sentinel", spawnSync(SENTINEL, ["status"], { env }).status === 0);
  check("runner 1 has a live test browser", p1.length === 1 && alive(p1[0]));
  const helpers = execFileSync("ps", ["-A", "-o", "pid=,pgid="], { encoding: "utf8" }).split("\n")
    .map((l) => l.trim().split(/\s+/).map(Number)).filter(([, g]) => g === p1[0]).map(([p]) => p);
  r1.kill("SIGKILL");
  check("runner SIGKILLed: browser and its helpers gone within 6 s (reaper)", await gone(helpers, 6000));

  /* 2. A GPU stall logged by the page. */
  const r2 = runner(`watchPageForGpuFaults(page, testBrowserPids());
    await page.evaluate(() => console.error("[ERROR] [gpu] the GPU stopped running work (self-test): nothing more is sent to it"));
    await new Promise(() => {});`);
  const p2 = await pidsFrom(r2);
  const code2 = await Promise.race([exitOf(r2), sleep(15000).then(() => "timeout")]);
  check("page GPU stall: run ends with exit 3", code2 === 3);
  check("page GPU stall: browser gone", await gone(p2, 3000));

  /* 3. A sentinel trip. */
  const r3 = runner("await new Promise(() => {});");
  const p3 = await pidsFrom(r3);
  execFileSync("logger", [`${TAG} GPURestartSignaled stampIdx=0 (self-test)`]);
  check("sentinel trip: real test browser gone within 10 s", await gone(p3, 10000));
  r3.kill("SIGKILL");
  const r4 = spawn(process.execPath, ["--input-type=module", "-e",
    `import { chromium as raw } from "@playwright/test"; import { guardedChromium } from "${GUARD}";
     await guardedChromium("run-guard-test", raw).launch({ headless: true }); console.log("LAUNCHED");`],
    { cwd: join(HERE, ".."), env, stdio: ["ignore", "pipe", "pipe"] });
  let out4 = "";
  r4.stdout.on("data", (d) => { out4 += d; });
  const code4 = await Promise.race([exitOf(r4), sleep(15000).then(() => "timeout")]);
  check("after a trip the next launch is refused (exit 4, no browser)", code4 === 4 && !out4.includes("LAUNCHED") && browsersOf(r4.pid).length === 0);
} finally {
  spawnSync(SENTINEL, ["stop"], { env });
  rmSync(state, { recursive: true, force: true });
}
console.log(`${failures} failure(s)`);
process.exit(failures === 0 ? 0 : 1);

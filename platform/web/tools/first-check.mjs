#!/usr/bin/env node
/**
 * The first run of a game nobody has tried yet, by machine: two sessions
 * in a new browser profile, on the host's real GPU.
 *
 *   node tools/first-check.mjs --game FILE [--minutes M] [--out DIR] [--system-file FILE]... [--no-build]
 *                              [--fps N] [--cli FILE [--native-only] [--native-seconds S]] [--min-free P]
 *
 * --cli FILE (voland-cli, a release build): first a run without a browser
 * or a GPU, at low priority, for S seconds of processor time (default
 * 120): does it load, does it crash, which services, commands and shaders
 * are missing (native.txt, native.report, native.log). A file that does
 * not load or crashes there does not reach the browser; --native-only
 * stops after it anyway, and grades "boots" at best.
 *
 * Session 1 plays for M minutes (default 5) with simple input - A most of
 * the time, Plus, the stick, the directional buttons - and watches: does
 * it run, do pictures come and change, is there sound, how fast is it,
 * does it stop. As often as it presses something it waits as long without
 * (which of the two, by chance): the picture has to move more at the
 * inputs. Then its saves are taken out. Session 2 starts the game again
 * over them: they must be as they were, and the game must run.
 *
 * A session's time begins with the game's first picture, which may take
 * five minutes (or M, if that is more): a slow start is said, but it is no
 * freeze. A game without any picture fails.
 *
 * --fps N: the pictures a second the game is made for. Without it a rate
 * between 19 and 57 is "not checked": right for a game made for 30, half
 * speed for one made for 60; and one under 19 fails.
 *
 * --min-free P (1 to 99): nothing starts with less than P percent of the
 * machine's memory free, read directly before each start (the run without a
 * GPU, the page's build, either session): the machine may be busy with
 * other work.
 *
 * The result is one grade (nothing, boots, in-game, playable; how, in
 * first-check-judge.mjs), every check with its reason, the compatibility
 * report and screenshots, in DIR (default: a new folder under the OS temp
 * dir; an own one must be new or empty, without white space in its path):
 * result.txt, result.json, report.txt, *.png. What could not be judged
 * says "not checked" and keeps the grade below "playable"; what the run
 * without a GPU found missing counts in the final result too. "gaps" is
 * what the game asked for and quietly did not get: a notice, which only a
 * person can judge, so it says "not checked" when there is one.
 *
 * Exit code: 0 when graded, whatever the grade. 1 when the check itself
 * failed - the GPU sentinel refused, the build failed, the port was taken,
 * the page did not start or could not be read (its picture, its state, its
 * report), voland-cli is not there, too little memory was free: result.txt
 * then says CHECK FAILED and why, and has no grade.
 *
 * The browser is run by tools/perf.mjs, steered through its --drive file
 * (and so goes through the GPU sentinel and the run guard).
 */
import { execFileSync, spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { appendFileSync, copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, statfsSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { FROZEN_SECONDS, PAGE_TROUBLE, PICTURE_SAMPLE, PictureWatch, STATE_SAMPLE, formatFailure, formatNative, formatResult, judge, judgeNative, nativeFailure, pageTrouble,
  parseNativeReport, parsePageReport, thumbDifference } from "./first-check-judge.mjs";

const PERF = join(dirname(fileURLToPath(import.meta.url)), "perf.mjs");
const WEB_DIR = dirname(dirname(PERF));
const BUILD_MS = 600_000;
const START_MS = 1_200_000;  /* build, page, core and game file up to the first drive command (perf.mjs gives the file alone 600 s) */
const COMMAND_MS = 90_000;
const SPARE_DISK = 10 * 2 ** 30; /* a profile keeps a copy of the game */
const SECOND_SESSION_MS = 60_000;
const FIRST_PICTURE_MS = 300_000; /* a large game's first start */
const SHOTS = 8;
const PERF_GPU_FAULT = 3;    /* perf.mjs's exit code (run-guard.mjs) for a stalled GPU or a crashed page */

/** The check itself could not run: no grade (see the top). */
class CheckError extends Error {}
/** The page would not take the file. */
class RefusedError extends Error {}
/** The browser run ended, or did not answer, once the game was running. */
class SessionError extends Error {}
/* perf.mjs's note for an expression that threw. */
const THREW = /^throws /;

function parseArgs(argv) {
  const opts = { game: "", minutes: 5, out: "", systemFiles: [], build: true, cli: "", nativeOnly: false, nativeSeconds: 120, fps: null, minFree: 0, freeFrom: "", perf: PERF };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--game") opts.game = resolve(argv[++i]);
    else if (a === "--minutes") opts.minutes = Number(argv[++i]);
    else if (a === "--out") opts.out = resolve(argv[++i]);
    else if (a === "--system-file") opts.systemFiles.push(resolve(argv[++i]));
    else if (a === "--no-build") opts.build = false;
    else if (a === "--cli") opts.cli = resolve(argv[++i]);
    else if (a === "--fps") opts.fps = Number(argv[++i]);
    else if (a === "--min-free") {
      const percent = argv[++i] ?? ""; /* an empty one, from an unset variable, would be no guard at all */
      if (!/^[1-9]\d?$/.test(percent)) throw new Error("--min-free: a whole number from 1 to 99");
      opts.minFree = Number(percent);
    }
    else if (a === "--free-from") opts.freeFrom = resolve(argv[++i]); /* the tests' stand-in for the reading: a file with the percentage */
    else if (a === "--perf") opts.perf = resolve(argv[++i]); /* the tests' stand-in for perf.mjs */
    else if (a === "--native-only") opts.nativeOnly = true;
    else if (a === "--native-seconds") opts.nativeSeconds = Number(argv[++i]);
    else throw new Error(`unknown argument ${a}`);
  }
  if (!opts.game) throw new Error("--game FILE is required");
  if (!(opts.minutes > 0 && opts.minutes <= 40)) throw new Error("--minutes: more than 0, at most 40 (the GPU sentinel ends a run after an hour)");
  if (opts.nativeOnly && !opts.cli) throw new Error("--native-only needs --cli FILE");
  if (!(opts.nativeSeconds >= 1)) throw new Error("--native-seconds: at least 1");
  if (opts.fps !== null && !(opts.fps >= 10 && opts.fps <= 60)) throw new Error("--fps: 10 to 60");
  if (/\s/.test(opts.out)) throw new Error("--out: no white space in the path (perf.mjs splits its commands there)");
  if (opts.out && existsSync(opts.out) && readdirSync(opts.out).length > 0)
    throw new Error(`--out: ${opts.out} is not empty: an earlier run's files would be taken for this one's`);
  return opts;
}

/** The machine's free memory in percent, what macOS and Linux could give a new program counted in; null when it cannot be read. */
function freeMemory(from) {
  try {
    if (from) return Number(/^(\d+)$/.exec(readFileSync(from, "utf8").trim())[1]);
    if (process.platform === "darwin")
      return Number(/free percentage: (\d+)%/.exec(execFileSync("/usr/bin/memory_pressure", { encoding: "utf8" }))[1]);
    const kib = (key) => Number(new RegExp(`^${key}: +(\\d+) kB`, "m").exec(readFileSync("/proc/meminfo", "utf8"))[1]);
    return Math.floor((kib("MemAvailable") / kib("MemTotal")) * 100);
  } catch {
    return null;
  }
}

/** Why nothing may be started now (--min-free), or "". */
function noRoom(opts) {
  if (opts.minFree === 0) return "";
  const free = freeMemory(opts.freeFrom);
  if (free === null) return "the machine's free memory cannot be read here (--min-free)";
  return free < opts.minFree ? `not started: ${free}% of the memory free, ${opts.minFree}% wanted` : "";
}

const NATIVE_SLICE_LIMIT = 1e9;       /* the time limit ends the run */
const NATIVE_WALL_FACTOR = 15;        /* a busy machine: so much longer than its processor time, then it is ended */
const NATIVE_PRESS_EVERY = 24_000;    /* slices: about two seconds of the game's clock */
const NATIVE_PRESSES = 200;
const DEVICE_FEATURES = "1023";       /* gpu_records.h GPU_COMPRESSION_* and GPU_DEVICE_*: all, as Chrome on Apple silicon */

/** The game under voland-cli, GPU commands translated and thrown away; A pressed now and then. */
async function nativeStage(opts, name) {
  if (!existsSync(opts.cli)) throw new CheckError(`no voland-cli at ${opts.cli}`);
  const reportPath = join(opts.out, "native.report"), log = join(opts.out, "native.log");
  const presses = Array.from({ length: NATIVE_PRESSES }, (_, i) => ["--input", `${(i + 1) * NATIVE_PRESS_EVERY}:1:1200`]).flat();
  /* The console's own files, where the emulated SD card has them. */
  const sd = join(opts.out, "native-sd");
  if (opts.systemFiles.length > 0) mkdirSync(join(sd, "systemdata"), { recursive: true });
  for (const file of opts.systemFiles) copyFileSync(file, join(sd, "systemdata", basename(file)));
  const full = noRoom(opts);
  if (full) throw new CheckError(full);
  const child = spawn("nice", ["-n", "10", opts.cli, "run", opts.game, "--max-slices", String(NATIVE_SLICE_LIMIT), "--stop-after",
    String(opts.nativeSeconds), "--no-host-video", "--gpu-stream", "/dev/null", "--report", reportPath,
    ...(opts.systemFiles.length > 0 ? ["--sdmc", sd] : []), ...presses],
  { stdio: ["ignore", "pipe", "pipe"], env: { ...process.env, VOLAND_LOG_LEVEL: "info", VOLAND_GPU_COMPRESSION: DEVICE_FEATURES } });
  let text = "", cut = false;
  for (const stream of [child.stdout, child.stderr]) wholeLines(stream, (lines) => { text = (text + lines).slice(-65536); appendFileSync(log, lines); });
  const timer = setTimeout(() => { cut = true; child.kill("SIGKILL"); }, opts.nativeSeconds * NATIVE_WALL_FACTOR * 1000);
  const exit = await new Promise((done, failed) => { child.on("close", (code, signal) => done(code ?? signal)); child.on("error", failed); });
  clearTimeout(timer);
  rmSync(sd, { recursive: true, force: true });
  const failure = nativeFailure({ exit, cut });
  if (failure) throw new CheckError(`${failure}: ${text.trim().split("\n").at(-1)?.slice(0, 200) || "it said nothing"}`);
  const error = /voland-cli: (load failed: .*|cannot open .*|.*not a .*)/.exec(text)?.[1] ?? "";
  const result = judgeNative({ exit, error, cut, report: existsSync(reportPath) ? parseNativeReport(readFileSync(reportPath, "utf8")) : null });
  const formatted = formatNative(name, result);
  writeFileSync(join(opts.out, "native.txt"), `${formatted}\n`);
  console.log(formatted);
  return result;
}

const sleep = (ms) => new Promise((r) => { setTimeout(r, ms); });

/**
 * Hands over what `stream` says in whole lines: a chunk may end anywhere, in
 * the middle of a character too, and another stream's line may come before
 * the rest. What the stream ends in without a newline was cut off and is
 * marked so: it is no answer.
 */
function wholeLines(stream, take) {
  let rest = "";
  stream.setEncoding("utf8");
  stream.on("data", (d) => {
    const text = rest + d, end = text.lastIndexOf("\n") + 1;
    rest = text.slice(end);
    if (end > 0) take(text.slice(0, end));
  });
  stream.on("end", () => { if (rest) take(`cut off: ${rest}\n`); });
}
const LAST_WORDS_MS = 2000; /* after its end, for what a run still has in its pipes */

/** One perf.mjs run steered by its drive file. */
class Session {
  constructor(opts, profile, name) {
    this.drive = join(opts.out, `${name}.drive`);
    this.log = join(opts.out, `${name}.log`);
    writeFileSync(this.drive, "");
    this.text = ""; /* whole lines only */
    this.sent = 0;
    this.exited = null;
    this.started = false;
    const args = [opts.perf, "--game", opts.game, "--clock", "presents", "--warmup-slices", "0", "--seconds", "1", "--drive", this.drive,
      "--user-data-dir", profile, "--log-match", PAGE_TROUBLE.source, "--no-build",
      ...opts.systemFiles.flatMap((f) => ["--system-file", f])];
    this.child = spawn(process.execPath, args, { stdio: ["ignore", "pipe", "pipe"] });
    for (const stream of [this.child.stdout, this.child.stderr])
      wholeLines(stream, (lines) => { this.text += lines; appendFileSync(this.log, lines); });
    this.child.on("exit", (code) => {
      const ended = () => { this.exited ??= code ?? -1; };
      this.child.on("close", ended);
      setTimeout(ended, LAST_WORDS_MS).unref(); /* a browser left over may hold the pipes open */
    });
  }

  async until(pattern, ms) {
    const end = Date.now() + ms;
    for (;;) {
      const m = pattern.exec(this.text);
      if (m) return m;
      if (this.exited !== null) throw this.ending();
      if (Date.now() > end) throw new SessionError(`no answer within ${Math.round(ms / 1000)} s`);
      await sleep(50);
    }
  }

  /** Waits for the game to run. A file the page refuses is the game's result; anything else that keeps it from starting, the check's. */
  async start() {
    try {
      await this.until(/drive: waiting for commands/, START_MS);
    } catch (e) {
      if (e instanceof RefusedError || e instanceof CheckError) throw e;
      throw new CheckError(`the page did not start the game: ${e.message}`);
    }
    this.started = true;
  }

  /** What the end of the browser run means. Once the game runs, a GPU that stops or a page that crashes counts as its crash. */
  ending() {
    const refused = /the game did not load: (.*)/.exec(this.text);
    if (!this.started && refused) return new RefusedError(refused[1].trim().slice(0, 300));
    const why = `the browser run ended (exit ${this.exited}): ${this.lastError()}`;
    return this.started && this.exited === PERF_GPU_FAULT ? new SessionError(why) : new CheckError(why);
  }

  lastError() {
    const lines = this.text.split("\n"), of = (pattern) => lines.filter((l) => pattern.test(l));
    return (of(/REFUSED/).at(0) ?? of(/GPU FAULT/).at(0) ?? of(/Error|run state|sentinel|not a |refus/i).at(-1) ?? "no reason in the log").trim().slice(0, 200);
  }

  /** Sends one drive line; its note. */
  async run(line, ms = COMMAND_MS) {
    appendFileSync(this.drive, `${line}\n`);
    const m = await this.until(new RegExp(`^drive: ${++this.sent} done(.*)$`, "m"), ms);
    const echo = ` ${line}`;
    return (m[1].startsWith(echo) ? m[1].slice(echo.length) : m[1]).trim();
  }

  /** A value from the page. One that throws there is the check's own fault, not the game's. */
  async read(expression) {
    const value = await this.run(`eval ${expression}`);
    if (THREW.test(value)) throw new CheckError(`the page cannot be read: ${value.slice(0, 200)}`);
    return value;
  }

  async stop() {
    if (this.exited === null) appendFileSync(this.drive, "go\n");
    for (let i = 0; i < 600 && this.exited === null; i++) await sleep(100);
    if (this.exited === null) this.child.kill("SIGTERM"); /* perf.mjs closes its browser */
    for (let i = 0; i < 200 && this.exited === null; i++) await sleep(100);
  }
}

/* What is pressed, round and round. A opens and confirms nearly everything. */
const INPUTS = [["press z 200"], ["press z 200"], ["press d 1200"], ["press z 200"], ["press Equal 200"], ["press z 200"],
  ["press a 1200"], ["press ArrowDown 150", "press z 200"], ["press w 1200"], ["press z 200"], ["press x 200"], ["press s 1200"]];
const IDLE_MS = 1000;
const SETTLE_MS = 4500;

const isThumb = (t) => /^[0-9a-f]{288}$/.test(t);

/** Reads how the game is into `seen`: false once it has ended. */
async function look(session, seen, watch) {
  const now = JSON.parse(await session.read(STATE_SAMPLE));
  seen.sound = now.sound ?? seen.sound;
  seen.frames = Math.max(seen.frames, now.frames);
  watch.note(Date.now() / 1000, now.frames);
  Object.assign(seen, { waited: watch.waited, longestFreeze: watch.longest });
  if (["crashed", "deadlock", "exited"].includes(now.state)) seen.crash = `${now.state}: ${now.detail.trim()}`;
  return !seen.crash;
}

/** Looks until the next new picture, or until it is a freeze: a game that stopped in the last seconds has stopped too. */
async function lookOn(session, seen, watch) {
  if (!(await look(session, seen, watch))) return;
  const frames = watch.frames;
  while (watch.frames === frames && watch.still < FROZEN_SECONDS) {
    await session.run("sleep 1000");
    if (!(await look(session, seen, watch))) return;
  }
}

/** Plays for `ms` from the first picture on; fills in `seen`. */
async function play(session, seen, watch, ms, shot) {
  const began = Date.now();
  let step = 0, end = began + Math.max(ms, FIRST_PICTURE_MS), drawn = false;
  while (Date.now() < end) {
    if (!(await look(session, seen, watch))) break;
    if (watch.frames === 0) { /* no picture yet: nothing to press at */
      await session.run("sleep 1000");
      continue;
    }
    if (!drawn) end = Math.min(Date.now() + ms, began + ms + FIRST_PICTURE_MS);
    drawn = true;
    /* By chance, so that no rhythm of the game's own can fall in with it. */
    const pressed = Math.random() < 0.5;
    const before = await session.read(PICTURE_SAMPLE);
    await session.run(`sleep ${IDLE_MS}`);
    const idle = await session.read(PICTURE_SAMPLE);
    for (const line of INPUTS[step % INPUTS.length]) await session.run(pressed ? line : `sleep ${line.split(" ").at(-1)}`);
    await session.run("sleep 300");
    const after = await session.read(PICTURE_SAMPLE);
    if ([before, idle, after].every(isThumb)) seen.probes.push({ pressed, before, idle, after });
    if (!pressed) continue;
    step++;
    await session.run(`sleep ${SETTLE_MS}`);
    const later = await session.read(PICTURE_SAMPLE);
    if (isThumb(later)) seen.thumbs.push(later);
    await shot(session, false, later);
  }
  if (!seen.crash) await lookOn(session, seen, watch);
  if (seen.crash) await shot(session, true);
}

/** A saves backup's files: path -> digest (a plain tar). */
function tarFiles(path) {
  const tar = readFileSync(path), files = {};
  const field = (at, from, length) => tar.toString("utf8", at + from, at + from + length).replace(/\0.*$/s, "");
  for (let at = 0; at + 512 <= tar.length && tar[at] !== 0;) {
    const size = parseInt(field(at, 124, 12).trim() || "0", 8), type = field(at, 156, 1);
    const prefix = field(at, 345, 155), name = (prefix ? `${prefix}/` : "") + field(at, 0, 100);
    if (type !== "5") files[name] = createHash("sha256").update(tar.subarray(at + 512, at + 512 + size)).digest("hex");
    at += 512 + Math.ceil(size / 512) * 512;
  }
  return files;
}

/** The stored saves' files, or null and why they could not be taken out. */
async function savesOf(session, path) {
  const note = await session.run(`export-saves ${path}`);
  if (note === "no game saves stored") return { files: {}, error: "" };
  if (note.startsWith("failed:") || !existsSync(path)) return { files: null, error: note || "no file came" };
  return { files: tarFiles(path), error: "" };
}

/** The page's compatibility report, kept as `path`; null when it could not be had. */
async function reportOf(session, path) {
  await session.run("click compat-build");
  await session.run("sleep 1500");
  await session.run(`evalfile ${path} document.querySelector('[data-testid=compat-text]')?.textContent ?? ''`);
  const text = readFileSync(path, "utf8");
  if (THREW.test(text)) throw new CheckError(`the page cannot be read: ${text.slice(0, 200)}`);
  return parsePageReport(text);
}

const nothingSeen = (opts) => ({ loaded: false, loadError: "", crash: "", ended: false, silent: "", frames: 0, waited: 0, longestFreeze: 0, thumbs: [], probes: [],
  sound: null, speed: null, fps: null, madeFor: opts.fps, saves: null, savesError: "", savesAtStart: null, report: null, gpuErrors: [] });

/** One session: starts the game, lets `during` watch it, and ends it. Throws only when the check itself failed. */
async function watchSession(opts, profile, name, during) {
  const seen = nothingSeen(opts), session = new Session(opts, profile, name), watch = new PictureWatch();
  try {
    await session.start();
    seen.loaded = true;
    await during(session, seen, watch);
    seen.ended = !seen.crash;
  } catch (e) {
    if (e instanceof RefusedError) seen.loadError = e.message;
    else if (!(e instanceof SessionError)) throw e; /* the check's own, whatever threw it */
    else if (/run ended/.test(e.message)) seen.crash ||= e.message;
    else seen.silent = e.message;
    console.log(`${name} session: ${e.message}`);
  } finally {
    await session.stop();
  }
  seen.gpuErrors = pageTrouble(session.text);
  const stopped = seen.gpuErrors.find((l) => /core thread stopped/.test(l));
  if (stopped) seen.crash ||= stopped;
  return seen;
}

function firstSession(opts, profile) {
  let shots = 0, lastShot = "";
  const shot = async (s, force, thumb = "") => {
    if (!force && (shots >= SHOTS || !thumb || (lastShot && thumbDifference(lastShot, thumb) < 14))) return;
    if (thumb) lastShot = thumb;
    await s.run(`shot ${join(opts.out, force ? "stopped.png" : `scene-${++shots}.png`)}`, 200_000);
  };
  return watchSession(opts, profile, "first", async (session, seen, watch) => {
    await play(session, seen, watch, opts.minutes * 60_000, shot);
    if (!seen.crash) {
      const measured = /fps ([\d.]+)\s+virtual ([\d.]+)%/.exec(await session.run("measure 15"));
      if (measured) Object.assign(seen, { fps: Number(measured[1]), speed: Number(measured[2]) });
      await lookOn(session, seen, watch);
      await session.run(`shot ${join(opts.out, "end-of-first.png")}`, 200_000);
      const { files, error } = await savesOf(session, join(opts.out, "saves-first.tar"));
      Object.assign(seen, { saves: files, savesError: error });
    }
    seen.report = await reportOf(session, join(opts.out, "report.txt"));
  });
}

const secondSession = (opts, profile) => watchSession(opts, profile, "second", async (session, seen, watch) => {
  const { files, error } = await savesOf(session, join(opts.out, "saves-second.tar"));
  Object.assign(seen, { savesAtStart: files, savesError: error });
  await play(session, seen, watch, SECOND_SESSION_MS, async () => undefined);
  await session.run(`shot ${join(opts.out, "second-start.png")}`, 200_000);
  seen.report = await reportOf(session, join(opts.out, "report-second.txt"));
});

/** The page, before any browser. --min-free is read before it and again after it: a build takes memory and time. */
function buildPage() {
  try {
    execFileSync("npx", ["vite", "build", "--logLevel", "warn"], { cwd: WEB_DIR, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: BUILD_MS });
  } catch (e) {
    throw new CheckError(`the build failed: ${(`${e.stdout ?? ""}${e.stderr ?? ""}`.trim() || e.message).slice(-300)}`);
  }
}

/** Both stages; the final text. */
async function check(opts, name) {
  let native = null;
  if (opts.cli) {
    native = await nativeStage(opts, name);
    if (opts.nativeOnly || native.grade === "nothing") {
      writeFileSync(join(opts.out, "result.json"), JSON.stringify({ name, stage: "native", ...native }, null, 1));
      return opts.nativeOnly ? "" : "  not taken to the browser";
    }
  }
  const disk = statfsSync(opts.out), free = disk.bavail * disk.bsize, need = statSync(opts.game).size + SPARE_DISK;
  if (free < need) throw new CheckError(`${(free / 2 ** 30).toFixed(0)} GiB free, ${(need / 2 ** 30).toFixed(0)} GiB wanted (the test profile keeps a copy of the game)`);
  for (const step of opts.build ? [buildPage, null] : [null]) { /* the build needs memory too, and may leave less */
    const full = noRoom(opts);
    if (full) throw new CheckError(full);
    step?.();
  }
  const profile = mkdtempSync(join(opts.out, "profile-"));
  try {
    const first = await firstSession(opts, profile);
    first.noSecond = noRoom(opts);
    const second = !first.noSecond && first.ended && first.saves && Object.keys(first.saves).length > 0 ? await secondSession(opts, profile) : null;
    const result = judge(first, second, native), text = formatResult(name, result);
    writeFileSync(join(opts.out, "result.txt"), `${text}\n`);
    writeFileSync(join(opts.out, "result.json"), JSON.stringify({ name, ...result, first, second }, null, 1));
    return text;
  } finally {
    rmSync(profile, { recursive: true, force: true }); /* made above */
  }
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!opts.out) opts.out = mkdtempSync(join(tmpdir(), "voland-first-check-"));
  mkdirSync(opts.out, { recursive: true });
  const name = basename(opts.game).replace(/\.nca$/, "");
  try {
    if (!existsSync(opts.game)) throw new CheckError(`no file at ${opts.game}`);
    console.log([await check(opts, name), `  ${opts.out}`].filter(Boolean).join("\n"));
  } catch (e) { /* whatever kept the check from its end is not the game's result */
    const text = formatFailure(name, e.message);
    writeFileSync(join(opts.out, "result.txt"), `${text}\n`);
    writeFileSync(join(opts.out, "result.json"), JSON.stringify({ name, checkFailed: e.message }, null, 1));
    console.error(`${text}\n  ${opts.out}`);
    process.exitCode = 1;
  }
}

main().catch((e) => {
  console.error(`first-check: ${e.message}`);
  process.exitCode = 1;
});

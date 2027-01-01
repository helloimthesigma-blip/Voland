/**
 * The judging half of tools/first-check.mjs, without a browser: what the
 * observations of two sessions of a game are worth. Pure functions.
 *
 * Every check is "pass", "fail" or "not checked". What could not be judged
 * is never a pass, and "playable" needs every one of its checks to pass.
 * When the check itself could not run there is no grade (formatFailure).
 */

export const GRADES = ["nothing", "boots", "in-game", "playable"];

/** A thumbnail is one hex digit pair of brightness per cell. */
export function thumbDifference(a, b) {
  if (a.length !== b.length || a.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < a.length; i += 2) sum += Math.abs(parseInt(a.slice(i, i + 2), 16) - parseInt(b.slice(i, i + 2), 16));
  return sum / (a.length / 2);
}

/** One flat colour (black, white, a fade) shows nothing. */
const FLAT_SPREAD = 10;
export function isBlank(thumb) {
  let low = 255, high = 0;
  for (let i = 0; i < thumb.length; i += 2) {
    const v = parseInt(thumb.slice(i, i + 2), 16);
    low = Math.min(low, v);
    high = Math.max(high, v);
  }
  return !(high - low >= FLAT_SPREAD);
}

/** Pictures that differ this much (of 255, averaged) are another scene. */
const SCENE_DIFFERENCE = 14;
export function distinctScenes(thumbs) {
  const kept = [];
  for (const t of thumbs) {
    if (!isBlank(t) && kept.every((k) => thumbDifference(k, t) > SCENE_DIFFERENCE)) kept.push(t);
  }
  return kept.length;
}

/** An input changed the picture well beyond what it does by itself. */
const RESPONSE_FACTOR = 3;
const RESPONSE_FLOOR = 3;
export function responded({ before, idle, after }) {
  return thumbDifference(idle, after) > RESPONSE_FACTOR * thumbDifference(before, idle) + RESPONSE_FLOOR;
}

const choose = (n, k) => {
  let c = 1;
  for (let i = 1; i <= k; i++) c = (c * (n - k + i)) / i;
  return c;
};
/**
 * How likely `answers` or more of `pressed` tries move the picture when `moved` of the `control` tries without an input
 * did, if input made no difference (Fisher's exact test, one-sided). A demo with a cut every few seconds moves in both.
 */
export function chanceOfAnswers(answers, pressed, moved, control) {
  const all = answers + moved, total = choose(pressed + control, all);
  let p = 0;
  for (let k = answers; k <= Math.min(pressed, all); k++) p += (choose(pressed, k) * choose(control, all - k)) / total;
  return p;
}

/**
 * Whether new pictures still come, from the readings of a session: note(seconds, frames) with the number of pictures so
 * far. `still`: how long there had been no new one at the last reading, `longest`: the longest of these once there were
 * any. `waited`: how long the first one took, or has not come: a slow start is not a freeze.
 */
const AUDIO_RATE = 48000; /* frames a second, in the page (audio-output.ts) and in voland-cli */
/* What the check reads from the page, as expressions for perf.mjs's `eval`
 * (e2e/first-check.spec.ts runs both in the real one).
 * The picture as 16 x 9 cells of brightness, two hex digits each. The
 * canvas lies in <body>, pinned over the shell's screen element. */
export const PICTURE_SAMPLE = "(()=>{const v=document.querySelector('canvas#game');" +
  "const c=document.createElement('canvas');c.width=16;c.height=9;const g=c.getContext('2d');g.imageSmoothingQuality='high';g.drawImage(v,0,0,16,9);" +
  "const d=g.getImageData(0,0,16,9).data;let t='';for(let i=0;i<d.length;i+=4)t+=Math.round((d[i]+d[i+1]+d[i+2])/3).toString(16).padStart(2,'0');return t})()";
export const STATE_SAMPLE = "(()=>{const a=window.__VOLAND_AUDIO__;return JSON.stringify({state:document.querySelector('[data-testid=run-state]')?.dataset.state," +
  `detail:(document.querySelector('[data-testid=run-state]')?.textContent??'').slice(0,120),frames:window.__VOLAND_STATS__?.presents??0,sound:a?{seconds:a.soundFrames/${AUDIO_RATE},left:a.peakLeft,right:a.peakRight,pieces:a.silentPieces,apart:a.sidesApart}:null})})()`;

export class PictureWatch {
  frames = -1;
  changed = 0;
  still = 0;
  longest = 0;
  waited = 0;

  note(seconds, frames) {
    if (this.frames === 0) this.waited = seconds - this.changed;
    if (this.frames < 0 || frames !== this.frames) this.changed = seconds;
    this.frames = frames;
    this.still = seconds - this.changed;
    if (frames > 0) this.longest = Math.max(this.longest, this.still);
  }
}

const check = (state, detail) => ({ state, detail });
const pass = (detail) => check("pass", detail);
const fail = (detail) => check("fail", detail);
const unchecked = (detail) => check("not checked", detail);

const MIN_FRAMES = 60;        /* fewer: it never got going */
const MIN_SCENES = 2;         /* a picture that changed */
const MIN_IN_GAME_SCENES = 4; /* past a title screen and its menu */
const MIN_PROBES = 4;         /* with an input, and as many without */
const MAX_CHANCE = 0.01;      /* the picture moving at the inputs by itself */
export const FROZEN_SECONDS = 30;
const FULL_SPEED = 95;        /* % of the console's clock, and of the frame rate the game is made for */
const TOP_FPS = 60;
const SLOWEST_FPS = 19;       /* 20 a second is the lowest rate a console game runs at on purpose */
const AUDIBLE = 4 / 32768;    /* a few steps of 16-bit sound; less is a rest, not music */
const LOUD = 0.02;            /* one side this loud and nothing on the other: that side is missing */
const FULL_SCALE = 32767 / 32768;
const FEW_PIECES = 5;         /* holes in the sound that a loading time may tear */
const PIECES_A_SECOND = 0.5;  /* more than this is a crackle */
const FEW_JUMPS = 10;         /* at one place of the game's blocks */
const JUMP_BLOCKS = 10;       /* one in so many blocks with a jump there: the blocks do not join */
const JUMP_SHARE = 0.25;      /* of all jumps: a hard-edged tone in step with the blocks has them in many places */

/** Said beside a pass, for a person to know: how long the first picture took, when that was long. */
const slowStart = ({ waited }) => (waited >= FROZEN_SECONDS ? `; its first picture took ${Math.round(waited)} s` : "");
const played = (peak) => `loudest sample ${peak.toFixed(peak < 0.01 ? 5 : 2)} of 1`;

/** Sound put out: { seconds (that held sound), left, right (the loudest sample of each side), pieces, apart (frames whose sides differ; src/audio/sound-meter.ts, platform/cli/sound_meter.h) and,
 * from voland-cli only, jumps, blockJumps (of these, at one place of the game's blocks) and block (the length in frames of the blocks these fell in) };
 * `silent`: what no sound at all means. The pitch, the speed and which side is which are for a person to hear. */
function judgeSound({ seconds, left, right, pieces, apart, jumps = 0, blockJumps = 0, block = 0 }, silent) {
  const peak = Math.max(left, right);
  if (peak < AUDIBLE) return peak > 0 ? { ...silent, detail: `nothing to hear: ${played(peak)}` } : silent;
  const holes = `${pieces} hole(s) in ${Math.round(seconds)} s of sound`;
  if (pieces > FEW_PIECES && pieces > PIECES_A_SECOND * seconds) return fail(`the sound is full of holes: ${holes}`);
  if (blockJumps > FEW_JUMPS && blockJumps * JUMP_BLOCKS * block > seconds * AUDIO_RATE && blockJumps >= JUMP_SHARE * jumps)
    return fail(`the blocks of sound do not join: ${blockJumps} jumps at the same place of ${Math.round((seconds * AUDIO_RATE) / block)} blocks of ${block} frames`);
  if (peak >= LOUD && Math.min(left, right) < AUDIBLE) return fail(`only the ${left > right ? "left" : "right"} side has sound, ${played(peak)}`);
  return pass(`${played(peak)}${peak >= FULL_SCALE ? " (may be clipped)" : ""}, ${holes}${apart === 0 ? ", both sides the same in every sample" : ""}`); // some games are
}

/** The browser did not answer (`silent`: how long). What such a session lacks says nothing about the game. */
const noAnswer = ({ silent }) => `${silent}: a hung game and a hung tool look the same here`;
const FROM_SESSION = ["pictures", "input", "sound", "speed"];

/** Files of two save backups ({path: bytes as hex digest}), before and after a second start. */
function judgeSave(first, second) {
  if (!first.ended) return unchecked("the first session did not end by itself");
  if (first.saves === null) return unchecked(`the saves could not be taken out${first.savesError ? `: ${first.savesError}` : ""}`);
  const files = Object.keys(first.saves);
  if (files.length === 0) return unchecked("the game wrote no save in this run");
  if (!second) return unchecked(first.noSecond || "no second session was run");
  if (!second.loaded) return fail(`the second start failed: ${second.loadError}`);
  const lost = second.savesAtStart ? files.filter((f) => second.savesAtStart[f] !== first.saves[f]) : [];
  if (lost.length > 0) return fail(`${lost.length} of ${files.length} save file(s) lost or changed at the second start: ${lost.slice(0, 3).join(", ")}`);
  if (second.crash) return fail(`the second start with the save ended: ${second.crash}`);
  if (second.silent) return unchecked(`the second start: ${noAnswer(second)}`);
  if (second.longestFreeze >= FROZEN_SECONDS) return fail(`the second start with the save stood still for ${Math.round(second.longestFreeze)} s`);
  if (!second.ended) return unchecked("the second session was cut short");
  if (second.frames === 0) return fail(`the second start with the save showed no picture in ${Math.round(second.waited)} s`);
  if (second.frames < MIN_FRAMES) return fail(`the second start with the save drew ${second.frames} frame(s)`);
  if (distinctScenes(second.thumbs) === 0) return fail("the second start with the save showed nothing but one flat colour");
  if (!second.savesAtStart) return unchecked(`the saves could not be taken out at the second start${second.savesError ? `: ${second.savesError}` : ""}`);
  return pass(`${files.length} file(s) the same at the second start, and it ran; whether the game offers the save is for the pictures to show${slowStart(second)}`);
}

/** Of a game whose world steps once a picture, too few pictures are slow motion at the console's full clock. */
function judgeSpeed({ speed, fps, madeFor }) {
  if (speed === null || fps === null) return unchecked("not measured");
  const measured = `${speed}% of the console's clock, ${fps} fps`;
  if (speed < FULL_SPEED) return fail(measured);
  if (madeFor === null && fps < SLOWEST_FPS) return fail(`${measured}: too few pictures for any game`);
  if (fps >= ((madeFor ?? TOP_FPS) * FULL_SPEED) / 100) return pass(measured);
  return madeFor ? fail(`${measured}: the game is made for ${madeFor}`)
    : unchecked(`${measured}: full speed only if the game is made for so few; say how many with --fps`);
}

function judgeInput(probes) {
  const tries = probes.filter((p) => p.pressed), control = probes.filter((p) => !p.pressed);
  if (tries.length < MIN_PROBES || control.length < MIN_PROBES)
    return unchecked(`only ${tries.length} inputs tried, and ${control.length} times without one to compare`);
  const answers = tries.filter(responded).length, moved = control.filter(responded).length;
  const seen = `the picture moved at ${answers} of ${tries.length} inputs, and ${moved} of ${control.length} times without one`;
  return chanceOfAnswers(answers, tries.length, moved, control.length) <= MAX_CHANCE ? pass(seen)
    : unchecked(`${seen}: it may have been playing by itself`);
}

/* ---- what the core and the page wrote about the run ---- */

/* The core keeps so many different lines and then only counts: what is not in the list may have been. */
const NOT_KEPT = /^\(other distinct problems not kept\)/;
const MISSING = /unimplemented|no HLE service|not implemented|unknown capability/;
/* A file of the console's own that Voland does not ship: the person has to add it. */
const SYSTEM_FILE = /OpenDataStorageByDataId\(([0-9a-f]{16})\): system archives are not shipped/;
const SHADERS = /not translated|undecoded instruction|stays on the CPU|not drawn|nothing is drawn|record limit: dropped|draws are dropped|: not run$/;
const SKIPPED = /draw skipped/;
const LIMIT = /^limit: /;
const GAP = /^gap: /;
const LISTED = 12;
const MANY_DRAWS = 100;      /* a game past its first pictures: none of them carried out is a fault */
const LINE = "\n                 ";
const listed = (problems) => problems.slice(0, LISTED).map((p) => `${LINE}${p.count}x ${p.text}`).join("") +
  (problems.length > LISTED ? `${LINE}and ${problems.length - LISTED} more` : "");

/** A report's problems by what they are. A limit's line is a limit and a gap's a gap, whatever words it has. */
function sortProblems(problems) {
  const limits = problems.filter((p) => LIMIT.test(p.text)), gaps = problems.filter((p) => GAP.test(p.text));
  const rest = problems.filter((p) => !limits.includes(p) && !gaps.includes(p));
  const of = (pattern) => rest.filter((p) => pattern.test(p.text));
  return { limits, gaps, missing: of(MISSING), files: of(SYSTEM_FILE), shaders: of(SHADERS), skipped: of(SKIPPED),
    incomplete: problems.some((p) => NOT_KEPT.test(p.text)) };
}

const wantedFiles = (files) => files.map((p) => SYSTEM_FILE.exec(p.text)[1]).join(", ");
const INCOMPLETE = "the list of problems was full: more were not kept";

function judgeServices({ files, missing, incomplete }, ran) {
  if (files.length > 0) return fail(`the console's system file ${wantedFiles(files)} is not there${listed(missing)}`);
  if (missing.length > 0) return fail(`${missing.length} missing${listed(missing)}`);
  return incomplete ? unchecked(INCOMPLETE) : pass(`nothing missing in what it asked for${ran}`);
}

/** Whether every draw was made: `report` as parseNativeReport or parsePageReport give it, `gpuErrors` the browser's own. */
function judgeShaders(report, { shaders, skipped, limits, incomplete }, gpuErrors, more) {
  /* gpu_draws are those carried out: the untranslated and the skipped ones are not among them. */
  const none = !(report.gpu_draws > 0), lost = report.gpu_untranslated_draws, left = report.skipped_draws;
  if (shaders.length > 0 || lost > 0 || gpuErrors.length > 0) {
    const counts = none
      ? `no draw was carried out: ${lost} untranslated, ${left} skipped${gpuErrors.length > 0 ? ", and the GPU reported errors" : ""}`
      : `${lost} draws untranslated beside ${report.gpu_draws} carried out`;
    return fail(counts + listed(none ? [...shaders, ...skipped] : shaders) + gpuErrors.slice(0, LISTED).map((e) => `${LINE}${e}`).join(""));
  }
  if (none && left > 0) {
    const all = `every draw was left out, all ${left}${listed(skipped)}`;
    return left >= MANY_DRAWS ? fail(all) : unchecked(`${all}${LINE}too few to tell: the first ones may rightly have no target`);
  }
  if (none) return unchecked("nothing was drawn in this time");
  if (report.skipped_draws > 0)
    return unchecked(`${report.skipped_draws} draws skipped, perhaps rightly (without a target or a program)${listed(skipped)}`);
  if (limits.length > 0) return unchecked("a limit was reached: draws may be left out for it");
  if (incomplete) return unchecked(INCOMPLETE);
  return pass(`${report.gpu_shaders} translated, no draw left out${more}`);
}

/** The page's compatibility report (src/compat-report.ts): { gpu_draws, ..., problems }; null when the core gave none. */
export function parsePageReport(text) {
  const renderer = /^Renderer: (.+)$/m.exec(text);
  if (!renderer) return null;
  const counts = Object.fromEntries(renderer[1].split(" ").map((pair) => pair.split("=")).map(([k, v]) => [k, Number(v)]));
  const report = { gpu_draws: counts.gpuDraws, gpu_untranslated_draws: counts.untranslatedGpuDraws, gpu_shaders: counts.translatedShaders,
    skipped_draws: counts.skippedDraws };
  if (!Object.values(report).every(Number.isFinite)) return null;
  return { ...report, problems: [...text.matchAll(/^ +(\d+)x {2}(.+)$/gm)].map((m) => ({ count: Number(m[1]), text: m[2] })) };
}

/** What the page's workers log when the GPU refused something or a part of the emulator ended (gpu.worker.ts, gpu-executor.ts). */
export const PAGE_TROUBLE = new RegExp(["WebGPU: ", "WebGPU device lost", "the GPU stopped running work", "consumer stopped", "core thread stopped",
  "GPU texture .*(?:exceeds the device|needs a device feature|unknown)", "(?:draw|dispatch) (?:with unknown|samples unknown|binds|stores to|reads indices)", "program declares texture", "pipeline refused by the device",
  "reads and writes one buffer: skipped", "unknown GPU record", "pool write out of range", "GPU copy .*not supported"].join("|"));
/** Those lines out of what tools/perf.mjs printed, each once. */
export function pageTrouble(text) {
  const lines = text.split("\n").filter((l) => /^ +(?:console|log): /.test(l) && PAGE_TROUBLE.test(l));
  return [...new Set(lines.map((l) => l.replace(/^ +(?:console|log): (?:\[\w+ *\] )?/, "").trim().slice(0, 200)))];
}

/** The limits of Voland's own a report says were reached (core/common/log.h, log_limit), each kind once. */
export function limitsIn(text) {
  return [...new Set([...text.matchAll(/\blimit: (.+)$/gm)].map((m) => m[1].trim()))];
}

/** Reaching one leaves something of the game out: a person has to look whether it shows. */
function judgeLimits(problems) {
  const limits = limitsIn(problems.map((p) => p.text).join("\n"));
  if (limits.length > 0) return fail(`${limits.length} reached${limits.map((l) => `${LINE}${l}`).join("")}`);
  return sortProblems(problems).incomplete ? unchecked(INCOMPLETE) : pass("none reached");
}

/**
 * What the game asked for and quietly did not get (core/common/log.h, log_gap). Many games ask and do without, so a
 * person has to look whether this one does: a notice, never a fault and never a pass.
 */
function judgeGaps(gaps, incomplete) {
  if (gaps.length > 0) return unchecked(`${gaps.length} met; see whether the game does without${gaps.map((g) => `${LINE}${g}`).join("")}`);
  return incomplete ? unchecked(INCOMPLETE) : pass("none met");
}
const gapTexts = ({ gaps }) => gaps.map((p) => p.text.replace(GAP, ""));

/** The checks that go by the reports. */
const FROM_REPORTS = ["services", "shaders", "limits", "gaps"];

/** Both sessions' reports as one. When one of them is missing the other: what it shows is so, but it cannot clear the game (judge). */
function bothReports(first, second) {
  if (!first.report || !second?.report) return first.report ?? second?.report ?? null;
  const sum = Object.keys(first.report).filter((k) => k !== "problems").map((k) => [k, first.report[k] + second.report[k]]);
  const seen = new Map();
  for (const p of [...first.report.problems, ...second.report.problems]) seen.set(p.text, (seen.get(p.text) ?? 0) + p.count);
  return { ...Object.fromEntries(sum), problems: [...seen].map(([text, count]) => ({ count, text })) };
}

/**
 * first / second: { loaded, loadError, crash, ended, frames, waited, longestFreeze (PictureWatch), thumbs, probes, sound (STATE_SAMPLE's last),
 *                   speed, fps, madeFor (frames a second, null: not known), saves (null: not taken out), savesError,
 *                   savesAtStart (the same), report (parsePageReport's), gpuErrors }; second may be null.
 * native: judgeNative's result, or null: what failed there has failed, and a gap met there is one.
 */
export function judge(first, second, native = null) {
  const scenes = distinctScenes(first.thumbs);
  const report = bothReports(first, second), found = report ? sortProblems(report.problems) : null;
  const gpuErrors = [...new Set([...first.gpuErrors, ...(second?.gpuErrors ?? [])])];
  const noReport = first.loaded ? "no report to look in" : "it did not start";
  const checks = {
    loads: first.loaded ? pass("the file is a game the loader takes") : fail(first.loadError || "it did not start"),
    "no crash": !first.loaded ? unchecked("it did not start")
      : first.crash ? fail(first.crash)
      : first.silent ? unchecked(noAnswer(first))
      : !first.ended ? unchecked("the session was cut short")
      : first.frames === 0 ? fail(`no picture in ${Math.round(first.waited)} s`)
      : first.longestFreeze >= FROZEN_SECONDS ? fail(`no new picture for ${Math.round(first.longestFreeze)} s`)
      : pass(`ran to the end of the session${slowStart(first)}`),
    pictures: first.thumbs.length === 0 ? (first.loaded ? fail(`${first.frames} frame(s), no picture taken`) : unchecked("it did not start"))
      : first.frames >= MIN_FRAMES && scenes >= MIN_SCENES ? pass(`${scenes} different scenes in ${first.frames} frames`)
      : fail(`${scenes} different scene(s) in ${first.frames} frame(s)`),
    services: found ? judgeServices(found, "") : unchecked(noReport),
    shaders: report ? judgeShaders(report, found, gpuErrors, "")
      : gpuErrors.length > 0 ? fail(gpuErrors.slice(0, LISTED).join(LINE)) : unchecked(noReport),
    input: judgeInput(first.probes),
    sound: first.sound?.pieces === undefined ? unchecked("the page never reported on its sound output")
      : judgeSound(first.sound, fail("only silence was put out")),
    speed: judgeSpeed(first),
    save: judgeSave(first, second),
    limits: report ? judgeLimits(report.problems) : unchecked(noReport),
    gaps: report || native?.gaps?.length > 0
      ? judgeGaps([...new Set([...(found ? gapTexts(found) : []), ...(native?.gaps ?? [])])], found?.incomplete ?? false) : unchecked(noReport),
  };
  if (first.silent && !first.crash)
    for (const name of FROM_SESSION)
      if (checks[name].state === "fail") checks[name] = unchecked(`${noAnswer(first)}; until then: ${checks[name].detail}`);
  if (second && report && !(first.report && second.report)) {
    const missing = first.report ? "second" : "first";
    for (const name of FROM_REPORTS)
      if (checks[name].state === "pass") checks[name] = unchecked(`the ${missing} session left no report; in the other's: ${checks[name].detail}`);
  }
  for (const [name, c] of Object.entries(native?.checks ?? {}))
    if (c.state === "fail" && checks[name].state !== "fail") checks[name] = fail(`without a GPU: ${c.detail}`);
  const ok = (name) => checks[name].state === "pass";
  let grade = first.silent && !first.crash ? "not checked" : "nothing";
  if (ok("loads") && ok("pictures")) grade = "boots";
  if (grade === "boots" && ok("no crash") && ok("input") && scenes >= MIN_IN_GAME_SCENES) grade = "in-game";
  if (grade === "in-game" && Object.keys(checks).every(ok)) grade = "playable";
  return { grade, checks, scenes };
}

/** The result as text, checks in order. */
export function formatResult(name, { grade, checks }) {
  const width = Math.max(...Object.keys(checks).map((k) => k.length));
  const rows = Object.entries(checks).map(([k, c]) => `  ${c.state.toUpperCase().padEnd(12)} ${k.padEnd(width)} ${c.detail}`);
  return [`${name}: ${grade.toUpperCase()}`, ...rows, "  (graded by machine; \"finished\" is only ever set by hand, after playing it)"].join("\n");
}

/** The text when the check itself could not run: no grade, for it says nothing about the game. */
export function formatFailure(name, reason) {
  return `${name}: CHECK FAILED\n  ${reason}\n  (the check could not run to its end: this says nothing about the game)`;
}

/* ---- the stage before the browser: voland-cli, no GPU ---- */

/** voland-cli's --report file: { status, slices, ..., problems: [{ count, text }] }; null when there is none. */
export function parseNativeReport(text) {
  const report = { problems: [] };
  for (const line of text.split("\n")) {
    const at = line.indexOf(" ");
    if (at < 0) continue;
    const key = line.slice(0, at), value = line.slice(at + 1);
    if (key === "problem") {
      const [count, ...rest] = value.split("\t");
      report.problems.push({ count: Number(count), text: rest.join("\t").replace(/^\[(WARN |ERROR)\] /, "") });
    } else report[key] = key === "status" || key === "crash_pc" ? value : Number(value);
  }
  return report.status ? report : null;
}

const FATAL = /svcBreak|abort|undefined instruction|unhandled fault/i;
const MIN_NATIVE_PRESENTS = 30; /* pictures handed over: the game's own loop runs */

/* voland-cli's exit codes (voland_cli.c, EXIT_*) for a run that ended with a report. */
const NATIVE_ENDINGS = [0, 1, 2, 3];
const CRASH_SIGNALS = ["SIGSEGV", "SIGBUS", "SIGABRT", "SIGILL", "SIGFPE", "SIGTRAP"];
const EXIT_LOAD_FAILED = 66;
/** Why a run says nothing about the game: the program is not there, does not know an option, or was ended from outside; else "". */
export function nativeFailure({ exit, cut }) {
  if (cut || NATIVE_ENDINGS.includes(exit) || exit === EXIT_LOAD_FAILED || CRASH_SIGNALS.includes(exit)) return "";
  return typeof exit === "string" ? `voland-cli was ended from outside (${exit})` : `voland-cli could not run (exit ${exit})`;
}

/**
 * What a run without a GPU can tell: { exit, error, cut, report }. `error`: the loader's own words, `cut`: ended from
 * outside, before its time. Nothing is drawn and nobody watches, so it never grades above "boots" - and a game that
 * showed no picture in the time it had is "not checked", not "nothing".
 */
export function judgeNative({ exit, error, cut, report: written }) {
  /* A report belongs to a run that ended as such a run does. */
  const report = cut || NATIVE_ENDINGS.includes(exit) ? written : null;
  const loaded = report !== null;
  const died = loaded && ["crashed", "deadlock", "exited"].includes(report.status);
  const problems = report?.problems ?? [], found = sortProblems(problems);
  const { limits, gaps, missing, files, shaders, skipped } = found, fatal = problems.filter((p) => !gaps.includes(p) && FATAL.test(p.text));
  const others = problems.filter((p) => ![limits, gaps, missing, files, shaders, skipped, fatal].some((used) => used.includes(p)));
  const ran = loaded ? `${report.virtual_seconds.toFixed(1)} s of the game's clock` : "";
  const checks = {
    loads: loaded ? pass("the file is a game the loader takes")
      : cut ? unchecked("ended from outside before it reported")
      : error ? fail(error) : fail(`the emulator itself ended (exit ${exit}) without a report`),
    "no crash": !loaded ? unchecked("it did not start")
      : died && files.length > 0 ? unchecked(`${report.status} after ${ran}, after the console's system file ${wantedFiles(files)} was refused: add it with --system-file${listed(fatal)}`)
      : died ? fail(`${report.status} after ${ran}${report.crash_pc ? `, at ${report.crash_pc}` : ""}${listed(fatal)}`)
      : cut ? unchecked(`cut short after ${ran}`)
      : pass(`none in ${ran}`),
    services: !loaded || report.svcs === 0 ? unchecked("nothing was asked for") : judgeServices(found, ` in ${ran}`),
    shaders: loaded ? judgeShaders(report, found, [], "; whether they compile is for the browser to show") : unchecked("nothing was drawn in this time"),
    pictures: unchecked(loaded ? `${report.presents} handed over; what they show needs a GPU` : "it did not start"),
    sound: !loaded ? unchecked("it did not start")
      : report.audio_sound_frames === undefined ? unchecked("this voland-cli does not measure its sound")
      : judgeSound({ seconds: report.audio_sound_frames / AUDIO_RATE, left: report.audio_peak_left, right: report.audio_peak_right, pieces: report.audio_silent_pieces, apart: report.audio_sides_apart,
        jumps: report.audio_jumps, blockJumps: report.audio_block_jumps, block: report.audio_block_frames }, unchecked("silent so far")),
    input: unchecked("needs pictures"),
    speed: unchecked("needs the browser"),
    save: unchecked("needs a second start"),
    limits: loaded ? judgeLimits(problems) : unchecked("it did not start"),
    gaps: loaded ? judgeGaps(gapTexts(found), found.incomplete) : unchecked("it did not start"),
  };
  let grade = "nothing";
  if (loaded && !died) grade = report.presents >= MIN_NATIVE_PRESENTS && report.gpu_draws > 0 && !cut ? "boots" : "not checked";
  else if (cut || files.length > 0) grade = "not checked";
  return { grade, checks, others, gaps: gapTexts(found) };
}

/** The native stage's result as text, with the warnings no check used. */
export function formatNative(name, result) {
  const rest = result.others.length > 0 ? `\n  other warnings:${listed(result.others)}` : "";
  return `${formatResult(`${name}, without a GPU`, result)}${rest}`;
}

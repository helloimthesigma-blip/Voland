/** node --test tools/first-check-test.mjs: tools/first-check.mjs, its grading and its runs with stand-ins for the browser and voland-cli. */
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { appendFileSync, chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { DriveFile, UNENDED_LINE_MS } from "./drive-file.mjs";
import { PictureWatch, chanceOfAnswers, distinctScenes, formatNative, formatResult, isBlank, judge, judgeNative, limitsIn, nativeFailure, pageTrouble,
  parseNativeReport, parsePageReport, responded, thumbDifference } from "./first-check-judge.mjs";

const CELLS = 144;
const hex = (v) => Math.round(v).toString(16).padStart(2, "0");
/** A picture: a gradient that starts at `from` and wraps. */
const picture = (from) => Array.from({ length: CELLS }, (_, i) => hex((from + i * 37) % 256)).join("");
const flat = (v) => hex(v).repeat(CELLS);
const answered = { pressed: true, before: picture(0), idle: picture(0), after: picture(90) };
const ignored = { ...answered, after: picture(0) };
const still = { ...ignored, pressed: false };
const probes = (answers, tries, moved, control) => [...Array(answers).fill(answered), ...Array(tries - answers).fill(ignored),
  ...Array(moved).fill({ ...answered, pressed: false }), ...Array(control - moved).fill(still)];
const report = (more = {}) => ({ gpu_draws: 9000, gpu_untranslated_draws: 0, gpu_shaders: 80, skipped_draws: 0, problems: [], ...more });
const problem = (text, count = 1) => ({ count, text });

const good = () => ({ loaded: true, loadError: "", crash: "", ended: true, frames: 9000, waited: 3, longestFreeze: 2,
  thumbs: [picture(0), picture(60), picture(120), picture(180), picture(60)], probes: probes(10, 16, 1, 16),
  sound: { seconds: 60, left: 0.4, right: 0.3, pieces: 0, apart: 9 }, speed: 100, fps: 60, madeFor: null, saves: { "a/save.dat": "11" }, savesError: "", savesAtStart: null,
  report: report(), gpuErrors: [] });
const again = () => ({ ...good(), savesAtStart: { "a/save.dat": "11" } });
const states = (r) => Object.fromEntries(Object.entries(r.checks).map(([k, c]) => [k, c.state]));

test("pictures: flat ones are blank, equal ones one scene", () => {
  assert.ok(isBlank(flat(0)) && isBlank(flat(255)) && isBlank(""));
  assert.ok(!isBlank(picture(0)));
  assert.equal(thumbDifference(flat(0), flat(16)), 16);
  assert.equal(distinctScenes([flat(0), picture(0), picture(0), picture(90), flat(200)]), 2);
});

test("an input counts only when the picture moves more than by itself", () => {
  assert.ok(responded(answered));
  assert.ok(!responded(ignored));
  assert.ok(!responded({ before: picture(0), idle: picture(90), after: picture(180) }), "a film plays on");
});

test("everything seen and good: playable", () => {
  const r = judge(good(), again());
  assert.equal(r.grade, "playable");
  assert.ok(Object.values(states(r)).every((s) => s === "pass"));
});

test("what was not checked is never a pass and keeps a game from playable", () => {
  for (const [name, change] of [["save", { saves: {} }], ["save", { saves: null }], ["sound", { sound: null }], ["speed", { speed: null }],
    ["limits", { report: null }], ["services", { report: null }], ["shaders", { report: null }], ["gaps", { report: null }],
    ["gaps", { report: report({ problems: [problem("gap: file dates: the game asked when a file was made")] }) }]]) {
    const r = judge({ ...good(), ...change }, again());
    assert.equal(r.checks[name].state, "not checked", name);
    assert.equal(r.grade, "in-game", name);
  }
  assert.equal(judge(good(), null).checks.save.state, "not checked");
});

test("each failure is named and lowers the grade", () => {
  const cases = [
    ["sound", { sound: { seconds: 60, left: 0, right: 0, pieces: 0 } }, "in-game"],
    ["speed", { speed: 60 }, "in-game"],
    ["limits", { report: report({ problems: [problem("limit: texture size: texture 1024x1024 is not sampled")] }) }, "in-game"],
    ["services", { report: report({ problems: [problem("[ipc] IFoo: unimplemented command 12")] }) }, "in-game"],
    ["shaders", { report: report({ problems: [problem("[gpu] pixel program 1f00 not translated: 40 varyings")] }) }, "in-game"],
    ["shaders", { report: report({ gpu_untranslated_draws: 3000 }) }, "in-game"],
    ["shaders", { gpuErrors: ["gpu: WebGPU: Invalid CommandBuffer"] }, "in-game"],
    ["no crash", { crash: "crashed: svcBreak" }, "boots"],
    ["no crash", { longestFreeze: 45 }, "boots"],
    ["pictures", { frames: 5, thumbs: [] }, "nothing"],
    ["pictures", { thumbs: [flat(0), flat(0), flat(9)] }, "nothing"],
    ["loads", { loaded: false, loadError: "not a game", thumbs: [], probes: [], frames: 0 }, "nothing"],
  ];
  for (const [name, change, grade] of cases) {
    const r = judge({ ...good(), ...change }, again());
    assert.equal(r.checks[name].state, "fail", name);
    assert.equal(r.grade, grade, name);
  }
});

test("a session cut short, few scenes or no answer to input: not in-game", () => {
  assert.equal(judge({ ...good(), ended: false }, again()).grade, "boots");
  assert.equal(judge({ ...good(), thumbs: [picture(0), picture(90)] }, again()).grade, "boots");
  const r = judge({ ...good(), probes: probes(0, 16, 0, 16) }, again());
  assert.equal(r.checks.input.state, "not checked");
  assert.equal(r.grade, "boots");
});

test("a browser that does not answer: nothing is said against the game, and why", () => {
  const silent = "no answer within 30 s", nothing = { ended: false, silent, thumbs: [], frames: 0, sound: { seconds: 0, left: 0, right: 0, pieces: 0 } };
  const early = judge({ ...good(), ...nothing }, null);
  assert.equal(early.grade, "not checked");
  for (const name of ["no crash", "pictures", "sound"]) {
    assert.equal(early.checks[name].state, "not checked", name);
    assert.match(early.checks[name].detail, /no answer within 30 s: a hung game and a hung tool look the same here/, name);
  }
  assert.equal(judge({ ...good(), ended: false, silent }, null).grade, "boots", "what was seen before counts");
  assert.equal(judge({ ...good(), ...nothing, crash: "crashed" }, null).checks["no crash"].state, "fail");
  const save = judge(good(), { ...again(), ended: false, silent, frames: 0, longestFreeze: 45 }).checks.save;
  assert.equal(save.state, "not checked");
  assert.match(save.detail, /the second start: no answer within 30 s: a hung game and a hung tool look the same here/);
});

test("a save must be the same at the second start, and the game run over it", () => {
  assert.equal(judge(good(), { ...again(), savesAtStart: {} }).checks.save.state, "fail");
  assert.equal(judge(good(), { ...again(), savesAtStart: { "a/save.dat": "22" } }).checks.save.state, "fail");
  assert.equal(judge(good(), { ...again(), crash: "crashed" }).checks.save.state, "fail");
  assert.equal(judge(good(), { ...again(), frames: 3 }).checks.save.state, "fail");
  assert.equal(judge(good(), { ...again(), loaded: false, loadError: "no" }).checks.save.state, "fail");
  const frozen = judge(good(), { ...again(), longestFreeze: 45, frames: 70 });
  assert.equal(frozen.checks.save.state, "fail", "a game that hangs over its own save");
  assert.equal(frozen.grade, "in-game");
  assert.equal(judge(good(), { ...again(), thumbs: [flat(0), flat(0)] }).checks.save.state, "fail", "a black second start");
  assert.equal(judge(good(), { ...again(), ended: false }).checks.save.state, "not checked");
});

test("saves that could not be taken out are not lost saves, and not none", () => {
  const first = judge({ ...good(), saves: null, savesError: "failed: a dialog in front" }, null).checks.save;
  assert.equal(first.state, "not checked");
  assert.match(first.detail, /a dialog in front/);
  const second = judge(good(), { ...again(), savesAtStart: null, savesError: "failed: a dialog in front" }).checks.save;
  assert.equal(second.state, "not checked");
  assert.match(second.detail, /a dialog in front/);
});

test("a demo that moves by itself does not answer input", () => {
  const input = (...of) => judge({ ...good(), probes: probes(...of) }, again()).checks.input.state;
  assert.equal(input(2, 35, 0, 35), "not checked", "two of 35 are chance");
  assert.equal(input(9, 18, 9, 18), "not checked", "as often without an input");
  assert.equal(input(16, 16, 0, 0), "not checked", "nothing to compare with");
  assert.equal(input(10, 16, 1, 16), "pass");
  assert.ok(Math.abs(chanceOfAnswers(3, 3, 0, 3) - 1 / 20) < 1e-12 && chanceOfAnswers(0, 5, 0, 5) === 1);
  /* A deaf game with a cut every 7 s, tried as play() does. */
  let passed = 0, seed = 1;
  const random = () => { seed = (seed * 48271) % 2147483647; return seed / 2147483647; };
  const RUNS = 300, CUT = 7;
  for (let run = 0; run < RUNS; run++) {
    const tries = [];
    for (let at = random() * CUT; at < 300;) {
      const pressed = random() < 0.5, cut = (from, to) => Math.floor(from / CUT) !== Math.floor(to / CUT);
      const quiet = !cut(at, at + 1.1), moved = cut(at + 1.1, at + 1.9);
      tries.push({ pressed, before: picture(0), idle: quiet ? picture(0) : picture(90), after: picture((quiet ? 0 : 90) + (moved ? 90 : 0)) });
      at += pressed ? 6.6 : 2;
    }
    if (judge({ ...good(), probes: tries }, again()).checks.input.state === "pass") passed++;
  }
  assert.ok(passed <= RUNS * 0.02, `${passed} of ${RUNS} deaf games passed`);
});

test("full clock with few pictures is not full speed", () => {
  const speed = (fps, madeFor = null) => judge({ ...good(), fps, madeFor }, again()).checks.speed.state;
  assert.equal(speed(0), "fail");
  assert.equal(speed(3), "fail");
  assert.equal(speed(30), "not checked");
  assert.equal(speed(30, 30), "pass");
  assert.equal(speed(24, 30), "fail");
  assert.equal(speed(59.7), "pass");
  assert.equal(speed(15, 15), "pass", "the person said so");
  assert.equal(speed(10, 10), "pass");
  assert.equal(speed(12, 15), "fail");
  assert.equal(speed(15), "fail", "nobody said so");
});

test("a residue in the mixer is not sound", () => {
  assert.equal(judge({ ...good(), sound: { seconds: 60, left: 0.00001, right: 0, pieces: 0 } }, again()).checks.sound.state, "fail");
  assert.equal(native(["audio_peak_left 0.000010", "audio_peak_right 0"]).checks.sound.state, "not checked");
});

test("sound with holes, or on one side only, is not sound that is right", () => {
  const sound = (change) => judge({ ...good(), sound: { ...good().sound, ...change } }, again()).checks.sound;
  assert.equal(sound({ pieces: 1700 }).state, "fail", "28 a second");
  assert.match(sound({ pieces: 1700 }).detail, /1700 hole\(s\) in 60 s/);
  assert.equal(sound({ pieces: 31 }).state, "fail");
  assert.equal(sound({ pieces: 30 }).state, "pass", "a few while it loads");
  assert.equal(sound({ seconds: 4, pieces: 5 }).state, "pass");
  assert.equal(sound({ seconds: 10, pieces: 20 }).state, "fail", "two a second, however long it was silent before");
  assert.equal(sound({ seconds: 10, pieces: 0 }).state, "pass");
  assert.deepEqual([sound({ apart: 0 }).state, native(["audio_sides_apart 0"]).checks.sound.state], ["pass", "pass"]);
  assert.match(sound({ apart: 0 }).detail, /both sides the same in every sample/);
  assert.match(native(["audio_sides_apart 0"]).checks.sound.detail, /both sides the same/);
  assert.doesNotMatch(sound({}).detail + native([]).checks.sound.detail, /both sides/);
  assert.match(sound({ right: 0 }).detail, /only the left side/);
  assert.match(sound({ left: 0 }).detail, /only the right side/);
  assert.equal(sound({ left: 0.01, right: 0 }).state, "pass", "a quiet sound from one side");
  assert.match(sound({ left: 1 }).detail, /may be clipped/);
  assert.doesNotMatch(sound({}).detail, /clipped/);
  const holes = native(["audio_silent_pieces 200"]).checks.sound;
  assert.equal(holes.state, "fail");
  assert.match(holes.detail, /200 hole\(s\) in 8 s/);
  const jumps = (all, there) => native([`audio_jumps ${all}`, `audio_block_jumps ${there}`]).checks.sound;
  assert.equal(jumps(110, 50).state, "fail");
  assert.match(jumps(110, 50).detail, /50 jumps at the same place of 450 blocks of 800 frames/);
  assert.equal(jumps(110, 45).state, "pass", "one block in ten may be a beat");
  assert.equal(jumps(210, 50).state, "pass", "a hard-edged tone");
  const katana = native(["audio_sound_frames 1929000", "audio_block_frames 800", "audio_jumps 1314", "audio_block_jumps 660"]).checks.sound;
  assert.equal(katana.state, "fail", "Katana ZERO until 2026-12-30, whatever block length came last");
  const late = (pieces) => native(["audio_frames 14400000", "audio_sound_frames 480000", `audio_silent_pieces ${pieces}`]).checks.sound;
  assert.equal(late(20).state, "fail", "five minutes put out, ten seconds of them sound");
  assert.match(late(20).detail, /20 hole\(s\) in 10 s of sound/);
  assert.equal(late(0).state, "pass");
  const old = judgeNative({ exit: 3, error: "", cut: false, report: parseNativeReport(REPORT.filter((l) => !l.startsWith("audio_sound_frames")).join("\n")) });
  assert.equal(old.checks.sound.state, "not checked", "an older voland-cli");
});

test("a freeze is counted up to the last reading", () => {
  const w = new PictureWatch();
  for (const [at, frames] of [[100, 5], [107, 200], [114, 200], [129, 200]]) w.note(at, frames);
  assert.equal(w.longest, 22);
  w.note(140, 200);
  assert.deepEqual([w.still, w.longest], [33, 33]);
  w.note(141, 201);
  assert.deepEqual([w.still, w.longest], [0, 33]);
});

test("a late first picture is no freeze, and none at all no pass", () => {
  const late = new PictureWatch(), never = new PictureWatch(), stops = new PictureWatch();
  for (let at = 0; at <= 90; at++) {
    late.note(at, at < 45 ? 0 : at * 60);
    never.note(at, 0);
    stops.note(at, at < 45 ? 0 : Math.min(at, 50));
  }
  assert.deepEqual([late.waited, late.longest], [45, 0]);
  assert.deepEqual([never.waited, never.longest, never.still], [90, 0, 90]);
  assert.deepEqual([stops.waited, stops.longest], [45, 40]);
  const of = (w, session) => ({ ...session, waited: w.waited, longestFreeze: w.longest });
  const slow = judge(of(late, good()), of(late, again()));
  assert.equal(slow.grade, "playable");
  assert.match(slow.checks["no crash"].detail, /its first picture took 45 s/);
  assert.match(slow.checks.save.detail, /its first picture took 45 s/);
  assert.doesNotMatch(judge(good(), again()).checks["no crash"].detail, /first picture/);
  const black = { ...of(never, good()), frames: 0, thumbs: [], probes: [] };
  const none = judge(black, null);
  assert.equal(none.grade, "nothing");
  assert.equal(none.checks["no crash"].state, "fail");
  assert.match(none.checks["no crash"].detail, /no picture in 90 s/);
  const over = judge(good(), { ...of(never, again()), frames: 0, thumbs: [], probes: [] }).checks.save;
  assert.equal(over.state, "fail");
  assert.match(over.detail, /no picture in 90 s/);
  assert.equal(judge(of(stops, good()), again()).checks["no crash"].state, "fail", "it draws late, then stops");
  assert.equal(judge(good(), of(stops, again())).checks.save.state, "fail");
});

test("a session without a report takes away passes, not failures", () => {
  const bad = report({ gpu_untranslated_draws: 5, problems: [problem("[ipc] IFoo: unimplemented command 12")] });
  const mute = { report: null, ended: false, crash: "the browser run ended" };
  for (const [first, second] of [[{ ...good(), report: bad }, { ...again(), ...mute }], [{ ...good(), report: null }, { ...again(), report: bad }]]) {
    const r = judge(first, second);
    assert.equal(r.checks.services.state, "fail");
    assert.match(r.checks.services.detail, /IFoo: unimplemented command 12/);
    assert.equal(r.checks.shaders.state, "fail");
  }
  const clean = judge(good(), { ...again(), ...mute });
  for (const name of ["services", "shaders"]) {
    assert.equal(clean.checks[name].state, "not checked", name);
    assert.match(clean.checks[name].detail, /the second session left no report/);
  }
  assert.match(judge({ ...good(), report: null }, again()).checks.services.detail, /the first session left no report/);
  assert.equal(judge({ ...good(), report: null }, { ...again(), report: null }).checks.services.state, "not checked");
});

test("what failed without a GPU keeps the game from playable", () => {
  const r = judge(good(), again(), native(["problem 3\t[WARN ] [ipc] IFoo: unimplemented command 12", "gpu_untranslated_draws 3000"]));
  assert.equal(r.checks.services.state, "fail");
  assert.match(r.checks.shaders.detail, /without a GPU: 3000 draws untranslated beside 9000 carried out/);
  assert.equal(r.grade, "in-game");
  assert.equal(judge(good(), again(), native([])).grade, "playable", "what it could not check does not count");
  assert.equal(judge(good(), { ...again(), report: report({ gpu_untranslated_draws: 1 }) }).checks.shaders.state, "fail", "the second session counts");
});

test("the page's report and log are read", () => {
  const text = ["State: running", "", "Renderer: draws=5 skippedDraws=2 shaderFaults=0 gpuDraws=90 untranslatedGpuDraws=7 translatedShaders=4 presents=9", "",
    "Graphics:", "        3x  [gpu] pixel program 1f00 not translated: 40 varyings", "        1x  (other distinct problems not kept)"].join("\n");
  assert.deepEqual(parsePageReport(text), { gpu_draws: 90, gpu_untranslated_draws: 7, gpu_shaders: 4, skipped_draws: 2,
    problems: [problem("[gpu] pixel program 1f00 not translated: 40 varyings", 3), problem("(other distinct problems not kept)")] });
  assert.equal(parsePageReport("Renderer: \n"), null, "no core");
  assert.equal(parsePageReport(""), null);
  assert.deepEqual(pageTrouble(["  console: [ERROR] gpu: WebGPU: [Invalid Texture]", "  log: [ERROR] gpu: WebGPU: [Invalid Texture]", "  log: [WARN ] gpu: draw samples unknown texture 5",
    "  log: [WARN ] gpu: [gpu] draw skipped: vertex program declares texture 3 texture_3d<f32>, bound 2d",
    "  log: [WARN ] gpu: [gpu] pipeline refused by the device, its draws skipped (vertex program 9 B): x",
    "  log: [WARN ] [gpu] draw skipped: RT0 unusable", "WebGPU: in no log line"].join("\n")), ["gpu: WebGPU: [Invalid Texture]", "gpu: draw samples unknown texture 5",
    "gpu: [gpu] draw skipped: vertex program declares texture 3 texture_3d<f32>, bound 2d",
    "gpu: [gpu] pipeline refused by the device, its draws skipped (vertex program 9 B): x"]);
});

test("the text names the grade and every check, and never says finished", () => {
  const text = formatResult("game", judge({ ...good(), saves: {} }, null));
  assert.match(text, /^game: IN-GAME\n/);
  assert.match(text, /NOT CHECKED\s+save/);
  assert.equal(text.split("\n").length, 13);
});

const REPORT = ["status running", "slices 90000", "virtual_seconds 7.500", "svcs 5000", "audio_frames 360000", "audio_peak_left 0.250000", "audio_peak_right 0.200000", "audio_sound_frames 360000", "audio_silent_pieces 0", "audio_sides_apart 9", "audio_block_frames 800", "audio_jumps 30", "audio_block_jumps 2",
  "presents 300", "gpu_draws 9000", "gpu_untranslated_draws 0", "gpu_shaders 80"];
const native = (lines, more = {}) => judgeNative({ exit: 3, error: "", cut: false, report: parseNativeReport([...REPORT, ...lines].join("\n")), ...more });

test("without a GPU: a clean run boots, and what needs a GPU is not checked", () => {
  const r = native([]);
  assert.equal(r.grade, "boots");
  assert.deepEqual(states(r), { loads: "pass", "no crash": "pass", services: "pass", shaders: "pass", pictures: "not checked",
    sound: "pass", input: "not checked", speed: "not checked", save: "not checked", limits: "pass", gaps: "pass" });
});

test("without a GPU: missing commands and shaders are listed", () => {
  const r = native(["problem 3\t[WARN ] [ipc] IFoo: unimplemented command 12", "problem 1\t[WARN ] [gpu] pixel program 1f00 not translated: 40 varyings",
    "problem 2\t[WARN ] [ipc] IFileSystem:OpenFile failed: 0x202"]);
  assert.equal(r.checks.services.state, "fail");
  assert.match(r.checks.services.detail, /3x \[ipc\] IFoo: unimplemented command 12/);
  assert.equal(r.checks.shaders.state, "fail");
  assert.match(formatNative("x", r), /other warnings:\n +2x \[ipc\] IFileSystem:OpenFile failed/);
});

test("without a GPU: a crash after a missing system file is not held against the game", () => {
  const line = "problem 1\t[WARN ] [fs] OpenDataStorageByDataId(0100000000000823): system archives are not shipped (§1.6); add your console's copy";
  const crash = native([line, "status crashed"]);
  assert.equal(crash.grade, "not checked");
  assert.equal(crash.checks["no crash"].state, "not checked");
  assert.match(crash.checks["no crash"].detail, /0100000000000823.*--system-file/);
  assert.equal(crash.checks.services.state, "fail");
  assert.equal(native([line]).grade, "boots", "a game that goes on without it does boot");
});

test("without a GPU: a bad file, a crash and a run too short are told apart", () => {
  const bad = judgeNative({ exit: 66, error: "load failed: not an NCA", cut: false, report: null });
  assert.equal(bad.grade, "nothing");
  assert.match(bad.checks.loads.detail, /not an NCA/);
  const crash = native(["status crashed", "crash_pc 0x80001234"]);
  assert.equal(crash.grade, "nothing");
  assert.match(crash.checks["no crash"].detail, /crashed after 7.5 s.*0x80001234/);
  const early = native(["presents 0", "gpu_draws 0", "gpu_shaders 0", "audio_peak_left 0", "audio_peak_right 0"]);
  assert.equal(early.grade, "not checked");
  assert.equal(early.checks.shaders.state, "not checked");
  assert.equal(early.checks.sound.state, "not checked");
  assert.equal(judgeNative({ exit: 66, error: "load failed: not an NCA", cut: false, report: parseNativeReport(REPORT.join("\n")) }).grade, "nothing",
    "a report the run did not write");
  const cut = judgeNative({ exit: "SIGKILL", error: "", cut: true, report: null });
  assert.equal(cut.grade, "not checked");
  assert.ok(Object.values(states(cut)).every((s) => s === "not checked"));
  assert.equal(judgeNative({ exit: "SIGSEGV", error: "", cut: false, report: null }).grade, "nothing", "the emulator itself crashed");
});

test("without a GPU: draws lost for another reason than translation are seen", () => {
  for (const line of ["[gpu] draw of 40000000 bytes exceeds the stream's record limit: dropped",
    "[gpu] vertex program 1f00 faults in the interpreter: its draws are dropped"])
    assert.equal(native([`problem 9\t[WARN ] ${line}`]).checks.shaders.state, "fail", line);
  const skipped = native(["skipped_draws 7", "problem 7\t[WARN ] [gpu] draw skipped: RT0 unusable"]).checks.shaders;
  assert.equal(skipped.state, "not checked");
  assert.match(skipped.detail, /7 draws skipped.*\n +7x \[gpu\] draw skipped: RT0/);
});

test("every draw left out is said, with the reason, and is no pass", () => {
  const why = "[gpu] draw skipped: RT0 ok (fmt 0xd5 1920x1080 @105190000), CT_WRITE 0x0";
  const lost = (count) => native(["gpu_draws 0", `skipped_draws ${count}`, `problem 1\t[WARN ] ${why}`]);
  const all = lost(2426);
  assert.equal(all.checks.shaders.state, "fail");
  assert.match(all.checks.shaders.detail, /every draw was left out, all 2426\n +1x \[gpu\] draw skipped: RT0 ok .*CT_WRITE 0x0/);
  assert.equal(all.grade, "not checked", "300 pictures handed over, with nothing in them");
  assert.equal(lost(3).checks.shaders.state, "not checked", "a run that ended with the first pictures");
  assert.match(lost(3).checks.shaders.detail, /every draw was left out, all 3\n.*CT_WRITE 0x0\n +too few to tell/);
  assert.equal(native(["gpu_draws 0"]).checks.shaders.detail, "nothing was drawn in this time");
  const none = report({ gpu_draws: 0, skipped_draws: 900, problems: [problem(why)] });
  const page = judge({ ...good(), report: none }, { ...again(), report: none });
  assert.equal(page.checks.shaders.state, "fail");
  const refused = judge({ ...good(), report: report({ gpu_draws: 0 }), gpuErrors: ["WebGPU device lost"] }, null);
  assert.match(refused.checks.shaders.detail, /WebGPU device lost/);
  /* Draws lost to a shader or the GPU, whatever else was left out: a fault, with its count and reason. */
  const shader = "[gpu] pixel program 1f00 not translated: 2 unknown";
  for (const skipped of [0, 3, 900]) {
    const r = native(["gpu_draws 0", `skipped_draws ${skipped}`, "gpu_untranslated_draws 3000", `problem 3000\t[WARN ] ${shader}`]);
    assert.equal(r.checks.shaders.state, "fail", String(skipped));
    assert.match(r.checks.shaders.detail, new RegExp(`no draw was carried out: 3000 untranslated, ${skipped} skipped\n +3000x .*1f00 not translated`));
    const gone = judge({ ...good(), report: report({ gpu_draws: 0, skipped_draws: skipped, problems: skipped ? [problem(why)] : [] }), gpuErrors: ["WebGPU device lost"] }, null);
    assert.equal(gone.checks.shaders.state, "fail", String(skipped));
    assert.match(gone.checks.shaders.detail, new RegExp(`no draw was carried out: 0 untranslated, ${skipped} skipped, and the GPU reported errors\n(.*\n)* +WebGPU device lost`));
  }
});

test("a full list of problems is no clean one", () => {
  const r = native(["problem 12\t(other distinct problems not kept)"]);
  for (const name of ["services", "shaders", "limits", "gaps"]) assert.equal(r.checks[name].state, "not checked", name);
  const page = judge({ ...good(), report: report({ problems: [problem("(other distinct problems not kept)", 12)] }) }, again());
  for (const name of ["services", "shaders", "limits", "gaps"]) assert.equal(page.checks[name].state, "not checked", name);
});

test("a voland-cli that could not run or was ended is the check's failure", () => {
  for (const exit of [64, 126, 127, "SIGKILL", "SIGTERM"]) assert.notEqual(nativeFailure({ exit, cut: false }), "", String(exit));
  for (const exit of [0, 1, 2, 3, 66, "SIGSEGV", "SIGABRT"]) assert.equal(nativeFailure({ exit, cut: false }), "", String(exit));
  assert.equal(nativeFailure({ exit: "SIGKILL", cut: true }), "", "its own time limit");
});

/* ---- whole runs, with stand-ins ---- */

const TOOL = join(dirname(fileURLToPath(import.meta.url)), "first-check.mjs");
const DRIVE_FILE = new URL("./drive-file.mjs", import.meta.url).href;
/* perf.mjs as far as first-check.mjs sees it. The game file says how it goes, as JSON. */
const FAKE_PERF = `import { appendFileSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { DriveFile } from ${JSON.stringify(DRIVE_FILE)};
const arg = (name) => process.argv[process.argv.indexOf(name) + 1];
const how = JSON.parse(readFileSync(arg("--game"), "utf8"));
appendFileSync(join(dirname(arg("--drive")), "events"), basename(arg("--drive"), ".drive") + (process.argv.includes("--no-build") ? "" : " with a build") + "\\n");
if (how.freeThen !== undefined) writeFileSync(join(dirname(arg("--game")), "free"), how.freeThen);
if (how.before) { console.error(how.before); process.exit(how.exit); }
console.log("drive: waiting for commands");
if (how.log) console.log(how.log);
let done = 0, frames = 0, readings = 0;
const began = Date.now(), wait = (arg("--drive").endsWith("second.drive") ? how.secondDrawsAfter : how.drawsAfter) ?? 0;
const stops = arg("--drive").endsWith("second.drive") ? how.secondStopsAt : how.stopsAt;
const answer = (line) => {
  const [cmd, path, ...rest] = line.split(" ");
  if (cmd === "eval" && line.includes("run-state") && how.state) return how.state;
  if (cmd === "eval" && line.includes("run-state")) return JSON.stringify({ state: "running", detail: "", frames: Date.now() - began < wait * 1000 || ++readings > stops ? frames : frames += 100, audio: 1, peak: 0.5 });
  if (cmd === "eval") return (arg("--drive").endsWith("second.drive") ? how.secondPicture : undefined) ?? how.picture ?? "0f".repeat(144);
  if (cmd === "measure") return "fps 60.00 virtual 100.0% of real time";
  if (cmd === "export-saves" && how.saves) return how.saves;
  if (cmd === "export-saves") { /* a tar of one empty file */
    writeFileSync(path, Buffer.concat([Buffer.from("save.dat".padEnd(124, "\\0") + "0".padEnd(32, "\\0") + "0"), Buffer.alloc(2048)]));
    return path;
  }
  if (cmd === "evalfile") writeFileSync(path, how.report ?? "");
  return "";
};
/* how.cutIn: an answer with these words comes in two parts, cut in their middle byte, with how.between on the other stream in
 * between (how.cutOff: nothing more, the run ends). The pause is four times as long as first-check.mjs waits between two looks. */
const say = async (text) => {
  const bytes = Buffer.from(text + "\\n"), at = how.cutIn ? bytes.lastIndexOf(how.cutIn) : -1;
  const cut = at < 0 ? 0 : at + (Buffer.byteLength(how.cutIn) >> 1);
  if (cut > 0) {
    process.stdout.write(bytes.subarray(0, cut));
    if (how.between) console.error(how.between);
    await new Promise((r) => { setTimeout(r, 200); });
    if (how.cutOff) process.exit(how.exit);
  }
  process.stdout.write(bytes.subarray(cut));
};
const drive = new DriveFile(arg("--drive"));
for (;;) {
  const lines = drive.lines();
  if (lines[done] === "go") process.exit(0);
  if (done < lines.length) {
    if (how.exitAt === done) { console.error("run-guard: GPU FAULT - the page crashed"); process.exit(how.exit); }
    const line = lines[done++];
    await say("drive: " + done + " done " + line + " " + answer(line));
  } else await new Promise((r) => { setTimeout(r, 5); });
}
`;
/* A minute in four seconds, for first-check.mjs's own clock and its stand-in's. */
const FAST = 15;
const fastClock = (times) => `data:text/javascript,${encodeURIComponent(`const now = Date.now, began = now(); Date.now = () => began + (now() - began) * ${times};`)}`;
/* `events` in the result: what was started, in order. `npx` is a stand-in too: it notes the build, and leaves how.freeBuilt percent of memory. */
function run(how, args = [], prepare = () => undefined, times = FAST) {
  const dir = mkdtempSync(join(tmpdir(), "first-check-test-"));
  try {
    const perf = join(dir, "perf.mjs"), game = join(dir, "game.nca"), out = join(dir, "out"), cli = join(dir, "cli");
    writeFileSync(perf, FAKE_PERF);
    writeFileSync(game, JSON.stringify(how));
    mkdirSync(out);
    writeFileSync(join(dir, "free"), how.free ?? "90");
    mkdirSync(join(dir, "bin"));
    writeFileSync(join(dir, "bin", "npx"), `#!/bin/sh\necho "$1 $2" >> "${out}/events"\n${how.freeBuilt ? `echo ${how.freeBuilt} > "${dir}/free"` : ":"}\nexit ${how.buildExit ?? 0}\n`);
    chmodSync(join(dir, "bin", "npx"), 0o755);
    prepare({ out, cli });
    const r = spawnSync(process.execPath, [TOOL, "--game", game, "--out", out, "--perf", perf, "--minutes", "0.1", ...args.map((a) => a.replace("DIR", dir))],
      { encoding: "utf8", timeout: 60_000, env: { ...process.env, PATH: `${join(dir, "bin")}:${process.env.PATH}`, NODE_OPTIONS: `${process.env.NODE_OPTIONS ?? ""} --import ${fastClock(times)}` } });
    const read = (name) => (existsSync(join(out, name)) ? readFileSync(join(out, name), "utf8") : "");
    return { code: r.status, text: `${r.stdout}${r.stderr}`, result: read("result.txt"), json: JSON.parse(read("result.json") || "{}"),
      events: read("events").split("\n").filter(Boolean) };
  } finally {
    rmSync(dir, { recursive: true, force: true }); /* made above */
  }
}
const script = (body) => ({ cli }) => { writeFileSync(cli, `#!/bin/sh\n${body}\n`); chmodSync(cli, 0o755); };

test("a check that could not run is no grade and an error", () => {
  const cases = [
    [{ before: "perf.mjs: REFUSED - the GPU sentinel tripped\nFind out why first", exit: 4 }, /REFUSED - the GPU sentinel tripped/],
    [{ before: "Error: npx exited with 1", exit: 1 }, /npx exited with 1/],
    [{ before: "Error: port 4877 already has a server", exit: 1 }, /port 4877/],
    [{ exitAt: 2, exit: 1, saves: "no game saves stored" }, /the browser run ended \(exit 1\)/],
    [{ picture: "throws TypeError: Failed to execute 'drawImage'" }, /the page cannot be read: throws TypeError: Failed to execute 'drawImage'/],
    [{ state: "throws ReferenceError: gone" }, /the page cannot be read: throws ReferenceError/],
    [{ state: "no JSON" }, /JSON/],
    [{ secondPicture: "throws TypeError: no canvas" }, /the page cannot be read: throws TypeError: no canvas/],
    [{ report: "throws TypeError: no report" }, /the page cannot be read: throws TypeError: no report/],
  ];
  for (const [how, why] of cases) {
    const r = run(how);
    assert.equal(r.code, 1, r.text);
    assert.match(r.result, /^game: CHECK FAILED\n/);
    assert.match(r.result, why);
    assert.equal(r.json.grade, undefined);
  }
  assert.equal(run({}, ["--cli", "DIR/nothing", "--native-only"]).code, 1, "no voland-cli");
  assert.equal(run({}, ["--cli", "DIR/cli", "--native-only"], script("exit 64")).code, 1, "an option it does not know");
});

test("nothing starts with less free memory than asked for", () => {
  const started = "echo cli >> \"$(dirname \"$0\")/out/events\"; exit 64";
  const guarded = ["--free-from", "DIR/free", "--min-free", "40"], native = ["--cli", "DIR/cli", "--native-only", ...guarded];
  const low = run({ free: "39" }, native, script(started));
  assert.equal(low.code, 1);
  assert.match(low.result, /CHECK FAILED\n.*not started: 39% of the memory free, 40% wanted/);
  assert.deepEqual(low.events, []);
  assert.deepEqual(run({ free: "40" }, native, script(started)).events, ["cli"]);
  const unknown = run({ free: "no number" }, native, script(started));
  assert.match(unknown.result, /CHECK FAILED\n.*free memory cannot be read here/);
  assert.deepEqual(unknown.events, []);
  const real = run({}, ["--cli", "DIR/cli", "--native-only", "--min-free", "1"], script(started)); /* this machine's own reading */
  assert.deepEqual(real.events, ["cli"], real.result);
});

test("the memory is read before the page is built and again after it", () => {
  const guarded = ["--free-from", "DIR/free", "--min-free", "40"];
  const taken = run({ freeBuilt: 10 }, guarded);
  assert.match(taken.result, /not started: 10% of the memory free/);
  assert.deepEqual(taken.events, ["vite build"]);
  const low = run({ free: "10" }, guarded);
  assert.match(low.result, /not started: 10% of the memory free/);
  assert.deepEqual(low.events, []);
  assert.deepEqual(run({}, guarded).events, ["vite build", "first", "second"]);
  assert.deepEqual(run({}, [...guarded, "--no-build"]).events, ["first", "second"]);
  const broken = run({ buildExit: 1 });
  assert.match(broken.result, /CHECK FAILED\n.*the build failed/);
  assert.deepEqual(broken.events, ["vite build"]);
});

test("the second session starts only with the memory for it", () => {
  for (const [freeThen, why] of [["20", /not started: 20% of the memory free, 40% wanted/], ["", /free memory cannot be read here/]]) {
    const r = run({ freeThen }, ["--free-from", "DIR/free", "--min-free", "40", "--no-build"]);
    assert.equal(r.code, 0, r.text);
    assert.deepEqual(r.events, ["first"]);
    assert.match(r.result, why);
    assert.equal(r.json.checks.save.state, "not checked");
  }
  for (const percent of ["100", "0", "0.4", "", "-1", "forty"]) {
    const r = run({}, ["--min-free", percent]);
    assert.match(r.text, /--min-free: a whole number from 1 to 99/, percent);
    assert.deepEqual(r.events, [], percent);
  }
  const alone = judge({ ...good(), noSecond: "not started: 20% of the memory free, 40% wanted" }, null);
  assert.equal(alone.checks.save.state, "not checked");
  assert.match(alone.checks.save.detail, /20% of the memory free/);
});

test("a file the page refuses, and a page that crashes in the game, are results", () => {
  const refused = run({ before: "Error: the game did not load: This file is not a game", exit: 1 });
  assert.equal(refused.code, 0, refused.text);
  assert.match(refused.result, /^game: NOTHING\n +FAIL +loads +This file is not a game/);
  const crashed = run({ exitAt: 6, exit: 3 });
  assert.equal(crashed.code, 0, crashed.text);
  assert.match(crashed.result, /FAIL +no crash +the browser run ended \(exit 3\): run-guard: GPU FAULT - the page crashed/);
});

test("a run keeps what the page and the export said", () => {
  const r = run({ saves: "failed: TimeoutError", log: "  console: [ERROR] gpu: WebGPU: [Invalid Texture]",
    report: "Renderer: skippedDraws=0 gpuDraws=90 untranslatedGpuDraws=0 translatedShaders=4\n" });
  assert.equal(r.code, 0, r.text);
  assert.match(r.result, /NOT CHECKED +save +the saves could not be taken out: failed: TimeoutError/);
  assert.match(r.result, /FAIL +shaders .*\n +gpu: WebGPU: \[Invalid Texture\]/);
  assert.match(r.result, /PASS +no crash/);
});

test("a game that stops just before the end of a session has stopped", () => {
  const first = run({ stopsAt: 2, saves: "no game saves stored" });
  assert.match(first.result, /FAIL +no crash +no new picture for \d\d s/, first.text);
  const second = run({ secondStopsAt: 4 });
  assert.match(second.result, /PASS +no crash/, second.text);
  assert.match(second.result, /FAIL +save +the second start with the save stood still for \d\d s/);
});

test("a session's time begins with the first picture, and a game without any ends", () => {
  const late = run({ drawsAfter: 40, secondDrawsAfter: 100, picture: picture(0) });
  assert.match(late.result, /PASS +no crash +ran to the end of the session; its first picture took \d{2,} s/, late.text);
  assert.match(late.result, /PASS +save .*its first picture took \d{2,} s/);
  assert.ok(late.json.first.probes.length > 0 && late.json.second.probes.length > 0, "it was played after that");
  const never = run({ drawsAfter: 1e6 }, [], undefined, 2 * FAST);
  assert.match(never.result, /^game: NOTHING\n/, never.text);
  assert.match(never.result, /FAIL +no crash +no picture in \d{3,} s/);
});

test("an answer counts when its line is whole", () => {
  /* Cut in the command it repeats, in the value, and with the other stream's line before the rest. */
  for (const how of [{ cutIn: "eval (()" }, { cutIn: '"running"' }, { cutIn: '"running"', between: "  console: a line of the page's" }, { cutIn: "100.0%" }]) {
    const r = run({ ...how, picture: picture(0) });
    assert.equal(r.code, 0, `${JSON.stringify(how)}: ${r.text}`);
    assert.match(r.result, /PASS +no crash/, JSON.stringify(how));
    assert.equal(r.json.first.speed, 100, JSON.stringify(how));
  }
  const state = JSON.stringify({ state: "crashed", detail: "Pok\u00e9", frames: 500, sound: null });
  assert.match(run({ state, cutIn: "\u00e9" }).result, /FAIL +no crash +crashed: Pok\u00e9/, "cut in a character");
  const off = run({ cutIn: '"running"', cutOff: true, exit: 3 });
  assert.match(off.result, /FAIL +no crash +the browser run ended \(exit 3\)/, off.text);
});

test("a command counts with its newline, or once nothing more comes", () => {
  const dir = mkdtempSync(join(tmpdir(), "drive-file-test-"));
  try {
    const path = join(dir, "drive");
    let now = 5;
    const drive = new DriveFile(path, () => now);
    assert.deepEqual(drive.lines(), [], "no file yet");
    writeFileSync(path, "\n  press z 200  \n\npress Arr");
    assert.deepEqual(drive.lines(), ["press z 200"]);
    now += UNENDED_LINE_MS - 1;
    assert.deepEqual(drive.lines(), ["press z 200"]);
    appendFileSync(path, "owDown 1");
    now += 1;
    assert.deepEqual(drive.lines(), ["press z 200"], "it grew: a second from now");
    appendFileSync(path, "50\n");
    assert.deepEqual(drive.lines(), ["press z 200", "press ArrowDown 150"]);
    appendFileSync(path, "go"); /* by hand, without a newline */
    assert.deepEqual(drive.lines().length, 2);
    now += UNENDED_LINE_MS;
    assert.deepEqual(drive.lines(), ["press z 200", "press ArrowDown 150", "go"]);
    appendFileSync(path, "\n");
    assert.deepEqual(drive.lines(), ["press z 200", "press ArrowDown 150", "go"], "and no fourth when it comes after all");
  } finally {
    rmSync(dir, { recursive: true, force: true }); /* made above */
  }
});

test("an earlier run's files are never this one's", () => {
  const stale = ({ out }) => writeFileSync(join(out, "native.report"), REPORT.join("\n"));
  const r = run({}, ["--cli", "DIR/cli", "--native-only"], (at) => { stale(at); script("echo 'voland-cli: load failed: not an NCA' >&2; exit 66")(at); });
  assert.equal(r.code, 1, r.text);
  assert.match(r.text, /not empty/);
  assert.doesNotMatch(r.text, /BOOTS/);
  const fresh = run({}, ["--cli", "DIR/cli", "--native-only"], script("echo 'voland-cli: load failed: not an NCA' >&2; exit 66"));
  assert.equal(fresh.code, 0, fresh.text);
  assert.match(fresh.text, /NOTHING\n +FAIL +loads +load failed: not an NCA/);
});

test("a folder with white space in its path is refused", () => {
  const r = run({}, ["--out", "DIR/a folder"]);
  assert.equal(r.code, 1);
  assert.match(r.text, /white space/);
});

test("limits that were reached are listed, by either stage", () => {
  const line = "limit: shader length: pixel program 1f00 is longer than 4096 words: not translated, left out";
  const r = native([`problem 1\t[WARN ] ${line}`, "problem 2\t[WARN ] [gpu] something else"]);
  assert.equal(r.checks.limits.state, "fail");
  assert.match(r.checks.limits.detail, /^1 reached\n +shader length: pixel program 1f00/);
  assert.equal(r.checks.shaders.state, "not checked", "listed once, but not every draw was made");
  assert.doesNotMatch(r.checks.shaders.detail, /1f00/);
  assert.equal(r.others.length, 1);
  const mute = { ...again(), report: null, crash: "the browser run ended" };
  assert.equal(judge({ ...good(), report: report({ problems: [problem(line)] }) }, mute).checks.limits.state, "fail", "one report is enough to fail");
  assert.equal(judge(good(), mute).checks.limits.state, "not checked");
  assert.deepEqual(limitsIn(`GPU\n        1x  ${line}\n        1x  a limit\n        3x  ${line}\n`), [line.slice("limit: ".length)]);
  assert.deepEqual(limitsIn("nothing\n"), []);
});

test("what a game quietly did not get is a notice: listed by both stages, no fault and no pass", () => {
  const socket = "gap: network socket: the game asked for a socket: refused, not implemented, abort", dates = "gap: file dates: the game asked when a file was made";
  const r = native([`problem 1\t[WARN ] ${socket}`, "problem 2\t[WARN ] [gpu] something else"]);
  assert.equal(r.grade, "boots");
  assert.equal(r.checks.gaps.state, "not checked");
  assert.match(r.checks.gaps.detail, /^1 met; .*\n +network socket: the game asked/);
  assert.equal(r.checks.services.state, "pass", "a gap's words make it nothing else");
  assert.equal(r.others.length, 1);
  assert.doesNotMatch(formatNative("x", native([`problem 1\t[WARN ] ${socket}`, "status crashed"])).split("gaps")[0], /network socket/);
  const both = judge({ ...good(), report: report({ problems: [problem(dates)] }) }, again(), r);
  assert.equal(both.grade, "in-game");
  assert.match(both.checks.gaps.detail, /^2 met; .*\n +file dates: .*\n +network socket: /);
  assert.equal(judge(good(), again(), r).checks.gaps.state, "not checked", "met without a GPU only");
  assert.match(judge(good(), { ...again(), report: null, crash: "the browser run ended" }).checks.gaps.detail, /the second session left no report/);
  assert.equal(judge(good(), again(), native([])).grade, "playable");
});

/**
 * The Capture button's page half (src/captures.ts), with stand-in workers:
 * what is saved, and what the core is told, for each answer.
 */
import assert from "node:assert/strict";
import { beforeEach, mock, test } from "node:test";

import type { MainToCPUMessage, MainToGPUMessage } from "../../bindings/protocol.ts";
import type { RawPicture } from "../../bindings/picture.ts";
import {
  CAPTURE_FAILED, CAPTURE_REFUSED, captureFileName, handleCaptureMessage, registerCaptureWorkers, subscribeCaptureNote, takePicture,
} from "../../src/captures.ts";
import { setCurrentGame } from "../../src/game-settings.ts";

const picture = (width: number): RawPicture =>
  ({ pixels: new ArrayBuffer(width * 4), width, height: 1, bytesPerRow: width * 4, bgra: false });
const SCREEN = picture(1);
const PHOTO = picture(2);

let sent: string[] = [];
let saved: RawPicture[] = [];
let notes: string[] = [];
subscribeCaptureNote((text) => notes.push(text));

beforeEach(() => {
  sent = [];
  saved = [];
  notes = [];
  setCurrentGame({ titleId: "0100000000000000", name: "A Game" });
  registerCaptureWorkers(
    { postMessage: (m: MainToGPUMessage) => { sent.push(m.type); } },
    { postMessage: (m: MainToCPUMessage) => { sent.push(m.type); } },
    (p) => { saved.push(p); return Promise.resolve(); });
});

/** Lets every settled promise run on. */
const settle = async (): Promise<void> => { for (let i = 0; i < 20; i++) await Promise.resolve(); };

test("the file is named after the game and the local time", () => {
  assert.equal(captureFileName("Mario: Kart/8?", new Date(2026, 11, 3, 4, 5, 6)), "Mario Kart 8 2026-12-03 04-05-06.png");
});

test("the picture on screen is saved and the core told", async () => {
  const done = takePicture();
  assert.deepEqual(sent, ["capture", "capture-button"]);
  assert.equal(handleCaptureMessage({ type: "capture-answer", answer: "screen" }), true);
  assert.equal(handleCaptureMessage({ type: "captured", picture: SCREEN }), true);
  await done;
  assert.deepEqual(saved, [SCREEN]);
  assert.deepEqual(sent, ["capture", "capture-button", "capture-saved"]);
  assert.match(notes[0] ?? "", /^Picture saved to your downloads: A Game .*\.png$/);
});

test("a second press waits for the first", async () => {
  const done = takePicture();
  await takePicture();
  assert.deepEqual(sent, ["capture", "capture-button"]);
  handleCaptureMessage({ type: "captured", picture: SCREEN });
  handleCaptureMessage({ type: "capture-answer", answer: "screen" });
  await done;
  assert.equal(saved.length, 1);
});

test("a title that refuses gets no picture taken", async () => {
  const done = takePicture();
  handleCaptureMessage({ type: "captured", picture: SCREEN });
  handleCaptureMessage({ type: "capture-answer", answer: "refused" });
  await done;
  assert.deepEqual([saved.length, notes, sent.includes("capture-saved")], [0, [CAPTURE_REFUSED], false]);
});

test("a title's own photo is saved instead of the screen", async () => {
  const done = takePicture();
  handleCaptureMessage({ type: "captured", picture: SCREEN });
  handleCaptureMessage({ type: "capture-answer", answer: "game" });
  handleCaptureMessage({ type: "game-photo", picture: PHOTO }); /* at once: before the answer was looked at */
  await done;
  await settle();
  assert.deepEqual(saved, [PHOTO]);
  assert.equal(sent.includes("capture-saved"), false);
});

test("a title that takes the press but saves nothing: the screen, after a wait", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const done = takePicture();
    handleCaptureMessage({ type: "captured", picture: SCREEN });
    handleCaptureMessage({ type: "capture-answer", answer: "game" });
    await settle();
    assert.equal(saved.length, 0);
    mock.timers.tick(3000);
    await done;
    assert.deepEqual(saved, [SCREEN]);
    assert.deepEqual(sent.slice(-1), ["capture-withdraw"]); /* nor may it take one later */
  } finally {
    mock.timers.reset();
  }
});

test("a title's shutter without a press: its photo, or the screen when it asks for that", async () => {
  handleCaptureMessage({ type: "game-photo", picture: PHOTO });
  await settle();
  assert.deepEqual([saved, sent], [[PHOTO], []]);
  handleCaptureMessage({ type: "game-photo", picture: null });
  assert.deepEqual(sent, ["capture"]);
  handleCaptureMessage({ type: "captured", picture: SCREEN });
  await settle();
  assert.deepEqual([saved, sent], [[PHOTO, SCREEN], ["capture", "capture-saved"]]);
});

test("a reply that comes too late is not taken for the next press's", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const first = takePicture();
    handleCaptureMessage({ type: "capture-answer", answer: "screen" });
    await settle();
    mock.timers.tick(5000);
    await first;
    assert.deepEqual([saved.length, notes], [0, [CAPTURE_FAILED]]);
    const second = takePicture();
    handleCaptureMessage({ type: "capture-answer", answer: "screen" });
    handleCaptureMessage({ type: "captured", picture: SCREEN }); /* the first press's */
    await settle();
    assert.equal(saved.length, 0);
    handleCaptureMessage({ type: "captured", picture: PHOTO });
    await second;
    assert.deepEqual(saved, [PHOTO]);
  } finally {
    mock.timers.reset();
  }
});

test("without a game nothing happens", async () => {
  setCurrentGame(null);
  await takePicture();
  assert.deepEqual(sent, []);
});

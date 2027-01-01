/* The made-up recordings are those of tests/sound_meter_test.c. */
import assert from "node:assert/strict";
import { test } from "node:test";

import { PIECE_MAX, PIECE_MIN, SoundMeter } from "../../src/audio/sound-meter.ts";

const RATE = 48000;
const tone = (frames: number, silent: (i: number) => boolean, right = 1): SoundMeter => {
  const meter = new SoundMeter();
  const block = 128;
  for (let at = 0; at < frames; at += block) {
    const l = new Float32Array(block);
    const r = new Float32Array(block);
    for (let i = 0; i < block; i++) {
      l[i] = silent(at + i) ? 0 : 0.25 * Math.cos(((at + i) * 2 * Math.PI * 440) / RATE);
      r[i] = (l[i] ?? 0) * right;
    }
    meter.add(l, r);
  }
  return meter;
};

test("whole sound has no silent pieces", () => {
  const m = tone(RATE, () => false);
  assert.equal(m.silentPieces, 0);
  assert.ok(Math.abs(m.peakLeft - 0.25) < 1e-3 && Math.abs(m.peakRight - 0.25) < 1e-3);
});

test("every second block of 800 frames missing: each is counted", () => {
  const m = tone(RATE, (i) => i % 1600 >= 800);
  assert.ok(m.silentPieces >= 27 && m.silentPieces <= 30, String(m.silentPieces)); // a cut may fall on the wave's zero
});

test("only runs from PIECE_MIN to PIECE_MAX frames count", () => {
  const cut = (length: number): number => tone(RATE, (i) => i >= 1000 && i < 1000 + length).silentPieces;
  assert.deepEqual([cut(PIECE_MIN - 1), cut(PIECE_MIN), cut(PIECE_MAX), cut(PIECE_MAX + 1)], [0, 1, 1, 0]);
});

test("a sound that fades out and one that follows are no fault", () => {
  const m = new SoundMeter();
  const fade = Float32Array.from({ length: 4800 }, (_, i) => 0.25 * (1 - i / 4800) * Math.cos(i / 10));
  m.add(fade, fade);
  m.add(new Float32Array(1000), new Float32Array(1000));
  m.add(fade, fade);
  assert.equal(m.silentPieces, 0);
});

test("holes count against the time that holds sound, however long the silence before", () => {
  const after = (silent: (i: number) => boolean): SoundMeter => tone(RATE * 30, (i) => i < RATE * 20 || silent(i));
  const holes = after((i) => i % (RATE / 2) < 800);
  assert.ok(Math.abs(holes.soundFrames - RATE * 10) < RATE / 10, String(holes.soundFrames));
  assert.ok(holes.silentPieces >= 18 && holes.silentPieces <= 20, String(holes.silentPieces));
  const clean = after(() => false);
  assert.ok(clean.silentPieces === 0 && Math.abs(clean.soundFrames - RATE * 10) < RATE / 10);
});

test("one sound on both sides is told from two", () => {
  const meter = new SoundMeter();
  const same = Float32Array.from({ length: 128 }, (_, i) => Math.sin(i / 7) / 4);
  meter.add(same, same.slice());
  assert.equal(meter.sidesApart, 0);
  meter.add(same, same.map((v, i) => (i === 5 ? v + 0.001 : v)));
  assert.equal(meter.sidesApart, 1);
});

test("a side without sound shows in its peak", () => {
  const m = tone(RATE, () => false, 0);
  assert.ok(m.peakLeft > 0.2 && m.peakRight === 0);
});

/** node --test tools/frame-count-test.mjs: frames counted on a page whose frame rate is known. */
import assert from "node:assert/strict";
import { test } from "node:test";

import { countFrames, framesNow } from "./frame-count.mjs";

const STATS_EVERY_MS = 1000;
const START_MS = 5000;

/** A page at `fps`, `phase` ms after its stats last moved; `exact`: it has presentsNow. */
function pageAt(fps, phase, { exact = true, first = 0 } = {}) {
  let now = START_MS + phase;
  const presented = (ms) => (first + Math.floor((ms * fps) / 1000 + 1e-6)) | 0;
  const window = {
    performance: { now: () => now },
    get __VOLAND_STATS__() { return { presents: presented(Math.floor(now / STATS_EVERY_MS) * STATS_EVERY_MS) }; },
    __VOLAND_DEBUG__: exact ? { presentsNow: () => presented(now) } : {},
  };
  return {
    evaluate: async (read) => {
      globalThis.window = window;
      try { return read(); } finally { delete globalThis.window; }
    },
    wait: async (ms) => { now += ms; },
  };
}

test("a known rate is counted exactly wherever the second begins", async () => {
  for (const fps of [60, 30, 17]) {
    for (let phase = 0; phase < STATS_EVERY_MS; phase += 50) {
      const page = pageAt(fps, phase);
      const counted = await countFrames(page, 8100, page.wait);
      assert.ok(Math.abs(counted.frames - fps * 8.1) <= 1, `${fps} fps, ${phase} ms: ${counted.frames} frames`);
      assert.ok(Math.abs(counted.fps - fps) <= 0.13, `${fps} fps, ${phase} ms: ${counted.fps}`);
    }
  }
});

test("a page without the exact counter is counted from its stats, a second coarse", async () => {
  const early = pageAt(60, 0, { exact: false }), late = pageAt(60, 950, { exact: false });
  assert.equal((await countFrames(early, 8100, early.wait)).fps.toFixed(2), "59.26");
  assert.equal((await countFrames(late, 8100, late.wait)).fps.toFixed(2), "66.67");
});

test("no frames, no time, and a counter that wraps", async () => {
  const still = pageAt(0, 0);
  assert.equal((await countFrames(still, 8000, still.wait)).fps, 0);
  assert.equal((await countFrames(still, 0, still.wait)).fps, 0);
  const wrapping = pageAt(60, 0, { first: 0x7fffffff - 400 });
  assert.equal((await countFrames(wrapping, 8000, wrapping.wait)).frames, 480);
  const empty = { evaluate: async (read) => { globalThis.window = { performance: { now: () => 0 } }; try { return read(); } finally { delete globalThis.window; } } };
  assert.equal((await framesNow(empty)).frames, 0);
});

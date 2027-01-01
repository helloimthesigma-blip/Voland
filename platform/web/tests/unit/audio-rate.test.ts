/**
 * §14 dynamic rate control (src/audio/ring-control.ts): the ratio stays
 * within ±1%, speeds up when the ring is over-full and slows down when it
 * runs low, and a steady drift is absorbed rather than accumulating.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { RATE_LIMIT, loudest, nextRatio } from "../../src/audio/ring-control.ts";

const CAPACITY = 4096;

test("ratio is 1 at the setpoint and bounded everywhere", () => {
  assert.equal(nextRatio({ integral: 0 }, CAPACITY / 2, CAPACITY).ratio, 1);
  for (const fill of [0, 100, 1000, 2048, 3000, 4096]) {
    const { ratio } = nextRatio({ integral: 1e9 }, fill, CAPACITY);
    assert.ok(ratio >= 1 - RATE_LIMIT && ratio <= 1 + RATE_LIMIT, `fill ${fill}: ${ratio}`);
  }
});

test("over-full consumes faster, under-full slower", () => {
  assert.ok(nextRatio({ integral: 0 }, 3500, CAPACITY).ratio > 1);
  assert.ok(nextRatio({ integral: 0 }, 500, CAPACITY).ratio < 1);
});

test("a producer 0.5% fast settles near the setpoint instead of filling the ring", () => {
  let fill = CAPACITY / 2;
  let state = { integral: 0 };
  for (let block = 0; block < 200_000; block++) {
    const step = nextRatio(state, fill, CAPACITY);
    state = step.state;
    fill += 128 * 1.005 - 128 * step.ratio;
    fill = Math.max(0, Math.min(CAPACITY, fill));
  }
  assert.ok(Math.abs(fill - CAPACITY / 2) < CAPACITY * 0.1, `settled at ${fill}`);
});

test("a setpoint other than half: ratio 1 there, and a drifting producer settles near it", () => {
  const setpoint = CAPACITY * 0.75;
  assert.equal(nextRatio({ integral: 0 }, setpoint, CAPACITY, setpoint).ratio, 1);
  assert.ok(nextRatio({ integral: 0 }, CAPACITY / 2, CAPACITY, setpoint).ratio < 1);
  let fill = CAPACITY / 2;
  let state = { integral: 0 };
  for (let block = 0; block < 200_000; block++) {
    const step = nextRatio(state, fill, CAPACITY, setpoint);
    state = step.state;
    fill += 128 * 0.997 - 128 * step.ratio;
    fill = Math.max(0, Math.min(CAPACITY, fill));
  }
  assert.ok(Math.abs(fill - setpoint) < CAPACITY * 0.1, `settled at ${fill}`);
});

test("the adaptive setpoint steps up on dropouts, stops at max, and eases back after a quiet spell", async () => {
  const { nextSetpoint, SETPOINT_STEP_FRAMES, SETPOINT_QUIET_BLOCKS } = await import("../../src/audio/ring-control.ts");
  const base = 2048, max = 4096;
  let s = { frames: base, quietBlocks: 0 };
  s = nextSetpoint(s, true, base, max);
  assert.equal(s.frames, base + SETPOINT_STEP_FRAMES);
  for (let i = 0; i < 10; i++) s = nextSetpoint(s, true, base, max);
  assert.equal(s.frames, max);
  for (let i = 0; i < SETPOINT_QUIET_BLOCKS - 1; i++) s = nextSetpoint(s, false, base, max);
  assert.equal(s.frames, max, "no step down before the quiet spell ends");
  s = nextSetpoint(s, false, base, max);
  assert.equal(s.frames, max - SETPOINT_STEP_FRAMES / 2);
  for (let i = 0; i < SETPOINT_QUIET_BLOCKS * 20; i++) s = nextSetpoint(s, false, base, max);
  assert.equal(s.frames, base, "never below base");
});

test("the loudest sample counts by its size, whatever its sign, and is kept", () => {
  assert.equal(loudest(new Float32Array([0, 0, 0]), 0), 0);
  assert.equal(loudest(new Float32Array([0.25, -0.5, 0.125]), 0), 0.5);
  assert.equal(loudest(new Float32Array([0.25]), 0.75), 0.75);
  assert.equal(loudest(new Float32Array([]), 0.75), 0.75);
});

/**
 * Rumble (input_region.h rumble block -> Gamepad API dual-rumble). The
 * block's offset is pinned to the C layout: 8 slots x 32 bytes + the
 * 32-byte touch block.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  applyRumble,
  createRumbleReader,
  decodeRumble,
  planRumble,
  RUMBLE_BLOCK_OFFSET,
  RUMBLE_EFFECT_MS,
  RUMBLE_IDLE,
  RUMBLE_OFF,
  RUMBLE_REARM_MS,
  type RumbleAction,
  type RumbleActuator,
} from "../../src/input/rumble.ts";

const word = (low: number, high: number, counter: number): number => (low | (high << 8) | (counter << 16)) >>> 0;

test("rumble block sits after the slots and the touch block", () => {
  assert.equal(RUMBLE_BLOCK_OFFSET, 8 * 32 + 32);
});

test("decodeRumble splits the bands and the counter", () => {
  assert.deepEqual(decodeRumble(word(255, 0, 3)), { strong: 1, weak: 0, counter: 3 });
  assert.deepEqual(decodeRumble(word(0, 51, 65535)), { strong: 0, weak: 0.2, counter: 65535 });
  assert.deepEqual(decodeRumble(0), { strong: 0, weak: 0, counter: 0 });
});

test("reader sees the words the core stores", () => {
  const buffer = new SharedArrayBuffer(1024);
  const base = 64;
  new DataView(buffer).setUint32(base + RUMBLE_BLOCK_OFFSET + 2 * 4, word(128, 64, 1), true);
  const read = createRumbleReader(buffer, base);
  assert.deepEqual(read(2), { strong: 128 / 255, weak: 64 / 255, counter: 1 });
  assert.equal(read(0).counter, 0);
});

test("planRumble plays, re-arms while held, and stops on zero", () => {
  const on = decodeRumble(word(200, 100, 1));
  const first = planRumble(RUMBLE_IDLE, on, 1000);
  assert.deepEqual(first.action, { kind: "play", strong: 200 / 255, weak: 100 / 255, durationMs: RUMBLE_EFFECT_MS });
  // Same value, soon after: nothing to do.
  assert.deepEqual(planRumble(first.state, on, 1000 + RUMBLE_REARM_MS - 1).action, { kind: "none" });
  // Held past the re-arm interval: played again before the effect runs out.
  assert.equal(planRumble(first.state, on, 1000 + RUMBLE_REARM_MS).action.kind, "play");
  assert.ok(RUMBLE_REARM_MS < RUMBLE_EFFECT_MS);
  // A new value plays at once.
  assert.equal(planRumble(first.state, decodeRumble(word(10, 0, 2)), 1001).action.kind, "play");
  // Zero stops what is playing, once.
  const stopped = planRumble(first.state, decodeRumble(word(0, 0, 2)), 1002);
  assert.deepEqual(stopped.action, { kind: "stop" });
  assert.deepEqual(planRumble(stopped.state, decodeRumble(word(0, 0, 2)), 1003).action, { kind: "none" });
  // Switched off mid-rumble (RUMBLE_OFF): stopped once, then quiet.
  const off = planRumble(first.state, RUMBLE_OFF, 1004);
  assert.deepEqual(off.action, { kind: "stop" });
  assert.deepEqual(planRumble(off.state, RUMBLE_OFF, 1005).action, { kind: "none" });
  // Never-written slots stay quiet.
  assert.deepEqual(planRumble(RUMBLE_IDLE, decodeRumble(0), 5).action, { kind: "none" });
});

test("applyRumble drives dual-rumble and tolerates missing pads", async () => {
  const calls: unknown[] = [];
  const actuator: RumbleActuator = {
    playEffect: (type, params) => {
      calls.push([type, params]);
      return Promise.reject(new Error("unsupported")); // rejection is swallowed
    },
    reset: () => {
      calls.push("reset");
      return Promise.resolve();
    },
  };
  const play: RumbleAction = { kind: "play", strong: 0.5, weak: 0.25, durationMs: RUMBLE_EFFECT_MS };
  applyRumble(actuator, play);
  applyRumble(actuator, { kind: "stop" });
  applyRumble(actuator, { kind: "none" });
  applyRumble(undefined, play);
  applyRumble(null, play);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(calls, [
    ["dual-rumble", { duration: RUMBLE_EFFECT_MS, strongMagnitude: 0.5, weakMagnitude: 0.25 }],
    "reset",
  ]);
});

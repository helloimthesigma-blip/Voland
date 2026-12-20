/**
 * Unit tests for src/input/motion.ts: mouse movement as the gyro.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { DISCONNECTED, type ControllerState, INPUT_AXIS_GYRO_X, INPUT_AXIS_GYRO_Y, INPUT_AXIS_GYRO_Z,
  INPUT_GYRO_UNITS_PER_ROTATION, InputDeviceKind } from "../../src/input/input-region.ts";
import { applyMouseMotion } from "../../src/input/motion.ts";

const PAD: ControllerState = {
  buttons: 1, axes: [100, -200, 0, 0, 0, 0, 0, 0], connected: true, deviceKind: InputDeviceKind.Keyboard, profileId: 0,
};

test("applyMouseMotion: right turns clockwise (yaw -Z), down tips the far end down (pitch +X)", () => {
  /* 30 px right in 100 ms at 1 degree/px = 30 degrees in 0.1 s = 300 deg/s = 5/6 rotation/s. */
  const turned = applyMouseMotion(PAD, { dx: 30, dy: 0 }, 100, 1);
  assert.equal(turned.axes[INPUT_AXIS_GYRO_Z], -Math.round((300 / 360) * INPUT_GYRO_UNITS_PER_ROTATION));
  assert.equal(turned.axes[INPUT_AXIS_GYRO_X], 0);
  assert.equal(turned.axes[INPUT_AXIS_GYRO_Y], 0);
  const tipped = applyMouseMotion(PAD, { dx: 0, dy: 9 }, 50, 1);
  assert.equal(tipped.axes[INPUT_AXIS_GYRO_X], Math.round((180 / 360) * INPUT_GYRO_UNITS_PER_ROTATION));
  /* Sticks, buttons and the input object stay as they were. */
  assert.deepEqual(turned.axes.slice(0, 4), [100, -200, 0, 0]);
  assert.equal(turned.buttons, 1);
  assert.deepEqual(PAD.axes, [100, -200, 0, 0, 0, 0, 0, 0]);
});

test("applyMouseMotion: still mouse, unplugged pad or empty frame changes nothing; rates clamp", () => {
  assert.equal(applyMouseMotion(PAD, { dx: 0, dy: 0 }, 16), PAD);
  assert.equal(applyMouseMotion(DISCONNECTED, { dx: 5, dy: 5 }, 16), DISCONNECTED);
  assert.equal(applyMouseMotion(PAD, { dx: 5, dy: 5 }, 0), PAD);
  const flung = applyMouseMotion(PAD, { dx: -100000, dy: 0 }, 16);
  assert.equal(flung.axes[INPUT_AXIS_GYRO_Z], 32767);
});

test("applyMouseMotion: a long frame (hidden tab) counts as at most 100 ms", () => {
  const slow = applyMouseMotion(PAD, { dx: 36, dy: 0 }, 5000, 1);
  assert.equal(slow.axes[INPUT_AXIS_GYRO_Z], -Math.round(1 * INPUT_GYRO_UNITS_PER_ROTATION));
});

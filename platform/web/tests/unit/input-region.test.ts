/**
 * Web input writer + mappings (§18). Byte layout is checked against
 * tests/data/input_region_vectors.txt - the same file the C reader/writer
 * test consumes - so the two writers cannot drift.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import {
  DISCONNECTED,
  INPUT_REGION_SLOT_BYTES,
  INPUT_REGION_SLOT_COUNT,
  INPUT_TOUCH_MAX,
  InputButton,
  InputDeviceKind,
  TOUCH_BLOCK_BYTES,
  createInputRegionWriter,
} from "../../src/input/input-region.ts";
import { type GamepadLike, mapStandardGamepad, toStickUnits } from "../../src/input/gamepad-mapping.ts";
import { KEYBOARD_PROFILE_ID, mapKeyboard } from "../../src/input/keyboard-mapping.ts";
import { type KeyboardPlace, collectSlotStates, keyboardSlot, mapPointerToTouch, placeKeyboard } from "../../src/input/input-loop.ts";

const VECTORS = fileURLToPath(new URL("../../../../tests/data/input_region_vectors.txt", import.meta.url));
const REGION_BASE = 256;

function sharedBuffer(): ArrayBufferLike {
  return new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true }).buffer;
}

function hex(bytes: Uint8Array): string {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

function vectorLines(touch: boolean): readonly string[] {
  return readFileSync(VECTORS, "utf8").split("\n").filter((l) => l && !l.startsWith("#") && l.startsWith("touch ") === touch);
}

test("touch block bytes match the shared C/TS vectors", () => {
  const lines = vectorLines(true);
  assert.ok(lines.length >= 3);
  for (const line of lines) {
    const fields = line.trim().split(/\s+/).slice(1);
    const [count = 0, x0 = 0, y0 = 0, id0 = 0, x1 = 0, y1 = 0, id1 = 0] = fields.slice(0, 7).map(Number);
    const buffer = sharedBuffer();
    createInputRegionWriter(buffer, REGION_BASE)
      .writeTouch([{ x: x0, y: y0, pressId: id0 }, { x: x1, y: y1, pressId: id1 }].slice(0, count));
    const block = new Uint8Array(buffer, REGION_BASE + INPUT_REGION_SLOT_COUNT * INPUT_REGION_SLOT_BYTES, TOUCH_BLOCK_BYTES);
    assert.equal(hex(block), fields[7], line);
  }
});

test("writer bytes match the shared C/TS vectors", () => {
  const lines = vectorLines(false);
  assert.ok(lines.length >= 5);
  for (const line of lines) {
    const fields = line.trim().split(/\s+/);
    const buttons = Number.parseInt(fields[0] ?? "", 16);
    const axes = fields.slice(1, 9).map(Number);
    const flags = Number.parseInt(fields[9] ?? "", 16);
    const expected = fields[10] ?? "";

    const buffer = sharedBuffer();
    const writer = createInputRegionWriter(buffer, REGION_BASE);
    writer.writeSlot(3, {
      buttons,
      axes,
      connected: (flags & 1) !== 0,
      deviceKind: (flags >>> 8) & 0xff,
      profileId: (flags >>> 16) & 0xffff,
    });
    const slot = new Uint8Array(buffer, REGION_BASE + 3 * INPUT_REGION_SLOT_BYTES, INPUT_REGION_SLOT_BYTES);
    assert.equal(hex(slot), expected, line);
  }
});

test("each write advances the sequence by two and leaves it even", () => {
  const buffer = sharedBuffer();
  const writer = createInputRegionWriter(buffer, REGION_BASE);
  const sequence = new Uint32Array(buffer, REGION_BASE + 2 * INPUT_REGION_SLOT_BYTES, 1);
  writer.writeSlot(2, DISCONNECTED);
  writer.writeSlot(2, DISCONNECTED);
  assert.equal(sequence[0], 4);
  assert.throws(() => writer.writeSlot(8, DISCONNECTED), RangeError);
});

function pad(pressed: readonly number[], axes: readonly number[] = [0, 0, 0, 0]): GamepadLike {
  return {
    connected: true,
    mapping: "standard",
    buttons: Array.from({ length: 17 }, (_, i) => ({ pressed: pressed.includes(i) })),
    axes,
  };
}

test("standard gamepad: Switch labels are swapped against Xbox positions", () => {
  assert.equal(mapStandardGamepad(pad([0])).buttons, InputButton.B); // bottom face -> B
  assert.equal(mapStandardGamepad(pad([1])).buttons, InputButton.A); // right face -> A
  assert.equal(mapStandardGamepad(pad([2])).buttons, InputButton.Y); // left face -> Y
  assert.equal(mapStandardGamepad(pad([3])).buttons, InputButton.X); // top face -> X
  assert.equal(mapStandardGamepad(pad([8, 9])).buttons, InputButton.Minus | InputButton.Plus);
  assert.equal(mapStandardGamepad(pad([12, 15])).buttons, InputButton.DpadUp | InputButton.DpadRight);
  assert.equal(mapStandardGamepad(pad([16])).buttons, InputButton.Home);
  const state = mapStandardGamepad(pad([]));
  assert.equal(state.deviceKind, InputDeviceKind.StandardGamepad);
  assert.ok(state.connected);
});

test("stick Y axes invert (Gamepad +Y is down, Horizon +Y is up) and clamp", () => {
  const state = mapStandardGamepad(pad([], [1, 1, -1, -0.5]));
  assert.deepEqual(state.axes.slice(0, 4), [32767, -32767, -32767, 16384]);
  assert.equal(toStickUnits(5, false), 32767);
  assert.equal(toStickUnits(Number.NaN, false), 0);
});

test("keyboard profile: buttons and digital sticks", () => {
  const state = mapKeyboard(new Set(["KeyZ", "ArrowLeft", "KeyW", "KeyD", "KeyJ"]));
  assert.equal(state.buttons, InputButton.A | InputButton.DpadLeft);
  assert.deepEqual(state.axes.slice(0, 4), [32767, 32767, -32767, 0]);
  assert.equal(state.profileId, KEYBOARD_PROFILE_ID);
  assert.equal(state.deviceKind, InputDeviceKind.Keyboard);
  // Opposite directions cancel.
  assert.equal(mapKeyboard(new Set(["KeyA", "KeyD"])).axes[0], 0);
});

test("slot policy: gamepads by index, keyboard on slot 0 only when free", () => {
  const keys = new Set(["KeyZ"]);
  const noPads = collectSlotStates([], keyboardSlot([], false), keys);
  assert.equal(noPads[0]?.deviceKind, InputDeviceKind.Keyboard);
  assert.equal(noPads[1]?.connected, false);

  const withPad = collectSlotStates([pad([1])], keyboardSlot([pad([1])], false), keys);
  assert.equal(withPad[0]?.deviceKind, InputDeviceKind.StandardGamepad);

  const inactive = collectSlotStates([null, pad([])], null, keys);
  assert.equal(inactive[0]?.connected, false);
  assert.equal(inactive[1]?.connected, true);
  assert.equal(inactive.length, 8);
});

test("keyboard as a player of its own: the first slot without a gamepad", () => {
  const keys = new Set(["KeyZ"]);
  assert.equal(keyboardSlot([], true), 0);
  assert.equal(keyboardSlot([pad([])], true), 1);
  assert.equal(keyboardSlot([null, pad([])], true), 0);
  assert.equal(keyboardSlot([pad([]), pad([]), null, pad([])], true), 2);
  assert.equal(keyboardSlot([{ ...pad([]), connected: false }], true), 0);
  assert.equal(keyboardSlot(Array.from({ length: 8 }, () => pad([])), true), null);
  assert.equal(keyboardSlot([pad([])], false), null, "off: a gamepad replaces the keyboard");

  const states = collectSlotStates([pad([1])], keyboardSlot([pad([1])], true), keys);
  assert.equal(states[0]?.deviceKind, InputDeviceKind.StandardGamepad);
  assert.equal(states[1]?.deviceKind, InputDeviceKind.Keyboard);
  assert.equal(states[1]?.buttons, InputButton.A);
  assert.equal(states[2]?.connected, false);

  const alone = collectSlotStates([], keyboardSlot([], true), keys);
  assert.equal(alone[0]?.deviceKind, InputDeviceKind.Keyboard);
  assert.equal(alone[1]?.connected, false, "without a gamepad it is player 1 only");
});

test("the keyboard keeps its player while the other's gamepad drops out for a moment", () => {
  const nowhere: KeyboardPlace = { slot: null, lowerFreeSince: null };
  const second = placeKeyboard(nowhere, [pad([])], true, 0);
  assert.equal(second.slot, 1);
  const dropped = placeKeyboard(second, [null], true, 1_000);
  assert.equal(dropped.slot, 1);
  const waiting = placeKeyboard(dropped, [null], true, 15_900);
  assert.equal(waiting.slot, 1);
  assert.deepEqual(placeKeyboard(waiting, [pad([])], true, 15_950), { slot: 1, lowerFreeSince: null }, "back in time");
  assert.equal(placeKeyboard(waiting, [null], true, 16_000).slot, 0, "gone for good: the keyboard is player 1");
  assert.equal(placeKeyboard(second, [pad([]), pad([])], true, 1).slot, 2, "its slot was taken");
  assert.equal(placeKeyboard(second, [null], false, 1).slot, 0, "switched off");
  assert.equal(placeKeyboard({ slot: 0, lowerFreeSince: null }, [pad([])], false, 1).slot, null);
});

test("touch block: seqlock, count, packed points, clamped", () => {
  const buffer = sharedBuffer();
  const writer = createInputRegionWriter(buffer, REGION_BASE);
  const touchBase = REGION_BASE + INPUT_REGION_SLOT_COUNT * INPUT_REGION_SLOT_BYTES;
  const view = new DataView(buffer);
  writer.writeTouch([{ x: 100, y: 200, pressId: 7 }, { x: 5000, y: -3, pressId: 9 }, { x: 1, y: 1, pressId: 10 }]);
  assert.equal(view.getUint32(touchBase, true), 2); // two increments: published
  assert.equal(view.getUint32(touchBase + 4, true), INPUT_TOUCH_MAX);
  assert.equal(view.getUint32(touchBase + 8, true), 100 | (200 << 16));
  assert.equal(view.getUint16(touchBase + 12, true), 1279);
  assert.equal(view.getUint16(touchBase + 14, true), 0);
  assert.equal(view.getUint32(touchBase + 16, true), 7);
  assert.equal(view.getUint32(touchBase + 20, true), 9);
  writer.writeTouch([]);
  assert.equal(view.getUint32(touchBase, true), 4);
  assert.equal(view.getUint32(touchBase + 4, true), 0);
  assert.equal(view.getUint32(touchBase + 8, true), 0);
  assert.equal(view.getUint32(touchBase + 16, true), 0);
  // The slots are not touched by the touch writer.
  assert.equal(view.getUint32(REGION_BASE, true), 0);
});

test("pointer mapping honours the 16:9 letterbox", () => {
  const exact = { left: 10, top: 20, width: 640, height: 360 };
  assert.deepEqual(mapPointerToTouch(10, 20, exact), { x: 0, y: 0 });
  assert.deepEqual(mapPointerToTouch(330, 200, exact), { x: 640, y: 360 });
  assert.equal(mapPointerToTouch(650, 200, exact), null);
  // A 4:3 box: bars top and bottom.
  const tall = { left: 0, top: 0, width: 1280, height: 960 };
  assert.equal(mapPointerToTouch(640, 100, tall), null);
  assert.deepEqual(mapPointerToTouch(640, 120, tall), { x: 640, y: 0 });
  assert.equal(mapPointerToTouch(0, 0, { left: 0, top: 0, width: 0, height: 0 }), null);
});

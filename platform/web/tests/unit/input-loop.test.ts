/**
 * Unit tests for src/input/input-loop.ts pure helpers: the tap minimum hold.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { bindKey, DEFAULT_BINDINGS } from "../../src/input/bindings.ts";
import { DISCONNECTED, InputButton } from "../../src/input/input-region.ts";
import { applyMinimumHold, type HoldState, isBrowserShortcut, minimumHoldMs, captureDown, SeenPresses } from "../../src/input/input-loop.ts";

test("minimumHoldMs is two guest frames, bounded", () => {
  assert.equal(minimumHoldMs(10), 200);
  assert.equal(minimumHoldMs(60), 40);
  assert.equal(minimumHoldMs(2), 300);
  assert.equal(minimumHoldMs(0), 300);
});

test("applyMinimumHold: presses at once, short taps held, long holds released at once", () => {
  const A = 1, B = 2;
  let s: HoldState = new Map();
  let r = applyMinimumHold(s, A, 1000, 200); /* press A */
  assert.equal(r.buttons, A);
  s = r.state;
  r = applyMinimumHold(s, 0, 1050, 200); /* released after 50 ms: still down */
  assert.equal(r.buttons, A);
  s = r.state;
  r = applyMinimumHold(s, B, 1150, 200); /* B pressed; A still within its hold */
  assert.equal(r.buttons, A | B);
  s = r.state;
  r = applyMinimumHold(s, B, 1200, 200); /* A's 200 ms are up */
  assert.equal(r.buttons, B);
  s = r.state;
  r = applyMinimumHold(s, 0, 1500, 200); /* B held 350 ms: released immediately */
  assert.equal(r.buttons, 0);
  r = applyMinimumHold(r.state, A, 1501, 200); /* a re-press after release counts anew */
  assert.equal(r.buttons, A);
});

test("captureDown: any controller's button, or the key beside a connected controller", () => {
  const pad = { ...DISCONNECTED, connected: true };
  const down = { ...pad, buttons: InputButton.Capture | InputButton.A };
  const none = new Set<string>();
  assert.equal(captureDown([pad, pad], none, DEFAULT_BINDINGS), false);
  assert.equal(captureDown([pad, down], none, DEFAULT_BINDINGS), true);
  assert.equal(captureDown([{ ...pad, buttons: InputButton.A }], none, DEFAULT_BINDINGS), false);
  assert.equal(captureDown([pad], new Set(["KeyP"]), DEFAULT_BINDINGS), true);
  assert.equal(captureDown([pad], new Set(["KeyP"]), bindKey(DEFAULT_BINDINGS, "Capture", "KeyB")), false);
});

test("SeenPresses: a tap between two reads is held until one has seen it", () => {
  const keys = new SeenPresses<string, number>();
  const held = (): string[] => [...keys.held.keys()];
  keys.press("A", 1);
  keys.release("A");
  assert.deepEqual(held(), ["A"]);
  keys.read();
  assert.deepEqual(held(), []);
  /* Seen once: released at once. */
  keys.press("B", 1);
  keys.read();
  keys.release("B");
  assert.deepEqual(held(), []);
  /* Pressed again before the read: still down after it. */
  keys.press("C", 1);
  keys.release("C");
  keys.press("C", 2);
  keys.read();
  assert.deepEqual([held(), keys.held.get("C")], [["C"], 2]);
  /* A mouse moving on after a quick click does not hold it down. */
  keys.press("D", 1);
  keys.move("D", 2);
  keys.release("D");
  keys.move("D", 3);
  assert.equal(keys.held.get("D"), 2);
  keys.read();
  keys.move("D", 4);
  assert.equal(keys.held.has("D"), false);
  keys.clear(); /* the page lost focus */
  assert.deepEqual(held(), []);
});

test("Ctrl with a letter is the browser's shortcut, unless Ctrl is a game key", () => {
  const { keyboard } = DEFAULT_BINDINGS;
  const keys = (ctrlKey: boolean, metaKey: boolean) => ({ ctrlKey, metaKey });
  assert.equal(isBrowserShortcut(keys(true, false), keyboard), true);
  assert.equal(isBrowserShortcut(keys(false, true), keyboard), true);
  assert.equal(isBrowserShortcut(keys(false, false), keyboard), false);
  assert.equal(isBrowserShortcut(keys(true, false), { ...keyboard, A: ["ControlLeft"] }), false);
  assert.equal(isBrowserShortcut(keys(false, true), { ...keyboard, A: ["MetaRight"] }), false);
  assert.equal(isBrowserShortcut(keys(false, true), { ...keyboard, A: ["ControlLeft"] }), true);
});

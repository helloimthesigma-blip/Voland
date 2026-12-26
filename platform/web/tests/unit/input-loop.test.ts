/**
 * Unit tests for src/input/input-loop.ts pure helpers: the tap minimum hold.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { bindKey, DEFAULT_BINDINGS } from "../../src/input/bindings.ts";
import { DISCONNECTED, INPUT_REGION_SLOT_BYTES, INPUT_REGION_SLOT_COUNT, InputButton } from "../../src/input/input-region.ts";
import { applyMinimumHold, type HoldState, isBrowserShortcut, minimumHoldMs, captureDown, SeenPresses, startInputLoop, takesText } from "../../src/input/input-loop.ts";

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

/** The page as the pump sees it: event targets, and animation frames run by hand. */
function fakePage(): { readonly screen: HTMLElement; readonly frame: () => void; readonly restore: () => void } {
  const screen = Object.assign(new EventTarget(), {
    style: {},
    setPointerCapture: () => undefined,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
  });
  const callbacks: (() => void)[] = [];
  const globals = {
    window: new EventTarget(),
    document: {},
    requestAnimationFrame: (callback: () => void) => callbacks.push(callback),
    cancelAnimationFrame: () => undefined,
  };
  const before = Object.keys(globals).map((name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)] as const);
  Object.entries(globals).forEach(([name, value]) => Object.defineProperty(globalThis, name, { value, configurable: true }));
  return {
    screen: screen as unknown as HTMLElement,
    frame: () => callbacks.splice(0).forEach((callback) => callback()),
    restore: () => before.forEach(([name, own]) => {
      if (own) Object.defineProperty(globalThis, name, own);
      else Reflect.deleteProperty(globalThis, name);
    }),
  };
}

test("touch: a finger keeps its press id when an earlier one lifts, and every press gets a new one", () => {
  const { screen, frame, restore } = fakePage();
  const buffer = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true }).buffer;
  const block = new DataView(buffer, INPUT_REGION_SLOT_COUNT * INPUT_REGION_SLOT_BYTES);
  const pointer = (type: string, pointerId: number, clientX: number): boolean =>
    screen.dispatchEvent(Object.assign(new Event(type), { pointerId, clientX, clientY: 0, button: 0 }));
  /** [x, press id] of each finger down after the next frame. */
  const fingers = (): readonly (readonly number[])[] => {
    frame();
    return Array.from({ length: block.getUint32(4, true) }, (_, i) =>
      [block.getUint16(8 + 4 * i, true), block.getUint32(16 + 4 * i, true)]);
  };
  const stop = startInputLoop({ buffer, regionBase: 0, getGamepads: () => [], onConnectionChange: () => undefined, touchTarget: screen });
  try {
    pointer("pointerdown", 5, 100);
    pointer("pointerdown", 6, 900);
    assert.deepEqual(fingers(), [[100, 1], [900, 2]]);
    pointer("pointerup", 5, 100);
    pointer("pointermove", 6, 910);
    assert.deepEqual(fingers(), [[910, 2]]);
    /* Lifted and down again between two frames, under the same pointerId. */
    pointer("pointerup", 6, 910);
    pointer("pointerdown", 6, 300);
    assert.deepEqual(fingers(), [[300, 3]]);
    pointer("pointerup", 6, 300);
    assert.deepEqual(fingers(), []);
  } finally {
    stop();
    restore();
  }
});

test("takesText: only fields one types into keep the keyboard from the game", () => {
  for (const type of ["text", "search", "url", "password", "number", ""]) assert.equal(takesText("INPUT", type), true, type);
  assert.equal(takesText("TEXTAREA", ""), true);
  /* A clicked checkbox keeps the focus: the game's keys must go on working. */
  for (const type of ["checkbox", "radio", "button", "range", "file"]) assert.equal(takesText("INPUT", type), false, type);
  assert.equal(takesText("BUTTON", ""), false);
  assert.equal(takesText("SELECT", ""), false);
});

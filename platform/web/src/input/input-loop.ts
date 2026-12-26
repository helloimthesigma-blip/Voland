/**
 * Main-thread input pump (§18): once per animation frame, read every
 * source and write the input region. Nothing per-frame crosses
 * postMessage (§6); only connect/disconnect is reported, as a lifecycle
 * event (§16). rAF stops in hidden tabs, which is fine - the CPU worker
 * is paused by the visibility handler in main.ts at the same time.
 *
 * Slot policy: slot N is navigator.getGamepads()[N]. The keyboard drives
 * slot 0 while no gamepad occupies it - connected from the start, as a
 * Switch always has its handheld controller (games that find none keep
 * asking for one with the controller applet, and stay silent meanwhile).
 * As a player of its own (keyboardOwnPlayer) it drives the first slot no
 * gamepad occupies: two people, one gamepad. It keeps that slot while a
 * lower one is free only for a moment (placeKeyboard).
 *
 * Short taps: a press shows at once, but its release waits until the
 * press has lasted a minimum hold (two guest frames at the measured frame
 * rate), so a tap between two of the game's input reads still registers.
 * A key or touch released before this pump has read it once stays down
 * until it has (SeenPresses): a busy machine draws few animation frames.
 */
import { applyMouseMotion, startMouseMotion } from "./motion.ts";
import {
  applyPhoneRumble,
  applyRumble,
  createRumbleReader,
  PHONE_RUMBLE_IDLE,
  planRumble,
  RUMBLE_IDLE,
  RUMBLE_OFF,
  type PhoneRumbleState,
  type PhoneVibrator,
  type RumbleSlotState,
} from "./rumble.ts";
import {
  type ControllerState,
  DISCONNECTED,
  InputButton,
  INPUT_REGION_SLOT_COUNT,
  INPUT_TOUCH_HEIGHT,
  INPUT_TOUCH_WIDTH,
  type TouchPoint,
  type TouchPress,
  createInputRegionWriter,
} from "./input-region.ts";
import { type GamepadLike, mapStandardGamepad } from "./gamepad-mapping.ts";
import { isMappedKey, mapKeyboard } from "./keyboard-mapping.ts";
import { type Bindings, DEFAULT_BINDINGS } from "./bindings.ts";

export interface ConnectionChange {
  readonly slot: number;
  readonly connected: boolean;
  readonly profileId: number;
}

/* Minimum hold, as guest frames, and its bounds (ms). */
const HOLD_FRAMES = 2;
const HOLD_MIN_MS = 40;
const HOLD_MAX_MS = 300;
const BUTTON_BITS = 32;

/** The minimum hold for taps (ms) at a guest frame rate (0 = unknown). Pure. */
export function minimumHoldMs(fps: number): number {
  if (!(fps > 0)) return HOLD_MAX_MS;
  return Math.max(HOLD_MIN_MS, Math.min(HOLD_MAX_MS, (HOLD_FRAMES * 1000) / fps));
}

/** When each held button bit of a slot was pressed (ms), or absent. */
export type HoldState = ReadonlyMap<number, number>;

/** Buttons as the guest should see them: presses at once, releases only
 * once the press has lasted `holdMs`. Pure. */
export function applyMinimumHold(state: HoldState, buttons: number, now: number, holdMs: number):
  { buttons: number; state: HoldState } {
  const next = new Map<number, number>();
  let out = buttons;
  for (let bit = 0; bit < BUTTON_BITS; bit++) {
    const mask = (1 << bit) >>> 0;
    const pressedAt = state.get(bit);
    if (buttons & mask) {
      next.set(bit, pressedAt ?? now);
    } else if (pressedAt !== undefined && now - pressedAt < holdMs) {
      out |= mask; /* released too soon: keep it down a little longer */
      next.set(bit, pressedAt);
    }
  }
  return { buttons: out >>> 0, state: next };
}

export interface InputLoopOptions {
  readonly buffer: ArrayBufferLike;
  readonly regionBase: number;
  readonly getGamepads: () => readonly (GamepadLike | null)[];
  readonly onConnectionChange: (change: ConnectionChange) => void;
  /** The element showing the guest screen; pointer presses on it are
   * the touch screen. */
  readonly touchTarget?: HTMLElement;
  /** The guest's frames per second (for the tap minimum hold); 0 = unknown. */
  readonly guestFps?: () => number;
  /** The keyboard is a player beside the gamepads (read every frame; default off). */
  readonly keyboardOwnPlayer?: () => boolean;
  /** The player's current control bindings (read every frame). */
  readonly bindings?: () => Bindings;
  /** Whether games may rumble the controllers (read every frame; default on). */
  readonly rumble?: () => boolean;
  /** The phone's own vibrator: player 1's rumble plays on it when their
   * controller has no rumble motor (null/absent: never). */
  readonly phoneVibrator?: PhoneVibrator | null;
  /** The Capture button went down on any controller. */
  readonly onCapture?: () => void;
  /** Diagnostics: while true, every controller reads as unplugged. */
  readonly unplugged?: () => boolean;
}

export interface ScreenBox {
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}

/**
 * A client-space point on `box` (an element showing the 16:9 screen with
 * object-fit: contain) in 1280x720 touch coordinates, or null when it
 * falls on the letterbox. Pure.
 */
export function mapPointerToTouch(clientX: number, clientY: number, box: ScreenBox): TouchPoint | null {
  if (box.width <= 0 || box.height <= 0) return null;
  const scale = Math.min(box.width / INPUT_TOUCH_WIDTH, box.height / INPUT_TOUCH_HEIGHT);
  const left = box.left + (box.width - INPUT_TOUCH_WIDTH * scale) / 2;
  const top = box.top + (box.height - INPUT_TOUCH_HEIGHT * scale) / 2;
  const x = (clientX - left) / scale;
  const y = (clientY - top) / scale;
  if (x < 0 || y < 0 || x >= INPUT_TOUCH_WIDTH || y >= INPUT_TOUCH_HEIGHT) return null;
  return { x: Math.floor(x), y: Math.floor(y) };
}

/** The slot the keyboard drives, or null: slot 0 while it has no gamepad,
 * or, as a player of its own, the first slot without one. Pure. */
export function keyboardSlot(gamepads: readonly (GamepadLike | null)[], ownPlayer: boolean): number | null {
  const slots = Array.from({ length: ownPlayer ? INPUT_REGION_SLOT_COUNT : 1 }, (_, slot) => slot);
  return slots.find((slot) => !gamepads[slot]?.connected) ?? null;
}

/** Where the keyboard is, and since when a lower slot is free for it (ms). */
export interface KeyboardPlace {
  readonly slot: number | null;
  readonly lowerFreeSince: number | null;
}

/* A gamepad that drops out for a moment (asleep, a weak battery) is still
 * the other player's: the keyboard keeps its own slot this long before it
 * moves down into the free one. */
const KEYBOARD_KEEPS_SLOT_MS = 15_000;

/** The keyboard's place this frame, from the last one's. Pure. */
export function placeKeyboard(before: KeyboardPlace, gamepads: readonly (GamepadLike | null)[], ownPlayer: boolean,
                              now: number): KeyboardPlace {
  const first = keyboardSlot(gamepads, ownPlayer);
  const { slot } = before;
  const keeps = ownPlayer && slot !== null && first !== null && first < slot && !gamepads[slot]?.connected;
  if (!keeps) return { slot: first, lowerFreeSince: null };
  const since = before.lowerFreeSince ?? now;
  return now - since < KEYBOARD_KEEPS_SLOT_MS ? { slot, lowerFreeSince: since } : { slot: first, lowerFreeSince: null };
}

/** One frame's worth of slot states from the current sources; the
 * keyboard drives slot `keyboardAt` (null: none). Pure. */
export function collectSlotStates(
  gamepads: readonly (GamepadLike | null)[],
  keyboardAt: number | null,
  pressedKeys: ReadonlySet<string>,
  bindings: Bindings = DEFAULT_BINDINGS,
): readonly ControllerState[] {
  return Array.from({ length: INPUT_REGION_SLOT_COUNT }, (_, slot) => {
    const pad = gamepads[slot];
    if (pad && pad.connected) return mapStandardGamepad(pad, bindings.gamepad);
    if (slot === keyboardAt) return mapKeyboard(pressedKeys, bindings.keyboard);
    return DISCONNECTED;
  });
}

/** What is held down (keys, touches), by id. A release only takes effect
 * once the press has been read (`read()`), so no tap is lost between two
 * reads. */
export class SeenPresses<Id, Value> {
  private readonly down = new Map<Id, Value>();
  private readonly unread = new Set<Id>();
  private readonly released = new Set<Id>();

  get held(): ReadonlyMap<Id, Value> {
    return this.down;
  }

  /** `id` went down (again). */
  press(id: Id, value: Value): void {
    if (!this.down.has(id)) this.unread.add(id);
    this.released.delete(id);
    this.down.set(id, value);
  }

  /** A held `id` has a new value (a touch moved); a released one stays as it was. */
  move(id: Id, value: Value): void {
    if (this.down.has(id) && !this.released.has(id)) this.down.set(id, value);
  }

  release(id: Id): void {
    if (this.unread.has(id)) this.released.add(id);
    else this.down.delete(id);
  }

  /** Everything held has been read: releases that waited for it happen. */
  read(): void {
    this.released.forEach((id) => this.down.delete(id));
    this.released.clear();
    this.unread.clear();
  }

  clear(): void {
    this.down.clear();
    this.unread.clear();
    this.released.clear();
  }
}

/** Whether the Capture button is down: on any controller, or its key,
 * which counts beside a connected controller too (the page takes the
 * picture, so no slot has to carry it). Pure. */
export function captureDown(states: readonly ControllerState[], pressedKeys: ReadonlySet<string>, bindings: Bindings): boolean {
  return states.some((state) => (state.buttons & InputButton.Capture) !== 0) ||
    (bindings.keyboard["Capture"] ?? []).some((code) => pressedKeys.has(code));
}

/* <input> types nobody types into. A clicked checkbox keeps the focus, and
 * the game's keys must go on working. */
const NON_TEXT_INPUTS: ReadonlySet<string> =
  new Set(["checkbox", "radio", "button", "submit", "reset", "image", "range", "file", "color"]);

/** Whether an element takes typed text (`inputType`: an <input>'s type). Pure. */
export function takesText(tagName: string, inputType: string): boolean {
  return tagName === "TEXTAREA" || (tagName === "INPUT" && !NON_TEXT_INPUTS.has(inputType));
}

function isTextEntry(target: EventTarget | null): boolean {
  return target instanceof HTMLElement &&
    (target.isContentEditable || takesText(target.tagName, target instanceof HTMLInputElement ? target.type : ""));
}

/** Ctrl+C, Command+C and the like are the browser's, unless Ctrl or Command itself is a game key. Pure. */
export function isBrowserShortcut(event: Pick<KeyboardEvent, "ctrlKey" | "metaKey">, keyboard: Bindings["keyboard"]): boolean {
  const free = (left: string, right: string): boolean => !isMappedKey(left, keyboard) && !isMappedKey(right, keyboard);
  return (event.ctrlKey && free("ControlLeft", "ControlRight")) || (event.metaKey && free("MetaLeft", "MetaRight"));
}

/** Starts the pump; returns a stop function. */
export function startInputLoop(options: InputLoopOptions): () => void {
  const writer = createInputRegionWriter(options.buffer, options.regionBase);
  const readRumble = createRumbleReader(options.buffer, options.regionBase);
  let rumble: readonly RumbleSlotState[] = Array.from({ length: INPUT_REGION_SLOT_COUNT }, () => RUMBLE_IDLE);
  let phoneRumble: PhoneRumbleState = PHONE_RUMBLE_IDLE;
  const keys = new SeenPresses<string, true>();
  let keyboard: KeyboardPlace = { slot: null, lowerFreeSince: null };
  let previous: readonly ControllerState[] = Array.from({ length: INPUT_REGION_SLOT_COUNT }, () => DISCONNECTED);
  let frame = 0;
  const currentBindings = options.bindings ?? ((): Bindings => DEFAULT_BINDINGS);
  const holds: HoldState[] = Array.from({ length: INPUT_REGION_SLOT_COUNT }, () => new Map<number, number>());

  const onKeyDown = (event: KeyboardEvent): void => {
    const browsers = isBrowserShortcut(event, currentBindings().keyboard);
    if (browsers && event.metaKey) keys.clear(); /* macOS sends no keyup for a key let go while Command is held */
    if (browsers) return;
    if (isTextEntry(event.target) || !isMappedKey(event.code, currentBindings().keyboard)) return;
    /* A repeat is no press: the key just bound to Capture is still down. */
    if (!event.repeat || !(currentBindings().keyboard["Capture"] ?? []).includes(event.code)) keys.press(event.code, true);
    event.preventDefault();
  };
  const onKeyUp = (event: KeyboardEvent): void => {
    keys.release(event.code);
  };
  const onBlur = (): void => keys.clear(); // no stuck keys after alt-tab

  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("keyup", onKeyUp);
  window.addEventListener("blur", onBlur);

  // Touch screen: pointers pressed on the screen, in press order.
  const pointers = new SeenPresses<number, TouchPress>();
  let lastPressId = 0; /* counted here: a browser may use a pointerId again */
  const target = options.touchTarget;
  const onPointer = (event: PointerEvent): void => {
    if (!target) return;
    if (event.type === "pointerdown" && event.button !== 0) return;
    const point = mapPointerToTouch(event.clientX, event.clientY, target.getBoundingClientRect());
    if (event.type === "pointerdown") {
      if (!point) return;
      target.setPointerCapture(event.pointerId);
      lastPressId += 1;
      pointers.press(event.pointerId, { ...point, pressId: lastPressId });
      event.preventDefault();
    } else if (point) {
      const press = pointers.held.get(event.pointerId);
      if (press) pointers.move(event.pointerId, { ...point, pressId: press.pressId });
    }
  };
  const onPointerEnd = (event: PointerEvent): void => {
    pointers.release(event.pointerId);
  };
  if (target) {
    target.style.touchAction = "none"; // no browser panning/zoom over the screen
    target.addEventListener("pointerdown", onPointer);
    target.addEventListener("pointermove", onPointer);
    target.addEventListener("pointerup", onPointerEnd);
    target.addEventListener("pointercancel", onPointerEnd);
  }

  // Motion: right mouse button held on the screen turns the first controller,
  // or the keyboard's where that is a player of its own.
  const mouseMotion = target ? startMouseMotion(target) : null;
  let lastTick = performance.now();
  let captureWasDown = false;
  let lastBindings = currentBindings();

  const tick = (): void => {
    const now = performance.now();
    const frameMs = now - lastTick;
    lastTick = now;
    const motion = mouseMotion?.take() ?? { dx: 0, dy: 0 };
    const holdMs = minimumHoldMs(options.guestFps?.() ?? 0);
    const unplugged = options.unplugged?.() ?? false;
    const gamepads = options.getGamepads();
    const bindings = currentBindings();
    const pressedKeys = new Set(keys.held.keys());
    keys.read();
    const ownPlayer = options.keyboardOwnPlayer?.() ?? false;
    keyboard = placeKeyboard(keyboard, gamepads, ownPlayer, now);
    const mouseSlot = keyboard.slot ?? 0;
    const states = collectSlotStates(gamepads, keyboard.slot, pressedKeys, bindings).map((state, slot) => {
      if (unplugged) return DISCONNECTED;
      const held = applyMinimumHold(holds[slot] ?? new Map(), state.buttons, now, holdMs);
      holds[slot] = held.state;
      const pressed = held.buttons === state.buttons ? state : { ...state, buttons: held.buttons };
      return slot === mouseSlot ? applyMouseMotion(pressed, motion, frameMs) : pressed;
    });
    states.forEach((state, slot) => {
      writer.writeSlot(slot, state);
      const before = previous[slot];
      if (before && (before.connected !== state.connected || before.profileId !== state.profileId)) {
        options.onConnectionChange({ slot, connected: state.connected, profileId: state.profileId });
      }
    });
    /* A press under the same bindings: the button being bound to Capture is still down. */
    const capture = !unplugged && captureDown(states, pressedKeys, bindings);
    if (capture && !captureWasDown && bindings === lastBindings) options.onCapture?.();
    captureWasDown = capture;
    lastBindings = bindings;
    previous = states;
    writer.writeTouch(Array.from(pointers.held.values()));
    pointers.read();
    // Rumble the title asked for (hid SendVibrationValue), on the slot's pad.
    const rumbleOn = options.rumble?.() ?? true;
    rumble = rumble.map((slotState, slot) => {
      const planned = planRumble(slotState, rumbleOn ? readRumble(slot) : RUMBLE_OFF, now);
      const actuator = gamepads[slot]?.vibrationActuator;
      applyRumble(actuator, planned.action);
      if (slot === 0 && !actuator) phoneRumble = applyPhoneRumble(options.phoneVibrator, phoneRumble, planned.action, now);
      return planned.state;
    });
    frame = requestAnimationFrame(tick);
  };
  frame = requestAnimationFrame(tick);

  return () => {
    cancelAnimationFrame(frame);
    mouseMotion?.stop();
    window.removeEventListener("keydown", onKeyDown);
    window.removeEventListener("keyup", onKeyUp);
    window.removeEventListener("blur", onBlur);
    if (target) {
      target.removeEventListener("pointerdown", onPointer);
      target.removeEventListener("pointermove", onPointer);
      target.removeEventListener("pointerup", onPointerEnd);
      target.removeEventListener("pointercancel", onPointerEnd);
    }
  };
}

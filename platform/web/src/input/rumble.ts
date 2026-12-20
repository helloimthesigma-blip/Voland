/**
 * Rumble: the input region's rumble block (input_region.h, written by the
 * hid service from the title's SendVibrationValue(s)) played on the
 * slot's gamepad through the Gamepad API's "dual-rumble" effect, once per
 * rAF. The low band (~160 Hz) drives the strong (low-frequency) motor,
 * the high band (~320 Hz) the weak one. Titles send a value while they
 * want rumble and zero to stop; an effect is played for a short duration
 * and re-armed while the value holds, so a page that stops ticking
 * cannot leave a controller buzzing.
 */
import { INPUT_REGION_SLOT_BYTES, INPUT_REGION_SLOT_COUNT, TOUCH_BLOCK_BYTES } from "./input-region.ts";

export const RUMBLE_AMPLITUDE_MAX = 255;
const HIGH_SHIFT = 8;
const COUNTER_SHIFT = 16;
const BYTE_MASK = 0xff;
/** How long one played effect lasts, and how often a held value re-arms it. */
export const RUMBLE_EFFECT_MS = 250;
export const RUMBLE_REARM_MS = 150;

export interface RumbleValue {
  readonly strong: number; // 0..1
  readonly weak: number; // 0..1
  readonly counter: number;
}

export function decodeRumble(word: number): RumbleValue {
  const w = word >>> 0;
  return {
    strong: (w & BYTE_MASK) / RUMBLE_AMPLITUDE_MAX,
    weak: ((w >>> HIGH_SHIFT) & BYTE_MASK) / RUMBLE_AMPLITUDE_MAX,
    counter: w >>> COUNTER_SHIFT,
  };
}

/** Byte offset of the rumble block from the region base. */
export const RUMBLE_BLOCK_OFFSET = INPUT_REGION_SLOT_COUNT * INPUT_REGION_SLOT_BYTES + TOUCH_BLOCK_BYTES;

/** Reads the rumble words; `regionBase` as for createInputRegionWriter. */
export function createRumbleReader(buffer: ArrayBufferLike, regionBase: number): (slot: number) => RumbleValue {
  const words = new Int32Array(buffer, regionBase + RUMBLE_BLOCK_OFFSET, INPUT_REGION_SLOT_COUNT);
  return (slot: number): RumbleValue => decodeRumble(Atomics.load(words, slot));
}

export interface RumbleSlotState {
  readonly counter: number;
  readonly playedAt: number; // ms; -Infinity = nothing playing
}

/** A silent value: planning it stops whatever is playing (rumble switched off). */
export const RUMBLE_OFF: RumbleValue = { strong: 0, weak: 0, counter: 0 };

export const RUMBLE_IDLE: RumbleSlotState = { counter: 0, playedAt: Number.NEGATIVE_INFINITY };

export type RumbleAction =
  | { readonly kind: "none" }
  | { readonly kind: "play"; readonly strong: number; readonly weak: number; readonly durationMs: number }
  | { readonly kind: "stop" };

/** What to do for one slot this frame, and the slot's next state. Pure. */
export function planRumble(
  state: RumbleSlotState,
  value: RumbleValue,
  now: number,
): { readonly action: RumbleAction; readonly state: RumbleSlotState } {
  const changed = value.counter !== state.counter;
  const on = value.strong > 0 || value.weak > 0;
  if (!on) {
    const wasPlaying = state.playedAt !== Number.NEGATIVE_INFINITY;
    return {
      action: wasPlaying ? { kind: "stop" } : { kind: "none" },
      state: { counter: value.counter, playedAt: Number.NEGATIVE_INFINITY },
    };
  }
  if (!changed && now - state.playedAt < RUMBLE_REARM_MS) return { action: { kind: "none" }, state };
  return {
    action: { kind: "play", strong: value.strong, weak: value.weak, durationMs: RUMBLE_EFFECT_MS },
    state: { counter: value.counter, playedAt: now },
  };
}

/** Structural subset of GamepadHapticActuator. */
export interface RumbleActuator {
  playEffect(
    type: "dual-rumble",
    params: { duration: number; startDelay?: number; strongMagnitude: number; weakMagnitude: number },
  ): Promise<unknown>;
  reset?(): Promise<unknown>;
}

export function applyRumble(actuator: RumbleActuator | null | undefined, action: RumbleAction): void {
  if (!actuator || action.kind === "none") return;
  // A rejected effect (pad without that effect, page hidden) is not worth surfacing.
  if (action.kind === "stop") {
    const stopped = actuator.reset
      ? actuator.reset()
      : actuator.playEffect("dual-rumble", { duration: 0, strongMagnitude: 0, weakMagnitude: 0 });
    stopped.catch(() => undefined);
    return;
  }
  actuator
    .playEffect("dual-rumble", { duration: action.durationMs, strongMagnitude: action.strong, weakMagnitude: action.weak })
    .catch(() => undefined);
}

/**
 * Phone vibration: when player 1's controller has no rumble motor (most
 * phone-clip and many Bluetooth pads in Android Chrome) the phone itself
 * vibrates. A phone motor is on or off, with no strength, so a weaker
 * rumble plays as shorter pulses within each PHONE_PULSE_MS.
 */
export const PHONE_PULSE_MS = 40;
const PHONE_MIN_ON_MS = 8;
/** At or above this strength the motor just stays on. */
const PHONE_FULL_LEVEL = 0.85;

/** Structural subset of Navigator. */
export interface PhoneVibrator {
  vibrate(pattern: number | number[]): boolean;
}

/** The vibrate() pattern (alternating on/off ms) for one played effect. Pure. */
export function phonePattern(strong: number, weak: number, durationMs: number): number[] {
  const level = Math.max(strong, weak);
  if (level <= 0 || durationMs <= 0) return [0];
  if (level >= PHONE_FULL_LEVEL) return [durationMs];
  const on = Math.max(PHONE_MIN_ON_MS, Math.round(PHONE_PULSE_MS * level));
  const off = PHONE_PULSE_MS - on;
  const pulses = Math.max(1, Math.floor(durationMs / PHONE_PULSE_MS));
  return Array.from({ length: pulses * 2 - 1 }, (_, i) => (i % 2 === 0 ? on : off));
}

/** What the phone is playing: the pattern's key and when it was issued. */
export interface PhoneRumbleState {
  readonly key: string;
  readonly playedAt: number; // ms
}

export const PHONE_RUMBLE_IDLE: PhoneRumbleState = { key: "", playedAt: Number.NEGATIVE_INFINITY };

/**
 * Plays `action` on the phone and returns its next state. Titles send a
 * fresh value every frame; vibrate() restarts its pattern on each call,
 * so the same pattern is re-issued only every RUMBLE_REARM_MS.
 */
export function applyPhoneRumble(
  vibrator: PhoneVibrator | null | undefined,
  state: PhoneRumbleState,
  action: RumbleAction,
  now: number,
): PhoneRumbleState {
  if (!vibrator || action.kind === "none") return state;
  // vibrate() is refused (false) before the page has had a tap; nothing to report.
  if (action.kind === "stop") {
    vibrator.vibrate(0);
    return PHONE_RUMBLE_IDLE;
  }
  const pattern = phonePattern(action.strong, action.weak, action.durationMs);
  const key = pattern.join(",");
  if (key === state.key && now - state.playedAt < RUMBLE_REARM_MS) return state;
  vibrator.vibrate(pattern);
  return { key, playedAt: now };
}

/** The device's vibrator when it is a touch phone that has one, else null. */
export function phoneVibrator(): PhoneVibrator | null {
  if (typeof navigator === "undefined" || typeof navigator.vibrate !== "function") return null;
  if (typeof matchMedia !== "function" || !matchMedia("(pointer: coarse)").matches) return null;
  return { vibrate: (pattern) => navigator.vibrate(pattern) };
}

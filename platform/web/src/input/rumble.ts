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

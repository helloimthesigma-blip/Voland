/**
 * Motion without a motion sensor: mouse movement as the controller's gyro
 * (input_region.h INPUT_AXIS_GYRO_*). While the right mouse button is held
 * on the game screen the pointer is locked and every pixel moved turns the
 * first controller: right = turn right (yaw), down = tip the front down
 * (pitch) - the way a player aims by moving a Pro Controller.
 */
import { type ControllerState, INPUT_AXIS_GYRO_X, INPUT_AXIS_GYRO_Z, INPUT_AXIS_MAX,
  INPUT_GYRO_UNITS_PER_ROTATION } from "./input-region.ts";

/** How far one pixel of mouse movement turns the controller. */
export const MOUSE_MOTION_DEGREES_PER_PIXEL = 0.12;
const DEGREES_PER_ROTATION = 360;
const MS_PER_SECOND = 1000;
/** Frames further apart than this (a hidden tab) count as this long. */
const MAX_FRAME_MS = 100;

/** Mouse movement since the last frame, in pixels (+x right, +y down). */
export interface MouseMotion {
  readonly dx: number;
  readonly dy: number;
}

function toGyroUnits(rotationsPerSecond: number): number {
  const units = Math.round(rotationsPerSecond * INPUT_GYRO_UNITS_PER_ROTATION);
  const clamped = Math.max(-INPUT_AXIS_MAX, Math.min(INPUT_AXIS_MAX, units));
  return clamped === 0 ? 0 : clamped; /* never -0 */
}

/**
 * `state` turning by `motion` over `frameMs`: a new state whose gyro axes
 * carry the rate (rotations per second) that turns it that far in that
 * time. A still mouse, a disconnected controller or a zero-length frame
 * returns `state` itself. Pure.
 */
export function applyMouseMotion(state: ControllerState, motion: MouseMotion, frameMs: number,
                                 degreesPerPixel: number = MOUSE_MOTION_DEGREES_PER_PIXEL): ControllerState {
  if (!state.connected || frameMs <= 0 || (motion.dx === 0 && motion.dy === 0)) return state;
  const seconds = Math.min(frameMs, MAX_FRAME_MS) / MS_PER_SECOND;
  const toRate = (pixels: number): number => (pixels * degreesPerPixel) / DEGREES_PER_ROTATION / seconds;
  const axes = state.axes.map((value, axis) => {
    if (axis === INPUT_AXIS_GYRO_Z) return toGyroUnits(-toRate(motion.dx)); /* right = clockwise seen from above */
    if (axis === INPUT_AXIS_GYRO_X) return toGyroUnits(toRate(motion.dy)); /* down = far end tips down (+x, x points left) */
    return value;
  });
  return { ...state, axes };
}

export interface MouseMotionSource {
  /** The movement since the last call, and starts the next frame at zero. */
  take(): MouseMotion;
  stop(): void;
}

const RIGHT_BUTTON = 2;

/** Listens on `target` (the game screen): right button held = motion. */
export function startMouseMotion(target: HTMLElement): MouseMotionSource {
  let dx = 0;
  let dy = 0;
  let held = false;
  let lastX: number | null = null; /* the cursor, while not locked */
  let lastY = 0;
  const onDown = (event: MouseEvent): void => {
    if (event.button !== RIGHT_BUTTON) return;
    held = true;
    lastX = event.clientX;
    lastY = event.clientY;
    event.preventDefault();
    /* Locked, the cursor cannot leave the screen; a browser that refuses
     * (no gesture, headless) still reports movement while it is held. */
    void Promise.resolve(target.requestPointerLock()).catch(() => undefined);
  };
  const release = (): void => {
    held = false;
    if (document.pointerLockElement === target) document.exitPointerLock();
  };
  const onUp = (event: MouseEvent): void => {
    if (event.button === RIGHT_BUTTON && held) release();
  };
  const onMove = (event: MouseEvent): void => {
    if (!held) return;
    if (document.pointerLockElement === target) {
      dx += event.movementX;
      dy += event.movementY;
    } else if (lastX !== null) { /* not locked: the cursor's own path */
      dx += event.clientX - lastX;
      dy += event.clientY - lastY;
    }
    lastX = event.clientX;
    lastY = event.clientY;
  };
  const onMenu = (event: Event): void => event.preventDefault(); /* the right button is motion here */
  target.addEventListener("mousedown", onDown);
  window.addEventListener("mouseup", onUp);
  window.addEventListener("mousemove", onMove);
  window.addEventListener("blur", release);
  target.addEventListener("contextmenu", onMenu);
  return {
    take(): MouseMotion {
      const motion = { dx, dy };
      dx = 0;
      dy = 0;
      return motion;
    },
    stop(): void {
      release();
      target.removeEventListener("mousedown", onDown);
      window.removeEventListener("mouseup", onUp);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("blur", release);
      target.removeEventListener("contextmenu", onMenu);
    },
  };
}

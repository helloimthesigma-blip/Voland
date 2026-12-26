/**
 * Whether the keyboard is a player of its own beside connected gamepads
 * (input/input-loop.ts, keyboardSlot). Off by default: one player who
 * plugs in a gamepad is still one player. Remembered per browser.
 */
const STORAGE_KEY = "voland.keyboard-player";

function stored(): boolean {
  try {
    return localStorage.getItem(STORAGE_KEY) === "own";
  } catch {
    return false;
  }
}

let current: boolean | null = null; /* read every frame, and good where storage is refused */

export function keyboardIsPlayer(): boolean {
  current ??= stored();
  return current;
}

export function setKeyboardIsPlayer(own: boolean): void {
  current = own;
  try {
    if (own) localStorage.setItem(STORAGE_KEY, "own");
    else localStorage.removeItem(STORAGE_KEY);
  } catch {
    /* not remembered: this session only */
  }
}

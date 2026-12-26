/**
 * Whether games may rumble the player's controllers (input/rumble.ts).
 * On by default; remembered per browser.
 */
import type { GuestConsoleState } from "../guest-console.ts";

const STORAGE_KEY = "voland.rumble";

export function rumbleEnabled(): boolean {
  try {
    return localStorage.getItem(STORAGE_KEY) !== "off";
  } catch {
    return true;
  }
}

/** Whether the game's rumble plays now: a paused or stopped game cannot
 * take back the value it sent last, so only a running one is heard. */
export function rumblePlays(runState: GuestConsoleState["runState"]): boolean {
  return runState === "running" && rumbleEnabled();
}

export function setRumbleEnabled(enabled: boolean): void {
  try {
    localStorage.setItem(STORAGE_KEY, enabled ? "on" : "off");
  } catch {
    /* not remembered: this session only */
  }
}

/**
 * Whether games may rumble the player's controllers (input/rumble.ts).
 * On by default; remembered per browser.
 */
const STORAGE_KEY = "voland.rumble";

export function rumbleEnabled(): boolean {
  try {
    return localStorage.getItem(STORAGE_KEY) !== "off";
  } catch {
    return true;
  }
}

export function setRumbleEnabled(enabled: boolean): void {
  try {
    localStorage.setItem(STORAGE_KEY, enabled ? "on" : "off");
  } catch {
    /* not remembered: this session only */
  }
}

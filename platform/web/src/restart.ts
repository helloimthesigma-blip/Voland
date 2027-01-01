/**
 * Restarting the running game from elsewhere on the page (the Mods tab
 * after a mod is added: mods apply at load; a title that asks to be
 * started again, main.ts). LoadPanel registers how to start the game it
 * last loaded; anything else asks through restartGame(). Nothing crosses
 * to the workers here - it is an ordinary load.
 */
import { createSignal } from "solid-js";

type Restarter = { readonly titleId: string; readonly restart: () => Promise<boolean> };

const [restarter, setRestarter] = createSignal<Restarter | null>(null);

/** LoadPanel: the game now running and how to start it again (null when
 * there is none). */
export function registerRestart(next: Restarter | null): void {
  setRestarter(next);
}

/** The title id that restartGame() would start again, or null (reactive). */
export function restartableTitle(): string | null {
  return restarter()?.titleId ?? null;
}

/** How often a game may start itself again within how long. One that asks at
 * every start would never end: a save it made larger, or data it left for
 * its next start, is not there then (docs/NEXT.md section 8). */
export const OWN_RESTARTS = 3;
export const OWN_RESTARTS_MS = 10 * 60_000;

/** Whether a game that asks to be started again is, by when it was before
 * (`earlier`); `times` is what to hand in next time. A refusal starts the
 * count anew: the player opens the game then. */
export function ownRestart(earlier: readonly number[], now: number): { readonly allowed: boolean; readonly times: readonly number[] } {
  const recent = earlier.filter((t) => now - t < OWN_RESTARTS_MS);
  return recent.length < OWN_RESTARTS ? { allowed: true, times: [...recent, now] } : { allowed: false, times: [] };
}

/** Starts the running game again; true once it is loaded. */
export function restartGame(): Promise<boolean> {
  return restarter()?.restart() ?? Promise.resolve(false);
}

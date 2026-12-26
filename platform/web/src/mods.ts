/**
 * Mods from the page (§19): the running game's applied mods and cheats as
 * the CPU worker reports them after a load, and cheat toggles back to it.
 * Installing, ordering and enabling mods is workers/mod-store.ts (OPFS),
 * which the page uses directly; changes apply at the next load.
 */
import type { CheatInfo, CPUToMainMessage } from "@bindings/protocol";

export interface RunningMods {
  readonly titleId: string;
  /** The main executable's build id (hex), for matching patches. */
  readonly buildId: string;
  readonly mods: readonly string[];
  readonly cheats: readonly CheatInfo[];
}

let worker: Worker | null = null;
let current: RunningMods | null = null;
const listeners = new Set<(state: RunningMods | null) => void>();

export function registerModsWorker(cpuWorker: Worker): void {
  worker = cpuWorker;
}

/* A game is starting: its mods' files are open, and which they are is known once it runs. */
let starting = false;
export function noteGameStarting(): void {
  starting = true;
}

/** The CPU worker's "cheats" report; true if `msg` was one. */
export function handleModsMessage(msg: CPUToMainMessage): boolean {
  if (msg.type === "load-failed") { /* the game before it is closed; the loader handles the message too */
    current = null;
    starting = false;
    for (const listener of listeners) listener(null);
  }
  if (msg.type !== "cheats") return false;
  starting = false;
  current = { titleId: msg.titleId, buildId: msg.buildId, mods: msg.mods, cheats: msg.cheats };
  for (const listener of listeners) listener(current);
  return true;
}

export function runningMods(): RunningMods | null {
  return current;
}

export const MOD_IN_USE_NOTE =
  "The game that is running, or starting, uses this mod and reads its files while it plays. Turn the mod off, restart the game, then delete or replace it.";

/** Whether the running game (or one that is starting) reads its files from mod `name` (its stored
 * name) of `titleId`: deleting or replacing it then fails those reads. */
export function modInUse(titleId: string, name: string, running: RunningMods | null = current): boolean {
  return starting || running !== null && running.titleId.toUpperCase() === titleId.toUpperCase() && running.mods.includes(name);
}

export function subscribeRunningMods(listener: (state: RunningMods | null) => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function setCheatEnabled(index: number, enabled: boolean): void {
  worker?.postMessage({ type: "set-cheat", index, enabled });
}

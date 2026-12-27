/**
 * Save states (workers/savestate.ts) from the main thread: lifecycle
 * messages to the CPU worker, one reply per request, answered in order.
 */
import type { CPUToMainMessage, MainToCPUMessage, SavestateInfo } from "@bindings/protocol";

export interface StateResult {
  readonly ok: boolean;
  readonly error: string;
  readonly info: SavestateInfo | null;
}

let worker: Worker | null = null;
const pendingSaves: ((result: StateResult) => void)[] = [];
const pendingLoads: ((result: StateResult) => void)[] = [];
const pendingLists: ((states: readonly SavestateInfo[]) => void)[] = [];
const pendingDeletes: (() => void)[] = [];

const listeners = new Set<() => void>();
/** Called whenever a state was saved or deleted, by the player or by itself. */
export function subscribeStates(fn: () => void): () => void {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}

export function registerSavestateWorker(cpuWorker: Worker): void {
  worker = cpuWorker;
}

/** The CPU worker's replies; true if `msg` was one. */
export function handleSavestateMessage(msg: CPUToMainMessage): boolean {
  switch (msg.type) {
    case "state-saved":
      pendingSaves.shift()?.({ ok: msg.info !== null, error: msg.error, info: msg.info });
      if (msg.info !== null) listeners.forEach((fn) => fn());
      return true;
    case "state-loaded":
      pendingLoads.shift()?.({ ok: msg.ok, error: msg.error, info: null });
      return true;
    case "states-listed":
      pendingLists.shift()?.(msg.states);
      return true;
    case "state-deleted":
      pendingDeletes.shift()?.();
      listeners.forEach((fn) => fn());
      return true;
    default:
      return false;
  }
}

function request<T>(queue: ((value: T) => void)[], message: MainToCPUMessage, fallback: T): Promise<T> {
  const target = worker;
  if (!target) return Promise.resolve(fallback);
  return new Promise((resolve) => {
    queue.push(resolve);
    target.postMessage(message);
  });
}

const NO_WORKER: StateResult = { ok: false, error: "the emulator is not running", info: null };

/** `auto`: an automatic state (src/autostate.ts), replacing the game's
 * previous one. */
export function saveState(auto = false): Promise<StateResult> {
  return request(pendingSaves, { type: "save-state", auto }, NO_WORKER);
}

/** The newest state of `titleId` (automatic or the player's) that this
 * build can load, if any. */
export async function latestState(titleId: string): Promise<SavestateInfo | null> {
  return (await listStates()).find((s) => s.titleId === titleId && s.loadable !== false) ?? null;
}

export function loadState(id: string): Promise<StateResult> {
  return request(pendingLoads, { type: "load-state", id }, NO_WORKER);
}

export function listStates(): Promise<readonly SavestateInfo[]> {
  return request(pendingLists, { type: "list-states" }, []);
}

export function deleteState(id: string): Promise<void> {
  return request(pendingDeletes, { type: "delete-state", id }, undefined);
}

/** How many of the player's own newest states "delete the older ones"
 * keeps; the button shows only when there are more. */
export const KEPT_STATES = 3;

/** The player's own states of this build past the newest `KEPT_STATES`:
 * a big game's state is a gigabyte, and nothing else ever removes one.
 * `states` come newest first. Pure. */
export function olderStates(states: readonly SavestateInfo[]): readonly SavestateInfo[] {
  return states.filter((s) => s.loadable !== false && !s.auto).slice(KEPT_STATES);
}

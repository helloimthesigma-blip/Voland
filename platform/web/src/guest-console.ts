/**
 * What the running guest printed (svcOutputDebugString) and whether it is
 * still running. Fed by main.ts from CPU-worker lifecycle messages; read
 * by the UI. State is replaced, never mutated (§3).
 */
import type { RunState } from "@bindings/load";

export interface GuestConsoleState {
  readonly lines: readonly string[];
  readonly runState: RunState | "idle";
  readonly detail: string;
  /** What the player can do about a stop; empty when there is nothing to say. */
  readonly advice: string;
  /** Guest frames presented in the last second (vi -> framebuffer slots). */
  readonly fps: number;
  /** Why the GPU stopped (out of memory, device lost); empty when it is fine. */
  readonly gpuTrouble: string;
  /** Game time per real time while the game runs in slow motion (the
   * audio worklet's measure, 0..1); 1 at full speed or when unknown. */
  readonly speed: number;
  /** No game can run until the page is loaded again. */
  readonly coreLost: boolean;
}

const MAX_LINES = 1000;

const NOTHING_YET: GuestConsoleState = { lines: [], runState: "idle", detail: "", advice: "", fps: 0, gpuTrouble: "", speed: 1, coreLost: false };
let state = NOTHING_YET;
const subscribers = new Set<(next: GuestConsoleState) => void>();

function publish(next: GuestConsoleState): void {
  state = next;
  subscribers.forEach((fn) => fn(state));
}

export function getGuestConsole(): GuestConsoleState {
  return state;
}

export function resetGuestConsole(): void {
  publish({ ...NOTHING_YET, coreLost: state.coreLost }); /* that stays until the page is loaded again */
}

export function appendGuestOutput(text: string): void {
  const lines = [...state.lines, ...text.split("\n")];
  publish({ ...state, lines: lines.length > MAX_LINES ? lines.slice(lines.length - MAX_LINES) : lines });
}

export function setGuestRunState(runState: RunState, detail: string, advice: string, coreLost = false): void {
  publish({ ...state, runState, detail, advice, coreLost: state.coreLost || coreLost });
}

export function setGpuTrouble(gpuTrouble: string): void {
  publish({ ...state, gpuTrouble });
}

export function setGuestFps(fps: number, speed = 1): void {
  if (fps !== state.fps || speed !== state.speed) publish({ ...state, fps, speed });
}

export function subscribeGuestConsole(fn: (next: GuestConsoleState) => void): () => void {
  subscribers.add(fn);
  return () => subscribers.delete(fn);
}

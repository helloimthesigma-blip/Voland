/**
 * When the running game must stand still (docs/DESIGN.md §16): paused by
 * the player or for graphics trouble, or in a hidden tab. main.ts asks
 * here and sends the CPU worker its pause and resume messages.
 */
import type { GPUToMainMessage } from "@bindings/protocol";

export type GpuTroubleReason = Extract<GPUToMainMessage, { type: "gpu-trouble" }>["reason"];

const DEVICE_GONE = "the graphics device stopped working, so nothing can be drawn any more; reload the page to play";

export class GuestPause {
  private held = false; /* by the player or for graphics trouble, not by a hidden tab */
  private deviceGone = false; /* for good: the GPU worker never makes a second device */

  hold(): void {
    this.held = true;
  }

  gpuTrouble(reason: GpuTroubleReason): void {
    this.held = true;
    if (reason !== "out-of-memory") this.deviceGone = true;
  }

  /** The player's Resume; false when the picture could not come back. */
  release(): boolean {
    if (this.deviceGone) return false;
    this.held = false;
    return true;
  }

  /** A game is about to load: why it cannot, or null (and an old pause ends). */
  refuseLoad(): string | null {
    return this.release() ? null : DEVICE_GONE;
  }

  /** The tab was hidden or shown; null: leave the game as it is. */
  onVisibility(hidden: boolean): "pause" | "resume" | null {
    if (hidden) return "pause";
    return this.held ? null : "resume";
  }

  /** The guest reports that it runs: a load starts it whatever happened
   * meanwhile, so a pause still in force has to be sent again. */
  mustStop(hidden: boolean): boolean {
    return hidden || this.held;
  }
}

/**
 * Is the WebGPU device still running work?
 *
 * A device can stop running work without an error or a lost event: on an
 * M1 (macOS 13) a draw in Tears of the Kingdom's fast travel left every
 * later submission dropped - the game ran on, the screen stayed black, and
 * a page left submitting to that GPU for minutes hung the Mac's
 * WindowServer (the owner lost their desktop session). After each present
 * (one check at a time) a small copy shows whether the device still runs
 * work. When the copy comes back wrong, or does not come back at all
 * within CHECK_DEAD_MS, the device counts as stalled: nothing more is sent
 * to it and the player is told (the guest pauses).
 *
 * Rebuilding the device instead was tried and dropped: the fault does not
 * strike every draw of the faulting shader, so the culprit could not be
 * named, and restarting on a wedged GPU is what hung the Mac.
 *
 * The GPU work itself is injected (`probe`), so the decisions here are
 * testable without WebGPU (tests/unit/device-watchdog.test.ts).
 */

/** A check unanswered this long is logged (once per this much waiting). */
export const CHECK_SLOW_MS = 10_000;
/** A check unanswered this long means the device is gone for the player:
 * long first-use shader compiles stall the queue for seconds, never this. */
export const CHECK_DEAD_MS = 30_000;

export interface WatchdogHooks {
  /** Submits the check copy; resolves true when it read back right. */
  readonly probe: () => Promise<boolean>;
  readonly now: () => number;
  /** The device stopped running work: called once. */
  readonly onStall: (detail: string) => void;
  /** A check has waited this many seconds (diagnostics). */
  readonly onSlow: (seconds: number) => void;
}

export class DeviceWatchdog {
  private stalledNow = false;
  private pendingSince: number | null = null;
  private slowReports = 0;
  private readonly hooks: WatchdogHooks;

  constructor(hooks: WatchdogHooks) {
    this.hooks = hooks;
  }

  get stalled(): boolean {
    return this.stalledNow;
  }

  /** After a present: starts a check unless one is still out. */
  check(): void {
    if (this.pendingSince !== null || this.stalledNow) return;
    this.pendingSince = this.hooks.now();
    this.slowReports = 0;
    this.hooks.probe().then((alive) => {
      if (!alive) this.stall("the graphics driver stopped running work");
    }, () => undefined /* a lost device is reported by device.lost */).finally(() => {
      this.pendingSince = null;
    });
  }

  /** From a timer (about once a second): notices a check that never returns. */
  tick(): void {
    if (this.pendingSince === null || this.stalledNow) return;
    const waited = this.hooks.now() - this.pendingSince;
    if (waited >= CHECK_DEAD_MS) {
      this.stall(`the graphics driver has not finished a check in ${Math.round(waited / 1000)} s`);
      return;
    }
    const reports = Math.floor(waited / CHECK_SLOW_MS);
    if (reports > this.slowReports) {
      this.slowReports = reports;
      this.hooks.onSlow(Math.round(waited / 1000));
    }
  }

  private stall(detail: string): void {
    if (this.stalledNow) return;
    this.stalledNow = true;
    this.hooks.onStall(detail);
  }
}

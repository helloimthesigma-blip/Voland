/** The drive file of tools/perf.mjs (--drive) and tools/wireless-pair.mjs: commands, one a line, appended while the page runs. */
import { readFileSync } from "node:fs";

/** How long a last line without its newline must stand unchanged before it counts. */
export const UNENDED_LINE_MS = 1000;

/**
 * Only a line that ends in a newline is a command: the file may be read in
 * the middle of an append, and half a command must not run. A file written
 * by hand may lack its last newline (printf go > FILE), which must not hang:
 * that line counts once the file has not changed for UNENDED_LINE_MS. Who
 * appends in pieces has that long for the next one.
 */
export class DriveFile {
  #path;
  #now;
  #text = "";
  #since = 0;

  /** `now`: milliseconds from any start; the tests' clock. Not Date.now(), which can be set. */
  constructor(path, now = () => performance.now()) {
    this.#path = path;
    this.#now = now;
  }

  /** Every command so far, without blank lines. */
  lines() {
    let text = "";
    try { text = readFileSync(this.#path, "utf8"); } catch { /* not yet */ }
    if (text !== this.#text) {
      this.#text = text;
      this.#since = this.#now();
    }
    const whole = this.#now() - this.#since >= UNENDED_LINE_MS ? text : text.slice(0, text.lastIndexOf("\n") + 1);
    return whole.split("\n").map((l) => l.trim()).filter(Boolean);
  }
}

/**
 * GPU time per pass, opt-in (`?gputime=1`): timestamp queries around every
 * render and compute pass the executor opens, read back after each
 * submission and summed by pass (its size, attachments and first shader),
 * to find where a title's GPU time goes. Needs the adapter's
 * "timestamp-query" feature; copies and buffer writes are not timed.
 */

/** Passes timed per submission; later ones in the same submission are not. */
const TIMER_PASSES = 1024;
const QUERIES_PER_PASS = 2;
const TIMESTAMP_BYTES = 8;
/** Submissions being read back at once; a submission finding none free goes untimed. */
const READBACK_BUFFERS = 6;
const NS_PER_MS = 1e6;
const MS_PER_S = 1000;
/** Passes listed in a report. */
const REPORT_TOP = 12;

interface Readback {
  readonly buffer: GPUBuffer;
  busy: boolean;
}

interface Total {
  ms: number;
  passes: number;
  draws: number;
}

export class PassTimer {
  private readonly querySet: GPUQuerySet;
  private readonly resolved: GPUBuffer;
  private readonly readbacks: readonly Readback[];
  private keys: string[] = [];
  private draws: number[] = [];
  private current = -1; /* the latest pass's index, or -1 when it is not timed */
  private labelled = false;
  private totals = new Map<string, Total>();
  private untimed = 0;
  private windowStart = performance.now();

  constructor(device: GPUDevice) {
    const bytes = TIMER_PASSES * QUERIES_PER_PASS * TIMESTAMP_BYTES;
    this.querySet = device.createQuerySet({ type: "timestamp", count: TIMER_PASSES * QUERIES_PER_PASS });
    this.resolved = device.createBuffer({ size: bytes, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.readbacks = Array.from({ length: READBACK_BUFFERS }, () => ({
      buffer: device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      busy: false,
    }));
  }

  /** The timestamp writes for a new pass called `key`, or undefined once this submission's are used up. */
  writes(key: string): GPURenderPassTimestampWrites | undefined {
    const index = this.keys.length;
    this.labelled = false;
    if (index >= TIMER_PASSES) {
      this.current = -1;
      this.untimed++;
      return undefined;
    }
    this.current = index;
    this.keys.push(key);
    this.draws.push(0);
    return { querySet: this.querySet, beginningOfPassWriteIndex: index * QUERIES_PER_PASS, endOfPassWriteIndex: index * QUERIES_PER_PASS + 1 };
  }

  /** A draw in the latest pass: the first one names it by its shader. */
  draw(shaderId: number): void {
    const last = this.current;
    if (last < 0) return;
    this.draws[last] = (this.draws[last] ?? 0) + 1;
    if (this.labelled) return;
    this.labelled = true;
    this.keys[last] = `${this.keys[last] ?? ""} s${shaderId}`;
  }

  /** Before `encoder` is finished: copies this submission's timestamps out.
   * Returns what to call once it is submitted, or null. */
  resolve(encoder: GPUCommandEncoder): (() => void) | null {
    const count = this.keys.length;
    if (!count) return null;
    const keys = this.keys;
    const draws = this.draws;
    this.keys = [];
    this.draws = [];
    this.current = -1;
    const readback = this.readbacks.find((r) => !r.busy);
    if (!readback) {
      this.untimed += count;
      return null;
    }
    const bytes = count * QUERIES_PER_PASS * TIMESTAMP_BYTES;
    encoder.resolveQuerySet(this.querySet, 0, count * QUERIES_PER_PASS, this.resolved, 0);
    encoder.copyBufferToBuffer(this.resolved, 0, readback.buffer, 0, bytes);
    readback.busy = true;
    return () => {
      readback.buffer.mapAsync(GPUMapMode.READ, 0, bytes).then(() => {
        const stamps = new BigUint64Array(readback.buffer.getMappedRange(0, bytes));
        for (let i = 0; i < count; i++) {
          const began = stamps[i * QUERIES_PER_PASS] ?? 0n;
          const ended = stamps[i * QUERIES_PER_PASS + 1] ?? 0n;
          if (ended <= began) continue;
          const key = keys[i] ?? "";
          const total = this.totals.get(key) ?? { ms: 0, passes: 0, draws: 0 };
          total.ms += Number(ended - began) / NS_PER_MS;
          total.passes++;
          total.draws += draws[i] ?? 0;
          this.totals.set(key, total);
        }
        readback.buffer.unmap();
        readback.busy = false;
      }, () => {
        readback.busy = false;
      });
    };
  }

  /** GPU milliseconds per second in timed passes, and the costliest passes. */
  report(reset: boolean): string {
    const seconds = Math.max((performance.now() - this.windowStart) / MS_PER_S, 1e-3);
    const rows = [...this.totals].sort((a, b) => b[1].ms - a[1].ms);
    const all = rows.reduce((sum, [, t]) => sum + t.ms, 0);
    const passes = rows.reduce((sum, [, t]) => sum + t.passes, 0);
    const top = rows.slice(0, REPORT_TOP).map(([key, t]) =>
      `${key}: ${(t.ms / seconds).toFixed(1)} ms/s, ${(t.passes / seconds).toFixed(0)} passes/s, ${(t.draws / Math.max(t.passes, 1)).toFixed(0)} draws each`);
    const text = `GPU time: ${(all / seconds).toFixed(0)} ms/s in ${(passes / seconds).toFixed(0)} passes/s` +
      ` (${this.untimed} untimed) | ${top.join(" | ")}`;
    if (reset) {
      this.totals = new Map();
      this.untimed = 0;
      this.windowStart = performance.now();
    }
    return text;
  }
}

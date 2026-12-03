/**
 * Which render targets let a draw skip a pipeline still being built
 * (?skipbuilding=N, gpu-executor.ts drawRedrawn): the rule over a target's
 * frame history, apart from the executor so it can be tested.
 */

/** ?skipbuilding=2: a target drawn in each of the last 3 frames (bits of its history). */
const SKIP_EVERY_FRAME = 0b111;
/** ?skipbuilding=3: a target drawn in at least half of the last 8 frames (every other frame too). */
export const SKIP_HISTORY_MASK = 0xff;
const SKIP_HISTORY_MIN = 4;
/** ?skipbuilding=4: a target drawn in each of the last 2 frames. */
const SKIP_LAST_TWO = 0b11;

/** Set bits in a 32-bit `x`. Pure. */
function popcount(x: number): number {
  let n = 0;
  for (let v = x >>> 0; v; v &= v - 1) n++;
  return n;
}

/** Whether a target with frame history `before` (bit j: drawn in frame
 * now-1-j) lets a draw into it skip a pipeline still being built, under
 * ?skipbuilding=`mode` 2-5 (1 also needs this frame's clear: drawRedrawn). Pure. */
export function skipAllowed(mode: number, before: number): boolean {
  if (mode === 2) return (before & SKIP_EVERY_FRAME) === SKIP_EVERY_FRAME;
  if (mode === 4) return (before & SKIP_LAST_TWO) === SKIP_LAST_TWO;
  const mostly = popcount(before & SKIP_HISTORY_MASK) >= SKIP_HISTORY_MIN;
  /* 5: 4 or 3. Games leave a target out for a frame at a cut, which is
   * when new pipelines arrive ("drawn 11111110"): 4 alone waited there
   * (Mario Kart's race start 2.4-2.8 s against 1.4-1.6). */
  if (mode === 5) return (before & SKIP_LAST_TWO) === SKIP_LAST_TWO || mostly;
  return mostly;
}

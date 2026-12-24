/**
 * The GPU pass timer (workers/gpu-pass-timer.ts): passes that overlap, as a
 * tile-based GPU runs them, count for the time they add, so the times sum
 * to the time the GPU was at work.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { addedTimes } from "../../workers/gpu-pass-timer.ts";

function stamps(passes: readonly (readonly [number, number])[]): BigUint64Array {
  return BigUint64Array.from(passes.flat().map(BigInt));
}

test("passes one after the other count whole, the gap between them not at all", () => {
  const { added, until } = addedTimes(stamps([[10, 20], [25, 40]]), 2, 0n);
  assert.deepEqual(added, [10n, 15n]);
  assert.equal(until, 40n);
});

test("overlapping passes sum to the time they cover together", () => {
  const { added, until } = addedTimes(stamps([[10, 50], [20, 70], [60, 80]]), 3, 0n);
  assert.deepEqual(added, [40n, 20n, 10n]);
  assert.equal(until, 80n);
});

test("a pass inside another counts up to its end, the outer one the rest", () => {
  const { added } = addedTimes(stamps([[10, 100], [20, 30]]), 2, 0n);
  assert.deepEqual(added, [80n, 10n]);
});

test("any passes sum to the length of time at least one covers", () => {
  let seed = 7;
  const next = (limit: number): number => (seed = (seed * 1103515245 + 12345) % 2147483648) % limit;
  for (let round = 0; round < 200; round++) {
    const passes = Array.from({ length: 1 + next(12) }, () => { const at = next(100); return [at, at + next(30)] as const; });
    const from = next(40);
    const { added } = addedTimes(stamps(passes), passes.length, BigInt(from));
    let covered = 0;
    for (let t = from; t < 140; t++) if (passes.some(([a, b]) => a <= t && t < b)) covered++;
    assert.equal(Number(added.reduce((sum, a) => sum + a, 0n)), covered, JSON.stringify({ passes, from }));
  }
});

test("time before the latest pass counted is not counted again", () => {
  const { added, until } = addedTimes(stamps([[10, 20], [15, 40]]), 2, 30n);
  assert.deepEqual(added, [0n, 10n]);
  assert.equal(until, 40n);
});

test("a pass without stamps adds nothing", () => {
  const { added, until } = addedTimes(stamps([[0, 0], [5, 9]]), 2, 0n);
  assert.deepEqual(added, [0n, 4n]);
  assert.equal(until, 9n);
});

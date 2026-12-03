/**
 * Which targets let a draw skip a pipeline still being built
 * (workers/skip-building.ts, ?skipbuilding=N).
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { skipAllowed } from "../../workers/skip-building.ts";

test("4 asks for the last 2 frames; 5 also takes half of the last 8", () => {
  /* A target drawn every frame but the last (a cut): 4 waits, 5 skips. */
  assert.equal(skipAllowed(4, 0b11111110), false);
  assert.equal(skipAllowed(5, 0b11111110), true);
  /* New this frame and the one before: both skip. */
  assert.equal(skipAllowed(4, 0b00000011), true);
  assert.equal(skipAllowed(5, 0b00000011), true);
  /* Drawn now and then (a table baked at load, a probe updated rarely): both wait. */
  assert.equal(skipAllowed(5, 0b00010001), false);
  assert.equal(skipAllowed(5, 0), false);
  /* Half of the last 8: 5 skips, older history does not count. */
  assert.equal(skipAllowed(5, 0b10101010), true);
  assert.equal(skipAllowed(5, 0b1111_00000000), false);
});

test("2 asks for each of the last 3 frames, 3 for half of the last 8", () => {
  assert.equal(skipAllowed(2, 0b111), true);
  assert.equal(skipAllowed(2, 0b110), false);
  assert.equal(skipAllowed(3, 0b01010101), true);
  assert.equal(skipAllowed(3, 0b00000111), false);
});

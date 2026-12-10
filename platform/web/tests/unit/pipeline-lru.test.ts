/**
 * The GPU executor's live-pipeline cap (workers/pipeline-lru.ts).
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { type LruEntry, lruVictims } from "../../workers/pipeline-lru.ts";

const LIMIT = 4;

function full(): Map<string, LruEntry> {
  return new Map<string, LruEntry>([["a", { used: 3 }], ["b", { used: 1 }], ["c", { used: 4 }], ["d", { used: 2 }]]);
}

test("at or under the cap nothing goes", () => {
  assert.deepEqual(lruVictims(full(), LIMIT, "a"), []);
  assert.deepEqual(lruVictims(new Map(), LIMIT, "x"), []);
});

test("past the cap the least recently used go, oldest first", () => {
  const m = full();
  m.set("e", { used: 5 });
  m.set("f", { used: 6 });
  assert.deepEqual(lruVictims(m, LIMIT, "f"), ["b", "d"]);
});

test("a pipeline admitted at a full cap stays (the Mario Kart menu bug)", () => {
  /* Built ahead and stamped as the newest use: an old one goes instead. */
  const m = full();
  m.set("ahead", { used: 5 });
  assert.deepEqual(lruVictims(m, LIMIT, "ahead"), ["b"]);
  /* Even unstamped (the old bug's entry), the one admitted is kept. */
  const n = full();
  n.set("ahead", {});
  assert.deepEqual(lruVictims(n, LIMIT, "ahead"), ["b"]);
});

test("unstamped entries count as the oldest", () => {
  const m = full();
  m.set("old", {});
  m.set("new", { used: 9 });
  assert.deepEqual(lruVictims(m, LIMIT, "new"), ["old", "b"]);
});

test("the input map is left as it was", () => {
  const m = full();
  m.set("e", { used: 5 });
  lruVictims(m, LIMIT, "e");
  assert.equal(m.size, LIMIT + 1);
});

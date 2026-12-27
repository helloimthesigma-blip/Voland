/**
 * Which save states "delete the older ones" offers (src/savestates.ts).
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import type { SavestateInfo } from "../../bindings/protocol.ts";
import { KEPT_STATES, olderStates } from "../../src/savestates.ts";

function state(id: string, more: Partial<SavestateInfo> = {}): SavestateInfo {
  return { id, titleId: "1", createdAt: 0, virtualSeconds: 0, bytes: 1, ...more };
}

test("the player's newest states are kept, the older ones offered", () => {
  const own = Array.from({ length: KEPT_STATES + 2 }, (_, i) => state(`own${i}`));
  assert.deepEqual(olderStates(own).map((s) => s.id), [`own${KEPT_STATES}`, `own${KEPT_STATES + 1}`]);
  assert.deepEqual(olderStates(own.slice(0, KEPT_STATES)), []);
});

test("the automatic state and other versions' states neither count nor go", () => {
  const own = Array.from({ length: KEPT_STATES + 1 }, (_, i) => state(`own${i}`));
  const mixed = [state("auto", { auto: true }), state("stale", { loadable: false }), ...own, state("stale2", { loadable: false })];
  assert.deepEqual(olderStates(mixed).map((s) => s.id), [`own${KEPT_STATES}`]);
});

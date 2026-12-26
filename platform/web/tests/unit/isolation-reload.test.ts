/**
 * The automatic reload for cross-origin isolation (src/isolation-reload.ts):
 * once per boot that is not isolated, and again after one that was.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { claimIsolationReload, isolationReached } from "../../src/isolation-reload.ts";

function stubSessionStorage(value: unknown): void {
  Object.defineProperty(globalThis, "sessionStorage", { configurable: true, value });
}

test("one reload per boot without isolation; an isolated boot allows the next", () => {
  const items = new Map<string, string>();
  stubSessionStorage({
    getItem: (key: string) => items.get(key) ?? null,
    setItem: (key: string, value: string) => { items.set(key, value); },
    removeItem: (key: string) => { items.delete(key); },
  });
  assert.equal(claimIsolationReload(), true);
  assert.equal(claimIsolationReload(), false); /* the reload did not help: no loop */
  isolationReached();
  assert.equal(claimIsolationReload(), true); /* a hard reload later in the same tab */
});

test("refused storage does not stop an isolated boot", () => {
  stubSessionStorage({ removeItem: () => { throw new Error("refused"); } });
  assert.doesNotThrow(isolationReached);
});

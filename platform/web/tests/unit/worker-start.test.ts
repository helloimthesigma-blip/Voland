/**
 * Boot's wait for the workers (src/worker-start.ts): a CPU worker slower
 * than the limit is waited for (the session would have no input or sound
 * without its layout), a GPU worker that never answers is not.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { workersStarted } from "../../src/worker-start.ts";

const LIMIT_MS = 20;
const never = new Promise<void>(() => undefined);
const after = (ms: number): Promise<void> => new Promise((resolve) => { setTimeout(resolve, ms); });

function recorder(): { readonly events: string[]; readonly onCpuSlow: () => void; readonly onGpuSilent: () => void } {
  const events: string[] = [];
  return { events, onCpuSlow: () => { events.push("cpu slow"); }, onGpuSilent: () => { events.push("gpu silent"); } };
}

test("a CPU worker slower than the limit is waited for, and said once", async () => {
  const { events, ...on } = recorder();
  const cpu = after(4 * LIMIT_MS).then(() => { events.push("cpu ready"); });
  await workersStarted({ cpu, gpu: cpu, limitMs: LIMIT_MS, ...on });
  assert.deepEqual(events, ["cpu slow", "cpu ready"]);
});

test("a GPU worker that never answers is given up after the limit", async () => {
  const { events, ...on } = recorder();
  await workersStarted({ cpu: Promise.resolve(), gpu: never, limitMs: LIMIT_MS, ...on });
  assert.deepEqual(events, ["gpu silent"]);
});

test("workers that answer in time report nothing, then or later", async () => {
  const { events, ...on } = recorder();
  await workersStarted({ cpu: Promise.resolve(), gpu: Promise.resolve(), limitMs: LIMIT_MS, ...on });
  await after(2 * LIMIT_MS);
  assert.deepEqual(events, []);
});

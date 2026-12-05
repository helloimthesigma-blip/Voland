/**
 * The device-alive watchdog (workers/device-watchdog.ts): a wrong check
 * copy, or one that never returns, stops all GPU work once.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { CHECK_DEAD_MS, CHECK_SLOW_MS, DeviceWatchdog } from "../../workers/device-watchdog.ts";

interface Rig {
  readonly watchdog: DeviceWatchdog;
  readonly stalls: string[];
  readonly slows: number[];
  readonly probes: { resolve: (alive: boolean) => void; reject: (e: Error) => void }[];
  setNow(ms: number): void;
}

function rig(): Rig {
  let now = 0;
  const stalls: string[] = [];
  const slows: number[] = [];
  const probes: Rig["probes"] = [];
  const watchdog = new DeviceWatchdog({
    probe: () => new Promise<boolean>((resolve, reject) => { probes.push({ resolve, reject }); }),
    now: () => now,
    onStall: (detail) => { stalls.push(detail); },
    onSlow: (seconds) => { slows.push(seconds); },
  });
  return { watchdog, stalls, slows, probes, setNow: (ms) => { now = ms; } };
}

const settle = (): Promise<void> => new Promise((r) => setImmediate(r));

test("a check that reads back right keeps the device running; the next present checks again", async () => {
  const r = rig();
  r.watchdog.check();
  r.watchdog.check(); /* one check at a time */
  assert.equal(r.probes.length, 1);
  r.probes[0]?.resolve(true);
  await settle();
  assert.equal(r.watchdog.stalled, false);
  r.watchdog.check();
  assert.equal(r.probes.length, 2);
  assert.deepEqual(r.stalls, []);
});

test("a check that reads back wrong stalls the device once, and no more checks go out", async () => {
  const r = rig();
  r.watchdog.check();
  r.probes[0]?.resolve(false);
  await settle();
  assert.equal(r.watchdog.stalled, true);
  assert.equal(r.stalls.length, 1);
  r.watchdog.check();
  r.watchdog.tick();
  assert.equal(r.probes.length, 1);
  assert.equal(r.stalls.length, 1);
});

test("a check that never returns is reported slow every 10 s, then stalls at 30 s", () => {
  const r = rig();
  r.setNow(1000);
  r.watchdog.check();
  r.setNow(1000 + CHECK_SLOW_MS - 1);
  r.watchdog.tick();
  assert.deepEqual(r.slows, []);
  r.setNow(1000 + CHECK_SLOW_MS);
  r.watchdog.tick();
  r.watchdog.tick(); /* the same 10 s is reported once */
  r.setNow(1000 + 2 * CHECK_SLOW_MS + 500);
  r.watchdog.tick();
  assert.deepEqual(r.slows, [10, 21]);
  assert.equal(r.watchdog.stalled, false);
  r.setNow(1000 + CHECK_DEAD_MS);
  r.watchdog.tick();
  assert.equal(r.watchdog.stalled, true);
  assert.deepEqual(r.stalls, ["the graphics driver has not finished a check in 30 s"]);
});

test("a slow check that does return clears the wait, so a later check starts its own clock", async () => {
  const r = rig();
  r.watchdog.check();
  r.setNow(CHECK_DEAD_MS - 1);
  r.probes[0]?.resolve(true);
  await settle();
  r.watchdog.check();
  r.setNow(CHECK_DEAD_MS + 5);
  r.watchdog.tick();
  assert.equal(r.watchdog.stalled, false);
});

test("a rejected check (device lost, reported elsewhere) does not stall, and checks resume", async () => {
  const r = rig();
  r.watchdog.check();
  r.probes[0]?.reject(new Error("lost"));
  await settle();
  assert.equal(r.watchdog.stalled, false);
  r.watchdog.check();
  assert.equal(r.probes.length, 2);
});

test("no check out: ticks do nothing", () => {
  const r = rig();
  r.setNow(10 * CHECK_DEAD_MS);
  r.watchdog.tick();
  assert.equal(r.watchdog.stalled, false);
  assert.deepEqual(r.slows, []);
});

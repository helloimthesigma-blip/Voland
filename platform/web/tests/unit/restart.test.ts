import assert from "node:assert/strict";
import { test } from "node:test";
import { OWN_RESTARTS, OWN_RESTARTS_MS, ownRestart } from "../../src/restart.ts";

test("a game that asks to be started again at every start is stopped", () => {
  let times: readonly number[] = [];
  const asked: boolean[] = [];
  for (let i = 0; i < OWN_RESTARTS + 2; i++) {
    const own = ownRestart(times, i * 30_000);
    times = own.times;
    asked.push(own.allowed);
  }
  assert.deepEqual(asked, [...Array.from({ length: OWN_RESTARTS }, () => true), false, true]); /* the last: the player opened it again */
});

test("one that asks now and then always is started", () => {
  let times: readonly number[] = [];
  for (let i = 0; i < 4 * OWN_RESTARTS; i++) {
    const own = ownRestart(times, i * (OWN_RESTARTS_MS / OWN_RESTARTS));
    assert.equal(own.allowed, true, `time ${i}`);
    assert.ok(own.times.length <= OWN_RESTARTS);
    times = own.times;
  }
});

/**
 * What the page knows of the running guest. A core let go of (a save state
 * that broke off half-way) is lost until the page is loaded again: neither
 * another game nor a later message takes that back.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { appendGuestOutput, getGuestConsole, resetGuestConsole, setGuestRunState } from "../../src/guest-console.ts";

test("a new game starts with nothing said", () => {
  appendGuestOutput("one\ntwo");
  setGuestRunState("crashed", "a fault", "advice");
  assert.deepEqual(getGuestConsole().lines, ["one", "two"]);
  assert.equal(getGuestConsole().coreLost, false);
  resetGuestConsole();
  assert.deepEqual(getGuestConsole().lines, []);
  assert.equal(getGuestConsole().runState, "idle");
  assert.equal(getGuestConsole().advice, "");
});

test("a lost core stays lost", () => {
  setGuestRunState("crashed", "half-way", "", true);
  assert.equal(getGuestConsole().coreLost, true);
  resetGuestConsole();
  assert.equal(getGuestConsole().coreLost, true);
  setGuestRunState("running", "", "");
  assert.equal(getGuestConsole().coreLost, true);
});

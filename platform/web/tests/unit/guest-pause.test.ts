/**
 * When the running game must stand still (src/guest-pause.ts): the
 * player's pause, graphics trouble and hidden tabs together.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { GuestPause } from "../../src/guest-pause.ts";

test("a hidden tab pauses and resumes; the player's pause outlasts it", () => {
  const pause = new GuestPause();
  assert.equal(pause.onVisibility(true), "pause");
  assert.equal(pause.onVisibility(false), "resume");
  pause.hold();
  assert.equal(pause.onVisibility(true), "pause");
  assert.equal(pause.onVisibility(false), null);
  assert.equal(pause.release(), true);
  assert.equal(pause.onVisibility(false), "resume");
});

test("a game that starts in a hidden tab is stopped again", () => {
  const pause = new GuestPause();
  assert.equal(pause.refuseLoad(), null);
  assert.equal(pause.mustStop(true), true);
  assert.equal(pause.mustStop(false), false);
});

test("a new game ends the last one's pause", () => {
  const pause = new GuestPause();
  pause.hold();
  assert.equal(pause.refuseLoad(), null);
  assert.equal(pause.mustStop(false), false);
});

test("a lost or stalled graphics device refuses Resume and every later game", () => {
  for (const reason of ["device-lost", "stalled"] as const) {
    const pause = new GuestPause();
    pause.gpuTrouble(reason);
    assert.equal(pause.release(), false, reason);
    assert.match(pause.refuseLoad() ?? "", /reload the page/, reason);
    assert.equal(pause.onVisibility(false), null, reason);
    assert.equal(pause.mustStop(false), true, reason); /* a save state loaded after a crash starts the guest */
  }
});

test("graphics memory running out can be resumed from, until the device goes too", () => {
  const pause = new GuestPause();
  pause.gpuTrouble("out-of-memory");
  assert.equal(pause.onVisibility(false), null);
  assert.equal(pause.release(), true);
  assert.equal(pause.refuseLoad(), null);
  pause.gpuTrouble("device-lost");
  pause.gpuTrouble("out-of-memory");
  assert.equal(pause.release(), false);
});

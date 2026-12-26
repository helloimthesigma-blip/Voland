/** Which mods the running game reads from (src/mods.ts). */
import assert from "node:assert/strict";
import { test } from "node:test";

import { handleModsMessage, modInUse, noteGameStarting } from "../../src/mods.ts";

test("a mod is in use by the running game that started with it", () => {
  const running = { titleId: "0100ABCD00000000", buildId: "", mods: ["Bigger Text"], cheats: [] };
  assert.equal(modInUse("0100abcd00000000", "Bigger Text", running), true);
  assert.equal(modInUse("0100ABCD00000000", "Hard Mode", running), false);
  assert.equal(modInUse("0100ABCD00002000", "Bigger Text", running), false);
  assert.equal(modInUse("0100ABCD00000000", "Bigger Text", null), false);
});

test("no mod is in use once a start failed: the game before it is closed", () => {
  assert.equal(handleModsMessage({ type: "cheats", titleId: "0100ABCD00000000", buildId: "", mods: ["Bigger Text"], cheats: [] }), true);
  assert.equal(modInUse("0100ABCD00000000", "Bigger Text"), true);
  assert.equal(handleModsMessage({ type: "load-failed", failure: { reason: "read-failed", message: "" } }), false);
  assert.equal(modInUse("0100ABCD00000000", "Bigger Text"), false);
});

test("while a game starts, any mod may be the one it is opening", () => {
  noteGameStarting();
  assert.equal(modInUse("0100ABCD00000000", "Hard Mode"), true);
  handleModsMessage({ type: "cheats", titleId: "0100ABCD00000000", buildId: "", mods: ["Bigger Text"], cheats: [] });
  assert.equal(modInUse("0100ABCD00000000", "Hard Mode"), false);
  assert.equal(modInUse("0100ABCD00000000", "Bigger Text"), true);
  noteGameStarting();
  handleModsMessage({ type: "load-failed", failure: { reason: "read-failed", message: "" } });
  assert.equal(modInUse("0100ABCD00000000", "Bigger Text"), false);
});

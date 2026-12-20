/**
 * The registered nickname of a tapped figure (workers/amiibo-name.ts).
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { amiiboNickname } from "../../workers/amiibo-name.ts";

test("amiiboNickname: the file name without its extension, ten characters at most", () => {
  assert.equal(amiiboNickname("link.bin"), "link");
  assert.equal(amiiboNickname("mario-wedding.bin"), "mario-wedd");
  assert.equal(amiiboNickname("Samus.v2.nfc"), "Samus.v2");
  assert.equal(amiiboNickname("noext"), "noext");
});

test("amiiboNickname: never splits a character; nothing left = amiibo", () => {
  assert.equal(amiiboNickname("🦊🦊🦊🦊🦊🦊🦊🦊🦊🦊🦊🦊.bin"), "🦊".repeat(10));
  assert.equal(amiiboNickname(".bin"), "amiibo");
  assert.equal(amiiboNickname("   .bin"), "amiibo");
  assert.equal(amiiboNickname(""), "amiibo");
});

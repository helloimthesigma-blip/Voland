/**
 * What the amiibo reader keeps (workers/amiibo-store.ts): the registered
 * nickname and the keys figures' areas are stored under.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { AMIIBO_AREA_RECORD_BYTES, amiiboNickname, uidKeyOfDump, uidKeyOfRecord } from "../../workers/amiibo-store.ts";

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

test("uidKeyOfDump / uidKeyOfRecord: the same seven UID bytes, skipping the dump's check byte", () => {
  const dump = new Uint8Array(540);
  dump.set([0x04, 0x11, 0x22, 0x99, 0x33, 0x44, 0x55, 0x66]); /* 0x99: BCC0 */
  assert.equal(uidKeyOfDump(dump), "04112233445566");
  assert.equal(uidKeyOfDump(dump.subarray(0, 0x5b)), null);
  const record = new Uint8Array(AMIIBO_AREA_RECORD_BYTES);
  record.set([0x04, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66], 5);
  assert.equal(uidKeyOfRecord(record), "04112233445566");
  assert.equal(uidKeyOfRecord(record.subarray(1)), null);
});

/**
 * Unit tests for workers/save-store.ts: save names, the tar export
 * format (long names through the ustar prefix), and its round trip.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { isSaveName, readTar, saveNameOfTar, tarNameOfSave, writeTar } from "../../workers/save-store.ts";

const NAME = `01-${"ab".repeat(64)}`;

test("save names: SS-<128 hex> only", () => {
  assert.equal(isSaveName(NAME), true);
  assert.equal(isSaveName("01-abc"), false);
  assert.equal(isSaveName(`${NAME}.crswap`), false);
});

test("tar names split for ustar and map back", () => {
  const entry = tarNameOfSave(NAME);
  assert.ok(entry.endsWith(".vsave"));
  assert.equal(saveNameOfTar(entry), NAME);
  assert.equal(saveNameOfTar("README.txt"), null);
});

test("tar round trip, with long names and odd sizes", () => {
  const files = new Map<string, Uint8Array>([
    [tarNameOfSave(NAME), Uint8Array.from({ length: 1300 }, (_, i) => i & 0xff)],
    [tarNameOfSave(`02-${"cd".repeat(64)}`), new Uint8Array(0)],
  ]);
  const tar = writeTar(files);
  assert.equal(tar.byteLength % 512, 0);
  const back = readTar(tar);
  assert.equal(back.size, 2);
  for (const [name, bytes] of files) assert.deepEqual([...(back.get(name) ?? [])], [...bytes]);
  /* A truncated tar yields what is whole, never garbage. */
  const cut = readTar(tar.slice(0, 700));
  assert.equal(cut.size, 0);
});

/** A tar of one record of `type` holding `record`, then a file whose own header carries only a short name. */
function tarWithNameRecord(type: string, record: Uint8Array, data: Uint8Array): Uint8Array {
  const TYPE_OFFSET = 156;
  const END_OF_ARCHIVE = 1024;
  const first = writeTar(new Map([["record", record]]));
  first[TYPE_OFFSET] = type.charCodeAt(0);
  const second = writeTar(new Map([["cut-short", data]]));
  const head = first.subarray(0, first.byteLength - END_OF_ARCHIVE);
  const out = new Uint8Array(head.byteLength + second.byteLength);
  out.set(head);
  out.set(second, head.byteLength);
  return out;
}

test("an export packed again by another tar keeps its long names (GNU L, pax x)", () => {
  const entry = tarNameOfSave(NAME);
  const data = Uint8Array.of(1, 2, 3);
  const text = new TextEncoder();
  const path = ` path=${entry}\n`;
  let length = path.length; /* a pax record counts its own digits */
  while (String(length).length + path.length !== length) length = String(length).length + path.length;
  const gnu = readTar(tarWithNameRecord("L", text.encode(`${entry}\0`), data));
  const pax = readTar(tarWithNameRecord("x", text.encode(`20 atime=1234567890\n${length}${path}`), data));
  for (const back of [gnu, pax]) {
    assert.deepEqual([...back.keys()], [entry]);
    assert.deepEqual([...(back.get(entry) ?? [])], [...data]);
  }
  /* A damaged pax record falls back to the header's name. */
  assert.deepEqual([...readTar(tarWithNameRecord("x", text.encode("9999 path=x\n"), data)).keys()], ["cut-short"]);
});

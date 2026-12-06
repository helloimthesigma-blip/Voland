/**
 * Save-state plans (workers/savestate.ts): the core's Savestate_Plan is
 * decoded as laid out in core/emulator.h, and a stored plan restores only
 * where every range sits at the same address with the same capacity.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  CHUNK_BYTES, type ChunkCodec, PLAN_BYTES, STORED_PLAN_END, buildMismatch, newStateId, parsePlan, parseStoredPlan, planMismatch,
  readState, readStoredPlan, writeState,
} from "../../workers/savestate.ts";

function planBytes(program: bigint, ranges: readonly (readonly [number, number, number, number])[]): Uint8Array {
  const bytes = new Uint8Array(PLAN_BYTES);
  const v = new DataView(bytes.buffer);
  v.setUint32(0, 1, true);
  v.setUint32(4, ranges.length, true);
  v.setBigUint64(8, program, true);
  v.setBigUint64(16, 600000n, true);
  v.setBigUint64(24, 19_200_000n * 5n, true);
  ranges.forEach(([address, length, capacity, kind], i) => {
    const at = 32 + 32 * i;
    v.setBigUint64(at, BigInt(address), true);
    v.setBigUint64(at + 8, BigInt(length), true);
    v.setBigUint64(at + 16, BigInt(capacity), true);
    v.setUint32(at + 24, kind, true);
  });
  return bytes;
}

const RANGES = [[0x1000, 600000, 600000, 1], [0x100000000, 0x2000_0000, 0x1_0000_0000, 5]] as const;

test("plans decode as the core lays them out", () => {
  const plan = parsePlan(planBytes(0x010013c00e930000n, RANGES));
  assert.equal(plan.version, 1);
  assert.equal(plan.programId, 0x010013c00e930000n);
  assert.equal(plan.virtualTicks / 19_200_000, 5);
  assert.deepEqual(plan.ranges[1], { address: 0x100000000, bytes: 0x2000_0000, capacity: 0x1_0000_0000, kind: 5 });
});

test("a state loads only into the same layout and game", () => {
  const stored = parsePlan(planBytes(1n, RANGES));
  assert.equal(planMismatch(stored, parsePlan(planBytes(1n, [[0x1000, 600000, 600000, 1], [0x100000000, 0x3000_0000, 0x1_0000_0000, 5]]))), null);
  assert.match(planMismatch(stored, parsePlan(planBytes(2n, RANGES))) ?? "", /different game/);
  assert.match(planMismatch(stored, parsePlan(planBytes(1n, [RANGES[0], [0x200000000, 0x2000_0000, 0x1_0000_0000, 5]]))) ?? "", /laid out differently/);
  /* The Emulator sits where the build put it: elsewhere, it is another build's state. */
  assert.match(planMismatch(stored, parsePlan(planBytes(1n, [[0x2000, 600000, 600000, 1], RANGES[1]]))) ?? "", /different version/);
});

test("state ids name the title and moment", () => {
  assert.equal(newStateId("010013C00E930000", 36), "010013C00E930000-10");
});

/* An in-memory FileSystemSyncAccessHandle: the calls savestate.ts makes. */
function memoryFile(): FileSystemSyncAccessHandle {
  let data = new Uint8Array(0);
  const handle = {
    truncate(size: number): void { data = data.slice(0, size); },
    write(bytes: Uint8Array, options: { at: number }): number {
      const end = options.at + bytes.byteLength;
      if (end > data.byteLength) {
        const grown = new Uint8Array(end);
        grown.set(data);
        data = grown;
      }
      data.set(bytes, options.at);
      return bytes.byteLength;
    },
    read(into: Uint8Array, options: { at: number }): number {
      const part = data.subarray(options.at, options.at + into.byteLength);
      into.set(part);
      return part.byteLength;
    },
    getSize(): number { return data.byteLength; },
    flush(): void {},
    close(): void {},
  };
  return handle as unknown as FileSystemSyncAccessHandle;
}

/* Packs a chunk of one repeated byte into that byte; anything else raw. */
function fillCodec(memory: ArrayBuffer): ChunkCodec {
  return {
    compress(address, length) {
      const bytes = new Uint8Array(memory, address, length);
      return bytes.every((b) => b === bytes[0]) ? Uint8Array.of(bytes[0] ?? 0) : null;
    },
    decompress(packed, address, length) {
      if (packed.byteLength !== 1) return false;
      new Uint8Array(memory, address, length).fill(packed[0] ?? 0);
      return true;
    },
  };
}

test("states round-trip packed, raw and zero chunks", () => {
  const base = 0x10000;
  const bytes = 3 * CHUNK_BYTES + 100;
  const plan = parsePlan(planBytes(1n, [[base, bytes, bytes, 1]]));
  const memory = new ArrayBuffer(base + 4 * CHUNK_BYTES);
  const view = new Uint8Array(memory, base, bytes);
  view.fill(0xAB, 0, CHUNK_BYTES);                                   /* packs */
  for (let i = CHUNK_BYTES; i < 2 * CHUNK_BYTES; i++) view[i] = i * 7; /* raw */
  view.fill(0x5A, 3 * CHUNK_BYTES);                                  /* short tail, packs */
  const expected = view.slice();
  const file = memoryFile();
  const written = writeState(file, memory, plan, fillCodec(memory));
  assert.ok(written < 2 * CHUNK_BYTES);
  const stored = readStoredPlan(file);
  assert.ok(stored);
  view.fill(0xFF);
  assert.ok(readState(file, memory, stored, plan, fillCodec(memory)));
  assert.deepEqual(new Uint8Array(memory, base, bytes), expected);
});

test("a packed chunk that does not decode refuses the load", () => {
  const plan = parsePlan(planBytes(1n, [[0, CHUNK_BYTES, CHUNK_BYTES, 1]]));
  const memory = new ArrayBuffer(CHUNK_BYTES);
  new Uint8Array(memory).fill(3);
  const file = memoryFile();
  writeState(file, memory, plan, fillCodec(memory));
  const refuse: ChunkCodec = { compress: () => null, decompress: () => false };
  assert.equal(readState(file, memory, plan, plan, refuse), false);
});

/* A build's identity (emulator_savestate_identity_ffi): version, emulator
 * bytes and its static ranges (kind 1: the Emulator; 9: the registers). */
function identity(version: number, emulatorBytes: number, emulatorAt = 0x1000): ReturnType<typeof parsePlan> {
  const bytes = new Uint8Array(PLAN_BYTES);
  const v = new DataView(bytes.buffer);
  v.setUint32(0, version, true);
  v.setUint32(4, 1, true);
  v.setBigUint64(16, BigInt(emulatorBytes), true);
  v.setBigUint64(32, BigInt(emulatorAt), true);
  v.setBigUint64(40, 600000n, true);
  v.setBigUint64(48, 600000n, true);
  v.setUint32(56, 1, true);
  return parsePlan(bytes);
}

test("a build's identity tells which stored states it can never load", () => {
  const stored = parsePlan(planBytes(1n, RANGES)); /* version 1, 600000 emulator bytes, the Emulator at 0x1000 */
  assert.equal(buildMismatch(stored, identity(1, 600000)), null); /* any game, any session layout: decided at load */
  assert.match(buildMismatch(stored, identity(1, 600008)) ?? "", /different version of Voland/);
  assert.match(buildMismatch(stored, identity(2, 600000)) ?? "", /different version of Voland/);
  /* Same size, but the build moved its static data: still another build's. */
  assert.match(buildMismatch(stored, identity(1, 600000, 0x2000)) ?? "", /different version of Voland/);
  assert.match(planMismatch(stored, identity(1, 600008)) ?? "", /different version of Voland/);
  /* A full plan of this build whose session ranges differ: not a build mismatch (planMismatch decides). */
  assert.equal(buildMismatch(stored, parsePlan(planBytes(1n, [RANGES[0], [0x200000000, 0x2000_0000, 0x1_0000_0000, 5]]))), null);
});

test("a state file's head holds its plan", () => {
  const plan = parsePlan(planBytes(7n, [[0, CHUNK_BYTES, CHUNK_BYTES, 1]]));
  const memory = new ArrayBuffer(CHUNK_BYTES);
  const file = memoryFile();
  writeState(file, memory, plan, fillCodec(memory));
  const head = new Uint8Array(STORED_PLAN_END);
  file.read(head, { at: 0 });
  assert.equal(parseStoredPlan(head)?.programId, 7n);
  assert.equal(parseStoredPlan(head.subarray(0, STORED_PLAN_END - 1)), null);
  assert.equal(parseStoredPlan(new Uint8Array(STORED_PLAN_END)), null);
});

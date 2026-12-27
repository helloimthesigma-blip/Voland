/**
 * Save-state plans (workers/savestate.ts): the core's Savestate_Plan is
 * decoded as laid out in core/emulator.h, and a stored plan restores only
 * where every range sits at the same address with the same capacity.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  CHUNK_BYTES, type ChunkCodec, PLAN_BYTES, STORED_PLAN_END, buildMismatch, coreBuildKey, isWholeState, listStates, newStateId, parsePlan, parseStoredPlan,
  planMismatch, readState, readStoredPlan, withBuildKey, writeState,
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

test("a file cut short, or with more after its end, is not a whole state", () => {
  const base = 0x10000;
  const bytes = 5 * CHUNK_BYTES + 100;
  const plan = parsePlan(planBytes(1n, [[base, bytes, bytes, 1], [0, 16, 16, 9]]));
  const memory = new ArrayBuffer(base + 6 * CHUNK_BYTES);
  const view = new Uint8Array(memory, base, bytes);
  view.fill(0xAB, 0, CHUNK_BYTES);
  for (let i = 2 * CHUNK_BYTES; i < 3 * CHUNK_BYTES; i++) view[i] = i * 7;
  view.fill(0x5A, 5 * CHUNK_BYTES);
  new Uint8Array(memory, 0, 16).set([1, 2, 3]);
  const file = memoryFile();
  const written = writeState(file, memory, plan, fillCodec(memory));
  assert.equal(file.getSize(), written);
  assert.ok(isWholeState(file, plan));
  file.write(new Uint8Array(1), { at: written });
  assert.equal(isWholeState(file, plan), false);
  for (let size = written - 1; size >= STORED_PLAN_END; size = size > written - 200 ? size - 1 : size - 997) {
    file.truncate(size);
    assert.equal(isWholeState(file, plan), false, `${size} of ${written} bytes`);
  }
  file.truncate(0);
  assert.equal(isWholeState(file, plan), false);
});

test("a write the storage does not take in full fails the save", () => {
  const plan = parsePlan(planBytes(1n, [[0, CHUNK_BYTES, CHUNK_BYTES, 1]]));
  const memory = new ArrayBuffer(CHUNK_BYTES);
  new Uint8Array(memory).fill(3);
  const file = memoryFile();
  const full = { ...file, write: (data: Uint8Array, options: { at: number }): number => Math.min(data.byteLength, Math.max(0, STORED_PLAN_END - options.at)) };
  assert.throws(() => writeState(full as unknown as FileSystemSyncAccessHandle, memory, plan, fillCodec(memory)), /storage is full/);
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

/* A module of these sections: [id, contents]. */
function wasmModule(sections: readonly (readonly [number, readonly number[]])[]): Uint8Array {
  const leb = (n: number): number[] => (n < 0x80 ? [n] : [(n & 0x7f) | 0x80, ...leb(n >>> 7)]);
  return Uint8Array.from([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0, ...sections.flatMap(([id, bytes]) => [id, ...leb(bytes.length), ...bytes])]);
}

test("a core's build key follows its function table and constants, not its code", () => {
  const long = Array.from({ length: 300 }, (_, i) => i & 0xff);
  const key = (table: readonly number[], code: readonly number[], data: readonly number[]): number =>
    coreBuildKey(wasmModule([[1, [9]], [9, table], [10, code], [11, data]]));
  const base = key([1, 2], long, [5, 6]);
  assert.notEqual(base, 0);
  assert.equal(key([1, 2], [...long, 7], [5, 6]), base);
  assert.notEqual(key([2, 1], long, [5, 6]), base);
  assert.notEqual(key([1, 2], long, [5, 7]), base);
  assert.equal(coreBuildKey(wasmModule([[1, [9]]])), 0);
  assert.equal(coreBuildKey(wasmModule([[11, long]]).subarray(0, 100)), 0); /* cut short */
  assert.equal(coreBuildKey(new Uint8Array(0)), 0);
});

test("a state of a build with other constants is refused, one without a key is checked by layout", () => {
  const plan = (key: number): ReturnType<typeof parsePlan> => parsePlan(withBuildKey(planBytes(1n, RANGES), key));
  assert.equal(plan(7).buildKey, 7);
  assert.equal(plan(0xffffffff).buildKey, 0xffffffff);
  assert.deepEqual(plan(7).ranges, plan(0).ranges);
  assert.match(planMismatch(plan(7), plan(8)) ?? "", /different version of Voland/);
  assert.equal(planMismatch(plan(7), plan(7)), null);
  assert.equal(planMismatch(plan(0), plan(8)), null);
  assert.equal(planMismatch(plan(7), plan(0)), null);
});

test("a state made with other mods, another update or DLC is refused, and says so", () => {
  const CONTENT_KEY_AT = 32 + 32 + 28; /* the second range's reserved word */
  const plan = (key: number): ReturnType<typeof parsePlan> => {
    const bytes = planBytes(1n, RANGES);
    new DataView(bytes.buffer).setUint32(CONTENT_KEY_AT, key, true);
    return parsePlan(bytes);
  };
  assert.equal(plan(0xfffffffe).contentKey, 0xfffffffe);
  assert.equal(planMismatch(plan(7), plan(7)), null);
  assert.match(planMismatch(plan(7), plan(8)) ?? "", /mods, update or DLC have changed/);
  assert.equal(buildMismatch(plan(7), plan(8)), null); /* the list still offers it: the mods can be put back */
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

/** A state directory whose every answer takes a turn of its own, as OPFS
 * does under a running game; `turns` counts them. */
function slowDirectory(files: ReadonlyMap<string, string>): { readonly root: unknown; readonly turns: () => number } {
  let turns = 0, waiting: (() => void)[] = [];
  const answer = <T>(value: T): Promise<T> => new Promise((resolve) => {
    waiting.push(() => resolve(value));
    if (waiting.length > 1) return;
    setImmediate(() => {
      turns++;
      const ready = waiting;
      waiting = [];
      ready.forEach((fn) => fn());
    });
  });
  const handle = (name: string): unknown => ({
    kind: "file",
    getFile: () => answer({
      text: () => answer(files.get(name) ?? ""),
      slice: () => ({ arrayBuffer: () => answer(new ArrayBuffer(0)) }),
    }),
  });
  const directory = {
    getFileHandle: (name: string) => answer(handle(name)),
    async *entries() {
      for (const name of files.keys()) yield [name, handle(name)];
    },
  };
  return { root: { getDirectoryHandle: () => answer(directory) }, turns: () => turns };
}

test("fifty states are listed in a few turns, newest first, a damaged one left out", async () => {
  const STATES = 50, FEW_TURNS = 10;
  const files = new Map<string, string>([["torn.json", "{\"id\":"], ["other.txt", "no listing"]]);
  for (let i = 0; i < STATES; i++) {
    /* Not stored in the order of their age. */
    const createdAt = (i * 7) % STATES;
    files.set(`s${createdAt}.json`, JSON.stringify({ id: `s${createdAt}`, titleId: "1", createdAt, virtualSeconds: 1, bytes: 1 }));
    files.set(`s${createdAt}.vstate`, "");
  }
  const { root, turns } = slowDirectory(files);
  const before = Object.getOwnPropertyDescriptor(navigator, "storage");
  Object.defineProperty(navigator, "storage", { configurable: true, value: { getDirectory: () => Promise.resolve(root) } });
  try {
    const states = await listStates(identity(1, 600000));
    assert.deepEqual(states.map((s) => s.createdAt), Array.from({ length: STATES }, (_, i) => STATES - 1 - i));
    assert.ok(turns() <= FEW_TURNS, `${turns()} turns`);
  } finally {
    if (before) Object.defineProperty(navigator, "storage", before);
    else Reflect.deleteProperty(navigator, "storage");
  }
});

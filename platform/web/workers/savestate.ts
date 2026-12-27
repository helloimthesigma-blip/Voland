/**
 * Save states in the browser (DESIGN.md §15 "save states"; core API in
 * core/emulator.h emulator_savestate_*). The core names the linear-memory
 * ranges that hold the machine; this copies them into one OPFS file per
 * state, skipping all-zero chunks (most of guest RAM), and back.
 *
 *   "savestates/<id>.vstate":
 *     u32 magic "VSST", u32 format version, u32 plan bytes, u32 chunk bytes,
 *     the core's Savestate_Plan as it was, then per range a u32 bitmap
 *     length and the bitmap (bit c: chunk c is stored), then the stored
 *     chunks in range/chunk order (a range's last chunk may be short).
 *     Version 2 gives each stored chunk a u32 size: the chunk's length if
 *     it is stored as is, fewer bytes if it is an LZ4 block (ChunkCodec);
 *     version 1 stored every chunk as is, without sizes. Game memory
 *     compresses about 4x (Celeste: 875 MB of non-zero chunks).
 *   "savestates/<id>.json": what the UI lists (title, time, size).
 *
 * The plan's addresses identify the session layout: a state only loads
 * where every range sits at the same address with the same capacity (the
 * same build, the same game, a fresh page load reaching the same layout).
 * Ranges hold pointers to the core's constants and functions too, which
 * another build may have elsewhere with every range in place: the plan
 * also carries the build's coreBuildKey.
 * Reads and writes use synchronous access handles while the machine is
 * frozen between slices, so what is stored is one consistent instant.
 */
import type { SavestateInfo } from "@bindings/protocol";

export const SAVESTATE_DIRECTORY = "savestates";
const MAGIC = 0x54535356; /* "VSST" */
const FORMAT_VERSION = 2;
const FORMAT_RAW_CHUNKS = 1; /* still read */
const CHUNK_SIZE_BYTES = 4;
export const CHUNK_BYTES = 64 * 1024;
const HEADER_BYTES = 16;

/* core/emulator.h Savestate_Plan (wasm64, little-endian). */
const PLAN_VERSION = 0;
const PLAN_RANGE_COUNT = 4;
const PLAN_PROGRAM_ID = 8;
const PLAN_EMULATOR_BYTES = 16;
const PLAN_VIRTUAL_TICKS = 24;
const PLAN_RANGES = 32;
const RANGE_BYTES = 32;
const RANGE_ADDRESS = 0;
const RANGE_LENGTH = 8;
const RANGE_CAPACITY = 16;
const RANGE_KIND = 24;
const RANGE_RESERVED = 28;
/* The first range's reserved word (0 from the core): the build key. */
const PLAN_BUILD_KEY = PLAN_RANGES + RANGE_RESERVED;
/* The second range's (core/emulator.h SAVESTATE_CONTENT_KEY_RANGE): the
 * mod, update and DLC files the game reads. */
const PLAN_CONTENT_KEY = PLAN_RANGES + RANGE_BYTES + RANGE_RESERVED;
export const PLAN_MAX_RANGES = 12;
/* core/emulator.h Savestate_Kind: the ranges at static addresses, which
 * only the build decides (emulator_savestate_identity holds just these). */
const RANGE_KIND_EMULATOR = 1;
const RANGE_KIND_REGISTERS = 9;
const BUILD_RANGE_KINDS: ReadonlySet<number> = new Set([RANGE_KIND_EMULATOR, RANGE_KIND_REGISTERS]);
export const PLAN_BYTES = PLAN_RANGES + PLAN_MAX_RANGES * RANGE_BYTES;
const TIMER_HZ = 19_200_000;

export interface PlanRange {
  readonly address: number;
  readonly bytes: number;
  readonly capacity: number;
  readonly kind: number;
}

export interface Plan {
  readonly version: number;
  readonly programId: bigint;
  readonly emulatorBytes: number;
  readonly virtualTicks: number;
  readonly ranges: readonly PlanRange[];
  /** The coreBuildKey of the build whose plan it is; 0: not known (states
   * from before 2026-12-23). */
  readonly buildKey: number;
  /** Differs when other mods, another update or other DLC are in use. */
  readonly contentKey: number;
  /** The plan's bytes as the core wrote them, with buildKey (stored verbatim). */
  readonly raw: Uint8Array;
}

/** Decodes a Savestate_Plan from `bytes` (PLAN_BYTES long). Pure. */
export function parsePlan(bytes: Uint8Array): Plan {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const count = Math.min(v.getUint32(PLAN_RANGE_COUNT, true), PLAN_MAX_RANGES);
  const ranges: PlanRange[] = [];
  for (let i = 0; i < count; i++) {
    const at = PLAN_RANGES + i * RANGE_BYTES;
    ranges.push({
      address: Number(v.getBigUint64(at + RANGE_ADDRESS, true)),
      bytes: Number(v.getBigUint64(at + RANGE_LENGTH, true)),
      capacity: Number(v.getBigUint64(at + RANGE_CAPACITY, true)),
      kind: v.getUint32(at + RANGE_KIND, true),
    });
  }
  return {
    version: v.getUint32(PLAN_VERSION, true),
    programId: v.getBigUint64(PLAN_PROGRAM_ID, true),
    emulatorBytes: Number(v.getBigUint64(PLAN_EMULATOR_BYTES, true)),
    virtualTicks: Number(v.getBigUint64(PLAN_VIRTUAL_TICKS, true)),
    ranges,
    buildKey: v.getUint32(PLAN_BUILD_KEY, true),
    contentKey: v.getUint32(PLAN_CONTENT_KEY, true),
    raw: bytes.slice(),
  };
}

/** `bytes` (a plan as the core wrote it) with the build's key in it. Pure. */
export function withBuildKey(bytes: Uint8Array, key: number): Uint8Array {
  const keyed = bytes.slice();
  new DataView(keyed.buffer).setUint32(PLAN_BUILD_KEY, key, true);
  return keyed;
}

const WASM_PREAMBLE_BYTES = 8;
const WASM_ELEMENT_SECTION = 9;
const WASM_DATA_SECTION = 11;
const LEB_BITS = 7;
const LEB_MAX_BYTES = 5;
const FNV_OFFSET = 0x811c9dc5;
const FNV_PRIME = 0x01000193;

/** A 32-bit key of what a core module puts where: its function table
 * (element section) and constants (data section). Builds that differ in
 * neither can load each other's states. 0: not a wasm module. Pure. */
export function coreBuildKey(wasm: Uint8Array): number {
  let key = FNV_OFFSET, found = false;
  let at = WASM_PREAMBLE_BYTES;
  while (at < wasm.byteLength) {
    const id = wasm[at++] ?? 0;
    let size = 0, more = true;
    for (let i = 0; more; i++) {
      const byte = wasm[at++];
      if (byte === undefined || i === LEB_MAX_BYTES) return 0;
      size += (byte & 0x7f) * 2 ** (LEB_BITS * i);
      more = byte >= 0x80;
    }
    if (at + size > wasm.byteLength) return 0;
    if (id === WASM_ELEMENT_SECTION || id === WASM_DATA_SECTION) {
      found = true;
      for (let i = at; i < at + size; i++) key = Math.imul(key ^ (wasm[i] ?? 0), FNV_PRIME) >>> 0;
    }
    at += size;
  }
  return found ? key || 1 : 0;
}

/** Why a state made under plan `stored` can never load into this build
 * (`now`: its plan, or its identity - emulator_savestate_identity_ffi),
 * whatever the session; or null. Pure. */
export function buildMismatch(stored: Plan, now: Plan): string | null {
  const DIFFERENT = "it was made by a different version of Voland";
  if (stored.version !== now.version || stored.emulatorBytes !== now.emulatorBytes) return DIFFERENT;
  if (stored.buildKey && now.buildKey && stored.buildKey !== now.buildKey) return DIFFERENT;
  for (const mine of now.ranges) {
    if (!BUILD_RANGE_KINDS.has(mine.kind)) continue;
    const theirs = stored.ranges.find((r) => r.kind === mine.kind);
    if (!theirs || theirs.address !== mine.address || theirs.capacity !== mine.capacity) return DIFFERENT;
  }
  return null;
}

/** Why a stored plan cannot be restored into the current one, or null. Pure. */
export function planMismatch(stored: Plan, now: Plan): string | null {
  const build = buildMismatch(stored, now);
  if (build) return build;
  if (stored.programId !== now.programId) return "it belongs to a different game";
  if (stored.contentKey !== now.contentKey) {
    return "the game's mods, update or DLC have changed since it was made (put them back as they were, start the game again, then load the state)";
  }
  if (stored.ranges.length !== now.ranges.length) return "the emulator's memory is laid out differently now";
  for (let i = 0; i < stored.ranges.length; i++) {
    const a = stored.ranges[i] as PlanRange, b = now.ranges[i] as PlanRange;
    if (a.kind !== b.kind || a.address !== b.address || a.capacity !== b.capacity || a.bytes > b.capacity) {
      return "the emulator's memory is laid out differently in this session (reload the page and start the game, then load the state before doing anything else)";
    }
  }
  return null;
}

function chunkCount(bytes: number): number {
  return Math.ceil(bytes / CHUNK_BYTES);
}

function isZero(view: Uint8Array): boolean {
  const words = view.byteLength >>> 2;
  const w = new Uint32Array(view.buffer, view.byteOffset, words);
  for (let i = 0; i < words; i++) if (w[i] !== 0) return false;
  for (let i = words << 2; i < view.byteLength; i++) if (view[i] !== 0) return false;
  return true;
}

async function stateDirectory(): Promise<FileSystemDirectoryHandle> {
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle(SAVESTATE_DIRECTORY, { create: true });
}

async function syncHandle(name: string, create: boolean): Promise<FileSystemSyncAccessHandle> {
  const dir = await stateDirectory();
  const file = await dir.getFileHandle(name, { create });
  return (file as FileSystemFileHandle & { createSyncAccessHandle(): Promise<FileSystemSyncAccessHandle> }).createSyncAccessHandle();
}

/** Opens a new state file for writing (before the machine is frozen). */
export function createStateFile(id: string): Promise<FileSystemSyncAccessHandle> {
  return syncHandle(`${id}.vstate`, true);
}

export function openStateFile(id: string): Promise<FileSystemSyncAccessHandle> {
  return syncHandle(`${id}.vstate`, false);
}

/** Compression of stored chunks (the core's LZ4, emulator_lz4_*_ffi). */
export interface ChunkCodec {
  /** The `length` bytes at linear-memory `address` as an LZ4 block (a
   * copy, outside shared memory), or null to store them as they are. */
  compress(address: number, length: number): Uint8Array | null;
  /** Decodes `packed` into the `length` bytes at linear-memory
   * `address`; false if it does not decode to exactly that. */
  decompress(packed: Uint8Array, address: number, length: number): boolean;
}

/** Writes `plan`'s ranges out of `memory` into `file` (synchronous: the
 * machine stays frozen), each stored chunk through `codec`. Returns the
 * bytes written. */
export function writeState(file: FileSystemSyncAccessHandle, memory: ArrayBufferLike, plan: Plan,
                           codec: ChunkCodec): number {
  file.truncate(0);
  const header = new DataView(new ArrayBuffer(HEADER_BYTES));
  header.setUint32(0, MAGIC, true);
  header.setUint32(4, FORMAT_VERSION, true);
  header.setUint32(8, plan.raw.byteLength, true);
  header.setUint32(12, CHUNK_BYTES, true);
  let at = 0;
  const put = (bytes: Uint8Array): void => {
    if (file.write(bytes, { at }) !== bytes.byteLength) throw new Error("the browser's storage is full");
    at += bytes.byteLength;
  };
  put(new Uint8Array(header.buffer));
  put(plan.raw);
  /* Bitmaps first (computed in a pass over memory), then the chunks. */
  const bitmaps = plan.ranges.map((range) => {
    const bitmap = new Uint8Array(Math.ceil(chunkCount(range.bytes) / 8));
    for (let c = 0; c < chunkCount(range.bytes); c++) {
      const start = range.address + c * CHUNK_BYTES;
      const length = Math.min(CHUNK_BYTES, range.bytes - c * CHUNK_BYTES);
      if (!isZero(new Uint8Array(memory, start, length))) bitmap[c >> 3] = (bitmap[c >> 3] ?? 0) | (1 << (c & 7));
    }
    return bitmap;
  });
  for (const bitmap of bitmaps) {
    const length = new DataView(new ArrayBuffer(4));
    length.setUint32(0, bitmap.byteLength, true);
    put(new Uint8Array(length.buffer));
    put(bitmap);
  }
  const scratch = new Uint8Array(CHUNK_BYTES); /* writes take unshared memory */
  const size = new DataView(new ArrayBuffer(CHUNK_SIZE_BYTES));
  plan.ranges.forEach((range, r) => {
    const bitmap = bitmaps[r] as Uint8Array;
    for (let c = 0; c < chunkCount(range.bytes); c++) {
      if (!((bitmap[c >> 3] ?? 0) & (1 << (c & 7)))) continue;
      const address = range.address + c * CHUNK_BYTES;
      const length = Math.min(CHUNK_BYTES, range.bytes - c * CHUNK_BYTES);
      const compressed = codec.compress(address, length);
      const packed = compressed && compressed.byteLength < length ? compressed : null; /* size === length means raw */
      size.setUint32(0, packed ? packed.byteLength : length, true);
      put(new Uint8Array(size.buffer));
      if (packed) {
        put(packed);
      } else {
        scratch.set(new Uint8Array(memory, address, length));
        put(scratch.subarray(0, length));
      }
    }
  });
  file.flush();
  return at;
}

/** A format version this reads, or null. */
function storedFormat(version: number): number | null {
  return version === FORMAT_VERSION || version === FORMAT_RAW_CHUNKS ? version : null;
}

/** A state file's first STORED_PLAN_END bytes: its header and plan. */
export const STORED_PLAN_END = HEADER_BYTES + PLAN_BYTES;

/** The plan in a state file's first STORED_PLAN_END bytes, or null if
 * they are not a state file's. Pure. */
export function parseStoredPlan(bytes: Uint8Array): Plan | null {
  if (bytes.byteLength < STORED_PLAN_END) return null;
  const v = new DataView(bytes.buffer, bytes.byteOffset, HEADER_BYTES);
  if (v.getUint32(0, true) !== MAGIC || storedFormat(v.getUint32(4, true)) === null) return null;
  if (v.getUint32(12, true) !== CHUNK_BYTES || v.getUint32(8, true) !== PLAN_BYTES) return null;
  return parsePlan(bytes.subarray(HEADER_BYTES, STORED_PLAN_END));
}

/** The plan stored in `file`, or null if it is not a state file. */
export function readStoredPlan(file: FileSystemSyncAccessHandle): Plan | null {
  const head = new Uint8Array(STORED_PLAN_END);
  if (file.read(head, { at: 0 }) !== STORED_PLAN_END) return null;
  return parseStoredPlan(head);
}

/** Whether the file's chunks are compressed, each with its size. */
function hasSizedChunks(file: FileSystemSyncAccessHandle): boolean | null {
  const header = new Uint8Array(HEADER_BYTES);
  if (file.read(header, { at: 0 }) !== HEADER_BYTES) return null;
  return new DataView(header.buffer).getUint32(4, true) === FORMAT_VERSION;
}

/** Each stored range's bitmap and where the chunks start, or null. */
function readBitmaps(file: FileSystemSyncAccessHandle, stored: Plan): { readonly bitmaps: readonly Uint8Array[]; readonly end: number } | null {
  let at = STORED_PLAN_END;
  const bitmaps: Uint8Array[] = [];
  for (const range of stored.ranges) {
    const length = new Uint8Array(4);
    if (file.read(length, { at }) !== 4) return null;
    at += 4;
    const bytes = new DataView(length.buffer).getUint32(0, true);
    if (bytes !== Math.ceil(chunkCount(range.bytes) / 8)) return null;
    const bitmap = new Uint8Array(bytes);
    if (file.read(bitmap, { at }) !== bytes) return null;
    at += bytes;
    bitmaps.push(bitmap);
  }
  return { bitmaps, end: at };
}

/** Whether every chunk the file says it holds is there and it ends with
 * the last one. Reads the bitmaps and sizes only: asked before readState
 * writes anything, so that a file cut short leaves the game as it was. */
export function isWholeState(file: FileSystemSyncAccessHandle, stored: Plan): boolean {
  const sized = hasSizedChunks(file);
  const head = readBitmaps(file, stored);
  if (sized === null || !head) return false;
  let at = head.end;
  const size = new Uint8Array(CHUNK_SIZE_BYTES);
  const sizeView = new DataView(size.buffer);
  for (const [r, range] of stored.ranges.entries()) {
    const bitmap = head.bitmaps[r] as Uint8Array;
    for (let c = 0; c < chunkCount(range.bytes); c++) {
      if (!((bitmap[c >> 3] ?? 0) & (1 << (c & 7)))) continue;
      const length = Math.min(CHUNK_BYTES, range.bytes - c * CHUNK_BYTES);
      if (!sized) {
        at += length;
        continue;
      }
      if (file.read(size, { at }) !== CHUNK_SIZE_BYTES) return false;
      const kept = sizeView.getUint32(0, true);
      if (kept > length) return false;
      at += CHUNK_SIZE_BYTES + kept;
    }
  }
  return at === file.getSize();
}

/** Writes the stored ranges back into `memory`: stored chunks are read,
 * missing ones zeroed, and what the current timeline used beyond the
 * stored extent (`now`) is zeroed too. Synchronous; false on a short read
 * (memory is then partly written: the caller must not resume it as is). */
export function readState(file: FileSystemSyncAccessHandle, memory: ArrayBufferLike, stored: Plan, now: Plan,
                          codec: ChunkCodec): boolean {
  const sized = hasSizedChunks(file);
  const head = readBitmaps(file, stored);
  if (sized === null || !head) return false;
  const bitmaps = head.bitmaps;
  let at = head.end;
  const scratch = new Uint8Array(CHUNK_BYTES);
  for (let r = 0; r < stored.ranges.length; r++) {
    const range = stored.ranges[r] as PlanRange;
    const bitmap = bitmaps[r] as Uint8Array;
    for (let c = 0; c < chunkCount(range.bytes); c++) {
      const length = Math.min(CHUNK_BYTES, range.bytes - c * CHUNK_BYTES);
      const target = new Uint8Array(memory, range.address + c * CHUNK_BYTES, length);
      if ((bitmap[c >> 3] ?? 0) & (1 << (c & 7))) {
        let kept = length;
        if (sized) {
          const size = new Uint8Array(CHUNK_SIZE_BYTES);
          if (file.read(size, { at }) !== CHUNK_SIZE_BYTES) return false;
          at += CHUNK_SIZE_BYTES;
          kept = new DataView(size.buffer).getUint32(0, true);
          if (kept > length) return false;
        }
        const chunk = scratch.subarray(0, kept);
        if (file.read(chunk, { at }) !== kept) return false;
        at += kept;
        if (kept === length) target.set(chunk);
        else if (!codec.decompress(chunk, range.address + c * CHUNK_BYTES, length)) return false;
      } else {
        target.fill(0);
      }
    }
    const later = (now.ranges[r] as PlanRange).bytes;
    if (later > range.bytes) new Uint8Array(memory, range.address + range.bytes, later - range.bytes).fill(0);
  }
  return true;
}

/* ---- the list the UI shows ---------------------------------------- */

export function stateInfo(id: string, titleId: string, plan: Plan, bytes: number, createdAt: number, auto = false): SavestateInfo {
  const info = { id, titleId, createdAt, virtualSeconds: plan.virtualTicks / TIMER_HZ, bytes };
  return auto ? { ...info, auto: true } : info;
}

export async function writeStateInfo(info: SavestateInfo): Promise<void> {
  const dir = await stateDirectory();
  const writable = await (await dir.getFileHandle(`${info.id}.json`, { create: true })).createWritable();
  await writable.write(JSON.stringify(info));
  await writable.close();
}

function isInfo(value: unknown): value is SavestateInfo {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return typeof v["id"] === "string" && typeof v["titleId"] === "string" && typeof v["createdAt"] === "number" &&
    typeof v["virtualSeconds"] === "number" && typeof v["bytes"] === "number";
}

/** `info` marked unloadable if its state file's plan is another build's
 * than `identity` (emulator_savestate_identity_ffi); as is when that is
 * not known (no identity, the file busy or unreadable). */
async function withLoadable(dir: FileSystemDirectoryHandle, info: SavestateInfo, identity: Plan | null): Promise<SavestateInfo> {
  if (!identity) return info;
  try {
    const file = await (await dir.getFileHandle(`${info.id}.vstate`)).getFile();
    const stored = parseStoredPlan(new Uint8Array(await file.slice(0, STORED_PLAN_END).arrayBuffer()));
    return stored && buildMismatch(stored, identity) ? { ...info, loadable: false } : info;
  } catch {
    return info;
  }
}

/** The state a .json listing describes; null: a damaged one. */
async function readListing(dir: FileSystemDirectoryHandle, listing: FileSystemFileHandle, identity: Plan | null): Promise<SavestateInfo | null> {
  try {
    const parsed: unknown = JSON.parse(await (await listing.getFile()).text());
    return isInfo(parsed) ? await withLoadable(dir, parsed, identity) : null;
  } catch {
    return null;
  }
}

/** Every stored state, newest first; with this build's `identity`, the
 * ones it cannot load are marked (SavestateInfo.loadable). All are read
 * at once: a running game leaves this worker a turn only now and then,
 * and one after the other 50 states took it ten seconds. */
export async function listStates(identity: Plan | null = null): Promise<readonly SavestateInfo[]> {
  if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) return [];
  const dir = await stateDirectory();
  const listings: FileSystemFileHandle[] = [];
  for await (const [name, handle] of dir.entries()) {
    if (handle.kind === "file" && name.endsWith(".json")) listings.push(handle as FileSystemFileHandle);
  }
  const states = await Promise.all(listings.map((listing) => readListing(dir, listing, identity)));
  return states.filter((state) => state !== null).sort((a, b) => b.createdAt - a.createdAt);
}

export async function deleteState(id: string): Promise<void> {
  const dir = await stateDirectory();
  await dir.removeEntry(`${id}.vstate`).catch(() => undefined);
  await dir.removeEntry(`${id}.json`).catch(() => undefined);
}

/** Removes state files whose save never finished (the tab closed under it):
 * nothing lists them, and each holds hundreds of MB. One that another tab
 * is still writing is locked by it, so removing it fails; it stays. */
export async function sweepUnfinishedStates(): Promise<number> {
  if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) return 0;
  const dir = await stateDirectory();
  const names = new Set<string>();
  for await (const [name] of dir.entries()) names.add(name);
  let removed = 0;
  for (const name of names) {
    if (!name.endsWith(".vstate") || names.has(name.replace(/\.vstate$/, ".json"))) continue;
    if (await dir.removeEntry(name).then(() => true, () => false)) removed++;
  }
  return removed;
}

/** A state id: the title and the moment, safe as an OPFS name. Pure. */
export function newStateId(titleId: string, now: number): string {
  return `${titleId}-${now.toString(36)}`;
}

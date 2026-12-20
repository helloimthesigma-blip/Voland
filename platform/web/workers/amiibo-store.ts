/**
 * What the virtual amiibo reader keeps for the page (core nfp.h):
 *   - the nickname a tapped figure is registered under, and
 *   - each figure's application area, as the core's NFP_AREA_RECORD, in
 *     OPFS under amiibo-areas/<UID hex>.area, so a game's data on the
 *     figure (a Smash figure player's training, say) outlives the session.
 * The tag dump itself is never stored: the user keeps their files.
 */

export const AMIIBO_NICKNAME_CHARS = 10;
/** NFP_AREA_RECORD_BYTES and the UID's place in a record (nfp.h). */
export const AMIIBO_AREA_RECORD_BYTES = 0x100;
const RECORD_UID = 5;
const UID_BYTES = 7;
/** The UID's bytes in a tag dump: page 0 bytes 0-2, page 1 bytes 0-3 (nfp.c). */
const DUMP_UID_HEAD = 3;
const DUMP_UID_TAIL = 4;
const DUMP_MIN_BYTES = 0x5c; /* NFP_DUMP_MIN_BYTES: through the figure id */
const AREAS_DIRECTORY = "amiibo-areas";
const AREA_SUFFIX = ".area";

/** The file name without its extension, at most ten characters (code
 * points, never a split surrogate pair); "amiibo" when nothing is left. Pure. */
export function amiiboNickname(fileName: string): string {
  const dot = fileName.lastIndexOf(".");
  const stem = (dot >= 0 ? fileName.slice(0, dot) : fileName).trim();
  const chars = Array.from(stem).slice(0, AMIIBO_NICKNAME_CHARS).join("");
  return chars.length > 0 ? chars : "amiibo";
}

function hex(bytes: Uint8Array): string {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** The figure's storage key (its UID in hex) from a tag dump; null when the
 * dump is too short to be one. Pure. */
export function uidKeyOfDump(dump: Uint8Array): string | null {
  if (dump.byteLength < DUMP_MIN_BYTES) return null;
  const uid = new Uint8Array(UID_BYTES);
  uid.set(dump.subarray(0, DUMP_UID_HEAD));
  uid.set(dump.subarray(DUMP_UID_HEAD + 1, DUMP_UID_HEAD + 1 + DUMP_UID_TAIL), DUMP_UID_HEAD);
  return hex(uid);
}

/** The storage key of the figure a record belongs to. Pure. */
export function uidKeyOfRecord(record: Uint8Array): string | null {
  if (record.byteLength !== AMIIBO_AREA_RECORD_BYTES) return null;
  return hex(record.subarray(RECORD_UID, RECORD_UID + UID_BYTES));
}

async function areasDirectory(): Promise<FileSystemDirectoryHandle | null> {
  if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) return null;
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle(AREAS_DIRECTORY, { create: true });
}

/** Stores a figure's area record (atomic replace). False without OPFS. */
export async function storeAmiiboArea(record: Uint8Array): Promise<boolean> {
  const key = uidKeyOfRecord(record);
  const dir = key ? await areasDirectory() : null;
  if (!key || !dir) return false;
  const file = await dir.getFileHandle(key + AREA_SUFFIX, { create: true });
  const writable = await file.createWritable(); /* a swap file until close() */
  await writable.write(new Uint8Array(record)); /* a copy: the source may view shared memory */
  await writable.close();
  return true;
}

/** The figure's stored area record, or null (none, or no OPFS). */
export async function loadAmiiboArea(key: string): Promise<Uint8Array | null> {
  const dir = await areasDirectory();
  if (!dir) return null;
  try {
    const file = await (await dir.getFileHandle(key + AREA_SUFFIX)).getFile();
    const bytes = new Uint8Array(await file.arrayBuffer());
    return bytes.byteLength === AMIIBO_AREA_RECORD_BYTES ? bytes : null;
  } catch {
    return null; /* never stored */
  }
}

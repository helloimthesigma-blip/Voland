/**
 * Mirrors core/hle/services/network/net_ring.h: the layout's network
 * region holds two single-producer rings of wireless-play messages (§20;
 * rule 6 - through linear memory, never postMessage). The core writes TX
 * (messages for other consoles) and reads RX; the page does the reverse.
 *
 * Ring: a 16-byte header (u32 write position, u32 read position, u32
 * dropped, reserved; positions count bytes and wrap at 2^32), then
 * NET_RING_BYTES of records: u16 length, u16 kind (message or PAD = skip
 * to the data's end), u32 to, the payload, padded to 8 bytes. Positions
 * are read and written with Atomics on both sides.
 */

export const NET_RING_HEADER_BYTES = 16;
export const NET_RING_BYTES = 65536;
export const NET_RING_TOTAL = NET_RING_HEADER_BYTES + NET_RING_BYTES;
export const NET_RING_TX_OFFSET = 0;
export const NET_RING_RX_OFFSET = NET_RING_TOTAL;
export const NET_REGION_BYTES = 2 * NET_RING_TOTAL;
const RECORD_HEADER = 8;
const ALIGN = 8;
const KIND_MESSAGE = 0;
const KIND_PAD = 1;
const WORD_WRITE = 0;
const WORD_READ = 1;
const WORD_DROPPED = 2;
const MAX_PAYLOAD = 0xffff;
const POSITION_MASK = 0xffffffff;

export interface NetRing {
  readonly words: Int32Array;  /* the header's u32 words */
  readonly data: Uint8Array;   /* NET_RING_BYTES */
  readonly view: DataView;     /* over `data` */
}

export interface NetRecord {
  readonly to: number;
  readonly payload: Uint8Array<ArrayBuffer>; /* a copy (sendable: not over shared memory) */
}

/** The ring at `base` (TX or RX) in `buffer`. */
export function netRing(buffer: ArrayBufferLike, base: number): NetRing {
  const data = new Uint8Array(buffer, base + NET_RING_HEADER_BYTES, NET_RING_BYTES);
  return {
    words: new Int32Array(buffer, base, NET_RING_HEADER_BYTES / Int32Array.BYTES_PER_ELEMENT),
    data,
    view: new DataView(buffer, base + NET_RING_HEADER_BYTES, NET_RING_BYTES),
  };
}

function padded(bytes: number): number {
  return Math.ceil(bytes / ALIGN) * ALIGN;
}

function position(ring: NetRing, word: number): number {
  return Atomics.load(ring.words, word) >>> 0;
}

/** Producer: false (and the ring's dropped count goes up) when it does not fit. */
export function netRingWrite(ring: NetRing, to: number, payload: Uint8Array): boolean {
  const need = padded(RECORD_HEADER + payload.length);
  const write = position(ring, WORD_WRITE), read = position(ring, WORD_READ);
  const at = write % NET_RING_BYTES, toEnd = NET_RING_BYTES - at;
  const pad = need > toEnd ? toEnd : 0;
  const used = (write - read) >>> 0;
  if (payload.length > MAX_PAYLOAD || NET_RING_BYTES - used < pad + need) {
    Atomics.add(ring.words, WORD_DROPPED, 1);
    return false;
  }
  if (pad) {
    ring.view.setUint16(at, 0, true);
    ring.view.setUint16(at + 2, KIND_PAD, true);
  }
  const record = (write + pad) % NET_RING_BYTES;
  ring.view.setUint16(record, payload.length, true);
  ring.view.setUint16(record + 2, KIND_MESSAGE, true);
  ring.view.setUint32(record + 4, to >>> 0, true);
  ring.data.set(payload, record + RECORD_HEADER);
  Atomics.store(ring.words, WORD_WRITE, (write + pad + need) & POSITION_MASK);
  return true;
}

/** Consumer: the oldest record, or null when the ring is empty. */
export function netRingRead(ring: NetRing): NetRecord | null {
  let read = position(ring, WORD_READ);
  const write = position(ring, WORD_WRITE);
  while (read !== write) {
    const at = read % NET_RING_BYTES;
    const length = ring.view.getUint16(at, true), kind = ring.view.getUint16(at + 2, true);
    if (kind === KIND_PAD) {
      read = (read + NET_RING_BYTES - at) >>> 0;
      continue;
    }
    const to = ring.view.getUint32(at + 4, true);
    const payload = new Uint8Array(length);
    payload.set(ring.data.subarray(at + RECORD_HEADER, at + RECORD_HEADER + length));
    Atomics.store(ring.words, WORD_READ, (read + padded(RECORD_HEADER + length)) & POSITION_MASK);
    return { to, payload };
  }
  Atomics.store(ring.words, WORD_READ, read & POSITION_MASK);
  return null;
}

/** Records the producer dropped for want of space. */
export function netRingDropped(ring: NetRing): number {
  return Atomics.load(ring.words, WORD_DROPPED) >>> 0;
}

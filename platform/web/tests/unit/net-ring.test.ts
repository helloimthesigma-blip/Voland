/**
 * Unit tests for bindings/net-ring.ts - the page's side of the network
 * region's rings (core/hle/services/network/net_ring.h): records keep
 * their order and address, wrap through PAD records, a full ring drops
 * and counts, and the byte layout is the C side's (a record written here
 * is laid out as net_ring_read expects).
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  NET_REGION_BYTES, NET_RING_BYTES, NET_RING_HEADER_BYTES, NET_RING_RX_OFFSET, NET_RING_TOTAL,
  netRing, netRingDropped, netRingRead, netRingWrite,
} from "../../bindings/net-ring.ts";

const BROADCAST = 0xffffffff;
const NODE_2 = 0xa9fe0102;
const ROUNDS = 5000;
const BIG = 1000;

function bytes(n: number, seed: number): Uint8Array {
  return Uint8Array.from({ length: n }, (_, i) => (seed + i) & 0xff);
}

test("the region holds both rings, RX after TX", () => {
  assert.equal(NET_RING_TOTAL, NET_RING_HEADER_BYTES + NET_RING_BYTES);
  assert.equal(NET_RING_RX_OFFSET, NET_RING_TOTAL);
  assert.equal(NET_REGION_BYTES, 2 * NET_RING_TOTAL);
});

test("records come back in order with their address", () => {
  const ring = netRing(new ArrayBuffer(NET_RING_TOTAL), 0);
  assert.equal(netRingRead(ring), null);
  assert.ok(netRingWrite(ring, BROADCAST, bytes(3, 1)));
  assert.ok(netRingWrite(ring, NODE_2, bytes(5, 9)));
  const first = netRingRead(ring), second = netRingRead(ring);
  assert.equal(first?.to, BROADCAST);
  assert.deepEqual(first?.payload, bytes(3, 1));
  assert.equal(second?.to, NODE_2);
  assert.deepEqual(second?.payload, bytes(5, 9));
  assert.equal(netRingRead(ring), null);
});

test("the C layout: header words, then u16 length, u16 kind, u32 to, payload", () => {
  const buffer = new ArrayBuffer(NET_RING_TOTAL);
  const ring = netRing(buffer, 0);
  assert.ok(netRingWrite(ring, NODE_2, bytes(3, 7)));
  const view = new DataView(buffer);
  assert.equal(view.getUint32(0, true), 16); /* write: an 8-byte header + 3, padded to 8 */
  assert.equal(view.getUint16(NET_RING_HEADER_BYTES, true), 3);
  assert.equal(view.getUint16(NET_RING_HEADER_BYTES + 2, true), 0);
  assert.equal(view.getUint32(NET_RING_HEADER_BYTES + 4, true), NODE_2);
  assert.equal(view.getUint8(NET_RING_HEADER_BYTES + 8), 7);
});

test("a full ring drops and counts; reading makes room", () => {
  const ring = netRing(new ArrayBuffer(NET_RING_TOTAL), 0);
  let written = 0;
  while (netRingWrite(ring, 1, bytes(BIG, 0))) written++;
  assert.ok(written > 0);
  assert.equal(netRingDropped(ring), 1);
  assert.ok(netRingRead(ring));
  assert.ok(netRingWrite(ring, 1, bytes(BIG, 0)));
});

test("many laps of odd sizes wrap intact", () => {
  const ring = netRing(new ArrayBuffer(NET_RING_TOTAL), 0);
  for (let i = 0; i < ROUNDS; i++) {
    const n = 1 + ((i * 37) % BIG);
    assert.ok(netRingWrite(ring, i, bytes(n, i)));
    const record = netRingRead(ring);
    assert.equal(record?.to, i);
    assert.deepEqual(record?.payload, bytes(n, i));
  }
});

/**
 * Room signalling (src/net/wireless.ts): two players in a room find each
 * other, and find each other again after their link failed - also when
 * the signals sent meanwhile were lost. WebRTC, the room's bus and the
 * page's timers are stand-ins.
 */
import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import { NET_REGION_BYTES } from "../../bindings/net-ring.ts";
import { createWirelessLink, type WirelessLink } from "../../src/net/wireless.ts";

const REJOIN_MS = 3000; /* as in wireless.ts */
const REJOIN_TICKS = 8; /* enough for an attempt that lost its offer to start over */

/* The page: timers run by hand, a document without a boot log. */
const timers = new Map<number, { readonly run: () => void; readonly ms: number }>();
let nextTimer = 1;
Object.assign(globalThis, {
  document: { getElementById: () => null },
  window: {
    setInterval: (run: () => void, ms: number): number => {
      timers.set(nextTimer, { run, ms });
      return nextTimer++;
    },
    clearInterval: (id: number): void => { timers.delete(id); },
    addEventListener: (): void => undefined,
  },
});
const rejoinTimers = (): readonly (() => void)[] =>
  [...timers.values()].filter((timer) => timer.ms === REJOIN_MS).map((timer) => timer.run);

/* The room's bus. */
let busUp = true;
let losesOffers = false;
let heldAnswers: (() => void)[] | null = null; /* an array: answers wait in it */
const members = new Set<FakeBroadcastChannel>();
class FakeBroadcastChannel {
  onmessage: ((event: { readonly data: unknown }) => void) | null = null;
  constructor() { members.add(this); }
  postMessage(data: object): void {
    if (!busUp || (losesOffers && Reflect.get(data, "kind") === "offer")) return;
    const deliver = (): void => {
      for (const member of members) if (member !== this) queueMicrotask(() => member.onmessage?.({ data }));
    };
    if (heldAnswers && Reflect.get(data, "kind") === "answer") heldAnswers.push(deliver);
    else deliver();
  }
}

class FakeChannel {
  readyState = "connecting";
  onopen: (() => void) | null = null;
  onclose: (() => void) | null = null;
  close(): void { this.readyState = "closed"; }
  open(): void {
    this.readyState = "open";
    this.onopen?.();
  }
}

/** An "SDP" is the connection's number; the answer reaching the offerer opens both channels. */
const peers: FakePeer[] = [];
class FakePeer {
  readonly number = String(peers.push(this) - 1);
  connectionState = "new";
  localDescription: { readonly sdp: string } | null = null;
  remoteDescription: { readonly type: string; readonly sdp: string } | null = null;
  onconnectionstatechange: (() => void) | null = null;
  ondatachannel: ((event: { readonly channel: FakeChannel }) => void) | null = null;
  channel = new FakeChannel();
  createDataChannel(): FakeChannel { return this.channel; }
  createOffer(): Promise<{ readonly sdp: string }> { return Promise.resolve({ sdp: this.number }); }
  createAnswer(): Promise<{ readonly sdp: string }> { return Promise.resolve({ sdp: this.number }); }
  setLocalDescription(description: { readonly sdp: string }): Promise<void> {
    this.localDescription = description;
    return Promise.resolve();
  }
  setRemoteDescription(description: { readonly type: string; readonly sdp: string }): Promise<void> {
    this.remoteDescription = description;
    const other = peers[Number(description.sdp)];
    if (description.type === "answer" && other) {
      other.ondatachannel?.({ channel: other.channel });
      for (const peer of [this, other]) {
        peer.connectionState = "connected";
        peer.channel.open();
      }
    }
    return Promise.resolve();
  }
  addIceCandidate(): Promise<void> { return Promise.resolve(); }
  close(): void { this.connectionState = "closed"; }
  fail(): void {
    this.connectionState = "failed";
    this.onconnectionstatechange?.();
  }
}
Object.assign(globalThis, { BroadcastChannel: FakeBroadcastChannel, RTCPeerConnection: FakePeer });

const settle = async (): Promise<void> => {
  for (let i = 0; i < 5; i++) await new Promise((resolve) => { setImmediate(resolve); });
};
const tick = async (times: number): Promise<void> => {
  for (let i = 0; i < times; i++) {
    for (const run of rejoinTimers()) run();
    await settle();
  }
};
const offererFirst = (): readonly FakePeer[] =>
  [...peers].sort((a) => (a.remoteDescription?.type === "answer" ? -1 : 1));
const states = (links: readonly WirelessLink[]): readonly (readonly string[])[] =>
  links.map((link) => link.peers().map((peer) => peer.state));

function player(): WirelessLink {
  const link = createWirelessLink({
    buffer: new ArrayBuffer(NET_REGION_BYTES), regionBase: 0, iceServers: () => [],
  });
  link.joinLocalRoom("test");
  return link;
}

async function room(): Promise<readonly WirelessLink[]> {
  const links = [player(), player()];
  await settle();
  assert.deepEqual(states(links), [["open"], ["open"]]);
  return links;
}

const CONNECTED = [["open"], ["open"]];

afterEach(() => {
  timers.clear();
  members.clear();
  peers.length = 0;
  busUp = true;
  losesOffers = false;
  heldAnswers = null;
});

test("both sides' links fail while the network is away: they meet again once it is back", async () => {
  const links = await room();
  busUp = false;
  for (const peer of [...peers]) peer.fail();
  await tick(3);
  assert.deepEqual(states(links), [[], []]);
  busUp = true;
  await tick(1);
  assert.deepEqual(states(links), CONNECTED);
  await tick(1);
  assert.equal(rejoinTimers().length, 0); /* nothing goes on asking */
});

for (const first of [0, 1]) {
  test(`one side's link fails before the other's (${first === 0 ? "offerer" : "answerer"} first)`, async () => {
    const links = await room();
    const old = offererFirst();
    old[first]?.fail();
    await tick(2);
    old[1 - first]?.fail();
    await tick(2);
    assert.deepEqual(states(links), CONNECTED);
    assert.equal(peers.length, 4); /* one new connection each */
  });
}

test("a player whose channel closed answers the other's hello before its own link has failed", async () => {
  const links = await room();
  const [one, two] = peers;
  if (two) two.channel.close(); /* the other side gave up and closed */
  one?.fail();
  await tick(1);
  assert.deepEqual(states(links), CONNECTED);
  two?.fail(); /* the old connection's late event must not end the new one */
  assert.deepEqual(states(links), CONNECTED);
});

test("an offer lost on the way is made again", async () => {
  const links = await room();
  losesOffers = true;
  for (const peer of [...peers]) peer.fail();
  await tick(2);
  losesOffers = false;
  await tick(REJOIN_TICKS);
  assert.deepEqual(states(links), CONNECTED);
});

test("an offer lost after only the channel closed on the offerer's side is made again", async () => {
  const links = await room();
  const [offerer, answerer] = offererFirst();
  offerer?.channel.close();
  losesOffers = true;
  answerer?.fail();
  await settle();
  losesOffers = false;
  await tick(REJOIN_TICKS);
  assert.deepEqual(states(links), CONNECTED);
  await tick(1);
  assert.equal(rejoinTimers().length, 0);
});

test("a link that opened after its attempt was given up survives a newcomer's hello", async () => {
  const links = await room();
  const held: (() => void)[] = [];
  heldAnswers = held;
  for (const peer of offererFirst()) peer.fail();
  await settle();
  const [offererTimer] = rejoinTimers();
  for (let i = 0; i < REJOIN_TICKS; i++) offererTimer?.(); /* the offerer's attempt runs out first */
  await settle();
  heldAnswers = null;
  for (const deliver of held) deliver();
  await settle();
  assert.deepEqual(states(links), CONNECTED);
  await tick(1);
  const before = peers.length;
  const third = player();
  await settle();
  assert.deepEqual(states([...links, third]), [["open", "open"], ["open", "open"], ["open", "open"]]);
  assert.equal(peers.length - before, 4); /* the newcomer's two links, and no other */
});

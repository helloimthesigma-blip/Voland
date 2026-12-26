/**
 * Wireless play's transport (§20): carries the core's ldn_net messages
 * between emulators over WebRTC DataChannels, unordered and without
 * retransmits (what local Wi-Fi gives a game).
 *
 * Every message goes to every other emulator; each core keeps what is
 * for it (ldn_net and network_link_deliver filter by console and
 * address), so the page needs no routing. A tab that invited players
 * (the hub of a star) also passes each one's messages on to the others.
 * Messages cross the core through the layout's network region
 * (bindings/net-ring.ts), never postMessage (rule 6).
 *
 * Signalling, three ways and no server of Voland's (hard rule 9):
 * - tabs of this browser in one room meet over a BroadcastChannel
 *   (?wireless=ROOM; tools/wireless-pair.mjs);
 * - across machines, codes the players pass each other however they
 *   like: the host's invite, the guest's reply (wireless-codes.ts);
 * - or a room code on a companion server a player runs
 *   (companion/server.mjs, src/net/companion.ts).
 * Without a STUN or TURN server (the player's own; none by default) only
 * players who can reach each other directly connect: the same network,
 * or public IPv6.
 */
import { NET_RING_RX_OFFSET, NET_RING_TX_OFFSET, netRing, netRingRead, netRingWrite } from "../../bindings/net-ring.ts";
import { appendLogLine } from "../log.ts";
import { decodeWirelessCode, encodeWirelessCode } from "./wireless-codes.ts";
import { companionBus } from "./companion.ts";
import type { CompanionServer, SignalBus } from "./companion.ts";

/* How often the page moves messages between the rings and the peers. */
const PUMP_MS = 4;
const SIGNAL_CHANNEL_PREFIX = "voland-wireless:";
const DATA_CHANNEL_LABEL = "ldn";
const RX_TO_UNUSED = 0;
const SHORT_ID = 8;
/* ICE gathering for a code: the code carries every candidate, so it waits
 * for them - at most this long (a STUN server that never answers). */
const GATHER_TIMEOUT_MS = 5000;
/* After a link in a room failed: hello again this often until the player is
 * back. An attempt still not open after this many hellos' time lost its
 * offer or answer on the way, and starts over. */
const REJOIN_MS = 3000;
const REJOIN_ATTEMPT_TICKS = 5;

export type WirelessPeerState = "connecting" | "open" | "closed";

export interface WirelessPeer {
  readonly id: string;
  readonly state: WirelessPeerState;
  readonly invited: boolean; /* this tab invited it (and relays for it) */
}

export interface WirelessLink {
  /** Tabs of this browser in `room` find each other (BroadcastChannel). */
  readonly joinLocalRoom: (room: string) => void;
  /** Players in `room` on the player's own companion server find each other. */
  readonly joinServerRoom: (server: CompanionServer, room: string) => void;
  /** Host: a new invitation's code, to send to one player. */
  readonly createInvite: () => Promise<string>;
  /** Host: a player's reply to one of this tab's invitations. */
  readonly acceptReply: (code: string) => Promise<void>;
  /** Guest: answers an invitation; resolves to the reply code. */
  readonly answerInvite: (code: string) => Promise<string>;
  readonly peers: () => readonly WirelessPeer[];
  /** Called whenever a peer comes, opens or goes; returns unsubscribe. */
  readonly subscribe: (listener: () => void) => () => void;
}

export interface WirelessOptions {
  readonly buffer: ArrayBufferLike;
  readonly regionBase: number; /* layout.networkRegionBase as a byte offset */
  /** The player's STUN/TURN servers, read for each new connection. */
  readonly iceServers: () => RTCIceServer[];
}

type Signal =
  | { readonly kind: "hello"; readonly from: string }
  | { readonly kind: "bye"; readonly from: string }
  | { readonly kind: "offer"; readonly from: string; readonly to: string; readonly sdp: string }
  | { readonly kind: "answer"; readonly from: string; readonly to: string; readonly sdp: string }
  | { readonly kind: "ice"; readonly from: string; readonly to: string; readonly candidate: RTCIceCandidateInit };

function isSignal(value: unknown): value is Signal {
  if (typeof value !== "object" || value === null) return false;
  const kind: unknown = Reflect.get(value, "kind"), from: unknown = Reflect.get(value, "from");
  return typeof from === "string" && (kind === "hello" || kind === "bye" || kind === "offer" || kind === "answer" ||
    kind === "ice");
}

/** Resolves once `connection` gathered its ICE candidates (or the timeout). */
function gathered(connection: RTCPeerConnection): Promise<void> {
  if (connection.iceGatheringState === "complete") return Promise.resolve();
  return new Promise((resolve) => {
    const timer = window.setTimeout(resolve, GATHER_TIMEOUT_MS);
    connection.addEventListener("icegatheringstatechange", () => {
      if (connection.iceGatheringState !== "complete") return;
      window.clearTimeout(timer);
      resolve();
    });
  });
}

export function createWirelessLink(options: WirelessOptions): WirelessLink {
  const self = crypto.randomUUID();
  const tx = netRing(options.buffer, options.regionBase + NET_RING_TX_OFFSET);
  const rx = netRing(options.buffer, options.regionBase + NET_RING_RX_OFFSET);
  const connections = new Map<string, RTCPeerConnection>();
  const channels = new Map<string, RTCDataChannel>();
  const invited = new Set<string>(); /* peers this tab relays for */
  const listeners = new Set<() => void>();
  const changed = (): void => { for (const listener of listeners) listener(); };

  const send = (payload: Uint8Array<ArrayBuffer>, except: string | null): void => {
    for (const [id, channel] of channels) {
      if (id !== except && channel.readyState === "open") channel.send(payload);
    }
  };

  const adopt = (id: string, channel: RTCDataChannel): void => {
    channels.set(id, channel);
    channel.binaryType = "arraybuffer";
    channel.onopen = () => {
      appendLogLine("info", `[wireless] connected to ${id.slice(0, SHORT_ID)}`);
      changed();
    };
    channel.onclose = () => {
      appendLogLine("info", `[wireless] ${id.slice(0, SHORT_ID)} left`);
      changed();
    };
    channel.onmessage = (event: MessageEvent<unknown>) => {
      if (!(event.data instanceof ArrayBuffer)) return;
      const payload = new Uint8Array(event.data);
      netRingWrite(rx, RX_TO_UNUSED, payload);
      if (invited.has(id)) send(payload, id); /* the hub passes it on to the other players */
    };
  };

  const drop = (id: string): void => {
    channels.get(id)?.close();
    connections.get(id)?.close();
    channels.delete(id);
    connections.delete(id);
    invited.delete(id);
    changed();
  };

  const connect = (id: string, initiator: boolean, onCandidate: ((c: RTCIceCandidateInit) => void) | null,
                   onFailed: (() => void) | null): RTCPeerConnection => {
    drop(id);
    const connection = new RTCPeerConnection({ iceServers: options.iceServers() });
    connections.set(id, connection);
    connection.onicecandidate = (event) => {
      if (event.candidate && onCandidate) onCandidate(event.candidate.toJSON());
    };
    connection.onconnectionstatechange = () => {
      if (connections.get(id) !== connection) return; /* a newer connection took its place */
      const state = connection.connectionState;
      if (state === "failed" || state === "closed") drop(id);
      else changed();
      if (state === "failed") onFailed?.();
    };
    if (initiator) adopt(id, connection.createDataChannel(DATA_CHANNEL_LABEL, { ordered: false, maxRetransmits: 0 }));
    else connection.ondatachannel = (event) => adopt(id, event.channel);
    changed();
    return connection;
  };

  /* Core -> peers. Without peers the messages go nowhere, as radio
   * with nobody near. */
  window.setInterval(() => {
    for (let record = netRingRead(tx); record; record = netRingRead(tx)) send(record.payload, null);
  }, PUMP_MS);

  /* Room signalling over a bus (the tabs' BroadcastChannel, or the
   * player's companion server): every tab says hello, the smaller id of
   * each pair offers, offers / answers / candidates go to one tab. */
  const joinRoom = (bus: SignalBus, label: string): void => {
    const known = new Set<string>(); /* tabs that said hello */
    const pendingIce = new Map<string, RTCIceCandidateInit[]>(); /* until the remote description is set */
    const post = (signal: Signal): void => bus.post(signal);
    /* Players whose link failed or closed, and the ticks the present attempt has taken. Hellos repeat
     * because the network is usually still away when a link fails, and posts get lost with it. */
    const lost = new Map<string, number>();
    let rejoinTimer = 0;
    const rejoin = (): void => {
      for (const [id, ticks] of [...lost]) {
        if (channels.get(id)?.readyState === "open") lost.delete(id);
        else if (known.has(id) && ticks < REJOIN_ATTEMPT_TICKS) lost.set(id, ticks + 1);
        else {
          known.delete(id);
          lost.set(id, 0);
        }
      }
      if (lost.size === 0) {
        window.clearInterval(rejoinTimer);
        rejoinTimer = 0;
      } else if ([...lost.keys()].some((id) => !known.has(id))) post({ kind: "hello", from: self });
    };
    const watchRejoin = (id: string): void => {
      lost.set(id, 0);
      if (rejoinTimer === 0) rejoinTimer = window.setInterval(rejoin, REJOIN_MS);
    };
    const linkFailed = (id: string): void => {
      known.delete(id);
      watchRejoin(id);
      post({ kind: "hello", from: self });
    };
    const roomConnect = (id: string, initiator: boolean): RTCPeerConnection => {
      pendingIce.set(id, []);
      return connect(id, initiator, (candidate) => post({ kind: "ice", from: self, to: id, candidate }),
                     () => linkFailed(id));
    };
    const setRemote = async (id: string, description: RTCSessionDescriptionInit): Promise<void> => {
      const connection = connections.get(id);
      if (!connection) return;
      await connection.setRemoteDescription(description);
      const waiting = pendingIce.get(id) ?? [];
      pendingIce.set(id, []);
      for (const candidate of waiting) await connection.addIceCandidate(candidate);
    };
    const onSignal = async (signal: Signal): Promise<void> => {
      if (signal.from === self) return;
      if (signal.kind === "hello") {
        const state = channels.get(signal.from)?.readyState;
        if (state === "open") return; /* also one that opened after its attempt was given up */
        if (known.has(signal.from)) {
          if (state !== "closed") return;
          watchRejoin(signal.from); /* the player gave the link up first, and starts over */
        }
        known.add(signal.from);
        post({ kind: "hello", from: self }); /* so a newcomer learns of this tab */
        if (self < signal.from) {
          const connection = roomConnect(signal.from, true);
          await connection.setLocalDescription(await connection.createOffer());
          post({ kind: "offer", from: self, to: signal.from, sdp: connection.localDescription?.sdp ?? "" });
        }
        return;
      }
      if (signal.kind === "bye") {
        known.delete(signal.from);
        lost.delete(signal.from);
        drop(signal.from);
        return;
      }
      if (signal.to !== self) return;
      if (signal.kind === "offer") {
        known.add(signal.from);
        const connection = roomConnect(signal.from, false);
        await setRemote(signal.from, { type: "offer", sdp: signal.sdp });
        await connection.setLocalDescription(await connection.createAnswer());
        post({ kind: "answer", from: self, to: signal.from, sdp: connection.localDescription?.sdp ?? "" });
        return;
      }
      if (signal.kind === "answer") {
        await setRemote(signal.from, { type: "answer", sdp: signal.sdp });
        return;
      }
      const connection = connections.get(signal.from);
      if (connection?.remoteDescription) await connection.addIceCandidate(signal.candidate);
      else pendingIce.get(signal.from)?.push(signal.candidate);
    };
    bus.listen((value) => {
      if (!isSignal(value)) return;
      onSignal(value).catch((error: unknown) => appendLogLine("warn", `[wireless] signalling: ${String(error)}`));
    });
    window.addEventListener("pagehide", () => post({ kind: "bye", from: self }), { once: true });
    post({ kind: "hello", from: self });
    appendLogLine("info", `[wireless] in ${label}`);
  };

  const joinLocalRoom = (room: string): void => {
    const channel = new BroadcastChannel(SIGNAL_CHANNEL_PREFIX + room);
    joinRoom({
      post: (signal) => channel.postMessage(signal),
      listen: (handler) => { channel.onmessage = (event: MessageEvent<unknown>) => handler(event.data); },
    }, `room "${room}" (tabs of this browser only)`);
  };

  const joinServerRoom = (server: CompanionServer, room: string): void => {
    joinRoom(companionBus(server, room, self), `room ${room} on ${server.url}`);
  };

  const createInvite = async (): Promise<string> => {
    const id = crypto.randomUUID();
    const connection = connect(id, true, null, null);
    invited.add(id);
    await connection.setLocalDescription(await connection.createOffer());
    await gathered(connection);
    return encodeWirelessCode({ kind: "invite", id, sdp: connection.localDescription?.sdp ?? "" });
  };

  const acceptReply = async (code: string): Promise<void> => {
    const reply = await decodeWirelessCode(code);
    if (reply.kind !== "reply") throw new Error("that is an invitation, not a reply");
    const connection = connections.get(reply.id);
    if (!connection || !invited.has(reply.id)) throw new Error("this reply is for an invitation from another tab");
    await connection.setRemoteDescription({ type: "answer", sdp: reply.sdp });
  };

  const answerInvite = async (code: string): Promise<string> => {
    const invite = await decodeWirelessCode(code);
    if (invite.kind !== "invite") throw new Error("that is a reply, not an invitation");
    const connection = connect(invite.id, false, null, null);
    await connection.setRemoteDescription({ type: "offer", sdp: invite.sdp });
    await connection.setLocalDescription(await connection.createAnswer());
    await gathered(connection);
    return encodeWirelessCode({ kind: "reply", id: invite.id, sdp: connection.localDescription?.sdp ?? "" });
  };

  const peers = (): readonly WirelessPeer[] => [...connections].map(([id, connection]) => ({
    id,
    state: channels.get(id)?.readyState === "open" ? "open"
      : connection.connectionState === "closed" || connection.connectionState === "failed" ? "closed" : "connecting",
    invited: invited.has(id),
  }));

  const subscribe = (listener: () => void): (() => void) => {
    listeners.add(listener);
    return () => listeners.delete(listener);
  };

  return { joinLocalRoom, joinServerRoom, createInvite, acceptReply, answerInvite, peers, subscribe };
}

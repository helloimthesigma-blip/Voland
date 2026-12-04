/**
 * Wireless play's transport (§20): carries the core's ldn_net messages
 * between emulators over WebRTC DataChannels, unordered and without
 * retransmits (what local Wi-Fi gives a game).
 *
 * Every message goes to every other emulator in the room; each core
 * keeps what is for it (ldn_net and network_link_deliver filter by
 * console and address), so the page needs no routing. Messages cross
 * the core through the layout's network region (bindings/net-ring.ts),
 * never postMessage (rule 6).
 *
 * Signalling: tabs of this browser in the same room find each other
 * over a BroadcastChannel - no server, nothing leaves the machine but
 * the peer connections themselves (hard rule 9: no Voland-run service).
 * A room across machines needs a signalling path the user chooses
 * (NEXT.md §2, not built yet).
 */
import { NET_RING_RX_OFFSET, NET_RING_TX_OFFSET, netRing, netRingRead, netRingWrite } from "../../bindings/net-ring.ts";
import { appendLogLine } from "../log.ts";

/* How often the page moves messages between the rings and the peers. */
const PUMP_MS = 4;
const SIGNAL_CHANNEL_PREFIX = "voland-wireless:";
const DATA_CHANNEL_LABEL = "ldn";
const RX_TO_UNUSED = 0;
const SHORT_ID = 8;

type Signal =
  | { readonly kind: "hello"; readonly from: string }
  | { readonly kind: "bye"; readonly from: string }
  | { readonly kind: "offer"; readonly from: string; readonly to: string; readonly sdp: string }
  | { readonly kind: "answer"; readonly from: string; readonly to: string; readonly sdp: string }
  | { readonly kind: "ice"; readonly from: string; readonly to: string; readonly candidate: RTCIceCandidateInit };

export interface WirelessOptions {
  readonly buffer: ArrayBufferLike;
  readonly regionBase: number; /* layout.networkRegionBase as a byte offset */
  readonly room: string;
}

function isSignal(value: unknown): value is Signal {
  if (typeof value !== "object" || value === null) return false;
  const kind: unknown = Reflect.get(value, "kind"), from: unknown = Reflect.get(value, "from");
  return typeof from === "string" && (kind === "hello" || kind === "bye" || kind === "offer" || kind === "answer" ||
    kind === "ice");
}

/** Starts the transport; returns a function that stops it. */
export function startWireless(options: WirelessOptions): () => void {
  const self = crypto.randomUUID();
  const tx = netRing(options.buffer, options.regionBase + NET_RING_TX_OFFSET);
  const rx = netRing(options.buffer, options.regionBase + NET_RING_RX_OFFSET);
  const known = new Set<string>();                         /* tabs that said hello */
  const connections = new Map<string, RTCPeerConnection>();
  const channels = new Map<string, RTCDataChannel>();
  const pendingIce = new Map<string, RTCIceCandidateInit[]>(); /* until the remote description is set */
  const signals = new BroadcastChannel(SIGNAL_CHANNEL_PREFIX + options.room);
  const post = (signal: Signal): void => signals.postMessage(signal);

  const adopt = (id: string, channel: RTCDataChannel): void => {
    channels.set(id, channel);
    channel.binaryType = "arraybuffer";
    channel.onopen = () =>
      appendLogLine("info", `[wireless] connected to ${id.slice(0, SHORT_ID)} (${channels.size} in the room)`);
    channel.onclose = () => appendLogLine("info", `[wireless] ${id.slice(0, SHORT_ID)} left`);
    channel.onmessage = (event: MessageEvent<unknown>) => {
      if (event.data instanceof ArrayBuffer) netRingWrite(rx, RX_TO_UNUSED, new Uint8Array(event.data));
    };
  };

  const drop = (id: string): void => {
    channels.get(id)?.close();
    connections.get(id)?.close();
    channels.delete(id);
    connections.delete(id);
    pendingIce.delete(id);
  };

  const connect = (id: string, initiator: boolean): RTCPeerConnection => {
    drop(id);
    const connection = new RTCPeerConnection({ iceServers: [] });
    connections.set(id, connection);
    pendingIce.set(id, []);
    connection.onicecandidate = (event) => {
      if (event.candidate) post({ kind: "ice", from: self, to: id, candidate: event.candidate.toJSON() });
    };
    connection.onconnectionstatechange = () => {
      if (connection.connectionState === "failed" || connection.connectionState === "closed") drop(id);
    };
    if (initiator) adopt(id, connection.createDataChannel(DATA_CHANNEL_LABEL, { ordered: false, maxRetransmits: 0 }));
    else connection.ondatachannel = (event) => adopt(id, event.channel);
    return connection;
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
      if (known.has(signal.from)) return;
      known.add(signal.from);
      post({ kind: "hello", from: self }); /* so a newcomer learns of this tab */
      if (self < signal.from) { /* one side offers: the smaller id */
        const connection = connect(signal.from, true);
        await connection.setLocalDescription(await connection.createOffer());
        post({ kind: "offer", from: self, to: signal.from, sdp: connection.localDescription?.sdp ?? "" });
      }
      return;
    }
    if (signal.kind === "bye") {
      known.delete(signal.from);
      drop(signal.from);
      return;
    }
    if (signal.to !== self) return;
    if (signal.kind === "offer") {
      known.add(signal.from);
      const connection = connect(signal.from, false);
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

  signals.onmessage = (event: MessageEvent<unknown>) => {
    if (!isSignal(event.data)) return;
    onSignal(event.data).catch((error: unknown) => appendLogLine("warn", `[wireless] signalling: ${String(error)}`));
  };

  /* Core -> peers. Without peers the messages go nowhere, as radio
   * with nobody near. */
  const pump = window.setInterval(() => {
    for (let record = netRingRead(tx); record; record = netRingRead(tx)) {
      for (const channel of channels.values()) {
        if (channel.readyState === "open") channel.send(record.payload);
      }
    }
  }, PUMP_MS);

  const stop = (): void => {
    window.clearInterval(pump);
    post({ kind: "bye", from: self });
    for (const id of [...connections.keys()]) drop(id);
    signals.close();
  };
  window.addEventListener("pagehide", stop, { once: true });
  post({ kind: "hello", from: self });
  appendLogLine("info", `[wireless] in room "${options.room}" (tabs of this browser only)`);
  return stop;
}

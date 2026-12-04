/**
 * platform/web/src/ui/WirelessPanel.tsx
 *
 * The "Play together" tab (§20): a game's local wireless play with
 * players elsewhere, over WebRTC (src/net/wireless.ts). No server: the
 * host makes an invitation code for each player, the player answers with
 * a reply code, the host enters it - then both open the game's wireless
 * menu (Mario Kart 8 Deluxe: Wireless Play), one creates a room and the
 * other joins it. The tab says what connecting exposes (the first-use
 * disclosure): the other player learns this machine's IP addresses, and
 * their game's wireless messages reach this game.
 */
import { For, Show, createSignal, onCleanup, onMount } from "solid-js";
import type { WirelessLink, WirelessPeer } from "../net/wireless";
import { readIceServerText, writeIceServerText } from "../net/ice-servers";
import { createCompanionRoom, readCompanionServer, writeCompanionServer } from "../net/companion";

interface WirelessPanelProps {
  readonly link: WirelessLink | null;
}

const STATE_LABEL: Readonly<Record<WirelessPeer["state"], string>> = {
  connecting: "connecting...",
  open: "connected",
  closed: "gone",
};
const SHORT_ID = 6;

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function CodeBox(props: { readonly code: string; readonly testId: string }) {
  const [copied, setCopied] = createSignal(false);
  return (
    <div class="voland-wireless-code">
      <textarea readonly rows={3} value={props.code} data-testid={props.testId}
                onFocus={(e) => e.currentTarget.select()} />
      <button type="button" class="voland-load-button voland-load-secondary"
              onClick={() => void navigator.clipboard?.writeText(props.code).then(() => setCopied(true))}>
        {copied() ? "Copied" : "Copy"}
      </button>
    </div>
  );
}

function WirelessPanel(props: WirelessPanelProps) {
  const [peers, setPeers] = createSignal<readonly WirelessPeer[]>([]);
  const [invite, setInvite] = createSignal("");
  const [replyIn, setReplyIn] = createSignal("");
  const [inviteIn, setInviteIn] = createSignal("");
  const [reply, setReply] = createSignal("");
  const [note, setNote] = createSignal("");
  const [busy, setBusy] = createSignal(false);
  const [servers, setServers] = createSignal(readIceServerText());
  const saved = readCompanionServer();
  const [serverUrl, setServerUrl] = createSignal(saved.url);
  const [serverToken, setServerToken] = createSignal(saved.token);
  const [roomIn, setRoomIn] = createSignal("");
  const [room, setRoom] = createSignal("");
  const server = () => ({ url: serverUrl().trim(), token: serverToken().trim() });
  const enterRoom = (link: WirelessLink, code: string): void => {
    writeCompanionServer(server());
    link.joinServerRoom(server(), code);
    setRoom(code);
  };

  onMount(() => {
    const link = props.link;
    if (!link) return;
    setPeers(link.peers());
    onCleanup(link.subscribe(() => setPeers(link.peers())));
  });

  const run = async (work: (link: WirelessLink) => Promise<void>): Promise<void> => {
    const link = props.link;
    if (!link || busy()) return;
    setBusy(true);
    setNote("");
    try {
      await work(link);
    } catch (error: unknown) {
      setNote(errorText(error));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div class="voland-tab-stack" data-testid="wireless">
      <Show when={props.link} fallback={<p class="voland-load-note">Wireless play is not available in this browser.</p>}>
        <p>
          Play a game's <b>local wireless</b> mode with someone elsewhere (Mario Kart 8 Deluxe: <i>Wireless Play</i>).
          Connect here first, then both open the game's wireless menu: one creates a room, the other joins it.
        </p>
        <p class="voland-load-note">
          Connecting links this browser directly to the other player's: they learn your IP addresses (they are in the
          codes), and their game's wireless messages reach your game. Only connect with people you trust.
        </p>

        <section class="voland-panel">
          <h4>Host: invite a player</h4>
          <button type="button" class="voland-load-button" data-testid="wireless-invite" disabled={busy()}
                  onClick={() => void run(async (link) => { setInvite(await link.createInvite()); })}>
            Make an invitation code
          </button>
          <Show when={invite()}>
            <p class="voland-load-note">Send this code to the player (one code per player):</p>
            <CodeBox code={invite()} testId="wireless-invite-code" />
            <label class="voland-wireless-field">
              <span>Their reply code</span>
              <textarea rows={3} value={replyIn()} data-testid="wireless-reply-in"
                        onInput={(e) => setReplyIn(e.currentTarget.value)} />
            </label>
            <button type="button" class="voland-load-button" data-testid="wireless-connect" disabled={busy() || !replyIn()}
                    onClick={() => void run(async (link) => {
                      await link.acceptReply(replyIn());
                      setReplyIn("");
                      setInvite("");
                    })}>
              Connect
            </button>
          </Show>
        </section>

        <section class="voland-panel">
          <h4>Join: answer an invitation</h4>
          <label class="voland-wireless-field">
            <span>Invitation code</span>
            <textarea rows={3} value={inviteIn()} data-testid="wireless-invite-in"
                      onInput={(e) => setInviteIn(e.currentTarget.value)} />
          </label>
          <button type="button" class="voland-load-button" data-testid="wireless-answer" disabled={busy() || !inviteIn()}
                  onClick={() => void run(async (link) => {
                    setReply(await link.answerInvite(inviteIn()));
                    setInviteIn("");
                  })}>
            Make my reply code
          </button>
          <Show when={reply()}>
            <p class="voland-load-note">Send this back to the host:</p>
            <CodeBox code={reply()} testId="wireless-reply-code" />
          </Show>
        </section>

        <details class="voland-panel" data-testid="wireless-server">
          <summary>Or a room code on your own companion server</summary>
          <p>
            A server a player runs (<code>node companion/server.mjs</code>, see Voland's docs) gives rooms short codes:
            everyone who enters the code connects, no codes to pass back. The server learns your IP address and who is in
            the room; the game's messages go browser to browser. A server at a LAN address needs HTTPS:{" "}
            <code>node companion/cert.mjs</code> makes its certificate and says how to trust it.
          </p>
          <label class="voland-wireless-field">
            <span>Server address</span>
            <input type="url" placeholder="https://..." value={serverUrl()} data-testid="wireless-server-url"
                   onInput={(e) => setServerUrl(e.currentTarget.value)} />
          </label>
          <label class="voland-wireless-field">
            <span>Token (if the server has one)</span>
            <input type="password" value={serverToken()} data-testid="wireless-server-token"
                   onInput={(e) => setServerToken(e.currentTarget.value)} />
          </label>
          <Show when={!room()} fallback={<p data-testid="wireless-room">In room <b>{room()}</b>: give this code to the others.</p>}>
            <button type="button" class="voland-load-button" data-testid="wireless-room-create" disabled={busy() || !serverUrl()}
                    onClick={() => void run(async (link) => enterRoom(link, await createCompanionRoom(server())))}>
              Create a room
            </button>
            <label class="voland-wireless-field">
              <span>Room code</span>
              <input value={roomIn()} data-testid="wireless-room-in" onInput={(e) => setRoomIn(e.currentTarget.value.toUpperCase())} />
            </label>
            <button type="button" class="voland-load-button" data-testid="wireless-room-join"
                    disabled={busy() || !serverUrl() || !roomIn().trim()}
                    onClick={() => void run(async (link) => enterRoom(link, roomIn().trim()))}>
              Join the room
            </button>
          </Show>
        </details>

        <Show when={note()}>{(text) => <p class="voland-load-note" data-testid="wireless-note">{text()}</p>}</Show>

        <section class="voland-panel">
          <h4>Players</h4>
          <Show when={peers().length} fallback={<p>Nobody connected yet.</p>}>
            <ul data-testid="wireless-peers">
              <For each={peers()}>
                {(peer) => (
                  <li data-state={peer.state}>
                    {peer.id.slice(0, SHORT_ID)}: {STATE_LABEL[peer.state]}{peer.invited ? " (you invited)" : ""}
                  </li>
                )}
              </For>
            </ul>
          </Show>
        </section>

        <details class="voland-panel">
          <summary>Across the internet: your STUN / TURN servers</summary>
          <p>
            Without one, only players who can reach each other directly connect (the same network, or public IPv6).
            Voland names no server: enter ones you run or trust, one per line - <code>stun:host:port</code>, or{" "}
            <code>turn:host:port username password</code>. Both players need them. They apply to new connections.
          </p>
          <textarea rows={3} value={servers()} data-testid="wireless-servers"
                    onInput={(e) => setServers(e.currentTarget.value)}
                    onChange={(e) => writeIceServerText(e.currentTarget.value)} />
        </details>
      </Show>
    </div>
  );
}

export default WirelessPanel;

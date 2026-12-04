/**
 * The client of a player's own companion server (DESIGN.md §20,
 * companion/server.mjs, docs/COMPANION_API.md): room codes, and a signal
 * bus over the room for wireless play's WebRTC set-up. The address and
 * token are the player's (no default, hard rule 9); what the server
 * answers is untrusted input.
 */

export interface CompanionServer {
  readonly url: string;   /* e.g. https://nas.local:8787 */
  readonly token: string; /* "" when the server needs none */
}

/** Signals out to the room, and every signal in. */
export interface SignalBus {
  readonly post: (signal: unknown) => void;
  readonly listen: (handler: (signal: unknown) => void) => void;
}

const STORAGE_KEY = "voland.wireless.companion";
const RETRY_MS = 2000;
const API = "/v1/rooms";

function base(server: CompanionServer): string {
  return server.url.replace(/\/+$/, "") + API;
}

function headers(server: CompanionServer): HeadersInit {
  return server.token
    ? { "Content-Type": "application/json", Authorization: `Bearer ${server.token}` }
    : { "Content-Type": "application/json" };
}

async function json(response: Response): Promise<unknown> {
  if (!response.ok) {
    throw new Error(response.status === 401 ? "the server wants another token" : `the server answered ${response.status}`);
  }
  return response.json() as Promise<unknown>;
}

/** A new room's code. */
export async function createCompanionRoom(server: CompanionServer): Promise<string> {
  const body = await json(await fetch(base(server), { method: "POST", headers: headers(server), body: "{}" }));
  const room: unknown = typeof body === "object" && body !== null ? Reflect.get(body, "room") : undefined;
  if (typeof room !== "string" || !/^[A-Z0-9]{4,12}$/.test(room)) throw new Error("the server sent no room code");
  return room;
}

/** The room as a signal bus for `self`: posts go to the room (a signal
 * with `to` to that player only), and a long poll brings the rest. */
export function companionBus(server: CompanionServer, room: string, self: string): SignalBus {
  const messages = `${base(server)}/${encodeURIComponent(room)}/messages`;
  let handler: ((signal: unknown) => void) | null = null;
  let after = 0;

  const poll = async (): Promise<void> => {
    for (;;) {
      try {
        const body = await json(await fetch(`${messages}?for=${encodeURIComponent(self)}&after=${after}`,
                                            { headers: headers(server) }));
        const list: unknown = typeof body === "object" && body !== null ? Reflect.get(body, "messages") : undefined;
        if (!Array.isArray(list)) continue;
        for (const message of list) {
          const seq: unknown = Reflect.get(message, "seq");
          if (typeof seq === "number" && seq > after) after = seq;
          handler?.(Reflect.get(message, "data"));
        }
      } catch {
        await new Promise((resolve) => setTimeout(resolve, RETRY_MS)); /* the server or the network away: try again */
      }
    }
  };

  return {
    post: (signal) => {
      const to: unknown = typeof signal === "object" && signal !== null ? Reflect.get(signal, "to") : undefined;
      void fetch(messages, {
        method: "POST",
        headers: headers(server),
        body: JSON.stringify({ from: self, to: typeof to === "string" ? to : null, data: signal }),
      }).catch(() => undefined);
    },
    listen: (next) => {
      handler = next;
      void poll();
    },
  };
}

export function readCompanionServer(): CompanionServer {
  try {
    const parsed: unknown = JSON.parse(globalThis.localStorage?.getItem(STORAGE_KEY) ?? "{}");
    const url: unknown = typeof parsed === "object" && parsed !== null ? Reflect.get(parsed, "url") : "";
    const token: unknown = typeof parsed === "object" && parsed !== null ? Reflect.get(parsed, "token") : "";
    return { url: typeof url === "string" ? url : "", token: typeof token === "string" ? token : "" };
  } catch {
    return { url: "", token: "" };
  }
}

export function writeCompanionServer(server: CompanionServer): void {
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(server));
  } catch { /* storage refused: this visit only */ }
}

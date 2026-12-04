/**
 * Wireless play's invitation and reply codes (§20, src/net/wireless.ts):
 * what two players pass each other - by chat, mail, anything - to
 * connect without a server. A code is "VOLAND1-" and the base64url of the
 * deflated JSON { kind, id, sdp }: the WebRTC session description with
 * every ICE candidate in it (so a code also holds the sender's IP
 * addresses, which the panel says).
 */

const PREFIX = "VOLAND1-";
const BASE64_PAD = /=+$/;

export interface WirelessCode {
  readonly kind: "invite" | "reply";
  readonly id: string;  /* the invitation's, so a reply finds its connection */
  readonly sdp: string;
}

async function transform(bytes: Uint8Array<ArrayBuffer>, stream: CompressionStream | DecompressionStream)
  : Promise<Uint8Array<ArrayBuffer>> {
  const out = new Response(new Blob([bytes]).stream().pipeThrough(stream));
  return new Uint8Array(await out.arrayBuffer());
}

function toBase64Url(bytes: Uint8Array): string {
  let binary = "";
  for (const b of bytes) binary += String.fromCharCode(b);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(BASE64_PAD, "");
}

function fromBase64Url(text: string): Uint8Array<ArrayBuffer> {
  const binary = atob(text.replace(/-/g, "+").replace(/_/g, "/"));
  return Uint8Array.from(binary, (c) => c.charCodeAt(0));
}

export async function encodeWirelessCode(code: WirelessCode): Promise<string> {
  const json = new TextEncoder().encode(JSON.stringify(code));
  return PREFIX + toBase64Url(await transform(json, new CompressionStream("deflate-raw")));
}

/** Throws on anything that is not a code (with a message for the player). */
export async function decodeWirelessCode(text: string): Promise<WirelessCode> {
  const trimmed = text.replace(/\s+/g, "");
  if (!trimmed.startsWith(PREFIX)) throw new Error("not a Voland wireless code");
  let parsed: unknown;
  try {
    const json = await transform(fromBase64Url(trimmed.slice(PREFIX.length)), new DecompressionStream("deflate-raw"));
    parsed = JSON.parse(new TextDecoder().decode(json));
  } catch {
    throw new Error("the code is damaged (copied only in part?)");
  }
  if (typeof parsed !== "object" || parsed === null) throw new Error("the code is damaged");
  const kind: unknown = Reflect.get(parsed, "kind"), id: unknown = Reflect.get(parsed, "id");
  const sdp: unknown = Reflect.get(parsed, "sdp");
  if ((kind !== "invite" && kind !== "reply") || typeof id !== "string" || typeof sdp !== "string")
    throw new Error("the code is damaged");
  return { kind, id, sdp };
}

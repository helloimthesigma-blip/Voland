/**
 * Unit tests for src/net/wireless-codes.ts: invitation and reply codes
 * round-trip (whitespace a chat added is ignored), are shorter than the
 * session description they carry, and anything else is refused with a
 * reason.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { decodeWirelessCode, encodeWirelessCode } from "../../src/net/wireless-codes.ts";

const SDP = "v=0\r\no=- 4611731400430051336 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\na=group:BUNDLE 0\r\n" +
  "m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\nc=IN IP4 0.0.0.0\r\n" +
  "a=candidate:1 1 udp 2122260223 192.168.1.20 54321 typ host\r\n".repeat(4) +
  "a=ice-ufrag:abcd\r\na=ice-pwd:0123456789abcdefghijklmn\r\na=sctp-port:5000\r\n";

test("an invitation round-trips, whitespace and all", async () => {
  const code = await encodeWirelessCode({ kind: "invite", id: "1234-abcd", sdp: SDP });
  assert.ok(code.startsWith("VOLAND1-"));
  assert.ok(code.length < SDP.length);
  const chatted = `${code.slice(0, 20)}\n  ${code.slice(20)} `;
  assert.deepEqual(await decodeWirelessCode(chatted), { kind: "invite", id: "1234-abcd", sdp: SDP });
});

test("a reply round-trips", async () => {
  const code = await encodeWirelessCode({ kind: "reply", id: "x", sdp: "v=0\r\n" });
  assert.deepEqual(await decodeWirelessCode(code), { kind: "reply", id: "x", sdp: "v=0\r\n" });
});

test("other text is refused with a reason", async () => {
  await assert.rejects(decodeWirelessCode("hello"), /not a Voland wireless code/);
  const code = await encodeWirelessCode({ kind: "invite", id: "1", sdp: SDP });
  await assert.rejects(decodeWirelessCode(code.slice(0, code.length / 2)), /damaged/);
});

test("ICE server lines: STUN, TURN with credentials, the rest skipped", async () => {
  const { parseIceServers } = await import("../../src/net/ice-servers.ts");
  assert.deepEqual(parseIceServers("stun:stun.example.net:3478\n\n turn:t.example.net:3478 me secret \nhttp://x\nnonsense"), [
    { urls: "stun:stun.example.net:3478" },
    { urls: "turn:t.example.net:3478", username: "me", credential: "secret" },
  ]);
});

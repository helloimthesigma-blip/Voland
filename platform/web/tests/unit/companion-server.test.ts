/**
 * Unit tests for companion/server.mjs (§20, docs/COMPANION_API.md) over a
 * real localhost socket: room codes, messages for everyone or one player
 * (never back to the sender), the long poll waking on a post, a token,
 * and refusals for unknown rooms and bad bodies.
 */
import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { after, before, test } from "node:test";

import { createCompanion } from "../../../../companion/server.mjs";

const TOKEN = "unit";
const companion = createCompanion({ token: TOKEN });
const server = createServer((req, res) => { void companion.handle(req, res); });
let base = "";
const auth = { Authorization: `Bearer ${TOKEN}` };

before(async () => {
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1/rooms`;
});
after(async () => {
  server.closeAllConnections();
  await new Promise<void>((resolve) => server.close(() => resolve()));
});

async function post(path: string, body: unknown, headers: Record<string, string> = auth): Promise<Response> {
  return fetch(base + path, { method: "POST", headers, body: JSON.stringify(body) });
}

async function room(): Promise<string> {
  const body: unknown = await (await post("", {})).json();
  const code: unknown = Reflect.get(body as object, "room");
  assert.equal(typeof code, "string");
  return code as string;
}

async function messages(code: string, id: string, since = 0): Promise<{ seq: number; from: string; data: unknown }[]> {
  const body: unknown = await (await fetch(`${base}/${code}/messages?for=${id}&after=${since}`, { headers: auth })).json();
  return Reflect.get(body as object, "messages") as { seq: number; from: string; data: unknown }[];
}

test("rooms have distinct six-letter codes; CORS and CORP on every answer", async () => {
  const response = await post("", {});
  assert.equal(response.headers.get("access-control-allow-origin"), "*");
  assert.equal(response.headers.get("cross-origin-resource-policy"), "cross-origin");
  const a = Reflect.get(await response.json() as object, "room"), b = await room();
  assert.match(String(a), /^[A-HJ-NP-Z2-9]{6}$/);
  assert.notEqual(a, b);
});

test("a message reaches everyone else, or the one player it names", async () => {
  const code = await room();
  await post(`/${code}/messages`, { from: "a", data: "hello" });
  await post(`/${code}/messages`, { from: "a", to: "b", data: "for b" });
  assert.deepEqual((await messages(code, "b")).map((m) => m.data), ["hello", "for b"]);
  assert.deepEqual((await messages(code, "c")).map((m) => m.data), ["hello"]);
  const own = await Promise.race([messages(code, "a"), new Promise<"waiting">((r) => setTimeout(() => r("waiting"), 300))]);
  assert.equal(own, "waiting"); /* nothing for its sender: the poll waits */
});

test("a waiting poll wakes on a post", async () => {
  const code = await room();
  const waiting = messages(code, "b");
  await new Promise((r) => setTimeout(r, 100));
  await post(`/${code}/messages`, { from: "a", data: 42 });
  assert.deepEqual((await waiting).map((m) => m.data), [42]);
});

test("refused: no token, unknown room, a body without its fields", async () => {
  assert.equal((await post("", {}, {})).status, 401);
  assert.equal((await post("/NOROOM/messages", { from: "a", data: 1 })).status, 404);
  const code = await room();
  assert.equal((await post(`/${code}/messages`, { data: 1 })).status, 400);
  assert.equal((await fetch(`${base}/${code}/messages`, { method: "OPTIONS" })).status, 204);
});

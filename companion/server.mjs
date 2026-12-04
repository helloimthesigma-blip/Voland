#!/usr/bin/env node
/**
 * Voland's companion server (DESIGN.md §20), the signalling part: rooms
 * with short codes, and the WebRTC offers, answers and ICE candidates
 * the players' browsers exchange through them. Self-hosted by a player -
 * Voland runs no instance and ships no default address (hard rule 9).
 * Node's standard library only; rooms live in memory.
 *
 *   node companion/server.mjs [--port 8787] [--host 127.0.0.1] [--token SECRET]
 *                             [--cert server.crt --key server.key]
 *
 * --cert/--key serve HTTPS (companion/cert.mjs makes them for a LAN
 * address); a Voland page reaches a plain-HTTP server on localhost only.
 *
 * API (docs/COMPANION_API.md), JSON over HTTP:
 *   POST /v1/rooms                          -> { room }          a new room code
 *   POST /v1/rooms/CODE/messages {from, to?, data}  -> { seq }  to: one player, or everyone
 *   GET  /v1/rooms/CODE/messages?for=ID&after=SEQ   -> { messages: [{seq, from, data}] }
 *        waits up to WAIT_MS for one (long poll)
 * With --token, every request needs "Authorization: Bearer SECRET".
 * Session metadata only: the server sees who signals whom, never game data
 * (that goes browser to browser).
 */
import { readFileSync } from "node:fs";
import { createServer } from "node:http";
import { createServer as createTlsServer } from "node:https";
import { randomInt } from "node:crypto";

const DEFAULT_PORT = 8787;
const DEFAULT_HOST = "127.0.0.1";
const WAIT_MS = 20_000;
const ROOM_IDLE_MS = 60 * 60 * 1000;
const ROOM_MESSAGES = 512;          /* kept per room; older ones drop */
const ROOMS_MAX = 1024;
const BODY_MAX = 64 * 1024;         /* an offer with its candidates is a few KiB */
const CODE_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"; /* no 0/O, 1/I */
const CODE_LENGTH = 6;
const ID_MAX = 64;
const SWEEP_MS = 60_000;

function parseArgs(argv) {
  const opts = { port: DEFAULT_PORT, host: DEFAULT_HOST, token: "", cert: "", key: "" };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i], next = () => argv[++i];
    if (a === "--port") opts.port = Number(next());
    else if (a === "--host") opts.host = next();
    else if (a === "--token") opts.token = next();
    else if (a === "--cert") opts.cert = next();
    else if (a === "--key") opts.key = next();
    else throw new Error(`unknown argument ${a}`);
  }
  if (!opts.cert !== !opts.key) throw new Error("--cert and --key go together");
  return opts;
}

/** The server's state and request handler, separate from the socket (tests use it directly). */
export function createCompanion({ token = "" } = {}) {
  const rooms = new Map(); /* code -> { messages: [{seq, from, to, data}], seq, touched, waiters: Set } */

  const newCode = () => {
    for (;;) {
      let code = "";
      for (let i = 0; i < CODE_LENGTH; i++) code += CODE_LETTERS[randomInt(CODE_LETTERS.length)];
      if (!rooms.has(code)) return code;
    }
  };

  const sweep = () => {
    const now = Date.now();
    for (const [code, room] of rooms) if (now - room.touched > ROOM_IDLE_MS && !room.waiters.size) rooms.delete(code);
  };

  const pending = (room, id, after) =>
    room.messages.filter((m) => m.seq > after && m.from !== id && (m.to === null || m.to === id))
      .map(({ seq, from, data }) => ({ seq, from, data }));

  const headers = {
    "Content-Type": "application/json",
    "Cache-Control": "no-store",
    /* Voland pages are cross-origin isolated (COEP require-corp) and on
     * another origin: CORS and CORP on every response, and Chromium's
     * Private Network Access for a server on the LAN. */
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Authorization, Content-Type",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Private-Network": "true",
    "Cross-Origin-Resource-Policy": "cross-origin",
  };
  const reply = (res, status, body) => {
    res.writeHead(status, headers);
    res.end(JSON.stringify(body));
  };

  const readBody = (req) => new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on("data", (chunk) => {
      size += chunk.length;
      if (size > BODY_MAX) {
        reject(new Error("too large"));
        req.destroy();
      } else chunks.push(chunk);
    });
    req.on("end", () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}"));
      } catch {
        reject(new Error("not JSON"));
      }
    });
    req.on("error", reject);
  });

  const validId = (id) => typeof id === "string" && id.length > 0 && id.length <= ID_MAX;

  const handle = async (req, res) => {
    if (req.method === "OPTIONS") return reply(res, 204, {});
    if (token && req.headers.authorization !== `Bearer ${token}`) return reply(res, 401, { error: "token" });
    const url = new URL(req.url ?? "/", "http://companion");
    const parts = url.pathname.split("/").filter(Boolean);
    if (parts[0] !== "v1" || parts[1] !== "rooms") return reply(res, 404, { error: "not found" });

    if (parts.length === 2 && req.method === "POST") {
      sweep();
      if (rooms.size >= ROOMS_MAX) return reply(res, 503, { error: "full" });
      const code = newCode();
      rooms.set(code, { messages: [], seq: 0, touched: Date.now(), waiters: new Set() });
      return reply(res, 200, { room: code });
    }
    const room = rooms.get((parts[2] ?? "").toUpperCase());
    if (!room || parts[3] !== "messages" || parts.length !== 4) return reply(res, 404, { error: "no such room" });
    room.touched = Date.now();

    if (req.method === "POST") {
      let body;
      try {
        body = await readBody(req);
      } catch (e) {
        return reply(res, 400, { error: e.message });
      }
      if (!validId(body.from) || (body.to !== undefined && body.to !== null && !validId(body.to)) || body.data === undefined)
        return reply(res, 400, { error: "from, to, data" });
      const message = { seq: ++room.seq, from: body.from, to: body.to ?? null, data: body.data };
      room.messages.push(message);
      if (room.messages.length > ROOM_MESSAGES) room.messages.shift();
      for (const wake of [...room.waiters]) wake();
      return reply(res, 200, { seq: message.seq });
    }
    if (req.method === "GET") {
      const id = url.searchParams.get("for") ?? "";
      const after = Number(url.searchParams.get("after") ?? "0") || 0;
      if (!validId(id)) return reply(res, 400, { error: "for" });
      let messages = pending(room, id, after);
      if (!messages.length) {
        await new Promise((resolve) => {
          const done = () => {
            clearTimeout(timer);
            room.waiters.delete(done);
            resolve();
          };
          const timer = setTimeout(done, WAIT_MS);
          room.waiters.add(done);
          req.on("close", done);
        });
        messages = pending(room, id, after);
      }
      return reply(res, 200, { messages });
    }
    return reply(res, 405, { error: "method" });
  };

  const timer = setInterval(sweep, SWEEP_MS);
  timer.unref();
  return { handle, rooms };
}

const isMain = process.argv[1] && import.meta.url === new URL(`file://${process.argv[1]}`).href;
if (isMain) {
  const opts = parseArgs(process.argv.slice(2));
  const { handle } = createCompanion({ token: opts.token });
  const listener = (req, res) => {
    handle(req, res).catch(() => {
      if (!res.headersSent) res.writeHead(500);
      res.end();
    });
  };
  const tls = opts.cert ? { cert: readFileSync(opts.cert), key: readFileSync(opts.key) } : null;
  (tls ? createTlsServer(tls, listener) : createServer(listener)).listen(opts.port, opts.host, () => {
    const scheme = tls ? "https" : "http";
    console.log(`Voland companion server on ${scheme}://${opts.host}:${opts.port}${opts.token ? " (token required)" : ""}`);
  });
}

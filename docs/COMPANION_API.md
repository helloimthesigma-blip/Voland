# Companion server API (v1)

The companion server is optional and self-hosted (DESIGN.md §20). Voland
runs no instance and ships no default address. Version 1 covers wireless
play's signalling: room codes, and the WebRTC offers, answers and ICE
candidates that players' browsers exchange through a room. Game traffic
never passes through it; it goes browser to browser.

Reference server: `companion/server.mjs` (Node's standard library only,
rooms in memory).

    node companion/server.mjs [--port 8787] [--host 127.0.0.1] [--token SECRET]

## Transport

JSON over HTTP(S). Every response carries
`Access-Control-Allow-Origin: *`,
`Cross-Origin-Resource-Policy: cross-origin` and
`Access-Control-Allow-Private-Network: true`, because Voland pages are
cross-origin isolated and may live on another origin than a LAN server.
OPTIONS preflights answer 204.

A page served over HTTPS can reach only an HTTPS server, or one on
`localhost`. For a server at a LAN address, the cert utility makes the
certificates and prints how to trust them on each device:

    node companion/cert.mjs [ADDRESS or HOSTNAME ...] [--out companion-tls]
    node companion/server.mjs --host 0.0.0.0 --cert companion-tls/server.crt --key companion-tls/server.key

With no names it uses the machine's LAN addresses. It writes `ca.crt`
(every player's device trusts it once), `server.crt` and `server.key`.
The CA's key is never written, and its name constraints admit only the
names given, so the CA can vouch for this server and nothing else. The
certificate lasts 397 days; after that, or for a new address, run it
again (with `--force`) and trust the new `ca.crt`. A TLS proxy in front
of the server works too.

With `--token`, every request needs `Authorization: Bearer SECRET`,
otherwise the answer is 401.

## Endpoints

| Request | Body | Answer |
|---|---|---|
| `POST /v1/rooms` | `{}` | `{ "room": "K7QWZP" }`: six letters from `A-Z 2-9` without 0/O and 1/I |
| `POST /v1/rooms/CODE/messages` | `{ "from": ID, "to": ID or null, "data": any JSON }` | `{ "seq": n }` |
| `GET /v1/rooms/CODE/messages?for=ID&after=SEQ` | | `{ "messages": [{ "seq", "from", "data" }] }` |

- **IDs:** strings of 1-64 characters, chosen by each browser (a random UUID).
- **Delivery:** a message reaches every other player in the room, or only the player named in `to`. It never goes back to its sender.
- **Long poll:** the GET waits up to 20 s when nothing is new, and answers at once when a message arrives.
- **Limits:** a room keeps its last 512 messages, and is forgotten after an hour without requests. The server holds at most 1,024 rooms (503 when full). A body may be at most 64 KiB.
- **Errors:** 400 for a bad body or `for`, 404 for an unknown room.

## What Voland sends

The `data` of each message is one of `src/net/wireless.ts`'s signals:

- `{kind: "hello", from}`: a player is in the room, and anyone who hears it answers with its own hello. After a link failed it is sent every 3 s until the two are connected again.
- `{kind: "bye", from}`: the player left.
- `{kind: "offer" | "answer", from, to, sdp}`: of each pair, the smaller id offers.
- `{kind: "ice", from, to, candidate}`.

What the server sees is session metadata only: IDs, and the players'
addresses inside the SDP and candidates.

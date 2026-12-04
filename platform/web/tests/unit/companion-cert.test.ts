/**
 * Unit tests for companion/cert.mjs (§20): a client trusting only the
 * made CA reaches the companion server over TLS at the certificate's
 * address; the CA's name constraints refuse a certificate it signs for
 * any other name; the certificate fits the browsers' rules (v3, serverAuth,
 * SAN, under 398 days).
 */
import assert from "node:assert/strict";
import { X509Certificate } from "node:crypto";
import { createServer } from "node:https";
import type { AddressInfo } from "node:net";
import { connect } from "node:tls";
import { test } from "node:test";

import { makeCa, makeServerCert } from "../../../../companion/cert.mjs";
import { createCompanion } from "../../../../companion/server.mjs";

const HOST = "127.0.0.1";
const MAX_DAYS = 398;
const DAY_MS = 24 * 60 * 60 * 1000;

async function listen(cert: string, key: string): Promise<{ port: number; close: () => Promise<void> }> {
  const companion = createCompanion();
  const server = createServer({ cert, key }, (req, res) => { void companion.handle(req, res); });
  await new Promise<void>((resolve) => server.listen(0, HOST, resolve));
  return {
    port: (server.address() as AddressInfo).port,
    close: async () => {
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

/** The TLS handshake's verdict for a client trusting `ca` only: "ok" or
 * the error (its message: Node codes name-constraint failures UNSPECIFIED). */
async function handshake(port: number, ca: string, checkName: boolean): Promise<string> {
  return new Promise((resolve) => {
    const socket = connect({
      host: HOST, port, ca,
      ...(checkName ? {} : { checkServerIdentity: () => undefined }),
    }, () => {
      socket.end();
      resolve("ok");
    });
    socket.on("error", (e: NodeJS.ErrnoException) => resolve(e.message));
  });
}

test("a client trusting the CA reaches the server over TLS", async () => {
  const ca = makeCa([HOST, "nas.local"]);
  const leaf = makeServerCert(ca, [HOST, "nas.local"]);
  const server = await listen(leaf.cert, leaf.key);
  try {
    assert.equal(await handshake(server.port, ca.cert, true), "ok");
    const other = makeCa([HOST]);
    assert.notEqual(await handshake(server.port, other.cert, true), "ok", "another CA is not trusted");
  } finally {
    await server.close();
  }
});

test("the CA cannot vouch for names it was not made for", async () => {
  const ca = makeCa([HOST]);
  for (const names of [["10.0.0.9"], ["example.com"], ["::1"]]) {
    const rogue = makeServerCert(ca, names);
    const server = await listen(rogue.cert, rogue.key);
    try {
      /* the address check off: only the chain and its constraints decide */
      assert.match(await handshake(server.port, ca.cert, false), /(permitted|excluded) subtree violation/, names.join());
    } finally {
      await server.close();
    }
  }
});

test("the certificates meet the browsers' rules", () => {
  const ca = makeCa(["192.168.1.20", "fe80::1"]);
  const leaf = new X509Certificate(makeServerCert(ca, ["192.168.1.20", "fe80::1"]).cert);
  const root = new X509Certificate(ca.cert);
  assert.ok(leaf.verify(root.publicKey));
  assert.ok(root.ca && !leaf.ca);
  assert.equal(leaf.checkIP("192.168.1.20"), "192.168.1.20");
  assert.equal(leaf.checkIP("192.168.1.21"), undefined);
  assert.ok(leaf.subjectAltName?.includes("IP Address:FE80:0:0:0:0:0:0:1"), leaf.subjectAltName);
  assert.deepEqual(leaf.keyUsage, ["1.3.6.1.5.5.7.3.1"]);
  const days = (Date.parse(leaf.validTo) - Date.parse(leaf.validFrom)) / DAY_MS;
  assert.ok(days < MAX_DAYS, `${days} days`);
  assert.throws(() => makeCa(["not a name!"]));
  assert.throws(() => makeCa([]));
});

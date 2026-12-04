#!/usr/bin/env node
/**
 * The companion server's one-command cert utility (DESIGN.md §20). A
 * Voland page is HTTPS, so it can reach a companion server at a raw LAN
 * address only over TLS. This makes a private CA and a certificate for
 * the server's addresses, and prints how to trust the CA on each device.
 * Node's standard library only (the certificates are DER built here and
 * signed with node:crypto).
 *
 *   node companion/cert.mjs [ADDRESS or HOSTNAME ...] [--out companion-tls] [--force]
 *
 * With no names it takes this machine's LAN addresses. Writes ca.crt
 * (each player trusts it once), server.crt and server.key (for
 * `server.mjs --cert --key`). The CA's key is never written: it signs
 * this one certificate and is gone, and the CA's name constraints admit
 * only the names given - a CA a player trusts vouches for this server
 * and nothing else.
 */
import { createHash, generateKeyPairSync, randomBytes, sign } from "node:crypto";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { isIPv4, isIPv6 } from "node:net";
import { networkInterfaces } from "node:os";
import { join } from "node:path";

/* Apple caps certificates under a user-trusted CA at 825 days and
 * publicly trusted ones at 398; stay under both. */
const VALID_DAYS = 397;
const SKEW_MS = 60 * 60 * 1000;     /* notBefore an hour back, for clocks a little behind */
const DAY_MS = 24 * 60 * 60 * 1000;
const SERIAL_BYTES = 16;
const DEFAULT_OUT = "companion-tls";
const CA_NAME = "Voland companion CA";
const SERVER_NAME = "Voland companion server";
const HOSTNAME = /^(?=.{1,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)*$/i;
const UTC_TIME_LAST_YEAR = 2049;    /* RFC 5280: UTCTime through 2049, GeneralizedTime after */

const OID = {
  commonName: "2.5.4.3",
  ecPublicKey: "1.2.840.10045.2.1",
  ecdsaWithSha256: "1.2.840.10045.4.3.2",
  subjectKeyIdentifier: "2.5.29.14",
  keyUsage: "2.5.29.15",
  subjectAltName: "2.5.29.17",
  basicConstraints: "2.5.29.19",
  nameConstraints: "2.5.29.30",
  authorityKeyIdentifier: "2.5.29.35",
  extKeyUsage: "2.5.29.37",
  serverAuth: "1.3.6.1.5.5.7.3.1",
};

/* DER (X.690): tag, length, contents. */
const TAG = {
  boolean: 0x01, integer: 0x02, bitString: 0x03, octetString: 0x04, oid: 0x06,
  utf8String: 0x0c, utcTime: 0x17, generalizedTime: 0x18, sequence: 0x30, set: 0x31,
  context: 0x80, constructed: 0x20,
};
const GENERAL_NAME = { dNSName: 2, iPAddress: 7 };
const KEY_USAGE = { digitalSignature: 0x80, keyCertSign: 0x04, cRLSign: 0x02 };

function derLength(n) {
  if (n < 0x80) return Buffer.from([n]);
  const bytes = [];
  for (let v = n; v > 0; v = Math.floor(v / 256)) bytes.unshift(v & 0xff);
  return Buffer.from([0x80 | bytes.length, ...bytes]);
}
const tlv = (tag, ...parts) => {
  const body = Buffer.concat(parts);
  return Buffer.concat([Buffer.from([tag]), derLength(body.length), body]);
};
const sequence = (...parts) => tlv(TAG.sequence, ...parts);
const set = (...parts) => tlv(TAG.set, ...parts);
const octets = (...parts) => tlv(TAG.octetString, ...parts);
const explicit = (n, ...parts) => tlv(TAG.context | TAG.constructed | n, ...parts);
const implicit = (n, bytes) => tlv(TAG.context | n, bytes);
const TRUE = tlv(TAG.boolean, Buffer.from([0xff]));

function integer(bytes) {
  let i = 0;
  while (i < bytes.length - 1 && bytes[i] === 0 && !(bytes[i + 1] & 0x80)) i++;
  const body = bytes.subarray(i);
  return tlv(TAG.integer, body[0] & 0x80 ? Buffer.concat([Buffer.from([0]), body]) : body);
}

function oid(dotted) {
  const [a, b, ...rest] = dotted.split(".").map(Number);
  const out = [40 * a + b];
  for (const arc of rest) {
    const groups = [arc & 0x7f];
    for (let v = Math.floor(arc / 128); v > 0; v = Math.floor(v / 128)) groups.unshift(0x80 | (v & 0x7f));
    out.push(...groups);
  }
  return tlv(TAG.oid, Buffer.from(out));
}

/* A BIT STRING of whole bytes, or of named bits (unused trailing zeros dropped). */
const bits = (bytes) => tlv(TAG.bitString, Buffer.from([0]), bytes);
function namedBits(byte) {
  let unused = 0;
  while (unused < 7 && !(byte & (1 << unused))) unused++;
  return tlv(TAG.bitString, Buffer.from([unused, byte]));
}

function time(date) {
  const iso = date.toISOString().replace(/[-:T]/g, "").slice(0, 14) + "Z"; /* YYYYMMDDHHMMSSZ */
  return date.getUTCFullYear() <= UTC_TIME_LAST_YEAR
    ? tlv(TAG.utcTime, Buffer.from(iso.slice(2), "ascii"))
    : tlv(TAG.generalizedTime, Buffer.from(iso, "ascii"));
}

const name = (cn) => sequence(set(sequence(oid(OID.commonName), tlv(TAG.utf8String, Buffer.from(cn, "utf8")))));

function extension(id, critical, value) {
  return critical ? sequence(oid(id), TRUE, octets(value)) : sequence(oid(id), octets(value));
}

function ipBytes(address) {
  if (isIPv4(address)) return Buffer.from(address.split(".").map(Number));
  const [head, tail] = address.split("::");
  const groups = (part) => (part ? part.split(":") : []);
  const fill = tail === undefined ? [] : Array(8 - groups(head).length - groups(tail ?? "").length).fill("0");
  const all = [...groups(head), ...fill, ...groups(tail ?? "")];
  return Buffer.from(all.flatMap((g) => { const v = parseInt(g, 16); return [v >> 8, v & 0xff]; }));
}

/** Names split into IP addresses and DNS names; throws on anything else. */
function sortNames(names) {
  const ips = [], hosts = [];
  for (const n of names) {
    if (isIPv4(n) || (isIPv6(n) && !n.includes("."))) ips.push(n);
    else if (HOSTNAME.test(n)) hosts.push(n.toLowerCase());
    else throw new Error(`not an IP address or a host name: ${n}`);
  }
  if (!ips.length && !hosts.length) throw new Error("no names for the certificate");
  return { ips, hosts };
}

function generalNames({ ips, hosts }) {
  return [...hosts.map((h) => implicit(GENERAL_NAME.dNSName, Buffer.from(h, "ascii"))),
          ...ips.map((ip) => implicit(GENERAL_NAME.iPAddress, ipBytes(ip)))];
}

/* The CA may vouch for exactly these names: each IP with an all-ones
 * mask, each host name (and names under it); a kind with none listed is
 * excluded whole (an empty DNS name and the zero-length masks match all). */
function nameConstraints({ ips, hosts }) {
  const subtree = (generalName) => sequence(generalName);
  const ipSubtree = (ip) => {
    const bytes = ipBytes(ip);
    return subtree(implicit(GENERAL_NAME.iPAddress, Buffer.concat([bytes, Buffer.alloc(bytes.length, 0xff)])));
  };
  const permitted = [...hosts.map((h) => subtree(implicit(GENERAL_NAME.dNSName, Buffer.from(h, "ascii")))),
                     ...ips.map(ipSubtree)];
  const excluded = [];
  if (!hosts.length) excluded.push(subtree(implicit(GENERAL_NAME.dNSName, Buffer.alloc(0))));
  if (!ips.length) {
    excluded.push(subtree(implicit(GENERAL_NAME.iPAddress, Buffer.alloc(8))),
                  subtree(implicit(GENERAL_NAME.iPAddress, Buffer.alloc(32))));
  }
  return sequence(explicit(0, ...permitted), ...(excluded.length ? [explicit(1, ...excluded)] : []));
}

/* RFC 5280 4.2.1.2 method 1: SHA-1 of the public key's bits. */
function keyId(publicKey) {
  const { x, y } = publicKey.export({ format: "jwk" });
  const point = Buffer.concat([Buffer.from([0x04]), Buffer.from(x, "base64url"), Buffer.from(y, "base64url")]);
  return createHash("sha1").update(point).digest();
}

function certificate({ subject, issuer, publicKey, signingKey, issuerKeyId, extensions, now }) {
  const signatureAlgorithm = sequence(oid(OID.ecdsaWithSha256));
  const tbs = sequence(
    explicit(0, integer(Buffer.from([2]))), /* v3 */
    integer(Buffer.concat([Buffer.from([0x40]), randomBytes(SERIAL_BYTES - 1)])),
    signatureAlgorithm,
    name(issuer),
    sequence(time(new Date(now.getTime() - SKEW_MS)), time(new Date(now.getTime() + VALID_DAYS * DAY_MS))),
    name(subject),
    publicKey.export({ type: "spki", format: "der" }),
    explicit(3, sequence(
      ...extensions,
      extension(OID.subjectKeyIdentifier, false, octets(keyId(publicKey))),
      extension(OID.authorityKeyIdentifier, false, sequence(implicit(0, issuerKeyId))),
    )),
  );
  return sequence(tbs, signatureAlgorithm, bits(sign("sha256", tbs, signingKey)));
}

const pem = (label, der) =>
  `-----BEGIN ${label}-----\n${der.toString("base64").replace(/.{64}/g, "$&\n").replace(/\n$/, "")}\n-----END ${label}-----\n`;

const newKey = () => generateKeyPairSync("ec", { namedCurve: "prime256v1" });

/** A CA constrained to `names`: { cert (PEM), key (a KeyObject; keep it in memory only) }. */
export function makeCa(names, now = new Date()) {
  const sorted = sortNames(names);
  const { publicKey, privateKey } = newKey();
  const id = keyId(publicKey);
  const der = certificate({
    subject: CA_NAME, issuer: CA_NAME, publicKey, signingKey: privateKey, issuerKeyId: id, now,
    extensions: [
      extension(OID.basicConstraints, true, sequence(TRUE, integer(Buffer.from([0])))), /* CA, no CAs under it */
      extension(OID.keyUsage, true, namedBits(KEY_USAGE.keyCertSign | KEY_USAGE.cRLSign)),
      extension(OID.nameConstraints, true, nameConstraints(sorted)),
    ],
  });
  return { cert: pem("CERTIFICATE", der), key: privateKey, keyId: id };
}

/** A TLS server certificate for `names` from `ca`: { cert, key } (both PEM). */
export function makeServerCert(ca, names, now = new Date()) {
  const { publicKey, privateKey } = newKey();
  const der = certificate({
    subject: SERVER_NAME, issuer: CA_NAME, publicKey, signingKey: ca.key, issuerKeyId: ca.keyId, now,
    extensions: [
      extension(OID.basicConstraints, true, sequence()),
      extension(OID.keyUsage, true, namedBits(KEY_USAGE.digitalSignature)),
      extension(OID.extKeyUsage, false, sequence(oid(OID.serverAuth))),
      extension(OID.subjectAltName, false, sequence(...generalNames(sortNames(names)))),
    ],
  });
  return { cert: pem("CERTIFICATE", der), key: privateKey.export({ type: "pkcs8", format: "pem" }) };
}

function lanAddresses() {
  return Object.values(networkInterfaces()).flat()
    .filter((i) => i && !i.internal && i.family === "IPv4").map((i) => i.address);
}

function trustSteps(dir) {
  const ca = join(dir, "ca.crt");
  return `
Trust ${ca} once on every device that opens Voland (it vouches for this
server's names only, and its key is already gone):

  macOS (Chrome, Edge, Safari):
    sudo security add-trusted-cert -d -r trustRoot -k /Library/Keychains/System.keychain ${ca}
  Windows (Chrome, Edge), in an administrator prompt:
    certutil -addstore -f Root ${ca}
  Linux (Chrome, Chromium; certutil is in libnss3-tools / nss-tools):
    certutil -d sql:$HOME/.pki/nssdb -A -t "C,," -n "${CA_NAME}" -i ${ca}
  Android (Chrome): copy ca.crt to the phone, then Settings > Security >
    Encryption & credentials > Install a certificate > CA certificate.
  Firefox (any system): Settings > Privacy & Security > Certificates >
    View Certificates > Authorities > Import, tick "identify websites".

Then restart the browser, and start the server with:
  node companion/server.mjs --host 0.0.0.0 --cert ${join(dir, "server.crt")} --key ${join(dir, "server.key")}
`;
}

function parseArgs(argv) {
  const opts = { names: [], out: DEFAULT_OUT, force: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--out") opts.out = argv[++i];
    else if (a === "--force") opts.force = true;
    else if (a.startsWith("--")) throw new Error(`unknown argument ${a}`);
    else opts.names.push(a);
  }
  return opts;
}

const isMain = process.argv[1] && import.meta.url === new URL(`file://${process.argv[1]}`).href;
if (isMain) {
  try {
    const opts = parseArgs(process.argv.slice(2));
    const names = opts.names.length ? opts.names : lanAddresses();
    if (!opts.force && existsSync(join(opts.out, "server.key"))) {
      throw new Error(`${join(opts.out, "server.key")} exists; --force replaces it (then trust the new ca.crt)`);
    }
    const ca = makeCa(names);
    const server = makeServerCert(ca, names);
    mkdirSync(opts.out, { recursive: true });
    writeFileSync(join(opts.out, "ca.crt"), ca.cert);
    writeFileSync(join(opts.out, "server.crt"), server.cert);
    writeFileSync(join(opts.out, "server.key"), server.key, { mode: 0o600 });
    console.log(`Certificates for ${names.join(", ")} in ${opts.out}/ (valid ${VALID_DAYS} days).`);
    console.log(trustSteps(opts.out));
  } catch (e) {
    console.error(`cert: ${e instanceof Error ? e.message : e}`);
    process.exitCode = 1;
  }
}

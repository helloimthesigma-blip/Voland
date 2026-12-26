/**
 * The service worker's cache strategy (sw.ts): what the network sent is
 * what the page gets, whether or not a copy could be kept; the copy
 * serves only when the network fails. Runs the real sw.ts on stand-in
 * worker globals.
 */
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

const ORIGIN = "https://voland.test";

type FetchHandler = (event: { readonly request: Request; readonly respondWith: (response: Promise<Response>) => void }) => void;

const copies = new Map<string, Response>();
let storageFull = false;
let network: () => Promise<Response> = () => Promise.reject(new TypeError("offline"));

const cache = {
  async put(key: Request, response: Response): Promise<void> {
    const body = await response.arrayBuffer(); /* a broken download fails the write, as in browsers */
    if (storageFull) throw new DOMException("Quota exceeded.", "QuotaExceededError");
    copies.set(key.url, new Response(body));
  },
  match: (key: Request): Promise<Response | undefined> => Promise.resolve(copies.get(key.url)?.clone()),
  delete: (key: Request): Promise<boolean> => Promise.resolve(copies.delete(key.url)),
};

const handlers = new Map<string, FetchHandler>();
Object.assign(globalThis, {
  registration: { scope: `${ORIGIN}/` },
  caches: { open: () => Promise.resolve(cache) },
  addEventListener: (type: string, handler: FetchHandler) => { handlers.set(type, handler); },
  fetch: () => network(),
});
Object.defineProperty(globalThis, "location", { configurable: true, value: new URL(ORIGIN) });
await import("../../sw.ts");

async function ask(path: string): Promise<string> {
  let answer: Promise<Response> | null = null;
  handlers.get("fetch")?.({ request: new Request(ORIGIN + path), respondWith: (response) => { answer = response; } });
  assert.ok(answer);
  const response: Response = await answer;
  assert.equal(response.headers.get("Cross-Origin-Opener-Policy"), "same-origin");
  return response.text();
}

beforeEach(() => {
  copies.clear();
  storageFull = false;
});

test("the network's answer is kept and serves offline", async () => {
  network = () => Promise.resolve(new Response("new"));
  assert.equal(await ask("/assets/main-1.js"), "new");
  network = () => Promise.reject(new TypeError("offline"));
  assert.equal(await ask("/assets/main-1.js"), "new");
});

test("full storage: the page still gets the new file, and no older copy stays", async () => {
  copies.set(`${ORIGIN}/core/switch_core.js`, new Response("old"));
  storageFull = true;
  network = () => Promise.resolve(new Response("new"));
  assert.equal(await ask("/core/switch_core.js"), "new");
  assert.equal(copies.size, 0);
});

test("a download that breaks off still takes the kept copy", async () => {
  copies.set(`${ORIGIN}/core/switch_core.js`, new Response("old"));
  network = () => Promise.resolve(new Response(new ReadableStream({
    start: (controller) => { controller.error(new TypeError("connection lost")); },
  })));
  assert.equal(await ask("/core/switch_core.js"), "old");
  assert.equal(copies.size, 1);
});

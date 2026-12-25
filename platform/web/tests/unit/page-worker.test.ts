import assert from "node:assert/strict";
import { test } from "node:test";
import { startPageWorker } from "../../src/page-workers.ts";
import { pageWorkerClass, type SpawnWorkerRequest, type WorkerFailure } from "../../workers/page-worker.ts";

/** A worker that answers each message with what it got, or fails on "fail". */
class EchoWorker {
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: ((event: WorkerFailure) => void) | null = null;
  terminated = false;
  readonly got: unknown[] = [];
  postMessage(data: unknown): void {
    this.got.push(data);
    if (data === "fail") this.onerror?.({ message: "boom", filename: "w.wasm", lineno: 1, colno: 77 });
    else this.onmessage?.({ data: { echo: data } });
  }
  terminate(): void { this.terminated = true; }
}

interface Linked { readonly failures: readonly WorkerFailure[]; readonly request: SpawnWorkerRequest | undefined; readonly worker: EchoWorker; readonly options: WorkerOptions | undefined }

function link(): { readonly make: ReturnType<typeof pageWorkerClass>; readonly state: () => Linked } {
  const worker = new EchoWorker();
  const failures: WorkerFailure[] = [];
  let request: SpawnWorkerRequest | undefined;
  let options: WorkerOptions | undefined;
  const make = pageWorkerClass((message) => {
    request = message;
    startPageWorker(message, (_url, given) => { options = given; return worker as unknown as Worker; });
  }, (failure) => failures.push(failure));
  return { make, state: () => ({ failures, request, worker, options }) };
}

test("a worker the core starts is started by the page, as a module with its name", () => {
  const { make, state } = link();
  const worker = new make(new URL("http://localhost/core/switch_core.js"), { type: "module", name: "em-pthread" });
  assert.equal(state().request?.url, "http://localhost/core/switch_core.js");
  assert.deepEqual(state().options, { type: "module", name: "em-pthread" });
  worker.terminate();
});

test("messages pass both ways in order, those sent at once too", async () => {
  const { make, state } = link();
  const worker = new make("w.js");
  const shared = new SharedArrayBuffer(8);
  const answers = new Promise<unknown[]>((resolve) => {
    const seen: unknown[] = [];
    worker.onmessage = (event) => { seen.push(event.data); if (seen.length === 3) resolve(seen); };
  });
  worker.postMessage({ cmd: 1, shared });
  worker.postMessage(2);
  worker.postMessage(3);
  const seen = await answers;
  assert.deepEqual(seen.slice(1), [{ echo: 2 }, { echo: 3 }]);
  const first = state().worker.got[0] as { cmd: number; shared: SharedArrayBuffer };
  new Int32Array(shared)[0] = 41; /* the same memory, not a copy */
  assert.equal(new Int32Array(first.shared)[0], 41);
  worker.terminate();
});

test("an error in the worker is told, reaches onerror, and terminate ends it", async () => {
  const { make, state } = link();
  const worker = new make("w.js");
  const failed = new Promise<unknown>((resolve) => { worker.onerror = resolve; });
  worker.postMessage("fail");
  const boom = { message: "boom", filename: "w.wasm", lineno: 1, colno: 77 };
  assert.deepEqual(await failed, boom);
  assert.deepEqual(state().failures, [boom]);
  worker.terminate();
  for (let i = 0; i < 50 && !state().worker.terminated; i++) await new Promise((resolve) => setTimeout(resolve, 2));
  assert.equal(state().worker.terminated, true);
});

/**
 * page-worker.ts - the core's threads are started by the page.
 *
 * The browser gives a worker's thread its higher, "user-interactive"
 * priority once the worker asks for an animation frame (Chromium: 47
 * instead of 37 on macOS), and then the system keeps it on the fast cores.
 * Only workers the page itself started may ask: in a worker's worker
 * requestAnimationFrame throws NotSupportedError. The core runs in the CPU
 * worker, so Emscripten's pthreads would be such nested workers.
 *
 * While the CPU worker loads the core, `Worker` is this stand-in: it asks
 * the page for the worker (src/page-workers.ts) and passes messages through
 * a port. Those are Emscripten's own thread start/exit messages, lifecycle
 * only (§6); nothing a frame needs goes this way.
 */

/** CPU worker -> page: start this worker, and link it to `port`. */
export interface SpawnWorkerRequest {
  readonly type: "spawn-worker";
  readonly url: string;
  readonly name: string;
  readonly port: MessagePort;
}

/** Through the port, to the worker. */
export type ToPageWorker =
  | { readonly kind: "message"; readonly data: unknown }
  | { readonly kind: "terminate" };

/** What an uncaught exception in the worker leaves. In a wasm file `colno`
 * is the byte the thread stopped at. */
export interface WorkerFailure {
  readonly message: string;
  readonly filename: string;
  readonly lineno: number;
  readonly colno: number;
}

/** Through the port, from the worker. */
export type FromPageWorker =
  | { readonly kind: "message"; readonly data: unknown }
  | ({ readonly kind: "error" } & WorkerFailure);

/** The part of Worker that Emscripten's pthreads use. */
export interface WorkerLike {
  onmessage: ((event: { readonly data: unknown }) => void) | null;
  onerror: ((event: WorkerFailure) => void) | null;
  postMessage(data: unknown, transfer?: readonly Transferable[]): void;
  terminate(): void;
}

export type WorkerLikeConstructor = new (url: string | URL, options?: WorkerOptions) => WorkerLike;

/** A Worker class whose workers the page starts; `request` posts to the
 * page. `failed` hears of a worker's uncaught exception before Emscripten
 * does, whose own report ends as an "[object Object]" in the page's log. */
export function pageWorkerClass(
  request: (message: SpawnWorkerRequest, transfer: Transferable[]) => void,
  failed: (failure: WorkerFailure) => void,
): WorkerLikeConstructor {
  return class PageWorker implements WorkerLike {
    onmessage: WorkerLike["onmessage"] = null;
    onerror: WorkerLike["onerror"] = null;
    readonly #port: MessagePort;

    constructor(url: string | URL, options?: WorkerOptions) {
      const { port1, port2 } = new MessageChannel();
      this.#port = port1;
      port1.onmessage = (event: MessageEvent<FromPageWorker>) => {
        const message = event.data;
        if (message.kind === "message") {
          this.onmessage?.({ data: message.data });
          return;
        }
        const { message: text, filename, lineno, colno } = message;
        const failure: WorkerFailure = { message: text, filename, lineno, colno };
        failed(failure);
        this.onerror?.(failure);
      };
      request({ type: "spawn-worker", url: String(url), name: options?.name ?? "", port: port2 }, [port2]);
    }

    postMessage(data: unknown, transfer: readonly Transferable[] = []): void {
      this.#port.postMessage({ kind: "message", data } satisfies ToPageWorker, [...transfer]);
    }

    terminate(): void {
      this.#port.postMessage({ kind: "terminate" } satisfies ToPageWorker);
      this.#port.close();
    }
  };
}

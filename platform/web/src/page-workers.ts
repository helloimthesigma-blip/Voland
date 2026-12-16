/**
 * page-workers.ts - starts the core's threads for the CPU worker (why:
 * workers/page-worker.ts) and passes their lifecycle messages on.
 */
import type { FromPageWorker, SpawnWorkerRequest, ToPageWorker } from "../workers/page-worker.ts";

/** Starts the worker `request` names and links it to the request's port. */
export function startPageWorker(
  request: SpawnWorkerRequest,
  create: (url: string, options: WorkerOptions) => Worker = (url, options) => new Worker(url, options),
): void {
  const { port } = request;
  const worker = create(request.url, { type: "module", name: request.name });
  worker.onmessage = (event: MessageEvent<unknown>) =>
    port.postMessage({ kind: "message", data: event.data } satisfies FromPageWorker);
  worker.onerror = (event: ErrorEvent) =>
    port.postMessage({ kind: "error", message: event.message, filename: event.filename, lineno: event.lineno } satisfies FromPageWorker);
  port.onmessage = (event: MessageEvent<ToPageWorker>) => {
    if (event.data.kind === "message") {
      worker.postMessage(event.data.data);
      return;
    }
    worker.terminate();
    port.close();
  };
}

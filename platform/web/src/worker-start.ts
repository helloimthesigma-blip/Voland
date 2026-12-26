/**
 * How long boot waits for its two workers (docs/DESIGN.md §16). The CPU
 * worker downloads the core and restores the saves first, which a slow
 * connection or disk can stretch without limit: input, sound and wireless
 * all need the layout it reports, so only its answer (ready or failed)
 * ends that wait. The GPU worker starts with the layout and may never
 * answer (a hung driver): after `limitMs` the page goes on without it.
 */
export interface WorkerStart {
  readonly cpu: Promise<void>; /* settled once ready or failed */
  readonly gpu: Promise<void>;
  readonly limitMs: number;
  readonly onCpuSlow: () => void;   /* once, when the CPU worker takes longer than limitMs */
  readonly onGpuSilent: () => void; /* the wait for the GPU worker was given up */
}

export async function workersStarted(start: WorkerStart): Promise<void> {
  const slow = setTimeout(start.onCpuSlow, start.limitMs);
  await start.cpu;
  clearTimeout(slow);
  await new Promise<void>((resolve) => {
    const silent = setTimeout(() => {
      start.onGpuSilent();
      resolve();
    }, start.limitMs);
    void start.gpu.then(() => {
      clearTimeout(silent);
      resolve();
    });
  });
}

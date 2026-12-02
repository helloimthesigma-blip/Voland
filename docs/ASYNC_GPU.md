# Asynchronous GPU

GPU command processing on its own host thread, beside the guest
(`core/gpu/gpu_thread.{h,c}`). The browser turns it on by default
(`?gpuasync=0` turns it off). Natively it is off, which keeps runs
deterministic for tests; `voland-cli --gpu-async` or
`emulator_set_gpu_async` turns it on.

## Why

On the Switch, a GPFIFO submission returns as soon as its entries are
queued. The GPU runs them later and signals syncpoints as it finishes.
Voland ran every submission synchronously, inside the submitting guest
thread's ioctl. That covered the 3D engine, compute, texture decoding and
streaming draws to the GPU worker.

In a Super Smash Bros. Ultimate fight (serial scheduler, pacing off),
that was 38.6% of the CPU worker's time. Every guest thread waited for
it: the guest's threads hand work to each other, so on three host cores
each core was busy only about 40% of the time.

## Model

- **The queue.** Work for the renderer goes through `gpu_thread_call(fn,
  payload)`. Asynchronously, the payload is copied into an 8 MiB FIFO and
  the call returns. The GPU thread runs the calls one at a time, in
  order. Synchronously (natively, by default), the call runs at once on the
  caller, exactly as before, so runs stay deterministic and frame hashes
  and save-state checks hold.
- **What is queued:**
  - GPFIFO submissions (`nvdrv.c` `run_gpfifo` → `gpfifo_run`);
  - display presents (`vi.c` `composite` → `composite_run`), which come
    after the submissions that drew the frame, as the display engine
    reads a finished buffer;
  - frame ends (`frame_end_run`), which carry the frame-skip decision
    for the next frame. vi makes the decision at queue time, so it
    applies to the right frame's draws.
- **What waits instead.** The ioctls that change what command processing
  reads hold `gpu_thread_lock`, so the GPU thread is between calls while
  they run. These are nvmap handles, GPU mappings, and the multimedia
  engines' writes into the renderer's textures. The GPU thread holds the
  lock for each call.

## Syncpoints

A submission promises increments when it is queued; it does not wait to
be processed.

- **Promised increments.** Flag `0x100` (increment value) promises
  `fence.value` increments. `FENCE_GET` (`0x2`) promises the one the
  driver appends. `max` advances by that count at once, in submission
  order. The fence `{id, max}` is returned.
- **Reaching the fence.** On the GPU thread, a promised in-stream
  increment advances only `min`, and never past the submission's own
  fence. That keeps a later submission's fence from being reached early.
  When the submission ends, `min` is raised to the fence whatever the
  commands did, so a missed increment cannot hang the guest.
  Unpromised increments promise and reach at once, as before.
- **Atomics.** `min` and `max` are atomics (`syncpoint.c`). The guest's
  threads read and promise while the GPU thread completes.
- **What SSBU does.** Each submit carries flags `0x104` and one promised
  increment, and its command stream makes exactly one in-stream
  increment of the channel syncpoint (28,000 of 28,000 in a fight).
- **Waking the guest.** Waiters use `EVENT_WAIT_ASYNC` and a kernel event
  (about 5,000 per run in SSBU; the blocking waits are unused). The
  events are signalled from `nvdrv_poll_completions` at slice cadence,
  the path the GPU worker's completion ring already used.

## Idle

When no guest thread can run while the GPU thread still has work, the
guest is waiting for it: a fence, or a present before the next vsync.
`wait_for_gpu` (`emulator.c`) waits in host time for the GPU thread to
make progress, polling the devices after each wait. It does not let
virtual time jump past the work. Synchronously, the GPU's work took no
virtual time either.

## Captured commands

A submission's GPFIFO entries name command words in guest memory. The
GPU thread used to read those words when it ran the submission, but the
guest reuses command memory as soon as it believes the GPU has fetched
it, often before the GPU thread gets there. MK8DX's frames then decoded
overwritten words. Hashing each submission's words at submit and again at
run time found changes within the first few submissions. The results were
whole frames lost, semaphore releases that never came (NVN's polls
spinning forever: the hangs at loading and race start), stray
"untranslated draws", and a black race view.

So in asynchronous mode `run_gpfifo` copies every entry's words into the
call's payload (`gpu_channel_capture`), and the GPU thread decodes the copy
(`gpu_channel_submit_words`). A call carries up to `GPU_THREAD_MAX_PAYLOAD`
(1 MB). A larger submission drains the queue and runs in place, in order.
Data the commands point at (vertices, constants, textures) is still read
when the commands run; the guest fences those itself.

## Latency bound

"Idle" covers a guest that waits by blocking. A guest that *spins* keeps
running, so virtual time runs ahead of a GPU thread that is behind, and
the guest's timeouts expire long before a real GPU would have finished.
MK8DX's presentation thread polls a 3D report semaphore with a 100 ms
(virtual) timeout while it holds a mutex. Its timeout path then deadlocks
with the main thread, which needs that mutex to submit the work that
releases the semaphore. This happened at every race start with a lagging
GPU thread, even with VI presents synchronous or the queue limited to
zero submissions; only the two together avoided it.

So every queued submission records its virtual time and the GPU thread's
call count after it (`note_submission`, `nvdrv.c`). Each slice,
`nvdrv_bound_gpu_latency` waits in host time for the oldest submission
still queued once it is `EMULATOR_GPU_LATENCY_FRAMES` 60 Hz frames old
(`emulator.c`; `VOLAND_GPU_LATENCY_FRAMES=N` tunes it). The overlap that
stays is where the async speedup comes from: at one frame an SSBU fight
still ran at 18.5 fps (18.2 before), and an MK8DX race in the browser at
12.7 fps against 9.2 synchronous. One frame serialized Super Mario
Odyssey, so the bound was three frames from 4783d5a, and five since
2026-12-02.

The wait runs in `update_devices`, under the kernel lock, so every guest
core stops until the GPU thread catches up. Tears of the Kingdom's Gerudo
Town reaches the bound ~4 times a second (perf.mjs "latency stalls").
Five frames there gave 11.6-12.2 -> 12.9-13.1 fps, 3 of 3 pairs
(2026-11-29). A wider bound eats into the margin under MK8DX's 100 ms
timeout above: three frames leave 50 ms, five only ~17 ms. It was not changed until race starts with a lagging GPU thread (fresh
profiles) were shown safe. On the Mac mini (2026-11-30), five cold race starts at five
frames (`?shadersalt`, 575 shader modules built in the first) ran at
56.9-59.9 fps with no latency stall at all. The GPU thread was 31-35% busy
and never three frames behind; pipeline builds wait in the GPU worker,
not on it. A slower host is where the margin would matter.

The M1, the slower host, was checked on 2026-12-02. Three cold MK8DX race
starts at five frames (`?shadersalt`, pipelines building during the
start) raced at 22.6, 33.6 and 37.8 fps with no latency stall. Tears of
the Kingdom at Gerudo Town gained in all five pairs (5.9 to 7.4 fps on
average):
- three frames: 6.68/7.39, 4.63/5.23, 4.83/3.60, 6.01/6.58, 7.07/6.88
  fps, the second and third pairs at 90-95% game speed;
- five frames: 7.71/7.90, 7.16/8.15, 6.64/6.38, 6.95/7.42, 7.57/7.77 fps,
  all at 99% or more.

Five frames is now the default.

## Host-side flow control

Waiting for room in the queue, or for it to drain, is the same kind of
wait as waiting for room in the GPU stream ring (`gpu_stream.h`). No
guest thread is marked waiting, and the queue holds several frames of
work. The queue drains at every point that needs a quiet renderer:

- mode changes (GPU mode, host cores, frame skip off);
- save states;
- program unload;
- the CLI's final counters.

## Threads on the web

The thread comes from the fixed pthread pool (DESIGN.md §24): one pixel
worker gives up its place, as each guest core does.

## Limits

- **Free-running parallel mode.** `wait_for_gpu` runs between slices
  (serial, or parallel slice mode, where every core is parked). Free-running
  cores take their own idle steps and do not wait for the GPU thread.
- **Timing.** The guest sees GPU work take host time. Fences can be
  unreached when the guest first checks them, which never happened
  synchronously. Run-to-run results differ, so the asynchronous mode is
  not used for frame-hash tests.

# Parallel guest threads

Status: opt-in scheduler mode, the default in the web build (three cores
where the machine has room).
This document is the design; see "Measuring" for how to measure it.

## Why

Every guest thread used to run as a green thread on one host thread
(DESIGN.md §7). Silksong keeps two guest threads busy, the main thread
(53% of cycles to the title) and thread 32 (36%). Running them on two
host threads at once is worth up to about 1.8×, and the gain multiplies
with the JIT.

## Shape: a driver and N cores

`emulator_set_host_cores(emu, n)`:

- `n = 0`, the default for the CLI and tests, keeps the serial scheduler
  exactly as it was.
- `n >= 1` starts `n` **core threads**. The calling thread becomes the
  **driver**: the CPU worker on the web, the CLI's main thread natively.

Each `emulator_run_slice` is one **slice**:

1. The driver takes the kernel lock and runs the device updates (`vi`,
   `hid`, audio, `nvdrv_poll_completions`), as in serial mode.
2. The driver runs the serial scheduler's preamble: exited/crashed
   checks, `expire_timeouts`, and whether anything is runnable. If nothing
   is, `scheduler_idle` jumps time exactly as in serial mode and the slice
   ends without waking any core.
3. Otherwise the driver opens the slice (a generation counter plus a
   condvar broadcast) and waits.
4. Each core loops, under the lock:
   1. Pick the best runnable thread that is not `on_core`.
   2. Mark it, release the lock, and call `backend->run(state, budget)`
      unlocked.
   3. Retake the lock and account the run (`scheduler_finish_run`).

   A core keeps picking only while **another core is still running** and
   its own cycles in this slice are below the budget. With nothing to
   pick it waits on the condvar for a run to end or a thread to wake.
5. The slice ends when every core has stopped. The driver returns.

Guest code runs only inside `emulator_run_slice`. Between slices, every
API (loading, snapshots, input, frame dumps, `emulator_step`) sees a
quiescent machine, just as in serial mode.

### One core equals serial

With one core there is never "another core still running", so the core
makes exactly one run per slice: the serial scheduler's pick, budget,
CNTVCT and time accounting. `tests/parallel_test.c` checks this on every
guest program at five budgets (slices, SVCs, virtual time and output
identical). Silksong to 900k slices gives the same virtual time, SVC count
and thread table (see the status file).

From two cores on, the run is no longer deterministic.

### Why the driver does not run guest code itself

On the web, two host hooks only work on the CPU worker's own thread:

- reading the game file (`FileReaderSync` over the `File`);
- guest debug output (`Module.volandGuestOutput`).

A core inside an SVC that needs one calls `parallel_on_driver(fn, ctx)`.
The request goes through a small channel (its own mutex and condvar, so it
never needs the kernel lock, which the requesting core holds). The driver
serves it while it waits for the slice. A driver busy running guest code
could not serve it promptly.

Natively the hooks are thread-safe, and the channel is exercised only by
the test.

## The kernel lock

One mutex guards the scheduler and all of HLE:

- **Cores** hold it to pick and to account runs.
- **Every SVC** runs under it: `hle_on_svc` brackets the dispatch with
  `scheduler_kernel_enter` / `scheduler_kernel_exit`, which are no-ops in
  serial mode.
- **`enter`** points `sched->current` at the calling core's thread, so
  `scheduler_current()` keeps meaning "the thread making this SVC" for
  all of HLE unchanged.
- **`exit`** broadcasts to the cores, because the SVC may have woken
  threads.

This covers the GPU producer (raster3d is reached through nvdrv ioctls),
IPC and services, and the vmm mapping SVCs. Device updates run in the
driver before the slice opens, when no core is running.

### Threads leaving a core

- **`on_core`.** `Sched_Thread.on_core` marks a thread inside `run()` on
  some core. `scheduler_pick` skips it.
  - A thread that blocks in an SVC is WAITING while its core finishes
    `run()`.
  - Another core may wake it meanwhile (the wake writes X0/X1 of a
    register file no one is writing), but cannot pick it until it is off
    its core.
  - Backends must not write guest registers after the SVC handler
    returns. The interpreter doesn't.
- **Reclaiming exited threads** (`reclaim_threads` in `svc_thread.c`)
  skips `on_core` threads: an exited thread's CPU state may still be
  leaving `run()`.
- **SetThreadActivity(Paused)** on a thread running on another core
  blocks the caller (`WAIT_OFF_CORE`) until that thread leaves its core,
  as Horizon does.
  - Silksong's GC pauses threads this way and then reads them with
    GetThreadContext3 (64 and 14 calls to the title). Without the wait it
    would read a register file that is still changing.
  - The paused thread finishes at most its current run (one budget).
  - In serial mode a thread making an SVC is never `on_core` elsewhere,
    so this never blocks there.

### GPU work

A GPFIFO submission (nvdrv SUBMIT_GPFIFO / KICKOFF_PB) runs the GPU command
processor: draw recording, vertex fetch and compute programs on the CPU. In
an SSBU match that is most of a frame, and under the kernel lock it kept
the other cores waiting 45–73% of the time. So it runs outside it.

- **The GPU lock** (`scheduler_gpu_lock`/`unlock`, `Parallel.gpu`)
  serialises everything that reads or changes what command processing
  uses: the command processor and renderer, nvmap handles, GPU mappings
  (nvmap and address-space ioctls), the multimedia engines (they write
  into the renderer's textures), and VI's composite and frame end.
- **Order:** the GPU lock is only ever taken with the kernel lock held,
  never the other way round. `scheduler_gpu_begin` takes the GPU lock and
  then releases the kernel lock. `scheduler_gpu_end` releases the GPU lock
  and only then takes the kernel lock back. So a holder of the kernel lock
  waiting for the GPU lock never waits on a thread that wants the kernel lock.
- **`current`:** `gpu_begin` gives `sched->current` back to its value outside
  the SVC, and `gpu_end` restores the SVC's thread.
- **While the submission runs:**
  - Other cores' IPC must not touch the suspended call's state: the IPC
    request and response (`svc_ipc.c`) are per host thread. They were one
    static pair, and SSBU crashed at boot on 3 cores (a reply overwritten
    mid-call, then a jump to address 0).
  - Other cores' ioctls may reuse nvdrv's shared ioctl buffer. The request's
    bytes are saved in a thread-local buffer and put back before the reply.
  - In-stream syncpoint increments are queued and applied once the kernel
    lock is back, before the submission's own fence completes.
- **Serial mode:** all of these are no-ops.
- **Test:** `parallel_test` checks that another thread's SVC gets in
  between `gpu_begin` and `gpu_end`, and that `current` comes back.

### Guest synchronization words

The kernel lock serializes HLE, not guest code. A mutex word, condvar key
or address-arbiter counter is also changed by guest LDXR/STXR on other
cores while an SVC handles it. Two rules in `svc_thread.c` follow:

- **Every kernel update of such a word is an atomic compare-and-swap**
  (`vmm_compare_exchange32`), never a read and then a write. Example: a
  SignalProcessWideKey that read "owned" and then wrote "owned + waiters"
  could overwrite the owner's own release made in between, leaving a
  mutex owned by nobody's knowledge (a deadlock).
- **WaitProcessWideKeyAtomic marks the key before it releases the
  mutex.** Signallers (libnx, nn::os) take the mutex, then skip the SVC
  while the key reads 0. Released first, a signaller on another core can
  slip in between and lose the wakeup.
  - A two-core gameplay run once stalled with the main thread asleep on a
    condvar. This ordering and the read-then-write above are the races
    that can cause that.
  - The race window is a few host instructions, too narrow for the stress
    test to hit reliably. The test (condvar.s with key-checking
    signallers, 20 rounds on 2 and 3 cores) guards the path. The evidence
    is repeated Silksong runs (status file).

Each swap is seq_cst, so the kernel's updates are also ordered as other
cores see them. With one core every swap succeeds first time, exactly
like the plain write it replaced.

## Virtual time

`scheduler.ticks` stays the one global clock (19.2 MHz, backing CNTVCT,
GetSystemTick and every timeout).

- **At the start of a run** the run starts at the current time; that
  value goes to CNTVCT.
- **At the end of a run**, time becomes `max(time, start + cycles)`.
  Concurrent runs therefore overlap in virtual time instead of adding up:
  two cores each running 200k cycles advance the clock by 200k cycles'
  worth, not 400k.
  - When no other core moved time during the run (always so with one
    core), the serial update is used verbatim, including the carried
    sub-tick remainder. That is what keeps one core bit-identical.
- **SVC handlers** see the global time, as in serial mode, where they see
  the time at the start of the run.
- **One clock for every reader (2026-12-06).** Within a run, a core reads
  CNTVCT as its start time plus its own cycles. A core that has run
  further therefore reads a later time than a core that has not. A
  timestamp that one thread read and stored could then be later than
  what another thread read next, so time ran backwards between them. In
  TOTK at Zora's Domain, 182k of 2M reads (9%) were below a read another
  core had already made, by up to 414k ticks (21 ms). No thread ever
  went backwards against its own earlier read. With several cores, a
  read is now `max(own time, latest time any core read)`
  (`cpu_clock_monotonic`, one relaxed atomic). The run's clock carries on
  from there. The latest read resets when multicore mode turns on and
  when a save state is loaded (`cpu_clock_reset`). Serial mode is unchanged, and `interpreter_test`
  checks both modes.

Consequence for pacing: per virtual second, the game now gets one virtual
CPU per core instead of one virtual CPU shared by all threads. A title
bound by two busy threads runs its frames in less virtual time, and
virtual time advances with the slowest-progressing host core rather than
the sum of all of them. Vsync stays 60 Hz of virtual time.

### Wall-clock pacing

Virtual time advances with guest work. When the host is slower than the
Switch, the game therefore runs in slow motion: Silksong renders 60 fps of
virtual time at ~16 per wall second, so its world moves at ~27% speed.
`emulator_set_pacing` (on by default in the web, `?pacing=0` opts out)
makes virtual time keep up with wall time.

- **Where it acts.** Before each slice, and at the start of each
  free-running burst, when no guest code runs.
- **What it does.** Virtual time that has fallen behind the wall clock
  (since the pacing origin) jumps forward, as an idle jump does. Due
  timers and device events (vsync, audio) then fire at the new time. The
  guest sees large frame deltas and runs at real speed with fewer
  rendered frames.
- **Cap.** One jump is at most 100 ms (`EMULATOR_PACING_MAX_JUMP_MS`).
  Further behind - a hidden tab, a GC pause - the origin resyncs, so the
  game never skips a big chunk at once.
- **Resync.** The origin also resyncs at run start and on resume, so
  paused time does not count.
- **Waiting is paced too.** Idle jumps, when every guest thread waits, stop
  at the wall clock plus a 4 ms lead (`Scheduler.time_limit`); the slice
  then returns idle until wall time catches up.
  - Without this, waiting raced ahead of wall time (1.5× in Silksong). The
    guest's timeouts on host-side events, such as GPU fences signalled by
    the GPU worker in wall time, expired before the events could arrive.
    The game stopped presenting (0 fps) while virtual time kept running.
  - With nothing to wake on its own, a paced run waits rather than
    reporting a deadlock, since a host-side event may still come.
  - Guest code that runs ahead of wall time is not slowed down; virtual
    time only moves forward and stays monotonic.
- **Deterministic runs.** The core default, the CLI and the tests stay
  unpaced, so they remain deterministic and the goldens are unchanged.

## Free-running mode (the web default)

The slice mode above pays a handoff on every slice: about 110 us to wake
the cores and 50 us for the driver to notice the end, at ~1,100 slices/s
in Silksong gameplay - about 18% of host time, the cores' "park" share.
Free-running mode removes the per-slice barrier and keeps everything else.
The browser runs free from the start (`?free=0` for slices; `?free=N`
from slice N on), except titles in the CPU worker's `SLICED_TITLES`, which
run in slices unless `?free=` says otherwise (none now). Tears of the
Kingdom was one (10.1 fps sliced vs 8.7 free, 2026-10-30) until its
skinned meshes moved to the GPU: since then it runs 14.3-14.7 fps free vs
11.1-11.4 sliced, at full speed, its cores having waited at slice barriers
half the time (2026-11-16). The slice mode stays the default for the CLI, the tests,
the goldens and `tools/perf.mjs` recipes whose clock is slices (it is
deterministic). With `--clock presents` or `ticks`, perf.mjs measures the
players' free-running mode (since 2026-12-16; until then it forced slices
for every clock unless the recipe passed `free=title`, so older fps figures
without that parameter are sliced ones, lower than players see). Breath of
the Wild at a stable on an M1, two alternating pairs: 13.1 fps free against
10.4 sliced, the cores parked 1% against 22-28%.

### Shape

- **One call per burst.** `emulator_run_for(emu, host_ms, budget)`
  replaces many `emulator_run_slice` calls. The web CPU worker makes one
  call per ~36 ms burst (12 ms until 2026-11-22; see the pause below).
- **Inside the call.**
  - The cores run continuously: pick, run up to `budget` cycles,
    account, pick again. There is no slice and no barrier.
  - The driver only serves host calls (`parallel_on_driver`) and waits
    for the host deadline or for the process to stop.
- **Before the call returns** the driver pauses the cores: each finishes
  its current run, at most one budget, and parks. So guest code still
  runs only inside the call, and loads, snapshots, input and settings
  between calls see a quiescent machine.
  - That is one handoff per burst instead of one per slice: about
    160 us to wake the cores. The pause itself costs more: every core
    waits for the slowest to finish its run (up to a 200k-cycle budget,
    ~2 ms of JIT code). With 12 ms bursts TOTK's cores were parked ~16%
    of the time at Lookout Landing; with 36 ms bursts ~7%, and it ran
    9.46 vs 8.73 fps (2026-11-22, 4 alternating pairs; Silksong and
    MK8DX unchanged). Input reaches the cores through linear memory, so
    a longer burst does not delay it.
  - Since 2026-11-22 the pause does not wait for those runs: it asks each
    running core to stop at its next block (`scheduler_stop_runs`, the
    backends' `request_stop`; not a thread in a preemption-disabled
    region), as if its budget had run out. `VOLAND_BURST_STOP=0` is the
    old pause. Super Mario Odyssey (Fossil Falls, 3 alternating minutes
    each): fps the same (58.7), frames of 40-60 ms 209 -> 152; TOTK at
    Lookout Landing 11.2 vs 11.0 fps (noise), parked ~3% either way.

A core with nothing to run while a thread is runnable only on another
core (its affinity) broadcasts so that core looks, then waits - once per
run that ended anywhere (each end broadcasts anyway). Broadcasting on
every pass made two idle cores wake each other for as long as the third
was busy: while Celeste loaded, each spent about a quarter of a host core
in futex wakes, clock reads and picks (2026-11-10, browser profile:
emscripten_futex_wake 7.9 s of 25 s). With the limit: 0.8 s, and Celeste
reaches its title in 33-34 s instead of 37.

### Devices and time

- **Device updates run on a core,** under the kernel lock, whenever they
  are due:
  - `nvdrv_poll_completions`, `hid_update`, `vi_update` (vsync,
    composite, GPU present), `audout`/`audren`;
  - then `device_wake_at` is recomputed (`emulator_update_devices`, the
    serial run loop's preamble factored out).
  - They are plain core-side C with no JS hooks.
- **When updates are due:**
  - after any run that leaves `scheduler.ticks >= device_wake_at`;
  - when a core finds nothing runnable while no core is busy.
- **That second case is the idle path.**
  - The core does the serial scheduler's idle step: jump time to the
    earliest wake or device event.
  - It then runs the device updates, and the cores continue.
  - DEADLOCK and EXITED stop the call, which returns that status.
- **Pacing inside a burst.** With wall-clock pacing, the idle step first
  moves virtual time up to the wall clock (`parallel_set_pace_hook`, the
  emulator's `pace()`; safe there: no core is in guest code and the kernel
  lock is held). A core still held at the pacing limit waits at most
  `PARALLEL_PACE_POLL_NS` (1 ms) before looking again. Before 2026-11-07
  pacing ran only at the start of each burst, so idle cores held at
  "burst start + 4 ms" waited for the next burst and a vsync came up to
  ~8 ms late: games idle between frames lost frames only in this mode
  (Celeste 47-48 fps vs 59.6 in slices; after the fix 58-59 free-running,
  Hollow Knight 59.8, Silksong 54-60 vs 48-50). `parallel_test` checks
  that a 10 ms sleep inside one 60 ms burst ends in about 10 ms.
- **Virtual time:** the same rule as slice mode. A run starts at the global
  time and ends at `max(time, start + cycles)`. Timeouts expire before
  every pick. A device event is handled by the first core to see time
  pass it, so it lands at most one run (≤ budget cycles) late in virtual
  time, as in slice mode, where it waits for the next slice.
- **The pause takes the kernel lock while serving host calls.** A core
  can be inside an SVC, holding the kernel lock, while it waits for the
  driver to serve a host call (on the web, every game-file read). So the
  driver tries the lock and serves pending calls until it gets it; a plain
  lock deadlocked the browser at boot, where reads are frequent.
- **Everything else is unchanged:** poll coalescing, its revert-before-pick
  and work epoch, the exclusive monitor, SVCs under the kernel lock, and
  affinity.

### Idle cores keep time (2026-11-29)

A busy core moves virtual time only when its run ends (`start + cycles`).
While one core ran, the other idle cores used to wait on the core
condition variable without moving time, so a device event that fell due
during the run waited for the run to end. A vsync, and the framebuffer it
releases, were handled late. In Super Mario Odyssey's Tostarena, 70-75%
of vsyncs were handled more than 2 ms late: 8 ms on average and up to
26 ms. The SDK's present thread waits for the binder's buffer-release
event, and the main thread waits for the present thread, so the main
thread lost ~16 ms every other frame.

Now one idle core is the **pacer** (`Parallel.pacer`) while other cores
run:

- It calls the pace hook (virtual time up to the wall clock, as on the
  idle path).
- It runs the device updates when they are due or poked.
- It then waits at most `PARALLEL_PACE_POLL_NS` before doing so again.

The other idle cores wait as before. A core gives up the role, with a
broadcast so another idle core takes it over, whenever it does anything
else: running a thread, the idle step, or waiting for work that only
another core may run.

Measured on the mini, three alternating browser pairs each, against the old
wait (re-checked 2026-11-29; an earlier Mario Kart pair was taken
against a stale build):

| Scene | Old wait | One pacer |
|---|---|---|
| Super Mario Odyssey, Tostarena | 50.5-51.0 fps | 51.7-52.7 fps (3 of 3) |
| Vsync lateness there | avg 8 ms, 70-75% over 2 ms | avg 0.4 ms |
| Mario Kart 8 Deluxe race | 58.2 fps, 56.7 shown/s | 58.2 fps, 56.8 shown/s (level) |
| The Legend of Zelda: Tears of the Kingdom, Lookout Landing | 12.9-14.4 fps, mean 13.7 | 13.4-15.1 fps, mean 14.1 (level: runs spread 12-15) |

The first version had every idle core pacing. It was a little faster in
Tostarena (52.0-53.1 fps), but Mario Kart 8 Deluxe showed fewer frames
(55.3 against 56.4 a second): two idle cores each took the kernel lock
every millisecond.

### Status

`emulator_set_free_running`; on by default in the browser since
2026-10-22, the CLI's `--free-running-from N` opts in. What was asked of it
before it became the default:

- `parallel_test` on 2–3 cores, including polls and the
  exclusive-monitor stress, 20+ rounds;
- a long browser gameplay session with no gaps in presents or ticks;
- an interleaved browser A/B showing a clear win.

Measured 2026-10-22 (Silksong, 3 cores, `?pacing=0`, 30 s): gameplay from
a save state 7.92 M ticks/s, 24.7 fps sliced vs 9.49 M, 29.6 fps free
(+20%); the title load from 8 s virtual 7.92 M, 21.1 fps vs 8.75 M,
24.0 fps (+10%). From boot to 20 s virtual, then 30 s: Hollow Knight
40.5 -> 48.3 fps, Nine Sols 19.3 -> 24.4, Celeste 29.5 -> 30.4, SSBU
54.4 -> 53.7 (noise); an MK8 race 23.4 both, its multicore tiles no
worse. 60 s of Silksong at the default pacing: steady 40-45 fps, no gaps.
Save states load across sessions in either mode.

**Save states.** The core threads stay while a state is saved or loaded.
Between slices and bursts every core waits for the next one at the one
place where it lets go of the kernel lock (`parallel_settle` takes and
drops that lock), so the driver may copy the machine out or replace it. A
restore re-attaches the cores to the restored scheduler and drops what
they remember of the old one (`parallel_scheduler_replaced`): a core
nudges the others once per run counter value, and the saved counter may
be the very one it remembers. The latest clock read resets too, or the
game's clock would stand still until time caught up with the moment of
the load. Their compiled code re-checks itself
against memory (docs/JIT.md). Measured 2026-12-25 (Pokemon Scarlet, a
wild battle): frames per second in each second after a load were 0, 0, 0,
3, 6, 6, 6, ... with threads ended and started again, and 10, 9, 16, 10,
17, ... now.

Tried and dropped (2026-11-28): idle cores spinning up to 50 us on a
wake counter, without the kernel lock, before sleeping on `core_cv`, so
a thread another core wakes is picked without a host thread wake-up.
Tears of the Kingdom's cores idle ~21% each, mostly between job-system
forks and joins. Lookout Landing, 4 alternating pairs: 13.47 fps against
13.83 without (a first 3-pair run that showed +5% was noise); Super Mario
Odyssey running in Tostarena 49.9 against 50.5 (3/3 pairs lost: the
spinning cores take host time from its one busy thread).

What a wake-up costs, measured (2026-12-10): `VOLAND_READY_STATS=1`
times each thread from `scheduler_wake` to its next run on a core, and
perf's `threads` drive command prints it per thread ("woken to
running"). In a Mario Kart 8 Deluxe race (mini, 10.6 s) the main thread
waited 2.6 s: 1.16 s in 40,877 contended `ArbitrateLock`s and 1.45 s on
condition variables, mostly for its two job threads. Of that, only
0.33 s was the wake-up itself (41,184 of them, 8 us on average, at most
0.2 ms): about 3% of the thread, the most a spin could win. The rest is
the job threads holding the locks it wants (one lock word took ~17,000
waits from each of the three). Lower-priority threads wait longer for
a core, as Horizon's scheduler has them do: two per-frame threads at
priorities 46 and 47, on the core where a priority-44 job thread runs,
waited 1.8 and 2.2 ms on average (once 48 ms). The clocks of two
workers differ by a few microseconds in the browser, so a negative
delta counts as 0.

Animal Crossing on an M1 (4 performance cores; 2026-11-30, island, 20 s
each, single runs, noise ~0.6 fps) shows the same shape. It ran 17.6-18.2
fps at full speed, against ~31 on the mini; the game asks for 30.
- `?pacing=0` still gave 18.4 fps, with virtual time at 31% of real time:
  a frame is ~54 ms of guest work, not a frame that just misses a vsync.
- `?trivialshaders=1` took the GPU from 80-99% busy to ~35% and left fps
  the same.
- Two cores gave 16.0, four 17.5 (the fourth idle), `?placement=free`
  18.6 and `?pincores=1` 18.4.

The `[threads]` dumps show a three-thread job system: the main thread
and two workers (all priority 44, one per core) meet at address-wait
barriers ~820 times a second and share one contended mutex. The main
thread runs 70% of the time. It waits 24%: barriers 18%, the mutex 6%.
Every one of the three runs at ~7.5-8.3 ns of host time per guest cycle,
against 3-4 for the game's other busy threads. The M1's slower cores
make the job threads' own code the bound, as on Tears of the Kingdom.

The CPU profile of the busiest core worker shows a flat profile:
- Compiled regions are 78% of its busy time, spread over 2,432
  functions. The top 20 together are only 10% of that.
- The interpreter is 8%, even though it ran 62% of block runs; those
  blocks are cold and short. `VOLAND_JIT_FALLBACKS` shows a long tail:
  the busiest cold block was ~0.01% of interpreted block starts.
- `jit_run` itself is 5%.

No single loop is worth tuning by hand. Speed here has to come from the
cost of every compiled guest instruction (see JIT.md, "What a region
costs on V8").

## Affinity in the browser (fixed 2026-10-29)

Until 2026-10-29 the web build enforced no thread affinity at all. The
worker sets the host cores before a game loads; the load re-initialises
the scheduler (`scheduler_init` clears it) and only re-linked the
parallel cores, leaving `host_cores` at 0; setting the same count again
after the load returned early. With `host_cores` 0, `scheduler_runs_on`
lets every thread run on every host core, so threads that share a guest
core - which the Switch never runs at once - ran in parallel. The CLI
sets cores after the load and was not affected, which is why browser-only
multicore crashes (Animal Crossing's name entry, likely Tears of the
Kingdom's loader) never reproduced natively. `scheduler_adopt_settings`
now restores the count with the other settings on every re-init.

Measured after the fix (browser, three cores): Tears of the Kingdom 0 of
8 free-running runs crashed (150 s each; about 1 in 4 before) and 0 of 3
in scheduler slices (9.9-11.7 fps); Animal Crossing 0 of 12 to name entry.

## Fast host cores in the browser (2026-12-16)

An M1 has four fast cores and four slow ones, and macOS decides by a
thread's priority which it gets. At a Breath of the Wild stable the three
guest cores and the GPU thread spent 17-36% of their running time on slow
cores, at a bit over a third of the fast ones' instruction rate.

Chromium runs a worker's thread at priority 37, but at 47 (that of the
user interface) from the moment the worker asks for an animation frame,
for as long as it lives, also if it never returns to its event loop. Only
a worker the page itself started may ask: in a worker's worker
`requestAnimationFrame` throws `NotSupportedError`, and the core's threads
were the CPU worker's workers. So:

- While the CPU worker loads the core, `Worker` is a stand-in
  (`workers/page-worker.ts`) that has the page start the worker
  (`src/page-workers.ts`) and links the two with a `MessagePort`. Only
  Emscripten's thread start and exit messages pass there (§6).
- `workers_raise_priority` (`common/workers.h`) asks for one frame, whose
  callback does nothing. The guest cores and the GPU thread call it as
  they start; the pixel workers do not. `VOLAND_THREAD_BOOST=0` turns it
  off (A/B runs). Where the browser has no such rule nothing changes.

Measured on an M1 at that stable, six fresh boots of one build,
alternating: 15.42 fps on (14.87, 14.83, 16.55) against 13.64 off (13.05,
13.53, 14.33), +13%, ahead in all three pairs (+10 to +16%) though other
programs used more of the machine during the first two boosted runs. In
the quietest pair the slow-core share of those four threads fell from 20%
to 11%.

## Pinned cores (opt-in)

`emulator_set_pin_ideal_cores` (web `?pincores=1`, CLI
`--pin-ideal-cores`) runs every thread only on the host core of its ideal
(preferred) guest core, when its affinity mask allows that core; a thread
whose ideal core is outside its mask keeps the mask's choice. Threads that
share an ideal core then never run at once, wherever their masks would
let them float.

What it changes, measured 2026-10-22 (small samples):

- **Tears of the Kingdom**, native interpreter, three cores to 400k slices
  (~40 s): unpinned, 3 of 3 runs failed (a fault, a guest exit, a stall;
  the same faults recur: main+0x70b6bc reading 0x15c, an sdk routine);
  pinned, 3 of 4 runs got through (one to 1.6M slices), one faulted.
- **Mario Kart 8 Deluxe** on three cores: no help. Its black tiles at the
  start of a race show up pinned too (one pinned run without them was
  slowed by another job on the machine: they look timing-dependent), and
  the race runs at the same ~23-24 fps either way.
- Keeping a thread on its core only while it runs (not moving it after a
  run that ended at the budget or in a non-blocking SVC) did not help
  Tears of the Kingdom: 3 of 4 runs faulted.

It stays off by default, a tool for chasing the open multicore bug
(`PINNED_TITLES` in `cpu.worker.ts` gives a per-title default; empty).
Animal Crossing was pinned for a day: unpinned, 4 of 8 browser runs
crashed at name entry (glyph loading, null font faces), pinned 1 of 5.
The real cause was the browser enforcing no affinity (above): threads 21
and 43, both on guest core 1 and sharing font engine instance 1
(main+0x1d9f220), ran at once. With affinity, unpinned runs no longer
crash (0 of 8, slices or free-running). A separate stall remains about 1
run in 4: main spins in NVN's sync wait (sdk+0x429220) on a semaphore one
short of its target (`[x26]` 0x46e, waiting for 0x46f) while every other
thread waits.

## Thread exits one at a time (fixed 2026-11-28)

`parallel_test.js` under Node (Emscripten pthreads) used to stop for good
in about 2% of runs, always where threads are made or ended: after a
program's `ExitProcess`, or as the next one starts or switches backend.
Inspector stacks of a stuck run (`HANG_MS` past a whole run, not 30 s,
which had caught healthy runs): the driver in `pthread_join` from
`parallel_destroy`, one core thread inside `_emscripten_thread_exit`
waiting for the C library's thread list lock (`__tl_lock`). With the
cores leaving one at a time it moved to the pixel workers' pool
(`workers_stop`, the joiner in `pthread_join`'s `__tl_sync`). Both now
quit and join their threads one by one, so no two threads ever exit at
once: about 200 back-to-back runs clean (it stalled within 18-124 before).
Why the lock is lost when several exit together was not pinned down.

## Free placement (opt-in)

`emulator_set_free_placement` (web `?placement=free`, CLI
`--free-placement`; `FREE_PLACEMENT_TITLES` in `cpu.worker.ts` for a
per-title default: Hollow Knight) lets any host core run any thread. Affinity
is still reported: GetCurrentProcessorNumber answers the guest core that
the thread's mask and the host core it runs on give, as without it. But
it is not enforced, so threads pinned to one guest core may run at once.
That is not the Switch's rule. It is for titles that pile their threads
onto one guest core, which a host core cannot carry at the Switch's
speed.

Hollow Knight is that case (2026-10-30). Most of its threads are pinned to
core 1, including a priority-29 DSP thread. With affinity enforced
(c6c0d2a), host core 1 falls behind on a loaded machine and the
lower-priority threads there, one of them holding a lock main needs,
starve: no frame after ~50 s, while cores 0 and 2 sit ~90% idle. Free
placement reaches the title at 22-29 fps with no errors.

Free placement still keeps one rule of the Switch's for threads pinned
to a single guest core (`pick_leaders` / `stop_worse_pinned` in
`scheduler.c`): a thread does not start while a better thread pinned to
the same guest core runs, and a better one that becomes the core's
leader first stops the worse ones running there (`request_stop`, or a
deferral inside a preemption-disabled region) and waits for them.
Equal priorities still run side by side, as do threads whose mask names
several cores, so the load that starved host core 1 stays spread.
Without the rule, Hollow Knight crashed in about 1 boot of 16 (2026-11-09):
its priority-38 audio thread allocates a codec object, stores it in its
parent (`parent+656`) and only then copies the object's callbacks in;
its priority-49 stream thread, pinned to the same core, decoded the
parent on another host core in that window and called a null read
callback (`blr` to 0 at main+0x1528468). On the Switch the stream thread
cannot run while the audio thread does. A thread the rule has kept
waiting for 2 ms of virtual time runs anyway: a better thread runnable
that long is so only because emulation is slower than the Switch, and
without the limit 1 Hollow Knight boot of 27 stalled with one host core
busy and the other two idle. With the limit: 30 boots, no crash and no
stall; fight fps within the noise of the rule switched off.
`VOLAND_PINNED_PRIORITY=0` turns the rule off (A/B runs).

Tears of the Kingdom, native interpreter, three cores, 300k slices
(2026-10-24):

| Placement | Presents in 300k slices (survivors) | Runs crashing ~13-16 s in |
|---|---|---|
| Serial | ~60 | 0 of 6 (also clean through 1.2M slices / 787 presents) |
| Affinity enforced (default) | ~410 | ~9 of 12 |
| Free | ~2930 (~24 per virtual second) | 3 of 9 |

In the browser after the multicore crash fix (Mac mini, Lookout Landing,
2026-11-28, three alternating pairs each): free placement on three cores
13.32 fps against 13.42 (no change, no crash in 6 runs); on four cores
10.5-11.2 against 13.1-14.2, with 400-680 ms frames. With four the cores
ran ~57% and idled ~37% each (three: ~73% and ~21%): the guest's work
does not spread further, and a fourth busy host thread competes with the
GPU thread and Chrome for the mini's four performance cores. Tears of the
Kingdom is bound by each core's speed, not by placement.

## Diagnostics for the multicore crash (fixed 2026-11-20)

**Resolution.** The crash was a kernel bug, not a race in the scheduler or
the JIT. SignalToAddress with ModifyByWaitingCountIfEqual left the word at
value + 1 after waking the only waiter. The SDK's auto-clear light event
(0 clear, 1 has waiters, 2 signalled) has a waiter that returns without
consuming the word, so the event stayed signalled and its next Wait
returned at once. Tears of the Kingdom's loader thread then stopped
waiting for a decompression job, and the job read its {dst, size} request
from a stack frame already reused: a garbage destination, overwritten
objects, or a relocation of an empty buffer. Every crash signature below
is that one early wake. Now, as on Horizon: no waiters gives value + 1,
every waiter woken gives value - 1, and some left waiting leaves the value. `tests/guest/lightevent.s` runs the SDK's
protocol; 40 boots in a row are clean since (the rate was about 1 in 15).
The tools below stay useful for the next intermittent multicore bug.

- `VOLAND_SOLO_THREADS=0x18802c,...` (thread handles, stable from run to
  run) or `=all`: those threads run alone - nothing else is picked while
  one runs, and one is picked only when no core is busy.
- `VOLAND_BUDGET_JITTER=SEED`: each slice's budget scaled by a
  deterministic pseudo-random 1/2..3/2, for other interleavings in serial
  mode.

What they showed for Tears of the Kingdom (2026-10-24; crashes in its
resource loader - a zstd-style decoder reading a corrupt context, a
`BinaryFileHeader` that claims "relocated" over raw offsets - or a
game-initiated ExitProcess):

- `all` (multicore scheduling, no two threads at once) still crashes,
  later (196k-271k slices), with serial exclusive semantics as well. Serial
  with jitter never did. So the crash needs the multicore scheduler's
  *order* - a lower-priority thread on one core running while a
  higher-priority thread of another core waits, which serial never does -
  not two threads touching memory at once.
- Solo for the thread doing Map/UnmapPhysicalMemory (" Memory"): the early
  crashes went away (2 of 6 crashed, both late). Never reusing released
  physical pages: no change.
- Floating guest cores (any host core, one thread per guest core at a
  time): 3 of 3 crashed early, so the static guest-to-host mapping is not
  the cause either.

**Deterministic repro (serial):** `VOLAND_SERIAL_ROTATE=3` makes the serial
scheduler take guest cores 0-2 in turn (a slice each, that core's best
thread) - the order several host cores give. Tears of the Kingdom then
crashes every time, identically: slice 443225, tick 467396835,
cDecompresionThread (h170029) at main+0x98c5c, its bitstream pointer 4 GiB
low (a bits-consumed count gone wild, `asr w3, w7, #3` zero-extended). The
same run without rotation is clean through 1.2M slices.

What the deterministic run showed (tools below):

- The input is intact. The decoder reads TOTK's `MCPK` (mesh codec pack)
  read by "Loading 0" (h150025) at tick 466216396: romfs 0xf17b3920+0x6eea0
  into 0x1014394d68. It has the same hash in the normal run, and at the
  crash the buffer still hashes the same.
- From 466430329, when h170029 starts reading that section, to the crash,
  no other thread loads or stores in its context and workspace
  (0x1013f84000+0xb0000) or its stack.
- Normal serial decodes everything through one decoder context
  (0x1013f84df8, h170029's). Rotated, a second context (0x1013d04df8) is
  used too, and h150025 runs 259 slices interleaved with h170029's
  decode.
- Open: whether the section bounds h170029 gets are already wrong (from
  the pack's parse), or shared state outside the watched ranges is.

Tools: `VOLAND_RUN_TRACE=FROM:TO` (every serial run: thread, start,
cycles, exit, pc); `VOLAND_READ_DELAY_US=N` (voland-cli: each game-file
read takes N us of host time, like an uncached browser read - 4 Node
Tears of the Kingdom runs at 3000 did not crash); `VOLAND_CORE_STALL=ONE_IN:US`
(after a run, one time in ONE_IN the core's host thread sleeps US us with
its guest thread on the core, as when the host OS takes the core away -
4 such TOTK runs at 200:8000 did not crash either); `VOLAND_FS_HASH=1` (FNV-1a of every IStorage read);
`VOLAND_WATCH_GUEST=GVA:BYTES` with `VOLAND_WATCH_GUEST_FROM=TICKS` and
`VOLAND_WATCH_GUEST_SKIP=HANDLE` (guest loads and stores there, with thread
and tick); `VOLAND_REG_WATCH=LO:HI[:TLS]` with `VOLAND_NO_PREDECODE=1`
(instructions that move a register into a range);
`VOLAND_PC_LOG=PC[,PC...]` (x0-x3, x8, x19-x21, x29, x30, and the words at `[x1]`,
`[[x1]+0x40]` and `[x8+0x40]`, each time one of those PCs runs - a queue
push and the item it hands over; every engine: the JIT leaves through the
interpreter at those PCs) with `VOLAND_PC_LOG_WATCH=OFF` (each logged PC
also watches the 8 bytes at `[x1]+OFF` - loads and stores with pc, lr and
thread; the JIT's stores take the helper path while it is set, so
compiled code is watched too) and `VOLAND_PC_LOG_DUMP=PC` (one of the
logged PCs: voland-cli dumps every thread's state there - on core, held,
waiting and on what, last core) and `VOLAND_PC_LOG_DEREF=REG:OFF` (also
the pointer at `[xREG+OFF]` and the 16 bytes it points to - a stream
position and the data there) and `VOLAND_PC_LOG_FRAMES=N` (up to N return
addresses from the x29 frame chain: a call stack per hit). In the browser these variables come from
`?env=NAME=VALUE;NAME=VALUE` (set before the game loads), with `?aslr=0`
so modules sit where voland-cli puts them and the PCs mean the same;
`VOLAND_TRACE_CALLS` with `VOLAND_TRACE_MATCH_X1=OFF:VALUE` and
`VOLAND_TRACE_DUMP_MEM=GVA:BYTES:FILE` (memory at a matching call).

## Memory model

`cpu_set_multicore(true)` is set when two or more cores are on. With one
core nothing changes.

- **Store-exclusive is a host compare-and-swap** against the bytes the
  load-exclusive read (`Interp_State.exclusive_value`). It succeeds only
  if the monitor is set on the same address and memory still holds
  those bytes.
  - The sizes need not match (CONSTRAINED UNPREDICTABLE; the Switch's
    and the M1's cores pass it). Breath of the Wild counts with LDXR X /
    STXR W on one address; failing that store looped two actor threads
    forever. A store narrower than its load compares the low bytes read;
    a wider one compares the rest with memory as it is at the store (the
    JIT sends that case through the interpreter).
  - A store by another host thread in between makes it fail, never
    lost.
  - ABA: a bare CAS would pass when another core changed the bytes and
    changed them back (a lock-free stack's pop X, pop Y, push X), which
    a hardware monitor never allows. So each 64-byte granule hashes to
    a sequence word (`interp_exclusive_seq`). The load-exclusive reads it
    *before* the data (a seqlock read: read after, two complete updates
    in between would pair the old bytes with the new sequence). The
    store-exclusive claims it (a lock bit), does the CAS, and bumps it
    on success. Any successful exclusive store to the granule in between
    therefore fails it. Plain stores don't bump the sequence, so a
    plain-store-only ABA can still pass.
  - 1, 2, 4 and 8 bytes use `__atomic_compare_exchange_n`.
  - The 16-byte pair (LDXP/STXP of two X registers) uses the native
    128-bit CAS on AArch64 hosts.
  - On wasm, which has no 16-byte atomics, the pair is compared and
    stored in two halves under one lock (`interp_exclusive_pair_lock`),
    by the interpreter and the JIT alike. The granule's sequence is not
    enough: it goes by guest address, and one page can be mapped at two.
    The JIT tries the lock once and leaves to the interpreter, which
    waits. A plain store racing into those 16 bytes can still be lost
    there. It is rare and documented here.
  - The pair of two W registers is one 8-byte load and one 8-byte CAS: it
    is single-copy atomic, so its halves may be used without a store.
- **Barriers.** DMB and DSB are full host fences (`__atomic_thread_fence`,
  seq_cst). ISB stays a no-op.
- **Acquire/release.** LDAR and STLR get a full fence before and after
  the access (RCsc: an STLR then LDAR pair is not reordered). LDAXR gets
  an acquire fence; STLXR's CAS is already seq_cst.
- **Translation caches.** `vmm_unmap` and a `vmm_reprotect` that takes a
  permission away bump the translation generation before *and after*
  writing the page-table entries, and multicore JIT code reads it with an atomic
  (acquire) load at region entry. In the other order a core could walk
  the table between the bump and the clear and keep the old translation
  under the new generation - reading or writing a page that was freed
  and handed to another allocation. A region already running keeps its entries
  until it exits, as a core between two TLB shootdown points would.
- **Plain loads and stores** stay plain. Aligned accesses of up to 8 bytes
  are single-copy atomic on both hosts (AArch64, and wasm's aligned
  loads/stores in practice) - as long as they are *one* load or store. The
  interpreter's `interp_read`/`interp_write` copied with a variable-size
  `memcpy`, which wasm lowers to `memory.copy`: byte by byte on shared
  memory, so a read racing another core's compare-and-swap could see a mix
  of the two values. Mario Kart 8 Deluxe hung about once in 30 races that
  way (fixed 2026-11-24): its main thread's LDREX read 0x8000 - byte 1 of
  another core's tag 0x118020, and its own tag - out of a lock word going
  0 <-> 0x118020, took itself for the owner, and the lock ended up held by
  an idle thread. Accesses of 1, 2, 4 and 8 bytes now copy through one
  fixed-size load and store (`access_copy`). `a32_parallel_test` flips a
  word between 0 and 0xFFFFFFFF on a host thread while three cores LDREX
  it: with `memory.copy` 2-3 cores of 3 see a torn value in every run.
- **AArch32** (`CPU_BACKEND_A32`, `CPU_BACKEND_A32_JIT`) follows the same
  rules: STREX/STLEX of 1, 2, 4 and 8 bytes is the compare-and-swap,
  exclusives are aligned (an alignment fault otherwise), and DMB/DSB,
  CP15DMB/CP15DSB, LDA/STL and LDAEX fence. The A32 JIT compiles
  exclusives only for one core; with several it calls the interpreter
  for them. `tests/a32_parallel_test.c` (and `a32_parallel_test_node` on
  the JIT) runs three host threads of LDREX/STREX and LDAEX/STLEX
  increments under random budgets: without the compare-and-swap it
  loses about a third of them.
- **A full fence follows every AArch32 store-exclusive** with several
  cores, stored or not - more than the architecture asks. Without it Mario
  Kart 8 Deluxe froze about once in two Grand Prix cups: a job worker
  took subsdk0's mutex through the SDK's STREX fast path just after
  handing it on through the kernel (ArbitrateUnlock), then went idle
  without releasing it; the main thread waited on it for ever. With the
  fence 10 cups ran clean (and 10 more with a logging hook in the same
  place whose atomic loads made the same barrier). Which guest ordering it
  supplies is not pinned down; the thread dump's sync history
  (`scheduler_note_sync`: each thread's latest mutex and condvar events,
  plus a process-wide timeline) is the tool for the next such freeze.
  AArch64's store-exclusives are unchanged.
- **The freeze is rarer, not gone.** On 2026-11-22 one race in 20 froze in
  the same shape: subsdk0's mutex word named a job worker (owner plus the
  waiters bit), two threads waited in ArbitrateLock for ever, and the
  worker sat idle in its job loop - its last kernel step on the word a
  release, so it had taken and left the mutex in user space. The SDK's
  lock and unlock (`tests/guest/mutexes.s`, and `mutexes32.s` in AArch32,
  instruction for instruction) on three pinned cores do not reproduce it,
  on the interpreters or the JIT, sliced or free-running. The tool for
  the next one: `VOLAND_WATCH_EXCLUSIVE=GVA` (or `MODULE+OFFSET`, e.g.
  `subsdk0+0x15f488` for this mutex) records every load- and
  store-exclusive of that word on the A32 interpreter path - with several
  cores the A32 JIT sends all its exclusives there - and the kernel's
  reads and writes of it, in one ring numbered by an atomic counter (a
  store-exclusive takes its number while it holds the granule), so the
  thread dump shows the true order of every core's steps (`cpu.h`,
  `cpu_watch_*`). One compare per exclusive when off; a race with it on
  ran at full speed.
- **The exclusive monitor** is still cleared at every `run()` entry, and
  the grace rule (keep running up to 64 instructions past the budget
  while a monitor is held) still applies per core.

## Shared state on the CPU path

| State | Treatment |
|---|---|
| Predecode block cache (`interp_predecode.c`) | Per host thread. The first thread uses the static cache; each other thread allocates its own once (a pthread key frees it at exit). The flush epoch is one shared atomic counter, so `IC IVAU`, `invalidate_cache` and vmm generation changes reach every thread's cache at its next block. |
| vmm page tables, `g_vmm_generation` | Shared, read lock-free. Changed only in SVCs, under the kernel lock. A core mid-block can run the rest of its block on the old mapping; host memory is one linear memory, so a stale mapping never touches anything outside it. |
| `Interp_State` | Per guest thread; only its own core touches it, apart from wakes (above). |
| Call trace (`interp_set_call_trace`) | Debug-only globals, not thread-safe: use with 0 or 1 core. |
| Logging | `fprintf(stderr)`, natively fine. On the web it is a syscall proxied to the main runtime thread, so log lines from other threads go straight to the console with `emscripten_errn` (`log.c`). |
| JIT backend | Multicore-capable (`supports_multicore`); see "The JIT on several cores" below. |

## The JIT on several cores

Compiled functions live in the function table of the host thread that
installed them (every wasm thread has its own table). So:

- **Per-thread caches.** Each host thread has a `Jit_Thread` (`jit.c`):
  cache, hit counters, module buffer and counters.
  - The first thread uses the static instance; others allocate one,
    released (functions removed) when the thread exits.
  - `jit_stats()` sums the threads; one shared counter struct made a cache
    line bounce between cores on every block entry.
- **Identical bytes, shared code.** Compiled code reads its thread's cache
  base from `Jit_State.thread_cache`, set at every `run()` entry, rather
  than baking an address in. So a region compiles to the same module bytes
  on every core, and V8 shares one compiled module process-wide.
  - Without this, three cores exhausted V8's 4 GiB wasm code space in
    Node.
  - Once any core has compiled a region, other cores compile it on first
    sight in multicore mode (`g_compiled_somewhere`) instead of
    interpreting it up to the hot threshold again.
- **One code generation.** `g_vmm_generation` (vmm.h) moves on every mapping
  change and every code flush, and chained regions check it directly.
  Another core's unmap or remap therefore stops chaining at once; a
  per-thread copy of the generation let a core run stale code.
- **One compilation at a time.** `jit_compile_block` keeps its working state
  in statics, so a mutex in `jit.c` serializes it. Each thread has its own
  output buffer.
- **Code compiled in multicore mode** (each entry records the mode it was
  compiled for; a mode change flushes):
  - STXR/STLXR are an inline `i64.atomic.rmw*.cmpxchg` against the LDXR
    value;
  - DMB/DSB are `atomic.fence`;
  - LDAR/STLR are fenced on both sides, LDAXR after.

## Web

- **Default and override.** `cpu.worker.ts` applies `DEFAULT_HOST_CORES` on
  every load: 3 (the Switch's application cores), capped at
  `navigator.hardwareConcurrency - 2` and at least 1.
  - The same default applies under the JIT.
    - Browser, Silksong gameplay recipe, two interleaved pairs: serial
      14.63 / 14.53 fps vs 3 cores 16.13 / 16.05 fps (+10%).
    - Node, full recipe: 9.87 vs 16.46 frames per wall second (1.67×), now
      that poll coalescing lets the cores overlap in 91% of slices (14%
      before). `?cores=N` on the page URL overrides it through a
  `set-host-cores` message; `?cores=0` is serial.
  - Re-checked 2026-11-10 (JIT 0.5.7, free-running, Mac mini, two
    interleaved rounds, fps): Hollow Knight fight 2 cores 45.9 / 46.3,
    3 cores 50.3 / 51.3, 4 cores 49.8 / 50.6; Nine Sols gameplay 46.3 /
    45.5, 44.9 / 44.9, 44.8 / 44.3; Silksong ~59.9 on all three; no
    crashes. Three stays the default (Nine Sols' 2-core edge is ~2%).
  - Re-checked 2026-12-17 on Breath of the Wild (the stable, M1, two
    pairs of boots of 3 x 15 s, other load fitted out): 4 cores −0.49 ±
    0.45 fps against 3 (16.2 vs 17.3 at equal load). The fourth game
    thread competes with the GPU thread and the WebGPU worker for the
    M1's four fast cores. Three stays.
- **The CPU worker is Emscripten's main runtime thread.** A core's
  syscalls (stderr, anything else not marked `__proxy: none`) are proxied
  to it synchronously, and its proxy queue only runs when asked.
  - While it waits for a slice it therefore waits in 1 ms steps and
    calls `emscripten_current_thread_process_queued_calls()` between
    them.
  - Without this, a core's first log line deadlocks the slice.
- **Threads come from the prepopulated pool** (`PTHREAD_POOL_SIZE=8`, §24),
  whose workers the page starts ("Fast host cores in the browser").
  `emulator_set_host_cores` shrinks the software renderer's pixel workers
  by as many threads as the cores take, so the total never exceeds the
  pool. A `pthread_create` past the pool would need the CPU worker to
  return to its event loop, which it doesn't while waiting for a slice.
- **Core stacks** are 4 MB (`PARALLEL_CORE_STACK_BYTES`); SVC handlers run
  on them.

## Tests

- `tests/parallel_test.c` (ctest `parallel_test`) checks four things:
  - One core gives exactly the serial results for all guest programs.
  - Two and three cores complete every program.
  - `tests/guest/atomics.s` runs on three host threads, 20 rounds:
    three workers increment shared 32- and 64-bit counters with
    LDAXR/STLXR and LDXR/STXR loops plus DMB, and a lost update fails
    it. With the CAS disabled it fails.
  - Host calls from a core run on the driver.
- `tests/parallel_wasm` builds the same test with the browser's Emscripten
  flags (wasm64, pthreads) and runs it in Node:
  ```
  cmake --build --preset web --target parallel_test_wasm
  node build/web/tests/parallel_wasm/parallel_test.js
  ```
  It also builds `voland-cli` for Node (`parallel-cli-node`) for measuring
  in V8.

## Measuring

What each guest thread waits on: the `[threads]` dump (perf.mjs drive
`threads`, `--log-match "\[threads\]"`) prints per thread the virtual
milliseconds and number of waits since the last dump by kind, the
WaitSynchronization handles and the mutex words and condition variable
keys most waited on ("on words"; `Sched_Thread.waited`, reset by each
dump). A condition variable's waiter that SignalProcessWideKey moves on to
its contended mutex closes its condvar wait there and starts a lock wait
(`scheduler_rewait`); until 2026-11-29 the whole wait was counted as the
mutex's, so the Mario Kart 8 Deluxe reading below (2026-11-28: the main
thread's waits ~60 a second on one "mutex" of ~11.6 ms each - the frame
gate - so ~5 ms of frame work in virtual time, run by the JIT in ~13 ms
of host time) was a condition variable wait. Super Mario Odyssey's
Tostarena (2026-11-29) showed what such a wait can hide: its main thread
waited ~16 ms every other frame on a condition variable whose signaller,
an SDK thread, was waiting for the binder's buffer-release event (vi's
GetNativeHandle) - for vsyncs handled late (see "Idle cores keep time").

On a busy machine, wall time says little: the cores compete with
everything else. `voland-cli --host-cores N` therefore ends with the
scheduler's own account:

```
voland-cli: parallel: S slices, C guest cycles over a span of P (C/P x), F% of slices on 2+ cores
```

- **C** sums every core's guest cycles.
- **P** sums, per slice, the busiest core's cycles: the critical path if
  the host cores were free.
- **C / P** is the parallelism the guest actually offers. It is the
  ceiling on the wall-time speedup (less the per-slice handoff, about 6%
  of host instructions at a 100k-cycle budget with one core).

Snapshot jobs (`--snapshot-at`) take `cores N`, so serial and parallel
runs can start from the same game state:

```
printf 'max_slices 4850000\ncores 2\nlog /tmp/two.log\n' > DIR/job
```

In the browser, `?cores=N` selects the mode, and the homebrew e2e spec
passes `VOLAND_PAGE_QUERY` through to the page.

What a frame waits for: `?env=VOLAND_TIMELINE=1` records every guest
thread's runs, waits and wake-ups, the GPU thread's records and its waits
for read-backs, syncpoint moves, queued submissions and presents, each with
the host time, in a ring of 65536 events (`core/common/timeline.{h,c}`;
a few seconds of Breath of the Wild). The drive command `threads` logs the
ring as `[tl]` lines instead of the usual dump, then starts it again.
`platform/web/tools/timeline.py RUN.log` walks back from each present
through what held it up - the thread that ran, the one that woke it, the
GPU record that moved the fence, the thread that queued it - and prints
the milliseconds per frame on that path by thread and reason. Off, each
event point is one test of a cached flag.

It is a guide, not a verdict: a thread on the path that would otherwise
wait elsewhere shows up as the cause. At a Breath of the Wild stable on an
M1 (2026-12-17) the path showed ~9 ms a frame of the GPU thread waiting
for small render targets (raster3d.c), yet neither holding the fence
signals until the texels landed nor sending them at once gained anything
(-0.3 and -0.5 fps, +-0.25, 16 live measurements each): the main thread
fills the frame by itself - ~50 ms of 62 running, the rest waiting for
locks and condition variables.

A/B runs while other programs load the machine: boots differ by more than
most changes gain (other CPU load cost ~1-1.4 fps per 100% at that
stable). Switch the change inside one running game instead - a global
the page writes through `__volandMemory` every 10-15 s, alternating - and
fit fps against the change and the measured load.

## Not done / limits

- The JIT backend stays serial until its code cache is per-thread or safe
  to share.
- A paused thread finishes its current run (up to one budget) before
  SetThreadActivity returns. There is no backend hook to stop a run early.
- The pacing change above is deliberate: more guest work per virtual
  second. A title that measures its own CPU time against the tick counter
  sees two cores' worth.

## Priority inheritance (2026-12-17)

A thread waiting for a mutex (ArbitrateLock, or a condition variable's
waiter moved on to its contended mutex) lends its priority to the owner
named in the mutex word, as Horizon does: the owner is scheduled at the
best priority among its waiters, along chains of owners, and gets its own
back when it releases the mutex, exits, or the waiter stops waiting
(`scheduler_lock_wait`, `scheduler_lock_handed`, `scheduler_priority`;
GetThreadPriority still answers the thread's own; waiters are handed the
mutex by their lent priority). Before, the deviation was documented
(DESIGN.md's Phase 2 changelog): Breath of the Wild's main thread
(priority 44) waited ~1-2.4 ms a frame on a lock held by a priority-48
thread and ~4 ms on one held by a priority-45 thread, each ready but
behind priority-44 workers on its core. With inheritance the first wait is
gone; the second stays, because the lent 44 ties with the worker running
there and equal priorities on a core do not preempt each other (all of
Breath of the Wild's threads are pinned to one core). +0.45 +- 0.24 fps at
its stable on an M1 (+3%; 28 live measurements each way, other load fitted
out). `VOLAND_LOCK_INHERIT=0` turns it off. tests/lock_inherit_test.c.

Tried after it and reverted (2026-12-17): with three host cores, guest
core 3 folds onto host core 0, where Breath of the Wild's main thread runs.
Its two priority-44 workers pinned to core 3 take ~2.4 ms a frame there.
Moving guest core 3 to host core 1 instead lost 0.34 +- 0.29 fps (16
live measurements at the stable, flipped in one boot). Host core 1 then
carries the busy threads of guest cores 1 and 3, so the wait only moves.

Also tried and reverted (2026-12-18), on Breath of the Wild in Kakariko
(M1, fresh boots):
- Four host cores (`?cores=4`): 17.3 and 15.3 fps against 17.1 and 16.6
  on three. The fourth core sat 89% idle, since the game's threads are
  pinned to guest cores 0-2.
- No idle-core wake after an SVC that changed nothing a core could pick (a
  counter bumped on wakes, starts, priority, affinity and activity
  changes). Every guest core's profile showed 2-5% in futex wakes from
  `parallel_kernel_exit`'s broadcast. In one build, flipped by an
  environment switch: 17.2 and 16.2 fps against 17.2 and 17.3. Core 2 ran
  82% of the time instead of 94%, so the wasted work was real but off the
  frame's critical path, which is the main thread's own game code.
- Preemption across guest cores (2026-12-19). `preempt_for` only stops a
  thread on the woken thread's own guest core. The main thread still
  waited ~2.7 ms a frame "ready, no core" while all three host cores ran
  other guest cores' threads. The change: when every host core is busy
  and nothing of the woken thread's guest core is running, stop the
  worst-priority running thread if it ranks below the woken one. In one
  build, flipped by an environment switch, three boots each in ABBAAB
  order: medians 18.7, 17.6 and 18.8 fps with it against 18.0 and 18.5
  without. Noise, so it was dropped.

The kernel lock in Kakariko (2026-12-19, M1). A diagnostic timed each
SVC's hold of the kernel lock and its wait for it, per SVC number:
- Two threads on guest core 2 (priorities 48 and 49) spin in yield loops:
  ~69,000 `SleepThread(0)` calls a second. Each held the lock 0.5 us,
  but together they waited 150 ms a second for it. Host core 2 spent
  ~10% of its time in "svclock".
- The main thread's lock and condition-variable SVCs (0x1A-0x1D, ~13,000
  a second) waited 6-8 us each for the lock and held it ~2.3 us.

Tried, and dropped:
- Yields without the lock: 15 of 16 on a host core returned at once. Locked
  yields fell from ~69,000 to ~6,000 a second, and their wait from 150 to
  15 ms a second. The main thread's SVC waits did not change, and neither
  did fps (18.0 and 17.9 against 17.9 and 17.9).
- Spinning on trylock for 6 us before sleeping on the lock: the main
  thread's waits roughly halved, but fps went to 17.4 and 16.9. The
  spinning host threads take time from the game's threads.

The main thread runs 46.5 ms of a 57 ms frame there. That frame's
critical path is the main thread's own game code, as at the stable.

## Pollers and priority (tried, reverted 2026-10-25)

The pick puts a thread marked polling (`Sched_Thread.spinning`: short runs
ending in a yield) after every working thread, whatever the priorities.
That deviates from Horizon: on one core a lower priority never runs while
a better thread can.

- **Priority first, polling only as a tie-break** (5955d7b, reverted): Animal
  Crossing got past a native-only stall. There, main (core 0, priority 44),
  marked polling, lost to a priority-45 core-0 worker that cleared the job
  manager's completion event main then waited on forever. But Tears of
  the Kingdom in the browser never finished loading under wall-clock
  pacing (18 shaders, black, presenting at 55 fps).
- **A two-level per-core pick** (a leader per guest core by priority, then
  working leaders before polling ones): the same TOTK result.
- Without pacing (`?pacing=0`) both reach TOTK's 3D (368 shaders, 3.0 fps).
  Natively, serial TOTK makes 99 presents by 300k slices with them vs ~60.
  `VOLAND_SERIAL_ROTATE=3` no longer crashes with them either. So the
  open question is how pacing's time jumps starve TOTK's lower-priority
  workers when pollers keep their priority. TOTK's pollers yield with
  `SleepThread(-1)` and sleep 20 us / 15 ms between bursts.
  `voland-cli --pacing` paces the CLI, but the CLI does not wait wall time
  between idle slices.
- Paced native A/B (`voland-cli --pacing`, 4 wall minutes). With the old
  rule TOTK reaches 3D (166 shaders) by 178 s virtual. With priority first
  it presents ~20x more often (19723 vs 924 binder transactions) and reads
  less data. Its high-priority threads keep the one host thread busy at
  60 Hz, the lower-priority loaders get what is left, and under pacing
  idle time is no longer fast-forwarded to make up for it.
  - A faithful pick must charge a poller's spinning to its own guest core
    only. The two-level pick tried that and still stalled in the browser.
  - The run trace under pacing shows nothing deadlocked: TOTK's
    priority-56 background loaders run full slices of real parsing work.
    Faithful priorities simply let main run the loading screen at ~55 fps,
    as on its own Switch core. On one host thread that frame loop eats the
    CPU the loaders need, and loading crawls. The old rule throttled it by
    accident, demoting main as a "poller". The faithful fix is several host
    cores, which for TOTK waits on the multicore crash.

**Parallel cores use the per-core rule** (2026-10-25). With two or more host
cores the pick takes each guest core's leader by priority first (then
working before polling, then home core, round-robin). Among the leaders a
host core may run, working ones come before pollers. Serial keeps the
old pick.

- Tears of the Kingdom, three cores, 300k slices: 7 of 9 runs clean
  (~1430-1475 presents), 1 loader crash, 1 stall at boot. The stall was a
  CreateAndDeleteThread busy-polling `TryPeekLightMessageQueue` with no SVC,
  leading its core forever. Before: about 3 of 4 runs crashed.
- Silksong, Celeste, Mario Kart 8 and Animal Crossing on three cores: the
  same presents and CPU time within noise.

**Deterministic repro of the residual TOTK crash** (2026-10-25):
`VOLAND_SERIAL_ROTATE` now orders each core's threads like the parallel pick
(`leads_core`, priority first). `VOLAND_BUDGET_JITTER=3
VOLAND_SERIAL_ROTATE=3 voland-cli ... --host-cores 0` crashes identically at
slice 577966: CreateAndDeleteThread in `RelocationTable::Relocate` with a
null object (sdk+0x7d934 reading 0x4). Seed 0 runs clean to 900k slices.

**`VOLAND_HOLD_CORE`** (2026-10-26, on by default; `=0` turns it off): a thread its budget
preempted stays first among its own guest core's equal priorities, as on
Horizon, where equal priorities never time-slice (a thread keeps its core
until it waits or yields; yields and wakes go to the back). Leaders of
different guest cores still take turns. With it the deterministic repro
(`JITTER=3 ROTATE=3`, and seed 7) runs clean to 700k slices (575-606
presents; without it: crash at 577966, 413 presents). On three host cores
6 of 7 runs were clean to 400k slices (~1800-1900 presents), 1 crashed
early (126k slices, the same null object) - about the old rate, so time
slicing explains the deterministic repro but not all of the parallel crash.
Higher-priority wakes still wait for the end of a slice on parallel cores
(Horizon preempts at once).

**The turn after a call** (2026-12-25, `VOLAND_HOLD_AFTER_SVC=0` turns it
off): every SVC ends a run, and until then only a spent budget kept the
turn, so a thread that signalled or unlocked lost its core to an equal
priority in the middle of what it was doing, which Horizon never does. Now
a run that ends with a call leaves the thread its turn unless it gave it up
during the run (`Sched_Thread.gave_way`): it blocked, yielded, or sent a
request to a service, whose answer the sender waits for on Horizon.

**Pollers that yield** sleep to the next device time while every other
thread waits, like short sleepers, and like them they poll on as soon as a
worker can run (`uncoalesce`): the GPU thread can wake one long before that
time.

**A thread leads one guest core** (2026-10-30). The per-core pick made a
runnable thread a candidate leader on every core in its affinity mask at
once. On Horizon it is queued on one core and only suggested on the
others. Hollow Knight froze about 25 s in on three host cores. A
priority-44 thread with a wide mask spun on `SleepThread`, waiting for a
lock held by a priority-49 thread pinned to core 1. The spinner led cores
0-2 between its yields, so the holder never led core 1, and two host cores
sat idle. This was found once the browser enforced affinity (c6c0d2a).
Now a thread that leads several cores keeps one: a core nobody else could
lead, or else its ideal core. The other cores fall to their next best
thread (`spread_leaders`; parallel_test "a thread leads one guest core").

**Preemption disable in TLS** (2026-10-26, always on). TOTK's SDK
spinlocks raise the u16 at TLS+0x100 while held, and Horizon never
preempts a thread while it is nonzero: it sets TLS+0x102 and the thread
calls SynchronizePreemptionState (SVC 0x36) when its count is back to 0.
Voland preempted such threads at the end of a slice, so a spinlock holder
could be switched out with a better thread on its core spinning for the
lock (with immediate preemption, below, every early TOTK run stalled
that way). Now a slice that ends with the count nonzero lets the thread
run on, first on its core, and sets the flag; a wake does not stop it
either. tests/guest/preemptoff.s checks it at budgets down to 7 cycles.

**`VOLAND_PREEMPT`** (on by default again since 2026-12-08; `=0` turns it off): on parallel cores a woken thread better
than the one running as its guest core stops that run at once
(`CPU_Backend.request_stop`, within a block) instead of at the end of the
slice. TOTK with it and `VOLAND_HOLD_CORE`: 138-174 presents per 100k
slices vs 100-142 without.

**Hold on by default, immediate preemption opt-in again** (2026-10-26).
Both went on by default first; in the browser (JIT backend, three cores)
Tears of the Kingdom then crashed in 2 of 4 150-s runs, early (null
loads in game code), and in 0 of 3 with only `VOLAND_PREEMPT` off, at the
same 7.5-7.7 fps. The native A/B below, on the interpreter, had shown
nothing. Hold stays on. A/B on three host cores, 200k slices,
defaults vs `VOLAND_HOLD_CORE=0 VOLAND_PREEMPT=0`: Hollow Knight 65601 vs
64682 draws, Animal Crossing and Smash both run on, Mario Kart 8 stops at
the same pre-existing fault (slice ~62k, no input) in both modes. Celeste
and Silksong first looked starved (332 vs 4031 draws), but repeat runs of
the old mode land on the same 332: whether a load finishes inside the
window varies run to run, not by mode.

**Immediate preemption on by default again** (2026-12-08). The October
crashes predate later multicore fixes (47898f8, a fence drops another
core's stale translations - TOTK's loader crash; 6739141; 9fc882f), and
two thread dumps 20 s apart in Gerudo showed why it matters: two
low-priority threads (prio 53 and 54, pinned to cores 1 and 2) ran 32% of
the guest cycles, more than any of the prio-44 workers sharing their
cores, which waited for their runs to end. Mac mini, browser, three cores,
20-s measures in play, default vs `?env=VOLAND_PREEMPT=1`, alternating:
TOTK Gerudo 13.18/13.26/13.47 vs 13.97/13.96/13.87 fps, Rito
15.92/15.77/15.76 vs 16.18/16.17/16.05; Mario Kart 8 race 51.11/51.16 vs
53.36/52.80 (frame gaps over 50 ms 7/4 vs 3/2); Super Mario Odyssey New
Donk City 56.02 vs 56.24 (same). No crash in 20 runs with it, 16 of them
TOTK boots (10 a crash soak, Gerudo and Zora). The `[parallel]` report
counts them (`preemptions N (deferred M)`): 700-880 a second in Gerudo.

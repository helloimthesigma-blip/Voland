/**
 * Parallel guest threads (docs/PARALLEL.md): an opt-in scheduler mode in
 * which guest threads run on several host threads ("cores") at once.
 *
 * The calling thread (the CPU worker on the web, the CLI's main thread)
 * becomes the driver: per slice it opens the scheduler to the cores,
 * then waits - serving host calls the cores cannot make themselves
 * (parallel_on_driver) - until every core is done with the slice. No
 * guest code runs between slices, so everything outside
 * emulator_run_slice keeps its serial meaning.
 *
 * One kernel lock guards the scheduler and all of HLE: cores take it to
 * pick and account runs, and every SVC runs under it
 * (scheduler_kernel_enter/exit). backend->run itself runs unlocked.
 *
 * With one core the result is bit-identical to serial mode: the core
 * makes exactly the serial scheduler's single run per slice.
 */
#ifndef SWITCH_HLE_KERNEL_PARALLEL_H
#define SWITCH_HLE_KERNEL_PARALLEL_H

#include <stdbool.h>
#include <stdint.h>

#include "cpu/cpu.h"
#include "hle/kernel/scheduler.h"

/* The Switch gives an application three cores; a fourth is allowed for
 * experiments. */
#define PARALLEL_MAX_CORES 4u

/* Host stack of each core thread: SVC handlers run on it. */
#define PARALLEL_CORE_STACK_BYTES (4u * 1024u * 1024u)

/* Whether this build can run cores on host threads at all. */
bool parallel_supported(void);

/* Starts `cores` (1..PARALLEL_MAX_CORES) core threads for `sched` and
 * attaches them (sched->parallel). NULL if threads are unavailable. */
Parallel *parallel_create(Scheduler *sched, const CPU_Backend *backend, uint32_t cores);

/* Joins the core threads and detaches from the scheduler. Must not be
 * called from inside a slice. */
void parallel_destroy(Parallel *p);

uint32_t parallel_core_count(const Parallel *p);

/* What the cores did, for measuring (docs/PARALLEL.md "Measuring"). */
typedef struct Parallel_Stats {
  uint64_t slices;         /* slices that opened (something was runnable) */
  uint64_t cycles;         /* guest cycles, summed over cores */
  uint64_t span;           /* per slice the busiest core's cycles, summed */
  uint64_t shared_slices;  /* slices in which two or more cores ran */
  uint64_t burst_stops;    /* runs ended early at a free-running burst's end */
} Parallel_Stats;
Parallel_Stats parallel_stats(const Parallel *p);

/* One slice: every core runs guest threads for up to `budget` cycles.
 * Called by the driver; returns like scheduler_tick (RAN, IDLE, ...). */
Scheduler_Status parallel_tick(Parallel *p, uint64_t budget);

/* Free-running mode (docs/PARALLEL.md "Free-running mode"): the cores run
 * without slices for about `host_ns` of host time, updating devices
 * through the hook as they come due; then they are paused and parked.
 * Returns RAN, or EXITED / DEADLOCK / CRASHED if the run stopped. */
Scheduler_Status parallel_run_for(Parallel *p, uint64_t host_ns, uint64_t budget);
void parallel_set_device_hook(Parallel *p, void (*devices)(void *ctx), void *ctx);
/* Free-running mode: the emulator's wall-clock pacing (the device hook's
 * ctx), called by a core at the idle step - no guest code running, the
 * kernel lock held - so virtual time follows the wall clock within a
 * burst, not only at its start. Without it, idle cores held at the pacing
 * limit wait for the next burst and a due vsync comes up to a burst late. */
void parallel_set_pace_hook(Parallel *p, void (*pace)(void *ctx));
/* Diagnostics (VOLAND_WATCH_WORD): called after every guest run on any
 * core, under the kernel lock, with the device hook's ctx and the index
 * of the thread that ran. NULL = off. */
void parallel_set_run_hook(Parallel *p, void (*ran)(void *ctx, uint32_t thread));

/* Save states, between runs: returns once no core is still on its way to
 * its parking place, so the caller may read or replace the machine. */
void parallel_settle(Parallel *p);
/* The scheduler (and all it schedules) was replaced by a saved one while
 * the cores were parked: re-attaches them and drops what they remember of
 * the old one. The core threads - and the code each has compiled - stay. */
void parallel_scheduler_replaced(Parallel *p);

/* scheduler_kernel_enter/exit in parallel mode. */
/* Diagnostics: the host's monotonic clock in ns, or 0 unless
 * VOLAND_READY_STATS=1 (read once; each read is a call out to JS in the
 * browser). */
uint64_t parallel_ready_stats_ns(void);

void parallel_kernel_enter(Parallel *p, const CPU_State *state);
void parallel_kernel_exit(Parallel *p);
/* GPU work (scheduler.h scheduler_gpu_*). */
void parallel_gpu_lock(Parallel *p);
void parallel_gpu_unlock(Parallel *p);
void parallel_gpu_begin(Parallel *p, Kernel_Suspend *saved);
void parallel_gpu_end(Parallel *p, const Kernel_Suspend *saved);

/* Runs fn(ctx) on the driver thread and returns when it is done: for host
 * hooks that only work there (the web CPU worker's JS objects). From the
 * driver itself, or with no parallel scheduler active, calls fn directly. */
void parallel_on_driver(void (*fn)(void *ctx), void *ctx);

/* Called after each periodic timing report (every 10 s of host time,
 * from the driver): e.g. the JIT's own counters. */
void parallel_set_report_hook(Parallel *p, void (*hook)(void));

/* True on a core thread. */
bool parallel_on_core_thread(void);

/* Diagnostics: one log line per core - what it is doing, and the guest
 * thread and pc of a run in progress. Read without the kernel lock (a
 * stuck core may hold it); the driver logs it when cores take seconds to
 * park, and the [threads] dump ends with it. */
void parallel_log_cores(const Parallel *p);

#endif /* SWITCH_HLE_KERNEL_PARALLEL_H */

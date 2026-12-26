/**
 * Parallel guest threads. See parallel.h and docs/PARALLEL.md.
 */
#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 */
#include "hle/kernel/parallel.h"

#include "common/log.h"
#include "common/timeline.h"
#include "common/workers.h"

#if (defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)) || defined(_WIN32)
#define PARALLEL_THREADS 0
#else
#define PARALLEL_THREADS 1
#endif

#if !PARALLEL_THREADS

bool parallel_supported(void) { return false; }
Parallel *parallel_create(Scheduler *sched, const CPU_Backend *backend, uint32_t cores) {
  (void)sched;
  (void)backend;
  (void)cores;
  return NULL;
}
void parallel_destroy(Parallel *p) { (void)p; }
uint32_t parallel_core_count(const Parallel *p) {
  (void)p;
  return 0;
}
Parallel_Stats parallel_stats(const Parallel *p) {
  (void)p;
  const Parallel_Stats none = {0, 0, 0, 0, 0};
  return none;
}
uint64_t parallel_ready_stats_ns(void) { return 0; }
#ifdef __EMSCRIPTEN__
/* The driver is Emscripten's main runtime thread (the CPU worker), and
 * every syscall a core makes - a log line's write to stderr - is proxied
 * to it synchronously. Its queue only runs when asked: wait in short
 * steps and drain it between them, or the first log line deadlocks. */
#define PARALLEL_DRIVER_POLL_NS 1000000l
#define NS_PER_SECOND 1000000000l
static void wait_on_channel(Parallel *p) {
  struct timespec until;
  clock_gettime(CLOCK_REALTIME, &until);
  until.tv_nsec += PARALLEL_DRIVER_POLL_NS;
  if (until.tv_nsec >= NS_PER_SECOND) {
    until.tv_sec++;
    until.tv_nsec -= NS_PER_SECOND;
  }
  (void)pthread_cond_timedwait(&p->channel_cv, &p->channel, &until);
  pthread_mutex_unlock(&p->channel);
  emscripten_current_thread_process_queued_calls();
  pthread_mutex_lock(&p->channel);
}
#else
static void wait_on_channel(Parallel *p) { pthread_cond_wait(&p->channel_cv, &p->channel); }
#endif

Scheduler_Status parallel_tick(Parallel *p, uint64_t budget) {
  (void)p;
  (void)budget;
  return SCHEDULER_DEADLOCK;
}
void parallel_kernel_enter(Parallel *p, const CPU_State *state) {
  (void)p;
  (void)state;
}
void parallel_kernel_exit(Parallel *p) { (void)p; }
void parallel_gpu_lock(Parallel *p) { (void)p; }
void parallel_gpu_unlock(Parallel *p) { (void)p; }
void parallel_gpu_begin(Parallel *p, Kernel_Suspend *saved) {
  (void)p;
  (void)saved;
}
void parallel_gpu_end(Parallel *p, const Kernel_Suspend *saved) {
  (void)p;
  (void)saved;
}
void parallel_settle(Parallel *p) { (void)p; }
void parallel_scheduler_replaced(Parallel *p) { (void)p; }
void parallel_on_driver(void (*fn)(void *ctx), void *ctx) { fn(ctx); }
void parallel_set_report_hook(Parallel *p, void (*hook)(void)) {
  (void)p;
  (void)hook;
}
void parallel_set_device_hook(Parallel *p, void (*devices)(void *ctx), void *ctx) {
  (void)p;
  (void)devices;
  (void)ctx;
}
void parallel_set_pace_hook(Parallel *p, void (*pace)(void *ctx)) {
  (void)p;
  (void)pace;
}
void parallel_set_run_hook(Parallel *p, void (*ran)(void *ctx, uint32_t thread)) {
  (void)p;
  (void)ran;
}
Scheduler_Status parallel_run_for(Parallel *p, uint64_t host_ns, uint64_t budget) {
  (void)p;
  (void)host_ns;
  (void)budget;
  return SCHEDULER_DEADLOCK;
}
bool parallel_on_core_thread(void) { return false; }
void parallel_log_cores(const Parallel *p) { (void)p; }

#else

#include "common/assert.h"

#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __EMSCRIPTEN__
#include <emscripten/threading.h>
#endif

/* Where a core's host time goes (docs/PARALLEL.md "Measuring"). Written
 * by the core, read racily by the driver's periodic report. */
typedef struct Core_Time {
  uint64_t run_ns;          /* inside backend->run (sampled: PARALLEL_RUN_SAMPLE) */
  uint64_t runs;
  uint64_t lock_ns;         /* acquiring the kernel lock between runs */
  uint64_t svc_lock_ns;     /* acquiring it for an SVC */
  uint64_t idle_ns;         /* waiting for a thread to pick within a slice */
  uint64_t park_ns;         /* waiting for the next slice */
} Core_Time;

typedef struct Core {
  Parallel *parallel;
  uint32_t index;
  pthread_t thread;
  int32_t running;          /* scheduler index of the thread in run(), -1 */
  Core_Time time;
  uint64_t stall_rng;       /* VOLAND_CORE_STALL's draws */
  uint64_t nudged;          /* Scheduler.run_counter + 1 at its last "runnable elsewhere" broadcast */
  const char *where;        /* what it is doing (core_at; diagnostics: parallel_log_cores) */
  int32_t timeline_last;    /* the thread its last TIMELINE_RUN named, -1 = idle (TIMELINE_IDLE) */
  bool quit;                /* leave core_main (parallel_destroy, one core at a time) */
} Core;

/* A host call waiting for the driver. */
typedef struct Host_Call {
  void (*fn)(void *ctx);
  void *ctx;
  bool done;
} Host_Call;

struct Parallel {
  Scheduler *sched;
  const CPU_Backend *backend;

  pthread_mutex_t kernel;   /* the kernel lock: scheduler, HLE, and the fields below */
  pthread_mutex_t gpu;      /* the GPU lock (scheduler_gpu_*): taken after `kernel`, never before */
  pthread_cond_t core_cv;   /* to cores: a slice opened, a run ended, a thread may have woken, quit */
  uint64_t slice;           /* generation; a new value opens a slice */
  uint64_t budget;          /* cycles per core in this slice */
  uint32_t busy;            /* cores inside backend->run */
  uint32_t working;         /* cores not yet done with this slice */
  uint32_t under_budget;    /* cores still working within their budget this slice */
  bool quit;
  int32_t saved_current;    /* `current` around the SVC holding the lock */

  pthread_mutex_t channel;  /* driver <-> cores: slice end and host calls */
  pthread_cond_t channel_cv;
  bool slice_done;
  Host_Call *call;          /* pending host call, or NULL */

  uint64_t slice_max;       /* this slice: the busiest core's cycles */
  uint32_t slice_cores;     /* this slice: cores that ran something */
  Parallel_Stats stats;

  uint32_t core_count;
  Core cores[PARALLEL_MAX_CORES];

  /* The periodic report (driver): time since the last one, per core. */
  uint64_t driver_wait_ns;
  uint64_t report_at_ns;
  Core_Time reported[PARALLEL_MAX_CORES];
  uint64_t reported_driver_wait_ns, reported_slices;
  /* Latencies: slice opened -> a core's first pick, and last core done ->
   * the next slice opened (driver wake, device updates, the caller's loop). */
  uint64_t slice_open_ns, slice_done_ns;
  uint64_t core_wake_ns, core_wakes, turnaround_ns, turnarounds;
  uint64_t reported_core_wake_ns, reported_core_wakes, reported_turnaround_ns, reported_turnarounds;
  uint64_t reported_preemptions, reported_preemptions_deferred; /* Scheduler counters at the last report */
  void (*report_hook)(void);

  /* Free-running mode (docs/PARALLEL.md "Free-running mode"). */
  void (*devices)(void *ctx);  /* the emulator's device updates, under the kernel lock */
  void *devices_ctx;
  void (*pace)(void *ctx);     /* the emulator's pacing (parallel_set_pace_hook), ctx = devices_ctx */
  Core *pacer;                 /* the idle core keeping time while others run (free-running), or NULL */
  void (*ran)(void *ctx, uint32_t thread); /* after every guest run (parallel_set_run_hook), ctx = devices_ctx */
  uint64_t free_gen;           /* a new value starts a free run */
  bool free_running;           /* cores keep running; cleared to pause them */
  uint32_t free_active;        /* cores in the free run, not yet parked */
  bool free_parked;            /* every core has parked (under `channel`) */
  Scheduler_Status free_status; /* RAN, or why the run stopped (EXITED, DEADLOCK) */
};

#define PARALLEL_REPORT_NS 10000000000ull /* every 10 s of host time */

/* One run in this many is timed and counts for all of them: a host clock
 * read is a call out to JS in the browser, and a pair per run was ~5% of
 * Tears of the Kingdom's busy time (a run ends at every SVC). */
#define PARALLEL_RUN_SAMPLE 16u

static uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

uint64_t parallel_ready_stats_ns(void) {
  static int on = -1;
  if (on < 0) on = getenv("VOLAND_READY_STATS") && atoi(getenv("VOLAND_READY_STATS")) != 0;
  return on ? now_ns() : 0;
}

/* A thread a core is about to run: the wait since its wake-up, if timed. */
static void note_ready_wait(Sched_Thread *thread) {
  if (!thread->ready_since_ns) return;
  /* In the browser each worker's monotonic clock has its own origin, a
   * few us apart: a wake-up stamped on another core can read as later. */
  const uint64_t now = now_ns();
  const uint64_t waited = now > thread->ready_since_ns ? now - thread->ready_since_ns : 0;
  thread->ready_since_ns = 0;
  thread->ready_wait_ns += waited;
  if (waited > thread->ready_wait_max_ns) thread->ready_wait_max_ns = waited;
  thread->readies++;
}

/* Takes the kernel lock, adding the wait to *waited. */
static void lock_kernel(Parallel *p, uint64_t *waited) {
  if (pthread_mutex_trylock(&p->kernel) == 0) return;
  const uint64_t t0 = now_ns();
  pthread_mutex_lock(&p->kernel);
  *waited += now_ns() - t0;
}

static void wait_core_cv(Parallel *p, uint64_t *waited) {
  const uint64_t t0 = now_ns();
  pthread_cond_wait(&p->core_cv, &p->kernel);
  *waited += now_ns() - t0;
}

/* An idle core held at the pacing limit looks at the wall clock again this
 * often (free-running mode, parallel_set_pace_hook): a vsync is late by
 * at most this much rather than by up to a burst. */
#define PARALLEL_PACE_POLL_NS 1000000l
#define PARALLEL_NS_PER_SECOND 1000000000l

static void wait_core_cv_paced(Parallel *p, uint64_t *waited) {
  const uint64_t t0 = now_ns();
  struct timespec until;
  clock_gettime(CLOCK_REALTIME, &until);
  until.tv_nsec += PARALLEL_PACE_POLL_NS;
  if (until.tv_nsec >= PARALLEL_NS_PER_SECOND) {
    until.tv_sec++;
    until.tv_nsec -= PARALLEL_NS_PER_SECOND;
  }
  (void)pthread_cond_timedwait(&p->core_cv, &p->kernel, &until);
  *waited += now_ns() - t0;
}

static _Thread_local Core *t_core;

/* Where core `c` is (a static string; read without the lock by
 * parallel_log_cores, so a stuck core can be named). */
static void core_at(Core *c, const char *where) { __atomic_store_n(&c->where, where, __ATOMIC_RELAXED); }
static Parallel *g_parallel; /* the attached scheduler, for parallel_on_driver */

bool parallel_supported(void) { return true; }

uint32_t parallel_core_count(const Parallel *p) { return p ? p->core_count : 0; }

bool parallel_on_core_thread(void) { return t_core != NULL; }

Parallel_Stats parallel_stats(const Parallel *p) { return p->stats; }

/* A core is done with the slice, having run `used` cycles. */
static void finish_slice(Parallel *p, uint64_t used) {
  p->stats.cycles += used;
  if (used > p->slice_max) p->slice_max = used;
  if (used) p->slice_cores++;
  if (--p->working != 0) return;
  p->stats.slices++;
  p->stats.span += p->slice_max;
  if (p->slice_cores >= 2u) p->stats.shared_slices++;
  p->slice_done_ns = now_ns();
  pthread_mutex_lock(&p->channel);
  p->slice_done = true;
  pthread_cond_broadcast(&p->channel_cv);
  pthread_mutex_unlock(&p->channel);
}

/* One core's share of a slice; returns its cycles. Called and returns
 * with the kernel lock.
 * A core keeps picking threads while another core is still running (it
 * would only wait otherwise) and its cycles last; alone, it makes exactly
 * one run, which is what makes one core equal serial mode. */
static uint64_t run_slice_on_core(Parallel *p, Core *core) {
  Scheduler *sched = p->sched;
  const CPU_Backend *backend = p->backend;
  uint64_t used = 0;
  bool ran = false, counted = true; /* counted in under_budget */
  for (;;) {
    if (counted && used >= p->budget) {
      counted = false;
      p->under_budget--;
    }
    /* Past its budget a core keeps picking while another core is still
     * within its own: the slice cannot end before that one does, and a
     * core waiting at the barrier would only park. Bounded - the
     * under-budget cores finish by their budgets. */
    const bool done = sched->process_crashed || sched->process_exited ||
                      (ran && (p->busy == 0 || (used >= p->budget && p->under_budget == 0)));
    if (done) {
      if (counted) p->under_budget--;
      return used;
    }
    scheduler_expire_timeouts(sched);
    const int32_t index = scheduler_pick_for_core(sched, core->index);
    if (index < 0) {
      /* Idle, it no longer holds the slice open for cores past their
       * budget (they would otherwise keep each other and it waiting). */
      if (counted) {
        counted = false;
        p->under_budget--;
      }
      if (p->busy == 0) return used; /* nothing can change until the next slice */
      wait_core_cv(p, &core->time.idle_ns);
      continue;
    }
    Sched_Thread *thread = &sched->threads[index];
    note_ready_wait(thread);
    thread->on_core = true;
    thread->last_core = core->index;
    thread->work_epoch_seen = sched->work_epoch;
    core->running = index;
    p->busy++;
    const uint64_t start_ticks = sched->ticks;
    backend->set_sys_reg(thread->thread.cpu_state, CPU_SYSREG_CNTVCT_EL0, start_ticks);
    pthread_mutex_unlock(&p->kernel);

    const bool timed = core->time.runs++ % PARALLEL_RUN_SAMPLE == 0;
    const uint64_t run_start = timed ? now_ns() : 0;
    /* Within budget: what is left of it; past it: one more budget's worth
     * at most per run (the next check decides whether to go on). */
    const CPU_ExitReason exit_reason =
        backend->run(thread->thread.cpu_state, used < p->budget ? p->budget - used : p->budget);
    if (timed) {
      const uint64_t ran_ns = (now_ns() - run_start) * PARALLEL_RUN_SAMPLE;
      core->time.run_ns += ran_ns;
      thread->run_ns += ran_ns;
    }

    lock_kernel(p, &core->time.lock_ns);
    if (p->ran) p->ran(p->devices_ctx, (uint32_t)(thread - sched->threads));
    p->busy--;
    core->running = -1;
    thread->on_core = false;
    scheduler_wake_off_core_waiters(sched, thread);
    used += backend->get_cycles_consumed(thread->thread.cpu_state);
    ran = true;
    (void)scheduler_finish_run(sched, backend, thread, start_ticks, exit_reason);
    pthread_cond_broadcast(&p->core_cv); /* its thread is free again; idle cores re-check */
  }
}

/* Wakes the driver if the run stops (under the kernel lock). */
static void stop_free_run(Parallel *p, Scheduler_Status status) {
  if (p->free_status == SCHEDULER_RAN) p->free_status = status;
  pthread_mutex_lock(&p->channel);
  pthread_cond_broadcast(&p->channel_cv);
  pthread_mutex_unlock(&p->channel);
}

/* Free-running: pick, run, account, repeat until the driver pauses the
 * run. Devices update on whichever core finds them due; with nothing
 * runnable anywhere, that core takes the serial idle step (a time jump to
 * the next wake). Called and returns with the kernel lock. */
/* VOLAND_CORE_STALL=ONE_IN:US (diagnostics): after a run, one time in
 * ONE_IN the host thread sleeps US microseconds with its guest thread
 * still on the core - as when the host OS takes the core away (a browser
 * tab shares the machine with the GPU process and the renderer). Guest
 * time goes on on the other cores meanwhile. */
static void host_stall(Core *core) {
  static int parsed;
  static uint32_t one_in;
  static long stall_us;
  if (!parsed) {
    const char *spec = getenv("VOLAND_CORE_STALL");
    char *end = NULL;
    one_in = spec ? (uint32_t)strtoul(spec, &end, 0) : 0u;
    stall_us = end && *end == ':' ? strtol(end + 1, NULL, 0) : 0;
    parsed = 1;
  }
  if (!one_in || stall_us <= 0) return;
  core->stall_rng = core->stall_rng * 6364136223846793005ull + 1442695040888963407ull + core->index;
  if ((core->stall_rng >> 33) % one_in) return;
  const struct timespec pause = {stall_us / 1000000L, (stall_us % 1000000L) * 1000L};
  nanosleep(&pause, NULL);
}

/* Whether the GPU thread poked the devices (Scheduler.device_poke), clearing it. */
static bool devices_poked(Scheduler *sched) {
  return __atomic_load_n(&sched->device_poke, __ATOMIC_RELAXED) && __atomic_exchange_n(&sched->device_poke, 0u, __ATOMIC_ACQ_REL);
}

/* Core `core` stops keeping time for the others (run_free_on_core): an idle
 * core takes over. */
static void leave_pacing(Parallel *p, Core *core) {
  if (p->pacer != core) return;
  p->pacer = NULL;
  pthread_cond_broadcast(&p->core_cv);
}

static void run_free_on_core(Parallel *p, Core *core) {
  Scheduler *sched = p->sched;
  const CPU_Backend *backend = p->backend;
  while (p->free_running && !p->quit) {
    core_at(core, "pick");
    if (sched->process_crashed || sched->process_exited) {
      stop_free_run(p, sched->process_crashed ? SCHEDULER_CRASHED : SCHEDULER_EXITED);
      wait_core_cv(p, &core->time.park_ns);
      continue;
    }
    scheduler_expire_timeouts(sched);
    const int32_t index = scheduler_pick_for_core(sched, core->index);
    if (index < 0) {
      if (core->timeline_last != -1) {
        core->timeline_last = -1;
        timeline_note(TIMELINE_IDLE, core->index, 0);
      }
      if (scheduler_pick(sched) >= 0) {
        /* Runnable, but only on another core (affinity): make sure that
         * one is looking, then wait. Once per run that ended (each end
         * broadcasts anyway): with that core busy, two idle cores
         * otherwise woke each other forever - a quarter of a host core
         * each while Celeste loaded, all futex wakes, clock reads and
         * picks. */
        if (core->nudged != sched->run_counter + 1u) {
          core->nudged = sched->run_counter + 1u;
          pthread_cond_broadcast(&p->core_cv);
        }
        leave_pacing(p, core);
        core_at(core, "idle (runnable elsewhere)");
        wait_core_cv(p, &core->time.idle_ns);
        continue;
      }
      if (p->busy == 0 && p->free_status == SCHEDULER_RAN) {
        /* Nothing runnable anywhere: virtual time up to the wall clock,
         * the serial idle step, then devices. */
        leave_pacing(p, core);
        core_at(core, "pace");
        if (p->pace) p->pace(p->devices_ctx);
        core_at(core, "idle step");
        const uint64_t before = sched->ticks;
        const Scheduler_Status idle = scheduler_idle(sched);
        if (idle == SCHEDULER_EXITED || idle == SCHEDULER_DEADLOCK) {
          stop_free_run(p, idle);
          continue;
        }
        if (p->devices && (sched->ticks >= sched->device_wake_at || devices_poked(sched))) p->devices(p->devices_ctx);
        pthread_cond_broadcast(&p->core_cv);
        /* Held at the pacing limit (wall time): wait for work, or until the
         * wall clock has moved on (with a pace hook) or the burst ends,
         * instead of spinning on the lock. */
        if (sched->ticks == before && scheduler_pick(sched) < 0) {
          core_at(core, "idle (paced)");
          if (p->pace) wait_core_cv_paced(p, &core->time.idle_ns);
          else wait_core_cv(p, &core->time.idle_ns);
        }
        continue;
      }
      /* Other cores are running: virtual time still follows the wall clock
       * here, and devices due meanwhile are updated, every
       * PARALLEL_PACE_POLL_NS. A busy core moves time only when its run
       * ends, so a vsync (and the framebuffer it releases) used to wait
       * for that: Super Mario Odyssey's Tostarena handled 70-75% of its
       * vsyncs over 2 ms late, 8 ms on average, up to 26. */
      if (p->pace && (!p->pacer || p->pacer == core)) {
        p->pacer = core; /* one is enough; the others wait as before */
        core_at(core, "idle (pacing)");
        p->pace(p->devices_ctx);
        if (p->devices && (sched->ticks >= sched->device_wake_at || devices_poked(sched))) {
          p->devices(p->devices_ctx);
          pthread_cond_broadcast(&p->core_cv);
        }
        if (scheduler_pick(sched) < 0) wait_core_cv_paced(p, &core->time.idle_ns);
        continue;
      }
      core_at(core, "idle");
      wait_core_cv(p, &core->time.idle_ns);
      continue;
    }
    leave_pacing(p, core);
    Sched_Thread *thread = &sched->threads[index];
    note_ready_wait(thread);
    if (core->timeline_last != index) {
      core->timeline_last = index;
      timeline_note(TIMELINE_RUN, core->index, (uint32_t)index);
    }
    thread->on_core = true;
    thread->last_core = core->index;
    thread->work_epoch_seen = sched->work_epoch;
    core->running = index;
    p->busy++;
    const uint64_t start_ticks = sched->ticks;
    backend->set_sys_reg(thread->thread.cpu_state, CPU_SYSREG_CNTVCT_EL0, start_ticks);
    pthread_mutex_unlock(&p->kernel);

    const bool timed = core->time.runs++ % PARALLEL_RUN_SAMPLE == 0;
    const uint64_t run_start = timed ? now_ns() : 0;
    core_at(core, "run");
    const CPU_ExitReason exit_reason = backend->run(thread->thread.cpu_state, p->budget);
    if (timed) {
      const uint64_t ran_ns = (now_ns() - run_start) * PARALLEL_RUN_SAMPLE;
      core->time.run_ns += ran_ns;
      thread->run_ns += ran_ns;
    }
    host_stall(core);

    core_at(core, "lock after run");
    lock_kernel(p, &core->time.lock_ns);
    core_at(core, "finish run");
    if (p->ran) p->ran(p->devices_ctx, (uint32_t)(thread - sched->threads));
    p->busy--;
    core->running = -1;
    thread->on_core = false;
    scheduler_wake_off_core_waiters(sched, thread);
    p->stats.cycles += backend->get_cycles_consumed(thread->thread.cpu_state);
    (void)scheduler_finish_run(sched, backend, thread, start_ticks, exit_reason);
    if (p->devices && (sched->ticks >= sched->device_wake_at || devices_poked(sched))) p->devices(p->devices_ctx);
    pthread_cond_broadcast(&p->core_cv);
  }
}

static void *core_main(void *arg) {
  Core *core = (Core *)arg;
  Parallel *p = core->parallel;
  t_core = core;
  workers_raise_priority();
  uint64_t seen = 0, seen_free = 0;
  pthread_mutex_lock(&p->kernel);
  for (;;) {
    core_at(core, "parked");
    while (p->slice == seen && p->free_gen == seen_free && !core->quit) wait_core_cv(p, &core->time.park_ns);
    if (core->quit) break;
    if (p->free_gen != seen_free) {
      seen_free = p->free_gen;
      run_free_on_core(p, core);
      if (--p->free_active == 0) {
        pthread_mutex_lock(&p->channel);
        p->free_parked = true;
        pthread_cond_broadcast(&p->channel_cv);
        pthread_mutex_unlock(&p->channel);
      }
      continue;
    }
    seen = p->slice;
    p->core_wake_ns += now_ns() - p->slice_open_ns;
    p->core_wakes++;
    finish_slice(p, run_slice_on_core(p, core));
  }
  pthread_mutex_unlock(&p->kernel);
  t_core = NULL;
  return NULL;
}

Parallel *parallel_create(Scheduler *sched, const CPU_Backend *backend, uint32_t cores) {
  if (!sched || !backend || cores < 1u || g_parallel) return NULL;
  if (cores > PARALLEL_MAX_CORES) cores = PARALLEL_MAX_CORES;
  Parallel *p = (Parallel *)calloc(1, sizeof(*p)); /* once, when the mode is switched on */
  if (!p) return NULL;
  p->sched = sched;
  p->backend = backend;
  pthread_mutex_init(&p->kernel, NULL);
  pthread_mutex_init(&p->gpu, NULL);
  pthread_cond_init(&p->core_cv, NULL);
  pthread_mutex_init(&p->channel, NULL);
  pthread_cond_init(&p->channel_cv, NULL);
  pthread_attr_t attr;
  pthread_attr_init(&attr);
  pthread_attr_setstacksize(&attr, PARALLEL_CORE_STACK_BYTES);
  for (uint32_t i = 0; i < cores; i++) {
    Core *core = &p->cores[i];
    core->parallel = p;
    core->index = i;
    core->running = -1;
    if (pthread_create(&core->thread, &attr, core_main, core) != 0) break;
    p->core_count++;
  }
  pthread_attr_destroy(&attr);
  if (p->core_count == 0) {
    parallel_destroy(p);
    return NULL;
  }
  sched->parallel = p;
  sched->host_cores = p->core_count;
  g_parallel = p;
  log_info("[parallel] %u guest core thread(s)", p->core_count);
  return p;
}

/* The cores leave one at a time: each exit takes the C library's thread
 * list lock, and under Node (Emscripten 6.0.10) three exiting at once
 * stalled about 1 run in 50 of parallel_test - one core waiting on that
 * lock in its exit for good, the driver in pthread_join (inspector stacks,
 * 2026-11-28; docs/PARALLEL.md). */
void parallel_destroy(Parallel *p) {
  if (!p) return;
  pthread_mutex_lock(&p->kernel);
  p->quit = true;
  pthread_mutex_unlock(&p->kernel);
  for (uint32_t i = 0; i < p->core_count; i++) {
    pthread_mutex_lock(&p->kernel);
    p->cores[i].quit = true;
    pthread_cond_broadcast(&p->core_cv);
    pthread_mutex_unlock(&p->kernel);
    pthread_join(p->cores[i].thread, NULL);
  }
  if (p->sched && p->sched->parallel == p) {
    p->sched->parallel = NULL;
    p->sched->host_cores = 0;
  }
  if (g_parallel == p) g_parallel = NULL;
  pthread_cond_destroy(&p->channel_cv);
  pthread_mutex_destroy(&p->channel);
  pthread_cond_destroy(&p->core_cv);
  pthread_mutex_destroy(&p->kernel);
  pthread_mutex_destroy(&p->gpu);
  free(p);
}

#ifdef __EMSCRIPTEN__
/* The driver is Emscripten's main runtime thread (the CPU worker), and
 * every syscall a core makes - a log line's write to stderr - is proxied
 * to it synchronously. Its queue only runs when asked: wait in short
 * steps and drain it between them, or the first log line deadlocks. */
#define PARALLEL_DRIVER_POLL_NS 1000000l
#define NS_PER_SECOND 1000000000l
static void wait_on_channel(Parallel *p) {
  struct timespec until;
  clock_gettime(CLOCK_REALTIME, &until);
  until.tv_nsec += PARALLEL_DRIVER_POLL_NS;
  if (until.tv_nsec >= NS_PER_SECOND) {
    until.tv_sec++;
    until.tv_nsec -= NS_PER_SECOND;
  }
  (void)pthread_cond_timedwait(&p->channel_cv, &p->channel, &until);
  pthread_mutex_unlock(&p->channel);
  emscripten_current_thread_process_queued_calls();
  pthread_mutex_lock(&p->channel);
}
#else
static void wait_on_channel(Parallel *p) { pthread_cond_wait(&p->channel_cv, &p->channel); }
#endif

/* wait_on_channel, but back by `deadline` (now_ns; 0 = none): nothing
 * signals the channel when a free-running burst's time is up. */
static void wait_on_channel_until(Parallel *p, uint64_t deadline) {
#ifdef __EMSCRIPTEN__
  (void)deadline; /* the wait is in short steps already */
  wait_on_channel(p);
#else
  if (!deadline) {
    wait_on_channel(p);
    return;
  }
  const uint64_t now = now_ns();
  if (now >= deadline) return;
  const uint64_t left = deadline - now;
  struct timespec until;
  clock_gettime(CLOCK_REALTIME, &until);
  const uint64_t ns = (uint64_t)until.tv_nsec + left % 1000000000ull;
  until.tv_sec += (time_t)(left / 1000000000ull + ns / 1000000000ull);
  until.tv_nsec = (long)(ns % 1000000000ull);
  (void)pthread_cond_timedwait(&p->channel_cv, &p->channel, &until);
#endif
}

static uint32_t percent(uint64_t part, uint64_t whole) { return whole ? (uint32_t)(part * 100u / whole) : 0u; }

/* Every PARALLEL_REPORT_NS, one log line: per core, the share of host time
 * spent running guest code, waiting for the kernel lock (between runs /
 * for SVCs), idle within slices and parked between slices; the driver's
 * waiting share; slices per second. Then the report hook (the JIT's). */
static void report(Parallel *p) {
  const uint64_t now = now_ns();
  if (!p->report_at_ns) {
    p->report_at_ns = now;
    return;
  }
  const uint64_t elapsed = now - p->report_at_ns;
  if (elapsed < PARALLEL_REPORT_NS) return;
  char line[768];
  int at = snprintf(line, sizeof(line), "[parallel] %.1fs: driver waits %u%%, %llu slices/s;", (double)elapsed / 1e9,
                    percent(p->driver_wait_ns - p->reported_driver_wait_ns, elapsed),
                    (unsigned long long)((p->stats.slices - p->reported_slices) * 1000000000ull / elapsed));
  for (uint32_t i = 0; i < p->core_count && at > 0 && at < (int)sizeof(line); i++) {
    const Core_Time *t = &p->cores[i].time, *r = &p->reported[i];
    at += snprintf(line + at, sizeof(line) - (size_t)at, " core%u run %u%% lock %u%% svclock %u%% idle %u%% park %u%%;", i,
                   percent(t->run_ns - r->run_ns, elapsed), percent(t->lock_ns - r->lock_ns, elapsed),
                   percent(t->svc_lock_ns - r->svc_lock_ns, elapsed), percent(t->idle_ns - r->idle_ns, elapsed),
                   percent(t->park_ns - r->park_ns, elapsed));
    p->reported[i] = *t;
  }
  {
    const uint64_t wakes = p->core_wakes - p->reported_core_wakes, turns = p->turnarounds - p->reported_turnarounds;
    if (at > 0 && at < (int)sizeof(line)) {
      at += snprintf(line + at, sizeof(line) - (size_t)at, " core wake %llu us, turnaround %llu us",
                     (unsigned long long)(wakes ? (p->core_wake_ns - p->reported_core_wake_ns) / wakes / 1000u : 0u),
                     (unsigned long long)(turns ? (p->turnaround_ns - p->reported_turnaround_ns) / turns / 1000u : 0u));
    }
    p->reported_core_wake_ns = p->core_wake_ns;
    p->reported_core_wakes = p->core_wakes;
    p->reported_turnaround_ns = p->turnaround_ns;
    p->reported_turnarounds = p->turnarounds;
  }
  {
    /* Runs stopped for a better woken thread (VOLAND_PREEMPT, free
     * placement) and preemptions a disabled region deferred. */
    const uint64_t pre = __atomic_load_n(&p->sched->preemptions, __ATOMIC_RELAXED); /* written under the kernel lock */
    const uint64_t deferred = __atomic_load_n(&p->sched->preemptions_deferred, __ATOMIC_RELAXED);
    if (at > 0 && at < (int)sizeof(line)) {
      at += snprintf(line + at, sizeof(line) - (size_t)at, ", preemptions %llu (deferred %llu)",
                     (unsigned long long)(pre - p->reported_preemptions),
                     (unsigned long long)(deferred - p->reported_preemptions_deferred));
    }
    p->reported_preemptions = pre;
    p->reported_preemptions_deferred = deferred;
  }
  log_info("%s", line);
  p->reported_driver_wait_ns = p->driver_wait_ns;
  p->reported_slices = p->stats.slices;
  p->report_at_ns = now;
  if (p->report_hook) p->report_hook();
}

void parallel_set_report_hook(Parallel *p, void (*hook)(void)) { p->report_hook = hook; }

/* A driver wait this long (a slice, or cores parking) is logged, again
 * every as long, with each core's state (parallel_log_cores). */
#define PARALLEL_STALL_REPORT_NS 5000000000ull

Scheduler_Status parallel_tick(Parallel *p, uint64_t budget) {
  Scheduler *sched = p->sched;
  pthread_mutex_lock(&p->kernel);
  /* The serial scheduler's preamble, unchanged: with nothing runnable no
   * core is woken and time jumps exactly as in serial mode. */
  Scheduler_Status status = SCHEDULER_RAN;
  if (sched->process_crashed) status = SCHEDULER_CRASHED;
  else if (sched->process_exited) status = SCHEDULER_EXITED;
  else {
    scheduler_expire_timeouts(sched);
    if (scheduler_pick(sched) < 0) status = scheduler_idle(sched);
  }
  if (status != SCHEDULER_RAN) {
    pthread_mutex_unlock(&p->kernel);
    return status;
  }
  pthread_mutex_lock(&p->channel);
  p->slice_done = false;
  pthread_mutex_unlock(&p->channel);
  p->budget = budget;
  p->working = p->core_count;
  p->under_budget = p->core_count;
  p->slice_open_ns = now_ns();
  if (p->slice_done_ns) {
    p->turnaround_ns += p->slice_open_ns - p->slice_done_ns;
    p->turnarounds++;
  }
  p->slice_max = 0;
  p->slice_cores = 0;
  p->slice++;
  pthread_cond_broadcast(&p->core_cv);
  pthread_mutex_unlock(&p->kernel);

  /* Wait for the slice, serving host calls meanwhile (a wait this long
   * is logged with each core's state, as drive_until does). */
  const uint64_t wait_start = now_ns();
  uint64_t stall_at = wait_start + PARALLEL_STALL_REPORT_NS;
  uint32_t stalls = 0;
  pthread_mutex_lock(&p->channel);
  while (!p->slice_done) {
    if (p->call) {
      Host_Call *call = p->call;
      call->fn(call->ctx);
      call->done = true;
      p->call = NULL;
      pthread_cond_broadcast(&p->channel_cv);
      continue;
    }
    if (now_ns() >= stall_at) {
      log_warn("[parallel] the driver has waited %llu s for slice %llu: %u core(s) not done, %u under budget",
               (unsigned long long)(++stalls * PARALLEL_STALL_REPORT_NS / 1000000000ull), (unsigned long long)p->slice,
               __atomic_load_n(&p->working, __ATOMIC_RELAXED), __atomic_load_n(&p->under_budget, __ATOMIC_RELAXED));
      parallel_log_cores(p);
      stall_at += PARALLEL_STALL_REPORT_NS;
    }
    wait_on_channel_until(p, stall_at);
  }
  pthread_mutex_unlock(&p->channel);
  p->driver_wait_ns += now_ns() - wait_start;
  report(p);

  pthread_mutex_lock(&p->kernel);
  if (sched->process_crashed) status = SCHEDULER_CRASHED;
  else if (sched->process_exited) status = SCHEDULER_EXITED;
  pthread_mutex_unlock(&p->kernel);
  return status;
}

void parallel_set_pace_hook(Parallel *p, void (*pace)(void *ctx)) { p->pace = pace; }

void parallel_set_run_hook(Parallel *p, void (*ran)(void *ctx, uint32_t thread)) { p->ran = ran; }

void parallel_set_device_hook(Parallel *p, void (*devices)(void *ctx), void *ctx) {
  p->devices = devices;
  p->devices_ctx = ctx;
}

/* Serves host calls on the channel until done() (under `channel`) or the
 * deadline (0 = none). A wait with no deadline (cores parking) is logged
 * every PARALLEL_STALL_REPORT_NS: the rare Mario Kart 8 Deluxe hang
 * stopped the driver here, time with it. */
static void drive_until(Parallel *p, bool (*done)(const Parallel *p), uint64_t deadline) {
  uint64_t stall_at = deadline ? 0 : now_ns() + PARALLEL_STALL_REPORT_NS;
  uint32_t stalls = 0;
  pthread_mutex_lock(&p->channel);
  while (!done(p) && (!deadline || now_ns() < deadline)) {
    if (p->call) {
      Host_Call *call = p->call;
      call->fn(call->ctx);
      call->done = true;
      p->call = NULL;
      pthread_cond_broadcast(&p->channel_cv);
      continue;
    }
    if (stall_at && now_ns() >= stall_at) {
      log_warn("[parallel] the driver has waited %llu s for the cores to park:",
               (unsigned long long)(++stalls * PARALLEL_STALL_REPORT_NS / 1000000000ull));
      parallel_log_cores(p);
      stall_at += PARALLEL_STALL_REPORT_NS;
    }
    wait_on_channel_until(p, deadline ? deadline : stall_at);
  }
  pthread_mutex_unlock(&p->channel);
}

void parallel_log_cores(const Parallel *p) {
  if (!p) return;
  log_warn("[parallel] free run %s, status %d, %u active, parked %s, %u busy, slice %llu", p->free_running ? "on" : "off",
           (int)__atomic_load_n(&p->free_status, __ATOMIC_RELAXED), p->free_active, p->free_parked ? "yes" : "no", p->busy,
           (unsigned long long)p->slice);
  for (uint32_t i = 0; i < p->core_count; i++) {
    const Core *c = &p->cores[i];
    const char *where = __atomic_load_n(&c->where, __ATOMIC_RELAXED);
    const int32_t running = __atomic_load_n(&c->running, __ATOMIC_RELAXED);
    if (running >= 0 && (uint32_t)running < SCHEDULER_MAX_THREADS) {
      CPU_State *state = p->sched->threads[running].thread.cpu_state;
      log_warn("[parallel]   core %u: %s, running thread %d at pc 0x%llx", i, where ? where : "?", running + 1,
               state ? (unsigned long long)p->backend->get_pc(state) : 0ull);
    } else {
      log_warn("[parallel]   core %u: %s", i, where ? where : "?");
    }
  }
}

/* The kernel lock, for the driver while cores may be running: a core in
 * an SVC can hold it while waiting for the driver to serve a host call
 * (the web's game-file reads) or a proxied syscall (a log line's write on
 * the web), so the driver keeps serving both until the lock is free
 * instead of blocking on it. */
static void lock_kernel_serving(Parallel *p) {
  while (pthread_mutex_trylock(&p->kernel) != 0) {
    pthread_mutex_lock(&p->channel);
    Host_Call *call = p->call;
    if (call) {
      call->fn(call->ctx);
      call->done = true;
      p->call = NULL;
      pthread_cond_broadcast(&p->channel_cv);
    }
    pthread_mutex_unlock(&p->channel);
#ifdef __EMSCRIPTEN__
    emscripten_current_thread_process_queued_calls();
#endif
    if (!call) sched_yield();
  }
}

static bool free_run_stopped(const Parallel *p) {
  return __atomic_load_n(&p->free_status, __ATOMIC_ACQUIRE) != SCHEDULER_RAN;
}
static bool free_run_parked(const Parallel *p) { return p->free_parked; }

static bool burst_stop(void) {
  static int on = -1;
  if (on < 0) {
    const char *v = getenv("VOLAND_BURST_STOP");
    on = !(v && strcmp(v, "0") == 0);
  }
  return on != 0;
}

Scheduler_Status parallel_run_for(Parallel *p, uint64_t host_ns, uint64_t budget) {
  Scheduler *sched = p->sched;
  pthread_mutex_lock(&p->kernel);
  if (sched->process_crashed || sched->process_exited) {
    const Scheduler_Status status = sched->process_crashed ? SCHEDULER_CRASHED : SCHEDULER_EXITED;
    pthread_mutex_unlock(&p->kernel);
    return status;
  }
  p->budget = budget;
  p->free_status = SCHEDULER_RAN;
  p->free_running = true;
  p->free_active = p->core_count;
  p->pacer = NULL;
  p->free_parked = false;
  p->free_gen++;
  pthread_cond_broadcast(&p->core_cv);
  pthread_mutex_unlock(&p->kernel);

  const uint64_t start = now_ns();
  drive_until(p, free_run_stopped, start + host_ns);

  /* Pause: every core finishes its run (<= budget) and parks; host calls
   * are still served meanwhile (a core may be in an SVC that needs one). */
  lock_kernel_serving(p);
  p->free_running = false;
  /* The runs in progress end at their next block, not at their budgets:
   * otherwise the burst waits for the slowest core's whole run (up to
   * `budget` cycles, milliseconds) with the others parked.
   * VOLAND_BURST_STOP=0 (A/B runs): the old way. */
  if (burst_stop()) p->stats.burst_stops += scheduler_stop_runs(sched);
  pthread_cond_broadcast(&p->core_cv);
  pthread_mutex_unlock(&p->kernel);
  drive_until(p, free_run_parked, 0);
  p->driver_wait_ns += now_ns() - start;
  report(p);

  pthread_mutex_lock(&p->kernel);
  Scheduler_Status status = p->free_status;
  if (sched->process_crashed) status = SCHEDULER_CRASHED;
  else if (sched->process_exited) status = SCHEDULER_EXITED;
  pthread_mutex_unlock(&p->kernel);
  return status;
}

void parallel_settle(Parallel *p) {
  pthread_mutex_lock(&p->kernel); /* a core lets go of it only where it parks */
  SWITCH_ASSERT_ALWAYS(p->busy == 0 && !p->free_running, "parallel_settle: cores are running");
  pthread_mutex_unlock(&p->kernel);
}

void parallel_scheduler_replaced(Parallel *p) {
  Scheduler *sched = p->sched;
  pthread_mutex_lock(&p->kernel);
  sched->parallel = p;
  sched->host_cores = p->core_count;
  p->pacer = NULL;
  /* The saved run counter may equal the one a core last nudged the others
   * at: it would skip the nudge they need. */
  for (uint32_t i = 0; i < p->core_count; i++) {
    p->cores[i].nudged = 0;
    p->cores[i].timeline_last = -1;
  }
  p->reported_preemptions = sched->preemptions;
  p->reported_preemptions_deferred = sched->preemptions_deferred;
  pthread_mutex_unlock(&p->kernel);
}

void parallel_kernel_enter(Parallel *p, const CPU_State *state) {
  if (t_core && t_core->parallel == p) lock_kernel(p, &t_core->time.svc_lock_ns);
  else pthread_mutex_lock(&p->kernel);
  p->saved_current = p->sched->current;
  if (t_core && t_core->parallel == p) {
    p->sched->current = t_core->running;
  } else {
    /* The driver running a thread itself (emulator_run, emulator_step). */
    const Sched_Thread *t = scheduler_thread_by_state(p->sched, state);
    p->sched->current = t ? (int32_t)(t - p->sched->threads) : -1;
  }
}

void parallel_kernel_exit(Parallel *p) {
  p->sched->current = p->saved_current;
  /* The SVC may have woken threads (or made its own runnable again):
   * waiting cores re-check. */
  pthread_cond_broadcast(&p->core_cv);
  pthread_mutex_unlock(&p->kernel);
}

void parallel_gpu_lock(Parallel *p) { pthread_mutex_lock(&p->gpu); }
void parallel_gpu_unlock(Parallel *p) { pthread_mutex_unlock(&p->gpu); }

void parallel_gpu_begin(Parallel *p, Kernel_Suspend *saved) {
  pthread_mutex_lock(&p->gpu);
  saved->current = p->sched->current;
  saved->saved_current = p->saved_current;
  p->sched->current = p->saved_current;
  pthread_cond_broadcast(&p->core_cv);
  pthread_mutex_unlock(&p->kernel);
}

void parallel_gpu_end(Parallel *p, const Kernel_Suspend *saved) {
  pthread_mutex_unlock(&p->gpu);
  if (t_core && t_core->parallel == p) lock_kernel(p, &t_core->time.svc_lock_ns);
  else pthread_mutex_lock(&p->kernel);
  p->saved_current = saved->saved_current;
  p->sched->current = saved->current;
}

void parallel_on_driver(void (*fn)(void *ctx), void *ctx) {
  Parallel *p = g_parallel;
  if (!p || !t_core || t_core->parallel != p) {
    fn(ctx);
    return;
  }
  Host_Call call = {fn, ctx, false};
  pthread_mutex_lock(&p->channel);
  while (p->call) pthread_cond_wait(&p->channel_cv, &p->channel);
  p->call = &call;
  pthread_cond_broadcast(&p->channel_cv);
  while (!call.done) pthread_cond_wait(&p->channel_cv, &p->channel);
  pthread_mutex_unlock(&p->channel);
}

#endif

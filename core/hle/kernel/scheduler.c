/**
 * Guest thread scheduler. See scheduler.h.
 */
#include "hle/kernel/scheduler.h"

#include "common/timeline.h"

#include "common/log.h"
#include "hle/hle.h"
#include "hle/kernel/parallel.h"
#include "hle/kernel/tls.h"

#include <stdlib.h>
#include <string.h>

#define NS_PER_SECOND 1000000000ull

/* Cycles -> ticks: 19.2 MHz / 1.02 GHz = 192 / 10200. */
#define TICKS_PER_CYCLE_NUMERATOR (SCHEDULER_TIMER_HZ / 100000u)
#define TICKS_PER_CYCLE_DENOMINATOR(sched) (SCHEDULER_CPU_HZ / 100000u * (sched)->cpu_percent / 100u)
#define SCHEDULER_CPU_PERCENT_DEFAULT 100u

void scheduler_init(Scheduler *sched, const CPU_Backend *backend, VMM_Context *vmm) {
  memset(sched, 0, sizeof(*sched));
  sched->vmm = vmm;
  sched->poll_coalescing = true;
  sched->time_limit = SCHEDULER_WAIT_FOREVER;
  sched->backend = backend;
  sched->current = -1;
  sched->next_thread_id = 1;
  sched->device_wake_at = SCHEDULER_WAIT_FOREVER;
  sched->cpu_percent = SCHEDULER_CPU_PERCENT_DEFAULT;
  /* Virtual time starts over: with the last game's latest clock read kept,
   * the next game's clock stood still until it had run for as long (its
   * 1 ms waits went on for all that time). */
  cpu_clock_reset();
}

void scheduler_set_cpu_percent(Scheduler *sched, uint32_t percent) {
  if (percent < SCHEDULER_CPU_PERCENT_MIN) percent = SCHEDULER_CPU_PERCENT_MIN;
  if (percent > SCHEDULER_CPU_PERCENT_MAX) percent = SCHEDULER_CPU_PERCENT_MAX;
  sched->cpu_percent = percent;
  sched->cycle_remainder = 0;
}

uint64_t scheduler_ns_to_ticks(uint64_t ns) {
  /* ticks = ns * 19.2e6 / 1e9 = ns * 12 / 625, without overflowing. */
  return (ns / 625u) * 12u + ((ns % 625u) * 12u) / 625u;
}

#define SYNC_A32_LINK 14u
#define SYNC_A64_LINK 30u

/* scheduler_note_sync's history: per thread slot, a ring. Static: one
 * process at a time, and nothing here belongs in a save state. */
typedef struct Sync_Record {
  uint64_t tick;
  uint64_t address;
  uint64_t thread_id;
  uint64_t pc, r14, x30;  /* the thread's, when it made the call (the link register: r14 on A32, x30 on A64) */
  uint64_t cycles;        /* its guest cycles at the start of that run: equal for two events of one run */
  uint32_t value;
  Sync_Event event;
} Sync_Record;
static Sync_Record g_sync[SCHEDULER_MAX_THREADS][SCHEDULER_SYNC_HISTORY];
static uint32_t g_sync_next[SCHEDULER_MAX_THREADS];
static Sync_Record g_sync_timeline[SCHEDULER_SYNC_TIMELINE];
static uint32_t g_sync_timeline_next;
static const char *const k_sync_names[] = {"-", "lock-wait", "lock-skip", "release", "handed", "cond-wait",
                                           "cond-taken", "cond-to-lock", "timeout", "signal", "addr-wait",
                                           "addr-signal", "cond-release", "cond-wait-timed"};

static const char *sync_name(Sync_Event e) {
  return (size_t)e < sizeof(k_sync_names) / sizeof(k_sync_names[0]) ? k_sync_names[e] : "?";
}

void scheduler_note_sync(Scheduler *sched, const Sched_Thread *thread, Sync_Event event, uint64_t address,
                         uint32_t value) {
  const size_t i = (size_t)(thread - sched->threads);
  if (i >= SCHEDULER_MAX_THREADS) return;
  const CPU_Register_File *regs =
      sched->backend && thread->thread.cpu_state ? sched->backend->get_register_file(thread->thread.cpu_state) : NULL;
  const Sync_Record record = {sched->ticks, address, thread->thread_id, regs ? regs->pc : 0u,
                              regs ? regs->x[SYNC_A32_LINK] : 0u, regs ? regs->x[SYNC_A64_LINK] : 0u,
                              thread->cycles_run, value, event};
  g_sync[i][g_sync_next[i] % SCHEDULER_SYNC_HISTORY] = record;
  g_sync_next[i]++;
  /* The timeline leaves out condvar waits (with their mutex releases) and
   * timeouts: one thread's timed polling would fill it. */
  if (event == SYNC_TIMEOUT || event == SYNC_COND_WAIT_TIMED || event == SYNC_COND_RELEASE) return;
  g_sync_timeline[g_sync_timeline_next % SCHEDULER_SYNC_TIMELINE] = record;
  g_sync_timeline_next++;
}

void scheduler_log_sync_timeline(const Scheduler *sched) {
  const uint32_t n = g_sync_timeline_next < SCHEDULER_SYNC_TIMELINE ? g_sync_timeline_next : SCHEDULER_SYNC_TIMELINE;
  log_warn("[threads] the latest %u sync events:", n);
  for (uint32_t k = g_sync_timeline_next - n; k != g_sync_timeline_next; k++) {
    const Sync_Record *r = &g_sync_timeline[k % SCHEDULER_SYNC_TIMELINE];
    log_warn("[threads]   %llu %s 0x%llx 0x%x at tick %llu", (unsigned long long)r->thread_id, sync_name(r->event),
             (unsigned long long)r->address, r->value, (unsigned long long)r->tick);
  }
  if (g_cpu_watch_gva) { /* the exclusive-access watch names threads by TLS */
    for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
      const Sched_Thread *t = &sched->threads[i];
      if (t->state != THREAD_STATE_FREE)
        log_warn("[watch-x] thread %llu: tls 0x%llx", (unsigned long long)t->thread_id,
                 (unsigned long long)t->thread.tls_gva);
    }
    cpu_watch_log();
  }
  if (!n) return;
  const uint64_t last = g_sync_timeline[(g_sync_timeline_next - 1u) % SCHEDULER_SYNC_TIMELINE].tick;
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    const Sched_Thread *t = &sched->threads[i];
    if (t->state != THREAD_STATE_WAITING || t->wake_at != SCHEDULER_WAIT_FOREVER || !g_sync_next[i]) continue;
    const Sync_Record *latest = &g_sync[i][(g_sync_next[i] - 1u) % SCHEDULER_SYNC_HISTORY];
    if (latest->tick + SCHEDULER_SYNC_RECENT_TICKS >= last) scheduler_log_sync(sched, t, "  recent");
  }
}

void scheduler_log_sync(const Scheduler *sched, const Sched_Thread *thread, const char *label) {
  const size_t i = (size_t)(thread - sched->threads);
  if (i >= SCHEDULER_MAX_THREADS) return;
  const uint32_t n = g_sync_next[i] < SCHEDULER_SYNC_HISTORY ? g_sync_next[i] : SCHEDULER_SYNC_HISTORY;
  for (uint32_t k = g_sync_next[i] - n; k != g_sync_next[i]; k++) {
    const Sync_Record *r = &g_sync[i][k % SCHEDULER_SYNC_HISTORY];
    log_warn("[threads] %s %llu: %s 0x%llx 0x%x at tick %llu (pc 0x%llx r14 0x%llx x30 0x%llx, run from cycle %llu)",
             label, (unsigned long long)thread->thread_id, sync_name(r->event), (unsigned long long)r->address,
             r->value, (unsigned long long)r->tick, (unsigned long long)r->pc, (unsigned long long)r->r14,
             (unsigned long long)r->x30, (unsigned long long)r->cycles);
  }
}

Sched_Thread *scheduler_new_thread(Scheduler *sched) {
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    Sched_Thread *t = &sched->threads[i];
    if (t->state != THREAD_STATE_FREE) continue;
    memset(t, 0, sizeof(*t));
    g_sync_next[i] = 0;
    t->thread_id = sched->next_thread_id++;
    t->wake_at = SCHEDULER_WAIT_FOREVER;
    return t;
  }
  return NULL;
}

static void forget_coalescing(Scheduler *sched, Sched_Thread *thread) {
  if (!thread->poll_wake_at) return;
  thread->poll_wake_at = 0;
  sched->coalesced_waiting--;
}

void scheduler_free_thread(Scheduler *sched, Sched_Thread *thread) {
  forget_coalescing(sched, thread);
  memset(thread, 0, sizeof(*thread));
}

Sched_Thread *scheduler_current(Scheduler *sched) {
  return sched->current < 0 ? NULL : &sched->threads[sched->current];
}

Sched_Thread *scheduler_thread_by_state(Scheduler *sched, const CPU_State *state) {
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    if (sched->threads[i].state != THREAD_STATE_FREE && sched->threads[i].thread.cpu_state == state) {
      return &sched->threads[i];
    }
  }
  return NULL;
}

void scheduler_block(Scheduler *sched, Sched_Thread *thread, Wait_Kind kind, uint64_t timeout_ns) {
  thread->wait_began = sched->ticks;
  thread->gave_way = true;
  thread->state = THREAD_STATE_WAITING;
  thread->wait = kind;
  thread->wait_sequence = ++sched->wait_counter;
  if (timeline_on())
    timeline_note(TIMELINE_BLOCK, (uint32_t)(thread - sched->threads),
                  (uint64_t)kind << 32 | (uint32_t)(kind == WAIT_SYNCHRONIZATION ? thread->wait_handles[0] : kind == WAIT_SLEEP ? timeout_ns / 1000u : thread->wait_address));
  thread->wake_at = timeout_ns == SCHEDULER_WAIT_FOREVER ? SCHEDULER_WAIT_FOREVER
                                                         : sched->ticks + scheduler_ns_to_ticks(timeout_ns);
}

static CPU_Register_File *regs_of(Sched_Thread *thread, const CPU_Backend *backend) {
  return backend->get_register_file(thread->thread.cpu_state);
}

/* An environment switch that is on unless set to "0" (A/B runs). */
static bool switch_on(const char *name) {
  const char *v = getenv(name);
  return !v || strcmp(v, "0") != 0;
}

/* A thread inside a preemption-disabled region (TLS count nonzero): the
 * kernel lets it run on and marks the preemption deferred. */
static bool preemption_disabled(const Scheduler *sched, const Sched_Thread *t) {
  uint16_t count = 0;
  return sched->vmm && t->thread.tls_gva &&
         error_is_ok(vmm_read16(sched->vmm, t->thread.tls_gva + TLS_PREEMPTION_DISABLE_COUNT, &count)) && count != 0;
}

static void defer_preemption(Scheduler *sched, const Sched_Thread *t) {
  (void)vmm_write16(sched->vmm, t->thread.tls_gva + TLS_PREEMPTION_DEFERRED, 1u);
  sched->preemptions_deferred++;
}

/* ---- priority inheritance ---- */

static bool lock_inherit(void) {
  static int parsed;
  static bool on;
  if (!parsed) {
    parsed = 1;
    on = switch_on("VOLAND_LOCK_INHERIT");
  }
  return on;
}

uint32_t scheduler_priority(const Sched_Thread *thread) {
  const uint32_t own = thread->thread.priority;
  return thread->inherited && thread->inherited - 1u < own && lock_inherit() ? thread->inherited - 1u : own;
}

static void preempt_for(Scheduler *sched, const Sched_Thread *woken);

/* What `thread`'s waiters lend it changed, or its own priority did: passed
 * on along the chain of owners, as far as it changes anything. */
static void update_priority(Scheduler *sched, Sched_Thread *thread, bool changed) {
  for (uint32_t depth = 0; depth < SCHEDULER_MAX_THREADS; depth++) { /* bounded: a deadlock's chain is a ring */
    const uint32_t index = (uint32_t)(thread - sched->threads) + 1u, before = scheduler_priority(thread);
    uint32_t lent = 0;
    for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS && thread->lock_waiters; i++) {
      const Sched_Thread *w = &sched->threads[i];
      if (w->lock_owner == index && (!lent || scheduler_priority(w) + 1u < lent)) lent = scheduler_priority(w) + 1u;
    }
    thread->inherited = lent;
    const uint32_t now = scheduler_priority(thread);
    if (now == before && !changed) return;
    if (now < before && thread->state == THREAD_STATE_RUNNABLE && !thread->on_core) preempt_for(sched, thread);
    if (!thread->lock_owner) return;
    thread = &sched->threads[thread->lock_owner - 1u];
    changed = false;
  }
}

void scheduler_priority_changed(Scheduler *sched, Sched_Thread *thread) { update_priority(sched, thread, true); }

static void lend_to(Sched_Thread *waiter, Sched_Thread *owner, const Scheduler *sched) {
  waiter->lock_owner = owner ? (uint32_t)(owner - sched->threads) + 1u : 0u;
  if (owner) owner->lock_waiters++;
}

/* `waiter` lends to nobody any more; the owner it lent to, or NULL. */
static Sched_Thread *take_back(Scheduler *sched, Sched_Thread *waiter) {
  if (!waiter->lock_owner) return NULL;
  Sched_Thread *owner = &sched->threads[waiter->lock_owner - 1u];
  waiter->lock_owner = 0;
  owner->lock_waiters--;
  return owner;
}

void scheduler_lock_wait(Scheduler *sched, Sched_Thread *waiter, Sched_Thread *owner) {
  if (owner == waiter || (owner && owner->state == THREAD_STATE_DEAD)) owner = NULL;
  Sched_Thread *before = take_back(sched, waiter);
  lend_to(waiter, owner, sched);
  if (before && before != owner) update_priority(sched, before, false);
  if (owner) update_priority(sched, owner, false);
}

void scheduler_lock_handed(Scheduler *sched, Sched_Thread *next, uint64_t address) {
  Sched_Thread *before = take_back(sched, next);
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    Sched_Thread *t = &sched->threads[i];
    if (t == next || t->state != THREAD_STATE_WAITING || t->wait != WAIT_ARBITER_LOCK || t->wait_address != address) continue;
    Sched_Thread *owner = take_back(sched, t);
    if (!before) before = owner;
    lend_to(t, next, sched);
  }
  if (before) update_priority(sched, before, false);
  update_priority(sched, next, false);
}

static bool preempt_on_wake(const Scheduler *sched) {
  static int parsed;
  static bool on;
  if (!parsed) {
    parsed = 1;
    /* On by default again (=0 turns it off): Tears of the Kingdom's
     * October crashes with it (docs/PARALLEL.md) predate later multicore
     * fixes; on, Gerudo and Rito run 2-5% faster, 0 crashes in 16 boots. */
    on = switch_on("VOLAND_PREEMPT");
  }
  return on && sched->host_cores > 1u;
}

/* Parallel cores: a woken thread better than the one running as its guest
 * core preempts it at once, as on Horizon, instead of at the end of the
 * slice (docs/PARALLEL.md). Under the kernel lock. */
static void preempt_for(Scheduler *sched, const Sched_Thread *woken) {
  if (!preempt_on_wake(sched) || !sched->backend || !sched->backend->request_stop) return;
  const uint32_t core = scheduler_guest_core(sched, woken);
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    Sched_Thread *r = &sched->threads[i];
    if (!r->on_core || r == woken || scheduler_priority(r) <= scheduler_priority(woken)) continue;
    if (scheduler_guest_core(sched, r) != core) continue;
    if (preemption_disabled(sched, r)) {
      defer_preemption(sched, r);
      continue;
    }
    sched->backend->request_stop(r->thread.cpu_state);
    sched->preemptions++;
  }
}

uint32_t scheduler_stop_runs(Scheduler *sched) {
  if (!sched->backend || !sched->backend->request_stop) return 0;
  uint32_t asked = 0;
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    Sched_Thread *r = &sched->threads[i];
    if (!r->on_core || preemption_disabled(sched, r)) continue;
    sched->backend->request_stop(r->thread.cpu_state);
    asked++;
  }
  return asked;
}

/* Wait accounting (Sched_Thread.waited): the wait ending now. */
static void note_wait(const Scheduler *sched, Sched_Thread *thread) {
  if (thread->wait >= WAIT_KINDS || sched->ticks < thread->wait_began) return;
  const uint64_t ticks = sched->ticks - thread->wait_began;
  thread->waited[thread->wait] += ticks;
  thread->waits[thread->wait]++;
  /* Mutex words and condition variable keys, by address: the word, or a
   * free slot, or the least waited on gives way. */
  if (thread->wait == WAIT_ARBITER_LOCK || thread->wait == WAIT_CONDITION) {
    uint32_t slot = SCHEDULER_WAITED_HANDLES;
    for (uint32_t i = 0; i < SCHEDULER_WAITED_HANDLES && slot == SCHEDULER_WAITED_HANDLES; i++)
      if (thread->waited_lock[i] == thread->wait_address || thread->waited_lock_count[i] == 0) slot = i;
    if (slot == SCHEDULER_WAITED_HANDLES) {
      slot = 0;
      for (uint32_t i = 1; i < SCHEDULER_WAITED_HANDLES; i++)
        if (thread->waited_lock_ticks[i] < thread->waited_lock_ticks[slot]) slot = i;
      thread->waited_lock_ticks[slot] = 0;
      thread->waited_lock_count[slot] = 0;
    }
    thread->waited_lock[slot] = thread->wait_address;
    thread->waited_lock_ticks[slot] += ticks;
    thread->waited_lock_count[slot]++;
    return;
  }
  if (thread->wait != WAIT_SYNCHRONIZATION || !thread->wait_handle_count) return;
  const uint32_t handle = thread->wait_handles[0];
  for (uint32_t i = 0; i < SCHEDULER_WAITED_HANDLES; i++) {
    if (thread->waited_handle[i] != handle && thread->waited_handle[i] != 0) continue;
    thread->waited_handle[i] = handle;
    thread->waited_handle_ticks[i] += ticks;
    return;
  }
}

void scheduler_rewait(Scheduler *sched, Sched_Thread *thread, Wait_Kind kind) {
  note_wait(sched, thread);
  thread->wait = kind;
  thread->wait_began = sched->ticks;
}

void scheduler_wake(Scheduler *sched, Sched_Thread *thread, uint32_t result) {
  note_wait(sched, thread);
  forget_coalescing(sched, thread);
  Sched_Thread *lent_to = take_back(sched, thread);
  if (lent_to) update_priority(sched, lent_to, false);
  thread->state = THREAD_STATE_RUNNABLE;
  thread->wait = WAIT_NONE;
  thread->wake_at = SCHEDULER_WAIT_FOREVER;
  thread->wait_handle_count = 0;
  thread->ready_since_ns = parallel_ready_stats_ns();
  if (timeline_on()) timeline_note(TIMELINE_WAKE, (uint32_t)(thread - sched->threads), (uint32_t)sched->current);
  regs_of(thread, sched->backend)->x[0] = result;
  preempt_for(sched, thread);
}

void scheduler_exit_thread(Scheduler *sched, Sched_Thread *thread, const CPU_Backend *backend) {
  thread->state = THREAD_STATE_DEAD;
  thread->wait = WAIT_NONE;
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS && thread->lock_waiters; i++) /* it left holding mutexes */
    if (sched->threads[i].lock_owner == (uint32_t)(thread - sched->threads) + 1u) (void)take_back(sched, &sched->threads[i]);
  thread->inherited = 0;
  /* Wake every thread waiting on this one (a dead thread is signaled). */
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    Sched_Thread *t = &sched->threads[i];
    if (t->state != THREAD_STATE_WAITING || t->wait != WAIT_SYNCHRONIZATION) continue;
    for (uint32_t h = 0; h < t->wait_handle_count; h++) {
      if (t->wait_handles[h] == thread->handle) {
        scheduler_wake(sched, t, HLE_RESULT_SUCCESS);
        regs_of(t, backend)->x[1] = h;
        break;
      }
    }
  }
}

/* A thread that does work - not polling - is running or can run. */
static bool worker_active(const Sched_Thread *t) {
  return !t->spinning && (t->on_core || (t->state == THREAD_STATE_RUNNABLE && !t->paused));
}

static bool polling_sleep(const Sched_Thread *t) {
  return t->spinning && t->state == THREAD_STATE_WAITING && t->wait == WAIT_SLEEP;
}

bool scheduler_alone(const Scheduler *sched, const Sched_Thread *self, uint64_t *wake_at) {
  uint64_t earliest = sched->device_wake_at;
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    const Sched_Thread *t = &sched->threads[i];
    if (t == self) continue;
    if (worker_active(t)) return false;
    /* Another poller's next poll is not an event: it can't change anything
     * either. Its own real deadline, if coalesced, is the event. */
    if (t->state != THREAD_STATE_WAITING) continue;
    const uint64_t at = polling_sleep(t) ? SCHEDULER_WAIT_FOREVER : t->wake_at;
    if (at < earliest) earliest = at;
  }
  *wake_at = earliest;
  return true;
}

void scheduler_poll_sleep(Scheduler *sched, Sched_Thread *self, int64_t ns, uint64_t run_cycles) {
  if (ns <= 0) self->gave_way = true;
  if (!sched->poll_coalescing) { /* the plain scheduler */
    if (ns > 0) scheduler_block(sched, self, WAIT_SLEEP, (uint64_t)ns);
    return;
  }
  const bool yield = ns <= 0;
  self->spinning = run_cycles <= SCHEDULER_SPIN_RUN_CYCLES && (yield || (uint64_t)ns <= SCHEDULER_POLL_SLEEP_MAX_NS);
  if (self->spinning && yield) sched->polling_yields++;
  if (!yield) scheduler_block(sched, self, WAIT_SLEEP, (uint64_t)ns);
  uint64_t event = SCHEDULER_WAIT_FOREVER;
  if (!scheduler_alone(sched, self, &event) || event == SCHEDULER_WAIT_FOREVER || event <= sched->ticks) return;
  if (yield && self->spinning) { /* a lone polling yield: sleep to the next event (nothing else to rotate to) */
    if (self->work_epoch_seen != sched->work_epoch) return; /* work finished while it polled */
    scheduler_block(sched, self, WAIT_SLEEP, SCHEDULER_WAIT_FOREVER);
    self->wake_at = event;
    self->poll_wake_at = sched->ticks ? sched->ticks : 1u; /* polls on as soon as a worker can run (a GPU fence, say) */
    sched->coalesced_waiting++;
    sched->lone_yields++;
    return;
  }
  if (yield || !self->spinning || event <= self->wake_at) return; /* a working yield just rotates */
  if (self->work_epoch_seen != sched->work_epoch) return; /* work finished while it polled */
  self->poll_wake_at = self->wake_at; /* what it asked for, restored if a worker wakes */
  self->wake_at = event;
  sched->coalesced_polls++;
  sched->coalesced_waiting++;
}

/* A worker can run again: every coalesced poller polls on its own schedule
 * from here on (its requested wake, maybe already due). */
static void uncoalesce(Scheduler *sched) {
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS && sched->coalesced_waiting; i++) {
    Sched_Thread *t = &sched->threads[i];
    if (!t->poll_wake_at) continue;
    if (t->state == THREAD_STATE_WAITING && t->poll_wake_at < t->wake_at) t->wake_at = t->poll_wake_at;
    t->poll_wake_at = 0;
    sched->coalesced_waiting--;
  }
}

void scheduler_wake_off_core_waiters(Scheduler *sched, const Sched_Thread *thread) {
  const uint64_t index = (uint64_t)(thread - sched->threads);
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    Sched_Thread *t = &sched->threads[i];
    if (t->state == THREAD_STATE_WAITING && t->wait == WAIT_OFF_CORE && t->wait_address == index) {
      scheduler_wake(sched, t, HLE_RESULT_SUCCESS);
    }
  }
}

/* Wakes every thread whose timeout has passed. */
void scheduler_expire_timeouts(Scheduler *sched) {
  if (sched->coalesced_waiting) {
    for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
      if (worker_active(&sched->threads[i])) {
        uncoalesce(sched);
        break;
      }
    }
  }
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    Sched_Thread *t = &sched->threads[i];
    if (t->state != THREAD_STATE_WAITING || t->wake_at > sched->ticks) continue;
    if (t->wait == WAIT_ARBITER_LOCK || t->wait == WAIT_CONDITION)
      scheduler_note_sync(sched, t, SYNC_TIMEOUT, t->wait_address, (uint32_t)t->wait);
    scheduler_wake(sched, t, t->wait == WAIT_SLEEP ? HLE_RESULT_SUCCESS : HLE_RESULT_TIMED_OUT);
  }
}

/* Is `t` a better pick than `b`? With an affine core, home threads win
 * ties of priority before round-robin order does. */
static bool better(const Sched_Thread *t, const Sched_Thread *b, bool affine, uint32_t core) {
  if (t->no_preempt != b->no_preempt) return t->no_preempt;
  /* A thread that is only polling for work (Sched_Thread.spinning) runs
   * when nothing that does work can: on the Switch it would spin on a core
   * of its own instead of taking turns with the threads that feed it. */
  if (t->spinning != b->spinning) return !t->spinning;
  if (scheduler_priority(t) != scheduler_priority(b)) return scheduler_priority(t) < scheduler_priority(b);
  if (affine) {
    const bool t_home = t->last_core == core, b_home = b->last_core == core;
    if (t_home != b_home) return t_home;
  }
  return t->last_run < b->last_run;
}

/* The guest cores in a thread's affinity (all of them if it names none). */
static uint64_t guest_cores_of(const Sched_Thread *t) {
  const uint64_t all = ((uint64_t)1 << THREAD_CORE_COUNT) - 1u;
  const uint64_t mask = t->core_mask & all;
  return mask ? mask : all;
}

bool scheduler_runs_on(const Scheduler *sched, const Sched_Thread *t, uint32_t core) {
  if (sched->host_cores <= 1u || sched->free_placement) return true;
  const uint64_t mask = guest_cores_of(t);
  if (sched->pin_ideal && t->thread.preferred_core < THREAD_CORE_COUNT && ((mask >> t->thread.preferred_core) & 1u))
    return t->thread.preferred_core % sched->host_cores == core;
  for (uint32_t g = 0; g < THREAD_CORE_COUNT; g++)
    if (((mask >> g) & 1u) && g % sched->host_cores == core) return true;
  return false;
}

static uint32_t rotate_cores(void);

#define SCHEDULER_CRASH_REGS 31u          /* x0-x30, then sp in the last line's fourth column */
#define SCHEDULER_CRASH_REGS_PER_LINE 4u

static bool hold_core(const Scheduler *sched) {
  static int parsed;
  static bool on;
  if (!parsed) {
    parsed = 1;
    on = switch_on("VOLAND_HOLD_CORE");
  }
  return on && (sched->host_cores > 1u || rotate_cores());
}

/* Whether a call that neither blocked nor yielded leaves the caller its
 * turn (VOLAND_HOLD_AFTER_SVC=0, A/B runs: only a spent budget does). */
static bool hold_after_svc(void) {
  static int parsed;
  static bool on;
  if (!parsed) {
    parsed = 1;
    on = switch_on("VOLAND_HOLD_AFTER_SVC");
  }
  return on;
}

uint32_t scheduler_guest_core(const Scheduler *sched, const Sched_Thread *t) {
  const uint32_t rotation = sched->host_cores <= 1u ? rotate_cores() : 0u;
  if (rotation) { /* VOLAND_SERIAL_ROTATE: the guest core whose turn it runs in */
    const uint64_t mask = guest_cores_of(t);
    const uint32_t ideal = t->thread.preferred_core;
    const uint32_t slot = t->last_core;
    if (((mask >> ideal) & 1u) && (ideal < rotation ? ideal : rotation - 1u) == slot) return ideal;
    for (uint32_t g = 0; g < THREAD_CORE_COUNT; g++)
      if (((mask >> g) & 1u) && (g < rotation ? g : rotation - 1u) == slot) return g;
    return ideal;
  }
  if (sched->host_cores <= 1u || !t->on_core) return t->thread.preferred_core;
  const uint64_t mask = guest_cores_of(t);
  if (((mask >> t->thread.preferred_core) & 1u) && t->thread.preferred_core % sched->host_cores == t->last_core)
    return t->thread.preferred_core;
  for (uint32_t g = 0; g < THREAD_CORE_COUNT; g++)
    if (((mask >> g) & 1u) && g % sched->host_cores == t->last_core) return g;
  return t->thread.preferred_core;
}

/* Diagnostics: VOLAND_SOLO_THREADS="0x18802c,..." (thread handles) or "all" - with
 * several cores, those threads run alone: nothing else is picked while
 * one runs, and one is picked only when no core is busy. Bisects which
 * threads race. */
#define SOLO_MAX 16u
static uint32_t g_solo[SOLO_MAX], g_solo_count;
static bool g_solo_all;
static uint32_t solo_count(void) {
  static int parsed;
  if (!parsed) {
    parsed = 1;
    const char *spec = getenv("VOLAND_SOLO_THREADS");
    if (spec && strcmp(spec, "all") == 0) {
      g_solo_all = true;
      return g_solo_count = 1u;
    }
    while (spec && *spec && g_solo_count < SOLO_MAX) {
      char *end = NULL;
      g_solo[g_solo_count++] = (uint32_t)strtoul(spec, &end, 0);
      spec = end && *end == ',' ? end + 1 : NULL;
    }
  }
  return g_solo_count;
}
static bool solo(const Sched_Thread *t) {
  if (g_solo_all) return true;
  for (uint32_t i = 0; i < g_solo_count; i++)
    if (g_solo[i] == t->handle) return true;
  return false;
}

/* With parallel cores, the pick follows the Switch's per-core rule:
 * 1. Each guest core's leader: its best runnable thread by priority (a
 *    lower priority never runs on a core while a better thread there can),
 *    then working before polling (a yield goes to the back of its
 *    priority), then a thread already on this host core, then round-robin.
 * 2. Among the leaders this host core may run: working before polling,
 *    then the same order.
 * The serial pick (better(), below) instead lets a poller's own-core
 * lower priorities run - on one host thread a Switch core's polling would
 * otherwise eat the other cores' time (docs/PARALLEL.md "Pollers and
 * priority"). On parallel cores that cost is gone, and Tears of the
 * Kingdom's loader, which counts on the per-core rule, mostly stopped
 * crashing: on three cores 7 of 9 runs clean, 1 crash, 1 stall at boot,
 * vs about 3 of 4 crashing before. Silksong, Celeste, Mario Kart 8 and
 * Animal Crossing run the same (docs/PARALLEL.md). */
static bool leads_core(const Sched_Thread *t, const Sched_Thread *b, bool affine, uint32_t core) {
  if (t->no_preempt != b->no_preempt) return t->no_preempt;
  if (scheduler_priority(t) != scheduler_priority(b)) return scheduler_priority(t) < scheduler_priority(b);
  if (t->held != b->held) return t->held;
  if (t->spinning != b->spinning) return !t->spinning;
  if (affine) {
    const bool t_home = t->last_core == core, b_home = b->last_core == core;
    if (t_home != b_home) return t_home;
  }
  return t->last_run < b->last_run;
}

/* Leaders of different guest cores: holding a core is no claim on another. */
static bool better_leader(const Sched_Thread *t, const Sched_Thread *b, bool affine, uint32_t core) {
  if (t->no_preempt != b->no_preempt) return t->no_preempt;
  if (t->spinning != b->spinning) return !t->spinning;
  if (scheduler_priority(t) != scheduler_priority(b)) return scheduler_priority(t) < scheduler_priority(b);
  if (affine) {
    const bool t_home = t->last_core == core, b_home = b->last_core == core;
    if (t_home != b_home) return t_home;
  }
  return t->last_run < b->last_run;
}

/* A thread is on one guest core at a time (Horizon schedules it on one;
 * the rest of its affinity only suggests it there). One leading several
 * keeps one - a core nobody else could lead, else its ideal - and the
 * others fall to their next best. Without this a spinning priority-44
 * thread with a wide mask led every core while yielding, and Hollow
 * Knight's priority-49 lock holder, pinned to one of them, never ran
 * although two host cores sat idle. */
static void spread_leaders(const Scheduler *sched, int32_t leader[THREAD_CORE_COUNT],
                           const int32_t second[THREAD_CORE_COUNT]) {
  for (uint32_t g = 0; g < THREAD_CORE_COUNT; g++) {
    const int32_t i = leader[g];
    if (i < 0) continue;
    uint32_t led = 0, keep = THREAD_CORE_COUNT;
    for (uint32_t h = g; h < THREAD_CORE_COUNT; h++) {
      if (leader[h] != i) continue;
      led |= 1u << h;
      if (keep == THREAD_CORE_COUNT && second[h] < 0) keep = h;
    }
    if (!(led & (led - 1u))) continue; /* leads just this core */
    const uint32_t ideal = sched->threads[i].thread.preferred_core;
    if (keep == THREAD_CORE_COUNT) keep = ideal < THREAD_CORE_COUNT && ((led >> ideal) & 1u) ? ideal : g;
    for (uint32_t h = g; h < THREAD_CORE_COUNT; h++)
      if (h != keep && ((led >> h) & 1u)) leader[h] = second[h];
  }
}

/* Free placement: the best priority among running threads pinned to
 * just guest core g, per g (THREAD_PRIORITY_LOWEST + 1 where none). */
#define NO_OCCUPANT (THREAD_PRIORITY_LOWEST + 1u)
static void pinned_occupants(const Scheduler *sched, uint32_t occupant[THREAD_CORE_COUNT]) {
  for (uint32_t g = 0; g < THREAD_CORE_COUNT; g++) occupant[g] = NO_OCCUPANT;
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    const Sched_Thread *t = &sched->threads[i];
    if (!t->on_core) continue;
    const uint64_t mask = guest_cores_of(t);
    if (mask & (mask - 1u)) continue; /* not pinned */
    for (uint32_t g = 0; g < THREAD_CORE_COUNT; g++)
      if (((mask >> g) & 1u) && scheduler_priority(t) < occupant[g]) occupant[g] = scheduler_priority(t);
  }
}

/* VOLAND_PINNED_PRIORITY=0 turns the rule below off (A/B runs). */
static bool pinned_priority(const Scheduler *sched) {
  static int parsed;
  static bool on;
  if (!parsed) {
    parsed = 1;
    on = switch_on("VOLAND_PINNED_PRIORITY");
  }
  return on && sched->free_placement;
}

/* How long the rule below keeps a thread waiting: past it the thread
 * runs beside the better one. A better thread that stays runnable for
 * that long is only so because emulation is slower than the Switch, and
 * waiting on did starve Hollow Knight (1 boot of 27 stalled with one host
 * core busy and the others idle). */
#define PINNED_PRIORITY_MAX_WAIT_NS 2000000ull

/* ...and `*led` the guest core the pick leads. */
static int32_t pick_leaders(Scheduler *sched, bool affine, uint32_t core, bool busy, uint32_t *led) {
  int32_t leader[THREAD_CORE_COUNT], second[THREAD_CORE_COUNT];
  for (uint32_t g = 0; g < THREAD_CORE_COUNT; g++) leader[g] = second[g] = -1;
  /* Free placement keeps one rule of the Switch's: a thread does not lead
   * a guest core while a better thread pinned to it runs (pick, below,
   * covers the other way round). Hollow Knight's priority-38 audio
   * thread publishes a codec object, then fills it in; its priority-49
   * stream thread, pinned to the same core, read it half-made on another
   * host core and called a null callback (docs/PARALLEL.md). */
  uint32_t occupant[THREAD_CORE_COUNT];
  const bool pinned = pinned_priority(sched);
  if (pinned) pinned_occupants(sched, occupant);
  const uint64_t max_wait = pinned ? scheduler_ns_to_ticks(PINNED_PRIORITY_MAX_WAIT_NS) : 0;
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    Sched_Thread *t = &sched->threads[i];
    if (t->state != THREAD_STATE_RUNNABLE || t->paused || t->on_core) continue;
    if (busy && solo(t)) continue;
    const uint64_t mask = guest_cores_of(t);
    for (uint32_t g = 0; g < THREAD_CORE_COUNT; g++) {
      if (!((mask >> g) & 1u)) continue;
      if (pinned && occupant[g] < scheduler_priority(t)) {
        if (!t->held_back_at) t->held_back_at = sched->ticks + 1u;
        if (sched->ticks + 1u - t->held_back_at < max_wait) continue;
      }
      if (leader[g] < 0 || leads_core(t, &sched->threads[leader[g]], affine, core)) {
        second[g] = leader[g];
        leader[g] = (int32_t)i;
      } else if (second[g] < 0 || leads_core(t, &sched->threads[second[g]], affine, core)) {
        second[g] = (int32_t)i;
      }
    }
  }
  spread_leaders(sched, leader, second);
  int32_t best = -1;
  for (uint32_t g = 0; g < THREAD_CORE_COUNT; g++) {
    const int32_t i = leader[g];
    if (i < 0 || i == best) continue;
    const Sched_Thread *t = &sched->threads[i];
    if (affine && !scheduler_runs_on(sched, t, core)) continue;
    if (best < 0 || better_leader(t, &sched->threads[best], affine, core)) {
      best = i;
      *led = g;
    }
  }
  return best;
}

/* Free placement: the pick leads guest core `g`, where worse threads
 * pinned to g run. On the Switch it would preempt them; here they stop
 * first (request_stop, or a deferral inside a preemption-disabled
 * region) and the pick waits - the cores re-check when a run ends.
 * True if any still runs. */
static bool stop_worse_pinned(Scheduler *sched, const Sched_Thread *pick, uint32_t g) {
  bool running = false;
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    Sched_Thread *r = &sched->threads[i];
    if (!r->on_core || scheduler_priority(r) <= scheduler_priority(pick) || guest_cores_of(r) != ((uint64_t)1 << g)) continue;
    running = true;
    if (preemption_disabled(sched, r)) {
      defer_preemption(sched, r);
    } else if (sched->backend && sched->backend->request_stop) {
      sched->backend->request_stop(r->thread.cpu_state);
      sched->preemptions++;
    }
  }
  return running;
}

static int32_t pick(Scheduler *sched, bool affine, uint32_t core) {
  int32_t best = -1;
  bool busy = false;
  if (sched->host_cores > 1u && solo_count()) {
    for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
      const Sched_Thread *t = &sched->threads[i];
      if (!t->on_core) continue;
      if (solo(t)) return -1;
      busy = true;
    }
  }
  if (sched->host_cores > 1u) {
    uint32_t led = 0;
    best = pick_leaders(sched, affine, core, busy, &led);
    if (best >= 0 && pinned_priority(sched) && stop_worse_pinned(sched, &sched->threads[best], led)) return -1;
    if (best >= 0 && affine) sched->threads[best].held_back_at = 0; /* it runs (scheduler_pick only looks) */
    return best;
  }
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    const Sched_Thread *t = &sched->threads[i];
    if (t->state != THREAD_STATE_RUNNABLE || t->paused || t->on_core) continue;
    if (busy && solo(t)) continue;
    if (affine && !scheduler_runs_on(sched, t, core)) continue;
    if (best < 0 || better(t, &sched->threads[best], affine, core)) best = (int32_t)i;
  }
  return best;
}

int32_t scheduler_pick(Scheduler *sched) { return pick(sched, false, 0); }
int32_t scheduler_pick_for_core(Scheduler *sched, uint32_t core) { return pick(sched, true, core); }

/* Jumps time to `target`, or only up to the pacing limit: true if the
 * target was reached (its event is due). */
static bool jump_to(Scheduler *sched, uint64_t target) {
  if (target > sched->time_limit) {
    if (sched->time_limit > sched->ticks) sched->ticks = sched->time_limit;
    return false;
  }
  if (target > sched->ticks) sched->ticks = target;
  return true;
}

Scheduler_Status scheduler_idle(Scheduler *sched) {
  uint64_t earliest = SCHEDULER_WAIT_FOREVER;
  bool alive = false;
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    const Sched_Thread *t = &sched->threads[i];
    if (t->state == THREAD_STATE_WAITING) {
      alive = true;
      if (t->wake_at < earliest) earliest = t->wake_at;
    } else if (t->state == THREAD_STATE_CREATED) {
      alive = true;
    }
  }
  if (!alive) return SCHEDULER_EXITED;
  if (sched->device_wake_at < earliest) {
    /* A device signals first: jump there; its update runs next slice. */
    (void)jump_to(sched, sched->device_wake_at);
    return SCHEDULER_IDLE;
  }
  if (earliest == SCHEDULER_WAIT_FOREVER) {
    /* Nothing will wake on its own - unless a host-side event (a GPU
     * fence) does, which pacing waits for in wall time. */
    if (sched->time_limit != SCHEDULER_WAIT_FOREVER) {
      (void)jump_to(sched, sched->time_limit);
      return SCHEDULER_IDLE;
    }
    return SCHEDULER_DEADLOCK;
  }
  if (jump_to(sched, earliest)) scheduler_expire_timeouts(sched);
  return SCHEDULER_IDLE;
}

static bool pc_hist(void) {
  static int parsed;
  static bool on;
  if (!parsed) {
    parsed = 1;
    on = getenv("VOLAND_PC_HIST") != NULL;
  }
  return on;
}

/* Heavy hitters of the budget-ended runs' stop blocks (Misra-Gries: any
 * block above 1/(SCHEDULER_PC_HIST_BLOCKS + 1) of the samples stays). */
static void note_stop_pc(Sched_Thread *t, CPU_ExitReason exit_reason, uint64_t pc) {
  if (exit_reason != CPU_EXIT_CYCLES_ELAPSED) {
    t->other_runs++;
    return;
  }
  t->budget_runs++;
  const uint64_t block = pc >> SCHEDULER_PC_HIST_BLOCK_BITS;
  uint32_t empty = SCHEDULER_PC_HIST_BLOCKS;
  for (uint32_t i = 0; i < SCHEDULER_PC_HIST_BLOCKS; i++) {
    if (t->hist_hits[i] && t->hist_block[i] == block) {
      t->hist_hits[i]++;
      return;
    }
    if (!t->hist_hits[i] && empty == SCHEDULER_PC_HIST_BLOCKS) empty = i;
  }
  if (empty < SCHEDULER_PC_HIST_BLOCKS) {
    t->hist_block[empty] = block;
    t->hist_hits[empty] = 1;
    return;
  }
  for (uint32_t i = 0; i < SCHEDULER_PC_HIST_BLOCKS; i++) t->hist_hits[i]--;
}

Scheduler_Status scheduler_finish_run(Scheduler *sched, const CPU_Backend *backend, Sched_Thread *thread,
                                      uint64_t start_ticks, CPU_ExitReason exit_reason) {
  const uint64_t cycles = backend->get_cycles_consumed(thread->thread.cpu_state);
  if (start_ticks == sched->ticks) {
    /* Time did not move during the run (always so in serial mode): exact,
     * with the sub-tick remainder carried. */
    const uint64_t scaled = cycles * TICKS_PER_CYCLE_NUMERATOR + sched->cycle_remainder;
    sched->ticks += scaled / TICKS_PER_CYCLE_DENOMINATOR(sched);
    sched->cycle_remainder = scaled % TICKS_PER_CYCLE_DENOMINATOR(sched);
  } else {
    /* Another core moved time meanwhile: this run ends at its own start
     * plus its cycles, and time is the latest any core has reached
     * (docs/PARALLEL.md "Virtual time"). */
    const uint64_t end = start_ticks + cycles * TICKS_PER_CYCLE_NUMERATOR / TICKS_PER_CYCLE_DENOMINATOR(sched);
    if (end > sched->ticks) sched->ticks = end;
  }
  /* VOLAND_HOLD_CORE (=0 turns it off): a thread whose run ended because its
   * budget did, or with a call that neither blocked nor yielded, keeps the
   * front of its priority on its core, as on Horizon, where equal
   * priorities never time-slice and waking one does not switch to it;
   * yields and wakes go to the back. */
  const bool turn_goes_on =
      exit_reason == CPU_EXIT_CYCLES_ELAPSED || (exit_reason == CPU_EXIT_SVC && hold_after_svc() && !thread->gave_way);
  thread->last_run = ++sched->run_counter;
  thread->held = hold_core(sched) && turn_goes_on && thread->state == THREAD_STATE_RUNNABLE;
  thread->gave_way = false;
  /* Its budget ran out inside a preemption-disabled region: Horizon would
   * not have switched away, so it runs on (and is told it was deferred). */
  thread->no_preempt = exit_reason == CPU_EXIT_CYCLES_ELAPSED && thread->state == THREAD_STATE_RUNNABLE &&
                       preemption_disabled(sched, thread);
  if (thread->no_preempt) defer_preemption(sched, thread);
  thread->cycles_run += cycles;
  if (pc_hist()) note_stop_pc(thread, exit_reason, backend->get_pc(thread->thread.cpu_state));
  if (exit_reason != CPU_EXIT_SVC) thread->spinning = false; /* it ran its budget: real work */
  if (!thread->spinning) sched->work_epoch++;

  if (exit_reason == CPU_EXIT_FAULT || exit_reason == CPU_EXIT_BREAKPOINT) {
    if (!sched->process_crashed) {
      sched->process_crashed = true;
      sched->crash_pc = backend->get_pc(thread->thread.cpu_state);
      sched->crash_address = backend->get_fault_address(thread->thread.cpu_state);
    }
    log_error("[scheduler] thread %llu stopped: %s at pc=0x%010llx (address 0x%010llx)",
              (unsigned long long)thread->thread_id, exit_reason == CPU_EXIT_FAULT ? "fault" : "breakpoint",
              (unsigned long long)backend->get_pc(thread->thread.cpu_state),
              (unsigned long long)backend->get_fault_address(thread->thread.cpu_state));
    /* Its registers too: the browser shows error lines, not the CLI's dump. */
    const CPU_Register_File *regs = backend->get_register_file(thread->thread.cpu_state);
    for (uint32_t r = 0; r < SCHEDULER_CRASH_REGS; r += SCHEDULER_CRASH_REGS_PER_LINE)
      log_error("[scheduler]   x%u %llx %llx %llx %llx", r, (unsigned long long)regs->x[r],
                (unsigned long long)regs->x[r + 1u], (unsigned long long)regs->x[r + 2u],
                (unsigned long long)(r + 3u < SCHEDULER_CRASH_REGS ? regs->x[r + 3u] : regs->sp));
    return SCHEDULER_CRASHED;
  }
  if (sched->process_crashed) return SCHEDULER_CRASHED;
  if (sched->process_exited) return SCHEDULER_EXITED;
  return SCHEDULER_RAN;
}

void scheduler_kernel_enter(Scheduler *sched, const CPU_State *state) {
  if (sched && sched->parallel) parallel_kernel_enter(sched->parallel, state);
}

void scheduler_kernel_exit(Scheduler *sched) {
  if (sched && sched->parallel) parallel_kernel_exit(sched->parallel);
}

void scheduler_gpu_lock(Scheduler *sched) {
  if (sched && sched->parallel) parallel_gpu_lock(sched->parallel);
}

void scheduler_gpu_unlock(Scheduler *sched) {
  if (sched && sched->parallel) parallel_gpu_unlock(sched->parallel);
}

void scheduler_gpu_begin(Scheduler *sched, Kernel_Suspend *saved) {
  if (sched && sched->parallel) parallel_gpu_begin(sched->parallel, saved);
}

void scheduler_gpu_end(Scheduler *sched, const Kernel_Suspend *saved) {
  if (sched && sched->parallel) parallel_gpu_end(sched->parallel, saved);
}

/* Diagnostics: VOLAND_RUN_TRACE=FROM:TO (virtual ticks) logs every serial
 * run in that window - thread, start, cycles, how it ended, the pc. */
static void run_trace(const Scheduler *sched, const CPU_Backend *backend, Sched_Thread *thread, uint64_t start,
                      CPU_ExitReason exit_reason) {
  static int parsed;
  static uint64_t from, to;
  if (!parsed) {
    const char *spec = getenv("VOLAND_RUN_TRACE");
    char *end = NULL;
    parsed = spec ? 2 : 1;
    if (spec) {
      from = strtoull(spec, &end, 0);
      to = end && *end == ':' ? strtoull(end + 1, NULL, 0) : UINT64_MAX;
    }
  }
  if (parsed != 2 || start < from || start > to) return;
  (void)sched;
  log_info("[run] h%x %llu +%llu exit %d pc %llx", thread->handle, (unsigned long long)start,
           (unsigned long long)backend->get_cycles_consumed(thread->thread.cpu_state), (int)exit_reason,
           (unsigned long long)backend->get_pc(thread->thread.cpu_state));
}

/* Diagnostics: VOLAND_SERIAL_ROTATE=N - the serial scheduler takes guest
 * cores 0..N-1 in turn, one slice each, and runs that core's best thread:
 * the order several host cores give (a lower-priority thread of one core
 * runs while another core's better thread waits), deterministically. */
static uint32_t rotate_cores(void) {
  static int parsed;
  static uint32_t cores;
  if (!parsed) {
    parsed = 1;
    const char *spec = getenv("VOLAND_SERIAL_ROTATE");
    cores = spec ? (uint32_t)strtoul(spec, NULL, 0) : 0u;
    if (cores > THREAD_CORE_COUNT) cores = THREAD_CORE_COUNT;
  }
  return cores;
}
static int32_t pick_rotating(Scheduler *sched) {
  static uint32_t turn;
  const uint32_t cores = rotate_cores();
  for (uint32_t k = 0; k < cores; k++) {
    const uint32_t g = (turn + k) % cores;
    int32_t best = -1;
    for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
      const Sched_Thread *t = &sched->threads[i];
      if (t->state != THREAD_STATE_RUNNABLE || t->paused) continue;
      /* Guest cores past the rotation share its last one. */
      uint64_t mask = guest_cores_of(t), own = 0;
      for (uint32_t c = 0; c < THREAD_CORE_COUNT; c++)
        if ((mask >> c) & 1u) own |= (uint64_t)1 << (c < cores ? c : cores - 1u);
      if (!((own >> g) & 1u)) continue;
      if (best < 0 || leads_core(t, &sched->threads[best], false, 0)) best = (int32_t)i;
    }
    if (best >= 0) {
      turn = g + 1u;
      sched->threads[best].last_core = g; /* the core it runs on, for GetCurrentProcessorNumber */
      return best;
    }
  }
  return -1;
}

Scheduler_Status scheduler_tick(Scheduler *sched, const CPU_Backend *backend, uint64_t budget,
                                CPU_ExitReason *reason) {
  if (sched->process_crashed) return SCHEDULER_CRASHED;
  if (sched->process_exited) return SCHEDULER_EXITED;
  scheduler_expire_timeouts(sched);

  const int32_t index = rotate_cores() ? pick_rotating(sched) : scheduler_pick(sched);
  if (index < 0) return scheduler_idle(sched);

  Sched_Thread *thread = &sched->threads[index];
  sched->current = index;
  const uint64_t start_ticks = sched->ticks;
  thread->work_epoch_seen = sched->work_epoch;
  backend->set_sys_reg(thread->thread.cpu_state, CPU_SYSREG_CNTVCT_EL0, start_ticks);
  const CPU_ExitReason exit_reason = backend->run(thread->thread.cpu_state, budget);
  sched->current = -1;
  if (reason) *reason = exit_reason;
  run_trace(sched, backend, thread, start_ticks, exit_reason);
  return scheduler_finish_run(sched, backend, thread, start_ticks, exit_reason);
}

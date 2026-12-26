/**
 * Guest thread scheduler (§7): every guest thread is a green thread in
 * the one CPU worker. scheduler_tick() picks the highest-priority
 * runnable thread (round-robin within a priority, oldest-run first),
 * runs it for a bounded budget through the CPU backend, and dispatches on
 * the exit reason. Blocking SVCs never block the host: they mark the
 * current thread WAITING/SLEEPING here and return; the thread becomes
 * runnable again when something signals it or its timeout passes.
 *
 * Virtual time (§7 "Virtual time"): a tick counter at the Switch timer
 * frequency (19.2 MHz) advances by the cycles each run consumed, scaled
 * from the nominal 1.02 GHz CPU clock; it backs CNTVCT_EL0, GetSystemTick
 * and every timeout. When nothing is runnable it jumps straight to the
 * earliest wake time. Coupling to the wall clock is the frame-pacing
 * layer's business, not the scheduler's.
 *
 * Sync primitives are the scheduler's wait states (§12: mutexes and
 * condvars are built on ArbitrateLock/Unlock and the process-wide key
 * SVCs), implemented in svc_thread.c.
 */
#ifndef SWITCH_HLE_KERNEL_SCHEDULER_H
#define SWITCH_HLE_KERNEL_SCHEDULER_H

#include <stdbool.h>
#include <stdint.h>

#include "common/vmm.h"
#include "cpu/cpu.h"
#include "hle/kernel/thread.h"

#define SCHEDULER_MAX_THREADS 128u
#define SCHEDULER_MAX_WAIT_HANDLES 64u /* Horizon's WaitSynchronization limit */
#define SCHEDULER_TIMER_HZ 19200000ull
#define SCHEDULER_CPU_HZ 1020000000ull
#define SCHEDULER_WAIT_FOREVER UINT64_MAX

typedef enum Thread_Run_State {
  THREAD_STATE_FREE = 0,    /* slot unused */
  THREAD_STATE_CREATED,     /* CreateThread done, StartThread not yet */
  THREAD_STATE_RUNNABLE,
  THREAD_STATE_WAITING,     /* on a wait object, maybe with a timeout */
  THREAD_STATE_DEAD,        /* exited; handle still valid, signaled */
} Thread_Run_State;

typedef enum Wait_Kind {
  WAIT_NONE = 0,
  WAIT_SLEEP,          /* SleepThread: timeout only */
  WAIT_SYNCHRONIZATION,/* WaitSynchronization on handles */
  WAIT_ARBITER_LOCK,   /* ArbitrateLock: waiting for a mutex word */
  WAIT_CONDITION,      /* WaitProcessWideKeyAtomic: waiting on a key */
  WAIT_ADDRESS,        /* WaitForAddress */
  WAIT_OFF_CORE,       /* SetThreadActivity(Paused) on a thread running on another core
                        * (parallel mode): until it leaves the core. wait_address = its index. */
  WAIT_KINDS
} Wait_Kind;

/* WaitSynchronization handles a thread's wait accounting keeps apart. */
#define SCHEDULER_WAITED_HANDLES 8u

/* Blocks per thread VOLAND_PC_HIST keeps (heavy hitters: Misra-Gries). */
#define SCHEDULER_PC_HIST_BLOCKS 16u
#define SCHEDULER_PC_HIST_BLOCK_BITS 8u

typedef struct Sched_Thread {
  Guest_Thread thread;      /* cpu_state, TLS block, priority, core */
  Thread_Run_State state;
  uint32_t handle;          /* its own handle (the mutex owner tag) */
  uint64_t thread_id;
  bool owns_cpu_state;      /* false for the main thread (Emulator owns it) */
  bool handle_closed;       /* CloseHandle dropped its handle: reclaimed once dead */

  Wait_Kind wait;
  uint64_t wake_at;         /* virtual ticks; SCHEDULER_WAIT_FOREVER = no timeout */
  uint64_t wait_address;    /* mutex word / condvar key / WaitForAddress */
  uint64_t mutex_address;   /* condvar: the mutex to re-acquire */
  uint32_t wait_tag;        /* the value to write into a mutex word on acquire */
  uint32_t wait_handles[SCHEDULER_MAX_WAIT_HANDLES];
  uint32_t wait_handle_count;
  bool cancel_pending;      /* CancelSynchronization before the wait */
  uint64_t wait_sequence;   /* FIFO order among waiters of equal priority */
  /* Priority inheritance, as on Horizon: a thread that holds mutexes runs
   * at the best priority among the threads waiting for them, when better
   * than its own (thread.priority) - scheduler_priority(). Zero = none. */
  uint32_t lock_owner;      /* waiting for a mutex: 1 + the index of the thread that owns it */
  uint32_t lock_waiters;    /* threads whose lock_owner this one is */
  uint32_t inherited;       /* 1 + the best priority among them */
  uint64_t core_mask;       /* affinity mask (guest cores; honoured with parallel cores) */
  bool paused;              /* svcSetThreadActivity(Paused): never picked until resumed */
  bool on_core;             /* inside backend->run on some host thread (parallel mode, docs/PARALLEL.md) */
  uint32_t last_core;       /* parallel mode: the core it last ran on (affinity) */
  bool spinning;            /* its last run was a short poll ending in a yield or short sleep (scheduler_alone) */
  uint64_t poll_wake_at;    /* a coalesced poll sleep: the wake it asked for; 0 = not coalesced */
  uint64_t work_epoch_seen; /* Scheduler.work_epoch when it was last picked */
  uint64_t last_run;        /* round-robin stamp */
  bool held;                /* its run ended but not its turn: first among its core's equal priorities (VOLAND_HOLD_CORE) */
  bool gave_way;            /* during this run it yielded or blocked: its turn is over */
  bool no_preempt;          /* its slice ended with preemption disabled (TLS): it runs on before anything else */
  uint64_t held_back_at;    /* free placement: ticks + 1 when a better thread pinned to its core first kept it waiting; 0 = not */
  uint64_t cycles_run;      /* guest cycles it has run (diagnostics: where guest time goes) */
  uint64_t run_ns;          /* host time inside the backend on parallel cores (sampled estimate; diagnostics) */
  /* VOLAND_PC_HIST=1 (diagnostics): runs ended by the budget, with the
   * heaviest 256-byte guest code blocks among their stop PCs (an unbiased
   * sample of what the thread executes), and runs ended otherwise. */
  uint64_t budget_runs, other_runs;
  /* Diagnostics: virtual ticks spent waiting since the last [threads]
   * dump, by kind, and WaitSynchronization's by its first handle (the
   * first SCHEDULER_WAITED_HANDLES seen) - what a thread waits on. */
  uint64_t wait_began;
  uint64_t waited[WAIT_KINDS];
  uint32_t waits[WAIT_KINDS];
  uint64_t waited_lock[SCHEDULER_WAITED_HANDLES]; /* mutex words and condvar keys, likewise */
  uint64_t waited_lock_ticks[SCHEDULER_WAITED_HANDLES];
  uint32_t waited_lock_count[SCHEDULER_WAITED_HANDLES];
  uint32_t waited_handle[SCHEDULER_WAITED_HANDLES];
  uint64_t waited_handle_ticks[SCHEDULER_WAITED_HANDLES];
  /* Diagnostics (VOLAND_READY_STATS=1, parallel mode): host time from
   * scheduler_wake to the thread's next run on a core, since the last
   * [threads] dump - how long a woken thread waits for a host core. */
  uint64_t ready_since_ns; /* 0: not timed */
  uint64_t ready_wait_ns, ready_wait_max_ns;
  uint32_t readies;
  uint64_t hist_block[SCHEDULER_PC_HIST_BLOCKS];
  uint64_t hist_hits[SCHEDULER_PC_HIST_BLOCKS];
} Sched_Thread;

typedef struct Parallel Parallel; /* hle/kernel/parallel.h */

typedef struct Scheduler {
  Sched_Thread threads[SCHEDULER_MAX_THREADS];
  const CPU_Backend *backend; /* set by scheduler_init's caller; reaches woken threads' registers */
  VMM_Context *vmm;         /* threads' TLS (preemption disable) */
  uint64_t preemptions_deferred; /* slice ends and wakes that found preemption disabled */
  uint64_t preemptions;     /* runs a better woken thread stopped early (VOLAND_PREEMPT) */
  uint64_t ticks;           /* virtual time */
  /* The earliest time a device (vsync) will signal something, or
   * SCHEDULER_WAIT_FOREVER. Set by the Emulator before each tick: when
   * every thread waits, time jumps here instead of reporting deadlock. */
  uint64_t device_wake_at;
  /* Set (atomically) by the GPU thread when a syncpoint moves: the devices
   * run at the next chance instead of at device_wake_at, so a guest thread
   * waiting on that fence wakes within a core's idle poll rather than at
   * the next vsync or audio period (parallel.c). */
  uint32_t device_poke;
  /* Wall-clock pacing (emulator_set_pacing): idle jumps never take virtual
   * time past this (wall time plus a small lead); SCHEDULER_WAIT_FOREVER
   * = no limit. Host-side events (GPU fences from the GPU worker) arrive in
   * wall time - racing ahead would expire the guest's timeouts on them. */
  uint64_t time_limit;
  uint64_t cycle_remainder; /* sub-tick cycles carried between runs */
  uint32_t cpu_percent;     /* virtual CPU clock, % of SCHEDULER_CPU_HZ (scheduler_set_cpu_percent) */
  uint64_t run_counter;
  uint64_t wait_counter;
  uint64_t lone_yields;     /* yields slept to the next wake (scheduler_alone) */
  uint64_t polling_yields;  /* yields after a short run (marked spinning) */
  uint64_t coalesced_polls; /* short poll sleeps stretched to the next real event */
  uint32_t coalesced_waiting; /* threads sleeping a coalesced poll now */
  /* Runs finished by non-pollers. A poller whose run overlapped one (on
   * another core) may have polled before that work was published, so it
   * must not stretch its sleep. Serially it never moves within a run. */
  uint64_t work_epoch;
  /* Poll coalescing (docs/PARALLEL.md "Polling threads"), on by default:
   * pollers wait for real events instead of re-polling while nothing that
   * works can run. Off = the plain scheduler, bit for bit. */
  bool poll_coalescing;
  uint64_t next_thread_id;
  /* Index of the running thread, -1 outside run. In parallel mode it
   * names the thread whose SVC holds the kernel lock (scheduler_kernel_enter). */
  int32_t current;
  Parallel *parallel;       /* NULL: serial (the default); see parallel.h */
  /* Host cores running guest threads (parallel.c); 0 = serial. Guest core
   * g maps to host core g % host_cores, and a host core only runs threads
   * whose affinity includes a guest core mapped to it - so threads pinned
   * to one guest core never run at once, as on the Switch (games keep
   * per-core data without locks). */
  uint32_t host_cores;
  /* Each thread runs only on the host core of its ideal (preferred) guest
   * core, when its affinity allows it: threads that share an ideal core
   * never run at once (emulator_set_pin_ideal_cores; docs/PARALLEL.md
   * "Pinned cores"). Fewer threads run in parallel. */
  bool pin_ideal;
  /* Free placement: any host core runs any thread, affinity aside (it is
   * reported - GetCurrentProcessorNumber answers as without it - but not
   * enforced), so threads pinned to one guest core may run at once. Not
   * the Switch's rule; for titles that pile their threads onto one guest
   * core, which a host core cannot carry at full speed
   * (emulator_set_free_placement; docs/PARALLEL.md "Free placement"). */
  bool free_placement;
  bool process_exited;
  bool process_crashed;     /* svcBreak or an unhandled fault */
  uint64_t crash_pc;
  uint64_t crash_address;
} Scheduler;

typedef enum Scheduler_Status {
  SCHEDULER_RAN,       /* a thread ran (exit reason in *reason) */
  SCHEDULER_IDLE,      /* nothing runnable; time advanced to the next wake */
  SCHEDULER_DEADLOCK,  /* nothing runnable and nothing will ever wake */
  SCHEDULER_EXITED,    /* ExitProcess, or every thread exited */
  SCHEDULER_CRASHED,   /* svcBreak or a fault the HLE could not resolve */
} Scheduler_Status;

void scheduler_init(Scheduler *sched, const CPU_Backend *backend, VMM_Context *vmm);

/* The virtual CPU's clock as a percentage of the Switch's (100 = 1.02 GHz,
 * clamped to SCHEDULER_CPU_PERCENT_MIN..MAX): more guest instructions per
 * virtual second, for titles whose threads share one host core (the
 * serial scheduler) while the host has time to spare. Guest timers are
 * unchanged. */
#define SCHEDULER_CPU_PERCENT_MIN 100u
#define SCHEDULER_CPU_PERCENT_MAX 800u
void scheduler_set_cpu_percent(Scheduler *sched, uint32_t percent);

/* Allocates a slot for a thread. NULL when full. The caller fills
 * `thread`, `handle` and sets the state. */
Sched_Thread *scheduler_new_thread(Scheduler *sched);
void scheduler_free_thread(Scheduler *sched, Sched_Thread *thread);

Sched_Thread *scheduler_current(Scheduler *sched);
Sched_Thread *scheduler_thread_by_state(Scheduler *sched, const CPU_State *state);

/* Runs one slice. `backend` drives the chosen thread for `budget` cycles. */
Scheduler_Status scheduler_tick(Scheduler *sched, const CPU_Backend *backend, uint64_t budget,
                                CPU_ExitReason *reason);

/* Blocks the current thread (called from inside an SVC handler). The
 * thread's X0 result is written when it wakes (scheduler_wake). */
void scheduler_block(Scheduler *sched, Sched_Thread *thread, Wait_Kind kind, uint64_t timeout_ns);

/* Wakes `thread` with `result` in W0 (and leaves the rest of its
 * registers to the caller, who sets e.g. the WaitSynchronization index). */
void scheduler_wake(Scheduler *sched, Sched_Thread *thread, uint32_t result);

/* A blocked thread's wait becomes one of `kind` (a condition variable's
 * waiter moved to its mutex): the wait accounting closes the old wait and
 * starts the new one now. Its wake_at is left to the caller. */
void scheduler_rewait(Scheduler *sched, Sched_Thread *thread, Wait_Kind kind);

/* The priority `thread` is scheduled at: its own, or a better one lent by
 * a thread waiting for a mutex it holds (VOLAND_LOCK_INHERIT=0: its own). */
uint32_t scheduler_priority(const Sched_Thread *thread);
/* `waiter` now waits for a mutex that `owner` holds (NULL: unknown); it
 * lends its priority until it is woken. */
void scheduler_lock_wait(Scheduler *sched, Sched_Thread *waiter, Sched_Thread *owner);
/* The mutex at `address` goes to `next`, one of its waiters: the others
 * now wait for, and lend to, `next`. Before waking it. */
void scheduler_lock_handed(Scheduler *sched, Sched_Thread *next, uint64_t address);
/* `thread`'s own priority changed (svcSetThreadPriority). */
void scheduler_priority_changed(Scheduler *sched, Sched_Thread *thread);

/* Diagnostics for freezes: each thread's latest kernel mutex and condvar
 * events (svc_thread.c), printed by the thread dump for threads stuck on
 * a mutex and for the thread its word names as owner. Kept beside the
 * scheduler, not in Sched_Thread, so save states do not change. */
#define SCHEDULER_SYNC_HISTORY 16u
typedef enum Sync_Event {
  SYNC_NONE = 0,
  SYNC_LOCK_WAIT,    /* ArbitrateLock blocked: mutex, its word */
  SYNC_LOCK_SKIP,    /* ArbitrateLock returned at once (the word moved on): mutex, its word */
  SYNC_RELEASE,      /* ArbitrateUnlock or a condvar wait released a mutex: mutex, the word written */
  SYNC_HANDED,       /* a release gave it the mutex: mutex, the word written */
  SYNC_COND_WAIT,    /* WaitProcessWideKeyAtomic blocked: key, its mutex's low word */
  SYNC_COND_TAKEN,   /* signalled, its mutex was free and is now its own: mutex, the tag */
  SYNC_COND_TO_LOCK, /* signalled, its mutex is held: now waits on the mutex; mutex, the word */
  SYNC_TIMEOUT,      /* a timed wait expired: its address, the wait kind */
  SYNC_SIGNAL,       /* SignalProcessWideKey: key, threads woken */
  SYNC_ADDR_WAIT,    /* WaitForAddress blocked: address, its word */
  SYNC_ADDR_SIGNAL,  /* SignalToAddress: address, threads woken */
  SYNC_COND_RELEASE, /* a condvar wait released its mutex: mutex, the word written */
  SYNC_COND_WAIT_TIMED, /* WaitProcessWideKeyAtomic with a timeout blocked: key, its mutex's low word */
} Sync_Event;
void scheduler_note_sync(Scheduler *sched, const Sched_Thread *thread, Sync_Event event, uint64_t address,
                         uint32_t value);
/* Logs `thread`'s sync history, oldest first, each line prefixed `label`. */
void scheduler_log_sync(const Scheduler *sched, const Sched_Thread *thread, const char *label);
/* Logs the process's latest SCHEDULER_SYNC_TIMELINE sync events, all threads, oldest first,
 * then the history of each thread waiting for good that took part in the
 * last SCHEDULER_SYNC_RECENT_TICKS of it. */
#define SCHEDULER_SYNC_TIMELINE 128u
#define SCHEDULER_SYNC_RECENT_TICKS 19200000ull /* one second of virtual time */
void scheduler_log_sync_timeline(const Scheduler *sched);

/* Runs this short (in cycles) that end in a yield or a short sleep are
 * polls: the thread is waiting for work, not doing it (Unity's job
 * workers: ~2k cycles a turn, then SleepThread(25us)). Longer runs are
 * work - Animal Crossing's parallel-for executors yield after every
 * ~9.5k-cycle item. */
#define SCHEDULER_SPIN_RUN_CYCLES 4096u
/* The longest SleepThread treated as a poll interval. */
#define SCHEDULER_POLL_SLEEP_MAX_NS 100000u

/* SleepThread(ns) by `self` (svc_thread.c): yields and short sleeps after
 * a short run are polls. With poll coalescing on and nothing but pollers
 * runnable or on a core, the poller sleeps until the next real event -
 * another thread's wake or a device event - instead of polling until
 * then; scheduler_expire_timeouts undoes that the moment anything else can
 * run, so nothing a working thread enqueues is noticed later than before. */
void scheduler_poll_sleep(Scheduler *sched, Sched_Thread *self, int64_t ns, uint64_t run_cycles);

/* A yield with nothing else to run (svc_thread.c, SleepThread(0)): true if
 * no thread but `self` is runnable or on a core - other than threads that
 * are only spinning themselves (Sched_Thread.spinning: two idle job
 * workers would otherwise keep each other awake) - and *wake_at is then the
 * earliest time anything can change - the next timeout or device event,
 * SCHEDULER_WAIT_FOREVER if none. Sleeping `self` until then is what the
 * idle jump would do anyway, minus the spinning (docs/PARALLEL.md). */
bool scheduler_alone(const Scheduler *sched, const Sched_Thread *self, uint64_t *wake_at);

/* `thread` left its core (parallel mode): wakes the WAIT_OFF_CORE waiters on it. */
void scheduler_wake_off_core_waiters(Scheduler *sched, const Sched_Thread *thread);

/* Ends every run in progress at its next block (request_stop), as if its
 * budget had run out - not a thread inside a preemption-disabled region.
 * Under the kernel lock; for the end of a free-running burst
 * (docs/PARALLEL.md). Returns how many it asked. */
uint32_t scheduler_stop_runs(Scheduler *sched);

/* Marks a thread dead and wakes every WaitSynchronization on it. */
void scheduler_exit_thread(Scheduler *sched, Sched_Thread *thread, const CPU_Backend *backend);

uint64_t scheduler_ns_to_ticks(uint64_t ns);

/* The kernel lock around HLE entered from guest code (SVC handlers). In
 * serial mode both are no-ops; in parallel mode enter takes the lock and
 * points `current` at the calling thread, exit releases it. */
void scheduler_kernel_enter(Scheduler *sched, const CPU_State *state);
void scheduler_kernel_exit(Scheduler *sched);

/* GPU work and the kernel lock (docs/PARALLEL.md "GPU work"). One GPU lock
 * serialises everything that touches the GPU command processor and the
 * renderer. It is always taken with the kernel lock held, never the other
 * way round. scheduler_gpu_begin also releases the kernel lock (for a
 * GPFIFO submission: other cores' SVCs go on meanwhile) and
 * scheduler_gpu_end takes it back after releasing the GPU lock. No-ops in
 * serial mode. */
typedef struct Kernel_Suspend {
  int32_t current;        /* the SVC's thread */
  int32_t saved_current;  /* what its kernel_exit restores */
} Kernel_Suspend;
void scheduler_gpu_lock(Scheduler *sched);
void scheduler_gpu_unlock(Scheduler *sched);
void scheduler_gpu_begin(Scheduler *sched, Kernel_Suspend *saved);
void scheduler_gpu_end(Scheduler *sched, const Kernel_Suspend *saved);

/* Building blocks of scheduler_tick, shared with the parallel scheduler
 * (parallel.c). All require the kernel lock in parallel mode. */
void scheduler_expire_timeouts(Scheduler *sched);
/* The best runnable thread not already on a core, or -1. */
int32_t scheduler_pick(Scheduler *sched);
/* The same, for parallel core `core`: among threads of equal priority it
 * prefers one that last ran on this core (its code is in this core's JIT
 * cache, docs/PARALLEL.md "Affinity"), then round-robin order. */
int32_t scheduler_pick_for_core(Scheduler *sched, uint32_t core);

/* Whether host core `core` may run `t` (always, when serial). */
bool scheduler_runs_on(const Scheduler *sched, const Sched_Thread *t, uint32_t core);

/* The guest core `t` reports (GetCurrentProcessorNumber): the one its host
 * core stands for while it runs on one, else its ideal core. */
uint32_t scheduler_guest_core(const Scheduler *sched, const Sched_Thread *t);
/* Nothing runnable: advance time to the next wake (IDLE), or report
 * EXITED / DEADLOCK - scheduler_tick's no-thread path. */
Scheduler_Status scheduler_idle(Scheduler *sched);
/* Accounts a finished run of `thread` that started at virtual time
 * `start_ticks`: advances time, stamps round-robin order, and records a
 * crash. Returns SCHEDULER_RAN, _CRASHED or _EXITED. */
Scheduler_Status scheduler_finish_run(Scheduler *sched, const CPU_Backend *backend, Sched_Thread *thread,
                                      uint64_t start_ticks, CPU_ExitReason exit_reason);

#endif /* SWITCH_HLE_KERNEL_SCHEDULER_H */

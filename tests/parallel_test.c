/**
 * Parallel guest threads (docs/PARALLEL.md), with real ARM64 programs on
 * the interpreter (the programs in tests/guest):
 *
 *   1. Serial equivalence: one core (one host thread besides the driver)
 *      gives exactly the serial scheduler's result - the same slices,
 *      SVCs, virtual time and output - at every budget.
 *   2. Two and three cores: every program still completes correctly,
 *      including tests/guest/atomics.s, whose three workers increment
 *      shared counters with LDXR/STXR loops while really running at
 *      once (a lost update fails it), and repeated rounds of the
 *      condvar producer/consumer (a lost wakeup deadlocks it).
 *   3. Host calls from a core reach the driver thread (parallel_on_driver).
 */
#define _POSIX_C_SOURCE 200809L /* nanosleep under -std=c11 (Emscripten) */
#define CHECK_NAME "parallel_test"
#include "check.h"

#include "guest_fixture.h"
#include "guest/atomics.inc"
#include "guest/condvar.inc"
#include "guest/events.inc"
#include "guest/threads.inc"
#include "guest/yieldspin.inc"
#include "guest/busyfeed.inc"
#include "guest/polls.inc"
#include "guest/preemptoff.inc"
#include "guest/mutexes.inc"
#include "guest/mutexes32.inc"
#include "hle/kernel/parallel.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static Guest_Run g_run; /* Emulator is large; keep it off the stack */

/* The interpreter, or the JIT in a CPU_BACKEND=jit build (per-host-thread
 * code caches; natively it runs the interpreter's loop). */
#ifdef SWITCH_CPU_BACKEND_JIT
#define TEST_BACKEND (&CPU_BACKEND_JIT)
#else
#define TEST_BACKEND (&CPU_BACKEND_INTERPRETER)
#endif

typedef struct Program {
  const char *name;
  const uint8_t *code;
  size_t size;
  const char *expected;
  bool a32; /* an AArch32 program, booted as a 32-bit process */
} Program;

static const Program k_programs[] = {
    {"threads", k_guest_threads, sizeof(k_guest_threads), "counter 2000, sleep ok", false},
    {"condvar", k_guest_condvar, sizeof(k_guest_condvar), "sum 125250, timeouts ok", false},
    {"events", k_guest_events, sizeof(k_guest_events), "signal, reset, timeout, close ok", false},
    {"atomics", k_guest_atomics, sizeof(k_guest_atomics), "counters 150000 ok", false},
    {"yieldspin", k_guest_yieldspin, sizeof(k_guest_yieldspin), "flag seen", false},
    {"busyfeed", k_guest_busyfeed, sizeof(k_guest_busyfeed), "job taken", false},
    {"polls", k_guest_polls, sizeof(k_guest_polls), "picked up promptly", false},
    {"preemptoff", k_guest_preemptoff, sizeof(k_guest_preemptoff), "counter 600", false},
    {"mutexes", k_guest_mutexes, sizeof(k_guest_mutexes), "counter 60000 ok", false},
    {"mutexes32", k_guest_mutexes32, sizeof(k_guest_mutexes32), "counter 60000 ok", true},
};
#define PROGRAM_COUNT (sizeof(k_programs) / sizeof(k_programs[0]))
#define MAX_SLICES 20000000ull

typedef struct Outcome {
  Emulator_Status status;
  uint64_t slices, svcs, ticks;
  char output[GUEST_OUTPUT_BYTES];
} Outcome;

/* Boots `program` (a 32-bit process for an AArch32 one) with `cores` host cores (0: serial). */
static void boot_program(const Program *program, uint32_t cores) {
  if (program->a32) {
    guest_boot_a32(&g_run, TEST_BACKEND, program->code, program->size, cores);
    return;
  }
  guest_boot(&g_run, TEST_BACKEND, program->code, program->size);
  if (cores) CHECK(emulator_set_host_cores(&g_run.emu, cores) == cores);
}

static void run_program(const Program *program, uint32_t cores, uint64_t budget, Outcome *out) {
  boot_program(program, cores);
  out->status = guest_run(&g_run, budget, MAX_SLICES);
  out->slices = g_run.slices;
  out->svcs = g_run.emu.hle.svc_call_count;
  out->ticks = g_run.emu.scheduler.ticks;
  memcpy(out->output, g_run.output, sizeof(out->output));
  guest_shutdown(&g_run);
}

static void check_completes(const Program *program, uint32_t cores, uint64_t budget, const Outcome *o) {
  if (o->status == EMULATOR_EXITED && strstr(o->output, program->expected) != NULL) return;
  fprintf(stderr, "%s, %u core(s), budget %llu: status %d after %llu slices, output: %s\n", program->name, cores,
          (unsigned long long)budget, (int)o->status, (unsigned long long)o->slices, o->output);
  CHECK(false);
}

static void test_serial_equivalence(void) {
  static const uint64_t budgets[] = {7, 31, 100, 997, 100000};
  static Outcome serial, one;
  for (size_t p = 0; p < PROGRAM_COUNT; p++)
  for (size_t i = 0; i < sizeof(budgets) / sizeof(budgets[0]); i++) {
    run_program(&k_programs[p], 0, budgets[i], &serial);
    run_program(&k_programs[p], 1, budgets[i], &one);
    check_completes(&k_programs[p], 0, budgets[i], &serial);
    if (serial.slices != one.slices || serial.svcs != one.svcs || serial.ticks != one.ticks ||
        strcmp(serial.output, one.output) != 0) {
      fprintf(stderr, "%s budget %llu: serial %llu slices %llu SVCs %llu ticks, one core %llu / %llu / %llu\n",
              k_programs[p].name, (unsigned long long)budgets[i], (unsigned long long)serial.slices,
              (unsigned long long)serial.svcs, (unsigned long long)serial.ticks, (unsigned long long)one.slices,
              (unsigned long long)one.svcs, (unsigned long long)one.ticks);
      CHECK(false);
    }
  }
  printf("[parallel_test] one core == serial for %zu programs x %zu budgets\n", PROGRAM_COUNT,
         sizeof(budgets) / sizeof(budgets[0]));
}

static void test_multicore(void) {
  static const uint64_t budgets[] = {31, 997, 100000};
  static Outcome o;
  for (uint32_t cores = 2; cores <= 3; cores++)
  for (size_t p = 0; p < PROGRAM_COUNT; p++)
  for (size_t i = 0; i < sizeof(budgets) / sizeof(budgets[0]); i++) {
    run_program(&k_programs[p], cores, budgets[i], &o);
    check_completes(&k_programs[p], cores, budgets[i], &o);
    printf("[parallel_test] %-8s %u cores budget %6llu: %llu slices, %llu SVCs, virtual time %llu ticks\n",
           k_programs[p].name, cores, (unsigned long long)budgets[i], (unsigned long long)o.slices,
           (unsigned long long)o.svcs, (unsigned long long)o.ticks);
  }
}

/* Races are rare events: give them chances. atomics.s checks exclusives
 * (a lost update fails it); condvar.s hands 500 items between two threads
 * through a mutex and two condition variables, so a lost wakeup in the
 * kernel's condvar/mutex handling (svc_thread.c) deadlocks it. polls.s
 * catches a poller stretching its sleep after work finished on another
 * core while it polled (the work epoch, scheduler.h). */
static void test_stress(void) {
  static Outcome o;
  static const struct { size_t program; uint32_t cores; uint64_t budget; } runs[] = {
      {3, 3, 50000}, {1, 2, 997}, {1, 3, 997}, {1, 2, 100000},
      {6, 3, 997}, {6, 2, 31}, {6, 3, 31},
      {8, 3, 997}, {8, 3, 31}, {8, 2, 100000}, {9, 3, 997}, {9, 3, 31}, {9, 2, 100000},
  };
  for (size_t k = 0; k < sizeof(runs) / sizeof(runs[0]); k++) {
    for (uint32_t round = 0; round < 20u; round++) {
      run_program(&k_programs[runs[k].program], runs[k].cores, runs[k].budget, &o);
      check_completes(&k_programs[runs[k].program], runs[k].cores, runs[k].budget, &o);
    }
    printf("[parallel_test] %s: 20 rounds on %u cores (budget %llu), no lost update or wakeup\n",
           k_programs[runs[k].program].name, runs[k].cores, (unsigned long long)runs[k].budget);
  }
}

/* A yield with nothing else runnable sleeps until the next wake
 * (svc_thread.c): the spinner waits out the worker's 1ms sleep in a few
 * SVCs, not one per spin. */
/* Without the rule: ~204,000 SVCs. Serially the bound is tight; with real
 * cores spinners race each other's poll marks for a while, so the bound
 * only checks the order of magnitude. */
#define YIELDSPIN_MAX_SVCS 32u
#define YIELDSPIN_MAX_SVCS_MULTICORE 2000u
static void test_yield_alone(void) {
  static Outcome o;
  for (uint32_t cores = 0; cores <= 3; cores++) {
    run_program(&k_programs[4], cores, 997, &o);
    check_completes(&k_programs[4], cores, 997, &o);
    if (o.svcs > (cores >= 2u ? YIELDSPIN_MAX_SVCS_MULTICORE : YIELDSPIN_MAX_SVCS)) {
      fprintf(stderr, "yieldspin, %u core(s): %llu SVCs\n", cores, (unsigned long long)o.svcs);
      CHECK(false);
    }
  }
  printf("[parallel_test] a lone yield sleeps to the next wake (<= %u SVCs serially, <= %u on 2-3 cores)\n",
         YIELDSPIN_MAX_SVCS, YIELDSPIN_MAX_SVCS_MULTICORE);
  /* Serially, a polling worker waits for the computing main thread rather
   * than taking a turn every rotation (997-cycle slices: ~3000 rotations). */
  run_program(&k_programs[5], 0, 997, &o);
  check_completes(&k_programs[5], 0, 997, &o);
  if (o.svcs > YIELDSPIN_MAX_SVCS) {
    fprintf(stderr, "busyfeed, serial: %llu SVCs\n", (unsigned long long)o.svcs);
    CHECK(false);
  }
  printf("[parallel_test] a polling thread yields to working threads (%llu SVCs)\n", (unsigned long long)o.svcs);
}

/* Poll coalescing: 25us pollers wait for real events (fewer SVCs) and
 * still pick up work promptly (polls.s checks the latency in-guest); off,
 * the plain scheduler polls on schedule. */
static void test_poll_coalescing(void) {
  static Outcome on, off;
  for (uint32_t cores = 0; cores <= 3; cores++) {
    run_program(&k_programs[6], cores, 997, &on);
    check_completes(&k_programs[6], cores, 997, &on);
  }
  guest_boot(&g_run, TEST_BACKEND, k_programs[6].code, k_programs[6].size);
  emulator_set_poll_coalescing(&g_run.emu, false);
  off.status = guest_run(&g_run, 997, MAX_SLICES);
  off.svcs = g_run.emu.hle.svc_call_count;
  memcpy(off.output, g_run.output, sizeof(off.output));
  guest_shutdown(&g_run);
  check_completes(&k_programs[6], 0, 997, &off);
  run_program(&k_programs[6], 0, 997, &on);
  if (on.svcs * 2u > off.svcs) {
    fprintf(stderr, "polls: %llu SVCs coalesced vs %llu plain\n", (unsigned long long)on.svcs,
            (unsigned long long)off.svcs);
    CHECK(false);
  }
  printf("[parallel_test] poll coalescing: %llu SVCs vs %llu plain, work still picked up promptly (0-3 cores)\n",
         (unsigned long long)on.svcs, (unsigned long long)off.svcs);
}

/* Free-running mode (docs/PARALLEL.md): no slices; the program runs in
 * bursts of host time until it stops. */
#define FREE_BURST_MS 5u
#define FREE_MAX_BURSTS 20000u
static void run_free(const Program *program, uint32_t cores, uint64_t budget, Outcome *out) {
  boot_program(program, cores);
  emulator_set_free_running(&g_run.emu, true);
  Emulator_Status status = EMULATOR_RUNNING;
  uint64_t bursts = 0;
  while ((status == EMULATOR_RUNNING || status == EMULATOR_IDLE) && bursts < FREE_MAX_BURSTS) {
    status = emulator_run_for(&g_run.emu, FREE_BURST_MS, budget);
    bursts++;
  }
  out->status = status;
  out->slices = bursts;
  out->svcs = g_run.emu.hle.svc_call_count;
  out->ticks = g_run.emu.scheduler.ticks;
  memcpy(out->output, g_run.output, sizeof(out->output));
  guest_shutdown(&g_run);
}

static void test_free_running(void) {
  static Outcome o;
  static const uint64_t budgets[] = {997, 100000};
  for (uint32_t cores = 2; cores <= 3; cores++)
  for (size_t p = 0; p < PROGRAM_COUNT; p++)
  for (size_t i = 0; i < sizeof(budgets) / sizeof(budgets[0]); i++) {
    run_free(&k_programs[p], cores, budgets[i], &o);
    check_completes(&k_programs[p], cores, budgets[i], &o);
  }
  static const size_t stressed[] = {3, 1, 6, 8, 9}; /* atomics, condvar, polls, mutexes, mutexes32 */
  for (size_t k = 0; k < sizeof(stressed) / sizeof(stressed[0]); k++) {
    for (uint32_t round = 0; round < 20u; round++) {
      run_free(&k_programs[stressed[k]], 3, 997, &o);
      check_completes(&k_programs[stressed[k]], 3, 997, &o);
    }
  }
  printf("[parallel_test] free-running: every program on 2-3 cores; atomics, condvar, polls, mutexes, mutexes32 20 rounds on 3\n");
}

/* parallel_log_cores (the stuck-core diagnostics, also the [threads]
 * dump's last lines): safe on no scheduler, and between bursts of a real
 * 3-core free run, where it reads each core's state and a running
 * thread's pc without the kernel lock. */
static void test_log_cores(void) {
  parallel_log_cores(NULL);
  boot_program(&k_programs[1], 3); /* condvar */
  emulator_set_free_running(&g_run.emu, true);
  for (uint32_t burst = 0; burst < 4u; burst++) {
    (void)emulator_run_for(&g_run.emu, FREE_BURST_MS, 997);
    parallel_log_cores(g_run.emu.parallel);
  }
  emulator_dump_threads(&g_run.emu, false);
  guest_shutdown(&g_run);
  printf("[parallel_test] core states logged between free-run bursts\n");
}

/* Wall-clock pacing (emulator_set_pacing): virtual time keeps up with wall
 * time, so a CPU-bound program ends with at least ~all of the wall time
 * it took in virtual ticks; unpaced it falls far behind. The programs'
 * own checks (sleeps, tick deltas) still pass. Serial and 3 cores. */
static uint64_t wall_ns(void) {
  struct timespec ts;
  timespec_get(&ts, TIME_UTC);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* Longer than the polls program's 11 ms of sleeps with room to spare. */
#define PACED_BURST_MS 60u
/* The paced run lasts a few ms of wall time: a busy host's one late
 * slice is a large share of that, so the keep-up check allows this much
 * on top of its ratio (it failed 1 run in 3 at host load 4). */
#define PACED_SLACK_NS 2000000ull

static void test_pacing(void) {
  for (uint32_t cores = 0; cores <= 3; cores += 3) {
    for (int paced = 0; paced <= 1; paced++) {
      guest_boot(&g_run, TEST_BACKEND, k_programs[3].code, k_programs[3].size);
      if (cores) CHECK(emulator_set_host_cores(&g_run.emu, cores) == cores);
      emulator_set_pacing(&g_run.emu, paced != 0);
      const uint64_t t0 = wall_ns();
      const Emulator_Status status = guest_run(&g_run, 997, MAX_SLICES);
      const uint64_t wall_ticks = scheduler_ns_to_ticks(wall_ns() - t0);
      const uint64_t ticks = g_run.emu.scheduler.ticks;
      CHECK(status == EMULATOR_EXITED && strstr(g_run.output, k_programs[3].expected) != NULL);
      printf("[parallel_test] pacing %s, %u core(s): %llu virtual ticks for %llu wall ticks\n", paced ? "on" : "off",
             cores, (unsigned long long)ticks, (unsigned long long)wall_ticks);
      /* keeps up (the first slice sets the origin) */
      if (paced) CHECK((ticks + scheduler_ns_to_ticks(PACED_SLACK_NS)) * 10u >= wall_ticks * 8u);
      guest_shutdown(&g_run);
    }
    /* Waiting is paced too: a program that sleeps 11 ms must not race
     * ahead of wall time (host-side events, e.g. GPU fences, arrive in wall
     * time); unpaced it finishes in well under a millisecond. */
    guest_boot(&g_run, TEST_BACKEND, k_programs[6].code, k_programs[6].size); /* polls: sleeps 1 + 10 ms */
    if (cores) CHECK(emulator_set_host_cores(&g_run.emu, cores) == cores);
    emulator_set_pacing(&g_run.emu, true);
    const uint64_t t0 = wall_ns();
    CHECK(guest_run(&g_run, 997, MAX_SLICES) == EMULATOR_EXITED);
    const uint64_t wall_ticks = scheduler_ns_to_ticks(wall_ns() - t0);
    const uint64_t ticks = g_run.emu.scheduler.ticks;
    /* Ran to its end; its pickup bound (208 us of virtual time) is checked
     * unpaced (test_poll_coalescing): paced, virtual time follows the wall
     * clock, and a busy host's late slice alone exceeds it (1 run in ~30
     * at host load 4). */
    CHECK(strstr(g_run.output, "polls: ") != NULL);
    printf("[parallel_test] paced waits, %u core(s): %llu virtual ticks for %llu wall ticks\n", cores,
           (unsigned long long)ticks, (unsigned long long)wall_ticks);
    CHECK(ticks <= wall_ticks + scheduler_ns_to_ticks(6000000ull)); /* the 4 ms lead, plus 2 ms slack */
    guest_shutdown(&g_run);
  }
  /* Free-running, idle cores re-pace within a burst (parallel_set_pace_hook):
   * in one long burst, the 10 ms sleep wakes about 10 ms later - not at the
   * next burst, held at the pacing limit set when the burst began. */
  guest_boot(&g_run, TEST_BACKEND, k_programs[6].code, k_programs[6].size);
  CHECK(emulator_set_host_cores(&g_run.emu, 3) == 3);
  emulator_set_free_running(&g_run.emu, true);
  emulator_set_pacing(&g_run.emu, true);
  const uint64_t t0 = wall_ns();
  Emulator_Status status = EMULATOR_RUNNING;
  for (uint32_t bursts = 0; (status == EMULATOR_RUNNING || status == EMULATOR_IDLE) && bursts < FREE_MAX_BURSTS; bursts++)
    status = emulator_run_for(&g_run.emu, PACED_BURST_MS, 997);
  const uint64_t took_ms = (wall_ns() - t0) / 1000000ull;
  CHECK(status == EMULATOR_EXITED && strstr(g_run.output, k_programs[6].expected) != NULL);
  printf("[parallel_test] paced waits, free-running in %u ms bursts: done in %llu ms\n", PACED_BURST_MS,
         (unsigned long long)took_ms);
  CHECK(took_ms < PACED_BURST_MS);
  guest_shutdown(&g_run);
}

/* Pinned cores (docs/PARALLEL.md): a thread runs only on its ideal core's
 * host core when its affinity allows it, else as its affinity says; every
 * program still completes on 2-3 cores, in slices and free-running. */
static void test_pinned_cores(void) {
  static Outcome o;
  static Scheduler sched;
  memset(&sched, 0, sizeof(sched));
  sched.host_cores = 3;
  sched.pin_ideal = true;
  static Sched_Thread t;
  memset(&t, 0, sizeof(t));
  t.core_mask = 0x7;
  t.thread.preferred_core = 1;
  CHECK(!scheduler_runs_on(&sched, &t, 0) && scheduler_runs_on(&sched, &t, 1) && !scheduler_runs_on(&sched, &t, 2));
  t.core_mask = 0x5; /* the ideal core outside the mask: the mask decides */
  CHECK(scheduler_runs_on(&sched, &t, 0) && !scheduler_runs_on(&sched, &t, 1) && scheduler_runs_on(&sched, &t, 2));
  sched.pin_ideal = false;
  t.core_mask = 0x7;
  CHECK(scheduler_runs_on(&sched, &t, 0) && scheduler_runs_on(&sched, &t, 2));
  /* Free placement: every host core, whatever the mask. */
  t.core_mask = 0x2;
  CHECK(!scheduler_runs_on(&sched, &t, 0) && scheduler_runs_on(&sched, &t, 1));
  sched.free_placement = true;
  CHECK(scheduler_runs_on(&sched, &t, 0) && scheduler_runs_on(&sched, &t, 1) && scheduler_runs_on(&sched, &t, 2));
  sched.free_placement = false;
  t.core_mask = 0x7;
  for (uint32_t cores = 2; cores <= 3; cores++)
  for (size_t p = 0; p < PROGRAM_COUNT; p++)
  for (uint32_t free_running = 0; free_running <= 1; free_running++) {
    boot_program(&k_programs[p], cores);
    emulator_set_pin_ideal_cores(&g_run.emu, true);
    if (free_running) {
      emulator_set_free_running(&g_run.emu, true);
      Emulator_Status status = EMULATOR_RUNNING;
      for (uint32_t bursts = 0; (status == EMULATOR_RUNNING || status == EMULATOR_IDLE) && bursts < FREE_MAX_BURSTS; bursts++)
        status = emulator_run_for(&g_run.emu, FREE_BURST_MS, 997);
      o.status = status;
    } else {
      o.status = guest_run(&g_run, 997, MAX_SLICES);
    }
    o.slices = g_run.slices;
    memcpy(o.output, g_run.output, sizeof(o.output));
    guest_shutdown(&g_run);
    check_completes(&k_programs[p], cores, 997, &o);
  }
  printf("[parallel_test] pinned cores: placement, and every program on 2-3 cores (slices, free-running)\n");
}

/* A thread is on one guest core at a time: a spinning priority-44 thread
 * whose mask spans cores 0-2 must not lead core 1 too, or the
 * priority-49 thread pinned there never runs (Hollow Knight's lock holder
 * starved while two host cores sat idle). */
static void test_leader_one_core(void) {
  static Scheduler sched;
  memset(&sched, 0, sizeof(sched));
  sched.host_cores = 3;
  Sched_Thread *spinner = &sched.threads[0], *holder = &sched.threads[1];
  spinner->state = holder->state = THREAD_STATE_RUNNABLE;
  spinner->thread.priority = 44;
  spinner->thread.preferred_core = 1;
  spinner->core_mask = 0x7;
  spinner->spinning = true;
  holder->thread.priority = 49;
  holder->thread.preferred_core = 1;
  holder->core_mask = 0x2;
  CHECK(scheduler_pick_for_core(&sched, 1) == 1);
  CHECK(scheduler_pick_for_core(&sched, 0) == 0); /* the spinner still runs elsewhere */
  /* Pinned to core 1 as well, the spinner leads it as before. */
  spinner->core_mask = 0x2;
  CHECK(scheduler_pick_for_core(&sched, 1) == 0);
  printf("[parallel_test] a thread leads one guest core\n");
}

/* Equal priorities on one guest core: the thread whose run ended keeps its
 * turn after a spent budget or a call that neither blocked nor yielded
 * (waking the other one, say), and gives it up with a yield or a wait. */
#define TURN_PRIORITY 44
static uint64_t turn_cycles(CPU_State *state) {
  (void)state;
  return SCHEDULER_SPIN_RUN_CYCLES + 1u; /* working, not polling */
}
static int32_t pick_after(Scheduler *sched, CPU_ExitReason exit_reason) {
  CHECK(scheduler_finish_run(sched, sched->backend, &sched->threads[0], sched->ticks, exit_reason) == SCHEDULER_RAN);
  return scheduler_pick_for_core(sched, 0);
}
static void test_turn_after_call(void) {
  static Scheduler sched;
  static CPU_Backend backend;
  memset(&sched, 0, sizeof(sched));
  memset(&backend, 0, sizeof(backend));
  backend.get_cycles_consumed = turn_cycles;
  sched.backend = &backend;
  sched.host_cores = 3;
  sched.cpu_percent = 100; /* the console's clock: ticks are divided by it */
  Sched_Thread *caller = &sched.threads[0], *partner = &sched.threads[1];
  caller->state = partner->state = THREAD_STATE_RUNNABLE;
  caller->thread.priority = partner->thread.priority = TURN_PRIORITY;
  caller->core_mask = partner->core_mask = 0x1;
  CHECK(pick_after(&sched, CPU_EXIT_CYCLES_ELAPSED) == 0);
  CHECK(pick_after(&sched, CPU_EXIT_SVC) == 0);
  /* A better thread still takes the core. */
  partner->thread.priority = TURN_PRIORITY - 1;
  CHECK(pick_after(&sched, CPU_EXIT_SVC) == 1);
  partner->thread.priority = TURN_PRIORITY;
  /* A yield ends the turn, with and without poll coalescing, once. */
  for (uint32_t coalescing = 0; coalescing < 2u; coalescing++) {
    sched.poll_coalescing = coalescing != 0;
    scheduler_poll_sleep(&sched, caller, 0, turn_cycles(NULL));
    CHECK(pick_after(&sched, CPU_EXIT_SVC) == 1);
    CHECK(pick_after(&sched, CPU_EXIT_SVC) == 0);
  }
  /* So does a wait, even one that is over before the run ends. */
  scheduler_block(&sched, caller, WAIT_SLEEP, SCHEDULER_WAIT_FOREVER);
  caller->state = THREAD_STATE_RUNNABLE;
  CHECK(pick_after(&sched, CPU_EXIT_SVC) == 1);
  printf("[parallel_test] a call that does not block leaves the caller its turn\n");
}

/* A thread that polls with yields sleeps while every other one waits, but
 * only until one of them can run again: the GPU thread can wake a worker
 * long before the next device time. Work that finished during its poll
 * keeps it polling. */
#define NEXT_DEVICE_TICKS 100000u
static CPU_Register_File *any_registers(CPU_State *state) {
  (void)state;
  static CPU_Register_File regs;
  return &regs;
}
static void test_yield_poller_wakes(void) {
  static Scheduler sched;
  static CPU_Backend backend;
  memset(&sched, 0, sizeof(sched));
  backend.get_register_file = any_registers;
  sched.backend = &backend;
  sched.poll_coalescing = true;
  sched.ticks = 1000;
  sched.device_wake_at = sched.ticks + NEXT_DEVICE_TICKS;
  Sched_Thread *poller = &sched.threads[0], *worker = &sched.threads[1];
  worker->state = THREAD_STATE_WAITING; /* for a fence */
  worker->wake_at = SCHEDULER_WAIT_FOREVER;
  poller->state = THREAD_STATE_RUNNABLE;
  sched.work_epoch = 1; /* the worker's last run ended after the poller was picked */
  scheduler_poll_sleep(&sched, poller, 0, 1);
  CHECK(poller->state == THREAD_STATE_RUNNABLE);
  poller->work_epoch_seen = sched.work_epoch;
  scheduler_poll_sleep(&sched, poller, 0, 1);
  CHECK(poller->state == THREAD_STATE_WAITING && poller->wake_at == sched.device_wake_at);
  sched.ticks += 10;
  scheduler_expire_timeouts(&sched);
  CHECK(poller->state == THREAD_STATE_WAITING);
  worker->state = THREAD_STATE_RUNNABLE;
  scheduler_expire_timeouts(&sched);
  CHECK(poller->state == THREAD_STATE_RUNNABLE && sched.coalesced_waiting == 0);
  printf("[parallel_test] a thread polling with yields polls on once a worker can run\n");
}

/* Free placement keeps the Switch's priority rule for threads pinned to
 * one guest core: a worse one does not start beside a better one running
 * there, and a better one first stops the worse ones (Hollow Knight's
 * stream thread read a codec object its audio thread was still filling
 * in). Equal priorities still run side by side. */
#define PINNED_WAIT_PAST_NS 3000000ull /* past scheduler.c's 2 ms */
static uint32_t g_stops;
static CPU_State *g_stopped;
static void count_stop(CPU_State *state) {
  g_stops++;
  g_stopped = state;
}
static void test_free_placement_priority(void) {
  static Scheduler sched;
  static CPU_Backend backend;
  memset(&sched, 0, sizeof(sched));
  memset(&backend, 0, sizeof(backend));
  backend.request_stop = count_stop;
  sched.backend = &backend;
  sched.host_cores = 3;
  sched.free_placement = true;
  Sched_Thread *audio = &sched.threads[0], *stream = &sched.threads[1];
  audio->state = stream->state = THREAD_STATE_RUNNABLE;
  audio->thread.priority = 38;
  stream->thread.priority = 49;
  audio->core_mask = stream->core_mask = 0x2;
  audio->thread.preferred_core = stream->thread.preferred_core = 1;
  audio->thread.cpu_state = (CPU_State *)&sched.threads[0];
  stream->thread.cpu_state = (CPU_State *)&sched.threads[1];
  /* The better one runs: the worse one waits, on every host core. */
  audio->on_core = true;
  CHECK(scheduler_pick_for_core(&sched, 0) == -1 && scheduler_pick_for_core(&sched, 2) == -1);
  CHECK(g_stops == 0);
  /* ...but not for ever: past the limit it runs beside it. */
  sched.ticks += scheduler_ns_to_ticks(PINNED_WAIT_PAST_NS);
  CHECK(scheduler_pick_for_core(&sched, 0) == 1 && stream->held_back_at == 0);
  CHECK(scheduler_pick_for_core(&sched, 0) == -1); /* held back afresh */
  /* The worse one runs: the better one stops it and waits for it. */
  audio->on_core = false;
  stream->on_core = true;
  CHECK(scheduler_pick_for_core(&sched, 0) == -1);
  CHECK(g_stops == 1 && g_stopped == stream->thread.cpu_state);
  stream->on_core = false;
  CHECK(scheduler_pick_for_core(&sched, 0) == 0);
  /* Equal priorities, and threads not pinned, are not held back. */
  stream->thread.priority = 38;
  audio->on_core = true;
  CHECK(scheduler_pick_for_core(&sched, 0) == 1);
  stream->thread.priority = 49;
  stream->core_mask = 0x3;
  CHECK(scheduler_pick_for_core(&sched, 0) == 1);
  printf("[parallel_test] free placement keeps priority order on a pinned core\n");
}

static pthread_t g_driver;
static bool g_ran_on_driver;
static void note_thread(void *ctx) {
  (void)ctx;
  g_ran_on_driver = pthread_equal(pthread_self(), g_driver);
}

/* A host call made from a core runs on the driver: hook it into an SVC
 * by way of the debug-output callback, which runs inside
 * svcOutputDebugString on a core thread. */
static uint32_t g_host_call_delay_ms; /* before the host call, still inside the SVC */
static void proxy_output(void *userdata, const char *text, size_t length) {
  Guest_Run *run = (Guest_Run *)userdata;
  if (g_host_call_delay_ms) {
    const struct timespec delay = {0, (long)g_host_call_delay_ms * 1000000L};
    nanosleep(&delay, NULL);
  }
  if (parallel_on_core_thread()) parallel_on_driver(note_thread, NULL);
  if (run->output_length + length + 1 < sizeof(run->output)) {
    memcpy(run->output + run->output_length, text, length);
    run->output_length += length;
    run->output[run->output_length++] = '\n';
    run->output[run->output_length] = '\0';
  }
}

/* Host cores set before the load (the web worker's order), then the same
 * count again after it: the scheduler the load re-initialises must keep
 * its core count - with 0 it enforced no affinity at all (threads pinned
 * to one guest core ran on every host core at once in the browser). */
static void test_cores_before_load(void) {
  const Program *program = &k_programs[0];
  guest_boot_cores(&g_run, TEST_BACKEND, program->code, program->size, 3);
  CHECK(g_run.emu.scheduler.host_cores == 3u);
  CHECK(emulator_set_host_cores(&g_run.emu, 3) == 3u);
  CHECK(g_run.emu.scheduler.host_cores == 3u);
  Outcome o;
  o.status = guest_run(&g_run, 1000, MAX_SLICES);
  o.slices = g_run.slices;
  memcpy(o.output, g_run.output, sizeof(o.output));
  guest_shutdown(&g_run);
  check_completes(program, 3, 1000, &o);
}

static void test_host_calls(void) {
  g_driver = pthread_self();
  g_ran_on_driver = false;
  guest_boot(&g_run, TEST_BACKEND, k_guest_threads, sizeof(k_guest_threads));
  CHECK(emulator_set_host_cores(&g_run.emu, 2) == 2);
  emulator_set_debug_output(&g_run.emu, proxy_output, &g_run);
  CHECK(guest_run(&g_run, 997, MAX_SLICES) == EMULATOR_EXITED);
  CHECK(strstr(g_run.output, "counter 2000") != NULL);
  CHECK(g_ran_on_driver);
  guest_shutdown(&g_run);
  printf("[parallel_test] host calls from a core run on the driver\n");

  /* Free-running: the call comes from inside an SVC (kernel lock held)
   * after the burst's deadline, while the driver pauses the cores - the
   * driver must keep serving calls rather than block on the kernel lock. */
  g_ran_on_driver = false;
  g_host_call_delay_ms = 2u * FREE_BURST_MS;
  guest_boot(&g_run, TEST_BACKEND, k_guest_threads, sizeof(k_guest_threads));
  CHECK(emulator_set_host_cores(&g_run.emu, 2) == 2);
  emulator_set_free_running(&g_run.emu, true);
  emulator_set_debug_output(&g_run.emu, proxy_output, &g_run);
  Emulator_Status status = EMULATOR_RUNNING;
  for (uint32_t bursts = 0; (status == EMULATOR_RUNNING || status == EMULATOR_IDLE) && bursts < FREE_MAX_BURSTS; bursts++)
    status = emulator_run_for(&g_run.emu, FREE_BURST_MS, 997);
  CHECK(status == EMULATOR_EXITED);
  CHECK(strstr(g_run.output, "counter 2000") != NULL);
  CHECK(g_ran_on_driver);
  g_host_call_delay_ms = 0;
  guest_shutdown(&g_run);
  printf("[parallel_test] free-running: a host call from inside an SVC across a burst's end\n");
}

/* scheduler_gpu_begin releases the kernel lock (another thread's SVC
 * gets in while GPU work runs) and scheduler_gpu_end takes it back with
 * `current` restored. */
static bool g_helper_entered;
static void *kernel_helper(void *arg) {
  Scheduler *sched = (Scheduler *)arg;
  scheduler_kernel_enter(sched, NULL);
  g_helper_entered = true;
  scheduler_kernel_exit(sched);
  return NULL;
}

static void test_gpu_lock(void) {
  guest_boot(&g_run, TEST_BACKEND, k_guest_threads, sizeof(k_guest_threads));
  CHECK(emulator_set_host_cores(&g_run.emu, 2) == 2);
  Scheduler *sched = &g_run.emu.scheduler;
  const CPU_State *main_state = sched->threads[0].thread.cpu_state;
  scheduler_kernel_enter(sched, main_state);
  const int32_t current = sched->current;
  CHECK(current == 0);
  Kernel_Suspend suspended;
  scheduler_gpu_begin(sched, &suspended);
  g_helper_entered = false;
  pthread_t helper;
  CHECK(pthread_create(&helper, NULL, kernel_helper, sched) == 0);
  CHECK(pthread_join(helper, NULL) == 0); /* hangs if the kernel lock were still held */
  CHECK(g_helper_entered);
  scheduler_gpu_end(sched, &suspended);
  CHECK(sched->current == current);
  scheduler_gpu_lock(sched); /* free again */
  scheduler_gpu_unlock(sched);
  scheduler_kernel_exit(sched);
  guest_shutdown(&g_run);
  printf("[parallel_test] GPU work releases the kernel lock\n");
}

int main(void) {
  if (!parallel_supported()) {
    printf("[parallel_test] no host threads in this build; skipped\n");
    return 0;
  }
  test_serial_equivalence();
  test_multicore();
  test_stress();
  test_yield_alone();
  test_poll_coalescing();
  test_free_running();
  test_log_cores();
  test_pacing();
  test_cores_before_load();
  test_host_calls();
  test_pinned_cores();
  test_leader_one_core();
  test_turn_after_call();
  test_yield_poller_wakes();
  test_free_placement_priority();
  test_gpu_lock();
  printf("[parallel_test] passed\n");
  return 0;
}

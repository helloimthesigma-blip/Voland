/**
 * Priority inheritance through mutexes (svc_thread.h, scheduler.h), on the
 * SVC path: threads made with CreateThread, then each syscall issued as the
 * thread named, with the mutex words in guest memory. What the guest could
 * see is asserted too: which thread the scheduler picks, the order waiters
 * get a mutex in, and GetThreadPriority, which answers the thread's own.
 */
#define CHECK_NAME "lock_inherit_test"
#include "check.h"

#include "guest/threads.inc"
#include "guest_fixture.h"
#include "hle/kernel/svc_thread.h"

static Guest_Run g_run; /* Emulator is large; keep it off the stack */

#define WORDS_BELOW_STACK_TOP 0x1000u
#define CORE_0 0u
#define PSEUDO_TIMEOUT_FOREVER UINT64_MAX

static Scheduler *sched(void) { return &g_run.emu.scheduler; }
static CPU_Register_File *regs(Sched_Thread *t) { return sched()->backend->get_register_file(t->thread.cpu_state); }

/* Syscall `svc` as `t`; its X0 (a blocked thread's is the one it had). */
static uint32_t call(Sched_Thread *t, uint32_t svc, uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3) {
  CPU_Register_File *r = regs(t);
  r->x[0] = x0, r->x[1] = x1, r->x[2] = x2, r->x[3] = x3;
  sched()->current = (int32_t)(t - sched()->threads);
  hle_on_svc(t->thread.cpu_state, svc, &g_run.emu.hle);
  sched()->current = -1;
  return (uint32_t)r->x[0];
}

static Sched_Thread *make_thread(Sched_Thread *main, uint32_t priority) {
  CPU_Register_File *r = regs(main);
  const uint64_t top = r->sp;
  r->x[4] = priority;
  r->x[5] = CORE_0;
  CHECK(call(main, 0x08, 0, main->thread.entry_point, 0, top) == HLE_RESULT_SUCCESS);
  const uint32_t handle = (uint32_t)r->x[1];
  CHECK(call(main, 0x09, handle, 0, 0, 0) == HLE_RESULT_SUCCESS);
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++)
    if (sched()->threads[i].state != THREAD_STATE_FREE && sched()->threads[i].handle == handle) return &sched()->threads[i];
  CHECK(false);
  return NULL;
}

static uint32_t word(uint64_t address) {
  uint32_t v = 0;
  CHECK_OK(vmm_read32(g_run.emu.vmm, address, &v));
  return v;
}
static void set_word(uint64_t address, uint32_t v) { CHECK_OK(vmm_write32(g_run.emu.vmm, address, v)); }

/* `t` finds `mutex` held by `owner`: marks it, as the guest does, and waits. */
static void lock_wait(Sched_Thread *t, Sched_Thread *owner, uint64_t mutex) {
  set_word(mutex, owner->handle | HLE_MUTEX_HAS_WAITERS);
  (void)call(t, 0x1A, owner->handle, mutex, t->handle, 0);
  CHECK(t->state == THREAD_STATE_WAITING && t->wait == WAIT_ARBITER_LOCK);
}
static void unlock(Sched_Thread *t, uint64_t mutex) { CHECK(call(t, 0x1B, mutex, 0, 0, 0) == HLE_RESULT_SUCCESS); }
static uint32_t own_priority(Sched_Thread *asker, const Sched_Thread *t) {
  CHECK(call(asker, 0x0C, 0, t->handle, 0, 0) == HLE_RESULT_SUCCESS);
  return (uint32_t)regs(asker)->x[1];
}
static void expect_nothing_lent(void) {
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    const Sched_Thread *t = &sched()->threads[i];
    CHECK(!t->lock_owner && !t->lock_waiters && !t->inherited);
  }
}

int main(void) {
  guest_boot(&g_run, &CPU_BACKEND_INTERPRETER, k_guest_threads, sizeof(k_guest_threads));
  Sched_Thread *main = &sched()->threads[0];
  const uint64_t a = regs(main)->sp - WORDS_BELOW_STACK_TOP, b = a + 4u, key = a + 8u;
  for (uint64_t at = a; at <= key; at += 4u) set_word(at, 0);

  Sched_Thread *low = make_thread(main, 50), *middle = make_thread(main, 46), *high = make_thread(main, 40),
               *top = make_thread(main, 30);
  sched()->threads[0].paused = true; /* out of the picks below */
  const int32_t low_index = (int32_t)(low - sched()->threads), middle_index = (int32_t)(middle - sched()->threads);

  /* The owner runs at its waiter's priority: ahead of the thread between
   * them, which otherwise kept both waiting. Its own does not change. */
  top->paused = true;
  high->paused = true;
  CHECK(scheduler_pick(sched()) == middle_index);
  lock_wait(high, low, a);
  CHECK(scheduler_priority(low) == 40);
  CHECK(scheduler_pick(sched()) == low_index);
  CHECK(own_priority(middle, low) == 50);

  /* Along a chain: top waits for high, high for low. */
  lock_wait(top, high, b);
  CHECK(scheduler_priority(high) == 30 && scheduler_priority(low) == 30);

  /* Released: back to its own; the next owner keeps what is lent to it. */
  unlock(low, a);
  CHECK(word(a) == high->handle && high->state == THREAD_STATE_RUNNABLE);
  CHECK(scheduler_priority(low) == 50 && scheduler_priority(high) == 30);
  unlock(high, b);
  CHECK(word(b) == top->handle && scheduler_priority(high) == 40 && scheduler_priority(top) == 30);
  expect_nothing_lent();

  /* Several waiters: the best one gets the mutex, the rest lend to it. A
   * waiter's own new priority is passed on. */
  lock_wait(middle, low, a);
  lock_wait(high, low, a);
  CHECK(scheduler_priority(low) == 40);
  CHECK(call(main, 0x0D, middle->handle, 35, 0, 0) == HLE_RESULT_SUCCESS);
  CHECK(scheduler_priority(low) == 35);
  unlock(low, a);
  CHECK(word(a) == (middle->handle | HLE_MUTEX_HAS_WAITERS) && scheduler_priority(low) == 50);
  CHECK(call(main, 0x0D, middle->handle, 46, 0, 0) == HLE_RESULT_SUCCESS);
  CHECK(own_priority(main, middle) == 46 && scheduler_priority(middle) == 40);
  unlock(middle, a);
  CHECK(word(a) == high->handle && scheduler_priority(middle) == 46);
  expect_nothing_lent();

  /* Two mutexes of one owner: giving up one leaves what the other lends. */
  lock_wait(top, low, a);
  lock_wait(high, low, b);
  unlock(low, a);
  CHECK(scheduler_priority(low) == 40);
  unlock(low, b);
  CHECK(scheduler_priority(low) == 50);
  expect_nothing_lent();

  /* A lent priority counts in the order of waiters: middle, waited for by
   * top, gets the mutex before high. */
  lock_wait(high, low, a);
  lock_wait(middle, low, a);
  lock_wait(top, middle, b);
  CHECK(scheduler_priority(low) == 30);
  unlock(low, a);
  CHECK(word(a) == (middle->handle | HLE_MUTEX_HAS_WAITERS));
  unlock(middle, b);
  CHECK(word(b) == top->handle && scheduler_priority(middle) == 40);
  unlock(middle, a);
  expect_nothing_lent();

  /* A condition variable's signal leaves the waiter waiting for the mutex
   * another thread took meanwhile: it lends to that one. */
  set_word(a, high->handle);
  (void)call(high, 0x1C, a, key, high->handle, PSEUDO_TIMEOUT_FOREVER);
  CHECK(high->state == THREAD_STATE_WAITING && word(a) == 0);
  set_word(a, low->handle);
  CHECK(call(middle, 0x1D, key, 1, 0, 0) == HLE_RESULT_SUCCESS);
  CHECK(high->wait == WAIT_ARBITER_LOCK && word(a) == (low->handle | HLE_MUTEX_HAS_WAITERS));
  CHECK(scheduler_priority(low) == 40);
  unlock(low, a);
  CHECK(scheduler_priority(low) == 50);
  expect_nothing_lent();

  /* Two threads that wait for each other (a guest deadlock) end the walk. */
  lock_wait(high, low, a);
  lock_wait(low, high, b);
  CHECK(scheduler_priority(low) == 40 && scheduler_priority(high) == 40);
  unlock(low, a); /* as a test only: a waiting thread cannot */
  unlock(high, b);
  expect_nothing_lent();

  /* A waiter woken any other way (the kernel ending its wait) stops lending. */
  lock_wait(high, low, a);
  scheduler_wake(sched(), high, HLE_RESULT_CANCELLED);
  CHECK(scheduler_priority(low) == 50);
  expect_nothing_lent();
  set_word(a, 0);

  /* An owner that exits holding a mutex lends and owes nothing. */
  lock_wait(high, low, a);
  (void)call(low, 0x0A, 0, 0, 0, 0);
  expect_nothing_lent();
  CHECK(high->state == THREAD_STATE_WAITING);

  sched()->threads[0].paused = false;
  guest_shutdown(&g_run);
  printf("[lock_inherit_test] passed\n");
  return 0;
}

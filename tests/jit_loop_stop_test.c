/**
 * request_stop reaches a loop inside one compiled region (jit_compile.c
 * loop_stop): a guest thread spins in a two-instruction loop with a budget
 * of billions of cycles while another host thread asks it to stop. The run
 * must end soon after - on several cores a woken better thread
 * (VOLAND_PREEMPT) and a burst's end stop runs that way, and a region that
 * read its room only on entry ran on to the end of it.
 *
 * Natively the backend is the interpreter; tests/jit_wasm builds the same
 * file against the JIT with a hot threshold of 1.
 */
#define _POSIX_C_SOURCE 200809L /* nanosleep, clock_gettime under -std=c11 */
#define CHECK_NAME "jit_loop_stop_test"
#include "check.h"

#include "common/layout.h"
#include "common/vmm.h"
#include "cpu/backends/jit/jit.h"
#include "cpu/cpu.h"

#include <pthread.h>
#include <stdio.h>
#include <time.h>

#ifdef SWITCH_CPU_BACKEND_JIT
#define TEST_BACKEND (&CPU_BACKEND_JIT)
#else
#define TEST_BACKEND (&CPU_BACKEND_INTERPRETER)
#endif

#define CODE_GVA 0x100000ull
#define CODE_PA 0x0ull
#define RUNS 4u
#define STOP_DELAY_NS 20000000l    /* the loop runs this long first */
#define RUN_BUDGET 4000000000ull   /* seconds of looping if the stop is missed */
#define MAX_RUN_NS 1000000000ull   /* a run that heard the stop ends well within this */
#define NS_PER_SECOND 1000000000ull

/*   0x00 add x1, x1, #1
 *   0x04 b 0x00 */
static const uint32_t k_program[] = {0x91000421u, 0x17FFFFFFu};

static uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * NS_PER_SECOND + (uint64_t)ts.tv_nsec;
}

typedef struct Stopper {
  const CPU_Backend *cpu;
  CPU_State *state;
} Stopper;

/* The other core: waits, then asks the running loop to stop. */
static void *stopper(void *arg) {
  const Stopper *s = arg;
  const struct timespec delay = {0, STOP_DELAY_NS};
  nanosleep(&delay, NULL);
  s->cpu->request_stop(s->state);
  return NULL;
}

int main(void) {
  CHECK_OK(layout_create());
  VMM_Context *vmm = vmm_create();
  CHECK(vmm != NULL);
  CHECK_OK(vmm_map(vmm, CODE_GVA, CODE_PA, VMM_PAGE_SIZE, VMM_PERM_RX));
  CHECK_OK(vmm_write_physical(vmm, CODE_PA, k_program, sizeof(k_program)));
#ifdef SWITCH_CPU_BACKEND_JIT
  jit_set_hot_threshold(1);
#endif
  const CPU_Backend *cpu = TEST_BACKEND;
  CHECK(cpu->supports_multicore);
  CHECK(cpu->request_stop != NULL);
  cpu_set_multicore(true);
  CPU_State *s = cpu->create(vmm, NULL);
  CHECK(s != NULL);
  cpu->set_pc(s, CODE_GVA);
  cpu->set_reg(s, 1, 0);
  for (uint32_t r = 0; r < RUNS; r++) { /* compiled from the first runs on */
    Stopper arg = {cpu, s};
    pthread_t other;
    const uint64_t start = now_ns();
    CHECK(pthread_create(&other, NULL, stopper, &arg) == 0);
    const CPU_ExitReason reason = cpu->run(s, RUN_BUDGET);
    const uint64_t took = now_ns() - start;
    CHECK(pthread_join(other, NULL) == 0);
    if (took >= MAX_RUN_NS)
      fprintf(stderr, "[jit_loop_stop_test] run %u: %llu ms after a stop requested at %ld ms\n", r,
              (unsigned long long)(took / 1000000u), STOP_DELAY_NS / 1000000l);
    CHECK(reason == CPU_EXIT_CYCLES_ELAPSED);
    CHECK(took < MAX_RUN_NS);
    CHECK(cpu->get_pc(s) == CODE_GVA || cpu->get_pc(s) == CODE_GVA + sizeof(uint32_t));
  }
  cpu->destroy(s);
  cpu_set_multicore(false);
  vmm_destroy(vmm);
  layout_destroy();
  printf("[jit_loop_stop_test] passed\n");
  return 0;
}

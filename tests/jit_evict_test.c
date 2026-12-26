/**
 * Regions removed while others still jump to them (jit.c trim_live):
 * BLOCKS small regions, each choosing its successor from the bits of a
 * running hash, with room for only MAX_LIVE of them. Compiled code looks
 * its successor up in the region cache itself, so a removed region must be
 * gone from there, or the jump reaches a freed function (or another
 * region's, installed in its place). The result must be the one the same
 * steps give in C. Then the process "ends": its regions go, and the same
 * steps compiled again give the same. And two host threads run it, one
 * after the other: the first one's regions go when it exits.
 *
 * Natively this is the interpreter; tests/jit_wasm builds the same file,
 * where the regions are compiled.
 */
#define CHECK_NAME "jit_evict_test"
#include "check.h"

#include "common/layout.h"
#include "common/vmm.h"
#include "cpu/backends/jit/jit.h"
#include "cpu/cpu.h"

#include <pthread.h>
#include <stdio.h>

#ifdef SWITCH_CPU_BACKEND_JIT
#define TEST_BACKEND (&CPU_BACKEND_JIT)
#else
#define TEST_BACKEND (&CPU_BACKEND_INTERPRETER)
#endif

#define CODE_GVA 0x100000ull
#define CODE_PA 0x0ull
#define BLOCKS 64u
#define BLOCK_WORDS 16u /* 64 bytes: the shift in the program */
#define MAX_LIVE 16u
#define STEPS 50000u
#define MULTIPLIER 0x9E3779B97F4A7C15ull
#define SUCCESSOR_SHIFT 58u /* the top 6 bits: one of BLOCKS */
#define RUN_CYCLES 5000u
#define MAX_RUNS 1000000u
#define ALL_LIVE (4u * BLOCKS)
#define ROUNDS 3u /* compile what is missing, compile nothing, end the process first */
#define MIN_TRIMMED 1000u /* far fewer would not test anything */

/* x0 = the hash, x1 = CODE_GVA, x3 = MULTIPLIER, x4 = steps left:
 *   0x00 add  x0, x0, #(block + 1)   ; patched in
 *   0x04 mul  x0, x0, x3
 *   0x08 subs x4, x4, #1
 *   0x0c b.eq 0x1c
 *   0x10 lsr  x5, x0, #58
 *   0x14 add  x5, x1, x5, lsl #6
 *   0x18 br   x5
 *   0x1c svc  #0 */
static const uint32_t k_block[] = {0x91000000u, 0x9B037C00u, 0xF1000484u, 0x54000080u,
                                   0xD37AFC05u, 0x8B051825u, 0xD61F00A0u, 0xD4000001u};
#define ADD_IMMEDIATE_SHIFT 10u

static bool g_done;

static void on_svc(CPU_State *state, uint32_t swi, void *userdata) {
  (void)state;
  (void)swi;
  (void)userdata;
  g_done = true;
}
static void on_undefined(CPU_State *state, uint32_t insn, void *userdata) {
  (void)state;
  (void)insn;
  (void)userdata;
}

static uint64_t expected(uint64_t hash) {
  uint32_t block = 0;
  for (uint32_t i = 0; i < STEPS; i++) {
    hash = (hash + block + 1u) * MULTIPLIER;
    block = (uint32_t)(hash >> SUCCESSOR_SHIFT);
  }
  return hash;
}

#ifdef SWITCH_CPU_BACKEND_JIT
/* The program from its start, to its end. */
static void run_again(const CPU_Backend *cpu, CPU_State *s, uint64_t seed) {
  g_done = false;
  cpu->set_reg(s, 0, seed);
  cpu->set_reg(s, 4, STEPS);
  cpu->set_pc(s, CODE_GVA);
  for (uint32_t i = 0; i < MAX_RUNS && !g_done; i++) (void)cpu->run(s, RUN_CYCLES);
  CHECK(g_done && cpu->get_reg(s, 0) == expected(seed));
}
#endif

#if defined(SWITCH_CPU_BACKEND_JIT) && defined(__EMSCRIPTEN__)
#define HOST_THREADS 3u
typedef struct Core {
  const CPU_Backend *cpu;
  CPU_State *state;
} Core;

static void *core_main(void *data) {
  const Core *core = data;
  run_again(core->cpu, core->state, 1);
  return NULL;
}

/* The first of them has the JIT's static state, which the next takes over
 * (nothing was removed when that one exited: its worker kept it all). */
static void test_threads_that_exit(const CPU_Backend *cpu, CPU_State *s) {
  Core core = {cpu, s};
  for (uint32_t i = 0; i < HOST_THREADS; i++) {
    const Jit_Stats before = *jit_stats();
    pthread_t thread;
    CHECK(pthread_create(&thread, NULL, core_main, &core) == 0);
    CHECK(pthread_join(thread, NULL) == 0);
    const Jit_Stats after = *jit_stats();
    const uint64_t made = after.blocks_compiled - before.blocks_compiled, gone = after.evictions - before.evictions;
    if (!made || gone < made) printf("[jit_evict_test] thread %u: %llu regions made, %llu removed\n", i, (unsigned long long)made, (unsigned long long)gone);
    CHECK(made > 0 && gone >= made);
  }
}
#endif

int main(void) {
  CHECK_OK(layout_create());
  VMM_Context *vmm = vmm_create();
  CHECK(vmm != NULL);
  CHECK_OK(vmm_map(vmm, CODE_GVA, CODE_PA, VMM_PAGE_SIZE, VMM_PERM_RX));
  for (uint32_t b = 0; b < BLOCKS; b++) {
    const uint64_t at = CODE_PA + (uint64_t)b * BLOCK_WORDS * sizeof(uint32_t);
    const uint32_t add = k_block[0] | (b + 1u) << ADD_IMMEDIATE_SHIFT;
    CHECK_OK(vmm_write_physical(vmm, at, k_block, sizeof(k_block)));
    CHECK_OK(vmm_write_physical(vmm, at, &add, sizeof(add)));
  }
#ifdef SWITCH_CPU_BACKEND_JIT
  jit_set_hot_threshold(1);
  jit_set_max_live_regions(MAX_LIVE);
#endif
  const CPU_Backend *cpu = TEST_BACKEND;
  CPU_State *s = cpu->create(vmm, NULL);
  CHECK(s != NULL);
  cpu->set_svc_handler(s, on_svc);
  cpu->set_undefined_handler(s, on_undefined);
  const uint64_t seed = 1;
#if defined(SWITCH_CPU_BACKEND_JIT) && defined(__EMSCRIPTEN__)
  cpu->set_reg(s, 1, CODE_GVA);
  cpu->set_reg(s, 3, MULTIPLIER);
  test_threads_that_exit(cpu, s);
  g_done = false;
#endif
  cpu->set_reg(s, 0, seed);
  cpu->set_reg(s, 1, CODE_GVA);
  cpu->set_reg(s, 3, MULTIPLIER);
  cpu->set_reg(s, 4, STEPS);
  cpu->set_pc(s, CODE_GVA);
  for (uint32_t i = 0; i < MAX_RUNS && !g_done; i++) {
    const CPU_ExitReason reason = cpu->run(s, RUN_CYCLES);
    CHECK(reason == CPU_EXIT_CYCLES_ELAPSED || reason == CPU_EXIT_SVC);
  }
  CHECK(g_done);
  CHECK(cpu->get_reg(s, 4) == 0);
  CHECK(cpu->get_reg(s, 0) == expected(seed));
#if defined(SWITCH_CPU_BACKEND_JIT) && defined(__EMSCRIPTEN__)
  CHECK(jit_stats()->trimmed > MIN_TRIMMED);
#endif
#ifdef SWITCH_CPU_BACKEND_JIT
  jit_set_max_live_regions(ALL_LIVE);
  uint64_t compiled[ROUNDS];
  for (uint32_t round = 0; round < ROUNDS; round++) {
    if (round == ROUNDS - 1u) jit_process_ended();
    const uint64_t before = jit_stats()->blocks_compiled;
    run_again(cpu, s, seed);
    compiled[round] = jit_stats()->blocks_compiled - before;
  }
#ifdef __EMSCRIPTEN__
  CHECK(compiled[1] == 0 && compiled[2] > 0); /* all kept, then none */
#else
  (void)compiled;
#endif
#endif
  cpu->destroy(s);
  vmm_destroy(vmm);
  layout_destroy();
  printf("[jit_evict_test] passed\n");
  return 0;
}

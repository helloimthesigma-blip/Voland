/**
 * Regions removed while others still jump to them (jit.c trim_live):
 * BLOCKS small regions, each choosing its successor from the bits of a
 * running hash, with room for only MAX_LIVE of them. Compiled code looks
 * its successor up in the region cache itself, so a removed region must be
 * gone from there, or the jump reaches a freed function (or another
 * region's, installed in its place). The result must be the one the same
 * steps give in C.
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
  cpu->destroy(s);
  vmm_destroy(vmm);
  layout_destroy();
  printf("[jit_evict_test] passed\n");
  return 0;
}

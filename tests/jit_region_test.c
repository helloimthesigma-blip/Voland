/**
 * The JIT's region layout (jit_compile.c arrange_region) against the
 * interpreter, over programs shaped like compiled functions: frames, early
 * exits to one epilogue, returns in the middle, loops, nested and
 * conditional calls, tail calls, calls whose callee is too large for the
 * region. jit_diff_test's random streams seldom hold a call that returns.
 *
 * Which return sites a RET is compared with, which blocks are dropped and
 * their order may change speed only, so every register, the stack, the PC
 * and the cycle count must match under the same random budgets.
 *
 * Natively nothing is compiled; tests/jit_wasm runs this under Node.
 *
 *   jit_region_test [programs] [seed]
 */
#define _POSIX_C_SOURCE 200809L /* setenv under -std=c11 */
#define CHECK_NAME "jit_region_test"
#include "check.h"

#include "common/layout.h"
#include "common/vmm.h"
#include "cpu/backends/jit/jit.h"
#include "cpu/cpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CODE_GVA 0x100000ull
#define CODE_PA 0x0ull
#define STACK_GVA 0x200000ull
#define STACK_PA 0x10000ull
#define CODE_WORDS (VMM_PAGE_SIZE / 4u)
#define DEFAULT_PROGRAMS 3000u
#define DEFAULT_SEED 0x2545F4914F6CDD1Dull
#define FUNCTIONS 7u
#define LEAVES 2u           /* the first ones: a few instructions and RET */
#define MAX_STATEMENTS 7u
#define MAX_PATCHES 16u
#define CYCLE_LIMIT 1500u
#define SHORT_BUDGET 12u
#define LONG_BUDGET 600u
#define REGS 31u
#define MULTICORE_EVERY 3u  /* every third program compiled as for several cores */

#define A64_RET 0xD65F03C0u
#define A64_B 0x14000000u
#define A64_BL 0x94000000u
#define A64_PUSH_FRAME 0xA9BE7BFDu /* STP X29, X30, [SP, #-32]! */
#define A64_POP_FRAME 0xA8C27BFDu  /* LDP X29, X30, [SP], #32 */
#define A64_STR_SP16 0xF9000BE0u   /* STR Xt, [SP, #16] */
#define A64_LDR_SP16 0xF9400BE0u
#define A64_MOVZ_X9 0xD2800009u
#define A64_SUBS_X9_1 0xF1000529u  /* SUBS X9, X9, #1 */
#define COND_NE 1u
#define COND_KINDS 14u             /* EQ to LE */

static uint64_t g_rng;
static uint32_t g_code[CODE_WORDS];
static uint32_t g_at;                      /* the next word */
static uint32_t g_function[FUNCTIONS];     /* where each starts */

static uint32_t pick(uint32_t n) {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 7;
  g_rng ^= g_rng << 17;
  return (uint32_t)((g_rng >> 16) % n);
}
static void emit(uint32_t word) {
  CHECK(g_at < CODE_WORDS);
  g_code[g_at++] = word;
}
static uint32_t offset_field(uint32_t from, uint32_t to, uint32_t bits) { return (to - from) & ((1u << bits) - 1u); }
static void emit_alu(void) { /* over x0-x7 */
  static const uint32_t ops[] = {0x8B000000u, 0xAB000000u, 0xCB000000u, 0xEB000000u, 0xCA000000u, 0xEA000000u};
  const uint32_t op = ops[pick(sizeof(ops) / sizeof(ops[0]))]; /* ADD ADDS SUB SUBS EOR ANDS */
  const uint32_t rm = pick(8), rn = pick(8), rd = pick(8);
  emit(op | (rm << 16) | (rn << 5) | rd);
}
static void emit_call(uint32_t opcode, uint32_t function) {
  const uint32_t target = g_function[function];
  emit(opcode | offset_field(g_at, target, 26));
}
/* A conditional branch whose target patch() fills in: B.cond, CBZ/CBNZ or
 * TBZ/TBNZ (whose offset has only 14 bits). */
static uint32_t emit_conditional(void) {
  const uint32_t at = g_at;
  switch (pick(3)) {
  case 0: emit(0x54000000u | pick(COND_KINDS)); break;
  case 1: emit(0xB4000000u | (pick(2) << 24) | pick(8)); break;
  default: emit(0x36000000u | (pick(2) << 24) | (pick(3) << 19) | pick(8)); break;
  }
  return at;
}
static void patch(uint32_t at, uint32_t target) {
  const uint32_t bits = (g_code[at] & 0x7E000000u) == 0x36000000u ? 14u : 19u;
  g_code[at] |= offset_field(at, target, bits) << 5;
}

static void emit_loop(void) {
  emit(A64_MOVZ_X9 | ((1u + pick(4)) << 5));
  const uint32_t top = g_at;
  emit_alu();
  if (pick(2)) emit_call(A64_BL, pick(LEAVES)); /* leaves keep x9 */
  uint32_t over = 0;
  const bool branch = pick(2) != 0;
  if (branch) over = emit_conditional();
  emit_alu();
  if (branch) patch(over, g_at);
  emit(A64_SUBS_X9_1);
  emit(0x54000000u | COND_NE);
  patch(g_at - 1u, top);
}

static void emit_function(uint32_t index) {
  uint32_t to_epilogue[MAX_PATCHES], patches = 0;
  g_function[index] = g_at;
  if (index < LEAVES) {
    for (uint32_t i = pick(3) + 1u; i > 0; i--) emit_alu();
    emit(A64_RET);
    return;
  }
  emit(A64_PUSH_FRAME);
  for (uint32_t n = 1u + pick(MAX_STATEMENTS); n > 0; n--) {
    switch (pick(8)) {
    case 0: case 1: to_epilogue[patches++] = emit_conditional(); break;
    case 2: { /* if, sometimes around a call */
      const uint32_t over = emit_conditional();
      if (pick(2)) emit_call(A64_BL, pick(index));
      else emit_alu();
      patch(over, g_at);
      break;
    }
    case 3: { /* a return in the middle */
      const uint32_t over = emit_conditional();
      emit(A64_POP_FRAME);
      emit(A64_RET);
      patch(over, g_at);
      break;
    }
    case 4: emit_loop(); break;
    case 5: emit((pick(2) ? A64_STR_SP16 : A64_LDR_SP16) | pick(8)); break;
    case 6: emit_call(A64_BL, pick(index)); break;
    default: emit_alu(); break;
    }
  }
  for (uint32_t i = 0; i < patches; i++) patch(to_epilogue[i], g_at);
  emit(A64_POP_FRAME);
  if (pick(4) == 0) emit_call(A64_B, pick(index)); /* a tail call */
  else emit(A64_RET);
}

typedef struct End_State {
  uint64_t x[REGS], sp, pc, cycles;
  uint32_t pstate;
  uint8_t stack[VMM_PAGE_SIZE];
} End_State;

static void run(VMM_Context *vmm, const CPU_Backend *cpu, CPU_State *s, uint64_t entry, uint64_t seed, End_State *out) {
  static const uint8_t zero[VMM_PAGE_SIZE];
  const uint64_t saved = g_rng;
  g_rng = seed; /* the same registers and budgets for both */
  CHECK_OK(vmm_write_physical(vmm, STACK_PA, zero, sizeof(zero)));
  for (uint8_t r = 0; r < REGS; r++) cpu->set_reg(s, r, pick(4) ? pick(16) : ~(uint64_t)pick(16));
  cpu->set_sp(s, STACK_GVA + VMM_PAGE_SIZE);
  cpu->set_pstate(s, 0);
  cpu->set_pc(s, entry);
  memset(out, 0, sizeof(*out));
  while (out->cycles < CYCLE_LIMIT) {
    const uint64_t left = CYCLE_LIMIT - out->cycles, budget = 1u + pick(pick(2) ? SHORT_BUDGET : LONG_BUDGET);
    CHECK(cpu->run(s, budget < left ? budget : left) == CPU_EXIT_CYCLES_ELAPSED);
    out->cycles += cpu->get_cycles_consumed(s);
  }
  for (uint8_t r = 0; r < REGS; r++) out->x[r] = cpu->get_reg(s, r);
  out->sp = cpu->get_sp(s);
  out->pc = cpu->get_pc(s);
  out->pstate = cpu->get_pstate(s);
  CHECK_OK(vmm_read_physical(vmm, STACK_PA, out->stack, sizeof(out->stack)));
  g_rng = saved;
}

int main(int argc, char **argv) {
  const uint32_t programs = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 0) : DEFAULT_PROGRAMS;
  g_rng = argc > 2 ? strtoull(argv[2], NULL, 0) : DEFAULT_SEED;
  if (!g_rng) g_rng = DEFAULT_SEED;
  /* Larger callees than the default join regions: more shapes in one. */
  CHECK(setenv("JIT_SMALL_CALLEE_INSNS", "16", 0) == 0);
  CHECK(setenv("JIT_SMALL_CALLER_INSNS", "48", 0) == 0);
  CHECK_OK(layout_create());
  VMM_Context *vmm = vmm_create();
  CHECK(vmm != NULL);
  CHECK_OK(vmm_map(vmm, STACK_GVA, STACK_PA, VMM_PAGE_SIZE, VMM_PERM_RW));
  jit_set_hot_threshold(1);
  CPU_State *ref = CPU_BACKEND_INTERPRETER.create(vmm, NULL), *jit = CPU_BACKEND_JIT.create(vmm, NULL);
  CHECK(ref != NULL && jit != NULL);
  for (uint32_t p = 0; p < programs; p++) {
    const uint64_t start = g_rng;
    memset(g_code, 0, sizeof(g_code));
    g_at = 0;
    for (uint32_t f = 0; f < FUNCTIONS; f++) emit_function(f);
    const uint32_t entry = g_at; /* for ever: the functions, the largest first */
    for (uint32_t f = FUNCTIONS; f-- > LEAVES;) emit_call(A64_BL, f);
    emit(A64_B | offset_field(g_at, entry, 26));
    /* A new mapping each time: nothing compiled for the last program is left. */
    CHECK_OK(vmm_write_physical(vmm, CODE_PA, g_code, sizeof(g_code)));
    CHECK_OK(vmm_map(vmm, CODE_GVA, CODE_PA, VMM_PAGE_SIZE, VMM_PERM_RX));
    static End_State a, b;
    const uint64_t seed = g_rng;
    run(vmm, &CPU_BACKEND_INTERPRETER, ref, CODE_GVA + entry * 4u, seed, &a);
    cpu_set_multicore(p % MULTICORE_EVERY == 0);
    run(vmm, &CPU_BACKEND_JIT, jit, CODE_GVA + entry * 4u, seed, &b);
    cpu_set_multicore(false);
    if (memcmp(&a, &b, sizeof(a)) != 0) {
      fprintf(stderr, "[jit_region_test] program %u (seed 0x%llx): pc %llx / %llx, cycles %llu / %llu\n", p,
              (unsigned long long)start, (unsigned long long)a.pc, (unsigned long long)b.pc,
              (unsigned long long)a.cycles, (unsigned long long)b.cycles);
      for (uint32_t r = 0; r < REGS; r++)
        if (a.x[r] != b.x[r])
          fprintf(stderr, "  x%u %llx / %llx\n", r, (unsigned long long)a.x[r], (unsigned long long)b.x[r]);
      for (uint32_t i = 0; i < g_at; i++) fprintf(stderr, "  %3u: %08x\n", i, g_code[i]);
      exit(1);
    }
    CHECK_OK(vmm_unmap(vmm, CODE_GVA, VMM_PAGE_SIZE));
  }
  const Jit_Stats *stats = jit_stats();
  printf("[jit_region_test] %u programs passed (%llu regions compiled, %llu entered)\n", programs,
         (unsigned long long)stats->blocks_compiled, (unsigned long long)stats->block_entries);
  CPU_BACKEND_INTERPRETER.destroy(ref);
  CPU_BACKEND_JIT.destroy(jit);
  vmm_destroy(vmm);
  layout_destroy();
  return 0;
}

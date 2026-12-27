/**
 * Switches inside a JIT region (jit_compile.c switch_at/emit_switch,
 * docs/JIT.md "Switches") against the interpreter: random programs shaped
 * like bytecode interpreters - fetch, bound check, a table jump, handlers
 * that go back to the fetch - with every form of table the compiler reads,
 * handlers that call, loop, branch and fault into the interpreter, a second
 * interpreter called from the first, tables the guest rewrites while it
 * runs (to other handlers, into the middle of one, to code the region
 * never took in), code changed half-way, and entries from outside at any
 * instruction.
 *
 * What the region holds may change speed only, so every register, the
 * data, the table, the PC and the cycle count must match under the same
 * random budgets. Fixed loops at the end check that the switch really
 * stays inside, for every table form and at the region's limits.
 *
 * Natively nothing is compiled; tests/jit_wasm runs this under Node.
 *
 *   jit_switch_test [programs] [seed]
 */
#define _POSIX_C_SOURCE 200809L /* setenv under -std=c11 */
#define CHECK_NAME "jit_switch_test"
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
#define CODE_PAGES 6u /* more than a region may span */
#define CODE_WORDS (CODE_PAGES * VMM_PAGE_SIZE / 4u)
#define DATA_GVA 0x200000ull /* a page of data, then a page of bytecode, then the tables */
#define DATA_PA 0x10000ull
#define DATA_PAGES 4u
#define BYTECODE_GVA (DATA_GVA + VMM_PAGE_SIZE)
#define TABLES_GVA (DATA_GVA + 2u * VMM_PAGE_SIZE)
#define TABLE_BYTES 0x1000u /* one interpreter's: its entries, then the spare ones */
#define DEFAULT_PROGRAMS 1500u
#define COUNTED_PROGRAMS 100u /* from here on, half of them must have had a switch */
#define DEFAULT_SEED 0x6A09E667F3BCC909ull
#define INTERPRETER_SPARE_WORDS 320u /* its largest handler, and what follows them */
#define INTERPRETERS 2u    /* the second calls the first */
#define ENTRIES_MAX 256u
#define SPARES 8u          /* offsets the guest may write over its table's */
#define EXTRA_WORDS 6u
#define CYCLE_LIMIT 4000u
#define SHORT_BUDGET 12u
#define LONG_BUDGET 900u
#define REGS 31u
#define MULTICORE_EVERY 3u
#define SWITCH_OFF_EVERY 9u /* these programs are compiled without */

#define A64_RET 0xD65F03C0u
#define A64_B 0x14000000u
#define A64_BL 0x94000000u
#define A64_B_HI 0x54000008u
#define A64_B_NE 0x54000001u
#define A64_BR 0xD61F0000u
#define A64_ADR 0x10000000u
#define A64_ADRP 0x90000000u
#define A64_ADD_IMM 0x91000000u
#define A64_ADD_LSL 0x8B000000u
#define A64_ADD_EXTENDED 0x8B200000u
#define A64_CMP_W 0x7100001Fu
#define A64_LOAD_INDEX 0x38207800u /* LDRB Wt, [Xn, Xm, LSL #size], with the size and form added */
#define A64_RBIT_X 0xDAC00000u     /* the test's instruction for the interpreter */
#define HELPER_PATTERN "0xFFFFFC00:0xDAC00000"

/* Registers: x0-x7 random work, x9-x12 the dispatch, x16 data, x17
 * bytecode, x19 the inner loop, x20/x21 bytecode positions, x22-x25 bases,
 * x26/x27 how many bytecodes are left, x28/x29 return addresses. */
#define X_INDEX 9u
#define X_BASE 10u
#define X_ENTRY 11u
#define X_DATA 16u
#define X_BYTECODE 17u
#define X_INNER 19u

static uint64_t g_rng;
static uint32_t g_code[CODE_WORDS];
static uint32_t g_at;
static uint8_t g_data[DATA_PAGES * VMM_PAGE_SIZE];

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
static uint32_t field(uint32_t from, uint32_t to, uint32_t bits) { return (to - from) & ((1u << bits) - 1u); }
static void emit_branch(uint32_t opcode, uint32_t target) { emit(opcode | field(g_at, target, 26)); }
static uint32_t alu_word(void) {
  static const uint32_t ops[] = {0x8B000000u, 0xAB000000u, 0xCB000000u, 0xEB000000u, 0xCA000000u, 0xEA000000u};
  const uint32_t op = ops[pick(sizeof(ops) / sizeof(ops[0]))]; /* ADD ADDS SUB SUBS EOR ANDS */
  const uint32_t rm = pick(8), rn = pick(8), rd = pick(8);
  return op | (rm << 16) | (rn << 5) | rd;
}
static void emit_alu(void) { emit(alu_word()); }
static uint32_t emit_conditional(void) {
  const uint32_t at = g_at;
  switch (pick(3)) {
  case 0: emit(0x54000000u | pick(14)); break;
  case 1: emit(0xB4000000u | (pick(2) << 24) | pick(8)); break;
  default: emit(0x36000000u | (pick(2) << 24) | (pick(3) << 19) | pick(8)); break;
  }
  return at;
}
static void patch(uint32_t at, uint32_t target) {
  const uint32_t bits = (g_code[at] & 0x7E000000u) == 0x36000000u ? 14u : 19u;
  g_code[at] |= field(at, target, bits) << 5;
}
/* ADR Xd or ADRP + ADD Xd, to `gva`. */
static void emit_address(uint32_t rd, uint64_t gva, bool pages) {
  const uint64_t pc = CODE_GVA + g_at * 4u;
  if (pages) {
    const uint32_t delta = (uint32_t)((gva >> VMM_PAGE_BITS) - (pc >> VMM_PAGE_BITS));
    emit(A64_ADRP | ((delta & 3u) << 29) | (((delta >> 2) & 0x7FFFFu) << 5) | rd);
    emit(A64_ADD_IMM | ((uint32_t)(gva & VMM_PAGE_OFFSET_MASK) << 10) | (rd << 5) | rd);
    return;
  }
  const uint32_t delta = (uint32_t)(gva - pc);
  emit(A64_ADR | ((delta & 3u) << 29) | (((delta >> 2) & 0x7FFFFu) << 5) | rd);
}

/* One table form: how its entries are loaded and added to the base. */
typedef struct Form {
  uint32_t load; /* size and opc bits */
  uint32_t size, add;
  uint32_t scale; /* the entry counts this many bytes */
  bool negative;  /* sign-extended: the base may lie among the targets */
} Form;
static const Form FORMS[] = {
    {0x00400000u, 1u, A64_ADD_LSL | (2u << 10), 4u, false},                       /* LDRB, LSL #2 */
    {0x00800000u, 1u, A64_ADD_LSL | (2u << 10), 4u, true},                        /* LDRSB X */
    {0x00400000u, 1u, A64_ADD_EXTENDED | (4u << 13) | (2u << 10), 4u, true},      /* LDRB, SXTB #2 */
    {0x40400000u, 2u, A64_ADD_LSL | (2u << 10), 4u, false},                       /* LDRH, LSL #2 */
    {0x40800000u, 2u, A64_ADD_LSL | (2u << 10), 4u, true},                        /* LDRSH X */
    {0x40400000u, 2u, A64_ADD_EXTENDED | (5u << 13) | (2u << 10), 4u, true},      /* LDRH, SXTH #2 */
    {0x40400000u, 2u, A64_ADD_EXTENDED | (1u << 13) | (0u << 10), 1u, false},     /* LDRH, UXTH */
    {0x80800000u, 4u, A64_ADD_LSL, 1u, true},                                     /* LDRSW, LSL #0 */
    {0x80400000u, 4u, A64_ADD_EXTENDED | (6u << 13) | (0u << 10), 1u, true},      /* LDR W, SXTW */
    {0x80400000u, 4u, A64_ADD_EXTENDED | (2u << 13) | (2u << 10), 4u, false},     /* LDR W, UXTW #2 */
    {0x00400000u, 1u, A64_ADD_EXTENDED | (0u << 13) | (2u << 10), 4u, false},     /* LDRB, UXTB #2 */
    {0x00C00000u, 1u, A64_ADD_EXTENDED | (6u << 13) | (2u << 10), 4u, true},      /* LDRSB W, SXTW #2 */
    {0x40C00000u, 2u, A64_ADD_EXTENDED | (6u << 13) | (2u << 10), 4u, true},      /* LDRSH W, SXTW #2 */
    {0x40800000u, 2u, A64_ADD_EXTENDED | (7u << 13) | (2u << 10), 4u, true},      /* LDRSH X, SXTX #2 */
    {0x80800000u, 4u, A64_ADD_EXTENDED | (3u << 13) | (0u << 10), 1u, true},      /* LDRSW, UXTX */
    {0xC0400000u, 8u, A64_ADD_LSL, 1u, true},                                     /* LDR X, LSL #0 */
};
#define FORM_COUNT (sizeof(FORMS) / sizeof(FORMS[0]))

typedef struct Program {
  uint32_t entry;                  /* where it starts */
  uint32_t function[INTERPRETERS]; /* each interpreter's */
  uint32_t leaf, large;            /* two callees */
  uint32_t head[INTERPRETERS];     /* the instruction after its B.HI */
  uint32_t entries[INTERPRETERS];  /* its table's */
  uint64_t base[INTERPRETERS];     /* what they are added to */
  uint32_t words;
  uint32_t patch_at, patch_word;   /* the half-way change */
} Program;

/* 2-4 scalar FP instructions, and an integer load or a branch among them:
 * values the compiler holds in locals have to get across those. */
#define FP_REGS 8u
static void emit_fp(void) {
  static const uint32_t ops[] = {0x1E602800u, 0x1E603800u, 0x1E600800u, 0x1E202800u, 0x1E203800u, 0x1E200800u}; /* FADD FSUB FMUL D, S */
  for (uint32_t n = 2u + pick(3); n > 0; n--) {
    const uint32_t rm = pick(FP_REGS), rn = pick(FP_REGS), rd = pick(FP_REGS), op = ops[pick(sizeof(ops) / sizeof(ops[0]))];
    emit(op | (rm << 16) | (rn << 5) | rd);
    const uint32_t slot = pick(64), v = pick(FP_REGS);
    switch (pick(6)) {
    case 0: emit(0xFD400000u | (slot << 10) | (X_DATA << 5) | v); break; /* LDR D */
    case 1: emit(0xFD000000u | (slot << 10) | (X_DATA << 5) | v); break; /* STR D */
    case 2: emit(0xBD400000u | (slot << 10) | (X_DATA << 5) | v); break; /* LDR S */
    case 3: emit(0xF9400000u | (slot << 10) | (X_DATA << 5) | v); break; /* LDR X */
    case 4: {
      const uint32_t over = emit_conditional();
      emit(op | (rd << 16) | (rm << 5) | v);
      patch(over, g_at);
      break;
    }
    default: break;
    }
  }
}
/* LDUR/STUR X, [SP, #-8 * n] */
static void emit_stack(void) {
  const uint32_t opcode = pick(2) ? 0xF8400000u : 0xF8000000u, offset = 0x200u - 8u * (1u + pick(63));
  const uint32_t rt = pick(8);
  emit(opcode | (offset << 12) | (31u << 5) | rt);
}

static void emit_table_write(uint32_t table_reg, const Form *form, uint32_t entries) {
  /* LDR<size> W12, [table, #spare]; STR<size> W12, [table, #entry] */
  const uint32_t size = form->size == 1u ? 0u : form->size == 2u ? 1u : form->size == 4u ? 2u : 3u;
  const uint32_t load = 0x39400000u | (size << 30), store = 0x39000000u | (size << 30);
  emit(load | ((entries + pick(SPARES)) << 10) | (table_reg << 5) | 12u);
  emit(store | (pick(entries) << 10) | (table_reg << 5) | 12u);
}

static void emit_interpreter(Program *p, uint32_t index) {
  const Form *form = &FORMS[pick(FORM_COUNT)];
  static const uint32_t sizes[] = {8, 9, 12, 16, 24, 40, 64, 115, ENTRIES_MAX};
  const uint32_t entries = sizes[pick(sizeof(sizes) / sizeof(sizes[0]))];
  const uint32_t handlers = pick(4) ? 8u + pick(entries - 7u) : 4u + pick(8);
  const uint32_t position = 20u + index, table_reg = 22u + index, base_reg = 24u + index, left = 26u + index, back = 28u + index;
  const uint64_t table = TABLES_GVA + index * TABLE_BYTES;
  const bool base_in_head = pick(2) != 0, table_in_head = pick(4) == 0, same_register = pick(3) == 0;
  const bool swapped = form->add == A64_ADD_LSL && pick(2), tampers = pick(3) == 0, big = pick(6) == 0;
  uint32_t start[ENTRIES_MAX], base_fix[2], fixes = 0;

  p->function[index] = g_at;
  emit(0xAA0003E0u | (30u << 16) | back); /* MOV back, X30 */
  emit(0xD2800000u | ((20u + pick(200)) << 5) | left);
  if (!table_in_head) emit_address(table_reg, table, true);
  if (!base_in_head) {
    base_fix[fixes++] = g_at;
    emit(0); /* ADR base */
  }
  const uint32_t loop = g_at;
  emit(0xF1000400u | (left << 5) | left); /* SUBS left, left, #1 */
  const uint32_t to_end = g_at;
  emit(0x54000000u); /* B.EQ end */
  emit(0x12002C00u | (position << 5) | X_INDEX); /* AND W9, Wposition, #0xFFF */
  emit(0x38606800u | (X_INDEX << 16) | (X_BYTECODE << 5) | X_INDEX); /* LDRB W9, [X17, X9] */
  emit(A64_ADD_IMM | (1u << 10) | (position << 5) | position);
  if (pick(2)) emit_alu();
  emit(A64_CMP_W | ((entries - 1u) << 10) | (X_INDEX << 5));
  if (pick(3) == 0) emit(0xCA000000u | (3u << 16) | (2u << 5) | 1u); /* EOR X1, X2, X3: leaves the flags */
  const uint32_t to_default = g_at;
  emit(A64_B_HI);
  p->head[index] = g_at;
  if (table_in_head) emit_address(table_reg, table, true);
  const uint32_t base = base_in_head ? X_BASE : base_reg;
  if (base_in_head) {
    base_fix[fixes++] = g_at;
    emit(0);
  }
  const uint32_t loaded = same_register ? X_INDEX : X_ENTRY;
  emit((A64_LOAD_INDEX & ~(form->size == 1u ? 0x1000u : 0u)) | form->load | (X_INDEX << 16) | (table_reg << 5) | loaded);
  static const uint32_t extends[] = {2u, 3u, 6u}; /* UXTW, LSL, SXTW: the same for an index below 2^31 */
  g_code[g_at - 1u] = (g_code[g_at - 1u] & ~(7u << 13)) | (extends[pick(3)] << 13);
  if (pick(8) == 0) emit(A64_RBIT_X | (4u << 5) | 5u); /* for the interpreter, in the middle of block 0 */
  if (pick(4) == 0) emit_alu();
  emit(form->add | ((swapped ? base : loaded) << 16) | ((swapped ? loaded : base) << 5) | X_ENTRY);
  emit(A64_BR | (X_ENTRY << 5));

  const uint32_t first = g_at;
  const uint32_t reach = form->size == 1u ? (form->negative ? 127u : 255u) : form->size == 2u && form->scale == 1u ? 16000u : 0;
  uint32_t made = 0, over;
  while (made < handlers) {
    /* A byte's or a halfword's reach: the rest share the handlers there are. */
    if (reach && made && g_at - first + 60u > reach) break;
    if (g_at + INTERPRETER_SPARE_WORDS > (index + 1u) * (CODE_WORDS / INTERPRETERS)) break;
    start[made++] = g_at;
    for (uint32_t n = pick(big ? 40u : 5u) + 1u; n > 0; n--) {
      if (pick(5) == 0) emit_fp();
      if (pick(8) == 0) emit_stack();
      switch (pick(reach ? 9 : 14)) {
      case 0: case 1: emit_alu(); break;
      case 2: emit(0xF9400000u | (pick(64) << 10) | (X_DATA << 5) | pick(8)); break; /* LDR X, [X16, ...] */
      case 3: emit(0xF9000000u | (pick(64) << 10) | (X_DATA << 5) | pick(8)); break;
      case 4: over = emit_conditional(); emit_alu(); patch(over, g_at); break;
      case 5: over = emit_conditional(); emit_branch(A64_B, loop); patch(over, g_at); break;
      case 6: if (pick(3) == 0) emit(A64_RBIT_X | (pick(8) << 5) | pick(8)); break;
      case 7: if (tampers) emit_table_write(table_reg, form, entries); break;
      case 8: emit_alu(); break;
      case 9: emit_branch(A64_BL, p->leaf); break;
      case 10: if (pick(2)) emit_branch(A64_BL, p->large); break;
      case 11: if (index && pick(4) == 0) emit_branch(A64_BL, p->function[0]); break;
      case 12: { /* a loop of its own */
        emit(0xD2800000u | ((1u + pick(4)) << 5) | X_INNER);
        const uint32_t top = g_at;
        emit_alu();
        emit(0xF1000400u | (X_INNER << 5) | X_INNER);
        emit(A64_B_NE);
        patch(g_at - 1u, top);
        break;
      }
      default: if (made > 1u) { over = emit_conditional(); emit_branch(A64_B, start[pick(made - 1u)]); patch(over, g_at); } break;
      }
    }
    if (pick(12)) emit_branch(A64_B, loop); /* else: on into the next handler */
  }
  emit_branch(A64_B, loop);
  patch(to_default, g_at);
  emit_alu();
  emit_branch(A64_B, loop);
  patch(to_end, g_at);
  emit(0xAA0003E0u | (back << 16) | 30u);
  emit(A64_RET);

  const uint32_t origin = form->negative ? start[pick(made)] : first;
  for (uint32_t i = 0; i < fixes; i++) {
    const uint32_t at = g_at;
    g_at = base_fix[i];
    emit_address(base, CODE_GVA + origin * 4u, false);
    g_at = at;
  }
  p->base[index] = CODE_GVA + origin * 4u;
  p->entries[index] = entries;
  uint8_t *bytes = g_data + (table - DATA_GVA);
  for (uint32_t k = 0; k < entries + SPARES; k++) {
    uint32_t to = k < made ? start[k] : start[pick(made)];
    if (k == entries - 1u && !same_register && pick(8) == 0) to = p->head[index]; /* the head itself: round and round, the index stays */
    if (k >= entries && pick(2)) to += pick(4);                  /* into a handler */
    if (k >= entries && pick(4) == 0) to = loop;
    if (k >= entries && pick(8) == 0 && form->size == 4u) to = p->leaf; /* far away; it returns where the last call did */
    if ((g_code[to] & 0x3FC0001Fu) == 0x3900000Cu) to--; /* not a table write without its load */
    int64_t value = ((int64_t)to - (int64_t)origin) * 4 / (int64_t)form->scale;
    const int64_t top = form->size >= 4u ? INT32_MAX : (1 << (8u * form->size - (form->negative ? 1u : 0u))) - 1;
    if (value > top || value < (form->negative ? -top : 0)) value = ((int64_t)start[0] - (int64_t)origin) * 4 / (int64_t)form->scale;
    memcpy(bytes + k * form->size, &value, form->size); /* little-endian */
  }
}

static void make_program(Program *p) {
  memset(p, 0, sizeof(*p));
  memset(g_code, 0, sizeof(g_code));
  for (uint32_t i = 0; i < sizeof(g_data); i++) g_data[i] = (uint8_t)pick(256);
  if (pick(2)) /* mostly in bounds */
    for (uint32_t i = VMM_PAGE_SIZE; i < 2u * VMM_PAGE_SIZE; i++) g_data[i] = (uint8_t)pick(1u + pick(ENTRIES_MAX));
  g_at = pick(3) ? pick(8) : pick(VMM_PAGE_SIZE / 4u); /* heads near a page's end now and then */
  p->leaf = g_at;
  emit_alu();
  emit(A64_RET);
  p->large = g_at;
  for (uint32_t i = 0; i < 60u; i++) emit_alu();
  emit(A64_RET);
  for (uint32_t i = 0; i < INTERPRETERS; i++) emit_interpreter(p, i);
  p->entry = g_at;
  for (uint32_t i = INTERPRETERS; i-- > 0;) emit_branch(A64_BL, p->function[i]);
  emit_branch(A64_B, p->entry);
  p->words = g_at;
  do p->patch_at = p->leaf + pick(p->words - p->leaf);
  while ((g_code[p->patch_at] & 0x1F000000u) != 0x0B000000u && (g_code[p->patch_at] & 0x1F000000u) != 0x0A000000u);
  p->patch_word = g_code[p->patch_at];
  if ((p->patch_word & 0x1Fu) <= 7u) p->patch_word ^= pick(8) | (pick(8) << 5); /* not the dispatch's own, nor a MOV of X30 */
}

typedef struct End_State {
  uint64_t x[REGS], sp, pc, cycles;
  CPU_Vector_Register v[FP_REGS];
  uint32_t pstate;
  uint8_t data[DATA_PAGES * VMM_PAGE_SIZE];
} End_State;

static void load_code(VMM_Context *vmm) {
  CHECK_OK(vmm_write_physical(vmm, CODE_PA, g_code, sizeof(g_code)));
  CHECK_OK(vmm_map(vmm, CODE_GVA, CODE_PA, sizeof(g_code), VMM_PERM_RX));
}

static void run(VMM_Context *vmm, const CPU_Backend *cpu, CPU_State *s, const Program *p, uint64_t seed, End_State *out) {
  const uint64_t saved = g_rng;
  g_rng = seed; /* the same registers, budgets and entries for both */
  CHECK_OK(vmm_write_physical(vmm, DATA_PA, g_data, sizeof(g_data)));
  load_code(vmm);
  for (uint8_t r = 0; r < REGS; r++) cpu->set_reg(s, r, pick(4) ? pick(16) : ~(uint64_t)pick(16));
  cpu->set_reg(s, X_DATA, DATA_GVA);
  cpu->set_reg(s, X_BYTECODE, BYTECODE_GVA);
  cpu->set_sp(s, DATA_GVA + VMM_PAGE_SIZE);
  for (uint8_t r = 0; r < FP_REGS; r++) {
    const double d = (double)pick(1000) / 8.0;
    CPU_Vector_Register v = {0, 0};
    memcpy(&v.lo, &d, sizeof(d));
    cpu->set_vector_reg(s, r, v);
  }
  cpu->set_pstate(s, 0);
  cpu->set_pc(s, CODE_GVA + p->entry * 4u);
  memset(out, 0, sizeof(*out));
  const bool jumps = pick(3) == 0;
  bool patched = false;
  while (out->cycles < CYCLE_LIMIT) {
    const uint64_t left = CYCLE_LIMIT - out->cycles, budget = 1u + pick(pick(2) ? SHORT_BUDGET : LONG_BUDGET);
    const CPU_ExitReason reason = cpu->run(s, budget < left ? budget : left);
    if (reason != CPU_EXIT_CYCLES_ELAPSED)
      fprintf(stderr, "[jit_switch_test] %s stopped (%d) at %llx\n", cpu->name, (int)reason, (unsigned long long)cpu->get_pc(s));
    CHECK(reason == CPU_EXIT_CYCLES_ELAPSED);
    out->cycles += cpu->get_cycles_consumed(s);
    if (jumps && pick(6) == 0) { /* in from outside: at the start, or at a head with an index past its bound now and then */
      const uint32_t i = pick(INTERPRETERS);
      cpu->set_reg(s, (uint8_t)(22u + i), TABLES_GVA + i * TABLE_BYTES);
      cpu->set_pc(s, CODE_GVA + p->entry * 4u);
      if (pick(2)) {
        cpu->set_reg(s, X_INDEX, pick(p->entries[i] + SPARES));
        cpu->set_reg(s, (uint8_t)(24u + i), p->base[i]);
        cpu->set_reg(s, (uint8_t)(26u + i), 1u + pick(50));
        cpu->set_reg(s, (uint8_t)(28u + i), CODE_GVA + p->entry * 4u);
        cpu->set_reg(s, 30u, CODE_GVA + p->entry * 4u);
        cpu->set_pc(s, CODE_GVA + p->head[i] * 4u);
      }
    }
    if (!patched && out->cycles > CYCLE_LIMIT / 2u) {
      const uint32_t was = g_code[p->patch_at];
      CHECK_OK(vmm_unmap(vmm, CODE_GVA, sizeof(g_code)));
      g_code[p->patch_at] = p->patch_word;
      load_code(vmm);
      g_code[p->patch_at] = was;
      patched = true;
    }
  }
  for (uint8_t r = 0; r < REGS; r++) out->x[r] = cpu->get_reg(s, r);
  for (uint8_t r = 0; r < FP_REGS; r++) out->v[r] = cpu->get_vector_reg(s, r);
  out->sp = cpu->get_sp(s);
  out->pc = cpu->get_pc(s);
  out->pstate = cpu->get_pstate(s);
  CHECK_OK(vmm_read_physical(vmm, DATA_PA, out->data, sizeof(out->data)));
  CHECK_OK(vmm_unmap(vmm, CODE_GVA, sizeof(g_code)));
  g_rng = saved;
}

static void compare(const Program *p, uint32_t number, uint64_t start, const End_State *a, const End_State *b) {
  if (memcmp(a, b, sizeof(*a)) == 0) return;
  fprintf(stderr, "[jit_switch_test] program %u (seed 0x%llx): pc %llx / %llx, cycles %llu / %llu, flags %x / %x\n", number,
          (unsigned long long)start, (unsigned long long)a->pc, (unsigned long long)b->pc,
          (unsigned long long)a->cycles, (unsigned long long)b->cycles, a->pstate, b->pstate);
  for (uint32_t r = 0; r < REGS; r++)
    if (a->x[r] != b->x[r])
      fprintf(stderr, "  x%u %llx / %llx\n", r, (unsigned long long)a->x[r], (unsigned long long)b->x[r]);
  for (uint32_t r = 0; r < FP_REGS; r++)
    if (memcmp(&a->v[r], &b->v[r], sizeof(a->v[r])))
      fprintf(stderr, "  v%u %016llx%016llx / %016llx%016llx\n", r, (unsigned long long)a->v[r].hi, (unsigned long long)a->v[r].lo,
              (unsigned long long)b->v[r].hi, (unsigned long long)b->v[r].lo);
  for (uint32_t i = 0, shown = 0; i < sizeof(a->data) && shown < 8u; i++)
    if (a->data[i] != b->data[i]) {
      fprintf(stderr, "  data+%x %02x / %02x\n", i, a->data[i], b->data[i]);
      shown++;
    }
  if (getenv("SWITCH_TEST_LIST"))
    for (uint32_t i = 0; i < p->words; i++) fprintf(stderr, "  %llx: %08x\n", (unsigned long long)(CODE_GVA + i * 4u), g_code[i]);
  exit(1);
}

/* Fixed loops whose jumps must stay inside their region: every table form,
 * and the region's limits (instructions, pages, a module that does not
 * fit), where the way back to the head has to be in it all the same. */
typedef struct Loop {
  Form form;
  bool same_register;      /* the load overwrites its index */
  uint32_t handlers;
  uint32_t words, filler;  /* a handler: so many of these, then ADD and B */
  bool far;                /* three handlers call functions in pages of their own, and the fetch is in another */
  uint32_t part;           /* with the switch inside, fewer exits than one in so many without (0: not asked) */
} Loop;
#define LOOP_CYCLES 100000u
#define LOOP_WARMUP 5000u /* exits before everything is compiled do not count */
#define LOOP_PART 50u
#define FAR_CALLS 3u
#define FAR_PART 4u /* one of the three functions finds no page left */
#define LONG_HANDLERS 100u
#define LONG_WORDS 22u /* in all more than a region holds (SWITCH_REGION_INSNS) */
#define WIDE_HANDLERS 115u
#define WIDE_WORDS 19u
#define A64_FADD_4S 0x4E22D420u /* FADD V0.4S, V1.4S, V2.4S: a module of these is too big */
#define A64_NOP 0xD503201Fu
#define A64_MOVZ_X15 0xD280000Fu

static void emit_loop(const Loop *l, uint32_t serial) {
  memset(g_code, 0, sizeof(g_code));
  memset(g_data, 0, sizeof(g_data));
  const uint32_t page = VMM_PAGE_SIZE / 4u, loaded = l->same_register ? X_INDEX : X_ENTRY;
  for (uint32_t i = 0; i < FAR_CALLS; i++) {
    g_code[(i + 1u) * page] = A64_NOP;
    g_code[(i + 1u) * page + 1u] = A64_RET;
  }
  g_at = 0;
  emit_address(22u, TABLES_GVA, true);
  const uint32_t enter = g_at;
  emit(A64_B);
  const uint32_t bound = g_at;
  /* The serial number keeps apart what was compiled for the last loop. */
  emit(A64_MOVZ_X15 | (serial << 5));
  emit(A64_CMP_W | ((l->handlers - 1u) << 10) | (X_INDEX << 5));
  const uint32_t to_fetch = g_at;
  emit(A64_B_HI);
  emit(A64_MOVZ_X15 | (serial << 5));
  const uint32_t base_at = g_at;
  emit(0);
  emit((A64_LOAD_INDEX & ~(l->form.size == 1u ? 0x1000u : 0u)) | l->form.load | (X_INDEX << 16) | (22u << 5) | loaded);
  emit(l->form.add | (loaded << 16) | (X_BASE << 5) | X_ENTRY);
  emit(A64_BR | (X_ENTRY << 5));
  const uint32_t first = g_at, fetch = l->far ? (FAR_CALLS + 1u) * page : first + l->handlers * (l->words + 2u);
  for (uint32_t h = 0; h < l->handlers; h++) {
    const int64_t offset = (int64_t)(g_at - first) * 4 / (int64_t)l->form.scale;
    memcpy(g_data + (TABLES_GVA - DATA_GVA) + h * l->form.size, &offset, l->form.size); /* little-endian */
    for (uint32_t i = 0; i < l->words; i++) {
      if (l->far && i == 0 && h < FAR_CALLS) emit_branch(A64_BL, (h + 1u) * page);
      else emit(l->filler);
    }
    emit(A64_ADD_IMM | (h << 10) | (1u << 5) | 1u);
    emit_branch(A64_B, fetch);
  }
  CHECK(!l->far || g_at <= page);
  g_at = fetch;
  /* X9 = (X20 * 5 + 1) % handlers, near enough: every handler's turn comes */
  emit(A64_ADD_IMM | (1u << 10) | (20u << 5) | 20u);
  emit(A64_CMP_W | (l->handlers << 10) | (20u << 5));
  emit(A64_B_NE | (2u << 5));
  emit(0xD2800000u | 20u); /* MOV X20, #0 */
  emit(0x2A1403E0u | X_INDEX); /* MOV W9, W20 */
  emit_branch(A64_B, bound);
  patch(to_fetch, fetch);
  g_code[enter] |= field(enter, fetch, 26);
  g_at = base_at;
  emit_address(X_BASE, CODE_GVA + first * 4u, false);
}

static uint64_t region_exits(const CPU_State *s) {
  uint64_t exits[JIT_EXIT_KINDS] = {0}, all = 0;
  (void)jit_region_exits(s, exits);
  for (uint32_t k = 0; k < JIT_EXIT_KINDS; k++) all += exits[k];
  return all;
}

static uint64_t run_loop(VMM_Context *vmm, const CPU_Backend *cpu, CPU_State *s, uint64_t *x1) {
  CHECK_OK(vmm_write_physical(vmm, DATA_PA, g_data, sizeof(g_data)));
  load_code(vmm);
  for (uint8_t r = 0; r < REGS; r++) cpu->set_reg(s, r, 0);
  cpu->set_pc(s, CODE_GVA);
  uint64_t before = 0;
  static const uint64_t budgets[] = {LOOP_WARMUP, LOOP_CYCLES};
  for (uint32_t i = 0; i < 2u; i++) {
    before = cpu == &CPU_BACKEND_JIT ? region_exits(s) : 0;
    CHECK(cpu->run(s, budgets[i]) == CPU_EXIT_CYCLES_ELAPSED);
  }
  const uint64_t after = cpu == &CPU_BACKEND_JIT ? region_exits(s) : 0;
  *x1 = cpu->get_reg(s, 1);
  CHECK_OK(vmm_unmap(vmm, CODE_GVA, sizeof(g_code)));
  return after - before;
}

/* Returns how many arms the owner's region held. */
static uint64_t check_loop(VMM_Context *vmm, CPU_State *ref, CPU_State *jit, const Loop *l, const char *what, uint32_t number) {
  static uint32_t serial;
  uint64_t want, got[2], exits[2], arms = 0;
  for (uint32_t inside = 0; inside < 2u; inside++) {
    emit_loop(l, ++serial);
    jit_set_switch_regions(inside != 0);
    const uint64_t targets = jit_stats()->switch_targets, regions = jit_stats()->switch_regions;
    exits[inside] = run_loop(vmm, &CPU_BACKEND_JIT, jit, &got[inside]);
    if (jit_stats()->switch_regions != regions)
      arms = (jit_stats()->switch_targets - targets) / (jit_stats()->switch_regions - regions);
  }
  (void)run_loop(vmm, &CPU_BACKEND_INTERPRETER, ref, &want);
  const bool compiled = jit_stats()->blocks_compiled != 0;
  if (got[0] != want || got[1] != want || (compiled && l->part && exits[1] >= exits[0] / l->part)) {
    fprintf(stderr, "[jit_switch_test] %s %u%s: X1 %llx / %llx / %llx, region exits %llu, without switches %llu, %llu arms\n", what,
            number, l->same_register ? " (same register)" : "", (unsigned long long)want, (unsigned long long)got[0],
            (unsigned long long)got[1], (unsigned long long)exits[1], (unsigned long long)exits[0], (unsigned long long)arms);
    exit(1);
  }
  return arms;
}

static void check_loops(VMM_Context *vmm, CPU_State *ref, CPU_State *jit) {
  for (uint32_t f = 0; f < FORM_COUNT; f++)
    for (uint32_t same = 0; same < 2u; same++) {
      const Loop l = {FORMS[f], same != 0, 16u, 1u, A64_NOP, false, LOOP_PART};
      (void)check_loop(vmm, ref, jit, &l, "table form", f);
    }
  const Form halves = {0x40400000u, 2u, A64_ADD_LSL | (2u << 10), 4u, false};
  const Loop lengthy = {halves, false, LONG_HANDLERS, LONG_WORDS, 0xCA030042u /* EOR X2, X2, X3 */, false, 2u};
  (void)check_loop(vmm, ref, jit, &lengthy, "long handlers", 0);
  const Loop far = {halves, false, 16u, 2u, A64_NOP, true, FAR_PART};
  (void)check_loop(vmm, ref, jit, &far, "far pages", 0);
  const Loop wide = {halves, false, WIDE_HANDLERS, WIDE_WORDS, A64_FADD_4S, false, 0};
  const uint64_t arms = check_loop(vmm, ref, jit, &wide, "too big a module", 0);
  CHECK(jit_stats()->blocks_compiled == 0 || (arms > 0 && arms < WIDE_HANDLERS)); /* it shrank, and finished */
}

int main(int argc, char **argv) {
  const uint32_t programs = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 0) : DEFAULT_PROGRAMS;
  g_rng = argc > 2 ? strtoull(argv[2], NULL, 0) : DEFAULT_SEED;
  if (!g_rng) g_rng = DEFAULT_SEED;
  CHECK(setenv("VOLAND_JIT_HELPER", HELPER_PATTERN, 0) == 0);
  CHECK_OK(layout_create());
  VMM_Context *vmm = vmm_create();
  CHECK(vmm != NULL);
  CHECK_OK(vmm_map(vmm, DATA_GVA, DATA_PA, sizeof(g_data), VMM_PERM_RW));
  jit_set_hot_threshold(1);
  CPU_State *ref = CPU_BACKEND_INTERPRETER.create(vmm, NULL), *jit = CPU_BACKEND_JIT.create(vmm, NULL);
  CHECK(ref != NULL && jit != NULL);
  static End_State a, b;
  for (uint32_t n = 0; n < programs; n++) {
    const uint64_t start = g_rng;
    Program p;
    make_program(&p);
    const uint64_t seed = g_rng;
    run(vmm, &CPU_BACKEND_INTERPRETER, ref, &p, seed, &a);
    /* By the program's seed, so that the one compare() prints repeats them. */
    cpu_set_multicore(seed % MULTICORE_EVERY == 0);
    jit_set_switch_regions(seed / MULTICORE_EVERY % SWITCH_OFF_EVERY != 0);
    run(vmm, &CPU_BACKEND_JIT, jit, &p, seed, &b);
    cpu_set_multicore(false);
    compare(&p, n, start, &a, &b);
  }
  const Jit_Stats stats = *jit_stats();
  jit_set_hot_profile(true);
  CPU_BACKEND_JIT.destroy(jit);
  jit = CPU_BACKEND_JIT.create(vmm, NULL); /* counting from here on */
  CHECK(jit != NULL);
  check_loops(vmm, ref, jit);
  if (stats.blocks_compiled && programs >= COUNTED_PROGRAMS)
    CHECK(stats.switch_regions * 2u >= programs && stats.switch_targets >= 4u * stats.switch_regions);
  printf("[jit_switch_test] %u programs passed (%llu regions compiled, %llu with a switch, %.1f targets each)\n",
         programs, (unsigned long long)stats.blocks_compiled, (unsigned long long)stats.switch_regions,
         stats.switch_regions ? (double)stats.switch_targets / (double)stats.switch_regions : 0.0);
  CPU_BACKEND_INTERPRETER.destroy(ref);
  CPU_BACKEND_JIT.destroy(jit);
  vmm_destroy(vmm);
  layout_destroy();
  return 0;
}

/**
 * Abstract CPU backend interface. This is the most important abstraction
 * in the project: every backend (noop, interpreter, ballistic) implements
 * it exactly. Nothing outside backend code should care which backend is
 * active. See docs/DESIGN.md section 8.
 */
#ifndef SWITCH_CPU_CPU_H
#define SWITCH_CPU_CPU_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common/vmm.h"

typedef struct CPU_State CPU_State;
typedef struct CPU_Backend CPU_Backend;

/* ------------------------------------------------------------------ */
/* Common architectural state, embedded by every backend. Layout is    */
/* fixed: the JIT's linear-memory register file (Ballistic, §10)       */
/* already pins it.                                                    */
/* ------------------------------------------------------------------ */

typedef struct CPU_Register_File {
  uint64_t x[31];  /* X0-X30; index 31 does not exist (see get_reg note) */
  uint64_t sp;
  uint64_t pc;
  uint32_t pstate; /* NZCV in bits 31..28, the NZCV system register's layout */
} CPU_Register_File;

#define CPU_PSTATE_N (1u << 31)
#define CPU_PSTATE_Z (1u << 30)
#define CPU_PSTATE_C (1u << 29)
#define CPU_PSTATE_V (1u << 28)
#define CPU_PSTATE_NZCV_MASK 0xF0000000u

/* One 128-bit SIMD&FP register (V0-V31) as two little-endian halves:
 * lo = bits 63..0, hi = bits 127..64. */
typedef struct CPU_Vector_Register {
  uint64_t lo;
  uint64_t hi;
} CPU_Vector_Register;

#define CPU_VECTOR_REGISTER_COUNT 32u

typedef enum CPU_ExitReason {
  CPU_EXIT_CYCLES_ELAPSED, /* budget consumed; thread is preempted */
  CPU_EXIT_SVC,            /* svc_handler ran; thread may now be blocked */
  CPU_EXIT_HALT,           /* guest executed a halting condition */
  CPU_EXIT_BREAKPOINT,
  CPU_EXIT_FAULT,          /* MMU fault or undefined instruction */
} CPU_ExitReason;

/* ------------------------------------------------------------------ */
/* Callbacks set by the emulator core, invoked by the backend.         */
/* ------------------------------------------------------------------ */

typedef void (*CPU_SVC_Handler)(CPU_State *state, uint32_t swi, void *userdata);
typedef void (*CPU_Undefined_Handler)(CPU_State *state, uint32_t instruction, void *userdata);
typedef void (*CPU_Breakpoint_Handler)(CPU_State *state, uint64_t address, void *userdata);

/* ------------------------------------------------------------------ */
/* Backend interface vtable.                                           */
/* ------------------------------------------------------------------ */

struct CPU_Backend
{
  /* Lifecycle. One CPU_State per guest thread; vmm is shared. */
  CPU_State *(*create)(VMM_Context *vmm, void *userdata);
  void (*destroy)(CPU_State *state);

  /* Execution. Runs the thread whose register file is `state` for at most
   * `cycle_budget` cycles. Must be able to stop at translation-block
   * boundaries when the budget expires. Never runs to completion. */
  CPU_ExitReason (*run)(CPU_State *state, uint64_t cycle_budget);
  CPU_ExitReason (*step)(CPU_State *state);
  /* From another host thread: end `state`'s current run() soon (within a
   * block), as if its budget had run out - how a higher-priority thread
   * preempts a running one at once (docs/PARALLEL.md). Safe to call at
   * any time; a request that finds no run in progress is dropped at the
   * next run(). NULL: the run ends at its budget. */
  void (*request_stop)(CPU_State *state);

  /* Exit details, valid after run()/step() returns. */
  uint64_t (*get_fault_address)(CPU_State *state);   /* CPU_EXIT_FAULT */
  uint64_t (*get_cycles_consumed)(CPU_State *state); /* for virtual time */

  /* General purpose registers X0-X30 (index 0-30).
   * Index 31 is INVALID at this interface. ARM64 encoding field 31 means
   * XZR or SP depending on instruction context; that disambiguation is
   * internal to each backend's decode. SP has dedicated accessors below.
   * Backends must debug-assert index <= 30. */
  uint64_t (*get_reg)(CPU_State *state, uint8_t reg_index);
  void (*set_reg)(CPU_State *state, uint8_t reg_index, uint64_t value);

  uint64_t (*get_pc)(CPU_State *state);
  void (*set_pc)(CPU_State *state, uint64_t value);
  uint64_t (*get_sp)(CPU_State *state);
  void (*set_sp)(CPU_State *state, uint64_t value);
  uint32_t (*get_pstate)(CPU_State *state); /* NZCV */
  void (*set_pstate)(CPU_State *state, uint32_t value);

  /* Fast path for HLE. Every SVC reads/writes 6-10 registers; paying an
   * indirect call per register on the hottest HLE path is waste. Backends
   * embed CPU_Register_File as their architectural state and return a
   * pointer that is stable for the state's lifetime. HLE reads regs->x[8]
   * directly. The accessors above remain for the debugger and tests. */
  CPU_Register_File *(*get_register_file)(CPU_State *state);

  uint64_t (*get_sys_reg)(CPU_State *state, uint32_t encoded_reg);
  void (*set_sys_reg)(CPU_State *state, uint32_t encoded_reg, uint64_t value);

  /* SIMD&FP registers V0-V31 (v3.31). FPCR/FPSR go through the sys-reg
   * accessors above (CPU_SYSREG_FPCR/FPSR). Backends must debug-assert
   * index < CPU_VECTOR_REGISTER_COUNT. */
  CPU_Vector_Register (*get_vector_reg)(CPU_State *state, uint8_t index);
  void (*set_vector_reg)(CPU_State *state, uint8_t index, CPU_Vector_Register value);

  /* Code cache management. Called by the SMC path (§5) and module loaders.
   * Shared across all CPU_States of the same process. */
  void (*invalidate_cache)(CPU_State *state, uint64_t guest_va, uint64_t size_bytes);
  void (*clear_cache)(CPU_State *state);

  void (*set_svc_handler)(CPU_State *state, CPU_SVC_Handler handler);
  void (*set_undefined_handler)(CPU_State *state, CPU_Undefined_Handler handler);
  void (*set_breakpoint_handler)(CPU_State *state, CPU_Breakpoint_Handler handler);

  const char *name; /* "noop", "interpreter", "ballistic" */
  const char *version;
  bool supports_jit;
  /* Safe with guest threads on several host threads at once
   * (docs/PARALLEL.md): per-host-thread caches, and store-exclusive /
   * barriers honoured when cpu_multicore() is set. */
  bool supports_multicore;
  /* Runs AArch32 (A32) code: HLE takes SVC arguments in the 32-bit
   * calling convention (hle/kernel/svc32.h). */
  bool aarch32;
};

/* ------------------------------------------------------------------ */
/* Register index reference.                                           */
/* ------------------------------------------------------------------ */

/* X0-X7: args/returns   X29: FP   X30: LR
 * (X8 is NOT the syscall number on Horizon - the SVC immediate is. §12.) */
#define CPU_REG_X0 0u
#define CPU_REG_X29 29u
#define CPU_REG_X30 30u
/* There is no CPU_REG_XZR / CPU_REG_SP constant at this interface.
 * SP: get_sp/set_sp. XZR: not architectural state; nothing to access. */

/* System registers (get_sys_reg/set_sys_reg) are addressed by the MRS/MSR
 * instruction's own field encoding - op0:op1:CRn:CRm:op2 packed into
 * instruction bits [20:5] - so a backend can pass the decoded field group
 * through unchanged and HLE can name registers without a second table.
 * The kernel sets tpidrro_el0 (the TLS block pointer, §12) on every
 * context switch through this interface. */
#define CPU_SYSREG_ENCODE(op0, op1, crn, crm, op2) \
  ((uint32_t)(((op0) << 19) | ((op1) << 16) | ((crn) << 12) | ((crm) << 8) | ((op2) << 5)))
#define CPU_SYSREG_TPIDRRO_EL0 CPU_SYSREG_ENCODE(3u, 3u, 13u, 0u, 3u) /* S3_3_C13_C0_3 */
#define CPU_SYSREG_TPIDR_EL0 CPU_SYSREG_ENCODE(3u, 3u, 13u, 0u, 2u)   /* S3_3_C13_C0_2 */
#define CPU_SYSREG_NZCV CPU_SYSREG_ENCODE(3u, 3u, 4u, 2u, 0u)         /* S3_3_C4_C2_0 */
#define CPU_SYSREG_FPCR CPU_SYSREG_ENCODE(3u, 3u, 4u, 4u, 0u)         /* S3_3_C4_C4_0 */
#define CPU_SYSREG_FPSR CPU_SYSREG_ENCODE(3u, 3u, 4u, 4u, 1u)         /* S3_3_C4_C4_1 */
#define CPU_SYSREG_CNTFRQ_EL0 CPU_SYSREG_ENCODE(3u, 3u, 14u, 0u, 0u)  /* S3_3_C14_C0_0 */
#define CPU_SYSREG_CNTVCT_EL0 CPU_SYSREG_ENCODE(3u, 3u, 14u, 0u, 2u)  /* S3_3_C14_C0_2 */
#define CPU_SYSREG_CNTPCT_EL0 CPU_SYSREG_ENCODE(3u, 3u, 14u, 0u, 1u)  /* S3_3_C14_C0_1; Horizon: CNTVOFF = 0 */
#define CPU_SYSREG_CTR_EL0 CPU_SYSREG_ENCODE(3u, 3u, 0u, 0u, 1u)      /* S3_3_C0_C0_1 */
#define CPU_SYSREG_DCZID_EL0 CPU_SYSREG_ENCODE(3u, 3u, 0u, 0u, 7u)    /* S3_3_C0_C0_7 */


/* ------------------------------------------------------------------ */
/* Backend registry.                                                   */
/* ------------------------------------------------------------------ */

extern const CPU_Backend CPU_BACKEND_NOOP;
extern const CPU_Backend CPU_BACKEND_INTERPRETER; /* Phase 2 */
extern const CPU_Backend CPU_BACKEND_JIT;         /* Voland's ARM64 -> wasm JIT (docs/JIT.md) */
extern const CPU_Backend CPU_BACKEND_BALLISTIC;   /* only if -DCPU_BACKEND=ballistic */

/* Returns the backend selected at configure time (see CPU_BACKEND CMake option). */
const CPU_Backend *cpu_get_active_backend(void);

/* Guest threads run on several host threads at once (docs/PARALLEL.md).
 * Backends then make store-exclusive a host compare-and-swap against the
 * value the load-exclusive read, and barriers / acquire-release accesses
 * host fences. Off (the default) keeps the serial semantics exactly.
 * Changed only while no guest code runs. */
void cpu_set_multicore(bool on);
bool cpu_multicore(void);

/* One clock for all cores (docs/PARALLEL.md "Virtual time"). Each core's
 * CNTVCT is the scheduler's time at its run's start plus its own cycles,
 * so a core that has run further reads a later time than one that has
 * not - and a value one thread read and stored could be later than what
 * another thread reads next: time ran backwards between them. In
 * multicore mode a read returns max(t, the latest time any core read)
 * and records it (atomic). */
uint64_t cpu_clock_monotonic(uint64_t t);
/* Forgets the latest read: virtual time starts over or goes back (when
 * multicore mode turns on, and when a save state is loaded - the clock
 * would stand still until time caught up with the moment of the load).
 * Only while no guest code runs. */
void cpu_clock_reset(void);

/* Exclusive-access watch (diagnostics, docs/PARALLEL.md "Memory model"):
 * with a word set (cpu_watch_set, VOLAND_WATCH_EXCLUSIVE in the
 * emulator), every load- and store-exclusive of that word and the
 * kernel's reads and writes of it go into one ring, numbered by one
 * atomic counter - the order the steps of all cores happened in (a
 * store-exclusive takes its number while it holds the granule).
 * cpu_watch_log prints the latest. Each step names its thread by TLS
 * address (TPIDRRO_EL0 / TPIDRURO, a kernel thread's tls_gva). */
typedef enum CPU_Watch_Kind {
  CPU_WATCH_LOAD_EXCLUSIVE,  /* value: what it read */
  CPU_WATCH_STORE_EXCLUSIVE, /* value: what the load read, desired: the store, flags: CPU_WATCH_* */
  CPU_WATCH_KERNEL_READ,     /* ArbitrateLock: value: the word, desired: owner | waiters it expected */
  CPU_WATCH_KERNEL_WRITE,    /* value: the word before, desired: after */
  CPU_WATCH_STORE,           /* any other store overlapping the word: value: its first 4 bytes, desired: its size */
} CPU_Watch_Kind;
#define CPU_WATCH_STORED 1u        /* the store-exclusive wrote */
#define CPU_WATCH_MONITOR 2u       /* its monitor held this address and size */
#define CPU_WATCH_GRANULE 4u       /* no exclusive store to the granule since the load */
#define CPU_WATCH_ALIAS 8u         /* a store: through another guest address mapping the same bytes */
extern uint64_t g_cpu_watch_gva;   /* 0: off */
static inline bool cpu_watching(uint64_t gva) { return g_cpu_watch_gva != 0 && gva == g_cpu_watch_gva; }
/* The watched word's host address (cpu_watch_set_host; 0: not mapped), so
 * a store through another guest mapping of its bytes is seen too. */
extern uintptr_t g_cpu_watch_host;
void cpu_watch_set_host(uintptr_t host);
static inline bool cpu_watching_host(const void *host, uint32_t size) {
  const uintptr_t at = (uintptr_t)host;
  return g_cpu_watch_host != 0 && at < g_cpu_watch_host + 4u && at + size > g_cpu_watch_host;
}
/* An access of `size` bytes at `gva` overlaps the watched word (4 bytes). */
#define CPU_WATCH_WORD_BYTES 4u
static inline bool cpu_watching_range(uint64_t gva, uint32_t size) {
  return g_cpu_watch_gva != 0 && gva < g_cpu_watch_gva + CPU_WATCH_WORD_BYTES && gva + size > g_cpu_watch_gva;
}
void cpu_watch_set(uint64_t gva);
/* `now`: the word as it reads after the step. */
void cpu_watch_note(CPU_Watch_Kind kind, uint64_t tls, uint32_t value, uint32_t desired, uint32_t flags, uint32_t now);
void cpu_watch_log(void);
/* The newest record (tests): its sequence number, 0 when there is none. */
uint64_t cpu_watch_latest(CPU_Watch_Kind *kind, uint32_t *value, uint32_t *desired, uint32_t *now);

#endif /* SWITCH_CPU_CPU_H */

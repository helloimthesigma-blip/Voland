/**
 * CPU_BACKEND_JIT: Voland's own ARM64 -> WebAssembly JIT (CLAUDE.md rule
 * 10, as amended 2026-10-03; design in docs/JIT.md). Mixed mode over the
 * interpreter: the architectural state IS Interp_State, cold code runs
 * predecoded/interpreted, hot blocks are compiled to wasm functions, and
 * anything the compiler does not cover falls back to the interpreter one
 * instruction at a time. Selected with -DCPU_BACKEND=jit.
 *
 * Natively there is no wasm engine to run compiled blocks, so the native
 * backend is the interpreter plus the emitter (which tests validate); the
 * compiled path only executes under Emscripten.
 */
#ifndef SWITCH_CPU_BACKENDS_JIT_JIT_H
#define SWITCH_CPU_BACKENDS_JIT_JIT_H

#include "cpu/cpu.h"

#include <stdbool.h>
#include <stdint.h>

/* CPU_BACKEND_JIT is declared in cpu.h. The same JIT for AArch32 titles
 * (the A32 front end; state and cold path are cpu/backends/a32's): */
extern const CPU_Backend CPU_BACKEND_A32_JIT;

/* Process-wide counters, for measurement (voland-cli prints them). */
typedef struct Jit_Stats {
  uint64_t blocks_compiled;    /* regions, each a wasm function */
  uint64_t async_compiles;     /* of those requested, compiled off-thread (browser) */
  uint64_t region_blocks;      /* guest blocks in them */
  uint64_t compile_failures;
  uint64_t block_entries;      /* compiled-block calls */
  uint64_t interpreted_blocks; /* blocks the interpreter ran instead */
  uint64_t module_bytes;
  uint64_t generations;        /* code-generation changes seen (each retires every block) */
  uint64_t evictions;          /* compiled blocks dropped from the cache */
  uint64_t stale;              /* compiled blocks whose code changed or was unmapped */
  uint64_t revalidations;      /* compiled blocks kept across a generation change */
  uint64_t direct_simd;        /* SIMD&FP instructions compiled code ran through jit_helper_simd */
  uint64_t simd_fpcr_nonzero;  /* ...with FPCR != 0 (no native fast paths) */
  uint64_t simd_ixc_clear;     /* ...with FPCR 0 but FPSR.IXC clear */
  uint64_t last_fpcr;
  uint64_t helper_simd_fp;     /* instructions compiled code handed to the interpreter: SIMD&FP */
  uint64_t helper_memory_simd; /* ...SIMD&FP loads/stores */
  uint64_t helper_memory_exclusive; /* ...exclusive and acquire/release */
  uint64_t helper_memory;      /* ...other loads/stores (faults, LSE...) */
  uint64_t helper_system;      /* ...system, exceptions */
  uint64_t helper_other;       /* ...everything else */
  uint64_t codegen_ns;         /* host time generating module bytes (jit_compile_block) */
  uint64_t compile_lock_ns;    /* ...waiting for another thread's codegen */
  uint64_t sync_installs;      /* modules compiled and instantiated synchronously */
  uint64_t sync_install_ns;    /* ...and the host time that took (cores always; async is the CPU worker's) */
  uint64_t trimmed;            /* regions removed to stay under the live cap (also in evictions) */
  uint64_t inner_entries;      /* regions compiled for a PC that starts a block inside another compiled region */
  uint64_t switch_regions;     /* regions that own a looping switch (jit_set_switch_regions) */
  uint64_t switch_targets;     /* ...and how many of its targets are blocks of theirs */
  uint64_t recompiles;         /* regions compiled for an entry PC compiled before (any thread; lossy, diagnostics) */
} Jit_Stats;
const Jit_Stats *jit_stats(void);

/* Whether regions follow calls (BL/RET, predicted PLT branches). */
void jit_set_span_calls(bool enabled);

/* The JIT's version, shared by CPU_BACKEND_JIT (A64) and
 * CPU_BACKEND_A32_JIT (the UI shows it; docs/JIT.md "Versions"). */
#define JIT_VERSION "0.6.16"

/* The guest process ended (its threads run no more): each host thread
 * removes the regions it compiled for it before it runs the next, and the
 * next one's code is compiled for the FPCR modes it uses itself. */
void jit_process_ended(void);

/* Interpreted executions of a block before it is compiled. */
void jit_set_hot_threshold(uint32_t executions);

/* Installed regions per host thread before the least recently entered
 * are removed (0: the default, JIT_MAX_LIVE_REGIONS in jit.c). */
void jit_set_max_live_regions(uint32_t regions);

/* Guest registers a region may keep in wasm locals, for regions compiled
 * from now on (0: the default, 8; docs/JIT.md "Guest registers").
 * JIT_LOCAL_REGS in the environment overrides it. */
void jit_set_local_regs(uint32_t count);

/* Whether a looping switch (a bytecode interpreter's main loop) is one
 * region whose table jump stays inside it, for regions compiled from now
 * on (docs/JIT.md "Switches"). JIT_SWITCH=0 or 1 in the environment
 * overrides it. */
#define SWITCH_REGIONS_DEFAULT true
void jit_set_switch_regions(bool enabled);

/* Whether the host's relaxed SIMD multiply-adds round once, for regions
 * compiled from now on: fused operations then use them. jit.c asks the
 * host, and sets it whenever a backend state is made; JIT_NO_FUSED in the
 * environment makes it no (docs/JIT.md "Fused multiply-add"). */
void jit_set_fused_madd(bool fused);

/* Diagnostics: count interpreter fallbacks per opcode (register fields
 * masked out) and print the commonest `top` to stderr. */
void jit_set_fallback_profile(bool enabled);
void jit_print_fallback_profile(uint32_t top);

/* Diagnostics: count region entries; print the `top` regions by entries
 * times entry-block length (PC, entries, instructions in the region). */
void jit_set_hot_profile(bool enabled);
void jit_print_hot_regions(uint32_t top);
/* ...and per guest thread: regions entered and translation-cache misses
 * so far (false while not counting). */
bool jit_region_counts(const CPU_State *state, uint64_t *entries, uint64_t *misses);
/* ...and why its regions left (to another region or the dispatcher). */
typedef enum {
  JIT_EXIT_BRANCH,        /* a direct branch or fall-through out of the region */
  JIT_EXIT_BUDGET,        /* an in-region block that did not fit the budget */
  JIT_EXIT_CALL,          /* BL to a callee that is a region of its own */
  JIT_EXIT_RETURN,        /* RET (A32: a return) not to an in-region return site */
  JIT_EXIT_INDIRECT,      /* BR, BLR, A32 BX/LDR PC */
  JIT_EXIT_INTERPRETER,   /* an instruction the dispatcher interprets */
  JIT_EXIT_KINDS
} Jit_Exit_Kind;
extern const char *const jit_exit_kind_names[JIT_EXIT_KINDS];
bool jit_region_exits(const CPU_State *state, uint64_t exits[JIT_EXIT_KINDS]);

/* Diagnostics: run every thread on the interpreter from now on (a JIT run
 * reaches a scene fast; this checks the JIT there - voland-cli's snapshot
 * job line "interpret"). */
void jit_set_interpret_only(bool enabled);

/* Diagnostics: write every compiled module to DIR/<pc>.wasm (NULL: off). */
void jit_set_dump_directory(const char *directory);

/* Hot code across sessions (docs/JIT.md "Hot code across sessions"):
 * every region entry compiled is kept as a byte offset into the process's
 * code, [base, base + size); an offset imported from an earlier session
 * compiles the first time its PC is reached instead of after the hot
 * threshold. Setting a code region of another size forgets every offset
 * (size 0: off, as after an unload); the same size only moves the base
 * (the same program restored from a save state). Process-wide; any
 * thread may export or import while cores run. */
void jit_hot_set_code(uint64_t base, uint64_t size);
/* Up to `capacity` offsets, compiled this session or imported; returns
 * how many were written. */
uint32_t jit_hot_export(uint32_t *out, uint32_t capacity);
/* Marks `count` offsets for compiling on first sight; returns how many
 * were new (offsets outside the code region or over the table's bound
 * are skipped). */
uint32_t jit_hot_import(const uint32_t *offsets, uint32_t count);
/* Offsets kept (compiled or imported), and imported ones not yet compiled. */
uint32_t jit_hot_count(void);
uint32_t jit_hot_pending(void);

#endif /* SWITCH_CPU_BACKENDS_JIT_JIT_H */

#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 */
/**
 * CPU_BACKEND_JIT (jit.h, docs/JIT.md): the mixed-mode run loop, the
 * compiled-block cache and the wasm module installer.
 *
 * The state is Jit_State, whose first member is the interpreter's
 * Interp_State, so every accessor, the SVC/undefined/breakpoint plumbing
 * and the cache-maintenance entry points are the interpreter's own; only
 * create() and run() differ.
 *
 * run(): at each block start, a compiled block for that PC runs if the
 * remaining budget covers its full length (so budget boundaries are the
 * interpreter's, exactly); otherwise the interpreter runs one predecoded
 * block and the PC's execution count goes up. Past the hot threshold the
 * block is compiled (jit_compile.c) and installed into the module's
 * function table (Emscripten addFunction), then called through a function
 * pointer. Natively there is no wasm engine: installation fails, nothing
 * is compiled, and the loop is the interpreter's.
 *
 * Code validity: blocks are compiled only from executable, non-writable
 * pages. When interp_code_generation() moves (any vmm mapping change, IC
 * IVAU, invalidate/clear_cache) a block is not thrown away but re-checked
 * the next time its PC comes up: still executable and not writable, and
 * the same instruction bytes (a 64-bit hash of them) - compiled code
 * depends on nothing else. Games map and unmap data constantly, so
 * retiring every block per mapping change recompiled everything.
 * Retired functions leave the table when their cache slot is reused.
 */
#include "cpu/backends/jit/jit.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>

#include "common/assert.h"
#include "common/log.h"
#include "cpu/backends/jit/jit_internal.h"
#include "cpu/backends/a32/a32.h"
#include "cpu/backends/a32/a32_internal.h"
#include "cpu/backends/jit/jit_wasm.h"

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#include <emscripten/heap.h>
#include <emscripten/threading.h>
#endif

_Static_assert(JIT_MAX_BLOCK_INSNS <= JIT_SLOT_LENGTH_MASK, "a block's length fits its slot");
#define JIT_HIT_COUNTERS (1u << 16)
/* Interpreted executions before a block is compiled. Measured on
 * a commercial game (docs/JIT.md "Measuring"): 16 compiled ~2.5x the modules of
 * 256 for the same guest speed, and module compilation is the JIT's
 * largest overhead while games load. Tears of the Kingdom on 3 cores
 * (Node, equal wall time): 4096 got 19% further than 256 with 59% fewer
 * modules and no evictions at the live cap; 16384 no further than 4096.
 * Super Smash Bros. Ultimate's crash at a movie change, first blamed on
 * 4096, happened at 256 too: it was instant NVDEC completion
 * (docs/JIT.md). 8192 then beat 4096: TOTK 4-6% further in Node and
 * ~2.5% more browser fps, Silksong and SSBU unchanged; 16384 lost. */
#define JIT_DEFAULT_HOT_THRESHOLD 8192u
/* Installed regions per host thread. Each holds an engine module and its
 * machine code until it is removed; TOTK compiles ~70k distinct regions
 * per core in its first minutes and the browser tab died at ~200k live
 * ones. Over the cap, regions not entered since the hand last passed are
 * removed until 7/8 of it remain. Each live region costs ~35 KB of engine
 * memory per host thread: TOTK on 3 cores (Node, 400k slices) peaked at
 * 6.3 GB with 32768, 5.4 GB with 24576 (+8% compiles, same speed) and
 * 4.4 GB with 16384, which thrashes (6x the compiles). In the browser
 * at Lookout Landing (12 minutes standing, 3 cores) 24576 and 32768
 * trimmed ~15k regions per 10 s once the area had streamed in and the
 * frame rate sank from ~10 to ~5 fps; 40960 trimmed none and held 9-10.7
 * fps for +1.2 GB in the tab (49152: +2.2 GB, no faster). */
#define JIT_MAX_LIVE_REGIONS 40960u
#define JIT_RECENT_BLOCKS 64u

#define CODE_HASH_OFFSET 0xCBF29CE484222325ull /* FNV-1a 64 */
#define CODE_HASH_PRIME 0x100000001B3ull

static uint64_t code_hash(uint64_t hash, const uint32_t *code, uint32_t count) {
  for (uint32_t i = 0; i < count; i++) hash = (hash ^ code[i]) * CODE_HASH_PRIME;
  return hash;
}

/* The block's code as it is mapped now, or NULL if it is no longer
 * executable-and-not-writable. */
static const uint32_t *block_code(const Interp_State *s, uint64_t pc) {
  const uint64_t pte = vmm_pte_inline(s->l1, pc);
  if ((pte & VMM_PERM_X) == 0 || (pte & VMM_PERM_W) != 0 || (pc & 3u)) return NULL;
  VMM_Fault fault;
  return (const uint32_t *)(const void *)vmm_translate_inline(s->l1, pc, VMM_PERM_X, &fault);
}

/* The hash of every range's words as mapped now; false if any range is no
 * longer executable-and-not-writable. */
static bool ranges_hash(const Interp_State *s, const Jit_Code_Range *ranges, uint32_t count, uint64_t *hash) {
  uint64_t h = CODE_HASH_OFFSET;
  for (uint32_t i = 0; i < count; i++) {
    const uint32_t *code = block_code(s, ranges[i].start);
    if (!code) return false;
    h = code_hash(h, code, ranges[i].words);
  }
  *hash = h;
  return true;
}

/* Jit_Code_Source over a guest thread's address space. */
static const uint32_t *source_page_code(void *context, uint64_t page) {
  return block_code((const Interp_State *)context, page);
}
static bool source_entry_reg(void *context, uint32_t index, uint64_t *value) {
  const Interp_State *s = (const Interp_State *)context;
  if (index > CPU_REG_X30) return false;
  *value = s->regs.x[index];
  return true;
}
static bool source_peek64(void *context, uint64_t address, uint64_t *value) {
  const Interp_State *s = (const Interp_State *)context;
  if (vmm_access_crosses_page(address, sizeof(uint64_t))) return false;
  VMM_Fault fault;
  const uint8_t *host = vmm_translate_inline(s->l1, address, VMM_PERM_R, &fault);
  if (!host) return false;
  memcpy(value, host, sizeof(*value));
  return true;
}

/* Host time for the compile counters (Jit_Stats). */
static uint64_t jit_now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* Everything compiled code depends on, per host thread. Compiled
 * functions live in the function table of the host thread that installed
 * them, so with parallel guest threads (docs/PARALLEL.md) every core
 * compiles into its own cache - and each module bakes in its own thread's
 * cache and generation addresses (Jit_Link), so chaining never leaves the
 * thread either. The first thread to run uses the static instance (free
 * again when it exits); any other allocates one once. Both are released,
 * functions removed from the thread's table, when the thread exits. */
typedef struct Jit_Thread {
  /* Compiled blocks only; cold code is counted in hits (hashed, untagged:
   * an alias just makes a block hot a little early). */
  Jit_Cache cache;
  uint16_t hits[JIT_HIT_COUNTERS];
  /* The code generation the dispatcher last saw (for the counters).
   * Chained blocks check the shared one (vmm.h) - entries validated in it,
   * jit_compile.c emit_chain - so another core's mapping change stops
   * them at once. */
  uint64_t generation;
  uint64_t hand; /* second-chance replacement: the way a full set starts its sweep at */
  uint8_t module[JIT_MODULE_BYTES];
  /* The dispatcher's last block starts (bit 63: a compiled region was
   * entered), for the crash report. */
  uint64_t recent[JIT_RECENT_BLOCKS];
  uint32_t recent_next;
  /* This thread's counters: every core bumping one shared struct on each
   * block entry made its cache line bounce between cores (and raced).
   * jit_stats() sums the threads. */
  Jit_Stats stats;
  /* Installed regions, and the hand that trims them back under
   * JIT_MAX_LIVE_REGIONS (whole-cache second chance). */
  uint32_t live;
  uint32_t sweep;
  uint32_t process; /* g_process when its regions were compiled */
} Jit_Thread;

#define JIT_RECENT_COMPILED (1ull << 63)

static void note_block(Jit_Thread *t, uint64_t pc_and_flag) {
  t->recent[t->recent_next] = pc_and_flag;
  t->recent_next = (t->recent_next + 1u) % JIT_RECENT_BLOCKS;
}

/* A run ended in a fault or breakpoint: the registers and how the
 * dispatcher got there (chained regions do not pass through it, so a
 * compiled entry may have run through several regions). */
#define JIT_FAULT_REPORT_BEFORE 0x1000u /* the page before a fault, in the report */

static void report_stop(const Jit_Thread *t, const Interp_State *s, CPU_ExitReason reason) {
  log_error("[jit] %s at pc=0x%010llx (fault address 0x%010llx), sp=0x%010llx nzcv=%x",
            reason == CPU_EXIT_FAULT ? "fault" : "breakpoint", (unsigned long long)s->regs.pc,
            (unsigned long long)s->fault_address, (unsigned long long)s->regs.sp, s->regs.pstate >> 28);
  for (uint32_t r = 0; r < 31u; r += 4u) {
    log_error("[jit]   x%-2u %016llx %016llx %016llx %016llx", r, (unsigned long long)s->regs.x[r],
              (unsigned long long)(r + 1u < 31u ? s->regs.x[r + 1u] : 0), (unsigned long long)(r + 2u < 31u ? s->regs.x[r + 2u] : 0),
              (unsigned long long)(r + 3u < 31u ? s->regs.x[r + 3u] : 0));
  }
  char line[JIT_RECENT_BLOCKS * 24u];
  uint32_t used = 0;
  for (uint32_t i = 0; i < JIT_RECENT_BLOCKS; i++) {
    const uint64_t v = t->recent[(t->recent_next + i) % JIT_RECENT_BLOCKS];
    if (!v) continue;
    used += (uint32_t)snprintf(line + used, sizeof(line) - used, " %s%llx", (v & JIT_RECENT_COMPILED) ? "*" : "",
                               (unsigned long long)(v & ~JIT_RECENT_COMPILED));
    if (used >= sizeof(line)) break;
  }
  log_error("[jit] recent block starts (oldest first, * = compiled region entered):%s", line);
  const Jit_State *j = (const Jit_State *)(const void *)s;
  if (j->tlb_stale) /* JIT_TLB_VERIFY=1: this run's stale translation-cache hits */
    log_error("[jit] TLB verify: %llu stale hits this run, the last at 0x%llx (pc 0x%llx)", (unsigned long long)j->tlb_stale,
              (unsigned long long)j->tlb_stale_gva, (unsigned long long)j->tlb_stale_pc);
  if (reason != CPU_EXIT_FAULT || !s->vmm) return;
  /* What the address space holds there now: mapped means the access saw
   * stale translation state (or a mapping that landed in between), not a
   * hole in the guest's memory. */
  for (uint32_t k = 0; k < 2u; k++) {
    const uint64_t at = k ? s->fault_address - JIT_FAULT_REPORT_BEFORE : s->fault_address;
    VMM_Region_Info info;
    if (!error_is_ok(vmm_query(s->vmm, at, &info))) continue;
    log_error("[jit]   %s %llx: %s run %llx+%llx perms %x", k ? "before" : "fault", (unsigned long long)at,
              info.is_mapped ? "mapped" : "unmapped", (unsigned long long)info.base_gva, (unsigned long long)info.size,
              info.perms);
  }
}

static Jit_Thread g_main_thread;
static uint32_t g_hot_threshold = JIT_DEFAULT_HOT_THRESHOLD;
/* Hashed like the per-thread hit counters: the PC of the last region any
 * host thread compiled there (exact, so an alias never skips the
 * threshold - that compiled cold code and thrashed the cache). Another core then compiles it on first sight
 * instead of interpreting it up to the threshold again - cheap, since the
 * module bytes are identical and the engine shares the compiled code
 * (docs/PARALLEL.md). Consulted in multicore mode only, so serial runs
 * keep the threshold for recompiling evicted code too. */
static uint64_t g_compiled_somewhere[JIT_HIT_COUNTERS]; /* the exact PC, 0 = none */
/* Multicore: interpreted executions counted over all cores. Per-core
 * counts let a block run up to the threshold on every core before any
 * compiled it (a guest thread migrates between cores), so cores
 * interpreted 1.7x the blocks serial does. */
static uint16_t g_shared_hits[JIT_HIT_COUNTERS];

void jit_set_hot_threshold(uint32_t executions) { g_hot_threshold = executions ? executions : 1u; }

/* VOLAND_JIT_SKIP=lo-hi[,lo-hi...] (diagnostics; ?env= in the browser):
 * regions whose entry PC, as an offset from the code region's base (the
 * first module), lies in any [lo, hi) range are never compiled,
 * so the interpreter runs them - bisecting a miscompile by guest address
 * (with JIT_MAX_REGION_BLOCKS=1 and JIT_SMALL_CALLEE_INSNS=0 a region
 * holds only its own block, so the ranges are exact). */
#define JIT_SKIP_RANGES 16u
static uint64_t g_hot_base, g_hot_size; /* the code region (below); size 0: off */
static uint64_t g_skip[JIT_SKIP_RANGES][2];
static uint32_t g_skip_count;

static void read_skip_ranges(const char *v) {
  g_skip_count = 0;
  while (v && *v && g_skip_count < JIT_SKIP_RANGES) {
    char *end;
    const uint64_t lo = strtoull(v, &end, 0);
    if (*end != '-') break;
    const uint64_t hi = strtoull(end + 1, &end, 0);
    g_skip[g_skip_count][0] = lo;
    g_skip[g_skip_count][1] = hi;
    g_skip_count++;
    v = *end == ',' ? end + 1 : NULL;
  }
}

bool jit_skipped(uint64_t pc) {
  if (!g_skip_count) return false;
  /* Offsets from the code region (jit_hot_set_code: the first module's
   * base), as guest modules load at a different address every boot. */
  const uint64_t at = pc - g_hot_base;
  for (uint32_t k = 0; k < g_skip_count; k++)
    if (at >= g_skip[k][0] && at < g_skip[k][1]) return true;
  return false;
}

/* Hot code across sessions (jit_hot_*, docs/JIT.md): an open-addressed
 * set of the region entries compiled, each a byte offset into the code
 * region plus one (0 = empty), JIT_HOT_IMPORTED while an offset from an
 * earlier session waits to be reached. Lossless up to JIT_HOT_MAX; Tears
 * of the Kingdom compiles ~70k regions in its first minutes. */
#define JIT_HOT_BITS 17u
#define JIT_HOT_SLOTS (1u << JIT_HOT_BITS)
#define JIT_HOT_MAX (JIT_HOT_SLOTS - JIT_HOT_SLOTS / 4u)
#define JIT_HOT_IMPORTED 0x80000000u
#define JIT_HOT_KEY_MASK (JIT_HOT_IMPORTED - 1u)
#define JIT_HOT_HASH 0x9E3779B1u
static uint32_t g_hot[JIT_HOT_SLOTS];
static uint32_t g_hot_used, g_hot_waiting;

/* The key for `pc`, 0 when it is outside the code region. */
static uint32_t hot_key(uint64_t pc) {
  if (pc < g_hot_base || pc - g_hot_base >= g_hot_size) return 0;
  return (uint32_t)(pc - g_hot_base) + 1u;
}

/* The slot holding `key`, or the empty slot where it would go (NULL: full). */
static uint32_t *hot_slot(uint32_t key) {
  uint32_t i = (key * JIT_HOT_HASH) >> (32u - JIT_HOT_BITS);
  for (uint32_t n = 0; n < JIT_HOT_SLOTS; n++, i = (i + 1u) & (JIT_HOT_SLOTS - 1u)) {
    const uint32_t v = __atomic_load_n(&g_hot[i], __ATOMIC_RELAXED);
    if (!v || (v & JIT_HOT_KEY_MASK) == key) return &g_hot[i];
  }
  return NULL;
}

/* Adds `key` (with `flags`) unless present; true when it was added. */
static bool hot_insert(uint32_t key, uint32_t flags) {
  for (;;) {
    uint32_t *slot = hot_slot(key);
    if (!slot) return false;
    uint32_t v = __atomic_load_n(slot, __ATOMIC_RELAXED);
    if (v) return false;
    if (__atomic_load_n(&g_hot_used, __ATOMIC_RELAXED) >= JIT_HOT_MAX) return false;
    if (__atomic_compare_exchange_n(slot, &v, key | flags, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
      __atomic_add_fetch(&g_hot_used, 1u, __ATOMIC_RELAXED);
      if (flags & JIT_HOT_IMPORTED) __atomic_add_fetch(&g_hot_waiting, 1u, __ATOMIC_RELAXED);
      return true;
    }
    /* another thread took the slot: probe again (it may be this key) */
  }
}

/* A region was installed for `pc`: kept, and no longer waiting. */
static void hot_note(uint64_t pc) {
  const uint32_t key = hot_key(pc);
  if (!key) return;
  uint32_t *slot = hot_slot(key);
  if (slot && __atomic_load_n(slot, __ATOMIC_RELAXED)) {
    if (__atomic_fetch_and(slot, ~JIT_HOT_IMPORTED, __ATOMIC_RELAXED) & JIT_HOT_IMPORTED)
      __atomic_sub_fetch(&g_hot_waiting, 1u, __ATOMIC_RELAXED);
    return;
  }
  (void)hot_insert(key, 0);
}

/* Whether `pc` was hot in an earlier session and is not compiled yet.
 * Clears the mark: if the compile fails, the threshold applies. */
static bool hot_take(uint64_t pc) {
  if (!__atomic_load_n(&g_hot_waiting, __ATOMIC_RELAXED)) return false;
  const uint32_t key = hot_key(pc);
  if (!key) return false;
  uint32_t *slot = hot_slot(key);
  if (!slot || !(__atomic_load_n(slot, __ATOMIC_RELAXED) & JIT_HOT_IMPORTED)) return false;
  if (!(__atomic_fetch_and(slot, ~JIT_HOT_IMPORTED, __ATOMIC_RELAXED) & JIT_HOT_IMPORTED)) return false;
  __atomic_sub_fetch(&g_hot_waiting, 1u, __ATOMIC_RELAXED);
  return true;
}

void jit_hot_set_code(uint64_t base, uint64_t size) {
  if (size && size == g_hot_size) { /* the same program at another base (a save state's) */
    /* Marks this session used up stay used: re-arming them all compiled
     * code that is lukewarm here, for no gain (docs/JIT.md). */
    g_hot_base = base;
    return;
  }
  memset(g_hot, 0, sizeof(g_hot));
  g_hot_used = 0;
  g_hot_waiting = 0;
  g_hot_base = base;
  g_hot_size = size <= JIT_HOT_KEY_MASK - 1u ? size : 0; /* offsets + 1 must fit beside the flag */
}

/* VOLAND_JIT_HOT=0 (diagnostics; ?env= in the browser): no list in or
 * out - the first session's behaviour, and the stored list kept as it is,
 * for A/B runs. */
static bool hot_disabled(void) {
  const char *hot = getenv("VOLAND_JIT_HOT");
  return hot && strcmp(hot, "0") == 0;
}

uint32_t jit_hot_export(uint32_t *out, uint32_t capacity) {
  if (hot_disabled()) return 0;
  uint32_t n = 0;
  for (uint32_t i = 0; i < JIT_HOT_SLOTS && n < capacity; i++) {
    const uint32_t v = __atomic_load_n(&g_hot[i], __ATOMIC_RELAXED) & JIT_HOT_KEY_MASK;
    if (v) out[n++] = v - 1u;
  }
  return n;
}

uint32_t jit_hot_import(const uint32_t *offsets, uint32_t count) {
  if (hot_disabled()) return 0;
  uint32_t added = 0;
  for (uint32_t i = 0; i < count; i++) {
    if (!g_hot_size || offsets[i] >= g_hot_size) continue;
    if (hot_insert(offsets[i] + 1u, JIT_HOT_IMPORTED)) added++;
  }
  return added;
}

uint32_t jit_hot_count(void) { return __atomic_load_n(&g_hot_used, __ATOMIC_RELAXED); }
uint32_t jit_hot_pending(void) { return __atomic_load_n(&g_hot_waiting, __ATOMIC_RELAXED); }

static uint32_t g_max_live = JIT_MAX_LIVE_REGIONS;
void jit_set_max_live_regions(uint32_t regions) { g_max_live = regions ? regions : JIT_MAX_LIVE_REGIONS; }

static bool g_hot_profile;
static bool g_span_calls = true;
void jit_set_span_calls(bool enabled) { g_span_calls = enabled; }
void jit_set_hot_profile(bool enabled) { g_hot_profile = enabled; }

bool jit_region_counts(const CPU_State *state, uint64_t *entries, uint64_t *misses) {
  const Jit_State *j = (const Jit_State *)state;
  if (!g_hot_profile || !j) return false;
  *entries = j->region_entries;
  *misses = j->tlb_misses;
  return true;
}

const char *const jit_exit_kind_names[JIT_EXIT_KINDS] = {"branch", "budget", "call", "return", "indirect",
                                                         "interpreter"};

bool jit_region_exits(const CPU_State *state, uint64_t exits[JIT_EXIT_KINDS]) {
  const Jit_State *j = (const Jit_State *)state;
  if (!g_hot_profile || !j) return false;
  memcpy(exits, j->region_exits, sizeof(j->region_exits));
  return true;
}

void jit_print_hot_regions(uint32_t top) {
  const Jit_Entry *g_cache = g_main_thread.cache.entries; /* the first core's (the CLI runs one) */
  static bool printed[JIT_CACHE_ENTRIES];
  memset(printed, 0, sizeof(printed));
  uint64_t entries = 0, weighted = 0;
  for (uint32_t i = 0; i < JIT_CACHE_ENTRIES; i++) {
    if (!g_cache[i].function) continue;
    entries += g_cache[i].entries;
    weighted += g_cache[i].entries * g_cache[i].length;
  }
  fprintf(stderr, "  region entries %llu (cached regions), entry-block instructions per entry %.1f\n",
          (unsigned long long)entries, entries ? (double)weighted / (double)entries : 0.0);
  for (uint32_t n = 0; n < top; n++) {
    uint32_t best = JIT_CACHE_ENTRIES;
    uint64_t best_weight = 0;
    for (uint32_t i = 0; i < JIT_CACHE_ENTRIES; i++) {
      const uint64_t weight = g_cache[i].entries * g_cache[i].length;
      if (g_cache[i].function && !printed[i] && weight > best_weight) {
        best = i;
        best_weight = weight;
      }
    }
    if (best == JIT_CACHE_ENTRIES) return;
    printed[best] = true;
    fprintf(stderr, "  %010llx  %12llu entries  entry block %3u insns  first range %4u words\n",
            (unsigned long long)g_cache[best].pc, (unsigned long long)g_cache[best].entries, g_cache[best].length,
            g_cache[best].ranges[0].words);
  }
}

static const char *g_dump_directory;
void jit_set_dump_directory(const char *directory) { g_dump_directory = directory; }

#define DUMP_PATH_BYTES 512u
static void dump_module(uint64_t pc, const uint8_t *bytes, uint32_t length) {
  char path[DUMP_PATH_BYTES];
  snprintf(path, sizeof(path), "%s/%010llx.wasm", g_dump_directory, (unsigned long long)pc);
  FILE *f = fopen(path, "wb");
  if (!f) return;
  fwrite(bytes, 1, length, f);
  fclose(f);
}

/* The guest code a region was compiled from: DIR/<pc>.s, for an
 * assembler + disassembler (".word" per instruction, the address in a
 * comment). */
static void dump_code(uint64_t pc, uint64_t start, const uint32_t *words, uint32_t count) {
  char path[DUMP_PATH_BYTES];
  snprintf(path, sizeof(path), "%s/%010llx.s", g_dump_directory, (unsigned long long)pc);
  FILE *f = fopen(path, "a");
  if (!f || !words) {
    if (f) fclose(f);
    return;
  }
  fprintf(f, "// region %llx, code from %llx\n", (unsigned long long)pc, (unsigned long long)start);
  for (uint32_t i = 0; i < count; i++) {
    fprintf(f, ".word 0x%08x // %llx\n", words[i], (unsigned long long)(start + 4u * i));
  }
  fclose(f);
}

/* ------------------------------------------------------------------ */
/* Installing modules.                                                 */
/* ------------------------------------------------------------------ */

/* Asynchronous compilations requested / completed (browser CPU worker). */
static uint32_t g_async_requested, g_async_completed;

#ifdef __EMSCRIPTEN__
EM_JS_DEPS(voland_jit, "$addFunction,$removeFunction")

/* Compiles and instantiates the module synchronously (fine off the main
 * thread, which is where the core runs) and returns the table index of
 * its exported block function, or 0 on failure. */
EM_JS(int64_t, jit_js_install,
      (const uint8_t *bytes, size_t length, void *interpret, void *read, void *store, void *write, void *simd), {
  try {
    /* WebAssembly.Module refuses views of shared memory: copy into one
     * reused, growing, non-shared buffer rather than a new one per module. */
    const start = Number(bytes), size = Number(length);
    if (!globalThis.volandJitBytes || globalThis.volandJitBytes.length < size) {
      globalThis.volandJitBytes = new Uint8Array(Math.max(size, 65536) * 2);
    }
    const staging = globalThis.volandJitBytes.subarray(0, size);
    staging.set(HEAPU8.subarray(start, start + size));
    const module = new WebAssembly.Module(staging);
    const instance = new WebAssembly.Instance(module, {
      env: {
        memory: wasmMemory,
        table: wasmTable,
        interpret: wasmTable.get(interpret),
        read: wasmTable.get(read),
        store: wasmTable.get(store),
        write: wasmTable.get(write),
        simd: wasmTable.get(simd),
      },
    });
    return BigInt(addFunction(instance.exports.b, 'ip'));
  } catch (error) {
    console.error('[jit] module rejected:', error);
    return 0n;
  }
})

EM_JS(void, jit_js_remove, (int64_t index), { removeFunction(Number(index)); })

/* Whether relaxed_madd and relaxed_nmadd exist here and round once, for
 * f64 and f32: (1 + e)^2 - (1 + 2e) is e^2 fused, 0 when the product was
 * rounded first. The module has a = f64x2 madd, b = nmadd, c, d = f32x4. */
EM_JS(int, jit_js_fuses, (void), {
  const body = (splat, op, extract) => [20, 0, 0x20, 0, 0xfd, splat, 0x20, 1, 0xfd, splat, 0x20, 2, 0xfd, splat,
    0xfd, op, 2, 0xfd, extract, 0, 0x0b];
  const bytes = new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    1, 15, 2, 0x60, 3, 0x7c, 0x7c, 0x7c, 1, 0x7c, 0x60, 3, 0x7d, 0x7d, 0x7d, 1, 0x7d,
    3, 5, 4, 0, 0, 1, 1,
    7, 17, 4, 1, 0x61, 0, 0, 1, 0x62, 0, 1, 1, 0x63, 0, 2, 1, 0x64, 0, 3,
    10, 85, 4].concat(body(0x14, 0x87, 0x21), body(0x14, 0x88, 0x21), body(0x13, 0x85, 0x1f), body(0x13, 0x86, 0x1f)));
  try {
    if (!WebAssembly.validate(bytes)) return 0;
    const f = new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports;
    const e = 2 ** -30, x = 1 + e, y = 1 + 2 * e, g = 2 ** -13, p = 1 + g, q = 1 + 2 * g;
    return f.a(x, x, -y) === e * e && f.b(x, x, y) === -e * e && f.c(p, p, -q) === g * g && f.d(p, p, q) === -g * g ? 1 : 0;
  } catch (error) {
    return 0;
  }
})

/* Asynchronous compilation (browser CPU worker only): V8 compiles on its
 * background threads while the block keeps running in the interpreter;
 * the promise resolves between the worker's bursts, instantiates, and
 * queues (id, table index) for jit_js_take_ready. */
EM_JS(void, jit_js_compile_async,
      (const uint8_t *bytes, size_t length, uint32_t id, void *interpret, void *read, void *store, void *write,
       void *simd), {
  const start = Number(bytes);
  const copy = HEAPU8.slice(start, start + Number(length));
  const ready = (globalThis.volandJitReady = globalThis.volandJitReady || []);
  WebAssembly.compile(copy).then(
      (module) => {
        const instance = new WebAssembly.Instance(module, {
          env: {
            memory: wasmMemory,
            table: wasmTable,
            interpret: wasmTable.get(interpret),
            read: wasmTable.get(read),
            store: wasmTable.get(store),
            write: wasmTable.get(write),
            simd: wasmTable.get(simd),
          },
        });
        /* addFunction returns a BigInt in wasm64 builds; the queue feeds a u32 array. */
        ready.push(id, Number(addFunction(instance.exports.b, 'ip')));
        /* Worker-global counters for browser checks (e2e / perf.mjs). */
        globalThis.volandJitAsyncInstalled = (globalThis.volandJitAsyncInstalled || 0) + 1;
      },
      (error) => {
        console.error('[jit] module rejected:', error);
        globalThis.volandJitAsyncFailed = (globalThis.volandJitAsyncFailed || 0) + 1;
        ready.push(id, 0);
      });
})

EM_JS(uint32_t, jit_js_take_ready, (uint32_t *out, uint32_t max_pairs), {
  const ready = globalThis.volandJitReady;
  if (!ready || ready.length === 0) return 0;
  const count = Math.min(max_pairs, ready.length / 2);
  const base = Number(out) / 4;
  for (let i = 0; i < 2 * count; i++) HEAPU32[base + i] = Number(ready[i]);
  ready.splice(0, 2 * count);
  return count;
})

/* In a browser (not Node, whose CLI loop never yields to the event loop),
 * and only if asked for: measured at Silksong's title (perf.mjs, similar
 * load) asynchronous compilation lost to synchronous - 14.9 vs 18.0 fps,
 * 4.7M vs 5.7M ticks/s, a slower warm-up - so it is opt-in
 * (globalThis.volandJitAsync = true in the CPU worker) for experiments. */
EM_JS(int, jit_js_event_loop_turns, (void), {
  const browser = typeof process === 'undefined' || !process.versions || !process.versions.node;
  return browser && globalThis.volandJitAsync === true ? 1 : 0;
})

static uint64_t install(const uint8_t *bytes, uint32_t length) {
  return (uint64_t)jit_js_install(bytes, length, (void *)jit_helper_interpret, (void *)jit_helper_read,
                                  (void *)jit_helper_store, (void *)jit_helper_write, (void *)jit_helper_simd);
}
static void uninstall(uint64_t function) { jit_js_remove((int64_t)function); }
static uint64_t memory_pages(void) { return (uint64_t)emscripten_get_heap_size() / WASM_PAGE_BYTES; }
static bool can_install(void) { return true; }
static void install_async(const uint8_t *bytes, uint32_t length, uint32_t id) {
  jit_js_compile_async(bytes, length, id, (void *)jit_helper_interpret, (void *)jit_helper_read,
                       (void *)jit_helper_store, (void *)jit_helper_write, (void *)jit_helper_simd);
}
static uint32_t take_ready(uint32_t *pairs, uint32_t max_pairs) { return jit_js_take_ready(pairs, max_pairs); }
/* Only the thread that yields between bursts (the CPU worker's own) can
 * see a promise resolve; parallel cores compile synchronously. */
/* Safety net: if compilations are requested but none ever completes
 * (the event loop is not turning after all), go synchronous for good. */
#define JIT_ASYNC_GIVE_UP 512u
static bool g_async_disabled;
static bool async_compile_possible(void) {
  static int browser = -1;
  if (browser < 0) browser = jit_js_event_loop_turns();
  if (g_async_disabled) return false;
  if (g_async_completed == 0 && g_async_requested >= JIT_ASYNC_GIVE_UP) {
    g_async_disabled = true;
    log_warn("[jit] asynchronous compilation never completed; compiling synchronously");
    return false;
  }
  return browser && emscripten_is_main_runtime_thread();
}
#else
static uint64_t install(const uint8_t *bytes, uint32_t length) {
  (void)bytes;
  (void)length;
  return 0;
}
static void uninstall(uint64_t function) { (void)function; }
static uint64_t memory_pages(void) { return 0; }
static bool can_install(void) { return false; } /* no wasm engine natively */
static void install_async(const uint8_t *bytes, uint32_t length, uint32_t id) {
  (void)bytes;
  (void)length;
  (void)id;
}
static uint32_t take_ready(uint32_t *pairs, uint32_t max_pairs) {
  (void)pairs;
  (void)max_pairs;
  return 0;
}
static bool async_compile_possible(void) { return false; }
#endif

/* ------------------------------------------------------------------ */
/* Per-host-thread state.                                              */
/* ------------------------------------------------------------------ */

#if (defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)) || defined(_WIN32)
static Jit_Thread *thread_jit(void) { return &g_main_thread; }
static void compiler_lock(void) {}
static void compiler_unlock(void) {}
const Jit_Stats *jit_stats(void) { return &g_main_thread.stats; }
#else
#include <pthread.h>

/* jit_compile_block keeps its working state (contexts, the analysis
 * buffer) in statics: one compilation at a time across host threads. */
static pthread_mutex_t g_compiler = PTHREAD_MUTEX_INITIALIZER;
static void compiler_lock(void) { pthread_mutex_lock(&g_compiler); }
static void compiler_unlock(void) { pthread_mutex_unlock(&g_compiler); }

static _Thread_local Jit_Thread *t_jit;
static bool g_main_claimed;

/* Every live thread's state, for jit_stats() (under g_compiler), and
 * the counts of threads that have exited (core threads end when their
 * number changes; the totals must not go backwards). */
#define JIT_MAX_THREADS 16u
#define JIT_STATS_WORDS (sizeof(Jit_Stats) / sizeof(uint64_t))
static Jit_Thread *g_threads[JIT_MAX_THREADS];
static uint64_t g_retired[JIT_STATS_WORDS];

static void register_thread(Jit_Thread *t, bool add) {
  compiler_lock();
  for (uint32_t i = 0; i < JIT_MAX_THREADS; i++) {
    if (add ? g_threads[i] == NULL : g_threads[i] == t) {
      g_threads[i] = add ? t : NULL;
      break;
    }
  }
  if (!add) {
    uint64_t words[JIT_STATS_WORDS];
    memcpy(words, &t->stats, sizeof(words));
    for (uint32_t w = 0; w < JIT_STATS_WORDS; w++) g_retired[w] += words[w];
  }
  compiler_unlock();
}

const Jit_Stats *jit_stats(void) {
  static Jit_Stats total;
  uint64_t sum[JIT_STATS_WORDS];
  compiler_lock();
  memcpy(sum, g_retired, sizeof(sum));
  for (uint32_t i = 0; i < JIT_MAX_THREADS; i++) {
    if (!g_threads[i]) continue;
    uint64_t words[JIT_STATS_WORDS];
    memcpy(words, &g_threads[i]->stats, sizeof(words));
    for (uint32_t w = 0; w < JIT_STATS_WORDS; w++) sum[w] += words[w];
  }
  compiler_unlock();
  memcpy(&total, sum, sizeof(total));
  total.last_fpcr = g_main_thread.stats.last_fpcr; /* not a count */
  return &total;
}
static pthread_key_t g_jit_key;
static pthread_once_t g_jit_key_once = PTHREAD_ONCE_INIT;

/* A core thread exits: its functions leave its table (the worker may be
 * reused), then its cache goes. */
static void release_thread_jit(void *data) {
  Jit_Thread *t = (Jit_Thread *)data;
  for (uint32_t i = 0; i < JIT_CACHE_ENTRIES; i++) {
    if (!t->cache.entries[i].function) continue;
    uninstall(t->cache.entries[i].function);
    t->stats.evictions++;
  }
  register_thread(t, false);
  t_jit = NULL;
  if (t != &g_main_thread) {
    free(t);
    return;
  }
  memset(t, 0, sizeof(*t)); /* its counts are in g_retired now */
  __atomic_store_n(&g_main_claimed, false, __ATOMIC_RELEASE); /* the next thread takes it */
}

static void make_jit_key(void) { (void)pthread_key_create(&g_jit_key, release_thread_jit); }

/* NULL only if an extra thread cannot get memory for its cache. */
static Jit_Thread *thread_jit(void) {
  if (t_jit) return t_jit;
  (void)pthread_once(&g_jit_key_once, make_jit_key);
  if (!__atomic_exchange_n(&g_main_claimed, true, __ATOMIC_ACQ_REL)) {
    t_jit = &g_main_thread;
    (void)pthread_setspecific(g_jit_key, t_jit);
    register_thread(t_jit, true);
    return t_jit;
  }
  Jit_Thread *t = (Jit_Thread *)aligned_alloc(_Alignof(Jit_Thread), sizeof(Jit_Thread)); /* once per extra host thread */
  if (!t) return NULL;
  memset(t, 0, sizeof(*t));
  (void)pthread_setspecific(g_jit_key, t);
  register_thread(t, true);
  t_jit = t;
  return t_jit;
}
#endif

/* ------------------------------------------------------------------ */
/* The interpreter fallback compiled blocks import.                    */
/* ------------------------------------------------------------------ */

/* Fallback profile: open addressing over masked encodings. */
#define FALLBACK_SLOTS 4096u
#define FALLBACK_OPCODE_MASK 0xFFE0FC00u /* drops Rd, Rn, Rm */
#define FALLBACK_FP_MASK 0xFFFFFC00u     /* SIMD&FP: 20:16 hold opcode bits (FRINT*, FCVT* modes) */
static bool g_fallback_profile;
static uint64_t g_fallback_report_every; /* VOLAND_JIT_FALLBACKS: interpreted block starts per report */
static uint32_t g_fallback_key[FALLBACK_SLOTS];
static uint64_t g_fallback_count[FALLBACK_SLOTS];

static uint32_t g_fast_key[FALLBACK_SLOTS];

void jit_set_fallback_profile(bool enabled) { g_fallback_profile = enabled; }

static uint32_t fallback_key(uint32_t insn) {
  const uint32_t mask = (bits(insn, 27, 25) == 0x7u) ? FALLBACK_FP_MASK : FALLBACK_OPCODE_MASK;
  return (insn & mask) | 1u; /* never 0: 0 = empty */
}

void jit_note_fast_path(uint32_t insn) {
  const uint32_t key = fallback_key(insn);
  for (uint32_t i = 0, slot = (key * 2654435761u) >> 20; i < FALLBACK_SLOTS; i++, slot = (slot + 1u) % FALLBACK_SLOTS) {
    if (g_fast_key[slot] == key) return;
    if (g_fast_key[slot] == 0) {
      g_fast_key[slot] = key;
      return;
    }
  }
}

static bool has_fast_path(uint32_t key) {
  for (uint32_t i = 0, slot = (key * 2654435761u) >> 20; i < FALLBACK_SLOTS; i++, slot = (slot + 1u) % FALLBACK_SLOTS) {
    if (g_fast_key[slot] == key) return true;
    if (g_fast_key[slot] == 0) return false;
  }
  return false;
}

/* A32: drops the condition, Rn, Rd/Vd and Rm/Vm (11:4 keep the shift,
 * the coprocessor and the opcode bits). */
#define A32_FALLBACK_OPCODE_MASK 0x0FF00FF0u

static void profile_fallback_key(uint32_t key);
static void profile_fallback(uint32_t insn) { profile_fallback_key(fallback_key(insn)); }
#define A32_FALLBACK_DIRECT 0x80000000u /* a direct VFP/NEON call, not a helper */
#define A32_FALLBACK_NEON_MASK 0x0FFF0FF0u /* Advanced SIMD: 19:16 hold opcode bits in the two-register forms */
static void profile_fallback_a32(uint32_t insn, uint32_t direct) {
  const uint32_t mask = (insn >> 28) == 0xFu ? A32_FALLBACK_NEON_MASK : A32_FALLBACK_OPCODE_MASK;
  profile_fallback_key((insn & mask) | direct | 1u);
}

static void profile_fallback_key(uint32_t key) {
  for (uint32_t i = 0, slot = (key * 2654435761u) >> 20; i < FALLBACK_SLOTS; i++, slot = (slot + 1u) % FALLBACK_SLOTS) {
    if (g_fallback_key[slot] == key || g_fallback_key[slot] == 0) {
      g_fallback_key[slot] = key;
      g_fallback_count[slot]++;
      return;
    }
  }
}

/* Cold profile: the block starts the interpreter ran, and whether a
 * compiled block existed but did not fit the remaining budget. */
#define COLD_SLOTS 8192u
static uint64_t g_cold_pc[COLD_SLOTS], g_cold_count[COLD_SLOTS], g_cold_budget[COLD_SLOTS];

#define FALLBACK_REPORT_TOP 24u
static void profile_cold(uint64_t pc, bool over_budget) {
  const uint64_t key = pc | 1u; /* never 0 */
  for (uint32_t i = 0, slot = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 51); i < COLD_SLOTS;
       i++, slot = (slot + 1u) % COLD_SLOTS) {
    if (g_cold_pc[slot] == key || g_cold_pc[slot] == 0) {
      g_cold_pc[slot] = key;
      g_cold_count[slot]++;
      if (over_budget) g_cold_budget[slot]++;
      break;
    }
  }
  static uint64_t starts;
  if (g_fallback_report_every && __atomic_add_fetch(&starts, 1u, __ATOMIC_RELAXED) % g_fallback_report_every == 0) {
    jit_print_fallback_profile(FALLBACK_REPORT_TOP);
  }
}

static void print_cold_profile(uint32_t top) {
  uint64_t total = 0, budget = 0;
  for (uint32_t i = 0; i < COLD_SLOTS; i++) {
    total += g_cold_count[i];
    budget += g_cold_budget[i];
  }
  if (!total) return;
  /* The logger, not stderr: a browser run (VOLAND_JIT_FALLBACKS via ?env=)
   * captures only logged lines from the core's threads. */
  log_warn("[jit]   interpreted block starts: %llu (%llu with a compiled block that did not fit the budget)",
          (unsigned long long)total, (unsigned long long)budget);
  for (uint32_t n = 0; n < top; n++) {
    uint32_t best = COLD_SLOTS;
    for (uint32_t i = 0; i < COLD_SLOTS; i++) {
      if (g_cold_count[i] && (best == COLD_SLOTS || g_cold_count[i] > g_cold_count[best])) best = i;
    }
    if (best == COLD_SLOTS) return;
    log_warn("[jit]   cold block %12llu  %010llx  (%llu over budget)", (unsigned long long)g_cold_count[best],
            (unsigned long long)(g_cold_pc[best] & ~1ull), (unsigned long long)g_cold_budget[best]);
    g_cold_count[best] = 0;
  }
}

/* VOLAND_JIT_FALLBACKS: why scalar single-precision FP data processing
 * (FMUL/FADD/FSQRT/...) reached the helper - the FPCR it ran under,
 * FPSR.IXC, and the class of its inputs and result (the fast arms take
 * normal or zero values only, and FZ or FPCR 0). */
#define FP_WHY_FPCRS 8u
enum { FP_WHY_CALLS, FP_WHY_IXC_CLEAR, FP_WHY_IN_ZERO, FP_WHY_IN_SUBNORMAL, FP_WHY_IN_INF, FP_WHY_IN_NAN,
       FP_WHY_OUT_ZERO, FP_WHY_OUT_SUBNORMAL, FP_WHY_OUT_INF, FP_WHY_OUT_NAN, FP_WHY_KINDS };
static const char *const fp_why_names[FP_WHY_KINDS] = {"calls", "IXC clear", "input zero", "input subnormal",
                                                       "input inf", "input NaN", "result zero", "result subnormal",
                                                       "result inf", "result NaN"};
static uint64_t g_fp_why[FP_WHY_KINDS];
static uint32_t g_fp_why_fpcr[FP_WHY_FPCRS];
static uint64_t g_fp_why_fpcr_count[FP_WHY_FPCRS];
#define FP_SINGLE_DP_MASK 0xFFE00000u /* M=0 S=0, type 00 (single), bit 21 */
#define FP_SINGLE_DP 0x1E200000u
#define FP_TWO_SOURCE_BITS 0x2u /* bits 11:10 of a two-source operation */
#define F32_EXP_SHIFT 23u
#define F32_EXP_MAX 0xFFu
#define F32_FRAC_MASK 0x7FFFFFu

/* FP_WHY_IN_ZERO.. (or ..OUT_..: + 4) for a single's bits; FP_WHY_KINDS if normal. */
static uint32_t fp_why_class(uint32_t value, uint32_t zero_kind) {
  const uint32_t exp = (value >> F32_EXP_SHIFT) & F32_EXP_MAX, frac = value & F32_FRAC_MASK;
  if (exp == 0) return frac ? zero_kind + 1u : zero_kind;
  if (exp == F32_EXP_MAX) return frac ? zero_kind + 3u : zero_kind + 2u;
  return FP_WHY_KINDS;
}

static void fp_why_count(uint32_t kind) {
  if (kind < FP_WHY_KINDS) __atomic_add_fetch(&g_fp_why[kind], 1u, __ATOMIC_RELAXED);
}

static bool fp_why_inputs(const Interp_State *s, uint32_t insn) {
  if ((insn & FP_SINGLE_DP_MASK) != FP_SINGLE_DP) return false;
  fp_why_count(FP_WHY_CALLS);
  if (!(s->fpsr & 0x10u)) fp_why_count(FP_WHY_IXC_CLEAR);
  for (uint32_t k = 0; k < FP_WHY_FPCRS; k++) {
    if (g_fp_why_fpcr_count[k] && g_fp_why_fpcr[k] != s->fpcr) continue;
    g_fp_why_fpcr[k] = s->fpcr; /* racy: diagnostics only */
    __atomic_add_fetch(&g_fp_why_fpcr_count[k], 1u, __ATOMIC_RELAXED);
    break;
  }
  fp_why_count(fp_why_class((uint32_t)s->v[bits(insn, 9, 5)].lo, FP_WHY_IN_ZERO));
  if (bits(insn, 11, 10) == FP_TWO_SOURCE_BITS) fp_why_count(fp_why_class((uint32_t)s->v[bits(insn, 20, 16)].lo, FP_WHY_IN_ZERO));
  return true;
}

static void print_fp_why(void) {
  if (!g_fp_why[FP_WHY_CALLS]) return;
  char line[512];
  int at = snprintf(line, sizeof(line), "[jit]   single-precision FP in the helper:");
  for (uint32_t k = 0; k < FP_WHY_KINDS && at > 0 && at < (int)sizeof(line); k++) {
    at += snprintf(line + at, sizeof(line) - (size_t)at, " %s %llu;", fp_why_names[k], (unsigned long long)g_fp_why[k]);
    g_fp_why[k] = 0;
  }
  for (uint32_t k = 0; k < FP_WHY_FPCRS && at > 0 && at < (int)sizeof(line); k++) {
    if (!g_fp_why_fpcr_count[k]) continue;
    at += snprintf(line + at, sizeof(line) - (size_t)at, " FPCR %x: %llu;", g_fp_why_fpcr[k],
                   (unsigned long long)g_fp_why_fpcr_count[k]);
    g_fp_why_fpcr_count[k] = 0;
  }
  log_warn("%s", line);
}

/* The same for vector single-precision FMLA (by element and three same)
 * and FCMEQ/FCMGE/FCMGT (register): per call, which of the fast arm's
 * guards (jit_compile.c emit_vector_fp VFP_MLA, emit_compare_lanes_ok)
 * some active lane misses. */
enum { MLA_WHY_CALLS, MLA_WHY_FPCR, MLA_WHY_IXC_CLEAR, MLA_WHY_IOC_CLEAR, MLA_WHY_IN_NAN, MLA_WHY_IN_INF, MLA_WHY_IN_SUBNORMAL,
       MLA_WHY_TINY, MLA_WHY_MIDPOINT, MLA_WHY_NOT_FINITE, MLA_WHY_KINDS };
static const char *const mla_why_names[MLA_WHY_KINDS] = {"calls", "FPCR other than FZ/DN", "IXC clear", "IOC clear", "input NaN",
                                                         "input inf", "input subnormal", "result tiny",
                                                         "f32 midpoint", "result not finite"};
enum { WHY_FMLA, WHY_FCMP, WHY_OPS };
static uint64_t g_mla_why[WHY_OPS][MLA_WHY_KINDS];
#define FCMP_VECTOR_MASK 0x9F60E400u /* Q, U, E (bit 23) and opcode bits 13:11 free: single, three same 11xxx */
#define FCMP_VECTOR 0x0E20E400u
#define FMLA_ELEMENT_MASK 0xBFC0F400u /* Q free; U=0, single, opcode 0001 */
#define FMLA_ELEMENT 0x0F801000u
#define FMLA_VECTOR_MASK 0xBFE0FC00u /* Q free; U=0, single, FMLA */
#define FMLA_VECTOR 0x0E20CC00u
#define FPCR_FZ_DN 0x3000000u
#define F64_BELOW_F32_MASK ((1ull << 29) - 1u) /* f64 fraction bits below an f32's */
#define F64_F32_MIDPOINT (1ull << 28)
#define F32_MIN_NORMAL 0x1p-126
#define LANE_BITS 32u

static uint32_t v_lane(const Interp_State *s, uint32_t reg, uint32_t lane) {
  const uint64_t half = lane < 2u ? s->v[reg].lo : s->v[reg].hi;
  return (uint32_t)(half >> (LANE_BITS * (lane & 1u)));
}

static void mla_why_input(uint32_t value, bool seen[MLA_WHY_KINDS]) {
  const uint32_t kind = fp_why_class(value, FP_WHY_IN_ZERO);
  if (kind == FP_WHY_IN_NAN) seen[MLA_WHY_IN_NAN] = true;
  else if (kind == FP_WHY_IN_INF) seen[MLA_WHY_IN_INF] = true;
  else if (kind == FP_WHY_IN_SUBNORMAL) seen[MLA_WHY_IN_SUBNORMAL] = true;
}

static void mla_why(const Interp_State *s, uint32_t insn) {
  const bool element = (insn & FMLA_ELEMENT_MASK) == FMLA_ELEMENT;
  const bool compare = (insn & FCMP_VECTOR_MASK) == FCMP_VECTOR && (bits(insn, 13, 11) == 4u || bits(insn, 13, 11) == 5u);
  if (!element && !compare && (insn & FMLA_VECTOR_MASK) != FMLA_VECTOR) return;
  bool seen[MLA_WHY_KINDS] = {false};
  seen[MLA_WHY_IOC_CLEAR] = !(s->fpsr & 0x1u);
  seen[MLA_WHY_CALLS] = true;
  seen[MLA_WHY_FPCR] = (s->fpcr & ~FPCR_FZ_DN) != 0;
  seen[MLA_WHY_IXC_CLEAR] = !(s->fpsr & 0x10u);
  const uint32_t n = bits(insn, 9, 5), m = bits(insn, 20, 16), d = bits(insn, 4, 0);
  const uint32_t index = (bit(insn, 11) << 1) | bit(insn, 21), lanes = bit(insn, 30) ? 4u : 2u;
  for (uint32_t i = 0; i < lanes; i++) {
    const uint32_t a = v_lane(s, n, i), b = v_lane(s, m, element ? index : i), c = v_lane(s, d, i);
    mla_why_input(a, seen);
    mla_why_input(b, seen);
    if (compare) continue; /* no addend, no rounding */
    mla_why_input(c, seen);
    float fa, fb, fc;
    memcpy(&fa, &a, sizeof(fa));
    memcpy(&fb, &b, sizeof(fb));
    memcpy(&fc, &c, sizeof(fc));
    const double r = (double)fc + (double)fa * (double)fb;
    uint64_t rb;
    memcpy(&rb, &r, sizeof(rb));
    if ((rb & F64_BELOW_F32_MASK) == F64_F32_MIDPOINT) seen[MLA_WHY_MIDPOINT] = true;
    if (r != 0 && (r < 0 ? -r : r) <= F32_MIN_NORMAL) seen[MLA_WHY_TINY] = true;
    const float rf = (float)r;
    if (!(rf - rf == 0.0f)) seen[MLA_WHY_NOT_FINITE] = true;
  }
  for (uint32_t k = 0; k < MLA_WHY_KINDS; k++) {
    if (seen[k]) __atomic_add_fetch(&g_mla_why[compare ? WHY_FCMP : WHY_FMLA][k], 1u, __ATOMIC_RELAXED);
  }
}

static void print_mla_why(void) {
  static const char *const ops[WHY_OPS] = {"FMLA", "FCMEQ/GE/GT"};
  for (uint32_t o = 0; o < WHY_OPS; o++) {
    if (!g_mla_why[o][MLA_WHY_CALLS]) continue;
    char line[512];
    int at = snprintf(line, sizeof(line), "[jit]   vector single %s in the helper:", ops[o]);
    for (uint32_t k = 0; k < MLA_WHY_KINDS && at > 0 && at < (int)sizeof(line); k++) {
      at += snprintf(line + at, sizeof(line) - (size_t)at, " %s %llu;", mla_why_names[k],
                     (unsigned long long)g_mla_why[o][k]);
      g_mla_why[o][k] = 0;
    }
    log_warn("%s", line);
  }
}

void jit_print_fallback_profile(uint32_t top) {
  print_cold_profile(top / 2u);
  print_fp_why();
  print_mla_why();
  uint64_t total = 0;
  for (uint32_t i = 0; i < FALLBACK_SLOTS; i++) total += g_fallback_count[i];
  log_warn("[jit]   fallbacks: %llu in all since the last report", (unsigned long long)total);
  for (uint32_t n = 0; n < top; n++) {
    uint32_t best = FALLBACK_SLOTS;
    for (uint32_t i = 0; i < FALLBACK_SLOTS; i++) {
      if (g_fallback_count[i] && (best == FALLBACK_SLOTS || g_fallback_count[i] > g_fallback_count[best])) best = i;
    }
    if (best == FALLBACK_SLOTS) break;
    log_warn("[jit]   fallback %12llu  %08x%s", (unsigned long long)g_fallback_count[best], g_fallback_key[best] & ~1u,
            has_fast_path(g_fallback_key[best]) ? "  (fast path's exact arm)" : "");
    g_fallback_count[best] = 0;
  }
  /* A fresh table per report: keys kept with zero counts filled it over a
   * long run, and keys seen later were then dropped uncounted. */
  memset(g_fallback_key, 0, sizeof(g_fallback_key));
  memset(g_fallback_count, 0, sizeof(g_fallback_count));
}

/* The calling host thread's counters (a dummy if it has no JIT state). */
static Jit_Stats *thread_stats(void) {
  static _Thread_local Jit_Stats spare;
  Jit_Thread *t = thread_jit();
  return t ? &t->stats : &spare;
}

static void count_helper(uint32_t insn) {
  Jit_Stats *const st = thread_stats();
  if (g_fallback_profile) profile_fallback(insn);
  switch (bits(insn, 28, 25)) {
  case 0x7: case 0xF: st->helper_simd_fp++; break;
  case 0x4: case 0x6: case 0xC: case 0xE:
    if (bit(insn, 26)) st->helper_memory_simd++;
    else if (bits(insn, 29, 28) == 0) st->helper_memory_exclusive++;
    else st->helper_memory++;
    break;
  case 0xA: case 0xB: st->helper_system++; break;
  default: st->helper_other++; break;
  }
}

uint32_t jit_helper_interpret(Jit_State *state, uint32_t insn) {
  if (state->isa == JIT_ISA_A32) {
    thread_stats()->helper_other++;
    if (g_fallback_profile) profile_fallback_a32(insn, 0);
    return a32_jit_interpret((A32_State *)state, insn);
  }
  count_helper(insn);
  Interp_State *s = &state->interp;
  const uint64_t pc = s->regs.pc;
  interp_pc_log_check(s);
  CPU_ExitReason exit_reason = CPU_EXIT_CYCLES_ELAPSED;
  if (!interp_retire(s, interp_execute(s, insn), pc, insn, &exit_reason)) {
    state->exit_reason = exit_reason;
    return JIT_BLOCK_STOP;
  }
  if (interp_is_cache_maintenance(insn)) {
    interp_predecode_flush();
    return JIT_HELPER_LEAVE;
  }
  return JIT_BLOCK_CONTINUE;
}

uint32_t jit_helper_read(Jit_State *state, uint64_t address, uint32_t size) {
  return interp_read(&state->interp, address, state->scratch, size) ? 1u : 0u;
}

uint32_t jit_helper_simd(Jit_State *state, uint32_t insn) {
  Jit_Stats *const st = thread_stats();
  if (state->isa == JIT_ISA_A32) {
    st->direct_simd++;
    if (state->interp.fpcr != 0) st->simd_fpcr_nonzero++;
    st->last_fpcr = state->interp.fpcr;
    if (g_fallback_profile) profile_fallback_a32(insn, A32_FALLBACK_DIRECT);
    return a32_execute((A32_State *)state, insn) == INTERP_CONTINUE ? 0u : 1u;
  }
  const bool why = g_fallback_profile && fp_why_inputs(&state->interp, insn);
  if (g_fallback_profile) {
    profile_fallback(insn);
    mla_why(&state->interp, insn);
  }
  if (state->interp.fpcr != 0) st->simd_fpcr_nonzero++;
  else if (!(state->interp.fpsr & 0x10u)) st->simd_ixc_clear++;
  st->last_fpcr = state->interp.fpcr;
  st->direct_simd++;
  const uint32_t stop = interp_execute(&state->interp, insn) == INTERP_CONTINUE ? 0u : 1u;
  if (why) fp_why_count(fp_why_class((uint32_t)state->interp.v[bits(insn, 4, 0)].lo, FP_WHY_OUT_ZERO));
  return stop;
}

uint32_t jit_helper_write(Jit_State *state, uint64_t address, uint32_t size) {
  return interp_write(&state->interp, address, state->scratch, size) ? 1u : 0u;
}

#define STORE_SHAPE_SIZE_MASK 0xFFu
#define STORE_SHAPE_PAIR 0x100u
#define BITS_PER_BYTE 8u

uint32_t jit_helper_store(Jit_State *state, uint64_t address, uint32_t shape, uint64_t first, uint64_t second) {
  const uint32_t size = shape & STORE_SHAPE_SIZE_MASK;
  uint8_t data[2u * sizeof(uint64_t)];
  for (uint32_t i = 0; i < size; i++) {
    data[i] = (uint8_t)(first >> (BITS_PER_BYTE * i));
    data[size + i] = (uint8_t)(second >> (BITS_PER_BYTE * i));
  }
  const uint32_t total = (shape & STORE_SHAPE_PAIR) ? 2u * size : size;
  return interp_write(&state->interp, address, data, total) ? 1u : 0u;
}

/* ------------------------------------------------------------------ */
/* Compilation.                                                        */
/* ------------------------------------------------------------------ */

/* Asynchronous compilations in flight (CPU worker thread only). */
#define JIT_PENDING_SLOTS 1024u
typedef struct Jit_Pending {
  uint32_t id; /* 0 = free */
  uint64_t pc;
  Jit_Compiled compiled;
  uint64_t hash;
  bool multicore;
} Jit_Pending;
static Jit_Pending g_pending[JIT_PENDING_SLOTS];
static uint32_t g_next_pending_id = 1;

/* The slot compiled code reads follows its entry: after every change of
 * the entry's pc, generation, function or length. */
static Jit_Slot *slot_of(Jit_Thread *t, const Jit_Entry *e) { return &t->cache.slots[e - t->cache.entries]; }
static bool referenced(Jit_Thread *t, const Jit_Entry *e) { return slot_of(t, e)->target & JIT_SLOT_REFERENCED; }
static void set_referenced(Jit_Thread *t, const Jit_Entry *e, bool on) {
  Jit_Slot *slot = slot_of(t, e);
  if (slot->target) slot->target = on ? slot->target | JIT_SLOT_REFERENCED : slot->target & ~JIT_SLOT_REFERENCED;
}
static void publish(Jit_Thread *t, const Jit_Entry *e) {
  const bool enterable = e->function != 0 && e->function < JIT_SLOT_FUNCTION_LIMIT;
  Jit_Slot *slot = slot_of(t, e);
  slot->pc = e->pc;
  slot->generation = (uint32_t)e->generation;
  slot->target = enterable ? (uint32_t)e->function << JIT_SLOT_FUNCTION_SHIFT | JIT_SLOT_REFERENCED | e->length : 0u;
}

/* Removes regions not entered since the hand last passed until the live
 * count is back under the cap (the cache's own sets only evict on a
 * conflict, so nothing else bounds it). */
static void trim_live(Jit_Thread *t) {
  if (t->live <= g_max_live) return;
  const uint32_t target = g_max_live - g_max_live / 8u;
  for (uint32_t scanned = 0; t->live > target && scanned < 2u * JIT_CACHE_ENTRIES; scanned++) {
    Jit_Entry *e = &t->cache.entries[t->sweep++ % JIT_CACHE_ENTRIES];
    if (!e->function || e->pending) continue;
    if (referenced(t, e)) {
      set_referenced(t, e, false);
      continue;
    }
    uninstall(e->function);
    e->function = 0;
    e->pc = 0;
    publish(t, e);
    t->live--;
    t->stats.evictions++;
    t->stats.trimmed++;
  }
}

/* Guest processes ended so far. Only the thread that installed a function
 * can take it out of its table, so each does when it sees the count move. */
static uint32_t g_process;

void jit_process_ended(void) {
  jit_compile_process_ended();
  __atomic_add_fetch(&g_process, 1u, __ATOMIC_RELEASE);
}

/* The regions of an ended process would only go when a new one's took their
 * places: gigabytes, after a large game. */
static void drop_ended_process(Jit_Thread *t) {
  const uint32_t process = __atomic_load_n(&g_process, __ATOMIC_ACQUIRE);
  if (t->process == process) return;
  t->process = process;
  for (uint32_t i = 0; i < JIT_CACHE_ENTRIES; i++) {
    Jit_Entry *e = &t->cache.entries[i];
    if (!e->function && !e->pending) continue;
    if (e->function) {
      uninstall(e->function);
      t->stats.evictions++;
    }
    e->function = 0;
    e->pending = 0; /* finish_pending finds no entry for it, and removes what arrives */
    e->pc = 0;
    publish(t, e);
  }
  memset(t->hits, 0, sizeof(t->hits));
  t->live = 0;
}

/* Diagnostics: entry PCs compiled so far, any thread (lossy: a slot holds
 * the last PC hashed to it; racy reads and writes only miscount). */
#define JIT_SEEN_PCS (1u << 16)
static uint64_t g_seen_pcs[JIT_SEEN_PCS];

/* Diagnostics: blocks after the first of compiled regions, by exact PC
 * (lossy like g_seen_pcs). A region compiled for one of them is
 * "inside others" in the report. Compiling those after 1/16 of the
 * threshold cut interpreted runs 7-10% but not frame time (Nine Sols
 * 52.0 vs 51.7 fps, 2026-11-08), so the threshold stays the same. */
static uint64_t g_inner_pcs[JIT_SEEN_PCS];

static uint64_t *seen_slot(uint64_t *table, uint64_t pc) {
  return &table[(uint32_t)((pc >> 2) * 0x9E3779B97F4A7C15ull >> 48) & (JIT_SEEN_PCS - 1u)];
}

static void note_region_blocks(Jit_Thread *t, uint64_t pc, const Jit_Compiled *compiled) {
  if (__atomic_load_n(seen_slot(g_inner_pcs, pc), __ATOMIC_RELAXED) == pc) t->stats.inner_entries++;
  for (uint32_t b = 1; b < compiled->blocks && b < JIT_REGION_BLOCK_PCS; b++)
    __atomic_store_n(seen_slot(g_inner_pcs, compiled->block_pc[b]), compiled->block_pc[b], __ATOMIC_RELAXED);
}

static void note_compiled_pc(Jit_Thread *t, uint64_t pc) {
  uint64_t *slot = seen_slot(g_seen_pcs, pc);
  if (__atomic_load_n(slot, __ATOMIC_RELAXED) == pc) t->stats.recompiles++;
  else __atomic_store_n(slot, pc, __ATOMIC_RELAXED);
}

static void install_entry(Jit_Thread *t, Jit_Entry *e, uint64_t pc, uint64_t generation, uint64_t function,
                          const Jit_Compiled *compiled, uint64_t hash, bool multicore) {
  if (e->function) {
    uninstall(e->function);
    t->stats.evictions++;
  } else {
    t->live++;
  }
  e->pc = pc;
  e->generation = generation;
  e->function = function;
  e->length = compiled->instructions;
  e->range_count = compiled->range_count;
  memcpy(e->ranges, compiled->ranges, sizeof(e->ranges));
  e->entries = 0;
  e->multicore = multicore;
  e->code_hash = hash;
  e->pending = 0;
  publish(t, e); /* as referenced: the trim below must not take it straight back */
  t->stats.blocks_compiled++;
  note_compiled_pc(t, pc);
  hot_note(pc);
  note_region_blocks(t, pc, compiled);
  t->stats.region_blocks += compiled->blocks;
  t->stats.switch_regions += compiled->switch_targets != 0;
  t->stats.switch_targets += compiled->switch_targets;
  t->stats.module_bytes += compiled->module_bytes;
  trim_live(t);
}

/* Installs asynchronous compilations that have finished, if the code they
 * were compiled from is still what is mapped (and nothing replaced them). */
#define JIT_READY_BATCH 64u
static void finish_pending(Jit_Thread *t, const Interp_State *s, uint64_t generation) {
  uint32_t pairs[2u * JIT_READY_BATCH];
  for (;;) {
    const uint32_t count = take_ready(pairs, JIT_READY_BATCH);
    for (uint32_t i = 0; i < count; i++) {
      const uint32_t id = pairs[2u * i];
      const uint64_t function = pairs[2u * i + 1u];
      g_async_completed++;
      Jit_Pending *p = &g_pending[id % JIT_PENDING_SLOTS];
      if (!function) {
        t->stats.compile_failures++;
        if (p->id == id) p->id = 0;
        continue;
      }
      Jit_Entry *e = NULL;
      if (p->id == id) {
        Jit_Entry *set = &t->cache.entries[jit_cache_set(p->pc) * JIT_CACHE_WAYS];
        for (uint32_t w = 0; w < JIT_CACHE_WAYS; w++) {
          if (set[w].pending == id) e = &set[w];
        }
      }
      uint64_t hash;
      if (!e || e->pc != p->pc || e->pending != id || p->multicore != cpu_multicore() ||
          !ranges_hash(s, p->compiled.ranges, p->compiled.range_count, &hash) || hash != p->hash) {
        uninstall(function); /* superseded or stale */
        if (e && e->pending == id) e->pending = 0;
      } else {
        install_entry(t, e, p->pc, generation, function, &p->compiled, p->hash, p->multicore);
      }
      if (p->id == id) p->id = 0;
    }
    if (count < JIT_READY_BATCH) return;
  }
}

/* The way of pc's set to put a new region for pc in: pc's own entry if it
 * has one, else an empty way not awaiting a compile, else - second chance
 * - the first way not entered since the hand last passed, clearing the
 * marks it passes (all marked: the hand's way). */
static Jit_Entry *victim(Jit_Thread *t, uint64_t pc) {
  Jit_Entry *set = &t->cache.entries[jit_cache_set(pc) * JIT_CACHE_WAYS];
  for (uint32_t w = 0; w < JIT_CACHE_WAYS; w++) {
    if (set[w].pc == pc && (set[w].function || set[w].pending)) return &set[w];
  }
  for (uint32_t w = 0; w < JIT_CACHE_WAYS; w++) {
    if (!set[w].function && !set[w].pending) return &set[w];
  }
  const uint32_t hand = (uint32_t)(t->hand++ % JIT_CACHE_WAYS);
  for (uint32_t i = 0; i < JIT_CACHE_WAYS; i++) {
    Jit_Entry *e = &set[(hand + i) % JIT_CACHE_WAYS];
    if (!referenced(t, e) && !e->pending) return e;
    set_referenced(t, e, false);
  }
  return &set[hand];
}

/* Compiles the block at `pc` into its cache slot (evicting whatever is
 * there). */
static void compile(Jit_Thread *t, const Interp_State *s, uint64_t pc, uint64_t generation) {
  if (!block_code(s, pc)) return;
  const bool async = async_compile_possible();
  Jit_Entry *slot = victim(t, pc);
  if (async && slot->pc == pc && slot->pending) return; /* already on its way */
  const Jit_Code_Source source = {source_page_code, source_peek64, source_entry_reg, (void *)(uintptr_t)s, s->fpcr};
  Jit_Link link;
  /* The shared code generation, not this thread's view of it: another
   * core's mapping change must stop chaining here at once (vmm.h). */
  link.generation_address = (uint64_t)(uintptr_t)&g_vmm_generation;
  link.map_generation_address = (uint64_t)(uintptr_t)&g_vmm_map_generation;
  for (uint32_t i = 0; i < 2u; i++) link.flat_address[i] = (uint64_t)(uintptr_t)vmm_flat_table(i != 0);
  link.count_entries = g_hot_profile;
  link.span_calls = g_span_calls;
  link.aarch32 = ((const Jit_State *)s)->isa == JIT_ISA_A32;
  Jit_Compiled compiled;
  const uint64_t lock_start = jit_now_ns();
  compiler_lock();
  const uint64_t codegen_start = jit_now_ns();
  t->stats.compile_lock_ns += codegen_start - lock_start;
  const bool built = jit_compile_block(pc, &source, memory_pages(), &link, t->module, JIT_MODULE_BYTES, &compiled);
  compiler_unlock();
  t->stats.codegen_ns += jit_now_ns() - codegen_start;
  if (!built) {
    t->stats.compile_failures++;
    return;
  }
  if (g_dump_directory) {
    dump_module(pc, t->module, compiled.module_bytes);
    for (uint32_t i = 0; i < compiled.range_count; i++) {
      dump_code(pc, compiled.ranges[i].start, block_code(s, compiled.ranges[i].start), compiled.ranges[i].words);
    }
  }
  uint64_t hash;
  if (!ranges_hash(s, compiled.ranges, compiled.range_count, &hash)) {
    t->stats.compile_failures++;
    return;
  }
  if (async) {
    uint32_t id = g_next_pending_id++;
    if (id == 0) id = g_next_pending_id++; /* 0 means "none" */
    Jit_Pending *p = &g_pending[id % JIT_PENDING_SLOTS];
    p->id = id; /* a slot still in flight is simply abandoned */
    p->pc = pc;
    p->compiled = compiled;
    p->hash = hash;
    p->multicore = cpu_multicore();
    /* The slot now waits for this pc (whatever compiled code was there stays usable until replaced). */
    if (slot->pc != pc) {
      if (slot->function) {
        uninstall(slot->function);
        t->stats.evictions++;
        t->live--;
      }
      slot->function = 0;
      slot->pc = pc;
      publish(t, slot);
    }
    slot->pending = id;
    t->stats.async_compiles++;
    g_async_requested++;
    install_async(t->module, compiled.module_bytes, id);
    return;
  }
  const uint64_t install_start = jit_now_ns();
  const uint64_t function = install(t->module, compiled.module_bytes);
  t->stats.sync_installs++;
  t->stats.sync_install_ns += jit_now_ns() - install_start;
  if (!function) {
    t->stats.compile_failures++;
    return;
  }
  install_entry(t, slot, pc, generation, function, &compiled, hash, cpu_multicore());
}

/* The compiled block for `pc`, valid in `generation`, or NULL. A block
 * from an older generation is revalidated here. */
static Jit_Entry *find(Jit_Thread *t, const Interp_State *s, uint64_t pc, uint64_t generation) {
  Jit_Entry *set = &t->cache.entries[jit_cache_set(pc) * JIT_CACHE_WAYS], *e = NULL;
  for (uint32_t w = 0; w < JIT_CACHE_WAYS; w++) {
    if (set[w].pc == pc && set[w].function) e = &set[w];
  }
  if (!e) return NULL;
  set_referenced(t, e, true);
  if (g_hot_profile) e->entries++;
  if (e->generation == generation) return e;
  if (e->multicore != cpu_multicore()) goto stale; /* exclusives/fences were compiled for the other mode */
  uint64_t hash;
  if (ranges_hash(s, e->ranges, e->range_count, &hash) && hash == e->code_hash) {
    e->generation = generation;
    publish(t, e);
    t->stats.revalidations++;
    return e;
  }
stale:
  t->stats.stale++;
  uninstall(e->function);
  t->live--;
  e->function = 0;
  e->pc = 0;
  publish(t, e);
  return NULL;
}

/* ------------------------------------------------------------------ */
/* Backend vtable.                                                     */
/* ------------------------------------------------------------------ */

static bool g_interpret_only;
void jit_set_interpret_only(bool enabled) { g_interpret_only = enabled; }

/* VOLAND_INTERPRET_AFTER_MS=N (diagnostics; ?env= in the browser): N ms
 * after the first run, the interpreter only - as voland-cli's "interpret"
 * drive command, for a browser scene reached with the JIT. */
#define NS_PER_MS 1000000ull
static uint64_t g_interpret_after_ns, g_interpret_deadline_ns;
static void check_interpret_after(void) {
  const uint64_t now = jit_now_ns();
  if (!g_interpret_deadline_ns) {
    g_interpret_deadline_ns = now + g_interpret_after_ns;
    return;
  }
  if (now < g_interpret_deadline_ns || g_interpret_only) return;
  g_interpret_only = true;
  log_warn("[jit] VOLAND_INTERPRET_AFTER_MS: the interpreter only from here");
}

static CPU_ExitReason jit_run(CPU_State *state, uint64_t cycle_budget) {
  Jit_State *j = (Jit_State *)state;
  Interp_State *s = &j->interp;
  if (j->tlb_stale) { /* JIT_TLB_VERIFY=1: what the last run's cache hits got wrong */
    log_warn("[jit] TLB verify: %llu stale hits, the last at 0x%llx (pc 0x%llx)", (unsigned long long)j->tlb_stale,
             (unsigned long long)j->tlb_stale_gva, (unsigned long long)j->tlb_stale_pc);
    j->tlb_stale = 0;
  }
  SWITCH_ASSERT_ALWAYS(s->l1 != NULL, "jit run() without a vmm");
  if (g_interpret_after_ns) check_interpret_after();
  if (g_interpret_only) /* diagnostics: the reference for a scene reached with the JIT */
    return j->isa == JIT_ISA_A32 ? CPU_BACKEND_A32.run(state, cycle_budget) : CPU_BACKEND_INTERPRETER.run(state, cycle_budget);
  /* Multicore (docs/PARALLEL.md): each host thread compiles into and runs
   * from its own cache (Jit_Thread), and code compiled while
   * cpu_multicore() is set makes store-exclusives a compare-and-swap and
   * barriers fences (jit_compile.c, c_exclusive / c_system). */
  Jit_Thread *const t = thread_jit();
  if (!t || !interp_predecode_enabled() || !can_install()) {
    return j->isa == JIT_ISA_A32 ? CPU_BACKEND_A32.run(state, cycle_budget) : CPU_BACKEND_INTERPRETER.run(state, cycle_budget);
  }
  drop_ended_process(t);
  if (async_compile_possible()) finish_pending(t, s, interp_code_generation());
  interp_start_run(s);
  s->exclusive_valid = false; /* a potential context switch (§7) */
  __atomic_store_n(&s->stop_requested, 0u, __ATOMIC_RELAXED);
  __atomic_store_n(&j->cycle_budget, cycle_budget, __ATOMIC_RELAXED);
  j->thread_cache = (uint64_t)(uintptr_t)&t->cache; /* the guest thread may have moved cores */
  uint32_t grace = 0;
  CPU_ExitReason exit_reason = CPU_EXIT_CYCLES_ELAPSED;
  for (;;) {
    /* Preempted (request_stop): the budget ends here. */
    if (__atomic_load_n(&s->stop_requested, __ATOMIC_RELAXED)) cycle_budget = s->cycles_consumed;
    const uint64_t generation = interp_code_generation();
    if (generation != t->generation) {
      t->generation = generation;
      t->stats.generations++;
    }
    const uint64_t pc = s->regs.pc;
    const Jit_Entry *e = find(t, s, pc, generation);
    if (e) {
      if (s->cycles_consumed + e->length <= cycle_budget) {
        t->stats.block_entries++;
        if (g_hot_profile) j->region_entries++;
        note_block(t, pc | JIT_RECENT_COMPILED);
        const Jit_Block_Fn fn = (Jit_Block_Fn)(uintptr_t)e->function;
        if (fn(j) == JIT_BLOCK_STOP) {
          if (j->exit_reason == CPU_EXIT_FAULT || j->exit_reason == CPU_EXIT_BREAKPOINT) report_stop(t, s, j->exit_reason);
          return j->exit_reason;
        }
        continue;
      }
    } else {
      const uint32_t slot = (uint32_t)(jit_cache_index(pc) & (JIT_HIT_COUNTERS - 1u));
      const bool multicore = cpu_multicore();
      uint16_t *hits = multicore ? &g_shared_hits[slot] : &t->hits[slot];
      const uint32_t count = multicore ? (uint32_t)__atomic_add_fetch(hits, 1u, __ATOMIC_RELAXED) : ++*hits;
      if ((count >= g_hot_threshold ||
           (multicore && __atomic_load_n(&g_compiled_somewhere[slot], __ATOMIC_RELAXED) == pc) || hot_take(pc)) &&
          !jit_skipped(pc)) {
        if (multicore) __atomic_store_n(hits, 0, __ATOMIC_RELAXED);
        else *hits = 0;
        compile(t, s, pc, generation);
        if (find(t, s, pc, generation)) {
          __atomic_store_n(&g_compiled_somewhere[slot], pc, __ATOMIC_RELAXED);
          continue;
        }
      }
    }
    t->stats.interpreted_blocks++;
    if (g_fallback_profile) profile_cold(pc, e != NULL);
    note_block(t, pc);
    const bool more = j->isa == JIT_ISA_A32 ? a32_run_block((A32_State *)j, cycle_budget, &grace, &exit_reason)
                                            : interp_predecode_run_block(s, cycle_budget, &grace, &exit_reason);
    if (!more) {
      if (exit_reason == CPU_EXIT_FAULT || exit_reason == CPU_EXIT_BREAKPOINT) report_stop(t, s, exit_reason);
      return exit_reason;
    }
  }
}

/* Compiled code chains regions while they fit j->cycle_budget (read from
 * the state at every chain): zero ends the chain at the next region; the
 * dispatcher then sees the flag. */
static void jit_request_stop(CPU_State *state) {
  Jit_State *j = (Jit_State *)state;
  __atomic_store_n(&j->interp.stop_requested, 1u, __ATOMIC_RELAXED);
  __atomic_store_n(&j->cycle_budget, 0u, __ATOMIC_RELAXED);
}

/* The host is asked once; the environment every time, as below. */
static void apply_fused_madd(void) {
#ifdef __EMSCRIPTEN__
  static int host = -1, last = -1;
  if (host < 0) host = jit_js_fuses();
  const int fuses = host != 0 && !getenv("JIT_NO_FUSED");
  jit_set_fused_madd(fuses != 0);
  if (fuses != last) log_info("[jit] fused multiply-adds: %s", fuses ? "the host's" : "in doubles, or softfloat");
  last = fuses;
#endif
}

/* The diagnostics and tuning the environment sets (?env= in the browser,
 * which arrives after the emulator's first CPU state is made): read at
 * every guest thread's creation, A64 or A32. */
static void read_jit_environment(void) {
  /* VOLAND_JIT_THRESHOLD=N (diagnostics; ?env= in the browser): the hot
   * threshold, as voland-cli's --jit-threshold. */
  const char *skip = getenv("VOLAND_JIT_SKIP");
  if (skip) read_skip_ranges(skip);
  const char *after = getenv("VOLAND_INTERPRET_AFTER_MS");
  if (after) g_interpret_after_ns = strtoull(after, NULL, 0) * NS_PER_MS;
  const char *threshold = getenv("VOLAND_JIT_THRESHOLD");
  if (threshold) jit_set_hot_threshold((uint32_t)strtoul(threshold, NULL, 0));
  /* VOLAND_JIT_MAX_LIVE=N (diagnostics): installed regions per host
   * thread, as voland-cli's --jit-max-live. */
  const char *max_live = getenv("VOLAND_JIT_MAX_LIVE");
  if (max_live) jit_set_max_live_regions((uint32_t)strtoul(max_live, NULL, 0));
  /* VOLAND_JIT_FALLBACKS=N (diagnostics; the browser's stand-in for
   * voland-cli's --jit-fallbacks): profile the interpreter's work and print
   * (then reset) the profile every N interpreted block starts. */
  const char *fallbacks = getenv("VOLAND_JIT_FALLBACKS");
  if (fallbacks && strtoull(fallbacks, NULL, 0)) {
    g_fallback_report_every = strtoull(fallbacks, NULL, 0);
    jit_set_fallback_profile(true);
  }
  /* VOLAND_JIT_ENTRIES=1 (diagnostics): count region entries and
   * translation-cache misses per guest thread (the [threads] dump). */
  if (getenv("VOLAND_JIT_ENTRIES")) jit_set_hot_profile(true);
  /* JIT_SWITCH=0 or 1: looping switches as regions of their own. */
  const char *switches = getenv("JIT_SWITCH");
  if (switches) jit_set_switch_regions(strcmp(switches, "0") != 0);
  apply_fused_madd();
}

static CPU_State *jit_create(VMM_Context *vmm, void *userdata) {
  read_jit_environment();
  Jit_State *j = (Jit_State *)calloc(1, sizeof(Jit_State));
  if (!j) return NULL;
  j->interp.vmm = vmm;
  j->interp.l1 = vmm ? vmm_page_table_l1(vmm) : NULL;
  j->interp.userdata = userdata;
  return (CPU_State *)j;
}

static void jit_destroy(CPU_State *state) { free(state); }
static CPU_ExitReason jit_step(CPU_State *state) { return CPU_BACKEND_INTERPRETER.step(state); }
static uint64_t jit_get_fault_address(CPU_State *state) { return CPU_BACKEND_INTERPRETER.get_fault_address(state); }
static uint64_t jit_get_cycles_consumed(CPU_State *state) { return CPU_BACKEND_INTERPRETER.get_cycles_consumed(state); }
static uint64_t jit_get_reg(CPU_State *state, uint8_t index) { return CPU_BACKEND_INTERPRETER.get_reg(state, index); }
static void jit_set_reg(CPU_State *state, uint8_t index, uint64_t value) {
  CPU_BACKEND_INTERPRETER.set_reg(state, index, value);
}
static uint64_t jit_get_pc(CPU_State *state) { return CPU_BACKEND_INTERPRETER.get_pc(state); }
static void jit_set_pc(CPU_State *state, uint64_t value) { CPU_BACKEND_INTERPRETER.set_pc(state, value); }
static uint64_t jit_get_sp(CPU_State *state) { return CPU_BACKEND_INTERPRETER.get_sp(state); }
static void jit_set_sp(CPU_State *state, uint64_t value) { CPU_BACKEND_INTERPRETER.set_sp(state, value); }
static uint32_t jit_get_pstate(CPU_State *state) { return CPU_BACKEND_INTERPRETER.get_pstate(state); }
static void jit_set_pstate(CPU_State *state, uint32_t value) { CPU_BACKEND_INTERPRETER.set_pstate(state, value); }
static CPU_Register_File *jit_get_register_file(CPU_State *state) {
  return CPU_BACKEND_INTERPRETER.get_register_file(state);
}
static uint64_t jit_get_sys_reg(CPU_State *state, uint32_t reg) { return CPU_BACKEND_INTERPRETER.get_sys_reg(state, reg); }
static void jit_set_sys_reg(CPU_State *state, uint32_t reg, uint64_t value) {
  CPU_BACKEND_INTERPRETER.set_sys_reg(state, reg, value);
}
static CPU_Vector_Register jit_get_vector_reg(CPU_State *state, uint8_t index) {
  return CPU_BACKEND_INTERPRETER.get_vector_reg(state, index);
}
static void jit_set_vector_reg(CPU_State *state, uint8_t index, CPU_Vector_Register value) {
  CPU_BACKEND_INTERPRETER.set_vector_reg(state, index, value);
}
static void jit_invalidate_cache(CPU_State *state, uint64_t address, uint64_t size) {
  CPU_BACKEND_INTERPRETER.invalidate_cache(state, address, size);
}
static void jit_clear_cache(CPU_State *state) { CPU_BACKEND_INTERPRETER.clear_cache(state); }
static void jit_set_svc_handler(CPU_State *state, CPU_SVC_Handler h) { CPU_BACKEND_INTERPRETER.set_svc_handler(state, h); }
static void jit_set_undefined_handler(CPU_State *state, CPU_Undefined_Handler h) {
  CPU_BACKEND_INTERPRETER.set_undefined_handler(state, h);
}
static void jit_set_breakpoint_handler(CPU_State *state, CPU_Breakpoint_Handler h) {
  CPU_BACKEND_INTERPRETER.set_breakpoint_handler(state, h);
}

const CPU_Backend CPU_BACKEND_JIT = {
    .create = jit_create,
    .destroy = jit_destroy,
    .run = jit_run,
    .request_stop = jit_request_stop,
    .step = jit_step,
    .get_fault_address = jit_get_fault_address,
    .get_cycles_consumed = jit_get_cycles_consumed,
    .get_reg = jit_get_reg,
    .set_reg = jit_set_reg,
    .get_pc = jit_get_pc,
    .set_pc = jit_set_pc,
    .get_sp = jit_get_sp,
    .set_sp = jit_set_sp,
    .get_pstate = jit_get_pstate,
    .set_pstate = jit_set_pstate,
    .get_register_file = jit_get_register_file,
    .get_sys_reg = jit_get_sys_reg,
    .set_sys_reg = jit_set_sys_reg,
    .get_vector_reg = jit_get_vector_reg,
    .set_vector_reg = jit_set_vector_reg,
    .invalidate_cache = jit_invalidate_cache,
    .clear_cache = jit_clear_cache,
    .set_svc_handler = jit_set_svc_handler,
    .set_undefined_handler = jit_set_undefined_handler,
    .set_breakpoint_handler = jit_set_breakpoint_handler,
    .name = "jit",
    .version = JIT_VERSION,
    .supports_jit = true,
    .supports_multicore = true, /* per-host-thread code caches (Jit_Thread) */
};

/* ------------------------------------------------------------------ */
/* The A32 JIT: AArch32 titles (cpu/backends/a32) on the same runtime.  */
/* ------------------------------------------------------------------ */

static CPU_State *a32_jit_create(VMM_Context *vmm, void *userdata) {
  read_jit_environment();
  CPU_State *state = CPU_BACKEND_A32.create(vmm, userdata);
  if (state) ((A32_State *)(void *)state)->j.isa = JIT_ISA_A32;
  return state;
}
static CPU_ExitReason a32_jit_step(CPU_State *state) { return CPU_BACKEND_A32.step(state); }
static uint64_t a32_jit_get_sp(CPU_State *state) { return CPU_BACKEND_A32.get_sp(state); }
static void a32_jit_set_sp(CPU_State *state, uint64_t value) { CPU_BACKEND_A32.set_sp(state, value); }
static uint64_t a32_jit_get_reg(CPU_State *state, uint8_t index) { return CPU_BACKEND_A32.get_reg(state, index); }
static void a32_jit_set_reg(CPU_State *state, uint8_t index, uint64_t value) {
  CPU_BACKEND_A32.set_reg(state, index, value);
}
static void a32_jit_set_pc(CPU_State *state, uint64_t value) { CPU_BACKEND_A32.set_pc(state, value); }
static uint64_t a32_jit_get_sys_reg(CPU_State *state, uint32_t reg) { return CPU_BACKEND_A32.get_sys_reg(state, reg); }
static void a32_jit_set_sys_reg(CPU_State *state, uint32_t reg, uint64_t value) {
  CPU_BACKEND_A32.set_sys_reg(state, reg, value);
}

const CPU_Backend CPU_BACKEND_A32_JIT = {
    .create = a32_jit_create,
    .destroy = jit_destroy,
    .run = jit_run,
    .request_stop = jit_request_stop,
    .step = a32_jit_step,
    .get_fault_address = jit_get_fault_address,
    .get_cycles_consumed = jit_get_cycles_consumed,
    .get_reg = a32_jit_get_reg,
    .set_reg = a32_jit_set_reg,
    .get_pc = jit_get_pc,
    .set_pc = a32_jit_set_pc,
    .get_sp = a32_jit_get_sp,
    .set_sp = a32_jit_set_sp,
    .get_pstate = jit_get_pstate,
    .set_pstate = jit_set_pstate,
    .get_register_file = jit_get_register_file,
    .get_sys_reg = a32_jit_get_sys_reg,
    .set_sys_reg = a32_jit_set_sys_reg,
    .get_vector_reg = jit_get_vector_reg,
    .set_vector_reg = jit_set_vector_reg,
    .invalidate_cache = jit_invalidate_cache,
    .clear_cache = jit_clear_cache,
    .set_svc_handler = jit_set_svc_handler,
    .set_undefined_handler = jit_set_undefined_handler,
    .set_breakpoint_handler = jit_set_breakpoint_handler,
    .name = "a32jit",
    .version = JIT_VERSION,
    .supports_jit = true,
    .supports_multicore = true, /* per-host-thread code caches; exclusives as the A32 interpreter's (a CAS) */
    .aarch32 = true,
};

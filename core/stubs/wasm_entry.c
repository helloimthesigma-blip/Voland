#define _POSIX_C_SOURCE 200809L /* setenv under -std=c11 */
/**
 * Thin Emscripten entry point. Exposes the emulator public API as exported
 * C functions so the CPU worker can call into the core over ccall/cwrap.
 * See docs/DESIGN.md section 24 (WASM build flags, EXPORTED_FUNCTIONS).
 *
 * Wrappers are `_ffi` suffixed rather than the bare core function names:
 * `emulator_create`/`emulator_run`/etc. already exist as real functions
 * taking an `Emulator*` the JS side has no way to name, so each wrapper
 * here operates on the single module-global instance instead. `layout_get`
 * needs no wrapper since it already takes no arguments.
 */
#include "common/chunk_lz4.h"
#include "common/layout.h"
#include "common/log.h"
#include "emulator.h"
#include "hle/fs/system_data.h"
#include "gpu/framebuffer.h"
#include "hle/kernel/parallel.h"
#include "hle/loader/byte_source.h"
#if defined(SWITCH_CPU_BACKEND_JIT)
#include "cpu/backends/interpreter/interpreter.h"
#include "cpu/backends/jit/jit.h"
#endif

#include <stddef.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#define EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define EXPORT
#endif

/* Prototypes for -Wmissing-prototypes: these are called from JS, never
 * from another C translation unit, so there is nowhere sensible to put a
 * shared header - but the project's own strict-warnings policy (§3) still
 * requires one. */
EXPORT int emulator_create_ffi(void);
EXPORT void emulator_mods_clear_ffi(void);
EXPORT int emulator_mods_add_ffi(const char *mod_name, const char *path, uint64_t title_id, uint64_t size, uint32_t id);
EXPORT uint32_t emulator_cheat_count_ffi(void);
EXPORT uint64_t emulator_main_build_id_ffi(void);
EXPORT uint64_t emulator_jit_hot_key_ffi(void);
EXPORT uint32_t emulator_jit_hot_export_ffi(uint64_t out, uint32_t capacity);
EXPORT uint32_t emulator_jit_hot_import_ffi(uint64_t offsets, uint32_t count);
EXPORT uint64_t emulator_cheat_name_ffi(uint32_t index);
EXPORT uint32_t emulator_cheat_flags_ffi(uint32_t index);
EXPORT void emulator_cheat_set_enabled_ffi(uint32_t index, int enabled);
EXPORT void emulator_destroy_ffi(void);
EXPORT int emulator_run_ffi(uint64_t cycle_budget);
EXPORT int emulator_step_ffi(void);
EXPORT uint64_t cpu_get_reg_ffi(uint32_t index);
EXPORT void cpu_set_reg_ffi(uint32_t index, uint64_t value);
EXPORT uint64_t cpu_get_pc_ffi(void);
EXPORT int cpu_backend_id_ffi(void);
EXPORT int cpu_backend_version_ffi(void);
EXPORT uint64_t layout_get_ffi(void);
EXPORT int emulator_load_program_ffi(uint64_t file_size, uint64_t aslr_seed);
EXPORT void emulator_unload_program_ffi(void);
EXPORT uint64_t emulator_last_error_message_ffi(void);
EXPORT uint64_t emulator_program_id_ffi(void);
EXPORT uint64_t emulator_title_name_ffi(void);
EXPORT uint64_t emulator_icon_ffi(void);
EXPORT uint32_t emulator_icon_size_ffi(void);
EXPORT int emulator_run_slice_ffi(uint64_t cycle_budget);
EXPORT uint64_t emulator_virtual_ticks_ffi(void);
EXPORT uint32_t emulator_perf_counters_ffi(uint64_t out, uint32_t capacity);
EXPORT uint64_t emulator_crash_pc_ffi(void);
EXPORT uint64_t emulator_wanted_system_data_ffi(void);
EXPORT int emulator_relaunch_wanted_ffi(void);
EXPORT uint64_t emulator_recent_problems_ffi(void);
EXPORT uint64_t emulator_distinct_problems_ffi(void);
EXPORT uint64_t emulator_take_log_events_ffi(void);
EXPORT uint64_t emulator_render_stats_ffi(void);
EXPORT uint64_t emulator_guest_ram_used_ffi(void);
EXPORT void emulator_set_program_path_ffi(uint64_t path);
EXPORT void emulator_setenv_ffi(uint64_t name, uint64_t value);
EXPORT void emulator_set_rtc_ffi(int64_t unix_seconds);
EXPORT void emulator_set_utc_offset_ffi(int32_t seconds_east);
EXPORT void emulator_catch_up_clock_ffi(int64_t unix_seconds, int32_t seconds_east);
EXPORT void emulator_set_console_id_ffi(uint64_t console_id);
EXPORT void emulator_set_frame_skip_ffi(uint32_t frames);
EXPORT void emulator_set_docked_ffi(int docked);
EXPORT void emulator_set_language_ffi(int language);
EXPORT int emulator_amiibo_tap_ffi(uint64_t dump, uint64_t size, uint64_t nickname, uint64_t area);
EXPORT uint32_t emulator_amiibo_area_ffi(uint64_t out);
EXPORT void emulator_amiibo_remove_ffi(void);
EXPORT void emulator_set_gpu_mode_ffi(uint32_t on);
EXPORT void emulator_set_gpu_compression_ffi(uint32_t mask);
EXPORT void emulator_set_cpu_percent_ffi(uint32_t percent);
EXPORT void emulator_set_jit_local_regs_ffi(uint32_t count);
EXPORT uint32_t emulator_set_host_cores_ffi(uint32_t cores);
EXPORT uint32_t emulator_set_gpu_async_ffi(uint32_t on);
EXPORT uint32_t emulator_set_render_workers_ffi(uint32_t count);
EXPORT void emulator_dump_threads_ffi(uint32_t backtrace);
EXPORT void emulator_set_gpu_compute_ffi(uint32_t on);
EXPORT void emulator_gpu_record_ffi(void);
EXPORT void emulator_set_poll_coalescing_ffi(uint32_t on);
EXPORT void emulator_set_free_running_ffi(uint32_t on);
EXPORT void emulator_set_pin_ideal_cores_ffi(uint32_t on);
EXPORT void emulator_set_free_placement_ffi(uint32_t on);
EXPORT void emulator_set_pacing_ffi(uint32_t on);
EXPORT void emulator_pacing_resync_ffi(void);
EXPORT int emulator_run_for_ffi(uint32_t host_ms, uint64_t cycle_budget);
EXPORT void emulator_set_shared_font_ffi(uint64_t bytes, uint32_t size);
EXPORT int emulator_sd_write_file_ffi(uint64_t path, uint64_t bytes, uint64_t size);
EXPORT int emulator_identify_system_data_ffi(uint64_t bytes, uint64_t available, double total, uint64_t out_id);
EXPORT int emulator_sd_clear_ffi(void);
EXPORT double emulator_sd_generation_ffi(void);
EXPORT int emulator_text_request_ffi(uint64_t out, double max);
EXPORT void emulator_text_respond_ffi(uint64_t text, int accepted);
EXPORT int emulator_capture_button_ffi(int paused);
EXPORT void emulator_capture_saved_ffi(void);
EXPORT void emulator_capture_withdraw_ffi(void);
EXPORT int emulator_sd_has_room_ffi(uint64_t path, double size);
EXPORT double emulator_sd_manifest_ffi(uint64_t out, double max);
EXPORT double emulator_sd_read_file_ffi(uint64_t path, uint64_t out, double max);
EXPORT double emulator_save_commits_ffi(void);
EXPORT double emulator_save_committed_manifest_ffi(uint64_t out, double max);
EXPORT int emulator_save_restore_archive_ffi(uint64_t name, uint64_t bytes, double size);
EXPORT double emulator_savestate_identity_ffi(void);
EXPORT double emulator_savestate_begin_save_ffi(void);
EXPORT void emulator_savestate_end_save_ffi(void);
EXPORT double emulator_gpu_writeback_list_ffi(uint64_t out, double max);
EXPORT int emulator_gpu_writeback_ffi(double id, uint64_t pixels, double bytes);
EXPORT double emulator_savestate_begin_restore_ffi(void);
EXPORT int emulator_savestate_finish_restore_ffi(int applied);
EXPORT double emulator_lz4_bound_ffi(double size);
EXPORT double emulator_lz4_compress_ffi(uint64_t src, double size, uint64_t dst, double capacity);
EXPORT int emulator_lz4_decompress_ffi(uint64_t src, double size, uint64_t dst, double expected);

/* The Switch's handheld resolution. */
#define BOOT_FRAME_WIDTH 1280u
#define BOOT_FRAME_HEIGHT 720u

static Emulator g_emulator;
static int g_initialised = 0;

/* Message of the most recent failed emulator_load_program_ffi call. Always
 * a static string (Error.message is never heap allocated, §3), so handing
 * its address to JS is safe for the life of the module. */
static const char *g_last_error_message = NULL;

/* Host read hook for the game file (byte_source.h contract: synchronous,
 * exactly `size` bytes or failure). The CPU worker supplies
 * `volandReadGameFile` through the module factory options; it reads the
 * user's File with FileReaderSync over `blob.slice()` (§15) straight into
 * linear memory at `out`. Returns 1 on a full read, 0 otherwise. Pointers
 * and u64 values may arrive as BigInt under wasm64, so the JS side
 * normalizes both with Number() - offsets into a File and into linear
 * memory are both below 2^53. */
/* Guest svcOutputDebugString text -> the CPU worker (Module.volandGuestOutput),
 * which relays it to the page. Diagnostic text at guest pace, not per-frame
 * data (§6). */
#ifdef __EMSCRIPTEN__
EM_JS(void, voland_host_guest_output, (const char *text, uint64_t length), {
  const sink = Module["volandGuestOutput"];
  if (typeof sink === "function") sink(Number(text), Number(length));
})
#else
static void voland_host_guest_output(const char *text, uint64_t length)
{
  (void)text;
  (void)length;
}
#endif

/* Host hooks reach the CPU worker's JS objects, which only exist on its
 * own thread: with parallel guest threads (docs/PARALLEL.md) an SVC on a
 * core thread runs them on the driver - the CPU worker - instead. */
typedef struct Output_Call {
  const char *text;
  uint64_t length;
} Output_Call;

static void output_on_driver(void *ctx)
{
  const Output_Call *call = (const Output_Call *)ctx;
  voland_host_guest_output(call->text, call->length);
}

static void forward_guest_output(void *userdata, const char *text, size_t length)
{
  (void)userdata;
  Output_Call call = {text, (uint64_t)length};
  parallel_on_driver(output_on_driver, &call);
}

/* The Capture button (§12): the CPU worker takes the photos a title saves
 * to its album. Address 0: the title asks for the picture on screen. */
#ifdef __EMSCRIPTEN__
EM_JS(void, voland_host_album_photo, (const uint8_t *rgba, uint32_t width, uint32_t height), {
  const sink = Module["volandAlbumPhoto"];
  if (typeof sink === "function") sink(Number(rgba), width, height);
})
#else
static void voland_host_album_photo(const uint8_t *rgba, uint32_t width, uint32_t height)
{
  (void)rgba;
  (void)width;
  (void)height;
}
#endif

typedef struct Photo_Call {
  const uint8_t *rgba;
  uint32_t width, height;
} Photo_Call;

static void photo_on_driver(void *arg)
{
  const Photo_Call *call = arg;
  voland_host_album_photo(call->rgba, call->width, call->height);
}

static void forward_album_photo(void *userdata, const uint8_t *rgba, uint32_t width, uint32_t height)
{
  (void)userdata;
  Photo_Call call = {rgba, width, height};
  parallel_on_driver(photo_on_driver, &call);
}

#ifdef __EMSCRIPTEN__
EM_JS(int, voland_host_read_game_file, (uint64_t offset, void *out, uint64_t size), {
  const read = Module["volandReadGameFile"];
  if (typeof read !== "function") return 0;
  return read(Number(offset), Number(out), Number(size)) ? 1 : 0;
})
#else
static int voland_host_read_game_file(uint64_t offset, void *out, uint64_t size)
{
  (void)offset;
  (void)out;
  (void)size;
  return 0; /* the native smoke binary never loads through the FFI */
}
#endif

typedef struct Read_Call {
  uint64_t offset;
  void *out;
  uint64_t size;
  int ok;
} Read_Call;

static void read_on_driver(void *ctx)
{
  Read_Call *call = (Read_Call *)ctx;
  call->ok = voland_host_read_game_file(call->offset, call->out, call->size);
}

static Error host_game_file_read(void *user, uint64_t offset, void *out, uint64_t size)
{
  (void)user;
  Read_Call call = {offset, out, size, 0};
  parallel_on_driver(read_on_driver, &call);
  if (!call.ok)
    return ERR(RESULT_IO_ERROR, "host read of the game file failed");
  return OK;
}

/* Mods (§19): the CPU worker reads mod files from OPFS on demand, by
 * the id it gave each file in emulator_mods_add_ffi. */
#ifdef __EMSCRIPTEN__
EM_JS(int, voland_host_read_mod_file, (uint32_t id, uint64_t offset, void *out, uint64_t size), {
  const read = Module["volandReadModFile"];
  if (typeof read !== "function") return 0;
  return read(id, Number(offset), Number(out), Number(size)) ? 1 : 0;
})
#else
static int voland_host_read_mod_file(uint32_t id, uint64_t offset, void *out, uint64_t size)
{
  (void)id;
  (void)offset;
  (void)out;
  (void)size;
  return 0;
}
#endif

typedef struct Mod_Read_Call {
  uint32_t id;
  uint64_t offset;
  void *out;
  uint64_t size;
  int ok;
} Mod_Read_Call;

static void mod_read_on_driver(void *ctx)
{
  Mod_Read_Call *call = (Mod_Read_Call *)ctx;
  call->ok = voland_host_read_mod_file(call->id, call->offset, call->out, call->size);
}

static Error host_mod_file_read(void *user, uint32_t id, uint64_t offset, void *out, uint64_t size)
{
  (void)user;
  Mod_Read_Call call = {id, offset, out, size, 0};
  parallel_on_driver(mod_read_on_driver, &call);
  if (!call.ok)
    return ERR(RESULT_IO_ERROR, "host read of a mod file failed");
  return OK;
}

EXPORT void emulator_mods_clear_ffi(void)
{
  if (!g_initialised)
    return;
  emulator_mods_clear(&g_emulator);
  emulator_mods_bind(&g_emulator, host_mod_file_read, NULL);
}

/* One file of a mod folder as the user unpacked it (`path` relative to
 * the mod's root); the core maps it to its role (mods_normalize_path).
 * Returns 1 when the file is used, 0 when it is skipped (not a mod file,
 * another title's, or a lower-priority duplicate's path). */
EXPORT int emulator_mods_add_ffi(const char *mod_name, const char *path, uint64_t title_id, uint64_t size, uint32_t id)
{
  if (!g_initialised || !path)
    return 0;
  char normalized[MODS_MAX_PATH_BYTES];
  if (!mods_normalize_path(mod_name, path, title_id, normalized, sizeof(normalized)))
    return 0;
  const uint32_t before = g_emulator.mods.count;
  const Error err = emulator_mods_add(&g_emulator, normalized, size, id);
  return error_is_ok(err) && g_emulator.mods.count > before ? 1 : 0;
}

/* The main NSO's module (build) id, 32 bytes, for matching repository
 * patches (§19); 0 when nothing is loaded. */
EXPORT uint64_t emulator_main_build_id_ffi(void)
{
  if (!g_initialised || !g_emulator.program_loaded)
    return 0;
  for (uint32_t m = 0; m < g_emulator.process.module_count; m++)
    if (strcmp(g_emulator.process.modules[m].name, "main") == 0)
      return (uint64_t)(uintptr_t)g_emulator.process.modules[m].module_id;
  return 0;
}

/* The JIT's cross-session hot list (docs/JIT.md "Hot code across
 * sessions"). Its key names the code it is relative to: an FNV-1a hash of
 * every module's build id in load order, its name and the code size, so a
 * game update or an exefs mod starts a new list. 0 when nothing is loaded. */
#define HOT_KEY_FNV_OFFSET 0xcbf29ce484222325ull
#define HOT_KEY_FNV_PRIME 0x100000001b3ull
static uint64_t hot_key_mix(uint64_t h, const uint8_t *bytes, size_t length)
{
  for (size_t i = 0; i < length; i++)
    h = (h ^ bytes[i]) * HOT_KEY_FNV_PRIME;
  return h;
}

EXPORT uint64_t emulator_jit_hot_key_ffi(void)
{
  if (!g_initialised || !g_emulator.program_loaded)
    return 0;
  uint64_t h = HOT_KEY_FNV_OFFSET;
  for (uint32_t m = 0; m < g_emulator.process.module_count; m++) {
    const Process_Module *module = &g_emulator.process.modules[m];
    h = hot_key_mix(h, (const uint8_t *)module->name, strlen(module->name));
    h = hot_key_mix(h, module->module_id, sizeof(module->module_id));
  }
  const uint64_t size = g_emulator.process.code_bytes_mapped;
  return hot_key_mix(h, (const uint8_t *)&size, sizeof(size));
}

/* Writes up to `capacity` u32 offsets at `out`; returns how many. */
EXPORT uint32_t emulator_jit_hot_export_ffi(uint64_t out, uint32_t capacity)
{
#if defined(SWITCH_CPU_BACKEND_JIT)
  if (!g_initialised || !g_emulator.program_loaded || !out)
    return 0;
  return jit_hot_export((uint32_t *)(uintptr_t)out, capacity);
#else
  (void)out;
  (void)capacity;
  return 0;
#endif
}

/* Marks `count` u32 offsets at `offsets` hot; returns how many were new. */
EXPORT uint32_t emulator_jit_hot_import_ffi(uint64_t offsets, uint32_t count)
{
#if defined(SWITCH_CPU_BACKEND_JIT)
  if (!g_initialised || !g_emulator.program_loaded || !offsets)
    return 0;
  return jit_hot_import((const uint32_t *)(uintptr_t)offsets, count);
#else
  (void)offsets;
  (void)count;
  return 0;
#endif
}

/* The loaded program's cheats, for the toggles in the mods panel. */
EXPORT uint32_t emulator_cheat_count_ffi(void)
{
  return g_initialised ? g_emulator.cheats.count : 0;
}

EXPORT uint64_t emulator_cheat_name_ffi(uint32_t index)
{
  if (!g_initialised || index >= g_emulator.cheats.count)
    return 0;
  return (uint64_t)(uintptr_t)g_emulator.cheats.entries[index].name;
}

/* Bit 0 enabled, bit 1 master (always runs). */
EXPORT uint32_t emulator_cheat_flags_ffi(uint32_t index)
{
  if (!g_initialised || index >= g_emulator.cheats.count)
    return 0;
  const Cheat_Entry *entry = &g_emulator.cheats.entries[index];
  return (entry->enabled ? 1u : 0u) | (entry->master ? 2u : 0u);
}

EXPORT void emulator_cheat_set_enabled_ffi(uint32_t index, int enabled)
{
  if (g_initialised)
    emulator_cheat_set_enabled(&g_emulator, index, enabled != 0);
}

EXPORT int emulator_create_ffi(void)
{
  if (g_initialised)
    return 1;
  const Error err = emulator_create(&g_emulator);
  if (err.code != RESULT_OK)
  {
    log_error("[wasm_entry] emulator_create failed: %s", err.message);
    return 0;
  }
  emulator_set_debug_output(&g_emulator, forward_guest_output, NULL);
  emulator_set_album_output(&g_emulator, forward_album_photo, NULL);
  /* The display shows Voland's test card until a guest presents (§6). */
  framebuffer_reset();
  (void)framebuffer_publish_test_card(BOOT_FRAME_WIDTH, BOOT_FRAME_HEIGHT);
  g_initialised = 1;
  return 1;
}

EXPORT void emulator_destroy_ffi(void)
{
  if (!g_initialised)
    return;
  emulator_destroy(&g_emulator);
  g_initialised = 0;
}

/* Returns CPU_ExitReason as an int; scheduler_tick (§7) replaces this
 * caller once Phase 2 lands. */
EXPORT int emulator_run_ffi(uint64_t cycle_budget)
{
  if (!g_initialised)
    return -1;
  return (int)emulator_run(&g_emulator, cycle_budget);
}

EXPORT int emulator_step_ffi(void)
{
  if (!g_initialised)
    return -1;
  return (int)emulator_step(&g_emulator);
}

EXPORT uint64_t cpu_get_reg_ffi(uint32_t index)
{
  if (!g_initialised)
    return 0;
  return g_emulator.cpu_backend->get_reg(g_emulator.cpu_state, (uint8_t)index);
}

EXPORT void cpu_set_reg_ffi(uint32_t index, uint64_t value)
{
  if (!g_initialised)
    return;
  g_emulator.cpu_backend->set_reg(g_emulator.cpu_state, (uint8_t)index, value);
}

EXPORT uint64_t cpu_get_pc_ffi(void)
{
  if (!g_initialised)
    return 0;
  return g_emulator.cpu_backend->get_pc(g_emulator.cpu_state);
}

/* Numeric backend id rather than marshalling `name`/`version` C strings
 * across the FFI boundary - platform/web/bindings/core.ts keeps the
 * matching display-name table. Sidesteps wasm64 string-pointer
 * marshalling entirely for a value that is fixed at compile time anyway
 * (CPU_BACKEND is a CMake configure-time choice, never a runtime one). */
EXPORT int cpu_backend_id_ffi(void)
{
#if defined(SWITCH_CPU_BACKEND_NOOP)
  return 0; /* CpuBackendId.Noop, bindings/core.ts */
#elif defined(SWITCH_CPU_BACKEND_INTERPRETER)
  return 1; /* CpuBackendId.Interpreter */
#elif defined(SWITCH_CPU_BACKEND_JIT)
  return 3; /* CpuBackendId.Jit */
#else
  return -1;
#endif
}

/* The running backend's version ("major.minor.patch") packed as
 * major << 16 | minor << 8 | patch - a number, like cpu_backend_id_ffi,
 * rather than a C string across the FFI. -1 before init. */
EXPORT int cpu_backend_version_ffi(void)
{
  if (!g_initialised || !g_emulator.cpu_backend || !g_emulator.cpu_backend->version)
    return -1;
  unsigned major = 0, minor = 0, patch = 0;
  if (sscanf(g_emulator.cpu_backend->version, "%u.%u.%u", &major, &minor, &patch) < 1)
    return -1;
  return (int)((major & 0xFFu) << 16 | (minor & 0xFFu) << 8 | (patch & 0xFFu));
}

/* Returns a linear-memory pointer to the live Memory_Layout struct (§4) as
 * a plain integer, cast from the module's own address space. platform/web
 * bindings/layout.ts mirrors the C struct field-for-field and reads it
 * back out of the shared WebAssembly.Memory at this offset. */
EXPORT uint64_t layout_get_ffi(void)
{
  const Memory_Layout *layout = layout_get();
  return (uint64_t)(uintptr_t)layout;
}

/* "Load a game" over the FFI (§12 process bootstrap). The game file
 * itself never crosses into linear memory as a whole: the core reads it
 * piecewise through voland_host_read_game_file (§15). Returns the
 * core's Result code (common/result.h; 0 = RESULT_OK). On failure the
 * message is available from emulator_last_error_message_ffi - in
 * particular RESULT_ENCRYPTED_INPUT, which the web UI turns into the
 * dumping-guide error (§1.6). */
EXPORT int emulator_load_program_ffi(uint64_t file_size, uint64_t aslr_seed)
{
  if (!g_initialised)
  {
    g_last_error_message = "emulator is not initialised";
    return (int)RESULT_INVALID_ARGUMENT;
  }
  const Byte_Source source = {
      .user = NULL,
      .size = file_size,
      .read = host_game_file_read,
  };
  const Error err = emulator_load(&g_emulator, &source, aslr_seed);
  g_last_error_message = err.message;
  if (err.code != RESULT_OK)
    log_warn("[wasm_entry] emulator_load_program failed (%d): %s", (int)err.code,
             err.message ? err.message : "(no message)");
  return (int)err.code;
}

EXPORT void emulator_unload_program_ffi(void)
{
  if (!g_initialised)
    return;
  emulator_unload_program(&g_emulator);
}

/* One scheduler slice (§7); returns Emulator_Status. The CPU worker's
 * loop body. */
EXPORT int emulator_run_slice_ffi(uint64_t cycle_budget)
{
  if (!g_initialised)
    return (int)EMULATOR_NOT_LOADED;
  return (int)emulator_run_slice(&g_emulator, cycle_budget);
}

EXPORT uint64_t emulator_virtual_ticks_ffi(void)
{
  return g_initialised ? g_emulator.scheduler.ticks : 0;
}

/* Perf counters for the browser harness (platform/web/tools/perf.mjs):
 * writes up to `capacity` uint64 values at `out` and returns how many.
 * Order: virtual ticks, SVCs, GPU stream bytes, GPU stream stalls (the
 * producer waited for the GPU worker), host ns spent in those waits,
 * pictures the game presented, host ns guest ioctls waited for the GPU
 * thread's lock (command processing), times the guest waited for the GPU
 * thread to catch up (nvdrv_bound_gpu_latency), then the JIT's regions
 * compiled, evicted, trimmed (live cap), code generations seen, stale
 * regions, and host ns installing modules; host ns the GPU thread spent
 * running calls. */
enum {
  PERF_TICKS, PERF_SVCS, PERF_GPU_BYTES, PERF_GPU_STALLS, PERF_STREAM_WAIT_NS, PERF_FRAMES, PERF_GPU_LOCK_WAIT_NS,
  PERF_GPU_LATENCY_STALLS, PERF_JIT_COMPILED, PERF_JIT_EVICTED, PERF_JIT_TRIMMED, PERF_JIT_GENERATIONS, PERF_JIT_STALE,
  PERF_JIT_INSTALL_NS, PERF_GPU_RUN_NS, PERF_COUNT
};

EXPORT uint32_t emulator_perf_counters_ffi(uint64_t out, uint32_t capacity)
{
  if (!g_initialised || out == 0) return 0;
  uint64_t values[PERF_COUNT] = {
    [PERF_TICKS] = g_emulator.scheduler.ticks,
    [PERF_SVCS] = g_emulator.hle.svc_call_count,
    [PERF_GPU_BYTES] = g_emulator.gpu_stream.bytes,
    [PERF_GPU_STALLS] = g_emulator.gpu_stream.stalls,
    [PERF_STREAM_WAIT_NS] = emulator_stream_wait_ns(),
    [PERF_FRAMES] = g_emulator.vi.frames_presented,
    [PERF_GPU_LOCK_WAIT_NS] = gpu_thread_lock_wait_ns(&g_emulator.gpu_thread),
    [PERF_GPU_LATENCY_STALLS] = g_emulator.nvdrv.stalls_for_latency,
    [PERF_GPU_RUN_NS] = gpu_thread_run_ns(&g_emulator.gpu_thread),
  };
#if defined(SWITCH_CPU_BACKEND_JIT)
  const Jit_Stats *j = jit_stats(); /* the JIT's regions: compiled, dropped (evicted / trimmed / stale), install time */
  values[PERF_JIT_COMPILED] = j->blocks_compiled;
  values[PERF_JIT_EVICTED] = j->evictions;
  values[PERF_JIT_TRIMMED] = j->trimmed;
  values[PERF_JIT_GENERATIONS] = j->generations;
  values[PERF_JIT_STALE] = j->stale;
  values[PERF_JIT_INSTALL_NS] = j->sync_install_ns;
#endif
  const uint32_t count = capacity < PERF_COUNT ? capacity : PERF_COUNT;
  memcpy((void *)(uintptr_t)out, values, count * sizeof(uint64_t));
  return count;
}

EXPORT uint64_t emulator_crash_pc_ffi(void)
{
  return g_initialised ? g_emulator.scheduler.crash_pc : 0;
}

/* The console's archive the title asked for that the user has not added
 * (Fs_State.wanted_data), or 0. */
EXPORT uint64_t emulator_wanted_system_data_ffi(void)
{
  return g_initialised ? g_emulator.fs.wanted_data : 0;
}

/* The title ended and asked to be started again (am_relaunch_wanted). */
EXPORT int emulator_relaunch_wanted_ffi(void)
{
  return g_initialised && am_relaunch_wanted(&g_emulator.am) ? 1 : 0;
}

/* Linear-memory address of a NUL-terminated static string, or 0. */
/* Homebrew's SD-card path (its argv[0]): a NUL-terminated string in
 * linear memory, e.g. "/hbmenu.nro". */
EXPORT void emulator_set_program_path_ffi(uint64_t path)
{
  if (g_initialised && path) emulator_set_program_path(&g_emulator, (const char *)(uintptr_t)path);
}

/* Diagnostics (?env=NAME=VALUE;...): an environment variable the core's
 * debug switches read with getenv (VOLAND_PC_LOG, JIT_NO_TLB, ...), set
 * before the program loads - most are read once, on first use. */
EXPORT void emulator_setenv_ffi(uint64_t name, uint64_t value)
{
  if (!name || !value) return;
  const char *key = (const char *)(uintptr_t)name;
  const int failed = setenv(key, (const char *)(uintptr_t)value, 1);
  const char *now = getenv(key);
  log_info("[env] %s=%s%s", key, now ? now : "(unset)", failed ? " (setenv failed)" : "");
  interp_pc_log_reload();
  /* VOLAND_LOG_LEVEL=trace|debug|info: the log's minimum level, also
   * mid-run (the browser's default drops DEBUG, common/log.c). */
  if (now && !strcmp(key, "VOLAND_LOG_LEVEL")) {
    log_set_minimum_level(!strcmp(now, "trace") ? LOG_LEVEL_TRACE : !strcmp(now, "debug") ? LOG_LEVEL_DEBUG : LOG_LEVEL_INFO);
  }
}

/* Wall-clock time for the next program (time service, §12). */
EXPORT void emulator_set_rtc_ffi(int64_t unix_seconds)
{
  if (g_initialised) emulator_set_rtc(&g_emulator, unix_seconds);
}

/* This tab's name to the others in wireless play (a random u64). */
EXPORT void emulator_set_console_id_ffi(uint64_t console_id)
{
  if (g_initialised) emulator_set_console_id(&g_emulator, console_id);
}

/* The host's time zone for the time service's one location. */
EXPORT void emulator_set_utc_offset_ffi(int32_t seconds_east)
{
  if (g_initialised) emulator_set_utc_offset(&g_emulator, seconds_east);
}

/* After a pause or a loaded save state (emulator_catch_up_clock). */
EXPORT void emulator_catch_up_clock_ffi(int64_t unix_seconds, int32_t seconds_east)
{
  if (g_initialised) emulator_catch_up_clock(&g_emulator, unix_seconds, seconds_east);
}

/* The console's language (a user setting; emulator_set_language). */
EXPORT void emulator_set_language_ffi(int language)
{
  if (g_initialised && language >= 0) emulator_set_language(&g_emulator, (uint32_t)language);
}

/* Docked or handheld (a user setting; emulator_set_docked). */
EXPORT void emulator_set_docked_ffi(int docked)
{
  if (g_initialised) emulator_set_docked(&g_emulator, docked != 0);
}

/* amiibo: a figure's tag dump (bytes the page put at `dump`) goes on
 * the virtual reader, registered under `nickname` (a NUL-terminated UTF-8
 * string the page put there; 0 = "amiibo") with its stored application
 * area (an NFP_AREA_RECORD_BYTES record at `area`; 0 = none); 1 if it
 * holds a UID and a figure id. */
EXPORT int emulator_amiibo_tap_ffi(uint64_t dump, uint64_t size, uint64_t nickname, uint64_t area)
{
  return g_initialised && emulator_amiibo_tap(&g_emulator, (const uint8_t *)(uintptr_t)dump, size,
                                              (const char *)(uintptr_t)nickname,
                                              (const uint8_t *)(uintptr_t)area) ? 1 : 0;
}

/* amiibo: the application area the game last wrote, as a record
 * (NFP_AREA_RECORD_BYTES at `out`) for the page to store; its sequence
 * number, 0 = nothing new to read yet. */
EXPORT uint32_t emulator_amiibo_area_ffi(uint64_t out)
{
  return g_initialised ? emulator_amiibo_area(&g_emulator, (uint8_t *)(uintptr_t)out) : 0;
}

/* amiibo: the figure comes off the reader. */
EXPORT void emulator_amiibo_remove_ffi(void)
{
  if (g_initialised) emulator_amiibo_remove(&g_emulator);
}

/* Frame skip (a user speed setting; emulator_set_frame_skip). */
EXPORT void emulator_set_frame_skip_ffi(uint32_t frames)
{
  if (g_initialised) emulator_set_frame_skip(&g_emulator, frames);
}

/* The renderer's worker threads, caller included (raster3d_set_workers;
 * never more than it has). Returns the count in effect. */
EXPORT uint32_t emulator_set_render_workers_ffi(uint32_t count)
{
  if (!g_initialised) return 0;
  gpu_thread_drain(&g_emulator.gpu_thread);
  gpu_thread_lock(&g_emulator.gpu_thread); /* other cores may queue draws meanwhile */
  if (count && count < g_emulator.renderer.workers.count) raster3d_set_workers(&g_emulator.renderer, count);
  const uint32_t now = g_emulator.renderer.workers.count;
  gpu_thread_unlock(&g_emulator.gpu_thread);
  return now;
}

/* Compute dispatches on the GPU (stream version 6; on by default). */
EXPORT void emulator_set_gpu_compute_ffi(uint32_t on)
{
  if (!g_initialised) return;
  gpu_thread_drain(&g_emulator.gpu_thread);
  g_emulator.renderer.no_gpu_compute = on == 0;
}

/* Diagnostics (tools/perf.mjs gpurecord): the GPU stream replays alone from
 * the next present's GPU_MARK_RECORDING, which the GPU worker records from. */
EXPORT void emulator_gpu_record_ffi(void)
{
  if (g_initialised) raster3d_gpu_record(&g_emulator.renderer);
}

/* Every guest thread's state to the log (diagnostics; emulator_dump_threads). */
EXPORT void emulator_dump_threads_ffi(uint32_t backtrace)
{
  if (g_initialised) emulator_dump_threads(&g_emulator, backtrace != 0);
}

/* Asynchronous GPU (emulator_set_gpu_async): 1 if it is on. */
EXPORT uint32_t emulator_set_gpu_async_ffi(uint32_t on)
{
  return g_initialised && emulator_set_gpu_async(&g_emulator, on != 0) ? 1u : 0u;
}

/* Parallel guest threads (emulator_set_host_cores; 0 = serial). Returns
 * the core count in effect. */
EXPORT uint32_t emulator_set_host_cores_ffi(uint32_t cores)
{
  return g_initialised ? emulator_set_host_cores(&g_emulator, cores) : 0;
}

/* Wall-clock pacing (emulator_set_pacing): on in the web by default. */
EXPORT void emulator_set_pacing_ffi(uint32_t on)
{
  if (g_initialised) emulator_set_pacing(&g_emulator, on != 0);
}

/* Restart the pacing clock (run start, resume: paused time does not count). */
EXPORT void emulator_pacing_resync_ffi(void)
{
  if (g_initialised) emulator_pacing_resync(&g_emulator);
}

/* Free-running mode (emulator_set_free_running; prototype, off by default). */
EXPORT void emulator_set_free_running_ffi(uint32_t on)
{
  if (g_initialised) emulator_set_free_running(&g_emulator, on != 0);
}

/* About `host_ms` of guest execution in one call (emulator_run_for);
 * returns Emulator_Status. The CPU worker's burst in free-running mode. */
EXPORT int emulator_run_for_ffi(uint32_t host_ms, uint64_t cycle_budget)
{
  if (!g_initialised)
    return (int)EMULATOR_NOT_LOADED;
  return (int)emulator_run_for(&g_emulator, host_ms, cycle_budget);
}

/* Pinned cores (emulator_set_pin_ideal_cores; off by default). */
EXPORT void emulator_set_pin_ideal_cores_ffi(uint32_t on)
{
  if (g_initialised) emulator_set_pin_ideal_cores(&g_emulator, on != 0);
}

/* Free placement (emulator_set_free_placement; off by default). */
EXPORT void emulator_set_free_placement_ffi(uint32_t on)
{
  if (g_initialised) emulator_set_free_placement(&g_emulator, on != 0);
}

/* Poll coalescing (emulator_set_poll_coalescing; on by default). */
EXPORT void emulator_set_poll_coalescing_ffi(uint32_t on)
{
  if (g_initialised) emulator_set_poll_coalescing(&g_emulator, on != 0);
}

/* The core's recent warning/error lines (common/log.h), NUL-terminated:
 * the page shows them when a guest stops, e.g. why it called svcBreak. */
/* The compatibility report: every distinct warning/error with its count
 * ("count<TAB>line" lines), as a static NUL-terminated string. */
EXPORT uint64_t emulator_distinct_problems_ffi(void)
{
  static char text[LOG_DISTINCT_PROBLEMS * (LOG_RECENT_LINE_BYTES + 24u) + 64u];
  (void)log_distinct_problems(text, sizeof(text));
  return (uint64_t)(uintptr_t)text;
}

/* Renderer counters for the compatibility report, as u64s: draws, skipped
 * draws, shader faults, unknown shader ops, texture misses, GPU-mode draws,
 * untranslated (not drawn) GPU draws, translated shaders, texture uploads,
 * presents. */
/* Guest RAM the running game has used: the page allocator's high-water
 * mark (pages, once touched, stay committed in linear memory). The web
 * shell remembers it per game to warn before a heavy one loads. */
EXPORT uint64_t emulator_guest_ram_used_ffi(void)
{
  return g_initialised ? g_emulator.pages.used_bytes : 0;
}

#define RENDER_STATS_COUNT 10u
EXPORT uint64_t emulator_render_stats_ffi(void)
{
  static uint64_t stats[RENDER_STATS_COUNT];
  const Raster3d *r = &g_emulator.renderer;
  const uint64_t values[RENDER_STATS_COUNT] = {
    r->stats.draws, r->stats.skipped_draws, r->stats.shader_faults, r->stats.unknown_ops, r->stats.texture_misses,
    r->gpu_stats.draws, r->gpu_stats.untranslated_draws, r->gpu_stats.shaders, r->gpu_stats.texture_uploads,
    r->gpu_stats.presents,
  };
  memcpy(stats, values, sizeof(stats));
  return (uint64_t)(uintptr_t)stats;
}

/* The event feed (common/log.h log_take_events): lines since the last
 * call, as a static NUL-terminated string. The CPU worker polls it and
 * turns the lines into the page's event log. */
EXPORT uint64_t emulator_take_log_events_ffi(void)
{
  static char text[LOG_EVENT_LINES * (LOG_RECENT_LINE_BYTES + 8u) + 64u];
  (void)log_take_events(text, sizeof(text));
  return (uint64_t)(uintptr_t)text;
}

EXPORT uint64_t emulator_recent_problems_ffi(void)
{
  static char text[LOG_RECENT_LINES * (LOG_RECENT_LINE_BYTES + 1u) + 1u];
  (void)log_recent_problems(text, sizeof(text));
  return (uint64_t)(uintptr_t)text;
}

/* GPU mode (emulator_set_gpu_mode): the GPU worker consumes the stream. */
EXPORT void emulator_set_gpu_mode_ffi(uint32_t on)
{
  if (g_initialised) emulator_set_gpu_mode(&g_emulator, on != 0);
}

/* The block-compressed formats the GPU worker's device samples
 * (GPU_COMPRESSION_* bits): such textures upload as they are. */
EXPORT void emulator_set_gpu_compression_ffi(uint32_t mask)
{
  if (g_initialised) raster3d_set_gpu_compression(&g_emulator.renderer, mask);
}

/* The virtual CPU clock, % of the Switch's (emulator_set_cpu_percent). */
EXPORT void emulator_set_cpu_percent_ffi(uint32_t percent)
{
  if (g_initialised) emulator_set_cpu_percent(&g_emulator, percent);
}

/* Guest registers a compiled region keeps in wasm locals (jit_set_local_regs;
 * 0: the default). Set per title on every load, before the guest runs. */
EXPORT void emulator_set_jit_local_regs_ffi(uint32_t count)
{
  jit_set_local_regs(count);
  if (count) log_info("[jit] up to %u guest registers in a region's locals", count);
}

/* pl:u's font (§1.6: a font the platform may ship, never Nintendo's).
 * The bytes stay owned by JS-side malloc and must never be freed. */
EXPORT void emulator_set_shared_font_ffi(uint64_t bytes, uint32_t size)
{
  if (g_initialised) emulator_set_shared_font(&g_emulator, (const uint8_t *)(uintptr_t)bytes, size);
}

/* Adds a file to the emulated SD card (§15); returns a Result code. */
/* The shell's "System files": what a file is (System_Data_Kind), and for a
 * data NCA its data id into *out_id. Only the file's head is here
 * (`available` bytes of a `total`-byte file: a firmware folder is scanned
 * by headers); reads past the head fail. */
typedef struct Head_Source {
  const uint8_t *bytes;
  uint64_t available;
} Head_Source;

static Error head_source_read(void *user, uint64_t offset, void *out, uint64_t size)
{
  const Head_Source *head = (const Head_Source *)user;
  if (offset > head->available || size > head->available - offset)
    return ERR(RESULT_IO_ERROR, "system data: past the file head");
  memcpy(out, head->bytes + offset, size);
  return OK;
}

EXPORT int emulator_identify_system_data_ffi(uint64_t bytes, uint64_t available, double total, uint64_t out_id)
{
  if (!bytes || !out_id) return SYSTEM_DATA_UNKNOWN;
  Head_Source head = {(const uint8_t *)(uintptr_t)bytes, available};
  const Byte_Source source = {&head, (uint64_t)total, head_source_read};
  uint64_t id = 0;
  const System_Data_Kind kind = system_data_identify(&source, &id);
  *(uint64_t *)(uintptr_t)out_id = id;
  return (int)kind;
}

EXPORT int emulator_sd_write_file_ffi(uint64_t path, uint64_t bytes, uint64_t size)
{
  if (!g_initialised || !path) return (int)RESULT_INVALID_ARGUMENT;
  const Error err = emulator_sd_card_write_file(&g_emulator, (const char *)(uintptr_t)path,
                                                (const void *)(uintptr_t)bytes, size);
  g_last_error_message = err.message;
  return (int)err.code;
}

EXPORT int emulator_sd_has_room_ffi(uint64_t path, double size)
{
  return g_initialised && path &&
         emulator_sd_card_has_room(&g_emulator, (const char *)(uintptr_t)path, (uint64_t)size) ? 1 : 0;
}

/* SD change tracking for the host mirror (§15). Doubles: plain JS
 * numbers under MEMORY64 (counts and sizes stay far below 2^53). */
EXPORT double emulator_sd_generation_ffi(void)
{
  return g_initialised ? (double)emulator_sd_card_generation(&g_emulator) : 0.0;
}

EXPORT double emulator_sd_manifest_ffi(uint64_t out, double max)
{
  if (!g_initialised) return 0.0;
  return (double)emulator_sd_card_manifest(&g_emulator, (char *)(uintptr_t)out, (uint64_t)max);
}

EXPORT double emulator_sd_read_file_ffi(uint64_t path, uint64_t out, double max)
{
  if (!g_initialised || !path) return -1.0;
  return (double)emulator_sd_card_read_file(&g_emulator, (const char *)(uintptr_t)path, (void *)(uintptr_t)out,
                                            (uint64_t)max);
}

/* Committed save archives (§15): commit counter, their manifest, and a
 * restore from host storage. */
EXPORT double emulator_save_commits_ffi(void)
{
  return g_initialised ? (double)emulator_save_commits(&g_emulator) : 0.0;
}

EXPORT double emulator_save_committed_manifest_ffi(uint64_t out, double max)
{
  if (!g_initialised) return 0.0;
  return (double)emulator_save_committed_manifest(&g_emulator, (char *)(uintptr_t)out, (uint64_t)max);
}

EXPORT int emulator_save_restore_archive_ffi(uint64_t name, uint64_t bytes, double size)
{
  if (!g_initialised || !name) return (int)RESULT_INVALID_ARGUMENT;
  const Error err = emulator_save_restore_archive(&g_emulator, (const char *)(uintptr_t)name,
                                                  (const void *)(uintptr_t)bytes, (uint64_t)size);
  g_last_error_message = err.message;
  return (int)err.code;
}

/* Save states (emulator.h): the begin calls return the address of the
 * plan (a static Savestate_Plan; the worker reads its ranges and copies
 * them out of / into linear memory), 0 on failure. */
static Savestate_Plan g_savestate_plan;
static Savestate_Plan g_savestate_identity;

/* This build's plan identity (emulator_savestate_identity; valid before a
 * game loads): the host marks stored states another build made in its
 * list (workers/savestate.ts buildMismatch) instead of offering a load
 * that must fail. */
EXPORT double emulator_savestate_identity_ffi(void)
{
  emulator_savestate_identity(&g_emulator, &g_savestate_identity);
  return (double)(uintptr_t)&g_savestate_identity;
}

/* Save-state chunks (common/chunk_lz4.h; workers/savestate.ts). */
EXPORT double emulator_lz4_bound_ffi(double size) { return (double)chunk_lz4_bound((uint32_t)size); }

EXPORT double emulator_lz4_compress_ffi(uint64_t src, double size, uint64_t dst, double capacity)
{
  return (double)chunk_lz4_compress((const void *)(uintptr_t)src, (uint32_t)size, (void *)(uintptr_t)dst,
                                    (uint32_t)capacity);
}

EXPORT int emulator_lz4_decompress_ffi(uint64_t src, double size, uint64_t dst, double expected)
{
  return chunk_lz4_decompress((const void *)(uintptr_t)src, (uint32_t)size, (void *)(uintptr_t)dst,
                              (uint32_t)expected) ? 1 : 0;
}

EXPORT double emulator_savestate_begin_save_ffi(void)
{
  if (!g_initialised) return 0;
  const Error err = emulator_savestate_begin_save(&g_emulator, &g_savestate_plan);
  g_last_error_message = err.message;
  return error_is_ok(err) ? (double)(uintptr_t)&g_savestate_plan : 0;
}

EXPORT void emulator_savestate_end_save_ffi(void)
{
  if (g_initialised) emulator_savestate_end_save(&g_emulator);
}

/* Raster3d_Writeback entries (four u32 each) at `out`. */
EXPORT double emulator_gpu_writeback_list_ffi(uint64_t out, double max)
{
  if (!g_initialised) return 0;
  return (double)emulator_gpu_writeback_list(&g_emulator, (Raster3d_Writeback *)(uintptr_t)out, (uint32_t)max);
}

EXPORT int emulator_gpu_writeback_ffi(double id, uint64_t pixels, double bytes)
{
  if (!g_initialised) return (int)RESULT_INVALID_ARGUMENT;
  const Error err = emulator_gpu_writeback(&g_emulator, (uint32_t)id, (const uint8_t *)(uintptr_t)pixels, (uint64_t)bytes);
  g_last_error_message = err.message;
  return (int)err.code;
}

EXPORT double emulator_savestate_begin_restore_ffi(void)
{
  if (!g_initialised) return 0;
  const Error err = emulator_savestate_begin_restore(&g_emulator, &g_savestate_plan);
  g_last_error_message = err.message;
  return error_is_ok(err) ? (double)(uintptr_t)&g_savestate_plan : 0;
}

EXPORT int emulator_savestate_finish_restore_ffi(int applied)
{
  if (!g_initialised) return (int)RESULT_INVALID_ARGUMENT;
  const Error err = emulator_savestate_finish_restore(&g_emulator, applied != 0);
  g_last_error_message = err.message;
  return (int)err.code;
}

/* Software keyboard: writes the pending request as UTF-8 fields joined by
 * U+001F (header, sub, guide, initial, max length, min length, password)
 * and returns 1, or returns 0 when nothing is pending. */
EXPORT int emulator_text_request_ffi(uint64_t out, double max)
{
  if (!g_initialised) return 0;
  static Am_Text_Request request;
  if (!emulator_text_request(&g_emulator, &request)) return 0;
  if (out && max > 0) {
    snprintf((char *)(uintptr_t)out, (size_t)max, "%s\x1f%s\x1f%s\x1f%s\x1f%u\x1f%u\x1f%u", request.header, request.sub,
             request.guide, request.initial, request.max_length, request.min_length, request.password ? 1u : 0u);
  }
  return 1;
}

EXPORT void emulator_text_respond_ffi(uint64_t text, int accepted)
{
  if (g_initialised) emulator_text_respond(&g_emulator, text ? (const char *)(uintptr_t)text : "", accepted != 0);
}

/* The player pressed the Capture button: an Am_Capture. */
EXPORT int emulator_capture_button_ffi(int paused)
{
  return g_initialised ? (int)emulator_capture_button(&g_emulator, paused != 0) : (int)AM_CAPTURE_SCREEN;
}

/* The page saved the picture on screen. */
EXPORT void emulator_capture_saved_ffi(void)
{
  if (g_initialised) emulator_capture_saved(&g_emulator);
}

/* The title took no photo of its own in time: the page saved the screen. */
EXPORT void emulator_capture_withdraw_ffi(void)
{
  if (g_initialised) emulator_capture_withdraw(&g_emulator);
}

/* Empties the SD card; returns a Result code. */
EXPORT int emulator_sd_clear_ffi(void)
{
  if (!g_initialised) return (int)RESULT_INVALID_ARGUMENT;
  const Error err = emulator_sd_card_clear(&g_emulator);
  g_last_error_message = err.message;
  return (int)err.code;
}

EXPORT uint64_t emulator_last_error_message_ffi(void)
{
  return (uint64_t)(uintptr_t)g_last_error_message;
}

/* The loaded program's id from main.npdm's ACI0, or 0 if nothing is
 * loaded. Shown to the user as the 16-hex-digit title id. */
EXPORT uint64_t emulator_program_id_ffi(void)
{
  if (!g_initialised || !g_emulator.program_loaded)
    return 0;
  return g_emulator.process.npdm.program_id;
}

/* The loaded game's name from its control NCA (a NUL-terminated UTF-8
 * string; empty when the game came without one). */
EXPORT uint64_t emulator_title_name_ffi(void)
{
  if (!g_initialised || !g_emulator.program_loaded || !g_emulator.has_control)
    return 0;
  return (uint64_t)(uintptr_t)g_emulator.title_name;
}

/* The control NCA's icon (a JPEG, emulator_icon_size_ffi bytes); 0: none. */
EXPORT uint64_t emulator_icon_ffi(void)
{
  if (!g_initialised || !g_emulator.program_loaded || !g_emulator.has_control || !g_emulator.control_icon_size)
    return 0;
  return (uint64_t)(uintptr_t)g_emulator.control_icon;
}

EXPORT uint32_t emulator_icon_size_ffi(void)
{
  if (!g_initialised || !g_emulator.program_loaded || !g_emulator.has_control)
    return 0;
  return g_emulator.control_icon_size;
}

#ifndef __EMSCRIPTEN__
int main(void)
{
  log_info("[wasm_entry] native build, running smoke test");
  Emulator emu;
  const Error err = emulator_create(&emu);
  if (err.code != RESULT_OK)
  {
    log_error("emulator_create failed: %s", err.message);
    return 1;
  }
  const CPU_ExitReason reason = emulator_run(&emu, 1000);
  log_info("[wasm_entry] emulator_run exit reason=%d", (int)reason);
  emulator_destroy(&emu);
  return 0;
}
#endif

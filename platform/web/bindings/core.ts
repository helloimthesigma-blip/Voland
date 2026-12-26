/**
 * Typed surface of the WASM core's exported functions. The actual module
 * is produced by `emcmake cmake ... && cmake --build build`, which emits
 * `switch_core.js` + `switch_core.wasm` (see CMakeLists.txt EXPORTED_
 * FUNCTIONS, mirrored 1:1 below). Every export is `_ffi` suffixed because
 * the real core functions take an `Emulator*` the JS side has no way to
 * name; each wrapper operates on the module-global instance instead.
 *
 * wasm64 (`-m64`, §24) means every pointer-or-uint64-typed export
 * exchanges `bigint`, never `number`, at the WASM boundary - i64 crosses
 * the JS boundary as BigInt, which is mandatory under wasm64.
 */

export interface SwitchCoreExports {
  readonly _emulator_create_ffi:  () => number;
  readonly _emulator_destroy_ffi: () => void;
  readonly _emulator_run_ffi:     (cycleBudget: bigint) => number; /* CPU_ExitReason */
  readonly _emulator_step_ffi:    () => number;                    /* CPU_ExitReason */

  readonly _layout_get_ffi:      () => bigint; /* Memory_Layout* in linear memory */
  readonly _cpu_backend_id_ffi:  () => number; /* CpuBackendId */
  readonly _cpu_backend_version_ffi: () => number; /* major << 16 | minor << 8 | patch, -1 unknown */

  readonly _cpu_get_reg_ffi: (index: number) => bigint;
  readonly _cpu_set_reg_ffi: (index: number, value: bigint) => void;
  readonly _cpu_get_pc_ffi:  () => bigint;

  /* Game load (core/stubs/wasm_entry.c). The file is never copied in
   * whole: the core pulls bytes through the `volandReadGameFile` hook the
   * worker passes to the module factory (§15). Returns a Result code
   * (bindings/load.ts CoreResult). */
  readonly _emulator_load_program_ffi:        (fileSize: bigint, aslrSeed: bigint) => number;
  readonly _emulator_unload_program_ffi:      () => void;
  readonly _emulator_last_error_message_ffi:  () => bigint; /* const char* or 0 */
  readonly _emulator_program_id_ffi:          () => bigint;
  /* From the game's control NCA, if one came with it: the name (char*,
   * 0: none) and the icon (a JPEG; 0 / size 0: none). */
  readonly _emulator_title_name_ffi:          () => bigint;
  readonly _emulator_icon_ffi:                () => bigint;
  readonly _emulator_icon_size_ffi:           () => number;

  /* Execution (§7): one scheduler slice; returns EmulatorStatus. */
  readonly _emulator_run_slice_ffi:     (cycleBudget: bigint) => number;
  readonly _emulator_virtual_ticks_ffi: () => bigint;
  readonly _emulator_crash_pc_ffi:      () => bigint;
  readonly _emulator_wanted_system_data_ffi: () => bigint;
  readonly _emulator_relaunch_wanted_ffi: () => number; /* the title ended asking to be started again */
  /* Perf counters (wasm_entry.c): writes up to `capacity` uint64s at
   * `out` (ticks, SVCs, GPU stream bytes, GPU stream stalls, stream wait ns); returns the count. */
  readonly _emulator_perf_counters_ffi: (out: bigint, capacity: number) => number;

  /* Homebrew and system setup (v3.41). Strings and bytes live in memory
   * from `_malloc`; the shared font's allocation is never freed. */
  readonly _emulator_set_program_path_ffi: (path: bigint) => void;
  readonly _emulator_setenv_ffi: (name: bigint, value: bigint) => void;
  readonly _emulator_set_rtc_ffi:          (unixSeconds: bigint) => void;
  readonly _emulator_set_utc_offset_ffi:   (secondsEast: number) => void;
  /* The loaded game's clock moves on to the host's, after a pause or a loaded save state. */
  readonly _emulator_catch_up_clock_ffi:   (unixSeconds: bigint, secondsEast: number) => void;
  readonly _emulator_set_console_id_ffi:   (consoleId: bigint) => void;
  readonly _emulator_set_frame_skip_ffi:   (frames: number) => void;
  readonly _emulator_set_docked_ffi:       (docked: number) => void;
  readonly _emulator_set_language_ffi:     (language: number) => void;
  /* amiibo (nfp.h): a tag dump at `dump` goes on the virtual reader, registered under the NUL-terminated
   * UTF-8 `nickname` (0: "amiibo"), with its stored area record (0: none); 1: it holds a figure id.
   * remove takes it off. */
  readonly _emulator_amiibo_tap_ffi:       (dump: bigint, size: bigint, nickname: bigint, area: bigint) => number;
  /* The area record the game last wrote into `out` (0x100 bytes): its sequence number, 0 = nothing new. */
  readonly _emulator_amiibo_area_ffi:      (out: bigint) => number;
  readonly _emulator_amiibo_remove_ffi:    () => void;
  readonly _emulator_recent_problems_ffi: () => bigint;
  /* Compatibility report: distinct problems text, renderer counters (u64[10]). */
  readonly _emulator_distinct_problems_ffi: () => bigint;
  readonly _emulator_render_stats_ffi: () => bigint;
  /** Guest RAM the game has used (the page allocator's high-water mark). */
  readonly _emulator_guest_ram_used_ffi: () => bigint;
  readonly _emulator_set_gpu_mode_ffi:     (on: number) => void;
  /** GPU_COMPRESSION_* bits: block-compressed textures the GPU samples upload as they are. */
  readonly _emulator_set_gpu_compression_ffi: (mask: number) => void;
  /** The virtual CPU clock, % of the Switch's 1.02 GHz (100-800). */
  readonly _emulator_set_cpu_percent_ffi: (percent: number) => void;
  /** Guest registers a JIT region keeps in wasm locals (0: the default). */
  readonly _emulator_set_jit_local_regs_ffi: (count: number) => void;
  readonly _emulator_set_host_cores_ffi:   (cores: number) => number; /* cores in effect */
  readonly _emulator_set_gpu_async_ffi:    (on: number) => number;    /* 1: asynchronous GPU on */
  readonly _emulator_set_render_workers_ffi: (count: number) => number; /* workers in effect */
  readonly _emulator_dump_threads_ffi:     (backtrace: number) => void;
  readonly _emulator_set_gpu_compute_ffi:  (on: number) => void;
  readonly _emulator_gpu_record_ffi:  () => void;
  readonly _emulator_set_poll_coalescing_ffi: (on: number) => void;
  readonly _emulator_set_pin_ideal_cores_ffi: (on: number) => void;
  readonly _emulator_set_free_placement_ffi: (on: number) => void;
  /* Mods (§19, wasm_entry.c): files are listed before a load and read
   * back through the `volandReadModFile` hook. add returns 1 if used. */
  readonly _emulator_mods_clear_ffi: () => void;
  /* The event feed (common/log.h log_take_events): lines since the last call. */
  readonly _emulator_take_log_events_ffi: () => bigint;
  readonly _emulator_mods_add_ffi: (modName: bigint, path: bigint, titleId: bigint, size: bigint, id: number) => number;
  readonly _emulator_cheat_count_ffi: () => number;
  readonly _emulator_main_build_id_ffi: () => bigint; /* 32 bytes, or 0 */
  /* The JIT's cross-session hot list (workers/jit-hot-store.ts): the code key (0 = none), u32 offsets out / in. */
  readonly _emulator_jit_hot_key_ffi: () => bigint;
  readonly _emulator_jit_hot_export_ffi: (out: bigint, capacity: number) => number;
  readonly _emulator_jit_hot_import_ffi: (offsets: bigint, count: number) => number;
  readonly _emulator_cheat_name_ffi: (index: number) => bigint; /* const char* or 0 */
  readonly _emulator_cheat_flags_ffi: (index: number) => number; /* bit 0 enabled, bit 1 master */
  readonly _emulator_cheat_set_enabled_ffi: (index: number, enabled: number) => void;
  readonly _emulator_set_free_running_ffi: (on: number) => void;
  readonly _emulator_set_pacing_ffi:       (on: number) => void;
  readonly _emulator_pacing_resync_ffi:    () => void;
  readonly _emulator_run_for_ffi:          (hostMs: number, cycleBudget: bigint) => number; /* Emulator_Status */
  readonly _emulator_set_shared_font_ffi:  (bytes: bigint, size: number) => void;
  readonly _emulator_sd_write_file_ffi:    (path: bigint, bytes: bigint, size: bigint) => number; /* Result */
  /** System_Data_Kind of the bytes (0 unknown, 1 data NCA, 2 RomFS, 3 encrypted NCA); a data NCA's id to out_id (u64). */
  readonly _emulator_identify_system_data_ffi: (bytes: bigint, available: bigint, total: number, outId: bigint) => number;
  readonly _emulator_sd_clear_ffi:         () => number; /* Result */
  /* 1: a file of `size` bytes there leaves game saves their room. */
  readonly _emulator_sd_has_room_ffi:      (path: bigint, size: number) => number;
  /* Guest-write mirroring (v3.50): the filesystem change counter, the SD
   * manifest ("version size path\n" lines; returns the bytes needed) and
   * a file read (returns the file's size, or -1). */
  readonly _emulator_sd_generation_ffi: () => number;
  readonly _emulator_sd_manifest_ffi:   (out: bigint, max: number) => number;
  readonly _emulator_sd_read_file_ffi:  (path: bigint, out: bigint, max: number) => number;
  /* Committed save archives (§15; core/hle/fs/save_archive.h). */
  readonly _emulator_save_commits_ffi: () => number;
  readonly _emulator_save_committed_manifest_ffi: (out: bigint, max: number) => number;
  readonly _emulator_save_restore_archive_ffi: (name: bigint, bytes: bigint, size: number) => number;
  /* Save states (core/emulator.h; workers/savestate.ts): the plan's address or 0. */
  /* This build's plan identity (version, emulator bytes; no ranges): its address. */
  readonly _emulator_savestate_identity_ffi: () => number;
  readonly _emulator_savestate_begin_save_ffi: () => number;
  readonly _emulator_savestate_end_save_ffi: () => void;
  /** Raster3d_Writeback entries (id, width, height, bytes per pixel: u32 each) at `out`; returns the count. */
  readonly _emulator_gpu_writeback_list_ffi: (out: bigint, max: number) => number;
  readonly _emulator_gpu_writeback_ffi: (id: number, pixels: bigint, bytes: number) => number;
  readonly _emulator_savestate_begin_restore_ffi: () => number;
  readonly _emulator_savestate_finish_restore_ffi: (applied: number) => number;
  /* LZ4 for stored chunks (core/common/chunk_lz4.h): compress returns the
   * size written, 0 to store the chunk raw; decompress returns 1 if the
   * chunk decoded to exactly `expected` bytes. */
  readonly _emulator_lz4_bound_ffi: (size: number) => number;
  readonly _emulator_lz4_compress_ffi: (src: bigint, size: number, dst: bigint, capacity: number) => number;
  readonly _emulator_lz4_decompress_ffi: (src: bigint, size: number, dst: bigint, expected: number) => number;
  /* Software keyboard (v3.54): writes the pending request's fields joined
   * by U+001F and returns 1 (0 = none); respond with UTF-8 text. */
  readonly _emulator_text_request_ffi: (out: bigint, max: number) => number;
  readonly _emulator_text_respond_ffi: (text: bigint, accepted: number) => void;
  /** The Capture button was pressed (`paused`: the title cannot act on it now): 0 the page saves the screen, 1 the
   * title saves its own photo, 2 the title allows no pictures now. */
  readonly _emulator_capture_button_ffi: (paused: number) => number;
  /** The page saved the picture on screen. */
  readonly _emulator_capture_saved_ffi: () => void;
  /** The page took the picture itself: a press the title has not read yet is taken back. */
  readonly _emulator_capture_withdraw_ffi: () => void;
  /* Emscripten's own wrappers: under MEMORY64 they exchange pointers
   * as JS numbers (unlike the uint64_t parameters above). */
  readonly _malloc: (size: number) => number;
  readonly _free:   (pointer: number) => void;
}

/* Guest svcOutputDebugString hook: text at `address` in linear memory. */
export type GuestOutputHook = (address: number, length: number) => void;

/* A photo the title saves to its album: packed RGBA8 at `address`, valid
 * during the call only (0: the title asks for the picture on screen). */
export type AlbumPhotoHook = (address: number, width: number, height: number) => void;

/**
 * Synchronous read hook the core calls while loading (byte_source.h
 * contract): copy exactly `size` bytes of the game file at `offset` into
 * linear memory at `destination`, returning false on any failure.
 */
export type GameFileReadHook = (offset: number, destination: number, size: number) => boolean;
/** Reads `size` bytes at `offset` of mod file `id` into core memory. */
export type ModFileReadHook = (id: number, offset: number, destination: number, size: number) => boolean;

/* Mirrors the #if ladder in core/stubs/wasm_entry.c's cpu_backend_id_ffi -
 * CPU_BACKEND is a CMake configure-time choice, never a runtime one, so
 * this sidesteps marshalling the backend's `name`/`version` C strings
 * across the wasm64 FFI boundary for a value fixed at build time. */
export const enum CpuBackendId {
  Noop = 0,
  Interpreter = 1,
  Ballistic = 2,
  Jit = 3,
}

export const CPU_BACKEND_DISPLAY_NAMES: Readonly<Record<number, string>> = {
  [CpuBackendId.Noop]:        "noop",
  [CpuBackendId.Interpreter]: "interpreter",
  [CpuBackendId.Ballistic]:   "ballistic",
  [CpuBackendId.Jit]:         "jit",
};

/* CPU_ExitReason, mirrors core/cpu/cpu.h. */
export const enum CpuExitReason {
  CyclesElapsed = 0,
  Svc           = 1,
  Halt          = 2,
  Breakpoint    = 3,
  Fault         = 4,
}

/* ARM64 general-purpose register indices. Mirrors core/cpu/cpu.h.
 * Index 31 does not exist at this interface - there is no XZR/SP constant
 * here; SP has its own accessor and XZR is not architectural state. */
export const CPU_REG_X0  = 0;
export const CPU_REG_X29 = 29;
export const CPU_REG_X30 = 30;

/* cpu_backend_version_ffi's packed number as "major.minor.patch". */
export function backendVersionString(packed: number): string {
  if (packed < 0) return "unknown";
  return `${(packed >> 16) & 0xff}.${(packed >> 8) & 0xff}.${packed & 0xff}`;
}

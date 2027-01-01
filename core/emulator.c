#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 */
#include "emulator.h"
#include "hle/loader/romfs.h"
#include "common/input_region.h"
#include "hle/fs/save_archive.h"

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

#include "common/arena.h"
#include "common/assert.h"
#include "audio/audio_ring.h"
#include "common/log.h"
#include "hle/loader/exefs.h"
#include "hle/loader/nca_parse.h"
#include "hle/loader/npdm.h"
#include "hle/loader/nro.h"
#include "common/timeline.h"
#include "common/workers.h"
#include "gpu/vs_capture.h"
#include "hle/kernel/handle_table.h"
#include "hle/kernel/parallel.h"
#include "cpu/backends/a32/a32.h"
#ifdef SWITCH_CPU_BACKEND_JIT
#include "cpu/backends/jit/jit.h"
#endif
#include "hle/kernel/svc_thread.h"
#include "hle/kernel/thread.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define EMULATOR_HOMEBREW_PRIORITY 44u
#define EMULATOR_HOMEBREW_STACK_BYTES 0x100000u
#define EMULATOR_HOMEBREW_ARENA_BYTES ((size_t)1024 * 1024)

/* Service state that lives and dies with a process. Registration with
 * sm: happens once (emulator_create); the interfaces' addresses never
 * change, so re-initializing in place keeps the registry valid. */
/* Locates the program's RomFS in `emulator->content`: an NRO's asset
 * section ("ASET" header right after the NRO image) or the program NCA's
 * RomFS section. Leaves emulator->romfs NULL when there is none. */
#define NRO_SIZE_OFFSET 0x18u
#define NRO_ASSET_HEADER_BYTES 0x38u
#define NRO_ASSET_ROMFS_OFFSET 0x28u

static void open_compressed_romfs(Emulator* emulator, uint32_t index);
static void open_patched_romfs(Emulator* emulator, uint32_t index);

static void release_content_arena(Emulator* emulator) {
  if (!emulator->content_arena_live) return;
  arena_destroy(&emulator->content_arena);
  emulator->content_arena_live = false;
  memset(&emulator->romfs_compressed, 0, sizeof(emulator->romfs_compressed));
}

static void release_mods_arena(Emulator* emulator) {
  if (!emulator->mods_arena_live) return;
  arena_destroy(&emulator->mods_arena);
  emulator->mods_arena_live = false;
  memset(&emulator->layered_romfs, 0, sizeof(emulator->layered_romfs));
}

/* LayeredFS (§19): when mods carry romfs/ files, the RomFS the guest sees
 * is the merged image. The arena holds the base tables, the merged tables
 * and the build's working set, sized from the base header. */
static void layer_romfs_mods(Emulator* emulator) {
  release_mods_arena(emulator);
  const uint32_t mod_files = mod_set_count_prefix(&emulator->mods, "romfs/");
  if (mod_files == 0) return;
  const uint64_t bytes = layeredfs_arena_bytes(emulator->romfs, &emulator->mods);
  if (!arena_create(&emulator->mods_arena, (size_t)bytes)) {
    log_warn("[mods] LayeredFS: no memory for %llu bytes of tables; RomFS mods ignored", (unsigned long long)bytes);
    return;
  }
  emulator->mods_arena_live = true;
  const Error err = layeredfs_build(emulator->romfs, &emulator->mods, &emulator->mods_arena, &emulator->layered_romfs);
  if (!error_is_ok(err)) {
    log_warn("[mods] LayeredFS failed (%s); RomFS mods ignored", err.message ? err.message : "?");
    release_mods_arena(emulator);
    return;
  }
  emulator->romfs = &emulator->layered_romfs.source;
  log_notice("mods: %u game file(s) replaced, %u added", emulator->layered_romfs.replaced,
             emulator->layered_romfs.added);
}

static void locate_romfs_base(Emulator* emulator, bool is_nro);
static void find_addons(Emulator* emulator, uint64_t program_id);
static void find_control(Emulator* emulator, uint64_t program_id);

/* Cheats (§19): every cheats/<mod>/<build id>.txt whose id matches main. */
static void load_cheats(Emulator* emulator) {
  cheat_vm_reset(&emulator->cheats);
  emulator->cheat_next_tick = 0;
  const Process_Module* main_module = NULL;
  for (uint32_t m = 0; m < emulator->process.module_count; m++) {
    if (strcmp(emulator->process.modules[m].name, EXEFS_FILE_MAIN) == 0) main_module = &emulator->process.modules[m];
  }
  const Mod_Set* mods = &emulator->mods;
  if (!main_module || !mods->live) return;
  Arena scratch;
  if (!arena_create(&scratch, (size_t)MODS_MAX_TEXT_FILE_BYTES + 64)) return;
  for (uint32_t i = 0; i < mods->count; i++) {
    const Mod_File* f = &mods->files[i];
    if (f->path_length < 7 || memcmp(f->path, "cheats/", 7) != 0) continue;
    const char* name = strrchr(f->path, '/') + 1;
    if (!mods_build_id_matches(name, (uint32_t)strlen(name), main_module->module_id)) continue;
    uint8_t* text = NULL;
    uint64_t size = 0;
    arena_reset(&scratch);
    if (!error_is_ok(mod_file_read_all(f, &scratch, &text, &size))) continue;
    const uint32_t added = cheat_vm_parse(&emulator->cheats, (const char*)text, (size_t)size);
    log_notice("mods: %u cheat(s) from %s", added, f->path);
  }
  arena_destroy(&scratch);
}

static void run_cheats(Emulator* emulator) {
  if (emulator->cheats.count == 0 || emulator->scheduler.ticks < emulator->cheat_next_tick) return;
  emulator->cheat_next_tick = emulator->scheduler.ticks + SCHEDULER_TIMER_HZ / CHEAT_VM_HZ;
  const Process_Module* main_module = NULL;
  for (uint32_t m = 0; m < emulator->process.module_count; m++) {
    if (strcmp(emulator->process.modules[m].name, EXEFS_FILE_MAIN) == 0) main_module = &emulator->process.modules[m];
  }
  Cheat_Env env = {
      .vmm = emulator->vmm,
      .main_base = main_module ? main_module->base_gva : 0,
      .heap_base = emulator->process.address_space.heap.base,
      .alias_base = emulator->process.address_space.alias.base,
      .aslr_base = emulator->process.address_space.aslr.base,
      .keys = 0,
  };
  const Memory_Layout* layout = layout_get();
  Input_Controller_State pad;
  if (layout && input_region_read_slot((const void*)(uintptr_t)layout->input_region_base, 0, &pad)) env.keys = pad.buttons;
  cheat_vm_run(&emulator->cheats, &env);
}

/* A mod's romfs.bin (§19) stands in for the title's RomFS; loose romfs/
 * files then layer over it. Checked by its header-size field only: the
 * RomFS reader bounds everything else. */
static void use_romfs_image_mod(Emulator* emulator) {
  const Mod_File* image = mod_set_find(&emulator->mods, MODS_ROMFS_IMAGE);
  if (!image) return;
  uint8_t word[8];
  if (image->size < ROMFS_HEADER_SIZE || !error_is_ok(byte_source_read(&image->source, 0, word, sizeof(word))) ||
      byte_source_le64(word) != ROMFS_HEADER_SIZE) {
    log_warn("[mods] " MODS_ROMFS_IMAGE " is not a RomFS image; ignored");
    return;
  }
  emulator->romfs = &image->source;
  log_notice("mods: RomFS replaced by " MODS_ROMFS_IMAGE " (%llu bytes)", (unsigned long long)image->size);
}

static void locate_romfs(Emulator* emulator, bool is_nro) {
  locate_romfs_base(emulator, is_nro);
  use_romfs_image_mod(emulator);
  layer_romfs_mods(emulator);
}

static void locate_romfs_base(Emulator* emulator, bool is_nro) {
  emulator->romfs = NULL;
  release_content_arena(emulator);
  release_mods_arena(emulator);
  const Byte_Source* content = &emulator->content;
  if (is_nro) {
    uint8_t word[4];
    if (!error_is_ok(byte_source_read(content, NRO_SIZE_OFFSET, word, sizeof(word)))) return;
    const uint64_t asset = byte_source_le32(word);
    uint8_t header[NRO_ASSET_HEADER_BYTES];
    if (asset + sizeof(header) > content->size ||
        !error_is_ok(byte_source_read(content, asset, header, sizeof(header))) || memcmp(header, "ASET", 4) != 0) {
      return;
    }
    const uint64_t offset = byte_source_le64(header + NRO_ASSET_ROMFS_OFFSET);
    const uint64_t size = byte_source_le64(header + NRO_ASSET_ROMFS_OFFSET + 8);
    if (size && error_is_ok(byte_source_slice(content, asset + offset, size, &emulator->romfs_slice))) {
      emulator->romfs = &emulator->romfs_slice.source;
    }
    return;
  }
  if (!error_is_ok(nca_open(content, &emulator->content_nca))) return;
  const int index = nca_find_section(&emulator->content_nca, NCA_FS_ROMFS);
  if (index < 0) {
    log_info("[emulator] the program NCA has no RomFS section");
    return;
  }
  if (emulator->update) {
    open_patched_romfs(emulator, (uint32_t)index);
    return;
  }
  if (emulator->content_nca.header.sections[index].has_compression_info) {
    open_compressed_romfs(emulator, (uint32_t)index);
    return;
  }
  const Error probe = nca_probe_section(&emulator->content_nca, (uint32_t)index);
  if (!error_is_ok(probe)) {
    log_warn("[emulator] RomFS section %d unusable: %s", index, probe.message ? probe.message : "?");
    return;
  }
  emulator->romfs = nca_section_source(&emulator->content_nca, (uint32_t)index);
  log_info("[emulator] RomFS: section %d, %llu bytes", index,
           emulator->romfs ? (unsigned long long)emulator->romfs->size : 0ull);
}

/* The game update's RomFS: its section's indirect table merges the base
 * section `index` with the update's own bytes, and the update's hash
 * layer names where the RomFS sits in that merged view. Leaves
 * emulator->romfs NULL on any failure (logged). */
static void open_patched_romfs(Emulator* emulator, uint32_t index) {
  const NCA_File* update = &emulator->update_nca;
  const NCA_Section_Info* base = &emulator->content_nca.header.sections[index];
  const int patch_index = nca_find_section(update, NCA_FS_ROMFS);
  Error err = OK;
  if (patch_index < 0) err = ERR(RESULT_NOT_FOUND, "the update has no RomFS section");
  const NCA_Section_Info* patch = patch_index >= 0 ? &update->header.sections[patch_index] : NULL;
  if (error_is_ok(err) && !patch->has_patch_info) err = ERR(RESULT_INVALID_ARGUMENT, "the update's RomFS has no patch table");
  if (error_is_ok(err) && (patch->has_compression_info || base->has_compression_info || base->has_sparse_info))
    err = ERR(RESULT_NOT_IMPLEMENTED, "a compressed or sparse section under an update");
  if (error_is_ok(err)) err = byte_source_slice(emulator->content_nca.source, base->offset, base->size, &emulator->update_base_raw);
  if (error_is_ok(err)) err = byte_source_slice(update->source, patch->offset, patch->size, &emulator->update_patch_raw);
  uint32_t entries = 0;
  if (error_is_ok(err))
    err = nca_indirect_measure(&emulator->update_base_raw.source, &emulator->update_patch_raw.source,
                               patch->patch_indirect_offset, patch->patch_indirect_size, patch->patch_indirect_header,
                               &entries);
  if (error_is_ok(err) && !arena_create(&emulator->content_arena, nca_indirect_arena_bytes(entries)))
    err = ERR(RESULT_OUT_OF_MEMORY, "no memory for the update's table");
  if (error_is_ok(err)) {
    emulator->content_arena_live = true;
    err = nca_indirect_open(&emulator->romfs_indirect, &emulator->update_base_raw.source,
                            &emulator->update_patch_raw.source, patch->patch_indirect_offset,
                            patch->patch_indirect_size, patch->patch_indirect_header, &emulator->content_arena);
  }
  if (error_is_ok(err))
    err = byte_source_slice(&emulator->romfs_indirect.source, patch->data_offset - patch->offset, patch->data_size,
                            &emulator->romfs_slice);
  if (!error_is_ok(err)) {
    /* The update's code expects its own files: no RomFS beats a mismatched one. */
    log_warn("[emulator] the update's RomFS is unusable: %s", err.message ? err.message : "?");
    release_content_arena(emulator);
    return;
  }
  emulator->romfs = &emulator->romfs_slice.source;
  log_info("[emulator] RomFS: base section %u patched by the update, %u entries, %llu bytes", index, entries,
           (unsigned long long)patch->data_size);
}

/* A compressed RomFS section: the decompressing view, its data region
 * sliced out. Leaves emulator->romfs NULL on any failure (logged). */
static void open_compressed_romfs(Emulator* emulator, uint32_t index) {
  const NCA_Section_Info* section = &emulator->content_nca.header.sections[index];
  Error err = nca_section_raw(&emulator->content_nca, index, &emulator->romfs_raw);
  uint32_t entries = 0, max_block = 0;
  if (error_is_ok(err))
    err = nca_compressed_measure(&emulator->romfs_raw.source, section->compression_table_offset,
                                 section->compression_table_size, section->compression_bucket_header, &entries,
                                 &max_block);
  if (error_is_ok(err) && !arena_create(&emulator->content_arena, nca_compressed_arena_bytes(entries, max_block)))
    err = ERR(RESULT_OUT_OF_MEMORY, "no memory for the compression table");
  if (error_is_ok(err)) {
    emulator->content_arena_live = true;
    err = nca_compressed_open(&emulator->romfs_compressed, &emulator->romfs_raw.source,
                              section->compression_table_offset, section->compression_table_size,
                              section->compression_bucket_header, &emulator->content_arena);
  }
  if (error_is_ok(err))
    err = byte_source_slice(&emulator->romfs_compressed.source, 0, emulator->romfs_compressed.virtual_size,
                            &emulator->romfs_slice);
  if (!error_is_ok(err)) {
    log_warn("[emulator] compressed RomFS section %u unusable: %s", index, err.message ? err.message : "?");
    return;
  }
  emulator->romfs = &emulator->romfs_slice.source;
  log_info("[emulator] RomFS: compressed section %u, %u blocks (largest %u bytes), %llu bytes", index, entries,
           max_block, (unsigned long long)emulator->romfs_compressed.virtual_size);
}

/* ------------------------------------------------------------------ */
/* Homebrew ABI (switchbrew "Homebrew ABI"; libnx runtime/env.c).      */
/* ------------------------------------------------------------------ */

#define ENV_PAGES 3u
#define ENV_ENTRY_BYTES 24u
#define ENV_MAX_ENTRIES 16u
#define ENV_ARGV_OFFSET 0x200u
#define ENV_ARGV_BYTES 0x400u
#define ENV_INFO_OFFSET 0x600u
#define ENV_NEXT_PATH_OFFSET 0x1000u
#define ENV_NEXT_PATH_BYTES 0x200u
#define ENV_NEXT_ARGV_OFFSET 0x1400u
#define ENV_STUB_OFFSET 0x2000u
#define ENV_KEY_END 0u
#define ENV_KEY_MAIN_THREAD_HANDLE 1u
#define ENV_KEY_NEXT_LOAD_PATH 2u
#define ENV_KEY_ARGV 5u
#define ENV_KEY_SYSCALL_HINT 6u
#define ENV_KEY_APPLET_TYPE 7u
#define ENV_KEY_LAST_LOAD_RESULT 11u
#define ENV_KEY_RANDOM_SEED 14u
#define ENV_KEY_HOS_VERSION 16u
#define ENV_KEY_SYSCALL_HINT2 17u
#define ENV_FLAG_MANDATORY 1u
#define ENV_APPLET_TYPE_APPLICATION 0u
#define ENV_HOS_VERSION ((17u << 16) | (0u << 8) | 0u)
#define ENV_SEED_0 0x566F6C616E64ull /* "Voland" */
#define ENV_SEED_1 0x686F6D6562726577ull
#define ENV_SVC_EXIT_PROCESS 0xD40000E1u /* svc #0x7 */
#define ENV_BRANCH_SELF 0x14000000u      /* b . */
#define SDMC_PREFIX "sdmc:"
#define LOADER_INFO "Voland homebrew loader\n"

typedef struct Env_Writer {
  uint8_t page[2u * VMM_PAGE_SIZE];
  uint32_t count;
} Env_Writer;

static void env_entry(Env_Writer* w, uint32_t key, uint32_t flags, uint64_t v0, uint64_t v1) {
  if (w->count >= ENV_MAX_ENTRIES) return;
  uint8_t* e = w->page + w->count++ * ENV_ENTRY_BYTES;
  memcpy(e, &key, 4);
  memcpy(e + 4, &flags, 4);
  memcpy(e + 8, &v0, 8);
  memcpy(e + 16, &v1, 8);
}

/* First run of `pages` unmapped pages in the stack region, past the main
 * stack and a guard page. */
static uint64_t find_env_base(const Emulator* emulator, uint64_t pages) {
  const Address_Region* stack = &emulator->process.address_space.stack;
  const uint64_t bytes = pages * VMM_PAGE_SIZE;
  uint64_t at = emulator->process.main_thread_stack.base + emulator->process.main_thread_stack.size + VMM_PAGE_SIZE;
  if (!address_region_contains(stack, at, bytes)) at = stack->base;
  for (; at + bytes <= stack->base + stack->size; at += VMM_PAGE_SIZE) {
    VMM_Region_Info info;
    if (error_is_ok(vmm_query(emulator->vmm, at, &info)) && !info.is_mapped && info.base_gva + info.size >= at + bytes) {
      return at;
    }
  }
  return 0;
}

static Error setup_homebrew_env(Emulator* emulator) {
  Process* p = &emulator->process;
  const uint64_t base = find_env_base(emulator, ENV_PAGES);
  if (!base) return ERR(RESULT_OUT_OF_MEMORY, "homebrew env: no room in the stack region");
  uint64_t pa = 0;
  Error err = page_allocator_allocate(&emulator->pages, ENV_PAGES, &pa);
  if (!error_is_ok(err)) return err;
  (void)vmm_fill_physical(emulator->vmm, pa, 0, ENV_PAGES * VMM_PAGE_SIZE);
  err = vmm_map(emulator->vmm, base, pa, 2u * VMM_PAGE_SIZE, VMM_PERM_RW);
  if (error_is_ok(err)) {
    err = vmm_map(emulator->vmm, base + ENV_STUB_OFFSET, pa + ENV_STUB_OFFSET, VMM_PAGE_SIZE, VMM_PERM_RX);
    if (!error_is_ok(err)) (void)vmm_unmap(emulator->vmm, base, 2u * VMM_PAGE_SIZE);
  }
  if (!error_is_ok(err)) return err;
  p->loader_env = (Address_Region){base, ENV_PAGES * VMM_PAGE_SIZE};

  static Env_Writer w;
  memset(&w, 0, sizeof(w));
  const uint64_t all = UINT64_MAX;
  env_entry(&w, ENV_KEY_MAIN_THREAD_HANDLE, ENV_FLAG_MANDATORY, p->main_thread_handle, 0);
  env_entry(&w, ENV_KEY_NEXT_LOAD_PATH, 0, base + ENV_NEXT_PATH_OFFSET, base + ENV_NEXT_ARGV_OFFSET);
  env_entry(&w, ENV_KEY_ARGV, 0, 0, base + ENV_ARGV_OFFSET);
  env_entry(&w, ENV_KEY_SYSCALL_HINT, 0, all, all);
  env_entry(&w, ENV_KEY_SYSCALL_HINT2, 0, all, 0);
  env_entry(&w, ENV_KEY_APPLET_TYPE, 0, ENV_APPLET_TYPE_APPLICATION, 0);
  env_entry(&w, ENV_KEY_LAST_LOAD_RESULT, 0, 0, 0);
  env_entry(&w, ENV_KEY_RANDOM_SEED, 0, ENV_SEED_0, ENV_SEED_1);
  env_entry(&w, ENV_KEY_HOS_VERSION, 0, ENV_HOS_VERSION, 0);
  env_entry(&w, ENV_KEY_END, 0, base + ENV_INFO_OFFSET, sizeof(LOADER_INFO) - 1u);
  /* argv: what the loader was asked to pass, else the program's own path. */
  char* argv = (char*)w.page + ENV_ARGV_OFFSET;
  if (emulator->next_argv[0]) snprintf(argv, ENV_ARGV_BYTES, "%s", emulator->next_argv);
  else snprintf(argv, ENV_ARGV_BYTES, SDMC_PREFIX "%s", emulator->program_path);
  memcpy(w.page + ENV_INFO_OFFSET, LOADER_INFO, sizeof(LOADER_INFO) - 1u);
  (void)vmm_write_physical(emulator->vmm, pa, w.page, sizeof(w.page));
  const uint32_t stub[2] = {ENV_SVC_EXIT_PROCESS, ENV_BRANCH_SELF};
  (void)vmm_write_physical(emulator->vmm, pa + ENV_STUB_OFFSET, stub, sizeof(stub));

  /* X0 = the entry list, X1 = -1 (libnx crt0: a context with any other
   * X1 is an exception entry), LR = the "return to loader" stub. */
  emulator->cpu_backend->set_reg(emulator->cpu_state, CPU_REG_X0, base);
  emulator->cpu_backend->set_reg(emulator->cpu_state, CPU_REG_X0 + 1u, UINT64_MAX);
  emulator->cpu_backend->set_reg(emulator->cpu_state, CPU_REG_X30, base + ENV_STUB_OFFSET);
  return OK;
}

/* Copies the loaded NRO onto the SD card at program_path (libnx reads its
 * RomFS through argv[0]). Skipped when it already came from there. */
static void copy_program_to_sd(Emulator* emulator) {
  if (!emulator->ramfs_ready || emulator->content_node != RAMFS_NO_NODE) return;
  Ramfs_Pool* pool = &emulator->ramfs;
  const uint32_t root = emulator->fs.sd_root;
  if (!error_is_ok(emulator_sd_card_write_file(emulator, emulator->program_path, NULL, 0))) return;
  uint32_t node = 0;
  if (ramfs_lookup(pool, root, emulator->program_path, &node) != 0) return;
  for (uint64_t at = 0; at < emulator->content.size;) {
    const uint64_t n = emulator->content.size - at < FS_BOUNCE_BYTES ? emulator->content.size - at : FS_BOUNCE_BYTES;
    if (!error_is_ok(byte_source_read(&emulator->content, at, emulator->fs.bounce, n)) ||
        ramfs_write(pool, node, at, emulator->fs.bounce, n) != 0) {
      (void)ramfs_delete_file(pool, root, emulator->program_path);
      return;
    }
    at += n;
  }
}

static Error ramfs_source_read(void* user, uint64_t offset, void* out, uint64_t size) {
  Emulator* emulator = (Emulator*)user;
  uint64_t read = 0;
  if (ramfs_read(&emulator->ramfs, emulator->content_node, offset, out, size, &read) != 0 || read != size) {
    return ERR(RESULT_IO_ERROR, "sd card read failed");
  }
  return OK;
}

/* hbloader's loop: after an NRO exits, load what it asked for, or go
 * back to the first NRO. True if a program was (re)loaded. */
static bool chain_load(Emulator* emulator) {
  char next[ENV_NEXT_PATH_BYTES];
  memset(next, 0, sizeof(next));
  memset(emulator->next_argv, 0, sizeof(emulator->next_argv));
  const uint64_t env = emulator->process.loader_env.base;
  if (env) {
    (void)vmm_read_block(emulator->vmm, env + ENV_NEXT_PATH_OFFSET, next, sizeof(next) - 1u);
    (void)vmm_read_block(emulator->vmm, env + ENV_NEXT_ARGV_OFFSET, emulator->next_argv,
                         sizeof(emulator->next_argv) - 1u);
  }
  char target[FS_MAX_PATH_BYTES];
  if (next[0]) {
    const char* path = strncmp(next, SDMC_PREFIX, strlen(SDMC_PREFIX)) == 0 ? next + strlen(SDMC_PREFIX) : next;
    snprintf(target, sizeof(target), "%s", path);
  } else if (strcmp(emulator->program_path, emulator->home_path) != 0) {
    snprintf(target, sizeof(target), "%s", emulator->home_path);
    memset(emulator->next_argv, 0, sizeof(emulator->next_argv));
  } else {
    return false;
  }
  log_info("[emulator] homebrew chain-load: sdmc:%s", target);
  char home[FS_MAX_PATH_BYTES];
  snprintf(home, sizeof(home), "%s", emulator->home_path);
  char argv[EMULATOR_ARGV_BYTES];
  memcpy(argv, emulator->next_argv, sizeof(argv));
  memset(emulator->next_argv, 0, sizeof(emulator->next_argv)); /* for this one load, not for what is started later */
  emulator_unload_program(emulator);
  uint32_t node = 0;
  if (!emulator->ramfs_ready || ramfs_lookup(&emulator->ramfs, emulator->fs.sd_root, target, &node) != 0 ||
      emulator->ramfs.nodes[node].is_dir) {
    log_warn("[emulator] chain-load target sdmc:%s not found", target);
    return false;
  }
  emulator->content_node = node;
  snprintf(emulator->program_path, sizeof(emulator->program_path), "%s", target);
  memcpy(emulator->next_argv, argv, sizeof(argv));
  const Byte_Source source = {emulator, emulator->ramfs.nodes[node].size, ramfs_source_read};
  const Error err = emulator_load_nro(emulator, &source, 0);
  memset(emulator->next_argv, 0, sizeof(emulator->next_argv));
  snprintf(emulator->home_path, sizeof(emulator->home_path), "%s", home);
  if (!error_is_ok(err)) {
    log_warn("[emulator] chain-load of sdmc:%s failed: %s", target, err.message ? err.message : "");
    emulator->content_node = RAMFS_NO_NODE; /* the next program is not this one */
    return false;
  }
  return true;
}

static void gpu_stream_wait(void *user, volatile int32_t *word, int32_t expected);

static void reset_process_services(Emulator* emulator) {
  event_pool_init(&emulator->events);
  nvdrv_init(&emulator->nvdrv, emulator->gpu_channels); /* fds, nvmap handles, syncpoints die with the process */
  emulator->nvdrv.renderer = emulator->renderer.ready ? &emulator->renderer : NULL;
  emulator->nvdrv.gpu_thread = &emulator->gpu_thread;
  if (!emulator->video_ready) { /* the video worker reads the region's header once: never re-laid out */
    video_stream_init(&emulator->video, (uint8_t *)(uintptr_t)layout_get()->video_region_base, gpu_stream_wait,
                      emulator->video.backend);
    emulator->video_ready = true;
  }
  emulator->nvdrv.video = &emulator->video;
  shared_memory_pool_init(&emulator->shared_memory, &emulator->pages);
  memset(&emulator->transfer_memory, 0, sizeof(emulator->transfer_memory));
  hid_init(&emulator->hid, &emulator->shared_memory);
  am_init(&emulator->am, emulator->am_storage_pool);
  apm_init(&emulator->apm);
  set_init(&emulator->set);
  time_init(&emulator->time, &emulator->shared_memory, emulator->rtc, emulator->utc_offset);
  fs_reset_process(&emulator->fs, NULL, 0);
  emulator->addon_count = 0;
  fs_set_addons(&emulator->fs, NULL, NULL, 0);
  ns_set_addons(&emulator->ns, NULL, 0);
  vi_init(&emulator->vi, &emulator->nvdrv, emulator->vi_scratch);
  emulator->vi.frame_skip = emulator->frame_skip;
  grc_init(&emulator->grc, &emulator->vi);
  am_set_movie_maker(&emulator->am, grc_movie_maker(&emulator->grc));
  network_init(&emulator->network);
  if (emulator->console_id) network_set_console_id(&emulator->network, emulator->console_id);
  network_attach_region(&emulator->network, (uint8_t *)(uintptr_t)layout_get()->network_region_base,
                        !emulator->network_rings_ready);
  emulator->network_rings_ready = true;
  misc_init(&emulator->misc);
  social_init(&emulator->social);
  if (emulator->nfp_ready) nfp_restart(&emulator->nfp);
  else nfp_init(&emulator->nfp);
  emulator->nfp_ready = true;
  nfp_set_date(&emulator->nfp, emulator->rtc);
  uint8_t owner[SOCIAL_MII_CHAR_INFO_BYTES];
  social_user_mii(owner);
  nfp_set_owner(&emulator->nfp, owner);
  am_set_social(&emulator->am, &emulator->social);
  social_set_time(&emulator->social, &emulator->time);
  hwopus_init(&emulator->hwopus);
  audout_init(&emulator->audout);
  audin_init(&emulator->audin);
  irs_init(&emulator->irs, &emulator->shared_memory);
  if (emulator->audren) audren_init(emulator->audren);
  acc_init(&emulator->acc);
  ns_init(&emulator->ns);
  pl_init(&emulator->pl, &emulator->shared_memory, emulator->shared_font, emulator->shared_font_size);
}

static Error register_services(Emulator* emulator) {
  Error err = nvdrv_register(&emulator->nvdrv, &emulator->sm);
  if (error_is_ok(err)) err = hid_register(&emulator->hid, &emulator->sm);
  if (error_is_ok(err)) err = am_register(&emulator->am, &emulator->sm);
  if (error_is_ok(err)) err = apm_register(&emulator->apm, &emulator->sm);
  if (error_is_ok(err)) err = set_register(&emulator->set, &emulator->sm);
  if (error_is_ok(err)) err = time_register(&emulator->time, &emulator->sm);
  if (error_is_ok(err)) err = fs_register(&emulator->fs, &emulator->sm);
  if (error_is_ok(err)) err = vi_register(&emulator->vi, &emulator->sm);
  if (error_is_ok(err)) err = network_register(&emulator->network, &emulator->sm);
  if (error_is_ok(err)) err = pl_register(&emulator->pl, &emulator->sm);
  if (error_is_ok(err)) err = misc_register(&emulator->misc, &emulator->sm);
  if (error_is_ok(err)) err = social_register(&emulator->social, &emulator->sm);
  if (error_is_ok(err)) err = nfp_register(&emulator->nfp, &emulator->sm);
  if (error_is_ok(err)) err = hwopus_register(&emulator->hwopus, &emulator->sm);
  if (error_is_ok(err)) err = audout_register(&emulator->audout, &emulator->sm);
  if (error_is_ok(err)) err = audin_register(&emulator->audin, &emulator->sm);
  if (error_is_ok(err)) err = irs_register(&emulator->irs, &emulator->sm);
  if (error_is_ok(err) && emulator->audren) err = audren_register(emulator->audren, &emulator->sm);
  if (error_is_ok(err)) err = acc_register(&emulator->acc, &emulator->sm);
  if (error_is_ok(err)) err = ns_register(&emulator->ns, &emulator->sm);
  return err;
}

static void log_vertex_capture(void *user, const Sm_Program *program, const Sm_Env *env, const Sm_Thread *thread);

Error emulator_create(Emulator* out) {
  return emulator_create_with_backend(out, cpu_get_active_backend());
}

Error emulator_create_with_backend(Emulator* out, const CPU_Backend* backend) {
  if (!out || !backend) {
    return ERR(RESULT_INVALID_ARGUMENT, "emulator_create: out is NULL");
  }

  memset(out, 0, sizeof(*out));

  /* 1. Linear memory layout (§4): every region reserved in one pass. */
  Error layout_err = layout_create();
  if (!error_is_ok(layout_err)) {
    return layout_err;
  }

  /* 2. Softmmu (§5): page tables over the layout's L1 region. Shared by
   * every CPU_State and by HLE. */
  out->vmm = vmm_create();
  if (!out->vmm) {
    layout_destroy();
    memset(out, 0, sizeof(*out));
    return ERR(RESULT_OUT_OF_MEMORY, "emulator_create: vmm_create failed");
  }

  /* 3. CPU backend selected at configure time; it receives the MMU, never
   * raw guest RAM (§8). */
  out->cpu_backend = backend;
  out->base_backend = backend;
  SWITCH_ASSERT_ALWAYS(out->cpu_backend != NULL, "no CPU backend registered");

  out->cpu_state = out->cpu_backend->create(out->vmm, &out->hle);
  if (!out->cpu_state) {
    vmm_destroy(out->vmm);
    layout_destroy();
    memset(out, 0, sizeof(*out));
    return ERR(RESULT_OUT_OF_MEMORY, "emulator_create: CPU backend failed to init");
  }

  /* 4. Guest physical pages (§4): all of guest RAM, handed out by the
   * bootstrap and later the memory HLE. */
  const Error pages_err = page_allocator_init_guest_ram(&out->pages);
  SWITCH_ASSERT_ALWAYS(error_is_ok(pages_err), "page allocator over guest RAM failed");

  /* 5. HLE context + svc/undefined hooks. `&out->process` is valid
   * before emulator_load_program() populates it - same pattern as
   * `out->cpu_state` above being handed `&out->hle` before
   * hle_context_init() has even run (see hle.h's doc comment). */
  /* IPC kernel state and the sm: registry (§12). The registry is filled
   * once here as services land; sessions die with each process. */
  ipc_session_pool_init(&out->sessions);
  sm_registry_init(&out->sm);
  hle_context_init(&out->hle, out->cpu_backend, out->vmm, &out->process, &out->pages,
                   &out->sessions, &out->sm);
  scheduler_init(&out->scheduler, out->cpu_backend, out->vmm);
  out->hle.scheduler = &out->scheduler;
  out->hle.events = &out->events;
  out->rtc = TIME_DEFAULT_RTC;
  out->hle.language = SET_LANGUAGE_EN_US;
  emulator_set_language(out, SET_LANGUAGE_EN_US); /* VOLAND_LANGUAGE may override */
  audio_ring_reset();
  out->content_node = RAMFS_NO_NODE;
  snprintf(out->program_path, sizeof(out->program_path), "%s", EMULATOR_DEFAULT_NRO_PATH);
  if (arena_create(&out->service_arena, EMULATOR_SERVICE_ARENA_BYTES)) {
    out->am_storage_pool = ARENA_ALLOC_ARRAY(&out->service_arena, uint8_t, (size_t)AM_STORAGE_POOL_BYTES);
    out->vi_scratch = ARENA_ALLOC_ARRAY(&out->service_arena, uint8_t, (size_t)VI_SCRATCH_BYTES);
    out->gpu_channels = ARENA_ALLOC_ARRAY(&out->service_arena, Gpu_Channel, NVDRV_MAX_CHANNELS);
    out->audren = ARENA_ALLOC(&out->service_arena, Audren_State);
  }
  if (arena_create(&out->renderer_arena, raster3d_storage_bytes() + 64u)) {
    uint8_t *storage = (uint8_t *)arena_allocate(&out->renderer_arena, raster3d_storage_bytes(), 64u);
    raster3d_init(&out->renderer, storage, raster3d_storage_bytes());
  }
  if (!out->renderer.ready) log_warn("[emulator] no memory for the 3D renderer; draws will be skipped");
  out->renderer.vertex_capture = log_vertex_capture; /* VOLAND_VS_CAPTURE_PROGRAM (voland-cli replaces it) */
  out->ramfs_ready = ramfs_pool_init(&out->ramfs, EMULATOR_RAMFS_BYTES);
  if (!out->ramfs_ready) log_warn("[emulator] no RAM for the SD card / saves; fsp-srv filesystems will be full");
  fs_init(&out->fs, out->ramfs_ready ? &out->ramfs : NULL);
  out->hle.shared_memory = &out->shared_memory;
  out->hle.transfer_memory = &out->transfer_memory;
  /* Services (§12) register with sm: once; their state resets per process. */
  reset_process_services(out);
  const Error service_err = register_services(out);
  SWITCH_ASSERT_ALWAYS(error_is_ok(service_err), "services register into an empty sm: registry");
  out->cpu_backend->set_svc_handler(out->cpu_state, hle_on_svc);
  out->cpu_backend->set_undefined_handler(out->cpu_state, hle_on_undefined);

  log_info("[emulator] created (backend=%s %s)",
           out->cpu_backend->name,
           out->cpu_backend->version);

  return OK;
}

void emulator_destroy(Emulator* emulator) {
  if (!emulator) return;
  gpu_thread_stop(&emulator->gpu_thread);
  (void)emulator_set_host_cores(emulator, 0);
  emulator_unload_program(emulator);
  if (emulator->cpu_backend && emulator->cpu_state) {
    emulator->cpu_backend->destroy(emulator->cpu_state);
  }
  if (emulator->ramfs_ready) ramfs_pool_destroy(&emulator->ramfs);
  mod_set_clear(&emulator->mods);
  arena_destroy(&emulator->service_arena);
  raster3d_shutdown(&emulator->renderer);
  arena_destroy(&emulator->renderer_arena);
  vmm_destroy(emulator->vmm);
  layout_destroy();
  memset(emulator, 0, sizeof(*emulator));
}
/* A freshly initialised scheduler takes the Emulator's settings: its
 * parallel cores (and their count - with host_cores 0 the scheduler
 * enforces no affinity at all, and setting the same core count again
 * returns early), poll coalescing, pinning and placement. */
static void scheduler_adopt_settings(Emulator* emulator) {
  emulator->scheduler.parallel = emulator->parallel;
  emulator->scheduler.host_cores = emulator->parallel ? parallel_core_count(emulator->parallel) : 0u;
  emulator->scheduler.poll_coalescing = !emulator->no_poll_coalescing;
  emulator->scheduler.pin_ideal = emulator->pin_ideal_cores;
  emulator->scheduler.free_placement = emulator->free_placement;
}


/* Runs the next program on `backend`: the main CPU_State is recreated
 * for it (a 32-bit title needs the A32 interpreter, a 64-bit one the
 * Emulator's own backend). Only between programs: no thread holds a
 * CPU_State of the old backend. */
static Error use_backend(Emulator* emulator, const CPU_Backend* backend) {
  if (emulator->cpu_backend == backend) return OK;
  CPU_State* state = backend->create(emulator->vmm, &emulator->hle);
  if (!state) return ERR(RESULT_OUT_OF_MEMORY, "emulator: CPU backend failed to init");
  /* The cores run the old backend: stop them, and start as many again
   * on the new one if it can run on several. */
  const uint32_t cores = emulator->parallel ? parallel_core_count(emulator->parallel) : 0u;
  if (cores) (void)emulator_set_host_cores(emulator, 0);
  emulator->cpu_backend->destroy(emulator->cpu_state);
  emulator->cpu_backend = backend;
  emulator->cpu_state = state;
  emulator->hle.cpu_backend = backend;
  backend->set_svc_handler(state, hle_on_svc);
  backend->set_undefined_handler(state, hle_on_undefined);
  scheduler_init(&emulator->scheduler, backend, emulator->vmm);
  scheduler_adopt_settings(emulator);
  if (emulator->cpu_percent) scheduler_set_cpu_percent(&emulator->scheduler, emulator->cpu_percent);
  if (cores && backend->supports_multicore) (void)emulator_set_host_cores(emulator, cores);
  log_info("[emulator] CPU backend for this program: %s", backend->name);
  return OK;
}

/* AArch32 code: the A32 JIT where the Emulator runs the JIT, else the A32 interpreter. */
static const CPU_Backend* a32_backend_for(const CPU_Backend* base) {
#ifdef SWITCH_CPU_BACKEND_JIT
  if (base == &CPU_BACKEND_JIT) return &CPU_BACKEND_A32_JIT;
#endif
  (void)base;
  return &CPU_BACKEND_A32;
}
static uint64_t watch_word_address(const Emulator* emulator, const char* spec, size_t length);


/* The guest RAM the program had, zero again: the next one's heap is new
 * memory, which the kernel gives zero-filled, and SetHeapSize does not
 * clear it (that would touch gigabytes the game may never use). */
static void clear_guest_ram(Emulator* emulator) {
  (void)vmm_clear_physical(emulator->vmm, emulator->pages.base_pa, emulator->pages.used_bytes);
}

/* The pages of a load that failed (it had no heap yet). */
static void drop_guest_pages(Emulator* emulator) {
  clear_guest_ram(emulator);
  page_allocator_reset(&emulator->pages);
}

/* Shared tail of every load: arm the main thread (Horizon entry ABI) and
 * adopt it into the scheduler. On failure the process is torn down. */
static Error finish_load(Emulator* emulator, const Byte_Source* source, bool is_nro) {
  Error err = OK;
  err = process_enter_main_thread(&emulator->process, emulator->cpu_backend, emulator->cpu_state);
  if (!error_is_ok(err)) {
    process_teardown(&emulator->process, emulator->vmm, &emulator->pages);
    drop_guest_pages(emulator);
    return err;
  }
  /* The main thread joins the scheduler: it wraps the Emulator's own
   * CPU_State, and its bootstrap handle (0x8000) now names it. */
  scheduler_init(&emulator->scheduler, emulator->cpu_backend, emulator->vmm);
  scheduler_adopt_settings(emulator);
  if (emulator->cpu_percent) scheduler_set_cpu_percent(&emulator->scheduler, emulator->cpu_percent);
  Sched_Thread *main_thread = scheduler_new_thread(&emulator->scheduler);
  SWITCH_ASSERT_ALWAYS(main_thread != NULL, "empty scheduler has a slot");
  main_thread->thread.cpu_state = emulator->cpu_state;
  main_thread->thread.tls_gva = emulator->process.main_thread_tls_gva;
  main_thread->thread.entry_point = emulator->process.entry_point;
  main_thread->thread.stack_top = emulator->process.main_thread_stack.base + emulator->process.main_thread_stack.size;
  main_thread->thread.priority = emulator->process.npdm.main_thread_priority;
  main_thread->thread.preferred_core = emulator->process.npdm.main_thread_core_number;
  main_thread->core_mask = 1ull << main_thread->thread.preferred_core;
  main_thread->handle = emulator->process.main_thread_handle;
  main_thread->owns_cpu_state = false;
  main_thread->state = THREAD_STATE_RUNNABLE;
  err = handle_table_replace(&emulator->process.handles, main_thread->handle, KERNEL_OBJECT_THREAD, main_thread);
  SWITCH_ASSERT_ALWAYS(error_is_ok(err), "main thread handle is live");

  emulator->content = *source;
  emulator->is_homebrew = is_nro;
  if (is_nro) {
    err = setup_homebrew_env(emulator);
    if (!error_is_ok(err)) {
      process_teardown(&emulator->process, emulator->vmm, &emulator->pages);
      drop_guest_pages(emulator);
      return err;
    }
    copy_program_to_sd(emulator);
    if (emulator->content_node == RAMFS_NO_NODE) {
      snprintf(emulator->home_path, sizeof(emulator->home_path), "%s", emulator->program_path);
    }
  }
  locate_romfs(emulator, is_nro);
  load_cheats(emulator);
  fs_reset_process(&emulator->fs, emulator->romfs, emulator->process.npdm.program_id);
  if (!is_nro) {
    find_addons(emulator, emulator->process.npdm.program_id);
    find_control(emulator, emulator->process.npdm.program_id);
  } else {
    emulator->addon_count = 0;
    emulator->has_control = false;
    emulator->hle.supported_languages = 0; /* no list: the console's language */
    emulator->hle.save_size_max = emulator->hle.save_journal_max = 0;
    emulator->title_name[0] = '\0';
    ns_set_loaded_title(&emulator->ns, 0, NULL, NULL, 0);
  }
  fs_set_addons(&emulator->fs, emulator->addon_ids, emulator->addon_romfs, emulator->addon_count);
  ns_set_addons(&emulator->ns, emulator->addon_indices, emulator->addon_count);
  emulator->program_loaded = true;
  /* The modules, mapped back to back from the code base: what the JIT's
   * cross-session hot list is relative to (docs/JIT.md). */
#ifdef SWITCH_CPU_BACKEND_JIT
  jit_hot_set_code(emulator->process.address_space.code.base, emulator->process.code_bytes_mapped);
#endif
  /* VOLAND_WATCH_EXCLUSIVE=GVA or MODULE+OFFSET: the exclusive-access watch (cpu.h). */
  const char* watch_exclusive = getenv("VOLAND_WATCH_EXCLUSIVE");
  cpu_watch_set(watch_exclusive ? watch_word_address(emulator, watch_exclusive, strlen(watch_exclusive)) : 0u);
  cpu_watch_set_host(0u);
  if (g_cpu_watch_gva) { /* its bytes, however a store addresses them (cpu.h) */
    void* host = NULL;
    vmm_borrow_scope_begin(emulator->vmm);
    if (error_is_ok(vmm_guest_to_host(emulator->vmm, g_cpu_watch_gva, CPU_WATCH_WORD_BYTES, VMM_PERM_R, &host)))
      cpu_watch_set_host((uintptr_t)host);
    vmm_borrow_scope_end(emulator->vmm);
  }
  log_info("[emulator] program '%s' loaded; main thread armed at pc=0x%010llx",
           emulator->process.npdm.name, (unsigned long long)emulator->process.entry_point);
  log_notice("game loaded: %s (title %016llx, %s, %u code modules)", emulator->process.npdm.name,
             (unsigned long long)emulator->process.npdm.program_id,
             emulator->process.npdm.is_64bit_instruction ? "64-bit" : "32-bit", (unsigned)emulator->process.module_count);
  return OK;
}
/* The first "nca/" mod file that is a PROGRAM NCA for `program_id`'s
 * update, into emulator->update / update_nca (NULL if none). */
static void find_update(Emulator* emulator, uint64_t program_id) {
  emulator->update = NULL;
  const Mod_Set* mods = &emulator->mods;
  if (!mods->live) return;
  const size_t prefix = strlen(MODS_NCA_PREFIX);
  for (uint32_t i = 0; i < mods->count; i++) {
    const Mod_File* f = &mods->files[i];
    if (f->path_length <= prefix || memcmp(f->path, MODS_NCA_PREFIX, prefix) != 0) continue;
    /* Opened in place: an NCA_File's section slices point into it. */
    NCA_File* nca = &emulator->update_nca;
    if (!error_is_ok(nca_open(&f->source, nca))) {
      log_warn("mods: %s is not a decrypted NCA; skipped", f->path);
      continue;
    }
    if (nca->header.content_type != NCA_CONTENT_PROGRAM) continue; /* DLC: find_addons */
    if (nca->header.program_id != program_id + EMULATOR_UPDATE_ID_OFFSET) {
      log_warn("mods: %s (program %016llx) is not this game's update; skipped", f->path,
               (unsigned long long)nca->header.program_id);
      continue;
    }
    emulator->update = &f->source;
    log_notice("mods: game update %s", f->path);
    return;
  }
}

/* The mods' DLC: every "nca/" file that is a data NCA in `program_id`'s
 * add-on range with a plain RomFS, handed to aoc:u and fs-srv. */
static void find_addons(Emulator* emulator, uint64_t program_id) {
  emulator->addon_count = 0;
  const Mod_Set* mods = &emulator->mods;
  const uint64_t base = (program_id & ~EMULATOR_ADDON_ID_MASK) + EMULATOR_ADDON_BASE_OFFSET;
  const size_t prefix = strlen(MODS_NCA_PREFIX);
  for (uint32_t i = 0; mods->live && i < mods->count && emulator->addon_count < EMULATOR_MAX_ADDONS; i++) {
    const Mod_File* f = &mods->files[i];
    if (f->path_length <= prefix || memcmp(f->path, MODS_NCA_PREFIX, prefix) != 0) continue;
    NCA_File* nca = &emulator->addon_nca[emulator->addon_count];
    if (!error_is_ok(nca_open(&f->source, nca))) continue;
    const uint64_t id = nca->header.program_id;
    const bool data = nca->header.content_type == NCA_CONTENT_DATA ||
                      nca->header.content_type == NCA_CONTENT_PUBLIC_DATA;
    if (!data || id <= base || id - base > EMULATOR_ADDON_ID_MASK) continue;
    const int section = nca_find_section(nca, NCA_FS_ROMFS);
    if (section < 0 || !error_is_ok(nca_probe_section(nca, (uint32_t)section))) {
      log_warn("mods: add-on %s has no plain RomFS; skipped", f->path);
      continue;
    }
    bool seen = false;
    for (uint32_t k = 0; k < emulator->addon_count; k++) seen = seen || emulator->addon_ids[k] == id;
    if (seen) continue; /* a higher-priority mod already brought this one */
    emulator->addon_ids[emulator->addon_count] = id;
    emulator->addon_indices[emulator->addon_count] = (uint32_t)(id - base);
    emulator->addon_romfs[emulator->addon_count] = *nca_section_source(nca, (uint32_t)section);
    emulator->addon_count++;
    log_notice("mods: add-on content %016llx from %s", (unsigned long long)id, f->path);
  }
}

/* Tables of a control NCA's RomFS (control.nacp and a dozen icons). */
#define CONTROL_ROMFS_ARENA_BYTES ((size_t)256 * 1024)
#define CONTROL_NACP_PATH "/control.nacp"
#define EMULATOR_NACP_SUPPORTED_LANGUAGES 0x302Cu /* u32 SupportedLanguageFlag */
#define EMULATOR_NACP_SAVE_SIZE_MAX 0x3148u        /* u64 UserAccountSaveDataSizeMax */
#define EMULATOR_NACP_SAVE_JOURNAL_MAX 0x3150u     /* u64 UserAccountSaveDataJournalSizeMax */
_Static_assert(AM_SAVE_ROOM == EMULATOR_RAMFS_BYTES, "what a save may grow to is what there is for all of them");
#define CONTROL_ICON_PREFIX "icon_"
#define CONTROL_ICON_PREFERRED "/icon_AmericanEnglish.dat"

/* The first icon_*.dat in the RomFS root (NULL-safe: false if none). */
static bool find_any_icon(const RomFS* fs, RomFS_File_Entry* out) {
  RomFS_Dir_Entry root;
  if (!error_is_ok(romfs_dir_entry(fs, ROMFS_ROOT_DIR_OFFSET, &root))) return false;
  const size_t prefix = strlen(CONTROL_ICON_PREFIX);
  for (uint32_t at = root.first_child_file; at != ROMFS_NO_ENTRY; at = out->next_sibling) {
    if (!error_is_ok(romfs_file_entry(fs, at, out))) return false;
    if (out->name_length > prefix && memcmp(out->name, CONTROL_ICON_PREFIX, prefix) == 0) return true;
  }
  return false;
}

/* control.nacp and an icon from `nca`'s RomFS into the emulator. */
static bool read_control(Emulator* emulator, const NCA_File* nca) {
  const int section = nca_find_section(nca, NCA_FS_ROMFS);
  if (section < 0 || !error_is_ok(nca_probe_section(nca, (uint32_t)section))) return false;
  Arena arena;
  if (!arena_create(&arena, CONTROL_ROMFS_ARENA_BYTES)) return false;
  RomFS fs;
  RomFS_File_Entry nacp, icon;
  bool ok = error_is_ok(romfs_open(nca_section_source(nca, (uint32_t)section), &arena, &fs)) &&
            error_is_ok(romfs_find_file(&fs, CONTROL_NACP_PATH, &nacp)) && nacp.data_size >= NS_CONTROL_NACP_BYTES &&
            error_is_ok(romfs_read_file(&fs, &nacp, 0, emulator->control_nacp, NS_CONTROL_NACP_BYTES));
  emulator->control_icon_size = 0;
  if (ok && (error_is_ok(romfs_find_file(&fs, CONTROL_ICON_PREFERRED, &icon)) || find_any_icon(&fs, &icon)) &&
      icon.data_size <= EMULATOR_MAX_ICON_BYTES &&
      error_is_ok(romfs_read_file(&fs, &icon, 0, emulator->control_icon, icon.data_size))) {
    emulator->control_icon_size = (uint32_t)icon.data_size;
  }
  arena_destroy(&arena);
  return ok;
}

/* The game's name: the first language's non-empty title in control.nacp. */
static void control_title_name(Emulator* emulator) {
  emulator->title_name[0] = '\0';
  for (uint32_t i = 0; i < EMULATOR_NACP_TITLE_COUNT; i++) {
    const char* name = (const char*)emulator->control_nacp + i * EMULATOR_NACP_TITLE_BYTES;
    if (!name[0]) continue;
    size_t length = 0;
    while (length < EMULATOR_NACP_NAME_BYTES && name[length]) length++; /* strnlen is POSIX */
    memcpy(emulator->title_name, name, length);
    emulator->title_name[length] = '\0';
    return;
  }
}

/* The mods' control NCA for `program_id` (its update's, if both are
 * there: the newer version's name and icon), handed to ns. */
static void find_control(Emulator* emulator, uint64_t program_id) {
  emulator->has_control = false;
  emulator->title_name[0] = '\0';
  const Mod_Set* mods = &emulator->mods;
  const size_t prefix = strlen(MODS_NCA_PREFIX);
  for (uint32_t i = 0; mods->live && i < mods->count; i++) {
    const Mod_File* f = &mods->files[i];
    if (f->path_length <= prefix || memcmp(f->path, MODS_NCA_PREFIX, prefix) != 0) continue;
    NCA_File nca;
    if (!error_is_ok(nca_open(&f->source, &nca)) || nca.header.content_type != NCA_CONTENT_CONTROL) continue;
    const uint64_t id = nca.header.program_id;
    if (id != program_id && id != program_id + EMULATOR_UPDATE_ID_OFFSET) continue;
    if (emulator->has_control && id == program_id) continue; /* the update's control wins */
    if (!read_control(emulator, &nca)) {
      log_warn("mods: control NCA %s has no readable control.nacp; skipped", f->path);
      continue;
    }
    emulator->has_control = true;
    control_title_name(emulator);
    log_notice("title: %s (control %s, icon %u bytes)", emulator->title_name, f->path,
               (unsigned)emulator->control_icon_size);
    if (id != program_id) break;
  }
  emulator->hle.supported_languages = 0;
  emulator->hle.save_size_max = emulator->hle.save_journal_max = 0;
  if (emulator->has_control) {
    memcpy(&emulator->hle.save_size_max, emulator->control_nacp + EMULATOR_NACP_SAVE_SIZE_MAX, sizeof(uint64_t));
    memcpy(&emulator->hle.save_journal_max, emulator->control_nacp + EMULATOR_NACP_SAVE_JOURNAL_MAX, sizeof(uint64_t));
    memcpy(&emulator->hle.supported_languages, emulator->control_nacp + EMULATOR_NACP_SUPPORTED_LANGUAGES,
           sizeof(emulator->hle.supported_languages));
    ns_set_loaded_title(&emulator->ns, program_id, emulator->control_nacp,
                        emulator->control_icon_size ? emulator->control_icon : NULL, emulator->control_icon_size);
  } else {
    ns_set_loaded_title(&emulator->ns, 0, NULL, NULL, 0);
  }
}

/* §12 "what load a game actually does", step 1 through 4, with the §1.6
 * encrypted-input diagnosis surfaced before any structural parse. */
#define ENTROPY_SEED_MIX 0x9E3779B97F4A7C15ull /* odd: no two seeds give one product */
Error emulator_load_program(Emulator* emulator, const Byte_Source* nca_source,
                            uint64_t aslr_seed) {
  if (!emulator || !nca_source) {
    return ERR(RESULT_INVALID_ARGUMENT, "emulator_load_program: NULL argument");
  }
  if (emulator->program_loaded) {
    return ERR(RESULT_INVALID_ARGUMENT,
               "emulator_load_program: a program is already loaded; unload it first");
  }

  /* Step 1: NCA -> ExeFS -> npdm. */
  NCA_File nca;
  Error err = nca_open(nca_source, &nca);
  if (!error_is_ok(err)) return err;
  if (nca.header.content_type != NCA_CONTENT_PROGRAM) {
    return ERR(RESULT_INVALID_ARGUMENT, "emulator_load_program: not a PROGRAM NCA");
  }
  const int base_romfs = nca_find_section(&nca, NCA_FS_ROMFS);
  if (base_romfs >= 0 && nca.header.sections[base_romfs].has_patch_info) {
    return ERR(RESULT_INVALID_ARGUMENT,
               "emulator_load_program: this NCA is a game update; load the base game and add the update as a mod");
  }
  /* A game update brings the newer executables (its ExeFS is whole). */
  find_update(emulator, nca.header.program_id);
  const NCA_File* code_nca = emulator->update ? &emulator->update_nca : &nca;
  const int exefs_index = nca_find_section(code_nca, NCA_FS_PARTITION_FS);
  if (exefs_index < 0) {
    return ERR(RESULT_INVALID_ARGUMENT, "emulator_load_program: PROGRAM NCA has no ExeFS");
  }
  err = nca_probe_section(code_nca, (uint32_t)exefs_index);
  if (!error_is_ok(err)) return err;

  /* The loader arena lives for this call only: ExeFS directory, the npdm
   * bytes, then NSO staging. Not a hot path (§3). */
  Arena scratch;
  if (!arena_create(&scratch, EMULATOR_LOADER_ARENA_BYTES)) {
    return ERR(RESULT_OUT_OF_MEMORY, "emulator_load_program: loader arena");
  }

  ExeFS exefs;
  NPDM npdm;
  /* A mod's exefs.nsp (§19) is a whole ExeFS; loose exefs/ files still
   * replace its entries in process_bootstrap. */
  const Mod_File* exefs_mod = mod_set_find(&emulator->mods, MODS_EXEFS_IMAGE);
  if (exefs_mod) {
    err = exefs_open(&exefs_mod->source, &scratch, &exefs);
    if (error_is_ok(err)) {
      log_notice("mods: ExeFS replaced by " MODS_EXEFS_IMAGE);
    } else {
      log_warn("[mods] " MODS_EXEFS_IMAGE " unusable (%s); using the title's ExeFS", err.message ? err.message : "?");
      arena_reset(&scratch);
    }
  }
  if (!exefs_mod || !error_is_ok(err)) err = exefs_open(nca_section_source(code_nca, (uint32_t)exefs_index), &scratch, &exefs);
  if (error_is_ok(err)) {
    const ExeFS_Entry* npdm_entry = exefs_find(&exefs, EXEFS_FILE_NPDM);
    const Mod_File* npdm_mod = mod_set_find(&emulator->mods, "exefs/" EXEFS_FILE_NPDM);
    if (npdm_mod && npdm_mod->size <= NPDM_MAX_FILE_BYTES) {
      uint8_t* npdm_bytes = ARENA_ALLOC_ARRAY(&scratch, uint8_t, (size_t)npdm_mod->size);
      err = npdm_bytes ? byte_source_read(&npdm_mod->source, 0, npdm_bytes, npdm_mod->size)
                       : ERR(RESULT_OUT_OF_MEMORY, "emulator_load_program: loader arena exhausted");
      if (error_is_ok(err)) err = npdm_parse(npdm_bytes, npdm_mod->size, &npdm);
      if (error_is_ok(err)) log_notice("mods: main.npdm replaced");
    } else if (!npdm_entry) {
      err = ERR(RESULT_NOT_FOUND, "emulator_load_program: ExeFS has no main.npdm");
    } else if (npdm_entry->size > NPDM_MAX_FILE_BYTES) {
      err = ERR(RESULT_INVALID_ARGUMENT, "emulator_load_program: main.npdm over size cap");
    } else {
      uint8_t* npdm_bytes = ARENA_ALLOC_ARRAY(&scratch, uint8_t, (size_t)npdm_entry->size);
      if (!npdm_bytes) {
        err = ERR(RESULT_OUT_OF_MEMORY, "emulator_load_program: loader arena exhausted");
      } else {
        err = exefs_read(&exefs, npdm_entry, 0, npdm_bytes, npdm_entry->size);
        if (error_is_ok(err)) err = npdm_parse(npdm_bytes, npdm_entry->size, &npdm);
      }
    }
  }

  /* Steps 2-4: the process. */
  if (error_is_ok(err)) {
    const Process_Bootstrap_Params params = {
        .exefs = &exefs,
        .npdm = &npdm,
        .vmm = emulator->vmm,
        .pages = &emulator->pages,
        .scratch = &scratch,
        .aslr_seed = aslr_seed,
        .mods = &emulator->mods,
    };
    err = process_bootstrap(&params, &emulator->process);
    if (!error_is_ok(err)) {
      /* The bootstrap unmapped its own; the pages it consumed come back
       * with the allocator (nothing else has allocated yet). */
      drop_guest_pages(emulator);
    }
  }
  arena_destroy(&scratch);
  if (!error_is_ok(err)) return err;

  /* AArch32 code runs on the A32 interpreter (cpu/backends/a32). */
  err = use_backend(emulator, npdm.is_64bit_instruction ? emulator->base_backend : a32_backend_for(emulator->base_backend));
  if (!error_is_ok(err)) {
    process_teardown(&emulator->process, emulator->vmm, &emulator->pages);
    drop_guest_pages(emulator);
    return err;
  }
  /* A host that tells consoles apart gets random words of this start. */
  if (emulator->console_id) {
    emulator->process.entropy_seed = (emulator->console_id ^ (uint64_t)emulator->rtc) * ENTROPY_SEED_MIX;
    emulator->misc.random_state ^= emulator->process.entropy_seed;
  }
  return finish_load(emulator, nca_source, false);
}

Error emulator_load_nro(Emulator* emulator, const Byte_Source* nro_source, uint64_t aslr_seed) {
  if (!emulator || !nro_source) return ERR(RESULT_INVALID_ARGUMENT, "emulator_load_nro: NULL argument");
  if (emulator->program_loaded) {
    return ERR(RESULT_INVALID_ARGUMENT, "emulator_load_nro: a program is already loaded; unload it first");
  }
  NSO image;
  Error err = nro_open(nro_source, &image);
  if (!error_is_ok(err)) return err;

  /* Homebrew has no main.npdm: the defaults hbloader's own npdm uses. */
  NPDM npdm;
  memset(&npdm, 0, sizeof(npdm));
  npdm.is_64bit_instruction = true;
  npdm.address_space = NPDM_ADDRESS_SPACE_64_BIT_39;
  npdm.main_thread_priority = EMULATOR_HOMEBREW_PRIORITY;
  npdm.main_thread_core_number = 0;
  npdm.main_thread_stack_size = EMULATOR_HOMEBREW_STACK_BYTES;
  memcpy(npdm.name, "homebrew", sizeof("homebrew"));
  npdm.program_id = EMULATOR_HOMEBREW_PROGRAM_ID;

  Arena scratch;
  if (!arena_create(&scratch, EMULATOR_HOMEBREW_ARENA_BYTES)) {
    return ERR(RESULT_OUT_OF_MEMORY, "emulator_load_nro: loader arena");
  }
  const Process_Bootstrap_Params params = {
      .exefs = NULL,
      .single_module = &image,
      .npdm = &npdm,
      .vmm = emulator->vmm,
      .pages = &emulator->pages,
      .scratch = &scratch,
      .aslr_seed = aslr_seed,
  };
  err = process_bootstrap(&params, &emulator->process);
  arena_destroy(&scratch);
  if (!error_is_ok(err)) {
    drop_guest_pages(emulator);
    return err;
  }
  return finish_load(emulator, nro_source, true);
}

Error emulator_load(Emulator* emulator, const Byte_Source* source, uint64_t aslr_seed) {
  if (!emulator || !source) return ERR(RESULT_INVALID_ARGUMENT, "emulator_load: NULL argument");
  uint8_t magic[4] = {0};
  if (source->size >= NRO_HEADER_END && error_is_ok(byte_source_read(source, NRO_HEADER_OFFSET, magic, sizeof(magic))) &&
      memcmp(magic, "NRO0", sizeof(magic)) == 0) {
    return emulator_load_nro(emulator, source, aslr_seed);
  }
  return emulator_load_program(emulator, source, aslr_seed);
}

void emulator_unload_program(Emulator* emulator) {
  if (!emulator || !emulator->program_loaded) return;
  gpu_thread_drain(&emulator->gpu_thread); /* queued work names this process's memory */
  raster3d_process_ended(&emulator->renderer);
  network_process_ended(&emulator->network, emulator->scheduler.ticks);
  const Thread_Env env = {emulator->cpu_backend, emulator->vmm, &emulator->process.tls, &emulator->hle};
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    Sched_Thread* t = &emulator->scheduler.threads[i];
    if (t->state != THREAD_STATE_FREE && t->owns_cpu_state) thread_destroy(&env, &t->thread);
  }
  scheduler_init(&emulator->scheduler, emulator->cpu_backend, emulator->vmm);
  scheduler_adopt_settings(emulator);
  /* Transfer memory still lent at exit: the heap gets its pages back
   * read-write, so teardown can release them. */
  for (uint32_t i = 0; i < TRANSFER_MEMORY_POOL_CAPACITY; i++) {
    const Kernel_Transfer_Memory* tmem = &emulator->transfer_memory.objects[i];
    if (tmem->references) (void)vmm_reprotect(emulator->vmm, tmem->address, tmem->size, VMM_PERM_RW);
  }
  /* Before the teardown, which takes the heap's pages off used_bytes. */
  clear_guest_ram(emulator);
  process_teardown(&emulator->process, emulator->vmm, &emulator->pages);
  page_allocator_reset(&emulator->pages);
  reset_process_services(emulator); /* shared-memory pages went with the reset */
  ipc_session_pool_init(&emulator->sessions); /* every session belonged to the process */
  emulator->romfs = NULL;
  release_content_arena(emulator);
  release_mods_arena(emulator);
  memset(&emulator->content, 0, sizeof(emulator->content));
  emulator->content_node = RAMFS_NO_NODE;
  emulator->is_homebrew = false;
  emulator->program_loaded = false;
#ifdef SWITCH_CPU_BACKEND_JIT
  jit_hot_set_code(0, 0);
  jit_process_ended();
#endif
  const Error backend_err = use_backend(emulator, emulator->base_backend);
  if (!error_is_ok(backend_err)) log_warn("[emulator] %s; keeping %s", backend_err.message, emulator->cpu_backend->name);
}

#define EMULATOR_GPU_FRAME_TICKS (SCHEDULER_TIMER_HZ / 60u) /* one 60 Hz frame of virtual time */
/* How far the async GPU may trail the guest, in virtual time. One frame
 * serialized Super Mario Odyssey's gameplay: its GPU thread needs ~40 ms
 * a frame, so guest and GPU work alternated (15 fps, both threads part
 * idle). Measured (browser, 2 x 20 s): 1 frame 14.9-15.3 fps, 2 17.4-20.3,
 * 3 19.2-21.3, 4 20.6-21.2. Games whose GPU keeps up never reach the
 * bound. Five since 2026-12-02. On the M1, Tears of the Kingdom at Gerudo
 * Town at 3 frames ran 3.6-7.4 fps (5.9 on average) and fell to 90-95%
 * game speed; at 5 frames it ran 6.4-8.2 fps (7.4) at 99% or more, in
 * five of five pairs. Mario Kart's
 * race start, whose 100 ms semaphore timeout limits this
 * (docs/ASYNC_GPU.md), ran three cold starts at 5 frames on the M1
 * without a latency stall. Tuning: VOLAND_GPU_LATENCY_FRAMES=N (60 Hz
 * frames). */
#define EMULATOR_GPU_LATENCY_FRAMES 5u

static uint64_t gpu_max_latency_ticks(void) {
  static uint64_t ticks;
  if (!ticks) {
    const char *frames = getenv("VOLAND_GPU_LATENCY_FRAMES");
    const uint64_t n = frames ? strtoull(frames, NULL, 0) : 0;
    ticks = (n ? n : EMULATOR_GPU_LATENCY_FRAMES) * EMULATOR_GPU_FRAME_TICKS;
  }
  return ticks;
}

/* The devices the run loop drives between guest runs (§13, §14, §18), then
 * the next time one of them signals something. Slice mode runs it before
 * every slice; free-running mode on whichever core finds it due, under the
 * kernel lock (docs/PARALLEL.md "Free-running mode"). */
static void report_stream(Emulator* emulator);
static void watch_word(Emulator* emulator, uint32_t ran);
static void apply_dock_request(Emulator* emulator);
static const char *module_of(const Emulator *emulator, uint64_t pc, uint64_t *offset);

static void update_devices(Emulator* emulator) {
  /* GPU completions (§13) arrive at scheduler-tick cadence; the async
   * GPU stays within a frame of the guest's virtual time. */
  apply_dock_request(emulator);
  nvdrv_poll_completions(&emulator->nvdrv, &emulator->hle);
  nvdrv_bound_gpu_latency(&emulator->nvdrv, emulator->scheduler.ticks, gpu_max_latency_ticks());
  /* Controllers (§18): the input region into hid's shared memory. */
  const Memory_Layout* layout = layout_get();
  if (hid_update(&emulator->hid, &emulator->hle, layout ? (const void*)(uintptr_t)layout->input_region_base : NULL,
                 emulator->scheduler.ticks)) {
    Am_Controllers controllers;
    controllers.players = hid_players(&emulator->hid, &controllers.first_npad, &controllers.cancel_held);
    am_controller_available(&emulator->am, &emulator->hle, &controllers);
  }
  hid_publish_rumble(&emulator->hid, layout ? (void*)(uintptr_t)layout->input_region_base : NULL);
  nfp_update(&emulator->nfp, &emulator->hle); /* amiibo put on or taken off the reader */
  /* Wireless play (§20): other consoles' messages, between network calls too. */
  network_update(&emulator->network, &emulator->hle, emulator->scheduler.ticks);
  /* Display (§13): vsync composites queued buffers into the §6 slots. */
  vi_update(&emulator->vi, &emulator->hle, emulator->scheduler.ticks);
  report_stream(emulator);
  watch_word(emulator, UINT32_MAX);
  run_cheats(emulator);
  /* Audio (§14): queued PCM / rendered frames into the ring at 48kHz of
   * virtual time. */
  audout_update(&emulator->audout, &emulator->hle, emulator->scheduler.ticks);
  if (emulator->audren) audren_update(emulator->audren, &emulator->hle, emulator->scheduler.ticks);
  /* Both play at once: summed, not one after the other (§14). */
  audio_ring_mix_flush((audout_live(&emulator->audout) ? AUDIO_RING_STREAM_BIT(AUDIO_RING_STREAM_AUDOUT) : 0u) |
                       (emulator->audren && audren_live(emulator->audren) ? AUDIO_RING_STREAM_BIT(AUDIO_RING_STREAM_RENDERER) : 0u));
  {
    const uint64_t vsync = vi_next_wake(&emulator->vi);
    const uint64_t audio = emulator->audren ? audren_next_wake(emulator->audren) : UINT64_MAX;
    const uint64_t decode = nvdrv_next_wake(&emulator->nvdrv);
    const uint64_t first = audio < vsync ? audio : vsync;
    emulator->scheduler.device_wake_at = decode < first ? decode : first;
  }
}

/* VOLAND_VS_CAPTURE_PROGRAM=0xADDR (diagnostics, the web build): the first
 * CPU-shaded draw of that vertex program logged as "[vscap] " lines of
 * EMULATOR_VSCAP_LINE_BYTES (vs_capture.h; joined they are a capture file
 * for platform/web/tools/vertex-vectors.mjs). */
#define EMULATOR_VSCAP_LINE_BYTES 400u
typedef struct Vscap_Lines {
  char line[EMULATOR_VSCAP_LINE_BYTES + 1u];
  size_t used;
} Vscap_Lines;

static void vscap_emit(void *user, const char *text, size_t length) {
  Vscap_Lines *v = (Vscap_Lines *)user;
  for (size_t i = 0; i < length; i++) {
    v->line[v->used++] = text[i];
    if (v->used == EMULATOR_VSCAP_LINE_BYTES) {
      v->line[v->used] = 0;
      log_warn("[vscap] %s", v->line);
      v->used = 0;
    }
  }
}

static void log_vertex_capture(void *user, const Sm_Program *program, const Sm_Env *env, const Sm_Thread *thread) {
  (void)user;
  static int64_t wanted = -2;
  if (wanted == -2) {
    const char *spec = getenv("VOLAND_VS_CAPTURE_PROGRAM");
    wanted = spec ? (int64_t)strtoull(spec, NULL, 0) : -1;
  }
  if (wanted < 0 || program->address != (uint64_t)wanted) return;
  wanted = -1; /* once */
  static Vscap_Lines lines;
  lines.used = 0;
  vs_capture_write(program, env, thread, vscap_emit, &lines);
  lines.line[lines.used] = 0;
  log_warn("[vscap] %s", lines.line);
  log_warn("[vscap-end]");
}

/* Diagnostics: what the GPU stream carried per record type, every
 * EMULATOR_STREAM_REPORT_FRAMES presented frames. */
#define EMULATOR_STREAM_REPORT_FRAMES 600u
#define EMULATOR_BYTES_PER_MIB (1024.0 * 1024.0)
static void report_stream(Emulator* emulator) {
  if (!emulator->gpu_stream_ready || emulator->vi.frames_presented < emulator->stream_report_frames) return;
  emulator->stream_report_frames = emulator->vi.frames_presented + EMULATOR_STREAM_REPORT_FRAMES;
  char line[512];
  int at = snprintf(line, sizeof(line), "[gpu] stream MiB per %u frames by record type:", EMULATOR_STREAM_REPORT_FRAMES);
  for (uint32_t t = 0; t < GPU_STREAM_TYPE_STATS && at > 0 && (size_t)at < sizeof(line); t++) {
    const uint64_t delta = emulator->gpu_stream.type_bytes[t] - emulator->stream_type_reported[t];
    emulator->stream_type_reported[t] = emulator->gpu_stream.type_bytes[t];
    if (delta) at += snprintf(line + at, sizeof(line) - (size_t)at, " %u:%.1f", t, (double)delta / EMULATOR_BYTES_PER_MIB);
  }
  uint32_t surfaces_live = 0;
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) surfaces_live += emulator->renderer.gpu_surfaces[i].in_use;
  {
    uint64_t skips = 0;
    for (uint32_t c = 0; emulator->gpu_channels && c < NVDRV_MAX_CHANNELS; c++) skips += emulator->gpu_channels[c].conditional_skips;
    log_info("[gpu] conditional rendering skipped %llu draws and clears so far", (unsigned long long)skips);
  }
  log_info("[gpu] render targets: %u live of %u, %llu MiB (budget %llu MiB); %llu made, %llu dropped, %llu re-described",
           surfaces_live, RASTER_GPU_SURFACES, (unsigned long long)(emulator->renderer.gpu_surface_bytes >> 20),
           (unsigned long long)(emulator->renderer.gpu_surface_budget >> 20),
           (unsigned long long)emulator->renderer.gpu_stats.surfaces, (unsigned long long)emulator->renderer.gpu_stats.surface_drops,
           (unsigned long long)emulator->renderer.gpu_stats.surface_carries);
  {
    const Gpu_Mirror_Stats *m = gpu_mirror_stats(), *mw = &emulator->mirror_stats_reported;
    log_info("[gpu] compute mirrors: %llu made, %llu destroyed (%llu for room, with %llu written pages); pages %llu hashed, %llu uploaded, %llu taken, %llu returned, "
             "%llu carried over, %llu brought up to date for draws",
             (unsigned long long)(m->created - mw->created), (unsigned long long)(m->destroyed - mw->destroyed),
             (unsigned long long)(m->evicted - mw->evicted), (unsigned long long)(m->pages_lost - mw->pages_lost),
             (unsigned long long)(m->pages_hashed - mw->pages_hashed),
             (unsigned long long)(m->pages_uploaded - mw->pages_uploaded),
             (unsigned long long)(m->pages_taken - mw->pages_taken),
             (unsigned long long)(m->pages_returned - mw->pages_returned),
             (unsigned long long)(m->pages_carried - mw->pages_carried),
             (unsigned long long)(m->pages_refreshed - mw->pages_refreshed));
    emulator->mirror_stats_reported = *m;
  }
  log_info("%s; frames queued %llu, dropped %llu, presented %llu", line,
           (unsigned long long)emulator->vi.frames_queued, (unsigned long long)emulator->vi.frames_dropped,
           (unsigned long long)emulator->vi.frames_presented);
  const Raster3d_Gpu_Stats *now = &emulator->renderer.gpu_stats;
  const Raster3d_Gpu_Stats *was = &emulator->stream_stats_reported;
  const double mib = EMULATOR_BYTES_PER_MIB;
  log_info("[gpu] stream instances: %llu records made %llu more instances; one instance a record for a vertex stream %llu, otherwise %llu",
           (unsigned long long)(now->merged_draws - was->merged_draws),
           (unsigned long long)(now->merged_instances - was->merged_instances),
           (unsigned long long)(now->merge_refused_stream - was->merge_refused_stream),
           (unsigned long long)(now->merge_refused_other - was->merge_refused_other));
  if (now->stream_out_dispatches != was->stream_out_dispatches || now->stream_out_cpu[0] != was->stream_out_cpu[0] ||
      now->stream_out_cpu[1] != was->stream_out_cpu[1] || now->stream_out_cpu[2] != was->stream_out_cpu[2] ||
      now->stream_out_cpu[3] != was->stream_out_cpu[3] || now->stream_out_cpu[4] != was->stream_out_cpu[4] ||
      now->stream_out_cpu[5] != was->stream_out_cpu[5])
    log_info("[gpu] stream output: %llu draws on the GPU; on the CPU for their primitives %llu, program %llu, buffers %llu, vertex "
             "pool %llu, first time %llu, readers %llu; pages the guest changed %llu, loaded without the vertices %llu, stale streams %llu",
             (unsigned long long)(now->stream_out_dispatches - was->stream_out_dispatches),
             (unsigned long long)(now->stream_out_cpu[0] - was->stream_out_cpu[0]),
             (unsigned long long)(now->stream_out_cpu[1] - was->stream_out_cpu[1]),
             (unsigned long long)(now->stream_out_cpu[2] - was->stream_out_cpu[2]),
             (unsigned long long)(now->stream_out_cpu[3] - was->stream_out_cpu[3]),
             (unsigned long long)(now->stream_out_cpu[4] - was->stream_out_cpu[4]),
             (unsigned long long)(now->stream_out_cpu[5] - was->stream_out_cpu[5]),
             (unsigned long long)(now->stream_out_pages_changed - was->stream_out_pages_changed),
             (unsigned long long)(now->stream_out_pages_lost - was->stream_out_pages_lost),
             (unsigned long long)(now->stream_out_stale - was->stream_out_stale));
  log_info("[gpu] stream detail (MiB): textures %llu uploads %.1f (hashed new %llu unsampled %llu changed %llu "
           "periodic %llu forced %llu stripes %llu), surfaces %.1f; draw data %.1f pulled %.1f vertices %.1f indices %.1f (pooled %.1f); "
           "pool %.1f written %.1f reused; surfaces created %llu, draws %llu, vertices on the CPU: topology %llu bindless %llu globals %llu "
           "small %llu window %llu; textures sampler %llu, shader-filtered: integer %llu cube %llu padded %llu "
           "format %llu wrap %llu past 16 %llu; vertex pages %llu (changed %llu, new %llu); vertex pool %llu streams, %.1f MiB "
           "uploaded, %llu chunks loaded, %llu read from runs of slots; inline streams: crossing %llu (%.1f MiB) mirror %llu other %llu; fast index draws %llu; cbufs read %.1f MiB (texture slot %.1f, already held %.1f); storage buffers held %.1f MiB; readbacks %llu (%.1f MiB, %llu failed); targets in rows %llu (waited for %llu, dropped %llu); for CPU compute %llu (waited for %llu, dropped %llu); small targets asked for %llu, written back %llu, dropped %llu, waited for %llu",
           (unsigned long long)(now->texture_uploads - was->texture_uploads),
           (double)(now->upload_bytes - was->upload_bytes - (now->surface_upload_bytes - was->surface_upload_bytes)) / mib,
           (unsigned long long)(now->hashed_new - was->hashed_new),
           (unsigned long long)(now->hashed_unsampled - was->hashed_unsampled),
           (unsigned long long)(now->hashed_changed - was->hashed_changed),
           (unsigned long long)(now->hashed_periodic - was->hashed_periodic),
           (unsigned long long)(now->hashed_forced - was->hashed_forced),
           (unsigned long long)(now->hashed_stripes - was->hashed_stripes),
           (double)(now->surface_upload_bytes - was->surface_upload_bytes) / mib,
           (double)(now->draw_data_bytes - was->draw_data_bytes) / mib, (double)(now->pulled_bytes - was->pulled_bytes) / mib,
           (double)(now->vertex_bytes - was->vertex_bytes) / mib, (double)(now->index_bytes - was->index_bytes) / mib,
           (double)(now->pooled_index_bytes - was->pooled_index_bytes) / mib,
           (double)(now->pool_bytes - was->pool_bytes) / mib, (double)(now->pool_reused_bytes - was->pool_reused_bytes) / mib,
           (unsigned long long)(now->surfaces - was->surfaces), (unsigned long long)(now->draws - was->draws),
           (unsigned long long)(now->cpu_vs_topology - was->cpu_vs_topology),
           (unsigned long long)(now->cpu_vs_bindless - was->cpu_vs_bindless),
           (unsigned long long)(now->cpu_vs_globals - was->cpu_vs_globals),
           (unsigned long long)(now->cpu_vs_small - was->cpu_vs_small),
           (unsigned long long)(now->cpu_vs_window - was->cpu_vs_window),
           (unsigned long long)(now->tex_hw - was->tex_hw),
           (unsigned long long)(now->tex_sw_int - was->tex_sw_int), (unsigned long long)(now->tex_sw_cube - was->tex_sw_cube),
           (unsigned long long)(now->tex_sw_padded - was->tex_sw_padded),
           (unsigned long long)(now->tex_sw_format - was->tex_sw_format),
           (unsigned long long)(now->tex_sw_wrap - was->tex_sw_wrap), (unsigned long long)(now->tex_sw_more - was->tex_sw_more),
           (unsigned long long)(now->vertex_pages - was->vertex_pages),
           (unsigned long long)(now->vertex_pages_changed - was->vertex_pages_changed),
           (unsigned long long)(now->vertex_pages_new - was->vertex_pages_new),
           (unsigned long long)(now->vpool_streams - was->vpool_streams),
           (double)(now->vpool_upload_bytes - was->vpool_upload_bytes) / mib,
           (unsigned long long)(now->vpool_chunk_loads - was->vpool_chunk_loads),
           (unsigned long long)(now->vpool_runs - was->vpool_runs),
           (unsigned long long)(now->inline_crossing - was->inline_crossing),
           (double)(now->inline_crossing_bytes - was->inline_crossing_bytes) / mib,
           (unsigned long long)(now->inline_mirror - was->inline_mirror),
           (unsigned long long)(now->inline_other - was->inline_other),
           (unsigned long long)(now->fast_index_draws - was->fast_index_draws),
           (double)(now->cbuf_read_bytes - was->cbuf_read_bytes) / mib,
           (double)(now->cbuf_texture_slot_bytes - was->cbuf_texture_slot_bytes) / mib,
           (double)(now->cbuf_held_bytes - was->cbuf_held_bytes) / mib,
           (double)(now->globals_held_bytes - was->globals_held_bytes) / mib,
           (unsigned long long)(now->readbacks - was->readbacks), (double)(now->readback_bytes - was->readback_bytes) / mib,
           (unsigned long long)(now->readback_failures - was->readback_failures),
           (unsigned long long)(now->rows_read - was->rows_read),
           (unsigned long long)(now->rows_waited - was->rows_waited),
           (unsigned long long)(now->rows_dropped - was->rows_dropped),
           (unsigned long long)(now->compute_read - was->compute_read),
           (unsigned long long)(now->compute_waited - was->compute_waited),
           (unsigned long long)(now->compute_dropped - was->compute_dropped),
           (unsigned long long)(now->small_asked - was->small_asked), (unsigned long long)(now->small_landed - was->small_landed),
           (unsigned long long)(now->small_dropped - was->small_dropped), (unsigned long long)(now->small_waited - was->small_waited));
  emulator->stream_stats_reported = *now;
}

/* VOLAND_WATCH_WORD=SPEC[,SPEC...] (diagnostics; ?env= in the browser), each
 * SPEC a GVA or MODULE+0xOFFSET: the 8 guest bytes there, read at every
 * device update (before every slice in slice mode); each change is logged
 * with every thread that may have run since - who overwrote a word (Tears
 * of the Kingdom's frame object, docs in the LOG). ASLR shifts the heap
 * with the code, so a heap address keeps its offset from the main module
 * across boots. */
#define WATCH_WORD_MAX 4u
#define WATCH_WORD_LOG_LIMIT 64u
static uint64_t watch_word_address(const Emulator* emulator, const char* spec, size_t length) {
  const char* plus = memchr(spec, '+', length);
  const uint64_t value = strtoull(plus ? plus + 1 : spec, NULL, 0);
  if (!plus) return value;
  for (uint32_t m = 0; m < emulator->process.module_count; m++) {
    const Process_Module* mod = &emulator->process.modules[m];
    if (strlen(mod->name) == (size_t)(plus - spec) && !strncmp(mod->name, spec, (size_t)(plus - spec))) {
      return mod->base_gva + value;
    }
  }
  return 0; /* no such module */
}

/* Guest physical address of a mapped gva, or UINT64_MAX. */
static uint64_t watch_word_physical(Emulator* emulator, uint64_t gva) {
  void* host = NULL;
  vmm_borrow_scope_begin(emulator->vmm);
  const bool mapped = error_is_ok(vmm_guest_to_host(emulator->vmm, gva, 1, VMM_PERM_R, &host));
  vmm_borrow_scope_end(emulator->vmm);
  return mapped ? (uint64_t)((uintptr_t)host - (uintptr_t)layout_get()->guest_ram_base) : UINT64_MAX;
}

#define WATCH_WORD_REGS_PER_LINE 8u
#define WATCH_WORD_LINE_BYTES 320u
static void watch_word_registers(Emulator* emulator, const CPU_Register_File* rf) {
  const uint32_t count = (uint32_t)(sizeof(rf->x) / sizeof(rf->x[0]));
  for (uint32_t r = 0; r < count; r += WATCH_WORD_REGS_PER_LINE) {
    char line[WATCH_WORD_LINE_BYTES];
    int at = 0;
    for (uint32_t k = r; k < r + WATCH_WORD_REGS_PER_LINE && k < count && at < (int)sizeof(line); k++) {
      const uint64_t pa = watch_word_physical(emulator, rf->x[k]);
      at += snprintf(line + at, sizeof(line) - (size_t)at, pa == UINT64_MAX ? " %llx" : " %llx@%llx",
                     (unsigned long long)rf->x[k], (unsigned long long)pa);
    }
    log_warn("[watch]     x%u:%s", r, line);
  }
}

/* `ran`: the thread whose run just ended, or UINT32_MAX. */
/* Code addresses on a thread's stack: its callers - candidates, some
 * stale - where x29/x30 are scratch (Tears of the Kingdom's decompressor). */
#define STACK_SCAN_WORDS 512u
#define STACK_SCAN_HITS 16u
static void log_code_on_stack(Emulator* emulator, uint64_t sp, const char* tag) {
  uint32_t found = 0;
  for (uint32_t w = 0; w < STACK_SCAN_WORDS && found < STACK_SCAN_HITS; w++) {
    uint64_t word = 0, offset = 0;
    if (!error_is_ok(vmm_read64(emulator->vmm, sp + w * sizeof(word), &word))) break;
    const char* module = module_of(emulator, word, &offset);
    if (module[0] == '?') continue;
    found++;
    log_warn("[%s]     stack+0x%03x %s+0x%llx", tag, w * (uint32_t)sizeof(word), module, (unsigned long long)offset);
  }
}

static void watch_word(Emulator* emulator, uint32_t ran) {
  static int parsed;
  static uint64_t gva[WATCH_WORD_MAX], last[WATCH_WORD_MAX];
  static bool have[WATCH_WORD_MAX];
  static uint32_t count, logged;
  if (!emulator->program_loaded) return; /* MODULE+ needs the modules */
  if (!parsed) {
    parsed = 1;
    const char* spec = getenv("VOLAND_WATCH_WORD");
    while (spec && *spec && count < WATCH_WORD_MAX) {
      const size_t length = strcspn(spec, ",");
      gva[count] = watch_word_address(emulator, spec, length);
      if (gva[count]) log_warn("[watch] watching the 8 bytes at %llx", (unsigned long long)gva[count++]);
      spec += length + (spec[length] == ',');
    }
  }
  for (uint32_t w = 0; w < count && logged < WATCH_WORD_LOG_LIMIT; w++) {
    uint64_t value = 0;
    if (!error_is_ok(vmm_read64(emulator->vmm, gva[w], &value))) continue;
    if (have[w] && value == last[w]) continue;
    logged++;
    log_warn("[watch] %llx (pa %llx): %016llx -> %016llx at tick %llu", (unsigned long long)gva[w],
             (unsigned long long)watch_word_physical(emulator, gva[w]), (unsigned long long)last[w],
             (unsigned long long)value, (unsigned long long)emulator->scheduler.ticks);
    for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS && have[w]; i++) {
      const Sched_Thread* th = &emulator->scheduler.threads[i];
      if ((th->state != THREAD_STATE_RUNNABLE && i != ran) || !th->thread.cpu_state) continue;
      uint64_t offset = 0;
      const uint64_t pc = emulator->cpu_backend->get_pc(th->thread.cpu_state);
      const char* module = module_of(emulator, pc, &offset);
      const CPU_Register_File* rf = emulator->cpu_backend->get_register_file(th->thread.cpu_state);
      uint64_t lr_offset = 0;
      const char* lr_module = module_of(emulator, rf->x[30], &lr_offset);
      log_warn("[watch]   thread %llu (handle 0x%x, last core %u%s) at %s+0x%llx, lr %s+0x%llx",
               (unsigned long long)th->thread_id, th->handle, th->last_core,
               i == ran ? ", its run just ended" : th->on_core ? ", running" : "", module, (unsigned long long)offset,
               lr_module, (unsigned long long)lr_offset);
      watch_word_registers(emulator, rf);
      log_code_on_stack(emulator, rf->sp, "watch");
    }
    last[w] = value;
    have[w] = true;
  }
}

static void update_devices_hook(void* emulator) { update_devices((Emulator*)emulator); }
static void watch_word_hook(void* emulator, uint32_t thread) { watch_word((Emulator*)emulator, thread); }

static Emulator_Status status_of(Emulator* emulator, Scheduler_Status tick) {
  switch (tick) {
  case SCHEDULER_RAN: return EMULATOR_RUNNING;
  case SCHEDULER_IDLE: return EMULATOR_IDLE;
  case SCHEDULER_EXITED: return emulator->is_homebrew && chain_load(emulator) ? EMULATOR_RUNNING : EMULATOR_EXITED;
  case SCHEDULER_CRASHED: return EMULATOR_CRASHED;
  default: return EMULATOR_DEADLOCK;
  }
}

static uint64_t host_now_ns(void);

/* Wall-clock pacing (emulator.h): move virtual time up to wall time. Runs
 * only while no guest code does (before a slice or a burst). */
/* How far idle jumps may run ahead of wall time under pacing: about a
 * quarter of a 60 Hz frame, so a due vsync is not held back needlessly. */
#define EMULATOR_PACING_LEAD_MS 4u

static void pace(Emulator* emulator) {
  Scheduler* sched = &emulator->scheduler;
  if (!emulator->pacing) {
    sched->time_limit = SCHEDULER_WAIT_FOREVER;
    return;
  }
  const uint64_t now = host_now_ns();
  if (!emulator->pacing_origin_ns) {
    emulator->pacing_origin_ns = now;
    emulator->pacing_origin_ticks = sched->ticks;
  }
  const uint64_t wall_ticks =
      emulator->pacing_origin_ticks + scheduler_ns_to_ticks(now - emulator->pacing_origin_ns);
  /* Idle jumps stop at the wall clock (plus a lead): host-side events
   * such as GPU fences arrive in wall time. */
  sched->time_limit = wall_ticks + scheduler_ns_to_ticks((uint64_t)EMULATOR_PACING_LEAD_MS * 1000000ull);
  if (wall_ticks <= sched->ticks) return; /* not behind */
  const uint64_t max_jump = scheduler_ns_to_ticks((uint64_t)EMULATOR_PACING_MAX_JUMP_MS * 1000000ull);
  uint64_t behind = wall_ticks - sched->ticks;
  if (behind > max_jump) { /* a stall: catch up the cap, forget the rest */
    behind = max_jump;
    emulator->pacing_origin_ns = now;
    emulator->pacing_origin_ticks = sched->ticks + behind;
    sched->time_limit = emulator->pacing_origin_ticks +
                        scheduler_ns_to_ticks((uint64_t)EMULATOR_PACING_LEAD_MS * 1000000ull);
  }
  sched->ticks += behind;
  emulator->paced_ticks += behind;
}

static void pace_hook(void* emulator) { pace((Emulator*)emulator); }

void emulator_set_pacing(Emulator* emulator, bool on) {
  if (!emulator) return;
  emulator->pacing = on;
  emulator->pacing_origin_ns = 0;
  if (!on) emulator->scheduler.time_limit = SCHEDULER_WAIT_FOREVER;
}

void emulator_pacing_resync(Emulator* emulator) {
  if (emulator) emulator->pacing_origin_ns = 0;
}

/* Asynchronous GPU: while no guest thread can run and the GPU thread has
 * work, the guest is waiting for it (a fence, a present) - wait in host
 * time instead of letting virtual time jump past it. Synchronously the
 * GPU's work took no virtual time either. */
#define EMULATOR_GPU_WAIT_NS 1000000ull

static void wait_for_gpu(Emulator* emulator) {
  Gpu_Thread* gpu = &emulator->gpu_thread;
  /* Parallel slice mode checks between slices, with every core parked;
   * free-running cores take their own idle steps. */
  if (!gpu_thread_async(gpu) || (emulator->parallel && emulator->free_running)) return;
  while (scheduler_pick(&emulator->scheduler) < 0 && gpu_thread_busy(gpu)) {
    gpu_thread_wait(gpu, gpu_thread_progress(gpu), EMULATOR_GPU_WAIT_NS);
    update_devices(emulator);
  }
}

/* Diagnostics: VOLAND_BUDGET_JITTER=SEED scales each slice's budget by a
 * pseudo-random 1/2..3/2 (deterministic per seed) - other interleavings
 * of the guest threads in serial mode. */
static uint64_t jitter_budget(uint64_t budget) {
  static int parsed;
  static uint64_t state;
  if (!parsed) {
    parsed = 1;
    const char *seed = getenv("VOLAND_BUDGET_JITTER");
    state = seed ? strtoull(seed, NULL, 0) * 0x9E3779B97F4A7C15ull | 1u : 0;
  }
  if (!state) return budget;
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return budget / 2u + state % (budget + 1u);
}

Emulator_Status emulator_run_slice(Emulator* emulator, uint64_t cycle_budget) {
  SWITCH_ASSERT_ALWAYS(emulator != NULL, "emulator_run_slice: emulator is NULL");
  if (!emulator->program_loaded) return EMULATOR_NOT_LOADED;
  cycle_budget = jitter_budget(cycle_budget);
  CPU_ExitReason reason = CPU_EXIT_CYCLES_ELAPSED;
  pace(emulator);
  update_devices(emulator);
  wait_for_gpu(emulator);
  const Scheduler_Status tick = emulator->parallel
                                    ? parallel_tick(emulator->parallel, cycle_budget)
                                    : scheduler_tick(&emulator->scheduler, emulator->cpu_backend, cycle_budget, &reason);
  return status_of(emulator, tick);
}

#define EMULATOR_NS_PER_MS 1000000ull
#define EMULATOR_NS_PER_US 1000ull
static uint64_t host_now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

Emulator_Status emulator_run_for(Emulator* emulator, uint64_t host_ms, uint64_t cycle_budget) {
  SWITCH_ASSERT_ALWAYS(emulator != NULL, "emulator_run_for: emulator is NULL");
  if (!emulator->program_loaded) return EMULATOR_NOT_LOADED;
  if (emulator->parallel && emulator->free_running) {
    pace(emulator);
    update_devices(emulator);
    return status_of(emulator, parallel_run_for(emulator->parallel, host_ms * EMULATOR_NS_PER_MS, cycle_budget));
  }
  /* Slice mode: slices until the deadline or a stop. */
  const uint64_t deadline = host_now_ns() + host_ms * EMULATOR_NS_PER_MS;
  Emulator_Status status = EMULATOR_RUNNING;
  do {
    status = emulator_run_slice(emulator, cycle_budget);
  } while ((status == EMULATOR_RUNNING || status == EMULATOR_IDLE) && host_now_ns() < deadline);
  return status;
}

void emulator_set_free_running(Emulator* emulator, bool on) {
  if (!emulator) return;
  emulator->free_running = on;
}

void emulator_set_poll_coalescing(Emulator* emulator, bool on) {
  if (!emulator) return;
  emulator->no_poll_coalescing = !on;
  emulator->scheduler.poll_coalescing = on;
}

void emulator_mods_bind(Emulator* emulator, Mod_Read_Fn read, void* user) {
  if (emulator) mod_set_bind(&emulator->mods, read, user);
}

void emulator_mods_clear(Emulator* emulator) {
  if (emulator) mod_set_clear(&emulator->mods);
}

Error emulator_mods_add(Emulator* emulator, const char* path, uint64_t size, uint32_t id) {
  if (!emulator) return ERR(RESULT_INVALID_ARGUMENT, "emulator_mods_add: NULL");
  return mod_set_add(&emulator->mods, path, size, id);
}

void emulator_cheat_set_enabled(Emulator* emulator, uint32_t index, bool enabled) {
  if (emulator && index < emulator->cheats.count) emulator->cheats.entries[index].enabled = enabled;
}

void emulator_set_pin_ideal_cores(Emulator* emulator, bool on) {
  if (!emulator) return;
  emulator->pin_ideal_cores = on;
  emulator->scheduler.pin_ideal = on;
}

void emulator_set_free_placement(Emulator* emulator, bool on) {
  if (!emulator) return;
  emulator->free_placement = on;
  emulator->scheduler.free_placement = on;
}

void emulator_set_cpu_percent(Emulator* emulator, uint32_t percent) {
  if (!emulator) return;
  emulator->cpu_percent = percent;
  scheduler_set_cpu_percent(&emulator->scheduler, percent);
  log_info("[emulator] virtual CPU at %u%% of 1.02 GHz", emulator->scheduler.cpu_percent);
}

#ifdef SWITCH_CPU_BACKEND_JIT
/* The JIT's compile costs since the last parallel report (all threads). */
static void report_jit(void) {
  static Jit_Stats last;
  const Jit_Stats now = *jit_stats();
  const double ms = 1e6;
  const uint64_t switches = now.switch_regions - last.switch_regions;
  log_info("[parallel] jit: %llu regions compiled (%llu again, %llu inside others, %llu with a switch of %.0f targets, %llu failed), %llu evicted, %llu interpreted / %llu compiled block runs; "
           "codegen %.0f ms, compile-lock wait %.0f ms, %llu sync installs %.0f ms; "
           "%llu direct SIMD&FP calls (%llu with FPCR != 0, %llu with IXC clear), last FPCR %llx",
           (unsigned long long)(now.blocks_compiled - last.blocks_compiled),
           (unsigned long long)(now.recompiles - last.recompiles), (unsigned long long)(now.inner_entries - last.inner_entries),
           (unsigned long long)switches, switches ? (double)(now.switch_targets - last.switch_targets) / (double)switches : 0.0,
           (unsigned long long)(now.compile_failures - last.compile_failures), (unsigned long long)(now.evictions - last.evictions),
           (unsigned long long)(now.interpreted_blocks - last.interpreted_blocks),
           (unsigned long long)(now.block_entries - last.block_entries), (double)(now.codegen_ns - last.codegen_ns) / ms,
           (double)(now.compile_lock_ns - last.compile_lock_ns) / ms,
           (unsigned long long)(now.sync_installs - last.sync_installs),
           (double)(now.sync_install_ns - last.sync_install_ns) / ms,
           (unsigned long long)(now.direct_simd - last.direct_simd),
           (unsigned long long)(now.simd_fpcr_nonzero - last.simd_fpcr_nonzero),
           (unsigned long long)(now.simd_ixc_clear - last.simd_ixc_clear), (unsigned long long)now.last_fpcr);
  last = now;
}
#endif

uint32_t emulator_set_host_cores(Emulator* emulator, uint32_t cores) {
  if (!emulator) return 0;
  gpu_thread_drain(&emulator->gpu_thread);
  if (cores > PARALLEL_MAX_CORES) cores = PARALLEL_MAX_CORES;
  if (emulator->parallel && parallel_core_count(emulator->parallel) == cores) return cores;
  if (emulator->parallel) {
    parallel_destroy(emulator->parallel);
    emulator->parallel = NULL;
    emulator->scheduler.parallel = NULL;
    cpu_set_multicore(false);
  }
  if (cores == 0) return 0;
  if (!parallel_supported() || !emulator->cpu_backend->supports_multicore) {
    /* e.g. a JIT whose compiled code lives in one host thread's table. */
    log_warn("[emulator] parallel guest threads unavailable (%s); staying serial", emulator->cpu_backend->name);
    return 0;
  }
#ifdef __EMSCRIPTEN__
  /* Every host thread comes from the fixed pthread pool (§24): the pixel
   * workers give up as many as the cores take (never grow). */
  const uint32_t pixel_workers = WORKERS_MAX + 1u - cores - (gpu_thread_async(&emulator->gpu_thread) ? 1u : 0u);
  gpu_thread_lock(&emulator->gpu_thread); /* a draw queued since the drain may be using them */
  if (emulator->renderer.workers.count > pixel_workers) raster3d_set_workers(&emulator->renderer, pixel_workers);
  gpu_thread_unlock(&emulator->gpu_thread);
#endif
  emulator->parallel = parallel_create(&emulator->scheduler, emulator->cpu_backend, cores);
  if (!emulator->parallel) return 0;
  parallel_set_device_hook(emulator->parallel, update_devices_hook, emulator);
  parallel_set_pace_hook(emulator->parallel, pace_hook);
  /* A watched word is checked after every run too: a device update can
   * come too late to see who wrote it. */
  if (getenv("VOLAND_WATCH_WORD")) parallel_set_run_hook(emulator->parallel, watch_word_hook);
#ifdef SWITCH_CPU_BACKEND_JIT
  if (emulator->cpu_backend == &CPU_BACKEND_JIT || emulator->cpu_backend == &CPU_BACKEND_A32_JIT)
    parallel_set_report_hook(emulator->parallel, report_jit);
#endif
  cpu_set_multicore(parallel_core_count(emulator->parallel) >= 2u);
  return parallel_core_count(emulator->parallel);
}

CPU_ExitReason emulator_run(Emulator* emulator, uint64_t cycle_budget) {
  SWITCH_ASSERT_ALWAYS(emulator != NULL, "emulator_run: emulator is NULL");
  if (!emulator->program_loaded) return emulator->cpu_backend->run(emulator->cpu_state, cycle_budget);
  CPU_ExitReason reason = CPU_EXIT_HALT;
  if (scheduler_tick(&emulator->scheduler, emulator->cpu_backend, cycle_budget, &reason) != SCHEDULER_RAN) {
    return CPU_EXIT_HALT;
  }
  return reason;
}

static Error sd_result(uint32_t rc, const char *what) {
  return rc ? ERR(rc == FS_RESULT_USABLE_SPACE_NOT_ENOUGH || rc == FS_RESULT_ALLOCATION_TABLE_FULL ? RESULT_OUT_OF_MEMORY : RESULT_INVALID_ARGUMENT, what) : OK;
}

/* Host paths (§15): "/..." is the SD card; "save:SS:<128 hex>/..." is
 * the save with space SS and that SaveDataAttribute (created when
 * `create`). `*rest` is the path inside the chosen root. */
#define SAVE_PATH_PREFIX "save:"
#define SAVE_PATH_PREFIX_BYTES 5u
#define SAVE_PATH_HEADER_BYTES (SAVE_PATH_PREFIX_BYTES + 3u + 2u * FS_SAVE_ATTRIBUTE_BYTES) /* "save:SS:" + key */

static int hex_digit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static bool parse_hex_bytes(const char* text, uint8_t* out, size_t count) {
  for (size_t i = 0; i < count; i++) {
    const int hi = hex_digit(text[2u * i]), lo = hex_digit(text[2u * i + 1u]);
    if (hi < 0 || lo < 0) return false;
    out[i] = (uint8_t)((hi << 4) | lo);
  }
  return true;
}

#define COMMIT_PATH_PREFIX "commit:"
#define COMMIT_PATH_PREFIX_BYTES 7u

static uint32_t host_root(Emulator* emulator, const char* path, bool create, uint32_t* root, const char** rest) {
  if (strncmp(path, COMMIT_PATH_PREFIX, COMMIT_PATH_PREFIX_BYTES) == 0) { /* committed save archives (read-only use) */
    if (emulator->fs.committed_root == RAMFS_NO_NODE) return FS_RESULT_TARGET_NOT_FOUND;
    *root = emulator->fs.committed_root;
    *rest = path[COMMIT_PATH_PREFIX_BYTES] ? path + COMMIT_PATH_PREFIX_BYTES : "/";
    return 0;
  }
  if (strncmp(path, SAVE_PATH_PREFIX, SAVE_PATH_PREFIX_BYTES) != 0) {
    *root = emulator->fs.sd_root;
    *rest = path;
    return 0;
  }
  uint8_t space = 0;
  uint8_t key[FS_SAVE_ATTRIBUTE_BYTES];
  const char* p = path + SAVE_PATH_PREFIX_BYTES;
  if (strlen(path) < SAVE_PATH_HEADER_BYTES || !parse_hex_bytes(p, &space, 1) || p[2] != ':' ||
      !parse_hex_bytes(p + 3, key, sizeof(key)) || (path[SAVE_PATH_HEADER_BYTES] != '/' && path[SAVE_PATH_HEADER_BYTES]))
    return FS_RESULT_PATH_NOT_FOUND;
  *rest = path[SAVE_PATH_HEADER_BYTES] ? path + SAVE_PATH_HEADER_BYTES : "/";
  return fs_save_root(&emulator->fs, space, key, create, root);
}

/* mkdir -p: every prefix ending at a '/', then the whole path. */
static uint32_t create_directories(Emulator* emulator, uint32_t root, const char* path) {
  char partial[FS_MAX_PATH_BYTES];
  const size_t length = strlen(path);
  if (length >= sizeof(partial)) return FS_RESULT_PATH_NOT_FOUND;
  for (size_t i = 1; i <= length; i++) {
    if (i < length && path[i] != '/') continue;
    memcpy(partial, path, i);
    partial[i] = '\0';
    const uint32_t rc = ramfs_create_directory(&emulator->ramfs, root, partial);
    if (rc && rc != FS_RESULT_PATH_ALREADY_EXISTS) return rc;
  }
  return 0;
}

Error emulator_sd_card_create_directory(Emulator* emulator, const char* path) {
  if (!emulator || !path || !emulator->ramfs_ready) return ERR(RESULT_INVALID_ARGUMENT, "sd card unavailable");
  uint32_t root = 0;
  const char* rest = NULL;
  uint32_t rc = host_root(emulator, path, true, &root, &rest);
  if (!rc && strcmp(rest, "/") != 0) rc = create_directories(emulator, root, rest);
  return rc ? sd_result(rc, "sd card: create directory failed") : OK;
}

Error emulator_sd_card_clear(Emulator* emulator) {
  if (!emulator || !emulator->ramfs_ready) return ERR(RESULT_INVALID_ARGUMENT, "sd card unavailable");
  return sd_result(ramfs_delete_directory(&emulator->ramfs, emulator->fs.sd_root, "/", true, true),
                   "sd card: clear failed (a file is open)");
}

bool emulator_sd_card_has_room(const Emulator* emulator, const char* path, uint64_t size) {
  if (!emulator || !path || !emulator->ramfs_ready) return false;
  const Ramfs_Pool* pool = &emulator->ramfs;
  uint32_t node = 0;
  const uint64_t back = ramfs_lookup(pool, emulator->fs.sd_root, path, &node) == 0 ? pool->nodes[node].size : 0;
  return size <= back || size + EMULATOR_SAVE_RESERVE_BYTES <= ramfs_free_bytes(pool) + back;
}

Error emulator_sd_card_write_file(Emulator* emulator, const char* path, const void* data, uint64_t size) {
  if (!emulator || !path || !emulator->ramfs_ready) return ERR(RESULT_INVALID_ARGUMENT, "sd card unavailable");
  uint32_t root = 0;
  const char* rest = NULL;
  uint32_t rc = host_root(emulator, path, true, &root, &rest);
  if (rc) return sd_result(rc, "sd card: bad save path");
  const char* slash = strrchr(rest, '/');
  if (slash && slash != rest) {
    char parent[FS_MAX_PATH_BYTES];
    const size_t length = (size_t)(slash - rest);
    if (length >= sizeof(parent)) return ERR(RESULT_INVALID_ARGUMENT, "sd card path too long");
    memcpy(parent, rest, length);
    parent[length] = '\0';
    rc = create_directories(emulator, root, parent);
    if (rc) return sd_result(rc, "sd card: create directory failed");
  }
  (void)ramfs_delete_file(&emulator->ramfs, root, rest);
  rc = ramfs_create_file(&emulator->ramfs, root, rest, 0);
  uint32_t node = 0;
  if (!rc) rc = ramfs_lookup(&emulator->ramfs, root, rest, &node);
  if (!rc) rc = ramfs_write(&emulator->ramfs, node, 0, data, size);
  return sd_result(rc, "sd card: write failed");
}

bool emulator_text_request(const Emulator* emulator, Am_Text_Request* out) {
  if (!emulator) return false;
  const Am_Text_Request* t = am_text_request(&emulator->am);
  if (!t) return false;
  if (out) *out = *t;
  return true;
}

void emulator_text_respond(Emulator* emulator, const char* utf8, bool accepted) {
  if (emulator) am_text_respond(&emulator->am, &emulator->hle, utf8, accepted);
}

uint64_t emulator_sd_card_generation(const Emulator* emulator) {
  return emulator && emulator->ramfs_ready ? emulator->ramfs.generation : 0;
}

#define SD_MANIFEST_DEPTH 64u

/* Appends one manifest line per file under `root`, paths prefixed with
 * `prefix`; `skip` (a full path) is left out. */
static uint64_t manifest_tree(const Ramfs_Pool* pool, uint32_t root, const char* prefix, const char* skip, char* out,
                              uint64_t max, uint64_t need) {
  /* Depth-first with an explicit stack of directories. */
  uint32_t stack[SD_MANIFEST_DEPTH];
  size_t prefix_length[SD_MANIFEST_DEPTH];
  char path[FS_MAX_PATH_BYTES + SAVE_PATH_HEADER_BYTES];
  const size_t start = strlen(prefix);
  if (start >= sizeof(path)) return need;
  memcpy(path, prefix, start + 1u);
  uint32_t depth = 0;
  stack[depth] = pool->nodes[root].first_child;
  prefix_length[depth] = start;
  while (true) {
    const uint32_t node = stack[depth];
    if (node == RAMFS_NO_NODE) {
      if (depth == 0) break;
      depth--;
      path[prefix_length[depth]] = '\0';
      stack[depth] = pool->nodes[stack[depth]].next_sibling;
      continue;
    }
    const Ramfs_Node* n = &pool->nodes[node];
    const size_t base = prefix_length[depth];
    const size_t name_length = strlen(n->name);
    if (base + 1u + name_length >= sizeof(path)) {
      stack[depth] = n->next_sibling;
      continue;
    }
    path[base] = '/';
    memcpy(path + base + 1u, n->name, name_length + 1u);
    if (n->is_dir) {
      if (depth + 1u < SD_MANIFEST_DEPTH) {
        depth++;
        stack[depth] = n->first_child;
        prefix_length[depth] = base + 1u + name_length;
        continue;
      }
    } else if (!skip || strcmp(path, skip) != 0) {
      char line[sizeof(path) + 48];
      const int length = snprintf(line, sizeof(line), "%u %llu %s\n", n->version, (unsigned long long)n->size, path);
      if (length > 0) {
        if (out && need + (uint64_t)length <= max) memcpy(out + need, line, (size_t)length);
        need += (uint64_t)length;
      }
    }
    path[base] = '\0';
    stack[depth] = n->next_sibling;
  }
  return need;
}

uint64_t emulator_sd_card_manifest(const Emulator* emulator, char* out, uint64_t max) {
  if (!emulator || !emulator->ramfs_ready) return 0;
  uint64_t need = manifest_tree(&emulator->ramfs, emulator->fs.sd_root, "", emulator->program_path, out, max, 0);
  for (uint32_t i = 0; i < FS_MAX_SAVES; i++) {
    const Fs_Save* save = &emulator->fs.saves[i];
    if (!save->used) continue;
    char prefix[SAVE_PATH_HEADER_BYTES + 1u];
    int at = snprintf(prefix, sizeof(prefix), SAVE_PATH_PREFIX "%02x:", save->space);
    for (uint32_t b = 0; b < FS_SAVE_ATTRIBUTE_BYTES && at > 0; b++)
      at += snprintf(prefix + at, sizeof(prefix) - (size_t)at, "%02x", save->key[b]);
    need = manifest_tree(&emulator->ramfs, save->root, prefix, NULL, out, max, need);
  }
  return need;
}

uint64_t emulator_save_commits(const Emulator* emulator) {
  return emulator && emulator->ramfs_ready ? emulator->fs.save_commits : 0;
}

uint64_t emulator_save_committed_manifest(const Emulator* emulator, char* out, uint64_t max) {
  if (!emulator || !emulator->ramfs_ready || emulator->fs.committed_root == RAMFS_NO_NODE) return 0;
  return manifest_tree(&emulator->ramfs, emulator->fs.committed_root, COMMIT_PATH_PREFIX, NULL, out, max, 0);
}

/* "SS-<attribute hex>" -> its space and attribute. */
static bool parse_save_name(const char* name, uint8_t* space, uint8_t key[FS_SAVE_ATTRIBUTE_BYTES]) {
  return strlen(name) == FS_SAVE_NAME_BYTES - 1u && parse_hex_bytes(name, space, 1) && name[2] == '-' &&
         parse_hex_bytes(name + 3, key, FS_SAVE_ATTRIBUTE_BYTES);
}

Error emulator_save_restore_archive(Emulator* emulator, const char* name, const void* bytes, uint64_t size) {
  if (!emulator || !name || !emulator->ramfs_ready) return ERR(RESULT_INVALID_ARGUMENT, "saves unavailable");
  uint8_t space = 0; /* the save is created if new */
  uint8_t key[FS_SAVE_ATTRIBUTE_BYTES];
  if (!parse_save_name(name, &space, key))
    return ERR(RESULT_INVALID_ARGUMENT, "save archive: the name says which save it is, and must be the one it was written with");
  uint32_t root = 0;
  uint32_t rc = fs_save_root(&emulator->fs, space, key, true, &root);
  if (!rc) rc = save_archive_restore(&emulator->ramfs, root, (const uint8_t*)bytes, size);
  if (!rc) rc = fs_commit_save(&emulator->fs, root); /* what is stored is what is committed */
  return sd_result(rc, "save archive: restore failed");
}

int64_t emulator_sd_card_read_file(Emulator* emulator, const char* path, void* out, uint64_t max) {
  if (!emulator || !path || !emulator->ramfs_ready) return -1;
  uint32_t root = 0, node = 0;
  const char* rest = NULL;
  if (host_root(emulator, path, false, &root, &rest) != 0) return -1;
  if (ramfs_lookup(&emulator->ramfs, root, rest, &node) != 0 || emulator->ramfs.nodes[node].is_dir) return -1;
  const uint64_t size = emulator->ramfs.nodes[node].size;
  uint64_t read = 0;
  if (out && max) (void)ramfs_read(&emulator->ramfs, node, 0, out, size < max ? size : max, &read);
  return (int64_t)size;
}

void emulator_set_program_path(Emulator* emulator, const char* sd_path) {
  if (!emulator || !sd_path || !sd_path[0]) return;
  snprintf(emulator->program_path, sizeof(emulator->program_path), "%s%s", sd_path[0] == '/' ? "" : "/", sd_path);
}

void emulator_set_shared_font(Emulator* emulator, const uint8_t* ttf, uint32_t size) {
  if (!emulator) return;
  emulator->shared_font = ttf;
  emulator->shared_font_size = ttf ? size : 0;
  if (!emulator->program_loaded) {
    pl_init(&emulator->pl, &emulator->shared_memory, emulator->shared_font, emulator->shared_font_size);
  }
}

/* The ring is full: wait for the GPU worker to consume (bounded, so a
 * stalled consumer shows up as slowness rather than a hang in one wait). */
#define GPU_STREAM_WAIT_NS 20000000ll
#define NS_PER_MS 1000000.0
/* Host time spent in those waits (GPU and video streams), for perf counters. */
static uint64_t g_stream_wait_ns;

uint64_t emulator_stream_wait_ns(void) { return __atomic_load_n(&g_stream_wait_ns, __ATOMIC_RELAXED); }

/* Waits less than this apart are one blockage; one that lasts
 * STREAM_BLOCK_LOG_MS is logged (TOTK froze ~10 s at Lookout Landing with
 * a GPU-thread record that long: was it waiting on the GPU worker?). */
#define STREAM_BLOCK_GAP_MS 1.0
#define STREAM_BLOCK_LOG_MS 1000.0

static void gpu_stream_wait(void *user, volatile int32_t *word, int32_t expected) {
  (void)user;
#ifdef __EMSCRIPTEN__
  static _Thread_local double block_from, last_end;
  static _Thread_local bool block_logged;
  const double started = emscripten_get_now();
  if (started - last_end > STREAM_BLOCK_GAP_MS) {
    if (block_logged) log_warn("[gpu] the stream stayed full for %.0f ms (the GPU worker behind)", last_end - block_from);
    block_from = started;
    block_logged = false;
  }
  (void)__builtin_wasm_memory_atomic_wait32((int32_t *)word, expected, GPU_STREAM_WAIT_NS);
  last_end = emscripten_get_now();
  __atomic_fetch_add(&g_stream_wait_ns, (uint64_t)((last_end - started) * NS_PER_MS), __ATOMIC_RELAXED);
  if (!block_logged && last_end - block_from >= STREAM_BLOCK_LOG_MS) {
    block_logged = true;
    log_warn("[gpu] the stream has been full for %.0f ms (the GPU worker behind)", last_end - block_from);
  }
#else
  (void)word;
  (void)expected;
#endif
}

static const char *module_of(const Emulator *emulator, uint64_t pc, uint64_t *offset) {
  *offset = pc;
  for (uint32_t m = 0; m < emulator->process.module_count; m++) {
    const Process_Module *mod = &emulator->process.modules[m];
    if (pc >= mod->base_gva && pc < mod->base_gva + mod->image_size) {
      *offset = pc - mod->base_gva;
      return mod->name;
    }
  }
  return "?";
}

#define DUMP_BACKTRACE_DEPTH 24u
#define DUMP_WAIT_HANDLES 4u
/* AArch32 sp and lr in the register file, and how far up the stack to look. */
#define DUMP_A32_SP 13u
#define DUMP_A32_LR 14u
#define DUMP_A32_STACK_WORDS 256u

/* The busiest SVCs since the last dump. */
#define DUMP_SVCS 8u
static void dump_svc_counts(const Emulator *emulator) {
  static uint64_t last[HLE_SVC_COUNT];
  uint64_t count[HLE_SVC_COUNT], total = 0;
  for (uint32_t i = 0; i < HLE_SVC_COUNT; i++) {
    count[i] = emulator->hle.svc_counts[i] - last[i];
    last[i] = emulator->hle.svc_counts[i];
    total += count[i];
  }
  char line[256];
  int at = snprintf(line, sizeof(line), "[threads] %llu svcs since the last dump:", (unsigned long long)total);
  for (uint32_t n = 0; n < DUMP_SVCS && at > 0 && at < (int)sizeof(line); n++) {
    uint32_t most = 0;
    for (uint32_t i = 1; i < HLE_SVC_COUNT; i++)
      if (count[i] > count[most]) most = i;
    if (!count[most]) break;
    at += snprintf(line + at, sizeof(line) - (size_t)at, " 0x%02x x%llu", (unsigned)most, (unsigned long long)count[most]);
    count[most] = 0;
  }
  log_warn("%s", line);
}

void emulator_dump_threads(Emulator *emulator, bool backtrace) {
  if (!emulator || !emulator->program_loaded) return;
  if (timeline_on()) {
    for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
      const Sched_Thread *th = &emulator->scheduler.threads[i];
      if (th->state != THREAD_STATE_FREE && th->state != THREAD_STATE_DEAD)
        timeline_note(TIMELINE_PRIORITY, i, (uint64_t)th->thread.priority << 8 | scheduler_guest_core(&emulator->scheduler, th));
    }
    timeline_dump();
    return;
  }
  static const char *const k_state[] = {"free", "created", "runnable", "waiting", "dead"};
  log_warn("[threads] at tick %llu:", (unsigned long long)emulator->scheduler.ticks);
  log_warn("[threads] polling yields %llu (slept to the next event %llu)",
           (unsigned long long)emulator->scheduler.polling_yields, (unsigned long long)emulator->scheduler.lone_yields);
  dump_svc_counts(emulator);
  /* Where each module sits, to name absolute addresses (JIT region names, fault dumps). */
  for (uint32_t m = 0; m < emulator->process.module_count; m++) {
    const Process_Module *mod = &emulator->process.modules[m];
    log_warn("[threads] module %s at 0x%llx (0x%llx bytes)", mod->name, (unsigned long long)mod->base_gva,
             (unsigned long long)mod->image_size);
  }
  /* The GPU side of a stall: submissions still queued, and syncpoints whose
   * promised value is ahead of the reached one. */
  log_warn("[threads] gpu thread: %u calls queued, %u done, %s", gpu_thread_queued(&emulator->gpu_thread),
           gpu_thread_progress(&emulator->gpu_thread), gpu_thread_busy(&emulator->gpu_thread) ? "busy" : "idle");
  parallel_log_cores(emulator->parallel); /* the host side: each core's run or wait */
  for (uint32_t id = 1; id < SYNCPOINT_COUNT; id++) {
    const uint32_t lo = syncpoint_min(&emulator->nvdrv.syncpoints, id), hi = syncpoint_max(&emulator->nvdrv.syncpoints, id);
    if (lo != hi) log_warn("[threads] syncpoint %u: reached %u of %u", id, lo, hi);
  }
  /* nvhost-ctrl event slots armed on a threshold (EVENT_WAIT(_ASYNC)). */
  for (uint32_t i = 0; i < NVDRV_MAX_CTRL_FDS * NVDRV_MAX_EVENTS; i++) {
    const Nv_Event_Slot *e = &emulator->nvdrv.events[i / NVDRV_MAX_EVENTS][i % NVDRV_MAX_EVENTS];
    if (!e->waiting && !(e->event && e->event->signaled)) continue;
    log_warn("[threads] nv event %u.%u: %s%s syncpoint %u threshold %u (reached %u of %u), event %s",
             i / NVDRV_MAX_EVENTS, i % NVDRV_MAX_EVENTS,
             e->registered ? "registered" : "unregistered", e->waiting ? " waiting" : "", e->syncpoint, e->threshold,
             syncpoint_min(&emulator->nvdrv.syncpoints, e->syncpoint),
             syncpoint_max(&emulator->nvdrv.syncpoints, e->syncpoint),
             !e->event ? "none" : e->event->signaled ? "signaled" : "clear");
  }
  if (emulator->nvdrv.engine_pending_count)
    log_warn("[threads] nvdec completions pending: %u", emulator->nvdrv.engine_pending_count);
  scheduler_log_sync_timeline(&emulator->scheduler);
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    const Sched_Thread *th = &emulator->scheduler.threads[i];
    if (th->state == THREAD_STATE_FREE || th->state == THREAD_STATE_DEAD || !th->thread.cpu_state) continue;
    const uint64_t pc = emulator->cpu_backend->get_pc(th->thread.cpu_state);
    uint64_t offset = 0;
    const char *module = module_of(emulator, pc, &offset);
    /* The absolute pc too: a profile names compiled regions by it (jit_compile.c "j<pc>"). */
    log_warn("[threads] %llu (handle 0x%x, prio %u) %s%s%s pc %s+0x%llx = 0x%llx (last core %u, ideal %u, mask 0x%llx, "
             "run %llu, cycles %llu, host ms %llu)",
             (unsigned long long)th->thread_id, th->handle, th->thread.priority, k_state[th->state],
             th->on_core ? " on core" : "", th->held ? " held" : "", module, (unsigned long long)offset,
             (unsigned long long)pc, th->last_core,
             th->thread.preferred_core, (unsigned long long)th->core_mask, (unsigned long long)th->last_run,
             (unsigned long long)th->cycles_run, (unsigned long long)(th->run_ns / EMULATOR_NS_PER_MS));
    {
      /* What it waited on since the last dump (Sched_Thread.waited), in ms. */
      static const char *const k_wait[WAIT_KINDS] = {"none", "sleep", "sync", "lock", "cond", "address", "off-core"};
      const double ticks_per_ms = (double)scheduler_ns_to_ticks(EMULATOR_NS_PER_MS);
      char line[1024];
      int n = 0;
      for (uint32_t k = 1; k < WAIT_KINDS && n >= 0 && (size_t)n < sizeof(line); k++) {
        if (!th->waited[k]) continue;
        n += snprintf(line + n, sizeof(line) - (size_t)n, " %s %.0f (%u)", k_wait[k], (double)th->waited[k] / ticks_per_ms,
                      th->waits[k]);
      }
      for (uint32_t h = 0; h < SCHEDULER_WAITED_HANDLES && n >= 0 && (size_t)n < sizeof(line); h++) {
        if (!th->waited_handle_ticks[h]) continue;
        n += snprintf(line + n, sizeof(line) - (size_t)n, "%s 0x%x %.0f", h ? "," : "; sync on", th->waited_handle[h],
                      (double)th->waited_handle_ticks[h] / ticks_per_ms);
      }
      for (uint32_t h = 0; h < SCHEDULER_WAITED_HANDLES && n >= 0 && (size_t)n < sizeof(line); h++) {
        if (!th->waited_lock_count[h]) continue;
        n += snprintf(line + n, sizeof(line) - (size_t)n, "%s 0x%llx %.0f (%u)", h ? "," : "; on words",
                      (unsigned long long)th->waited_lock[h], (double)th->waited_lock_ticks[h] / ticks_per_ms,
                      th->waited_lock_count[h]);
      }
      if (n > 0) log_warn("[threads]   waited (ms, waits):%s", line);
      if (th->readies) { /* VOLAND_READY_STATS */
        log_warn("[threads]   woken to running: %.1f ms over %u wake-ups (mean %.1f us, max %.1f us)",
                 (double)th->ready_wait_ns / EMULATOR_NS_PER_MS, th->readies,
                 (double)th->ready_wait_ns / th->readies / EMULATOR_NS_PER_US, (double)th->ready_wait_max_ns / EMULATOR_NS_PER_US);
      }
      Sched_Thread *reset = &emulator->scheduler.threads[i];
      reset->ready_wait_ns = 0;
      reset->ready_wait_max_ns = 0;
      reset->readies = 0;
      memset(reset->waited, 0, sizeof(reset->waited));
      memset(reset->waits, 0, sizeof(reset->waits));
      memset(reset->waited_lock, 0, sizeof(reset->waited_lock));
      memset(reset->waited_lock_ticks, 0, sizeof(reset->waited_lock_ticks));
      memset(reset->waited_lock_count, 0, sizeof(reset->waited_lock_count));
      memset(reset->waited_handle, 0, sizeof(reset->waited_handle));
      memset(reset->waited_handle_ticks, 0, sizeof(reset->waited_handle_ticks));
    }
    if (th->budget_runs || th->other_runs) { /* VOLAND_PC_HIST */
      char line[512];
      int n = snprintf(line, sizeof(line), "%llu budget-ended runs, %llu others; blocks:",
                       (unsigned long long)th->budget_runs, (unsigned long long)th->other_runs);
      for (uint32_t k = 0; k < SCHEDULER_PC_HIST_BLOCKS && n > 0 && (size_t)n < sizeof(line); k++) {
        if (!th->hist_hits[k]) continue;
        uint64_t block_offset = 0;
        const char *m = module_of(emulator, th->hist_block[k] << SCHEDULER_PC_HIST_BLOCK_BITS, &block_offset);
        n += snprintf(line + n, sizeof(line) - (size_t)n, " %s+0x%llx(%llu)", m, (unsigned long long)block_offset,
                      (unsigned long long)th->hist_hits[k]);
      }
      log_warn("[threads]   %s", line);
      /* The next dump shows what ran in between. */
      Sched_Thread *reset = &emulator->scheduler.threads[i];
      reset->budget_runs = reset->other_runs = 0;
      memset(reset->hist_hits, 0, sizeof(reset->hist_hits));
    }
#ifdef SWITCH_CPU_BACKEND_JIT
    uint64_t region_entries = 0, misses = 0;
    if (jit_region_counts(th->thread.cpu_state, &region_entries, &misses) && region_entries)
      log_warn("[threads]   %llu region entries (%.1f cycles each), %llu translation-cache misses",
               (unsigned long long)region_entries, (double)th->cycles_run / (double)region_entries,
               (unsigned long long)misses);
    uint64_t exits[JIT_EXIT_KINDS];
    if (region_entries && jit_region_exits(th->thread.cpu_state, exits)) {
      char line[256];
      int n = 0;
      for (uint32_t k = 0; k < JIT_EXIT_KINDS && n >= 0 && (size_t)n < sizeof(line); k++)
        n += snprintf(line + n, sizeof(line) - (size_t)n, " %s %llu", jit_exit_kind_names[k],
                      (unsigned long long)exits[k]);
      log_warn("[threads]   exits:%s", line);
    }
#endif
    if (th->state == THREAD_STATE_WAITING) {
      uint32_t word = 0;
      (void)vmm_read32(emulator->vmm, th->wait_address, &word);
      char handles[96] = "";
      int n = 0;
      for (uint32_t h = 0; h < th->wait_handle_count && h < DUMP_WAIT_HANDLES && n >= 0 && (size_t)n < sizeof(handles); h++)
        n += snprintf(handles + n, sizeof(handles) - (size_t)n, " 0x%x(type %d)", th->wait_handles[h],
                      (int)handle_table_type_of(&emulator->process.handles, th->wait_handles[h]));
      log_warn("[threads]   wait kind %d, wake_at %llu, address 0x%llx (= 0x%x), handles%s", (int)th->wait,
               (unsigned long long)th->wake_at, (unsigned long long)th->wait_address, word, handles);
      /* Two or more threads stuck on one condvar key for good: how each got there. */
      if (th->wait == WAIT_CONDITION && th->wake_at == SCHEDULER_WAIT_FOREVER) {
        uint32_t others = 0;
        for (uint32_t o = 0; o < SCHEDULER_MAX_THREADS; o++) {
          const Sched_Thread *t = &emulator->scheduler.threads[o];
          others += t != th && t->state == THREAD_STATE_WAITING && t->wait == WAIT_CONDITION &&
                    t->wait_address == th->wait_address;
        }
        if (others) scheduler_log_sync(&emulator->scheduler, th, "  sync");
      }
      /* Stuck on a mutex: how it and the owner the word names got here. */
      if (th->wait == WAIT_ARBITER_LOCK) {
        scheduler_log_sync(&emulator->scheduler, th, "  sync");
        for (uint32_t o = 0; o < SCHEDULER_MAX_THREADS; o++) {
          const Sched_Thread *owner = &emulator->scheduler.threads[o];
          if (owner->state != THREAD_STATE_FREE && owner->handle == (word & ~HLE_MUTEX_HAS_WAITERS))
            scheduler_log_sync(&emulator->scheduler, owner, "  sync of owner");
        }
      }
    }
    if (!backtrace) continue;
    scheduler_log_sync(&emulator->scheduler, th, "  history"); /* what it last waited on and was handed */
    const CPU_Register_File *rf = emulator->cpu_backend->get_register_file(th->thread.cpu_state);
    uint32_t at_x26 = 0;
    if (th->state == THREAD_STATE_RUNNABLE) (void)vmm_read32(emulator->vmm, rf->x[26], &at_x26);
    if (th->state == THREAD_STATE_RUNNABLE) /* a spinning thread: what it compares, and against what */
      log_warn("[threads]   x0 %llx x1 %llx x19 %llx x20 %llx x21 %llx x22 %llx x23 %llx x24 %llx x25 %llx x26 %llx "
               "x27 %llx x28 %llx [x26] %x",
               (unsigned long long)rf->x[0], (unsigned long long)rf->x[1], (unsigned long long)rf->x[19],
               (unsigned long long)rf->x[20], (unsigned long long)rf->x[21], (unsigned long long)rf->x[22],
               (unsigned long long)rf->x[23], (unsigned long long)rf->x[24], (unsigned long long)rf->x[25],
               (unsigned long long)rf->x[26], (unsigned long long)rf->x[27], (unsigned long long)rf->x[28], at_x26);
    if (!emulator->process.npdm.is_64bit_instruction) {
      /* AArch32 code keeps no frame-pointer chain to walk: lr, then the
       * stack words that point into a module - return addresses, plus
       * some stale ones, so read it as candidates. */
      uint64_t off = 0;
      const char *m = module_of(emulator, rf->x[DUMP_A32_LR], &off);
      log_warn("[threads]     lr %s+0x%llx", m, (unsigned long long)off);
      uint32_t found = 0;
      for (uint32_t w = 0; w < DUMP_A32_STACK_WORDS && found < DUMP_BACKTRACE_DEPTH; w++) {
        uint32_t word = 0;
        if (!error_is_ok(vmm_read32(emulator->vmm, rf->x[DUMP_A32_SP] + (uint64_t)w * sizeof(word), &word))) break;
        m = module_of(emulator, word, &off);
        if (m[0] == '?') continue;
        log_warn("[threads]     sp+0x%x %s+0x%llx", (unsigned)(w * sizeof(word)), m, (unsigned long long)off);
        found++;
      }
      continue;
    }
    uint64_t fp = rf->x[29], lr = rf->x[30];
    uint64_t lr_offset = 0;
    if (module_of(emulator, lr, &lr_offset)[0] == '?') {
      /* lr is not code: a leaf using x29/x30 as scratch - scan the stack. */
      log_code_on_stack(emulator, rf->sp, "threads");
      continue;
    }
    for (uint32_t depth = 0; depth < DUMP_BACKTRACE_DEPTH; depth++) {
      uint64_t off = 0;
      const char *m = module_of(emulator, lr, &off);
      log_warn("[threads]     #%u %s+0x%llx", depth, m, (unsigned long long)off);
      uint64_t next_fp = 0, next_lr = 0;
      if (!fp || !error_is_ok(vmm_read64(emulator->vmm, fp, &next_fp)) ||
          !error_is_ok(vmm_read64(emulator->vmm, fp + 8u, &next_lr)))
        break;
      fp = next_fp;
      lr = next_lr;
    }
  }
}

bool emulator_set_gpu_async(Emulator *emulator, bool on) {
  if (!emulator) return false;
  if (!on) {
    gpu_thread_stop(&emulator->gpu_thread);
    return false;
  }
  if (gpu_thread_async(&emulator->gpu_thread)) return true;
#ifdef __EMSCRIPTEN__
  /* The thread comes from the fixed pthread pool (§24): a pixel worker
   * gives up its place. */
  if (emulator->renderer.workers.count > 1u) raster3d_set_workers(&emulator->renderer, emulator->renderer.workers.count - 1u);
#endif
  return gpu_thread_start(&emulator->gpu_thread);
}

void emulator_set_gpu_mode(Emulator *emulator, bool on) {
  if (!emulator) return;
  gpu_thread_drain(&emulator->gpu_thread);
  if (on && !emulator->gpu_stream_ready) {
    const Memory_Layout *layout = layout_get();
    uint8_t *header = (uint8_t *)(uintptr_t)layout->gpu_ring_base;
    gpu_stream_init(&emulator->gpu_stream, header, header + GPU_STREAM_RING_OFFSET,
                    LAYOUT_GPU_RING_SIZE - GPU_STREAM_RING_OFFSET, gpu_stream_wait, NULL);
    emulator->gpu_stream_ready = true;
  }
  raster3d_set_gpu(&emulator->renderer, on ? &emulator->gpu_stream : NULL);
}

void emulator_set_video_backend(Emulator *emulator, const Video_Backend *backend) {
  if (emulator) emulator->video.backend = backend;
}

void emulator_set_docked(Emulator* emulator, bool docked) {
  if (!emulator) return;
  const char* override = getenv("VOLAND_DOCKED"); /* tests: wins over the user's choice */
  if (override) docked = override[0] == '1';
  __atomic_store_n(&emulator->dock_request, docked ? EMULATOR_DOCK_DOCKED : EMULATOR_DOCK_HANDHELD, __ATOMIC_RELEASE);
}

/* emulator_set_docked's request, under the device update's kernel lock:
 * applied while the title has not asked its mode, else kept for the next
 * process (am_init clears mode_read). */
static void apply_dock_request(Emulator* emulator) {
  if (emulator->am.mode_read) return;
  const uint32_t request = __atomic_exchange_n(&emulator->dock_request, EMULATOR_DOCK_NONE, __ATOMIC_ACQUIRE);
  if (request != EMULATOR_DOCK_NONE) emulator->hle.docked = request == EMULATOR_DOCK_DOCKED;
}

void emulator_set_language(Emulator* emulator, uint32_t language) {
  if (!emulator) return;
  const char* override = getenv("VOLAND_LANGUAGE"); /* tests: a code such as "ja", wins over the user's */
  const int32_t from_env = override ? set_language_of_code(override) : -1;
  if (from_env >= 0) language = (uint32_t)from_env;
  if (language >= SET_LANGUAGE_COUNT) return;
  __atomic_store_n(&emulator->hle.language, language, __ATOMIC_RELEASE);
}

void emulator_set_frame_skip(Emulator* emulator, uint32_t n) {
  if (!emulator) return;
  emulator->frame_skip = n > EMULATOR_MAX_FRAME_SKIP ? EMULATOR_MAX_FRAME_SKIP : n;
  emulator->vi.frame_skip = emulator->frame_skip;
  if (!emulator->frame_skip) {
    gpu_thread_drain(&emulator->gpu_thread);
    raster3d_set_skip(&emulator->renderer, false);
    emulator->vi.skipping = false;
  }
}

void emulator_set_rtc(Emulator* emulator, int64_t unix_seconds) {
  if (!emulator) return;
  emulator->rtc = unix_seconds;
  if (!emulator->program_loaded) emulator->time.steady_base = unix_seconds;
}

void emulator_catch_up_clock(Emulator* emulator, int64_t unix_seconds, int32_t seconds_east) {
  if (!emulator) return;
  emulator_set_rtc(emulator, unix_seconds);
  emulator_set_utc_offset(emulator, seconds_east);
  if (!emulator->program_loaded) return;
  time_catch_up(&emulator->time, &emulator->hle, unix_seconds, seconds_east);
  nfp_set_date(&emulator->nfp, unix_seconds);
}

bool emulator_amiibo_tap(Emulator* emulator, const uint8_t* dump, uint64_t size, const char* nickname,
                         const uint8_t* area) {
  if (!emulator) return false;
  if (!emulator->nfp_ready) { /* before the first process: it keeps the figure */
    nfp_init(&emulator->nfp);
    emulator->nfp_ready = true;
  }
  return nfp_tap(&emulator->nfp, dump, size, nickname, area);
}

uint32_t emulator_amiibo_area(const Emulator* emulator, uint8_t out[NFP_AREA_RECORD_BYTES]) {
  return emulator && emulator->nfp_ready ? nfp_area_record(&emulator->nfp, out) : 0;
}

void emulator_amiibo_remove(Emulator* emulator) {
  if (emulator) nfp_remove(&emulator->nfp);
}

void emulator_set_console_id(Emulator* emulator, uint64_t console_id) {
  if (!emulator || !console_id) return;
  emulator->console_id = console_id;
  network_set_console_id(&emulator->network, console_id);
}

void emulator_set_utc_offset(Emulator* emulator, int32_t seconds_east) {
  if (!emulator) return;
  emulator->utc_offset = seconds_east;
  if (!emulator->program_loaded) emulator->time.utc_offset = seconds_east;
}

Am_Capture emulator_capture_button(Emulator* emulator, bool paused) {
  return emulator && emulator->program_loaded ? am_capture_button(&emulator->am, &emulator->hle, paused) : AM_CAPTURE_SCREEN;
}

void emulator_capture_saved(Emulator* emulator) {
  if (emulator && emulator->program_loaded) am_capture_saved(&emulator->am, &emulator->hle);
}

void emulator_capture_withdraw(Emulator* emulator) {
  if (emulator && emulator->program_loaded) am_capture_withdraw(&emulator->am);
}

void emulator_set_album_output(Emulator* emulator, HLE_Album_Photo_Fn fn, void* userdata) {
  if (!emulator) return;
  emulator->hle.album_photo = fn;
  emulator->hle.album_userdata = userdata;
}

void emulator_set_debug_output(Emulator* emulator, HLE_Debug_Output_Fn fn, void* userdata) {
  if (!emulator) return;
  emulator->hle.debug_output = fn;
  emulator->hle.debug_userdata = userdata;
}

CPU_ExitReason emulator_step(Emulator* emulator) {
  SWITCH_ASSERT_ALWAYS(emulator != NULL, "emulator_step: emulator is NULL");
  return emulator->cpu_backend->step(emulator->cpu_state);
}

const char* emulator_backend_name(const Emulator* emulator) {
  if (!emulator || !emulator->cpu_backend) return "<none>";
  return emulator->cpu_backend->name;
}

/* ------------------------------------------------------------------ */
/* Save states (emulator.h).                                           */
/* ------------------------------------------------------------------ */

/* One guest thread's architectural registers, captured through the
 * backend interface (§8) so any backend's state restores into any other. */
typedef struct Savestate_Cpu {
  uint64_t live;
  uint64_t x[CPU_REG_X30 + 1u];
  uint64_t sp, pc;
  uint64_t pstate;
  uint64_t fpcr, fpsr, tpidr, tpidrro;
  CPU_Vector_Register v[CPU_VECTOR_REGISTER_COUNT];
} Savestate_Cpu;

/* Saved with the state (a SAVESTATE_RANGE_REGISTERS range). */
static Savestate_Cpu g_savestate_cpu[SCHEDULER_MAX_THREADS];
/* Restore bookkeeping: the Emulator as it was (for what a restore keeps)
 * and the states that existed. */
static Emulator g_savestate_before;
static CPU_State *g_savestate_states[SCHEDULER_MAX_THREADS];

static bool savestate_slot_has_state(const Sched_Thread *th) {
  return th->state != THREAD_STATE_FREE && th->thread.cpu_state != NULL;
}

static void savestate_capture_cpu(const CPU_Backend *b, CPU_State *s, Savestate_Cpu *out) {
  memset(out, 0, sizeof(*out));
  out->live = 1;
  for (uint8_t r = CPU_REG_X0; r <= CPU_REG_X30; r++) out->x[r] = b->get_reg(s, r);
  out->sp = b->get_sp(s);
  out->pc = b->get_pc(s);
  out->pstate = b->aarch32 ? a32_cpsr(s) : b->get_pstate(s); /* with Q and GE */
  out->fpcr = b->get_sys_reg(s, CPU_SYSREG_FPCR);
  out->fpsr = b->get_sys_reg(s, CPU_SYSREG_FPSR);
  out->tpidr = b->get_sys_reg(s, CPU_SYSREG_TPIDR_EL0);
  out->tpidrro = b->get_sys_reg(s, CPU_SYSREG_TPIDRRO_EL0);
  for (uint8_t v = 0; v < CPU_VECTOR_REGISTER_COUNT; v++) out->v[v] = b->get_vector_reg(s, v);
}

static void savestate_apply_cpu(const CPU_Backend *b, CPU_State *s, const Savestate_Cpu *in) {
  for (uint8_t r = CPU_REG_X0; r <= CPU_REG_X30; r++) b->set_reg(s, r, in->x[r]);
  b->set_sp(s, in->sp);
  b->set_pc(s, in->pc);
  b->set_pstate(s, (uint32_t)in->pstate);
  if (b->aarch32) a32_set_q_ge(s, (uint32_t)in->pstate);
  b->set_sys_reg(s, CPU_SYSREG_FPCR, in->fpcr);
  b->set_sys_reg(s, CPU_SYSREG_FPSR, in->fpsr);
  b->set_sys_reg(s, CPU_SYSREG_TPIDR_EL0, in->tpidr);
  b->set_sys_reg(s, CPU_SYSREG_TPIDRRO_EL0, in->tpidrro);
  for (uint8_t v = 0; v < CPU_VECTOR_REGISTER_COUNT; v++) b->set_vector_reg(s, v, in->v[v]);
}

static void savestate_add(Savestate_Plan *plan, Savestate_Kind kind, uint64_t address, uint64_t bytes, uint64_t capacity) {
  if (plan->range_count >= SAVESTATE_MAX_RANGES || !address || !capacity) return;
  plan->ranges[plan->range_count++] = (Savestate_Range){address, bytes, capacity, (uint32_t)kind, 0};
}

static void savestate_arena(Savestate_Plan *plan, Savestate_Kind kind, const Arena *arena) {
  savestate_add(plan, kind, (uint64_t)(uintptr_t)arena->base, arena->used_bytes, arena->capacity_bytes);
}

#define FNV32_OFFSET 0x811c9dc5u
#define FNV32_PRIME 0x01000193u

static uint32_t fnv32(uint32_t hash, const void *bytes, size_t size) {
  const uint8_t *b = (const uint8_t *)bytes;
  for (size_t i = 0; i < size; i++) hash = (hash ^ b[i]) * FNV32_PRIME;
  return hash;
}

/* Whether the guest reads `f` through its RomFS or an add-on. Of the "nca/"
 * files only the update and the DLC in use: a game folder's control or manual
 * NCA is listed too, or not, with how the game was opened. */
static bool savestate_file_counts(const Emulator *emu, const Mod_File *f) {
  if (strncmp(f->path, "romfs/", strlen("romfs/")) == 0 || strcmp(f->path, MODS_ROMFS_IMAGE) == 0) return true;
  if (strncmp(f->path, MODS_NCA_PREFIX, strlen(MODS_NCA_PREFIX)) != 0) return false;
  if (emu->update == &f->source) return true;
  for (uint32_t k = 0; k < emu->addon_count; k++)
    if (emu->addon_nca[k].source == &f->source) return true;
  return false;
}

/* SAVESTATE_CONTENT_KEY_RANGE. The guest holds RomFS offsets and add-on
 * ids, which these files and their order decide. Cheats and ExeFS patches
 * are left out: what they did is in the state's own memory. */
static uint32_t savestate_content_key(const Emulator *emu) {
  const Mod_Set *mods = &emu->mods;
  uint32_t key = FNV32_OFFSET;
  for (uint32_t i = 0; mods->live && i < mods->count; i++) {
    const Mod_File *f = &mods->files[i];
    if (!savestate_file_counts(emu, f)) continue;
    key = fnv32(key, f->path, (size_t)f->path_length + 1u); /* with its NUL: paths do not run together */
    key = fnv32(key, &f->size, sizeof(f->size));
  }
  return key;
}

static void savestate_plan(Emulator *emu, Savestate_Plan *plan) {
  memset(plan, 0, sizeof(*plan));
  plan->version = SAVESTATE_VERSION;
  plan->program_id = emu->process.npdm.program_id;
  plan->emulator_bytes = sizeof(Emulator);
  plan->virtual_ticks = emu->scheduler.ticks;
  const Memory_Layout *layout = layout_get();
  savestate_add(plan, SAVESTATE_RANGE_EMULATOR, (uint64_t)(uintptr_t)emu, sizeof(Emulator), sizeof(Emulator));
  uint64_t vmm_at = 0, vmm_bytes = 0, l2_at = 0, l2_bytes = 0, l2_capacity = 0;
  vmm_state_ranges(emu->vmm, &vmm_at, &vmm_bytes, &l2_at, &l2_bytes, &l2_capacity);
  savestate_add(plan, SAVESTATE_RANGE_VMM, vmm_at, vmm_bytes, vmm_bytes);
  savestate_add(plan, SAVESTATE_RANGE_VMM_L2, l2_at, l2_bytes, l2_capacity);
  savestate_add(plan, SAVESTATE_RANGE_PAGE_TABLE_L1, layout->page_table_l1_base, LAYOUT_PAGE_TABLE_L1_SIZE,
                LAYOUT_PAGE_TABLE_L1_SIZE);
  savestate_add(plan, SAVESTATE_RANGE_GUEST_RAM, layout->guest_ram_base, emu->pages.base_pa + emu->pages.used_bytes,
                layout->guest_ram_size);
  savestate_arena(plan, SAVESTATE_RANGE_SERVICE_ARENA, &emu->service_arena);
  savestate_arena(plan, SAVESTATE_RANGE_RAMFS_ARENA, &emu->ramfs.arena);
  savestate_add(plan, SAVESTATE_RANGE_REGISTERS, (uint64_t)(uintptr_t)g_savestate_cpu, sizeof(g_savestate_cpu),
                sizeof(g_savestate_cpu));
  plan->ranges[SAVESTATE_CONTENT_KEY_RANGE].reserved = savestate_content_key(emu);
}

void emulator_savestate_identity(const Emulator *emulator, Savestate_Plan *plan) {
  memset(plan, 0, sizeof(*plan));
  plan->version = SAVESTATE_VERSION;
  plan->emulator_bytes = sizeof(Emulator);
  /* As savestate_plan adds them: same kinds, addresses and capacities. */
  savestate_add(plan, SAVESTATE_RANGE_EMULATOR, (uint64_t)(uintptr_t)emulator, sizeof(Emulator), sizeof(Emulator));
  savestate_add(plan, SAVESTATE_RANGE_REGISTERS, (uint64_t)(uintptr_t)g_savestate_cpu, sizeof(g_savestate_cpu),
                sizeof(g_savestate_cpu));
}

/* Nothing runs while ranges are copied: the GPU thread is idle and the
 * cores are parked (docs/PARALLEL.md "Save states"). The core threads stay:
 * ending them threw away the code each had compiled, and a game crawled
 * for ~10 s after every save or load. */
static void savestate_quiesce(Emulator *emu) {
  if (emu->parallel) parallel_settle(emu->parallel);
  gpu_thread_drain(&emu->gpu_thread);
}

Error emulator_savestate_begin_save(Emulator* emulator, Savestate_Plan* plan) {
  if (!emulator || !plan || !emulator->program_loaded)
    return ERR(RESULT_INVALID_ARGUMENT, "save state: no program is running");
  savestate_quiesce(emulator);
  memset(g_savestate_cpu, 0, sizeof(g_savestate_cpu));
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    Sched_Thread *th = &emulator->scheduler.threads[i];
    if (savestate_slot_has_state(th)) savestate_capture_cpu(emulator->cpu_backend, th->thread.cpu_state, &g_savestate_cpu[i]);
  }
  savestate_plan(emulator, plan);
  return OK;
}

uint32_t emulator_gpu_writeback_list(Emulator *emulator, Raster3d_Writeback *out, uint32_t max) {
  if (!emulator || !emulator->program_loaded || !emulator->gpu_stream_ready) return 0;
  gpu_thread_drain(&emulator->gpu_thread);
  return raster3d_writeback_list(&emulator->renderer, out, max);
}

Error emulator_gpu_writeback(Emulator *emulator, uint32_t id, const uint8_t *pixels, uint64_t bytes) {
  if (!emulator || !pixels) return ERR(RESULT_INVALID_ARGUMENT, "GPU writeback: no emulator or pixels");
  const Gpu_Memory mem = nvdrv_gpu_memory(&emulator->nvdrv);
  if (!raster3d_writeback(&emulator->renderer, &mem, id, pixels, bytes))
    return ERR(RESULT_INVALID_ARGUMENT, "GPU writeback: no such surface, or its size differs");
  return OK;
}

void emulator_savestate_end_save(Emulator* emulator) {
  (void)emulator; /* nothing was stopped */
}

Error emulator_savestate_begin_restore(Emulator* emulator, Savestate_Plan* plan) {
  if (!emulator || !plan || !emulator->program_loaded)
    return ERR(RESULT_INVALID_ARGUMENT, "save state: load the game first");
  savestate_quiesce(emulator);
  memcpy(&g_savestate_before, emulator, sizeof(Emulator));
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    const Sched_Thread *th = &emulator->scheduler.threads[i];
    g_savestate_states[i] = savestate_slot_has_state(th) ? th->thread.cpu_state : NULL;
  }
  savestate_plan(emulator, plan);
  return OK;
}

/* The renderer is the session's, not the state's: its decoded textures
 * re-check all their guest bytes (restored) at their next use, render targets
 * reload from guest memory, GPU ones are re-uploaded. */
static void savestate_revalidate_renderer(Raster3d *r, const Nvdrv_State *nvdrv) {
  for (uint32_t i = 0; i < r->texture_slots; i++) {
    Raster3d_Texture *t = &r->textures[i];
    t->validated = r->texture_epoch - 1u;
    /* Overdue: all of it, whatever this frame has hashed already. (Not
     * `forced`, after which a change found is not watched for more.) */
    t->full_epoch = r->texture_epoch - RASTER_TEXTURE_OVERDUE;
  }
  r->surface_view_count = 0;
  for (uint32_t i = 0; i < RASTER_SURFACES; i++) {
    r->surfaces[i].loaded = false;
    r->surfaces[i].dirty = false;
  }
  /* GPU ones: the state's GPU mappings may put their GPU addresses over
   * other guest memory, which presents name them by. */
  for (uint32_t i = 0; i < RASTER_GPU_SURFACES; i++) {
    Raster3d_Gpu_Surface *s = &r->gpu_surfaces[i];
    if (!s->in_use) continue;
    s->stale = true;
    s->stale_lo = 0;
    s->stale_hi = s->guest_bytes;
    uint64_t contiguous = 0;
    if (!nvdrv_gpu_translate(nvdrv, s->address, &s->cpu_address, &contiguous)) s->cpu_address = 0;
  }
  /* Layers gathered from targets: those that are no target are filled from
   * guest memory again (raster3d.c gpu_gather). */
  for (uint32_t i = 0; i < RASTER_GPU_GATHERS; i++)
    memset(r->gpu_gathers[i].sources, 0, sizeof(r->gpu_gathers[i].sources));
}

/* The game's files as this session opened them: the state's file list and
 * arenas are another session's memory. */
static void savestate_keep_content(Emulator *emulator, const Emulator *before) {
  emulator->mods = before->mods;
  emulator->mods_arena = before->mods_arena;
  emulator->mods_arena_live = before->mods_arena_live;
  emulator->layered_romfs = before->layered_romfs;
  emulator->content_arena = before->content_arena;
  emulator->content_arena_live = before->content_arena_live;
  emulator->romfs_compressed = before->romfs_compressed;
  /* The player's cheats, on or off as they are now. What their static
   * registers hold can be addresses in the restored memory: the state's. */
  memcpy(emulator->cheats.entries, before->cheats.entries, sizeof(emulator->cheats.entries));
  emulator->cheats.count = before->cheats.count;
  if (emulator->is_homebrew) {
    locate_romfs(emulator, true); /* the state's NRO can be another one, chain-loaded from its SD card */
  } else {
    emulator->content = before->content;
    emulator->content_nca = before->content_nca;
    emulator->romfs = before->romfs;
    emulator->romfs_slice = before->romfs_slice;
    emulator->romfs_raw = before->romfs_raw;
    emulator->romfs_indirect = before->romfs_indirect;
    emulator->update = before->update;
    emulator->update_nca = before->update_nca;
    emulator->update_base_raw = before->update_base_raw;
    emulator->update_patch_raw = before->update_patch_raw;
    memcpy(emulator->addon_nca, before->addon_nca, sizeof(emulator->addon_nca));
    memcpy(emulator->addon_ids, before->addon_ids, sizeof(emulator->addon_ids));
    memcpy(emulator->addon_indices, before->addon_indices, sizeof(emulator->addon_indices));
    memcpy(emulator->addon_romfs, before->addon_romfs, sizeof(emulator->addon_romfs));
    emulator->addon_count = before->addon_count;
  }
  emulator->fs.romfs = emulator->romfs;
  fs_reopen_system_data(&emulator->fs);
}

static bool savestate_was_live(const CPU_State *state) {
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++)
    if (g_savestate_states[i] == state) return true;
  return false;
}

Error emulator_savestate_finish_restore(Emulator* emulator, bool applied) {
  if (!emulator) return ERR(RESULT_INVALID_ARGUMENT, "save state: no emulator");
  if (!applied) {
    /* Ranges may have been written before the host gave up (a damaged
     * file): this session's own pointers must not be another's. */
    memcpy(emulator, &g_savestate_before, sizeof(Emulator));
    return OK;
  }
  const Emulator *before = &g_savestate_before;
  /* What belongs to this session, not to the state. */
  emulator->cpu_backend = before->cpu_backend;
  emulator->cpu_state = before->cpu_state;
  emulator->parallel = before->parallel;
  emulator->scheduler.parallel = NULL; /* a serial session's; the cores re-attach below */
  emulator->scheduler.host_cores = 0;
  emulator->free_running = before->free_running;
  emulator->no_poll_coalescing = before->no_poll_coalescing;
  emulator->scheduler.poll_coalescing = !before->no_poll_coalescing;
  emulator->pin_ideal_cores = before->pin_ideal_cores;
  emulator->scheduler.pin_ideal = before->pin_ideal_cores;
  emulator->free_placement = before->free_placement;
  emulator->scheduler.free_placement = before->free_placement;
  emulator->frame_skip = before->frame_skip;
  emulator->vi.frame_skip = before->frame_skip;
  network_state_loaded(&emulator->network, &g_savestate_before.network, before->scheduler.ticks);
  am_state_loaded(&emulator->am);
  emulator->console_id = before->console_id;
  if (before->console_id) network_set_console_id(&emulator->network, before->console_id);
  /* The host stored what the title wrote to a figure since: it stays. */
  nfp_keep_record(&emulator->nfp, &before->nfp);
  /* The user's operation mode wins over the state's: a different one
   * waits for the next process (the state's title has its mode). */
  emulator->dock_request = before->dock_request;
  if (emulator->hle.docked != before->hle.docked && emulator->dock_request == EMULATOR_DOCK_NONE)
    emulator->dock_request = before->hle.docked ? EMULATOR_DOCK_DOCKED : EMULATOR_DOCK_HANDHELD;
  emulator->pacing = before->pacing;
  emulator->pacing_origin_ns = 0; /* re-anchored at the next slice */
  hid_recheck_rumble(&emulator->hid); /* the input region holds this session's rumble, not the state's */
  /* The latency ring counts this session's GPU thread calls: a state from
   * a longer session would wait for calls this one never makes. */
  emulator->nvdrv.submit_head = emulator->nvdrv.submit_tail;
  emulator->shared_font = before->shared_font;
  emulator->shared_font_size = before->shared_font_size;
  savestate_keep_content(emulator, before);
  memcpy(&emulator->renderer, &before->renderer, sizeof(Raster3d));
  memcpy(&emulator->renderer_arena, &before->renderer_arena, sizeof(Arena));
  memcpy(&emulator->gpu_stream, &before->gpu_stream, sizeof(Gpu_Stream));
  emulator->gpu_stream_ready = before->gpu_stream_ready;
  emulator->gpu_thread = before->gpu_thread; /* the running host thread, not the saving session's */
  emulator->vi.last_frame_calls = gpu_thread_queued(&emulator->gpu_thread); /* its calls, for the same reason */
  /* Diagnostics count this session's stream and renderer. */
  emulator->stream_report_frames = emulator->vi.frames_presented + EMULATOR_STREAM_REPORT_FRAMES; /* vi is the state's */
  memcpy(emulator->stream_type_reported, before->stream_type_reported, sizeof(emulator->stream_type_reported));
  emulator->stream_stats_reported = before->stream_stats_reported;
  emulator->mirror_stats_reported = before->mirror_stats_reported;
  memcpy(&emulator->video, &before->video, sizeof(Video_Stream));
  emulator->video_ready = before->video_ready;
  /* This session's decoder was never given the stream the state's movie
   * engine had set up: it is, with the next key frame. "Continue" after a
   * reload left every later movie black. */
  mm_video_forget_decoder(&emulator->nvdrv.mm_video);
  if (emulator->gpu_stream_ready) raster3d_set_gpu(&emulator->renderer, &emulator->gpu_stream);
  savestate_revalidate_renderer(&emulator->renderer, &emulator->nvdrv);
  vmm_flat_rebuild(emulator->vmm); /* the page tables are the state's */
#ifdef SWITCH_CPU_BACKEND_JIT
  jit_hot_set_code(emulator->process.address_space.code.base, emulator->process.code_bytes_mapped);
#endif

  /* Every thread gets a live CPU state holding its saved registers: the
   * main thread's is the Emulator's; others reuse a state that still
   * exists or get a new one. States no thread uses any more go. */
  const CPU_Backend *b = emulator->cpu_backend;
  bool reused[SCHEDULER_MAX_THREADS] = {false};
  Error result = OK;
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    Sched_Thread *th = &emulator->scheduler.threads[i];
    if (!savestate_slot_has_state(th)) continue;
    CPU_State *state = th->thread.cpu_state;
    if (!th->owns_cpu_state) {
      state = emulator->cpu_state;
    } else if (savestate_was_live(state)) {
      for (uint32_t j = 0; j < SCHEDULER_MAX_THREADS; j++)
        if (g_savestate_states[j] == state) reused[j] = true;
    } else {
      state = b->create(emulator->vmm, &emulator->hle);
      if (!state) {
        result = ERR(RESULT_OUT_OF_MEMORY, "save state: no CPU state for a thread");
        th->state = THREAD_STATE_DEAD;
        th->thread.cpu_state = NULL;
        continue;
      }
      b->set_svc_handler(state, hle_on_svc);
      b->set_undefined_handler(state, hle_on_undefined);
    }
    th->thread.cpu_state = state;
    if (g_savestate_cpu[i].live) savestate_apply_cpu(b, state, &g_savestate_cpu[i]);
  }
  for (uint32_t j = 0; j < SCHEDULER_MAX_THREADS; j++) {
    CPU_State *old = g_savestate_states[j];
    if (old && !reused[j] && old != emulator->cpu_state) b->destroy(old);
    g_savestate_states[j] = NULL;
  }
  /* Guest code changed under every cache: re-check compiled and
   * predecoded blocks against memory. */
  if (emulator->cpu_state) b->clear_cache(emulator->cpu_state);
  vmm_bump_generation();
  vmm_bump_map_generation();
  emulator->scheduler.current = -1;
  cpu_clock_reset(); /* virtual time went back to the state's */
  if (emulator->parallel) parallel_scheduler_replaced(emulator->parallel);
  log_info("[emulator] save state restored (virtual time %.1f s)",
           (double)emulator->scheduler.ticks / (double)SCHEDULER_TIMER_HZ);
  return result;
}

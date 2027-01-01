/**
 * Loader integration path: the §12 bootstrap's first two steps, driven
 * end to end over a synthesized PROGRAM NCA -
 *
 *   nca_open -> nca_probe_section -> exefs_open -> exefs_find(main.npdm)
 *            -> npdm_parse,
 *   nca_open -> nca_probe_section -> exefs_open -> exefs_entry_source(main)
 *            -> nso_open -> nso_read_segment,
 *   nca_open -> nca_probe_section -> romfs_open -> romfs_find_file, and
 *   emulator_load_program over the same NCA: the whole of §12 steps 1-4
 *   ending in an armed main-thread register file.
 *
 * Each parser has its own unit test; this proves the seams between them
 * (section slices feeding the next parser, arena sharing, error codes
 * surviving the composition).
 */
#define CHECK_NAME "loader_smoke"
#include "check.h"

#include "common/arena.h"
#include "emulator.h"
#include "hle/loader/exefs.h"
#include "hle/loader/nca_indirect.h"
#include "hle/loader/nca_parse.h"
#include "hle/loader/npdm.h"
#include "hle/loader/nso.h"
#include "hle/loader/romfs.h"
#include "loader_fixtures.h"

#include <stdlib.h>
#include <string.h>

#define ARENA_BYTES (1024 * 1024)
#define PROGRAM_ID 0x0100000000042000ull

static const uint32_t k_caps[] = {0x7u | (44u << 4) | (28u << 10) | (0u << 16) | (2u << 24),
                                  0xFu | (0xFFu << 5)};
static uint8_t k_rtld_text[0x200];
static uint8_t k_main_text[0x1000 + 40];
static const char k_main_data[] = "main-data-segment";
static const char k_texture[] = "texture-bytes";

/* The update NCA, read through the mod set (emulator_mods_bind). */
static Error read_update(void *user, uint32_t file_id, uint64_t offset, void *out, uint64_t size) {
  (void)file_id;
  const Fixture_Buffer *b = (const Fixture_Buffer *)user;
  if (offset > b->size || size > b->size - offset) return ERR(RESULT_IO_ERROR, "past the update");
  memcpy(out, b->bytes + offset, (size_t)size);
  return OK;
}

/* Several mod files, file_id indexing the array. */
static Error read_files(void *user, uint32_t file_id, uint64_t offset, void *out, uint64_t size) {
  const Fixture_Buffer *const *files = (const Fixture_Buffer *const *)user;
  const Fixture_Buffer *b = files[file_id];
  if (offset > b->size || size > b->size - offset) return ERR(RESULT_IO_ERROR, "past the mod file");
  memcpy(out, b->bytes + offset, (size_t)size);
  return OK;
}

/* A game update as the console ships one: its own ExeFS, and a RomFS
 * section whose indirect table takes the hash-layer prefix from the base
 * section and everything after it from the update's own bytes. */
#define UPDATE_HASH_LAYER 0x200u
#define UPDATE_TABLE_ALIGN 0x4000u
#define UPDATE_TABLE_NODES 2u
static void build_update(const Fixture_Buffer *exefs_image, const Fixture_Buffer *romfs_image, Fixture_Buffer *out) {
  Fixture_Buffer payload;
  fixture_buffer_init(&payload);
  fixture_append(&payload, romfs_image->bytes, romfs_image->size);
  fixture_align(&payload, UPDATE_TABLE_ALIGN);
  const uint64_t table_in_payload = payload.size;
  const uint64_t virtual_end = UPDATE_HASH_LAYER + romfs_image->size;
  const size_t table_at = fixture_append_zeros(&payload, UPDATE_TABLE_NODES * NCA_BUCKET_NODE_BYTES);
  uint8_t *table = payload.bytes + table_at; /* after the append: it may move the buffer */
  fixture_put_le32(table + 4, 1); /* L1: one entry set */
  fixture_put_le64(table + 8, virtual_end);
  uint8_t *set = table + NCA_BUCKET_NODE_BYTES;
  fixture_put_le32(set + 4, 2);
  fixture_put_le64(set + 8, virtual_end);
  uint8_t *e = set + NCA_BUCKET_HEADER_BYTES;
  fixture_put_le32(e + 16, NCA_INDIRECT_STORAGE_BASE); /* [0, hash layer) from the base */
  e += NCA_INDIRECT_ENTRY_BYTES;
  fixture_put_le64(e, UPDATE_HASH_LAYER);
  fixture_put_le64(e + 8, UPDATE_HASH_LAYER);
  fixture_put_le32(e + 16, NCA_INDIRECT_STORAGE_PATCH);

  Fixture_NCA_Section sections[4];
  memset(sections, 0, sizeof(sections));
  sections[0] = (Fixture_NCA_Section){true, FIXTURE_NCA_FS_TYPE_PFS0, FIXTURE_NCA_HASH_SHA256, 3, exefs_image, 0x200};
  sections[1] = (Fixture_NCA_Section){true, FIXTURE_NCA_FS_TYPE_ROMFS, FIXTURE_NCA_HASH_SHA256, 3, &payload,
                                      UPDATE_HASH_LAYER};
  fixture_build_nca(NCA_MAGIC_NCA3, 0, PROGRAM_ID + EMULATOR_UPDATE_ID_OFFSET, sections, out);
  uint8_t *fs = out->bytes + FIXTURE_NCA_OFFSET_FS_HEADERS + FIXTURE_NCA_FS_HEADER_SIZE;
  fixture_put_le64(fs + FIXTURE_NCA_FS_OFFSET_SHA256_REGIONS + 0x18, romfs_image->size); /* RomFS, not the table */
  uint8_t *pi = fs + FIXTURE_NCA_FS_OFFSET_PATCH_INFO;
  fixture_put_le64(pi, UPDATE_HASH_LAYER + table_in_payload);
  fixture_put_le64(pi + 8, UPDATE_TABLE_NODES * NCA_BUCKET_NODE_BYTES);
  memcpy(pi + 16, "BKTR", 4);
  fixture_put_le32(pi + 20, 1); /* version */
  fixture_put_le32(pi + 24, 2); /* entries */
  fixture_buffer_free(&payload);
}

/* svcSetHeapSize as the title calls it; returns the heap's base. */
#define SVC_SET_HEAP_SIZE 0x1u
static uint64_t set_heap_size(Emulator *emu, uint64_t size) {
  CPU_Register_File *regs = emu->cpu_backend->get_register_file(emu->cpu_state);
  regs->x[1] = size;
  hle_on_svc(emu->cpu_state, SVC_SET_HEAP_SIZE, &emu->hle);
  CHECK(regs->x[0] == 0);
  return regs->x[1];
}

/* Whether the first `size` bytes of guest RAM are all zero. */
static bool guest_ram_clear(Emulator *emu, uint64_t size) {
  for (uint64_t pa = 0; pa < size; pa += sizeof(uint64_t)) {
    uint64_t word = 0;
    CHECK_OK(vmm_read_physical(emu->vmm, pa, &word, sizeof(word)));
    if (word) return false;
  }
  return true;
}

/* A save state as a host keeps it: every range of the plan copied out. */
static uint8_t *g_state[SAVESTATE_MAX_RANGES];
static Savestate_Plan g_state_plan, g_plan;

static void save_state(Emulator *emu) {
  CHECK_OK(emulator_savestate_begin_save(emu, &g_state_plan));
  for (uint32_t i = 0; i < g_state_plan.range_count; i++) {
    const Savestate_Range *r = &g_state_plan.ranges[i];
    g_state[i] = (uint8_t *)malloc((size_t)r->bytes + 1u);
    CHECK(g_state[i] != NULL);
    memcpy(g_state[i], (const void *)(uintptr_t)r->address, (size_t)r->bytes);
  }
  emulator_savestate_end_save(emu);
}

static void load_state(Emulator *emu) {
  CHECK_OK(emulator_savestate_begin_restore(emu, &g_plan));
  CHECK(g_plan.range_count == g_state_plan.range_count);
  for (uint32_t i = 0; i < g_plan.range_count; i++) {
    const Savestate_Range *to = &g_plan.ranges[i], *from = &g_state_plan.ranges[i];
    CHECK(to->kind == from->kind && to->address == from->address && to->capacity == from->capacity);
    memcpy((void *)(uintptr_t)to->address, g_state[i], (size_t)from->bytes);
    free(g_state[i]);
    g_state[i] = NULL;
  }
  CHECK_OK(emulator_savestate_finish_restore(emu, true));
}

/* The content key of a plan made now. */
static uint32_t content_key(Emulator *emu) {
  CHECK_OK(emulator_savestate_begin_save(emu, &g_plan));
  emulator_savestate_end_save(emu);
  return g_plan.ranges[SAVESTATE_CONTENT_KEY_RANGE].reserved;
}

static void check_game_file(const Byte_Source *romfs, Arena *arena, const char *path, const char *text) {
  char back[32] = {0};
  RomFS fs;
  RomFS_File_Entry entry;
  arena_reset(arena);
  CHECK(romfs != NULL);
  CHECK_OK(romfs_open(romfs, arena, &fs));
  CHECK_OK(romfs_find_file(&fs, path, &entry));
  CHECK(entry.data_size == strlen(text) && entry.data_size < sizeof(back));
  CHECK_OK(romfs_read_file(&fs, &entry, 0, back, entry.data_size));
  CHECK(strcmp(back, text) == 0);
}

/* A state of a game with an update and a RomFS mod, loaded by another
 * session with the same files: it reads them through its own tables. The
 * plan tells when the files are others. */
static void test_state_with_mods(Emulator *emu, const Byte_Source *game, const Fixture_Buffer *update, const char *sky,
                                 Arena *arena) {
  static const char k_moon[] = "mod-moon";
  Fixture_Buffer moon;
  fixture_buffer_init(&moon);
  fixture_append(&moon, k_moon, sizeof(k_moon) - 1);
  const Fixture_Buffer *const files[] = {update, &moon, &moon};
  emulator_mods_bind(emu, read_files, (void *)(uintptr_t)files);
  emulator_mods_clear(emu);
  CHECK_OK(emulator_mods_add(emu, "nca/Update/update.nca", update->size, 0));
  CHECK_OK(emulator_mods_add(emu, "romfs/textures/moon.tex", moon.size, 1));
  CHECK_OK(emulator_load_program(emu, game, 0));
  save_state(emu);
  const uint32_t key = g_state_plan.ranges[SAVESTATE_CONTENT_KEY_RANGE].reserved;
  /* The saving session's memory is gone: its pointers mean nothing here. */
  Emulator *const saved = (Emulator *)(void *)g_state[0];
  CHECK(g_state_plan.ranges[0].kind == SAVESTATE_RANGE_EMULATOR);
  saved->mods.files = NULL;
  saved->update = NULL;
  memset(&saved->update_nca, 0, sizeof(saved->update_nca));
  memset(&saved->romfs_indirect, 0, sizeof(saved->romfs_indirect));
  memset(&saved->layered_romfs, 0, sizeof(saved->layered_romfs));
  memset(&saved->mods_arena, 0, sizeof(saved->mods_arena));
  memset(&saved->content_arena, 0, sizeof(saved->content_arena));

  /* The next session, a cheat file more: not a file the game reads. */
  emulator_unload_program(emu);
  emulator_mods_clear(emu);
  CHECK_OK(emulator_mods_add(emu, "cheats/Mod/0123456789abcdef.txt", moon.size, 2));
  CHECK_OK(emulator_mods_add(emu, "nca/Update/update.nca", update->size, 0));
  CHECK_OK(emulator_mods_add(emu, "romfs/textures/moon.tex", moon.size, 1));
  CHECK_OK(emulator_load_program(emu, game, 0));
  CHECK(content_key(emu) == key);
  const uint8_t *const own_arena = emu->mods_arena.base;
  load_state(emu);
  CHECK(emu->mods_arena.base == own_arena && emu->update != NULL);
  check_game_file(emu->fs.romfs, arena, "/textures/moon.tex", k_moon);
  check_game_file(emu->fs.romfs, arena, "/textures/sky.tex", sky); /* the update's, through the indirect table */

  /* One mod file more, one less, or another size: another key. */
  emulator_unload_program(emu);
  CHECK_OK(emulator_mods_add(emu, "romfs/textures/sun.tex", moon.size, 1));
  CHECK_OK(emulator_load_program(emu, game, 0));
  CHECK(content_key(emu) != key);
  emulator_unload_program(emu);
  emulator_mods_clear(emu);
  CHECK_OK(emulator_mods_add(emu, "nca/Update/update.nca", update->size, 0));
  CHECK_OK(emulator_load_program(emu, game, 0));
  const uint32_t update_only = content_key(emu);
  CHECK(update_only != key);
  emulator_unload_program(emu);
  emulator_mods_clear(emu);
  CHECK_OK(emulator_load_program(emu, game, 0));
  CHECK(content_key(emu) != key && content_key(emu) != update_only);
  emulator_unload_program(emu);
  fixture_buffer_free(&moon);
}

int main(void) {
  /* Build main.npdm, wrap it and two NSO stand-ins in a PFS0, put a RomFS
   * beside it, and wrap both sections in an NCA. */
  Fixture_NPDM_Params npdm_params;
  memset(&npdm_params, 0, sizeof(npdm_params));
  npdm_params.flags = 0x01 | (3 << 1);
  npdm_params.main_thread_priority = 44;
  npdm_params.main_thread_stack_size = 0x80000;
  npdm_params.name = "Smoke";
  npdm_params.program_id_min = PROGRAM_ID;
  npdm_params.program_id_max = PROGRAM_ID;
  npdm_params.acid_capabilities = k_caps;
  npdm_params.acid_capability_count = 2;
  npdm_params.program_id = PROGRAM_ID;
  npdm_params.aci0_capabilities = k_caps;
  npdm_params.aci0_capability_count = 2;
  Fixture_Buffer npdm_image;
  fixture_build_npdm(&npdm_params, &npdm_image);

  /* `rtld`: a tiny NSO (.text only); `main`: a compressed .text and a
   * raw .data. */
  for (size_t i = 0; i < sizeof(k_rtld_text); i++) k_rtld_text[i] = (uint8_t)(0xD4 + i % 5);
  Fixture_NSO_Params rtld_params;
  memset(&rtld_params, 0, sizeof(rtld_params));
  rtld_params.text = (Fixture_NSO_Segment){k_rtld_text, sizeof(k_rtld_text), 0, true, false};
  rtld_params.rodata = (Fixture_NSO_Segment){"", 0, 0x1000, false, false};
  rtld_params.data = (Fixture_NSO_Segment){"", 0, 0x1000, false, false};
  Fixture_Buffer rtld_nso_image;
  fixture_build_nso(&rtld_params, &rtld_nso_image);

  for (size_t i = 0; i < sizeof(k_main_text); i++) k_main_text[i] = (uint8_t)(i % 17);
  Fixture_NSO_Params nso_params;
  memset(&nso_params, 0, sizeof(nso_params));
  nso_params.text = (Fixture_NSO_Segment){k_main_text, sizeof(k_main_text), 0, true, true};
  nso_params.rodata = (Fixture_NSO_Segment){"", 0, 0x2000, false, false};
  nso_params.data = (Fixture_NSO_Segment){k_main_data, sizeof(k_main_data), 0x2000, false, false};
  nso_params.bss_size = 0x100;
  Fixture_Buffer main_nso_image;
  fixture_build_nso(&nso_params, &main_nso_image);

  const Fixture_File exefs_files[] = {
      {EXEFS_FILE_NPDM, npdm_image.bytes, npdm_image.size},
      {EXEFS_FILE_RTLD, rtld_nso_image.bytes, rtld_nso_image.size},
      {EXEFS_FILE_MAIN, main_nso_image.bytes, main_nso_image.size},
  };
  Fixture_Buffer exefs_image;
  fixture_build_pfs0(exefs_files, 3, &exefs_image);

  const Fixture_RomFS_Entry romfs_entries[] = {
      {"/textures", true, NULL, 0},
      {"/textures/sky.tex", false, k_texture, sizeof(k_texture) - 1},
  };
  Fixture_Buffer romfs_image;
  fixture_build_romfs(romfs_entries, 2, 0, &romfs_image);

  Fixture_NCA_Section sections[4];
  memset(sections, 0, sizeof(sections));
  sections[0] = (Fixture_NCA_Section){true, FIXTURE_NCA_FS_TYPE_PFS0, FIXTURE_NCA_HASH_SHA256, 3, &exefs_image, 0x200};
  sections[1] = (Fixture_NCA_Section){true, FIXTURE_NCA_FS_TYPE_ROMFS, FIXTURE_NCA_HASH_IVFC, 3, &romfs_image, 0x200};
  Fixture_Buffer nca_image;
  fixture_build_nca(NCA_MAGIC_NCA3, 0, PROGRAM_ID, sections, &nca_image);

  /* --- The bootstrap path. --- */
  Byte_Source file = byte_source_from_memory(nca_image.bytes, nca_image.size);
  Arena arena;
  CHECK(arena_create(&arena, ARENA_BYTES));

  NCA_File nca;
  CHECK_OK(nca_open(&file, &nca));
  CHECK(nca.header.content_type == NCA_CONTENT_PROGRAM);
  CHECK(nca.header.program_id == PROGRAM_ID);

  const int exefs_index = nca_find_section(&nca, NCA_FS_PARTITION_FS);
  CHECK(exefs_index == 0);
  CHECK_OK(nca_probe_section(&nca, (uint32_t)exefs_index));
  ExeFS exefs;
  CHECK_OK(exefs_open(nca_section_source(&nca, (uint32_t)exefs_index), &arena, &exefs));
  CHECK(exefs.file_count == 3);

  const ExeFS_Entry *npdm_entry = exefs_find(&exefs, EXEFS_FILE_NPDM);
  CHECK(npdm_entry != NULL);
  uint8_t *npdm_bytes = ARENA_ALLOC_ARRAY(&arena, uint8_t, npdm_entry->size);
  CHECK(npdm_bytes != NULL);
  CHECK_OK(exefs_read(&exefs, npdm_entry, 0, npdm_bytes, npdm_entry->size));
  NPDM npdm;
  CHECK_OK(npdm_parse(npdm_bytes, npdm_entry->size, &npdm));
  CHECK(strcmp(npdm.name, "Smoke") == 0);
  CHECK(npdm.address_space == NPDM_ADDRESS_SPACE_64_BIT_39);
  CHECK(npdm.main_thread_stack_size == 0x80000);
  CHECK(npdm.program_id == nca.header.program_id);
  CHECK(npdm_svc_allowed(&npdm, 7) && !npdm_svc_allowed(&npdm, 8));

  /* `main` through the ExeFS slice: header, then a decompressed segment
   * staged in the shared arena, then a raw one. */
  Byte_Source_Slice main_nso_source;
  CHECK_OK(exefs_entry_source(&exefs, exefs_find(&exefs, EXEFS_FILE_MAIN), &main_nso_source));
  NSO main_nso;
  CHECK_OK(nso_open(&main_nso_source.source, &main_nso));
  CHECK(main_nso.segments[NSO_SEGMENT_TEXT].is_compressed);
  CHECK(main_nso.segments[NSO_SEGMENT_TEXT].memory_size == sizeof(k_main_text));
  CHECK(main_nso.image_size == 0x3000);
  uint8_t *text = ARENA_ALLOC_ARRAY(&arena, uint8_t, sizeof(k_main_text));
  CHECK(text != NULL);
  CHECK_OK(nso_read_segment(&main_nso, NSO_SEGMENT_TEXT, &arena, text, sizeof(k_main_text)));
  CHECK(memcmp(text, k_main_text, sizeof(k_main_text)) == 0);
  char probe[32];
  CHECK_OK(nso_read_segment(&main_nso, NSO_SEGMENT_DATA, NULL, (uint8_t *)probe, sizeof(probe)));
  CHECK(memcmp(probe, k_main_data, sizeof(k_main_data)) == 0);

  const int romfs_index = nca_find_section(&nca, NCA_FS_ROMFS);
  CHECK(romfs_index == 1);
  CHECK_OK(nca_probe_section(&nca, (uint32_t)romfs_index));
  RomFS romfs;
  CHECK_OK(romfs_open(nca_section_source(&nca, (uint32_t)romfs_index), &arena, &romfs));
  RomFS_File_Entry sky;
  CHECK_OK(romfs_find_file(&romfs, "/textures/sky.tex", &sky));
  CHECK(sky.data_size == sizeof(k_texture) - 1);
  CHECK_OK(romfs_read_file(&romfs, &sky, 0, probe, sky.data_size));
  CHECK(memcmp(probe, k_texture, sky.data_size) == 0);
  /* And through the NCA file itself: the slice chain resolves to the
   * right absolute offset. */
  CHECK(memcmp(nca_image.bytes + nca.header.sections[1].data_offset + (sky.data_offset), k_texture,
               sky.data_size) == 0);

  /* --- Steps 1-4 through the emulator: "load a game". --- */
  static Emulator emu; /* static: larger than a default 8 MB stack */
  CHECK_OK(emulator_create_with_backend(&emu, &CPU_BACKEND_NOOP)); /* fixture code is filler, not instructions */
  CHECK(!emu.program_loaded);
  CHECK_OK(emulator_load_program(&emu, &file, 0));
  CHECK(emu.program_loaded);
  CHECK(emu.process.module_count == 2);
  CHECK(strcmp(emu.process.modules[0].name, EXEFS_FILE_RTLD) == 0);
  CHECK(strcmp(emu.process.modules[1].name, EXEFS_FILE_MAIN) == 0);
  CHECK(emu.process.entry_point == ADDRESS_SPACE_39_START);
  CHECK(emu.process.modules[1].base_gva == ADDRESS_SPACE_39_START + 0x1000);
  CHECK(strcmp(emu.process.npdm.name, "Smoke") == 0);
  /* rtld's bytes are in guest memory, executable, and the main thread
   * is parked on them. */
  uint8_t rtld_probe[sizeof(k_rtld_text)];
  CHECK_OK(vmm_read_block(emu.vmm, emu.process.entry_point, rtld_probe, sizeof(rtld_probe)));
  CHECK(memcmp(rtld_probe, k_rtld_text, sizeof(k_rtld_text)) == 0);
  VMM_Region_Info info;
  CHECK_OK(vmm_query(emu.vmm, emu.process.entry_point, &info));
  CHECK(info.is_mapped && info.perms == VMM_PERM_RX);
  const CPU_Register_File *regs = emu.cpu_backend->get_register_file(emu.cpu_state);
  CHECK(regs->pc == emu.process.entry_point);
  CHECK(regs->x[0] == 0 && regs->x[1] == PROCESS_MAIN_THREAD_HANDLE);
  CHECK(regs->sp == emu.process.main_thread_stack.base + npdm.main_thread_stack_size);
  CHECK(emu.cpu_backend->get_sys_reg(emu.cpu_state, CPU_SYSREG_TPIDRRO_EL0) ==
        emu.process.main_thread_tls_gva);
  /* The noop backend still honors the bounded-run contract on it. */
  CHECK(emulator_run(&emu, 100) == CPU_EXIT_CYCLES_ELAPSED);
  /* One program at a time; unload then reload works. */
  CHECK_CODE(emulator_load_program(&emu, &file, 0), RESULT_INVALID_ARGUMENT);
  /* The program fills its heap, then the next one starts in the same
   * memory with a larger heap: new memory, so all of it reads zero. */
  uint64_t heap = set_heap_size(&emu, PROCESS_HEAP_SIZE_GRANULE);
  for (uint64_t at = 0; at < PROCESS_HEAP_SIZE_GRANULE; at += sizeof(uint64_t))
    CHECK_OK(vmm_write64(emu.vmm, heap + at, UINT64_MAX));
  const uint64_t first_used = emu.pages.used_bytes;
  emu.renderer.surfaces[0].in_use = true; /* a render target of the program's memory */
  emulator_unload_program(&emu);
  CHECK(!emu.program_loaded);
  CHECK(emu.renderer.ready && !emu.renderer.surfaces[0].in_use);
  CHECK_OK(vmm_query(emu.vmm, ADDRESS_SPACE_39_START, &info));
  CHECK(!info.is_mapped);
  CHECK(emu.pages.used_bytes == 0);
  CHECK(guest_ram_clear(&emu, first_used));
  CHECK_OK(emulator_load_program(&emu, &file, 0));
  CHECK(emu.program_loaded);
  heap = set_heap_size(&emu, 2u * PROCESS_HEAP_SIZE_GRANULE);
  for (uint64_t at = 0; at < 2u * PROCESS_HEAP_SIZE_GRANULE; at += sizeof(uint64_t)) {
    uint64_t word = 0;
    CHECK_OK(vmm_read64(emu.vmm, heap + at, &word));
    CHECK(word == 0);
  }

  /* --- A load that fails half way (`main` damaged, `rtld` already in
   * guest RAM) leaves nothing of itself either. --- */
  emulator_unload_program(&emu);
  uint8_t *const damaged = nca_image.bytes + nca.header.sections[0].data_offset +
                           exefs_find(&exefs, EXEFS_FILE_MAIN)->offset + main_nso.segments[NSO_SEGMENT_TEXT].file_offset;
  *damaged ^= 0xFFu;
  CHECK(!error_is_ok(emulator_load_program(&emu, &file, 0)));
  *damaged ^= 0xFFu;
  CHECK(!emu.program_loaded && emu.pages.used_bytes == 0);
  CHECK(guest_ram_clear(&emu, first_used));
  CHECK_OK(emulator_load_program(&emu, &file, 0));

  /* --- The §1.6 user-facing path survives the composition. --- */
  memset(nca_image.bytes + FIXTURE_NCA_OFFSET_MAGIC, 0x5A, 4);
  NCA_File encrypted;
  Error err = nca_open(&file, &encrypted);
  CHECK(err.code == RESULT_ENCRYPTED_INPUT);
  CHECK(strstr(err.message, "docs/DUMP.md") != NULL);
  /* ...and through the emulator entry point, with the old program still
   * intact (the failure happens before anything is touched). */
  emulator_unload_program(&emu);
  err = emulator_load_program(&emu, &file, 0);
  CHECK(err.code == RESULT_ENCRYPTED_INPUT);
  CHECK(strstr(err.message, "docs/DUMP.md") != NULL);
  CHECK(!emu.program_loaded);

  /* --- A game update added as a mod: its RomFS is the merged one. --- */
  memcpy(nca_image.bytes + FIXTURE_NCA_OFFSET_MAGIC, "NCA3", 4);
  static const char k_newer[] = "newer-texture";
  const Fixture_RomFS_Entry update_entries[] = {
      {"/textures", true, NULL, 0},
      {"/textures/sky.tex", false, k_newer, sizeof(k_newer) - 1},
  };
  Fixture_Buffer update_romfs, update_image;
  fixture_build_romfs(update_entries, 2, 0, &update_romfs);
  build_update(&exefs_image, &update_romfs, &update_image);
  emulator_mods_bind(&emu, read_update, &update_image);
  emulator_mods_clear(&emu);
  CHECK_OK(emulator_mods_add(&emu, "nca/Update/update.nca", update_image.size, 0));
  CHECK_OK(emulator_load_program(&emu, &file, 0));
  CHECK(emu.update != NULL && emu.romfs != NULL);
  arena_reset(&arena);
  RomFS patched;
  CHECK_OK(romfs_open(emu.romfs, &arena, &patched));
  RomFS_File_Entry newer;
  CHECK_OK(romfs_find_file(&patched, "/textures/sky.tex", &newer));
  char newer_back[sizeof(k_newer)] = {0};
  CHECK(newer.data_size == sizeof(k_newer) - 1);
  CHECK_OK(romfs_read_file(&patched, &newer, 0, newer_back, newer.data_size));
  CHECK(memcmp(newer_back, k_newer, sizeof(k_newer) - 1) == 0);
  emulator_unload_program(&emu);
  test_state_with_mods(&emu, &file, &update_image, k_newer, &arena);
  /* The update NCA alone is refused, saying how to use it. */
  Byte_Source update_file = byte_source_from_memory(update_image.bytes, update_image.size);
  err = emulator_load_program(&emu, &update_file, 0);
  CHECK(err.code == RESULT_INVALID_ARGUMENT && strstr(err.message, "update") != NULL);
  emulator_mods_clear(&emu);
  fixture_buffer_free(&update_image);
  fixture_buffer_free(&update_romfs);

  /* --- The game's control NCA beside it (a dumped game folder): ns and
   * the library get its name and icon; another title's is ignored. --- */
  {
    static uint8_t nacp[NS_CONTROL_NACP_BYTES];
    static const char k_name[] = "Fixture Quest";
    static const char k_icon[] = "\xFF\xD8jpeg-icon";
    memcpy(nacp + 2 * EMULATOR_NACP_TITLE_BYTES, k_name, sizeof(k_name)); /* languages 0, 1 empty */
    static const uint64_t k_save_max[2] = {0x1234000, 0x56000}; /* UserAccountSaveDataSizeMax, ...JournalSizeMax */
    memcpy(nacp + 0x3148, k_save_max, sizeof(k_save_max));
    const Fixture_RomFS_Entry control_entries[] = {
        {"/control.nacp", false, (const char *)nacp, sizeof(nacp)},
        {"/icon_Japanese.dat", false, k_icon, sizeof(k_icon) - 1}, /* no AmericanEnglish: any icon */
    };
    Fixture_Buffer control_romfs, control_image, other_image, addon_image;
    fixture_build_romfs(control_entries, 2, 0, &control_romfs);
    Fixture_NCA_Section control_sections[4];
    memset(control_sections, 0, sizeof(control_sections));
    control_sections[0] = (Fixture_NCA_Section){true, FIXTURE_NCA_FS_TYPE_ROMFS, FIXTURE_NCA_HASH_SHA256, 3, &control_romfs, 0x200};
    fixture_build_nca(NCA_MAGIC_NCA3, NCA_CONTENT_CONTROL, PROGRAM_ID + 1, control_sections, &other_image);
    fixture_build_nca(NCA_MAGIC_NCA3, NCA_CONTENT_CONTROL, PROGRAM_ID, control_sections, &control_image);
    fixture_build_nca(NCA_MAGIC_NCA3, NCA_CONTENT_DATA,
                      (PROGRAM_ID & ~EMULATOR_ADDON_ID_MASK) + EMULATOR_ADDON_BASE_OFFSET + 1, control_sections,
                      &addon_image);
    const Fixture_Buffer *control_files[] = {&other_image, &control_image, &addon_image};
    emulator_mods_bind(&emu, read_files, control_files);
    emulator_mods_clear(&emu);
    CHECK_OK(emulator_mods_add(&emu, "nca/(game folder)/other.nca", other_image.size, 0));
    CHECK_OK(emulator_mods_add(&emu, "nca/(game folder)/control.nca", control_image.size, 1));
    CHECK_OK(emulator_load_program(&emu, &file, 0));
    CHECK(emu.has_control);
    CHECK(emu.hle.save_size_max == k_save_max[0] && emu.hle.save_journal_max == k_save_max[1]);
    CHECK(strcmp(emu.title_name, k_name) == 0);
    CHECK(emu.control_icon_size == sizeof(k_icon) - 1);
    CHECK(memcmp(emu.control_icon, k_icon, sizeof(k_icon) - 1) == 0);
    CHECK(emu.ns.has_title && emu.ns.title_id == PROGRAM_ID && emu.ns.icon_size == sizeof(k_icon) - 1);
    CHECK(memcmp(emu.ns.nacp + 2 * EMULATOR_NACP_TITLE_BYTES, k_name, sizeof(k_name)) == 0);
    const uint32_t key_with_control = content_key(&emu);
    emulator_unload_program(&emu);
    /* Without it, ns lists nothing. */
    emulator_mods_clear(&emu);
    CHECK_OK(emulator_load_program(&emu, &file, 0));
    CHECK(!emu.has_control && emu.title_name[0] == '\0' && !emu.ns.has_title);
    CHECK(emu.hle.save_size_max == 0 && emu.hle.save_journal_max == 0);
    /* A save state loads with or without them: the game reads neither. DLC it does. */
    CHECK(content_key(&emu) == key_with_control);
    emulator_unload_program(&emu);
    CHECK_OK(emulator_mods_add(&emu, "nca/(game folder)/dlc.nca", addon_image.size, 2));
    CHECK_OK(emulator_load_program(&emu, &file, 0));
    CHECK(emu.addon_count == 1 && content_key(&emu) != key_with_control);
    emulator_unload_program(&emu);
    fixture_buffer_free(&addon_image);
    fixture_buffer_free(&control_image);
    fixture_buffer_free(&other_image);
    fixture_buffer_free(&control_romfs);
  }

  /* --- Atmosphere's romfs.bin and exefs.nsp: whole-image replacements,
   * with loose romfs/ files still layered over the image. --- */
  static const char k_image_sky[] = "image-sky";
  static const char k_image_moon[] = "image-moon";
  static const char k_loose_sky[] = "loose-sky";
  const Fixture_RomFS_Entry image_entries[] = {
      {"/textures", true, NULL, 0},
      {"/textures/sky.tex", false, k_image_sky, sizeof(k_image_sky) - 1},
      {"/textures/moon.tex", false, k_image_moon, sizeof(k_image_moon) - 1},
  };
  Fixture_Buffer romfs_bin, exefs_nsp, loose_sky;
  fixture_build_romfs(image_entries, 3, 0, &romfs_bin);
  const Fixture_File nsp_files[] = {
      {EXEFS_FILE_NPDM, npdm_image.bytes, npdm_image.size},
      {EXEFS_FILE_RTLD, rtld_nso_image.bytes, rtld_nso_image.size},
      {EXEFS_FILE_MAIN, main_nso_image.bytes, main_nso_image.size},
      {"subsdk0", main_nso_image.bytes, main_nso_image.size},
  };
  fixture_build_pfs0(nsp_files, 4, &exefs_nsp);
  memset(&loose_sky, 0, sizeof(loose_sky));
  fixture_append(&loose_sky, k_loose_sky, sizeof(k_loose_sky) - 1);
  const Fixture_Buffer *mod_files[] = {&romfs_bin, &exefs_nsp, &loose_sky, &main_nso_image};
  emulator_mods_bind(&emu, read_files, mod_files);
  CHECK_OK(emulator_mods_add(&emu, MODS_ROMFS_IMAGE, romfs_bin.size, 0));
  CHECK_OK(emulator_mods_add(&emu, MODS_EXEFS_IMAGE, exefs_nsp.size, 1));
  CHECK_OK(emulator_mods_add(&emu, "romfs/textures/sky.tex", loose_sky.size, 2));
  CHECK_OK(emulator_load_program(&emu, &file, 0));
  CHECK(emu.process.module_count == 3);
  CHECK(strcmp(emu.process.modules[2].name, "subsdk0") == 0);
  arena_reset(&arena);
  RomFS imaged;
  CHECK_OK(romfs_open(emu.romfs, &arena, &imaged));
  RomFS_File_Entry entry;
  char back[16] = {0};
  CHECK_OK(romfs_find_file(&imaged, "/textures/sky.tex", &entry));
  CHECK(entry.data_size == sizeof(k_loose_sky) - 1);
  CHECK_OK(romfs_read_file(&imaged, &entry, 0, back, entry.data_size));
  CHECK(memcmp(back, k_loose_sky, entry.data_size) == 0);
  CHECK_OK(romfs_find_file(&imaged, "/textures/moon.tex", &entry));
  CHECK(entry.data_size == sizeof(k_image_moon) - 1);
  CHECK_OK(romfs_read_file(&imaged, &entry, 0, back, entry.data_size));
  CHECK(memcmp(back, k_image_moon, entry.data_size) == 0);
  emulator_unload_program(&emu);
  /* Images that are not what they claim are ignored, not fatal: an NSO
   * as romfs.bin, and as exefs.nsp. */
  emulator_mods_clear(&emu);
  CHECK_OK(emulator_mods_add(&emu, MODS_ROMFS_IMAGE, main_nso_image.size, 3));
  CHECK_OK(emulator_mods_add(&emu, MODS_EXEFS_IMAGE, main_nso_image.size, 3));
  CHECK_OK(emulator_load_program(&emu, &file, 0));
  CHECK(emu.process.module_count == 2);
  arena_reset(&arena);
  CHECK_OK(romfs_open(emu.romfs, &arena, &imaged));
  CHECK_OK(romfs_find_file(&imaged, "/textures/sky.tex", &entry));
  CHECK(entry.data_size == sizeof(k_texture) - 1);
  CHECK_CODE(romfs_find_file(&imaged, "/textures/moon.tex", &entry), RESULT_NOT_FOUND);
  emulator_unload_program(&emu);
  emulator_mods_clear(&emu);
  fixture_buffer_free(&loose_sky);
  fixture_buffer_free(&exefs_nsp);
  fixture_buffer_free(&romfs_bin);
  emulator_destroy(&emu);

  arena_destroy(&arena);
  fixture_buffer_free(&nca_image);
  fixture_buffer_free(&romfs_image);
  fixture_buffer_free(&exefs_image);
  fixture_buffer_free(&main_nso_image);
  fixture_buffer_free(&rtld_nso_image);
  fixture_buffer_free(&npdm_image);
  printf("[loader_smoke] passed\n");
  return 0;
}

/**
 * Save states (emulator_savestate_*) across sessions: what a state
 * carries that only meant something in the session that made it.
 *
 *   1. The GPU latency ring (nvdrv_bound_gpu_latency) names GPU-thread
 *      calls of the saving session; restored into a session whose GPU
 *      thread has made fewer, the next device update must not wait for
 *      them (it would never return).
 *   3. Saving and loading again and again under guest threads that run on
 *      several cores: the program still counts right, the cores (with the code
 *      they compiled) stay the same ones, the guest's clock goes back
 *      with the state, and a file that breaks off does no harm.
 *   4. The input region's rumble is the session's: a state saved while the
 *      controllers were still stops one that rumbles when it is loaded.
 *   5. What a state must not take back: the time of day, and the amiibo
 *      data the host stored since.
 *   6. The session's settings (frame skip, cheats) stay, the page's movie
 *      decoder is set up anew, and every texture is looked at again.
 *   7. GPU memory given another page kind keeps it.
 */
#define CHECK_NAME "savestate_test"
#include "check.h"

#include "guest_fixture.h"
#include "guest/atomics.inc"
#include "guest/mutexes.inc"
#include "guest/threads.inc"
#include "gpu/page_kind.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static Guest_Run g_run; /* Emulator is large; keep it off the stack */
static Savestate_Plan g_plan;

#define BUDGET 997u
#define MAX_SLICES 2000000ull
#define FAR_AHEAD_CALLS 0x7fffffffu /* a longer session's GPU thread call count */

static void test_latency_ring_from_another_session(void) {
  guest_boot(&g_run, &CPU_BACKEND_INTERPRETER, k_guest_threads, sizeof(k_guest_threads));
  CHECK(emulator_set_gpu_async(&g_run.emu, true));
  CHECK(error_is_ok(emulator_savestate_begin_restore(&g_run.emu, &g_plan)));
  /* The restored bytes: one submission of the saving session, long overdue. */
  Nvdrv_State *nv = &g_run.emu.nvdrv;
  nv->submit_head = 0;
  nv->submit_tail = 1;
  nv->submit_calls[0] = FAR_AHEAD_CALLS;
  nv->submit_ticks[0] = 0;
  CHECK(error_is_ok(emulator_savestate_finish_restore(&g_run.emu, true)));
  CHECK(nv->submit_head == nv->submit_tail);
  CHECK(guest_run(&g_run, BUDGET, MAX_SLICES) == EMULATOR_EXITED);
  CHECK(strstr(g_run.output, "counter 2000") != NULL);
  (void)emulator_set_gpu_async(&g_run.emu, false);
  guest_shutdown(&g_run);
  printf("[savestate_test] a restored GPU latency ring does not wait on another session's calls\n");
}

/* 2. The build's identity (emulator_savestate_identity) is what a real
 *    save plan of this build holds for its static ranges, so a host can
 *    tell another build's state from it before any game runs. */
static Savestate_Plan g_identity;

static const Savestate_Range *plan_range(const Savestate_Plan *plan, uint32_t kind) {
  for (uint32_t i = 0; i < plan->range_count; i++) {
    if (plan->ranges[i].kind == kind) return &plan->ranges[i];
  }
  return NULL;
}

static void test_identity_matches_a_plan(void) {
  guest_boot(&g_run, &CPU_BACKEND_INTERPRETER, k_guest_threads, sizeof(k_guest_threads));
  emulator_savestate_identity(&g_run.emu, &g_identity);
  CHECK(error_is_ok(emulator_savestate_begin_save(&g_run.emu, &g_plan)));
  emulator_savestate_end_save(&g_run.emu);
  CHECK(g_identity.version == g_plan.version && g_identity.emulator_bytes == g_plan.emulator_bytes);
  CHECK(g_identity.program_id == 0 && g_identity.range_count == 2u);
  for (uint32_t i = 0; i < g_identity.range_count; i++) {
    const Savestate_Range *mine = &g_identity.ranges[i];
    const Savestate_Range *saved = plan_range(&g_plan, mine->kind);
    CHECK(saved != NULL && saved->address == mine->address && saved->capacity == mine->capacity);
  }
  CHECK(plan_range(&g_identity, SAVESTATE_RANGE_EMULATOR) != NULL && plan_range(&g_identity, SAVESTATE_RANGE_REGISTERS) != NULL);
  guest_shutdown(&g_run);
  printf("[savestate_test] the build's identity matches a save plan's static ranges\n");
}

/* What a host does with a plan: every range copied out, and back with the
 * bytes used since the save cleared. */
#define LATER_THAN_ANY_STATE (1ull << 60) /* ticks */
static uint8_t *g_saved[SAVESTATE_MAX_RANGES];
static Savestate_Plan g_saved_plan;

static void drop_state(void) {
  for (uint32_t i = 0; i < SAVESTATE_MAX_RANGES; i++) {
    free(g_saved[i]);
    g_saved[i] = NULL;
  }
}

static void save_state(void) {
  drop_state();
  CHECK(error_is_ok(emulator_savestate_begin_save(&g_run.emu, &g_plan)));
  g_saved_plan = g_plan;
  for (uint32_t i = 0; i < g_plan.range_count; i++) {
    const Savestate_Range *r = &g_plan.ranges[i];
    g_saved[i] = (uint8_t *)malloc(r->bytes ? (size_t)r->bytes : 1u);
    CHECK(g_saved[i] != NULL);
    memcpy(g_saved[i], (const void *)(uintptr_t)r->address, (size_t)r->bytes);
  }
  emulator_savestate_end_save(&g_run.emu);
}

/* The host's copy; `ranges` fewer than all is a file that breaks off. */
static void write_ranges(uint32_t ranges) {
  for (uint32_t i = 0; i < ranges; i++) {
    const Savestate_Range *to = &g_plan.ranges[i], *from = &g_saved_plan.ranges[i];
    CHECK(to->kind == from->kind && to->address == from->address);
    uint8_t *at = (uint8_t *)(uintptr_t)to->address;
    memcpy(at, g_saved[i], (size_t)from->bytes);
    if (to->bytes > from->bytes) memset(at + from->bytes, 0, (size_t)(to->bytes - from->bytes));
  }
}

static void load_state(void) {
  CHECK(error_is_ok(emulator_savestate_begin_restore(&g_run.emu, &g_plan)));
  CHECK(g_plan.range_count == g_saved_plan.range_count);
  write_ranges(g_plan.range_count);
  /* A clock read far ahead of the state does not hold its time up. */
  (void)cpu_clock_monotonic(LATER_THAN_ANY_STATE);
  CHECK(error_is_ok(emulator_savestate_finish_restore(&g_run.emu, true)));
  CHECK(cpu_clock_monotonic(0) == 0);
}

#ifdef SWITCH_CPU_BACKEND_JIT
#define TEST_BACKEND (&CPU_BACKEND_JIT)
#else
#define TEST_BACKEND (&CPU_BACKEND_INTERPRETER)
#endif
#define STATE_SAVES 6u       /* states saved on the way through the program */
#define LOADS_PER_STATE 5u   /* each loaded this often */
#define SLICES_BETWEEN 40u
#define BURSTS_BETWEEN 2u
#define FREE_RUN_MS 1u
#define MAX_CORES 3u

/* A file of another session that breaks off after its first range (the
 * Emulator, that session's pointers in it): this session's come back, and a
 * good state loads after it. */
static void load_broken_state(void) {
  Emulator *const saved = (Emulator *)(void *)g_saved[0];
  Parallel *const own = g_run.emu.parallel, *const stored = saved->parallel;
  Raster3d_Texture *const textures = g_run.emu.renderer.textures;
  CHECK(g_saved_plan.ranges[0].kind == SAVESTATE_RANGE_EMULATOR);
  saved->parallel = saved->scheduler.parallel = (Parallel *)(void *)g_saved[0];
  CHECK(error_is_ok(emulator_savestate_begin_restore(&g_run.emu, &g_plan)));
  write_ranges(1);
  CHECK(error_is_ok(emulator_savestate_finish_restore(&g_run.emu, false)));
  saved->parallel = saved->scheduler.parallel = stored;
  CHECK(g_run.emu.parallel == own && g_run.emu.scheduler.parallel == own && g_run.emu.renderer.textures == textures);
}

/* `steps` slices, or bursts of the free-running mode. */
static Emulator_Status run_on(uint64_t steps, bool free_running) {
  Emulator_Status status = EMULATOR_RUNNING;
  for (uint64_t i = 0; i < steps && (status == EMULATOR_RUNNING || status == EMULATOR_IDLE); i++)
    status = free_running ? emulator_run_for(&g_run.emu, FREE_RUN_MS, BUDGET) : emulator_run_slice(&g_run.emu, BUDGET);
  return status;
}

static void test_saves_and_loads(const char *name, const uint8_t *code, size_t size, const char *expected, uint32_t cores,
                                 bool free_running) {
  guest_boot(&g_run, TEST_BACKEND, code, size);
  if (cores) CHECK(emulator_set_host_cores(&g_run.emu, cores) == cores);
  emulator_set_free_running(&g_run.emu, free_running);
  const Parallel *const parallel = g_run.emu.parallel;
  const uint64_t steps = free_running ? BURSTS_BETWEEN : SLICES_BETWEEN;
  uint32_t loads = 0;
  for (uint32_t s = 0; s < STATE_SAVES; s++) {
    const Emulator_Status status = run_on(s ? steps : 0u, free_running); /* the first before anything has run */
    if (status != EMULATOR_RUNNING && status != EMULATOR_IDLE) break;
    save_state();
    const uint64_t saved_ticks = g_run.emu.scheduler.ticks;
    for (uint32_t l = 0; l < LOADS_PER_STATE; l++, loads++) {
      (void)run_on(steps + l, free_running); /* may end the program: the state brings it back */
      if (l == 0) load_broken_state();
      load_state();
      CHECK(g_run.emu.scheduler.ticks == saved_ticks);
      CHECK(g_run.emu.parallel == parallel && g_run.emu.scheduler.parallel == parallel);
      CHECK(g_run.emu.scheduler.host_cores == cores);
    }
  }
  CHECK(loads > 0u);
  CHECK(run_on(MAX_SLICES, free_running) == EMULATOR_EXITED);
  CHECK(strstr(g_run.output, expected) != NULL);
  guest_shutdown(&g_run);
  drop_state();
  printf("[savestate_test] %s on %u core(s)%s: %u loads, counted right\n", name, cores, free_running ? ", free-running" : "", loads);
}

static void test_rumble_stops_with_a_load(void) {
  static _Alignas(8) uint8_t region[LAYOUT_INPUT_REGION_SIZE];
  guest_boot(&g_run, &CPU_BACKEND_INTERPRETER, k_guest_threads, sizeof(k_guest_threads));
  Hid_State *hid = &g_run.emu.hid;
  hid_publish_rumble(hid, region); /* what the boot left to check */
  save_state();
  hid->rumble_low[0][0] = INPUT_RUMBLE_AMPLITUDE_MAX; /* SendVibrationValue */
  hid->rumble_dirty = 1u;
  hid_publish_rumble(hid, region);
  CHECK((input_region_read_rumble(region, 0) & INPUT_RUMBLE_AMPLITUDES_MASK) == INPUT_RUMBLE_AMPLITUDE_MAX);
  load_state();
  hid_publish_rumble(hid, region);
  CHECK((input_region_read_rumble(region, 0) & INPUT_RUMBLE_AMPLITUDES_MASK) == 0u);
  guest_shutdown(&g_run);
  drop_state();
  printf("[savestate_test] a rumble stops when a quiet state is loaded\n");
}

/* 5. A state of yesterday, loaded today. */
#define DAY_SECONDS 86400
static void write_figure(uint8_t byte) { /* as CreateApplicationArea does */
  Nfp_State *nfp = &g_run.emu.nfp;
  nfp->areas[0].used = true;
  nfp->areas[0].write_counter++;
  nfp->areas[0].data[0] = byte;
  nfp->written_area = 0;
  nfp->area_writes++;
  nfp_update(nfp, &g_run.emu.hle);
}

static void test_state_of_yesterday(void) {
  guest_boot(&g_run, &CPU_BACKEND_INTERPRETER, k_guest_threads, sizeof(k_guest_threads));
  Emulator *const emu = &g_run.emu;
  uint8_t record[NFP_AREA_RECORD_BYTES], stored[NFP_AREA_RECORD_BYTES];
  write_figure(1);
  CHECK(emulator_amiibo_area(emu, record) != 0);
  save_state();
  write_figure(2);
  const uint32_t stored_seq = emulator_amiibo_area(emu, stored);
  CHECK(stored_seq != 0 && stored[NFP_AREA_RECORD_DATA] == 2);

  load_state();
  const int64_t today = TIME_DEFAULT_RTC + DAY_SECONDS;
  CHECK(time_local_now(&emu->time, &emu->hle) < today);
  emulator_catch_up_clock(emu, today, 0);
  CHECK(time_local_now(&emu->time, &emu->hle) == today);
  CHECK(emu->nfp.year == 2026 && emu->nfp.month == 1 && emu->nfp.day == 2);

  /* Nothing for the host to store until the title writes again... */
  nfp_update(&emu->nfp, &emu->hle);
  CHECK(emu->nfp.areas[0].data[0] == 1); /* the figure's data is the state's */
  CHECK(emulator_amiibo_area(emu, record) == stored_seq && memcmp(record, stored, sizeof(record)) == 0);
  /* ...and then that. */
  write_figure(3);
  const uint32_t next_seq = emulator_amiibo_area(emu, record);
  CHECK(next_seq != 0 && next_seq != stored_seq && record[NFP_AREA_RECORD_DATA] == 3);
  guest_shutdown(&g_run);
  drop_state();
  printf("[savestate_test] a state of yesterday runs on today, and keeps the newer amiibo data\n");
}

/* 6. The player's settings are the session's, and so is the decoder a movie
 * plays on: with the state's word for "set up", every movie after a
 * "Continue" stayed black. */
#define TEXTURES_LOOKED_AT 4u
static void test_settings_and_decoder(void) {
  guest_boot(&g_run, &CPU_BACKEND_INTERPRETER, k_guest_threads, sizeof(k_guest_threads));
  Emulator *const emu = &g_run.emu;
  Mm_Video *const movie = &emu->nvdrv.mm_video;
  movie->codec = MM_CODEC_H264;
  movie->configured = true;
  movie->surface_iova[0] = 1u;
  movie->surface_sequence[0] = 9u;
  emu->renderer.texture_slots = TEXTURES_LOOKED_AT;
  emulator_set_frame_skip(emu, 0);
  emu->cheats.count = 1;
  emu->cheats.entries[0].enabled = true;
  emu->cheats.static_registers[0] = 7;
  save_state();
  emulator_set_frame_skip(emu, 2);
  emu->cheats.count = 2;
  emu->cheats.entries[0].enabled = false;
  emu->cheats.entries[1].enabled = true;
  emu->cheats.static_registers[0] = 8;
  load_state();
  CHECK(emu->frame_skip == 2u && emu->vi.frame_skip == 2u);
  CHECK(emu->cheats.count == 2u && !emu->cheats.entries[0].enabled && emu->cheats.entries[1].enabled);
  CHECK(emu->cheats.static_registers[0] == 7u); /* what a cheat found in memory is of the memory */
  CHECK(movie->codec == MM_CODEC_NONE && !movie->configured && !movie->surface_iova[0] && !movie->surface_sequence[0]);
  for (uint32_t i = 0; i < TEXTURES_LOOKED_AT; i++) CHECK(emu->renderer.texture_epoch - emu->renderer.textures[i].full_epoch >= RASTER_TEXTURE_OVERDUE);
  emulator_set_frame_skip(emu, 0);
  emu->cheats.count = 0;
  guest_shutdown(&g_run);
  drop_state();
  printf("[savestate_test] frame skip and cheats stay the session's, the movie decoder starts anew\n");
}

/* 7. A part of a GPU mapping that was given a page kind of its own keeps it. */
static void test_page_kinds_come_back(void) {
  guest_boot(&g_run, &CPU_BACKEND_INTERPRETER, k_guest_threads, sizeof(k_guest_threads));
  Nvdrv_State *nv = &g_run.emu.nvdrv;
  const uint64_t part = 0x2000u;
  nv->mappings[0] = (Gpu_Mapping){.in_use = true, .size = 1u << NVDRV_GRANULE_SHIFT, .seq = 1u, .kind = PAGE_KIND_GENERIC_16BX2, .kind_parts = true};
  nv->mapping_end = 1;
  nv->pt_l1[0] = 1;
  nv->pt_l2_used = 1;
  nv->pt_l2[0][0] = 1;
  nv->kind_parts[0] = (Gpu_Kind_Part){.mapping_seq = 1u, .gpu_va = part, .size = part, .order = 1u, .kind = PAGE_KIND_PITCH};
  nv->kind_part_end = 1;
  save_state();
  nv->mappings[0].kind = PAGE_KIND_PITCH;
  nv->kind_parts[0].mapping_seq = 0;
  load_state();
  uint32_t kind = 0;
  uint64_t bytes = 0;
  CHECK(nvdrv_gpu_page_kind(nv, 0, &kind, &bytes) && kind == PAGE_KIND_GENERIC_16BX2 && bytes == part);
  CHECK(nvdrv_gpu_page_kind(nv, part, &kind, &bytes) && kind == PAGE_KIND_PITCH && bytes == part);
  guest_shutdown(&g_run);
  drop_state();
  printf("[savestate_test] page kinds come back with a state\n");
}

int main(void) {
  test_latency_ring_from_another_session();
  test_identity_matches_a_plan();
  test_rumble_stops_with_a_load();
  test_state_of_yesterday();
  test_settings_and_decoder();
  test_page_kinds_come_back();
  for (uint32_t cores = 0; cores <= MAX_CORES; cores += MAX_CORES) {
    for (uint32_t free_running = 0; free_running <= (cores ? 1u : 0u); free_running++) {
      test_saves_and_loads("atomics", k_guest_atomics, sizeof(k_guest_atomics), "counters 150000 ok", cores, free_running != 0u);
      test_saves_and_loads("mutexes", k_guest_mutexes, sizeof(k_guest_mutexes), "counter 60000 ok", cores, free_running != 0u);
      test_saves_and_loads("threads", k_guest_threads, sizeof(k_guest_threads), "counter 2000", cores, free_running != 0u);
    }
  }
  printf("[savestate_test] passed\n");
  return 0;
}

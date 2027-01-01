/**
 * nvdrv over real IPC (§12, §13): sm: GetServiceHandle("nvdrv"), Open of
 * each device, and the ioctls a homebrew/NVN startup issues - nvmap
 * lifecycle, address-space mapping, GPU channel GPFIFO submit with a
 * fence, syncpoint read/wait on nvhost-ctrl, a VIC submit, GPU
 * characteristics, and EVENT_WAIT_ASYNC completed through the GPU
 * completion ring. Buffers live in the main thread's stack; requests are
 * built by tests/ipc_fixtures.c (libnx layout restated).
 */
#define CHECK_NAME "nvdrv_test"
#include "check.h"

#include "common/log.h"
#include "gpu/syncpoint.h"
#include "hle/kernel/handle_table.h"
#include "hle/services/nvdrv/nvdrv.h"
#include "ipc_fixtures.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>

#define IOWR(type, nr, size) ((3u << 30) | ((uint32_t)(size) << 16) | ((type) << 8) | (nr))
#define IOW(type, nr, size) ((1u << 30) | ((uint32_t)(size) << 16) | ((type) << 8) | (nr))

static Emulator g_emu;
static uint32_t g_nvdrv;
static uint64_t g_in_gva, g_out_gva, g_path_gva;
static uint8_t g_reply[TEST_IPC_BUFFER_BYTES];

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static Test_Ipc_Reply call(uint32_t command, const void *payload, uint32_t size, const Test_Ipc_Message *extra) {
  Test_Ipc_Message m;
  if (extra) m = *extra;
  else memset(&m, 0, sizeof(m));
  m.framing = TEST_IPC_CMIF;
  m.command_id = command;
  m.payload = payload;
  m.payload_size = size;
  CHECK(ipc_fixture_send(&g_emu, g_nvdrv, &m, g_reply) == 0);
  Test_Ipc_Reply reply;
  test_ipc_parse_reply(g_reply, TEST_IPC_CMIF, false, 8, &reply);
  CHECK(reply.sfco_ok && reply.result == 0);
  return reply;
}

static uint32_t open_device(const char *path) {
  CHECK_OK(vmm_write_block(g_emu.vmm, g_path_gva, path, strlen(path) + 1));
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.sends[0] = (Test_Ipc_Buffer){g_path_gva, strlen(path), 0};
  m.send_count = 1;
  const Test_Ipc_Reply reply = call(0, NULL, 0, &m);
  return rd32(reply.data + 4) == 0 ? rd32(reply.data) : 0xFFFFFFFFu;
}

/* Runs an ioctl with `data` as the in/out struct; returns the NvError. */
static uint32_t ioctl(uint32_t fd, uint32_t request, uint8_t *data) {
  const uint32_t size = (request >> 16) & 0x3FFFu;
  CHECK_OK(vmm_write_block(g_emu.vmm, g_in_gva, data, size));
  const uint32_t in[2] = {fd, request};
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.sends[0] = (Test_Ipc_Buffer){g_in_gva, size, 0};
  m.send_count = 1;
  m.receives[0] = (Test_Ipc_Buffer){g_out_gva, size, 0};
  m.receive_count = 1;
  const Test_Ipc_Reply reply = call(1, in, sizeof(in), &m);
  if ((request >> 30) & 2u) CHECK_OK(vmm_read_block(g_emu.vmm, g_out_gva, data, size));
  return rd32(reply.data);
}

static void get_nvdrv(void) {
  uint32_t sm = 0;
  CHECK(ipc_fixture_connect(&g_emu, "sm:", &sm) == 0);
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.framing = TEST_IPC_CMIF;
  m.send_pid = true;
  CHECK(ipc_fixture_send(&g_emu, sm, &m, g_reply) == 0); /* RegisterClient */
  uint64_t name = 0;
  memcpy(&name, "nvdrv", 5);
  m.send_pid = false;
  m.command_id = 1;
  m.payload = &name;
  m.payload_size = sizeof(name);
  CHECK(ipc_fixture_send(&g_emu, sm, &m, g_reply) == 0);
  Test_Ipc_Reply reply;
  test_ipc_parse_reply(g_reply, TEST_IPC_CMIF, false, 0, &reply);
  CHECK(reply.result == 0 && reply.move_count == 1);
  g_nvdrv = reply.move_handles[0];
}

/* The GPU thread's increments against a core that takes the poke and looks
 * at the syncpoint at once, as the free-running loop does: whoever takes
 * the last poke sees the last value. */
#define POKE_ROUNDS 300000u
#define POKE_SYNCPOINT (SYNCPOINT_COUNT - 1u) /* no channel has it */
static uint32_t g_poke_round; /* the increment asked for */
static uint32_t g_poke_done;  /* the last one finished */

static void *increment_for_each_round(void *user) {
  const Gpu_Memory memory = nvdrv_gpu_memory(&g_emu.nvdrv);
  (void)user;
  for (uint32_t round = 1; round <= POKE_ROUNDS; round++) {
    while (__atomic_load_n(&g_poke_round, __ATOMIC_ACQUIRE) != round) {}
    memory.syncpoint_increment(memory.user, POKE_SYNCPOINT);
    __atomic_store_n(&g_poke_done, round, __ATOMIC_RELEASE);
  }
  return NULL;
}

static void test_poke_follows_the_value(void) {
  uint32_t *const poke = &g_emu.scheduler.device_poke;
  Syncpoints *const sp = &g_emu.nvdrv.syncpoints;
  const uint32_t before = syncpoint_min(sp, POKE_SYNCPOINT);
  pthread_t gpu;
  uint32_t lost = 0;
  CHECK(pthread_create(&gpu, NULL, increment_for_each_round, NULL) == 0);
  for (uint32_t round = 1; round <= POKE_ROUNDS; round++) {
    __atomic_store_n(poke, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_poke_round, round, __ATOMIC_RELEASE);
    while (!__atomic_exchange_n(poke, 0u, __ATOMIC_ACQ_REL)) {}
    if (syncpoint_min(sp, POKE_SYNCPOINT) != before + round) lost++;
    while (__atomic_load_n(&g_poke_done, __ATOMIC_ACQUIRE) != round) {}
  }
  CHECK(pthread_join(gpu, NULL) == 0);
  if (lost) printf("[nvdrv_test] %u of %u wake-ups came before their value\n", lost, POKE_ROUNDS);
  CHECK(lost == 0);
  sp->min[POKE_SYNCPOINT] = sp->max[POKE_SYNCPOINT] = before; /* as the other tests expect it */
}

int main(void) {
  ipc_fixture_boot(&g_emu);
  const uint64_t stack = g_emu.process.main_thread_stack.base;
  g_path_gva = stack + 0x1000;
  g_in_gva = stack + 0x2000;
  g_out_gva = stack + 0x6000;
  get_nvdrv();

  /* Initialize, then a bad path. */
  const uint32_t init_in = 0x300000;
  CHECK(rd32(call(3, &init_in, 4, NULL).data) == 0);
  CHECK(open_device("/dev/nope") == 0xFFFFFFFFu);
  /* GetStatus: the driver's own heap, all of it free. GameMaker prints it
   * before its main loop, after DumpGraphicsMemoryInfo. */
  {
    CHECK(call(9, NULL, 0, NULL).result == 0);
    const Test_Ipc_Reply status = call(6, NULL, 0, NULL);
    CHECK(status.result == 0);
    for (uint32_t i = 0; i < 4u; i++) CHECK(rd32(status.data + 4u * i) == init_in); /* free, largest, and the least of each */
    for (uint32_t i = 4; i < 9u; i++) CHECK(rd32(status.data + 4u * i) == 0);       /* reserved, then the error */
  }

  const uint32_t nvmap = open_device("/dev/nvmap");
  const uint32_t ctrl = open_device("/dev/nvhost-ctrl");
  const uint32_t as = open_device("/dev/nvhost-as-gpu");
  const uint32_t gpu = open_device("/dev/nvhost-gpu");
  const uint32_t vic = open_device("/dev/nvhost-vic");
  const uint32_t ctrl_gpu = open_device("/dev/nvhost-ctrl-gpu");
  CHECK(nvmap != 0xFFFFFFFFu && ctrl != 0xFFFFFFFFu && as != 0xFFFFFFFFu && gpu != 0xFFFFFFFFu &&
        vic != 0xFFFFFFFFu && ctrl_gpu != 0xFFFFFFFFu && nvmap != ctrl);

  /* nvmap: create, alloc, param, id round trip, two-step free. */
  uint8_t d[0x200];
  memset(d, 0, sizeof(d));
  wr32(d, 0x10000);
  CHECK(ioctl(nvmap, IOWR(0x01u, 0x01u, 8), d) == 0);
  const uint32_t handle = rd32(d + 4);
  CHECK(handle != 0);
  memset(d, 0, sizeof(d));
  wr32(d, handle); wr32(d + 4, 1); wr32(d + 8, 1); wr32(d + 12, 0x1000); d[16] = 0; wr64(d + 24, stack + 0x10000);
  CHECK(ioctl(nvmap, IOWR(0x01u, 0x04u, 32), d) == 0);
  CHECK(ioctl(nvmap, IOWR(0x01u, 0x04u, 32), d) == NV_ALREADY_ALLOCATED);
  memset(d, 0, sizeof(d));
  wr32(d, handle); wr32(d + 4, 1);
  CHECK(ioctl(nvmap, IOWR(0x01u, 0x09u, 12), d) == 0 && rd32(d + 8) == 0x10000);
  memset(d, 0, sizeof(d));
  wr32(d + 4, handle);
  CHECK(ioctl(nvmap, IOWR(0x01u, 0x0Eu, 8), d) == 0);
  const uint32_t id = rd32(d);
  memset(d, 0, sizeof(d));
  wr32(d, id);
  CHECK(ioctl(nvmap, IOWR(0x01u, 0x03u, 8), d) == 0 && rd32(d + 4) == handle);

  /* Address space: map the buffer, get the VA regions. */
  memset(d, 0, sizeof(d));
  wr32(d + 4, 0xFFFFFFFFu); wr32(d + 8, handle);
  CHECK(ioctl(as, IOWR(0x41u, 0x06u, 40), d) == 0);
  const uint64_t gpu_va = rd64(d + 32);
  CHECK(gpu_va >= 0x04000000ull && rd32(d + 12) == 0x1000);
  memset(d, 0, sizeof(d));
  wr32(d + 8, 48);
  CHECK(ioctl(as, IOWR(0x41u, 0x08u, 64), d) == 0 && rd64(d + 16) == 0x04000000ull);
  memset(d, 0, sizeof(d));
  wr64(d, gpu_va);
  CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == 0);
  CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == NV_BAD_VALUE); /* already unmapped */

  /* Freed VA goes back to the same memory: mapped again with the same
   * kind, the buffer gets its old VA (Super Mario Odyssey re-creates its
   * memory pools and expects its render targets where they were); another
   * kind, or a second map while the first holds it, gets a new VA. */
  {
    uint64_t va[3];
    const uint32_t kinds[3] = {0xFFFFFFFFu, 0xFEu, 0xFFFFFFFFu};
    for (uint32_t i = 0; i < 3u; i++) {
      memset(d, 0, sizeof(d));
      wr32(d + 4, kinds[i]); wr32(d + 8, handle);
      CHECK(ioctl(as, IOWR(0x41u, 0x06u, 40), d) == 0);
      va[i] = rd64(d + 32);
    }
    CHECK(va[0] == gpu_va);
    CHECK(va[1] != gpu_va && va[2] != gpu_va && va[1] != va[2]);
    uint64_t guest = 0, run = 0;
    CHECK(nvdrv_gpu_translate(&g_emu.nvdrv, va[0] + 0x40, &guest, &run) && guest == stack + 0x10040);
    for (uint32_t i = 0; i < 3u; i++) {
      memset(d, 0, sizeof(d));
      wr64(d, va[i]);
      CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == 0);
    }
    /* Another buffer of the same size never takes them. */
    memset(d, 0, sizeof(d));
    wr32(d + 4, 0xFFFFFFFFu); wr32(d + 8, handle); wr64(d + 16, 0x1000); wr64(d + 24, 0xF000);
    CHECK(ioctl(as, IOWR(0x41u, 0x06u, 40), d) == 0);
    const uint64_t other = rd64(d + 32);
    CHECK(other != va[0] && other != va[1] && other != va[2]);
    memset(d, 0, sizeof(d));
    wr64(d, other);
    CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == 0);
  }

  /* Page kinds: a mapping's own, a part given another one by a second
   * MAP_BUFFER_EX (flag 0x100), the handle's where the game leaves it to
   * that, a REMAP entry's; a part goes with its mapping. */
  {
    const uint64_t at = 0x18000000ull, sparse = 0x18100000ull;
    const Nvdrv_State *const nv = &g_emu.nvdrv;
    /* A part: the mapping's VA in `offset`, where it begins from there in
     * `buffer_offset` (libnx's nvAddressSpaceModify). */
    const struct { uint32_t flags, kind; uint64_t into, size, base; uint32_t result; } maps[9] = {
        {1u, 0xFEu, 0, 0x10000, 0, 0},                       /* the buffer, generic block-linear */
        {0x100u, 0xDBu, 0x2000, 0x3000, 0, 0},               /* a part, compressed colour */
        {0x100u, 0x00u, 0x1000, 0x1000, 0x2000, 0},          /* a part of that part, plain; named from inside the mapping */
        {0x100u, 0x00u, 0xF000, 0x2000, 0, NV_BAD_VALUE},    /* past its end */
        {0x100u, 0x00u, 0x11000, 0x1000, 0, NV_BAD_VALUE},   /* behind it */
        {0x100u, 0x00u, ~0xFFFull, 0x2000, 0x8000, NV_BAD_VALUE}, /* sums that wrap round into it */
        {0x100u, 0x00u, 0x1000, ~0ull, 0, NV_BAD_VALUE},
        {0x100u, 0x00u, 0, 0x1000, 0x10000, NV_BAD_VALUE},   /* no mapping there */
        {0x100u, 0xFFFFFFFFu, 0x8000, 0x1000, 0, 0}};        /* the handle's kind */
    for (uint32_t i = 0; i < 9u; i++) {
      memset(d, 0, sizeof(d));
      wr32(d, maps[i].flags); wr32(d + 4, maps[i].kind); wr32(d + 8, maps[i].flags == 1u ? handle : 0u);
      wr64(d + 16, maps[i].into); wr64(d + 24, maps[i].size); wr64(d + 32, at + maps[i].base);
      CHECK(ioctl(as, IOWR(0x41u, 0x06u, 40), d) == maps[i].result);
    }
    const struct { uint64_t offset; uint32_t kind; uint64_t bytes; } want[7] = {
        {0x10, 0xFEu, 0x1FF0}, {0x2000, 0xDBu, 0x1000}, {0x3800, 0x00u, 0x800},  {0x4000, 0xDBu, 0x1000},
        {0x5000, 0xFEu, 0x3000}, {0x8000, 0x00u, 0x1000}, {0x9000, 0xFEu, 0x7000}};
    uint32_t kind = 0;
    uint64_t bytes = 0;
    for (uint32_t i = 0; i < 7u; i++) {
      CHECK(nvdrv_gpu_page_kind(nv, at + want[i].offset, &kind, &bytes));
      CHECK(kind == want[i].kind && bytes == want[i].bytes);
    }
    CHECK(!nvdrv_gpu_page_kind(nv, at + 0x10000, &kind, &bytes));
    const Gpu_Memory memory = nvdrv_gpu_memory(&g_emu.nvdrv);
    CHECK(memory.page_kind && memory.page_kind(memory.user, at + 0x2000, &kind, &bytes) && kind == 0xDBu);
    /* Unmapped, and mapped there again: none of the parts is left. */
    for (uint32_t i = 0; i < 2u; i++) {
      memset(d, 0, sizeof(d));
      wr64(d, at);
      CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == 0);
      if (i) break;
      memset(d, 0, sizeof(d));
      wr32(d, 1u); wr32(d + 4, 0xFFFFFFFFu); wr32(d + 8, handle); wr64(d + 24, 0x10000); wr64(d + 32, at);
      CHECK(ioctl(as, IOWR(0x41u, 0x06u, 40), d) == 0);
      CHECK(nvdrv_gpu_page_kind(nv, at + 0x2000, &kind, &bytes) && kind == 0 && bytes == 0xE000);
    }
    for (uint32_t i = 0; i < nv->kind_part_end; i++) CHECK(nv->kind_parts[i].mapping_seq == 0);
    for (uint32_t i = 0; i < 2u; i++) { /* REMAP one 64 KB page there, then nothing */
      memset(d, 0, sizeof(d));
      d[2] = 0xFEu;
      wr32(d + 4, i ? 0u : handle); wr32(d + 12, (uint32_t)(sparse >> 16)); wr32(d + 16, 1);
      CHECK(ioctl(as, IOWR(0x41u, 0x14u, 20), d) == 0);
      CHECK(nvdrv_gpu_page_kind(nv, sparse, &kind, &bytes) == !i);
      if (!i) CHECK(kind == 0xFEu && bytes == 0x10000);
    }
    /* A newer mapping over the middle of an older one, made by REMAP, then
     * by MAP_BUFFER_EX: a kind is said to reach only up to it. */
    for (uint32_t by_map = 0; by_map < 2u; by_map++) {
      const uint64_t over = sparse + (by_map ? 0x42000u : 0x40000u), size = by_map ? 0x1000u : 0x10000u, all = 0x100000u;
      memset(d, 0, sizeof(d));
      d[2] = 0xFEu;
      wr32(d + 4, handle); wr32(d + 12, (uint32_t)(sparse >> 16)); wr32(d + 16, 16u);
      CHECK(ioctl(as, IOWR(0x41u, 0x14u, 20), d) == 0);
      memset(d, 0, sizeof(d));
      if (by_map) {
        wr32(d, 1u); wr32(d + 8, handle); wr64(d + 24, size); wr64(d + 32, over);
        CHECK(ioctl(as, IOWR(0x41u, 0x06u, 40), d) == 0);
      } else {
        wr32(d + 4, handle); wr32(d + 12, (uint32_t)(over >> 16)); wr32(d + 16, 1u);
        CHECK(ioctl(as, IOWR(0x41u, 0x14u, 20), d) == 0);
      }
      CHECK(nvdrv_gpu_page_kind(nv, sparse + 0x100, &kind, &bytes) && kind == 0xFEu && bytes == over - sparse - 0x100u);
      CHECK(nvdrv_gpu_page_kind(nv, over, &kind, &bytes) && kind == 0 && bytes == size);
      CHECK(nvdrv_gpu_page_kind(nv, over + size, &kind, &bytes) && kind == 0xFEu && bytes == sparse + all - over - size);
      for (uint32_t i = 0; i < 2u; i++) {
        memset(d, 0, sizeof(d));
        wr64(d, i ? over : sparse);
        CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == 0);
      }
    }
  }

  /* The GPU page table (nvdrv.h): fixed-VA maps (flag 1) of the buffer.
   * A whole granule; two mappings sharing one; a newer mapping over an
   * older one wins, and unmapping it brings the older one back. */
  {
    const uint64_t buffer = stack + 0x10000, a_va = 0x10000000ull, shared_va = 0x10020000ull;
    const struct { uint64_t va, size, offset; } maps[4] = {
        {a_va, 0x10000, 0}, {shared_va, 0x1000, 0x2000}, {shared_va + 0x1000, 0x1000, 0x5000}, {a_va, 0x10000, 0x8000}};
    for (uint32_t i = 0; i < 4u; i++) {
      memset(d, 0, sizeof(d));
      wr32(d, 1); wr32(d + 8, handle); wr64(d + 16, maps[i].offset); wr64(d + 24, maps[i].size); wr64(d + 32, maps[i].va);
      CHECK(ioctl(as, IOWR(0x41u, 0x06u, 40), d) == 0 && rd64(d + 32) == maps[i].va);
      if (i == 0) {
        uint64_t guest = 0, run = 0;
        CHECK(nvdrv_gpu_translate(&g_emu.nvdrv, a_va + 0x123, &guest, &run) && guest == buffer + 0x123 && run == 0x10000 - 0x123);
      }
    }
    uint64_t guest = 0, run = 0;
    CHECK(nvdrv_gpu_translate(&g_emu.nvdrv, shared_va + 0x10, &guest, &run) && guest == buffer + 0x2010 && run == 0xFF0);
    CHECK(nvdrv_gpu_translate(&g_emu.nvdrv, shared_va + 0x1010, &guest, &run) && guest == buffer + 0x5010);
    CHECK(!nvdrv_gpu_translate(&g_emu.nvdrv, shared_va + 0x2000, &guest, &run)); /* the granule's unmapped rest */
    CHECK(nvdrv_gpu_translate(&g_emu.nvdrv, a_va + 0x40, &guest, &run) && guest == buffer + 0x8040);
    memset(d, 0, sizeof(d));
    wr64(d, a_va);
    CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == 0); /* the first match by VA: map 0 */
    CHECK(nvdrv_gpu_translate(&g_emu.nvdrv, a_va + 0x40, &guest, &run) && guest == buffer + 0x8040);
    CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == 0); /* map 3 */
    CHECK(!nvdrv_gpu_translate(&g_emu.nvdrv, a_va + 0x40, &guest, &run));
    wr64(d, shared_va);
    CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == 0);
    CHECK(!nvdrv_gpu_translate(&g_emu.nvdrv, shared_va + 0x10, &guest, &run));
    CHECK(nvdrv_gpu_translate(&g_emu.nvdrv, shared_va + 0x1010, &guest, &run) && guest == buffer + 0x5010);
    wr64(d, shared_va + 0x1000);
    CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == 0);
    /* An older two-granule mapping under a newer one-granule mapping. */
    const uint64_t old_va = 0x10100000ull;
    const uint64_t layered[2][3] = {{old_va, 0x20000, 0}, {old_va + 0x10000, 0x10000, 0x8000}};
    for (uint32_t i = 0; i < 2u; i++) {
      memset(d, 0, sizeof(d));
      wr32(d, 1); wr32(d + 8, handle); wr64(d + 16, layered[i][2]); wr64(d + 24, layered[i][1]); wr64(d + 32, layered[i][0]);
      CHECK(ioctl(as, IOWR(0x41u, 0x06u, 40), d) == 0);
    }
    CHECK(nvdrv_gpu_translate(&g_emu.nvdrv, old_va + 0x10040, &guest, &run) && guest == buffer + 0x8040);
    memset(d, 0, sizeof(d));
    wr64(d, old_va + 0x10000);
    CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == 0);
    CHECK(nvdrv_gpu_translate(&g_emu.nvdrv, old_va + 0x10040, &guest, &run) && guest == buffer + 0x10040);
    CHECK(nvdrv_gpu_translate(&g_emu.nvdrv, old_va + 0x10080, &guest, &run) && guest == buffer + 0x10080); /* re-entered */
    wr64(d, old_va);
    CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == 0);
    /* A newer partial mapping over an older whole-granule one leaves the
     * granule shared: the newer is in effect where it reaches, the older
     * elsewhere - whatever their slot order. */
    const uint64_t mixed_va = 0x10180000ull;
    const uint64_t overlap[2][3] = {{mixed_va, 0x10000, 0x8000}, {mixed_va + 0x8000, 0x4000, 0}};
    for (uint32_t i = 0; i < 2u; i++) {
      memset(d, 0, sizeof(d));
      wr32(d, 1); wr32(d + 8, handle); wr64(d + 16, overlap[i][2]); wr64(d + 24, overlap[i][1]); wr64(d + 32, overlap[i][0]);
      CHECK(ioctl(as, IOWR(0x41u, 0x06u, 40), d) == 0);
    }
    for (uint32_t pass = 0; pass < 2u; pass++) { /* twice: a remembered last hit must not pick the older one */
      CHECK(nvdrv_gpu_translate(&g_emu.nvdrv, mixed_va + 0x40, &guest, &run) && guest == buffer + 0x8040);
      CHECK(nvdrv_gpu_translate(&g_emu.nvdrv, mixed_va + 0x8040, &guest, &run) && guest == buffer + 0x40);
    }
    for (uint32_t i = 0; i < 2u; i++) {
      memset(d, 0, sizeof(d));
      wr64(d, overlap[1u - i][0]);
      CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == 0);
    }
  }

  /* A mapping keeps the memory it was made over: NVN frees nvmap handles
   * that are still mapped, and the next CREATE may reuse the number for a
   * buffer elsewhere - the old mapping must not follow it. */
  {
    memset(d, 0, sizeof(d));
    wr32(d, 0x1000);
    CHECK(ioctl(nvmap, IOWR(0x01u, 0x01u, 8), d) == 0);
    const uint32_t first = rd32(d + 4);
    memset(d, 0, sizeof(d));
    wr32(d, first); wr32(d + 4, 1); wr32(d + 8, 1); wr32(d + 12, 0x1000); wr64(d + 24, stack + 0x30000);
    CHECK(ioctl(nvmap, IOWR(0x01u, 0x04u, 32), d) == 0);
    const uint64_t pinned_va = 0x10200000ull;
    memset(d, 0, sizeof(d));
    wr32(d, 1); wr32(d + 8, first); wr64(d + 24, 0x1000); wr64(d + 32, pinned_va);
    CHECK(ioctl(as, IOWR(0x41u, 0x06u, 40), d) == 0);
    memset(d, 0, sizeof(d));
    wr32(d, first);
    CHECK(ioctl(nvmap, IOWR(0x01u, 0x05u, 24), d) == 0 && rd32(d + 20) == 0); /* freed */
    /* A freed number is not handed out again at once (the SDK may still
     * hold its record); it comes back only after every other number. */
    memset(d, 0, sizeof(d));
    wr32(d, 0x1000);
    CHECK(ioctl(nvmap, IOWR(0x01u, 0x01u, 8), d) == 0 && rd32(d + 4) != first);
    for (uint32_t n = 0; n < NVMAP_MAX_HANDLES && rd32(d + 4) != first; n++) {
      const uint32_t other = rd32(d + 4);
      memset(d, 0, sizeof(d));
      wr32(d, other);
      CHECK(ioctl(nvmap, IOWR(0x01u, 0x05u, 24), d) == 0);
      memset(d, 0, sizeof(d));
      wr32(d, 0x1000);
      CHECK(ioctl(nvmap, IOWR(0x01u, 0x01u, 8), d) == 0);
    }
    CHECK(rd32(d + 4) == first); /* the number comes back, at last */
    memset(d, 0, sizeof(d));
    wr32(d, first); wr32(d + 4, 1); wr32(d + 8, 1); wr32(d + 12, 0x1000); wr64(d + 24, stack + 0x40000);
    CHECK(ioctl(nvmap, IOWR(0x01u, 0x04u, 32), d) == 0);
    uint64_t guest = 0, run = 0;
    CHECK(nvdrv_gpu_translate(&g_emu.nvdrv, pinned_va + 0x80, &guest, &run) && guest == stack + 0x30080);
    memset(d, 0, sizeof(d));
    wr64(d, pinned_va);
    CHECK(ioctl(as, IOWR(0x41u, 0x05u, 8), d) == 0);
  }

  /* GPU channel: GPFIFO gives a fence; a submission with FENCE_GET completes it. */
  memset(d, 0, sizeof(d));
  wr32(d, 0x800);
  CHECK(ioctl(gpu, IOWR(0x48u, 0x1Au, 32), d) == 0);
  const uint32_t syncpoint = rd32(d + 12);
  CHECK(syncpoint != 0);
  memset(d, 0, sizeof(d));
  wr32(d + 8, 1); wr32(d + 12, 1u << 1); wr64(d + 24, 0x2000000000000000ull);
  g_emu.scheduler.device_poke = 0;
  CHECK(ioctl(gpu, IOWR(0x48u, 0x08u, 32), d) == 0);
  CHECK(rd32(d + 16) == syncpoint && rd32(d + 20) == 1);
  CHECK(g_emu.scheduler.device_poke == 1u); /* its waiters are looked at now, not at the next device time */
  test_poke_follows_the_value();

  /* nvhost-ctrl sees it: read 1, wait(1) ok, wait(5) times out. */
  memset(d, 0, sizeof(d));
  wr32(d, syncpoint);
  CHECK(ioctl(ctrl, IOWR(0x00u, 0x14u, 8), d) == 0 && rd32(d + 4) == 1);
  memset(d, 0, sizeof(d));
  wr32(d, syncpoint); wr32(d + 4, 1); wr32(d + 8, 0xFFFFFFFFu);
  CHECK(ioctl(ctrl, IOWR(0x00u, 0x1Du, 16), d) == 0 && rd32(d + 12) == 1);
  wr32(d + 4, 5);
  CHECK(ioctl(ctrl, IOWR(0x00u, 0x1Du, 16), d) == NV_TIMEOUT);

  /* KICKOFF_PB through Ioctl2: the entries come in the second buffer,
   * more than the 14-bit size field could carry (Animal Crossing passes
   * ~2800). Each runs a two-word pushbuffer: one host NOP. */
  {
    memset(d, 0, sizeof(d));
    wr32(d, 0x1000);
    CHECK(ioctl(nvmap, IOWR(0x01u, 0x01u, 8), d) == 0);
    const uint32_t pb = rd32(d + 4);
    memset(d, 0, sizeof(d));
    wr32(d, pb); wr32(d + 4, 1); wr32(d + 8, 1); wr32(d + 12, 0x1000); wr64(d + 24, stack + 0x50000);
    CHECK(ioctl(nvmap, IOWR(0x01u, 0x04u, 32), d) == 0);
    const uint64_t pb_va = 0x10300000ull;
    memset(d, 0, sizeof(d));
    wr32(d, 1); wr32(d + 8, pb); wr64(d + 24, 0x1000); wr64(d + 32, pb_va);
    CHECK(ioctl(as, IOWR(0x41u, 0x06u, 40), d) == 0);
    const uint32_t big = open_device("/dev/nvhost-gpu"); /* its own channel and syncpoint */
    CHECK(big != 0xFFFFFFFFu);
    memset(d, 0, sizeof(d));
    wr32(d, 0x800);
    CHECK(ioctl(big, IOWR(0x48u, 0x1Au, 32), d) == 0);
    const uint32_t big_syncpoint = rd32(d + 12);
    CHECK(big_syncpoint != 0 && big_syncpoint != syncpoint);
    const uint32_t nop[2] = {(1u << 29) | (1u << 16) | 2u, 0}; /* incrementing, 1 word, host method 2 (NOP) */
    CHECK_OK(vmm_write_block(g_emu.vmm, stack + 0x50000, nop, sizeof(nop)));
    enum { ENTRIES = 3000 };
    const uint64_t entries_gva = stack + 0x60000;
    for (uint32_t i = 0; i < ENTRIES; i++) {
      const uint64_t entry = pb_va | ((uint64_t)2u << 42);
      CHECK_OK(vmm_write_block(g_emu.vmm, entries_gva + i * 8u, &entry, 8));
    }
    memset(d, 0, sizeof(d));
    wr32(d + 8, ENTRIES); wr32(d + 12, 1u << 1);
    const uint32_t request = IOWR(0x48u, 0x1Bu, 24);
    CHECK_OK(vmm_write_block(g_emu.vmm, g_in_gva, d, 24));
    const uint32_t in[2] = {big, request};
    Test_Ipc_Message m;
    memset(&m, 0, sizeof(m));
    m.sends[0] = (Test_Ipc_Buffer){g_in_gva, 24, 0};
    m.sends[1] = (Test_Ipc_Buffer){entries_gva, ENTRIES * 8u, 0};
    m.send_count = 2;
    m.receives[0] = (Test_Ipc_Buffer){g_out_gva, 24, 0};
    m.receive_count = 1;
    uint64_t methods = 0;
    for (uint32_t i = 0; i < NVDRV_MAX_CHANNELS; i++) methods += g_emu.nvdrv.channels[i].methods;
    CHECK(rd32(call(11, in, sizeof(in), &m).data) == 0); /* Ioctl2 */
    for (uint32_t i = 0; i < NVDRV_MAX_CHANNELS; i++) methods -= g_emu.nvdrv.channels[i].methods;
    CHECK(0u - methods == ENTRIES);
    CHECK_OK(vmm_read_block(g_emu.vmm, g_out_gva, d, 24));
    CHECK(rd32(d + 16) == big_syncpoint && rd32(d + 20) == 1);
    CHECK(syncpoint_reached(&g_emu.nvdrv.syncpoints, big_syncpoint, 1));
  }

  /* VIC (and NVDEC: its first ioctl is SET_NVMAP_FD, type 0x48): one
   * 20-byte syncpoint-increment entry of 2 -> fence threshold 2. */
  memset(d, 0, sizeof(d));
  wr32(d, nvmap);
  CHECK(ioctl(vic, IOW(0x48u, 0x01u, 4), d) == 0);
  memset(d, 0, sizeof(d));
  wr32(d + 8, 1); wr32(d + 12, 1);              /* 1 incr, 1 fence */
  wr32(d + 16, 0); wr32(d + 20, 2);             /* syncpt_incrs[0] = {id (own), 2, waitbase, next, prev} */
  wr32(d + 24, 0xFFFFFFFFu); wr32(d + 28, 0xFFFFFFFFu); wr32(d + 32, 0xFFFFFFFFu);
  CHECK(ioctl(vic, IOWR(0x00u, 0x01u, 40), d) == 0 && rd32(d + 36) == 2);
  memset(d, 0, sizeof(d));
  CHECK(ioctl(vic, IOWR(0x00u, 0x02u, 8), d) == 0 && rd32(d + 4) != 0 && rd32(d + 4) != syncpoint);
  CHECK(syncpoint_reached(&g_emu.nvdrv.syncpoints, rd32(d + 4), 2)); /* VIC: at once */

  /* NVDEC: the same submit's increment lands a frame's decode time later -
   * not reached yet, due at the next device wake, reached after a poll
   * past it. */
  {
    const uint32_t nvdec = open_device("/dev/nvhost-nvdec");
    CHECK(nvdec != 0xFFFFFFFFu);
    memset(d, 0, sizeof(d));
    wr32(d, nvmap);
    CHECK(ioctl(nvdec, IOW(0x48u, 0x01u, 4), d) == 0);
    memset(d, 0, sizeof(d));
    wr32(d + 8, 1); wr32(d + 12, 1);
    wr32(d + 16, 0); wr32(d + 20, 1);
    wr32(d + 24, 0xFFFFFFFFu); wr32(d + 28, 0xFFFFFFFFu); wr32(d + 32, 0xFFFFFFFFu);
    const uint64_t submitted = g_emu.scheduler.ticks;
    CHECK(ioctl(nvdec, IOWR(0x00u, 0x01u, 40), d) == 0 && rd32(d + 36) == 1);
    memset(d, 0, sizeof(d));
    CHECK(ioctl(nvdec, IOWR(0x00u, 0x02u, 8), d) == 0);
    const uint32_t decode_syncpoint = rd32(d + 4);
    CHECK(!syncpoint_reached(&g_emu.nvdrv.syncpoints, decode_syncpoint, 1));
    const uint64_t due = nvdrv_next_wake(&g_emu.nvdrv);
    CHECK(due > submitted && due != UINT64_MAX);
    g_emu.scheduler.ticks = due - 1u;
    nvdrv_poll_completions(&g_emu.nvdrv, &g_emu.hle);
    CHECK(!syncpoint_reached(&g_emu.nvdrv.syncpoints, decode_syncpoint, 1));
    g_emu.scheduler.ticks = due;
    nvdrv_poll_completions(&g_emu.nvdrv, &g_emu.hle);
    CHECK(syncpoint_reached(&g_emu.nvdrv.syncpoints, decode_syncpoint, 1));
    CHECK(nvdrv_next_wake(&g_emu.nvdrv) == UINT64_MAX);
  }
  /* MAP_BUFFER: a 12-byte header, then {handle, address out} - ten maps in
   * 0x5C bytes, as the SDK's video decoder sends them. */
  memset(d, 0, sizeof(d));
  wr32(d, 10);
  for (uint32_t i = 0; i < 10u; i++) wr32(d + 12 + i * 8u, handle);
  CHECK(ioctl(vic, IOWR(0x00u, 0x09u, 0x5C), d) == 0);
  /* Addresses are IOVAs (nvdec.h): one stable, nonzero, aligned IOVA per handle. */
  const uint32_t iova = rd32(d + 16);
  CHECK(iova != 0 && (iova & 0xFFu) == 0);
  for (uint32_t i = 0; i < 10u; i++) CHECK(rd32(d + 12 + i * 8u + 4u) == iova);
  /* A buffer freed while still mapped is the first to give up its place. */
  {
    memset(d, 0, sizeof(d));
    wr32(d, 0x2000);
    CHECK(ioctl(nvmap, IOWR(0x01u, 0x01u, 8), d) == 0);
    const uint32_t gone = rd32(d + 4);
    memset(d, 0, sizeof(d));
    wr32(d, gone); wr32(d + 12, 0x1000); wr64(d + 24, 0x80004000ull);
    CHECK(ioctl(nvmap, IOWR(0x01u, 0x04u, 32), d) == 0);
    memset(d, 0, sizeof(d));
    wr32(d, 1); wr32(d + 12, gone);
    CHECK(ioctl(vic, IOWR(0x00u, 0x09u, 20), d) == 0 && rd32(d + 16) != 0);
    const Mm_Iova *table = &g_emu.nvdrv.iova;
    const Mm_Iova_Map *map = NULL;
    for (uint32_t i = 0; i < MM_MAX_IOVA_MAPS; i++) if (table->maps[i].handle == gone) map = &table->maps[i];
    CHECK(map && map->refs == 1u && map->used != 0);
    memset(d, 0, sizeof(d));
    wr32(d, gone);
    CHECK(ioctl(nvmap, IOWR(0x01u, 0x05u, 24), d) == 0 && rd32(d + 20) == 0);
    CHECK(map->refs == 0 && map->used == 0);
  }

  /* Characteristics: GM20B. */
  memset(d, 0, sizeof(d));
  wr64(d, 0xA0);
  CHECK(ioctl(ctrl_gpu, IOWR(0x47u, 0x05u, 0xB0), d) == 0);
  CHECK(rd32(d + 16) == 0x120 && rd32(d + 16 + 0x5C) == 0xB197 && rd64(d + 16 + 0x90) == 0x6230326D67ull);

  /* Ioctl3 (the Nintendo SDK's NvRm): the characteristics land in the
   * second output buffer. */
  {
    memset(d, 0, sizeof(d));
    wr64(d, 0xA0);
    CHECK_OK(vmm_write_block(g_emu.vmm, g_in_gva, d, 0xB0));
    const uint64_t extra_gva = g_out_gva + 0x800u;
    CHECK_OK(vmm_write_block(g_emu.vmm, extra_gva, d, 0xA0)); /* zeros */
    const uint32_t in3[2] = {ctrl_gpu, IOWR(0x47u, 0x05u, 0xB0)};
    Test_Ipc_Message m3;
    memset(&m3, 0, sizeof(m3));
    m3.sends[0] = (Test_Ipc_Buffer){g_in_gva, 0xB0, 0};
    m3.send_count = 1;
    m3.receives[0] = (Test_Ipc_Buffer){g_out_gva, 0xB0, 0};
    m3.receives[1] = (Test_Ipc_Buffer){extra_gva, 0xA0, 0};
    m3.receive_count = 2;
    const Test_Ipc_Reply r3 = call(12, in3, sizeof(in3), &m3);
    CHECK(rd32(r3.data) == 0);
    uint8_t chars[0xA0];
    CHECK_OK(vmm_read_block(g_emu.vmm, extra_gva, chars, sizeof(chars)));
    CHECK(rd32(chars) == 0x120 && rd32(chars + 0x5C) == 0xB197);
  }
  /* ZCULL_GET_INFO: GM20B's geometry (NVN sizes zcull storage from it). */
  memset(d, 0, sizeof(d));
  CHECK(ioctl(ctrl_gpu, IOWR(0x47u, 0x02u, 0x28), d) == 0);
  CHECK(rd32(d) == 0x20 && rd32(d + 0x08) == 0x400 && rd32(d + 0x0C) == 0x800 && rd32(d + 0x24) == 0x10);
  /* NUM_VSMS: two SMs. */
  memset(d, 0, sizeof(d));
  CHECK(ioctl(ctrl_gpu, IOWR(0x47u, 0x13u, 8), d) == 0 && rd32(d) == 2);

  /* EVENT_WAIT_ASYNC: event from QueryEvent, signalled by a completion
   * posted to the GPU completion ring and drained by nvdrv. */
  const uint32_t query_in[2] = {ctrl, 3};
  Test_Ipc_Reply q = call(4, query_in, sizeof(query_in), NULL);
  CHECK(rd32(q.data) == 0 && q.copy_count == 1);
  Kernel_Event *event = (Kernel_Event *)handle_table_get(&g_emu.process.handles, q.copy_handles[0],
                                                         KERNEL_OBJECT_EVENT_READABLE);
  CHECK(event != NULL && !event->signaled);
  memset(d, 0, sizeof(d));
  wr32(d, syncpoint); wr32(d + 4, 2); wr32(d + 8, 0xFFFFFFFFu); wr32(d + 12, 3);
  CHECK(ioctl(ctrl, IOWR(0x00u, 0x1Eu, 16), d) == NV_TIMEOUT);
  nvdrv_poll_completions(&g_emu.nvdrv, &g_emu.hle);
  CHECK(!event->signaled);
  CHECK(completion_ring_push(syncpoint, 2));
  nvdrv_poll_completions(&g_emu.nvdrv, &g_emu.hle);
  CHECK(event->signaled);
  /* Re-arming the slot for a later threshold clears the old signal: the
   * next waiter sleeps until its own completion. */
  const uint32_t other_syncpoint = SYNCPOINT_COUNT - 1u;
  memset(d, 0, sizeof(d));
  wr32(d, other_syncpoint); wr32(d + 4, 1); wr32(d + 8, 0xFFFFFFFFu); wr32(d + 12, 3);
  CHECK(ioctl(ctrl, IOWR(0x00u, 0x1Eu, 16), d) == NV_TIMEOUT);
  CHECK(!event->signaled);
  CHECK(completion_ring_push(other_syncpoint, 1));
  nvdrv_poll_completions(&g_emu.nvdrv, &g_emu.hle);
  CHECK(event->signaled);

  /* EVENT_WAIT (NVN's fence wait): reached -> the value; not reached ->
   * "try again" with {syncpoint << 16 | a registered event slot}, and that
   * slot's event is signalled on completion. No registered slot: 0. */
  memset(d, 0, sizeof(d));
  wr32(d, syncpoint); wr32(d + 4, 2); wr32(d + 8, 0xFFFFFFFFu);
  CHECK(ioctl(ctrl, IOWR(0x00u, 0x1Du, 16), d) == 0 && rd32(d + 12) == 2);
  memset(d, 0, sizeof(d));
  wr32(d, syncpoint); wr32(d + 4, 3); wr32(d + 8, 0xFFFFFFFFu);
  CHECK(ioctl(ctrl, IOWR(0x00u, 0x1Du, 16), d) == NV_TIMEOUT && rd32(d + 12) == 0);
  const uint32_t slot5 = 5;
  memset(d, 0, sizeof(d));
  wr32(d, slot5);
  CHECK(ioctl(ctrl, IOWR(0x00u, 0x1Fu, 4), d) == 0); /* EVENT_REGISTER */
  const uint32_t query5[2] = {ctrl, 0x10000000u | slot5};
  q = call(4, query5, sizeof(query5), NULL);
  Kernel_Event *event5 = (Kernel_Event *)handle_table_get(&g_emu.process.handles, q.copy_handles[0],
                                                          KERNEL_OBJECT_EVENT_READABLE);
  CHECK(event5 != NULL && !event5->signaled);
  memset(d, 0, sizeof(d));
  wr32(d, syncpoint); wr32(d + 4, 3); wr32(d + 8, 0xFFFFFFFFu);
  CHECK(ioctl(ctrl, IOWR(0x00u, 0x1Du, 16), d) == NV_TIMEOUT && rd32(d + 12) == ((syncpoint << 16) | slot5));
  CHECK(completion_ring_push(syncpoint, 3));
  nvdrv_poll_completions(&g_emu.nvdrv, &g_emu.hle);
  CHECK(event5->signaled);

  /* Event slots belong to their nvhost-ctrl fd: a second fd's slot 5 is
   * another event, and arming it leaves the first fd's wait alone. */
  {
    const uint32_t ctrl2 = open_device("/dev/nvhost-ctrl");
    CHECK(ctrl2 != 0xFFFFFFFFu && ctrl2 != ctrl);
    const uint32_t query2[2] = {ctrl2, 0x10000000u | slot5};
    q = call(4, query2, sizeof(query2), NULL);
    Kernel_Event *event2 = (Kernel_Event *)handle_table_get(&g_emu.process.handles, q.copy_handles[0],
                                                            KERNEL_OBJECT_EVENT_READABLE);
    CHECK(event2 != NULL && event2 != event5);
    memset(d, 0, sizeof(d));
    wr32(d, syncpoint); wr32(d + 4, 4); wr32(d + 8, 0xFFFFFFFFu); wr32(d + 12, slot5);
    CHECK(ioctl(ctrl, IOWR(0x00u, 0x1Eu, 16), d) == NV_TIMEOUT);
    CHECK(!event5->signaled);
    memset(d, 0, sizeof(d));
    wr32(d, other_syncpoint); wr32(d + 4, 2); wr32(d + 8, 0xFFFFFFFFu); wr32(d + 12, slot5);
    CHECK(ioctl(ctrl2, IOWR(0x00u, 0x1Eu, 16), d) == NV_TIMEOUT);
    CHECK(completion_ring_push(syncpoint, 4));
    nvdrv_poll_completions(&g_emu.nvdrv, &g_emu.hle);
    CHECK(event5->signaled && !event2->signaled);
    CHECK(completion_ring_push(other_syncpoint, 2));
    nvdrv_poll_completions(&g_emu.nvdrv, &g_emu.hle);
    CHECK(event2->signaled);
    /* SYNCPT_CLEAR_EVENT_WAIT with the QueryEvent form of the id cancels
     * the wait: its completion signals nothing. */
    memset(d, 0, sizeof(d));
    wr32(d, other_syncpoint); wr32(d + 4, 3); wr32(d + 8, 0xFFFFFFFFu); wr32(d + 12, slot5);
    CHECK(ioctl(ctrl2, IOWR(0x00u, 0x1Eu, 16), d) == NV_TIMEOUT && !event2->signaled);
    memset(d, 0, sizeof(d));
    wr32(d, 0x10000000u | slot5);
    CHECK(ioctl(ctrl2, IOWR(0x00u, 0x1Cu, 4), d) == 0);
    CHECK(completion_ring_push(other_syncpoint, 3));
    nvdrv_poll_completions(&g_emu.nvdrv, &g_emu.hle);
    CHECK(!event2->signaled);
    CHECK(rd32(call(2, &ctrl2, 4, NULL).data) == 0);
  }

  /* nvmap free: first leaves the FROM_ID reference, second frees. */
  memset(d, 0, sizeof(d));
  wr32(d, handle);
  CHECK(ioctl(nvmap, IOWR(0x01u, 0x05u, 24), d) == 0 && rd32(d + 20) == 1 && rd64(d + 8) == stack + 0x10000);
  memset(d, 0, sizeof(d));
  wr32(d, handle);
  CHECK(ioctl(nvmap, IOWR(0x01u, 0x05u, 24), d) == 0 && rd32(d + 20) == 0);
  CHECK(ioctl(nvmap, IOWR(0x01u, 0x05u, 24), d) == NV_BAD_VALUE);

  /* Close; a closed fd is rejected. */
  CHECK(rd32(call(2, &gpu, 4, NULL).data) == 0);
  CHECK(ioctl(gpu, IOWR(0x48u, 0x08u, 32), d) == NV_BAD_VALUE);
  CHECK(g_emu.nvdrv.ioctl_count > 20);

  /* A full table fails the call, and says so. */
  CHECK(log_limit_hits(LOG_LIMIT_GPU_MEMORY) == 0);
  uint32_t made = 0, error = 0;
  while (made <= NVMAP_MAX_HANDLES && !error) {
    memset(d, 0, sizeof(d));
    wr32(d, 0x1000u);
    error = ioctl(nvmap, IOWR(0x01u, 0x01u, 8), d);
    made += !error;
  }
  CHECK(error && made < NVMAP_MAX_HANDLES + 1u && log_limit_hits(LOG_LIMIT_GPU_MEMORY) == 1u);
  uint32_t files = 0;
  while (files <= NVDRV_MAX_FDS && open_device("/dev/nvhost-vic") != 0xFFFFFFFFu) files++;
  CHECK(files < NVDRV_MAX_FDS && log_limit_hits(LOG_LIMIT_GPU_MEMORY) == 2u);

  emulator_destroy(&g_emu);
  printf("[nvdrv_test] passed\n");
  return 0;
}

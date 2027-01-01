/**
 * The boot-path services over real IPC (§12): vi + the BufferQueue down to
 * composited pixels, fsp-srv on the SD card, time (calendar math and the
 * clock shared memory), set:sys, apm, and am's message queue and storages.
 * Request layouts are libnx's (its services and display sources), restated.
 */
#define CHECK_NAME "services_test"
#define _POSIX_C_SOURCE 200809L /* nanosleep under -std=c11 */

#include "check.h"

#include "audio/audio_ring.h"
#include "common/log.h"
#include "gpu/block_linear.h"
#include "gpu/framebuffer.h"
#include "hle/kernel/handle_table.h"
#include "hle/kernel/svc_thread.h"
#include "hwopus_vectors.h"
#include "ipc_fixtures.h"
#include "hle/fs/system_data.h"

#include <math.h>
#include <string.h>
#include <time.h>

static Emulator g_emu;
static uint8_t g_reply[TEST_IPC_BUFFER_BYTES];
static uint64_t g_scratch; /* guest scratch: [g_scratch, +0x40000) */

#define SCRATCH(off) (g_scratch + (off))

static Test_Ipc_Reply call_ex(uint32_t handle, uint32_t command, const void *payload, uint32_t size,
                              const Test_Ipc_Message *extra, uint32_t expect_result) {
  Test_Ipc_Message m;
  if (extra) m = *extra;
  else memset(&m, 0, sizeof(m));
  m.framing = TEST_IPC_CMIF;
  m.command_id = command;
  m.payload = payload;
  m.payload_size = size;
  CHECK(ipc_fixture_send(&g_emu, handle, &m, g_reply) == 0);
  Test_Ipc_Reply reply;
  test_ipc_parse_reply(g_reply, TEST_IPC_CMIF, false, 0, &reply);
  CHECK(reply.sfco_ok);
  if (reply.result != expect_result) {
    fprintf(stderr, "[services_test] command %u: result 0x%x, expected 0x%x\n", command, reply.result, expect_result);
    CHECK(reply.result == expect_result);
  }
  return reply;
}

static Test_Ipc_Reply call(uint32_t handle, uint32_t command, const void *payload, uint32_t size,
                           const Test_Ipc_Message *extra) {
  return call_ex(handle, command, payload, size, extra, 0);
}

static uint32_t object(uint32_t handle, uint32_t command, const void *payload, uint32_t size) {
  const Test_Ipc_Reply reply = call(handle, command, payload, size, NULL);
  CHECK(reply.move_count == 1);
  return reply.move_handles[0];
}

static uint32_t service(const char *name) {
  static uint32_t sm;
  if (!sm) {
    CHECK(ipc_fixture_connect(&g_emu, "sm:", &sm) == 0);
    Test_Ipc_Message m;
    memset(&m, 0, sizeof(m));
    m.send_pid = true;
    (void)call(sm, 0, NULL, 0, &m);
  }
  uint64_t wire = 0;
  memcpy(&wire, name, strlen(name));
  return object(sm, 1, &wire, sizeof(wire));
}

static Test_Ipc_Message with_x(uint64_t gva, uint64_t size) {
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.statics[0] = (Test_Ipc_Buffer){gva, size, 0};
  m.static_count = 1;
  return m;
}

static uint64_t rd64(uint64_t gva) {
  uint64_t v = 0;
  CHECK_OK(vmm_read64(g_emu.vmm, gva, &v));
  return v;
}
static uint32_t rd32(uint64_t gva) {
  uint32_t v = 0;
  CHECK_OK(vmm_read32(g_emu.vmm, gva, &v));
  return v;
}

/* ------------------------------------------------------------------ */
/* nfp: the virtual amiibo reader (nfp.h).                             */
/* ------------------------------------------------------------------ */

#define NFP_OUT SCRATCH(0x30000)
#define NFP_IN SCRATCH(0x30400)
#define NFP_TEST_ACCESS_ID 0x1234abcdu
#define NFP_TEST_DUMP_BYTES 540u

static Test_Ipc_Message nfp_out(uint64_t size) {
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.receives[0] = (Test_Ipc_Buffer){NFP_OUT, size, 0};
  m.receive_count = 1;
  return m;
}

static Test_Ipc_Message nfp_in(const void *bytes, uint64_t size) {
  CHECK_OK(vmm_write_block(g_emu.vmm, NFP_IN, bytes, size));
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.sends[0] = (Test_Ipc_Buffer){NFP_IN, size, 0};
  m.send_count = 1;
  return m;
}

/* The flow a title runs when it asks for an amiibo: list the reader,
 * attach its events, search, see the figure, mount it, read its id, then
 * its application area: missing at first (create it), then read back
 * and rewritten; taking the figure off signals the title. */
static void test_nfp(void) {
  const uint32_t user = object(service("nfp:user"), 0, NULL, 0);
  CHECK(call(user, 0, NULL, 0, NULL).result == 0);
  CHECK(test_le32(call(user, 19, NULL, 0, NULL).data) == NFP_STATE_INITIALIZED);
  Test_Ipc_Message out = nfp_out(sizeof(uint64_t));
  CHECK(test_le32(call(user, 2, NULL, 0, &out).data) == 1);
  const uint64_t device = rd64(NFP_OUT);
  CHECK(device == NFP_DEVICE_HANDLE);
  CHECK(call(user, 17, &device, sizeof(device), NULL).copy_count == 1);
  CHECK(call(user, 18, &device, sizeof(device), NULL).copy_count == 1);
  const uint64_t stranger = device + 1u;
  (void)call_ex(user, 3, &stranger, sizeof(stranger), NULL, NFP_RESULT_DEVICE_NOT_FOUND);
  /* Searching, nothing on the reader: no figure to mount. */
  CHECK(call(user, 3, &device, sizeof(device), NULL).result == 0);
  CHECK(test_le32(call(user, 20, &device, sizeof(device), NULL).data) == NFP_DEVICE_SEARCHING);
  uint8_t mount[16];
  memset(mount, 0, sizeof(mount));
  memcpy(mount, &device, sizeof(device));
  (void)call_ex(user, 5, mount, sizeof(mount), NULL, NFP_RESULT_WRONG_DEVICE_STATE);
  /* The player taps a figure: a tag dump with its UID and figure id. */
  uint8_t dump[NFP_TEST_DUMP_BYTES];
  memset(dump, 0xee, sizeof(dump));
  const uint8_t uid[NFP_UID_BYTES] = {0x04, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66};
  memcpy(dump, uid, 3);
  memcpy(dump + 4, uid + 3, 4);
  const uint8_t id[NFP_ID_BYTES] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x02};
  memcpy(dump + NFP_DUMP_ID, id, sizeof(id));
  CHECK(!emulator_amiibo_tap(&g_emu, dump, NFP_DUMP_MIN_BYTES - 1u, NULL, NULL));
  CHECK(emulator_amiibo_tap(&g_emu, dump, sizeof(dump), "Fox McCloud of Corneria", NULL));
  CHECK(!g_emu.nfp.activate->signaled); /* not before the run loop's update */
  nfp_update(&g_emu.nfp, &g_emu.hle);
  CHECK(g_emu.nfp.activate->signaled);
  CHECK(test_le32(call(user, 20, &device, sizeof(device), NULL).data) == NFP_DEVICE_TAG_FOUND);
  out = nfp_out(0x58);
  CHECK(call(user, 13, &device, sizeof(device), &out).result == 0);
  uint8_t info[0x58];
  CHECK_OK(vmm_read_block(g_emu.vmm, NFP_OUT, info, sizeof(info)));
  CHECK(memcmp(info, uid, sizeof(uid)) == 0 && info[10] == NFP_UID_BYTES);
  CHECK(call(user, 5, mount, sizeof(mount), NULL).result == 0);
  CHECK(test_le32(call(user, 20, &device, sizeof(device), NULL).data) == NFP_DEVICE_TAG_MOUNTED);
  /* ModelInfo: character 01 02 and variant 3 as on the tag (not swapped:
   * MK8 Deluxe reads Link's 01 00 as Luigi's 00 01 otherwise), series 7,
   * model 0x0506 as a number, type 4. */
  out = nfp_out(0x40);
  CHECK(call(user, 16, &device, sizeof(device), &out).result == 0);
  uint8_t model[0x40];
  CHECK_OK(vmm_read_block(g_emu.vmm, NFP_OUT, model, sizeof(model)));
  CHECK(model[0] == 0x01 && model[1] == 0x02 && model[2] == 0x03 && model[3] == 0x07 && model[4] == 0x06 &&
        model[5] == 0x05 && model[6] == 0x04);
  /* RegisterInfo: registered to the console user (social's user Mii),
   * today, under the tap's nickname cut to ten characters. */
  out = nfp_out(0x100);
  CHECK(call(user, 14, &device, sizeof(device), &out).result == 0);
  uint8_t reg[0x100];
  CHECK_OK(vmm_read_block(g_emu.vmm, NFP_OUT, reg, sizeof(reg)));
  uint8_t owner[SOCIAL_MII_CHAR_INFO_BYTES];
  social_user_mii(owner);
  CHECK(memcmp(reg, owner, sizeof(owner)) == 0 && reg[0x10] == 'P'); /* "Player" */
  uint16_t reg_year = 0;
  memcpy(&reg_year, reg + 0x58, sizeof(reg_year));
  CHECK(reg_year == g_emu.nfp.year && reg[0x5a] == g_emu.nfp.month && reg[0x5b] == g_emu.nfp.day);
  CHECK(strcmp((const char *)reg + 0x5c, "Fox McClou") == 0 && reg[0x85] == 0);
  /* Its application area: missing, created, read back, rewritten. */
  uint8_t open[16];
  memset(open, 0, sizeof(open));
  memcpy(open, &device, sizeof(device));
  const uint32_t access_id = NFP_TEST_ACCESS_ID;
  memcpy(open + 8, &access_id, sizeof(access_id));
  (void)call_ex(user, 7, open, sizeof(open), NULL, NFP_RESULT_NO_AREA);
  const char first[] = "hearts:20";
  Test_Ipc_Message in = nfp_in(first, sizeof(first));
  CHECK(call(user, 12, open, sizeof(open), &in).result == 0);
  in = nfp_in(first, sizeof(first));
  (void)call_ex(user, 12, open, sizeof(open), &in, NFP_RESULT_AREA_EXISTS);
  uint8_t other[16];
  memcpy(other, open, sizeof(other));
  other[8] ^= 1u;
  (void)call_ex(user, 7, other, sizeof(other), NULL, NFP_RESULT_WRONG_AREA_ID);
  CHECK(call(user, 7, open, sizeof(open), NULL).result == 0);
  out = nfp_out(NFP_AREA_BYTES);
  CHECK(test_le32(call(user, 8, &device, sizeof(device), &out).data) == NFP_AREA_BYTES);
  char area[NFP_AREA_BYTES];
  CHECK_OK(vmm_read_block(g_emu.vmm, NFP_OUT, area, sizeof(area)));
  CHECK(strcmp(area, first) == 0 && area[NFP_AREA_BYTES - 1u] == 0);
  const char second[] = "hearts:16";
  in = nfp_in(second, sizeof(second));
  CHECK(call(user, 9, &device, sizeof(device), &in).result == 0);
  CHECK(call(user, 10, &device, sizeof(device), NULL).result == 0);
  out = nfp_out(0x40);
  CHECK(call(user, 15, &device, sizeof(device), &out).result == 0);
  CHECK((rd32(NFP_OUT + 4u) & 0xffffu) == 2u); /* written twice: created, flushed */
  CHECK(rd32(NFP_OUT + 8u) == NFP_AREA_BYTES);
  /* The host's record of it follows at the next update. */
  uint8_t record[NFP_AREA_RECORD_BYTES];
  CHECK(emulator_amiibo_area(&g_emu, record) == 0); /* not exported yet */
  nfp_update(&g_emu.nfp, &g_emu.hle);
  const uint32_t seq = emulator_amiibo_area(&g_emu, record);
  CHECK(seq != 0 && (seq & 1u) == 0);
  CHECK(memcmp(record, NFP_AREA_RECORD_MAGIC, 4) == 0 && record[4] == NFP_AREA_RECORD_VERSION);
  CHECK(memcmp(record + NFP_AREA_RECORD_UID, uid, sizeof(uid)) == 0);
  CHECK(test_le32(record + NFP_AREA_RECORD_ACCESS_ID) == NFP_TEST_ACCESS_ID);
  CHECK(record[NFP_AREA_RECORD_COUNTER] == 2u && record[NFP_AREA_RECORD_COUNTER + 1u] == 0u);
  CHECK(strcmp((const char *)record + NFP_AREA_RECORD_DATA, second) == 0);
  nfp_update(&g_emu.nfp, &g_emu.hle);
  CHECK(emulator_amiibo_area(&g_emu, record) == seq); /* no new write, same record */
  /* Taken off: the title hears of it; the area stays with that figure. */
  emulator_amiibo_remove(&g_emu);
  CHECK(!g_emu.nfp.deactivate->signaled);
  nfp_update(&g_emu.nfp, &g_emu.hle);
  CHECK(g_emu.nfp.deactivate->signaled);
  CHECK(test_le32(call(user, 20, &device, sizeof(device), NULL).data) == NFP_DEVICE_TAG_REMOVED);
  (void)call_ex(user, 16, &device, sizeof(device), &out, NFP_RESULT_WRONG_DEVICE_STATE);
  g_emu.nfp.activate->signaled = false;
  CHECK(emulator_amiibo_tap(&g_emu, dump, sizeof(dump), NULL, NULL));
  nfp_update(&g_emu.nfp, &g_emu.hle);
  CHECK(g_emu.nfp.activate->signaled); /* still searching: found again */
  CHECK(call(user, 5, mount, sizeof(mount), NULL).result == 0);
  CHECK(call(user, 7, open, sizeof(open), NULL).result == 0);
  out = nfp_out(NFP_AREA_BYTES);
  (void)call(user, 8, &device, sizeof(device), &out);
  CHECK_OK(vmm_read_block(g_emu.vmm, NFP_OUT, area, sizeof(area)));
  CHECK(strcmp(area, second) == 0);
  /* A tap with a stored record: a newer one (higher write counter) becomes
   * the figure's area, an older one or another figure's does not. */
  uint8_t stored[NFP_AREA_RECORD_BYTES];
  memcpy(stored, record, sizeof(stored));
  const char third[] = "hearts:30";
  memset(stored + NFP_AREA_RECORD_DATA, 0, NFP_AREA_BYTES);
  memcpy(stored + NFP_AREA_RECORD_DATA, third, sizeof(third));
  stored[NFP_AREA_RECORD_COUNTER] = 1u; /* older */
  CHECK(emulator_amiibo_tap(&g_emu, dump, sizeof(dump), NULL, stored));
  nfp_update(&g_emu.nfp, &g_emu.hle);
  out = nfp_out(NFP_AREA_BYTES);
  (void)call(user, 8, &device, sizeof(device), &out);
  CHECK_OK(vmm_read_block(g_emu.vmm, NFP_OUT, area, sizeof(area)));
  CHECK(strcmp(area, second) == 0);
  stored[NFP_AREA_RECORD_COUNTER] = 9u; /* newer, but another figure's */
  stored[NFP_AREA_RECORD_UID] ^= 1u;
  CHECK(emulator_amiibo_tap(&g_emu, dump, sizeof(dump), NULL, stored));
  nfp_update(&g_emu.nfp, &g_emu.hle);
  (void)call(user, 8, &device, sizeof(device), &out);
  CHECK_OK(vmm_read_block(g_emu.vmm, NFP_OUT, area, sizeof(area)));
  CHECK(strcmp(area, second) == 0);
  stored[NFP_AREA_RECORD_UID] ^= 1u; /* this figure's, newer */
  CHECK(emulator_amiibo_tap(&g_emu, dump, sizeof(dump), NULL, stored));
  nfp_update(&g_emu.nfp, &g_emu.hle);
  (void)call(user, 8, &device, sizeof(device), &out);
  CHECK_OK(vmm_read_block(g_emu.vmm, NFP_OUT, area, sizeof(area)));
  CHECK(strcmp(area, third) == 0);
  out = nfp_out(0x40);
  CHECK(call(user, 15, &device, sizeof(device), &out).result == 0);
  CHECK((rd32(NFP_OUT + 4u) & 0xffffu) == 9u);
  CHECK(call(user, 4, &device, sizeof(device), NULL).result == 0);
  CHECK(call(user, 1, NULL, 0, NULL).result == 0);
  emulator_amiibo_remove(&g_emu);
  nfp_update(&g_emu.nfp, &g_emu.hle);
}

/* ------------------------------------------------------------------ */
/* vi + IGraphicBufferProducer.                                        */
/* ------------------------------------------------------------------ */

#define SURFACE_W 64u
#define SURFACE_H 16u
#define SURFACE_BH 4u
#define PARCEL_IN SCRATCH(0x1000)
#define PARCEL_OUT SCRATCH(0x2000)
#define SURFACE SCRATCH(0x10000)

typedef struct Parcel {
  uint8_t data[0x400];
  uint32_t size;
} Parcel;

static void p_i32(Parcel *p, int32_t v) {
  memcpy(p->data + 0x10 + p->size, &v, 4);
  p->size += 4;
}
static void p_bytes(Parcel *p, const void *b, uint32_t n) {
  memcpy(p->data + 0x10 + p->size, b, n);
  p->size += (n + 3u) & ~3u;
}
static void p_token(Parcel *p) {
  static const char k_token[] = "android.gui.IGraphicBufferProducer";
  p_i32(p, 0x100);
  p_i32(p, (int32_t)strlen(k_token));
  uint16_t wide[sizeof(k_token)];
  for (size_t i = 0; i < sizeof(k_token); i++) wide[i] = (uint16_t)k_token[i];
  p_bytes(p, wide, sizeof(wide));
}

/* One TransactParcel; returns the reply payload (status is its last i32). */
static const uint8_t *transact(uint32_t relay, int32_t binder, uint32_t code, Parcel *p, uint32_t *payload_size) {
  const uint32_t header[4] = {p->size, 0x10, 0, 0x10 + p->size};
  memcpy(p->data, header, sizeof(header));
  CHECK_OK(vmm_write_block(g_emu.vmm, PARCEL_IN, p->data, 0x10 + p->size));
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.sends[0] = (Test_Ipc_Buffer){PARCEL_IN, 0x10 + p->size, 0};
  m.send_count = 1;
  m.receives[0] = (Test_Ipc_Buffer){PARCEL_OUT, 0x400, 0};
  m.receive_count = 1;
  const uint32_t in[3] = {(uint32_t)binder, code, 0};
  (void)call(relay, 3, in, sizeof(in), &m);
  static uint8_t out[0x400];
  CHECK_OK(vmm_read_block(g_emu.vmm, PARCEL_OUT, out, sizeof(out)));
  uint32_t size = 0, off = 0;
  memcpy(&size, out, 4);
  memcpy(&off, out + 4, 4);
  *payload_size = size;
  return out + off;
}

static int32_t status_of(const uint8_t *payload, uint32_t size) {
  int32_t v;
  memcpy(&v, payload + size - 4, 4);
  return v;
}

/* A call's status alone. (Not status_of(transact(..., &n), n): which argument
 * is worked out first is the compiler's choice.) */
static int32_t transact_status(uint32_t relay, int32_t binder, uint32_t code, Parcel *p) {
  uint32_t size = 0;
  const uint8_t *out = transact(relay, binder, code, p, &size);
  return status_of(out, size);
}

/* Work a GPU thread is still busy with at a frame's end. */
#define SLOW_CALL_NS 50000000L
static uint32_t g_slow_call_done;
static void slow_call(void *user, const void *payload, uint32_t bytes) {
  (void)user;
  (void)payload;
  (void)bytes;
  const struct timespec pause = {0, SLOW_CALL_NS};
  nanosleep(&pause, NULL);
  __atomic_store_n(&g_slow_call_done, 1u, __ATOMIC_RELEASE);
}

static void test_vi(void) {
  /* An nvmap buffer over guest scratch (nvdrv has its own test). */
  Nvmap_Handle *h = &g_emu.nvdrv.handles[0];
  memset(h, 0, sizeof(*h));
  h->references = 1;
  h->allocated = true;
  h->address = SURFACE;
  h->size = 0x10000;

  const uint32_t root = service("vi:u");
  const uint32_t policy = 0;
  const uint32_t display = object(root, 0, &policy, sizeof(policy));
  const uint32_t relay = object(display, 100, NULL, 0);
  Test_Ipc_Reply r = call(display, 1011, NULL, 0, NULL);
  CHECK(test_le64(r.data) == VI_DEFAULT_DISPLAY_ID);
  r = call(display, 1102, &policy, sizeof(policy), NULL);
  CHECK(test_le64(r.data) == 1280 && test_le64(r.data + 8) == 720);

  /* OpenLayer: the native window parcel names the binder. */
  uint8_t open_in[0x50];
  memset(open_in, 0, sizeof(open_in));
  memcpy(open_in, "Default", 7);
  open_in[0x40] = 1; /* layer id 1 */
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.send_pid = true;
  m.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x3000), 0x100, 0};
  m.receive_count = 1;
  r = call(display, 2020, open_in, sizeof(open_in), &m);
  CHECK(test_le64(r.data) >= 0x1C);
  const uint32_t payload_off = rd32(SCRATCH(0x3000) + 4);
  const int32_t binder = (int32_t)rd32(SCRATCH(0x3000) + payload_off + 8);
  CHECK(binder >= 1);
  /* The objects table lists the binder (offset 0): the Nintendo SDK's
   * Parcel::readStrongBinder needs it, and OpenParcel checks that data +
   * objects fit the returned size. */
  const uint32_t data_size = rd32(SCRATCH(0x3000)), objects_size = rd32(SCRATCH(0x3000) + 8);
  const uint32_t objects_off = rd32(SCRATCH(0x3000) + 12);
  CHECK(objects_size == 4 && rd32(SCRATCH(0x3000) + objects_off) == 0);
  CHECK(test_le64(r.data) >= 0x10u + data_size + objects_size);

  uint32_t n = 0;
  Parcel p;
  memset(&p, 0, sizeof(p));
  p_token(&p);
  p_i32(&p, 0);
  p_i32(&p, 2); /* NATIVE_WINDOW_API_CPU */
  p_i32(&p, 0);
  const uint8_t *out = transact(relay, binder, 10 /* CONNECT */, &p, &n);
  CHECK(n == 0x14 && status_of(out, n) == 0);

  /* SET_PREALLOCATED_BUFFER slot 0: GBFR header + NvGraphicBuffer ints. */
  uint8_t gbfr[0x28 + 0x144];
  memset(gbfr, 0, sizeof(gbfr));
  const uint32_t head[10] = {0x47424652u, SURFACE_W, SURFACE_H, SURFACE_W, 1, 0xB00, 42, 0, 0, 0x144 / 4};
  memcpy(gbfr, head, sizeof(head));
  uint8_t *ints = gbfr + 0x28;
  const uint32_t nvmap_id = 1, format = 1;
  memcpy(ints + 0x04, &nvmap_id, 4);
  memcpy(ints + 0x1C, &format, 4);
  const uint32_t plane[10] = {SURFACE_W, SURFACE_H, 0, 0, 3 /* block-linear */, SURFACE_W * 4u, 0, 0, 0, SURFACE_BH};
  memcpy(ints + 0x34, plane, 8);                 /* width, height */
  memcpy(ints + 0x34 + 0x10, &plane[4], 8);      /* layout, pitch */
  memcpy(ints + 0x34 + 0x24, &plane[9], 4);      /* block_height_log2 */
  memset(&p, 0, sizeof(p));
  p_token(&p);
  p_i32(&p, 0);
  p_i32(&p, 1);
  p_i32(&p, (int32_t)sizeof(gbfr));
  p_i32(&p, 0);
  p_bytes(&p, gbfr, sizeof(gbfr));
  out = transact(relay, binder, 14, &p, &n);
  CHECK(status_of(out, n) == 0);

  /* The release event: signalled while a buffer is free. */
  const uint32_t native_in[2] = {(uint32_t)binder, 0x0F};
  r = call(relay, 2, native_in, sizeof(native_in), NULL);
  CHECK(r.copy_count == 1);
  Kernel_Event *release = handle_table_get(&g_emu.process.handles, r.copy_handles[0], KERNEL_OBJECT_EVENT_READABLE);
  CHECK(release && release->signaled);

  /* DEQUEUE (async): slot 0 with an empty fence; then nothing is free. */
  memset(&p, 0, sizeof(p));
  p_token(&p);
  const int32_t dq[5] = {1, SURFACE_W, SURFACE_H, 1, 0xB00};
  for (int i = 0; i < 5; i++) p_i32(&p, dq[i]);
  Parcel again = p;
  out = transact(relay, binder, 3, &p, &n);
  int32_t v[4];
  memcpy(v, out, sizeof(v));
  CHECK(v[0] == 0 && v[1] == 1 && v[2] == 0x24 && v[3] == 0 && status_of(out, n) == 0);
  CHECK(!release->signaled);
  out = transact(relay, binder, 3, &again, &n);
  CHECK(status_of(out, n) == -11); /* WouldBlock */

  /* REQUEST_BUFFER echoes the graphic buffer. */
  memset(&p, 0, sizeof(p));
  p_token(&p);
  p_i32(&p, 0);
  out = transact(relay, binder, 1, &p, &n);
  memcpy(v, out, 8);
  CHECK(v[0] == 1 && v[1] == (int32_t)sizeof(gbfr) && status_of(out, n) == 0);

  /* Draw a gradient in block-linear and queue it. */
  static uint8_t linear[SURFACE_W * 4 * SURFACE_H], tiled[0x8000];
  for (uint32_t y = 0; y < SURFACE_H; y++) {
    for (uint32_t x = 0; x < SURFACE_W; x++) {
      uint8_t *px = linear + (y * SURFACE_W + x) * 4u;
      px[0] = (uint8_t)(x * 4);
      px[1] = (uint8_t)(y * 16);
      px[2] = 0x80;
      px[3] = 0xFF;
    }
  }
  CHECK(block_linear_size(SURFACE_W * 4u, SURFACE_H, SURFACE_BH) == sizeof(tiled));
  pitch_to_block_linear(linear, SURFACE_W * 4u, tiled, SURFACE_W * 4u, SURFACE_H, SURFACE_BH);
  CHECK_OK(vmm_write_block(g_emu.vmm, SURFACE, tiled, sizeof(tiled)));
  memset(&p, 0, sizeof(p));
  p_token(&p);
  p_i32(&p, 0);
  uint8_t input[0x54];
  memset(input, 0, sizeof(input));
  p_i32(&p, (int32_t)sizeof(input));
  p_i32(&p, 0);
  p_bytes(&p, input, sizeof(input));
  out = transact(relay, binder, 7 /* QUEUE */, &p, &n);
  memcpy(v, out, sizeof(v));
  CHECK(v[0] == 1280 && v[1] == 720 && v[3] == 1 && status_of(out, n) == 0);

  /* Vsync composites it into the §6 slot. */
  framebuffer_reset();
  const uint64_t presented = g_emu.vi.frames_presented;
  vi_update(&g_emu.vi, &g_emu.hle, g_emu.vi.next_vsync_ticks);
  CHECK(g_emu.vi.frames_presented == presented + 1 && framebuffer_published() == 1);
  /* Frame skip: clamped, carried to vi, and off clears the renderer's flag. */
  emulator_set_frame_skip(&g_emu, 9);
  CHECK(g_emu.frame_skip == EMULATOR_MAX_FRAME_SKIP && g_emu.vi.frame_skip == EMULATOR_MAX_FRAME_SKIP);
  g_emu.renderer.skip_draws = true;
  emulator_set_frame_skip(&g_emu, 0);
  CHECK(g_emu.vi.frame_skip == 0 && !g_emu.renderer.skip_draws);
  const uint8_t *region = (const uint8_t *)(uintptr_t)layout_get()->framebuffer_slot_base;
  const uint8_t *pixels = region + LAYOUT_FRAMEBUFFER_HEADER_BYTES;
  uint32_t meta[4];
  memcpy(meta, region + FRAMEBUFFER_OFFSET_METADATA, sizeof(meta));
  CHECK(meta[0] == SURFACE_W && meta[1] == SURFACE_H && meta[2] == SURFACE_W * 4u && meta[3] == FRAMEBUFFER_FORMAT_RGBA8);
  CHECK(memcmp(pixels, linear, sizeof(linear)) == 0);
  CHECK(!release->signaled); /* the only buffer is on screen */

  /* QueueBufferInput's crop picks the shown rectangle and FLIP_V flips
   * it: slot 1 over the same memory, cropped to x 2..10, y 1..5. */
  memset(&p, 0, sizeof(p));
  p_token(&p);
  p_i32(&p, 1);
  p_i32(&p, 1);
  p_i32(&p, (int32_t)sizeof(gbfr));
  p_i32(&p, 0);
  p_bytes(&p, gbfr, sizeof(gbfr));
  out = transact(relay, binder, 14, &p, &n);
  CHECK(status_of(out, n) == 0);
  memset(&p, 0, sizeof(p));
  p_token(&p);
  for (int i = 0; i < 5; i++) p_i32(&p, dq[i]);
  out = transact(relay, binder, 3, &p, &n);
  memcpy(v, out, sizeof(v));
  CHECK(v[0] == 1 && status_of(out, n) == 0);
  memset(&p, 0, sizeof(p));
  p_token(&p);
  p_i32(&p, 1);
  const int32_t crop[4] = {2, 1, 10, 5};
  const uint32_t flip_v = 2;
  memset(input, 0, sizeof(input));
  memcpy(input + 12, crop, sizeof(crop));
  memcpy(input + 32, &flip_v, 4);
  p_i32(&p, (int32_t)sizeof(input));
  p_i32(&p, 0);
  p_bytes(&p, input, sizeof(input));
  /* A title with small render targets its CPU reads: QueueBuffer
   * returns once the GPU thread is through the frame before. */
  Raster3d *const was_renderer = g_emu.nvdrv.renderer;
  const bool threaded = gpu_thread_start(&g_emu.gpu_thread);
  g_emu.nvdrv.renderer = &g_emu.renderer;
  g_emu.renderer.small_linear_read = true;
  g_slow_call_done = 0;
  gpu_thread_call(&g_emu.gpu_thread, slow_call, NULL, NULL, 0);
  g_emu.vi.last_frame_calls = gpu_thread_queued(&g_emu.gpu_thread); /* the last frame ended here */
  out = transact(relay, binder, 7, &p, &n);
  CHECK(__atomic_load_n(&g_slow_call_done, __ATOMIC_ACQUIRE) == 1u);
  CHECK(!threaded || g_emu.vi.last_frame_calls == gpu_thread_queued(&g_emu.gpu_thread));
  gpu_thread_stop(&g_emu.gpu_thread);
  g_emu.renderer.small_linear_read = false;
  g_emu.nvdrv.renderer = was_renderer;
  CHECK(status_of(out, n) == 0);
  vi_update(&g_emu.vi, &g_emu.hle, g_emu.vi.next_vsync_ticks);
  CHECK(framebuffer_published() == 2); /* frame 2 lands in slot 1 */
  memcpy(meta, region + FRAMEBUFFER_OFFSET_METADATA + FRAMEBUFFER_METADATA_BYTES, sizeof(meta));
  CHECK(meta[0] == 8 && meta[1] == 4 && meta[2] == 8u * 4u);
  const uint8_t *cropped = pixels + LAYOUT_FRAMEBUFFER_SLOT_BYTES;
  for (uint32_t y = 0; y < 4; y++)
    for (uint32_t x = 0; x < 8; x++) {
      const uint8_t *got = cropped + (y * 8u + x) * 4u;
      const uint8_t *want = linear + ((4u - y) * SURFACE_W + (x + 2u)) * 4u; /* rows 4..1 */
      CHECK(memcmp(got, want, 4) == 0);
    }

  /* SET_BUFFER_COUNT: only slots below the count are dequeued (NVN
   * preallocates more buffers than it activates). With the count at 1 and
   * slot 0 on screen, the free slot 1 is not handed out. */
  {
    memset(&p, 0, sizeof(p));
    p_token(&p);
    p_i32(&p, 1);
    out = transact(relay, binder, 2 /* SET_BUFFER_COUNT */, &p, &n);
    CHECK(status_of(out, n) == 0 && g_emu.vi.layers[0].buffer_count == 1u);
    for (uint32_t i = 0; i < VI_MAX_SLOTS; i++)
      if (g_emu.vi.layers[0].slots[i].preallocated) g_emu.vi.layers[0].slots[i].state = VI_SLOT_FREE;
    g_emu.vi.layers[0].slots[0].state = VI_SLOT_PRESENTED; /* slot 0 busy, slot 1 free but beyond the count */
    memset(&p, 0, sizeof(p));
    p_token(&p);
    for (int i = 0; i < 5; i++) p_i32(&p, dq[i]);
    out = transact(relay, binder, 3, &p, &n);
    CHECK(status_of(out, n) == -11); /* WouldBlock: nothing below the count is free */
    g_emu.vi.layers[0].buffer_count = 0;
  }

  /* Vsync event; the scheduler is told when the next one is. */
  r = call(display, 5202, &policy, sizeof(policy), NULL);
  CHECK(r.copy_count == 1);
  CHECK(vi_next_wake(&g_emu.vi) == g_emu.vi.next_vsync_ticks);

  /* A late update keeps the 60 Hz grid: the next vsync is a period after
   * the one due, not after the update. Vsyncs missed whole are skipped. */
  {
    const uint64_t due = g_emu.vi.next_vsync_ticks;
    vi_update(&g_emu.vi, &g_emu.hle, due + VI_TICKS_PER_VSYNC / 8u);
    CHECK(g_emu.vi.next_vsync_ticks == due + VI_TICKS_PER_VSYNC);
    vi_update(&g_emu.vi, &g_emu.hle, due + 3u * VI_TICKS_PER_VSYNC + 1u);
    CHECK(g_emu.vi.next_vsync_ticks == due + 4u * VI_TICKS_PER_VSYNC);
  }

  /* The swap interval: a frame queued with 2 stays for two vsyncs, the next
   * one waits. A late update counts every vsync that passed. */
  {
    enum { SWAP_INTERVAL_OFFSET = 44 };
    Vi_Layer *layer = &g_emu.vi.layers[0];
    const int32_t interval = 2;
    memcpy(input + SWAP_INTERVAL_OFFSET, &interval, sizeof(interval));
    for (uint32_t late = 0; late < 2u; late++) {
      for (uint32_t frame = 0; frame < 2u; frame++) {
        /* Frame 0 is shown at the next vsync, frame 1 waits for the interval. */
        framebuffer_reset(); /* nothing here takes the frames shown */
        layer->slots[0].state = VI_SLOT_DEQUEUED;
        memset(&p, 0, sizeof(p));
        p_token(&p);
        p_i32(&p, 0);
        p_i32(&p, (int32_t)sizeof(input));
        p_i32(&p, 0);
        p_bytes(&p, input, sizeof(input));
        out = transact(relay, binder, 7 /* QUEUE */, &p, &n);
        CHECK(status_of(out, n) == 0 && layer->slots[0].swap_interval == 2u);
        const uint64_t shown = g_emu.vi.frames_presented;
        if (frame == 0) {
          layer->vsyncs_held = 0;
          vi_update(&g_emu.vi, &g_emu.hle, g_emu.vi.next_vsync_ticks);
        } else if (late) {
          vi_update(&g_emu.vi, &g_emu.hle, g_emu.vi.next_vsync_ticks + VI_TICKS_PER_VSYNC);
        } else {
          vi_update(&g_emu.vi, &g_emu.hle, g_emu.vi.next_vsync_ticks);
          CHECK(g_emu.vi.frames_presented == shown && layer->slots[0].state == VI_SLOT_QUEUED);
          vi_update(&g_emu.vi, &g_emu.hle, g_emu.vi.next_vsync_ticks);
        }
        CHECK(g_emu.vi.frames_presented == shown + 1u && layer->slots[0].state == VI_SLOT_PRESENTED);
      }
    }
  }
}

/* ------------------------------------------------------------------ */
/* fsp-srv.                                                            */
/* ------------------------------------------------------------------ */

/* IStorage: its size, and `size` bytes at `offset`. */
static uint64_t storage_size(uint32_t storage) { return test_le64(call(storage, 4, NULL, 0, NULL).data); }

static void storage_read(uint32_t storage, uint64_t offset, uint64_t size, char *out) {
  const struct { uint64_t offset, size; } in = {offset, size};
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x6100), size, 0};
  m.receive_count = 1;
  CHECK(call(storage, 0, &in, sizeof(in), &m).result == 0);
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0x6100), out, size));
}

static uint32_t open_data(uint32_t fsp, uint64_t id) {
  const struct { uint8_t space, pad[7]; uint64_t id; } in = {1, {0}, id};
  return object(fsp, 202, &in, sizeof(in));
}

/* A title mounts several data archives at once (DLC packs, MiiModel): each
 * IStorage goes on serving its own. */
static void test_fs_storages_open_together(uint32_t fsp) {
  static const uint8_t pack_a[] = "pack A", pack_b[] = "the second pack";
  const Byte_Source romfs[2] = {byte_source_from_memory(pack_a, sizeof(pack_a)),
                                byte_source_from_memory(pack_b, sizeof(pack_b))};
  const uint64_t ids[2] = {0x0100abcd00021001ull, 0x0100abcd00021002ull};
  static const char own[] = "the user's own archive";
  const uint64_t own_id = 0x0100000000000803ull;
  const char *const own_path = "/systemdata/0100000000000803.romfs";
  CHECK_OK(emulator_sd_card_write_file(&g_emu, own_path, own, sizeof(own)));
  fs_set_addons(&g_emu.fs, ids, romfs, 2);

  const uint32_t a = open_data(fsp, ids[0]), mii = open_data(fsp, SYSTEM_DATA_MII_MODEL);
  const uint64_t mii_bytes = storage_size(mii);
  char mii_head[8], back[sizeof(own)];
  storage_read(mii, 0, sizeof(mii_head), mii_head);
  const uint32_t user = open_data(fsp, own_id), b = open_data(fsp, ids[1]);
  CHECK(storage_size(a) == sizeof(pack_a) && storage_size(b) == sizeof(pack_b));
  CHECK(storage_size(mii) == mii_bytes && mii_bytes > sizeof(own) && storage_size(user) == sizeof(own));
  storage_read(a, 0, sizeof(pack_a), back);
  CHECK(memcmp(back, pack_a, sizeof(pack_a)) == 0);
  storage_read(b, 0, sizeof(pack_b), back);
  CHECK(memcmp(back, pack_b, sizeof(pack_b)) == 0);
  storage_read(mii, 0, sizeof(mii_head), back);
  CHECK(memcmp(back, mii_head, sizeof(mii_head)) == 0);

  /* The archive the shell names if the title stops: one it had to refuse
   * before one Voland has a stand-in for; the user's own, or add-ons
   * they do not have (refused above), never. */
  CHECK(g_emu.fs.wanted_data == SYSTEM_DATA_MII_MODEL);
  const struct { uint8_t space, pad[7]; uint64_t id; } absent = {1, {0}, 0x0100000000000823ull};
  (void)call_ex(fsp, 202, &absent, sizeof(absent), NULL, FS_RESULT_TARGET_NOT_FOUND);
  (void)open_data(fsp, SYSTEM_DATA_MII_MODEL);
  CHECK(g_emu.fs.wanted_data == absent.id);

  /* Opened again and again, an archive keeps its one slot. */
  for (uint32_t i = 0; i < 2u * FS_MAX_SYSTEM_DATA; i++) CHECK(storage_size(open_data(fsp, own_id)) == sizeof(own));

  /* A save state of another session: the sources are found again. */
  for (uint32_t i = 0; i < FS_MAX_SYSTEM_DATA; i++)
    memset(&g_emu.fs.system_data[i].source, 0, sizeof(g_emu.fs.system_data[i].source));
  fs_reopen_system_data(&g_emu.fs);
  storage_read(user, 0, sizeof(own), back);
  CHECK(memcmp(back, own, sizeof(own)) == 0 && storage_size(mii) == mii_bytes);
  fs_set_addons(&g_emu.fs, NULL, NULL, 0);
}

/* Every game's stored saves are loaded at once, whichever game is played. */
#define LIBRARY_SAVES 200u
static void test_fs_large_library(void) {
  uint8_t key[FS_SAVE_ATTRIBUTE_BYTES];
  memset(key, 0, sizeof(key));
  key[0x20] = 1; /* SaveDataType Account */
  for (uint32_t i = 0; i < LIBRARY_SAVES; i++) {
    key[4] = (uint8_t)i;
    key[7] = 0x01;
    uint32_t root = 0;
    CHECK(fs_save_root(&g_emu.fs, 1, key, true, &root) == 0);
  }
}

static void test_fs(void) {
  const uint32_t fsp = service("fsp-srv");
  const uint64_t pid = 0;
  (void)call(fsp, 1, &pid, sizeof(pid), NULL);
  const uint32_t sd = object(fsp, 18, NULL, 0);
  const uint64_t path = SCRATCH(0x4000);
  CHECK_OK(vmm_write_block(g_emu.vmm, path, "/save", 6));
  Test_Ipc_Message x = with_x(path, 0x301);
  (void)call(sd, 2, NULL, 0, &x);
  (void)call_ex(sd, 2, NULL, 0, &x, FS_RESULT_PATH_ALREADY_EXISTS);
  CHECK_OK(vmm_write_block(g_emu.vmm, path, "/save/data.bin", 15));
  const struct { uint32_t option, pad; uint64_t size; } create = {0, 0, 4};
  (void)call(sd, 0, &create, sizeof(create), &x);
  Test_Ipc_Reply r = call(sd, 7, NULL, 0, &x);
  CHECK(test_le32(r.data) == 1); /* file */

  const uint32_t mode = 3 | 4; /* read, write, append */
  r = call(sd, 8, &mode, sizeof(mode), &x);
  CHECK(r.move_count == 1);
  const uint32_t file = r.move_handles[0];
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x5000), "hello, switch", 13));
  const struct { uint32_t option, pad; uint64_t offset, size; } write = {0, 0, 2, 13};
  Test_Ipc_Message a;
  memset(&a, 0, sizeof(a));
  a.sends[0] = (Test_Ipc_Buffer){SCRATCH(0x5000), 13, 0};
  a.send_count = 1;
  (void)call(file, 1, &write, sizeof(write), &a);
  r = call(file, 4, NULL, 0, NULL);
  CHECK(test_le64(r.data) == 15);
  const struct { uint32_t option, pad; uint64_t offset, size; } read = {0, 0, 0, 64};
  Test_Ipc_Message b;
  memset(&b, 0, sizeof(b));
  b.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x6000), 64, 0};
  b.receive_count = 1;
  r = call(file, 0, &read, sizeof(read), &b);
  CHECK(test_le64(r.data) == 15);
  char back[16] = {0};
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0x6000), back, 15));
  CHECK(back[0] == 0 && back[1] == 0 && memcmp(back + 2, "hello, switch", 13) == 0);
  /* Deleting an open file is refused. */
  (void)call_ex(sd, 1, NULL, 0, &x, FS_RESULT_TARGET_LOCKED);

  /* The directory lists it with its size. */
  CHECK_OK(vmm_write_block(g_emu.vmm, path, "/save", 6));
  const uint32_t dir_mode = 3;
  Test_Ipc_Message xd = with_x(path, 0x301);
  r = call(sd, 9, &dir_mode, sizeof(dir_mode), &xd);
  const uint32_t dir = r.move_handles[0];
  r = call(dir, 1, NULL, 0, NULL);
  CHECK(test_le64(r.data) == 1);
  memset(&b, 0, sizeof(b));
  b.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x7000), 0x310 * 2, 0};
  b.receive_count = 1;
  r = call(dir, 0, NULL, 0, &b);
  CHECK(test_le64(r.data) == 1);
  char name[16] = {0};
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0x7000), name, 9));
  CHECK(strcmp(name, "data.bin") == 0 && rd64(SCRATCH(0x7000) + 0x308) == 15);

  /* Saves: same attribute, same filesystem; the NCA fixture has no RomFS. */
  uint8_t save_in[0x48];
  memset(save_in, 0, sizeof(save_in));
  save_in[0] = 1;
  const uint32_t save_a = object(fsp, 51, save_in, sizeof(save_in));
  (void)save_a;

  /* Title saves: program id 0 means the running program, so two titles
   * never share a save. A save made before that (keyed with program id 0)
   * is taken over by the first title that opens it, committed archive
   * included. */
  {
    const uint64_t saved_program = g_emu.fs.program_id;
    g_emu.fs.program_id = 0x0100abcd00010000ull;
    uint8_t legacy[FS_SAVE_ATTRIBUTE_BYTES];
    memset(legacy, 0, sizeof(legacy));
    legacy[0x10] = 0x77;   /* user id */
    legacy[0x20] = 1;      /* SaveDataType Account */
    uint32_t legacy_root = 0, root = 0;
    CHECK(fs_save_root(&g_emu.fs, 1, legacy, true, &legacy_root) == 0);
    CHECK(fs_commit_save(&g_emu.fs, legacy_root) == 0);
    const uint64_t commits = g_emu.fs.save_commits;
    uint8_t open_in[0x48];
    memset(open_in, 0, sizeof(open_in));
    open_in[0] = 1;
    memcpy(open_in + 8, legacy, sizeof(legacy));
    (void)object(fsp, 51, open_in, sizeof(open_in));
    uint8_t keyed[FS_SAVE_ATTRIBUTE_BYTES];
    memcpy(keyed, legacy, sizeof(keyed));
    for (uint32_t i = 0; i < 8; i++) keyed[i] = (uint8_t)(g_emu.fs.program_id >> (8u * i));
    CHECK(fs_save_root(&g_emu.fs, 1, keyed, false, &root) == 0 && root == legacy_root);
    CHECK(fs_save_root(&g_emu.fs, 1, legacy, false, &root) == FS_RESULT_TARGET_NOT_FOUND);
    CHECK(g_emu.fs.save_commits == commits + 1u); /* the archive was renamed */
    /* Another title gets a save of its own. */
    g_emu.fs.program_id = 0x0100abcd00020000ull;
    (void)object(fsp, 51, open_in, sizeof(open_in));
    for (uint32_t i = 0; i < 8; i++) keyed[i] = (uint8_t)(g_emu.fs.program_id >> (8u * i));
    CHECK(fs_save_root(&g_emu.fs, 1, keyed, false, &root) == 0 && root != legacy_root);
    g_emu.fs.program_id = saved_program;
  }
  {
    /* A commit whose files keep their sizes (most games' saves) still
     * changes the committed manifest, so the host stores it: the manifest's
     * key is a file's version and size, and every commit writes a new
     * archive in the same number of writes. */
    uint8_t attribute[FS_SAVE_ATTRIBUTE_BYTES];
    memset(attribute, 0, sizeof(attribute));
    attribute[0] = 0x5a;
    attribute[0x20] = 1; /* SaveDataType Account */
    uint32_t root = 0, node = 0;
    CHECK(fs_save_root(&g_emu.fs, 1, attribute, true, &root) == 0);
    CHECK(ramfs_create_file(g_emu.fs.pool, root, "/progress.bin", 4) == 0);
    CHECK(ramfs_lookup(g_emu.fs.pool, root, "/progress.bin", &node) == 0);
    static char before[4096], after[4096];
    CHECK(ramfs_write(g_emu.fs.pool, node, 0, "aaaa", 4) == 0);
    CHECK(fs_commit_save(&g_emu.fs, root) == 0);
    const uint64_t first = emulator_save_committed_manifest(&g_emu, before, sizeof(before) - 1u);
    CHECK(first > 0 && first < sizeof(before));
    CHECK(ramfs_write(g_emu.fs.pool, node, 0, "bbbb", 4) == 0);
    CHECK(fs_commit_save(&g_emu.fs, root) == 0);
    const uint64_t second = emulator_save_committed_manifest(&g_emu, after, sizeof(after) - 1u);
    CHECK(second > 0 && second < sizeof(after));
    CHECK(strcmp(before, after) != 0);
  }
  (void)call_ex(fsp, 200, NULL, 0, NULL, FS_RESULT_TARGET_NOT_FOUND);
  {
    /* Add-on content (fs_set_addons): OpenDataStorageByDataId serves its RomFS. */
    static const uint8_t dlc[] = "add-on romfs";
    const Byte_Source romfs = byte_source_from_memory(dlc, sizeof(dlc));
    const uint64_t ids[1] = {0x0100abcd00021001ull};
    fs_set_addons(&g_emu.fs, ids, &romfs, 1);
    const struct { uint8_t space, pad[7]; uint64_t id; } by_id = {1, {0}, ids[0]};
    const uint32_t storage = object(fsp, 202, &by_id, sizeof(by_id));
    CHECK(test_le64(call(storage, 4, NULL, 0, NULL).data) == sizeof(dlc));
    const struct { uint64_t offset, size; } read_in = {4, 3};
    Test_Ipc_Message rx;
    memset(&rx, 0, sizeof(rx));
    rx.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x6100), 3, 0};
    rx.receive_count = 1;
    CHECK(call(storage, 0, &read_in, sizeof(read_in), &rx).result == 0);
    char dlc_back[3] = {0};
    CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0x6100), dlc_back, 3));
    CHECK(memcmp(dlc_back, "on ", 3) == 0);
    const struct { uint8_t space, pad[7]; uint64_t id; } other = {1, {0}, ids[0] + 1u};
    (void)call_ex(fsp, 202, &other, sizeof(other), NULL, FS_RESULT_TARGET_NOT_FOUND);
    fs_set_addons(&g_emu.fs, NULL, NULL, 0);
  }
  test_fs_storages_open_together(fsp);
  test_fs_large_library();
  /* IDeviceOperator: SD card in, no game card. */
  const uint32_t device = object(fsp, 400, NULL, 0);
  CHECK(call(device, 0, NULL, 0, NULL).data[0] == 1);
  CHECK(test_le64(call(device, 3, NULL, 0, NULL).data) == EMULATOR_RAMFS_BYTES);
  CHECK(call(device, 200, NULL, 0, NULL).data[0] == 0);
}

/* ------------------------------------------------------------------ */
/* time, set:sys, apm, am.                                             */
/* ------------------------------------------------------------------ */

static const uint64_t k_ns_per_second = 1000000000ull;

/* GetClockSnapshot into guest memory. */
static void clock_snapshot(uint32_t time, uint64_t gva) {
  const uint32_t type = 0;
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.receive_list[0] = (Test_Ipc_Buffer){gva, 0xD0, 0};
  m.receive_list_count = 1;
  (void)call(time, 400, &type, sizeof(type), &m);
}

/* Commands 500 and 501 over two snapshots. */
static uint64_t snapshot_command(uint32_t time, uint32_t command, uint64_t a, uint64_t b) {
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.sends[0] = (Test_Ipc_Buffer){a, 0xD0, 0};
  m.sends[1] = (Test_Ipc_Buffer){b, 0xD0, 0};
  m.send_count = 2;
  return test_le64(call(time, command, NULL, 0, &m).data);
}

/* The steady clock in seconds as a newer SDK reads it: only from the
 * continuous adjustment record (time.h), at `ticks` of the tick counter. */
static int64_t adjusted_steady_seconds(uint64_t view, uint64_t ticks) {
  const uint64_t record = view + TIME_SHMEM_CONTINUOUS_ADJUSTMENT;
  const uint64_t copy = record + 8 + (rd32(record) & 1u) * 0x38u;
  const int64_t now_ns = (int64_t)(ticks * 625u / 12u);
  const int64_t a = (int64_t)rd64(copy), b = (int64_t)rd64(copy + 0x8), c = (int64_t)rd64(copy + 0x10);
  const int64_t d = (int64_t)rd64(copy + 0x18), e = (int64_t)rd64(copy + 0x20);
  const int64_t adjusted = ((now_ns - a) * b >> c) + d;
  return (now_ns + (adjusted > e ? adjusted : e)) / (int64_t)k_ns_per_second;
}

/* ToPosixTime of a calendar with location `name`'s rule; ToCalendarTime with
 * it must give the calendar back. */
#define ZONE_RULE SCRATCH(0x4000)
#define ZONE_RULE_BYTES 0x4000u
static uint64_t zone_seconds(uint32_t zone, const char *name, const uint8_t calendar[8]) {
  char wire[0x24];
  memset(wire, 0, sizeof(wire));
  memcpy(wire, name, strlen(name));
  Test_Ipc_Message load;
  memset(&load, 0, sizeof(load));
  load.receives[0] = (Test_Ipc_Buffer){ZONE_RULE, ZONE_RULE_BYTES, 0};
  load.receive_count = 1;
  CHECK(call(zone, 4, wire, sizeof(wire), &load).result == 0);
  Test_Ipc_Message convert;
  memset(&convert, 0, sizeof(convert));
  convert.sends[0] = (Test_Ipc_Buffer){ZONE_RULE, ZONE_RULE_BYTES, 0};
  convert.send_count = 1;
  convert.receive_list[0] = (Test_Ipc_Buffer){SCRATCH(0x9000), 8, 0};
  convert.receive_list_count = 1;
  CHECK(test_le32(call(zone, 201, calendar, 8, &convert).data) == 1);
  const uint64_t seconds = rd64(SCRATCH(0x9000));
  convert.receive_list_count = 0;
  const Test_Ipc_Reply back = call(zone, 100, &seconds, sizeof(seconds), &convert);
  CHECK(memcmp(back.data, calendar, 7) == 0);
  return seconds;
}

static void test_time(void) {
  const Time_Calendar cal = time_to_calendar(TIME_DEFAULT_RTC);
  CHECK(cal.year == 2026 && cal.month == 1 && cal.day == 1 && cal.hour == 0 && cal.weekday == 4 && cal.yearday == 0);
  const Time_Calendar leap = time_to_calendar(951782400); /* 2000-02-29 */
  CHECK(leap.year == 2000 && leap.month == 2 && leap.day == 29 && leap.weekday == 2 && leap.yearday == 59);
  CHECK(time_from_calendar(1969, 12, 31, 23, 59, 59) == -1);
  CHECK(time_to_calendar(-1).year == 1969);

  const uint32_t time = service("time:u");
  const uint32_t user_clock = object(time, 0, NULL, 0);
  Test_Ipc_Reply r = call(user_clock, 0, NULL, 0, NULL);
  CHECK((int64_t)test_le64(r.data) == TIME_DEFAULT_RTC + (int64_t)(g_emu.scheduler.ticks / 19200000u));
  const uint32_t zone = object(time, 3, NULL, 0);
  const uint64_t stamp = 1767225600ull + 3600ull * 13 + 61;
  r = call(zone, 101, &stamp, sizeof(stamp), NULL);
  CHECK(test_le32(r.data) == (2026u | (1u << 16) | (1u << 24)) && r.data[4] == 13 && r.data[5] == 1 && r.data[6] == 1);

  /* A device location west of UTC (UTC-5): the same instant is 08:01:01
   * local, the additional info carries the offset, and ToPosixTime maps
   * the local calendar back to the instant. */
  const int32_t k_west = -5 * 3600;
  g_emu.time.utc_offset = k_west;
  r = call(zone, 101, &stamp, sizeof(stamp), NULL);
  CHECK(r.data[3] == 1 && r.data[4] == 8 && r.data[5] == 1 && r.data[6] == 1);
  CHECK((int32_t)test_le32(r.data + 8 + 0x14) == k_west);
  const uint8_t local[8] = {0xEA, 0x07, 1, 1, 8, 1, 1, 0}; /* 2026-01-01 08:01:01 */
  Test_Ipc_Message pc;
  memset(&pc, 0, sizeof(pc));
  pc.receive_list[0] = (Test_Ipc_Buffer){SCRATCH(0x9000), 8, 0};
  pc.receive_list_count = 1;
  r = call(zone, 202, local, sizeof(local), &pc);
  CHECK(test_le32(r.data) == 1 && rd64(SCRATCH(0x9000)) == stamp);
  /* The device's location has a name (five hours west: "Etc/GMT+5"), whose
   * rule is the device's; "GMT", "JST" and other offsets are their own
   * (Pokemon Scarlet's local seconds went through the "GMT" rule). */
  char device[0x24];
  r = call(zone, 0, NULL, 0, NULL);
  memcpy(device, r.data, sizeof(device));
  CHECK(strcmp(device, "Etc/GMT+5") == 0);
  CHECK(zone_seconds(zone, device, local) == stamp && zone_seconds(zone, "Mars/Olympus", local) == stamp);
  CHECK(zone_seconds(zone, "GMT", local) == stamp + (uint64_t)(int64_t)k_west);
  CHECK(zone_seconds(zone, "JST", local) == stamp + (uint64_t)(int64_t)(k_west - 9 * 3600));
  CHECK(zone_seconds(zone, "Etc/GMT-9", local) == stamp + (uint64_t)(int64_t)(k_west - 9 * 3600));
  g_emu.time.utc_offset = 5 * 3600 + 45 * 60;
  r = call(zone, 0, NULL, 0, NULL);
  CHECK(strcmp((const char *)r.data, "Asia/Kathmandu") == 0);
  CHECK(zone_seconds(zone, "UTC", local) == stamp + (uint64_t)(int64_t)k_west);
  g_emu.time.utc_offset = 0;
  r = call(zone, 0, NULL, 0, NULL);
  CHECK(strcmp((const char *)r.data, "UTC") == 0);

  /* The clock shared memory, mapped read-only: the context is the steady
   * clock's time, unshifted. */
  r = call(time, 20, NULL, 0, NULL);
  CHECK(r.copy_count == 1);
  const Address_Space *as = &g_emu.process.address_space;
  const uint64_t view = as->aslr.base + as->aslr.size - 0x10000000ull;
  CPU_Register_File *regs = g_emu.cpu_backend->get_register_file(g_emu.cpu_state);
  regs->x[0] = r.copy_handles[0];
  regs->x[1] = view;
  regs->x[2] = 0x1000;
  regs->x[3] = 1;
  hle_on_svc(g_emu.cpu_state, 0x13, &g_emu.hle);
  CHECK(regs->x[0] == 0);
  const uint32_t counter = rd32(view + TIME_SHMEM_LOCAL_CONTEXT);
  const uint64_t copy = view + TIME_SHMEM_LOCAL_CONTEXT + 8 + (counter & 1u) * 0x20u;
  CHECK(rd64(copy) == 0);
  /* The continuous adjustment (0x38 bytes per copy) gives the steady
   * clock's own time point, and carries its source id - the one every
   * context's time point carries (the steady context's and the local's). */
  const uint32_t steady_clock = object(time, 2, NULL, 0);
  CHECK(adjusted_steady_seconds(view, g_emu.scheduler.ticks) == (int64_t)test_le64(call(steady_clock, 0, NULL, 0, NULL).data));
  const uint32_t adj_counter = rd32(view + TIME_SHMEM_CONTINUOUS_ADJUSTMENT);
  const uint64_t adj = view + TIME_SHMEM_CONTINUOUS_ADJUSTMENT + 8 + (adj_counter & 1u) * 0x38u;
  const uint32_t steady_counter = rd32(view + TIME_SHMEM_STEADY);
  const uint64_t steady = view + TIME_SHMEM_STEADY + 8 + (steady_counter & 1u) * 0x18u;
  CHECK(rd64(adj + 0x28) == rd64(steady + 8) && rd64(adj + 0x30) == rd64(steady + 16));
  CHECK(rd64(adj + 0x28) == rd64(copy + 0x10) && rd64(adj + 0x30) == rd64(copy + 0x18));
  CHECK(rd64(steady) == (uint64_t)TIME_DEFAULT_RTC * k_ns_per_second); /* base: the RTC at tick 0 */

  /* A night's pause, then the host's clock again (emulator_catch_up_clock):
   * the clocks have moved on, in the shared memory too, the zone is
   * today's - and nobody set the clock (the context's offset). */
  const uint64_t snap_a = SCRATCH(0xA000), snap_b = SCRATCH(0xB000);
  clock_snapshot(time, snap_a);
  const int64_t ran = (int64_t)(g_emu.scheduler.ticks / 19200000u);
  const int64_t k_night = 9 * 3600, morning = TIME_DEFAULT_RTC + ran + k_night;
  emulator_catch_up_clock(&g_emu, morning, k_west);
  CHECK((int64_t)test_le64(call(user_clock, 0, NULL, 0, NULL).data) == morning);
  CHECK(time_local_now(&g_emu.time, &g_emu.hle) == morning + k_west);
  const uint32_t steady_now = rd32(view + TIME_SHMEM_STEADY);
  CHECK(rd64(view + TIME_SHMEM_STEADY + 8 + (steady_now & 1u) * 0x18u) == (uint64_t)(TIME_DEFAULT_RTC + k_night) * k_ns_per_second);
  CHECK(adjusted_steady_seconds(view, g_emu.scheduler.ticks) == morning);
  CHECK((int64_t)test_le64(call(steady_clock, 0, NULL, 0, NULL).data) == morning);
  CHECK(rd64(view + TIME_SHMEM_LOCAL_CONTEXT + 8) == 0 && rd64(view + TIME_SHMEM_LOCAL_CONTEXT + 8 + 0x20) == 0);
  /* Never back: a host clock set back leaves the title's. */
  emulator_catch_up_clock(&g_emu, morning - k_night, 0);
  CHECK((int64_t)test_le64(call(user_clock, 0, NULL, 0, NULL).data) == morning);
  CHECK(g_emu.time.utc_offset == 0);

  /* Two snapshots, the pause between them: 501 is the night in
   * nanoseconds, 500 nothing, as nobody set the clock. */
  clock_snapshot(time, snap_b);
  CHECK(snapshot_command(time, 501, snap_a, snap_b) == (uint64_t)k_night * k_ns_per_second);
  CHECK(snapshot_command(time, 501, snap_b, snap_a) == 0u - (uint64_t)k_night * k_ns_per_second);
  CHECK(snapshot_command(time, 500, snap_a, snap_b) == 0);
  /* The user clock set an hour on: 500 is that hour, 501 none of it. */
  const uint64_t an_hour_on = (uint64_t)morning + 3600u;
  (void)call(user_clock, 1, &an_hour_on, sizeof(an_hour_on), NULL);
  CHECK(test_le64(call(user_clock, 0, NULL, 0, NULL).data) == an_hour_on);
  clock_snapshot(time, snap_a);
  CHECK(snapshot_command(time, 500, snap_b, snap_a) == 3600u * k_ns_per_second);
  CHECK(snapshot_command(time, 501, snap_b, snap_a) == 0);
  /* A context handed back (GetSystemClockContext) changes nothing; its
   * base time point is its clock's time at tick 0. */
  r = call(user_clock, 2, NULL, 0, NULL);
  uint8_t context[0x20];
  memcpy(context, r.data, sizeof(context));
  (void)call(user_clock, 3, context, sizeof(context), NULL);
  CHECK(test_le64(call(user_clock, 0, NULL, 0, NULL).data) == an_hour_on);
  CHECK((int64_t)test_le64(call(time, 300, context, sizeof(context), NULL).data) == TIME_DEFAULT_RTC + k_night + 3600);
  /* A snapshot of another clock source (an older Voland's, from a save):
   * no change by the user, and the network times' difference. */
  CHECK_OK(vmm_write8(g_emu.vmm, snap_b + 0x1F, 0x01));
  CHECK_OK(vmm_write8(g_emu.vmm, snap_b + 0xA7, 0x01));
  CHECK_OK(vmm_write64(g_emu.vmm, snap_b + 0x48, an_hour_on - 60u));
  CHECK(snapshot_command(time, 500, snap_b, snap_a) == 0);
  CHECK(snapshot_command(time, 501, snap_b, snap_a) == 60u * k_ns_per_second);

  g_emu.time.clock_offset = 0;
}

static void test_set_apm_am(void) {
  const uint32_t setsys = service("set:sys");
  Test_Ipc_Message c;
  memset(&c, 0, sizeof(c));
  c.receive_list[0] = (Test_Ipc_Buffer){SCRATCH(0x8000), 0x100, 0};
  c.receive_list_count = 1;
  (void)call(setsys, 3, NULL, 0, &c);
  CHECK(rd32(SCRATCH(0x8000)) == SET_FIRMWARE_MAJOR);

  const uint32_t apm = service("apm");
  const uint32_t session = object(apm, 0, NULL, 0);
  const uint32_t set_cfg[2] = {0, 0x92220007u};
  (void)call(session, 0, set_cfg, sizeof(set_cfg), NULL);
  Test_Ipc_Reply r = call(session, 1, set_cfg, 4, NULL);
  CHECK(test_le32(r.data) == 0x92220007u);

  const uint32_t oe = service("appletOE");
  const uint64_t reserved = 0;
  const uint32_t proxy = object(oe, 0, &reserved, sizeof(reserved));
  const uint32_t getter = object(proxy, 0, NULL, 0);
  r = call(getter, 0, NULL, 0, NULL);
  Kernel_Event *messages = handle_table_get(&g_emu.process.handles, r.copy_handles[0], KERNEL_OBJECT_EVENT_READABLE);
  CHECK(messages && messages->signaled);
  r = call(getter, 1, NULL, 0, NULL);
  CHECK(test_le32(r.data) == AM_MESSAGE_FOCUS_STATE_CHANGED && !messages->signaled);
  (void)call_ex(getter, 1, NULL, 0, NULL, AM_RESULT_NO_MESSAGES);
  r = call(getter, 9, NULL, 0, NULL);
  CHECK(r.data[0] == AM_FOCUS_IN_FOCUS);

  /* Operation mode: handheld (Normal, 1280x720) unless docked (Console,
   * Boost, 1920x1080) - am, apm and vi agree, titles pick render targets
   * from it. */
  for (uint32_t docked = 0; docked < 2u; docked++) {
    g_emu.hle.docked = docked != 0;
    r = call(getter, 5, NULL, 0, NULL);
    CHECK(r.data[0] == (docked ? AM_OPERATION_MODE_CONSOLE : AM_OPERATION_MODE_HANDHELD));
    r = call(getter, 6, NULL, 0, NULL);
    CHECK(test_le32(r.data) == (docked ? AM_PERFORMANCE_MODE_BOOST : AM_PERFORMANCE_MODE_NORMAL));
    r = call(getter, 60, NULL, 0, NULL);
    CHECK(test_le32(r.data) == (docked ? 1920u : 1280u) && test_le32(r.data + 4) == (docked ? 1080u : 720u));
    r = call(apm, 1, NULL, 0, NULL);
    CHECK(test_le32(r.data) == docked);
    const uint32_t vi = service("vi:u");
    const uint32_t policy = 0;
    const uint32_t display = object(vi, 0, &policy, sizeof(policy));
    r = call(display, 1102, &policy, sizeof(policy), NULL);
    CHECK(test_le64(r.data) == (docked ? 1920u : 1280u) && test_le64(r.data + 8) == (docked ? 1080u : 720u));
  }
  g_emu.hle.docked = false;

  /* The user's mode (emulator_set_docked): the next device update applies
   * it while the title has not asked; once it has, the request waits for
   * the next process (am_init clears mode_read). Never a message. */
  g_emu.program_loaded = true;
  g_emu.am.mode_read = false;
  emulator_set_docked(&g_emu, true);
  (void)emulator_run_slice(&g_emu, 1000);
  CHECK(g_emu.hle.docked && g_emu.dock_request == EMULATOR_DOCK_NONE);
  r = call(getter, 5, NULL, 0, NULL);
  CHECK(r.data[0] == AM_OPERATION_MODE_CONSOLE && g_emu.am.mode_read);
  emulator_set_docked(&g_emu, false);
  (void)emulator_run_slice(&g_emu, 1000);
  CHECK(g_emu.hle.docked && g_emu.dock_request == EMULATOR_DOCK_HANDHELD && !messages->signaled);
  g_emu.am.mode_read = false; /* the next process */
  (void)emulator_run_slice(&g_emu, 1000);
  CHECK(!g_emu.hle.docked && g_emu.dock_request == EMULATOR_DOCK_NONE);
  g_emu.program_loaded = false;

  /* GetSaveDataSize: a non-zero capacity and journal (titles check it). */
  const uint32_t app = object(proxy, 20, NULL, 0);

  /* The console language: set's code and region follow it; a title gets
   * it from GetDesiredLanguage when its control.nacp lists it, else
   * English, else its first language. */
  const uint64_t code_ja = set_language_code(0), code_en = set_language_code(SET_LANGUAGE_EN_US);
  CHECK(memcmp(&code_ja, "ja", 2) == 0 && set_language_of_code("PT-br") == 17 && set_language_of_code("xx") == -1);
  CHECK(test_le64(call(app, 21, NULL, 0, NULL).data) == code_en); /* the default */
  emulator_set_language(&g_emu, (uint32_t)set_language_of_code("ja"));
  const uint32_t set_user = service("set");
  CHECK(test_le64(call(set_user, 0, NULL, 0, NULL).data) == code_ja);
  CHECK(test_le64(call(app, 21, NULL, 0, NULL).data) == code_ja); /* nacp flags unknown: anything goes */
  CHECK(test_le32(call(set_user, 4, NULL, 0, NULL).data) == SET_REGION_JAPAN);
  g_emu.hle.supported_languages = (1u << 0) | (1u << 3); /* American English, French */
  CHECK(test_le64(call(app, 21, NULL, 0, NULL).data) == code_en);
  emulator_set_language(&g_emu, (uint32_t)set_language_of_code("fr"));
  CHECK(test_le64(call(app, 21, NULL, 0, NULL).data) == set_language_code(2));
  CHECK(test_le32(call(set_user, 4, NULL, 0, NULL).data) == SET_REGION_EUROPE);
  g_emu.hle.supported_languages = 1u << 2; /* Japanese only */
  CHECK(test_le64(call(app, 21, NULL, 0, NULL).data) == code_ja);
  emulator_set_language(&g_emu, 99u); /* out of range: ignored */
  CHECK(g_emu.hle.language == 2u);
  g_emu.hle.supported_languages = 0;
  emulator_set_language(&g_emu, SET_LANGUAGE_EN_US);
  uint8_t save_args[24];
  memset(save_args, 0, sizeof(save_args));
  save_args[0] = 1; /* account save */
  r = call(app, 26, save_args, sizeof(save_args), NULL);
  uint64_t sizes[2];
  memcpy(sizes, r.data, sizeof(sizes));
  CHECK(sizes[0] == AM_SAVE_DATA_SIZE && sizes[1] == AM_SAVE_JOURNAL_SIZE);

  /* Storage: create, write, read back; out of bounds refused. */
  const uint32_t creator = object(proxy, 11, NULL, 0);
  const uint64_t size = 16;
  const uint32_t storage = object(creator, 10, &size, sizeof(size));
  const uint32_t accessor = object(storage, 0, NULL, 0);
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x9000), "0123456789", 10));
  Test_Ipc_Message a;
  memset(&a, 0, sizeof(a));
  a.sends[0] = (Test_Ipc_Buffer){SCRATCH(0x9000), 10, 0};
  a.send_count = 1;
  const uint64_t offset = 4;
  (void)call(accessor, 10, &offset, sizeof(offset), &a);
  const uint64_t far = 10;
  (void)call_ex(accessor, 10, &far, sizeof(far), &a, AM_RESULT_OUT_OF_BOUNDS);
  Test_Ipc_Message b;
  memset(&b, 0, sizeof(b));
  b.receives[0] = (Test_Ipc_Buffer){SCRATCH(0xA000), 16, 0};
  b.receive_count = 1;
  const uint64_t zero = 0;
  (void)call(accessor, 11, &zero, sizeof(zero), &b);
  char back[17] = {0};
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0xA000), back, 16));
  CHECK(memcmp(back + 4, "0123456789", 10) == 0 && back[0] == 0);
  /* Closing the IStorage frees its slot. */
  uint32_t live = 0;
  for (uint32_t i = 0; i < AM_STORAGE_CAPACITY; i++) live += g_emu.am.storages[i].in_use;
  CHECK(live == 1);
  CPU_Register_File *regs = g_emu.cpu_backend->get_register_file(g_emu.cpu_state);
  regs->x[0] = storage;
  hle_on_svc(g_emu.cpu_state, 0x16, &g_emu.hle);
  live = 0;
  for (uint32_t i = 0; i < AM_STORAGE_CAPACITY; i++) live += g_emu.am.storages[i].in_use;
  CHECK(regs->x[0] == 0 && live == 0);
}


/* audren:u with libnx's REV4 update layout: one mono PCM16 voice into the
 * final mix (left x1.0, right x0.5) and a stereo device sink. */
static void put16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static void put32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void putf(uint8_t *p, float v) { memcpy(p, &v, 4); }
static void put64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }


/* The host's SD card files leave EMULATOR_SAVE_RESERVE_BYTES to saves: a
 * full card used to make every later commit fail, unseen by the player. */
static void test_sd_leaves_room_for_saves(void) {
  static uint8_t chunk[8 * 1024 * 1024];
  char path[32];
  uint32_t files = 0;
  while (files < 32u) {
    snprintf(path, sizeof(path), "/full/%u.bin", files);
    if (!emulator_sd_card_has_room(&g_emu, path, sizeof(chunk))) break;
    CHECK_OK(emulator_sd_card_write_file(&g_emu, path, chunk, sizeof(chunk)));
    files++;
  }
  CHECK(files > 0 && files < 32u);
  CHECK(ramfs_free_bytes(&g_emu.ramfs) >= EMULATOR_SAVE_RESERVE_BYTES);
  /* A save of a third of the room still commits, again and again. */
  uint8_t attribute[FS_SAVE_ATTRIBUTE_BYTES] = {0x5b};
  attribute[0x20] = 1; /* SaveDataType Account */
  uint32_t root = 0, node = 0;
  CHECK(fs_save_root(&g_emu.fs, 1, attribute, true, &root) == 0);
  CHECK(ramfs_create_file(g_emu.fs.pool, root, "/slot.bin", 0) == 0);
  CHECK(ramfs_lookup(g_emu.fs.pool, root, "/slot.bin", &node) == 0);
  CHECK(ramfs_write(g_emu.fs.pool, node, 0, chunk, sizeof(chunk)) == 0);
  for (uint32_t i = 0; i < 3; i++) CHECK(fs_commit_save(&g_emu.fs, root) == 0);
  /* A file is replaced by one no larger, though the card is full. */
  CHECK(emulator_sd_card_has_room(&g_emu, "/full/0.bin", sizeof(chunk)) &&
        !emulator_sd_card_has_room(&g_emu, "/full/new.bin", sizeof(chunk)));
  for (uint32_t i = 0; i < files; i++) {
    snprintf(path, sizeof(path), "/full/%u.bin", i);
    CHECK(ramfs_delete_file(g_emu.fs.pool, g_emu.fs.sd_root, path) == 0);
  }
}

/* Guest-write mirroring support (§15): the SD manifest lists files with a
 * version that changes on every write, and the generation counter moves. */
static void test_sd_manifest(void) {
  CHECK_OK(emulator_sd_card_write_file(&g_emu, "/mirror/a.txt", "hello", 5));
  CHECK_OK(emulator_sd_card_write_file(&g_emu, "/mirror/sub dir/b.bin", "xy", 2));
  const uint64_t g0 = emulator_sd_card_generation(&g_emu);
  static char manifest[0x4000];
  const uint64_t need = emulator_sd_card_manifest(&g_emu, NULL, 0);
  CHECK(need > 0 && need < sizeof(manifest));
  CHECK(emulator_sd_card_manifest(&g_emu, manifest, sizeof(manifest)) == need);
  manifest[need] = '\0';
  CHECK(strstr(manifest, " 5 /mirror/a.txt\n") != NULL);
  CHECK(strstr(manifest, " 2 /mirror/sub dir/b.bin\n") != NULL);
  char before[64] = {0};
  const char *line = strstr(manifest, "/mirror/a.txt");
  const char *start = line;
  while (start > manifest && start[-1] != '\n') start--;
  memcpy(before, start, (size_t)(line - start));
  /* Rewrite: the version (and generation) change. */
  CHECK_OK(emulator_sd_card_write_file(&g_emu, "/mirror/a.txt", "HELLO!", 6));
  CHECK(emulator_sd_card_generation(&g_emu) != g0);
  const uint64_t need2 = emulator_sd_card_manifest(&g_emu, manifest, sizeof(manifest));
  manifest[need2] = '\0';
  CHECK(strstr(manifest, " 6 /mirror/a.txt\n") != NULL && strstr(manifest, before) == NULL);
  char data[16] = {0};
  CHECK(emulator_sd_card_read_file(&g_emu, "/mirror/a.txt", data, sizeof(data)) == 6 && memcmp(data, "HELLO!", 6) == 0);
  CHECK(emulator_sd_card_read_file(&g_emu, "/mirror/missing", data, sizeof(data)) == -1);

  /* Saves share the host file API under "save:SS:<attribute hex>/...":
   * the manifest lists them, writes create the save, reads find it. */
  char save_path[0x200];
  char key_hex[2 * FS_SAVE_ATTRIBUTE_BYTES + 1];
  memset(key_hex, '0', sizeof(key_hex) - 1u);
  key_hex[sizeof(key_hex) - 1u] = '\0';
  key_hex[0] = 'a';
  key_hex[1] = '5'; /* attribute byte 0 = 0xA5 */
  snprintf(save_path, sizeof(save_path), "save:03:%s/progress/slot1.dat", key_hex);
  CHECK_OK(emulator_sd_card_write_file(&g_emu, save_path, "SAVE", 4));
  uint8_t key[FS_SAVE_ATTRIBUTE_BYTES];
  memset(key, 0, sizeof(key));
  key[0] = 0xA5;
  uint32_t root = 0, node = 0;
  CHECK(fs_save_root(&g_emu.fs, 3, key, false, &root) == 0);
  CHECK(ramfs_lookup(&g_emu.ramfs, root, "/progress/slot1.dat", &node) == 0 && g_emu.ramfs.nodes[node].size == 4);
  const uint64_t need3 = emulator_sd_card_manifest(&g_emu, manifest, sizeof(manifest));
  CHECK(need3 < sizeof(manifest));
  manifest[need3] = '\0';
  char expect[0x200];
  snprintf(expect, sizeof(expect), " 4 %s\n", save_path);
  CHECK(strstr(manifest, expect) != NULL);
  memset(data, 0, sizeof(data));
  CHECK(emulator_sd_card_read_file(&g_emu, save_path, data, sizeof(data)) == 4 && memcmp(data, "SAVE", 4) == 0);
  /* Reads never create a save; malformed save paths are rejected. */
  snprintf(save_path, sizeof(save_path), "save:04:%s/progress/slot1.dat", key_hex);
  CHECK(emulator_sd_card_read_file(&g_emu, save_path, data, sizeof(data)) == -1);
  CHECK(fs_save_root(&g_emu.fs, 4, key, false, &root) != 0);
  CHECK(!error_is_ok(emulator_sd_card_write_file(&g_emu, "save:03:zz/x", "x", 1)));
  snprintf(save_path, sizeof(save_path), "save:03:%sX", key_hex);
  CHECK(!error_is_ok(emulator_sd_card_write_file(&g_emu, save_path, "x", 1)));
}


/* ns:am2 (no installed titles), pdm:qry (no history), pm:shell (no other
 * application), fsp-srv save-data info readers (empty). */
/* svcGetInfo's random words: those that seed a title's UUIDs change with
 * the host's seed, those that place its thread stacks do not. */
#define INFO_RANDOM_ENTROPY 11u
static uint64_t random_word(uint64_t index) {
  CPU_Register_File *regs = g_emu.cpu_backend->get_register_file(g_emu.cpu_state);
  regs->x[1] = INFO_RANDOM_ENTROPY;
  regs->x[2] = 0;
  regs->x[3] = index;
  hle_on_svc(g_emu.cpu_state, 0x29, &g_emu.hle);
  CHECK(regs->x[0] == 0);
  return regs->x[1];
}

static void test_random_entropy(void) {
  uint64_t words[4];
  for (uint64_t i = 0; i < 4u; i++) words[i] = random_word(i);
  g_emu.process.entropy_seed = 0x1234;
  for (uint64_t i = 0; i < 4u; i++) CHECK((random_word(i) != words[i]) == (i < 2u) && random_word(i) == random_word(i));
  g_emu.process.entropy_seed = 0;
  CHECK(random_word(0) == words[0]);
}

/* svcSetThreadActivity / svcGetThreadContext3: a created thread can be
 * paused (never picked) and resumed, and its context read back - what
 * Unity's garbage collector does to every thread. */
static void test_thread_activity(void) {
  CPU_Register_File *regs = g_emu.cpu_backend->get_register_file(g_emu.cpu_state);
  const uint64_t entry = g_emu.process.address_space.code.base + 0x40u;
  const uint64_t stack_top = g_emu.process.main_thread_stack.base + g_emu.process.main_thread_stack.size;
  regs->x[1] = entry;
  regs->x[2] = 0x1234;
  regs->x[3] = stack_top - 0x1000u;
  regs->x[4] = 44;
  regs->x[5] = 0;
  hle_on_svc(g_emu.cpu_state, 0x08, &g_emu.hle);
  CHECK((uint32_t)regs->x[0] == 0);
  const uint32_t thread = (uint32_t)regs->x[1];
  Sched_Thread *t = (Sched_Thread *)handle_table_get(&g_emu.process.handles, thread, KERNEL_OBJECT_THREAD);
  CHECK(t != NULL);
  regs->x[0] = thread;
  regs->x[1] = 1; /* paused */
  hle_on_svc(g_emu.cpu_state, 0x32, &g_emu.hle);
  CHECK((uint32_t)regs->x[0] == 0 && t->paused);
  regs->x[0] = thread;
  regs->x[1] = 7; /* not an activity */
  hle_on_svc(g_emu.cpu_state, 0x32, &g_emu.hle);
  CHECK((uint32_t)regs->x[0] == HLE_RESULT_INVALID_ENUM_VALUE);
  /* ThreadContext: x0 = the argument, pc = the entry, sp = the stack top. */
  regs->x[0] = SCRATCH(0xB000);
  regs->x[1] = thread;
  hle_on_svc(g_emu.cpu_state, 0x33, &g_emu.hle);
  CHECK((uint32_t)regs->x[0] == 0);
  uint64_t ctx_x0 = 0, ctx_sp = 0, ctx_pc = 0;
  CHECK_OK(vmm_read64(g_emu.vmm, SCRATCH(0xB000), &ctx_x0));
  CHECK_OK(vmm_read64(g_emu.vmm, SCRATCH(0xB000) + 8u * 31u, &ctx_sp));
  CHECK_OK(vmm_read64(g_emu.vmm, SCRATCH(0xB000) + 8u * 32u, &ctx_pc));
  CHECK(ctx_x0 == 0x1234 && ctx_pc == entry && ctx_sp == stack_top - 0x1000u);
  regs->x[0] = thread;
  regs->x[1] = 0; /* runnable */
  hle_on_svc(g_emu.cpu_state, 0x32, &g_emu.hle);
  CHECK((uint32_t)regs->x[0] == 0 && !t->paused);
  regs->x[0] = 0xdead;
  regs->x[1] = 1;
  hle_on_svc(g_emu.cpu_state, 0x32, &g_emu.hle);
  CHECK((uint32_t)regs->x[0] == HLE_RESULT_INVALID_HANDLE);
}

/* svcSetThreadCoreMask: an affinity that excludes the ideal core moves the
 * ideal core into it (MK8DX's job workers pin to cores 1 and 2 and index
 * per-core contexts by GetCurrentProcessorNumber; both reporting core 0
 * made two workers share one). */
static void test_core_mask_moves_ideal_core(void) {
  CPU_Register_File *regs = g_emu.cpu_backend->get_register_file(g_emu.cpu_state);
  regs->x[1] = g_emu.process.address_space.code.base + 0x40u;
  regs->x[2] = 0;
  regs->x[3] = g_emu.process.main_thread_stack.base + g_emu.process.main_thread_stack.size - 0x2000u;
  regs->x[4] = 44;
  regs->x[5] = 0; /* ideal core 0 */
  hle_on_svc(g_emu.cpu_state, 0x08, &g_emu.hle);
  CHECK((uint32_t)regs->x[0] == 0);
  const uint32_t thread = (uint32_t)regs->x[1];
  regs->x[0] = thread;
  regs->x[1] = 0xFFFFFFFDu; /* -3: keep the ideal core */
  regs->x[2] = 0x4;         /* core 2 only */
  hle_on_svc(g_emu.cpu_state, 0x0F, &g_emu.hle);
  CHECK((uint32_t)regs->x[0] == 0);
  regs->x[2] = thread;
  hle_on_svc(g_emu.cpu_state, 0x0E, &g_emu.hle);
  CHECK((uint32_t)regs->x[0] == 0 && regs->x[1] == 2u && regs->x[2] == 0x4u);
}

/* Threads whose handle is closed are reclaimed once they can never run:
 * creating and joining short-lived workers far past the thread table's
 * size keeps working (a Unity title does this every few frames), while a
 * live thread with a closed handle keeps its slot. */
static uint32_t create_thread(void) {
  CPU_Register_File *regs = g_emu.cpu_backend->get_register_file(g_emu.cpu_state);
  regs->x[1] = g_emu.process.address_space.code.base + 0x40u;
  regs->x[2] = 0;
  regs->x[3] = g_emu.process.main_thread_stack.base + g_emu.process.main_thread_stack.size - 0x1000u;
  regs->x[4] = 44;
  regs->x[5] = 0;
  hle_on_svc(g_emu.cpu_state, 0x08, &g_emu.hle);
  CHECK((uint32_t)regs->x[0] == 0);
  return (uint32_t)regs->x[1];
}

static void close_handle(uint32_t handle) {
  CPU_Register_File *regs = g_emu.cpu_backend->get_register_file(g_emu.cpu_state);
  regs->x[0] = handle;
  hle_on_svc(g_emu.cpu_state, 0x16, &g_emu.hle);
  CHECK((uint32_t)regs->x[0] == 0);
}

/* hwopus: one DecodeInterleaved* call (`command`) of `packet` behind its
 * 8-byte header; the PCM is read back into `pcm`. Samples per channel, or
 * 0 if the call failed. */
static uint32_t hwopus_test_decode(uint32_t decoder, uint32_t command, const uint8_t *packet, uint32_t bytes,
                                   int16_t *pcm, uint32_t pcm_bytes) {
  static uint8_t in[8 + 8192];
  CHECK(bytes <= sizeof(in) - 8u);
  memset(in, 0, 8);
  in[2] = (uint8_t)(bytes >> 8);
  in[3] = (uint8_t)bytes;
  memcpy(in + 8, packet, bytes);
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x2C000), in, 8u + bytes));
  Test_Ipc_Message d;
  memset(&d, 0, sizeof(d));
  d.sends[0] = (Test_Ipc_Buffer){SCRATCH(0x2C000), 8u + bytes, 0};
  d.send_count = 1;
  d.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x2D000), pcm_bytes, 0};
  d.receive_count = 1;
  const uint32_t no_reset = 0;
  const Test_Ipc_Reply r = call(decoder, command, &no_reset, sizeof(no_reset), &d);
  if (r.result != 0 || test_le32(r.data) != 8u + bytes) return 0;
  const uint32_t samples = test_le32(r.data + 4);
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0x2D000), pcm, pcm_bytes));
  return samples;
}

/* The decoded 20 ms block is the 1 kHz test tone: loud (RMS well above
 * noise) and crossing zero about 40 times on the first channel. */
static bool hwopus_test_is_tone(const int16_t *pcm, uint32_t channels) {
  const uint32_t frame = 960u, expected_crossings = 40u, slack = 4u;
  const double min_rms = 2000.0;
  double energy = 0.0;
  uint32_t crossings = 0;
  for (uint32_t i = 0; i < frame; i++) {
    const double v = pcm[i * channels];
    energy += v * v;
    if (i > 0 && (pcm[(i - 1u) * channels] < 0) != (pcm[i * channels] < 0)) crossings++;
  }
  return energy / frame > min_rms * min_rms && crossings + slack >= expected_crossings &&
         crossings <= expected_crossings + slack;
}

static void test_thread_reclaim(void) {
  const uint32_t live = create_thread();
  Sched_Thread *keeper = (Sched_Thread *)handle_table_get(&g_emu.process.handles, live, KERNEL_OBJECT_THREAD);
  CHECK(keeper != NULL);
  keeper->state = THREAD_STATE_WAITING; /* blocked forever: never runs in this test */
  keeper->wait = WAIT_SLEEP;
  const uint64_t keeper_id = keeper->thread_id;
  close_handle(live);
  for (uint32_t i = 0; i < 3u * SCHEDULER_MAX_THREADS; i++) {
    const uint32_t h = create_thread();
    Sched_Thread *t = (Sched_Thread *)handle_table_get(&g_emu.process.handles, h, KERNEL_OBJECT_THREAD);
    CHECK(t != NULL);
    if (!t) return;
    if (i % 2u) scheduler_exit_thread(&g_emu.scheduler, t, g_emu.cpu_backend); /* else: never started */
    close_handle(h);
  }
  CHECK(keeper->state == THREAD_STATE_WAITING && keeper->thread_id == keeper_id && keeper->handle_closed);
  scheduler_exit_thread(&g_emu.scheduler, keeper, g_emu.cpu_backend);
}

/* Small services the Nintendo SDK opens at start-up: lm, ectx:aw, ldr:ro,
 * aoc:u and the vi:s / vi:m ports all answer. */
/* The output behind an IAudioOut's handle; how many there are. */
static const Audout_Session *audout_of(uint32_t handle) {
  const IPC_Session *session = handle_table_get(&g_emu.process.handles, handle, KERNEL_OBJECT_SESSION);
  return session ? &g_emu.audout.sessions[session->objects[0].state] : NULL;
}
static uint32_t audouts_open(void) {
  uint32_t open = 0;
  for (uint32_t i = 0; i < AUDOUT_SESSIONS; i++) open += g_emu.audout.sessions[i].open;
  return open;
}

/* IAudioOut Stop releases every queued buffer and signals the buffer
 * event (a Unity title's audio thread wakes on it and exits). hid writes
 * the SDK's NpadCondition block. ILibraryAppletCreator 3 creates applets. */
static void test_sdk_behaviours(void) {
  /* audout: open, register the event, append, stop. */
  const uint32_t audout = service("audout:u");
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.receives[0] = (Test_Ipc_Buffer){SCRATCH(0xC000), 0x100, 0};
  m.receive_count = 1;
  m.sends[0] = (Test_Ipc_Buffer){SCRATCH(0xC100), 0x100, 0};
  m.send_count = 1;
  const uint32_t params[2] = {48000, 2};
  Test_Ipc_Reply r = call(audout, 1, params, sizeof(params), &m);
  CHECK(r.move_count == 1);
  const uint32_t out = r.move_handles[0];
  r = call(out, 4, NULL, 0, NULL);
  CHECK(r.copy_count == 1);
  Kernel_Event *ev = (Kernel_Event *)handle_table_get(&g_emu.process.handles, r.copy_handles[0],
                                                      KERNEL_OBJECT_EVENT_READABLE);
  CHECK(ev != NULL);
  const uint64_t desc[5] = {0, SCRATCH(0xD000), 0x400, 0x400, 0};
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0xC200), desc, sizeof(desc)));
  Test_Ipc_Message a;
  memset(&a, 0, sizeof(a));
  a.sends[0] = (Test_Ipc_Buffer){SCRATCH(0xC200), sizeof(desc), 0};
  a.send_count = 1;
  const uint64_t tag = 0x77;
  CHECK(call(out, 3, &tag, sizeof(tag), &a).result == 0);
  ev->signaled = false;
  CHECK(call(out, 2, NULL, 0, NULL).result == 0); /* Stop */
  CHECK(ev->signaled && audout_of(out)->queue_count == 0 && audout_of(out)->released_count == 1u);
  close_handle(out);

  /* hid NpadCondition: hold type + initialized at 0x3E200. */
  const uint32_t hid = service("hid");
  const uint64_t aruid = 0;
  const uint32_t resource = object(hid, 0, &aruid, sizeof(aruid));
  (void)call(resource, 0, NULL, 0, NULL); /* the shared memory exists */
  const struct { uint64_t aruid, type; } hold = {0, 1};
  CHECK(call(hid, 120, &hold, sizeof(hold), NULL).result == 0);
  uint32_t held = 0;
  uint8_t initialized = 0;
  const uint64_t base = g_emu.hid.shared_memory->guest_pa + HID_NPAD_CONDITION_OFFSET;
  CHECK_OK(vmm_read_physical(g_emu.vmm, base + HID_NPAD_CONDITION_HOLD_TYPE, &held, sizeof(held)));
  CHECK_OK(vmm_read_physical(g_emu.vmm, base + HID_NPAD_CONDITION_INITIALIZED, &initialized, sizeof(initialized)));
  CHECK(held == 1 && initialized == 1);
}

static uint64_t g_left_loaded; /* a module test_sdk_startup_services leaves mapped */

static void test_sdk_startup_services(void) {
  const uint32_t lm = service("lm");
  const uint32_t logger = object(lm, 0, NULL, 0);
  CHECK(call(logger, 0, NULL, 0, NULL).result == 0);
  const uint32_t ectx = service("ectx:aw");
  const uint32_t registrar = object(ectx, 0, NULL, 0);
  const uint32_t descriptor = test_le32(call(registrar, 0, NULL, 0, NULL).data);
  CHECK(descriptor != 0 && test_le32(call(registrar, 0, NULL, 0, NULL).data) == descriptor + 1u);
  /* nsd: names come back as they were; there is no environment. */
  {
    const uint32_t nsd = service("nsd:u");
    static const char k_host[0x100] = "example.invalid";
    CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x9000), k_host, sizeof(k_host)));
    Test_Ipc_Message resolve = with_x(SCRATCH(0x9000), sizeof(k_host));
    resolve.receive_list[0] = (Test_Ipc_Buffer){SCRATCH(0x9100), sizeof(k_host), 0};
    resolve.receive_list_count = 1;
    CHECK(test_le32(call(nsd, 21, NULL, 0, &resolve).data) == 0);
    char host[sizeof(k_host)];
    CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0x9100), host, sizeof(host)));
    CHECK(memcmp(host, k_host, sizeof(host)) == 0);
    CHECK_OK(vmm_write64(g_emu.vmm, SCRATCH(0x9100), UINT64_MAX));
    resolve.static_count = 0;
    resolve.receive_list[0].size = 8;
    CHECK(call(nsd, 11, NULL, 0, &resolve).result == 0 && rd64(SCRATCH(0x9100)) == 0);
  }
  /* audin: no microphone in any list, and none opens. */
  {
    const uint32_t audin = service("audin:u");
    Test_Ipc_Message names;
    memset(&names, 0, sizeof(names));
    names.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x9000), 0x100, 0};
    names.receive_count = 1;
    static const uint32_t k_lists[] = {0, 2, 4};
    for (uint32_t i = 0; i < sizeof(k_lists) / sizeof(k_lists[0]); i++) {
      const Test_Ipc_Reply listed = call(audin, k_lists[i], NULL, 0, &names);
      CHECK(test_le32(listed.data) == 0);
    }
    CHECK(log_gap_hits(LOG_GAP_MICROPHONE) == 0); /* looking is no gap */
    const uint32_t open_in[4] = {48000, 0x00010000, 0, 0};
    names.sends[0] = (Test_Ipc_Buffer){SCRATCH(0x9200), 0x100, 0};
    names.send_count = 1;
    CHECK(AUDIN_RESULT_NOT_FOUND == 0x299u); /* 2153-0001 */
    CHECK(call_ex(audin, 1, open_in, sizeof(open_in), &names, AUDIN_RESULT_NOT_FOUND).move_count == 0);
    CHECK(call_ex(audin, 3, open_in, sizeof(open_in), &names, AUDIN_RESULT_NOT_FOUND).move_count == 0);
    CHECK(log_gap_hits(LOG_GAP_MICROPHONE) == 2u);
  }
  /* irs: every controller has a camera handle, no camera is connected and
   * none reports anything. GameMaker games ask for the handles while they start and
   * use the session unchecked: without the service they stop there. */
  {
    const uint32_t irs = service("irs");
    CHECK(call(irs, 319, (const uint64_t[2]){3, 0}, 16, NULL).result == 0);
    static const uint32_t k_npads[][2] = {{0, 0}, {7, 7}, {0x20, 8}}; /* the last is handheld */
    for (uint32_t i = 0; i < sizeof(k_npads) / sizeof(k_npads[0]); i++)
      CHECK(test_le32(call(irs, 311, &k_npads[i][0], 4, NULL).data) == k_npads[i][1]);
    const uint32_t no_player = 9;
    (void)call_ex(irs, 311, &no_player, 4, NULL, HLE_RESULT_INVALID_ENUM_VALUE);
    const Test_Ipc_Reply shared = call(irs, 304, (const uint64_t[1]){0}, 8, NULL);
    CHECK(shared.copy_count == 1 && shared.copy_handles[0] != 0);
    const uint64_t status = g_emu.irs.shared_memory->guest_pa;
    CHECK(g_emu.irs.shared_memory->size == 0x8000u);
    for (uint32_t i = 0; i < 9u; i++) {
      uint32_t camera[3] = {0, 1, 1};
      CHECK_OK(vmm_read_physical(g_emu.vmm, status + i * 0xE30ull, camera, sizeof(camera)));
      CHECK(camera[0] == 2u && camera[1] == 0 && camera[2] == 0); /* not connected, stopped, no mode */
    }
    CHECK(log_gap_hits(LOG_GAP_INFRARED) == 0); /* looking is no gap */
    const uint64_t run[8] = {0};
    CHECK(IRS_RESULT_NOT_CONNECTED == 0xDCCDu); /* 2205-0110 */
    /* The SDK ends the program when starting a processor fails; reading one
     * and the plugin's give the game their result. */
    static const uint32_t k_starts[] = {306, 307, 308, 312, 316, 317}, k_results[] = {309, 310};
    for (uint32_t i = 0; i < 6u; i++) CHECK(call(irs, k_starts[i], run, sizeof(run), NULL).result == 0);
    for (uint32_t i = 0; i < 2u; i++) (void)call_ex(irs, k_results[i], run, sizeof(run), NULL, IRS_RESULT_NOT_CONNECTED);
    CHECK(log_gap_hits(LOG_GAP_INFRARED) == 8u);
    uint32_t still = 0;
    CHECK_OK(vmm_read_physical(g_emu.vmm, status, &still, sizeof(still)));
    CHECK(still == 2u); /* not connected */
    CHECK(call(irs, 305, run, 16, NULL).result == 0);
    CHECK(call(irs, 303, run, 8, NULL).result == 0);
  }
  const uint32_t ro = service("ldr:ro");
  CHECK(call(ro, 4, NULL, 0, NULL).result == 0);
  /* LoadModule: a 3-page NRO (.text, .rodata, .data) plus a 1-page .bss
   * buffer is aliased at a fresh address with per-segment permissions; its
   * buffers become inaccessible until UnloadModule hands them back. */
  {
    const uint64_t nro = SCRATCH(0x20000), bss = SCRATCH(0x24000);
    uint8_t header[0x80];
    memset(header, 0, sizeof(header));
    const uint32_t fields[][2] = {{0x10, 0x304F524Eu}, {0x18, 0x3000}, {0x20, 0}, {0x24, 0x1000}, {0x28, 0x1000},
                                  {0x2C, 0x1000}, {0x30, 0x2000}, {0x34, 0x1000}, {0x38, 0x1000}};
    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); i++) memcpy(header + fields[i][0], &fields[i][1], 4);
    CHECK_OK(vmm_write_block(g_emu.vmm, nro, header, sizeof(header)));
    CHECK_OK(vmm_write32(g_emu.vmm, nro + 0x2000, 0xDA7A));
    const uint64_t args[5] = {0, nro, 0x3000, bss, 0x1000};
    Test_Ipc_Reply loaded = call(ro, 0, args, sizeof(args), NULL);
    const uint64_t base = test_le64(loaded.data);
    CHECK(base != 0 && (base & 0x1FFFFFu) == 0);
    VMM_Region_Info info;
    CHECK_OK(vmm_query(g_emu.vmm, base, &info));
    CHECK(info.is_mapped && info.perms == VMM_PERM_RX);
    CHECK_OK(vmm_query(g_emu.vmm, base + 0x1000, &info));
    CHECK(info.perms == VMM_PERM_R);
    CHECK_OK(vmm_query(g_emu.vmm, base + 0x2000, &info));
    CHECK(info.perms == VMM_PERM_RW && info.base_gva + info.size >= base + 0x4000); /* .data then .bss */
    uint32_t word = 0;
    CHECK_OK(vmm_read32(g_emu.vmm, base + 0x2000, &word));
    CHECK(word == 0xDA7A); /* the same pages, not a copy */
    CHECK_OK(vmm_query(g_emu.vmm, nro, &info));
    CHECK(info.perms == VMM_PERM_NONE);
    /* A second module goes elsewhere; a non-NRO is refused. */
    const uint64_t junk_args[5] = {0, SCRATCH(0x28000), 0x1000, 0, 0};
    (void)call_ex(ro, 0, junk_args, sizeof(junk_args), NULL, HLE_RESULT_INVALID_MEMORY_STATE);
    const uint64_t unload_args[2] = {0, base};
    CHECK(call(ro, 1, unload_args, sizeof(unload_args), NULL).result == 0);
    CHECK_OK(vmm_query(g_emu.vmm, base, &info));
    CHECK(!info.is_mapped);
    CHECK_OK(vmm_query(g_emu.vmm, nro, &info));
    CHECK(info.perms == VMM_PERM_RW);
    (void)call_ex(ro, 1, unload_args, sizeof(unload_args), NULL, HLE_RESULT_INVALID_MEMORY_STATE);

    /* In every kind of address space a module lies outside what the guest
     * fills later: a heap that grew into one was refused. */
    static const NPDM_Address_Space k_types[] = {NPDM_ADDRESS_SPACE_64_BIT_39, NPDM_ADDRESS_SPACE_64_BIT_36,
                                                 NPDM_ADDRESS_SPACE_32_BIT, NPDM_ADDRESS_SPACE_32_BIT_NO_RESERVED};
    const Address_Space own = g_emu.process.address_space;
    for (size_t i = 0; i < sizeof(k_types) / sizeof(k_types[0]); i++) {
      Address_Space *as = &g_emu.process.address_space;
      CHECK_OK(address_space_init(k_types[i], 0x100000, 0, as));
      const uint64_t at = test_le64(call(ro, 0, args, sizeof(args), NULL).data), size = 0x4000;
      const Address_Region regions[] = {as->code, as->heap, as->alias, as->stack, as->tls_io};
      for (size_t k = 0; k < sizeof(regions) / sizeof(regions[0]); k++)
        CHECK(at + size <= regions[k].base || at >= regions[k].base + regions[k].size);
      CHECK(at + size <= as->aslr.base + as->aslr.size);
      const uint64_t unload[2] = {0, at};
      CHECK(call(ro, 1, unload, sizeof(unload), NULL).result == 0);
    }
    g_emu.process.address_space = own;

    /* A program closed with a module loaded leaves none of it behind (main). */
    g_left_loaded = test_le64(call(ro, 0, args, sizeof(args), NULL).data);
    CHECK_OK(vmm_query(g_emu.vmm, g_left_loaded, &info));
    CHECK(info.is_mapped);
  }
  /* Offline answers for what big titles open at start-up (social.h). */
  {
    const uint32_t prepo = service("prepo:u");
    CHECK(call(prepo, 10104, NULL, 0, NULL).result == 0);
    CHECK(test_le32(call(prepo, 10300, NULL, 0, NULL).data) == 0);
    const uint32_t friends = object(service("friend:u"), 0, NULL, 0);
    CHECK(test_le32(call(friends, 10100, NULL, 0, NULL).data) == 0);
    CHECK(call(friends, 0, NULL, 0, NULL).copy_count == 1);
    CHECK(g_emu.social.friend_done_event->signaled); /* nobody waits on it for ever */
    const uint32_t notifications = object(service("friend:u"), 1, NULL, 0);
    (void)call_ex(notifications, 2, NULL, 0, NULL, FRIENDS_RESULT_NO_NOTIFICATION);
    const uint32_t storage = object(service("bcat:u"), 1, NULL, 0);
    CHECK(test_le32(call(storage, 10, NULL, 0, NULL).data) == 0);
    (void)call_ex(storage, 0, NULL, 0, NULL, BCAT_RESULT_NOT_FOUND);
    CHECK(object(service("bcat:u"), 0, NULL, 0) != 0);
    CHECK(call(service("caps:su"), 32, NULL, 0, NULL).result == 0);
    test_nfp();
    /* mii: an empty database; BuildDefault gives a CharInfo with a create
     * id and a name. */
    const uint32_t mii = object(service("mii:e"), 0, NULL, 0);
    CHECK(test_le32(call(mii, 2, NULL, 0, NULL).data) == 0);
    const uint32_t mii_index = 0;
    Test_Ipc_Reply built = call(mii, 7, &mii_index, sizeof(mii_index), NULL);
    CHECK(built.data[0] != 0 && built.data[0x10] == 'M' && built.data[0x12] == 'i');
    /* hwopus: libopus decodes real packets (a 1 kHz tone) through every
     * open form; with the pool full a decoder still gives the right count
     * of silent samples (the TOC count). */
    {
      const uint8_t celt_20ms = (uint8_t)(31u << 3); /* CELT FB 20 ms, one frame */
      CHECK(hwopus_packet_samples(&celt_20ms, 1, 48000) == 960);
      const uint8_t silk_two_10ms[2] = {(uint8_t)((0u << 3) | 1u), 0}; /* SILK 10 ms x2 */
      CHECK(hwopus_packet_samples(silk_two_10ms, 2, 48000) == 960);
      const uint8_t celt_code3[2] = {(uint8_t)((16u << 3) | 3u), 4}; /* 2.5 ms x4 */
      CHECK(hwopus_packet_samples(celt_code3, 2, 24000) == 240);
      const uint32_t hwopus = service("hwopus");
      const uint32_t open_params[2] = {48000, 2};
      const uint32_t decoder = object(hwopus, 0, open_params, sizeof(open_params));
      static int16_t pcm[960 * 2];
      CHECK(hwopus_test_decode(decoder, 0, k_tone_0, sizeof(k_tone_0), pcm, sizeof(pcm)) == 960);
      CHECK(hwopus_test_decode(decoder, 8, k_tone_1, sizeof(k_tone_1), pcm, sizeof(pcm)) == 960);
      CHECK(hwopus_test_decode(decoder, 0, k_tone_2, sizeof(k_tone_2), pcm, sizeof(pcm)) == 960);
      CHECK(hwopus_test_is_tone(pcm, 2));
      /* A code 3 packet whose frames run past its end: InvalidPacket, the
       * only result nn::codec hands its caller; the next packet decodes. */
      {
        const uint8_t broken[2] = {k_tone_0[0] | 3u, 0x3F};
        uint8_t wire[HWOPUS_PACKET_HEADER_BYTES + sizeof(broken)];
        memset(wire, 0, sizeof(wire));
        wire[3] = sizeof(broken); /* big-endian */
        memcpy(wire + HWOPUS_PACKET_HEADER_BYTES, broken, sizeof(broken));
        CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x9000), wire, sizeof(wire)));
        Test_Ipc_Message d;
        memset(&d, 0, sizeof(d));
        d.sends[0] = (Test_Ipc_Buffer){SCRATCH(0x9000), sizeof(wire), 0};
        d.send_count = 1;
        d.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x10000), 3840, 0};
        d.receive_count = 1;
        const uint32_t reset = 0;
        (void)call_ex(decoder, 8, &reset, sizeof(reset), &d, HWOPUS_RESULT_INVALID_PACKET);
        CHECK(HWOPUS_RESULT_INVALID_PACKET == 0x226Fu);
      }
      /* Several frames in one packet, longer than any one frame can be: all
       * six of them come out, the tone to the end. The same with its claimed
       * size past the buffer, cut short, or past what is read at all: refused,
       * and the decoder goes on. */
      {
        enum { FRAMES = 6, SAMPLES = 960 * FRAMES };
        static int16_t six[SAMPLES * 2];
        CHECK(sizeof(k_tone_long) > 1275u);
        CHECK(hwopus_test_decode(decoder, 8, k_tone_long, sizeof(k_tone_long), six, sizeof(six)) == SAMPLES);
        for (uint32_t f = 1; f < FRAMES; f++) CHECK(hwopus_test_is_tone(six + 960u * 2u * f, 2));
        const struct { uint32_t claimed, sent; } k_bad[] = {
            {sizeof(k_tone_long) + 1u, sizeof(k_tone_long)}, /* one byte past the buffer */
            {sizeof(k_tone_long), 1000u},                    /* a buffer too short */
            {1300u, 1300u},                                  /* whole, but its frames do not fit in it */
            {HWOPUS_MAX_PACKET_BYTES + 1u, 0x10100u},        /* more than is read */
            {0xFFFFFFFFu, sizeof(k_tone_long)}};             /* a size that wraps */
        for (uint32_t i = 0; i < sizeof(k_bad) / sizeof(k_bad[0]); i++) {
          const uint8_t header[HWOPUS_PACKET_HEADER_BYTES] = {(uint8_t)(k_bad[i].claimed >> 24), (uint8_t)(k_bad[i].claimed >> 16),
                                                              (uint8_t)(k_bad[i].claimed >> 8), (uint8_t)k_bad[i].claimed};
          CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x10000), header, sizeof(header)));
          CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x10000) + sizeof(header), k_tone_long, sizeof(k_tone_long)));
          Test_Ipc_Message d;
          memset(&d, 0, sizeof(d));
          d.sends[0] = (Test_Ipc_Buffer){SCRATCH(0x10000), sizeof(header) + k_bad[i].sent, 0};
          d.send_count = 1;
          d.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x2D000), sizeof(six), 0};
          d.receive_count = 1;
          const uint32_t no_reset = 0;
          (void)call_ex(decoder, 8, &no_reset, sizeof(no_reset), &d, HWOPUS_RESULT_INVALID_PACKET);
        }
        CHECK(log_limit_hits(LOG_LIMIT_OPUS_PACKET) == 1u); /* only the one Voland does not read */
        CHECK(hwopus_test_decode(decoder, 8, k_tone_long, sizeof(k_tone_long), six, sizeof(six)) == SAMPLES);
      }
      /* Multistream: two mono streams onto two channels. */
      static uint32_t ms_params[4 + 64];
      memset(ms_params, 0, sizeof(ms_params));
      ms_params[0] = 48000;
      ms_params[1] = 2;
      ms_params[2] = 2;
      ms_params[3] = 0;
      ms_params[4] = 0x0100u; /* mapping {0, 1} */
      Test_Ipc_Message o;
      memset(&o, 0, sizeof(o));
      CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x2E000), ms_params, sizeof(ms_params)));
      o.sends[0] = (Test_Ipc_Buffer){SCRATCH(0x2E000), sizeof(ms_params), 0};
      o.send_count = 1;
      const Test_Ipc_Reply opened = call(hwopus, 2, NULL, 0, &o);
      CHECK(opened.move_count == 1);
      const uint32_t ms = opened.move_handles[0];
      CHECK(hwopus_test_decode(ms, 9, k_ms_tone_0, sizeof(k_ms_tone_0), pcm, sizeof(pcm)) == 960);
      CHECK(hwopus_test_decode(ms, 2, k_ms_tone_1, sizeof(k_ms_tone_1), pcm, sizeof(pcm)) == 960);
      CHECK(hwopus_test_is_tone(pcm, 2));
      /* Fill the pool: the extra decoder falls back to silence; closing
       * one returns its slot to the next open. */
      uint32_t extra[HWOPUS_SLOTS];
      for (uint32_t i = 0; i < HWOPUS_SLOTS; i++) extra[i] = object(hwopus, 0, open_params, sizeof(open_params));
      const uint32_t silent = extra[HWOPUS_SLOTS - 1u];
      CHECK(hwopus_test_decode(silent, 0, k_tone_0, sizeof(k_tone_0), pcm, sizeof(pcm)) == 960);
      bool all_zero = true;
      for (uint32_t i = 0; i < 960u * 2u; i++) all_zero = all_zero && pcm[i] == 0;
      CHECK(all_zero);
      close_handle(extra[0]);
      const uint32_t reopened = object(hwopus, 0, open_params, sizeof(open_params));
      CHECK(hwopus_test_decode(reopened, 0, k_tone_0, sizeof(k_tone_0), pcm, sizeof(pcm)) == 960);
      CHECK(hwopus_test_decode(reopened, 0, k_tone_1, sizeof(k_tone_1), pcm, sizeof(pcm)) == 960);
      CHECK(hwopus_test_decode(reopened, 0, k_tone_2, sizeof(k_tone_2), pcm, sizeof(pcm)) == 960);
      CHECK(hwopus_test_is_tone(pcm, 2));
      close_handle(reopened);
      for (uint32_t i = 1; i < HWOPUS_SLOTS; i++) close_handle(extra[i]);
      close_handle(ms);
      close_handle(decoder);
      for (uint32_t i = 0; i < HWOPUS_SLOTS; i++) CHECK(!g_emu.hwopus.slot_used[i]);
    }
    /* fatal:u stops the process as crashed. */
    const uint32_t fatal_result = 0x1234u;
    (void)call(service("fatal:u"), 1, &fatal_result, sizeof(fatal_result), NULL);
    CHECK(g_emu.scheduler.process_crashed);
    g_emu.scheduler.process_crashed = false;
    /* svcBreak: a notification-only break (bit 31 - SSBU announces each
     * module it loads) answers success and is no crash; a plain one is. */
    CPU_Register_File *regs = g_emu.cpu_backend->get_register_file(g_emu.cpu_state);
    regs->x[0] = HLE_BREAK_NOTIFICATION_ONLY | 3u;
    regs->x[1] = 0;
    regs->x[2] = 0;
    hle_on_svc(g_emu.cpu_state, 0x26, &g_emu.hle);
    CHECK(regs->x[0] == HLE_RESULT_SUCCESS && !g_emu.scheduler.process_crashed);
    /* It logs the text its registers point at, not what is no text. */
    static const char message[] = "script.lua:12: bad\nvalue";
    static const uint8_t binary[] = "binary \x80 data";
    CHECK(error_is_ok(vmm_write_block(g_emu.vmm, SCRATCH(0x6300), message, sizeof(message))));
    CHECK(error_is_ok(vmm_write_block(g_emu.vmm, SCRATCH(0x6340), binary, sizeof(binary))));
    regs->x[0] = 0;
    regs->x[19] = SCRATCH(0x6300);
    regs->x[20] = SCRATCH(0x6340);
    hle_on_svc(g_emu.cpu_state, 0x26, &g_emu.hle);
    CHECK(g_emu.scheduler.process_crashed);
    static char problems[(LOG_DISTINCT_PROBLEMS + 1u) * LOG_RECENT_LINE_BYTES];
    log_distinct_problems(problems, sizeof(problems));
    CHECK(strstr(problems, "x19 -> \"script.lua:12: bad value\"") != NULL && strstr(problems, "binary ") == NULL);
    g_emu.scheduler.process_crashed = false;
  }
  const uint32_t aoc = service("aoc:u");
  Test_Ipc_Reply r = call(aoc, 2, NULL, 0, NULL);
  CHECK(test_le32(r.data) == 0);
  {
    /* Installed add-ons (ns_set_addons): counted, listed from an offset. */
    static const uint32_t indices[3] = {1, 3, 7};
    ns_set_addons(&g_emu.ns, indices, 3);
    CHECK(test_le32(call(aoc, 2, NULL, 0, NULL).data) == 3);
    const uint32_t list_in[4] = {1, 5, 0, 0}; /* offset, count, pid */
    Test_Ipc_Message m;
    memset(&m, 0, sizeof(m));
    m.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x6200), 16, 0};
    m.receive_count = 1;
    r = call(aoc, 3, list_in, sizeof(list_in), &m);
    CHECK(test_le32(r.data) == 2);
    uint32_t listed[2] = {0};
    CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0x6200), listed, sizeof(listed)));
    CHECK(listed[0] == 3 && listed[1] == 7);
    ns_set_addons(&g_emu.ns, NULL, 0);
  }
  r = call(aoc, 8, NULL, 0, NULL);
  CHECK(r.copy_count == 1);
  const uint32_t policy = 0;
  CHECK(object(service("vi:s"), 1, &policy, sizeof(policy)) != 0);
  CHECK(object(service("vi:m"), 2, &policy, sizeof(policy)) != 0);
  /* mm:u (the video decoders' clock manager): Initialize -> id, SetAndWait, Get. */
  const uint32_t mm = service("mm:u");
  const uint32_t init[3] = {2, 0, 0}; /* module, priority, event clear mode */
  r = call(mm, 4, init, sizeof(init), NULL);
  const uint32_t id = test_le32(r.data);
  CHECK(r.result == 0 && id != 0);
  const uint32_t set[3] = {id, 600000000u, 700000000u};
  CHECK(call(mm, 6, set, sizeof(set), NULL).result == 0);
  r = call(mm, 7, &id, sizeof(id), NULL);
  CHECK(r.result == 0 && test_le32(r.data) == 600000000u);
  CHECK(call(mm, 5, &id, sizeof(id), NULL).result == 0);
}

/* pctl: the SDK opens pctl and pctl:s, creates the service on each and
 * closes the port sessions - every handle must close. */
static void test_pctl(void) {
  CPU_Register_File *regs = g_emu.cpu_backend->get_register_file(g_emu.cpu_state);
  const char *const ports[] = {"pctl", "pctl:s"};
  for (uint32_t i = 0; i < 2u; i++) {
    const uint32_t port = service(ports[i]);
    const uint32_t pc = object(port, 1, NULL, 0);
    Test_Ipc_Reply r = call(pc, 1031, NULL, 0, NULL);
    CHECK(r.data[0] == 0); /* not restricted */
    regs->x[0] = port;
    hle_on_svc(g_emu.cpu_state, 0x16, &g_emu.hle);
    CHECK((uint32_t)regs->x[0] == 0);
    regs->x[0] = pc;
    hle_on_svc(g_emu.cpu_state, 0x16, &g_emu.hle);
    CHECK((uint32_t)regs->x[0] == 0);
  }
}

static void test_system_queries(void) {
  const uint32_t ns = service("ns:am2");
  const uint32_t manager = object(ns, 7996, NULL, 0);
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x9000), 0x180, 0};
  m.receive_count = 1;
  const uint32_t offset = 0;
  Test_Ipc_Reply r = call(manager, 0, &offset, sizeof(offset), &m);
  CHECK(test_le32(r.data) == 0);
  r = call(manager, 1, NULL, 0, NULL);
  CHECK(test_le64(r.data) == 0);
  const uint8_t control_in[16] = {0};
  (void)call_ex(manager, 400, control_in, sizeof(control_in), &m, NS_RESULT_APPLICATION_NOT_FOUND);
  /* IContentManagementInterface (7998, libnx's numbering): storage sizes,
   * no content meta, nothing running. */
  const uint32_t content = object(ns, 7998, NULL, 0);
  const uint64_t sd_storage = 5;
  r = call(content, 47, &sd_storage, sizeof(sd_storage), NULL);
  const uint64_t total = test_le64(r.data);
  r = call(content, 48, &sd_storage, sizeof(sd_storage), NULL);
  CHECK(total > 0 && test_le64(r.data) <= total);
  const uint64_t app_id = 0x0100000000010000ull;
  r = call(content, 600, &app_id, sizeof(app_id), NULL);
  CHECK(test_le32(r.data) == 0);
  r = call(content, 607, NULL, 0, NULL);
  CHECK(r.data[0] == 0);
  r = call(content, 11, &app_id, sizeof(app_id), NULL);
  CHECK(r.result == 0);
  CHECK(call(content, 43, NULL, 0, NULL).result == 0);
  r = call(manager, 44, NULL, 0, NULL);
  CHECK(r.copy_count == 1);
  const uint32_t pdm = service("pdm:qry");
  r = call(pdm, 5, NULL, 0, NULL);
  CHECK(test_le64(r.data) == 0 && test_le64(r.data + 8) == 0);
  const uint32_t pm = service("pm:shell");
  (void)call_ex(pm, 6, NULL, 0, NULL, PM_RESULT_PROCESS_NOT_FOUND);
  const uint32_t fs = service("fsp-srv");
  const uint8_t space = 1;
  const uint32_t reader = object(fs, 61, &space, sizeof(space));
  r = call(reader, 0, NULL, 0, &m);
  CHECK(test_le64(r.data) == 0);
  /* BIS: an empty, writable partition. */
  const uint32_t user_partition = 30;
  Test_Ipc_Message x = with_x(SCRATCH(0x9200), 0x300);
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x9200), "\0", 1));
  const Test_Ipc_Reply bis = call(fs, 11, &user_partition, sizeof(user_partition), &x);
  CHECK(bis.move_count == 1);
  /* ncm: storages open and are empty. */
  const uint32_t ncm = service("ncm");
  const uint8_t storage_id = 4; /* SdCard */
  const uint32_t storage = object(ncm, 4, &storage_id, sizeof(storage_id));
  r = call(storage, 12, NULL, 0, NULL);
  CHECK(test_le32(r.data) == 0);
  const uint32_t database = object(ncm, 5, &storage_id, sizeof(storage_id));
  r = call(database, 7, NULL, 0, &m);
  CHECK(test_le32(r.data) == 0 && test_le32(r.data + 4) == 0);
  /* es: no tickets. */
  const uint32_t es = service("es");
  r = call(es, 9, NULL, 0, NULL);
  CHECK(test_le32(r.data) == 0);
  /* usb:ds (11.0.0+ layout): detached. */
  const uint32_t usb = service("usb:ds");
  const uint32_t ds = object(usb, 0, NULL, 0);
  r = call(ds, 3, NULL, 0, NULL);
  CHECK(test_le32(r.data) == 0);
  /* usb:hs (2.0.0+ layout): nothing plugged in; events are real handles
   * (a USB-drive thread waits on them), acquiring fails. */
  const uint32_t hs = service("usb:hs");
  CHECK(call(hs, 0, NULL, 0, NULL).result == 0);
  r = call(hs, 2, NULL, 0, NULL);
  CHECK(r.result == 0 && test_le32(r.data) == 0);
  r = call(hs, 4, NULL, 0, NULL);
  CHECK(r.result == 0 && r.copy_count == 1);
  r = call(hs, 6, NULL, 0, NULL);
  CHECK(r.result == 0 && r.copy_count == 1);
  (void)call_ex(hs, 7, NULL, 0, NULL, USB_RESULT_NOT_FOUND);
}


/* Software keyboard over a domain session, the way libnx's swkbdShow
 * drives it: storages pushed as input objects, Start, the host answers
 * the pending request, then PopOutData returns {close result, UTF-16}. */
static Test_Ipc_Reply dom(uint32_t session, uint32_t object, uint32_t command, const void *payload, uint32_t size,
                          const Test_Ipc_Message *extra, uint32_t out_size) {
  Test_Ipc_Message m;
  if (extra) m = *extra;
  else memset(&m, 0, sizeof(m));
  m.framing = TEST_IPC_CMIF;
  m.command_id = command;
  m.payload = payload;
  m.payload_size = size;
  m.domain = true;
  m.domain_type = 1;
  m.object_id = object;
  CHECK(ipc_fixture_send(&g_emu, session, &m, g_reply) == 0);
  Test_Ipc_Reply reply;
  test_ipc_parse_reply(g_reply, TEST_IPC_CMIF, true, out_size, &reply);
  return reply;
}

/* nn::fs::Commit over a domain session, as Animal Crossing saves: the
 * save filesystems added to one IMultiCommitManager, then committed. */
#define FSP_OPEN_SAVE_DATA 51u
#define FSP_OPEN_MULTI_COMMIT 1200u
#define MULTI_COMMIT_ADD 1u
#define MULTI_COMMIT_COMMIT 2u
static void test_fs_multi_commit(void) {
  const uint32_t fsp = service("fsp-srv");
  Test_Ipc_Message control;
  memset(&control, 0, sizeof(control));
  control.framing = TEST_IPC_CONTROL;
  control.command_id = IPC_CONTROL_CONVERT_CURRENT_OBJECT_TO_DOMAIN;
  CHECK(ipc_fixture_send(&g_emu, fsp, &control, g_reply) == 0);
  uint8_t open_in[8u + FS_SAVE_ATTRIBUTE_BYTES];
  memset(open_in, 0, sizeof(open_in));
  open_in[0] = 1;       /* the user space */
  open_in[8] = 0x6c;    /* a program of its own, running now */
  const uint64_t program_id = g_emu.fs.program_id;
  g_emu.fs.program_id = 0x6c;
  Test_Ipc_Message add[2];
  memset(add, 0, sizeof(add));
  for (uint32_t i = 0; i < 2u; i++) {
    open_in[8u + 0x20u] = i ? 3 : 1; /* SaveDataType: account, then device */
    const Test_Ipc_Reply r = dom(fsp, 1, FSP_OPEN_SAVE_DATA, open_in, sizeof(open_in), NULL, 0);
    CHECK(r.result == 0 && r.object_count == 1);
    add[i].in_objects[0] = r.object_ids[0];
    add[i].in_object_count = 1;
  }
  g_emu.fs.program_id = program_id;
  const uint64_t before = g_emu.fs.save_commits;
  Test_Ipc_Reply r = dom(fsp, 1, FSP_OPEN_MULTI_COMMIT, NULL, 0, NULL, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  const uint32_t manager = r.object_ids[0];
  CHECK(dom(fsp, manager, MULTI_COMMIT_ADD, NULL, 0, &add[0], 0).result == 0);
  CHECK(dom(fsp, manager, MULTI_COMMIT_ADD, NULL, 0, &add[1], 0).result == 0);
  CHECK(dom(fsp, manager, MULTI_COMMIT_ADD, NULL, 0, &add[1], 0).result == 0); /* again: still one */
  CHECK(g_emu.fs.save_commits == before);
  CHECK(dom(fsp, manager, MULTI_COMMIT_COMMIT, NULL, 0, NULL, 0).result == 0);
  CHECK(g_emu.fs.save_commits == before + 2u);
  /* No object, or one that is no filesystem (the proxy itself). */
  CHECK(dom(fsp, manager, MULTI_COMMIT_ADD, NULL, 0, NULL, 0).result == IPC_RESULT_SF_INVALID_IN_OBJECT);
  add[0].in_objects[0] = 1;
  CHECK(dom(fsp, manager, MULTI_COMMIT_ADD, NULL, 0, &add[0], 0).result == IPC_RESULT_SF_INVALID_IN_OBJECT);
  /* Closed managers free their slot: more than fit at once, one by one. */
  Test_Ipc_Message close;
  memset(&close, 0, sizeof(close));
  close.framing = TEST_IPC_CMIF;
  close.domain = true;
  close.domain_type = 2;
  close.object_id = manager;
  CHECK(ipc_fixture_send(&g_emu, fsp, &close, g_reply) == 0);
  for (uint32_t i = 0; i < 2u * FS_MAX_MULTI_COMMITS; i++) {
    r = dom(fsp, 1, FSP_OPEN_MULTI_COMMIT, NULL, 0, NULL, 0);
    CHECK(r.result == 0 && r.object_count == 1);
    close.object_id = r.object_ids[0];
    CHECK(ipc_fixture_send(&g_emu, fsp, &close, g_reply) == 0);
  }
}

static uint32_t dom_storage(uint32_t session, uint32_t creator, const void *data, uint32_t size) {
  const uint64_t size64 = size;
  Test_Ipc_Reply r = dom(session, creator, 10, &size64, sizeof(size64), NULL, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  const uint32_t storage = r.object_ids[0];
  r = dom(session, storage, 0, NULL, 0, NULL, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  const uint32_t accessor = r.object_ids[0];
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0xA000), data, size));
  Test_Ipc_Message w;
  memset(&w, 0, sizeof(w));
  w.sends[0] = (Test_Ipc_Buffer){SCRATCH(0xA000), size, 0};
  w.send_count = 1;
  const uint64_t offset = 0;
  CHECK(dom(session, accessor, 10, &offset, sizeof(offset), &w, 0).result == 0);
  return storage;
}

static void test_software_keyboard(void) {
  const uint32_t oe = service("appletOE");
  Test_Ipc_Message control;
  memset(&control, 0, sizeof(control));
  control.framing = TEST_IPC_CONTROL;
  control.command_id = IPC_CONTROL_CONVERT_CURRENT_OBJECT_TO_DOMAIN;
  CHECK(ipc_fixture_send(&g_emu, oe, &control, g_reply) == 0);
  const uint64_t pid = 0;
  Test_Ipc_Message pid_msg;
  memset(&pid_msg, 0, sizeof(pid_msg));
  pid_msg.send_pid = true;
  Test_Ipc_Reply r = dom(oe, 1, 0, &pid, sizeof(pid), &pid_msg, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  const uint32_t proxy = r.object_ids[0];
  r = dom(oe, proxy, 11, NULL, 0, NULL, 0);
  const uint32_t creator = r.object_ids[0];
  const uint32_t create_in[2] = {AM_APPLET_SWKBD, 0};
  r = dom(oe, creator, 0, create_in, sizeof(create_in), NULL, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  const uint32_t applet = r.object_ids[0];
  uint8_t common[0x20];
  memset(common, 0, sizeof(common));
  static uint8_t config[0x4C8];
  memset(config, 0, sizeof(config));
  /* The texts at 0x24 (header), 0xA6 (sub) and 0x1A8 (guide), as Pokemon Scarlet's name prompt sends them. */
  /* Its control characters (U+0013 around a name) are not for the player; line breaks and other letters are. */
  const uint16_t header[] = {'N', 0x13, 'a', 'm', 0xE9, 0x13, 0x7F, 0}, sub[] = {'S', 'u', '\n', 'b', 0}, guide[] = {0x01, 'G', 'u', 'i', 'd', 'e', 0};
  memcpy(config + 0x24, header, sizeof(header));
  memcpy(config + 0xA6, sub, sizeof(sub));
  memcpy(config + 0x1A8, guide, sizeof(guide));
  const uint32_t max_length = 8;
  memcpy(config + 0x3AC, &max_length, 4);
  /* The text to edit: 7 characters at byte 0x14 of the work buffer. */
  const uint16_t initial[] = {'L', 'e', 'c', 'h', 'o', 'n', 'k', 'X'};
  const uint32_t initial_at[2] = {0x14, 7};
  memcpy(config + 0x3C0, initial_at, sizeof(initial_at));
  uint8_t work[0x40];
  memset(work, 0, sizeof(work));
  memcpy(work + initial_at[0], initial, sizeof(initial));
  const uint32_t storages[3] = {dom_storage(oe, creator, common, sizeof(common)),
                                dom_storage(oe, creator, config, sizeof(config)),
                                dom_storage(oe, creator, work, sizeof(work))};
  for (uint32_t i = 0; i < 3u; i++) {
    Test_Ipc_Message push;
    memset(&push, 0, sizeof(push));
    push.in_objects[0] = storages[i];
    push.in_object_count = 1;
    CHECK(dom(oe, applet, 100, NULL, 0, &push, 0).result == 0);
  }
  CHECK(dom(oe, applet, 10, NULL, 0, NULL, 0).result == 0);
  r = dom(oe, applet, 1, NULL, 0, NULL, 4);
  CHECK(test_le32(r.data) == 0); /* waiting for the host */
  Am_Text_Request request;
  CHECK(emulator_text_request(&g_emu, &request) && strcmp(request.header, "Nam\xC3\xA9") == 0 && request.max_length == 8);
  CHECK(strcmp(request.sub, "Su\nb") == 0 && strcmp(request.guide, "Guide") == 0);
  CHECK(strcmp(request.initial, "Lechonk") == 0);
  emulator_text_respond(&g_emu, "Voland in a browser", true);
  CHECK(!emulator_text_request(&g_emu, NULL));
  r = dom(oe, applet, 1, NULL, 0, NULL, 4);
  CHECK(test_le32(r.data) == 1);
  CHECK(dom(oe, applet, 30, NULL, 0, NULL, 0).result == 0);
  r = dom(oe, applet, 101, NULL, 0, NULL, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  r = dom(oe, r.object_ids[0], 0, NULL, 0, NULL, 0);
  const uint32_t out_accessor = r.object_ids[0];
  Test_Ipc_Message rd;
  memset(&rd, 0, sizeof(rd));
  rd.receives[0] = (Test_Ipc_Buffer){SCRATCH(0xB800), AM_SWKBD_OUTPUT_BYTES, 0};
  rd.receive_count = 1;
  const uint64_t offset = 0;
  CHECK(dom(oe, out_accessor, 11, &offset, sizeof(offset), &rd, 0).result == 0);
  uint8_t out[24];
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0xB800), out, sizeof(out)));
  uint16_t text[9];
  memcpy(text, out + 4, sizeof(text));
  CHECK(test_le32(out) == 0); /* accepted */
  CHECK(text[0] == 'V' && text[7] == 'i' && text[8] == 0); /* "Voland i": cut at max length 8 */
  /* No more output. */
  CHECK(dom(oe, applet, 101, NULL, 0, NULL, 0).result == AM_RESULT_NO_DATA_IN_CHANNEL);
}

/* appletOE as a domain: its ICommonStateGetter, ILibraryAppletCreator and
 * IApplicationFunctions. */
typedef struct Applet_Session {
  uint32_t oe, getter, creator, functions;
} Applet_Session;

static Applet_Session applet_session(void) {
  Applet_Session a;
  a.oe = service("appletOE");
  Test_Ipc_Message control;
  memset(&control, 0, sizeof(control));
  control.framing = TEST_IPC_CONTROL;
  control.command_id = IPC_CONTROL_CONVERT_CURRENT_OBJECT_TO_DOMAIN;
  CHECK(ipc_fixture_send(&g_emu, a.oe, &control, g_reply) == 0);
  const uint64_t pid = 0;
  Test_Ipc_Message pid_msg;
  memset(&pid_msg, 0, sizeof(pid_msg));
  pid_msg.send_pid = true;
  const uint32_t proxy = dom(a.oe, 1, 0, &pid, sizeof(pid), &pid_msg, 0).object_ids[0];
  a.getter = dom(a.oe, proxy, 0, NULL, 0, NULL, 0).object_ids[0];
  a.creator = dom(a.oe, proxy, 11, NULL, 0, NULL, 0).object_ids[0];
  a.functions = dom(a.oe, proxy, 20, NULL, 0, NULL, 0).object_ids[0];
  return a;
}

/* A library applet with its input storages pushed, not started. */
static uint32_t applet_open(const Applet_Session *a, uint32_t id, const void *const *in, const uint32_t *in_bytes, uint32_t in_count) {
  const uint32_t create_in[2] = {id, 0};
  const Test_Ipc_Reply r = dom(a->oe, a->creator, 0, create_in, sizeof(create_in), NULL, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  const uint32_t applet = r.object_ids[0];
  for (uint32_t i = 0; i < in_count; i++) {
    Test_Ipc_Message push;
    memset(&push, 0, sizeof(push));
    push.in_objects[0] = dom_storage(a->oe, a->creator, in[i], in_bytes[i]);
    push.in_object_count = 1;
    CHECK(dom(a->oe, applet, 100, NULL, 0, &push, 0).result == 0);
  }
  return applet;
}

static void applet_close(const Applet_Session *a, uint32_t applet) {
  Test_Ipc_Message close;
  memset(&close, 0, sizeof(close));
  close.framing = TEST_IPC_CMIF;
  close.domain = true;
  close.domain_type = 2;
  close.object_id = applet;
  CHECK(ipc_fixture_send(&g_emu, a->oe, &close, g_reply) == 0);
}

static bool applet_completed(const Applet_Session *a, uint32_t applet) {
  return test_le32(dom(a->oe, applet, 1, NULL, 0, NULL, 4).data) == 1;
}

/* PopOutData into SCRATCH(0xB800), `bytes` of it; the storage's size. */
static uint64_t applet_reply(const Applet_Session *a, uint32_t applet, uint32_t bytes) {
  Test_Ipc_Reply r = dom(a->oe, applet, 101, NULL, 0, NULL, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  const uint32_t accessor = dom(a->oe, r.object_ids[0], 0, NULL, 0, NULL, 0).object_ids[0];
  const uint64_t size = test_le64(dom(a->oe, accessor, 0, NULL, 0, NULL, 8).data);
  Test_Ipc_Message rd;
  memset(&rd, 0, sizeof(rd));
  rd.receives[0] = (Test_Ipc_Buffer){SCRATCH(0xB800), bytes, 0};
  rd.receive_count = 1;
  const uint64_t offset = 0;
  CHECK(dom(a->oe, accessor, 11, &offset, sizeof(offset), &rd, 0).result == 0);
  return size;
}

/* Two-player modes ask for exactly two controllers (Super Mario Odyssey):
 * told "one player, success" it started one anyway, then opened setup again
 * and again. With one there, setup waits for the other; B - once it was up -
 * or half a minute closes it as cancelled. */
static uint32_t open_two_player_setup(const Applet_Session *a) {
  static const uint8_t k_common[0x20], k_private[0x14];
  uint8_t arg[0x21C];
  memset(arg, 0, sizeof(arg));
  arg[0] = arg[1] = 2;
  const void *const in[] = {k_common, k_private, arg};
  const uint32_t bytes[] = {sizeof(k_common), sizeof(k_private), sizeof(arg)};
  const uint32_t applet = applet_open(a, AM_APPLET_CONTROLLER, in, bytes, 3);
  CHECK(dom(a->oe, applet, 10, NULL, 0, NULL, 0).result == 0);
  return applet;
}

/* The error window: the player is told what it says, and it closes. */
static void check_error_told(const Applet_Session *a, const void *arg, uint32_t bytes, const char *told) {
  static const uint8_t k_common[0x20];
  static char events[LOG_EVENT_LINES * LOG_RECENT_LINE_BYTES];
  const void *const in[] = {k_common, arg};
  const uint32_t sizes[] = {sizeof(k_common), bytes};
  const uint32_t applet = applet_open(a, AM_APPLET_ERROR, in, sizes, 2);
  (void)log_take_events(events, sizeof(events));
  CHECK(dom(a->oe, applet, 10, NULL, 0, NULL, 0).result == 0);
  CHECK(applet_completed(a, applet));
  (void)log_take_events(events, sizeof(events));
  const char *line = strstr(events, "TELL ");
  CHECK(line != NULL && strncmp(line, told, strlen(told)) == 0 && line[strlen(told)] == '\n');
  applet_close(a, applet);
}

static void put_u32(uint8_t *at, uint32_t value) { memcpy(at, &value, sizeof(value)); }

static void test_error_applet(void) {
  const Applet_Session a = applet_session();
  static uint8_t arg[0x1018];
  /* A title's own: {header, u32 number, u64 language, text, details}. */
  arg[0] = 2;
  put_u32(arg + 8, 1234u);
  strcpy((char *)arg + 0x14, "Could not\nconnect.");
  check_error_told(&a, arg, 0x1014, "TELL 20 The game shows error 1234: Could not connect.");
  arg[0x14] = 0;
  strcpy((char *)arg + 0x814, "Details");
  check_error_told(&a, arg, 0x1014, "TELL 20 The game shows error 1234: Details");
  /* The system's, with text: {header, u32 module, u32 description, u64 language, text, details}. */
  memset(arg, 0, sizeof(arg));
  arg[0] = 1;
  put_u32(arg + 8, 2618u);
  put_u32(arg + 12, 6u);
  strcpy((char *)arg + 0x18, "No reply");
  check_error_told(&a, arg, 0x1018, "TELL 20 The game shows error 2618-0006: No reply");
  /* A code alone, given or made from a result (2002-0001). */
  memset(arg, 0, sizeof(arg));
  put_u32(arg + 8, 2110u);
  put_u32(arg + 12, 3400u);
  check_error_told(&a, arg, 0x14, "TELL 20 The game shows error 2110-3400");
  arg[6] = 1;
  put_u32(arg + 16, 2u | 1u << 9);
  check_error_told(&a, arg, 0x14, "TELL 20 The game shows error 2002-0001");
  while (dom(a.oe, a.getter, 1, NULL, 0, NULL, 4).result == 0) {} /* drain the messages */
}

static void test_controller_applet_players(void) {
  const Applet_Session a = applet_session();
  const Am_Controllers one = {.players = 1}, one_b = {.players = 1, .cancel_held = true}, three = {.players = 3, .first_npad = 1};
  /* The second is plugged in: two players, however many there are. */
  uint32_t applet = open_two_player_setup(&a);
  am_controller_available(&g_emu.am, &g_emu.hle, &one);
  CHECK(!applet_completed(&a, applet));
  static char events[LOG_EVENT_LINES * LOG_RECENT_LINE_BYTES];
  (void)log_take_events(events, sizeof(events));
  CHECK(strstr(events, "TELL 0 The game asks for 2 controllers and there is 1") != NULL && strstr(events, "TELL 0\n") == NULL);
  am_controller_available(&g_emu.am, &g_emu.hle, &one);
  CHECK(log_take_events(events, sizeof(events)) == 0); /* once */
  am_state_loaded(&g_emu.am); /* the host took it away: told again */
  am_controller_available(&g_emu.am, &g_emu.hle, &one);
  (void)log_take_events(events, sizeof(events));
  CHECK(strncmp(events, "TELL 0 The game asks", strlen("TELL 0 The game asks")) == 0);
  am_controller_available(&g_emu.am, &g_emu.hle, &three);
  CHECK(applet_completed(&a, applet));
  (void)log_take_events(events, sizeof(events));
  CHECK(strstr(events, "TELL 0\n") != NULL); /* no longer waiting */
  CHECK(applet_reply(&a, applet, 12) == 12);
  CHECK(rd32(SCRATCH(0xB800)) == 2 && rd32(SCRATCH(0xB804)) == 1 && rd32(SCRATCH(0xB808)) == 0);
  applet_close(&a, applet);
  /* B, not the press that opened the menu. */
  applet = open_two_player_setup(&a);
  am_controller_available(&g_emu.am, &g_emu.hle, &one_b);
  CHECK(!applet_completed(&a, applet));
  am_controller_available(&g_emu.am, &g_emu.hle, &one);
  CHECK(!applet_completed(&a, applet));
  am_controller_available(&g_emu.am, &g_emu.hle, &one_b);
  CHECK(applet_completed(&a, applet));
  (void)applet_reply(&a, applet, 12);
  CHECK(rd32(SCRATCH(0xB800)) == 1 && rd32(SCRATCH(0xB808)) == 1); /* cancelled */
  applet_close(&a, applet);
  /* Closed by the title while it waits: nothing to connect any more. */
  applet = open_two_player_setup(&a);
  am_controller_available(&g_emu.am, &g_emu.hle, &one);
  (void)log_take_events(events, sizeof(events));
  applet_close(&a, applet);
  (void)log_take_events(events, sizeof(events));
  CHECK(strstr(events, "TELL 0\n") != NULL);
  /* Nobody answers. */
  applet = open_two_player_setup(&a);
  am_controller_available(&g_emu.am, &g_emu.hle, &one);
  const uint64_t ticks = g_emu.scheduler.ticks;
  g_emu.scheduler.ticks += AM_CONTROLLER_WAIT_TICKS - 1u;
  am_controller_available(&g_emu.am, &g_emu.hle, &one);
  CHECK(!applet_completed(&a, applet));
  g_emu.scheduler.ticks += 1u;
  am_controller_available(&g_emu.am, &g_emu.hle, &one);
  CHECK(applet_completed(&a, applet));
  (void)applet_reply(&a, applet, 12);
  CHECK(rd32(SCRATCH(0xB808)) == 1);
  applet_close(&a, applet);
  g_emu.scheduler.ticks = ticks;
  while (dom(a.oe, a.getter, 1, NULL, 0, NULL, 4).result == 0) {} /* drain the messages */
}

/* CreateApplicationAndRequestToStart (nn::oe::RequestToRelaunchApplication:
 * Super Smash Bros. Ultimate's change of language) ends the title and has
 * the host start it again; another title's id only ends it. */
static void test_relaunch(void) {
  const Applet_Session a = applet_session();
  CHECK(!am_relaunch_wanted(&g_emu.am) && !g_emu.scheduler.process_exited);
  const uint64_t other = 0x0100000000001000ull, self = 0;
  CHECK(dom(a.oe, a.functions, 12, &other, sizeof(other), NULL, 0).result == 0);
  CHECK(!am_relaunch_wanted(&g_emu.am) && g_emu.scheduler.process_exited);
  g_emu.scheduler.process_exited = false;
  CHECK(dom(a.oe, a.functions, 12, &self, sizeof(self), NULL, 0).result == 0);
  CHECK(am_relaunch_wanted(&g_emu.am) && g_emu.scheduler.process_exited);
  g_emu.scheduler.process_exited = false;
  g_emu.am.relaunch_wanted = false;
}

/* ExecuteProgram ends the title. The same program (by its number, or
 * "restart") starts again; another one is only named: it is another file. */
static void test_execute_program(void) {
  const Applet_Session a = applet_session();
  const uint64_t own = g_emu.hle.process->npdm.program_id & 0xFFu;
  const struct {
    uint64_t kind, value;
    bool again;
  } k_calls[] = {{AM_EXECUTE_PROGRAM_INDEX, own + 1u, false}, {1u, 0x0100000000001000ull, false},
                 {AM_EXECUTE_PROGRAM_INDEX, own, true}, {AM_EXECUTE_RESTART, 0, true}};
  for (size_t i = 0; i < sizeof(k_calls) / sizeof(k_calls[0]); i++) {
    const uint64_t in[2] = {k_calls[i].kind, k_calls[i].value};
    CHECK(dom(a.oe, a.functions, 120, in, sizeof(in), NULL, 0).result == 0);
    CHECK(g_emu.scheduler.process_exited && am_relaunch_wanted(&g_emu.am) == k_calls[i].again);
    g_emu.scheduler.process_exited = false;
    g_emu.am.relaunch_wanted = false;
  }
}

/* A save made larger reads as large as it was made, its own kind only; the
 * largest it may become is the control data's, and never less than it is. */
static void test_save_size(void) {
  enum { USER = AM_SAVE_KIND_USER, CONSOLE = 3 };
  const Applet_Session a = applet_session();
  const uint32_t said = log_gap_hits(LOG_GAP_SAVE_SIZE);
  const uint64_t max = g_emu.hle.save_size_max, journal_max = g_emu.hle.save_journal_max;
  const uint64_t mib = 1024u * 1024u, larger = AM_SAVE_DATA_SIZE + 16u * mib, journal = 8u * mib;
  const uint64_t user[3] = {USER, 1, 2}, console[3] = {CONSOLE, 0, 0};
  uint64_t extend[5] = {USER, 1, 2, larger, journal};
  uint64_t sizes[2];
  g_emu.hle.save_size_max = g_emu.hle.save_journal_max = 0; /* the title names none */
  Test_Ipc_Reply r = dom(a.oe, a.functions, 28, NULL, 0, NULL, sizeof(sizes));
  memcpy(sizes, r.data, sizeof(sizes));
  CHECK(r.result == 0 && sizes[0] == AM_SAVE_DATA_SIZE && sizes[1] == AM_SAVE_JOURNAL_SIZE);
  r = dom(a.oe, a.functions, 25, extend, sizeof(extend), NULL, sizeof(uint64_t));
  CHECK(r.result == 0 && test_le64(r.data) == 0); /* nothing more is needed */
  memcpy(sizes, dom(a.oe, a.functions, 26, user, sizeof(user), NULL, sizeof(sizes)).data, sizeof(sizes));
  CHECK(sizes[0] == larger && sizes[1] == journal);
  memcpy(sizes, dom(a.oe, a.functions, 26, console, sizeof(console), NULL, sizeof(sizes)).data, sizeof(sizes));
  CHECK(sizes[0] == AM_SAVE_DATA_SIZE && sizes[1] == AM_SAVE_JOURNAL_SIZE);
  g_emu.hle.save_size_max = larger + mib;
  g_emu.hle.save_journal_max = journal - mib;
  memcpy(sizes, dom(a.oe, a.functions, 28, NULL, 0, NULL, sizeof(sizes)).data, sizeof(sizes));
  CHECK(sizes[0] == larger + mib && sizes[1] == journal && log_gap_hits(LOG_GAP_SAVE_SIZE) == said);
  extend[3] = AM_SAVE_ROOM + mib; /* more than there is: said */
  CHECK(dom(a.oe, a.functions, 25, extend, sizeof(extend), NULL, sizeof(uint64_t)).result == 0);
  CHECK(log_gap_hits(LOG_GAP_SAVE_SIZE) == said + 1u);
  g_emu.am.save_size[USER] = g_emu.am.save_journal[USER] = 0;
  g_emu.hle.save_size_max = max;
  g_emu.hle.save_journal_max = journal_max;
}

/* Controller setup stays open until a controller is there for the title
 * to read (am_controller_available), then answers one player on No1. The
 * title is out of focus meanwhile, and told so both ways. */
static void test_controller_applet(void) {
  static const Am_Controllers k_one = {.players = 1};
  const uint32_t oe = service("appletOE");
  Test_Ipc_Message control;
  memset(&control, 0, sizeof(control));
  control.framing = TEST_IPC_CONTROL;
  control.command_id = IPC_CONTROL_CONVERT_CURRENT_OBJECT_TO_DOMAIN;
  CHECK(ipc_fixture_send(&g_emu, oe, &control, g_reply) == 0);
  const uint64_t pid = 0;
  Test_Ipc_Message pid_msg;
  memset(&pid_msg, 0, sizeof(pid_msg));
  pid_msg.send_pid = true;
  Test_Ipc_Reply r = dom(oe, 1, 0, &pid, sizeof(pid), &pid_msg, 0);
  const uint32_t proxy = r.object_ids[0];
  r = dom(oe, proxy, 11, NULL, 0, NULL, 0);
  const uint32_t creator = r.object_ids[0];
  r = dom(oe, proxy, 0, NULL, 0, NULL, 0);
  const uint32_t getter = r.object_ids[0];
  const uint32_t create_in[2] = {AM_APPLET_CONTROLLER, 0};
  r = dom(oe, creator, 0, create_in, sizeof(create_in), NULL, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  const uint32_t applet = r.object_ids[0];
  while (dom(oe, getter, 1, NULL, 0, NULL, 4).result == 0) {} /* drain the messages */
  am_controller_available(&g_emu.am, &g_emu.hle, &k_one); /* not started: nothing to answer */
  CHECK(g_emu.am.message_count == 0);
  CHECK(dom(oe, applet, 10, NULL, 0, NULL, 0).result == 0); /* Start */
  r = dom(oe, applet, 1, NULL, 0, NULL, 4);
  CHECK(test_le32(r.data) == 0); /* open: no controller yet */
  CHECK(dom(oe, applet, 101, NULL, 0, NULL, 0).result == AM_RESULT_NO_DATA_IN_CHANNEL);
  r = dom(oe, getter, 1, NULL, 0, NULL, 4);
  CHECK(r.result == 0 && test_le32(r.data) == AM_MESSAGE_FOCUS_STATE_CHANGED);
  r = dom(oe, getter, 9, NULL, 0, NULL, 4);
  CHECK(r.data[0] == AM_FOCUS_OUT_OF_FOCUS);

  am_controller_available(&g_emu.am, &g_emu.hle, &k_one);
  r = dom(oe, applet, 1, NULL, 0, NULL, 4);
  CHECK(test_le32(r.data) == 1); /* completed */
  r = dom(oe, getter, 1, NULL, 0, NULL, 4);
  CHECK(r.result == 0 && test_le32(r.data) == AM_MESSAGE_FOCUS_STATE_CHANGED);
  r = dom(oe, getter, 9, NULL, 0, NULL, 4);
  CHECK(r.data[0] == AM_FOCUS_IN_FOCUS);
  CHECK(dom(oe, applet, 30, NULL, 0, NULL, 0).result == 0); /* GetResult */
  r = dom(oe, applet, 101, NULL, 0, NULL, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  r = dom(oe, r.object_ids[0], 0, NULL, 0, NULL, 0);
  Test_Ipc_Message rd;
  memset(&rd, 0, sizeof(rd));
  rd.receives[0] = (Test_Ipc_Buffer){SCRATCH(0xB900), 12, 0};
  rd.receive_count = 1;
  const uint64_t offset = 0;
  CHECK(dom(oe, r.object_ids[0], 11, &offset, sizeof(offset), &rd, 0).result == 0);
  /* ControllerSupportResultInfo: one player, npad No1, success. */
  CHECK(rd32(SCRATCH(0xB900)) == 1 && rd32(SCRATCH(0xB904)) == 0 && rd32(SCRATCH(0xB908)) == 0);
  /* Answered once. */
  am_controller_available(&g_emu.am, &g_emu.hle, &k_one);
  CHECK(dom(oe, applet, 101, NULL, 0, NULL, 0).result == AM_RESULT_NO_DATA_IN_CHANNEL);
  CHECK(g_emu.am.message_count == 0);
}

/* MiiEdit's AppendMii ("Create a Mii") over a domain session: the applet
 * reports a created Mii at database index 0, the title is told it is in
 * front again (Mario Kart 8 Deluxe's pause menu waits for that), and the
 * Mii database then lists it (SourceFlag_Database) before the six default
 * Miis. */
static void test_mii_edit_append(void) {
  const uint32_t oe = service("appletOE");
  Test_Ipc_Message control;
  memset(&control, 0, sizeof(control));
  control.framing = TEST_IPC_CONTROL;
  control.command_id = IPC_CONTROL_CONVERT_CURRENT_OBJECT_TO_DOMAIN;
  CHECK(ipc_fixture_send(&g_emu, oe, &control, g_reply) == 0);
  const uint64_t pid = 0;
  Test_Ipc_Message pid_msg;
  memset(&pid_msg, 0, sizeof(pid_msg));
  pid_msg.send_pid = true;
  Test_Ipc_Reply r = dom(oe, 1, 0, &pid, sizeof(pid), &pid_msg, 0);
  const uint32_t proxy = r.object_ids[0];
  r = dom(oe, proxy, 11, NULL, 0, NULL, 0);
  const uint32_t creator = r.object_ids[0];
  r = dom(oe, proxy, 0, NULL, 0, NULL, 0);
  const uint32_t getter = r.object_ids[0];
  const uint32_t create_in[2] = {AM_APPLET_MII_EDIT, 0};
  r = dom(oe, creator, 0, create_in, sizeof(create_in), NULL, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  const uint32_t applet = r.object_ids[0];
  while (dom(oe, getter, 1, NULL, 0, NULL, 4).result == 0) {} /* drain the messages */
  static uint8_t input[0x100];
  memset(input, 0, sizeof(input));
  const uint32_t version = 3, append_mii = 1;
  memcpy(input, &version, 4);
  memcpy(input + 4, &append_mii, 4);
  Test_Ipc_Message push;
  memset(&push, 0, sizeof(push));
  push.in_objects[0] = dom_storage(oe, creator, input, sizeof(input));
  push.in_object_count = 1;
  CHECK(dom(oe, applet, 100, NULL, 0, &push, 0).result == 0);
  CHECK(dom(oe, applet, 10, NULL, 0, NULL, 0).result == 0); /* Start */
  r = dom(oe, applet, 1, NULL, 0, NULL, 4);
  CHECK(test_le32(r.data) == 1); /* completed */
  r = dom(oe, getter, 1, NULL, 0, NULL, 4); /* ReceiveMessage */
  CHECK(r.result == 0 && test_le32(r.data) == AM_MESSAGE_FOCUS_STATE_CHANGED);
  r = dom(oe, getter, 9, NULL, 0, NULL, 4); /* GetCurrentFocusState */
  CHECK(r.data[0] == AM_FOCUS_IN_FOCUS);
  r = dom(oe, applet, 101, NULL, 0, NULL, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  r = dom(oe, r.object_ids[0], 0, NULL, 0, NULL, 0);
  Test_Ipc_Message rd;
  memset(&rd, 0, sizeof(rd));
  rd.receives[0] = (Test_Ipc_Buffer){SCRATCH(0xB800), 0x20, 0};
  rd.receive_count = 1;
  const uint64_t offset = 0;
  CHECK(dom(oe, r.object_ids[0], 11, &offset, sizeof(offset), &rd, 0).result == 0);
  CHECK(rd32(SCRATCH(0xB800)) == 0 && rd32(SCRATCH(0xB804)) == 0); /* success, index 0 */

  const uint32_t mii = service("mii:u");
  const uint32_t database = object(mii, 0, NULL, 0);
  const uint32_t database_flag = 1, both = 3;
  r = call(database, 0, &database_flag, sizeof(database_flag), NULL);
  CHECK(test_le32(r.data) == 1); /* IsUpdated: once */
  r = call(database, 0, &database_flag, sizeof(database_flag), NULL);
  CHECK(test_le32(r.data) == 0);
  r = call(database, 2, &database_flag, sizeof(database_flag), NULL);
  CHECK(test_le32(r.data) == 1);
  r = call(database, 2, &both, sizeof(both), NULL);
  CHECK(test_le32(r.data) == 7);
  Test_Ipc_Message list;
  memset(&list, 0, sizeof(list));
  list.receives[0] = (Test_Ipc_Buffer){SCRATCH(0xC000), 7u * 0x5Cu, 0};
  list.receive_count = 1;
  r = call(database, 3, &both, sizeof(both), &list); /* Get: CharInfoElement {CharInfo, u32 source} */
  CHECK(test_le32(r.data) == 7);
  CHECK(rd32(SCRATCH(0xC000) + 0x58) == 0 && rd32(SCRATCH(0xC000) + 0x5C + 0x58) == 1); /* Database, then Default */
  uint16_t name[6];
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0xC000) + 0x10, name, sizeof(name)));
  CHECK(name[0] == 'P' && name[5] == 'r');
  /* GetIndex: the created Mii is at 0 in the user database; a default Mii
   * (or one this session never made) is NotFound - Mario Kart 8 Deluxe
   * looks up its save's player Mii at boot. */
  uint8_t char_info[0x58];
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0xC000), char_info, sizeof(char_info)));
  r = call(database, 21, char_info, sizeof(char_info), NULL);
  CHECK(r.result == 0 && test_le32(r.data) == 0);
  /* A later session, as Mario Kart 8 Deluxe boots with a save: the database
   * forgot the Mii; UpdateLatest(saved CharInfo, Database) gives it back in
   * full (an empty reply crashed the game), and GetIndex then finds it. */
  g_emu.social.user_mii_count = 0;
  uint8_t update_in[0x5C];
  memcpy(update_in, char_info, sizeof(char_info));
  memcpy(update_in + 0x58, &database_flag, sizeof(database_flag));
  r = call(database, 5, update_in, sizeof(update_in), NULL);
  CHECK(r.result == 0 && memcmp(r.data, char_info, sizeof(char_info)) == 0);
  uint8_t latest[0x58];
  memcpy(latest, r.data, sizeof(latest));
  CHECK(test_le32(call(database, 2, &database_flag, sizeof(database_flag), NULL).data) == 1);
  r = call(database, 21, latest, sizeof(latest), NULL);
  CHECK(r.result == 0 && test_le32(r.data) == 0);
  /* A default Mii: found with the Default flag, never in the user database. */
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0xC000) + 0x5C, update_in, sizeof(char_info)));
  memcpy(update_in + 0x58, &both, sizeof(both));
  CHECK(call(database, 5, update_in, sizeof(update_in), NULL).result == 0);
  memcpy(update_in + 0x58, &database_flag, sizeof(database_flag));
  (void)call_ex(database, 5, update_in, sizeof(update_in), NULL, (4u << 9) | 126u);
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0xC000) + 0x5C, char_info, sizeof(char_info)));
  (void)call_ex(database, 21, char_info, sizeof(char_info), NULL, (4u << 9) | 126u); /* nn::mii NotFound */
}

/* CreateMovieMaker and what its SDK does at once with it: every step must
 * succeed (it stops the title otherwise), frames drawn for the movie are
 * taken and never shown, and the check before a recording refuses. */
static void test_movie_maker(void) {
  const Applet_Session a = applet_session();
  const uint64_t work_bytes = 0x600000;
  Test_Ipc_Reply r = dom(a.oe, a.functions, 1000, &work_bytes, sizeof(work_bytes), NULL, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  const uint32_t maker = r.object_ids[0];
  r = dom(a.oe, maker, 0, NULL, 0, NULL, 0);
  CHECK(r.result == 0 && r.object_count == 1);
  const uint32_t recorder = r.object_ids[0];
  const uint64_t layer = test_le64(dom(a.oe, maker, 1, NULL, 0, NULL, 8).data);
  CHECK(dom(a.oe, recorder, 2, NULL, 0, NULL, 0).object_count == 1);
  r = dom(a.oe, recorder, 10, &layer, sizeof(layer), NULL, 4);
  const int32_t binder = (int32_t)test_le32(r.data);
  CHECK(r.result == 0 && binder >= 1);
  CHECK(dom(a.oe, recorder, 50, &layer, sizeof(layer), NULL, 0).copy_count == 1);
  CHECK(dom(a.oe, recorder, 52, &layer, sizeof(layer), NULL, 0).copy_count == 1);

  /* The surface: 1280x720 whatever the display is; one buffer goes round. */
  const uint32_t policy = 0;
  const uint32_t relay = object(object(service("vi:u"), 0, &policy, sizeof(policy)), 100, NULL, 0);
  uint32_t n = 0;
  Parcel p;
  memset(&p, 0, sizeof(p));
  p_token(&p);
  p_i32(&p, 0);
  p_i32(&p, 2);
  p_i32(&p, 0);
  const bool docked = g_emu.hle.docked;
  g_emu.hle.docked = true;
  const uint8_t *out = transact(relay, binder, 10 /* CONNECT */, &p, &n);
  g_emu.hle.docked = docked;
  CHECK(status_of(out, n) == 0 && test_le32(out) == GRC_LAYER_WIDTH && test_le32(out + 4) == GRC_LAYER_HEIGHT);
  uint8_t gbfr[0x28 + 0x144];
  memset(gbfr, 0, sizeof(gbfr));
  const uint32_t head[10] = {0x47424652u, GRC_LAYER_WIDTH, GRC_LAYER_HEIGHT, GRC_LAYER_WIDTH, 1, 0xB00, 42, 0, 0, 0x144 / 4};
  memcpy(gbfr, head, sizeof(head));
  memset(&p, 0, sizeof(p));
  p_token(&p);
  p_i32(&p, 0);
  p_i32(&p, 1);
  p_i32(&p, (int32_t)sizeof(gbfr));
  p_i32(&p, 0);
  p_bytes(&p, gbfr, sizeof(gbfr));
  CHECK(transact_status(relay, binder, 14 /* SET_PREALLOCATED */, &p) == 0);
  const uint64_t shown = g_emu.vi.frames_presented, queued = g_emu.vi.frames_queued;
  for (uint32_t frame = 0; frame < 3u; frame++) {
    memset(&p, 0, sizeof(p));
    p_token(&p);
    const int32_t dq[5] = {1, 0, 0, 0, 0xB00};
    for (int i = 0; i < 5; i++) p_i32(&p, dq[i]);
    Parcel again = p;
    out = transact(relay, binder, 3 /* DEQUEUE */, &p, &n);
    CHECK(status_of(out, n) == 0 && test_le32(out) == 0);
    memset(&p, 0, sizeof(p));
    p_token(&p);
    p_i32(&p, 0);
    uint8_t input[0x54];
    memset(input, 0, sizeof(input));
    p_i32(&p, (int32_t)sizeof(input));
    p_i32(&p, 0);
    p_bytes(&p, input, sizeof(input));
    CHECK(transact_status(relay, binder, 7 /* QUEUE */, &p) == 0);
    CHECK(transact_status(relay, binder, 3, &again) == -11); /* not back before the vsync */
    vi_update(&g_emu.vi, &g_emu.hle, g_emu.vi.next_vsync_ticks);
  }
  CHECK(g_emu.vi.frames_presented == shown && g_emu.vi.frames_queued == queued);

  /* No recording: refused before it starts, and if it is started anyway. */
  const uint64_t check[3] = {1, 0x1000000, 0};
  (void)call_ex(service("caps:u"), 130, check, sizeof(check), NULL, GRC_RESULT_NO_ROOM);
  uint8_t start[0x88];
  memset(start, 0, sizeof(start));
  memcpy(start, &layer, sizeof(layer));
  CHECK(dom(a.oe, recorder, 24, start, sizeof(start), NULL, 0).result == GRC_RESULT_NO_ROOM);
  CHECK(dom(a.oe, recorder, 21, &layer, sizeof(layer), NULL, 0).result == 0);

  /* Closed and opened again: the same place, empty. */
  CHECK(dom(a.oe, recorder, 11, &layer, sizeof(layer), NULL, 0).result == 0);
  CHECK(!g_emu.vi.layers[binder - 1].used);
  for (uint32_t i = 0; i < 2u * VI_MAX_LAYERS; i++) {
    CHECK((int32_t)test_le32(dom(a.oe, recorder, 10, &layer, sizeof(layer), NULL, 4).data) == binder);
    CHECK(!g_emu.vi.layers[binder - 1].slots[0].preallocated);
  }
  CHECK(dom(a.oe, recorder, 11, &layer, sizeof(layer), NULL, 0).result == 0);
}

/* BuildRandom: another Mii each time, of the gender asked for. */
static void test_mii_random(void) {
  const uint32_t database = object(service("mii:u"), 0, NULL, 0);
  uint8_t first[0x58];
  bool varied = false;
  for (uint32_t i = 0; i < 8u; i++) {
    const uint32_t gender = i % 3u, desc[3] = {3, gender, 3};
    const Test_Ipc_Reply r = call(database, 6, desc, sizeof(desc), NULL);
    CHECK((r.data[6] & 0xF0u) == 0x40u && (r.data[8] & 0xC0u) == 0x80u);
    CHECK(gender == 2u ? r.data[0x28] < 2u : r.data[0x28] == gender);
    CHECK(r.data[0x27] < 12u && r.data[0x29] < 128u && r.data[0x2A] < 128u && r.data[0x2D] < 12u && r.data[0x31] < 132u && r.data[0x34] < 60u);
    if (i == 0) memcpy(first, r.data, sizeof(first));
    else CHECK(memcmp(r.data, first, 16) != 0); /* its own create id */
    varied |= r.data[0x31] != first[0x31];
  }
  CHECK(varied);
}

/* Cache storages: listed once committed or opened (fsp-srv 62), deleted by
 * index (33) with what the host keeps of them. Another title's save is
 * there only if that title saved; temporary storage goes with its title. */
#define FS_TEST_CACHE_TYPE 5u
static uint32_t open_save(uint32_t fsp, uint32_t command, uint8_t space, uint8_t type, uint64_t program_id, uint16_t index, uint32_t expect) {
  uint8_t in[8 + FS_SAVE_ATTRIBUTE_BYTES];
  memset(in, 0, sizeof(in));
  in[0] = space;
  memcpy(in + 8, &program_id, sizeof(program_id));
  in[8 + 0x20] = type;
  memcpy(in + 8 + 0x22, &index, sizeof(index));
  const Test_Ipc_Reply r = call_ex(fsp, command, in, sizeof(in), NULL, expect);
  return expect ? 0u : r.move_handles[0];
}

static uint32_t list_caches(uint32_t fsp, uint16_t indices[4]) {
  const uint32_t reader = object(fsp, 62, NULL, 0);
  Test_Ipc_Message out;
  memset(&out, 0, sizeof(out));
  out.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x9000), 0x60, 0};
  out.receive_count = 1;
  uint32_t n = 0;
  while (test_le64(call(reader, 0, NULL, 0, &out).data) == 1) { /* as the SDK: until it answers 0 */
    CHECK(n < 4u && (rd32(SCRATCH(0x9008)) & 0xFFFFu) == (1u | FS_TEST_CACHE_TYPE << 8) && rd64(SCRATCH(0x9028)) == g_emu.fs.program_id);
    indices[n++] = (uint16_t)rd32(SCRATCH(0x9038));
  }
  CPU_Register_File *regs = g_emu.cpu_backend->get_register_file(g_emu.cpu_state);
  regs->x[0] = reader;
  hle_on_svc(g_emu.cpu_state, 0x16, &g_emu.hle); /* svcCloseHandle: the reader's slot is free again */
  CHECK(regs->x[0] == 0);
  return n;
}

/* The archive of the running title's save of `type` and `index` as the
 * manifest lists it ("hash size path"), and the name it is stored under. */
static int64_t committed_archive(const char *manifest, uint8_t type, uint16_t index, char *name, size_t name_size, uint8_t *out, uint64_t max) {
  char key[2u * FS_SAVE_ATTRIBUTE_BYTES + 1u];
  for (uint32_t b = 0; b < FS_SAVE_ATTRIBUTE_BYTES; b++) {
    const uint8_t v = b < 8u ? (uint8_t)(g_emu.fs.program_id >> (8u * b)) : b == 0x20u ? type : b == 0x22u ? (uint8_t)index : 0u;
    snprintf(key + 2u * b, 3, "%02x", v);
  }
  const char *at = strstr(manifest, key);
  if (!at) return -1;
  const char *base = at, *end = strchr(at, '\n');
  while (base > manifest && base[-1] != '/') base--;
  const char *path = base;
  while (path > manifest && path[-1] != ' ' && path[-1] != '\n') path--;
  const size_t length = end ? (size_t)(end - path) : strlen(path);
  char whole[512];
  snprintf(whole, sizeof(whole), "%.*s", (int)length, path);
  snprintf(name, name_size, "%s", whole + (base - path));
  return emulator_sd_card_read_file(&g_emu, whole, out, max);
}

static void test_cache_storages(void) {
  const uint32_t fsp = service("fsp-srv");
  uint16_t index[4];
  const uint64_t program_id = g_emu.fs.program_id;
  g_emu.fs.program_id = 0x0100AAAA00000000ull;
  CHECK(list_caches(fsp, index) == 0);
  const uint32_t first = open_save(fsp, 51, 1, FS_TEST_CACHE_TYPE, 0, 0, 0);
  (void)open_save(fsp, 51, 1, FS_TEST_CACHE_TYPE, 0, 3, 0);
  CHECK(list_caches(fsp, index) == 2 && index[0] == 0 && index[1] == 3);
  /* One with a file in it, committed: deleting it takes the archive too. */
  Test_Ipc_Message path = with_x(SCRATCH(0x9100), 0x301);
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x9100), "/kept", 6));
  const uint64_t create[2] = {0, 16};
  CHECK(call(first, 0, create, sizeof(create), &path).result == 0);
  CHECK(call(first, 10, NULL, 0, NULL).result == 0);
  static char manifest[0x4000];
  uint64_t n = emulator_save_committed_manifest(&g_emu, manifest, sizeof(manifest));
  static uint8_t archive[0x1000];
  char stored[256];
  const int64_t bytes = committed_archive(manifest, FS_TEST_CACHE_TYPE, 0, stored, sizeof(stored), archive, sizeof(archive));
  CHECK(bytes > 0);
  const uint64_t commits = emulator_save_commits(&g_emu);
  const uint16_t zero = 0, three = 3;
  CHECK(call(fsp, 33, &zero, sizeof(zero), NULL).result == 0);
  CHECK(emulator_save_commits(&g_emu) == commits + 1u && emulator_save_committed_manifest(&g_emu, manifest, sizeof(manifest)) < n);
  CHECK(list_caches(fsp, index) == 1 && index[0] == 3);
  (void)call_ex(fsp, 33, &zero, sizeof(zero), NULL, FS_RESULT_TARGET_NOT_FOUND);
  /* A commit through the handle still open keeps nothing. */
  n = emulator_save_committed_manifest(&g_emu, manifest, sizeof(manifest));
  CHECK(call(first, 10, NULL, 0, NULL).result == 0);
  CHECK(emulator_save_committed_manifest(&g_emu, manifest, sizeof(manifest)) == n);
  /* Made again: empty. */
  const uint32_t again = open_save(fsp, 51, 1, FS_TEST_CACHE_TYPE, 0, 0, 0);
  (void)call_ex(again, 7, NULL, 0, &path, FS_RESULT_PATH_NOT_FOUND);
  CHECK(list_caches(fsp, index) == 2);
  /* What was written is read back under its own name, and under no other. */
  CHECK(!error_is_ok(emulator_save_restore_archive(&g_emu, "backup", archive, (uint64_t)bytes)));
  (void)call_ex(again, 7, NULL, 0, &path, FS_RESULT_PATH_NOT_FOUND);
  CHECK_OK(emulator_save_restore_archive(&g_emu, stored, archive, (uint64_t)bytes));
  const uint32_t restored = open_save(fsp, 51, 1, FS_TEST_CACHE_TYPE, 0, 0, 0);
  CHECK(call(restored, 7, NULL, 0, &path).result == 0);
  CHECK(call(fsp, 33, &zero, sizeof(zero), NULL).result == 0 && call(fsp, 33, &three, sizeof(three), NULL).result == 0);
  /* Another title's account save: absent, for both kinds of open, until it
   * is there; its own is created. */
  const uint64_t other = 0x0100BBBB00000000ull;
  (void)open_save(fsp, 51, 1, 1, other, 0, FS_RESULT_TARGET_NOT_FOUND);
  (void)open_save(fsp, 53, 1, 1, other, 0, FS_RESULT_TARGET_NOT_FOUND);
  (void)open_save(fsp, 51, 1, 1, g_emu.fs.program_id, 0, 0);
  g_emu.fs.program_id = other;
  (void)open_save(fsp, 51, 1, 1, 0, 0, 0);
  g_emu.fs.program_id = 0x0100AAAA00000000ull;
  (void)open_save(fsp, 53, 1, 1, other, 0, 0);
  /* Temporary storage: never archived, gone with the title. */
  const uint32_t temporary = open_save(fsp, 51, 3, 4, 0, 0, 0);
  CHECK(call(temporary, 0, create, sizeof(create), &path).result == 0);
  n = emulator_save_committed_manifest(&g_emu, manifest, sizeof(manifest));
  CHECK(call(temporary, 10, NULL, 0, NULL).result == 0);
  CHECK(emulator_save_committed_manifest(&g_emu, manifest, sizeof(manifest)) == n);
  uint8_t key[FS_SAVE_ATTRIBUTE_BYTES];
  memset(key, 0, sizeof(key));
  memcpy(key, &g_emu.fs.program_id, sizeof(g_emu.fs.program_id));
  key[0x20] = 4;
  uint32_t root = 0;
  CHECK(fs_save_root(&g_emu.fs, 3, key, false, &root) == 0);
  fs_reset_process(&g_emu.fs, g_emu.fs.romfs, program_id);
  CHECK(fs_save_root(&g_emu.fs, 3, key, false, &root) == FS_RESULT_TARGET_NOT_FOUND);
  /* Saves emptied by the host (deleted by the player) are gone at the next
   * start; the one with a file in it is still listed. */
  g_emu.fs.program_id = 0x0100AAAA00000000ull;
  const uint32_t full = open_save(fsp, 51, 1, FS_TEST_CACHE_TYPE, 0, 1, 0);
  CHECK(call(full, 0, create, sizeof(create), &path).result == 0);
  (void)open_save(fsp, 51, 1, FS_TEST_CACHE_TYPE, 0, 2, 0);
  CHECK(list_caches(fsp, index) == 2);
  fs_reset_process(&g_emu.fs, g_emu.fs.romfs, 0x0100AAAA00000000ull);
  CHECK(list_caches(fsp, index) == 1 && index[0] == 1);
  (void)open_save(fsp, 51, 1, 1, other, 0, FS_RESULT_TARGET_NOT_FOUND);
  g_emu.fs.program_id = program_id;
}

/* Web, offline web and shop pages (News, manuals, the game's page in the
 * shop): closed at once with the reply their SDK reads - a game that gets
 * none, or one of another size, stops (Super Smash Bros. Ultimate's News,
 * help and shop did). The web applet since version 8.0.0 replies in typed
 * entries, with the input's shim kind; all others in a fixed struct. */
static uint64_t web_page_reply(const Applet_Session *a, uint32_t id, uint32_t version) {
  uint32_t common[8] = {1, 0x20, version};
  static uint8_t web[0x2000];
  memset(web, 0, sizeof(web));
  const uint32_t shim_web = 7;
  memcpy(web + 4, &shim_web, sizeof(shim_web));
  const void *const in[] = {common, web};
  const uint32_t bytes[] = {sizeof(common), sizeof(web)};
  const uint32_t applet = applet_open(a, id, in, bytes, 2);
  CHECK(dom(a->oe, applet, 10, NULL, 0, NULL, 0).result == 0);
  CHECK(applet_completed(a, applet));
  CHECK(dom(a->oe, applet, 30, NULL, 0, NULL, 0).result == 0);
  const uint64_t size = applet_reply(a, applet, 0x30);
  applet_close(a, applet);
  return size;
}

static void test_web_applet_closes(void) {
  const Applet_Session a = applet_session();
  CHECK(web_page_reply(&a, AM_APPLET_WEB, 0x80000u) == 0x2000u);
  CHECK(rd32(SCRATCH(0xB800)) == 2 && rd32(SCRATCH(0xB804)) == 7);                 /* two entries */
  CHECK(rd32(SCRATCH(0xB808)) == (1u | 4u << 16) && rd32(SCRATCH(0xB810)) == 0); /* exit reason: exit button */
  CHECK(rd32(SCRATCH(0xB814)) == (3u | 8u << 16));                               /* last URL size */
  const struct { uint32_t id, version; } k_fixed[] = {
      {AM_APPLET_WEB, 0x50000u}, {AM_APPLET_OFFLINE_WEB, 0x80000u}, {AM_APPLET_SHOP, 0x80000u}};
  for (uint32_t i = 0; i < sizeof(k_fixed) / sizeof(k_fixed[0]); i++) {
    CHECK(web_page_reply(&a, k_fixed[i].id, k_fixed[i].version) == 0x1010u);
    CHECK(rd32(SCRATCH(0xB800)) == 0 && rd32(SCRATCH(0xB808)) == 0); /* exit button, no URL */
  }
  while (dom(a.oe, a.getter, 1, NULL, 0, NULL, 4).result == 0) {} /* drain the messages */
}

/* unmixed: the voice names a mix the renderer does not have (a splitter's);
 * it is not heard but still plays, and reports its buffer consumed. */
/* filtered: voice biquad 0 halves the signal (b0 0.5) and biquad 1 adds
 * half its last output (a1 +0.5: the game sends the feedback terms
 * already negated, and they are added), two filters in series (§14). */
enum { AUDREN_PLAIN, AUDREN_UNMIXED, AUDREN_FILTERED, AUDREN_SPLIT, AUDREN_AUX, AUDREN_DELAY, AUDREN_BIQUAD_FX, AUDREN_LIMITER, AUDREN_I3DL2_EARLY, AUDREN_I3DL2_LATE, AUDREN_RAMP, AUDREN_REVERB_EARLY, AUDREN_REVERB_LATE, AUDREN_MIXER };

/* ramp: after one frame at voice volume 1 and right-channel mix 0.5, an
 * update sets 0.5 and 0.25 - the second frame ramps from the old volumes
 * to the new across its 240 samples; the first starts at its volumes (no
 * fade-in). */

/* i3dl2_early: an I3DL2 reverb with only its reflections on (late and dry
 * at -100 dB / 0, input low-pass open, delays 0): each channel is the sum
 * of its routed taps, gain x the mono sum that many samples back - taps
 * at 20 ms x the tap table. i3dl2_late: the late network on, dry 1 - the
 * output stays finite and bounded and is not the dry signal. */

/* mixer: a buffer mixer on the final mix - entry 0 adds buffer 0 x 0.5
 * into buffer 1, entry 1 (volume 0) would zero-add buffer 1 into 0, entry
 * 2 is past the count: the right channel hears 0.5 + 0.5 of the left's
 * voice, the left is untouched. */

/* reverb_early: a plain reverb with only its reflections on (early mode
 * 0, early gain 1, pre-delay 0, late gain 0, wet 1, dry 0): each channel
 * is the sum of its routed taps, the table gain x the mono sum that many
 * samples back (stereo halves taps 4 and 5). reverb_late: the late network
 * on, dry 1 - finite, bounded, not the dry signal. */

/* biquad_fx: a biquad filter effect on the final mix (Q14, b0 0.5, a1
 * +0.5 - added). limiter: a light limiter with instant attack and release
 * at 1000 / 32768 and a 50-sample lookahead - each output is the input of
 * 50 samples ago at the gain for now, threshold / |now|. */

/* delay: a 2-channel delay on the final mix, 1 ms at a stated 50 kHz (50
 * samples, which does not divide a 240-sample frame), wet only - the
 * device hears the voice 50 samples late, across the frame edge too (the
 * line lives in the effect's work buffer). */

/* aux: one Aux effect on the final mix over both buffers. The device hears
 * the game's return ring (pre-filled 0.5 / 0.25), the send ring gets the
 * dry samples at 16-bit scale, and both DSP offsets move two frames on. */
static void test_audren(int mode) {
  const bool unmixed = mode == AUDREN_UNMIXED, filtered = mode == AUDREN_FILTERED, split = mode == AUDREN_SPLIT;
  const bool aux = mode == AUDREN_AUX, delay = mode == AUDREN_DELAY;
  const bool biquad_fx = mode == AUDREN_BIQUAD_FX, limiter = mode == AUDREN_LIMITER;
  const bool i3dl2_early = mode == AUDREN_I3DL2_EARLY, i3dl2_late = mode == AUDREN_I3DL2_LATE;
  const bool reverb_early = mode == AUDREN_REVERB_EARLY, reverb_late = mode == AUDREN_REVERB_LATE;
  const bool mixer = mode == AUDREN_MIXER;
  const bool effect = aux || delay || biquad_fx || limiter || i3dl2_early || i3dl2_late || reverb_early || reverb_late || mixer;
  const bool ramp = mode == AUDREN_RAMP;
  const uint32_t manager = service("audren:u");
  /* AudioRendererParameter {48000, 240, mix buffers 2, submixes 0, voices 2,
   * sinks 1, effects 0, ..., revision @0x30} + pad + work size + aruid. */
  uint8_t param[0x48];
  memset(param, 0, sizeof(param));
  put32(param + 0x00, 48000);
  put32(param + 0x04, 240);
  put32(param + 0x08, 2);
  put32(param + 0x10, 2);
  put32(param + 0x14, 1);
  put32(param + 0x18, effect ? 1u : 0u);
  put32(param + 0x30, 0x34564552u); /* REV4 */
  Test_Ipc_Reply r = call(manager, 1, param, 0x34, NULL);
  CHECK(test_le64(r.data) >= 0x10000u && (test_le64(r.data) & 0xFFFu) == 0);
  const uint32_t renderer = object(manager, 0, param, sizeof(param));
  r = call(renderer, 0, NULL, 0, NULL);
  CHECK(test_le32(r.data) == 48000);
  r = call(renderer, 1, NULL, 0, NULL);
  CHECK(test_le32(r.data) == 240);

  /* split: the voice has no mix of its own and goes through splitter 0's
   * one destination (id 1: final mix, volumes 0.25 / 0.5) - the section's layout
   * as Tears of the Kingdom sends it: 0x20 header, info 0x1C + 4 per id,
   * destinations 0x70. */
  enum { MEMPOOLS = 8, VOICES = 2, FRAMES = 480, SPLIT_BYTES = 0x20 + 0x20 + 0x70, EFFECT_BYTES = 0xC0, RING = 1440 };
  static uint8_t in[0x40 + 0x10 + MEMPOOLS * 0x20 + VOICES * 0x70 + VOICES * 0x170 + EFFECT_BYTES + SPLIT_BYTES + 0x930 + 0x140 + 0x10];
  const uint32_t used = (uint32_t)sizeof(in) - (split ? 0u : (uint32_t)SPLIT_BYTES) - (effect ? 0u : (uint32_t)EFFECT_BYTES);
  memset(in, 0, sizeof(in));
  put32(in + 0x00, 0x34564552u);
  put32(in + 0x04, 0x10);
  put32(in + 0x08, MEMPOOLS * 0x20);
  put32(in + 0x0C, VOICES * 0x170);
  put32(in + 0x10, VOICES * 0x70);
  put32(in + 0x14, effect ? EFFECT_BYTES : 0u);
  put32(in + 0x18, 0x930);
  put32(in + 0x1C, 0x140);
  put32(in + 0x20, 0x10);
  put32(in + 0x24, split ? SPLIT_BYTES : 0u);
  put32(in + 0x3C, used);
  uint8_t *p = in + 0x40 + 0x10;
  put32(p + 0x10, 4); /* mempool 0: RequestAttach */
  p += MEMPOOLS * 0x20;
  uint8_t *channels = p;
  put32(channels, 0);
  putf(channels + 4, 1.0f);
  putf(channels + 8, 0.5f);
  channels[0x64] = 1;
  put32(channels + 0x70, 1);
  p += VOICES * 0x70;
  uint8_t *voice = p;
  put32(voice + 0x00, 0);
  voice[0x08] = 1; /* new */
  voice[0x09] = 1; /* used */
  voice[0x0A] = 0; /* started */
  voice[0x0B] = 2; /* PCM16 */
  put32(voice + 0x0C, 48000);
  put32(voice + 0x18, 1);
  putf(voice + 0x1C, 1.0f);
  putf(voice + 0x20, 1.0f);
  put32(voice + 0x3C, 1);   /* one wave buffer at head 0 */
  put32(voice + 0x58, split ? 0x7FFFFFFFu : unmixed ? 9u : 0u); /* final mix, none, or a splitter's */
  put32(voice + 0x5C, split ? 0u : 0xFFFFFFFFu);
  put64(voice + 0x60, SCRATCH(0x20000));
  put64(voice + 0x68, FRAMES * 2u);
  put32(voice + 0x70, 0);
  put32(voice + 0x74, FRAMES);
  put32(voice + 0x140, 0);  /* channel resource 0 */
  if (filtered) {
    voice[0x24] = 1;
    put16(voice + 0x26, 8192);              /* b0 0.5 (Q14) */
    voice[0x24 + 0x0C] = 1;
    put16(voice + 0x24 + 0x0C + 2, 16384);  /* b0 1.0 */
    put16(voice + 0x24 + 0x0C + 8, 8192);   /* a1 +0.5 */
  }
  /* voice 1: unused and all zero - its id reads 0, as in Hollow Knight's
   * movie renderer, and must not stop voice 0 */
  p += VOICES * 0x170;
  if (aux) {
    p[0x00] = 2;  /* Aux */
    p[0x01] = 1;  /* new */
    p[0x02] = 1;  /* enabled */
    put32(p + 0x04, 0);  /* final mix */
    put32(p + 0x18, 0);  /* process order */
    uint8_t *q = p + 0x20;
    q[0x00] = 0;
    q[0x01] = 1;  /* inputs: buffers 0, 1 */
    q[0x18] = 0;
    q[0x19] = 1;  /* outputs: the same */
    put32(q + 0x30, 2);
    put32(q + 0x38, RING);
    put64(q + 0x40, SCRATCH(0x22000));
    put64(q + 0x50, SCRATCH(0x24000));
    static int32_t ret_ring[RING];
    for (int i = 0; i < RING; i++) ret_ring[i] = (i / 240) % 2 ? 8192 : 16384; /* ch0 blocks 0.5, ch1 0.25 */
    static const uint8_t zero_infos[0x80];
    CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x22000), zero_infos, sizeof(zero_infos)));
    CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x24000), zero_infos, sizeof(zero_infos)));
    CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x24000) + 0x80, ret_ring, sizeof(ret_ring)));
    p += EFFECT_BYTES;
  }
  if (biquad_fx) {
    p[0x00] = 6;  /* biquad filter */
    p[0x01] = 1;
    p[0x02] = 1;
    uint8_t *q = p + 0x20;
    q[0x00] = 0;
    q[0x01] = 1;
    q[0x06] = 0;
    q[0x07] = 1;
    put16(q + 0x0C, 8192);  /* b0 0.5 */
    put16(q + 0x12, 8192);  /* a1 +0.5 */
    q[0x16] = 2;            /* channels */
    q[0x17] = 0;            /* parameters initialized */
    p += EFFECT_BYTES;
  }
  if (i3dl2_early || i3dl2_late) {
    p[0x00] = 5;  /* I3DL2 reverb */
    p[0x01] = 1;
    p[0x02] = 1;
    put64(p + 0x08, SCRATCH(0x28000));
    put64(p + 0x10, 0x1000);
    uint8_t *q = p + 0x20;
    q[0x00] = 0;
    q[0x01] = 1;
    q[0x06] = 0;
    q[0x07] = 1;
    put16(q + 0x0C, 2);
    put16(q + 0x0E, 2);
    put32(q + 0x14, 48000);
    putf(q + 0x18, 0.0f);                          /* room HF gain: open */
    putf(q + 0x1C, 5000.0f);                       /* HF reference */
    putf(q + 0x20, 1.5f);                          /* decay time */
    putf(q + 0x24, 0.5f);                          /* HF decay ratio */
    putf(q + 0x28, 0.0f);                          /* room gain */
    putf(q + 0x2C, i3dl2_early ? 0.0f : -10000.0f); /* reflections */
    putf(q + 0x30, i3dl2_early ? -10000.0f : 0.0f); /* reverb */
    putf(q + 0x34, 100.0f);                        /* diffusion */
    putf(q + 0x38, 0.0f);                          /* reflection delay */
    putf(q + 0x3C, 0.0f);                          /* reverb delay */
    putf(q + 0x40, 100.0f);                        /* density */
    putf(q + 0x44, i3dl2_early ? 0.0f : 1.0f);     /* dry */
    q[0x48] = 0;                                   /* initialized */
    p += EFFECT_BYTES;
  }
  if (mixer) {
    p[0x00] = 1;  /* buffer mixer */
    p[0x01] = 1;
    p[0x02] = 1;
    uint8_t *q = p + 0x20;
    q[0x00] = 0;               /* entry 0: buffer 0 -> 1 */
    q[0x18] = 1;
    putf(q + 0x30, 0.5f);
    q[0x01] = 1;               /* entry 1: buffer 1 -> 0, volume 0 (skipped) */
    q[0x19] = 0;
    putf(q + 0x34, 0.0f);
    q[0x02] = 0;               /* entry 2: past the count */
    q[0x1A] = 1;
    putf(q + 0x38, 4.0f);
    put32(q + 0x90, 2);
    p += EFFECT_BYTES;
  }
  if (reverb_early || reverb_late) {
    p[0x00] = 4;  /* reverb */
    p[0x01] = 1;
    p[0x02] = 1;
    put64(p + 0x08, SCRATCH(0x28000));
    put64(p + 0x10, 0x1000);
    uint8_t *q = p + 0x20;
    q[0x00] = 0;
    q[0x01] = 1;
    q[0x06] = 0;
    q[0x07] = 1;
    put16(q + 0x0C, 2);
    put16(q + 0x0E, 2);
    put32(q + 0x10, 48u << 14);                     /* 48 kHz, Q14 */
    put32(q + 0x14, 0);                             /* early mode */
    put32(q + 0x18, 1u << 14);                      /* early gain 1 */
    put32(q + 0x1C, 0);                             /* pre-delay */
    put32(q + 0x20, 1);                             /* late mode */
    put32(q + 0x24, reverb_early ? 0u : 1u << 14);  /* late gain */
    put32(q + 0x28, 3u << 13);                      /* decay 1.5 s */
    put32(q + 0x2C, 1u << 13);                      /* HF decay ratio 0.5 */
    put32(q + 0x30, 1u << 13);                      /* colouration 0.5 */
    put32(q + 0x34, reverb_early ? 1u << 12 : 1u << 14); /* base gain (0.25: early stays under full scale) */
    put32(q + 0x38, 1u << 14);                      /* wet */
    put32(q + 0x3C, reverb_early ? 0u : 1u << 14);  /* dry */
    q[0x40] = 0;                                    /* initialized */
    p += EFFECT_BYTES;
  }
  if (limiter) {
    p[0x00] = 7;  /* light limiter */
    p[0x01] = 1;
    p[0x02] = 1;
    put64(p + 0x08, SCRATCH(0x28000));
    put64(p + 0x10, 0x1000);
    uint8_t *q = p + 0x20;
    q[0x00] = 0;
    q[0x01] = 1;
    q[0x06] = 0;
    q[0x07] = 1;
    put16(q + 0x0C, 2);
    put16(q + 0x0E, 2);
    putf(q + 0x24, 1.0f);                 /* attack */
    putf(q + 0x28, 1.0f);                 /* release */
    putf(q + 0x2C, 1000.0f / 32768.0f);   /* threshold */
    putf(q + 0x30, 1.0f);                 /* in gain */
    putf(q + 0x34, 1.0f);                 /* out gain */
    put32(q + 0x38, 50);                  /* lookahead */
    put32(q + 0x3C, 100);
    static uint8_t junk[0x1000];
    memset(junk, 0x5A, sizeof(junk));
    CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x28000), junk, sizeof(junk)));
    p += EFFECT_BYTES;
  }
  if (delay) {
    p[0x00] = 3;  /* delay */
    p[0x01] = 1;  /* new */
    p[0x02] = 1;  /* enabled */
    put32(p + 0x04, 0);  /* final mix */
    put64(p + 0x08, SCRATCH(0x28000));  /* work buffer */
    put64(p + 0x10, 0x1000);
    put32(p + 0x18, 0);
    uint8_t *q = p + 0x20;
    q[0x00] = 0;
    q[0x01] = 1;  /* inputs: buffers 0, 1 */
    q[0x06] = 0;
    q[0x07] = 1;  /* outputs: the same */
    put16(q + 0x0C, 2);
    put16(q + 0x0E, 2);
    put32(q + 0x10, 1);
    put32(q + 0x14, 1);              /* 1 ms */
    put32(q + 0x18, 50000u << 14);   /* Q14 sample rate */
    put32(q + 0x1C, 1u << 14);       /* in gain 1 */
    put32(q + 0x24, 1u << 14);       /* wet 1; feedback, dry, spread, lowpass 0 */
    static uint8_t junk[0x1000];
    memset(junk, 0x5A, sizeof(junk));  /* the line starts cleared, whatever was there */
    CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x28000), junk, sizeof(junk)));
    p += EFFECT_BYTES;
  }
  if (split) {
    put32(p + 0x00, 0x48444E53u); /* SNDH */
    put32(p + 0x04, 1);
    put32(p + 0x08, 1);
    uint8_t *info = p + 0x20;
    put32(info + 0x00, 0x49444E53u); /* SNDI */
    put32(info + 0x04, 0);
    put32(info + 0x08, 48000);
    put32(info + 0x0C, 1);
    put32(info + 0x10, 1);           /* destination 1 (the pad after it reads 0) */
    uint8_t *dest = info + 0x20;
    put32(dest + 0x00, 0x44444E53u); /* SNDD */
    put32(dest + 0x04, 1);
    putf(dest + 0x08, 0.25f);
    putf(dest + 0x0C, 0.5f);
    put32(dest + 0x68, 0);           /* final mix */
    dest[0x6C] = 1;
    p += SPLIT_BYTES;
  }
  putf(p + 0x00, 1.0f);
  put32(p + 0x04, 48000);
  put32(p + 0x08, 2);
  p[0x0C] = 1;
  put32(p + 0x10, 0);
  put32(p + 0x924, 0x7FFFFFFFu);
  p += 0x930;
  p[0] = 1; /* device sink */
  p[1] = 1;
  memcpy(p + 0x20, "MainAudioOut", 12);
  put32(p + 0x120, 2);
  p[0x124] = 0;
  p[0x125] = 1;
  int16_t pcm[FRAMES];
  for (int i = 0; i < FRAMES; i++) pcm[i] = (int16_t)(i * 50);
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x20000), pcm, sizeof(pcm)));
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x10000), in, sizeof(in)));
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x18000), 0x1000, 0};
  m.receives[1] = (Test_Ipc_Buffer){SCRATCH(0x19000), 0, 0};
  m.receive_count = 2;
  m.sends[0] = (Test_Ipc_Buffer){SCRATCH(0x10000), sizeof(in), 0};
  m.send_count = 1;
  (void)call(renderer, 4, NULL, 0, &m);
  uint8_t out[0x200];
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0x18000), out, sizeof(out)));
  CHECK(test_le32(out + 0x08) == MEMPOOLS * 0x10 && test_le32(out + 0x0C) == VOICES * 0x10);
  CHECK(test_le32(out + 0x40) == 5); /* mempool 0 attached */

  r = call(renderer, 7, NULL, 0, NULL);
  Kernel_Event *event = handle_table_get(&g_emu.process.handles, r.copy_handles[0], KERNEL_OBJECT_EVENT_READABLE);
  CHECK(event && !event->signaled);
  audio_ring_reset();
  (void)call(renderer, 5, NULL, 0, NULL); /* Start */
  const uint64_t t0 = g_emu.scheduler.ticks;
  if (ramp) {
    audren_update(g_emu.audren, &g_emu.hle, t0 + AUDREN_TICKS_PER_FRAME);
    putf(voice + 0x20, 0.5f);   /* voice volume 1 -> 0.5 */
    putf(channels + 8, 0.25f);  /* channel resource 0, right: 0.5 -> 0.25 */
    voice[0x08] = 0;
    voice[0x60 + 0x1A] = 1; /* sent: the client marks its buffers after each update */
    CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x10000), in, sizeof(in)));
    (void)call(renderer, 4, NULL, 0, &m);
  }
  audren_update(g_emu.audren, &g_emu.hle, t0 + 2u * AUDREN_TICKS_PER_FRAME);
  CHECK(event->signaled && g_emu.audren->renderers[0].frames_rendered == 2);
  audio_ring_mix_flush(AUDIO_RING_STREAM_BIT(AUDIO_RING_STREAM_RENDERER));
  static float ring[FRAMES * 2];
  CHECK(audio_ring_drain(ring, FRAMES) == FRAMES);
  if (unmixed) {
    CHECK(ring[2 * 100] == 0.0f && ring[2 * 100 + 1] == 0.0f);
  } else if (aux) {
    CHECK(ring[2 * 100] == 0.5f && ring[2 * 100 + 1] == 0.25f && ring[2 * 300] == 0.5f);
    int32_t sent[2];
    CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0x22000) + 0x80 + 4u * 100u, &sent[0], 4));       /* ch0, frame 1 */
    CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0x22000) + 0x80 + 4u * (240u + 100u), &sent[1], 4)); /* ch1 */
    CHECK(sent[0] == 5000 && sent[1] == 2500);
    CHECK(rd32(SCRATCH(0x22000) + 0x44) == 960 && rd32(SCRATCH(0x24000) + 0x40) == 960);
  } else if (delay) {
    CHECK(ring[2 * 10] == 0.0f && ring[2 * 10 + 1] == 0.0f);
    CHECK(ring[2 * 100] == 2500.0f / 32768.0f && ring[2 * 100 + 1] == 1250.0f / 32768.0f);
    CHECK(ring[2 * 250] == 10000.0f / 32768.0f && ring[2 * 250 + 1] == 5000.0f / 32768.0f);
    CHECK(ring[2 * 49] == 0.0f && ring[2 * 50] == 0.0f && ring[2 * 51] == 50.0f / 32768.0f);
  } else if (biquad_fx) {
    float z = 0.0f, y = 0.0f;
    for (int n = 0; n <= 100; n++) {
      const float x = (float)pcm[n] / 32768.0f;
      y = 0.5f * x + z;
      z = 0.0f * x + 0.5f * y + 0.0f;
    }
    CHECK(ring[2 * 100] == y && ring[2 * 100 + 1] == y * 0.5f);
  } else if (ramp) {
    CHECK(ring[2 * 0] == 0.0f && ring[2 * 100] == 5000.0f / 32768.0f && ring[2 * 100 + 1] == 2500.0f / 32768.0f);
    CHECK(ring[2 * 240] == 12000.0f / 32768.0f && ring[2 * 240 + 1] == 6000.0f / 32768.0f); /* t = 0: the old volumes */
    const float x = 18000.0f / 32768.0f; /* sample 360: halfway through the second frame */
    CHECK(ring[2 * 360] == x * 0.75f && ring[2 * 360 + 1] == x * 0.75f * 0.375f);
  } else if (i3dl2_early) {
    static const float time[20] = {0.0171360000968f, 0.0591540001333f, 0.161733001471f, 0.390186011791f, 0.425262004137f,
                                   0.455410987139f,  0.689737021923f,  0.74590998888f,  0.833844006062f, 0.859502017498f,
                                   0.0f,             0.0750240013003f, 0.168788000941f, 0.299901008606f, 0.337442994118f,
                                   0.371903002262f,  0.599011003971f,  0.716741025448f, 0.817858994007f, 0.85166400671f};
    static const float gain[20] = {0.67096f, 0.61027f, 1.0f,    0.3568f,  0.68361f, 0.65978f, 0.51939f, 0.24712f, 0.45945f, 0.45021f,
                                   0.64196f, 0.54879f, 0.92925f, 0.3827f, 0.72867f, 0.69794f, 0.5464f,  0.24563f, 0.45214f, 0.44042f};
    static const int route[20] = {0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1};
    static const int at[] = {30, 100, 150, 200, 250};
    int checked = 0; /* points under full scale (the device clamps the rest) */
    for (int k = 0; k < 5; k++) {
      float want[2] = {0.0f, 0.0f};
      for (int j = 0; j < 20; j++) {
        const float ms = 0.0f * 1000.0f + ((0.0f * 0.9998f + 0.02f) * 1000.0f) * time[j];
        const int back = (int)roundf(ms * 48.0f) + 1;
        const int from = at[k] - back;
        if (from >= 0) want[route[j]] += gain[j] * ((float)pcm[from] / 32768.0f * 1.5f);
      }
      if (want[0] >= 1.0f || want[1] >= 1.0f) continue;
      checked++;
      for (int c = 0; c < 2; c++) CHECK(fabsf(ring[2 * at[k] + c] - want[c]) <= 1e-4f * (fabsf(want[c]) + 1e-3f));
    }
    CHECK(checked >= 3);
  } else if (mixer) {
    CHECK(ring[2 * 100] == 5000.0f / 32768.0f && ring[2 * 100 + 1] == 5000.0f / 32768.0f);
    CHECK(ring[2 * 300] == 15000.0f / 32768.0f && ring[2 * 300 + 1] == 15000.0f / 32768.0f);
  } else if (reverb_early) {
    static const float time[10] = {0.0f, 3.5f, 2.799988f, 3.899963f, 2.699951f, 13.399963f, 7.899963f, 8.399963f, 9.899963f, 12.0f};
    static const float gain[10] = {0.699951f, 0.679993f, 0.699951f, 0.679993f, 0.699951f * 0.5f,
                                   0.679993f * 0.5f, 0.699951f, 0.679993f, 0.679993f, 0.679993f};
    static const int route[10] = {0, 0, 1, 1, 0, 1, 0, 0, 1, 1};
    static const int at[] = {30, 100, 150, 200, 250, 400, 450, 470};
    int checked = 0; /* points under full scale (the device clamps the rest) */
    for (int k = 0; k < 8; k++) {
      float want[2] = {0.0f, 0.0f};
      for (int j = 0; j < 10; j++) {
        const int from = at[k] - ((int)roundf(time[j] * 48.0f) + 1);
        if (from >= 0) want[route[j]] += gain[j] * ((float)pcm[from] / 32768.0f * 1.5f * 0.25f);
      }
      if (want[0] >= 1.0f || want[1] >= 1.0f) continue;
      checked++;
      for (int c = 0; c < 2; c++) CHECK(fabsf(ring[2 * at[k] + c] - want[c]) <= 1e-4f * (fabsf(want[c]) + 1e-3f));
    }
    CHECK(checked >= 7);
  } else if (reverb_late) {
    bool differs = false;
    for (int n = 0; n < 480; n++) {
      CHECK(isfinite(ring[2 * n]) && fabsf(ring[2 * n]) < 4.0f);
      if (fabsf(ring[2 * n] - (float)pcm[n] / 32768.0f) > 1e-4f) differs = true;
    }
    CHECK(differs);
  } else if (i3dl2_late) {
    bool differs = false;
    for (int n = 0; n < 480; n++) {
      CHECK(isfinite(ring[2 * n]) && fabsf(ring[2 * n]) < 4.0f);
      if (fabsf(ring[2 * n] - (float)pcm[n] / 32768.0f) > 1e-4f) differs = true;
    }
    CHECK(differs);
  } else if (limiter) {
    const float threshold = 1000.0f / 32768.0f;
    for (int n = 0; n < 50; n++) CHECK(ring[2 * n] == 0.0f);
    static const int at[] = {60, 100, 250};
    for (int k = 0; k < 3; k++) {
      const int n = at[k];
      const float now = (float)pcm[n] / 32768.0f, then = (float)pcm[n - 50] / 32768.0f;
      const float want = then * (now > threshold ? threshold / now : 1.0f);
      CHECK(fabsf(ring[2 * n] - want) <= want * 1e-5f);
    }
  } else if (split) {
    CHECK(ring[2 * 100] == 5000.0f / 32768.0f * 0.25f && ring[2 * 100 + 1] == 5000.0f / 32768.0f * 0.5f);
  } else if (filtered) {
    float z = 0.0f, y = 0.0f; /* the reference: the same float steps */
    for (int n = 0; n <= 100; n++) {
      const float x = 0.5f * ((float)pcm[n] / 32768.0f);
      y = 1.0f * x + z;
      z = 0.0f * x + 0.5f * y + 0.0f;
    }
    CHECK(ring[2 * 100] == y && ring[2 * 100 + 1] == y * 0.5f);
    CHECK(y > 5000.0f / 32768.0f * 0.5f); /* the feedback is there */
  } else {
    CHECK(ring[2 * 100] == 5000.0f / 32768.0f && ring[2 * 100 + 1] == 2500.0f / 32768.0f);
  }

  /* The next update reports the buffer consumed and 480 samples played;
   * the buffer is marked sent, as the client does after each update. */
  voice[0x08] = 0;
  voice[0x60 + 0x1A] = 1;
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x10000), in, sizeof(in)));
  (void)call(renderer, 4, NULL, 0, &m);
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0x18000), out, sizeof(out)));
  const uint32_t voice_out = 0x40 + MEMPOOLS * 0x10;
  CHECK(test_le64(out + voice_out) == FRAMES && test_le32(out + voice_out + 8) == 1);
  r = call(renderer, 3, NULL, 0, NULL);
  CHECK(test_le32(r.data) == 0); /* started */
  /* The game has not taken the buffer back yet (its count is still 1 at
   * head 0): an update, two more frames and an update - the buffer is not
   * played or counted again (Pokemon Scarlet released more buffers than it
   * queued). */
  (void)call(renderer, 4, NULL, 0, &m);
  audren_update(g_emu.audren, &g_emu.hle, t0 + 4u * AUDREN_TICKS_PER_FRAME);
  (void)call(renderer, 4, NULL, 0, &m);
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0x18000), out, sizeof(out)));
  CHECK(test_le64(out + voice_out) == FRAMES && test_le32(out + voice_out + 8) == 1);

  /* REV7+ dirty-only mixes (Animal Crossing): a 0x20-byte header naming no
   * dirty mix, then the sinks - the final mix from the first update stays,
   * and the sink after the short section still parses. */
  static uint8_t dirty[sizeof(in) - 0x930 + 0x20];
  const uint32_t mixes_at = 0x40 + 0x10 + MEMPOOLS * 0x20 + VOICES * 0x70 + VOICES * 0x170 + (split ? SPLIT_BYTES : 0u) +
                            (effect ? EFFECT_BYTES : 0u);
  memcpy(dirty, in, mixes_at);
  memset(dirty + mixes_at, 0, 0x20);
  memcpy(dirty + mixes_at + 0x20, in + mixes_at + 0x930, sizeof(in) - mixes_at - 0x930);
  put32(dirty + 0x18, 0x20);
  put32(dirty + 0x3C, sizeof(dirty));
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x10000), dirty, sizeof(dirty)));
  m.sends[0].size = sizeof(dirty);
  (void)call(renderer, 4, NULL, 0, &m);
  CHECK(g_emu.audren->renderers[0].mix_count == 1 && g_emu.audren->renderers[0].mixes[0].used && g_emu.audren->renderers[0].mixes[0].buffer_count == 2);
  CHECK(g_emu.audren->renderers[0].sink_count == 1 && g_emu.audren->renderers[0].sinks[0].type == 1 && g_emu.audren->renderers[0].sinks[0].input_count == 2);
  (void)call(renderer, 6, NULL, 0, NULL);
  CHECK(audren_next_wake(g_emu.audren) == UINT64_MAX);
  close_handle(renderer);
}

/* Two renderers at once (a game's mixer and a movie player's, as in
 * Hollow Knight): each keeps its own parameters, a third open fails, and
 * closing one frees its session. */
static uint32_t open_renderer(uint32_t manager, uint32_t sample_count, uint32_t expect, Test_Ipc_Reply *reply) {
  uint8_t param[0x48];
  memset(param, 0, sizeof(param));
  put32(param + 0x00, 48000);
  put32(param + 0x04, sample_count);
  put32(param + 0x08, 2);
  put32(param + 0x10, 2);
  put32(param + 0x14, 1);
  put32(param + 0x30, 0x34564552u); /* REV4 */
  *reply = call_ex(manager, 0, param, sizeof(param), NULL, expect);
  return reply->move_count == 1 ? reply->move_handles[0] : 0u;
}

static void test_audren_sessions(void) {
  const uint32_t manager = service("audren:u");
  Test_Ipc_Reply r;
  const uint32_t a = open_renderer(manager, 240, 0, &r);
  const uint32_t b = open_renderer(manager, 480, 0, &r);
  CHECK(a && b);
  r = call(a, 1, NULL, 0, NULL);
  CHECK(test_le32(r.data) == 240);
  r = call(b, 1, NULL, 0, NULL);
  CHECK(test_le32(r.data) == 480);
  CHECK(open_renderer(manager, 120, HLE_RESULT_RESOURCE_EXHAUSTED, &r) == 0u);
  close_handle(a);
  const uint32_t c = open_renderer(manager, 120, 0, &r);
  CHECK(c != 0u);
  r = call(c, 1, NULL, 0, NULL);
  CHECK(test_le32(r.data) == 120);
  r = call(b, 1, NULL, 0, NULL);
  CHECK(test_le32(r.data) == 480);
  close_handle(b);
  close_handle(c);
}

/* A tone through a renderer at one of the console's two rates, measured in
 * what the output gets: its pitch, its steps from sample to sample, and how
 * far it is from a clean sine. */
typedef struct Tone_Case {
  uint32_t rate, samples; /* the renderer's */
  uint32_t voice_rate, hz;
  double min_snr; /* dB */
} Tone_Case;

static void test_audren_tone(const Tone_Case *k) {
  enum { FRAMES = 24, OUT = FRAMES * 240, SKIP = 480, PCM = 8000, CHANNEL = 0x70, VOICE = 0x170, MIX = 0x930, SINK = 0x140 };
  const double amplitude = 0.25, turn = 6.283185307179586;
  static int16_t pcm[PCM];
  for (int i = 0; i < PCM; i++) pcm[i] = (int16_t)lrint(amplitude * 32768.0 * sin(turn * k->hz * i / k->voice_rate));
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x20000), pcm, sizeof(pcm)));

  uint8_t param[0x48];
  memset(param, 0, sizeof(param));
  put32(param + 0x00, k->rate);
  put32(param + 0x04, k->samples);
  put32(param + 0x08, 2);
  put32(param + 0x10, 1);
  put32(param + 0x14, 1);
  put32(param + 0x30, 0x34564552u); /* REV4 */
  const uint32_t renderer = object(service("audren:u"), 0, param, sizeof(param));
  CHECK(test_le32(call(renderer, 0, NULL, 0, NULL).data) == k->rate);
  CHECK(test_le32(call(renderer, 1, NULL, 0, NULL).data) == k->samples);

  static uint8_t in[0x40 + CHANNEL + VOICE + MIX + SINK];
  memset(in, 0, sizeof(in));
  put32(in + 0x00, 0x34564552u);
  put32(in + 0x0C, VOICE);
  put32(in + 0x10, CHANNEL);
  put32(in + 0x18, MIX);
  put32(in + 0x1C, SINK);
  put32(in + 0x3C, sizeof(in));
  uint8_t *p = in + 0x40;
  putf(p + 4, 1.0f);
  putf(p + 8, 0.5f);
  p[0x64] = 1;
  p += CHANNEL;
  p[0x08] = p[0x09] = 1; /* new, used */
  p[0x0B] = 2;           /* PCM16 */
  put32(p + 0x0C, k->voice_rate);
  put32(p + 0x18, 1);
  putf(p + 0x1C, 1.0f);
  putf(p + 0x20, 1.0f);
  put32(p + 0x3C, 1);
  put32(p + 0x5C, 0xFFFFFFFFu);
  put64(p + 0x60, SCRATCH(0x20000));
  put64(p + 0x68, sizeof(pcm));
  put32(p + 0x74, PCM);
  p += VOICE;
  putf(p + 0x00, 1.0f);
  put32(p + 0x04, k->rate);
  put32(p + 0x08, 2);
  p[0x0C] = 1;
  put32(p + 0x924, 0x7FFFFFFFu);
  p += MIX;
  p[0] = p[1] = 1; /* device sink */
  put32(p + 0x120, 2);
  p[0x125] = 1;
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x10000), in, sizeof(in)));
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x18000), 0x1000, 0};
  m.receives[1] = (Test_Ipc_Buffer){SCRATCH(0x19000), 0, 0};
  m.receive_count = 2;
  m.sends[0] = (Test_Ipc_Buffer){SCRATCH(0x10000), sizeof(in), 0};
  m.send_count = 1;
  (void)call(renderer, 4, NULL, 0, &m);

  audio_ring_reset();
  (void)call(renderer, 5, NULL, 0, NULL); /* Start */
  const uint64_t t0 = g_emu.scheduler.ticks;
  static float out[OUT * 2];
  for (uint32_t f = 0; f < FRAMES; f++) { /* 5 ms each, whatever the rate */
    audren_update(g_emu.audren, &g_emu.hle, t0 + (f + 1ull) * AUDREN_TICKS_PER_FRAME);
    audio_ring_mix_flush(AUDIO_RING_STREAM_BIT(AUDIO_RING_STREAM_RENDERER));
    CHECK(audio_ring_drain(out + f * 480u, 1000) == 240u);
  }
  (void)call(renderer, 6, NULL, 0, NULL);
  close_handle(renderer);

  double first = 0.0, last = 0.0, step = 0.0, a = 0.0, b = 0.0, noise = 0.0;
  uint32_t turns = 0;
  for (uint32_t i = SKIP; i < OUT; i++) {
    const double was = out[(i - 1u) * 2u], now = out[i * 2u], angle = turn * k->hz * i / 48000.0;
    if (fabs(now - was) > step) step = fabs(now - was);
    if (was < 0.0 && now >= 0.0) {
      last = i - now / (now - was);
      if (turns++ == 0) first = last;
    }
    a += now * sin(angle) * 2.0 / (OUT - SKIP);
    b += now * cos(angle) * 2.0 / (OUT - SKIP);
    CHECK(fabs(out[i * 2u + 1u] - now * 0.5) < 1e-6); /* the right channel, at its volume */
  }
  CHECK(turns > 1u);
  const double pitch = (turns - 1u) * 48000.0 / (last - first);
  for (uint32_t i = SKIP; i < OUT; i++) {
    const double angle = turn * k->hz * i / 48000.0, off = out[i * 2u] - a * sin(angle) - b * cos(angle);
    noise += off * off / (OUT - SKIP);
  }
  const double snr = 10.0 * log10((a * a + b * b) / 2.0 / noise);
  const double steepest = amplitude * 2.0 * sin(turn / 2.0 * k->hz / 48000.0); /* between two samples of the sine */
  fprintf(stderr, "[services_test] %u Hz tone, renderer %u/%u, voice %u: %.3f Hz, level %.4f, largest step %.4f of %.4f, %.1f dB clean\n",
          k->hz, k->rate, k->samples, k->voice_rate, pitch, sqrt(a * a + b * b), step, steepest, snr);
  CHECK(fabs(pitch - k->hz) < k->hz * 0.0005);
  CHECK(fabs(sqrt(a * a + b * b) - amplitude) < amplitude * 0.03);
  CHECK(step < steepest * 1.05);
  CHECK(snr > k->min_snr);
}

static void test_audren_rates(void) {
  /* A voice at the renderer's own rate shows the output step alone; one at
   * another rate goes through the voice's straight-line steps first. */
  static const Tone_Case k_cases[] = {{48000, 240, 48000, 1000, 75.0}, {32000, 160, 32000, 1000, 75.0},
                                      {32000, 160, 32000, 10000, 60.0}, {32000, 160, 48000, 1000, 45.0}};
  for (uint32_t i = 0; i < sizeof(k_cases) / sizeof(k_cases[0]); i++) test_audren_tone(&k_cases[i]);
}

/* What a game asks for and quietly does not get is said once a kind - and
 * not for its everyday neighbours. */
/* Six channels: the game is told six, its frames are six samples long, and
 * the two of the host have the centre and the back ones at -3 dB beside
 * their own front one; the low frequencies are left out. The next output
 * has two again. */
static void test_audout_surround(void) {
  enum { FRAMES = 7, CHANNELS = 6 };
  static const struct {
    uint32_t channel;
    float left, right;
  } k_alone[FRAMES] = {{0, 1.0f, 0.0f}, {1, 0.0f, 1.0f}, {2, 0.7071f, 0.7071f}, {3, 0.0f, 0.0f},
                       {4, 0.7071f, 0.0f}, {5, 0.0f, 0.7071f}, {CHANNELS, 0.0f, 0.0f}};
  const int16_t level = 16384;
  int16_t pcm[FRAMES * CHANNELS];
  memset(pcm, 0, sizeof(pcm));
  for (uint32_t i = 0; i < FRAMES; i++)
    if (k_alone[i].channel < CHANNELS) pcm[i * CHANNELS + k_alone[i].channel] = level;
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0xA000), pcm, sizeof(pcm)));
  const uint64_t buffer[5] = {0, SCRATCH(0xA000), sizeof(pcm), sizeof(pcm), 0};
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0xA100), buffer, sizeof(buffer)));
  Test_Ipc_Message append;
  memset(&append, 0, sizeof(append));
  append.sends[0] = (Test_Ipc_Buffer){SCRATCH(0xA100), sizeof(buffer), 0};
  append.send_count = 1;
  const uint32_t manager = service("audout:u"), said = log_gap_hits(LOG_GAP_AUDIO_OUT);
  const uint32_t surround[4] = {48000, 0xCAFE0006u, 0, 0}, stereo[4] = {48000, 0xCAFE0002u, 0, 0};
  const Test_Ipc_Reply opened = call(manager, 1, surround, sizeof(surround), NULL);
  CHECK(opened.move_count == 1 && test_le32(opened.data + 4) == CHANNELS);
  const uint32_t out = opened.move_handles[0];
  const uint64_t tag = 0xA0D51;
  (void)call(out, 3, &tag, sizeof(tag), &append);
  audio_ring_reset();
  (void)call(out, 1, NULL, 0, NULL); /* Start */
  audout_update(&g_emu.audout, &g_emu.hle, g_emu.scheduler.ticks + (uint64_t)FRAMES * AUDOUT_TICKS_PER_FRAME);
  CHECK(audout_of(out)->played_frames == FRAMES && audout_of(out)->queue_count == 0u);
  audio_ring_mix_flush(AUDIO_RING_STREAM_BIT(AUDIO_RING_STREAM_AUDOUT));
  float ring[FRAMES * 2];
  CHECK(audio_ring_drain(ring, FRAMES) == FRAMES);
  for (uint32_t i = 0; i < FRAMES; i++)
    CHECK(fabsf(ring[2u * i] - 0.5f * k_alone[i].left) < 1e-6f && fabsf(ring[2u * i + 1u] - 0.5f * k_alone[i].right) < 1e-6f);
  /* A second output with two channels: the first one's buffers keep their six. */
  const uint32_t two = object(manager, 1, stereo, sizeof(stereo));
  (void)call(out, 3, &tag, sizeof(tag), &append);
  audout_update(&g_emu.audout, &g_emu.hle, g_emu.scheduler.ticks + 2u * (uint64_t)FRAMES * AUDOUT_TICKS_PER_FRAME);
  CHECK(audout_of(out)->played_frames == 2u * FRAMES && audout_of(out)->queue_count == 0u);
  close_handle(two);
  close_handle(out);
  CHECK(audouts_open() == 0 && log_gap_hits(LOG_GAP_AUDIO_OUT) == said);
  const Test_Ipc_Reply again = call(manager, 1, stereo, sizeof(stereo), NULL);
  CHECK(test_le32(again.data + 4) == 2u && log_gap_hits(LOG_GAP_AUDIO_OUT) == said);
  close_handle(again.move_handles[0]);
}

/* Two outputs at once are added up, each with its own buffers, volume and
 * count: one of four frames, and one of two that starts three frames later
 * at half volume. A second one took the first one's place. */
static void test_audout_sessions(void) {
  enum { FRAMES = 8, LATE = 3 };
  static const int16_t k_first[4 * 2] = {8192, -8192, 8192, -8192, 8192, -8192, 8192, -8192}, k_second[2 * 2] = {4096, 4096, 4096, 4096};
  static const float k_left[FRAMES] = {0.25f, 0.25f, 0.25f, 0.3125f, 0.0625f}, k_right[FRAMES] = {-0.25f, -0.25f, -0.25f, -0.1875f, 0.0625f};
  const struct {
    const int16_t *samples;
    uint64_t bytes, at;
  } k_buffers[2] = {{k_first, sizeof(k_first), SCRATCH(0xA000)}, {k_second, sizeof(k_second), SCRATCH(0xA080)}};
  const uint32_t manager = service("audout:u"), said = log_gap_hits(LOG_GAP_AUDIO_OUT), open[4] = {48000, 2, 0, 0};
  const uint64_t ticks = g_emu.scheduler.ticks, tags[2] = {0xA0D61, 0xA0D62};
  uint32_t outs[AUDOUT_SESSIONS];
  for (uint32_t i = 0; i < 2u; i++) {
    outs[i] = object(manager, 1, open, sizeof(open));
    const uint64_t buffer[5] = {0, k_buffers[i].at, k_buffers[i].bytes, k_buffers[i].bytes, 0};
    CHECK_OK(vmm_write_block(g_emu.vmm, k_buffers[i].at, k_buffers[i].samples, k_buffers[i].bytes));
    CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0xA100), buffer, sizeof(buffer)));
    Test_Ipc_Message append;
    memset(&append, 0, sizeof(append));
    append.sends[0] = (Test_Ipc_Buffer){SCRATCH(0xA100), sizeof(buffer), 0};
    append.send_count = 1;
    (void)call(outs[i], 3, &tags[i], sizeof(tags[i]), &append);
  }
  const float half = 0.5f;
  (void)call(outs[1], 12, &half, sizeof(half), NULL);
  CHECK(audouts_open() == 2u && audout_of(outs[0])->queue_count == 1u && audout_of(outs[1])->queue_count == 1u);
  audio_ring_reset();
  (void)call(outs[0], 1, NULL, 0, NULL);
  g_emu.scheduler.ticks = ticks + (uint64_t)LATE * AUDOUT_TICKS_PER_FRAME;
  (void)call(outs[1], 1, NULL, 0, NULL);
  audout_update(&g_emu.audout, &g_emu.hle, ticks + (uint64_t)FRAMES * AUDOUT_TICKS_PER_FRAME);
  audio_ring_mix_flush(AUDIO_RING_STREAM_BIT(AUDIO_RING_STREAM_AUDOUT));
  float ring[FRAMES * 2];
  CHECK(audio_ring_drain(ring, FRAMES) == FRAMES);
  for (uint32_t i = 0; i < FRAMES; i++) CHECK(ring[2u * i] == k_left[i] && ring[2u * i + 1u] == k_right[i]);
  CHECK(audout_of(outs[0])->played_frames == 4u && audout_of(outs[1])->played_frames == 2u);
  for (uint32_t i = 0; i < 2u; i++) {
    Test_Ipc_Message released;
    memset(&released, 0, sizeof(released));
    released.receives[0] = (Test_Ipc_Buffer){SCRATCH(0xA200), 8, 0};
    released.receive_count = 1;
    CHECK(test_le32(call(outs[i], 5, NULL, 0, &released).data) == 1u && rd64(SCRATCH(0xA200)) == tags[i]);
  }
  /* Stopping one, or closing it, leaves the other running. */
  (void)call(outs[0], 2, NULL, 0, NULL);
  CHECK(test_le32(call(outs[1], 0, NULL, 0, NULL).data) == AUDOUT_STATE_STARTED && audout_live(&g_emu.audout));
  close_handle(outs[1]);
  CHECK(!audout_live(&g_emu.audout) && audouts_open() == 1u && log_gap_hits(LOG_GAP_AUDIO_OUT) == said);
  /* As many as there are; one more is refused. */
  for (uint32_t i = 1; i < AUDOUT_SESSIONS; i++) outs[i] = object(manager, 1, open, sizeof(open));
  CHECK(audouts_open() == AUDOUT_SESSIONS);
  CHECK(call_ex(manager, 1, open, sizeof(open), NULL, AUDOUT_RESULT_OUT_OF_SESSIONS).move_count == 0);
  CHECK(log_gap_hits(LOG_GAP_AUDIO_OUT) == said + 1u);
  for (uint32_t i = 0; i < AUDOUT_SESSIONS; i++) close_handle(outs[i]);
  CHECK(audouts_open() == 0);
  g_emu.scheduler.ticks = ticks;
}

/* Closing an output wakes who waits on its event, as Stop does; the event
 * stays signalled when another output opens in its place. A clone of the
 * game's session keeps the output until it is closed too. */
static void test_audout_close(void) {
  static const uint32_t k_open[4] = {48000, 2, 0, 0};
  const uint32_t manager = service("audout:u"), first = object(manager, 1, k_open, sizeof(k_open));
  const Audout_Session *place = audout_of(first);
  const uint32_t handle = call(first, 4, NULL, 0, NULL).copy_handles[0];
  const Kernel_Event *event = handle_table_get(&g_emu.process.handles, handle, KERNEL_OBJECT_EVENT_READABLE);
  (void)call(first, 1, NULL, 0, NULL);
  Test_Ipc_Message clone;
  memset(&clone, 0, sizeof(clone));
  clone.framing = TEST_IPC_CONTROL;
  clone.command_id = IPC_CONTROL_CLONE_CURRENT_OBJECT;
  uint8_t raw[IPC_COMMAND_BUFFER_BYTES];
  CHECK(ipc_fixture_send(&g_emu, first, &clone, raw) == HLE_RESULT_SUCCESS);
  Test_Ipc_Reply reply;
  test_ipc_parse_reply(raw, clone.framing, clone.domain, 0, &reply);
  CHECK(reply.result == 0 && reply.move_count == 1);
  close_handle(reply.move_handles[0]);
  CHECK(audout_live(&g_emu.audout) && audouts_open() == 1u && !event->signaled); /* the output plays on */
  close_handle(first);
  CHECK(!audout_live(&g_emu.audout) && audouts_open() == 0);
  audout_update(&g_emu.audout, &g_emu.hle, g_emu.scheduler.ticks);
  CHECK(event->signaled);
  const uint32_t second = object(manager, 1, k_open, sizeof(k_open));
  CHECK(audout_of(second) == place && event->signaled);
  const uint32_t other = call(second, 4, NULL, 0, NULL).copy_handles[0];
  const Kernel_Event *own = handle_table_get(&g_emu.process.handles, other, KERNEL_OBJECT_EVENT_READABLE);
  CHECK(own != event && !own->signaled);
  close_handle(second);
  close_handle(handle);
  close_handle(other);
}

static void test_quiet_gaps(void) {
  const uint32_t audout = service("audout:u"), said = log_gap_hits(LOG_GAP_AUDIO_OUT);
  CHECK(audouts_open() == 0);
  const uint32_t quad[4] = {48000, 0xCAFE0004u, 0, 0};
  /* One after the other, as the SDK asks (the count in the low half, 0xCAFE
   * above it) and as libnx does. For 0, 1 and 2 it is two channels, and four
   * samples are two frames: 1 opened a mono stream, at half speed for a game
   * that sends both channels anyway. */
  static const uint32_t k_asked[] = {0xCAFE0000u, 0xCAFE0001u, 0xCAFE0002u, 0x00020000u, 1u, 2u};
  static const int16_t k_two_frames[4] = {8192, -8192, 8192, -8192};
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0xA000), k_two_frames, sizeof(k_two_frames)));
  const uint64_t buffer[5] = {0, SCRATCH(0xA000), sizeof(k_two_frames), sizeof(k_two_frames), 0};
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0xA100), buffer, sizeof(buffer)));
  Test_Ipc_Message append, released;
  memset(&append, 0, sizeof(append));
  append.sends[0] = (Test_Ipc_Buffer){SCRATCH(0xA100), sizeof(buffer), 0};
  append.send_count = 1;
  memset(&released, 0, sizeof(released));
  released.receives[0] = (Test_Ipc_Buffer){SCRATCH(0xA200), 8, 0};
  released.receive_count = 1;
  const uint64_t tag = 0xA0D20;
  for (size_t i = 0; i < sizeof(k_asked) / sizeof(k_asked[0]); i++) {
    const uint32_t open[4] = {48000, k_asked[i], 0, 0};
    const Test_Ipc_Reply opened = call(audout, 1, open, sizeof(open), NULL);
    CHECK(opened.move_count == 1 && test_le32(opened.data + 4) == 2u);
    const uint32_t out = opened.move_handles[0];
    (void)call(out, 3, &tag, sizeof(tag), &append);
    (void)call(out, 1, NULL, 0, NULL); /* Start */
    audout_update(&g_emu.audout, &g_emu.hle, g_emu.scheduler.ticks + 2u * AUDOUT_TICKS_PER_FRAME);
    CHECK(audout_of(out)->played_frames == 2u && test_le32(call(out, 5, NULL, 0, &released).data) == 1u);
    close_handle(out);
  }
  CHECK(audouts_open() == 0 && log_gap_hits(LOG_GAP_AUDIO_OUT) == said);
  /* A count the console does not have is refused, and nothing is opened. */
  CHECK(call_ex(audout, 1, quad, sizeof(quad), NULL, AUDOUT_RESULT_INVALID_CHANNEL_COUNT).move_count == 0);
  CHECK(audouts_open() == 0 && log_gap_hits(LOG_GAP_AUDIO_OUT) == said + 1u);

  /* Dates of a file that is there. */
  const uint32_t files = object(service("fsp-srv"), 18, NULL, 0); /* the SD card */
  static const char k_path[0x301] = "/";
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x9000), k_path, sizeof(k_path)));
  const Test_Ipc_Message path = with_x(SCRATCH(0x9000), sizeof(k_path));
  CHECK(call(files, 14, NULL, 0, &path).data[24] == 0); /* not known */
  CHECK(log_gap_hits(LOG_GAP_FILE_DATE) == 1u);

  const uint32_t hid = service("hid");
  const uint64_t who = 0;
  (void)call(hid, 11, &who, sizeof(who), NULL); /* the touch screen works */
  CHECK(log_gap_hits(LOG_GAP_MOUSE_KEYBOARD) == 0 && log_gap_hits(LOG_GAP_GESTURE) == 0);
  (void)call(hid, 21, &who, sizeof(who), NULL);
  (void)call(hid, 31, &who, sizeof(who), NULL);
  (void)call(hid, 91, &who, sizeof(who), NULL);
  CHECK(log_gap_hits(LOG_GAP_MOUSE_KEYBOARD) == 2u && log_gap_hits(LOG_GAP_GESTURE) == 1u);

  const uint32_t pl = service("pl:u");
  const uint32_t chinese = 1, icons = 5;
  (void)call_ex(pl, 0, &icons, sizeof(icons), NULL, HLE_RESULT_NOT_FOUND); /* no font at all is a failed call */
  static const uint8_t k_font[16];
  emulator_set_shared_font(&g_emu, k_font, sizeof(k_font));
  (void)call(pl, 0, &chinese, sizeof(chinese), NULL);
  CHECK(log_gap_hits(LOG_GAP_FONT) == 0);
  (void)call(pl, 0, &icons, sizeof(icons), NULL);
  CHECK(log_gap_hits(LOG_GAP_FONT) == 1u);

  const Applet_Session a = applet_session();
  CHECK(dom(a.oe, a.functions, 122, NULL, 0, NULL, 0).result == 0);
  CHECK(log_gap_hits(LOG_GAP_LAUNCH_DATA) == 1u);
  static const uint8_t k_words[0x20];
  const void *const in[] = {k_words};
  const uint32_t bytes[] = {sizeof(k_words)};
  const uint32_t keyboard = applet_open(&a, AM_APPLET_SWKBD, in, bytes, 1);
  CHECK(log_gap_hits(LOG_GAP_INLINE_KEYBOARD) == 0); /* the full-screen one works */
  Test_Ipc_Message push;
  memset(&push, 0, sizeof(push));
  push.in_objects[0] = dom_storage(a.oe, a.creator, k_words, sizeof(k_words));
  push.in_object_count = 1;
  CHECK(dom(a.oe, keyboard, 103, NULL, 0, &push, 0).result == 0);
  CHECK(log_gap_hits(LOG_GAP_INLINE_KEYBOARD) == 1u);
  applet_close(&a, keyboard);
}

/* A voice's wave-buffer queue as a client drives it: the 4-slot ring, a
 * sent byte cleared on append and set after each update, and the consumed
 * count the renderer answers with. The voice names a mix that does not
 * exist, so the update is its header and one voice: it plays unheard. */
enum { QUEUE_SAMPLES = 240, QUEUE_IN_BYTES = 0x40 + 0x170 };
enum { QUEUE_STARTED, QUEUE_STOPPED, QUEUE_PAUSED };

typedef struct Queue_Client {
  uint32_t renderer;
  uint64_t now;      /* the renderer's virtual time */
  uint32_t end;      /* the slot the next append takes */
  uint64_t played;   /* as the last update answered */
  uint32_t consumed;
  uint8_t in[QUEUE_IN_BYTES];
} Queue_Client;

static void queue_open(Queue_Client *q, uint32_t manager, uint32_t head) {
  Test_Ipc_Reply r;
  memset(q, 0, sizeof(*q));
  q->renderer = open_renderer(manager, QUEUE_SAMPLES, 0, &r);
  q->end = head;
  put32(q->in + 0x00, 0x34564552u); /* REV4 */
  put32(q->in + 0x0C, 0x170);
  put32(q->in + 0x3C, sizeof(q->in));
  uint8_t *voice = q->in + 0x40;
  voice[0x08] = 1; /* new */
  voice[0x09] = 1; /* used */
  voice[0x0B] = 2; /* PCM16 */
  put32(voice + 0x0C, 48000);
  put32(voice + 0x18, 1);
  putf(voice + 0x1C, 1.0f);
  putf(voice + 0x20, 1.0f);
  put16(voice + 0x40, (uint16_t)head);
  put32(voice + 0x58, 9); /* no such mix */
  put32(voice + 0x5C, 0xFFFFFFFFu);
  (void)call(q->renderer, 5, NULL, 0, NULL); /* Start */
  q->now = g_emu.scheduler.ticks;
}

/* Each buffer lasts one frame. */
static void queue_append(Queue_Client *q, uint32_t count) {
  for (uint32_t i = 0; i < count; i++, q->end = (q->end + 1u) & 3u) {
    uint8_t *w = q->in + 0x40 + 0x60 + 0x38u * q->end;
    put64(w, SCRATCH(0x20000));
    put64(w + 0x08, QUEUE_SAMPLES * 2u);
    put32(w + 0x14, QUEUE_SAMPLES);
    w[0x1A] = 0;
  }
}

static void queue_update(Queue_Client *q, uint8_t state) {
  uint8_t *voice = q->in + 0x40;
  voice[0x0A] = state;
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x10000), q->in, sizeof(q->in)));
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.receives[0] = (Test_Ipc_Buffer){SCRATCH(0x18000), 0x1000, 0};
  m.receives[1] = (Test_Ipc_Buffer){SCRATCH(0x19000), 0, 0};
  m.receive_count = 2;
  m.sends[0] = (Test_Ipc_Buffer){SCRATCH(0x10000), sizeof(q->in), 0};
  m.send_count = 1;
  (void)call(q->renderer, 4, NULL, 0, &m);
  uint8_t out[0x10];
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0x18040), out, sizeof(out)));
  q->played = test_le64(out);
  q->consumed = test_le32(out + 8);
  voice[0x08] = 0;
  for (uint32_t i = 0; i < 4u; i++) voice[0x60 + 0x38u * i + 0x1A] = 1;
}

static void queue_play(Queue_Client *q, uint32_t frames) {
  q->now += (uint64_t)frames * AUDREN_TICKS_PER_FRAME;
  audren_update(g_emu.audren, &g_emu.hle, q->now);
}

static void queue_close(Queue_Client *q) {
  (void)call(q->renderer, 6, NULL, 0, NULL);
  close_handle(q->renderer);
}

static void test_audren_queue(void) {
  const uint32_t manager = service("audren:u");
  static const uint8_t silence[QUEUE_SAMPLES * 2];
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0x20000), silence, sizeof(silence)));
  Queue_Client q;

  /* Every fill: from each head, some buffers queued, then as many more in
   * one update as fit or fewer - all play once, wherever the slots wrap. */
  for (uint32_t head = 0; head < 4u; head++)
    for (uint32_t first = 0; first < 4u; first++)
      for (uint32_t more = 1; first + more <= 4u; more++) {
        queue_open(&q, manager, head);
        queue_append(&q, first);
        queue_update(&q, QUEUE_STARTED);
        queue_append(&q, more);
        queue_update(&q, QUEUE_STARTED);
        CHECK(q.consumed == 0);
        queue_play(&q, 6);
        queue_update(&q, QUEUE_STARTED);
        CHECK(q.consumed == first + more && q.played == (uint64_t)(first + more) * QUEUE_SAMPLES);
        queue_close(&q);
      }

  /* Prepared while stopped, started an update later: the buffers wait,
   * across the wrap too, and then play. */
  queue_open(&q, manager, 3);
  queue_append(&q, 1);
  queue_update(&q, QUEUE_STOPPED);
  queue_append(&q, 1);
  queue_update(&q, QUEUE_STOPPED);
  queue_play(&q, 3);
  queue_update(&q, QUEUE_STOPPED);
  CHECK(q.consumed == 0 && q.played == 0);
  queue_update(&q, QUEUE_STARTED);
  queue_play(&q, 3);
  queue_update(&q, QUEUE_STARTED);
  CHECK(q.consumed == 2 && q.played == 2u * QUEUE_SAMPLES);

  /* A voice that stops gives everything back in that update, a buffer
   * appended with the stop too (Animal Crossing waits for it), and starts
   * its sample count over. */
  queue_append(&q, 2);
  queue_update(&q, QUEUE_STARTED);
  queue_append(&q, 1);
  queue_update(&q, QUEUE_STOPPED);
  CHECK(q.consumed == 5 && q.played == 0);
  /* From here it is a stopped voice: what is appended now waits. */
  queue_append(&q, 1);
  queue_update(&q, QUEUE_STOPPED);
  CHECK(q.consumed == 5);
  queue_update(&q, QUEUE_STARTED);
  queue_play(&q, 2);
  queue_update(&q, QUEUE_STARTED);
  CHECK(q.consumed == 6 && q.played == QUEUE_SAMPLES);
  /* A paused voice holds its buffers; stopping it gives them back. */
  queue_append(&q, 2);
  queue_update(&q, QUEUE_PAUSED);
  queue_play(&q, 2);
  queue_update(&q, QUEUE_PAUSED);
  CHECK(q.consumed == 6);
  queue_update(&q, QUEUE_STOPPED);
  CHECK(q.consumed == 8);
  queue_close(&q);
}

/* §14 mixing: the renderer and audio-out play at once, so their frames
 * are summed (clamped), as many as both have made; the rest waits for the
 * next flush, a stream far ahead is trimmed, and nothing live drains. */
static void fill_frames(float *frames, uint32_t count, float value) {
  for (uint32_t i = 0; i < count * 2u; i++) frames[i] = value;
}

static void test_audio_mix(void) {
  static float in[2000 * 2];
  static float ring[2000 * 2];
  const uint32_t both = AUDIO_RING_STREAM_BIT(AUDIO_RING_STREAM_RENDERER) | AUDIO_RING_STREAM_BIT(AUDIO_RING_STREAM_AUDOUT);
  audio_ring_reset();
  fill_frames(in, 240, 0.25f);
  audio_ring_mix(AUDIO_RING_STREAM_RENDERER, in, 240);
  fill_frames(in, 300, 0.5f);
  audio_ring_mix(AUDIO_RING_STREAM_AUDOUT, in, 300);
  audio_ring_mix_flush(both);
  CHECK(audio_ring_drain(ring, 2000) == 240); /* not 540: summed, not appended */
  CHECK(ring[0] == 0.75f && ring[2 * 239 + 1] == 0.75f);

  /* Audio-out's 60 left over meet the renderer's next block. */
  fill_frames(in, 240, 0.75f);
  audio_ring_mix(AUDIO_RING_STREAM_RENDERER, in, 240);
  audio_ring_mix_flush(both);
  CHECK(audio_ring_drain(ring, 2000) == 60);
  CHECK(ring[0] == 1.0f); /* 1.25 clamped */
  /* Nothing live: the renderer's other 180 drain alone. */
  audio_ring_mix_flush(0);
  CHECK(audio_ring_drain(ring, 2000) == 180 && ring[0] == 0.75f);

  /* Silence keeps a stream in step; a stream far ahead loses its surplus. */
  const uint64_t dropped = audio_ring_dropped();
  audio_ring_mix(AUDIO_RING_STREAM_AUDOUT, NULL, 2000);
  fill_frames(in, 240, 0.25f);
  audio_ring_mix(AUDIO_RING_STREAM_RENDERER, in, 240);
  audio_ring_mix_flush(both);
  CHECK(audio_ring_drain(ring, 2000) == 240 && ring[0] == 0.25f);
  CHECK(audio_ring_dropped() - dropped == 2000 - 240 - 480);
  audio_ring_mix_flush(0);
  CHECK(audio_ring_drain(ring, 2000) == 480);
}

static void test_audout(void) {
  const uint32_t manager = service("audout:u");
  const uint32_t open_in[4] = {48000, 0x00020000, 0, 0};
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.sends[0] = (Test_Ipc_Buffer){SCRATCH(0xB000), 0x100, 0};
  m.send_count = 1;
  m.receives[0] = (Test_Ipc_Buffer){SCRATCH(0xB100), 0x100, 0};
  m.receive_count = 1;
  Test_Ipc_Reply r = call(manager, 1, open_in, sizeof(open_in), &m);
  CHECK(r.move_count == 1 && test_le32(r.data) == 48000 && test_le32(r.data + 4) == 2 && test_le32(r.data + 8) == 2);
  const uint32_t out = r.move_handles[0];
  r = call(out, 4, NULL, 0, NULL);
  Kernel_Event *event = handle_table_get(&g_emu.process.handles, r.copy_handles[0], KERNEL_OBJECT_EVENT_READABLE);
  CHECK(event && !event->signaled);

  /* 480 stereo frames (10ms): left = i, right = -i. */
  enum { FRAMES = 480 };
  int16_t pcm[FRAMES * 2];
  for (int i = 0; i < FRAMES; i++) {
    pcm[i * 2] = (int16_t)(i * 50);
    pcm[i * 2 + 1] = (int16_t)(-i * 50);
  }
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0xC000), pcm, sizeof(pcm)));
  /* The last word, the data's offset, is whatever the stack held: neither the
   * SDK nor the game writes it (Undertale), and nothing may go by it. */
  const uint64_t desc[5] = {0, SCRATCH(0xC000), sizeof(pcm), sizeof(pcm), 0x400};
  CHECK_OK(vmm_write_block(g_emu.vmm, SCRATCH(0xB200), desc, sizeof(desc)));
  Test_Ipc_Message a;
  memset(&a, 0, sizeof(a));
  a.sends[0] = (Test_Ipc_Buffer){SCRATCH(0xB200), sizeof(desc), 0};
  a.send_count = 1;
  const uint64_t tag = 0xA0D10;
  (void)call(out, 3, &tag, sizeof(tag), &a);
  r = call(out, 6, &tag, sizeof(tag), NULL);
  CHECK(r.data[0] == 1);

  audio_ring_reset();
  (void)call(out, 1, NULL, 0, NULL); /* Start */
  const uint64_t t0 = g_emu.scheduler.ticks;
  audout_update(&g_emu.audout, &g_emu.hle, t0 + 240u * AUDOUT_TICKS_PER_FRAME);  /* half */
  CHECK(!event->signaled && audout_of(out)->played_frames == 240);
  audout_update(&g_emu.audout, &g_emu.hle, t0 + 480u * AUDOUT_TICKS_PER_FRAME + 399u); /* the rest, +399 ticks */
  CHECK(event->signaled && audout_of(out)->played_frames == 480 && g_emu.audout.tick_remainder == 399);
  audio_ring_mix_flush(AUDIO_RING_STREAM_BIT(AUDIO_RING_STREAM_AUDOUT));
  static float ring[FRAMES * 2];
  CHECK(audio_ring_drain(ring, FRAMES) == FRAMES);
  CHECK(ring[0] == 0.0f && ring[2 * 100] == 5000.0f / 32768.0f && ring[2 * 100 + 1] == -5000.0f / 32768.0f);

  /* Released: the tag comes back once. */
  Test_Ipc_Message b;
  memset(&b, 0, sizeof(b));
  b.receives[0] = (Test_Ipc_Buffer){SCRATCH(0xB300), 8, 0};
  b.receive_count = 1;
  r = call(out, 5, NULL, 0, &b);
  CHECK(test_le32(r.data) == 1 && rd64(SCRATCH(0xB300)) == tag);
  /* Nothing released: the slot reads as null (the SDK returns slot 0
   * without checking the count). */
  CHECK_OK(vmm_write64(g_emu.vmm, SCRATCH(0xB300), 0xDEADBEEFull));
  r = call(out, 5, NULL, 0, &b);
  CHECK(test_le32(r.data) == 0 && rd64(SCRATCH(0xB300)) == 0);
  r = call(out, 10, NULL, 0, NULL);
  CHECK(test_le64(r.data) == 480);
  close_handle(out);
}

static void test_acc(void) {
  const uint32_t acc = service("acc:u0");
  Test_Ipc_Reply r = call(acc, 0, NULL, 0, NULL);
  CHECK(test_le32(r.data) == 1);
  r = call(acc, 4, NULL, 0, NULL);
  uint8_t uid[16];
  memcpy(uid, r.data, sizeof(uid));
  uint8_t ours[16];
  acc_user_uid(ours);
  CHECK(memcmp(uid, ours, 16) == 0);
  const uint32_t profile = object(acc, 5, uid, sizeof(uid));
  r = call(profile, 1, NULL, 0, NULL);
  CHECK(memcmp(r.data, ours, 16) == 0 && strcmp((const char *)r.data + 24, "Player") == 0);
  r = call(profile, 10, NULL, 0, NULL);
  const uint32_t size = test_le32(r.data);
  CHECK(size == k_acc_profile_icon_size);
  Test_Ipc_Message b;
  memset(&b, 0, sizeof(b));
  b.receives[0] = (Test_Ipc_Buffer){SCRATCH(0xD000), 0x2000, 0};
  b.receive_count = 1;
  r = call(profile, 11, NULL, 0, &b);
  CHECK(test_le32(r.data) == size && rd32(SCRATCH(0xD000)) == 0xE0FFD8FFu); /* JPEG SOI + APP0 */
  uint8_t other[16] = {1};
  (void)call_ex(acc, 5, other, sizeof(other), NULL, (100u << 9) | 124u);

  /* The preselected user, once, as the launch parameter libnx parses. */
  const uint32_t oe = service("appletOE");
  const uint64_t reserved = 0;
  const uint32_t proxy = object(oe, 0, &reserved, sizeof(reserved));
  const uint32_t functions = object(proxy, 20, NULL, 0);
  const uint32_t kind = 2;
  r = call(functions, 1, &kind, sizeof(kind), NULL);
  CHECK(r.move_count == 1);
  const uint32_t accessor = object(r.move_handles[0], 0, NULL, 0);
  Test_Ipc_Message rb;
  memset(&rb, 0, sizeof(rb));
  rb.receives[0] = (Test_Ipc_Buffer){SCRATCH(0xF000), 0x88, 0};
  rb.receive_count = 1;
  const uint64_t zero = 0;
  (void)call(accessor, 11, &zero, sizeof(zero), &rb);
  CHECK(rd32(SCRATCH(0xF000)) == 0xC79497CAu && (rd32(SCRATCH(0xF004)) & 0xFF) == 1);
  uint8_t stored[16];
  CHECK_OK(vmm_read_block(g_emu.vmm, SCRATCH(0xF008), stored, 16));
  CHECK(memcmp(stored, ours, 16) == 0);
  (void)call_ex(functions, 1, &kind, sizeof(kind), NULL, AM_RESULT_NO_DATA_IN_CHANNEL);
}

/* ------------------------------------------------------------------ */
/* The Capture button and the album (am.h, social.h).                  */
/* ------------------------------------------------------------------ */

#define PHOTO_WIDTH 1280u
#define PHOTO_HEIGHT 720u
#define PHOTO_BYTES (PHOTO_WIDTH * PHOTO_HEIGHT * 4u)
#define PHOTO_HEAP_BYTES ((uint64_t)4 * 1024 * 1024)

typedef struct Photo_Seen {
  uint32_t calls;
  bool screen; /* the last call asked for the picture on screen */
  uint32_t width, height, first, last;
} Photo_Seen;

static void record_photo(void *userdata, const uint8_t *rgba, uint32_t width, uint32_t height) {
  Photo_Seen *seen = userdata;
  seen->calls++;
  seen->screen = rgba == NULL;
  seen->width = width;
  seen->height = height;
  if (!rgba) return;
  seen->first = test_le32(rgba);
  seen->last = test_le32(rgba + ((size_t)width * height - 1u) * 4u);
}

static uint32_t drain_messages(uint32_t getter, uint32_t wanted) {
  uint32_t found = 0;
  while (g_emu.am.message_count) found += test_le32(call(getter, 1, NULL, 0, NULL).data) == wanted;
  (void)call_ex(getter, 1, NULL, 0, NULL, AM_RESULT_NO_MESSAGES);
  return found;
}

static void test_capture_button(void) {
  const uint32_t oe = service("appletOE");
  const uint64_t reserved = 0;
  const uint32_t proxy = object(oe, 0, &reserved, sizeof(reserved));
  const uint32_t getter = object(proxy, 0, NULL, 0);
  const uint32_t self = object(proxy, 1, NULL, 0);
  (void)drain_messages(getter, 0);

  /* A title that asked for nothing: the host saves the screen. */
  CHECK(am_capture_button(&g_emu.am, &g_emu.hle, false) == AM_CAPTURE_SCREEN);
  am_capture_saved(&g_emu.am, &g_emu.hle);
  CHECK(g_emu.am.message_count == 0);

  /* SetRequiresCaptureButtonShortPressedMessage: the title is told, once
   * however often it is pressed, and other messages still fit. */
  uint8_t on = 1, off = 0;
  (void)call(self, 18, &on, sizeof(on), NULL);
  for (uint32_t i = 0; i < AM_MESSAGE_QUEUE + 2u; i++) CHECK(am_capture_button(&g_emu.am, &g_emu.hle, false) == AM_CAPTURE_GAME);
  CHECK(g_emu.am.message_count == 1);
  CHECK(!g_emu.program_loaded && emulator_capture_button(&g_emu, false) == AM_CAPTURE_SCREEN); /* nobody to tell */
  am_push_message(&g_emu.am, &g_emu.hle, AM_MESSAGE_FOCUS_STATE_CHANGED);
  CHECK(g_emu.am.message_count == 2);
  CHECK(drain_messages(getter, AM_MESSAGE_CAPTURE_BUTTON_SHORT_PRESSED) == 1);
  /* Taken back unread; what else waits keeps its order. */
  am_push_message(&g_emu.am, &g_emu.hle, AM_MESSAGE_ALBUM_SCREENSHOT_TAKEN);
  CHECK(am_capture_button(&g_emu.am, &g_emu.hle, false) == AM_CAPTURE_GAME);
  CHECK(g_emu.am.message_count == 2);
  am_capture_withdraw(&g_emu.am);
  CHECK(g_emu.am.message_count == 1);
  CHECK(drain_messages(getter, AM_MESSAGE_ALBUM_SCREENSHOT_TAKEN) == 1);
  am_capture_withdraw(&g_emu.am); /* nothing left: no change */
  CHECK(am_capture_button(&g_emu.am, &g_emu.hle, true) == AM_CAPTURE_SCREEN); /* paused: it is not told */
  CHECK(g_emu.am.message_count == 0);

  /* SetScreenShotPermission(Disable) refuses, unless the title takes the
   * press itself. */
  const uint32_t disable = AM_SCREENSHOT_PERMISSION_DISABLE, inherit = 0;
  (void)call(self, 10, &disable, sizeof(disable), NULL);
  CHECK(am_capture_button(&g_emu.am, &g_emu.hle, false) == AM_CAPTURE_GAME);
  CHECK(am_capture_button(&g_emu.am, &g_emu.hle, true) == AM_CAPTURE_REFUSED);
  (void)call(self, 18, &off, sizeof(off), NULL);
  CHECK(drain_messages(getter, AM_MESSAGE_CAPTURE_BUTTON_SHORT_PRESSED) == 1);
  CHECK(am_capture_button(&g_emu.am, &g_emu.hle, false) == AM_CAPTURE_REFUSED);
  CHECK(g_emu.am.message_count == 0);
  (void)call(self, 10, &inherit, sizeof(inherit), NULL);
  CHECK(am_capture_button(&g_emu.am, &g_emu.hle, false) == AM_CAPTURE_SCREEN);

  /* SetAlbumImageTakenNotificationEnabled: told once a picture is saved. */
  (void)call(self, 100, &on, sizeof(on), NULL);
  am_capture_saved(&g_emu.am, &g_emu.hle);
  am_capture_saved(&g_emu.am, &g_emu.hle);
  CHECK(drain_messages(getter, AM_MESSAGE_ALBUM_SCREENSHOT_TAKEN) == 1);
  (void)call(self, 100, &off, sizeof(off), NULL);

  /* SaveCurrentScreenshot: the host is asked for the screen. */
  Photo_Seen seen = {0};
  (void)call(self, 120, NULL, 0, NULL); /* no hook: accepted */
  emulator_set_album_output(&g_emu, record_photo, &seen);
  (void)call(self, 120, NULL, 0, NULL);
  CHECK(seen.calls == 1 && seen.screen);
  emulator_set_album_output(&g_emu, NULL, NULL);
}

static void test_album_photo(void) {
  /* svcSetHeapSize: the picture does not fit the scratch area. */
  CPU_Register_File *regs = g_emu.cpu_backend->get_register_file(g_emu.cpu_state);
  regs->x[1] = PHOTO_HEAP_BYTES;
  hle_on_svc(g_emu.cpu_state, 0x01, &g_emu.hle);
  CHECK(regs->x[0] == 0);
  const uint64_t picture = regs->x[1];
  CHECK_OK(vmm_write32(g_emu.vmm, picture, 0x44332211u));
  CHECK_OK(vmm_write32(g_emu.vmm, picture + PHOTO_BYTES - 4u, 0x88776655u));

  const uint32_t caps = service("caps:su");
  Photo_Seen seen = {0};
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.sends[0] = (Test_Ipc_Buffer){picture, PHOTO_BYTES, 0};
  m.send_count = 1;
  (void)call(caps, 203, NULL, 0, &m); /* no hook: accepted */
  emulator_set_album_output(&g_emu, record_photo, &seen);
  Test_Ipc_Reply r = call(caps, 203, NULL, 0, &m);
  CHECK(seen.calls == 1 && !seen.screen && seen.width == PHOTO_WIDTH && seen.height == PHOTO_HEIGHT);
  CHECK(seen.first == 0x44332211u && seen.last == 0x88776655u);
  uint8_t entry[0x20];
  memcpy(entry, r.data, sizeof(entry));
  CHECK(test_le32(entry) == PHOTO_BYTES && test_le32(entry + 8) != 0);
  const Time_Calendar now = time_to_calendar(time_local_now(&g_emu.time, &g_emu.hle));
  CHECK((entry[0x10] | entry[0x11] << 8) == now.year && entry[0x12] == now.month && entry[0x13] == now.day &&
        entry[0x14] == now.hour);
  CHECK(entry[0x18] == 1 && entry[0x19] == 0 && entry[0x1F] == 1);

  /* Ex1 and Ex2 send a small buffer first; each picture has its own id. */
  m.sends[0] = (Test_Ipc_Buffer){SCRATCH(0xD000), 0x400, 0};
  m.sends[1] = (Test_Ipc_Buffer){picture, PHOTO_BYTES, 0};
  m.send_count = 2;
  r = call(caps, 205, NULL, 0, &m);
  CHECK(seen.calls == 2 && seen.first == 0x44332211u && test_le32(r.data + 8) != test_le32(entry + 8));
  (void)call(caps, 210, NULL, 0, &m);
  CHECK(seen.calls == 3 && seen.last == 0x88776655u);

  /* Too small, or not readable: an error, and no picture. */
  m.sends[1].size = PHOTO_BYTES - 1u;
  (void)call_ex(caps, 203, NULL, 0, &m, HLE_RESULT_INVALID_SIZE);
  m.sends[1] = (Test_Ipc_Buffer){picture + PHOTO_HEAP_BYTES - PHOTO_BYTES / 2u, PHOTO_BYTES, 0};
  (void)call_ex(caps, 203, NULL, 0, &m, HLE_RESULT_INVALID_POINTER);
  CHECK(seen.calls == 3);
  emulator_set_album_output(&g_emu, NULL, NULL);
}

int main(void) {
  ipc_fixture_boot(&g_emu);
  g_scratch = g_emu.process.main_thread_stack.base + 0x10000;
  test_vi();
  test_fs();
  test_time();
  test_set_apm_am();
  test_audio_mix();
  test_audout();
  test_audren(AUDREN_PLAIN);
  test_audren(AUDREN_UNMIXED);
  test_audren(AUDREN_FILTERED);
  test_audren(AUDREN_SPLIT);
  test_audren(AUDREN_AUX);
  test_audren(AUDREN_DELAY);
  test_audren(AUDREN_BIQUAD_FX);
  test_audren(AUDREN_LIMITER);
  test_audren(AUDREN_I3DL2_EARLY);
  test_audren(AUDREN_I3DL2_LATE);
  test_audren(AUDREN_RAMP);
  test_audren(AUDREN_REVERB_EARLY);
  test_audren(AUDREN_REVERB_LATE);
  test_audren(AUDREN_MIXER);
  test_audren_rates();
  CHECK(log_gap_hits(LOG_GAP_AUDIO_RATE) == 0); /* both of the console's rates are whole */
  test_audren_sessions();
  CHECK(log_gap_hits(LOG_GAP_AUDIO_RATE) == 2u); /* frames of 480 and 120 samples are not */
  test_audren_queue();
  test_audout_surround();
  test_audout_sessions();
  test_audout_close();
  test_quiet_gaps();
  test_sd_manifest();
  test_sd_leaves_room_for_saves();
  test_system_queries();
  test_pctl();
  test_thread_activity();
  test_random_entropy();
  test_core_mask_moves_ideal_core();
  test_thread_reclaim();
  test_sdk_startup_services();
  test_sdk_behaviours();
  test_fs_multi_commit();
  test_software_keyboard();
  test_controller_applet();
  test_mii_edit_append();
  test_web_applet_closes();
  test_controller_applet_players();
  test_error_applet();
  test_relaunch();
  test_execute_program();
  test_save_size();
  test_movie_maker();
  test_mii_random();
  test_cache_storages();
  test_acc();
  test_capture_button();
  test_album_photo();
  process_teardown(&g_emu.process, g_emu.vmm, &g_emu.pages);
  for (uint64_t page = 0; page < 4u; page++) {
    VMM_Region_Info info;
    CHECK_OK(vmm_query(g_emu.vmm, g_left_loaded + page * VMM_PAGE_SIZE, &info));
    CHECK(!info.is_mapped);
  }
  emulator_destroy(&g_emu);
  printf("[services_test] passed\n");
  return 0;
}

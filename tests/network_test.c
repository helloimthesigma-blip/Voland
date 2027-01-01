/**
 * Offline networking over real IPC (§12, §20): bsd:u RegisterClient
 * succeeds with errno 0 (nn::socket::Initialize aborts otherwise), socket
 * calls fail with ENETDOWN, Close succeeds. Host names are never found.
 */
#define CHECK_NAME "network_test"
#include "check.h"

#include "common/log.h"
#include "hle/services/network/network.h"
#include "ipc_fixtures.h"

#include <string.h>

#define BSD_REGISTER_CLIENT 0u
#define BSD_SOCKET 2u
#define BSD_CLOSE_COMMAND 26u
#define AF_INET_VALUE 2u
#define SOCK_STREAM_VALUE 1u
#define ANSWER_BYTES 64u
#define SCRATCH_OFFSET 0x10000u /* into the main thread's stack */

static Emulator g_emu;
static uint8_t g_reply[TEST_IPC_BUFFER_BYTES];

static Test_Ipc_Reply call(uint32_t handle, uint32_t command, const void *payload, uint32_t size,
                           const Test_Ipc_Message *extra) {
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
  return reply;
}

static uint32_t get_service(const char *name) {
  uint32_t sm = 0;
  CHECK(ipc_fixture_connect(&g_emu, "sm:", &sm) == 0);
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.send_pid = true;
  (void)call(sm, 0, NULL, 0, &m); /* RegisterClient */
  uint64_t wire = 0;
  memcpy(&wire, name, strlen(name));
  const Test_Ipc_Reply reply = call(sm, 1, &wire, sizeof(wire), NULL);
  CHECK(reply.result == 0 && reply.move_count == 1);
  return reply.move_handles[0];
}

static int32_t word(const Test_Ipc_Reply *reply, uint32_t index) {
  int32_t v = 0;
  memcpy(&v, reply->data + index * sizeof(v), sizeof(v));
  return v;
}

/* Every form of lookup gets its normal reply, "not found", with nothing in
 * the answer's buffer - and says so once. */
static void test_name_lookup(void) {
  const uint32_t dns = get_service("sfdnsres");
  static const char k_name[] = "host.example.invalid";
  static const uint8_t k_untouched[ANSWER_BYTES] = {0x5A, 0x5A};
  const uint64_t scratch = g_emu.process.main_thread_stack.base + SCRATCH_OFFSET;
  const uint64_t answer = scratch + 0x100u;
  CHECK_OK(vmm_write_block(g_emu.vmm, scratch, k_name, sizeof(k_name)));
  CHECK_OK(vmm_write_block(g_emu.vmm, answer, k_untouched, sizeof(k_untouched)));
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.send_pid = true;
  m.sends[0] = (Test_Ipc_Buffer){scratch, sizeof(k_name), 0};
  m.send_count = 1;
  m.receives[0] = (Test_Ipc_Buffer){answer, ANSWER_BYTES, 0};
  m.receive_count = 1;
  const uint32_t request[4] = {0};
  CHECK(log_gap_hits(LOG_GAP_NAME_LOOKUP) == 0);

  Test_Ipc_Reply reply = call(dns, 2, request, sizeof(request), &m); /* by name: h_errno, errno, size */
  CHECK(reply.result == 0);
  CHECK(word(&reply, 0) == SFDNSRES_HOST_NOT_FOUND && word(&reply, 1) == 0 && word(&reply, 2) == 0);
  reply = call(dns, 10, request, sizeof(request), &m); /* with options: size, h_errno, errno */
  CHECK(reply.result == 0);
  CHECK(word(&reply, 0) == 0 && word(&reply, 1) == SFDNSRES_HOST_NOT_FOUND && word(&reply, 2) == 0);
  reply = call(dns, 7, request, sizeof(request), &m); /* a name for an address: errno, result */
  CHECK(reply.result == 0 && word(&reply, 0) == 0 && word(&reply, 1) == SFDNSRES_EAI_NONAME);

  m.sends[1] = m.sends[2] = (Test_Ipc_Buffer){scratch, 1, 0}; /* the port and the hints */
  m.send_count = 3;
  reply = call(dns, 6, request, sizeof(request), &m); /* address info: errno, result, size */
  CHECK(reply.result == 0);
  CHECK(word(&reply, 0) == 0 && word(&reply, 1) == SFDNSRES_EAI_NONAME && word(&reply, 2) == 0);
  reply = call(dns, 12, request, sizeof(request), &m); /* with options: size, result, h_errno, errno */
  CHECK(reply.result == 0);
  CHECK(word(&reply, 0) == 0 && word(&reply, 1) == SFDNSRES_EAI_NONAME && word(&reply, 2) == SFDNSRES_HOST_NOT_FOUND &&
        word(&reply, 3) == 0);

  uint8_t after[ANSWER_BYTES];
  CHECK_OK(vmm_read_block(g_emu.vmm, answer, after, sizeof(after)));
  CHECK(memcmp(after, k_untouched, sizeof(after)) == 0);
  CHECK(log_gap_hits(LOG_GAP_NAME_LOOKUP) == 5u);

  /* The codes' texts, cut to a short buffer but still ended; a request's
   * cancel handle. */
  memset(&m, 0, sizeof(m));
  m.receives[0] = (Test_Ipc_Buffer){answer, ANSWER_BYTES, 0};
  m.receive_count = 1;
  const uint32_t host_error = SFDNSRES_HOST_NOT_FOUND, info_error = SFDNSRES_EAI_NONAME;
  CHECK(call(dns, 4, &host_error, sizeof(host_error), &m).result == 0);
  CHECK_OK(vmm_read_block(g_emu.vmm, answer, after, sizeof(after)));
  CHECK(strcmp((const char *)after, "Unknown host") == 0);
  m.receives[0].size = 5;
  CHECK(call(dns, 5, &info_error, sizeof(info_error), &m).result == 0);
  CHECK_OK(vmm_read_block(g_emu.vmm, answer, after, sizeof(after)));
  CHECK(strcmp((const char *)after, "Name") == 0 && after[5] == 'w');
  reply = call(dns, 8, request, sizeof(uint64_t), NULL);
  const int32_t first = word(&reply, 0);
  reply = call(dns, 8, request, sizeof(uint64_t), NULL);
  CHECK(first != 0 && word(&reply, 0) == first + 1);
  CHECK(call(dns, 9, request, sizeof(request), NULL).result == 0);
}

int main(void) {
  ipc_fixture_boot(&g_emu);
  const uint32_t bsd = get_service("bsd:u");

  /* LibraryConfigData (0x20 bytes) + pid placeholder + transfer memory size. */
  uint8_t config[0x30];
  memset(config, 0, sizeof(config));
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.send_pid = true;
  Test_Ipc_Reply reply = call(bsd, BSD_REGISTER_CLIENT, config, sizeof(config), &m);
  CHECK(reply.result == 0);
  CHECK(word(&reply, 0) == 0);

  CHECK(log_gap_hits(LOG_GAP_SOCKET) == 0); /* starting the library is no gap */
  const uint32_t socket_args[3] = {AF_INET_VALUE, SOCK_STREAM_VALUE, 0};
  reply = call(bsd, BSD_SOCKET, socket_args, sizeof(socket_args), NULL);
  CHECK(reply.result == 0);
  CHECK(word(&reply, 0) == -1 && word(&reply, 1) == BSD_ENETDOWN);
  CHECK(log_gap_hits(LOG_GAP_SOCKET) == 1u);

  const uint32_t fd = 3;
  reply = call(bsd, BSD_CLOSE_COMMAND, &fd, sizeof(fd), NULL);
  CHECK(reply.result == 0);
  CHECK(word(&reply, 0) == 0 && word(&reply, 1) == 0);

  test_name_lookup();

  emulator_destroy(&g_emu);
  printf("[network_test] passed\n");
  return 0;
}

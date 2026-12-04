/**
 * Local wireless over real IPC (§20, ldn.h): ldn:u exists (Mario Kart 8
 * Deluxe's Wireless Play stopped in svcBreak without it), its state
 * machine follows Initialize -> OpenAccessPoint -> CreateNetwork ->
 * DestroyNetwork -> Finalize with a state-change event, the hosted
 * network lists this console as node 0, calls out of order fail with
 * BadState, and scans find nothing.
 */
#define CHECK_NAME "ldn_test"
#include "check.h"

#include "hle/services/network/ldn.h"
#include "ipc_fixtures.h"

#include <string.h>

#define CMD_CREATE_SERVICE 0u
#define CMD_GET_STATE 0u
#define CMD_GET_NETWORK_INFO 1u
#define CMD_GET_IPV4 2u
#define CMD_ATTACH_EVENT 100u
#define CMD_SCAN 102u
#define CMD_OPEN_AP 200u
#define CMD_CREATE_NETWORK 202u
#define CMD_DESTROY_NETWORK 204u
#define CMD_SET_ADVERTISE 206u
#define CMD_OPEN_STATION 300u
#define CMD_CLOSE_STATION 301u
#define CMD_CONNECT 302u
#define CMD_INITIALIZE 400u
#define CMD_FINALIZE 401u
#define CREATE_ARGS_BYTES 0x98u
#define CREATE_USER_OFFSET 0x44u
#define CREATE_CONFIG_OFFSET 0x78u
#define TEST_LOCAL_ID 0x0100152000022000ull
#define TEST_SCENE 7u
#define TEST_MAX_NODES 8u
#define TEST_VERSION 3u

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

static uint32_t state(uint32_t ldn) {
  const Test_Ipc_Reply reply = call(ldn, CMD_GET_STATE, NULL, 0, NULL);
  CHECK(reply.result == 0);
  return test_le32(reply.data);
}

static uint32_t simple(uint32_t ldn, uint32_t command) { return call(ldn, command, NULL, 0, NULL).result; }

int main(void) {
  ipc_fixture_boot(&g_emu);
  const uint32_t creator = get_service("ldn:u");
  Test_Ipc_Reply reply = call(creator, CMD_CREATE_SERVICE, NULL, 0, NULL);
  CHECK(reply.result == 0 && reply.move_count == 1);
  const uint32_t ldn = reply.move_handles[0];

  CHECK(state(ldn) == LDN_STATE_NONE);
  CHECK(simple(ldn, CMD_OPEN_AP) == LDN_RESULT_BAD_STATE); /* not initialized */

  reply = call(ldn, CMD_ATTACH_EVENT, NULL, 0, NULL);
  CHECK(reply.result == 0 && reply.copy_count == 1);
  Kernel_Event *event = handle_table_get(&g_emu.process.handles, reply.copy_handles[0], KERNEL_OBJECT_EVENT_READABLE);
  CHECK(event && !event->signaled);

  Test_Ipc_Message pid;
  memset(&pid, 0, sizeof(pid));
  pid.send_pid = true;
  const uint64_t placeholder = 0;
  CHECK(call(ldn, CMD_INITIALIZE, &placeholder, sizeof(placeholder), &pid).result == 0);
  CHECK(state(ldn) == LDN_STATE_INITIALIZED);
  CHECK(event->signaled);
  event->signaled = false;

  /* A station alone: nothing to find, nothing to join. */
  CHECK(simple(ldn, CMD_OPEN_STATION) == 0 && state(ldn) == LDN_STATE_STATION);
  uint8_t scan_args[0x68];
  memset(scan_args, 0, sizeof(scan_args));
  reply = call(ldn, CMD_SCAN, scan_args, sizeof(scan_args), NULL);
  CHECK(reply.result == 0 && test_le32(reply.data) == 0);
  CHECK(simple(ldn, CMD_CONNECT) == LDN_RESULT_CONNECTION_FAILED);
  CHECK(simple(ldn, CMD_CLOSE_STATION) == 0 && state(ldn) == LDN_STATE_INITIALIZED);

  /* Hosting. */
  CHECK(simple(ldn, CMD_CREATE_NETWORK) == LDN_RESULT_BAD_STATE); /* no access point yet */
  CHECK(simple(ldn, CMD_OPEN_AP) == 0 && state(ldn) == LDN_STATE_ACCESS_POINT);
  CHECK(simple(ldn, CMD_GET_IPV4) == LDN_RESULT_BAD_STATE); /* no network yet */
  uint8_t args[CREATE_ARGS_BYTES];
  memset(args, 0, sizeof(args));
  const char user[] = "Player";
  memcpy(args + CREATE_USER_OFFSET, user, sizeof(user));
  Ldn_Network_Config config;
  memset(&config, 0, sizeof(config));
  config.intent.local_communication_id = TEST_LOCAL_ID;
  config.intent.scene_id = TEST_SCENE;
  config.node_count_max = TEST_MAX_NODES;
  config.local_communication_version = TEST_VERSION;
  memcpy(args + CREATE_CONFIG_OFFSET, &config, sizeof(config));
  CHECK(call(ldn, CMD_CREATE_NETWORK, args, sizeof(args), NULL).result == 0);
  CHECK(state(ldn) == LDN_STATE_ACCESS_POINT_CREATED);

  const uint64_t gva = g_emu.process.main_thread_stack.base + 0x2000;
  const uint8_t advertise[4] = {1, 2, 3, 4};
  CHECK_OK(vmm_write_block(g_emu.vmm, gva, advertise, sizeof(advertise)));
  Test_Ipc_Message in = pid;
  in.send_pid = false;
  in.sends[0] = (Test_Ipc_Buffer){gva, sizeof(advertise), 0};
  in.send_count = 1;
  CHECK(call(ldn, CMD_SET_ADVERTISE, NULL, 0, &in).result == 0);

  Test_Ipc_Message out;
  memset(&out, 0, sizeof(out));
  out.receives[0] = (Test_Ipc_Buffer){gva, sizeof(Ldn_Network_Info), 0};
  out.receive_count = 1;
  CHECK(call(ldn, CMD_GET_NETWORK_INFO, NULL, 0, &out).result == 0);
  Ldn_Network_Info info;
  CHECK_OK(vmm_read_block(g_emu.vmm, gva, &info, sizeof(info)));
  CHECK(info.intent.local_communication_id == TEST_LOCAL_ID && info.intent.scene_id == TEST_SCENE);
  CHECK(info.node_count == 1 && info.node_count_max == TEST_MAX_NODES);
  CHECK(info.nodes[0].is_connected && info.nodes[0].node_id == 0);
  CHECK(strcmp(info.nodes[0].user_name, user) == 0);
  CHECK(info.nodes[0].local_communication_version == TEST_VERSION);
  CHECK(info.advertise_data_size == sizeof(advertise) && info.advertise_data[3] == 4);
  CHECK(info.ssid_length > 0 && info.ssid_length < LDN_SSID_BYTES);

  reply = call(ldn, CMD_GET_IPV4, NULL, 0, NULL);
  CHECK(reply.result == 0 && test_le32(reply.data) == info.nodes[0].ipv4);

  CHECK(simple(ldn, CMD_DESTROY_NETWORK) == 0 && state(ldn) == LDN_STATE_ACCESS_POINT);
  CHECK(simple(ldn, CMD_FINALIZE) == 0 && state(ldn) == LDN_STATE_NONE);
  CHECK(event->signaled);

  emulator_destroy(&g_emu);
  printf("[ldn_test] passed\n");
  return 0;
}

/**
 * Local wireless over real IPC (§20, ldn.h): ldn:u exists (Mario Kart 8
 * Deluxe's Wireless Play stopped in svcBreak without it), its state
 * machine follows Initialize -> OpenAccessPoint -> CreateNetwork ->
 * DestroyNetwork -> Finalize with a state-change event, the hosted
 * network lists this console as node 0, calls out of order fail with
 * BadState, and scans find nothing. bsd: opens UDP sockets only while
 * the console is in a network, and one sent to its own address arrives
 * (bsd_udp.h; MK8DX's calls: SO_BROADCAST, Bind :12345, RecvFrom with
 * MSG_DONTWAIT).
 */
#define CHECK_NAME "ldn_test"
#include "check.h"

#include "hle/services/network/ldn.h"
#include "hle/services/network/network.h"
#include "ipc_fixtures.h"

#include <string.h>

#define CMD_CREATE_SERVICE 0u
#define CMD_GET_STATE 0u
#define CMD_GET_NETWORK_INFO 1u
#define CMD_GET_IPV4 2u
#define CMD_GET_SECURITY_PARAMETER 4u
#define CMD_ATTACH_EVENT 100u
#define CMD_SCAN 102u
#define CMD_OPEN_AP 200u
#define CMD_CLOSE_AP 201u
#define CMD_CREATE_NETWORK 202u
#define CMD_CREATE_NETWORK_PRIVATE 203u
#define CMD_DESTROY_NETWORK 204u
#define CMD_SET_ADVERTISE 206u
#define CMD_OPEN_STATION 300u
#define CMD_CLOSE_STATION 301u
#define CMD_CONNECT 302u
#define CMD_CONNECT_PRIVATE 303u
#define CMD_INITIALIZE 400u
#define CMD_FINALIZE 401u
#define CREATE_ARGS_BYTES 0x98u
#define CREATE_PRIVATE_BYTES 0xB8u
#define CONNECT_PRIVATE_BYTES 0xC0u
#define PRIVATE_PARAMETER_OFFSET 0x44u
#define PRIVATE_USER_OFFSET 0x64u
#define CREATE_PRIVATE_CONFIG_OFFSET 0x98u
#define CONNECT_PRIVATE_VERSION_OFFSET 0x94u
#define CONNECT_PRIVATE_CONFIG_OFFSET 0xA0u
#define CREATE_USER_OFFSET 0x44u
#define CREATE_CONFIG_OFFSET 0x78u
#define TEST_LOCAL_ID 0x0100152000022000ull
#define TEST_SCENE 7u
#define TEST_MAX_NODES 8u
#define TEST_VERSION 3u
#define BSD_SOCKET_CMD 2u
#define BSD_RECV_FROM_CMD 9u
#define BSD_SEND_TO_CMD 11u
#define BSD_BIND_CMD 13u
#define BSD_SET_SOCK_OPT_CMD 21u
#define BSD_CLOSE_CMD 26u
#define BSD_ENETDOWN_VALUE 100 /* Linux numbering */
#define BSD_EAGAIN_VALUE 11 /* Linux numbering (bsd_udp.h) */
#define TEST_PORT 12345u
#define JOIN_BODY_BYTES 38u /* ldn_net.h: u8 node, u8, u16 version, char user_name[0x21], u8 pad */
#define JOIN_NAME_OFFSET 4u
#define STATION_ID 0x42u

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

static int32_t word(const Test_Ipc_Reply *reply, uint32_t index) {
  int32_t v = 0;
  memcpy(&v, reply->data + index * sizeof(v), sizeof(v));
  return v;
}

static const uint32_t k_udp_socket[3] = {2, 2, 17}; /* AF_INET, SOCK_DGRAM, IPPROTO_UDP */

/* A UDP socket's round trip to this console's own address. */
static void udp_round_trip(uint32_t bsd, uint32_t own_ip) {
  Test_Ipc_Reply reply = call(bsd, BSD_SOCKET_CMD, k_udp_socket, sizeof(k_udp_socket), NULL);
  const int32_t fd = word(&reply, 0);
  CHECK(reply.result == 0 && fd >= 3 && word(&reply, 1) == 0);

  const uint64_t base = g_emu.process.main_thread_stack.base + 0x3000;
  const uint64_t opt_gva = base, addr_gva = base + 0x10, data_gva = base + 0x20, out_gva = base + 0x100,
                 from_gva = base + 0x200;
  const uint32_t on = 1;
  CHECK_OK(vmm_write_block(g_emu.vmm, opt_gva, &on, sizeof(on)));
  Test_Ipc_Message m;
  memset(&m, 0, sizeof(m));
  m.sends[0] = (Test_Ipc_Buffer){opt_gva, sizeof(on), 0};
  m.send_count = 1;
  const uint32_t opt_args[3] = {(uint32_t)fd, 0xFFFF, 0x20}; /* SOL_SOCKET, SO_BROADCAST */
  reply = call(bsd, BSD_SET_SOCK_OPT_CMD, opt_args, sizeof(opt_args), &m);
  CHECK(word(&reply, 0) == 0);

  const uint8_t any[16] = {16, 2, TEST_PORT >> 8, TEST_PORT & 0xFF};
  CHECK_OK(vmm_write_block(g_emu.vmm, addr_gva, any, sizeof(any)));
  m.sends[0] = (Test_Ipc_Buffer){addr_gva, sizeof(any), 0};
  reply = call(bsd, BSD_BIND_CMD, &fd, sizeof(fd), &m);
  CHECK(word(&reply, 0) == 0 && word(&reply, 1) == 0);

  const uint8_t to[16] = {16, 2, TEST_PORT >> 8, TEST_PORT & 0xFF, (uint8_t)(own_ip >> 24), (uint8_t)(own_ip >> 16),
                          (uint8_t)(own_ip >> 8), (uint8_t)own_ip};
  const char payload[] = "kart";
  CHECK_OK(vmm_write_block(g_emu.vmm, addr_gva, to, sizeof(to)));
  CHECK_OK(vmm_write_block(g_emu.vmm, data_gva, payload, sizeof(payload)));
  m.sends[0] = (Test_Ipc_Buffer){data_gva, sizeof(payload), 0};
  m.sends[1] = (Test_Ipc_Buffer){addr_gva, sizeof(to), 0};
  m.send_count = 2;
  const uint32_t send_args[2] = {(uint32_t)fd, 0};
  reply = call(bsd, BSD_SEND_TO_CMD, send_args, sizeof(send_args), &m);
  CHECK(word(&reply, 0) == (int32_t)sizeof(payload));

  Test_Ipc_Message r;
  memset(&r, 0, sizeof(r));
  r.receives[0] = (Test_Ipc_Buffer){out_gva, 1472, 0};
  r.receives[1] = (Test_Ipc_Buffer){from_gva, 16, 0};
  r.receive_count = 2;
  const uint32_t recv_args[2] = {(uint32_t)fd, 0x80}; /* MSG_DONTWAIT */
  reply = call(bsd, BSD_RECV_FROM_CMD, recv_args, sizeof(recv_args), &r);
  CHECK(word(&reply, 0) == (int32_t)sizeof(payload) && word(&reply, 2) == 16);
  char got[sizeof(payload)];
  uint8_t from[16];
  CHECK_OK(vmm_read_block(g_emu.vmm, out_gva, got, sizeof(got)));
  CHECK_OK(vmm_read_block(g_emu.vmm, from_gva, from, sizeof(from)));
  CHECK(memcmp(got, payload, sizeof(payload)) == 0);
  CHECK(from[1] == 2 && from[2] == (TEST_PORT >> 8) && from[7] == (uint8_t)own_ip);
  reply = call(bsd, BSD_RECV_FROM_CMD, recv_args, sizeof(recv_args), &r);
  CHECK(word(&reply, 0) == -1 && word(&reply, 1) == BSD_EAGAIN_VALUE);

  reply = call(bsd, BSD_CLOSE_CMD, &fd, sizeof(fd), NULL);
  CHECK(word(&reply, 0) == 0 && word(&reply, 1) == 0);
}

/* The host left: one of the others hosts under the session id they all
 * derive from the old one, the rest join it by that id. Read with the
 * plain commands' layouts, the first advertised a session nobody looked for
 * and the second always failed. */
static void private_session(uint32_t ldn, const Ldn_Network_Config *config) {
  Ldn_Security_Parameter parameter;
  for (uint32_t i = 0; i < sizeof(parameter.data); i++) {
    parameter.data[i] = (uint8_t)(0xA0u + i);
    parameter.session_id[i] = (uint8_t)(0x10u + i);
  }
  uint8_t args[CREATE_PRIVATE_BYTES];
  memset(args, 0, sizeof(args));
  memcpy(args + PRIVATE_PARAMETER_OFFSET, &parameter, sizeof(parameter));
  memcpy(args + PRIVATE_USER_OFFSET, "Heir", 5);
  memcpy(args + CREATE_PRIVATE_CONFIG_OFFSET, config, sizeof(*config));
  CHECK(call(ldn, CMD_CREATE_NETWORK_PRIVATE, args, sizeof(args), NULL).result == 0);
  CHECK(state(ldn) == LDN_STATE_ACCESS_POINT_CREATED);
  const Ldn_Network_Info hosted = g_emu.network.ldn.net.network;
  CHECK(memcmp(hosted.session_id, parameter.session_id, sizeof(hosted.session_id)) == 0);
  CHECK(hosted.intent.local_communication_id == TEST_LOCAL_ID && hosted.intent.scene_id == TEST_SCENE);
  CHECK(strcmp(hosted.nodes[0].user_name, "Heir") == 0 && hosted.node_count_max == TEST_MAX_NODES);
  const Test_Ipc_Reply again = call(ldn, CMD_GET_SECURITY_PARAMETER, NULL, 0, NULL);
  CHECK(again.result == 0 && memcmp(again.data, &parameter, sizeof(parameter)) == 0);
  CHECK(simple(ldn, CMD_DESTROY_NETWORK) == 0 && simple(ldn, CMD_CLOSE_AP) == 0);

  g_emu.scheduler.ticks += LDN_NET_ADVERTISE_TICKS; /* a console is never at tick 0 */
  /* As one of the rest: not heard yet, then advertised by console STATION_ID. */
  CHECK(simple(ldn, CMD_OPEN_STATION) == 0);
  uint8_t join[CONNECT_PRIVATE_BYTES];
  memset(join, 0, sizeof(join));
  memcpy(join + PRIVATE_PARAMETER_OFFSET, &parameter, sizeof(parameter));
  memcpy(join + PRIVATE_USER_OFFSET, "Bee", 4);
  join[CONNECT_PRIVATE_VERSION_OFFSET] = TEST_VERSION;
  memcpy(join + CONNECT_PRIVATE_CONFIG_OFFSET, config, sizeof(*config));
  CHECK(call(ldn, CMD_CONNECT_PRIVATE, join, sizeof(join), NULL).result == LDN_RESULT_NETWORK_NOT_FOUND);
  CHECK(state(ldn) == LDN_STATE_STATION);
  static uint8_t message[LDN_NET_MESSAGE_MAX];
  memset(message, 0, sizeof(message));
  message[0] = LDN_MSG_ADVERTISE;
  message[1] = LDN_NET_VERSION;
  message[4] = STATION_ID;
  memcpy(message + LDN_NET_HEADER_BYTES, &hosted, sizeof(hosted));
  CHECK(net_ring_write(g_emu.network.rx, 0, message, sizeof(message)));
  CHECK(call(ldn, CMD_CONNECT_PRIVATE, join, sizeof(join), NULL).result == 0);
  CHECK(state(ldn) == LDN_STATE_STATION_CONNECTED);
  const Ldn_Node_Info *self = &g_emu.network.ldn.net.network.nodes[1];
  CHECK(self->is_connected && strcmp(self->user_name, "Bee") == 0 && self->local_communication_version == TEST_VERSION);
  CHECK(simple(ldn, CMD_CLOSE_STATION) == 0 && simple(ldn, CMD_OPEN_AP) == 0);
}

int main(void) {
  ipc_fixture_boot(&g_emu);
  const uint32_t creator = get_service("ldn:u");
  Test_Ipc_Reply reply = call(creator, CMD_CREATE_SERVICE, NULL, 0, NULL);
  CHECK(reply.result == 0 && reply.move_count == 1);
  const uint32_t ldn = reply.move_handles[0];

  CHECK(state(ldn) == LDN_STATE_NONE);
  CHECK(simple(ldn, CMD_OPEN_AP) == LDN_RESULT_BAD_STATE); /* not initialized */

  /* No network: UDP sockets stay offline, as every socket was. */
  const uint32_t bsd = get_service("bsd:u");
  reply = call(bsd, BSD_SOCKET_CMD, k_udp_socket, sizeof(k_udp_socket), NULL);
  CHECK(word(&reply, 0) == -1 && word(&reply, 1) == BSD_ENETDOWN_VALUE);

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
  /* Connect to a network nobody advertised: SecurityConfig, UserConfig,
   * version, option; the NetworkInfo in a buffer. */
  uint8_t connect_args[0x7C];
  memset(connect_args, 0, sizeof(connect_args));
  const uint64_t unknown_gva = g_emu.process.main_thread_stack.base + 0x4000;
  static const Ldn_Network_Info k_unknown;
  CHECK_OK(vmm_write_block(g_emu.vmm, unknown_gva, &k_unknown, sizeof(k_unknown)));
  Test_Ipc_Message cm;
  memset(&cm, 0, sizeof(cm));
  cm.sends[0] = (Test_Ipc_Buffer){unknown_gva, sizeof(k_unknown), 0};
  cm.send_count = 1;
  CHECK(call(ldn, CMD_CONNECT, connect_args, sizeof(connect_args), &cm).result == LDN_RESULT_CONNECTION_FAILED);
  CHECK(state(ldn) == LDN_STATE_STATION);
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
  udp_round_trip(bsd, info.nodes[0].ipv4);

  /* Stations join through the network region while the guest waits on
   * the state event (MK8DX's host does): a socket call applies the first
   * JOIN and signals the event, the emulator's device update the second. */
  event->signaled = false;
  uint8_t join[LDN_NET_HEADER_BYTES + JOIN_BODY_BYTES];
  memset(join, 0, sizeof(join));
  join[0] = LDN_MSG_JOIN;
  join[1] = LDN_NET_VERSION;
  join[4] = STATION_ID; /* the sender's console id */
  join[LDN_NET_HEADER_BYTES] = 1; /* the node it takes */
  memcpy(join + LDN_NET_HEADER_BYTES + JOIN_NAME_OFFSET, "Bee", 4);
  CHECK(net_ring_write(g_emu.network.rx, 0, join, sizeof(join)));
  const uint32_t no_socket = 99;
  (void)call(bsd, BSD_CLOSE_CMD, &no_socket, sizeof(no_socket), NULL);
  CHECK(event->signaled && g_emu.network.ldn.net.network.node_count == 2);
  event->signaled = false;
  join[4] = STATION_ID + 1u;
  join[LDN_NET_HEADER_BYTES] = 2;
  CHECK(net_ring_write(g_emu.network.rx, 0, join, sizeof(join)));
  network_update(&g_emu.network, &g_emu.hle, g_emu.scheduler.ticks + NETWORK_POLL_TICKS);
  CHECK(event->signaled && g_emu.network.ldn.net.network.node_count == 3);

  CHECK(simple(ldn, CMD_DESTROY_NETWORK) == 0 && state(ldn) == LDN_STATE_ACCESS_POINT);
  private_session(ldn, &config);
  CHECK(simple(ldn, CMD_FINALIZE) == 0 && state(ldn) == LDN_STATE_NONE);
  CHECK(event->signaled);

  emulator_destroy(&g_emu);
  printf("[ldn_test] passed\n");
  return 0;
}

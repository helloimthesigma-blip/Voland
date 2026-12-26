/**
 * The network region's rings (net_ring.h): records round-trip in order
 * with their address; a record that does not fit before the end is
 * preceded by a PAD and starts again at the beginning; a full ring drops
 * and counts; positions keep growing past 2^16 laps. Then a console's
 * pump through an attached region: its messages appear in TX, and what
 * the page writes to RX reaches its sockets.
 */
#define CHECK_NAME "net_ring_test"
#include "check.h"

#include "hle/services/network/net_ring.h"
#include "hle/services/network/network.h"

#include <string.h>

#define ROUNDS 20000u
#define BIG 1000u
#define TO_NODE 0xA9FE0102u
#define GAME_PORT 12345u
#define NOW 1000u

static uint8_t g_region[NET_REGION_BYTES];
static Network_State g_net;

static uint32_t rd32(const uint8_t *p) {
  uint32_t v = 0;
  memcpy(&v, p, sizeof(v));
  return v;
}

int main(void) {
  Net_Ring ring = {g_region};
  net_ring_reset(ring);
  uint8_t out[BIG], in[BIG];
  uint32_t to = 0;
  CHECK(net_ring_read(ring, &to, out, sizeof(out)) == 0);

  /* In order, with addresses. */
  CHECK(net_ring_write(ring, 7, "abc", 3) && net_ring_write(ring, 9, "defgh", 5));
  CHECK(net_ring_read(ring, &to, out, sizeof(out)) == 3 && to == 7 && !memcmp(out, "abc", 3));
  CHECK(net_ring_read(ring, &to, out, sizeof(out)) == 5 && to == 9 && !memcmp(out, "defgh", 5));
  CHECK(net_ring_read(ring, &to, out, sizeof(out)) == 0);

  /* Full: drops and counts; reading frees room. */
  memset(in, 0x5A, sizeof(in));
  uint32_t written = 0;
  while (net_ring_write(ring, 1, in, sizeof(in))) written++;
  const uint32_t record = (NET_RING_RECORD_HEADER + BIG + NET_RING_ALIGN - 1u) / NET_RING_ALIGN * NET_RING_ALIGN;
  const uint32_t used = rd32(g_region + NET_RING_OFF_WRITE) - rd32(g_region + NET_RING_OFF_READ);
  CHECK(written * record == used && NET_RING_BYTES - used < 2u * record); /* no room for one more (and its pad) */
  CHECK(rd32(g_region + NET_RING_OFF_DROPPED) == 1);
  CHECK(net_ring_read(ring, &to, out, sizeof(out)) == BIG);
  CHECK(net_ring_write(ring, 1, in, sizeof(in)));
  while (net_ring_read(ring, &to, out, sizeof(out))) {}

  /* Many laps of odd sizes: every record intact, wrapping through PADs. */
  for (uint32_t i = 0; i < ROUNDS; i++) {
    const uint32_t n = 1u + (i * 37u) % BIG;
    for (uint32_t k = 0; k < n; k++) in[k] = (uint8_t)(i + k);
    CHECK(net_ring_write(ring, i, in, n));
    CHECK(net_ring_read(ring, &to, out, sizeof(out)) == n && to == i && !memcmp(in, out, n));
  }
  CHECK(rd32(g_region + NET_RING_OFF_WRITE) == rd32(g_region + NET_RING_OFF_READ));
  CHECK(rd32(g_region + NET_RING_OFF_WRITE) > NET_RING_BYTES * 100u);

  /* A console's pump through an attached region. */
  network_init(&g_net);
  network_attach_region(&g_net, g_region, true);
  Ldn_Network_Info n;
  memset(&n, 0, sizeof(n));
  n.node_count_max = LDN_NODES_MAX;
  n.nodes[0].ipv4 = ldn_net_node_ip(0);
  n.nodes[0].is_connected = 1;
  ldn_net_host(&g_net.ldn.net, &n, NOW);
  g_net.ldn.status = LDN_STATE_ACCESS_POINT_CREATED;
  network_pump(&g_net, NOW);
  Net_Ring tx = {g_region + NET_RING_TX_OFFSET}, rx = {g_region + NET_RING_RX_OFFSET};
  uint8_t message[LDN_NET_MESSAGE_MAX];
  CHECK(net_ring_read(tx, &to, message, sizeof(message)) == LDN_NET_MESSAGE_MAX && to == LDN_NET_TO_ALL);
  CHECK(message[0] == LDN_MSG_ADVERTISE);
  CHECK(network_link_take(&g_net, &to, message, sizeof(message)) == 0); /* the ring took it */

  uint32_t err = 0;
  const int32_t fd = bsd_udp_socket(&g_net.udp, &err);
  CHECK(bsd_udp_bind(&g_net.udp, fd, GAME_PORT, &err) == 0);
  /* DATA from node 1, as the page would write it. */
  uint8_t data[LDN_NET_HEADER_BYTES + LDN_NET_DATA_HEADER_BYTES + 4];
  memset(data, 0, sizeof(data));
  data[0] = LDN_MSG_DATA;
  data[1] = LDN_NET_VERSION;
  data[4] = 0x42; /* another console's id */
  const uint32_t src = TO_NODE, dst = ldn_net_node_ip(0);
  const uint16_t ports[3] = {GAME_PORT, GAME_PORT, 4};
  memcpy(data + LDN_NET_HEADER_BYTES, &src, 4);
  memcpy(data + LDN_NET_HEADER_BYTES + 4, &dst, 4);
  memcpy(data + LDN_NET_HEADER_BYTES + 8, ports, sizeof(ports));
  memcpy(data + LDN_NET_HEADER_BYTES + LDN_NET_DATA_HEADER_BYTES, "race", 4);
  CHECK(net_ring_write(rx, 0, data, sizeof(data)));
  network_pump(&g_net, NOW);
  uint32_t from = 0;
  uint16_t port = 0;
  CHECK(bsd_udp_recvfrom(&g_net.udp, fd, BSD_MSG_DONTWAIT, out, sizeof(out), &from, &port, &err) == 4);
  CHECK(!memcmp(out, "race", 4) && from == TO_NODE && port == GAME_PORT);

  /* A game that leaves its room and ends at once: the message goes out. */
  uint32_t left = 0, bytes = 0;
  while (net_ring_read(ring, &to, out, sizeof(out)) != 0) {}
  g_net.ldn.net.role = LDN_NET_JOINED;
  ldn_net_leave(&g_net.ldn.net);
  CHECK(g_net.ldn.net.role == LDN_NET_IDLE);
  network_process_ended(&g_net, NOW);
  while ((bytes = net_ring_read(ring, &to, out, sizeof(out))) != 0) left += out[0] == LDN_MSG_LEAVE;
  CHECK(left == 1u);

  printf("[net_ring_test] passed\n");
  return 0;
}

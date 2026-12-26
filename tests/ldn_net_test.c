/**
 * Wireless play between consoles (ldn_net.h, network.h's link): three
 * Network_States joined by an in-test transport that does what WebRTC
 * will - a message for LDN_NET_TO_ALL reaches every other console, one
 * for an address reaches the console holding it.
 *
 * A hosts; B hears the advertisement, scans it, joins as node 1 and gets
 * the host's node list; UDP datagrams go both ways (unicast and
 * broadcast); C, joining from an advertisement older than B's join,
 * claims the same node and is rejected; B leaves and A's list drops it;
 * A ends the network and old scan results expire.
 */
#define CHECK_NAME "ldn_net_test"
#include "check.h"

#include "hle/services/network/network.h"

#include <string.h>

#define CONSOLES 3u
#define ID_A 0xA11CEull
#define ID_B 0xB0Bull
#define ID_C 0xCull
#define MK8_LOCAL_ID 0x0100152000022000ull
#define GAME_PORT 12345u
#define MAX_NODES 8u
#define START 1000u

static Network_State g_consoles[CONSOLES];
static uint8_t g_message[LDN_NET_MESSAGE_MAX + BSD_UDP_PAYLOAD_MAX];

/* Moves every queued message to where it is addressed, answers too,
 * until none is left. Returns how many. */
static uint32_t carry(uint64_t now) {
  uint32_t moved = 0, before = UINT32_MAX;
  while (before != moved) {
    before = moved;
    for (uint32_t from = 0; from < CONSOLES; from++) {
      network_pump(&g_consoles[from], now);
      uint32_t to = 0, n = 0;
      while ((n = network_link_take(&g_consoles[from], &to, g_message, sizeof(g_message))) != 0) {
        moved++;
        for (uint32_t i = 0; i < CONSOLES; i++) {
          if (i == from) continue;
          if (to == LDN_NET_TO_ALL || ldn_net_own_ip(&g_consoles[i].ldn.net) == to)
            network_link_deliver(&g_consoles[i], g_message, n, now);
        }
      }
    }
  }
  return moved;
}

static void host(Network_State *s, uint64_t now) {
  Ldn_Network_Info n;
  memset(&n, 0, sizeof(n));
  n.intent.local_communication_id = MK8_LOCAL_ID;
  n.session_id[0] = 0x5E;
  n.node_count_max = MAX_NODES;
  n.node_count = 1;
  n.nodes[0].ipv4 = ldn_net_node_ip(0);
  n.nodes[0].is_connected = 1;
  memcpy(n.nodes[0].user_name, "Host", 5);
  ldn_net_host(&s->ldn.net, &n, now);
  s->ldn.status = LDN_STATE_ACCESS_POINT_CREATED; /* what CreateNetwork sets */
}

static bool join(Network_State *s, const char *name, uint64_t now) {
  Ldn_Network_Info found[LDN_NET_SCAN_MAX];
  if (ldn_net_scan(&s->ldn.net, MK8_LOCAL_ID, now, found, LDN_NET_SCAN_MAX) != 1) return false;
  if (!ldn_net_join(&s->ldn.net, &found[0], name, 1, now)) return false;
  s->ldn.status = LDN_STATE_STATION_CONNECTED; /* what Connect sets */
  return true;
}

static int32_t game_socket(Network_State *s) {
  uint32_t err = 0;
  const int32_t fd = bsd_udp_socket(&s->udp, &err);
  CHECK(fd >= 0 && bsd_udp_bind(&s->udp, fd, GAME_PORT, &err) == 0);
  return fd;
}

static int32_t send_to(Network_State *s, int32_t fd, uint32_t dst, const void *data, uint32_t bytes) {
  uint32_t own = 0, mask = 0, err = 0;
  CHECK(ldn_address(&s->ldn, &own, &mask));
  (void)mask;
  return bsd_udp_sendto(&s->udp, fd, own, dst, GAME_PORT, data, bytes, &err);
}

int main(void) {
  Network_State *a = &g_consoles[0], *b = &g_consoles[1], *c = &g_consoles[2];
  network_init(a);
  network_init(b);
  network_init(c);
  network_set_console_id(a, ID_A);
  network_set_console_id(b, ID_B);
  network_set_console_id(c, ID_C);
  uint64_t now = START;

  /* A hosts; B and C hear it. */
  host(a, now);
  CHECK(carry(now) == 1);
  Ldn_Network_Info found[LDN_NET_SCAN_MAX];
  CHECK(ldn_net_scan(&b->ldn.net, MK8_LOCAL_ID, now, found, LDN_NET_SCAN_MAX) == 1);
  CHECK(found[0].node_count == 1 && found[0].nodes[0].is_connected);
  CHECK(ldn_net_scan(&b->ldn.net, MK8_LOCAL_ID + 1u, now, found, LDN_NET_SCAN_MAX) == 0); /* another game's */
  CHECK(ldn_net_scan(&a->ldn.net, 0, now, found, LDN_NET_SCAN_MAX) == 0);                /* not its own */

  /* B joins as node 1: its address at once, the host's list after one round trip. */
  CHECK(join(b, "Bee", now));
  CHECK(ldn_net_own_ip(&b->ldn.net) == ldn_net_node_ip(1));
  CHECK(carry(now) >= 2); /* JOIN, then the host's NETWORK */
  CHECK(a->ldn.net.network.node_count == 2 && a->ldn.net.network.nodes[1].is_connected);
  CHECK(!strcmp(a->ldn.net.network.nodes[1].user_name, "Bee"));
  CHECK(a->ldn.net.node_updates[1] == LDN_NODE_CONNECTED && a->ldn.net.changed);
  CHECK(b->ldn.net.network.node_count == 2 && !strcmp(b->ldn.net.network.nodes[0].user_name, "Host"));

  /* UDP: unicast both ways, then a broadcast. */
  const int32_t fa = game_socket(a), fb = game_socket(b);
  const char ping[] = "ping", pong[] = "pong";
  CHECK(send_to(a, fa, ldn_net_node_ip(1), ping, sizeof(ping)) == (int32_t)sizeof(ping));
  (void)carry(now);
  uint8_t buf[BSD_UDP_PAYLOAD_MAX];
  uint32_t src = 0, err = 0;
  uint16_t port = 0;
  CHECK(bsd_udp_recvfrom(&b->udp, fb, BSD_MSG_DONTWAIT, buf, sizeof(buf), &src, &port, &err) == (int32_t)sizeof(ping));
  CHECK(!memcmp(buf, ping, sizeof(ping)) && src == ldn_net_node_ip(0) && port == GAME_PORT);
  CHECK(send_to(b, fb, ldn_net_node_ip(0), pong, sizeof(pong)) > 0);
  (void)carry(now);
  CHECK(bsd_udp_recvfrom(&a->udp, fa, BSD_MSG_DONTWAIT, buf, sizeof(buf), &src, &port, &err) == (int32_t)sizeof(pong));
  CHECK(src == ldn_net_node_ip(1));
  CHECK(send_to(b, fb, BSD_IPV4_BROADCAST, ping, sizeof(ping)) > 0);
  (void)carry(now);
  CHECK(bsd_udp_readable(&a->udp, fa));
  CHECK(!bsd_udp_readable(&b->udp, fb)); /* not back to the sender */
  CHECK(bsd_udp_recvfrom(&a->udp, fa, BSD_MSG_DONTWAIT, buf, sizeof(buf), &src, &port, &err) > 0);

  /* C joins from an advertisement from before B joined: same node, rejected. */
  Ldn_Network_Info stale = found[0];
  CHECK(ldn_net_scan(&c->ldn.net, MK8_LOCAL_ID, now, &stale, 1) == 1);
  stale.nodes[1].is_connected = 0;
  stale.node_count = 1;
  c->ldn.net.found[0] = stale; /* as if B's join had not been heard yet */
  CHECK(join(c, "Sea", now) && c->ldn.net.own_node == 1);
  (void)carry(now);
  CHECK(c->ldn.net.role == LDN_NET_IDLE && c->ldn.net.disconnect_reason == LDN_DISCONNECT_REJECTED);
  CHECK(a->ldn.net.network.node_count == 2 && a->ldn.net.node_console[1] == ID_B);
  /* With the next advertisement's list it takes node 2. */
  c->ldn.status = LDN_STATE_STATION;
  now += LDN_NET_ADVERTISE_TICKS;
  (void)carry(now);
  CHECK(join(c, "Sea", now) && c->ldn.net.own_node == 2);
  (void)carry(now);
  CHECK(a->ldn.net.network.node_count == 3 && b->ldn.net.network.node_count == 3);
  CHECK(b->ldn.net.node_updates[2] == LDN_NODE_CONNECTED);

  /* B leaves. */
  ldn_net_leave(&b->ldn.net);
  b->ldn.status = LDN_STATE_STATION;
  (void)carry(now);
  CHECK(a->ldn.net.network.node_count == 2 && !a->ldn.net.network.nodes[1].is_connected);
  CHECK(a->ldn.net.node_updates[1] == (LDN_NODE_CONNECTED | LDN_NODE_DISCONNECTED));
  CHECK(c->ldn.net.network.node_count == 2);

  /* A re-advertises each second; then ends the network: C is dropped. */
  now += LDN_NET_ADVERTISE_TICKS;
  CHECK(carry(now) == 1);
  CHECK(carry(now) == 0);
  ldn_net_leave(&a->ldn.net);
  (void)carry(now);
  CHECK(c->ldn.net.role == LDN_NET_IDLE && c->ldn.net.disconnect_reason == LDN_DISCONNECT_DESTROYED_BY_USER);
  CHECK(ldn_net_scan(&b->ldn.net, MK8_LOCAL_ID, now, found, LDN_NET_SCAN_MAX) == 0); /* gone with LEAVE */

  /* A scan result ages out when its host goes quiet. */
  host(a, now);
  (void)carry(now);
  CHECK(ldn_net_scan(&b->ldn.net, MK8_LOCAL_ID, now, found, LDN_NET_SCAN_MAX) == 1);
  CHECK(ldn_net_scan(&b->ldn.net, MK8_LOCAL_ID, now + LDN_NET_FOUND_TICKS + 1u, found, LDN_NET_SCAN_MAX) == 0);

  /* B's LEAVE is lost and it joins again: one place, not two. Then its game
   * is closed, and A hears of it. */
  b->ldn.status = LDN_STATE_STATION;
  CHECK(join(b, "Bee", now) && b->ldn.net.own_node == 1);
  (void)carry(now);
  network_init(b);
  network_set_console_id(b, ID_B);
  now += LDN_NET_ADVERTISE_TICKS;
  (void)carry(now);
  CHECK(join(b, "Bee", now) && b->ldn.net.own_node == 2);
  (void)carry(now);
  CHECK(a->ldn.net.network.node_count == 2 && !a->ldn.net.network.nodes[1].is_connected && a->ldn.net.node_console[2] == ID_B);
  CHECK(a->ldn.net.node_updates[1] & LDN_NODE_DISCONNECTED);
  network_process_ended(b, now);
  (void)carry(now);
  CHECK(b->ldn.net.role == LDN_NET_IDLE);
  CHECK(a->ldn.net.network.node_count == 1 && !a->ldn.net.network.nodes[2].is_connected);
  network_process_ended(b, now); /* in no room: nobody to tell */
  CHECK(carry(now) == 0);

  /* Save states around a room. B in it, a state of now: nothing happens. */
  static Network_State state, before;
  CHECK(join(b, "Bee", now) && b->ldn.net.own_node == 1);
  (void)carry(now);
  b->ldn.net.changed = false;
  state = before = *b;
  network_state_loaded(&state, &before, now);
  CHECK(state.ldn.net.role == LDN_NET_JOINED && !state.ldn.net.changed && before.ldn.net.role == LDN_NET_JOINED);
  /* B loads a state of before it joined: A hears that it left. */
  network_init(&state);
  network_set_console_id(&state, ID_B);
  network_state_loaded(&state, b, now);
  (void)carry(now);
  CHECK(state.ldn.net.role == LDN_NET_IDLE && a->ldn.net.network.node_count == 1);
  /* B, in no room, loads the state of the room: it is over for its game. */
  state = before;
  network_state_loaded(&state, b, now);
  CHECK(state.ldn.net.role == LDN_NET_IDLE && state.ldn.net.changed && state.ldn.net.own_node == -1);
  /* The host loads a state of the time B was in, then of before it came. */
  now += LDN_NET_ADVERTISE_TICKS;
  (void)carry(now);
  static Network_State alone;
  alone = *a;
  CHECK(join(b, "Bee", now));
  (void)carry(now);
  CHECK(a->ldn.net.network.node_count == 2);
  state = *a;
  before = alone;
  network_state_loaded(&state, &before, now);
  CHECK(state.ldn.net.role == LDN_NET_HOSTING && state.ldn.net.network.node_count == 1 && state.ldn.net.changed);
  CHECK(!state.ldn.net.network.nodes[1].is_connected && state.ldn.net.network.nodes[0].is_connected);
  network_state_loaded(&alone, a, now);
  (void)carry(now);
  CHECK(alone.ldn.net.role == LDN_NET_HOSTING && b->ldn.net.role == LDN_NET_IDLE);

  printf("[ldn_net_test] passed\n");
  return 0;
}

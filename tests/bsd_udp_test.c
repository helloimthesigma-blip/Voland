/**
 * Wireless-play UDP sockets (bsd_udp.h), two consoles wired back to back:
 * what one sends to the other's address leaves through its outbound
 * queue and arrives on the other's socket bound to that port; sends to
 * its own address and broadcasts reach its own sockets; empty receives
 * answer EAGAIN; queues are bounded and slots are reused.
 */
#define CHECK_NAME "bsd_udp_test"
#include "check.h"

#include "hle/services/network/bsd_udp.h"

#include <string.h>

#define IP_A 0xA9FE0101u /* 169.254.1.1 */
#define IP_B 0xA9FE0102u
#define MASK 0xFFFFFF00u
#define SUBNET_BROADCAST 0xA9FE01FFu
#define GAME_PORT 12345u
#define ROUNDS 1000u

static Bsd_Udp g_a, g_b;

/* Carries every outbound datagram of `from` to `to`. */
static uint32_t pump(Bsd_Udp *from, Bsd_Udp *to) {
  Bsd_Datagram d;
  uint32_t n = 0;
  while (bsd_udp_take_outbound(from, &d)) {
    (void)bsd_udp_deliver(to, &d);
    n++;
  }
  return n;
}

static int32_t bound_socket(Bsd_Udp *u, uint16_t port) {
  uint32_t err = 0;
  const int32_t fd = bsd_udp_socket(u, &err);
  CHECK(fd >= (int32_t)BSD_UDP_FD_FIRST && err == 0);
  CHECK(bsd_udp_bind(u, fd, port, &err) == 0 && err == 0);
  return fd;
}

int main(void) {
  bsd_udp_init(&g_a);
  bsd_udp_init(&g_b);
  const int32_t a = bound_socket(&g_a, GAME_PORT), b = bound_socket(&g_b, GAME_PORT);
  uint32_t err = 0, src = 0;
  uint16_t port = 0;
  uint8_t buf[BSD_UDP_PAYLOAD_MAX];

  /* Nothing yet. */
  CHECK(bsd_udp_recvfrom(&g_b, b, BSD_MSG_DONTWAIT, buf, sizeof(buf), &src, &port, &err) == -1 && err == BSD_EAGAIN);
  CHECK(!bsd_udp_readable(&g_b, b));

  /* A -> B. */
  const char hello[] = "hello";
  CHECK(bsd_udp_sendto(&g_a, a, IP_A, MASK, IP_B, GAME_PORT, hello, sizeof(hello), &err) == (int32_t)sizeof(hello));
  CHECK(!bsd_udp_readable(&g_a, a)); /* not to itself */
  CHECK(pump(&g_a, &g_b) == 1);
  CHECK(bsd_udp_readable(&g_b, b));
  CHECK(bsd_udp_recvfrom(&g_b, b, 0, buf, sizeof(buf), &src, &port, &err) == (int32_t)sizeof(hello));
  CHECK(memcmp(buf, hello, sizeof(hello)) == 0 && src == IP_A && port == GAME_PORT);

  /* Truncated to the receiver's buffer, as UDP does. */
  CHECK(bsd_udp_sendto(&g_b, b, IP_B, MASK, IP_A, GAME_PORT, hello, sizeof(hello), &err) > 0);
  CHECK(pump(&g_b, &g_a) == 1);
  CHECK(bsd_udp_recvfrom(&g_a, a, 0, buf, 2, &src, &port, &err) == 2 && src == IP_B);

  /* Broadcasts reach this console's own socket and go out too. */
  CHECK(bsd_udp_sendto(&g_a, a, IP_A, MASK, SUBNET_BROADCAST, GAME_PORT, hello, sizeof(hello), &err) > 0);
  CHECK(bsd_udp_readable(&g_a, a));
  CHECK(pump(&g_a, &g_b) == 1 && bsd_udp_readable(&g_b, b));
  CHECK(bsd_udp_sendto(&g_a, a, IP_A, MASK, BSD_IPV4_BROADCAST, GAME_PORT, hello, sizeof(hello), &err) > 0);
  CHECK(pump(&g_a, &g_b) == 1);
  while (bsd_udp_recvfrom(&g_a, a, 0, buf, sizeof(buf), &src, &port, &err) > 0) {}
  while (bsd_udp_recvfrom(&g_b, b, 0, buf, sizeof(buf), &src, &port, &err) > 0) {}

  /* Errors. */
  CHECK(bsd_udp_sendto(&g_a, a, IP_A, MASK, IP_B, GAME_PORT, buf, BSD_UDP_PAYLOAD_MAX + 1u, &err) == -1 &&
        err == BSD_EMSGSIZE);
  CHECK(bsd_udp_sendto(&g_a, a, IP_A, MASK, 0, 0, hello, sizeof(hello), &err) == -1 && err == BSD_EDESTADDRREQ);
  CHECK(bsd_udp_recvfrom(&g_a, a + 1, 0, buf, sizeof(buf), &src, &port, &err) == -1 && err == BSD_EBADF);
  const int32_t clash = bsd_udp_socket(&g_a, &err);
  CHECK(bsd_udp_bind(&g_a, clash, GAME_PORT, &err) == -1 && err == BSD_EADDRINUSE);

  /* Port 0: an ephemeral port; an unbound sender is bound on its first send. */
  CHECK(bsd_udp_bind(&g_a, clash, 0, &err) == 0 && bsd_udp_port(&g_a, clash) == BSD_UDP_EPHEMERAL_FIRST);
  const int32_t unbound = bsd_udp_socket(&g_a, &err);
  CHECK(bsd_udp_sendto(&g_a, unbound, IP_A, MASK, IP_B, GAME_PORT, hello, sizeof(hello), &err) > 0);
  CHECK(bsd_udp_port(&g_a, unbound) == BSD_UDP_EPHEMERAL_FIRST + 1u);
  CHECK(pump(&g_a, &g_b) == 1);
  CHECK(bsd_udp_recvfrom(&g_b, b, 0, buf, sizeof(buf), &src, &port, &err) > 0 && port == BSD_UDP_EPHEMERAL_FIRST + 1u);

  /* Connect: Send without an address goes to the peer. */
  CHECK(bsd_udp_connect(&g_a, unbound, IP_B, GAME_PORT, &err) == 0);
  CHECK(bsd_udp_sendto(&g_a, unbound, IP_A, MASK, 0, 0, hello, sizeof(hello), &err) > 0);
  CHECK(pump(&g_a, &g_b) == 1 && bsd_udp_recvfrom(&g_b, b, 0, buf, sizeof(buf), &src, &port, &err) > 0);

  /* A full socket queue refuses more; a full outbound queue drops its oldest. */
  for (uint32_t i = 0; i < BSD_UDP_QUEUE_DEPTH + 1u; i++)
    (void)bsd_udp_sendto(&g_a, a, IP_A, MASK, IP_B, GAME_PORT, &i, sizeof(i), &err);
  CHECK(g_a.dropped == 1 && pump(&g_a, &g_b) == BSD_UDP_QUEUE_DEPTH);
  uint32_t first = 0;
  CHECK(bsd_udp_recvfrom(&g_b, b, 0, &first, sizeof(first), &src, &port, &err) == sizeof(first) && first == 1);
  while (bsd_udp_recvfrom(&g_b, b, 0, buf, sizeof(buf), &src, &port, &err) > 0) {}

  /* Slots come back: many more datagrams than slots. */
  for (uint32_t i = 0; i < ROUNDS; i++) {
    CHECK(bsd_udp_sendto(&g_a, a, IP_A, MASK, IP_B, GAME_PORT, &i, sizeof(i), &err) > 0);
    CHECK(pump(&g_a, &g_b) == 1);
    uint32_t got = 0;
    CHECK(bsd_udp_recvfrom(&g_b, b, 0, &got, sizeof(got), &src, &port, &err) == sizeof(got) && got == i);
  }

  /* Close frees the socket and what it had queued. */
  CHECK(bsd_udp_sendto(&g_a, a, IP_A, MASK, IP_B, GAME_PORT, hello, sizeof(hello), &err) > 0);
  CHECK(pump(&g_a, &g_b) == 1);
  CHECK(bsd_udp_close(&g_b, b, &err) == 0 && !bsd_udp_is_socket(&g_b, b));
  for (uint32_t i = 0; i < BSD_UDP_SLOTS; i++) CHECK(!g_b.slot_used[i]);
  CHECK(bsd_udp_close(&g_b, b, &err) == -1 && err == BSD_EBADF);

  printf("[bsd_udp_test] passed\n");
  return 0;
}

/**
 * UDP sockets on the local-wireless network (§20): what a title's
 * wireless play sends its traffic over once ldn: has formed a network
 * (Mario Kart 8 Deluxe: Socket(AF_INET, SOCK_DGRAM, UDP), SO_BROADCAST,
 * Bind(0.0.0.0:12345), then RecvFrom with MSG_DONTWAIT in a loop).
 *
 * The socket table and its datagram queues, independent of IPC: bsd:
 * (network.c) calls in with the console's network address, and a
 * transport (WebRTC, later) takes the datagrams bound for other consoles
 * with bsd_udp_take_outbound and hands theirs in with bsd_udp_deliver.
 * Datagrams for this console's own address, and broadcasts, also reach
 * its own sockets. Nothing blocks: a receive on an empty queue answers
 * EAGAIN, as a non-blocking socket would (a blocking receive is logged
 * once - no title seen so far uses one).
 *
 * Flags and options are FreeBSD's numbering (MSG_DONTWAIT 0x80,
 * SOL_SOCKET 0xFFFF, SO_BROADCAST 0x20 - as Mario Kart 8 Deluxe sends
 * them), errno values Linux's: the game took EAGAIN as 11 and treated
 * FreeBSD's 35 as a failure (it left the room it had just created).
 */
#ifndef SWITCH_HLE_SERVICES_NETWORK_BSD_UDP_H
#define SWITCH_HLE_SERVICES_NETWORK_BSD_UDP_H

#include <stdbool.h>
#include <stdint.h>

#define BSD_UDP_SOCKETS 16u
#define BSD_UDP_FD_FIRST 3u            /* after stdin/stdout/stderr, as the SDK expects */
#define BSD_UDP_PAYLOAD_MAX 1472u      /* a 1500-byte frame less the IP and UDP headers */
#define BSD_UDP_SLOTS 64u              /* datagrams held at once, all queues together */
#define BSD_UDP_QUEUE_DEPTH 16u        /* per socket, and the outbound queue */
#define BSD_UDP_EPHEMERAL_FIRST 49152u /* ports given to Bind(port 0) */
#define BSD_IPV4_BROADCAST 0xFFFFFFFFu

#define BSD_EAGAIN 11
#define BSD_EBADF 9
#define BSD_EINVAL 22
#define BSD_EMFILE 24
#define BSD_EDESTADDRREQ 89
#define BSD_EMSGSIZE 90
#define BSD_EADDRINUSE 98

#define BSD_MSG_DONTWAIT 0x80u
#define BSD_O_NONBLOCK 0x4u

typedef struct Bsd_Datagram {
  uint32_t src_ip, dst_ip; /* host order */
  uint16_t src_port, dst_port;
  uint16_t length;
  uint8_t data[BSD_UDP_PAYLOAD_MAX];
} Bsd_Datagram;

typedef struct Bsd_Udp_Queue {
  uint8_t slots[BSD_UDP_QUEUE_DEPTH]; /* indices into Bsd_Udp.datagrams */
  uint8_t head, count;
} Bsd_Udp_Queue;

typedef struct Bsd_Udp_Socket {
  bool in_use;
  bool nonblocking; /* O_NONBLOCK */
  bool broadcast;   /* SO_BROADCAST */
  uint16_t port;    /* 0: not bound */
  uint32_t peer_ip; /* Connect's default destination (0: none) */
  uint16_t peer_port;
  Bsd_Udp_Queue received;
} Bsd_Udp_Socket;

typedef struct Bsd_Udp {
  Bsd_Udp_Socket sockets[BSD_UDP_SOCKETS];
  Bsd_Datagram datagrams[BSD_UDP_SLOTS];
  bool slot_used[BSD_UDP_SLOTS];
  Bsd_Udp_Queue outbound; /* for other consoles, until a transport takes them */
  uint16_t next_ephemeral;
  uint64_t dropped; /* datagrams lost to full queues */
} Bsd_Udp;

void bsd_udp_init(Bsd_Udp *u);

/* Each returns the call's result (-1 on failure) and sets *err (0 or a
 * BSD_E* errno). */
int32_t bsd_udp_socket(Bsd_Udp *u, uint32_t *err);
int32_t bsd_udp_close(Bsd_Udp *u, int32_t fd, uint32_t *err);
int32_t bsd_udp_bind(Bsd_Udp *u, int32_t fd, uint16_t port, uint32_t *err);
int32_t bsd_udp_connect(Bsd_Udp *u, int32_t fd, uint32_t ip, uint16_t port, uint32_t *err);
/* `own_ip` / `own_mask`: this console's address and subnet on the
 * network (a broadcast is 255.255.255.255 or the subnet's). `dst_ip` 0
 * with a connected socket: its peer. */
int32_t bsd_udp_sendto(Bsd_Udp *u, int32_t fd, uint32_t own_ip, uint32_t own_mask, uint32_t dst_ip, uint16_t dst_port,
                       const void *data, uint32_t length, uint32_t *err);
/* Copies the oldest datagram (truncated to `capacity`) and its source. */
int32_t bsd_udp_recvfrom(Bsd_Udp *u, int32_t fd, uint32_t flags, void *data, uint32_t capacity, uint32_t *src_ip,
                         uint16_t *src_port, uint32_t *err);

bool bsd_udp_is_socket(const Bsd_Udp *u, int32_t fd);
bool bsd_udp_readable(const Bsd_Udp *u, int32_t fd);
uint16_t bsd_udp_port(const Bsd_Udp *u, int32_t fd);
void bsd_udp_set_nonblocking(Bsd_Udp *u, int32_t fd, bool nonblocking);
bool bsd_udp_nonblocking(const Bsd_Udp *u, int32_t fd);
void bsd_udp_set_broadcast(Bsd_Udp *u, int32_t fd, bool broadcast);

/* The transport side. take: the oldest datagram for another console
 * (false: none). deliver: a datagram from another console, queued on the
 * socket bound to its port (false: no such socket, or its queue full). */
bool bsd_udp_take_outbound(Bsd_Udp *u, Bsd_Datagram *out);
bool bsd_udp_deliver(Bsd_Udp *u, const Bsd_Datagram *d);

#endif /* SWITCH_HLE_SERVICES_NETWORK_BSD_UDP_H */

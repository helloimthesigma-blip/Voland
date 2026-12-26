/**
 * Local wireless between consoles (§20): the messages that make several
 * emulators one ldn: network, whatever carries them (WebRTC between
 * browsers; tests wire two of these back to back).
 *
 * A host advertises its network about once a second; stations keep what
 * they heard as scan results. Joining cannot wait for an answer (the
 * guest's Connect returns at once, and nothing here blocks), so a station
 * takes the lowest node free in the host's latest advertisement and
 * announces it (JOIN); the host adds it and sends everyone the new node
 * list (NETWORK), or REJECTs a node that is taken (two stations at once),
 * which disconnects that station. LEAVE ends a station's membership, or
 * the whole network when the host sends it.
 *
 * Messages (little endian):
 *   +0 u8 type (LDN_MSG_*), +1 u8 LDN_NET_VERSION, +2 u16 reserved,
 *   +4 u64 sender's console id, then:
 *   ADVERTISE, NETWORK  Ldn_Network_Info
 *   JOIN                u8 node, u8 reserved, u16 local communication
 *                       version, char user_name[0x21], u8 pad
 *   REJECT              u64 console id rejected
 *   LEAVE               nothing
 *   DATA                a UDP datagram (network.c): u32 src ip, u32 dst ip,
 *                       u16 src port, u16 dst port, u16 length, u16 pad, data
 * Each leaves through the outbox with the address it is for (one node's
 * IPv4, or LDN_NET_TO_ALL).
 */
#ifndef SWITCH_HLE_SERVICES_NETWORK_LDN_NET_H
#define SWITCH_HLE_SERVICES_NETWORK_LDN_NET_H

#include <stdbool.h>
#include <stdint.h>

#include "hle/services/network/ldn_types.h"

#define LDN_NET_VERSION 1u
#define LDN_NET_HEADER_BYTES 12u
#define LDN_NET_DATA_HEADER_BYTES 16u
#define LDN_NET_MESSAGE_MAX (LDN_NET_HEADER_BYTES + (uint32_t)sizeof(Ldn_Network_Info))
#define LDN_NET_OUTBOX_BYTES 16384u
#define LDN_NET_TO_ALL 0xFFFFFFFFu
#define LDN_NET_SCAN_MAX 8u
#define LDN_NET_ADVERTISE_TICKS 19200000ull /* one second of virtual time */
#define LDN_NET_FOUND_TICKS (3ull * LDN_NET_ADVERTISE_TICKS) /* scan results older than this are gone */
#define LDN_NET_SUBNET 0xA9FE0100u /* 169.254.1.0/24: node n is .n+1, the host .1 */
#define LDN_NET_SUBNET_MASK 0xFFFFFF00u

enum {
  LDN_MSG_ADVERTISE = 1,
  LDN_MSG_JOIN = 2,
  LDN_MSG_NETWORK = 3,
  LDN_MSG_REJECT = 4,
  LDN_MSG_LEAVE = 5,
  LDN_MSG_DATA = 6,
};

/* nn::ldn::DisconnectReason. */
enum {
  LDN_DISCONNECT_NONE = 0,
  LDN_DISCONNECT_BY_USER = 1,
  LDN_DISCONNECT_DESTROYED_BY_USER = 3,
  LDN_DISCONNECT_REJECTED = 5,
};

/* NodeLatestUpdate.state_change bits. */
#define LDN_NODE_CONNECTED 1u
#define LDN_NODE_DISCONNECTED 2u

typedef enum Ldn_Net_Role {
  LDN_NET_IDLE,
  LDN_NET_HOSTING,
  LDN_NET_JOINED,
} Ldn_Net_Role;

typedef struct Ldn_Net {
  uint64_t console_id; /* names this console to the others */
  Ldn_Net_Role role;
  Ldn_Network_Info network;              /* hosted or joined, node list current */
  uint64_t node_console[LDN_NODES_MAX];  /* the console holding each node */
  int8_t own_node;
  uint8_t node_updates[LDN_NODES_MAX];   /* LDN_NODE_* since GetNetworkInfoLatestUpdate */
  bool changed;                          /* the state or node list changed: signal the guest */
  uint16_t disconnect_reason;
  uint64_t advertised_at;
  Ldn_Network_Info found[LDN_NET_SCAN_MAX];
  uint64_t found_at[LDN_NET_SCAN_MAX];
  uint64_t found_console[LDN_NET_SCAN_MAX];
  uint8_t outbox[LDN_NET_OUTBOX_BYTES];  /* records: u32 to, u16 length, u16 pad, message */
  uint32_t outbox_head, outbox_used;
  uint64_t outbox_dropped;
} Ldn_Net;

void ldn_net_init(Ldn_Net *net, uint64_t console_id);

/* This console's address on the network it hosts or joined (0: none). */
uint32_t ldn_net_own_ip(const Ldn_Net *net);
static inline uint32_t ldn_net_node_ip(uint32_t node) { return LDN_NET_SUBNET | (node + 1u); }

/* Host: `network` as CreateNetwork built it (this console as node 0). */
void ldn_net_host(Ldn_Net *net, const Ldn_Network_Info *network, uint64_t now);
void ldn_net_set_advertise_data(Ldn_Net *net, const void *data, uint16_t size, uint64_t now);
/* Station: networks heard within LDN_NET_FOUND_TICKS whose local
 * communication id is `local_id` (0: any). Returns how many it wrote. */
uint32_t ldn_net_scan(const Ldn_Net *net, uint64_t local_id, uint64_t now, Ldn_Network_Info *out, uint32_t max);
/* Station: joins `target` (a scan result, matched by its session id).
 * False: no longer heard, or full. */
bool ldn_net_join(Ldn_Net *net, const Ldn_Network_Info *target, const char *user_name, uint16_t version, uint64_t now);
/* Leaves (station) or ends (host) the network. */
void ldn_net_leave(Ldn_Net *net);
/* Nobody of the network this console remembers is there: a station is
 * disconnected, a host is alone. Sends nothing. */
void ldn_net_others_gone(Ldn_Net *net);

/* Periodic work (advertising, forgetting old scan results). */
void ldn_net_tick(Ldn_Net *net, uint64_t now);

/* Queues a message for `to`; false (dropped, counted) when the outbox is
 * full. `body` follows the header this adds. */
bool ldn_net_send(Ldn_Net *net, uint32_t to, uint8_t type, const void *body, uint32_t body_bytes);
/* The oldest queued message: its address and bytes. 0: none. */
uint32_t ldn_net_take(Ldn_Net *net, uint32_t *to, void *out, uint32_t capacity);
/* A message from another console (not DATA - network.c delivers those). */
void ldn_net_receive(Ldn_Net *net, const void *message, uint32_t bytes, uint64_t now);

#endif /* SWITCH_HLE_SERVICES_NETWORK_LDN_NET_H */

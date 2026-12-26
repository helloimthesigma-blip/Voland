#include "hle/services/network/ldn_net.h"

#include <string.h>

#include "common/log.h"

#define OUTBOX_RECORD_HEADER 8u /* u32 to, u16 length, u16 pad */
#define JOIN_BODY_BYTES (4u + LDN_USER_NAME_BYTES + 1u)

typedef struct Join_Body {
  uint8_t node;
  uint8_t reserved;
  uint16_t version;
  char user_name[LDN_USER_NAME_BYTES];
  uint8_t pad;
} Join_Body;
_Static_assert(sizeof(Join_Body) == JOIN_BODY_BYTES, "JOIN body");

void ldn_net_init(Ldn_Net *net, uint64_t console_id) {
  memset(net, 0, sizeof(*net));
  net->console_id = console_id;
  net->own_node = -1;
}

uint32_t ldn_net_own_ip(const Ldn_Net *net) {
  return net->role != LDN_NET_IDLE && net->own_node >= 0 ? ldn_net_node_ip((uint32_t)net->own_node) : 0;
}

/* ------------------------------------------------------------------ */
/* Outbox.                                                             */
/* ------------------------------------------------------------------ */

static void outbox_copy_in(Ldn_Net *net, uint32_t at, const void *src, uint32_t bytes) {
  const uint8_t *p = src;
  for (uint32_t i = 0; i < bytes; i++) net->outbox[(at + i) % LDN_NET_OUTBOX_BYTES] = p[i];
}

static void outbox_copy_out(const Ldn_Net *net, uint32_t at, void *dst, uint32_t bytes) {
  uint8_t *p = dst;
  for (uint32_t i = 0; i < bytes; i++) p[i] = net->outbox[(at + i) % LDN_NET_OUTBOX_BYTES];
}

bool ldn_net_send(Ldn_Net *net, uint32_t to, uint8_t type, const void *body, uint32_t body_bytes) {
  const uint32_t length = LDN_NET_HEADER_BYTES + body_bytes;
  if (OUTBOX_RECORD_HEADER + length > LDN_NET_OUTBOX_BYTES - net->outbox_used) {
    net->outbox_dropped++;
    return false;
  }
  uint8_t header[OUTBOX_RECORD_HEADER + LDN_NET_HEADER_BYTES];
  memset(header, 0, sizeof(header));
  memcpy(header, &to, sizeof(to));
  const uint16_t length16 = (uint16_t)length;
  memcpy(header + 4, &length16, sizeof(length16));
  header[OUTBOX_RECORD_HEADER] = type;
  header[OUTBOX_RECORD_HEADER + 1u] = LDN_NET_VERSION;
  memcpy(header + OUTBOX_RECORD_HEADER + 4u, &net->console_id, sizeof(net->console_id));
  const uint32_t at = net->outbox_head + net->outbox_used;
  outbox_copy_in(net, at, header, sizeof(header));
  outbox_copy_in(net, at + (uint32_t)sizeof(header), body, body_bytes);
  net->outbox_used += OUTBOX_RECORD_HEADER + length;
  return true;
}

uint32_t ldn_net_take(Ldn_Net *net, uint32_t *to, void *out, uint32_t capacity) {
  if (!net->outbox_used) return 0;
  uint8_t header[OUTBOX_RECORD_HEADER];
  outbox_copy_out(net, net->outbox_head, header, sizeof(header));
  uint16_t length = 0;
  memcpy(to, header, sizeof(*to));
  memcpy(&length, header + 4, sizeof(length));
  const uint32_t n = length < capacity ? length : capacity;
  outbox_copy_out(net, net->outbox_head + OUTBOX_RECORD_HEADER, out, n);
  net->outbox_head = (net->outbox_head + OUTBOX_RECORD_HEADER + length) % LDN_NET_OUTBOX_BYTES;
  net->outbox_used -= OUTBOX_RECORD_HEADER + length;
  return n;
}

/* ------------------------------------------------------------------ */
/* Host.                                                               */
/* ------------------------------------------------------------------ */

static void advertise(Ldn_Net *net, uint8_t type, uint64_t now) {
  (void)ldn_net_send(net, LDN_NET_TO_ALL, type, &net->network, sizeof(net->network));
  net->advertised_at = now;
}

void ldn_net_host(Ldn_Net *net, const Ldn_Network_Info *network, uint64_t now) {
  net->role = LDN_NET_HOSTING;
  net->network = *network;
  memset(net->node_console, 0, sizeof(net->node_console));
  memset(net->node_updates, 0, sizeof(net->node_updates));
  net->node_console[0] = net->console_id;
  net->own_node = 0;
  net->disconnect_reason = LDN_DISCONNECT_NONE;
  advertise(net, LDN_MSG_ADVERTISE, now);
}

void ldn_net_set_advertise_data(Ldn_Net *net, const void *data, uint16_t size, uint64_t now) {
  if (size > LDN_ADVERTISE_BYTES) size = LDN_ADVERTISE_BYTES;
  memcpy(net->network.advertise_data, data, size);
  net->network.advertise_data_size = size;
  if (net->role == LDN_NET_HOSTING) advertise(net, LDN_MSG_NETWORK, now);
}

static void count_nodes(Ldn_Network_Info *n) {
  uint8_t count = 0;
  for (uint32_t i = 0; i < LDN_NODES_MAX; i++) count = (uint8_t)(count + (n->nodes[i].is_connected ? 1u : 0u));
  n->node_count = count;
}

static void free_node(Ldn_Net *net, uint32_t node) {
  memset(&net->network.nodes[node], 0, sizeof(net->network.nodes[node]));
  net->node_console[node] = 0;
  net->node_updates[node] |= LDN_NODE_DISCONNECTED;
}

static void host_join(Ldn_Net *net, uint64_t from, const Join_Body *join, uint64_t now) {
  const uint32_t node = join->node;
  if (node == 0 || node >= net->network.node_count_max || node >= LDN_NODES_MAX ||
      (net->network.nodes[node].is_connected && net->node_console[node] != from)) {
    (void)ldn_net_send(net, LDN_NET_TO_ALL, LDN_MSG_REJECT, &from, sizeof(from));
    return;
  }
  /* A console whose LEAVE was lost and that joins again: the place it had is
   * free. (A page loaded again is another console: its old place stays.) */
  for (uint32_t i = 1; i < LDN_NODES_MAX; i++) {
    if (i != node && net->node_console[i] == from && net->network.nodes[i].is_connected) free_node(net, i);
  }
  Ldn_Node_Info *n = &net->network.nodes[node];
  memset(n, 0, sizeof(*n));
  n->ipv4 = ldn_net_node_ip(node);
  n->mac[0] = 0x02; /* locally administered, the rest from the node */
  n->mac[LDN_MAC_BYTES - 1u] = (uint8_t)(node + 1u);
  n->node_id = (int8_t)node;
  n->is_connected = 1;
  memcpy(n->user_name, join->user_name, sizeof(n->user_name) - 1u);
  n->local_communication_version = join->version;
  net->node_console[node] = from;
  net->node_updates[node] |= LDN_NODE_CONNECTED;
  count_nodes(&net->network);
  net->changed = true;
  log_info("[ldn] node %u joined (%s)", node, n->user_name);
  advertise(net, LDN_MSG_NETWORK, now);
}

static void host_leave(Ldn_Net *net, uint64_t from, uint64_t now) {
  for (uint32_t i = 1; i < LDN_NODES_MAX; i++) {
    if (net->node_console[i] != from || !net->network.nodes[i].is_connected) continue;
    free_node(net, i);
    count_nodes(&net->network);
    net->changed = true;
    log_info("[ldn] node %u left", i);
    advertise(net, LDN_MSG_NETWORK, now);
  }
}

/* ------------------------------------------------------------------ */
/* Station.                                                            */
/* ------------------------------------------------------------------ */

static bool same_session(const Ldn_Network_Info *a, const Ldn_Network_Info *b) {
  return !memcmp(a->session_id, b->session_id, sizeof(a->session_id)) &&
         a->intent.local_communication_id == b->intent.local_communication_id;
}

static void remember(Ldn_Net *net, uint64_t from, const Ldn_Network_Info *n, uint64_t now) {
  uint32_t slot = LDN_NET_SCAN_MAX;
  for (uint32_t i = 0; i < LDN_NET_SCAN_MAX; i++)
    if (net->found_at[i] && net->found_console[i] == from) slot = i;
  for (uint32_t i = 0; i < LDN_NET_SCAN_MAX && slot == LDN_NET_SCAN_MAX; i++)
    if (!net->found_at[i]) slot = i;
  if (slot == LDN_NET_SCAN_MAX) { /* full: the stalest goes */
    slot = 0;
    for (uint32_t i = 1; i < LDN_NET_SCAN_MAX; i++)
      if (net->found_at[i] < net->found_at[slot]) slot = i;
  }
  net->found[slot] = *n;
  net->found_at[slot] = now ? now : 1u;
  net->found_console[slot] = from;
}

uint32_t ldn_net_scan(const Ldn_Net *net, uint64_t local_id, uint64_t now, Ldn_Network_Info *out, uint32_t max) {
  uint32_t count = 0;
  for (uint32_t i = 0; i < LDN_NET_SCAN_MAX && count < max; i++) {
    if (!net->found_at[i] || now - net->found_at[i] > LDN_NET_FOUND_TICKS) continue;
    if (local_id && net->found[i].intent.local_communication_id != local_id) continue;
    out[count++] = net->found[i];
  }
  return count;
}

bool ldn_net_join(Ldn_Net *net, const Ldn_Network_Info *target, const char *user_name, uint16_t version, uint64_t now) {
  uint32_t found = LDN_NET_SCAN_MAX;
  for (uint32_t i = 0; i < LDN_NET_SCAN_MAX; i++)
    if (net->found_at[i] && now - net->found_at[i] <= LDN_NET_FOUND_TICKS && same_session(&net->found[i], target))
      found = i;
  if (found == LDN_NET_SCAN_MAX) return false;
  const Ldn_Network_Info *n = &net->found[found];
  uint32_t node = 1;
  while (node < n->node_count_max && node < LDN_NODES_MAX && n->nodes[node].is_connected) node++;
  if (node >= n->node_count_max || node >= LDN_NODES_MAX) return false;
  net->role = LDN_NET_JOINED;
  net->network = *n;
  memset(net->node_console, 0, sizeof(net->node_console));
  net->node_console[0] = net->found_console[found];
  net->own_node = (int8_t)node;
  net->disconnect_reason = LDN_DISCONNECT_NONE;
  /* Itself in the list at once: the host's NETWORK confirms it. */
  Ldn_Node_Info *self = &net->network.nodes[node];
  memset(self, 0, sizeof(*self));
  self->ipv4 = ldn_net_node_ip(node);
  self->node_id = (int8_t)node;
  self->is_connected = 1;
  self->local_communication_version = version;
  Join_Body join;
  memset(&join, 0, sizeof(join));
  join.node = (uint8_t)node;
  join.version = version;
  for (uint32_t i = 0; i + 1u < LDN_USER_NAME_BYTES && user_name[i]; i++) join.user_name[i] = user_name[i];
  memcpy(self->user_name, join.user_name, sizeof(self->user_name));
  count_nodes(&net->network);
  (void)ldn_net_send(net, n->nodes[0].ipv4, LDN_MSG_JOIN, &join, sizeof(join));
  return true;
}

static void station_lost(Ldn_Net *net, uint16_t reason) {
  net->role = LDN_NET_IDLE;
  net->own_node = -1;
  net->disconnect_reason = reason;
  net->changed = true;
}

void ldn_net_leave(Ldn_Net *net) {
  if (net->role == LDN_NET_IDLE) return;
  (void)ldn_net_send(net, net->role == LDN_NET_HOSTING ? LDN_NET_TO_ALL : net->network.nodes[0].ipv4, LDN_MSG_LEAVE,
                     NULL, 0);
  net->role = LDN_NET_IDLE;
  net->own_node = -1;
  memset(&net->network, 0, sizeof(net->network));
  memset(net->node_console, 0, sizeof(net->node_console));
}

void ldn_net_others_gone(Ldn_Net *net) {
  if (net->role == LDN_NET_JOINED) station_lost(net, LDN_DISCONNECT_DESTROYED_BY_USER);
  if (net->role != LDN_NET_HOSTING) return;
  for (uint32_t i = 1; i < LDN_NODES_MAX; i++) {
    if (!net->network.nodes[i].is_connected) continue;
    free_node(net, i);
    net->changed = true;
  }
  count_nodes(&net->network);
}

/* ------------------------------------------------------------------ */
/* Both.                                                               */
/* ------------------------------------------------------------------ */

void ldn_net_tick(Ldn_Net *net, uint64_t now) {
  if (net->role == LDN_NET_HOSTING && now - net->advertised_at >= LDN_NET_ADVERTISE_TICKS)
    advertise(net, LDN_MSG_ADVERTISE, now);
}

void ldn_net_receive(Ldn_Net *net, const void *message, uint32_t bytes, uint64_t now) {
  if (bytes < LDN_NET_HEADER_BYTES) return;
  const uint8_t *m = message;
  if (m[1] != LDN_NET_VERSION) return;
  uint64_t from = 0;
  memcpy(&from, m + 4, sizeof(from));
  if (from == net->console_id) return; /* its own broadcast */
  const uint8_t *body = m + LDN_NET_HEADER_BYTES;
  const uint32_t body_bytes = bytes - LDN_NET_HEADER_BYTES;
  Ldn_Network_Info info;
  switch (m[0]) {
    case LDN_MSG_ADVERTISE:
    case LDN_MSG_NETWORK:
      if (body_bytes < sizeof(info)) return;
      memcpy(&info, body, sizeof(info));
      if (net->role != LDN_NET_HOSTING) remember(net, from, &info, now);
      if (net->role == LDN_NET_JOINED && from == net->node_console[0] && same_session(&info, &net->network)) {
        const uint32_t own = (uint32_t)net->own_node;
        if (info.nodes[own].is_connected) { /* an older list, from before its JOIN arrived, is skipped */
          for (uint32_t i = 0; i < LDN_NODES_MAX; i++)
            if (info.nodes[i].is_connected != net->network.nodes[i].is_connected)
              net->node_updates[i] |= info.nodes[i].is_connected ? LDN_NODE_CONNECTED : LDN_NODE_DISCONNECTED;
          if (memcmp(&info, &net->network, sizeof(info))) net->changed = true;
          net->network = info;
        }
      }
      return;
    case LDN_MSG_JOIN: {
      if (net->role != LDN_NET_HOSTING || body_bytes < sizeof(Join_Body)) return;
      Join_Body join;
      memcpy(&join, body, sizeof(join));
      host_join(net, from, &join, now);
      return;
    }
    case LDN_MSG_REJECT: {
      uint64_t rejected = 0;
      if (body_bytes < sizeof(rejected)) return;
      memcpy(&rejected, body, sizeof(rejected));
      if (net->role == LDN_NET_JOINED && rejected == net->console_id && from == net->node_console[0])
        station_lost(net, LDN_DISCONNECT_REJECTED);
      return;
    }
    case LDN_MSG_LEAVE:
      if (net->role == LDN_NET_HOSTING) host_leave(net, from, now);
      else if (net->role == LDN_NET_JOINED && from == net->node_console[0])
        station_lost(net, LDN_DISCONNECT_DESTROYED_BY_USER);
      for (uint32_t i = 0; i < LDN_NET_SCAN_MAX; i++)
        if (net->found_console[i] == from) net->found_at[i] = 0; /* its network is gone */
      return;
    default:
      return;
  }
}

#include "hle/services/network/bsd_udp.h"

#include <string.h>

#include "common/log.h"

#define NO_SLOT 0xFFu
_Static_assert(BSD_UDP_SLOTS < NO_SLOT, "slot indices fit a byte");

static Bsd_Udp_Socket *socket_at(Bsd_Udp *u, int32_t fd) {
  if (fd < (int32_t)BSD_UDP_FD_FIRST || fd >= (int32_t)(BSD_UDP_FD_FIRST + BSD_UDP_SOCKETS)) return NULL;
  Bsd_Udp_Socket *s = &u->sockets[fd - (int32_t)BSD_UDP_FD_FIRST];
  return s->in_use ? s : NULL;
}

static const Bsd_Udp_Socket *socket_at_const(const Bsd_Udp *u, int32_t fd) {
  return socket_at((Bsd_Udp *)u, fd);
}

static int32_t fail(uint32_t *err, uint32_t errno_value) {
  *err = errno_value;
  return -1;
}

static uint8_t slot_take(Bsd_Udp *u) {
  for (uint8_t i = 0; i < BSD_UDP_SLOTS; i++)
    if (!u->slot_used[i]) {
      u->slot_used[i] = true;
      return i;
    }
  return NO_SLOT;
}

static void queue_push(Bsd_Udp_Queue *q, uint8_t slot) {
  q->slots[(q->head + q->count) % BSD_UDP_QUEUE_DEPTH] = slot;
  q->count++;
}

static uint8_t queue_pop(Bsd_Udp_Queue *q) {
  const uint8_t slot = q->slots[q->head];
  q->head = (uint8_t)((q->head + 1u) % BSD_UDP_QUEUE_DEPTH);
  q->count--;
  return slot;
}

static void queue_clear(Bsd_Udp *u, Bsd_Udp_Queue *q) {
  while (q->count) u->slot_used[queue_pop(q)] = false;
}

/* Copies `d` into a free slot on queue `q`. A full outbound queue drops
 * its oldest datagram (UDP loses packets; the newest matter most); a full
 * socket queue refuses the new one, as a full receive buffer does. */
static bool enqueue(Bsd_Udp *u, Bsd_Udp_Queue *q, const Bsd_Datagram *d, bool drop_oldest) {
  if (q->count == BSD_UDP_QUEUE_DEPTH) {
    if (!drop_oldest) {
      u->dropped++;
      return false;
    }
    u->slot_used[queue_pop(q)] = false;
    u->dropped++;
  }
  const uint8_t slot = slot_take(u);
  if (slot == NO_SLOT) {
    u->dropped++;
    return false;
  }
  u->datagrams[slot] = *d;
  queue_push(q, slot);
  return true;
}

void bsd_udp_init(Bsd_Udp *u) {
  memset(u, 0, sizeof(*u));
  u->next_ephemeral = BSD_UDP_EPHEMERAL_FIRST;
}

int32_t bsd_udp_socket(Bsd_Udp *u, uint32_t *err) {
  *err = 0;
  for (uint32_t i = 0; i < BSD_UDP_SOCKETS; i++) {
    Bsd_Udp_Socket *s = &u->sockets[i];
    if (s->in_use) continue;
    memset(s, 0, sizeof(*s));
    s->in_use = true;
    return (int32_t)(BSD_UDP_FD_FIRST + i);
  }
  return fail(err, BSD_EMFILE);
}

int32_t bsd_udp_close(Bsd_Udp *u, int32_t fd, uint32_t *err) {
  *err = 0;
  Bsd_Udp_Socket *s = socket_at(u, fd);
  if (!s) return fail(err, BSD_EBADF);
  queue_clear(u, &s->received);
  memset(s, 0, sizeof(*s));
  return 0;
}

static bool port_in_use(const Bsd_Udp *u, uint16_t port) {
  for (uint32_t i = 0; i < BSD_UDP_SOCKETS; i++)
    if (u->sockets[i].in_use && u->sockets[i].port == port) return true;
  return false;
}

int32_t bsd_udp_bind(Bsd_Udp *u, int32_t fd, uint16_t port, uint32_t *err) {
  *err = 0;
  Bsd_Udp_Socket *s = socket_at(u, fd);
  if (!s) return fail(err, BSD_EBADF);
  if (s->port) return fail(err, BSD_EINVAL);
  if (!port) {
    for (uint32_t tries = 0; tries <= UINT16_MAX - BSD_UDP_EPHEMERAL_FIRST && port_in_use(u, u->next_ephemeral); tries++)
      u->next_ephemeral = u->next_ephemeral == UINT16_MAX ? BSD_UDP_EPHEMERAL_FIRST : (uint16_t)(u->next_ephemeral + 1u);
    port = u->next_ephemeral;
  }
  if (port_in_use(u, port)) return fail(err, BSD_EADDRINUSE);
  s->port = port;
  return 0;
}

int32_t bsd_udp_connect(Bsd_Udp *u, int32_t fd, uint32_t ip, uint16_t port, uint32_t *err) {
  *err = 0;
  Bsd_Udp_Socket *s = socket_at(u, fd);
  if (!s) return fail(err, BSD_EBADF);
  s->peer_ip = ip;
  s->peer_port = port;
  return 0;
}

int32_t bsd_udp_sendto(Bsd_Udp *u, int32_t fd, uint32_t own_ip, uint32_t dst_ip, uint16_t dst_port, const void *data,
                       uint32_t length, uint32_t *err) {
  *err = 0;
  Bsd_Udp_Socket *s = socket_at(u, fd);
  if (!s) return fail(err, BSD_EBADF);
  if (!dst_ip && !dst_port) {
    dst_ip = s->peer_ip;
    dst_port = s->peer_port;
  }
  if (!dst_ip || !dst_port) return fail(err, BSD_EDESTADDRREQ);
  if (length > BSD_UDP_PAYLOAD_MAX) return fail(err, BSD_EMSGSIZE);
  uint32_t ignored = 0;
  if (!s->port && bsd_udp_bind(u, fd, 0, &ignored) < 0) return fail(err, BSD_EADDRINUSE);
  Bsd_Datagram d;
  d.src_ip = own_ip;
  d.dst_ip = dst_ip;
  d.src_port = s->port;
  d.dst_port = dst_port;
  d.length = (uint16_t)length;
  memcpy(d.data, data, length);
  /* A broadcast goes to the other consoles only: Mario Kart 8 Deluxe
   * took a guest's own broadcasts, heard back, for another player's,
   * and the host dropped the guest after ~30 s. */
  if (dst_ip != own_ip) (void)enqueue(u, &u->outbound, &d, true);
  else (void)bsd_udp_deliver(u, &d);
  return (int32_t)length;
}

int32_t bsd_udp_recvfrom(Bsd_Udp *u, int32_t fd, uint32_t flags, void *data, uint32_t capacity, uint32_t *src_ip,
                         uint16_t *src_port, uint32_t *err) {
  *err = 0;
  Bsd_Udp_Socket *s = socket_at(u, fd);
  if (!s) return fail(err, BSD_EBADF);
  if (!s->received.count) {
    static bool warned;
    if (!s->nonblocking && !(flags & BSD_MSG_DONTWAIT) && !warned) {
      warned = true;
      log_warn("[bsd] a blocking receive on a wireless-play socket: answered EAGAIN (nothing blocks)");
    }
    return fail(err, BSD_EAGAIN);
  }
  const uint8_t slot = queue_pop(&s->received);
  const Bsd_Datagram *d = &u->datagrams[slot];
  const uint32_t n = d->length < capacity ? d->length : capacity;
  memcpy(data, d->data, n);
  if (src_ip) *src_ip = d->src_ip;
  if (src_port) *src_port = d->src_port;
  u->slot_used[slot] = false;
  return (int32_t)n;
}

bool bsd_udp_is_socket(const Bsd_Udp *u, int32_t fd) { return socket_at_const(u, fd) != NULL; }

bool bsd_udp_readable(const Bsd_Udp *u, int32_t fd) {
  const Bsd_Udp_Socket *s = socket_at_const(u, fd);
  return s && s->received.count;
}

uint16_t bsd_udp_port(const Bsd_Udp *u, int32_t fd) {
  const Bsd_Udp_Socket *s = socket_at_const(u, fd);
  return s ? s->port : 0;
}

void bsd_udp_set_nonblocking(Bsd_Udp *u, int32_t fd, bool nonblocking) {
  Bsd_Udp_Socket *s = socket_at(u, fd);
  if (s) s->nonblocking = nonblocking;
}

bool bsd_udp_nonblocking(const Bsd_Udp *u, int32_t fd) {
  const Bsd_Udp_Socket *s = socket_at_const(u, fd);
  return s && s->nonblocking;
}

void bsd_udp_set_broadcast(Bsd_Udp *u, int32_t fd, bool broadcast) {
  Bsd_Udp_Socket *s = socket_at(u, fd);
  if (s) s->broadcast = broadcast;
}

bool bsd_udp_take_outbound(Bsd_Udp *u, Bsd_Datagram *out) {
  if (!u->outbound.count) return false;
  const uint8_t slot = queue_pop(&u->outbound);
  *out = u->datagrams[slot];
  u->slot_used[slot] = false;
  return true;
}

bool bsd_udp_deliver(Bsd_Udp *u, const Bsd_Datagram *d) {
  for (uint32_t i = 0; i < BSD_UDP_SOCKETS; i++) {
    Bsd_Udp_Socket *s = &u->sockets[i];
    if (s->in_use && s->port == d->dst_port) return enqueue(u, &s->received, d, false);
  }
  return false;
}

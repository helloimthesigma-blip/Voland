#include "hle/services/network/net_ring.h"

#include <string.h>

#include "common/layout.h"

_Static_assert((NET_RING_BYTES & (NET_RING_BYTES - 1u)) == 0, "NET_RING_BYTES is a power of two");
_Static_assert(NET_RING_BYTES % NET_RING_ALIGN == 0, "records tile the data");
_Static_assert(NET_REGION_BYTES == LAYOUT_NETWORK_REGION_SIZE, "the layout's network region holds both rings");

static uint32_t *word(Net_Ring ring, uint32_t offset) { return (uint32_t *)(void *)(ring.base + offset); }
static uint8_t *data(Net_Ring ring) { return ring.base + NET_RING_HEADER_BYTES; }

static uint32_t load(Net_Ring ring, uint32_t offset) { return __atomic_load_n(word(ring, offset), __ATOMIC_ACQUIRE); }
static void store(Net_Ring ring, uint32_t offset, uint32_t value) {
  __atomic_store_n(word(ring, offset), value, __ATOMIC_RELEASE);
}

static uint32_t padded(uint32_t bytes) { return (bytes + NET_RING_ALIGN - 1u) & ~(NET_RING_ALIGN - 1u); }

void net_ring_reset(Net_Ring ring) { memset(ring.base, 0, NET_RING_TOTAL); }

static void put_header(uint8_t *at, uint16_t length, uint16_t kind, uint32_t to) {
  memcpy(at, &length, sizeof(length));
  memcpy(at + 2, &kind, sizeof(kind));
  memcpy(at + 4, &to, sizeof(to));
}

bool net_ring_write(Net_Ring ring, uint32_t to, const void *payload, uint32_t bytes) {
  const uint32_t need = padded(NET_RING_RECORD_HEADER + bytes);
  const uint32_t write = load(ring, NET_RING_OFF_WRITE), read = load(ring, NET_RING_OFF_READ);
  const uint32_t at = write & (NET_RING_BYTES - 1u), to_end = NET_RING_BYTES - at;
  const uint32_t pad = need > to_end ? to_end : 0u; /* a record never wraps */
  if (bytes > UINT16_MAX || NET_RING_BYTES - (write - read) < pad + need) {
    store(ring, NET_RING_OFF_DROPPED, load(ring, NET_RING_OFF_DROPPED) + 1u);
    return false;
  }
  if (pad) put_header(data(ring) + at, 0, NET_RING_PAD, 0);
  uint8_t *record = data(ring) + ((write + pad) & (NET_RING_BYTES - 1u));
  put_header(record, (uint16_t)bytes, NET_RING_MESSAGE, to);
  memcpy(record + NET_RING_RECORD_HEADER, payload, bytes);
  store(ring, NET_RING_OFF_WRITE, write + pad + need);
  return true;
}

uint32_t net_ring_read(Net_Ring ring, uint32_t *to, void *out, uint32_t capacity) {
  uint32_t read = load(ring, NET_RING_OFF_READ);
  const uint32_t write = load(ring, NET_RING_OFF_WRITE);
  while (read != write) {
    const uint8_t *record = data(ring) + (read & (NET_RING_BYTES - 1u));
    uint16_t length = 0, kind = 0;
    memcpy(&length, record, sizeof(length));
    memcpy(&kind, record + 2, sizeof(kind));
    if (kind == NET_RING_PAD) {
      read += NET_RING_BYTES - (read & (NET_RING_BYTES - 1u));
      continue;
    }
    memcpy(to, record + 4, sizeof(*to));
    const uint32_t n = length < capacity ? length : capacity;
    memcpy(out, record + NET_RING_RECORD_HEADER, n);
    store(ring, NET_RING_OFF_READ, read + padded(NET_RING_RECORD_HEADER + length));
    return n;
  }
  store(ring, NET_RING_OFF_READ, read);
  return 0;
}

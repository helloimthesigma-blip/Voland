/**
 * Wireless-play messages between the core and the page's transport
 * (§20; CLAUDE.md rule 6: through linear memory, never postMessage).
 * The layout's network region holds two single-producer rings:
 *
 *   +0               NET_RING_TX: the core writes, the page reads (to other consoles)
 *   +NET_RING_TOTAL  NET_RING_RX: the page writes, the core reads (from them)
 *
 * Ring: a 16-byte header, then NET_RING_BYTES of records.
 *   header +0 u32 write position (the producer's), +4 u32 read position
 *   (the consumer's) - both count bytes and wrap at 2^32; a position's
 *   place in the data is position & (NET_RING_BYTES - 1) - +8 u32 records
 *   dropped by the producer for want of space, +12 reserved.
 *   record: u16 length (payload bytes), u16 kind (NET_RING_MESSAGE, or
 *   NET_RING_PAD: the rest of the data to its end is skipped), u32 to
 *   (an IPv4 on the network, or LDN_NET_TO_ALL; in RX, unused), then the
 *   payload (an ldn_net message), the whole padded to 8 bytes. A record
 *   never wraps: when it does not fit before the end, a PAD fills it.
 *
 * Positions are stored with release and loaded with acquire ordering, on
 * both sides (Atomics in platform/web/bindings/net-ring.ts).
 */
#ifndef SWITCH_HLE_SERVICES_NETWORK_NET_RING_H
#define SWITCH_HLE_SERVICES_NETWORK_NET_RING_H

#include <stdbool.h>
#include <stdint.h>

#define NET_RING_HEADER_BYTES 16u
#define NET_RING_BYTES 65536u /* a power of two */
#define NET_RING_TOTAL (NET_RING_HEADER_BYTES + NET_RING_BYTES)
#define NET_RING_TX_OFFSET 0u
#define NET_RING_RX_OFFSET NET_RING_TOTAL
#define NET_REGION_BYTES (2u * NET_RING_TOTAL)
#define NET_RING_RECORD_HEADER 8u
#define NET_RING_ALIGN 8u
#define NET_RING_MESSAGE 0u
#define NET_RING_PAD 1u
#define NET_RING_OFF_WRITE 0u
#define NET_RING_OFF_READ 4u
#define NET_RING_OFF_DROPPED 8u

/* One ring at `base` (NET_RING_TOTAL bytes). */
typedef struct Net_Ring {
  uint8_t *base;
} Net_Ring;

/* Zeroes a ring (the core does both at boot, before the page uses them). */
void net_ring_reset(Net_Ring ring);
/* Producer: false (and the dropped count goes up) when it does not fit. */
bool net_ring_write(Net_Ring ring, uint32_t to, const void *payload, uint32_t bytes);
/* Consumer: the oldest record's payload (truncated to `capacity`); 0: none. */
uint32_t net_ring_read(Net_Ring ring, uint32_t *to, void *out, uint32_t capacity);

#endif /* SWITCH_HLE_SERVICES_NETWORK_NET_RING_H */

/**
 * Page hashes - "did these bytes change?" for the GPU's copies of guest
 * memory (vertex pool pages, storage buffer mirrors, textures).
 * DESIGN.md §13. Not cryptographic, and not an identity: two different
 * contents may share a hash, one content never has two.
 *
 * Sixteen 32-bit lanes the compiler turns into SIMD - WebAssembly has no
 * fast 64-bit lane multiply - hash a page 2.7 times as fast in V8 as four
 * 64-bit ones. Each step is invertible for a fixed word, so a page that
 * differs in one word always hashes differently; changes confined to one
 * lane's words escape with odds of 2^-32.
 *
 * The bytes may come in pieces: every piece but the last takes a multiple
 * of PAGE_HASH_BLOCK_BYTES. vmm_hash_block (vmm.h) adds guest memory
 * where it lies, without a copy.
 */
#ifndef VOLAND_COMMON_PAGE_HASH_H
#define VOLAND_COMMON_PAGE_HASH_H

#include <stdint.h>
#include <string.h>

#define PAGE_HASH_LANES 16u
#define PAGE_HASH_BLOCK_BYTES (PAGE_HASH_LANES * 4u)
#define PAGE_HASH_LANE_MUL 0x85EBCA6Bu
#define PAGE_HASH_LANE_SEED 0x9E3779B9u
#define PAGE_HASH_LANE_SHIFT 15u
#define PAGE_HASH_TAIL_MUL 0x100000001B3ull
#define PAGE_HASH_MIX_MUL 0xFF51AFD7ED558CCDull
#define PAGE_HASH_MIX_SHIFT 29u

typedef struct Page_Hash {
  uint32_t lane[PAGE_HASH_LANES];
  uint64_t tail; /* the last bytes, short of a block */
  uint64_t length;
} Page_Hash;

/* `length`: the bytes that will be added, all told. */
static inline void page_hash_begin(Page_Hash *h, uint64_t length) {
  for (uint32_t j = 0; j < PAGE_HASH_LANES; j++) h->lane[j] = (PAGE_HASH_LANE_SEED * (j + 1u)) ^ (uint32_t)length;
  h->tail = length;
  h->length = length;
}

static inline void page_hash_add(Page_Hash *h, const uint8_t *p, uint64_t n) {
  uint32_t lane[PAGE_HASH_LANES];
  memcpy(lane, h->lane, sizeof(lane));
  uint64_t i = 0;
  for (; i + PAGE_HASH_BLOCK_BYTES <= n; i += PAGE_HASH_BLOCK_BYTES) {
    uint32_t v[PAGE_HASH_LANES];
    memcpy(v, p + i, sizeof(v));
    for (uint32_t j = 0; j < PAGE_HASH_LANES; j++) {
      const uint32_t x = (lane[j] ^ v[j]) * PAGE_HASH_LANE_MUL;
      lane[j] = x ^ (x >> PAGE_HASH_LANE_SHIFT);
    }
  }
  memcpy(h->lane, lane, sizeof(lane));
  for (; i < n; i++) h->tail = (h->tail ^ p[i]) * PAGE_HASH_TAIL_MUL;
}

static inline uint64_t page_hash_end(const Page_Hash *h) {
  uint64_t x = h->length ^ h->tail;
  for (uint32_t j = 0; j < PAGE_HASH_LANES; j++) {
    x = (x ^ h->lane[j]) * PAGE_HASH_MIX_MUL;
    x ^= x >> PAGE_HASH_MIX_SHIFT;
  }
  return x;
}

/* `n` bytes in one go. */
static inline uint64_t page_hash(const uint8_t *p, uint64_t n) {
  Page_Hash h;
  page_hash_begin(&h, n);
  page_hash_add(&h, p, n);
  return page_hash_end(&h);
}

#endif /* VOLAND_COMMON_PAGE_HASH_H */

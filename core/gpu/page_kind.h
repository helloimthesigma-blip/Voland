/**
 * Page kinds (§13): what a GPU mapping says about the order of the bytes in
 * its pages. The numbers are those of NVIDIA's Maxwell page table entries,
 * as the public nouveau driver (nvkm/subdev/mmu/gm200.c) and libnx (NvKind)
 * list them. A block-linear kind's pages hold GOBs (gpu/block_linear.h),
 * and an engine that reads or writes them as plain, "pitch" memory is given
 * each GOB's bytes row by row. The CPU never is: it sees the pages as they
 * are.
 */
#ifndef SWITCH_GPU_PAGE_KIND_H
#define SWITCH_GPU_PAGE_KIND_H

#include <stdint.h>

#define PAGE_KIND_PITCH 0x00u
#define PAGE_KIND_PITCH_NO_SWIZZLE 0xFDu
#define PAGE_KIND_GENERIC_16BX2 0xFEu
/* MAP_BUFFER_EX: the kind the nvmap handle was allocated with. */
#define PAGE_KIND_DEFAULT 0xFFFFFFFFu

typedef enum Page_Order {
  PAGE_ORDER_PLAIN,
  PAGE_ORDER_GOB,
  PAGE_ORDER_UNKNOWN, /* a kind neither list has: taken as plain */
} Page_Order;

static inline Page_Order page_kind_order(uint32_t kind) {
  static const struct {
    uint8_t first, last;
  } k_block_linear[] = {
      {0x01u, 0x2Bu}, /* Z16, S8Z24, V8Z24 multisampled, S8 */
      {0x2Eu, 0x35u}, /* V8Z24 multisampled, compressed */
      {0x3Au, 0x5Eu}, /* ... and Z24S8, Z24V8 */
      {0x63u, 0x6Au}, /* Z24V8 multisampled, compressed */
      {0x6Fu, 0x92u}, /* ... and ZF32, X8Z24_X16V8S8 */
      {0x97u, 0xAEu}, /* X8Z24_X16V8S8 compressed, ZF32_X16V8S8 */
      {0xB3u, 0xC8u}, /* ZF32_X16V8S8 compressed, ZF32_X24S8 */
      {0xCCu, 0xFCu}, /* C32, C64, C128 compressed, X8C24 */
      {PAGE_KIND_GENERIC_16BX2, PAGE_KIND_GENERIC_16BX2},
  };
  if (kind == PAGE_KIND_PITCH || kind == PAGE_KIND_PITCH_NO_SWIZZLE) return PAGE_ORDER_PLAIN;
  for (uint32_t i = 0; i < sizeof(k_block_linear) / sizeof(k_block_linear[0]); i++)
    if (kind >= k_block_linear[i].first && kind <= k_block_linear[i].last) return PAGE_ORDER_GOB;
  return PAGE_ORDER_UNKNOWN;
}

#endif /* SWITCH_GPU_PAGE_KIND_H */

/**
 * core/hle/kernel/address_space unit test.
 */
#define CHECK_NAME "address_space_test"
#include "check.h"

#include "common/vmm.h"
#include "hle/kernel/address_space.h"

#define CODE_BYTES ((uint64_t)0x3000)

static void check_regions(const Address_Space *as, uint64_t start, uint64_t end);

#define LARGE_CODE_BYTES ((uint64_t)0x20000000)     /* 512MB, more than any game's */
#define ALIAS_BYTES_IN_REACH ((uint64_t)0x400000000) /* 16GB: Pokemon Scarlet uses the first 13 */

static void check_well_formed_36(const Address_Space *as) {
  check_regions(as, ADDRESS_SPACE_36_START, ADDRESS_SPACE_36_END);
  CHECK(as->type == NPDM_ADDRESS_SPACE_64_BIT_36);
  CHECK(as->alias.size == ADDRESS_SPACE_36_ALIAS_SIZE);
  CHECK(as->heap.size == ADDRESS_SPACE_36_HEAP_SIZE);
  CHECK(as->tls_io.size == ADDRESS_SPACE_36_TLS_IO_SIZE);
  /* Code at the low window's base, the stack region its rest; the rest
   * above it (pre-2.0 SDKs pick stack destinations in the window). */
  CHECK(as->code.base == ADDRESS_SPACE_36_START);
  CHECK(as->stack.base == as->code.base + as->code.size);
  CHECK(as->stack.base + as->stack.size == ADDRESS_SPACE_36_CODE_END);
  CHECK(as->alias.base == ADDRESS_SPACE_36_CODE_END);
  const Address_Region window = address_space_map_stack_region(as);
  CHECK(window.base == ADDRESS_SPACE_36_START && window.base + window.size == ADDRESS_SPACE_36_CODE_END);
}

static bool page_aligned(const Address_Region *r) {
  return (r->base & VMM_PAGE_OFFSET_MASK) == 0 && (r->size & VMM_PAGE_OFFSET_MASK) == 0;
}

static bool inside(const Address_Region *outer, const Address_Region *inner) {
  return address_region_contains(outer, inner->base, inner->size);
}

static bool disjoint(const Address_Region *a, const Address_Region *b) {
  return a->base + a->size <= b->base || b->base + b->size <= a->base;
}

/* Structural invariants every layout must satisfy. */
static void check_regions(const Address_Space *as, uint64_t start, uint64_t end) {
  const Address_Region *regions[] = {&as->code, &as->alias, &as->heap, &as->stack, &as->tls_io};
  const size_t n = sizeof(regions) / sizeof(regions[0]);
  CHECK(as->aslr.base == start);
  CHECK(as->aslr.base + as->aslr.size == end);
  for (size_t i = 0; i < n; i++) {
    CHECK(page_aligned(regions[i]));
    CHECK(regions[i]->size > 0 || (regions[i] == &as->alias && as->type == NPDM_ADDRESS_SPACE_32_BIT_NO_RESERVED));
    CHECK(inside(&as->aslr, regions[i]));
    for (size_t j = i + 1; j < n; j++) CHECK(disjoint(regions[i], regions[j]));
  }
}

static void check_well_formed(const Address_Space *as) {
  check_regions(as, ADDRESS_SPACE_39_START, ADDRESS_SPACE_39_END);
  CHECK(as->alias.size == ADDRESS_SPACE_39_ALIAS_SIZE);
  CHECK(as->heap.size == ADDRESS_SPACE_39_HEAP_SIZE);
  CHECK(as->stack.size == ADDRESS_SPACE_39_STACK_SIZE);
  CHECK(as->tls_io.size == ADDRESS_SPACE_39_TLS_IO_SIZE);
}

int main(void) {
  Address_Space as;

  /* No ASLR: the canonical layout, with exact bases. */
  CHECK_OK(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_39, CODE_BYTES, 0, &as));
  check_well_formed(&as);
  CHECK(as.type == NPDM_ADDRESS_SPACE_64_BIT_39);
  CHECK(as.code.base == ADDRESS_SPACE_39_START);
  const Address_Region map64 = address_space_map_stack_region(&as);
  CHECK(map64.base == as.stack.base && map64.size == as.stack.size);
  CHECK(as.code.size == CODE_BYTES);
  CHECK(as.heap.base >= as.code.base + as.code.size + ADDRESS_SPACE_39_GAP_SIZE); /* not one region to a memory query */
  CHECK(as.heap.base < as.code.base + as.code.size + 2u * ADDRESS_SPACE_39_GAP_SIZE);
  CHECK(as.heap.base % ADDRESS_SPACE_39_GAP_SIZE == 0);
  CHECK(as.stack.base == as.heap.base + ADDRESS_SPACE_39_HEAP_SIZE);
  CHECK(as.tls_io.base == as.stack.base + ADDRESS_SPACE_39_STACK_SIZE);
  CHECK(as.alias.base == as.tls_io.base + ADDRESS_SPACE_39_TLS_IO_SIZE + ADDRESS_SPACE_39_MODULES_SIZE);

  /* code_size is rounded up to a page. */
  CHECK_OK(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_39, CODE_BYTES + 1, 0, &as));
  CHECK(as.code.size == CODE_BYTES + VMM_PAGE_SIZE);

  /* ASLR: deterministic per seed, a 2MB-granule shift, still well formed. */
  Address_Space seeded_a, seeded_b, seeded_c;
  CHECK_OK(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_39, CODE_BYTES, 0x1234, &seeded_a));
  CHECK_OK(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_39, CODE_BYTES, 0x1234, &seeded_b));
  CHECK_OK(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_39, CODE_BYTES, 0x5678, &seeded_c));
  check_well_formed(&seeded_a);
  check_well_formed(&seeded_c);
  CHECK(seeded_a.code.base == seeded_b.code.base);
  CHECK(seeded_a.code.base != seeded_c.code.base);
  CHECK(seeded_a.code.base != ADDRESS_SPACE_39_START);
  CHECK((seeded_a.code.base - ADDRESS_SPACE_39_START) % ADDRESS_SPACE_ASLR_GRANULE == 0);
  CHECK(seeded_a.heap.base >= seeded_a.code.base + seeded_a.code.size + ADDRESS_SPACE_39_GAP_SIZE);
  /* Whatever the seed, all but the alias region stays where compiled code
   * translates with one load (vmm.h), and some of that region too. */
  for (uint64_t seed = 1; seed <= 1000u; seed++) {
    CHECK_OK(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_39, LARGE_CODE_BYTES, seed, &as));
    check_well_formed(&as);
    CHECK(as.code.base - ADDRESS_SPACE_39_START <= ADDRESS_SPACE_39_SHIFT_MAX);
    CHECK(as.alias.base + ALIAS_BYTES_IN_REACH <= VMM_FLAT_BYTES);
  }

  /* Largest code region that fits; one page more does not. */
  const uint64_t fixed = ADDRESS_SPACE_39_ALIAS_SIZE + ADDRESS_SPACE_39_HEAP_SIZE +
                         ADDRESS_SPACE_39_STACK_SIZE + ADDRESS_SPACE_39_TLS_IO_SIZE + ADDRESS_SPACE_39_MODULES_SIZE +
                         2u * ADDRESS_SPACE_39_GAP_SIZE;
  const uint64_t max_code = (ADDRESS_SPACE_39_END - ADDRESS_SPACE_39_START) - fixed;
  CHECK_OK(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_39, max_code, 0, &as));
  check_well_formed(&as);
  CHECK(as.alias.base + as.alias.size == ADDRESS_SPACE_39_END - ADDRESS_SPACE_39_GAP_SIZE); /* one gap was enough */
  /* With no slack, ASLR has nowhere to go and degrades to the fixed layout. */
  CHECK_OK(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_39, max_code, 0x99, &as));
  CHECK(as.code.base == ADDRESS_SPACE_39_START);
  CHECK_CODE(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_39, max_code + VMM_PAGE_SIZE, 0, &as),
             RESULT_INVALID_ARGUMENT);
  CHECK_CODE(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_39, UINT64_MAX, 0, &as),
             RESULT_INVALID_ARGUMENT);

  /* The 36-bit layout: code and stacks in the low window, every region
   * below 2^36, no ASLR shift (a seed changes nothing). */
  CHECK_OK(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_36, CODE_BYTES, 0, &as));
  check_well_formed_36(&as);
  CHECK(as.heap.base == as.alias.base + ADDRESS_SPACE_36_ALIAS_SIZE);
  CHECK(as.tls_io.base + as.tls_io.size <= ADDRESS_SPACE_36_END);
  CHECK_OK(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_36, CODE_BYTES, 0x1234, &as));
  check_well_formed_36(&as);
  const uint64_t max_code_36 = ADDRESS_SPACE_36_CODE_END - ADDRESS_SPACE_36_START - VMM_PAGE_SIZE;
  CHECK_OK(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_36, max_code_36, 0, &as));
  check_well_formed_36(&as);
  CHECK(as.stack.size == VMM_PAGE_SIZE);
  CHECK_CODE(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_36, max_code_36 + VMM_PAGE_SIZE, 0, &as),
             RESULT_INVALID_ARGUMENT);

  /* Rejections. */
  CHECK_CODE(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_39, 0, 0, &as), RESULT_INVALID_ARGUMENT);
  CHECK_CODE(address_space_init(NPDM_ADDRESS_SPACE_64_BIT_39, CODE_BYTES, 0, NULL),
             RESULT_INVALID_ARGUMENT);
  CHECK_CODE(address_space_init((NPDM_Address_Space)7, CODE_BYTES, 0, &as), RESULT_INVALID_ARGUMENT);

  /* The 32-bit layouts: every region inside [2MB, 4GB); "no reserved" has
   * no alias region and a 2GB heap. */
  CHECK_OK(address_space_init(NPDM_ADDRESS_SPACE_32_BIT, CODE_BYTES, 0, &as));
  check_regions(&as, ADDRESS_SPACE_32_START, ADDRESS_SPACE_32_END);
  CHECK(as.code.base == ADDRESS_SPACE_32_START && as.alias.size == ADDRESS_SPACE_32_ALIAS_SIZE &&
        as.heap.size == ADDRESS_SPACE_32_HEAP_SIZE);
  CHECK(as.tls_io.base + as.tls_io.size <= ADDRESS_SPACE_32_END);
  /* Horizon's 32-bit carve: code, stack and TLS share the low gigabyte (a
   * 32-bit SDK probes there for thread stacks), alias and heap above it. */
  CHECK(as.stack.base == as.code.base + as.code.size && as.stack.size >= ADDRESS_SPACE_32_STACK_SIZE);
  CHECK(as.tls_io.base + as.tls_io.size == ADDRESS_SPACE_32_CODE_END);
  CHECK(as.alias.base == ADDRESS_SPACE_32_CODE_END && as.heap.base == as.alias.base + as.alias.size);
  /* MapMemory may use the whole low gigabyte (Mario Kart 8 Deluxe's SDK
   * picked 0x3506a000, among Voland's TLS placement); 64-bit: the stack. */
  Address_Region map = address_space_map_stack_region(&as);
  CHECK(map.base == ADDRESS_SPACE_32_START && map.base + map.size == ADDRESS_SPACE_32_CODE_END);
  CHECK(address_region_contains(&map, 0x3506a000, 0x40000));
  CHECK_OK(address_space_init(NPDM_ADDRESS_SPACE_32_BIT_NO_RESERVED, CODE_BYTES, 0x77, &as));
  check_regions(&as, ADDRESS_SPACE_32_START, ADDRESS_SPACE_32_END);
  map = address_space_map_stack_region(&as);
  CHECK(map.base == ADDRESS_SPACE_32_START && map.base + map.size == ADDRESS_SPACE_32_CODE_END);
  CHECK(as.alias.size == 0 && as.heap.size == ADDRESS_SPACE_32_NO_RESERVED_HEAP_SIZE);
  CHECK(as.code.base == ADDRESS_SPACE_32_START && as.heap.base == ADDRESS_SPACE_32_CODE_END);
  /* A 64-bit-sized code image does not fit 4GB. */
  CHECK_CODE(address_space_init(NPDM_ADDRESS_SPACE_32_BIT, (uint64_t)3 << 30, 0, &as), RESULT_INVALID_ARGUMENT);

  /* address_region_contains, including the overflow edges. */
  const Address_Region r = {0x1000, 0x2000};
  CHECK(address_region_contains(&r, 0x1000, 0x2000));
  CHECK(address_region_contains(&r, 0x2FFF, 1));
  CHECK(address_region_contains(&r, 0x3000, 0));
  CHECK(!address_region_contains(&r, 0x0FFF, 1));
  CHECK(!address_region_contains(&r, 0x2FFF, 2));
  CHECK(!address_region_contains(&r, 0x3001, 0));
  CHECK(!address_region_contains(&r, 0x1000, UINT64_MAX));
  CHECK(!address_region_contains(&r, UINT64_MAX, 1));
  CHECK(!address_region_contains(NULL, 0x1000, 1));
  return 0;
}

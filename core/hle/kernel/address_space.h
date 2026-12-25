/**
 * Process address-space layout: the Horizon region carve-up. See
 * docs/DESIGN.md §12 ("Process bootstrap", step 3): "carve heap/alias/
 * stack regions per the Horizon layout; vmm answers the GetInfo region
 * queries from this same layout - one source of truth."
 *
 * This struct IS that source of truth. The bootstrap places NSOs, the
 * main-thread stack and TLS inside it; the memory HLE (SetHeapSize,
 * MapMemory, GetInfo - the next §25 checkboxes) reads region bases and
 * sizes from it and never recomputes them.
 *
 * Every NPDM address-space type is laid out: 39-bit (every modern title)
 * as below; 36-bit (titles built before system 2.0) and the two 32-bit
 * types (AArch32 titles) carve the same region kinds, with code and
 * thread stacks sharing a low window (see their constants).
 *
 * 39-bit layout, as Horizon lays it out (observed behavior; the numbers
 * are the kernel's per-address-space-type region sizes):
 *
 *   [ADDRESS_SPACE_39_START, ADDRESS_SPACE_39_END)   the "map"/ASLR region
 *     code      at the ASLR'd base: every NSO image, back to back
 *     (a gap of at least ADDRESS_SPACE_39_GAP_SIZE, never mapped: a memory
 *      query must not run from the last module's .bss into the heap)
 *     heap      ADDRESS_SPACE_39_HEAP_SIZE    (SetHeapSize)
 *     stack     ADDRESS_SPACE_39_STACK_SIZE   (thread stacks)
 *     tls_io    ADDRESS_SPACE_39_TLS_IO_SIZE  (TLS pages, transfer memory)
 *     modules   ADDRESS_SPACE_39_MODULES_SIZE (what nn::ro loads)
 *     alias     ADDRESS_SPACE_39_ALIAS_SIZE   (MapMemory mirrors)
 *
 *   Regions follow the code region in that order; ASLR shifts the code
 *   base (and thereby everything after it) by a random multiple of
 *   ADDRESS_SPACE_ASLR_GRANULE, up to ADDRESS_SPACE_39_SHIFT_MAX. Horizon
 *   also randomizes the ORDER of the four regions; Voland keeps the order
 *   fixed - the guest observes region bases only through GetInfo and never
 *   assumes an order, and a fixed order keeps failures reproducible from a
 *   seed. This order and the small shift put what games use most, all but
 *   the end of the 64GB alias region, in the first VMM_FLAT_BYTES (vmm.h),
 *   where compiled code translates an address with one load.
 *
 * ASLR is seeded by the caller: `aslr_seed == 0` disables it (code at
 * ADDRESS_SPACE_39_START - what tests, traces and the debugger want);
 * any other seed gives a deterministic, reproducible layout. The
 * platform supplies entropy; the core never reads a host RNG (§3).
 */
#ifndef SWITCH_HLE_KERNEL_ADDRESS_SPACE_H
#define SWITCH_HLE_KERNEL_ADDRESS_SPACE_H

#include <stdbool.h>
#include <stdint.h>

#include "common/result.h"
#include "hle/loader/npdm.h"

#define ADDRESS_SPACE_39_START ((uint64_t)0x8000000)        /* 128MB */
#define ADDRESS_SPACE_39_END ((uint64_t)1 << 39)            /* 512GB */
#define ADDRESS_SPACE_39_ALIAS_SIZE ((uint64_t)0x1000000000) /* 64GB */
#define ADDRESS_SPACE_39_HEAP_SIZE ((uint64_t)0x180000000)   /* 6GB */
#define ADDRESS_SPACE_39_STACK_SIZE ((uint64_t)0x80000000)   /* 2GB */
#define ADDRESS_SPACE_39_TLS_IO_SIZE ((uint64_t)0x40000000)  /* 1GB (Horizon: 64GB, which no svc tells the guest) */
#define ADDRESS_SPACE_39_GAP_SIZE ((uint64_t)0x200000)       /* 2MB, and up to as much again to align the heap */
#define ADDRESS_SPACE_39_MODULES_SIZE ((uint64_t)0x20000000) /* 512MB */
#define ADDRESS_SPACE_39_SHIFT_MAX ((uint64_t)0x40000000)    /* 1GB */

/* The 36-bit layout (NPDM_ADDRESS_SPACE_64_BIT_36: early titles built
 * before system 2.0), carved like the 32-bit ones: code and thread stacks
 * share the low window [ADDRESS_SPACE_36_START, ADDRESS_SPACE_36_CODE_END)
 * - code at its base, the stack region after it to the window's end -
 * and alias, heap and TLS/IO follow above the window. Those SDKs predate
 * svcGetInfo's stack-region query: they pick MapMemory stack destinations
 * anywhere in the low window themselves (Breath of the Wild aborted when
 * every pick was refused), and the window is where they expect their
 * code (with its code shifted to 0xbd7a00000, the game's rtld jumped to
 * 0). So, as for 32-bit titles, no ASLR shift. */
#define ADDRESS_SPACE_36_START ((uint64_t)0x8000000)        /* 128MB */
#define ADDRESS_SPACE_36_CODE_END ((uint64_t)0x80000000)    /* 2GB */
#define ADDRESS_SPACE_36_END ((uint64_t)1 << 36)            /* 64GB */
#define ADDRESS_SPACE_36_ALIAS_SIZE ((uint64_t)0x180000000)  /* 6GB */
#define ADDRESS_SPACE_36_HEAP_SIZE ((uint64_t)0x180000000)   /* 6GB */
#define ADDRESS_SPACE_36_TLS_IO_SIZE ((uint64_t)0x80000000)  /* 2GB */

/* The 32-bit layouts (NPDM_ADDRESS_SPACE_32_BIT and _32_BIT_NO_RESERVED,
 * AArch32 titles), as Horizon carves them: the low gigabyte [2MB, 1GB) is
 * the code region - the modules, then the stack region in what is left of
 * it (a 32-bit SDK places thread stacks there by probing random addresses
 * with svcQueryMemory, without asking svcGetInfo), then the TLS pages at
 * its top. Alias and heap follow from 1GB. "No reserved" drops the 1GB
 * alias region and gives the heap that room. */
#define ADDRESS_SPACE_32_START ((uint64_t)0x200000)          /* 2MB */
#define ADDRESS_SPACE_32_CODE_END ((uint64_t)0x40000000)    /* 1GB */
#define ADDRESS_SPACE_32_END ((uint64_t)1 << 32)            /* 4GB */
#define ADDRESS_SPACE_32_ALIAS_SIZE ((uint64_t)0x40000000)   /* 1GB */
#define ADDRESS_SPACE_32_HEAP_SIZE ((uint64_t)0x40000000)    /* 1GB */
#define ADDRESS_SPACE_32_NO_RESERVED_ALIAS_SIZE ((uint64_t)0)
#define ADDRESS_SPACE_32_NO_RESERVED_HEAP_SIZE ((uint64_t)0x80000000) /* 2GB */
#define ADDRESS_SPACE_32_STACK_SIZE ((uint64_t)0x10000000)   /* 256MB */
#define ADDRESS_SPACE_32_TLS_IO_SIZE ((uint64_t)0x10000000)  /* 256MB */

/* ASLR shifts the code base in multiples of this (2MB: Horizon's region
 * randomization granule). */
#define ADDRESS_SPACE_ASLR_GRANULE ((uint64_t)0x200000)

typedef struct Address_Region {
  uint64_t base; /* page-aligned */
  uint64_t size; /* bytes, page multiple; [base, base + size) */
} Address_Region;

typedef struct Address_Space {
  NPDM_Address_Space type;
  Address_Region aslr;   /* the whole usable space; GetInfo AslrRegion */
  Address_Region code;   /* NSO images; sized to what the bootstrap asked for */
  Address_Region alias;  /* GetInfo AliasRegion */
  Address_Region heap;   /* GetInfo HeapRegion */
  Address_Region stack;  /* GetInfo StackRegion */
  Address_Region tls_io; /* TLS pages, transfer memory */
} Address_Space;

/* Lays out the regions for `type` around a code region of `code_size`
 * bytes (rounded up to a page; must be > 0).
 *   RESULT_INVALID_ARGUMENT NULL out; code_size == 0; the code region
 *                           plus the fixed regions do not fit the space
 *   RESULT_NOT_IMPLEMENTED  a 32-bit (AArch32) address space type
 * Pure: no I/O, no allocation, no vmm calls. */
Error address_space_init(NPDM_Address_Space type, uint64_t code_size,
                         uint64_t aslr_seed, Address_Space *out);

/* True if [gva, gva + size) lies entirely inside `region`. Overflow-safe. */
bool address_region_contains(const Address_Region *region, uint64_t gva, uint64_t size);

/* Where svcMapMemory may place a destination: the stack region, except in
 * a 32-bit space, where Horizon's stack region is the whole low gigabyte
 * [2MB, 1GB) (free pages only; the modules and TLS pages are in use) - a
 * 32-bit SDK probes for a free range anywhere in it, so a Mario Kart 8
 * Deluxe stack landed above Voland's own stack placement and was refused.
 * A 36-bit space likewise: its whole low window [128MB, 2GB). */
Address_Region address_space_map_stack_region(const Address_Space *as);

#endif /* SWITCH_HLE_KERNEL_ADDRESS_SPACE_H */

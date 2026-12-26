/**
 * Unit tests for core/hle/loader/title_fixes.c: a fix is written only into
 * the module it expects, a module's fixes find room beside each other, and
 * Pokemon Scarlet's routines, run on the interpreter over an image that
 * holds nothing but the hook, give every answer of their tables with no
 * other register or memory touched: the TM machine's table held until the
 * item table has started, and an object not set up while only some of its
 * pieces have arrived.
 */
#define _POSIX_C_SOURCE 200809L /* setenv under -std=c11 */
#define CHECK_NAME "title_fixes_test"
#include "check.h"

#include "common/layout.h"
#include "common/vmm.h"
#include "cpu/cpu.h"
#include "hle/loader/title_fixes.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BASE_GVA 0x8004000ull
#define OBJECT_GVA 0x100000ull
#define HOOK_PA 0x0ull
#define ROUTINE_PA 0x1000ull
#define STATE_PA 0x2000ull
#define OBJECT_PA 0x3000ull
#define COMPONENT_READY 0x140u
#define COMPONENT_NAME 0xA0u
#define A64_B_SELF 0x14000000u /* b . */
#define COMPONENT_REG 19u
#define PIECES_FINISHED 0x7C1u
#define LIST_BEGIN 0x638u
#define LIST_END 0x640u
#define QUEUE_BEGIN 0x670u
#define QUEUE_END 0x678u
#define PIECE_BYTES 0x20u
#define OWNER_REG 0u
#define ITEM_ORDER_FIX 0u /* the module's fixes, by index */
#define PIECES_FIX 1u
#define SCARLET_FIX_COUNT 2u
#define FIRST_FREE_REG 8u /* x8-x10: the answer and two the routine may use */
#define LAST_FREE_REG 10u
#define REG_COUNT 31u
#define SENTINEL(r) (0xA5A5000000000000ull + (r))
#define RUN_CYCLES 200u        /* more than the routine, then it spins at hook + 4 */
#define PAGE_OF(offset) ((uint64_t)(offset) & ~(uint64_t)VMM_PAGE_OFFSET_MASK)

static const uint8_t k_scarlet_id[NSO_MODULE_ID_SIZE] = {0xCA, 0x44, 0xE7, 0xDD, 0x62, 0xE6, 0x1A, 0x2A, 0x4E, 0x88,
                                                         0x89, 0xB3, 0x31, 0x9A, 0xE1, 0x73, 0x37, 0x57, 0x70, 0xFD};

static uint64_t max64(uint64_t a, uint64_t b) { return a > b ? a : b; }

/* An image with the hook's instruction in place and nothing else. */
static uint8_t *make_image(const Title_Fix *fix, uint64_t *size) {
  *size = PAGE_OF(max64(max64(fix->hook_offset, fix->routine_offset), fix->state_offset)) + VMM_PAGE_SIZE;
  uint8_t *image = calloc(1, (size_t)*size);
  CHECK(image != NULL);
  memcpy(image + fix->hook_offset, &fix->hook_original, sizeof(fix->hook_original));
  return image;
}

static void test_find(void) {
  for (uint32_t i = 0; i < SCARLET_FIX_COUNT; i++) CHECK(title_fix_find(k_scarlet_id, i) != NULL);
  CHECK(title_fix_find(k_scarlet_id, SCARLET_FIX_COUNT) == NULL);
  uint8_t other[NSO_MODULE_ID_SIZE];
  memcpy(other, k_scarlet_id, sizeof(other));
  other[NSO_MODULE_ID_SIZE - 1u] ^= 1u; /* the whole id counts */
  CHECK(title_fix_find(other, 0) == NULL);
}

/* Refused with the image untouched. */
static void check_refused(const Title_Fix *fix, uint8_t *image, uint64_t size, uint64_t given) {
  uint8_t *before = malloc((size_t)size);
  CHECK(before != NULL);
  memcpy(before, image, (size_t)size);
  CHECK(!title_fix_apply(fix, image, given));
  CHECK(memcmp(before, image, (size_t)size) == 0);
  free(before);
}

static void test_refusals(const Title_Fix *fix) {
  uint64_t size = 0;
  uint8_t *image = make_image(fix, &size);
  check_refused(fix, image, size, 0);
  check_refused(fix, image, size, fix->hook_offset + 2u);
  check_refused(fix, image, size, fix->routine_offset + fix->routine_words * sizeof(uint32_t)); /* no room for the way back */
  if (fix->state_bytes) check_refused(fix, image, size, fix->state_offset);
  const uint64_t busy[] = {fix->hook_offset, fix->routine_offset,
                           fix->routine_offset + fix->routine_words * sizeof(uint32_t), fix->state_offset};
  const size_t busy_count = sizeof(busy) / sizeof(busy[0]) - (fix->state_bytes ? 0u : 1u);
  for (size_t i = 0; i < busy_count; i++) {
    image[busy[i]] ^= 1u; /* another instruction, or space in use */
    check_refused(fix, image, size, size);
    image[busy[i]] ^= 1u;
  }
  CHECK(title_fix_apply(fix, image, size));
  check_refused(fix, image, size, size); /* not twice */
  free(image);
}

typedef struct Rig {
  VMM_Context *vmm;
  const CPU_Backend *cpu;
  CPU_State *state;
  uint64_t hook_gva;
} Rig;

/* The patched hook, routine and state pages and one object page, on the interpreter. */
static Rig rig_create(const Title_Fix *fix) {
  uint64_t size = 0;
  uint8_t *image = make_image(fix, &size);
  const uint32_t spin = A64_B_SELF;
  memcpy(image + fix->hook_offset + sizeof(spin), &spin, sizeof(spin));
  CHECK(title_fix_apply(fix, image, size));

  Rig rig = {.vmm = vmm_create(), .cpu = &CPU_BACKEND_INTERPRETER, .hook_gva = BASE_GVA + fix->hook_offset};
  CHECK(rig.vmm != NULL);
  const struct { uint32_t offset; uint64_t pa; uint32_t perm; } pages[] = {
      {fix->hook_offset, HOOK_PA, VMM_PERM_RX},
      {fix->routine_offset, ROUTINE_PA, VMM_PERM_RX},
      {fix->state_offset, STATE_PA, VMM_PERM_RW}};
  const size_t page_count = sizeof(pages) / sizeof(pages[0]) - (fix->state_bytes ? 0u : 1u);
  for (size_t i = 0; i < page_count; i++) {
    CHECK_OK(vmm_map(rig.vmm, BASE_GVA + PAGE_OF(pages[i].offset), pages[i].pa, VMM_PAGE_SIZE, pages[i].perm));
    CHECK_OK(vmm_write_physical(rig.vmm, pages[i].pa, image + PAGE_OF(pages[i].offset), VMM_PAGE_SIZE));
  }
  CHECK_OK(vmm_map(rig.vmm, OBJECT_GVA, OBJECT_PA, VMM_PAGE_SIZE, VMM_PERM_RW));
  rig.state = rig.cpu->create(rig.vmm, NULL);
  CHECK(rig.state != NULL);
  free(image);
  return rig;
}

static void rig_destroy(Rig *rig) {
  rig->cpu->destroy(rig->state);
  vmm_destroy(rig->vmm);
}

/* Runs from the hook to the instruction after it with the object's address
 * in `object_reg`; the answer in x8. */
static uint32_t run_hook(const Rig *rig, const uint8_t object[VMM_PAGE_SIZE], uint8_t object_reg) {
  CHECK_OK(vmm_write_physical(rig->vmm, OBJECT_PA, object, VMM_PAGE_SIZE));
  rig->cpu->set_pc(rig->state, rig->hook_gva);
  for (uint8_t r = 0; r < REG_COUNT; r++) rig->cpu->set_reg(rig->state, r, SENTINEL(r));
  rig->cpu->set_reg(rig->state, object_reg, OBJECT_GVA);
  CHECK(rig->cpu->run(rig->state, RUN_CYCLES) == CPU_EXIT_CYCLES_ELAPSED);
  CHECK(rig->cpu->get_pc(rig->state) == rig->hook_gva + sizeof(uint32_t));
  for (uint8_t r = 0; r < REG_COUNT; r++) {
    if (r >= FIRST_FREE_REG && r <= LAST_FREE_REG) continue;
    CHECK(rig->cpu->get_reg(rig->state, r) == (r == object_reg ? OBJECT_GVA : SENTINEL(r)));
  }
  uint8_t after[VMM_PAGE_SIZE];
  CHECK_OK(vmm_read_physical(rig->vmm, OBJECT_PA, after, sizeof(after)));
  CHECK(memcmp(after, object, sizeof(after)) == 0);
  return (uint32_t)rig->cpu->get_reg(rig->state, FIRST_FREE_REG);
}

/* What the engine's ready check reads for a component of this name. */
static uint32_t ask(const Rig *rig, const char *name, uint8_t ready) {
  uint8_t object[VMM_PAGE_SIZE] = {0};
  memcpy(object + COMPONENT_NAME, name, strlen(name));
  object[COMPONENT_READY] = ready;
  return run_hook(rig, object, COMPONENT_REG);
}

static void put64(uint8_t *object, uint32_t offset, uint64_t value) { memcpy(object + offset, &value, sizeof(value)); }

/* The last step of "is it set up?" for an object with so many pieces in its list and in its queue. */
static uint32_t ask_set_up(const Rig *rig, uint8_t finished, uint32_t listed, uint32_t queued) {
  uint8_t object[VMM_PAGE_SIZE] = {0};
  object[PIECES_FINISHED] = finished;
  put64(object, LIST_BEGIN, OBJECT_GVA);
  put64(object, LIST_END, OBJECT_GVA + (uint64_t)listed * PIECE_BYTES);
  put64(object, QUEUE_BEGIN, OBJECT_GVA + VMM_PAGE_SIZE);
  put64(object, QUEUE_END, OBJECT_GVA + VMM_PAGE_SIZE + (uint64_t)queued * PIECE_BYTES);
  return run_hook(rig, object, OWNER_REG);
}

/* The page after .bss holds the fix's byte and nothing else. */
static void check_state(const Rig *rig, const Title_Fix *fix, uint8_t expected) {
  uint8_t page[VMM_PAGE_SIZE];
  CHECK_OK(vmm_read_physical(rig->vmm, STATE_PA, page, sizeof(page)));
  for (uint32_t i = 0; i < sizeof(page); i++)
    CHECK(page[i] == (i == (fix->state_offset & VMM_PAGE_OFFSET_MASK) ? expected : 0));
}

static bool is_original(const Title_Fix *fix, const uint8_t *image) {
  return memcmp(image + fix->hook_offset, &fix->hook_original, sizeof(fix->hook_original)) == 0;
}

/* What the loader calls: only the right module, only when switched on, and
 * all of its fixes. */
static void test_patch_module(void) {
  const Title_Fix *order = title_fix_find(k_scarlet_id, ITEM_ORDER_FIX), *pieces = title_fix_find(k_scarlet_id, PIECES_FIX);
  uint64_t size = 0; /* the first fix's state lies past everything of the second */
  uint8_t *image = make_image(order, &size), other[NSO_MODULE_ID_SIZE] = {0};
  CHECK(size > pieces->hook_offset && size > pieces->routine_offset);
  memcpy(image + pieces->hook_offset, &pieces->hook_original, sizeof(pieces->hook_original));
  title_fixes_patch_module(other, image, size);
  CHECK(is_original(order, image) && is_original(pieces, image));
  CHECK(setenv("VOLAND_TITLE_FIXES", "0", 1) == 0);
  title_fixes_patch_module(k_scarlet_id, image, size);
  CHECK(is_original(order, image) && is_original(pieces, image));
  CHECK(unsetenv("VOLAND_TITLE_FIXES") == 0);
  title_fixes_patch_module(k_scarlet_id, image, size);
  CHECK(!is_original(order, image) && !is_original(pieces, image));
  free(image);
}

static void test_scarlet_pieces(const Title_Fix *fix) {
  Rig rig = rig_create(fix);
  for (uint32_t listed = 0; listed <= 2u; listed++)
    for (uint32_t queued = 0; queued <= 3u; queued++) {
      CHECK(ask_set_up(&rig, 0, listed, queued) == 0);
      /* No only with pieces on both sides; an object with all of them queued counts as set up. */
      CHECK(ask_set_up(&rig, 1, listed, queued) == (listed && queued ? 0u : 1u));
    }
  rig_destroy(&rig);
}

static void test_scarlet_order(const Title_Fix *fix) {
  Rig rig = rig_create(fix);
  static const char k_items[] = "C6BC8418E8E071EE6", k_tms[] = "C75C4EA6382BB29CA", k_other[] = "C11AAB7F72B54DA24";
  CHECK(ask(&rig, k_other, 0) == 0);
  CHECK(ask(&rig, k_other, 1) == 1);
  CHECK(ask(&rig, k_tms, 0) == 0);
  CHECK(ask(&rig, k_tms, 1) == 0);   /* loaded first: held */
  CHECK(ask(&rig, k_items, 0) == 0); /* not loaded yet: does not count as started */
  CHECK(ask(&rig, k_tms, 1) == 0);
  check_state(&rig, fix, 0);
  CHECK(ask(&rig, k_items, 1) == 1);
  check_state(&rig, fix, 1);
  CHECK(ask(&rig, k_tms, 0) == 0);
  CHECK(ask(&rig, k_tms, 1) == 1);
  CHECK(ask(&rig, k_other, 1) == 1);
  rig_destroy(&rig);
}

int main(void) {
  CHECK_OK(layout_create());
  test_find();
  const Title_Fix *order = title_fix_find(k_scarlet_id, ITEM_ORDER_FIX), *pieces = title_fix_find(k_scarlet_id, PIECES_FIX);
  test_refusals(order);
  test_refusals(pieces);
  test_patch_module();
  test_scarlet_order(order);
  test_scarlet_pieces(pieces);
  layout_destroy();
  printf("[title_fixes_test] passed\n");
  return 0;
}

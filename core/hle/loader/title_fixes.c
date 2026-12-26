/**
 * Built-in title fixes. See title_fixes.h for when one is justified.
 */
#include "hle/loader/title_fixes.h"

#include "common/log.h"

#include <stdlib.h>
#include <string.h>

#define A64_WORD_BYTES 4u
#define A64_B 0x14000000u /* B, a signed 26-bit word offset */
#define A64_B_OFFSET_MASK 0x03FFFFFFu
#define A64_B_REACH_BYTES (128ll * 1024 * 1024)

/*
 * Pokemon Scarlet 1.0.0, about one start in twenty: while the title screen
 * loads the game, two groups of script components load side by side and
 * start in the order they finish loading. The TM machine's recipe table
 * (component C75C4EA6...) builds its rows from the item table's manager
 * (C6BC8418...), which exists once that component has started; it does not
 * check, and nothing makes it wait. The groups finish 10 to 150 ms apart,
 * and rarely the other way round. The script error ends the main thread.
 *
 * The hook is where the engine asks a component waiting to start whether
 * it is ready (its byte 0x140; "no" asks again next frame). x19 is the
 * component, its name's text is at 0xA0. x8-x10 are free there. The item
 * table's start runs right after its "yes", on the thread that asks for
 * all of them. The byte then stays set as long as the process runs, as the
 * game's manager does. A world with the TM table and no item table would
 * wait here for ever instead of failing; none is known.
 *
 *     ldrb w8, [x19, #0x140]    the replaced instruction
 *     cbz  w8, out
 *     ldr  x9, [x19, #0xA0]     the first eight characters
 *     x10 = "C6BC8418"
 *     cmp  x9, x10
 *     b.eq item
 *     x10 = "C75C4EA6"
 *     cmp  x9, x10
 *     b.ne out
 *     adrp x9, state            the TM table: ready once the items are
 *     ldrb w8, [x9, #0xE40]
 *     b    out
 *   item:
 *     adrp x9, state            the item table starts now
 *     add  x9, x9, #0xE40
 *     mov  w8, #1
 *     strb w8, [x9]
 *   out:
 */
static const uint32_t k_scarlet_item_table_first[] = {
    0x39450268u, 0x340002A8u, 0xF9405269u, 0xD286C86Au, 0xF2A8684Au, 0xF2C6870Au, 0xF2E7062Au, 0xEB0A013Fu,
    0x54000140u, 0xD286E86Au, 0xF2A866AAu, 0xF2C8A68Au, 0xF2E6C82Au, 0xEB0A013Fu, 0x54000101u, 0xD0009EC9u,
    0x39790128u, 0x14000005u, 0xD0009EC9u, 0x91390129u, 0x52800028u, 0x39000128u,
};

/*
 * Pokemon Scarlet 1.0.0, about one start in forty: a loading thread builds
 * an object from a template and queues its pieces one by one. Every frame
 * the object's update moves what the queue (0x670 to 0x678) holds into the
 * object's list (0x638 to 0x640) and then notes, in byte 0x7C1, whether
 * every piece in the list is finished. The question "is it set up?"
 * answers no while the template is being worked on, then with that note.
 * When an update fell between two pieces of the player and the first one
 * finished at once, the note says yes for one piece while the others wait
 * in the queue; if the question comes before the next update, the player's
 * script, a later piece, is looked up a frame after that without a check.
 * The script error ends the main thread.
 *
 * So an object with some pieces in its list and others in its queue is not
 * set up. An object with all of them in the queue has not had an update
 * yet and keeps the engine's answer. (The engine's own "still loading"
 * byte, 0x720, is no substitute: it holds other objects back for up to two
 * seconds, and scripts that ask only once then fail.)
 *
 * The routine is the last step of the question: x0 is the object, x8 the
 * answer; x9, x10 and the flags are free.
 *
 *   ldrb w8, [x0, #0x7C1]     the replaced instruction
 *   ldr  x9, [x0, #0x670]
 *   ldr  x10, [x0, #0x678]
 *   cmp  x9, x10
 *   b.eq out                  nothing waits
 *   ldr  x9, [x0, #0x638]
 *   ldr  x10, [x0, #0x640]
 *   cmp  x9, x10
 *   b.eq out                  nothing has arrived
 *   mov  w8, wzr
 * out:
 */
static const uint32_t k_scarlet_partly_arrived[] = {0x395F0408u, 0xF9433809u, 0xF9433C0Au, 0xEB0A013Fu, 0x540000C0u,
                                                 0xF9431C09u, 0xF943200Au, 0xEB0A013Fu, 0x54000040u, 0x2A1F03E8u};

#define ROUTINE(words) .routine = (words), .routine_words = sizeof(words) / sizeof((words)[0])
#define SCARLET_1_0_0 \
  { 0xCA, 0x44, 0xE7, 0xDD, 0x62, 0xE6, 0x1A, 0x2A, 0x4E, 0x88, 0x89, 0xB3, 0x31, 0x9A, 0xE1, 0x73, 0x37, 0x57, 0x70, 0xFD }

/* The routines sit against the code page's very end: cheats take the start of the tail. */
static const Title_Fix k_fixes[] = {
    {.name = "the item table starts before the TM machine's",
     .module_id = SCARLET_1_0_0,
     .hook_offset = 0x1AEA3F4u,
     .hook_original = 0x39450268u,
     .routine_offset = 0x301AFA4u,
     ROUTINE(k_scarlet_item_table_first),
     .state_offset = 0x43F4E40u,
     .state_bytes = 1u},
    {.name = "an object with only some of its pieces is not set up",
     .module_id = SCARLET_1_0_0,
     .hook_offset = 0x26B39ECu,
     .hook_original = 0x395F0408u,
     .routine_offset = 0x301AF78u,
     ROUTINE(k_scarlet_partly_arrived)},
};

const Title_Fix *title_fix_find(const uint8_t module_id[NSO_MODULE_ID_SIZE], uint32_t index) {
  for (size_t i = 0; i < sizeof(k_fixes) / sizeof(k_fixes[0]); i++)
    if (memcmp(k_fixes[i].module_id, module_id, NSO_MODULE_ID_SIZE) == 0 && index-- == 0) return &k_fixes[i];
  return NULL;
}

static bool inside(uint64_t offset, uint64_t bytes, uint64_t size) {
  return bytes <= size && offset <= size - bytes;
}

static bool all_zero(const uint8_t *bytes, uint64_t count) {
  for (uint64_t i = 0; i < count; i++)
    if (bytes[i]) return false;
  return true;
}

static void put_word(uint8_t *image, uint64_t offset, uint32_t word) {
  memcpy(image + offset, &word, sizeof(word));
}

/* B from one image offset to another; false past the instruction's reach. */
static bool encode_branch(uint64_t from, uint64_t to, uint32_t *out) {
  const int64_t distance = (int64_t)to - (int64_t)from;
  if (distance < -A64_B_REACH_BYTES || distance >= A64_B_REACH_BYTES) return false;
  *out = A64_B | ((uint32_t)(distance / (int64_t)A64_WORD_BYTES) & A64_B_OFFSET_MASK);
  return true;
}

bool title_fix_apply(const Title_Fix *fix, uint8_t *image, uint64_t size) {
  const uint64_t body_bytes = (uint64_t)fix->routine_words * A64_WORD_BYTES;
  const uint64_t back_offset = fix->routine_offset + body_bytes;
  if (fix->hook_offset % A64_WORD_BYTES || fix->routine_offset % A64_WORD_BYTES) return false;
  if (!inside(fix->hook_offset, A64_WORD_BYTES, size) ||
      !inside(fix->routine_offset, body_bytes + A64_WORD_BYTES, size) ||
      !inside(fix->state_offset, fix->state_bytes, size))
    return false;
  uint32_t original = 0, there = 0, back = 0;
  memcpy(&original, image + fix->hook_offset, sizeof(original));
  if (original != fix->hook_original || !all_zero(image + fix->routine_offset, body_bytes + A64_WORD_BYTES) ||
      !all_zero(image + fix->state_offset, fix->state_bytes))
    return false;
  if (!encode_branch(fix->hook_offset, fix->routine_offset, &there) ||
      !encode_branch(back_offset, (uint64_t)fix->hook_offset + A64_WORD_BYTES, &back))
    return false;
  for (uint32_t i = 0; i < fix->routine_words; i++)
    put_word(image, fix->routine_offset + (uint64_t)i * A64_WORD_BYTES, fix->routine[i]);
  put_word(image, back_offset, back);
  put_word(image, fix->hook_offset, there);
  return true;
}

void title_fixes_patch_module(const uint8_t module_id[NSO_MODULE_ID_SIZE], uint8_t *image, uint64_t size) {
  const char *setting = getenv("VOLAND_TITLE_FIXES");
  const bool off = setting && setting[0] == '0';
  const Title_Fix *fix = NULL;
  for (uint32_t i = 0; (fix = title_fix_find(module_id, i)) != NULL; i++) {
    if (off) log_notice("title fix off (VOLAND_TITLE_FIXES=0): %s", fix->name);
    else if (title_fix_apply(fix, image, size)) log_notice("title fix applied: %s", fix->name);
    else log_warn("title fix skipped, the module differs from what it expects: %s", fix->name);
  }
}

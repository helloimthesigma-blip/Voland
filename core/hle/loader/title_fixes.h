/**
 * Built-in fixes for races in a title's own code (docs/DESIGN.md §12).
 *
 * A game can depend on an order nothing in it enforces: two chains of work
 * that a console happens to finish in one order and Voland, whose cores do
 * not run at a console's relative speeds, now and then finishes in the
 * other. No emulated behaviour is wrong there, so nothing in the core can
 * be corrected, and the game stops with its own error. This table holds
 * the missing "wait for the other one".
 *
 * It is a last resort, for a cause established in the title's code. Each
 * entry names one build by its full module id, checks the instruction it
 * replaces and that the space it uses is empty, and changes nothing when
 * either differs (an updated game, or a mod that got there first). The
 * routines are Voland's own; no game code or data is stored here. This is
 * not a mod list (§19): no gameplay or graphics changes belong in it.
 *
 * VOLAND_TITLE_FIXES=0 turns the table off, for A/B runs. It is read when
 * the program loads; a save state brings back the code it was made with.
 */
#ifndef SWITCH_HLE_LOADER_TITLE_FIXES_H
#define SWITCH_HLE_LOADER_TITLE_FIXES_H

#include <stdbool.h>
#include <stdint.h>

#include "hle/loader/nso.h"

typedef struct Title_Fix {
  const char *name; /* for the log */
  uint8_t module_id[NSO_MODULE_ID_SIZE];
  uint32_t hook_offset;    /* the instruction replaced by a branch to the routine */
  uint32_t hook_original;  /* what must be there */
  uint32_t routine_offset; /* zero bytes at the end of the last code page */
  const uint32_t *routine; /* A64; a branch back to hook_offset + 4 is appended */
  uint32_t routine_words;
  uint32_t state_offset;   /* zero bytes after .bss, in its last page */
  uint32_t state_bytes;    /* 0: the routine keeps nothing */
} Title_Fix;

/* The module's fix number `index`, or NULL past its last one. */
const Title_Fix *title_fix_find(const uint8_t module_id[NSO_MODULE_ID_SIZE], uint32_t index);

/* Writes `fix` into a module image (offset 0 = the module base). False,
 * with the image untouched, when a range lies outside it or does not hold
 * what the fix expects. */
bool title_fix_apply(const Title_Fix *fix, uint8_t *image, uint64_t size);

/* Applies all of the module's fixes, each on its own, and logs the outcome. */
void title_fixes_patch_module(const uint8_t module_id[NSO_MODULE_ID_SIZE], uint8_t *image, uint64_t size);

#endif /* SWITCH_HLE_LOADER_TITLE_FIXES_H */

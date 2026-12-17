/**
 * Where a frame's time goes (diagnostics, VOLAND_TIMELINE=1): every thread's
 * runs, waits and wakes, the GPU thread's work and the presents, each with
 * the host time, in one ring. timeline_dump logs the ring ("[tl]" lines);
 * platform/web/tools/timeline.py follows the critical path through it.
 */
#ifndef SWITCH_COMMON_TIMELINE_H
#define SWITCH_COMMON_TIMELINE_H

#include <stdbool.h>
#include <stdint.h>

typedef enum Timeline_Kind {
  TIMELINE_RUN = 'R',      /* core a starts thread b (not the one it ran last) */
  TIMELINE_IDLE = 'I',     /* core a has nothing to run */
  TIMELINE_BLOCK = 'B',    /* thread a waits: b = Wait_Kind << 32 | address or first handle */
  TIMELINE_WAKE = 'W',     /* thread a may run again: b = the waking thread, ~0 = a device */
  TIMELINE_GPU = 'G',      /* the GPU thread: a = 1 record starts, 0 ends; b = call number */
  TIMELINE_LAND = 'L',     /* waiting for texels: a = 1 starts, 0 ends */
  TIMELINE_SYNCPOINT = 'S',/* syncpoint a advances */
  TIMELINE_SUBMIT = 'Q',   /* a submission is queued by thread a: b = call number */
  TIMELINE_FRAME = 'F',    /* a frame is queued: a = 1 wait for the one before starts, 0 ends; b = the thread */
  TIMELINE_PRIORITY = 'P', /* at the dump: thread a, b = priority << 8 | guest core */
} Timeline_Kind;

bool timeline_on(void);
void timeline_note(Timeline_Kind kind, uint32_t a, uint64_t b);
/* Stops recording while it logs the ring, oldest first, then clears it. */
void timeline_dump(void);

#endif

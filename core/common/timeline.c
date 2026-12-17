#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 */
/** See timeline.h. */
#include "common/timeline.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "common/log.h"

#define TIMELINE_EVENTS 65536u /* a few seconds of Breath of the Wild */
#define TIMELINE_LINE_EVENTS 24u
#define TIMELINE_LINE_BYTES 1000u
#define NS_PER_US 1000u

typedef struct Timeline_Event {
  uint64_t ns, b;
  uint32_t a, kind;
} Timeline_Event;

static Timeline_Event g_ring[TIMELINE_EVENTS];
static uint32_t g_next;
static bool g_paused;

bool timeline_on(void) {
  static int32_t on = -1;
  if (on < 0) on = getenv("VOLAND_TIMELINE") && getenv("VOLAND_TIMELINE")[0] == '1';
  return on;
}

void timeline_note(Timeline_Kind kind, uint32_t a, uint64_t b) {
  if (!timeline_on() || __atomic_load_n(&g_paused, __ATOMIC_RELAXED)) return;
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  const uint32_t at = __atomic_fetch_add(&g_next, 1u, __ATOMIC_RELAXED) % TIMELINE_EVENTS;
  g_ring[at] = (Timeline_Event){(uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec, b, a, (uint32_t)kind};
}

void timeline_dump(void) {
  if (!timeline_on()) return;
  __atomic_store_n(&g_paused, true, __ATOMIC_RELAXED);
  const uint32_t end = __atomic_load_n(&g_next, __ATOMIC_RELAXED);
  const uint32_t count = end < TIMELINE_EVENTS ? end : TIMELINE_EVENTS;
  char line[TIMELINE_LINE_BYTES];
  size_t used = 0;
  for (uint32_t i = 0; i < count; i++) {
    const Timeline_Event *e = &g_ring[(end - count + i) % TIMELINE_EVENTS];
    const int n = snprintf(line + used, sizeof(line) - used, " %llx%c%x,%llx", (unsigned long long)(e->ns / NS_PER_US),
                           (char)e->kind, e->a, (unsigned long long)e->b);
    if (n > 0) used += (size_t)n;
    if (i % TIMELINE_LINE_EVENTS != TIMELINE_LINE_EVENTS - 1u && i + 1u != count) continue;
    log_warn("[tl]%s", line);
    used = 0;
  }
  __atomic_store_n(&g_next, 0u, __ATOMIC_RELAXED);
  __atomic_store_n(&g_paused, false, __ATOMIC_RELAXED);
}

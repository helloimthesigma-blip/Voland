/**
 * time - clocks and time zones (§12), backed by virtual time (§7).
 * Registered as time:u, time:a, time:s, time:r, time:su.
 *
 * The steady clock is the console's own: Unix seconds, `steady_base` (the
 * time the platform sets with emulator_set_rtc(); default TIME_DEFAULT_RTC,
 * a fixed date so headless runs are deterministic) plus the virtual time
 * since. Like a console's it runs on between a title's starts and through
 * sleep: time_catch_up() moves the base on after a pause or a loaded save
 * state. Every system clock (user, network, local, ephemeral) is the
 * steady clock plus `clock_offset`, what the title itself set the clock
 * by - so a pause never looks as if somebody had changed the clock. The
 * 0x1000-byte clock shared memory (libnx
 * reads the clocks straight from it on 6.0.0+) holds three seqlock'd
 * objects - steady base @0x00, user/local context @0x38, network context
 * @0x80 - plus the automatic-correction flag @0xC8; each is a u32 counter
 * then two copies, the reader taking copy (counter & 1).
 *
 * Time zones: the device's location is the host's offset from UTC, named
 * after it ("Etc/GMT+5", five hours west; "UTC"). LoadTimeZoneRule knows it,
 * UTC and Japan's names, and every whole-hour "Etc/GMT" name; its rule is
 * opaque to titles and carries the location's offset, which the conversions
 * that take a rule use. No daylight-saving rules of other places.
 */
#ifndef SWITCH_HLE_SERVICES_TIME_TIME_H
#define SWITCH_HLE_SERVICES_TIME_TIME_H

#include <stdbool.h>
#include <stdint.h>

#include "hle/kernel/ipc.h"
#include "hle/kernel/shared_memory.h"
#include "hle/services/sm/sm.h"

#define TIME_DEFAULT_RTC 1767225600ll /* 2026-01-01T00:00:00Z */
#define TIME_SHARED_MEMORY_BYTES 0x1000u
#define TIME_SHMEM_STEADY 0x00u
#define TIME_SHMEM_LOCAL_CONTEXT 0x38u
#define TIME_SHMEM_NETWORK_CONTEXT 0x80u
#define TIME_SHMEM_AUTOMATIC_CORRECTION 0xC8u
/* Newer SDKs' steady clock reads its continuous adjustment here (0x38
 * bytes per copy, read from Silksong's SDK at work) instead of the record
 * at 0x00: s64 a, b, c, d, e and the clock source id at +0x28; the steady
 * time is now_ns + max(((now_ns - a) * b >> c) + d, e). So d and e are the
 * steady base in ns, a to c zero: no adjustment of its rate. The
 * source id must match the contexts' or the read fails: left zero,
 * CLOCK_REALTIME failed (Silksong aborted on every save: std::system_error
 * from clock_gettime). */
#define TIME_SHMEM_CONTINUOUS_ADJUSTMENT 0xD0u
#define TIME_MODULE 116u
#define TIME_RESULT_OUT_OF_RANGE ((902u << 9) | TIME_MODULE)
#define TIME_RESULT_TIME_MISMATCH ((102u << 9) | TIME_MODULE) /* time points of two clock sources */
#define TIME_RESULT_TIME_NOT_FOUND ((200u << 9) | TIME_MODULE)

typedef struct Time_State {
  Service_Interface interface;
  Service_Interface system_clock;   /* object state: clock kind */
  Service_Interface steady_clock;
  Service_Interface time_zone;
  Shared_Memory_Pool *pool;
  Kernel_Shared_Memory *shared_memory;
  int64_t steady_base;              /* the steady clock (Unix seconds) at virtual time 0 */
  int64_t clock_offset;             /* the system clocks' seconds ahead of it (SetCurrentTime) */
  int32_t utc_offset;               /* the device location's seconds east of UTC */
} Time_State;

/* utc_offset: the one device location is a fixed offset from UTC (the
 * host's at boot; 0 headless) - games such as Animal Crossing show local
 * time from the calendar conversions. */
void time_init(Time_State *state, Shared_Memory_Pool *pool, int64_t rtc_at_boot, int32_t utc_offset);
/* The host's time is `unix_seconds` now, in a zone `utc_offset` east of
 * UTC: the steady clock, which stood still while the game was paused or
 * lay in a save state, moves on to it - never back. No guest thread may
 * be running. */
void time_catch_up(Time_State *state, HLE_Context *context, int64_t unix_seconds, int32_t utc_offset);
/* The console's clock now: POSIX seconds in the device location's time. */
int64_t time_local_now(const Time_State *state, const HLE_Context *context);
Error time_register(Time_State *state, SM_Registry *registry);

/* Proleptic-Gregorian conversions (UTC), exposed for tests. */
typedef struct Time_Calendar {
  int64_t year;
  uint32_t month, day, hour, minute, second; /* month/day 1-based */
  uint32_t weekday;                          /* 0 = Sunday */
  uint32_t yearday;                          /* 0-based */
} Time_Calendar;

Time_Calendar time_to_calendar(int64_t posix_seconds);
int64_t time_from_calendar(int64_t year, uint32_t month, uint32_t day, uint32_t hour, uint32_t minute,
                           uint32_t second);

#endif /* SWITCH_HLE_SERVICES_TIME_TIME_H */

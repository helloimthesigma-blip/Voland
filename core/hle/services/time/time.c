/**
 * time service: clocks over virtual time, the clock shared memory, and a
 * time zone service of fixed-offset locations. See time.h.
 */
#include "hle/services/time/time.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hle/kernel/scheduler.h"
#include "hle/services/service_util.h"

#define TIME_TICKS_PER_SECOND 19200000ull /* §7: CNTFRQ */
#define TIME_NS_PER_SECOND 1000000000ull
#define TIME_UUID_BYTES 16u
#define TIME_STEADY_POINT_BYTES 0x18u     /* s64 time_point + source id */
#define TIME_CONTEXT_BYTES 0x20u          /* s64 offset + steady point */
#define TIME_CALENDAR_BYTES 0x8u
#define TIME_ADDITIONAL_INFO_BYTES 0x18u
#define TIME_LOCATION_NAME_BYTES 0x24u
#define TIME_SNAPSHOT_LOCATION_NAME 0xA8u
#define TIME_RULE_BYTES 0x4000u
#define TIME_RULE_VERSION_BYTES 0x10u
#define TIME_SNAPSHOT_BYTES 0xD0u
#define TIME_INFO_UTC_OFFSET 0x14u     /* in CalendarAdditionalInfo */
#define TIME_SHMEM_COPY_OFFSET 0x8u        /* the two copies after the u32 counter, 8-aligned */
#define TIME_SHMEM_BOOL_COPY_OFFSET 0x4u   /* a bool's copies right after the counter */
#define TIME_ADJUSTMENT_BYTES 0x38u
#define TIME_ADJUSTMENT_ADDEND 0x18u       /* d and e in time.h */
#define TIME_ADJUSTMENT_LIMIT 0x20u
#define TIME_ADJUSTMENT_SOURCE_ID 0x28u
#define TIME_INITIAL_YEAR 2026u
/* In a SystemClockContext (the user clock's opens a ClockSnapshot). */
#define TIME_CONTEXT_SOURCE_ID 0x10u
/* In a ClockSnapshot. */
#define TIME_SNAPSHOT_NETWORK_TIME 0x48u
#define TIME_SNAPSHOT_STEADY_POINT 0x90u
#define TIME_SNAPSHOT_STEADY_SOURCE_ID 0x98u

/* Kinds of ISystemClock (object state). */
enum { CLOCK_USER = 0, CLOCK_NETWORK = 1, CLOCK_LOCAL = 2, CLOCK_EPHEMERAL = 3 };

/* The steady clock's source id; libnx checks the contexts carry it. The
 * last byte counts up when the clock's meaning changes (1 started at 0
 * with every process), so that time points a title saved earlier are not
 * compared with today's. */
static const uint8_t k_source_id[TIME_UUID_BYTES] = {0x56, 0x6F, 0x6C, 0x61, 0x6E, 0x64, 0x2D, 0x73,
                                                     0x74, 0x65, 0x61, 0x64, 0x79, 0x00, 0x00, 0x02};

static Time_State *state_of(Service_Object *self) { return (Time_State *)self->interface->service_state; }

static void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, sizeof(v)); }
static void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, sizeof(v)); }
static int64_t rd64s(const uint8_t *p) {
  int64_t v;
  memcpy(&v, p, sizeof(v));
  return v;
}

/* ------------------------------------------------------------------ */
/* Calendar math (UTC; days-from-civil over 400-year eras).            */
/* ------------------------------------------------------------------ */

#define DAYS_PER_ERA 146097
#define YEARS_PER_ERA 400
#define SECONDS_PER_DAY 86400
#define TIME_SECONDS_PER_HOUR 3600
#define EPOCH_SHIFT_DAYS 719468 /* 0000-03-01 to 1970-01-01 */

static int64_t floor_div(int64_t a, int64_t b) { return a / b - ((a % b != 0) && ((a < 0) != (b < 0))); }

int64_t time_from_calendar(int64_t year, uint32_t month, uint32_t day, uint32_t hour, uint32_t minute,
                           uint32_t second) {
  const int64_t y = year - (month <= 2u ? 1 : 0);
  const int64_t era = floor_div(y, YEARS_PER_ERA);
  const int64_t yoe = y - era * YEARS_PER_ERA;
  const int64_t mp = (int64_t)month + (month > 2u ? -3 : 9);
  const int64_t doy = (153 * mp + 2) / 5 + (int64_t)day - 1;
  const int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  const int64_t days = era * DAYS_PER_ERA + doe - EPOCH_SHIFT_DAYS;
  return days * SECONDS_PER_DAY + (int64_t)hour * 3600 + (int64_t)minute * 60 + (int64_t)second;
}

Time_Calendar time_to_calendar(int64_t posix_seconds) {
  Time_Calendar out;
  const int64_t days = floor_div(posix_seconds, SECONDS_PER_DAY);
  const int64_t secs = posix_seconds - days * SECONDS_PER_DAY;
  const int64_t z = days + EPOCH_SHIFT_DAYS;
  const int64_t era = floor_div(z, DAYS_PER_ERA);
  const int64_t doe = z - era * DAYS_PER_ERA;
  const int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const int64_t mp = (5 * doy + 2) / 153;
  const int64_t d = doy - (153 * mp + 2) / 5 + 1;
  const int64_t m = mp < 10 ? mp + 3 : mp - 9;
  out.year = yoe + era * YEARS_PER_ERA + (m <= 2 ? 1 : 0);
  out.month = (uint32_t)m;
  out.day = (uint32_t)d;
  out.hour = (uint32_t)(secs / 3600);
  out.minute = (uint32_t)(secs % 3600 / 60);
  out.second = (uint32_t)(secs % 60);
  out.weekday = (uint32_t)(floor_div(days + 4, 7) * -7 + days + 4); /* 1970-01-01 was a Thursday */
  out.yearday = (uint32_t)(days - floor_div(time_from_calendar(out.year, 1, 1, 0, 0, 0), SECONDS_PER_DAY));
  return out;
}

/* CalendarTime (8 bytes) + CalendarAdditionalInfo (0x18: weekday,
 * yearday, zone name[8], is_dst, seconds east of UTC) at utc_offset. */
static void encode_calendar(uint8_t out[TIME_CALENDAR_BYTES + TIME_ADDITIONAL_INFO_BYTES], int64_t posix,
                            int32_t utc_offset) {
  const Time_Calendar cal = time_to_calendar(posix + utc_offset);
  memset(out, 0, TIME_CALENDAR_BYTES + TIME_ADDITIONAL_INFO_BYTES);
  const uint16_t year = (uint16_t)cal.year;
  memcpy(out, &year, sizeof(year));
  out[2] = (uint8_t)cal.month;
  out[3] = (uint8_t)cal.day;
  out[4] = (uint8_t)cal.hour;
  out[5] = (uint8_t)cal.minute;
  out[6] = (uint8_t)cal.second;
  uint8_t *info = out + TIME_CALENDAR_BYTES;
  wr32(info, cal.weekday);
  wr32(info + 4, cal.yearday);
  memcpy(info + 8, "UTC", sizeof("UTC"));
  wr32(info + TIME_INFO_UTC_OFFSET, (uint32_t)utc_offset); /* DST 0 */
}

/* ------------------------------------------------------------------ */
/* Locations.                                                          */
/* ------------------------------------------------------------------ */

/* The location names (tz database) Voland tells apart, each a fixed offset
 * from UTC: the host gives an offset, not a name, and has no rules of
 * other places. Whole hours have the database's "Etc/GMT-9" names (their
 * sign is the other way round: nine hours EAST of UTC); the others are
 * these places'. */
#define TIME_MINUTES(hours, minutes) (((hours) * 60 + (minutes)) * 60)
#define TIME_ETC_PREFIX "Etc/GMT"
#define TIME_ETC_HOURS_MAX 14
typedef struct Time_Location {
  const char *name;
  int32_t utc_offset;
} Time_Location;
static const Time_Location k_locations[] = {
    {"UTC", 0},      {"GMT", 0},        {"Etc/UTC", 0},   {"Etc/GMT", 0},   {"Etc/UCT", 0},
    {"UCT", 0},      {"Zulu", 0},       {"Universal", 0}, {"Greenwich", 0}, {"Etc/Zulu", 0},
    {"JST", TIME_MINUTES(9, 0)}, {"Japan", TIME_MINUTES(9, 0)}, {"Asia/Tokyo", TIME_MINUTES(9, 0)},
    {"Pacific/Marquesas", -TIME_MINUTES(9, 30)}, {"America/St_Johns", -TIME_MINUTES(3, 30)},
    {"Asia/Tehran", TIME_MINUTES(3, 30)},        {"Asia/Kabul", TIME_MINUTES(4, 30)},
    {"Asia/Kolkata", TIME_MINUTES(5, 30)},       {"Asia/Kathmandu", TIME_MINUTES(5, 45)},
    {"Asia/Yangon", TIME_MINUTES(6, 30)},        {"Australia/Eucla", TIME_MINUTES(8, 45)},
    {"Australia/Darwin", TIME_MINUTES(9, 30)},   {"Australia/Lord_Howe", TIME_MINUTES(10, 30)},
    {"Pacific/Chatham", TIME_MINUTES(12, 45)},
};
#define TIME_LOCATION_COUNT (sizeof(k_locations) / sizeof(k_locations[0]))

/* The device's location: a name of its offset. An offset with none (a zone
 * in its summer half hour) gets the empty name, which loads as the device's
 * own rule all the same. */
static void device_location_name(const Time_State *s, char name[TIME_LOCATION_NAME_BYTES]) {
  memset(name, 0, TIME_LOCATION_NAME_BYTES);
  const int32_t hours = s->utc_offset / TIME_SECONDS_PER_HOUR;
  if (s->utc_offset != 0 && s->utc_offset % TIME_SECONDS_PER_HOUR == 0 && hours <= TIME_ETC_HOURS_MAX && hours >= -TIME_ETC_HOURS_MAX) {
    (void)snprintf(name, TIME_LOCATION_NAME_BYTES, TIME_ETC_PREFIX "%+d", -hours);
    return;
  }
  for (size_t i = 0; i < TIME_LOCATION_COUNT; i++) {
    if (k_locations[i].utc_offset != s->utc_offset) continue;
    (void)snprintf(name, TIME_LOCATION_NAME_BYTES, "%s", k_locations[i].name);
    return;
  }
}

/* The seconds east of UTC of a location name; false for one Voland does
 * not know. */
static bool location_offset(const char name[TIME_LOCATION_NAME_BYTES], int32_t *utc_offset) {
  for (size_t i = 0; i < TIME_LOCATION_COUNT; i++) {
    if (strcmp(name, k_locations[i].name) != 0) continue;
    *utc_offset = k_locations[i].utc_offset;
    return true;
  }
  const size_t prefix = sizeof(TIME_ETC_PREFIX) - 1u;
  if (strncmp(name, TIME_ETC_PREFIX, prefix) != 0 || (name[prefix] != '+' && name[prefix] != '-')) return false;
  char *end = NULL;
  const long hours = strtol(name + prefix, &end, 10);
  if (*end || hours > TIME_ETC_HOURS_MAX || hours < -TIME_ETC_HOURS_MAX) return false;
  *utc_offset = (int32_t)-hours * TIME_SECONDS_PER_HOUR;
  return true;
}

/* ------------------------------------------------------------------ */
/* Clock values.                                                       */
/* ------------------------------------------------------------------ */

static uint64_t now_ticks(const HLE_Context *c) { return c->scheduler ? c->scheduler->ticks : 0; }
static int64_t steady_seconds(const Time_State *s, const HLE_Context *c) {
  return s->steady_base + (int64_t)(now_ticks(c) / TIME_TICKS_PER_SECOND);
}
static int64_t current_time(const Time_State *s, const HLE_Context *c) { return s->clock_offset + steady_seconds(s, c); }

int64_t time_local_now(const Time_State *s, const HLE_Context *c) { return current_time(s, c) + s->utc_offset; }

static void encode_steady_point(uint8_t out[TIME_STEADY_POINT_BYTES], int64_t seconds) {
  wr64(out, (uint64_t)seconds);
  memcpy(out + 8, k_source_id, TIME_UUID_BYTES);
}

/* SystemClockContext: offset such that offset + steady seconds = now. */
static void encode_context(uint8_t out[TIME_CONTEXT_BYTES], const Time_State *s) {
  wr64(out, (uint64_t)s->clock_offset);
  encode_steady_point(out + 8, 0);
}

/* One seqlock'd shared-memory object: bump the counter, write the copy
 * it now selects. Writes are host-side and atomic w.r.t. the guest
 * (green threads), so both copies end up current. */
static void write_shmem_object(HLE_Context *c, const Time_State *s, uint32_t offset, const void *data, uint32_t size) {
  const uint64_t base = s->shared_memory->guest_pa + offset;
  const uint64_t copies = size == 1u ? TIME_SHMEM_BOOL_COPY_OFFSET : TIME_SHMEM_COPY_OFFSET;
  uint32_t counter = 0;
  (void)vmm_read_physical(c->vmm, base, &counter, sizeof(counter));
  counter++;
  (void)vmm_write_physical(c->vmm, base + copies + (uint64_t)(counter & 1u) * size, data, size);
  (void)vmm_write_physical(c->vmm, base, &counter, sizeof(counter));
}

static void refresh_shared_memory(HLE_Context *c, const Time_State *s) {
  if (!s->shared_memory) return;
  const uint64_t base_ns = (uint64_t)s->steady_base * TIME_NS_PER_SECOND; /* the guest adds its tick counter */
  uint8_t steady[TIME_STEADY_POINT_BYTES];
  wr64(steady, base_ns);
  memcpy(steady + 8, k_source_id, TIME_UUID_BYTES);
  uint8_t context[TIME_CONTEXT_BYTES];
  encode_context(context, s);
  const uint8_t automatic = 0;
  /* Newer SDKs read only this record, never the steady one above: the
   * same base, its rate unadjusted, from the one clock source. */
  uint8_t adjustment[TIME_ADJUSTMENT_BYTES];
  memset(adjustment, 0, sizeof(adjustment));
  wr64(adjustment + TIME_ADJUSTMENT_ADDEND, base_ns);
  wr64(adjustment + TIME_ADJUSTMENT_LIMIT, base_ns);
  memcpy(adjustment + TIME_ADJUSTMENT_SOURCE_ID, k_source_id, TIME_UUID_BYTES);
  for (int copy = 0; copy < 2; copy++) { /* write both copies */
    write_shmem_object(c, s, TIME_SHMEM_STEADY, steady, sizeof(steady));
    write_shmem_object(c, s, TIME_SHMEM_LOCAL_CONTEXT, context, sizeof(context));
    write_shmem_object(c, s, TIME_SHMEM_NETWORK_CONTEXT, context, sizeof(context));
    write_shmem_object(c, s, TIME_SHMEM_AUTOMATIC_CORRECTION, &automatic, sizeof(automatic));
    write_shmem_object(c, s, TIME_SHMEM_CONTINUOUS_ADJUSTMENT, adjustment, sizeof(adjustment));
  }
}

void time_catch_up(Time_State *s, HLE_Context *c, int64_t unix_seconds, int32_t utc_offset) {
  s->utc_offset = utc_offset;
  const int64_t behind = unix_seconds - steady_seconds(s, c);
  if (behind <= 0) return;
  s->steady_base += behind;
  refresh_shared_memory(c, s);
}

/* ------------------------------------------------------------------ */
/* time:* commands.                                                    */
/* ------------------------------------------------------------------ */

#define TIME_CLOCK_GETTER(fn, kind)                                                                    \
  static HLE_ServiceResult fn(HLE_Context *c, Service_Object *self, const IPC_Request *req,          \
                              IPC_Response *res) {                                                   \
    (void)c;                                                                                         \
    (void)req;                                                                                       \
    (void)ipc_response_push_object(res, &state_of(self)->system_clock, kind);                        \
    return HLE_RESULT_SUCCESS;                                                                       \
  }

TIME_CLOCK_GETTER(cmd_get_user_clock, CLOCK_USER)
TIME_CLOCK_GETTER(cmd_get_network_clock, CLOCK_NETWORK)
TIME_CLOCK_GETTER(cmd_get_local_clock, CLOCK_LOCAL)
TIME_CLOCK_GETTER(cmd_get_ephemeral_clock, CLOCK_EPHEMERAL)

static HLE_ServiceResult cmd_get_steady_clock(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->steady_clock, 0);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_time_zone_service(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                   IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->time_zone, 0);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_shared_memory(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)req;
  Time_State *s = state_of(self);
  if (!s->shared_memory) {
    if (!error_is_ok(shared_memory_create(s->pool, c->vmm, TIME_SHARED_MEMORY_BYTES, SHARED_MEMORY_PERM_R,
                                          &s->shared_memory))) {
      return HLE_RESULT_OUT_OF_MEMORY;
    }
    refresh_shared_memory(c, s);
  }
  uint32_t handle = 0;
  shared_memory_retain(s->shared_memory);
  if (!error_is_ok(handle_table_add(&c->process->handles, KERNEL_OBJECT_SHARED_MEMORY, s->shared_memory, &handle))) {
    shared_memory_release(s->pool, s->shared_memory);
    return HLE_RESULT_OUT_OF_HANDLES;
  }
  (void)ipc_response_push_copy_handle(res, handle);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_initial_year(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)ipc_response_push_u32(res, TIME_INITIAL_YEAR);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_steady_point_now(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)req;
  uint8_t point[TIME_STEADY_POINT_BYTES];
  encode_steady_point(point, steady_seconds(state_of(self), c));
  (void)ipc_response_push_bytes(res, point, sizeof(point));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_calculate_base_time_point(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                       IPC_Response *res) {
  (void)c;
  uint8_t context[TIME_CONTEXT_BYTES];
  if (!error_is_ok(ipc_request_read_bytes(req, 0, context, sizeof(context)))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  if (memcmp(context + TIME_CONTEXT_SOURCE_ID, k_source_id, TIME_UUID_BYTES) != 0) return TIME_RESULT_TIME_MISMATCH;
  /* That clock's time when the tick counter read 0. */
  (void)ipc_response_push_u64(res, (uint64_t)rd64s(context) + (uint64_t)state_of(self)->steady_base);
  return HLE_RESULT_SUCCESS;
}

static void build_snapshot(uint8_t out[TIME_SNAPSHOT_BYTES], const Time_State *s, HLE_Context *c, uint8_t type) {
  memset(out, 0, TIME_SNAPSHOT_BYTES);
  encode_context(out, s);
  encode_context(out + 0x20, s);
  const int64_t now = current_time(s, c);
  wr64(out + 0x40, (uint64_t)now);
  wr64(out + TIME_SNAPSHOT_NETWORK_TIME, (uint64_t)now);
  uint8_t cal[TIME_CALENDAR_BYTES + TIME_ADDITIONAL_INFO_BYTES];
  encode_calendar(cal, now, s->utc_offset);
  memcpy(out + 0x50, cal, TIME_CALENDAR_BYTES);
  memcpy(out + 0x58, cal, TIME_CALENDAR_BYTES);
  memcpy(out + 0x60, cal + TIME_CALENDAR_BYTES, TIME_ADDITIONAL_INFO_BYTES);
  memcpy(out + 0x78, cal + TIME_CALENDAR_BYTES, TIME_ADDITIONAL_INFO_BYTES);
  encode_steady_point(out + TIME_SNAPSHOT_STEADY_POINT, steady_seconds(s, c));
  char location[TIME_LOCATION_NAME_BYTES];
  device_location_name(s, location);
  memcpy(out + TIME_SNAPSHOT_LOCATION_NAME, location, sizeof(location));
  out[0xCD] = type;
}

static HLE_ServiceResult cmd_get_clock_snapshot(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)res;
  uint32_t type = 0;
  (void)ipc_request_read_u32(req, 0, &type);
  uint8_t snapshot[TIME_SNAPSHOT_BYTES];
  build_snapshot(snapshot, state_of(self), c, (uint8_t)type);
  if (!service_write_out(c, req, 0, snapshot, sizeof(snapshot))) return HLE_RESULT_INVALID_POINTER;
  return HLE_RESULT_SUCCESS;
}

/* The two snapshots (A buffers) commands 500 and 501 compare. */
static void read_snapshots(HLE_Context *c, const IPC_Request *req, uint8_t a[TIME_SNAPSHOT_BYTES],
                           uint8_t b[TIME_SNAPSHOT_BYTES]) {
  memset(a, 0, TIME_SNAPSHOT_BYTES);
  memset(b, 0, TIME_SNAPSHOT_BYTES);
  (void)service_read_in(c, req, 0, a, TIME_SNAPSHOT_BYTES);
  (void)service_read_in(c, req, 1, b, TIME_SNAPSHOT_BYTES);
}

/* b - a of the s64 seconds at `offset`, as a TimeSpanType (nanoseconds). */
static uint64_t snapshot_span(const uint8_t *a, const uint8_t *b, uint32_t offset) {
  return ((uint64_t)rd64s(b + offset) - (uint64_t)rd64s(a + offset)) * TIME_NS_PER_SECOND;
}

/* How far the user clock was set between two snapshots: the difference of
 * its contexts' offsets; 0 when they are of two clock sources. */
static HLE_ServiceResult cmd_difference_by_user(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)self;
  uint8_t a[TIME_SNAPSHOT_BYTES], b[TIME_SNAPSHOT_BYTES];
  read_snapshots(c, req, a, b);
  const bool comparable = memcmp(a + TIME_CONTEXT_SOURCE_ID, b + TIME_CONTEXT_SOURCE_ID, TIME_UUID_BYTES) == 0;
  (void)ipc_response_push_u64(res, comparable ? snapshot_span(a, b, 0) : 0u);
  return HLE_RESULT_SUCCESS;
}

/* The time between two snapshots by the steady clock, or by the network
 * clock when they are of two clock sources. */
static HLE_ServiceResult cmd_span_between(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)self;
  uint8_t a[TIME_SNAPSHOT_BYTES], b[TIME_SNAPSHOT_BYTES];
  read_snapshots(c, req, a, b);
  uint32_t offset = TIME_SNAPSHOT_STEADY_POINT;
  if (memcmp(a + TIME_SNAPSHOT_STEADY_SOURCE_ID, b + TIME_SNAPSHOT_STEADY_SOURCE_ID, TIME_UUID_BYTES) != 0) {
    offset = TIME_SNAPSHOT_NETWORK_TIME;
    if (rd64s(a + offset) == 0 || rd64s(b + offset) == 0) return TIME_RESULT_TIME_NOT_FOUND;
  }
  (void)ipc_response_push_u64(res, snapshot_span(a, b, offset));
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* ISystemClock / ISteadyClock.                                        */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_clock_get_current_time(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                    IPC_Response *res) {
  (void)req;
  (void)ipc_response_push_u64(res, (uint64_t)current_time(state_of(self), c));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_clock_set_current_time(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                    IPC_Response *res) {
  (void)res;
  Time_State *s = state_of(self);
  uint64_t value = 0;
  if (!error_is_ok(ipc_request_read_u64(req, 0, &value))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  s->clock_offset = (int64_t)value - steady_seconds(s, c);
  refresh_shared_memory(c, s);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_clock_get_context(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)c;
  (void)req;
  uint8_t context[TIME_CONTEXT_BYTES];
  encode_context(context, state_of(self));
  (void)ipc_response_push_bytes(res, context, sizeof(context));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_clock_set_context(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)res;
  Time_State *s = state_of(self);
  uint8_t context[TIME_CONTEXT_BYTES];
  if (!error_is_ok(ipc_request_read_bytes(req, 0, context, sizeof(context)))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  s->clock_offset = rd64s(context);
  refresh_shared_memory(c, s);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_steady_rtc_value(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)req;
  (void)ipc_response_push_u64(res, (uint64_t)current_time(state_of(self), c));
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* ITimeZoneService.                                                   */
/* ------------------------------------------------------------------ */

/* A loaded rule (TimeZoneRule, opaque to titles): a mark and the
 * location's offset. A rule without the mark - the device's own location,
 * one Voland does not know, a rule never loaded - is the device's offset
 * of the moment. */
#define TIME_RULE_MARK 0x52544C56u /* "VLTR" */
#define TIME_RULE_HEAD_WORDS 2u
static int32_t rule_offset(HLE_Context *c, const Time_State *s, const IPC_Request *req) {
  const IPC_Buffer *rule = service_in_buffer(req, 0);
  uint32_t head[TIME_RULE_HEAD_WORDS] = {0, 0};
  if (!rule || rule->size < sizeof(head) || !error_is_ok(vmm_read_block(c->vmm, rule->gva, head, sizeof(head)))) return s->utc_offset;
  return head[0] == TIME_RULE_MARK ? (int32_t)head[1] : s->utc_offset;
}

static HLE_ServiceResult cmd_get_location_name(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)c;
  (void)req;
  char name[TIME_LOCATION_NAME_BYTES];
  device_location_name(state_of(self), name);
  (void)ipc_response_push_bytes(res, name, sizeof(name));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_location_count(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)ipc_response_push_u32(res, 1);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_load_location_names(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                 IPC_Response *res) {
  uint32_t index = 0;
  (void)ipc_request_read_u32(req, 0, &index);
  char name[TIME_LOCATION_NAME_BYTES];
  device_location_name(state_of(self), name);
  const uint32_t count = index == 0 && service_write_out(c, req, 0, name, sizeof(name)) ? 1u : 0u;
  (void)ipc_response_push_u32(res, count);
  return HLE_RESULT_SUCCESS;
}

/* LoadTimeZoneRule (location name) -> the rule. "GMT" is how Pokemon
 * Scarlet turns its local calendar into seconds: with the device's rule for
 * every name, its clock was the player's offset from UTC out. */
static HLE_ServiceResult cmd_load_rule(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                       IPC_Response *res) {
  (void)res;
  char name[TIME_LOCATION_NAME_BYTES + 1u] = {0}, device[TIME_LOCATION_NAME_BYTES];
  if (!error_is_ok(ipc_request_read_bytes(req, 0, name, TIME_LOCATION_NAME_BYTES))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  device_location_name(state_of(self), device);
  int32_t offset = 0;
  const bool own = strcmp(name, device) == 0, known = !own && location_offset(name, &offset);
  if (!own && !known) log_warn("[time] LoadTimeZoneRule(\"%s\"): not a location Voland knows; the device's is used", name);
  const IPC_Buffer *buf = service_out_buffer(req, 0);
  if (!buf) return HLE_RESULT_SUCCESS;
  static const uint8_t k_zero[0x400];
  for (uint64_t at = 0; at < buf->size && at < TIME_RULE_BYTES; at += sizeof(k_zero)) {
    const uint64_t n = buf->size - at < sizeof(k_zero) ? buf->size - at : sizeof(k_zero);
    if (!error_is_ok(vmm_write_block(c->vmm, buf->gva + at, k_zero, n))) return HLE_RESULT_INVALID_POINTER;
  }
  const uint32_t head[TIME_RULE_HEAD_WORDS] = {TIME_RULE_MARK, (uint32_t)offset};
  if (known && buf->size >= sizeof(head) && !error_is_ok(vmm_write_block(c->vmm, buf->gva, head, sizeof(head)))) return HLE_RESULT_INVALID_POINTER;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_rule_version(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  char version[TIME_RULE_VERSION_BYTES];
  memset(version, 0, sizeof(version));
  memcpy(version, "2024a", sizeof("2024a"));
  (void)ipc_response_push_bytes(res, version, sizeof(version));
  return HLE_RESULT_SUCCESS;
}

/* With a loaded rule, or ("my rule", no buffer) in the device's location. */
static HLE_ServiceResult cmd_to_calendar_time(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  uint64_t posix = 0;
  if (!error_is_ok(ipc_request_read_u64(req, 0, &posix))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  uint8_t out[TIME_CALENDAR_BYTES + TIME_ADDITIONAL_INFO_BYTES];
  encode_calendar(out, (int64_t)posix, rule_offset(c, state_of(self), req));
  (void)ipc_response_push_bytes(res, out, sizeof(out));
  return HLE_RESULT_SUCCESS;
}

/* CalendarTime in the raw data -> one posix time in the output buffer. */
static HLE_ServiceResult cmd_to_posix_time(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  uint8_t cal[TIME_CALENDAR_BYTES];
  if (!error_is_ok(ipc_request_read_bytes(req, 0, cal, sizeof(cal)))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  uint16_t year = 0;
  memcpy(&year, cal, sizeof(year));
  if (cal[2] < 1 || cal[2] > 12 || cal[3] < 1 || cal[3] > 31 || cal[4] > 23 || cal[5] > 59 || cal[6] > 60) {
    return TIME_RESULT_OUT_OF_RANGE;
  }
  const int64_t posix = time_from_calendar(year, cal[2], cal[3], cal[4], cal[5], cal[6]) - rule_offset(c, state_of(self), req);
  const uint32_t count = service_write_out(c, req, 0, &posix, sizeof(posix)) ? 1u : 0u;
  (void)ipc_response_push_u32(res, count);
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Tables.                                                             */
/* ------------------------------------------------------------------ */

static const Service_Command k_time_commands[] = {
    {0, cmd_get_user_clock, "GetStandardUserSystemClock"},
    {1, cmd_get_network_clock, "GetStandardNetworkSystemClock"},
    {2, cmd_get_steady_clock, "GetStandardSteadyClock"},
    {3, cmd_get_time_zone_service, "GetTimeZoneService"},
    {4, cmd_get_local_clock, "GetStandardLocalSystemClock"},
    {5, cmd_get_ephemeral_clock, "GetEphemeralNetworkSystemClock"},
    {20, cmd_get_shared_memory, "GetSharedMemoryNativeHandle"},
    {100, service_cmd_out_u8_false, "IsStandardUserSystemClockAutomaticCorrectionEnabled"},
    {101, service_cmd_ok, "SetStandardUserSystemClockAutomaticCorrectionEnabled_stub"},
    {102, cmd_get_initial_year, "GetStandardUserSystemClockInitialYear"},
    {200, service_cmd_out_u8_true, "IsStandardNetworkSystemClockAccuracySufficient"},
    {201, cmd_steady_point_now, "GetStandardUserSystemClockAutomaticCorrectionUpdatedTime"},
    {300, cmd_calculate_base_time_point, "CalculateMonotonicSystemClockBaseTimePoint"},
    {400, cmd_get_clock_snapshot, "GetClockSnapshot"},
    {401, cmd_get_clock_snapshot, "GetClockSnapshotFromSystemClockContext"},
    {500, cmd_difference_by_user, "CalculateStandardUserSystemClockDifferenceByUser"},
    {501, cmd_span_between, "CalculateSpanBetween"},
};

static const Service_Command k_system_clock_commands[] = {
    {0, cmd_clock_get_current_time, "GetCurrentTime"},
    {1, cmd_clock_set_current_time, "SetCurrentTime"},
    {2, cmd_clock_get_context, "GetSystemClockContext"},
    {3, cmd_clock_set_context, "SetSystemClockContext"},
};

static const Service_Command k_steady_clock_commands[] = {
    {0, cmd_steady_point_now, "GetCurrentTimePoint"},
    {2, service_cmd_out_u64_zero, "GetTestOffset"},
    {3, service_cmd_ok, "SetTestOffset_stub"},
    {100, cmd_steady_rtc_value, "GetRtcValue"},
    {101, service_cmd_out_u8_false, "IsRtcResetDetected"},
    {102, service_cmd_out_u8_false, "GetSetupResultValue"},
    {200, service_cmd_out_u64_zero, "GetInternalOffset"},
    {201, service_cmd_ok, "SetInternalOffset_stub"},
};

static const Service_Command k_time_zone_commands[] = {
    {0, cmd_get_location_name, "GetDeviceLocationName"},
    {1, service_cmd_ok, "SetDeviceLocationName_stub"},
    {2, cmd_get_location_count, "GetTotalLocationNameCount"},
    {3, cmd_load_location_names, "LoadLocationNameList"},
    {4, cmd_load_rule, "LoadTimeZoneRule"},
    {5, cmd_get_rule_version, "GetTimeZoneRuleVersion"},
    {100, cmd_to_calendar_time, "ToCalendarTime"},
    {101, cmd_to_calendar_time, "ToCalendarTimeWithMyRule"},
    {201, cmd_to_posix_time, "ToPosixTime"},
    {202, cmd_to_posix_time, "ToPosixTimeWithMyRule"},
};

void time_init(Time_State *state, Shared_Memory_Pool *pool, int64_t rtc_at_boot, int32_t utc_offset) {
  memset(state, 0, sizeof(*state));
  state->pool = pool;
  state->steady_base = rtc_at_boot;
  state->utc_offset = utc_offset;
  state->interface = SERVICE_INTERFACE("time:u", k_time_commands, 0x1000, state);
  state->system_clock = SERVICE_INTERFACE("ISystemClock", k_system_clock_commands, 0, state);
  state->steady_clock = SERVICE_INTERFACE("ISteadyClock", k_steady_clock_commands, 0, state);
  state->time_zone = SERVICE_INTERFACE("ITimeZoneService", k_time_zone_commands, 0, state);
}

Error time_register(Time_State *state, SM_Registry *registry) {
  static const char *const k_names[] = {"time:u", "time:a", "time:s", "time:r", "time:su"};
  for (size_t i = 0; i < sizeof(k_names) / sizeof(k_names[0]); i++) {
    const Error err = sm_registry_add(registry, k_names[i], &state->interface);
    if (!error_is_ok(err)) return err;
  }
  return OK;
}

#include "common/log.h"

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/console.h>
/* The browser drops DEBUG/TRACE by default: Emscripten's stderr goes to
 * the console one character at a time through JS, and the boot alone
 * logs tens of thousands of debug lines (§24, perf). */
#define LOG_DEFAULT_MINIMUM_LEVEL LOG_LEVEL_INFO
/* One console call per line; longer lines are truncated. */
#define LOG_LINE_MAX_BYTES 1024
#else
#define LOG_DEFAULT_MINIMUM_LEVEL LOG_LEVEL_DEBUG
#endif

static Log_Level g_minimum_level = LOG_DEFAULT_MINIMUM_LEVEL;

static const char* level_name(Log_Level level) {
  switch (level) {
    case LOG_LEVEL_TRACE: return "TRACE";
    case LOG_LEVEL_DEBUG: return "DEBUG";
    case LOG_LEVEL_INFO:  return "INFO ";
    case LOG_LEVEL_WARN:  return "WARN ";
    case LOG_LEVEL_ERROR: return "ERROR";
  }
  return "?????";
}

void log_set_minimum_level(Log_Level level) {
  g_minimum_level = level;
}

#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
#include <emscripten/console.h>
#include <emscripten/threading.h>

#define LOG_LINE_BYTES 1024
/* Off the main runtime thread (a parallel guest core, docs/PARALLEL.md),
 * stderr is a syscall Emscripten proxies synchronously to the CPU worker,
 * which is waiting for the slice: print from this thread instead. */
static bool log_from_helper_thread(Log_Level level, const char* format, va_list args) {
  if (emscripten_is_main_runtime_thread()) return false;
  char line[LOG_LINE_BYTES];
  int length = snprintf(line, sizeof(line), "[%s] ", level_name(level));
  if (length > 0 && length < (int)sizeof(line)) {
    const int rest = vsnprintf(line + length, sizeof(line) - (size_t)length, format, args);
    if (rest > 0) length += rest;
  }
  if (length < 0) return true;
  emscripten_errn(line, length < (int)sizeof(line) ? (size_t)length : sizeof(line) - 1u);
  return true;
}
#else
static bool log_from_helper_thread(Log_Level level, const char* format, va_list args) {
  (void)level;
  (void)format;
  (void)args;
  return false;
}
#endif

/* The recent-problems ring: slots claimed with an atomic counter, so
 * logging from several host threads at once tears at worst one line. */
static char g_recent[LOG_RECENT_LINES][LOG_RECENT_LINE_BYTES];
static void count_problem(const char *line);
static unsigned g_recent_next;

static void remember_problem(Log_Level level, const char* format, va_list args) {
  const unsigned slot = __atomic_fetch_add(&g_recent_next, 1u, __ATOMIC_RELAXED) % LOG_RECENT_LINES;
  char *line = g_recent[slot];
  const int used = snprintf(line, LOG_RECENT_LINE_BYTES, "[%s] ", level_name(level));
  if (used > 0 && (size_t)used < LOG_RECENT_LINE_BYTES)
    (void)vsnprintf(line + used, LOG_RECENT_LINE_BYTES - (size_t)used, format, args);
  count_problem(line);
}

/* Distinct problems: open addressing by FNV-1a of the line, under a spin
 * lock (warnings are rare; several host threads may log at once). */
typedef struct Distinct_Problem {
  uint32_t hash;
  uint32_t order;   /* first-seen rank + 1; 0 = empty */
  uint64_t count;
  char line[LOG_RECENT_LINE_BYTES];
} Distinct_Problem;
#define DISTINCT_SLOTS (LOG_DISTINCT_PROBLEMS * 2u)
static Distinct_Problem g_distinct[DISTINCT_SLOTS];
static uint32_t g_distinct_count;
static uint64_t g_distinct_dropped;
static bool g_distinct_lock;

/* UTF-8's continuation bytes: 10xxxxxx. */
#define UTF8_KIND_MASK 0xC0u
#define UTF8_CONTINUATION 0x80u

/* The event feed ring (log.h). */
static char g_events[LOG_EVENT_LINES][LOG_RECENT_LINE_BYTES];
static uint64_t g_events_head; /* lines ever added */
static uint64_t g_events_taken; /* lines ever taken (or dropped) */
static bool g_events_lock;

static void push_event(const char *level, const char *text) {
  while (__atomic_test_and_set(&g_events_lock, __ATOMIC_ACQUIRE)) {
  }
  snprintf(g_events[g_events_head % LOG_EVENT_LINES], LOG_RECENT_LINE_BYTES, "%s %s", level, text);
  g_events_head++;
  __atomic_clear(&g_events_lock, __ATOMIC_RELEASE);
}

size_t log_take_events(char *out, size_t capacity) {
  if (!out || !capacity) return 0;
  size_t used = 0;
  out[0] = '\0';
  while (__atomic_test_and_set(&g_events_lock, __ATOMIC_ACQUIRE)) {
  }
  if (g_events_head - g_events_taken > LOG_EVENT_LINES) {
    const uint64_t dropped = g_events_head - LOG_EVENT_LINES - g_events_taken;
    const int n = snprintf(out, capacity, "NOTE (%llu earlier events dropped)\n", (unsigned long long)dropped);
    if (n > 0 && (size_t)n < capacity) used = (size_t)n;
    g_events_taken = g_events_head - LOG_EVENT_LINES;
  }
  while (g_events_taken < g_events_head) {
    const int n = snprintf(out + used, capacity - used, "%s\n", g_events[g_events_taken % LOG_EVENT_LINES]);
    if (n < 0 || (size_t)n >= capacity - used) break;
    used += (size_t)n;
    g_events_taken++;
  }
  __atomic_clear(&g_events_lock, __ATOMIC_RELEASE);
  return used;
}

void log_notice(const char *format, ...) {
  char text[LOG_RECENT_LINE_BYTES];
  va_list args;
  va_start(args, format);
  (void)vsnprintf(text, sizeof(text), format, args);
  va_end(args);
  push_event("NOTE", text);
  log_message(LOG_LEVEL_INFO, "%s", text);
}

/* Cuts `text` before the character that `at` falls into. */
static void cut_utf8(char *text, size_t at) {
  while (at > 0 && ((unsigned char)text[at] & UTF8_KIND_MASK) == UTF8_CONTINUATION) at--;
  text[at] = '\0';
}

void log_tell(uint32_t seconds, const char *format, ...) {
  static const char k_more[] = "...";
  /* Room for "NNNN " before it in the feed's line. */
  char text[LOG_RECENT_LINE_BYTES - 24u], line[LOG_RECENT_LINE_BYTES];
  va_list args;
  va_start(args, format);
  const int n = vsnprintf(text, sizeof(text), format, args);
  va_end(args);
  if (n < 0) return;
  if ((size_t)n >= sizeof(text)) {
    cut_utf8(text, sizeof(text) - sizeof(k_more));
    memcpy(text + strlen(text), k_more, sizeof(k_more));
  }
  for (char *p = text; *p; p++)
    if ((unsigned char)*p < ' ') *p = ' ';
  (void)snprintf(line, sizeof(line), "%u %s", seconds, text);
  push_event("TELL", line);
  log_message(LOG_LEVEL_INFO, "%s", text);
}

void log_tell_done(void) { push_event("TELL", "0"); }

static void count_problem(const char *line) {
  uint32_t hash = 0x811c9dc5u;
  for (const char *p = line; *p; p++) hash = (hash ^ (uint8_t)*p) * 0x01000193u;
  while (__atomic_test_and_set(&g_distinct_lock, __ATOMIC_ACQUIRE)) {
  }
  bool first_seen = false;
  for (uint32_t probe = 0; probe < DISTINCT_SLOTS; probe++) {
    Distinct_Problem *slot = &g_distinct[(hash + probe) % DISTINCT_SLOTS];
    if (slot->order && slot->hash == hash && strcmp(slot->line, line) == 0) {
      slot->count++;
      break;
    }
    if (!slot->order) {
      if (g_distinct_count >= LOG_DISTINCT_PROBLEMS) {
        g_distinct_dropped++;
        break;
      }
      slot->hash = hash;
      slot->order = ++g_distinct_count;
      slot->count = 1;
      snprintf(slot->line, sizeof(slot->line), "%s", line);
      first_seen = true;
      break;
    }
  }
  __atomic_clear(&g_distinct_lock, __ATOMIC_RELEASE);
  /* "[WARN ] text" -> feed "WARN text". */
  if (first_seen) push_event(strncmp(line, "[ERROR]", 7) == 0 ? "ERROR" : "WARN", line[0] == '[' && strlen(line) > 8 ? line + 8 : line);
}

size_t log_distinct_problems(char *out, size_t capacity) {
  if (!out || !capacity) return 0;
  size_t used = 0;
  out[0] = '\0';
  while (__atomic_test_and_set(&g_distinct_lock, __ATOMIC_ACQUIRE)) {
  }
  for (uint32_t rank = 1; rank <= g_distinct_count; rank++) {
    for (uint32_t i = 0; i < DISTINCT_SLOTS; i++) {
      if (g_distinct[i].order != rank) continue;
      const int n = snprintf(out + used, capacity - used, "%llu\t%s\n", (unsigned long long)g_distinct[i].count,
                             g_distinct[i].line);
      if (n > 0 && (size_t)n < capacity - used) used += (size_t)n;
      break;
    }
  }
  if (g_distinct_dropped) {
    const int n = snprintf(out + used, capacity - used, "%llu\t(other distinct problems not kept)\n",
                           (unsigned long long)g_distinct_dropped);
    if (n > 0 && (size_t)n < capacity - used) used += (size_t)n;
  }
  __atomic_clear(&g_distinct_lock, __ATOMIC_RELEASE);
  return used;
}

size_t log_recent_problems(char *out, size_t capacity) {
  if (!out || !capacity) return 0;
  size_t used = 0;
  out[0] = '\0';
  const unsigned next = __atomic_load_n(&g_recent_next, __ATOMIC_RELAXED);
  const unsigned count = next < LOG_RECENT_LINES ? next : LOG_RECENT_LINES;
  for (unsigned i = 0; i < count; i++) {
    const char *line = g_recent[(next - count + i) % LOG_RECENT_LINES];
    const int n = snprintf(out + used, capacity - used, "%s\n", line);
    if (n < 0 || (size_t)n >= capacity - used) break;
    used += (size_t)n;
  }
  return used;
}

void log_message(Log_Level level, const char* format, ...) {
  if (level >= LOG_LEVEL_WARN) {
    va_list args;
    va_start(args, format);
    remember_problem(level, format, args);
    va_end(args);
  }
  if (level < g_minimum_level) return;
  {
    va_list args;
    va_start(args, format);
    const bool done = log_from_helper_thread(level, format, args);
    va_end(args);
    if (done) return;
  }

#ifdef __EMSCRIPTEN__
  char line[LOG_LINE_MAX_BYTES];
  int used = snprintf(line, sizeof(line), "[%s] ", level_name(level));
  if (used < 0) return;
  va_list args;
  va_start(args, format);
  (void)vsnprintf(line + used, sizeof(line) - (size_t)used, format, args);
  va_end(args);
  emscripten_err(line);
#else
  fprintf(stderr, "[%s] ", level_name(level));

  va_list args;
  va_start(args, format);
  vfprintf(stderr, format, args);
  va_end(args);

  fputc('\n', stderr);
#endif
}

/* ---- limits ---- */

static const char *const k_limit_names[] = {
    [LOG_LIMIT_READBACK] = "read-back size",
    [LOG_LIMIT_SAVE_STATE] = "save state",
    [LOG_LIMIT_READBACK_COUNT] = "read-back count",
    [LOG_LIMIT_TARGET] = "target size",
    [LOG_LIMIT_TARGET_UPLOAD] = "target upload",
    [LOG_LIMIT_TARGET_BUDGET] = "target memory",
    [LOG_LIMIT_TEXTURE] = "texture size",
    [LOG_LIMIT_TEXTURE_CACHE] = "texture cache",
    [LOG_LIMIT_TEXTURE_BINDINGS] = "textures in a draw",
    [LOG_LIMIT_SHADER] = "shader length",
    [LOG_LIMIT_LOCAL_MEMORY] = "shader local memory",
    [LOG_LIMIT_GLOBAL_BUFFER] = "storage buffer size",
    [LOG_LIMIT_COMPUTE_STORES] = "compute stores",
    [LOG_LIMIT_BLIT] = "2D copy width",
    [LOG_LIMIT_MACRO] = "GPU macro",
    [LOG_LIMIT_VIDEO] = "video",
    [LOG_LIMIT_GPU_MEMORY] = "GPU memory table",
    [LOG_LIMIT_OPUS_PACKET] = "Opus packet",
};
_Static_assert(sizeof(k_limit_names) / sizeof(k_limit_names[0]) == LOG_LIMIT_COUNT, "every limit has a name");
static uint32_t g_limit_hits[LOG_LIMIT_COUNT];

/* The first one of its kind (`hits` 0 before it) as "<group>: <name>: <what>". */
static void warn_once(uint32_t *hits, const char *group, const char *name, const char *format, va_list args) {
  if (__atomic_fetch_add(hits, 1u, __ATOMIC_RELAXED)) return;
  char text[LOG_RECENT_LINE_BYTES];
  (void)vsnprintf(text, sizeof(text), format, args);
  log_warn("%s: %s: %s", group, name, text);
}

void log_limit(Log_Limit kind, const char *format, ...) {
  if ((uint32_t)kind >= LOG_LIMIT_COUNT) return;
  va_list args;
  va_start(args, format);
  warn_once(&g_limit_hits[kind], "limit", k_limit_names[kind], format, args);
  va_end(args);
}

uint32_t log_limit_hits(Log_Limit kind) {
  return (uint32_t)kind < LOG_LIMIT_COUNT ? __atomic_load_n(&g_limit_hits[kind], __ATOMIC_RELAXED) : 0u;
}

static const char *const k_gap_names[] = {
    [LOG_GAP_SOCKET] = "network socket",
    [LOG_GAP_NAME_LOOKUP] = "name lookup",
    [LOG_GAP_MICROPHONE] = "microphone",
    [LOG_GAP_AUDIO_OUT] = "audio output",
    [LOG_GAP_AUDIO_RATE] = "audio renderer rate",
    [LOG_GAP_FILE_DATE] = "file dates",
    [LOG_GAP_INLINE_KEYBOARD] = "inline keyboard",
    [LOG_GAP_FONT] = "system font",
    [LOG_GAP_MOUSE_KEYBOARD] = "mouse and keyboard",
    [LOG_GAP_GESTURE] = "touch gestures",
    [LOG_GAP_SAVE_SIZE] = "save size",
    [LOG_GAP_LAUNCH_DATA] = "launch data",
    [LOG_GAP_INFRARED] = "the infrared camera",
    [LOG_GAP_TILE_WIDTH] = "texture padding",
    [LOG_GAP_RECTANGLE] = "textured rectangle",
    [LOG_GAP_RECTANGLE_STATE] = "textured rectangle's state",
    [LOG_GAP_PAGE_KIND] = "memory kind",
    [LOG_GAP_PAGE_KIND_WRITE] = "plain bytes into image memory",
};
_Static_assert(sizeof(k_gap_names) / sizeof(k_gap_names[0]) == LOG_GAP_COUNT, "every gap has a name");
static uint32_t g_gap_hits[LOG_GAP_COUNT];

void log_gap(Log_Gap kind, const char *format, ...) {
  if ((uint32_t)kind >= LOG_GAP_COUNT) return;
  va_list args;
  va_start(args, format);
  warn_once(&g_gap_hits[kind], "gap", k_gap_names[kind], format, args);
  va_end(args);
}

uint32_t log_gap_hits(Log_Gap kind) {
  return (uint32_t)kind < LOG_GAP_COUNT ? __atomic_load_n(&g_gap_hits[kind], __ATOMIC_RELAXED) : 0u;
}

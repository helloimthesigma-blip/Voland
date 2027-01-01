/**
 * Structured logging. In Phase 0 this writes to stderr / Emscripten's
 * console bridge. Later phases route events through the trace buffer
 * (see docs/TRACE_FORMAT.md) for in-browser developer tooling.
 */
#ifndef SWITCH_COMMON_LOG_H
#define SWITCH_COMMON_LOG_H

/*
 * printf-style format-string checking. A GCC/Clang extension; MSVC has no
 * equivalent spelling in this position and rejects `__attribute__` as a
 * syntax error, so it expands to nothing there. Diagnostic-only: no effect
 * on ABI or behavior.
 */
#if defined(__GNUC__) || defined(__clang__)
#  define SWITCH_PRINTF_FORMAT(format_index, first_arg_index) \
     __attribute__((format(printf, format_index, first_arg_index)))
#else
#  define SWITCH_PRINTF_FORMAT(format_index, first_arg_index)
#endif

#include <stddef.h>
#include <stdint.h>

typedef enum Log_Level
{
  LOG_LEVEL_TRACE = 0,
  LOG_LEVEL_DEBUG = 1,
  LOG_LEVEL_INFO = 2,
  LOG_LEVEL_WARN = 3,
  LOG_LEVEL_ERROR = 4,
} Log_Level;

void log_set_minimum_level(Log_Level level);

/* The most recent warning and error lines (oldest first, one per line),
 * kept whatever the minimum level, so a platform can show why a guest
 * stopped (the web event log never sees the core's own log). Returns the
 * bytes written to `out` (NUL-terminated). */
/* Every distinct warning/error line with how often it was logged (first
 * seen first), as "count<TAB>line" lines - the compatibility report's
 * core (what a title needs that Voland lacks). The first
 * LOG_DISTINCT_PROBLEMS distinct lines are kept; later new ones are only
 * counted. Returns the bytes written to `out` (NUL-terminated). */
#define LOG_DISTINCT_PROBLEMS 256u
size_t log_distinct_problems(char *out, size_t capacity);

#define LOG_RECENT_LINES 32u
#define LOG_RECENT_LINE_BYTES 240u
size_t log_recent_problems(char *out, size_t capacity);

void log_message(Log_Level level, const char *format, ...)
    SWITCH_PRINTF_FORMAT(2, 3);

/* The event feed: what a player's log shows. It carries every warning or
 * error line the first time it is seen (repeats are only counted, in
 * log_distinct_problems) and every log_notice line - milestones a player
 * cares about: the game loaded, its first picture, a save written, mods
 * applied, why it stopped. log_take_events returns the lines added since
 * the previous call, oldest first, one per line, as "<level> <text>"
 * with level NOTE, TELL, WARN or ERROR; if more than LOG_EVENT_LINES arrived in
 * between, the oldest are dropped and a "(N earlier events dropped)" line
 * leads. Returns the bytes written (NUL-terminated). */
#define LOG_EVENT_LINES 64u
void log_notice(const char *format, ...) SWITCH_PRINTF_FORMAT(1, 2);
/* What the player has to see now, over the game's picture: the game waits
 * for them, or shows a window Voland has no picture of. The feed line is
 * "TELL <seconds> <text>": the host shows it that long, or, for 0 seconds,
 * until log_tell_done (a line "TELL 0" without text). The text is one
 * line, cut at a character with "..." when too long. */
void log_tell(uint32_t seconds, const char *format, ...) SWITCH_PRINTF_FORMAT(2, 3);
void log_tell_done(void);
size_t log_take_events(char *out, size_t capacity);

/* Voland's own limits: a size or a count past which something a game asked
 * for is dropped, cut short or skipped. The first time of each kind (since
 * the program or page started, as the report's list) is a warning, "limit: <kind>: <what>", which the compatibility report keeps and
 * tools/first-check.mjs lists; the later ones are only counted. A limit a
 * game can reach must not be silent. Any host thread. */
typedef enum Log_Limit {
  LOG_LIMIT_READBACK,         /* a drawn target a copy or the CPU reads: too large to read back */
  LOG_LIMIT_SAVE_STATE,       /* a drawn target too large for a save state */
  LOG_LIMIT_READBACK_COUNT,   /* more drawn targets under one copy than are read back */
  LOG_LIMIT_TARGET,           /* a colour or depth target too large to draw into */
  LOG_LIMIT_TARGET_UPLOAD,    /* a target drawn over guest bytes too large to upload */
  LOG_LIMIT_TARGET_BUDGET,    /* targets dropped with what was drawn in them */
  LOG_LIMIT_TEXTURE,          /* a texture too large to decode or upload */
  LOG_LIMIT_TEXTURE_CACHE,    /* no room left among the textures in use */
  LOG_LIMIT_TEXTURE_BINDINGS, /* more textures in one draw than the device binds */
  LOG_LIMIT_SHADER,           /* a program too long to decode */
  LOG_LIMIT_LOCAL_MEMORY,     /* a program with more local memory than it gets */
  LOG_LIMIT_GLOBAL_BUFFER,    /* a storage buffer too large for a draw */
  LOG_LIMIT_COMPUTE_STORES,   /* a dispatch's stores outside its buffers, lost */
  LOG_LIMIT_BLIT,             /* a 2D copy wider than its row buffer */
  LOG_LIMIT_MACRO,            /* a macro's parameters, steps or nesting */
  LOG_LIMIT_VIDEO,            /* video commands or pictures cut */
  LOG_LIMIT_GPU_MEMORY,       /* nvmap handles, GPU mappings, driver files */
  LOG_LIMIT_OPUS_PACKET,      /* an Opus packet longer than the decoder reads */
  LOG_LIMIT_COUNT,
} Log_Limit;
void log_limit(Log_Limit kind, const char *format, ...) SWITCH_PRINTF_FORMAT(2, 3);
/* How often a limit of this kind was reached. */
uint32_t log_limit_hits(Log_Limit kind);

/* Quiet gaps: what a game asked for and got a fixed answer to, or that was
 * accepted and does nothing. The game goes on, so nothing else shows it.
 * The first time of each kind is a warning, "gap: <kind>: <what>", kept
 * and listed as a limit's is; the later ones are only counted. It is a
 * notice and not a fault: many games ask and do without. Any host thread. */
typedef enum Log_Gap {
  LOG_GAP_SOCKET,         /* a network socket refused: the console is offline */
  LOG_GAP_NAME_LOOKUP,    /* a host name answered with "not found" */
  LOG_GAP_MICROPHONE,     /* a microphone could not be opened */
  LOG_GAP_AUDIO_OUT,      /* more audio outputs than there are, or a number of channels there is not */
  LOG_GAP_AUDIO_RATE,     /* an audio renderer's rate and frame the console does not have */
  LOG_GAP_FILE_DATE,      /* a file's dates, answered as not known */
  LOG_GAP_INLINE_KEYBOARD,/* the keyboard shown inside the game's own picture */
  LOG_GAP_FONT,           /* the system font of buttons and other signs: only the buttons are there */
  LOG_GAP_MOUSE_KEYBOARD, /* a USB mouse or keyboard, never connected */
  LOG_GAP_GESTURE,        /* touch gestures, never reported */
  LOG_GAP_SAVE_SIZE,      /* a save made larger than there is room for */
  LOG_GAP_LAUNCH_DATA,    /* data for the game's next start, dropped */
  LOG_GAP_INFRARED,       /* the right Joy-Con's infrared camera, never connected */
  LOG_GAP_TILE_WIDTH,     /* a texture padded to a tile width in a shape no game showed */
  LOG_GAP_RECTANGLE,      /* the 3D engine's textured rectangle, not drawn */
  LOG_GAP_RECTANGLE_STATE,/* ...drawn without something the game set for it */
  LOG_GAP_PAGE_KIND,      /* GPU memory mapped with a page kind no public list names */
  LOG_GAP_PAGE_KIND_WRITE,/* plain bytes copied into pages of a block-linear kind, which no game showed */
  LOG_GAP_COUNT,
} Log_Gap;
void log_gap(Log_Gap kind, const char *format, ...) SWITCH_PRINTF_FORMAT(2, 3);
/* How often a gap of this kind was met. */
uint32_t log_gap_hits(Log_Gap kind);

#define log_trace(...) log_message(LOG_LEVEL_TRACE, __VA_ARGS__)
#define log_debug(...) log_message(LOG_LEVEL_DEBUG, __VA_ARGS__)
#define log_info(...) log_message(LOG_LEVEL_INFO, __VA_ARGS__)
#define log_warn(...) log_message(LOG_LEVEL_WARN, __VA_ARGS__)
#define log_error(...) log_message(LOG_LEVEL_ERROR, __VA_ARGS__)

#endif /* SWITCH_COMMON_LOG_H */

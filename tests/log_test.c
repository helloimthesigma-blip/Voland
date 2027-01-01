/**
 * core/common/log: the compatibility report's distinct-problem table
 * counts each distinct warning/error line once, first seen first, and the
 * recent ring keeps the newest lines.
 */
#define CHECK_NAME "log_test"
#include "check.h"

#include "common/log.h"

#include <stdio.h>
#include <string.h>

static char g_out[64 * 1024];

int main(void) {
  log_set_minimum_level(LOG_LEVEL_ERROR); /* keep the test's stderr quiet */
  log_warn("[ipc] fsp-srv: unimplemented command %u", 61u);
  log_error("[hle] svcBreak reason=0x%x", 7u);
  log_warn("[ipc] fsp-srv: unimplemented command %u", 61u);
  log_warn("[ipc] fsp-srv: unimplemented command %u", 62u);
  log_info("not a problem");
  log_distinct_problems(g_out, sizeof(g_out));
  CHECK(strcmp(g_out,
               "2\t[WARN ] [ipc] fsp-srv: unimplemented command 61\n"
               "1\t[ERROR] [hle] svcBreak reason=0x7\n"
               "1\t[WARN ] [ipc] fsp-srv: unimplemented command 62\n") == 0);
  /* Past the table's capacity new lines are only counted. */
  for (unsigned i = 0; i < LOG_DISTINCT_PROBLEMS + 5u; i++) log_warn("distinct %u", i);
  const size_t n = log_distinct_problems(g_out, sizeof(g_out));
  CHECK(n > 0 && strstr(g_out, "8\t(other distinct problems not kept)\n") != NULL);
  /* The recent ring ends with the newest line. */
  log_recent_problems(g_out, sizeof(g_out));
  char last[64];
  snprintf(last, sizeof(last), "distinct %u\n", LOG_DISTINCT_PROBLEMS + 4u);
  CHECK(strlen(g_out) >= strlen(last) && strcmp(g_out + strlen(g_out) - strlen(last), last) == 0);
  /* Lines for the player's eyes: one line each, cut between characters. */
  (void)log_take_events(g_out, sizeof(g_out));
  log_tell(8u, "No %s\nhere", "browser");
  log_tell_done();
  (void)log_take_events(g_out, sizeof(g_out));
  CHECK(strcmp(g_out, "TELL 8 No browser here\nTELL 0\n") == 0);
  char wide[LOG_RECENT_LINE_BYTES * 2u];
  for (uint32_t shift = 0; shift < 2u; shift++) { /* 2-byte characters, at even and odd places */
    memset(wide, 'x', shift);
    for (size_t i = shift; i + 2u < sizeof(wide); i += 2u) memcpy(wide + i, "\xC3\xA9", 2);
    wide[shift + (sizeof(wide) - 1u - shift) / 2u * 2u - 2u] = '\0';
    log_tell(20u, "%s", wide);
    const size_t length = log_take_events(g_out, sizeof(g_out));
    CHECK(length > 100u && length <= LOG_RECENT_LINE_BYTES + 8u);
    CHECK(strcmp(g_out + length - 4u, "...\n") == 0);
    CHECK((unsigned char)g_out[length - 5u] == 0xA9u); /* a whole character before them */
  }
  /* A limit: one warning a kind, however often it is reached. */
  CHECK(log_limit_hits(LOG_LIMIT_TEXTURE) == 0);
  log_limit(LOG_LIMIT_TEXTURE, "texture %u", 1u);
  log_limit(LOG_LIMIT_TEXTURE, "texture %u", 2u);
  log_limit(LOG_LIMIT_BLIT, "blit %u", 3u);
  CHECK(log_limit_hits(LOG_LIMIT_TEXTURE) == 2u && log_limit_hits(LOG_LIMIT_BLIT) == 1u && log_limit_hits(LOG_LIMIT_SHADER) == 0);
  log_recent_problems(g_out, sizeof(g_out));
  CHECK(strstr(g_out, "[WARN ] limit: texture size: texture 1\n") && !strstr(g_out, "texture 2") &&
        strstr(g_out, "[WARN ] limit: 2D copy width: blit 3\n"));
  /* A quiet gap: the same, under its own name and count. */
  CHECK(log_gap_hits(LOG_GAP_FILE_DATE) == 0);
  log_gap(LOG_GAP_FILE_DATE, "file %u", 1u);
  log_gap(LOG_GAP_FILE_DATE, "file %u", 2u);
  log_gap(LOG_GAP_FONT, "font %u", 3u);
  CHECK(log_gap_hits(LOG_GAP_FILE_DATE) == 2u && log_gap_hits(LOG_GAP_FONT) == 1u && log_gap_hits(LOG_GAP_SOCKET) == 0);
  CHECK(log_gap_hits(LOG_GAP_COUNT) == 0 && log_limit_hits(LOG_LIMIT_TEXTURE) == 2u);
  log_recent_problems(g_out, sizeof(g_out));
  CHECK(strstr(g_out, "[WARN ] gap: file dates: file 1\n") && !strstr(g_out, "file 2") &&
        strstr(g_out, "[WARN ] gap: system font: font 3\n"));
  printf("[log_test] passed\n");
  return 0;
}

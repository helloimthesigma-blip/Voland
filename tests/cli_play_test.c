/**
 * platform/cli/play: the commands of voland-cli --play FILE (DESIGN.md §17).
 * That what they hold reaches a game is in hid_test (test_play_commands).
 */
#define CHECK_NAME "cli_play_test"
#include "check.h"

#include <string.h>

#include "hle/kernel/scheduler.h"
#include "play.h"

#define TICKS_PER_MS (SCHEDULER_TIMER_HZ / 1000u)

static FILE *g_file, *g_answers;
static Cli_Play g_play;

static void begin(const char *lines) {
  g_file = tmpfile();
  g_answers = tmpfile();
  CHECK(g_file && g_answers);
  fputs(lines, g_file);
  rewind(g_file);
  play_init(&g_play, g_file, g_answers);
  g_play.idle_limit_ms = 0; /* a file that has ended was left */
}

/* Whether the answers hold `text`; ends the case. */
static bool answered(const char *text) {
  static char all[4096];
  rewind(g_answers);
  all[fread(all, 1, sizeof(all) - 1u, g_answers)] = '\0';
  fclose(g_file);
  fclose(g_answers);
  return strstr(all, text) != NULL;
}

static void test_times(void) {
  begin("press ZL+PLUS 100\nwait 40\nquit\n");
  uint64_t now = 5000;
  CHECK(play_step(&g_play, now) == PLAY_RUN);
  CHECK(g_play.buttons == (INPUT_BUTTON_ZL | INPUT_BUTTON_PLUS));
  CHECK(play_step(&g_play, now + 100u * TICKS_PER_MS) == PLAY_RUN && g_play.buttons != 0); /* the whole time */
  now += 100u * TICKS_PER_MS + 1u;
  CHECK(play_step(&g_play, now) == PLAY_RUN && g_play.buttons == 0); /* let go, and the next has not begun */
  CHECK(g_play.count == 1);
  now += PLAY_RELEASE_MS * TICKS_PER_MS;
  CHECK(play_step(&g_play, now) == PLAY_RUN && g_play.count == 2);
  now += 40u * TICKS_PER_MS;
  CHECK(play_step(&g_play, now) == PLAY_RUN);
  CHECK(play_step(&g_play, now + 1u) == PLAY_QUIT);
  CHECK(answered("play 1 done press ZL+PLUS 100\nvoland-cli: play 2 done wait 40\n"));
}

static void test_refusals(void) {
  static const char *const lines[] = {
      "press A -5", "press A", "press A 5 6", "press A 600001", "press A 5x", "press + 5", "press A+ 5", "press  5", "press a 5",
      "wait -5", "wait", "wait ", "wait 99999999999999999999", "wait 5 ", "stick 0 0", "stick 0 0 -5", "stick 101 0 5",
      "stick 0 -101 5", "stick 0 0 5 5", "stick x 0 5", "rstick 0 0 +5", "skip 6", "skip -1", "skip", "shot", "shot ", "saves", "saves ",
      "text", "quit now", "Quit",
  };
  for (size_t i = 0; i < sizeof(lines) / sizeof(lines[0]); i++) {
    char file[128], expected[128];
    snprintf(file, sizeof(file), "%s\nquit\n", lines[i]);
    snprintf(expected, sizeof(expected), "play 1 REFUSED %s\n", lines[i]);
    begin(file);
    const Play_Result result = play_step(&g_play, 0);
    if (result != PLAY_QUIT) fprintf(stderr, "taken: \"%s\"\n", lines[i]);
    CHECK(result == PLAY_QUIT && g_play.count == 2 && g_play.buttons == 0);
    CHECK(answered(expected));
  }
  begin("wait 600000\n"); /* the longest */
  CHECK(play_step(&g_play, 0) == PLAY_RUN);
  CHECK(!answered("REFUSED"));

  static char longest[PLAY_LINE_BYTES + 64u];
  memset(longest, 'x', sizeof(longest) - 1u);
  memcpy(longest, "shot ", 5);
  memcpy(longest + sizeof(longest) - 7u, "\nquit\n", 6);
  begin(longest); /* a name cut short is another file */
  CHECK(play_step(&g_play, 0) == PLAY_QUIT);
  CHECK(answered("play 1 REFUSED shot xxx"));
}

static void test_what_the_caller_does(void) {
  begin("shot a b.ppm\nsaves some/folder\nskip 5\ntext Robin Hood\n\n# no command\nquit\n");
  CHECK(play_step(&g_play, 0) == PLAY_SHOT && !strcmp(play_argument(&g_play), "a b.ppm"));
  play_answer(&g_play, false, " (why)");
  CHECK(play_step(&g_play, 0) == PLAY_SAVES && !strcmp(play_argument(&g_play), "some/folder"));
  play_answer(&g_play, true, "");
  CHECK(play_step(&g_play, 0) == PLAY_SKIP && g_play.skip == 5u);
  CHECK(play_step(&g_play, 0) == PLAY_QUIT);
  CHECK(g_play.has_text && !strcmp(g_play.text, "Robin Hood"));
  CHECK(g_play.count == 5); /* the empty line and the comment are none */
  CHECK(answered("play 1 FAILED shot a b.ppm (why)\nvoland-cli: play 2 done saves some/folder\n"));
}

/* The file grows between two looks at it, also in the middle of a line. */
static void test_growing_file(void) {
  begin("wai");
  CHECK(play_step(&g_play, 0) == PLAY_ABANDONED);
  const long at = ftell(g_file);
  fputs("t 1\nshot x\n", g_file);
  fseek(g_file, at, SEEK_SET);
  CHECK(play_step(&g_play, 0) == PLAY_RUN);
  CHECK(play_step(&g_play, TICKS_PER_MS + 1u) == PLAY_SHOT);
  play_answer(&g_play, true, "");
  CHECK(play_step(&g_play, TICKS_PER_MS + 1u) == PLAY_ABANDONED);
  CHECK(answered("no further line"));
}

int main(void) {
  test_times();
  test_refusals();
  test_what_the_caller_does();
  test_growing_file();
  printf("[cli_play_test] passed\n");
  return 0;
}

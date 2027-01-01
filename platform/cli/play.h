/**
 * voland-cli --play FILE (DESIGN.md §17): one command at a time from a file
 * that is read as it grows, timed by the guest's clock.
 *
 *   press A+B MS     hold buttons (A B X Y L R ZL ZR PLUS MINUS LEFT UP
 *                    RIGHT DOWN), then let go for PLAY_RELEASE_MS
 *   stick X Y MS     tilt the left stick (percent, up is +)
 *   rstick X Y MS    tilt the right stick
 *   wait MS
 *   shot FILE.ppm    the newest frame
 *   text TEXT        what every software keyboard from here on is answered
 *   saves DIR        the committed saves, as VOLAND_DUMP_SAVES
 *   skip N           draw one frame of N + 1
 *   quit
 *
 * Empty lines and lines with # are passed over. Each command is answered on
 * stderr: "play N done COMMAND", or "play N REFUSED COMMAND" for one that
 * is not understood, and the next is taken.
 *
 * No slice runs while the file has no further line: play_step waits inside
 * (host time only; the guest's clock does not move). A file that has not
 * grown for `idle_limit_ms` was left by its writer: PLAY_ABANDONED.
 */
#ifndef VOLAND_CLI_PLAY_H
#define VOLAND_CLI_PLAY_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "common/input_region.h"

#define PLAY_LINE_BYTES 512u
#define PLAY_RELEASE_MS 60u           /* let go after a press, so that the next one is a new press */
#define PLAY_MAX_MS 600000u           /* the longest a command may take: ten minutes of the game */
#define PLAY_IDLE_LIMIT_MS 1200000u   /* twenty minutes without a new line; standing stopped (SIGSTOP) does not count */
#define PLAY_AXES 4u

typedef enum Play_Result {
  PLAY_RUN,       /* run a slice with play_input's state */
  PLAY_QUIT,
  PLAY_SHOT,      /* the caller acts on play_argument, answers with play_answer and calls again */
  PLAY_SAVES,
  PLAY_SKIP,      /* `skip` is the number */
  PLAY_ABANDONED,
} Play_Result;

typedef struct Cli_Play {
  FILE *file, *answers;
  uint32_t idle_limit_ms;
  char line[PLAY_LINE_BYTES]; /* the command being carried out, or the start of one */
  size_t length;
  bool too_long;
  uint64_t count;
  uint64_t until, release_until; /* scheduler ticks; 0 = no command is running */
  uint32_t buttons;
  int16_t axes[PLAY_AXES];
  char text[PLAY_LINE_BYTES];
  bool has_text;
  uint32_t skip;
} Cli_Play;

void play_init(Cli_Play *play, FILE *file, FILE *answers);

/* Before a slice at `ticks`: takes commands until one needs time to pass or
 * the caller has something to do. */
Play_Result play_step(Cli_Play *play, uint64_t ticks);

/* What follows the command's name. */
const char *play_argument(const Cli_Play *play);

/* "play N done|FAILED COMMAND" and `detail`. */
void play_answer(const Cli_Play *play, bool done, const char *detail);

/* Player 1's controller as the running command has it, into the input
 * region (common/input_region.h) the guest's hid: service reads. */
void play_write_input(const Cli_Play *play, void *input_region);

#endif

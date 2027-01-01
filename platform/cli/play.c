#define _POSIX_C_SOURCE 200809L /* nanosleep under -std=c11 */
#include "play.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "emulator.h"
#include "hle/kernel/scheduler.h"

#define PLAY_POLL_MS 50u /* how often a file without a new line is looked at */
#define PLAY_PERCENT 100
#define MS_PER_SECOND 1000u
#define NS_PER_MS 1000000l
#define DECIMAL 10

static const struct {
  const char *name;
  uint32_t bit;
} k_buttons[] = {
    {"A", INPUT_BUTTON_A},
    {"B", INPUT_BUTTON_B},
    {"X", INPUT_BUTTON_X},
    {"Y", INPUT_BUTTON_Y},
    {"L", INPUT_BUTTON_L},
    {"R", INPUT_BUTTON_R},
    {"ZL", INPUT_BUTTON_ZL},
    {"ZR", INPUT_BUTTON_ZR},
    {"PLUS", INPUT_BUTTON_PLUS},
    {"MINUS", INPUT_BUTTON_MINUS},
    {"LEFT", INPUT_BUTTON_DPAD_LEFT},
    {"UP", INPUT_BUTTON_DPAD_UP},
    {"RIGHT", INPUT_BUTTON_DPAD_RIGHT},
    {"DOWN", INPUT_BUTTON_DPAD_DOWN},
};

void play_init(Cli_Play *p, FILE *file, FILE *answers) {
  memset(p, 0, sizeof(*p));
  p->file = file;
  p->answers = answers;
  p->idle_limit_ms = PLAY_IDLE_LIMIT_MS;
}

/* "A+LEFT" up to a space -> bits and what follows; 0 when a name is unknown. */
static uint32_t button_bits(const char **at) {
  uint32_t bits = 0;
  for (;;) {
    const size_t n = strcspn(*at, "+ ");
    uint32_t bit = 0;
    for (size_t i = 0; i < sizeof(k_buttons) / sizeof(k_buttons[0]); i++) {
      if (strlen(k_buttons[i].name) == n && !strncmp(k_buttons[i].name, *at, n)) bit = k_buttons[i].bit;
    }
    if (!bit) return 0;
    bits |= bit;
    *at += n;
    if (**at != '+') return bits;
    (*at)++;
  }
}

/* The last word of a command: digits only, nothing after them, at most `max`. */
static bool last_number(const char *at, uint32_t max, uint32_t *out) {
  uint64_t value = 0;
  if (*at == ' ') at++;
  if (!*at) return false;
  for (; *at; at++) {
    if (*at < '0' || *at > '9') return false;
    value = value * DECIMAL + (uint64_t)(*at - '0');
    if (value > max) return false;
  }
  *out = (uint32_t)value;
  return true;
}

/* "X Y MS" of a stick, in percent. */
static bool stick(const char *at, int16_t *axes, uint32_t *ms) {
  long percent[2];
  for (uint32_t i = 0; i < 2u; i++) {
    char *end = NULL;
    percent[i] = strtol(at, &end, DECIMAL);
    if (end == at || *end != ' ' || percent[i] > PLAY_PERCENT || percent[i] < -PLAY_PERCENT) return false;
    at = end;
  }
  if (!last_number(at, PLAY_MAX_MS, ms)) return false;
  for (uint32_t i = 0; i < 2u; i++) axes[i] = (int16_t)(percent[i] * INPUT_AXIS_MAX / PLAY_PERCENT);
  return true;
}

/* The next whole line of the file, or false when there is none yet. */
static bool read_line(Cli_Play *p) {
  int c;
  if (!p->length) p->too_long = false;
  clearerr(p->file);
  while ((c = fgetc(p->file)) != EOF) {
    if (c == '\n') {
      p->line[p->length] = '\0';
      p->length = 0;
      return true;
    }
    if (p->length + 1u < sizeof(p->line)) p->line[p->length++] = (char)c;
    else p->too_long = true;
  }
  return false;
}

static bool wait_for_line(Cli_Play *p) {
  for (uint32_t waited = 0; !read_line(p); waited += PLAY_POLL_MS) {
    if (waited >= p->idle_limit_ms) return false;
    const struct timespec nap = {0, (long)PLAY_POLL_MS * NS_PER_MS};
    nanosleep(&nap, NULL);
  }
  return true;
}

static const char *after(const char *line, const char *name) {
  const size_t n = strlen(name);
  return strncmp(line, name, n) ? NULL : line + n;
}

const char *play_argument(const Cli_Play *p) {
  const char *space = strchr(p->line, ' ');
  return space ? space + 1 : "";
}

void play_answer(const Cli_Play *p, bool done, const char *detail) {
  fprintf(p->answers, "voland-cli: play %llu %s %s%s\n", (unsigned long long)p->count, done ? "done" : "FAILED", p->line, detail);
}

Play_Result play_step(Cli_Play *p, uint64_t ticks) {
  const uint64_t ticks_per_ms = SCHEDULER_TIMER_HZ / MS_PER_SECOND;
  for (;;) {
    if (p->until) {
      if (ticks < p->until) return PLAY_RUN;
      p->buttons = 0;
      memset(p->axes, 0, sizeof(p->axes));
      if (ticks < p->release_until) return PLAY_RUN;
      p->until = p->release_until = 0;
      play_answer(p, true, "");
    }
    if (!wait_for_line(p)) {
      fprintf(p->answers, "voland-cli: play: no further line for %u s, the run ends\n", p->idle_limit_ms / MS_PER_SECOND);
      return PLAY_ABANDONED;
    }
    if (!p->line[0] || p->line[0] == '#') continue;
    p->count++;
    uint32_t ms = 0, release = 0;
    const char *at = NULL;
    bool ok = false;
    if (p->too_long) {
      ok = false;
    } else if ((at = after(p->line, "press ")) != NULL) {
      const uint32_t bits = button_bits(&at);
      ok = bits != 0 && last_number(at, PLAY_MAX_MS, &ms);
      if (ok) p->buttons = bits;
      release = PLAY_RELEASE_MS;
    } else if ((at = after(p->line, "stick ")) != NULL) {
      ok = stick(at, &p->axes[INPUT_AXIS_LEFT_X], &ms);
    } else if ((at = after(p->line, "rstick ")) != NULL) {
      ok = stick(at, &p->axes[INPUT_AXIS_RIGHT_X], &ms);
    } else if ((at = after(p->line, "wait ")) != NULL) {
      ok = last_number(at, PLAY_MAX_MS, &ms);
    } else if ((at = after(p->line, "text ")) != NULL) {
      snprintf(p->text, sizeof(p->text), "%s", at);
      p->has_text = true;
      play_answer(p, true, "");
      continue;
    } else if ((at = after(p->line, "skip ")) != NULL && last_number(at, EMULATOR_MAX_FRAME_SKIP, &p->skip)) {
      return PLAY_SKIP;
    } else if ((at = after(p->line, "shot ")) != NULL && *at) {
      return PLAY_SHOT;
    } else if ((at = after(p->line, "saves ")) != NULL && *at) {
      return PLAY_SAVES;
    } else if (!strcmp(p->line, "quit")) {
      return PLAY_QUIT;
    }
    if (!ok) {
      fprintf(p->answers, "voland-cli: play %llu REFUSED %s\n", (unsigned long long)p->count, p->line);
      continue;
    }
    p->until = ticks + ms * ticks_per_ms + 1u;
    p->release_until = p->until + release * ticks_per_ms;
  }
}

void play_write_input(const Cli_Play *p, void *region) {
  Input_Controller_State state;
  memset(&state, 0, sizeof(state));
  state.flags = INPUT_FLAG_CONNECTED | ((uint32_t)INPUT_DEVICE_STANDARD_GAMEPAD << INPUT_FLAG_DEVICE_KIND_SHIFT);
  state.buttons = p->buttons;
  memcpy(state.axes, p->axes, sizeof(p->axes));
  input_region_write_begin(region, 0);
  input_region_write_payload(region, 0, &state);
  input_region_write_end(region, 0);
}

#include "sound_meter.h"

#include <stdbool.h>
#include <string.h>

static float level(float v) { return v < 0.0f ? -v : v; }

void sound_meter_block(Sound_Meter *m, uint32_t frames) {
  const uint32_t block = frames <= SOUND_BLOCK_MAX ? frames : 0u;
  if (block == m->block) return;
  m->block = block;
  m->place = 0;
  memset(m->at, 0, sizeof(m->at));
}

/* Whether the step SOUND_JUMP_AROUND frames ago was a jump. */
static bool jumped(const Sound_Meter *m) {
  const float step = m->step[(m->step_at + SOUND_JUMP_AROUND) % SOUND_JUMP_STEPS];
  if (step < SOUND_JUMP) return false;
  uint32_t as_large = 0; /* the step itself is one */
  for (uint32_t k = 0; k < SOUND_JUMP_STEPS; k++) as_large += m->step[k] * SOUND_JUMP_OVER > step;
  return as_large <= 1u + SOUND_JUMP_OTHERS;
}

static void find_jump(Sound_Meter *m, float left, float right) {
  const float a = level(left - m->last[0]), b = level(right - m->last[1]);
  m->last[0] = left;
  m->last[1] = right;
  m->step[m->step_at] = a > b ? a : b;
  m->step_at = (m->step_at + 1u) % SOUND_JUMP_STEPS;
  if (!m->block) return;
  if (jumped(m)) {
    m->jumps++;
    const uint32_t hits = ++m->at[(m->place + m->block - SOUND_JUMP_AROUND % m->block) % m->block];
    if ((uint64_t)hits * m->block > m->block_jumps * m->jump_block) { /* by the time they stand for: long blocks are fewer */
      m->block_jumps = hits;
      m->jump_block = m->block;
    }
  }
  m->place = m->place + 1u < m->block ? m->place + 1u : 0u;
}

void sound_meter_add(Sound_Meter *m, const float *samples, uint32_t frames) {
  for (uint32_t i = 0; i < frames; i++) {
    const float left = level(samples[i * SOUND_METER_CHANNELS]), right = level(samples[i * SOUND_METER_CHANNELS + 1u]);
    const float loud = left > right ? left : right;
    find_jump(m, samples[i * SOUND_METER_CHANNELS], samples[i * SOUND_METER_CHANNELS + 1u]);
    if (samples[i * SOUND_METER_CHANNELS] != samples[i * SOUND_METER_CHANNELS + 1u]) m->sides_apart++;
    if (left > m->peak[0]) m->peak[0] = left;
    if (right > m->peak[1]) m->peak[1] = right;
    if (loud < SOUND_NOTHING) {
      if (m->silent++ == 0) {
        m->cut = 0;
        for (uint32_t k = 0; k < SOUND_EDGE_FRAMES; k++) m->cut |= m->recent[k] >= SOUND_EDGE;
      }
      continue;
    }
    if (m->cut && m->silent >= SOUND_PIECE_MIN && m->silent <= SOUND_PIECE_MAX) {
      m->silent_pieces++;
      m->sound_frames += m->silent;
    }
    m->silent = 0;
    m->cut = 0;
    m->sound_frames++;
    m->recent[m->recent_at] = loud;
    m->recent_at = (m->recent_at + 1u) % SOUND_EDGE_FRAMES;
  }
}

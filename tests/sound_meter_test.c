/* The sound meter of the command line, on made-up recordings: whole, with
 * every second block missing, with one side missing. */
#include "sound_meter.h"

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#define RATE 48000u
#define BLOCK 441u /* not a divisor of anything here: a piece crosses calls */

static int g_failures;
#define CHECK(x) do { if (!(x)) { printf("sound_meter_test.c:%d: %s\n", __LINE__, #x); g_failures++; } } while (0)

/* A second of 440 Hz, silent where (i mod period) lies in [from, to). */
static Sound_Meter tone(uint32_t period, uint32_t from, uint32_t to, float right) {
  Sound_Meter m;
  memset(&m, 0, sizeof(m));
  float s[BLOCK * SOUND_METER_CHANNELS];
  for (uint32_t at = 0; at < RATE; at += BLOCK) {
    const uint32_t n = RATE - at < BLOCK ? RATE - at : BLOCK;
    for (uint32_t i = 0; i < n; i++) {
      const uint32_t t = at + i, p = t % period;
      s[i * 2u] = p >= from && p < to ? 0.0f : 0.25f * (float)cos((double)t * 2.0 * 3.14159265358979 * 440.0 / RATE);
      s[i * 2u + 1u] = s[i * 2u] * right;
    }
    sound_meter_add(&m, s, n);
  }
  return m;
}

#define GAME_BLOCK 800u
#define BLOCKS 600u /* ten seconds */
#define SHIFT 4u
#define SNARE_BLOCKS 7u /* 8.6 a second */
#define KICK_BLOCKS 15u /* 4 a second */

/* The sound at frame t: a tone, and drums at full strength from their first
 * frame on: one of noise, and a low one that swings on smoothly. */
static float music(uint32_t t, bool drums) {
  const double tone = 0.2 * sin((double)t * 2.0 * 3.14159265358979 * 440.0 / RATE);
  if (!drums) return (float)tone;
  const uint32_t snare = t % (SNARE_BLOCKS * GAME_BLOCK), kick = t % (KICK_BLOCKS * GAME_BLOCK), noise = (t * 2654435761u) >> 16;
  return (float)(tone + 0.4 * exp(-(double)snare / 300.0) * ((double)(noise & 0xffffu) / 32768.0 - 1.0) +
                 0.3 * exp(-(double)kick / 2000.0) * cos((double)kick * 2.0 * 3.14159265358979 * 60.0 / RATE));
}

static Sound_Meter blocks(bool shifted, bool drums) {
  Sound_Meter m;
  memset(&m, 0, sizeof(m));
  sound_meter_block(&m, GAME_BLOCK);
  float s[GAME_BLOCK * SOUND_METER_CHANNELS];
  for (uint32_t b = 0; b < BLOCKS; b++) {
    for (uint32_t i = 0; i < GAME_BLOCK; i++) {
      uint32_t t = b * GAME_BLOCK + i;
      if (shifted && (b & 1u)) t = i + SHIFT < GAME_BLOCK ? t + SHIFT : t + SHIFT + 37u * b; /* past its end: whatever lies there */
      s[i * 2u] = s[i * 2u + 1u] = music(t, drums);
    }
    sound_meter_add(&m, s, GAME_BLOCK);
  }
  return m;
}

int main(void) {
  const Sound_Meter whole = tone(RATE, 0, 0, 1.0f);
  CHECK(whole.silent_pieces == 0 && whole.sound_frames > RATE - RATE / 100u && whole.sound_frames <= RATE);
  CHECK(whole.sides_apart == 0 && tone(RATE, 0, 0, 0.5f).sides_apart > RATE - RATE / 100u);
  CHECK(whole.peak[0] > 0.249f && whole.peak[0] <= 0.25f && whole.peak[1] == whole.peak[0]);

  /* A cut may fall on the wave's zero, so not all of them need count. */
  const Sound_Meter half = tone(1600u, 800u, 1600u, 1.0f);
  CHECK(half.silent_pieces >= 27u && half.silent_pieces <= 30u);

  CHECK(tone(RATE, 1000u, 1000u + SOUND_PIECE_MIN - 1u, 1.0f).silent_pieces == 0);
  CHECK(tone(RATE, 1000u, 1000u + SOUND_PIECE_MIN, 1.0f).silent_pieces == 1u);
  CHECK(tone(RATE, 1000u, 1000u + SOUND_PIECE_MAX, 1.0f).silent_pieces == 1u);
  CHECK(tone(RATE, 1000u, 1000u + SOUND_PIECE_MAX + 1u, 1.0f).silent_pieces == 0);

  /* A sound that fades out, a rest, the next one: no fault. */
  Sound_Meter m;
  memset(&m, 0, sizeof(m));
  static float fade[4800u * SOUND_METER_CHANNELS], rest[1000u * SOUND_METER_CHANNELS];
  for (uint32_t i = 0; i < 4800u; i++) fade[i * 2u] = fade[i * 2u + 1u] = 0.25f * (1.0f - (float)i / 4800.0f) * (float)cos(i / 10.0);
  sound_meter_add(&m, fade, 4800u);
  sound_meter_add(&m, rest, 1000u);
  sound_meter_add(&m, fade, 4800u);
  CHECK(m.silent_pieces == 0);

  /* A long silence, then two holes a second: they count against the time
   * that holds sound, the holes included. */
  memset(&m, 0, sizeof(m));
  static float second[RATE * SOUND_METER_CHANNELS];
  for (uint32_t s = 0; s < 20u; s++) sound_meter_add(&m, second, RATE);
  CHECK(m.sound_frames == 0 && m.silent_pieces == 0);
  for (uint32_t i = 0; i < RATE; i++)
    second[i * 2u] = second[i * 2u + 1u] = i % (RATE / 2u) < 800u ? 0.0f : 0.25f * (float)cos((double)i * 2.0 * 3.14159265358979 * 440.0 / RATE);
  for (uint32_t s = 0; s < 10u; s++) sound_meter_add(&m, second, RATE);
  CHECK(m.silent_pieces >= 18u && m.silent_pieces <= 20u);
  CHECK(m.sound_frames > 99u * RATE / 10u && m.sound_frames <= 10u * RATE);

  /* Drums that begin hard on a block's first frame, over a tone: a low one
   * is a jump, and still only one block in fifteen has it. */
  const Sound_Meter drums = blocks(false, true);
  CHECK(drums.sound_frames > 9u * RATE && drums.block_jumps > 0 && drums.block_jumps * 10u < BLOCKS);
  CHECK(blocks(false, false).jumps == 0);
  /* Every second block read four frames late, so its end is another block's. */
  const Sound_Meter shifted = blocks(true, false), both = blocks(true, true);
  CHECK(shifted.block_jumps * 5u > BLOCKS && shifted.block_jumps * 4u >= shifted.jumps && shifted.silent_pieces == 0);
  CHECK(both.block_jumps * 5u > BLOCKS && both.block_jumps * 4u >= both.jumps);
  /* Another block length starts the places anew, and an unknown or a very
   * long one is not looked at. */
  Sound_Meter other = shifted;
  sound_meter_block(&other, GAME_BLOCK);
  CHECK(other.at[0] == shifted.block_jumps);
  sound_meter_block(&other, GAME_BLOCK / 2u);
  CHECK(other.at[0] == 0 && other.block_jumps == shifted.block_jumps);
  /* The highest count keeps its own length: whole sound in short blocks, or
   * in none, does not hide it, nor do more jumps that stand for less time. */
  sound_meter_block(&other, 240u);
  sound_meter_add(&other, second, RATE);
  CHECK(other.block_jumps == shifted.block_jumps && other.jump_block == GAME_BLOCK && other.jump_block != other.block);
  static float edges[240u * SOUND_METER_CHANNELS];
  for (uint32_t i = 0; i < 240u * SOUND_METER_CHANNELS; i++) edges[i] = i < 240u ? 0.1f : -0.1f; /* two jumps in each block */
  for (uint32_t b = 0; b < shifted.block_jumps + 10u; b++) sound_meter_add(&other, edges, 240u);
  CHECK(other.at[0] > shifted.block_jumps && other.block_jumps == shifted.block_jumps && other.jump_block == GAME_BLOCK);
  sound_meter_block(&other, SOUND_BLOCK_MAX + 1u);
  CHECK(other.block == 0);
  const uint64_t jumps = other.jumps;
  sound_meter_add(&other, edges, 240u);
  CHECK(other.jumps == jumps && other.jump_block == GAME_BLOCK);

  const Sound_Meter left = tone(RATE, 0, 0, 0.0f);
  CHECK(left.peak[0] > 0.249f && left.peak[1] == 0.0f);

  printf("sound_meter_test: %d failure(s)\n", g_failures);
  return g_failures != 0;
}

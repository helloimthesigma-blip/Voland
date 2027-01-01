/**
 * What is wrong with the sound that was put out, counted sample by sample:
 * a peak alone says "there is sound" also when every second block is
 * missing (Undertale, until 2026-12-30). The page's sound thread counts by
 * the same rules (platform/web/src/audio/sound-meter.ts), but not the jumps.
 *
 * A silent piece is a run of SOUND_PIECE_MIN to SOUND_PIECE_MAX frames of
 * nothing that begins straight after a loud sample. Sound that ends by
 * itself fades out, and a rest is longer. They count against the time that
 * holds sound, not all that was put out: a game may load for minutes.
 *
 * A jump is a step from one sample to the next that is far over nearly all
 * of the steps on both sides of it: two pieces of sound that do not belong
 * together meet there (Katana ZERO, until 2026-12-30: a few frames of each
 * second block came from elsewhere). A drum or a shot goes on roughly, so it
 * is none; a single one may still look like it. So what counts is how many
 * fall on the same place of the blocks the game hands over.
 */
#ifndef VOLAND_CLI_SOUND_METER_H
#define VOLAND_CLI_SOUND_METER_H

#include <stdint.h>

#define SOUND_METER_CHANNELS 2u
#define SOUND_PIECE_MIN 200u          /* frames: 4 ms at 48 kHz */
#define SOUND_PIECE_MAX 4000u         /* 83 ms */
#define SOUND_EDGE 0.01f              /* how loud one of the last SOUND_EDGE_FRAMES must have been */
#define SOUND_EDGE_FRAMES 4u
#define SOUND_JUMP 0.02f              /* the smallest step that can be a jump */
#define SOUND_JUMP_OVER 8.0f          /* how far over the steps around it */
#define SOUND_JUMP_AROUND 8u          /* that many steps on each side */
#define SOUND_JUMP_OTHERS 2u          /* of which so many may be as large: the block's other end */
#define SOUND_JUMP_STEPS (2u * SOUND_JUMP_AROUND + 1u)
#define SOUND_BLOCK_MAX 4096u         /* frames; longer blocks are not looked at */
#define SOUND_NOTHING (0.5f / 32768.0f) /* half a step of 16-bit sound */

typedef struct Sound_Meter {
  uint64_t sound_frames; /* those with sound, and the silent pieces */
  uint64_t silent_pieces;
  uint64_t sides_apart;  /* frames whose two sides differ; none: one sound on both */
  float peak[SOUND_METER_CHANNELS]; /* the loudest sample of each side, 0..1 */
  /* The scan's own state. */
  float recent[SOUND_EDGE_FRAMES];  /* how loud the last frames before the silence were, a ring */
  uint32_t recent_at;
  uint64_t silent;                  /* frames of nothing so far */
  uint32_t cut;                     /* 1: that silence began on a loud sample */
  /* Jumps, by their place in the game's blocks. */
  uint64_t jumps;
  uint64_t block_jumps;             /* of these, at the place that has the most for its blocks' length */
  uint32_t jump_block;              /* that length in frames; 0: no jump yet */
  uint32_t block;                   /* the length now; 0: not known, so nothing is counted */
  uint32_t place;                   /* of the next frame in its block */
  uint32_t step_at;
  float step[SOUND_JUMP_STEPS];     /* the last steps, a ring */
  float last[SOUND_METER_CHANNELS];
  uint32_t at[SOUND_BLOCK_MAX];     /* jumps at each place: between it and the frame before */
} Sound_Meter;

/* Counts `frames` interleaved stereo frames that follow those before. A
 * meter starts all zero. */
void sound_meter_add(Sound_Meter *meter, const float *samples, uint32_t frames);
/* The game's blocks are `frames` long from here on. Where in a block the next
 * frame lies does not matter, only that the blocks follow each other. A new
 * length starts the places anew; the highest count so far stays, with its own. */
void sound_meter_block(Sound_Meter *meter, uint32_t frames);

#endif /* VOLAND_CLI_SOUND_METER_H */

/**
 * The §14 audio ring, producer side (and a drain for native hosts that
 * have no audio device: the CLI). Layout per §14 / layout.h:
 *   +0 write index (u32, frames, written by the DSP)
 *   +4 read index  (u32, frames, written by the consumer)
 *   +8 float32 frames, LAYOUT_AUDIO_RING_CHANNELS interleaved,
 *      LAYOUT_AUDIO_RING_CAPACITY_FRAMES of them
 * Indices count frames modulo 2^32; fill = write - read. The producer
 * never overwrites unread frames: what does not fit is dropped and
 * counted (the consumer's underruns are its own counter, §14).
 */
#ifndef SWITCH_AUDIO_AUDIO_RING_H
#define SWITCH_AUDIO_AUDIO_RING_H

#include <stdint.h>

#include "common/layout.h"

#define AUDIO_RING_SAMPLE_RATE 48000u
#define AUDIO_RING_CHANNELS ((uint32_t)LAYOUT_AUDIO_RING_CHANNELS)
#define AUDIO_RING_CAPACITY ((uint32_t)LAYOUT_AUDIO_RING_CAPACITY_FRAMES)
#define AUDIO_RING_OFFSET_WRITE 0u
#define AUDIO_RING_OFFSET_READ 4u
#define AUDIO_RING_OFFSET_DATA 8u

/* Zeroes both indices. */
void audio_ring_reset(void);

/* Frames the ring can take now. */
uint32_t audio_ring_space(void);

/* Appends up to `count` interleaved stereo frames; returns how many fit. */
uint32_t audio_ring_write(const float *frames, uint32_t count);

/* Consumer side for hosts without a device: copies up to `max` frames
 * out (NULL discards them) and advances the read index. */
uint32_t audio_ring_drain(float *out, uint32_t max);

/* Frames dropped because the ring was full (or a mix stream ran too far
 * ahead of the others), since the last reset. */
uint64_t audio_ring_dropped(void);

/* Mixing (§14): the system's producers - the audio renderer and the
 * audio-out session - play at the same time on hardware, so their frames
 * are summed frame for frame, not appended one after the other. Each
 * producer adds the frames its elapsed virtual time made (silence while
 * it has nothing to play); a flush writes, summed and clamped, as many
 * frames as every live stream has queued, and keeps the rest (under one
 * render block) for the next flush. A stream that is not live is drained
 * alongside whatever is. */
typedef enum Audio_Ring_Stream {
  AUDIO_RING_STREAM_RENDERER = 0,
  AUDIO_RING_STREAM_AUDOUT = 1,
  AUDIO_RING_STREAMS = 2,
} Audio_Ring_Stream;

#define AUDIO_RING_STREAM_BIT(stream) (1u << (uint32_t)(stream))

/* Queues `count` interleaved stereo frames for `stream` (NULL: silence).
 * A stream more than AUDIO_RING_MIX_FRAMES ahead loses its oldest frames
 * (counted as dropped). */
#define AUDIO_RING_MIX_FRAMES 9600u /* 200 ms at 48 kHz */
void audio_ring_mix(Audio_Ring_Stream stream, const float *frames, uint32_t count);

/* Writes the mixed frames every stream in `live_mask` (AUDIO_RING_STREAM_BIT)
 * has queued; with no live stream, drains everything queued. */
void audio_ring_mix_flush(uint32_t live_mask);

#endif /* SWITCH_AUDIO_AUDIO_RING_H */

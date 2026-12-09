#include "audio/audio_ring.h"

#include <stdatomic.h>
#include <stddef.h>
#include <string.h>

#include "common/log.h"

/* Overflows logged (each drop is audible; a steady stream means the
 * consumer's setpoint leaves too little room for the producer's bursts). */
#define AUDIO_RING_DROP_LOGS 8u
#define AUDIO_RING_DROP_LOG_EVERY 32u /* after those, every this many */

static uint64_t g_dropped;
static uint32_t g_drop_events;

/* Mix streams (audio_ring_mix): frames queued per producer. */
#define MIX_CHUNK_FRAMES 256u
#define MIX_SLACK_FRAMES 480u /* two 240-frame render blocks */
static float g_mix[AUDIO_RING_STREAMS][AUDIO_RING_MIX_FRAMES * AUDIO_RING_CHANNELS];
static uint32_t g_mix_len[AUDIO_RING_STREAMS];

static uint8_t *region(void) {
  const Memory_Layout *layout = layout_get();
  return layout ? (uint8_t *)(uintptr_t)layout->audio_ring_base : NULL;
}

static _Atomic uint32_t *index_at(uint32_t offset) { return (_Atomic uint32_t *)(void *)(region() + offset); }
static float *data(void) { return (float *)(void *)(region() + AUDIO_RING_OFFSET_DATA); }

void audio_ring_reset(void) {
  if (!region()) return;
  atomic_store_explicit(index_at(AUDIO_RING_OFFSET_WRITE), 0u, memory_order_relaxed);
  atomic_store_explicit(index_at(AUDIO_RING_OFFSET_READ), 0u, memory_order_relaxed);
  g_dropped = 0;
  g_drop_events = 0;
  memset(g_mix_len, 0, sizeof(g_mix_len));
}

uint32_t audio_ring_space(void) {
  if (!region()) return 0;
  const uint32_t w = atomic_load_explicit(index_at(AUDIO_RING_OFFSET_WRITE), memory_order_relaxed);
  const uint32_t r = atomic_load_explicit(index_at(AUDIO_RING_OFFSET_READ), memory_order_acquire);
  const uint32_t fill = w - r;
  return fill >= AUDIO_RING_CAPACITY ? 0u : AUDIO_RING_CAPACITY - fill;
}

uint32_t audio_ring_write(const float *frames, uint32_t count) {
  if (!region()) return 0;
  const uint32_t space = audio_ring_space();
  const uint32_t n = count < space ? count : space;
  if (n < count) {
    g_dropped += count - n;
    if (++g_drop_events <= AUDIO_RING_DROP_LOGS || g_drop_events % AUDIO_RING_DROP_LOG_EVERY == 0u)
      log_info("[audio] ring full: %u of %u frames dropped (%llu in all, %u times)", count - n, count,
               (unsigned long long)g_dropped, g_drop_events);
  }
  uint32_t w = atomic_load_explicit(index_at(AUDIO_RING_OFFSET_WRITE), memory_order_relaxed);
  float *ring = data();
  for (uint32_t i = 0; i < n; i++, w++) {
    memcpy(ring + (size_t)(w % AUDIO_RING_CAPACITY) * AUDIO_RING_CHANNELS, frames + (size_t)i * AUDIO_RING_CHANNELS,
           AUDIO_RING_CHANNELS * sizeof(float));
  }
  atomic_store_explicit(index_at(AUDIO_RING_OFFSET_WRITE), w, memory_order_release);
  return n;
}

uint32_t audio_ring_drain(float *out, uint32_t max) {
  if (!region()) return 0;
  uint32_t r = atomic_load_explicit(index_at(AUDIO_RING_OFFSET_READ), memory_order_relaxed);
  const uint32_t w = atomic_load_explicit(index_at(AUDIO_RING_OFFSET_WRITE), memory_order_acquire);
  const uint32_t available = w - r;
  const uint32_t n = available < max ? available : max;
  const float *ring = data();
  for (uint32_t i = 0; i < n && out; i++) {
    memcpy(out + (size_t)i * AUDIO_RING_CHANNELS, ring + (size_t)((r + i) % AUDIO_RING_CAPACITY) * AUDIO_RING_CHANNELS,
           AUDIO_RING_CHANNELS * sizeof(float));
  }
  atomic_store_explicit(index_at(AUDIO_RING_OFFSET_READ), r + n, memory_order_release);
  return n;
}

uint64_t audio_ring_dropped(void) { return g_dropped; }

/* Drops the first `n` queued frames of a stream. */
static void mix_consume(uint32_t stream, uint32_t n) {
  const uint32_t len = g_mix_len[stream];
  if (n >= len) {
    g_mix_len[stream] = 0;
    return;
  }
  memmove(g_mix[stream], g_mix[stream] + (size_t)n * AUDIO_RING_CHANNELS,
          (size_t)(len - n) * AUDIO_RING_CHANNELS * sizeof(float));
  g_mix_len[stream] = len - n;
}

void audio_ring_mix(Audio_Ring_Stream stream, const float *frames, uint32_t count) {
  if ((uint32_t)stream >= AUDIO_RING_STREAMS || count == 0) return;
  if (count > AUDIO_RING_MIX_FRAMES) { /* keep the newest */
    if (frames) frames += (size_t)(count - AUDIO_RING_MIX_FRAMES) * AUDIO_RING_CHANNELS;
    g_dropped += count - AUDIO_RING_MIX_FRAMES;
    count = AUDIO_RING_MIX_FRAMES;
  }
  const uint32_t len = g_mix_len[stream];
  if (len + count > AUDIO_RING_MIX_FRAMES) {
    const uint32_t excess = len + count - AUDIO_RING_MIX_FRAMES;
    g_dropped += excess;
    mix_consume((uint32_t)stream, excess);
  }
  float *at = g_mix[stream] + (size_t)g_mix_len[stream] * AUDIO_RING_CHANNELS;
  if (frames) memcpy(at, frames, (size_t)count * AUDIO_RING_CHANNELS * sizeof(float));
  else memset(at, 0, (size_t)count * AUDIO_RING_CHANNELS * sizeof(float));
  g_mix_len[stream] += count;
}

void audio_ring_mix_flush(uint32_t live_mask) {
  uint32_t n = UINT32_MAX;
  uint32_t most = 0;
  for (uint32_t st = 0; st < AUDIO_RING_STREAMS; st++) {
    if (g_mix_len[st] > most) most = g_mix_len[st];
    if ((live_mask & AUDIO_RING_STREAM_BIT(st)) && g_mix_len[st] < n) n = g_mix_len[st];
  }
  if (n == UINT32_MAX) n = most; /* nothing live: drain */
  float chunk[MIX_CHUNK_FRAMES * AUDIO_RING_CHANNELS];
  for (uint32_t done = 0; done < n;) {
    const uint32_t k = n - done < MIX_CHUNK_FRAMES ? n - done : MIX_CHUNK_FRAMES;
    memset(chunk, 0, sizeof(chunk));
    for (uint32_t st = 0; st < AUDIO_RING_STREAMS; st++) {
      const uint32_t have = g_mix_len[st] > done ? g_mix_len[st] - done : 0u;
      const uint32_t take = have < k ? have : k;
      const float *src = g_mix[st] + (size_t)done * AUDIO_RING_CHANNELS;
      for (uint32_t i = 0; i < take * AUDIO_RING_CHANNELS; i++) chunk[i] += src[i];
    }
    for (uint32_t i = 0; i < k * AUDIO_RING_CHANNELS; i++) chunk[i] = chunk[i] > 1.0f ? 1.0f : (chunk[i] < -1.0f ? -1.0f : chunk[i]);
    (void)audio_ring_write(chunk, k);
    done += k;
  }
  for (uint32_t st = 0; st < AUDIO_RING_STREAMS; st++) {
    mix_consume(st, n);
    /* Live streams make the same frames per virtual time, so what one
     * keeps is under a render block - unless a catch-up capped another
     * (audren renders at most 100 ms an update): drop the surplus rather
     * than play this stream late from then on. */
    if ((live_mask & AUDIO_RING_STREAM_BIT(st)) && g_mix_len[st] > MIX_SLACK_FRAMES) {
      g_dropped += g_mix_len[st] - MIX_SLACK_FRAMES;
      mix_consume(st, g_mix_len[st] - MIX_SLACK_FRAMES);
    }
  }
}

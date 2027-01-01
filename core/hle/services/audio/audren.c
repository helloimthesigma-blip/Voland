#include "hle/services/audio/audren.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "audio/audio_ring.h"
#include "common/log.h"
#include "hle/kernel/scheduler.h"
#include "hle/services/service_util.h"

/* Update buffer records (libnx audren.h, renderer REV1-REV6). */
#define HEADER_BYTES 0x40u
#define BEHAVIOR_OUT_BYTES 0xB0u
#define MEMPOOL_IN_BYTES 0x20u
#define MEMPOOL_OUT_BYTES 0x10u
#define CHANNEL_IN_BYTES 0x70u
#define VOICE_IN_BYTES 0x170u
#define VOICE_OUT_BYTES 0x10u
#define EFFECT_OUT_BYTES 0x10u
#define EFFECT_OUT_BYTES_V2 0x90u /* revision 9 on: state, then a 0x80-byte result block */
#define REVISION_EFFECT_OUT_V2 9u
#define EFFECT_IN_ENABLED 0x02u     /* u8 in an effect's input (type, is_new, enabled, ...) */
/* Out status usage states, as the SDK reads them: nn::audio::Is*Removable
 * accepts 1 (never reported) or 4 - the renderer's "disabled". */
#define EFFECT_STATE_ENABLED 2u
#define EFFECT_STATE_DISABLED 4u
#define EFFECT_TYPE_AUX 2u
#define EFFECT_TYPE_DELAY 3u
#define EFFECT_IN_NEW 0x01u
#define EFFECT_IN_WORKBUFFER 0x08u      /* u64 address, then u64 size */
#define EFFECT_IN_WORKBUFFER_SIZE 0x10u
/* Delay parameters, relative to the specific block. Gains and the sample
 * rate are Q14 fixed point; the times are milliseconds. */
#define DELAY_INPUTS 0x00u              /* s8[6] */
#define DELAY_OUTPUTS 0x06u             /* s8[6] */
#define DELAY_CHANNELS 0x0Eu            /* u16 (0x0C: the maximum) */
#define DELAY_TIME 0x14u
#define DELAY_RATE 0x18u
#define DELAY_IN_GAIN 0x1Cu
#define DELAY_FEEDBACK 0x20u
#define DELAY_WET 0x24u
#define DELAY_DRY 0x28u
#define DELAY_SPREAD 0x2Cu
#define DELAY_LOWPASS 0x30u
#define DELAY_Q14 16384.0f
#define DELAY_FEEDBACK_SCALE (16056.0f / DELAY_Q14) /* feedback is held a little under the gain given */
#define DELAY_LOWPASS_SCALE (15564.0f / DELAY_Q14)
#define DELAY_MS_PER_S 1000.0f
#define DELAY_CHANNEL_MAPPING_REVISION 11u /* before: 6-channel slots in FL FR BL BR C LFE order */
#define DELAY_LFE 3u
#define DELAY_ZERO_CHUNK 0x1000u
#define EFFECT_TYPE_BIQUAD 6u
#define EFFECT_TYPE_I3DL2 5u
/* I3DL2 reverb parameters (relative to the specific block): f32 in
 * millibels, seconds, percent and hertz, as I3DL2 states them; dry gain
 * linear. */
#define I3DL2_INPUTS 0x00u
#define I3DL2_OUTPUTS 0x06u
#define I3DL2_CHANNELS_MAX 0x0Cu
#define I3DL2_CHANNELS 0x0Eu
#define I3DL2_RATE 0x14u              /* u32 Hz */
#define I3DL2_ROOM_HF_GAIN 0x18u
#define I3DL2_HF_REFERENCE 0x1Cu
#define I3DL2_DECAY_TIME 0x20u
#define I3DL2_HF_DECAY_RATIO 0x24u
#define I3DL2_ROOM_GAIN 0x28u
#define I3DL2_REFLECTION_GAIN 0x2Cu
#define I3DL2_REVERB_GAIN 0x30u
#define I3DL2_DIFFUSION 0x34u
#define I3DL2_REFLECTION_DELAY 0x38u
#define I3DL2_REVERB_DELAY 0x3Cu
#define I3DL2_DENSITY 0x40u
#define I3DL2_DRY_GAIN 0x44u
#define I3DL2_STATE 0x48u
#define I3DL2_LINE_EARLY 13u
#define I3DL2_LINE_CENTER 12u
#define I3DL2_LINE_AP0 4u               /* 4..7, then all-pass 1 at 8..11 */
#define I3DL2_LINE_AP1 8u
#define I3DL2_CENTER_MS 5.0f
#define I3DL2_GAIN_CAP_MB 5000.0f
#define I3DL2_MB_PER_DECADE 2000.0f
#define I3DL2_SILENT_DECADES (-5.3f)
#define I3DL2_LOWPASS_MAX 0.99723f
#define I3DL2_DIFFUSION_SCALE 0.006f    /* percent -> all-pass gain, 0..0.6 */
#define I3DL2_ALLPASS1_SCALE (-0.9f)
#define I3DL2_DECAY_DB (-60.0f)
#define I3DL2_SHELF_GAIN 0.7071f
#define I3DL2_TAP_SCALE 0.9998f
#define I3DL2_TAP_OFFSET_S 0.02f
#define I3DL2_OUT_LIMIT 256.0f          /* the console's s32 clamp at 16-bit scale */
#define DEGREES_TO_RADIANS (3.14159265358979f / 180.0f)
#define CHANNEL_IN_USE 0x64u /* u8 in a channel resource (id, 24 volumes, in use) */
#define CLIP_REPORT_SAMPLES (48000ull * 2ull * 10ull) /* 10 s of stereo */
#define EFFECT_TYPE_LIMITER 7u
#define EFFECT_TYPE_REVERB 4u
#define EFFECT_TYPE_BUFFER_MIXER 1u
/* Buffer mixer parameters (relative to the specific block). */
#define MIXER_INPUTS 0x00u               /* s8[24] */
#define MIXER_OUTPUTS 0x18u              /* s8[24] */
#define MIXER_VOLUMES 0x30u              /* f32[24] */
#define MIXER_COUNT 0x90u                /* u32 */
#define MIXER_PARAM_BYTES 0x94u
/* Plain reverb parameters (relative to the specific block): channels as
 * I3DL2's; the rest Q14 (the rate in kHz, times in ms and s). */
#define REVERB_RATE 0x10u
#define REVERB_EARLY_MODE 0x14u
#define REVERB_EARLY_GAIN 0x18u
#define REVERB_PRE_DELAY 0x1Cu
#define REVERB_LATE_MODE 0x20u
#define REVERB_LATE_GAIN 0x24u
#define REVERB_DECAY_TIME 0x28u
#define REVERB_HF_DECAY_RATIO 0x2Cu
#define REVERB_COLOURATION 0x30u
#define REVERB_BASE_GAIN 0x34u
#define REVERB_WET_GAIN 0x38u
#define REVERB_DRY_GAIN 0x3Cu
#define REVERB_STATE 0x40u
#define REVERB_MODES 5u
#define REVERB_LINE_PRE 8u               /* after 4 network lines and 4 all-passes */
#define REVERB_LINE_CENTER 9u
#define REVERB_LINES 10u
#define REVERB_PRE_DELAY_MS 350.0f
#define REVERB_CENTER_MS 5.0f
#define REVERB_KHZ 48.0f                 /* line capacities: the renderer's rate */
#define REVERB_ALLPASS_MAX 0.5999755859375f
#define REVERB_DECAY_MIN 0.0001f
#define REVERB_DECAY_DECADES (-3.0f)     /* -60 dB over the decay time */
#define REVERB_HF_RATIO_MIN 0.001f
#define REVERB_HF_RATIO_MAX 0.999f
#define REVERB_HF_FLAT 0.9949f
#define REVERB_HF_ANGLE 1280.0f          /* degrees x kHz */
#define REVERB_COEF_MIN 0.0001f
#define REVERB_LINE_GAIN 0.70709228515625f
#define REVERB_LFE_GAIN 0.2f
#define PARAM_STATE_INITIALIZED 0u
#define PARAM_STATE_UPDATED 2u
/* Biquad filter effect parameters (relative to the specific block): Q14
 * coefficients before revision 9, f32 from then on. */
#define BIQUAD_FX_INPUTS 0x00u
#define BIQUAD_FX_OUTPUTS 0x06u
#define BIQUAD_FX_B_Q14 0x0Cu         /* s16[3], then a1 a2 s16[2] at 0x12 */
#define BIQUAD_FX_A_Q14 0x12u
#define BIQUAD_FX_CHANNELS_V1 0x16u
#define BIQUAD_FX_STATE_V1 0x17u
#define BIQUAD_FX_B_F32 0x10u         /* f32[3], then a1 a2 f32[2] at 0x1C */
#define BIQUAD_FX_A_F32 0x1Cu
#define BIQUAD_FX_CHANNELS_V2 0x24u
#define BIQUAD_FX_STATE_V2 0x25u
#define BIQUAD_KEEPS_STATE_REVISION 6u /* before: a parameter update clears the history */
#define Q14_MIN (-32768.0f)
#define Q14_MAX 32767.0f
/* Light limiter parameters. Coefficients are the game's one-pole ones;
 * levels are linear (1.0 = 16-bit full scale). */
#define LIMITER_INPUTS 0x00u
#define LIMITER_OUTPUTS 0x06u
#define LIMITER_CHANNELS 0x0Eu
#define LIMITER_ATTACK 0x24u
#define LIMITER_RELEASE 0x28u
#define LIMITER_THRESHOLD 0x2Cu
#define LIMITER_IN_GAIN 0x30u
#define LIMITER_OUT_GAIN 0x34u
#define LIMITER_LOOKAHEAD 0x38u
#define LIMITER_LOOKAHEAD_MAX 0x3Cu
#define LIMITER_STATE 0x40u
#define LIMITER_STATISTICS 0x41u
#define LIMITER_STATISTICS_RESET 0x42u
#define LIMITER_RESULT_MAX 0x10u      /* f32[6] in a 0x90-byte effect output */
#define LIMITER_RESULT_MIN_GAIN 0x28u /* f32[6] */
#define EFFECT_IN_SPECIFIC 0x20u        /* the type's parameters */
#define AUX_SEND_INFO 0x40u             /* in Aux parameters: u64 send ring info address */
#define AUX_RETURN_INFO 0x50u           /* u64 return ring info address */
#define AUX_INPUTS 0x00u                /* s8[24]: mix buffers (from the mix's first) sent */
#define AUX_OUTPUTS 0x18u               /* s8[24]: mix buffers the return replaces */
#define AUX_CHANNELS 0x30u              /* u32: how many of each */
#define AUX_RING_SAMPLES 0x38u          /* u32: each ring's capacity in s32 samples */
#define AUX_RING_OFFSET 0x80u           /* the ring follows both info halves */
#define AUX_SAMPLE_SCALE 32768.0f       /* ring samples are 16-bit scale */
#define EFFECT_IN_MIX 0x04u             /* u32: the mix the effect belongs to */
#define EFFECT_IN_ORDER 0x18u           /* s32: process order within that mix */
#define AUX_DSP_INFO_OFFSET 0x40u       /* a ring info: the CPU's half, then the DSP's */
#define AUX_DSP_INFO_RESET_BYTES 0x10u  /* read and write offsets, lost and total counts */
#define MIX_IN_BYTES 0x930u
/* REV7+ "dirty-only" mix updates: a header (u32 magic, s32 count, 0x18
 * reserved), then only the mixes that changed - each names its slot by
 * mix_id. Animal Crossing sends its mixes once, then empty headers. */
#define MIX_DIRTY_HEADER_BYTES 0x20u
#define SINK_IN_BYTES 0x140u
#define SINK_OUT_BYTES 0x20u
#define PERF_OUT_BYTES 0x10u
#define RENDER_INFO_OUT_BYTES 0x10u
#define WAVEBUF_BYTES 0x38u
#define WAVEBUF_SENT 0x1Au /* u8: the client sent this slot's buffer before (0: appended since) */
#define AUDREN_QUEUE_LOG 4u /* queue-end mismatches logged per voice */

#define H_REVISION 0x00u
#define H_BEHAVIOR 0x04u
#define H_MEMPOOLS 0x08u
#define H_VOICES 0x0Cu
#define H_CHANNELS 0x10u
#define H_EFFECTS 0x14u
#define H_MIXES 0x18u
#define H_SINKS 0x1Cu
#define H_PERF 0x20u
#define H_SPLITTERS 0x24u
#define H_RENDER_INFO 0x28u
#define H_TOTAL 0x3Cu

#define MEMPOOL_REQUEST_DETACH 2u
#define MEMPOOL_DETACHED 3u
#define MEMPOOL_REQUEST_ATTACH 4u
#define MEMPOOL_ATTACHED 5u

#define VOICE_STARTED 0u
#define VOICE_STOPPED 1u
#define VOICE_PAUSED 2u
#define VOICE_IN_FLUSH_COUNT 0x159u /* u8: queued buffers to drop from the head */
#define VOICE_IN_BIQUADS 0x24u      /* two filters: u8 enable, u8 pad, s16 b0 b1 b2, s16 a1 a2 */
#define VOICE_BIQUAD_BYTES 0x0Cu
#define BIQUAD_Q14_ONE 16384.0f

/* The splitter section (after effects, before mixes; §14): a 0x20-byte
 * header ("SNDH", info count, destination count), the infos ("SNDI": id,
 * sample rate, destination count, then that many destination ids), then
 * the destinations ("SNDD": id, 24 mix volumes, destination mix id, in
 * use), whose size grows with the revision. */
#define SPLITTER_HEADER_BYTES 0x20u
#define SPLITTER_MAGIC_HEADER 0x48444E53u /* "SNDH" */
#define SPLITTER_MAGIC_INFO 0x49444E53u   /* "SNDI" */
#define SPLITTER_MAGIC_DEST 0x44444E53u   /* "SNDD" */
#define SPLITTER_INFO_COUNT 0x0Cu
#define SPLITTER_INFO_IDS 0x10u
#define SPLITTER_INFO_FIXED_BYTES 0x1Cu   /* the stride before the ids' 4 bytes each */
#define SPLITTER_DEST_VOLUMES 0x08u
#define SPLITTER_DEST_MIX 0x68u
#define REVISION_SPLITTERS 2u
#define REVISION_SPLITTER_FIX 5u          /* before: an info's list is clamped to dests / infos */
#define REVISION_SPLITTER_BIQUADS 12u     /* destinations carry two Q14 biquads */
#define REVISION_SPLITTER_FLOAT_BIQUADS 15u
#define VOICE_IN_SPLITTER 0x5Cu     /* u32 splitter info id (UNUSED_MIX_ID: none) */

/* Diagnostics: what a game asks of the renderer, logged once each
 * (features_seen): effect types (bits 0-15 by type) and voice routing. */
#define FEATURE_EFFECT_TYPES 16u
#define FEATURE_VOICE_BIQUAD (1u << 16)
#define FEATURE_VOICE_SPLITTER (1u << 17)
#define FEATURE_VOICE_NO_MIX (1u << 18)
#define FEATURE_SPLITTER_UNROUTED (1u << 19)

#define PCM_INT8 1u
#define PCM_INT16 2u
#define PCM_INT32 4u
#define PCM_FLOAT 5u
#define PCM_ADPCM 6u

#define ADPCM_FRAME_BYTES 8u
#define ADPCM_FRAME_SAMPLES 14u

#define UNUSED_MIX_ID 0x7FFFFFFFu
#define FINAL_MIX_ID 0u
#define SINK_DEVICE 1u
#define SINK_CIRCULAR 2u

#define RENDERER_STATE_STARTED 0u
#define RENDERER_STATE_STOPPED 1u
#define REVISION_WITH_RENDER_INFO 8u /* "REV8" and later report elapsed frames */
#define REVISION_MAGIC_MASK 0x00FFFFFFu
#define REVISION_MAGIC 0x00564552u    /* 'R','E','V' */

#define DEVICE_NAME_BYTES 0x100u
#define WORK_BUFFER_ALIGN 0x1000u

static const char *const k_device_names[] = {"AudioTvOutput", "AudioStereoJackOutput", "AudioBuiltInSpeakerOutput"};
#define DEVICE_NAME_COUNT 3u

static Audren_State *state_of(Service_Object *self) { return (Audren_State *)self->interface->service_state; }

/* An IAudioRenderer object's session (its object state is the index). */
static Audren_Renderer *renderer_of(Service_Object *self) {
  return &state_of(self)->renderers[self->state < AUDREN_MAX_RENDERERS ? self->state : 0u];
}

static uint32_t rd32(const uint8_t *p) {
  uint32_t v;
  memcpy(&v, p, 4);
  return v;
}

static uint64_t rd64(const uint8_t *p) {
  uint64_t v;
  memcpy(&v, p, 8);
  return v;
}

static float rdf(const uint8_t *p) {
  float v;
  memcpy(&v, p, 4);
  return v;
}

static void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static uint32_t revision_number(uint32_t magic) {
  if ((magic & REVISION_MAGIC_MASK) != REVISION_MAGIC) return 0;
  const uint32_t c = magic >> 24; /* '0' + n: "REV:" is 10, "REV;" 11, ... */
  return c >= '0' ? c - '0' : 0u;
}

/* ------------------------------------------------------------------ */
/* Voices: sample sources.                                             */
/* ------------------------------------------------------------------ */

static void reset_voice_progress(Audren_Voice *v, uint32_t head) {
  v->ring = head & 3u;
  v->pending = 0;
  v->position = 0;
  v->buffer_started = false;
  v->consumed = 0;
  v->played = 0;
  v->frac = 0.0f;
  v->primed = false;
  v->cache_count = 0;
  v->hist1 = v->hist2 = 0;
  for (uint32_t c = 0; c < AUDREN_VOICE_CHANNELS; c++) v->cur[c] = v->next[c] = 0.0f;
}

static uint32_t bytes_per_sample(uint32_t format) {
  switch (format) {
  case PCM_INT8: return 1;
  case PCM_INT16: return 2;
  case PCM_INT32: case PCM_FLOAT: return 4;
  default: return 0;
  }
}

static void start_buffer(Audren_Voice *v, HLE_Context *c) {
  const Audren_WaveBuf *b = &v->wavebufs[v->ring];
  v->position = b->start > 0 ? b->start : 0;
  v->cache_count = 0;
  v->buffer_started = true;
  if (v->format == PCM_ADPCM) {
    /* Context {u16 predictor_scale, s16 hist0, s16 hist1} restores the
     * decoder when a stream is split across buffers. */
    if (b->context_address && b->context_size >= 6u) {
      uint8_t ctx[6];
      if (error_is_ok(vmm_read_block(c->vmm, b->context_address, ctx, sizeof(ctx)))) {
        int16_t h0, h1;
        memcpy(&h0, ctx + 2, 2);
        memcpy(&h1, ctx + 4, 2);
        v->hist1 = h0;
        v->hist2 = h1;
      }
    } else if (b->start == 0) {
      v->hist1 = v->hist2 = 0;
    }
  }
}

/* Finishes the current buffer; returns false when nothing is queued. */
static bool finish_buffer(Audren_Voice *v, HLE_Context *c) {
  const Audren_WaveBuf *b = &v->wavebufs[v->ring];
  if (b->looping) {
    start_buffer(v, c);
    return true;
  }
  v->consumed++;
  if (v->pending) v->pending--;
  v->ring = (v->ring + 1u) & 3u;
  v->buffer_started = false;
  return v->pending > 0;
}

/* Decodes ADPCM samples [first, first + count) of the current buffer
 * into the cache (sequentially from the decoder's position). */
static void fill_adpcm(Audren_Voice *v, HLE_Context *c, int64_t first) {
  const Audren_WaveBuf *b = &v->wavebufs[v->ring];
  const int64_t frame = first / ADPCM_FRAME_SAMPLES;
  uint8_t data[ADPCM_FRAME_BYTES * (AUDREN_CACHE_SAMPLES / ADPCM_FRAME_SAMPLES)];
  const uint64_t frames = sizeof(data) / ADPCM_FRAME_BYTES;
  uint64_t bytes = frames * ADPCM_FRAME_BYTES;
  const uint64_t at = (uint64_t)frame * ADPCM_FRAME_BYTES;
  if (at >= b->size) {
    v->cache_count = 0;
    return;
  }
  if (at + bytes > b->size) bytes = b->size - at;
  if (!error_is_ok(vmm_read_block(c->vmm, b->address + at, data, bytes))) {
    v->cache_count = 0;
    return;
  }
  v->cache_start = frame * ADPCM_FRAME_SAMPLES;
  v->cache_count = 0;
  for (uint64_t f = 0; f * ADPCM_FRAME_BYTES < bytes; f++) {
    const uint8_t header = data[f * ADPCM_FRAME_BYTES];
    const uint32_t scale = 1u << (header & 0xFu);
    const uint32_t index = (header >> 4) & 7u;
    const int32_t c1 = v->adpcm_coefs[index * 2u], c2 = v->adpcm_coefs[index * 2u + 1u];
    for (uint32_t s = 0; s < ADPCM_FRAME_SAMPLES; s++) {
      const uint8_t byte = data[f * ADPCM_FRAME_BYTES + 1u + s / 2u];
      int32_t nibble = (s & 1u) ? (byte & 0xF) : (byte >> 4);
      if (nibble >= 8) nibble -= 16;
      int64_t sample = (int64_t)nibble * scale * 2048 + 1024 + (int64_t)c1 * v->hist1 + (int64_t)c2 * v->hist2;
      sample >>= 11;
      if (sample > 32767) sample = 32767;
      if (sample < -32768) sample = -32768;
      v->hist2 = v->hist1;
      v->hist1 = (int32_t)sample;
      if (v->cache_count < (int64_t)AUDREN_CACHE_SAMPLES) v->cache[v->cache_count++] = (float)sample / 32768.0f;
    }
  }
}

static void fill_pcm(Audren_Voice *v, HLE_Context *c, int64_t first) {
  const Audren_WaveBuf *b = &v->wavebufs[v->ring];
  const uint32_t bps = bytes_per_sample(v->format);
  const uint32_t channels = v->channel_count ? v->channel_count : 1u;
  const uint32_t frame_bytes = bps * channels;
  const uint32_t max_frames = AUDREN_CACHE_SAMPLES / channels;
  uint64_t at = (uint64_t)first * frame_bytes;
  v->cache_count = 0;
  if (!bps || at >= b->size) return;
  uint64_t frames = (b->size - at) / frame_bytes;
  if (frames > max_frames) frames = max_frames;
  uint8_t data[AUDREN_CACHE_SAMPLES * 4u];
  if (!frames || !error_is_ok(vmm_read_block(c->vmm, b->address + at, data, frames * frame_bytes))) return;
  for (uint64_t i = 0; i < frames * channels; i++) {
    float s;
    switch (v->format) {
    case PCM_INT8: s = (float)(int8_t)data[i] / 128.0f; break;
    case PCM_INT16: {
      int16_t x;
      memcpy(&x, data + i * 2u, 2);
      s = (float)x / 32768.0f;
      break;
    }
    case PCM_INT32: {
      int32_t x;
      memcpy(&x, data + i * 4u, 4);
      s = (float)x / 2147483648.0f;
      break;
    }
    default: memcpy(&s, data + i * 4u, 4); break;
    }
    v->cache[i] = s;
  }
  v->cache_start = first;
  v->cache_count = (int64_t)frames; /* in frames */
}

/* The next source frame (all channels) of the voice's queue; silence
 * once it runs dry. */
static void pull_frame(Audren_Voice *v, HLE_Context *c, float out[AUDREN_VOICE_CHANNELS]) {
  for (uint32_t ch = 0; ch < AUDREN_VOICE_CHANNELS; ch++) out[ch] = 0.0f;
  for (uint32_t guard = 0; guard < AUDREN_WAVEBUFS * 2u; guard++) {
    if (!v->pending) return;
    if (!v->buffer_started) start_buffer(v, c);
    const Audren_WaveBuf *b = &v->wavebufs[v->ring];
    const bool adpcm = v->format == PCM_ADPCM;
    const uint32_t channels = adpcm ? 1u : (v->channel_count ? v->channel_count : 1u);
    int64_t end = b->end;
    if (end <= 0) {
      const uint32_t bps = bytes_per_sample(v->format);
      end = adpcm ? (int64_t)(b->size / ADPCM_FRAME_BYTES * ADPCM_FRAME_SAMPLES)
                  : (bps ? (int64_t)(b->size / (bps * channels)) : 0);
    }
    if (v->position >= end) {
      if (!finish_buffer(v, c)) return;
      continue;
    }
    if (v->position < v->cache_start || v->position >= v->cache_start + v->cache_count) {
      if (adpcm) fill_adpcm(v, c, v->position);
      else fill_pcm(v, c, v->position);
      if (v->cache_count == 0 || v->position < v->cache_start) {
        /* unreadable: drop the buffer */
        v->position = end;
        continue;
      }
    }
    const int64_t i = v->position - v->cache_start;
    for (uint32_t ch = 0; ch < channels && ch < AUDREN_VOICE_CHANNELS; ch++) out[ch] = v->cache[i * channels + ch];
    v->position++;
    v->played++;
    return;
  }
}

/* ------------------------------------------------------------------ */
/* Mixing.                                                             */
/* ------------------------------------------------------------------ */

static void note_features(Audren_Renderer *s, uint32_t seen);

static const Audren_Mix *find_mix(const Audren_Renderer *s, uint32_t mix_id) {
  for (uint32_t i = 0; i < s->mix_count; i++)
    if (s->mixes[i].used && s->mixes[i].mix_id == mix_id) return &s->mixes[i];
  return NULL;
}

/* A voice whose destination mix we do not have (a splitter's, or one
 * not sent yet) still plays, unheard: the DSP consumes its buffers either
 * way, and clients pace streams and scripted scenes on that. */
/* Where a voice's channel `ch` goes through its splitter: the in-use
 * destinations at list positions ch, ch + channels, ... and their mixes. */
typedef struct Splitter_Route {
  uint32_t count;
  Audren_SplitterDest *dests[AUDREN_SPLITTER_DESTS_PER_INFO];
  const Audren_Mix *mixes[AUDREN_SPLITTER_DESTS_PER_INFO];
} Splitter_Route;

static void splitter_route(Audren_Renderer *s, const Audren_Voice *v, uint32_t ch, uint32_t channels, Splitter_Route *r) {
  r->count = 0;
  if (v->splitter_id >= AUDREN_MAX_SPLITTERS) return;
  const Audren_Splitter *sp = &s->splitters[v->splitter_id];
  for (uint32_t k = ch; k < sp->dest_count && k < AUDREN_SPLITTER_DESTS_PER_INFO; k += channels) {
    if (sp->dests[k] >= AUDREN_MAX_SPLITTER_DESTS) continue;
    Audren_SplitterDest *d = &s->splitter_dests[sp->dests[k]];
    if (!d->in_use || d->mix_id == UNUSED_MIX_ID) continue;
    const Audren_Mix *m = find_mix(s, d->mix_id);
    if (!m) continue;
    d->used_this_frame = true;
    r->dests[r->count] = d;
    r->mixes[r->count] = m;
    r->count++;
  }
}

static float render_rate(const Audren_Renderer *s) {
  return s->sample_rate == AUDREN_LOW_SAMPLE_RATE ? (float)AUDREN_LOW_SAMPLE_RATE : (float)AUDREN_SAMPLE_RATE;
}

/* The samples of 5 ms at a renderer's rate, and how many of them it mixes. */
static uint32_t render_samples_of(uint32_t sample_rate) {
  return sample_rate == AUDREN_LOW_SAMPLE_RATE ? AUDREN_LOW_FRAME_SAMPLES : AUDREN_FRAME_SAMPLES;
}
static uint32_t render_samples(const Audren_Renderer *s) {
  const uint32_t most = render_samples_of(s->sample_rate);
  return s->sample_count < most ? s->sample_count : most;
}

/* A voice mixes into its own destination mix with its channels' mix
 * volumes; with none (UNUSED_MIX_ID), through its splitter; with neither,
 * nowhere - it still plays (buffers are consumed), unheard. */
static void render_voice(Audren_Renderer *s, HLE_Context *c, Audren_Voice *v) {
  const bool direct = v->dest_mix_id != UNUSED_MIX_ID;
  const Audren_Mix *dest = direct ? find_mix(s, v->dest_mix_id) : NULL;
  if (direct && !dest && v->state == VOICE_STARTED) note_features(s, FEATURE_VOICE_NO_MIX);
  const bool split = !direct && v->splitter_id != AUDREN_NO_SPLITTER && v->splitter_id != UNUSED_MIX_ID;
  const float ratio = (float)v->sample_rate * (v->pitch > 0.0f ? v->pitch : 1.0f) / render_rate(s);
  if (!v->primed) {
    pull_frame(v, c, v->cur);
    pull_frame(v, c, v->next);
    v->frac = 0.0f;
    v->primed = true;
  }
  const uint32_t channels = v->format == PCM_ADPCM ? 1u : (v->channel_count ? v->channel_count : 1u);
  if (!v->volume_primed) {
    v->previous_volume = v->volume;
    v->volume_primed = true;
  }
  static Splitter_Route routes[AUDREN_VOICE_CHANNELS];
  uint32_t routed = 0;
  for (uint32_t ch = 0; split && ch < channels && ch < AUDREN_VOICE_CHANNELS; ch++) {
    splitter_route(s, v, ch, channels, &routes[ch]);
    routed += routes[ch].count;
  }
  if (split && !routed) note_features(s, FEATURE_SPLITTER_UNROUTED);
  const uint32_t n = render_samples(s);
  const float frame_samples = (float)n;
  for (uint32_t i = 0; i < n; i++) {
    /* volumes ramp from last frame's across this one, as on the console */
    const float t = (float)i / frame_samples;
    const float volume = v->previous_volume + (v->volume - v->previous_volume) * t;
    for (uint32_t ch = 0; (dest || split) && ch < channels && ch < AUDREN_VOICE_CHANNELS; ch++) {
      float x = v->cur[ch] + (v->next[ch] - v->cur[ch]) * v->frac;
      for (uint32_t f = 0; f < AUDREN_VOICE_BIQUADS; f++) {
        if (!v->biquad_enabled[f]) continue;
        /* transposed direct form II; the game sends a1, a2 already
         * negated, so the feedback is added */
        float *z = v->biquad_z[f][ch];
        const float y = v->biquad_b[f][0] * x + z[0];
        z[0] = v->biquad_b[f][1] * x + v->biquad_a[f][0] * y + z[1];
        z[1] = v->biquad_b[f][2] * x + v->biquad_a[f][1] * y;
        x = y;
      }
      const float sample = x * volume;
      if (split) { /* each destination's volumes ramp too */
        const Splitter_Route *r = &routes[ch];
        for (uint32_t k = 0; k < r->count; k++) {
          const Audren_SplitterDest *d = r->dests[k];
          const Audren_Mix *m = r->mixes[k];
          for (uint32_t b = 0; b < m->buffer_count && b < AUDREN_MIX_VOLUMES; b++) {
            const float gain = d->previous[b] + (d->volume[b] - d->previous[b]) * t;
            const uint32_t target = m->buffer_offset + b;
            if (gain != 0.0f && target < AUDREN_MAX_MIX_BUFFERS) s->mix_buffers[target][i] += sample * gain;
          }
        }
        continue;
      }
      const uint32_t resource = v->channel_ids[ch];
      if (resource >= AUDREN_MAX_CHANNELS) continue;
      const float *mix = s->channel_mix[resource];
      const float *was = s->channel_mix_previous[resource];
      s->channel_used_this_frame[resource] = true;
      for (uint32_t b = 0; b < dest->buffer_count && b < AUDREN_MIX_VOLUMES; b++) {
        const uint32_t target = dest->buffer_offset + b;
        const float gain = was[b] + (mix[b] - was[b]) * t;
        if (gain != 0.0f && target < AUDREN_MAX_MIX_BUFFERS) s->mix_buffers[target][i] += sample * gain;
      }
    }
    v->frac += ratio;
    while (v->frac >= 1.0f) {
      v->frac -= 1.0f;
      memcpy(v->cur, v->next, sizeof(v->cur));
      pull_frame(v, c, v->next);
    }
  }
}

/* Copies `n` s32 samples between a ring of `cap` and a float buffer,
 * starting at `offset` and wrapping at the end. */
static void aux_ring_io(HLE_Context *c, uint64_t ring, uint32_t cap, uint32_t offset, float *buffer, uint32_t n, bool to_ring) {
  int32_t pcm[AUDREN_FRAME_SAMPLES];
  for (uint32_t done = 0; done < n;) {
    const uint32_t at = (offset + done) % cap;
    const uint32_t k = n - done < cap - at ? n - done : cap - at;
    if (to_ring) {
      for (uint32_t i = 0; i < k; i++) {
        const float x = buffer[done + i] * AUX_SAMPLE_SCALE;
        pcm[i] = x >= 2147483520.0f ? INT32_MAX : (x <= -2147483648.0f ? INT32_MIN : (int32_t)lrintf(x));
      }
      (void)vmm_write_block(c->vmm, ring + 4ull * at, pcm, 4u * k);
    } else {
      if (!error_is_ok(vmm_read_block(c->vmm, ring + 4ull * at, pcm, 4u * k))) memset(pcm, 0, 4u * k);
      for (uint32_t i = 0; i < k; i++) buffer[done + i] = (float)pcm[i] / AUX_SAMPLE_SCALE;
    }
    done += k;
  }
}

/* One Aux frame on a mix: every channel's samples to the send ring, one
 * block after another from the DSP's write offset; the outputs replaced
 * from the return ring at its read offset (whatever the game put there -
 * the DSP does not wait). Both offsets then advance by the frame. */
static void aux_frame(Audren_Renderer *s, HLE_Context *c, const Audren_Effect *fx, const Audren_Mix *mix, uint32_t n) {
  const uint32_t cap = fx->ring_samples;
  const bool usable = cap && n <= cap && fx->send_info && fx->return_info && fx->channels;
  uint8_t send[AUX_DSP_INFO_RESET_BYTES], ret[AUX_DSP_INFO_RESET_BYTES];
  if (usable && (!error_is_ok(vmm_read_block(c->vmm, fx->send_info + AUX_DSP_INFO_OFFSET, send, sizeof(send))) ||
                 !error_is_ok(vmm_read_block(c->vmm, fx->return_info + AUX_DSP_INFO_OFFSET, ret, sizeof(ret)))))
    return;
  const uint32_t write_at = usable ? rd32(send + 4u) : 0u, read_at = usable ? rd32(ret) : 0u;
  for (uint32_t ch = 0; ch < fx->channels; ch++) {
    const uint32_t from = mix->buffer_offset + (uint32_t)(uint8_t)fx->inputs[ch];
    const uint32_t to = mix->buffer_offset + (uint32_t)(uint8_t)fx->outputs[ch];
    if (from >= AUDREN_MAX_MIX_BUFFERS || to >= AUDREN_MAX_MIX_BUFFERS) continue;
    if (!usable) {
      memset(s->mix_buffers[to], 0, sizeof(s->mix_buffers[to]));
      continue;
    }
    if (write_at + ch * n <= cap) aux_ring_io(c, fx->send_info + AUX_RING_OFFSET, cap, write_at + ch * n, s->mix_buffers[from], n, true);
    if (read_at + ch * n <= cap) aux_ring_io(c, fx->return_info + AUX_RING_OFFSET, cap, read_at + ch * n, s->mix_buffers[to], n, false);
    else memset(s->mix_buffers[to], 0, sizeof(s->mix_buffers[to]));
  }
  if (!usable) return;
  wr32(send + 4u, (uint32_t)(((uint64_t)write_at + (uint64_t)fx->channels * n) % cap));
  wr32(ret, (uint32_t)(((uint64_t)read_at + (uint64_t)fx->channels * n) % cap));
  (void)vmm_write_block(c->vmm, fx->send_info + AUX_DSP_INFO_OFFSET, send, sizeof(send));
  (void)vmm_write_block(c->vmm, fx->return_info + AUX_DSP_INFO_OFFSET, ret, sizeof(ret));
}

/* A delay's parameters from its effect entry. Its line length is kept
 * from when it was set up: a new delay time applies once the game
 * re-creates the effect, as on the console. */
static void parse_delay(Audren_Effect *fx, const uint8_t *entry, const uint8_t *q, uint32_t revision) {
  uint32_t channels = (uint32_t)q[DELAY_CHANNELS] | ((uint32_t)q[DELAY_CHANNELS + 1u] << 8);
  if (channels != 1u && channels != 2u && channels != 4u && channels != 6u) channels = 0;
  fx->channels = channels;
  memset(fx->inputs, 0, sizeof(fx->inputs));
  memset(fx->outputs, 0, sizeof(fx->outputs));
  memcpy(fx->inputs, q + DELAY_INPUTS, AUDREN_DELAY_CHANNELS);
  memcpy(fx->outputs, q + DELAY_OUTPUTS, AUDREN_DELAY_CHANNELS);
  if (channels == 6u && revision < DELAY_CHANNEL_MAPPING_REVISION) {
    /* game order FL FR BL BR C LFE -> FL FR C LFE BL BR */
    for (uint32_t k = 2; k < 4; k++) {
      int8_t t = fx->inputs[k];
      fx->inputs[k] = fx->inputs[k + 2u];
      fx->inputs[k + 2u] = t;
      t = fx->outputs[k];
      fx->outputs[k] = fx->outputs[k + 2u];
      fx->outputs[k + 2u] = t;
    }
  }
  fx->delay_time_ms = rd32(q + DELAY_TIME);
  fx->delay_rate = (float)(int32_t)rd32(q + DELAY_RATE) / DELAY_Q14;
  fx->delay_in_gain = (float)(int32_t)rd32(q + DELAY_IN_GAIN) / DELAY_Q14;
  fx->delay_feedback = (float)(int32_t)rd32(q + DELAY_FEEDBACK) / DELAY_Q14;
  fx->delay_wet = (float)(int32_t)rd32(q + DELAY_WET) / DELAY_Q14;
  fx->delay_dry = (float)(int32_t)rd32(q + DELAY_DRY) / DELAY_Q14;
  fx->delay_spread = (float)(int32_t)rd32(q + DELAY_SPREAD) / DELAY_Q14;
  fx->delay_lowpass_amount = (float)(int32_t)rd32(q + DELAY_LOWPASS) / DELAY_Q14;
  const uint64_t workbuffer = rd64(entry + EFFECT_IN_WORKBUFFER);
  if (entry[EFFECT_IN_NEW] || workbuffer != fx->workbuffer) fx->needs_init = true;
  fx->workbuffer = workbuffer;
  fx->workbuffer_size = rd64(entry + EFFECT_IN_WORKBUFFER_SIZE);
}

/* Sizes and clears a delay's lines in its work buffer. */
static bool delay_init(HLE_Context *c, Audren_Effect *fx) {
  uint64_t length = (uint64_t)((float)fx->delay_time_ms * fx->delay_rate / DELAY_MS_PER_S);
  if (length == 0) length = 1;
  const uint64_t fits = fx->workbuffer_size / (sizeof(float) * fx->channels);
  if (length > fits) length = fits;
  if (!fx->workbuffer || length == 0) return false;
  static const uint8_t zero[DELAY_ZERO_CHUNK];
  for (uint64_t done = 0, total = length * sizeof(float) * fx->channels; done < total;) {
    const uint64_t k = total - done < sizeof(zero) ? total - done : sizeof(zero);
    if (!error_is_ok(vmm_write_block(c->vmm, fx->workbuffer + done, zero, (size_t)k))) return false;
    done += k;
  }
  fx->line_length = (uint32_t)length;
  fx->line_pos = 0;
  memset(fx->delay_lowpass, 0, sizeof(fx->delay_lowpass));
  fx->needs_init = false;
  return true;
}

/* One delay frame. Per channel c and sample, with D the line's output
 * (the line input `length` samples ago):
 *   line_c <- lowpass(in_gain * x_c + sum_j M[j][c] * D_j)
 *   y_c     = dry * x_c + wet * D_c
 * M feeds each channel back into itself (feedback * (1 - spread)) and
 * into its neighbours (feedback * spread, halved with 4 or 6 channels);
 * LFE (6 channels, slot 3) feeds only itself, at the plain feedback.
 * The lines are worked in chunks no longer than the delay, so a chunk's
 * reads never see its own writes. */
static void delay_frame(Audren_Renderer *s, HLE_Context *c, Audren_Effect *fx, const Audren_Mix *mix, uint32_t n) {
  const uint32_t C = fx->channels;
  float *y[AUDREN_DELAY_CHANNELS];
  float x[AUDREN_DELAY_CHANNELS][AUDREN_FRAME_SAMPLES];
  for (uint32_t ch = 0; ch < C; ch++) {
    const uint32_t from = mix->buffer_offset + (uint32_t)(uint8_t)fx->inputs[ch];
    const uint32_t to = mix->buffer_offset + (uint32_t)(uint8_t)fx->outputs[ch];
    if (from >= AUDREN_MAX_MIX_BUFFERS || to >= AUDREN_MAX_MIX_BUFFERS) return;
    memcpy(x[ch], s->mix_buffers[from], sizeof(float) * n);
    y[ch] = s->mix_buffers[to];
  }
  const float fb = fx->delay_feedback * DELAY_FEEDBACK_SCALE;
  const float self = fb * (1.0f - fx->delay_spread);
  const float cross = fb * (C >= 4u ? fx->delay_spread * 0.5f : fx->delay_spread);
  /* m[j][k]: how much of line j's output feeds line k */
  float m[AUDREN_DELAY_CHANNELS][AUDREN_DELAY_CHANNELS];
  memset(m, 0, sizeof(m));
  if (C == 1u) {
    m[0][0] = fb;
  } else {
    for (uint32_t k = 0; k < C; k++) m[k][k] = self;
    static const uint8_t pairs2[][2] = {{0, 1}};
    static const uint8_t pairs4[][2] = {{0, 1}, {0, 2}, {1, 3}, {2, 3}};
    static const uint8_t pairs6[][2] = {{0, 2}, {0, 4}, {1, 2}, {1, 5}, {4, 5}};
    const uint8_t(*pairs)[2] = C == 2u ? pairs2 : (C == 4u ? pairs4 : pairs6);
    const uint32_t count = C == 2u ? 1u : (C == 4u ? 4u : 5u);
    for (uint32_t i = 0; i < count; i++) m[pairs[i][0]][pairs[i][1]] = m[pairs[i][1]][pairs[i][0]] = cross;
    if (C == 6u) m[DELAY_LFE][DELAY_LFE] = fx->delay_feedback;
  }
  const float lp_fb = fx->delay_lowpass_amount * DELAY_LOWPASS_SCALE, lp_in = 1.0f - lp_fb;
  const uint32_t len = fx->line_length;
  float line[AUDREN_DELAY_CHANNELS][AUDREN_FRAME_SAMPLES], next[AUDREN_DELAY_CHANNELS][AUDREN_FRAME_SAMPLES];
  for (uint32_t done = 0; done < n;) {
    uint32_t k = n - done;
    if (k > len) k = len;
    if (k > len - fx->line_pos) k = len - fx->line_pos;
    for (uint32_t ch = 0; ch < C; ch++) {
      const uint64_t at = fx->workbuffer + 4ull * ((uint64_t)ch * len + fx->line_pos);
      if (!error_is_ok(vmm_read_block(c->vmm, at, line[ch], 4u * k))) memset(line[ch], 0, 4u * k);
    }
    for (uint32_t ch = 0; ch < C; ch++) {
      const float *restrict in = &x[ch][done];
      float *restrict to = next[ch], *restrict out = &y[ch][done];
      for (uint32_t i = 0; i < k; i++) to[i] = fx->delay_in_gain * in[i];
      for (uint32_t j = 0; j < C; j++) {
        const float *restrict from = line[j];
        const float gain = m[j][ch];
        for (uint32_t i = 0; i < k; i++) to[i] += from[i] * gain;
      }
      float low = fx->delay_lowpass[ch];
      for (uint32_t i = 0; i < k; i++) to[i] = low = to[i] * lp_in + low * lp_fb;
      fx->delay_lowpass[ch] = low;
      const float *restrict delayed = line[ch];
      for (uint32_t i = 0; i < k; i++) out[i] = fx->delay_dry * in[i] + fx->delay_wet * delayed[i];
    }
    for (uint32_t ch = 0; ch < C; ch++)
      (void)vmm_write_block(c->vmm, fx->workbuffer + 4ull * ((uint64_t)ch * len + fx->line_pos), next[ch], 4u * k);
    fx->line_pos = (fx->line_pos + k) % len;
    done += k;
  }
}

/* One biquad sample, transposed direct form II, with the feedback
 * coefficients as the game gives them (already negated, so added). */
static inline float biquad_step(const float b[3], const float a[2], float z[2], float x) {
  const float y = b[0] * x + z[0];
  z[0] = b[1] * x + a[0] * y + z[1];
  z[1] = b[2] * x + a[1] * y;
  return y;
}

/* Q14 as the console holds a float coefficient: scaled, clamped, cut. */
static float q14_of(float f) {
  float q = f * BIQUAD_Q14_ONE;
  q = q < Q14_MIN ? Q14_MIN : (q > Q14_MAX ? Q14_MAX : q);
  return truncf(q) / BIQUAD_Q14_ONE;
}

static void parse_biquad_effect(Audren_Effect *fx, const uint8_t *q, uint32_t revision) {
  const bool v2 = revision >= REVISION_EFFECT_OUT_V2;
  const int8_t channels = (int8_t)q[v2 ? BIQUAD_FX_CHANNELS_V2 : BIQUAD_FX_CHANNELS_V1];
  const uint8_t state = q[v2 ? BIQUAD_FX_STATE_V2 : BIQUAD_FX_STATE_V1];
  fx->channels = channels > 0 ? (uint32_t)channels : 0u;
  if (fx->channels > AUDREN_DELAY_CHANNELS) fx->channels = AUDREN_DELAY_CHANNELS;
  fx->biquad_active = fx->channels && state <= PARAM_STATE_UPDATED;
  memset(fx->inputs, 0, sizeof(fx->inputs));
  memset(fx->outputs, 0, sizeof(fx->outputs));
  memcpy(fx->inputs, q + BIQUAD_FX_INPUTS, AUDREN_DELAY_CHANNELS);
  memcpy(fx->outputs, q + BIQUAD_FX_OUTPUTS, AUDREN_DELAY_CHANNELS);
  for (uint32_t k = 0; k < 3u; k++) {
    float f;
    if (v2) {
      memcpy(&f, q + BIQUAD_FX_B_F32 + 4u * k, 4);
      fx->biquad_b[k] = q14_of(f);
    } else {
      fx->biquad_b[k] = (float)(int16_t)(q[BIQUAD_FX_B_Q14 + 2u * k] | (q[BIQUAD_FX_B_Q14 + 1u + 2u * k] << 8)) / BIQUAD_Q14_ONE;
    }
  }
  for (uint32_t k = 0; k < 2u; k++) {
    float f;
    if (v2) {
      memcpy(&f, q + BIQUAD_FX_A_F32 + 4u * k, 4);
      fx->biquad_a[k] = q14_of(f);
    } else {
      fx->biquad_a[k] = (float)(int16_t)(q[BIQUAD_FX_A_Q14 + 2u * k] | (q[BIQUAD_FX_A_Q14 + 1u + 2u * k] << 8)) / BIQUAD_Q14_ONE;
    }
  }
  if (state == PARAM_STATE_INITIALIZED || (state == PARAM_STATE_UPDATED - 1u && revision < BIQUAD_KEEPS_STATE_REVISION))
    memset(fx->biquad_z, 0, sizeof(fx->biquad_z));
}

static void biquad_effect_frame(Audren_Renderer *s, Audren_Effect *fx, const Audren_Mix *mix, uint32_t n) {
  for (uint32_t ch = 0; ch < fx->channels; ch++) {
    const uint32_t from = mix->buffer_offset + (uint32_t)(uint8_t)fx->inputs[ch];
    const uint32_t to = mix->buffer_offset + (uint32_t)(uint8_t)fx->outputs[ch];
    if (from >= AUDREN_MAX_MIX_BUFFERS || to >= AUDREN_MAX_MIX_BUFFERS) continue;
    for (uint32_t i = 0; i < n; i++)
      s->mix_buffers[to][i] = biquad_step(fx->biquad_b, fx->biquad_a, fx->biquad_z[ch], s->mix_buffers[from][i]);
  }
}

static void parse_limiter(Audren_Effect *fx, const uint8_t *entry, const uint8_t *q) {
  uint32_t channels = (uint32_t)q[LIMITER_CHANNELS] | ((uint32_t)q[LIMITER_CHANNELS + 1u] << 8);
  if (channels != 1u && channels != 2u && channels != 4u && channels != 6u) channels = 0;
  fx->channels = channels;
  memset(fx->inputs, 0, sizeof(fx->inputs));
  memset(fx->outputs, 0, sizeof(fx->outputs));
  memcpy(fx->inputs, q + LIMITER_INPUTS, AUDREN_DELAY_CHANNELS);
  memcpy(fx->outputs, q + LIMITER_OUTPUTS, AUDREN_DELAY_CHANNELS);
  memcpy(&fx->limiter_attack, q + LIMITER_ATTACK, 4);
  memcpy(&fx->limiter_release, q + LIMITER_RELEASE, 4);
  memcpy(&fx->limiter_threshold, q + LIMITER_THRESHOLD, 4);
  memcpy(&fx->limiter_in_gain, q + LIMITER_IN_GAIN, 4);
  memcpy(&fx->limiter_out_gain, q + LIMITER_OUT_GAIN, 4);
  const int32_t lookahead = (int32_t)rd32(q + LIMITER_LOOKAHEAD);
  const int32_t lookahead_max = (int32_t)rd32(q + LIMITER_LOOKAHEAD_MAX);
  fx->limiter_statistics = q[LIMITER_STATISTICS] != 0;
  fx->limiter_statistics_reset = q[LIMITER_STATISTICS_RESET] != 0;
  const uint64_t workbuffer = rd64(entry + EFFECT_IN_WORKBUFFER);
  if (entry[EFFECT_IN_NEW] || workbuffer != fx->workbuffer || q[LIMITER_STATE] == PARAM_STATE_INITIALIZED) {
    if (entry[EFFECT_IN_NEW] || workbuffer != fx->workbuffer) fx->needs_init = true;
    if (entry[EFFECT_IN_NEW])
      for (uint32_t ch = 0; ch < AUDREN_DELAY_CHANNELS; ch++) {
        fx->limiter_max_sample[ch] = 0.0f;
        fx->limiter_min_gain[ch] = 1.0f;
      }
  }
  if (fx->needs_init) {
    fx->limiter_lookahead = lookahead > 0 ? (uint32_t)lookahead : 0u;
    fx->limiter_lookahead_max = lookahead_max > 0 ? (uint32_t)lookahead_max : 0u;
  }
  fx->workbuffer = workbuffer;
  fx->workbuffer_size = rd64(entry + EFFECT_IN_WORKBUFFER_SIZE);
}

/* Clears a limiter's lookahead lines and its envelope and gain. */
static bool limiter_init(HLE_Context *c, Audren_Effect *fx) {
  uint64_t length = fx->limiter_lookahead;
  const uint64_t fits = fx->workbuffer_size / (sizeof(float) * fx->channels);
  if (length > fits) length = fits;
  static const uint8_t zero[DELAY_ZERO_CHUNK];
  for (uint64_t done = 0, total = length * sizeof(float) * fx->channels; fx->workbuffer && done < total;) {
    const uint64_t k = total - done < sizeof(zero) ? total - done : sizeof(zero);
    if (!error_is_ok(vmm_write_block(c->vmm, fx->workbuffer + done, zero, (size_t)k))) return false;
    done += k;
  }
  fx->line_length = fx->workbuffer ? (uint32_t)length : 0u;
  fx->line_pos = 0;
  for (uint32_t ch = 0; ch < AUDREN_DELAY_CHANNELS; ch++) {
    fx->limiter_average[ch] = 0.0f;
    fx->limiter_gain[ch] = 1.0f;
  }
  fx->needs_init = false;
  return true;
}

/* One limiter frame. Per channel, s = input x in-gain:
 *   envelope  avg  += (|s| - avg) x (attack if |s| > avg else release)
 *   target    g_t   = threshold / avg above the threshold, else 1
 *   gain      g    += (g_t - g) x (attack if g_t < g else release)
 *   output    y     = s delayed by the lookahead x g x out-gain
 * (the gain of now on the sample of `lookahead` ago: it is turned down
 * before a peak arrives). The console works this in Q15 with an
 * approximate reciprocal; this is the float of it. */
static void limiter_frame(Audren_Renderer *s, HLE_Context *c, Audren_Effect *fx, const Audren_Mix *mix, uint32_t n) {
  const uint32_t C = fx->channels, len = fx->line_length;
  if (fx->limiter_statistics_reset && fx->limiter_statistics)
    for (uint32_t ch = 0; ch < C; ch++) {
      fx->limiter_max_sample[ch] = 0.0f;
      fx->limiter_min_gain[ch] = 1.0f;
    }
  fx->limiter_statistics_reset = false;
  for (uint32_t ch = 0; ch < C; ch++) {
    const uint32_t from = mix->buffer_offset + (uint32_t)(uint8_t)fx->inputs[ch];
    const uint32_t to = mix->buffer_offset + (uint32_t)(uint8_t)fx->outputs[ch];
    if (from >= AUDREN_MAX_MIX_BUFFERS || to >= AUDREN_MAX_MIX_BUFFERS) continue;
    const float *x = s->mix_buffers[from];
    float *y = s->mix_buffers[to];
    float avg = fx->limiter_average[ch], gain = fx->limiter_gain[ch];
    float peak = fx->limiter_max_sample[ch], least = fx->limiter_min_gain[ch];
    float line[AUDREN_FRAME_SAMPLES];
    uint32_t pos = fx->line_pos;
    for (uint32_t done = 0; done < n;) {
      uint32_t k = n - done;
      if (len) {
        if (k > len) k = len;
        if (k > len - pos) k = len - pos;
        const uint64_t at = fx->workbuffer + 4ull * ((uint64_t)ch * len + pos);
        if (!error_is_ok(vmm_read_block(c->vmm, at, line, 4u * k))) memset(line, 0, 4u * k);
      }
      for (uint32_t i = 0; i < k; i++) {
        const float sample = x[done + i] * fx->limiter_in_gain;
        const float level = fabsf(sample);
        avg += (level - avg) * (level > avg ? fx->limiter_attack : fx->limiter_release);
        const float target = avg > fx->limiter_threshold ? fx->limiter_threshold / avg : 1.0f;
        gain += (target - gain) * (target < gain ? fx->limiter_attack : fx->limiter_release);
        float delayed = sample;
        if (len) {
          delayed = line[i];
          line[i] = sample;
        }
        y[done + i] = delayed * gain * fx->limiter_out_gain;
        if (level > peak) peak = level;
        if (gain < least) least = gain;
      }
      if (len) {
        (void)vmm_write_block(c->vmm, fx->workbuffer + 4ull * ((uint64_t)ch * len + pos), line, 4u * k);
        pos = (pos + k) % len;
      }
      done += k;
    }
    fx->limiter_average[ch] = avg;
    fx->limiter_gain[ch] = gain;
    if (fx->limiter_statistics) {
      fx->limiter_max_sample[ch] = peak;
      fx->limiter_min_gain[ch] = least;
    }
  }
  if (len) fx->line_pos = (fx->line_pos + n) % len;
}

/* I3DL2 tables: network line lengths at density 0 and 100, the two
 * all-passes on each line, the early taps (fractions of the reverb delay,
 * gains, and the output channel of each for 1, 2, 4 and 6 channels), ms. */
static const float k_i3dl2_min_ms[4] = {5.0f, 6.0f, 13.0f, 14.0f};
static const float k_i3dl2_max_ms[4] = {45.7042007446f, 82.7817001343f, 149.938293457f, 271.575805664f};
static const float k_i3dl2_ap0_ms[4] = {17.0f, 13.0f, 9.0f, 7.0f};
static const float k_i3dl2_ap1_ms[4] = {19.0f, 11.0f, 10.0f, 6.0f};
static const uint32_t k_i3dl2_capacity[AUDREN_I3DL2_LINES] = {
    2194, 3974, 7198, 13036, 817, 625, 433, 337, 913, 529, 481, 289, 241, 19201};
static const float k_i3dl2_tap_time[AUDREN_I3DL2_TAPS] = {
    0.0171360000968f, 0.0591540001333f, 0.161733001471f, 0.390186011791f, 0.425262004137f,
    0.455410987139f,  0.689737021923f,  0.74590998888f,  0.833844006062f, 0.859502017498f,
    0.0f,             0.0750240013003f, 0.168788000941f, 0.299901008606f, 0.337442994118f,
    0.371903002262f,  0.599011003971f,  0.716741025448f, 0.817858994007f, 0.85166400671f};
static const float k_i3dl2_tap_gain[AUDREN_I3DL2_TAPS] = {
    0.67096f, 0.61027f, 1.0f,    0.3568f,  0.68361f, 0.65978f, 0.51939f, 0.24712f, 0.45945f, 0.45021f,
    0.64196f, 0.54879f, 0.92925f, 0.3827f, 0.72867f, 0.69794f, 0.5464f,  0.24563f, 0.45214f, 0.44042f};
static const uint8_t k_i3dl2_tap_route[4][AUDREN_I3DL2_TAPS] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1},
    {0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0, 3, 3, 3},
    {2, 0, 0, 1, 1, 1, 1, 4, 4, 4, 1, 1, 1, 0, 0, 0, 0, 5, 5, 5}};

/* 10^x, 1 for x >= 0 (no boost), 0 below the -5.3 floor. */
static float pow10_capped(float x) {
  if (x >= 0.0f) return 1.0f;
  if (x <= I3DL2_SILENT_DECADES) return 0.0f;
  return powf(10.0f, x);
}

static float rd_f32(const uint8_t *p) {
  float f;
  memcpy(&f, p, 4);
  return f;
}

static uint32_t samples_of_ms(float ms, float per_ms, uint32_t capacity) {
  const float n = roundf(ms * per_ms);
  if (!(n >= 1.0f)) return 1u;
  return n >= (float)capacity ? capacity : (uint32_t)n;
}

/* How far back a tap of `ms` reads: n samples of delay is the sample
 * written n + 1 ticks ago, as the taps are taken before the write. */
static uint32_t tap_back(float ms, float per_ms, uint32_t capacity) {
  float n = roundf(ms * per_ms);
  if (!(n >= 0.0f)) n = 0.0f;
  if (n > (float)(capacity - 1u)) n = (float)(capacity - 1u);
  return (uint32_t)n + 1u;
}

/* The reverbs work their frame in blocks no longer than any of their
 * network's delays, so a block's reads never need its own writes; each
 * line then moves as one or two straight copies. The early line is read
 * further back than a block or less: line_tap_add takes both. */

/* Where the sample written `back` ticks ago is (1..capacity). */
static inline uint32_t line_index(const Audren_DelayLine *l, uint32_t back) {
  const uint32_t at = l->pos + l->capacity - back;
  return at >= l->capacity ? at - l->capacity : at;
}

/* The line's next `m` outputs (m <= its delay). */
static void line_get(const Audren_Reverb *r, const Audren_DelayLine *l, float *restrict out, uint32_t m) {
  const uint32_t at = line_index(l, l->delay), first = m < l->capacity - at ? m : l->capacity - at;
  memcpy(out, &r->samples[l->offset + at], sizeof(float) * first);
  memcpy(out + first, &r->samples[l->offset], sizeof(float) * (m - first));
}

static void line_put(Audren_Reverb *r, Audren_DelayLine *l, const float *restrict in, uint32_t m) {
  const uint32_t first = m < l->capacity - l->pos ? m : l->capacity - l->pos;
  memcpy(&r->samples[l->offset + l->pos], in, sizeof(float) * first);
  memcpy(&r->samples[l->offset], in + first, sizeof(float) * (m - first));
  l->pos = m >= l->capacity - l->pos ? m - first : l->pos + m;
}

static inline void add_scaled(float *restrict out, const float *restrict in, float gain, uint32_t m) {
  for (uint32_t i = 0; i < m; i++) out[i] += in[i] * gain;
}

/* out[i] += gain x the sample written `back` ticks before tick i, for the
 * block of `m` ticks whose own inputs are `fresh` (not in the line yet). */
static void line_tap_add(const Audren_Reverb *r, const Audren_DelayLine *l, uint32_t back, const float *restrict fresh, float gain,
                         float *restrict out, uint32_t m) {
  const uint32_t old = back < m ? back : m, at = line_index(l, back);
  const uint32_t first = old < l->capacity - at ? old : l->capacity - at;
  add_scaled(out, &r->samples[l->offset + at], gain, first);
  add_scaled(out + first, &r->samples[l->offset], gain, old - first);
  add_scaled(out + old, fresh, gain, m - old);
}

/* An all-pass over a block, in place. */
static void line_allpass(Audren_Reverb *r, Audren_DelayLine *l, float g, float *restrict x, uint32_t m) {
  float w[AUDREN_FRAME_SAMPLES], v[AUDREN_FRAME_SAMPLES];
  line_get(r, l, w, m);
  for (uint32_t i = 0; i < m; i++) {
    v[i] = x[i] - g * w[i];
    x[i] = w[i] + g * v[i];
  }
  line_put(r, l, v, m);
}

/* The longest block: `n`, or the shortest delay of the first `lines` lines
 * (and of `center`, with 6 channels). */
static uint32_t reverb_block(const Audren_Reverb *r, uint32_t lines, const Audren_DelayLine *center, uint32_t n) {
  uint32_t m = center && center->delay < n ? center->delay : n;
  for (uint32_t l = 0; l < lines; l++)
    if (r->lines[l].delay < m) m = r->lines[l].delay;
  return m;
}

/* The late network's matrix: its four lines' outputs `p` and what the early
 * line feeds in, to the four inputs `a`. */
static void reverb_matrix(float p[4][AUDREN_FRAME_SAMPLES], const float *restrict u, float a[4][AUDREN_FRAME_SAMPLES], uint32_t m) {
  for (uint32_t i = 0; i < m; i++) {
    a[0][i] = p[1][i] + p[2][i] + u[i];
    a[1][i] = -p[0][i] - p[3][i] + u[i];
    a[2][i] = p[0][i] - p[3][i] + u[i];
    a[3][i] = p[1][i] - p[2][i] + u[i];
  }
}

/* The late network's outputs per channel, from its lines' inputs `a`; the
 * centre channel's go through a short line of their own. */
static void reverb_late(Audren_Reverb *r, Audren_DelayLine *center, float a[4][AUDREN_FRAME_SAMPLES], float *restrict mid,
                        const float *late[AUDREN_DELAY_CHANNELS], uint32_t m) {
  for (uint32_t l = 0; l < 4u; l++) late[l] = a[l];
  if (!center) return;
  float in[AUDREN_FRAME_SAMPLES];
  for (uint32_t i = 0; i < m; i++) in[i] = 0.5f * (a[2][i] - a[3][i]);
  line_get(r, center, mid, m);
  line_put(r, center, in, m);
  late[2] = mid;
  late[3] = a[3];
  late[4] = a[2];
  late[5] = a[3];
}

/* The mono sum of a block's channels. */
static void reverb_sum(float x[AUDREN_DELAY_CHANNELS][AUDREN_FRAME_SAMPLES], uint32_t channels, uint32_t at, float *restrict sum, uint32_t m) {
  memset(sum, 0, sizeof(float) * m);
  for (uint32_t ch = 0; ch < channels; ch++)
    for (uint32_t i = 0; i < m; i++) sum[i] += x[ch][at + i];
}

/* A block of output within the limit; false when a sample was not finite. */
static bool reverb_out(const float *restrict in, float *restrict out, uint32_t m) {
  uint32_t bad = 0;
  for (uint32_t i = 0; i < m; i++) {
    const float v = in[i];
    bad |= !(fabsf(v) <= FLT_MAX);
    out[i] = v > I3DL2_OUT_LIMIT ? I3DL2_OUT_LIMIT : (v < -I3DL2_OUT_LIMIT ? -I3DL2_OUT_LIMIT : v);
  }
  return !bad;
}

/* An I3DL2 or plain reverb's parameters (the same channel fields; the
 * state byte at `state`). */
static void parse_reverb(Audren_Effect *fx, const uint8_t *entry, const uint8_t *q, uint32_t revision, uint32_t state) {
  const uint32_t max = (uint32_t)q[I3DL2_CHANNELS_MAX] | ((uint32_t)q[I3DL2_CHANNELS_MAX + 1u] << 8);
  if (max != 1u && max != 2u && max != 4u && max != 6u) return; /* the console ignores the update */
  uint32_t channels = (uint32_t)q[I3DL2_CHANNELS] | ((uint32_t)q[I3DL2_CHANNELS + 1u] << 8);
  if (channels != 1u && channels != 2u && channels != 4u && channels != 6u) channels = max;
  fx->channels = channels;
  memset(fx->inputs, 0, sizeof(fx->inputs));
  memset(fx->outputs, 0, sizeof(fx->outputs));
  memcpy(fx->inputs, q + I3DL2_INPUTS, AUDREN_DELAY_CHANNELS);
  memcpy(fx->outputs, q + I3DL2_OUTPUTS, AUDREN_DELAY_CHANNELS);
  if (channels == 6u && revision < DELAY_CHANNEL_MAPPING_REVISION) {
    for (uint32_t k = 2; k < 4; k++) { /* FL FR BL BR C LFE -> FL FR C LFE BL BR */
      int8_t t = fx->inputs[k];
      fx->inputs[k] = fx->inputs[k + 2u];
      fx->inputs[k + 2u] = t;
      t = fx->outputs[k];
      fx->outputs[k] = fx->outputs[k + 2u];
      fx->outputs[k + 2u] = t;
    }
  }
  memcpy(fx->i3dl2_params, q, AUDREN_I3DL2_PARAMS);
  const uint64_t workbuffer = rd64(entry + EFFECT_IN_WORKBUFFER);
  if (entry[EFFECT_IN_NEW] || workbuffer != fx->workbuffer || q[state] == PARAM_STATE_INITIALIZED) fx->needs_init = true;
  fx->workbuffer = workbuffer;
}

/* Coefficients from the parameters (I3DL2 units in, linear out). The
 * console's angle quirks are kept: the input low-pass and the shelves
 * take their angles in degrees from 256 and 64 x f / fs. */
static void i3dl2_set(Audren_Reverb *r, const uint8_t *q) {
  float fs = (float)rd32(q + I3DL2_RATE);
  if (!(fs > 0.0f)) fs = (float)AUDREN_SAMPLE_RATE;
  const float per_ms = fs / 1000.0f;
  r->dry = rd_f32(q + I3DL2_DRY_GAIN);
  const float room = rd_f32(q + I3DL2_ROOM_GAIN);
  const float reflections = room + rd_f32(q + I3DL2_REFLECTION_GAIN);
  const float reverb = room + rd_f32(q + I3DL2_REVERB_GAIN);
  r->early_gain = pow10_capped((reflections < I3DL2_GAIN_CAP_MB ? reflections : I3DL2_GAIN_CAP_MB) / I3DL2_MB_PER_DECADE);
  r->late_gain = pow10_capped((reverb < I3DL2_GAIN_CAP_MB ? reverb : I3DL2_GAIN_CAP_MB) / I3DL2_MB_PER_DECADE);
  const float hf_reference = rd_f32(q + I3DL2_HF_REFERENCE);
  const float g = pow10_capped(rd_f32(q + I3DL2_ROOM_HF_GAIN) / I3DL2_MB_PER_DECADE);
  if (g >= 1.0f) {
    r->lowpass_feedback = 0.0f;
    r->lowpass_input = 1.0f;
  } else {
    const float theta = hf_reference * 256.0f / fs * DEGREES_TO_RADIANS;
    const float a = 1.0f - g, b = 2.0f - 2.0f * g * cosf(theta);
    const float disc = b * b - 4.0f * a * a;
    const float c = sqrtf(disc > 0.0f ? disc : 0.0f);
    float l1 = (b - c) / (2.0f * a);
    if (!(l1 <= I3DL2_LOWPASS_MAX)) l1 = I3DL2_LOWPASS_MAX;
    r->lowpass_feedback = l1;
    r->lowpass_input = 1.0f - l1;
  }
  const float reflection_delay = rd_f32(q + I3DL2_REFLECTION_DELAY);
  const float reverb_delay = rd_f32(q + I3DL2_REVERB_DELAY);
  const uint32_t early_cap = r->lines[I3DL2_LINE_EARLY].capacity;
  r->early_to_late = tap_back((reflection_delay + reverb_delay) * 1000.0f, per_ms, early_cap);
  r->allpass_gain = rd_f32(q + I3DL2_DIFFUSION) * I3DL2_DIFFUSION_SCALE;
  const float density = rd_f32(q + I3DL2_DENSITY) / 100.0f;
  float decay = rd_f32(q + I3DL2_DECAY_TIME);
  if (!(decay > 0.0f)) decay = 0.1f;
  float ratio = rd_f32(q + I3DL2_HF_DECAY_RATIO);
  if (!(ratio > 0.0f)) ratio = 1.0f;
  const float phi = hf_reference * 64.0f / fs * DEGREES_TO_RADIANS;
  const float cot = cosf(phi) / sinf(phi);
  for (uint32_t i = 0; i < 4u; i++) {
    Audren_DelayLine *line = &r->lines[i];
    line->delay = samples_of_ms(k_i3dl2_min_ms[i] + density * (k_i3dl2_max_ms[i] - k_i3dl2_min_ms[i]), per_ms, line->capacity);
    const float a = I3DL2_DECAY_DB * (float)(line->delay + r->lines[I3DL2_LINE_AP0 + i].delay + r->lines[I3DL2_LINE_AP1 + i].delay) /
                    (decay * fs);
    const float b = a / ratio;
    const float d = pow10_capped((b - a) / 40.0f);
    const float gain = pow10_capped((b + a) / 40.0f) * I3DL2_SHELF_GAIN;
    const float den = cot + d;
    if (!(den != 0.0f) || !isfinite(cot)) {
      r->c0[i] = gain;
      r->c1[i] = r->c2[i] = 0.0f;
      continue;
    }
    r->c0[i] = (cot * d + 1.0f) * gain / den;
    r->c1[i] = (1.0f - cot * d) * gain / den;
    r->c2[i] = (cot - d) / den;
  }
  const float tap_ms = (reverb_delay * I3DL2_TAP_SCALE + I3DL2_TAP_OFFSET_S) * 1000.0f;
  for (uint32_t j = 0; j < AUDREN_I3DL2_TAPS; j++)
    r->taps[j] = tap_back(reflection_delay * 1000.0f + tap_ms * k_i3dl2_tap_time[j], per_ms, early_cap);
}

static void i3dl2_init(Audren_Reverb *r, const uint8_t *q) {
  float fs = (float)rd32(q + I3DL2_RATE);
  if (!(fs > 0.0f)) fs = (float)AUDREN_SAMPLE_RATE;
  const float per_ms = fs / 1000.0f;
  uint32_t offset = 0;
  for (uint32_t i = 0; i < AUDREN_I3DL2_LINES; i++) {
    r->lines[i] = (Audren_DelayLine){offset, k_i3dl2_capacity[i], 0u, k_i3dl2_capacity[i]};
    offset += k_i3dl2_capacity[i];
  }
  for (uint32_t i = 0; i < 4u; i++) {
    r->lines[I3DL2_LINE_AP0 + i].delay = samples_of_ms(k_i3dl2_ap0_ms[i], per_ms, r->lines[I3DL2_LINE_AP0 + i].capacity);
    r->lines[I3DL2_LINE_AP1 + i].delay = samples_of_ms(k_i3dl2_ap1_ms[i], per_ms, r->lines[I3DL2_LINE_AP1 + i].capacity);
  }
  r->lines[I3DL2_LINE_CENTER].delay = samples_of_ms(I3DL2_CENTER_MS, per_ms, r->lines[I3DL2_LINE_CENTER].capacity);
  memset(r->samples, 0, sizeof(r->samples));
  r->lowpass = 0.0f;
  memset(r->shelf, 0, sizeof(r->shelf));
  i3dl2_set(r, q);
}

/* One I3DL2 frame. For each sample: the early line's 20 taps (before this
 * sample goes in) make the reflections; the mono sum, low-passed, goes
 * into the early line; a tap further back feeds the late network - four
 * lines, each through a high-frequency shelf, a mixing matrix, and two
 * all-passes back into itself. Out: reflections + late + dry. */
static void i3dl2_frame(Audren_Renderer *s, Audren_Reverb *r, const Audren_Effect *fx, const Audren_Mix *mix, uint32_t n) {
  const uint32_t C = fx->channels;
  const uint32_t layout = C == 1u ? 0u : (C == 2u ? 1u : (C == 4u ? 2u : 3u));
  float x[AUDREN_DELAY_CHANNELS][AUDREN_FRAME_SAMPLES];
  float *y[AUDREN_DELAY_CHANNELS];
  for (uint32_t ch = 0; ch < C; ch++) {
    const uint32_t from = mix->buffer_offset + (uint32_t)(uint8_t)fx->inputs[ch];
    const uint32_t to = mix->buffer_offset + (uint32_t)(uint8_t)fx->outputs[ch];
    if (from >= AUDREN_MAX_MIX_BUFFERS || to >= AUDREN_MAX_MIX_BUFFERS) return;
    memcpy(x[ch], s->mix_buffers[from], sizeof(float) * n);
    y[ch] = s->mix_buffers[to];
  }
  Audren_DelayLine *early = &r->lines[I3DL2_LINE_EARLY];
  Audren_DelayLine *center = C == 6u ? &r->lines[I3DL2_LINE_CENTER] : NULL;
  const float g0 = r->allpass_gain, g1 = r->allpass_gain * I3DL2_ALLPASS1_SCALE;
  bool finite = true;
  const uint32_t block = reverb_block(r, I3DL2_LINE_CENTER, center, n);
  for (uint32_t at = 0, m; at < n; at += m) {
    m = block < n - at ? block : n - at;
    float in[AUDREN_FRAME_SAMPLES], u[AUDREN_FRAME_SAMPLES] = {0}, e[AUDREN_DELAY_CHANNELS][AUDREN_FRAME_SAMPLES] = {{0}};
    reverb_sum(x, C, at, in, m);
    for (uint32_t i = 0; i < m; i++) in[i] = r->lowpass = in[i] * r->lowpass_input + r->lowpass * r->lowpass_feedback;
    line_tap_add(r, early, r->early_to_late, in, r->late_gain, u, m);
    for (uint32_t j = 0; j < AUDREN_I3DL2_TAPS; j++) {
      line_tap_add(r, early, r->taps[j], in, k_i3dl2_tap_gain[j], e[k_i3dl2_tap_route[layout][j]], m);
      if (C == 6u) line_tap_add(r, early, r->taps[j], in, k_i3dl2_tap_gain[j], e[DELAY_LFE], m);
    }
    line_put(r, early, in, m);
    float p[4][AUDREN_FRAME_SAMPLES], a[4][AUDREN_FRAME_SAMPLES], mid[AUDREN_FRAME_SAMPLES];
    for (uint32_t l = 0; l < 4u; l++) line_get(r, &r->lines[l], p[l], m);
    for (uint32_t i = 0; i < m; i++) {
      for (uint32_t l = 0; l < 4u; l++) {
        const float rd = p[l][i];
        p[l][i] = rd * r->c0[l] + r->shelf[l];
        r->shelf[l] = p[l][i] * r->c2[l] + rd * r->c1[l];
      }
    }
    reverb_matrix(p, u, a, m);
    for (uint32_t l = 0; l < 4u; l++) {
      line_allpass(r, &r->lines[I3DL2_LINE_AP0 + l], g0, a[l], m);
      line_allpass(r, &r->lines[I3DL2_LINE_AP1 + l], g1, a[l], m);
      line_put(r, &r->lines[l], a[l], m);
    }
    const float *late[AUDREN_DELAY_CHANNELS];
    reverb_late(r, center, a, mid, late, m);
    for (uint32_t ch = 0; ch < C; ch++) {
      float out[AUDREN_FRAME_SAMPLES];
      for (uint32_t i = 0; i < m; i++) out[i] = e[ch][i] * r->early_gain + late[ch][i] + r->dry * x[ch][at + i];
      if (!reverb_out(out, y[ch] + at, m)) finite = false;
    }
  }
  if (!finite) {
    /* coefficients that blew up: start the state over, pass this frame dry */
    log_warn("[audren] i3dl2 reverb went non-finite; reset");
    memset(r->samples, 0, sizeof(r->samples));
    r->lowpass = 0.0f;
    memset(r->shelf, 0, sizeof(r->shelf));
    for (uint32_t ch = 0; ch < C; ch++)
      for (uint32_t i = 0; i < n; i++) y[ch][i] = x[ch][i];
  }
}

/* Plain reverb tables, ms: early tap times per early mode (then the late
 * network's input tap), their gains, the network and all-pass line lengths
 * per late mode and at most, and each tap's channel for 2, 4 and 6. */
static const float k_reverb_early_ms[REVERB_MODES][AUDREN_REVERB_TAPS + 1u] = {
    {0.0f, 3.5f, 2.799988f, 3.899963f, 2.699951f, 13.399963f, 7.899963f, 8.399963f, 9.899963f, 12.0f, 12.5f},
    {0.0f, 11.799988f, 5.5f, 11.199951f, 10.399963f, 38.099976f, 22.199951f, 29.599976f, 21.199951f, 24.799988f, 40.0f},
    {0.0f, 41.5f, 20.5f, 41.299988f, 0.0f, 29.5f, 33.799988f, 45.199951f, 46.799988f, 0.0f, 50.0f},
    {33.099976f, 43.299988f, 22.799988f, 37.899963f, 14.899963f, 35.299988f, 17.899963f, 34.199951f, 0.0f, 43.299988f, 50.0f},
    {0}};
static const float k_reverb_early_gain[REVERB_MODES][AUDREN_REVERB_TAPS] = {
    {0.699951f, 0.679993f, 0.699951f, 0.679993f, 0.699951f, 0.679993f, 0.699951f, 0.679993f, 0.679993f, 0.679993f},
    {0.699951f, 0.679993f, 0.699951f, 0.679993f, 0.699951f, 0.679993f, 0.679993f, 0.679993f, 0.679993f, 0.679993f},
    {0.5f, 0.699951f, 0.699951f, 0.679993f, 0.5f, 0.679993f, 0.679993f, 0.699951f, 0.679993f, 0.0f},
    {0.929993f, 0.919983f, 0.869995f, 0.859985f, 0.939941f, 0.809998f, 0.799988f, 0.769958f, 0.759949f, 0.649963f},
    {0}};
static const float k_reverb_line_ms[REVERB_MODES][4] = {
    {53.953247f, 79.192566f, 116.23877f, 130.615295f},
    {53.953247f, 79.192566f, 116.23877f, 170.615295f},
    {5.0f, 10.0f, 5.0f, 10.0f},
    {47.029968f, 71.0f, 103.0f, 170.0f},
    {53.953247f, 79.192566f, 116.23877f, 170.615295f}};
static const float k_reverb_allpass_ms[REVERB_MODES][4] = {
    {7.0f, 9.0f, 13.0f, 17.0f}, {7.0f, 9.0f, 13.0f, 17.0f}, {1.0f, 1.0f, 1.0f, 1.0f}, {7.0f, 7.0f, 13.0f, 9.0f}, {7.0f, 9.0f, 13.0f, 17.0f}};
static const float k_reverb_line_max_ms[4] = {53.9532470703125f, 79.19256591796875f, 116.23876953125f, 170.61529541015625f};
static const float k_reverb_allpass_max_ms[4] = {7.0f, 9.0f, 13.0f, 17.0f};
static const uint8_t k_reverb_tap_route[3][AUDREN_REVERB_TAPS] = {
    {0, 0, 1, 1, 0, 1, 0, 0, 1, 1}, {0, 0, 1, 1, 0, 1, 2, 2, 3, 3}, {0, 0, 1, 1, 2, 2, 4, 4, 5, 5}};

static float q14_param(const uint8_t *q, uint32_t at) { return (float)(int32_t)rd32(q + at) / DELAY_Q14; }

static float reverb_khz(const uint8_t *q) {
  const float khz = q14_param(q, REVERB_RATE);
  return khz >= 1.0f / DELAY_Q14 ? khz : REVERB_KHZ;
}

static uint32_t reverb_mode(const uint8_t *q, uint32_t at) {
  const uint32_t m = rd32(q + at);
  return m < REVERB_MODES ? m : REVERB_MODES - 1u; /* the console reads past its tables */
}

/* A line `ms` long, at least 1 sample (the console's 0 wraps at -1). */
static uint32_t reverb_length(float ms, float khz, uint32_t capacity) {
  const float n = floorf(ms * khz);
  if (!(n >= 1.0f)) return 1u;
  return n >= (float)capacity ? capacity : (uint32_t)n;
}

/* Coefficients from the parameters: early taps, network lengths, decay,
 * high-frequency damping. Filter memories start over. */
static void reverb_set(Audren_Reverb *r, const uint8_t *q, uint32_t channels) {
  const float khz = reverb_khz(q);
  const uint32_t early = reverb_mode(q, REVERB_EARLY_MODE), late = reverb_mode(q, REVERB_LATE_MODE);
  float pre = q14_param(q, REVERB_PRE_DELAY);
  if (!(pre >= 0.0f)) pre = 0.0f;
  const uint32_t pre_cap = r->lines[REVERB_LINE_PRE].capacity;
  const float early_gain = q14_param(q, REVERB_EARLY_GAIN);
  for (uint32_t j = 0; j < AUDREN_REVERB_TAPS; j++) {
    r->taps[j] = tap_back(pre + k_reverb_early_ms[early][j], khz, pre_cap);
    const float g = early_gain * k_reverb_early_gain[early][j];
    r->tap_gain[j] = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
  }
  if (channels == 2u) {
    r->tap_gain[4] *= 0.5f;
    r->tap_gain[5] *= 0.5f;
  }
  r->early_to_late = tap_back(pre + k_reverb_early_ms[early][AUDREN_REVERB_TAPS], khz, pre_cap);
  r->late_gain = q14_param(q, REVERB_LATE_GAIN);
  r->base = q14_param(q, REVERB_BASE_GAIN);
  r->wet = q14_param(q, REVERB_WET_GAIN);
  r->dry = q14_param(q, REVERB_DRY_GAIN);
  float colour = q14_param(q, REVERB_COLOURATION);
  colour = colour < 0.0f ? 0.0f : (colour > 1.0f ? 1.0f : colour);
  r->allpass_gain = REVERB_ALLPASS_MAX * (1.0f - colour);
  float decay = q14_param(q, REVERB_DECAY_TIME);
  if (!(decay > 0.0f)) decay = REVERB_DECAY_MIN;
  float ratio = q14_param(q, REVERB_HF_DECAY_RATIO);
  ratio = ratio < REVERB_HF_RATIO_MIN ? REVERB_HF_RATIO_MIN : (ratio > REVERB_HF_RATIO_MAX ? REVERB_HF_RATIO_MAX : ratio);
  const float cosine = cosf(REVERB_HF_ANGLE / khz * DEGREES_TO_RADIANS);
  for (uint32_t i = 0; i < 4u; i++) {
    r->lines[i].delay = reverb_length(k_reverb_line_ms[late][i], khz, r->lines[i].capacity);
    r->lines[4u + i].delay = reverb_length(k_reverb_allpass_ms[late][i], khz, r->lines[4u + i].capacity);
    /* decades lost per pass through the longest line and its all-pass, per ms */
    const float b =
        REVERB_DECAY_DECADES * (floorf(k_reverb_line_max_ms[i] * khz) + floorf(k_reverb_allpass_max_ms[i] * khz)) / (decay * khz);
    float c = 0.0f, d = 1.0f;
    if (ratio <= REVERB_HF_FLAT) {
      float e = pow10_capped((1.0f / ratio - 1.0f) * 2.0f / 100.0f * b / 10.0f);
      e = e < REVERB_COEF_MIN ? REVERB_COEF_MIN : (e > 1.0f ? 1.0f : e);
      float f = 1.0f - e;
      if (f < REVERB_COEF_MIN) f = REVERB_COEF_MIN;
      const float g = 2.0f - 2.0f * cosine * e;
      const float disc = g * g - 4.0f * f * f;
      const float h = sqrtf(disc > 0.0f ? disc : 0.0f);
      c = (g - h) / (2.0f * f);
      d = 1.0f - c;
    }
    r->c0[i] = c;                                                /* low-pass feedback */
    r->c1[i] = pow10_capped(b / 1000.0f) * d * REVERB_LINE_GAIN; /* line gain */
    r->shelf[i] = 0.0f;
  }
}

static void reverb_init(Audren_Reverb *r, const uint8_t *q, uint32_t channels) {
  uint32_t offset = 0;
  for (uint32_t i = 0; i < REVERB_LINES; i++) {
    const float ms = i < 4u ? k_reverb_line_max_ms[i]
                            : (i < REVERB_LINE_PRE ? k_reverb_allpass_max_ms[i - 4u]
                                                   : (i == REVERB_LINE_PRE ? REVERB_PRE_DELAY_MS : REVERB_CENTER_MS));
    const uint32_t capacity = (uint32_t)floorf(ms * REVERB_KHZ) + 1u;
    r->lines[i] = (Audren_DelayLine){offset, capacity, 0u, capacity - 1u};
    offset += capacity;
  }
  r->lines[REVERB_LINE_CENTER].delay = reverb_length(REVERB_CENTER_MS, reverb_khz(q), r->lines[REVERB_LINE_CENTER].capacity);
  memset(r->samples, 0, sizeof(r->samples));
  reverb_set(r, q, channels);
}

/* One plain reverb frame. For each sample: ten early taps off the pre-delay
 * line (before this sample goes in), the base-gained mono sum into it, a
 * tap further back into the four-line network (damped, mixed, an
 * all-pass per line, back in), out: dry + wet x (early + late). */
static void reverb_frame(Audren_Renderer *s, Audren_Reverb *r, const Audren_Effect *fx, const Audren_Mix *mix, uint32_t n) {
  const uint32_t C = fx->channels;
  float x[AUDREN_DELAY_CHANNELS][AUDREN_FRAME_SAMPLES];
  float *y[AUDREN_DELAY_CHANNELS];
  for (uint32_t ch = 0; ch < C; ch++) {
    const uint32_t from = mix->buffer_offset + (uint32_t)(uint8_t)fx->inputs[ch];
    const uint32_t to = mix->buffer_offset + (uint32_t)(uint8_t)fx->outputs[ch];
    if (from >= AUDREN_MAX_MIX_BUFFERS || to >= AUDREN_MAX_MIX_BUFFERS) return;
    memcpy(x[ch], s->mix_buffers[from], sizeof(float) * n);
    y[ch] = s->mix_buffers[to];
  }
  Audren_DelayLine *pre = &r->lines[REVERB_LINE_PRE];
  Audren_DelayLine *center = C == 6u ? &r->lines[REVERB_LINE_CENTER] : NULL;
  const uint32_t route = C == 2u ? 0u : (C == 4u ? 1u : 2u);
  bool finite = true;
  const uint32_t block = reverb_block(r, REVERB_LINE_PRE, center, n);
  for (uint32_t at = 0, m; at < n; at += m) {
    m = block < n - at ? block : n - at;
    float in[AUDREN_FRAME_SAMPLES], u[AUDREN_FRAME_SAMPLES] = {0}, e[AUDREN_DELAY_CHANNELS][AUDREN_FRAME_SAMPLES] = {{0}};
    reverb_sum(x, C, at, in, m);
    for (uint32_t i = 0; i < m; i++) in[i] *= r->base;
    for (uint32_t j = 0; j < AUDREN_REVERB_TAPS; j++) {
      line_tap_add(r, pre, r->taps[j], in, r->tap_gain[j], e[C == 1u ? 0u : k_reverb_tap_route[route][j]], m);
      if (C == 6u) line_tap_add(r, pre, r->taps[j], in, r->tap_gain[j], e[DELAY_LFE], m);
    }
    if (C == 6u)
      for (uint32_t i = 0; i < m; i++) e[DELAY_LFE][i] *= REVERB_LFE_GAIN;
    line_tap_add(r, pre, r->early_to_late, in, r->late_gain, u, m);
    line_put(r, pre, in, m);
    float p[4][AUDREN_FRAME_SAMPLES], a[4][AUDREN_FRAME_SAMPLES], mid[AUDREN_FRAME_SAMPLES];
    for (uint32_t l = 0; l < 4u; l++) line_get(r, &r->lines[l], p[l], m);
    for (uint32_t i = 0; i < m; i++)
      for (uint32_t l = 0; l < 4u; l++) p[l][i] = r->shelf[l] = r->shelf[l] * r->c0[l] + p[l][i] * r->c1[l];
    reverb_matrix(p, u, a, m);
    for (uint32_t l = 0; l < 4u; l++) {
      line_allpass(r, &r->lines[4u + l], r->allpass_gain, a[l], m);
      line_put(r, &r->lines[l], a[l], m);
    }
    const float *late[AUDREN_DELAY_CHANNELS];
    reverb_late(r, center, a, mid, late, m);
    for (uint32_t ch = 0; ch < C; ch++) {
      float out[AUDREN_FRAME_SAMPLES];
      for (uint32_t i = 0; i < m; i++) out[i] = x[ch][at + i] * r->dry + (e[ch][i] + late[ch][i]) * r->wet;
      if (!reverb_out(out, y[ch] + at, m)) finite = false;
    }
  }
  if (!finite) {
    log_warn("[audren] reverb went non-finite; reset");
    memset(r->samples, 0, sizeof(r->samples));
    memset(r->shelf, 0, sizeof(r->shelf));
    for (uint32_t ch = 0; ch < C; ch++)
      for (uint32_t i = 0; i < n; i++) y[ch][i] = x[ch][i];
  }
}

/* The reverb slot (I3DL2 or plain) of effect `index`, set up (or re-set)
 * as its parameters ask; NULL when the pool is full. */
static Audren_Reverb *reverb_slot(Audren_Renderer *s, Audren_Effect *fx, uint32_t index) {
  Audren_Reverb *r = NULL;
  for (uint32_t k = 0; k < AUDREN_REVERBS_PER_RENDERER && !r; k++)
    if (s->reverbs[k].owner == index + 1u) r = &s->reverbs[k];
  if (!r) {
    for (uint32_t k = 0; k < AUDREN_REVERBS_PER_RENDERER && !r; k++)
      if (!s->reverbs[k].owner) r = &s->reverbs[k];
    if (!r) {
      if (!s->reverb_pool_full_logged) log_warn("[audren] more than %u reverbs; the rest pass dry", AUDREN_REVERBS_PER_RENDERER);
      s->reverb_pool_full_logged = true;
      return NULL;
    }
    r->owner = index + 1u;
    r->kind = fx->type;
    fx->needs_init = true;
  }
  if (r->kind != fx->type) {
    r->kind = fx->type;
    fx->needs_init = true;
  }
  const bool plain = fx->type == EFFECT_TYPE_REVERB;
  if (fx->needs_init) {
    if (plain)
      reverb_init(r, fx->i3dl2_params, fx->channels);
    else
      i3dl2_init(r, fx->i3dl2_params);
    memcpy(fx->i3dl2_applied, fx->i3dl2_params, sizeof(fx->i3dl2_applied));
    fx->needs_init = false;
  } else if (memcmp(fx->i3dl2_applied, fx->i3dl2_params, sizeof(fx->i3dl2_applied)) != 0) {
    if (plain)
      reverb_set(r, fx->i3dl2_params, fx->channels);
    else
      i3dl2_set(r, fx->i3dl2_params);
    memcpy(fx->i3dl2_applied, fx->i3dl2_params, sizeof(fx->i3dl2_applied));
  }
  return r;
}

/* A buffer mixer: each entry adds its input x volume into its output, in
 * order (a later entry sees earlier ones); volume 0 is skipped. Float,
 * where the console rounds the volume to Q15 (Q23 from revision 7). */
static void mixer_frame(Audren_Renderer *s, const Audren_Effect *fx, const Audren_Mix *mix, uint32_t n) {
  for (uint32_t k = 0; k < fx->channels; k++) {
    const float v = fx->mixer_volume[k];
    if (v == 0.0f) continue;
    const uint32_t from = mix->buffer_offset + (uint32_t)(uint8_t)fx->inputs[k];
    const uint32_t to = mix->buffer_offset + (uint32_t)(uint8_t)fx->outputs[k];
    if (from >= AUDREN_MAX_MIX_BUFFERS || to >= AUDREN_MAX_MIX_BUFFERS) continue;
    for (uint32_t i = 0; i < n; i++) s->mix_buffers[to][i] += s->mix_buffers[from][i] * v;
  }
}

/* A mix's effects, in their process order, once its inputs are all in. A
 * disabled Aux, delay, filter, limiter or reverb passes its inputs through
 * (to other outputs, if any). */
static void apply_effects(Audren_Renderer *s, HLE_Context *c, const Audren_Mix *mix, uint32_t n) {
  for (int32_t order = 0; order < (int32_t)AUDREN_MAX_EFFECTS; order++) {
    bool any = false;
    for (uint32_t i = 0; i < s->effect_count && i < AUDREN_MAX_EFFECTS; i++) {
      Audren_Effect *fx = &s->effects[i];
      if (fx->order != order || fx->mix_id != mix->mix_id) continue;
      if (fx->type != EFFECT_TYPE_AUX && fx->type != EFFECT_TYPE_DELAY && fx->type != EFFECT_TYPE_BIQUAD &&
          fx->type != EFFECT_TYPE_LIMITER && fx->type != EFFECT_TYPE_I3DL2 && fx->type != EFFECT_TYPE_REVERB &&
          fx->type != EFFECT_TYPE_BUFFER_MIXER)
        continue;
      if (fx->type == EFFECT_TYPE_BIQUAD && !fx->biquad_active) continue;
      any = true;
      if (fx->type == EFFECT_TYPE_BUFFER_MIXER) { /* disabled: nothing at all, not a copy */
        if (fx->enabled) mixer_frame(s, fx, mix, n);
        continue;
      }
      if (fx->enabled && fx->type == EFFECT_TYPE_AUX) {
        aux_frame(s, c, fx, mix, n);
        continue;
      }
      if (fx->enabled && fx->type == EFFECT_TYPE_DELAY && fx->channels && (!fx->needs_init || delay_init(c, fx))) {
        delay_frame(s, c, fx, mix, n);
        continue;
      }
      if (fx->enabled && fx->type == EFFECT_TYPE_BIQUAD) {
        biquad_effect_frame(s, fx, mix, n);
        continue;
      }
      if (fx->enabled && fx->type == EFFECT_TYPE_LIMITER && fx->channels && (!fx->needs_init || limiter_init(c, fx))) {
        limiter_frame(s, c, fx, mix, n);
        continue;
      }
      if (fx->enabled && (fx->type == EFFECT_TYPE_I3DL2 || fx->type == EFFECT_TYPE_REVERB) && fx->channels) {
        Audren_Reverb *r = reverb_slot(s, fx, i);
        if (r) {
          if (fx->type == EFFECT_TYPE_REVERB)
            reverb_frame(s, r, fx, mix, n);
          else
            i3dl2_frame(s, r, fx, mix, n);
          continue;
        }
      }
      for (uint32_t ch = 0; ch < fx->channels; ch++) {
        const uint32_t from = mix->buffer_offset + (uint32_t)(uint8_t)fx->inputs[ch];
        const uint32_t to = mix->buffer_offset + (uint32_t)(uint8_t)fx->outputs[ch];
        if (from != to && from < AUDREN_MAX_MIX_BUFFERS && to < AUDREN_MAX_MIX_BUFFERS)
          memcpy(s->mix_buffers[to], s->mix_buffers[from], sizeof(s->mix_buffers[to]));
      }
    }
    if (!any && order >= (int32_t)s->effect_count) break;
  }
}

static void render_frame(Audren_Renderer *s, HLE_Context *c) {
  const uint32_t n = render_samples(s);
  s->device_output = false;
  memset(s->mix_buffers, 0, sizeof(s->mix_buffers));
  for (uint32_t i = 0; i < s->voice_count && i < AUDREN_MAX_VOICES; i++) {
    Audren_Voice *v = &s->voices[i];
    if (v->used && v->state == VOICE_STARTED) render_voice(s, c, v);
  }
  /* Voices, channel resources and splitter destinations used have ramped
   * to their volumes. */
  for (uint32_t i = 0; i < s->voice_count && i < AUDREN_MAX_VOICES; i++) s->voices[i].previous_volume = s->voices[i].volume;
  for (uint32_t r = 0; r < AUDREN_MAX_CHANNELS; r++) {
    if (!s->channel_used_this_frame[r]) continue;
    memcpy(s->channel_mix_previous[r], s->channel_mix[r], sizeof(s->channel_mix_previous[r]));
    s->channel_used_this_frame[r] = false;
  }
  for (uint32_t d = 0; d < AUDREN_MAX_SPLITTER_DESTS; d++) {
    Audren_SplitterDest *dest = &s->splitter_dests[d];
    if (!dest->used_this_frame) continue;
    memcpy(dest->previous, dest->volume, sizeof(dest->previous));
    dest->used_this_frame = false;
  }
  /* Sub-mixes into their destinations (later entries first), then the
   * final mix's volume. */
  for (uint32_t m = s->mix_count; m-- > 0;) {
    const Audren_Mix *mix = &s->mixes[m];
    if (!mix->used || mix->mix_id == FINAL_MIX_ID) continue;
    apply_effects(s, c, mix, n);
    const Audren_Mix *dest = find_mix(s, mix->dest_mix_id == UNUSED_MIX_ID ? FINAL_MIX_ID : mix->dest_mix_id);
    if (!dest || dest == mix) continue;
    for (uint32_t src = 0; src < mix->buffer_count && src < AUDREN_MIX_VOLUMES; src++) {
      const uint32_t from = mix->buffer_offset + src;
      if (from >= AUDREN_MAX_MIX_BUFFERS) continue;
      for (uint32_t d = 0; d < dest->buffer_count && d < AUDREN_MIX_VOLUMES; d++) {
        const float gain = mix->matrix[src][d] * mix->volume;
        const uint32_t to = dest->buffer_offset + d;
        if (gain == 0.0f || to >= AUDREN_MAX_MIX_BUFFERS) continue;
        for (uint32_t i = 0; i < n; i++) s->mix_buffers[to][i] += s->mix_buffers[from][i] * gain;
      }
    }
  }
  const Audren_Mix *final_mix = find_mix(s, FINAL_MIX_ID);
  if (final_mix) apply_effects(s, c, final_mix, n);
  const float final_volume = final_mix ? final_mix->volume : 1.0f;
  bool device_written = false;
  for (uint32_t k = 0; k < s->sink_count && k < AUDREN_MAX_SINKS; k++) {
    Audren_Sink *sink = &s->sinks[k];
    if (!sink->used || !sink->input_count) continue;
    const float *ch[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    for (uint32_t i = 0; i < sink->input_count && i < 6u; i++)
      ch[i] = sink->inputs[i] < AUDREN_MAX_MIX_BUFFERS ? s->mix_buffers[sink->inputs[i]] : NULL;
    if (sink->type == SINK_DEVICE && !device_written) {
      for (uint32_t i = 0; i < n; i++) {
        float l = ch[0] ? ch[0][i] : 0.0f;
        float r = ch[1] ? ch[1][i] : l;
        if (sink->input_count >= 6u) { /* FL FR FC LFE BL BR */
          const float center = ch[2] ? ch[2][i] * 0.7071f : 0.0f;
          l += center + (ch[4] ? ch[4][i] * 0.7071f : 0.0f);
          r += center + (ch[5] ? ch[5][i] * 0.7071f : 0.0f);
        }
        l *= final_volume;
        r *= final_volume;
        s->output[i * 2u] = l > 1.0f ? 1.0f : (l < -1.0f ? -1.0f : l);
        s->output[i * 2u + 1u] = r > 1.0f ? 1.0f : (r < -1.0f ? -1.0f : r);
      }
      s->device_output = true;
      device_written = true;
    } else if (sink->type == SINK_CIRCULAR && sink->buffer && sink->buffer_size) {
      for (uint32_t i = 0; i < n; i++) {
        for (uint32_t c2 = 0; c2 < sink->input_count && c2 < 6u; c2++) {
          float x = ch[c2] ? ch[c2][i] * final_volume : 0.0f;
          x = x > 1.0f ? 1.0f : (x < -1.0f ? -1.0f : x);
          const int16_t sample = (int16_t)lrintf(x * 32767.0f);
          if (sink->write_offset + 2u > sink->buffer_size) sink->write_offset = 0;
          (void)vmm_write_block(c->vmm, sink->buffer + sink->write_offset, &sample, 2);
          sink->write_offset += 2u;
        }
      }
    }
  }
  s->frames_rendered++;
}

/* A 32 kHz renderer's device frame at the output's 48 kHz, added to `mix`:
 * 3 samples for every 2, each from the 32 around its place (a low-pass at
 * the 16 kHz the frame can hold, sinc under a Kaiser window of beta 7).
 * One of three falls on a sample, delayed by half the window (half a
 * millisecond), and is that sample; the other two lie a third to either
 * side, with the same weights read in opposite directions. */
#define UPSAMPLE_IN 2u
#define UPSAMPLE_OUT 3u
#define UPSAMPLE_HISTORY (AUDREN_UPSAMPLE_TAPS - 1u)
_Static_assert(AUDREN_LOW_FRAME_SAMPLES * UPSAMPLE_OUT == AUDREN_FRAME_SAMPLES * UPSAMPLE_IN, "a frame is as long at both rates");

/* w[j]: sinc(x) x kaiser(x / 16) for x = j - 15 - 1/3, scaled to a sum of 1. */
static const float k_upsample_third[AUDREN_UPSAMPLE_TAPS] = {
    -2.430327464e-04f, 6.093460921e-04f, -1.238673994e-03f, 2.236151499e-03f,
    -3.729129572e-03f, 5.871030619e-03f, -8.849422109e-03f, 1.290289810e-02f,
    -1.835604697e-02f, 2.569297162e-02f, -3.571977610e-02f, 4.995855076e-02f,
    -7.175635076e-02f, 1.102491705e-01f, -2.021598554e-01f, 8.259039157e-01f,
    4.112129654e-01f, -1.596860291e-01f, 9.443210245e-02f, -6.329268873e-02f,
    4.459698743e-02f, -3.200655680e-02f, 2.299768242e-02f, -1.635743363e-02f,
    1.141459119e-02f, -7.750279672e-03f, 5.074218536e-03f, -3.167543656e-03f,
    1.855380018e-03f, -9.936174892e-04f, 4.626135397e-04f, -1.641391358e-04f,
};

static void upsample_into(Audren_Renderer *s, float mix[AUDREN_FRAME_SAMPLES * 2u]) {
  float in[(UPSAMPLE_HISTORY + AUDREN_LOW_FRAME_SAMPLES) * 2u]; /* the last frame's end, then this frame */
  memcpy(in, s->upsample_history, sizeof(s->upsample_history));
  const uint32_t have = s->device_output ? render_samples(s) : 0u;
  memcpy(in + UPSAMPLE_HISTORY * 2u, s->output, have * 2u * sizeof(float));
  memset(in + (UPSAMPLE_HISTORY + have) * 2u, 0, (AUDREN_LOW_FRAME_SAMPLES - have) * 2u * sizeof(float));
  for (uint32_t i = 0; i < AUDREN_FRAME_SAMPLES; i++) {
    const uint32_t at = i * UPSAMPLE_IN / UPSAMPLE_OUT, third = i * UPSAMPLE_IN % UPSAMPLE_OUT;
    const float *x = in + at * 2u; /* the 32 samples: AUDREN_UPSAMPLE_TAPS / 2 - 1 before the place, the rest after */
    float l = 0.0f, r = 0.0f;
    if (third == 0) {
      l = x[(AUDREN_UPSAMPLE_TAPS / 2u - 1u) * 2u];
      r = x[(AUDREN_UPSAMPLE_TAPS / 2u - 1u) * 2u + 1u];
    } else {
      for (uint32_t j = 0; j < AUDREN_UPSAMPLE_TAPS; j++) {
        const float w = k_upsample_third[third == 1u ? j : UPSAMPLE_HISTORY - j];
        l += x[j * 2u] * w;
        r += x[j * 2u + 1u] * w;
      }
    }
    mix[i * 2u] += l;
    mix[i * 2u + 1u] += r;
  }
  memcpy(s->upsample_history, in + AUDREN_LOW_FRAME_SAMPLES * 2u, sizeof(s->upsample_history));
}

/* Renders one session's frames due by now; their device output is added
 * into `mix` frame by frame. Returns how many frames were rendered. */
static uint64_t update_renderer(Audren_Renderer *s, HLE_Context *c, uint64_t now_ticks,
                                float mix[AUDREN_MAX_FRAMES_PER_UPDATE][AUDREN_FRAME_SAMPLES * 2u]) {
  if (!s->open || !s->started) {
    s->last_ticks = now_ticks;
    return 0;
  }
  const uint64_t elapsed = now_ticks - s->last_ticks + s->tick_remainder;
  s->last_ticks = now_ticks;
  uint64_t frames = elapsed / AUDREN_TICKS_PER_FRAME;
  s->tick_remainder = elapsed % AUDREN_TICKS_PER_FRAME;
  if (frames > AUDREN_MAX_FRAMES_PER_UPDATE) frames = AUDREN_MAX_FRAMES_PER_UPDATE;
  for (uint64_t f = 0; f < frames; f++) {
    render_frame(s, c);
    if (s->sample_rate == AUDREN_LOW_SAMPLE_RATE) {
      upsample_into(s, mix[f]);
      continue;
    }
    if (!s->device_output) continue;
    for (uint32_t i = 0; i < AUDREN_FRAME_SAMPLES * 2u; i++) mix[f][i] += s->output[i];
  }
  if (frames && s->system_event) hle_signal_event(c, s->system_event);
  return frames;
}

void audren_update(Audren_State *s, HLE_Context *c, uint64_t now_ticks) {
  memset(s->device_mix, 0, sizeof(s->device_mix));
  uint64_t due = 0; /* frames the started sessions rendered: the stream's time, silent where none had output */
  for (uint32_t r = 0; r < AUDREN_MAX_RENDERERS; r++) {
    const uint64_t frames = update_renderer(&s->renderers[r], c, now_ticks, s->device_mix);
    if (frames > due) due = frames;
  }
  for (uint64_t f = 0; f < due; f++) {
    float *frame = s->device_mix[f];
    for (uint32_t i = 0; i < AUDREN_FRAME_SAMPLES * 2u; i++) {
      if (frame[i] > 1.0f || frame[i] < -1.0f) s->clip_window_clipped++;
      frame[i] = frame[i] > 1.0f ? 1.0f : (frame[i] < -1.0f ? -1.0f : frame[i]);
    }
    s->clip_window_samples += AUDREN_FRAME_SAMPLES * 2u;
    /* A game mixes under full scale: steady clipping is a filter or
     * effect gone wrong here. Reported per 10 s of output that clipped. */
    if (s->clip_window_samples >= CLIP_REPORT_SAMPLES) {
      if (s->clip_window_clipped)
        log_info("[audren] clipped %llu of %llu output samples in the last 10 s", (unsigned long long)s->clip_window_clipped,
                 (unsigned long long)s->clip_window_samples);
      s->clip_window_samples = s->clip_window_clipped = 0;
    }
    audio_ring_mix(AUDIO_RING_STREAM_RENDERER, frame, AUDREN_FRAME_SAMPLES);
  }
}

bool audren_live(const Audren_State *s) {
  for (uint32_t r = 0; r < AUDREN_MAX_RENDERERS; r++)
    if (s->renderers[r].open && s->renderers[r].started) return true;
  return false;
}

uint64_t audren_next_wake(const Audren_State *s) {
  uint64_t next = UINT64_MAX;
  for (uint32_t r = 0; r < AUDREN_MAX_RENDERERS; r++) {
    const Audren_Renderer *x = &s->renderers[r];
    if (!x->open || !x->started) continue;
    const uint64_t at = x->last_ticks + (AUDREN_TICKS_PER_FRAME - x->tick_remainder);
    if (at < next) next = at;
  }
  return next;
}

/* ------------------------------------------------------------------ */
/* RequestUpdate.                                                      */
/* ------------------------------------------------------------------ */

static void parse_splitters(Audren_Renderer *s, const uint8_t *p, uint32_t size, uint32_t revision) {
  if (revision < REVISION_SPLITTERS || size < SPLITTER_HEADER_BYTES || rd32(p) != SPLITTER_MAGIC_HEADER) return;
  const uint32_t info_count = rd32(p + 4u), dest_count = rd32(p + 8u);
  uint32_t at = SPLITTER_HEADER_BYTES;
  for (uint32_t i = 0; i < info_count; i++) {
    if (at + SPLITTER_INFO_IDS > size || rd32(p + at) != SPLITTER_MAGIC_INFO) return;
    const uint32_t id = rd32(p + at + 4u);
    uint32_t n = rd32(p + at + SPLITTER_INFO_COUNT);
    if ((uint64_t)at + SPLITTER_INFO_FIXED_BYTES + 4ull * n > size) return;
    if (id < AUDREN_MAX_SPLITTERS) {
      uint32_t keep = n;
      if (revision < REVISION_SPLITTER_FIX && info_count && keep > dest_count / info_count) keep = dest_count / info_count;
      if (keep > AUDREN_SPLITTER_DESTS_PER_INFO) keep = AUDREN_SPLITTER_DESTS_PER_INFO;
      Audren_Splitter *sp = &s->splitters[id];
      sp->dest_count = keep;
      for (uint32_t k = 0; k < keep; k++) sp->dests[k] = rd32(p + at + SPLITTER_INFO_IDS + 4u * k);
    }
    at += SPLITTER_INFO_FIXED_BYTES + 4u * n;
  }
  const uint32_t dest_bytes = revision >= REVISION_SPLITTER_FLOAT_BIQUADS ? 0xA8u : revision >= REVISION_SPLITTER_BIQUADS ? 0x90u : 0x70u;
  const uint32_t in_use_at = revision >= REVISION_SPLITTER_FLOAT_BIQUADS ? 0x9Cu : revision >= REVISION_SPLITTER_BIQUADS ? 0x84u : 0x6Cu;
  for (uint32_t j = 0; j < dest_count; j++, at += dest_bytes) {
    if (at + dest_bytes > size || rd32(p + at) != SPLITTER_MAGIC_DEST) return;
    const uint32_t id = rd32(p + at + 4u);
    if (id >= AUDREN_MAX_SPLITTER_DESTS) continue;
    Audren_SplitterDest *d = &s->splitter_dests[id];
    const bool in_use = p[at + in_use_at] != 0;
    d->mix_id = rd32(p + at + SPLITTER_DEST_MIX);
    for (uint32_t b = 0; b < AUDREN_MIX_VOLUMES; b++) d->volume[b] = rdf(p + at + SPLITTER_DEST_VOLUMES + 4u * b);
    if (in_use && !d->in_use) memcpy(d->previous, d->volume, sizeof(d->previous)); /* no ramp up from silence */
    d->in_use = in_use;
  }
}

/* Logs each renderer feature the first time a game uses it - those we
 * do not apply say so (audio a player would miss). */
static void note_features(Audren_Renderer *s, uint32_t seen) {
  const uint32_t fresh = seen & ~s->features_seen;
  if (!fresh) return;
  s->features_seen |= fresh;
  static const char *const k_effects[FEATURE_EFFECT_TYPES] = {
      "invalid", "buffer mixer", "aux", "delay", "reverb", "i3dl2 reverb", "biquad filter", "light limiter",
      "capture", "compressor"};
  for (uint32_t t = 0; t < FEATURE_EFFECT_TYPES; t++)
    if (fresh & (1u << t))
      log_info("[audren] game uses effect: %s (type %u)%s", k_effects[t] ? k_effects[t] : "unknown", t,
               t == EFFECT_TYPE_AUX || t == EFFECT_TYPE_DELAY || t == EFFECT_TYPE_BIQUAD || t == EFFECT_TYPE_LIMITER ||
                       t == EFFECT_TYPE_I3DL2 || t == EFFECT_TYPE_REVERB || t == EFFECT_TYPE_BUFFER_MIXER
                   ? ""
                   : " - not applied");
  if (fresh & FEATURE_VOICE_BIQUAD) log_info("[audren] game uses voice biquad filters");
  if (fresh & FEATURE_VOICE_SPLITTER) log_info("[audren] game sends voices through splitters");
  if (fresh & FEATURE_SPLITTER_UNROUTED) log_info("[audren] a splitter voice has no usable destination - unheard");
  if (fresh & FEATURE_VOICE_NO_MIX) log_info("[audren] a playing voice's destination mix is unknown - unheard");
}

/* The voice entry at `index` of an update. An entry not in use stops the
 * voice in its own slot: its id may be anything, often 0 in a slot the
 * client never set up (Hollow Knight's movie renderer sends voice 0, then
 * an all-zero entry that would otherwise stop voice 0 again). */
static void parse_voice(Audren_Renderer *s, HLE_Context *c, const uint8_t *p, uint32_t index) {
  if (p[0x09] == 0) {
    if (index < AUDREN_MAX_VOICES) {
      s->voices[index].used = false;
      s->voices[index].state = VOICE_STOPPED;
    }
    return;
  }
  const uint32_t id = rd32(p);
  if (id >= AUDREN_MAX_VOICES) return;
  Audren_Voice *v = &s->voices[id];
  const bool is_new = p[0x08] != 0;
  const uint32_t head = (uint32_t)(int16_t)(p[0x40] | (p[0x41] << 8)) & 3u;
  if (is_new) reset_voice_progress(v, head);
  if (is_new) v->volume_primed = false;
  const bool was_stopped = is_new || !v->used || v->state == VOICE_STOPPED;
  v->used = true;
  v->state = p[0x0A];
  v->format = p[0x0B];
  v->sample_rate = rd32(p + 0x0C);
  v->channel_count = rd32(p + 0x18);
  if (v->channel_count > AUDREN_VOICE_CHANNELS) v->channel_count = AUDREN_VOICE_CHANNELS;
  v->pitch = rdf(p + 0x1C);
  v->volume = rdf(p + 0x20);
  const uint32_t count = rd32(p + 0x3C);
  v->extra_params = rd64(p + 0x48);
  v->extra_params_size = rd64(p + 0x50);
  v->dest_mix_id = rd32(p + 0x58);
  v->splitter_id = rd32(p + VOICE_IN_SPLITTER);
  for (uint32_t f = 0; f < AUDREN_VOICE_BIQUADS; f++) {
    const uint8_t *q = p + VOICE_IN_BIQUADS + f * VOICE_BIQUAD_BYTES;
    const bool enabled = q[0] != 0;
    if (enabled && (!v->biquad_enabled[f] || is_new)) memset(v->biquad_z[f], 0, sizeof(v->biquad_z[f]));
    v->biquad_enabled[f] = enabled;
    for (uint32_t k = 0; k < 3u; k++) v->biquad_b[f][k] = (float)(int16_t)(q[2u + 2u * k] | (q[3u + 2u * k] << 8)) / BIQUAD_Q14_ONE;
    for (uint32_t k = 0; k < 2u; k++) v->biquad_a[f][k] = (float)(int16_t)(q[8u + 2u * k] | (q[9u + 2u * k] << 8)) / BIQUAD_Q14_ONE;
    /* Diagnostics: the first few coefficient sets a game uses, once each. */
    if (enabled && v->state == VOICE_STARTED && s->biquad_log_count < AUDREN_BIQUAD_LOG) {
      uint64_t key = 0;
      memcpy(&key, q + 2u, 8);
      key ^= (uint64_t)(q[10] | (q[11] << 8)) << 48;
      bool seen = false;
      for (uint32_t k = 0; k < s->biquad_log_count; k++) seen = seen || s->biquad_logged[k] == key;
      if (!seen) {
        s->biquad_logged[s->biquad_log_count++] = key;
        log_info("[audren] voice biquad b %.4f %.4f %.4f a %.4f %.4f", (double)v->biquad_b[f][0], (double)v->biquad_b[f][1],
                 (double)v->biquad_b[f][2], (double)v->biquad_a[f][0], (double)v->biquad_a[f][1]);
      }
    }
  }
  if (v->state == VOICE_STARTED) {
    uint32_t seen = 0;
    if (p[VOICE_IN_BIQUADS] || p[VOICE_IN_BIQUADS + VOICE_BIQUAD_BYTES]) seen |= FEATURE_VOICE_BIQUAD;
    if (v->dest_mix_id == UNUSED_MIX_ID && v->splitter_id != AUDREN_NO_SPLITTER && v->splitter_id != UNUSED_MIX_ID)
      seen |= FEATURE_VOICE_SPLITTER;
    note_features(s, seen);
  }
  for (uint32_t i = 0; i < AUDREN_WAVEBUFS; i++) {
    const uint8_t *w = p + 0x60u + i * WAVEBUF_BYTES;
    Audren_WaveBuf *b = &v->wavebufs[i];
    b->address = rd64(w);
    b->size = rd64(w + 0x08);
    b->start = (int32_t)rd32(w + 0x10);
    b->end = (int32_t)rd32(w + 0x14);
    b->looping = w[0x18] != 0;
    b->end_of_stream = w[0x19] != 0;
    b->context_address = rd64(w + 0x20);
    b->context_size = rd64(w + 0x28);
  }
  for (uint32_t i = 0; i < AUDREN_VOICE_CHANNELS; i++) v->channel_ids[i] = rd32(p + 0x140u + 4u * i);
  if (v->format == PCM_ADPCM && v->extra_params && v->extra_params_size >= sizeof(v->adpcm_coefs))
    (void)vmm_read_block(c->vmm, v->extra_params, v->adpcm_coefs, sizeof(v->adpcm_coefs));
  /* Buffers the client appended since the last update queue behind ours:
   * it clears a slot's sent byte when it appends into it and sets all four
   * after each update. The play position is ours - the client's head and
   * count move only when the game takes released buffers back, often
   * updates after we report them consumed, so counting from them played
   * a finished buffer again (Pokemon Scarlet's queue count went negative
   * and its next wave buffer was written over the voice list's links).
   * Slots are walked in queue order from the end of our queue as it was,
   * so buffers appended across the wrap from slot 3 to 0 all join. One
   * joins per new slot, no more: the client must never be told of more
   * buffers consumed than it appended. */
  const uint32_t queue_end = v->ring + v->pending;
  const uint32_t free_slots = AUDREN_WAVEBUFS - v->pending;
  for (uint32_t i = 0; i < free_slots; i++) {
    const uint8_t *w = p + 0x60u + ((queue_end + i) & 3u) * WAVEBUF_BYTES;
    if (w[WAVEBUF_SENT] == 0 && rd64(w) != 0) v->pending++;
  }
  if (v->used_log < AUDREN_QUEUE_LOG && ((v->ring + v->pending) & 3u) != ((head + count) & 3u) && v->state == VOICE_STARTED) {
    v->used_log++;
    log_debug("[audren] voice %u: queue ends at %u, the client's at %u (head %u, count %u)", id, (v->ring + v->pending) & 3u,
              (head + count) & 3u, head, count);
  }
  /* A voice that stops gives back everything queued (the DSP drops it),
   * this update's buffers too, as does an explicit flush of the queue's
   * head: both count as consumed, which is what clients wait for before
   * they reuse or free a voice (Animal Crossing's sound thread spins until
   * its stopped voices drain). Buffers appended while it is already
   * stopped (a new voice is) wait for its start. */
  uint32_t flush = p[VOICE_IN_FLUSH_COUNT];
  if (v->state == VOICE_STOPPED && !was_stopped) {
    flush = v->pending;
    v->played = 0;
  }
  if (flush > v->pending) flush = v->pending;
  for (uint32_t i = 0; i < flush; i++) {
    v->consumed++;
    v->pending--;
    v->ring = (v->ring + 1u) & 3u;
    v->buffer_started = false;
  }
}

/* Diagnostics: VOLAND_AUDREN_VOICES=N - every N updates, how the voices
 * stand (in use, playing, by format; wave buffers pending and consumed). */
static void log_voices(const Audren_Renderer *s) {
  static int parsed;
  static uint32_t every, updates;
  if (!parsed) {
    parsed = 1;
    every = getenv("VOLAND_AUDREN_VOICES") ? (uint32_t)strtoul(getenv("VOLAND_AUDREN_VOICES"), NULL, 0) : 0u;
  }
  if (!every || ++updates % every) return;
  uint32_t used = 0, playing = 0, pending = 0, by_format[8] = {0};
  uint64_t consumed = 0;
  for (uint32_t i = 0; i < AUDREN_MAX_VOICES; i++) {
    const Audren_Voice *v = &s->voices[i];
    if (!v->used) continue;
    used++;
    if (v->state != VOICE_STOPPED && v->state != VOICE_PAUSED) playing++;
    if (v->format < 8u) by_format[v->format]++;
    pending += v->pending;
    consumed += v->consumed;
  }
  log_info("[audren] voices: %u used, %u playing (pcm16 %u, adpcm %u, other %u), %u buffers pending, %llu consumed",
           used, playing, by_format[PCM_INT16], by_format[PCM_ADPCM], used - by_format[PCM_INT16] - by_format[PCM_ADPCM],
           pending, (unsigned long long)consumed);
}

static void parse_mix(Audren_Renderer *s, const uint8_t *p, uint32_t index) {
  if (index >= AUDREN_MAX_MIXES) return;
  Audren_Mix *m = &s->mixes[index];
  m->volume = rdf(p);
  m->buffer_count = rd32(p + 0x08);
  m->used = p[0x0C] != 0;
  m->mix_id = rd32(p + 0x10);
  for (uint32_t a = 0; a < AUDREN_MIX_VOLUMES; a++)
    for (uint32_t b = 0; b < AUDREN_MIX_VOLUMES; b++) m->matrix[a][b] = rdf(p + 0x24u + 4u * (a * AUDREN_MIX_VOLUMES + b));
  m->dest_mix_id = rd32(p + 0x924);
  if (m->buffer_count > AUDREN_MIX_VOLUMES) m->buffer_count = AUDREN_MIX_VOLUMES;
}

/* Mix buffers: the final mix owns the first ones, then each used sub-mix
 * in slot order. */
static void assign_mix_buffers(Audren_Renderer *s) {
  uint32_t next = 0;
  for (uint32_t i = 0; i < s->mix_count; i++)
    if (s->mixes[i].used && s->mixes[i].mix_id == FINAL_MIX_ID) next = s->mixes[i].buffer_count;
  for (uint32_t i = 0; i < s->mix_count; i++) {
    Audren_Mix *m = &s->mixes[i];
    if (m->mix_id == FINAL_MIX_ID) {
      m->buffer_offset = 0;
    } else {
      m->buffer_offset = next;
      if (m->used) next += m->buffer_count;
    }
  }
}

static void parse_sink(Audren_Renderer *s, const uint8_t *p, uint32_t index) {
  if (index >= AUDREN_MAX_SINKS) return;
  Audren_Sink *k = &s->sinks[index];
  const uint32_t type = p[0];
  k->used = p[1] != 0;
  if (type != k->type) k->write_offset = 0;
  k->type = type;
  if (type == SINK_DEVICE) {
    k->input_count = rd32(p + 0x120);
    for (uint32_t i = 0; i < 6u; i++) k->inputs[i] = p[0x124u + i];
  } else if (type == SINK_CIRCULAR) {
    k->buffer = rd64(p + 0x20);
    k->buffer_size = rd32(p + 0x28);
    k->input_count = rd32(p + 0x2C);
    for (uint32_t i = 0; i < 6u; i++) k->inputs[i] = p[0x3Cu + i];
  }
  if (k->input_count > 6u) k->input_count = 6u;
}

/* Parses the input update buffer and writes the output one. Returns the
 * output size, or 0 for a malformed input. */
static uint32_t request_update(Audren_Renderer *s, HLE_Context *c, const uint8_t *in, uint32_t in_size, uint8_t *out) {
  if (in_size < HEADER_BYTES) return 0;
  const uint32_t revision = rd32(in + H_REVISION);
  const uint32_t behavior_sz = rd32(in + H_BEHAVIOR), mempools_sz = rd32(in + H_MEMPOOLS);
  const uint32_t voices_sz = rd32(in + H_VOICES), channels_sz = rd32(in + H_CHANNELS);
  const uint32_t effects_sz = rd32(in + H_EFFECTS), mixes_sz = rd32(in + H_MIXES), sinks_sz = rd32(in + H_SINKS);
  const uint32_t perf_sz = rd32(in + H_PERF);
  const uint64_t named = (uint64_t)HEADER_BYTES + behavior_sz + mempools_sz + voices_sz + channels_sz + effects_sz +
                         mixes_sz + sinks_sz + perf_sz;
  uint32_t total = rd32(in + H_TOTAL);
  if (total > in_size) total = in_size;
  if (named + rd32(in + H_SPLITTERS) > in_size) return 0;
  const uint32_t splitters = rd32(in + H_SPLITTERS); /* skipped */
  const uint32_t mempool_count = mempools_sz / MEMPOOL_IN_BYTES;
  const uint32_t voice_count = voices_sz / VOICE_IN_BYTES;
  const uint32_t channel_count = channels_sz / CHANNEL_IN_BYTES;
  const uint32_t sink_count = sinks_sz / SINK_IN_BYTES;
  const uint32_t effect_count = s->effect_count;
  if (!s->logged_layout) {
    s->logged_layout = true;
    log_info("[audren] renderer revision %u (tag %08x)", revision_number(revision), revision);
    log_debug("[audren] update: revision %u, %u effects in %u bytes, %u voices, total %u (named %llu)",
              revision_number(revision), effect_count, effects_sz, voice_count, total, (unsigned long long)named);
  }
  uint32_t at = HEADER_BYTES + behavior_sz;
  /* Output layout. */
  memset(out, 0, AUDREN_IO_BYTES);
  const bool render_info = revision_number(revision) >= REVISION_WITH_RENDER_INFO;
  const uint32_t effect_out_bytes = revision_number(revision) >= REVISION_EFFECT_OUT_V2 ? EFFECT_OUT_BYTES_V2 : EFFECT_OUT_BYTES;
  const uint64_t out_total = (uint64_t)HEADER_BYTES + (uint64_t)mempool_count * MEMPOOL_OUT_BYTES +
                             (uint64_t)voice_count * VOICE_OUT_BYTES + (uint64_t)effect_count * effect_out_bytes +
                             (uint64_t)sink_count * SINK_OUT_BYTES + PERF_OUT_BYTES + BEHAVIOR_OUT_BYTES +
                             (render_info ? RENDER_INFO_OUT_BYTES : 0u);
  if (out_total > AUDREN_IO_BYTES) return 0;
  uint32_t o = HEADER_BYTES;
  /* Memory pools: attach / detach requests complete at once. */
  for (uint32_t i = 0; i < mempool_count; i++, at += MEMPOOL_IN_BYTES, o += MEMPOOL_OUT_BYTES) {
    const uint32_t state = rd32(in + at + 0x10);
    if (state == MEMPOOL_REQUEST_ATTACH) wr32(out + o, MEMPOOL_ATTACHED);
    else if (state == MEMPOOL_REQUEST_DETACH) wr32(out + o, MEMPOOL_DETACHED);
  }
  /* Voice channel resources: mix volumes. */
  for (uint32_t i = 0; i < channel_count; i++, at += CHANNEL_IN_BYTES) {
    const uint32_t id = rd32(in + at);
    if (id >= AUDREN_MAX_CHANNELS) continue;
    for (uint32_t b = 0; b < AUDREN_MIX_VOLUMES; b++) s->channel_mix[id][b] = rdf(in + at + 4u + 4u * b);
    const bool in_use = in[at + CHANNEL_IN_USE] != 0;
    if (in_use && !s->channel_in_use[id]) /* no ramp up from silence */
      memcpy(s->channel_mix_previous[id], s->channel_mix[id], sizeof(s->channel_mix_previous[id]));
    s->channel_in_use[id] = in_use;
  }
  /* Voices. */
  for (uint32_t i = 0; i < voice_count; i++, at += VOICE_IN_BYTES) parse_voice(s, c, in + at, i);
  log_voices(s);
  for (uint32_t i = 0; i < voice_count; i++, o += VOICE_OUT_BYTES) {
    if (i >= AUDREN_MAX_VOICES) continue;
    Audren_Voice *v = &s->voices[i];
    wr64(out + o, v->played);
    wr32(out + o + 8u, v->consumed);
  }
  /* Effects: each reports the usage state a renderer would - Enabled
   * while the client enables it, Disabled once it does not - since clients
   * free an effect's buffers only after seeing it Disabled (Animal
   * Crossing waits on every effect it switches off); the ones applied
   * (§14) take their parameters here. */
  const uint32_t effect_in_bytes = effect_count ? effects_sz / effect_count : 0u;
  for (uint32_t i = 0; i < effect_count; i++, o += effect_out_bytes) {
    const uint64_t e = (uint64_t)at + (uint64_t)i * effect_in_bytes;
    const bool enabled = effect_in_bytes > EFFECT_IN_ENABLED && e + EFFECT_IN_ENABLED < in_size && in[e + EFFECT_IN_ENABLED];
    out[o] = enabled ? EFFECT_STATE_ENABLED : EFFECT_STATE_DISABLED;
    if (enabled && in[e] < FEATURE_EFFECT_TYPES) note_features(s, 1u << in[e]);
    if (i < AUDREN_MAX_EFFECTS && effect_in_bytes >= EFFECT_IN_SPECIFIC + AUX_RETURN_INFO + 8u && e + effect_in_bytes <= in_size) {
      Audren_Effect *fx = &s->effects[i];
      const uint8_t *q = in + e + EFFECT_IN_SPECIFIC;
      fx->type = in[e];
      fx->enabled = enabled;
      fx->mix_id = rd32(in + e + EFFECT_IN_MIX);
      fx->order = (int32_t)rd32(in + e + EFFECT_IN_ORDER);
      if (fx->type == EFFECT_TYPE_DELAY) parse_delay(fx, in + e, q, revision_number(revision));
      if (fx->type == EFFECT_TYPE_BIQUAD) parse_biquad_effect(fx, q, revision_number(revision));
      if (fx->type == EFFECT_TYPE_LIMITER) parse_limiter(fx, in + e, q);
      if (fx->type == EFFECT_TYPE_I3DL2) parse_reverb(fx, in + e, q, revision_number(revision), I3DL2_STATE);
      if (fx->type == EFFECT_TYPE_REVERB) parse_reverb(fx, in + e, q, revision_number(revision), REVERB_STATE);
      if (fx->type == EFFECT_TYPE_BUFFER_MIXER) {
        if (effect_in_bytes >= EFFECT_IN_SPECIFIC + MIXER_PARAM_BYTES) {
          memcpy(fx->inputs, q + MIXER_INPUTS, AUDREN_MIX_VOLUMES);
          memcpy(fx->outputs, q + MIXER_OUTPUTS, AUDREN_MIX_VOLUMES);
          memcpy(fx->mixer_volume, q + MIXER_VOLUMES, sizeof(fx->mixer_volume));
          const uint32_t count = rd32(q + MIXER_COUNT);
          fx->channels = count < AUDREN_MIX_VOLUMES ? count : AUDREN_MIX_VOLUMES;
        } else {
          fx->channels = 0;
        }
      }
      if (fx->type == EFFECT_TYPE_LIMITER && effect_out_bytes == EFFECT_OUT_BYTES_V2) {
        for (uint32_t ch = 0; ch < AUDREN_DELAY_CHANNELS; ch++) {
          memcpy(out + o + LIMITER_RESULT_MAX + 4u * ch, &fx->limiter_max_sample[ch], 4);
          memcpy(out + o + LIMITER_RESULT_MIN_GAIN + 4u * ch, &fx->limiter_min_gain[ch], 4);
        }
      }
      if (fx->type == EFFECT_TYPE_AUX) {
        memcpy(fx->inputs, q + AUX_INPUTS, sizeof(fx->inputs));
        memcpy(fx->outputs, q + AUX_OUTPUTS, sizeof(fx->outputs));
        fx->channels = rd32(q + AUX_CHANNELS);
        if (fx->channels > AUDREN_MIX_VOLUMES) fx->channels = AUDREN_MIX_VOLUMES;
        fx->ring_samples = rd32(q + AUX_RING_SAMPLES);
        fx->send_info = rd64(q + AUX_SEND_INFO);
        fx->return_info = rd64(q + AUX_RETURN_INFO);
      }
    }
    /* A disabled Aux resets the DSP's half of its send and return ring
     * infos (read/write offsets, lost and total counts), as the renderer
     * does; the client's half is its own. */
    if (!enabled && effect_in_bytes >= EFFECT_IN_SPECIFIC + AUX_RETURN_INFO + 8u && in[e] == EFFECT_TYPE_AUX) {
      static const uint8_t zero[AUX_DSP_INFO_RESET_BYTES];
      const uint64_t send_info = rd64(in + e + EFFECT_IN_SPECIFIC + AUX_SEND_INFO);
      const uint64_t return_info = rd64(in + e + EFFECT_IN_SPECIFIC + AUX_RETURN_INFO);
      if (send_info) (void)vmm_write_block(c->vmm, send_info + AUX_DSP_INFO_OFFSET, zero, sizeof(zero));
      if (return_info) (void)vmm_write_block(c->vmm, return_info + AUX_DSP_INFO_OFFSET, zero, sizeof(zero));
    }
    if (i < AUDREN_MAX_EFFECT_LOG && e + 2u < in_size && (s->effect_log[i] != (uint8_t)(in[e] | (in[e + 2u] << 7)))) {
      s->effect_log[i] = (uint8_t)(in[e] | (in[e + 2u] << 7));
      log_debug("[audren] effect %u: type %u new %u enabled %u -> state %u", i, in[e], in[e + 1u], in[e + 2u], out[o]);
    }
  }
  at += effects_sz;
  /* A reverb slot goes back to the pool once its effect is gone. */
  for (uint32_t k = 0; k < AUDREN_REVERBS_PER_RENDERER; k++) {
    const uint32_t owner = s->reverbs[k].owner;
    if (owner && (owner - 1u >= effect_count || owner - 1u >= AUDREN_MAX_EFFECTS || s->effects[owner - 1u].type != s->reverbs[k].kind))
      s->reverbs[k].owner = 0;
  }
  parse_splitters(s, in + at, splitters, revision_number(revision));
  at += splitters;
  /* Mixes (all of them, or only the dirty ones by slot), then sinks. */
  const bool dirty_only = mixes_sz % MIX_IN_BYTES == MIX_DIRTY_HEADER_BYTES;
  const uint32_t mix_records = (mixes_sz - (dirty_only ? MIX_DIRTY_HEADER_BYTES : 0u)) / MIX_IN_BYTES;
  const uint32_t first_mix = at + (dirty_only ? MIX_DIRTY_HEADER_BYTES : 0u);
  if (!dirty_only) s->mix_count = mix_records < AUDREN_MAX_MIXES ? mix_records : AUDREN_MAX_MIXES;
  for (uint32_t i = 0; i < mix_records; i++) {
    const uint8_t *p = in + first_mix + i * MIX_IN_BYTES;
    const uint32_t slot = dirty_only ? rd32(p + 0x10) : i;
    if (slot >= AUDREN_MAX_MIXES) continue;
    parse_mix(s, p, slot);
    if (slot >= s->mix_count) s->mix_count = slot + 1u;
  }
  assign_mix_buffers(s);
  at += mixes_sz;
  for (uint32_t i = 0; i < sink_count; i++, at += SINK_IN_BYTES, o += SINK_OUT_BYTES) {
    parse_sink(s, in + at, i);
    if (i < AUDREN_MAX_SINKS) wr32(out + o, s->sinks[i].write_offset);
  }
  s->sink_count = sink_count;
  o += PERF_OUT_BYTES + BEHAVIOR_OUT_BYTES;
  if (render_info) {
    wr64(out + o, s->frames_rendered);
    o += RENDER_INFO_OUT_BYTES;
  }
  /* Header. */
  wr32(out + H_REVISION, revision);
  wr32(out + H_BEHAVIOR, BEHAVIOR_OUT_BYTES);
  wr32(out + H_MEMPOOLS, mempool_count * MEMPOOL_OUT_BYTES);
  wr32(out + H_VOICES, voice_count * VOICE_OUT_BYTES);
  wr32(out + H_EFFECTS, effect_count * effect_out_bytes);
  wr32(out + H_SINKS, sink_count * SINK_OUT_BYTES);
  wr32(out + H_PERF, PERF_OUT_BYTES);
  if (render_info) wr32(out + H_RENDER_INFO, RENDER_INFO_OUT_BYTES);
  wr32(out + H_TOTAL, o);
  return o;
}

/* ------------------------------------------------------------------ */
/* IAudioRendererManager.                                              */
/* ------------------------------------------------------------------ */

/* AudioRendererParameter: {sample_rate, sample_count, mix_buffer_count,
 * submix_count, voice_count, sink_count, effect_count, ...,
 * revision @0x30}. */
#define PARAM_REVISION 0x30u

static uint64_t work_buffer_size(const IPC_Request *req) {
  uint32_t mix_buffers = 0, voices = 0, sinks = 0, effects = 0, submixes = 0;
  (void)ipc_request_read_u32(req, 0x08, &mix_buffers);
  (void)ipc_request_read_u32(req, 0x0C, &submixes);
  (void)ipc_request_read_u32(req, 0x10, &voices);
  (void)ipc_request_read_u32(req, 0x14, &sinks);
  (void)ipc_request_read_u32(req, 0x18, &effects);
  const uint64_t size = 0x10000u + (uint64_t)voices * 0x400u + (uint64_t)mix_buffers * 0x1000u +
                        (uint64_t)(submixes + 1u) * 0x1000u + (uint64_t)sinks * 0x400u + (uint64_t)effects * 0x2000u;
  return (size + WORK_BUFFER_ALIGN - 1u) & ~(uint64_t)(WORK_BUFFER_ALIGN - 1u);
}

static HLE_ServiceResult cmd_open(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  Audren_State *state = state_of(self);
  uint32_t index = 0;
  while (index < AUDREN_MAX_RENDERERS && state->renderers[index].open) index++;
  if (index == AUDREN_MAX_RENDERERS) return HLE_RESULT_RESOURCE_EXHAUSTED;
  Audren_Renderer *s = &state->renderers[index];
  uint32_t rate = 0, count = 0, mix_buffers = 0, voices = 0, sinks = 0, effects = 0, revision = 0;
  (void)ipc_request_read_u32(req, 0x00, &rate);
  (void)ipc_request_read_u32(req, 0x04, &count);
  (void)ipc_request_read_u32(req, 0x08, &mix_buffers);
  (void)ipc_request_read_u32(req, 0x10, &voices);
  (void)ipc_request_read_u32(req, 0x14, &sinks);
  (void)ipc_request_read_u32(req, 0x18, &effects);
  (void)ipc_request_read_u32(req, PARAM_REVISION, &revision);
  s->open = true;
  s->started = false;
  s->revision = revision;
  for (uint32_t k = 0; k < AUDREN_REVERBS_PER_RENDERER; k++) s->reverbs[k].owner = 0;
  s->reverb_pool_full_logged = false;
  s->sample_rate = rate ? rate : AUDREN_SAMPLE_RATE;
  s->sample_count = count ? count : render_samples_of(s->sample_rate);
  if ((s->sample_rate != AUDREN_SAMPLE_RATE && s->sample_rate != AUDREN_LOW_SAMPLE_RATE) ||
      s->sample_count != render_samples_of(s->sample_rate))
    log_gap(LOG_GAP_AUDIO_RATE, "the game mixes at %u Hz in frames of %u samples: its sound may be broken up or at the wrong pitch",
            s->sample_rate, s->sample_count);
  memset(s->output, 0, sizeof(s->output));
  memset(s->upsample_history, 0, sizeof(s->upsample_history));
  s->mix_buffer_count = mix_buffers;
  s->voice_count = voices < AUDREN_MAX_VOICES ? voices : AUDREN_MAX_VOICES;
  s->sink_count = 0;
  s->effect_count = effects;
  s->rendering_time_limit = 100;
  s->frames_rendered = 0;
  /* A reopened session's event starts clear, not left signalled by the last one. */
  if (s->system_event) s->system_event->signaled = false;
  memset(s->voices, 0, sizeof(s->voices));
  memset(s->mixes, 0, sizeof(s->mixes));
  memset(s->sinks, 0, sizeof(s->sinks));
  memset(s->channel_mix, 0, sizeof(s->channel_mix));
  memset(s->channel_mix_previous, 0, sizeof(s->channel_mix_previous));
  memset(s->channel_in_use, 0, sizeof(s->channel_in_use));
  memset(s->channel_used_this_frame, 0, sizeof(s->channel_used_this_frame));
  s->mix_count = 0;
  (void)ipc_response_push_object(res, &state->renderer, index);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_work_size(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                       IPC_Response *res) {
  (void)c;
  (void)self;
  (void)ipc_response_push_u64(res, work_buffer_size(req));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_device(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->device, 0);
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* IAudioRenderer.                                                     */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_sample_rate(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                         IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u32(res, renderer_of(self)->sample_rate);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_sample_count(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u32(res, renderer_of(self)->sample_count);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_mix_buffer_count(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u32(res, renderer_of(self)->mix_buffer_count);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_state(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u32(res, renderer_of(self)->started ? RENDERER_STATE_STARTED : RENDERER_STATE_STOPPED);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_update(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)res;
  Audren_State *state = state_of(self);
  const uint64_t n = service_read_in(c, req, 0, state->in_buffer, AUDREN_IO_BYTES);
  const uint32_t out = request_update(renderer_of(self), c, state->in_buffer, (uint32_t)n, state->out_buffer);
  if (!out) return HLE_RESULT_INVALID_ENUM_VALUE;
  (void)service_write_out(c, req, 0, state->out_buffer, out);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_start(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)req;
  (void)res;
  Audren_Renderer *s = renderer_of(self);
  if (!s->started) {
    s->started = true;
    s->last_ticks = c->scheduler ? c->scheduler->ticks : 0;
    s->tick_remainder = 0;
    log_info("[audren] a renderer started");
  }
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_stop(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)req;
  (void)res;
  renderer_of(self)->started = false;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_system_event(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)req;
  return service_push_event(c, res, &renderer_of(self)->system_event);
}

static HLE_ServiceResult cmd_set_time_limit(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)c;
  (void)res;
  uint32_t limit = 0;
  (void)ipc_request_read_u32(req, 0, &limit);
  renderer_of(self)->rendering_time_limit = limit;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_time_limit(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u32(res, renderer_of(self)->rendering_time_limit);
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* IAudioDevice.                                                       */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_list_devices(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)self;
  const IPC_Buffer *buf = service_out_buffer(req, 0);
  uint32_t written = 0;
  if (buf) {
    for (uint32_t i = 0; i < DEVICE_NAME_COUNT && (uint64_t)(i + 1u) * DEVICE_NAME_BYTES <= buf->size; i++) {
      char name[DEVICE_NAME_BYTES];
      memset(name, 0, sizeof(name));
      strncpy(name, k_device_names[i], sizeof(name) - 1u);
      if (!error_is_ok(vmm_write_block(c->vmm, buf->gva + (uint64_t)i * DEVICE_NAME_BYTES, name, sizeof(name)))) break;
      written++;
    }
  }
  (void)ipc_response_push_u32(res, written);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_active_device(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)self;
  (void)res;
  char name[DEVICE_NAME_BYTES];
  memset(name, 0, sizeof(name));
  strncpy(name, k_device_names[0], sizeof(name) - 1u);
  (void)service_write_out(c, req, 0, name, sizeof(name));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_volume(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                        IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  const float one = 1.0f;
  uint32_t bits;
  memcpy(&bits, &one, 4);
  (void)ipc_response_push_u32(res, bits);
  return HLE_RESULT_SUCCESS;
}

/* The device events start signalled: the output device has just become
 * active (Animal Crossing's audio worker resets the output event and
 * waits for that first change before its main thread may go on). */
static HLE_ServiceResult cmd_device_event(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)req;
  Kernel_Event **slot = &state_of(self)->device_event;
  const bool fresh = *slot == NULL;
  const HLE_ServiceResult result = service_push_event(c, res, slot);
  if (result == HLE_RESULT_SUCCESS && fresh) hle_signal_event(c, *slot);
  return result;
}

static HLE_ServiceResult cmd_channel_count(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)ipc_response_push_u32(res, 2);
  return HLE_RESULT_SUCCESS;
}

static const Service_Command k_manager_commands[] = {
    {0, cmd_open, "OpenAudioRenderer"},
    {1, cmd_work_size, "GetWorkBufferSize"},
    {2, cmd_device, "GetAudioDeviceService"},
    {3, cmd_open, "OpenAudioRendererForManualExecution"},
    {4, cmd_device, "GetAudioDeviceServiceWithRevisionInfo"},
};

static const Service_Command k_renderer_commands[] = {
    {0, cmd_sample_rate, "GetSampleRate"},
    {1, cmd_sample_count, "GetSampleCount"},
    {2, cmd_mix_buffer_count, "GetMixBufferCount"},
    {3, cmd_state, "GetState"},
    {4, cmd_update, "RequestUpdate"},
    {5, cmd_start, "Start"},
    {6, cmd_stop, "Stop"},
    {7, cmd_system_event, "QuerySystemEvent"},
    {8, cmd_set_time_limit, "SetRenderingTimeLimit"},
    {9, cmd_get_time_limit, "GetRenderingTimeLimit"},
    {10, cmd_update, "RequestUpdateAuto"},
    {11, service_cmd_ok, "ExecuteAudioRendererRendering"},
    {12, service_cmd_ok, "SetVoiceDropParameter"},
    {13, cmd_get_volume, "GetVoiceDropParameter"},
};

static const Service_Command k_device_commands[] = {
    {0, cmd_list_devices, "ListAudioDeviceName"},
    {1, service_cmd_ok, "SetAudioDeviceOutputVolume"},
    {2, cmd_get_volume, "GetAudioDeviceOutputVolume"},
    {3, cmd_active_device, "GetActiveAudioDeviceName"},
    {4, cmd_device_event, "QueryAudioDeviceSystemEvent"},
    {5, cmd_channel_count, "GetActiveChannelCount"},
    {6, cmd_list_devices, "ListAudioDeviceNameAuto"},
    {7, service_cmd_ok, "SetAudioDeviceOutputVolumeAuto"},
    {8, cmd_get_volume, "GetAudioDeviceOutputVolumeAuto"},
    {10, cmd_active_device, "GetActiveAudioDeviceNameAuto"},
    {11, cmd_device_event, "QueryAudioDeviceInputEvent"},
    {12, cmd_device_event, "QueryAudioDeviceOutputEvent"},
    {13, cmd_active_device, "GetActiveAudioOutputDeviceName"},
    {14, cmd_list_devices, "ListAudioOutputDeviceName"},
};

/* A closed IAudioRenderer frees its session for the next OpenAudioRenderer. */
static void renderer_closed(void *service_state, uint64_t index) {
  Audren_State *s = (Audren_State *)service_state;
  if (index >= AUDREN_MAX_RENDERERS) return;
  s->renderers[index].open = false;
  s->renderers[index].started = false;
}

void audren_init(Audren_State *s) {
  memset(s, 0, sizeof(*s));
  s->manager = SERVICE_INTERFACE("audren:u", k_manager_commands, 0, s);
  s->renderer = SERVICE_INTERFACE("IAudioRenderer", k_renderer_commands, 0, s);
  s->renderer.on_close = renderer_closed;
  s->device = SERVICE_INTERFACE("IAudioDevice", k_device_commands, 0, s);
}

Error audren_register(Audren_State *s, SM_Registry *registry) { return sm_registry_add(registry, "audren:u", &s->manager); }

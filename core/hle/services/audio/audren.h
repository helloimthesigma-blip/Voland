/**
 * audren:u - the audio renderer (§14): what libnx's audrv, SDL2 ports and
 * every NintendoSDK title play sound through. The guest describes voices
 * (PCM or DSP-ADPCM wave buffers in its memory), mixes and sinks in an
 * update buffer each frame (RequestUpdate); the renderer mixes 5ms frames
 * (240 samples at 48kHz) on virtual time and the device sink's channels
 * go to the §14 ring, like audout.
 *
 *   IAudioRendererManager: 0 OpenAudioRenderer, 1 GetWorkBufferSize,
 *     2 GetAudioDeviceService, 4 GetAudioDeviceServiceWithRevisionInfo.
 *   IAudioRenderer: 0 GetSampleRate, 1 GetSampleCount, 2 GetMixBuffer-
 *     Count, 3 GetState, 4/10 RequestUpdate(Auto), 5 Start, 6 Stop,
 *     7 QuerySystemEvent, 8/9 Set/GetRenderingTimeLimit.
 *   IAudioDevice: device names, volume, active channel count, events.
 *
 * Update buffer layouts follow the renderer revisions libnx documents
 * (REV1-REV6 "AudioRendererUpdateDataHeader" + per-section records);
 * section sizes come from the header, so later revisions whose records
 * keep these prefixes parse too (splitters are skipped by size). Mixing:
 * linear-interpolation resampling (sample rate x pitch), voice volume,
 * per-channel mix volumes into the destination mix, sub-mix matrices,
 * the final mix volume; device sinks feed the ring (stereo, 5.1
 * downmixed), circular-buffer sinks write PCM16 to guest memory. Effects
 * and biquad filters are accepted and not applied.
 */
#ifndef SWITCH_HLE_SERVICES_AUDIO_AUDREN_H
#define SWITCH_HLE_SERVICES_AUDIO_AUDREN_H

#include <stdbool.h>
#include <stdint.h>

#include "hle/kernel/event.h"
#include "hle/kernel/ipc.h"
#include "hle/services/sm/sm.h"

#define AUDREN_SAMPLE_RATE 48000u
#define AUDREN_FRAME_SAMPLES 240u            /* 5ms at 48kHz */
#define AUDREN_TICKS_PER_FRAME 96000u        /* 19.2MHz * 5ms */
/* The console's other rate: a renderer opened at 32 kHz mixes frames of
 * 160 samples; its device output is raised to 48 kHz, 3 samples for 2. */
#define AUDREN_LOW_SAMPLE_RATE 32000u
#define AUDREN_LOW_FRAME_SAMPLES 160u        /* 5ms at 32kHz */
#define AUDREN_UPSAMPLE_TAPS 32u
#define AUDREN_MAX_VOICES 256u
#define AUDREN_MAX_CHANNELS 256u             /* voice channel resources */
#define AUDREN_MAX_MIXES 64u
#define AUDREN_MAX_MIX_BUFFERS 128u
#define AUDREN_MAX_SINKS 8u
#define AUDREN_MAX_MEMPOOLS 1100u
#define AUDREN_VOICE_CHANNELS 6u
#define AUDREN_VOICE_BIQUADS 2u
#define AUDREN_WAVEBUFS 4u
#define AUDREN_MIX_VOLUMES 24u
#define AUDREN_CACHE_SAMPLES 512u            /* per-voice decoded sample cache */
#define AUDREN_IO_BYTES (1024u * 1024u)       /* update buffers */
#define AUDREN_MAX_FRAMES_PER_UPDATE 20u      /* catch-up limit (100ms) */
#define AUDREN_MAX_SPLITTERS 128u
#define AUDREN_MAX_SPLITTER_DESTS 512u
#define AUDREN_SPLITTER_DESTS_PER_INFO 64u
#define AUDREN_NO_SPLITTER 0xFFFFFFFFu
#define AUDREN_MAX_EFFECTS 64u
#define AUDREN_DELAY_CHANNELS 6u
#define AUDREN_BIQUAD_LOG 8u
#define AUDREN_REVERBS_PER_RENDERER 2u
#define AUDREN_I3DL2_LINES 14u            /* 4 network lines, 2 x 4 all-passes, centre, early */
#define AUDREN_I3DL2_SAMPLES 50268u       /* all of them at 48 kHz, each one sample over */
#define AUDREN_I3DL2_TAPS 20u
#define AUDREN_REVERB_TAPS 10u          /* the plain reverb's early taps */
#define AUDREN_I3DL2_PARAMS 0x4Cu

/* Splitters (§14): a voice with no destination mix of its own sends each
 * channel to a list of destinations, each a mix and its 24 volumes;
 * volumes ramp from the previous frame's to these across a frame. */
typedef struct Audren_SplitterDest {
  bool in_use;
  bool used_this_frame;
  uint32_t mix_id;
  float volume[AUDREN_MIX_VOLUMES];
  float previous[AUDREN_MIX_VOLUMES];
} Audren_SplitterDest;

/* Effects (§14). Applied: Aux - the game's own DSP on the CPU: each frame
 * a mix's chosen buffers go to its send ring and come back, replaced,
 * from its return ring (s32 samples at 16-bit scale). */
typedef struct Audren_Effect {
  uint8_t type;
  bool enabled;
  uint32_t mix_id;
  int32_t order;          /* process order within its mix */
  uint32_t channels;
  int8_t inputs[AUDREN_MIX_VOLUMES];
  int8_t outputs[AUDREN_MIX_VOLUMES];
  uint32_t ring_samples;  /* each ring's capacity */
  uint64_t send_info;     /* 0x40-byte CPU half, 0x40-byte DSP half, then the ring */
  uint64_t return_info;
  /* Delay: its lines live in the game's work buffer for the effect (f32,
   * one line after another); the rest of its state here. */
  uint64_t workbuffer;
  uint64_t workbuffer_size;
  bool needs_init;        /* new: lines cleared and sized at its next enabled frame */
  uint32_t line_length;   /* samples */
  uint32_t line_pos;
  float delay_lowpass[AUDREN_DELAY_CHANNELS];
  float delay_in_gain, delay_feedback, delay_wet, delay_dry, delay_spread, delay_lowpass_amount;
  uint32_t delay_time_ms;
  float delay_rate;       /* Hz */
  /* Biquad filter: one filter, the same on every channel. */
  bool biquad_active;     /* channels and a usable parameter state */
  float biquad_b[3];
  float biquad_a[2];      /* as the game gives them: added, already negated */
  float biquad_z[AUDREN_DELAY_CHANNELS][2];
  /* Light limiter: lookahead lines in the work buffer like the delay's. */
  float limiter_attack, limiter_release, limiter_threshold, limiter_in_gain, limiter_out_gain;
  uint32_t limiter_lookahead;     /* samples of delay */
  uint32_t limiter_lookahead_max;
  bool limiter_statistics;
  bool limiter_statistics_reset;
  float limiter_average[AUDREN_DELAY_CHANNELS];
  float limiter_gain[AUDREN_DELAY_CHANNELS];
  float limiter_max_sample[AUDREN_DELAY_CHANNELS];  /* statistics (revision 9 on) */
  float limiter_min_gain[AUDREN_DELAY_CHANNELS];
  /* Buffer mixer: inputs[i] x mixer_volume[i] added into outputs[i], for i < channels. */
  float mixer_volume[AUDREN_MIX_VOLUMES];
  /* I3DL2 or plain reverb: its parameters as sent, and as last applied. */
  uint8_t i3dl2_params[AUDREN_I3DL2_PARAMS];
  uint8_t i3dl2_applied[AUDREN_I3DL2_PARAMS];
} Audren_Effect;

/* A delay line inside a reverb's sample block. */
typedef struct Audren_DelayLine {
  uint32_t offset;
  uint32_t capacity;
  uint32_t pos;    /* the next write */
  uint32_t delay;  /* 1..capacity */
} Audren_DelayLine;

/* An I3DL2 reverb's state: lines, filters and the coefficients from its
 * parameters. Host-side, since its 20 early taps and network read lines
 * sample by sample. */
/* A host reverb slot: an I3DL2 reverb, or a plain reverb (fewer, shorter
 * lines in the same sample pool; kind says which). */
typedef struct Audren_Reverb {
  uint32_t owner;  /* effect index + 1; 0: free */
  uint8_t kind;    /* the owner's effect type */
  Audren_DelayLine lines[AUDREN_I3DL2_LINES];
  float lowpass, lowpass_feedback, lowpass_input;
  float shelf[4], c0[4], c1[4], c2[4];
  float early_gain, late_gain, allpass_gain, dry;
  uint32_t early_to_late;
  uint32_t taps[AUDREN_I3DL2_TAPS];
  float tap_gain[AUDREN_REVERB_TAPS];  /* plain reverb */
  float wet, base;                     /* plain reverb */
  float samples[AUDREN_I3DL2_SAMPLES];
} Audren_Reverb;

typedef struct Audren_Splitter {
  uint32_t dest_count;
  uint32_t dests[AUDREN_SPLITTER_DESTS_PER_INFO];
} Audren_Splitter;

typedef struct Audren_WaveBuf {
  uint64_t address;
  uint64_t size;
  int32_t start;
  int32_t end;
  bool looping;
  bool end_of_stream;
  uint64_t context_address;
  uint64_t context_size;
} Audren_WaveBuf;

typedef struct Audren_Voice {
  bool used;
  uint32_t state;          /* 0 started, 1 stopped, 2 paused */
  uint32_t format;
  uint32_t sample_rate;
  float pitch;
  float volume;
  float previous_volume;   /* last frame's: a change ramps across the next frame */
  bool volume_primed;      /* false: the next frame starts at its volume (no fade-in) */
  uint32_t channel_count;
  uint32_t channel_ids[AUDREN_VOICE_CHANNELS];
  uint32_t dest_mix_id;
  uint32_t splitter_id;    /* AUDREN_NO_SPLITTER: none */
  uint64_t extra_params;   /* ADPCM coefficients */
  uint64_t extra_params_size;
  Audren_WaveBuf wavebufs[AUDREN_WAVEBUFS];
  /* renderer-side progress */
  uint32_t ring;           /* wave buffer being played */
  uint32_t pending;        /* valid buffers from `ring` on */
  int64_t position;        /* sample index in the current buffer */
  bool buffer_started;
  uint32_t consumed;       /* wave buffers finished (cumulative) */
  uint32_t used_log; /* queue-end mismatches logged (diagnostics) */
  uint64_t played;
  float frac;
  float cur[AUDREN_VOICE_CHANNELS];
  float next[AUDREN_VOICE_CHANNELS];
  bool primed;
  /* Voice biquad filters: two in series after resampling, before the
   * volume; coefficients from Q14, state per channel (z1, z2). */
  bool biquad_enabled[AUDREN_VOICE_BIQUADS];
  float biquad_b[AUDREN_VOICE_BIQUADS][3];
  float biquad_a[AUDREN_VOICE_BIQUADS][2];
  float biquad_z[AUDREN_VOICE_BIQUADS][AUDREN_VOICE_CHANNELS][2];
  /* ADPCM decoder */
  int16_t adpcm_coefs[16];
  int32_t hist1, hist2;
  uint32_t adpcm_scale;
  /* decoded-sample cache for the current buffer */
  int64_t cache_start, cache_count;
  float cache[AUDREN_CACHE_SAMPLES];
} Audren_Voice;

typedef struct Audren_Mix {
  bool used;
  float volume;
  uint32_t buffer_count;
  uint32_t mix_id;
  uint32_t dest_mix_id;
  uint32_t buffer_offset;
  float matrix[AUDREN_MIX_VOLUMES][AUDREN_MIX_VOLUMES];
} Audren_Mix;

typedef struct Audren_Sink {
  bool used;
  uint32_t type;           /* 1 device, 2 circular buffer */
  uint32_t input_count;
  uint8_t inputs[6];
  uint64_t buffer;         /* circular buffer sink */
  uint32_t buffer_size;
  uint32_t write_offset;
} Audren_Sink;

#define AUDREN_MAX_EFFECT_LOG 64u
#define AUDREN_MAX_RENDERERS 2u /* open at once: a game's mixer plus a movie player's (Hollow Knight) */

/* One IAudioRenderer session: its own voices, mixes, sinks and clock. */
typedef struct Audren_Renderer {
  bool open;
  bool started;
  bool logged_layout;     /* diagnostics: the first update's layout was logged */
  bool device_output;     /* the frame just rendered fed a device sink (output holds it) */
  uint8_t effect_log[64]; /* diagnostics: last logged type|enabled per effect */
  uint64_t biquad_logged[AUDREN_BIQUAD_LOG]; /* diagnostics: voice biquad coefficient sets already logged */
  uint32_t biquad_log_count;
  uint32_t features_seen;  /* diagnostics: AUDREN_FEATURE_* bits logged so far */
  uint32_t revision;
  uint32_t sample_rate;
  uint32_t sample_count;
  uint32_t mix_buffer_count;
  uint32_t voice_count;
  uint32_t sink_count;
  uint32_t effect_count;
  uint32_t rendering_time_limit;
  Kernel_Event *system_event;
  uint64_t last_ticks;
  uint64_t tick_remainder;
  uint64_t frames_rendered;
  float channel_mix[AUDREN_MAX_CHANNELS][AUDREN_MIX_VOLUMES];
  float channel_mix_previous[AUDREN_MAX_CHANNELS][AUDREN_MIX_VOLUMES]; /* ramps, as the voice volume */
  bool channel_in_use[AUDREN_MAX_CHANNELS];
  bool channel_used_this_frame[AUDREN_MAX_CHANNELS];
  Audren_Voice voices[AUDREN_MAX_VOICES];
  Audren_Mix mixes[AUDREN_MAX_MIXES];
  uint32_t mix_count;
  Audren_Sink sinks[AUDREN_MAX_SINKS];
  float mix_buffers[AUDREN_MAX_MIX_BUFFERS][AUDREN_FRAME_SAMPLES];
  float output[AUDREN_FRAME_SAMPLES * 2u];
  float upsample_history[(AUDREN_UPSAMPLE_TAPS - 1u) * 2u]; /* 32 kHz: the device output's last samples */
  Audren_Splitter splitters[AUDREN_MAX_SPLITTERS];
  Audren_SplitterDest splitter_dests[AUDREN_MAX_SPLITTER_DESTS];
  Audren_Effect effects[AUDREN_MAX_EFFECTS];
  Audren_Reverb reverbs[AUDREN_REVERBS_PER_RENDERER];
  bool reverb_pool_full_logged;
} Audren_Renderer;

typedef struct Audren_State {
  Service_Interface manager;
  Service_Interface renderer; /* objects carry their index into renderers */
  Service_Interface device;
  Kernel_Event *device_event;
  Audren_Renderer renderers[AUDREN_MAX_RENDERERS];
  float device_mix[AUDREN_MAX_FRAMES_PER_UPDATE][AUDREN_FRAME_SAMPLES * 2u]; /* the renderers' device frames, summed */
  uint64_t clip_window_samples; /* diagnostics: samples sent, and of them clipped, since the last report */
  uint64_t clip_window_clipped;
  uint8_t in_buffer[AUDREN_IO_BYTES]; /* RequestUpdate's buffers (one update at a time) */
  uint8_t out_buffer[AUDREN_IO_BYTES];
} Audren_State;

void audren_init(Audren_State *state);
Error audren_register(Audren_State *state, SM_Registry *registry);
/* Renders the frames due by `now_ticks` and signals the frame event. */
void audren_update(Audren_State *state, HLE_Context *context, uint64_t now_ticks);

/* A session is open and started: the renderer's mix stream is live
 * (audio_ring_mix_flush, §14). */
bool audren_live(const Audren_State *state);
/* Tick of the next frame (SCHEDULER_WAIT_FOREVER-like UINT64_MAX when
 * stopped): lets the scheduler wake threads waiting on the event. */
uint64_t audren_next_wake(const Audren_State *state);

#endif /* SWITCH_HLE_SERVICES_AUDIO_AUDREN_H */

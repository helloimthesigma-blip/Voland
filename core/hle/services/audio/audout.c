#include "hle/services/audio/audout.h"
#include "common/log.h"

#include "audio/audio_ring.h"
#include "hle/kernel/scheduler.h"
#include "hle/services/service_util.h"

#define AUDOUT_DEVICE_NAME "DeviceOut"
#define AUDOUT_NAME_BYTES 0x100u
#define AUDOUT_BUFFER_STRUCT_BYTES 0x28u
#define PCM_SCALE (1.0f / 32768.0f)

static Audout_State *state_of(Service_Object *self) { return (Audout_State *)self->interface->service_state; }
static Audout_Session *session_of(Service_Object *self) { return &state_of(self)->sessions[self->state]; }

/* ------------------------------------------------------------------ */
/* Playback.                                                           */
/* ------------------------------------------------------------------ */

static void release_head(Audout_Session *s, HLE_Context *c) {
  const Audout_Buffer *b = &s->queue[s->queue_head];
  if (s->released_count < AUDOUT_MAX_BUFFERS) s->released[s->released_count++] = b->tag;
  s->queue_head = (s->queue_head + 1u) % AUDOUT_MAX_BUFFERS;
  s->queue_count--;
  if (s->buffer_event) hle_signal_event(c, s->buffer_event);
}

/* Six channels as two: the centre and the back ones at -3 dB beside the
 * front ones, the low-frequency channel left out - as the audio renderer
 * mixes its six-channel device down (audren.c). The ring cuts a sum past
 * full scale. */
#define DOWNMIX_GAIN 0.7071f
enum { SURROUND_FRONT_LEFT, SURROUND_FRONT_RIGHT, SURROUND_CENTRE, SURROUND_LOW, SURROUND_BACK_LEFT, SURROUND_BACK_RIGHT };
static void add_surround(Audout_State *state, float volume, float *out, uint64_t frames) {
  for (uint64_t i = 0; i < frames; i++) {
    const int16_t *in = state->pcm + i * AUDOUT_SURROUND_CHANNELS;
    const float centre = (float)in[SURROUND_CENTRE] * DOWNMIX_GAIN;
    const float left = (float)in[SURROUND_FRONT_LEFT] + centre + (float)in[SURROUND_BACK_LEFT] * DOWNMIX_GAIN;
    const float right = (float)in[SURROUND_FRONT_RIGHT] + centre + (float)in[SURROUND_BACK_RIGHT] * DOWNMIX_GAIN;
    out[i * 2u] += left * PCM_SCALE * volume;
    out[i * 2u + 1u] += right * PCM_SCALE * volume;
  }
  for (uint64_t i = 0; i < frames * AUDOUT_SURROUND_CHANNELS && !state->surround_heard; i++) {
    if (!state->pcm[i]) continue;
    state->surround_heard = true;
    log_info("[audout] the first sound on six channels (channel %llu)", (unsigned long long)(i % AUDOUT_SURROUND_CHANNELS));
  }
}

/* Adds the output's next `frames` frames (at most AUDOUT_CHUNK_FRAMES) to
 * `out`; nothing once its queue runs dry: silence. */
static void add_session(Audout_State *state, Audout_Session *s, HLE_Context *c, float *out, uint64_t frames) {
  const uint64_t late = s->late_frames < frames ? s->late_frames : frames;
  s->late_frames -= late;
  frames -= late;
  out += late * AUDOUT_STEREO_CHANNELS;
  const uint32_t frame_bytes = s->channels * (uint32_t)sizeof(int16_t);
  while (frames > 0 && s->queue_count > 0) {
    Audout_Buffer *b = &s->queue[s->queue_head];
    const uint64_t left = (b->size - b->consumed) / frame_bytes;
    if (left == 0) {
      release_head(s, c);
      continue;
    }
    const uint64_t n = frames < left ? frames : left;
    if (!error_is_ok(vmm_read_block(c->vmm, b->data + b->consumed, state->pcm, n * frame_bytes))) {
      release_head(s, c); /* an unreadable buffer is returned, not retried */
      continue;
    }
    if (s->channels == AUDOUT_SURROUND_CHANNELS) {
      add_surround(state, s->volume, out, n);
    } else {
      for (uint64_t i = 0; i < n * AUDOUT_STEREO_CHANNELS; i++) out[i] += (float)state->pcm[i] * PCM_SCALE * s->volume;
    }
    b->consumed += n * frame_bytes;
    s->played_frames += n;
    frames -= n;
    out += n * AUDOUT_STEREO_CHANNELS;
    if (b->consumed + frame_bytes > b->size) release_head(s, c);
  }
}

/* What closing an output leaves to do. As at Stop, a thread that waits on
 * its event wakes; the event stays signalled in the game's hands, and the
 * next output in this place gets one of its own. */
static void finish_closed(Audout_State *state, HLE_Context *c) {
  for (uint32_t i = 0; i < AUDOUT_SESSIONS; i++) {
    Audout_Session *s = &state->sessions[i];
    if (!s->closing) continue;
    if (s->buffer_event) {
      hle_signal_event(c, s->buffer_event);
      event_release(s->buffer_event);
    }
    memset(s, 0, sizeof(*s));
  }
}

bool audout_live(const Audout_State *state) {
  for (uint32_t i = 0; i < AUDOUT_SESSIONS; i++)
    if (state->sessions[i].started) return true;
  return false;
}

void audout_update(Audout_State *state, HLE_Context *c, uint64_t now_ticks) {
  finish_closed(state, c);
  if (!audout_live(state)) {
    state->last_ticks = now_ticks;
    return;
  }
  const uint64_t elapsed = now_ticks - state->last_ticks + state->tick_remainder;
  state->last_ticks = now_ticks;
  uint64_t frames = elapsed / AUDOUT_TICKS_PER_FRAME;
  state->tick_remainder = elapsed % AUDOUT_TICKS_PER_FRAME;
  if (frames > AUDOUT_MAX_FRAMES_PER_UPDATE) frames = AUDOUT_MAX_FRAMES_PER_UPDATE;
  while (frames > 0) {
    const uint64_t n = frames < AUDOUT_CHUNK_FRAMES ? frames : AUDOUT_CHUNK_FRAMES;
    memset(state->frames, 0, n * AUDOUT_STEREO_CHANNELS * sizeof(state->frames[0]));
    for (uint32_t i = 0; i < AUDOUT_SESSIONS; i++)
      if (state->sessions[i].started) add_session(state, &state->sessions[i], c, state->frames, n);
    /* Silence too: the stream keeps in step with the renderer's (audio_ring_mix). */
    audio_ring_mix(AUDIO_RING_STREAM_AUDOUT, state->frames, (uint32_t)n);
    frames -= n;
  }
}

/* ------------------------------------------------------------------ */
/* IAudioOutManager.                                                   */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_list(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)self;
  char name[AUDOUT_NAME_BYTES];
  memset(name, 0, sizeof(name));
  memcpy(name, AUDOUT_DEVICE_NAME, sizeof(AUDOUT_DEVICE_NAME));
  (void)ipc_response_push_u32(res, service_write_out(c, req, 0, name, sizeof(name)) ? 1u : 0u);
  return HLE_RESULT_SUCCESS;
}

/* {u32 rate, u16 channels, u16 not used, u64 aruid} + name in/out ->
 * {rate, channels, format, state} + IAudioOut. The half that is not used
 * holds what the caller left there: a 2 from libnx, 0xCAFE from the SDK.
 * An output opens with two channels also when 0 or 1 is asked for, and says
 * so; with six for 6; any other count is refused. That is what other
 * emulators do; nobody has looked on a console. */
static HLE_ServiceResult cmd_open(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  Audout_State *state = state_of(self);
  uint32_t rate = 0, channel_word = 0;
  (void)ipc_request_read_u32(req, 0, &rate);
  (void)ipc_request_read_u32(req, 4, &channel_word);
  if (rate != 0 && rate != AUDOUT_SAMPLE_RATE) return HLE_RESULT_INVALID_ENUM_VALUE;
  const uint32_t count = channel_word & 0xFFFFu;
  if (count > AUDOUT_STEREO_CHANNELS && count != AUDOUT_SURROUND_CHANNELS) {
    log_gap(LOG_GAP_AUDIO_OUT, "the game asked for %u channels of audio output: refused", count);
    return AUDOUT_RESULT_INVALID_CHANNEL_COUNT;
  }
  finish_closed(state, c);
  uint32_t index = 0;
  while (index < AUDOUT_SESSIONS && state->sessions[index].open) index++;
  if (index == AUDOUT_SESSIONS) {
    log_gap(LOG_GAP_AUDIO_OUT, "the game asked for more than %u audio outputs at once: refused", AUDOUT_SESSIONS);
    return AUDOUT_RESULT_OUT_OF_SESSIONS;
  }
  const uint32_t channels = count == AUDOUT_SURROUND_CHANNELS ? AUDOUT_SURROUND_CHANNELS : AUDOUT_STEREO_CHANNELS;
  Audout_Session *s = &state->sessions[index];
  *s = (Audout_Session){.open = true, .sessions = 1u, .channels = channels, .volume = 1.0f};
  char name[AUDOUT_NAME_BYTES];
  memset(name, 0, sizeof(name));
  memcpy(name, AUDOUT_DEVICE_NAME, sizeof(AUDOUT_DEVICE_NAME));
  (void)service_write_out(c, req, 0, name, sizeof(name));
  (void)ipc_response_push_u32(res, AUDOUT_SAMPLE_RATE);
  (void)ipc_response_push_u32(res, channels);
  (void)ipc_response_push_u32(res, AUDOUT_PCM_INT16);
  (void)ipc_response_push_u32(res, AUDOUT_STATE_STOPPED);
  (void)ipc_response_push_object(res, &state->audio_out, index);
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* IAudioOut.                                                          */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_get_state(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u32(res, session_of(self)->started ? AUDOUT_STATE_STARTED : AUDOUT_STATE_STOPPED);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_start(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)req;
  (void)res;
  Audout_Session *s = session_of(self);
  if (!s->started) {
    Audout_State *state = state_of(self);
    const uint64_t now = c->scheduler ? c->scheduler->ticks : 0;
    if (!audout_live(state)) { /* the clock starts with the first one */
      state->last_ticks = now;
      state->tick_remainder = 0;
    }
    s->late_frames = (now - state->last_ticks + state->tick_remainder) / AUDOUT_TICKS_PER_FRAME;
    s->started = true;
    log_info("[audout] output %u started: %u channel(s)", (uint32_t)self->state, s->channels);
  }
  return HLE_RESULT_SUCCESS;
}

/* Stop releases every queued buffer and signals the buffer event, as
 * the system does: an audio thread waiting on that event wakes, sees the
 * stop, and exits (a Unity title joins it right after Stop). */
static HLE_ServiceResult cmd_stop(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)req;
  (void)res;
  Audout_Session *s = session_of(self);
  s->started = false;
  while (s->queue_count > 0) release_head(s, c);
  if (s->buffer_event) hle_signal_event(c, s->buffer_event);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_append(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)res;
  Audout_Session *s = session_of(self);
  uint64_t tag = 0;
  if (!error_is_ok(ipc_request_read_u64(req, 0, &tag))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  uint64_t desc[AUDOUT_BUFFER_STRUCT_BYTES / 8u];
  memset(desc, 0, sizeof(desc));
  if (service_read_in(c, req, 0, desc, sizeof(desc)) != sizeof(desc)) return HLE_RESULT_INVALID_POINTER;
  if (s->queue_count == AUDOUT_MAX_BUFFERS) return AUDOUT_RESULT_BUFFER_COUNT_REACHED;
  /* {next, buffer, buffer_size, data_size, data_offset}. The offset is not
   * used: the SDK's own set-up function leaves it unwritten, and Undertale
   * hands over a record from its stack with a return address there. */
  const uint64_t data_size = desc[3] < desc[2] ? desc[3] : desc[2];
  Audout_Buffer *b = &s->queue[(s->queue_head + s->queue_count) % AUDOUT_MAX_BUFFERS];
  *b = (Audout_Buffer){tag, desc[1], data_size, 0};
  s->queue_count++;
  Audout_State *state = state_of(self);
  if (s->channels == AUDOUT_SURROUND_CHANNELS && !state->surround_sent) {
    state->surround_sent = true;
    log_info("[audout] the first buffer of six channels: %llu bytes", (unsigned long long)data_size);
  }
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_buffer_event(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)req;
  return service_push_event(c, res, &session_of(self)->buffer_event);
}

/* Released tags into the output buffer (u64 each), oldest first. */
static HLE_ServiceResult cmd_get_released(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  Audout_Session *s = session_of(self);
  const IPC_Buffer *buf = service_out_buffer(req, 0);
  const uint32_t capacity = buf ? (uint32_t)(buf->size / sizeof(uint64_t)) : 0u;
  const uint32_t n = capacity < s->released_count ? capacity : s->released_count;
  if (n && !error_is_ok(vmm_write_block(c->vmm, buf->gva, s->released, n * sizeof(uint64_t)))) {
    return HLE_RESULT_INVALID_POINTER;
  }
  /* The rest of the array reads as null, as on Horizon: the SDK's
   * GetReleasedAudioOutBuffer returns slot 0 without checking the count,
   * so "nothing released" must come back as a null buffer (Super Smash
   * Bros. Ultimate's mixer otherwise fills a stale pointer). */
  static const uint64_t k_none[AUDOUT_MAX_BUFFERS] = {0};
  for (uint32_t i = n; i < capacity; i += AUDOUT_MAX_BUFFERS) {
    const uint32_t count = capacity - i < AUDOUT_MAX_BUFFERS ? capacity - i : AUDOUT_MAX_BUFFERS;
    if (!error_is_ok(vmm_write_block(c->vmm, buf->gva + (uint64_t)i * sizeof(uint64_t), k_none, count * sizeof(uint64_t))))
      return HLE_RESULT_INVALID_POINTER;
  }
  memmove(s->released, s->released + n, (s->released_count - n) * sizeof(uint64_t));
  s->released_count -= n;
  (void)ipc_response_push_u32(res, n);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_contains(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  const Audout_Session *s = session_of(self);
  uint64_t tag = 0;
  (void)ipc_request_read_u64(req, 0, &tag);
  uint32_t found = 0;
  for (uint32_t i = 0; i < s->queue_count && !found; i++) found = s->queue[(s->queue_head + i) % AUDOUT_MAX_BUFFERS].tag == tag;
  (void)ipc_response_push_u32(res, found);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_buffer_count(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u32(res, session_of(self)->queue_count);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_played(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u64(res, session_of(self)->played_frames);
  return HLE_RESULT_SUCCESS;
}

/* Every queued buffer is released unplayed. */
static HLE_ServiceResult cmd_flush(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)req;
  Audout_Session *s = session_of(self);
  const bool any = s->queue_count > 0;
  while (s->queue_count) release_head(s, c);
  (void)ipc_response_push_u32(res, any ? 1u : 0u);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_set_volume(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)res;
  uint32_t bits = 0;
  if (error_is_ok(ipc_request_read_u32(req, 0, &bits))) memcpy(&session_of(self)->volume, &bits, sizeof(bits));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_volume(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)req;
  uint32_t bits = 0;
  memcpy(&bits, &session_of(self)->volume, sizeof(bits));
  (void)ipc_response_push_u32(res, bits);
  return HLE_RESULT_SUCCESS;
}

static const Service_Command k_manager_commands[] = {
    {0, cmd_list, "ListAudioOuts"},
    {1, cmd_open, "OpenAudioOut"},
    {2, cmd_list, "ListAudioOutsAuto"},
    {3, cmd_open, "OpenAudioOutAuto"},
};

static const Service_Command k_audio_out_commands[] = {
    {0, cmd_get_state, "GetAudioOutState"},
    {1, cmd_start, "Start"},
    {2, cmd_stop, "Stop"},
    {3, cmd_append, "AppendAudioOutBuffer"},
    {4, cmd_buffer_event, "RegisterBufferEvent"},
    {5, cmd_get_released, "GetReleasedAudioOutBuffers"},
    {6, cmd_contains, "ContainsAudioOutBuffer"},
    {7, cmd_append, "AppendAudioOutBufferAuto"},
    {8, cmd_get_released, "GetReleasedAudioOutBuffersAuto"},
    {9, cmd_buffer_count, "GetAudioOutBufferCount"},
    {10, cmd_played, "GetAudioOutPlayedSampleCount"},
    {11, cmd_flush, "FlushAudioOutBuffers"},
    {12, cmd_set_volume, "SetAudioOutVolume"},
    {13, cmd_get_volume, "GetAudioOutVolume"},
};

static void audio_out_closed(void *service_state, uint64_t object_state) {
  Audout_Session *s = &((Audout_State *)service_state)->sessions[object_state];
  if (!s->open || --s->sessions) return;
  s->open = s->started = false;
  s->closing = true; /* (nothing can be woken from here) */
}

static void audio_out_cloned(void *service_state, uint64_t object_state) {
  ((Audout_State *)service_state)->sessions[object_state].sessions++;
}

void audout_init(Audout_State *s) {
  memset(s, 0, sizeof(*s));
  s->manager = SERVICE_INTERFACE("audout:u", k_manager_commands, 0, s);
  s->audio_out = SERVICE_INTERFACE("IAudioOut", k_audio_out_commands, 0, s);
  s->audio_out.on_close = audio_out_closed;
  s->audio_out.on_clone = audio_out_cloned;
}

Error audout_register(Audout_State *s, SM_Registry *registry) { return sm_registry_add(registry, "audout:u", &s->manager); }

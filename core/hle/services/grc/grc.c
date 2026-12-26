/**
 * grc - the movie maker. See grc.h.
 */
#include "hle/services/grc/grc.h"

#include "common/log.h"
#include "hle/services/service_util.h"

#include <string.h>

static Grc_State *state_of(Service_Object *self) { return (Grc_State *)self->interface->service_state; }

/* CreateMovieMaker's object: 0 -> the recorder. */
static HLE_ServiceResult cmd_get_recorder(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->recorder, 0);
  return HLE_RESULT_SUCCESS;
}

/* 1 -> u64: the layer the title draws its movie into. */
static HLE_ServiceResult cmd_get_layer_handle(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)ipc_response_push_u64(res, GRC_LAYER_HANDLE);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_create_video_proxy(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, vi_binder_driver(state_of(self)->vi), 0);
  return HLE_RESULT_SUCCESS;
}

/* {u64 layer} -> {s32 binder id on the video proxy}. */
static HLE_ServiceResult cmd_open_layer(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                        IPC_Response *res) {
  (void)c;
  uint64_t layer = 0;
  if (!error_is_ok(ipc_request_read_u64(req, 0, &layer))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  Vi_State *vi = state_of(self)->vi;
  if (layer != GRC_LAYER_HANDLE) return HLE_RESULT_OUT_OF_RANGE;
  vi_close_layer(vi, layer); /* one left open by the last movie maker */
  const int32_t binder = vi_open_offscreen_layer(vi, layer, GRC_LAYER_WIDTH, GRC_LAYER_HEIGHT);
  if (!binder) return HLE_RESULT_OUT_OF_RANGE;
  (void)ipc_response_push_u32(res, (uint32_t)binder);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_close_layer(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                         IPC_Response *res) {
  (void)c;
  (void)res;
  uint64_t layer = 0;
  if (!error_is_ok(ipc_request_read_u64(req, 0, &layer))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  if (layer == GRC_LAYER_HANDLE) vi_close_layer(state_of(self)->vi, layer);
  return HLE_RESULT_SUCCESS;
}

/* StartOffscreenRecordingEx, and the commands that hand a recording data:
 * none is ever made. */
static HLE_ServiceResult cmd_no_recording(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)res;
  log_warn("[grc] movie recording is not supported: refused");
  return GRC_RESULT_NO_ROOM;
}

static HLE_ServiceResult cmd_finish_ready_event(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)req;
  return service_push_event(c, res, &state_of(self)->finish_ready_event);
}

static HLE_ServiceResult cmd_audio_ready_event(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)req;
  return service_push_event(c, res, &state_of(self)->audio_ready_event);
}

static const Service_Command k_movie_maker_commands[] = {
    {0, cmd_get_recorder, "GetGrcMovieMaker"},
    {1, cmd_get_layer_handle, "GetLayerHandle"},
};

static const Service_Command k_recorder_commands[] = {
    {2, cmd_create_video_proxy, "CreateVideoProxy"},
    {10, cmd_open_layer, "OpenOffscreenLayer"},
    {11, cmd_close_layer, "CloseOffscreenLayer"},
    {20, cmd_no_recording, "StartOffscreenRecording"},
    {21, service_cmd_ok, "AbortOffscreenRecording"},
    {22, cmd_no_recording, "RequestOffscreenRecordingFinishReady"},
    {23, cmd_no_recording, "CompleteOffscreenRecordingFinish"},
    {24, cmd_no_recording, "StartOffscreenRecordingEx"},
    {25, cmd_no_recording, "CompleteOffscreenRecordingFinishEx"},
    {30, service_cmd_ok, "GetOffscreenLayerError"},
    {41, cmd_no_recording, "EncodeOffscreenLayerAudioSample"},
    {50, cmd_finish_ready_event, "GetOffscreenLayerRecordingFinishReadyEvent"},
    {52, cmd_audio_ready_event, "GetOffscreenLayerAudioEncodeReadyEvent"},
};

void grc_init(Grc_State *s, Vi_State *vi) {
  memset(s, 0, sizeof(*s));
  s->vi = vi;
  s->movie_maker = SERVICE_INTERFACE("am::IMovieMaker", k_movie_maker_commands, 0, s);
  s->recorder = SERVICE_INTERFACE("grcsrv::IMovieMaker", k_recorder_commands, 0, s);
}

const Service_Interface *grc_movie_maker(const Grc_State *s) { return &s->movie_maker; }

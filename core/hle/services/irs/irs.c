#include "hle/services/irs/irs.h"

#include "hle/services/hid/hid.h"
#include "hle/services/service_util.h"

static HLE_ServiceResult cmd_get_shared_memory_handle(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                      IPC_Response *res) {
  (void)req;
  Irs_State *s = self->interface->service_state;
  if (!s->shared_memory) {
    if (!error_is_ok(shared_memory_create(s->pool, c->vmm, IRS_SHARED_MEMORY_BYTES, SHARED_MEMORY_PERM_R, &s->shared_memory)))
      return HLE_RESULT_OUT_OF_MEMORY;
    const uint32_t status = IRS_CAMERA_NOT_CONNECTED;
    for (uint32_t i = 0; i < IRS_CAMERAS; i++)
      (void)vmm_write_physical(c->vmm, s->shared_memory->guest_pa + (uint64_t)i * IRS_CAMERA_STRIDE, &status, sizeof(status));
  }
  uint32_t handle = 0;
  shared_memory_retain(s->shared_memory);
  if (!error_is_ok(handle_table_add(&c->process->handles, KERNEL_OBJECT_SHARED_MEMORY, s->shared_memory, &handle))) {
    shared_memory_release(s->pool, s->shared_memory);
    return HLE_RESULT_OUT_OF_HANDLES;
  }
  (void)ipc_response_push_copy_handle(res, handle);
  return HLE_RESULT_SUCCESS;
}

/* u32 controller id (0-7, 0x20 handheld) -> its camera's handle. */
static HLE_ServiceResult cmd_get_camera_handle(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)self;
  uint32_t npad = 0;
  if (!error_is_ok(ipc_request_read_u32(req, 0, &npad))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  if (npad >= HID_NPAD_HANDHELD_INDEX && npad != HID_NPAD_ID_HANDHELD) return HLE_RESULT_INVALID_ENUM_VALUE;
  (void)ipc_response_push_u32(res, npad == HID_NPAD_ID_HANDHELD ? HID_NPAD_HANDHELD_INDEX : npad);
  return HLE_RESULT_SUCCESS;
}

static void say_no_camera(void) {
  log_gap(LOG_GAP_INFRARED, "the game uses the right Joy-Con's infrared camera: none is ever connected");
}

/* Starting a processor works without a camera, which then never reports
 * anything. The SDK's functions for it return nothing to the game: they end
 * the program on any other result. */
static HLE_ServiceResult cmd_run_processor(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)res;
  say_no_camera();
  return HLE_RESULT_SUCCESS;
}

/* What the SDK hands on to the game: no camera to read, no plugin's processor. */
static HLE_ServiceResult cmd_no_camera(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)res;
  say_no_camera();
  return IRS_RESULT_NOT_CONNECTED;
}

static const Service_Command k_commands[] = {
    {302, service_cmd_ok, "ActivateIrsensor"},
    {303, service_cmd_ok, "DeactivateIrsensor"},
    {304, cmd_get_shared_memory_handle, "GetIrsensorSharedMemoryHandle"},
    {305, service_cmd_ok, "StopImageProcessor"},
    {306, cmd_run_processor, "RunMomentProcessor"},
    {307, cmd_run_processor, "RunClusteringProcessor"},
    {308, cmd_run_processor, "RunImageTransferProcessor"},
    {309, cmd_no_camera, "GetImageTransferProcessorState"},
    {310, cmd_no_camera, "RunTeraPluginProcessor"},
    {311, cmd_get_camera_handle, "GetNpadIrCameraHandle"},
    {312, cmd_run_processor, "RunPointingProcessor"},
    {313, service_cmd_ok, "SuspendImageProcessor"},
    {314, service_cmd_ok, "CheckFirmwareVersion"},
    {315, service_cmd_ok, "SetFunctionLevel"},
    {316, cmd_run_processor, "RunImageTransferExProcessor"},
    {317, cmd_run_processor, "RunIrLedProcessor"},
    {318, service_cmd_ok, "StopImageProcessorAsync"},
    {319, service_cmd_ok, "ActivateIrsensorWithFunctionLevel"},
};

void irs_init(Irs_State *s, Shared_Memory_Pool *pool) {
  memset(s, 0, sizeof(*s));
  s->pool = pool;
  s->interface = SERVICE_INTERFACE("irs", k_commands, 0, s);
}

Error irs_register(Irs_State *s, SM_Registry *registry) { return sm_registry_add(registry, "irs", &s->interface); }

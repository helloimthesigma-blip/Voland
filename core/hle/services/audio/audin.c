#include "hle/services/audio/audin.h"

#include "hle/services/service_util.h"

static HLE_ServiceResult cmd_open(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)res;
  log_gap(LOG_GAP_MICROPHONE, "the game tried to open a microphone: there is none");
  return AUDIN_RESULT_NOT_FOUND;
}

static const Service_Command k_manager_commands[] = {
    {0, service_cmd_out_u8_false, "ListAudioIns"}, /* a u32 count of 0 */
    {1, cmd_open, "OpenAudioIn"},
    {2, service_cmd_out_u8_false, "ListAudioInsAuto"},
    {3, cmd_open, "OpenAudioInAuto"},
    {4, service_cmd_out_u8_false, "ListAudioInsAutoFiltered"},
};

void audin_init(Audin_State *s) {
  memset(s, 0, sizeof(*s));
  s->manager = SERVICE_INTERFACE("audin:u", k_manager_commands, 0, s);
}

Error audin_register(Audin_State *s, SM_Registry *registry) { return sm_registry_add(registry, "audin:u", &s->manager); }

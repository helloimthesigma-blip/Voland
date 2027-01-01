#include "hle/services/network/sfdnsres.h"

#include "hle/services/service_util.h"

#define ERRNO_NONE 0u
#define NO_BYTES 0u /* the serialized answer's size */

static HLE_ServiceResult reply(IPC_Response *res, const uint32_t *words, uint32_t count) {
  for (uint32_t i = 0; i < count; i++) (void)ipc_response_push_u32(res, words[i]);
  return HLE_RESULT_SUCCESS;
}
#define REPLY(res, ...) reply(res, (const uint32_t[]){__VA_ARGS__}, sizeof((const uint32_t[]){__VA_ARGS__}) / sizeof(uint32_t))

/* The name itself is not logged: reports are for showing to others. */
static void note_lookup(void) {
  log_gap(LOG_GAP_NAME_LOOKUP, "the game looked up a host on the internet: answered with not found");
}

static HLE_ServiceResult cmd_get_host(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  note_lookup();
  return REPLY(res, SFDNSRES_HOST_NOT_FOUND, ERRNO_NONE, NO_BYTES);
}

static HLE_ServiceResult cmd_get_host_with_options(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                   IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  note_lookup();
  return REPLY(res, NO_BYTES, SFDNSRES_HOST_NOT_FOUND, ERRNO_NONE);
}

static HLE_ServiceResult cmd_get_addr_info(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  note_lookup();
  return REPLY(res, ERRNO_NONE, SFDNSRES_EAI_NONAME, NO_BYTES);
}

static HLE_ServiceResult cmd_get_addr_info_with_options(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                        IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  note_lookup();
  return REPLY(res, NO_BYTES, SFDNSRES_EAI_NONAME, SFDNSRES_HOST_NOT_FOUND, ERRNO_NONE);
}

static HLE_ServiceResult cmd_get_name_info(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  note_lookup();
  return REPLY(res, ERRNO_NONE, SFDNSRES_EAI_NONAME);
}

/* The texts of the codes answered here; any other reads as an unknown one. */
static HLE_ServiceResult error_text(HLE_Context *c, const IPC_Request *req, uint32_t known, const char *text) {
  uint32_t code = 0;
  (void)ipc_request_read_u32(req, 0, &code);
  const char *const out = code == 0 ? "Success" : code == known ? text : "Unknown error";
  (void)service_write_out(c, req, 0, out, strlen(out) + 1u);
  /* A buffer too short for it still gets a string that ends. */
  const IPC_Buffer *buf = service_out_buffer(req, 0);
  if (buf && buf->size <= strlen(out)) (void)vmm_write_block(c->vmm, buf->gva + buf->size - 1u, "", 1u);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_host_error_text(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  (void)self;
  (void)res;
  return error_text(c, req, SFDNSRES_HOST_NOT_FOUND, "Unknown host");
}

static HLE_ServiceResult cmd_gai_error_text(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)self;
  (void)res;
  return error_text(c, req, SFDNSRES_EAI_NONAME, "Name does not resolve");
}

static HLE_ServiceResult cmd_get_cancel_handle(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)c;
  (void)req;
  return REPLY(res, ++((Sfdnsres_State *)self->interface->service_state)->last_cancel_handle);
}

static const Service_Command k_commands[] = {
    {2, cmd_get_host, "GetHostByNameRequest"},
    {3, cmd_get_host, "GetHostByAddrRequest"},
    {4, cmd_host_error_text, "GetHostStringErrorRequest"},
    {5, cmd_gai_error_text, "GetGaiStringErrorRequest"},
    {6, cmd_get_addr_info, "GetAddrInfoRequest"},
    {7, cmd_get_name_info, "GetNameInfoRequest"},
    {8, cmd_get_cancel_handle, "GetCancelHandleRequest"},
    {9, service_cmd_ok, "CancelRequest"}, /* every request has ended by the time it returns */
    {10, cmd_get_host_with_options, "GetHostByNameRequestWithOptions"},
    {12, cmd_get_addr_info_with_options, "GetAddrInfoRequestWithOptions"},
};

void sfdnsres_init(Sfdnsres_State *s) {
  memset(s, 0, sizeof(*s));
  s->service = SERVICE_INTERFACE("sfdnsres", k_commands, 0, s);
}

Error sfdnsres_register(Sfdnsres_State *s, SM_Registry *registry) { return sm_registry_add(registry, "sfdnsres", &s->service); }

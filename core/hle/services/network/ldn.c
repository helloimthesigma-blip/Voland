#include "hle/services/network/ldn.h"

#include "hle/services/service_util.h"

_Static_assert(sizeof(Ldn_Intent_Id) == 0x10, "IntentId");
_Static_assert(sizeof(Ldn_Network_Config) == 0x20, "NetworkConfig");
_Static_assert(sizeof(Ldn_Security_Config) == 0x44, "SecurityConfig");
_Static_assert(sizeof(Ldn_User_Config) == 0x30, "UserConfig");
_Static_assert(sizeof(Ldn_Node_Info) == 0x40, "NodeInfo");
_Static_assert(sizeof(Ldn_Network_Info) == 0x480, "NetworkInfo");

/* CreateNetwork's raw arguments: SecurityConfig, UserConfig, then the
 * NetworkConfig at its 8-byte alignment. */
#define LDN_CREATE_USER_OFFSET 0x44u
#define LDN_CREATE_CONFIG_OFFSET 0x78u
/* The hosted network's addresses: link-local 169.254.1.0/24, the host .1. */
#define LDN_HOST_IPV4 0xA9FE0101u
#define LDN_SUBNET_MASK 0xFFFFFF00u
#define LDN_HOST_MAC {0x02, 0x00, 0x00, 0x00, 0x00, 0x01} /* locally administered */
#define LDN_SSID "VolandLocalNetwork"
#define LDN_LINK_LEVEL_EXCELLENT 3
#define LDN_NETWORK_TYPE_LDN 2u
#define LDN_DEFAULT_CHANNEL 1
#define LDN_NODE_COUNT_MAX_LIMIT LDN_NODES_MAX
#define LDN_NODE_UPDATE_BYTES 0x10u /* NodeLatestUpdate: state change + reserved */

static Ldn_State *state_of(Service_Object *self) { return (Ldn_State *)self->interface->service_state; }

static void set_status(HLE_Context *c, Ldn_State *s, Ldn_Status status) {
  if (s->status == status) return;
  s->status = status;
  if (s->state_event) hle_signal_event(c, s->state_event);
}

/* The network this console hosts: itself as node 0. */
static void build_network(Ldn_State *s, const Ldn_Security_Config *security, const Ldn_User_Config *user) {
  static const uint8_t k_mac[LDN_MAC_BYTES] = LDN_HOST_MAC;
  Ldn_Network_Info *n = &s->network;
  memset(n, 0, sizeof(*n));
  n->intent = s->config.intent;
  memcpy(n->bssid, k_mac, sizeof(k_mac));
  n->ssid_length = (uint8_t)strlen(LDN_SSID);
  memcpy(n->ssid, LDN_SSID, n->ssid_length);
  n->channel = s->config.channel ? (int16_t)s->config.channel : LDN_DEFAULT_CHANNEL;
  n->link_level = LDN_LINK_LEVEL_EXCELLENT;
  n->network_type = LDN_NETWORK_TYPE_LDN;
  n->security_mode = security->security_mode;
  n->node_count_max = s->config.node_count_max && s->config.node_count_max <= LDN_NODE_COUNT_MAX_LIMIT
                          ? s->config.node_count_max
                          : LDN_NODE_COUNT_MAX_LIMIT;
  n->node_count = 1;
  Ldn_Node_Info *host = &n->nodes[0];
  host->ipv4 = LDN_HOST_IPV4;
  memcpy(host->mac, k_mac, sizeof(k_mac));
  host->node_id = 0;
  host->is_connected = 1;
  memcpy(host->user_name, user->user_name, sizeof(host->user_name) - 1u);
  host->local_communication_version = s->config.local_communication_version;
}

static HLE_ServiceResult in_state(const Ldn_State *s, Ldn_Status status) {
  return s->status == status ? HLE_RESULT_SUCCESS : LDN_RESULT_BAD_STATE;
}

/* ------------------------------------------------------------------ */
/* Queries.                                                            */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_create_service(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->service, 0);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_state(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                       IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u32(res, (uint32_t)state_of(self)->status);
  return HLE_RESULT_SUCCESS;
}

static bool has_network(const Ldn_State *s) { return s->status == LDN_STATE_ACCESS_POINT_CREATED; }

static HLE_ServiceResult cmd_get_network_info(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)res;
  const Ldn_State *s = state_of(self);
  if (!has_network(s)) return LDN_RESULT_BAD_STATE;
  (void)service_write_out(c, req, 0, &s->network, sizeof(s->network));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_ipv4_address(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)c;
  (void)req;
  if (!has_network(state_of(self))) return LDN_RESULT_BAD_STATE;
  (void)ipc_response_push_u32(res, LDN_HOST_IPV4);
  (void)ipc_response_push_u32(res, LDN_SUBNET_MASK);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_disconnect_reason(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                   IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u32(res, state_of(self)->disconnect_reason);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_security_parameter(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                    IPC_Response *res) {
  (void)c;
  (void)req;
  const Ldn_State *s = state_of(self);
  if (!has_network(s)) return LDN_RESULT_BAD_STATE;
  (void)ipc_response_push_bytes(res, s->network.security_parameter, sizeof(s->network.security_parameter));
  (void)ipc_response_push_bytes(res, s->network.session_id, sizeof(s->network.session_id));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_network_config(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)c;
  (void)req;
  const Ldn_State *s = state_of(self);
  if (!has_network(s)) return LDN_RESULT_BAD_STATE;
  (void)ipc_response_push_bytes(res, &s->config, sizeof(s->config));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_attach_state_change_event(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                       IPC_Response *res) {
  (void)req;
  return service_push_event(c, res, &state_of(self)->state_event);
}

/* The network, and per node whether it joined or left since the last
 * call: nothing changes yet (no other consoles), so all zeros. */
static HLE_ServiceResult cmd_get_network_info_latest_update(HLE_Context *c, Service_Object *self,
                                                            const IPC_Request *req, IPC_Response *res) {
  (void)res;
  const Ldn_State *s = state_of(self);
  if (!has_network(s)) return LDN_RESULT_BAD_STATE;
  static const uint8_t k_updates[LDN_NODES_MAX * LDN_NODE_UPDATE_BYTES];
  (void)service_write_out(c, req, 0, &s->network, sizeof(s->network));
  (void)service_write_out(c, req, 1, k_updates, sizeof(k_updates));
  return HLE_RESULT_SUCCESS;
}

/* No other console is near: nothing found. */
static HLE_ServiceResult cmd_scan(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)req;
  const Ldn_State *s = state_of(self);
  if (s->status != LDN_STATE_STATION && s->status != LDN_STATE_ACCESS_POINT) return LDN_RESULT_BAD_STATE;
  (void)ipc_response_push_u32(res, 0);
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Access point.                                                       */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_open_access_point(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)req;
  (void)res;
  Ldn_State *s = state_of(self);
  const HLE_ServiceResult result = in_state(s, LDN_STATE_INITIALIZED);
  if (result == HLE_RESULT_SUCCESS) set_status(c, s, LDN_STATE_ACCESS_POINT);
  return result;
}

static HLE_ServiceResult cmd_close_access_point(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)req;
  (void)res;
  Ldn_State *s = state_of(self);
  if (s->status != LDN_STATE_ACCESS_POINT && s->status != LDN_STATE_ACCESS_POINT_CREATED) return LDN_RESULT_BAD_STATE;
  set_status(c, s, LDN_STATE_INITIALIZED);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_create_network(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)res;
  Ldn_State *s = state_of(self);
  const HLE_ServiceResult result = in_state(s, LDN_STATE_ACCESS_POINT);
  if (result != HLE_RESULT_SUCCESS) return result;
  Ldn_Security_Config security;
  Ldn_User_Config user;
  if (!error_is_ok(ipc_request_read_bytes(req, 0, &security, sizeof(security))) ||
      !error_is_ok(ipc_request_read_bytes(req, LDN_CREATE_USER_OFFSET, &user, sizeof(user))) ||
      !error_is_ok(ipc_request_read_bytes(req, LDN_CREATE_CONFIG_OFFSET, &s->config, sizeof(s->config))))
    return IPC_RESULT_SF_INVALID_IN_HEADER;
  build_network(s, &security, &user);
  log_info("[ldn] hosting a network: local communication id %llx, scene %u, up to %u consoles",
           (unsigned long long)s->config.intent.local_communication_id, s->config.intent.scene_id,
           s->network.node_count_max);
  set_status(c, s, LDN_STATE_ACCESS_POINT_CREATED);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_destroy_network(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  (void)req;
  (void)res;
  Ldn_State *s = state_of(self);
  const HLE_ServiceResult result = in_state(s, LDN_STATE_ACCESS_POINT_CREATED);
  if (result != HLE_RESULT_SUCCESS) return result;
  memset(&s->network, 0, sizeof(s->network));
  set_status(c, s, LDN_STATE_ACCESS_POINT);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_set_advertise_data(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)res;
  Ldn_State *s = state_of(self);
  uint8_t data[LDN_ADVERTISE_BYTES];
  const uint64_t n = service_read_in(c, req, 0, data, sizeof(data));
  memcpy(s->network.advertise_data, data, (size_t)n);
  s->network.advertise_data_size = (uint16_t)n;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_set_station_accept_policy(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                       IPC_Response *res) {
  (void)c;
  (void)res;
  uint32_t policy = 0;
  if (!error_is_ok(ipc_request_read_u32(req, 0, &policy))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  state_of(self)->network.station_accept_policy = (uint8_t)policy;
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Station.                                                            */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_open_station(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)req;
  (void)res;
  Ldn_State *s = state_of(self);
  const HLE_ServiceResult result = in_state(s, LDN_STATE_INITIALIZED);
  if (result == HLE_RESULT_SUCCESS) set_status(c, s, LDN_STATE_STATION);
  return result;
}

static HLE_ServiceResult cmd_close_station(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)req;
  (void)res;
  Ldn_State *s = state_of(self);
  if (s->status != LDN_STATE_STATION && s->status != LDN_STATE_STATION_CONNECTED) return LDN_RESULT_BAD_STATE;
  set_status(c, s, LDN_STATE_INITIALIZED);
  return HLE_RESULT_SUCCESS;
}

/* Scans find no network, so there is none to join. */
static HLE_ServiceResult cmd_connect(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)req;
  (void)res;
  const HLE_ServiceResult result = in_state(state_of(self), LDN_STATE_STATION);
  return result == HLE_RESULT_SUCCESS ? LDN_RESULT_CONNECTION_FAILED : result;
}

static HLE_ServiceResult cmd_disconnect(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                        IPC_Response *res) {
  (void)req;
  (void)res;
  Ldn_State *s = state_of(self);
  const HLE_ServiceResult result = in_state(s, LDN_STATE_STATION_CONNECTED);
  if (result == HLE_RESULT_SUCCESS) set_status(c, s, LDN_STATE_STATION);
  return result;
}

/* ------------------------------------------------------------------ */
/* Lifetime.                                                           */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_initialize(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                        IPC_Response *res) {
  (void)req;
  (void)res;
  Ldn_State *s = state_of(self);
  const HLE_ServiceResult result = in_state(s, LDN_STATE_NONE);
  if (result == HLE_RESULT_SUCCESS) set_status(c, s, LDN_STATE_INITIALIZED);
  return result;
}

static HLE_ServiceResult cmd_finalize(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                      IPC_Response *res) {
  (void)req;
  (void)res;
  Ldn_State *s = state_of(self);
  memset(&s->network, 0, sizeof(s->network));
  set_status(c, s, LDN_STATE_NONE);
  return HLE_RESULT_SUCCESS;
}

static const Service_Command k_creator_commands[] = {
    {0, cmd_create_service, "CreateUserLocalCommunicationService"},
};

static const Service_Command k_service_commands[] = {
    {0, cmd_get_state, "GetState"},
    {1, cmd_get_network_info, "GetNetworkInfo"},
    {2, cmd_get_ipv4_address, "GetIpv4Address"},
    {3, cmd_get_disconnect_reason, "GetDisconnectReason"},
    {4, cmd_get_security_parameter, "GetSecurityParameter"},
    {5, cmd_get_network_config, "GetNetworkConfig"},
    {100, cmd_attach_state_change_event, "AttachStateChangeEvent"},
    {101, cmd_get_network_info_latest_update, "GetNetworkInfoLatestUpdate"},
    {102, cmd_scan, "Scan"},
    {103, cmd_scan, "ScanPrivate"},
    {104, service_cmd_ok, "SetWirelessControllerRestriction"},
    {200, cmd_open_access_point, "OpenAccessPoint"},
    {201, cmd_close_access_point, "CloseAccessPoint"},
    {202, cmd_create_network, "CreateNetwork"},
    {203, cmd_create_network, "CreateNetworkPrivate"},
    {204, cmd_destroy_network, "DestroyNetwork"},
    {205, service_cmd_ok, "Reject"},
    {206, cmd_set_advertise_data, "SetAdvertiseData"},
    {207, cmd_set_station_accept_policy, "SetStationAcceptPolicy"},
    {208, service_cmd_ok, "AddAcceptFilterEntry"},
    {209, service_cmd_ok, "ClearAcceptFilter"},
    {300, cmd_open_station, "OpenStation"},
    {301, cmd_close_station, "CloseStation"},
    {302, cmd_connect, "Connect"},
    {303, cmd_connect, "ConnectPrivate"},
    {304, cmd_disconnect, "Disconnect"},
    {400, cmd_initialize, "Initialize"},
    {401, cmd_finalize, "Finalize"},
    {402, cmd_initialize, "Initialize2"},
};

void ldn_init(Ldn_State *s) {
  memset(s, 0, sizeof(*s));
  s->creator = SERVICE_INTERFACE("ldn:u", k_creator_commands, 0, s);
  s->service = SERVICE_INTERFACE("IUserLocalCommunicationService", k_service_commands, 0, s);
}

bool ldn_address(const Ldn_State *s, uint32_t *ipv4, uint32_t *mask) {
  if (s->status != LDN_STATE_ACCESS_POINT_CREATED && s->status != LDN_STATE_STATION_CONNECTED) return false;
  *ipv4 = LDN_HOST_IPV4;
  *mask = LDN_SUBNET_MASK;
  return true;
}

Error ldn_register(Ldn_State *s, SM_Registry *registry) { return sm_registry_add(registry, "ldn:u", &s->creator); }

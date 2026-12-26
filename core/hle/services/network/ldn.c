#include "hle/services/network/ldn.h"

#include "hle/kernel/scheduler.h"
#include "hle/services/service_util.h"

_Static_assert(sizeof(Ldn_Intent_Id) == 0x10, "IntentId");
_Static_assert(sizeof(Ldn_Network_Config) == 0x20, "NetworkConfig");
_Static_assert(sizeof(Ldn_Security_Config) == 0x44, "SecurityConfig");
_Static_assert(sizeof(Ldn_User_Config) == 0x30, "UserConfig");
_Static_assert(sizeof(Ldn_Node_Info) == 0x40, "NodeInfo");
_Static_assert(sizeof(Ldn_Network_Info) == 0x480, "NetworkInfo");

/* CreateNetwork's raw arguments: SecurityConfig, UserConfig, then the
 * NetworkConfig at its 8-byte alignment. Connect's: SecurityConfig,
 * UserConfig, u32 local communication version, u32 option. Scan's: u16
 * channel, then the ScanFilter at 8 (its NetworkId's local id first). */
#define LDN_CREATE_USER_OFFSET 0x44u
#define LDN_CREATE_CONFIG_OFFSET 0x78u
#define LDN_PRIVATE_SECURITY_OFFSET 0x44u /* CreateNetworkPrivate, ConnectPrivate: Ldn_Security_Parameter */
#define LDN_PRIVATE_USER_OFFSET 0x64u
#define LDN_CREATE_PRIVATE_CONFIG_OFFSET 0x98u
#define LDN_CONNECT_PRIVATE_VERSION_OFFSET 0x94u
#define LDN_CONNECT_PRIVATE_CONFIG_OFFSET 0xA0u
#define LDN_CONNECT_USER_OFFSET 0x44u
#define LDN_CONNECT_VERSION_OFFSET 0x74u
#define LDN_SCAN_FILTER_LOCAL_ID_OFFSET 8u
#define LDN_SSID "VolandLocalNetwork"
#define LDN_LINK_LEVEL_EXCELLENT 3
#define LDN_NETWORK_TYPE_LDN 2u
#define LDN_DEFAULT_CHANNEL 1
#define LDN_NODE_COUNT_MAX_LIMIT LDN_NODES_MAX
#define LDN_NODE_UPDATE_BYTES 0x10u /* NodeLatestUpdate: state change + reserved */
#define LDN_SESSION_MIX 0x9E3779B97F4A7C15ull /* golden-ratio constant: spreads the session id's bits */

static Ldn_State *state_of(Service_Object *self) { return (Ldn_State *)self->interface->service_state; }

static uint64_t now_ticks(const HLE_Context *c) { return c->scheduler ? c->scheduler->ticks : 0u; }

static void set_status(HLE_Context *c, Ldn_State *s, Ldn_Status status) {
  if (s->status == status) return;
  s->status = status;
  if (s->state_event) hle_signal_event(c, s->state_event);
}

/* The network's traffic (network.c's pump), then what it changed - a
 * node list (the state event fires) or a station dropped from its
 * network (back to Station, with the reason). Before each command, and
 * from network_update between them: a guest blocked on the state event
 * must still hear a station join. */
void ldn_sync(HLE_Context *c, Ldn_State *s) {
  if (s->pump) s->pump(s->pump_user, now_ticks(c));
  Ldn_Net *net = &s->net;
  if (s->status == LDN_STATE_STATION_CONNECTED && net->role == LDN_NET_IDLE) {
    s->disconnect_reason = net->disconnect_reason;
    set_status(c, s, LDN_STATE_STATION);
  }
  if (net->changed) {
    net->changed = false;
    if (s->state_event) hle_signal_event(c, s->state_event);
  }
}

/* The network this console hosts: itself as node 0. */
static void build_network(Ldn_State *s, Ldn_Network_Info *n, const Ldn_Security_Config *security,
                          const Ldn_User_Config *user, uint64_t now) {
  memset(n, 0, sizeof(*n));
  n->intent = s->config.intent;
  const uint64_t session[2] = {s->net.console_id ^ now, (s->net.console_id + now) * LDN_SESSION_MIX};
  memcpy(n->session_id, session, sizeof(n->session_id));
  n->bssid[0] = 0x02; /* locally administered */
  n->bssid[LDN_MAC_BYTES - 1u] = 1;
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
  host->ipv4 = ldn_net_node_ip(0);
  memcpy(host->mac, n->bssid, sizeof(host->mac));
  host->node_id = 0;
  host->is_connected = 1;
  memcpy(host->user_name, user->user_name, sizeof(host->user_name) - 1u);
  host->local_communication_version = s->config.local_communication_version;
}

static HLE_ServiceResult in_state(const Ldn_State *s, Ldn_Status status) {
  return s->status == status ? HLE_RESULT_SUCCESS : LDN_RESULT_BAD_STATE;
}

static bool has_network(const Ldn_State *s) {
  return (s->status == LDN_STATE_ACCESS_POINT_CREATED || s->status == LDN_STATE_STATION_CONNECTED) &&
         s->net.role != LDN_NET_IDLE;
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
  (void)req;
  Ldn_State *s = state_of(self);
  ldn_sync(c, s);
  (void)ipc_response_push_u32(res, (uint32_t)s->status);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_network_info(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)res;
  Ldn_State *s = state_of(self);
  ldn_sync(c, s);
  if (!has_network(s)) return LDN_RESULT_BAD_STATE;
  (void)service_write_out(c, req, 0, &s->net.network, sizeof(s->net.network));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_ipv4_address(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)req;
  Ldn_State *s = state_of(self);
  ldn_sync(c, s);
  if (!has_network(s)) return LDN_RESULT_BAD_STATE;
  (void)ipc_response_push_u32(res, ldn_net_own_ip(&s->net));
  (void)ipc_response_push_u32(res, LDN_NET_SUBNET_MASK);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_disconnect_reason(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                   IPC_Response *res) {
  (void)req;
  Ldn_State *s = state_of(self);
  ldn_sync(c, s);
  (void)ipc_response_push_u32(res, s->disconnect_reason);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_security_parameter(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                    IPC_Response *res) {
  (void)req;
  Ldn_State *s = state_of(self);
  ldn_sync(c, s);
  if (!has_network(s)) return LDN_RESULT_BAD_STATE;
  (void)ipc_response_push_bytes(res, s->net.network.security_parameter, sizeof(s->net.network.security_parameter));
  (void)ipc_response_push_bytes(res, s->net.network.session_id, sizeof(s->net.network.session_id));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_network_config(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)req;
  Ldn_State *s = state_of(self);
  ldn_sync(c, s);
  if (!has_network(s)) return LDN_RESULT_BAD_STATE;
  Ldn_Network_Config config = s->config;
  if (s->status == LDN_STATE_STATION_CONNECTED) { /* a station knows the host's from its network */
    memset(&config, 0, sizeof(config));
    config.intent = s->net.network.intent;
    config.channel = (uint16_t)s->net.network.channel;
    config.node_count_max = s->net.network.node_count_max;
    config.local_communication_version = s->net.network.nodes[0].local_communication_version;
  }
  (void)ipc_response_push_bytes(res, &config, sizeof(config));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_attach_state_change_event(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                       IPC_Response *res) {
  (void)req;
  return service_push_event(c, res, &state_of(self)->state_event);
}

/* The network, and per node whether it joined or left since the last
 * call (NodeLatestUpdate: the state change byte, then reserved). */
static HLE_ServiceResult cmd_get_network_info_latest_update(HLE_Context *c, Service_Object *self,
                                                            const IPC_Request *req, IPC_Response *res) {
  (void)res;
  Ldn_State *s = state_of(self);
  ldn_sync(c, s);
  if (!has_network(s)) return LDN_RESULT_BAD_STATE;
  uint8_t updates[LDN_NODES_MAX * LDN_NODE_UPDATE_BYTES];
  memset(updates, 0, sizeof(updates));
  for (uint32_t i = 0; i < LDN_NODES_MAX; i++) updates[i * LDN_NODE_UPDATE_BYTES] = s->net.node_updates[i];
  memset(s->net.node_updates, 0, sizeof(s->net.node_updates));
  (void)service_write_out(c, req, 0, &s->net.network, sizeof(s->net.network));
  (void)service_write_out(c, req, 1, updates, sizeof(updates));
  return HLE_RESULT_SUCCESS;
}

/* The networks other consoles advertised lately (ldn_net). */
static HLE_ServiceResult cmd_scan(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  Ldn_State *s = state_of(self);
  ldn_sync(c, s);
  if (s->status != LDN_STATE_STATION && s->status != LDN_STATE_ACCESS_POINT) return LDN_RESULT_BAD_STATE;
  uint64_t local_id = 0;
  (void)ipc_request_read_u64(req, LDN_SCAN_FILTER_LOCAL_ID_OFFSET, &local_id);
  const IPC_Buffer *out = service_out_buffer(req, 0);
  uint32_t max = out ? (uint32_t)(out->size / sizeof(Ldn_Network_Info)) : 0u;
  if (max > LDN_NET_SCAN_MAX) max = LDN_NET_SCAN_MAX;
  Ldn_Network_Info found[LDN_NET_SCAN_MAX];
  const uint32_t count = ldn_net_scan(&s->net, local_id, now_ticks(c), found, max);
  if (count) (void)service_write_out(c, req, 0, found, count * sizeof(found[0]));
  (void)ipc_response_push_u32(res, count);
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
  ldn_net_leave(&s->net);
  set_status(c, s, LDN_STATE_INITIALIZED);
  return HLE_RESULT_SUCCESS;
}

/* `parameter`: the session to host again, NULL for a new one. */
static HLE_ServiceResult create_network(HLE_Context *c, Ldn_State *s, const Ldn_Security_Config *security,
                                        const Ldn_Security_Parameter *parameter, const Ldn_User_Config *user) {
  Ldn_Network_Info network;
  build_network(s, &network, security, user, now_ticks(c));
  if (parameter) {
    memcpy(network.security_parameter, parameter->data, sizeof(network.security_parameter));
    memcpy(network.session_id, parameter->session_id, sizeof(network.session_id));
  }
  network.advertise_data_size = s->advertise_size;
  memcpy(network.advertise_data, s->advertise, s->advertise_size);
  ldn_net_host(&s->net, &network, now_ticks(c));
  log_info("[ldn] hosting a network: local communication id %llx, scene %u, up to %u consoles%s",
           (unsigned long long)s->config.intent.local_communication_id, s->config.intent.scene_id,
           network.node_count_max, parameter ? " (an earlier session)" : "");
  set_status(c, s, LDN_STATE_ACCESS_POINT_CREATED);
  return HLE_RESULT_SUCCESS;
}

/* {security config, security parameter, user, network config} + the
 * addresses the consoles had (not kept: every host is .1, ldn_net.h). */
static HLE_ServiceResult cmd_create_network_private(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                    IPC_Response *res) {
  (void)res;
  Ldn_State *s = state_of(self);
  const HLE_ServiceResult result = in_state(s, LDN_STATE_ACCESS_POINT);
  if (result != HLE_RESULT_SUCCESS) return result;
  Ldn_Security_Config security;
  Ldn_Security_Parameter parameter;
  Ldn_User_Config user;
  if (!error_is_ok(ipc_request_read_bytes(req, 0, &security, sizeof(security))) ||
      !error_is_ok(ipc_request_read_bytes(req, LDN_PRIVATE_SECURITY_OFFSET, &parameter, sizeof(parameter))) ||
      !error_is_ok(ipc_request_read_bytes(req, LDN_PRIVATE_USER_OFFSET, &user, sizeof(user))) ||
      !error_is_ok(ipc_request_read_bytes(req, LDN_CREATE_PRIVATE_CONFIG_OFFSET, &s->config, sizeof(s->config))))
    return IPC_RESULT_SF_INVALID_IN_HEADER;
  return create_network(c, s, &security, &parameter, &user);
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
  return create_network(c, s, &security, NULL, &user);
}

static HLE_ServiceResult cmd_destroy_network(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  (void)req;
  (void)res;
  Ldn_State *s = state_of(self);
  const HLE_ServiceResult result = in_state(s, LDN_STATE_ACCESS_POINT_CREATED);
  if (result != HLE_RESULT_SUCCESS) return result;
  ldn_net_leave(&s->net);
  set_status(c, s, LDN_STATE_ACCESS_POINT);
  return HLE_RESULT_SUCCESS;
}

/* Kept for the next CreateNetwork too (games set it before creating). */
static HLE_ServiceResult cmd_set_advertise_data(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)res;
  Ldn_State *s = state_of(self);
  s->advertise_size = (uint16_t)service_read_in(c, req, 0, s->advertise, sizeof(s->advertise));
  if (s->net.role == LDN_NET_HOSTING) ldn_net_set_advertise_data(&s->net, s->advertise, s->advertise_size, now_ticks(c));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_set_station_accept_policy(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                       IPC_Response *res) {
  (void)c;
  (void)res;
  uint32_t policy = 0;
  if (!error_is_ok(ipc_request_read_u32(req, 0, &policy))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  state_of(self)->net.network.station_accept_policy = (uint8_t)policy;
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
  ldn_net_leave(&s->net);
  set_status(c, s, LDN_STATE_INITIALIZED);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult connect_to(HLE_Context *c, Ldn_State *s, const Ldn_Network_Info *target, Ldn_User_Config *user,
                                    uint32_t version, HLE_ServiceResult not_found) {
  user->user_name[LDN_USER_NAME_BYTES - 1u] = '\0';
  if (!ldn_net_join(&s->net, target, user->user_name, (uint16_t)version, now_ticks(c))) return not_found;
  s->disconnect_reason = LDN_DISCONNECT_NONE;
  log_info("[ldn] joined a network as node %d", s->net.own_node);
  set_status(c, s, LDN_STATE_STATION_CONNECTED);
  return HLE_RESULT_SUCCESS;
}

/* Joins the session named by a security parameter: {security config,
 * security parameter, user, version, option, network config}. A console
 * searches a while for the new host; this answers from what was heard. */
static HLE_ServiceResult cmd_connect_private(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  (void)res;
  Ldn_State *s = state_of(self);
  ldn_sync(c, s);
  const HLE_ServiceResult result = in_state(s, LDN_STATE_STATION);
  if (result != HLE_RESULT_SUCCESS) return result;
  Ldn_Security_Parameter parameter;
  Ldn_User_Config user;
  uint32_t version = 0;
  Ldn_Network_Config config;
  if (!error_is_ok(ipc_request_read_bytes(req, LDN_PRIVATE_SECURITY_OFFSET, &parameter, sizeof(parameter))) ||
      !error_is_ok(ipc_request_read_bytes(req, LDN_PRIVATE_USER_OFFSET, &user, sizeof(user))) ||
      !error_is_ok(ipc_request_read_u32(req, LDN_CONNECT_PRIVATE_VERSION_OFFSET, &version)) ||
      !error_is_ok(ipc_request_read_bytes(req, LDN_CONNECT_PRIVATE_CONFIG_OFFSET, &config, sizeof(config))))
    return IPC_RESULT_SF_INVALID_IN_HEADER;
  Ldn_Network_Info target;
  memset(&target, 0, sizeof(target));
  target.intent = config.intent;
  memcpy(target.session_id, parameter.session_id, sizeof(target.session_id));
  return connect_to(c, s, &target, &user, version, LDN_RESULT_NETWORK_NOT_FOUND);
}

/* Joins a scanned network (the NetworkInfo the guest passes back). */
static HLE_ServiceResult cmd_connect(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)res;
  Ldn_State *s = state_of(self);
  ldn_sync(c, s);
  const HLE_ServiceResult result = in_state(s, LDN_STATE_STATION);
  if (result != HLE_RESULT_SUCCESS) return result;
  Ldn_User_Config user;
  uint32_t version = 0;
  Ldn_Network_Info target;
  if (!error_is_ok(ipc_request_read_bytes(req, LDN_CONNECT_USER_OFFSET, &user, sizeof(user))) ||
      !error_is_ok(ipc_request_read_u32(req, LDN_CONNECT_VERSION_OFFSET, &version)) ||
      service_read_in(c, req, 0, &target, sizeof(target)) != sizeof(target))
    return IPC_RESULT_SF_INVALID_IN_HEADER;
  return connect_to(c, s, &target, &user, version, LDN_RESULT_CONNECTION_FAILED);
}

static HLE_ServiceResult cmd_disconnect(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                        IPC_Response *res) {
  (void)req;
  (void)res;
  Ldn_State *s = state_of(self);
  const HLE_ServiceResult result = in_state(s, LDN_STATE_STATION_CONNECTED);
  if (result != HLE_RESULT_SUCCESS) return result;
  ldn_net_leave(&s->net);
  s->disconnect_reason = LDN_DISCONNECT_BY_USER;
  set_status(c, s, LDN_STATE_STATION);
  return HLE_RESULT_SUCCESS;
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
  ldn_net_leave(&s->net);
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
    {203, cmd_create_network_private, "CreateNetworkPrivate"},
    {204, cmd_destroy_network, "DestroyNetwork"},
    {205, service_cmd_ok, "Reject"},
    {206, cmd_set_advertise_data, "SetAdvertiseData"},
    {207, cmd_set_station_accept_policy, "SetStationAcceptPolicy"},
    {208, service_cmd_ok, "AddAcceptFilterEntry"},
    {209, service_cmd_ok, "ClearAcceptFilter"},
    {300, cmd_open_station, "OpenStation"},
    {301, cmd_close_station, "CloseStation"},
    {302, cmd_connect, "Connect"},
    {303, cmd_connect_private, "ConnectPrivate"},
    {304, cmd_disconnect, "Disconnect"},
    {400, cmd_initialize, "Initialize"},
    {401, cmd_finalize, "Finalize"},
    {402, cmd_initialize, "Initialize2"},
};

void ldn_init(Ldn_State *s, uint64_t console_id) {
  memset(s, 0, sizeof(*s));
  s->creator = SERVICE_INTERFACE("ldn:u", k_creator_commands, 0, s);
  s->service = SERVICE_INTERFACE("IUserLocalCommunicationService", k_service_commands, 0, s);
  ldn_net_init(&s->net, console_id);
}

bool ldn_address(const Ldn_State *s, uint32_t *ipv4, uint32_t *mask) {
  if (!has_network(s)) return false;
  *ipv4 = ldn_net_own_ip(&s->net);
  *mask = LDN_NET_SUBNET_MASK;
  return true;
}

Error ldn_register(Ldn_State *s, SM_Registry *registry) { return sm_registry_add(registry, "ldn:u", &s->creator); }

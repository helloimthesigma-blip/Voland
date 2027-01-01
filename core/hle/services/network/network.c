#include "hle/services/network/network.h"

#include "hle/kernel/scheduler.h"
#include "hle/services/service_util.h"

#define BSD_FIRST_SOCKET_CALL 2u
#define BSD_LAST_SOCKET_CALL 31u
#define BSD_SOCKET 2u
#define BSD_SOCKET_EXEMPT 3u
#define BSD_CLOSE 26u
#define BSD_AF_INET 2u
#define BSD_SOCK_DGRAM 2u
#define BSD_SOCK_NONBLOCK 0x20000000u
#define BSD_SOCK_CLOEXEC 0x10000000u
#define BSD_IPPROTO_UDP 17u
#define BSD_SOL_SOCKET 0xFFFFu
#define BSD_SO_BROADCAST 0x20u
#define BSD_F_GETFL 3u
#define BSD_F_SETFL 4u
#define BSD_POLLIN 0x1
#define BSD_POLLOUT 0x4
#define BSD_POLLNVAL 0x20
#define BSD_POLLRDNORM 0x40
#define BSD_POLLWRNORM BSD_POLLOUT
#define BSD_POLL_MAX 64u
#define BSD_SOCKADDR_IN_BYTES 16u
#define BSD_SOCKADDR_PORT_OFFSET 2u
#define BSD_SOCKADDR_ADDR_OFFSET 4u
#define NIFM_REQUEST_STATE_FREE 1u
#define NIFM_CLIENT_ID 1u

static Network_State *state_of(Service_Object *self) { return (Network_State *)self->interface->service_state; }

/* ------------------------------------------------------------------ */
/* bsd.                                                                */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_register_client(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  /* The output is an errno, not a pid: nn::socket::Initialize aborts on
   * anything but 0 (Super Mario Odyssey's network task did with 0x51). */
  (void)ipc_response_push_u32(res, BSD_ERRNO_NONE);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_socket_call(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                         IPC_Response *res) {
  (void)c;
  uint32_t fd = 0;
  static uint32_t warned; /* one bit per command */
  if (error_is_ok(ipc_request_read_u32(req, 0, &fd)) && bsd_udp_is_socket(&state_of(self)->udp, (int32_t)fd) &&
      req->command_id < 32u && !(warned & (1u << req->command_id))) {
    warned |= 1u << req->command_id;
    log_warn("[bsd] command %u on a wireless-play socket: not implemented (ENETDOWN)", (unsigned)req->command_id);
  }
  if (req->command_id == BSD_CLOSE) {
    (void)ipc_response_push_u32(res, 0);
    (void)ipc_response_push_u32(res, 0);
    return HLE_RESULT_SUCCESS;
  }
  if (req->command_id == BSD_SOCKET || req->command_id == BSD_SOCKET_EXEMPT)
    log_gap(LOG_GAP_SOCKET, "the game asked for a socket: refused, the console is offline");
  (void)ipc_response_push_u32(res, (uint32_t)-1);
  (void)ipc_response_push_u32(res, BSD_ENETDOWN);
  return HLE_RESULT_SUCCESS;
}

/* Wireless-play sockets (bsd_udp.h): each call below answers for a UDP
 * socket on the ldn network and falls back to cmd_socket_call for
 * anything else, which stays offline. */

static HLE_ServiceResult reply(IPC_Response *res, int32_t ret, uint32_t err) {
  (void)ipc_response_push_u32(res, (uint32_t)ret);
  (void)ipc_response_push_u32(res, err);
  return HLE_RESULT_SUCCESS;
}

/* The request's first raw word as a descriptor: a wireless-play socket's,
 * or -1. */
static int32_t udp_fd(HLE_Context *c, Service_Object *self, const IPC_Request *req) {
  ldn_sync(c, &state_of(self)->ldn); /* the traffic, and the state event when it changed the network */
  uint32_t fd = 0;
  if (!error_is_ok(ipc_request_read_u32(req, 0, &fd))) return -1;
  return bsd_udp_is_socket(&state_of(self)->udp, (int32_t)fd) ? (int32_t)fd : -1;
}

/* sockaddr_in (FreeBSD): length, family, port and address big endian. */
static bool read_sockaddr(HLE_Context *c, const IPC_Request *req, uint32_t index, uint32_t *ip, uint16_t *port) {
  uint8_t sa[BSD_SOCKADDR_IN_BYTES];
  if (service_read_in(c, req, index, sa, sizeof(sa)) < BSD_SOCKADDR_PORT_OFFSET + 2u + 4u) return false;
  *port = (uint16_t)((sa[BSD_SOCKADDR_PORT_OFFSET] << 8) | sa[BSD_SOCKADDR_PORT_OFFSET + 1u]);
  const uint8_t *a = sa + BSD_SOCKADDR_ADDR_OFFSET;
  *ip = (uint32_t)a[0] << 24 | (uint32_t)a[1] << 16 | (uint32_t)a[2] << 8 | a[3];
  return true;
}

static void write_sockaddr(HLE_Context *c, const IPC_Request *req, uint32_t index, uint32_t ip, uint16_t port) {
  const uint8_t sa[BSD_SOCKADDR_IN_BYTES] = {BSD_SOCKADDR_IN_BYTES, BSD_AF_INET, (uint8_t)(port >> 8), (uint8_t)port,
                                             (uint8_t)(ip >> 24), (uint8_t)(ip >> 16), (uint8_t)(ip >> 8), (uint8_t)ip};
  (void)service_write_out(c, req, index, sa, sizeof(sa));
}

static HLE_ServiceResult cmd_bsd_socket(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                        IPC_Response *res) {
  Network_State *s = state_of(self);
  uint32_t domain = 0, type = 0, protocol = 0, ip = 0, mask = 0;
  (void)ipc_request_read_u32(req, 0, &domain);
  (void)ipc_request_read_u32(req, 4, &type);
  (void)ipc_request_read_u32(req, 8, &protocol);
  const uint32_t base_type = type & ~(BSD_SOCK_NONBLOCK | BSD_SOCK_CLOEXEC);
  if (domain != BSD_AF_INET || base_type != BSD_SOCK_DGRAM || (protocol && protocol != BSD_IPPROTO_UDP) ||
      !ldn_address(&s->ldn, &ip, &mask))
    return cmd_socket_call(c, self, req, res);
  uint32_t err = 0;
  const int32_t fd = bsd_udp_socket(&s->udp, &err);
  if (fd >= 0 && (type & BSD_SOCK_NONBLOCK)) bsd_udp_set_nonblocking(&s->udp, fd, true);
  return reply(res, fd, err);
}

static HLE_ServiceResult cmd_bsd_bind(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  const int32_t fd = udp_fd(c, self, req);
  if (fd < 0) return cmd_socket_call(c, self, req, res);
  uint32_t ip = 0, err = 0;
  uint16_t port = 0;
  if (!read_sockaddr(c, req, 0, &ip, &port)) return reply(res, -1, BSD_EINVAL);
  const int32_t ret = bsd_udp_bind(&state_of(self)->udp, fd, port, &err); /* before err is read (argument order is open) */
  return reply(res, ret, err);
}

static HLE_ServiceResult cmd_bsd_connect(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                         IPC_Response *res) {
  const int32_t fd = udp_fd(c, self, req);
  if (fd < 0) return cmd_socket_call(c, self, req, res);
  uint32_t ip = 0, err = 0;
  uint16_t port = 0;
  if (!read_sockaddr(c, req, 0, &ip, &port)) return reply(res, -1, BSD_EINVAL);
  const int32_t ret = bsd_udp_connect(&state_of(self)->udp, fd, ip, port, &err); /* before err is read (argument order is open) */
  return reply(res, ret, err);
}

static HLE_ServiceResult send_common(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res,
                                     bool to) {
  Network_State *s = state_of(self);
  const int32_t fd = udp_fd(c, self, req);
  if (fd < 0) return cmd_socket_call(c, self, req, res);
  uint32_t own = 0, mask = 0, dst = 0, err = 0;
  uint16_t port = 0;
  if (!ldn_address(&s->ldn, &own, &mask)) return reply(res, -1, BSD_ENETDOWN);
  if (to && !read_sockaddr(c, req, 1, &dst, &port)) return reply(res, -1, BSD_EINVAL);
  const IPC_Buffer *in = service_in_buffer(req, 0);
  if (in && in->size > BSD_UDP_PAYLOAD_MAX) return reply(res, -1, BSD_EMSGSIZE);
  uint8_t data[BSD_UDP_PAYLOAD_MAX];
  const uint32_t length = (uint32_t)service_read_in(c, req, 0, data, sizeof(data));
  const int32_t ret = bsd_udp_sendto(&s->udp, fd, own, dst, port, data, length, &err); /* before err is read (argument order is open) */
  return reply(res, ret, err);
}

static HLE_ServiceResult cmd_bsd_send(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                      IPC_Response *res) {
  return send_common(c, self, req, res, false);
}

static HLE_ServiceResult cmd_bsd_send_to(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                         IPC_Response *res) {
  return send_common(c, self, req, res, true);
}

static HLE_ServiceResult receive_common(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                        IPC_Response *res, bool from) {
  const int32_t fd = udp_fd(c, self, req);
  if (fd < 0) return cmd_socket_call(c, self, req, res);
  uint32_t flags = 0, src = 0, err = 0;
  uint16_t port = 0;
  (void)ipc_request_read_u32(req, 4, &flags);
  const IPC_Buffer *out = service_out_buffer(req, 0);
  const uint32_t capacity = out && out->size < BSD_UDP_PAYLOAD_MAX ? (uint32_t)out->size : BSD_UDP_PAYLOAD_MAX;
  uint8_t data[BSD_UDP_PAYLOAD_MAX];
  const int32_t n = bsd_udp_recvfrom(&state_of(self)->udp, fd, flags, data, capacity, &src, &port, &err);
  if (n > 0) (void)service_write_out(c, req, 0, data, (uint64_t)n);
  if (from && n >= 0) write_sockaddr(c, req, 1, src, port);
  (void)reply(res, n, err);
  if (from) (void)ipc_response_push_u32(res, n >= 0 ? BSD_SOCKADDR_IN_BYTES : 0u);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_bsd_recv(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                      IPC_Response *res) {
  return receive_common(c, self, req, res, false);
}

static HLE_ServiceResult cmd_bsd_recv_from(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  return receive_common(c, self, req, res, true);
}

/* pollfd: s32 fd, s16 events, s16 revents. Nothing waits: ready now or
 * not (a poll with a timeout returns at once, like one that timed out). */
static HLE_ServiceResult cmd_bsd_poll(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                      IPC_Response *res) {
  ldn_sync(c, &state_of(self)->ldn);
  const Bsd_Udp *u = &state_of(self)->udp;
  struct { int32_t fd; int16_t events, revents; } fds[BSD_POLL_MAX];
  const uint64_t bytes = service_read_in(c, req, 0, fds, sizeof(fds));
  const uint32_t count = (uint32_t)(bytes / sizeof(fds[0]));
  bool any_udp = false;
  int32_t ready = 0;
  for (uint32_t i = 0; i < count; i++) {
    fds[i].revents = 0;
    if (!bsd_udp_is_socket(u, fds[i].fd)) {
      fds[i].revents = BSD_POLLNVAL;
      continue;
    }
    any_udp = true;
    if (bsd_udp_readable(u, fds[i].fd)) fds[i].revents |= (int16_t)(fds[i].events & (BSD_POLLIN | BSD_POLLRDNORM));
    fds[i].revents |= (int16_t)(fds[i].events & (BSD_POLLOUT | BSD_POLLWRNORM));
    if (fds[i].revents) ready++;
  }
  if (!any_udp) return cmd_socket_call(c, self, req, res);
  (void)service_write_out(c, req, 0, fds, count * sizeof(fds[0]));
  return reply(res, ready, 0);
}

static HLE_ServiceResult cmd_bsd_fcntl(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                       IPC_Response *res) {
  Bsd_Udp *u = &state_of(self)->udp;
  const int32_t fd = udp_fd(c, self, req);
  if (fd < 0) return cmd_socket_call(c, self, req, res);
  uint32_t command = 0, arg = 0;
  (void)ipc_request_read_u32(req, 4, &command);
  (void)ipc_request_read_u32(req, 8, &arg);
  if (command == BSD_F_GETFL) return reply(res, bsd_udp_nonblocking(u, fd) ? (int32_t)BSD_O_NONBLOCK : 0, 0);
  if (command == BSD_F_SETFL) bsd_udp_set_nonblocking(u, fd, (arg & BSD_O_NONBLOCK) != 0);
  return reply(res, 0, 0);
}

static HLE_ServiceResult cmd_bsd_set_sock_opt(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  const int32_t fd = udp_fd(c, self, req);
  if (fd < 0) return cmd_socket_call(c, self, req, res);
  uint32_t level = 0, name = 0, value = 0;
  (void)ipc_request_read_u32(req, 4, &level);
  (void)ipc_request_read_u32(req, 8, &name);
  (void)service_read_in(c, req, 0, &value, sizeof(value));
  if (level == BSD_SOL_SOCKET && name == BSD_SO_BROADCAST) bsd_udp_set_broadcast(&state_of(self)->udp, fd, value != 0);
  return reply(res, 0, 0); /* other options: accepted, no effect */
}

static HLE_ServiceResult cmd_bsd_get_sock_opt(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  const int32_t fd = udp_fd(c, self, req);
  if (fd < 0) return cmd_socket_call(c, self, req, res);
  const uint32_t value = 0;
  (void)service_write_out(c, req, 0, &value, sizeof(value));
  (void)reply(res, 0, 0);
  (void)ipc_response_push_u32(res, sizeof(value));
  return HLE_RESULT_SUCCESS;
}

/* Bound to INADDR_ANY (the sockets bind no address of their own). */
static HLE_ServiceResult cmd_bsd_get_sock_name(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  const int32_t fd = udp_fd(c, self, req);
  if (fd < 0) return cmd_socket_call(c, self, req, res);
  write_sockaddr(c, req, 0, 0, bsd_udp_port(&state_of(self)->udp, fd));
  (void)reply(res, 0, 0);
  (void)ipc_response_push_u32(res, BSD_SOCKADDR_IN_BYTES);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_bsd_close(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                       IPC_Response *res) {
  const int32_t fd = udp_fd(c, self, req);
  if (fd < 0) return cmd_socket_call(c, self, req, res);
  uint32_t err = 0;
  const int32_t ret = bsd_udp_close(&state_of(self)->udp, fd, &err); /* before err is read (argument order is open) */
  return reply(res, ret, err);
}

/* ------------------------------------------------------------------ */
/* nifm.                                                               */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_create_general_service(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                    IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->general_service, 0);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_client_id(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)self;
  (void)res;
  const uint32_t id = NIFM_CLIENT_ID;
  (void)service_write_out(c, req, 0, &id, sizeof(id));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_create_request(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->request, 0);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_not_connected(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)res;
  return NIFM_RESULT_NOT_CONNECTED;
}

static HLE_ServiceResult cmd_request_state(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)ipc_response_push_u32(res, NIFM_REQUEST_STATE_FREE);
  return HLE_RESULT_SUCCESS;
}

/* Two readable handles to the same (signalled) event: the request is
 * already "done" - it failed. */
static HLE_ServiceResult cmd_request_events(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)req;
  Network_State *s = state_of(self);
  for (int i = 0; i < 2; i++) {
    const HLE_ServiceResult result = service_push_event(c, res, &s->request_event);
    if (result != HLE_RESULT_SUCCESS) return result;
  }
  hle_signal_event(c, s->request_event);
  return HLE_RESULT_SUCCESS;
}

static const Service_Command k_bsd_commands[] = {
    {0, cmd_register_client, "RegisterClient"},
    {1, service_cmd_ok, "StartMonitoring"},
    {2, cmd_bsd_socket, "Socket"},
    {3, cmd_socket_call, "SocketExempt"},
    {4, cmd_socket_call, "Open"},
    {5, cmd_socket_call, "Select"},
    {6, cmd_bsd_poll, "Poll"},
    {7, cmd_socket_call, "Sysctl"},
    {8, cmd_bsd_recv, "Recv"},
    {9, cmd_bsd_recv_from, "RecvFrom"},
    {10, cmd_bsd_send, "Send"},
    {11, cmd_bsd_send_to, "SendTo"},
    {12, cmd_socket_call, "Accept"},
    {13, cmd_bsd_bind, "Bind"},
    {14, cmd_bsd_connect, "Connect"},
    {15, cmd_socket_call, "GetPeerName"},
    {16, cmd_bsd_get_sock_name, "GetSockName"},
    {17, cmd_bsd_get_sock_opt, "GetSockOpt"},
    {18, cmd_socket_call, "Listen"},
    {19, cmd_socket_call, "Ioctl"},
    {20, cmd_bsd_fcntl, "Fcntl"},
    {21, cmd_bsd_set_sock_opt, "SetSockOpt"},
    {22, cmd_socket_call, "Shutdown"},
    {23, cmd_socket_call, "ShutdownAllSockets"},
    {24, cmd_socket_call, "Write"},
    {25, cmd_socket_call, "Read"},
    {26, cmd_bsd_close, "Close"},
    {27, cmd_socket_call, "DuplicateSocket"},
    {28, cmd_socket_call, "GetResourceStatistics"},
    {29, cmd_socket_call, "RecvMMsg"},
    {30, cmd_socket_call, "SendMMsg"},
    {31, cmd_socket_call, "EventFd"},
};

static const Service_Command k_nifm_commands[] = {
    {4, cmd_create_general_service, "CreateGeneralServiceOld"},
    {5, cmd_create_general_service, "CreateGeneralService"},
};

static const Service_Command k_general_service_commands[] = {
    {1, cmd_get_client_id, "GetClientId"},
    {4, cmd_create_request, "CreateRequest"},
    {5, cmd_not_connected, "GetCurrentNetworkProfile"},
    {12, cmd_not_connected, "GetCurrentIpAddress"},
    {15, cmd_not_connected, "GetCurrentIpConfigInfo"},
    {16, service_cmd_ok, "SetWirelessCommunicationEnabled_stub"},
    {17, service_cmd_out_u8_false, "IsWirelessCommunicationEnabled"},
    {18, cmd_not_connected, "GetInternetConnectionStatus"},
    {20, service_cmd_out_u8_false, "IsEthernetCommunicationEnabled"},
    {21, service_cmd_out_u8_false, "IsAnyInternetRequestAccepted"},
    {22, service_cmd_out_u8_false, "IsAnyForegroundRequestAccepted"},
    {23, service_cmd_ok, "PutToSleep"},
    {24, service_cmd_ok, "WakeUp"},
};

static const Service_Command k_request_commands[] = {
    {0, cmd_request_state, "GetRequestState"},
    {1, cmd_not_connected, "GetResult"},
    {2, cmd_request_events, "GetSystemEventReadableHandles"},
    {3, service_cmd_ok, "Cancel"},
    {4, service_cmd_ok, "Submit"},
    {6, service_cmd_ok, "SetRequirementPreset_stub"},
    {8, service_cmd_ok, "SetPriority_stub"},
    {9, service_cmd_ok, "SetNetworkProfileId_stub"},
    {11, service_cmd_ok, "SetConnectionConfirmationOption_stub"},
    {12, service_cmd_ok, "SetPersistent_stub"},
    {13, service_cmd_ok, "SetInstant_stub"},
    {14, service_cmd_ok, "SetSustainable_stub"},
    {15, service_cmd_ok, "SetRawPriority_stub"},
    {16, service_cmd_ok, "SetGreedy_stub"},
    {17, service_cmd_ok, "SetSharable_stub"},
    {18, service_cmd_ok, "SetRequirementByRevision_stub"},
    {19, service_cmd_ok, "GetRequirement_stub"},
    {20, service_cmd_out_u8_false, "GetRevision_stub"},
    {21, cmd_not_connected, "GetAppletInfo"}, /* no connection applet: the title shows its own error */
};

static HLE_ServiceResult cmd_ssl_create_context(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->ssl_context, 0);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_ssl_create_connection(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                   IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->ssl_connection, 0);
  return HLE_RESULT_SUCCESS;
}

static const Service_Command k_ssl_commands[] = {
    {0, cmd_ssl_create_context, "CreateContext"},
    {3, service_cmd_out_u8_false, "GetCertificateBufSize"},
    {5, service_cmd_ok, "SetInterfaceVersion"},
    {6, service_cmd_ok, "FlushSessionCache_stub"},
    {7, service_cmd_ok, "SetDebugOption_stub"},
    {8, service_cmd_out_u8_false, "GetDebugOption"},
};

static const Service_Command k_ssl_context_commands[] = {
    {0, service_cmd_ok, "SetOption_stub"},
    {1, service_cmd_out_u8_false, "GetOption"},
    {2, cmd_ssl_create_connection, "CreateConnection"},
    {3, service_cmd_out_u8_false, "GetConnectionCount"},
    {4, service_cmd_out_u64_zero, "ImportServerPki"},
    {5, service_cmd_out_u64_zero, "ImportClientPki"},
    {6, service_cmd_ok, "RemoveServerPki"},
    {7, service_cmd_ok, "RemoveClientPki"},
    {8, service_cmd_out_u64_zero, "RegisterInternalPki"},
    {9, service_cmd_ok, "AddPolicyOid_stub"},
    {10, service_cmd_out_u64_zero, "ImportCrl"},
    {11, service_cmd_ok, "RemoveCrl"},
};

static const Service_Command k_ssl_connection_commands[] = {
    {0, service_cmd_ok, "SetSocketDescriptor_stub"},
    {1, service_cmd_ok, "SetHostName_stub"},
    {2, service_cmd_ok, "SetVerifyOption_stub"},
    {3, service_cmd_ok, "SetIoMode_stub"},
    {8, cmd_not_connected, "DoHandshake"},
    {9, cmd_not_connected, "DoHandshakeGetServerCert"},
    {10, cmd_not_connected, "Read"},
    {11, cmd_not_connected, "Write"},
    {12, cmd_not_connected, "Pending"},
    {13, cmd_not_connected, "Peek"},
    {14, cmd_not_connected, "Poll"},
};

/* ------------------------------------------------------------------ */
/* Wireless-play traffic.                                              */
/* ------------------------------------------------------------------ */

typedef struct Data_Header {
  uint32_t src_ip, dst_ip;
  uint16_t src_port, dst_port, length, pad;
} Data_Header;
_Static_assert(sizeof(Data_Header) == LDN_NET_DATA_HEADER_BYTES, "DATA header");

static void exchange(Network_State *s, uint64_t now);

void network_pump(Network_State *s, uint64_t now) {
  ldn_net_tick(&s->ldn.net, now);
  uint32_t own = 0, mask = 0;
  const bool in_network = ldn_address(&s->ldn, &own, &mask);
  static uint8_t body[LDN_NET_DATA_HEADER_BYTES + BSD_UDP_PAYLOAD_MAX];
  Bsd_Datagram d;
  while (bsd_udp_take_outbound(&s->udp, &d)) {
    if (!in_network) continue; /* the network went away: nobody to send to */
    const Data_Header h = {d.src_ip, d.dst_ip, d.src_port, d.dst_port, d.length, 0};
    memcpy(body, &h, sizeof(h));
    memcpy(body + sizeof(h), d.data, d.length);
    const bool broadcast = d.dst_ip == BSD_IPV4_BROADCAST || d.dst_ip == (own | ~mask);
    (void)ldn_net_send(&s->ldn.net, broadcast ? LDN_NET_TO_ALL : d.dst_ip, LDN_MSG_DATA, body,
                       (uint32_t)sizeof(h) + d.length);
    s->traffic.datagrams_out++;
  }
  if (s->tx.base) exchange(s, now);
  if (in_network && now - s->traffic.reported_at >= NETWORK_REPORT_TICKS) {
    log_info("[ldn] node %d of %u: datagrams out %u, in %u (%u for no socket); messages out %u, in %u; "
             "dropped: sockets %llu, outbox %llu",
             s->ldn.net.own_node, s->ldn.net.network.node_count, s->traffic.datagrams_out, s->traffic.datagrams_in,
             s->traffic.datagrams_unclaimed, s->traffic.messages_out, s->traffic.messages_in,
             (unsigned long long)s->udp.dropped, (unsigned long long)s->ldn.net.outbox_dropped);
    memset(&s->traffic, 0, sizeof(s->traffic));
    s->traffic.reported_at = now;
  }
}

static void pump_callback(void *user, uint64_t now) { network_pump((Network_State *)user, now); }

void network_attach_region(Network_State *s, uint8_t *region, bool reset) {
  s->tx.base = region + NET_RING_TX_OFFSET;
  s->rx.base = region + NET_RING_RX_OFFSET;
  if (reset) {
    net_ring_reset(s->tx);
    net_ring_reset(s->rx);
  }
}

/* With the page's transport attached: queued messages out to it, and
 * what it received in. */
static void exchange(Network_State *s, uint64_t now) {
  static uint8_t message[LDN_NET_MESSAGE_MAX + BSD_UDP_PAYLOAD_MAX];
  uint32_t to = 0, n = 0;
  while ((n = ldn_net_take(&s->ldn.net, &to, message, sizeof(message))) != 0) {
    (void)net_ring_write(s->tx, to, message, n);
    s->traffic.messages_out++;
  }
  while ((n = net_ring_read(s->rx, &to, message, sizeof(message))) != 0) {
    network_link_deliver(s, message, n, now);
    s->traffic.messages_in++;
  }
}

void network_process_ended(Network_State *s, uint64_t now) {
  if (s->tx.base) exchange(s, now); /* a LEAVE of the game's own, or room for this one */
  if (s->ldn.net.role == LDN_NET_IDLE) return;
  ldn_net_leave(&s->ldn.net);
  if (s->tx.base) exchange(s, now);
}

/* A station's list of the others is the host's to correct; a host's is not. */
static bool same_place(const Ldn_Net *x, const Ldn_Net *y) {
  if (x->role != y->role) return false;
  if (x->role == LDN_NET_IDLE) return true;
  return x->own_node == y->own_node && memcmp(x->network.session_id, y->network.session_id, sizeof(x->network.session_id)) == 0 &&
         (x->role != LDN_NET_HOSTING || memcmp(x->node_console, y->node_console, sizeof(x->node_console)) == 0);
}

void network_state_loaded(Network_State *s, Network_State *before, uint64_t now) {
  if (same_place(&s->ldn.net, &before->ldn.net)) return;
  network_process_ended(before, now);
  ldn_net_others_gone(&s->ldn.net);
}

uint32_t network_link_take(Network_State *s, uint32_t *to, void *out, uint32_t capacity) {
  return ldn_net_take(&s->ldn.net, to, out, capacity);
}

/* DATA goes to this console's socket on its port, if it is still in the
 * network and the datagram is for it; the rest is ldn_net's. */
void network_link_deliver(Network_State *s, const void *message, uint32_t bytes, uint64_t now) {
  const uint8_t *m = message;
  if (bytes < LDN_NET_HEADER_BYTES || m[0] != LDN_MSG_DATA) {
    ldn_net_receive(&s->ldn.net, message, bytes, now);
    return;
  }
  uint32_t own = 0, mask = 0;
  Data_Header h;
  if (bytes < LDN_NET_HEADER_BYTES + sizeof(h) || !ldn_address(&s->ldn, &own, &mask)) return;
  memcpy(&h, m + LDN_NET_HEADER_BYTES, sizeof(h));
  const bool broadcast = h.dst_ip == BSD_IPV4_BROADCAST || h.dst_ip == (own | ~mask);
  if ((h.dst_ip != own && !broadcast) || h.length > BSD_UDP_PAYLOAD_MAX ||
      bytes < LDN_NET_HEADER_BYTES + sizeof(h) + h.length)
    return;
  static Bsd_Datagram d;
  d.src_ip = h.src_ip;
  d.dst_ip = h.dst_ip;
  d.src_port = h.src_port;
  d.dst_port = h.dst_port;
  d.length = h.length;
  memcpy(d.data, m + LDN_NET_HEADER_BYTES + sizeof(h), h.length);
  if (bsd_udp_deliver(&s->udp, &d)) s->traffic.datagrams_in++;
  else s->traffic.datagrams_unclaimed++;
}

void network_set_console_id(Network_State *s, uint64_t console_id) { s->ldn.net.console_id = console_id; }

void network_update(Network_State *s, HLE_Context *c, uint64_t now) {
  if (!s->tx.base || now - s->polled_at < NETWORK_POLL_TICKS) return;
  s->polled_at = now;
  ldn_sync(c, &s->ldn);
}

void network_init(Network_State *s) {
  memset(s, 0, sizeof(*s));
  s->bsd = SERVICE_INTERFACE("bsd:u", k_bsd_commands, 0, s);
  s->nifm = SERVICE_INTERFACE("nifm:u", k_nifm_commands, 0, s);
  s->general_service = SERVICE_INTERFACE("IGeneralService", k_general_service_commands, 0, s);
  s->request = SERVICE_INTERFACE("IRequest", k_request_commands, 0, s);
  s->ssl = SERVICE_INTERFACE("ssl", k_ssl_commands, 0, s);
  s->ssl_context = SERVICE_INTERFACE("ISslContext", k_ssl_context_commands, 0, s);
  s->ssl_connection = SERVICE_INTERFACE("ISslConnection", k_ssl_connection_commands, 0, s);
  ldn_init(&s->ldn, NETWORK_DEFAULT_CONSOLE_ID);
  sfdnsres_init(&s->sfdnsres);
  s->ldn.pump = pump_callback;
  s->ldn.pump_user = s;
  bsd_udp_init(&s->udp);
}

Error network_register(Network_State *s, SM_Registry *registry) {
  static const char *const k_bsd[] = {"bsd:u", "bsd:s"};
  static const char *const k_nifm[] = {"nifm:u", "nifm:s", "nifm:a"};
  for (size_t i = 0; i < sizeof(k_bsd) / sizeof(k_bsd[0]); i++) {
    const Error err = sm_registry_add(registry, k_bsd[i], &s->bsd);
    if (!error_is_ok(err)) return err;
  }
  for (size_t i = 0; i < sizeof(k_nifm) / sizeof(k_nifm[0]); i++) {
    const Error err = sm_registry_add(registry, k_nifm[i], &s->nifm);
    if (!error_is_ok(err)) return err;
  }
  Error err = sm_registry_add(registry, "ssl", &s->ssl);
  if (error_is_ok(err)) err = sm_registry_add(registry, "ssl:s", &s->ssl);
  if (error_is_ok(err)) err = ldn_register(&s->ldn, registry);
  if (error_is_ok(err)) err = sfdnsres_register(&s->sfdnsres, registry);
  return err;
}

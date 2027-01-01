/**
 * Offline networking (§12, §20): bsd:u / bsd:s (BSD sockets) and nifm:u
 * (network interface manager), presenting a console with no network.
 * Titles and homebrew initialize both at boot whether or not they go
 * online, so the services must exist; every socket operation fails with
 * ENETDOWN and nifm reports no connection. Nothing here connects
 * anywhere (CLAUDE.md rule 9) - real multiplayer transport is §20's
 * LDN-over-WebRTC, a separate path.
 *
 *   bsd: 0 RegisterClient (-> errno 0), 1 StartMonitoring, 2-31 socket calls
 *        -> {ret -1, errno ENETDOWN} (Close -> 0). Exception: while ldn:
 *        has this console in a network, UDP sockets work on it
 *        (bsd_udp.h): Socket, Bind, Connect, SendTo/Send, RecvFrom/Recv,
 *        Poll, Fcntl, Get/SetSockOpt, GetSockName/GetPeerName, Close.
 *   nifm: 4/5 CreateGeneralService(Old) -> IGeneralService: 1 GetClientId,
 *        4 CreateRequest -> IRequest (state Free, result NotConnected),
 *        12/15/18 address/status queries -> NotConnected, 17/20/21/22
 *        "enabled/accepted" queries -> false, 23/24 sleep/wake.
 *   ssl: 0 CreateContext -> ISslContext (options, PKI imports accepted;
 *        CreateConnection -> ISslConnection whose I/O fails "not
 *        connected"), 5 SetInterfaceVersion and the other setup calls.
 *   ldn:u: local wireless (ldn.h).
 *   sfdnsres: host names, never found (sfdnsres.h).
 */
#ifndef SWITCH_HLE_SERVICES_NETWORK_NETWORK_H
#define SWITCH_HLE_SERVICES_NETWORK_NETWORK_H

#include "hle/kernel/event.h"
#include "hle/kernel/ipc.h"
#include "hle/services/network/bsd_udp.h"
#include "hle/services/network/ldn.h"
#include "hle/services/network/net_ring.h"
#include "hle/services/network/sfdnsres.h"
#include "hle/services/sm/sm.h"

#define NIFM_MODULE 110u
#define NIFM_RESULT_NOT_CONNECTED ((300u << 9) | NIFM_MODULE)
#define BSD_ENETDOWN 100 /* Linux numbering, like the socket errnos in bsd_udp.h (MK8DX: EAGAIN is 11) */
#define BSD_ERRNO_NONE 0u
#define NETWORK_DEFAULT_CONSOLE_ID 1u
#define NETWORK_REPORT_TICKS (5ull * 19200000ull) /* five seconds of virtual time */
#define NETWORK_POLL_TICKS 19200ull                   /* a millisecond of virtual time */

typedef struct Network_State {
  Service_Interface bsd;
  Service_Interface nifm;
  Service_Interface general_service;
  Service_Interface request;
  Service_Interface ssl;
  Service_Interface ssl_context;
  Service_Interface ssl_connection;
  Kernel_Event *request_event;
  Ldn_State ldn; /* ldn:u (local wireless) */
  Sfdnsres_State sfdnsres;
  Bsd_Udp udp;   /* bsd: sockets on the ldn network */
  Net_Ring tx, rx; /* the page's transport (net_ring.h); base NULL: none attached */
  /* Wireless-play traffic since the last report (network_pump logs one
   * every NETWORK_REPORT_TICKS while in a network). */
  struct {
    uint32_t datagrams_out, datagrams_in, datagrams_unclaimed, messages_out, messages_in;
    uint64_t reported_at;
  } traffic;
  uint64_t polled_at; /* network_update */
} Network_State;

void network_init(Network_State *state);

/* Names this console to the others in wireless play (each browser tab
 * picks its own; network_init's default is the same everywhere). */
void network_set_console_id(Network_State *state, uint64_t console_id);

/* Wireless-play traffic: before each ldn:/bsd: command, the console's
 * own work (advertising, its sockets' datagrams for other consoles into
 * messages). A transport moves the messages: link_take hands out the
 * oldest for `*to` (an IPv4 on the network, or LDN_NET_TO_ALL; 0: none
 * left), link_deliver takes one from another console. */
void network_pump(Network_State *state, uint64_t now);

/* The process ended: a console in a wireless room tells the others that it
 * leaves, and what was still to be sent goes out. */
void network_process_ended(Network_State *state, uint64_t now);
/* A save state took the place of `before`. Unless both hold the same place
 * in the same wireless room, this console leaves the one it was in, and the
 * room the state remembers is over for its game. */
void network_state_loaded(Network_State *state, Network_State *before, uint64_t now);

/* From the emulator's device updates: at most every NETWORK_POLL_TICKS,
 * the traffic and its effects on the guest (ldn_sync) even while no
 * network call is made - a host waiting on its state event must see a
 * station join. */
void network_update(Network_State *state, HLE_Context *c, uint64_t now);

/* The layout's network region (NET_REGION_BYTES): from now on the pump
 * moves messages through its rings instead of leaving them for
 * network_link_take. `reset`: clear the rings (once, before the page
 * reads them). */
void network_attach_region(Network_State *state, uint8_t *region, bool reset);
uint32_t network_link_take(Network_State *state, uint32_t *to, void *out, uint32_t capacity);
void network_link_deliver(Network_State *state, const void *message, uint32_t bytes, uint64_t now);
Error network_register(Network_State *state, SM_Registry *registry);

#endif /* SWITCH_HLE_SERVICES_NETWORK_NETWORK_H */

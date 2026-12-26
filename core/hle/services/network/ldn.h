/**
 * Local wireless (§20): ldn:u, the service a title's "wireless play"
 * drives - host a network (access point) or find and join one (station).
 * Without it Mario Kart 8 Deluxe's Wireless Play asked sm for "ldn:u",
 * was refused, and stopped in svcBreak.
 *
 * The state machine the title steps through, over ldn_net.h's network
 * of consoles: a host's network lists itself as node 0 and the stations
 * that joined; a station's scans list the networks other consoles
 * advertised. The messages leave and arrive through network.c (a
 * transport carries them: WebRTC between browsers, NEXT.md §2); nothing
 * here connects anywhere (CLAUDE.md rule 9).
 *
 *   ldn:u 0 CreateUserLocalCommunicationService -> the service below.
 *   0 GetState, 1 GetNetworkInfo, 2 GetIpv4Address, 3 GetDisconnectReason,
 *   4 GetSecurityParameter, 5 GetNetworkConfig, 100 AttachStateChangeEvent,
 *   101 GetNetworkInfoLatestUpdate, 102/103 Scan(Private),
 *   104 SetWirelessControllerRestriction, 200/201 Open/CloseAccessPoint,
 *   202/203 CreateNetwork(Private), 204 DestroyNetwork, 205 Reject,
 *   206 SetAdvertiseData, 207 SetStationAcceptPolicy, 208/209 accept
 *   filter, 300/301 Open/CloseStation, 302/303 Connect(Private),
 *   304 Disconnect, 400 Initialize, 401 Finalize, 402 Initialize2.
 *
 * The Private pair carries a group on when its host leaves: one of the
 * others hosts under a session id they all derive from the old one, and
 * the rest join by that id instead of a scan result.
 */
#ifndef SWITCH_HLE_SERVICES_NETWORK_LDN_H
#define SWITCH_HLE_SERVICES_NETWORK_LDN_H

#include <stdbool.h>
#include <stdint.h>

#include "hle/kernel/event.h"
#include "hle/kernel/ipc.h"
#include "hle/services/network/ldn_net.h"
#include "hle/services/network/ldn_types.h"
#include "hle/services/sm/sm.h"

#define LDN_MODULE 203u
#define LDN_RESULT_BAD_STATE ((32u << 9) | LDN_MODULE)
#define LDN_RESULT_CONNECTION_FAILED ((64u << 9) | LDN_MODULE)
#define LDN_RESULT_NETWORK_NOT_FOUND ((67u << 9) | LDN_MODULE) /* titles call ConnectPrivate once more on it */

/* nn::ldn::State. */
typedef enum Ldn_Status {
  LDN_STATE_NONE = 0,
  LDN_STATE_INITIALIZED = 1,
  LDN_STATE_ACCESS_POINT = 2,
  LDN_STATE_ACCESS_POINT_CREATED = 3,
  LDN_STATE_STATION = 4,
  LDN_STATE_STATION_CONNECTED = 5,
  LDN_STATE_ERROR = 6,
} Ldn_Status;

/* network.c's pump: moves the network's traffic both ways before each
 * command (ldn_net messages, bsd: datagrams). */
typedef void (*Ldn_Pump)(void *user, uint64_t now);

typedef struct Ldn_State {
  Service_Interface creator; /* ldn:u */
  Service_Interface service; /* IUserLocalCommunicationService */
  Ldn_Status status;
  uint16_t disconnect_reason;
  Ldn_Network_Config config;   /* the hosted network's, as created */
  Ldn_Net net;                 /* the network itself, and the other consoles */
  uint8_t advertise[LDN_ADVERTISE_BYTES];
  uint16_t advertise_size;
  Kernel_Event *state_event;   /* AttachStateChangeEvent */
  Ldn_Pump pump;
  void *pump_user;
} Ldn_State;

/* `console_id`: names this console to the others (unique per browser tab). */
void ldn_init(Ldn_State *state, uint64_t console_id);

/* Moves the network's traffic and applies what it changed: the state
 * event fires on a new node list, a dropped station goes back to Station
 * (ldn.c). Called before each ldn: command and by network_update. */
void ldn_sync(HLE_Context *c, Ldn_State *state);

/* This console's address and subnet mask while it is in a network (an
 * access point that created one, or a connected station); false
 * otherwise. bsd: opens wireless-play sockets only then. */
bool ldn_address(const Ldn_State *state, uint32_t *ipv4, uint32_t *mask);
Error ldn_register(Ldn_State *state, SM_Registry *registry);

#endif /* SWITCH_HLE_SERVICES_NETWORK_LDN_H */

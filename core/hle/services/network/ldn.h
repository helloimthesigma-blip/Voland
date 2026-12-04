/**
 * Local wireless (§20): ldn:u, the service a title's "wireless play"
 * drives - host a network (access point) or find and join one (station).
 * Without it Mario Kart 8 Deluxe's Wireless Play asked sm for "ldn:u",
 * was refused, and stopped in svcBreak.
 *
 * This is the console side alone: the state machine the title steps
 * through, the network it hosts (itself as node 0) and scans that find
 * nothing. Carrying the network to other players (WebRTC, NEXT.md §2)
 * is a later layer; nothing here connects anywhere (CLAUDE.md rule 9).
 *
 *   ldn:u 0 CreateUserLocalCommunicationService -> the service below.
 *   0 GetState, 1 GetNetworkInfo, 2 GetIpv4Address, 3 GetDisconnectReason,
 *   4 GetSecurityParameter, 5 GetNetworkConfig, 100 AttachStateChangeEvent,
 *   101 GetNetworkInfoLatestUpdate, 102/103 Scan(Private) (none found),
 *   104 SetWirelessControllerRestriction, 200/201 Open/CloseAccessPoint,
 *   202/203 CreateNetwork(Private), 204 DestroyNetwork, 205 Reject,
 *   206 SetAdvertiseData, 207 SetStationAcceptPolicy, 208/209 accept
 *   filter, 300/301 Open/CloseStation, 302/303 Connect(Private) (no
 *   network to join), 304 Disconnect, 400 Initialize, 401 Finalize,
 *   402 Initialize2.
 */
#ifndef SWITCH_HLE_SERVICES_NETWORK_LDN_H
#define SWITCH_HLE_SERVICES_NETWORK_LDN_H

#include <stdbool.h>
#include <stdint.h>

#include "hle/kernel/event.h"
#include "hle/kernel/ipc.h"
#include "hle/services/sm/sm.h"

#define LDN_MODULE 203u
#define LDN_RESULT_BAD_STATE ((32u << 9) | LDN_MODULE)
#define LDN_RESULT_CONNECTION_FAILED ((64u << 9) | LDN_MODULE)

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

#define LDN_NODES_MAX 8u
#define LDN_USER_NAME_BYTES 0x21u
#define LDN_SSID_BYTES 0x21u
#define LDN_ADVERTISE_BYTES 0x180u
#define LDN_SECURITY_BYTES 0x10u
#define LDN_MAC_BYTES 6u

/* The wire structures (nn::ldn), packed by hand to their documented
 * sizes. */
typedef struct Ldn_Intent_Id {
  uint64_t local_communication_id;
  uint8_t reserved0[2];
  uint16_t scene_id;
  uint8_t reserved1[4];
} Ldn_Intent_Id; /* 0x10 */

typedef struct Ldn_Network_Config {
  Ldn_Intent_Id intent;
  uint16_t channel;
  uint8_t node_count_max;
  uint8_t reserved0;
  uint16_t local_communication_version;
  uint8_t reserved1[10];
} Ldn_Network_Config; /* 0x20 */

typedef struct Ldn_Security_Config {
  uint16_t security_mode;
  uint16_t passphrase_size;
  uint8_t passphrase[0x40];
} Ldn_Security_Config; /* 0x44 */

typedef struct Ldn_User_Config {
  char user_name[LDN_USER_NAME_BYTES];
  uint8_t reserved[0xF];
} Ldn_User_Config; /* 0x30 */

typedef struct Ldn_Node_Info {
  uint32_t ipv4;
  uint8_t mac[LDN_MAC_BYTES];
  int8_t node_id;
  uint8_t is_connected;
  char user_name[LDN_USER_NAME_BYTES];
  uint8_t reserved0;
  uint16_t local_communication_version;
  uint8_t reserved1[0x10];
} Ldn_Node_Info; /* 0x40 */

typedef struct Ldn_Network_Info {
  /* NetworkId */
  Ldn_Intent_Id intent;
  uint8_t session_id[0x10];
  /* CommonNetworkInfo */
  uint8_t bssid[LDN_MAC_BYTES];
  uint8_t ssid_length;
  char ssid[LDN_SSID_BYTES];
  int16_t channel;
  int8_t link_level;
  uint8_t network_type;
  uint8_t reserved0[4];
  /* LdnNetworkInfo */
  uint8_t security_parameter[LDN_SECURITY_BYTES];
  uint16_t security_mode;
  uint8_t station_accept_policy;
  uint8_t reserved1;
  uint8_t reserved2[2];
  uint8_t node_count_max;
  uint8_t node_count;
  Ldn_Node_Info nodes[LDN_NODES_MAX];
  uint8_t reserved3[2];
  uint16_t advertise_data_size;
  uint8_t advertise_data[LDN_ADVERTISE_BYTES];
  uint8_t reserved4[0x8C];
  uint64_t random_authentication_id;
} Ldn_Network_Info; /* 0x480 */

typedef struct Ldn_State {
  Service_Interface creator; /* ldn:u */
  Service_Interface service; /* IUserLocalCommunicationService */
  Ldn_Status status;
  uint16_t disconnect_reason;
  Ldn_Network_Config config;   /* the hosted network's, as created */
  Ldn_Network_Info network;    /* valid in ACCESS_POINT_CREATED */
  Kernel_Event *state_event;   /* AttachStateChangeEvent */
} Ldn_State;

void ldn_init(Ldn_State *state);

/* This console's address and subnet mask while it is in a network (an
 * access point that created one, or a connected station); false
 * otherwise. bsd: opens wireless-play sockets only then. */
bool ldn_address(const Ldn_State *state, uint32_t *ipv4, uint32_t *mask);
Error ldn_register(Ldn_State *state, SM_Registry *registry);

#endif /* SWITCH_HLE_SERVICES_NETWORK_LDN_H */

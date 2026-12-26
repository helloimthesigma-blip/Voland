/**
 * Local-wireless wire structures (nn::ldn), shared by the ldn: service
 * (ldn.h) and the messages between consoles (ldn_net.h). Packed by hand
 * to their documented sizes (asserted in ldn.c).
 */
#ifndef SWITCH_HLE_SERVICES_NETWORK_LDN_TYPES_H
#define SWITCH_HLE_SERVICES_NETWORK_LDN_TYPES_H

#include <stdint.h>

#define LDN_NODES_MAX 8u
#define LDN_USER_NAME_BYTES 0x21u
#define LDN_SSID_BYTES 0x21u
#define LDN_ADVERTISE_BYTES 0x180u
#define LDN_SECURITY_BYTES 0x10u
#define LDN_MAC_BYTES 6u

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

/* Names a session to those who were in it (GetSecurityParameter). */
typedef struct Ldn_Security_Parameter {
  uint8_t data[LDN_SECURITY_BYTES];
  uint8_t session_id[0x10];
} Ldn_Security_Parameter; /* 0x20 */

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

#endif /* SWITCH_HLE_SERVICES_NETWORK_LDN_TYPES_H */

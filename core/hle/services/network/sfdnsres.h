/**
 * sfdnsres - host name lookup (§20): what nn::socket's gethostbyname and
 * getaddrinfo ask. Every lookup is answered with "not found", as a normal
 * reply a title's own error path handles. Nothing is ever looked up: no
 * request leaves the emulator, here or later. §20's per-title overrides
 * would be consulted here; there is no table yet, as none ships.
 *
 *   2 GetHostByNameRequest, 3 GetHostByAddrRequest
 *       -> {u32 h_errno, u32 errno, u32 size 0}
 *   4 GetHostStringErrorRequest, 5 GetGaiStringErrorRequest {u32 code}
 *       -> the code's text in the buffer
 *   6 GetAddrInfoRequest -> {u32 errno, s32 result, u32 size 0}
 *   7 GetNameInfoRequest -> {u32 errno, s32 result}
 *   8 GetCancelHandleRequest -> u32, 9 CancelRequest
 *   10 GetHostByNameRequestWithOptions -> {u32 size 0, s32 h_errno, s32 errno}
 *   12 GetAddrInfoRequestWithOptions
 *       -> {u32 size 0, s32 result, s32 h_errno, s32 errno}
 */
#ifndef SWITCH_HLE_SERVICES_NETWORK_SFDNSRES_H
#define SWITCH_HLE_SERVICES_NETWORK_SFDNSRES_H

#include "hle/kernel/ipc.h"
#include "hle/services/sm/sm.h"

/* netdb.h, FreeBSD numbering. */
#define SFDNSRES_HOST_NOT_FOUND 1u
#define SFDNSRES_EAI_NONAME 8u

typedef struct Sfdnsres_State {
  Service_Interface service;
  uint32_t last_cancel_handle;
} Sfdnsres_State;

void sfdnsres_init(Sfdnsres_State *state);
Error sfdnsres_register(Sfdnsres_State *state, SM_Registry *registry);

#endif /* SWITCH_HLE_SERVICES_NETWORK_SFDNSRES_H */

/**
 * irs - the infrared camera of the right Joy-Con (§12). There is none: every
 * controller's camera reads "not connected", and what a game starts on one
 * never reports anything. A game may ask for a controller's camera handle while it starts
 * (GameMaker's does, for each) without ever using it; that works.
 *
 *   302/319 Activate(WithFunctionLevel), 303 Deactivate -> accepted
 *   304 GetIrsensorSharedMemoryHandle -> the status of each camera
 *   311 GetNpadIrCameraHandle -> {u8 player, u8 device type, u16 0}
 *   306-308, 312, 316, 317 start a processor -> accepted: the SDK's
 *     functions have no result to give and end the program on an error
 *   309 GetImageTransferProcessorState, 310 RunTeraPluginProcessor ->
 *     IRS_RESULT_NOT_CONNECTED, which the SDK returns to the game
 *   305/313/318 stop, 314 CheckFirmwareVersion, 315 SetFunctionLevel ->
 *     accepted
 *
 * Layouts and results from the public libnx (services/irs).
 */
#ifndef SWITCH_HLE_SERVICES_IRS_IRS_H
#define SWITCH_HLE_SERVICES_IRS_IRS_H

#include "hle/kernel/ipc.h"
#include "hle/kernel/shared_memory.h"
#include "hle/services/sm/sm.h"

#define IRS_SHARED_MEMORY_BYTES 0x8000u
#define IRS_CAMERAS 9u               /* controllers 1 to 8, handheld */
#define IRS_CAMERA_STRIDE 0xE30u     /* {u32 status, u32 internal, u32 mode, pad, readings} */
#define IRS_CAMERA_NOT_CONNECTED 2u  /* 0 there, 1 a controller without one */
#define IRS_MODULE 205u
#define IRS_RESULT_NOT_CONNECTED ((110u << 9) | IRS_MODULE)

typedef struct Irs_State {
  Service_Interface interface;
  Shared_Memory_Pool *pool;
  Kernel_Shared_Memory *shared_memory; /* created when first asked for */
} Irs_State;

void irs_init(Irs_State *state, Shared_Memory_Pool *pool);
Error irs_register(Irs_State *state, SM_Registry *registry);

#endif /* SWITCH_HLE_SERVICES_IRS_IRS_H */

/**
 * audin:u - microphones (§14). There are none: the list is empty and
 * opening one fails as it does for a device that is not there. The
 * browser's microphone is never asked for.
 *
 *   0/2 ListAudioIns(Auto), 4 ListAudioInsAutoFiltered -> u32 0
 *   1/3 OpenAudioIn(Auto) -> AUDIN_RESULT_NOT_FOUND
 */
#ifndef SWITCH_HLE_SERVICES_AUDIO_AUDIN_H
#define SWITCH_HLE_SERVICES_AUDIO_AUDIN_H

#include "hle/kernel/ipc.h"
#include "hle/services/sm/sm.h"

#define AUDIN_MODULE 153u
#define AUDIN_RESULT_NOT_FOUND ((1u << 9) | AUDIN_MODULE)

typedef struct Audin_State {
  Service_Interface manager;
} Audin_State;

void audin_init(Audin_State *state);
Error audin_register(Audin_State *state, SM_Registry *registry);

#endif /* SWITCH_HLE_SERVICES_AUDIO_AUDIN_H */

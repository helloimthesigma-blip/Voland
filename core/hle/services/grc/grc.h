/**
 * grc - the movie maker (§12): a title turning what it draws into a video
 * for the album. Super Smash Bros. Ultimate sets it up when a saved
 * replay's details open, before it asks whether a video could be made.
 *
 *   IApplicationFunctions 1000 CreateMovieMaker (am) -> am's IMovieMaker:
 *     0 GetGrcMovieMaker -> grcsrv's IMovieMaker; 1 GetLayerHandle.
 *   grcsrv IMovieMaker: 2 CreateVideoProxy -> IHOSBinderDriver (vi's);
 *     10/11 Open/CloseOffscreenLayer; 20-25 the recording; 30
 *     GetOffscreenLayerError; 41 the sound; 50/52 its two events.
 *
 * The set-up works - its SDK stops the title on any error there - and the
 * title gets a layer to draw into that no display shows (vi.h). Nothing is
 * encoded: the check before a recording (caps:u 130, social.c) refuses with
 * the album's own "no room" result, and so does the start of one (24).
 */
#ifndef SWITCH_HLE_SERVICES_GRC_GRC_H
#define SWITCH_HLE_SERVICES_GRC_GRC_H

#include "hle/kernel/event.h"
#include "hle/kernel/ipc.h"
#include "hle/services/vi/vi.h"

#define GRC_LAYER_HANDLE 0x47524300ull /* the one off-screen layer; clear of vi's and am's layer ids */
#define GRC_LAYER_WIDTH 1280u
#define GRC_LAYER_HEIGHT 720u
/* capsrv 206: the album has no room for the movie. */
#define GRC_RESULT_NO_ROOM (((uint32_t)22 << 9) | 206u)

typedef struct Grc_State {
  Service_Interface movie_maker; /* am's IMovieMaker */
  Service_Interface recorder;    /* grcsrv's IMovieMaker */
  Vi_State *vi;
  Kernel_Event *finish_ready_event; /* 50: never signalled, no recording ends */
  Kernel_Event *audio_ready_event;  /* 52: likewise */
} Grc_State;

void grc_init(Grc_State *state, Vi_State *vi);

/* The object CreateMovieMaker answers with (am.c). */
const Service_Interface *grc_movie_maker(const Grc_State *state);

#endif /* SWITCH_HLE_SERVICES_GRC_GRC_H */

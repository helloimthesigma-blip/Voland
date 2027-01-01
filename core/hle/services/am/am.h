/**
 * am - the applet manager (§12): "appletOE" (applications) and "appletAE"
 * (applets), and every interface their proxies hand out. This is the
 * service whose message loop tells a title it has focus; libnx's
 * appletInitialize and nn::oe both block on it before main runs.
 *
 *   appletOE 0 OpenApplicationProxy / appletAE 100/200/201/300/350
 *     Open*Proxy -> IApplicationProxy-shaped object:
 *       0 ICommonStateGetter   1 ISelfController   2 IWindowController
 *       3 IAudioController     4 IDisplayController
 *       11 ILibraryAppletCreator   20 IApplicationFunctions
 *       1000 IDebugFunctions   (applet-only getters answer the same set)
 *
 * State Voland presents: in focus from the first message (a
 * FocusStateChanged message is queued at open so titles that wait for it
 * see it), handheld operation mode, Normal performance mode, 1280x720 - or docked
 * (Console, Boost, 1920x1080) with HLE_Context.docked.
 * PopLaunchParameter has no data except the preselected user.
 *
 * The Capture button (am_capture_button): a title that asked for it
 * (ISelfController 18) gets message 90 and saves its own photo through
 * caps:su; any other title's screen is the host's to save, unless the title
 * forbade it (ISelfController 10). One that asked to be told
 * (ISelfController 100) gets message 92 once the picture is saved
 * (am_capture_saved).
 *
 * Library applets: storages a title pushes (PushInData, including
 * transfer-memory storages) are kept by the applet; Start runs it. The
 * software keyboard (0x11) becomes a pending text request the host
 * answers (am_text_request / am_text_respond: the web shell's dialog,
 * the CLI's --swkbd); it then completes with the keyboard's output
 * storage {u32 close result, UTF-16 text}. Controller support (0xC),
 * player select (0x10) and the rest complete at once with the outputs
 * their callers parse (the players there are, the local user) or none; web
 * and shop pages are closed at once by their exit button.
 * IStorage / IStorageAccessor are real.
 */
#ifndef SWITCH_HLE_SERVICES_AM_AM_H
#define SWITCH_HLE_SERVICES_AM_AM_H

#include <stdbool.h>
#include <stdint.h>

#include "hle/kernel/event.h"
#include "hle/kernel/ipc.h"
#include "hle/services/sm/sm.h"

#define AM_MODULE 128u
#define AM_RESULT_NO_MESSAGES ((3u << 9) | AM_MODULE)       /* 0x680 */
#define AM_RESULT_NO_DATA_IN_CHANNEL ((2u << 9) | AM_MODULE) /* 0x480 */
#define AM_RESULT_OUT_OF_BOUNDS ((503u << 9) | AM_MODULE)

#define AM_MESSAGE_QUEUE 16u
#define AM_MESSAGE_FOCUS_STATE_CHANGED 15u
#define AM_MESSAGE_OPERATION_MODE_CHANGED 30u
#define AM_MESSAGE_PERFORMANCE_MODE_CHANGED 31u
#define AM_MESSAGE_EXIT_REQUESTED 4u
#define AM_MESSAGE_CAPTURE_BUTTON_SHORT_PRESSED 90u
#define AM_MESSAGE_ALBUM_SCREENSHOT_TAKEN 92u
#define AM_SCREENSHOT_PERMISSION_DISABLE 2u /* SetScreenShotPermission: 0 inherit, 1 enable */
#define AM_FOCUS_IN_FOCUS 1u
#define AM_FOCUS_OUT_OF_FOCUS 2u /* a library applet is in front */
#define AM_OPERATION_MODE_HANDHELD 0u
#define AM_OPERATION_MODE_CONSOLE 1u
#define AM_PERFORMANCE_MODE_NORMAL 0u
#define AM_PERFORMANCE_MODE_BOOST 1u
#define AM_APPLET_RESOURCE_USER_ID 0x51u

#define AM_STORAGE_CAPACITY 32u
#define AM_STORAGE_MAX_BYTES 0x8000u /* software keyboard configs are the largest common storage */
#define AM_SAVE_DATA_SIZE ((uint64_t)64 * 1024 * 1024)    /* GetSaveDataSize: capacity reported */
#define AM_SAVE_JOURNAL_SIZE ((uint64_t)64 * 1024 * 1024)
#define AM_SAVE_ROOM ((uint64_t)128 * 1024 * 1024)        /* what all saves together may hold (EMULATOR_RAMFS_BYTES) */
#define AM_SAVE_KINDS 6u                                  /* SaveDataType: 1 a user's, 3 the console's, 5 a cache */
#define AM_SAVE_KIND_USER 1u
#define AM_EXECUTE_PROGRAM_INDEX 0u                       /* ExecuteProgram's kind: a program of this title, by its number */
#define AM_EXECUTE_RESTART 2u                             /* ... this one again */
#define AM_APPLET_CAPACITY 8u

#define AM_STORAGE_POOL_BYTES ((uint64_t)AM_STORAGE_CAPACITY * AM_STORAGE_MAX_BYTES)

#define AM_APPLET_STORAGES 8u
#define AM_TEXT_BYTES 2048u
#define AM_SWKBD_OUTPUT_BYTES 0x7D8u
#define AM_APPLET_SWKBD 0x11u
#define AM_APPLET_CONTROLLER 0x0Cu
#define AM_APPLET_ERROR 0x0Eu
#define AM_APPLET_PLAYER_SELECT 0x10u
#define AM_APPLET_MII_EDIT 0x12u
#define AM_APPLET_WEB 0x13u         /* News, a game's web pages */
#define AM_APPLET_OFFLINE_WEB 0x17u /* manuals and help pages shipped in the game */
#define AM_APPLET_SHOP 0x14u        /* the shop's page of a game or its add-ons */
#define AM_WEB_REPLY_BYTES 0x2000u        /* 0x13 since applet version 8.0.0: typed entries */
#define AM_WEB_FIXED_REPLY_BYTES 0x1010u  /* every other web page: a fixed struct */
/* Controller setup that wants more controllers than there are closes as
 * cancelled after this long: the title waits on it, and nothing else in it
 * runs. */
#define AM_CONTROLLER_WAIT_TICKS (30ull * 19200000ull)

typedef struct Am_Storage {
  bool in_use;
  bool retained;          /* held by a library applet: outlives the guest's handle */
  uint32_t size;
  uint64_t tmem_address;  /* transfer-memory storage: bytes live in guest memory */
  uint64_t tmem_size;
  uint8_t *data; /* AM_STORAGE_MAX_BYTES of the pool handed to am_init */
} Am_Storage;

typedef struct Am_Applet {
  bool in_use;
  uint32_t applet_id;
  Kernel_Event *state_event;
  Kernel_Event *out_event;
  Kernel_Event *interactive_out_event;
  bool started;
  bool completed;
  uint32_t min_players;          /* controller setup: how many it asks for (1 to 8) */
  uint32_t max_players;
  uint64_t give_up_ticks;        /* ...and when it closes with fewer; 0: not waiting for more */
  bool cancel_armed;             /* its B counts: it was up since setup opened */
  bool player_told;              /* ...what it waits for (log_tell), and not yet that it is over */
  uint32_t result;               /* GetResult */
  uint32_t in[AM_APPLET_STORAGES];   /* storage indices pushed in */
  uint32_t in_count;
  uint32_t out[AM_APPLET_STORAGES];  /* output queue */
  uint32_t out_head, out_count;
} Am_Applet;

/* A software-keyboard request waiting for the host. */
typedef struct Am_Text_Request {
  bool pending;
  uint32_t applet;               /* applet slot */
  char header[AM_TEXT_BYTES / 4u];
  char sub[AM_TEXT_BYTES / 4u];
  char guide[AM_TEXT_BYTES / 2u];
  char initial[AM_TEXT_BYTES];
  uint32_t max_length;           /* 0 = no limit */
  uint32_t min_length;
  bool password;
} Am_Text_Request;

/* What a press of the Capture button means. */
typedef enum Am_Capture {
  AM_CAPTURE_SCREEN = 0,  /* the host saves the picture on screen */
  AM_CAPTURE_GAME = 1,    /* the title was told, and saves its own photo */
  AM_CAPTURE_REFUSED = 2, /* the title allows no pictures now */
} Am_Capture;

struct Social_State;

typedef struct Am_State {
  struct Social_State *social; /* the Mii database MiiEdit adds to (am_set_social) */
  Service_Interface oe;
  Service_Interface ae;
  Service_Interface proxy;
  Service_Interface common_state_getter;
  Service_Interface self_controller;
  Service_Interface window_controller;
  Service_Interface audio_controller;
  Service_Interface display_controller;
  Service_Interface library_applet_creator;
  Service_Interface application_functions;
  Service_Interface debug_functions;
  Service_Interface storage;            /* object state = storage index */
  Service_Interface storage_accessor;   /* object state = storage index */
  Service_Interface library_applet_accessor; /* object state = applet index */
  const Service_Interface *movie_maker;      /* CreateMovieMaker's object (am_set_movie_maker) */

  uint32_t messages[AM_MESSAGE_QUEUE];
  uint32_t message_head;
  uint32_t message_count;
  Kernel_Event *message_event;
  Kernel_Event *launchable_event;
  Kernel_Event *suspended_tick_event;
  Kernel_Event *resolution_event;
  Kernel_Event *gpu_error_event;
  Kernel_Event *friend_invitation_event;
  Kernel_Event *notification_event;
  Kernel_Event *health_warning_event;
  Kernel_Event *event_210; /* IApplicationFunctions 210 (unnamed; never fires) */
  Kernel_Event *sleep_lock_event;
  float master_volume;
  uint32_t idle_time_extension;
  uint64_t next_layer_id;
  bool exit_locked;
  bool launched; /* the first proxy open queued FocusStateChanged */
  bool mode_read; /* the title asked its operation or performance mode: emulator_set_docked waits for a restart */
  uint32_t screenshot_permission; /* SetScreenShotPermission */
  bool capture_message_wanted;    /* SetRequiresCaptureButtonShortPressedMessage */
  bool album_taken_wanted;        /* SetAlbumImageTakenNotificationEnabled */
  uint64_t save_size[AM_SAVE_KINDS], save_journal[AM_SAVE_KINDS]; /* asked for with ExtendSaveData (0: never) */
  bool relaunch_wanted;           /* the title asked to be started again (am_relaunch_wanted) */
  bool preselected_user_popped; /* PopLaunchParameter(PreselectedUser) is one-shot */

  Am_Storage storages[AM_STORAGE_CAPACITY];
  Am_Applet applets[AM_APPLET_CAPACITY];
  Am_Text_Request text_request;
  uint64_t player_select_uid[2]; /* the user player select returns */
} Am_State;

/* `storage_pool`: AM_STORAGE_POOL_BYTES the caller owns (outlives state). */
void am_init(Am_State *state, uint8_t *storage_pool);
/* The Mii database MiiEdit's AppendMii adds to (NULL: it cancels). */
void am_set_social(Am_State *state, struct Social_State *social);
/* The movie maker CreateMovieMaker hands out (grc.h). */
void am_set_movie_maker(Am_State *state, const Service_Interface *movie_maker);
Error am_register(Am_State *state, SM_Registry *registry);

/* The pending software-keyboard request, or NULL. */
const Am_Text_Request *am_text_request(const Am_State *state);
/* Answers it: `accepted` false is the player cancelling. Completes the
 * keyboard applet (its state event fires; PopOutData returns the text). */
void am_text_respond(Am_State *state, HLE_Context *context, const char *utf8, bool accepted);

/* The controllers plugged in, also those whose npads the title does not
 * accept yet (hid_players). */
typedef struct Am_Controllers {
  uint32_t players;     /* one each */
  uint32_t first_npad;  /* NpadId of the first the title can read */
  bool cancel_held;     /* B on any of them */
} Am_Controllers;

/* A controller is there for the title to read (hid_update): controller
 * setup, which stays open while none is, answers and closes. One that asks
 * for more players than there are controllers waits for them, until B or
 * AM_CONTROLLER_WAIT_TICKS closes it as cancelled. */
void am_controller_available(Am_State *state, HLE_Context *context, const Am_Controllers *controllers);

/* A save state was loaded: the host took down what the player was told
 * before, so a wait the state holds is told again. */
void am_state_loaded(Am_State *state);

/* The title ended by asking to be started again (nn::oe::
 * RequestToRelaunchApplication: Super Smash Bros. Ultimate after a change of
 * its language). The host's to do. */
static inline bool am_relaunch_wanted(const Am_State *state) { return state->relaunch_wanted; }

/* Queues an applet message and signals the message event. */
void am_push_message(Am_State *state, HLE_Context *context, uint32_t message);

/* The player pressed the Capture button. Each message is queued at most
 * once, so presses a title never reads cannot fill the queue. `paused`:
 * the title is not told (it would take its photo when it goes on). */
Am_Capture am_capture_button(Am_State *state, HLE_Context *context, bool paused);
/* The host saved the picture on screen. */
void am_capture_saved(Am_State *state, HLE_Context *context);
/* The host gave up waiting for the title's photo and saved the screen: a
 * press the title has not read yet is taken off the queue. */
void am_capture_withdraw(Am_State *state);

#endif /* SWITCH_HLE_SERVICES_AM_AM_H */

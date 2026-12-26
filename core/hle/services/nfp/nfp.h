/**
 * nfp:user / nfp:sys - amiibo (§12). One virtual NFC reader (player 1's
 * controller) that the user can put an amiibo on: nfp_tap with the
 * figure's tag dump, nfp_remove to take it off.
 *
 * Voland never decrypts a dump (§1.6). It reads only the tag's plain
 * bytes: the 7-byte UID (bytes 0-2 and 4-7) and the 8-byte figure id
 * (0x54-0x5b: character, variant, figure type, model number, series), which
 * are all GetTagInfo and GetModelInfo report. The game's own data on the
 * figure (the application area) is kept by Voland in plain form, per UID;
 * a figure without one asks the game to create it, like a new amiibo. To
 * outlive the session the host stores each written area as an
 * NFP_AREA_RECORD (nfp_area_record, after every Create/Recreate/Flush)
 * and hands it back with the figure's next tap. The owner's registration lives in the tag's
 * encrypted part, which Voland does not read: every figure reports as
 * registered to the console's user (their Mii, nfp_set_owner) under the
 * nickname the host gives with the tap (the dump's file name, say),
 * registered today - Super Smash Bros. Ultimate makes no figure player
 * (FP) from an unregistered amiibo.
 *
 * IUser: 0 Initialize, 1 Finalize, 2 ListDevices, 3 StartDetection,
 * 4 StopDetection, 5 Mount, 6 Unmount, 7 OpenApplicationArea,
 * 8 GetApplicationArea, 9 SetApplicationArea, 10 Flush, 11 Restore,
 * 12 CreateApplicationArea, 13 GetTagInfo, 14 GetRegisterInfo,
 * 15 GetCommonInfo, 16 GetModelInfo, 17 AttachActivateEvent,
 * 18 AttachDeactivateEvent, 19 GetState, 20 GetDeviceState, 21 GetNpadId,
 * 22 GetApplicationAreaSize, 23 AttachAvailabilityChangeEvent,
 * 24 RecreateApplicationArea.
 *
 * The result codes are module 115's descriptions as games test them
 * (64 no such device, 73 wrong device state, 128 no
 * application area, 152 another title's area, 168 area exists); they are
 * not yet checked against a console.
 */
#ifndef SWITCH_HLE_SERVICES_NFP_NFP_H
#define SWITCH_HLE_SERVICES_NFP_NFP_H

#include <stdbool.h>
#include <stdint.h>

#include "hle/hle.h"
#include "hle/kernel/event.h"
#include "hle/kernel/ipc.h"
#include "hle/services/sm/sm.h"

#define NFP_PORTS 2u
#define NFP_MODULE 115u
#define NFP_RESULT(description) (((uint32_t)(description) << 9) | NFP_MODULE)
#define NFP_RESULT_DEVICE_NOT_FOUND NFP_RESULT(64)
#define NFP_RESULT_WRONG_AREA_SIZE NFP_RESULT(68)
#define NFP_RESULT_WRONG_DEVICE_STATE NFP_RESULT(73)
#define NFP_RESULT_NO_AREA NFP_RESULT(128)
#define NFP_RESULT_WRONG_AREA_ID NFP_RESULT(152)
#define NFP_RESULT_AREA_EXISTS NFP_RESULT(168)

/* GetState */
#define NFP_STATE_NONE 0u
#define NFP_STATE_INITIALIZED 1u
/* GetDeviceState */
#define NFP_DEVICE_INITIALIZED 0u
#define NFP_DEVICE_SEARCHING 1u
#define NFP_DEVICE_TAG_FOUND 2u
#define NFP_DEVICE_TAG_REMOVED 3u
#define NFP_DEVICE_TAG_MOUNTED 4u

/* The one reader's DeviceHandle (any value: the title only hands it back). */
#define NFP_DEVICE_HANDLE 0x564f4c4e44ull /* "DNLOV" */
#define NFP_UID_BYTES 7u
#define NFP_ID_BYTES 8u
/* Where a tag dump holds them: UID bytes 0-2 and 4-7 (3 and 8 are check
 * bytes), the figure id at 0x54. */
#define NFP_DUMP_UID_LOW 0u
#define NFP_DUMP_UID_HIGH 4u
#define NFP_DUMP_UID_LOW_BYTES 3u
#define NFP_DUMP_ID 0x54u
#define NFP_DUMP_MIN_BYTES (NFP_DUMP_ID + NFP_ID_BYTES)
#define NFP_AREA_BYTES 0xd8u
#define NFP_TAGS_HELD 8u /* figures whose application areas this session keeps */

/* RegisterInfo's nickname: up to 10 characters of UTF-8, NUL-terminated. */
#define NFP_NICKNAME_CHARS 10u
#define NFP_NICKNAME_BYTES (NFP_NICKNAME_CHARS * 4u + 1u)
#define NFP_MII_BYTES 0x58u /* nn::mii::CharInfo */

typedef struct Nfp_Tag {
  uint8_t uid[NFP_UID_BYTES];
  uint8_t id[NFP_ID_BYTES];
  char nickname[NFP_NICKNAME_BYTES];
} Nfp_Tag;

/* An application area as the host stores it (little-endian):
 *   +0 "VNFA"  +4 u8 version  +5 uid[7]  +12 u32 access id
 *   +16 u16 write counter  +18 u16 year  +20 u8 month  +21 u8 day
 *   +32 data[NFP_AREA_BYTES]   (the rest 0) */
#define NFP_AREA_RECORD_BYTES 0x100u
#define NFP_AREA_RECORD_MAGIC "VNFA"
#define NFP_AREA_RECORD_VERSION 1u
#define NFP_AREA_RECORD_UID 5u
#define NFP_AREA_RECORD_ACCESS_ID 12u
#define NFP_AREA_RECORD_COUNTER 16u
#define NFP_AREA_RECORD_DATE 18u
#define NFP_AREA_RECORD_DATA 32u

typedef struct Nfp_Area {
  bool used;
  uint8_t uid[NFP_UID_BYTES];
  uint32_t access_id;
  uint16_t write_counter;
  uint16_t year;
  uint8_t month, day;
  uint8_t data[NFP_AREA_BYTES];
} Nfp_Area;

/* nfp_tap / nfp_remove, applied by nfp_update. */
#define NFP_REQUEST_NONE 0u
#define NFP_REQUEST_TAP 1u
#define NFP_REQUEST_REMOVE 2u

typedef struct Nfp_State {
  Service_Interface ports[NFP_PORTS];
  Service_Interface user;
  Kernel_Event *activate;     /* a tag came within reach while searching */
  Kernel_Event *deactivate;   /* it went away */
  Kernel_Event *availability; /* never fires: the reader stays */
  uint32_t state;  /* NFP_STATE_* */
  uint32_t device; /* NFP_DEVICE_* */
  bool on_reader;  /* a figure sits on the reader */
  Nfp_Tag tag;
  uint32_t open_area; /* OpenApplicationArea's slot in areas, until Unmount (NFP_TAGS_HELD: none) */
  Nfp_Area areas[NFP_TAGS_HELD];
  uint32_t request; /* NFP_REQUEST_*, from the host */
  Nfp_Tag pending;
  bool pending_has_area; /* the tap brought a stored area (pending_area) */
  uint8_t pending_area[NFP_AREA_RECORD_BYTES];
  uint32_t written_area;   /* the slot the title last wrote (Create/Recreate/Flush) */
  uint32_t area_writes;    /* +1 per such write (the title's threads) */
  uint32_t exported_writes; /* area_writes when the record below was made */
  uint32_t record_seq;     /* seqlock over record: odd while nfp_update writes it */
  uint8_t record[NFP_AREA_RECORD_BYTES];
  uint16_t year; /* today, for the figure's write dates (nfp_set_date) */
  uint8_t month, day;
  uint8_t owner[NFP_MII_BYTES]; /* the registered owner's Mii (nfp_set_owner) */
} Nfp_State;

void nfp_init(Nfp_State *state);
/* A new process: the service starts over, the figure on the reader and
 * the application areas stay (they are the user's, not the title's). */
void nfp_restart(Nfp_State *state);
Error nfp_register(Nfp_State *state, SM_Registry *registry);

/* Any thread: a figure goes on the reader (false when `dump` is too short
 * to hold a UID and a figure id), or comes off it. The next nfp_update
 * tells the title. `nickname` (UTF-8; NULL or empty = "amiibo") is what
 * RegisterInfo reports, cut to NFP_NICKNAME_CHARS characters. `area` (NULL
 * = none) is the figure's stored NFP_AREA_RECORD: it becomes the figure's
 * application area unless this session already wrote a newer one. */
bool nfp_tap(Nfp_State *state, const uint8_t *dump, uint64_t size, const char *nickname, const uint8_t *area);
/* Any thread: the record of the area the title wrote last, into `out`.
 * Returns its sequence number (even, > 0; it changes with every write), or
 * 0 when nothing was written yet or nfp_update was mid-copy (ask again). */
uint32_t nfp_area_record(const Nfp_State *state, uint8_t out[NFP_AREA_RECORD_BYTES]);
/* `state` was just replaced by a save state's: the record and its sequence
 * number stay the running session's (`session`), so that the host does not
 * store the state's older area over a newer one. The title's next write is
 * exported as ever. */
void nfp_keep_record(Nfp_State *state, const Nfp_State *session);
void nfp_remove(Nfp_State *state);
/* The Mii every figure is registered to (the console user's). */
void nfp_set_owner(Nfp_State *state, const uint8_t mii[NFP_MII_BYTES]);
/* The date write dates take (CommonInfo's last write). */
void nfp_set_date(Nfp_State *state, int64_t unix_seconds);

/* The run loop, between guest runs: applies the host's tap or removal,
 * signals the title's events and refreshes the written-area record. */
void nfp_update(Nfp_State *state, HLE_Context *context);

#endif /* SWITCH_HLE_SERVICES_NFP_NFP_H */

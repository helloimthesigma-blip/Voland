#include "hle/services/social/social.h"

#include "common/log.h"
#include "hle/kernel/scheduler.h"
#include "hle/services/grc/grc.h"
#include "hle/services/service_util.h"
#include "hle/services/time/time.h"

#include <string.h>

static Social_State *state_of(Service_Object *self) { return (Social_State *)self->interface->service_state; }

static HLE_ServiceResult cmd_zero_u32(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)ipc_response_push_u32(res, 0);
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* prepo                                                               */
/* ------------------------------------------------------------------ */

static const Service_Command k_prepo_commands[] = {
    {10100, service_cmd_ok, "SaveReportOld"},
    {10101, service_cmd_ok, "SaveReportWithUserOld"},
    {10102, service_cmd_ok, "SaveReportOld2"},
    {10103, service_cmd_ok, "SaveReportWithUserOld2"},
    {10104, service_cmd_ok, "SaveReport"},
    {10105, service_cmd_ok, "SaveReportWithUser"},
    {10200, service_cmd_ok, "RequestImmediateTransmission"},
    {10300, cmd_zero_u32, "GetTransmissionStatus"},
    {10400, service_cmd_out_u64_zero, "GetSystemSessionId"},
    {20100, service_cmd_ok, "SaveSystemReport"},
    {20101, service_cmd_ok, "SaveSystemReportWithUser"},
    {30100, service_cmd_ok, "ClearStorage"},
    {40100, service_cmd_out_u8_false, "IsUserAgreementCheckEnabled"},
    {40101, service_cmd_ok, "SetUserAgreementCheckEnabled"},
};

/* ------------------------------------------------------------------ */
/* friends                                                             */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_friend_event(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)req;
  return service_push_event(c, res, &state_of(self)->friend_event);
}

/* GetCompletionEvent: signalled as it is handed out, so that no caller waits
 * on it for ever (Super Mario Odyssey's friend profiles, wanted only with
 * balloon data from online). The SDK asks for it before it sends the
 * request: woken this early, the caller finds the request not finished and
 * treats it as failed - on a console without friends or a network the
 * answer it would have had. */
static HLE_ServiceResult cmd_friend_done_event(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)req;
  Social_State *s = state_of(self);
  const HLE_ServiceResult result = service_push_event(c, res, &s->friend_done_event);
  if (result == HLE_RESULT_SUCCESS) hle_signal_event(c, s->friend_done_event);
  return result;
}

/* GetProfileList: nobody's profile is known; the records are all empty. */
static HLE_ServiceResult cmd_friend_profiles(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  (void)self;
  (void)res;
  static const uint8_t k_zero[0x100];
  const IPC_Buffer *out = service_out_buffer(req, 0);
  for (uint64_t at = 0; out && at < out->size; at += sizeof(k_zero)) {
    const uint64_t n = out->size - at < sizeof(k_zero) ? out->size - at : sizeof(k_zero);
    if (!error_is_ok(vmm_write_block(c->vmm, out->gva + at, k_zero, n))) return HLE_RESULT_INVALID_POINTER;
  }
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_create_friend_service(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                   IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->friend_service, 0);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_create_friend_notifications(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                         IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->friend_notifications, 0);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_no_notification(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)res;
  return FRIENDS_RESULT_NO_NOTIFICATION;
}

static const Service_Command k_friend_commands[] = {
    {0, cmd_create_friend_service, "CreateFriendService"},
    {1, cmd_create_friend_notifications, "CreateNotificationService"},
    {2, service_cmd_ok, "CreateDaemonSuspendSessionService"},
};

static const Service_Command k_friend_service_commands[] = {
    {0, cmd_friend_done_event, "GetCompletionEvent"},
    {1, service_cmd_ok, "Cancel"},
    {10100, cmd_zero_u32, "GetFriendListIds"},
    {10101, cmd_zero_u32, "GetFriendList"},
    {10102, service_cmd_ok, "UpdateFriendInfo"},
    {10110, service_cmd_ok, "GetFriendProfileImage"},
    {10120, service_cmd_out_u8_false, "IsFriendListCacheAvailable"},
    {10121, service_cmd_ok, "EnsureFriendListAvailable"},
    {10200, service_cmd_ok, "SendFriendRequestForApplication"},
    {10211, service_cmd_ok, "AddFacedFriendRequestForApplication"},
    {10400, cmd_zero_u32, "GetBlockedUserListIds"},
    {10420, service_cmd_out_u8_false, "IsBlockedUserListCacheAvailable"},
    {10421, service_cmd_ok, "EnsureBlockedUserListAvailable"},
    {10500, cmd_friend_profiles, "GetProfileList"},
    {10600, service_cmd_ok, "DeclareOpenOnlinePlaySession"},
    {10601, service_cmd_ok, "DeclareCloseOnlinePlaySession"},
    {10610, service_cmd_ok, "UpdateUserPresence"},
    {10700, service_cmd_ok, "GetPlayHistoryRegistrationKey"},
    {10701, service_cmd_ok, "GetPlayHistoryRegistrationKeyWithNetworkServiceAccountId"},
    {10702, service_cmd_ok, "AddPlayHistory"},
    {11000, service_cmd_ok, "GetProfileImageUrl"},
    {20100, cmd_zero_u32, "GetFriendCount"},
    {20101, cmd_zero_u32, "GetNewlyFriendCount"},
    {20102, service_cmd_ok, "GetFriendDetailedInfo"},
    {20103, service_cmd_ok, "SyncFriendList"},
    {20104, service_cmd_ok, "RequestSyncFriendList"},
    {20110, service_cmd_ok, "LoadFriendSetting"},
    {20200, cmd_zero_u32, "GetReceivedFriendRequestCount"},
    {20201, cmd_zero_u32, "GetFriendRequestList"},
    {20300, cmd_zero_u32, "GetFriendCandidateList"},
    {20400, cmd_zero_u32, "GetBlockedUserList"},
    {20401, service_cmd_ok, "SyncBlockedUserList"},
    {20500, service_cmd_ok, "GetProfileExtraList"},
    {20600, service_cmd_ok, "GetUserPresenceView"},
    {20700, cmd_zero_u32, "GetPlayHistoryList"},
    {20701, cmd_zero_u32, "GetPlayHistoryStatistics"},
    {20800, service_cmd_ok, "LoadUserSetting"},
    {20801, service_cmd_ok, "SyncUserSetting"},
    {20900, service_cmd_ok, "RequestListSummaryOverlayNotification"},
    {21000, service_cmd_ok, "GetExternalApplicationCatalog"},
    {30830, service_cmd_ok, "ClearPlayLog"},
};

static const Service_Command k_friend_notification_commands[] = {
    {0, cmd_friend_event, "GetEvent"},
    {1, service_cmd_ok, "Clear"},
    {2, cmd_no_notification, "Pop"},
};

/* ------------------------------------------------------------------ */
/* bcat                                                                */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_create_bcat_service(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                 IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->bcat_service, 0);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_create_bcat_storage(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                 IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->bcat_storage, 0);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_bcat_not_found(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)res;
  return BCAT_RESULT_NOT_FOUND;
}

static const Service_Command k_bcat_commands[] = {
    {0, cmd_create_bcat_service, "CreateBcatService"},
    {1, cmd_create_bcat_storage, "CreateDeliveryCacheStorageService"},
    {2, cmd_create_bcat_storage, "CreateDeliveryCacheStorageServiceWithApplicationId"},
};

static const Service_Command k_bcat_service_commands[] = {
    {10100, service_cmd_ok, "RequestSyncDeliveryCache"},
    {10101, service_cmd_ok, "RequestSyncDeliveryCacheWithDirectoryName"},
    {10200, service_cmd_ok, "CancelSyncDeliveryCacheRequest"},
    {20100, service_cmd_ok, "RequestSyncDeliveryCacheWithApplicationId"},
    {30100, service_cmd_ok, "SetPassphrase"},
    {30200, service_cmd_ok, "RegisterBackgroundDeliveryTask"},
    {30201, service_cmd_ok, "UnregisterBackgroundDeliveryTask"},
    {30202, service_cmd_ok, "BlockDeliveryTask"},
    {30203, service_cmd_ok, "UnblockDeliveryTask"},
    {30210, service_cmd_ok, "SetDeliveryTaskTimer"},
    {90100, cmd_zero_u32, "EnumerateBackgroundDeliveryTask"},
};

/* No delivery cache: nothing to open, no directories to list. */
static const Service_Command k_bcat_storage_commands[] = {
    {0, cmd_bcat_not_found, "CreateFileService"},
    {1, cmd_bcat_not_found, "CreateDirectoryService"},
    {10, cmd_zero_u32, "EnumerateDeliveryCacheDirectory"},
};

/* ------------------------------------------------------------------ */
/* caps (album)                                                        */
/* ------------------------------------------------------------------ */

#define CAPS_ALBUM_ENTRY_BYTES 0x20u

/* ApplicationAlbumEntry: what a title gets for a saved picture. */
#define CAPS_ENTRY_SIZE 0x00u
#define CAPS_ENTRY_ID 0x08u
#define CAPS_ENTRY_YEAR 0x10u /* u16, then month, day, hour, minute, second: u8 each */
#define CAPS_ENTRY_MONTH 0x12u
#define CAPS_ENTRY_DAY 0x13u
#define CAPS_ENTRY_HOUR 0x14u
#define CAPS_ENTRY_MINUTE 0x15u
#define CAPS_ENTRY_SECOND 0x16u
#define CAPS_ENTRY_DATE_ID 0x17u /* tells pictures of one second apart */
#define CAPS_ENTRY_STORAGE 0x18u
#define CAPS_ENTRY_VALID 0x1Fu
#define CAPS_STORAGE_SD 1u
#define CAPS_IMAGE_WIDTH 1280u
#define CAPS_IMAGE_HEIGHT 720u
#define CAPS_IMAGE_BYTES (CAPS_IMAGE_WIDTH * CAPS_IMAGE_HEIGHT * 4u)

/* SaveScreenShot*: the picture is the first send buffer large enough for
 * one (Ex1 and Ex2 send user data or a user list before it). */
static HLE_ServiceResult cmd_save_screenshot(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  /* Services run one at a time (the kernel lock); outside Social_State so
   * that save states do not carry it. */
  static uint8_t image[CAPS_IMAGE_BYTES];
  Social_State *s = state_of(self);
  const IPC_Buffer *source = NULL;
  for (uint32_t i = 0; i < req->send_count && !source; i++)
    if (req->sends[i].size >= CAPS_IMAGE_BYTES) source = &req->sends[i];
  if (!source) {
    log_warn("[caps] a picture to save came without 1280x720 RGBA8 pixels");
    return HLE_RESULT_INVALID_SIZE;
  }
  if (!error_is_ok(vmm_read_block(c->vmm, source->gva, image, sizeof(image)))) return HLE_RESULT_INVALID_POINTER;
  if (c->album_photo) c->album_photo(c->album_userdata, image, CAPS_IMAGE_WIDTH, CAPS_IMAGE_HEIGHT);
  if (++s->album_id == 0) s->album_id = 1;
  uint8_t entry[CAPS_ALBUM_ENTRY_BYTES] = {0};
  const uint64_t size = CAPS_IMAGE_BYTES, id = s->album_id;
  memcpy(entry + CAPS_ENTRY_SIZE, &size, sizeof(size));
  memcpy(entry + CAPS_ENTRY_ID, &id, sizeof(id));
  if (s->time) {
    const Time_Calendar now = time_to_calendar(time_local_now(s->time, c));
    const uint16_t year = (uint16_t)now.year;
    memcpy(entry + CAPS_ENTRY_YEAR, &year, sizeof(year));
    entry[CAPS_ENTRY_MONTH] = (uint8_t)now.month;
    entry[CAPS_ENTRY_DAY] = (uint8_t)now.day;
    entry[CAPS_ENTRY_HOUR] = (uint8_t)now.hour;
    entry[CAPS_ENTRY_MINUTE] = (uint8_t)now.minute;
    entry[CAPS_ENTRY_SECOND] = (uint8_t)now.second;
  }
  entry[CAPS_ENTRY_DATE_ID] = s->album_id;
  entry[CAPS_ENTRY_STORAGE] = CAPS_STORAGE_SD;
  entry[CAPS_ENTRY_VALID] = 1;
  (void)ipc_response_push_bytes(res, entry, sizeof(entry));
  return HLE_RESULT_SUCCESS;
}

static const Service_Command k_caps_su_commands[] = {
    {32, service_cmd_ok, "SetShimLibraryVersion"},
    {201, cmd_save_screenshot, "SaveScreenShot"},
    {203, cmd_save_screenshot, "SaveScreenShotEx0"},
    {205, cmd_save_screenshot, "SaveScreenShotEx1"},
    {210, cmd_save_screenshot, "SaveScreenShotEx2"},
};

/* {u8 contents type, u64 size, u64 aruid}: room for a movie of `size`
 * bytes? Movies are not recorded (grc.h), so there is none, and the title
 * says so instead of starting one. */
static HLE_ServiceResult cmd_precheck_contents(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)res;
  return GRC_RESULT_NO_ROOM;
}

static const Service_Command k_caps_u_commands[] = {
    {32, service_cmd_ok, "SetShimLibraryVersion"},
    {102, cmd_zero_u32, "GetAlbumContentsFileListForApplication"},
    {130, cmd_precheck_contents, "PrecheckToCreateContentsByAruid"},
    {142, cmd_zero_u32, "GetAlbumFileList3AaeAruid"},
    {143, cmd_zero_u32, "GetAlbumFileList4AaeUidAruid"},
};

/* ------------------------------------------------------------------ */
/* fatal                                                               */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_fatal(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)self;
  (void)res;
  uint32_t result = 0;
  (void)ipc_request_read_u32(req, 0, &result);
  log_error("[fatal] the title threw a fatal error: result 0x%x (module %u, description %u)", result, result & 0x1FFu,
            result >> 9);
  Sched_Thread *thread = scheduler_current(c->scheduler);
  c->scheduler->process_crashed = true;
  if (thread && thread->thread.cpu_state) c->scheduler->crash_pc = c->cpu_backend->get_pc(thread->thread.cpu_state);
  return HLE_RESULT_SUCCESS;
}

static const Service_Command k_fatal_commands[] = {
    {0, cmd_fatal, "ThrowFatal"},
    {1, cmd_fatal, "ThrowFatalWithPolicy"},
    {2, cmd_fatal, "ThrowFatalWithCpuContext"},
};

/* ------------------------------------------------------------------ */
/* mii                                                                 */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_mii_database(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->mii_database, 0);
  return HLE_RESULT_SUCCESS;
}

static const Service_Command k_mii_commands[] = {
    {0, cmd_mii_database, "GetDatabaseService"},
};

/* nn::mii::CharInfo (0x58 bytes): create id, UTF-16 name, then one byte
 * per facial parameter. Voland's own neutral Mii (not Nintendo's default
 * table): every parameter mid-range, so validity checks pass. */
#define MII_CHAR_INFO_BYTES 0x58u
#define MII_CREATE_ID_BYTES 16u
#define MII_NAME_OFFSET 0x10u
#define MII_PARAMS_OFFSET 0x26u
#define MII_FAVORITE_COLOR_OFFSET 0x27u
#define MII_GENDER_OFFSET 0x28u
#define MII_FAVORITE_COLORS 12u
#define MII_SOURCE_BYTES 4u
#define MII_SOURCE_DATABASE 0u      /* nn::mii::Source_Database */
#define MII_SOURCE_DEFAULT 1u       /* nn::mii::Source_Default */
#define MII_SOURCE_FLAG_DATABASE 1u /* SourceFlag_Database */
#define MII_SOURCE_FLAG_DEFAULT 2u  /* SourceFlag_Default */
#define MII_DEFAULT_COUNT 6u
static const uint8_t k_mii_params[MII_CHAR_INFO_BYTES - MII_PARAMS_OFFSET] = {
    /* font region, favorite color, gender, height, build, type, region move */
    0, 0, 0, 64, 64, 0, 0,
    /* faceline type, color, wrinkle, make */
    0, 0, 0, 0,
    /* hair type, color, flip */
    33, 1, 0,
    /* eye type, color, scale, aspect, rotate, x, y */
    2, 0, 4, 3, 4, 2, 12,
    /* eyebrow type, color, scale, aspect, rotate, x, y */
    6, 1, 4, 3, 6, 2, 10,
    /* nose type, scale, y */
    1, 4, 9,
    /* mouth type, color, scale, aspect, y */
    23, 0, 4, 3, 13,
    /* beard color, beard type, mustache type, mustache scale, mustache y */
    0, 0, 0, 4, 10,
    /* glasses type, color, scale, y */
    0, 0, 4, 10,
    /* mole type, scale, x, y */
    0, 4, 2, 20,
    /* reserved */
    0,
};

/* Voland's Mii number `index`: a version-4-style create id distinct per
 * index, the name "Mii", and the neutral parameters above (gender and
 * favourite colour vary, so a list of them is not six identical faces). */
static void mii_fill_named(uint8_t info[MII_CHAR_INFO_BYTES], uint32_t index, const char *name) {
  memset(info, 0, MII_CHAR_INFO_BYTES);
  for (uint32_t i = 0; i < MII_CREATE_ID_BYTES; i++) info[i] = (uint8_t)(0x56u + 0x1Du * i + index);
  info[6] = (uint8_t)((info[6] & 0x0Fu) | 0x40u);
  info[8] = (uint8_t)((info[8] & 0x3Fu) | 0x80u);
  for (uint32_t i = 0; name[i]; i++) info[MII_NAME_OFFSET + 2u * i] = (uint8_t)name[i];
  memcpy(info + MII_PARAMS_OFFSET, k_mii_params, sizeof(k_mii_params));
  info[MII_FAVORITE_COLOR_OFFSET] = (uint8_t)(index % MII_FAVORITE_COLORS);
  info[MII_GENDER_OFFSET] = (uint8_t)(index & 1u);
}
static void mii_fill(uint8_t info[MII_CHAR_INFO_BYTES], uint32_t index) { mii_fill_named(info, index, "Mii"); }

_Static_assert(SOCIAL_MII_CHAR_INFO_BYTES == MII_CHAR_INFO_BYTES, "social.h's CharInfo size");
void social_user_mii(uint8_t info[SOCIAL_MII_CHAR_INFO_BYTES]) {
  mii_fill_named(info, MII_DEFAULT_COUNT, "Player"); /* the first user Mii, as Get lists it */
}

static HLE_ServiceResult cmd_mii_build(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                       IPC_Response *res) {
  (void)c;
  (void)self;
  uint32_t index = 0;
  (void)ipc_request_read_u32(req, 0, &index);
  uint8_t info[MII_CHAR_INFO_BYTES];
  mii_fill(info, index);
  (void)ipc_response_push_bytes(res, info, sizeof(info));
  return HLE_RESULT_SUCCESS;
}

/* BuildRandom(s32 age, s32 gender, s32 race): a new Mii each time. Super
 * Smash Bros. Ultimate's random Mii Fighters were all the same one. The
 * parameters stay inside nn::mii's limits, and the sequence is the same in
 * every run. */
#define MII_ANY_GENDER 2u
#define MII_FACELINE_TYPES 12u
#define MII_FACELINE_COLORS 10u
#define MII_HAIR_TYPES 132u
#define MII_HAIR_COLORS 8u
#define MII_EYE_TYPES 60u
#define MII_EYE_COLORS 6u
#define MII_BODY_VALUES 128u /* height, build */
#define MII_HEIGHT_OFFSET 0x29u
#define MII_BUILD_OFFSET 0x2Au
#define MII_FACELINE_OFFSET 0x2Du /* type, then color */
#define MII_HAIR_OFFSET 0x31u     /* type, then color */
#define MII_EYE_OFFSET 0x34u      /* type, then color */
static HLE_ServiceResult cmd_mii_build_random(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)c;
  Social_State *s = state_of(self);
  uint32_t gender = MII_ANY_GENDER;
  (void)ipc_request_read_u32(req, 4, &gender);
  uint64_t random = ++s->random_miis * 0x9E3779B97F4A7C15ull; /* splitmix64 */
  uint8_t info[MII_CHAR_INFO_BYTES];
  mii_fill(info, 0);
  for (uint32_t i = 0; i < MII_CREATE_ID_BYTES; i++) {
    random = (random ^ (random >> 27)) * 0x94D049BB133111EBull;
    info[i] = (uint8_t)(random >> 56);
  }
  info[6] = (uint8_t)((info[6] & 0x0Fu) | 0x40u); /* a version 4 UUID, as the others' */
  info[8] = (uint8_t)((info[8] & 0x3Fu) | 0x80u);
  const struct { uint32_t offset, values; } k_varied[] = {
      {MII_FAVORITE_COLOR_OFFSET, MII_FAVORITE_COLORS}, {MII_GENDER_OFFSET, MII_ANY_GENDER},
      {MII_HEIGHT_OFFSET, MII_BODY_VALUES}, {MII_BUILD_OFFSET, MII_BODY_VALUES},
      {MII_FACELINE_OFFSET, MII_FACELINE_TYPES}, {MII_FACELINE_OFFSET + 1u, MII_FACELINE_COLORS},
      {MII_HAIR_OFFSET, MII_HAIR_TYPES}, {MII_HAIR_OFFSET + 1u, MII_HAIR_COLORS},
      {MII_EYE_OFFSET, MII_EYE_TYPES}, {MII_EYE_OFFSET + 1u, MII_EYE_COLORS},
  };
  for (uint32_t i = 0; i < sizeof(k_varied) / sizeof(k_varied[0]); i++) {
    random = (random ^ (random >> 27)) * 0x94D049BB133111EBull;
    info[k_varied[i].offset] = (uint8_t)((random >> 32) % k_varied[i].values);
  }
  if (gender < MII_ANY_GENDER) info[MII_GENDER_OFFSET] = (uint8_t)gender;
  (void)ipc_response_push_bytes(res, info, sizeof(info));
  return HLE_RESULT_SUCCESS;
}

/* The user database (SourceFlag bit 0) holds the Miis MiiEdit "created"
 * (social_mii_append), first; the console's default Miis are always there
 * (SourceFlag bit 1): Voland's own six, not Nintendo's. A title that
 * lists them (Mario Kart 8 Deluxe's racers) otherwise reads empty slots,
 * which nn::mii rejects, and later draws from uninitialized resources. */
static uint32_t mii_flag(const IPC_Request *req) {
  uint32_t flag = 0;
  (void)ipc_request_read_u32(req, 0, &flag);
  log_debug("[mii] list with source flag 0x%x", flag);
  return flag;
}
static uint32_t mii_user_count(const Social_State *s, uint32_t flag) {
  return (flag & MII_SOURCE_FLAG_DATABASE) ? s->user_mii_count : 0u;
}
static uint32_t mii_count(const Social_State *s, uint32_t flag) {
  return mii_user_count(s, flag) + ((flag & MII_SOURCE_FLAG_DEFAULT) ? MII_DEFAULT_COUNT : 0u);
}

static HLE_ServiceResult cmd_mii_get_count(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)c;
  (void)ipc_response_push_u32(res, mii_count(state_of(self), mii_flag(req)));
  return HLE_RESULT_SUCCESS;
}

/* IsUpdated(SourceFlag): the user database changed since the last ask. */
static HLE_ServiceResult cmd_mii_is_updated(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)c;
  Social_State *s = state_of(self);
  const bool updated = (mii_flag(req) & MII_SOURCE_FLAG_DATABASE) && s->user_miis_updated;
  if (updated) s->user_miis_updated = false;
  (void)ipc_response_push_u32(res, updated ? 1u : 0u);
  return HLE_RESULT_SUCCESS;
}

int32_t social_mii_append(Social_State *s) {
  if (s->user_mii_count >= SOCIAL_USER_MII_CAPACITY) return -1;
  s->user_miis_updated = true;
  return (int32_t)s->user_mii_count++;
}

/* Get (CharInfoElement: CharInfo, then u32 source) and Get1 (CharInfo). */
static HLE_ServiceResult mii_get(HLE_Context *c, const Social_State *s, const IPC_Request *req, IPC_Response *res,
                                 bool element) {
  const IPC_Buffer *buf = service_out_buffer(req, 0);
  const uint32_t stride = element ? MII_CHAR_INFO_BYTES + MII_SOURCE_BYTES : MII_CHAR_INFO_BYTES;
  const uint32_t flag = mii_flag(req), users = mii_user_count(s, flag);
  uint32_t count = mii_count(s, flag);
  if (!buf) count = 0;
  else if (buf->size / stride < count) count = (uint32_t)(buf->size / stride);
  for (uint32_t i = 0; i < count; i++) {
    uint8_t entry[MII_CHAR_INFO_BYTES + MII_SOURCE_BYTES];
    const bool user = i < users;
    if (user) mii_fill_named(entry, MII_DEFAULT_COUNT + i, "Player"); /* create ids after the defaults' */
    else mii_fill(entry, i - users);
    const uint32_t source = user ? MII_SOURCE_DATABASE : MII_SOURCE_DEFAULT;
    memcpy(entry + MII_CHAR_INFO_BYTES, &source, sizeof(source));
    if (!error_is_ok(vmm_write_block(c->vmm, buf->gva + (uint64_t)i * stride, entry, stride)))
      return HLE_RESULT_INVALID_POINTER;
  }
  (void)ipc_response_push_u32(res, count);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_mii_get(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  return mii_get(c, state_of(self), req, res, true);
}

static HLE_ServiceResult cmd_mii_get1(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  return mii_get(c, state_of(self), req, res, false);
}

/* nn::mii results (module 126, error codes 2126-xxxx). */
#define MII_RESULT_MODULE 126u
#define MII_RESULT_NOT_FOUND ((4u << 9) | MII_RESULT_MODULE)
#define MII_UPDATE_FLAG_OFFSET MII_CHAR_INFO_BYTES /* UpdateLatest: CharInfo, then SourceFlag */

/* Finds the Mii with `info`'s create id among those `flag` covers and
 * writes it as Get lists it to `out`; its user-database index to
 * `*user_index` (or UINT32_MAX for a default Mii). On a console the user
 * database outlives the game; here created Miis are not stored, but each
 * one's create id follows from its index (mii_fill_named), so a Mii an
 * earlier session made is recognised and comes back at that index. */
static bool mii_find(Social_State *s, const uint8_t info[MII_CHAR_INFO_BYTES], uint32_t flag,
                     uint8_t out[MII_CHAR_INFO_BYTES], uint32_t *user_index) {
  if (flag & MII_SOURCE_FLAG_DEFAULT) {
    for (uint32_t i = 0; i < MII_DEFAULT_COUNT; i++) {
      mii_fill(out, i);
      if (memcmp(out, info, MII_CREATE_ID_BYTES) != 0) continue;
      *user_index = UINT32_MAX;
      return true;
    }
  }
  if (!(flag & MII_SOURCE_FLAG_DATABASE)) return false;
  for (uint32_t i = 0; i < SOCIAL_USER_MII_CAPACITY; i++) {
    mii_fill_named(out, MII_DEFAULT_COUNT + i, "Player"); /* as Get lists it */
    if (memcmp(out, info, MII_CREATE_ID_BYTES) != 0) continue;
    if (i >= s->user_mii_count) {
      log_info("[mii] a Mii made in an earlier session is back in the database (index %u)", (unsigned)i);
      s->user_mii_count = i + 1u;
      s->user_miis_updated = true;
    }
    *user_index = i;
    return true;
  }
  return false;
}

/* UpdateLatest(CharInfo, SourceFlag) -> CharInfo: the database's current
 * copy of a Mii a title kept. Mario Kart 8 Deluxe refreshes its save's
 * player Mii this way at boot; a success with no reply gave it an empty
 * Mii, which it then looked up (GetIndex) and crashed on. */
static HLE_ServiceResult cmd_mii_update_latest(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)c;
  uint8_t info[MII_CHAR_INFO_BYTES], latest[MII_CHAR_INFO_BYTES];
  uint32_t flag = 0, index = 0;
  if (!error_is_ok(ipc_request_read_bytes(req, 0, info, sizeof(info))) ||
      !error_is_ok(ipc_request_read_u32(req, MII_UPDATE_FLAG_OFFSET, &flag)) ||
      !mii_find(state_of(self), info, flag, latest, &index)) {
    log_debug("[mii] UpdateLatest: no such Mii (source flag 0x%x)", flag);
    return MII_RESULT_NOT_FOUND;
  }
  (void)ipc_response_push_bytes(res, latest, sizeof(latest));
  return HLE_RESULT_SUCCESS;
}

/* GetIndex(CharInfo) -> s32: where a Mii sits in the user database;
 * NotFound for any other (the console's default Miis are not in it). */
static HLE_ServiceResult cmd_mii_get_index(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)c;
  uint8_t info[MII_CHAR_INFO_BYTES], found[MII_CHAR_INFO_BYTES];
  uint32_t index = 0;
  if (!error_is_ok(ipc_request_read_bytes(req, 0, info, sizeof(info))) ||
      !mii_find(state_of(self), info, MII_SOURCE_FLAG_DATABASE, found, &index)) {
    log_debug("[mii] GetIndex: not in the user database");
    return MII_RESULT_NOT_FOUND;
  }
  (void)ipc_response_push_u32(res, index);
  return HLE_RESULT_SUCCESS;
}

/* The created Miis and the default ones. Get2/Get3 (store-data forms)
 * list nothing yet. */
static const Service_Command k_mii_database_commands[] = {
    {0, cmd_mii_is_updated, "IsUpdated"},
    {1, service_cmd_out_u8_false, "IsFullDatabase"},
    {2, cmd_mii_get_count, "GetCount"},
    {3, cmd_mii_get, "Get"},
    {4, cmd_mii_get1, "Get1"},
    {5, cmd_mii_update_latest, "UpdateLatest"},
    {6, cmd_mii_build_random, "BuildRandom"},
    {7, cmd_mii_build, "BuildDefault"},
    {8, cmd_zero_u32, "Get2"},
    {9, cmd_zero_u32, "Get3"},
    {20, service_cmd_out_u8_false, "IsBrokenDatabaseWithClearFlag"},
    {21, cmd_mii_get_index, "GetIndex"},
    {22, service_cmd_ok, "SetInterfaceVersion"},
};

/* ------------------------------------------------------------------ */

void social_set_time(Social_State *s, const struct Time_State *time) { s->time = time; }

void social_init(Social_State *s) {
  memset(s, 0, sizeof(*s));
  static const char *const k_prepo[SOCIAL_PREPO_PORTS] = {"prepo:u", "prepo:a", "prepo:a2", "prepo:m", "prepo:s", "prepo:p"};
  for (uint32_t i = 0; i < SOCIAL_PREPO_PORTS; i++) s->prepo[i] = SERVICE_INTERFACE(k_prepo[i], k_prepo_commands, 0, s);
  static const char *const k_friend[SOCIAL_FRIEND_PORTS] = {"friend:u", "friend:v", "friend:m", "friend:s", "friend:a"};
  for (uint32_t i = 0; i < SOCIAL_FRIEND_PORTS; i++) s->friends[i] = SERVICE_INTERFACE(k_friend[i], k_friend_commands, 0, s);
  s->friend_service = SERVICE_INTERFACE("IFriendService", k_friend_service_commands, 0, s);
  s->friend_notifications = SERVICE_INTERFACE("INotificationService", k_friend_notification_commands, 0, s);
  static const char *const k_bcat[SOCIAL_BCAT_PORTS] = {"bcat:u", "bcat:s", "bcat:m", "bcat:a"};
  for (uint32_t i = 0; i < SOCIAL_BCAT_PORTS; i++) s->bcat[i] = SERVICE_INTERFACE(k_bcat[i], k_bcat_commands, 0, s);
  s->bcat_service = SERVICE_INTERFACE("IBcatService", k_bcat_service_commands, 0, s);
  s->bcat_storage = SERVICE_INTERFACE("IDeliveryCacheStorageService", k_bcat_storage_commands, 0, s);
  s->caps_su = SERVICE_INTERFACE("caps:su", k_caps_su_commands, 0, s);
  s->caps_u = SERVICE_INTERFACE("caps:u", k_caps_u_commands, 0, s);
  s->fatal = SERVICE_INTERFACE("fatal:u", k_fatal_commands, 0, s);
  static const char *const k_mii[SOCIAL_MII_PORTS] = {"mii:e", "mii:u"};
  for (uint32_t i = 0; i < SOCIAL_MII_PORTS; i++) s->mii[i] = SERVICE_INTERFACE(k_mii[i], k_mii_commands, 0, s);
  s->mii_database = SERVICE_INTERFACE("IDatabaseService", k_mii_database_commands, 0, s);
}

Error social_register(Social_State *s, SM_Registry *registry) {
  Error err = OK;
  for (uint32_t i = 0; i < SOCIAL_PREPO_PORTS && error_is_ok(err); i++) err = sm_registry_add(registry, s->prepo[i].name, &s->prepo[i]);
  for (uint32_t i = 0; i < SOCIAL_FRIEND_PORTS && error_is_ok(err); i++) err = sm_registry_add(registry, s->friends[i].name, &s->friends[i]);
  for (uint32_t i = 0; i < SOCIAL_BCAT_PORTS && error_is_ok(err); i++) err = sm_registry_add(registry, s->bcat[i].name, &s->bcat[i]);
  if (error_is_ok(err)) err = sm_registry_add(registry, "caps:su", &s->caps_su);
  if (error_is_ok(err)) err = sm_registry_add(registry, "caps:u", &s->caps_u);
  if (error_is_ok(err)) err = sm_registry_add(registry, "fatal:u", &s->fatal);
  for (uint32_t i = 0; i < SOCIAL_MII_PORTS && error_is_ok(err); i++) err = sm_registry_add(registry, s->mii[i].name, &s->mii[i]);
  return err;
}

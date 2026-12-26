/**
 * Online-adjacent system services big commercial titles open at start-up
 * (§12 stub tier). Voland is offline (§1.6, §20: no Nintendo servers), so
 * each answers as a console that is signed out and has nothing to report:
 * the titles' SDK initialisation succeeds and the features stay empty.
 *
 *   prepo:u/a/a2/m/s/p  play reports: every Save*Report is accepted and
 *        dropped; GetTransmissionStatus 0 (idle), GetSystemSessionId 0.
 *   friend:u/v/m/s/a    0 CreateFriendService -> IFriendService: no
 *        friends, no blocked users, presence and play-session declarations
 *        accepted, the completion event always signalled; 1 CreateNotification-
 *        Service -> INotificationService (event never fires, Pop: nothing).
 *   bcat:u/s/m/a        0 CreateBcatService -> IBcatService (requests
 *        accepted), 1/2 CreateDeliveryCacheStorageService(WithApplicationId)
 *        -> IDeliveryCacheStorageService: no delivery-cache directories;
 *        files and directories fail to open (NotFound).
 *   caps:su / caps:u    album: SetShimLibraryVersion accepted. SaveScreenShot*
 *        (201/203/205/210) hands the title's 1280x720 RGBA8 picture to the
 *        host (HLE_Context.album_photo) and answers with its album entry;
 *        the album itself lists nothing. 130, before a movie: no room.
 *   fatal:u             0/1/2 ThrowFatal*: the result is logged as an error
 *        and the process stops as crashed (a console shows the fatal screen).
 *   mii:e / mii:u       the Mii database: 0 GetDatabaseService ->
 *        IDatabaseService with no user Miis: IsUpdated / IsFullDatabase
 *        false, GetCount 0, Get* return none, SetInterfaceVersion accepted.
 *   (amiibo, nfp:user / nfp:sys: hle/services/nfp/nfp.h.)
 */
#ifndef SWITCH_HLE_SERVICES_SOCIAL_SOCIAL_H
#define SWITCH_HLE_SERVICES_SOCIAL_SOCIAL_H

#include "hle/kernel/event.h"
#include "hle/kernel/ipc.h"
#include "hle/services/sm/sm.h"

#define SOCIAL_PREPO_PORTS 6u
#define SOCIAL_FRIEND_PORTS 5u
#define SOCIAL_BCAT_PORTS 4u
#define SOCIAL_MII_PORTS 2u

#define BCAT_MODULE 122u
#define BCAT_RESULT_NOT_FOUND ((2u << 9) | BCAT_MODULE)
#define FRIENDS_MODULE 121u
#define FRIENDS_RESULT_NO_NOTIFICATION ((303u << 9) | FRIENDS_MODULE)

struct Time_State;

typedef struct Social_State {
  Service_Interface prepo[SOCIAL_PREPO_PORTS];
  Service_Interface friends[SOCIAL_FRIEND_PORTS];
  Service_Interface friend_service;
  Service_Interface friend_notifications;
  Kernel_Event *friend_event;
  Kernel_Event *friend_done_event; /* IFriendService's requests: always signalled (GetCompletionEvent) */
  Service_Interface bcat[SOCIAL_BCAT_PORTS];
  Service_Interface bcat_service;
  Service_Interface bcat_storage;
  Service_Interface caps_su;
  Service_Interface caps_u;
  Service_Interface fatal;
  Service_Interface mii[SOCIAL_MII_PORTS];
  Service_Interface mii_database;
  uint32_t user_mii_count; /* Miis "created" through MiiEdit: Voland-generated, not saved yet */
  uint32_t random_miis;    /* BuildRandom's so far this process */
  bool user_miis_updated;  /* IsUpdated(SourceFlag_Database) reports the change once */
  const struct Time_State *time; /* dates album entries (social_set_time) */
  uint8_t album_id;        /* the last album entry's, never 0 once one was made */
} Social_State;

/* nn::mii's database holds 100 Miis. */
#define SOCIAL_USER_MII_CAPACITY 100u

/* MiiEdit's AppendMii: a generated Mii joins the user database. Its index
 * there, or -1 when the database is full. */
int32_t social_mii_append(Social_State *state);

/* The console user's own Mii (nn::mii::CharInfo, SOCIAL_MII_CHAR_INFO_BYTES),
 * as the database lists it first: the owner amiibo report (nfp). */
#define SOCIAL_MII_CHAR_INFO_BYTES 0x58u
void social_user_mii(uint8_t info[SOCIAL_MII_CHAR_INFO_BYTES]);

void social_init(Social_State *state);
/* The clock that dates album entries (NULL: they carry no date). */
void social_set_time(Social_State *state, const struct Time_State *time);
Error social_register(Social_State *state, SM_Registry *registry);

#endif /* SWITCH_HLE_SERVICES_SOCIAL_SOCIAL_H */

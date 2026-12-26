#include "hle/services/nfp/nfp.h"

#include <string.h>

#include "common/log.h"
#include "hle/services/service_util.h"

static Nfp_State *state_of(Service_Object *self) { return (Nfp_State *)self->interface->service_state; }

/* Output layouts (the sizes titles pass for their buffers). */
#define NFP_TAG_INFO_BYTES 0x58u
#define NFP_TAG_INFO_UID_LENGTH 10u /* uid[10], then its length */
#define NFP_TAG_INFO_PROTOCOL 0x24u
#define NFP_TAG_INFO_TYPE 0x28u
#define NFP_PROTOCOL_TYPE_A 1u
#define NFP_TAG_TYPE_2 2u
#define NFP_COMMON_INFO_BYTES 0x40u
#define NFP_MODEL_INFO_BYTES 0x40u
#define NFP_CHARACTER_ID_BYTES 3u
#define NFP_REGISTER_INFO_BYTES 0x100u
#define NFP_REGISTER_INFO_DATE NFP_MII_BYTES          /* u16 year, u8 month, u8 day */
#define NFP_REGISTER_INFO_NAME (NFP_MII_BYTES + 4u)   /* char[41], then u8 font region */
#define NFP_AREA_VERSION_SWITCH 3u
#define NFP_NPAD_PLAYER_1 0u
#define NFP_YEAR_DEFAULT 2000u

static uint32_t read_device(const IPC_Request *req, uint64_t *handle) {
  if (!error_is_ok(ipc_request_read_u64(req, 0, handle))) return HLE_RESULT_INVALID_SIZE;
  return *handle == NFP_DEVICE_HANDLE ? HLE_RESULT_SUCCESS : NFP_RESULT_DEVICE_NOT_FOUND;
}

/* The device argument, and that a figure is mounted. */
static uint32_t mounted(Nfp_State *s, const IPC_Request *req) {
  uint64_t handle = 0;
  const uint32_t result = read_device(req, &handle);
  if (result != HLE_RESULT_SUCCESS) return result;
  return s->device == NFP_DEVICE_TAG_MOUNTED ? HLE_RESULT_SUCCESS : NFP_RESULT_WRONG_DEVICE_STATE;
}

static Nfp_Area *area_of(Nfp_State *s, const uint8_t uid[NFP_UID_BYTES]) {
  for (uint32_t i = 0; i < NFP_TAGS_HELD; i++)
    if (s->areas[i].used && memcmp(s->areas[i].uid, uid, NFP_UID_BYTES) == 0) return &s->areas[i];
  return NULL;
}

static Nfp_Area *open_area(Nfp_State *s) { return s->open_area < NFP_TAGS_HELD ? &s->areas[s->open_area] : NULL; }

/* The title wrote `a` to the figure: the host's record follows at the
 * next nfp_update. */
static void area_written(Nfp_State *s, Nfp_Area *a) {
  if (a->write_counter != UINT16_MAX) a->write_counter++;
  a->year = s->year;
  a->month = s->month;
  a->day = s->day;
  s->written_area = (uint32_t)(a - s->areas);
  s->area_writes++;
}

/* `uid`'s slot, or a cleared one for it (a free slot, else the oldest). */
static Nfp_Area *area_slot(Nfp_State *s, const uint8_t uid[NFP_UID_BYTES]) {
  Nfp_Area *a = area_of(s, uid);
  if (a) return a;
  for (uint32_t i = 0; i < NFP_TAGS_HELD && !a; i++)
    if (!s->areas[i].used) a = &s->areas[i];
  if (!a) a = &s->areas[0]; /* full: the oldest slot goes */
  memset(a, 0, sizeof(*a));
  a->used = true;
  memcpy(a->uid, uid, NFP_UID_BYTES);
  return a;
}

/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_create_user(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                         IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->user, 0);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_initialize(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)req;
  (void)res;
  Nfp_State *s = state_of(self);
  s->state = NFP_STATE_INITIALIZED;
  s->device = NFP_DEVICE_INITIALIZED;
  s->open_area = NFP_TAGS_HELD;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_finalize(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)req;
  (void)res;
  Nfp_State *s = state_of(self);
  s->state = NFP_STATE_NONE;
  s->device = NFP_DEVICE_INITIALIZED;
  s->open_area = NFP_TAGS_HELD;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_list_devices(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)self;
  const uint64_t handle = NFP_DEVICE_HANDLE;
  const uint32_t count = service_write_out(c, req, 0, &handle, sizeof(handle)) == sizeof(handle) ? 1u : 0u;
  (void)ipc_response_push_u32(res, count);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_start_detection(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  (void)res;
  Nfp_State *s = state_of(self);
  uint64_t handle = 0;
  const uint32_t result = read_device(req, &handle);
  if (result != HLE_RESULT_SUCCESS) return result;
  if (s->on_reader) {
    s->device = NFP_DEVICE_TAG_FOUND;
    hle_signal_event(c, s->activate);
  } else {
    s->device = NFP_DEVICE_SEARCHING;
  }
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_stop_detection(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)c;
  (void)res;
  Nfp_State *s = state_of(self);
  uint64_t handle = 0;
  const uint32_t result = read_device(req, &handle);
  if (result != HLE_RESULT_SUCCESS) return result;
  s->device = NFP_DEVICE_INITIALIZED;
  s->open_area = NFP_TAGS_HELD;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_mount(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)res;
  Nfp_State *s = state_of(self);
  uint64_t handle = 0;
  const uint32_t result = read_device(req, &handle);
  if (result != HLE_RESULT_SUCCESS) return result;
  if (s->device != NFP_DEVICE_TAG_FOUND && s->device != NFP_DEVICE_TAG_MOUNTED) return NFP_RESULT_WRONG_DEVICE_STATE;
  s->device = NFP_DEVICE_TAG_MOUNTED;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_unmount(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)res;
  Nfp_State *s = state_of(self);
  const uint32_t result = mounted(s, req);
  if (result != HLE_RESULT_SUCCESS) return result;
  s->device = NFP_DEVICE_TAG_FOUND;
  s->open_area = NFP_TAGS_HELD;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_open_area(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)res;
  Nfp_State *s = state_of(self);
  const uint32_t result = mounted(s, req);
  if (result != HLE_RESULT_SUCCESS) return result;
  uint32_t access_id = 0;
  if (!error_is_ok(ipc_request_read_u32(req, 8, &access_id))) return HLE_RESULT_INVALID_SIZE;
  Nfp_Area *a = area_of(s, s->tag.uid);
  if (!a) return NFP_RESULT_NO_AREA;
  if (a->access_id != access_id) return NFP_RESULT_WRONG_AREA_ID;
  s->open_area = (uint32_t)(a - s->areas);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_area(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  Nfp_State *s = state_of(self);
  const uint32_t result = mounted(s, req);
  if (result != HLE_RESULT_SUCCESS) return result;
  const Nfp_Area *a = open_area(s);
  if (!a) return NFP_RESULT_NO_AREA;
  const uint64_t n = service_write_out(c, req, 0, a->data, NFP_AREA_BYTES);
  (void)ipc_response_push_u32(res, (uint32_t)n);
  return HLE_RESULT_SUCCESS;
}

/* Set/Create/Recreate: the title's bytes into the area, the rest zero. */
static uint32_t fill_area(HLE_Context *c, const IPC_Request *req, Nfp_Area *a) {
  const IPC_Buffer *in = service_in_buffer(req, 0);
  if (in && in->size > NFP_AREA_BYTES) return NFP_RESULT_WRONG_AREA_SIZE;
  memset(a->data, 0, sizeof(a->data));
  (void)service_read_in(c, req, 0, a->data, NFP_AREA_BYTES);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_set_area(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)res;
  Nfp_State *s = state_of(self);
  const uint32_t result = mounted(s, req);
  if (result != HLE_RESULT_SUCCESS) return result;
  Nfp_Area *a = open_area(s);
  if (!a) return NFP_RESULT_NO_AREA;
  return fill_area(c, req, a);
}

static HLE_ServiceResult cmd_flush(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)res;
  Nfp_State *s = state_of(self);
  const uint32_t result = mounted(s, req);
  if (result != HLE_RESULT_SUCCESS) return result;
  Nfp_Area *a = open_area(s);
  if (a) area_written(s, a);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_restore(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)res;
  return mounted(state_of(self), req);
}

/* Create (12) refuses an existing area; Recreate (24) replaces it. */
static uint32_t create_area(HLE_Context *c, Nfp_State *s, const IPC_Request *req, bool replace) {
  const uint32_t result = mounted(s, req);
  if (result != HLE_RESULT_SUCCESS) return result;
  uint32_t access_id = 0;
  if (!error_is_ok(ipc_request_read_u32(req, 8, &access_id))) return HLE_RESULT_INVALID_SIZE;
  if (area_of(s, s->tag.uid) && !replace) return NFP_RESULT_AREA_EXISTS;
  Nfp_Area *a = area_slot(s, s->tag.uid);
  const uint32_t filled = fill_area(c, req, a);
  if (filled != HLE_RESULT_SUCCESS) return filled;
  a->access_id = access_id;
  area_written(s, a);
  log_info("[nfp] application area 0x%08x created on the figure", access_id);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_create_area(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)res;
  return create_area(c, state_of(self), req, false);
}

static HLE_ServiceResult cmd_recreate_area(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)res;
  return create_area(c, state_of(self), req, true);
}

static HLE_ServiceResult cmd_tag_info(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)res;
  Nfp_State *s = state_of(self);
  uint64_t handle = 0;
  const uint32_t result = read_device(req, &handle);
  if (result != HLE_RESULT_SUCCESS) return result;
  if (s->device != NFP_DEVICE_TAG_FOUND && s->device != NFP_DEVICE_TAG_MOUNTED) return NFP_RESULT_WRONG_DEVICE_STATE;
  uint8_t info[NFP_TAG_INFO_BYTES];
  memset(info, 0, sizeof(info));
  memcpy(info, s->tag.uid, NFP_UID_BYTES);
  info[NFP_TAG_INFO_UID_LENGTH] = NFP_UID_BYTES;
  const uint32_t protocol = NFP_PROTOCOL_TYPE_A, type = NFP_TAG_TYPE_2;
  memcpy(info + NFP_TAG_INFO_PROTOCOL, &protocol, sizeof(protocol));
  memcpy(info + NFP_TAG_INFO_TYPE, &type, sizeof(type));
  (void)service_write_out(c, req, 0, info, sizeof(info));
  return HLE_RESULT_SUCCESS;
}

/* GetRegisterInfo -> nn::nfp::RegisterInfo: the owner's Mii, the
 * registration date (today), the nickname (UTF-8), font region 0. */
static HLE_ServiceResult cmd_register_info(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)res;
  Nfp_State *s = state_of(self);
  const uint32_t result = mounted(s, req);
  if (result != HLE_RESULT_SUCCESS) return result;
  uint8_t info[NFP_REGISTER_INFO_BYTES];
  memset(info, 0, sizeof(info));
  memcpy(info, s->owner, NFP_MII_BYTES);
  memcpy(info + NFP_REGISTER_INFO_DATE, &s->year, sizeof(s->year));
  info[NFP_REGISTER_INFO_DATE + 2u] = s->month;
  info[NFP_REGISTER_INFO_DATE + 3u] = s->day;
  memcpy(info + NFP_REGISTER_INFO_NAME, s->tag.nickname, NFP_NICKNAME_BYTES);
  (void)service_write_out(c, req, 0, info, sizeof(info));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_common_info(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)res;
  Nfp_State *s = state_of(self);
  const uint32_t result = mounted(s, req);
  if (result != HLE_RESULT_SUCCESS) return result;
  const Nfp_Area *a = area_of(s, s->tag.uid);
  uint8_t info[NFP_COMMON_INFO_BYTES];
  memset(info, 0, sizeof(info));
  const uint16_t year = a ? a->year : s->year;
  const uint16_t counter = a ? a->write_counter : 0u, version = 0;
  const uint32_t size = NFP_AREA_BYTES;
  memcpy(info + 0, &year, sizeof(year));
  info[2] = a ? a->month : s->month;
  info[3] = a ? a->day : s->day;
  memcpy(info + 4, &counter, sizeof(counter));
  memcpy(info + 6, &version, sizeof(version));
  memcpy(info + 8, &size, sizeof(size));
  (void)service_write_out(c, req, 0, info, sizeof(info));
  return HLE_RESULT_SUCCESS;
}

/* The figure id as nn::nfp::ModelInfo: the character id and variant as
 * the tag's own three bytes (libnx: u8 character_id[3]; Mario Kart 8
 * Deluxe gives Link's figure, 01 00, the Luigi suit, 00 01, if the id is
 * byte-swapped), series, model number (big-endian on the tag; a host-order
 * number here - unverified by a game), figure type. */
static HLE_ServiceResult cmd_model_info(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)res;
  Nfp_State *s = state_of(self);
  const uint32_t result = mounted(s, req);
  if (result != HLE_RESULT_SUCCESS) return result;
  const uint8_t *id = s->tag.id;
  uint8_t info[NFP_MODEL_INFO_BYTES];
  memset(info, 0, sizeof(info));
  const uint16_t model = (uint16_t)((id[4] << 8) | id[5]);
  memcpy(info, id, NFP_CHARACTER_ID_BYTES); /* character id + variant, as on the tag */
  info[3] = id[6]; /* series */
  memcpy(info + 4, &model, sizeof(model));
  info[6] = id[3]; /* figure type */
  (void)service_write_out(c, req, 0, info, sizeof(info));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult attach(HLE_Context *c, const IPC_Request *req, IPC_Response *res, Kernel_Event **event) {
  uint64_t handle = 0;
  const uint32_t result = read_device(req, &handle);
  if (result != HLE_RESULT_SUCCESS) return result;
  return service_push_event(c, res, event);
}

static HLE_ServiceResult cmd_attach_activate(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  return attach(c, req, res, &state_of(self)->activate);
}

static HLE_ServiceResult cmd_attach_deactivate(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  return attach(c, req, res, &state_of(self)->deactivate);
}

static HLE_ServiceResult cmd_attach_availability(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                 IPC_Response *res) {
  (void)req;
  return service_push_event(c, res, &state_of(self)->availability);
}

static HLE_ServiceResult cmd_get_state(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u32(res, state_of(self)->state);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_device_state(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)c;
  uint64_t handle = 0;
  const uint32_t result = read_device(req, &handle);
  if (result != HLE_RESULT_SUCCESS) return result;
  (void)ipc_response_push_u32(res, state_of(self)->device);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_npad_id(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)self;
  uint64_t handle = 0;
  const uint32_t result = read_device(req, &handle);
  if (result != HLE_RESULT_SUCCESS) return result;
  (void)ipc_response_push_u32(res, NFP_NPAD_PLAYER_1);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_area_size(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  const uint32_t result = mounted(state_of(self), req);
  if (result != HLE_RESULT_SUCCESS) return result;
  (void)ipc_response_push_u32(res, NFP_AREA_BYTES);
  return HLE_RESULT_SUCCESS;
}

static const Service_Command k_nfp_commands[] = {
    {0, cmd_create_user, "CreateUserInterface"}, /* nfp:sys: CreateSystemInterface */
};

static const Service_Command k_user_commands[] = {
    {0, cmd_initialize, "Initialize"},
    {1, cmd_finalize, "Finalize"},
    {2, cmd_list_devices, "ListDevices"},
    {3, cmd_start_detection, "StartDetection"},
    {4, cmd_stop_detection, "StopDetection"},
    {5, cmd_mount, "Mount"},
    {6, cmd_unmount, "Unmount"},
    {7, cmd_open_area, "OpenApplicationArea"},
    {8, cmd_get_area, "GetApplicationArea"},
    {9, cmd_set_area, "SetApplicationArea"},
    {10, cmd_flush, "Flush"},
    {11, cmd_restore, "Restore"},
    {12, cmd_create_area, "CreateApplicationArea"},
    {13, cmd_tag_info, "GetTagInfo"},
    {14, cmd_register_info, "GetRegisterInfo"},
    {15, cmd_common_info, "GetCommonInfo"},
    {16, cmd_model_info, "GetModelInfo"},
    {17, cmd_attach_activate, "AttachActivateEvent"},
    {18, cmd_attach_deactivate, "AttachDeactivateEvent"},
    {19, cmd_get_state, "GetState"},
    {20, cmd_device_state, "GetDeviceState"},
    {21, cmd_npad_id, "GetNpadId"},
    {22, cmd_area_size, "GetApplicationAreaSize"},
    {23, cmd_attach_availability, "AttachAvailabilityChangeEvent"},
    {24, cmd_recreate_area, "RecreateApplicationArea"},
};

/* ------------------------------------------------------------------ */

void nfp_init(Nfp_State *s) {
  memset(s, 0, sizeof(*s));
  static const char *const k_ports[NFP_PORTS] = {"nfp:user", "nfp:sys"};
  for (uint32_t i = 0; i < NFP_PORTS; i++) s->ports[i] = SERVICE_INTERFACE(k_ports[i], k_nfp_commands, 0, s);
  s->user = SERVICE_INTERFACE("IUser", k_user_commands, 0, s);
  s->open_area = NFP_TAGS_HELD;
  s->year = NFP_YEAR_DEFAULT;
  s->month = 1;
  s->day = 1;
}

void nfp_restart(Nfp_State *s) {
  static Nfp_State kept;
  kept = *s;
  nfp_init(s);
  s->on_reader = kept.on_reader;
  s->tag = kept.tag;
  memcpy(s->areas, kept.areas, sizeof(s->areas));
  s->request = kept.request;
  s->pending = kept.pending;
  s->pending_has_area = kept.pending_has_area;
  memcpy(s->pending_area, kept.pending_area, sizeof(s->pending_area));
  s->written_area = kept.written_area;
  s->area_writes = kept.area_writes;
  s->exported_writes = kept.exported_writes;
  s->record_seq = kept.record_seq;
  memcpy(s->record, kept.record, sizeof(s->record));
  s->year = kept.year;
  s->month = kept.month;
  s->day = kept.day;
  memcpy(s->owner, kept.owner, sizeof(s->owner));
}

Error nfp_register(Nfp_State *s, SM_Registry *registry) {
  Error err = OK;
  for (uint32_t i = 0; i < NFP_PORTS && error_is_ok(err); i++) err = sm_registry_add(registry, s->ports[i].name, &s->ports[i]);
  return err;
}

/* `name` cut to NFP_NICKNAME_CHARS UTF-8 characters (never mid-character)
 * into `out`; NULL or empty gives "amiibo". */
static void copy_nickname(char out[NFP_NICKNAME_BYTES], const char *name) {
  memset(out, 0, NFP_NICKNAME_BYTES);
  if (!name || !name[0]) name = "amiibo";
  uint32_t chars = 0, at = 0;
  while (name[at] && chars < NFP_NICKNAME_CHARS) {
    uint32_t len = 1;
    while (len < 4u && ((uint8_t)name[at + len] & 0xC0u) == 0x80u) len++; /* continuation bytes */
    if (at + len >= NFP_NICKNAME_BYTES) break;
    memcpy(out + at, name + at, len);
    at += len;
    chars++;
  }
}

void nfp_set_owner(Nfp_State *s, const uint8_t mii[NFP_MII_BYTES]) {
  if (s && mii) memcpy(s->owner, mii, NFP_MII_BYTES);
}

bool nfp_tap(Nfp_State *s, const uint8_t *dump, uint64_t size, const char *nickname, const uint8_t *area) {
  if (!s || !dump || size < NFP_DUMP_MIN_BYTES) return false;
  copy_nickname(s->pending.nickname, nickname);
  s->pending_has_area = area != NULL;
  if (area) memcpy(s->pending_area, area, NFP_AREA_RECORD_BYTES);
  memcpy(s->pending.uid, dump + NFP_DUMP_UID_LOW, NFP_DUMP_UID_LOW_BYTES);
  memcpy(s->pending.uid + NFP_DUMP_UID_LOW_BYTES, dump + NFP_DUMP_UID_HIGH, NFP_UID_BYTES - NFP_DUMP_UID_LOW_BYTES);
  memcpy(s->pending.id, dump + NFP_DUMP_ID, NFP_ID_BYTES);
  __atomic_store_n(&s->request, NFP_REQUEST_TAP, __ATOMIC_RELEASE);
  return true;
}

void nfp_remove(Nfp_State *s) {
  if (s) __atomic_store_n(&s->request, NFP_REQUEST_REMOVE, __ATOMIC_RELEASE);
}

/* Days since 1970-01-01 to a civil date (proleptic Gregorian). */
#define DAY_SECONDS 86400
#define ERA_DAYS 146097
#define ERA_YEARS 400
void nfp_set_date(Nfp_State *s, int64_t unix_seconds) {
  if (!s || unix_seconds <= 0) return;
  const int64_t z = unix_seconds / DAY_SECONDS + 719468; /* days from 0000-03-01 */
  const int64_t era = z / ERA_DAYS;
  const int64_t doe = z - era * ERA_DAYS;
  const int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / (ERA_DAYS - 1)) / 365;
  const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const int64_t mp = (5 * doy + 2) / 153;
  const int64_t day = doy - (153 * mp + 2) / 5 + 1;
  const int64_t month = mp < 10 ? mp + 3 : mp - 9;
  const int64_t year = yoe + era * ERA_YEARS + (month <= 2 ? 1 : 0);
  s->year = (uint16_t)year;
  s->month = (uint8_t)month;
  s->day = (uint8_t)day;
}

static void put16(uint8_t *p, uint16_t v) { memcpy(p, &v, sizeof(v)); }
static uint16_t get16(const uint8_t *p) { uint16_t v; memcpy(&v, p, sizeof(v)); return v; }

/* The written area as a record, under the seqlock (nfp_area_record reads it). */
static void export_record(Nfp_State *s) {
  if (s->area_writes == s->exported_writes || s->written_area >= NFP_TAGS_HELD) return;
  const Nfp_Area *a = &s->areas[s->written_area];
  __atomic_add_fetch(&s->record_seq, 1u, __ATOMIC_ACQ_REL); /* odd: copying */
  memset(s->record, 0, sizeof(s->record));
  memcpy(s->record, NFP_AREA_RECORD_MAGIC, 4);
  s->record[4] = NFP_AREA_RECORD_VERSION;
  memcpy(s->record + NFP_AREA_RECORD_UID, a->uid, NFP_UID_BYTES);
  memcpy(s->record + NFP_AREA_RECORD_ACCESS_ID, &a->access_id, sizeof(a->access_id));
  put16(s->record + NFP_AREA_RECORD_COUNTER, a->write_counter);
  put16(s->record + NFP_AREA_RECORD_DATE, a->year);
  s->record[NFP_AREA_RECORD_DATE + 2u] = a->month;
  s->record[NFP_AREA_RECORD_DATE + 3u] = a->day;
  memcpy(s->record + NFP_AREA_RECORD_DATA, a->data, NFP_AREA_BYTES);
  __atomic_add_fetch(&s->record_seq, 1u, __ATOMIC_ACQ_REL); /* even: done */
  s->exported_writes = s->area_writes;
}

uint32_t nfp_area_record(const Nfp_State *s, uint8_t out[NFP_AREA_RECORD_BYTES]) {
  if (!s || !out) return 0;
  const uint32_t before = __atomic_load_n(&s->record_seq, __ATOMIC_ACQUIRE);
  if (before == 0 || (before & 1u)) return 0;
  memcpy(out, s->record, NFP_AREA_RECORD_BYTES);
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
  return __atomic_load_n(&s->record_seq, __ATOMIC_ACQUIRE) == before ? before : 0;
}

void nfp_keep_record(Nfp_State *s, const Nfp_State *session) {
  memcpy(s->record, session->record, sizeof(s->record));
  s->record_seq = session->record_seq;
  s->exported_writes = s->area_writes;
}

/* A stored area the tap brought: the figure's, unless this session holds a
 * newer one (a higher write counter) or the record is not for this figure. */
static void import_record(Nfp_State *s, const uint8_t *r) {
  if (memcmp(r, NFP_AREA_RECORD_MAGIC, 4) != 0 || r[4] != NFP_AREA_RECORD_VERSION ||
      memcmp(r + NFP_AREA_RECORD_UID, s->tag.uid, NFP_UID_BYTES) != 0) {
    log_warn("[nfp] the stored application area is not this figure's: ignored");
    return;
  }
  const uint16_t counter = get16(r + NFP_AREA_RECORD_COUNTER);
  const Nfp_Area *held = area_of(s, s->tag.uid);
  if (held && held->write_counter >= counter) return;
  Nfp_Area *a = area_slot(s, s->tag.uid);
  memcpy(&a->access_id, r + NFP_AREA_RECORD_ACCESS_ID, sizeof(a->access_id));
  a->write_counter = counter;
  a->year = get16(r + NFP_AREA_RECORD_DATE);
  a->month = r[NFP_AREA_RECORD_DATE + 2u];
  a->day = r[NFP_AREA_RECORD_DATE + 3u];
  memcpy(a->data, r + NFP_AREA_RECORD_DATA, NFP_AREA_BYTES);
  log_info("[nfp] the figure's stored application area 0x%08x is back (written %u times)", a->access_id, counter);
}

void nfp_update(Nfp_State *s, HLE_Context *c) {
  export_record(s);
  const uint32_t request = __atomic_exchange_n(&s->request, NFP_REQUEST_NONE, __ATOMIC_ACQUIRE);
  if (request == NFP_REQUEST_NONE) return;
  const bool searching = s->device == NFP_DEVICE_SEARCHING || s->device == NFP_DEVICE_TAG_REMOVED;
  if (request == NFP_REQUEST_TAP) {
    const bool other = s->on_reader && memcmp(s->tag.uid, s->pending.uid, NFP_UID_BYTES) != 0;
    if (other && (s->device == NFP_DEVICE_TAG_FOUND || s->device == NFP_DEVICE_TAG_MOUNTED)) {
      s->device = NFP_DEVICE_TAG_REMOVED; /* the old figure went first */
      s->open_area = NFP_TAGS_HELD;
      hle_signal_event(c, s->deactivate);
    }
    s->tag = s->pending;
    s->on_reader = true;
    if (s->pending_has_area) import_record(s, s->pending_area);
    log_info("[nfp] amiibo on the reader: figure %02x%02x%02x%02x-%02x%02x%02x%02x", s->tag.id[0], s->tag.id[1], s->tag.id[2],
             s->tag.id[3], s->tag.id[4], s->tag.id[5], s->tag.id[6], s->tag.id[7]);
    if (searching || other) {
      s->device = NFP_DEVICE_TAG_FOUND;
      hle_signal_event(c, s->activate);
    }
    return;
  }
  if (!s->on_reader) return;
  s->on_reader = false;
  log_info("[nfp] amiibo taken off the reader");
  if (s->device == NFP_DEVICE_TAG_FOUND || s->device == NFP_DEVICE_TAG_MOUNTED) {
    s->device = NFP_DEVICE_TAG_REMOVED;
    s->open_area = NFP_TAGS_HELD;
    hle_signal_event(c, s->deactivate);
  }
}

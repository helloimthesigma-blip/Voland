/**
 * am: appletOE/appletAE and the proxy's interfaces. Command ids per the
 * public libnx applet.c / switchbrew AM documentation. See am.h.
 */
#include "hle/services/am/am.h"

#include "common/log.h"
#include "hle/kernel/scheduler.h"
#include "hle/services/service_util.h"
#include "hle/services/acc/acc.h"
#include "hle/services/set/set.h"
#include "hle/kernel/handle_table.h"
#include "hle/kernel/transfer_memory.h"
#include "hle/services/social/social.h"

#define AM_DISPLAY_VERSION_BYTES 0x10u
#define AM_PSEUDO_DEVICE_ID_BYTES 0x10u
#define AM_NO_STORAGE UINT64_MAX

static Am_State *state_of(Service_Object *self) { return (Am_State *)self->interface->service_state; }

/* ------------------------------------------------------------------ */
/* Messages.                                                           */
/* ------------------------------------------------------------------ */

void am_push_message(Am_State *s, HLE_Context *c, uint32_t message) {
  if (s->message_count == AM_MESSAGE_QUEUE) return; /* full: drop, as the sysmodule does */
  s->messages[(s->message_head + s->message_count) % AM_MESSAGE_QUEUE] = message;
  s->message_count++;
  if (s->message_event) hle_signal_event(c, s->message_event);
}

/* Queues `message` unless it is waiting already. */
static void push_once(Am_State *s, HLE_Context *c, uint32_t message) {
  for (uint32_t i = 0; i < s->message_count; i++)
    if (s->messages[(s->message_head + i) % AM_MESSAGE_QUEUE] == message) return;
  am_push_message(s, c, message);
}

Am_Capture am_capture_button(Am_State *s, HLE_Context *c, bool paused) {
  if (s->capture_message_wanted && !paused) {
    push_once(s, c, AM_MESSAGE_CAPTURE_BUTTON_SHORT_PRESSED);
    return AM_CAPTURE_GAME;
  }
  return s->screenshot_permission == AM_SCREENSHOT_PERMISSION_DISABLE ? AM_CAPTURE_REFUSED : AM_CAPTURE_SCREEN;
}

void am_capture_saved(Am_State *s, HLE_Context *c) {
  if (s->album_taken_wanted) push_once(s, c, AM_MESSAGE_ALBUM_SCREENSHOT_TAKEN);
}

void am_capture_withdraw(Am_State *s) {
  uint32_t kept = 0;
  for (uint32_t i = 0; i < s->message_count; i++) {
    const uint32_t message = s->messages[(s->message_head + i) % AM_MESSAGE_QUEUE];
    if (message != AM_MESSAGE_CAPTURE_BUTTON_SHORT_PRESSED) s->messages[(s->message_head + kept++) % AM_MESSAGE_QUEUE] = message;
  }
  s->message_count = kept;
  if (!kept && s->message_event) s->message_event->signaled = false;
}

static HLE_ServiceResult cmd_get_event_handle(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)req;
  Am_State *s = state_of(self);
  const HLE_ServiceResult result = service_push_event(c, res, &s->message_event);
  if (result == HLE_RESULT_SUCCESS && s->message_count) hle_signal_event(c, s->message_event);
  return result;
}

static HLE_ServiceResult cmd_receive_message(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  (void)c;
  (void)req;
  Am_State *s = state_of(self);
  if (!s->message_count) return AM_RESULT_NO_MESSAGES;
  const uint32_t message = s->messages[s->message_head];
  s->message_head = (s->message_head + 1u) % AM_MESSAGE_QUEUE;
  s->message_count--;
  if (!s->message_count && s->message_event) s->message_event->signaled = false;
  (void)ipc_response_push_u32(res, message);
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Small value commands.                                               */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_set_screenshot_permission(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                       IPC_Response *res) {
  (void)c;
  (void)res;
  (void)ipc_request_read_u32(req, 0, &state_of(self)->screenshot_permission);
  return HLE_RESULT_SUCCESS;
}

/* A flag a title sets with one byte. */
static bool read_flag(const IPC_Request *req, bool before) {
  uint8_t value = before;
  (void)ipc_request_read_bytes(req, 0, &value, sizeof(value));
  return value != 0;
}

static HLE_ServiceResult cmd_set_capture_message(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                 IPC_Response *res) {
  (void)c;
  (void)res;
  Am_State *s = state_of(self);
  const bool wanted = read_flag(req, s->capture_message_wanted);
  if (wanted != s->capture_message_wanted)
    log_info("[am] the title %s the Capture button itself", wanted ? "handles" : "no longer handles");
  s->capture_message_wanted = wanted;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_set_album_notification(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                    IPC_Response *res) {
  (void)c;
  (void)res;
  Am_State *s = state_of(self);
  s->album_taken_wanted = read_flag(req, s->album_taken_wanted);
  return HLE_RESULT_SUCCESS;
}

/* The title's own shutter: the host saves the picture on screen. */
static HLE_ServiceResult cmd_save_current_screenshot(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                     IPC_Response *res) {
  (void)self;
  (void)req;
  (void)res;
  if (c->album_photo) c->album_photo(c->album_userdata, NULL, 0, 0);
  return HLE_RESULT_SUCCESS;
}

#define AM_VALUE_COMMAND(fn, push, value)                                                              \
  static HLE_ServiceResult fn(HLE_Context *c, Service_Object *self, const IPC_Request *req,          \
                              IPC_Response *res) {                                                   \
    (void)c;                                                                                         \
    (void)self;                                                                                      \
    (void)req;                                                                                       \
    (void)push(res, value);                                                                          \
    return HLE_RESULT_SUCCESS;                                                                       \
  }

static HLE_ServiceResult cmd_get_operation_mode(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)req;
  state_of(self)->mode_read = true;
  (void)ipc_response_push_u32(res, c->docked ? AM_OPERATION_MODE_CONSOLE : AM_OPERATION_MODE_HANDHELD); /* a u8 */
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_performance_mode(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                  IPC_Response *res) {
  (void)req;
  state_of(self)->mode_read = true;
  (void)ipc_response_push_u32(res, c->docked ? AM_PERFORMANCE_MODE_BOOST : AM_PERFORMANCE_MODE_NORMAL);
  return HLE_RESULT_SUCCESS;
}

/* Controller setup is in front of the title while it waits for a
 * controller (am_controller_available). */
static bool controller_setup_open(const Am_State *s) {
  for (uint32_t i = 0; i < AM_APPLET_CAPACITY; i++) {
    const Am_Applet *applet = &s->applets[i];
    if (applet->in_use && applet->applet_id == AM_APPLET_CONTROLLER && applet->started && !applet->completed) return true;
  }
  return false;
}

static HLE_ServiceResult cmd_get_focus_state(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u32(res, controller_setup_open(state_of(self)) ? AM_FOCUS_OUT_OF_FOCUS : AM_FOCUS_IN_FOCUS);
  return HLE_RESULT_SUCCESS;
}

AM_VALUE_COMMAND(cmd_get_aruid, ipc_response_push_u64, AM_APPLET_RESOURCE_USER_ID)
AM_VALUE_COMMAND(cmd_get_settings_platform_region, ipc_response_push_u32, 1u) /* Global */
AM_VALUE_COMMAND(cmd_get_previous_program_index, ipc_response_push_u32, UINT32_MAX) /* -1: none */
/* GetDesiredLanguage: the console's language if the title has it, else
 * its fallback (set_desired_language). */
static HLE_ServiceResult cmd_get_desired_language(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                  IPC_Response *res) {
  (void)self;
  (void)req;
  const uint32_t language = set_desired_language(c->language, c->supported_languages);
  const uint64_t code = set_language_code(language);
  char text[sizeof(code) + 1u];
  memcpy(text, &code, sizeof(code));
  text[sizeof(code)] = 0;
  log_info("[am] GetDesiredLanguage: %s (console language %u, the title's languages 0x%04x)", text, c->language,
           c->supported_languages);
  (void)ipc_response_push_u64(res, code);
  return HLE_RESULT_SUCCESS;
}
AM_VALUE_COMMAND(cmd_get_this_applet_kind, ipc_response_push_u64, 0) /* application */

static HLE_ServiceResult cmd_get_default_display_resolution(HLE_Context *c, Service_Object *self,
                                                            const IPC_Request *req, IPC_Response *res) {
  (void)self;
  (void)req;
  (void)ipc_response_push_u32(res, hle_display_width(c));
  (void)ipc_response_push_u32(res, hle_display_height(c));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_volume(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                        IPC_Response *res) {
  (void)c;
  (void)req;
  uint32_t bits = 0;
  memcpy(&bits, &state_of(self)->master_volume, sizeof(bits));
  (void)ipc_response_push_u32(res, bits);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_set_volume(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                        IPC_Response *res) {
  (void)c;
  (void)res;
  uint32_t bits = 0;
  if (error_is_ok(ipc_request_read_u32(req, 0, &bits))) memcpy(&state_of(self)->master_volume, &bits, sizeof(bits));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_illuminance(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  const float lux = 300.0f;
  uint32_t bits = 0;
  memcpy(&bits, &lux, sizeof(bits));
  (void)ipc_response_push_u32(res, bits);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_set_idle_extension(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)c;
  (void)res;
  (void)ipc_request_read_u32(req, 0, &state_of(self)->idle_time_extension);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_idle_extension(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u32(res, state_of(self)->idle_time_extension);
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Events handed out by getters.                                       */
/* ------------------------------------------------------------------ */

#define AM_EVENT_COMMAND(fn, field, signaled)                                                          \
  static HLE_ServiceResult fn(HLE_Context *c, Service_Object *self, const IPC_Request *req,          \
                              IPC_Response *res) {                                                   \
    (void)req;                                                                                       \
    Am_State *s = state_of(self);                                                                    \
    const HLE_ServiceResult result = service_push_event(c, res, &s->field);                          \
    if (result == HLE_RESULT_SUCCESS && (signaled)) hle_signal_event(c, s->field);                   \
    return result;                                                                                   \
  }

AM_EVENT_COMMAND(cmd_launchable_event, launchable_event, true)
AM_EVENT_COMMAND(cmd_suspended_tick_event, suspended_tick_event, false)
AM_EVENT_COMMAND(cmd_resolution_event, resolution_event, false)
AM_EVENT_COMMAND(cmd_gpu_error_event, gpu_error_event, false)
AM_EVENT_COMMAND(cmd_friend_invitation_event, friend_invitation_event, false)
AM_EVENT_COMMAND(cmd_notification_event, notification_event, false)
AM_EVENT_COMMAND(cmd_health_warning_event, health_warning_event, false)
AM_EVENT_COMMAND(cmd_event_210, event_210, false)
AM_EVENT_COMMAND(cmd_sleep_lock_event, sleep_lock_event, true)

/* ------------------------------------------------------------------ */
/* ISelfController.                                                    */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_exit(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)self;
  (void)req;
  (void)res;
  log_warn("[am] ISelfController::Exit");
  if (c->scheduler) c->scheduler->process_exited = true;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_lock_exit(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                       IPC_Response *res) {
  (void)c;
  (void)req;
  (void)res;
  state_of(self)->exit_locked = true;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_unlock_exit(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                         IPC_Response *res) {
  (void)c;
  (void)req;
  (void)res;
  state_of(self)->exit_locked = false;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_create_layer(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u64(res, state_of(self)->next_layer_id++);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_create_separable_layer(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                    IPC_Response *res) {
  (void)c;
  (void)req;
  Am_State *s = state_of(self);
  (void)ipc_response_push_u64(res, s->next_layer_id++);
  (void)ipc_response_push_u64(res, s->next_layer_id++);
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* IApplicationFunctions.                                              */
/* ------------------------------------------------------------------ */

/* The storages section defines storage_alloc; declared here for it. */
static uint64_t storage_alloc(Am_State *s, uint64_t size);

#define AM_LAUNCH_PARAMETER_PRESELECTED_USER 2u
#define AM_PRESELECTED_USER_MAGIC 0xC79497CAu
#define AM_PRESELECTED_USER_BYTES 0x88u

/* PopLaunchParameter: the preselected user once (the account the title
 * was launched for - acc's only user); nothing else is ever queued. */
static HLE_ServiceResult cmd_pop_launch_parameter(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                  IPC_Response *res) {
  (void)c;
  Am_State *s = state_of(self);
  uint32_t kind = 0;
  (void)ipc_request_read_u32(req, 0, &kind);
  if (kind != AM_LAUNCH_PARAMETER_PRESELECTED_USER || s->preselected_user_popped) return AM_RESULT_NO_DATA_IN_CHANNEL;
  const uint64_t index = storage_alloc(s, AM_PRESELECTED_USER_BYTES);
  if (index == AM_NO_STORAGE) return HLE_RESULT_OUT_OF_MEMORY;
  uint8_t *data = s->storages[index].data;
  const uint32_t magic = AM_PRESELECTED_USER_MAGIC;
  memcpy(data, &magic, sizeof(magic));
  data[4] = 1; /* is_account_selected */
  acc_user_uid(data + 8);
  s->preselected_user_popped = true;
  (void)ipc_response_push_object(res, &s->storage, index);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_display_version(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                 IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  char version[AM_DISPLAY_VERSION_BYTES];
  memset(version, 0, sizeof(version));
  memcpy(version, "1.0.0", sizeof("1.0.0"));
  (void)ipc_response_push_bytes(res, version, sizeof(version));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_pseudo_device_id(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                  IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  uint8_t id[AM_PSEUDO_DEVICE_ID_BYTES];
  memset(id, 0x56, sizeof(id));
  (void)ipc_response_push_bytes(res, id, sizeof(id));
  return HLE_RESULT_SUCCESS;
}

/* GetSaveDataSize (u8 type, uid) -> u64 size, u64 journal size: what the
 * title's save data holds. Voland's saves grow as needed, so this reports
 * a generous capacity, or what the title made it with ExtendSaveData in
 * this run; titles that check it before saving (SSBU asks at start-up)
 * then save instead of seeing no room. */
static void save_size_now(const Am_State *s, uint32_t kind, uint64_t *size, uint64_t *journal) {
  const bool extended = kind < AM_SAVE_KINDS && s->save_size[kind];
  *size = extended ? s->save_size[kind] : AM_SAVE_DATA_SIZE;
  *journal = extended ? s->save_journal[kind] : AM_SAVE_JOURNAL_SIZE;
}
static uint32_t save_kind(const IPC_Request *req) {
  uint32_t word = 0;
  (void)ipc_request_read_u32(req, 0, &word);
  return word & 0xFFu;
}
static HLE_ServiceResult cmd_get_save_data_size(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)c;
  uint64_t size, journal;
  save_size_now(state_of(self), save_kind(req), &size, &journal);
  (void)ipc_response_push_u64(res, size);
  (void)ipc_response_push_u64(res, journal);
  return HLE_RESULT_SUCCESS;
}

/* GetSaveDataSizeMax -> u64 size, u64 journal size: what the title's
 * control data allows a user's save to become, and never less than it is.
 * (What the console says for a title that names no maximum is not known.) */
static HLE_ServiceResult cmd_get_save_data_size_max(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                    IPC_Response *res) {
  (void)req;
  uint64_t size, journal;
  save_size_now(state_of(self), AM_SAVE_KIND_USER, &size, &journal);
  (void)ipc_response_push_u64(res, c->save_size_max > size ? c->save_size_max : size);
  (void)ipc_response_push_u64(res, c->save_journal_max > journal ? c->save_journal_max : journal);
  return HLE_RESULT_SUCCESS;
}

/* CreateApplicationAndRequestToStart (u64 application id, 0 = this title)
 * and CreateApplicationAndPushAndRequestToStart (with a launch parameter):
 * the title is ended and started - Super Smash Bros. Ultimate after a
 * change of its language, once it has saved. Voland starts no title from
 * another: it ends this one, and the host starts it again. */
static HLE_ServiceResult cmd_request_to_start(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)res;
  uint64_t id = 0;
  if (!error_is_ok(ipc_request_read_u64(req, 0, &id))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  if (id == 0) {
    log_notice("the game asked to be started again");
    state_of(self)->relaunch_wanted = true;
  } else {
    log_notice("the game asked for another title (%016llx) to be started: open it from the library", (unsigned long long)id);
  }
  if (c->scheduler) c->scheduler->process_exited = true;
  return HLE_RESULT_SUCCESS;
}

/* EnsureSaveData -> u64 required size (0: nothing to do). */
static HLE_ServiceResult cmd_ensure_save_data(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  return service_cmd_out_u64_zero(c, self, req, res);
}

/* CreateCacheStorage(u16 index, s64 size, s64 journal) -> u32 target
 * media (padded to 8), u64 required size. Saves (cache ones included)
 * are created on first open, so this only reports success on NAND. */
#define AM_CACHE_TARGET_NAND 1u

static HLE_ServiceResult cmd_create_cache_storage(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                  IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)ipc_response_push_u64(res, AM_CACHE_TARGET_NAND);
  (void)ipc_response_push_u64(res, 0);
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Storages.                                                           */
/* ------------------------------------------------------------------ */

static Am_Storage *storage_of(Am_State *s, uint64_t index) {
  if (index >= AM_STORAGE_CAPACITY || !s->storages[index].in_use) return NULL;
  return &s->storages[index];
}

static uint64_t storage_alloc(Am_State *s, uint64_t size) {
  if (size > AM_STORAGE_MAX_BYTES) return AM_NO_STORAGE;
  for (uint32_t i = 0; i < AM_STORAGE_CAPACITY; i++) {
    if (s->storages[i].in_use || !s->storages[i].data) continue;
    s->storages[i].in_use = true;
    s->storages[i].retained = false;
    s->storages[i].tmem_address = 0;
    s->storages[i].tmem_size = 0;
    s->storages[i].size = (uint32_t)size;
    memset(s->storages[i].data, 0, AM_STORAGE_MAX_BYTES);
    return i;
  }
  return AM_NO_STORAGE;
}

/* An IStorage and its accessors share one backing slot; the slot frees
 * when the IStorage closes (accessors close first in practice). */
static void storage_on_close(void *service_state, uint64_t object_state) {
  Am_State *s = (Am_State *)service_state;
  if (object_state < AM_STORAGE_CAPACITY && !s->storages[object_state].retained) s->storages[object_state].in_use = false;
}

static uint64_t storage_size(const Am_Storage *storage) {
  return storage->tmem_address ? storage->tmem_size : storage->size;
}

/* Copies storage bytes out (host side). Returns false out of range. */
static bool storage_read(HLE_Context *c, const Am_Storage *storage, uint64_t offset, void *out, uint64_t size) {
  if (offset > storage_size(storage) || size > storage_size(storage) - offset) return false;
  if (storage->tmem_address) return error_is_ok(vmm_read_block(c->vmm, storage->tmem_address + offset, out, size));
  memcpy(out, storage->data + offset, (size_t)size);
  return true;
}

static HLE_ServiceResult cmd_create_storage(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)c;
  Am_State *s = state_of(self);
  uint64_t size = 0;
  if (!error_is_ok(ipc_request_read_u64(req, 0, &size))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  const uint64_t index = storage_alloc(s, size);
  if (index == AM_NO_STORAGE) {
    log_warn("[am] CreateStorage(0x%llx): no storage slot", (unsigned long long)size);
    return HLE_RESULT_OUT_OF_MEMORY;
  }
  (void)ipc_response_push_object(res, &s->storage, index);
  return HLE_RESULT_SUCCESS;
}

/* CreateTransferMemoryStorage {u8 writable, pad, u64 size} / CreateHandle-
 * Storage {u64 size} + the transfer memory's handle: a storage whose bytes
 * stay in guest memory. */
static HLE_ServiceResult create_tmem_storage(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res, uint32_t size_offset) {
  Am_State *s = state_of(self);
  uint64_t size = 0;
  if (!error_is_ok(ipc_request_read_u64(req, size_offset, &size))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  if (req->copy_handle_count < 1u) return HLE_RESULT_INVALID_HANDLE;
  const Kernel_Transfer_Memory *tmem = (const Kernel_Transfer_Memory *)handle_table_get(
      &c->process->handles, req->copy_handles[0], KERNEL_OBJECT_TRANSFER_MEMORY);
  if (!tmem) return HLE_RESULT_INVALID_HANDLE;
  const uint64_t index = storage_alloc(s, 0);
  if (index == AM_NO_STORAGE) return HLE_RESULT_OUT_OF_MEMORY;
  s->storages[index].tmem_address = tmem->address;
  s->storages[index].tmem_size = size < tmem->size ? size : tmem->size;
  (void)ipc_response_push_object(res, &s->storage, index);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_create_tmem_storage(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                 IPC_Response *res) {
  return create_tmem_storage(c, self, req, res, 8);
}

static HLE_ServiceResult cmd_create_handle_storage(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                   IPC_Response *res) {
  return create_tmem_storage(c, self, req, res, 0);
}

static HLE_ServiceResult cmd_storage_open(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)c;
  (void)req;
  Am_State *s = state_of(self);
  if (!storage_of(s, self->state)) return HLE_RESULT_INVALID_STATE;
  (void)ipc_response_push_object(res, &s->storage_accessor, self->state);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_storage_get_size(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)c;
  (void)req;
  const Am_Storage *storage = storage_of(state_of(self), self->state);
  if (!storage) return HLE_RESULT_INVALID_STATE;
  (void)ipc_response_push_u64(res, storage_size(storage));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult storage_io(HLE_Context *c, Service_Object *self, const IPC_Request *req, bool write) {
  Am_Storage *storage = storage_of(state_of(self), self->state);
  if (!storage) return HLE_RESULT_INVALID_STATE;
  uint64_t offset = 0;
  if (!error_is_ok(ipc_request_read_u64(req, 0, &offset))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  const IPC_Buffer *buf = write ? service_in_buffer(req, 0) : service_out_buffer(req, 0);
  if (!buf) return HLE_RESULT_SUCCESS;
  if (offset > storage_size(storage) || buf->size > storage_size(storage) - offset) return AM_RESULT_OUT_OF_BOUNDS;
  if (storage->tmem_address) {
    /* Guest memory to guest memory, through a small bounce buffer. */
    uint8_t bounce[0x400];
    for (uint64_t done = 0; done < buf->size;) {
      const uint64_t n = buf->size - done < sizeof(bounce) ? buf->size - done : sizeof(bounce);
      const uint64_t from = write ? buf->gva + done : storage->tmem_address + offset + done;
      const uint64_t to = write ? storage->tmem_address + offset + done : buf->gva + done;
      if (!error_is_ok(vmm_read_block(c->vmm, from, bounce, n)) || !error_is_ok(vmm_write_block(c->vmm, to, bounce, n)))
        return HLE_RESULT_INVALID_POINTER;
      done += n;
    }
    return HLE_RESULT_SUCCESS;
  }
  const Error err = write ? vmm_read_block(c->vmm, buf->gva, storage->data + offset, buf->size)
                          : vmm_write_block(c->vmm, buf->gva, storage->data + offset, buf->size);
  return error_is_ok(err) ? HLE_RESULT_SUCCESS : HLE_RESULT_INVALID_POINTER;
}

static HLE_ServiceResult cmd_storage_write(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)res;
  return storage_io(c, self, req, true);
}

static HLE_ServiceResult cmd_storage_read(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)res;
  return storage_io(c, self, req, false);
}

/* ------------------------------------------------------------------ */
/* Library applets.                                                    */
/* ------------------------------------------------------------------ */

static Am_Applet *applet_of(Am_State *s, uint64_t index) {
  if (index >= AM_APPLET_CAPACITY || !s->applets[index].in_use) return NULL;
  return &s->applets[index];
}

static void release_storage(Am_State *s, uint32_t index) {
  if (index < AM_STORAGE_CAPACITY) {
    s->storages[index].retained = false;
    s->storages[index].in_use = false;
  }
}

/* Takes away what the player was told `applet` waits for. */
static void wait_is_over(Am_Applet *applet) {
  if (applet->player_told) log_tell_done();
  applet->player_told = false;
}

void am_state_loaded(Am_State *state) {
  for (uint32_t i = 0; i < AM_APPLET_CAPACITY; i++) state->applets[i].player_told = false;
}

static void applet_on_close(void *service_state, uint64_t object_state) {
  Am_State *s = (Am_State *)service_state;
  Am_Applet *applet = applet_of(s, object_state);
  if (!applet) return;
  wait_is_over(applet);
  for (uint32_t i = 0; i < applet->in_count; i++) release_storage(s, applet->in[i]);
  for (uint32_t i = 0; i < applet->out_count; i++) release_storage(s, applet->out[(applet->out_head + i) % AM_APPLET_STORAGES]);
  if (s->text_request.pending && s->text_request.applet == object_state) s->text_request.pending = false;
  event_release(applet->state_event);
  event_release(applet->out_event);
  event_release(applet->interactive_out_event);
  memset(applet, 0, sizeof(*applet));
}

/* Queues `size` bytes as an output storage of `applet`. */
static bool applet_push_out(Am_State *s, HLE_Context *c, Am_Applet *applet, const void *data, uint32_t size) {
  if (applet->out_count >= AM_APPLET_STORAGES) return false;
  const uint64_t index = storage_alloc(s, size);
  if (index == AM_NO_STORAGE) return false;
  memcpy(s->storages[index].data, data, size);
  s->storages[index].retained = true;
  applet->out[(applet->out_head + applet->out_count) % AM_APPLET_STORAGES] = (uint32_t)index;
  applet->out_count++;
  if (applet->out_event) hle_signal_event(c, applet->out_event);
  return true;
}

static void applet_complete(HLE_Context *c, Am_Applet *applet, uint32_t result) {
  applet->completed = true;
  applet->result = result;
  if (applet->state_event) hle_signal_event(c, applet->state_event);
}

/* UTF-16LE (NUL-terminated within `units`) -> UTF-8. */
static void utf16_to_utf8(const uint16_t *in, uint32_t units, char *out, uint32_t out_size) {
  uint32_t o = 0;
  for (uint32_t i = 0; i < units && in[i]; i++) {
    uint32_t cp = in[i];
    if (cp >= 0xD800u && cp < 0xDC00u && i + 1u < units && in[i + 1u] >= 0xDC00u && in[i + 1u] < 0xE000u) {
      cp = 0x10000u + ((cp - 0xD800u) << 10) + (in[i + 1u] - 0xDC00u);
      i++;
    }
    uint8_t buf[4];
    uint32_t n;
    if (cp < 0x80u) { buf[0] = (uint8_t)cp; n = 1; }
    else if (cp < 0x800u) { buf[0] = (uint8_t)(0xC0u | (cp >> 6)); buf[1] = (uint8_t)(0x80u | (cp & 0x3Fu)); n = 2; }
    else if (cp < 0x10000u) {
      buf[0] = (uint8_t)(0xE0u | (cp >> 12)); buf[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
      buf[2] = (uint8_t)(0x80u | (cp & 0x3Fu)); n = 3;
    } else {
      buf[0] = (uint8_t)(0xF0u | (cp >> 18)); buf[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
      buf[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)); buf[3] = (uint8_t)(0x80u | (cp & 0x3Fu)); n = 4;
    }
    if (o + n + 1u > out_size) break;
    memcpy(out + o, buf, n);
    o += n;
  }
  if (out_size) out[o] = '\0';
}

/* UTF-8 -> UTF-16LE; returns code units written (no terminator). */
static uint32_t utf8_to_utf16(const char *in, uint16_t *out, uint32_t max_units) {
  uint32_t o = 0;
  const uint8_t *p = (const uint8_t *)in;
  while (*p && o < max_units) {
    uint32_t cp, n;
    if (*p < 0x80u) { cp = *p; n = 1; }
    else if ((*p & 0xE0u) == 0xC0u) { cp = *p & 0x1Fu; n = 2; }
    else if ((*p & 0xF0u) == 0xE0u) { cp = *p & 0x0Fu; n = 3; }
    else { cp = *p & 0x07u; n = 4; }
    for (uint32_t k = 1; k < n; k++) {
      if ((p[k] & 0xC0u) != 0x80u) { n = k; cp = 0xFFFDu; break; }
      cp = (cp << 6) | (p[k] & 0x3Fu);
    }
    p += n;
    if (cp >= 0x10000u) {
      if (o + 2u > max_units) break;
      cp -= 0x10000u;
      out[o++] = (uint16_t)(0xD800u + (cp >> 10));
      out[o++] = (uint16_t)(0xDC00u + (cp & 0x3FFu));
    } else {
      out[o++] = (uint16_t)cp;
    }
  }
  return o;
}

/* Software keyboard argument (SwkbdArgCommon, the prefix of every
 * version): header/sub/guide text, length limits, password flag, and the
 * initial text's offset (bytes) and size (characters) in the work buffer:
 * read as bytes, half of "Lechonk" was left to edit. The texts follow the type,
 * the OK label (9 units), two symbol keys, the dictionary flag, the disabled
 * keys and the cursor position: the header at 0x24, each text right after
 * the last. Read from 0x3C, Pokemon Scarlet's "What is your name?" came out
 * as " name?". */
#define SWKBD_HEADER_TEXT 0x24u
#define SWKBD_HEADER_UNITS 65u
#define SWKBD_SUB_TEXT 0xA6u
#define SWKBD_SUB_UNITS 129u
#define SWKBD_GUIDE_TEXT 0x1A8u
#define SWKBD_GUIDE_UNITS 257u
_Static_assert(SWKBD_SUB_TEXT == SWKBD_HEADER_TEXT + 2u * SWKBD_HEADER_UNITS && SWKBD_GUIDE_TEXT == SWKBD_SUB_TEXT + 2u * SWKBD_SUB_UNITS, "the texts follow one another");
#define SWKBD_LEN_MAX 0x3ACu
#define SWKBD_LEN_MIN 0x3B0u
#define SWKBD_PASSWORD 0x3B4u
#define SWKBD_INITIAL_OFFSET 0x3C0u
#define SWKBD_INITIAL_SIZE 0x3C4u
#define SWKBD_ARG_MIN_BYTES 0x3C8u

/* How long the player is told about a window Voland closed for them. */
#define AM_TELL_UNTIL_DONE 0u
#define AM_TELL_SECONDS 8u
#define AM_TELL_ERROR_SECONDS 20u

#define AM_CONTROLLER_RESULT_BYTES 12u
/* ControllerSupportResultInfo.result; the SDK turns any other than success
 * into its "cancelled". */
#define AM_CONTROLLER_RESULT_SUCCESS 0u
#define AM_CONTROLLER_RESULT_CANCELLED 1u
/* What a title pushes: common arguments, private argument (its mode byte:
 * controller setup, or a help page or a firmware update), and the
 * ControllerSupportArg, whose first bytes are the same in every version. */
#define AM_CONTROLLER_PRIVATE_STORAGE 1u
#define AM_CONTROLLER_PRIVATE_MODE 0x0Au
#define AM_CONTROLLER_MODE_SETUP 0u
#define AM_CONTROLLER_ARG_STORAGE 2u
#define AM_CONTROLLER_ARG_HEAD_BYTES 6u /* s8 minimum, s8 maximum, 3 flags, u8 single mode */
#define AM_CONTROLLER_ARG_SINGLE_MODE 5u
#define AM_CONTROLLER_PLAYERS_MAX 8u
#define AM_MII_EDIT_OUTPUT_BYTES 0x20u
#define AM_MII_EDIT_SUCCESS 0u
#define AM_MII_EDIT_CANCEL 1u
#define AM_MII_EDIT_MODE_APPEND 1u /* AppendMii: create one and add it to the database */

#define FIRST_PRINTABLE 0x20u
#define DELETE_CHAR 0x7Fu

/* Games mark up the texts above the input line with control characters
 * (Pokémon Scarlet puts U+0013 around a name). The console draws nothing
 * for them, a browser draws a blank: they are left out, line breaks stay. */
static void drop_control_chars(char *utf8) {
  char *out = utf8;
  for (const char *in = utf8; *in; in++) {
    const uint8_t b = (uint8_t)*in; /* bytes of longer characters are 0x80 and up */
    if ((b >= FIRST_PRINTABLE && b != DELETE_CHAR) || b == '\n') *out++ = *in;
  }
  *out = '\0';
}

static void start_swkbd(Am_State *s, HLE_Context *c, Am_Applet *applet, uint32_t slot) {
  Am_Text_Request *t = &s->text_request;
  memset(t, 0, sizeof(*t));
  /* in[0] = common args, in[1] = keyboard argument, in[2] = work buffer. */
  static uint8_t arg[0x1000];
  memset(arg, 0, sizeof(arg));
  if (applet->in_count >= 2u) {
    const Am_Storage *config = &s->storages[applet->in[1]];
    const uint64_t n = storage_size(config) < sizeof(arg) ? storage_size(config) : sizeof(arg);
    (void)storage_read(c, config, 0, arg, n);
  }
  uint16_t units[SWKBD_GUIDE_UNITS];
  memcpy(units, arg + SWKBD_HEADER_TEXT, SWKBD_HEADER_UNITS * 2u);
  utf16_to_utf8(units, SWKBD_HEADER_UNITS, t->header, sizeof(t->header));
  memcpy(units, arg + SWKBD_SUB_TEXT, SWKBD_SUB_UNITS * 2u);
  utf16_to_utf8(units, SWKBD_SUB_UNITS, t->sub, sizeof(t->sub));
  memcpy(units, arg + SWKBD_GUIDE_TEXT, SWKBD_GUIDE_UNITS * 2u);
  utf16_to_utf8(units, SWKBD_GUIDE_UNITS, t->guide, sizeof(t->guide));
  drop_control_chars(t->header);
  drop_control_chars(t->sub);
  drop_control_chars(t->guide);
  memcpy(&t->max_length, arg + SWKBD_LEN_MAX, 4);
  memcpy(&t->min_length, arg + SWKBD_LEN_MIN, 4);
  uint32_t password = 0, initial_offset = 0, initial_size = 0;
  memcpy(&password, arg + SWKBD_PASSWORD, 4);
  memcpy(&initial_offset, arg + SWKBD_INITIAL_OFFSET, 4);
  memcpy(&initial_size, arg + SWKBD_INITIAL_SIZE, 4);
  t->password = password != 0;
  if (applet->in_count >= 3u && initial_size) {
    static uint16_t text[AM_TEXT_BYTES / 2u];
    const uint32_t capacity = AM_TEXT_BYTES / 2u, units_used = initial_size < capacity ? initial_size : capacity;
    memset(text, 0, sizeof(text));
    (void)storage_read(c, &s->storages[applet->in[2]], initial_offset, text, units_used * 2ull);
    utf16_to_utf8(text, units_used, t->initial, sizeof(t->initial));
  }
  t->applet = slot;
  t->pending = true;
  log_info("[am] software keyboard: \"%s\" (waiting for the host)", t->header[0] ? t->header : t->guide);
}

const Am_Text_Request *am_text_request(const Am_State *s) { return s->text_request.pending ? &s->text_request : NULL; }

void am_text_respond(Am_State *s, HLE_Context *c, const char *utf8, bool accepted) {
  Am_Text_Request *t = &s->text_request;
  if (!t->pending) return;
  t->pending = false;
  Am_Applet *applet = applet_of(s, t->applet);
  if (!applet) return;
  static uint8_t out[AM_SWKBD_OUTPUT_BYTES];
  memset(out, 0, sizeof(out));
  const uint32_t close_result = accepted ? 0u : 1u;
  memcpy(out, &close_result, 4);
  if (accepted && utf8) {
    uint32_t max_units = (AM_SWKBD_OUTPUT_BYTES - 4u) / 2u - 1u;
    if (t->max_length && t->max_length < max_units) max_units = t->max_length;
    uint16_t text[(AM_SWKBD_OUTPUT_BYTES - 4u) / 2u];
    memset(text, 0, sizeof(text));
    const uint32_t units = utf8_to_utf16(utf8, text, max_units);
    memcpy(out + 4, text, units * 2u);
  }
  (void)applet_push_out(s, c, applet, out, sizeof(out));
  applet_complete(c, applet, 0);
  am_push_message(s, c, AM_MESSAGE_FOCUS_STATE_CHANGED); /* the title is in front again */
}

static uint64_t am_now_ticks(const HLE_Context *c) { return c->scheduler ? c->scheduler->ticks : 0; }

/* How many players controller setup asks for: one, unless its argument
 * says more (Super Mario Odyssey's two-player mode asks for exactly two). */
static void controller_setup_read(Am_State *s, HLE_Context *c, Am_Applet *applet) {
  applet->min_players = applet->max_players = 1u;
  applet->give_up_ticks = 0;
  applet->cancel_armed = false;
  uint8_t mode = AM_CONTROLLER_MODE_SETUP;
  int8_t arg[AM_CONTROLLER_ARG_HEAD_BYTES];
  if (applet->in_count <= AM_CONTROLLER_ARG_STORAGE) return;
  if (!storage_read(c, &s->storages[applet->in[AM_CONTROLLER_PRIVATE_STORAGE]], AM_CONTROLLER_PRIVATE_MODE, &mode, sizeof(mode)) ||
      mode != AM_CONTROLLER_MODE_SETUP)
    return;
  if (!storage_read(c, &s->storages[applet->in[AM_CONTROLLER_ARG_STORAGE]], 0, arg, sizeof(arg))) return;
  if (arg[AM_CONTROLLER_ARG_SINGLE_MODE] || arg[1] <= 1) return;
  applet->max_players = (uint32_t)arg[1] < AM_CONTROLLER_PLAYERS_MAX ? (uint32_t)arg[1] : AM_CONTROLLER_PLAYERS_MAX;
  applet->min_players = arg[0] < 1 ? 1u : (uint32_t)arg[0] < applet->max_players ? (uint32_t)arg[0] : applet->max_players;
}

/* Fewer controllers than it asks for: false while it waits for more. */
static bool controller_setup_gives_up(const HLE_Context *c, Am_Applet *applet, const Am_Controllers *controllers) {
  if (!applet->give_up_ticks) applet->give_up_ticks = am_now_ticks(c) + AM_CONTROLLER_WAIT_TICKS;
  if (!applet->player_told) {
    applet->player_told = true;
    log_tell(AM_TELL_UNTIL_DONE, "The game asks for %u controllers and there %s %u: connect another and press a button on it (the keyboard can "
               "be a player beside a gamepad: see the settings), or press B to go on without", applet->min_players, controllers->players == 1u ? "is" : "are", controllers->players);
  }
  if (!controllers->cancel_held) applet->cancel_armed = true;
  return (controllers->cancel_held && applet->cancel_armed) || am_now_ticks(c) >= applet->give_up_ticks;
}

void am_controller_available(Am_State *s, HLE_Context *c, const Am_Controllers *controllers) {
  for (uint32_t i = 0; i < AM_APPLET_CAPACITY; i++) {
    Am_Applet *applet = &s->applets[i];
    if (!applet->in_use || applet->applet_id != AM_APPLET_CONTROLLER || !applet->started || applet->completed) continue;
    uint32_t players = controllers->players ? controllers->players : 1u, result = AM_CONTROLLER_RESULT_SUCCESS;
    if (players < applet->min_players) {
      if (!controller_setup_gives_up(c, applet, controllers)) continue;
      result = AM_CONTROLLER_RESULT_CANCELLED;
    }
    wait_is_over(applet);
    if (players > applet->max_players) players = applet->max_players;
    /* ControllerSupportResultInfo {s8 player count, pad[3], u32 selected
     * npad id, u32 result}. */
    uint8_t info[AM_CONTROLLER_RESULT_BYTES] = {(uint8_t)players};
    memcpy(info + 4, &controllers->first_npad, sizeof(controllers->first_npad));
    memcpy(info + 8, &result, sizeof(result));
    (void)applet_push_out(s, c, applet, info, sizeof(info));
    applet_complete(c, applet, 0);
    am_push_message(s, c, AM_MESSAGE_FOCUS_STATE_CHANGED); /* the title is in front again */
  }
}

static HLE_ServiceResult cmd_create_library_applet(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                   IPC_Response *res) {
  (void)c;
  Am_State *s = state_of(self);
  uint32_t applet_id = 0;
  (void)ipc_request_read_u32(req, 0, &applet_id);
  for (uint32_t i = 0; i < AM_APPLET_CAPACITY; i++) {
    if (s->applets[i].in_use) continue;
    memset(&s->applets[i], 0, sizeof(s->applets[i]));
    s->applets[i].in_use = true;
    s->applets[i].applet_id = applet_id;
    log_info("[am] CreateLibraryApplet(0x%x)", applet_id);
    (void)ipc_response_push_object(res, &s->library_applet_accessor, i);
    return HLE_RESULT_SUCCESS;
  }
  return HLE_RESULT_OUT_OF_MEMORY;
}

static HLE_ServiceResult cmd_applet_state_event(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)req;
  Am_Applet *applet = applet_of(state_of(self), self->state);
  if (!applet) return HLE_RESULT_INVALID_STATE;
  const HLE_ServiceResult result = service_push_event(c, res, &applet->state_event);
  if (result == HLE_RESULT_SUCCESS && applet->completed) hle_signal_event(c, applet->state_event);
  return result;
}

static HLE_ServiceResult cmd_applet_out_event(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)req;
  Am_Applet *applet = applet_of(state_of(self), self->state);
  if (!applet) return HLE_RESULT_INVALID_STATE;
  const HLE_ServiceResult result = service_push_event(c, res, &applet->out_event);
  if (result == HLE_RESULT_SUCCESS && applet->out_count) hle_signal_event(c, applet->out_event);
  return result;
}

static HLE_ServiceResult cmd_applet_interactive_event(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                      IPC_Response *res) {
  (void)req;
  Am_Applet *applet = applet_of(state_of(self), self->state);
  if (!applet) return HLE_RESULT_INVALID_STATE;
  return service_push_event(c, res, &applet->interactive_out_event);
}

/* Web, offline web and shop pages (News, a game's help and manual, its
 * page in the shop): there is no browser, so the page is closed at once, as
 * if by its exit button. A game that reads no reply stops (Super Smash
 * Bros. Ultimate's News and Help ended in svcBreak). The reply is a fixed
 * struct {u32 exit reason, u32 pad, char last URL[0x1000], u64 its size} -
 * but from the web applet since version 8.0.0, whose reply is typed: a
 * header {u16 entries, u16 pad, u32 shim kind - the input's} and entries
 * {u16 type, u16 size, u32 pad, data}: exit reason (u32) and last URL size
 * (u64, no URL). The version is in the common arguments. */
#define WEB_COMMON_STORAGE 0u
#define WEB_COMMON_APPLET_VERSION 8u /* {u32 version, u32 size, u32 applet version, ...} */
#define WEB_TYPED_REPLY_VERSION 0x80000u
#define WEB_HEADER_BYTES 8u
#define WEB_TLV_HEADER_BYTES 8u
#define WEB_REPLY_EXIT_REASON 1u
#define WEB_REPLY_LAST_URL_SIZE 3u
#define WEB_EXIT_BUTTON 0u
#define WEB_ARGS_STORAGE 1u /* after the common arguments */
static uint32_t web_put(uint8_t *out, uint32_t at, uint16_t type, const void *value, uint16_t size) {
  memcpy(out + at, &type, sizeof(type));
  memcpy(out + at + 2u, &size, sizeof(size));
  memcpy(out + at + WEB_TLV_HEADER_BYTES, value, size);
  return at + WEB_TLV_HEADER_BYTES + size;
}

static void web_closed(Am_State *s, HLE_Context *c, Am_Applet *applet) {
  static uint8_t out[AM_WEB_REPLY_BYTES];
  memset(out, 0, sizeof(out)); /* the fixed form: exit reason 0 (the exit button), no URL */
  uint32_t version = 0, shim_kind = 0;
  if (applet->in_count > WEB_COMMON_STORAGE)
    (void)storage_read(c, &s->storages[applet->in[WEB_COMMON_STORAGE]], WEB_COMMON_APPLET_VERSION, &version, sizeof(version));
  if (applet->applet_id != AM_APPLET_WEB || version < WEB_TYPED_REPLY_VERSION) {
    (void)applet_push_out(s, c, applet, out, AM_WEB_FIXED_REPLY_BYTES);
    log_info("[am] web applet 0x%x (version 0x%x): closed at once (no browser)", applet->applet_id, version);
    return;
  }
  if (applet->in_count > WEB_ARGS_STORAGE)
    (void)storage_read(c, &s->storages[applet->in[WEB_ARGS_STORAGE]], 4, &shim_kind, sizeof(shim_kind));
  const uint16_t entries = 2;
  memcpy(out, &entries, sizeof(entries));
  memcpy(out + 4, &shim_kind, sizeof(shim_kind));
  const uint32_t reason = WEB_EXIT_BUTTON;
  const uint64_t url_size = 0;
  uint32_t at = web_put(out, WEB_HEADER_BYTES, WEB_REPLY_EXIT_REASON, &reason, sizeof(reason));
  (void)web_put(out, at, WEB_REPLY_LAST_URL_SIZE, &url_size, sizeof(url_size));
  (void)applet_push_out(s, c, applet, out, sizeof(out));
  log_info("[am] web applet 0x%x (shim kind %u): closed at once (no browser)", applet->applet_id, shim_kind);
}

/* The error window: common arguments, then an argument that begins with
 * {u8 type, 5 bytes, u8 "the code is a result's", u8} (public headers:
 * libnx applets/error.h). Voland draws no window: the player is told what
 * it says, and it closes at once, as if by its button. */
#define ERROR_ARG_STORAGE 1u
#define ERROR_TYPE 0x00u
#define ERROR_TYPE_SYSTEM 1u
#define ERROR_TYPE_APPLICATION 2u
#define ERROR_TYPE_EULA 3u
#define ERROR_TYPE_PARENTAL 4u
#define ERROR_TYPE_UPDATE_EULA 8u
#define ERROR_RESULT_FLAG 0x06u
#define ERROR_CODE 0x08u        /* {u32 module + 2000, u32 description}; a title's: its number */
#define ERROR_PARENTAL_RESULT 0x08u
#define ERROR_COMMON_RESULT 0x10u
#define ERROR_SYSTEM_MESSAGE 0x18u
#define ERROR_APPLICATION_MESSAGE 0x14u
#define ERROR_MESSAGE_BYTES 0x800u /* the window's text, then as many of its details */
#define ERROR_ARG_BYTES (ERROR_SYSTEM_MESSAGE + 2u * ERROR_MESSAGE_BYTES)
#define ERROR_MODULE_BASE 2000u
#define RESULT_MODULE_MASK 0x1FFu
#define RESULT_DESCRIPTION_SHIFT 9u
#define RESULT_DESCRIPTION_MASK 0x1FFFu

static void error_tell(Am_State *s, HLE_Context *c, const Am_Applet *applet) {
  static uint8_t arg[ERROR_ARG_BYTES + 1u]; /* services run one at a time (the kernel lock) */
  memset(arg, 0, sizeof(arg));
  if (applet->in_count > ERROR_ARG_STORAGE) {
    const Am_Storage *in = &s->storages[applet->in[ERROR_ARG_STORAGE]];
    (void)storage_read(c, in, 0, arg, storage_size(in) < ERROR_ARG_BYTES ? storage_size(in) : ERROR_ARG_BYTES);
  }
  const uint8_t type = arg[ERROR_TYPE];
  if (type == ERROR_TYPE_EULA || type == ERROR_TYPE_UPDATE_EULA) {
    log_tell(AM_TELL_SECONDS, "The game shows an agreement. Voland cannot show it, so it was closed.");
    return;
  }
  uint32_t code[2], result = 0;
  memcpy(code, arg + ERROR_CODE, sizeof(code));
  const bool has_message = type == ERROR_TYPE_SYSTEM || type == ERROR_TYPE_APPLICATION;
  if (type == ERROR_TYPE_PARENTAL) memcpy(&result, arg + ERROR_PARENTAL_RESULT, sizeof(result));
  else if (!has_message && arg[ERROR_RESULT_FLAG]) memcpy(&result, arg + ERROR_COMMON_RESULT, sizeof(result));
  if (result) {
    code[0] = ERROR_MODULE_BASE + (result & RESULT_MODULE_MASK);
    code[1] = (result >> RESULT_DESCRIPTION_SHIFT) & RESULT_DESCRIPTION_MASK;
  }
  static const char k_none[] = "";
  char *text = (char *)arg + (type == ERROR_TYPE_APPLICATION ? ERROR_APPLICATION_MESSAGE : ERROR_SYSTEM_MESSAGE);
  text[ERROR_MESSAGE_BYTES - 1u] = '\0';
  const char *message = !has_message ? k_none : *text ? text : text + ERROR_MESSAGE_BYTES; /* only details */
  if (type == ERROR_TYPE_APPLICATION) log_tell(AM_TELL_ERROR_SECONDS, "The game shows error %u: %s", code[0], message);
  else log_tell(AM_TELL_ERROR_SECONDS, "The game shows error %04u-%04u%s%s", code[0], code[1], *message ? ": " : "", message);
}

static HLE_ServiceResult cmd_applet_start(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)req;
  (void)res;
  Am_State *s = state_of(self);
  Am_Applet *applet = applet_of(s, self->state);
  if (!applet) return HLE_RESULT_INVALID_STATE;
  applet->started = true;
  {
    const char *what = applet->applet_id == AM_APPLET_SWKBD ? "the on-screen keyboard"
                     : applet->applet_id == AM_APPLET_CONTROLLER ? "controller setup"
                     : applet->applet_id == AM_APPLET_PLAYER_SELECT ? "the user picker"
                     : applet->applet_id == AM_APPLET_MII_EDIT ? "the Mii editor"
                     : applet->applet_id == AM_APPLET_WEB || applet->applet_id == AM_APPLET_OFFLINE_WEB ? "a web page"
                     : applet->applet_id == AM_APPLET_SHOP ? "the shop"
                     : applet->applet_id == AM_APPLET_ERROR ? "an error window" : NULL;
    if (what) log_notice("the game opened %s", what);
    else log_notice("the game opened system applet 0x%x (Voland answers it as cancelled or with defaults)", applet->applet_id);
  }
  switch (applet->applet_id) {
  case AM_APPLET_SWKBD:
    start_swkbd(s, c, applet, (uint32_t)self->state);
    return HLE_RESULT_SUCCESS; /* completes when the host answers */
  case AM_APPLET_CONTROLLER: {
    for (uint32_t k = 0; k < applet->in_count && k < 3u; k++) {
      uint8_t head[16] = {0};
      (void)storage_read(c, &s->storages[applet->in[k]], 0, head, sizeof(head));
      log_debug("[am] controller applet in[%u] size %u: %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x", k,
                s->storages[applet->in[k]].size, head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7],
                head[8], head[9], head[10], head[11]);
    }
    /* Stays open until a controller is plugged in, as the console's does
     * (am_controller_available), and the title is out of focus meanwhile:
     * Mario Kart 8 Deluxe stops the race when its controller leaves and
     * resumes only when told it is back in focus. */
    controller_setup_read(s, c, applet);
    am_push_message(s, c, AM_MESSAGE_FOCUS_STATE_CHANGED);
    return HLE_RESULT_SUCCESS;
  }
  case AM_APPLET_PLAYER_SELECT: {
    /* {u64 result (0 = selected), AccountUid} */
    uint8_t out[24];
    memset(out, 0, sizeof(out));
    memcpy(out + 8, s->player_select_uid, 16);
    (void)applet_push_out(s, c, applet, out, sizeof(out));
    break;
  }
  case AM_APPLET_MII_EDIT: {
    /* MiiEdit: there is no editor. AppendMii ("Create a Mii") adds a
     * generated Mii to the user database and reports it created (a title
     * that only asks again on cancel - Mario Kart 8 Deluxe's Mii select -
     * would relaunch it forever); the other modes are cancelled. Input
     * {s32 version, u32 mode, ...}; output {u32 result (0 = success,
     * 1 = cancel), s32 index, reserved}. */
    uint32_t head[2] = {0, 0};
    if (applet->in_count >= 1u) (void)storage_read(c, &s->storages[applet->in[0]], 0, head, sizeof(head));
    const uint32_t mode = head[1];
    uint32_t result = AM_MII_EDIT_CANCEL;
    int32_t index = -1;
    if (mode == AM_MII_EDIT_MODE_APPEND && s->social) {
      index = social_mii_append(s->social);
      if (index >= 0) result = AM_MII_EDIT_SUCCESS;
    }
    uint8_t out[AM_MII_EDIT_OUTPUT_BYTES];
    memset(out, 0, sizeof(out));
    memcpy(out, &result, sizeof(result));
    memcpy(out + 4, &index, sizeof(index));
    (void)applet_push_out(s, c, applet, out, sizeof(out));
    log_info("[am] MiiEdit (version %u, mode %u): %s", head[0], mode,
             result == AM_MII_EDIT_SUCCESS ? "a generated Mii was added" : "cancelled (no editor)");
    log_tell(AM_TELL_SECONDS, result == AM_MII_EDIT_SUCCESS ? "Voland has no Mii editor: it made a Mii for you."
                                                            : "Voland has no Mii editor, so it was closed.");
    break;
  }
  case AM_APPLET_WEB:
  case AM_APPLET_OFFLINE_WEB:
  case AM_APPLET_SHOP:
    web_closed(s, c, applet);
    log_tell(AM_TELL_SECONDS, applet->applet_id == AM_APPLET_SHOP
                                  ? "The game opened the online shop. Voland has none, so it was closed."
                                  : "The game opened a web page. Voland cannot show those, so it was closed.");
    break;
  case AM_APPLET_ERROR:
    error_tell(s, c, applet);
    break;
  default:
    log_info("[am] library applet 0x%x completes at once (no UI)", applet->applet_id);
    break;
  }
  applet_complete(c, applet, 0);
  /* The title is in front again, as when a console's applet closes:
   * Mario Kart 8 Deluxe keeps its pause menu shut after its Mii editor
   * until it hears this. */
  am_push_message(s, c, AM_MESSAGE_FOCUS_STATE_CHANGED);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_applet_is_completed(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                 IPC_Response *res) {
  (void)c;
  (void)req;
  const Am_Applet *applet = applet_of(state_of(self), self->state);
  (void)ipc_response_push_u32(res, applet && applet->completed ? 1u : 0u);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_applet_get_result(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)c;
  (void)req;
  (void)res;
  const Am_Applet *applet = applet_of(state_of(self), self->state);
  return applet ? applet->result : HLE_RESULT_INVALID_STATE;
}

#define AM_PUSH_INTERACTIVE_IN_DATA 103u

/* PushInData / PushExtraStorage / PushInteractiveInData: the IStorage in
 * input object 0 is kept by the applet. */
static HLE_ServiceResult cmd_applet_push(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                         IPC_Response *res) {
  (void)c;
  (void)res;
  Am_State *s = state_of(self);
  Am_Applet *applet = applet_of(s, self->state);
  if (!applet) return HLE_RESULT_INVALID_STATE;
  if (req->command_id == AM_PUSH_INTERACTIVE_IN_DATA && applet->applet_id == AM_APPLET_SWKBD)
    log_gap(LOG_GAP_INLINE_KEYBOARD, "the game talks to a keyboard inside its own picture: it gets no answer");
  const Service_Object *storage = ipc_request_in_object(self, req, 0);
  if (!storage || storage->interface != &s->storage || !storage_of(s, storage->state)) return HLE_RESULT_SUCCESS;
  if (applet->in_count < AM_APPLET_STORAGES) {
    s->storages[storage->state].retained = true;
    applet->in[applet->in_count++] = (uint32_t)storage->state;
  }
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_applet_pop_out(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)c;
  (void)req;
  Am_State *s = state_of(self);
  Am_Applet *applet = applet_of(s, self->state);
  if (!applet || !applet->out_count) return AM_RESULT_NO_DATA_IN_CHANNEL;
  const uint32_t index = applet->out[applet->out_head];
  applet->out_head = (applet->out_head + 1u) % AM_APPLET_STORAGES;
  applet->out_count--;
  s->storages[index].retained = false; /* the guest's handle owns it now */
  (void)ipc_response_push_object(res, &s->storage, index);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_no_data(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                     IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)res;
  return AM_RESULT_NO_DATA_IN_CHANNEL;
}

/* ------------------------------------------------------------------ */
/* Proxies.                                                            */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_open_proxy(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                        IPC_Response *res) {
  (void)req;
  Am_State *s = state_of(self);
  /* The first open is the title's launch: it starts in focus, and the
   * FocusStateChanged message is waiting for it. */
  if (!s->launched) {
    s->launched = true;
    am_push_message(s, c, AM_MESSAGE_FOCUS_STATE_CHANGED);
  }
  (void)ipc_response_push_object(res, &s->proxy, 0);
  return HLE_RESULT_SUCCESS;
}

#define AM_GETTER(fn, field)                                                                           \
  static HLE_ServiceResult fn(HLE_Context *c, Service_Object *self, const IPC_Request *req,          \
                              IPC_Response *res) {                                                   \
    (void)c;                                                                                         \
    (void)req;                                                                                       \
    (void)ipc_response_push_object(res, &state_of(self)->field, 0);                                  \
    return HLE_RESULT_SUCCESS;                                                                       \
  }

AM_GETTER(cmd_get_common_state_getter, common_state_getter)
AM_GETTER(cmd_get_self_controller, self_controller)
AM_GETTER(cmd_get_window_controller, window_controller)
AM_GETTER(cmd_get_audio_controller, audio_controller)
AM_GETTER(cmd_get_display_controller, display_controller)
AM_GETTER(cmd_get_library_applet_creator, library_applet_creator)
AM_GETTER(cmd_get_application_functions, application_functions)
AM_GETTER(cmd_get_debug_functions, debug_functions)

/* ------------------------------------------------------------------ */
/* Command tables (sorted).                                            */
/* ------------------------------------------------------------------ */

static const Service_Command k_oe_commands[] = {
    {0, cmd_open_proxy, "OpenApplicationProxy"},
};

static const Service_Command k_ae_commands[] = {
    {100, cmd_open_proxy, "OpenSystemAppletProxy"},
    {200, cmd_open_proxy, "OpenLibraryAppletProxyOld"},
    {201, cmd_open_proxy, "OpenLibraryAppletProxy"},
    {300, cmd_open_proxy, "OpenOverlayAppletProxy"},
    {350, cmd_open_proxy, "OpenSystemApplicationProxy"},
};

static const Service_Command k_proxy_commands[] = {
    {0, cmd_get_common_state_getter, "GetCommonStateGetter"},
    {1, cmd_get_self_controller, "GetSelfController"},
    {2, cmd_get_window_controller, "GetWindowController"},
    {3, cmd_get_audio_controller, "GetAudioController"},
    {4, cmd_get_display_controller, "GetDisplayController"},
    {11, cmd_get_library_applet_creator, "GetLibraryAppletCreator"},
    {20, cmd_get_application_functions, "GetApplicationFunctions"},
    {1000, cmd_get_debug_functions, "GetDebugFunctions"},
};

static const Service_Command k_common_state_getter_commands[] = {
    {0, cmd_get_event_handle, "GetEventHandle"},
    {1, cmd_receive_message, "ReceiveMessage"},
    {2, cmd_get_this_applet_kind, "GetThisAppletKind"},
    {3, service_cmd_ok, "AllowToEnterSleep_stub"},
    {4, service_cmd_ok, "DisallowToEnterSleep_stub"},
    {5, cmd_get_operation_mode, "GetOperationMode"},
    {6, cmd_get_performance_mode, "GetPerformanceMode"},
    {7, service_cmd_out_u8_false, "GetCradleStatus"},
    {8, service_cmd_out_u8_false, "GetBootMode"},
    {9, cmd_get_focus_state, "GetCurrentFocusState"},
    {10, service_cmd_ok, "RequestToAcquireSleepLock_stub"},
    {11, service_cmd_ok, "ReleaseSleepLock_stub"},
    {12, service_cmd_ok, "ReleaseSleepLockTransiently_stub"},
    {13, cmd_sleep_lock_event, "GetAcquiredSleepLockEvent"},
    {40, service_cmd_out_zero128, "GetCradleFwVersion"}, /* no dock */
    {50, service_cmd_out_u8_false, "IsVrModeEnabled"},
    {51, service_cmd_ok, "SetVrModeEnabled_stub"},
    {52, service_cmd_ok, "SetLcdBacklighOffEnabled_stub"},
    {53, service_cmd_ok, "BeginVrModeEx_stub"},
    {54, service_cmd_ok, "EndVrModeEx_stub"},
    {55, service_cmd_out_u8_false, "IsInControllerFirmwareUpdateSection"},
    {60, cmd_get_default_display_resolution, "GetDefaultDisplayResolution"},
    {61, cmd_resolution_event, "GetDefaultDisplayResolutionChangeEvent"},
    {62, service_cmd_out_u8_false, "GetHdcpAuthenticationState"},
    {66, service_cmd_ok, "SetCpuBoostMode_stub"},
    {67, service_cmd_ok, "CancelCpuBoostMode_stub"},
    {68, service_cmd_out_u8_false, "GetBuiltInDisplayType"},
    {90, service_cmd_ok, "SetPerformanceConfigurationChangedNotification_stub"},
    {91, service_cmd_out_u8_false, "GetCurrentPerformanceConfiguration"},
    {100, service_cmd_ok, "SetHandlingHomeButtonShortPressedEnabled_stub"},
    {300, cmd_get_settings_platform_region, "GetSettingsPlatformRegion"},
    {400, service_cmd_ok, "ActivateMigrationService_stub"},
    {401, service_cmd_ok, "DeactivateMigrationService_stub"},
    {502, service_cmd_out_u8_true, "IsSleepEnabled"},
    {900, service_cmd_ok, "SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled"},
};

static const Service_Command k_self_controller_commands[] = {
    {0, cmd_exit, "Exit"},
    {1, cmd_lock_exit, "LockExit"},
    {2, cmd_unlock_exit, "UnlockExit"},
    {3, service_cmd_ok, "EnterFatalSection_stub"},
    {4, service_cmd_ok, "LeaveFatalSection_stub"},
    {9, cmd_launchable_event, "GetLibraryAppletLaunchableEvent"},
    {10, cmd_set_screenshot_permission, "SetScreenShotPermission"},
    {11, service_cmd_ok, "SetOperationModeChangedNotification_stub"},
    {12, service_cmd_ok, "SetPerformanceModeChangedNotification_stub"},
    {13, service_cmd_ok, "SetFocusHandlingMode_stub"},
    {14, service_cmd_ok, "SetRestartMessageEnabled_stub"},
    {15, service_cmd_ok, "SetScreenShotAppletIdentityInfo_stub"},
    {16, service_cmd_ok, "SetOutOfFocusSuspendingEnabled_stub"},
    {17, service_cmd_ok, "SetControllerFirmwareUpdateSection_stub"},
    {18, cmd_set_capture_message, "SetRequiresCaptureButtonShortPressedMessage"},
    {19, service_cmd_ok, "SetAlbumImageOrientation_stub"},
    {20, service_cmd_ok, "SetDesirableKeyboardLayout_stub"},
    {40, cmd_create_layer, "CreateManagedDisplayLayer"},
    {41, service_cmd_out_u8_false, "IsSystemBufferSharingEnabled"},
    {44, cmd_create_separable_layer, "CreateManagedDisplaySeparableLayer"},
    {45, service_cmd_ok, "SetManagedDisplayLayerSeparationMode_stub"},
    {46, service_cmd_ok, "SetRecordingLayerCompositionEnabled_stub"},
    {50, service_cmd_ok, "SetHandlesRequestToDisplay_stub"},
    {51, service_cmd_ok, "ApproveToDisplay_stub"},
    {60, service_cmd_ok, "OverrideAutoSleepTimeAndDimmingTime_stub"},
    {61, service_cmd_ok, "SetMediaPlaybackState_stub"},
    {62, cmd_set_idle_extension, "SetIdleTimeDetectionExtension"},
    {63, cmd_get_idle_extension, "GetIdleTimeDetectionExtension"},
    {64, service_cmd_ok, "SetInputDetectionSourceSet_stub"},
    {65, service_cmd_ok, "ReportUserIsActive_stub"},
    {66, cmd_get_illuminance, "GetCurrentIlluminance"},
    {67, service_cmd_out_u8_false, "IsIlluminanceAvailable"},
    {68, service_cmd_ok, "SetAutoSleepDisabled_stub"},
    {69, service_cmd_out_u8_false, "IsAutoSleepDisabled"},
    {70, service_cmd_ok, "ReportMultimediaPlaybackState_stub"},
    {72, service_cmd_ok, "SetInputDetectionPolicy_stub"},
    {80, service_cmd_ok, "SetWirelessPriorityMode_stub"},
    {90, service_cmd_out_u64_zero, "GetAccumulatedSuspendedTickValue"},
    {91, cmd_suspended_tick_event, "GetAccumulatedSuspendedTickChangedEvent"},
    {100, cmd_set_album_notification, "SetAlbumImageTakenNotificationEnabled"},
    {110, service_cmd_ok, "SetApplicationAlbumUserData_stub"},
    {120, cmd_save_current_screenshot, "SaveCurrentScreenshot"},
    {130, service_cmd_ok, "SetRecordVolumeMuted_stub"},
};

static const Service_Command k_window_controller_commands[] = {
    {1, cmd_get_aruid, "GetAppletResourceUserId"},
    {2, cmd_get_aruid, "GetAppletResourceUserIdOfCallerApplet"},
    {10, service_cmd_ok, "AcquireForegroundRights"},
    {11, service_cmd_ok, "ReleaseForegroundRights"},
    {12, service_cmd_ok, "RejectToChangeIntoBackground_stub"},
    {20, service_cmd_ok, "SetAppletWindowVisibility_stub"},
    {21, service_cmd_ok, "SetAppletGpuTimeSlice_stub"},
};

static const Service_Command k_audio_controller_commands[] = {
    {0, cmd_set_volume, "SetExpectedMasterVolume"},
    {1, cmd_get_volume, "GetMainAppletExpectedMasterVolume"},
    {2, cmd_get_volume, "GetLibraryAppletExpectedMasterVolume"},
    {3, service_cmd_ok, "ChangeMainAppletMasterVolume_stub"},
    {4, service_cmd_ok, "SetTransparentVolumeRate_stub"},
};

static const Service_Command k_display_controller_commands[] = {
    {1, service_cmd_ok, "UpdateLastForegroundCaptureImage_stub"},
    {4, service_cmd_ok, "UpdateCallerAppletCaptureImage_stub"},
    {20, service_cmd_ok, "ClearCaptureBuffer_stub"},
};

static const Service_Command k_library_applet_creator_commands[] = {
    {0, cmd_create_library_applet, "CreateLibraryApplet"},
    {1, service_cmd_ok, "TerminateAllLibraryApplets"},
    {2, service_cmd_out_u8_false, "AreAnyLibraryAppletsLeft"},
    {3, cmd_create_library_applet, "CreateLibraryAppletEx"}, /* newer SDKs' CreateLibraryApplet: {applet id, mode, ...} */
    {10, cmd_create_storage, "CreateStorage"},
    {11, cmd_create_tmem_storage, "CreateTransferMemoryStorage"},
    {12, cmd_create_handle_storage, "CreateHandleStorage"},
};

/* {u64 transfer memory size} + its handle -> IMovieMaker. The memory is the
 * encoder's work area: nothing is encoded, so it is never touched. */
static HLE_ServiceResult cmd_create_movie_maker(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                IPC_Response *res) {
  (void)c;
  (void)req;
  const Am_State *s = state_of(self);
  if (!s->movie_maker) return IPC_RESULT_SF_UNKNOWN_COMMAND;
  (void)ipc_response_push_object(res, s->movie_maker, 0);
  return HLE_RESULT_SUCCESS;
}

/* ExtendSaveData (u8 type, uid, u64 size, u64 journal size) -> u64 required
 * size (0: done). Remembered until the title ends: it asks again in its
 * next run if it finds the size it had. */
#define EXTEND_SIZE_OFFSET 24u
#define EXTEND_JOURNAL_OFFSET 32u
static HLE_ServiceResult cmd_extend_save_data(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)c;
  Am_State *s = state_of(self);
  const uint32_t kind = save_kind(req);
  uint64_t size = 0, journal = 0;
  if (!error_is_ok(ipc_request_read_u64(req, EXTEND_SIZE_OFFSET, &size)) ||
      !error_is_ok(ipc_request_read_u64(req, EXTEND_JOURNAL_OFFSET, &journal)))
    return IPC_RESULT_SF_INVALID_IN_HEADER;
  if (kind < AM_SAVE_KINDS) {
    s->save_size[kind] = size;
    s->save_journal[kind] = journal;
  }
  if (size > AM_SAVE_ROOM)
    log_gap(LOG_GAP_SAVE_SIZE, "the game made its save %llu MiB large: there is room for %llu MiB",
            (unsigned long long)(size >> 20), (unsigned long long)(AM_SAVE_ROOM >> 20));
  (void)ipc_response_push_u64(res, 0);
  return HLE_RESULT_SUCCESS;
}

/* ExecuteProgram (u32 kind, u64 value): the title ends and another of its
 * programs starts - a collection's menu and its games. Voland loads one
 * program from one file: the same one starts again, another is named. */
#define EXECUTE_VALUE_OFFSET 8u
#define PROGRAM_INDEX_MASK 0xFFu
static HLE_ServiceResult cmd_execute_program(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)res;
  uint32_t kind = 0;
  uint64_t value = 0;
  if (!error_is_ok(ipc_request_read_u32(req, 0, &kind)) || !error_is_ok(ipc_request_read_u64(req, EXECUTE_VALUE_OFFSET, &value)))
    return IPC_RESULT_SF_INVALID_IN_HEADER;
  const uint64_t own = c->process ? c->process->npdm.program_id & PROGRAM_INDEX_MASK : 0;
  if (kind == AM_EXECUTE_RESTART || (kind == AM_EXECUTE_PROGRAM_INDEX && (value & PROGRAM_INDEX_MASK) == own)) {
    log_notice("the game asked to be started again");
    state_of(self)->relaunch_wanted = true;
  } else if (kind == AM_EXECUTE_PROGRAM_INDEX) {
    log_notice("the game asked for its program number %llu to be started: that is a file of its own, open it from the library",
               (unsigned long long)(value & PROGRAM_INDEX_MASK));
  } else {
    log_notice("the game asked for another title (%016llx) to be started: open it from the library", (unsigned long long)value);
  }
  if (c->scheduler) c->scheduler->process_exited = true;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_unpop_to_user_channel(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                   IPC_Response *res) {
  log_gap(LOG_GAP_LAUNCH_DATA, "the game left data for its next start: dropped");
  return service_cmd_ok(c, self, req, res);
}

static const Service_Command k_application_functions_commands[] = {
    {1, cmd_pop_launch_parameter, "PopLaunchParameter"},
    {10, cmd_request_to_start, "CreateApplicationAndPushAndRequestToStart"},
    {12, cmd_request_to_start, "CreateApplicationAndRequestToStart"},
    {20, cmd_ensure_save_data, "EnsureSaveData"},
    {21, cmd_get_desired_language, "GetDesiredLanguage"},
    {22, service_cmd_ok, "SetTerminateResult_stub"},
    {23, cmd_get_display_version, "GetDisplayVersion"},
    {25, cmd_extend_save_data, "ExtendSaveData"},
    {26, cmd_get_save_data_size, "GetSaveDataSize"},
    {27, cmd_create_cache_storage, "CreateCacheStorage"},
    {28, cmd_get_save_data_size_max, "GetSaveDataSizeMax"},
    {30, service_cmd_ok, "BeginBlockingHomeButtonShortAndLongPressed_stub"},
    {31, service_cmd_ok, "EndBlockingHomeButtonShortAndLongPressed_stub"},
    {32, service_cmd_ok, "BeginBlockingHomeButton_stub"},
    {33, service_cmd_ok, "EndBlockingHomeButton_stub"},
    {40, service_cmd_out_u8_false, "NotifyRunning"},
    {50, cmd_get_pseudo_device_id, "GetPseudoDeviceId"},
    {60, service_cmd_ok, "SetMediaPlaybackStateForApplication_stub"},
    {65, service_cmd_out_u8_false, "IsGamePlayRecordingSupported"},
    {66, service_cmd_ok, "InitializeGamePlayRecording_stub"},
    {67, service_cmd_ok, "SetGamePlayRecordingState_stub"},
    {90, service_cmd_ok, "EnableApplicationCrashReport_stub"},
    {100, service_cmd_ok, "InitializeApplicationCopyrightFrameBuffer_stub"},
    {101, service_cmd_ok, "SetApplicationCopyrightImage_stub"},
    {102, service_cmd_ok, "SetApplicationCopyrightVisibility_stub"},
    {110, service_cmd_out_u8_false, "QueryApplicationPlayStatistics_stub"},
    {111, service_cmd_out_u8_false, "QueryApplicationPlayStatisticsByUid_stub"},
    {120, cmd_execute_program, "ExecuteProgram"},
    {121, service_cmd_ok, "ClearUserChannel_stub"},
    {122, cmd_unpop_to_user_channel, "UnpopToUserChannel_stub"},
    {123, cmd_get_previous_program_index, "GetPreviousProgramIndex"},
    {124, service_cmd_ok, "EnableApplicationAllThreadDumpOnCrash_stub"},
    {130, cmd_gpu_error_event, "GetGpuErrorDetectedSystemEvent"},
    {131, service_cmd_ok, "SetDelayTimeToAbortOnGpuError_stub"},
    {140, cmd_friend_invitation_event, "GetFriendInvitationStorageChannelEvent"},
    {141, cmd_no_data, "TryPopFromFriendInvitationStorageChannel"},
    {150, cmd_notification_event, "GetNotificationStorageChannelEvent"},
    {151, cmd_no_data, "TryPopFromNotificationStorageChannel"},
    {160, cmd_health_warning_event, "GetHealthWarningDisappearedSystemEvent"},
    {170, service_cmd_ok, "SetHdcpAuthenticationActivated_stub"},
    {210, cmd_event_210, "GetEvent210"},
    {1000, cmd_create_movie_maker, "CreateMovieMaker"},
};

static const Service_Command k_debug_functions_commands[] = {
    {0, service_cmd_ok, "NotifyMessageToHomeMenuForDebug_stub"},
};

static const Service_Command k_storage_commands[] = {
    {0, cmd_storage_open, "Open"},
};

static const Service_Command k_storage_accessor_commands[] = {
    {0, cmd_storage_get_size, "GetSize"},
    {10, cmd_storage_write, "Write"},
    {11, cmd_storage_read, "Read"},
};

static const Service_Command k_library_applet_accessor_commands[] = {
    {0, cmd_applet_state_event, "GetAppletStateChangedEvent"},
    {1, cmd_applet_is_completed, "IsCompleted"},
    {10, cmd_applet_start, "Start"},
    {20, service_cmd_ok, "RequestExit"},
    {25, service_cmd_ok, "Terminate"},
    {30, cmd_applet_get_result, "GetResult"},
    {50, service_cmd_ok, "SetOutOfFocusApplicationSuspendingEnabled_stub"},
    {60, service_cmd_ok, "PresetLibraryAppletGpuTimeSliceZero_stub"},
    {90, service_cmd_ok, "Unnamed90_stub"},
    {100, cmd_applet_push, "PushInData"},
    {101, cmd_applet_pop_out, "PopOutData"},
    {102, cmd_applet_push, "PushExtraStorage"},
    {AM_PUSH_INTERACTIVE_IN_DATA, cmd_applet_push, "PushInteractiveInData"},
    {104, cmd_no_data, "PopInteractiveOutData"},
    {105, cmd_applet_out_event, "GetPopOutDataEvent"},
    {106, cmd_applet_interactive_event, "GetPopInteractiveOutDataEvent"},
    {110, service_cmd_out_u8_false, "NeedsToExitProcess"},
};

#define AM_INTERFACE(name, table, state) SERVICE_INTERFACE(name, table, 0, state)

void am_set_social(Am_State *s, struct Social_State *social) { s->social = social; }

void am_set_movie_maker(Am_State *s, const Service_Interface *movie_maker) { s->movie_maker = movie_maker; }

void am_init(Am_State *s, uint8_t *storage_pool) {
  memset(s, 0, sizeof(*s));
  for (uint32_t i = 0; i < AM_STORAGE_CAPACITY; i++) {
    s->storages[i].data = storage_pool ? storage_pool + (uint64_t)i * AM_STORAGE_MAX_BYTES : NULL;
  }
  s->master_volume = 1.0f;
  s->next_layer_id = 1;
  s->player_select_uid[0] = ACC_USER_UID_LO;
  s->player_select_uid[1] = ACC_USER_UID_HI;
  s->oe = AM_INTERFACE("appletOE", k_oe_commands, s);
  s->ae = AM_INTERFACE("appletAE", k_ae_commands, s);
  s->proxy = AM_INTERFACE("IApplicationProxy", k_proxy_commands, s);
  s->common_state_getter = AM_INTERFACE("ICommonStateGetter", k_common_state_getter_commands, s);
  s->self_controller = AM_INTERFACE("ISelfController", k_self_controller_commands, s);
  s->window_controller = AM_INTERFACE("IWindowController", k_window_controller_commands, s);
  s->audio_controller = AM_INTERFACE("IAudioController", k_audio_controller_commands, s);
  s->display_controller = AM_INTERFACE("IDisplayController", k_display_controller_commands, s);
  s->library_applet_creator = AM_INTERFACE("ILibraryAppletCreator", k_library_applet_creator_commands, s);
  s->application_functions = AM_INTERFACE("IApplicationFunctions", k_application_functions_commands, s);
  s->debug_functions = AM_INTERFACE("IDebugFunctions", k_debug_functions_commands, s);
  s->storage = AM_INTERFACE("IStorage", k_storage_commands, s);
  s->storage.on_close = storage_on_close;
  s->storage_accessor = AM_INTERFACE("IStorageAccessor", k_storage_accessor_commands, s);
  s->library_applet_accessor = AM_INTERFACE("ILibraryAppletAccessor", k_library_applet_accessor_commands, s);
  s->library_applet_accessor.on_close = applet_on_close;
}

Error am_register(Am_State *s, SM_Registry *registry) {
  Error err = sm_registry_add(registry, "appletOE", &s->oe);
  if (error_is_ok(err)) err = sm_registry_add(registry, "appletAE", &s->ae);
  return err;
}

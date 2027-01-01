/**
 * fsp-srv over ramfs and the program's RomFS. See fs.h.
 */
#include "hle/services/fs/fs.h"

#include "hle/fs/save_archive.h"
#include "hle/fs/system_data.h"

#include "common/log.h"
#include "hle/services/service_util.h"

#include <stdlib.h>

#define FS_TIMESTAMP_BYTES 0x20u
#define FS_RANGE_INFO_BYTES 0x40u
#define FS_ENTRY_TYPE_OFFSET 0x304u
#define FS_ENTRY_SIZE_OFFSET 0x308u
#define FS_ACCESS_LOG_MODE_NONE 0u

static Fs_State *state_of(Service_Object *self) { return (Fs_State *)self->interface->service_state; }

/* Path from X buffer `index` (NUL-terminated, at most 0x300 chars). */
static uint32_t read_path(HLE_Context *c, const IPC_Request *req, uint32_t index, char out[FS_MAX_PATH_BYTES]) {
  memset(out, 0, FS_MAX_PATH_BYTES);
  if (index >= req->static_count) return FS_RESULT_INVALID_PATH;
  const IPC_Buffer *buf = &req->statics[index];
  const uint64_t n = buf->size < FS_MAX_PATH_BYTES - 1u ? buf->size : FS_MAX_PATH_BYTES - 1u;
  if (n && !error_is_ok(vmm_read_block(c->vmm, buf->gva, out, n))) return FS_RESULT_INVALID_PATH;
  return 0;
}

/* ------------------------------------------------------------------ */
/* IFileSystemProxy.                                                   */
/* ------------------------------------------------------------------ */

static HLE_ServiceResult cmd_open_sd_card(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)c;
  (void)req;
  Fs_State *s = state_of(self);
  if (s->sd_root == RAMFS_NO_NODE) return FS_RESULT_TARGET_NOT_FOUND; /* no RAM for it */
  (void)ipc_response_push_object(res, &s->filesystem, s->sd_root);
  return HLE_RESULT_SUCCESS;
}

/* {u32 partition} + path: an empty, writable ramfs per BIS partition, so
 * tools that browse NAND (file managers, installers) start; Voland has no
 * NAND image to show (§1.6). */
static HLE_ServiceResult cmd_open_bis(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                      IPC_Response *res) {
  (void)c;
  Fs_State *s = state_of(self);
  uint32_t partition = 0;
  (void)ipc_request_read_u32(req, 0, &partition);
  if (!s->pool || partition == 0) return FS_RESULT_TARGET_NOT_FOUND;
  Fs_Bis *slot = NULL;
  for (uint32_t i = 0; i < FS_MAX_BIS_PARTITIONS; i++) {
    if (s->bis[i].partition == partition) {
      slot = &s->bis[i];
      break;
    }
    if (!slot && s->bis[i].partition == 0) slot = &s->bis[i];
  }
  if (!slot) return FS_RESULT_TARGET_NOT_FOUND;
  if (slot->partition != partition) {
    if (ramfs_create_filesystem(s->pool, &slot->root) != 0) return FS_RESULT_ALLOCATION_TABLE_FULL;
    slot->partition = partition;
  }
  (void)ipc_response_push_object(res, &s->filesystem, slot->root);
  return HLE_RESULT_SUCCESS;
}

/* SaveDataSpaceId of temporary storage: gone when its title ends. */
#define FS_SAVE_SPACE_TEMPORARY 3u

uint32_t fs_save_root(Fs_State *s, uint8_t space, const uint8_t key[FS_SAVE_ATTRIBUTE_BYTES], bool create,
                      uint32_t *root) {
  if (!s->pool) return FS_RESULT_TARGET_NOT_FOUND;
  Fs_Save *free_slot = NULL;
  for (uint32_t i = 0; i < FS_MAX_SAVES; i++) {
    Fs_Save *save = &s->saves[i];
    if (!save->used) {
      if (!free_slot) free_slot = save;
      continue;
    }
    if (save->space == space && memcmp(save->key, key, FS_SAVE_ATTRIBUTE_BYTES) == 0) {
      if (save->deleted && !create) return FS_RESULT_TARGET_NOT_FOUND;
      save->deleted = false;
      *root = save->root;
      return 0;
    }
  }
  if (!create) return FS_RESULT_TARGET_NOT_FOUND;
  if (!free_slot) return FS_RESULT_ALLOCATION_TABLE_FULL;
  const uint32_t rc = ramfs_create_filesystem(s->pool, &free_slot->root);
  if (rc) return rc;
  free_slot->used = true;
  free_slot->space = space;
  memcpy(free_slot->key, key, FS_SAVE_ATTRIBUTE_BYTES);
  *root = free_slot->root;
  return 0;
}

void fs_save_name(const Fs_Save *save, char out[FS_SAVE_NAME_BYTES]) {
  static const char hex[] = "0123456789abcdef";
  out[0] = hex[save->space >> 4];
  out[1] = hex[save->space & 0xFu];
  out[2] = '-';
  for (uint32_t i = 0; i < FS_SAVE_ATTRIBUTE_BYTES; i++) {
    out[3u + 2u * i] = hex[save->key[i] >> 4];
    out[4u + 2u * i] = hex[save->key[i] & 0xFu];
  }
  out[FS_SAVE_NAME_BYTES - 1u] = '\0';
}

typedef struct Commit_Sink {
  Ramfs_Pool *pool;
  uint32_t node;
  uint64_t at;
} Commit_Sink;

static bool commit_sink_write(void *user, const void *bytes, uint64_t size) {
  Commit_Sink *c = (Commit_Sink *)user;
  if (ramfs_write(c->pool, c->node, c->at, bytes, size)) return false;
  c->at += size;
  return true;
}

/* The snapshots a commit is writing: this and the save's place in it. */
#define COMMIT_TEMP_PATH "/.commit"
#define COMMIT_TEMP_BYTES (sizeof(COMMIT_TEMP_PATH) + 1u)
_Static_assert(FS_MULTI_COMMIT_SAVES <= 10u, "one digit tells a commit's snapshots apart");

static void commit_temp_path(uint32_t index, char out[COMMIT_TEMP_BYTES]) {
  memcpy(out, COMMIT_TEMP_PATH, sizeof(COMMIT_TEMP_PATH));
  out[sizeof(COMMIT_TEMP_PATH) - 1u] = (char)('0' + index);
  out[sizeof(COMMIT_TEMP_PATH)] = '\0';
}

/* The save's current tree as an archive in the temporary file `temp`. */
static uint32_t snapshot_write(Fs_State *s, uint32_t root, const char *temp) {
  (void)ramfs_delete_file(s->pool, s->committed_root, temp);
  uint32_t rc = ramfs_create_file(s->pool, s->committed_root, temp, 0);
  Commit_Sink sink = {s->pool, 0, 0};
  if (!rc) rc = ramfs_lookup(s->pool, s->committed_root, temp, &sink.node);
  const Save_Archive_Sink archive = {&sink, commit_sink_write};
  if (!rc && !save_archive_write(s->pool, root, &archive)) rc = FS_RESULT_USABLE_SPACE_NOT_ENOUGH;
  return rc;
}

/* `temp` takes the place of the save's last snapshot. */
static uint32_t snapshot_publish(Fs_State *s, const Fs_Save *save, const char *temp) {
  char path[FS_SAVE_NAME_BYTES + 1u];
  path[0] = '/';
  fs_save_name(save, path + 1);
  /* The new snapshot's version goes past the one it replaces: version and
   * size are the host's manifest key, and most games' files keep their
   * sizes, so with the old version it would never be stored again. */
  uint32_t old = 0, version = 0;
  if (ramfs_lookup(s->pool, s->committed_root, path, &old) == 0) version = s->pool->nodes[old].version;
  (void)ramfs_delete_file(s->pool, s->committed_root, path);
  const uint32_t rc = ramfs_rename(s->pool, s->committed_root, temp, path, false);
  uint32_t made = 0;
  if (!rc && ramfs_lookup(s->pool, s->committed_root, path, &made) == 0 && s->pool->nodes[made].version <= version)
    s->pool->nodes[made].version = version + 1u;
  return rc;
}

uint32_t fs_commit_saves(Fs_State *s, const uint32_t *roots, uint32_t count) {
  if (!s->pool || s->committed_root == RAMFS_NO_NODE) return 0;
  const Fs_Save *saves[FS_MULTI_COMMIT_SAVES];
  uint32_t n = 0;
  /* The SD card and BIS partitions are none of these; temporary storage is
   * never kept, nor is a cache storage the title has deleted. */
  for (uint32_t r = 0; r < count; r++)
    for (uint32_t i = 0; i < FS_MAX_SAVES && n < FS_MULTI_COMMIT_SAVES; i++)
      if (s->saves[i].used && s->saves[i].root == roots[r] && s->saves[i].space != FS_SAVE_SPACE_TEMPORARY && !s->saves[i].deleted)
        saves[n++] = &s->saves[i];
  /* All into temporary files, and only then over the old snapshots: a full
   * pool keeps the previous commit of every one of them. */
  char temp[COMMIT_TEMP_BYTES];
  uint32_t rc = 0;
  for (uint32_t i = 0; i < n && !rc; i++) {
    commit_temp_path(i, temp);
    rc = snapshot_write(s, saves[i]->root, temp);
  }
  for (uint32_t i = 0; i < n && !rc; i++) {
    commit_temp_path(i, temp);
    rc = snapshot_publish(s, saves[i], temp);
    if (!rc) s->save_commits++;
  }
  if (rc) {
    for (uint32_t i = 0; i < n; i++) {
      commit_temp_path(i, temp);
      (void)ramfs_delete_file(s->pool, s->committed_root, temp);
    }
    log_warn("[fs] save commit not snapshotted (0x%x): it will not survive a reload", rc);
  }
  return rc;
}

uint32_t fs_commit_save(Fs_State *s, uint32_t root) { return fs_commit_saves(s, &root, 1); }

#define FS_SAVE_NOTICE_EVERY 25u
#define FS_SAVE_LOST_SECONDS 30u /* how long the player is told */

/* The title committed `count` filesystems: what persists, and the event log. */
static void commit_and_tell(Fs_State *s, const uint32_t *roots, uint32_t count) {
  if (fs_commit_saves(s, roots, count)) {
    /* The title goes on (its files are written), but nothing of this save
     * reaches the host: the player has to hear of it. */
    log_tell(FS_SAVE_LOST_SECONDS, "The game saved, but Voland could not keep it: the SD card is full. Free some space on it, then save again.");
    return;
  }
  /* The event log: the first save, then every FS_SAVE_NOTICE_EVERY. */
  s->commits++;
  if (s->commits == 1 || s->commits % FS_SAVE_NOTICE_EVERY == 0)
    log_notice("the game saved its progress (%llu save%s so far)", (unsigned long long)s->commits, s->commits == 1 ? "" : "s");
}

/* IFileSystem::Commit: the save's current tree becomes what persists. */
static HLE_ServiceResult cmd_commit(HLE_Context *c, Service_Object *self, const IPC_Request *req, IPC_Response *res) {
  (void)c;
  (void)req;
  (void)res;
  const uint32_t root = (uint32_t)self->state;
  commit_and_tell(state_of(self), &root, 1);
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* IMultiCommitManager: several filesystems committed as one           */
/* (nn::fs::Commit). Animal Crossing saves its island this way, and     */
/* stopped at its first save without it.                               */
/* ------------------------------------------------------------------ */

static void multi_commit_on_close(void *service_state, uint64_t object_state) {
  Fs_State *s = (Fs_State *)service_state;
  if (object_state < FS_MAX_MULTI_COMMITS) s->multi_commits[object_state].used = false;
}

static HLE_ServiceResult cmd_open_multi_commit(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)c;
  (void)req;
  Fs_State *s = state_of(self);
  for (uint32_t i = 0; i < FS_MAX_MULTI_COMMITS; i++) {
    if (s->multi_commits[i].used) continue;
    s->multi_commits[i] = (Fs_Multi_Commit){.used = true};
    (void)ipc_response_push_object(res, &s->multi_commit, i);
    return HLE_RESULT_SUCCESS;
  }
  return FS_RESULT_ALLOCATION_TABLE_FULL;
}

/* Add: the IFileSystem in input object 0. */
static HLE_ServiceResult cmd_multi_commit_add(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)c;
  (void)res;
  Fs_State *s = state_of(self);
  Fs_Multi_Commit *m = &s->multi_commits[self->state];
  const Service_Object *filesystem = ipc_request_in_object(self, req, 0);
  if (!filesystem || filesystem->interface != &s->filesystem) return IPC_RESULT_SF_INVALID_IN_OBJECT;
  const uint32_t root = (uint32_t)filesystem->state;
  for (uint32_t i = 0; i < m->count; i++)
    if (m->roots[i] == root) return HLE_RESULT_SUCCESS;
  if (m->count == FS_MULTI_COMMIT_SAVES) return FS_RESULT_UNSUPPORTED_OPERATION;
  m->roots[m->count++] = root;
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_multi_commit_commit(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                 IPC_Response *res) {
  (void)c;
  (void)req;
  (void)res;
  Fs_State *s = state_of(self);
  const Fs_Multi_Commit *m = &s->multi_commits[self->state];
  commit_and_tell(s, m->roots, m->count);
  return HLE_RESULT_SUCCESS;
}

/* A SaveDataAttribute's program id: its first field, little-endian. */
#define FS_ATTRIBUTE_PROGRAM_ID_BYTES 8u
/* ...and its SaveDataType byte, after program id, user id and system id. */
#define FS_ATTRIBUTE_TYPE_OFFSET 0x20u
#define FS_SAVE_TYPE_SYSTEM 0u
#define FS_SAVE_TYPE_SYSTEM_BCAT 6u

#define FS_SAVE_TYPE_CACHE 5u
/* A cache storage's index, two bytes into the fields after the type. */
#define FS_ATTRIBUTE_INDEX_OFFSET 0x22u
#define FS_SAVE_SPACE_USER 1u
/* Program ids that differ below this are one application's programs. */
#define FS_APPLICATION_PROGRAMS 0x100u

/* Saves that belong to a title (account, device, BCAT, cache, temporary). */
static bool is_title_save(const uint8_t key[FS_SAVE_ATTRIBUTE_BYTES]) {
  const uint8_t type = key[FS_ATTRIBUTE_TYPE_OFFSET];
  return type != FS_SAVE_TYPE_SYSTEM && type != FS_SAVE_TYPE_SYSTEM_BCAT;
}

static uint64_t attribute_program_id(const uint8_t key[FS_SAVE_ATTRIBUTE_BYTES]) {
  uint64_t id = 0;
  for (uint32_t i = 0; i < FS_ATTRIBUTE_PROGRAM_ID_BYTES; i++) id |= (uint64_t)key[i] << (8u * i);
  return id;
}

static void set_attribute_program_id(uint8_t key[FS_SAVE_ATTRIBUTE_BYTES], uint64_t id) {
  for (uint32_t i = 0; i < FS_ATTRIBUTE_PROGRAM_ID_BYTES; i++) key[i] = (uint8_t)(id >> (8u * i));
}

/* Saves Voland made before program ids were filled in are keyed with
 * program id 0. The first title to open such a save after the change
 * takes it over (renaming its committed archive too, so the host sees
 * the old name go and the new one appear). */
static void adopt_unkeyed_save(Fs_State *s, uint8_t space, const uint8_t key[FS_SAVE_ATTRIBUTE_BYTES]) {
  uint8_t legacy[FS_SAVE_ATTRIBUTE_BYTES];
  memcpy(legacy, key, sizeof(legacy));
  set_attribute_program_id(legacy, 0);
  for (uint32_t i = 0; i < FS_MAX_SAVES; i++) {
    Fs_Save *save = &s->saves[i];
    if (!save->used || save->space != space || memcmp(save->key, legacy, sizeof(legacy)) != 0) continue;
    char from[FS_SAVE_NAME_BYTES + 1u], to[FS_SAVE_NAME_BYTES + 1u];
    from[0] = to[0] = '/';
    fs_save_name(save, from + 1);
    memcpy(save->key, key, FS_SAVE_ATTRIBUTE_BYTES);
    fs_save_name(save, to + 1);
    if (s->committed_root != RAMFS_NO_NODE &&
        ramfs_rename(s->pool, s->committed_root, from, to, false) == 0)
      s->save_commits++;
    log_info("[fs] save %s now belongs to program %016llx", from + 1,
             (unsigned long long)attribute_program_id(key));
    return;
  }
}

/* {u8 space, pad[7], SaveDataAttribute attr (0x40)}: find or create.
 * Program id 0 means "the calling program", as on Horizon: each title
 * gets its own save. */
static HLE_ServiceResult cmd_open_save_data(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)c;
  Fs_State *s = state_of(self);
  if (!s->pool) return FS_RESULT_TARGET_NOT_FOUND;
  uint8_t in[8 + FS_SAVE_ATTRIBUTE_BYTES];
  if (!error_is_ok(ipc_request_read_bytes(req, 0, in, sizeof(in)))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  uint8_t *key = in + 8;
  uint32_t root = 0;
  const uint64_t owner = attribute_program_id(key);
  /* Another title's: there only if that title has saved. A game asks whether
   * its predecessor's save exists by opening it (nn::fs::IsSaveDataExisting). */
  const bool own = owner == 0 || s->program_id == 0 || owner / FS_APPLICATION_PROGRAMS == s->program_id / FS_APPLICATION_PROGRAMS;
  if (attribute_program_id(key) == 0 && s->program_id != 0 && is_title_save(key)) {
    set_attribute_program_id(key, s->program_id);
    if (fs_save_root(s, in[0], key, false, &root) == FS_RESULT_TARGET_NOT_FOUND) adopt_unkeyed_save(s, in[0], key);
  }
  const uint32_t rc = fs_save_root(s, in[0], key, own || !is_title_save(key), &root);
  if (rc) return rc;
  (void)ipc_response_push_object(res, &s->filesystem, root);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_open_data_storage_self(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                    IPC_Response *res) {
  (void)c;
  (void)req;
  Fs_State *s = state_of(self);
  if (!s->romfs) return FS_RESULT_TARGET_NOT_FOUND;
  (void)ipc_response_push_object(res, &s->storage, FS_STORAGE_CONTENT_ROMFS);
  return HLE_RESULT_SUCCESS;
}

/* The user's own copy of system data `data_id`, else Voland's stand-in. */
static bool find_system_data(const Fs_State *s, uint64_t data_id, Byte_Source *out, bool *stand_in) {
  *stand_in = false;
  if (system_data_open_user(s->pool, s->sd_root, data_id, out)) return true;
  *stand_in = system_data_open(data_id, out);
  return *stand_in;
}

/* Its slot: the one it has from an earlier open, else a free one. */
static Fs_System_Data *system_data_slot(Fs_State *s, uint64_t data_id) {
  Fs_System_Data *free_slot = NULL;
  for (uint32_t i = 0; i < FS_MAX_SYSTEM_DATA; i++) {
    if (s->system_data[i].data_id == data_id) return &s->system_data[i];
    if (!free_slot && s->system_data[i].data_id == 0) free_slot = &s->system_data[i];
  }
  return free_slot;
}

void fs_reopen_system_data(Fs_State *s) {
  for (uint32_t i = 0; i < FS_MAX_SYSTEM_DATA; i++) {
    Fs_System_Data *slot = &s->system_data[i];
    bool stand_in = false;
    memset(&slot->source, 0, sizeof(slot->source));
    if (slot->data_id) (void)find_system_data(s, slot->data_id, &slot->source, &stand_in);
  }
}

static HLE_ServiceResult cmd_open_data_storage_by_id(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                     IPC_Response *res) {
  (void)c;
  Fs_State *s = state_of(self);
  uint64_t data_id = 0;
  (void)ipc_request_read_u64(req, 8, &data_id);
  for (uint32_t i = 0; i < s->addon_count; i++) {
    if (s->addon_ids[i] != data_id) continue;
    log_info("[fs] OpenDataStorageByDataId(%016llx): add-on content", (unsigned long long)data_id);
    (void)ipc_response_push_object(res, &s->storage, FS_STORAGE_ADDON + i);
    return HLE_RESULT_SUCCESS;
  }
  Fs_System_Data *slot = data_id ? system_data_slot(s, data_id) : NULL;
  bool stand_in = false;
  if (slot && find_system_data(s, data_id, &slot->source, &stand_in)) {
    slot->data_id = data_id;
    if (stand_in && !s->wanted_refused) s->wanted_data = data_id;
    if (stand_in)
      log_warn("[fs] OpenDataStorageByDataId(%016llx): Voland's stand-in (no model data). A title that draws Miis "
               "needs your console's copy: add it under \"System files\" (a pre-decrypted %016llx .nca or a RomFS dump)",
               (unsigned long long)data_id, (unsigned long long)data_id);
    (void)ipc_response_push_object(res, &s->storage, FS_STORAGE_SYSTEM_DATA + (uint32_t)(slot - s->system_data));
    return HLE_RESULT_SUCCESS;
  }
  log_warn("[fs] OpenDataStorageByDataId(%016llx): system archives are not shipped (§1.6); add your console's "
           "copy under \"System files\" (a pre-decrypted %016llx .nca)",
           (unsigned long long)data_id, (unsigned long long)data_id);
  if (data_id >= SYSTEM_DATA_ID_FIRST && data_id <= SYSTEM_DATA_ID_LAST) {
    s->wanted_data = data_id;
    s->wanted_refused = true;
  }
  return FS_RESULT_TARGET_NOT_FOUND;
}

static HLE_ServiceResult cmd_get_access_log_mode(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                 IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)ipc_response_push_u32(res, FS_ACCESS_LOG_MODE_NONE);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_program_index(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)ipc_response_push_u32(res, 0); /* index */
  (void)ipc_response_push_u32(res, 1); /* count */
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* IFileSystem.                                                        */
/* ------------------------------------------------------------------ */

#define FS_ROOT(self) ((uint32_t)(self)->state)

static HLE_ServiceResult cmd_create_file(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                         IPC_Response *res) {
  (void)res;
  char path[FS_MAX_PATH_BYTES];
  uint64_t size = 0;
  if (!error_is_ok(ipc_request_read_u64(req, 8, &size))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  const uint32_t rc = read_path(c, req, 0, path);
  return rc ? rc : ramfs_create_file(state_of(self)->pool, FS_ROOT(self), path, size);
}

static HLE_ServiceResult cmd_delete_file(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                         IPC_Response *res) {
  (void)res;
  char path[FS_MAX_PATH_BYTES];
  const uint32_t rc = read_path(c, req, 0, path);
  return rc ? rc : ramfs_delete_file(state_of(self)->pool, FS_ROOT(self), path);
}

static HLE_ServiceResult cmd_create_directory(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)res;
  char path[FS_MAX_PATH_BYTES];
  const uint32_t rc = read_path(c, req, 0, path);
  return rc ? rc : ramfs_create_directory(state_of(self)->pool, FS_ROOT(self), path);
}

static HLE_ServiceResult delete_directory(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          bool recursive, bool clean_only) {
  char path[FS_MAX_PATH_BYTES];
  const uint32_t rc = read_path(c, req, 0, path);
  return rc ? rc : ramfs_delete_directory(state_of(self)->pool, FS_ROOT(self), path, recursive, clean_only);
}

static HLE_ServiceResult cmd_delete_directory(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)res;
  return delete_directory(c, self, req, false, false);
}

static HLE_ServiceResult cmd_delete_directory_recursively(HLE_Context *c, Service_Object *self,
                                                          const IPC_Request *req, IPC_Response *res) {
  (void)res;
  return delete_directory(c, self, req, true, false);
}

static HLE_ServiceResult cmd_clean_directory_recursively(HLE_Context *c, Service_Object *self,
                                                         const IPC_Request *req, IPC_Response *res) {
  (void)res;
  return delete_directory(c, self, req, true, true);
}

static HLE_ServiceResult rename_entry(HLE_Context *c, Service_Object *self, const IPC_Request *req, bool directory) {
  char from[FS_MAX_PATH_BYTES], to[FS_MAX_PATH_BYTES];
  uint32_t rc = read_path(c, req, 0, from);
  if (!rc) rc = read_path(c, req, 1, to);
  return rc ? rc : ramfs_rename(state_of(self)->pool, FS_ROOT(self), from, to, directory);
}

static HLE_ServiceResult cmd_rename_file(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                         IPC_Response *res) {
  (void)res;
  return rename_entry(c, self, req, false);
}

static HLE_ServiceResult cmd_rename_directory(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)res;
  return rename_entry(c, self, req, true);
}

static HLE_ServiceResult cmd_get_entry_type(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  Fs_State *s = state_of(self);
  char path[FS_MAX_PATH_BYTES];
  uint32_t node = 0;
  uint32_t rc = read_path(c, req, 0, path);
  if (!rc) rc = ramfs_lookup(s->pool, FS_ROOT(self), path, &node);
  if (rc) {
    log_debug("[fs] GetEntryType(\"%s\"): not there", path);
    return rc;
  }
  (void)ipc_response_push_u32(res, s->pool->nodes[node].is_dir ? RAMFS_DIRECTORY : RAMFS_FILE);
  return HLE_RESULT_SUCCESS;
}

static void file_on_close(void *service_state, uint64_t object_state) {
  Fs_State *s = (Fs_State *)service_state;
  if (object_state >= FS_MAX_OPEN_FILES || !s->files[object_state].used) return;
  Ramfs_Node *node = &s->pool->nodes[s->files[object_state].node];
  if (node->open_count) node->open_count--;
  memset(&s->files[object_state], 0, sizeof(s->files[object_state]));
}

static HLE_ServiceResult cmd_open_file(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                       IPC_Response *res) {
  Fs_State *s = state_of(self);
  uint32_t mode = 0;
  if (!error_is_ok(ipc_request_read_u32(req, 0, &mode))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  if (!(mode & (FS_OPEN_MODE_READ | FS_OPEN_MODE_WRITE))) return FS_RESULT_INVALID_OPEN_MODE;
  char path[FS_MAX_PATH_BYTES];
  uint32_t node = 0;
  uint32_t rc = read_path(c, req, 0, path);
  if (!rc) rc = ramfs_lookup(s->pool, FS_ROOT(self), path, &node);
  if (rc) {
    log_debug("[fs] OpenFile(\"%s\"): not there", path);
    return rc;
  }
  if (s->pool->nodes[node].is_dir) return FS_RESULT_PATH_NOT_FOUND;
  for (uint32_t i = 0; i < FS_MAX_OPEN_FILES; i++) {
    if (s->files[i].used) continue;
    s->files[i] = (Fs_Open_File){true, node, mode};
    s->pool->nodes[node].open_count++;
    (void)ipc_response_push_object(res, &s->file, i);
    return HLE_RESULT_SUCCESS;
  }
  return FS_RESULT_ALLOCATION_TABLE_FULL;
}

static void directory_on_close(void *service_state, uint64_t object_state) {
  Fs_State *s = (Fs_State *)service_state;
  if (object_state < FS_MAX_OPEN_DIRECTORIES) memset(&s->directories[object_state], 0, sizeof(s->directories[0]));
}

static HLE_ServiceResult cmd_open_directory(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  Fs_State *s = state_of(self);
  uint32_t mode = 0;
  if (!error_is_ok(ipc_request_read_u32(req, 0, &mode))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  char path[FS_MAX_PATH_BYTES];
  uint32_t node = 0;
  uint32_t rc = read_path(c, req, 0, path);
  if (!rc) rc = ramfs_lookup(s->pool, FS_ROOT(self), path, &node);
  if (rc) return rc;
  if (!s->pool->nodes[node].is_dir) return FS_RESULT_PATH_NOT_FOUND;
  for (uint32_t i = 0; i < FS_MAX_OPEN_DIRECTORIES; i++) {
    if (s->directories[i].used) continue;
    s->directories[i] = (Fs_Open_Directory){true, node, mode, s->pool->nodes[node].first_child};
    (void)ipc_response_push_object(res, &s->directory, i);
    return HLE_RESULT_SUCCESS;
  }
  return FS_RESULT_ALLOCATION_TABLE_FULL;
}

static HLE_ServiceResult cmd_get_free_space(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u64(res, ramfs_free_bytes(state_of(self)->pool));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_total_space(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u64(res, ramfs_total_bytes(state_of(self)->pool));
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_get_timestamp(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  Fs_State *s = state_of(self);
  char path[FS_MAX_PATH_BYTES];
  uint32_t node = 0;
  uint32_t rc = read_path(c, req, 0, path);
  if (!rc) rc = ramfs_lookup(s->pool, FS_ROOT(self), path, &node);
  if (rc) return rc;
  uint8_t stamp[FS_TIMESTAMP_BYTES];
  memset(stamp, 0, sizeof(stamp)); /* created/modified/accessed 0, is_valid 0 */
  log_gap(LOG_GAP_FILE_DATE, "the game asked when a file was made or changed: answered as not known");
  (void)ipc_response_push_bytes(res, stamp, sizeof(stamp));
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* IFile.                                                              */
/* ------------------------------------------------------------------ */

static Fs_Open_File *file_of(Service_Object *self) {
  Fs_State *s = state_of(self);
  return self->state < FS_MAX_OPEN_FILES && s->files[self->state].used ? &s->files[self->state] : NULL;
}

/* {u32 option, pad, s64 offset, u64 size} + B buffer -> s64 bytes read. */
static HLE_ServiceResult cmd_file_read(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                       IPC_Response *res) {
  Fs_State *s = state_of(self);
  const Fs_Open_File *f = file_of(self);
  if (!f) return HLE_RESULT_INVALID_STATE;
  if (!(f->mode & FS_OPEN_MODE_READ)) return FS_RESULT_INVALID_OPEN_MODE;
  uint64_t offset = 0, size = 0;
  if (!error_is_ok(ipc_request_read_u64(req, 8, &offset)) || !error_is_ok(ipc_request_read_u64(req, 16, &size))) {
    return IPC_RESULT_SF_INVALID_IN_HEADER;
  }
  const IPC_Buffer *buf = service_out_buffer(req, 0);
  if (!buf) return FS_RESULT_OUT_OF_RANGE;
  if (size > buf->size) size = buf->size;
  uint64_t total = 0;
  while (total < size) {
    const uint64_t want = size - total < FS_BOUNCE_BYTES ? size - total : FS_BOUNCE_BYTES;
    uint64_t got = 0;
    const uint32_t rc = ramfs_read(s->pool, f->node, offset + total, s->bounce, want, &got);
    if (rc) return rc;
    if (!got) break;
    if (!error_is_ok(vmm_write_block(c->vmm, buf->gva + total, s->bounce, got))) return HLE_RESULT_INVALID_POINTER;
    total += got;
  }
  (void)ipc_response_push_u64(res, total);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_file_write(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                        IPC_Response *res) {
  (void)res;
  Fs_State *s = state_of(self);
  const Fs_Open_File *f = file_of(self);
  if (!f) return HLE_RESULT_INVALID_STATE;
  if (!(f->mode & FS_OPEN_MODE_WRITE)) return FS_RESULT_INVALID_OPEN_MODE;
  uint64_t offset = 0, size = 0;
  if (!error_is_ok(ipc_request_read_u64(req, 8, &offset)) || !error_is_ok(ipc_request_read_u64(req, 16, &size))) {
    return IPC_RESULT_SF_INVALID_IN_HEADER;
  }
  const IPC_Buffer *buf = service_in_buffer(req, 0);
  if (!buf) return size ? FS_RESULT_OUT_OF_RANGE : HLE_RESULT_SUCCESS;
  if (size > buf->size) size = buf->size;
  if (offset + size > s->pool->nodes[f->node].size && !(f->mode & FS_OPEN_MODE_APPEND)) return FS_RESULT_NEED_APPEND;
  for (uint64_t done = 0; done < size;) {
    const uint64_t chunk = size - done < FS_BOUNCE_BYTES ? size - done : FS_BOUNCE_BYTES;
    if (!error_is_ok(vmm_read_block(c->vmm, buf->gva + done, s->bounce, chunk))) return HLE_RESULT_INVALID_POINTER;
    const uint32_t rc = ramfs_write(s->pool, f->node, offset + done, s->bounce, chunk);
    if (rc) return rc;
    done += chunk;
  }
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_file_set_size(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)c;
  (void)res;
  const Fs_Open_File *f = file_of(self);
  if (!f) return HLE_RESULT_INVALID_STATE;
  if (!(f->mode & FS_OPEN_MODE_WRITE)) return FS_RESULT_INVALID_OPEN_MODE;
  uint64_t size = 0;
  if (!error_is_ok(ipc_request_read_u64(req, 0, &size))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  return ramfs_set_size(state_of(self)->pool, f->node, size);
}

static HLE_ServiceResult cmd_file_get_size(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                           IPC_Response *res) {
  (void)c;
  (void)req;
  const Fs_Open_File *f = file_of(self);
  if (!f) return HLE_RESULT_INVALID_STATE;
  (void)ipc_response_push_u64(res, state_of(self)->pool->nodes[f->node].size);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_out_range_info(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  uint8_t info[FS_RANGE_INFO_BYTES];
  memset(info, 0, sizeof(info));
  (void)ipc_response_push_bytes(res, info, sizeof(info));
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* IDirectory.                                                         */
/* ------------------------------------------------------------------ */

static bool wanted(const Ramfs_Node *n, uint32_t mode) {
  return n->is_dir ? (mode & FS_DIR_MODE_DIRS) != 0 : (mode & FS_DIR_MODE_FILES) != 0;
}

static HLE_ServiceResult cmd_directory_read(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  Fs_State *s = state_of(self);
  if (self->state >= FS_MAX_OPEN_DIRECTORIES || !s->directories[self->state].used) return HLE_RESULT_INVALID_STATE;
  Fs_Open_Directory *d = &s->directories[self->state];
  const IPC_Buffer *buf = service_out_buffer(req, 0);
  const uint64_t capacity = buf ? buf->size / FS_DIRECTORY_ENTRY_BYTES : 0;
  uint64_t count = 0;
  uint8_t entry[FS_DIRECTORY_ENTRY_BYTES];
  while (count < capacity && d->cursor != RAMFS_NO_NODE) {
    const Ramfs_Node *n = &s->pool->nodes[d->cursor];
    d->cursor = n->next_sibling;
    if (!wanted(n, d->mode)) continue;
    memset(entry, 0, sizeof(entry));
    memcpy(entry, n->name, strlen(n->name));
    entry[FS_ENTRY_TYPE_OFFSET] = n->is_dir ? RAMFS_DIRECTORY : RAMFS_FILE;
    const uint64_t size = n->is_dir ? 0 : n->size;
    memcpy(entry + FS_ENTRY_SIZE_OFFSET, &size, sizeof(size));
    if (!error_is_ok(vmm_write_block(c->vmm, buf->gva + count * FS_DIRECTORY_ENTRY_BYTES, entry, sizeof(entry)))) {
      return HLE_RESULT_INVALID_POINTER;
    }
    count++;
  }
  (void)ipc_response_push_u64(res, count);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_directory_count(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                             IPC_Response *res) {
  (void)c;
  (void)req;
  Fs_State *s = state_of(self);
  if (self->state >= FS_MAX_OPEN_DIRECTORIES || !s->directories[self->state].used) return HLE_RESULT_INVALID_STATE;
  const Fs_Open_Directory *d = &s->directories[self->state];
  uint64_t count = 0;
  for (uint32_t n = s->pool->nodes[d->node].first_child; n != RAMFS_NO_NODE; n = s->pool->nodes[n].next_sibling) {
    if (wanted(&s->pool->nodes[n], d->mode)) count++;
  }
  (void)ipc_response_push_u64(res, count);
  return HLE_RESULT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* IStorage (the program's RomFS).                                     */
/* ------------------------------------------------------------------ */

/* The bytes an IStorage object serves (FS_STORAGE_*), or NULL. */
static const Byte_Source *storage_source(Service_Object *self) {
  const Fs_State *s = state_of(self);
  if (self->state == FS_STORAGE_CONTENT_ROMFS) return s->romfs;
  if (self->state >= FS_STORAGE_ADDON) {
    const uint64_t addon = self->state - FS_STORAGE_ADDON;
    return addon < s->addon_count ? &s->addon_romfs[addon] : NULL;
  }
  const Byte_Source *source = &s->system_data[self->state - FS_STORAGE_SYSTEM_DATA].source;
  return source->read ? source : NULL;
}

static HLE_ServiceResult cmd_storage_read(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)res;
  Fs_State *s = state_of(self);
  const Byte_Source *source = storage_source(self);
  if (!source) return FS_RESULT_TARGET_NOT_FOUND;
  uint64_t offset = 0, size = 0;
  if (!error_is_ok(ipc_request_read_u64(req, 0, &offset)) || !error_is_ok(ipc_request_read_u64(req, 8, &size))) {
    return IPC_RESULT_SF_INVALID_IN_HEADER;
  }
  const IPC_Buffer *buf = service_out_buffer(req, 0);
  if (!buf) return size ? FS_RESULT_OUT_OF_RANGE : HLE_RESULT_SUCCESS;
  if (size > buf->size) size = buf->size;
  if (self->state == FS_STORAGE_CONTENT_ROMFS)
    log_debug("[fs] romfs read 0x%llx+0x%llx to 0x%llx", (unsigned long long)offset, (unsigned long long)size,
              (unsigned long long)buf->gva);
  else
    log_debug("[fs] add-on or system data read 0x%llx+0x%llx of 0x%llx", (unsigned long long)offset, (unsigned long long)size,
              (unsigned long long)source->size);
  if (offset > source->size || size > source->size - offset) return FS_RESULT_OUT_OF_RANGE;
  /* Diagnostics: VOLAND_FS_HASH=1 logs each read's FNV-1a hash. */
  static int hash_reads = -1;
  if (hash_reads < 0) hash_reads = getenv("VOLAND_FS_HASH") != NULL;
  uint64_t hash = 0xcbf29ce484222325ull;
  for (uint64_t done = 0; done < size;) {
    const uint64_t chunk = size - done < FS_BOUNCE_BYTES ? size - done : FS_BOUNCE_BYTES;
    if (!error_is_ok(byte_source_read(source, offset + done, s->bounce, chunk))) return FS_RESULT_OUT_OF_RANGE;
    if (!error_is_ok(vmm_write_block(c->vmm, buf->gva + done, s->bounce, chunk))) return HLE_RESULT_INVALID_POINTER;
    for (uint64_t k = 0; hash_reads && k < chunk; k++) hash = (hash ^ s->bounce[k]) * 0x100000001b3ull;
    done += chunk;
  }
  if (hash_reads) log_info("[fs] read 0x%llx+0x%llx hash %016llx", (unsigned long long)offset, (unsigned long long)size,
                           (unsigned long long)hash);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_storage_get_size(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                              IPC_Response *res) {
  (void)c;
  (void)req;
  const Byte_Source *source = storage_source(self);
  (void)ipc_response_push_u64(res, source ? source->size : 0);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_unsupported(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                         IPC_Response *res) {
  (void)c;
  (void)self;
  (void)req;
  (void)res;
  return FS_RESULT_UNSUPPORTED_OPERATION;
}

/* ------------------------------------------------------------------ */
/* Tables.                                                             */
/* ------------------------------------------------------------------ */

/* The running title's cache storage in slot `i`. */
static bool is_own_cache(const Fs_State *s, uint32_t i) {
  const Fs_Save *save = &s->saves[i];
  return save->used && !save->deleted && save->space == FS_SAVE_SPACE_USER && save->key[FS_ATTRIBUTE_TYPE_OFFSET] == FS_SAVE_TYPE_CACHE &&
         attribute_program_id(save->key) == s->program_id;
}

static uint16_t attribute_index(const uint8_t key[FS_SAVE_ATTRIBUTE_BYTES]) {
  return (uint16_t)(key[FS_ATTRIBUTE_INDEX_OFFSET] | key[FS_ATTRIBUTE_INDEX_OFFSET + 1u] << 8);
}

/* SaveDataInfo: {u64 save id, u8 space, u8 type, pad, u128 user, u64 system
 * save id, u64 program id, u64 size, u16 index, ...}. */
#define FS_SAVE_INFO_BYTES 0x60u
#define FS_SAVE_INFO_SPACE 0x08u
#define FS_SAVE_INFO_TYPE 0x09u
#define FS_SAVE_INFO_USER 0x10u
#define FS_SAVE_INFO_PROGRAM_ID 0x28u
#define FS_SAVE_INFO_SIZE 0x30u
#define FS_SAVE_INFO_INDEX 0x38u
#define FS_ATTRIBUTE_USER_OFFSET 0x08u
#define FS_ATTRIBUTE_USER_BYTES 0x18u /* user id and system save id, side by side in both */
#define FS_CACHE_STORAGE_BYTES (64ull * 1024 * 1024) /* what one can hold, as reported: they grow as needed */

static void build_save_info(const Fs_Save *save, uint64_t id, uint8_t out[FS_SAVE_INFO_BYTES]) {
  memset(out, 0, FS_SAVE_INFO_BYTES);
  memcpy(out, &id, sizeof(id));
  out[FS_SAVE_INFO_SPACE] = save->space;
  out[FS_SAVE_INFO_TYPE] = save->key[FS_ATTRIBUTE_TYPE_OFFSET];
  memcpy(out + FS_SAVE_INFO_USER, save->key + FS_ATTRIBUTE_USER_OFFSET, FS_ATTRIBUTE_USER_BYTES);
  memcpy(out + FS_SAVE_INFO_PROGRAM_ID, save->key, FS_ATTRIBUTE_PROGRAM_ID_BYTES);
  const uint64_t size = FS_CACHE_STORAGE_BYTES;
  memcpy(out + FS_SAVE_INFO_SIZE, &size, sizeof(size));
  memcpy(out + FS_SAVE_INFO_INDEX, save->key + FS_ATTRIBUTE_INDEX_OFFSET, sizeof(uint16_t));
}

/* ReadSaveDataInfo -> s64 entries written: as many as fit, and none once
 * all were read (nn::fs::OpenCacheStorageList reads until then). */
static HLE_ServiceResult cmd_read_save_info(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                            IPC_Response *res) {
  Fs_State *s = state_of(self);
  Fs_Save_Reader *reader = &s->save_readers[self->state];
  const IPC_Buffer *out = service_out_buffer(req, 0);
  const uint64_t room = out ? out->size / FS_SAVE_INFO_BYTES : 0;
  uint64_t count = 0;
  for (; reader->cache_only && count < room && reader->next < FS_MAX_SAVES; reader->next++) {
    if (!is_own_cache(s, reader->next)) continue;
    uint8_t info[FS_SAVE_INFO_BYTES];
    build_save_info(&s->saves[reader->next], (uint64_t)reader->next + 1u, info);
    if (!error_is_ok(vmm_write_block(c->vmm, out->gva + count * sizeof(info), info, sizeof(info)))) return HLE_RESULT_INVALID_POINTER;
    count++;
  }
  (void)ipc_response_push_u64(res, count);
  return HLE_RESULT_SUCCESS;
}

static const Service_Command k_save_info_reader_commands[] = {
    {0, cmd_read_save_info, "ReadSaveDataInfo"},
};

static void save_reader_on_close(void *service_state, uint64_t object_state) {
  Fs_State *s = (Fs_State *)service_state;
  if (object_state < FS_MAX_SAVE_READERS) s->save_readers[object_state].used = false;
}

static HLE_ServiceResult open_save_reader(Fs_State *s, IPC_Response *res, bool cache_only) {
  for (uint32_t i = 0; i < FS_MAX_SAVE_READERS; i++) {
    if (s->save_readers[i].used) continue;
    s->save_readers[i] = (Fs_Save_Reader){.used = true, .cache_only = cache_only};
    (void)ipc_response_push_object(res, &s->save_reader, i);
    return HLE_RESULT_SUCCESS;
  }
  return FS_RESULT_ALLOCATION_TABLE_FULL;
}

/* The readers over every save list nothing: homebrew save managers then
 * show an empty list. */
static HLE_ServiceResult cmd_open_save_info_reader(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                   IPC_Response *res) {
  (void)c;
  (void)req;
  return open_save_reader(state_of(self), res, false);
}

static HLE_ServiceResult cmd_open_cache_reader(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                               IPC_Response *res) {
  (void)c;
  (void)req;
  return open_save_reader(state_of(self), res, true);
}

/* DeleteCacheStorage (u16 index). Any result outside fs's own stops the
 * title inside the SDK. */
static HLE_ServiceResult cmd_delete_cache_storage(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                  IPC_Response *res) {
  (void)c;
  (void)res;
  Fs_State *s = state_of(self);
  uint16_t index = 0;
  if (!error_is_ok(ipc_request_read_bytes(req, 0, &index, sizeof(index)))) return IPC_RESULT_SF_INVALID_IN_HEADER;
  for (uint32_t i = 0; i < FS_MAX_SAVES && s->pool; i++) {
    Fs_Save *save = &s->saves[i];
    if (!is_own_cache(s, i) || attribute_index(save->key) != index) continue;
    const uint32_t rc = ramfs_delete_directory(s->pool, save->root, "/", true, true); /* one of its files is open: TargetLocked */
    if (rc) return rc;
    save->deleted = true;
    char path[FS_SAVE_NAME_BYTES + 1u];
    path[0] = '/';
    fs_save_name(save, path + 1);
    if (s->committed_root != RAMFS_NO_NODE && ramfs_delete_file(s->pool, s->committed_root, path) == 0) s->save_commits++;
    log_info("[fs] cache storage %u deleted", index);
    return HLE_RESULT_SUCCESS;
  }
  return FS_RESULT_TARGET_NOT_FOUND;
}

/* IDeviceOperator: the SD card is always inserted (the ramfs pool is its
 * capacity), there is never a game card. */
static HLE_ServiceResult cmd_open_device_operator(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                                  IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_object(res, &state_of(self)->device_operator, 0);
  return HLE_RESULT_SUCCESS;
}

static HLE_ServiceResult cmd_sd_user_area(HLE_Context *c, Service_Object *self, const IPC_Request *req,
                                          IPC_Response *res) {
  (void)c;
  (void)req;
  (void)ipc_response_push_u64(res, ramfs_total_bytes(state_of(self)->pool));
  return HLE_RESULT_SUCCESS;
}

static const Service_Command k_device_operator_commands[] = {
    {0, service_cmd_out_u8_true, "IsSdCardInserted"},
    {1, service_cmd_out_u64_zero, "GetSdCardSpeedMode"},
    {3, cmd_sd_user_area, "GetSdCardUserAreaSize"},
    {4, service_cmd_out_u64_zero, "GetSdCardProtectedAreaSize"},
    {200, service_cmd_out_u8_false, "IsGameCardInserted"},
};

static const Service_Command k_proxy_commands[] = {
    {1, service_cmd_ok, "SetCurrentProcess"},
    {11, cmd_open_bis, "OpenBisFileSystem"},
    {18, cmd_open_sd_card, "OpenSdCardFileSystem"},
    {22, service_cmd_ok, "CreateSaveDataFileSystem"},
    {23, service_cmd_ok, "CreateSaveDataFileSystemBySystemSaveDataId"},
    {33, cmd_delete_cache_storage, "DeleteCacheStorage"},
    {51, cmd_open_save_data, "OpenSaveDataFileSystem"},
    {52, cmd_open_save_data, "OpenSaveDataFileSystemBySystemSaveDataId"},
    {53, cmd_open_save_data, "OpenReadOnlySaveDataFileSystem"},
    {60, cmd_open_save_info_reader, "OpenSaveDataInfoReader"},
    {61, cmd_open_save_info_reader, "OpenSaveDataInfoReaderBySaveDataSpaceId"},
    {62, cmd_open_cache_reader, "OpenSaveDataInfoReaderOnlyCacheStorage"},
    {68, cmd_open_save_info_reader, "OpenSaveDataInfoReaderWithFilter"},
    {200, cmd_open_data_storage_self, "OpenDataStorageByCurrentProcess"},
    {202, cmd_open_data_storage_by_id, "OpenDataStorageByDataId"},
    {203, cmd_open_data_storage_self, "OpenPatchDataStorageByCurrentProcess"},
    {400, cmd_open_device_operator, "OpenDeviceOperator"},
    {1003, service_cmd_ok, "DisableAutoSaveDataCreation_stub"},
    {1004, service_cmd_ok, "SetGlobalAccessLogMode_stub"},
    {1005, cmd_get_access_log_mode, "GetGlobalAccessLogMode"},
    {1006, service_cmd_ok, "OutputAccessLogToSdCard_stub"},
    {1011, cmd_get_program_index, "GetProgramIndexForAccessLog"},
    {1200, cmd_open_multi_commit, "OpenMultiCommitManager"},
};

static const Service_Command k_multi_commit_commands[] = {
    {1, cmd_multi_commit_add, "Add"},
    {2, cmd_multi_commit_commit, "Commit"},
};

static const Service_Command k_filesystem_commands[] = {
    {0, cmd_create_file, "CreateFile"},
    {1, cmd_delete_file, "DeleteFile"},
    {2, cmd_create_directory, "CreateDirectory"},
    {3, cmd_delete_directory, "DeleteDirectory"},
    {4, cmd_delete_directory_recursively, "DeleteDirectoryRecursively"},
    {5, cmd_rename_file, "RenameFile"},
    {6, cmd_rename_directory, "RenameDirectory"},
    {7, cmd_get_entry_type, "GetEntryType"},
    {8, cmd_open_file, "OpenFile"},
    {9, cmd_open_directory, "OpenDirectory"},
    {10, cmd_commit, "Commit"},
    {11, cmd_get_free_space, "GetFreeSpaceSize"},
    {12, cmd_get_total_space, "GetTotalSpaceSize"},
    {13, cmd_clean_directory_recursively, "CleanDirectoryRecursively"},
    {14, cmd_get_timestamp, "GetFileTimeStampRaw"},
};

static const Service_Command k_file_commands[] = {
    {0, cmd_file_read, "Read"},
    {1, cmd_file_write, "Write"},
    {2, service_cmd_ok, "Flush"},
    {3, cmd_file_set_size, "SetSize"},
    {4, cmd_file_get_size, "GetSize"},
    {5, cmd_out_range_info, "OperateRange"},
};

static const Service_Command k_directory_commands[] = {
    {0, cmd_directory_read, "Read"},
    {1, cmd_directory_count, "GetEntryCount"},
};

static const Service_Command k_storage_commands[] = {
    {0, cmd_storage_read, "Read"},
    {1, cmd_unsupported, "Write"},
    {2, service_cmd_ok, "Flush"},
    {3, cmd_unsupported, "SetSize"},
    {4, cmd_storage_get_size, "GetSize"},
    {5, cmd_out_range_info, "OperateRange"},
};

void fs_init(Fs_State *s, Ramfs_Pool *pool) {
  memset(s, 0, sizeof(*s));
  s->pool = pool;
  s->proxy = SERVICE_INTERFACE("fsp-srv", k_proxy_commands, 0x800, s);
  s->filesystem = SERVICE_INTERFACE("IFileSystem", k_filesystem_commands, 0, s);
  s->file = SERVICE_INTERFACE("IFile", k_file_commands, 0, s);
  s->file.on_close = file_on_close;
  s->directory = SERVICE_INTERFACE("IDirectory", k_directory_commands, 0, s);
  s->directory.on_close = directory_on_close;
  s->storage = SERVICE_INTERFACE("IStorage", k_storage_commands, 0, s);
  s->device_operator = SERVICE_INTERFACE("IDeviceOperator", k_device_operator_commands, 0, s);
  s->multi_commit = SERVICE_INTERFACE("IMultiCommitManager", k_multi_commit_commands, 0, s);
  s->multi_commit.on_close = multi_commit_on_close;
  s->save_reader = SERVICE_INTERFACE("ISaveDataInfoReader", k_save_info_reader_commands, 0, s);
  s->save_reader.on_close = save_reader_on_close;
  s->sd_root = RAMFS_NO_NODE;
  if (pool && ramfs_create_filesystem(pool, &s->sd_root) != 0) s->sd_root = RAMFS_NO_NODE;
  s->committed_root = RAMFS_NO_NODE;
  if (pool && ramfs_create_filesystem(pool, &s->committed_root) != 0) s->committed_root = RAMFS_NO_NODE;
  s->save_commits = 0;
}

void fs_reset_process(Fs_State *s, const Byte_Source *romfs, uint64_t program_id) {
  for (uint32_t i = 0; i < FS_MAX_OPEN_FILES && s->pool; i++) {
    if (s->files[i].used) file_on_close(s, i);
  }
  memset(s->files, 0, sizeof(s->files));
  memset(s->directories, 0, sizeof(s->directories));
  memset(s->multi_commits, 0, sizeof(s->multi_commits));
  memset(s->save_readers, 0, sizeof(s->save_readers));
  /* Temporary storage lasts as long as its title runs. A save with nothing
   * in it is none either: the host empties one the player deleted, and a
   * cache storage listed but empty is not what its title left there. */
  for (uint32_t i = 0; i < FS_MAX_SAVES && s->pool; i++) {
    if (!s->saves[i].used) continue;
    const bool empty = s->pool->nodes[s->saves[i].root].first_child == RAMFS_NO_NODE;
    if (s->saves[i].space != FS_SAVE_SPACE_TEMPORARY && !empty) continue;
    ramfs_destroy_filesystem(s->pool, s->saves[i].root);
    memset(&s->saves[i], 0, sizeof(s->saves[i]));
  }
  memset(s->system_data, 0, sizeof(s->system_data));
  s->wanted_data = 0;
  s->wanted_refused = false;
  s->romfs = romfs;
  s->program_id = program_id;
  s->commits = 0;
}


void fs_set_addons(Fs_State *s, const uint64_t *ids, const Byte_Source *romfs, uint32_t count) {
  s->addon_ids = ids;
  s->addon_romfs = romfs;
  s->addon_count = count;
}

Error fs_register(Fs_State *s, SM_Registry *registry) { return sm_registry_add(registry, "fsp-srv", &s->proxy); }

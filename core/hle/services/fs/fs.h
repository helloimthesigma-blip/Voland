/**
 * fsp-srv - the filesystem service (§12, §15). Registered as "fsp-srv".
 *
 * IFileSystemProxy:
 *   1 SetCurrentProcess, 18 OpenSdCardFileSystem, 51/52/53 Open*SaveData-
 *   FileSystem (created on first open - Voland has no separate creation
 *   step to fail), 22/23 Create*SaveDataFileSystem (succeed; idempotent),
 *   200 OpenDataStorageByCurrentProcess (the program's RomFS - an NRO's
 *   asset RomFS or the program NCA's RomFS section, as raw bytes the
 *   title parses itself), 202 OpenDataStorageByDataId (system archives:
 *   not shipped, TargetNotFound - §1.6), 203 OpenPatchDataStorage-
 *   ByCurrentProcess (same as 200; no updates yet), 400 OpenDevice-
 *   Operator (IDeviceOperator: SD card inserted with the ramfs capacity,
 *   no game card), 1003/1004/1005/1006/1011 access-log and auto-creation
 *   knobs, 1200 OpenMultiCommitManager.
 * IFileSystem: Create/Delete File/Directory(+Recursively), Rename*,
 *   GetEntryType, OpenFile, OpenDirectory, Commit, Get{Free,Total}Space-
 *   Size, CleanDirectoryRecursively, GetFileTimeStampRaw (zero times).
 * IFile: Read, Write (extends only with OpenMode_Append), Flush, SetSize,
 *   GetSize, OperateRange (zeros).
 * IDirectory: Read (0x310-byte DirectoryEntry records), GetEntryCount.
 * IStorage: Read, GetSize (read-only; Write is UnsupportedOperation).
 * IMultiCommitManager: Add (an IFileSystem), Commit (all of them, or none).
 *
 * Backing store: ramfs (hle/fs/ramfs.h) - the SD card and every save
 * live in one pool owned by the Emulator, so they persist across program
 * reloads in a session. Persisting them to OPFS / a host directory is the
 * platform's job (Phase 6 save management); the CLI can seed the SD card
 * from a host directory. Paths arrive in 0x301-byte X buffers.
 */
#ifndef SWITCH_HLE_SERVICES_FS_FS_H
#define SWITCH_HLE_SERVICES_FS_FS_H

#include <stdbool.h>
#include <stdint.h>

#include "hle/fs/ramfs.h"
#include "hle/kernel/ipc.h"
#include "hle/loader/byte_source.h"
#include "hle/services/sm/sm.h"

#define FS_MAX_PATH_BYTES 0x301u
#define FS_MAX_OPEN_FILES 256u
#define FS_MAX_OPEN_DIRECTORIES 64u
#define FS_MAX_SAVES 256u /* every stored save of the whole library is loaded at once */
#define FS_MAX_SYSTEM_DATA 5u /* the user's own archives and the stand-in (hle/fs/system_data.c) */
#define FS_BOUNCE_BYTES 0x10000u
#define FS_DIRECTORY_ENTRY_BYTES 0x310u
#define FS_OPEN_MODE_READ 1u
#define FS_OPEN_MODE_WRITE 2u
#define FS_OPEN_MODE_APPEND 4u
#define FS_DIR_MODE_DIRS 1u
#define FS_DIR_MODE_FILES 2u
/* IStorage object state: what the object reads. A title keeps several open. */
#define FS_STORAGE_CONTENT_ROMFS 0u /* the program's RomFS */
#define FS_STORAGE_SYSTEM_DATA 1u   /* + the archive's index in Fs_State.system_data */
#define FS_STORAGE_ADDON (FS_STORAGE_SYSTEM_DATA + FS_MAX_SYSTEM_DATA) /* + the add-on's index */

typedef struct Fs_Open_File {
  bool used;
  uint32_t node;
  uint32_t mode;
} Fs_Open_File;

typedef struct Fs_Open_Directory {
  bool used;
  uint32_t node;
  uint32_t mode;
  uint32_t cursor; /* next child node to return, RAMFS_NO_NODE at the end */
} Fs_Open_Directory;

#define FS_SAVE_ATTRIBUTE_BYTES 0x40u

typedef struct Fs_Save {
  bool used;
  uint8_t space;
  uint8_t key[FS_SAVE_ATTRIBUTE_BYTES]; /* SaveDataAttribute as sent */
  uint32_t root;
  bool deleted; /* by the title (DeleteCacheStorage): emptied and gone, its root kept - an open IFileSystem names it */
} Fs_Save;

/* An ISaveDataInfoReader: lists the running title's cache storages. */
#define FS_MAX_SAVE_READERS 4u
typedef struct Fs_Save_Reader {
  bool used;
  bool cache_only; /* false: lists nothing (the readers over every save) */
  uint32_t next;   /* the save slot to look at next */
} Fs_Save_Reader;

/* A system data archive the process opened (hle/fs/system_data.h). */
typedef struct Fs_System_Data {
  uint64_t data_id; /* 0 = unused slot */
  Byte_Source source;
} Fs_System_Data;

#define FS_MULTI_COMMIT_SAVES 10u /* filesystems in one nn::fs::Commit, as on Horizon */
#define FS_MAX_MULTI_COMMITS 4u   /* open at once; a title opens one per save */

typedef struct Fs_Multi_Commit {
  bool used;
  uint32_t count;
  uint32_t roots[FS_MULTI_COMMIT_SAVES]; /* added so far */
} Fs_Multi_Commit;

#define FS_MAX_BIS_PARTITIONS 8u

typedef struct Fs_Bis {
  uint32_t partition; /* BisPartitionId (0 = unused slot) */
  uint32_t root;
} Fs_Bis;

typedef struct Fs_State {
  Service_Interface proxy;
  Service_Interface filesystem;  /* object state: ramfs root node */
  Service_Interface file;        /* object state: open-file slot */
  Service_Interface directory;   /* object state: open-directory slot */
  Service_Interface storage;     /* object state: FS_STORAGE_* */
  uint64_t commits;              /* save commits this process (event log) */
  Service_Interface device_operator;
  Service_Interface multi_commit; /* object state: multi-commit slot */
  Service_Interface save_reader;  /* object state: save-reader slot */
  Ramfs_Pool *pool;              /* the Emulator's; outlives processes */
  uint32_t sd_root;
  Fs_Save saves[FS_MAX_SAVES];   /* survive reloads with the pool */
  /* Committed saves (hle/fs/save_archive.h): a hidden filesystem holding
   * one archive per save, "/SS-<attribute hex>", replaced whenever the
   * guest commits that save; the host persists these, not the live tree. */
  uint32_t committed_root;
  uint64_t save_commits;         /* bumped on every successful commit snapshot */
  Fs_Bis bis[FS_MAX_BIS_PARTITIONS]; /* empty NAND partitions (§1.6: no NAND image) */
  const Byte_Source *romfs;      /* the program's RomFS bytes, or NULL */
  /* Installed add-on content (DLC): data ids and their RomFS, served by
   * OpenDataStorageByDataId. The Emulator's (fs_set_addons). */
  const uint64_t *addon_ids;
  const Byte_Source *addon_romfs;
  uint32_t addon_count;
  Fs_System_Data system_data[FS_MAX_SYSTEM_DATA];
  /* The console's archive the program asked for last that the user has not
   * added: refused, or (unless one was refused) served as Voland's
   * stand-in. 0: none. What the shell names when the program then stops. */
  uint64_t wanted_data;
  bool wanted_refused;
  uint64_t program_id;           /* the running program's; fills attribute program id 0 */
  Fs_Open_File files[FS_MAX_OPEN_FILES];
  Fs_Open_Directory directories[FS_MAX_OPEN_DIRECTORIES];
  Fs_Save_Reader save_readers[FS_MAX_SAVE_READERS];
  Fs_Multi_Commit multi_commits[FS_MAX_MULTI_COMMITS];
  uint8_t bounce[FS_BOUNCE_BYTES];
} Fs_State;

/* The committed-archive name of save `index` ("SS-<attribute hex>"). */
#define FS_SAVE_NAME_BYTES (2u + 1u + 2u * FS_SAVE_ATTRIBUTE_BYTES + 1u)
void fs_save_name(const Fs_Save *save, char out[FS_SAVE_NAME_BYTES]);

/* Snapshots save `root` into the committed filesystem (as IFileSystem::
 * Commit does). Returns 0 or a Horizon fs result; the previous snapshot
 * stays if this one cannot be stored. */
uint32_t fs_commit_save(Fs_State *s, uint32_t root);
/* The same for up to FS_MULTI_COMMIT_SAVES saves as one: when one of them
 * cannot be stored, every one keeps its previous snapshot. */
uint32_t fs_commit_saves(Fs_State *s, const uint32_t *roots, uint32_t count);

/* Once per Emulator: interfaces, the SD card root, no saves. */
void fs_init(Fs_State *state, Ramfs_Pool *pool);
/* Per process: closes every open file/directory and sets the RomFS and
 * the program id that save attributes with program id 0 stand for. */
void fs_reset_process(Fs_State *state, const Byte_Source *romfs, uint64_t program_id);
/* The add-on content OpenDataStorageByDataId serves (`count` ids and
 * RomFS sources, owned by the caller until replaced). */
void fs_set_addons(Fs_State *state, const uint64_t *ids, const Byte_Source *romfs, uint32_t count);
/* After a save state: the open system data archives' sources point at this
 * session's tables again, not at those of the one that saved. */
void fs_reopen_system_data(Fs_State *state);
Error fs_register(Fs_State *state, SM_Registry *registry);
/* The ramfs root of the save (space, SaveDataAttribute); created when
 * `create` and absent. 0 or an fs result (TargetNotFound, table full). */
uint32_t fs_save_root(Fs_State *state, uint8_t space, const uint8_t key[FS_SAVE_ATTRIBUTE_BYTES], bool create,
                      uint32_t *root);

#endif /* SWITCH_HLE_SERVICES_FS_FS_H */

/**
 * System data archives a title mounts by data id (fsp-srv
 * OpenDataStorageByDataId), synthesized - Voland ships no Nintendo system
 * content (§1.6). An archive is listed here only when a title refuses to
 * run without it and a stand-in of Voland's own making satisfies it:
 *
 *   0100000000000802 MiiModel: the Mii renderer's resources. A title
 *   that draws Miis (Mario Kart 8 Deluxe) mounts it at start-up and aborts
 *   when it is missing. The stand-in has the archive's files, each holding
 *   only a resource header (its signature and version, no model data), so
 *   the mount and the opens succeed; Miis render without textures/shapes.
 *
 * The archives are RomFS images built once into static storage; the
 * returned source stays valid for the process.
 */
#ifndef SWITCH_HLE_FS_SYSTEM_DATA_H
#define SWITCH_HLE_FS_SYSTEM_DATA_H

#include <stdbool.h>
#include <stdint.h>

#include "hle/loader/byte_source.h"

/* The console's own data archives; other ids are a title's add-ons. */
#define SYSTEM_DATA_ID_FIRST ((uint64_t)0x0100000000000800ull)
#define SYSTEM_DATA_ID_LAST ((uint64_t)0x0100000000000FFFull)

#define SYSTEM_DATA_MII_MODEL ((uint64_t)0x0100000000000802ull)

/* True (and *out set) when Voland synthesizes `data_id`. */
bool system_data_open(uint64_t data_id, Byte_Source *out);

/* The user's own copy, preferred over any stand-in: a file on the SD card
 * named after the data id (16 lowercase hex digits) in the root or in
 * /systemdata, either a pre-decrypted data NCA (.nca: its RomFS section
 * is served) or a bare RomFS image (.romfs). Dumped from the user's own
 * console like their games (§1.6). True (and *out set) when found. */
/* What a file the user offers as system data is (the shell's "System
 * files"): a pre-decrypted data NCA (*data_id from its header), a bare
 * RomFS (the user says which archive), an encrypted NCA, or neither. */
typedef enum System_Data_Kind {
  SYSTEM_DATA_UNKNOWN = 0,
  SYSTEM_DATA_NCA = 1,
  SYSTEM_DATA_ROMFS = 2,
  SYSTEM_DATA_ENCRYPTED = 3,
} System_Data_Kind;
System_Data_Kind system_data_identify(const Byte_Source *file, uint64_t *data_id);

struct Ramfs_Pool;
bool system_data_open_user(struct Ramfs_Pool *pool, uint32_t sd_root, uint64_t data_id, Byte_Source *out);

/* A RomFS image with the given files in its root directory, into `out`
 * (at most `capacity` bytes). Returns the image size, 0 when it does not
 * fit. Exposed for tests. */
typedef struct System_Data_File {
  const char *name;
  const uint8_t *bytes;
  uint32_t size;
} System_Data_File;
uint64_t system_data_build_romfs(const System_Data_File *files, uint32_t count, uint8_t *out, uint64_t capacity);

#endif /* SWITCH_HLE_FS_SYSTEM_DATA_H */

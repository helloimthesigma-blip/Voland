# Mods

Voland applies mods you supply to any game: replaced or added game files
(LayeredFS), executable patches, replacement executables and cheats. It
ships no mods and points to no mod sites (DESIGN.md §19). Everything a mod
contains runs inside the emulated console, never as code in your browser.

## What works

| Kind | Where it goes in a mod folder | What happens |
|---|---|---|
| Game files (LayeredFS) | `romfs/...` | Each file replaces the game's file at the same path, or is added if the game has none. Folders are merged. |
| Executable patches | `exefs/<build id>.ips`, `exefs_patches/<name>/<build id>.ips` (IPS or IPS32), or any `*.pchtxt` | Applied to the matching executable (`main`, `subsdk*`, `sdk`, `rtld`) as it is loaded. The build id in the file name, or `@nsobid-` in a pchtxt, must match the executable, so a patch for another game version does nothing. |
| Replacement executables | `exefs/main`, `exefs/subsdk0`..`subsdk9`, `exefs/sdk`, `exefs/rtld`, `exefs/main.npdm` | The file replaces the game's own, or adds a module the game lacks (for example `subsdk9` plus `main.npdm`, which is how code-injection frameworks load). Frameworks built on exlaunch hook the game through Atmosphere's process-handle extension and `svcMapProcessMemory`, which Voland provides; a Tears of the Kingdom practice mod (`subsdk6`) loads and runs. |
| Whole-image replacements | `romfs.bin`, `exefs.nsp` (Atmosphere) | `romfs.bin` is a complete RomFS image used instead of the game's; loose `romfs/` files from any mod are still layered over it. `exefs.nsp` is a complete ExeFS (PFS0) used instead of the game's; loose `exefs/` files still replace its entries. A file that is not a valid image is ignored with a log line. |
| Game update | any `*.nca` (the update's decrypted program NCA) | The update's executables replace the base game's, and its RomFS is merged over the base game's, as the console does. Only an update for the loaded game is used: its program id must be the game's plus `0x800`. Patches and cheats then need the update's build ids. |
| DLC | any `*.nca` (each add-on's decrypted data NCA) | The game sees the add-on as installed and reads its files. Add-ons for other games are skipped. |
| Cheats | `cheats/<build id>.txt` | Atmosphere cheat format. `{Master}` codes always run; `[Named]` cheats start off and are switched on and off while playing (cheat databases carry variants for every save slot, and running them all from boot corrupts the game's data). They run 12 times a second, as on Atmosphere. |

Common folder layouts work as unpacked:

- `atmosphere/contents/<title id>/romfs/...`, `.../exefs/...`, `.../cheats/...`,
  `.../romfs.bin`, `.../exefs.nsp`.
  Files under another game's title id are skipped.
- `<title id>/romfs/...`, or plain `romfs/...`, `exefs/...`, `cheats/...`.
- `atmosphere/exefs_patches/<name>/<build id>.ips`.
- A `.pchtxt` anywhere in the mod.

Readmes, images and other files are ignored.

When two mods change the same file, the one higher in the list wins.
Patches and cheats from all enabled mods apply.

## In the browser

Open **Mods** in the side panel:

1. Load the game once, so Voland knows its title id.
2. Choose the game, then **Add mod folder** or **Add .zip / .7z**, or drop
   mod folders and `.zip` / `.7z` files onto the panel. Mods are copied into the
   browser's private storage (OPFS) for that game.
3. Tick or untick mods, and use ▲ / ▼ to set priority.
4. Load the game again. Mod changes apply at the next load.
5. While the game runs, its cheats are listed under **Running now**.
   Cheats switch on and off immediately.

Zip archives can use "stored" or "deflate" compression (what nearly every
zip tool writes), including zip64 for archives over 4 GB. 7z archives can
use LZMA2 (7-Zip's default), LZMA or no compression, solid or not, with
the x86 / ARM64 branch filters; encrypted (password) 7z archives and other
7z methods (PPMd, BZip2, BCJ2, ...) are not supported. Rar archives need
to be unpacked first, or re-packed as zip or 7z.

## On the command line

```
voland-cli run game.nca --mods DIR
voland-cli romfs game.nca [FILTER] [OUT_DIR] --mods DIR   # list / extract the modded RomFS
```

Each subfolder of `DIR` is one mod, applied in name order (earlier names
win). If `DIR` itself contains `romfs/`, `exefs/`, `cheats/` or
`atmosphere/`, it is treated as a single mod.

## Limits

- Mods can only be applied at load. Restart the game after changing them.
- Mods that read their own files from the SD card at run time (for example
  plugin loaders that look in `sd:/...`) need those files on the emulated
  SD card. Add them with **SD card** in the side panel, keeping their
  folder structure.
- A game update is used only when added as a mod (above). Loading the
  update NCA by itself is refused: it needs its base game.
- Updates and DLC must be pre-decrypted NCAs (docs/DUMP.md), like the
  game itself.
- A LayeredFS mod cannot delete a game file, only replace or add one.
- An executable patch or cheat file only applies to the exact game version
  it was made for. A patch that matches no loaded executable is named in
  the log ("is for another version of the game"), and each executable's
  build id is logged at load ("process: main ... build id ...").
- A save state loads only with the same RomFS mods, update and DLC, in the same order, as when it was made. Switching cheats or ExeFS patches does not matter.

## Mod repositories

You can add a mod repository by URL (DESIGN.md §19): **Mods → Mod
repositories → Add**, or open Voland with `?add-repo=<url>` (the "Add to
Voland" links a repository's site can offer). Voland ships with none.

- A repository is a `repository.json` (schema in DESIGN.md §19) on a site
  that allows cross-origin requests. GitHub Pages and releases do. Voland
  never fetches through a proxy, so a repository without CORS can't be
  used. Its error message says so.
- For the chosen game, the panel lists the repository's mods with their
  version, type and size. **Install** downloads the archive and checks its
  SHA-256 against the repository's before unpacking it (zip or 7z). It
  records where the mod came from, so newer versions show **Update**.
- Executable patches and cheats name the build id they were made for.
  Until the game has been loaded in this session, they are listed as "load
  the game once to check". If the build id doesn't match, they can't be
  installed.
- Adding or removing a repository never touches installed mods. Adding is
  refused when Voland is shown inside another site's frame.
- Only guest-side mod types exist (`romfs`, `exefs-patch`, `cheats`,
  `guest-nro`). There is no type for code that runs in the browser page.

## How it works

The core reads mod files on demand, the same way it reads the game file.
No mod is copied into memory whole.

- **LayeredFS** (`core/hle/loader/mods.c`, `layeredfs_build`) builds a new
  RomFS directory and file table. Unchanged files keep pointing at the
  game's data, and replaced or added files point at the mod's files. The
  game reads the merged image as if it were the original.
- **Patches** are applied to each executable's decompressed image before
  its memory permissions are set.
- **Cheats** (`core/hle/cheat_vm.c`) run on the emulator thread between
  guest runs. They change memory through the softmmu. Writes to code pages
  invalidate the JIT's translations of those pages.

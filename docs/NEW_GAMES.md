# Bringing up a new game

Voland was built up on Hollow Knight: Silksong and has since been brought
up on more titles. Where they stand (December 2026, browser, Chromium):

The fps figures are kept as they were recorded. Those from before 31 December
2026 can be up to about 5% too high (up to 11% for short windows), so values
just above 60 are the counting error; the README's note under its game table
says why.

| Game | State |
|---|---|
| Hollow Knight: Silksong | boot to gameplay at real speed, saves, video cutscenes; 2026-11-27: 53-60 fps in Bellhart and Bonetown, a 20-minute session at 59-60 fps without a frame gap over 50 ms |
| Hollow Knight | title, menus, saved games and new games (through the intro movie into King's Pass) play at real speed. The new-game intro used to stall after 13 pictures: an all-zero unused voice entry stopped the movie audio's voice 0, so its buffers never drained (fixed 2026-10-22) |
| Celeste | title, file select and gameplay; ~100 fps unpaced |
| Super Smash Bros. Ultimate | 2026-11-27: fights on 12 stages at 56-62 fps, with all 71 base fighters unlocked by an edited save (the game announces "All fighters now available!"). Earlier: matches with correct colours and saves; fights 22-27 fps on three cores (the default since 2026-10-25; 12-21 serial, random stages, pacing off); the VP9 opening movie plays in the browser (2026-10-23) |
| Mario Kart 8 Deluxe (32-bit) | 2026-11-27: all eight Grand Prix cups at 51-61 fps in races; the rare stop-drawing hang below was memory reads torn by another core's write (fixed 2026-11-24, 120 of 120 races clean since). 2026-11-21: Grand Prix races at 45-58 fps. Cloudtop Cruise's storm no longer washes out white: the game clears its two-layer light buffer one layer at a time and only layer 0 was cleared (fixed by honouring the clear's layer bits). Then open: about 2 Grand Prix runs in 10 stopped drawing (the game ran on, no fault) |
| Nine Sols | title, file select, the VP8 opening cinematic, gameplay and dialogue, ~22 fps. Speech bubbles render since 2026-10-24: the atlas (ASTC 12x12, 512x512) is read straight from the asset file in GOB blocks of 8 although its header says 16 - level 0's block height shrinks to the image like every level's |
| Animal Crossing: New Horizons | plays through the opening in the browser: Timmy and Tommy's check-in dialogue in 3D, name entry, birthday, hemisphere choice, the intro video, and arrival on the island (the Dodo Airlines dock, villagers walking; ~8 fps there at the time; 2026-11-27: 31-34 fps at full speed, a 20-minute session without an error, and winter and summer dates through the clock). The sea's black patches were fixed on 2026-11-21: draws that bind a target their pixel program has no output for now write it, as the hardware does, instead of keeping old contents; island arrival runs at ~29 fps (A advances dialogue, + confirms). It used to freeze about 1 run in 6: nvmap handed a freed handle number straight to the next CREATE, and the SDK's stale record made a pool register old memory (fixed 2026-10-30). The 3D scene (Timmy and Tommy at the Nook Inc. counter) renders; in the browser it is clean apart from small black blotches on the twins' fur (already in the lit HDR target). The CLI's software renderer speckles fine textures because it samples mip level 0 only. It was black because the tonemap pass grades the scene through an 8x8x8 colour LUT (3D texture) that read all zeros: the game's first frames submit ~2800 GPFIFO entries at once, more than the ioctl buffer took, so nvdrv rejected those submissions and the LUT was never drawn. Earlier black screen: the game wraps its pass-begin clears in conditional rendering (SET_RENDER_ENABLE), which Voland ignored, so a depth clear wiped the depth pre-pass. Played on 2026-12-26 from the arrival to the second day: tents, shaking trees, the campfire, the dream, the morning announcement, the phone; saving and "Save and end" work and the island is there at the next start (before that day the game stopped at its first save). The island runs at 15-17 fps on a hot M5, about half speed: the game steps 1/30 s per frame; indoors it is full speed. Needs the NG word list 2 system file (0100000000000823) |
| The Legend of Zelda: Breath of the Wild | 2026-12-19, on an M1: boots into a new game and the Shrine of Resurrection; edited saves reach the Great Plateau, Kakariko, Hateno, Gerudo Town, Goron City, Rito Village, Hebra, Hyrule Castle's sanctum and the insides of all four Divine Beasts. A blood moon plays its cutscene at midnight, and shield surfing works. The Sheikah Slate (Minus) opens its map (zoom, stamps, fast travel with its loading screen), runes, album and Compendium; an edited save needs the game's own `IsGet_PortableUnit` flag (set when Link picks the Slate up) or Minus does nothing. Runes, cooking, horse riding, shops, the Great Fairy and fights (a Lynel, Windblight Ganon, Calamity Ganon with the Divine Beasts' cutscene, Dark Beast Ganon) work, the Game Over screen continues from the last save, and save states load. 15-20 fps by place; the game moves its world at most 1/20 s a frame, so 20 fps is full speed |
| The Legend of Zelda: Tears of the Kingdom | 2026-11-27: 13-14 fps at Lookout Landing and on Great Sky Island at full game speed; edited saves also reach Kakariko, Hateno and Gerudo Town. A new area's first visit pauses while its shaders compile (gone once Chrome's shader cache holds them). 2026-11-22: plays the cave beneath Hyrule Castle, Great Sky Island and Lookout Landing (~13 fps in the cave, ~9-10 at Lookout Landing, full game speed). Speed on 2026-11-22: its FP code mostly ran in the helper (FPCR = FZ + DN, infinities, NaN compares, half conversions) until JIT 0.5.8/0.5.9 (Lookout Landing 8.2 -> 9.4 fps), and 36 ms free-running bursts cut the cores' parked time from ~16% to ~7% (+8%). It is bound by guest CPU time (frame skip does not raise the game's frame rate); a fourth core goes unused (its threads' core masks are the 3 application cores), and docked mode (1600x900) costs nothing. Memory at Lookout Landing (2026-11-21): ~10.9 GB in all (tab ~8.0 GB, Chrome's GPU process ~2.9 GB), down from ~16 GB: the GPU process held ~5.8 MB for each of ~1200 shader modules the executor kept alive (now the 64 most recently used), and unused WGSL helpers are no longer emitted. Fixed since: the loader crash about one boot in 15 (SignalToAddress left the SDK's light event signalled), lighting programs left untranslated (texture ops counted as four registers), and the cave's cyan legs and Lookout Landing's growing floor patches (its G-buffer flag target, bound but not output by floor and wall draws, kept old scenes' flags). History: plays its opening in the browser: title cards, then the descent with Zelda's subtitles (WebGPU, serial scheduler, ~4-10 fps). Its pixel programs read storage buffers (LDG): since 2026-10-23 those translate for the GPU (address from an NVN descriptor by IADD or MOV, or a register's single definition), so the torch-lit opening draws instead of skipping ~60% of its GPU draws; 2 programs whose address differs per branch remain. It runs on three cores by default since 2026-10-25: its multicore loader corruption came from the scheduler letting a lower-priority thread run on a core while a better one there could (see "Parallel cores" below). The JIT keeps at most 40960 regions installed per core (each costs ~30 KB of engine memory; the tab ran out of memory at ~200k); until 2026-11-21 the cap was 24576, which at Lookout Landing trimmed ~15k hot regions per 10 s and sank the frame rate from ~10 to ~5 fps over ten minutes. Since 2026-10-26 compressed textures that are not whole blocks upload compressed too (TOTK GPU textures >1 GB -> ~400 MB), so its tab plus Chrome GPU process went from ~9.5 GB to ~8.6 GB (tab ~5.7 GB, GPU process ~2.9 GB, of which ~0.5 GB are its own textures and targets); Chrome had hung on a 16 GB Mac. Speed (2026-10-24): ~2.6 fps in the gloom scene, bound by host CPU - two thirds the guest's own code (JIT, one core), a third waiting for the GPU thread (96% of its draws shade vertices on the CPU: small draws over 64 KB constant buffers, and untraced global memory); not shading, draw-call commands, compile churn or the CPU clock. The multicore fault recurs in its two "CreateAndDeleteThread" workers (an object with an entry count but a null entry array, ~115-155k slices natively); the exclusive-monitor ABA window it pointed at is closed but was not the cause. BCn/ASTC textures upload compressed on GPUs that sample them, which removed its "larger than the texture cache" misses. Where its time goes on three cores (2026-10-25, all-worker profile): the guest cores are busy only ~30% each, mostly waiting on the GPU command thread, which is the busiest (~48%). A quarter of that is compute shaders run on the CPU: of the 8 compute programs kept there, 6 sample textures and 2 use global atomics. Since 2026-10-25 GPU compute binds textures: the 2 that read a 320x180 2D buffer run on the GPU; the 4 particle programs sampling a 32^3 3D noise volume stay on the CPU: they also read a buffer outside their storage descriptors, which reads zeros on the GPU (their embers turned purple). Moving them changed no fps in the scene measured (10.35 both ways) |
| Pokemon Scarlet | 2026-12-23: new game through the opening, the first battle and catch, menus, boxes and the Pokedex, the Inlet Grotto, the battle with Arven, the lighthouse, Mesagoza, the Team Star grunts, the Tera Orb, and the academy: the first class, Arven, Cassiopeia and Nemona's three stories, the director's office, the dorm, and the start of the Treasure Hunt (2026-12-24), after which the world is open. The classroom (about 25 characters) runs at 28-29 fps on an M5 since 2026-12-23, from 9: the game skins its characters with stream output, which now runs on the GPU. The entrance hall runs at 29-30 fps, from 23 (long vertex ranges stay in the vertex pool), and the city outside the academy at 18-20, from 5 (it keeps 2,466 textures in use; the cache held 2,048). Trees, bushes, rocks and fences draw since 2026-12-23 (the instance id counted the base instance twice); 17-19 fps outdoors on a quiet M1 at full game speed (measured while it drew at 832x467; at 1280x720, its own size since, it ran as fast in a comparison). Its screen-space reflections are gathered on the GPU since stream version 27. At the beach they mirror about a height of 49.23, the number the game sends from its title screen on, while the ground there is at about 27, so few of them land on the water; whether a console gets the same number is not known. Untested past the start of the Treasure Hunt |
| Kirby and the Forgotten Land | 2026-12-26: boots without changes; new game through the opening, the first jungle, the city, the car ride, the first fight for Waddle Dee Town, the first save and the world map, a second start from that save, and the rest of the first world (Downtown Grassland, Through the Tunnel, Rocky Rollin' Road, A Trip to Alivel Mall and the boss Gorimondo) and, on 2026-12-27, the second world (Abandoned Beach, Concrete Isles, Scale the Cement Summit, Fast-Flowing Waterworks and the boss Tropic Woods: swimming, whirlpools, sailing a boat), and the tunnel with two players, one on the keyboard and one on a gamepad. A Treasure Road runs its clock at the console's speed. The town's cinema plays the opening film through, and a shift in its café can be played to the end. Seven things needed work. Its films (VP9) stopped after 21 s, and the ones in a corner of the screen went black after about an hour. The jungle ran at 9 fps, now 30: its fog stores images from compute programs, and each of 960 plants tested the depth buffer it was drawing to. The city ran at 13-15 fps, now 29: about 250 shader programs lie at over 1,000 addresses. The world map's ground had dark, hard-edged patches: it blends 17 textures and draws bound 16. Ground markings had dotted dark outlines, from the detail level of a texture read inside a branch. The 3D figures in its menus showed far parts over near ones: their depth buffer is smaller than the picture they are drawn into. The café's menu board showed blocks of colour: the game draws it into a 2560x1376 picture (14 MB), and targets over 10 MB were refused. |
| Octopath Traveler | 2027-01-01, by hand on the command line (software renderer): H'aanit's opening, the village, her first battle, saving at a save point, and "Continue" from that save at the next start. Looked at in the browser before: the title, the traveler map and Cyrus's opening. Seen once: the flash of an attack in battle lit figures and scenery in hard-edged patches. Six more runs from copies of the running emulator made just before it were clean, but only one of them showed the same attack; the cause is unknown. Known limit: the game draws the shadows of a point light with a geometry stage, which Voland leaves out (docs/NEXT.md section 9). Not checked in that run: its sound |

This page is the checklist for trying another one.

## 1. Run it and grab the report

1. Load the game's decrypted Program NCA. Use the game library, or "Load NCA…".
2. Let it run until it stops, crashes, or reaches the point you care about.
3. Click **Compatibility report** under the game, then **Copy** or **Save as file**.

The report holds every distinct warning or error the core logged, with
counts. It is grouped into crashes, missing services and commands,
failing calls, graphics, and audio. It also has renderer counters, game
speed, CPU backend, GPU and browser. Usually it says what is missing:

| In the report | Meaning |
|---|---|
| `[sm] GetServiceHandle("x"): no HLE service registered` | a whole service is missing |
| `[ipc] iface: unimplemented command N` | the service exists; command N does not |
| `[ipc] iface:Cmd failed: 0x...` | a call returned an error. Some of these are normal (file-exists checks return 0x202). |
| `svcBreak reason=0x80000007`, then `reason=0x0` | the game's own code threw an exception and aborted |
| `untranslatedGpuDraws` > 0 | shaders the WGSL translator could not handle (draws skipped) |
| `textureMisses` > 0 | texture formats or sizes the decoder does not support |
| `limit: ...` | a size or count of Voland's own was passed: something was left out |
| `gap: ...` | the game asked for something that is not there yet and went on. A notice: many games do without. If something is wrong in the game, start here |

Natively, `voland-cli run GAME.nca` prints the same lines. Two
environment variables help: `VOLAND_BACKTRACE=1` adds per-thread
backtraces, and `VOLAND_EXCEPTION_SCAN=1` adds IL2CPP exceptions (Unity
titles).

## 2. Known gaps

- **Parallel cores:** the open multicore bug was the pick letting a
  lower-priority thread run on a core while a better thread there could -
  something a Switch core never does, and a "polling" thread was treated
  as idle. With parallel cores the pick now follows the per-core rule
  (docs/PARALLEL.md "Pollers and priority"):
  - Mario Kart 8 Deluxe's black tiles at the start of a race are gone (two
    three-core browser races clean; every earlier one had them).
  - Tears of the Kingdom mostly stopped corrupting its resource data on
    three cores: 7 of 9 native runs clean, with 1 crash and 1 stall at
    boot, and 3 of 3 browser runs clean. It now runs on three cores by
    default: ~3x serial's progress per virtual second (1300 frames by 150 s
    virtual vs 400) at 3.3 fps. `?cores=0` goes back to serial.

- **Serial scheduling and pure spins:** on one host core (the CLI's
  default) the pick is global priority order, so a thread spinning in
  plain code with no SVC starves runnable threads of other guest cores.
  Breath of the Wild's MainThread (priority 44) spins on a save job that
  its SaveMgrThread (46) never gets to run. Use `--host-cores 3` in the
  CLI for it; the browser's default of three cores is fine.
- **Video:** NVDEC decodes H.264, VP8 and VP9 (through WebCodecs; VP9
  headers are rebuilt from the picture setup and NVDEC's probability
  tables). The native CLI has no VP9 decoder: VOLAND_VIDEO_PATTERN=1
  stands in a test picture there.
- **Shader instructions not decoded:** the warning lists every distinct
  opcode a program lacks. SURED is known with its handle in a register.
- **Images in shaders** (SUST, SULD, SUATOM) run on the CPU, but for
  passes that reduce into one small image (SURED,
  docs/GPU_COMMAND_STREAM.md "Image passes"). A pixel
  program that also draws keeps drawing on the GPU without them: its
  stores are dropped and its loads read 0 (a warning names it). One
  without colour or depth output runs on the CPU; images it loads from by
  a bound handle are read back from the GPU first, by a handle in a
  register they are read as guest memory has them.
- **Updates and DLC are not loaded.** Only the base program NCA runs.
  `OpenPatchDataStorageByCurrentProcess` serves the base RomFS.
- **System archives are not shipped** (§1.6). A game that mounts one
  (MiiModel, the NG word lists) needs the user's own console copy under
  "System files".
- **Offline services answer "signed out"** (`prepo`, `friend`, `bcat`,
  `caps`, `pctl`, `nifm`). Host names are never found (`sfdnsres`), and a
  socket is only given for wireless play. Online features stay empty by design
  (§1.6, §20).
- **Language**: Settings > Console language (Auto = the browser's). The log
  says `[am] GetDesiredLanguage: fr (...)`. Some games (Super Mario Odyssey)
  keep the language their save was made in: try a new save.
- **amiibo** (`nfp`): one virtual reader with nothing on it until the
  player puts a figure's dump on it (Controls tab; DESIGN.md §21). The log
  says `[nfp] amiibo on the reader` and, when a game writes to it,
  `application area ... created`. Super Mario Odyssey: hold Right on the D-pad,
  then put the figure on (a Mario figure makes Mario invincible). Mario Kart 8
  Deluxe: main menu > amiibo (Mii Suits), then put the figure on. Super Smash
  Bros. Ultimate: Games & More > amiibo makes a figure player; the figure is
  registered to Player under its file name. Breath of the Wild: the amiibo
  rune (rune wheel, after the story unlocks it and Options > amiibo is on),
  L, then put the figure on (Wolf Link's figure summons Wolf Link). What a game writes to a figure
  is stored in the browser (`amiibo: the figure's game data is stored`) and
  comes back with that figure's next tap (`stored application area ... is
  back`), so a figure player keeps its level across reloads.

## 3. Iterating

- Save a **save state** just before the problem: the whole machine, in
  one click, from the player bar. Fix, rebuild, reload, then load the state.
  A state loads when the build and memory layout match. A fresh page that
  boots the same game usually does.
- Natively, `--snapshot-at SLICE --snapshot-dir DIR` keeps a forked
  snapshot to run jobs from. `--savestate-check N:M` proves a state
  restores bit-exactly.

## 4. Native debugging aids

All are environment variables of `voland-cli` (diagnostics only):

- `VOLAND_SVC_TRACE=FROM:TO` logs every SVC in that virtual-tick window:
  thread, number, arguments, results. Services also log each event handle
  they hand out (`[ipc] event handle 0x...`), so a handle a thread waits on
  can be traced back to the command that created it.
- `VOLAND_PEEK=ADDR[:BYTES][,...]` dumps guest memory at exit (a resolved
  GOT entry, an object a stalled thread polls).
- `VOLAND_TRACE_CALLS=module+0xoff,...` logs calls to those addresses.
- `VOLAND_TRACE_DRAWS=START:LENGTH` logs every draw in a slice window with
  its target, blend state, textures and the pixel program's constants.
- `VOLAND_DUMP_SURFACES=DIR:F1,F2,...` writes the software renderer's
  surfaces at those frames; `--dump-shaders DIR` the decoded programs.
- `VOLAND_COMPUTE_MEMO_VERIFY=1` runs every memoized compute dispatch
  anyway and reports any difference.
- With modules dumped (`VOLAND_DUMP_MODULES=DIR`), a PLT stub's import is
  named by reading its GOT slot's relocation (the module's MOD0 dynamic
  section): titles without symbols still call the SDK by name.

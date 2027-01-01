# Next: Mario Kart 8 Deluxe at full speed, and online play

Notes for the next round of work (written 2026-10-09, not started). Where
things stand: MK8DX plays whole races in the browser with correct
rendering at ~17 fps serial / ~20 fps on three cores - about a third of
real game speed (the game runs in slow motion, since its logic is tied to
virtual time). Recipes and tools: `docs/JIT.md`, `docs/PARALLEL.md`,
`docs/ASYNC_GPU.md`.

## 1. MK8DX at the right speed

Target: 60 fps worth of game logic per wall second (100% speed), or 30 fps
with frame skip and the game still at 100% speed. Today: ~30-35%. Needs
roughly 3x.

**2026-12-05: race numbers before 5097eed measured a lighter game.** The
mini's race benchmark (mkfree.sh) dropped from ~59 to ~51.5 fps on
2026-12-04. A bisect over seven builds (two rounds, then 868b45d against
5097eed) puts the whole step at 5097eed, the fix that tells a title it is
in front again when an applet closes. The benchmark mashes A, which picks
"Create a Mii" at the Mii select; before that fix MK8DX never heard it was
back in front after the Mii editor and raced with less work: ~1,650
draws and ~78 passes a frame, against ~2,370 and ~165 in front (passes
ended by texture copies 729 -> 8,374 per 300 frames). A player who picks
an existing Mii always got the full game. So the honest race baseline on
the mini is ~51.5 fps at 100% speed (guest frame 18.3 ms; three cores
54-67% busy, GPU thread ~38%); compare only with runs from 5097eed on.

### What the measurements say (race, browser, 2026-10-09)

- **CPU worker: ~89% in JIT-compiled code**, spread thinly (no region over
  2%). The core's C is ~10% (softfloat leftovers, the dispatcher,
  `update_devices` once per slice).
- **Compiled regions are tiny.** 440 M region entries per 950k slices after
  today's call spanning (702 M before), ~6 guest instructions per entry.
  Each entry pays a prologue (registers loaded from the state), an epilogue
  and a chain lookup.
- **Three cores give only ~1.2x** over serial. Each core runs ~50% and is
  parked 30-40%: MK8DX's threads (main, prepare, two workers, presentation)
  wait on each other. The critical path is one thread per frame.
- GPU side is not the limit: the GPU worker is ~85% idle; stream waits
  ~10% in multicore runs.

### Ideas, biggest expected win first

1. **Find what the parked cores wait on.** Add wait-reason accounting to
   the parallel scheduler (which handle/event/futex each thread blocks on,
   and for how long, per frame). If MK8DX's main thread waits for a GPU
   fence or for vsync that virtual time reaches late, the fix is in time
   accounting, not CPU speed. Cheapest big lever if it is there.
2. **Bigger regions / cheaper transitions.** Keep guest registers in wasm
   locals across chained regions (pass them as parameters, or a
   per-region "live-in" set) so short regions stop reloading and spilling
   everything. Profile-guided region formation: after N entries, recompile
   a hot chain (A -> B -> C) as one region.
3. **Return-address prediction for calls whose target is unknown**
   (`blx rN` where the entry-state prediction misses): call the callee
   region as a wasm call instead of a tail call and return straight into
   the caller when the guest returns to the expected address.
4. **Thumb code is all interpreted.** ~14% of MK8DX's code is Thumb; it was
   not hot in profiles, but check per scene (menus, results screens).
5. **Remaining softfloat**: VRSQRTE/VRECPE estimates (table lookups could
   be inlined), any VFP op still on the exact path in hot loops.
6. **Frame skip + correct game speed.** If 100% CPU speed is out of reach,
   make frame skip keep game logic at full speed (render every other frame)
   - check how MK8DX's logic follows vsync first.

7. **Fewer render-pass splits (2026-11-29).** The race now runs at 59-60
   fps, but frames shown per second (57.5-58.7) are bounded by refresh
   ticks: the compositor holds the next tick until the shown copy is done,
   and that copy waits ~6 ms behind guest GPU work (the mini's GPU is
   ~61% busy, more on an M1). `?gputime=1` (timestamp queries per pass,
   `workers/gpu-pass-timer.ts`, reported after each measure; on Apple GPUs
   passes overlap, so since 2026-12-24 a pass counts only the time no
   earlier pass covered, and the sums are the GPU's busy time;
   `?gputime=N` lists the N longest) and the
   executor's "passes ended by" line show ~88 passes a frame. Per frame:
   ~62 are target changes, mostly 32x32 and 16x16 probe renders. ~15 are
   `buffer-write`: the vertex pool rewrites a page that the submission
   already used, through a copy, and a copy cannot be recorded inside a
   render pass. On a tile-based GPU each split stores the attachments and
   loads them again; for the 1280x720 G-buffer (six RG11B10 targets and
   depth) that is ~25 MB a split. The idea was to write such a page to a
   fresh place and point the later draws there instead of splitting the
   pass. **Upper bound measured, no gain (2026-11-29):** a throwaway build
   wrote those pages in place, with no split and the wrong order. Mini,
   two alternating rounds, three measures each: frames shown 55.8 and
   56.1/s against 56.1, fps 58.4 and 57.8 against 58.4, late ticks the
   same. The timed pass sum fell ~12%, but none of it reached the screen.
   Not worth building.

Measure with: `~/WORKSPACE/bot2-work/mk8web/race.sh` (serial is
deterministic; `CORES=3` for multicore, but multicore runs differ run to
run - A/B multicore in the CLI with env toggles instead), `--profile 10`
for the CPU profile, `voland-cli ... --jit-hot 25` for region entries.

### Known MK8DX visual issues (separate from speed)

- Black/yellow shards around the player's kart during some item/boost
  effects (reproducible in serial runs mid race 2). Not seen since: a
  driven Mario Kart Stadium lap (2026-11-15) and race shots from 8 cups, ~20
  tracks (2026-11-26), were clean.
- Occasional black blocky tiles over the track (seen in multicore runs,
  October: for ~5 s at race start, clean afterwards). 2026-12-04 (M1,
  3 cores, Mario Kart Stadium): 40 shots a second apart from the start
  line on, all clean.
- Environment reflections: MK8DX was thought to compress its env cubemap
  to BC3 on the GPU (RGBA32UI targets sampled as BC3). Checked 2026-12-04
  (M1, Mario Kart Stadium race, a log of every block-compressed texture
  bound over a render target's bytes): none in the whole race, while 108
  RGBA32UI 4x1 targets lived; reflections look right. Not a known bug now.
  A texture at another GPU address mapping the same memory would not show
  in that check.

## 2. Online play

### What is allowed (DESIGN.md §1.6, §20; CLAUDE.md hard rule 9)

- **Never** connect to Nintendo servers, ship Nintendo endpoints/DNS
  names/certificates, or emulate Nintendo's online backend (NPLN, Pia
  session brokering, NSO auth). Nintendo-online-only modes stay dead.
- No aggregation servers, no telemetry, nothing run by us that everyone
  depends on.
- **What works instead: the game's local-wireless mode over the
  internet.** Games like MK8DX have a "local wireless" multiplayer mode
  (consoles in the same room). Voland makes the `ldn:` service carry those
  packets over a WebRTC DataChannel to the other players' browsers. The game
  thinks it is on local Wi-Fi. This is how emulator online play (RyuLDN)
  has always actually worked. MK8DX supports it (up to 8 consoles).

### Where it stands

- `core/hle/services/network/network.c`: stubs for `bsd:` and `nifm:`;
  every socket call fails with ENETDOWN.
- `core/hle/services/network/ldn.c` (2026-12-04): `ldn:u` with the
  state machine, a hosted network listing this console alone, scans that
  find nothing (tests/ldn_test.c). Before it, MK8DX's Wireless Play
  crashed (svcBreak after sm refused "ldn:u"); now its lobby opens
  ("Create Room", empty lobby, scanning every few frames).
- `core/hle/services/network/bsd_udp.c` (2026-12-04): UDP sockets on the
  LDN network (tests/bsd_udp_test.c: two consoles back to back). MK8DX's
  Create Room now reaches character and kart select and its room; the
  race rules' OK stays greyed with one console. Its calls:
  Socket(AF_INET, SOCK_DGRAM, UDP), SO_BROADCAST, Bind(0.0.0.0:12345),
  RecvFrom with MSG_DONTWAIT in a loop. Flags are FreeBSD's numbers, but
  errno is Linux's: with FreeBSD's EAGAIN (35) the game left the room it
  had just made, with 11 it stays. The offline sockets still answer
  ENETDOWN as FreeBSD's 50 (Linux: 100) - check with the suite before
  changing it, every title sees it at boot.
- `core/hle/services/network/ldn_net.c` (2026-12-04): the messages that
  make several emulators one network (advertise, join, node list,
  reject, leave, data), transport-neutral; `network_link_take` /
  `network_link_deliver` are where a transport plugs in. Scan lists
  advertised networks, Connect joins (taking the lowest free node from
  the latest advertisement, since Connect cannot wait for the host:
  the host's node list confirms it or a REJECT drops it).
  tests/ldn_net_test.c: three consoles through an in-test transport.
- The page side (2026-12-04): the layout's network region (a message
  ring each way, net_ring.h / bindings/net-ring.ts, rule 6) and
  `src/net/wireless.ts` - `?wireless=ROOM` joins the tabs of one browser
  in that room over a BroadcastChannel and connects them with unordered,
  unreliable RTCDataChannels; every message goes to every other tab and
  each core keeps its own. Each tab names itself with a random console
  id (`emulator_set_console_id_ffi`).
- **First wireless race, 2026-12-04** (M1, `tools/wireless-pair.mjs`, two
  tabs): host creates a room, the guest sees it in its lobby and joins,
  both pick characters, the host sets the rules, both vote a course, and
  they race each other at Mario Kart Stadium (~40 datagrams each way per
  5 s, none lost). Two fixes it took: the host's game waits on the ldn
  state event, so a join is applied (and the event signalled) from
  socket calls and the emulator's device updates, not only from ldn:
  calls; and a console must not hear its own broadcasts - with them the
  host dropped the guest after ~30 s.
- **Play together tab** (2026-12-04, `src/ui/WirelessPanel.tsx`): across
  machines with no server - the host makes an invitation code per player,
  the player answers with a reply code, the host enters it (codes:
  deflated, base64url session descriptions with their ICE candidates,
  `src/net/wireless-codes.ts`). The host relays between its guests, so
  three or more players form a star. The tab states what connecting
  exposes (IP addresses; the other game's wireless messages). STUN/TURN
  servers are the player's own (none by default: same network or public
  IPv6 only). e2e/wireless.spec.ts connects two pages through the codes.
- Super Smash Bros. Ultimate (2026-12-04, one tab): Local Wireless
  crashed (svcBreak) because it opens an offline web page first and the
  web applets answered with nothing; they now close at once with a
  proper reply (am.c web_closed), and SSBU reaches its Rooms List
  ("Create a Room", scanning). News no longer crashes it either.
  **Two tabs, 2026-12-04: a wireless fight works** (Fox vs Fox at Wily
  Castle, the same damage and timer on both consoles, ~35 datagrams
  each way per second, none lost). The host must be at its fighter
  select when the guest joins: there it shows "A challenger named ...
  approaches!" and accepts with OK. Joining while the host sat at its
  stage-vote prompt ended in "Unable to join room" after ~25 s (the
  guest waits for the host's answer) - game behaviour, not a transport
  fault. Recipe: host Create a Room, OK (+), dismiss the prompt, pick a
  stage; guest joins once the host is at fighter select; both pick
  (+ readies, the host starts with L+R).
- **Companion server** (2026-12-05, `companion/server.mjs`,
  docs/COMPANION_API.md): room codes on a server a player runs; the
  Play together tab creates or joins a room, and everyone in it connects
  to everyone (e2e/wireless-room.spec.ts: three pages, one code, a full
  mesh). In memory, no dependencies.
- **Cert utility** (2026-12-05, `companion/cert.mjs`): one command makes
  a name-constrained CA (key discarded) and the server's certificate for
  its LAN addresses, and prints each OS's trust steps; `server.mjs
  --cert --key` serves HTTPS. Tested with Node's TLS and LibreSSL
  (a rogue certificate from the same CA fails the constraints); not yet
  with a browser trusting the CA (that needs the system trust store).
- **Two browsers, one room** (2026-12-05): `tools/wireless-pair.mjs
  --server URL --token T --server-cert server.crt` runs each player in
  its own browser (process and profile) and joins them through the
  Play together tab's companion room. Mario Kart 8 Deluxe on the M1,
  `companion/server.mjs` over HTTPS with `companion/cert.mjs`'s
  certificate (pinned in both browsers): host room, guest joined from
  the lobby, rules, course vote and a race at Mario Kart Stadium, each
  seeing the other's kart; ~40 datagrams a second each way, none
  dropped.
- Next: a real two-machine test (needs a second machine with a game);
  ACNH local play (two ACNH tabs need more
  memory than the one-ACNH-run rule on the M1 allows).
- Open in the service itself (found by reading, 2026-12-26): a station has
  no timeout on a host that went without a word, and a host none on a
  station: a tab closed in a room keeps its place there (a page loaded
  again is another console). It needs a keep-alive both ways. `Connect`
  answers at once and does not wait for the host's list, and a console's
  address is its place in the room, so it changes when it joins again.
- DESIGN.md §20 already describes the design (LDN transport, room codes,
  signalling, optional TURN, the first-use disclosure).

### Plan

1. **`ldn:` HLE service** (`core/hle/services/network/ldn.c`): the
   access-point/station state machine the game drives (create network,
   scan, connect, node list, disconnect), with packets in and out through
   one linear-memory ring (§6: no per-frame postMessage). Test with two
   emulator instances in one process first (the ring wired back to back).
2. **UDP sockets on the LDN network** (`bsd:`, done 2026-12-04 for one
   console; nifm below still open): the game's traffic
   is not inside `ldn:` but on ordinary UDP sockets bound to the
   network's address (DESIGN.md §20). Sockets on 169.254.x.x get a real
   implementation (bind, sendto/recvfrom, poll/select, non-blocking,
   broadcast) whose packets go to the same ring; everything else keeps
   failing with ENETDOWN. Test: two emulator instances back to back.
   **`nifm:` honesty**: report "connected" only while an LDN session is
   active.
3. **WebRTC transport** in a worker: unreliable, unordered DataChannel;
   one peer connection per other player; packets copied between the ring
   and the channel.
4. **Rooms**: a room code the host shares; signalling through a small
   self-hostable server (the user picks it - none shipped or default) or
   copy-paste offer/answer for two players with no server at all.
5. **Lobby UI**: host/join a room, see players, leave. MK8DX: both players
   pick "Wireless Play" in the menu.
6. Then: latency notes (WebRTC is slower than Wi-Fi; MK8DX tolerates it),
   TURN for symmetric NAT (user-configured).

Start with two local browser tabs on one machine (WebRTC loopback), MK8DX
wireless play, before anything crosses the internet.

## 3. Vertex data that stays on the GPU (proposal, 2026-11-08, not started)

**Why.** On the owner's M1, Super Mario Odyssey's frame copies about 7 MB
of draw data that did not change since the last frame: pulled vertex
streams (~3.4 MB), indices (~2.1 MB) and per-draw data (~1 MB), through
the core's GPU thread (memcpy into the ring), the GPU worker
(`writeBuffer`) and Chrome's GPU process. With BCn/ASTC now filtered by
the sampler (476f425) the M1 runs SMO CPU-contended at ~28 fps on its
four performance cores; with pixel shading off it reaches ~41, and the
copies are the part of that gap not spent shading. The mini (12 cores)
does not show it.

**Shape.** Vertex and index ranges live in GPU buffers that mirror guest
memory page by page and are re-uploaded only where the guest wrote:

- *Knowing what was written, without hashing.* `gpu_mirror` hashes each
  page once per submission, but a submission is every GPFIFO submit and
  copy launch (several per frame), so hashing every vertex page that
  often costs about what it saves. Instead, pages under a vertex mirror
  become *watched*: the softmmu walk (`vmm_translate_inline`, and the
  JIT's `FUNC_WALK`) refuses to fill a write translation for them, so a
  guest store there takes the slow path (`jit_helper_store` /
  `interp_write`). That path sets the page's dirty bit (an atomic bitmap
  the GPU thread reads), unwatches nothing, and performs the store. Reads
  are unaffected; a page nobody writes costs nothing.
- *Pages the guest writes every frame* (dynamic vertex buffers, UI) would
  take the slow path on every store. A page dirtied in N consecutive
  frames (N ~ 2) is unwatched and its streams go back to riding inline,
  as today; that decision is per page and can be revisited at a
  generation change.
- *Other writers* already report: DMA and 2D copies and VIC
  (`raster3d_sync_range` -> `gpu_mirror_cpu_wrote`), CPU-run compute
  (`g_compute_writes`); HLE writes through `vmm_write*` need the same
  dirty mark.
- *Unmap / permission change* bumps `vmm_map_generation`; mirrors drop
  pages whose translation changed, as the JIT's carried TLB does.
- *GPU side.* Today one resident buffer per draw (`VS_RESIDENT_BINDING`)
  and 32 mirrors of 4 MiB; SMO's streams are spread over far more memory
  than that. Mirrors would become fixed-size chunks (e.g. 1 MiB, keyed by
  address, LRU over a budget), a draw binds the chunk(s) holding its
  streams, and indices need INDEX usage on the chunk buffers (or a
  separate index chunk set).

**Costs and risks.** The watch check sits on the store walk, the JIT's
hottest path after loads - it must stay one extra bit test in the walk
(not in the cached fast path). Stream format change (a draw referring to
chunk ids and offsets for vertices and indices), a version bump, and
GPU_COMMAND_STREAM.md. Header changes in `core/common/vmm.h` (watch,
dirty bitmap) per the interface rule.

**Measured (2026-11-08, `VOLAND_VERTEX_PAGE_STATS=1`, SMO gameplay on the
mini).** Per 600 frames, vertex streams and index buffers were read from
303.5k guest pages (once per frame each, ~506 pages = ~2 MB a frame), of
which ~4.3k had changed since the frame they were last read in: **~7
pages a frame (1.4%)**. Nearly all of the ~5 MB re-sent per frame is the
same bytes.

That also changes the cost argument above: hashing a page at its first
use in a submission (what `gpu_mirror` does) costs about the pages a frame
reads, ~2 MB of hashing, not every vertex page per submission - far
cheaper than the three copies of ~5 MB it replaces. So the first version
can keep `gpu_mirror`'s hash-on-use and needs no write tracking; the work
is on the GPU side (chunked mirrors over a byte budget instead of 32 x 4
MiB, several resident bindings or one chunk pool, indices from a mirror).
Write tracking stays the fallback if hashing shows up in profiles.

Stream shapes (same run): 24.8 M pulled streams, 2.6 KB on average; 2.9%
cross a 64 KiB boundary, 0.23% a 1 MiB one, 0.56% exceed 64 KiB. Distinct
1 MiB chunks read per frame: 36 on average, 59 at most. So: one pool
buffer of 1 MiB chunks (120 of them, under the 128 MiB default binding
limit), LRU between frames, a stream inside one chunk read from the pool
(the existing BUFFER_CREATE / BUFFER_WRITE records and the resident
binding), the rest inline as today.

Built (2026-11), then reshaped by what the games did:
- Tears of the Kingdom's meshes (~400 KB) often crossed a 1 MiB chunk end
  (3.2 GB inline per 20 s). A slot now holds its 1 MiB chunk plus the
  first half of the next (80 slots of 1.5 MiB, still 120 MiB). 2 MiB slots
  (60) fixed TOTK but halved the distinct data held. Super Mario Odyssey
  then reloaded chunks (0 -> 6,900 loads per 600 frames).
- Guest index buffers are read from a pool too (stream v16,
  GPU_DRAW_POOLED_INDICES), but a separate one (48 slots, bound only as an
  index buffer). Sharing the vertex pool evicted SMO's vertex chunks
  (18,900 loads, 2 GB re-uploaded per 600 frames).
- A pooled triangle list's indices past the first batch are not walked on
  the CPU at all, only scanned for their range (gpu_index_fast): SMO pools
  ~1.3 M indices a frame.
- Pages are hashed where they lie (`vmm_hash_block`, 2026-12-24), without a
  copy first: about 3% fewer cycles a frame on the draw thread in Pokemon
  Scarlet's city. A guest thread may write a page meanwhile, so what goes up
  is copied and hashed again, and that hash is the one kept.
- Compute programs that read uniform buffers by address run on the GPU since
  2026-12-24 (DESIGN.md §25). Tears of the Kingdom's particle programs may
  gain by it too; not measured there yet.
- A stream or index buffer too long for a slot is kept in a run of
  neighbouring slots, up to 24 MiB (`vpool_run`, 2026-12-24). Pokemon
  Scarlet's academy hall drew ranges of 1.7 MiB 35 times a frame, which put
  59 MiB a frame into the draws: 23 -> 30 fps, GPU thread 80% -> 43% busy.
  A run holds the guest's bytes only; a range with vertices that stream
  output left in the pool rides inline. Without enough free neighbours the
  stream rides inline too, and counts towards the pool's growth.
  A pool that cannot grow and loads more than it holds goes 3,600 frames
  without runs (`VPOOL_RUNS_REST`). Memory the CPU writes in the middle of
  a submission (stream output or a compute program that runs there) is
  compared again at its next draw, in both pools (`vpool_compare_again`).
- Lookups start from a per-chunk slot hint (VPOOL_HINTS) instead of
  scanning every slot.
- Constant buffers are read once per submission and again only after a
  GPU-side write (raster3d_note_gpu_write). This is the same idea for
  constants: SMO read ~10.7 GB of them per 600 frames, mostly unchanged.

## 4. Tears of the Kingdom's GPU thread (measured 2026-11-29, not started)

Gerudo Town is TOTK's slowest region (11.4 fps on the mini). There the C
GPU thread, which turns the game's methods into stream records, is 72-76%
busy. The guest cores are 60-68% busy and the WebGPU executor 39%, so
the GPU thread is the closest to a limit.

Browser profile (profile-all, 15 s), self time on the GPU thread:
`run_draw` (raster3d_draw inlined) 17.9%, `vmm_read_block` 6.3%,
`gpu_pool_put` 5.8%, `assemble` 4.5%, `gpu_vs_primitive_ids` 4.2%,
`vpool_window` 3.0%, `gpu_prepare_textures` 2.6%, `engine3d_method` 2.3%,
`env_setup` 2.3%.

Three timer builds (not committed) split raster3d_draw. The figures are
cumulative over one session; timers add ~15%.

| What | Share of raster3d_draw | Per draw |
|---|---|---|
| gpu_prepare_textures (bindings, shader lookup, constant buffers to the pool) | 28% | 1.8 us |
| gpu_draw_end (mostly gpu_emit_draw) | 14% | 0.9 us |
| gpu_draw_begin | 6% | 0.4 us |
| The rest: program lookup, env_setup, setup_state, the first triangle, index batches | ~50% | ~3 us |

What it rules out:

- **A bulk path for triangle strips.** Indexed triangle lists take 63 s
  of the draw time and strips 9 s, so strips are ~3% of the GPU thread
  (Lookout Landing ~5%).
- **Memoizing the index-range scan.** gpu_index_fast scans 6.9 M of the
  15 M list draws but takes only 2.3 s of 63 s, although 92% of their
  (buffer, first, count) keys repeat.

The cost is per draw: ~3,000 list draws a frame at ~4-6 us each, with no
single hotspot. Levers, biggest expected first:

1. **Skip translation for a draw whose state is unchanged.** Key the draw
   by the method state it reads (programs, bindings, render state
   registers, constant-buffer reads) and reuse the last record's
   bindings, shader id and pool offsets.
2. **Split the GPU thread.** Methods and state on one thread; record
   building (textures, pool, emit) on a second, pipelined a draw behind.

**Ceiling measured 2026-12-07 (mini, Gerudo, the owner's 100% save):**
frame skip 3 (an experiment build forcing it in vi.c, so 3 of 4
frames' draws never reach raster3d) took the GPU thread from 69% to 37%
busy, and the game ran 3.24 drawn frames a second = 13.0 game frames,
against 13.1 with every frame drawn, both at full game speed. With
three quarters of the GPU thread's draw work gone the frame rate did
not move: Gerudo is bound by the guest CPU, and neither lever below
would raise it there. Keep them for scenes where the GPU thread is the
measured limit.

Rito Village (2026-12-10, mini, the owner's 100% save, the frame-skip
setting switched in one session): skip 0 / 3 / 0 gave 13.7 / 3.92 drawn
(15.7 game frames) / 16.0 fps, GPU thread 68% / 40% / 76% busy, full
game speed throughout. Rito is guest-CPU bound too, although its GPU
thread looks the busiest part.

Fast travel (2026-12-10, mini, Lookout Landing to its Skyview Tower, a
screenshot a second): the loading screen lasts 22-24 s, against roughly
10 s on a Switch. Not file reads (the session's 6,000 reads, 880 MiB,
took 3.4 s in all) and not the JIT's live cap: the cores evict ~5,000
regions per 10 s while loading, yet a cap of 98,304 loaded in 21-24 s
like the default 40,960 (22-24 s, 4 loads each). Loading is guest CPU
work, about as much slower than a Switch as play is.

Measure the ceiling first. On 2026-11-20 a timer build that never
re-checked textures or vertex-pool pages once synced gained only +5% in
the cave, and frame-skip tests there showed the guest CPU as the bound.
A build that skips the GPU thread's work for repeated draws, even
incorrectly, shows what either lever can give before building it.

**2026-12-01, the M1 (native bench).** A snapshot server at the cave
(slice 2.5M, `VOLAND_GPU_COMPRESSION=3`, `VOLAND_LOG_LEVEL=warn`, job
`max_slices 2560000`) replays the same 175,876 draws in each job, and
`--gpu-async` prints the GPU thread's microseconds a draw. macOS
`sample` on a job then splits raster3d_draw, which the browser profile
cannot because wasm inlines it. Two finds, one change, with A/B
(3 rounds each, same server): 6.19-6.22 -> 5.33-5.71 us a draw (-12%).

- The index widening loop of non-bulk draws did a variable-size
  `memcpy` per index (a call and a stalled reload): about a sixth of
  the GPU thread. Now one loop per index size.
- `bits_at` took unaligned fields bit by bit, 32 steps for each
  10:10:10:2 normal of raw vertex inputs. Now byte by byte.

Debug logging was most of a native run's time: the cave snapshot took
~60 min at debug and 11 min at warn, and the GPU thread waited on the
stderr lock for 20% of its samples.

The same bench then found one cave triangle whose ids span 22,680 to
97,822 (2.1 MB at 28 bytes an id, past the 2 MiB data window).
`gpu_pull_off` stopped pulling there and fetched the rest of its draw,
~46k vertices, on the CPU (`fetch_attribute` + decode, ~13% of the
thread). Such a primitive now goes alone into a record of fetched
inputs and the draw pulls again (at most 16 a draw): 5.07-5.31 ->
4.14-4.54 us a draw over 200k slices (3 rounds); a cap of 64 or none
measured the same.

In the browser on the M1 (TOTK save, a cave, Chrome, 15 s after 60 s,
alternated): the core before these two changes 6.08 / 6.31 fps, after
8.89 / 8.99 (+44%). The guest waits on syncpoints the GPU thread must
reach (latency stalls), so the GPU thread's time is on the frame's
critical path even at ~56% busy; `trivialshaders=1` was no faster, so
the M1's GPU is not the bound there.

**2026-12-01, TOTK areas on the M1 (browser, the owner's saves, warm).**
Game speed (virtual time) was 99-100% everywhere once shaders were
cached: Lookout Landing 6.4-7.3 fps, Gerudo 5.8, Goron City 7.7, Rito
7.2, Hebra 7.8, the cave 9-10. Runs that read 87-97% coincided with the
owner's own Chrome busy on the same machine. First visits stall for
seconds: flushes of up to 6.8 s, all inside `queue.writeBuffer` (Chrome's
GPU process busy compiling).

Hebra went white for minutes: its vertex programs with a BRX were
dispatch loops with a case per instruction word (~2,500 cases, 297 KB
of WGSL), 152 s for Apple's compiler; one case per bundle (2a520cd)
made it 14 s. Still open: in 2 of 5 later runs, ~4 min into the hebra2
save (Link gliding), frames took ~5 s each on the GPU for minutes
(white screen, game speed ~52%); runs with `gputime=1` and two plain
runs did not show it. Next: catch an episode with `gpurecord` and replay
it to find the pass.

2026-12-02: catching it with `gpurecord` first found a leak in the
recording itself (43c340b): every mark forgot the consumer's textures
without destroying them. Six marks took textures from ~800 MB to 3.9 GB,
and that run went white for minutes. With the fix, six marks keep
~500 MB and the same catch stays clean. The original episode (`x` run,
no recording, textures ~830 MB) is a different thing: single frames of
~5 s, spent either executing one record or in one flush, at 52% game
speed, with no GPU error in the log. It looks like one command running
for seconds on the GPU. Not reproduced since.

**2026-12-01 evening (M1).** Super Smash Bros. Ultimate's Donkey Kong and
Pikachu vertex programs read their storage buffer through register
copies the tracer refused, so their vertices ran on the CPU (GPU thread
89% busy, 27.5 fps); traced (58c7859): 31.3 fps, 28%. Draw constants
end with the bound textures (stream v18): TOTK cave draw data -41%.
Compute programs without a barrier are structured (4aa925f): SSBU's
per-frame dispatches ~45% cheaper on the M1's GPU. A nested dispatch
switch miscompiled on macOS 13's Metal (kept flat, wgsl.c).

Where the main guest thread goes now (all four of SSBU, SMO, MK8, ACNH
are bound by it on the M1): SMO's leaves its regions by returns 49%,
indirect branches 39%, calls 13% (VOLAND_JIT_ENTRIES), the shapes
JIT.md's tried-and-reverted ideas covered. SSBU's settled fight still
runs ~11% interpreted: warm blocks below the hot threshold, not failed
compiles; a threshold of 2048 was no better.

Memory, MK8 race on the M1: ~5 GB in all - the renderer's linear memory
~1.8 GB, ~1.0 GB of small regions (JIT code and V8; not duplicated per
guest core: one core 975 MB, three 1029 MB), Chrome's allocator ~0.9 GB
over both processes, GPU resources ~1.0 GB.

**2026-12-02 (M1): the first visit.** Tears of the Kingdom at Rito Village
with a fresh browser profile and salted shaders (`?shadersalt`), measured
in 20 s windows from the title's Continue:
- The arrival ran at 17-26% game speed for ~40 s: one 17 s frame waiting
  for 121 new pipelines, then a 14 s one. That is a freeze, not slow
  motion.
- After the arrival it ran at full speed (95-100%) but 4-5 fps for over
  2 minutes, against 12-16 fps warm.
- In that phase the guest cores were only 53-62% busy. Frames still
  waited 0.6-3.7 s for pipelines. JIT installs cost ~3% of a core.
- `VOLAND_JIT_THRESHOLD=2048` was worse there (1.7-4.5 fps).

Apple's compiler on the M1 builds about two pipelines at once.
`pipeline-bench --parallel` over 150 of them: 48 s one at a time,
23-30 s at 3, 6, 8 or 12. So `AHEAD_IN_FLIGHT` is not a lever; the
first-visit levers stay prediction and prewarm. Animal Crossing's
island: 20-22 fps at full speed once warm (JIT.md).

Where that compile time goes (2026-12-04, M1, the 400 newest pipelines
of the Rito profile, salted, one at a time): 65.7 s, 164 ms each on
average. No family dominates: the slowest 10 take 14%, the slowest 100
55%. Variants of one shader pair (other blend, depth or target state)
cost almost nothing: 56 of them took 0.33 s in all, so the cost is the
344 distinct pixel/vertex pairs. Pipelines with no colour target are
57 of the 400 and 5.7 s (8.7%). Dropping their fragment stage would
need to know, per draw, that nothing discards (KIL, the alpha test in
the draw data) or writes depth: at most ~5%, not done.

Also tried on the M1 that day, none adopted:
- Link-time optimization of the web core (`-flto`). Tears of the
  Kingdom at Rito ran 9.60 against 9.35 fps over 8 measures, ahead in 3
  of 4 pairs. Super Mario Odyssey's New Donk City ran 28.2 (one hitch)
  and 33.9 against 34.6 and 34.7. LTO also drops Emscripten's FS from
  the glue.
- Per-core JIT hit counters instead of shared ones. TOTK Rito ran 9.39
  against 9.40 fps.
- An async background build of the pipelines left over when a cold
  prewarm stops. The first frame waited 224 s.
- WFE ending the guest thread's run, so a spin-wait would give its core
  to the thread it waits on. TOTK has WFE loops (33 compiled regions hold
  one, in what looks like the SDK's lock code). At Rito, three pairs ran
  10.52/10.70, 11.11/10.50, 9.09/8.94 fps against 10.66/11.43,
  10.62/10.20, 10.54/10.95.
- Waking idle cores after an SVC only when it made a thread runnable or
  changed where one may run (every SVC exit broadcasts now; ~2% of each
  core in futex wakes in Mario Kart). TOTK at Rito: 10.63 against 10.59
  fps over three pairs, with one 96.5% speed window on the new side.

**2026-12-02 evening (M1): TOTK's GPU thread.** At Gerudo Town, with the
GPU allowed five frames behind (4e9f08b), the GPU thread became the
busiest thread (~75%). Changes since then:
- About a tenth of it was the assembler's per-triangle path. Strips and
  flat triangle lists now go in bulk (6cc3497), including across
  primitive restarts (a4c91f9): 154 M primitives went one at a time in a
  run before, 5.8 M after.
- Indexed strips are now drawn as strips straight from the index pool
  (af21dc4, stream v19).
- Rito ran 10.3-10.6 fps by the end of the day, against 8.5-9.4 that
  morning.

What the GPU thread spends its time on now: `run_draw` itself ~12%,
`vmm_read_block` ~11% (texture loads and hashes, vertex-pool pages, index
batches), `vpool_window` ~4%. Gerudo is not a good A/B spot: identical
runs land at ~4-5 or ~7.5-9 fps for no reason found yet (weather is
fixed in the save; no competing load). Rito is steadier.

**2026-12-05 (M1): storage buffers held per submission.** Counted in the
native cave bench (599k draws): the draws' storage-buffer copies into
the pool (`gpu_copy_globals`) moved 3.49 GB, ~59 KB each, and 99.6% of
them re-read a buffer already read in the same submission. They are now
held like constant buffers: each buffer's pool chunk is reused within a
submission until a GPU-side write touches it. Natively the GPU thread
did not change (3.45 us a draw both ways: on the M1 those copies stay
in cache). In the browser cave (3 alternating pairs, the owner's load
on): GPU thread busy 45/45/46% against 48/47/46%, fps 10.22/10.48/10.41
against 10.14/10.46/10.20 - the cave is bound by the guest. The vertex
pool's page checks looked like the next such cost: 633k page reads (2.6
GB copied and hashed) in the same window found 3.6k changed pages. Upper
bound measured, no gain: a throwaway build that re-checked each page
only every eighth submission (stale vertices allowed) ran Rito at
10.95/11.29/11.20 fps, GPU thread 65/66/65% busy, against 10.71/11.64/
10.91 and 65/68/65% (3 alternating pairs, the owner's load on). Not
worth building.

**2026-12-04 (M1): fast travel kills the WebGPU device.** The owner
warped (map, shrine, Travel) and the picture turned to colour garbage on
Link, then black for good, while the game ran on at full speed. It
reproduces every time but one in ~11 on the M1 (macOS 13); a 0xC0FFEE
buffer copy before and after shows the device silently stops running any
submission - no error, no device-lost event, so the page cannot tell.
A recording through the warp replays the death in a fresh browser on the
M1 (`replay-gpu-stream.mjs` LIVE_CHECK/FLUSH_EVERY/LIVE_FROM pin it to one
record): a G-buffer draw of the warp-out dissolve, pixel shader 9032,
which samples six textures and writes a 60 KiB storage window. Removing
the write, or stubbing its sample of texture 0 (BC3 sRGB 128x64, 8
levels) avoids it; removing the depth test, the derivatives, the LOD,
the discard or the other samples does not, and ~1,400 other draws a frame
write storage from pixel shaders without harm. The same recording
replays on the mini (M4, macOS 26) without the device dying: an Apple
driver or Metal compiler fault on the M1's older macOS, set off by this
shader. Not fixed yet. Options: the owner updating the M1's macOS (a
newer driver likely has the fix), and a workaround in the generated WGSL
once the exact trigger is known.

A watchdog that rebuilt the device was tried live and dropped:
- The fault does not strike every draw of the shader, so "shaders first
  drawn just before" missed it.
- "Pixel shaders that wrote storage just before" named 180 of them, since
  TOTK writes storage from ~1,400 draws a frame. Skipping those drew a
  white screen.
- Worse, a test page left submitting to the faulted GPU for ~10 minutes
  hung the M1's WindowServer inside the AGX driver, twice, and logged the
  owner out.

What remains is detection only (workers/device-watchdog.ts): after each
present a 0xC0FFEE copy checks the device. When the copy comes back empty,
or has not come back in 30 s, nothing more is sent to it and the player
sees "the graphics driver stopped drawing - reload the page" (the guest
pauses). Do not reproduce this fault on the owner's M1 again without
asking.

The kernel saw it first: the system log has `IOGPUFamily ...
GPURestartSignaled` and `Deny submissions/ignore app[Google Chrome fo]` from
18:08, eleven minutes before WindowServer died (at 18:18 the kernel also
cut off iTerm2). Test runs now go through the GPU sentinel
(CONTRIBUTING.md "The GPU sentinel"): on the first such message every test
browser is killed and no new one starts on that Mac until the trip is
cleared by hand.


## 5. Tears of the Kingdom's fused-weapon icons (2026-12-04/05, fixed)

The inventory draws each fused weapon into a 144x144 G-buffer, then
lights it. Two bugs stacked:

1. **Black squares (fixed 2026-12-05, ab20c5b).** The icon passes bind a
   160x144 depth buffer (96x72 at half size) with 144x144 colour targets.
   The core refused any depth buffer of another size, so the light
   volumes, which test EQUAL against a classification depth (0.5 + k/510),
   lit the whole square and wrote alpha over the background. Now the core
   binds a depth buffer at least as large as the targets, and the executor
   tests against a proxy of the targets' size (gpu-executor.ts, "Depth
   proxies").
2. **Unlit weapons (fixed 2026-12-05).** The depth-only mask draw (vertex
   program 48b2130) reads one 16-byte record per tile from a 32,640-byte
   buffer at cb0[0x110] (60 x 34 tiles of 32x32 at 1920x1080) and culls
   the tile (position -10000) unless x > cb3[8] or y/z/w > cb3[9..11]
   (0, 10, 10, 10). The records were all zero, so every tile was culled
   and no light volume passed. Their writers are the icon G-buffer pixel
   programs themselves: 14 of them draw colour into the 144x144 targets
   *and* STG the tile's record. gpu_plan_pixel_globals gave window mode
   (writable mirrors) only to stores-only draws, so a colour draw's stores
   were dropped. Colour draws now store too when their targets are at most
   GPU_COLOUR_STORES_MAX_SIDE (256) a side and gpu_stores_fit; the mask
   draw then reads the mirror (gpu_mirror_resident). Link's inventory
   preview, black before, renders as well. Gameplay also takes the path
   in two places (a 256x144 pass with the icons' scheme, and an 80x44
   one; buffers of 58,848 and 8,192 bytes): Rito on the mini, 3 rounds,
   13.66/13.67/13.81 fps against 14.12/13.82/14.02, guest frames 66-71
   ms either way (two earlier 10.5 fps runs with it did not repeat).

Not enabled: the scene-sized colour+store programs (about 30, at 320x180 /
640x360 / 1024x576 / 1280x720). Turning window mode on for all of them
faulted the M1's GPU once (GPURestart; the sentinel stopped the browser
in 2 s), and nothing is known to be wrong without their stores. If one
turns out to matter, try it on the mini, one program at a time.

How the writer was found (all ruled out first): stores-only draws, GPU
atomics, CPU-side gpu_write, transform feedback (register 0x1D1 never
set), compute dispatches (the buffer is never GPU-owned), stale CPU depth,
and the skipped vertex-store draw (vs 40edc30, rasterizer off). Then a
probe listing every storing pixel program on 144/160/80/96-wide targets.

## 6. Tears of the Kingdom's Ultrahand finds no target (2026-12-08, open)

Ultrahand opens (wheel, green screen tint, "A Grab" guide), but pressing A
on a freshly Autobuilt fan device makes Link raise his hand and fizzle
(a green ring around him): the game's search found nothing. No candidate
is ever highlighted. Fuse, shield, bow, throw, glide and spin work.

Ruled out, each with a full run reaching the device:
- the JIT: single-block regions, `JIT_LOCAL_REGS=0`, `JIT_NO_TLB=1`, and
  every A64 class through the interpreter in turn (`VOLAND_JIT_HELPER`,
  docs/JIT.md). An interpreter-only run seemed to show the highlight, but
  its green device was rain lighting: compare shots at the same game time
  and weather.
- occlusion queries: TOTK issues ZPASS64 reports in begin/end pairs;
  reporting every query hidden (`VOLAND_ZPASS_STEP=0`) changes nothing,
  nor does the default "all visible".
- stale render targets: `VOLAND_READBACK_ALL=0x400000` writes every GPU
  target up to 4 MiB (colour and Z32F) back to guest memory each frame
  (~130 a frame, 6 fps); still no target. Targets over 4 MiB were not
  covered (the readback buffer's size).
- dropped pixel-shader stores, stores-only draws' GPU mirrors, compute on
  the CPU (`?gpucompute=0`), serial cores, report counter payloads.

Also seen in Ultrahand mode only: a flat red rectangle near the reticle
(an additive red light quad, replay shader 11271). It looks like a light
volume, not a selection mask.

Later the same day:
- A dropped weapon (inventory, Drop) fails the same way: no object at all
  can be grabbed. Recall's search does find it (its fall path is drawn)
  but A does not rewind it, and neither ability tints its target.
- Not the JIT, now tested properly: the same aimed scene after
  `VOLAND_INTERPRET_AFTER_MS` switched to the interpreter looks the same
  (no tint, same red box).
- Guides describe grabbable objects tinted orange in Ultrahand mode,
  green under the crosshair. The red box is an orange (1, 0.05, 0)
  deferred point light, drawn as one triangle limited by a scissor
  rectangle, with an attenuation near 1 inside it. It is probably that
  highlight, drawn in the wrong place and not falling off with distance.
  Its shader lights every material except G-buffer IDs 88 and 72.
- `VOLAND_FIND_REPEAT_CB=14` found constant buffers holding Link's own
  position six times (different w): at kak (1769.9, 271.7, 1051.9), and
  in the Lookout Landing recording (-254.1, 125.6, -141.0). These may
  be the light's parameters, by design.

- Replay trace (`TRACE_SHAPES`) of the recording: the light draws have
  no stencil test and a full-screen scissor. Twenty depth-only quads
  (compare always) first write a separate depth target, and the light
  depth-tests against it, so the box is the area those quads marked, not
  a dropped stencil mask. Fuse shows the same box, in blue.
- The interpreter matches the M1's own execution (a64_diff_test, four
  new seeds, 20,000 cases a template).
- Ruled out later (experiments, not committed; each a mini session, same
  fizzle, same picture as main):
  - The depth probe (vertex program 794a630, pixel 794cc30, CPU vertices)
    samples a 1280x720 depth32f target the GPU drew, so it reads a stale
    guest copy. Reading every GPU target under a CPU-sampled draw texture
    back first (depth32f included) changed nothing.
  - That probe's pixel stores are dropped (a 640x360 colour draw): rerun
    on the CPU as a stores-only pass, nothing (and 6 fps).
  - About twenty scene-sized material programs store to one 58,848-byte
    buffer (likely the per-tile light-class records), all dropped. With
    GPU_COLOUR_STORES_MAX_SIDE raised to 2048 they stored on the GPU: no
    change, no GPU fault on the mini, 14.8 fps.
  - No service command fails during the attempt; the "A Grab" prompt and
    the device's green patches show on main too (they are not a
    highlight).
  - A dropped Zonai Fan fizzles the same way.

**The red box, likely cause (2026-12-08 night, replay of the recording).**
How the light is masked, from the replay's shaders and records:

- The light draws (11271/11274) test depth EQUAL against target 11267,
  so each lights only the pixels with its own flag value.
  - 11267 is written per pixel by shader 11270 from the G-buffer's first
    target (9443): channel 0 x 255, masked by 0xCC (cb3 word 7), stored
    as depth 0.5 + flags/255 x 0.5.
  - The six light draws sit at z 0.500, 0.508, 0.516, 0.524, 0.625,
    0.641 and 0.649, i.e. flag values 0, 4, 8, 12, 64, 72 and 76.
  - The red light is flag 0's: the unflagged pixels.
- 11270 runs once per screen tile (vertex program 11269, one instance a
  tile). Each tile loads a 16-byte record from a global buffer and
  collapses unless the record overlaps the light's bounds (cb3 words
  20-23). Those per-tile light-class records are the 58,848-byte buffer
  the G-buffer pass's pixel programs store to. For scene-sized colour
  draws those stores are dropped (GPU_COLOUR_STORES_MAX_SIDE), so the
  tiles test stale records and the light fills a hard-edged rectangle.
- Not yet confirmed in the game. Two experiments stored the scene-sized
  draws' records on the GPU: every colour draw
  (VOLAND_COLOUR_STORES_MAX_SIDE=2048), and only draws whose buffers are
  58,848 bytes (jobs tmp colourstores-bytes.patch). Neither showed a box
  in the Fan scene, but a control run of the same script without them
  showed none either. The box appears only in some camera positions. Weapon
  icons drew fine with both (an early shot looked black only because the
  icons draw one by one after the menu opens). No GPU fault on the mini.

- Then a scene where main shows the box every time: totk-ll.tar (Lookout
  Landing interior, night), continue, select Ultrahand; the box sits
  left of the crosshair (two control shots). With the 58,848-byte variant
  every record writer stored through GPU mirrors (VOLAND_LOG_PS_STORES
  confirmed about 30 programs), and the box was still there. So the dropped
  stores alone do not explain it.
- Inside the light (PATCH_SHADER on the red light's pixel program,
  traced on its rg11b10 target): the box pixels are 15 units from the
  light (light 5.75 from the camera). The radius (cb13 word 52) is 3.
  But the attenuation is `1 - sat(dist * mix(1/radius, 1/300, f))`
  with f = r10 * sat(cb9[20]*2.989 + cb9[21]*cb1[1] + cb9[22]*cb1[2]).
  Both parts are 1, so the light reaches 300 units and fills every tile
  the tile pass gives it. The tile list (a few tiles near the light's
  screen position) is what bounds the box.
- On the way: 32 of that program's 40 texture instructions read (0, 0,
  0, 1). Draws whose vertex stage runs on the CPU bound only the
  textures of the one pixel gpu_prepare shades. Now every non-bindless
  instruction's constant-buffer handle is bound as well (raster3d.c,
  gpu_prepare). The box stayed the same with that fix (the f inputs are
  constants and r10).
- Open: whether f = 1 is right (an ability-mode setting in cb9 and cb1)
  and the tile list is wrong, or f should be 0. Ties to the Ultrahand
  targeting: the light looks like the game's highlight of the object it
  thinks is targeted.
- r10 traced (PATCH_TAG on the fixed build's recording, the light is
  program 10811 there): r10 = sat(cb1[0] - (1 - B)^3) with cb1[0] = 1.2
  and B the blue channel of a 640x360 rgba8 buffer (10529, sampled at
  the pixel). B is 1.0 on every pixel of the screen. The tiled
  half-resolution pass 10541 writes it (10537 writes the same target,
  0 there). Its other channels look like ambient occlusion (R) and depth
  (A). In 10541, c4.z = sat(r6 * (1 - r5) + r4), with r6 and r4 offset
  by cb9 words 185 and 184, and inputs from shadow-map samples (its t8).
  So B looks like a shadow or visibility term, and 1 ("unshadowed") is
  not obviously wrong. Stopped here: without a hardware reference the
  rest is guesswork. To tell which assignment writes a value:
  PATCH_TAG (replay tool) puts "dbg_tag = N.0;" before each occurrence
  of a text.

**Which abilities fail (2026-12-08 evening, Lookout Landing interior,
main).** Ascend works: under the ceiling it found the roof and Link rose
through it. The pickup prompt finds a dropped Stone Axe ("A Take").
Fuse onto a world object fails like Ultrahand: with the axe a metre
from Link, Fuse active shows no "Fuse" prompt and A fuses nothing (the
blue box moves about instead). So what fails is choosing a world object
as an ability's target (Ultrahand, Fuse, Recall's rewind), not ray
queries in general. The earlier "Fuse works" was fusing from the
inventory and onto arrows.

`VOLAND_READBACK_ALL` now also logs (`--log-match readback`) each kind of
target it cannot cover. In this scene: three large ones (1920x1080
RGBA8 sRGB and RGB10A2, 1280x720 RGBA16_UNORM, over the 4 MiB readback
buffer) and three small 16-bit UNORM ones that are never written back
because the GPU keeps them as rgba16float (512x400 RG16, 192x192 and
96x96 R16). Depth targets were all covered. Storing the 16-bit UNORM
targets exactly (rgba32float, experiment patch in jobs tmp) did not
help: same fizzle, Fuse still finds nothing (mini out/fzu1-*.png).
Writing those back would need a format conversion in the readback, not
tried.

A copy's read-back (DMA, raster3d_gpu_read_back) now logs each kind of
target it has to leave stale (`--log-match readback`). In the same scene
one copy of 0x3c0000 bytes reads the Z32F depth targets aliased at one
address (1280x720, 1024x576, 256x144, 64x64): Z32F is written back only
under `VOLAND_READBACK_ALL`, so in normal play that copy reads stale
depth. The READBACK_ALL run above covered it, and Ultrahand still
fizzled, so it is not the targeting failure (2026-12-08).

The last GPU-to-CPU gaps, closed the same night (experiment patch in
jobs tmp, unorm16-convert-big-readback.patch; mini out/u16w*, big1):
- 16-bit UNORM/SNORM targets kept exactly (rgba32float) and written back
  converted to the guest's 16-bit channels, for copies and READBACK_ALL:
  the 192x192/96x96 R16 and 512x400 RG16 targets were then covered.
- A 16 MiB read-back buffer, so copies out of the big colour targets read
  fresh pixels too: two partial copies (0xb4000 and 0x50000 bytes) out of
  the 1920x1080 sRGB / 1472x1180 RGBA8 target at 0x114ff0000, which the
  4 MiB buffer leaves stale in normal play.
Same fizzle and same red box with both. Every copy now read what the GPU
drew, and every target up to 4 MiB was read back each frame; only the
1920x1080 targets, the 1280x720 RGBA16 one and the 2048x2048 Z16 shadow
map were not, for direct CPU reads. The selection failure is not GPU data
the CPU reads stale.

Not a time budget either. Pacing (emulator.c pace()) adds the wall
clock's lead to virtual time between slices, so a search the game times
with the system tick could look far over budget and be dropped every
frame while one-shot queries (Ascend, the pickup prompt) work. With
`?pacing=0` (cycle time only, slow motion) and again with
`?pacing=0&cores=0` (one core, no clock taken from another core) Fuse and
Ultrahand fizzle the same (mini out/slo1-*, slo0-*; scripts out/fzs.sh,
out/fzs0.sh).

Public behaviour reference (yuzu progress report, May 2023): yuzu fixed a
bug that "affected the light projection made by the Ultrahand ability"
(pixelated glow, from missing barriers on attachment feedback loops).
So the red box is most likely that projection light drawn wrong, a
visual bug separate from the selection failure. The May and June 2023
reports list no fix for object selection, Fuse or Recall: TOTK's
targeting needed nothing special there, which points away from GPU
readback and toward the CPU or a service.


Not the 1280x720 RGBA16_UNORM target either (2026-12-10). It was the
one colour target the runs above never wrote back: too big for a 4 MiB
`VOLAND_READBACK_ALL`, and kept as rgba16float, which cannot hold 16-bit
values exactly - the shape an object-ID picking buffer would have. With
the exact rgba32float storage and conversion (jobs tmp
unorm16-1210.patch) and `VOLAND_READBACK_ALL=0x1000000`, every drawn
target was read back each frame ("159 small enough, 159 read", nothing
left uncovered), and Fuse and Ultrahand fizzled the same (mini
out/u16big-*). No GPU target the guest drew is now unexplored.

Not missing game files either (2026-12-10): a boot and Continue into
Lookout Landing with `VOLAND_LOG_LEVEL=debug` opened the program's
RomFS twice (the game reads it as raw storage, so its own file lookups
cannot fail in the service) and 42 save files, of which only the seven
slots' `caption.sav` (load-menu thumbnails) were not there.

Not motion input or the console mode either (2026-12-10). The six-axis
sensors (added 2026-12-06, before the failure was first seen) reported
as not connected (an experiment build): same fizzle. Docked
(`VOLAND_DOCKED=1`, the axe dropped from the menu): Fuse shows no
prompt and Ultrahand the same red box (mini out/nsx1-*, dck2-*; the
docked menu needs longer waits, out/fzd.sh).

Nothing from the game either (2026-12-10): the same Fuse and Ultrahand
attempt with `--log-match` on `[guest]` (svcOutputDebugString),
svcBreak and `[hle]` logged no line. The game reports no error; it
simply finds no target. Nor is the scissor flip the cause: none of the
games here draws with a lower-left window origin.

Next: find where the highlight light's position and scissor come from
(the guest writes cb14 at the CPU address the detector logs; watch it
with `VOLAND_WATCH_WORD`), and whether the scissor rectangle we apply
matches the registers (flip, viewport-relative).

Diagnostics (environment, `?env=` in the browser; ';' joins several):
- `VOLAND_ZPASS_STEP=N`: samples each ZPASS report adds (default 0x10000;
  0 = every query hidden). `VOLAND_LOG_ZPASS=N` logs the first N reports.
- `VOLAND_READBACK_ALL=BYTES`: once a frame, every GPU target of at most
  BYTES drawn since is read back into guest memory. Slow. Logs each kind once
  (size, format, tiled or in rows). `VOLAND_READBACK_ONLY=WxH:FORMAT` (hex
  format, 0 for any) narrows it to one kind, to find the one the CPU reads.
- `VOLAND_FIND_REPEAT_CB=SLOT`: logs (once per address, with its guest
  CPU address) each constant buffer in SLOT holding six vec4s that share
  one non-zero xyz.
- `VOLAND_INTERPRET_AFTER_MS=N` (docs/JIT.md): the interpreter only, N ms
  after the first run.

## 7. Limits that need a new layout or stream version (proposal, 2026-12-28, not started)

None of these has been seen in a game yet; each now warns when it is
reached (`log_limit`).

- **Read-back in pieces.** A READBACK record names a whole target, so its
  answer has to fit one buffer: 64 MiB. Two more words, the first row and
  the number of rows, would let a larger one come back in bands through the
  same buffer. That is a new stream version: the record grows from 32 to 40
  bytes, `readbackSurfaces` and `readbackLater` copy from an origin, and
  `surface_read_back` loops. Only targets over 4096x4096 at 4 bytes need it.
- **Programs over 4,096 words.** `Sm_Program` holds its instructions in
  place (`SM_MAX_WORDS`), and so do the per-word tables of `Wgsl_Desc` and
  the program cache. 8,192 words would double all of them: 96 KiB more for
  each of the 1,024 cached programs (`RASTER_PROGRAMS`), 96 MiB of the fixed
  memory (DESIGN.md §4), which has to be found first. The longest
  program seen has 2,752 words (Mario Kart 8 Deluxe). An alternative is one
  pool of instructions the programs share, which costs nothing for short
  ones but changes how the cache evicts.

## 8. Service gaps left for later (survey 2026-12-28, some done 2026-12-29)

Each is worked out from the code; no game we have is known to fail on one.
They warn once when a game gets there ("gap: ...", `log_gap`). Several audio
outputs, the size of a save and starting a program again are done.

- **Sockets while offline.** Creating a socket fails outside wireless play.
  On a console without a network it can still be created and bound; only
  sending and connecting fail (FreeBSD, whose code the console's is based on:
  ENETUNREACH without a route). Left because no game asked for one so far,
  and because it can do harm: a game may then wait in a receive or an accept
  that blocks. Nothing blocks here, so its thread would ask again without
  end, where now it is told no and gives up. Needed first: a service call
  that puts the thread to sleep until its timeout. A null or numeric host
  name in a lookup belongs here too.
- **File dates.** Every file has none, so a list of saves sorts wrongly.
  Which of the console's file systems answer is not known (Atmosphere's
  default is "not implemented"). Needs dates in the file store, in the
  browser's saved copy and in save states.
- **System font.** No Chinese, Japanese or Korean, and few signs beyond the
  buttons. A free font has to be chosen (size, license).
- **Data for the next start.** What a game leaves for its next start is
  dropped, and so is the size it gave its save. The start after
  `ExecuteProgram` or a restart would have to be given both by the host; a
  game that restarts itself until it sees them is stopped at the fourth time. GetCacheStorageMax is missing: no public source for
  its reply was at hand.
- **A cloned session of an audio renderer.** Closing the clone closes the
  renderer (`renderer_closed`, audren.c). Audio outputs count their sessions
  (`on_clone`); no game is known to clone either.
- **USB keyboard and mouse.** Never connected; Undertale, Katana ZERO and
  Balatro ask and play without.

## 9. Geometry stages (2026-12-29, design, not started)

A draw with a geometry stage is drawn without it. One game is known to have
one: Octopath Traveler, in the draws just before and after its first
picture. Read on 2026-12-29: 32 instances of a rectangle (topology 5, four
vertices), and a stage that puts out one triangle strip of three vertices,
each a copy of its input vertex, whose layer is a word the vertex program
wrote (a[0x90]). So it fills the 32 slices of a volume, one an instance.

**The case worth doing first** is that one: the stage passes each triangle
through and only chooses the layer. Engines use it to fill
the slices of a volume (colour grading, light) on hardware whose vertex
stage cannot name a layer. WebGPU has no geometry stage and needs none here:

- Recognised, from the decoded program alone: no branches; at most three
  vertices out, as a triangle strip, one run a primitive; vertex k's outputs
  are copies of input vertex k's; one input word goes to the layer
  (a[0x64]), the same for all three. Anything else keeps the warning.
- `draw_pass` already runs a vertex program that writes the layer for its
  first vertex and moves the draw's targets to that layer (`draw_layer`,
  `layer_targets`), an instance at a time. The recognised stage only says
  which of the vertex program's outputs is the layer.
- The pixel program reads what the geometry stage wrote. Where the copy
  changes an output's number, the varyings are looked up through a table of
  them (`varying_index`, `output_word`).
- No change to the stream or to the browser's side. Left out: a layer that
  differs between the triangles of one instance (said once, as now).

**Any other geometry stage** makes or drops vertices. It would run on the
CPU after the vertex program, as stream output does, or as a compute pass
into a vertex buffer. Needed: input attributes by vertex number (ALD's
second register), OUT's emit and cut, the vertices' storage by primitive
kind, runs per primitive, and a draw from the result.

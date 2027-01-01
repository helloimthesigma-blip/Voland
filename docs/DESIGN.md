# Voland — Design Document

A Nintendo Switch emulator targeting the web as a primary platform, with native apps on iOS, Android, macOS, tvOS, visionOS, Windows, and Linux.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
   - 1.5 [Non-Goals](#15-non-goals)
   - 1.6 [Legal Scope Boundaries](#16-legal-scope-boundaries)
2. [Repository Structure](#2-repository-structure)
3. [Core Principles](#3-core-principles)
4. [Memory Architecture](#4-memory-architecture)
5. [Guest Virtual Memory (Softmmu)](#5-guest-virtual-memory-softmmu)
6. [Threading Model](#6-threading-model)
7. [Guest Thread Scheduling](#7-guest-thread-scheduling)
8. [CPU Backend Interface](#8-cpu-backend-interface)
9. [No-Op Backend](#9-no-op-backend)
10. [Ballistic Integration Plan](#10-ballistic-integration-plan)
11. [JIT Compilation Pipeline](#11-jit-compilation-pipeline)
12. [HLE Service Layer](#12-hle-service-layer)
13. [GPU Architecture](#13-gpu-architecture)
14. [Audio Pipeline](#14-audio-pipeline)
15. [Storage Architecture](#15-storage-architecture)
16. [Web Platform Layer](#16-web-platform-layer)
17. [Native Platform Layers](#17-native-platform-layers)
18. [Input Handling](#18-input-handling)
19. [Mod System](#19-mod-system)
20. [Multiplayer & Companion Server](#20-multiplayer--companion-server)
21. [Amiibo](#21-amiibo)
22. [Companion App](#22-companion-app)
23. [Developer Tooling](#23-developer-tooling)
24. [Build System](#24-build-system)
25. [Development Phases](#25-development-phases)
26. [Contributing](#26-contributing)
27. [Reference Implementations](#27-reference-implementations)
28. [Risk Register](#28-risk-register)

---

## 1. Project Overview

A Nintendo Switch 1 (and eventually Switch 2) emulator targeting all major platforms from a single C core. The primary innovation is a WASM-first architecture enabling browser-based emulation with zero installation friction. Secondary targets are iOS, Android, desktop, and living room platforms.

### Design goals in priority order

1. **Correct**, games run as they do on hardware
2. **Portable**, one C core, all platforms
3. **Web-first**, browser is a first-class target, not an afterthought
4. **Fast**, playable frame rates on consumer hardware
5. **Open**, no proprietary dependencies in core

### What makes this different from existing emulators

- WASM as a primary JIT emission target, not a port
- WebGPU renderer built from the start, not retrofitted
- CPU backend is an abstract vtable, the recompiler (Ballistic) slots in when ready, interpreter used until then
- All platform layers are thin, the C core does the work, platforms provide surfaces
- Web version is not a second-class citizen, it is the primary distribution mechanism

### The three load-bearing architectural decisions

Everything else in this document is downstream of these. They are stated up front because earlier revisions of this document left them implicit and were internally consistent only because they hadn't made them.

1. **One linear memory.** Guest RAM is a region *inside* the core module's shared `WebAssembly.Memory`, not a separate `SharedArrayBuffer`. C code can only dereference its own linear memory; a standalone SAB is unreachable from the core. See §4.
2. **Softmmu from Phase 1.** The Switch has a 36–39-bit guest virtual address space with non-contiguous, runtime-remappable mappings. There is no 1:1 guest-VA→linear-memory identity, and WASM has no page aliasing to fake one. Every guest memory access — interpreter, JIT-emitted, and HLE — goes through page-table translation owned by `core/common/vmm`. See §5.
3. **Bounded execution with a guest scheduler.** The Switch has 3 application cores and games depend on preemption and cross-thread visibility. The CPU backend interface is `run(state, cycle_budget) → exit_reason`, driven by a green-threading scheduler in the kernel HLE layer. `run(entry_point)`-until-done does not exist. See §7.

### Recompiler dependency

The primary recompiler target is **Ballistic** (github.com/pound-emu/ballistic), a C rewrite of dynarmic currently in early development. The architecture is explicitly designed so that Ballistic is a replaceable component behind an abstract interface. The project is fully buildable and testable with:

- **No-op backend** (default), for building and testing everything except actual game execution
- **Interpreter backend**, slow but correct, unblocks homebrew and HLE testing
- **Ballistic backend**, primary target, wired in when instruction coverage is sufficient

dynarmic is no longer an interim target. Ballistic-x86 replaces it on desktop when coverage suffices; the interpreter covers the gap. This removes the only C++ dependency from core.

**Nothing in the project except playable performance depends on Ballistic being complete.**

---

## 1.5 Non-Goals

To keep the project focused, several things are explicitly NOT goals. Contributors proposing features that fall under these will be redirected here.

- **Faster than Ryujinx on desktop.** Mature native emulators are ahead on raw performance and compatibility on desktop and will stay ahead. Voland's contribution is *deployment surface* (browser + every native platform), not speed. The desktop builds exist to support development and reach users on platforms where browser deployment isn't appropriate, not to compete on benchmark numbers.

- **Day-one Switch 2 support.** Switch 2 is a future target, not a current one. Voland's architecture extends to Switch 2 (the softmmu and memory64 address space are already in place), but the project is not racing to be first.

- **Hosting games or distributing Nintendo IP.** Voland never includes, distributes, or operates infrastructure that touches Nintendo's copyrighted material. Users provide their own keys, their own decrypted game files, from hardware they own. See §1.6 for the legal scope this implies.

- **Wii U, GameCube, or other console emulation.** The architecture is Switch-specific.

- **Server-side emulation or cloud streaming.** Everything runs client-side. Voland operates no game-execution servers.

- **Nintendo online-service emulation (NPLN / Pia / NSO).** Emulating Nintendo's online multiplayer backend — `bsd:` sockets against Nintendo servers, NPLN/Pia session brokering, NSO auth, `friends:` presence — is out of scope: the server side is Nintendo's (gone the moment they pull it) and reimplementing it is the aggregation-server pattern §1.6 bans. Distant play of titles' **local-wireless modes** is instead served by relaying `ldn:` over WebRTC with a remote room code (§20, surface 3) — existing transport, no online-stack emulation, and no claim that NSO-gated online modes work. LAN-mode titles get plain-socket support (§20). Voland never connects to Nintendo's real servers.

- **Frame interpolation.** Removed as a goal entirely. The earlier design assumed motion vectors could be harvested from the Maxwell 3D engine; no such vectors exist. Doing this properly means optical-flow motion estimation — out of scope.

- **Replacing reference implementations.** Ryubing, dynarmic, yuzu (archived) are studied as references and reimplemented under Voland's architecture. We do not fork them.

- **Shipping or curating mod content.** Voland ships the mod-repository *mechanism* (§19) but zero repos, no featured list, no index server, no CORS proxy — Switch mods are saturated with Nintendo-derived assets, and hosting/curating them is the §1.6 distributor pattern. Host-side plugin code is categorically excluded (no sandbox for it).

- **Aggregated cache or community-shared compiled artifacts.** Per the Yuzu shader cache shutdown precedent (March 2024 settlement), no server distributing cache derived from Nintendo binaries — and per §1.6's data rule this holds **user-hosted too**: neither the companion server (§20) nor the cloud-sync backends (§15) will gain a cache-sharing function. Per-user caches stay local; manual export is the ceiling.

---

## 1.6 Legal Scope Boundaries

Voland's design avoids functionality that has been the subject of recent emulator-targeted legal action. These boundaries are non-negotiable scope decisions, not optimizations to revisit later.

### No decryption of Nintendo-encrypted content

Voland accepts only **pre-decrypted** game files. Users decrypt NSP/XCI files using separate tools (hactool, nxdumptool, or equivalent) before providing files to Voland. The Voland codebase does not contain NCA decryption logic, does not consume Nintendo's prod.keys for decryption, and does not implement Nintendo's key-derivation scheme.

**Why:** Section 1201 of the DMCA prohibits software that circumvents technological measures controlling access to copyrighted works, regardless of whether the user provides their own keys, regardless of the project being non-commercial, regardless of the user owning the games. This is the legal theory that:

- Killed Yuzu (March 2024 settlement)
- Killed Citra (same case, both Tropic Haze projects)
- Triggered Suyu's DMCA pause and pre-decrypted-ROM transition (April 2026)

Voland adopts the pre-decrypted-input posture from the start to avoid the same fate. The user-experience cost is real (users must learn a separate decryption tool); the alternative is being shut down.

### No distribution of derived caches

Per the Yuzu settlement's shutdown of shader cache distribution, Voland does not operate any server that aggregates compiled or transformed game-derived data. The "Increase performance for others" toggle (§15) operates locally with manual export only — Voland infrastructure never holds user cache data.

### User-hosted and third-party services: what data, not who hosts

The boundary above is about **data provenance, not infrastructure operator**. Voland ships save backup & sync to user-chosen backends (§15) — the user's own cloud storage (Google Drive, OneDrive) or a self-hostable companion server (§20). Both touch only user-owned data (save files, room codes, session metadata), which is why they are permitted. The inverse rule is absolute: **anything serving Nintendo-derived data is banned regardless of who hosts it** — a user-run bcat mirror or a friends' shader/PTC-cache distribution server is the Yuzu/Boxcat pattern with the operator swapped, and purpose-built server code for it does not enter this repository. Voland operates no server instance of any kind, ships no default companion URL, and collects no telemetry.

### No distribution of Nintendo IP in any form

No keys, no firmware, no game files, no derivatives in the Voland repository or any Voland-operated infrastructure. The emulator is generic ARM64 runtime infrastructure; the user supplies the data. This is the same legal posture as Wine (doesn't decrypt Windows binaries) and QEMU (doesn't decrypt ARM firmware).

### What this looks like to users

```mermaid
flowchart LR
    HW["User's own<br/>Switch hardware"]
    LP["Lockpick_RCM<br/>(separate tool)"]
    KEYS["prod.keys<br/>(user holds)"]

    DUMP["nxdumptool /<br/>hactool<br/>(separate tools)"]
    NSP["NSP / XCI<br/>(encrypted)"]
    NCA["Decrypted NCA<br/>(user holds)"]

    VOLAND["Voland<br/>(consumes only<br/>pre-decrypted NCA)"]

    HW --> LP
    LP --> KEYS
    KEYS -.->|"used by user<br/>with separate tools"| DUMP
    HW --> NSP
    NSP --> DUMP
    DUMP --> NCA
    NCA --> VOLAND

    style VOLAND fill:#e8f4ff,stroke:#0066cc
    style KEYS fill:#fff4e8,stroke:#cc6600
    style NCA fill:#fff4e8,stroke:#cc6600
```

Voland's role is the rightmost box. Everything to the left is the user's responsibility, performed with tools that are not part of Voland.

### What this means for code organization

The loader subsystem (`core/hle/loader/`) accepts already-decrypted NCA files and parses their internal structure (RomFS, ExeFS, npdm). It does **not** contain encryption-handling code. There is no `nca_decrypt.c`, no key-derivation functions, no AES handling for game content, and no NSP/XCI extraction logic that operates on encrypted input.

If a user attempts to load an encrypted NSP or XCI file, Voland reports an error directing them to decrypt using separate tools first.

---

## 2. Repository Structure

```
voland/
  CMakeLists.txt
  global.json
  .gitmodules

  docs/
    DESIGN.md                # this file
    DUMP.md                  # separate-tools guide (keys + decryption happen there, never in Voland)
    SAVE_FORMAT.md
    TRACE_FORMAT.md
    WASM_BACKEND.md
    GPU_COMMAND_STREAM.md    # versioned CPU→GPU worker command format

  core/                      # C11, platform-agnostic
    cpu/
      cpu.h                  # abstract CPU backend interface (§8)
      cpu.c                  # backend wiring
      dispatch.{h,c}         # JIT block dispatcher loop (§11)
      backends/
        noop/                # default, always builds
        interpreter/         # ARM64 interpreter
        ballistic/           # Ballistic integration (x86 + wasm)
    hle/
      hle.h
      hle.c                  # syscall dispatch table
      kernel/
        page_allocator.{h,c} # guest PHYSICAL page allocator over guest RAM (§4):
                             # hands vmm_map its guest_pa; bump-only until the
                             # memory HLE needs release
        address_space.{h,c}  # Horizon region carve-up (code/alias/heap/stack/
                             # tls_io) - the single source GetInfo answers from
        process.{h,c}        # §12 bootstrap steps 2-4: map NSOs via vmm, stack,
                             # TLS, main-thread entry ABI
        tls.{h,c}            # per-process TLS page allocator: 0x200-byte blocks
                             # (IPC command buffer first), pages mapped via vmm
        memory.{h,c}         # heap/MapMemory SVCs (thin layer over vmm)
        scheduler.{h,c}      # guest thread scheduler (§7)
        thread.{h,c}         # guest thread objects: CPU_State + TLS block,
                             # tpidrro_el0 armed once at creation
        sync.{h,c}           # kernel sync objects (events, mutexes, arbiters)
        handle_table.{h,c}   # per-process handles: (linear_id << 15) | index,
                             # generation-checked; main thread is 0x8000
        ipc.{h,c}            # HIPC/CMIF/TIPC parse+encode, sessions, domains,
                             # service-object dispatch
        svc_ipc.{h,c}        # ConnectToNamedPort, SendSyncRequest, CloseHandle
      services/
        sm/ fsp/ audio/ hid/ nfc/ network/ nvdrv/ vi/ time/ applet/
        account/ friends/ ssl/
      loader/
        ## PRE-DECRYPTED input only. See §1.6. No NCA decryption code.
        byte_source.{h,c}      # read-callback + slice abstraction every parser
                               # consumes: game files are browser `File`s read
                               # via blob.slice() (§15), never a core-owned buffer
        nca_parse.{h,c}  romfs.{h,c}  exefs.{h,c}  npdm.{h,c}
        nso.{h,c}              # NSO executables (LZ4 segments) — uses third_party/lz4
        nro.{h,c}              # homebrew format (Phase 2 goal)
        title_fixes.{h,c}      # built-in fixes for races in a title's own code (§12)
    gpu/
      gpu.h  gpu.c
      command_stream.{h,c}   # versioned command records for the GPU ring (§13)
      completion.{h,c}       # GPU→CPU completion ring: syncpoints/fences (§13)
      engines/
        engine_2d.c  engine_3d.c  engine_compute.c
      memory/
        gmmu.{h,c}           # GPU memory management unit
      shader/
        decompiler.{h,c}     # Maxwell SASS/NVN microcode → IR
        backends/
          wgsl.c                 # primary: web drainer + Dawn/wgpu-native (§13)
          spirv.c                # tier-2 native Vulkan only
      texture/
        decode.{h,c}  transcode.c   # ASTC → BC7/ETC2 via compute shader
      video/
        nvdec_bitstream.{h,c}  # slice+param structs → feedable bitstream (all platforms)
        vic.{h,c}              # video image compositor HLE
        backends/              # native only: videotoolbox / mediacodec / ffmpeg
                               # (web: WebCodecs in gpu.worker.ts, no C vtable)
    audio/
      audio.h  audio.c
      dsp/dsp.{h,c}
      backends/  wasapi/ coreaudio/ pipewire/
      ## No webaudio backend directory: on web, the AudioWorkletProcessor
      ## reads the ring directly (§14); the C side only writes the ring.
    third_party/
      lz4/                   # upstream lz4.{c,h} + LICENSE (BSD-2), pinned to
                             # a release tag, built with allocation entry
                             # points compiled out (§12, §26)
      opus/                  # libopus 1.5.2 (BSD-3) for hwopus (§14): only the
                             # decoder files it links, fixed point; unmodified
      opus_config/           # custom_support.h: libopus's heap allocators
                             # compiled to NULL (decoders live in Voland storage)
    common/
      arena.{h,c}            # arena allocator, no malloc in hot paths
      ring_buffer.{h,c}      # SPSC ring buffer (audio ring, GPU command ring)
      log.{h,c}              # structured logging to trace buffer
      assert.h
      vmm.{h,c}              # guest virtual memory manager / softmmu (§5)
      layout.{h,c}           # linear memory layout: region reservation + exports (§4)

  platform/web/
    vite.config.ts  tsconfig.json  index.html  manifest.json
    bindings/
      core.ts                # typed WASM exports
      layout.ts              # linear-memory region offsets (mirrors common/layout.h)
      protocol.ts            # worker message protocol types
    workers/
      cpu.worker.ts          # instantiates core module, runs scheduler loop
      gpu.worker.ts          # loads renderer.wasm (C, webgpu.h via emdawnwebgpu,
                             # §13); TS = loader + present glue + WebCodecs
      compiler.worker.ts     # WebAssembly.compile(); DEDICATED, not shared —
                             # Module structured-clone is restricted to the
                             # same agent cluster, and SharedWorkers get their
                             # own cluster (§11)
    worklets/
      audio-output.worklet.ts  # AudioWorkletProcessor, reads audio ring directly
    shared-workers/
      save-sync.shared-worker.ts       # serialised OPFS save writes
                                       # (async OPFS API only: createSyncAccessHandle
                                       # is unavailable in SharedWorkers)
      compatibility.shared-worker.ts   # game compatibility DB
    sw.ts                    # service worker
    src/
      main.ts  router.ts  store/  components/  styles/
      sync/                  # SaveSyncBackend + google-drive / onedrive /
                             # companion implementations (§15)

  platform/{ios,macos,tvos,visionos}/  # SwiftUI + Metal
  platform/{android,android-tv}/       # Jetpack Compose + Vulkan
  platform/{windows,linux}/            # voland-cli (no Qt; §17) + Qt GUI
                                       # renderer: Dawn/wgpu-native (§13)

  companion/                 # self-hostable Node.js server (§20): signalling,
                             # save-sync backend, TURN pairing. User-hosted only;
                             # Voland operates no instance. User-owned data only.

  recompiler/                # Ballistic git submodule

  tests/
    cpu/ hle/ gpu/ games/
```

Changes from v2: `audio.worker.ts` deleted (§14). `vmm` promoted from "Switch 2, planned" to a Phase 1 subsystem (§5). `layout.{h,c}`, `dispatch.{h,c}`, `scheduler.{h,c}`, `command_stream.{h,c}` added. The Xbox platform directory is removed from the committed tree (§17).

---

## 3. Core Principles

### The core/platform boundary: defer mechanism, never policy

**The guest must never be able to tell which platform it's running on.** Everything that determines guest-observable behavior — timing, memory semantics, scheduling, HLE results, what gets rendered — lives in core. Everything that merely *realizes* an effect the core already decided — present these pixels, decode these bits, emit these samples, persist these bytes — defers to the platform. Core decides; platforms actuate.

Every deferral carries a **conformance contract** that normalizes platform variance at the boundary: the video decoder must land NV12 block-linear in guest memory whatever the platform codec did internally (§13); every audio drainer obeys the same never-wait/silence-on-underrun rules as the worklet (§14). The contract is what makes a deferral guest-invisible.

Known leaks, pre-rejected: **SIMD semantics** — NEON maps to platform SIMD only where bit-exact; denormal/NaN differences leak into game physics as per-platform divergence, so core owns vector semantics and platform SIMD is a proven-exact optimization, never a behavior deferral. **Timing** — platform clocks and callback cadences vary; guest time is virtual (§7), wall-clock coupled only at the pacing layer. **Platform auto-backup** (iCloud/Android app-data backup) — opaque conflict semantics can corrupt saves behind the emulator; the §15 explicit backends are the only sync, and native builds exclude save directories from OS auto-backup.

The rule is falsifiable: per-platform golden-image and interpreter-vs-JIT differential runs (voland-cli, §17) surface any leaked deferral as cross-platform divergence in CI.

Corollary cost, paid knowingly: core targets the **intersection** of platforms — written against the most constrained one (web), native follows for uniformity. See §5 for the largest bill (native fastmem) and its escape hatch.

### Language

- **Core:** C11 strictly. No C++ in core, period. (The dynarmic wrapper exception is gone with dynarmic.)
- **Web platform:** TypeScript strict mode throughout. No `any`. No implicit returns.
- **Native platforms:** Swift (Apple), Kotlin (Android), C++ (Qt desktop, UI layer only).
- **No exceptions in C code.** Explicit error returns everywhere.
- **No dynamic allocation in hot paths.** Arena allocators.

### Naming conventions (DAMP, Descriptive and Meaningful Phrases)

```c
// Good, intent is clear without comments
void hle_dispatch_ipc_request(HLE_Context* context,
                              uint64_t     target_session_handle,
                              IPC_Message* message);

// Bad, abbreviated to the point of obscurity
void hle_dipc(HLE_Ctx* c, uint64_t h, IPC_Msg* m);
```

### No magic numbers

```c
// Bad
if (error_code == 0xF001) { ... }

// Good
#define HLE_ERROR_SERVICE_NOT_FOUND 0xF001
if (error_code == HLE_ERROR_SERVICE_NOT_FOUND) { ... }
```

### Immutability in TypeScript

Never mutate state passed into a function. Always return new state:

```typescript
// Bad
function addGameToLibrary(library: Game[], game: Game): Game[] {
  library.push(game);
  return library;
}

// Good
function addGameToLibrary(library: Game[], game: Game): Game[] {
  return [...library, game];
}
```

### Error handling

```c
// C, explicit result type, no exceptions
typedef enum Result {
  RESULT_OK               = 0,
  RESULT_OUT_OF_MEMORY    = 1,
  RESULT_INVALID_ARGUMENT = 2,
  RESULT_NOT_FOUND        = 3,
  RESULT_IO_ERROR         = 4,
} Result;

typedef struct {
  Result      code;
  const char* message; // static string, never heap allocated
} Error;

#define OK         ((Error){ .code = RESULT_OK, .message = NULL })
#define ERR(c, m)  ((Error){ .code = (c), .message = (m) })
```

```typescript
// TypeScript, Result type, no thrown exceptions in business logic
type Success<T> = { readonly success: true;  readonly value: T };
type Failure    = { readonly success: false; readonly error: string };
type Result<T>  = Success<T> | Failure;
```

---

## 4. Memory Architecture

**There is exactly one memory: the core module's shared, memory64 `WebAssembly.Memory`.** Guest RAM, the register files, the page tables, the framebuffer slots, the audio ring, the GPU command ring, the input region, and the trace buffer are all regions inside it. On native platforms the equivalent is a single large anonymous mapping owned by `core/common/layout.c`.

This is forced, not chosen. Emscripten-compiled C can only dereference addresses inside its own linear memory. A separate `SharedArrayBuffer` handed in from JS is unreachable from the core — there is no operation that turns an external ArrayBuffer into a `void*`. The v2 design allocated guest RAM as a standalone 4GB SAB; that design could never have run.

### Consequences

- **memory64 is mandatory for Switch 1**, not a Switch 2 nicety. Guest RAM (4GB physical, ~3.2GB application-usable) plus Emscripten's own data/stack/heap plus JIT emission buffers, shader IR, and arenas exceeds 4GB of linear memory.
- **memory64 is cross-browser** (shipped as part of WebAssembly 3.0; available in all engines since early 2025), so this is not a portability bet — but it has a real cost: engines lose some 32-bit bounds-check elision, overhead engine-dependent, roughly 5–15% on memory-heavy code. Mitigation: hot host-side structures (register files, JIT state, page tables) live in the low 4GB of the address space where engines retain fast paths. Named escape hatch if measured overhead ever exceeds tolerance: **multi-memory** — keep the core wasm32 (guard-page bounds checks), put guest RAM in a second 4GB wasm32 memory addressed only by JIT-emitted code. It fails today because Clang/Emscripten give C no way to touch a second memory, which would gut the softmmu's one-implementation property; revisit only if toolchain support materializes. Cheap to write down, expensive to rediscover. Listed in the risk register (§28).
- **Browsers cap memory64 at roughly 16GB per memory.** Irrelevant for Switch 1's 5.25GB; a hard constraint for Switch 2 plans (12–16GB guest RAM + host overhead does not fit under a 16GB cap — the sparse-commit VMM has to earn its keep there, not just declare a big address space).
- **Memory size is fixed at boot: `initial === maximum`, growth disabled.** Views over a growable shared memory detach on grow; every worker holds long-lived typed-array views. Fixing the size removes an entire class of view-invalidation bugs. The Switch's memory needs are known at boot; nothing legitimate requires growth.

### Layout

```
WebAssembly.Memory (shared, address: i64, initial == maximum ≈ 5.25 GB)

  0x0000_0000  Emscripten static data, stack, malloc heap
               (hot host structs below 4GB — see memory64 note)
               ├─ per-guest-thread register files
               ├─ page tables (L1 + on-demand L2s, §5)
               ├─ JIT emission buffers
               ├─ framebuffer slots ×2 + publish counter (§6)
               ├─ audio ring (§14)
               ├─ GPU command ring (§13)
               ├─ input region (§18)
               ├─ trace buffer (§23)
               ├─ video region: decode requests + decoded NV12 frames (§13)
               └─ network region: wireless-play messages, a ring each way (§20)
  GUEST_RAM_BASE                       ┐
               guest physical RAM, 4GB │ arena-carved at boot,
  GUEST_RAM_BASE + 4GB                 ┘ page-aligned
```

### Ownership and exports

`core/common/layout.c` reserves every region in one pass at `emulator_create()` and exports the offsets:

```c
// core/common/layout.h
typedef struct {
  uint64_t guest_ram_base;        // linear-memory offset of guest physical RAM
  uint64_t guest_ram_size;        // 4GB (Switch 1)
  uint64_t page_table_l1_base;    // §5
  uint64_t framebuffer_slot_base; // §6: 2 slots + publish counter
  uint64_t audio_ring_base;       // §14
  uint64_t gpu_ring_base;         // §13
  uint64_t gpu_completion_ring_base; // §13: GPU→CPU syncpoint completions
  uint64_t input_region_base;     // §18
  uint64_t trace_buffer_base;     // §23
  uint64_t breakpoint_region_base;// §23
  uint64_t video_region_base;     // §13: NVDEC requests out, decoded frames back
  uint64_t network_region_base;   // §20: wireless-play messages, a ring each way (appended last)
} Memory_Layout;

const Memory_Layout* layout_get(void);
```

JS-side consumers never allocate shared buffers; they receive the `WebAssembly.Memory` object plus `layout_get()` offsets and construct views:

```typescript
// platform/web/bindings/layout.ts
function guestRamView(memory: WebAssembly.Memory, layout: MemoryLayout): Uint8Array {
  return new Uint8Array(memory.buffer, Number(layout.guestRamBase), Number(layout.guestRamSize));
}
```

Views are constructed once at worker init and are valid forever (no growth).

### What "guest RAM" means here

`GUEST_RAM_BASE + n` is guest *physical* address `n`. Guest code never sees physical addresses — every guest access is a *virtual* address translated by the softmmu (§5). JIT-emitted code therefore never emits `load(guest_address + GUEST_RAM_BASE)` directly; it emits the translation sequence, whose output is a linear-memory offset with the base already folded into the page-table entry.

### Small shared buffers

`frameSync`-style tiny standalone SABs from v2 are gone. Every cross-worker shared region lives in linear memory, because the C core writes to all of them and maintaining duplicate C-side and JS-side write paths for the same data is how the two drift.

---

## 5. Guest Virtual Memory (Softmmu)

The Switch exposes a 36-bit (1.1.0) to 39-bit (2.0.0+) guest virtual address space. Mappings are non-contiguous, permissioned, and remapped at runtime (`MapMemory`, `UnmapMemory`, mirrors, guard pages, stack/heap/alias regions). Native emulators build a host-`mmap` fastmem region with page aliasing; WASM has no aliasing primitive, so Voland uses a **softmmu**: page-table translation on every guest memory access.

This is the single largest performance and correctness decision in the project, which is why it is a numbered top-level section and a Phase 1 deliverable, not a footnote.

### Page tables

Two-level table for a 39-bit VA with 4KB pages (27-bit VPN):

```
L1: 8192 entries (VPN bits 26..14), each an 8-byte linear-memory offset
    of an L2 table, or 0 if absent
L2: 16384 entries (VPN bits 13..0), each an 8-byte PTE
    L2 table = 128KB, allocated on demand from an arena
    one L2 spans 64MB of guest VA

PTE layout (page-aligned host offsets leave the low 12 bits free):
  bits 63..12  linear-memory offset of the backing page
  bit  2       execute permission
  bit  1       write permission
  bit  0       read permission
  PTE == 0     unmapped
```

### Translation fast path

```
vpn      = gva >> 12
l1_index = vpn >> 14
l2_index = vpn & 0x3FFF
l2_base  = load64(PAGE_TABLE_L1_BASE + l1_index * 8)   ; 0 → fault
pte      = load64(l2_base + l2_index * 8)              ; perm bit clear → fault
host     = (pte & ~0xFFF) | (gva & 0xFFF)
```

Two dependent loads plus masking. The JIT emits this sequence (or a call to a per-module local helper function — never a JS import) for every guest load/store; the fault path exits the block with `CPU_EXIT_FAULT` and the faulting GVA, handled by the dispatcher in C. Tier 1 does the full two-load walk every access. A software TLB (small direct-mapped cache of recent translations, checked before the walk) is a measured Phase 5+ optimization, not a Tier 1 requirement.

**Flat tables (deviation, 2026-12-25).** Beside the page tables, `vmm.c` keeps the same facts for the first 32 GB of guest addresses in two flat tables (`vmm_flat_table()`: one for reading, one for writing), 4 bytes a page: the page's linear-memory page number less its guest page number, or 0 where it is not mapped so (or, on a native host, where that does not fit in 4 bytes: nothing reads the tables there). Compiled code translates with one load and no guess to mispredict:

```
delta = load32_s(FLAT + (gva >> 12) * 4)               ; 0 → the slow path
host  = gva + (delta << 12)
```

Every change to a page-table entry goes through one function, which writes both; a loaded save state rebuilds them. They take 64 MB of the fixed heap, for which it grew by 32 MB (§24). Addresses above 32 GB still walk the page tables, so the tables bound speed, not what works. For them to cover what games use, the 39-bit address space is laid out differently from before (§12, bootstrap deviations). `docs/JIT.md` has the measurements.

A second later optimization: because Voland controls physical layout, the main heap can usually be mapped contiguously, letting the JIT skip translation for accesses statically provable to land in it. Noted here so nobody designs it in early — it is an optimization on top of a correct softmmu, not a substitute for one.

The intersection-targeting cost (§3), named: **native builds forgo host-`mmap` fastmem** — the page-aliasing scheme that gives mature native emulators near-free guest access — so that one memory model and one JIT lowering run everywhere. A native fastmem backend for vmm is the escape hatch: guest-invisible by definition if correct (it implements the same mapping), but it bifurcates Ballistic's memory-access lowering into two modes, so it is gated exactly like Tier 2 Vulkan and per-core workers — on profiling showing the softmmu is the native bottleneck, and not before Phase 8.

### One MMU, three consumers

```c
// core/common/vmm.h
typedef struct VMM_Context VMM_Context;

typedef enum {
  VMM_PERM_NONE = 0, VMM_PERM_R = 1, VMM_PERM_W = 2, VMM_PERM_X = 4,
} VMM_Permission;

VMM_Context* vmm_create(void);   // tables carved from layout regions
void         vmm_destroy(VMM_Context* ctx);

// Mapping (called by kernel memory SVCs)
Error vmm_map(VMM_Context* ctx, uint64_t gva, uint64_t guest_pa,
              uint64_t size, uint32_t perms);
Error vmm_unmap(VMM_Context* ctx, uint64_t gva, uint64_t size);
Error vmm_reprotect(VMM_Context* ctx, uint64_t gva, uint64_t size, uint32_t perms);
Error vmm_query(VMM_Context* ctx, uint64_t gva, /* out */ VMM_Region_Info* info);

// Access (interpreter + HLE; JIT emits the equivalent inline)
Error vmm_read8 (VMM_Context* ctx, uint64_t gva, uint8_t*  out);
Error vmm_read16(VMM_Context* ctx, uint64_t gva, uint16_t* out);
Error vmm_read32(VMM_Context* ctx, uint64_t gva, uint32_t* out);
Error vmm_read64(VMM_Context* ctx, uint64_t gva, uint64_t* out);
Error vmm_write8 (VMM_Context* ctx, uint64_t gva, uint8_t  value);
// ... write16/32/64, read/write block variants for HLE buffer copies

// Translation (for HLE code that needs a host pointer to a guest buffer;
// result valid only within the mapped extent it was checked against).
//
// BORROW SEMANTICS: the returned pointer is a handler-scoped borrow — valid
// only until the current HLE handler returns, NEVER stored in service state.
// Green threading guarantees no guest thread (and thus no MapMemory/UnmapMemory)
// runs while a handler executes; a stored pointer outlives that guarantee and
// becomes a remap race — and the Phase 8 per-core-worker experiment voids the
// guarantee entirely. Long-lived references hold GVAs and re-translate at use;
// bulk data uses vmm_read/write_block copies.
// Debug builds enforce this: the HLE dispatcher (and any loader doing a
// section-copy pass) brackets its work in vmm_borrow_scope_begin/end; every
// borrow is recorded; guest_to_host outside a scope asserts; any
// vmm_map/unmap/reprotect overlapping a live borrow asserts; and scope end
// (handler exit) RELEASES every borrow made inside it — there is no explicit
// release call, so nothing can "remain" to assert on. Release builds compile
// the scope calls to no-ops. (The GPU command ring is exempt by design: its
// records carry guest PHYSICAL ranges, and stale-physical reads after guest
// remapping are real-hardware DMA semantics that games already fence against.)
Error vmm_guest_to_host(VMM_Context* ctx, uint64_t gva, uint64_t size,
                        uint32_t required_perms, /* out */ void** host_ptr);
void  vmm_borrow_scope_begin(VMM_Context* ctx);
void  vmm_borrow_scope_end(VMM_Context* ctx);
```

`vmm_guest_to_host` additionally requires the backing pages to be host-contiguous across the whole extent — a single pointer cannot span scattered physical pages — and returns `RESULT_NOT_CONTIGUOUS` otherwise, so callers can fall back to `vmm_read_block`/`vmm_write_block` programmatically. Translation faults from the checked API return `RESULT_MEMORY_FAULT`, with the detailed `VMM_Fault` (kind, required perms, faulting GVA) retained in `vmm_last_fault()` for HLE to map onto a Horizon result. A PTE with a nonzero host offset and zero permission bits is a mapped-but-inaccessible page (guard/reserved), distinct from unmapped (`PTE == 0`); `vmm_query` reports it as mapped with `VMM_PERM_NONE`. L2 tables come from a vmm-owned 32MB arena (`VMM_L2_TABLE_CAPACITY` = 256 tables = 16GB of mappable VA) and are recycled through a freelist when their last page is unmapped; exhaustion is `RESULT_OUT_OF_MEMORY` with no partial mutation — every `vmm_map/unmap/reprotect` validates its whole range before touching a table.

The interpreter calls `vmm_read*/write*`. HLE services call `vmm_*` directly — **HLE never routes memory access through the CPU backend**; the backend's job is instruction execution, not address translation. The JIT emits the inline fast path against the same tables.

The `Error`-returning functions above are the *checked* calling convention, correct for HLE and lethal for the interpreter — a call, a struct return, and a branch per guest access on the hottest loop in the web build. `vmm.h` therefore also exposes `static inline` walk/read/write helpers operating directly on the tables (fault reported via a `VMM_Fault*` out-param); `vmm.c`'s checked functions are thin wrappers over them. One implementation, two calling conventions. The interpreter uses the inline path, and additionally keeps a 1-entry TLB per access direction (last translated page) in its loop — two fields, and it covers the dominant same-page sequential case. The review rule is unchanged: raw guest-RAM pointer arithmetic outside `vmm.{h,c}` is still rejected; the inline helpers *are* vmm.

All guest addresses crossing any interface in this codebase are **virtual** unless a parameter is explicitly named `guest_pa`.

### Self-modifying code

`vmm_reprotect` and explicit `invalidate_cache` calls (§8) interact: the kernel write-protects pages containing translated code; a write fault on such a page invalidates the affected translations and restores write permission. Standard emulator SMC handling; the mechanism lives in `dispatch.c` (§11).

---

## 6. Threading Model

### Host thread layout

```mermaid
flowchart TB
    subgraph Main["Main Thread"]
        UI["Solid.js UI rendering"]
        GP["Gamepad polling → input region<br/>(seqlock write each rAF)"]
        HID["WebHID / WebNFC /<br/>WebBluetooth (main only)"]
        NAV["Navigation API routing"]
        ORCH["Worker orchestration"]
    end

    subgraph CPU["CPU Worker (Dedicated)"]
        CORE["Core WASM module instance<br/>(owns the linear memory)"]
        SCHED["Guest thread scheduler (§7)"]
        BACK["Active CPU backend"]
        HLED["HLE syscall dispatch"]
        NVD["nvdrv: pushbuffer decode →<br/>GPU command ring"]
    end

    subgraph GPU["GPU Worker (Dedicated)"]
        OFF["OffscreenCanvas (transferred)"]
        DRAIN["Drains GPU command ring"]
        WGPU["WebGPU device + encoding"]
        SHC["Shader decompilation +<br/>pipeline cache (§13)"]
    end

    COMPW["Compiler Worker (Dedicated)<br/>WebAssembly.compile + byte cache<br/>(same agent cluster as CPU Worker:<br/>Module transfer works, §11)"]

    AWP["AudioWorkletProcessor<br/>(audio thread; reads audio<br/>ring directly, §14)"]

    subgraph SHARED["Shared Workers (one per origin)"]
        SAVE["Save Sync (OPFS writes,<br/>async API only)"]
        DB["Compatibility DB"]
    end

    SW["Service Worker<br/>(app shell, WASM cache,<br/>COOP/COEP injection)"]

    Main -->|postMessage: lifecycle only| CPU
    Main -->|postMessage: lifecycle only| GPU
    Main <-->|MessagePort| SHARED
    CPU <-->|MessagePort| SHARED

    Main -.->|"linear memory:<br/>input region"| CPU
    CPU -.->|"linear memory:<br/>framebuffer slots,<br/>GPU command ring"| GPU
    CPU -.->|"linear memory:<br/>audio ring"| AWP
```

Dashed lines are shared linear memory + Atomics. Solid lines are postMessage, reserved for lifecycle events (init, pause, shutdown, resize, device connect/disconnect) — never per-frame data. There is **no Audio Worker**; the worklet processor reads the ring itself (§14).

### Shared regions (all inside linear memory, §4)

| Region | Producers | Consumers | Sync |
|---|---|---|---|
| Guest RAM | CPU Worker | CPU Worker, GPU Worker (via GPU ring references) | per-structure |
| Framebuffer slots ×2 + publish counter | CPU Worker | GPU Worker | seq counter, Atomics.notify / waitAsync |
| GPU command ring | CPU Worker (nvdrv) | GPU Worker | SPSC ring indices |
| GPU completion ring | GPU Worker | CPU Worker (syncpoint signal) | SPSC ring indices |
| Audio ring | CPU Worker (DSP) | AudioWorkletProcessor | SPSC ring indices, no waiting |
| Input region | Main thread | CPU Worker | seqlock |
| Trace buffer | all workers | UI thread, Chrome extension | atomic write index |
| Breakpoint region | debugger | CPU Worker | atomic flag bits |

### Frame handoff: double-buffered, pipelined

The v2 design serialized CPU and GPU: CPU emulated a frame, waited for the GPU to present it, then started the next — a two-stage pipeline deliberately stalled to one stage. Replaced with a two-slot publish scheme:

```
FRAMEBUFFER_SLOT_BASE:
  +0    publish counter (u32, atomic): count of frames published by CPU
  +4    consume counter (u32, atomic): count of frames consumed by GPU
  +8    slot metadata ×2 (width, height, format, guest source info)
  +N    framebuffer slot 0
  +M    framebuffer slot 1
```

- CPU finishes frame N → writes into slot `N % 2` → atomic-increments publish counter → `Atomics.notify` → **immediately begins frame N+1**.
- CPU blocks only on backpressure: before writing slot `(N+1) % 2`, if `publish - consume >= 2` it waits (blocking `Atomics.wait` **with a 100ms timeout** so pause/shutdown messages are never starved indefinitely).
- GPU waits for `publish > consume` using **`Atomics.waitAsync`** — a worker parked in blocking `Atomics.wait` cannot service `postMessage` (resize, shutdown, WebGPU device-lost). Presents the newest published slot, increments consume, notifies.

If the GPU falls behind, the newest-slot rule means it presents the latest frame and skips stale ones, which is the correct behavior for an emulator (latency beats completeness).

This blit-style handoff is the Phase 3 rendering path. From Phase 4 the GPU command ring (§13) carries real rendering; the framebuffer slots remain for the final present of software-composited surfaces.

---

## 7. Guest Thread Scheduling

The Switch runs games on 3 application cores. Games depend on this: threads spin on flags written by other threads, set core affinities, and assume preemption. A CPU backend that runs until the guest stops would hang on the first cross-thread spinlock. This section defines how Voland multiplexes guest threads; §8 defines the backend interface it drives.

### Model: green threads in one CPU worker

**Decision: all guest threads are green-threaded inside the single CPU Worker for Phases 2–7.** One worker per guest core (true parallelism over shared memory) is a Phase 8+ experiment, gated on profiling showing single-worker throughput is the bottleneck.

Rationale:

- Correctness first. Green threading makes the entire HLE layer single-threaded: no locks in any service, no memory-ordering bugs in kernel objects.
- Exclusive monitors (LDAXR/STLXR) become trivially correct: a per-thread monitor flag cleared on every context switch. Nothing truly runs concurrently, so no host atomics are needed for guest atomics.
  **Starvation guard** — budget expiry landing between LDAXR and STLXR clears the monitor, fails the store, and restarts the sequence; repeated unlucky preemption is a livelock. Three layers: (1) block/region formation **never splits an exclusive pair** — canonical sequences are short and straight-line, and budget checks fire only at block entry, so the JIT cannot preempt inside the window by construction; (2) the interpreter yields only at monitor-clear safe points, with a small instruction cap so a guest that takes a monitor and never stores can't hold the scheduler; (3) scheduler backstop: a per-thread consecutive-STLXR-failure counter grants an uninterrupted grace window after N failures, converting pathological interleavings into bounded delay.
- Per-core workers are an **architecture fork, priced here so the Phase 8 gate is honest.** Invariants that currently hold by single-thread construction and are demolished: JIT emits real `atomic.rmw`/`cmpxchg` for guest exclusives; every kernel object, the handle table, and scheduler queues need locking; §3's arenas are single-threaded; virtual time becomes a contended counter; the GPU command ring's SPSC breaks (multi-producer nvdrv decode); the §5 borrow guarantee is voided; the hid writer's sampling-number protocol goes from decorative to load-bearing; §11's block cache and funcref table are per-worker (wasm tables cannot cross threads → per-worker instantiation of shared modules); and — hardest — **vmm page tables vs concurrent inline JIT walks**: a walker races unmap into torn PTEs, and the two-load fast path cannot afford a lock, so mutation needs a quiesce protocol or RCU-style epochs.
  **The named intermediate, designed before the full fork is ever attempted:** execution workers + one kernel worker. Guest CPU execution parallelizes; SVCs marshal to the kernel worker; **HLE stays single-threaded** (the largest demolition item avoided). Page-table mutation quiesces at the yield points that already exist — budget checks at block entry are safe points: unmap requests all execution workers exit at the next block boundary, applies, resumes. Cost: real atomics, the quiesce protocol, SVC round-trip latency. Evidence gate unchanged: profiling must show single-worker guest-CPU throughput is the bottleneck.

### Bounded execution

The scheduler owns the loop. The backend runs one guest thread for a bounded budget and reports why it stopped:

```c
typedef enum CPU_ExitReason {
  CPU_EXIT_CYCLES_ELAPSED, // budget consumed; thread is preempted
  CPU_EXIT_SVC,            // svc_handler ran; thread may now be blocked
  CPU_EXIT_HALT,           // guest executed a halting condition
  CPU_EXIT_BREAKPOINT,
  CPU_EXIT_FAULT,          // MMU fault or undefined instruction
} CPU_ExitReason;
```

Every backend must be able to stop at translation-block boundaries when the budget expires. For the JIT this is a per-block cycle-counter decrement and check at block entry; this is where Ballistic's planned `OPCODE_YIELD` maps. `run(entry_point)`-until-done does not exist in the interface.

### Scheduler

```c
// core/hle/kernel/scheduler.h
typedef struct Guest_Thread {
  CPU_State*  cpu_state;        // one register file per guest thread
  uint64_t    tls_gva;          // 0x200-byte TLS block; tpidrro_el0 set on switch (§12)
  uint32_t    priority;         // 0 (highest) .. 63, Switch convention
  uint32_t    preferred_core;   // affinity hint; no real parallelism
  Thread_Run_State run_state;   // RUNNABLE, WAITING, SLEEPING, DEAD
  uint64_t    wake_at_ns;       // for SleepThread / timeouts
  Wait_Object* waiting_on;      // kernel sync object, if WAITING
  // intrusive run-queue links, arena-allocated
} Guest_Thread;

void scheduler_tick(Scheduler* sched);  // the CPU worker's main loop body
```

`scheduler_tick`: pick the highest-priority runnable thread (round-robin within a priority band, honoring affinity as a tie-break), call `backend->run(thread->cpu_state, budget)`, then dispatch on the exit reason:

- `CYCLES_ELAPSED` → re-enqueue; advance virtual time.
- `SVC` → the SVC handler already ran inside `run()`. Blocking SVCs (`WaitSynchronization`, `SleepThread`, `ArbitrateLock`) marked the thread WAITING/SLEEPING and registered it on a wait object or timer; the scheduler simply doesn't re-enqueue it. Non-blocking SVCs → re-enqueue.
- `FAULT` → SMC invalidation path (§5) if it's a write to protected code, else guest crash handling.

Threads become RUNNABLE again when another thread signals the wait object or the virtual timer fires.

### Virtual time

A virtual cycle counter advances by the consumed budget on every `run()` return. It backs `CNTVCT_EL0` and the `time:` services. Games that spin waiting on another thread's writes make progress because budget expiry preempts the spinner and virtual time advances past their timeout checks. Wall-clock coupling (so games run at real-time speed) is applied at the frame-pacing level, not inside the scheduler.

The `time:` steady clock is the console's own, in Unix seconds: the host's time at boot plus the virtual time since. It stands still while a game is paused or lies in a save state, so after a resume and after a loaded state the web worker moves it on to the host's time (`emulator_catch_up_clock`), never back, as a console's clock runs on through sleep. The clock shared memory carries this base twice: in the steady record at 0x00, which older SDKs read, and in the continuous adjustment record at 0xD0 (its d and e words, in nanoseconds), the only one newer SDKs read. The system clocks' context offset is only what the title itself set, so a pause never looks like a changed clock.

### CPU_State is per guest thread

A `CPU_State` is a register file plus a pointer to the shared `VMM_Context` — cheap. The backend's translation cache is shared across all `CPU_State`s of the same process (same address space, same code).

---

## 8. CPU Backend Interface

This interface is the most important abstraction in the project. Every backend implements it exactly. Nothing outside the backend code knows or cares which backend is active.

```mermaid
flowchart TB
    SCHED["Guest thread scheduler (§7)"]

    subgraph BACKENDS["CPU_Backend (vtable)"]
        NOOP["CPU_BACKEND_NOOP<br/>(default, always builds)"]
        INT["CPU_BACKEND_INTERPRETER<br/>(slow but correct)"]
        BAL["CPU_BACKEND_BALLISTIC<br/>(primary target;<br/>x86 + wasm emitters)"]
    end

    subgraph CB["Callbacks (set by emulator)"]
        SVC["CPU_SVC_Handler → HLE dispatch"]
        UND["CPU_Undefined_Handler"]
        BP["CPU_Breakpoint_Handler"]
    end

    VMM["VMM_Context (§5)<br/>shared across states"]

    SCHED -->|"run(state, budget)"| BACKENDS
    BACKENDS -->|on SVC| SVC
    BACKENDS --> VMM
```

### Header

```c
// core/cpu/cpu.h
#pragma once
#include <stdint.h>
#include <stdbool.h>
#include "common/vmm.h"

typedef struct CPU_State   CPU_State;
typedef struct CPU_Backend CPU_Backend;

// Common architectural state, embedded by every backend. Layout is fixed:
// the JIT's linear-memory register file (Ballistic §10) already pins it.
typedef struct CPU_Register_File {
  uint64_t x[31];   // X0–X30; index 31 does not exist (see get_reg note)
  uint64_t sp;
  uint64_t pc;
  uint32_t pstate;  // NZCV
} CPU_Register_File;

typedef enum CPU_ExitReason {
  CPU_EXIT_CYCLES_ELAPSED,
  CPU_EXIT_SVC,
  CPU_EXIT_HALT,
  CPU_EXIT_BREAKPOINT,
  CPU_EXIT_FAULT,
} CPU_ExitReason;

// Callbacks set by the emulator, called by the backend
typedef void (*CPU_SVC_Handler)(CPU_State* state, uint32_t swi, void* userdata);
typedef void (*CPU_Undefined_Handler)(CPU_State* state, uint32_t instruction, void* userdata);
typedef void (*CPU_Breakpoint_Handler)(CPU_State* state, uint64_t address, void* userdata);

typedef struct CPU_Backend {
  // Lifecycle. One CPU_State per guest thread; vmm is shared.
  CPU_State* (*create)(VMM_Context* vmm, void* userdata);
  void (*destroy)(CPU_State* state);

  // Execution. Runs the thread whose register file is `state` for at most
  // `cycle_budget` cycles. Must be able to stop at translation-block
  // boundaries when the budget expires. Never runs to completion.
  CPU_ExitReason (*run)(CPU_State* state, uint64_t cycle_budget);
  CPU_ExitReason (*step)(CPU_State* state);

  // Exit details, valid after run()/step() returns
  uint64_t (*get_fault_address)(CPU_State* state);   // CPU_EXIT_FAULT
  uint64_t (*get_cycles_consumed)(CPU_State* state); // for virtual time

  // General purpose registers X0–X30 (index 0–30).
  // Index 31 is INVALID at this interface. ARM64 encoding field 31 means
  // XZR or SP depending on instruction context; that disambiguation is
  // internal to each backend's decode. SP has dedicated accessors below.
  // Backends must debug-assert index <= 30.
  uint64_t (*get_reg)(CPU_State* state, uint8_t reg_index);
  void     (*set_reg)(CPU_State* state, uint8_t reg_index, uint64_t value);

  uint64_t (*get_pc)(CPU_State* state);
  void     (*set_pc)(CPU_State* state, uint64_t value);
  uint64_t (*get_sp)(CPU_State* state);
  void     (*set_sp)(CPU_State* state, uint64_t value);
  uint32_t (*get_pstate)(CPU_State* state);   // NZCV
  void     (*set_pstate)(CPU_State* state, uint32_t value);

  // Fast path for HLE. Every SVC reads/writes 6–10 registers; paying an
  // indirect call per register on the hottest HLE path is waste. Backends
  // embed this struct as their architectural state and return a pointer
  // that is stable for the state's lifetime. HLE reads regs->x[8] directly.
  // The accessors above remain for the debugger and tests.
  CPU_Register_File* (*get_register_file)(CPU_State* state);

  uint64_t (*get_sys_reg)(CPU_State* state, uint32_t encoded_reg);
  void     (*set_sys_reg)(CPU_State* state, uint32_t encoded_reg, uint64_t value);

  // Code cache management. Called by the SMC path (§5) and module loaders.
  // Shared across all CPU_States of the same process.
  void (*invalidate_cache)(CPU_State* state, uint64_t guest_va, uint64_t size_bytes);
  void (*clear_cache)(CPU_State* state);

  void (*set_svc_handler)(CPU_State* state, CPU_SVC_Handler handler);
  void (*set_undefined_handler)(CPU_State* state, CPU_Undefined_Handler handler);
  void (*set_breakpoint_handler)(CPU_State* state, CPU_Breakpoint_Handler handler);

  const char* name;          // "noop", "interpreter", "ballistic"
  const char* version;
  bool        supports_jit;
} CPU_Backend;

extern const CPU_Backend CPU_BACKEND_NOOP;
extern const CPU_Backend CPU_BACKEND_INTERPRETER;
extern const CPU_Backend CPU_BACKEND_BALLISTIC; // only if -DCPU_BACKEND=ballistic

const CPU_Backend* cpu_get_active_backend(void);
```

Changes from v2: `create` takes `VMM_Context*` instead of `(guest_ram, ram_size)` — backends never see raw guest RAM, they see the MMU. `run` is bounded and returns an exit reason. `run_until` deleted (the debugger uses breakpoints + `step`). `halt`/`is_halted` deleted (halting is an exit reason; run state lives in the scheduler). Register index 31 is documented invalid. `supports_wasm` deleted (an emitter detail, not an interface property).

### Register index reference

```c
// X0-X7: args/returns   X29: FP   X30: LR
// (X8 is NOT the syscall number on Horizon — the SVC immediate is. §12.)
#define CPU_REG_X0   0
#define CPU_REG_X29  29
#define CPU_REG_X30  30
// There is no CPU_REG_XZR / CPU_REG_SP constant at this interface.
// SP: get_sp/set_sp. XZR: not architectural state; nothing to access.
```

---


### AArch32 titles (v3.75)

A title whose NPDM lacks the 64-bit-instruction flag (Mario Kart 8 Deluxe) runs on `CPU_BACKEND_A32` (`core/cpu/backends/a32/`). It is an interpreter for the A32 instruction set, VFP and Advanced SIMD (with the ARMv8 AES/SHA and VFP additions), behind the same interface. Its state embeds the A64 interpreter's:

- r0-r14 are x0-x14 and r15 is pc;
- CPSR.NZCV is pstate;
- D0-D31 are the halves of V0-V15;
- FPSCR is split into FPCR/FPSR.

Memory goes through the vmm, and floating point uses the shared softfloat. The emulator recreates its main CPU_State on the A32 backend at load, and goes back to its own backend at unload. Thumb is not implemented (no title seen uses it at EL0). The A32 JIT (`CPU_BACKEND_A32_JIT`, docs/JIT.md "AArch32") compiles the same code. Both backends run on several host cores (`supports_multicore`): with `cpu_multicore()` set, STREX/STLEX is a host compare-and-swap against what LDREX read, exclusives must be aligned, and DMB/DSB (and their CP15 forms) and LDA/STL/LDAEX are host fences, as for A64 (docs/PARALLEL.md). The JIT leaves exclusives to the interpreter in that mode.

- **SVCs** (`hle/kernel/svc32.{h,c}`): a 32-bit process passes 64-bit arguments as register pairs and rearranges calls that would spill past r3. Around each call, the arguments are rebuilt in the AArch64 registers, the registers that were overwritten are restored (r4-r11 are callee-saved), and 64-bit results are split into pairs, so the handlers are unchanged.
- **Address space:** as Horizon carves it for 32-bit processes. The code region is [2 MB, 1 GB): the modules, then the stack region in the rest of it, then the TLS pages. Alias and heap are above 1 GB. A 32-bit SDK places thread stacks by probing random addresses below 1 GB with QueryMemory.
- **Verification:** `tools/a32-oracle.py` runs random instruction streams on `tests/a32_runner` and on Unicorn, which is used only as a black-box reference, and compares every register, the flags, FPSCR and memory. Result: 0 mismatches over the integer, VFP, NEON, load/store, crypto and v8 VFP generators. Single-instruction mode groups any failure by encoding. Encodings that Unicorn's newer "max" CPU accepts but ARMv8.0 lacks (v8.1 RDM, FP16) stay UNDEFINED, and the oracle can filter them out.

## 9. No-Op Backend

The no-op backend is the default. It builds on all platforms with zero dependencies. It maintains register state so HLE services can read and write registers, and it honors the exit-reason contract so the scheduler can be developed against it. It does not execute any ARM instructions.

**Every subsystem except actual game execution can be built and tested with the no-op backend** — the frontend, storage, worker architecture, Service Worker, scheduler, and HLE scaffolding. This decouples Voland's development from Ballistic's development entirely.

```c
// core/cpu/backends/noop/noop.c (abridged; accessor boilerplate as in v2)

typedef struct {
  uint64_t general_regs[31];
  uint64_t pc, sp;
  uint32_t pstate;
  uint64_t fault_address;
  uint64_t cycles_consumed;
  VMM_Context* vmm;
  void* userdata;
  CPU_SVC_Handler svc_handler;
  CPU_Undefined_Handler undefined_handler;
  CPU_Breakpoint_Handler breakpoint_handler;
} NoopState;

static CPU_ExitReason noop_run(CPU_State* state, uint64_t cycle_budget) {
  NoopState* s = (NoopState*)state;
  // Pretend the budget was consumed so virtual time advances and the
  // scheduler loop is exercised end-to-end.
  s->cycles_consumed = cycle_budget;
  return CPU_EXIT_CYCLES_ELAPSED;
}

static uint64_t noop_get_reg(CPU_State* state, uint8_t index) {
  assert(index <= 30);
  return ((NoopState*)state)->general_regs[index];
}
// ... remaining accessors identical in shape to v2, minus halt/run_until
```

Tests can drive HLE by setting registers and invoking the SVC handler directly — the same path a real backend takes on an SVC exit.

---

## 10. Ballistic Integration Plan

### What Ballistic is

Ballistic ([github.com/pound-emu/ballistic](https://github.com/pound-emu/ballistic)) is a C rewrite of the dynarmic ARM recompiler — a **separate upstream project**, consumed as a submodule, never modified in-tree. Working barebones x86 backend exists in `src/backend/x86/`. **The WASM backend is paused upstream: the maintainer has asked downstream consumers to hold off while the IR API stabilizes.** Voland writes no code against Ballistic's IR — no vendored headers, no homegrown WASM emitter, no fork — until upstream declares it stable. The x86 backend is not paused and remains the desktop JIT path.

### Backend matrix

```mermaid
flowchart LR
    NOOP["noop<br/>(default, always builds)"]
    INT["interpreter<br/>(unblocks homebrew)"]
    BX86["ballistic-x86<br/>(desktop JIT)"]
    BWASM["ballistic-wasm<br/>(browser JIT,<br/>primary target)"]

    NOOP -->|"Phase 2"| INT
    INT -->|"Phase 5, desktop"| BX86
    INT -->|"Phase 5, web"| BWASM

    style BWASM fill:#e8f4ff,stroke:#0066cc
```

Backend selection inside Ballistic is compile-time (`-DBALLISTIC_BACKEND=wasm|x86`), per its D-cache rules — no function-pointer dispatch in the translation loop.

### Contract items Voland requires from Ballistic

These are integration requirements this design imposes on the Ballistic WASM backend. With the WASM backend paused upstream, they are filed now as **design input** (Pound Discord) — constraints from a downstream consumer, stated while the IR is still malleable and changes are cheap. They become a hard gate only when upstream resumes WASM work; Voland builds nothing against them before then. Several diverge from Ballistic's current draft doc:

1. **Bounded execution / yield points.** Emitted code decrements a cycle counter per block and exits when it reaches zero (`OPCODE_YIELD` semantics). Required by §7.
2. **MMU-aware loads/stores.** Emitted guest memory accesses perform the §5 page-table walk (inline or via a same-module helper). `iN.load offset=0` against raw guest addresses is not a valid emission.
3. **Host-provided layout constants.** Register-file base, page-table L1 base, and guest-RAM base are configuration passed at compiler init — not constants Ballistic picks. Collision avoidance is the host's job via §4 layout.
4. **Exit-code ABI, no traps for control flow.** Block functions return the next guest PC (i64), with exit reason in a fixed linear-memory mailbox slot. `OPCODE_TRAP` writes its reason to the mailbox and *returns*; it does not emit `unreachable` (a WASM trap unwinds through the JS boundary as a RuntimeError — orders of magnitude more expensive than a return, for no benefit).
5. **No function imports; two non-function imports.** Region modules import (a) the shared memory and (b) the core module's growable `funcref` table. Register file and mailbox live in linear memory; SVC/fault/budget exits go through the return path. The table import is what makes the C dispatcher's `call_indirect` reach region block functions without a JS bounce per inter-region jump (§11). This changes Ballistic's module envelope: table import section, typed `() → i64` entries. (Resolves the v2 contradiction where §4 instantiated modules with `env.read_reg/write_reg/call_hle` imports while §7b claimed no imports — function imports stay banned.)
6. **Region-granularity modules**, not per-block modules. See §11.
7. **Shared, memory64 memory type.** Emitted modules import a shared memory with the memory64 flag and matching limits, or instantiation throws.

### Executable memory abstraction per platform

```c
// Native (Linux/macOS/Android): mmap RW → mprotect RX (W^X)
// Windows: VirtualAlloc / VirtualProtect
// WASM: no executable memory; "commit" ships bytes to the host,
//       which compiles them:
void wasm_commit_executable(void* ctx, void* mem, size_t size) {
  wasm_schedule_compile(ctx, mem, size); // → Compiler Worker (dedicated)
}
```

### NEON ↔ WASM SIMD

ARM NEON v8–v31 (128-bit) maps to WASM v128 (`vadd.i32→i32x4.add`, `vld1.32→v128.load`, etc). `-msimd128` is a required build flag (§24); without it vertex-heavy code drops ~4x. Out of Ballistic Tier 1 scope; noted for the build system and the eventual FP/SIMD tier.

---

## 11. JIT Compilation Pipeline

### Compilation unit: regions, not blocks

One `WebAssembly.Module` per basic block does not scale: thousands of instantiations, per-module baseline-compile overhead, and — worst — no block chaining, so every block exit crosses back into the dispatcher. Voland compiles **regions**:

- Start at a requested entry GVA. Follow direct branches, including both arms of conditionals, adding blocks to the region.
- Stop growing at: indirect branch, `RET`, SVC, back-edge to an address outside the region, or a size cap (~64KB of emitted WASM).
- Emit the region as **one module**: each block is a function, all registered in a module-local `funcref` table. Direct intra-region jumps are direct calls or structured branches; intra-region indirect targets go through `call_indirect` on the local table.
- A block exit that leaves the region returns `(next_guest_pc, exit_reason)` to the dispatcher.

### The dispatcher

`core/cpu/dispatch.c` — C code inside the core module, the hot loop of `run()`:

```
loop (until budget exhausted or non-resume exit):
  entry = block_cache_lookup(pc)          // GVA → table index
  if miss:
      interpret until region boundary     // immediate progress
      request async region compile (once per region)
      continue
  pc, exit_reason = call_indirect(entry)  // execute compiled region
  switch exit_reason:
      RESUME:        continue             // inter-region jump
      SVC:           invoke svc_handler; return CPU_EXIT_SVC to scheduler
      BUDGET:        return CPU_EXIT_CYCLES_ELAPSED
      FAULT:         return CPU_EXIT_FAULT
```

How the C dispatcher reaches region code: the **core module exports one growable `funcref` table; region modules import it**. At instantiation (cold path) the host `table.grow`s if needed and `table.set`s each block function into allocated slots; the block cache stores table indices; `call_indirect` on that table is a genuine in-wasm call — zero JS on the dispatch hot path. Wasm tables cannot be shared across threads, but this table never needs to be: the core instance and every region instance live in the same CPU Worker — under the current single-worker design, and per-core workers (§7) would force per-worker tables and per-worker instantiation; that cost is on §7's fork price list. Instantiation itself uses the synchronous `new WebAssembly.Instance(module)` — legal and fast in a worker for an already-compiled module; do not add an async hop on the instantiate side.

**Block-cache single-writer invariant, stated because it is enforced by construction rather than by code:** every mutation — instantiation on compile-message receipt, `table.set`, cache registration, SMC invalidation from SVC handlers — executes on the CPU worker thread, and cannot interleave mid-`run()` because synchronous WASM blocks the worker's event loop; messages queue until the scheduler tick returns. No locks exist because none are needed *on this design*; any change that introduces a second mutator (per-core workers, moving instantiation elsewhere) inherits the §7 fork price.

The interpreter is the mandatory fallback while compiles are in flight (`WebAssembly.compile` is async); for hot code the gap closes after one compilation.

### End-to-end flow (web)

```mermaid
flowchart TD
    MISS["dispatcher: block cache miss at GVA"]
    INTERP["interpret (immediate progress)"]
    REGION["region discovery + Ballistic emit<br/>→ WASM module bytes"]
    POST["post bytes to Compiler Worker<br/>(dedicated: SharedWorkers are a<br/>separate agent cluster and cannot<br/>structured-clone Modules back)"]
    MEMC["in-memory module cache<br/>key: code_hash + ir_build_id + backend semver"]
    OPFSC["OPFS byte cache (PTC)<br/>same key; stores BYTES, not modules"]
    COMPILE["WebAssembly.compile(bytes)"]
    BACK["module → CPU worker"]
    INST["new WebAssembly.Instance(module,<br/>{ env: { memory, table } })<br/>(imports: shared memory +<br/>core funcref table only)"]
    REG["table.set region's blocks;<br/>register table indices in block cache"]

    MISS --> INTERP
    INTERP --> REGION
    REGION --> POST
    POST --> MEMC
    MEMC -->|hit| BACK
    MEMC -->|miss| OPFSC
    OPFSC -->|"hit: bytes"| COMPILE
    OPFSC -->|miss| COMPILE
    COMPILE --> MEMC
    COMPILE --> BACK
    BACK --> INST
    INST --> REG
```

### Cache keying

**Key = `hash(region code bytes) + ir_build_id + backend_version`, namespaced by titleId.** Not guest address: ASLR and title updates make GVAs unstable and collision-prone. The GVA lives in the in-memory block-cache *entry*, never in the persistent key. `ir_build_id` covers Ballistic's IR compaction pass, which can change SSA assignments for identical input bytes.

### Persistence reality

A compiled `WebAssembly.Module` **cannot** be persisted — only its bytes. Chrome removed IndexedDB module caching years ago. Consequence, stated plainly: **the PTC eliminates translation cost (ARM→WASM emission), not compile cost (`WebAssembly.compile`).** Every session pays baseline compilation of cached bytes. Baseline compile throughput is tens of MB/s of wasm, so this is acceptable — and it is why AOT pre-translation (Phase 7) is more valuable than it would be natively: it front-loads translation, and warm sessions reduce to a bulk compile at launch.

The same agent-cluster rule that forces the compiler to be a dedicated worker also means compiled Modules can never be shared across tabs — cross-tab sharing exists only at the byte level, which the OPFS PTC already is. There is nothing a SharedWorker could have added here.

**Deviation (2026-11-23, docs/JIT.md "Hot code across sessions").** The JIT that exists stores no module bytes (emission is a small share of its cost, and caching bytes would not avoid V8's compile). What persists in OPFS is the list of region entry PCs a title found hot, as offsets into its code; the next session compiles each on first sight instead of interpreting it up to the hot threshold. That removes the warm-up interpretation the PTC was meant to remove, without a bulk compile at launch.

### Self-modifying code

`invalidate_cache(gva, size)` drops block-cache entries whose regions overlap the range and marks their region modules dead (instances dropped; GC reclaims). Combined with the §5 write-protection fault path.

---

## 12. HLE Service Layer

HLE intercepts Switch OS syscalls and implements them directly in the host rather than running Switch OS code. This is how all Switch emulators operate.

### Syscall dispatch flow

```mermaid
flowchart LR
    GUEST["Guest code<br/>SVC instruction"]
    BACKEND["Active CPU backend<br/>(invokes svc_handler,<br/>then exits run() with<br/>CPU_EXIT_SVC)"]
    DISPATCH["hle_on_svc()<br/>switch on SVC immediate (swi)"]

    subgraph Handlers["Syscall handlers"]
        MEM["Memory → vmm (§5)"]
        THR["Threading → scheduler (§7)"]
        IPC["IPC"]
        SYNC["Synchronisation → scheduler"]
    end

    SERVICES["Services<br/>(sm:, fsp-srv, hid:,<br/>nvdrv:, audio:, time:, ...)"]

    GUEST --> BACKEND
    BACKEND --> DISPATCH
    DISPATCH --> MEM
    DISPATCH --> THR
    DISPATCH --> IPC
    DISPATCH --> SYNC
    IPC --> SERVICES
```

Two structural rules introduced by §5 and §7:

1. **HLE memory access goes through `vmm_*`, never the CPU backend.** Reading a guest IPC buffer is `vmm_read_block` / `vmm_guest_to_host`, not backend memory poking. All guest pointers arriving in SVC arguments are virtual addresses.
2. **Blocking SVCs don't block.** `WaitSynchronization`, `SleepThread`, `ArbitrateLock` mark the current guest thread WAITING/SLEEPING on a kernel object or timer and return; the scheduler (§7) doesn't re-enqueue the thread. There is no busy-wait or host-thread block anywhere in HLE. The entire HLE layer is single-threaded and lock-free by construction under the green-threading model.

### The call surface: SVC → HIPC → CMIF

An IPC "call" a game makes to a service crosses three layers, and all three are Voland's to implement. This is the highest-volume code in the project; it needs a fixed shape, not per-service improvisation.

**Thread-local storage is the transport.** Every guest thread owns a 0x200-byte TLS block; its first 0x100 bytes are the IPC command buffer. `tpidrro_el0` points at the block. Consequences: the kernel thread code allocates TLS blocks from a TLS page allocator (guest-visible pages, mapped via vmm); `Guest_Thread` carries `tls_gva`; the scheduler sets `tpidrro_el0` on every context switch through the backend's sys-reg interface, and JIT-emitted `mrs tpidrro_el0` reads it from the per-thread state. IPC cannot be stubbed without TLS existing — it is a Phase 1 dependency, not a detail.

**HIPC (kernel transport).** `SendSyncRequest` parses the command buffer from the caller's TLS via vmm: header words, handle descriptor (send-PID flag, copy handles, move handles), buffer descriptors (X = pointer, A = send, B = receive, C = receive-list), then the aligned data payload. Buffer descriptors carry guest VAs + sizes; handlers access them **only** through `vmm_guest_to_host(gva, size, perms)` — a descriptor is untrusted input, never a raw pointer.

**CMIF (service protocol).** Inside the HIPC payload: `SFCI` magic + command ID inbound, `SFCO` + Result outbound. Sessions can be converted to **domains** — multiple service objects multiplexed over one session, requests addressed by object ID. Games use domains heavily; a session/domain split that arrives "later" arrives as a rewrite. Domain state (object table) lives on the session from day one, even while most services are stubs.

**The C service-object pattern.** The C# references use classes; Voland's shape is one struct + a sorted command table per interface:

```c
typedef struct IPC_Request  IPC_Request;   // parsed HIPC+CMIF views (buffers via vmm)
typedef struct IPC_Response IPC_Response;  // writer for SFCO + out handles/objects

typedef HLE_ServiceResult (*Service_Command_Fn)(
    HLE_Context* context, Service_Object* self,
    const IPC_Request* req, IPC_Response* res);   // v3.29: context added

typedef struct Service_Command {
  uint32_t           command_id;
  Service_Command_Fn handler;
  const char*        name;      // for trace/coverage output
} Service_Command;

typedef struct Service_Interface {
  const char*            name;            // "IApplicationDisplayService"
  const Service_Command* commands;        // sorted by command_id, bsearch
  size_t                 command_count;
} Service_Interface;
```

Dozens of services × dozens of commands makes this the prime candidate for the `/new-hle-service` scaffolding command once the pattern is proven on `sm:`.

**Handle table.** Per-process, fixed-size (Horizon caps at 1024), each entry carrying a generation counter so stale handles fault instead of aliasing. Pseudo-handles `0xFFFF8000` (current thread) and `0xFFFF8001` (current process) are resolved before table lookup. All kernel objects (threads, events, sessions, shared memory, transfer memory) live behind it.

### Process bootstrap — what "load a game" actually does

1. Parse decrypted NCA → ExeFS. ExeFS contains **NSO** executables (`rtld`, `main`, `subsdk*`, `sdk`): per-segment **LZ4-compressed** .text/.rodata/.data plus bss. The loader tree gains `nso.{h,c}` and `nro.{h,c}` (NRO is the homebrew format — required for the Phase 2 goal, not optional). LZ4 (single-file, BSD) joins the core dependency list. (Deviation: it was planned as the only third-party code in `core/`; the libopus decoder joined it for hwopus, §14 - an Opus decoder is a codec, not emulator code, and writing one is out of scope.)
2. `npdm` supplies address-space type, main-thread priority/core/stack size, and the kernel capability list.
3. Map NSOs at an ASLR'd base inside the 39-bit space; carve heap/alias/stack regions per the Horizon layout; vmm answers the `GetInfo` region queries from this same layout — one source of truth.
4. Allocate the main thread: TLS block, stack, and the Horizon entry ABI — **X0 = 0, X1 = main thread handle**, PC = rtld entry. From here the scheduler runs it like any other guest thread.

**Built-in title fixes (`hle/loader/title_fixes.{h,c}`, 2026-12-25).** A game can depend on an order that nothing in it enforces: two chains of loading work a console happens to finish in one order and Voland, whose cores do not run at a console's relative speeds, now and then finishes in the other. No emulated behaviour is wrong there, so no correction of the core removes the race. For such a case, once the cause is established in the title's code, step 3 writes a small routine of Voland's own into the loaded module that adds the missing wait. An entry matches one build by its full module id, checks the instruction it replaces and that the space it uses is empty, and otherwise leaves the module alone; user mods are applied first and win. The table holds no game code or data and no gameplay or graphics changes, so it is not a mod list (§19 ships none). `VOLAND_TITLE_FIXES=0`, read when the program loads, turns it off. Cheats run later and could overwrite a routine, so routines sit at the very end of the code's zero tail; a save state brings back the code it was made with. README.md's "Is it really running the game?" names the table, because it is the one place the core looks at which program it runs.

- *Pokemon Scarlet 1.0.0:* while the title screen loads the game, the TM machine's recipe table and the item table load in two independent groups, and the TM table's start script uses the item table's manager without a check. The groups finish 10-150 ms apart, and in about one start in twenty the wrong way round, which ended the game with a script error. The routine holds the TM table until the item table has started (once per process, without a time limit). Verified by holding the item table back for 90 frames: every start failed without the wait, none with it.
- *Pokemon Scarlet 1.0.0, objects:* a loading thread builds an object and queues its pieces one by one, and the object's per-frame update moves what the queue holds into the object's list. When the update fell between two pieces of the player and the first one finished at once, the object counted as set up without its script, and the next frame's lookup of that script ended the game (return address main+0x1AEA3C0; 4 sightings in some 175 starts). The routine answers no while an object has pieces both in its list and in its queue (while the template is being worked on, the engine already answers no); an object with all of them queued keeps the engine's answer. Verified by holding the script piece back for 100 ms: 3 of 4 starts failed without the rule and none of 4 with it, where it stepped in for one object per start, the player; in ten minutes of ordinary play (battle, map, taxi to another town) it never did.

Unloading a program, or a load that fails half way, clears the guest RAM it used (`vmm_clear_physical`: only 64 KiB pieces that hold something are written), because svcSetHeapSize hands out pages without clearing them and the kernel gives new heap memory zero-filled.

### hid: is a shared-memory service

`hid:` IPC commands mostly activate npads and hand out a **shared-memory handle** (~0x40000 bytes). Games never poll input over IPC; they read per-npad state rings (17-entry, sampling-number-stamped) directly from that memory. The emulator's real obligation is therefore a **HID shared-memory writer**: a scheduler-tick-cadence task that transforms the §18 input region into the guest-visible HID layout — button/stick state, connection/style bits, incrementing sampling numbers. §18's seqlock region is the *host-side* transport; this writer is the *guest-side* contract. Implement the sampling-number ordering protocol for real from day one, even though green threading makes torn guest reads impossible today — under §7's per-core fork it becomes load-bearing, and retrofitting ordering into a writer games already depend on is the worst time to do it. The same shape recurs later for `time:` (clock-context shared memory).

The writer must present **N independent npads with per-controller style bits**, not just player 1 — this is the entire mechanism for same-console multiplayer (§20, surface 2). A writer that only populates the first npad silently breaks every couch co-op title. The §18 input region is already sized for 8 controllers; the obligation is that the HID layout reflects each connected controller's style (handheld / dual / single-L / single-R) and connection state independently.

### Firmware-free policy

Voland neither requires nor accepts Nintendo firmware. Services that conventionally lean on firmware data get synthesized replacements: `pl:u` shared fonts from open-licensed fonts repackaged into the shared-font format at build time; `time:` timezone rules converted from IANA tzdb at build time; Mii database **synthesized**: procedurally generated defaults, zero Nintendo data — an empty DB makes Mii-consuming titles (Mario Kart class) misbehave, so "stub empty" (v3.2) is revised here. This is a §1.6-adjacent scope rule: contributors proposing "let the user supply firmware dumps" are redirected here — it reintroduces the distribution-and-decryption questions §1.6 exists to avoid, for data we can synthesize.

### Unimplemented-surface policy

Uniform across the project, decided once:

- **Unknown SVC:** log + `HLE_RESULT_NOT_IMPLEMENTED` in W0 (as in the dispatch table's default arm).
- **Unknown service command:** log service name + command ID, emit a `TRACE_UNIMPL_CMD` trace event, return a not-implemented Result in the CMIF response. **Never silently return success by default.**
- **Explicit stub allowlist:** where returning success is known to unblock boot (common for fire-and-forget applet/account calls), the stub is a named entry in the service's command table with a `_stub` handler — grep-able, reviewed, never implicit.
- First-hit unknown commands feed the trace buffer and, from Phase 5, the compatibility DB — "hangs at scene X" reports come with the exact missing surface attached.

### Stub upgrade map

Where the traditional desktop-emulator stub is not the ceiling. Three tiers, so the intent survives contributor turnover:

**Web-native implementations** (the browser gives these a real backing that desktop emulators lack): the **controller applet** ("Change Grip/Order" — games block on it before couch-multiplayer sessions; an HTML overlay assigning Gamepad-API pads to npad slots); `swkbd` and inline keyboard via an HTML overlay (real IME, mobile keyboards — games block on this for save names); the offline web applet by rendering RomFS HTML in a locked-down sandboxed iframe (Voland *is* a browser); `set:sys` language/region from `navigator.language` with a settings override; `caps` screenshots (*as built: PNG downloads, "The Capture button" below*); `grc` 30-second video capture via `VideoEncoder` in the GPU Worker → WebM in OPFS; `psm` battery from the Battery Status API where present.

*What the player has to see now (`log_tell`, common/log.h).* A line of the core's event feed that the page also shows over the game, fullscreen too (`src/ui/GameNote.tsx`), for the seconds it names or until `log_tell_done`: the game waits for more controllers (**deviation** from the overlay above: the page has no grip window; the note says what to do, and the title gets its answer when a pad joins), a web page, the shop or the Mii editor was closed, the text or code of the error window (LibraryApplet 0x0E, which closes at once), and a save that did not fit the SD card.

*The Capture button (v3.75, `platform/web/src/captures.ts`).* "Take picture" in the player bar, key P, or a controller's Capture button (pad button 17) downloads a PNG of the game's picture at the size it presents (1280x720 handheld, 1920x1080 docked), without the page around it. **Deviation:** there is no OPFS album and no 1280x720 JPEG: a download is where a player looks for a file, and nothing is lost. The page asks two workers at the press: the GPU worker copies the newest presented texture (`capture` / `captured`), and the core says what the press means (`capture-button` / `capture-answer`, `emulator_capture_button`):
- a title that asked for the button (ISelfController 18; not while it is paused) gets applet message 90 and saves its own photo through `caps:su` SaveScreenShot (201/203/205/210: 1280x720 RGBA8, handed to the page as `game-photo`). If none comes within 3 seconds the picture on screen is saved instead (a console likely saves nothing then; a press without a result would look broken) and a press the title has not read by then is taken back (`capture-withdraw`), so that no second picture comes later;
- a title that forbade pictures (ISelfController 10 with 2) gets none, and the page says so;
- for any other title the picture on screen is saved, and one that asked to hear of it (ISelfController 100) gets message 92 (`capture-saved`).

ISelfController 120 (SaveCurrentScreenshot) saves the picture on screen without a press. Messages 90 and 92 wait in the queue at most once each. Not done: the album lists nothing (`caps:u`), video capture, album user data and image orientation.

*Language, landed 2026-12-19:* the console language is one setting for every game (Settings, "Console language"; Auto = `navigator.language` mapped to the nearest of 16 SetLanguages, stored per browser) sent to the CPU worker before any game loads (`emulator_set_language`; `VOLAND_LANGUAGE=<code>` for tests). `set` reports it and the region that goes with it (Japan, USA, Europe, China, Hong Kong/Taiwan/Korea); GetDesiredLanguage offers it when control.nacp's SupportedLanguageFlag lists it, else American then British English, else the title's first language. A game run from a bare program NCA has no control.nacp, so it gets the console language as is. Not per game, because a game asks as it starts, before the page knows which game it is. Mario Kart 8 Deluxe's menus come up in Japanese and Super Mario Odyssey's in French. Odyssey (and likely Super Smash Bros. Ultimate) keeps the language its save was made in, so the setting shows in a new save.

**Correctness-bearing, implement properly everywhere:** `apm` docked/handheld (games pick render targets from it — a hardcoded answer locks every title to one profile); `nifm` connectivity reported honestly (connected iff an LDN session is active or a §20 server entry is active for the running title); `mii` synthesized default database (see firmware-free policy); `account` local profiles in IndexedDB.

**Deliberately stubbed, with reasons:** `prepo` (telemetry to Nintendo — stub success forever); `bcat` (bcat payloads are Nintendo content — a server changes the operator, not the data; §1.6's data rule bans it user-hosted or not; local import of the user's own console-dumped data is the ceiling); `olsc` (the IPC service stays stubbed forever — the *feature*, cross-device save sync, is emulator infrastructure via §15's backends: the user's own Google Drive/OneDrive, or the §20 companion server); `npns` (nothing to push; the companion server's presence channel is where an npns-lite would land if a friends layer ever exists). Proposals to "fix" these get redirected here.

### Dispatch table

```c
// core/hle/hle.c
void hle_on_svc(CPU_State* cpu_state, uint32_t swi, void* userdata) {
  HLE_Context* context = (HLE_Context*)userdata;

  // Horizon ABI: the syscall ID is the SVC instruction's IMMEDIATE — the
  // `swi` value the backend already passed in. It is NOT in X8; that is the
  // Linux ARM64 convention and does not apply here. (v2/v3.1 of this doc
  // dispatched on X8. That was a bug; it would fail on the first SVC.)
  //
  // Per-SVC register ABI (switchbrew is authoritative per SVC): arguments
  // arrive in W0–W7 / X0–X7, the Result code returns in W0, additional
  // outputs in W1/X1 onward. Handlers read/write these directly through
  // the register file struct (§8), not through per-register accessors.
  CPU_Register_File* regs = context->cpu_backend->get_register_file(cpu_state);

  switch (swi) {
    // Memory
    case 0x01: hle_svc_set_heap_size(context, cpu_state);          break;
    case 0x02: hle_svc_set_memory_permission(context, cpu_state);  break;
    case 0x03: hle_svc_set_memory_attribute(context, cpu_state);   break;
    case 0x04: hle_svc_map_memory(context, cpu_state);             break;
    case 0x05: hle_svc_unmap_memory(context, cpu_state);           break;
    case 0x06: hle_svc_query_memory(context, cpu_state);           break;
    // Threading
    case 0x08: hle_svc_create_thread(context, cpu_state);          break;
    case 0x09: hle_svc_start_thread(context, cpu_state);           break;
    case 0x0A: hle_svc_exit_thread(context, cpu_state);            break;
    case 0x0B: hle_svc_sleep_thread(context, cpu_state);           break;
    case 0x0C: hle_svc_get_thread_priority(context, cpu_state);    break;
    // Synchronisation
    case 0x18: hle_svc_wait_synchronization(context, cpu_state);   break;
    case 0x19: hle_svc_cancel_synchronization(context, cpu_state); break;
    case 0x1A: hle_svc_arbitrate_lock(context, cpu_state);         break;
    case 0x1B: hle_svc_arbitrate_unlock(context, cpu_state);       break;
    case 0x1C: hle_svc_wait_process_wide_key_atomic(context, cpu_state); break; // condvar wait
    case 0x1D: hle_svc_signal_process_wide_key(context, cpu_state);      break; // condvar signal
    // Events / shared memory (games touch these before first frame)
    case 0x11: hle_svc_signal_event(context, cpu_state);           break;
    case 0x12: hle_svc_clear_event(context, cpu_state);            break;
    case 0x13: hle_svc_map_shared_memory(context, cpu_state);      break;
    case 0x14: hle_svc_unmap_shared_memory(context, cpu_state);    break;
    case 0x15: hle_svc_create_transfer_memory(context, cpu_state); break;
    // IPC
    case 0x1F: hle_svc_connect_to_named_port(context, cpu_state);  break;
    case 0x21: hle_svc_send_sync_request(context, cpu_state);      break;
    // Handles / Info
    case 0x16: hle_svc_close_handle(context, cpu_state);           break; // v3.29: was 0x26 (svcBreak)
    case 0x29: hle_svc_get_info(context, cpu_state);               break;

    default:
      log_warn("[HLE] Unimplemented SVC 0x%02X at PC 0x%016llX", swi, regs->pc);
      trace_emit(TRACE_UNIMPL_SVC, /*thread*/ 0, swi, 0); // feeds coverage (§12 policy)
      regs->x[0] = HLE_RESULT_NOT_IMPLEMENTED;
      break;
  }
}
```

The table above is the boot-critical core, not an enumeration. Two entries are easy to underestimate: **0x1C/0x1D are the condition-variable SVCs** — every nnsdk mutex and condvar is built on them plus the address arbiters (0x1A/0x1B), so no threaded game code runs without them — and `GetInfo` (0x29) is fired dozens of times at boot to discover the address-space layout (alias/heap/ASLR/stack region base+size, total/used memory, among others); the memory HLE must answer the full region-query set from vmm's layout, not stub it.

### HLE result type

```c
#define HLE_RESULT_SUCCESS               0x00000000
#define HLE_RESULT_NOT_IMPLEMENTED       0x4201   // v3.29: was 0xF601 (= ConnectionClosed)
#define HLE_RESULT_INVALID_HANDLE        0xE401
#define HLE_RESULT_INVALID_POINTER       0xCC01
#define HLE_RESULT_OUT_OF_MEMORY         0xD001
#define HLE_RESULT_NOT_FOUND             0xF201   // v3.29: was 0xE002 (module 2)
#define HLE_RESULT_ALREADY_EXISTS        0xF401   // v3.29: was 0xFA02 (module 2)
#define HLE_RESULT_INVALID_SIZE          0xCA01
#define HLE_RESULT_INVALID_MEMORY_STATE  0xD401
#define HLE_RESULT_INVALID_MEMORY_RANGE  0xDC01

// Horizon Result encoding: (description << 9) | module. Module 1 is the
// kernel — the constants above are genuine kernel results, e.g.
// 0xE401 = (114 << 9) | 1. Service-specific results use their own module.
#define HLE_MAKE_RESULT(module, description) \
  ((uint32_t)(((description) << 9) | ((module) & 0x1FF)))
```

**Deviation, memory SVCs (§25 checkbox 5):** `HLE_RESULT_OUT_OF_MEMORY` was `0x1A01` from v3.0 through the Phase 0 stub — a value with no corresponding `KernelError_*` entry — because nothing had ever actually returned it to a guest register. The memory SVCs (SetHeapSize/MapMemory/UnmapMemory/QueryMemory, `core/hle/kernel/svc_memory.{h,c}`) are the first code to do so, so it was corrected against libnx's `result.h` (`KernelError_OutOfMemory=104`) in the same change, along with three new constants those SVCs need. Two further simplifications are documented in `svc_memory.h` itself rather than repeated here: `UnmapMemory` requires an exact match against a recorded `MapMemory` call (no partial unmap — real Horizon allows it, but the only real-world caller, libnx's `threadCreate`/`threadClose`, always unmaps the exact range it mapped); and `QueryMemory`'s `MemoryInfo.type`/`attr` model only the subset of Horizon's ~30 memory types reachable by a Phase 1 title (code/heap/stack/TLS/unmapped) rather than the full enum, since the rest describe kernel objects (transfer memory, IPC buffers, module code) no SVC before Phase 5+ can create.

### Services implementation priority

Games will not boot past the first frame without these, in order:

1. **`sm:`** — all other services connect through this
2. **Memory SVCs** — SetHeapSize, QueryMemory, MapMemory, UnmapMemory (thin layer over vmm)
3. **IPC** — ConnectToNamedPort, SendSyncRequest
4. **Threading + sync** — CreateThread, StartThread, SleepThread, WaitSynchronization (thin layer over scheduler)
5. **`fsp-srv`** — filesystem, RomFS, save data (pre-decrypted NCA per §1.6)
6. **`nvdrv:`** — ioctl surface (/dev/nvmap, /dev/nvhost-as-gpu, /dev/nvhost-gpu, /dev/nvhost-ctrl, /dev/nvhost-nvdec, /dev/nvhost-vic), GPFIFO submission → GPU command ring, syncpoints, video decode (§13)
7. **`vi:` + buffer queue (nvnflinger)** — the present path. Games render via nvdrv but *present* via the vi display service and `IHOSBinderDriver`: an Android-style BufferQueue spoken in parcels (dequeue/queue buffer, vsync event). Without this there are no pixels — it is a Phase 3/4 deliverable, omitted entirely from earlier revisions of this doc (§13)
8. **`appletOE` / `appletAE`** — lifecycle
9. **`hid:`** — shared-memory writer + npad activation (see "hid: is a shared-memory service" above)
10. **`audio:`** — IAudioDevice, IAudioRenderer
11. **`time:`** — IStaticService (backed by virtual time, §7)

### Loader subsystem note

Per §1.6, `core/hle/loader/` operates on pre-decrypted NCA only. On encrypted input it returns `RESULT_ENCRYPTED_INPUT` with a message directing the user to `docs/DUMP.md`. Detection is structural, in two stages: an encrypted NCA's header is ciphertext, so a missing `NCA3`/`NCA2` magic is reported as encrypted-or-not-an-NCA (same user action either way); a header that parses over sections lacking their own structure magic (`PFS0`, RomFS header) is a half-decrypted dump and gets the same result from `nca_probe_section()`. Nothing is hash- or signature-verified: those layers guard encrypted media against tampering, and a user's own plaintext dump has no adversary — bounds are enforced everywhere because the input is untrusted for *memory safety* (§19), never for authenticity. All parsers read through `byte_source.h` (a synchronous read callback plus bounded slices) rather than a whole-image buffer, because on web the image is a `File` read piecewise via `blob.slice()` (§15).

---

## 13. GPU Architecture

### CPU↔GPU split and the command ring

nvdrv pushbuffer decoding happens in the CPU Worker (it is HLE); the WebGPU device lives in the GPU Worker. Between them sits the **GPU command ring**: an SPSC ring in linear memory carrying decoded, versioned command records defined in `core/gpu/command_stream.h` and documented in `docs/GPU_COMMAND_STREAM.md`.

```mermaid
flowchart LR
    GAME["Game code"]
    NV["nvdrv HLE<br/>(CPU Worker)"]
    PARSE["pushbuffer parse +<br/>engine dispatch<br/>(2D / 3D / compute)"]
    RING["GPU command ring<br/>(linear memory, SPSC)"]
    DRAIN["GPU Worker drains ring"]
    PIPE["pipeline cache +<br/>shader path (below)"]
    ENC["WebGPU command encoding"]
    OFF["OffscreenCanvas present"]

    GAME --> NV
    NV --> PARSE
    PARSE --> RING
    RING --> DRAIN
    DRAIN --> PIPE
    PIPE --> ENC
    ENC --> OFF
```

Command records reference guest memory (vertex/index/uniform data, textures) by guest physical ranges resolved by the CPU-side decoder; the GPU Worker reads them through its guest-RAM view. Record format is versioned so the two workers can never silently disagree.

**The reverse path: completions and syncpoints.** The command ring is CPU→GPU; fences need GPU→CPU. Games synchronise on **syncpoints** — u32 counters incremented on GPU work completion, waited on through nvhost-ctrl events. A small **GPU completion ring** (same SPSC discipline, opposite direction, in the §4 layout) carries `(syncpoint_id, value)` records from the GPU Worker back; the CPU Worker drains it at scheduler-tick cadence and signals the corresponding kernel wait objects. The vsync event games wait on is the same mechanism driven by the frame pacer.

**The present path is vi:, not raw framebuffers.** `vi:` + the buffer-queue service (`IHOSBinderDriver`, Android BufferQueue semantics over parcels) is how a game's completed frame reaches the display: the game dequeues a buffer, renders into it via nvdrv, queues it back. Voland's buffer-queue implementation feeds queued buffers into the §6 framebuffer-slot handoff (or, past Phase 4, directly into the GPU Worker's composition). The §6 slots are the *transport*; vi/BufferQueue is the *contract* games program against.

### Reference renderer (in the CPU worker, today's rendering path)

**Stated deviation from the ring design above.** Before the command ring and the GPU Worker exist, 3D work executes in the core, synchronously, in the CPU worker: `gpu_channel` hands CLEAR_SURFACE and every draw (DRAW_VERTEX_ARRAY / DRAW_INDEX_BUFFER and their BEGIN_END forms, inline indices) to `core/gpu/raster3d`, a software implementation of the Maxwell 3D pipeline:

- **Shaders:** `core/gpu/maxwell_shader` decodes SM 5.x microcode (SPH + scheduling bundles; the opcode subset NVN and deko3d/UAM emit: float/integer ALU, XMAD, conversions, predicates, attribute load/store, IPA, constant/global/local memory, TEX/TEXS/TLD/TLDS/TLD4/TXQ, SSY/SYNC, PBK/BRK, PCNT/CONT, CAL/RET, KIL) and interprets it SIMT-style over up to 32 lanes (pixels of one triangle; 16 before v3.67): each instruction is decoded once and applied to every active lane; lanes whose branches disagree split into separate warps with their own reconvergence stacks, so every lane sees scalar semantics. Derivatives are zero, so implicit-LOD sampling reads level 0.
- **Fixed function:** vertex fetch (SET_VERTEX_ATTRIBUTE_A, streams, instancing), primitive assembly (all non-adjacency topologies; points as quads of their size, lines as 1-pixel ones), clipping (near/far, guard band, user clip planes), viewport transform, a half-space rasterizer (8 subpixel bits, top-left rule, scissor / viewport clip / surface clip), interpolation per the pixel program's SPH (perspective / screen-linear / flat), early or late depth test, alpha test, OGL and D3D blend enums, colour write masks, ~60 colour-target formats and the zeta formats. Not yet: stencil, tessellation and geometry stages, MSAA, mipmapped sampling. Points and lines are never face-culled and count as front facing. A draw without a pixel program writes depth and stencil only.
- **Textures:** `core/gpu/texture` parses TIC/TSC (open-gpu-doc clb197tex.h layouts), deswizzles block-linear/pitch images once per submission into a texture pool, expands BC1-5, ASTC (LDR, every 2D footprint; `core/gpu/astc`, per the Khronos Data Format Specification) and 8-bit UNORM formats to RGBA8, and samples with wrap modes, nearest/bilinear filtering, depth compare and gather.
- **Render targets** live in host-linear copies (`raster3d` surface cache) and are written back to guest memory at the end of every submission and before any DMA copy, so vi/BufferQueue presents them unchanged and `voland-cli --dump-frame` golden-hashes them.
- **Cost control:** a triangle whose pixel-program inputs do not vary (flat ImGui rectangles) is shaded once - unless its program stores to memory or images, which each pixel does for itself - and only depth-tested / blended per pixel; RGBA8 targets and textures have byte-wise fast paths.
- **Parallel pixel work (v3.65):** vertex shading (32 vertices per interpreter run since v3.68), assembly and clipping stay serial; clipped triangles queue (up to 256, each with a conservative row range) and, at the end of the draw, `common/workers` (a fork-join pool: pthreads natively, Emscripten pthreads on the web, serial where neither exists) has the workers take 16-row bands in turn (dynamically since v3.68 - hosts mix fast and slow cores) and rasterise every queued triangle that reaches the band. Bands are even-aligned (2x2 quads never straddle), each pixel still sees triangles in submission order, and each worker has its own shader state, texture resolver and statistics - so the image is identical for every worker count (`raster3d_test` asserts it for 1, 3 and 4; homebrew golden frames are unchanged). Texture loads and shader global-memory access take the pool's lock. Batches under ~4K pixels stay on the caller. This is host-side parallelism inside one draw, not guest-visible blocking (§7). Measured on an 8-thread host: a Unity title's 3D frames 2.7x faster natively, ~3.8x in Chromium.
- **Stream output on the workers:** a draw with stream output on (transform feedback) whose vertex program does not run on the GPU (v3.71 changelog, "Stream output") runs it on the interpreter, and later draws read the buffers from guest memory. Each distinct vertex is shaded once and its outputs written wherever the primitives stream it (an indexed list names most vertices several times), and in GPU mode, where the pool is otherwise idle, the workers share the shading. They only read guest memory; the GPU command thread writes the buffers after the join, so the bytes are the same for every worker count (`raster3d_test`). Programs that write memory run for every vertex, in order; ones that sample textures stay on the calling thread. `VOLAND_GPU_HELPERS=0` turns the sharing off. Pokemon Scarlet skins its characters this way: outdoors on an M1, 11.6 to 14.2 fps from shading vertices once, 16.0 with the workers.

This path is the correctness oracle the WebGPU translation (shaders to WGSL in the GPU Worker, as above) will be diffed against; it is not removed when that lands. It renders deko3d homebrew (ftpd's ImGui interface) today.

### Reference correction: fixed-point colour clamping before blending

The reference blended pixel-program colours as they came, then clamped them when encoding. Hardware, every graphics API and WebGPU clamp a fixed-point target's incoming colour to its range (UNORM/sRGB [0,1], SNORM [-1,1]) **before** blending, and clamp the blend constant the same way.

Silksong's glow and lighting passes output values above 1 into RGBA8 targets. The premultiplied blend with alpha > 1 even gave the destination a negative weight. As a result, the reference's gameplay highlights were brighter than the WebGPU renderer's: mean 2.6/255, max 72.

`raster3d`'s `target_color` now clamps for UNORM, sRGB and SNORM targets on every blend path (generic, RGBA8 inline, span fills), with NaN becoming 0. Float and integer targets receive the bits unchanged.

### WebGPU renderer: stated deviations from the reference

- **Mipmaps.** The reference samples level 0 only. In GPU mode, a sampled float 2D (array) texture whose header has a mip chain gets a GPU mip chain, built from level 0 with a 2x2 box filter after every upload (stream version 2, `docs/GPU_COMMAND_STREAM.md`).
  - Pixel programs choose the level per pixel. The automatic level comes from derivatives of texel-space coordinates, in straight-line programs before any conditional exit and in structured branches ("Levels inside branches"), outside predicated instructions. Elsewhere it is level 0, as in the reference.
  - Explicit LODs (LL) and LZ are honoured, as are the sampler's bias and min/max LOD clamps. So are explicit gradients (TXD, `textureGrad`): their level is computed in the shader, in any control flow and any stage. The reference reads TXD at level 0.
  - A texel offset (AOFFI) counts texels of the level sampled; where the hardware sampler blends two levels it is that of the nearer one for both.
  - TMML (`textureQueryLod`) gives the automatic level where derivatives are defined, else 0. The reference has no derivatives and always answers 0.
  - The shader-side filtering path (border wraps, non-filterable formats) picks the nearest level. The hardware-sampler path honours the TSC mip filter.
  - Buffer textures (header version 0) wider than 8192 texels are uploaded folded into rows of 8192, and the shader maps the index back (`WGSL_BUFFER_ROW`).
  - Why: minified textures shimmer on a real display. `VOLAND_GPU_MIPMAPS=0` (voland-cli) switches back to the reference behaviour for pixel comparisons.
- **Fixed-point targets kept as half floats.** Formats WebGPU cannot render to (565/5551, BGR10A2, A8, the 8-bit SNORM ones, and the 16-bit normalized ones on a device without `texture-formats-tier1`) live in RGBA16F textures, which clamp nothing. The pixel program clamps its colours for those targets (0..1, or -1..1 for SNORM, NaN to 0; `Wgsl_Program_Desc.target_unorm_mask` / `target_snorm_mask`), and clears are clamped too. What additive blending accumulates past 1 is still kept, and the blend constant is not clamped there.

### Video decode: NVDEC/VIC

The Switch's NVDEC (`/dev/nvhost-nvdec`) decodes H.264/VP8/VP9 cutscene bitstreams; VIC (`/dev/nvhost-vic`) converts/scales the output. **Games wait on syncpoints for decode completion — a stub that signals its syncpoints (black output) is mandatory from Phase 4 or cutscene-bearing titles deadlock.** Real decode rides existing infrastructure:

1. **Bitstream reconstruction (platform-independent C, `core/gpu/video/nvdec_bitstream.{h,c}`).** NVDEC submissions are raw slices + decomposed picture-parameter structs, not a container stream. Synthesize SPS/PPS NALs (H.264 AnnexB) / rebuild the VP9 uncompressed frame header from the parameter structs. yuzu's codec code is the behavioral reference.
   *As built (2026-10):* `core/video/h264.c`, the VP8 header in `nvdec.c`, and VP9 in `core/video/vp9.c` + `nvdec_vp9.c`. VP9 has no parameter sets to synthesize: NVDEC receives the tile data alone, the header fields (picture setup) and the frame's final probability tables, so both headers are rebuilt - the compressed header as probability updates over the decoder's context. The rebuilt stream does not copy the original's slot or context bookkeeping (it is not given): slots are assigned by output surface, each frame codes its tables against the specification's defaults and saves none, so the decoder holds exactly NVDEC's tables whatever came before (*2026-12-26:* until then a frame started from the saved context closest to its tables; motion-vector probabilities can only be set to odd values, so a wrong guess could not reach some tables and Kirby and the Forgotten Land's opening stopped with a decoding error after 21 s). show_frame arrives with the next setup, so frames leave one submission late, hidden ones in a superframe with the next shown one. Layouts and checks: `nvdec_vp9.h`, `tests/vp9_roundtrip.sh` (ffmpeg), `tests/nvdec_vp9_replay.c` (a captured stream). *Buffer addresses (2026-12-26):* NVDEC and VIC name buffers by the 32-bit addresses MAP_BUFFER hands out, and a VP9 reference is known by nothing else, while games map and unmap a film's surfaces around every frame. `Mm_Iova` therefore keeps a buffer's address across unmaps; when its 256 entries or the address space run out, freed handles give way first and then the buffer mapped longest ago, and a range is found again after a wrap. (The first unmapped entry used to give way: after enough films a running one lost its surfaces and went black or tore, seen in Kirby's looping guide films.)
2. **Transport reuse.** Decode requests are GPU-command-ring records (bitstream guest range, output surface, syncpoint ID); completions return on the GPU completion ring like any fence.
3. **Web backend = WebCodecs `VideoDecoder` in the GPU Worker** — hardware decode, cross-browser (Chromium 94+, Safari 16.4+, Firefox 130+), worker-available. Per output `VideoFrame`: `copyTo` (NV12) → swizzle to **block-linear** (NVDEC's output layout, which the guest GPU consumes) → write into the guest surface via the guest-RAM view → post `(syncpoint_id, value)` on the completion ring → `frame.close()`. Decode latency hides behind the games' own frame buffering.
4. **VIC HLE** implements the post-decode convert/scale ops (compute shader or CPU on the decoded surface).
5. **Zero-copy is a later optimization:** `importExternalTexture` for the decode→VIC→present fast path, skipping readback+swizzle — layered on top of the write-back path, never replacing it, because games sample decoded surfaces as ordinary textures.

Native backends mirror the audio-drainer pattern: shared C reconstruction, then VideoToolbox / MediaCodec / FFmpeg behind a small vtable; on web the C vtable is never instantiated (the GPU Worker's TS side is the backend, as with rendering).

**Fallback policy:** unsupported codec → the syncpoint-signalling black-frame stub plus a per-title compatibility note. No FFmpeg-WASM software decoder — a multi-MB core dependency for a near-empty case (H.264/VP9/VP8 hardware decode is universal on Voland's targets).

**Shader decompilation runs in the GPU Worker.** It owns the device and the pipeline cache; the CPU worker ships microcode by content hash (deduplicated — a hash it has already shipped is not re-sent).

The Phase 3 framebuffer-blit path (§6) bypasses the ring; it dies in Phase 4 when the ring carries real rendering.

### Shader pipeline: async compile, honestly

The v2 design specified an "uber-shader" fallback that renders any shader state with zero compile latency. **That strategy is not available for this hardware and has been removed.** Uber-shaders work where the pipeline state space is enumerable (Dolphin's GC/Wii fixed-function-era pipelines). Switch games ship arbitrary compiled Maxwell shader programs; a variant "matching state S" would have to be a GPU-side interpreter for Maxwell ISA — a research project neither yuzu nor Ryujinx attempted, for this reason.

The real pipeline:

1. **First encounter** of a shader program: kick async decompilation (Maxwell SASS/NVN microcode → IR → WGSL/GLSL/MSL/HLSL) + pipeline creation.
2. While compiling, per user setting:
   - **Stall**: the frame waits for the pipeline. Accurate, stutters on first encounters.
   - **Skip**: the draw is dropped for this frame. Fast, visible pop-in/flicker.
   - *v3.74 deviation (web): the default is a limited skip (`?skipbuilding=5`; `0` stalls always, `4` asks for the last 2 frames only, `2` for 3 frames). A draw is dropped only when every target it draws into was drawn in each of the last 2 frames, or in at least half of the last 8, so the loss is a frame of that draw; draws into anything else (a lookup table baked once at load) stall, because a plain skip left Mario Kart 8 Deluxe's race black for good. Mario Kart race, fresh profile: 1.7 s of stalls against 2.2-5.0 s, worst gap 53-62 ms against 54-336 ms (3 frames); asking for 2 frames took the race start's worst freeze from 1.2-1.5 s to 0.9-1.0 s (Yoshi Circuit, fresh profile, two runs each). Half of the last 8 was added on 2026-12-03. Games leave a target out for one frame at a cut, which is when new pipelines arrive, so the 2-frame rule alone waited there. Fully cold runs on an M1, against the 2-frame rule: the Mario Kart race start froze 1.4-1.6 s against 2.4-2.8 s, with 27 s of waits in all against 30-32 s (4 pairs). Smash Bros. waited 5-11 s against 25-43 s and its fight stayed at 100% speed (2 pairs, stages differed). After the Tears of the Kingdom arrival freeze it ran 5-7 fps against 2-6 fps (1 pair).*
   - *Deviation (web): a pipeline the device refuses (an internal error from the backend's compiler: the M1's Metal compiler fails on one of Tears of the Kingdom's title-screen vertex programs under macOS 13, while Chrome resolves the pipeline anyway) is remembered and its draws are skipped. One invalid pipeline voids the whole command buffer, so that frame and every later one that used it lost all their passes. Each pipeline is built inside error scopes; the first refusal logs Metal's output and both programs' WGSL. That program's failure came from the structured loops' step guard setting `xd` (out of every loop); the guard now leaves only its own loop, since the shared count fires every enclosing guard too.*
3. **Persistent pipeline cache** in OPFS keyed by `hash(shader microcode) + decompiler_version + backend`. First-encounter stutter is first-*session*-per-title, not first-frame-per-play.
4. **AOT pre-translation** (Phase 7, opt-in per game) walks known shaders up front.

Terminology fix carried through the codebase: games contain **Maxwell SASS / NVN-compiled microcode**, not PTX. `core/gpu/shader/decompiler.{h,c}` inputs are named accordingly.

### ASTC texture transcoding

Maxwell uses ASTC; not all target GPUs support it natively.

```mermaid
flowchart TD
    LOAD["Texture load"]
    CHECK{"texture-compression-astc<br/>available?"}
    DIRECT["Upload ASTC directly"]
    CACHE{"OPFS transcode<br/>cache hit?<br/>(key: texture hash +<br/>transcoder version)"}
    UP2["Upload cached BC7/ETC2"]
    CS["Compute-shader transcode<br/>ASTC → BC7 (desktop) / ETC2 (mobile)"]
    W["Write to OPFS cache"]

    LOAD --> CHECK
    CHECK -->|yes| DIRECT
    CHECK -->|no| CACHE
    CACHE -->|hit| UP2
    CACHE -->|miss| CS
    CS --> W --> UP2
```

**As built (deviation, 2026-11-19):** the transcode runs on the CPU, not in
a compute shader, and targets BC1 / BC3, not BC7, with no OPFS cache. Where
the device samples BCn but not ASTC, `gpu_texture_bc` (core/gpu/raster3d.c)
takes the decoded RGBA8 image (`core/gpu/astc`), box-filters its mip levels
and encodes each with `core/gpu/bc_encode` (a range fit: BC1 when every texel
is opaque, else BC3). Tears of the Kingdom's ASTC set as RGBA8 passed the
GPU texture budget every frame (1 fps); as BC it runs at full speed. A device
with neither family still gets RGBA8. BC7 and a cache remain open; ETC2 is
not needed for the browsers we target (Android Chrome has ASTC).

### GPU backend interface

Two tiers, not four backends — hand-written Metal and D3D12 backends **do not exist and will not**:

- **Tier 1 (every platform, web included): one C renderer against the standard `webgpu.h`** — compiled natively linking Dawn or wgpu-native (both implement the header; writing to it keeps either viable), and to WASM via **emdawnwebgpu** for the web. Not Emscripten's `-sUSE_WEBGPU`: that binding is unmaintained and frozen against an old header revision; emdawnwebgpu is Dawn's own Emscripten binding, tracking the stabilized header (futures-based async, string views). One implementation of the texture cache, pipeline cache, and the compute-shader fallbacks for WebGPU's Maxwell gaps (geometry shaders, transform feedback) — the alternative is two complete renderers (TS + C) drifting forever, every golden-image bug debugged twice.
- **Tier 2 (performance, later, one codebase): `GPU_BACKEND_VULKAN`** — Windows/Linux/Android, justified only where device features pay measurably over Tier 1 (native geometry shaders, transform feedback, bindless). Apple via MoltenVK only if profiling ever demands it.

On web, the renderer ships as a **second WASM module instantiated in the GPU Worker**, importing the same shared memory and reading the command ring, completion ring, and guest RAM directly through §4 layout offsets (WebGPU objects are worker-local; all GPU work already lives there). The GPU Worker's TS reduces to module loader, canvas/present glue, WebCodecs decode, and the Phase 3 blit path. The precise rule the old "no webgpu.h on web" statement was protecting survives narrowed: **no WebGPU bindings in the CPU Worker's core module, ever** — the renderer is a separate module in the GPU Worker. The contract between CPU side and renderer is the versioned command stream on every platform. `compile_shader` takes decompiled source; decompiler outputs are **WGSL primary** (Dawn/wgpu ingest it everywhere) and **SPIR-V second** (Tier 2 Vulkan only) — the MSL and HLSL backends are deleted.

Two gates before renderer C is written (Phase 3 spike; clean fallback = the TS drainer, i.e., status quo, never a crisis):

1. **memory64 import is a hard gate:** the renderer module must import the shared memory64 memory — a wasm32 module cannot (memory type mismatch), and copying guest texture/vertex data across a module boundary erases the point. Verify emdawnwebgpu × `MEMORY64` × `SHARED_MEMORY` before anything else — and **audit the generated JS glue for 32-bit truncation idioms**, the real failure class: `>>> 0`, `| 0`, `HEAPU32` indexing, any path keeping 32 bits of a pointer silently corrupts every offset above 4GB, which is where guest RAM lives. (JS Number precision is *not* the issue — 5.25GB addresses fit in 2^33, far under 2^53.) Audit targets: the BigInt↔Number boundary and specifically the data-pointer paths (`writeBuffer`, texture upload, mapped ranges) that take heap offsets into the >4GB region.
2. **Per-call WASM→JS marshalling is measured, not assumed away:** the C renderer pays a trampoline per WebGPU call, thousands per frame on draw-heavy titles, where the TS drainer called the browser API directly. Viable (major engines ship through these bindings) but mitigation vocabulary — render bundles, encoder batching — is designed in from the first command-stream consumer, not retrofitted.

WebGPU-in-worker (transferred OffscreenCanvas, `getContext("webgpu")`, adapter/device, render pass inside a DedicatedWorker) is verified working on current Chromium, Firefox, and Safari 26; the Playwright matrix asserts it per engine as a regression guard, since worker-context capabilities have shifted across Safari point releases before.

Frame interpolation is removed (see §1.5): the premise that motion vectors could be harvested from the Maxwell engine was false.

---

## 14. Audio Pipeline

### Architecture: the worklet reads the ring itself

There is no Audio Worker. `AudioWorkletProcessor` already runs on the browser's real-time audio thread and can read shared memory — inserting a dedicated worker between the ring and the worklet (as v2 did) adds a hop, a copy, and a scheduling hazard for nothing.

```mermaid
flowchart LR
    DSP["DSP HLE (CPU Worker)<br/>writes Float32 frames"]
    RB["Audio ring<br/>(linear memory)"]
    AWP["AudioWorkletProcessor<br/>reads ring in process()"]
    OUT["System audio output"]

    DSP --> RB
    RB --> AWP
    AWP --> OUT
```

Rules:

- The worklet **never waits** — no `Atomics.wait` on the audio thread. `process()` is invoked on the audio device's schedule; the worklet reads whatever frames are available.
- **Dynamic rate control (the drift mechanism):** the host DAC crystal and virtual-time-paced production are free-running clocks; ppm-scale drift monotonically fills or drains the ring over a session, so a fixed-rate consumer guarantees periodic failure. The worklet resamples by a ratio adjusted from ring-fill error (PI controller, bounded ±1%) — RetroArch/Dolphin-proven, pitch deviation inaudible, drift absorbed continuously. Native drainers implement the same controller (§3 conformance contract).
- **Underrun policy (backstop, not mechanism):** output silence for the shortfall and increment an underrun counter in the trace buffer. Never block. (Deviation: on the web, a game running below 90% speed is time-stretched instead of played with gaps; see 'Slow, stopped and full speed' below.) With rate control in place, underruns indicate production stalls, not clock drift.
- The worklet receives the `WebAssembly.Memory` and ring offsets via `processorOptions` at construction.

### Ring layout — specified in frames

The v2 spec measured capacity in "samples" and then computed latency as if they were frames; the number and the unit disagreed. The unit is **frames** (one frame = one sample per channel):

The Switch audio renderer is **48kHz native**. The web side opens `new AudioContext({ sampleRate: 48000 })` and the DSP writes 48kHz frames end to end — no gratuitous resample. If the hardware forces a different rate, the browser resamples once internally; still better than resampling twice.

```
AUDIO_RING_BASE:
  +0   write index (Int32, atomic; in frames, written by DSP)
  +4   read index  (Int32, atomic; in frames, written by worklet)
  +8   Float32 data: capacity_frames × channel_count, interleaved L R L R …

capacity_frames default: 8192  → ~170ms at 48kHz stereo
setpoint (adaptive):     2048  → ~43ms; +512 per dropout, up to 4096 (~85ms);
                                 back down 256 after ~30s without one
```

**Adaptive setpoint (2026-12-09, deviation from "setpoint = half capacity").**
The setpoint started fixed at half of a 4096-frame ring (~43ms). A game
whose frames take 60-155ms (Tears of the Kingdom at ~13 fps) produces its
audio in bursts of that spacing, and measured on the mini (20 s at full
speed, worklet counters): ~43ms of cushion underran 6-8 times (40-50ms of
silence); steering to ~64ms of the same ring stopped the underruns but left
~21ms of headroom, and the core then dropped 5ms blocks (≥120ms skipped,
logged as `[audio] ring full`). Both ends need room, so the ring doubled and
the worklet steers to a setpoint that starts at today's latency and rises
only after real dropouts (`ring-control.ts` `nextSetpoint`; dropouts before
the fill first reaches the setpoint are the boot's silence and do not
count). 60 fps games keep ~43ms; a slow game settles higher. `?audiofill=F`
pins the setpoint at fraction F of the ring for A/Bs; the worklet reports
`dropouts` (runs of silence) and `setpoint` beside `underruns` (frames).

**Slow, stopped and full speed (2026-12-25).** The worklet picks one of three modes for each block (`slow-stretch.ts` `PlaybackGate`). *Play* is the rate-controlled path above. *Stretch* runs while the core makes less than 90% of real time: overlapping grains at the measured speed. It keeps up to the ring's capacity less 1024 frames, so a grain and the core's largest burst (100 ms, 4800 frames) fit together; it skips backlog that has gone unused for ~340 ms; it fades out when no new sound has come for 300 ms; and it ends once the speed passes 97% and has stayed above 90% for 128 ms, longer than one burst's swing. *Wait* is silence: a core that has produced nothing for 600 ms is stopped (paused, loading), not slow, so the measured speed is held at 1, what is left in the ring is dropped, and playback starts again when the ring holds the setpoint's fill of new sound. The stop limit is longer than the stretch's fade on purpose: with one 300 ms limit for both, a loading screen that stalled a little longer than that again and again played about two thirds silence.

### Native backends: drainers, not sinks

**What the audio renderer applies (2026-12-09).** A census of the four
test games (each feature logged once, `[audren] game uses ...`) found every
one using voice biquad filters and Aux effects, three using splitters, and
delay / I3DL2 reverb / biquad-filter / light-limiter effects in some.
Applied now:
- *Voice biquads:* the two per-voice filters (Q14 coefficients) run in
  series on each channel after sample-rate conversion, before the volume.
  The game sends a1 and a2 already negated, so the feedback is added
  (y = b0 x + b1 x1 + b2 x2 + a1 y1 + a2 y2); the first version subtracted
  them, turning a game's low-pass into something else.
- *Splitters:* a voice with no destination mix of its own (0x7FFFFFFF)
  sends channel c to its splitter's destinations c, c + channels, ...;
  each destination is a mix and 24 volumes, ramped from last frame's
  across the frame. The section's layout as Tears of the Kingdom (revision
  11) sends it: "SNDH" header 0x20 bytes, "SNDI" infos 0x1C + 4 per
  destination id (ids at +0x10), "SNDD" destinations 0x70 (0x90 from
  revision 12, 0xA8 from 15). A voice with neither a mix nor a splitter is
  not heard (it used to go to the final mix).
- *Aux:* the game's own DSP on the CPU. Per frame each channel's 240
  samples go to the send ring at the DSP half's write offset (s32 at
  16-bit scale, one channel block after another) and the outputs are
  replaced from the return ring at its read offset; both advance by the
  frame. It runs on a mix after all its inputs, before its volume and
  routing (on the final mix, before the final volume).
- *Revisions:* the tag is "REV" + ('0' + n), so 10 is "REV:" and 11
  "REV;" - these used to read as revision 0. From revision 8 the update
  reports render info, from 9 each effect's output entry is 0x90 bytes.
- *Delay:* per channel, the line takes the low-passed sum of in-gain x
  input and the lines' outputs through a feedback matrix (each channel
  into itself at feedback x (1 - spread), into its neighbours at feedback
  x spread, halved for 4 / 6 channels; feedback held at 0.98 of the gain
  given, low-pass at 0.95 of the amount); the output is dry x input + wet
  x the line's output. The lines (f32) live in the effect's own work
  buffer in guest memory, so they cost no host memory and persist with
  the game's. Before revision 11, 6-channel slots arrive in FL FR BL BR C
  LFE order and are reordered. Float, not the console's Q14 arithmetic.
- *Biquad filter effect:* the same filter on each of its channels, Q14
  coefficients before revision 9 and f32 from then (taken through Q14, as
  the console does). History clears when the parameters say Initialized
  (and on Updating before revision 6). No usable channels: no effect at
  all, not even a copy.
- *Light limiter:* per channel an envelope (attack when rising, release
  when falling, the game's one-pole coefficients), a gain heading for
  threshold / envelope above the threshold, and the input delayed by the
  lookahead before that gain and the output gain; the lookahead lines in
  the work buffer like the delay's. From revision 9 its output entry
  carries per-channel statistics (peak input, least gain). Float, where
  the console uses Q15 and an approximate reciprocal.
- *Clipping report:* `[audren] clipped N of M output samples in the last
  10 s`, for windows where the device mix went past full scale - steady
  clipping means a filter or effect here is wrong.
- *I3DL2 reverb:* per sample, 20 taps on a 400 ms early line (taps at
  the reflection delay + the reverb delay x a tap table, routed to
  channels by a per-layout table; in 6 channels LFE takes all of them)
  make the reflections; the channels' sum, through a one-pole high-cut
  from the room HF gain, goes into that line; a tap at the reflection +
  reverb delay feeds the late network: four lines (lengths by density),
  each through a first-order shelf (decay time, HF ratio), a +-1 mixing
  matrix and two all-passes (diffusion) back into itself. Out:
  reflections x reflection gain + late (+ a 5 ms delayed centre in 6
  channels) + dry. Gains are millibels (10^(mB/2000), never above 1).
  Both reverbs are worked in blocks no longer than the network's
  shortest delay (a block's reads never need its own writes): the same
  samples as one at a time, at about a quarter of the time.
  The ~50k samples of lines per reverb are host state - two reverbs per
  renderer, in the renderer (saved with it) - since the taps read lines
  sample by sample. The console's off-by-one line quirks are not kept; its
  degree-based filter angles are. A frame that goes non-finite resets the
  reverb and passes dry (`[audren] i3dl2 reverb went non-finite`).
- *Volume ramps:* a voice's volume and its channel resources' mix
  volumes ramp from last frame's to this update's across the frame (as
  splitter destinations do), so a game's volume moves do not click at
  frame edges. A new voice, or a resource coming into use, starts at its
  volumes (no fade-in).
- *Plain reverb:* the I3DL2 reverb's simpler sibling (Q14 parameters,
  the rate in kHz), in the same host slot pool. Ten early taps on a
  350 ms pre-delay line (pre-delay + an early-mode table; gains x early
  gain, stereo halves taps 4-5; 6 channels route pairs and give LFE all
  taps x 0.2), the channels' sum x base gain into that line, a tap at the
  late-mode delay x late gain into four network lines (late-mode lengths)
  - each a one-pole damped decay (-60 dB over the decay time across the
  longest line and its all-pass; damping from the HF ratio), a +-1 matrix
  and one all-pass (colouration) back in. Out: dry + wet x (early + late),
  centre through a 5 ms line in 6 channels. Float where the console is
  Q14; early/late modes past the tables clamp to the last (the console
  reads past them), lines are at least one sample (its 0-length line
  wraps at -1). No test game uses it (all four games' effects: Aux,
  delay, biquad, limiter, I3DL2).
- *Buffer mixer:* each of its first N entries adds input x volume into
  its output buffer, in order (later entries see earlier ones); volume 0
  is skipped; disabled does nothing (no copy). Float, where the console
  rounds volumes to Q15 (Q23 from revision 7). Unused by the test games.
Not applied: capture and compressor (unused by the test games).

**Two system producers, one mix (2026-12-09).** The audio renderer (audren)
and the audio-out session (audout) both play on hardware at once - a game
can play a movie's soundtrack through audout while its renderer runs.
Each used to append its own frames to the ring, so with both active the
ring received twice real time: about half was dropped as "ring full" and
what played alternated between the two (ACNH's intro movie: 65 s of
audio dropped in 88 s; 0.6 s with the mix). Now each producer queues the frames its elapsed
virtual time made into its own stream (`audio_ring_mix`; silence while
it has nothing to play, so a started producer is a clock), and one flush
per device update (`audio_ring_mix_flush`) writes as many frames as every
live stream has queued, summed and clamped. What one stream keeps is
under a 240-frame render block; more than two blocks (a catch-up that
audren's 100 ms cap cut short) is dropped so the streams stay aligned.

One producer path everywhere: **the DSP always writes the ring.** Native backends are ring *drainers* — a callback or thread pulling frames from the same ring into the platform API — exactly what the worklet is on web. This deletes the `submit_frames` push path (two producer conventions is how they drift) and makes the underrun counter meaningful on every platform.

```c
// core/audio/audio.h — native platforms only; web's drainer is the worklet
typedef struct Audio_Backend {
  // Starts draining the audio ring at AUDIO_RING_BASE into the platform
  // output. Same never-wait / silence-on-underrun rules as the worklet.
  void* (*create)(uint32_t sample_rate, uint32_t channel_count,
                  const Memory_Layout* layout);
  void  (*destroy)(void* ctx);
  const char* name;
} Audio_Backend;

extern const Audio_Backend AUDIO_BACKEND_WASAPI;
extern const Audio_Backend AUDIO_BACKEND_COREAUDIO;
extern const Audio_Backend AUDIO_BACKEND_PIPEWIRE;
```

On web, the C side's only job is writing the ring.

---

## 15. Storage Architecture

### What goes where

| Data | Storage | Reason |
|---|---|---|
| Game files (decrypted NCA) | `FileSystemDirectoryHandle` | User owns; never copy multi-GB into browser storage |
| Save data | OPFS | Emulator managed, fast I/O, explicit quota errors |
| Pipeline (shader) cache | OPFS sync access handle (Worker) | Frequent small reads on render hot path |
| Translation cache (PTC) — **WASM bytes** | OPFS sync access handle (Worker) | See §11: bytes only; modules cannot be persisted |
| Downloaded mods | OPFS | Emulator managed |
| Large mod packs | `FileSystemDirectoryHandle` | User owns, read directly |
| Compatibility DB | Compatibility Shared Worker memory | Shared across tabs |
| Settings | IndexedDB | Small structured data |
| Amiibo .bin files | OPFS | Small, emulator managed |
| Transcoded textures | OPFS | Keyed by texture hash + transcoder version |

### Cache keys and invalidation

Validity metadata lives in IndexedDB; blobs live in OPFS.

```typescript
interface TranslationCacheMetadata {
  readonly titleId:         string;
  readonly backendVersion:  string;  // Ballistic semver
  readonly irBuildId:       string;  // invalidates on IR compaction-affecting changes
  readonly entryCount:      number;
  readonly lastUsedAt:      number;  // LRU eviction
  readonly byteSize:        number;
}
```

Per §11: PTC entries are keyed by **content hash of the region's code bytes** + `irBuildId` + `backendVersion`, namespaced by titleId — never by guest address. Pipeline cache entries are keyed by shader-microcode hash + decompiler version (§13).

### LRU eviction

- **Soft cap:** 8 GB total OPFS usage across all caches
- **Eviction trigger:** `QuotaExceededError` on write, or startup check when over soft cap
- **Order:** `lastUsedAt` ascending, per-title
- **Never evicts:** save data, settings, user-supplied content

### "Increase performance for others" toggle (local-only, per §1.6)

- **Off (default):** PTC written to OPFS under normal LRU.
- **On:** larger cap, gentler eviction. Manual export to a file via Settings; manual import of a friend's export via Settings.

Voland never uploads cache data to any server. There is no cloud cache.

### Game library (v3.74)

Games the player loads are remembered in IndexedDB (`voland-library`, `src/library.ts`) as File System Access handles plus labels - never the game's bytes. The shell shows them as tiles; a click asks for read permission when the browser needs it (once per session) and loads the file again. Browsers without `showOpenFilePicker` keep the entry but ask for the file on launch. Dropped files are added too (with a handle where `getAsFileSystemHandle` exists).

A game can also be a **game folder**: the decrypted NCAs a title dumps as (`src/game-folder.ts`; picked with `showDirectoryPicker`, kept as a directory handle, or a `webkitdirectory` input elsewhere; dropped folders too). Each NCA's plaintext header is read: the largest base Program NCA boots, every other decrypted NCA goes to the core beside it as the `(game folder)` mod (after the player's own mods), and NCAs whose header is not plaintext are counted and left out - Voland never decrypts (§1.6). The loader takes what it uses from those by content type and program id: an update and DLC as before, and the game's CONTROL NCA (its own, or its update's), whose `control.nacp` and `icon_<language>.dat` (AmericanEnglish first, else any) `ns` serves through GetApplicationControlData. The worker reports the NACP's first non-empty title and the icon with `game-loaded`; the library stores them (the icon as a small JPEG Blob, the one exception to "labels only") and the tile shows them.

### Save browser (v3.74)

Each title's save is its own user save directory, as on Horizon: `fsp-srv` fills a title-save attribute's program id 0 with the running program's id (Voland before v3.74 kept them at 0, so every title shared one save; the first title to open such a save takes it over, committed archive renamed). The shell's **Save data** panel (`src/ui/SavesPanel.tsx`) lists every stored save by game (program id, named after the file it was loaded from), shows its file tree, downloads, replaces and deletes files, takes dropped files and folders, downloads one save as a tar of its files, and backs up or restores all of them. Edits rewrite the save's archive (`bindings/save-archive.ts`, the core's VSAV format) and go through the CPU worker (`put-save` / `delete-save`, lifecycle messages): the core validates and loads it first - refusing while the running game has one of its files open - then OPFS stores it.

**Saves committed together.** `nn::fs::Commit` gives several filesystems to one `IMultiCommitManager` (`fsp-srv` 1200: Add 1, Commit 2; the ids as Animal Crossing sends them) and commits them as one. `fs_commit_saves` writes every save's new archive to a temporary file first and only then puts them in place of the old ones, so a full SD card keeps the previous commit of all of them; the ordinary `IFileSystem::Commit` is the same with one save. Without the command Animal Crossing stopped at its first save.

**Browser storage is the truth (2026-12-25).** The core keeps every title's saves and the SD card in one 128 MiB ramfs that outlives a program, and a save state brings all of it back, not only its own game's part. So before each start, with no game loaded (`refreshSaves`, cpu.worker.ts), the worker stores what is not stored yet and then reads the SD card (only after a state load) and the saves again from OPFS; saves deleted since the state was made are emptied. Before, starting another game after a state load went on from its old save, and the first save it made replaced the newer one in OPFS. A commit OPFS has no room for stays as the core has it, and no state is loaded over it. An archive is restored whole or not at all (`save_archive_restore` checks the pool's room, the save's snapshot included), and a game whose stored save does not fit is not started: it would make a new one. A start is also refused when that game's stored save, or after a state load storage as a whole, cannot be read. The files a player adds to the SD card leave 48 MiB to the saves (`emulator_sd_card_has_room`). Starting a game, saving and loading a state, and editing saves, the SD card or system files wait in one queue in the worker (`queueMachineWork`), as each of them waits on storage or the GPU in its middle. The core holds up to 256 saves at once (`FS_MAX_SAVES`), as every stored save of the library is loaded whichever game is played; with 32, a library that had filled them could not start a game without a save. A file made anew on the SD card starts at a version above every earlier one, so a file replaced by one of the same size is stored again.

### Save states (v3.74)

A save state freezes the whole machine, separate from the game's own saves. The core (`emulator_savestate_*`, core/emulator.h) waits until the cores are parked and the GPU thread's queue is empty, captures every thread's registers through the backend interface (§8), and names the linear-memory ranges that hold the machine: the `Emulator`, the softmmu context and its used L2 arena, the L1 region, guest RAM up to the page allocator's high-water mark, and the service and ramfs arenas. The host copies those ranges out and back in. The web worker writes them with synchronous OPFS handles while the machine is frozen between slices, skipping all-zero 64 KiB chunks and storing the rest LZ4-compressed through the core's own codec (`common/chunk_lz4`, format v2; a chunk that does not shrink is stored raw, and v1 raw states still load; a Celeste state went from 875 to 266 MB, saved in 1.6 s and loaded in 1.0 s on the Mac mini) (`workers/savestate.ts`, `savestates/<id>.vstate`); the CLI keeps them in memory (`--savestate-check N:M`).

In GPU mode, render targets live on the GPU and guest memory never sees what is drawn into them, so a state of guest memory alone would bring back stale texels; Animal Crossing's island came back speckled. Before saving, the web worker lists the colour targets only the GPU holds (`emulator_gpu_writeback_list`: formats whose bytes the GPU keeps as the guest lays them out, not overwritten in guest memory since). The GPU worker runs its stream up to that point and reads them back (`gpu-readback`, relayed by main as a lifecycle message), and the core writes each into guest memory in the guest's layout (`emulator_gpu_writeback`). This is where the hardware would have put the bytes anyway. Depth targets other than Z16 and converted formats are not read back, except the 16-bit normalized ones the GPU keeps as half floats, which are converted on the way out and, when a target is filled from guest memory again, on the way in (Breath of the Wild draws its terrain heights one tile at a time into an R16_UNORM atlas: not filled after a load, the ground under a camp was gone). The same readback also runs during play, from the GPU thread, when the DMA engine copies out of a render target the GPU drew (stream version 20, docs/GPU_COMMAND_STREAM.md "Readbacks"): the GPU thread sends a READBACK record and waits for the GPU worker's answer through linear memory, since a guest that copies a target out reads the copy on the CPU (Tears of the Kingdom saves its fused-weapon icons that way, and its inventory showed them blank). Only targets drawn since their last readback and at most 4 MiB are asked for; such copies are rare (none in minutes of Tears of the Kingdom's play, a few dozen when its inventory opens). A guest CPU that reads a render target in place has no copy to hook, so colour targets of at most 1 KiB are written back every frame they are drawn, without anyone waiting (stream version 21, "Small targets" in the same section): Breath of the Wild picks the object its Magnesis and Stasis runes act on from a frame reduced to one texel. Its water table arrives one texel a frame through a pitch-linear one, read two frames after drawing with no fence checked; the guest's QueueBuffer waits until the frame before has landed its pitch-linear answers, so the GPU thread never waits for them at their fence (that wait cost Hateno village 6.6% of its frame rate). Tiled ones are waited for only three frames after they were asked for (one while a pitch-linear one is queued): at one frame, Mario Kart 8 Deluxe's GPU thread spent 70% of its time waiting for its hundred probe faces a frame (36 fps on an M1, 41 at three frames). So are pitch-linear ones up to 1 MiB, the layout a title gives what its CPU reads ("Larger targets in plain rows"): Breath of the Wild plants its grass from one, and tints the blades a sword cuts from a 512x512 RGBA8 one (black under the first limit of 256 KiB).

Restoring keeps what belongs to the session: renderer caches (textures re-check their guest bytes, render targets reload, GPU ones re-upload), the GPU and video streams, host cores and pacing (re-anchored). CPU states are recreated or reused per thread, and the JIT and predecode caches revalidate by generation. The core threads stay through a save and a load (`parallel_settle`, `parallel_scheduler_replaced`; docs/PARALLEL.md): until 2026-12-25 they were ended and started again, which threw away the code each had compiled (Pokemon Scarlet stood still for about 3 s and took about 10 to recover, after every automatic state too) and lost 4 MiB of the fixed heap each time (the buffer a submitting thread collects its GPU commands in, `gpu_thread_payload_buffer`, was never freed), so that a session ended, out of memory, after some 24 loads. The ranges hold absolute linear-memory addresses (PTEs, arena pointers), so a state only loads where every range sits at the same address with the same capacity. That means the same build and game, in the same session or in a fresh page that reached the same layout. The plan's addresses are compared and a mismatch is refused, never patched. The tables the game's files are read through (the mod list, the update's and the DLC's NCAs, the layered, patched or decompressed RomFS and their arenas) are the session's too and are not in a state. The plan carries a content key instead, a hash of the ordered paths and sizes of the `romfs/` files, `romfs.bin` and the update and DLC NCAs in use (`SAVESTATE_CONTENT_KEY_RANGE`), and a state made with other mods, another update or other DLC is refused with that reason. Cheats, ExeFS patches and a game folder's other NCAs (control, manual) do not count: what the loader took from them is in the state's memory (2026-12-25: before, such a state read its files through the old session's table, from the wrong file or from memory that was no longer there). Which states another build made is known before any load: `emulator_savestate_identity` gives the version, `sizeof(Emulator)` and the two ranges at static addresses (the `Emulator`, the saved registers), which only the build decides, and the worker marks every stored state whose plan differs in them (`buildMismatch`, `SavestateInfo.loadable`). The state list shows those as made by another version of Voland, without a Load button, and "Continue" and the crash screen's "Go back" skip them (2026-12-05: before, after an update the library's Continue booted the game only to fail the load). A rebuild that leaves the static data where it was keeps every state loadable; one that moves it (most core changes) does not, while the game's own saves always carry over. The ramfs rolls back with the state, including the SD card and the game's saves in the core; the OPFS mirrors re-baseline afterwards, and the next start reads the saves from OPFS again ("Save browser" above). When a program is unloaded its render targets, textures and buffers go, here and on the GPU worker (`raster3d_process_ended`): they are known by GPU addresses the next process gives to other memory, and after a state of another game was loaded their CPU addresses were unknown, so a game started a second time in one page presented black (2026-12-25). A texture whose layers are render targets is gathered from them on the GPU, so each layer is refreshed from the restored memory, and one that is no target is filled from it (2026-12-15: with only the first layer refreshed, a Breath of the Wild state loaded far from where the session was drew the old place's ground heights). Verified bit-exact natively: Silksong saved at slice 100k, run to 160k, restored and re-run reaches the same frame hash, virtual time and SVC count (`cli_savestate_check` runs the same check on the demo). The time of day and the time zone are the host's again after a load, not the state's (`emulator_catch_up_clock`). The last amiibo record exported to the host stays the session's (`nfp_keep_record`), so an older state never replaces newer figure data in browser storage; the next write by the game is stored as usual. So do the player's settings: the cheats that are on and the frame skip. A movie's decoder is the page's, so the core forgets what it had set up and the next key frame configures it again (2026-12-26: before, every movie after "Continue" stayed black). A console in a wireless room that the state does not know leaves it, and a room only the state remembers is over for its game (`network_state_loaded`). A state file is walked before anything is written (`isWholeState`: every chunk present, the last one ending the file), so one cut short is refused and the game goes on. One that breaks off later, on a chunk that does not decompress, leaves memory of no time at all: the worker lets go of the core and the page asks to be loaded again.

**Resume points and crash recovery** (`src/autostate.ts`, `LoadPanel.tsx`). While a game runs, an automatic state is taken 2 minutes in, then every N minutes (Settings "Resume point": off / 5 / 10 / 20, default 10), and when the tab is hidden if the last one is over a minute old. The worker keeps one per game (`save-state` with `auto`; ids `auto-...`, info `auto: true`, the older one deleted once the new one is stored) and refuses one of a game that is not running, so a crash is never kept. A library tile whose game has a state offers "Continue": the game loads, then its newest state; when the browser must ask for the file first, the state waits for that game's next load. A crashed or stuck game shows its newest state ("Go back") and copies the compatibility report. `?autostate=0` (tools/perf.mjs) takes none.

**Heavy-game warning** (`src/memory-guard.ts`). The worker reports guest RAM use (`emulator_guest_ram_used_ffi`: the page allocator's high-water mark, pages once touched stay committed) every 30 s; the page keeps each game's most per browser. A game that used 2.5 GiB or more - or, never run here, a file of 8 GB or more - is announced before it loads: close other tabs, the browser can freeze when memory runs out (TOTK needed ~8 GB of Chrome's). `navigator.deviceMemory` below 8 makes it stronger.

**Per-game settings** (`src/game-settings.ts`). Frame skip and guest CPU threads changed while a game runs are kept for that game and applied whenever it loads; changed with none running they are the default (the old `voland.frameSkip` / `voland.hostCores` keys). Each setting says whom it is for, with "Use the default". Settings a title is known to need stay automatic in the worker (`SLICED_TITLES` etc.).

### Save backup & sync (cloud providers + companion server)

The olsc IPC service stays stubbed forever (§12); the *feature* — cross-device save continuity — is emulator infrastructure the game never sees, behind one abstraction:

```typescript
// platform/web/src/sync/backend.ts — provider-agnostic
interface SaveSyncBackend {
  readonly name: string;   // "google-drive" | "onedrive" | "companion"
  list(titleId: string): Promise<Result<readonly RemoteSave[]>>;
  pull(save: RemoteSave): Promise<Result<Uint8Array>>;
  push(titleId: string, saveId: string, blob: Uint8Array,
       revision: number): Promise<Result<void>>;
}
```

- **Conflict model** (identical across backends): per-save monotonic revision stored as provider file metadata; push with a stale revision → keep both, surface to the user. Never silent last-write-wins.
- **Backends:** Google Drive (`drive.file` / `appDataFolder` scope), OneDrive (`special/approot`), companion server (§20). All three are "app folder + custom metadata" — that's why one interface fits.
- **OAuth realities:** PKCE SPA flows; client IDs are public and ship with the official PWA, but redirect URIs are origin-locked, so **self-hosters must register their own client IDs** (deployment docs). Only non-restricted scopes (`drive.file`/appdata) — never full-drive — which keeps Voland out of restricted-scope verification audits. Occasional re-auth popups are the accepted design (provider token policies differ; Safari ITP makes silent renewal unreliable) — and they work under §16's strict `same-origin` COOP (required for cross-origin isolation, which severs `window.opener` regardless of COOP value) because the callback page hands the result back via `BroadcastChannel`, not `window.opener`, per §16.
- **Optional E2E encryption:** WebCrypto AES-GCM with a user passphrase, so the provider cannot read saves. Off by default; enabling it shows a "lost passphrase = lost backups" warning.
- **Timing:** pushes hook the save-sync worker's existing OPFS write-serialization point — after write quiesce / session end, never mid-write.

### Filesystem Access API handles — and the non-Chromium fallback

Directory/file handles persist in IndexedDB; permission is re-confirmed once per browser session via `handle.requestPermission({ mode: "read" })`.

The picker methods (`showDirectoryPicker` etc.) are **permanently Chromium-only**: Mozilla holds a negative standards position and Apple has not committed to shipping them. This is a standards split, not a lag — and with WebGPU and memory64 now cross-browser, FSA pickers are the *only* thing between Safari 26 / Firefox users and running Voland, so the fallback is a requirement, not a nicety:

- **Fallback path (Firefox, Safari):** `<input type="file" multiple>` per session. Hold the returned `File` objects; random access works fine via `blob.slice()` for RomFS reads. No persistence — the user re-picks their game files each session, with a one-line banner explaining why. Feature-detect on `"showDirectoryPicker" in window`.
- **Never** fall back to copying multi-GB game files into OPFS.
- Large mod packs on non-Chromium follow the same per-session pattern.

### OPFS sync access handles

Cache reads on hot paths use `createSyncAccessHandle()` inside a Worker — synchronous, no promise overhead. Never the async OPFS API on a hot path. Unchanged from v2.

---

## 16. Web Platform Layer

### Required HTTP headers

**These headers must be set on every response or the entire architecture fails** (no cross-origin isolation → no shared memory):

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
Document-Isolation-Policy: isolate-and-require-corp
```

**Correction (verified against shipping Chromium, not assumed):** an earlier revision of this document specified `same-origin-allow-popups` here on the theory that it both enables `crossOriginIsolated` and lets OAuth popups (§15) retain opener access. Only the second half is true. Tested directly: `same-origin-allow-popups` + `require-corp` yields `crossOriginIsolated === false`; only strict `same-origin` yields `true`. The two properties `same-origin-allow-popups` was chosen for are not jointly available from COOP alone — cross-origin isolation requires the strict value. This is not a regression to fix later; it means Voland was never going to get both from one header, and doesn't need to: the §15 OAuth callback already uses `BroadcastChannel`, not `window.opener` (see "No window messaging API" below), so nothing about the popup flow actually depended on the weaker COOP value. Also **severs cross-origin openers** the same way `same-origin-allow-popups` would have (a cross-origin `window.open("voland.app")` lands in a different browsing-context group; the opener's WindowProxy detaches, postMessage is dead) — that property was never unique to the popups variant. Do not "fix" this back to `same-origin-allow-popups`; it silently disables cross-origin isolation while looking correct in code review.

**Embedding (v3.75, 2026-10-09): any site may frame Voland.** Earlier revisions sent `frame-ancestors 'none'` and called it load-bearing for the consent architecture: a foreign embedder could redress (clickjack) the §19/§20 consent prompts. The owner chose iframe versatility (launchers, arcade sites), and this revision drops `frame-ancestors`:

- **Isolation in a frame:** `Document-Isolation-Policy: isolate-and-require-corp` (Chromium 137+) isolates Voland's document even framed by a page that is not cross-origin isolated, so SharedArrayBuffer works in any site's iframe. Verified in shipping Chromium (149). COOP/COEP stay for top-level visits and browsers without DIP. On GitHub Pages the service worker injects all of these; a framed first visit reloads once, as a top-level one does. A browser without DIP cannot run Voland framed, and boot says so.
- **Storage is partitioned** by the embedding site: Voland framed on another site has its own library, saves and settings, separate from a direct visit.
- **"Open in about:blank"** (Settings, `src/blank-launch.ts`) needs none of this: it frames Voland in a blank tab it opens itself, which takes Voland's origin and policies; the original tab goes to about:blank so one emulator holds its memory.
- **Binding rule for consent surfaces (replaces the old ban):** no §19/§20 consent prompt - server, override, CA, bridge, sync - may be acted on inside a cross-origin frame. When `window.top` is not same-origin they are absent (as in the kiosk build), with a "open Voland directly to change this" note. None exist yet (2026-10-09); the only confirmations are save deletions, through the browser's native `confirm()`, which an embedder cannot overlay. A clickjacked click on the page itself can at most start a game or open a file picker.
- No message channel is added: the zero-window-`message`-listener rule stands, so an embedder still cannot script Voland.

### Kiosk build (build-time flag, self-host only)

A separate build artifact for creators previewing **their own homebrew** (Patreon-preview pattern: embed a playable build on their own site). Shaped as a *reduction* of surface, never an addition of API:

- **Build-time, separate artifact.** `-DKIOSK=1` produces it; the official deployment never ships it, dormant or otherwise — compiled-out code cannot be socially engineered on ("enable the flag to use our integration" has no target on the main instance).
- **Pinned title (or small picker), auto-boot.** Library, settings, repositories, save-sync configuration, server directory, override sets: **absent from the bundle**, not hidden.
- **NRO only — the line that makes this shippable.** A kiosk instance serves its title from its own origin, i.e., it is a hosted-game player. Restricted to the homebrew format, that means creators distributing their own work; accepting NCA would make it a first-party piracy-portal frontend whose predominant foreseeable use violates §1.6's spirit. Commercial titles structurally cannot be repackaged as NROs; the loader in this build refuses everything else.
- **Embedding allowed, operator-scoped:** the operator configures a `frame-ancestors` allowlist for their site. Safe here and only here — no consent prompts exist to clickjack.
- **Embedding is technically expensive for the embedder — say so up front.** A `crossOriginIsolated` iframe requires the **embedder's top-level page** to serve COOP+COEP and delegate `allow="cross-origin-isolated"` on the frame; COEP breaks every non-CORP resource that page loads (video embeds, ad scripts, most CDN images). Consequences, in order of recommendation: (1) **standalone kiosk page + link** (styled, branded via `kiosk.json`) — zero embedder burden, what most creators should do; (2) **same-origin embedding** (kiosk served under a path of the creator's origin) — the page still pays COI but no cross-origin delegation; (3) cross-origin iframe — only for sites prepared to go fully cross-origin-isolated. Without this note the kiosk build generates "SharedArrayBuffer undefined in my iframe" reports forever.
- **Scroll-out pause needs no messaging:** the kiosk self-observes top-viewport intersection (`IntersectionObserver`, implicit root — the ad-visibility mechanism) and auto-pauses when scrolled out — closing the one legitimate "but embedders need a pause API" objection without a listener.
- **Configuration, not messaging:** a static `kiosk.json` served by the instance (title, branding, control hints) covers everything an embedding page legitimately needs. **No postMessage API exists in this build either** — the §16 no-window-messaging rule is unconditional; the kiosk use case is declarative start-state, which is config, not conversation.
- Saves persist in the kiosk origin's OPFS (patrons keep progress); the origin split means nothing from a user's main Voland — tokens, library, handles — exists on the creator's instance.
- The §16 link parameters are **not recognized** in this build: `?add-repo=` has no UI to open, and `?join=` presumes companion-server configuration that doesn't exist here. The kiosk parses zero query parameters.

### No window messaging API

There is no postMessage configuration surface, and none will be added. The sanctioned link actions (`?add-repo=`, `?join=` above) already have a channel — the URL: static, address-bar-visible, one-shot, user-initiated. Window messaging is that channel minus every one of those properties — invisible, repeatable, programmatic — i.e., automation of exactly the flows this design makes deliberately manual. With COOP severing openers and no listener to receive anything, an embedder (any site may frame Voland since v3.75) has no channel at all.

Enforcement is structural: **zero `message` listeners on window/document anywhere in the codebase** (review-greppable; worker-scoped postMessage is unaffected). The one flow that traditionally wants opener messaging — the §15 OAuth popup callback — uses `BroadcastChannel` instead: same-origin by construction, validated against the PKCE state nonce, so no window listener ever exists to attack or to scope-creep.

Set in hosting config AND re-injected by the Service Worker on cached responses. **The SW-injection path requires one reload:** on the first-ever visit, the SW isn't controlling the page yet, so `crossOriginIsolated` is false even after registration. Boot handles this explicitly (step 2 below) — without it, self-hosted deployments file "SharedArrayBuffer undefined" bugs forever. Self-hosters should set real headers and treat SW injection as fallback only; this is documented in the deployment notes.

### Boot sequence

```mermaid
flowchart TD
    START["main.ts boot()"]
    SWREG["register Service Worker"]
    COI{"crossOriginIsolated?"}
    RELOAD["SW newly activated +<br/>no controller before?<br/>→ one guarded reload"]
    FATAL["fatal error (specific cause)"]
    WGPU{"navigator.gpu?"}
    OPFS{"OPFS available?"}
    MEM["create ONE WebAssembly.Memory<br/>(shared, address:'i64',<br/>initial === maximum)"]
    MEMFAIL{"allocation<br/>succeeded?"}
    CANVAS["transfer canvas →<br/>OffscreenCanvas"]
    WORKERS["start cpu.worker (instantiates core,<br/>reads layout_get()),<br/>gpu.worker, register audio worklet"]
    LAYOUT["cpu.worker posts layout offsets<br/>back to main → forwarded to<br/>gpu.worker + worklet processorOptions"]
    APP["mount Solid.js app"]

    START --> SWREG --> COI
    COI -->|"no"| RELOAD
    RELOAD -->|"already reloaded once"| FATAL
    COI -->|yes| WGPU
    WGPU -->|no| FATAL
    WGPU -->|yes| OPFS
    OPFS -->|no| FATAL
    OPFS -->|yes| MEM
    MEM --> MEMFAIL
    MEMFAIL -->|"no (see risk register)"| FATAL
    MEMFAIL -->|yes| CANVAS --> WORKERS --> LAYOUT --> APP
```

```typescript
// platform/web/src/main.ts (abridged)
async function boot(): Promise<void> {
  if ("serviceWorker" in navigator) {
    await navigator.serviceWorker.register("/sw.ts", { type: "module" });
  }

  if (!crossOriginIsolated) {
    // First visit under SW-injected headers: reload once so the SW controls
    // the page. Guarded to prevent loops; real headers make this a no-op.
    if (!sessionStorage.getItem("coi-reload-attempted")) {
      sessionStorage.setItem("coi-reload-attempted", "1");
      await navigator.serviceWorker.ready;
      location.reload();
      return;
    }
    showFatalError("Cross-origin isolation is not active. Ensure the server sets COOP and COEP headers.");
    return;
  }

  if (!("gpu" in navigator)) {
    showFatalError("WebGPU is not available. Update your browser (WebGPU is Baseline since Jan 2026: Chrome/Edge 113+, Safari 26+, Firefox 141+; Firefox on Linux/Android is still rolling out).");
    return;
  }
  if (!("storage" in navigator) || !("getDirectory" in navigator.storage)) {
    showFatalError("Origin Private Filesystem (OPFS) is not available.");
    return;
  }

  // ONE memory. Guest RAM lives inside it (§4). No separate SABs.
  //
  // Corrected against the shipped API (Phase 0 implementation, verified
  // against both V8 and Emscripten's own -m64 (wasm64) glue output): the
  // descriptor key is `address: "i64"` with BigInt page counts, not
  // `index: "i64"` with Number page counts as earlier drafts of this
  // section had it. `index` is silently ignored as an unrecognized
  // property - the memory it produces is an ordinary 32-bit one, which
  // then throws RangeError the instant TOTAL_MEMORY_PAGES exceeds the
  // wasm32 cap of 65536 pages (4GiB), which it always does here.
  let memory: WebAssembly.Memory;
  try {
    memory = new WebAssembly.Memory({
      initial: TOTAL_MEMORY_PAGES,   // BigInt; ≈ 5.25GB in 64KB pages
      maximum: TOTAL_MEMORY_PAGES,   // fixed: views never detach
      shared:  true,
      address: "i64",                // memory64
    } as WebAssembly.MemoryDescriptor);
  } catch {
    showFatalError("Could not allocate emulator memory (~5.25GB). Your browser or device limits shared memory; use a native build.");
    return;
  }

  const canvas    = document.getElementById("game") as HTMLCanvasElement;
  const offscreen = canvas.transferControlToOffscreen();

  const cpuWorker = new Worker("workers/cpu.worker.ts", { type: "module" });
  const gpuWorker = new Worker("workers/gpu.worker.ts", { type: "module" });

  cpuWorker.postMessage({ type: "init", memory });
  // cpu.worker instantiates the core module with `memory`, calls
  // emulator_create() → layout_get(), and posts the layout back:
  const layout = await onceMessage<MemoryLayout>(cpuWorker, "layout");

  gpuWorker.postMessage({ type: "init", canvas: offscreen, memory, layout }, [offscreen]);

  const audioContext = new AudioContext({ sampleRate: 48000 }); // Switch-native rate (§14)
  await audioContext.audioWorklet.addModule("worklets/audio-output.worklet.ts");
  const node = new AudioWorkletNode(audioContext, "voland-audio-output", {
    processorOptions: { memory, audioRingBase: layout.audioRingBase },
  });
  node.connect(audioContext.destination);

  startInputWriter(memory, layout);  // §18: seqlock writes each rAF
  mountApp({ cpuWorker, gpuWorker, memory, layout });
}
```

Boot waits for the CPU worker without a time limit: it downloads the core and restores the saves before it reports the layout, and input, sound and wireless need that layout, so only its 'ready' or an error ends the wait (a log line says so after 10 s). The GPU worker is given up after 10 s (`src/worker-start.ts`). The one-reload guard for cross-origin isolation is cleared by every isolated boot, so a hard reload (which bypasses the service worker) gets its automatic reload again (`src/isolation-reload.ts`).

### Visibility handling

`requestAnimationFrame` stops in hidden tabs, freezing input writes; audio may keep pulling. Emulation **auto-pauses on `visibilitychange` to hidden** (a lifecycle postMessage to the CPU worker) and resumes on visible. This is the policy, written down so nobody "fixes" the frozen-input symptom instead.

A game that starts while the tab is hidden, or while a pause is still in force, is paused again as soon as the worker reports it running. A lost or stalled graphics device cannot come back in the same page: Resume and new loads are refused with a request to reload, while running out of graphics memory stays resumable (`src/guest-pause.ts`).

### Routing

Navigation API intercepts client-side navigation; the Service Worker serves `index.html` for all navigate requests (hard refresh at `/game/:titleId` works). Route table and `startViewTransition` wrapping as in v2:

```typescript
const routes = [
  { pattern: /^\/$/, view: "library" },
  { pattern: /^\/settings(\/(graphics|controls|audio))?\/?$/, view: "settings" },
  { pattern: /^\/game\/([0-9A-Fa-f]{16})\/?$/, view: "game", param: "titleId" },
  { pattern: /^\/game\/([0-9A-Fa-f]{16})\/(saves|mods)\/?$/, view: "game-sub", param: "titleId" },
  { pattern: /^\/compatibility\/?$/, view: "compatibility" },
] as const;
```

### Link parameters — prefill, never perform

Exactly two query parameters are recognized; both open the corresponding manual UI pre-filled, mutate nothing before the user acts, and label the prompt as externally linked with zero inherited trust:

- `?add-repo=<https-url>` — opens the §19 add-repository prompt ("Add to Voland" buttons on community sites).
- `?join=<room-code>` — opens the §20 room-join flow (multiplayer invite links). Codes are short-TTL rendezvous values; the param must never be reused for long-lived secrets (URLs leak via history and referrer).

Rules: **references only, never payloads** — no inline manifests, host lists, or base64 blobs (rejected at parse; untraceable inline data bypasses the repo accountability model). One pending link-prompt at a time. Params arriving during active emulation queue to the library view — a link never raises a consent prompt over gameplay. **Nothing else is URL-addressable, categorically:** servers, DNS overrides, CA trust, bridge approvals, and sync backends are reachable only through their entry-driven consent flows; a query param into those prompts is an attacker-composable deep link that prompt fatigue converts into approval. Auto-add with undo is prohibited — undo-framing is perform-then-ask.

### Worker message protocol — lifecycle only

Per §6, per-frame data (input, frames, audio, GPU commands) never travels over postMessage. What remains:

```typescript
// Main → CPU Worker
type MainToCPUMessage =
  | { type: "init";       memory: WebAssembly.Memory }
  | { type: "load-game";  file: File }   // see deviation note below
  | { type: "pause" } | { type: "resume" }
  | { type: "save-state"; slot: number } | { type: "load-state"; slot: number }
  | { type: "controller-connected";    index: number; profileId: string }
  | { type: "controller-disconnected"; index: number };

// CPU Worker → Main
type CPUToMainMessage =
  | { type: "layout";      layout: MemoryLayout }
  | { type: "fps";         value: number }
  | { type: "game-loaded"; titleId: string; entryPoint: bigint }
  | { type: "load-failed"; failure: { reason: "encrypted-input" | "unsupported-content"
                                            | "read-failed" | "internal"; message: string } }
  | { type: "error";       message: string }
  | { type: "halted" };

// Main → GPU Worker
type MainToGPUMessage =
  | { type: "init";   canvas: OffscreenCanvas; memory: WebAssembly.Memory; layout: MemoryLayout }
  | { type: "resize"; width: number; height: number };

// CPU Worker ↔ Compiler Worker (dedicated, §11: region granularity)
type CPUToCompilerMessage = {
  readonly requestId: number;
  readonly titleId:   string;
  readonly cacheKey:  string;      // hash(code bytes) + irBuildId + backendVersion
  readonly wasmBytes: Uint8Array;  // emitted region module bytes
};
type CompilerToCPUMessage =
  | { readonly requestId: number; readonly module: WebAssembly.Module }
  | { readonly requestId: number; readonly error: string };
```

**Deviation (2026-12-16): the page starts the core's threads.** Emscripten would start its pthreads from the CPU worker that loads the core. Chromium gives a worker's thread its higher priority (and macOS then the fast cores) only if the page started the worker, so the CPU worker sends `spawn-worker` (URL, name, `MessagePort`) and the page starts it and passes Emscripten's start and exit messages through the port. Nothing per-frame goes there. See docs/PARALLEL.md, "Fast host cores in the browser".

**Deviation (v3.28), game loading:** `load-game` carries a `File`, not `titleId + FileSystemFileHandle`. A `File` is what both the FSA path (`handle.getFile()` on the main thread) and the non-Chromium `<input type="file">` fallback (§15) produce, so the worker has one read path (`FileReaderSync` over `File.slice()`, backing the core's `Byte_Source`); and the title id is an output of parsing main.npdm, not something the main thread knows beforehand. Failures come back as `load-failed` with a user-actionable `reason` - not as `error`, which signals a dead worker - and `reason: "encrypted-input"` is §1.6's dumping-guide path. `game-loaded` reports `entryPoint` instead of a display `title`: the name lives in the Control NCA's NACP, which the loader does not read yet.

### Service Worker

Cache strategy (v3.61): network-first for the shell, `.wasm` and everything else same-origin, the cache serving only when the network fails; `/api/` network-only; `addCrossOriginIsolationHeaders()` applied to every served response. **Deviation, stated:** v2's cache-first `.wasm` is dropped - the core's URL is not content-hashed, so a cached `switch_core.wasm` outlived updates while the freshly fetched `switch_core.js` expected newer exports, and the CPU worker failed at init. Activation deletes every cache the current worker does not name (cache names carry a version), purging stale copies (e2e `sw-cache.spec.ts` seeds a stale core in the old cache and requires boot plus the purge; it fails on the old worker). Cache-first can return once the core is emitted under a content hash.

A cache write that fails (storage full) does not cost the page its answer: the network's response is served and the older copy is deleted, so offline use never mixes two versions.

### Progressive enhancement

Capability detection (`webGPU`, `opfs`, `crossOriginIsolated`, `showDirectoryPicker`, WebHID, WebNFC, wake lock, vibration) as in v2; hard requirements fail at boot, the rest degrade per-feature.

---

## 17. Native Platform Layers

All native platforms link the C core directly. No IPC between UI and core — function calls through the backend vtables. On native, §4's linear memory is one large anonymous mapping; the layout code is identical.

### Platform matrix

| Platform | UI | Renderer | Audio | JIT path | Distribution |
|---|---|---|---|---|---|
| Web | Solid.js | WebGPU | AudioWorklet (§14) | WASM bytecode | URL / PWA |
| iOS / iPadOS | SwiftUI | WebGPU-native (Dawn→Metal) | CoreAudio | needs `dynamic-codesigning` | Sideload (AltStore) |
| tvOS / visionOS | SwiftUI (+focus / RealityKit) | WebGPU-native (Dawn→Metal) / CompositorServices | CoreAudio | same as iOS | Sideload |
| Android / Android TV | Jetpack Compose | WebGPU-native (Dawn→Vulkan); Vulkan tier 2 | AAudio | mmap + mprotect | APK sideload |
| macOS | SwiftUI | WebGPU-native (Dawn→Metal) | CoreAudio | mmap + mprotect | Direct download, notarised |
| Windows | Qt over voland-cli core | WebGPU-native (Dawn→D3D12); Vulkan tier 2 | WASAPI | VirtualAlloc | Direct download |
| Linux | Qt over voland-cli core | WebGPU-native (Dawn→Vulkan); Vulkan tier 2 | PipeWire | mmap + mprotect | Direct download |

**Desktop UI is Qt, deliberately.** WinUI 3 + GTK would replace one codebase with two (and add C++/WinRT) for zero functional gain — and Voland already carries SwiftUI, Compose, and Solid.js. UI count is a **security variable**: every toolkit reimplements the §19/§20 consent flows, whose wording and structure are load-bearing. All UI implementations render those screens from a normative spec, `docs/CONSENT_FLOWS.md` — toolkit divergence in consent language is a review rejection.

### UI strategy: share logic, not pixels

The four UI codebases are already family-level abstractions — SwiftUI (5 Apple targets), Compose (Android + TV), Qt (Windows/Linux), Solid (web): four codebases, ten targets. Cross-platform toolkits don't beat that arithmetic here, and proposals get redirected to this section:

- **React Native**: RN-Windows/macOS in maintenance limbo, tvOS a community fork, no Linux, and react-native-web would rebuild the flagship PWA on RN's weakest target. SwiftUI and Solid survive anyway → merges ~1 codebase, adds a JS runtime and Metro/bridge tooling to every native build.
- **Flutter**: canvas-rendered web (disqualifying for the primary PWA), no tvOS/visionOS, weak D-pad focus — the entire interaction model of the living-room targets — plus Dart in the stack.
- **A bespoke abstractor**: a UI framework project inside an emulator project, serving a thin chrome (library grid, settings, mod manager, consent dialogs). No.
- Under *any* abstractor, the hard seams stay per-platform native: render-surface embedding (Dawn swapchain), input latency path, file access. Toolkits abstract the chrome and complicate the seams.

What actually kills duplication:

1. **Settings are a schema, not screens** — one declarative definition (keys, types, ranges, dependencies, per-platform visibility) rendered by a generic form renderer per toolkit: written once + four thin renderers.
2. **Consent flows are state machines in CONSENT_FLOWS.md** — states, mandatory displayed fields, transition guards — with conformance tests per UI, converting "divergence is a review rejection" from reviewer vigilance into a CI check.
3. **Models live in the core**; toolkits render state, never own it.

One consolidation has defensible arithmetic and is the named Phase 8 revisit option if Qt friction materializes: **Compose Multiplatform** — already in the stack, CMP iOS stable, Compose Desktop retires Qt (→ three codebases) at the price of a bundled JVM on desktop. Not adopted now; recorded so the next toolkit proposal is compared against the one that could actually merge more than it adds.

### voland-cli: the first desktop artifact

The desktop core ships first as a CLI with **zero Qt dependency** — because the test infrastructure requires it, not as a convenience: Phase 3/4 golden-image tests and interpreter-vs-JIT differential runs need a headless runner (offscreen render-to-texture via Dawn, hash, exit code). Subcommands: `run` (headless or windowed), `verify-dump` (hash-check decrypted input without booting), `ptc-precompile`, `cache` (inspect/evict), `save-export`/`save-import`. CI links voland-cli, never a GUI toolkit. The Phase 8 Qt app is a frontend over the same core — by then battle-tested by every CI run since Phase 3 — and the CLI doubles as the integration point for launcher frontends (EmulationStation-class).

`run --play FILE` plays a game without a page or a GPU (`platform/cli/play.h`). The file is read as it grows, one command a line: `press A+B MS`, `stick X Y MS`, `rstick X Y MS`, `wait MS`, `shot FILE`, `text TEXT` (the answer to every software keyboard from there on), `skip N`, `saves DIR`, `quit`. Times are the guest's own clock, and while no command is left no slice runs, so whoever writes the file can look at a picture before the next step; twenty minutes without a new line end the run (exit code 6), so that a forgotten one does not keep its memory. Every command is answered on stderr with `done`, `FAILED` or `REFUSED`. The pictures are the software renderer's: they show how far a game gets, not that the WebGPU path draws the same.

**Xbox is demoted from the committed matrix to exploratory.** Three reasons, each sufficient: Dev-Mode sideloaded apps are memory-capped on older hardware well below Voland's ~5GB working set (must be re-verified against current caps per console generation before any commitment); the WinUI 2 / UWP stack is deprecated; and it competes for effort with platforms that reach more users. Two more make it categorical: JIT is Dev-Mode-only (retail UWP bans dynamic code generation, so distribution is a null set), and even the browser path fails — Edge on Xbox lives under the same memory regime, so the boot-time ~5.25GB allocation is refused at step one. **The exit condition is platform convergence, not porting effort:** if Microsoft's Windows/Xbox convergence direction ships consoles that run Windows applications, the Windows build works there unmodified and this row resurrects for free. Until then, no Xbox-specific code is written.

### iOS JIT entitlement

Without `dynamic-codesigning` (sideload-only), dynamic `WebAssembly.compile()` is throttled and performance is interpreter-level. Apple can revoke the path by policy — §28.

```xml
<!-- ios/Entitlements.plist, sideload build only -->
<key>dynamic-codesigning</key>
<true/>
```

---

## 18. Input Handling

### Transport: seqlock region in linear memory, not postMessage

v2 forwarded gamepad state via postMessage every rAF: per-frame allocation, a task-queue hop of latency, and dead input in throttled tabs. Replaced by direct shared-memory writes:

```
INPUT_REGION_BASE: per controller slot (×8):
  +0    sequence counter (u32, atomic)   // seqlock
  +4    buttons bitmask  (u32)
  +8    axes             (8 × i16)
  +24   flags            (u32: connected, profile id)
then the touch block (v3.55), same seqlock:
  +0    sequence (u32, atomic)
  +4    count    (u32, 0..2)
  +8    points   (2 × {u16 x, u16 y}, 1280x720 screen space)
  +16   press ids (2 × u32, one per point: the writer's count of presses, unchanged while that finger is down)
```

- **Main thread (writer), each rAF:** bump sequence to odd → write payload → bump to even (release ordering).
- **CPU Worker `hid:` service (reader), at guest HID poll rate:** read sequence (acquire); if odd, or changed across the payload read, retry. No torn reads, no waiting, no allocation.
- Connect/disconnect/profile changes go over postMessage (lifecycle events, §16).

Hidden-tab behavior is covered by the auto-pause policy in §16.

**Slot layout, made exact (v3.30, `core/common/input_region.h`):** `u32 sequence @0`, `u32 buttons @4`, `i16 axes[8] @8` (LX, LY, RX, RY, then 4 reserved for motion; ±32767, +Y up), `u32 flags @24` (bit 0 connected, bits 8–15 device kind, bits 16–31 profile id), `u32 reserved @28`. **Buttons use Horizon's HidNpadButton bit order** (libnx `hid.h`) so the hid: writer copies them unchanged; bits 16–23 (stick pseudo-buttons) are not transported - hid: derives them from the axes; Home/Capture ride in bits 28/29 and are masked out of npad state (the page itself acts on Capture, §12). The A↔B / X↔Y remap below happens once, in the platform writer. The reader makes at most 4 attempts and leaves the caller's previous state on failure. `tests/data/input_region_vectors.txt` pins the C and TypeScript writers to the same bytes; a two-thread stress test (200k writes) checks the reader never returns a torn state. Slot policy on web: slot N is `navigator.getGamepads()[N]`; the keyboard drives slot 0 while no pad holds it, connected from the start. With "Keyboard is an extra player" (`src/input/keyboard-player-setting.ts`, off by default, read every frame) it drives the first slot without a pad instead (and keeps it for 15 s when a lower pad drops out, so a sleeping pad does not hand its player to the keyboard), and the mouse's motion goes to that slot: two people with one gamepad. Default keyboard profile: Z/X/C/V = A/B/X/Y, E/U = L/R, Q/O = ZL/ZR, -/= = Minus/Plus, arrows = D-pad, WASD / IJKL = sticks, F/N = stick clicks.

### Sources

```mermaid
flowchart LR
    GP["Gamepad API"]
    KB["Keyboard / pointer"]
    HID["WebHID (Joy-Con,<br/>Pro Controller)"]
    NFC["WebNFC (physical amiibo,<br/>Chrome Android only)"]
    MAIN["Main thread"]
    REGION["Input region<br/>(seqlock, linear memory)"]
    CPU["CPU Worker: hid:/nfc: HLE"]

    GP --> MAIN
    KB --> MAIN
    HID --> MAIN
    NFC --> MAIN
    MAIN --> REGION --> CPU
```

### Controller mapping

Switch A/B and X/Y are swapped relative to the Standard Gamepad (Xbox) layout:

```typescript
const STANDARD_MAPPING: ControllerProfile = {
  name: "Standard",
  buttonMap: [
    1, 0,   // A↔B
    3, 2,   // X↔Y
    4, 5, 6, 7,      // L R ZL ZR
    8, 9, 10, 11,    // Minus Plus LStick RStick
    12, 13, 14, 15,  // D-pad
    16,              // Home
  ],
};

// Pro Controller via WebHID: 1:1, no remap
const PRO_CONTROLLER_HID: ControllerProfile = {
  name: "Switch Pro Controller", vendorId: 0x057E, productId: 0x2009,
  buttonMap: Array.from({ length: 32 }, (_, i) => i),
};
```

**Player remapping (v3.74, `src/input/bindings.ts`):** the tables above are the defaults. The controls panel rebinds any Switch control to another keyboard key (sticks as four digital directions) or standard-gamepad button; a key or button moves off whatever control it held before. Bindings are a per-browser convenience in `localStorage` (`input/bindings-store.ts`, sanitized on load, defaults when storage is blocked) and the input loop reads them every frame, so changes apply mid-game. Gamepad sticks stay analog and are not remapped.

WebHID Joy-Con access (filters for 0x057E/0x2006–0x2009) and HD Rumble report forwarding as in v2 — progressive enhancement, Chrome-only, skipped silently elsewhere.

**npad style negotiation:** games request style sets per slot (single-Joy-Con horizontal, dual, pro, handheld); the hid shared-memory writer (§12) honors the requested style, including the button/axis remap horizontal single-Joy-Con implies. Designed in now — a retrofit touches every mapping table.

---

## 19. Mod System

### LayeredFS

```mermaid
flowchart TD
    REQ["Game requests<br/>/romfs/actor/Link.bfres"]
    M_A["OPFS: /mods/{titleId}/mod-a/..."]
    M_B["OPFS: /mods/{titleId}/mod-b/..."]
    BASE["Base game RomFS"]
    RET["Return file"]

    REQ -->|priority 1| M_A
    M_A -->|miss| M_B
    M_B -->|miss| BASE
    M_A -->|hit| RET
    M_B -->|hit| RET
    BASE --> RET
```

```typescript
interface ModMetadata {
  readonly id: string; readonly titleId: string;
  readonly name: string; readonly version: string;
  readonly enabled: boolean;
  readonly priority: number;      // lower = higher
  readonly sizeBytes: number; readonly installedAt: number;
  readonly source: "opfs" | "filesystem-handle";
  readonly sourceRepo?: string;   // repo URL if installed from a repository (below)
  readonly targetGameVersions?: readonly string[]; // title versions this mod targets
}
```

### Mod repositories (add-a-repo model)

Users add repositories by URL — a manifest-driven install/update mechanism modeled on Home Assistant add-on repos. Three constraints define it; each is a hard rule, not a v1 deferral.

**Voland ships zero repos.** No default repo, no featured/curated list, no built-in directory, no Voland-run index. Switch mod repos are saturated with Nintendo-derived assets; a default or curated repo makes Voland a distributor of that content — the §1.6 pattern. Voland ships only the *mechanism* (URL field + manifest spec), exactly the posture of the §20 DNS hook. The HA analogy breaks precisely here: HA can ship a default repo because automation containers aren't third-party IP.

**Guest-side content only; no host-side code — categorically.** The mod *type* is the security boundary:

- **Permitted (guest-side data):** RomFS/exefs replacements, IPS/pchtxt patches, and even executable *guest* code (NRO-style mods). To the host it is all data; it executes inside the emulated ARM sandbox. Worst case is whatever that title's HLE surface allows — its saves, its LDN traffic during a session — the user's informed choice, stated at its actual ceiling rather than a comfortable subset. Untrusted input to the LayeredFS/loader parsers, same as a locally-installed mod.
- **Excluded (host-side code):** no JS plugins, no wasm plugins, no UI extensions, no theme scripts. Host-side plugin code would run in the origin holding OPFS saves, persistent FS handles, and (§15) the user's cloud-storage OAuth tokens — one malicious repo entry = account-scoped compromise. There is no host sandbox for mods and none will be built; this is not deferred, it is excluded. (HA runs arbitrary add-on code *because* it has container isolation Voland's page context does not.)

**Repos must be CORS-enabled** (`Access-Control-Allow-Origin: *`) — required for CORS-mode fetch under the page's COEP (§16). GitHub raw/Pages/releases satisfy this and are where these repos live. **No Voland CORS proxy will ever be added**: a proxy relaying mod fetches is Voland distributing the content it carries (§1.6). A repo that isn't CORS-enabled is the repo's bug, surfaced to the user as such.

Manifest and flow:

```typescript
// repository.json at the repo root; entries keyed by titleId
interface ModRepositoryManifest {
  readonly schemaVersion: 2;   // v2 adds `servers`; v1 clients ignore it
  readonly name: string;
  readonly entries: readonly {
    readonly titleId: string;
    readonly modId: string;
    readonly name: string;
    readonly version: string;                       // semver; drives updates
    readonly type: "romfs" | "exefs-patch" | "cheats" | "guest-nro"; // NO host-code types
    readonly targetGameVersions: readonly string[]; // title versions supported
    readonly buildId?: string;   // REQUIRED for exefs-patch and cheats: NSO build ID
                                 // (Atmosphere convention). Version strings don't map
                                 // reliably to builds; buildId is authoritative.
    readonly artifactUrl: string;                   // .zip/.7z, same CORS rule
    readonly sha256: string;                        // mandatory, verified pre-extract
    readonly sizeBytes: number;
  }[];
}
```

- **Install:** fetch artifact → verify SHA-256 (reject on mismatch) → extract to OPFS → register with `sourceRepo` provenance. Trust root is the repo URL over HTTPS + the per-artifact hash; no signing/PKI in v1 (community-repo key management is complexity nobody operates correctly).
- **Update:** refetch manifest, compare versions in the ModManager, show available updates. `targetGameVersions` gates visibility so a title update doesn't silently enable a now-broken mod — the mismatch is shown, not hidden.
- **Matching:** for `exefs-patch` and `cheats`, the loaded NSO's build ID (extracted at §12 bootstrap) is the authoritative match; `targetGameVersions` is advisory display metadata. A buildId mismatch disables the entry with a visible reason — mis-applied executable patches are crash generators, never applied on version-string faith.
- **Repo list** lives in IndexedDB settings; adding/removing a repo never touches installed mods.

### Server directory entries (schemaVersion 2)

Repos may also advertise servers. **A server entry is a directory listing, not a distribution** — mods are static and hash-verifiable; servers are live infrastructure whose behavior no manifest can attest. Capabilities are claims. The rules that keep this from becoming a trust-laundering machine:

1. **Zero conveyed trust.** Advertised servers render as untrusted third-party infrastructure; repo provenance is shown, never framed as endorsement. Adding a repo connects to nothing; using an advertised server is a separate explicit action — with a first-use disclosure stating what that capability exposes: `signalling` learns your IP, the title, and session metadata, and joining public rooms delivers strangers' LDN packets to your *guest* (the accepted sandbox — identical to local wireless with a stranger); `turn` relays see DTLS ciphertext only; `game-server` gets the full §20 consent flow.
2. **Never save-sync.** Repo entries may advertise `signalling` / `turn` / `game-server`; the §15 save-sync backend list never auto-populates from repos. Saves go only where the user deliberately typed — data-gravity bright line.
3. **`game-server` entries feed the §20 hook** through the per-title consent flow defined there; the entry carries the titleIds, host overrides, and CA (by SHA-256 + URL) that flow presents.
4. **Verified where possible:** capabilities with a handshake (companion API version, TURN allocation probe) are checked at add-time; everything else displays as *unverified claim*.
5. **Transport honesty:** entries carry `transports`; the web client filters to browser-reachable ones (see §20 — raw TCP/UDP game servers are unreachable from a browser without a server-side WS/WebTransport bridge). Entries without a web transport show as native-only, not as silent failures.
6. **Third-party bridges are listable, destination-scoped, never Voland's.** A `bridge` entry is a third-party relay making native-only servers web-reachable — the TURN precedent generalized. Mandatory constraint: `bridgeFor` declares exact destination hosts, **no wildcards, client-enforced** — a scoped relay is game-server-adjacent infrastructure; an open proxy is refused at parse time. Composition is automatic: any `game-server` entry whose endpoints fall inside a bridge's allowlist can use it.
   **Destination approval is default-deny and need-driven.** Routed set = `bridgeFor` ∩ user-approved hosts, client-enforced. The approval unit is the **(title, game-server, bridge) triple**: consenting to a game-server entry that needs a bridge auto-computes the intersection of that server's endpoints with the bridge's allowlist and presents exactly those hosts, individually listed — never more hosts than the chosen server uses, so a 500-host bridge never produces a 500-checkbox prompt. Approval writes one record into the title's §20 override set (same provenance/toggle/revert machinery; no second approval store). Manual per-host approval exists as the advanced path when no game-server entry drives it. **Domain grouping is display-only collapse — group-level approval toggles are prohibited**: one click on "*.example.net (487 hosts)" is wildcard consent in a costume, laundering exactly what the parse-time rule refuses.
   Consent names **both** operators (bridge and server), and states plaintext honestly: TLS guest traffic (`ssl:` to a CA-pinned server) transits the bridge as ciphertext; plain-socket protocols are readable and modifiable by the bridge operator. Blast radius remains gameplay data only (never-connect rule: no real credentials exist in the guest). Voland still operates and recommends no relay, ever.

```typescript
readonly servers?: readonly {
  readonly serverId: string;
  readonly name: string;
  readonly capabilities: readonly ("signalling" | "turn" | "game-server" | "bridge")[];
  // "turn" implies ephemeral credential vending via the companion API at
  // `endpoints` (apiVersion handshake). Static TURN credentials are not
  // expressible in this schema — public creds in a public manifest are
  // relay-abuse fuel.
  readonly endpoints: readonly string[];
  readonly transports: readonly ("tcp-udp" | "websocket-bridge" | "webtransport")[];
  readonly apiVersion?: string;              // companion handshake target
  readonly titleIds?: readonly string[];     // game-server: scoped titles
  readonly hostOverrides?: readonly string[];// game-server: hostnames to redirect
  readonly ca?: { readonly sha256: string; readonly url: string }; // guest ssl: store ONLY
  readonly bridgeFor?: readonly {            // REQUIRED for "bridge"; NO wildcards —
    readonly host: string;                   // exact hostnames, enforced client-side.
    readonly ports?: readonly number[];      // omitted = any port on that host
  }[];
  readonly contact?: string;
}[];
```

### Archive extraction (client-side, no server)

| Format | Library |
|---|---|
| `.zip` | own reader (`workers/mod-store.ts`; stored / deflate via the browser's `DecompressionStream`) |
| `.7z` | own reader (`workers/sevenzip.ts`; Copy / LZMA / LZMA2, BCJ x86 / ARM64; no encryption) |
| `.rar` | not supported (unpack first) |

Extract to OPFS on install. Large packs (>500MB) stay as Filesystem Access handles and are read directly — never copied.

---

## 20. Multiplayer & Companion Server

The Switch has three multiplayer surfaces. They hit different service layers; conflating them is how emulators end up with half-working co-op.

1. **Same-console** (up to 4 players, one instance — split Joy-Con, passed controllers). Not networking at all: `hid:` multi-npad + the **controller applet** ("Change Grip/Order" player-select — a blocking library applet, §12 stub map) + npad **style negotiation** (§18). Input plumbing lands Phase 4; the applet overlay lands with the Phase 6 stub tier — until then, titles that mandate the applet can't start player 2.
2. **Local wireless (LDN)** — the `ldn:` service, tunneled peer-to-peer over WebRTC. The subsections below.
3. **Internet play** — split into three honestly distinct cases:
   - **Distant local-wireless** (the RyuLDN pattern): playing a title's *local-wireless mode* with far-away people is not a new subsystem — same `ldn:` service, same WebRTC relay, remote room code via companion-server signalling. This is what "online multiplayer in an emulator" has always actually meant. It does **not** unlock titles' NSO online modes — Animal Crossing's internet visits, Splatoon's online lobbies, and anything else Nintendo-stack-gated stay dead; the game must have a local-wireless mode.
   - **LAN mode** (MK8DX/Splatoon-class explicit LAN modes): plain `bsd:` sockets, no Nintendo backend — implementable, see the LAN-mode subsection below.
   - **Nintendo's online stack** (NPLN/Pia sessions, NSO auth, `friends:`): stays stubbed (§1.5 non-goal), **and — hard rule — Voland never connects to Nintendo's real servers** for any purpose: it requires real account credentials, violates ToS, exposes users to account/console bans, and re-enters the posture §1.6 exists to avoid. Voland ships zero Nintendo endpoints. `nifm` reports connectivity per the §12 stub map; NSO-gated modes fail honestly.

### Local wireless (LDN) transport

WebRTC DataChannel with unreliable transport (UDP semantics) matching the Switch LDN latency profile.

**Who runs the signalling server:** earlier revisions showed a signalling server without saying who operates it — an unresolved contradiction with §1.6's no-servers posture. Resolved: signalling is a function of the **user-hosted companion server** below. Voland runs no instance.

```mermaid
sequenceDiagram
    participant A as Player A (host)
    participant S as Signalling Server
    participant B as Player B (guest)

    A->>S: POST /rooms { titleId }
    S-->>A: { roomCode: "ABC123" }
    B->>S: POST /rooms/ABC123/join
    Note over A,B: offer/answer + ICE via signalling
    A<<->>B: P2P DataChannel established
    Note over S: signalling out of path
    A<<->>B: LDN packets over DataChannel
```

The `ldn:` service (`core/hle/services/network/ldn.c`) only forms the network: the title opens an access point or a station, creates or joins a network and reads its node list and its own address. Game traffic then goes over ordinary `bsd:` UDP sockets bound to that network's address (observed 2026-12-04: Mario Kart 8 Deluxe calls CreateNetwork, GetIpv4Address, then Socket(AF_INET, SOCK_DGRAM, UDP)). **Deviation from the first design**, which intercepted packets inside `ldn:`: the packets are intercepted at the socket layer, for sockets on the LDN network, and carried over the DataChannel; the game never knows it isn't on local WiFi. The consoles' own messages (advertise, join, node list, reject, leave, and the datagrams) are `core/hle/services/network/ldn_net.h`'s; a station's Connect cannot wait for the host's answer (nothing in HLE blocks), so it takes the lowest node free in the host's latest advertisement and the host's node list confirms it or a reject drops it. Messages cross between the core and the page through the layout's network region (a ring each way, `net_ring.h`); arriving ones are applied - and the ldn state event signalled - from socket calls and the emulator's device updates as well as from ldn: calls, since a host waits on that event. A console's broadcasts reach the other consoles only, never its own sockets (with them, Mario Kart 8 Deluxe's host dropped its guest). Tabs of one browser find each other over a BroadcastChannel (`?wireless=ROOM`, `platform/web/src/net/wireless.ts`). Across machines, before any companion server: the **Play together** tab exchanges codes the players pass each other themselves (the host's invitation per player, the player's reply; each a deflated session description with its ICE candidates), the host relays between its guests (a star), and the tab states the first-use disclosure for this capability - the other player learns your IP addresses and their game's wireless messages reach yours. STUN and TURN servers are the player's own setting, empty by default (P2P on reachable addresses only). With a companion server, a room code replaces the codes: `companion/server.mjs` implements the signalling part (docs/COMPANION_API.md v1: rooms, a message relay with long polling, an optional bearer token). **Deviation:** its rooms live in memory, not SQLite - signalling state is ephemeral; SQLite comes with save sync. The one-command cert utility is `companion/cert.mjs` (DER built and signed with node:crypto, ECDSA P-256): the CA signs one server certificate (397 days, under Apple's 825-day cap for user-trusted CAs) and its key is discarded, and its critical name constraints admit only the given names - a CA a player trusts cannot vouch for anything else; `server.mjs --cert --key` serves HTTPS. Symmetric NAT breaks P2P; users can configure their own TURN server (recommended: Coturn) in Settings — default is P2P-only. CreateNetworkPrivate / ConnectPrivate carry a group on when its host leaves: the new host keeps the session id the others look for. **Limitation:** a console searches for the new host for a while inside ConnectPrivate and keeps every address; here the call answers from what was heard so far, and addresses are given anew. Known limitation: WebRTC timing differs from WiFi LDN; frame-perfect fighting games may behave differently (§28).

When a link in a room (companion server or `?wireless=ROOM`) fails, both sides repeat their hello every 3 s until they are connected again; a reconnect that has not opened after about 15 s starts over, and a hello never disturbs a link that is open.

### The companion server (`companion/`, user-hosted, optional)

A single Node.js process + SQLite, configured in Settings by URL + user-generated bearer token. No accounts, no default URL, no telemetry. For most users the cloud-provider sync backends (§15) cover save continuity with zero infrastructure; the companion server exists for the functions no third-party provider can host, plus a self-sovereign sync option:

1. **LDN signalling + room codes** — the §20 flow above. Session metadata only.
2. **Save sync backend** — one `SaveSyncBackend` implementation among several (§15); same revision/conflict model.
3. **TURN pairing** — hands the client credentials for a coturn the user also self-hosts.
4. **WebSocket presence channel** — reserved; where an npns-lite would live if a friends/rooms layer ever exists. npns stays stubbed until then.

**Data rule (§1.6):** user-owned data only — saves, room codes, session metadata. No game files, no caches, no bcat payloads, ever.

**Web-platform requirements the server template MUST satisfy** (each is opaque breakage for self-hosters otherwise):

- `Cross-Origin-Resource-Policy: cross-origin` + standard CORS on every response — Voland pages run COEP `require-corp` and silently reject responses without it.
- TLS or localhost — the PWA is HTTPS; plain `http://LAN-IP` is mixed content, blocked outright (and PNA preflights presuppose a connection the mixed-content block never allows to start). The server bundles a **one-command cert utility** — generates CA + server cert for the LAN address, prints per-OS/per-browser trust-installation steps — because raw-LAN-IP self-hosters (NAS, secondary PC) are the common case, and a documented flow they must assemble themselves is a step most won't complete. Users self-hosting the PWA can co-host.
- `Access-Control-Allow-Private-Network: true` on preflights — Chromium's Private Network Access gate for public-page→LAN-address requests.

The emulator↔server protocol is versioned in `docs/COMPANION_API.md`; server responses are untrusted input (parsed defensively, never executable, never auto-applied configuration).

### LAN mode (surface 3, implementable subset)

Titles with explicit LAN modes speak plain BSD sockets. The `bsd:` HLE gets a pluggable transport:

- **Native:** guest sockets map to real OS sockets — LAN mode works against other Voland instances (or real consoles) on the network.
- **Web:** guest sockets tunnel over the surface-2 WebRTC room (same signalling, same mesh). TCP → a reliable-ordered DataChannel per connection; UDP → the unreliable channel. The non-obvious piece: LAN discovery is **UDP broadcast**, emulated as fan-out to every room peer.

### Community-server hook (hook, not feature)

The established mechanism for third-party server reimplementations is DNS redirection: `sfdnsres` **host-override sets** plus an `ssl:` service that can accept user-imported trusted CAs. Voland specifies the hook and ships **no overrides, no endpoints, no bundled CAs**; per-game community-server support remains a non-goal. The hook exists so advanced users aren't architecturally locked out — and so nobody is tempted to hardcode the alternative.

Mechanics, tightened now that §19 server entries can feed this hook:

- **Overrides are per-title sets, not a global table** — bound to titleIds, active only while that title runs, provenance-tracked (`sourceRepo` or "manual"), one toggle to disable, one action to remove. A global override table was always the worse design.
- **Consent flow states exactly what changes:** "route these N hostnames for title X to host Y; trust CA Z *inside the emulated console only*; active while X runs" — and when a bridge carries the connection, the same prompt names the bridge operator and lists the exact approved destination hosts (the (title, server, bridge) approval unit, §19 rule 6). The fetched CA bytes are verified against the manifest's SHA-256 **before** the consent prompt renders — hard reject on mismatch; the hash in the manifest is what the user consents to, not whatever the URL currently serves. CA trust lands in the emulated `ssl:` store exclusively — never the host trust store; blast radius is that title's guest traffic, which contains no real Nintendo credentials because the never-connect rule means the guest never holds NSO tokens.
- **Web transport reality:** browsers cannot open raw TCP/UDP, so a community game server is unreachable from web Voland unless the server terminates a WebSocket/WebTransport bridge. The `bsd:` pluggable transport gains a third backend (WS/WebTransport bridge) alongside OS sockets and the LAN-mode WebRTC tunnel; §19 entries declare `transports` and the web client filters accordingly. Servers that want web users run the bridge themselves, **or** a repo-listed third-party scoped bridge (§19 rule 6) covers them — either way the bridge is someone's infrastructure, never Voland's; native Voland connects directly.
- **Fail-closed egress — the load-bearing rule.** The guest has no general internet; enabling a server entry must not create it. The internet-capable `bsd:` backends are reachable **only** for destinations resolved through the active entry's `hostOverrides` — default-deny, the entry is the sole allow. Non-overridden hostnames (Nintendo's included) fail resolution; nothing falls through to real Nintendo servers, and the entry's pinned CA is consequently only ever exercised against hosts the entry already names.
- **Re-consent on change.** A repo update that alters an entry's `endpoints`, `hostOverrides`, or `ca` deactivates it and re-prompts with a diff of exactly what changed. Consent is to a specific routing configuration, not to an operator in perpetuity.

**Title-specific UGC sharing (design/creator IDs, dream addresses, level codes, plaza posts) — canonical answer:** not implementable in Voland, structurally. These IDs are keys into Nintendo's databases, assigned server-side — interop with real codes requires querying Nintendo's servers (hard rule above). A Voland-namespace equivalent would pass the §1.6 data rule (the content is user-created) but has no delivery path: making the in-game UI consume it means per-title server-protocol reimplementation (this section's named non-goal), and emulator-side save injection means implementing Nintendo's save-encryption schemes in-repo (§1.6 — the game's own code does its save crypto inside the emulator; Voland never does). What's coverable is already covered: save sync moves your own UGC across your devices; LDN visits show it live; and if a community project ever reimplements a title's portal protocol, this hook is how users reach it with zero per-game code in Voland. Proposals in this category get redirected here.

---

## 21. Amiibo

Virtual amiibo: `.bin` files in OPFS injected into the `nfc:` HLE service, or generated from the public amiibo API. Physical amiibo: WebNFC scan on Chrome Android only, progressive enhancement, file picker fallback everywhere else.

*Landed 2026-12-19 (deviation, stated):* `nfp:user`/`nfp:sys` (`hle/services/nfp`) model one virtual reader. The page's Controls tab puts a figure's tag dump on it (`emulator_amiibo_tap`; a file picker; the dump itself is never stored) and takes it off. Voland reads only the dump's plain bytes - the UID and the figure id at 0x54, which are all GetTagInfo and GetModelInfo report - and decrypts nothing (§1.6): a game's application area is kept by Voland in plain form, per UID. Each area a game writes leaves the core as a 0x100-byte record (`emulator_amiibo_area`, a seqlock the worker polls every second) that the page stores in OPFS (`amiibo-areas/<UID>.area`) and hands back with that figure's next tap, where the higher write counter wins. Not done: generating figures from the amiibo API (an outside service), WebNFC, putting the area back into an exported dump. In Super Mario Odyssey (New Donk City, holding Right on the D-pad) the game's amiibo prompt opens, takes the figure, and a Mario figure makes Mario invincible; Mario Kart 8 Deluxe's Mii Suits screen hands out the figure's suit (Mario, Link) and turns down one it has none for (Midna & Wolf Link). ModelInfo keeps the tag's own byte order for the character id (byte-swapped, Link's figure gave the Luigi suit). Registration (owner, nickname) is in the tag's encrypted part, so every figure reports as registered to the console user's Mii under the dump's file name (ten characters), registered today: Super Smash Bros. Ultimate then makes a figure player from it (owner Player, nickname from the file, colour, level 1); unregistered, it asked for the amiibo settings applet and refused. Its figure player fought (level 1 to 6 in one match), was written back, and after a reboot the same figure came back as that figure player. Breath of the Wild's amiibo rune works: with the story flag that unlocks it (IsGet_Obj_AmiiboItem, kept in each slot's caption.sav, not game_data.sav) and the option on, the rune asks for a figure and Wolf Link's summons Wolf Link, who follows Link.

```mermaid
flowchart TD
    GAME["Game requests tag scan"] --> HLE["nfc: HLE"]
    HLE --> INJ{"injected tag data?"}
    INJ -->|yes| RES["return tag data"]
    INJ -->|no| PHYS{"WebNFC scan?"}
    PHYS -->|"success (Chrome Android)"| RES
    PHYS -->|"unavailable / cancelled"| EMPTY["return 'no tag'"]
```

---

## 22. Companion App

Lightweight phone/watch app talking to the running emulator via local WebSocket (mDNS-discoverable).

| Feature | watchOS | Phone | iPad |
|---|---|---|---|
| Status / FPS | ✓ | ✓ | ✓ |
| Remote controller input | limited | ✓ | ✓ |
| Save state management | — | ✓ | ✓ |
| Secondary display (touchscreen region) | — | ✓ | ✓ |
| Screenshot gallery / mod management | — | ✓ | ✓ |

The secondary-display feature streams the framebuffer region the Switch would render to its touchscreen.

---

## 23. Developer Tooling

### Trace buffer

Lives in linear memory at `layout.traceBufferBase` (§4).

```c
// core/common/log.h — 24 bytes/event
typedef struct __attribute__((packed)) Trace_Event {
  uint64_t timestamp_ns;
  uint32_t event_type;    // TRACE_SVC, TRACE_GPU_CMD, TRACE_AUDIO_UNDERRUN, ...
  uint32_t thread_id;
  uint32_t payload[2];
} Trace_Event;

#define TRACE_BUFFER_CAPACITY 65536
// +0: write index (Int32, atomic fetch_add — the buffer is MULTI-WRITER TODAY:
//     CPU worker C and GPU worker TS both emit. Slot reservation must be an
//     atomic RMW; load-then-store lets two writers claim one slot. Torn reads
//     of an in-flight event are acceptable for diagnostics; lost events are not.)
// +4: pad  +8: Trace_Event array (ring: slot = fetch_add(1) % capacity)

void trace_emit(uint32_t event_type, uint32_t thread_id,
                uint32_t payload0, uint32_t payload1);
```

### Public interface for the Chrome extension

```typescript
// Exposed at boot: the memory object plus offsets (no separate SABs, §4)
window.__VOLAND_MEMORY__ = memory;                 // WebAssembly.Memory
window.__VOLAND_TRACE_METADATA__ = {
  version: 1, eventSizeBytes: 24, capacityEvents: 65536,
  traceBufferBase: layout.traceBufferBase,
  writeIndexOffset: 0, eventsOffset: 8,
  breakpointRegionBase: layout.breakpointRegionBase,
};
```

**Extension implementation note:** MV3 content scripts run in an isolated world and cannot see page globals. The extension must inject a main-world script (`world: "MAIN"` in its content-script registration) to read `window.__VOLAND_MEMORY__`. One sentence that saves a contributor a day.

The extension reads the trace buffer out-of-process directly from shared memory — zero overhead on the emulator during profiling.

### Hot-reload HLE (development builds only)

Debug Emscripten builds link the core as `MAIN_MODULE=1` with each HLE service as a `SIDE_MODULE=1`, allowing a single service to be recompiled and hot-swapped into a running tab without losing game state. Production builds are statically linked.

---

## 24. Build System

### CMake options

```cmake
option(CPU_BACKEND   "noop|interpreter|ballistic"          "noop")
option(GPU_BACKEND   "webgpu|vulkan|metal|d3d12|auto"      "auto")
option(AUDIO_BACKEND "wasapi|coreaudio|pipewire|none|auto" "auto")  # web: none (§14)
```

### WASM build flags

```cmake
if(EMSCRIPTEN)
  # wasm64 and pthreads change codegen, not just link behavior: both flags
  # go on the compile AND link lines or objects come out wasm32.
  set(VOLAND_WASM_CODEGEN_FLAGS
    -msimd128                 # REQUIRED: NEON → WASM SIMD; ~4x slowdown without
    -m64                      # wasm64: REQUIRED for Switch 1, not just 2 (§4)
    -pthread                  # implies SHARED_MEMORY
    -sSHARED_MEMORY=1         # redundant under -pthread; kept for explicitness
  )
  target_compile_options(switch_core PRIVATE ${VOLAND_WASM_CODEGEN_FLAGS})
  target_link_options(switch_core PRIVATE
    ${VOLAND_WASM_CODEGEN_FLAGS}
    -sWASM=1
    -sIMPORTED_MEMORY=1       # host creates the single WebAssembly.Memory (§16)
    -sINITIAL_MEMORY=5670699008   # ≈5.28GiB (32MB more since 2026-12-25: the flat tables, §5); must equal the host's initial; with
                                  # growth disabled this IS the maximum — views
                                  # never detach
    -sALLOW_MEMORY_GROWTH=0       # fixed at boot (§4); never enable
    -sPTHREAD_POOL_SIZE=8         # the reference renderer's pixel workers
                                  # (common/workers, WORKERS_MAX = 8; §13)
    -sEXPORTED_FUNCTIONS='["_emulator_create","_emulator_destroy",
                            "_scheduler_tick","_layout_get",
                            "_cpu_get_reg","_cpu_set_reg"]'
    -sEXPORTED_RUNTIME_METHODS='["ccall","cwrap"]'
  )
endif()
```

The web preset builds with `CPU_BACKEND=interpreter` since v3.34 (the interpreter is the web execution path, §1); `native-noop` stays the default native preset and `native-interpreter` exists alongside it. The `EXPORTED_FUNCTIONS` list above is illustrative of shape, not current contents: the shipping exports are `_ffi`-suffixed wrappers over a module-global `Emulator` (`core/stubs/wasm_entry.c`), and `_scheduler_tick` does not exist until Phase 2. `CMakeLists.txt` is authoritative; `platform/web/bindings/core.ts` mirrors it 1:1. *(v3.28: the load path added `_emulator_load_program_ffi`, `_emulator_unload_program_ffi`, `_emulator_last_error_message_ffi`, `_emulator_program_id_ffi`.)*

Flag spellings are pinned to what Emscripten 6.0.9 accepts without `-Wdeprecated`. The following are **deliberately absent** and must not be reintroduced:

| Absent flag | Why |
|---|---|
| `-sMEMORY64=1` | Deprecated alias of the standard Clang `-m64`. Verified on 6.0.9: `-m64` alone yields identical glue (`address:"i64"`, `shared:true`) and a wasm64 module. |
| `-sUSE_PTHREADS=1` | Deprecated alias of `-pthread`, which also implies `SHARED_MEMORY`. |
| `-sWASM_BIGINT=1` | On by default, and mandatory under wasm64 (i64 addresses cross the JS boundary as BigInt). A no-op. |
| `-sMAXIMUM_MEMORY=…` | With `ALLOW_MEMORY_GROWTH=0`, `INITIAL_MEMORY` *is* the maximum; emcc warns that a separate `MAXIMUM_MEMORY` is meaningless. The invariant it documented — memory fixed at boot, `initial === maximum`, views never detach — lives on the `INITIAL_MEMORY`/`ALLOW_MEMORY_GROWTH` lines and in §4. |

Changes from v2: `IMPORTED_MEMORY` (the boot sequence creates the memory), memory pinned to the full layout size with growth disabled, memory64 reclassified from Switch 2 prep to a Switch 1 requirement. Changes in v3.21: flag spellings modernized (see table).

### Web performance notes

- **Profiling build.** `-DVOLAND_WASM_PROFILING=ON` adds `--profiling-funcs`: wasm function names in browser profiles, same optimised code. Off by default.
- **Already on.** Emscripten 6 enables bulk memory (`memory.copy`/`memory.fill`) and non-trapping float-to-int by default, and the `Release` web preset compiles and links at `-O3 -DNDEBUG` (`ASSERTIONS=0`, no stack checks). None of these needs a flag.
- **Logging.** The web build's default minimum log level is INFO, and each line reaches the console in one `emscripten_err` call. Emscripten's stderr goes through JS one character at a time, and Silksong's boot alone logs about 37,000 DEBUG lines, so stderr cost 1.5% of the CPU worker at the title screen. Native builds keep DEBUG.
- **The CPU worker's run loop** (`cpu.worker.ts`) yields between 12 ms bursts through a message on a private `MessageChannel`. `setTimeout(0)` is clamped to 4 ms once timers nest, and that clamp cost 29% of the worker's time. The message carries no data; it is a scheduling signal, not §6 traffic.
- **Game-file reads** go through a 128 MiB LRU of 256 KiB chunks in the worker heap. Each `FileReaderSync` read pays a fixed trip to the blob store. Silksong's boot re-reads the same RomFS regions, so 1 MiB chunks in a 32 MiB LRU read 1,213 MiB to serve 334 MiB of requests. With this size it reads 371 MiB to serve the same 334. An asynchronous read-ahead (`Blob.arrayBuffer()` past a miss) was tried and made things worse; it is not used.
- **The perf harness** `platform/web/tools/perf.mjs` boots a game in Chromium on the real GPU and prints slices/s, virtual ticks/s, fps and the worker's time split. It can also print a CDP profile, or a profile per load phase with `--phases`. The counters come from `emulator_perf_counters_ffi`: ticks, SVCs, GPU stream bytes and stalls, and the time spent waiting on stream rings.

### Platform build targets

```cmake
# Web:      cmake -DCMAKE_TOOLCHAIN_FILE=$EMSDK/.../Emscripten.cmake \
#                 -DCPU_BACKEND=ballistic -DGPU_BACKEND=webgpu ..
# Desktop:  cmake -DCPU_BACKEND=ballistic -DGPU_BACKEND=auto ..
# Apple:    cmake -G Xcode -DCMAKE_SYSTEM_NAME=iOS ..
# Android:  cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 ..
```

---

## 25. Development Phases

```mermaid
flowchart LR
    P0["0 Skeleton"] --> P1["1 Load +<br/>Memory"] --> P2["2 First<br/>Instructions"]
    P2 --> P3["3 First<br/>Pixels"] --> P4["4 First<br/>Boot"] --> P5["5 Playable +<br/>Compat DB"]
    P5 --> P6["6 System<br/>Features"] --> P7["7 Advanced"] --> P8["8 Platforms"] --> P9["9 Ecosystem"]
```

### Phase 0 — Skeleton

- [x] Repository structure and CMake setup
- [x] **Linear memory layout** (`layout.{h,c}`): all regions reserved, offsets exported (§4)
- [x] Emulator core wiring (emulator_create, layout_get)
- [x] No-op CPU backend honoring the exit-reason contract (§9)
- [x] SVC hook + stub HLE dispatcher
- [x] Web scaffolding: single-memory boot sequence, CPU worker instantiates core, layout handshake (§16)
- [x] COOP/COEP + SW reload path working end-to-end

Build-verified: both the `native-noop` and `web` presets configure, compile, and (for `native-noop`) pass `ctest` under GCC 16.2.1 and Emscripten 6.0.9/Clang respectively (verified on Linux/WSL), and `native-noop` additionally builds and passes `ctest` under MSVC 19.51 (Visual Studio Build Tools 2026, Ninja) on Windows. `web` produces `switch_core.{js,wasm}`; `cpu.worker.ts` still fails loudly with a real error (rather than a fake "ready") until those files are copied to `platform/web/public/core/` - that copy step is still manual, not wired into CI - see the worker's header comment for the exact build + copy steps.

**Compiler-portability rule (resolved MSVC build break):** `core/` is compiled by GCC, Clang (via emcc), and MSVC. Any GCC/Clang-only extension (`__attribute__`, `__builtin_*`, statement expressions, etc.) must be wrapped in a guarded macro that expands to nothing on compilers that lack it; an unguarded extension is a hard `cl.exe` syntax error, not an ignorable warning. The first instance was `log_message`'s `__attribute__((format(printf, 2, 3)))`, which broke 7 of 12 `native-noop` translation units under MSVC; it is now `SWITCH_PRINTF_FORMAT(2, 3)`, defined in `core/common/log.h` under `#if defined(__GNUC__) || defined(__clang__)`. The attribute is diagnostic-only (format-string checking), so MSVC builds lose that one warning class and nothing else - no ABI or behavior difference. `SWITCH_PRINTF_FORMAT` lives inline in `log.h` for now; if a second portable-attribute macro is needed, move both into a shared `core/common/compiler.h` rather than defining a second inline.

### Phase 1 — Load & Memory (closed v3.30)

- [x] **Softmmu** (`vmm.{h,c}`): page tables, map/unmap/reprotect/query, read/write, guest_to_host (§5)
- [x] Decrypted-NCA parsing (RomFS, ExeFS, npdm — no encryption handling per §1.6) + **NSO loader** (LZ4 segments) and process bootstrap per §12
- [x] **TLS allocation + tpidrro_el0 plumbing** — IPC's transport; required before any sm: stub answers a real request. *v3.26: `tls.{h,c}` is the per-process TLS page allocator (0x200 blocks, pages mapped via vmm on demand); `thread.{h,c}` owns a thread's `CPU_State` + block and arms `tpidrro_el0` once through `CPU_SYSREG_TPIDRRO_EL0`; the bootstrap's main thread draws from the same allocator. The IPC layer's reading of the block (`TLS_IPC_COMMAND_BUFFER_BYTES`) belongs to the "Minimal IPC + sm: stub" item; the CreateThread SVC that calls `thread_create` is Phase 2.*
- [x] Load executable sections into guest memory *through vmm mappings*
- [x] **Memory HLE (SetHeapSize, MapMemory, QueryMemory) as thin vmm layers** — the checkbox's four SVCs (UnmapMemory is MapMemory's inverse, named alongside the other three in §12's priority list). *v3.27: `hle/kernel/svc_memory.{h,c}`; register ABI and MapMemory/UnmapMemory semantics verified against libnx's `svc.s`/`svc.h`/`thread.c` rather than assumed (SetHeapSize's size arrives in X1, not X0). Two scoped-down simplifications, documented in `svc_memory.h` and the "Deviation" note after §12's HLE result type: UnmapMemory requires an exact match against a recorded MapMemory call (no partial unmap); QueryMemory's `MemoryInfo.type`/`attr` model only the address-space regions reachable by a Phase 1 title, not Horizon's full ~30-value enum. `page_allocator.h` gained the release path (a small freelist) it had already anticipated needing for SetHeapSize's shrink and process teardown. Full account in the Changelog v3.26 → v3.27 entry.*
- [x] Minimal IPC + sm: stub. *v3.29: `hle/kernel/handle_table`, `ipc`, `svc_ipc` and `hle/services/sm/sm`. HIPC (all descriptor kinds, PID, handles, receive lists), CMIF with domains from day one, and TIPC (sm: has spoken it since 12.0.0) - framing chosen per message from the HIPC type. ConnectToNamedPort("sm:"), SendSyncRequest (one `vmm_read_block` of the TLS command buffer in, one `vmm_write_block` out; no pointer into guest RAM), CloseHandle at its real number 0x16. sm: RegisterClient + GetServiceHandle over a fixed registry, empty in shipping builds (every lookup answers NotRegistered until fsp-srv & co. register). Deviations in the v3.29 changelog.*
- [x] Input region + seqlock writer/reader (§18). *v3.30: `core/common/input_region.{h,c}` (bounded, never-blocking reader; C writer for native) and `platform/web/src/input/` (region writer, Gamepad API + keyboard mappings, rAF pump; connect/disconnect as §16 lifecycle messages). Slot layout and button bits fixed in the §18 note below.*
- [x] User-facing error path for encrypted input → dumping guide. *v3.28: the web shell's file picker loads an NCA through `emulator_load_program_ffi` (`core/stubs/wasm_entry.c`), the core reading the `File` piecewise via a `FileReaderSync` hook (§15); `RESULT_ENCRYPTED_INPUT` renders as an error linking `docs/DUMP.md` (`platform/web/src/ui/LoadPanel.tsx`). Protocol deviation (`load-game` carries a `File`; new `load-failed`) stated in §16.*

### Phase 2 — First Instructions (closed v3.34)

- [x] Interpreter backend (partial ARM64), all memory access via vmm. *v3.32: complete ARMv8.0 A64 user ISA minus crypto - scalar FP and all Advanced SIMD (incl. structure loads/stores) on a bit-exact ARM-semantics soft-float (`softfloat.c`). 53 instruction classes match an Apple M1 under `tests/a64_diff_test.c`. v3.31, integer half: `core/cpu/backends/interpreter/` executes the whole ARMv8.0 integer ISA (DP immediate/register incl. CRC32, branches, exception generation, MRS/MSR, hints/barriers/CLREX/DC ZVA, every integer and SIMD&FP scalar load/store addressing form, exclusives, acquire/release) through vmm's inline fast path. Verified against the host CPU by `tests/a64_diff_test.c` (ARM64 hosts). SIMD&FP data processing and structure loads/stores remain.*
- [x] NRO loader — homebrew is this phase's proof of life. *v3.34: `hle/loader/nro.{h,c}` describes an NRO as a raw single-module image the existing bootstrap maps; `emulator_load_nro()` with a synthesized npdm; `emulator_load()` picks NRO vs NCA structurally. The web app's **Run the demo** executes `platform/web/public/demo/hello.nro` (hand-written ARM64 in `tests/guest/hello.s`: integer, FP, NEON, a second thread) on the interpreter in the browser.*
- [x] **Guest thread scheduler** (§7): bounded run, exit reasons, wait objects, virtual time. *v3.33: `hle/kernel/scheduler.{h,c}`; the main thread is adopted as handle 0x8000; `emulator_run_slice()` is the CPU worker's loop body.*
- [x] Threading + sync HLE (CreateThread, StartThread, SleepThread, WaitSynchronization) on the scheduler. *v3.33: `hle/kernel/svc_thread.{h,c}` - also ExitThread/ExitProcess, priorities and core masks, CancelSynchronization, ArbitrateLock/Unlock, the process-wide-key condvar pair, WaitForAddress/SignalToAddress, GetSystemTick, GetProcessId/ThreadId, Break, OutputDebugString, GetInfo, SetMemoryAttribute.*
- [x] Basic IPC routing. *v3.34: sm: GetServiceHandle routes registered interfaces to sessions (CMIF and TIPC), domains route by object id (v3.29 implementation, exercised with a test service). The shipping registry is empty until Phase 4's services register.*

### Phase 3 — First Pixels (closed v3.37)

- [x] Minimal nvdrv stub (nvmap + channel submit) + **syncpoint skeleton over the GPU completion ring**. *v3.36: `hle/services/nvdrv/nvdrv.{h,c}` (8 devices, libnx ioctl layouts), `gpu/syncpoint.{h,c}` (syncpoints + the SPSC completion ring, drained every scheduler slice), kernel events (`hle/kernel/event.{h,c}`).*
- [x] NVDEC/VIC **syncpoint-signalling stub** (black frames that complete — cutscene titles deadlock without it, §13). *v3.36: nvhost-nvdec/vic/nvjpg channel SUBMIT completes every syncpoint increment at once.*
- [x] Framebuffer-blit path: double-buffered slots + publish counters (§6). *v3.35: `core/gpu/framebuffer.{h,c}` (+ `bindings/framebuffer.ts`); the core publishes a test card at boot until a guest presents (vi:, Phase 4).*
- [x] WebGPU renderer (texture upload + fullscreen quad), `Atomics.waitAsync` consumer. *v3.35: `workers/gpu.worker.ts`; pixel-verified by `e2e/display.spec.ts` under SwiftShader.*
- [x] **voland-cli headless runner** (Dawn offscreen, golden-image hashing) — the native test harness (§17). *v3.37: `platform/cli/voland_cli.c` - `run` (exit codes, expected output, framebuffer FNV-1a-64 golden hash) and `verify-dump`; ctest golden checks. Dawn offscreen rendering arrives with GPU work (Phase 4).*

### Phase 4 — First Boot

- [x] **GPU command ring** (§13): versioned records, CPU-side decode, GPU-side drain. *v3.40: CPU-side GPFIFO decode, host methods and the DMA copy engine are done (`gpu/gpu_channel.{h,c}`); the ring to the GPU worker and the 3D/compute engines remain.* *2026-11-27: done long since - the record stream (`gpu/gpu_stream`, `gpu_records.h`, docs/GPU_COMMAND_STREAM.md), the GPU thread's 3D/compute engines (`gpu_thread`, `raster3d`, `compute`) and the WebGPU worker's drain.*
- [x] Minimal shader path (stall-on-compile, no cache yet) *2026-11-27: superseded by the full path - Maxwell decode to WGSL (`gpu/maxwell_shader`, `gpu/wgsl`), look-ahead async pipelines and the OPFS pipeline cache.*
- [x] **vi: + buffer queue (nvnflinger)** — the present contract; without it Phase 4 has no screen. *v3.39: `hle/services/vi/` - IGraphicBufferProducer over parcels, vsync compositor with block-linear deswizzle into the §6 slots.*
- [x] hid: **shared-memory writer (N independent npads + style bits — enables same-console multiplayer, §20)**. *v3.38: `hle/services/hid/hid.{h,c}` over the new shared-memory kernel object; input region sampled at 200Hz virtual time.*
- [x] fsp-srv (RomFS on decrypted input), applet, time (virtual-time-backed). *v3.39: plus set, apm, offline bsd/nifm, pl (platform font), psm, ts; libnx homebrew boots through all of them.*
- [x] Audio ring + AudioWorkletProcessor output (§14). *v3.43: ring writer, `audout:u`, the rate-controlled worklet drainer; `audren:u` follows.*

### Phase 5 — Playable Core (+ Compatibility Database)

- [ ] Ballistic-x86 integration on desktop: region compilation, dispatcher, exit-code ABI (§10–11). This validates all dispatcher/block-cache/PTC infrastructure backend-agnostically; the WASM emitter slots in whenever upstream resumes it
- [ ] **Predecoded interpreter** for web: decode blocks once into a dense internal form (op index + extracted operands), execute the predecoded form. *v3.42: block cache + specialized integer/branch/load-store handlers landed (~1.9×), proven equivalent to the reference decoder by `predecode_test`; SIMD/FP handlers and block chaining by successor pointer remain.* 2–4x over fetch-decode-execute, backend-independent, and its block discovery/invalidation is the same machinery the JIT dispatcher uses. This is the web execution path until Ballistic-WASM exists — treat it as a deliverable, not a stopgap
- [ ] PTC first cut (desktop, against ballistic-x86): content-hash keys, OPFS bytes, session compile
- [x] Pipeline cache (OPFS). *v3.74: keyed by WGSL content hash per title, not microcode hash (the stream's shader ids are per session); pre-built at load unless the system shader cache is cold (§13 deviation note) (`workers/shader-cache.ts`).*
- [ ] Software TLB if profiling justifies it (§5)
- [ ] **Compatibility database — first cut.** As soon as any game runs, users need a public works/doesn't/hangs-at-X list.

### Phase 6 — System Features

- [x] Save data (OPFS), settings (IndexedDB), library/settings UI *2026-11-27: game saves in OPFS with a browse/import/backup panel (`ui/SavesPanel.tsx`), save states, per-game settings and the game library (`ui/GameLibrary.tsx`).*
- [ ] Compatibility DB in the library UI
- [ ] Improved shader pipeline + ASTC transcode cache
- [x] **Real video decode**: WebCodecs path per §13 (bitstream reconstruction, block-linear write-back, VIC) *2026-11-27: `workers/video.worker.ts` feeds `core/video`'s reconstructed H.264/VP9 bitstreams to a hardware VideoDecoder; the core's VIC converts the NV12 frames.*
- [ ] Stub upgrade map, first tier (§12): controller applet + swkbd overlays, set:sys locale, apm mode toggle, account profiles, caps screenshots *(the Capture button and titles' own photos: §12)*

### Phase 7 — Advanced Features

- [ ] LayeredFS mods, amiibo *2026-11-27: LayeredFS, IPS/pchtxt, exefs replacement and cheats are done (docs/MODS.md). 2026-12-19: virtual amiibo from a tag dump (§21); application areas stored in the browser, so a Smash figure player keeps its training.*
- [x] **Mod repositories** (add-a-repo, §19): manifest fetch + SHA-256-verified install/update; guest-side content only; zero shipped repos, no CORS proxy *2026-11-27: `ui/ModRepos.tsx` - add a repository by URL, install/update with the archive's SHA-256 checked; none shipped.*
- [ ] **Save backup & sync framework** + Google Drive and OneDrive backends (§15) — depends only on Phase 6 OPFS saves; deliberately ahead of the companion server
- [ ] AOT pre-translation (opt-in per game; the answer to per-session compile cost, §11)
- [ ] Improved audio accuracy

### Phase 8 — Platform Expansion

- [ ] Desktop Qt GUI over the voland-cli core, Android Compose UI, iOS SwiftUI (if the JIT entitlement path remains viable); consent screens per CONSENT_FLOWS.md across all UIs
- [ ] Per-core-worker experiment, gated on single-worker profiling (§7)

### Phase 9 — Ecosystem & Polish

- [ ] WebRTC multiplayer (LDN) + **companion server v1** (signalling, companion sync backend, TURN pairing; COMPANION_API.md), companion apps
- [ ] **LAN-mode transport** (§20): bsd over OS sockets natively; WebRTC tunnel + broadcast fan-out on web
- [ ] **Server directory entries** (§19 schemaVersion 2) + per-title override sets and consent flow (§20) + bsd WS/WebTransport bridge backend
- [ ] Debug tooling (trace timeline UI, Chrome extension)
- [ ] Manual PTC export/import UI

---

## 26. Contributing

**If you know TypeScript/JavaScript:** start with the web platform layer. Everything there develops against the no-op backend. Begin with `platform/web/src/main.ts` and work outward.

**If you know C:** the highest-leverage early subsystems are `vmm` (§5) and the scheduler (§7) — they gate everything — followed by HLE services from the §12 priority list, using Ryubing's C# implementations as behavioral references.

**If you know compiler engineering:** the Ballistic WASM backend. Join the Pound Discord ([discord.gg/aMmTmKsVC7](https://discord.gg/aMmTmKsVC7)); the §10 contract items are the current integration questions.

### Code review requirements

- No merge without tests for HLE services
- No C++ in core, no exceptions. Third-party code in core/ is exactly one library: vendored upstream LZ4 (`core/third_party/lz4/lz4.{c,h}`, BSD-2, pinned to a release tag) for NSO segment decompression (§12) and save-state chunks (§15), compiled with `LZ4_STATIC_LINKING_ONLY_DISABLE_MEMORY_ALLOCATION` so its object contains no allocator calls; core calls `LZ4_decompress_safe` and, for save states only (`common/chunk_lz4`, one static state), `LZ4_compress_fast_extState`
- No `any` in TypeScript
- All guest addresses are virtual unless the parameter says `guest_pa`; HLE memory access goes through vmm — reviewers reject direct guest-RAM pointer arithmetic outside `vmm.c`
- No per-frame data over postMessage
- **No code that decrypts Nintendo content. No server-side aggregation of user-derived data.** See §1.6.

### Reference implementations (read, do not fork)

| Project | Language | Study for |
|---|---|---|
| [Ryubing](https://github.com/Ryubing) | C# | HLE service behavior |
| yuzu (archived) | C++ | Maxwell command buffer format, GPU approach |
| dynarmic | C++ | ARM instruction semantics, edge cases, test suite |

---

## 27. Reference Implementations

### Ballistic

- Repo: [github.com/pound-emu/ballistic](https://github.com/pound-emu/ballistic) · Discord: [discord.gg/aMmTmKsVC7](https://discord.gg/aMmTmKsVC7)
- Status: working barebones x86 backend; WASM backend in design
- Voland's integration contract: §10

### Nintendo Switch hardware

| Component | Details |
|---|---|
| CPU | ARM Cortex-A57, 4 cores (3 for applications), 1.02GHz docked |
| GPU | NVIDIA Maxwell, 768MHz docked |
| RAM | 4GB LPDDR4 (~3.2GB application-usable) |
| Guest VA space | 36-bit (1.x) / 39-bit (2.0+) |
| NFC | Type A/B (amiibo) |

### Specifications

- ARM ARM A-profile: developer.arm.com/documentation/ddi0487
- WASM binary format: webassembly.github.io/spec/core/binary
- memory64 / SIMD / threads proposals: github.com/WebAssembly/{memory64,simd,threads}
- WebGPU / WGSL: gpuweb.github.io/gpuweb

---

## 28. Risk Register

| Risk | Severity | Likelihood | Mitigation / Notes |
|---|---|---|---|
| Nintendo legal action | High | Medium | §1.6 posture (no decryption, no cache aggregation, no IP redistribution) puts Voland on the safer side of the line that killed Yuzu/Citra. Reduced, not zero. Maintainer should not host on personal infrastructure. Contributors WILL propose decryption patches; they must be rejected. |
| Apple revokes `dynamic-codesigning` for sideloads | High | Low–medium | Apple-native ports fall to interpreter-only (too slow for AAA). Web platform unaffected — and the web *is* the primary target, which caps this risk's blast radius. |
| **memory64 bounds-check overhead** | Medium | High (it exists; magnitude varies) | ~5–15% on memory-heavy code, engine-dependent — measurable per engine now that memory64 is cross-browser. Mitigation: hot host structs in the low 4GB (§4); named escape hatch is multi-memory, gated on toolchain support (§4). Separately: the ~16GB per-memory browser cap is a hard Switch 2 constraint (§4). |
| ~5.25GB shared-memory allocation fails on constrained devices | Medium | Medium | Detect at boot, fail with a specific message directing to native builds (§16). No graceful degradation is possible — the address space is the requirement. |
| Softmmu overhead makes web performance unplayable for heavy titles | Medium | Medium | Two-load walk is the floor; software TLB and contiguous-heap fast paths are the measured escalations (§5). If insufficient, lighter titles remain viable on web and heavy titles are a native-build recommendation. |
| Ballistic-WASM stays paused indefinitely (IR instability; currently paused at maintainer's request) | Medium–high for web perf | **Realized** — it is paused now | Web runs the predecoded interpreter (§25 Phase 5) with no JIT timeline. Mitigations: file §10 items as design input while the IR is malleable; validate all dispatcher/PTC infrastructure on ballistic-x86 desktop so the WASM emitter drops into finished plumbing. NOT a mitigation: forking, vendoring IR headers, or a homegrown emitter against the unstable IR — permanent divergence against a moving upstream. |
| Ballistic-x86 doesn't reach coverage in time | Medium | Medium | Interpreter keeps everything functional on desktop too; the project ships without it. Performance, not existence, is what's at stake. |
| Ballistic upstream rejects §10 contract items when WASM work resumes | Medium | Low–medium | Filed early as design input (see row above) precisely so this surfaces before anything is built against them. |
| Per-session `WebAssembly.compile` of PTC bytes is too slow at launch for large titles | Low–medium | Low | Baseline compile is tens of MB/s; if launch stalls appear, compile lazily per region on first execution instead of bulk-at-boot. AOT (Phase 7) shifts the balance further. |
| WebGPU rendering differences across the three implementations (Dawn / wgpu / WebKit) | Medium | Medium | WebGPU is Baseline (Jan 2026) and worker-context support is verified on all three engines (§13); remaining gaps are Firefox Linux/Android rollout and per-implementation rendering differences. Boot-time capability check; golden-image tests run per engine in CI. |
| COEP `require-corp` breaks third-party assets | Medium | Medium | First-party assets only; documented for self-hosters; SW re-injects headers on cached responses (§16). |
| SW COOP/COEP injection first-visit reload confuses users/hosters | Low | Medium | Guarded single-reload in boot (§16); deployment docs say "set real headers." |
| Maintainer burnout | Medium | Medium | Multi-year effort; variable cadence acceptable; contributor recruitment starts Phase 5, not deferred. |
| ASTC transcoder bugs corrupt rendering | Low | Low | Cache key includes transcoder version; bump forces rebuild. |
| WebRTC LDN timing differs from WiFi | Low–medium | High | Documented limitation; frame-perfect multiplayer titles may differ. Not a project-killer. |

Removed from v2: the dynarmic row (dependency dropped), the frame-interpolation implications (feature deleted), and the Xbox rows (platform demoted to exploratory, §17). Added: memory64 overhead, softmmu performance, Ballistic contract rejection, PTC compile latency — the risks the v2 architecture couldn't see because it hadn't made the §1-Overview load-bearing decisions explicit.

The format of this register is "what could go wrong," not "what will go wrong." The two genuine existential concerns remain Nintendo legal action and the Apple JIT entitlement; §1.6 addresses the first structurally, and web-primacy contains the second.

---

*Document version: 3.75.0*
*Last updated: October 2026*
*Maintained by: proxy-alt and Null6598*

### Changelog v3.74 → v3.75 (summary)

- **§8, AArch32 titles: Mario Kart 8 Deluxe boots to its title screen.** This adds the A32 interpreter backend, the 32-bit SVC calling convention and Horizon's 32-bit address-space carve (§8, "AArch32 titles"). Also:
  - SVCs 0x2A, 0x2B and 0x5F (data-cache flushes) succeed as no-ops, because guest memory is coherent.
  - nvhost-as-gpu REMAP (nr 0x14) maps big pages of a handle at a GPU address, or unmaps them for handle 0. Its entry count comes from the buffer size.
  - System data 0100000000000802 (MiiModel) is a stand-in made by Voland (`hle/fs/system_data.{h,c}`): a RomFS holding the archive's six files (`NXTexture{Low,Mid}{Linear,SRGB}.dat`, `Shape{High,Mid}.dat`). Each is a full-size resource with every part-table entry (327 textures, 856 shapes) pointing at one tiny resource of Voland's own: a black 8x8 texture and a zero-area triangle, as stored zlib streams. So Miis draw as nothing. A title that draws Miis mounts it at start and aborts without it. Only the layout (header, entry sizes, table lengths) was learned from a dump; no Nintendo content is shipped (§1.6).
  - svcBreak logs the link register and the stack's return addresses as module+offset.
  - `VOLAND_DUMP_MODULES` also writes each module's whole image, so the dynamic symbols can name them.
- **Async GPU runs captured commands (§13, docs/ASYNC_GPU.md "Captured commands").** A queued submission carries a copy of its command words, taken at submit (up to 1 MB; larger ones run in place). The guest reuses command memory before a lagging GPU thread reads it: MK8DX lost frames and semaphore releases and hung at loading or race start, and its race view was black.
- **Async GPU latency bound (§13, docs/ASYNC_GPU.md "Latency bound").** A queued submission still unfinished one frame of virtual time after it was made is waited for in host time. A lagging GPU thread let a spinning guest's timeouts expire: MK8DX's presentation thread deadlocked with its main thread at every race start.
- **SET_VIEWPORT_SCALE_OFFSET disabled (§13).** Positions are then in pixels and depth as stored: no viewport register scales them. NVIDIA's class header only names the switch; envytools' and Mesa's use of it (a blit's triangle in target pixels) say the same, and so does Cassette Beasts' OpenGL driver, which fills smaller texture levels with one such triangle. A position whose w is not 1 is still divided by it: no game has shown one. Nor has one shown a depth before 0 under the -w to w depth range, and what the console does with it is not known: it is clamped or cut as SET_VIEWPORT_CLIP_CONTROL's PIXEL_MIN_Z says, in the software renderer and in WebGPU alike. Until 2026-12-29 clip-space positions were mapped onto the viewport clip or the surface clip instead, from a misreading of Super Mario Odyssey: its clear macro turns the switch off for its own clear and then has the shadow RAM put it back, writing a dummy 0, and the shadow RAM was not implemented then. In a run into its opening, 347,645 draws, the switch is never off but in 57 clears, those of the 640x720 scene targets among them.
- **Lower-left window origin (§13).** SET_WINDOW_ORIGIN's lower-left mode counts the viewport's rows from the bottom of the target, and those of the viewport clip and scissor rectangles with it (draws and clears). For the scissor Dead Cells showed it: the map panel in the lower right corner of its 720 rows begins at row 554 and is drawn with a scissor of rows 26 to 166, which is 554 to 694 only from the bottom; taken from the top, the map was cut away. That was a draw; a clear's scissor is taken the same way, which no game has shown. The bottom is the surface clip's lower edge when one is set inside the targets, else the smallest height among the targets bound, for a draw and a clear alike; which of the two the console takes is not known, they were equal in every game seen. So a clear through a scissor, open or not, stops at that line on a taller target, as the draws do: chosen, not observed, and the first such clear is logged. Open too: whether the clear and surface clip rectangles count from the bottom. OpenGL games draw their last picture with it (Undertale, Katana ZERO, Dead Cells, Cassette Beasts' splash), every one so far with these two over the whole target, and the public drivers never set the mode; they are taken from the top, and the first that would differ is logged.
- **nvhost-ctrl EVENT_WAIT (§13).** When the fence is not reached and the timeout is non-zero, a free event slot the guest registered (EVENT_REGISTER) is armed on the threshold. "Try again" returns it as `{syncpoint id << 16 | slot}`, and the slot's event is signalled on completion (0: no registered slot). It used to return the syncpoint's value, and NVN indexed its 64-entry event table with the low half: MK8DX's main thread wrote through a wild pointer at course load, in the browser only (with the async GPU thread, fences complete late).
- **MiiEdit "Create a Mii" (§17).** AppendMii (mode 1) adds a Voland-generated Mii ("Player") to a user Mii database in the mii service and reports it created (index, result 0). The database lists those Miis (SourceFlag_Database, source 0) before the six default Miis, and IsUpdated reports the change once. Other MiiEdit modes are still cancelled. Mario Kart 8 Deluxe relaunched a cancelled editor forever from its "Select a Mii" screen, so its menus never took input again. The created Miis are not saved yet.
- **Render targets sampled as textures (§13): MK8DX's post-processing and colour grading.**
  - A texture at a render target's base whose width rounds up, in whole GOBs (64 bytes), to the target's width is that target. NVN declares small and odd-sized targets GOB-padded (510→512, 8→16 at 4 bytes a pixel). Draw constants carry the texture's own size (WGSL_TEXP_SIZE), so coordinates, wraps and size queries use it. Before this every post-processing pass read stale guest memory and the race showed black. A diagnostic logs the first textures that overlap a GPU-only target without matching it.
  - Separate colour outputs per target when the pixel program's header (SPH MrtEnable) asks for them and SET_CT_MRT_ENABLE allows it; otherwise output 0 goes to every target. That is NVIDIA's own rule (open-gpu-doc, Shader Program Header). Until 2026-12-29 either of the two was enough, because the register, which starts at 1, started at 0 here. MK8DX draws its 3D colour-grading LUT as eight slice targets in one draw by the header, the register reading 0 at the time: broadcasting output 0 made every slice the blue = 0 one, and the whole game came out yellow-green.
  - A block-linear 3D texture whose slices are GPU render targets (slice k at base + k × 512 << block height, inside one block deep) is gathered: the slices are copied into the layers of one GPU texture before the draw samples it. The COPY record carries a destination layer (GPU stream version 7).
  - The instance id a shader reads does not include the base instance (SET_BASE_INSTANCE), which only moves the instanced attributes; a program that wants the sum adds the base from the driver's constant buffer (2026-12-23). From 2026-10-09 the id included it, so such programs added it twice. Pokemon Scarlet looks its scenery up in a list by that sum: every tree, bush, rock and fence drawn that way read past the list's end and was drawn at one wrong place.
  - A depth test of EQUAL without depth writes stays EQUAL (2026-11-30). From 2026-10-09 GPU mode sent it as LESS_EQUAL, because MK8DX's race view then lost its karts and track to last-bit differences after its depth pre-pass. The race now draws the same with EQUAL. Tears of the Kingdom needs the exact test: it writes each pixel's material class as its depth and draws each lighting variant's tiles at that class's depth with EQUAL. As LESS_EQUAL, a variant also lit every higher class, and high above Hyrule the sky turned white over a black horizon band.
- **Texture cache for GPU mode (§13).** 8192 cached descriptors (was 256, then 2048; past 2048 a texture idle for 300 frames goes before another slot is used) with a descriptor-hash index. In GPU mode an uploaded texture keeps only its GPU copy, so the count bounded the working set, and MK8DX's races evicted, re-decoded and re-uploaded every texture about once a frame: 198 GB of uploads in 33 s, now 2.3 GB. Pokemon Scarlet's city keeps 2,466 textures in use and did the same to 2048 slots: about 1,200 textures and 110 MiB uploaded a frame; without that, 4.9 -> 19.5 fps. sRGB A8B8G8R8 textures (and BCn/ASTC expanded to it) upload as `rgba8unorm-srgb` bytes instead of RGBA32F texels converted on the CPU.
- **WebGPU limits and render targets (§13).** The GPU worker asks for the adapter's `maxColorAttachmentBytesPerSample` (MK8DX binds six RG11B10 targets, 48 bytes, over the default 32), and the GPU surface table holds 512 render targets instead of 64, because a dropped one loses its pixels. MK8DX still cycles through more (new addresses each frame), so the least recently used is dropped, and the warning is limited to 16 lines.
- **Large render targets (§13).** The software renderer's surfaces hold 10 MiB each, and until 2026-12-28 a larger target was refused on the GPU path too: every draw into it was skipped. Kirby and the Forgotten Land draws a menu board into a 2560x1376 RGBA8 target (14 MB), which showed what its memory held before. On the GPU path a colour or depth target may now take 256 MiB (`RASTER_MAX_GPU_DRAW_BYTES`). `RASTER_MAX_GPU_TARGET_BYTES`, 64 MiB (4096x4096 at 4 bytes), is what goes up in one piece and what can be read back. No memory was added: the software surfaces stand idle there, and their storage holds the guest-layout copy (`staging`) and the rows on their way to the GPU (`gpu_rows`).
- **Limits are said, and four of them raised (§13).** Until 2026-12-28 most sizes and counts past which something was dropped or cut were silent. Each kind now warns once, "limit: <kind>: <what>" (`log_limit`, `core/common/log.h`); the compatibility report has them under "Limits reached" and `tools/first-check.mjs` lists them. Raised without new memory:
  - A copy out of a drawn target reads it back up to 64 MiB (was 4 MiB; 1920x1080 did not fit), through the upload's buffer. A target in plain rows comes back without waiting up to 16 MiB, in the same 32 MiB of slots.
  - A colour or depth target over 64 MiB, up to 256 MiB, is drawn into: its texels are on the GPU alone, and its guest bytes go up in bands. It cannot be read back (docs/NEXT.md section 7).
  - A decoded texture over 64 MiB goes up a layer (of a 3D one, a row of blocks) at a time, if its GPU copy stays under a quarter of the texture budget. A texture that cannot go up is refused from its header, before any of it is hashed or read: one with more than 256 layers or slices (`GPU_MAX_ARRAY_LAYERS`, WebGPU's limit on any device), one over that memory, and ASTC over 64 MiB on a device with only BCn, where a piece would skip the re-encoding.
  - The browser keeps at most 80 MiB of read-back buffers for their next use (`workers/free-buffers.ts`); the longest unused go first.
  - An inline upload's line may be longer than the 64 KiB line buffer; it was dropped.
  - A program that runs on past 4,096 words is not translated, and its draws and dispatches are skipped. It was cut there and ran without its end.
  - The first thing the list found: NVN's macro for the GPU's internal registers (SET_FALCON04) waits for the firmware's answer in scratch register 0, which never came; each of Kirby's 29 calls at its start ran into the limit of 1,048,576 steps. The answer is given now, the registers themselves are not kept.
- **Programs near the end of their memory (§13).** A program is read in growing pieces until its end is in them. A piece that crossed the end of the mapping failed as a whole, and the program was cut at the piece before, without a word: one of more than 2 KiB that ends in its mapping's last pages lost its end. The read now stops at the last page there is (`program_read`, for graphics and compute programs alike), and a program that still has no end is said. Such a program is read again as soon as the memory after it can be.
- **Texture instructions of a draw (§13).** A draw or dispatch keeps a list of its texture instructions and their handles, from which the bindings are made. The list ended at 64, whatever was bound: the instructions past it read 0 (Octopath Traveler). It holds 768 now, a pixel and a vertex program's whole lists. A draw pays for the entries it uses only; the list was copied whole once a draw and no longer is. What a draw may bind is unchanged: 16 textures, 32 where the device allows.
- **Geometry stages that only choose a layer (§13).** WebGPU has no geometry stage. Unreal Engine 4 uses one to fill the slices of a volume (Octopath Traveler: 32 instances of a rectangle, one a slice), because not every device lets a vertex program name the layer. Such a stage is recognised when it is decoded (`sm_layer_copy`): one strip of three vertices, each a copy of its input vertex at the same addresses, and the layer from one generic output of the vertex program. Every instruction must be one of the few forms the compiler writes for that. Anything else, and a pixel program that reads something the stage leaves out, is drawn without the stage and warned about as before.
  - One instanced draw becomes one draw an instance, as for a vertex program that writes the layer itself. The vertex program runs here, on the CPU, for the first and last vertex of each instance, also when it runs on the GPU for the draw: 32 slices cost 32 records and 64 vertices. No change to the stream or the browser's side. Draws without a geometry stage take the path they took.
  - The first vertex's layer is used for the whole instance. Only its last vertex is compared with it: a difference there is logged, one in between is not noticed. One past the target's last goes to layer 0, not nowhere: the rule for every layered draw here (`drawn_layer`), found with Pokemon Scarlet's colour volume, whose brightest slice is written that way.
- **Geometry stages are described (§13).** No others are run. Each of the first four programs now says once what it would do: its output topology and vertex limit, whether it names a layer, and the target it draws into. One that cannot be read is said, and tried again at its next draws. `VOLAND_DUMP_SHADERS` has it as well. docs/NEXT.md section 9 has the plan.
- **Textures padded to a tile width (§13).** A block-linear texture header has a tile width in GOBs, a power of two (TEXHEAD_BL_TILE_WIDTH_IN_GOBS). It was not read, so a picture whose rows are padded came out sheared in steps: Octopath Traveler's portraits and help pictures. Every reader now takes the row's length from one place (`tex_row_bytes`, `core/gpu/texture.c`): sizes, addresses, decoding, the levels of a chain, volumes and compressed uploads.
  - *Measured* in 21 of the game's padded pictures, by where neighbouring rows match (18 clearly, none against), and in three chains of levels, by where each smaller picture lies. Level 0 is padded to whole tiles (12 GOBs lie in rows of 16 with tiles of 8; 25 in 32 with tiles of 16). Levels narrower than one tile are not padded (8, 4 and 2 GOBs with tiles of 16 take just that).
  - *Inferred:* the same holds for a texture whose level 0 is narrower than a tile, and a level wider than a tile that is not whole tiles is padded as level 0 is. No texture seen shows either.
  - *Not known:* whether an image or level no taller than one block, or a volume shallower than one, is padded at all. In a single row of blocks no texel moves, but what follows it does: the next level, layer or slab. It is taken as padded, and such a texture is said once ("gap: texture padding"), a view that starts after such a level too. The padded textures seen are single pictures, and chains whose levels are whole tiles or narrower than one.
  - *Deviation:* render targets, the 2D engine and the copy engines have no such field, so a padded texture is taken for a target the renderer holds only where the rows are as long and the texels as large (`tex_padded_as_target`): one as wide as the padded row, not one as wide as the texture. In a single row of blocks both hold the same texels, and either is taken. The software renderer reads it from guest memory every time. A compute program's stores to a padded image run on the CPU ("an image padded to a tile width"). Tests: `tex_sample_test`, `raster3d_test`.
- **The 3D engine's textured rectangle (§13).** Twelve registers, 0x1080 to 0x10ac, draw one rectangle from one texture without any program. OpenGL games show their finished picture with them (Cassette Beasts, whose window stayed black: the words were stored and nothing was drawn). NVIDIA's public class header leaves the range without names, so this rests on what one game writes, and some of it is inference.
  - *Seen in the game:* x 0, y 0x2d0000, width 0x500000, height 0x2d0000; steps of 1 in x and -1 in y; sampler 0; texture 8, which is the game's own 1280x720 target; source start 0 and 0x2d0000. The window is 1920x1080 with a lower-left origin, and the game then presents its rows 360 to 1080. Scissor open, no blending, all colours written, nearest sampling.
  - *Follows from the numbers:* the destination and the source's start are in 1/4096 (0x500000 is 1280, 0x2d0000 is 720), and the steps are 32.32 with the low word first.
  - *Inferred:* the last word draws (it is the last written, and once a picture). Under a lower-left origin, y is the rectangle's upper edge counted from the bottom: only so do 720 rows land where the game presents them. A pixel samples at its centre, start + 0.5 steps, as the first row would otherwise lie past the texture. The first colour target is the one drawn into, in the layer a draw's registers name, counted from the target's first. The scissor, the surface clip, conditional rendering and the target's sRGB encoding apply as for a draw; the viewport, its clip and the depth and stencil tests do not. No game has shown these last ones yet.
  - *Not carried out, and said once ("gap: textured rectangle"):* no target, no texture header, a texture that is not 2D, integer and unknown formats, a target into itself (also where the two name one memory in different formats), a layer the target does not have, a source further out than any texture, a colour mask that leaves out some of red, green and blue. Drawn with something left out ("gap: textured rectangle's state"): blending, a mask without alpha, more than one target, on the GPU a texture with its channels in another order, a source that does not start and end on whole texels, and one filtered up to the edge of a texture that is part of a larger target (the copy record has no size to stop at, so the last row and column take texels from beyond it).
  - On the GPU it is a COPY record, its source's height negative when the picture is turned over; the record's format is unchanged. Tests: `raster3d_test` (sizes, both origins, turned over, part of a source, past the edges, scissor, layers, gaps, the records), `gpu_channel_test` (which word draws).
- **Page kinds in the copy engine (§13).** A GPU mapping has a page kind (MAP_BUFFER_EX, REMAP). It was stored and never read: every engine saw plain bytes. Cassette Beasts' 8x8 white texture lost its lower half that way, and dark bars lay in the game's panels.
  - *Seen in the game:* the console's OpenGL driver uploads that texture into a block-linear image in a mapping of kind 0xFE, reads it back with the copy engine as plain (pitch) memory, two lines of 256 bytes, and uses the result as eight rows of 64 bytes. So the engine hands out each GOB's bytes row by row, and memory of such a kind keeps them in GOB order. Read so, the texture is white throughout.
  - *Carried out:* for the pitch side of a copy, byte `at` of a GOB's 512 is the one at x = at % 64, y = at / 64 of that GOB (`gob_pages_move`). A block-linear side names its layout itself and stays as it was. So does the CPU's view of the memory.
  - *Inferred:* the same holds for what the copy engine writes, and for inline uploads in pitch layout. No game seen shows either: the first such write is said ("gap: plain bytes into image memory"). In GPU mode these bytes name no layout, so of the targets drawn there only one that begins where they do, and is larger, is read back first.
  - *Which kinds:* the numbers of the public nouveau driver and libnx, in `core/gpu/page_kind.h`. 0x00 and 0xFD are plain, the depth, stencil and colour kinds and 0xFE block-linear. A kind neither names is taken as plain and said once ("gap: memory kind"). -1 stands for the kind the nvmap handle was allocated with.
  - A part of a mapping can be given a kind of its own (MAP_BUFFER_EX's modify flag); at most 4,096 such parts are kept. The ioctl's `offset` names the mapping and its `buffer_offset` where the part begins from there, as libnx's `nvAddressSpaceModify` fills them in; a part that does not fit is refused, with a line in the log. They lie in the driver's state, so a save state holds them, and one made before this does not load (the state's size is its build check).
  - *Cost:* one look for each pitch side of a copy, however many lines it has, when its bytes lie in one mapping of one kind, as nearly all do; else one for each mapping or part with a kind of its own that they reach. A copy over pages of both sorts looks once more for every GOB of every line. On block-linear pages a copy makes one guest access for a whole GOB and one for every 16 bytes of a partly covered one, and may wait for a drawn target.
  - *Not carried out:* other engines reading such pages as plain memory (the 2D engine in pitch layout, vertices, constants, shader loads). They get the bytes as they lie, as before.
- **Quiet gaps are said (§12).** A service may answer with something fixed, or accept a command and do nothing, and the game goes on: nothing logged that. Thirteen such places now warn once a kind, "gap: <kind>: <what>" (`log_gap`, `core/common/log.h`): a refused socket, a name lookup, opening a microphone, more audio outputs than there are or a number of channels there is not, an audio renderer at a rate and frame the console does not have, file dates, the infrared camera, the keyboard inside the game's picture, the system font of signs (ours has the buttons and little more), a USB mouse or keyboard, touch gestures, a save made larger than there is room for, and data left for the next start. It is a notice, not a fault: the compatibility report lists them last, and `tools/first-check.mjs` has a check "gaps" that says "not checked" when there is one, so a person looks.
- **Audio renderers at 32 kHz (§14).** The console mixes at 48 kHz in frames of 240 samples or at 32 kHz in frames of 160. Until 2026-12-28 the second played its voices as if at 48 kHz and left a third of every 5 ms empty. Voices now step at the renderer's own rate, and the frame that leaves the device sink is raised to 48 kHz (3 samples for 2, a 32-tap windowed sinc, half a millisecond late; the filter's last 31 samples stay in the renderer, so in save states too). Circular sinks and Aux rings keep the renderer's rate, as on the console. The 48 kHz path computes what it did before, bit for bit.
- **Name lookup (§20).** `sfdnsres` answers every lookup with a normal "not found": HOST_NOT_FOUND or EAI_NONAME, no address. There is no lookup behind it, and no override table yet: it would ship empty, and nothing may fill it before §20's consent flow exists. Commands 11 and 13 to 15 are not there, because their reply layouts are not known for certain.
- **Channels of an audio output (§14).** `audout:u` read the channel count from the wrong half of its word. The SDK leaves 0xCAFE in the other half. The count is the low half. An output opens with two channels, and says so, for 0, 1 and 2, as two other emulators do (behaviour only; not checked on a console): a stream of one would play a game that sends both channels anyway at half speed. Six open with six since 2026-12-29 (Octopath Traveler asks for them): the game's frames are six samples long, and they are mixed down to the host's two - the centre and the back channels at -3 dB beside the front ones, the low frequencies left out, as the audio renderer's six-channel device is. Until then the answer was two, and a game that sent six anyway would have played at a third of its speed. Any other count is refused with 2153-0010 and a "gap:" notice.
- **The data offset of an audio-out buffer (§14).** Until 2026-12-30 `audout:u` added the record's last word to the buffer's address. The SDK's function that fills the record in does not write that word (seen by watching Undertale's stores), so a record on the stack keeps what was there: a return address, in one of Undertale's two buffers. Every second block of 800 frames was read from memory nobody had written and came out silent. Katana ZERO had the same fault with a small leftover, 16 bytes, in the second of its two records: every second block began four frames late and ended with four frames from behind its data, a click at each end instead of a hole. The word is now ignored. *Inferred, not seen:* that the console ignores it too; if it did not, the game would sound the same there. A program that puts a real offset there plays from the buffer's start.
- **What is wrong with the sound is counted (§14).** The first-run check called a game's sound good by its loudest sample alone, also when every second block of it was missing (Undertale). The page's sound thread, after its own rate control, and `voland-cli` now both count silent pieces: 200 to 4000 frames of nothing straight after a loud sample. They keep each side's loudest sample (`src/audio/sound-meter.ts`, `platform/cli/sound_meter.h`, the same rules and the same made-up recordings as tests). The check fails a game with more than five pieces and more than one in two seconds, of the time that holds sound, or with sound on one side only. One sound on both sides in every sample is said beside a pass: some games are made so. `voland-cli` knows how long the blocks are that the game hands over, and also counts jumps, steps far over nearly all of those on both sides, by their place in the block. More than one block in ten with a jump at the same place, and a quarter of all jumps there, fails: Undertale had one in every second block and has one in 630 now, Katana ZERO in 660 of 2411 (its shifted blocks do not always meet with a step) and has one jump in 2417 now. A single hard sound does not count, and a drum on a block's first frame comes far less often. *Not caught:* jumps in the page, which does not know the blocks, jumps under loud noise, where the steps around them are as large, when a game uses several outputs at once, or when its blocks change their length each time (a new length starts the count anew); a hole in one voice or on one side while another plays on, a hole filled with something else than zeros, clipping (said when a sample reaches full scale), a wrong pitch, swapped sides. Those are for a person to hear.
- **Several audio outputs at once (§14).** Each `IAudioOut` has its own buffers, event, volume, channel count and played count, and the started ones are added up into audout's one stream; a second one took the first one's place. One clock runs for all while any is started, so they stay in step, and one that starts later is silent up to its start. Closing one wakes whoever waits on its event, as Stop does (whether the console does is not known), at the next device update; the next output in its place has an event of its own. A cloned session holds the output until it is closed too (`Service_Interface.on_clone`). There may be 12 (`AUDOUT_SESSIONS`); one more gets 2153-0005. Both numbers are other emulators' (behaviour only; not checked on a console).
- **The size of a save, and the next program (§12).** `ExtendSaveData` was accepted and the size a game then read stayed the same. `GetSaveDataSize` now answers with what the game made it, a size for each kind of save, until the game ends; the next run starts at 64 MiB again. `GetSaveDataSizeMax` is the control data's `UserAccountSaveDataSizeMax` and its journal's, and never less than the size; what the console says for a title that names none is not known. `ExecuteProgram` ends the game: on the web the same program starts again (the command line only ends), another one is named to the player, because it is a file of its own. A game that asks to be started again three times in ten minutes is stopped at the fourth, and the player told (`src/restart.ts`): nothing it set before is there at the next start, so it could go on for ever.
- **Microphones (§14).** `audin:u` lists none, and opening one gives the console's "device not found". The browser's microphone is never asked for.
- **Infrared cameras (§12).** `irs` was not there, and GameMaker games stopped at their start: they ask for each controller's camera handle and use the session unchecked (Undertale, Katana ZERO). There is a service now and no camera: every status reads "not connected", a handle is given, and starting a processor on it succeeds and never reports anything: the SDK's functions for that have no result to give the game and end the program on an error. Reading the image processor and starting a plugin's (309, 310), which do return one, fail with 2205-0110. Layouts and results from libnx; not checked on a console. The same games ask the graphics driver for its heap's status before their main loop (`nvdrv` GetStatus, DumpGraphicsMemoryInfo): all of it is free, as nothing here uses it.
- **3D registers that do not start at 0 (§13).** Sonic Mania and Baba Is You never write a colour write mask. It started at 0 here, so each of their draws was dropped. The console starts it at 0x1111 (red, green, blue and alpha of the first target). That value and the others in `k_power_on` (`core/gpu/gpu_channel.c`) - blending, the depth, alpha and stencil functions, scissors, clear rectangles and control, vertex attributes, index size, the selection, sizes and layouts of targets, facing, viewports - are the start values Linux's nouveau driver lists for this GPU family (`ctxgm107.c`). The registers the renderer names, and the stages' (`gpu_channel_init`), were compared with that list one by one. The clear control starts at 0x1010: a clear stays inside the clear rectangle and viewport 0's clip. That holds for depth and stencil too now; only colour was limited, though the register is the whole clear's. A target without an address is still no target. An attribute nobody set up reads (0, 0, 0, 1.0) whatever its type, in the vertex shader and on the CPU; which w the console gives there is not known. Games that drew before leave some of these unwritten too, but where it does not count: Stardew Valley's draw stream was the same byte for byte with the old values and with the first of these (the sizes and layouts of targets, the depth target's selection, the clear control and the viewport words came later).
- **Opus packets of several frames (§14).** `hwopus` refused a packet over 1275 bytes, the limit of one frame. It now reads up to 64 KiB (48 frames of one stream, or eight streams of 120 ms in 20 ms frames). A size that does not fit in the game's buffer is still an invalid packet.
- **AArch32 on several host cores (§8, docs/PARALLEL.md).** `CPU_BACKEND_A32` and `CPU_BACKEND_A32_JIT` are multicore-capable, so 32-bit titles get the parallel scheduler's cores (3 by default on the web). In multicore mode STREX/STLEX is a compare-and-swap, exclusives are aligned, and barriers and acquire/release are fenced. Switching backends at load restarts the cores on the new backend. Over 140k MK8DX slices on the Node JIT, 3 cores reach 40% of real time against 28% serial. `tests/a32_parallel_test.c` checks it with three host threads incrementing shared words.
- **Affinity moves the ideal core (§7).** svcSetThreadCoreMask with a mask that excludes a thread's ideal core moves the ideal core to the highest allowed core, as Horizon does.
  - GetCurrentProcessorNumber and GetThreadCoreMask report it.
  - MK8DX indexes per-core rendering contexts by processor number. Its two job workers, pinned to cores 1 and 2, both read core 0, shared one context, and NVN faulted on corrupted control memory when the menu movie started.
- **User-supplied system data (§1.6).** `OpenDataStorageByDataId` first looks on the SD card for the user's own dump, named after the data id (`/<id>.nca` or `/<id>.romfs`, also under `/systemdata/`).
  - A pre-decrypted data NCA has its RomFS section served; a bare RomFS is served as is.
  - Only then does Voland's stand-in apply.
  - MK8DX used to need this: with the header-only stand-in its Mii library read past the files' ends and, once they were full size but empty, NVN faulted on a zero-size texture (~9 s after boot, in the title demo). With the full stand-in (2026-10-31) MK8DX plays its title demo without the user's MiiModel; the user's own file still gives real Miis.
  - **"System files" in the web shell.** The load panel lists the archives games may ask for (`SYSTEM_FILES` in `bindings/load.ts`) and whether each was added.
    - When a game stops after asking for one that was not added (`Fs_State.wanted_data`: refused, or served as a stand-in), the crash notice and the copied report name it. Only the console's own ids count; add-on content a player does not own is refused the same way.
    - "Add system files…" (one or several files) and "Choose firmware folder…" (a whole decrypted firmware dump) ask the core what each file is from its first 64 KiB (`emulator_identify_system_data_ffi`).
      - A data NCA names its own id.
      - A lone raw RomFS takes the kind picked beside the button.
      - Of a folder, only the archives in `SYSTEM_FILES` are kept; the rest are counted as skipped.
      - Encrypted NCAs are refused: Voland never decrypts (§1.6).
    - The file is stored at `/systemdata/<id>.nca|.romfs` and kept in OPFS like the SD card.
    - "Empty SD card" keeps system files.
  - **The Voland folder** (`src/voland-folder.ts`, `src/ui/FilesPanel.tsx` "Your files"). One folder of the user's chosen once: `games/` (a game per subfolder, or loose NCAs grouped by program id - an update is the game's id + 0x800, DLC + 0x1000 + index, as `find_update` / `find_addons` take them), `firmware/` and `mods/<game name or title id>/<mod>`.
    - Kept as a directory handle in IndexedDB (`voland-folder`) and scanned again at page load while the browser still grants read, else after one click; a `webkitdirectory` input elsewhere.
    - Read only, except when asked: setting it up (the three folders and a README) and save backups. Both ask for readwrite first.
    - Save backups (opt-in): the "Back up all saves" tar written to `saves/voland-saves-<date>.tar` (one a day, overwritten that day) every 5 minutes and when the page is hidden, only if its FNV-1a hash changed since the last copy.
    - A scan remembers its games in the library under the same keys as `rememberGame`, so a tile launches from the folder with its loose update and DLC.
    - `firmware/` goes through "System files" while any archive in `SYSTEM_FILES` is missing and the folder changed since its last import.
    - `mods/` is installed into OPFS (`mod-store.installMod`) with source `voland-folder` and a fingerprint (file count, bytes, newest mtime), installed again when that changes and removed when the mod leaves the folder.
    - The checklist names still-encrypted NCAs (counted and left out, §1.6), updates / DLC with no game beside them, NCAs outside the three folders and mod folders no game matches.
- **A32 JIT (docs/JIT.md "AArch32").** 32-bit titles run on `CPU_BACKEND_A32_JIT`, the ARM64→WASM JIT's runtime with an A32 front end (`jit_compile_a32.inc`) and the A32 interpreter as its cold path and fallback.
  - `CPU_Backend.aarch32` replaces the backend-pointer test in HLE.
  - `A32_State` overlays `Jit_State`, which gains `isa`.
  - Tested by `a32_jit_diff_test` (Node, 20,000 streams).
  - MK8DX matches the interpreter bit for bit in virtual time and SVCs, and the first 20,000 slices run 2.7x faster.

- **§13, vertex programs on the GPU (stage 1 of GPU vertex shading).** In the WebGPU renderer, a draw whose vertex program translates to WGSL no longer shades vertices on the CPU.
  - **Translation.** `wgsl.c` translates vertex programs (`stage` vertex in `Wgsl_Program_Desc`): ALD/AST on `ain`/`aout` arrays, and VERTEX_ID/INSTANCE_ID from the vertex input. Programs with KIL, IPA, quad ops or texture reads stay on the CPU.
  - **Epilogue.** The epilogue applies to_screen's viewport transform and lower-left flip in clip space (window coordinates × w). It maps outputs to the pixel program's locations, divided by w where the pixel program interpolates perspective-correct.
  - **What the CPU still does:** index fetch, attribute fetch (formats), and primitive assembly. Triangles go out as raw vertices: the ids, then the input vectors, provoking vertex first.
  - **What moves to the pipeline:** clipping and culling, with `cullMode` and `frontFace` taken from the guest. WebGPU judges winding in framebuffer coordinates, y down, which is the CPU's screen space.
  - **First triangle on the CPU.** It is still shaded there once, so that the pixel program's texture probe sees real varyings.
  - **Fallbacks.** Points, lines, untranslatable programs, constant buffers over the 2 MiB data window, and `VOLAND_CPU_VERTICES=1` (voland-cli) keep the CPU path.
  - **Stream version 3** (`docs/GPU_COMMAND_STREAM.md`).
  - **Verification.** `raster3d_test` checks the raw vertices and the cull/front-face mapping against the CPU path's culling. A Silksong 250k-slice stream replays identically with GPU and CPU vertices (presents 300/600/last: no pixel differs by more than 1/255).
- **Textures:** sampling saturates huge or NaN coordinates (`texel_coord`), so no read lands outside a texture.
- **§13, compute (class B1C0), on the reference interpreter.** SEND_SIGNALING_PCAS_B (schedule) runs the QMD that SEND_PCAS_A names.
  - **QMD decode** (`gpu/compute.{h,c}`): from NVIDIA's published QMD v01_07 field layout (open-gpu-doc): program offset, grid, block, shared memory, eight constant buffers.
  - **Program:** header-less code from the program region. It is cached as `SM_STAGE_COMPUTE`.
  - **Execution** (`raster3d_compute`): block by block, as 32-lane groups that `sm_group_run` stops at BAR.SYNC until every group reached it.
  - **Shader features added:** shared memory for LDS/STS (`Sm_Env.shared`; graphics stages keep the per-invocation behaviour), and SR_TID / SR_CTAID.
  - **Interactions:** written ranges re-validate cached textures and GPU surfaces (`raster3d_sync_range`), and software surfaces are written back first.
  - **Why:** SSBU issues ~80 compute launches per frame. Ignoring them left the buffers its final composite reads as zeros, so fights rendered black natively.
  - **Limitations:** in GPU mode the programs still run on the CPU and cannot see GPU-only render targets. WGSL compute is future work.
- **Textures: 3D textures.** They were decoded as 2D, first slice only, so a 3D colour-grading lookup indexed by (r, g, b) always read its b = 0 slice. Every 3D scene in SSBU lost its blue, while 2D menus were fine.
  - **Decode:** every slice now decodes. 3D block-linear addresses come from blocks of one GOB across, 2^block_height GOBs down and 2^block_depth slices deep, in x, y, z order, with GOBs going down y first, then through the slices.
  - **Sampling:** `tex_sample` blends the two slices around r (nearest when not filtering), with the sampler's r wrap.
  - **GPU:** the slices upload as layers of the 2D-array texture, and WGSL's `t_sample` does the same blend when `WGSL_TEXP_3D` is set.
  - **Verification:** the `texture_3d` vector matches the interpreter on WebGPU (Metal). The 3D block-linear layout is still to be confirmed against SSBU's own data.
- **§13, indexed vertex-stage draws (stream version 4).** A GPU-vertex-stage record sends each distinct guest vertex once, plus a u32 triangle list with the provoking vertex first. The executor draws it with `drawIndexed`. Before, each triangle carried three full vertices: about 27 MB per frame of vertex inputs in an SSBU fight.
- **Textures: BC6H (BPTC float, UF16/SF16)** decode from the Khronos Data Format Specification §20.2 (`bc6h_decode_block` in `gpu/bc7.c`). The 14 mode layouts are transcribed from its Table 122, and texels come out as RGBA16F. SSBU lights fighters with BC6H cube maps, which used to be texture misses. Unsigned output matches Pillow's decoder on 49152 random-block channels. Pillow's signed output disagrees on pixels containing negative or very large values, so the signed form follows the specification's text. Missing formats are now logged once per format.
- **Maxwell shaders (SSBU fights):**
  - TEXS/TLDS with bit 59 clear (top byte 0xd0–0xd3) write their results as packed half floats, two per register: (c0, c1) in Rd and (c2, c3) in Rd2.
  - IADD3 (A + B + C with per-operand negation; the register form also has 16-bit halves and a 16-bit shift of A + B) is implemented in the interpreter and the WGSL translator.
  - A negated integer operand (IADD, IADD32I, IADD3, ISCADD, LEA) is its bitwise NOT plus one more carry in, so `0 - 0` carries out; with .X the NOT alone, and the condition code's carry. That is how 64-bit subtractions borrow.
  - CSETP and CSET take every condition a branch does; I2I.CC and PSET.CC set the condition code as FSET.CC does. NVN's compiler tests booleans with `I2I.CC RZ, Rn` and `CSETP.NEU`, which read as always true before 2026-12-22 (Smash Bros. and Mario Kart shaders).
  - Left undecoded, so the unknown-opcode warning names them: IMAD32I, VSETP, VSHR, VSHL and VMAD's negated and .PO forms (no second public source for the encoding).
  - Before this, dozens of SSBU match shaders had undecoded instructions.
  - New `wgsl_test` vectors (`iadd3`, `texture_half`) match the interpreter on WebGPU.

- **§13, SSBU fight speed (browser profile of a real match, serial, pacing off).** Guest code was only 15% of the CPU worker; GPU command processing was the rest.
  - **GPU page table in nvdrv** (`pt_l1`/`pt_l2`): GPU VA → mapping slot at 64 KiB granules, kept exact by map and unmap, so a lookup that misses the last-hit hint is two loads. A granule several mappings share says so and scans. `nvdrv_gpu_translate` went from 31% of the fight to 1%: vertex-stream window reads run past mapping ends, and every failed lookup used to scan all 16384 slots.
  - **GPU stream publishing:** a closed record publishes once 1/8 of the ring is unpublished. Before, the producer published only when the 4 MiB ring was full, so the GPU worker idled while it filled and the producer stalled while it drained (1740 stalls in 43 s; 7 after).
  - Together: 3.4 → 4.8 fps in the fight, 804 → 1127 slices/s. Compute on the CPU (24%) and vertex fetch and assembly (~40%) are what remain.
  - **Parallel mode:** every SVC, and so all of this GPU work, runs under the kernel lock. With 3 cores in an SSBU match the cores waited on it 45–73% of the time.
  - **GPU work outside the kernel lock** (docs/PARALLEL.md "GPU work"): a GPFIFO submission takes a GPU lock and releases the kernel lock while the commands run. nvmap and address-space ioctls, the multimedia engines and VI's composite take the GPU lock. Lock order is kernel then GPU, always.
  - **Compute blocks on the renderer's workers:** a dispatch's blocks are shared out, each worker with its own lane groups and shared memory (blocks of up to 256 threads). Programs that sample textures stay serial. `raster3d_test` runs 8 blocks on 1 and 4 workers.
  - **GPU vertex stage, by vertex ids:** the assembler hands triangle ids straight to the record. Each distinct vertex fetches only the inputs the translated program reads, with no vertex cache or `Vertex` copies. 32-bit float attributes are copied as they are.
  - **WGSL: I2I with abs/neg** (sign-and-magnitude, exact against the interpreter's 64-bit arithmetic). 68 SSBU vertex programs failed to translate for that alone and shaded on the CPU. A `wgsl_test` vector covers it.
  - **GPU ring 16 MiB** (was 4): a fight frame streams ~24 MB, and the producer stalled whenever the GPU worker paused.
  - Fight: 3.4 → 7.1 fps across these changes, 804 → 1693 slices/s (serial, pacing off). What remains: CPU attribute fetch (~31%) and stream volume (168 MiB/s).
  - **Vertex pulling (stream version 5,** docs/GPU_COMMAND_STREAM.md): vertex-stage records carry each stream's raw bytes over the record's vertex ids, and the WGSL vertex program decodes its inputs (`vfetch`). The CPU no longer fetches or decodes attributes. `fetch_attribute` and its window refills, a third of the CPU worker, are gone from the profile. The decoder matches `raster3d_decode_attribute` on 254 format cases on Metal (`vertex-pull-vectors.mjs`).
  - **The executor flushed before every texture write** ("earlier draws read the old contents"): a submit and both staging uploads per upload, many times a frame. It now tracks the textures the unsubmitted commands touch (attachments, sampled textures, copies, clears, mip builds) and flushes only when the written texture is one of them. Staging uploads pass offset and size instead of copying with `slice`. The GPU worker went from ~78% busy (`writeBuffer` 53%, `writeTexture` 20%) to 13%.
  - Fight: 8.0 → 11.0 fps (serial, pacing off). The CPU worker is now mostly guest code (JIT 40%) and compute (14%).
  - **Texture handles without a first triangle:** a pixel program without TEX.B takes every handle from its texture constant buffer at an index the instruction names. So does one whose TEX.B, TMML.B, ... handles all come from fixed places in constant buffers (`wgsl_trace_handle`, 2026-12-22). Those draws now read the handles directly, with no CPU shading of three vertices and no probe run of the pixel program. That was ~43% of the remaining interpreter time, and it also covers texture instructions on paths the probe pixel did not take. TEX.B programs still probe (`gpu_stats.probe_runs`).
  - **The owner's default (3 cores, pacing on) in an SSBU match: 12 fps** (steady 14–15), from the ~4 the owner saw. Kernel-lock waits went from 45–73% to 0%. The IPC request/response became per host thread, after the first 3-core run crashed at boot (docs/PARALLEL.md "GPU work").
  - **JIT: TBL/TBX inline** (`i8x16.swizzle` per table register, the index minus 16 k; TBX keeps Vd past the table). It was the commonest SIMD instruction left to the interpreter in an SSBU fight (13 M calls in 250k slices). `jit_diff_test` generates it, and a mutation (no index offset) is caught.
  - **JIT: FADDP (vector) and FMUL (by element, scalar) inline** under the existing FADD/FMUL exactness guards: 2.9 M and 5 M interpreter calls in the same SSBU window. `jit_diff_test` generates both. A mutation of each (adding the even lanes twice, ignoring the element index) is caught. Fixed along the way: the FADDP generator edit had gone into `gen_system`'s switch, so the new forms were never generated.
  - **Pulled triangle lists in bulk:** without flat varyings, neither a triangle's vertex order nor its provoking vertex matters. After the first triangle (which prepares the draw), whole triangles of an index chunk go into the record as the guest ordered them, with one span check per chunk instead of the assembler per index (`gpu_stats.bulk_triangles`). Restarts and over-wide spans fall back to the assembler. Fight: 11.2 → 13.4 fps (serial, pacing off).
  - **Vertex programs that sample textures run on the GPU.** Their handles come statically from their texture constant buffer (no TEX.B) and join the draw's bindings (one table for both stages). The program is translated again with them. Implicit LOD is level 0 (plus any bias), the textures and samplers are visible to the vertex stage, and TEX.B and TMML stay on the CPU path. `raster3d_test` draws with a texturing vertex program. The WGSL (pulled and not, with and without a hardware sampler) compiles on Metal (`validate-wgsl.mjs`, which takes `WGSL_VECTORS_GPU=metal`). Left on the CPU in SSBU: the vertex programs with LDG (global memory). On Mushroom Kingdom U's coin battles they dominate the frame (~4 fps).
  - **Program cache 64 → 160 slots** (+9.4 MB). Vertex, pixel and compute programs share it, and an SSBU fight evicted and re-decoded programs every submission: `sm_program_decode`, `sm_hash` and the reads were ~5% of the frame and `raster3d_draw` 7%. Now decodes are gone from the profile and `raster3d_draw` is 2%.
  - **Vertex programs with LDG run on the GPU.** NVN's storage buffers have a fixed shape: the address is `IADD Rlo = Rx + c[s][o]` (carry out) and `IADD.X Rhi = RZ + c[s][o+4]`, and the descriptor holds the size at `c[s][o+8]`. `wgsl_find_globals` matches each LDG's address to that pattern, searching back through straight-line code; flow-stack pushes don't block the search, but branches, branch targets, predicated writes and multi-register loads do. The draw then copies each buffer (up to 256 KiB in all) into its data with a {base, size, offset} table at `WGSL_DRAW_GLOBALS`. The WGSL bounds-checks the 64-bit address and reads zeros outside the buffer, as `env_global_read` does. Buffers that are unbound, empty or too large stay on the CPU, and so do STG, LD and ST. Also new: a vertex program whose constants and buffers exceed 4 KiB per vertex of the draw shades on the CPU (copying a 64 KiB constant buffer and replaying it costs about as much as shading ~16 vertices). SSBU's UI quads index a 64 KiB constant buffer, and copying it per draw cost 6.2 GB over the title sequence (draw records 368 → 2955 ms in replay); with the check, the data stays at 159 MB. (A first threshold of 256 bytes per vertex sent mid-sized fight draws to the CPU: CPU vertex shading rose to 21% of the CPU worker. At 4 KiB it is 1.8%, and the fight runs at 12.9 fps.) Verified: `raster3d_test` draws with a storage-buffer vertex program and checks the CPU fallback for an empty buffer. With the size check disabled, SSBU's title sequence replayed on Metal matches the CPU-vertex replay pixel for pixel at every 250th present (2025 presents).
  - **JIT: FP fast paths without FPSR.IXC.** SSBU runs with IXC clear almost always (19.2 M of 20.5 M direct SIMD&FP calls to the title screen), so the exactness guard sent nearly every FADD/FMUL/FSUB and int↔FP conversion to softfloat. The fast paths now check whether the result was exact natively and set IXC themselves when it was not (docs/JIT.md, "Exactness instead of a set IXC"). `jit_diff_test`: 300k streams pass; five seeded mutations are caught.
  - **One-block compute dispatches split across the workers.** SSBU's compute dispatches are mostly one block of 256 threads (GPU skinning: what they write is read back as vertex streams, 269 of 276 MB in a fight). Parallel compute shared out whole blocks, so these ran on one thread. A single block's eight lane groups are now shared out between barriers: each phase runs every group to its next barrier on the workers, with the block's shared memory common to all (as warps share it). `raster3d_test` runs one block on four workers. A mutation that loses the barrier hand-off is caught. Draws reading compute output are counted (`gpu_stats.compute_fed_*`).
  - **Compute on the GPU (stream version 6, docs/GPU_COMMAND_STREAM.md "Compute and storage buffers").** Compute programs translate to WGSL compute shaders. Global memory is a few windows, looked up by address at run time (NVN's storage-buffer descriptors at c[0][0x310]). Barriers become phases that meet in uniform control flow, and shared memory is `var<workgroup>`. Each window is bound as a GPU buffer mirroring guest memory (`core/gpu/gpu_mirror.{h,c}`): pages are uploaded by hash once per submission, and the pages a dispatch writes become GPU-owned (what the guest writes beside a dispatch's bytes goes up in blocks of 256 bytes, and GPU-owned pages are copied when a mirror is replaced: stream version 32). Draws pulling vertex streams from GPU-owned pages read the mirror (`WGSL_VSI_RESIDENT`, binding `R`), and so do vertex and pixel programs reading global memory with GPU-owned pages; a pixel program that only stores to memory (every channel masked) stores into the mirrors on the GPU (stream version 14, "Draws on GPU mirrors"). A program's first two dispatches run on the CPU and record which windows it writes. A run that wrote nothing does not count, up to 32 of them, unless the program reads another dispatch's output; the storage buffers its stores name count as written too. A program that reads global memory outside its windows stays on the CPU; one that writes there, or has a store naming a storage buffer past the sixth, runs on the CPU too, except while one of its windows holds a dispatch's output: then it runs on the GPU and that one store is lost, because guest memory has only an old copy of its input. What a DMA copy, an inline upload or a dispatch on the CPU writes into a GPU-owned page takes back only the 256-byte blocks it touches. A dispatch skipped by the memo has its output uploaded again if the GPU drew or wrote over it since. Textures, votes and shuffles stay on the CPU. `?gpucompute=0` or `voland-cli --no-gpu-compute` turns it off.
    - **Global atomics and warp shuffles/votes (2026-11-11).** ATOM/RED on 32-bit words run on the GPU: such a program's windows are `array<atomic<u32>>`, and each update is a compare-exchange loop around `sm_atomic`'s rule (64-bit atomics stay on the CPU). Pixel programs (2026-12-22): an atomic changes nothing in a helper invocation or past a discard, and WGSL leaves its result open, so a loop waiting for an exchange could hang the GPU there. They use WGSL's own atomics (ADD, unsigned MIN / MAX, AND, OR, XOR, EXCH); the other operations and ATOM.CAS loop a bounded number of rounds, counted only while the word keeps still, so competing pixels keep their updates. Compute and shared memory have no such invocations and keep the plain loops. SHFL and VOTE use WebGPU `subgroups` when the adapter's subgroups are exactly 32 lanes, a warp (Apple silicon's are). The GPU worker reports it as `GPU_DEVICE_SUBGROUPS` in the compression mask. They translate only in unpredicated form, in programs with no conditional control transfer, so every lane reaches each one in the same dispatch-loop round. Deviation: WGSL's uniformity analysis cannot see this through the dispatch loop, so `subgroup_uniformity` is switched off for these modules. Vectors `cs_atomic` and `cs_subgroup` (`wgsl_compute_test`) match the interpreter on Metal. TOTK's 9ea1e8b1 (a TLDS + SHFL reduction + RED.MAX) now runs on the GPU, where it reads the real target; on the CPU it read a stale guest copy of a GPU-drawn surface (no readback).
    - Verified:
      - `wgsl_compute_test` vectors (global memory, wide accesses, shared memory across a barrier, and SSBU's skinning program on random data) match the interpreter on Metal (`compute-vectors.mjs`);
      - `raster3d_test` profiles, dispatches and pulls a draw from the mirror;
      - two CLI runs of SSBU to a fight, with GPU compute and without, replay to identical frames at four of five fight presents (the fifth differs only in a loading screen's ember particles).
    - Found on the way: the descriptors must be read from guest memory, because the program's copy of c[0] ends before the last buffer's size.
    - Measured on a restored fight save state (same scene both runs): 17.1 fps vs 15.3 without (+12%).
    - What is left: every CPU-owned page is hashed per submission (6.2 M pages hashed in the CLI run), and there is no write-back, so the guest never sees what GPU dispatches wrote.
  - **Asynchronous GPU (docs/ASYNC_GPU.md), on by default in the browser** (`?gpuasync=0` turns it off; native and CLI runs stay synchronous). GPU command processing was 38.6% of the CPU worker in an SSBU fight, and it ran inside the submitting guest thread's ioctl, so every guest thread waited for it. A GPU thread (`core/gpu/gpu_thread.{h,c}`) now runs GPFIFO submissions, presents and frame ends in order from an 8 MiB queue. Syncpoint fences are promised at submit (flags `0x100` increment value and `0x2` fence get) and reached on the GPU thread; `min` and `max` are atomics. When no guest thread can run, the run loop waits for the GPU in host time instead of jumping virtual time. Turn it on with `?gpuasync=1`, `voland-cli --gpu-async` or `emulator_set_gpu_async`. Deviation, stated: the guest now sees GPU work take time, so runs are not deterministic, and synchronous mode stays the default for tests. Synchronous submissions now promise exactly what the flags say (one per SSBU submit; before, two).
    - Measured, SSBU Battlefield-type fight, serial, pacing off, on an M1 (4 performance cores): 13 fps synchronous; 18.2 fps asynchronous, 20–22 steady, with one-block compute split. Without the split the GPU thread was the bottleneck (80% busy, half of it serial compute) and async gained nothing.
    - Also: `?rworkers=N` sets the renderer's thread count (tuning), `perf.mjs` drive gets `slices N`, and `voland-cli --measure-seconds` prints each guest thread's share of cycles.
    - Default threads per title: on an M1 with the GPU thread, SSBU fights run at 18–22 fps serial but 9.5 on three cores, while Silksong runs at 22.6 on three cores and about 19 serial. "Automatic" now picks serial for titles in `SERIAL_TITLES` (cpu.worker.ts; SSBU) and three cores otherwise. Hollow Knight matches between sync and async.
    - Diagnostics: `emulator_dump_threads` logs every guest thread (state, wait, frame chain). In the browser it is `window.__VOLAND_DEBUG__.dumpThreads`, the `perf.mjs` drive command `threads`, and automatic when `perf.mjs` sees a crash. `__VOLAND_DEBUG__.setEnv(name, value)` sets a core debug variable mid-run (`VOLAND_LOG_LEVEL=debug|info` switches the log level, so a few seconds of the `[ipc]` call trace can be taken around an event), and `__VOLAND_DEBUG__.unplugControllers(ms)` reports every controller as unplugged for that long. With `VOLAND_PC_HIST=1` (`?env=`) each thread also shows how many of its runs ended at the budget and otherwise, and the heaviest 256-byte code blocks among the budget-ended runs' stop PCs (an unbiased sample of what it executes); each dump resets them, so two dumps around a measurement give that window's split. Hollow Knight in the Crossroads: the main thread had no hot block (spread game logic), and the spinning thread was a different one.
  - **JIT: XTN(2), SHL (immediate) and SHRN(2) inline** (shuffles and SIMD128 shifts; 1.6 M + 1.6 M calls in the window). Generated by `jit_diff_test`, and an off-by-one SHRN shift is caught.

- **Silksong saves (the abort on every save is fixed).** Every save (bench, death, Save & Quit) threw `std::system_error: clock_gettime(CLOCK_REALTIME) failed`. `VOLAND_EXCEPTION_SCAN` now prints the C strings on the crashing stack, which showed libc++'s terminate message. A read watch on the time shared memory (`VOLAND_WATCH_TIME`, interpreter) then showed the SDK's steady clock reading a "continuous adjustment" record at 0xD0 that Voland left zero:
  - 0x38 bytes per copy: five s64 values a–e, then the clock source id at +0x28;
  - the steady time is now_ns + max(((now_ns − a) · b >> c) + d, e);
  - with the source id zero, it matched no clock context and the clock read failed.
  The record is now written with Voland's source id and the steady clock's base in d and e (nanoseconds; a, b and c are zero, so the rate is not adjusted). Verified: the bench save that used to abort writes and commits `user1_1.0.27776.dat`, and the game keeps running (native, interpreter). `services_test` checks the record.
- **Fixed-function state (§13, stream version 25; docs/GPU_COMMAND_STREAM.md).** In both renderers:
  - User clip planes (USER_CLIP_ENABLE / USER_CLIP_OP) clip or cull where the vertex program writes the distance; on WebGPU through `clip-distances`, else a discard.
  - Dual-source blending; on WebGPU with `dual-source-blending` and one float target, else the second colour counts as 1 (logged).
  - Points take the size their vertex program writes (ATTRIBUTE_POINT_SIZE) and have coordinates (POINT_SPRITE, POINT_SPRITE_SELECT's origin).
  - An odd strip triangle's provoking vertex under PROVOKING_VERTEX FIRST is its first in the strip (it was its second).
  - *Deviations, WebGPU path:* it has no constant-alpha factor (the blend constant is the alpha in every component; a draw using both keeps the colour, logged), one stencil reference and mask pair for both faces (a second record where they differ, which draws a vertex-stage draw's front faces before its back ones), and no depth bounds test (the software renderer has it; logged). Points of a vertex program that samples textures, reads memory or pulls a stream the GPU wrote stay one pixel large: on the CPU it could read stale copies. For the same reason, and above 4096 vertices, such a draw is not culled at user planes and is clipped only at those that fit its varyings (logged). The legacy texture coordinates POINT_SPRITE_SELECT can generate, alpha to coverage and API-mandated early depth are honoured by neither (the last two logged).
- **Fixed-function state (2026-12-25).** Points and lines have no faces: they are never culled, take the front face's stencil state and no FILL polygon offset, whichever way their quads wind. Before, a line under the usual FRONT_FACE CCW with cull back was not drawn at all, and a one-pixel point list with an offset left on made an invalid WebGPU pipeline. A draw with its pixel stage off now writes depth and stencil through a built-in empty pixel program instead of being skipped. SET_RASTER_ENABLE has its power-on value 1, and 0 discards every primitive after stream output. Save states are version 2 because of that register: an older state could hold 0 there and would draw nothing.
- **Copy engines** (2026-12-25): a copy-engine line of any length is moved in pieces of whole elements (a buffer cleared by a remapped fill of constants is one long line; it no longer reads its source). Block depth and slice of 3D textures are honoured by the copy, inline-to-memory and 2D engines. A copy re-validates only the blocks it touches; one that covers part of a block row of a colour target the GPU drew reads that target back first (`raster3d_gpu_read_back_target`: same base, row width and block shape, drawn since its last read-back), so what was drawn beside the copy stays. A 2D copy left to the CPU reads back a block-linear source, and a depth copy onto memory last used as a colour target stays on the GPU. A depth copy counts as newer than guest bytes written over its destination before it, so a Z16 one is still read back.

### Changelog v3.73 → v3.74 (summary)

- **§15, per-title saves:** fsp-srv fills program id 0 in a title save's attribute with the running program's id; a save keyed with 0 by older builds is taken over by the first title that opens it (its committed archive is renamed, and the web mirror removes the old stored name).
- **§15, save browser:** the shell's Save data panel browses, edits, adds (files and dropped folders), downloads and deletes each game's save files; `put-save` / `delete-save` / `list-saves` lifecycle messages.
- **§15, save states:** the whole machine saved and restored (`emulator_savestate_*`, `workers/savestate.ts`, the player bar's Save state). States load in the same build and memory layout only. A state also carries a key of the core's function table and constants (2026-12-23, `coreBuildKey`): its memory points at both, and a build that only moved them used to pass the layout check and then crash.
- **§13, pipeline cache:** WGSL modules and draw-pipeline specs persist per title in OPFS (`workers/shader-cache.ts`) and are built again when the title loads: the newest 1,000, synchronously, a batch at a time (`createRenderPipelineAsync` brought Chrome's GPU process down). The prewarm stops when pipelines go through at under 20 a second. That means the system's shader cache is cold, for example after a Chrome or macOS update, and the GPU process is compiling them one by one. Left running, it stalled Tears of the Kingdom's first frame by 1-4 minutes on an M1. The rest are then built when scenes ask for them. Pipelines are keyed by a WGSL content hash, not by the stream's per-session shader ids. Entries are kept in order of last use, so "newest" means most recently drawn with, and the prewarm builds the newest first. A session appends what it adds or uses to a journal beside the cache file. The journal is folded into the file when the title opens, once it reaches 4 MiB. Rewriting the whole file during play stalled the GPU worker: Super Mario Odyssey's is 148 MB, with about 190 ms of serializing per rewrite on an M1.
- **§13, compile stalls:** the default is a limited Skip, not Stall: a draw whose pipeline is still being built is dropped when all its targets were drawn in each of the last 2 frames or in half of the last 8, and stalls otherwise (`?skipbuilding=0` restores Stall everywhere). Up to 1000 cached pipelines (was 512) are built when a title loads.
- **§13, live pipeline cap:** at most 1,200 render pipelines are live (Chrome's GPU process fell over near 1,900); past that the least recently used go and are built again if drawn with. Every pipeline enters as the most recently used (`workers/pipeline-lru.ts`). Until 2026-12-09 one built ahead of its draw entered unstamped, which the eviction read as the oldest: with the cap full it was dropped on arrival, its draw was skipped and asked for it again, for good. Mario Kart 8 Deluxe fills the cap about 12 minutes in. After that its menus lost cup emblems, course thumbnails and kart parts, with roughly 200 draws skipped and 10 pipelines rebuilt every frame (670,000 evictions in a 36-minute session).
- **§12, address spaces:** all four NPDM types are laid out: 39-bit, 36-bit, and the two 32-bit types (in [2 MB, 4 GB); "no reserved" drops the 1 GB alias region for a 2 GB heap). AArch32 programs (NPDM 64-bit flag clear) are refused at bootstrap with a plain message, because Voland has no A32/T32 CPU backend yet.
- **Super Smash Bros. Ultimate bring-up (first steps):**
  - `svcCreateTransferMemory` accepts module `.data`/`.bss`. SSBU hands a service a static buffer at start-up.
  - nvdrv holds 8192 nvmap handles and 16384 GPU mappings. SSBU maps hundreds of buffers twice. Translation scans only the used slots and tries the last hit first.
  - `audout` GetReleasedAudioOutBuffers writes nulls past the released entries, as Horizon does. The SDK returns slot 0 unchecked, so SSBU's mixer otherwise filled a stale pointer.
  - New `mii:e`/`mii:u` service: an empty database, and BuildDefault/BuildRandom return Voland's own neutral CharInfo.
  - `lm` decodes log packets: a title's own messages, with file, line and function, appear in Voland's log.
  - The shared font gains U+25A1 □ and U+25A0 ■ (`tools/fonts/add-fallback-glyphs.py`, drawn by Voland; Noto Sans is OFL, so modification is allowed). SSBU's font engine (`nn::fontll::ScalableFontEngine`) asks for □ as its fallback glyph and dereferences the result. The fs service logs the path of every missing file at debug level.
  - The shared font has controller-button glyphs (`tools/fonts/add-button-glyphs.py`, 2026-12-15; shapes drawn by Voland, Noto letters): A/B/X/Y at U+E000-E003, U+E0A0-E0A3 (hollow) and U+E0E0-E0E3, the shoulder buttons, d-pad, + and - at U+E0E4-E0F0 (shoulders also U+E0A4-E0A9), and the U+E092/E093 arrows. Titles print button prompts as these private-use characters; without them SSBU showed □ for every button ("L+R+A Reset Positions" in Training). The codes were read out of SSBU's own strings in guest memory; the other U+E0E4-E0F0 ones are the table homebrew uses.
  - **BC7 textures decode** (`gpu/bc7.c`, from the Khronos Data Format Specification; tables extracted from it). They used to show magenta. Verified identical to Pillow's independent decoder on 4096 random blocks covering all modes; `bc7_test` keeps 64 of them.
  - **`hwopus`**: Opus packets decode through the vendored libopus 1.5.2 (decoder only, fixed point, `core/third_party/opus`). **Deviation:** the plan allowed no third-party code in `core/` besides LZ4; an Opus decoder is a large, well-specified codec (RFC 6716) and the reference decoder is the right tool. It is built without its allocators: each decoder object takes a run of slots in a fixed pool inside `Hwopus_State` (16 x 44 KiB, so decoders are part of the Emulator and of save states, and nothing is allocated per packet). Single-stream (1-2 channels) and multistream (up to 8 channels) layouts decode; a larger layout, or an open with the pool full, falls back to the right count of silent samples (RFC 6716 TOC) so the title keeps running without that stream's sound. The `...AndReset` / `DecodeInterleaved` forms reset the decoder when their flag is set. `VOLAND_OPUS_STATS=1` (also `?env=` on the web) logs the peak and RMS level of every 500 decoded packets; Tears of the Kingdom's opening decodes 13k+ packets through 8 decoders at peaks up to ~12k, RMS ~100-1600.
  - Status: skipping the opening movie with A reaches SSBU's **title screen** ("PRESS ANY BUTTON"), then the "How to Play" attract video.
  - Status: SSBU now loads a 9 MB runtime NRO through `ldr:ro` (nn::ro links it) and starts drawing, and with the font fix runs past 600k slices: it loads six more modules, then plays its opening movie, which is VP9 (NVDEC application 9). Only H.264 was decoded then, so the movie showed black; since 2026-10-23 VP9 decodes (§13) and the movie plays in the browser.
- **§12, `ldr:ro` LoadModule:** `MapManualLoadModuleMemory` maps an NRO and its .bss buffer at a free 2 MB-aligned address past the TLS/IO region (.text RX, .rodata R, .data/.bss RW; the buffers are inaccessible while mapped). The guest's nn::ro links the module. QueryMemory reports module code static or mutable. Unmap undoes it. SSBU loads fighters this way.
- **§12, offline stubs:** `prepo`, `friend`, `bcat`, `caps:su/u` (photos since v3.75: "The Capture button"), and `fatal:u` answer as a signed-out console (`hle/services/social`); `nfp:user/sys` is the virtual amiibo reader (§21, `hle/services/nfp`). `fatal:u` stops the process as crashed. See docs/NEW_GAMES.md for bringing up a title.
- **Compatibility report:** the core keeps every distinct warning/error line with a count (`log_distinct_problems`, up to 256 lines). The player area's Compatibility report combines it with renderer counters, run state, speed, browser and GPU into one text to copy or save. It is the first thing to ask for when a new title misbehaves.
- **JIT code cache: measured, deferred.** Booting Silksong to the title (about 500 s of worker time, `?pacing=0`) spent 4.1 s in JIT codegen and 6.6 s in module compile/install, about 2%. A persistent cache would also need per-title pinned ASLR, because emitted modules bake in guest PCs, plus per-pthread module installation. It is not worth it until compile time is a larger share.
- **§15, game library:** loaded games are remembered as file handles and launch from tiles in one click.
- **§18, remapping:** every Switch control can be rebound to a keyboard key or standard-gamepad button from the controls panel; kept per browser.
- **Web fullscreen:** the game canvas itself goes fullscreen (the screen box it is pinned over has nothing to show, so fullscreen was black).
- **Diagnostics:** every IPC command that fails is logged as a warning (it shows in the web crash report).

### Changelog v3.72 → v3.73 (summary)

- **§24, stack sizes:** `-sSTACK_SIZE=1048576 -sDEFAULT_PTHREAD_STACK_SIZE=1048576` (Emscripten's default is 64 KiB). The WGSL translator, reached under a draw that is itself under an SVC, overflowed the 64 KiB stack into dlmalloc's static state. The symptoms were spurious 8 GiB sbrk requests and null-function traps on the JIT path, which is a frame or two deeper. Memory stays fixed (§4); the heap starts about 1 MiB later, plus the pthread stacks.
- **Kernel:** heap and physical-memory release frees contiguous runs, and the page allocator's freelist holds 4,096 runs and merges both neighbours. Silksong crashed when walking past slice 5.48M, because UnmapPhysicalMemory freed page by page into a 16-run freelist.
- **Web texture pool:** 256 MB (was 512). GPU mode frees decoded copies after upload.
- **Video:** with no decoder consuming the NVDEC ring, the producer drops requests instead of waiting. It used to hang under Node and in browsers without WebCodecs.
- **Scheduler:** short polling sleeps coalesce to the next non-poller event (on by default; `--no-poll-coalescing`, `?polls=0`). Guest-visible timing is unchanged apart from poll counts.
- **Web:** the keyboard is player 1 from page load (Silksong no longer loops its controller applet at boot), plus a tap minimum hold and a slow-speed audio time-stretch.
- **JIT:**
  - Per-function translation cache, and regions that span calls into small callees.
  - Asynchronous compilation exists but is opt-in: it measured slower than synchronous (14.9 vs 18.0 fps at the title).

### Changelog v3.71 → v3.72 (summary)

- **The web build defaults to the JIT** (`web` preset: `CPU_BACKEND=jit`, docs/JIT.md). The new `web-interpreter` preset keeps the interpreter, which remains the JIT's differential reference.
  - Silksong in Chromium on the real GPU, title screen: about 11–12 fps (interpreter: 7–7.7).
  - Gameplay at slice 4.8M with the recipe: 8.0 fps (interpreter: 3.1), rendered correctly.
  - Boot to gameplay: 609 s of worker time (interpreter: about 1,300–1,600 s).
  - Under Node the same build is 1.72× faster with identical virtual time and SVC counts.
  - Parallel guest threads (`parallel.c`, 3 cores by default with the interpreter) are gated by `CPU_Backend.supports_multicore`; the JIT runs serial until its code cache is per-thread.
- **Texture change detection:** a sampled hash each frame, the whole hash every 30 frames or after copy-engine writes. GPU mode releases decoded copies after upload. Gameplay with the interpreter went from 0.78 to 3.12 fps, because the 512 MB web texture pool no longer thrashes. A texture whose whole hash finds a change its samples missed is then *watched*: one of 16 stripes is hashed every frame as well (`RASTER_TEXTURE_STRIPES`). Tears of the Kingdom writes glyphs into an 8 MB font atlas between the samples. The periodic whole hashes, 4 MB a frame in draw order, reached that atlas up to 141 frames late, so place-name banners showed with letters missing. Super Mario Odyssey and Mario Kart 8 Deluxe watch no texture. Tears of the Kingdom (its atlas), Super Smash Bros. Ultimate and Animal Crossing watch a few, 0.3-0.5 GB of stripe hashes a session, with no fps change in the suite (2026-11-30). A texture that was seen changing is *watched*: some of its 16 stripes are hashed every frame too, as many as the frame time allows. Since 2026-12-26 pitch-linear textures (memory the CPU writes: font atlases) are watched from their first frame, and a watched texture back after a break has all its stripes checked at once; before, the first new letters of a menu could stay blank for 30 to 120 frames.
- **Also landed:**
  - Mipmaps.
  - Executor pass and bind-group batching.
  - SHFL register operands.
  - Integer copies and clears.
  - The browser run-loop yield (title +55%).
  - NVDEC/VIC groundwork with a WebCodecs video worker and a `video` layout region (§4).

### Changelog v3.70 → v3.71 (summary)

- **WebGPU renderer (§13), on by default in the browser.** The software renderer's front half stays on the CPU: vertex programs, assembly, clipping, the viewport transform and culling. Screen-space triangles, with varyings pre-divided by w, stream to the GPU worker through the `gpu_ring` region (`docs/GPU_COMMAND_STREAM.md`, `gpu_stream.h`, `gpu_records.h`).
  - **Pixel programs** are translated to WGSL (`core/gpu/wgsl.{h,c}`) with the interpreter's semantics. Straight-line code is emitted directly. Branchy code is emitted as WGSL `if`/`loop` (2026-11-24): the flow stack is resolved at translation time, loops are natural loops with one exit, and branches nest at their immediate post-dominators. A BRX whose jump table the draw's constant buffers hold (LDC c[slot][SHL(IMNMX.U32(x, n), 2) + off] before it, or a run of valid targets) becomes an if-chain over its targets (2026-12-20; the table words are part of the shader key, `wgsl_resolve_brx`): Pokemon Scarlet's 1080p lighting pass went from a 727-case dispatch switch at ~280 ms a frame on an M1 to ~25 ms. A program that does not fit (a block reached with two flow stacks, CAL/RET, a BRX with unknown targets, a loop with two exits, compute programs) runs in the pc-dispatch loop with one-lane flow stacks, as every branchy program did before; `VOLAND_WGSL_DISPATCH` forces that for all. Metal compiles the structured form faster (Mario Kart 8 Deluxe's first race: 16.4 s waiting for pipelines against 22.0 s, every program structured). Deviation: a pixel program's KIL and faults inside structured loops set a flag and the `discard` comes after the outermost loop - Apple's compiler (through Tint) drew nothing from a loop holding a `discard`. Quad ops become `dpdxFine`/`dpdyFine`.
  - **Textures** are read with `textureLoad`, with wrap, border, bilinear, depth compare and swizzle done in-shader from per-draw constants. A hardware sampler is used where it is exact: filterable formats with WebGPU wrap modes, and cube maps filtered across their edges. A bindless handle (TEX.B, TMML.B, ...) loaded from a fixed place in a constant buffer is read there (`wgsl_trace_handle`, 2026-12-22); others are found by running the pixel program once on the CPU per draw (a probe); such a draw's instances cannot merge.
  - **Render targets** live only on the GPU. vi presents of them and 2D-engine blits from them become PRESENT/COPY records, matched through a new `Gpu_Memory.translate` (GPU VA → guest VA).
  - **Executor** (`platform/web/workers/gpu-executor.ts`): one encoder per batch; uploads flush the batch (queue-timeline order); buffer sets rotate.
  - **Stream output** (transform feedback, 2026-12-20): a draw with `SET_STREAM_OUTPUT` on runs its vertex program on the interpreter first and writes the outputs its layout selects into each enabled buffer, primitive by primitive from the load write pointer, until the buffer is full. This happens on skipped frames too and whether or not the draw rasterizes, because later draws read the buffers. Pokemon Scarlet skins its characters this way (about 18k vertices a frame on its title screens); before, every character drew from all-zero buffers. Limits: stream 0 only, and primitive restart is not split. **On the GPU** (2026-12-23, stream version 30): in GPU mode such a draw becomes a compute dispatch when it is a plain list (vertices in order, no index buffer) and its program only reads its streams and constant buffers. The program's stream-output form (`Wgsl_Program_Desc.stream_out`) pulls its streams from the vertex pool and stores the outputs there, where later draws read them. Deviation: guest memory keeps its old bytes, as after a compute dispatch, so a guest CPU that reads its own streamed-out vertices sees old ones. The pool remembers which words dispatches wrote and the guest's old copy of their pages: only the words the guest changes since go up, and are the guest's again. Once it changes one vertex word of a buffer, that whole buffer is the guest's again, in every page it reaches (new geometry may repeat old words). A page nothing drew from or wrote for 8 frames gives its record up when another page needs it, and is loaded from guest memory at its next use. For that reason a buffer's first stream output, or the first in 8 frames, still runs on the CPU, into guest memory: a game may make a body's shape once and read it for minutes. A first one whose own vertices are only in the pool is the GPU's all the same. A guest that writes back exactly the bytes its memory already held is not noticed; the first stream output's own bytes are normally there, so this needs the game to repeat its vertices. Slots with streamed-out words are not reused for 600 frames. When anything but a pooled vertex stream reads those words (a draw with its vertices on the CPU, a storage buffer, a compute program, a DMA copy, a stream output on the CPU), that read sees the old bytes, and the program that wrote them streams out on the CPU from then on (logged), or for 600 frames when the reader was only there for want of room in the pool. A save state holds the old bytes too: a model is right again once the game skins it, which is every frame in the games seen. Every other stream-output draw runs on the interpreter as before. `VOLAND_STREAM_OUT_CPU=1` sends them all there (A/B). Pokemon Scarlet's academy classroom, about 600 such draws a frame, went from 9.0 to 28.8 fps on an M5; the cafeteria after it runs at 28-30.
  - **Indirect draws** (2026-12-21): a GPFIFO entry whose length is exactly the words the previous entry's last method still lacks is that method's data (`gpu_channel.c`, `entry_is_arguments`): the arguments of an indirect draw, in the buffer a compute program wrote them to. They are read when they are decoded, not when the submission was captured, because a dispatch earlier in the same submission may write them. Any other entry starts a fresh method. nvdrv hands a long submission over in pieces (`GPFIFO_CHUNK_ENTRIES`), so the channel keeps its decoder between the pieces of one submission and forgets it only at the end (`more` of `gpu_channel_submit_words`): Scarlet sends up to about 5500 entries at once, and a cut between a method and its arguments lost that draw. Pokemon Scarlet draws most of its outdoor scenery this way (trees, fences, flower beds, rocks); before, those draws were dropped. When the pages hold a compute program's output that exists only in a GPU mirror, that program goes back to the CPU from its next dispatch (`raster3d_cpu_reads`), so the first such draw may use an old copy. Limit: other CPU readers of GPU-owned pages (index buffers, constant buffers, copies, dispatch grids) do not check yet.
  - **Compute with atomics on the workers** (2026-12-21): in GPU mode the workers share the blocks of a dispatch run here whose program uses ATOM or RED, one lock held over each update (`Sm_Env.atomics`). Blocks then meet in an order that varies, as on hardware; the software renderer, whose output is the same for every worker count, still runs them in order. Pokemon Scarlet's scenery culling runs this way, as the CPU reads the draw arguments it writes.
  - **Lanes meet again** (2026-12-24): in the shader interpreter, lanes that part at a branch go on as one group where they meet, as on hardware: after SYNC, BRK, CONT or RET the group furthest inside (calls, then blocks; of equals the one furthest back) runs next, and groups at one instruction with the same stacks join (`maxwell_shader.c`, `next_warp`). Before, each part ran the rest of the program alone, at the cost of all 32 lanes a step. Pokemon Scarlet's culling (7,800 objects a frame) went from 5.5 to 2.3 ms on an M5, with the compares, carries, shifts and logic operations done as vector loops too. Votes and shuffles see more lanes at once than before.
  - **Uniform buffers by address** (2026-12-24): a compute program binds eight constant buffers; NVN's compiler reads further ones with LDG through descriptors its driver keeps in c0 from 0x210 (16 bytes each, before the storage buffers' at 0x310). On the GPU their bytes travel with the dispatch, as constant buffers do, and an LDG looks there first (`wgsl.h`, `WGSL_CS_UNIFORMS`; at most 10), as a storage window is its whole mirror and may lag behind; one that is storage too is read as storage. A program that finds an address in neither goes back to the CPU as before. A texture slot whose header is empty stays unbound and reads the constant the interpreter gives. Pokemon Scarlet's particle programs run on the GPU since.
  - **Images stored to by compute programs** (2026-12-26, stream version 34, docs/GPU_COMMAND_STREAM.md "Images"): a formatted store (SUST.P) to a block-linear 2D, 2D array or 3D image goes to a storage texture on the GPU, whose layers are then copied to the render targets that are its slices. Before, any program with a surface instruction ran on the CPU; image loads, atomics and raw stores still do. Deviation: the converted texel is the device's (R11G11B10F may round the last bit the other way), and guest memory keeps its old bytes until something reads the target back, as for a drawn target. **Runs of draws that test their own depth buffer:** a draw that samples an attachment gets a copy of it, and a run of draws by one pixel program now shares the copy although each writes depth (it already did for colour). Hardware does not order those reads after the earlier draws' writes either, without a barrier. Kirby and the Forgotten Land's plants (960 draws a frame, 16 depth reads in the vertex program to leave out hidden ones) took a full-screen copy and a render pass each: 3082 to 199 passes over three frames, the same pixels. With both, its first jungle went from 8-10 to 30 fps on an M5, its full rate.
  - **Clamped tables** (2026-12-26): an indexed constant load reads, compares and uploads only as much of its buffer as the index can reach. The decoder (`maxwell_shader.c`, `indexed_extent`) finds it when the index is clamped right before the load, SHL(IMNMX.U32(x, last), shift), in one straight run of code; any other index takes the whole buffer, as before. Kirby and the Forgotten Land's vertex programs keep tables of a few words in a buffer bound 64 KiB long: 600 draws sent 39 MB of constants a frame.
  - **Shader programs by content** (2026-12-26): decoded graphics programs are kept by their bytes, with a table of the addresses that hold them (`raster3d.c`, `program_get`), so copies share one. The same game has about 250 programs at over 1,000 addresses, more than the cache holds, and each frame decoded a thousand again. Compute programs stay one per address, as their profiles do.
  - **Textures per draw (device dependent)** (2026-12-26, stream version 35, docs/GPU_COMMAND_STREAM.md "More than 16 textures"): a draw or dispatch binds up to 32 textures, a guest stage's own number, on a device that samples 32 a stage (`GPU_DEVICE_MORE_TEXTURES`; Apple GPUs in Chrome allow 48), else WebGPU's guaranteed 16. The ground of Kirby and the Forgotten Land's world map blends four layers from 17 textures; the last one, a layer's roughness and occlusion, read as 0 and drew hard-edged dark polygons around every patch of dirt. No device has more than 16 samplers a stage, so textures past the first 16 are filtered in the shader; they bind after every other binding, which leaves the text of all other programs, and so the shader caches, as they were.
  - **Lone-lane votes** (2026-12-21): a compute program whose votes and shuffles only elect one lane of the warp to add the warp's count to an atomic counter translates without subgroups, each lane as a warp of one (`wgsl.c`, `elects_lanes`). The whole idiom is matched; any other use of a ballot keeps the program on the subgroup path or the CPU.
  - **Texel fetches** (TLD, TLDS; 2026-12-22): the packed texel offset (AOFFI, signed nibbles), a 3D texture's slice and an explicit mip level are applied by the translator and the interpreter alike. The short form's operands for a 2D array are the layer in Ra and x, y in Rb and Rb+1 (TEXS packs the layer and x in Ra); read TEXS's way, Pokemon Scarlet's ground map came out transposed. The interpreter holds only level 0 and reads the level-0 texel at the same place for a deeper one.
  - **Killed pixels** (2026-12-22): a predicated KIL followed by an instruction that takes a derivative (a sample at the automatic level, its level query, FSWZADD, SHFL) only marks its pixel dead; the lane runs on as a helper, as on hardware, and the pixel is discarded after the program (`SM_OP_KIL_HELPER`, set by the decoder for both renderers). Stopped at the KIL, it left its quad's live pixels a neighbour without coordinates: Pokemon Scarlet's shadow decals drew dashes along their boxes' edges. Any other KIL stops the lane, as does one in a program that writes memory. `VOLAND_KILL_HELPERS=0` stops them all (A/B).
  - **Levels inside branches** (2026-12-27): a sample at the automatic level, or its level query, inside a structured branch or loop takes its derivatives only from lanes of the quad that are there too (`wgsl.c`, `k_quad_live`: a subgroup ballot, on devices with 32-lane subgroups). WGSL's derivatives also read a lane that took the other way, whose registers hold no coordinates. Kirby and the Forgotten Land's ground decals skip their texture for pixels outside a box, and the pixels along its edges read the smallest mip: dotted dark lines around every such box. A direction with no other lane adds nothing to the level, so a pixel alone in its quad reads the finest. Assumed, not measured: that the console treats a missing neighbour as no difference. Helper lanes count as running, also on devices whose ballots leave them out. Without 32-lane subgroups, or in a program that uses every varying (the lane number is one more input), the level is as before.
  - **Layered rendering** (gl_Layer, 2026-12-20): a draw whose vertex program writes the layer runs that program for its first and last vertex first (as stream output does). The draw then goes to that layer of each colour target, and of the depth target when it tests or writes it: an array layer ARRAY_PITCH further on, or a volume slice found the way `gpu_gather` finds it. The targets' base layers (SET_COLOR_TARGET_LAYER, SET_ZT_LAYER) add to it, for clears too, and SET_RT_LAYER can name it instead of the program (2026-12-22). A depth target marked as no array serves every layer. A layer past the last is layer 0 (the pixel program still reads the number written): Pokemon Scarlet draws the last of its 32 grading slices there, and its brightest highlights were black without it. A viewport index the program writes is found the same way: that viewport's transform, clip and scissor take viewport 0's place for the instance. This happens only while a viewport of index 1-15 that the guest set up differs from viewport 0; otherwise the program is not run beforehand and instances merge as usual. A pixel program reads the layer from the draw-constant word `WGSL_DRAW_LAYER` on the GPU, and from the draw's state on the CPU. Pokemon Scarlet renders its 32-slice colour-grading volume with one instance per slice (layer = instance); before, all 32 drew into slice 0. Limit: a layer or viewport index that changes within one instance is not followed; it is logged and the first vertex's is used.
  - **Texture views** (2026-12-22): RES_VIEW_MIN and MAX_MIP_LEVEL pick a texture's levels for every block-linear type (`texture.c`, `view_levels`): address, size and block become the first level's, while an array's layers stay a whole chain apart. MIN_LOD_CLAMP raises the sampler's lowest level, on the GPU only (the interpreter holds the view's first level alone).
  - **Image stores in pixel passes** (2026-12-22): a pass without colour or depth output that stores to an image is shaded on the CPU, by the pixel workers. A program that only stores takes no lock (each worker keeps its own parsed headers and its own list of written ranges, merged after the pass); partial texels and programs that also load or do atomics hold the workers' lock. With the lock taken for every pixel, one 480x270 clear of Pokemon Scarlet's kept the GPU thread waiting for 46% of its time.
  - **Image passes on the GPU** (2026-12-22): such a pass runs on the GPU when it reduces into one small 32-bit image (SURED), as do the plain stores to that image (docs/GPU_COMMAND_STREAM.md, version 27). Pokemon Scarlet's water reflections are gathered this way from depth, which only the GPU has; before, they were missing. Deviation: WebGPU has no atomics on storage textures, so a buffer stands in for the image during the draw, copied from the texture before it and back after it. Limits: one image a program, 2D, 32-bit uint, 960x540 texels. `VOLAND_IMAGE_PASSES=0` turns them off.
  - **GPU time** (2026-12-22): the timestamps of four-word semaphore releases and reports grow by 1 ns each, on one clock for the host, 3D, compute and copy engines. Nothing is measured: a title that times its GPU work with them (dynamic resolution) sees an idle GPU and draws at its full size. At 1 us a report Pokemon Scarlet drew its world at 832x467 instead of 1280x720; full size ran as fast on an M1. One clock matters (2026-12-24): Scarlet starts its pair with a host semaphore and ends it with a 3D report; while host releases carried 0, its GPU time was the time since boot and the small picture came back after about half an hour.
  - **Mip chains from targets** (2026-12-22): a 2D texture whose levels were drawn as separate targets is gathered into one GPU texture (docs/GPU_COMMAND_STREAM.md). The level a draw renders to is left out for that draw. Depth and integer chains too, except depth-stencil ones; a depth chain ends before a level whose target has another size than level 0's halved.
  - **Attachments of different sizes** (2026-12-27, `workers/attachment-sizes.ts`): the console draws over the overlap of a depth buffer and colour targets of different sizes; WebGPU wants one size per pass. Without a stencil test the draw tests against a copy of the depth buffer of the targets' size. With one (a draw cannot copy stencil) the colour targets are drawn through copies of the depth buffer's size. When the depth buffer is the smaller, that needs a viewport larger than the pass, which Chrome takes since 135; the executor asks the device once, and where it refuses such a draw goes without depth (Kirby and the Forgotten Land's menu figures then show far parts over near ones).
  - **Cube map edges** (2026-12-22): unless CUBEMAP_INTERFACE_FILTERING says to use the wrap modes, a cube map's faces clamp at their edges; with either seam mode a bilinear footprint across an edge reads the neighbouring face, and at a corner the fourth texel is the mean of the other three. The interpreter does this texel by texel; on the GPU such a cube map is bound as a WebGPU cube view and the device's sampler filters it (docs/GPU_COMMAND_STREAM.md, version 26), one read where the same rule in WGSL takes up to eight. Deviation: WebGPU leaves the fourth texel at a corner to the device, so a sample there may differ from the interpreter's (`wgsl-vectors.mjs` allows 0.08). Limits: a gather (TLD4) at an edge clamps, and so does a cube map the sampler cannot take (integer, unfilterable or padded texels, a texel offset, a depth compare, the texture also sampled as 2D).
  - **Off switch:** `?renderer=software` selects the reference renderer.
- **Verification.**
  - Differential WGSL vectors (`tests/wgsl_test.c` → `tools/wgsl-vectors.mjs`) match the interpreter bit for bit on WebGPU, or within 1 ulp through hardware samplers.
  - `voland-cli --gpu-stream` records a stream that `tools/replay-gpu-stream.mjs` replays.
  - NX-Shell's frame is pixel-identical to the software renderer's. Silksong's title screen differs by a mean of 0.02/255.
  - All 23 Silksong pixel programs seen so far validate.
- **Speed.**
  - Silksong's title-screen stream replays at 4.4 ms of GPU time per frame on Apple Metal.
  - Native GPU mode reaches the title in 73 s against about 10 min for software rasterisation.
  - Browser, real GPU, at the logos: about 3 fps, up from 1.1. The rest is ARM interpretation (profiled by the new `VOLAND_PC_PROFILE`), which is what the JIT (`local/jit`) addresses.
- **Deviation, stated:** headless Chromium uses SwiftShader unless given `--use-angle=metal`. The new Playwright project `chromium-gpu` (homebrew spec only) measures on the real GPU.

### Changelog v3.69 → v3.70 (summary)

- **Varyings per draw (device dependent):** a draw passes the pixel program's generic input vectors as WGSL inter-stage variables (plus 1/w), and on the CPU-transformed path as vertex attributes. WebGPU guarantees 16 of each, so the translator gave a location to at most 14 vectors and the rest read 0 - Tears of the Kingdom's campfire smoke reads 17. A device with 28 or more of both (Apple GPUs: 28 inter-stage, 30 attributes) is reported with `GPU_DEVICE_WIDE_VARYINGS` and draws pass up to 27 (`WGSL_MAX_VARYINGS`); elsewhere the limit stays `WGSL_BASE_VARYINGS` (14). Maxwell allows 32, so a program past 27 still loses the rest.
- **Frame pacing (web, on by default; `?framepace=0` off):** guest vsync is 60 Hz of virtual time paced to the wall clock (§7), at no fixed phase to the display's refresh, so a 30 fps game whose frames land near a refresh boundary showed them 1 and 3 refreshes apart (judder at full speed). The GPU worker now draws each present into a held texture and a worker `requestAnimationFrame` tick copies the oldest one to the canvas once `cadence` refreshes have passed since the last - the whole number of refreshes nearest the recent guest frame interval, at most 4 - or at once when another frame waits, so latency cannot build up. Measured on the Mac mini (frames shown on screen, now reported after every `tools/perf.mjs` measure): Animal Crossing's island 66% -> 90% of frames on its 33 ms cadence, gaps over 50 ms 2 -> 0; Mario Kart shows more of its 60 fps (two presents within one refresh lost one: 50-53 -> 55-56 shown/s); Tears of the Kingdom's ~13 fps lands 4 refreshes apart nearly every time. The canvas is configured with `COPY_DST` for it.
- **Console date (web, `?date=YYYY-MM-DD`):** the console clock (RTC, set when a game loads) starts on that day at the current time of day and runs on from there - another season in Animal Crossing (January: snow; July: summer) without touching the host's clock. A `set-clock-offset` settings message (§6), seconds added to the host clock at the next load.
- **Frame skip (a user speed setting, off by default):** `emulator_set_frame_skip(n)` - of every n + 1 frames the guest queues, only one is rasterised and shown. The decision is made at QueueBuffer (the guest's frame boundary; at vsync it drifted from the frame whose draws it described); a skipped frame's buffer receives the last rendered frame's pixels (Unity copies presented buffers back into textures every frame) and is not composited. Game logic, audio, input, copies and syncpoints run in full. Silksong's opening: 90k slices 55.8 s -> 34.6 s at n = 2. Web: a "Frame skip" selector (remembered per browser; `set-frame-skip` is a settings lifecycle message, not per-frame data, §6); CLI `--frame-skip N`. A skipped frame drops only draws and clears into targets the last drawn frame drew (`raster3d_set_skip`); render-to-texture done once or now and then still runs - Animal Crossing grades every frame through a colour LUT it draws once, and a LUT landing in a skipped frame stayed zero (a black scene).
- **Texture cache:** LRU eviction over first-fit pool blocks (never the current draw's textures) replaces emptying the pool when half full; a separate 64MB raw staging buffer. Silksong's 4096x4096 HUD atlas now fits (the HUD drew black) and large atlases stop being re-decoded.

### Changelog v3.68 → v3.69 (summary)

Silksong now goes from New Game through its prologue, the opening cinematic (skippable; it plays black) and the "Act 1 - Pharloom" card into its first gameplay scene, rendered correctly.

- **NVDEC/VIC stub (§13, the black-frame tier):** host1x channels accept SET_NVMAP_FD (type 0x48); SUBMIT reads libnx's 20-byte syncpoint-increment entries and completes each entry's syncpoint with one fence threshold per entry; MAP_BUFFER's header is 12 bytes (the 16 assumed rejected the decoder's ten-entry map, and it waited on a syncpoint that never moved). The decoder's submissions and EVENT_WAIT_ASYNC waits complete at once, so videos advance (black) and can be skipped. *Revised 2026-10-27:* NVDEC's syncpoint increments now land a modeled frame decode time (2 ms of virtual time, `NVDEC_FRAME_TICKS`) after the submit, completed by `nvdrv_poll_completions` and bounding idle jumps through `nvdrv_next_wake`; VIC's still complete at once. Instant completion let Smash Bros.' player close a movie the moment its last frame's fence was reached and destroy the frames' fences before its frame-status thread (which naps up to 1 ms after each pop) read the last one - a null fence crash at a movie change on 11 of 12 multicore JIT runs. **mm:u** (the multimedia clock manager) answers. Real decoding remains the WebCodecs plan.
- **Reference renderer:** render targets are sampled in place (an RGBA8 texture that is exactly a held target needs no write-back / re-read / hash / decode per post-processing pass); views are allocated per draw so concurrent workers never see one rebuilt (that race crashed the host and made raster3d_test flaky).
- **voland-cli `--snapshot-at N --snapshot-dir DIR`:** fork-based snapshots; jobs continue from slice N with their own inputs, dumps and draw traces - how the late scenes were debugged without replaying 35 minutes each time.

### Changelog v3.67 → v3.68 (summary)

- **Reference renderer:** pixel bands are taken dynamically (a shared counter under the pool's lock) instead of interleaved by worker index - on a 4+4 performance/efficiency-core host the main thread had been idling ~25% of its time waiting for slow-core bands; queued triangles carry a row range so a band skips the rest cheaply. Vertices are shaded SM_LANES at a time: each index chunk is prefetched into a 1024-entry vertex cache before assembly.
- **2D engine:** copies stage whole block rows (contiguous in memory) and swizzle locally instead of one guest access per 16-byte run, and the renderer syncs only the surfaces and textures over the copy (`raster3d_sync_range`: write back what it reads; reload / re-validate what it writes) instead of flushing everything. Unity's per-frame copy of the presented frame had cost ~90 ms per frame; 90k slices of Silksong now take 63.6 s (75.6 s before; 62 s with copies skipped).

### Changelog v3.66 → v3.67 (summary)

- **Shader interpreter (§13): 32 lanes per instruction** (was 16; lane masks are 32-bit, the hardware warp width). Per-instruction dispatch is spread over twice the pixels: ~1.05 -> ~0.58 ns per lane-op on a pure-FFMA micro-benchmark. Texture requests are built in place. `half_to_float` is an exact rebias (bit-identical on all 65536 inputs). All output unchanged (homebrew golden frames, the Unity title's frame).
- **Progress:** Silksong goes from the title through Select Profile and New Game into its opening (the prologue poem), driven by scripted `--input` presses.

### Changelog v3.65 → v3.66 (summary)

Hollow Knight: Silksong (the user's own decrypted program NCA) now reaches and correctly renders its title screen.

- **2D engine (902D) PIXELS_FROM_MEMORY** in `gpu_channel` (registers per NVIDIA's public `cl902d.h`): surface copies between pitch and block-linear layouts, nearest sampling with the 32.32 du/dx, dv/dy steps (corner or centre origin), same-format and R/B-swapped 32-bit copies. Between an sRGB format and a plain one the colours are converted, not the bytes (on the GPU: a COPY record's conversion word, stream version 31). The engine was previously ignored; NVN uploads CPU-written textures through it (Unity's 256x4 colour-curve texture stayed all-zero, and its colour-correction pass turned every frame black) and Unity copies presented frames back with it. Bilinear filtering and non-SRCCOPY operations are copied as point-sampled SRCCOPY (logged once). The renderer is flushed first, as for DMA. `gpu_channel_test` covers an upload into a sub-rectangle and a 2x downscale with an R/B swap.
- **Reference renderer:** texture instructions sample all lanes in one call (`Sm_Env.texture_batch`; raster3d resolves a handle once per instruction); identity swizzles skip the per-component switch; caches sized for commercial titles (12 surfaces, 64 programs, 256 textures, 256MB texture pool - the 32MB pool filled on the title screen).
- **Diagnostics:** `voland-cli --dump-frames-every N`; `VOLAND_TRACE_DRAWS=START:LENGTH` logs every draw's programs, targets, blend/depth state, pixels written and textures; `VOLAND_DUMP_TEXTURES=DIR` writes each decoded texture; DMA, I2M and still-ignored methods are logged at debug level.

### Changelog v3.64 → v3.65 (summary)

- **§13 reference renderer: parallel pixel work.** `core/common/workers` (new: fork-join pool, `workers_test`) and row-band rasterisation in `raster3d` - see the §13 bullet. `sm_run`'s warp stack and the clock sysreg became thread-local; `tex_init_tables()` builds the sampling tables before workers start. **§24:** the existing `PTHREAD_POOL_SIZE=8` now has a user (the pixel workers; `WORKERS_MAX` must not exceed it). Verified: native suite, 11 homebrew golden frames bit-identical, the Unity title's frame bit-identical at 90k slices (217 s -> 80 s wall), Chromium e2e suite, and the title in Chromium at ~0.95 fps against ~0.25 fps single-threaded.

### Changelog v3.63 → v3.64 (summary)

The Unity title now renders its splash (the developer logo) and autosave notice with correct colours and runs past 400,000 slices (about 9 s of virtual time, ~6,000 draws) without faulting.

- **Shaders:** FP16x2 arithmetic - HADD2, HMUL2, HFMA2, HSET2, HSETP2 in register, constant-buffer, immediate (paired 9-bit halves) and 32-bit-immediate forms, with operand swizzles (H1_H0 / F32 / H0_H0 / H1_H1), result merges (both halves, F32, MRG_H0, MRG_H1), abs/neg/sat and the FMZ rule (anything × 0 = 0). Unity's post-processing shaders are FP16; without them every colour pass produced garbage. Bindless TEX.B takes its texture handle from Rb.
- **Kernel:** threads whose handle is closed are reclaimed once dead or never started (CreateThread frees them lazily - not at ExitThread, where the backend is still running the exiting thread's state). Unity creates and joins short-lived workers; the 128-slot table filled, CreateThread failed with LimitReached and the SDK aborted (0xe401 on the following StartThread).
- **Known limit:** the software renderer is the bottleneck - ~90% of wall time is shader interpretation and texture sampling (~6 M shaded pixels per 720p frame); the title runs well below real time. The WebGPU renderer (§13) is the path to speed.

### Changelog v3.62 → v3.63 (summary)

The Unity title now runs past NVN start-up, loads, opens its controller applet and draws (1,238 draws, 121k triangles in the first run). Each fix was traced to a concrete behaviour (diagnostics below):

- **NVN swapchain:** ZCULL_GET_INFO reports GM20B's geometry (all zeros made NVN size depth zcull storage 0, and the zero-size allocation's alignment pushed Unity's third colour buffer past its pool - an invalid texture offset, AcquireTexture failing, then a NULL dereference presenting index -1). GM20B big pages are 64KB (compression pages stay 128KB). vi honours SET_BUFFER_COUNT.
- **3D power-on state:** SET_PIPELINE_SHADER(j) starts with each slot's type and slots 1 (vertex) and 5 (pixel, since 2026-12-29) enabled - NVN writes every other slot's control word but never slot 1's.
- **Shaders:** control flow honours its condition-code test (EXIT / KIL / BRA / BRK / CONT / RET / SYNC); the CSM / FCSM / RLE / RGT conditions are fixed-function (VTG culling) and never true here, so NVN's culling prologues (`EXIT.FCSM_TR`) fall through to the vertex body. VOTE.VTG decodes as a no-op.
- **IPC:** clones of a domain session share its object table (the SDK pools cloned fsp-srv sessions and opens objects through one, uses them through another); reference-counted, freed with the last session.
- **Services:** IAudioOut Stop releases queued buffers and signals the buffer event (the title joins its audio thread right after Stop - it deadlocked); hid writes the SDK's NpadCondition block in shared memory (+0x3E200: hold type, initialized - nn::hid reads it locally, never over IPC); ILibraryAppletCreator 1/2/3 (3 is the newer SDK's CreateLibraryApplet); ILibraryAppletAccessor 90.
- **Diagnostics:** `VOLAND_TRACE_CALLS="module+0xoff,..."` logs calls and returns of guest functions (interpreter BL/BLR/RET hook, one compare per call when unused); `VOLAND_TRACE_DUMP_X1`, `VOLAND_DUMP_REGS`; waiting threads show their wait object; nvdrv logs opens, ioctls, nvmap PARAM and MAP_BUFFER_EX; vi logs transactions, dequeued slots and preallocated buffers; IPC logs domain object creation/close/misses.
- **Open:** colours/layout of the presented frame are wrong (render target format or layout vs the compositor), TEX.B (bindless texture) is not decoded yet, and a later InvalidHandle abort.
- **Tests:** `maxwell_shader_test` (conditional EXIT, VOTE.VTG), `gpu_channel_test` (pipeline power-on), `nvdrv_test` (ZCULL info), `svc_ipc_test` (domain clone sharing), `services_test` (buffer count, audout Stop, NpadCondition).

### Changelog v3.61 → v3.62 (summary)

First commercial title (a Unity/IL2CPP game built on the Nintendo SDK and NVN, loaded from a user-decrypted Program NCA) driven from rtld to NVN rendering setup. Every fix is a real-kernel/real-service behaviour the SDK depends on and libnx homebrew never exercised:

- **Kernel (§12):** QueryMemory past the address space answers one Inaccessible region to 2^64 (rtld walks memory until base + size wraps and *hangs* on an error); module pages report CodeStatic / CodeMutable by writability (nn::ro's module walk checks the pairing); svcMapPhysicalMemory / svcUnmapPhysicalMemory (0x2C/0x2D) over the alias region; svcMapMemory may alias heap, physical memory or writable module data (the SDK maps thread stacks from its .bss) and the live-alias cap is 256; CreateTransferMemory accepts physical memory; svcSetThreadActivity (0x32, paused threads are never picked) and svcGetThreadContext3 (0x33, the 0x320-byte ThreadContext) - Unity's GC pauses and inspects threads. Teardown restores borrows before unmapping modules and unmaps the alias region.
- **IPC (§12):** a Close message ends the server side but the client handle stays valid until CloseHandle (the SDK aborts if CloseHandle fails); QueryPointerBufferSize reports 0x1000 for interfaces that declare none (the SDK will not send fixed pointer buffers to a 0-byte server - hid SetSupportedNpadIdType). Failing SVCs are logged with their result and first arguments.
- **Services:** lm (logging), ectx:aw, pctl / pctl:a/r/s (never restricted), aoc:u (no add-on content), ldr:ro (registration accepted; loading an NRO not yet), vi:s / vi:m (same display service), acc 160, ICommonStateGetter 900, IApplicationFunctions 210 (an event). The native-window parcel now carries its objects table (one binder offset) - Parcel::readStrongBinder needs it.
- **nvdrv (§13):** Ioctl3's second output buffer is filled for GET_CHARACTERISTICS / GET_TPC_MASKS (NvRm reads the GPU description from it), NUM_VSMS (2), channel SET_TIMESLICE.
- **Loader (§12): compressed NCA sections** (`hle/loader/nca_compressed.{h,c}`): the data region holds raw / zero / LZ4 blocks mapped by a bucket-tree table (offsets from the data region's start - confirmed against the real title); the decompressed view is the RomFS (here 88,561 blocks, 6.6 GB). Not a cipher: input stays user-decrypted (§1.6).
- **CLI diagnostics:** live threads' PCs as module+offset at exit; `VOLAND_BACKTRACE=1` frame-pointer backtraces; `VOLAND_DUMP_MODULE` / `_INDEX` dump a module image for offline symbolization.
- **Where it stops:** a NULL dereference inside NVN shortly after the first GPFIFO submissions (an NVN-internal object table left empty by some driver answer still missing). Commercial titles remain unplayable; this is the next frontier.
- **Tests:** `nca_compressed_test` (raw/zero/LZ4 blocks, straddling reads, cache, rejections), `svc_memory_test` (physical memory, CodeMutable, MapMemory from module data, QueryMemory past the end), `services_test` (thread activity + context, SDK start-up services, pctl handles, parcel objects table), `svc_ipc_test` (Close semantics, default pointer buffer), `nvdrv_test` (Ioctl3 characteristics, NUM_VSMS).

### Changelog v3.60 → v3.61 (summary)

- **Service worker (§16):** network-first everywhere (cache = offline fallback) and old caches purged on activation; cache-first `.wasm` served a previous session's core under a new loader, so the CPU worker failed at init ("NaN cannot be converted to a BigInt", shared font "f is not a function") on any browser that had visited before an update.

### Changelog v3.59 → v3.60 (summary)

- **Screen-space derivatives (§13 reference renderer).** SHFL implements PTX shfl (IDX / UP / DOWN / BFLY, segment mask and clamp, out-of-range lanes keep their own value and clear the predicate) across the 16-lane warp; FSWZADD applies, per quad lane q, the op in mask bits 2q..2q+1 (0 = a+b, 1 = a-b, 2 = b-a, 3 = b, with a the SHFL'd neighbour and b the lane's own value; 1 and 2 were swapped until 2026-12-22) - nouveau's dFdx/dFdy lowering (SHFL.BFLY + QUADOP(SUB,SUBR,SUB,SUBR) = 0x99 / (SUB,SUB,SUBR,SUBR) = 0xA5). Pixel programs containing either (`Sm_Program.uses_quads`) are rasterized in 2x2 quads (lanes 4q..4q+3 = TL, TR, BL, BR) with helper lanes for uncovered or depth-rejected quad members, shaded but never written (nor do their stores and atomics take effect, `Sm_Thread.helpers`); their flat triangles shade a full quad of one pixel so derivatives are exactly zero. Other programs keep scanline batches. Implicit texture LOD still samples the base level. Visible effect: derivative-antialiased edges (Checkpoint's rounded buttons).
- **Tests:** `maxwell_shader_test` derivative vector (dFdx, dFdy, quad broadcast); `raster3d_test` derivatives through the rasterizer, edge quads included, and the flat case (both mutation-checked).

### Changelog v3.58 → v3.59 (summary)

- **ns getters corrected (§12).** IServiceGetterInterface's ids were off by one from 7994: now 7994 FactoryReset, 7995 AccountProxy, 7996 ApplicationManager, 7997 DownloadTask, 7998 ContentManagement, 7999 Document (libnx's numbering). New IContentManagementInterface: occupied size (zero), SD mount check, total/free space (the ncm figure), no content meta, nothing running. IApplicationManagerInterface's 44 is the SD-mount-status event (it had been a size stub), 47/48 the sizes.
- **fsp-srv 400 OpenDeviceOperator** (SD card inserted with the ramfs capacity, no game card) and **ICommonStateGetter 40 GetCradleFwVersion** (no dock: zeros).
- **Homebrew coverage:** SwitchIdent and NX-Activity-Log reach their UIs; SimpleModManager (borealis) renders its full UI.
- **Tests:** `services_test` (content management, the SD-mount event, the device operator).

### Changelog v3.57 → v3.58 (summary)

- **Stencil (§13 reference renderer).** SET_STENCIL_TEST / OP_FAIL / OP_ZFAIL / OP_ZPASS / FUNC / FUNC_REF / FUNC_MASK / MASK, two-sided stencil (SET_TWO_SIDED_STENCIL_TEST, the BACK_STENCIL_* methods), OGL and D3D enums, on Z24S8, S8Z24, ZF32_X24S8 and S8 surfaces; stencil test, then depth, each outcome's op applied through the write mask; early depth rejection and span fills stand aside while stencil is on. CLEAR_SURFACE's stencil bit clears through the front write mask. Colour-masked stencil passes are no longer skipped - NanoVG's stencil-then-cover fills (borealis: SimpleModManager) now draw only where coverage is non-zero. Test: `raster3d_test` NanoVG-style vector (two-sided INCR/DECR_WRAP count, NOTEQUAL cover zeroing it; mutation-checked).
- **Shader interpreter:** pure per-lane arithmetic (FADD/FMUL/FFMA and their 32I forms, FMNMX, MOV, SEL, LOP3, compares into registers, ...) computes all 16 lanes into a temporary and stores the active ones with a branch-free select, so the loops vectorize (NEON / WASM SIMD); results are unchanged. Since 2026-12-24 the compares into predicates, the additions with carry and condition codes, and the logic and shift operations do too, on 32 lanes. The masked store is an explicit `restrict` bitwise blend (a straight copy for a full warp) and IPA of a non-indexed attribute is one vector loop; together ~15-20% on NanoVG-heavy frames (borealis apps).
- **Compositor crop and flips (§13).** QueueBuffer's QueueBufferInput is read: the crop rectangle selects the shown part of the buffer (borealis queues a 1920x1080 buffer cropped to its 1280x720 view) and NATIVE_WINDOW_TRANSFORM_FLIP_H/V are applied. Test: `services_test` queues a second slot cropped and flipped and checks the published 8x4 frame.

### Changelog v3.56 → v3.57 (summary)

- **Save data persists in the browser (§15).** The host file API (`emulator_sd_card_write_file` / `_read_file` / `_create_directory`) and the mirroring manifest also address guest saves, as `save:SS:<SaveDataAttribute hex>/path` - a name no SD path can take (SD paths start with '/'). The web worker's existing manifest diff therefore stores save writes too, under OPFS `saves/SS-<hex>/...` (no colons in OPFS names), and restores them at start-up before anything runs; writing a save path creates that save, so the title finds it with OpenSaveDataFileSystem. "Empty SD card" leaves saves alone. `fs_save_root` is the one lookup both fsp-srv and the host API use.
- **Tests:** `services_test` (save paths through write/read/manifest, the guest-side root, reads never creating saves, malformed paths); unit `sd-mirror.test.ts` (OPFS mapping both ways).

### Changelog v3.55 → v3.56 (summary)

- **Render-to-texture coherence (§13 reference renderer).** A decoded texture is revalidated once per submission; now any surface the renderer is about to draw into or clear also invalidates cached textures over the same guest bytes, so a texture sampled, re-rendered and sampled again within one submission (SDL_FontCache's glyph atlas) is re-read. Test: `raster3d_test` render-to-texture vector (fails without the change).
- **usb:hs** (§12 stub tier, 2.0.0+ layout): bind, three interface queries (always none), the interface-available and state-change events (real, never signalled), AcquireUsbIf fails. libusbhsfs-based homebrew (NX-Shell) waited on a NULL event without it.
- **Homebrew coverage:** NX-Shell (ImGui over mesa/OpenGL) reaches its file browser; Checkpoint (SDL2) its save list.
- **Renderer speed, output bit-identical:** flat triangles over plain RGBA8 targets (no depth/alpha test) fill whole spans - a constant word unblended, a 256-entry table per byte when alpha-blending, built from the same per-pixel routine (`output_rgba8`) so results cannot differ; in-bounds RGBA8 bilinear taps read texels directly; whole-pixel clears build one row and copy it down. NX-Shell's 6000-slice run 25.1s -> 9.6s, ftpd's 19.7s -> 13.7s (frame hashes unchanged for ftpd, NX-Shell, Checkpoint, JKSV, hbmenu).

### Changelog v3.54 → v3.55 (summary)

- **Touch screen (§18).** The input region grows a 32-byte touch block after the eight slots (`LAYOUT_INPUT_REGION_TOUCH_BYTES`; same seqlock: sequence, count 0..2, packed u16 x|y per point in 1280x720 space; `input_region_read_touch` / `_write_touch`). hid's shared-memory writer pushes one HidTouchScreenLifo entry (@0x400, 17 storages of 0x298) per 200Hz sample: a point that just went down gets the Start attribute and a fresh finger id; a torn read skips the sample. The web shell maps primary-button pointer presses on the screen canvas (pointer capture, `touch-action: none`, the 16:9 letterbox excluded) into the block every frame - mouse and real touch alike. Each point also carries a press id (u32 at +16/+20, counted by the page, new for every press). The points are a dense list, so when an earlier finger lifts the others move up. hid therefore follows a finger by its press id, not its index: the same id keeps its finger id, and an id the last sample did not have is a new touch (Start), also when one finger lifts and another lands between two animation frames.
- **Tests:** `input_region_test` (touch round trip, clamp, torn read), `hid_test` (Start/finger ids/held/release/LIFO fill, read through the guest mapping), unit `input-region.test.ts` (touch bytes, letterbox mapping).

### Changelog v3.53 → v3.54 (summary)

- **Library applets (§12, part of the §25 Phase 6 "controller applet + swkbd overlays" item).** Storages a title pushes (PushInData / PushExtraStorage / PushInteractiveInData, CMIF input objects resolved by the new `ipc_request_in_object`) stay with the applet; ILibraryAppletCreator gains CreateTransferMemoryStorage / CreateHandleStorage (storages over guest transfer memory); the accessor gains GetResult, PopOutData, GetPopOutDataEvent and GetPopInteractiveOutDataEvent. The **software keyboard** (0x11) parses SwkbdArgCommon (header / sub / guide text, initial text from the work buffer, length limits, password flag) into a pending request the host answers (`emulator_text_request` / `emulator_text_respond`; FFI `_emulator_text_request_ffi` / `_respond_ffi`); the reply is the keyboard's output storage {u32 close result, UTF-16 text}. Player select returns the local user. Web, offline web and shop pages close at once with the reply their SDK reads (typed entries for the web applet from version 8.0.0, a fixed struct otherwise); other applets complete at once. Controller support answers with the controllers plugged in (`hid_players`), counted whether or not the title accepts their npads yet; with fewer than the title's minimum it waits for them, and B or 30 seconds closes it as cancelled - told "one player, success", a two-player mode went on without its second player. **Controller setup stays open until a controller is plugged in** (`hid_update` returns whether its sample found one; `am_controller_available` then answers and closes the applet), and while it is open the title is out of focus: FocusStateChanged is queued when it opens and when it closes, and GetCurrentFocusState reads OutOfFocus in between. Mario Kart 8 Deluxe stops the race when its controller leaves, opens controller setup and resumes only on the in-focus message; answered at once and without the messages it stayed stopped for good. A controller read torn by the page's write is not an unplug (the sample waits for the next call) - that was the trigger of the title's rare mid-race freezes in the browser.
- **Web shell:** a text-entry dialog (`text-input-request` / `text-input-response`, lifecycle messages - rare and player-paced, §16) with OK / Cancel / Escape, password masking and length limits; pause/resume, fullscreen and a controls legend generated from the keyboard profile.
- **CLI:** `--swkbd TEXT` / `--swkbd-cancel` answer keyboard prompts headlessly (default: accept the prompt's initial text).
- **Tests:** `services_test` drives the keyboard applet over a domain session end to end; unit `text-input.test.ts`, `controls.test.ts`; e2e `controls.spec.ts`.

### Changelog v3.52 → v3.53 (summary)

- **Shaders (§13): SIMT interpretation.** `Sm_Thread` is lane-major (registers r[reg][lane], predicates and condition codes as lane masks); `sm_run` executes up to 16 lanes per instruction and splits warps on divergent BRA/SYNC/BRK/CONT/RET, each split keeping its own SSY/PBK/PCNT and call stacks. The rasterizer batches up to 16 covered pixels of a triangle per run (flat triangles still shade once). JKSV's frames render ~25% faster end to end, bit-identical.
- **MME fix:** an exit flag in the delay slot of a *taken* branch does not end the macro - deko3d's counted loops (FillRegisters / SetRegisterInArray) depend on it. Before, only the first element of every register-array fill was written: deko3d's driver constant buffer was bound for the vertex group only, and only scissor/viewport 0 were initialised. With the fix the power-on SET_PIPELINE_BINDING values (pixel -> group 4) serve both deko3d and nouveau-style drivers.
- **Tests:** `maxwell_shader_test` gains a 16-lane divergence vector (per-lane loop trip counts and if/else through SSY/SYNC and PBK/BRK).

### Changelog v3.51 → v3.52 (summary)

- **Services (§12 stub tier):** `ncm` (content storages and meta databases open and are empty - nothing is installed), `es` (no tickets: counts zero, lookups fail; no keys are handled, §1.6), `usb:ds` in the 11.0.0+ layout (OpenDsService -> IDsService/IDsInterface/IDsEndpoint; always Detached), fsp-srv OpenBisFileSystem (an empty in-memory filesystem per BIS partition - Voland has no NAND image). svcBreak now logs the Result a libnx fatal path passes, and any SVC answering InvalidHandle is logged at debug level.
- **Compatibility probe (local):** Goldleaf now initialises fs/ncm/es/usb and stops at `ams:su` - an Atmosphère (custom firmware) extension service, out of scope.

### Changelog v3.50 → v3.51 (summary)

- **SDL2/Mesa-style GPU homebrew renders (§13).** Inline-to-memory (methods 0x60-0x6D of the 3D, compute and I2M classes: LAUNCH_DMA + LOAD_INLINE_DATA to pitch or block-linear destinations) - how nouveau-derived drivers upload shader code, texture headers and small textures; each upload invalidates the renderer's caches. SET_PIPELINE_BINDING power-on values (pixel stage reads bind group 4, etc.) for drivers that never write them. Shader extent stops at the first all-zero instruction word (compilers without an end marker).
- **Services (§12):** `ns:am2`/`ec`/`rid`/`rt`/`web`/`ro` (IServiceGetterInterface -> application manager, control data, records; empty unless a title is loaded from an NCA), `pdm:qry` (no play history), `pm:shell`/`pm:info` (no other application process), fsp-srv save-data info readers (60/61/62/68, empty), GetInfo 27/28.
- **Compatibility probes (local):** JKSV now boots to its main UI (user list with account icons, SDL2 rendering).
- **Tests:** `gpu_channel_test` (I2M pitch / block-linear, default bind groups), `services_test` (ns, pdm, pm, save-data readers).

### Changelog v3.49 → v3.50 (summary)

- **Storage (§15): what the guest writes to the SD card persists in the browser.** ramfs counts mutations (`generation`) and versions every file write; `emulator_sd_card_manifest` lists the SD card's files ("version size path"), `emulator_sd_card_read_file` reads one (FFI `_emulator_sd_generation_ffi` / `_manifest_ffi` / `_read_file_ffi`). The CPU worker baselines after restoring from OPFS and, every 3s when the generation moved, diffs manifests and stores or removes the changed files under OPFS `sdmc/` - homebrew settings, logs and SD saves now survive reloads. (Save-data filesystems for NCA titles are the next step of §25 Phase 6.) Tests: `services_test` (manifest, versions, reads), unit `sd-mirror.test.ts` (parse and diff).

### Changelog v3.48 → v3.49 (summary)

- **Audio (§14): the audio renderer.** `hle/services/audio/audren` implements `audren:u` (IAudioRendererManager, IAudioRenderer, IAudioDevice): RequestUpdate parses the renderer update buffer (header-sized sections, so revisions with the same record prefixes parse; splitters are skipped by size), memory pools attach/detach, voices play PCM8/16/32/float and DSP-ADPCM wave buffers (looping, ADPCM context, the client's wave-buffer ring with cumulative consumed counts; a buffer joins the voice's queue when its slot's sent byte is 0 - the client clears it on append and sets all four after each update - and the play position is the renderer's own, never the client's head and count, which move only when the game takes released buffers back), with resampling (rate x pitch), channel mix volumes, sub-mix matrices and the final mix; device sinks feed the §14 ring (5.1 downmixed to stereo), circular-buffer sinks write PCM16 to guest memory. Frames are 5ms of virtual time; the frame event wakes the scheduler (device wake = earliest of vsync and the next audio frame). Effects and biquad filters are accepted, not applied. Tests: `services_test` drives a libnx REV4 update over IPC and checks the mixed ring output and wave-buffer accounting. *(2026-12-25)* New buffers are taken in queue order from the end of the renderer's queue, so several appended in one update across the slot 3 -> 0 wrap all join. A voice gives its queued buffers back as consumed only when it changes into Stopped (buffers appended in that same update included); buffers appended while it is already stopped, as a new voice is, wait and play once it starts. Tests: `services_test` (`test_audren_queue`) covers every head, fill and append count of the 4-slot ring, prepare-then-start, and draining on a stop from playing and from paused.

### Changelog v3.47 → v3.48 (summary)

- **Textures (§13): ASTC.** `core/gpu/astc` decodes ASTC LDR blocks - all 2D footprints (4x4 .. 12x12), integer sequence encoding with trits/quints, every LDR endpoint mode, 1-4 partitions, dual-plane weights, void-extent blocks; HDR content returns the error colour, as the LDR profile requires. TIC formats 0x40-0x57 are expanded to RGBA8 at texture load. ftpd's ASTC 12x12 background now draws. Tests: `astc_test`.

### Changelog v3.46 → v3.47 (summary)

- **GPU (§13): the reference renderer.** 3D clears and draws now execute: `gpu/maxwell_shader` (Maxwell SM 5.x decode + scalar interpreter), `gpu/texture` (TIC/TSC, texel formats, BC1-5, sampling) and `gpu/raster3d` (vertex fetch, assembly, clipping, half-space rasterizer, depth, blend, render-target cache written back to guest memory). Stated deviation: it runs in the CPU worker, synchronously, ahead of the command ring / GPU Worker (§13 "Reference renderer"). deko3d homebrew renders: ftpd's full ImGui interface.
- **gpu_channel:** BEGIN/END topology and instance tracking, DRAW_VERTEX_ARRAY / DRAW_INDEX_BUFFER (+ BEGIN_END_INSTANCE_FIRST/SUBSEQUENT forms), DRAW_INLINE_INDEX(2X16), CLEAR_SURFACE, BIND_GROUP_CONSTANT_BUFFER bindings; the renderer is flushed at the end of each submission and before DMA copies.
- **CLI:** a `gpu ...` summary line (clears, draws, triangles, pixels, shader faults, undecoded instructions, texture misses).
- **Tests:** `maxwell_shader_test` (hand-assembled programs: float/integer ALU, XMAD, conversions, SSY/SYNC branches, PBK/BRK loops, ALD/AST, IPA perspective, TEXS dual destinations, LDC, KIL, SPH parsing, end-marker extent) and `raster3d_test` (synthetic GPU memory: clear, half-space coverage, scissor, alpha blend, pitch and block-linear targets, texture sampling).

### Changelog v3.45 → v3.46 (summary)

- **GPU (§13):** `gpu_channel` runs the Fermi macro method expander (MME): macro upload (LOAD_MME_INSTRUCTION/START_ADDRESS RAM), calls at 0xE00+2j with parameters at +1, an interpreter with branch delay slots and all eight assign/send modes; pending calls flush when another method arrives and at the end of each submission. The 3D register file is 0x1000 words. Constant-buffer loads (CB selector/offset/data 0x8E0-0x8F3) write through to guest memory. nvhost-as MAP_BUFFER_EX accepts the modify flag inside an existing mapping. VA that MAP_BUFFER_EX placed itself (no fixed offset) is kept at UNMAP_BUFFER for the same memory: mapped again with the same guest bytes, size and kind, a buffer gets its old VA back. Super Mario Odyssey re-creates ~300 memory pools over the same memory every ~30 s, and a VA that only grew put its ~2,500 render targets at new addresses each time (a ~200 ms hitch). Other freed VA is not reused.
- **Services (§12):** `ssl`/`ssl:s` - contexts can be created and configured; connections fail "not connected" (offline, §1.6, §20). `csrng` returns a deterministic splitmix64 stream (reproducible runs).
- **Tests:** `gpu_channel_test` gains MME upload/call/branch/delay-slot cases.

### Changelog v3.44 → v3.45 (summary)

- **Accounts (§12):** `hle/services/acc/` - acc:u0/u1/su/aa with one local user ("Player", a generated teal-disc profile icon, no network service account: the network-account calls fail "not connected", §1.6). User count/existence/lists/last opened/select, IProfile Get/GetBase/GetImageSize/LoadImage, IManagerForApplication CheckAvailability/GetAccountId, application-info and thumbnail calls. am's `PopLaunchParameter(PreselectedUser)` now hands that user out once, in the {0xC79497CA, selected, uid} storage libnx and nn::account parse - the account most titles require at boot.
- **Compatibility probes (local, not shipped):** ftpd-classic v3.2.1 runs (offline: "Waiting on WiFi", live clock); JKSV now passes accounts and stops at `ns:am2` (installed-title management, out of scope for homebrew-first); Goldleaf asks for BIS (system NAND) filesystems.
- **Tests:** `services_test` gains acc (count, uid, profile base/nickname, JPEG icon, unknown user) and the one-shot preselected-user launch parameter read back through IStorageAccessor.

### Changelog v3.43 → v3.44 (summary)

- **The SD card persists in the browser (§15).** Files added with "Add homebrew to SD card…" are mirrored under `sdmc/` in the origin-private file system (`workers/sd-persistence.ts`) and restored into the core's SD card when the CPU worker starts; "Empty SD card" clears both (`emulator_sd_card_clear` / `emulator_sd_clear_ffi`, §16 lifecycle message `sd-clear`). What the guest itself writes to the SD card is not mirrored yet (save management, Phase 6). e2e: `sd-card.spec.ts` (add, reload, restored; empty, reload, gone).

### Changelog v3.42 → v3.43 (summary)

- **Audio, end to end (§14).** Core: `audio/audio_ring.{h,c}` writes the §14 ring (layout.h offsets; write/read frame indices with release/acquire; a full ring drops and counts, never overwrites) and drains it for hosts without a device. `audout:u` (`hle/services/audio/audout.{h,c}`): ListAudioOuts/OpenAudioOut(+Auto), IAudioOut Start/Stop/Append(+Auto)/RegisterBufferEvent/GetReleased(+Auto)/Contains/BufferCount/PlayedSampleCount/Flush/Volume; 16-bit mono or stereo at 48kHz, paced by virtual time at exactly 400 ticks per frame, released buffers returned by tag with the buffer event signalled. Web: `src/audio/ring-processor.ts`, an AudioWorkletProcessor reading the ring straight out of the shared WebAssembly memory (never waits; silence + an underrun count on shortfall; linear-interpolating resampler steered by `ring-control.ts`, the §14 PI controller: setpoint half capacity, ±1% bound); `audio-output.ts` opens the 48kHz AudioContext on the first load (a user gesture) and resumes it on the next one if the browser started it suspended. CLI: `--dump-audio FILE` writes what the guest played as a WAV.
- **Tests:** `services_test` (audout: open, append, half-buffer then full-buffer pacing with tick remainders, exact ring samples, release-by-tag once, played count); `tests/unit/audio-rate.test.ts` (bounds, direction, a 0.5%-fast producer settles at the setpoint); `e2e/audio.spec.ts` (the worklet runs against the shared ring in production and dev builds).
- **Not yet, stated:** `audren:u` (the audio renderer most games and SDL-based homebrew use) - mixing voices, ADPCM, effects - is the next audio piece.

### Changelog v3.41 → v3.42 (summary)

- **§25 Phase 5, first deliverable started early: the predecoded interpreter.** `cpu/backends/interpreter/interp_predecode.c` decodes straight-line code once into blocks (≤32 ops; end at any branch/exception/system instruction or page end) held in a direct-mapped cache keyed by PC and validated by `vmm_generation()` (bumped on every map/unmap/reprotect and at create) plus a flush epoch (IC/DC maintenance, `invalidate_cache`/`clear_cache`). Only pages mapped executable and not writable are cached. Specialized handlers with precomputed fields cover add/sub (immediate, shifted register, with and without flags), logical (immediate, shifted register), move wide, ADR/ADRP (PC folded in), bitfield moves, conditional select, MADD/MSUB, every branch form, and general-register loads/stores (unsigned offset, LDUR/STUR, pre/post-index, register offset, LDP/STP); everything else - and any specialized access that crosses a page, faults, or has CONSTRAINED UNPREDICTABLE register overlap - runs the reference decoder for that execution. The run loop chains blocks itself, retires the common case inline, and applies the reference loop's budget/exclusive-grace rule before every instruction. `step()` stays on the reference decoder (it is what the hardware oracle tests). `VOLAND_NO_PREDECODE=1` (native) selects the reference loop for bisecting.
- **Result:** ~1.9× on hbmenu (optimized native build, identical virtual time, frame hash and output).
- **Equivalence, tested:** `tests/predecode_test.c` runs random streams of every specialized form plus raw random words through `run()` (random budgets, so blocks are entered and left mid-way) and through `step()` from identical images, comparing registers, SP, flags, PC, exit reason, fault address, cycle count and all data memory. Mutation-checked (a dropped 32-bit mask and a swapped load/writeback order are each caught within a few hundred streams); 600k streams across 6 seeds pass.
- `interp_condition_holds` and the vmm generation read are inline; the exclusive-grace constant moved to `interp_internal.h`.

### Changelog v3.40 → v3.41 (summary)

- **Homebrew in the browser, end to end.** hbmenu v3.6.1 boots in the web shell (~5s on SwiftShader Chromium), lists NROs the user adds to the emulated SD card, and launches them through the hbloader chain-loader; the launched program runs and the menu returns when it exits.
- **3D engine synchronization (§13):** `gpu_channel` keeps the B197 register file and executes SYNCPT_ACTION increments and REPORT_SEMAPHORE releases/counter reports (one- and four-word) - deko3d and NVN signal fences this way, and without it `dkFenceWait` spun forever. Rendering methods are stored and otherwise ignored (GPU worker, next).
- **Web shell:** "Add homebrew to SD card…" (`sd-add-files` / `sd-files-added`, §16 lifecycle messages: .nro → `/switch/`, other files → root, 64MB cap); loading sets the program's SD path from its file name and the RTC from the host clock; the CPU worker loads the system font from `public/fonts/` (Noto Sans, SIL OFL 1.1 - `OFL.txt` beside it) into pl:u; the loaded file stays attached while the program runs (the RomFS is read from it). New FFI exports: `emulator_set_program_path_ffi`, `emulator_set_rtc_ffi`, `emulator_set_shared_font_ffi`, `emulator_sd_write_file_ffi`, plus `_malloc`/`_free` (§24 export list updated; under MEMORY64 Emscripten's own wrappers take JS-number pointers, the `uint64_t` exports take BigInt).
- **voland-cli:** `--input SLICE:BUTTONS:SLICES` scripted player-1 input. New `native-release` preset (optimized interpreter: ~31 MIPS on an M1 vs ~5 in Debug) for running real homebrew natively.
- **Fix:** hid's npad trailer write overran a stack buffer by 8 bytes (battery levels end at +0x20, the buffer was 0x18) - invisible in Debug, a fortified-memcpy trap in optimized native builds and silent corruption in wasm (it broke input in the browser).
- **Tests:** `gpu_channel_test` gains the 3D sync path; `e2e/homebrew.spec.ts` (opt-in via `VOLAND_HOMEBREW_NRO` / `VOLAND_HOMEBREW_MENU=1`, so no third-party binary is needed in the repo) boots a real NRO in the browser and drives a homebrew menu to launch Voland's demo from the SD card.

### Changelog v3.39 → v3.40 (summary)

- **GPU command processing begins (§13).** `gpu/gpu_channel.{h,c}`: a GPFIFO submission is fetched and decoded as PFIFO does - GP entries (VA, length; control entries skipped), method headers (incrementing, non-incrementing, immediate, increment-once), subchannel class binding - and host methods execute (semaphore release 4/16-byte, acquire treated as satisfied, in-stream syncpoint increments). The **Maxwell DMA copy engine (B0B5)** runs CPU-side: 1D copies of any length, multi-line pitch ↔ block-linear copies with origins and block heights, component remap (sizes 1-4, constants, no-write), and its semaphore releases. nvdrv runs every SUBMIT_GPFIFO/KICKOFF_PB through it (`nvdrv_gpu_translate`: GPU VA → guest VA through the address-space mappings; channel state from the Emulator's service arena). Other classes' methods (3D, compute, 2D, inline-to-memory) are counted and ignored until their engines land in the GPU worker.
- **Result:** hbmenu v3.6.1 - libnx + deko3d, which composes its UI on the CPU and copies it to the swapchain image with the DMA engine - now renders its full menu (theme, shared font text, status bar) through Voland's present path.
- **Deviation, stated:** §13 routes GPU work through the command ring to the GPU worker. Copy-engine work is memory movement with no rendering, so it executes in the core where guest memory lives; rendering engines keep §13's plan.
- **Tests:** `gpu_channel_test` (every header form, bind/semaphore/syncpoint host methods, pitch → block-linear and back with origins, 100KB 1D copy, remap with constants, semaphore release, unmapped-VA fault accounting).

### Changelog v3.38 → v3.39 (summary)

- **First boot of real homebrew.** The released nx-hbmenu v3.6.1 (libnx + deko3d) now runs its whole startup on Voland, and libnx's own console renders to the screen through the real present path - the first pixels drawn by unmodified Switch software. (Used locally only; no third-party binary is in the repository.)
- **Services** (each registered with sm:, each answering libnx's request layouts): `set`/`set:sys` (firmware 17.0.0, US English, settings items), `apm` (+ISession), `appletOE`/`appletAE` (`hle/services/am/`: proxy and its nine interfaces, a message queue that starts with FocusStateChanged, in focus, handheld or docked (the user's per-game Console mode, `emulator_set_docked`: docked reports Console, Boost and 1920x1080 through am, apm and vi; **deviation:** a running title keeps the mode it read, and a change waits for its next start - a real Switch re-docks live with OperationModeChanged, but Tears of the Kingdom then re-creates its render targets over memory others used and the renderer drew the world black), storages with real IStorage/IStorageAccessor, library applets that start and complete at once - the §12 stub map), `time:*` (`hle/services/time/`: clocks over virtual time from a platform-set RTC (`emulator_set_rtc`, default 2026-01-01 so headless runs are deterministic), the seqlock'd clock shared memory libnx reads, calendar conversions at fixed UTC offsets - the device's location is the browser's time zone at boot (`emulator_set_utc_offset`; named "UTC", "Etc/GMT+5" and the like, or a city for half-hour zones), UTC headless; a rule loaded by another name (GMT, JST, Etc/GMT...) is that name's, an unknown name is the device's, and none has daylight saving; Animal Crossing's island clock is local time), `fsp-srv` (`hle/services/fs/`: SD card, save data created on first open, IFile/IDirectory/IStorage; another title's save opens only if that title saved, cache storages are listed and deleted by index, temporary storage is never archived and ends with its title, and a save left empty is none at the next start; the program's RomFS through OpenDataStorageByCurrentProcess; system archives are not shipped - TargetNotFound, §1.6), `vi:u` (`hle/services/vi/`: display service, IHOSBinderDriver, the Android IGraphicBufferProducer over parcels), `bsd:u`/`bsd:s` + `nifm:*` (`hle/services/network/`: an offline console - RegisterClient answers errno 0 (Super Mario Odyssey aborts on anything else), sockets fail ENETDOWN, nothing connects anywhere, rule 9), `pl:u` (`hle/services/pl/`: the shared-font block, serving a platform-supplied font - never Nintendo's), `psm` and `ts` (`hle/services/misc/`), `nsd:u`/`nsd:a` (names come back unchanged: no environment and no names of its own, rule 9), and the movie maker (`hle/services/grc/`: a title can set it up and draw into its off-screen 1280x720 layer, which no display shows; recording itself is refused as "no room", since nothing encodes video - Super Smash Bros. Ultimate sets it up when a saved replay's details open). A title that asks to be started again (IApplicationFunctions 12 with its own id, Super Smash Bros. Ultimate's change of language) ends and the page restarts it (`emulator_relaunch_wanted_ffi`). svcGetInfo's random entropy sub-types 0 and 1 are mixed with the console's id and clock in the browser, so the ids a title makes differ between players and boots; headless runs keep the fixed values.
- **Presentation (§13):** queued BufferQueue buffers are composited at 60Hz virtual vsync - nvmap id → guest VA, Tegra block-linear deswizzle (`gpu/block_linear.{h,c}`, the 16Bx2 GOB formula) or pitch copy, RGBA8/RGBX8/BGRA8/RGB565/RGBA4444 → RGBA8 - into the §6 slots. The release event is signalled exactly while a buffer is free (libnx's eventWait + async dequeue never spins); a synchronous dequeue with nothing free reclaims the oldest queued buffer (frame dropped) rather than block (§7). A buffer stays on screen for the swap interval its QueueBufferInput asks for (s32 at +44; 2..8 vsyncs, anything else counts as 1): a game that steps its world by a fixed time per frame sets its speed that way, and Breath of the Wild, which alternates between 2 and 3, ran 59 frames per console second while the field was ignored (2026-12-15). The scheduler gained `device_wake_at`: with every thread waiting, time jumps to the next vsync instead of reporting deadlock (only once a program has a display).
- **Kernel:** svcSetMemoryPermission (0x02; heap and loaded images - libnx's crt0 makes .data.rel.ro read-only), svcCreateTransferMemory (0x15; the range is reprotected while lent, closing returns it; unload restores lent pages before teardown), CNTPCT_EL0 reads (CNTVOFF = 0). `Service_Interface.on_close` lets services free per-object state when a session/domain object dies (storages, open files, directories, applets); objects a failed reply never delivered are released too.
- **Homebrew ABI (hbloader):** NROs are entered with X0 = a config-entry list (main thread handle, next-load path/argv buffers, argv, syscall hints, applet type, HOS version, random seed, loader info) mapped in the stack region, X1 = -1, LR = an `svc ExitProcess` stub. The NRO is copied onto the SD card at its program path (`emulator_set_program_path`; libnx reads its RomFS via argv[0]). When it exits having set a next load, that NRO is loaded from the SD card; when a chain-loaded app exits, the first NRO returns - hbloader's loop, so a homebrew menu can launch apps.
- **Storage (§15):** `hle/fs/ramfs.{h,c}` - an in-memory hierarchical filesystem (FAT-style block chains in one arena, Horizon fs Results) backing the SD card and saves for the Emulator's lifetime; `emulator_sd_card_write_file`/`_create_directory` for importers. Persisting it (OPFS on the web, a host directory natively) is the save-management task (Phase 6). Large service buffers (applet storages, compositor scratch, ramfs nodes) live in arenas, not the Emulator struct.
- **voland-cli:** `--sdmc DIR` (seed the SD card), `--font FILE` (pl:u's font), `--dump-frame FILE` (PPM of the newest frame), `--svc-stats`; the CLI consumes frames itself (`framebuffer_consume_all`), and keeps the program file open while it runs.
- **Contract change, stated (emulator.h):** the source passed to `emulator_load*` must now stay readable until unload (the RomFS is served from it).
- **Tests:** `block_linear_test` (GOB formula against libnx's GOB writer, block order, sizes, round trips), `ramfs_test`, `services_test` (vi BufferQueue down to composited pixels and release-event state, fsp-srv file/dir/save/RomFS paths, time calendar and clock shared memory, set:sys firmware, apm, am messages and storages incl. on_close).
- **Next, stated:** hbmenu draws its UI on the CPU and copies it to the swapchain image with the GPU's DMA engine (deko3d `dkCmdBufCopyBufferToImage`); until GPFIFO command processing exists the menu's frames are black. That is the next step (§13 GPU command ring).

### Changelog v3.37 → v3.38 (summary)

- **Shared memory** (`hle/kernel/shared_memory.{h,c}`): a pooled kernel object owning a run of guest physical pages, reference counted by handles plus its creating service; the last release frees the pages. SVCs MapSharedMemory 0x13 (W0 handle, X1 addr, X2 size, W3 perm) and UnmapSharedMemory 0x14: the view must be page-aligned, exactly the object's size, inside the ASLR region and outside heap/alias/stack (where libnx's `virtmemFindAslr` puts it), and match the object's remote permission; one view per object, tracked in `Process.shared_mappings` (QueryMemory reports MemType_SharedMem 0x06; teardown unmaps). CloseHandle releases shared-memory references. Services write the block through new `vmm_{read,write,fill}_physical()` - kernel-owned physical access, so updates land whether or not (and wherever) the guest has mapped it; §5's "HLE uses vmm only" rule holds.
- **hid** (`hle/services/hid/hid.{h,c}`), registered as `hid`: CreateAppletResource -> IAppletResource GetSharedMemoryHandle (the 0x40000-byte HidSharedMemory), SetSupportedNpadStyleSet/Get, SetSupportedNpadIdType (X buffer), ActivateNpad(+WithRevision), AcquireNpadStyleSetUpdateEventHandle (signalled on acquire and on every style change), GetPlayerLedPattern, joy hold / handheld activation / communication mode get+set, GetVibrationDeviceInfo, CreateActiveVibrationDeviceList, SendVibrationValue(s) (below), and named `_stub`s for mouse/keyboard/gesture/six-axis and the remaining vibration commands (§12 allowlist). **The shared-memory writer** samples the §18 input region at 200Hz of virtual time: input slot i drives npad No(i+1) in the title's preferred supported style (FullKey first; a handheld-only title gets slot 0 as the Handheld npad), each of the npad's seven common LIFOs advances in step (17 entries, consecutive sampling numbers, `tail` = newest - libnx `_hidGetStates` semantics), and style set, device type, colors, system properties and battery are rewritten on change. Stick-direction button bits are derived at half deflection. Offsets come from libnx's public `hid.h` structs (compiled offsetof shim). Test: `tests/hid_test.c` over real IPC and SVCs (handle refcounts, every Map/Unmap error path, QueryMemory type, read-only view, style negotiation, LIFO wraparound read exactly as libnx reads it, 200Hz gating, disconnect, handheld-only titles, unsupported ids, unmap/close/re-map, unload).
- **Touch screen (v3.55):** the input region's touch block feeds the HidTouchScreenLifo at the same 200Hz (Start attribute on new points, stable finger ids while held). Points are matched between samples by the touch block's press ids, so lifting one finger does not disturb the other.
- **Rumble:** SendVibrationValue(s) records each actuator's band amplitudes (handle -> npad No(n) = input slot n-1, Handheld = slot 0); once per scheduler pass `hid_publish_rumble` stores, per changed slot, the stronger actuator's low/high amplitude (0-255) plus a change counter as one atomic u32 in the input region's rumble block (`input_region.h`, after the touch block - the region's only core -> host part). The page reads it every rAF (`platform/web/src/input/rumble.ts`) and plays Gamepad API `dual-rumble` on that slot's pad (low band -> strong motor, high band -> weak), in short effects re-armed while the value holds, so a stalled page never leaves a pad buzzing. No postMessage (§6). HD Rumble's frequencies are not reproduced. Pads without an actuator are skipped, except player 1's on a touch phone (`(pointer: coarse)` with `navigator.vibrate`): there the phone itself vibrates, since most phone-clip and Bluetooth pads in Android Chrome cannot rumble. A phone motor has no strength, so a weaker rumble plays as shorter pulses in each 40 ms, and the same pattern is re-issued only at the re-arm interval (titles send a value every frame and `vibrate()` restarts its pattern). Tests: `tests/hid_test.c` (IPC -> region), `tests/input_region_test.c`, `platform/web/tests/unit/rumble.test.ts`. The page plays rumble only while the game runs, so a pause, crash or exit during a rumble stops the motor. The rumble block belongs to the session, not to a save state, so a new title and a loaded state check every slot once (`hid_recheck_rumble`) and overwrite what the previous machine left; a slot that already holds the right amplitudes is not written again.
- **Motion:** every sample also writes the npad's six-axis LIFOs (+0x1758 in the npad entry, six of 0x708: FullKey, Handheld, JoyDual left/right, JoyLeft, JoyRight - the one matching its style is live): a controller at rest (gravity on -Z, identity orientation, connected). Input-region button bit 30 is **Shake**, a gesture for players without a motion sensor (keyboard G; pad button 17 until it became Capture, §12): while held, the sensor swings side to side at 5 Hz with +-3 G on X, which is what motion throws (Super Mario Odyssey's cap tricks) read. It never reaches npad buttons; IsSixAxisSensorAtRest answers false while it is held or the controller turns. *2026-12-19:* input-region axes 4-6 carry the controller's **rotation rate** (`INPUT_AXIS_GYRO_*`: x to the controller's left, y toward the player, z up, 4096 units per rotation per second; the signs are the ones Breath of the Wild's motion aiming follows: -z turns right, +x tips the far end down); each 5 ms sample reports it as angular velocity and integrates it into the angle (rotations) and the orientation matrix, and gravity follows the orientation. The page's source is the mouse: while the right button is held on the game screen the pointer locks and movement turns the first controller (right = yaw right, down = pitch down; `src/input/motion.ts`, 0.12 degrees per pixel). Real gamepad motion (WebHID) and a phone's own sensor are not read yet.
- **Scope, stated:** the debug pad, mouse and keyboard LIFOs hold one idle sample (nothing connected) and the gesture LIFO stays empty; six-axis fusion settings are inert; Home/Capture are not npad buttons (they belong to the applet layer). §25's Phase 4 hid item is checked: N independent npads with style bits are what same-console multiplayer (§20) needs.

### Changelog v3.36 → v3.37 (summary)

- **§25 Phase 3 closed: voland-cli** (`platform/cli/voland_cli.c`, built on every native preset). `run <nca|nro>`: interpreter or noop backend, slice budget/limit, `--test-card`, `--expect-output`, `--expect-frame-hash`; streams guest output; exit codes 0 exited / 1 crashed / 2 deadlock / 3 slice limit / 4-5 failed expectations / 64 usage / 66 load failure; prints the newest framebuffer frame's FNV-1a-64 over its visible pixels - the golden-image hash. `verify-dump <file>`: NRO or decrypted NCA (type, program id, per-section plaintext probe; encrypted input reports §1.6's docs/DUMP.md message) plus a file fingerprint for bug reports - a fingerprint, not authenticity (§12). ctest: `cli_run_demo`, `cli_golden_test_card` (hash 777dcb7dfea1bd25 on every host), `cli_verify_dump_nca`, `cli_verify_dump_rejects`.
- **Deviations, stated:** §17's Dawn offscreen render-to-texture lands when there is GPU work to render (Phase 4) - until then every frame is CPU-side pixels in the §6 slots, which is exactly what the golden hash covers; `ptc-precompile`, `cache` and save import/export arrive with their features. §2 placed voland-cli under `platform/{windows,linux}/`; it lives in `platform/cli/` because it is portable C with no platform layer of its own (it also runs on macOS).

### Changelog v3.35 → v3.36 (summary)

- **Kernel events** (`hle/kernel/event.{h,c}`): a pooled object behind a readable and a writable handle (reference-counted by handles); signaled until cleared (no auto-reset on wait, as Horizon). SVCs SignalEvent 0x11, ClearEvent 0x12, ResetSignal 0x17 (InvalidState when not signaled), CreateEvent 0x45 (W1 writable, W2 readable); WaitSynchronization now waits on readable events as well as threads; CloseHandle releases event references. `hle_signal_event()` / `hle_create_event()` are the service-facing API. Test: `tests/guest/events.s` in `scheduler_test` (a worker signals while main blocks; ResetSignal twice; zero-timeout wait; stale close).
- **Syncpoints + GPU completion ring** (`gpu/syncpoint.{h,c}`): 192 syncpoints with max (promised) / min (reached) and wrap-safe comparisons; the §13 completion ring in its layout region - 64-byte header (write/read u32 indices), 8-byte (id, value) records, SPSC with acquire/release - with C push (native producer, tests) and drain. `emulator_run_slice()` drains it every slice through `nvdrv_poll_completions()`, which also signals EVENT_WAIT_ASYNC waiters. Test: `tests/syncpoint_test.c`.
- **nvdrv** (`hle/services/nvdrv/nvdrv.{h,c}`), registered with sm: as nvdrv, nvdrv:a, nvdrv:s, nvdrv:t: commands Open/Ioctl/Close/Initialize/QueryEvent/SetAruid/Ioctl2/Ioctl3 (+ a named stub for 13); devices nvmap, nvhost-ctrl, nvhost-ctrl-gpu (GM20B characteristics byte-for-byte from libnx's struct comments), nvhost-as-gpu, nvhost-gpu, nvhost-nvdec, nvhost-vic, nvhost-nvjpg; ioctl numbers and struct layouts from libnx's `nvidia/ioctl/*.c`. Ioctl buffers are read/written through vmm from A/X and B/C descriptors (pointer buffer size 0, so libnx uses A/B). **Scope, stated:** GPU work is not executed (Phase 4's command ring and engines) - GPFIFO/KICKOFF and host1x SUBMIT complete their syncpoint increments immediately, so syncpoint waits never block; unknown ioctls answer NvError NotImplemented and are logged. Test: `tests/nvdrv_test.c` over real IPC (sm: lookup, every device opened, nvmap create/alloc/param/id/from-id/two-step free, VA map/unmap/regions, GPFIFO fence, ctrl read/wait/timeout, VIC fence, characteristics, QueryEvent + EVENT_WAIT_ASYNC signalled by a completion-ring record).

### Changelog v3.34 → v3.35 (summary)

- **§25 Phase 3: first pixels.** `core/gpu/framebuffer.{h,c}` implements §6's handoff over the layout's framebuffer region: publish/consume u32 counters, two 24-byte slot metadata blocks (width, height, stride, format, frame number), slot N % 2; `framebuffer_acquire()` reports `FRAMEBUFFER_BUSY` while both slots await the consumer, `framebuffer_publish()` writes metadata then release-increments the publish counter and `emscripten_futex_wake`s it (Atomics.notify). `framebuffer_publish_test_card()` draws colour bars, a grey ramp and a checker strip; `wasm_entry.c` publishes it at boot so the display shows something until a guest presents. GPU worker: parks in `Atomics.waitAsync` on the publish counter (setTimeout polling where waitAsync is missing), presents the newest slot (`writeTexture` from the shared buffer + a fullscreen-triangle WGSL blit), sets consume = publish and notifies. The shell gained a 16:9 screen box; the transferred canvas is pinned over it (ResizeObserver). Tests: `tests/framebuffer_test.c` (rotation, backpressure, metadata bytes, card pixels), `e2e/display.spec.ts` (screenshot decoded with a 60-line PNG reader over node:zlib; all eight bars and the ramp checked).
- **Deviation, stated (framebuffer.h):** §6 has the CPU block (Atomics.wait, 100ms) when both slots are full; `framebuffer_acquire()` never blocks and the present path drops the frame instead - equivalent under the newest-wins rule, and the CPU worker's run loop stays responsive (§7).
- **e2e environment:** Playwright now runs full Chromium in new-headless mode with SwiftShader as the WebGPU adapter (`--use-webgpu-adapter=swiftshader`): the headless shell has no adapter by default and does not composite WebGPU canvases into screenshots. Rendering is software and deterministic, so CI needs no GPU.

### Changelog v3.33 → v3.34 (summary)

- **§25 Phase 2 closed: guest code runs in the browser.** NRO loader (`hle/loader/nro.{h,c}`; an NRO becomes a raw single-module image, so `process_bootstrap` gained `single_module` instead of a second mapping path), `emulator_load_nro()`/`emulator_load()`. Homebrew is entered with the Horizon ABI (X0 = 0, X1 = main thread handle); hbloader's homebrew-ABI config block (heap override, applet type, ...) is not provided yet - libnx programs also need Phase 4 services, so it lands with them. Web: the `web` preset now builds the interpreter; `wasm_entry.c` exports `emulator_run_slice_ffi` / `emulator_virtual_ticks_ffi` / `emulator_crash_pc_ffi` and forwards svcOutputDebugString through `Module.volandGuestOutput`; the CPU worker runs scheduler slices in ~12ms bursts between event-loop turns (pause/resume/new loads stay responsive) and posts `guest-output` / `run-state` lifecycle messages (§16 protocol additions; guest-paced, never per frame - §6); the shell shows the guest console and run state, with **Run the demo** loading `public/demo/hello.nro`. `tools/guest_asm.py nro` builds that demo from `tests/guest/hello.s`. Tests: `tests/nro_test.c` (the committed demo NRO end to end + `nro_open` rejections), `e2e/load.spec.ts` "the demo homebrew runs" (dev server and production build).
- **Bug fixed - web guest RAM was not page-aligned (latent since Phase 1).** `arena_allocate()` aligned the *offset* within the arena, not the address; on web, guest RAM is carved from a `malloc`'d arena whose base is only 8/16-aligned, so `guest_ram_base` was e.g. `0x6fec8`. vmm PTEs keep permission bits in the low 12 bits of the host offset (§5), so every guest page resolved up to 0xFFF bytes *below* its real backing: guest page 0 overlapped the WebAssembly stack. Phase 1 loads happened to corrupt unused bytes; the larger Phase 2 `Emulator` moved the stack under it and loads failed with impossible errors. Fix: `arena_allocate` aligns absolute addresses (padding counts against capacity), guest RAM is requested at `LAYOUT_GUEST_RAM_ALIGNMENT` (64KB) with that much slack in the arena. `tests/arena_test.c` fails on the old code. Native was unaffected (guest RAM is `mmap`ed there).
- **Oracle-found bug fixed:** SUQADD on 64-bit lanes did not saturate when the accumulator was negative and the unsigned addend large enough to overflow past INT64_MAX (seen at seeds 0x65 and 0xfeedface, 10,000 instances per class).
- Tests that assert the noop backend's contract (bounded run over filler bytes) now name `CPU_BACKEND_NOOP` instead of the active backend, so every suite passes under both native presets.
- **Verified:** native-noop 25/25 and native-interpreter 25/25 ctest; web build zero warnings; `npm test` 18/18; `npm run e2e` 8/8 (production + dev server).

### Changelog v3.32 → v3.33 (summary)

- **§25 Phase 2 scheduler and threading/sync HLE closed.** `core/hle/kernel/scheduler.{h,c}`: green threads (§7) - highest priority first, round-robin within a priority by last-run stamp; virtual time in 19.2 MHz ticks advanced by consumed cycles (fractional remainder carried) and published to each thread's CNTVCT_EL0 at run() entry; idle jumps to the earliest wake; DEADLOCK when every thread waits forever. `core/hle/kernel/svc_thread.{h,c}`: 25 SVCs (list in the header) with libnx's register ABI. Mutexes use Horizon's word format (owner handle | 0x40000000 waiters bit) through vmm; unlock hands ownership to the highest-priority, then longest-waiting waiter; a signalled condvar waiter re-acquires its mutex in the kernel, a timed-out one does not (libnx re-locks on TimedOut). `Emulator` owns the `Scheduler`; the bootstrap's main thread is adopted with its 0x8000 handle re-pointed (`handle_table_replace`); `emulator_run_slice()` returns RUNNING/IDLE/EXITED/CRASHED/DEADLOCK; `emulator_set_debug_output()` routes OutputDebugString; `emulator_create_with_backend()` lets tests run the interpreter under any preset. New kernel results: ResourceExhausted, InvalidPriority, InvalidCoreId, InvalidCombination, TimedOut, Cancelled, InvalidEnumValue.
- **Deviations, stated (svc_thread.h):** events and their SVCs arrive with the services that create them (Phase 4), so WaitSynchronization waits on thread handles only; core affinity is recorded but not enforced (one worker); no priority inheritance through mutexes; GetInfo answers the region/memory/id queries from the address-space carve-up and a fixed ~3.2GB application pool, RandomEntropy is a per-title splitmix of the program id.
- **Guest-program tests.** `tools/guest_asm.py` assembles position-independent ARM64 sources with clang and emits a C array (or an NRO), refusing anything with relocations; outputs are committed so no ARM toolchain is needed to build or test. `tests/guest_fixture.c` boots such code as a real process (NSO in a synthesized NCA through `emulator_load_program`). `tests/scheduler_test.c` runs `tests/guest/threads.s` (two workers × 1000 increments under a libnx-style mutex, WaitSynchronization on thread handles, a 1ms sleep checked against GetSystemTick) and `tests/guest/condvar.s` (500-item producer/consumer over two condvars, condvar and WaitForAddress timeouts, InvalidState on mismatch) at slice budgets from 7 to 100000 cycles, so preemption lands inside critical sections; at 7 cycles the mutex takes ~4000 kernel round trips. Mutation-checked: an unlock that never wakes its waiter is reported as DEADLOCK.

### Changelog v3.31 → v3.32 (summary)

- **§25 Phase 2 "Interpreter backend" closed: SIMD&FP.** `core/cpu/backends/interpreter/softfloat.{h,c}` - IEEE arithmetic with ARM semantics in integer arithmetic only (unpack with FPCR.FZ input flushing → exact 128-bit intermediate + sticky → one FPRound): add/sub/mul/mulx/div/sqrt/fused multiply-add, min/max(num), round-to-integral in every mode, compares, half/single/double conversions incl. round-to-odd (FCVTXN), FP↔integer/fixed-point, the architected FRECPE/FRSQRTE estimate algorithms and FRECPS/FRSQRTS steps, FRECPX. Host floats were rejected on §3's grounds - x86/ARM/wasm differ in NaN propagation, default NaN, flush-to-zero and underflow detection (ARM: before rounding), and wasm cannot set rounding modes or read flags. `interp_simd_fp.c` (scalar FP), `interp_simd.c` (Advanced SIMD vector and scalar: three-same, two-reg misc, across lanes, three-different, shift by immediate, modified immediate, copy, permute, EXT, TBL/TBX, by-element; QC saturation), `interp_simd_ldst.c` (LD1-4/ST1-4, single-lane, LDnR, post-index). ARMv8.0 only: FP16 arithmetic, FHM, RDM, dot product, FCMLA, FJCVTZS, FRINT32/64 and crypto (AES/SHA/PMULL.1Q) decode as undefined.
- **Oracle coverage now 53 classes** (24 integer + 8 scalar FP + 21 SIMD). FP templates feed signed zeros, infinities, quiet/signaling NaNs with payloads, denormals, rounding-boundary and integer-limit values, with FPCR randomized over FZ/DN/all four rounding modes and a pre-set FPSR so flag accumulation is compared too. Generators keep to ARMv8.0 where the host (ARMv8.5+) defines more - each excluded extension is named in the generator. Found and fixed by the oracle: conversions mis-decoded `sf` as the M bit; `sig >> 64` (undefined behavior in C) in FP→int when the exponent was 0; EXT rejecting odd `imm4`; scalar FSQRT accepted though only the vector form exists; asymmetric stick rounding in the web input mapping was caught earlier by its own unit test. Five seeds × 10,000 instances per class pass.

### Changelog v3.30 → v3.31 (summary)

- **§25 Phase 2 opened: interpreter backend, integer half.** `core/cpu/backends/interpreter/` (`interpreter.c` state/run loop/vtable, `interp_dp_immediate.c`, `interp_dp_register.c`, `interp_branch_system.c`, `interp_load_store.c`, `interp_simd_fp.c` stub). Fetch-decode-execute through `vmm_translate_inline`/`vmm_*_cross_page` (§5; fetch requires X, loads R, stores W). Semantics from the Arm ARM pseudocode, no emulator code reused. ARMv8.0 exactly - the Switch's Cortex-A57 - so LSE atomics, RCpc, PAC, MTE, BTI-era and later encodings are undefined, as on the console; CRC32 (present on A57) is implemented. Faulting instructions leave architectural state untouched (writeback after the access). The interpreter is always compiled; `-DCPU_BACKEND=interpreter` makes it the active backend.
- **§8 interface additions:** `get_vector_reg`/`set_vector_reg` (V0-V31 as `CPU_Vector_Register` lo/hi) - the interface had no SIMD&FP state at all; `CPU_PSTATE_N/Z/C/V` (NZCV in bits 31:28, the NZCV register's own layout, now stated); `CPU_SYSREG_TPIDR_EL0/NZCV/FPCR/FPSR/CNTFRQ_EL0/CNTVCT_EL0/CTR_EL0/DCZID_EL0`. The noop backend implements the new accessors.
- **§7 behaviors realized:** SVC advances PC past itself, runs the HLE handler, exits `CPU_EXIT_SVC`; BRK exits `CPU_EXIT_BREAKPOINT`; undefined → undefined handler + `CPU_EXIT_FAULT` with PC on the instruction. The exclusive monitor is per thread, cleared at `run()` entry, and `run()` never yields while it is held (≤64-instruction grace), so a LDAXR/STLXR pair is never split by preemption. CNTVCT_EL0 is scaled from the interpreter's own cycle count (19.2 MHz over a nominal 1.02 GHz) until the scheduler's virtual time owns it. Cache maintenance is a no-op: there is no translation cache yet, so self-modifying code is always seen.
- **Hardware oracle.** `tests/a64_diff_test.c` + `tests/a64_oracle_stub.S` (built on ARM64 hosts): random instances of 24 instruction classes run natively in a JIT page and in the interpreter, with guest memory mapped at the same virtual addresses as the host buffers so pointers and PC-relative results compare directly; all X registers (bar Darwin's X18), NZCV, V0-V31, FPSR and 64KB of memory must match, and undefined (SIGILL) / faulting (SIGBUS) outcomes must agree. 1.2M instructions across five seeds match an Apple M1. One deliberate divergence, handled in the generator: the M1 has FEAT_LSE2 and completes misaligned exclusive/acquire accesses that stay within 16 bytes; ARMv8.0 faults on them and so does the interpreter, so generated misalignments always cross 16 bytes, where both must fault. Mutation-checked (a broken 32-bit carry fails five classes at once).
- `tests/interpreter_test.c` (portable): data-driven branch vectors (B/BL/B.cond incl. NV/CBZ/CBNZ/TBZ/TBNZ/BR/BLR x30/RET), SVC return address and handler, BRK, UDF, a faulting post-index load and a page-straddling STP leaving registers and memory untouched, misaligned-PC and non-executable fetch faults, LSE/PAC/RCpc encodings undefined, TPIDRRO_EL0 read-only to MSR, an LDAXR/STLXR increment loop, failing store-exclusive, CLREX, the §7 exclusive grace, bounded run() budget accounting. Encodings cross-checked with clang's assembler.

### Changelog v3.29 → v3.30 (summary)

- **§25 Phase 1 "Input region + seqlock writer/reader" closed - and with it Phase 1.** `core/common/input_region.{h,c}`: the §18 slot layout made exact (see the §18 note), C11-atomic seqlock with a bounded reader (≤4 attempts, never waits, caller keeps its previous state on failure) and a writer half for native platforms. `platform/web/src/input/`: `input-region.ts` (Atomics.add around DataView payload writes over the shared memory), `gamepad-mapping.ts` (Standard Gamepad → Switch bits with the positional A↔B / X↔Y swap, Y axes inverted, symmetric rounding), `keyboard-mapping.ts` (default profile on `KeyboardEvent.code`), `input-loop.ts` (rAF pump; slot N = gamepad N, keyboard on slot 0 when free; connect/disconnect as the §16 `controller-connected`/`controller-disconnected` lifecycle messages, payload never over postMessage). `tsconfig.json` gains `allowImportingTsExtensions` so these modules run unchanged under Node's test runner.
- **Placement:** `core/common/` beside `layout.h` - the region is a layout region (host memory, not guest), and §2 has no input directory. The hid: shared-memory writer (Phase 4) is its consumer.
- Tests: `tests/input_region_test.c` (HidNpadButton bit positions, offsets, the shared vectors byte-for-byte, eight independent slots with canaries either side, odd-sequence rejection leaving `out` untouched, a 200k-write two-thread stress run; mutation-checked - removing the torn-read check fails the stress run), `platform/web/tests/unit/input-region.test.ts` (the same vectors, sequence parity, label swap, axis inversion/clamping, keyboard profile, slot policy). The web test caught a real rounding asymmetry (`Math.round(-x.5)` rounds up), fixed.
- **Verified:** native 21/21 ctest, web build zero warnings, `npm test` 18/18, `npm run e2e` 6/6 (production build and dev server).

### Changelog v3.28 → v3.29 (summary)

- **§25 Phase 1 "Minimal IPC + sm: stub" closed.** New: `core/hle/kernel/handle_table.{h,c}` (1024 entries, Horizon `(linear_id << 15) | index` encoding with a 15-bit generation that skips 0, lowest-slot reuse, type-checked lookup; process_bootstrap adds the main thread first so X1 = 0x8000 is a live entry), `ipc.{h,c}` (HIPC parse of every descriptor kind with bounds enforced against the 0x100-byte buffer; CMIF with the domain header when the *session* is a domain; TIPC as HIPC type 16 + id; replies encoded for the request's framing; a fixed 256-session pool whose sessions each carry a 64-entry domain object table; control commands ConvertCurrentObjectToDomain, QueryPointerBufferSize, CloneCurrentObject[Ex]; bsearch command tables), `svc_ipc.{h,c}` (ConnectToNamedPort 0x1F, SendSyncRequest 0x21, CloseHandle 0x16) and `services/sm/sm.{h,c}` (RegisterClient, GetServiceHandle, name validation as Atmosphère's sm does it, a registry that owns its own `Service_Interface` so there is no global). `HLE_Context` gains `sessions`/`sm`; `Process` gains `handles`; `Emulator` owns the pool and registry. Wire formats checked against libnx's `sf/hipc.h`, `sf/cmif.h`, `sf/tipc.h`, `sf/service.h` and `svc.s`; result values against libnx `result.h` and Atmosphère's `sm_results.hpp`/`sf_results.hpp`/`svc_results.hpp`.
- **Doc and constant bugs fixed** (found while verifying against libnx): §12's dispatch table had **CloseHandle at 0x26** - that is svcBreak; CloseHandle is 0x16. **`HLE_RESULT_NOT_IMPLEMENTED` was 0xF601**, which is `(123 << 9) | 1` = ConnectionClosed - every unknown SVC told the guest its connection had closed; now 0x4201 (NotImplemented = 33). `HLE_RESULT_NOT_FOUND` (0xE002) and `HLE_RESULT_ALREADY_EXISTS` (0xFA02) were module-2 values; now the kernel's 0xF201/0xF401. Added OUT_OF_SESSIONS, OUT_OF_HANDLES, OUT_OF_RANGE, CONNECTION_CLOSED, INVALID_STATE, INVALID_USER_POINTER (115) and MESSAGE_TOO_LARGE (260).
- **Deviations, stated:** (a) `Service_Command_Fn` takes `HLE_Context*` first - commands that return sessions must reach the pool and handle table. (b) Per-object state is one `uint64_t` in the fixed pool, not a struct services extend (no malloc); service-global state hangs off `Service_Interface.service_state`. (c) Unknown commands answer sf UnknownCommandId 0x1BA0A in the reply - what a real service returns - not a kernel NotImplemented; the log-and-never-silent-success policy is unchanged, and `TRACE_UNIMPL_CMD` waits for the §23 trace API. (d) CMIF-level garbage (no SFCI magic, malformed domain header) is answered with an sf result in a delivered reply; HIPC-level garbage fails SendSyncRequest with MessageTooLarge and leaves TLS untouched. (e) sm: GetServiceHandle for an unregistered name answers NotRegistered immediately instead of deferring (under HLE the wait could never end); service access control from main.npdm is not enforced yet. (f) Cloning a domain session copies its object table rather than sharing it; nothing in Phase 1 clones a domain. (g) SendSyncRequest never blocks; a service that must wait needs the Phase 2 scheduler.
- Tests: `handle_table_test` (encoding, generations, reuse, wrap, exhaustion leaves the table byte-identical), `ipc_parse_test` (byte-exact HIPC/CMIF/domain/TIPC parse with 39-bit descriptor addresses, HIPC- vs CMIF-level rejections, reply encoding decoded the way libnx's `cmifParseResponse` does), `svc_ipc_test` (through `hle_on_svc` with the command buffer in the main thread's real TLS block: ports and name edge cases incl. a name ending at an unmapped page, sm: before/after RegisterClient, CMIF and TIPC GetServiceHandle on one session, a registered test service reached end to end, control commands, domain ids vs move handles, libnx's objects-before-handles order, domain table and session pool exhaustion, failing handlers leaking nothing, Close, unload dropping every session). Request encoding in `tests/ipc_fixtures.c` restates libnx's layout independently of `ipc.c`. Mutation-checked: removing the generation check, the 16-byte CMIF alignment, the domain header, the unknown-command result or the object/handle ordering each fails a test.
- **Verified:** AppleClang native 20/20 ctest, zero warnings; Emscripten 6.0.10 web build, zero warnings.

### Changelog v3.27 → v3.28 (summary)

- **§25 Phase 1 "User-facing error path for encrypted input → dumping guide" closed.** The core half already existed (structural `RESULT_ENCRYPTED_INPUT` detection, §12 loader note); what was missing was any way for a browser user to reach it. **Core (no header changes):** `core/stubs/wasm_entry.c` gains `emulator_load_program_ffi(file_size, aslr_seed)`, `emulator_unload_program_ffi`, `emulator_last_error_message_ffi` (address of the static `Error.message`) and `emulator_program_id_ffi`. The NCA's `Byte_Source` is backed by an `EM_JS` hook that calls `Module.volandReadGameFile`, which the CPU worker supplies through the module factory options and realizes with `FileReaderSync` over `File.slice()` written straight into linear memory (§15: the file is never copied in whole). `core/CMakeLists.txt` stages `switch_core.{js,wasm}` into `platform/web/public/core/` after every web link (the copy step `cpu.worker.ts` said was "not wired up yet"; the directory is gitignored). **Web:** `bindings/load.ts` maps core Result codes to four user-actionable reasons (`encrypted-input`, `unsupported-content`, `read-failed`, `internal`); `src/ui/LoadPanel.tsx` adds a file picker to the shell and renders either the loaded title id + entry point, or the error with a link to `docs/DUMP.md` and the core's message verbatim. Encrypted detection stays in the core - the UI never inspects bytes or file extensions.
- **§16 deviation, stated:** `load-game` carries a `File`, not `titleId + FileSystemFileHandle`. `File` is what both the FSA path (`handle.getFile()`) and the non-Chromium `<input type="file">` fallback (§15) yield, and the title id is an *output* of parsing main.npdm, not an input the main thread can know. The outcome comes back as `game-loaded { titleId, entryPoint }` or a new `load-failed { failure }` (rather than the generic `error`, which `main.ts` treats as a fatal worker failure). `game-loaded` carries no `title` string yet: the display name lives in the Control NCA's NACP, which the loader does not read.
- **§24:** `EXPORTED_FUNCTIONS` gains the four load exports. The §24 listing was already illustrative (it names `_scheduler_tick`, which does not exist until Phase 2); `CMakeLists.txt` is authoritative and §24 now says so.
- Tests: `tests/program_nca_fixture.c` (ctest) writes a fully synthetic PROGRAM NCA to `build/native-noop/fixtures/synthetic_program.nca` and proves it loads *from disk* through a file-backed `Byte_Source`; `platform/web/tests/unit/load.test.ts` covers the Result mapping, the wording/guide-link choice, title-id formatting and the bounded C-string read; `platform/web/e2e/load.spec.ts` drives headless Chromium through the real wasm64 core for both outcomes - a noise file named `game.nsp` yields `data-reason="encrypted-input"` with the guide link, and the synthetic NCA loads with title id `0100000000042000`. The load e2e skips with an explicit reason when the core is not staged, so `boot.spec.ts` keeps working without Emscripten.
- **Verified:** Emscripten 6.0.10 `web` preset, zero warnings; native `native-noop` (AppleClang) 17/17 ctest, zero warnings; `npm run typecheck`, `npm test` 12/12, `npm run e2e` 3/3.

### Changelog v3.26 → v3.27 (summary)

- **§25 Phase 1 "Memory HLE" closed** (SetHeapSize, MapMemory, QueryMemory - the checkbox's own title - plus UnmapMemory, MapMemory's inverse, named alongside the other three in §12's priority list). New `core/hle/kernel/svc_memory.{h,c}`, header-reviewed before implementation. `HLE_Context` (`hle.h`) gains `vmm`/`process`/`pages` pointers - the same "environment bundle" shape `Thread_Env` already used for thread creation - so the four handlers stay plain functions over data they don't own; `hle_context_init` and `process_teardown` (now also releasing the heap and unwinding live borrows) both gained a parameter, a small, mechanical ripple into `emulator.c` and three test files.
- **Register ABI verified against libnx's `svc.s`/`svc.h`** (the public SDK every title links, not another emulator's implementation) rather than assumed from C parameter order, which the dispatch table's own comment does NOT hold for these four - two have an out-pointer first C parameter that the kernel never actually sees. Correction found this way: **SetHeapSize's requested size arrives in X1, not X0** - libnx's raw stub leaves X0 untouched by the syscall itself, only using it locally afterward to store the kernel's returned heap-base register into the caller's out-pointer. QueryMemory: X0 is the *guest* address the kernel writes the `MemoryInfo` struct into, X2 is the query address, X1 is dead the same way SetHeapSize's X0 is.
- **MapMemory/UnmapMemory semantics corroborated against real usage**, not just the kernel's stated capability: switchbrew/libnx document that the source range is reprotected to `Perm_None` (mirror, not move) and that a partial unmap is kernel-legal, but libnx's actual `thread.c` - the only real-world caller (`threadCreate`/`threadClose`, backing a thread's stack-in-heap trick) - always maps and unmaps the *exact same* `(dst, src, size)` triple it stored. Voland's UnmapMemory requires that exact match; stated as a deviation in `svc_memory.h` rather than implemented against the kernel's full generality, since nothing exercises it.
- **`vmm_guest_to_host` + `layout_get()->guest_ram_base`, not a new vmm accessor**, recovers the guest-physical address MapMemory needs to alias and SetHeapSize's shrink needs to release - vmm's PTE format deliberately erases `guest_pa` into a host offset at map time (§5), and adding a reverse accessor for one caller was rejected in favor of reusing the sanctioned "get a host pointer, borrow-scoped" API already used everywhere else.
- **`page_allocator.{h,c}` gained release** (`page_allocator_free`, a small freelist): the first real caller of the release path its own header already anticipated. First-fit allocation, checking the freelist before bumping; a free adjacent to the bump cursor retracts it directly rather than entering the freelist (so a shrink-then-regrow of the same tail costs nothing); coalescing elsewhere is deliberately minimal - the cursor and at most one existing neighbor, not a general merge - stated as sized to Phase 1's one shrinking consumer, not a general-purpose allocator.
- **A dispatch-wide borrow scope was tried first and rejected during testing**, not shipped: bracketing all of `hle_on_svc` in one `vmm_borrow_scope_begin/end` pair (as `vmm.h`'s own comment on the pattern suggested) immediately hit `vmm.c`'s debug borrow cap (`VMM_DEBUG_MAX_BORROWS` = 64) - SetHeapSize's shrink path can call `vmm_guest_to_host` once per released page, hundreds of times in one dispatch, and the cap exists to catch a *leaking* handler, not to size a loop. Fixed by scoping each `vmm_guest_to_host` call individually instead of dispatch-wide: a fast path tries the whole range as one physical run first (the common case - one grow is one `page_allocator_allocate` run in one `vmm_map` call), falling back to one page at a time, each in its own scope, only when the backing is fragmented.
- **QueryMemory's `MemoryInfo.type`/`attr` fidelity is deliberately partial, stated in `svc_memory.h`**: Horizon's real `MemoryType` has ~30 values; Voland reports only the five address-space-region buckets (code/heap/stack/TLS/unmapped) reachable by a title before the SVCs that create the other kinds (transfer memory, IPC buffers, module code, ...) exist - a closure argument over Phase 1, not an unexamined gap, using Horizon's own numeric encoding for the values it does model (`HLE_MEMTYPE_HEAP=0x05`, `HLE_MEMTYPE_MAPPED_MEMORY=0x0B`, etc., from libnx's enum) so a title decoding them raw is not lied to. `attr` (e.g. `MemAttr_IsBorrowed`) is always 0 - the observable behavior (inaccessible) already comes through `perm` exactly.
- **`HLE_RESULT_OUT_OF_MEMORY` corrected** from `0x1A01` (module 13, no matching `KernelError_*` - a Phase 0 placeholder never actually returned to a guest register until now) to `0xD001` (`KernelError_OutOfMemory` = 104), verified against libnx's `result.h`. Three constants added for the same reason, same source: `HLE_RESULT_INVALID_SIZE` (0xCA01, 101), `HLE_RESULT_INVALID_MEMORY_STATE` (0xD401, 106, aka `InvalidCurrentMemory`), `HLE_RESULT_INVALID_MEMORY_RANGE` (0xDC01, 110).
- **Unrelated fix surfaced by a `-Werror` pass:** a stray `/*` inside a `romfs.c` doc comment (pre-existing, predates this change) tripped `-Wcomment` under GCC `-Werror`; reworded, no behavior change.
- Tests: new `tests/svc_memory_test.c` (SVC-path style, like `thread_test.c` - a real `process_bootstrap()` over a synthesized one-module ExeFS, `hle_on_svc` driven directly, state asserted through the CPU backend and vmm) covering heap grow/shrink/regrow with granule-alignment and region-capacity rejection, MapMemory/UnmapMemory's happy path plus every rejection path plus borrow-table exhaustion plus exact-match enforcement, QueryMemory across every modeled region, and a scenario that deliberately forces `page_allocator`'s freelist path (not just cursor retraction) by interleaving an unrelated allocation the way Phase 2's `CreateThread` eventually will. `tests/page_allocator_test.c` extended with release/coalesce/split/exhaustion coverage. Mechanical call-site updates in `emulator.c`, `process_test.c`, `thread_test.c`, `smoke_phase0.c` for the two changed signatures and two SVC ids those tests used as "anything unimplemented" stand-ins that are no longer unimplemented (0x01 → 0x02).
- **Verified:** MSVC (VS 2026 Build Tools, `cl` via `Launch-VsDevShell.ps1`) and GCC 16.2.1 (WSL), 16/16 ctest on both; zero diagnostics at MSVC `/W4 /WX` and GCC `-Werror` (the romfs.c fix above was needed to get there). Mutation-checked: disabling the shrink-vs-live-borrow guard aborts on an internal vmm invariant (attempting to read a page still reprotected to `VMM_PERM_NONE`) rather than corrupting state silently; disabling UnmapMemory's exact-match check aborts inside `vmm_unmap` the same way; disabling `page_allocator`'s cursor-retraction branch is caught directly by `page_allocator_test`'s `used_bytes` assertion. All three reverted and reverified clean afterward.

### Changelog v3.25 → v3.26 (summary)

- **§25 Phase 1 "TLS allocation + tpidrro_el0 plumbing" closed.** Two `core/hle/kernel/` units, headers reviewed before implementation. **`tls.{h,c}`**: the per-process TLS page allocator §12 names - `TLS_BLOCK_BYTES` (0x200) blocks, eight per `VMM_PAGE_SIZE` page, pages mapped RW through vmm on demand from the process's `tls_io` region (page *n* at `base + n·PAGE`), each block zeroed on allocation through a vmm borrow, freed blocks returned to their page's bitmap, lowest-page/lowest-block selection so the address sequence is deterministic, fixed cap `TLS_MAX_PAGES` = 64 (512 threads, no `malloc`), `tls_free` rejects anything that is not the base of a live block. **`thread.{h,c}`**: `Guest_Thread` = owned `CPU_State` + TLS block + entry/stack/priority/core; `thread_create` allocates the block, creates the state via the backend with the HLE SVC/undefined handlers installed, arms X0/SP/PC/PSTATE and writes `tpidrro_el0` **once** through `set_sys_reg` - under green threading (§7) "set on every context switch" reduces to "each state carries its own", since the scheduler switches by running a different state. `Process` now owns a `TLS_Allocator` (`tls` replaces the ad-hoc `tls_page_gva`/`tls_blocks_used` pair; `PROCESS_TLS_*` constants moved to `tls.h`); the main thread's block is its first allocation and rollback/teardown go through `tls_allocator_teardown`. Tests: `tests/tls_test.c` (init validation, mapping on first use only, in-page fill then second page, mid-page free reuse before a higher page, lower-page-wins, rejected frees, zeroing over a deliberately dirtied physical page, freed-not-zeroed, region-full / page-cap / physical-exhaustion each with the allocator unchanged, teardown unmaps every page), `tests/thread_test.c` (register file and `tpidrro_el0` asserted through the backend interface, distinct states/blocks per thread, SVC path through the thread's state, range/alignment/NULL rejections, TLS exhaustion leaking no state, destroy-then-reuse), `process_test` extended (main-thread block is `tls.mapped[0]` with `blocks_in_use == 1`, a post-bootstrap allocation lands at `+0x200`, rollback when pages run out exactly at the TLS page). Verified: GCC 16.2.1 (WSL) 15/15 ctest, zero new diagnostics; mutation-checked (no block zeroing → `tls_test` + `process_test` fail; no `tpidrro_el0` write → `thread_test` fails).
- **Scope stated, not stubbed:** §7's scheduler fields of `Guest_Thread` (`run_state`, `wake_at_ns`, `waiting_on`, run-queue links), the CreateThread SVC, the handle-table entry, and folding the main thread into a `Guest_Thread` all arrive with the Phase 2 scheduler. The main thread stays armed into the emulator's single `CPU_State` by `process_enter_main_thread`.
- **Deviation stated:** TLS pages grow upward from `tls_io.base` and nothing else is placed in that region yet; the region allocator that interleaves transfer memory with TLS pages lands with transfer memory (§12), and `tls_free`/`tls_is_allocated` already locate pages by table lookup rather than arithmetic so that change does not reach them.

### Changelog v3.24 → v3.25 (summary)

- **§12 process bootstrap implemented (closes the §25 Phase 1 loader checkbox and "load executable sections through vmm mappings").** `core/hle/kernel/` gains three units, each header-reviewed before implementation. **`page_allocator.{h,c}`**: guest *physical* page allocator over the layout's guest RAM - `vmm_map` needs a `guest_pa` and nothing handed them out; bump-only (nothing in bootstrap frees; a freelist lands with the memory HLE). **`address_space.{h,c}`**: the Horizon 39-bit carve-up (`code` at 128MB, then `alias` 64GB / `heap` 6GB / `stack` 2GB / `tls_io` 64GB back to back) as one struct - the "single source of truth" GetInfo will answer from; caller-seeded ASLR shifts the code base by 2MB granules, seed 0 = deterministic. **`process.{h,c}`**: steps 2-4 - opens the ExeFS NSOs in Horizon order (`rtld, main, subsdk0-9, sdk`; `main` mandatory), maps each image RW from freshly allocated pages, decompresses segments *straight into borrowed guest pages* inside a `vmm_borrow_scope` (the "section-copy pass" §5 provides for; no pointer arithmetic into guest RAM outside vmm), zeroes .bss, reprotects .text RX / .rodata R / .data+.bss RW, maps the npdm-sized main-thread stack behind an unmapped guard page and one TLS page, and `process_enter_main_thread` writes the Horizon entry ABI through the backend: X0 = 0, X1 = main thread handle, SP = stack top, PC = rtld's (or main's) .text base, `tpidrro_el0` = TLS block. Every failure unwinds its own mappings. `emulator_load_program(emu, nca, aslr_seed)` / `emulator_unload_program` run the whole path (NCA → ExeFS → npdm → bootstrap → armed `cpu_state`) with a per-call loader arena; the §1.6 encrypted-input message surfaces through it unchanged. `cpu.h` gains `CPU_SYSREG_ENCODE` (MRS/MSR field encoding) and `CPU_SYSREG_TPIDRRO_EL0`; the noop backend now stores that one register so the plumbing is observable. Tests: `tests/page_allocator_test.c`, `tests/address_space_test.c` (exact no-ASLR bases, invariants under seeds, fit limits), `tests/process_test.c` (four-module ExeFS; permissions asserted via `vmm_query`, bytes via `vmm_read_block`, zeroing over deliberately dirtied physical pages, entry ABI via the backend, ASLR, rollback on page exhaustion, missing `main`, corrupt NSO, 36-bit npdm, teardown-then-rebootstrap), `loader_smoke` extended through `emulator_load_program`. Verified: MSVC 19.51 13/13 ctest, zero diagnostics at `/W4 /WX`; GCC 16.2.1 (WSL) `-Werror` 13/13; mutation-checked (no text reprotect, no rollback, no image zeroing, no stack zeroing, X1 unset, wrong entry module) - tests fail on each.
- **Bootstrap hardening from the post-landing test campaign** (disk-backed synthetic NCA through `emulator_load_program`, 30k mutation-fuzz iterations under ASan/UBSan with a full address-space walk after every rejected load, edge probes): two fixes. (1) `entry_point` was the image base; it is now the first module's `.text` base - identical for retail NSOs (`.text` at offset 0) but the image base is RW when `nso_open`'s permitted non-zero `.text` offset is used. (2) The main-thread stack is validated against `Address_Space.stack` before mapping (`INVALID_ARGUMENT`, "does not fit the stack region"); previously a region-sized stack spilled one page into `tls_io` and was rejected only because the TLS page happened to collide. Both have `process_test` cases. Observed and left as designed: a 0-byte *compressed* empty segment is rejected (LZ4 needs one token byte; real compressors emit it), and payload corruption that still decodes to the declared length loads silently (no hash verification, §12 loader note).
- **§12 bootstrap deviations, stated:** (1) *region order under ASLR is fixed* (code, an unmapped gap of 2-4MB, heap, stack, tls_io, a 512MB window for `nn::ro` modules, alias); Horizon also shuffles the order. The guest learns bases only via GetInfo, so it cannot observe the difference, and a fixed order keeps a seed reproducible. The alias region comes last (it came second until 2026-12-25) and the seed shifts the code base by at most 1GB, not anywhere in 512GB: so everything but the end of the 64GB alias region lies in the first 32GB, where compiled code translates with one load (§5). tls_io is 1GB, not Horizon's 64GB; no SVC reports its size. (2) *Execute-only .text (NSO flag bit 6, firmware 20.0.0+) is mapped RX, not X*: the guest cannot tell without a fault it never takes, and X-only would forbid the interpreter's own fetches. (3) *32-bit address spaces* return `NOT_IMPLEMENTED`. The *36-bit* layout (early 1.x titles) was added later: the same region order inside [128MB, 64GB), with alias 6GB / heap 6GB / stack 2GB / tls_io 2GB. Guests read every bound from GetInfo, so only consistency and the 2^36 ceiling matter. Later still, Breath of the Wild showed that a pre-2.0 SDK does not read the bounds: it maps thread stacks (MapMemory) at addresses it picks itself in [128MB, 2GB), and shared memory at random picks anywhere in the space, retrying only after InvalidCurrentMemory. So a 36-bit space is laid out as Horizon does: code at 128MB, the stack region from code end to 2GB (no ASLR shift), then alias / heap / tls_io from 2GB, and a shared-memory pick inside heap or alias answers InvalidCurrentMemory rather than InvalidMemoryRange. (4) The *main thread handle* is the constant `PROCESS_MAIN_THREAD_HANDLE` (0x8000: Horizon's `(linear_id << 15) | index` for the first entry); the Phase 2 handle table must issue exactly that entry to the main thread. (5) The bootstrap rewinds the shared scratch arena to an entry mark between segments by writing `used_bytes` directly (the ExeFS directory lives in the same arena, so `arena_reset` is off limits); a `arena_mark/arena_rewind` pair in `arena.h` is the tidy form and should land when a second caller needs it. (6) Tripwire hits, justified: `page_allocator.c` reads `guest_ram_size` for bounds only; `process.c` offsets a pointer *borrowed from vmm* within its scope.

### Changelog v3.23 → v3.24 (summary)

- **§12 NSO loader implemented (second part of the §25 Phase 1 loader checkbox; process bootstrap remains).** `core/hle/loader/nso.{h,c}`: header parse (`nso_open`) over a `byte_source`, per-segment decompression (`nso_read_segment`) into a caller buffer, and `nso_module_id_hex` for the §19 buildId form. The descriptor exposes the three segments (file/memory offset, file/memory size, compressed and hash flags), bss, the page-rounded `image_size` the bootstrap must reserve, the module id/name, the `.rodata` sub-sections (api_info/dynstr/dynsym), and the 20.0.0+ execute-only-text flag. Loading into guest memory, base-address choice and permissions are deliberately NOT here — they are the next checkbox ("through vmm mappings") and nso.h has no vmm dependency. Validation per §19 (memory safety, not authenticity): magic/version, segment file ranges, a 512MB size cap, raw-segment size equality, page-aligned and ascending non-overlapping segments, sub-sections inside `.rodata`; per-segment SHA-256 hashes are carried as flags and not verified (§12 loader note). The 22.0.0+ zstd ("zbic") flag is refused with `NOT_IMPLEMENTED` rather than mis-decoded as LZ4. **LZ4 vendored** as `core/third_party/lz4/` (upstream v1.10.0 `lz4.{c,h}` + LICENSE), built with `LZ4_STATIC_LINKING_ONLY_DISABLE_MEMORY_ALLOCATION` + `LZ4_HEAPMODE=0` so no allocator is linked; `-Wmissing-prototypes` relaxed for that one file (upstream defines one internal helper without a prototype). §2 and §26 updated to name the directory and the "one library" wording. Tests: `tests/nso_test.c` over `fixture_build_nso()` images (layout restated; segments compressed with the vendored compressor as the reference encoder) covering all compressed/raw flag mixes, round trips, twelve header rejections, read-side errors (arena exhaustion, malformed stream, declared/decoded length mismatch); `tests/loader_smoke.c` now composes NCA → ExeFS → NSO → decompressed `.text` and raw `.data`. Verified: MSVC 19.51 Debug 10/10 ctest, zero diagnostics at `/W4 /WX` including `lz4.c`; GCC 16.2.1 (WSL) `-Werror` 10/10; mutation-checked (magic check, decoded-length check, overlap check) — tests fail on each.
- **Noted, not fixed (pre-existing):** `core/hle/loader/romfs.c:277` trips GCC `-Wcomment` (`/*` inside a comment). Harmless; the project does not build with `-Werror` by default.

### Changelog v3.22 → v3.23 (summary)

- **§12 decrypted-NCA parsing implemented (first half of the §25 Phase 1 loader checkbox; NSO loader + process bootstrap remain).** `core/hle/loader/` gains `nca_parse`, `exefs` (PFS0), `romfs`, and `npdm` per §2, plus **`byte_source.{h,c}`** (new in §2): a synchronous read-callback + bounded-slice abstraction every parser consumes, because on web the image is a browser `File` read piecewise via `blob.slice()` (§15), never a core-owned buffer. Per §1.6: no cipher, no key material, no key derivation; the parser never addresses the header's key area (`0x300`), RightsId, KeyGeneration, or signatures, and the FsHeader encryption-type byte is carried as a raw diagnostic value only. `RESULT_ENCRYPTED_INPUT` added to `result.h`; detection is structural in two stages (header magic; per-section `PFS0` / RomFS-header probe via `nca_probe_section()`) and the message names `docs/DUMP.md`. No hash or signature verification (rationale in §12 loader note); bounds enforced everywhere for memory safety (§19). Patch/sparse/compressed section layouts parse at header level and report `NOT_IMPLEMENTED` on access. Tests: `tests/{byte_source,exefs,romfs,npdm,nca_parse}_test.c` over synthesized images from `tests/loader_fixtures.c` (layout restated independently of the parsers), plus `tests/loader_smoke.c` composing NCA → ExeFS → npdm and NCA → RomFS → file. Verified: MSVC 19.51 Debug, 9/9 ctest, zero diagnostics at `/W4 /WX`; mutation-checked (RomFS hash rotation, NCA magic check) — tests fail on either.
- **§2:** `docs/DUMPING.md` corrected to `docs/DUMP.md`. **`docs/DUMP.md` rewritten** to match §1.6: keys and NSP/XCI go to hactool on the user's PC (new decrypt-to-NCA step), Voland receives decrypted NCA only, no firmware step; the two loader error messages are documented in troubleshooting. README's keys wording brought in line.

### Changelog v3.21 → v3.22 (summary)

- **§5 softmmu implemented; §25 Phase 0 closed, Phase 1 opened.** `core/common/vmm.{h,c}` replaces the Phase 0 opaque placeholder with the full two-level page-table design as specified: 39-bit VA, 4KB pages, 8192-entry L1 in the layout's fixed region, 16384-entry L2s carved on demand from a vmm-owned 32MB arena (256 tables, freelist-recycled), PTE = host offset | RWX. Checked `Error` API (map/unmap/reprotect/query, read/write 8–64, block copies, `guest_to_host`) and `static inline` walk/read/write helpers over the raw L1 pointer (`vmm_page_table_l1()`) share one implementation. All mutations are validate-then-commit. `emulator_create` now creates the vmm after the layout and passes it to the CPU backend instead of `NULL`. Tests: `tests/vmm_test.c` (lifecycle, validation, physical-backing round trips, mirrors, fault kinds, reprotect, unmap/holes, cross-page all-or-nothing, scattered block copies, `guest_to_host` contiguity, run merging across L2 boundaries, L2 exhaustion + recycling, inline≡checked, borrow scopes); `smoke_phase0` gains a vmm round trip. Verified: MSVC 19.51 Debug and GCC 16.2.1 Debug + Release, 3/3 ctest, zero warnings under the project's strict flag set.
- **§5 deviations, stated:** (1) *borrow tracking* — the v3.17 wording "handler exit asserts no borrows remain" was unimplementable (borrows have no release call, so nothing can remain); the contract is now explicit `vmm_borrow_scope_begin/end` bracketing each handler, with scope end *releasing* all borrows, `guest_to_host` outside a scope asserting, and mutations overlapping a live borrow asserting — same protection, one sentence corrected. (2) `Result` gains `RESULT_MEMORY_FAULT` (translation fault; detail in `vmm_last_fault()`) and `RESULT_NOT_CONTIGUOUS` (`guest_to_host` over scattered physical pages — callers fall back to block copies); HLE needs both to be distinguishable from `RESULT_INVALID_ARGUMENT` to pick the right Horizon result. (3) `VMM_PERM_NONE` mappings are legal and distinct from unmapped, giving `QueryMemory` its reserved/guard-page state for free from the PTE format.
- **Noted, not fixed (separate issue):** under Emscripten, `layout.c` carves guest RAM from the arena *before* the small regions, so the L1 table lands above 4GB — §4 wants page tables in the low 4GB for engine fast paths. Order of carving should flip on the web path.

### Changelog v3.20 → v3.21 (summary)

- **§24 Emscripten flag list modernized; web build now warning-free on emcc 6.0.9.** The deferred item from v3.20 is closed: `-sMEMORY64=1` → `-m64`, `-sUSE_PTHREADS=1` → `-pthread`, `-sWASM_BIGINT=1` dropped (default, and mandatory under wasm64), `-sMAXIMUM_MEMORY` dropped (meaningless with growth disabled — `INITIAL_MEMORY` is the maximum). §24 gains a table of deliberately-absent flags so none are reintroduced. Behavior-preserving: verified by a full `web` preset build (0 warnings, was 4) and by inspecting the emitted glue, which still creates the memory with `address:"i64"` and `shared:true`. `-sSHARED_MEMORY=1` is retained for explicitness although `-pthread` implies it. No change to memory sizing, exports, or the §4/§16 invariants. Minimum Emscripten raised from 3.1.60 to 6.0.9 in `global.json`/CONTRIBUTING/README, and `CMakeLists.txt` now refuses older SDKs at configure time (`EMSCRIPTEN_VERSION` check).

### Changelog v3.19 → v3.20 (summary)

- **§25 MSVC build break fixed, verified against a real toolchain:** `core/common/log.h` no longer applies `__attribute__((format(printf, 2, 3)))` unconditionally; it goes through a new `SWITCH_PRINTF_FORMAT(format_index, first_arg_index)` macro guarded on `__GNUC__`/`__clang__` and empty elsewhere. `native-noop` now configures, builds all 12 translation units, and passes `ctest` (2/2) under MSVC 19.51 / VS Build Tools 2026; GCC 16.2.1 and Emscripten 6.0.9 re-verified with no regression, and a deliberate mismatched-format probe confirms `-Wformat` checking still fires under GCC through the macro. The §25 "Known issue" paragraph is replaced by a standing compiler-portability rule for `core/`. Not changed in this revision: the §24 Emscripten flag list still uses `-sUSE_PTHREADS`, `-sMEMORY64`, and `-sWASM_BIGINT` spellings that emcc 6.0.9 reports as deprecated (modern equivalents `-pthread`, `-m64`, and dropping `WASM_BIGINT`), plus a `MAXIMUM_MEMORY`-without-growth notice; these are warnings only and are deferred to a separate §24 revision.

### Changelog v3.18 → v3.19 (summary)

- **§16 bug fix, verified against shipping Chromium:** the Required HTTP headers COOP value corrected from `same-origin-allow-popups` back to strict `same-origin`. Tested directly (not assumed): `same-origin-allow-popups` + `require-corp` never yields `crossOriginIsolated`, regardless of COEP; only strict `same-origin` does. The `-allow-popups` variant was chosen in an earlier revision on the theory that it bought both cross-origin isolation and OAuth-popup opener retention — it does neither jointly, and this document's own §15/§16 OAuth callback design (`BroadcastChannel` + PKCE state nonce, not `window.opener`) never actually needed the opener-retention property in the first place. `platform/web/vite.config.ts`, `platform/web/sw.ts`, and `platform/web/src/main.ts` corrected to match. `npm run e2e` (Playwright, headless Chromium) now asserts `crossOriginIsolated === true` directly against a real build so this class of regression fails CI instead of silently shipping.

### Changelog v3.17 → v3.18 (summary)

- **§7: per-core workers repriced as an architecture fork** — full demolition list of single-thread-by-construction invariants (vmm walks vs unmap as the hardest: quiesce/RCU, not locks); **hybrid named**: execution workers + one kernel worker, HLE stays single-threaded, page-table mutation quiesced at existing block-entry yield points.
- **§11: block-cache single-writer invariant documented** (enforced by synchronous-WASM event-loop construction, not code); funcref-table single-worker sentence connected to its Phase 8 contradiction.
- **§23: trace buffer fixed present-tense** — multi-writer today (CPU C + GPU TS); write index specified as `fetch_add` slot reservation.
- **§12: hid sampling-number protocol mandated from day one** — decorative under green threading, load-bearing under the fork; retrofit is the worst option.

### Changelog v3.16 → v3.17 (summary)

- **§5: `vmm_guest_to_host` borrow semantics** — handler-scoped, never stored (green threading protects only within a handler; storage outlives the guarantee and Phase 8 voids it); debug-build borrow tracking asserts on overlapping map/unmap and at handler exit; GPU ring exempted by design (physical ranges, hardware-DMA semantics).
- **§7: exclusive-monitor starvation guard** — exclusive pairs never split across blocks (JIT structurally cannot preempt the window), interpreter yields at monitor-clear safe points with a cap, scheduler grace window after consecutive STLXR failures.
- **§13: emdawnwebgpu gate sharpened** — the audit class is 32-bit truncation in generated glue (`>>>0`, `|0`, HEAPU32) corrupting >4GB offsets, not Number precision; data-pointer paths named.
- **§14: dynamic rate control** — worklet PI controller on ring-fill error (±1%, setpoint half-capacity) absorbs DAC/virtual-clock drift; underrun-silence demoted to backstop; native drainers bound by the same conformance contract.
- **§20: bundled one-command cert utility** for raw-LAN-IP companion self-hosters.

### Changelog v3.15 → v3.16 (summary)

- **§3 (new): the core/platform boundary principle** — defer mechanism, never policy; guest platform-invisibility as the test; conformance contracts at every deferral boundary; pre-rejected leaks (SIMD semantics, platform timing, OS auto-backup of saves); falsifiability via per-platform differential/golden CI.
- **§5: native fastmem named as the intersection-targeting cost** and gated as an escape hatch (profiling-gated, Phase 8+, bifurcates JIT memory lowering) alongside Tier 2 Vulkan and per-core workers.

### Changelog v3.14 → v3.15 (summary)

- **§13: Tier 1 unified across web too** — one C renderer against standard `webgpu.h`, compiled natively (Dawn/wgpu-native) and to WASM via **emdawnwebgpu** (Emscripten's `-sUSE_WEBGPU` rejected as unmaintained), shipped as a second module in the GPU Worker importing the shared memory. Eliminates the TS/C dual-renderer drift v3.13 implicitly created. Old "no webgpu.h on web" rule narrowed to its true content: no WebGPU bindings in the CPU Worker's core module. Two Phase 3 spike gates: emdawnwebgpu × memory64 × shared-memory import (hard gate, TS drainer as clean fallback), and measured per-call marshalling with render-bundle/batching mitigations designed in.

### Changelog v3.13 → v3.14 (summary)

- **§17 (new): UI strategy — share logic, not pixels.** The 4-codebases/10-targets arithmetic vs cross-platform toolkits (RN, Flutter, bespoke) stated as the canonical redirect; duplication attacked via schema-driven settings, consent-flow state machines with per-UI conformance tests, and core-owned models. Compose Multiplatform recorded as the sole defensible Phase 8 consolidation option (retires Qt for a bundled JVM).

### Changelog v3.12 → v3.13 (summary)

- **§13: renderer matrix collapsed to two tiers** — Tier 1 `GPU_BACKEND_WEBGPU_NATIVE` (Dawn/wgpu-native) on every native platform, reusing the web build's command-stream logic and its compute-shader fallbacks for WebGPU's Maxwell gaps; Tier 2 hand-written Vulkan as a measured performance backend (Win/Linux/Android; MoltenVK only if profiling demands). Hand-written Metal and D3D12 deleted; decompiler outputs reduced to WGSL (primary) + SPIR-V (Tier 2); msl/hlsl backends removed from the tree.
- **§17: Qt affirmed over WinUI 3 + GTK** — UI codebase count is a security variable (consent-flow reimplementation); all UIs render consent screens from normative `docs/CONSENT_FLOWS.md`.
- **§17 (new): voland-cli** — Qt-free CLI as the first desktop artifact, mandated by the Phase 3 headless golden-image/differential test harness; `run`/`verify-dump`/`ptc-precompile`/`cache`/`save-export`; Phase 8 Qt GUI is a frontend over the CI-hardened core; launcher-frontend integration point.

### Changelog v3.11 → v3.12 (summary)

- **§16 (new): kiosk build** — build-time flagged, self-host-only artifact for creators embedding previews of their own homebrew: pinned auto-boot title, consent surfaces compiled out (which is what makes operator-scoped embedding safe), static `kiosk.json` configuration, saves per kiosk origin. **NRO-only loader** — the structural line keeping a hosted-title player homebrew-only rather than a piracy-portal frontend. No postMessage in this build either: the no-window-messaging rule is unconditional; the use case is declarative. **Embedder COI burden documented** (top-level COOP+COEP + `allow="cross-origin-isolated"` delegation; standalone-page flow recommended over iframing); IntersectionObserver self-pause closes the pause-API objection; link parameters unrecognized in kiosk.

### Changelog v3.10 → v3.11 (summary)

- **§16: no window messaging API** — no postMessage configuration surface, ever (URL params already serve legitimate senders; the channel's only additions are attacker-shaped). COOP's opener-severance documented as load-bearing; **`frame-ancestors 'none'` added** (closes embedding — both the message channel and consent-prompt clickjacking, which the §19/§20 consent architecture cannot survive). Structural rule: zero window/document `message` listeners; OAuth popup callback via BroadcastChannel + PKCE state nonce.

### Changelog v3.9 → v3.10 (summary)

- **§16 (new): link parameters** — exactly two (`?add-repo=`, `?join=`), prefill-never-perform, references-not-payloads, external-source labeling, never over active gameplay; all consent-bearing surfaces (servers, overrides, CA, bridges, sync) explicitly not URL-addressable.

### Changelog v3.8 → v3.9 (summary)

- **§19 rule 6 / §20: bridge destination approval specified** — default-deny per host; routed set = manifest scope ∩ approved set; approval unit is the (title, game-server, bridge) triple auto-computing the exact endpoint intersection (large bridges never produce large prompts); records live in the existing per-title override sets; manual per-host approval as the advanced path; **domain grouping display-only — group-level approval toggles prohibited** (wildcard consent in a costume).

### Changelog v3.7 → v3.8 (summary)

- **§19/§20: third-party bridges listable** — `bridge` capability added to server directory entries (additive within schemaVersion 2): repo-listed relays that make native-only community servers web-reachable, under the TURN precedent. Mandatory destination scoping (`bridgeFor`, exact hosts, no wildcards, client-enforced — open proxies refused at parse time); automatic composition with in-scope `game-server` entries; dual-operator consent naming both parties; plaintext visibility stated honestly (TLS guest traffic transits as ciphertext, plain-socket protocols are bridge-readable). Voland operates and recommends no relay.

### Changelog v3.6 → v3.7 (summary)

- **§19 (new): server directory entries (manifest schemaVersion 2)** — repos may advertise `signalling`/`turn`/`game-server` infrastructure as **zero-trust directory listings**: no repo-trust laundering, no auto-connect, capabilities verified by handshake where one exists and labeled unverified otherwise, and a hard rule that save-sync backends never populate from repos. First-use disclosures specified per capability; CA bytes hash-verified before the consent prompt renders; static TURN credentials made inexpressible (ephemeral vending via companion API only).
- **§20 hook upgraded:** sfdnsres overrides become **per-title sets** (provenance-tracked, runtime-scoped, one-toggle revert) with an explicit consent flow; CA trust confirmed guest-`ssl:`-only. **Web transport reality stated:** raw TCP/UDP game servers are browser-unreachable; `bsd:` gains a third transport backend (server-terminated WS/WebTransport bridge); entries declare `transports` and web clients filter — native-only entries display as such, never as silent failures. **Fail-closed egress added as the load-bearing rule:** internet-capable `bsd:` backends reachable only for destinations in the active entry's overrides — default-deny, no fall-through to real Nintendo hosts, CA exercise confined to entry-named hosts by construction. **Re-consent on change:** endpoint/override/CA edits in a repo update deactivate the entry and re-prompt with a diff. `nifm` honest-connectivity rule extended to active server entries (§12).
- **§25:** Phase 9 entry.

### Changelog v3.5 → v3.6 (summary)

- **§19 (new): mod repositories (add-a-repo model).** URL + `repository.json` manifest, SHA-256-verified install/update, `sourceRepo`/`targetGameVersions` provenance; `cheats` type and **mandatory `buildId` matching for exefs-patch/cheats entries** (build ID from §12 bootstrap is authoritative; version strings are display-only). Three hard rules: Voland ships zero repos and no CORS proxy (§1.6 — distributing/curating Nintendo-derived mod content); **guest-side content only, host-side plugin code categorically excluded** (no page-context sandbox; would expose OPFS saves + §15 cloud OAuth tokens); repos must be CORS-enabled. §1.5 non-goal + Phase 7 entry added.

### Changelog v3.4 → v3.5 (summary)

- **§20 community-server hook: title-specific UGC category added** — design/creator IDs, dream addresses, level codes: real-code interop impossible by construction (Nintendo-DB keys); Voland-namespace variants blocked by the per-game-protocol non-goal and the no-save-crypto-in-repo line; save sync + LDN + the DNS hook cover the coverable parts. Canonical redirect target for recurring proposals.

- **§20 surface 3 corrected and split:** "internet play falls out for free" replaced with the honest taxonomy — distant *local-wireless* play (RyuLDN pattern, works via existing relay), **LAN mode** (new: pluggable `bsd:` transport — OS sockets natively, WebRTC tunnel + UDP-broadcast fan-out on web), and Nintendo's online stack (stubbed, plus the explicit **hard rule: Voland never connects to Nintendo's real servers**, zero endpoints shipped).
- **§20 (new): community-server hook** — `sfdnsres` host-override table + user-imported CAs, empty by default; per-game server support remains a non-goal.
- **§12/§18/§25:** controller applet added to the web-native stub tier (a blocking library applet — couch multiplayer can't start player 2 without it); npad style negotiation specified in the hid writer; LAN-mode transport at Phase 9.
- **§1.5 non-goal wording fixed** to match (no NSO-modes overpromise).

### Changelog v3.3 → v3.4 (summary)

- **§1.6 (new): operator-vs-data rule** — user-hosted/third-party services on user-owned data are permitted; anything serving Nintendo-derived data is banned regardless of host. Pre-answers user-hosted bcat mirrors and cache-sharing servers (non-goals updated to match).
- **§15 (new): save backup & sync** — provider-agnostic `SaveSyncBackend` (list/pull/push + monotonic revision, conflict = keep both); Google Drive (`drive.file`/appdata) and OneDrive (`approot`) as the zero-infrastructure primary path; PKCE client-ID realities documented (self-hosters register their own); optional E2E passphrase encryption; pushes hook the save-sync worker's write-quiesce point. olsc IPC stays stubbed forever — the feature lives here.
- **§20: signalling-server contradiction resolved** — signalling is a function of the new **user-hosted companion server** (`companion/`: Node.js + SQLite; signalling/room codes, companion sync backend, TURN pairing, reserved presence channel; no Voland instance, no default URL, no telemetry). Web-platform template requirements mandated: CORP/CORS under COEP, TLS-or-localhost, Private Network Access preflight. Protocol versioned in `docs/COMPANION_API.md`.
- **§2/§25:** `companion/` and `platform/web/src/sync/` in the tree; sync framework + first providers at Phase 7 (ahead of the Phase 9 companion server, on purpose); companion server v1 at Phase 9.
- **§20 reframed to three multiplayer surfaces:** same-console (hid multi-npad, Phase 4), local wireless LDN (WebRTC), internet play (LDN-over-WebRTC + remote room code — not a new subsystem). §12 hid writer gains the explicit N-independent-npad obligation. §28 non-goal added: NPLN/Pia/NSO online-stack emulation.

### Changelog v3.2 → v3.3 (summary)

- **§13 (new): NVDEC/VIC video decode** — syncpoint-signalling stub mandated at Phase 4 (cutscene titles deadlock otherwise); real decode via WebCodecs `VideoDecoder` in the GPU Worker, riding the existing command + completion rings; platform-independent C bitstream reconstruction (`nvdec_bitstream.{h,c}`); block-linear write-back; VIC HLE; native backends per the drainer pattern; explicit no-FFmpeg-WASM fallback policy.
- **§12 (new): stub upgrade map** — three tiers: web-native implementations (swkbd overlay, offline web applet in a sandboxed iframe, set:sys locale, caps/grc capture, psm battery), correctness-bearing (apm, nifm, mii, account), and deliberately-stubbed-with-reasons (prepo, bcat, olsc/npns).
- **§12 revision:** Mii database changed from "stub empty" (v3.2) to a synthesized procedural default DB — empty databases break Mii-consuming titles.
- **§25:** Phase 4 gains the NVDEC stub; Phase 6 gains real video decode + the first stub-upgrade tier.

### Changelog v3.1 → v3.2 (summary)

- **§12 bug fix:** SVC dispatch corrected to the Horizon ABI — syscall ID is the SVC **immediate** (`swi`), not X8; per-SVC register ABI (args W0–W7/X0–X7, Result in W0) stated; handlers use the §8 register-file struct.
- **§12 (new): the call surface specified** — per-thread 0x200-byte TLS with the IPC command buffer in its first 0x100 bytes and `tpidrro_el0` set on context switch; HIPC parsing (handle + buffer descriptors, all buffer access via `vmm_guest_to_host`); CMIF (SFCI/SFCO, command IDs) with **domains** designed in from day one; C service-object pattern (interface struct + sorted command table); per-process handle table with generation counters and pseudo-handles.
- **§12 (new): process bootstrap** — NSO (LZ4) + NRO loaders added to the tree (LZ4 becomes core's single vendored dependency); npdm-driven address-space setup; GetInfo region queries answered from vmm's layout; main-thread entry ABI (X0=0, X1=main thread handle).
- **§12/§13/§25: vi: + buffer queue (nvnflinger) added** — the present path games actually use; omitted entirely from v2–v3.1, without which Phase 3/4 could not display a frame. nvdrv row expanded to its real ioctl surface.
- **§4/§6/§13 (new): GPU completion ring** — the missing GPU→CPU direction; syncpoint/fence completions and the vsync event flow through it into kernel wait objects.
- **§12/§18/§25: hid: respecified as a shared-memory service** — the deliverable is the HID shared-memory writer (input region → guest-visible npad rings), not per-request reads.
- **§12 (new): SVC table gains condition variables (0x1C/0x1D), events, shared/transfer memory;** Result encoding macro documented.
- **§12 (new): firmware-free policy** (synthesized fonts/tzdb, stubbed Mii DB) and **unimplemented-surface policy** (never silent success; explicit `_stub` allowlist; unknown-command trace events feed the compatibility DB).

### Changelog v3.0 → v3.1 (summary)

- **§2/§6/§11:** compiler moved from SharedWorker to a dedicated worker — `WebAssembly.Module` structured-clone is restricted to the agent cluster, and SharedWorkers are a separate cluster; cross-tab sharing exists only at the byte level (OPFS). Save-sync SharedWorker annotated async-OPFS-only (`createSyncAccessHandle` is dedicated-worker-only).
- **§10/§11:** region modules import the core module's shared `funcref` table (second permitted non-function import); dispatcher `call_indirect` is in-wasm with zero JS on the hot path; block cache stores table indices; synchronous `new WebAssembly.Instance` noted.
- **§8:** `CPU_Register_File` struct + `get_register_file` — HLE reads registers directly instead of paying an indirect call per register per SVC.
- **§5:** vmm gains `static inline` walk helpers for the interpreter (checked `Error` API stays for HLE); 1-entry interpreter TLB noted.
- **§14/§16:** audio corrected to the Switch-native 48kHz end to end; native backends unified as ring drainers, `submit_frames` deleted.
- **§4/§28:** memory64 status updated to cross-browser (Wasm 3.0); ~16GB per-memory cap recorded as a hard Switch 2 constraint; multi-memory documented as the gated escape hatch.
- **§13/§28:** WebGPU-in-worker verified on Chromium, Firefox, and Safari 26 (transferred OffscreenCanvas + device + render pass in a DedicatedWorker); kept as a per-engine CI regression guard. C `GPU_BACKEND_WEBGPU` explicitly declared nonexistent — the web GPU backend is the TS ring-drainer.
- **§15:** FSA pickers documented as a permanent Chromium-only standards split; per-session `<input type=file>` fallback specified as a requirement for Firefox/Safari, which can now otherwise run Voland.
- **§16:** stale browser guidance in the WebGPU fatal-error string replaced with post-Baseline reality.

### Changelog v2 → v3 (summary)

- **§4 (new):** guest RAM moved inside a single shared, memory64, fixed-size `WebAssembly.Memory`; standalone SABs eliminated; memory64 reclassified as a Switch 1 requirement.
- **§5 (new):** softmmu with two-level page tables promoted to Phase 1; all guest addresses virtual; HLE accesses memory via vmm, never the CPU backend.
- **§7 (new) + §8:** bounded `run(state, budget) → exit_reason`; green-threaded guest scheduler; per-thread `CPU_State`; exclusive monitors via context-switch clearing; virtual time. `run_until`, `halt`, register index 31 semantics fixed.
- **§10–11:** region-granularity modules with funcref-table chaining; no function imports (v2's §4/§7b contradiction resolved); exit-code ABI instead of traps; caches keyed by code hash, not GVA; OPFS stores bytes — per-session compile cost stated plainly.
- **§13:** uber-shader strategy deleted as infeasible for Maxwell; async compile with stall/skip + persistent pipeline cache; PTX→SASS terminology fixed; frame interpolation removed (no Maxwell motion vectors exist); GPU command ring specified; decompilation placed in the GPU Worker.
- **§14:** Audio Worker deleted; worklet reads the ring directly; ring specified in frames; underrun policy defined.
- **§6, §18:** frame handoff double-buffered and pipelined (`waitAsync` on the GPU side); input moved from per-rAF postMessage to a seqlock region; postMessage restricted to lifecycle.
- **§16:** boot sequence rebuilt around the single memory + layout handshake; SW COOP/COEP first-visit reload specified; hidden-tab auto-pause policy written down.
- **§17:** Xbox demoted to exploratory. dynarmic dropped everywhere; core is now C-only with no exceptions.
- **§23:** MV3 main-world injection requirement documented for the trace extension.

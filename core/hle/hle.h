/**
 * HLE dispatcher. See docs/DESIGN.md section 12 for the priority list and
 * the dispatch table this file's switch mirrors.
 *
 * The dispatcher:
 *   - owns an HLE_Context: the active CPU backend vtable plus the shared
 *     state every SVC handler needs (the softmmu, the loaded process, the
 *     guest physical page allocator) - the same "environment bundle" shape
 *     as Thread_Env (thread.h), so handlers stay plain functions over data
 *     they don't own.
 *   - intercepts every SVC via the CPU backend's svc handler
 *   - for an SVC with a real handler (svc_memory.h and friends as they
 *     land), dispatches to it; for everything else, logs the syscall id and
 *     writes HLE_RESULT_NOT_IMPLEMENTED back into X0 (§12 unimplemented-
 *     surface policy)
 *
 * `vmm`/`process`/`pages` are pointers into the owning Emulator's fields
 * (see emulator.c), stored at hle_context_init() time before the process is
 * necessarily loaded - same pattern as `out->cpu_backend->create(out->vmm,
 * &out->hle)` already relies on elsewhere in emulator_create(). A handler
 * that touches `process` is only ever reached once emulator_load_program()
 * has populated it; nothing here re-checks that at dispatch time, matching
 * how the rest of HLE trusts the caller's lifecycle contract.
 */
#ifndef SWITCH_HLE_HLE_H
#define SWITCH_HLE_HLE_H

#include "common/vmm.h"
#include "cpu/cpu.h"
#include "hle/kernel/ipc.h"
#include "hle/kernel/page_allocator.h"
#include "hle/kernel/process.h"
#include "hle/services/sm/sm.h"

typedef struct Scheduler Scheduler;
typedef struct Event_Pool Event_Pool;
typedef struct Shared_Memory_Pool Shared_Memory_Pool;
typedef struct Transfer_Memory_Pool Transfer_Memory_Pool;
typedef struct Kernel_Event Kernel_Event;

/* Where svcOutputDebugString text goes (the platform's console/log). */
typedef void (*HLE_Debug_Output_Fn)(void *userdata, const char *text, size_t length);

/* A picture a title saves to the album (caps:su SaveScreenShot*): `height`
 * rows of `width` RGBA8 texels, no padding, valid during the call only.
 * `rgba` NULL: the title asks for the picture on screen
 * (ISelfController SaveCurrentScreenshot). */
typedef void (*HLE_Album_Photo_Fn)(void *userdata, const uint8_t *rgba, uint32_t width, uint32_t height);

/* Switch OS result codes (subset relevant to Phase 0). Horizon Result
 * encoding: (description << 9) | module. Module 1 is the kernel - these
 * constants are genuine kernel results, e.g. 0xE401 = (114 << 9) | 1.
 * Service-specific results use their own module (§12). */
#define HLE_RESULT_SUCCESS 0x00000000u
/* Corrected with the IPC SVCs: 0xF601 is (123 << 9) | 1 =
 * KernelError_ConnectionClosed in libnx's result.h, not NotImplemented
 * (33 -> 0x4201). Harmless while nothing decoded it; the moment
 * SendSyncRequest exists, a title seeing "connection closed" for an
 * unknown SVC takes the session-teardown path instead of reporting an
 * unimplemented call. Same treatment HLE_RESULT_OUT_OF_MEMORY got in
 * v3.27. tests/thread_test.c compares against the macro, not the
 * literal, so it follows. */
#define HLE_RESULT_NOT_IMPLEMENTED 0x4201u /* KernelError_NotImplemented=33 */
#define HLE_RESULT_INVALID_HANDLE 0xE401u
#define HLE_RESULT_INVALID_POINTER 0xCC01u /* KernelError_InvalidAddress=102 */
/* Was 0x1A01 (module=13, not a real kernel description) until the memory
 * SVCs (svc_memory.h) became the first code to actually write this into
 * a guest register - verified against libnx's result.h
 * (KernelError_OutOfMemory=104) and corrected here rather than shipped
 * wrong the first time it became observable. */
#define HLE_RESULT_OUT_OF_MEMORY 0xD001u /* KernelError_OutOfMemory=104 */
/* Corrected with the IPC SVCs: both were module 2 (fs), not kernel results.
 * Neither has been returned to a guest yet; ConnectToNamedPort is the
 * first user of NOT_FOUND. */
#define HLE_RESULT_NOT_FOUND 0xF201u      /* KernelError_NotFound=121 */
#define HLE_RESULT_ALREADY_EXISTS 0xF401u /* KernelError_AlreadyExists=122 */
/* Added for the memory SVCs (svc_memory.h); same libnx result.h source. */
#define HLE_RESULT_INVALID_SIZE 0xCA01u          /* KernelError_InvalidSize=101 */
#define HLE_RESULT_INVALID_MEMORY_STATE 0xD401u  /* KernelError_InvalidMemoryState=106, aka InvalidCurrentMemory */
#define HLE_RESULT_INVALID_MEMORY_RANGE 0xDC01u  /* KernelError_InvalidMemoryRange=110 */
#define HLE_BAD_RANGE_LOG_LIMIT 32u /* InvalidMemoryRange warnings per process (hle.c) */
#define HLE_RESULT_INVALID_NEW_MEMORY_PERMISSION 0xD801u /* KernelError_InvalidNewMemoryPermission=108 */
/* For the IPC SVCs (svc_ipc.h); same libnx result.h source. */
#define HLE_RESULT_OUT_OF_SESSIONS 0x0E01u     /* KernelError_OutOfSessions=7 */
#define HLE_RESULT_OUT_OF_HANDLES 0xD201u      /* KernelError_OutOfHandles=105 */
#define HLE_RESULT_OUT_OF_RANGE 0xEE01u        /* KernelError_OutOfRange=119 */
#define HLE_RESULT_CONNECTION_CLOSED 0xF601u   /* KernelError_ConnectionClosed=123 */
#define HLE_RESULT_INVALID_STATE 0xFA01u       /* KernelError_InvalidState=125 */
/* A user pointer the kernel could not read (svc::ResultInvalidPointer;
 * libnx calls it KernelError_InvalidUserBuffer). Distinct from
 * HLE_RESULT_INVALID_POINTER above, which is really InvalidAddress=102. */
#define HLE_RESULT_INVALID_USER_POINTER 0xE601u /* 115 */
#define HLE_RESULT_MESSAGE_TOO_LARGE 0x20801u   /* KernelError_IpcCmdbufTooSmall=260 */
/* Threading and sync (svc_thread.h); same libnx result.h source. */
#define HLE_RESULT_RESOURCE_EXHAUSTED 0xCE01u  /* KernelError_ResourceExhausted=103 */
#define HLE_RESULT_INVALID_PRIORITY 0xE001u    /* KernelError_InvalidPriority=112 */
#define HLE_RESULT_INVALID_CORE_ID 0xE201u     /* KernelError_InvalidCoreId=113 */
#define HLE_RESULT_INVALID_COMBINATION 0xE801u /* KernelError_InvalidCombination=116 */
#define HLE_RESULT_TIMED_OUT 0xEA01u           /* KernelError_TimedOut=117 */
#define HLE_RESULT_CANCELLED 0xEC01u           /* KernelError_Cancelled=118 */
#define HLE_RESULT_INVALID_ENUM_VALUE 0xF001u  /* KernelError_InvalidEnumValue=120 */

#define HLE_MAKE_RESULT(module, description) \
  ((uint32_t)(((description) << 9) | ((module) & 0x1FF)))

#define HLE_SVC_COUNT 0x80u /* SVC numbers are 7-bit on Horizon */

/* The console's two operation modes: what am/apm/vi report and the
 * display size titles render for (they pick render targets from it). */
#define HLE_HANDHELD_WIDTH 1280u
#define HLE_HANDHELD_HEIGHT 720u
#define HLE_DOCKED_WIDTH 1920u
#define HLE_DOCKED_HEIGHT 1080u

struct HLE_Context
{
  const CPU_Backend *cpu_backend;
  VMM_Context *vmm;      /* softmmu (§5); the only guest-memory gateway memory SVCs use */
  Process *process;      /* the loaded process (§12); valid once emulator_load_program() has run */
  Page_Allocator *pages; /* guest physical pages (§4), shared with the bootstrap */
  /* Owned by Emulator, like the three above. The handle table itself
   * lives in Process (process->handles). */
  IPC_Session_Pool *sessions;
  SM_Registry *sm;
  Scheduler *scheduler;            /* guest threads (§7); set by the Emulator */
  Event_Pool *events;              /* kernel events (event.h); set by the Emulator */
  Shared_Memory_Pool *shared_memory; /* shared_memory.h; set by the Emulator */
  Transfer_Memory_Pool *transfer_memory; /* transfer_memory.h; set by the Emulator */
  HLE_Debug_Output_Fn debug_output; /* optional */
  void *debug_userdata;
  HLE_Album_Photo_Fn album_photo; /* optional */
  void *album_userdata;
  uint64_t svc_call_count;
  uint64_t svc_counts[HLE_SVC_COUNT]; /* per-SVC diagnostics (voland-cli --svc-stats) */
  uint32_t bad_range_logs;          /* InvalidMemoryRange results logged (hle.c) */
  bool docked; /* operation mode: docked (1920x1080, Boost) or handheld (1280x720, Normal); emulator_set_docked, VOLAND_DOCKED=1 */
  uint32_t language;            /* the console's language (set.h SET_LANGUAGE_*): emulator_set_language */
  uint32_t supported_languages; /* the title's control.nacp SupportedLanguageFlag; 0 = not known */
  uint64_t save_size_max, save_journal_max; /* ... UserAccountSaveData(Journal)SizeMax; 0 = not known, or not said */
};

static inline uint32_t hle_display_width(const HLE_Context *context) {
  return context->docked ? HLE_DOCKED_WIDTH : HLE_HANDHELD_WIDTH;
}
static inline uint32_t hle_display_height(const HLE_Context *context) {
  return context->docked ? HLE_DOCKED_HEIGHT : HLE_HANDHELD_HEIGHT;
}

/* Signals `event` and wakes every thread whose WaitSynchronization names
 * it (svc_thread.c). Services call this; so does SignalEvent. */
void hle_signal_event(HLE_Context *context, Kernel_Event *event);

/* Creates an event and adds its readable handle (and, if `writable` is
 * not NULL, a writable one) to the process's handle table. Returns a
 * kernel result; nothing leaks on failure. */
uint32_t hle_create_event(HLE_Context *context, uint32_t *readable, uint32_t *writable, Kernel_Event **out);

void hle_context_init(HLE_Context *context, const CPU_Backend *backend,
                      VMM_Context *vmm, Process *process, Page_Allocator *pages,
                      IPC_Session_Pool *sessions, SM_Registry *sm);

/* CPU_SVC_Handler-compatible entry point. `swi` is the SVC instruction's
 * immediate - the actual Horizon syscall id. It is NOT in X8; that is the
 * Linux ARM64 convention and does not apply here (§12). */
void hle_on_svc(CPU_State *cpu_state, uint32_t swi, void *userdata);

/* CPU_Undefined_Handler-compatible entry point. */
void hle_on_undefined(CPU_State *cpu_state, uint32_t instruction, void *userdata);

#endif /* SWITCH_HLE_HLE_H */

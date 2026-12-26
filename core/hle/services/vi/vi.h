/**
 * vi - the display service and its BufferQueue (§13 "the present path is
 * vi:, not raw framebuffers"). Registered as "vi:u" (applications; libnx
 * falls back to it from vi:m / vi:s).
 *
 *   vi:u 0 GetDisplayService -> IApplicationDisplayService:
 *     100 GetRelayService / 103 GetIndirectDisplayTransactionService
 *         -> IHOSBinderDriver; 101 ISystemDisplayService; 102
 *         IManagerDisplayService; 1000 ListDisplays; 1010 OpenDisplay;
 *         1011 OpenDefaultDisplay; 1020 CloseDisplay; 1101
 *         SetDisplayEnabled; 1102 GetDisplayResolution; 2020 OpenLayer;
 *         2021 CloseLayer; 2030/2031 Create/DestroyStrayLayer; 2101
 *         SetLayerScalingMode; 5202 GetDisplayVsyncEvent.
 *   Off-screen layers (the movie maker's) share the binder and are never
 *     shown.
 *   IHOSBinderDriver: 0/3 TransactParcel(Auto), 1 AdjustRefcount,
 *     2 GetNativeHandle (the buffer-release event).
 *
 * The binder speaks Android's IGraphicBufferProducer over parcels (libnx
 * display/buffer_producer.c documents the wire form): CONNECT,
 * SET_PREALLOCATED_BUFFER (the GBFR-flattened NvGraphicBuffer: nvmap id,
 * offset, pitch, format, block-linear layout), DEQUEUE_BUFFER (always with
 * an empty NvMultiFence - work completes at submit, §13 Phase 3 scope),
 * REQUEST_BUFFER, QUEUE_BUFFER, CANCEL_BUFFER, QUERY, DISCONNECT.
 *
 * Presentation: vsync ticks at 60Hz of virtual time (vi_update). Each
 * vsync, every layer's oldest queued buffer is composited - read from
 * guest memory through vmm (nvmap id -> VA), deswizzled from block-linear
 * (gpu/block_linear.h) or copied from pitch-linear, converted to RGBA8 -
 * into the §6 framebuffer slots and published; the buffer it replaces on
 * screen is released and the layer's release event signalled. The release
 * event's signalled state always equals "a buffer is free", so libnx's
 * eventWait + async-dequeue loop never spins. A synchronous dequeue with
 * nothing free reclaims the oldest queued buffer (that frame is dropped)
 * instead of blocking - HLE never blocks (§7).
 */
#ifndef SWITCH_HLE_SERVICES_VI_VI_H
#define SWITCH_HLE_SERVICES_VI_VI_H

#include <stdbool.h>
#include <stdint.h>

#include "hle/kernel/event.h"
#include "hle/kernel/ipc.h"
#include "hle/services/nvdrv/nvdrv.h"
#include "hle/services/sm/sm.h"

#define VI_MAX_LAYERS 4u
#define VI_MAX_SLOTS 16u
#define VI_FRAME_ENDS 2u /* frames whose pitch-linear answer counts are kept (wait_for_last_frame) */
#define VI_DEFAULT_DISPLAY_ID 1u
#define VI_TICKS_PER_VSYNC 320000u /* 19.2MHz / 60Hz */
#define VI_MAX_SWAP_INTERVAL 8u    /* vsyncs; a larger request is not a frame rate (7.5 fps) */
#define VI_GBFR_MAX_BYTES 0x200u
#define VI_PARCEL_MAX_BYTES 0x1000u
#define VI_SCRATCH_BYTES ((uint64_t)9 * 1024 * 1024) /* a 1920x1080 RGBA8 block-linear surface */

typedef enum Vi_Slot_State {
  VI_SLOT_FREE = 0,
  VI_SLOT_DEQUEUED,
  VI_SLOT_QUEUED,
  VI_SLOT_PRESENTED,
} Vi_Slot_State;

typedef struct Vi_Slot {
  Vi_Slot_State state;
  bool preallocated;
  uint64_t queue_order;
  /* From the NvGraphicBuffer. */
  uint32_t nvmap_id;
  uint32_t offset;
  uint32_t width;
  uint32_t height;
  uint32_t pitch;      /* bytes */
  uint32_t format;     /* PIXEL_FORMAT_* */
  uint32_t layout;     /* NvLayout: 1 pitch, 3 block-linear */
  uint32_t block_height_log2;
  uint64_t size;
  uint8_t gbfr[VI_GBFR_MAX_BYTES]; /* REQUEST_BUFFER echoes it */
  uint32_t gbfr_size;
  /* From the last QueueBuffer: the source rectangle shown (empty = the
   * whole buffer) and the NATIVE_WINDOW_TRANSFORM_* flips. */
  int32_t crop_left, crop_top, crop_right, crop_bottom;
  uint32_t transform;
  uint32_t swap_interval; /* vsyncs it stays on screen at least (1 = 60 fps, 2 = 30) */
  bool skipped;        /* frame skip: queued without being rasterised (not shown) */
} Vi_Slot;

typedef struct Vi_Layer {
  bool used;
  /* An off-screen layer (the movie maker's, grc.h) has its own size and no
   * display: what is queued on it is given back at the next vsync. */
  bool offscreen;
  uint32_t width, height; /* off-screen only */
  uint64_t id;
  bool connected;
  uint64_t queue_counter;
  Kernel_Event *release_event;
  /* SET_BUFFER_COUNT: only slots below it are dequeued (0 = no limit).
   * NVN preallocates more buffers than it activates and maps a dequeued
   * slot back to one of its active textures. */
  uint32_t buffer_count;
  uint32_t vsyncs_held; /* how many more vsyncs the buffer on screen stays (its swap interval) */
  Vi_Slot slots[VI_MAX_SLOTS];
} Vi_Layer;

typedef struct Vi_State {
  Service_Interface root;
  Service_Interface root_system;  /* vi:s - same display service */
  Service_Interface root_manager; /* vi:m */
  Service_Interface application_display;
  Service_Interface relay;
  Service_Interface system_display;
  Service_Interface manager_display;
  Vi_Layer layers[VI_MAX_LAYERS];
  Kernel_Event *vsync_event;
  Nvdrv_State *nvdrv;
  uint32_t last_frame_calls; /* GPU thread calls queued by the last QueueBuffer (wait_for_last_frame) */
  uint32_t frame_ends;       /* frame ends queued to the GPU thread */
  uint32_t linear_at_end[VI_FRAME_ENDS]; /* raster3d_end_frame's count at each, by frame_ends (atomic) */
  uint8_t *scratch;          /* VI_SCRATCH_BYTES, caller-owned */
  uint64_t next_vsync_ticks;
  uint64_t next_stray_layer_id;
  uint64_t frames_presented;
  uint64_t frames_dropped;
  uint32_t noted_width, noted_height; /* the picture size the event log last named */
  /* Frame skip (a user setting, 0 = off): of every frame_skip + 1 frames
   * the guest presents, only the last is rasterised and shown - the others'
   * draws and clears are skipped (every other GPU command still runs).
   * Rendering is most of the cost on the reference renderer (§13). */
  uint32_t frame_skip;
  bool skipping;            /* the frame being drawn now is skipped (the renderer's skip_draws, in queue order) */
  uint64_t frames_queued;
  uint64_t frames_skipped;
  /* The last rendered frame's buffer: a skipped frame's buffer gets its
   * contents, so a game reading presented buffers back sees that image. */
  uint64_t last_buffer;        /* guest VA, 0 = none */
  uint64_t last_buffer_bytes;
  uint8_t parcel_in[VI_PARCEL_MAX_BYTES];
  uint8_t parcel_out[VI_PARCEL_MAX_BYTES];
} Vi_State;

void vi_init(Vi_State *state, Nvdrv_State *nvdrv, uint8_t *scratch);
Error vi_register(Vi_State *state, SM_Registry *registry);

/* Vsync: composites queued buffers and signals events when a 60Hz period
 * of virtual time has passed. Called every scheduler slice. */
void vi_update(Vi_State *state, HLE_Context *context, uint64_t now_ticks);

/* When the next vsync can wake a waiting thread: the next vsync time once
 * the program has a display (a layer or a vsync event), else UINT64_MAX. */
uint64_t vi_next_wake(const Vi_State *state);

/* Off-screen layers for other services: a new one's binder id (0: no layer
 * free), and the IHOSBinderDriver its producer answers on. Closing an id
 * that is not open does nothing. */
int32_t vi_open_offscreen_layer(Vi_State *state, uint64_t id, uint32_t width, uint32_t height);
void vi_close_layer(Vi_State *state, uint64_t id);
const Service_Interface *vi_binder_driver(const Vi_State *state);

#endif /* SWITCH_HLE_SERVICES_VI_VI_H */

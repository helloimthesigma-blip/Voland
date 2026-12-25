/**
 * GPU buffers mirroring guest GPU memory (GPU stream version 6): what
 * compute dispatches run on the GPU read and write (docs/GPU_COMMAND_STREAM.md
 * "Storage buffers").
 *
 * A mirror is a GPU storage buffer standing for [va, va + bytes) of guest
 * GPU virtual memory, in 4 KiB pages. Each page is owned by one side:
 *
 *   - CPU-owned (the default): guest memory is the truth. A sync, at most
 *     once per submission, hashes the page and uploads it when it changed.
 *   - GPU-owned: a dispatch wrote it (gpu_mirror_take). The mirror is the
 *     truth and guest memory is stale, since nothing is copied back. Draws
 *     that pull vertex streams from it bind the mirror instead
 *     (gpu_mirror_resident). If the guest's own copy of the page changes,
 *     the guest rewrote it, and the page is CPU-owned again: a sync finds
 *     out, and before a draw's read gpu_mirror_refresh, for the game may
 *     have freed the memory and never dispatch into it again.
 *
 * One renderer at a time owns the mirrors (its GPU thread).
 */
#ifndef SWITCH_GPU_GPU_MIRROR_H
#define SWITCH_GPU_GPU_MIRROR_H

#include <stdbool.h>
#include <stdint.h>

#include "gpu/gpu_stream.h"

struct Gpu_Memory;

#define GPU_MIRROR_PAGE_BYTES 4096u
#define GPU_MIRROR_WINDOW_BYTES (4u << 20) /* the largest window, wherever it starts */
/* The largest mirror made by merging. Only one holding GPU-written pages
 * merges past a window's size: replaced instead, it would lose them. */
#define GPU_MIRROR_MAX_BYTES (8u << 20)
#define GPU_MIRROR_COUNT 32u

typedef struct Gpu_Mirror_Stats {
  uint64_t created, destroyed;
  uint64_t pages_hashed, pages_uploaded;
  uint64_t pages_taken;    /* pages a dispatch made GPU-owned */
  uint64_t pages_returned; /* GPU-owned pages the guest rewrote */
  uint64_t pages_refreshed; /* pages found changed before a draw read them (gpu_mirror_refresh) */
} Gpu_Mirror_Stats;

/* Forgets every mirror (a new stream, or a reset); `stream` may be NULL. */
void gpu_mirror_reset(Gpu_Stream *stream);

/* The mirror holding [va, va + bytes), created (and the overlapped ones
 * replaced) as needed, synced if it was not synced in `submission`: its
 * buffer id, and in *offset where va lies in it. 0 when it cannot be
 * mirrored (over GPU_MIRROR_WINDOW_BYTES, or no stream). */
uint32_t gpu_mirror_window(Gpu_Stream *stream, const struct Gpu_Memory *mem, uint64_t va, uint32_t bytes,
                           uint32_t submission, uint32_t *offset);

/* A dispatch wrote [va, va + bytes) of a mirror: those pages become
 * GPU-owned (their guest copy is remembered by hash). `writer`: the hash
 * of the compute program that wrote them, 0 for a draw. */
void gpu_mirror_take(const struct Gpu_Memory *mem, uint64_t va, uint32_t bytes, uint32_t writer);

/* Whether any page of [va, va + bytes) is GPU-owned: guest memory holds an
 * old copy. *writer: the program that wrote the first such page (or 0). */
bool gpu_mirror_owned(uint64_t va, uint64_t bytes, uint32_t *writer);

/* Whether every part of [va, va + bytes) is read from the same place: no
 * page of it is GPU-owned, or one mirror holds it and all its pages are. */
bool gpu_mirror_uniform(uint64_t va, uint64_t bytes);

/* Before a draw reads [va, va + bytes) from the mirror that holds it (if
 * one does): the pages the guest wrote since are compared and uploaded, once
 * a submission. A GPU-owned page the guest wrote into within the range is
 * CPU-owned again; what it wrote elsewhere in the page goes up beside the
 * dispatch's bytes. */
void gpu_mirror_refresh(Gpu_Stream *stream, const struct Gpu_Memory *mem, uint64_t va, uint64_t bytes, uint32_t submission);

/* Whether [va, va + bytes) has GPU-owned pages, all inside one mirror:
 * readers must use the mirror (its id, and va's offset in it). */
bool gpu_mirror_resident(uint64_t va, uint64_t bytes, uint32_t *id, uint32_t *offset);

/* The CPU side wrote [va, va + bytes) itself (a compute dispatch run on
 * the CPU): the pages are CPU-owned and upload at the next sync. */
void gpu_mirror_cpu_wrote(uint64_t va, uint64_t bytes);

/* The size in bytes of mirror `id` (0: none). */
uint32_t gpu_mirror_bytes(uint32_t id);

const Gpu_Mirror_Stats *gpu_mirror_stats(void);

#endif /* SWITCH_GPU_GPU_MIRROR_H */

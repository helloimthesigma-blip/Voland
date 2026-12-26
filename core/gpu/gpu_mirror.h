/**
 * GPU buffers mirroring guest GPU memory (GPU stream version 6): what
 * compute dispatches run on the GPU read and write (docs/GPU_COMMAND_STREAM.md
 * "Storage buffers").
 *
 * A mirror is a GPU storage buffer standing for [va, va + bytes) of guest
 * GPU virtual memory, in 4 KiB pages. Each page is owned by one side:
 *
 *   - CPU-owned (the default): guest memory is the truth. Where a window
 *     uses it, at most once per submission, a sync hashes the page and
 *     uploads it when it changed.
 *   - GPU-owned: a dispatch wrote it (gpu_mirror_take). The mirror is the
 *     truth and guest memory is stale, since nothing is copied back. Draws
 *     that pull vertex streams from it bind the mirror instead
 *     (gpu_mirror_resident). Where the guest's own copy of the page
 *     changes, the guest wrote there: that much goes up (blocks of 256
 *     bytes), beside the dispatch's bytes. If most of the page changed it
 *     was put to another use, and is CPU-owned again. A sync finds out, and
 *     before a draw's read gpu_mirror_refresh, for the game may have freed
 *     the memory and never dispatch into it again. What the CPU side wrote
 *     itself is known exactly (gpu_mirror_cpu_wrote): those blocks go up.
 * When a dispatch wrote pages that another mirror holds too, the two become
 * one at the other's next window, or if that is too large, it copies those
 * pages before its next use (GPU_REC_BUFFER_COPY).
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
#define GPU_MIRROR_BLOCK_BYTES 256u /* a GPU-owned page is shared out in these */
#define GPU_MIRROR_CHUNK_BYTES (1u << 20) /* mirrors are made of these, aligned */
#define GPU_MIRROR_WINDOW_BYTES (4u << 20) /* the largest window, wherever it starts */
/* The largest mirror made by merging. Only one holding GPU-written pages
 * merges past a window's size: replaced instead, it would lose them. */
#define GPU_MIRROR_MAX_BYTES (8u << 20)
#define GPU_MIRROR_COUNT 32u

typedef struct Gpu_Mirror_Stats {
  uint64_t created, destroyed;
  uint64_t evicted;    /* destroyed to make room */
  uint64_t pages_lost; /* the GPU-owned pages only they had */
  uint64_t pages_hashed, pages_uploaded;
  uint64_t pages_taken;    /* pages a dispatch made GPU-owned */
  uint64_t pages_returned; /* GPU-owned pages the guest put to another use */
  uint64_t pages_carried;  /* GPU-owned pages copied from mirror to mirror */
  uint64_t pages_refreshed; /* pages found changed before a draw read them (gpu_mirror_refresh) */
} Gpu_Mirror_Stats;

/* Forgets every mirror (a new stream, or a reset); `stream` may be NULL. */
void gpu_mirror_reset(Gpu_Stream *stream);

/* The mirror holding [va, va + bytes), created (and the overlapped ones
 * replaced) as needed, those pages of it synced if they were not in
 * `submission`: its buffer id, and in *offset where va lies in it. 0 when it
 * cannot be mirrored (over GPU_MIRROR_WINDOW_BYTES, or no stream). */
uint32_t gpu_mirror_window(Gpu_Stream *stream, const struct Gpu_Memory *mem, uint64_t va, uint32_t bytes,
                           uint32_t submission, uint32_t *offset);

/* The same sync of what mirror `id` holds of the range. A compute program
 * looks an address up in the mirrors it has bound, and so may read one
 * window from the mirror of another. */
void gpu_mirror_sync(Gpu_Stream *stream, const struct Gpu_Memory *mem, uint32_t id, uint64_t va, uint32_t bytes,
                     uint32_t submission);

/* Counts up whenever a window or sync may have replaced a mirror, or left
 * another behind: what was found before holds only while this stays. */
uint64_t gpu_mirror_changes(void);

/* A dispatch or draw wrote [va, va + bytes): those pages become GPU-owned
 * (their guest copy is remembered by hash), each in the first of the
 * mirrors `bound` that holds it, which is where the program's store went.
 * `writer`: the hash of the compute program that wrote them, 0 for a draw. */
void gpu_mirror_take(const struct Gpu_Memory *mem, const uint32_t *bound, uint32_t bound_count, uint64_t va,
                     uint32_t bytes, uint32_t writer);

/* Whether the GPU wrote any of [va, va + bytes) last, as far as was found
 * out: guest memory holds an old copy. *writer: the program that wrote the
 * first such page (or 0). */
bool gpu_mirror_owned(uint64_t va, uint64_t bytes, uint32_t *writer);

/* Whether every part of [va, va + bytes) is read from the same place: the
 * GPU wrote none of it, or one mirror holds it. */
bool gpu_mirror_uniform(uint64_t va, uint64_t bytes);

/* Before a draw reads [va, va + bytes) from the mirror that holds it (if
 * one does): the pages the guest wrote since are compared, and what changed
 * goes up, once a submission. The range is one thing's: if the guest wrote
 * any of it, all its bytes in that page go up. `prefer`: the mirror to use
 * if several hold the range (0: any). */
void gpu_mirror_refresh(Gpu_Stream *stream, const struct Gpu_Memory *mem, uint64_t va, uint64_t bytes, uint32_t prefer,
                        uint32_t submission);

/* Whether the GPU wrote any of [va, va + bytes) last and one mirror holds it
 * all: readers must use the mirror (its id, and va's offset in it). */
bool gpu_mirror_resident(uint64_t va, uint64_t bytes, uint32_t prefer, uint32_t *id, uint32_t *offset);

/* The CPU side wrote [va, va + bytes) itself (a DMA copy, an inline upload,
 * a compute dispatch run on the CPU), or is about to: the pages are
 * CPU-owned and upload at the next sync. Of a GPU-owned page written in part
 * only the blocks touched are, whether or not their bytes changed: the rest
 * is what a dispatch wrote, which guest memory never had. */
void gpu_mirror_cpu_wrote(uint64_t va, uint64_t bytes);

/* The size in bytes of mirror `id` (0: none). */
uint32_t gpu_mirror_bytes(uint32_t id);

const Gpu_Mirror_Stats *gpu_mirror_stats(void);

#endif /* SWITCH_GPU_GPU_MIRROR_H */

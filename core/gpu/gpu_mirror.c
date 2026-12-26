/**
 * GPU buffers mirroring guest GPU memory: see gpu_mirror.h.
 */
#include "gpu/gpu_mirror.h"

#include "common/log.h"
#include "gpu/gpu_channel.h"
#include "gpu/gpu_records.h"

#include <string.h>

#define PAGES (GPU_MIRROR_MAX_BYTES / GPU_MIRROR_PAGE_BYTES)
#define PAGE_MASK ((uint64_t)GPU_MIRROR_PAGE_BYTES - 1u)
/* A new mirror is whole chunks of this size, if that is not too large: small
 * buffers near each other share it. A mirror each, there were more than
 * GPU_MIRROR_COUNT of them when a Pokemon Terastallizes in Pokemon Scarlet,
 * and each one destroyed to make room took its particles with it. Only the
 * pages a window uses are ever compared and uploaded. */
#define CHUNK_MASK ((uint64_t)GPU_MIRROR_CHUNK_BYTES - 1u)
#define WRITE_RUN_BYTES (256u * 1024u) /* largest BUFFER_WRITE record */
/* Change detection backs off like the texture cache's: a page unchanged
 * through COLD_AFTER_SYNCS syncs is cold and is hashed on one sync in
 * COLD_STRIDE (staggered by page), so a guest write to it shows within
 * that many submissions that use it. SSBU fights hashed ~10,000 pages a
 * frame and found none changed. */
#define COLD_AFTER_SYNCS 8u
#define COLD_STRIDE 8u
/* A GPU-owned page is compared in blocks too: what the guest writes beside
 * a dispatch's bytes goes up beside them. A page most of whose blocks
 * changed was put to another use, and is the guest's again: a block written
 * with what guest memory held before looks unwritten. */
#define BLOCK_BYTES GPU_MIRROR_BLOCK_BYTES
#define BLOCKS (GPU_MIRROR_PAGE_BYTES / BLOCK_BYTES)
#define BLOCKS_REUSED (BLOCKS / 2u) /* more changed at once: another use */
#define BLOCKS_ALL ((1u << BLOCKS) - 1u)

_Static_assert(BLOCKS == 16u, "a page's blocks are bits of a uint16_t");

typedef struct Mirror {
  uint32_t id;         /* buffer id; 0 = unused */
  uint64_t va;         /* page-aligned */
  uint32_t pages;
  uint64_t last_used;
  uint32_t synced[PAGES];    /* the submission the page was last synced in (+1; 0 = never) */
  uint8_t waits[PAGES];      /* syncs a cold page waits for its next check */
  uint64_t hash[PAGES];      /* the guest copy as last seen (uploaded, or when taken) */
  uint8_t unchanged[PAGES];  /* syncs in a row that found the page the same (saturates) */
  bool known[PAGES];         /* hash is valid */
  uint32_t checked[PAGES];   /* the submission the page was last compared in (+1; 0 = never) */
  bool gpu_owned[PAGES];
  uint32_t block[PAGES][BLOCKS]; /* what `hash` is of, by block */
  uint16_t guest[PAGES];     /* the blocks of a GPU-owned page the guest wrote since it was taken */
  uint16_t placed[PAGES];    /* those the CPU side wrote itself since (gpu_mirror_cpu_wrote): known, not found by comparing */
  uint16_t unsent[PAGES];    /* of these, the ones to upload yet, changed or not */
  uint32_t writer[PAGES];    /* the program that wrote a GPU-owned page */
  bool behind[PAGES];        /* another mirror has newer bytes of the page: copied, or read again, before the next use */
  uint32_t behind_pages;
} Mirror;

static Mirror g_mirrors[GPU_MIRROR_COUNT];
static uint32_t g_next_id = 1;
static uint64_t g_clock;
static Gpu_Mirror_Stats g_stats;
static uint8_t g_page[GPU_MIRROR_PAGE_BYTES];
static uint8_t g_run[WRITE_RUN_BYTES];

/* The guest's page at `va` into `page` (zeros if it cannot be read), and its hash. */
static uint64_t guest_page_read(const Gpu_Memory *mem, uint64_t va, uint8_t *page) {
  if (!mem->read(mem->user, va, page, GPU_MIRROR_PAGE_BYTES)) memset(page, 0, GPU_MIRROR_PAGE_BYTES);
  return page_hash(page, GPU_MIRROR_PAGE_BYTES);
}

/* That hash alone: without a copy, if it can be had so. */
static uint64_t guest_page_hash(const Gpu_Memory *mem, uint64_t va) {
  Page_Hash h;
  page_hash_begin(&h, GPU_MIRROR_PAGE_BYTES);
  if (mem->hash && mem->hash(mem->user, va, GPU_MIRROR_PAGE_BYTES, &h)) return page_hash_end(&h);
  return guest_page_read(mem, va, g_page);
}

/* The hash of block `b` of `page`. */
static uint32_t block_hash(const uint8_t *page, uint32_t b) {
  const uint64_t h = page_hash(page + b * BLOCK_BYTES, BLOCK_BYTES);
  return (uint32_t)(h ^ (h >> 32));
}

static void hash_blocks(uint32_t *hashes, const uint8_t *page) {
  for (uint32_t b = 0; b < BLOCKS; b++) hashes[b] = block_hash(page, b);
}

static void emit_u32s(Gpu_Stream *s, uint32_t type, const uint32_t *words, uint32_t count) {
  uint8_t *p = gpu_stream_begin(s, type, count * 4u);
  memcpy(p, words, count * 4u);
  gpu_stream_end(s);
}

static void destroy(Gpu_Stream *s, Mirror *m) {
  if (!m->id) return;
  if (s) emit_u32s(s, GPU_REC_BUFFER_DESTROY, &m->id, 1);
  memset(m, 0, sizeof(*m));
  g_stats.destroyed++;
}

void gpu_mirror_reset(Gpu_Stream *stream) {
  for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++) destroy(stream, &g_mirrors[i]);
}

const Gpu_Mirror_Stats *gpu_mirror_stats(void) { return &g_stats; }

uint32_t gpu_mirror_bytes(uint32_t id) {
  for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++)
    if (g_mirrors[i].id == id && id) return g_mirrors[i].pages * GPU_MIRROR_PAGE_BYTES;
  return 0;
}

static uint64_t end_of(const Mirror *m) { return m->va + (uint64_t)m->pages * GPU_MIRROR_PAGE_BYTES; }
static bool holds(const Mirror *m, uint64_t va, uint64_t bytes) { return m->id && va >= m->va && va + bytes <= end_of(m); }
static uint32_t page_of(const Mirror *m, uint64_t va) { return (uint32_t)((va - m->va) / GPU_MIRROR_PAGE_BYTES); }

/* The blocks of page `p` inside [va, va + bytes), a bit each. */
static uint32_t blocks_in(const Mirror *m, uint32_t p, uint64_t va, uint64_t bytes) {
  const uint64_t page = m->va + (uint64_t)p * GPU_MIRROR_PAGE_BYTES;
  uint32_t mask = 0;
  for (uint32_t b = 0; b < BLOCKS; b++) {
    const uint64_t at = page + b * BLOCK_BYTES;
    if (at < va + bytes && at + BLOCK_BYTES > va) mask |= 1u << b;
  }
  return mask;
}

/* Whether the GPU wrote any of [va, va + bytes) inside page `p` last, here
 * or in another mirror. */
static bool gpu_wrote(const Mirror *m, uint32_t p, uint64_t va, uint64_t bytes) {
  if (m->behind[p]) return true;
  const uint32_t theirs = m->guest[p] | m->placed[p];
  return m->gpu_owned[p] && (!theirs || (blocks_in(m, p, va, bytes) & ~theirs));
}

static bool behind_in(const Mirror *m, uint64_t va, uint64_t bytes) {
  if (!m->behind_pages) return false;
  for (uint32_t p = page_of(m, va); p <= page_of(m, va + bytes - 1u); p++)
    if (m->behind[p]) return true;
  return false;
}

/* Mirrors may overlap (gpu_mirror_window). The one to read the range from:
 * `prefer` if it holds it, then one that has the GPU's latest bytes of it,
 * then the oldest. */
static Mirror *find(uint64_t va, uint64_t bytes, uint32_t prefer) {
  Mirror *best = NULL;
  bool best_behind = false;
  for (uint32_t i = 0; bytes && i < GPU_MIRROR_COUNT; i++) {
    Mirror *m = &g_mirrors[i];
    if (!holds(m, va, bytes)) continue;
    if (m->id == prefer) return m;
    const bool behind = behind_in(m, va, bytes);
    if (best && (behind > best_behind || (behind == best_behind && m->id > best->id))) continue;
    best = m;
    best_behind = behind;
  }
  return best;
}

/* Whether `o` holds GPU-written pages inside [lo, hi). */
static bool owned_within(const Mirror *o, uint64_t lo, uint64_t hi) {
  for (uint32_t p = 0; p < o->pages; p++) {
    const uint64_t at = o->va + (uint64_t)p * GPU_MIRROR_PAGE_BYTES;
    if (o->gpu_owned[p] && at < hi && at + GPU_MIRROR_PAGE_BYTES > lo) return true;
  }
  return false;
}

/* Page `*q` of the mirror with the GPU's bytes of the page at `at` (NULL: none). */
static const Mirror *owner(uint64_t at, uint32_t *q) {
  for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++) {
    const Mirror *o = &g_mirrors[i];
    if (!holds(o, at, GPU_MIRROR_PAGE_BYTES)) continue;
    *q = page_of(o, at);
    if (o->gpu_owned[*q]) return o;
  }
  return NULL;
}

/* Of pages first..last, those `m` is behind on are copied from the mirrors
 * that have them. */
static void catch_up(Gpu_Stream *s, Mirror *m, uint32_t first, uint32_t last) {
  if (!m->behind_pages) return;
  Gpu_Rec_Buffer_Copy run = {0, m->id, 0, 0, 0};
  for (uint32_t p = first; p <= last + 1u; p++) {
    uint32_t q = 0;
    const Mirror *o = p <= last && m->behind[p] ? owner(m->va + (uint64_t)p * GPU_MIRROR_PAGE_BYTES, &q) : NULL;
    if (run.bytes && (!o || o->id != run.source)) {
      emit_u32s(s, GPU_REC_BUFFER_COPY, &run.source, (uint32_t)(sizeof(run) / sizeof(uint32_t)));
      run.bytes = 0;
    }
    if (p > last || !m->behind[p]) continue;
    m->behind[p] = false;
    m->behind_pages--;
    if (!o) { /* given back, or that mirror is gone: guest memory is what there is */
      m->known[p] = false;
      m->checked[p] = m->synced[p] = 0;
      continue;
    }
    if (!run.bytes) {
      run.source = o->id;
      run.source_offset = q * GPU_MIRROR_PAGE_BYTES;
      run.destination_offset = p * GPU_MIRROR_PAGE_BYTES;
    }
    run.bytes += GPU_MIRROR_PAGE_BYTES;
    m->gpu_owned[p] = true;
    m->hash[p] = o->hash[q];
    m->known[p] = o->known[q];
    m->checked[p] = o->checked[q];
    m->unchanged[p] = o->unchanged[q];
    m->guest[p] = o->guest[q];
    m->placed[p] = o->placed[q];
    m->unsent[p] = o->unsent[q];
    m->writer[p] = o->writer[q];
    memcpy(m->block[p], o->block[q], sizeof(m->block[p]));
    g_stats.pages_carried++;
  }
}

/* Whether a mirror has GPU-written pages that `m` is behind on, and one
 * mirror could hold both: side by side they would copy those at every turn,
 * and a draw reads its streams from one. */
static bool merges(const Mirror *m) {
  for (uint32_t p = 0; m->behind_pages && p < m->pages; p++) {
    uint32_t q;
    const Mirror *o = m->behind[p] ? owner(m->va + (uint64_t)p * GPU_MIRROR_PAGE_BYTES, &q) : NULL;
    if (!o) continue;
    const uint64_t lo = o->va < m->va ? o->va : m->va, hi = end_of(o) > end_of(m) ? end_of(o) : end_of(m);
    if (hi - lo <= GPU_MIRROR_MAX_BYTES) return true;
  }
  return false;
}

/* The page at `at` is the guest's again. Every mirror but `m`, which has its
 * bytes, is behind: with no owner to copy from, it reads the page again. */
static void give_back(const Mirror *m, uint64_t at) {
  g_stats.pages_returned++;
  for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++) {
    Mirror *o = &g_mirrors[i];
    if (o == m || !holds(o, at, GPU_MIRROR_PAGE_BYTES)) continue;
    const uint32_t q = page_of(o, at);
    if (o->gpu_owned[q] && !o->behind[q]) {
      o->behind[q] = true;
      o->behind_pages++;
    }
    o->gpu_owned[q] = false;
  }
}

/* Uploads pages [first, first + count) from the guest copy in g_run. */
static void upload(Gpu_Stream *s, const Mirror *m, uint32_t first, uint32_t count) {
  const uint32_t bytes = count * GPU_MIRROR_PAGE_BYTES;
  const Gpu_Rec_Buffer_Write head = {m->id, first * GPU_MIRROR_PAGE_BYTES, bytes, 0u};
  uint8_t *p = gpu_stream_begin(s, GPU_REC_BUFFER_WRITE, (uint32_t)sizeof(head) + bytes);
  memcpy(p, &head, sizeof(head));
  memcpy(p + sizeof(head), g_run, bytes);
  gpu_stream_end(s);
  g_stats.pages_uploaded += count;
}

/* Block `b` of page `p` goes up from g_page. */
static void upload_block(Gpu_Stream *s, const Mirror *m, uint32_t p, uint32_t b) {
  const Gpu_Rec_Buffer_Write head = {m->id, p * GPU_MIRROR_PAGE_BYTES + b * BLOCK_BYTES, BLOCK_BYTES, 0u};
  uint8_t *rec = gpu_stream_begin(s, GPU_REC_BUFFER_WRITE, (uint32_t)sizeof(head) + BLOCK_BYTES);
  memcpy(rec, &head, sizeof(head));
  memcpy(rec + sizeof(head), g_page + b * BLOCK_BYTES, BLOCK_BYTES);
  gpu_stream_end(s);
}

/* GPU-owned page `p`, whose guest copy changed: what changed goes up, and
 * of the blocks in `read` (a mask: those a draw reads as one), all if one
 * did. Blocks known to be written (unsent) go up too, and say nothing about
 * the others. False: the page was put to another use, and nothing went up. A draw
 * whose own blocks did not change still reads the GPU's. */
static bool renew(Gpu_Stream *s, const Gpu_Memory *mem, Mirror *m, uint32_t p, uint32_t read) {
  const uint64_t h = guest_page_read(mem, m->va + (uint64_t)p * GPU_MIRROR_PAGE_BYTES, g_page);
  const uint32_t unsent = m->unsent[p];
  uint32_t hashes[BLOCKS], changed = 0, count = 0;
  m->unsent[p] = 0;
  hash_blocks(hashes, g_page);
  for (uint32_t b = 0; b < BLOCKS; b++) {
    if (hashes[b] == m->block[p][b] || ((unsent >> b) & 1u)) continue;
    changed |= 1u << b;
    count++;
  }
  if (count > BLOCKS_REUSED && (!read || (changed & read))) return false;
  if (changed & read) changed |= read;
  m->guest[p] |= (uint16_t)changed;
  changed |= unsent;
  for (uint32_t b = 0; b < BLOCKS; b++) {
    if (!((changed >> b) & 1u)) continue;
    upload_block(s, m, p, b);
    m->block[p][b] = hashes[b];
  }
  m->hash[p] = h;
  return true;
}

/* Of the blocks `read` of GPU-owned page `p`, which one draw reads, the guest
 * wrote some, found by a sync or for another draw: the rest are its too. */
static void own_range(Gpu_Stream *s, const Gpu_Memory *mem, Mirror *m, uint32_t p, uint32_t read) {
  const uint32_t rest = read & ~(uint32_t)m->guest[p];
  if (!m->gpu_owned[p] || !rest || rest == read) return;
  (void)guest_page_read(mem, m->va + (uint64_t)p * GPU_MIRROR_PAGE_BYTES, g_page);
  for (uint32_t b = 0; b < BLOCKS; b++) {
    if (!((rest >> b) & 1u)) continue;
    upload_block(s, m, p, b);
    m->block[p][b] = block_hash(g_page, b);
  }
  m->guest[p] |= (uint16_t)rest;
}

/* Page `p` is compared with the guest's; whether all of it must go up. */
static bool sync_page(Gpu_Stream *s, const Gpu_Memory *mem, Mirror *m, uint32_t p, uint32_t submission) {
  const uint64_t at = m->va + (uint64_t)p * GPU_MIRROR_PAGE_BYTES;
  uint64_t h = guest_page_hash(mem, at);
  g_stats.pages_hashed++;
  if (m->gpu_owned[p] && m->known[p] && (h != m->hash[p] || m->unsent[p])) {
    m->unchanged[p] = 0;
    if (renew(s, mem, m, p, 0)) {
      h = m->hash[p];
    } else {
      m->gpu_owned[p] = false;
      give_back(m, at);
    }
  }
  const bool same = m->known[p] && h == m->hash[p];
  if (!same) m->unchanged[p] = 0;
  else if (m->unchanged[p] < UINT8_MAX) m->unchanged[p]++;
  m->waits[p] = m->unchanged[p] == COLD_AFTER_SYNCS ? p % COLD_STRIDE : COLD_STRIDE - 1u;
  m->hash[p] = h;
  m->known[p] = true;
  m->checked[p] = submission + 1u;
  return !m->gpu_owned[p] && !same;
}

/* Of pages first..last, once a submission: every CPU-owned page whose guest
 * copy changed goes up, consecutive pages in one write; of a GPU-owned page,
 * what the guest wrote (renew). */
static void sync(Gpu_Stream *s, const Gpu_Memory *mem, Mirror *m, uint32_t first, uint32_t last, uint32_t submission) {
  uint32_t run_first = 0, run_count = 0;
  for (uint32_t i = first; i <= last + 1u; i++) {
    bool send = false;
    if (i <= last && m->synced[i] != submission + 1u) {
      m->synced[i] = submission + 1u;
      if (m->known[i] && m->unchanged[i] >= COLD_AFTER_SYNCS && m->waits[i]) {
        m->waits[i]--; /* cold, and not its turn: as it was */
      } else {
        send = sync_page(s, mem, m, i, submission);
      }
    }
    if (send) { /* the hash of what goes up: a guest thread may have gone on writing */
      if (!run_count) run_first = i;
      uint8_t *page = g_run + (size_t)run_count++ * GPU_MIRROR_PAGE_BYTES;
      m->hash[i] = guest_page_read(mem, m->va + (uint64_t)i * GPU_MIRROR_PAGE_BYTES, page);
      hash_blocks(m->block[i], page);
    }
    if (run_count && (!send || run_count * GPU_MIRROR_PAGE_BYTES == WRITE_RUN_BYTES)) {
      upload(s, m, run_first, run_count);
      run_count = 0;
    }
  }
}

static void up_to_date(Gpu_Stream *s, const Gpu_Memory *mem, Mirror *m, uint64_t va, uint64_t bytes, uint32_t submission) {
  const uint32_t first = page_of(m, va), last = page_of(m, va + bytes - 1u);
  catch_up(s, m, first, last);
  sync(s, mem, m, first, last, submission);
}

uint32_t gpu_mirror_window(Gpu_Stream *stream, const Gpu_Memory *mem, uint64_t va, uint32_t bytes,
                           uint32_t submission, uint32_t *offset) {
  if (!stream || !bytes) return 0;
  if (bytes > GPU_MIRROR_WINDOW_BYTES) return 0;
  uint64_t lo = va & ~CHUNK_MASK, hi = (va + bytes + CHUNK_MASK) & ~CHUNK_MASK;
  if (hi - lo > GPU_MIRROR_WINDOW_BYTES) { /* too large in whole chunks */
    lo = va & ~PAGE_MASK;
    hi = (va + bytes + PAGE_MASK) & ~PAGE_MASK;
  }
  Mirror *m = find(va, bytes, 0);
  if (!m || merges(m)) {
    /* A new mirror over the union with any it overlaps. Their GPU-owned
     * pages are copied into it: the guest has never seen them. */
    uint64_t new_lo = m ? m->va : lo, new_hi = m ? end_of(m) : hi;
    for (bool grew = true; grew;) { /* a wider union may reach another */
      grew = false;
      for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++) {
        const Mirror *o = &g_mirrors[i];
        const uint64_t o_hi = o->va + (uint64_t)o->pages * GPU_MIRROR_PAGE_BYTES;
        if (!o->id || o->va >= new_hi || o_hi <= new_lo || (o->va >= new_lo && o_hi <= new_hi)) continue;
        const uint64_t u_lo = o->va < new_lo ? o->va : new_lo, u_hi = o_hi > new_hi ? o_hi : new_hi;
        const uint32_t most = owned_within(o, new_lo, new_hi) ? GPU_MIRROR_MAX_BYTES : GPU_MIRROR_WINDOW_BYTES;
        if (u_hi - u_lo > most) continue;
        new_lo = u_lo;
        new_hi = u_hi;
        grew = true;
      }
    }
    /* One too far away to merge stays beside the new mirror: both mirror
     * guest memory, and copy what the other's dispatches write. Tears of
     * the Kingdom's Depths terrain reads 4 MB windows from pointers a few
     * MB apart: each replaced its neighbour's, re-uploading 4 MB per draw
     * (93,000 mirrors made in minutes, 11 fps). */
    static Mirror made; /* large, and one renderer at a time */
    memset(&made, 0, sizeof(made));
    made.id = g_next_id++;
    made.va = new_lo;
    made.pages = (uint32_t)((new_hi - new_lo) / GPU_MIRROR_PAGE_BYTES);
    const uint32_t create[2] = {made.id, made.pages * GPU_MIRROR_PAGE_BYTES};
    emit_u32s(stream, GPU_REC_BUFFER_CREATE, create, 2);
    g_stats.created++;
    for (uint32_t p = 0, q; p < made.pages; p++)
      if (owner(new_lo + (uint64_t)p * GPU_MIRROR_PAGE_BYTES, &q)) {
        made.behind[p] = true;
        made.behind_pages++;
      }
    catch_up(stream, &made, 0, made.pages - 1u); /* before the ones it replaces go */
    Mirror *slot = NULL;
    for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++) {
      Mirror *o = &g_mirrors[i];
      if (o->id && o->va >= new_lo && o->va + (uint64_t)o->pages * GPU_MIRROR_PAGE_BYTES <= new_hi) destroy(stream, o); /* merged */
      if (!o->id && !slot) slot = o;
    }
    if (!slot) { /* full: the least recently used goes */
      slot = &g_mirrors[0];
      for (uint32_t i = 1; i < GPU_MIRROR_COUNT; i++)
        if (g_mirrors[i].last_used < slot->last_used) slot = &g_mirrors[i];
      g_stats.evicted++;
      for (uint32_t p = 0; p < slot->pages; p++) g_stats.pages_lost += slot->gpu_owned[p];
      destroy(stream, slot);
    }
    m = slot;
    *m = made;
  }
  m->last_used = ++g_clock;
  up_to_date(stream, mem, m, va, bytes, submission);
  *offset = (uint32_t)(va - m->va);
  return m->id;
}

void gpu_mirror_sync(Gpu_Stream *stream, const Gpu_Memory *mem, uint32_t id, uint64_t va, uint32_t bytes, uint32_t submission) {
  Mirror *m = NULL;
  for (uint32_t i = 0; id && i < GPU_MIRROR_COUNT && !m; i++)
    if (g_mirrors[i].id == id) m = &g_mirrors[i];
  if (!m || !bytes || va >= end_of(m) || va + bytes <= m->va) return;
  const uint64_t lo = va > m->va ? va : m->va, hi = va + bytes < end_of(m) ? va + bytes : end_of(m);
  up_to_date(stream, mem, m, lo, hi - lo, submission);
}

uint64_t gpu_mirror_changes(void) { return g_stats.created + g_stats.pages_returned; }

void gpu_mirror_take(const Gpu_Memory *mem, const uint32_t *bound, uint32_t bound_count, uint64_t va, uint32_t bytes,
                     uint32_t writer) {
  Mirror *in[GPU_MIRROR_COUNT], *near[GPU_MIRROR_COUNT];
  uint32_t ins = 0, nears = 0;
  for (uint32_t k = 0; k < bound_count && ins < GPU_MIRROR_COUNT; k++)
    for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++)
      if (g_mirrors[i].id && g_mirrors[i].id == bound[k]) in[ins++] = &g_mirrors[i];
  if (!bytes || !ins) return;
  const uint64_t lo = va & ~PAGE_MASK, hi = (va + bytes + PAGE_MASK) & ~PAGE_MASK;
  for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++)
    if (g_mirrors[i].id && g_mirrors[i].va < hi && end_of(&g_mirrors[i]) > lo) near[nears++] = &g_mirrors[i];
  for (uint64_t at = lo; at < hi; at += GPU_MIRROR_PAGE_BYTES) {
    Mirror *m = NULL;
    for (uint32_t i = 0; i < ins && !m; i++)
      if (holds(in[i], at, GPU_MIRROR_PAGE_BYTES)) m = in[i];
    if (!m) continue;
    const uint32_t p = page_of(m, at);
    m->writer[p] = writer;
    m->guest[p] = m->placed[p] = m->unsent[p] = 0;
    if (m->behind[p]) {
      m->behind[p] = false;
      m->behind_pages--;
    }
    if (!m->gpu_owned[p]) {
      if (!m->known[p]) { /* the guest copy as it is now: what changes from here on is the guest's */
        m->hash[p] = guest_page_read(mem, at, g_page);
        hash_blocks(m->block[p], g_page);
        m->known[p] = true;
      }
      m->gpu_owned[p] = true;
      g_stats.pages_taken++;
    }
    for (uint32_t i = 0; i < nears; i++) { /* the others are behind now */
      Mirror *o = near[i];
      if (o == m || !holds(o, at, GPU_MIRROR_PAGE_BYTES)) continue;
      const uint32_t q = page_of(o, at);
      o->gpu_owned[q] = false;
      if (o->behind[q]) continue;
      o->behind[q] = true;
      o->behind_pages++;
    }
  }
}

void gpu_mirror_refresh(Gpu_Stream *stream, const Gpu_Memory *mem, uint64_t va, uint64_t bytes, uint32_t prefer,
                        uint32_t submission) {
  Mirror *m = stream ? find(va, bytes, prefer) : NULL;
  if (!m) return;
  const uint32_t first = page_of(m, va), last = page_of(m, va + bytes - 1u);
  catch_up(stream, m, first, last);
  for (uint32_t p = first; p <= last; p++) {
    const uint32_t read = blocks_in(m, p, va, bytes);
    if (m->checked[p] == submission + 1u) {
      own_range(stream, mem, m, p, read);
      continue;
    }
    const uint64_t page = m->va + (uint64_t)p * GPU_MIRROR_PAGE_BYTES;
    g_stats.pages_hashed++;
    if (!m->known[p] || (m->gpu_owned[p] && m->unsent[p]) || guest_page_hash(mem, page) != m->hash[p]) {
      g_stats.pages_refreshed++;
      if (!m->gpu_owned[p] || !renew(stream, mem, m, p, read)) {
        if (m->gpu_owned[p]) give_back(m, page);
        m->gpu_owned[p] = false;
        m->hash[p] = guest_page_read(mem, page, g_run);
        hash_blocks(m->block[p], g_run);
        upload(stream, m, p, 1);
      }
      m->known[p] = true;
      m->unchanged[p] = 0;
    }
    m->checked[p] = submission + 1u;
    own_range(stream, mem, m, p, read);
  }
}

bool gpu_mirror_owned(uint64_t va, uint64_t bytes, uint32_t *writer) {
  *writer = 0;
  for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++) {
    const Mirror *m = &g_mirrors[i];
    if (!bytes || !m->id || va >= end_of(m) || va + bytes <= m->va) continue;
    const uint64_t lo = va > m->va ? va : m->va, hi = va + bytes < end_of(m) ? va + bytes : end_of(m);
    for (uint32_t p = page_of(m, lo); p <= page_of(m, hi - 1u); p++) {
      if (!m->gpu_owned[p] || !gpu_wrote(m, p, va, bytes)) continue;
      *writer = m->writer[p];
      return true;
    }
  }
  return false;
}

bool gpu_mirror_uniform(uint64_t va, uint64_t bytes) {
  uint32_t writer;
  return !gpu_mirror_owned(va, bytes, &writer) || find(va, bytes, 0);
}

bool gpu_mirror_resident(uint64_t va, uint64_t bytes, uint32_t prefer, uint32_t *id, uint32_t *offset) {
  /* Partly inside a mirror with GPU-owned pages: the caller cannot read it
   * whole from either side - report it as not resident. */
  const Mirror *m = find(va, bytes, prefer);
  if (!m) return false;
  for (uint32_t p = page_of(m, va); p <= page_of(m, va + bytes - 1u); p++) {
    if (!gpu_wrote(m, p, va, bytes)) continue;
    *id = m->id;
    *offset = (uint32_t)(va - m->va);
    return true;
  }
  return false;
}

void gpu_mirror_cpu_wrote(uint64_t va, uint64_t bytes) {
  for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++) {
    Mirror *m = &g_mirrors[i];
    if (!bytes || !m->id || va >= end_of(m) || va + bytes <= m->va) continue;
    const uint64_t lo = va > m->va ? va : m->va, hi = va + bytes < end_of(m) ? va + bytes : end_of(m);
    for (uint32_t p = page_of(m, lo); p <= page_of(m, hi - 1u); p++) {
      const uint32_t over = blocks_in(m, p, va, bytes);
      m->checked[p] = m->synced[p] = 0;
      if (over != BLOCKS_ALL && m->behind[p]) continue; /* copied from the owner, with what is noted there */
      if (over != BLOCKS_ALL && m->gpu_owned[p]) {
        m->placed[p] |= (uint16_t)over;
        m->unsent[p] |= (uint16_t)over;
        m->guest[p] &= (uint16_t)~over;
        m->unchanged[p] = 0;
        continue;
      }
      if (m->behind[p]) m->behind_pages--;
      m->behind[p] = false;
      m->gpu_owned[p] = false;
      m->known[p] = false; /* uploads at the next sync */
    }
  }
}

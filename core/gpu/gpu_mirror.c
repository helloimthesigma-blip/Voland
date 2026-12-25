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
#define WRITE_RUN_BYTES (256u * 1024u) /* largest BUFFER_WRITE record */
/* Change detection backs off like the texture cache's: a page unchanged
 * through COLD_AFTER_SYNCS syncs is cold and is hashed on one sync in
 * COLD_STRIDE (staggered by page), so a guest write to it shows within
 * that many submissions. SSBU fights hashed ~10,000 pages a frame and
 * found none changed. */
#define COLD_AFTER_SYNCS 8u
#define COLD_STRIDE 8u
/* A GPU-owned page is compared in blocks too: what the guest writes beside
 * a dispatch's vertices is no reason to give them up. */
#define BLOCK_BYTES 256u
#define BLOCKS (GPU_MIRROR_PAGE_BYTES / BLOCK_BYTES)

typedef struct Mirror {
  uint32_t id;         /* buffer id; 0 = unused */
  uint64_t va;         /* page-aligned */
  uint32_t pages;
  uint32_t synced;     /* the submission last synced (+1; 0 = never) */
  uint64_t last_used;
  uint32_t syncs;            /* syncs so far (staggers cold pages' checks) */
  uint64_t hash[PAGES];      /* the guest copy as last seen (uploaded, or when taken) */
  uint8_t unchanged[PAGES];  /* syncs in a row that found the page the same (saturates) */
  bool known[PAGES];         /* hash is valid */
  uint32_t checked[PAGES];   /* the submission the page was last compared in (+1; 0 = never) */
  bool gpu_owned[PAGES];
  uint32_t block[PAGES][BLOCKS]; /* a GPU-owned page's guest copy, by block */
  uint32_t writer[PAGES];    /* the program that wrote a GPU-owned page */
  bool stale; /* another mirror's dispatch wrote pages this one holds: destroyed at the next window */
} Mirror;

static Mirror g_mirrors[GPU_MIRROR_COUNT];
static uint32_t g_next_id = 1;
static uint64_t g_clock;
static Gpu_Mirror_Stats g_stats;
static uint32_t g_stale; /* mirrors marked stale, not yet destroyed */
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

/* Mirrors may overlap (gpu_mirror_window): the oldest holding the range,
 * so a mirror made later never takes over a range an older one was bound
 * for (a dispatch's or draw's writes land in the mirror it bound). */
static Mirror *find(uint64_t va, uint64_t bytes) {
  Mirror *best = NULL;
  for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++) {
    Mirror *m = &g_mirrors[i];
    if (!m->id || m->stale || va < m->va || va + bytes > m->va + (uint64_t)m->pages * GPU_MIRROR_PAGE_BYTES) continue;
    if (!best || m->id < best->id) best = m;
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

/* Every CPU-owned page whose guest copy changed goes up; a GPU-owned page
 * whose guest copy changed was rewritten by the guest and is CPU-owned
 * again. Consecutive pages share a write. */
static void sync(Gpu_Stream *s, const Gpu_Memory *mem, Mirror *m, uint32_t submission) {
  uint32_t run_first = 0, run_count = 0;
  for (uint32_t i = 0; i <= m->pages; i++) {
    bool send = false;
    if (i < m->pages && m->known[i] && m->unchanged[i] >= COLD_AFTER_SYNCS && (m->syncs + i) % COLD_STRIDE != 0u) {
      /* cold, and not its turn: as it was */
    } else if (i < m->pages) {
      uint64_t h = guest_page_hash(mem, m->va + (uint64_t)i * GPU_MIRROR_PAGE_BYTES);
      g_stats.pages_hashed++;
      if (m->gpu_owned[i] && m->known[i] && h != m->hash[i]) {
        m->gpu_owned[i] = false;
        g_stats.pages_returned++;
      }
      const bool same = m->known[i] && h == m->hash[i];
      send = !m->gpu_owned[i] && !same;
      if (!same) m->unchanged[i] = 0;
      else if (m->unchanged[i] < UINT8_MAX) m->unchanged[i]++;
      if (send) { /* the hash of what goes up: a guest thread may have gone on writing */
        if (!run_count) run_first = i;
        h = guest_page_read(mem, m->va + (uint64_t)i * GPU_MIRROR_PAGE_BYTES, g_run + (size_t)run_count * GPU_MIRROR_PAGE_BYTES);
        run_count++;
      }
      m->hash[i] = h;
      m->known[i] = true;
      m->checked[i] = submission + 1u;
    }
    if (run_count && (!send || run_count * GPU_MIRROR_PAGE_BYTES == WRITE_RUN_BYTES || i == m->pages)) {
      upload(s, m, run_first, run_count);
      run_count = 0;
    }
  }
  m->syncs++;
}

uint32_t gpu_mirror_window(Gpu_Stream *stream, const Gpu_Memory *mem, uint64_t va, uint32_t bytes,
                           uint32_t submission, uint32_t *offset) {
  if (!stream || !bytes) return 0;
  const uint64_t lo = va & ~PAGE_MASK, hi = (va + bytes + PAGE_MASK) & ~PAGE_MASK;
  if (bytes > GPU_MIRROR_WINDOW_BYTES) return 0;
  if (g_stale) {
    for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++)
      if (g_mirrors[i].stale) destroy(stream, &g_mirrors[i]);
    g_stale = 0;
  }
  Mirror *m = find(va, bytes);
  if (!m) {
    /* A new mirror over the union with any it overlaps (their GPU-owned
     * pages are lost: the guest has never seen them). */
    uint64_t new_lo = lo, new_hi = hi;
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
    /* One too far away to merge stays beside the new mirror (both mirror
     * guest memory) unless it holds GPU-written pages the new one covers.
     * Tears of the Kingdom's Depths terrain reads 4 MB windows from
     * pointers a few MB apart: each replaced its neighbour's, re-uploading
     * 4 MB per draw (93,000 mirrors made in minutes, 11 fps). */
    Mirror *slot = NULL;
    for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++) {
      Mirror *o = &g_mirrors[i];
      const uint64_t o_hi = o->va + (uint64_t)o->pages * GPU_MIRROR_PAGE_BYTES;
      if (o->id && o->va < new_hi && o_hi > new_lo) {
        const bool merged = o->va >= new_lo && o_hi <= new_hi;
        if (merged || owned_within(o, new_lo, new_hi)) {
          for (uint32_t p = 0; p < o->pages; p++)
            if (o->gpu_owned[p]) {
              log_warn("[gpu] mirror at 0x%llx grows over GPU-written pages: dropped", (unsigned long long)o->va);
              break;
            }
          destroy(stream, o);
        }
      }
      if (!o->id && !slot) slot = o;
    }
    if (!slot) { /* full: the least recently used goes */
      slot = &g_mirrors[0];
      for (uint32_t i = 1; i < GPU_MIRROR_COUNT; i++)
        if (g_mirrors[i].last_used < slot->last_used) slot = &g_mirrors[i];
      destroy(stream, slot);
    }
    m = slot;
    m->id = g_next_id++;
    m->va = new_lo;
    m->pages = (uint32_t)((new_hi - new_lo) / GPU_MIRROR_PAGE_BYTES);
    const uint32_t create[2] = {m->id, m->pages * GPU_MIRROR_PAGE_BYTES};
    emit_u32s(stream, GPU_REC_BUFFER_CREATE, create, 2);
    g_stats.created++;
  }
  m->last_used = ++g_clock;
  if (m->synced != submission + 1u) {
    sync(stream, mem, m, submission);
    m->synced = submission + 1u;
  }
  *offset = (uint32_t)(va - m->va);
  return m->id;
}

void gpu_mirror_take(const Gpu_Memory *mem, uint64_t va, uint32_t bytes, uint32_t writer) {
  Mirror *m = find(va, bytes);
  if (!m || !bytes) return;
  const uint32_t first = (uint32_t)((va - m->va) / GPU_MIRROR_PAGE_BYTES);
  const uint32_t last = (uint32_t)((va + bytes - 1u - m->va) / GPU_MIRROR_PAGE_BYTES);
  for (uint32_t p = first; p <= last && p < m->pages; p++) {
    m->writer[p] = writer;
    if (m->gpu_owned[p]) continue;
    /* The guest copy as it is now: if it changes, the guest rewrote it. */
    const uint64_t h = guest_page_read(mem, m->va + (uint64_t)p * GPU_MIRROR_PAGE_BYTES, g_page);
    if (!m->known[p]) {
      m->hash[p] = h;
      m->known[p] = true;
    }
    /* Written since it was compared: no telling where, so every block is. */
    for (uint32_t b = 0; b < BLOCKS; b++) m->block[p][b] = block_hash(g_page, b) ^ (h == m->hash[p] ? 0u : 1u);
    m->gpu_owned[p] = true;
    g_stats.pages_taken++;
  }
  /* Other mirrors holding those pages hold the guest's stale copy now. */
  const uint64_t lo = va & ~PAGE_MASK, hi = (va + bytes + PAGE_MASK) & ~PAGE_MASK;
  for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++) {
    Mirror *o = &g_mirrors[i];
    if (o == m || !o->id || o->stale || o->va >= hi || o->va + (uint64_t)o->pages * GPU_MIRROR_PAGE_BYTES <= lo) continue;
    o->stale = true;
    g_stale++;
  }
}

/* Block `b` of page `p` goes up from g_page. */
static void upload_block(Gpu_Stream *s, const Mirror *m, uint32_t p, uint32_t b) {
  const Gpu_Rec_Buffer_Write head = {m->id, p * GPU_MIRROR_PAGE_BYTES + b * BLOCK_BYTES, BLOCK_BYTES, 0u};
  uint8_t *rec = gpu_stream_begin(s, GPU_REC_BUFFER_WRITE, (uint32_t)sizeof(head) + BLOCK_BYTES);
  memcpy(rec, &head, sizeof(head));
  memcpy(rec + sizeof(head), g_page + b * BLOCK_BYTES, BLOCK_BYTES);
  gpu_stream_end(s);
}

void gpu_mirror_refresh(Gpu_Stream *stream, const Gpu_Memory *mem, uint64_t va, uint64_t bytes, uint32_t submission) {
  Mirror *m = stream && bytes ? find(va, bytes) : NULL;
  if (!m) return;
  const uint32_t first = (uint32_t)((va - m->va) / GPU_MIRROR_PAGE_BYTES);
  const uint32_t last = (uint32_t)((va + bytes - 1u - m->va) / GPU_MIRROR_PAGE_BYTES);
  for (uint32_t p = first; p <= last; p++) {
    if (m->checked[p] == submission + 1u) continue;
    const uint64_t page = m->va + (uint64_t)p * GPU_MIRROR_PAGE_BYTES;
    g_stats.pages_hashed++;
    if (!m->known[p] || guest_page_hash(mem, page) != m->hash[p]) {
      const uint64_t h = guest_page_read(mem, page, g_page);
      g_stats.pages_refreshed++;
      uint32_t changed = 0, read = 0; /* blocks, as masks */
      for (uint32_t b = 0; m->gpu_owned[p] && b < BLOCKS; b++) {
        const uint64_t at = page + b * BLOCK_BYTES;
        if (block_hash(g_page, b) != m->block[p][b]) changed |= 1u << b;
        if (at < va + bytes && at + BLOCK_BYTES > va) read |= 1u << b;
      }
      if (m->gpu_owned[p] && !(changed & read)) {
        for (uint32_t b = 0; b < BLOCKS; b++) {
          if (!((changed >> b) & 1u)) continue;
          upload_block(stream, m, p, b);
          m->block[p][b] = block_hash(g_page, b);
        }
      } else {
        if (m->gpu_owned[p]) g_stats.pages_returned++;
        m->gpu_owned[p] = false;
        memcpy(g_run, g_page, GPU_MIRROR_PAGE_BYTES);
        upload(stream, m, p, 1);
      }
      m->hash[p] = h;
      m->known[p] = true;
      m->unchanged[p] = 0;
    }
    m->checked[p] = submission + 1u;
  }
}

bool gpu_mirror_owned(uint64_t va, uint64_t bytes, uint32_t *writer) {
  *writer = 0;
  for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++) {
    const Mirror *m = &g_mirrors[i];
    const uint64_t m_hi = m->va + (uint64_t)m->pages * GPU_MIRROR_PAGE_BYTES;
    if (!bytes || !m->id || m->stale || va >= m_hi || va + bytes <= m->va) continue;
    const uint64_t lo = va > m->va ? va : m->va, hi = va + bytes < m_hi ? va + bytes : m_hi;
    for (uint64_t p = (lo - m->va) / GPU_MIRROR_PAGE_BYTES; p <= (hi - 1u - m->va) / GPU_MIRROR_PAGE_BYTES; p++) {
      if (!m->gpu_owned[p]) continue;
      *writer = m->writer[p];
      return true;
    }
  }
  return false;
}

bool gpu_mirror_uniform(uint64_t va, uint64_t bytes) {
  uint32_t writer;
  if (!gpu_mirror_owned(va, bytes, &writer)) return true;
  const Mirror *m = find(va, bytes);
  if (!m) return false;
  for (uint64_t p = (va - m->va) / GPU_MIRROR_PAGE_BYTES; p <= (va + bytes - 1u - m->va) / GPU_MIRROR_PAGE_BYTES; p++)
    if (!m->gpu_owned[p]) return false;
  return true;
}

bool gpu_mirror_resident(uint64_t va, uint64_t bytes, uint32_t *id, uint32_t *offset) {
  if (!bytes) return false;
  const Mirror *m = find(va, bytes);
  if (!m) {
    /* Partly inside a mirror with GPU-owned pages: the caller cannot
     * read it whole from either side - report it as not resident. */
    return false;
  }
  const uint32_t first = (uint32_t)((va - m->va) / GPU_MIRROR_PAGE_BYTES);
  const uint32_t last = (uint32_t)((va + bytes - 1u - m->va) / GPU_MIRROR_PAGE_BYTES);
  for (uint32_t p = first; p <= last; p++) {
    if (!m->gpu_owned[p]) continue;
    *id = m->id;
    *offset = (uint32_t)(va - m->va);
    return true;
  }
  return false;
}

void gpu_mirror_cpu_wrote(uint64_t va, uint64_t bytes) {
  for (uint32_t i = 0; i < GPU_MIRROR_COUNT; i++) {
    Mirror *m = &g_mirrors[i];
    const uint64_t m_hi = m->va + (uint64_t)m->pages * GPU_MIRROR_PAGE_BYTES;
    if (!m->id || va >= m_hi || va + bytes <= m->va) continue;
    const uint64_t lo = va > m->va ? va : m->va, hi = va + bytes < m_hi ? va + bytes : m_hi;
    for (uint64_t p = (lo - m->va) / GPU_MIRROR_PAGE_BYTES; p <= (hi - 1u - m->va) / GPU_MIRROR_PAGE_BYTES; p++) {
      m->gpu_owned[p] = false;
      m->known[p] = false; /* uploads at the next sync */
      m->checked[p] = 0;
    }
    m->synced = 0;
  }
}

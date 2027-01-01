/**
 * GPU command processing (gpu/gpu_channel.h) over a flat fake GPU memory:
 * GP entries and every method-header form, the bind/semaphore/syncpoint
 * host methods, and the DMA engine's pitch <-> block-linear multi-line
 * copies, 1D copies, component remap and semaphore releases, and the 2D
 * engine's surface copies. Method
 * encodings are restated from NVIDIA's published class headers.
 */
#define CHECK_NAME "gpu_channel_test"
#include "check.h"

#include "gpu/block_linear.h"
#include "common/log.h"
#include "gpu/gpu_channel.h"
#include "gpu/page_kind.h"

#include <string.h>

#define MEM_BASE 0x100000ull
#define MEM_BYTES 0x100000u
static uint8_t g_mem[MEM_BYTES];
static uint32_t g_syncpoint_increments[8];
static Gpu_Channel g_channel;

static bool fake_read(void *user, uint64_t va, void *out, uint64_t size) {
  (void)user;
  if (va < MEM_BASE || va - MEM_BASE + size > MEM_BYTES) return false;
  memcpy(out, g_mem + (va - MEM_BASE), size);
  return true;
}
static uint32_t g_writes; /* fake_write calls */
static bool fake_write(void *user, uint64_t va, const void *src, uint64_t size) {
  (void)user;
  g_writes++;
  if (va < MEM_BASE || va - MEM_BASE + size > MEM_BYTES) return false;
  memcpy(g_mem + (va - MEM_BASE), src, size);
  return true;
}
static void fake_syncpoint(void *user, uint32_t id) {
  (void)user;
  if (id < 8) g_syncpoint_increments[id]++;
}
/* The page kind of each 4 KB of g_mem, and how often it was asked for. */
#define KIND_PAGE 0x1000u
#define KIND_NOT_MAPPED 0xDEADu
static uint32_t g_kinds[MEM_BYTES / KIND_PAGE];
static uint32_t g_kind_asks;
static bool fake_page_kind(void *user, uint64_t va, uint32_t *kind, uint64_t *bytes) {
  (void)user;
  g_kind_asks++;
  if (va < MEM_BASE || va - MEM_BASE >= MEM_BYTES) return false;
  uint32_t page = (uint32_t)((va - MEM_BASE) / KIND_PAGE);
  *kind = g_kinds[page];
  if (*kind == KIND_NOT_MAPPED) return false;
  while (page + 1u < MEM_BYTES / KIND_PAGE && g_kinds[page + 1u] == *kind) page++;
  *bytes = MEM_BASE + (uint64_t)(page + 1u) * KIND_PAGE - va;
  return true;
}
static const Gpu_Memory k_mem = {NULL, fake_read, fake_write, fake_syncpoint, NULL, NULL, NULL, NULL, fake_page_kind};

/* Pushbuffer builder. */
static uint32_t g_pb[0x400];
static uint32_t g_pb_len;
static uint32_t header(uint32_t op, uint32_t sub, uint32_t method, uint32_t count) {
  return (op << 29) | (count << 16) | (sub << 13) | method;
}
static void inc(uint32_t sub, uint32_t method, const uint32_t *data, uint32_t n) {
  g_pb[g_pb_len++] = header(1, sub, method, n);
  for (uint32_t i = 0; i < n; i++) g_pb[g_pb_len++] = data[i];
}
static void one(uint32_t sub, uint32_t method, uint32_t data) { inc(sub, method, &data, 1); }
static void imm(uint32_t sub, uint32_t method, uint32_t data) { g_pb[g_pb_len++] = header(4, sub, method, data); }
/* Non-incrementing: every word to the same method (upload ports). */
static void port(uint32_t sub, uint32_t method, const uint32_t *data, uint32_t n) {
  g_pb[g_pb_len++] = header(3, sub, method, n);
  for (uint32_t i = 0; i < n; i++) g_pb[g_pb_len++] = data[i];
}

#define PB_VA (MEM_BASE + 0x70000u)
static void submit(void) {
  memcpy(g_mem + (PB_VA - MEM_BASE), g_pb, g_pb_len * 4u);
  const uint64_t entry = PB_VA | ((uint64_t)g_pb_len << 42);
  const uint64_t entries[2] = {0 /* control entry: no fetch */, entry};
  gpu_channel_submit(&g_channel, &k_mem, entries, 2);
  g_pb_len = 0;
}

/* DMA register word addresses. */
#define R(byte) ((byte) / 4u)
#define LAUNCH R(0x300)

static void set_offsets(uint64_t in, uint64_t out) {
  const uint32_t regs[4] = {(uint32_t)(in >> 32), (uint32_t)in, (uint32_t)(out >> 32), (uint32_t)out};
  inc(1, R(0x400), regs, 4);
}

static void test_headers_and_host(void) {
  gpu_channel_init(&g_channel);
  CHECK(g_channel.engine3d[0xdf] == 1 && g_channel.shadow3d[0xdf] == 1); /* SET_RASTER_ENABLE: on at power-on */
  one(1, 0, 0xB0B5);                 /* bind DMA on subchannel 1 */
  one(2, 0, 0xB197);                 /* 3D on 2 */
  imm(1, R(0x41C), 0x1FFF);          /* immediate form: 13-bit data */
  /* Non-incrementing and increment-once forms land where they should. */
  g_pb[g_pb_len++] = header(3, 1, R(0x410), 2); /* PITCH_IN twice */
  g_pb[g_pb_len++] = 7;
  g_pb[g_pb_len++] = 9;
  g_pb[g_pb_len++] = header(5, 1, R(0x418), 3); /* LINE_LENGTH_IN, then LINE_COUNT x2 */
  g_pb[g_pb_len++] = 11;
  g_pb[g_pb_len++] = 12;
  g_pb[g_pb_len++] = 13;
  g_pb[g_pb_len++] = 0;              /* a NOP word */
  one(2, 0x100, 0x1234);             /* a 3D method: ignored */
  /* Host semaphore release (4-byte) and a syncpoint increment. */
  const uint32_t sem[3] = {0, (uint32_t)(MEM_BASE + 0x100), 0xCAFE};
  inc(0, 4, sem, 3);
  one(0, 7, 2u | (1u << 24));
  one(0, 0x1D, 1u | (5u << 8));
  submit();
  CHECK(g_channel.subchannel_class[1] == GPU_CLASS_DMA && g_channel.subchannel_class[2] == GPU_CLASS_3D);
  CHECK(g_channel.methods >= 3);
  CHECK(g_channel.dma[R(0x410)] == 9 && g_channel.dma[R(0x418)] == 11 && g_channel.dma[R(0x41C)] == 13);
  CHECK(g_channel.ignored_methods == 1 && g_channel.engine3d[0x100] == 0x1234);
  uint32_t v;
  memcpy(&v, g_mem + 0x100, 4);
  CHECK(v == 0xCAFE && g_syncpoint_increments[5] == 1);
}

#define SRC (MEM_BASE + 0x1000)
#define DST (MEM_BASE + 0x20000)
#define W 128u /* bytes per line */
#define H 24u

/* END_PB_SEGMENT (secondary opcode 7): nothing after it in the segment is
 * decoded - here a complete semaphore release that must not happen. */
static void test_end_pb_segment(void) {
  gpu_channel_init(&g_channel);
  const uint32_t words[7] = {7u << 29, header(1, 0, 4, 3), 0, (uint32_t)(MEM_BASE + 0x300), 0x5150, header(1, 0, 7, 1),
                             2u | (1u << 24)};
  memcpy(g_mem + (PB_VA - MEM_BASE), words, sizeof(words));
  memset(g_mem + 0x300, 0, 4);
  const uint64_t entry = PB_VA | ((uint64_t)7 << 42);
  gpu_channel_submit(&g_channel, &k_mem, &entry, 1);
  uint32_t released = 0;
  memcpy(&released, g_mem + 0x300, 4);
  CHECK(released == 0);
}

/* An indirect draw's shape: a method's header ends one entry, its data is
 * the next, whole. The data is read when it is decoded, not when the
 * submission was captured (a dispatch may write it in between). A method
 * abandoned at the end of an entry and written again whole is one method. */
#define ARGS_VA (PB_VA + 0x200u)
#define ARGS_TARGET (MEM_BASE + 0x340u)
static void test_arguments_entry(void) {
  gpu_channel_init(&g_channel);
  const uint32_t head = header(1, 0, 4, 4), release = 2u | (1u << 24); /* 4 bytes */
  uint32_t args[4] = {0, (uint32_t)ARGS_TARGET, 0x1111, release};
  memcpy(g_mem + (PB_VA - MEM_BASE), &head, sizeof(head));
  memcpy(g_mem + (ARGS_VA - MEM_BASE), args, sizeof(args));
  memset(g_mem + (ARGS_TARGET - MEM_BASE), 0, 4);
  const uint64_t entries[2] = {PB_VA | (1ull << 42), ARGS_VA | (4ull << 42)};
  uint32_t captured[5], released = 0;
  CHECK(gpu_channel_capture(&k_mem, entries, 2, captured, 5));
  args[2] = 0x2222;
  memcpy(g_mem + (ARGS_VA - MEM_BASE), args, sizeof(args));
  gpu_channel_submit_words(&g_channel, &k_mem, entries, 2, captured, false);
  memcpy(&released, g_mem + (ARGS_TARGET - MEM_BASE), 4);
  CHECK(released == 0x2222);
  args[2] = 0x3333;
  memcpy(g_mem + (ARGS_VA - MEM_BASE), args, sizeof(args));
  gpu_channel_submit(&g_channel, &k_mem, entries, 2); /* uncaptured */
  memcpy(&released, g_mem + (ARGS_TARGET - MEM_BASE), 4);
  CHECK(released == 0x3333);
  const uint32_t cut[2] = {head, 0}, whole[5] = {head, 0, (uint32_t)ARGS_TARGET, 0x4444, release};
  memcpy(g_mem + (PB_VA - MEM_BASE), cut, sizeof(cut));
  memcpy(g_mem + (ARGS_VA - MEM_BASE), whole, sizeof(whole));
  const uint64_t again[2] = {PB_VA | (2ull << 42), ARGS_VA | (5ull << 42)};
  gpu_channel_submit(&g_channel, &k_mem, again, 2);
  memcpy(&released, g_mem + (ARGS_TARGET - MEM_BASE), 4);
  CHECK(released == 0x4444);
  /* nvdrv hands a long submission over in pieces, cut between any two
   * entries: here between the header and its data. The method waits. */
  args[2] = 0x5555;
  memcpy(g_mem + (PB_VA - MEM_BASE), &head, sizeof(head));
  memcpy(g_mem + (ARGS_VA - MEM_BASE), args, sizeof(args));
  gpu_channel_submit_words(&g_channel, &k_mem, entries, 1, NULL, true);
  gpu_channel_submit_words(&g_channel, &k_mem, entries + 1, 1, NULL, false);
  memcpy(&released, g_mem + (ARGS_TARGET - MEM_BASE), 4);
  CHECK(released == 0x5555);
  /* What a whole submission leaves unfinished does not reach the next: the
   * arguments alone are no method (nothing is released). */
  args[2] = 0x6666;
  memcpy(g_mem + (ARGS_VA - MEM_BASE), args, sizeof(args));
  gpu_channel_submit(&g_channel, &k_mem, entries, 1);
  CHECK(g_channel.decoder.remaining == 0);
  gpu_channel_submit(&g_channel, &k_mem, entries + 1, 1);
  memcpy(&released, g_mem + (ARGS_TARGET - MEM_BASE), 4);
  CHECK(released == 0x5555);
}

/* The older header forms: secondary opcode 0 (tertiary 0, count at 28:18,
 * method word address at 12:2) increments, 2 does not. A host semaphore
 * release written with them lands; read as new-format words, the data
 * would be decoded as headers. */
static uint32_t old_header(uint32_t op, uint32_t sub, uint32_t method, uint32_t count) {
  return (op << 29) | (count << 18) | (sub << 13) | (method << 2);
}

static void test_old_headers(void) {
  gpu_channel_init(&g_channel);
  const uint32_t words[6] = {old_header(0, 0, 4, 3), 0, (uint32_t)(MEM_BASE + 0x380), 0x0123,
                             old_header(2, 0, 7, 1), 2u | (1u << 24)};
  memcpy(g_mem + (PB_VA - MEM_BASE), words, sizeof(words));
  memset(g_mem + 0x380, 0, 4);
  const uint64_t entry = PB_VA | ((uint64_t)6 << 42);
  gpu_channel_submit(&g_channel, &k_mem, &entry, 1);
  uint32_t released = 0;
  memcpy(&released, g_mem + 0x380, 4);
  CHECK(released == 0x0123);
}

static void test_pitch_to_block_linear(void) {
  for (uint32_t i = 0; i < W * H; i++) g_mem[(SRC - MEM_BASE) + i] = (uint8_t)(i * 3u + 1u);
  memset(g_mem + (DST - MEM_BASE), 0, 0x10000);
  set_offsets(SRC, DST);
  const uint32_t pitches[4] = {W, 0, W, H}; /* PITCH_IN, PITCH_OUT, LINE_LENGTH_IN, LINE_COUNT */
  inc(1, R(0x410), pitches, 4);
  const uint32_t dst_surface[5] = {1u << 4 /* 2-GOB blocks */, W, H, 1, 0};
  inc(1, R(0x70C), dst_surface, 5);
  one(1, R(0x720), 0);
  /* Semaphore: four-word release of 0x55 at +0x200. */
  const uint32_t sem[3] = {0, (uint32_t)(MEM_BASE + 0x200), 0x55};
  inc(1, R(0x240), sem, 3);
  one(1, LAUNCH, 2u | (2u << 3) | (1u << 7) /* src pitch */ | (1u << 9) /* multi-line */);
  submit();
  for (uint32_t y = 0; y < H; y++) {
    for (uint32_t x = 0; x < W; x++) {
      CHECK(g_mem[(DST - MEM_BASE) + block_linear_offset(x, y, W, 1)] == (uint8_t)((y * W + x) * 3u + 1u));
    }
  }
  uint32_t v[4];
  memcpy(v, g_mem + 0x200, sizeof(v));
  CHECK(v[0] == 0x55 && v[1] == 0 && (v[2] | v[3]) != 0);

  /* And back: block-linear (origin 16,8) -> pitch, 32x8 window. */
  memset(g_mem + (SRC - MEM_BASE), 0, W * H);
  set_offsets(DST, SRC);
  const uint32_t window[4] = {0, 32, 32, 8};
  inc(1, R(0x410), window, 4);
  const uint32_t src_surface[5] = {1u << 4, W, H, 1, 0};
  inc(1, R(0x728), src_surface, 5);
  one(1, R(0x73C), 16u | (8u << 16));
  one(1, LAUNCH, 2u | (1u << 8) /* dst pitch */ | (1u << 9));
  submit();
  for (uint32_t y = 0; y < 8; y++) {
    for (uint32_t x = 0; x < 32; x++) {
      CHECK(g_mem[(SRC - MEM_BASE) + y * 32 + x] == (uint8_t)(((y + 8) * W + x + 16) * 3u + 1u));
    }
  }
  CHECK(g_channel.dma_copies == 2 && g_channel.faults == 0);
}

#define CLEAR_WORDS 0x5001u    /* past the 64 KiB staging line */
#define LONG_ELEMENTS 0x4400u /* of 4 bytes: 68 KiB a line */
#define LONG_PITCH 0x11400u
static void test_linear_and_remap(void) {
  /* 1D: 100 KB, larger than one staging line. */
  for (uint32_t i = 0; i < 0x19000; i++) g_mem[0x1000 + i] = (uint8_t)(i ^ (i >> 8));
  set_offsets(MEM_BASE + 0x1000, MEM_BASE + 0x40000);
  one(1, R(0x418), 0x19000);
  one(1, LAUNCH, 2u | (1u << 7) | (1u << 8));
  submit();
  CHECK(memcmp(g_mem + 0x1000, g_mem + 0x40000, 0x19000) == 0);

  /* Remap: 4-byte components, 2 source -> 3 destination: (B, A, CONST_A). */
  const uint32_t src_words[4] = {0x11, 0x22, 0x33, 0x44}; /* two elements: (11,22), (33,44) */
  memcpy(g_mem + 0x1000, src_words, sizeof(src_words));
  memset(g_mem + 0x2000, 0xEE, 0x40);
  set_offsets(MEM_BASE + 0x1000, MEM_BASE + 0x2000);
  one(1, R(0x700), 0x77);
  one(1, R(0x708), 1u | (0u << 4) | (4u << 8) | (3u << 16) | (1u << 20) | (2u << 24));
  one(1, R(0x418), 2);
  one(1, LAUNCH, 2u | (1u << 7) | (1u << 8) | (1u << 10));
  submit();
  uint32_t out[6];
  memcpy(out, g_mem + 0x2000, sizeof(out));
  CHECK(out[0] == 0x22 && out[1] == 0x11 && out[2] == 0x77 && out[3] == 0x44 && out[4] == 0x33 && out[5] == 0x77);

  /* A buffer clear: constants alone, one line past the staging one, and no
   * source - OFFSET_IN names nothing. */
  const uint32_t before = 0x5A5A5A5Au, clear = 0xC1EA0000u;
  for (uint32_t i = 0; i <= CLEAR_WORDS; i++) memcpy(g_mem + 0x40000 + i * 4u, &before, 4);
  set_offsets(0, MEM_BASE + 0x40000);
  one(1, R(0x700), clear);
  one(1, R(0x708), 4u /* CONST_A */ | (3u << 16) /* 4 bytes, 1 -> 1 */);
  one(1, R(0x418), CLEAR_WORDS);
  one(1, LAUNCH, 2u | (1u << 7) | (1u << 8) | (1u << 10));
  submit();
  uint32_t cleared = 0, past = 0;
  for (uint32_t i = 0; i < CLEAR_WORDS; i++) cleared += !memcmp(g_mem + 0x40000 + i * 4u, &clear, 4);
  memcpy(&past, g_mem + 0x40000 + CLEAR_WORDS * 4u, 4);
  CHECK(cleared == CLEAR_WORDS && past == before && g_channel.faults == 0);

  /* Two lines longer than the staging one, remapped (swapped halves). */
  for (uint32_t i = 0; i < 2u * LONG_PITCH; i++) g_mem[0x1000 + i] = (uint8_t)(i * 7u ^ (i >> 8));
  set_offsets(MEM_BASE + 0x1000, MEM_BASE + 0x40000);
  const uint32_t lines[4] = {LONG_PITCH, LONG_PITCH, LONG_ELEMENTS, 2};
  inc(1, R(0x410), lines, 4);
  one(1, R(0x708), 1u | (0u << 4) | (1u << 16) | (1u << 20) | (1u << 24)); /* 2 bytes, (B, A) */
  one(1, LAUNCH, 2u | (1u << 7) | (1u << 8) | (1u << 9) | (1u << 10));
  submit();
  uint32_t swapped = 0;
  for (uint32_t y = 0; y < 2u; y++)
    for (uint32_t e = 0; e < LONG_ELEMENTS; e++) {
      const uint8_t *in = g_mem + 0x1000 + y * LONG_PITCH + e * 4u, *out4 = g_mem + 0x40000 + y * LONG_PITCH + e * 4u;
      swapped += !memcmp(out4, in + 2, 2) && !memcmp(out4 + 2, in, 2);
    }
  CHECK(swapped == 2u * LONG_ELEMENTS && g_channel.faults == 0);

  /* An unmapped source is a fault, not a crash. */
  set_offsets(0x10, MEM_BASE);
  one(1, R(0x418), 16);
  one(1, LAUNCH, 2u | (1u << 7) | (1u << 8));
  submit();
  CHECK(g_channel.faults == 1);
}

/* 3D textures, slice by slice: the copy, inline and 2D engines write slice
 * `z` where the texture has it - blocks VOL_D_LOG2 GOBs deep - and the copy
 * engine reads it back out. */
#define VOL (MEM_BASE + 0x30000)
#define VOL_IN (MEM_BASE + 0x2000)
#define VOL_OUT (MEM_BASE + 0x3000)
#define VOL_W 128u /* bytes */
#define VOL_H 16u
#define VOL_SLICES 6u /* past one slab */
#define VOL_H_LOG2 1u
#define VOL_D_LOG2 2u
#define VOL_BLOCK ((VOL_H_LOG2 << 4) | (VOL_D_LOG2 << 8))
static uint64_t volume_offset(uint32_t x, uint32_t y, uint32_t z) {
  const uint64_t slab = (uint64_t)VOL_W * VOL_H << VOL_D_LOG2;
  return (uint64_t)(z % (1u << VOL_D_LOG2)) * (BLOCK_LINEAR_GOB_BYTES << VOL_H_LOG2) + (z >> VOL_D_LOG2) * slab +
         block_linear_offset_d(x, y, VOL_W, VOL_H_LOG2, VOL_D_LOG2);
}
static uint8_t volume_byte(uint32_t x, uint32_t y, uint32_t z) { return (uint8_t)(x + 3u * y + 41u * z + 1u); }

static void test_volume_slices(void) {
  one(3, 0, 0x902D);
  for (uint32_t engine = 0; engine < 3u; engine++) { /* copy, inline, 2D */
    memset(g_mem + (VOL - MEM_BASE), 0, 0x8000);
    for (uint32_t z = 0; z < VOL_SLICES; z++) {
      uint32_t words[VOL_W * VOL_H / 4u];
      uint8_t *bytes = (uint8_t *)words;
      for (uint32_t i = 0; i < sizeof(words); i++) bytes[i] = volume_byte(i % VOL_W, i / VOL_W, z);
      memcpy(g_mem + (VOL_IN - MEM_BASE), words, sizeof(words));
      if (engine == 0) {
        set_offsets(VOL_IN, VOL);
        const uint32_t lines[4] = {VOL_W, 0, VOL_W, VOL_H}, dst[6] = {VOL_BLOCK, VOL_W, VOL_H, VOL_SLICES, z, 0};
        inc(1, R(0x410), lines, 4);
        inc(1, R(0x70C), dst, 6);
        one(1, LAUNCH, 2u | (1u << 7) | (1u << 9));
      } else if (engine == 1) {
        const uint32_t setup[13] = {VOL_W, VOL_H, 0, (uint32_t)VOL, 0, VOL_BLOCK, VOL_W, VOL_H, VOL_SLICES, z, 0, 0, 0};
        inc(2, 0x60, setup, 13); /* ... LAUNCH_DMA, block-linear */
        port(2, 0x6D, words, VOL_W * VOL_H / 4u);
      } else {
        const uint32_t src[10] = {0xD5, 1, 0, 1, 0, VOL_W, VOL_W / 4u, VOL_H, 0, (uint32_t)VOL_IN};
        const uint32_t dst[10] = {0xD5, 0, VOL_BLOCK, VOL_SLICES, z, 0, VOL_W / 4u, VOL_H, 0, (uint32_t)VOL};
        const uint32_t whole[12] = {0, 0, VOL_W / 4u, VOL_H, 0, 1, 0, 1, 0, 0, 0, 0};
        inc(3, R(0x230), src, 10);
        inc(3, R(0x200), dst, 10);
        one(3, R(0x2AC), 3);
        one(3, R(0x88C), 1);
        inc(3, R(0x8B0), whole, 12);
      }
      submit();
    }
    uint32_t right = 0;
    for (uint32_t z = 0; z < VOL_SLICES; z++)
      for (uint32_t y = 0; y < VOL_H; y++)
        for (uint32_t x = 0; x < VOL_W; x++) right += g_mem[(VOL - MEM_BASE) + volume_offset(x, y, z)] == volume_byte(x, y, z);
    if (right != VOL_W * VOL_H * VOL_SLICES) printf("engine %u: %u bytes of the volume right\n", engine, right);
    CHECK(right == VOL_W * VOL_H * VOL_SLICES);
  }
  /* Slice 5, from its row 8 on, back out in rows. */
  set_offsets(VOL, VOL_OUT);
  const uint32_t lines[4] = {0, VOL_W, VOL_W, 8}, src[6] = {VOL_BLOCK, VOL_W, VOL_H, VOL_SLICES, 5, 8u << 16};
  inc(1, R(0x410), lines, 4);
  inc(1, R(0x728), src, 6);
  one(1, LAUNCH, 2u | (1u << 8) | (1u << 9));
  submit();
  uint32_t right = 0;
  for (uint32_t i = 0; i < VOL_W * 8u; i++) right += g_mem[(VOL_OUT - MEM_BASE) + i] == volume_byte(i % VOL_W, 8u + i / VOL_W, 5);
  CHECK(right == VOL_W * 8u && g_channel.faults == 0);
}

/* What a copy can write (gpu_channel_dma_dst_span): lengths count
 * elements of the remapped size - bytes without remapping, not 16-byte
 * worst cases (a 16x span re-uploaded Super Mario Odyssey's render target
 * next to a copy's destination every frame). */
static void test_dma_dst_span(void) {
  Gpu_Channel ch;
  memset(&ch, 0, sizeof(ch));
  ch.dma[R(0x414)] = 0x400; /* pitch out */
  ch.dma[R(0x418)] = 0x100; /* line length */
  ch.dma[R(0x41C)] = 4;     /* lines */
  const uint32_t pitch = 2u | (1u << 7) | (1u << 8) | (1u << 9);
  uint64_t first = 0;
  CHECK(gpu_channel_dma_dst_span(&ch, &k_mem, pitch, &first) == 0x400u * 3u + 0x100u && first == 0);
  ch.dma[R(0x708)] = (1u << 16) | (1u << 20) | (2u << 24); /* 2-byte components, 2 in, 3 out */
  CHECK(gpu_channel_dma_dst_span(&ch, &k_mem, pitch | (1u << 10), &first) == 0x400u * 3u + 0x100u * 6u);
  /* Block-linear destination: the blocks the lines touch - here rows 16 to
   * 19 of a surface four blocks wide, in its third row of one-GOB blocks,
   * from the second block on. */
  const uint32_t block = 2u | (1u << 7) | (1u << 9);
  ch.dma[R(0x710)] = 256; /* width */
  ch.dma[R(0x714)] = 64;  /* height */
  ch.dma[R(0x70C)] = 0;
  ch.dma[R(0x418)] = 128;
  ch.dma[R(0x720)] = 64u | (16u << 16);
  CHECK(gpu_channel_dma_dst_span(&ch, &k_mem, block, &first) == 2u * BLOCK_LINEAR_GOB_BYTES && first == 9u * BLOCK_LINEAR_GOB_BYTES);
  /* All of it. */
  ch.dma[R(0x418)] = 256;
  ch.dma[R(0x41C)] = 64;
  ch.dma[R(0x720)] = 0;
  CHECK(gpu_channel_dma_dst_span(&ch, &k_mem, block, &first) == block_linear_size(256u, 64u, 0u) && first == 0);
}

/* ---- Page kinds (gpu/page_kind.h) ---- */

#define KIND_IMAGE 0x4000u  /* pages of a block-linear kind */
#define KIND_PLAIN 0x8000u  /* kind 0 */
#define KIND_IMAGE_PAGES 2u /* then kind 0 again */
#define PLAIN_LAUNCH 0x18Eu /* what the console's OpenGL driver sends: one line, both sides pitch, four-word release */

/* Where byte `at` of plain memory lies on pages of GOBs, the long way. */
static uint32_t in_gobs(uint32_t at) {
  const uint32_t x = at % 64u, y = at / 64u % 8u;
  return at / 512u * 512u + x / 32u * 256u + y / 2u * 64u + x % 32u / 16u * 32u + y % 2u * 16u + x % 16u;
}

static void kinds_begin(uint32_t kind) {
  gpu_channel_init(&g_channel);
  memset(g_kinds, 0, sizeof(g_kinds));
  for (uint32_t i = 0; i < KIND_IMAGE_PAGES; i++) g_kinds[KIND_IMAGE / KIND_PAGE + i] = kind;
  for (uint32_t i = 0; i < 0x3000u; i++) {
    g_mem[KIND_IMAGE + i] = (uint8_t)(i * 7u + (i >> 8));
    g_mem[KIND_PLAIN + i] = (uint8_t)(i * 11u + (i >> 8) + 3u);
  }
  one(1, 0, 0xB0B5);
  const uint32_t sem[3] = {0, (uint32_t)(MEM_BASE + 0x200), 0x55};
  inc(1, R(0x240), sem, 3);
}

static void plain_copy(uint32_t from, uint32_t to, uint32_t pitch_in, uint32_t pitch_out, uint32_t bytes, uint32_t lines) {
  set_offsets(MEM_BASE + from, MEM_BASE + to);
  const uint32_t shape[4] = {pitch_in, pitch_out, bytes, lines};
  inc(1, R(0x410), shape, 4);
  one(1, LAUNCH, PLAIN_LAUNCH | (lines > 1u ? 1u << 9 : 0u));
  submit();
}

/* An 8x8 white texture as the OpenGL driver of Cassette Beasts makes it:
 * uploaded inline into a block-linear image, then read back as plain bytes,
 * 256 at a time, and used as rows of 64. Rows 4 to 7 came back empty. */
static void test_kind_read_back(void) {
  kinds_begin(PAGE_KIND_GENERIC_16BX2);
  memset(g_mem + KIND_IMAGE, 0, 0x200);
  memset(g_mem + KIND_PLAIN, 0xEE, 0x200);
  one(3, 0, 0xA140);
  const uint64_t image = MEM_BASE + KIND_IMAGE;
  const uint32_t setup[7] = {32, 8, (uint32_t)(image >> 32), (uint32_t)image, 0, 0, 32};
  inc(3, 0x60, setup, 7);
  one(3, 0x6C, 0);
  uint32_t texels[64];
  for (uint32_t i = 0; i < 64u; i++) texels[i] = 0xFF000000u | (i + 1u);
  port(3, 0x6D, texels, 64);
  submit();
  plain_copy(KIND_IMAGE, KIND_PLAIN, 0, 0, 256, 1);
  plain_copy(KIND_IMAGE + 256u, KIND_PLAIN + 256u, 0, 0, 256, 1);
  uint32_t wrong = 0;
  for (uint32_t y = 0; y < 8u; y++) wrong += memcmp(g_mem + KIND_PLAIN + y * 64u, &texels[y * 8u], 32) != 0;
  CHECK(wrong == 0 && g_channel.faults == 0);
}

/* Reads and writes of any start and length, one line and several, against
 * the order counted byte by byte; nothing beside them changes. */
static void test_kind_pieces(void) {
  static const struct {
    uint32_t image, plain, bytes, lines, pitch;
  } k_cases[] = {
      {0, 0, 0x200, 1, 0},      {0, 0, 0x1000, 1, 0},    {0x35, 3, 1, 1, 0},       {0x35, 0, 100, 1, 0},
      {0x1F0, 0, 0x20, 1, 0},   {0x1FF, 5, 0x402, 1, 0}, {0x200, 0x40, 64, 8, 64}, {0x10, 0, 48, 20, 0x90},
      {0x1F00, 0, 0x300, 1, 0}, /* off the image's last page onto a plain one */
  };
  for (uint32_t c = 0; c < sizeof(k_cases) / sizeof(k_cases[0]); c++) {
    for (uint32_t write = 0; write < 2u; write++) {
      static uint8_t before[MEM_BYTES], want[MEM_BYTES];
      kinds_begin(PAGE_KIND_GENERIC_16BX2);
      const uint32_t image = k_cases[c].image, plain = k_cases[c].plain, bytes = k_cases[c].bytes, pitch = k_cases[c].pitch;
      memcpy(before, g_mem, sizeof(before));
      memcpy(want, g_mem, sizeof(want));
      for (uint32_t y = 0; y < k_cases[c].lines; y++) {
        for (uint32_t x = 0; x < bytes; x++) {
          const uint32_t at = image + y * pitch + x, p = KIND_PLAIN + plain + y * pitch + x;
          const uint32_t i = KIND_IMAGE + (at < KIND_IMAGE_PAGES * KIND_PAGE ? in_gobs(at) : at);
          if (write) want[i] = before[p];
          else want[p] = before[i];
        }
      }
      if (write) plain_copy(KIND_PLAIN + plain, KIND_IMAGE + image, pitch, pitch, bytes, k_cases[c].lines);
      else plain_copy(KIND_IMAGE + image, KIND_PLAIN + plain, pitch, pitch, bytes, k_cases[c].lines);
      const bool same = memcmp(g_mem + KIND_IMAGE, want + KIND_IMAGE, KIND_PLAIN + 0x3000u - KIND_IMAGE) == 0;
      if (!same) printf("[gpu_channel_test] page kinds: case %u, %s\n", c, write ? "write" : "read");
      CHECK(same && g_channel.faults == 0);
    }
  }
}

/* Plain pages: bytes as they lie, and one look at the kind for each side
 * of a copy however many lines it has. A kind no list names is plain too. */
static void test_kind_plain(void) {
  static const uint32_t k_plain[3] = {PAGE_KIND_PITCH, PAGE_KIND_PITCH_NO_SWIZZLE, 0xCAu};
  for (uint32_t i = 0; i < 3u; i++) {
    kinds_begin(k_plain[i]);
    const uint32_t gaps = log_gap_hits(LOG_GAP_PAGE_KIND);
    g_kind_asks = 0;
    plain_copy(KIND_IMAGE, KIND_PLAIN, 64, 64, 64, 32);
    CHECK(memcmp(g_mem + KIND_IMAGE, g_mem + KIND_PLAIN, 64u * 32u) == 0);
    CHECK(g_kind_asks == 2u);
    CHECK((log_gap_hits(LOG_GAP_PAGE_KIND) != gaps) == (k_plain[i] == 0xCAu));
  }
}

/* A copy between block-linear layouts says itself where the bytes lie: the
 * kind of the pages changes nothing. */
static void test_kind_block_to_block(void) {
  kinds_begin(PAGE_KIND_GENERIC_16BX2);
  uint8_t want[0x400];
  memcpy(want, g_mem + KIND_IMAGE, sizeof(want));
  g_kinds[KIND_PLAIN / KIND_PAGE] = 0xDBu; /* C32_2CRA */
  const uint32_t surface[5] = {1u << 4, 64, 16, 1, 0};
  inc(1, R(0x70C), surface, 5);
  inc(1, R(0x728), surface, 5);
  one(1, R(0x720), 0);
  one(1, R(0x73C), 0);
  set_offsets(MEM_BASE + KIND_IMAGE, MEM_BASE + KIND_PLAIN);
  const uint32_t shape[4] = {0, 0, 64, 16};
  inc(1, R(0x410), shape, 4);
  g_kind_asks = 0;
  one(1, LAUNCH, 2u | (1u << 9));
  submit();
  CHECK(memcmp(g_mem + KIND_PLAIN, want, sizeof(want)) == 0 && g_channel.faults == 0 && g_kind_asks == 0);
}

/* An inline upload of plain bytes, lines cut by a GOB's end among them. */
static void test_kind_inline(void) {
  static uint8_t want[MEM_BYTES];
  kinds_begin(PAGE_KIND_GENERIC_16BX2);
  memcpy(want, g_mem, sizeof(want));
  const uint32_t at = 0x1E8u, bytes = 40u, lines = 3u, pitch = 0x50u;
  uint32_t words[30];
  for (uint32_t i = 0; i < 30u; i++) words[i] = 0xA1B2C300u + i * 0x01010101u;
  for (uint32_t i = 0; i < bytes * lines; i++)
    want[KIND_IMAGE + in_gobs(at + i / bytes * pitch + i % bytes)] = (uint8_t)(words[i / 4u] >> (8u * (i % 4u)));
  one(3, 0, 0xA140);
  const uint64_t to = MEM_BASE + KIND_IMAGE + at;
  const uint32_t setup[5] = {bytes, lines, (uint32_t)(to >> 32), (uint32_t)to, pitch};
  inc(3, 0x60, setup, 5);
  one(3, 0x6C, 1);
  port(3, 0x6D, words, 30);
  submit();
  CHECK(memcmp(g_mem + KIND_IMAGE, want + KIND_IMAGE, 0x2000) == 0 && g_channel.faults == 0);
}

/* What a copy may have changed: whole GOBs on such pages. */
static void test_kind_span(void) {
  kinds_begin(PAGE_KIND_GENERIC_16BX2);
  static Gpu_Channel ch;
  memset(&ch, 0, sizeof(ch));
  const uint64_t to = MEM_BASE + KIND_IMAGE + 0x3F8u;
  ch.dma[R(0x408)] = (uint32_t)(to >> 32);
  ch.dma[R(0x40C)] = (uint32_t)to;
  ch.dma[R(0x418)] = 0x10;
  uint64_t first = 0;
  CHECK(gpu_channel_dma_dst_span(&ch, &k_mem, PLAIN_LAUNCH, &first) == 0x400u && first == MEM_BASE + KIND_IMAGE + 0x200u);
  g_pb_len = 0;
}

/* Lines on both sides of memory that is not mapped: each goes by its own
 * page. Plain bytes that such pages take are said, and only those. */
static void test_kind_gap(void) {
  for (uint32_t flipped = 0; flipped < 2u; flipped++) {
    for (uint32_t write = 0; write < 2u; write++) {
      kinds_begin(PAGE_KIND_PITCH);
      g_kinds[KIND_IMAGE / KIND_PAGE] = flipped ? PAGE_KIND_GENERIC_16BX2 : PAGE_KIND_PITCH;
      g_kinds[KIND_IMAGE / KIND_PAGE + 1u] = KIND_NOT_MAPPED;
      g_kinds[KIND_IMAGE / KIND_PAGE + 2u] = flipped ? PAGE_KIND_PITCH : PAGE_KIND_GENERIC_16BX2;
      static uint8_t before[MEM_BYTES];
      memcpy(before, g_mem, sizeof(before));
      const uint32_t said = log_gap_hits(LOG_GAP_PAGE_KIND_WRITE), pitch = 2u * KIND_PAGE;
      if (write) plain_copy(KIND_PLAIN, KIND_IMAGE, pitch, pitch, 256, 2);
      else plain_copy(KIND_IMAGE, KIND_PLAIN, pitch, pitch, 256, 2);
      uint32_t right = 0;
      for (uint32_t y = 0; y < 2u; y++)
        for (uint32_t x = 0; x < 256u; x++) {
          const uint32_t image = KIND_IMAGE + y * pitch + (y != flipped ? in_gobs(x) : x), plain = KIND_PLAIN + y * pitch + x;
          right += write ? g_mem[image] == before[plain] : g_mem[plain] == before[image];
        }
      CHECK(right == 512u && g_channel.faults == 0);
      CHECK((log_gap_hits(LOG_GAP_PAGE_KIND_WRITE) != said) == (write != 0));
    }
  }
}

static void test_page_kinds(void) {
  uint32_t block = 0, unknown = 0;
  for (uint32_t kind = 0; kind < 0x100u; kind++) {
    block += page_kind_order(kind) == PAGE_ORDER_GOB;
    unknown += page_kind_order(kind) == PAGE_ORDER_UNKNOWN;
  }
  CHECK(block == 228u && unknown == 26u);
  /* Those Cassette Beasts maps, and what surrounds the lists. */
  CHECK(page_kind_order(0x01u) == PAGE_ORDER_GOB && page_kind_order(0x51u) == PAGE_ORDER_GOB && page_kind_order(0xDBu) == PAGE_ORDER_GOB);
  CHECK(page_kind_order(0xE9u) == PAGE_ORDER_GOB && page_kind_order(0xFEu) == PAGE_ORDER_GOB);
  CHECK(page_kind_order(0xCBu) == PAGE_ORDER_UNKNOWN && page_kind_order(0xFFu) == PAGE_ORDER_UNKNOWN);
  CHECK(page_kind_order(0x100u) == PAGE_ORDER_UNKNOWN && page_kind_order(PAGE_KIND_DEFAULT) == PAGE_ORDER_UNKNOWN);
  test_kind_read_back();
  test_kind_pieces();
  test_kind_plain();
  test_kind_block_to_block();
  test_kind_inline();
  test_kind_span();
  test_kind_gap();
  memset(g_kinds, 0, sizeof(g_kinds));
}

#define FRAME_REPORTS 1000u    /* occlusion queries and fences in a busy frame */
#define FRAME_GPU_NS 100000u   /* 0.1 ms */
static void test_3d_sync(void) {
  /* deko3d's fence signal: SYNCPT_ACTION increment, then a one-word
   * REPORT_SEMAPHORE release; plus a four-word counter report. */
  one(2, 0xB2, 3u | (1u << 16));
  const uint32_t report[4] = {0, (uint32_t)(MEM_BASE + 0x300), 0x77, 0u | (1u << 28)};
  inc(2, 0x6C0, report, 4);
  memset(g_mem + 0x310, 0xAA, 16);
  const uint32_t counter[4] = {0, (uint32_t)(MEM_BASE + 0x310), 0x99, 2u};
  inc(2, 0x6C0, counter, 4);
  /* Two ZPASS_PIXEL_CNT64 reports (occlusion query begin, end): the
   * count grows, so the query passes. */
  const uint32_t zpass[4] = {0, (uint32_t)(MEM_BASE + 0x320), 0, 2u | (0x15u << 23)};
  inc(2, 0x6C0, zpass, 4);
  const uint32_t zpass2[4] = {0, (uint32_t)(MEM_BASE + 0x330), 0, 2u | (0x15u << 23)};
  inc(2, 0x6C0, zpass2, 4);
  const uint64_t ignored = g_channel.ignored_methods;
  one(2, 0x35E, 1); /* a draw-state register: kept, otherwise ignored */
  submit();
  uint32_t v[4];
  memcpy(v, g_mem + 0x300, 4);
  CHECK(v[0] == 0x77 && g_syncpoint_increments[3] == 1);
  memcpy(v, g_mem + 0x310, sizeof(v));
  CHECK(v[0] == 0 && v[1] == 0 && (v[2] | v[3]) != 0); /* counter NONE reads 0; a timestamp */
  uint64_t begin = 0, end = 0, t_begin = 0, t_end = 0;
  memcpy(&begin, g_mem + 0x320, 8);
  memcpy(&t_begin, g_mem + 0x328, 8);
  memcpy(&end, g_mem + 0x330, 8);
  memcpy(&t_end, g_mem + 0x338, 8);
  CHECK(end > begin && t_end > t_begin);
  /* GPU time as a game measures it: a frame of reports must stay far below
   * a frame, or a title that scales its picture by it draws a small one. */
  CHECK((t_end - t_begin) * FRAME_REPORTS < FRAME_GPU_NS);
  CHECK(g_channel.engine3d[0x35E] == 1 && g_channel.ignored_methods > ignored);
}

/* Every engine stamps its four-word releases with one GPU clock: a game may
 * start a pair with one engine and end it with another (Pokemon Scarlet: a
 * host semaphore, then a 3D report). A stamp left at 0 made its GPU time
 * the whole session's, and its picture 832x467 after half an hour. */
#define STAMPS (MEM_BASE + 0x400)
#define STAMP_BYTES 16u
#define STAMP_ENGINES 4u
#define PAYLOAD 0xBEEFu
static void test_release_timestamps(void) {
  memset(g_mem + 0x400, 0xAA, (STAMP_ENGINES + 1u) * STAMP_BYTES);
  const uint32_t host[3] = {0, (uint32_t)STAMPS, PAYLOAD};
  inc(0, 4, host, 3);
  one(0, 7, 2u); /* release, 16 bytes */
  const uint32_t counter[4] = {0, (uint32_t)(STAMPS + STAMP_BYTES), 0, 2u};
  inc(2, 0x6C0, counter, 4);
  const uint32_t copy[3] = {0, (uint32_t)(STAMPS + 2u * STAMP_BYTES), PAYLOAD};
  inc(1, R(0x240), copy, 3);
  one(1, LAUNCH, 2u << 3); /* no transfer, a four-word semaphore */
  one(3, 0, GPU_CLASS_COMPUTE);
  const uint32_t compute[4] = {0, (uint32_t)(STAMPS + 3u * STAMP_BYTES), PAYLOAD, 0};
  inc(3, R(0x1b00), compute, 4);
  submit();
  uint64_t last = 0;
  for (uint32_t i = 0; i < STAMP_ENGINES; i++) {
    uint32_t v[2];
    uint64_t t;
    memcpy(v, g_mem + 0x400 + i * STAMP_BYTES, sizeof(v));
    memcpy(&t, g_mem + 0x400 + i * STAMP_BYTES + 8, sizeof(t));
    CHECK(v[0] == (i == 1 ? 0 : PAYLOAD) && v[1] == 0);
    CHECK(t > last && t - last < FRAME_GPU_NS / FRAME_REPORTS + (i == 0 ? t : 0));
    last = t;
  }
  uint32_t past;
  memcpy(&past, g_mem + 0x400 + STAMP_ENGINES * STAMP_BYTES, sizeof(past));
  CHECK(past == 0xAAAAAAAAu);
  /* One word: the payload alone. */
  const uint32_t word[4] = {0, (uint32_t)(STAMPS + STAMP_ENGINES * STAMP_BYTES), PAYLOAD, 1u << 28};
  inc(3, R(0x1b00), word, 4);
  submit();
  uint32_t w[2];
  memcpy(w, g_mem + 0x400 + STAMP_ENGINES * STAMP_BYTES, sizeof(w));
  CHECK(w[0] == PAYLOAD && w[1] == 0xAAAAAAAAu);
}

/* Conditional rendering (SET_RENDER_ENABLE_A/B/C): a clear and a draw run
 * while the mode allows them and are dropped otherwise; RENDER_IF_NOT_EQUAL
 * and RENDER_IF_EQUAL compare the payloads of the two semaphores (16 bytes
 * apart) at the address, as NVN does around its pass-begin clears. */
static void test_conditional_render(void) {
  const uint64_t cond = MEM_BASE + 0x400;
  const uint64_t a = 5, b = 5;
  memcpy(g_mem + 0x400, &a, 8);
  memcpy(g_mem + 0x410, &b, 8);
  const uint32_t enable[3] = {(uint32_t)(cond >> 32), (uint32_t)cond, 4u /* RENDER_IF_NOT_EQUAL */};
  const uint64_t skips = g_channel.conditional_skips;
  one(2, 0x674, 0x3Cu);
  submit();
  CHECK(g_channel.conditional_skips == skips); /* rendering is on at power-on, before any SET_RENDER_ENABLE */
  inc(2, 0x554, enable, 3);
  one(2, 0x674, 0x3Cu); /* CLEAR_SURFACE */
  one(2, 0x35E, 3);     /* DRAW_VERTEX_ARRAY */
  submit();
  CHECK(g_channel.conditional_skips == skips + 2); /* equal payloads drop the clear and the draw under NOT_EQUAL */
  one(2, 0x556, 3u); /* RENDER_IF_EQUAL */
  one(2, 0x674, 0x3Cu);
  submit();
  CHECK(g_channel.conditional_skips == skips + 2); /* equal payloads let RENDER_IF_EQUAL run */
  const uint64_t c = 6;
  memcpy(g_mem + 0x410, &c, 8);
  one(2, 0x556, 4u);
  one(2, 0x674, 0x3Cu);
  submit();
  CHECK(g_channel.conditional_skips == skips + 2); /* different payloads let RENDER_IF_NOT_EQUAL run */
  one(2, 0x556, 0u); /* FALSE */
  one(2, 0x35E, 3);
  one(2, 0x556, 1u); /* TRUE */
  one(2, 0x35E, 3);
  submit();
  CHECK(g_channel.conditional_skips == skips + 3); /* FALSE drops, TRUE runs */
}

/* The textured rectangle: its last word draws it, the eleven before are
 * only stored, and conditional rendering drops it as it does a draw. */
static void test_rectangle_method(void) {
  uint32_t words[12];
  for (uint32_t i = 0; i < 12u; i++) words[i] = 0x100u + i;
  const uint64_t draws = g_channel.draws, skips = g_channel.conditional_skips;
  one(2, 0x556, 1u); /* RENDER_ENABLE: TRUE */
  inc(2, 0x420, words, 11);
  submit();
  CHECK(g_channel.draws == draws);
  one(2, 0x42b, words[11]);
  submit();
  CHECK(g_channel.draws == draws + 1u && g_channel.conditional_skips == skips);
  CHECK(g_channel.engine3d[0x420] == words[0] && g_channel.engine3d[0x42b] == words[11]);
  one(2, 0x556, 0u); /* FALSE */
  inc(2, 0x420, words, 12);
  one(2, 0x556, 1u);
  submit();
  CHECK(g_channel.conditional_skips == skips + 1u);
}

/* MME instruction encoders (Fermi macro ISA field layout). */
static uint32_t mme_alu(uint32_t assign, uint32_t dst, uint32_t a, uint32_t b, uint32_t alu, bool end) {
  return 0u | (assign << 4) | ((uint32_t)end << 7) | (dst << 8) | (a << 11) | (b << 14) | (alu << 17);
}
static uint32_t mme_addi(uint32_t assign, uint32_t dst, uint32_t a, int32_t imm, bool end) {
  return 1u | (assign << 4) | ((uint32_t)end << 7) | (dst << 8) | (a << 11) | (((uint32_t)imm & 0x3FFFFu) << 14);
}
static uint32_t mme_branch(uint32_t a, bool not_zero, bool no_delay, int32_t offset, bool end) {
  return 7u | ((uint32_t)not_zero << 4) | ((uint32_t)no_delay << 5) | ((uint32_t)end << 7) | (a << 11) |
         (((uint32_t)offset & 0x3FFFFu) << 14);
}
static uint32_t mme_state(uint32_t assign, uint32_t dst, uint32_t a, int32_t imm) {
  return 5u | (assign << 4) | (dst << 8) | (a << 11) | (((uint32_t)imm & 0x3FFFFu) << 14);
}

/* A macro that sums its parameters (count in r1) into SET_MME_SHADOW_SCRATCH(0)
 * via the method port, and one that loops emitting an incrementing method. */
static void test_mme(void) {
  /* macro 0 at ip 0:
   *   0: r2 = 0                     (move)
   *   1: r3 = fetch                 loop: next param
   *   2: r2 = r2 + r3               (alu add, move)
   *   3: r1 = r1 + -1               (addi, move)
   *   4: branch r1 != 0 -> -3 (to 1), delayed
   *   5: (delay slot) r4 = r4 + 1   counts iterations
   *   6: set method = 0xD00 (scratch 0): r5 = 0 + 0xD00, move+set method
   *   7: send r2 (move+send), exit
   *   8: send r4 (exit delay slot: emits to scratch 1)                    */
  const uint32_t macro0[] = {
      mme_addi(1, 2, 0, 0, false),
      mme_alu(0, 3, 0, 0, 0, false),
      mme_alu(1, 2, 2, 3, 0, false),
      mme_addi(1, 1, 1, -1, false),
      mme_branch(1, true, false, -3, false),
      mme_addi(1, 4, 4, 1, false),
      mme_addi(2, 5, 0, 0xD00 | (1 << 12), false),
      mme_alu(4, 0, 2, 0, 0, true),
      mme_alu(4, 0, 4, 0, 0, false),
  };
  /* macro 1 at ip 16: reads register 0xD00 via STATE and writes it + 1 to 0xD02. */
  const uint32_t macro1[] = {
      mme_addi(2, 6, 0, 0xD02, false),
      mme_state(1, 7, 0, 0xD00),
      mme_addi(4, 0, 7, 1, true),
      mme_alu(1, 0, 0, 0, 0, false),
  };
  one(2, 0x45, 0);                                       /* instruction RAM pointer */
  port(2, 0x46, macro0, sizeof(macro0) / 4);
  one(2, 0x45, 16);
  port(2, 0x46, macro1, sizeof(macro1) / 4);
  one(2, 0x47, 0);                                       /* start address RAM */
  const uint32_t starts[2] = {0, 16};
  port(2, 0x48, starts, 2);
  /* CALL_MME_MACRO(0) with count 4, then CALL_MME_DATA(0) x4 (increment-once header). */
  g_pb[g_pb_len++] = (5u << 29) | (5u << 16) | (2u << 13) | 0xE00;
  const uint32_t params[5] = {4, 10, 20, 30, 40};
  for (int i = 0; i < 5; i++) g_pb[g_pb_len++] = params[i];
  one(2, 0xE02, 0);                                      /* CALL_MME_MACRO(1): ends macro 0's data */
  submit();                                              /* end of submission runs macro 1 */
  CHECK(g_channel.engine3d[0xD00] == 100 && g_channel.engine3d[0xD01] == 4);
  CHECK(g_channel.engine3d[0xD02] == 101 && g_channel.mme_runs == 2 && g_channel.mme_faults == 0);

  /* The same call cut by nvdrv after half its data: it runs once, whole. */
  const uint32_t cut_call[6] = {(5u << 29) | (5u << 16) | (2u << 13) | 0xE00, 4, 1, 2, 3, 5};
  memcpy(g_mem + (PB_VA - MEM_BASE), cut_call, sizeof(cut_call));
  const uint64_t halves[2] = {PB_VA | (3ull << 42), (PB_VA + 12u) | (3ull << 42)};
  gpu_channel_submit_words(&g_channel, &k_mem, halves, 1, NULL, true);
  CHECK(g_channel.mme_runs == 2);
  gpu_channel_submit_words(&g_channel, &k_mem, halves + 1, 1, NULL, false);
  CHECK(g_channel.mme_runs == 3 && g_channel.engine3d[0xD00] == 11 && g_channel.engine3d[0xD01] == 4);

  /* A counted fill loop whose exit-flagged send sits in a taken branch's
   * delay slot (deko3d's FillRegisters): every iteration must send.
   *   0: maddr = r1; r2 = fetch      (count)
   *   1: r3 = fetch                  (value)
   *   2: r2 = r2 - 1                 loop:
   *   3: branch r2 != 0 -> 2, delayed
   *   4: send r3, exit               (delay slot)
   *   5: nop                         (exit delay slot)          */
  const uint32_t fill[] = {
      mme_addi(5, 2, 1, 0, false),
      mme_alu(0, 3, 0, 0, 0, false),
      mme_addi(1, 2, 2, -1, false),
      mme_branch(2, true, false, -1, false),
      mme_alu(4, 0, 3, 0, 0, true),
      mme_alu(1, 0, 0, 0, 0, false),
  };
  one(2, 0x45, 48);
  port(2, 0x46, fill, sizeof(fill) / 4);
  one(2, 0x47, 3);
  one(2, 0x48, 48);
  g_pb[g_pb_len++] = (5u << 29) | (3u << 16) | (2u << 13) | 0xE06; /* CALL_MME_MACRO(3) + 2 data words */
  const uint32_t fill_params[3] = {0xD10u | (1u << 12), 4, 7};
  for (int i = 0; i < 3; i++) g_pb[g_pb_len++] = fill_params[i];
  submit();
  CHECK(g_channel.engine3d[0xD10] == 7 && g_channel.engine3d[0xD13] == 7 && g_channel.engine3d[0xD14] == 0);

  /* A call ends at a method for the host or another engine too: a macro that
   * releases a semaphore (address, payload, operation: its parameters) runs
   * before the host's release to the same word and before a copy of it. */
  const uint32_t release[] = {
      mme_addi(2, 6, 0, 0x6C0 | (1 << 12), false),
      mme_alu(4, 0, 1, 0, 0, false),
      mme_alu(0, 2, 0, 0, 0, false),
      mme_alu(4, 0, 2, 0, 0, false),
      mme_alu(0, 2, 0, 0, 0, false),
      mme_alu(4, 0, 2, 0, 0, false),
      mme_alu(0, 2, 0, 0, 0, false),
      mme_alu(4, 0, 2, 0, 0, true),
      mme_alu(1, 0, 0, 0, 0, false),
  };
  one(2, 0x45, 64);
  port(2, 0x46, release, sizeof(release) / 4);
  one(2, 0x47, 4);
  one(2, 0x48, 64);
  submit();
  const uint32_t call[4] = {0, (uint32_t)(MEM_BASE + 0x700), 0x1111, 1u << 28};
  for (int copy = 0; copy < 2; copy++) {
    memset(g_mem + 0x700, 0, 0x20);
    if (copy) {
      one(1, 0, 0xB0B5);
      set_offsets(MEM_BASE + 0x700, MEM_BASE + 0x710);
      one(1, R(0x418), 4);
    }
    g_pb[g_pb_len++] = header(5, 2, 0xE08, 4); /* CALL_MME_MACRO(4) + 3 data words */
    for (int i = 0; i < 4; i++) g_pb[g_pb_len++] = call[i];
    const uint32_t host[3] = {0, (uint32_t)(MEM_BASE + 0x700), 0x2222};
    if (copy) {
      one(1, LAUNCH, 2u | (1u << 7) | (1u << 8));
    } else {
      inc(0, 4, host, 3);
      one(0, 7, 2u | (1u << 24));
    }
    submit();
    uint32_t word;
    memcpy(&word, g_mem + (copy ? 0x710 : 0x700), sizeof(word));
    CHECK(word == (copy ? 0x1111u : 0x2222u));
  }

  /* The shadow RAM: a macro turns the scissor off for its own work without
   * the shadow seeing it, then replays it - the value sent is not used. What
   * the pushbuffer wrote while methods were tracked is what comes back; the
   * 0xD18 it writes in between shows the scissor was off there. */
  const uint32_t restore[] = {
      mme_addi(2, 6, 0, 0x49, false),  mme_addi(4, 0, 0, 2, false), /* passthrough */
      mme_addi(2, 6, 0, 0x380, false), mme_addi(4, 0, 0, 0, false),
      mme_addi(2, 6, 0, 0xD18, false), mme_state(4, 0, 0, 0x380),
      mme_addi(2, 6, 0, 0x49, false),  mme_addi(4, 0, 0, 3, false), /* replay */
      mme_addi(2, 6, 0, 0x380, false), mme_addi(4, 0, 0, 0, false),
      mme_addi(2, 6, 0, 0x381, false), mme_addi(4, 0, 0, 0x55, false),
      mme_addi(2, 6, 0, 0x49, false),  mme_addi(4, 0, 0, 1, true), /* track again */
      mme_addi(1, 0, 0, 0, false),
  };
  one(2, 0x45, 96);
  port(2, 0x46, restore, sizeof(restore) / 4);
  one(2, 0x47, 5);
  one(2, 0x48, 96);
  one(2, 0x380, 1);
  one(2, 0x381, 0x46000A0);
  one(2, 0xD18, 9);
  one(2, 0xE0A, 0); /* CALL_MME_MACRO(5) */
  submit();
  CHECK(g_channel.engine3d[0x380] == 1 && g_channel.engine3d[0x381] == 0x46000A0 && g_channel.engine3d[0xD18] == 0);
  one(2, 0x381, 0x1234); /* tracked: the next replay's value */
  one(2, 0xE0A, 0);
  submit();
  CHECK(g_channel.engine3d[0x380] == 1 && g_channel.engine3d[0x381] == 0x1234);
  /* The viewport transform, on since power-on, comes back on: Super Mario
   * Odyssey's clear macro turns it off for its own clear. */
  const uint32_t transform[] = {
      mme_addi(2, 6, 0, 0x49, false),  mme_addi(4, 0, 0, 2, false), /* passthrough */
      mme_addi(2, 6, 0, 0x64B, false), mme_addi(4, 0, 0, 0, false),
      mme_addi(2, 6, 0, 0xD18, false), mme_state(4, 0, 0, 0x64B),
      mme_addi(2, 6, 0, 0x49, false),  mme_addi(4, 0, 0, 3, false), /* replay */
      mme_addi(2, 6, 0, 0x64B, false), mme_addi(4, 0, 0, 0, false),
      mme_addi(2, 6, 0, 0x49, false),  mme_addi(4, 0, 0, 1, true), /* track again */
      mme_addi(1, 0, 0, 0, false),
  };
  one(2, 0x45, 128);
  port(2, 0x46, transform, sizeof(transform) / 4);
  one(2, 0x47, 6);
  one(2, 0x48, 128);
  one(2, 0xD18, 9);
  one(2, 0xE0C, 0); /* CALL_MME_MACRO(6) */
  submit();
  CHECK(g_channel.engine3d[0xD18] == 0 && g_channel.engine3d[0x64B] == 1);
  /* A register nothing has written replays its power-on value. */
  one(2, 0x49, 3);
  one(2, 0x286, 0);
  one(2, 0x49, 0);
  submit();
  CHECK(g_channel.engine3d[0x286] == 0x6420u);

  /* A runaway macro (branch to itself, no exit) is cut off and counted. */
  const uint32_t spin[] = {mme_branch(0, false, true, 0, false)};
  one(2, 0x45, 32);
  port(2, 0x46, spin, 1);
  one(2, 0x47, 2);
  one(2, 0x48, 32);
  one(2, 0xE04, 0);
  submit();
  CHECK(g_channel.mme_faults == 1);

  /* Constant buffer upload: selector (size, address), offset, data. */
  const uint32_t cb[4] = {0x100, 0, (uint32_t)(MEM_BASE + 0x800), 8};
  inc(2, 0x8E0, cb, 4);
  const uint32_t words[3] = {0x11111111, 0x22222222, 0x33333333};
  g_pb[g_pb_len++] = header(3, 2, 0x8E4, 3); /* non-incrementing: offset advances itself */
  for (int i = 0; i < 3; i++) g_pb[g_pb_len++] = words[i];
  g_writes = 0;
  submit();
  uint32_t got[3];
  memcpy(got, g_mem + 0x808, sizeof(got));
  CHECK(got[0] == 0x11111111 && got[1] == 0x22222222 && got[2] == 0x33333333 && g_channel.engine3d[0x8E3] == 20);
  CHECK(g_writes == 1); /* consecutive words: one write */

  /* The words are in memory before any other method runs (a copy in the
   * same submission reads them); a jump in the offset starts another
   * write. */
  one(1, 0, 0xB0B5);
  one(2, 0x8E3, 0x40);
  const uint32_t more[2] = {0x44444444, 0x55555555};
  port(2, 0x8E4, more, 2);
  set_offsets(MEM_BASE + 0x840, MEM_BASE + 0x900);
  one(1, R(0x418), 8);
  one(1, LAUNCH, 2u | (1u << 7) | (1u << 8));
  one(2, 0x8E3, 0x10);
  port(2, 0x8E4, words, 1);
  one(2, 0x8E3, 0x20);
  port(2, 0x8E4, words + 1, 1);
  g_writes = 0;
  submit();
  memcpy(got, g_mem + 0x900, 2u * sizeof(got[0]));
  CHECK(got[0] == 0x44444444 && got[1] == 0x55555555);
  memcpy(got, g_mem + 0x810, sizeof(got[0]));
  memcpy(got + 1, g_mem + 0x820, sizeof(got[0]));
  CHECK(got[0] == 0x11111111 && got[1] == 0x22222222);
  CHECK(g_writes == 4); /* the pair, the copy, then each lone word */
}


/* Inline-to-memory (3D class methods 0x60-0x6D, and the I2M class):
 * LAUNCH_DMA then LOAD_INLINE_DATA words land in pitch and block-linear
 * destinations; the pipeline bind groups power up per stage. */
static void test_inline_to_memory(void) {
  gpu_channel_init(&g_channel);
  CHECK(g_channel.engine3d[0x804 + 16u * 5u] == 4u && g_channel.engine3d[0x804 + 16u * 1u] == 0u);
  /* SET_PIPELINE_SHADER power-on: each slot's type, the vertex and the
   * pixel stage enabled - NVN never writes slot 1's control word. */
  CHECK(g_channel.engine3d[0x800 + 16u * 1u] == 0x11u && g_channel.engine3d[0x800 + 16u * 5u] == 0x51u);
  CHECK(g_channel.engine3d[0x800] == 0x00u);
  /* Colour writes are on for the first target: Sonic Mania and Baba Is You
   * never write a mask, and every one of their draws was dropped. */
  CHECK(g_channel.engine3d[0x680] == 0x1111u && g_channel.shadow3d[0x680] == 0x1111u);
  for (uint32_t i = 1; i < 8u; i++) CHECK(g_channel.engine3d[0x680 + i] == 0);
  /* What else the renderer reads and a game need not write: no test passes
   * or fails by accident, blending is source ONE, destination ZERO. */
  static const uint32_t k_power_on[][2] = {
      {0x200, 0},           {0x202, 0x400},       {0x203, 0x300},       {0x204, 0xcf},        {0x205, 0x40},
      {0x206, 1},           {0x207, 0},           {0x214, 0},           {0x272, 0x400},       {0x276, 1},
      {0x3f8, 0},           {0x3fa, 0x14},        {0x3fb, 0x40},        {0x43e, 0x1010},      {0x48a, 0x400},
      {0x48b, 0x300},       {0x48c, 0x10001},     {0x54e, 1},           {0x644, 0x290},       {0x64b, 1},
      {0x64f, 0x2c1c},
      {0x35b, 0xffff0000u}, {0x35c, 0xffff0000u}, {0x380, 0},           {0x381, 0xffff0000u}, {0x3bd, 0xffff0000u},
      {0x3be, 0xffff0000u}, {0x3eb, 1},           {0x458, 0x25e00040u}, {0x477, 0x25e00040u}, {0x478, 0},
      {0x487, 0x0fac6881u}, {0x4c3, 1},           {0x4c5, 1},           {0x4d0, 1},           {0x4d1, 2},
      {0x4d2, 1},           {0x4d3, 1},           {0x4d4, 2},           {0x4d6, 1},           {0x4e1, 1},
      {0x4e4, 1},           {0x4e5, 0},           {0x566, 1},           {0x569, 1},           {0x5f6, 2},           {0x647, 0x900},
      {0x648, 0x405},       {0x780, 1},           {0x782, 2},           {0x783, 1},           {0x785, 2},
      {0x786, 1},           {0x787, 0},           {0x7be, 1}};
  for (uint32_t i = 0; i < sizeof(k_power_on) / sizeof(k_power_on[0]); i++)
    CHECK(g_channel.engine3d[k_power_on[i][0]] == k_power_on[i][1]);
  one(2, 0, 0xB197);
  /* Pitch: 2 lines of 6 bytes, pitch 0x40, at MEM_BASE + 0x2000. */
  const uint64_t dst = MEM_BASE + 0x2000u;
  memset(g_mem + 0x2000, 0xEE, 0x100);
  const uint32_t setup[5] = {6, 2, (uint32_t)(dst >> 32), (uint32_t)dst, 0x40};
  inc(2, 0x60, setup, 5);
  one(2, 0x6C, 1); /* LAUNCH_DMA: pitch destination */
  const uint32_t data[3] = {0x04030201u, 0x08070605u, 0x0C0B0A09u};
  port(2, 0x6D, data, 3);
  submit();
  CHECK(memcmp(g_mem + 0x2000, "\x01\x02\x03\x04\x05\x06", 6) == 0 && g_mem[0x2006] == 0xEE);
  CHECK(memcmp(g_mem + 0x2040, "\x07\x08\x09\x0A\x0B\x0C", 6) == 0);
  CHECK(g_channel.i2m_uploads == 1);
  /* Block linear through the I2M class: 64-byte rows, 2 rows at y=0. */
  one(3, 0, 0xA140);
  memset(g_mem + 0x3000, 0, 0x800);
  const uint64_t bl = MEM_BASE + 0x3000u;
  const uint32_t bl_setup[7] = {64, 2, (uint32_t)(bl >> 32), (uint32_t)bl, 0, 0 /* block: 1 GOB */, 64 /* width bytes */};
  inc(3, 0x60, bl_setup, 7);
  one(3, 0x6C, 0); /* block-linear destination */
  uint32_t words[32];
  for (uint32_t i = 0; i < 32u; i++) words[i] = 0x01010101u * (i + 1u);
  port(3, 0x6D, words, 32);
  submit();
  /* Row 1, byte 0 lives at the GOB's (x=0, y=1) slot. */
  CHECK(g_mem[0x3000 + block_linear_offset(0, 0, 64, 0)] == 1);
  CHECK(g_mem[0x3000 + block_linear_offset(0, 1, 64, 0)] == 17);
  CHECK(g_mem[0x3000 + block_linear_offset(63, 1, 64, 0)] == 32);
}

/* Lines longer than the 64 KiB staging one: every byte lands, in rows and
 * tiled, and the lines' padding stays. */
#define I2M_LONG_BYTES 0x18006u /* 98,310: no whole number of words or blocks */
#define I2M_LONG_PITCH 0x18040u
#define I2M_LONG_LINES 2u
static uint8_t i2m_long_byte(uint32_t i) { return (uint8_t)(i * 7u ^ (i >> 8) ^ (i >> 16)); }
static void test_inline_long_lines(void) {
  for (uint32_t tiled = 0; tiled < 2u; tiled++) {
    gpu_channel_init(&g_channel);
    memset(g_mem, 0xEE, sizeof(g_mem));
    one(3, 0, 0xA140);
    const uint64_t dst = MEM_BASE + 0x2000u;
    const uint32_t setup[7] = {I2M_LONG_BYTES, I2M_LONG_LINES, (uint32_t)(dst >> 32), (uint32_t)dst, I2M_LONG_PITCH, 0, I2M_LONG_PITCH};
    inc(3, 0x60, setup, 7);
    one(3, 0x6C, !tiled);
    submit();
    for (uint32_t i = 0; i < I2M_LONG_BYTES * I2M_LONG_LINES; i += 4u) {
      uint32_t word = 0;
      for (uint32_t b = 0; b < 4u; b++) word |= (uint32_t)i2m_long_byte(i + b) << (8u * b);
      gpu_channel_method(&g_channel, &k_mem, 3, 0x6D, word);
      CHECK(g_channel.i2m_line_fill < GPU_LINE_BYTES); /* never past the staging line */
    }
    uint32_t wrong = 0;
    for (uint32_t y = 0; y < I2M_LONG_LINES; y++)
      for (uint32_t x = 0; x < I2M_LONG_PITCH; x++) {
        const uint32_t at = tiled ? (uint32_t)block_linear_offset(x, y, I2M_LONG_PITCH, 0) : y * I2M_LONG_PITCH + x;
        wrong += g_mem[0x2000u + at] != (x < I2M_LONG_BYTES ? i2m_long_byte(y * I2M_LONG_BYTES + x) : 0xEEu);
      }
    CHECK(!wrong && g_channel.i2m_uploads == 1 && g_channel.faults == 0);
  }
}

/* Lines of every length around a word, a GOB and the staging line, their
 * words lying across the lines' ends: each byte lands in its place, nothing
 * beside it changes - not by what fills the last word up either. */
#define I2M_TEST_LINES 3u
#define I2M_TEST_ROOM 17u /* at least this much after each line */
#define I2M_TEST_AT 0x2000u
#define I2M_LINE_COUNT_METHOD 0x61u
#define I2M_DATA_METHOD 0x6Du
static uint8_t g_expected[MEM_BYTES];
static void i2m_start(uint32_t bytes, uint32_t lines, uint32_t at, uint32_t row, bool tiled) {
  gpu_channel_init(&g_channel);
  one(3, 0, 0xA140);
  const uint64_t dst = MEM_BASE + at;
  const uint32_t setup[7] = {bytes, lines, (uint32_t)(dst >> 32), (uint32_t)dst, row, 0 /* block: 1 GOB */, row};
  inc(3, 0x60, setup, 7);
  one(3, 0x6C, !tiled);
  submit();
  memset(g_mem, 0xEE, sizeof(g_mem)); /* the pushbuffer's own words too */
}
static void test_inline_line_lengths(void) {
  static const uint32_t k_bytes[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 63, 64, 65, GPU_LINE_BYTES - 1u, GPU_LINE_BYTES, GPU_LINE_BYTES + 1u};
  for (uint32_t i = 0; i < sizeof(k_bytes) / sizeof(k_bytes[0]); i++)
    for (uint32_t tiled = 0; tiled < 2u; tiled++) {
      const uint32_t bytes = k_bytes[i], total = bytes * I2M_TEST_LINES;
      const uint32_t row = (bytes + I2M_TEST_ROOM + BLOCK_LINEAR_GOB_WIDTH - 1u) / BLOCK_LINEAR_GOB_WIDTH * BLOCK_LINEAR_GOB_WIDTH;
      const uint32_t at = I2M_TEST_AT + (tiled ? 0u : 3u);
      i2m_start(bytes, I2M_TEST_LINES, at, row, tiled != 0);
      memset(g_expected, 0xEE, sizeof(g_expected));
      for (uint32_t n = 0; n < total; n++) {
        const uint32_t x = n % bytes, y = n / bytes;
        g_expected[at + (tiled ? (uint32_t)block_linear_offset(x, y, row, 0) : y * row + x)] = i2m_long_byte(n);
      }
      for (uint32_t n = 0; n < total; n += 4u) {
        CHECK(g_channel.i2m_uploads == 0);
        uint32_t word = 0;
        for (uint32_t b = 0; b < 4u; b++) word |= (n + b < total ? (uint32_t)i2m_long_byte(n + b) : 0xDDu) << (8u * b);
        gpu_channel_method(&g_channel, &k_mem, 3, I2M_DATA_METHOD, word);
        CHECK(g_channel.i2m_line_fill < GPU_LINE_BYTES);
      }
      CHECK(memcmp(g_mem, g_expected, sizeof(g_mem)) == 0);
      CHECK(g_channel.i2m_uploads == 1 && g_channel.faults == 0);
      gpu_channel_method(&g_channel, &k_mem, 3, I2M_DATA_METHOD, 0x55555555u); /* a word too many goes nowhere */
      CHECK(memcmp(g_mem, g_expected, sizeof(g_mem)) == 0 && g_channel.i2m_uploads == 1);
    }
}

/* An upload of no lines, and one whose line count is lowered to what has
 * come already: the next word ends them, and goes nowhere. */
static void test_inline_no_lines_left(void) {
  const uint32_t bytes = 64, word = 0x04030201u;
  memset(g_expected, 0xEE, sizeof(g_expected));
  i2m_start(bytes, 0, I2M_TEST_AT, bytes, false);
  gpu_channel_method(&g_channel, &k_mem, 3, I2M_DATA_METHOD, word);
  CHECK(g_channel.i2m_uploads == 1 && !g_channel.i2m_active);
  for (uint32_t n = 0; n < bytes; n += 4u) gpu_channel_method(&g_channel, &k_mem, 3, I2M_DATA_METHOD, word);
  CHECK(g_channel.i2m_uploads == 1 && memcmp(g_mem, g_expected, sizeof(g_mem)) == 0);

  i2m_start(bytes, I2M_TEST_LINES, I2M_TEST_AT, bytes, false);
  for (uint32_t n = 0; n < bytes; n += 4u) {
    gpu_channel_method(&g_channel, &k_mem, 3, I2M_DATA_METHOD, word);
    memcpy(g_expected + I2M_TEST_AT + n, &word, sizeof(word));
  }
  CHECK(g_channel.i2m_uploads == 0 && g_channel.i2m_active);
  gpu_channel_method(&g_channel, &k_mem, 3, I2M_LINE_COUNT_METHOD, 1);
  gpu_channel_method(&g_channel, &k_mem, 3, I2M_DATA_METHOD, word);
  CHECK(g_channel.i2m_uploads == 1 && !g_channel.i2m_active && g_channel.faults == 0);
  CHECK(memcmp(g_mem, g_expected, sizeof(g_mem)) == 0);
}

/* 2D engine (902D) PIXELS_FROM_MEMORY: a pitch -> block-linear upload at
 * 1:1 into a sub-rectangle (NVN's texture uploads), then a 2x downscale
 * back to pitch with an R/B swap (A8B8G8R8 -> A8R8G8B8). Register offsets
 * per cl902d.h. */
#define B2_SRC (MEM_BASE + 0x20000u)
#define B2_DST (MEM_BASE + 0x30000u)
#define B2_OUT (MEM_BASE + 0x40000u)
#define B2_W 24u
#define B2_H 6u
#define B2_DST_W 32u
#define B2_DST_H 8u
#define B2_X0 4u
#define B2_Y0 1u
#define FMT_A8B8G8R8 0xD5u
#define FMT_A8R8G8B8 0xCFu
#define FMT_A8B8G8R8_SRGB 0xD6u
#define HALF_TEXEL 0x80000000u

static void texel(uint32_t x, uint32_t y, uint8_t out[4]) {
  out[0] = (uint8_t)x;
  out[1] = (uint8_t)y;
  out[2] = (uint8_t)(x ^ y);
  out[3] = (uint8_t)(0x80u + x);
}

static void blit_surface(uint32_t method, uint32_t format, bool pitch, uint32_t pitch_bytes, uint32_t w, uint32_t h,
                         uint64_t va) {
  const uint32_t regs[10] = {format, pitch ? 1u : 0u, 1u << 4 /* 2-GOB blocks */, 1, 0, pitch_bytes, w, h,
                             (uint32_t)(va >> 32), (uint32_t)va};
  inc(3, method, regs, 10);
}

static void blit(uint32_t dx, uint32_t dy, uint32_t w, uint32_t h, uint32_t scale) {
  const uint32_t params[12] = {dx, dy, w, h, 0, scale, 0, scale, HALF_TEXEL, 0, HALF_TEXEL, 0};
  one(3, R(0x2AC), 3);        /* SRCCOPY */
  one(3, R(0x88C), 1);        /* corner origin, point filter */
  inc(3, R(0x8B0), params, 12); /* ... SRC_Y0_INT launches */
}

static void test_2d_blit(void) {
  one(3, 0, 0x902D);
  for (uint32_t y = 0; y < B2_H; y++)
    for (uint32_t x = 0; x < B2_W; x++) texel(x, y, g_mem + (B2_SRC - MEM_BASE) + (y * B2_W + x) * 4u);
  memset(g_mem + (B2_DST - MEM_BASE), 0xEE, 0x8000);
  blit_surface(R(0x230), FMT_A8B8G8R8, true, B2_W * 4u, B2_W, B2_H, B2_SRC);
  blit_surface(R(0x200), FMT_A8B8G8R8, false, 0, B2_DST_W, B2_DST_H, B2_DST);
  blit(B2_X0, B2_Y0, B2_W, B2_H, 1);
  submit();
  CHECK(g_channel.blits == 1 && g_channel.faults == 0);
  for (uint32_t y = 0; y < B2_DST_H; y++) {
    for (uint32_t x = 0; x < B2_DST_W; x++) {
      const uint8_t *p = g_mem + (B2_DST - MEM_BASE) + block_linear_offset(x * 4u, y, B2_DST_W * 4u, 1);
      const bool inside = x >= B2_X0 && x < B2_X0 + B2_W && y >= B2_Y0 && y < B2_Y0 + B2_H;
      uint8_t want[4] = {0xEE, 0xEE, 0xEE, 0xEE};
      if (inside) texel(x - B2_X0, y - B2_Y0, want);
      CHECK(memcmp(p, want, 4) == 0);
    }
  }
  /* Half size: every other texel of the uploaded 32x8 image, R/B swapped. */
  blit_surface(R(0x230), FMT_A8B8G8R8, false, 0, B2_DST_W, B2_DST_H, B2_DST);
  blit_surface(R(0x200), FMT_A8R8G8B8, true, (B2_DST_W / 2u) * 4u, B2_DST_W / 2u, B2_DST_H / 2u, B2_OUT);
  blit(0, 0, B2_DST_W / 2u, B2_DST_H / 2u, 2);
  submit();
  CHECK(g_channel.blits == 2 && g_channel.faults == 0);
  for (uint32_t y = 0; y < B2_DST_H / 2u; y++) {
    for (uint32_t x = 0; x < B2_DST_W / 2u; x++) {
      const uint8_t *src = g_mem + (B2_DST - MEM_BASE) + block_linear_offset(2u * x * 4u, 2u * y, B2_DST_W * 4u, 1);
      const uint8_t *out = g_mem + (B2_OUT - MEM_BASE) + (y * (B2_DST_W / 2u) + x) * 4u;
      CHECK(out[0] == src[2] && out[1] == src[1] && out[2] == src[0] && out[3] == src[3]);
    }
  }
  /* Between an sRGB format and a plain one the engine copies colours, not
   * bytes: decoded, then encoded back; alpha stays. */
  static const uint8_t bytes[4][4] = {{0, 255, 38, 7}, {86, 147, 10, 128}, {188, 1, 255, 255}, {64, 128, 192, 0}};
  static const uint8_t linear[4][4] = {{0, 255, 5, 7}, {24, 74, 1, 128}, {128, 0, 255, 255}, {13, 55, 134, 0}};
  static const uint8_t back[4][4] = {{0, 255, 38, 7}, {86, 147, 13, 128}, {188, 0, 255, 255}, {64, 128, 192, 0}};
  memcpy(g_mem + (B2_SRC - MEM_BASE), bytes, sizeof(bytes));
  blit_surface(R(0x230), FMT_A8B8G8R8_SRGB, true, sizeof(bytes), 4, 1, B2_SRC);
  blit_surface(R(0x200), FMT_A8B8G8R8, true, sizeof(bytes), 4, 1, B2_OUT);
  blit(0, 0, 4, 1, 1);
  submit();
  CHECK(g_channel.blits == 3 && !memcmp(g_mem + (B2_OUT - MEM_BASE), linear, sizeof(linear)));
  blit_surface(R(0x230), FMT_A8B8G8R8, true, sizeof(bytes), 4, 1, B2_OUT);
  blit_surface(R(0x200), FMT_A8B8G8R8_SRGB, true, sizeof(bytes), 4, 1, B2_DST);
  blit(0, 0, 4, 1, 1);
  submit();
  CHECK(g_channel.blits == 4 && !memcmp(g_mem + (B2_DST - MEM_BASE), back, sizeof(back)));
}

/* A macro whose methods call it again: it ends, with a fault, and what comes
 * after it still runs. */
static void test_macro_calls_itself(void) {
  const uint32_t macro[] = {
      mme_addi(2, 2, 0, 0xE00 | (1 << 12), false), /* CALL_MME_MACRO(0) and its data, twice */
      mme_alu(4, 0, 1, 0, 0, false),
      mme_addi(2, 2, 0, 0xE00 | (1 << 12), false),
      mme_alu(4, 0, 1, 0, 0, true),
      mme_alu(4, 0, 1, 0, 0, false),
  };
  gpu_channel_init(&g_channel);
  one(2, 0, 0xB197);
  one(2, 0x45, 0);
  port(2, 0x46, macro, sizeof(macro) / 4u);
  one(2, 0x47, 0); /* macro 0 starts at 0 */
  one(2, 0x48, 0);
  one(2, 0xE00, 1);
  one(2, 0xD00, 0x1234);
  submit();
  CHECK(g_channel.mme_faults > 0 && !g_channel.mme_depth);
  CHECK(g_channel.engine3d[0xD00] == 0x1234);
}

/* The same random command lists taken in runs and word by word: the whole
 * channel (registers, shadow, counters, pending data), guest memory, the
 * writes made to it and the syncpoints come out equal. */
#define RUN_LISTS 4000u
#define RUN_SEED 12u /* its macros soon call macros */
#define RUN_HEADERS 24u
#define RUN_WORDS 40u
#define REPORT_SEMAPHORE 0x6C3u /* its counter is the process's: two passes differ */
#define SHADOW_CONTROL 0x49u
#define CB_SELECTOR 0x8E0u
#define CB_OFFSET 0x8E3u
#define HOST_PLAIN 0x20u /* host methods from here to 0x40 only set their register */
static uint32_t g_random;
static uint32_t random_below(uint32_t limit) {
  g_random = g_random * 1664525u + 1013904223u;
  return (uint32_t)(((uint64_t)(g_random >> 4) * limit) >> 28);
}
static uint32_t random_method(uint32_t run) {
  static const uint32_t near[] = {0x40, 0x4A, 0x60, 0xB0, 0x35C, 0x480, 0x550, 0x578, 0x583, 0x5F0, 0x670, 0x8DC, 0x8E3, 0x8F0, 0x900, 0x928, 0xDF0};
  for (;;) {
    uint32_t m = 0x4Au;
    if (random_below(3)) {
      m = near[random_below((uint32_t)(sizeof(near) / sizeof(near[0])))];
      m += random_below(8);
    } else {
      m += random_below(0xE00u - 0x4Au);
    }
    if (m > REPORT_SEMAPHORE || m + run <= REPORT_SEMAPHORE) return m;
  }
}
/* No two random numbers in one expression or call: their order would be the
 * compiler's, and every compiler is to see the same lists. */
static void random_list(void) {
  for (uint32_t h = 0; h < RUN_HEADERS; h++) {
    uint32_t data[RUN_WORDS];
    const uint32_t n = 1u + random_below(RUN_WORDS);
    for (uint32_t i = 0; i < n; i++) data[i] = random_below(2) ? random_below(1u << 28) : random_below(64);
    const uint32_t kind = random_below(12);
    if (kind == 0) { /* a constant buffer, then where to load into it */
      uint32_t cb[4] = {64u, 0, (uint32_t)(MEM_BASE + 0x1000u), 0};
      cb[0] += random_below(1024);
      cb[2] += random_below(0x400) * 16u;
      cb[3] = random_below(200) * 4u;
      inc(2, CB_SELECTOR, cb, 4);
    } else if (kind <= 3) {
      port(2, 0x8E4u + random_below(16), data, n);
    } else if (kind == 4) { /* the offset, then its data (increment once) */
      data[0] = random_below(200) * 4u;
      inc(2, CB_OFFSET, data, n);
      g_pb[g_pb_len - n - 1u] = header(5, 2, CB_OFFSET, n);
    } else if (kind == 5) {
      one(2, SHADOW_CONTROL, random_below(4));
    } else if (kind == 6) { /* a macro that sends three words from a method on */
      data[0] = random_method(4) | (1u << 12);
      inc(2, 0xE00, data, n < 2u ? n : 2u);
      port(2, 0xE01, data, n);
    } else if (kind == 7) {
      const uint32_t method = random_method(1);
      imm(2, method, random_below(0x2000));
    } else if (kind == 8 && random_below(4) == 0) { /* the host's methods, and past the 3D ones: neither sets a 3D register */
      const bool host = random_below(2) != 0;
      const uint32_t odd = host ? HOST_PLAIN + random_below(0x40u - HOST_PLAIN) : 0x1000u + random_below(0x1000);
      if (random_below(2)) imm(2, odd, random_below(0x2000));
      else inc(2, odd, data, 1);
    } else {
      inc(2, random_method(RUN_WORDS), data, n);
    }
  }
}
static void test_method_runs(void) {
  static Gpu_Channel slow;
  static uint8_t before[MEM_BYTES], after[MEM_BYTES];
  const uint32_t macro[] = {
      mme_addi(2, 2, 1, 0, false),                                  /* the method is the first parameter */
      mme_alu(0, 3, 0, 0, 0, false), mme_alu(4, 0, 3, 0, 0, false), /* fetch, send */
      mme_alu(0, 3, 0, 0, 0, false), mme_alu(4, 0, 3, 0, 0, false),
      mme_alu(0, 3, 0, 0, 0, true),  mme_alu(4, 0, 3, 0, 0, false),
  };
  gpu_channel_init(&g_channel);
  one(2, 0, 0xB197);
  one(2, 0x45, 0);
  port(2, 0x46, macro, sizeof(macro) / 4u);
  submit();
  g_random = RUN_SEED;
  for (uint32_t l = 0; l < RUN_LISTS; l++) {
    static Gpu_Channel start;
    start = g_channel;
    memcpy(before, g_mem, sizeof(before));
    const uint32_t seed = g_random;
    uint32_t writes = 0, syncpoints[8];
    for (uint32_t pass = 0; pass < 2u; pass++) {
      g_channel = start;
      memcpy(g_mem, before, sizeof(before));
      memset(g_syncpoint_increments, 0, sizeof(g_syncpoint_increments));
      g_writes = 0;
      g_random = seed;
      random_list();
      gpu_channel_fast_methods(pass == 1u);
      submit();
      if (pass) continue;
      slow = g_channel;
      memcpy(after, g_mem, sizeof(after));
      writes = g_writes;
      memcpy(syncpoints, g_syncpoint_increments, sizeof(syncpoints));
    }
    for (uint32_t m = 0; m < GPU_3D_REGISTER_WORDS; m++)
      if (slow.engine3d[m] != g_channel.engine3d[m])
        printf("list %u: method 0x%x is %x word by word, %x in runs\n", l, m, slow.engine3d[m], g_channel.engine3d[m]);
    CHECK(slow.methods == g_channel.methods && slow.ignored_methods == g_channel.ignored_methods);
    CHECK(!memcmp(&slow, &g_channel, sizeof(slow)));
    CHECK(!memcmp(after, g_mem, sizeof(after)));
    CHECK(writes == g_writes && !memcmp(syncpoints, g_syncpoint_increments, sizeof(syncpoints)));
  }
  CHECK(g_channel.mme_runs > RUN_LISTS && g_channel.draws > RUN_LISTS / 8u);
}

/* A macro that asks the GPU's firmware for something waits for its answer in
 * scratch register 0: it goes on at once. */
static void test_firmware_call(void) {
  const uint32_t ask[] = {
      mme_addi(2, 6, 0, 0xD00, false),
      mme_alu(4, 0, 0, 0, 0, false),      /* scratch 0 = 0 */
      mme_addi(2, 6, 0, 0x8C4, false),
      mme_alu(4, 0, 1, 0, 0, false),      /* SET_FALCON04 = r1 */
      mme_state(1, 3, 0, 0xD00),
      mme_branch(3, false, true, -1, false), /* until it is set */
      mme_addi(2, 6, 0, 0xD10, false),
      mme_alu(4, 0, 1, 0, 0, true),       /* 0xD10 = r1: it got here */
      mme_alu(1, 0, 0, 0, 0, false),
  };
  gpu_channel_init(&g_channel);
  one(2, 0, 0xB197);
  one(2, 0x45, 0);
  port(2, 0x46, ask, sizeof(ask) / 4);
  one(2, 0x47, 0);
  one(2, 0x48, 0);
  submit();
  one(2, 0xE00, 0x418800);
  submit();
  CHECK(g_channel.engine3d[0xD10] == 0x418800 && g_channel.engine3d[0xD00] == 1u);
  CHECK(g_channel.mme_runs == 1 && g_channel.mme_faults == 0);
}

/* What is past the row buffer or a macro's parameters is left out, and said. */
#define WIDE_BLIT 0x5000u /* texels of 4 bytes: 80 KiB a row */
static void test_limits_said(void) {
  gpu_channel_init(&g_channel);
  one(3, 0, 0x902D);
  blit_surface(R(0x230), FMT_A8B8G8R8, true, WIDE_BLIT * 4u, WIDE_BLIT, 1, B2_SRC);
  blit_surface(R(0x200), FMT_A8B8G8R8, true, WIDE_BLIT * 4u, WIDE_BLIT, 1, B2_OUT);
  const uint32_t blits = log_limit_hits(LOG_LIMIT_BLIT), macros = log_limit_hits(LOG_LIMIT_MACRO);
  blit(0, 0, WIDE_BLIT, 1, 1);
  submit();
  CHECK(log_limit_hits(LOG_LIMIT_BLIT) == blits + 1u && g_channel.blits == 0);
  gpu_channel_init(&g_channel);
  one(2, 0, 0xB197);
  submit();
  gpu_channel_method(&g_channel, &k_mem, 2, 0xE00, 0);
  for (uint32_t n = 1; n < GPU_MME_MAX_PARAMS; n++) gpu_channel_method(&g_channel, &k_mem, 2, 0xE01, n);
  CHECK(log_limit_hits(LOG_LIMIT_MACRO) == macros);
  gpu_channel_method(&g_channel, &k_mem, 2, 0xE01, 0);
  CHECK(log_limit_hits(LOG_LIMIT_MACRO) == macros + 1u);
}

int main(void) {
  test_headers_and_host();
  test_pitch_to_block_linear();
  test_dma_dst_span();
  test_volume_slices();
  test_linear_and_remap();
  test_3d_sync();
  test_release_timestamps();
  test_conditional_render();
  test_rectangle_method();
  test_mme();
  test_inline_to_memory();
  test_inline_long_lines();
  test_inline_line_lengths();
  test_inline_no_lines_left();
  test_firmware_call();
  test_limits_said();
  test_2d_blit();
  test_end_pb_segment();
  test_arguments_entry();
  test_old_headers();
  test_macro_calls_itself();
  test_method_runs();
  printf("[gpu_channel_test] passed\n");
  test_page_kinds(); /* starts the channel over */
  return 0;
}

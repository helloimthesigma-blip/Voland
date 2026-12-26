/**
 * Host1x command buffers (video/host1x.h) and the multimedia IOVA table
 * (hle/services/nvdrv/nvdec.h): every opcode's register writes, the
 * METHOD0/METHOD1 latch, and IOVA map/translate/unmap.
 */
#define CHECK_NAME "host1x_test"
#include "check.h"

#include "hle/services/nvdrv/nvdec.h"
#include "video/host1x.h"
#include "video/vic_convert.h"

#include <string.h>

#define MAX_WRITES 64u

typedef struct Write_Log {
  uint32_t count;
  uint32_t class_id[MAX_WRITES], reg[MAX_WRITES], value[MAX_WRITES];
} Write_Log;

static void record(void *user, uint32_t class_id, uint32_t reg, uint32_t value) {
  Write_Log *log = (Write_Log *)user;
  if (log->count >= MAX_WRITES) return;
  log->class_id[log->count] = class_id;
  log->reg[log->count] = reg;
  log->value[log->count] = value;
  log->count++;
}

static uint32_t op(uint32_t opcode, uint32_t offset, uint32_t low) { return (opcode << 28) | (offset << 16) | low; }

static void test_opcodes(void) {
  const uint32_t words[] = {
      op(0, 0, (HOST1X_CLASS_NVDEC << 6) | 0x5), 0xA, 0xC, /* SETCLASS mask 0b101: regs 0 and 2 */
      op(1, 0x10, 2), 0x11, 0x22,                         /* INCR: 0x10, 0x11 */
      op(2, 0x20, 3), 1, 2, 3,                            /* NONINCR: 0x20 x3 */
      op(3, 0x30, 0x9), 0x77, 0x88,                       /* MASK 0b1001: 0x30, 0x33 */
      op(4, 0x40, 0xBEEF),                                /* IMM */
  };
  Write_Log log = {0};
  Host1x_Parser p;
  host1x_parser_init(&p);
  CHECK(host1x_parse(&p, words, sizeof(words) / 4u, record, &log));
  const uint32_t want_reg[] = {0, 2, 0x10, 0x11, 0x20, 0x20, 0x20, 0x30, 0x33, 0x40};
  const uint32_t want_value[] = {0xA, 0xC, 0x11, 0x22, 1, 2, 3, 0x77, 0x88, 0xBEEF};
  CHECK(log.count == 10u);
  for (uint32_t i = 0; i < log.count; i++) {
    CHECK(log.class_id[i] == HOST1X_CLASS_NVDEC);
    CHECK(log.reg[i] == want_reg[i] && log.value[i] == want_value[i]);
  }
  /* A truncated INCR stops at the end of the buffer. */
  const uint32_t short_words[] = {op(1, 0, 4), 1};
  memset(&log, 0, sizeof(log));
  CHECK(host1x_parse(&p, short_words, 2, record, &log) && log.count == 1u);
  /* An unknown opcode stops the parse. */
  const uint32_t bad[] = {op(6, 0, 0), op(4, 0, 1)};
  memset(&log, 0, sizeof(log));
  CHECK(!host1x_parse(&p, bad, 2, record, &log) && log.count == 0u);
}

typedef struct Method_Log {
  uint32_t count;
  uint32_t method[8], value[8];
} Method_Log;

static void on_method(void *user, uint32_t class_id, uint32_t method, uint32_t value) {
  (void)class_id;
  Method_Log *log = (Method_Log *)user;
  if (log->count < 8u) {
    log->method[log->count] = method;
    log->value[log->count++] = value;
  }
}

static void test_latch(void) {
  /* NVDEC method 0x400 = 0x1234 then 0x300 = 0: METHOD0 holds offset >> 2. */
  const uint32_t words[] = {
      op(0, 0, HOST1X_CLASS_NVDEC << 6),
      op(1, HOST1X_REG_METHOD0, 2), 0x400u >> 2, 0x1234,
      op(4, HOST1X_REG_METHOD0, 0x300u >> 2), op(4, HOST1X_REG_METHOD1, 0),
  };
  Method_Log log = {0};
  Host1x_Method_Latch latch = {0, on_method, &log};
  Host1x_Parser p;
  host1x_parser_init(&p);
  CHECK(host1x_parse(&p, words, sizeof(words) / 4u, host1x_latch_write, &latch));
  CHECK(log.count == 2u);
  CHECK(log.method[0] == 0x400u && log.value[0] == 0x1234u);
  CHECK(log.method[1] == 0x300u && log.value[1] == 0u);
}

static void test_iova(void) {
  static Mm_Iova iova;
  mm_iova_init(&iova);
  const uint32_t a = mm_iova_map(&iova, 1, 0x80001000ull, 0x3000);
  const uint32_t b = mm_iova_map(&iova, 2, 0x1234560000ull, 0x200000);
  CHECK(a && b && a != b && (a & 0xFFu) == 0 && (b & 0xFFu) == 0);
  CHECK(mm_iova_map(&iova, 1, 0x80001000ull, 0x3000) == a); /* stable */
  uint64_t gva = 0, left = 0;
  CHECK(mm_iova_translate(&iova, (uint64_t)b + 0x100, &gva, &left) && gva == 0x1234560100ull && left == 0x1FFF00u);
  CHECK(!mm_iova_translate(&iova, (uint64_t)a + 0x3000, &gva, &left)); /* past the end */
  /* Unmapped (by both channels that mapped it) and mapped again: the same
   * IOVA - NVDEC knows VP9 reference surfaces by it while VIC maps and
   * unmaps the same buffers per frame. */
  CHECK(mm_iova_map(&iova, 2, 0x1234560000ull, 0x200000) == b);
  mm_iova_unmap(&iova, 2);
  mm_iova_unmap(&iova, 2);
  CHECK(mm_iova_map(&iova, 2, 0x1234560000ull, 0x200000) == b);
  mm_iova_unmap(&iova, 2);
  /* A full table reclaims an unmapped slot; its old address goes nowhere. */
  for (uint32_t h = 3; h < 3u + MM_MAX_IOVA_MAPS - 2u; h++) CHECK(mm_iova_map(&iova, h, 0x100000000ull + h * 0x10000ull, 0x1000));
  const uint32_t late = mm_iova_map(&iova, 999, 0x200000000ull, 0x1000);
  CHECK(late && late != b && mm_iova_translate(&iova, late, &gva, &left) && gva == 0x200000000ull);
  CHECK(!mm_iova_translate(&iova, b, &gva, &left));
  CHECK(!mm_iova_map(&iova, 1000, 0x300000000ull, 0x1000)); /* nothing left to reclaim */
  /* A handle whose backing changed gets a fresh mapping. */
  const uint32_t a2 = mm_iova_map(&iova, 1, 0x90000000ull, 0x3000);
  CHECK(a2 != a && mm_iova_translate(&iova, a2, &gva, &left) && gva == 0x90000000ull);
  CHECK(!mm_iova_translate(&iova, a, &gva, &left));
}

/* A film's surfaces, mapped and unmapped around every frame, keep their
 * addresses however many other buffers come and go: its references are
 * known by them. (The first unmapped slot used to give way, so a full
 * table took a running film's surfaces: Kirby's guide films went black.) */
#define FILM_SURFACES 12u
#define FILM_FIRST_HANDLE 100u
#define FILM_FRAMES 3000u
#define FILM_BYTES 0x380000u
static uint32_t film_map(Mm_Iova *iova, uint32_t i) {
  return mm_iova_map(iova, FILM_FIRST_HANDLE + i, 0x500000000ull + (uint64_t)i * FILM_BYTES, FILM_BYTES);
}

static void test_iova_film(bool free_others) {
  static Mm_Iova iova;
  mm_iova_init(&iova);
  /* A buffer that stays mapped throughout is never moved either. */
  const uint32_t pinned = mm_iova_map(&iova, 1, 0x80000000ull, 0x1000);
  /* The film's surfaces are the first slots of the table, unmapped now. */
  uint32_t at[FILM_SURFACES];
  for (uint32_t i = 0; i < FILM_SURFACES; i++) {
    at[i] = film_map(&iova, i);
    mm_iova_unmap(&iova, FILM_FIRST_HANDLE + i);
  }
  for (uint32_t h = 2; h < 20u; h++) {
    CHECK(mm_iova_map(&iova, h, 0x400000000ull + h * 0x1000000ull, 0x1000000u));
    mm_iova_unmap(&iova, h);
    if (free_others) mm_iova_release(&iova, h);
  }
  for (uint32_t frame = 0; frame < FILM_FRAMES; frame++) {
    for (uint32_t i = 0; i < FILM_SURFACES; i++) CHECK(film_map(&iova, i) == at[i]);
    for (uint32_t i = 0; i < FILM_SURFACES; i++) mm_iova_unmap(&iova, FILM_FIRST_HANDLE + i);
    /* Another buffer between two frames, new every time and of changing
     * sizes: over the run far more slots and address space than there are. */
    const uint32_t handle = 1000u + frame, size = 0x1000u + (frame % 7u) * MM_IOVA_ALIGN;
    const uint32_t other = mm_iova_map(&iova, handle, 0x600000000ull + frame * 0x1000000ull, size);
    CHECK(other && (other & (MM_IOVA_ALIGN - 1u)) == 0);
    /* No two live buffers share an address. */
    CHECK(other + (uint64_t)size <= pinned || other >= pinned + 0x1000u);
    for (uint32_t i = 0; i < FILM_SURFACES; i++) CHECK(other + (uint64_t)size <= at[i] || other >= (uint64_t)at[i] + FILM_BYTES);
    uint64_t gva = 0, left = 0;
    CHECK(mm_iova_translate(&iova, other, &gva, &left) && gva == 0x600000000ull + frame * 0x1000000ull && left == size);
    mm_iova_unmap(&iova, handle);
    if (free_others) mm_iova_release(&iova, handle);
  }
  CHECK(mm_iova_map(&iova, 1, 0x80000000ull, 0x1000) == pinned);
}

/* Freed handles give way before a paused film's surfaces; address space
 * runs out before the slots do, and is found again. */
static void test_iova_release(void) {
  static Mm_Iova iova;
  mm_iova_init(&iova);
  const uint32_t paused = mm_iova_map(&iova, 1, 0x80000000ull, 0x1000);
  mm_iova_unmap(&iova, 1);
  for (uint32_t h = 2; h < 2u + 4u * MM_MAX_IOVA_MAPS; h++) {
    CHECK(mm_iova_map(&iova, h, h * 0x1000000ull, 0x1000));
    mm_iova_release(&iova, h); /* freed while still mapped */
  }
  CHECK(mm_iova_map(&iova, 1, 0x80000000ull, 0x1000) == paused);
  mm_iova_init(&iova);
  const uint32_t big = 0x30000000u; /* five of them fit */
  for (uint32_t h = 1; h <= 5u; h++) CHECK(mm_iova_map(&iova, h, h * 0x100000000ull, big));
  CHECK(!mm_iova_map(&iova, 6, 0x600000000ull, big)); /* all mapped: nothing gives way */
  mm_iova_unmap(&iova, 3);
  const uint32_t sixth = mm_iova_map(&iova, 6, 0x600000000ull, big);
  uint64_t gva = 0, left = 0;
  CHECK(sixth && mm_iova_translate(&iova, sixth, &gva, &left) && gva == 0x600000000ull);
  for (uint32_t h = 1; h <= 5u; h++)
    if (h != 3u) CHECK(mm_iova_map(&iova, h, h * 0x100000000ull, big) != sixth);
}

static void test_vic_convert(void) {
  /* 4x2 NV12: white, black, limited-range red (BT.601), mid grey. */
  const uint8_t luma[8] = {235, 16, 81, 126, 235, 16, 81, 126};
  const uint8_t chroma[4] = {128, 128, 90, 240};
  const Vic_Nv12 src = {luma, chroma, 4, 2, 4};
  uint8_t out[4 * 2 * 4];
  memset(out, 0, sizeof(out));
  const Vic_Target target = {out, 4, 2, 16, false, 0, false, 0xFF};
  vic_convert_nv12(&src, &target, VIC_MATRIX_BT601);
  CHECK(out[0] == 255 && out[1] == 255 && out[2] == 255 && out[3] == 0xFF); /* white */
  CHECK(out[4] == 0 && out[5] == 0 && out[6] == 0);                         /* black */
  CHECK(out[8] >= 250 && out[9] <= 3 && out[10] <= 3);                      /* red */
  CHECK(out[16] == 255 && out[17] == 255);                                  /* row 1 repeats chroma row 0 */
  /* BGRA order and 2x nearest-neighbour upscaling. */
  uint8_t big[8 * 4 * 4];
  const Vic_Target scaled = {big, 8, 4, 32, false, 0, true, 0x80};
  vic_convert_nv12(&src, &scaled, VIC_MATRIX_BT601);
  CHECK(big[0] == 255 && big[4] == 255 && big[3] == 0x80);  /* pixels 0,1 come from source pixel 0 */
  CHECK(big[16 + 2] >= 250 && big[16 + 0] <= 3);            /* red with R in byte 2 */
  /* Block-linear output lands where block_linear_offset says. */
  static uint8_t tiled[4096];
  const Vic_Target bl = {tiled, 4, 2, 0, true, 0, false, 0xFF};
  CHECK(vic_target_bytes(&bl) == 512u);
  vic_convert_nv12(&src, &bl, VIC_MATRIX_BT601);
  CHECK(tiled[16] == 255 && tiled[16 + 4] == 0); /* row 1 starts at GOB byte 16 */
}

int main(void) {
  test_opcodes();
  test_vic_convert();
  test_latch();
  test_iova();
  test_iova_film(false);
  test_iova_film(true);
  test_iova_release();
  printf("[host1x_test] passed\n");
  return 0;
}

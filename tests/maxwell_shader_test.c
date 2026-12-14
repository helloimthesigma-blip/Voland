/**
 * Maxwell shader decode + interpreter (gpu/maxwell_shader): data-driven
 * vectors. Each vector is a hand-assembled program (instruction words
 * built from the documented fields), an initial register state and the
 * expected registers / predicates after the run.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "gpu/maxwell_shader.h"

static int g_failures;

#define CHECK(cond, ...)                \
  do {                                  \
    if (!(cond)) {                      \
      fprintf(stderr, "FAIL: ");        \
      fprintf(stderr, __VA_ARGS__);     \
      fprintf(stderr, "\n");            \
      g_failures++;                     \
    }                                   \
  } while (0)

/* ---- assembler ---------------------------------------------------- */

#define PT 7ull
#define RZ 0xffull
#define GUARD (PT << 16)

static uint64_t f_bits(float f) {
  uint32_t v;
  memcpy(&v, &f, sizeof(v));
  return v;
}

static uint64_t op_top(uint64_t top16) { return top16 << 48; }
static uint64_t rd(uint64_t r) { return r; }
static uint64_t ra(uint64_t r) { return r << 8; }
static uint64_t rb(uint64_t r) { return r << 20; }
static uint64_t rc(uint64_t r) { return r << 39; }
static uint64_t cbuf(uint64_t slot, uint64_t offset) { return (slot << 34) | ((offset / 4u) << 20); }
static uint64_t branch(int32_t byte_offset) { return ((uint64_t)(uint32_t)byte_offset & 0xffffffull) << 20; }

static uint64_t MOV32I(uint32_t d, uint32_t imm) { return op_top(0x0100) | GUARD | ((uint64_t)imm << 20) | (0xfull << 12) | rd(d); }
static uint64_t FADD_R(uint32_t d, uint32_t a, uint32_t b) { return op_top(0x5c58) | GUARD | rb(b) | ra(a) | rd(d); }
static uint64_t FMUL_C(uint32_t d, uint32_t a, uint32_t slot, uint32_t off) { return op_top(0x4c68) | GUARD | cbuf(slot, off) | ra(a) | rd(d); }
static uint64_t FFMA_RR(uint32_t d, uint32_t a, uint32_t b, uint32_t c) { return op_top(0x5980) | GUARD | rc(c) | rb(b) | ra(a) | rd(d); }
static uint64_t IADD_R(uint32_t d, uint32_t a, uint32_t b) { return op_top(0x5c10) | GUARD | rb(b) | ra(a) | rd(d); }
static uint64_t IADD32I(uint32_t d, uint32_t a, uint32_t imm) { return op_top(0x1c00) | GUARD | ((uint64_t)imm << 20) | ra(a) | rd(d); }
static uint64_t SHL_I(uint32_t d, uint32_t a, uint32_t s) { return op_top(0x3848) | GUARD | ((uint64_t)s << 20) | ra(a) | rd(d); }
static uint64_t LOP_R(uint32_t d, uint32_t a, uint32_t b, uint32_t op) { return op_top(0x5c40) | GUARD | (PT << 48) | ((uint64_t)op << 41) | rb(b) | ra(a) | rd(d); }
static uint64_t XMAD_R(uint32_t d, uint32_t a, uint32_t b, uint32_t c) { return op_top(0x5b00) | GUARD | rc(c) | rb(b) | ra(a) | rd(d); }
static uint64_t I2F_R(uint32_t d, uint32_t b) { return op_top(0x5cb8) | GUARD | (1ull << 13) | (2ull << 10) | (2ull << 8) | rb(b) | rd(d); }
static uint64_t F2I_R(uint32_t d, uint32_t b) { return op_top(0x5cb0) | GUARD | (3ull << 39) | (1ull << 12) | (2ull << 10) | (2ull << 8) | rb(b) | rd(d); }
static uint64_t MUFU(uint32_t d, uint32_t a, uint32_t fn) { return op_top(0x5080) | GUARD | ((uint64_t)fn << 20) | ra(a) | rd(d); }
static uint64_t ISETP_C(uint32_t pd, uint32_t a, uint32_t slot, uint32_t off, uint32_t cond) {
  return op_top(0x4b60) | GUARD | ((uint64_t)cond << 49) | (PT << 39) | cbuf(slot, off) | ra(a) | ((uint64_t)pd << 3) | PT;
}
static uint64_t FSETP_R(uint32_t pd, uint32_t a, uint32_t b, uint32_t cond) {
  return op_top(0x5bb0) | GUARD | ((uint64_t)cond << 48) | (PT << 39) | rb(b) | ra(a) | ((uint64_t)pd << 3) | PT;
}
/* PSET Rd = bop2(bop1(Pa, Pb), Pc) ? (bf ? 1.0 : ~0) : 0; bop 0 = AND, 1 = OR. */
static uint64_t PSET(uint32_t d, uint32_t pa, uint32_t pb, uint32_t pc, uint32_t bop1, uint32_t bop2, bool bf) {
  return op_top(0x5088) | GUARD | ((uint64_t)bop2 << 45) | ((uint64_t)bf << 44) | ((uint64_t)pc << 39) |
         ((uint64_t)pb << 29) | ((uint64_t)bop1 << 24) | ((uint64_t)pa << 12) | rd(d);
}
static uint64_t SEL_R(uint32_t d, uint32_t a, uint32_t b, uint32_t p) { return op_top(0x5ca0) | GUARD | ((uint64_t)p << 39) | rb(b) | ra(a) | rd(d); }
static uint64_t BRA(int32_t off, uint32_t p, bool negate) {
  return op_top(0xe240) | ((uint64_t)p << 16) | ((uint64_t)negate << 19) | branch(off) | 0xfull;
}
static uint64_t BRX(uint32_t a, int32_t off) { return op_top(0xe250) | GUARD | branch(off) | ra(a) | 0xfull; }
static uint64_t SSY(int32_t off) { return op_top(0xe290) | branch(off); }
static uint64_t SYNC(void) { return op_top(0xf0f8) | GUARD | 0xfull; }
static uint64_t PBK(int32_t off) { return op_top(0xe2a0) | branch(off); }
static uint64_t BRK(uint32_t p, bool negate) { return op_top(0xe340) | ((uint64_t)p << 16) | ((uint64_t)negate << 19) | 0xfull; }
static uint64_t EXIT(void) { return op_top(0xe300) | GUARD | 0xfull; }
static uint64_t KIL(void) { return op_top(0xe330) | GUARD | 0xfull; }
static uint64_t ALD(uint32_t d, uint32_t addr, uint32_t n) { return op_top(0xefd8) | GUARD | ((uint64_t)(n - 1u) << 47) | rc(RZ) | ((uint64_t)addr << 20) | ra(RZ) | rd(d); }
static uint64_t AST(uint32_t s, uint32_t addr, uint32_t n) { return op_top(0xeff0) | GUARD | ((uint64_t)(n - 1u) << 47) | rc(RZ) | ((uint64_t)addr << 20) | ra(RZ) | rd(s); }
static uint64_t IPA(uint32_t d, uint32_t addr, uint32_t mode, uint32_t mul) {
  return op_top(0xe000) | GUARD | ((uint64_t)mode << 54) | (PT << 47) | ((uint64_t)addr << 28) | rc(RZ) | rb(mul) | ra(RZ) | rd(d);
}
static uint64_t TEXS(uint32_t d0, uint32_t d1, uint32_t a, uint32_t b, uint32_t target, uint32_t mask, uint32_t tex) {
  return op_top(0xd800) | GUARD | ((uint64_t)target << 53) | ((uint64_t)mask << 50) | ((uint64_t)tex << 36) |
         ((uint64_t)d1 << 28) | rb(b) | ra(a) | rd(d0);
}
static uint64_t LDC(uint32_t d, uint32_t a, uint32_t slot, uint32_t off) {
  return op_top(0xef90) | GUARD | (4ull << 48) | ((uint64_t)slot << 36) | ((uint64_t)off << 20) | ra(a) | rd(d);
}

/* Program builder: inserts a scheduling word before every three
 * instructions. Branch offsets are relative to the next instruction, in
 * bytes, and must count scheduling words. */
typedef struct Builder {
  uint8_t bytes[SM_SPH_BYTES + 8u * 256u];
  uint32_t words;
} Builder;

static void begin(Builder *b, uint32_t stage) {
  memset(b, 0, sizeof(*b));
  const uint32_t sph0 = (stage << 10) | (3u << 5) | 1u;
  memcpy(b->bytes, &sph0, 4);
}

static void emit(Builder *b, uint64_t insn) {
  if (b->words % 4u == 0) {
    const uint64_t sched = 0x001f8000fc0007e0ull;
    memcpy(b->bytes + SM_SPH_BYTES + 8u * b->words, &sched, 8);
    b->words++;
  }
  memcpy(b->bytes + SM_SPH_BYTES + 8u * b->words, &insn, 8);
  b->words++;
}

/* Word index the next emitted instruction will get. */
static uint32_t next_index(const Builder *b) { return b->words % 4u == 0 ? b->words + 1u : b->words; }

static int32_t offset_to(uint32_t from_index, uint32_t to_index) { return ((int32_t)to_index - (int32_t)from_index - 1) * 8; }

static Sm_Program g_prog;
static Sm_Thread g_thread;

static void load(const Builder *b) { sm_program_decode(b->bytes, SM_SPH_BYTES + 8u * b->words, 0, &g_prog); }

static float as_f(uint32_t v) {
  float f;
  memcpy(&f, &v, sizeof(f));
  return f;
}

/* ---- environment -------------------------------------------------- */

static uint8_t g_cbuf[2][256];
static uint32_t g_last_handle;
static float g_last_coords[2];

static void fake_texture(void *user, const Sm_Tex_Request *req, uint32_t out[4]) {
  (void)user;
  g_last_handle = req->handle;
  g_last_coords[0] = req->coords[0];
  g_last_coords[1] = req->coords[1];
  /* texel = (u, v, u+v, 0.5) */
  out[0] = (uint32_t)f_bits(req->coords[0]);
  out[1] = (uint32_t)f_bits(req->coords[1]);
  out[2] = (uint32_t)f_bits(req->coords[0] + req->coords[1]);
  out[3] = (uint32_t)f_bits(0.5f);
}

static Sm_Env make_env(void) {
  Sm_Env env;
  memset(&env, 0, sizeof(env));
  env.cbuf[0] = g_cbuf[0];
  env.cbuf_size[0] = sizeof(g_cbuf[0]);
  env.cbuf[2] = g_cbuf[1];
  env.cbuf_size[2] = sizeof(g_cbuf[1]);
  env.texture_cbuf_slot = 0;
  env.texture = fake_texture;
  return env;
}

static void put_cb(uint32_t which, uint32_t offset, uint32_t value) { memcpy(g_cbuf[which] + offset, &value, 4); }

static bool run(void) {
  const Sm_Env env = make_env();
  return sm_run(&g_prog, &env, &g_thread);
}

/* ---- vectors ------------------------------------------------------ */

static void test_float_arith(void) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, MOV32I(0, (uint32_t)f_bits(1.5f)));
  emit(&b, MOV32I(1, (uint32_t)f_bits(2.25f)));
  emit(&b, FADD_R(2, 0, 1));                 /* 3.75 */
  emit(&b, FMUL_C(3, 2, 2, 8));              /* * c[2][8] = 2 -> 7.5 */
  emit(&b, FFMA_RR(4, 0, 1, 3));             /* 1.5*2.25 + 7.5 = 10.875 */
  emit(&b, MUFU(5, 1, 4));                   /* rcp(2.25) */
  emit(&b, EXIT());
  load(&b);
  put_cb(1, 8, (uint32_t)f_bits(2.0f));
  sm_thread_reset(&g_thread, 1);
  CHECK(run(), "float program runs");
  CHECK(as_f(g_thread.r[2][0]) == 3.75f, "FADD %f", as_f(g_thread.r[2][0]));
  CHECK(as_f(g_thread.r[3][0]) == 7.5f, "FMUL c[2][8] %f", as_f(g_thread.r[3][0]));
  CHECK(as_f(g_thread.r[4][0]) == 10.875f, "FFMA %f", as_f(g_thread.r[4][0]));
  CHECK(fabsf(as_f(g_thread.r[5][0]) - 1.0f / 2.25f) < 1e-6f, "MUFU.RCP %f", as_f(g_thread.r[5][0]));
  CHECK(g_prog.cbuf_used == (1u << 2) && g_prog.cbuf_extent[2] == 12u, "cbuf usage recorded (%x, %u)", g_prog.cbuf_used,
        g_prog.cbuf_extent[2]);
}

static void test_integer_arith(void) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, MOV32I(0, 0x12345678u));
  emit(&b, MOV32I(1, 0x00010001u));
  emit(&b, IADD_R(2, 0, 1));                 /* 0x12355679 */
  emit(&b, IADD32I(3, 0, 0xffffffffu));      /* -1 */
  emit(&b, SHL_I(4, 1, 4));                  /* 0x00100010 */
  emit(&b, LOP_R(5, 0, 1, 2));               /* xor */
  emit(&b, MOV32I(6, 7u));
  emit(&b, MOV32I(7, 0x00030000u));
  emit(&b, XMAD_R(8, 6, 7, 6));              /* 7 * 0 (lo half of b) + 7 = 7 */
  emit(&b, I2F_R(9, 6));                     /* 7.0 */
  emit(&b, MOV32I(10, (uint32_t)f_bits(-2.75f)));
  emit(&b, F2I_R(11, 10));                   /* trunc -> -2 */
  emit(&b, EXIT());
  load(&b);
  sm_thread_reset(&g_thread, 1);
  CHECK(run(), "integer program runs");
  CHECK(g_thread.r[2][0] == 0x12355679u, "IADD %08x", g_thread.r[2][0]);
  CHECK(g_thread.r[3][0] == 0x12345677u, "IADD32I %08x", g_thread.r[3][0]);
  CHECK(g_thread.r[4][0] == 0x00100010u, "SHL %08x", g_thread.r[4][0]);
  CHECK(g_thread.r[5][0] == (0x12345678u ^ 0x00010001u), "LOP.XOR %08x", g_thread.r[5][0]);
  CHECK(g_thread.r[8][0] == 7u, "XMAD %08x", g_thread.r[8][0]);
  CHECK(as_f(g_thread.r[9][0]) == 7.0f, "I2F %f", as_f(g_thread.r[9][0]));
  CHECK((int32_t)g_thread.r[11][0] == -2, "F2I.TRUNC %d", (int32_t)g_thread.r[11][0]);
}

/* if (c[2][0] != 0) r0 = 1 else r0 = 2, through SSY/BRA/SYNC. */
static void test_branches(void) {
  for (uint32_t pass = 0; pass < 2; pass++) {
    Builder b;
    begin(&b, SM_STAGE_PIXEL);
    const uint32_t ssy_at = next_index(&b);
    emit(&b, 0); /* SSY placeholder, patched below */
    emit(&b, ISETP_C(0, (uint32_t)RZ, 2, 0, 5));     /* P0 = c[2][0] != 0 */
    const uint32_t bra_at = next_index(&b);
    emit(&b, 0); /* @!P0 BRA else */
    emit(&b, MOV32I(0, 1));
    emit(&b, SYNC());
    const uint32_t else_at = next_index(&b);
    emit(&b, MOV32I(0, 2));
    emit(&b, SYNC());
    const uint32_t join_at = next_index(&b);
    emit(&b, EXIT());
    uint64_t w = SSY(offset_to(ssy_at, join_at));
    memcpy(b.bytes + SM_SPH_BYTES + 8u * ssy_at, &w, 8);
    w = BRA(offset_to(bra_at, else_at), 0, true);
    memcpy(b.bytes + SM_SPH_BYTES + 8u * bra_at, &w, 8);
    load(&b);
    put_cb(1, 0, pass);
    sm_thread_reset(&g_thread, 1);
    CHECK(run(), "branch program runs (pass %u)", pass);
    CHECK(g_thread.r[0][0] == (pass ? 1u : 2u), "branch pass %u -> r0=%u", pass, g_thread.r[0][0]);
  }
}

/* for (r0 = 0; ; r0++) if (r0 == 5) break; via PBK/BRK. */
static void test_loop(void) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, MOV32I(0, 0));
  emit(&b, MOV32I(1, (uint32_t)f_bits(5.0f)));
  const uint32_t pbk_at = next_index(&b);
  emit(&b, 0);
  const uint32_t loop_at = next_index(&b);
  emit(&b, I2F_R(2, 0));
  emit(&b, FSETP_R(0, 2, 1, 2));             /* P0 = float(r0) == 5 */
  emit(&b, BRK(0, false));
  emit(&b, IADD32I(0, 0, 1));
  const uint32_t back_at = next_index(&b);
  emit(&b, BRA(0, (uint32_t)PT, false));
  const uint32_t out_at = next_index(&b);
  emit(&b, EXIT());
  uint64_t w = PBK(offset_to(pbk_at, out_at));
  memcpy(b.bytes + SM_SPH_BYTES + 8u * pbk_at, &w, 8);
  w = BRA(offset_to(back_at, loop_at), (uint32_t)PT, false);
  memcpy(b.bytes + SM_SPH_BYTES + 8u * back_at, &w, 8);
  load(&b);
  sm_thread_reset(&g_thread, 1);
  CHECK(run(), "loop runs");
  CHECK(g_thread.r[0][0] == 5u, "loop counter %u", g_thread.r[0][0]);
}

static void test_attributes_and_select(void) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, ALD(0, SM_ATTR_GENERIC, 4));
  emit(&b, AST(0, SM_ATTR_POSITION, 4));
  emit(&b, FSETP_R(1, 0, 1, 1));             /* P1 = x < y */
  emit(&b, SEL_R(4, 0, 1, 1));               /* P1 ? x : y  (min) */
  emit(&b, AST(4, SM_ATTR_GENERIC + 16u, 1));
  emit(&b, EXIT());
  load(&b);
  sm_thread_reset(&g_thread, 1);
  const float in[4] = {3.0f, 4.0f, 5.0f, 1.0f};
  for (uint32_t c = 0; c < 4u; c++) memcpy(&g_thread.attr_in[SM_ATTR_GENERIC / 4u + c][0], &in[c], 4);
  for (uint32_t i = 0; i < SM_ATTRIBUTE_WORDS; i++) g_thread.attr_out[i][0] = 0;
  CHECK(run(), "attribute program runs");
  for (uint32_t c = 0; c < 4u; c++) CHECK(as_f(g_thread.attr_out[SM_ATTR_POSITION / 4u + c][0]) == in[c], "ALD/AST copy %u", c);
  CHECK(as_f(g_thread.attr_out[SM_ATTR_GENERIC / 4u + 4u][0]) == 3.0f, "SEL picked min %f",
        as_f(g_thread.attr_out[SM_ATTR_GENERIC / 4u + 4u][0]));
}

static void test_pset(void) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, ALD(0, SM_ATTR_GENERIC, 2));
  emit(&b, FSETP_R(1, 0, 1, 1));                           /* P1 = x < y (true) */
  emit(&b, FSETP_R(2, 1, 0, 1));                           /* P2 = y < x (false) */
  emit(&b, PSET(4, 1, (uint32_t)PT, (uint32_t)PT, 0, 0, false)); /* P1: ~0 */
  emit(&b, PSET(5, 2, (uint32_t)PT, (uint32_t)PT, 0, 0, false)); /* P2: 0 */
  emit(&b, PSET(6, 1, 2, (uint32_t)PT, 0, 0, true));       /* P1 && P2: 0 */
  emit(&b, PSET(7, 1, 2, (uint32_t)PT, 1, 0, true));       /* P1 || P2: 1.0 */
  emit(&b, AST(4, SM_ATTR_GENERIC + 16u, 4));
  emit(&b, EXIT());
  load(&b);
  sm_thread_reset(&g_thread, 1);
  const float in[2] = {1.0f, 2.0f};
  for (uint32_t c = 0; c < 2u; c++) memcpy(&g_thread.attr_in[SM_ATTR_GENERIC / 4u + c][0], &in[c], 4);
  CHECK(run(), "PSET program runs");
  const uint32_t *out = &g_thread.attr_out[SM_ATTR_GENERIC / 4u + 4u][0];
  CHECK(g_thread.attr_out[SM_ATTR_GENERIC / 4u + 4u][0] == 0xffffffffu, "PSET true %08x", out[0]);
  CHECK(g_thread.attr_out[SM_ATTR_GENERIC / 4u + 5u][0] == 0u, "PSET false");
  CHECK(g_thread.attr_out[SM_ATTR_GENERIC / 4u + 6u][0] == 0u, "PSET AND");
  CHECK(as_f(g_thread.attr_out[SM_ATTR_GENERIC / 4u + 7u][0]) == 1.0f, "PSET OR .BF");
}

static void test_pixel_ops(void) {
  Builder b;
  begin(&b, SM_STAGE_PIXEL);
  emit(&b, IPA(4, 0x7c, 0, (uint32_t)RZ));   /* 1/w */
  emit(&b, MUFU(4, 4, 4));                   /* w */
  emit(&b, IPA(0, SM_ATTR_GENERIC, 1, 4));   /* u/w * w */
  emit(&b, IPA(1, SM_ATTR_GENERIC + 4u, 1, 4));
  emit(&b, TEXS(2, 6, 0, 1, 1, 4, 3));       /* RG -> r2,r3; BA -> r6,r7 (handle at c[0][12]) */
  emit(&b, LDC(8, (uint32_t)RZ, 0, 4));
  emit(&b, EXIT());
  load(&b);
  put_cb(0, 12, 0x00500007u);
  put_cb(0, 4, 0xabcdu);
  sm_thread_reset(&g_thread, 1);
  g_thread.attr_in[0x7c / 4u][0] = (uint32_t)f_bits(0.5f);           /* w = 2 */
  g_thread.attr_in[SM_ATTR_GENERIC / 4u][0] = (uint32_t)f_bits(0.125f); /* u = 0.25 */
  g_thread.attr_in[SM_ATTR_GENERIC / 4u + 1u][0] = (uint32_t)f_bits(0.25f);
  CHECK(run(), "pixel program runs");
  CHECK(as_f(g_thread.r[0][0]) == 0.25f && as_f(g_thread.r[1][0]) == 0.5f, "IPA.MUL perspective (%f, %f)",
        as_f(g_thread.r[0][0]), as_f(g_thread.r[1][0]));
  CHECK(g_last_handle == 0x00500007u, "TEXS handle from the bound-texture buffer: %08x", g_last_handle);
  CHECK(as_f(g_thread.r[2][0]) == 0.25f && as_f(g_thread.r[3][0]) == 0.5f, "TEXS RG");
  CHECK(as_f(g_thread.r[6][0]) == 0.75f && as_f(g_thread.r[7][0]) == 0.5f, "TEXS BA -> second destination");
  CHECK(g_thread.r[8][0] == 0xabcdu, "LDC %x", g_thread.r[8][0]);
}

static void test_kill_and_header(void) {
  Builder b;
  begin(&b, SM_STAGE_PIXEL);
  uint8_t omap = 0x0f;
  memcpy(b.bytes + 0x48, &omap, 1);
  uint8_t interp = 0x0a; /* generic 0: x,y perspective */
  memcpy(b.bytes + 0x18, &interp, 1);
  emit(&b, KIL());
  emit(&b, MOV32I(0, 1));
  emit(&b, EXIT());
  load(&b);
  CHECK(g_prog.header.stage == SM_STAGE_PIXEL, "SPH stage %d", g_prog.header.stage);
  CHECK(g_prog.header.omap_target == 0x0fu, "SPH omap %x", g_prog.header.omap_target);
  CHECK(g_prog.header.input_interp[0] == SM_INTERP_PERSPECTIVE && g_prog.header.input_interp[2] == SM_INTERP_UNUSED,
        "SPH interpolation map");
  sm_thread_reset(&g_thread, 1);
  g_thread.r[0][0] = 9;
  CHECK(run(), "kill program runs");
  CHECK((g_thread.killed & 1u) && g_thread.r[0][0] == 9u, "KIL stops the invocation");
}

static void test_extent(void) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, EXIT());
  const uint32_t at = next_index(&b);
  emit(&b, BRA(-8, (uint32_t)PT, false)); /* self-branch end marker */
  (void)at;
  emit(&b, 0x50b0000000070f00ull);        /* NOP padding */
  emit(&b, 0x50b0000000070f00ull);
  const uint32_t size = SM_SPH_BYTES + 8u * b.words;
  CHECK(sm_program_extent(b.bytes, size) == SM_SPH_BYTES + 8u * 3u, "extent stops after the end marker (%u)",
        sm_program_extent(b.bytes, size));
}


/* SIMT: 16 lanes run one program whose branches and loop trip counts
 * depend on per-lane inputs; every lane must end with its scalar result:
 * r0 = n (loop count = lane's input), r1 = 1 if n is odd else 2. */
static void test_divergence(void) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, ALD(2, SM_ATTR_GENERIC, 1));      /* r2 = n (integer) */
  emit(&b, MOV32I(0, 0));
  /* loop: if (r0 == r2) break; r0++ */
  const uint32_t pbk_at = next_index(&b);
  emit(&b, 0);
  const uint32_t loop_at = next_index(&b);
  emit(&b, (0x5b60ull << 48) | GUARD | (2ull << 49) | (PT << 39) | rb(2) | ra(0) | (0ull << 3) | PT); /* ISETP.EQ P0 = r0 == r2 */
  emit(&b, BRK(0, false));
  emit(&b, IADD32I(0, 0, 1));
  const uint32_t back_at = next_index(&b);
  emit(&b, 0);
  const uint32_t after_loop = next_index(&b);
  /* if (n & 1) r1 = 1 else r1 = 2, through SSY/SYNC */
  const uint32_t ssy_at = next_index(&b);
  emit(&b, 0);
  emit(&b, (0x3840ull << 48) | GUARD | (PT << 48) | (0ull << 41) | (1ull << 20) | ra(2) | rd(3)); /* LOP.AND r3 = r2 & 1 */
  emit(&b, (0x3660ull << 48) | GUARD | (5ull << 49) | (PT << 39) | (0ull << 20) | ra(3) | (1ull << 3) | PT); /* ISETP.NE P1 = r3 != 0 */
  const uint32_t bra_at = next_index(&b);
  emit(&b, 0);
  emit(&b, MOV32I(1, 1));
  emit(&b, SYNC());
  const uint32_t even_at = next_index(&b);
  emit(&b, MOV32I(1, 2));
  emit(&b, SYNC());
  const uint32_t join_at = next_index(&b);
  emit(&b, EXIT());
  uint64_t w = PBK(offset_to(pbk_at, after_loop));
  memcpy(b.bytes + SM_SPH_BYTES + 8u * pbk_at, &w, 8);
  w = BRA(offset_to(back_at, loop_at), (uint32_t)PT, false);
  memcpy(b.bytes + SM_SPH_BYTES + 8u * back_at, &w, 8);
  w = SSY(offset_to(ssy_at, join_at));
  memcpy(b.bytes + SM_SPH_BYTES + 8u * ssy_at, &w, 8);
  w = BRA(offset_to(bra_at, even_at), 1, true); /* @!P1 BRA even */
  memcpy(b.bytes + SM_SPH_BYTES + 8u * bra_at, &w, 8);
  load(&b);
  sm_thread_reset(&g_thread, SM_LANES);
  for (uint32_t l = 0; l < SM_LANES; l++) g_thread.attr_in[SM_ATTR_GENERIC / 4u][l] = (l * 7u) % 11u;
  CHECK(run(), "divergent program runs");
  for (uint32_t l = 0; l < SM_LANES; l++) {
    const uint32_t n = (l * 7u) % 11u;
    CHECK(g_thread.r[0][l] == n && g_thread.r[1][l] == ((n & 1u) ? 1u : 2u), "lane %u: r0=%u r1=%u (n=%u)", l,
          g_thread.r[0][l], g_thread.r[1][l], n);
  }
}

/* switch (n % 3) through a jump table: LDC loads each lane's target (an
 * absolute byte offset, as NVN's compiler lays them out in a constant
 * bank) and BRX subtracts its own next address. Lanes diverge three ways
 * and reconverge at SYNC. */
static void test_indirect_branch(void) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  const uint32_t ssy_at = next_index(&b);
  emit(&b, 0);
  emit(&b, ALD(2, SM_ATTR_GENERIC, 1));  /* r2 = n % 3 */
  emit(&b, SHL_I(2, 2, 2));              /* r2 = 4 * r2 */
  emit(&b, LDC(4, 2, 0, 0x40));          /* r4 = table[r2] */
  const uint32_t brx_at = next_index(&b);
  emit(&b, BRX(4, -(int32_t)(brx_at + 1u) * 8));
  uint32_t case_at[3];
  for (uint32_t k = 0; k < 3; k++) {
    case_at[k] = next_index(&b);
    emit(&b, MOV32I(1, 10u * (k + 1u)));
    emit(&b, SYNC());
  }
  const uint32_t join_at = next_index(&b);
  emit(&b, EXIT());
  const uint64_t w = SSY(offset_to(ssy_at, join_at));
  memcpy(b.bytes + SM_SPH_BYTES + 8u * ssy_at, &w, 8);
  for (uint32_t k = 0; k < 3; k++) put_cb(0, 0x40 + 4u * k, case_at[k] * 8u);
  load(&b);
  sm_thread_reset(&g_thread, SM_LANES);
  for (uint32_t l = 0; l < SM_LANES; l++) g_thread.attr_in[SM_ATTR_GENERIC / 4u][l] = l % 3u;
  CHECK(run(), "BRX program runs");
  for (uint32_t l = 0; l < SM_LANES; l++)
    CHECK(g_thread.r[1][l] == 10u * (l % 3u + 1u), "BRX lane %u: r1=%u", l, g_thread.r[1][l]);
}

/* SHF: the high word of (c:a) << s, the low (or .HI high) word of
 * (c:a) >> s, for the 32-bit (clamped/wrapped) and 64-bit types, as
 * 64-bit shifts compile on NVN. */
static uint64_t SHF_I(bool left, uint32_t d, uint32_t a, uint32_t s, uint32_t c, uint32_t type, bool wrap, bool high) {
  return op_top(left ? 0x36f8 : 0x38f8) | GUARD | ((uint64_t)wrap << 50) | ((uint64_t)high << 48) | rc(c) |
         ((uint64_t)type << 37) | ((uint64_t)s << 20) | ra(a) | rd(d);
}

static void test_funnel_shift(void) {
  static const struct {
    bool left;
    uint32_t s, type;
    bool wrap, high;
    uint32_t a, c, want;
  } cases[] = {
      {true, 4, 0, false, false, 0x80000001u, 0x00000001u, 0x00000018u},
      {true, 36, 3, false, false, 0x80000001u, 0x00000001u, 0x00000010u},
      {true, 40, 0, false, false, 0x80000001u, 0x00000001u, 0x80000001u}, /* 32-bit: clamped to 32 -> a */
      {true, 36, 0, true, false, 0x80000001u, 0x00000001u, 0x00000018u},  /* .W: 36 & 31 = 4 */
      {false, 4, 3, false, false, 0x80000001u, 0x00000001u, 0x18000000u},
      {false, 4, 3, false, true, 0x80000001u, 0x00000001u, 0x00000000u},
      {false, 4, 2, false, true, 0x00000000u, 0x80000000u, 0xf8000000u},  /* s64 .HI: arithmetic */
      {false, 36, 2, false, false, 0x00000000u, 0x80000000u, 0xf8000000u},
      {false, 64, 3, false, false, 0xffffffffu, 0xffffffffu, 0x00000000u},
  };
  for (uint32_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    Builder b;
    begin(&b, SM_STAGE_VERTEX);
    emit(&b, MOV32I(1, cases[i].a));
    emit(&b, MOV32I(2, cases[i].c));
    emit(&b, SHF_I(cases[i].left, 3, 1, cases[i].s, 2, cases[i].type, cases[i].wrap, cases[i].high));
    emit(&b, EXIT());
    load(&b);
    sm_thread_reset(&g_thread, 1);
    CHECK(run(), "SHF case %u runs", i);
    CHECK(g_thread.r[3][0] == cases[i].want, "SHF case %u: %08x, want %08x", i, g_thread.r[3][0], cases[i].want);
  }
}

/* VMNMX: min/max of Ra and B, then MIN/MAX/ACC/merge with Rc. The two
 * words decoded verbatim are TOTK's (VMNMX.U32.U32.MAX.MX). */
static void test_vmnmx(void) {
  const Sm_Vmnmx totk = sm_vmnmx_fields(0x3b3405e060670805ull);
  CHECK(totk.mx && totk.op == SM_VOP_MAX && totk.b_reg && totk.a_bits == 32u && totk.b_bits == 32u &&
            !totk.a_signed && !totk.b_signed,
        "TOTK's VMNMX fields: .MX .MAX, 32-bit unsigned registers");
  CHECK(sm_vmnmx(totk, 3, 9, 5) == 9u && sm_vmnmx(totk, 3, 4, 7) == 7u, "max(max(a, b), c)");
  Sm_Vmnmx f = totk;
  f.mx = false;
  f.op = SM_VOP_MIN;
  CHECK(sm_vmnmx(f, 3, 9, 1) == 1u && sm_vmnmx(f, 3, 9, 5) == 3u, "min(min(a, b), c)");
  f.a_signed = true;
  CHECK(sm_vmnmx(f, 0xffffffffu, 2, 7) == 0xffffffffu, "signed: -1 < 2");
  f.op = SM_VOP_ACC;
  CHECK(sm_vmnmx(f, 4, 9, 100) == 104u, ".ACC adds c");
  f.op = SM_VOP_MRG_16H;
  CHECK(sm_vmnmx(f, 4, 9, 0x12345678u) == 0x00045678u, ".MRG_16H puts the result in the high half");
  f.a_bits = 16;
  f.a_shift = 16;
  f.a_signed = false;
  f.op = SM_VOP_MAX + 1u; /* no second step */
  CHECK(sm_vmnmx(f, 0x00070001u, 9, 0) == 7u, "H1 selects the high half");
  f.b_reg = false;
  f.b_signed = true;
  f.mx = true;
  CHECK(sm_vmnmx(f, 0x00070001u, 0xfffeu, 0) == 7u, "signed imm16 -2 < 7");

  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, MOV32I(8, 3));
  emit(&b, MOV32I(6, 9));
  emit(&b, MOV32I(11, 12));
  emit(&b, 0x3b3405e060670805ull); /* R5 = max(max(R8, R6), R11) */
  emit(&b, EXIT());
  load(&b);
  sm_thread_reset(&g_thread, 1);
  bool decoded = false;
  for (uint32_t i = 0; i < SM_MAX_WORDS; i++) decoded |= g_prog.insns[i].op == SM_OP_VMNMX;
  CHECK(decoded && g_prog.unknown_ops == 0, "TOTK's VMNMX word decodes");
  CHECK(run(), "VMNMX program runs");
  CHECK(g_thread.r[5][0] == 12u, "VMNMX through the interpreter: %u", g_thread.r[5][0]);
}

/* LEA: Rd = (Ra << shift) + B (TOTK's index * 4 + base), with .NEG and the
 * carry out to a predicate. */
static void test_lea(void) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, MOV32I(1, 0x40000003u));
  emit(&b, op_top(0x36d0) | GUARD | (2ull << 39) | (7ull << 48) | ((uint64_t)0x100 << 20) | ra(1) | rd(2)); /* LEA R2 = (R1 << 2) + 0x100 */
  emit(&b, MOV32I(5, 0xfffffff8u));
  emit(&b, op_top(0x5bd0) | GUARD | (2ull << 39) | (0ull << 48) | rb(5) | ra(1) | rd(3)); /* LEA R3, P0 = (R1 << 2) + R5 */
  emit(&b, op_top(0x36d0) | GUARD | (1ull << 45) | (4ull << 39) | (7ull << 48) | ((uint64_t)0x1000 << 20) | ra(1) | rd(4)); /* LEA.NEG */
  emit(&b, EXIT());
  load(&b);
  sm_thread_reset(&g_thread, 1);
  CHECK(run(), "LEA program runs");
  CHECK(g_thread.r[2][0] == 0x0000010cu, "LEA %08x", g_thread.r[2][0]);
  CHECK(g_thread.r[3][0] == 0x00000004u, "LEA %08x", g_thread.r[3][0]);
  CHECK((g_thread.p[0] & 1u) != 0, "LEA carry out");
  CHECK(g_thread.r[4][0] == 0x1000u - 0x30u, "LEA.NEG %08x", g_thread.r[4][0]);
}

/* LEA with a negative immediate: the immediate's sign is bit 56, so the
 * opcode's top bits read 0x37d0, not 0x36d0. Tears of the Kingdom's Depths
 * terrain vertex programs use this word (R3 = (R5 << 13) - 0x20000);
 * undecoded, they could not run on the GPU and millions of vertices a
 * second were shaded on the CPU (0.5 fps). */
#define TOTK_LEA_NEG_IMM 0x37d706e000070503ull
static void test_lea_negative_immediate(void) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, MOV32I(5, 0x40u));
  emit(&b, TOTK_LEA_NEG_IMM);
  emit(&b, EXIT());
  load(&b);
  CHECK(g_prog.unknown_ops == 0, "LEA with a negative immediate decodes");
  sm_thread_reset(&g_thread, 1);
  CHECK(run(), "LEA program runs");
  CHECK(g_thread.r[3][0] == 0x60000u, "LEA (0x40 << 13) - 0x20000: %08x", g_thread.r[3][0]);
}

/* ISCADD.CC carries into an IADD.X: a 64-bit pointer plus a scaled index
 * (0x10_fffffff0 + (4 << 4) = 0x11_00000030). */
static void test_iscadd_carry(void) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, MOV32I(1, 0xfffffff0u));
  emit(&b, MOV32I(2, 4u));
  emit(&b, MOV32I(5, 0x10u));
  emit(&b, op_top(0x5c18) | GUARD | (1ull << 47) | (4ull << 39) | rb(1) | ra(2) | rd(3)); /* ISCADD.CC R3 = (R2 << 4) + R1 */
  emit(&b, op_top(0x5c10) | GUARD | (1ull << 43) | rb(5) | ra(RZ) | rd(4));               /* IADD.X R4 = RZ + R5 + CF */
  emit(&b, EXIT());
  load(&b);
  sm_thread_reset(&g_thread, 1);
  CHECK(run(), "ISCADD program runs");
  CHECK(g_thread.r[3][0] == 0x30u, "ISCADD.CC low %08x", g_thread.r[3][0]);
  CHECK(g_thread.r[4][0] == 0x11u, "IADD.X takes ISCADD.CC's carry: %08x", g_thread.r[4][0]);
}

/* ATOM / RED on global memory: each lane updates in turn (a warp's own
 * adds accumulate), ATOM returns the old value, RED.MIN.S32 keeps the
 * smallest signed value. */
static uint8_t g_global[64];
static bool global_read(void *user, uint64_t va, void *out, uint32_t size) {
  (void)user;
  if (va + size > sizeof(g_global)) return false;
  memcpy(out, g_global + va, size);
  return true;
}
static bool global_write(void *user, uint64_t va, const void *src, uint32_t size) {
  (void)user;
  if (va + size > sizeof(g_global)) return false;
  memcpy(g_global + va, src, size);
  return true;
}

static void test_atomics(void) {
  memset(g_global, 0, sizeof(g_global));
  const int32_t start = 10;
  memcpy(g_global + 16, &start, 4);
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, MOV32I(2, 0));                                                        /* address 0 */
  emit(&b, MOV32I(5, 3));                                                        /* operand */
  emit(&b, op_top(0xed00) | GUARD | ((uint64_t)5 << 20) | ra(2) | rd(6));        /* ATOM.ADD.U32 R6, [R2], R5 */
  emit(&b, MOV32I(7, (uint32_t)-4));
  emit(&b, op_top(0xebf8) | GUARD | (1ull << 20) | (1ull << 23) | ((uint64_t)16 << 28) | ra(2) | rd(7)); /* RED.MIN.S32 [R2+16], R7 */
  emit(&b, EXIT());
  load(&b);
  sm_thread_reset(&g_thread, 4);
  Sm_Env env = make_env();
  env.global_read = global_read;
  env.global_write = global_write;
  CHECK(sm_run(&g_prog, &env, &g_thread), "atomics program runs");
  uint32_t sum = 0;
  int32_t minimum = 0;
  memcpy(&sum, g_global, 4);
  memcpy(&minimum, g_global + 16, 4);
  CHECK(sum == 12u, "ATOM.ADD over 4 lanes: %u", sum);
  for (uint32_t l = 0; l < 4u; l++) CHECK(g_thread.r[6][l] == 3u * l, "ATOM lane %u old %u", l, g_thread.r[6][l]);
  CHECK(minimum == -4, "RED.MIN.S32: %d", minimum);
}

/* LDG.E sizes: .128 (6) and .U.128 (7) both fill four registers; .64 two.
 * Tears of the Kingdom's lighting loads its exposure pair as two .U.128
 * vectors - read as one word, green and blue kept stale registers and the
 * picture turned red. */
static void test_global_load_sizes(void) {
  for (uint32_t i = 0; i < 16u; i++) {
    const float v = (float)(i + 1u);
    memcpy(g_global + 4u * i, &v, 4);
  }
  static const struct { uint32_t size, words; } cases[] = {{5, 2}, {6, 4}, {7, 4}};
  for (uint32_t k = 0; k < 3u; k++) {
    Builder b;
    begin(&b, SM_STAGE_VERTEX);
    emit(&b, MOV32I(2, 16));
    emit(&b, MOV32I(3, 0));
    for (uint32_t r = 8; r < 12u; r++) emit(&b, MOV32I(r, 0xdeadbeefu));
    emit(&b, op_top(0xeed0) | GUARD | ((uint64_t)cases[k].size << 48) | (1ull << 45) | ra(2) | rd(8)); /* LDG.E R8, [R2] */
    emit(&b, EXIT());
    load(&b);
    sm_thread_reset(&g_thread, 1);
    Sm_Env env = make_env();
    env.global_read = global_read;
    CHECK(sm_run(&g_prog, &env, &g_thread), "LDG size %u runs", cases[k].size);
    for (uint32_t w = 0; w < 4u; w++) {
      const uint32_t want = w < cases[k].words ? f_bits((float)(5u + w)) : 0xdeadbeefu;
      CHECK(g_thread.r[8 + w][0] == want, "LDG size %u word %u: %08x", cases[k].size, w, g_thread.r[8 + w][0]);
    }
  }
}

/* Screen-space derivatives the way nouveau builds them: SHFL.BFLY to the
 * quad neighbour, then FSWZADD with QUADOP(SUB, SUBR, SUB, SUBR) for
 * dFdx and QUADOP(SUB, SUB, SUBR, SUBR) for dFdy; SHFL.IDX broadcasts a
 * quad's first lane. Lanes 4q..4q+3 hold f(x, y) = 3x + 5y + 100q. */
#define SHFL_QUAD 0x1c03u /* segment mask 0x1c, clamp 3 */
static uint64_t SHFL_I(uint32_t d, uint32_t a, uint32_t mode, uint32_t lane) {
  return op_top(0xef10) | (PT << 48) | GUARD | ((uint64_t)mode << 30) | (1ull << 29) | (1ull << 28) |
         ((uint64_t)SHFL_QUAD << 34) | ((uint64_t)lane << 20) | ra(a) | rd(d);
}
static uint64_t FSWZADD(uint32_t d, uint32_t a, uint32_t b, uint32_t mask) {
  return op_top(0x50f8) | GUARD | ((uint64_t)mask << 28) | rb(b) | ra(a) | rd(d);
}

static void test_derivatives(void) {
  Builder b;
  begin(&b, SM_STAGE_PIXEL);
  emit(&b, ALD(0, SM_ATTR_GENERIC, 1));
  emit(&b, SHFL_I(1, 0, 3, 1)); /* BFLY ^1: horizontal neighbour */
  emit(&b, FSWZADD(2, 0, 1, 0x99));
  emit(&b, SHFL_I(3, 0, 3, 2)); /* BFLY ^2: vertical neighbour */
  emit(&b, FSWZADD(4, 0, 3, 0xA5));
  emit(&b, SHFL_I(5, 0, 0, 0)); /* IDX 0 within the quad */
  emit(&b, EXIT());
  load(&b);
  CHECK(g_prog.uses_quads, "SHFL/FSWZADD mark the program as quad-based");
  sm_thread_reset(&g_thread, SM_LANES);
  for (uint32_t l = 0; l < SM_LANES; l++) {
    const uint32_t q = l >> 2, x = l & 1u, y = (l >> 1) & 1u;
    g_thread.attr_in[SM_ATTR_GENERIC / 4u][l] = (uint32_t)f_bits(3.0f * (float)x + 5.0f * (float)y + 100.0f * (float)q);
  }
  CHECK(run(), "derivative program runs");
  for (uint32_t l = 0; l < SM_LANES; l++) {
    CHECK(as_f(g_thread.r[2][l]) == 3.0f, "lane %u dFdx %f", l, (double)as_f(g_thread.r[2][l]));
    CHECK(as_f(g_thread.r[4][l]) == 5.0f, "lane %u dFdy %f", l, (double)as_f(g_thread.r[4][l]));
    CHECK(as_f(g_thread.r[5][l]) == 100.0f * (float)(l >> 2), "lane %u quad broadcast %f", l, (double)as_f(g_thread.r[5][l]));
  }
}

/* Control flow honours its condition-code test: EXIT.F and the VTG-
 * culling conditions (FCSM_TR, NVN's vertex prologues) fall through, EXIT
 * (T) ends. VOTE.VTG decodes as a no-op. */
static uint64_t EXIT_CC(uint32_t cc) { return op_top(0xe300) | GUARD | (uint64_t)cc; }

static void test_conditional_exit(void) {
  static const uint32_t falls_through[] = {0x00 /* F */, 0x1c /* FCSM_TR */};
  for (uint32_t i = 0; i < 2u; i++) {
    Builder b;
    begin(&b, SM_STAGE_VERTEX);
    emit(&b, MOV32I(0, 1));
    emit(&b, op_top(0x50e2) | GUARD | 0x432111170000ull); /* VOTE.VTG */
    emit(&b, EXIT_CC(falls_through[i]));
    emit(&b, MOV32I(0, 2));
    emit(&b, EXIT());
    load(&b);
    CHECK(g_prog.unknown_ops == 0, "VOTE.VTG decodes");
    sm_thread_reset(&g_thread, 1);
    CHECK(run(), "conditional-exit program runs");
    CHECK(g_thread.r[0][0] == 2u, "EXIT with cc 0x%x falls through (r0=%u)", falls_through[i], g_thread.r[0][0]);
  }
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, MOV32I(0, 1));
  emit(&b, EXIT_CC(0x0f));
  emit(&b, MOV32I(0, 2));
  emit(&b, EXIT());
  load(&b);
  sm_thread_reset(&g_thread, 1);
  CHECK(run() && g_thread.r[0][0] == 1u, "EXIT (T) ends the program");
}

/* FSET RZ.CC sets the condition code a following BRA CC.NEU tests:
 * compilers emit it purely to feed the branch (Breath of the Wild's sky
 * scattering LUT; without it the ground-hit path ran for rays looking
 * up). r1 < 0 makes the FSET result non-zero (Z clear), so the branch
 * skips the second MOV. */
#define FSET_CC (1ull << 47)
#define COND_LT 1u
#define CC_NEU 13u
static uint64_t FSET_R(uint32_t d, uint32_t a, uint32_t b, uint32_t cond) {
  return op_top(0x5800) | GUARD | ((uint64_t)cond << 48) | (PT << 39) | rb(b) | ra(a) | rd(d);
}

static void test_fset_cc_branch(void) {
  for (uint32_t pass = 0; pass < 2u; pass++) {
    Builder b;
    begin(&b, SM_STAGE_PIXEL);
    emit(&b, MOV32I(0, 1));
    emit(&b, FSET_R((uint32_t)RZ, 1, (uint32_t)RZ, COND_LT) | FSET_CC);
    const uint32_t bra_at = next_index(&b);
    emit(&b, 0); /* BRA CC.NEU done */
    emit(&b, MOV32I(0, 2));
    const uint32_t done_at = next_index(&b);
    emit(&b, EXIT());
    const uint64_t w = (BRA(offset_to(bra_at, done_at), (uint32_t)PT, false) & ~0x1full) | CC_NEU;
    memcpy(b.bytes + SM_SPH_BYTES + 8u * bra_at, &w, 8);
    load(&b);
    sm_thread_reset(&g_thread, 1);
    g_thread.r[1][0] = f_bits(pass ? -1.0f : 1.0f);
    CHECK(run(), "FSET.CC program runs (pass %u)", pass);
    CHECK(g_thread.r[0][0] == (pass ? 1u : 2u), "FSET.CC r1 %s 0: branch %s (r0=%u)", pass ? "<" : ">=",
          pass ? "taken" : "not taken", g_thread.r[0][0]);
  }
}

/* Half-precision pairs: each vector runs `insn` with R0 = a, R1 = b,
 * R2 = c, R3 = d (the destination, or HFMA2.32I's addend), c[2][0x10] =
 * cb, then checks R3 and, for HSETP2, P0/P1. Halves are written
 * (high << 16) | low. */
#define H2(hi, lo) (((uint32_t)(hi) << 16) | (uint32_t)(lo))
#define HF_0 0x0000u
#define HF_QUARTER 0x3400u
#define HF_HALF 0x3800u
#define HF_ONE 0x3c00u
#define HF_ONE_HALF 0x3e00u
#define HF_TWO 0x4000u
#define HF_TWO_QUARTER 0x4080u
#define HF_THREE 0x4200u
#define HF_FOUR 0x4400u
#define HF_FOUR_QUARTER 0x4440u
#define HF_FIVE 0x4500u
#define HF_INF 0x7c00u
#define NO_PRED 0xffu

typedef struct Half_Vector {
  const char *name;
  uint64_t insn;
  uint32_t a, b, c, d, cb;
  uint32_t expect_d;
  uint8_t expect_p0, expect_p1; /* NO_PRED: not checked */
} Half_Vector;

/* 9-bit halves of a paired immediate: the top bits of an f16. */
static uint64_t h_imm(uint32_t hi, uint32_t lo) {
  return ((uint64_t)((lo >> 6) & 0x1ffu) << 20) | ((uint64_t)((hi >> 6) & 0x1ffu) << 30);
}

static void test_half_precision(void) {
  const uint64_t base = GUARD | ra(0) | rd(3);
  const Half_Vector vectors[] = {
      {"HADD2 reg", op_top(0x5d10) | base | rb(1), H2(HF_TWO, HF_ONE), H2(HF_ONE, HF_HALF), 0, 0, 0,
       H2(HF_THREE, HF_ONE_HALF), NO_PRED, NO_PRED},
      {"HADD2 reg -b.H1_H1", op_top(0x5d10) | base | rb(1) | (1ull << 31) | (3ull << 28), H2(HF_TWO, HF_ONE),
       H2(HF_ONE, HF_HALF), 0, 0, 0, H2(HF_ONE, HF_0), NO_PRED, NO_PRED},
      {"HADD2 reg MRG_H1", op_top(0x5d10) | base | rb(1) | (3ull << 49), H2(HF_TWO, HF_ONE), H2(HF_ONE, HF_HALF), 0,
       0x1234abcdu, 0, H2(HF_THREE, 0xabcdu), NO_PRED, NO_PRED},
      {"HADD2 reg F32 merge", op_top(0x5d10) | base | rb(1) | (1ull << 49), H2(HF_TWO, HF_ONE), H2(HF_ONE, HF_HALF),
       0, 0, 0, (uint32_t)f_bits(1.5f), NO_PRED, NO_PRED},
      {"HMUL2 cbuf (f32 b)", op_top(0x7880) | base | cbuf(2, 0x10), H2(HF_TWO, HF_ONE), 0, 0, 0,
       (uint32_t)f_bits(2.0f), H2(HF_FOUR, HF_TWO), NO_PRED, NO_PRED},
      {"HMUL2 imm", op_top(0x7800) | base | h_imm(HF_TWO, HF_HALF), H2(HF_TWO, HF_ONE), 0, 0, 0, 0,
       H2(HF_FOUR, HF_HALF), NO_PRED, NO_PRED},
      {"HMUL2 reg FMZ (0 * inf = 0)", op_top(0x5d08) | base | rb(1) | (2ull << 39), H2(HF_INF, HF_0),
       H2(HF_0, HF_INF), 0, 0, 0, H2(HF_0, HF_0), NO_PRED, NO_PRED},
      {"HFMA2 reg", op_top(0x5d00) | base | rb(1) | rc(2), H2(HF_TWO, HF_ONE), H2(HF_ONE, HF_HALF),
       H2(HF_ONE, HF_ONE), 0, 0, H2(HF_THREE, HF_ONE_HALF), NO_PRED, NO_PRED},
      {"HFMA2 rc (b = Rc, c = f32 cbuf)", op_top(0x6080) | base | rc(2) | cbuf(2, 0x10), H2(HF_TWO, HF_ONE), 0,
       H2(HF_TWO, HF_TWO), 0, (uint32_t)f_bits(1.0f), H2(HF_FIVE, HF_THREE), NO_PRED, NO_PRED},
      {"HFMA2.32I (c = Rd)", op_top(0x2800) | base | ((uint64_t)H2(HF_TWO, HF_TWO) << 20), H2(HF_TWO, HF_ONE), 0, 0,
       H2(HF_QUARTER, HF_QUARTER), 0, H2(HF_FOUR_QUARTER, HF_TWO_QUARTER), NO_PRED, NO_PRED},
      {"HSET2 reg GT", op_top(0x5d18) | base | rb(1) | (PT << 39) | (4ull << 35), H2(HF_TWO, HF_ONE),
       H2(HF_ONE_HALF, HF_ONE_HALF), 0, 0, 0, H2(0xffffu, 0), NO_PRED, NO_PRED},
      {"HSET2 reg GT.BF", op_top(0x5d18) | base | rb(1) | (PT << 39) | (4ull << 35) | (1ull << 49),
       H2(HF_TWO, HF_ONE), H2(HF_ONE_HALF, HF_ONE_HALF), 0, 0, 0, H2(HF_ONE, 0), NO_PRED, NO_PRED},
      {"HSETP2 reg GT", op_top(0x5d20) | GUARD | ra(0) | rb(1) | (PT << 39) | (4ull << 35) | (0ull << 3) | 1ull,
       H2(HF_TWO, HF_ONE), H2(HF_ONE_HALF, HF_ONE_HALF), 0, 0, 0, 0, 0, 1},
      {"HSETP2 reg GT.H_AND", op_top(0x5d20) | GUARD | ra(0) | rb(1) | (PT << 39) | (4ull << 35) | (1ull << 49) | 1ull,
       H2(HF_TWO, HF_ONE), H2(HF_HALF, HF_HALF), 0, 0, 0, 0, 1, 0}, /* both true: P0 = and, P1 = !and */
  };
  for (uint32_t i = 0; i < sizeof(vectors) / sizeof(vectors[0]); i++) {
    const Half_Vector *v = &vectors[i];
    Builder b;
    begin(&b, SM_STAGE_VERTEX);
    emit(&b, MOV32I(0, v->a));
    emit(&b, MOV32I(1, v->b));
    emit(&b, MOV32I(2, v->c));
    emit(&b, MOV32I(3, v->d));
    emit(&b, v->insn);
    emit(&b, EXIT());
    load(&b);
    CHECK(g_prog.unknown_ops == 0, "%s decodes", v->name);
    put_cb(1, 0x10, v->cb);
    sm_thread_reset(&g_thread, 1);
    CHECK(run(), "%s runs", v->name);
    if (v->expect_p0 == NO_PRED) {
      CHECK(g_thread.r[3][0] == v->expect_d, "%s: R3 %08x, want %08x", v->name, g_thread.r[3][0], v->expect_d);
    } else {
      CHECK((g_thread.p[0] & 1u) == v->expect_p0 && (g_thread.p[1] & 1u) == v->expect_p1, "%s: P0 %u P1 %u", v->name,
            (unsigned)(g_thread.p[0] & 1u), (unsigned)(g_thread.p[1] & 1u));
    }
  }
}

/* The FMZ multiply mode (FMUL @44, FFMA / FMUL32I / FFMA32I @53): a zero
 * factor gives zero even against infinity, so FFMA leaves just c. */
static void test_fmz(void) {
  const uint64_t base = GUARD | ra(0) | rd(3);
  const uint32_t inf = 0x7f800000u, one = (uint32_t)f_bits(1.0f);
  const Half_Vector vectors[] = {
      {"FMUL reg FMZ (inf * 0 = 0)", op_top(0x5c68) | base | rb(1) | ((uint64_t)MUL_MODE_FMZ << FMUL_MODE_BIT), inf, 0, 0,
       0, 0, 0, NO_PRED, NO_PRED},
      {"FMUL reg FMZ (2 * 3 = 6)", op_top(0x5c68) | base | rb(1) | ((uint64_t)MUL_MODE_FMZ << FMUL_MODE_BIT),
       (uint32_t)f_bits(2.0f), (uint32_t)f_bits(3.0f), 0, 0, 0, (uint32_t)f_bits(6.0f), NO_PRED, NO_PRED},
      {"FFMA reg FMZ (inf * 0 + 1 = 1)", op_top(0x5980) | base | rb(1) | rc(2) | ((uint64_t)MUL_MODE_FMZ << FFMA_MODE_BIT),
       inf, 0, one, 0, 0, one, NO_PRED, NO_PRED},
      {"FMUL32I FMZ (inf * 0 = 0)", op_top(0x1e00) | base | ((uint64_t)MUL_MODE_FMZ << FFMA_MODE_BIT), inf, 0, 0, 0, 0, 0,
       NO_PRED, NO_PRED},
      {"FFMA32I FMZ (inf * 0 + Rd = Rd)", op_top(0x0c00) | base | ((uint64_t)MUL_MODE_FMZ << FFMA_MODE_BIT), inf, 0, 0,
       one, 0, one, NO_PRED, NO_PRED},
  };
  for (uint32_t i = 0; i < sizeof(vectors) / sizeof(vectors[0]); i++) {
    const Half_Vector *v = &vectors[i];
    Builder b;
    begin(&b, SM_STAGE_VERTEX);
    emit(&b, MOV32I(0, v->a));
    emit(&b, MOV32I(1, v->b));
    emit(&b, MOV32I(2, v->c));
    emit(&b, MOV32I(3, v->d));
    emit(&b, v->insn);
    emit(&b, EXIT());
    load(&b);
    CHECK(g_prog.unknown_ops == 0, "%s decodes", v->name);
    sm_thread_reset(&g_thread, 1);
    CHECK(run(), "%s runs", v->name);
    CHECK(g_thread.r[3][0] == v->expect_d, "%s: R3 %08x, want %08x", v->name, g_thread.r[3][0], v->expect_d);
  }
}

/* FFMA and FFMA32I are fused - one rounding, as the hardware's: (1 + 2^-12)^2
 * is 1 + 2^-11 + 2^-24, a tie that rounds to 1 + 2^-11 on its own, so
 * subtracting 1 + 2^-11 gives 2^-24 fused and 0 rounded twice. */
#define FUSED_A 0x3f800800u      /* 1 + 2^-12 */
#define FUSED_C 0xbf801000u      /* -(1 + 2^-11) */
#define FUSED_RESULT 0x33800000u /* 2^-24 */
#define FFMA32I_IMM_SHIFT 20u
static void test_ffma_fused(void) {
  const uint64_t base = GUARD | ra(0) | rd(3);
  const Half_Vector vectors[] = {
      {"FFMA reg fused", op_top(0x5980) | base | rb(1) | rc(2), FUSED_A, FUSED_A, FUSED_C, 0, 0, FUSED_RESULT, NO_PRED,
       NO_PRED},
      {"FFMA32I fused", op_top(0x0c00) | base | ((uint64_t)FUSED_A << FFMA32I_IMM_SHIFT), FUSED_A, 0, 0, FUSED_C, 0,
       FUSED_RESULT, NO_PRED, NO_PRED},
  };
  for (uint32_t i = 0; i < sizeof(vectors) / sizeof(vectors[0]); i++) {
    const Half_Vector *v = &vectors[i];
    Builder b;
    begin(&b, SM_STAGE_VERTEX);
    emit(&b, MOV32I(0, v->a));
    emit(&b, MOV32I(1, v->b));
    emit(&b, MOV32I(2, v->c));
    emit(&b, MOV32I(3, v->d));
    emit(&b, v->insn);
    emit(&b, EXIT());
    load(&b);
    CHECK(g_prog.unknown_ops == 0, "%s decodes", v->name);
    sm_thread_reset(&g_thread, 1);
    CHECK(run(), "%s runs", v->name);
    CHECK(g_thread.r[3][0] == v->expect_d, "%s: R3 %08x, want %08x", v->name, g_thread.r[3][0], v->expect_d);
  }
}

int main(void) {
  test_float_arith();
  test_integer_arith();
  test_branches();
  test_loop();
  test_attributes_and_select();
  test_pset();
  test_pixel_ops();
  test_kill_and_header();
  test_extent();
  test_divergence();
  test_indirect_branch();
  test_funnel_shift();
  test_vmnmx();
  test_lea();
  test_lea_negative_immediate();
  test_iscadd_carry();
  test_atomics();
  test_global_load_sizes();
  test_derivatives();
  test_conditional_exit();
  test_fset_cc_branch();
  test_half_precision();
  test_fmz();
  test_ffma_fused();
  if (g_failures) {
    fprintf(stderr, "maxwell_shader_test: %d failure(s)\n", g_failures);
    return 1;
  }
  printf("maxwell_shader_test: ok\n");
  return 0;
}

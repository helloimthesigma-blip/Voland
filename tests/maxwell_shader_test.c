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
static Sm_Tex_Request g_last_request;

static void fake_texture(void *user, const Sm_Tex_Request *req, uint32_t out[4]) {
  (void)user;
  g_last_request = *req;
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

/* ---- texture operands (the vector forms' register layout) ---------- */

/* Fields per envytools gm107 and NAK sm50.rs: array 28, dimension 29-30
 * (3: cube), mask 31-34. */
#define TEX_2D (1ull << 29)
#define TEX_CUBE (3ull << 29)
#define TEX_ARRAY (1ull << 28)
#define TEX_RGBA (15ull << 31)
#define TEX_DC (1ull << 50)
#define TEX_REGS 8u
#define TEX_HANDLE 0x00300004u
/* Runs `op` with R4.. = regs (floats and integers as bits), Ra = R4. */
static const Sm_Tex_Request *texture_request(uint64_t top, uint64_t fields, uint32_t b_reg, const uint32_t regs[TEX_REGS]) {
  Builder b;
  begin(&b, SM_STAGE_PIXEL);
  emit(&b, op_top(top) | GUARD | fields | rb(b_reg) | ra(4) | rd(0));
  emit(&b, EXIT());
  load(&b);
  put_cb(0, 0, TEX_HANDLE);
  sm_thread_reset(&g_thread, 1);
  for (uint32_t i = 0; i < TEX_REGS; i++) g_thread.r[4u + i][0] = regs[i];
  memset(&g_last_request, 0xff, sizeof(g_last_request));
  CHECK(run() && g_prog.unknown_ops == 0, "texture op %04x runs", (unsigned)top);
  return &g_last_request;
}
static bool coords_are(const Sm_Tex_Request *q, float x, float y) { return q->coords[0] == x && q->coords[1] == y; }

static void test_texture_operands(void) {
  const uint32_t x = (uint32_t)f_bits(0.25f), y = (uint32_t)f_bits(0.75f), z = (uint32_t)f_bits(0.5f);
  /* TLD4 AOFFI (54-55 = 1): one signed byte per axis (NAK packs a gather's
   * offset 8,8, every other one 4,4), the depth reference after it. */
  static const struct { uint32_t packed; int32_t x, y; } offsets[] = {
      {0x0100u, 0, 1}, {0x0101u, 1, 1}, {0xffffu, -1, -1}, {0x1fe0u, -32, 31}};
  for (uint32_t i = 0; i < 4u; i++) {
    const uint32_t regs[TEX_REGS] = {x, y, offsets[i].packed, z};
    const Sm_Tex_Request *q = texture_request(0xc838, (1ull << 54) | TEX_DC | TEX_2D | TEX_RGBA, 6, regs);
    CHECK(q->kind == SM_TEX_GATHER && coords_are(q, 0.25f, 0.75f) && q->has_offset && !q->has_texel_offsets &&
              q->offset[0] == offsets[i].x && q->offset[1] == offsets[i].y && q->shadow && q->dref == 0.5f,
          "TLD4 offset %04x: (%d, %d), reference %f", offsets[i].packed, q->offset[0], q->offset[1], q->dref);
  }
  /* PTP (2): four (x, y) byte pairs in two registers, then the reference. */
  static const int8_t pairs[4][2] = {{1, 2}, {3, -4}, {-32, 31}, {-1, 0}};
  const uint32_t ptp[TEX_REGS] = {5, x, y, 0xfc030201u, 0x00ff1fe0u, z};
  const Sm_Tex_Request *q = texture_request(0xc838, (2ull << 54) | (3ull << 56) | TEX_DC | TEX_ARRAY | TEX_2D | TEX_RGBA, 7, ptp);
  CHECK(q->has_texel_offsets && !q->has_offset && memcmp(q->texel_offset, pairs, sizeof(pairs)) == 0, "TLD4 PTP offsets");
  CHECK(q->layer == 5.0f && coords_are(q, 0.25f, 0.75f) && q->dref == 0.5f && q->gather_component == 3u,
        "TLD4 PTP: the reference after both offset registers (%f)", q->dref);
  /* TXD: coordinates, then the array index (low half) and the offset's
   * nibbles (high half) in one register - not TEX's order. */
  const uint32_t txd[TEX_REGS] = {x, y, 0x00f20007u, z};
  q = texture_request(0xde38, (1ull << 35) | TEX_ARRAY | TEX_2D | TEX_RGBA, 7, txd);
  CHECK(q->kind == SM_TEX_SAMPLE && q->array && q->layer == 7.0f && coords_are(q, 0.25f, 0.75f) && q->has_offset &&
            q->offset[0] == 2 && q->offset[1] == -1,
        "TXD: layer %f, offset (%d, %d)", q->layer, q->offset[0], q->offset[1]);
  q = texture_request(0xde38, TEX_CUBE | TEX_RGBA, 7, (const uint32_t[TEX_REGS]){x, y, z, z});
  CHECK(q->cube && coords_are(q, 0.25f, 0.75f) && q->coords[2] == 0.5f && !q->has_offset && q->layer == 0.0f, "TXD cube");
  /* TXQ: the level in Ra. */
  q = texture_request(0xdf48, (1ull << 22) | TEX_RGBA, 0, (const uint32_t[TEX_REGS]){3});
  CHECK(q->kind == SM_TEX_QUERY_DIMS && q->ilod == 3 && q->handle == TEX_HANDLE, "TXQ level %d", q->ilod);
  /* Bindless forms: the handle is Rb's first register, TXD.B's and TXQ.B's Ra's. */
  q = texture_request(0xdd38, (1ull << 55) | (1ull << 35) | TEX_2D | TEX_RGBA, 6, (const uint32_t[TEX_REGS]){10, 11, 0x123u, 2, 0xf1u});
  CHECK(q->kind == SM_TEX_FETCH && q->handle == 0x123u && q->icoords[0] == 10 && q->icoords[1] == 11 && q->ilod == 2 &&
            q->offset[0] == 1 && q->offset[1] == -1,
        "TLD.B: handle %x, level %d", q->handle, q->ilod);
  q = texture_request(0xdef8, (2ull << 36) | (2ull << 38) | TEX_DC | TEX_2D | TEX_RGBA, 6,
                      (const uint32_t[TEX_REGS]){x, y, 0x123u, 0xfc030201u, 0x00ff1fe0u, z});
  CHECK(q->handle == 0x123u && q->gather_component == 2u && memcmp(q->texel_offset, pairs, sizeof(pairs)) == 0 && q->dref == 0.5f,
        "TLD4.B: handle %x, component %u", q->handle, q->gather_component);
  q = texture_request(0xde78, TEX_ARRAY | TEX_2D | TEX_RGBA, 8, (const uint32_t[TEX_REGS]){0x123u, x, y, 7});
  CHECK(q->handle == 0x123u && q->layer == 7.0f && coords_are(q, 0.25f, 0.75f), "TXD.B: handle %x", q->handle);
  q = texture_request(0xdf50, (1ull << 22) | TEX_RGBA, 0, (const uint32_t[TEX_REGS]){0x123u, 3});
  CHECK(q->handle == 0x123u && q->ilod == 3 && q->kind == SM_TEX_QUERY_DIMS, "TXQ.B: handle %x, level %d", q->handle, q->ilod);
  CHECK(g_prog.uses_bindless_textures && sm_is_bindless_texture_op(g_prog.insns[1].op), "TXQ.B is bindless");
  /* TMML (no derivatives here): 0, whatever the texture unit says, but the
   * texture is named - the GPU renderer's probe binds it. */
  q = texture_request(0xdf60, TEX_2D | (3ull << 31), 6, (const uint32_t[TEX_REGS]){x, y, 0x123u});
  CHECK(q->kind == SM_TEX_QUERY_LOD && q->handle == 0x123u && g_thread.r[0][0] == 0u && g_thread.r[1][0] == 0u, "TMML.B reads 0");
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


/* How much of a constant buffer an indexed load can reach: the table it
 * clamps its index to, else the whole buffer. */
#define TABLE_SLOT 2u
#define TABLE_FIRST 0x10u
#define TABLE_LAST 3u /* the last index */
#define P0_GUARD_CLEAR (~(7ull << 16))
static uint64_t IMNMX_I(uint32_t d, uint32_t a, uint32_t imm) { /* unsigned, the minimum */
  return op_top(0x3820) | GUARD | (PT << 39) | ((uint64_t)imm << 20) | ra(a) | rd(d);
}

static void test_table_extent(void) {
  const uint64_t clamp = IMNMX_I(2, 1, TABLE_LAST), shift = SHL_I(3, 2, 2), load_word = LDC(4, 3, TABLE_SLOT, TABLE_FIRST);
  const uint64_t nop = 0x50b0000000070f00ull;
  const uint32_t table = TABLE_FIRST + 4u * (TABLE_LAST + 1u);
  const struct {
    const char *name;
    uint64_t code[5];
    uint32_t extent;
  } k_cases[] = {
      {"clamped", {clamp, shift, load_word}, table},
      {"clamped, a NOP between", {clamp, nop, shift, nop, load_word}, table},
      {"clamped, 128 bits", {clamp, shift, load_word | (2ull << 48)}, table + 12u},
      {"clamped, one byte", {clamp, shift, load_word & ~(4ull << 48)}, table - 3u},
      {"no index", {LDC(4, (uint32_t)RZ, TABLE_SLOT, TABLE_FIRST)}, TABLE_FIRST + 4u},
      {"no clamp", {shift, load_word}, SM_CBUF_BYTES},
      {"not shifted", {clamp, LDC(4, 2, TABLE_SLOT, TABLE_FIRST)}, SM_CBUF_BYTES},
      {"a signed minimum", {clamp | (1ull << 48), shift, load_word}, SM_CBUF_BYTES},
      {"the maximum", {clamp | (1ull << 42), shift, load_word}, SM_CBUF_BYTES},
      {"chosen by P0", {clamp & ~(PT << 39), shift, load_word}, SM_CBUF_BYTES},
      {"part of a 64-bit minimum", {clamp | (1ull << 43), shift, load_word}, SM_CBUF_BYTES},
      {"a predicated clamp", {clamp & P0_GUARD_CLEAR, shift, load_word}, SM_CBUF_BYTES},
      {"a predicated shift", {clamp, shift & P0_GUARD_CLEAR, load_word}, SM_CBUF_BYTES},
      {"another register clamped", {IMNMX_I(5, 1, TABLE_LAST), shift, load_word}, SM_CBUF_BYTES},
      {"the index written since", {clamp, MOV32I(2, 9), shift, load_word}, SM_CBUF_BYTES},
      {"a wide load over it", {clamp, LDC(1, (uint32_t)RZ, 0, 0) | (2ull << 48), shift, load_word}, SM_CBUF_BYTES},
      {"a branch to its shift", {clamp, shift, load_word, BRA(-32, 0, false)}, SM_CBUF_BYTES},
      {"a branch to its load", {clamp, shift, load_word, BRA(-24, 0, false)}, SM_CBUF_BYTES},
      {"a branch to its clamp", {clamp, shift, load_word, BRA(-40, 0, false)}, table},
      {"a negative place", {clamp, shift, LDC(4, 3, TABLE_SLOT, 0xfff8u)}, SM_CBUF_BYTES},
      {"a clamp past the buffer", {IMNMX_I(2, 1, 0x7ffffu), shift, load_word}, SM_CBUF_BYTES},
      {"beside an unbounded one", {clamp, shift, load_word, LDC(4, 7, TABLE_SLOT, 0)}, SM_CBUF_BYTES},
  };
  for (uint32_t i = 0; i < sizeof(k_cases) / sizeof(k_cases[0]); i++) {
    Builder b;
    begin(&b, SM_STAGE_VERTEX);
    for (uint32_t k = 0; k < 5u && k_cases[i].code[k]; k++) emit(&b, k_cases[i].code[k]);
    emit(&b, EXIT());
    load(&b);
    CHECK(g_prog.unknown_ops == 0 && ((g_prog.cbuf_used >> TABLE_SLOT) & 1u), "%s: decodes", k_cases[i].name);
    CHECK(g_prog.cbuf_extent[TABLE_SLOT] == k_cases[i].extent, "%s: 0x%x bytes, not 0x%x", k_cases[i].name,
          g_prog.cbuf_extent[TABLE_SLOT], k_cases[i].extent);
  }
  /* Whatever the index, no load goes past it. */
  for (uint32_t k = 0; k <= TABLE_LAST; k++) put_cb(1, TABLE_FIRST + 4u * k, 100u + k);
  static const uint32_t k_index[] = {0, TABLE_LAST, TABLE_LAST + 1u, 0x40000000u, 0x7fffffffu, 0x80000000u, UINT32_MAX};
  for (uint32_t i = 0; i < sizeof(k_index) / sizeof(k_index[0]); i++) {
    Builder b;
    begin(&b, SM_STAGE_VERTEX);
    emit(&b, MOV32I(1, k_index[i]));
    emit(&b, clamp);
    emit(&b, shift);
    emit(&b, load_word);
    emit(&b, EXIT());
    load(&b);
    Sm_Env env = make_env();
    env.cbuf_size[TABLE_SLOT] = g_prog.cbuf_extent[TABLE_SLOT];
    sm_thread_reset(&g_thread, 1);
    const uint32_t want = 100u + (k_index[i] < TABLE_LAST ? k_index[i] : TABLE_LAST);
    CHECK(sm_run(&g_prog, &env, &g_thread) && g_thread.r[4][0] == want, "index 0x%x: %u, not %u", k_index[i], g_thread.r[4][0], want);
  }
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
 * 64-bit shifts compile on NVN. Types: 0 = 32-bit, 2 = U64, 3 = S64 (this
 * table once had the last two swapped). */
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
      {false, 4, 3, false, true, 0x00000000u, 0x80000000u, 0xf8000000u},  /* s64 .HI: arithmetic */
      {false, 36, 3, false, false, 0x00000000u, 0x80000000u, 0xf8000000u},
      {false, 4, 2, false, true, 0x00000000u, 0x80000000u, 0x08000000u},  /* u64 .HI: logical */
      {false, 64, 2, false, false, 0xffffffffu, 0xffffffffu, 0x00000000u},
      {false, 64, 3, false, false, 0xffffffffu, 0xffffffffu, 0xffffffffu},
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

/* LDC.IS (arrays of uniform blocks): the slot is the instruction's plus
 * Ra[31:16], the offset Ra[15:0] plus the immediate; a slot past 17 reads
 * 0. The decoder notes every slot it may reach. */
#define LDC_IS (2ull << 44)
static void test_ldc_segmented(void) {
  for (uint32_t i = 0; i < 64u; i++) {
    put_cb(0, i * 4u, 0x1000u + i);
    put_cb(1, i * 4u, 0x2000u + i); /* slot 2 */
  }
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, MOV32I(4, (2u << 16) | 8u));
  emit(&b, LDC(0, 4, 0, 4) | LDC_IS);                 /* c[2][12] */
  emit(&b, MOV32I(5, 16));
  emit(&b, LDC(1, 5, 2, 0x14) | LDC_IS);              /* c[2][36] */
  emit(&b, MOV32I(6, 18u << 16));
  emit(&b, MOV32I(2, 0xdeadbeefu));
  emit(&b, LDC(2, 6, 0, 0) | LDC_IS);                 /* slot 18: 0 */
  emit(&b, LDC(3, (uint32_t)RZ, 2, 8) | LDC_IS);      /* RZ: the instruction's own slot */
  emit(&b, EXIT());
  load(&b);
  CHECK(g_prog.unknown_ops == 0, "LDC.IS decodes");
  CHECK(g_prog.cbuf_used == (1u << SM_CBUF_SLOTS) - 1u, "every slot an LDC.IS may read is noted: %05x", g_prog.cbuf_used);
  sm_thread_reset(&g_thread, 1);
  CHECK(run(), "LDC.IS program runs");
  CHECK(g_thread.r[0][0] == 0x2003u, "c[0 + 2][8 + 4]: %08x", g_thread.r[0][0]);
  CHECK(g_thread.r[1][0] == 0x2009u, "c[2 + 0][16 + 20]: %08x", g_thread.r[1][0]);
  CHECK(g_thread.r[2][0] == 0u, "past the last slot: %08x", g_thread.r[2][0]);
  CHECK(g_thread.r[3][0] == 0x2002u, "c[2][8]: %08x", g_thread.r[3][0]);
  begin(&b, SM_STAGE_VERTEX); /* the plain form notes its own slot only */
  emit(&b, LDC(0, 4, 2, 0));
  emit(&b, EXIT());
  load(&b);
  CHECK(g_prog.cbuf_used == 1u << 2, "plain LDC's slots: %05x", g_prog.cbuf_used);
}

/* ATOMS: op at 52, size at 28 (u32, s32, u64, s64), signed word offset at
 * 30. ATOMS.CAS / ATOM.CAS: Rb the compared value, Rb + 1 the new one. */
static uint64_t ATOMS(uint32_t d, uint32_t a, uint32_t b, uint32_t op, uint32_t size, int32_t bytes) {
  return op_top(0xec00) | GUARD | ((uint64_t)op << 52) | ((uint64_t)((uint32_t)(bytes / 4) & 0x3fffffu) << 30) |
         ((uint64_t)size << 28) | rb(b) | ra(a) | rd(d);
}
static uint64_t ATOMS_CAS(uint32_t d, uint32_t a, uint32_t b, bool wide, int32_t bytes) {
  return op_top(wide ? 0xee50 : 0xee40) | GUARD | ((uint64_t)((uint32_t)(bytes / 4) & 0x3fffffu) << 30) | rb(b) | ra(a) | rd(d);
}
static uint64_t ATOM_CAS(uint32_t d, uint32_t a, uint32_t b, bool wide, int32_t bytes) {
  return op_top(wide ? 0xeef2 : 0xeef0) | GUARD | ((uint64_t)((uint32_t)bytes & 0xfffffu) << 28) | rb(b) | ra(a) | rd(d);
}

static void test_shared_atomics(void) {
  uint8_t shared[64];
  const struct {
    const char *name;
    uint32_t op, size;
    uint64_t before, operand, after;
  } cases[] = {
      {"ADD.U32", 0, 0, 0xffffffffu, 2, 1},
      {"MIN.U32", 1, 0, 0xffffffffu, 5, 5},
      {"MIN.S32", 1, 1, 0xffffffffu, 5, 0xffffffffu},
      {"MAX.S32", 2, 1, 0xffffffffu, 5, 5},
      {"INC", 3, 0, 7, 7, 0},           /* old >= operand wraps to 0 */
      {"INC below", 3, 0, 6, 7, 7},
      {"DEC", 4, 0, 0, 7, 7},           /* 0 wraps to the operand */
      {"DEC above", 4, 0, 9, 7, 7},
      {"AND", 5, 0, 0xf0f0u, 0xff00u, 0xf000u},
      {"OR", 6, 0, 0xf0f0u, 0xff00u, 0xfff0u},
      {"XOR", 7, 0, 0xf0f0u, 0xff00u, 0x0ff0u},
      {"EXCH", 8, 0, 1, 2, 2},
      {"ADD.U64", 0, 2, 0xffffffffull, 1, 0x100000000ull},
      {"MAX.S64", 2, 3, 0xffffffffffffffffull, 3, 3},
      {"MAX.U64", 2, 2, 0xffffffffffffffffull, 3, 0xffffffffffffffffull},
  };
  for (uint32_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    const uint32_t n = cases[i].size >= 2u ? 8u : 4u;
    Builder b;
    begin(&b, SM_STAGE_COMPUTE);
    emit(&b, MOV32I(2, 24));
    emit(&b, MOV32I(4, (uint32_t)cases[i].operand));
    emit(&b, MOV32I(5, (uint32_t)(cases[i].operand >> 32)));
    emit(&b, ATOMS(6, 2, 4, cases[i].op, cases[i].size, -8)); /* shared[16] */
    emit(&b, EXIT());
    load(&b);
    CHECK(g_prog.unknown_ops == 0 && !g_prog.stores_memory, "ATOMS.%s decodes", cases[i].name);
    memset(shared, 0, sizeof(shared));
    memcpy(shared + 16, &cases[i].before, n);
    Sm_Env env = make_env();
    env.shared = shared;
    env.shared_bytes = sizeof(shared);
    sm_thread_reset(&g_thread, 1);
    CHECK(sm_run(&g_prog, &env, &g_thread), "ATOMS.%s runs", cases[i].name);
    uint64_t after = 0, old = g_thread.r[6][0];
    if (n == 8u) old |= (uint64_t)g_thread.r[7][0] << 32;
    memcpy(&after, shared + 16, n);
    CHECK(after == cases[i].after && old == cases[i].before, "ATOMS.%s: memory %llx, old %llx", cases[i].name,
          (unsigned long long)after, (unsigned long long)old);
  }
  /* Lanes in turn; past the end reads 0 and writes nothing; CAS stores
   * only where the old value is the compared one. */
  Builder b;
  begin(&b, SM_STAGE_COMPUTE);
  emit(&b, MOV32I(2, 0));
  emit(&b, MOV32I(4, 3));
  emit(&b, ATOMS(6, 2, 4, 0, 0, 0));
  emit(&b, MOV32I(3, 64));
  emit(&b, MOV32I(7, 0xdeadbeefu));
  emit(&b, ATOMS(7, 3, 4, 0, 0, 0));
  emit(&b, MOV32I(10, 0));
  emit(&b, MOV32I(11, 0x55));
  emit(&b, ATOMS_CAS(8, 2, 10, false, 8)); /* 0 -> 0x55, once */
  emit(&b, MOV32I(12, 1));
  emit(&b, MOV32I(13, 2));
  emit(&b, MOV32I(14, 9));
  emit(&b, MOV32I(15, 10));
  emit(&b, ATOMS_CAS(16, 2, 12, true, 16)); /* 0x200000001 -> 0xa00000009 */
  emit(&b, EXIT());
  load(&b);
  CHECK(g_prog.unknown_ops == 0, "ATOMS.CAS decodes");
  memset(shared, 0, sizeof(shared));
  const uint64_t pair = 0x200000001ull;
  memcpy(shared + 16, &pair, sizeof(pair));
  Sm_Env env = make_env();
  env.shared = shared;
  env.shared_bytes = sizeof(shared);
  sm_thread_reset(&g_thread, 4);
  CHECK(sm_run(&g_prog, &env, &g_thread), "ATOMS.CAS program runs");
  uint32_t sum = 0, swapped = 0;
  uint64_t wide = 0;
  memcpy(&sum, shared, 4);
  memcpy(&swapped, shared + 8, 4);
  memcpy(&wide, shared + 16, 8);
  CHECK(sum == 12u && swapped == 0x55u && wide == 0xa00000009ull, "shared: %u %x %llx", sum, swapped, (unsigned long long)wide);
  for (uint32_t l = 0; l < 4u; l++) {
    CHECK(g_thread.r[6][l] == 3u * l, "ATOMS lane %u old %u", l, g_thread.r[6][l]);
    CHECK(g_thread.r[7][l] == 0u, "ATOMS out of range lane %u: %x", l, g_thread.r[7][l]);
    CHECK(g_thread.r[8][l] == (l ? 0x55u : 0u), "ATOMS.CAS lane %u old %x", l, g_thread.r[8][l]);
    CHECK(g_thread.r[16][l] == (l ? 9u : 1u) && g_thread.r[17][l] == (l ? 10u : 2u), "ATOMS.CAS.U64 lane %u old", l);
  }
}

static void test_global_cas(void) {
  memset(g_global, 0, sizeof(g_global));
  const uint32_t start[4] = {7, 0, 1, 2};
  memcpy(g_global + 8, start, sizeof(start));
  Builder b;
  begin(&b, SM_STAGE_COMPUTE);
  emit(&b, MOV32I(2, 16));
  emit(&b, MOV32I(4, 7));
  emit(&b, MOV32I(5, 8));
  emit(&b, ATOM_CAS(6, 2, 4, false, -8)); /* [8]: 7 -> 8 by the first lane */
  emit(&b, MOV32I(8, 1));
  emit(&b, MOV32I(9, 2));
  emit(&b, MOV32I(10, 3));
  emit(&b, MOV32I(11, 4));
  emit(&b, ATOM_CAS(12, 2, 8, true, 0)); /* [16]: {1, 2} -> {3, 4} */
  emit(&b, EXIT());
  load(&b);
  CHECK(g_prog.unknown_ops == 0 && g_prog.stores_memory, "ATOM.CAS decodes");
  Sm_Env env = make_env();
  env.global_read = global_read;
  env.global_write = global_write;
  sm_thread_reset(&g_thread, 2);
  CHECK(sm_run(&g_prog, &env, &g_thread), "ATOM.CAS program runs");
  uint32_t after[4];
  memcpy(after, g_global + 8, sizeof(after));
  CHECK(after[0] == 8u && after[1] == 0u && after[2] == 3u && after[3] == 4u, "ATOM.CAS: %u %u %u %u", after[0], after[1],
        after[2], after[3]);
  CHECK(g_thread.r[6][0] == 7u && g_thread.r[6][1] == 8u, "ATOM.CAS old values %u %u", g_thread.r[6][0], g_thread.r[6][1]);
  CHECK(g_thread.r[12][0] == 1u && g_thread.r[13][0] == 2u && g_thread.r[12][1] == 3u && g_thread.r[13][1] == 4u,
        "ATOM.CAS.U64 old values");
}

/* SUST, SULD and SUATOM against a surface that records what it is asked. */
typedef struct Surface_Seen {
  uint32_t calls, handle, target, coords[3], data[4], mask, raw_bytes, op, size;
  uint64_t src, compare;
} Surface_Seen;
static Surface_Seen g_surface;
static void seen_surface(uint32_t handle, uint32_t target, const uint32_t coords[3]) {
  const uint32_t calls = g_surface.calls;
  memset(&g_surface, 0, sizeof(g_surface));
  g_surface.calls = calls + 1u;
  g_surface.handle = handle;
  g_surface.target = target;
  memcpy(g_surface.coords, coords, sizeof(g_surface.coords));
}
static void fake_surface_store(void *user, uint32_t handle, uint32_t target, const uint32_t coords[3], const uint32_t data[4],
                               uint32_t mask, uint32_t raw_bytes) {
  (void)user;
  seen_surface(handle, target, coords);
  memcpy(g_surface.data, data, sizeof(g_surface.data));
  g_surface.mask = mask;
  g_surface.raw_bytes = raw_bytes;
}
static void fake_surface_load(void *user, uint32_t handle, uint32_t target, const uint32_t coords[3], uint32_t raw_bytes,
                              uint32_t out[4]) {
  (void)user;
  seen_surface(handle, target, coords);
  g_surface.raw_bytes = raw_bytes;
  for (uint32_t c = 0; c < 4u; c++) out[c] = 0x80f0f080u + c;
}
static uint64_t fake_surface_atomic(void *user, uint32_t handle, uint32_t target, const uint32_t coords[3], uint32_t op,
                                    uint32_t size, uint64_t src, uint64_t compare) {
  (void)user;
  seen_surface(handle, target, coords);
  g_surface.op = op;
  g_surface.size = size;
  g_surface.src = src;
  g_surface.compare = compare;
  return 0x1122334455667788ull;
}

#define SURF_2D (3ull << 33)
#define SURF_1D_ARRAY (2ull << 33)
#define SURF_BUFFER (1ull << 33)
#define SURF_RAW (1ull << 52)
#define SURF_BYTE_X (1ull << 23)
#define SURF_BOUND(index) ((1ull << 51) | ((uint64_t)(index) << 36))
static uint32_t surface_run(uint64_t insn) {
  Builder b;
  begin(&b, SM_STAGE_COMPUTE);
  for (uint32_t i = 0; i < 3u; i++) emit(&b, MOV32I(4 + i, 0x40u + i)); /* coordinates R4.. */
  for (uint32_t i = 0; i < 4u; i++) emit(&b, MOV32I(8 + i, 0xa0u + i)); /* data R8.. */
  for (uint32_t i = 0; i < 5u; i++) emit(&b, MOV32I(20 + i, 0xeeeeeeeeu)); /* result R20.. */
  emit(&b, MOV32I(3, 0x777));                                              /* handle in a register */
  emit(&b, insn);
  emit(&b, EXIT());
  load(&b);
  Sm_Env env = make_env();
  put_cb(0, 5u * 4u, 0x555);
  env.surface_store = fake_surface_store;
  env.surface_load = fake_surface_load;
  env.surface_atomic = fake_surface_atomic;
  memset(&g_surface, 0, sizeof(g_surface));
  sm_thread_reset(&g_thread, 1);
  CHECK(sm_run(&g_prog, &env, &g_thread), "surface program runs");
  CHECK(g_prog.uses_surfaces && g_prog.unknown_ops == 0 && g_surface.calls == 1u, "surface instruction %016llx",
        (unsigned long long)insn);
  return g_thread.r[20][0];
}

static void test_surfaces(void) {
  const uint64_t sust = op_top(0xeb20) | GUARD | ra(4) | rd(8), suld = op_top(0xeb00) | GUARD | ra(4) | rd(20);
  /* SUST.P 2D, mask RA (packed data), handle in R3. */
  (void)surface_run(sust | SURF_2D | (9ull << 20) | rc(3));
  CHECK(g_surface.handle == 0x777u && g_surface.target == 6u && g_surface.coords[0] == 0x40u && g_surface.coords[1] == 0x41u &&
            g_surface.coords[2] == 0u && g_surface.mask == 9u && !g_surface.raw_bytes && g_surface.data[0] == 0xa0u &&
            g_surface.data[3] == 0xa1u,
        "SUST.P");
  CHECK(!g_prog.loads_surfaces && g_prog.stores_memory, "a store is no load");
  /* SUST.D: bit 52 set (it matched no pattern before), sizes at 20. */
  static const uint32_t bytes[7] = {1, 1, 2, 2, 4, 8, 16};
  for (uint32_t size = 0; size < 7u; size++) {
    (void)surface_run(sust | SURF_2D | SURF_RAW | ((uint64_t)size << 20) | SURF_BOUND(5));
    CHECK(g_surface.handle == 0x555u && g_surface.target == 6u && g_surface.raw_bytes == bytes[size] && !g_surface.mask &&
              g_surface.data[0] == 0xa0u && g_surface.data[1] == (size >= 5u ? 0xa1u : 0u) &&
              g_surface.data[3] == (size == 6u ? 0xa3u : 0u),
          "SUST.D size %u: %u bytes", size, g_surface.raw_bytes);
  }
  /* .BA: x in bytes; a 1D array's second coordinate is the layer. */
  (void)surface_run(sust | SURF_BUFFER | SURF_RAW | SURF_BYTE_X | (4ull << 20) | rc(3));
  CHECK(g_surface.target == (2u | SM_SURFACE_BYTE_X) && g_surface.coords[0] == 0x40u && g_surface.coords[1] == 0u, "SUST.D.BA");
  (void)surface_run(sust | SURF_1D_ARRAY | (0xfull << 20) | rc(3));
  CHECK(g_surface.target == 4u && g_surface.coords[1] == 0u && g_surface.coords[2] == 0x41u, "SUST.P 1D array");
  /* SULD.P: the components of the mask (GA), packed. */
  CHECK(surface_run(suld | SURF_2D | (0xaull << 20) | rc(3)) == 0x80f0f081u, "SULD.P");
  CHECK(g_thread.r[21][0] == 0x80f0f083u && g_thread.r[22][0] == 0xeeeeeeeeu && g_prog.loads_surfaces, "SULD.P packs");
  /* SULD.D: u8, s8, u16, s16, b32, b64, b128. */
  static const uint32_t first[7] = {0x80u, 0xffffff80u, 0xf080u, 0xfffff080u, 0x80f0f080u, 0x80f0f080u, 0x80f0f080u};
  for (uint32_t size = 0; size < 7u; size++) {
    const uint32_t r = surface_run(suld | SURF_2D | SURF_RAW | ((uint64_t)size << 20) | rc(3));
    CHECK(r == first[size] && g_surface.raw_bytes == bytes[size], "SULD.D size %u: %08x", size, r);
    CHECK(g_thread.r[21][0] == (size >= 5u ? 0x80f0f081u : 0xeeeeeeeeu) &&
              g_thread.r[23][0] == (size == 6u ? 0x80f0f083u : 0xeeeeeeeeu),
          "SULD.D size %u writes only its registers", size);
  }
  /* SUATOM.MAX.SD32 with the handle in R3; ADD.U64 bound; CAS. */
  CHECK(surface_run(op_top(0xea60) | GUARD | SURF_2D | (2ull << 29) | (6ull << 36) | rc(3) | rb(8) | ra(4) | rd(20)) ==
            0x55667788u, "SUATOM's old value");
  CHECK(g_surface.handle == 0x777u && g_surface.op == SM_ATOM_MAX && g_surface.size == SM_ATOM_SD32 && g_surface.src == 0xa0u &&
            g_surface.target == 6u && g_surface.coords[1] == 0x41u && g_thread.r[21][0] == 0xeeeeeeeeu,
        "SUATOM.MAX.SD32");
  (void)surface_run(op_top(0xea00) | GUARD | SURF_2D | (2ull << 51) | (5ull << 36) | rb(8) | ra(4) | rd(20));
  CHECK(g_surface.handle == 0x555u && g_surface.op == SM_ATOM_ADD && g_surface.size == SM_ATOM_U64 &&
            g_surface.src == 0xa1000000a0ull && g_thread.r[21][0] == 0x11223344u,
        "SUATOM.ADD.U64 bound");
  (void)surface_run(op_top(0xeac0) | GUARD | SURF_2D | rc(3) | rb(8) | ra(4) | rd(20));
  CHECK(g_surface.op == SM_ATOM_CAS && g_surface.compare == 0xa0u && g_surface.src == 0xa1u, "SUATOM.CAS");
  /* SURED.MAX.U32: SUATOM without a result, the value in Rd. */
  const uint32_t untouched = surface_run(op_top(0xeb50) | GUARD | SURF_2D | (2ull << 24) | rc(3) | ra(4) | rd(8));
  CHECK(g_surface.handle == 0x777u && g_surface.op == SM_ATOM_MAX && g_surface.size == SM_ATOM_U32 && g_surface.target == 6u &&
            g_surface.coords[0] == 0x40u && g_surface.coords[1] == 0x41u && g_surface.src == 0xa0u,
        "SURED.MAX.U32");
  CHECK(untouched == 0xeeeeeeeeu && g_thread.r[8][0] == 0xa0u && g_prog.stores_memory && g_prog.loads_surfaces,
        "SURED writes no register");
}

/* sm_image_store: the stores a GPU image pass can make (Pokemon Scarlet's
 * reflection passes hold the first two words), and forms it cannot. */
static void test_image_store_forms(void) {
  const uint64_t sured = op_top(0xeb50) | GUARD | SURF_2D | (2ull << 24) | rc(3) | ra(4) | rd(8);
  const uint64_t sust = op_top(0xeb20) | GUARD | SURF_2D | rc(3) | ra(4) | rd(8);
  const struct {
    const char *name;
    uint64_t word;
    bool ok;
    Sm_Image_Store want;
  } forms[] = {
      {"SURED.MAX of a game", 0xeb50008602070a00ull, true, {SM_ATOM_MAX, 10, 0}},
      {"SUST.D of a game", 0xeb20010600f70004ull, true, {SM_ATOM_EXCH, 0, 4}},
      {"SUST.D of 32 bits", sust | SURF_RAW | (4ull << 20), true, {SM_ATOM_EXCH, 4, 8}},
      {"SUST.D of 64 bits", sust | SURF_RAW | (5ull << 20), false, {0, 0, 0}},
      {"SUST.P without R", sust | (0xeull << 20), false, {0, 0, 0}},
      {"a bound handle", (sust & ~(0xffull << 39)) | (1ull << 20) | SURF_BOUND(5), false, {0, 0, 0}},
      {"a byte offset", sured | SURF_BYTE_X, false, {0, 0, 0}},
      {"SURED.INC", (sured & ~(7ull << 24)) | (3ull << 24), false, {0, 0, 0}},
      {"SURED.S32", sured | (1ull << 20), false, {0, 0, 0}},
      {"a 1D image", (sured & ~(7ull << 33)), false, {0, 0, 0}},
      {"coordinates in RZ", sured | ra(0xff), false, {0, 0, 0}},
  };
  for (uint32_t i = 0; i < sizeof(forms) / sizeof(forms[0]); i++) {
    Builder b;
    begin(&b, SM_STAGE_PIXEL);
    emit(&b, forms[i].word);
    emit(&b, EXIT());
    load(&b);
    uint32_t at = 0;
    while (at < g_prog.word_count && !sm_is_surface_op(g_prog.insns[at].op)) at++;
    CHECK(at < g_prog.word_count, "%s decodes", forms[i].name);
    Sm_Image_Store got = {0, 0, 0};
    CHECK(sm_image_store(&g_prog.insns[at], &got) == forms[i].ok, "%s: %s", forms[i].name, forms[i].ok ? "taken" : "refused");
    CHECK(!forms[i].ok || !memcmp(&got, &forms[i].want, sizeof(got)), "%s: op %u, coordinates R%u, data R%u", forms[i].name,
          got.op, got.coords, got.data);
  }
}

/* Quad helper lanes (Sm_Thread.helpers) store nothing: STG, ATOM, RED,
 * ATOM.CAS, SUST, SUATOM and SURED run for the covered lanes only. A helper's
 * atomic answers 0, its compare-and-swap the compared value. Lanes 1 and 2
 * of four are covered. */
#define HELPER_LANES 0x9u
#define HELPER_VALUE 3u
#define HELPER_COMPARE 5u
static void test_helper_lanes(void) {
  const uint64_t value = op_top(0xeed8) | GUARD | (4ull << 48) | ra(2) | rd(4); /* STG.32 [r2] = r4 */
  Builder b;
  begin(&b, SM_STAGE_PIXEL);
  emit(&b, ALD(2, SM_ATTR_GENERIC, 1)); /* r2: the lane's word */
  emit(&b, MOV32I(4, HELPER_VALUE));
  emit(&b, value);
  emit(&b, MOV32I(3, 32));
  emit(&b, op_top(0xebf8) | GUARD | ra(3) | rd(4));          /* RED.ADD.U32 [r3], r4 */
  emit(&b, op_top(0xed00) | GUARD | rb(4) | ra(3) | rd(10)); /* ATOM.ADD.U32 r10 = [r3], r4 */
  emit(&b, MOV32I(5, 40));
  emit(&b, MOV32I(6, HELPER_COMPARE));
  emit(&b, MOV32I(7, HELPER_VALUE));
  emit(&b, ATOM_CAS(11, 5, 6, false, 0));
  emit(&b, EXIT());
  load(&b);
  CHECK(g_prog.global_atomics && g_prog.stores_memory && g_prog.unknown_ops == 0, "the store program decodes");
  memset(g_global, 0, sizeof(g_global));
  Sm_Env env = make_env();
  env.global_read = global_read;
  env.global_write = global_write;
  sm_thread_reset(&g_thread, 4);
  g_thread.helpers = HELPER_LANES;
  for (uint32_t l = 0; l < 4u; l++) g_thread.attr_in[SM_ATTR_GENERIC / 4u][l] = 4u * l;
  CHECK(sm_run(&g_prog, &env, &g_thread), "the store program runs");
  uint32_t word[11];
  memcpy(word, g_global, sizeof(word));
  CHECK(word[0] == 0u && word[1] == HELPER_VALUE && word[2] == HELPER_VALUE && word[3] == 0u, "STG: %u %u %u %u", word[0],
        word[1], word[2], word[3]);
  CHECK(word[8] == 4u * HELPER_VALUE, "RED and ATOM by two lanes: %u", word[8]);
  CHECK(word[10] == 0u && g_thread.r[11][1] == 0u && g_thread.r[11][0] == HELPER_COMPARE && g_thread.r[11][3] == HELPER_COMPARE,
        "ATOM.CAS: %u, helpers' answers %u %u", word[10], g_thread.r[11][0], g_thread.r[11][3]);
  CHECK(g_thread.r[10][0] == 0u && g_thread.r[10][1] == 2u * HELPER_VALUE && g_thread.r[10][2] == 3u * HELPER_VALUE &&
            g_thread.r[10][3] == 0u,
        "ATOM's old values: %u %u %u %u", g_thread.r[10][0], g_thread.r[10][1], g_thread.r[10][2], g_thread.r[10][3]);
  const uint64_t surface[5] = {op_top(0xeb20) | GUARD | ra(4) | rd(8) | SURF_2D | (0xfull << 20) | rc(3),
                               op_top(0xeb00) | GUARD | ra(4) | rd(20) | SURF_2D | (1ull << 20) | rc(3),
                               op_top(0xea60) | GUARD | SURF_2D | rc(3) | rb(8) | ra(4) | rd(20),
                               op_top(0xeac0) | GUARD | SURF_2D | rc(3) | rb(8) | ra(4) | rd(20),
                               op_top(0xeb50) | GUARD | SURF_2D | (2ull << 24) | rc(3) | ra(4) | rd(8)};
  const uint32_t calls[5] = {2u, 4u, 2u, 2u, 2u}, answer[5] = {0u, 0x80f0f080u, 0u, HELPER_COMPARE, 0u};
  for (uint32_t i = 0; i < 5u; i++) { /* SUST, SULD (it stores nothing: every lane), SUATOM.ADD, SUATOM.CAS, SURED */
    begin(&b, SM_STAGE_PIXEL);
    emit(&b, MOV32I(8, HELPER_COMPARE));
    emit(&b, surface[i]);
    emit(&b, EXIT());
    load(&b);
    env = make_env();
    env.surface_store = fake_surface_store;
    env.surface_load = fake_surface_load;
    env.surface_atomic = fake_surface_atomic;
    memset(&g_surface, 0, sizeof(g_surface));
    sm_thread_reset(&g_thread, 4);
    g_thread.helpers = HELPER_LANES;
    CHECK(sm_run(&g_prog, &env, &g_thread), "surface program %u runs", i);
    CHECK(g_surface.calls == calls[i] && g_thread.r[20][0] == answer[i] && g_thread.r[20][3] == answer[i],
          "surface program %u: %u calls, a helper's answer %x", i, g_surface.calls, g_thread.r[20][0]);
  }
}

/* Screen-space derivatives the way nouveau builds them: SHFL.BFLY to the
 * quad neighbour, then FSWZADD (Ra = the neighbour, Rb = the lane's own
 * value; this test once had them, and operations 1 and 2, swapped) with
 * QUADOP(SUB, SUBR, SUB, SUBR) for dFdx and (SUB, SUB, SUBR, SUBR) for dFdy; SHFL.IDX broadcasts a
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
  emit(&b, FSWZADD(2, 1, 0, 0x99));
  emit(&b, SHFL_I(3, 0, 3, 2)); /* BFLY ^2: vertical neighbour */
  emit(&b, FSWZADD(4, 3, 0, 0xA5));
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

/* A killed pixel's lane runs on as a helper where a derivative follows: the
 * quad's live pixels read a neighbour whose value came after the KIL. The
 * same program without a derivative stops the lane; so does one that
 * writes memory; a quad with every pixel dead ends. */
#define KILLED_LANE 1u
#define STG_WORD (op_top(0xeed8) | GUARD | (4ull << 48) | ra(4) | rd(1)) /* [r4] = r1 */
static uint64_t KIL_P0(void) { return op_top(0xe330) | 0xfull; }
static void kill_quad(bool derivative, bool stores, bool all) {
  Builder b;
  begin(&b, SM_STAGE_PIXEL);
  emit(&b, ALD(0, SM_ATTR_GENERIC, 1));
  emit(&b, ALD(6, SM_ATTR_GENERIC + 4u, 1));
  emit(&b, MOV32I(7, 0));
  emit(&b, FSETP_R(0, 6, 7, 4)); /* p0 = the second component > 0 */
  emit(&b, KIL_P0());
  emit(&b, FADD_R(1, 0, 0)); /* computed past the KIL */
  if (derivative) {
    emit(&b, SHFL_I(2, 1, 3, 1));
    emit(&b, FSWZADD(3, 2, 1, 0x99));
  }
  if (stores) emit(&b, STG_WORD);
  emit(&b, EXIT());
  load(&b);
  sm_thread_reset(&g_thread, 4);
  for (uint32_t l = 0; l < 4u; l++) {
    g_thread.attr_in[SM_ATTR_GENERIC / 4u][l] = (uint32_t)f_bits(3.0f * (float)(l & 1u));
    g_thread.attr_in[SM_ATTR_GENERIC / 4u + 1u][l] = (uint32_t)f_bits(all || l == KILLED_LANE ? 1.0f : -1.0f);
    g_thread.r[1][l] = (uint32_t)f_bits(77.0f);
  }
}

static void test_kill_helpers(void) {
  kill_quad(true, false, false);
  CHECK(run(), "kill in a quad runs");
  CHECK((g_thread.killed & 0xfu) == 1u << KILLED_LANE, "killed lanes %x", g_thread.killed);
  CHECK(as_f(g_thread.r[1][KILLED_LANE]) == 6.0f, "the dead lane goes on: %f", (double)as_f(g_thread.r[1][KILLED_LANE]));
  CHECK(as_f(g_thread.r[3][0]) == 6.0f, "its neighbour's dFdx %f", (double)as_f(g_thread.r[3][0]));
  kill_quad(true, false, true);
  CHECK(run(), "a quad of dead pixels runs");
  CHECK((g_thread.killed & 0xfu) == 0xfu && as_f(g_thread.r[1][0]) == 77.0f, "it ends at the KIL");
  kill_quad(false, false, false);
  CHECK(run(), "kill without a derivative runs");
  CHECK(as_f(g_thread.r[1][KILLED_LANE]) == 77.0f && as_f(g_thread.r[1][0]) == 0.0f, "the dead lane stops");
  kill_quad(true, true, false); /* decoded only: its store has no memory here */
  uint32_t kills = 0;
  for (uint32_t i = 0; i < g_prog.word_count; i++) kills += g_prog.insns[i].op == SM_OP_KIL;
  CHECK(kills == 1u, "a program that stores keeps the KIL that stops the lane");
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

/* What the renderer asks of a program's attributes: the point size and the
 * clip distances it writes, the point coordinate it reads. */
static void test_state_attributes(void) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, AST(0, SM_ATTR_POSITION, 4));
  emit(&b, AST(4, 0x6c, 1));
  emit(&b, AST(4, 0x2c4, 2)); /* clip distances 1 and 2 */
  emit(&b, EXIT());
  load(&b);
  CHECK(g_prog.writes_point_size && g_prog.clip_distances == 6u, "writes: point size %d, clip distances 0x%x",
        g_prog.writes_point_size, g_prog.clip_distances);
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, AST(0, SM_ATTR_POSITION, 4));
  emit(&b, EXIT());
  load(&b);
  CHECK(!g_prog.writes_point_size && g_prog.clip_distances == 0, "a program that writes neither");
  for (uint32_t multiplied = 0; multiplied < 2u; multiplied++) {
    begin(&b, SM_STAGE_PIXEL);
    emit(&b, IPA(0, 0x2e4, multiplied, multiplied ? 4u : (uint32_t)RZ));
    emit(&b, EXIT());
    load(&b);
    CHECK(g_prog.reads_point_coord && g_prog.point_coord_multiplied == (multiplied != 0), "reads the point coordinate (%u)",
          multiplied);
  }
  begin(&b, SM_STAGE_PIXEL);
  emit(&b, IPA(0, SM_ATTR_GENERIC, 0, (uint32_t)RZ));
  emit(&b, EXIT());
  load(&b);
  CHECK(!g_prog.reads_point_coord, "a program that does not");
}

/* ---- integer forms ------------------------------------------------ */

#define FLAG_C 1u
#define FLAG_V 2u
#define FLAG_Z 4u
#define FLAG_S 8u
#define CC_BIT (1ull << 47)
#define PRED_ANY 8u

/* One instruction: R1 = a, R2 = b, R3 = c, the flags before; R0, a
 * predicate and the flags after. Expected values are worked out from the
 * definitions (Mesa NAK's folding code, envytools' int.rst), by hand. */
typedef struct Alu_Case {
  const char *name;
  uint64_t word;
  uint32_t a, b, c, flags;
  uint32_t want, want_flags;
  uint32_t pred; /* checked against want_pred unless PRED_ANY */
  bool want_pred;
} Alu_Case;

static void run_alu_case(const Alu_Case *k) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, k->word);
  emit(&b, EXIT());
  load(&b);
  CHECK(g_prog.unknown_ops == 0, "%s decodes", k->name);
  sm_thread_reset(&g_thread, SM_LANES);
  for (uint32_t l = 0; l < SM_LANES; l++) {
    g_thread.r[1][l] = k->a;
    g_thread.r[2][l] = k->b;
    g_thread.r[3][l] = k->c;
  }
  g_thread.cc_carry = k->flags & FLAG_C ? SM_ALL_LANES : 0u;
  g_thread.cc_overflow = k->flags & FLAG_V ? SM_ALL_LANES : 0u;
  g_thread.cc_zero = k->flags & FLAG_Z ? SM_ALL_LANES : 0u;
  g_thread.cc_sign = k->flags & FLAG_S ? SM_ALL_LANES : 0u;
  CHECK(run(), "%s runs", k->name);
  for (uint32_t l = 0; l < SM_LANES; l += SM_LANES - 1u) {
    const uint32_t flags = (((uint32_t)g_thread.cc_carry >> l) & 1u ? FLAG_C : 0u) |
                           (((uint32_t)g_thread.cc_overflow >> l) & 1u ? FLAG_V : 0u) |
                           (((uint32_t)g_thread.cc_zero >> l) & 1u ? FLAG_Z : 0u) |
                           (((uint32_t)g_thread.cc_sign >> l) & 1u ? FLAG_S : 0u);
    CHECK(g_thread.r[0][l] == k->want, "%s lane %u: %08x, want %08x", k->name, l, g_thread.r[0][l], k->want);
    CHECK(flags == k->want_flags, "%s lane %u: flags %x, want %x", k->name, l, flags, k->want_flags);
    if (k->pred != PRED_ANY)
      CHECK((((uint32_t)g_thread.p[k->pred] >> l) & 1u) == (k->want_pred ? 1u : 0u), "%s lane %u: predicate", k->name, l);
  }
}

static void test_alu_cases(void) {
  const uint64_t r012 = GUARD | rb(2) | ra(1) | rd(0), r0123 = r012 | rc(3);
  const uint64_t iadd = op_top(0x5c10) | r012, iadd32i = op_top(0x1c00) | GUARD | (10ull << 20) | ra(1) | rd(0);
  const uint64_t iadd_na = 1ull << 49, iadd_nb = 1ull << 48, iadd_x = 1ull << 43, iadd_sat = 1ull << 50;
  const uint64_t i32_na = 1ull << 56, i32_nb = 1ull << 55, i32_x = 1ull << 53, i32_cc = 1ull << 52, i32_sat = 1ull << 54;
  const uint64_t iadd3 = op_top(0x5cc0) | r0123;
  const uint64_t i3_na = 1ull << IADD3_NEG_A_BIT, i3_nb = 1ull << IADD3_NEG_B_BIT, i3_nc = 1ull << IADD3_NEG_C_BIT,
                 i3_x = 1ull << IADD3_X_BIT, i3_rs = (uint64_t)IADD3_MODE_RIGHT_SHIFT << IADD3_MODE_BIT;
  const uint64_t xmad = op_top(0x5b00) | r0123, xm_sa = 1ull << XMAD_SIGNED_A_BIT, xm_sb = 1ull << XMAD_SIGNED_B_BIT,
                 xm_csfu = (uint64_t)XMAD_CSFU << 50, xm_x = 1ull << XMAD_X_BIT, xm_mrg = 1ull << 37;
  /* LOP.AND into P2, and LOP3 (a & b & c: LUT 0x80) into P2, by test mode. */
  const uint64_t lop = op_top(0x5c40) | r012 | (2ull << 48), lop3 = op_top(0x5be0) | r0123 | (0x80ull << 28);
  const uint64_t lea = op_top(0x5bd0) | r012 | (4ull << 39), lea_neg = 1ull << 45, lea_x = 1ull << 46;
  const uint64_t leahi = op_top(0x5bd8) | r0123 | (4ull << 28), hi_neg = 1ull << 37, hi_x = 1ull << 38;
  const uint64_t pt48 = PT << 48, p1 = 1ull << 48;
  const uint64_t f2i_half = op_top(0x5cb0) | GUARD | (3ull << 39) | (1ull << 12) | (1ull << 10) | (2ull << 8) | rb(2) | rd(0);
  const uint64_t iscadd32i = op_top(0x1400) | GUARD | ra(1) | rd(0);
  const uint64_t iscadd = op_top(0x5c18) | r012 | (2ull << 39) | CC_BIT; /* (a << 2) + b */
  const uint64_t vmad = op_top(0x5f04) | r0123, va_h1 = 5ull << 36, va_h0 = 4ull << 36, vb_h0 = 4ull << 28, vb_b2 = 2ull << 28,
                 v_sa = 1ull << 48, v_sb = 1ull << 49, shr7 = 1ull << 51, shr15 = 2ull << 51, v_sat = 1ull << 55;
  const Alu_Case cases[] = {
      /* IADD: a - b is a + ~b + 1, so 0 - 0 carries out (no borrow). */
      {"IADD.CC 5-5", iadd | iadd_nb | CC_BIT, 5, 5, 0, 0, 0, FLAG_C | FLAG_Z, PRED_ANY, false},
      {"IADD.CC 0-0", iadd | iadd_nb | CC_BIT, 0, 0, 0, 0, 0, FLAG_C | FLAG_Z, PRED_ANY, false},
      {"IADD.CC 3-5", iadd | iadd_nb | CC_BIT, 3, 5, 0, 0, 0xfffffffeu, FLAG_S, PRED_ANY, false},
      {"IADD.CC INT_MIN-1", iadd | iadd_nb | CC_BIT, 0x80000000u, 1, 0, 0, 0x7fffffffu, FLAG_C | FLAG_V, PRED_ANY, false},
      {"IADD -a+b", iadd | iadd_na, 3, 10, 0, 0, 7, 0, PRED_ANY, false},
      /* .X: the high half of a 64-bit subtraction, borrowing without the carry. */
      {"IADD.X 7-2, carry", iadd | iadd_nb | iadd_x, 7, 2, 0, FLAG_C, 5, FLAG_C, PRED_ANY, false},
      {"IADD.X 7-2, borrow", iadd | iadd_nb | iadd_x, 7, 2, 0, 0, 4, 0, PRED_ANY, false},
      {"IADD.X.CC ~0+0, carry", iadd | iadd_x | CC_BIT, 0xffffffffu, 0, 0, FLAG_C, 0, FLAG_C | FLAG_Z, PRED_ANY, false},
      {"IADD.PO", iadd | iadd_na | iadd_nb, 3, 4, 0, 0, 8, 0, PRED_ANY, false},
      {"IADD.X.SAT, carry", iadd | iadd_x | iadd_sat, 0x7fffffffu, 0, 0, FLAG_C, 0x7fffffffu, FLAG_C, PRED_ANY, false},
      {"IADD.SAT 0-INT_MIN", iadd | iadd_nb | iadd_sat, 0, 0x80000000u, 0, 0, 0x7fffffffu, 0, PRED_ANY, false},
      {"IADD.SAT INT_MIN-1", iadd | iadd_nb | iadd_sat, 0x80000000u, 1, 0, 0, 0x80000000u, 0, PRED_ANY, false},
      {"IADD32I 10-a", iadd32i | i32_na, 3, 0, 0, 0, 7, 0, PRED_ANY, false},
      {"IADD32I.CC 10-0", iadd32i | i32_na | i32_cc, 0, 0, 0, 0, 10, FLAG_C, PRED_ANY, false},
      {"IADD32I.X 10-a, carry", iadd32i | i32_na | i32_x, 3, 0, 0, FLAG_C, 7, FLAG_C, PRED_ANY, false},
      {"IADD32I.X 10-a, borrow", iadd32i | i32_na | i32_x, 3, 0, 0, 0, 6, 0, PRED_ANY, false},
      {"IADD32I.PO", iadd32i | i32_na | i32_nb, 3, 0, 0, 0, 14, 0, PRED_ANY, false},
      {"IADD32I.X.SAT", iadd32i | i32_x | i32_sat, 0x7ffffff5u, 0, 0, FLAG_C, 0x7fffffffu, FLAG_C, PRED_ANY, false},
      {"IADD3.CC 0+0-0", iadd3 | i3_nc | CC_BIT, 0, 0, 0, 0, 0, FLAG_C | FLAG_Z, PRED_ANY, false},
      {"IADD3.CC 1-3+0", iadd3 | i3_nb | CC_BIT, 1, 3, 0, 0, 0xfffffffeu, FLAG_S, PRED_ANY, false},
      {"IADD3.X 7-2+1, carry", iadd3 | i3_nb | i3_x, 7, 2, 1, FLAG_C, 6, FLAG_C, PRED_ANY, false},
      {"IADD3.X 7-2+1, borrow", iadd3 | i3_nb | i3_x, 7, 2, 1, 0, 5, 0, PRED_ANY, false},
      {"IADD3 -a-b+c", iadd3 | i3_na | i3_nb, 1, 2, 10, 0, 7, 0, PRED_ANY, false},
      {"IADD3.RS", iadd3 | i3_rs, 0xffffffffu, 0xffffffffu, 1, 0, 0x20000u, 0, PRED_ANY, false}, /* bit 32 stays: 0x1ffff + 1 */
      /* XMAD */
      {"XMAD.S16.S16", xmad | xm_sa | xm_sb, 0xffffu, 3, 10, 0, 7, 0, PRED_ANY, false},
      {"XMAD.S16.U16", xmad | xm_sa, 0xffffu, 0xfffeu, 0, 0, 0xffff0002u, 0, PRED_ANY, false}, /* -65534 */
      {"XMAD.CSFU -1*-1", xmad | xm_sa | xm_sb | xm_csfu, 0xffffu, 0xffffu, 0x30000u, 0, 0x10001u, 0, PRED_ANY, false},
      {"XMAD.CSFU -1*2", xmad | xm_sa | xm_sb | xm_csfu, 0xffffu, 2, 0x30000u, 0, 0x1fffeu, 0, PRED_ANY, false},
      {"XMAD.CSFU -1*0", xmad | xm_sa | xm_sb | xm_csfu, 0xffffu, 0, 0x30000u, 0, 0x30000u, 0, PRED_ANY, false},
      {"XMAD.CC", xmad | CC_BIT, 0xffffu, 0xffffu, 0x1ffffu, 0, 0, FLAG_C | FLAG_Z, PRED_ANY, false}, /* 0xfffe0001 + 0x1ffff */
      {"XMAD.X, carry", xmad | xm_x, 2, 3, 1, FLAG_C, 8, FLAG_C, PRED_ANY, false},
      {"XMAD.MRG.CC", xmad | xm_mrg | CC_BIT, 2, 3, 0, 0, 0x30006u, 0, PRED_ANY, false}, /* the flags of 6 */
      /* LOP / LOP3 tests: F, T, Z, NZ */
      {"LOP P2=F", lop, 3, 1, 0, 0, 1, 0, 2, false},
      {"LOP P2=T", lop | (1ull << LOP_TEST_BIT), 2, 1, 0, 0, 0, 0, 2, true},
      {"LOP P2=Z (0)", lop | (2ull << LOP_TEST_BIT), 2, 1, 0, 0, 0, 0, 2, true},
      {"LOP P2=Z (1)", lop | (2ull << LOP_TEST_BIT), 3, 1, 0, 0, 1, 0, 2, false},
      {"LOP P2=NZ (1)", lop | (3ull << LOP_TEST_BIT), 3, 1, 0, 0, 1, 0, 2, true},
      {"LOP3 P2=Z", lop3 | (2ull << 48) | (2ull << LOP3_TEST_BIT), 3, 5, 2, 0, 0, 0, 2, true},
      {"LOP3 P2=NZ", lop3 | (2ull << 48) | (3ull << LOP3_TEST_BIT), 3, 5, 1, 0, 1, 0, 2, true},
      {"LOP3 P2=F", lop3 | (2ull << 48), 3, 5, 1, 0, 1, 0, 2, false},
      {"LOP3 P2=T", lop3 | (2ull << 48) | (1ull << LOP3_TEST_BIT), 0, 0, 0, 0, 0, 0, 2, true},
      {"LOP3.CC", lop3 | pt48 | CC_BIT, 0x80000001u, 0x80000000u, 0xffffffffu, FLAG_Z, 0x80000000u, FLAG_S, PRED_ANY, false},
      /* LOP3 immediate: a | (0xff & c) as MK8 has it, and a & -16 & ~0. */
      {"LOP3 imm", op_top(0x3cf8) | GUARD | rc(3) | (0xffull << 20) | ra(1) | rd(0), 0x100u, 0, 0x1234u, 0, 0x134u, 0, PRED_ANY, false},
      {"LOP3 imm -16", op_top(0x3d80) | GUARD | rc(3) | (0x7fff0ull << 20) | ra(1) | rd(0), 0x123456ffu, 0, 0xffffffffu, 0,
       0x123456f0u, 0, PRED_ANY, false},
      /* LEA: (a << 4) + b */
      {"LEA.CC", lea | pt48 | CC_BIT, 0x10000000u, 0, 0, FLAG_C, 0, FLAG_Z, PRED_ANY, false},
      {"LEA.NEG P1 0", lea | p1 | lea_neg, 0, 0, 0, 0, 0, 0, 1, true}, /* ~0 + 0 + 1 carries */
      {"LEA.NEG.CC", lea | pt48 | lea_neg | CC_BIT, 1, 0x20u, 0, 0, 0x10u, FLAG_C, PRED_ANY, false},
      {"LEA.X, carry", lea | pt48 | lea_x, 1, 3, 0, FLAG_C, 0x14u, FLAG_C, PRED_ANY, false},
      {"LEA.NEG.X, borrow", lea | pt48 | lea_neg | lea_x, 1, 0x20u, 0, 0, 0xfu, 0, PRED_ANY, false},
      /* LEA.HI: the high word of (c:a) << 4, + b */
      {"LEA.HI", leahi | pt48, 0x80000000u, 0x100u, 1, 0, 0x118u, 0, PRED_ANY, false},
      {"LEA.HI.X, carry", leahi | pt48 | hi_x, 0x80000000u, 0x100u, 1, FLAG_C, 0x119u, FLAG_C, PRED_ANY, false},
      {"LEA.HI.NEG P1", leahi | p1 | hi_neg, 0x80000000u, 0x100u, 1, 0, 0xe8u, 0, 1, true},
      {"LEA.HI.CC", leahi | pt48 | CC_BIT, 0, 0xfffffff0u, 1, 0, 0, FLAG_C | FLAG_Z, PRED_ANY, false},
      {"LEA.HI << 0", op_top(0x5bd8) | r0123 | pt48, 0xffffffffu, 1, 7, 0, 8, 0, PRED_ANY, false},
      /* The rest */
      {"SHR.BREV", op_top(0x5c28) | r012 | (1ull << SHR_BREV_BIT), 1, 4, 0, 0, 0x08000000u, 0, PRED_ANY, false},
      {"SHR.S32.BREV", op_top(0x5c29) | r012 | (1ull << SHR_BREV_BIT), 1, 4, 0, 0, 0xf8000000u, 0, PRED_ANY, false},
      {"F2I.F16.H0", f2i_half, 0, 0x40003c00u, 0, 0, 1, 0, PRED_ANY, false},
      {"F2I.F16.H1", f2i_half | (1ull << F2I_H1_BIT), 0, 0x40003c00u, 0, 0, 2, 0, PRED_ANY, false},
      {"I2I.CC 0", op_top(0x5ce0) | GUARD | (2ull << 10) | (2ull << 8) | CC_BIT | rb(2) | rd(0), 0, 0, 0, FLAG_C | FLAG_V | FLAG_S, 0,
       FLAG_Z, PRED_ANY, false},
      {"I2I.CC -1", op_top(0x5ce0) | GUARD | (2ull << 10) | (2ull << 8) | CC_BIT | rb(2) | rd(0), 0, 0xffffffffu, 0, FLAG_Z,
       0xffffffffu, FLAG_S, PRED_ANY, false},
      {"PSET.CC false", op_top(0x5088) | GUARD | CC_BIT | (PT << 39) | (PT << 29) | (PT << 12) | (1ull << 15) | rd(0), 0, 0, 0,
       FLAG_C | FLAG_S, 0, FLAG_Z, PRED_ANY, false},
      {"PSET.CC true", op_top(0x5088) | GUARD | CC_BIT | (PT << 39) | (PT << 29) | (PT << 12) | rd(0), 0, 0, 0, FLAG_Z, 0xffffffffu,
       FLAG_S, PRED_ANY, false},
      {"AL2P", op_top(0xefa0) | GUARD | (PT << 44) | (0x80ull << AL2P_ADDRESS_BIT) | ra(1) | rd(0), 0x10u, 0, 0, 0, 0x90u, 0, PRED_ANY,
       false},
      {"AL2P -16", op_top(0xefa0) | GUARD | (PT << 44) | (0x7f0ull << AL2P_ADDRESS_BIT) | ra(1) | rd(0), 0x90u, 0, 0, 0, 0x80u, 0,
       PRED_ANY, false},
      /* A negated zero carries out (no borrow), as IADD's; 1 does not from 0. */
      {"ISCADD.CC -b 0", iscadd | (1ull << 48), 3, 0, 0, 0, 12, FLAG_C, PRED_ANY, false},
      {"ISCADD.CC -b", iscadd | (1ull << 48), 0, 1, 0, 0, 0xffffffffu, FLAG_S, PRED_ANY, false},
      {"ISCADD.CC -a 0", iscadd | (1ull << 49), 0, 5, 0, 0, 5, FLAG_C, PRED_ANY, false},
      {"ISCADD.CC 0", iscadd, 0, 5, 0, FLAG_C, 5, 0, PRED_ANY, false},
      {"ISCADD32I", iscadd32i | (4ull << ISCADD32I_SHIFT_BIT) | (0x100000ull << 20), 3, 0, 0, 0, 0x100030u, 0, PRED_ANY, false},
      {"ISCADD32I.CC", iscadd32i | (1ull << ISCADD32I_CC_BIT) | (0x80000000ull << 20), 0x80000000u, 0, 0, 0, 0, FLAG_C | FLAG_V | FLAG_Z,
       PRED_ANY, false},
      /* VMAD: parts of a and b, + c, then the shift */
      {"VMAD.S16H1.U16", vmad | va_h1 | vb_h0 | v_sa, 0xfffe1234u, 3, 10, 0, 4, 0, PRED_ANY, false},
      {"VMAD.U16.U8B2", vmad | va_h0 | vb_b2, 100, 0x00070000u, 1, 0, 701, 0, PRED_ANY, false},
      {"VMAD.SHR_7", vmad | va_h0 | vb_h0 | shr7, 128, 64, 128, 0, 65, 0, PRED_ANY, false},
      {"VMAD.SHR_15 -1", vmad | va_h0 | vb_h0 | v_sa | v_sb | shr15, 0x8000u, 1, 0, 0, 0xffffffffu, 0, PRED_ANY, false},
      {"VMAD.S.SAT", vmad | va_h0 | vb_h0 | v_sa | v_sb | v_sat, 0x7fffu, 0x7fffu, 0x7fffffffu, 0, 0x7fffffffu, 0, PRED_ANY, false},
      {"VMAD.S.SAT low", vmad | va_h0 | vb_h0 | v_sa | v_sb | v_sat, 0x8000u, 0x7fffu, 0x80000000u, 0, 0x80000000u, 0, PRED_ANY, false},
      {"VMAD.U.SAT", vmad | va_h0 | vb_h0 | v_sat, 0xffffu, 0xffffu, 0xffffffffu, 0, 0xffffffffu, 0, PRED_ANY, false},
      {"VMAD.U wraps", vmad | va_h0 | vb_h0, 0xffffu, 0xffffu, 0xffffffffu, 0, 0xfffe0000u, 0, PRED_ANY, false},
  };
  for (uint32_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) run_alu_case(&cases[i]);
}

/* The other forms of the rows above: LEA.HI's shift, .NEG and .X, and
 * XMAD's .X, sit elsewhere in the constant-buffer encodings. */
static void test_alu_cbuf_forms(void) {
  put_cb(0, 0x10, 0x100u);
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  const uint64_t leahi_c = op_top(0x1800) | GUARD | (PT << 48) | (4ull << 51) | rc(3) | cbuf(0, 0x10) | ra(1);
  emit(&b, leahi_c | rd(4));                /* LEA.HI R4 = hi((R3:R1) << 4) + 0x100 */
  emit(&b, leahi_c | (1ull << 57) | rd(5)); /* .X */
  emit(&b, leahi_c | (1ull << 56) | rd(6)); /* .NEG */
  emit(&b, op_top(0x4e00) | GUARD | (1ull << XMAD_CBUF_X_BIT) | rc(3) | cbuf(0, 0x10) | ra(3) | rd(7)); /* XMAD.X: 1 * 0x100 + 1 + C */
  emit(&b, EXIT());
  load(&b);
  CHECK(g_prog.unknown_ops == 0, "constant-buffer forms decode");
  sm_thread_reset(&g_thread, 1);
  g_thread.r[1][0] = 0x80000000u;
  g_thread.r[3][0] = 1u;
  g_thread.cc_carry = SM_ALL_LANES;
  CHECK(run(), "constant-buffer forms run");
  CHECK(g_thread.r[4][0] == 0x118u, "LEA.HI c[]: %08x", g_thread.r[4][0]);
  CHECK(g_thread.r[5][0] == 0x119u, "LEA.HI.X c[]: %08x", g_thread.r[5][0]);
  CHECK(g_thread.r[6][0] == 0xe8u, "LEA.HI.NEG c[]: %08x", g_thread.r[6][0]);
  CHECK(g_thread.r[7][0] == 0x102u, "XMAD.X c[]: %08x", g_thread.r[7][0]);
}

/* CSETP P1, P2 and CSET evaluate every condition a branch can (each was
 * only F, LT-as-sign, EQ and NE; the rest read as true). The words are
 * the real pair I2I.CC RZ, R2 ; CSETP.NEU.AND P2, PT, PT of NVN's
 * compiler, then one CSETP per flag state worked out by hand. */
#define NVN_I2I_CC 0x5ce0800000273affull
#define NVN_CSETP_NEU 0x50a0038000070d17ull
static uint64_t CSETP(uint32_t pd, uint32_t pd2, uint32_t cond) {
  return op_top(0x50a0) | GUARD | (PT << 39) | ((uint64_t)cond << 8) | ((uint64_t)pd << 3) | pd2;
}
static void test_condition_codes(void) {
  for (uint32_t value = 0; value < 2u; value++) {
    Builder b;
    begin(&b, SM_STAGE_VERTEX);
    emit(&b, MOV32I(2, value));
    emit(&b, NVN_I2I_CC);
    emit(&b, NVN_CSETP_NEU);
    emit(&b, EXIT());
    load(&b);
    sm_thread_reset(&g_thread, 1);
    CHECK(run(), "I2I.CC + CSETP program runs");
    CHECK((g_thread.p[2] & 1u) == value, "CSETP.NEU after I2I.CC of %u: %u", value, g_thread.p[2] & 1u);
  }
  static const struct {
    uint32_t cond, flags;
    bool want;
  } cases[] = {
      {0, FLAG_Z, false},          {1, FLAG_S, true}, /* LT = S != V */
      {1, FLAG_S | FLAG_V, false}, {1, FLAG_V, true},
      {3, FLAG_Z, true},           {3, 0, false},
      {4, 0, true},                {4, FLAG_Z, false},
      {4, FLAG_S, false},          {6, FLAG_S, false},
      {6, FLAG_S | FLAG_V, true},  {13, FLAG_Z, false},
      {13, 0, true},               {15, 0, true},
      {17, FLAG_C, false},         {17, 0, true}, /* LO = no carry (a borrow) */
      {20, FLAG_C, true},          {20, FLAG_C | FLAG_Z, false},
      {22, FLAG_C, true},          {22, 0, false},
  };
  for (uint32_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    Builder b;
    begin(&b, SM_STAGE_VERTEX);
    emit(&b, CSETP(1, 2, cases[i].cond));
    emit(&b, op_top(0x5098) | GUARD | (PT << 39) | ((uint64_t)cases[i].cond << 8) | rd(4));                 /* CSET */
    emit(&b, op_top(0x5098) | GUARD | (1ull << 44) | (PT << 39) | ((uint64_t)cases[i].cond << 8) | rd(5)); /* CSET.BF */
    emit(&b, EXIT());
    load(&b);
    CHECK(g_prog.unknown_ops == 0, "CSETP and CSET decode");
    sm_thread_reset(&g_thread, 1);
    g_thread.cc_carry = cases[i].flags & FLAG_C ? 1u : 0u;
    g_thread.cc_overflow = cases[i].flags & FLAG_V ? 1u : 0u;
    g_thread.cc_zero = cases[i].flags & FLAG_Z ? 1u : 0u;
    g_thread.cc_sign = cases[i].flags & FLAG_S ? 1u : 0u;
    CHECK(run(), "CSETP program runs");
    const uint32_t cond = cases[i].cond, flags = cases[i].flags;
    const bool want = cases[i].want;
    CHECK((g_thread.p[1] & 1u) == (want ? 1u : 0u), "CSETP cc %u flags %x", cond, flags);
    CHECK((g_thread.p[2] & 1u) == (want ? 0u : 1u), "CSETP's second predicate, cc %u flags %x", cond, flags);
    CHECK(g_thread.r[4][0] == (want ? 0xffffffffu : 0u), "CSET cc %u flags %x", cond, flags);
    CHECK(g_thread.r[5][0] == (want ? 0x3f800000u : 0u), "CSET.BF cc %u flags %x", cond, flags);
  }
}

/* SYNC tests the condition code: with a false one it falls through. */
static void test_sync_condition(void) {
  static const struct {
    uint32_t value, want;
  } cases[] = {{0, 1}, {1, 2}}; /* SYNC.EQ after I2I.CC of the value */
  for (uint32_t i = 0; i < 2u; i++) {
    Builder b;
    begin(&b, SM_STAGE_VERTEX);
    emit(&b, MOV32I(2, cases[i].value));
    emit(&b, NVN_I2I_CC);
    const uint32_t ssy = next_index(&b);
    emit(&b, SSY(0));
    emit(&b, MOV32I(0, 1));
    emit(&b, op_top(0xf0f8) | GUARD | 2ull); /* SYNC.EQ */
    emit(&b, MOV32I(0, 2));
    emit(&b, SYNC());
    const uint32_t join = next_index(&b);
    emit(&b, EXIT());
    const uint64_t target = SSY(offset_to(ssy, join));
    memcpy(b.bytes + SM_SPH_BYTES + 8u * ssy, &target, 8);
    load(&b);
    sm_thread_reset(&g_thread, 1);
    CHECK(run(), "SYNC.EQ program runs");
    CHECK(g_thread.r[0][0] == cases[i].want, "SYNC.EQ with %u: r0 %u", cases[i].value, g_thread.r[0][0]);
  }
}

/* Every FSWZADD operation: a + b, a - b, b - a, b. */
static void test_fswzadd_operations(void) {
  static const float want[4] = {8.0f, 2.0f, -2.0f, 3.0f};
  for (uint32_t op = 0; op < 4u; op++) {
    Builder b;
    begin(&b, SM_STAGE_PIXEL);
    emit(&b, MOV32I(1, (uint32_t)f_bits(5.0f)));
    emit(&b, MOV32I(2, (uint32_t)f_bits(3.0f)));
    emit(&b, FSWZADD(0, 1, 2, op * 0x55u));
    emit(&b, EXIT());
    load(&b);
    sm_thread_reset(&g_thread, 4);
    CHECK(run(), "FSWZADD program runs");
    for (uint32_t l = 0; l < 4u; l++)
      CHECK(as_f(g_thread.r[0][l]) == want[op], "FSWZADD op %u lane %u: %f", op, l, (double)as_f(g_thread.r[0][l]));
  }
}

/* VMNMX parts B2 and B3 (3-bit selectors): max(max(a.B2, b.B3), c). */
static void test_vmnmx_bytes(void) {
  const uint64_t part_mask = (7ull << 36) | (7ull << 28);
  const Sm_Vmnmx f = sm_vmnmx_fields((0x3b3405e060670805ull & ~part_mask) | (2ull << 36) | (3ull << 28));
  CHECK(f.a_bits == 8u && f.a_shift == 16u && f.b_bits == 8u && f.b_shift == 24u, "VMNMX B2 / B3 fields");
  CHECK(sm_vmnmx(f, 0x00450000u, 0x12ffffffu, 0) == 0x45u, "VMNMX of byte 2 and byte 3");
  const Sm_Vmnmx h = sm_vmnmx_fields((0x3b3405e060670805ull & ~part_mask) | (5ull << 36) | (4ull << 28));
  CHECK(h.a_bits == 16u && h.a_shift == 16u && h.b_bits == 16u && h.b_shift == 0u, "VMNMX H1 / H0 fields");
}

/* Lanes that took different ways through a block go on together after its
 * SYNC. Every round of the loop splits them by another bit of the lane number;
 * run apart from then on, they would need more steps than a program may take. */
#define MEET_ROUNDS 20000u
static void test_lanes_meet_again(void) {
  Builder b;
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, ALD(2, SM_ATTR_GENERIC, 1)); /* r2 = the lane */
  emit(&b, MOV32I(0, 0));
  emit(&b, MOV32I(1, 0));
  emit(&b, MOV32I(5, MEET_ROUNDS));
  const uint32_t pbk_at = next_index(&b);
  emit(&b, 0);
  const uint32_t loop_at = next_index(&b);
  emit(&b, (0x5b60ull << 48) | GUARD | (2ull << 49) | (PT << 39) | rb(5) | ra(0) | (0ull << 3) | PT); /* P0 = r0 == rounds */
  emit(&b, BRK(0, false));
  const uint32_t ssy_at = next_index(&b);
  emit(&b, 0);
  emit(&b, LOP_R(3, 0, 2, 0)); /* r3 = r0 & r2 */
  emit(&b, (0x3660ull << 48) | GUARD | (5ull << 49) | (PT << 39) | (0ull << 20) | ra(3) | (1ull << 3) | PT); /* P1 = r3 != 0 */
  const uint32_t bra_at = next_index(&b);
  emit(&b, 0);
  emit(&b, IADD32I(1, 1, 1));
  emit(&b, SYNC());
  const uint32_t else_at = next_index(&b);
  emit(&b, IADD32I(1, 1, 3));
  emit(&b, SYNC());
  const uint32_t join_at = next_index(&b);
  emit(&b, IADD32I(0, 0, 1));
  const uint32_t back_at = next_index(&b);
  emit(&b, 0);
  const uint32_t out_at = next_index(&b);
  emit(&b, EXIT());
  uint64_t w = PBK(offset_to(pbk_at, out_at));
  memcpy(b.bytes + SM_SPH_BYTES + 8u * pbk_at, &w, 8);
  w = SSY(offset_to(ssy_at, join_at));
  memcpy(b.bytes + SM_SPH_BYTES + 8u * ssy_at, &w, 8);
  w = BRA(offset_to(bra_at, else_at), 1, true); /* @!P1 BRA else */
  memcpy(b.bytes + SM_SPH_BYTES + 8u * bra_at, &w, 8);
  w = BRA(offset_to(back_at, loop_at), (uint32_t)PT, false);
  memcpy(b.bytes + SM_SPH_BYTES + 8u * back_at, &w, 8);
  load(&b);
  sm_thread_reset(&g_thread, SM_LANES);
  for (uint32_t l = 0; l < SM_LANES; l++) g_thread.attr_in[SM_ATTR_GENERIC / 4u][l] = l;
  CHECK(run(), "lanes that split every round meet again");
  for (uint32_t l = 0; l < SM_LANES; l++) {
    uint32_t want = 0;
    for (uint32_t i = 0; i < MEET_ROUNDS; i++) want += (i & l) ? 1u : 3u;
    CHECK(g_thread.r[1][l] == want, "lane %u: r1 %u, not %u", l, g_thread.r[1][l], want);
  }
}

/* A program cut off runs past its last word when its code gets there, by
 * falling through or by a branch; one that ends before does not, whatever
 * follows. LDL and STL say how much local memory it needs. */
static uint64_t STL(uint32_t s, uint32_t offset) { return op_top(0xef54) | GUARD | ((uint64_t)offset << 20) | ra(RZ) | rd(s); }
static uint64_t STS(uint32_t s, uint32_t offset) { return op_top(0xef5c) | GUARD | ((uint64_t)offset << 20) | ra(RZ) | rd(s); }
static void test_cut_program(void) {
  Builder b;
  const uint64_t filler = ALD(0, 0x80, 1);
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, filler);
  emit(&b, BRA(offset_to(next_index(&b), 9), 0, false)); /* where P0 says, over the EXIT */
  emit(&b, EXIT());
  for (uint32_t i = 0; i < 6u; i++) emit(&b, filler);
  load(&b);
  CHECK(sm_program_runs_past(&g_prog), "a branch over the exit falls off the end");
  emit(&b, EXIT());
  emit(&b, filler);
  load(&b);
  CHECK(!sm_program_runs_past(&g_prog), "every way ends in an exit; what follows is never reached");
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, SSY(800)); /* past what is there */
  emit(&b, SYNC());
  load(&b);
  CHECK(sm_program_runs_past(&g_prog), "a join past the end");
  begin(&b, SM_STAGE_VERTEX);
  emit(&b, EXIT());
  const uint32_t local = 0x900u; /* the header's local memory, unused */
  memcpy(b.bytes + 4, &local, sizeof(local));
  load(&b);
  CHECK(sm_program_local_bytes(&g_prog) == 0u, "no local memory used");
  emit(&b, STS(0, 0x2000));
  load(&b);
  CHECK(sm_program_local_bytes(&g_prog) == 0u, "shared memory is not local");
  emit(&b, STL(0, 0x10));
  load(&b);
  CHECK(sm_program_local_bytes(&g_prog) == local, "what the header asks for (%u)", sm_program_local_bytes(&g_prog));
  emit(&b, STL(0, 0xa00));
  load(&b);
  CHECK(sm_program_local_bytes(&g_prog) == 0xa04u, "or the farthest store (%u)", sm_program_local_bytes(&g_prog));
}

int main(void) {
  test_float_arith();
  test_integer_arith();
  test_branches();
  test_loop();
  test_attributes_and_select();
  test_pset();
  test_pixel_ops();
  test_texture_operands();
  test_kill_and_header();
  test_kill_helpers();
  test_extent();
  test_table_extent();
  test_divergence();
  test_lanes_meet_again();
  test_indirect_branch();
  test_funnel_shift();
  test_vmnmx();
  test_lea();
  test_lea_negative_immediate();
  test_iscadd_carry();
  test_atomics();
  test_global_load_sizes();
  test_ldc_segmented();
  test_shared_atomics();
  test_global_cas();
  test_surfaces();
  test_helper_lanes();
  test_image_store_forms();
  test_derivatives();
  test_conditional_exit();
  test_fset_cc_branch();
  test_half_precision();
  test_fmz();
  test_ffma_fused();
  test_state_attributes();
  test_alu_cases();
  test_alu_cbuf_forms();
  test_condition_codes();
  test_sync_condition();
  test_fswzadd_operations();
  test_vmnmx_bytes();
  test_cut_program();
  if (g_failures) {
    fprintf(stderr, "maxwell_shader_test: %d failure(s)\n", g_failures);
    return 1;
  }
  printf("maxwell_shader_test: ok\n");
  return 0;
}

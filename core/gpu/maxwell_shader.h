/**
 * Maxwell (SM 5.x) shader programs (§13): decode once, interpret per
 * invocation. This is the reference execution path for guest shaders -
 * the software rasterizer (gpu/raster3d) runs vertex and pixel programs
 * through it - and its decoded form is what a later WGSL translator
 * consumes.
 *
 * Program layout (NVIDIA "Shader Program Header" + GM10x ISA): a 0x50-
 * byte SPH, then 64-bit instruction words in bundles of four - one
 * scheduling-control word followed by three instructions. Branch targets
 * are byte offsets relative to the following instruction.
 *
 * Execution model: one invocation at a time, scalar. Warp-level
 * behaviour collapses accordingly: SSY/SYNC, PBK/BRK and PCNT/CONT are
 * single-entry reconvergence stacks; VOTE and SHFL see one active lane;
 * implicit texture LOD is the base level, so
 * implicit-LOD sampling reads the base level.
 *
 * Encodings were reconstructed from NVIDIA's open-gpu-doc and from the
 * behaviour of Mesa's (MIT) GM107 emitter; the code is Voland's own.
 */
#ifndef SWITCH_GPU_MAXWELL_SHADER_H
#define SWITCH_GPU_MAXWELL_SHADER_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

#define SM_SPH_BYTES 0x50u
#define SM_SPH_WORDS 20u
#define SM_MAX_WORDS 4096u      /* instruction words (incl. scheduling words) per program */
#define SM_MAX_TEXTURE_PCS 256u /* texture instructions listed per program (Sm_Program.texture_pcs) */
#define SM_REGISTERS 256u       /* R0-R254, RZ = 255 */
#define SM_RZ 255u
#define SM_REG_A_SHIFT 8u /* where an instruction names Ra and Rb */
#define SM_REG_B_SHIFT 20u
#define SM_PREDICATES 8u        /* P0-P6, PT = 7 */
#define SM_PT 7u
#define SM_ATTRIBUTE_WORDS 0x100u /* attribute space 0x000-0x3FC, by word */
#define SM_CBUF_SLOTS 18u
#define SM_CBUF_BYTES 0x10000u /* a constant buffer at most */
/* IADD3 fields: negations, extended (carry in), CC write; the register
 * form's A+B shift mode and per-operand 16-bit halves. */
#define IADD3_NEG_A_BIT 51u
#define IADD3_NEG_B_BIT 50u
#define IADD3_NEG_C_BIT 49u
#define IADD3_X_BIT 48u
#define IADD3_CC_BIT 47u
#define IADD3_MODE_BIT 37u
#define IADD3_HEIGHT_A_BIT 35u
#define IADD3_HEIGHT_B_BIT 33u
#define IADD3_HEIGHT_C_BIT 31u
#define IADD3_MODE_RIGHT_SHIFT 1u
#define IADD3_MODE_LEFT_SHIFT 2u
#define IADD3_HEIGHT_LOWER 1u
#define IADD3_HEIGHT_UPPER 2u
/* A result tested into a predicate (LOP @44, LOP3 register form @36). */
#define LOP_TEST_BIT 44u
#define LOP3_TEST_BIT 36u
#define LOP_TEST_FALSE 0u
#define LOP_TEST_TRUE 1u
#define LOP_TEST_ZERO 2u
#define LOP_TEST_NONZERO 3u
/* The condition-code write of most integer instructions, LOP3 included. */
#define SM_CC_BIT 47u
/* XMAD: signed 16-bit operands (every form), then what is added (0 = C). */
#define XMAD_SIGNED_A_BIT 48u
#define XMAD_SIGNED_B_BIT 49u
#define XMAD_CLO 1u
#define XMAD_CHI 2u
#define XMAD_CSFU 3u
#define XMAD_CBCC 4u
#define XMAD_X_BIT 38u      /* register and immediate forms */
#define XMAD_CBUF_X_BIT 54u /* constant-buffer forms */
#define SHR_BREV_BIT 40u
#define ISCADD32I_CC_BIT 52u
#define ISCADD32I_SHIFT_BIT 53u /* 5 bits */
#define F2I_H1_BIT 41u /* an f16 source: the register's high half */
#define AL2P_ADDRESS_BIT 20u /* 11 bits, signed */
#define AL2P_ADDRESS_BITS 11u
#define SM_TEXS_F32_BIT 59u /* TEXS/TLDS: results as f32 (set) or packed halves (clear) */
#define SM_STACK_DEPTH 16u
#define SM_LOCAL_BYTES 0x400u   /* per-invocation local memory (LDL/STL) */
#define SM_MAX_STEPS 1000000u   /* runaway guard per invocation */

/* Attribute addresses (bytes). */
#define SM_ATTR_LAYER 0x64u
#define SM_ATTR_VIEWPORT_INDEX 0x68u
#define SM_ATTR_POINT_SIZE 0x6Cu
#define SM_ATTR_POSITION 0x70u  /* x, y, z, w */
#define SM_ATTR_GENERIC 0x80u   /* + 16 * n, n < 32 */
#define SM_ATTR_GENERIC_COUNT 32u
#define SM_ATTR_CLIP_DISTANCE 0x2C0u /* + 4 * plane */
#define SM_CLIP_PLANES 8u
#define SM_ATTR_POINT_COORD 0x2E0u /* s, t (pixel inputs) */
#define SM_ATTR_INSTANCE_ID 0x2F8u
#define SM_ATTR_VERTEX_ID 0x2FCu
#define SM_ATTR_FRONT_FACING 0x3FCu

/* The top 13 bits that tell the load/store and barrier forms apart
 * (raw >> 48, masked): shared memory beside local, BAR.SYNC beside DEPBAR. */
#define SM_LDST_SPACE_MASK 0xfff8u
#define SM_LDS_OPCODE 0xef48u
#define SM_STS_OPCODE 0xef58u
#define SM_BAR_OPCODE 0xf0a8u

typedef enum Sm_Stage {
  SM_STAGE_VERTEX = 1,
  SM_STAGE_TESS_CONTROL = 2,
  SM_STAGE_TESS_EVAL = 3,
  SM_STAGE_GEOMETRY = 4,
  SM_STAGE_PIXEL = 5,
  SM_STAGE_COMPUTE = 6, /* no shader program header (gpu/compute.h) */
} Sm_Stage;

/* Pixel-shader input interpolation (SPH PS ImapGenericVector, 2 bits per
 * component). */
typedef enum Sm_Interp {
  SM_INTERP_UNUSED = 0,
  SM_INTERP_CONSTANT = 1,
  SM_INTERP_PERSPECTIVE = 2,
  SM_INTERP_SCREEN_LINEAR = 3,
} Sm_Interp;

typedef enum Sm_Op {
  SM_OP_INVALID = 0,
  SM_OP_SCHED, /* scheduling-control word */
  SM_OP_NOP,
  /* float */
  SM_OP_FADD, SM_OP_FADD32I, SM_OP_FMUL, SM_OP_FMUL32I, SM_OP_FFMA, SM_OP_FFMA32I,
  SM_OP_FMNMX, SM_OP_FSET, SM_OP_FSETP, SM_OP_FCMP, SM_OP_MUFU, SM_OP_RRO, SM_OP_FSWZADD,
  SM_OP_F2F, SM_OP_F2I, SM_OP_I2F, SM_OP_I2I,
  /* half precision (two f16 per register) */
  SM_OP_HADD2, SM_OP_HMUL2, SM_OP_HFMA2, SM_OP_HSET2, SM_OP_HSETP2,
  /* integer */
  SM_OP_IADD, SM_OP_IADD32I, SM_OP_IADD3, SM_OP_ISCADD, SM_OP_ISCADD32I, SM_OP_IMNMX,
  SM_OP_ISET, SM_OP_ISETP, SM_OP_ICMP, SM_OP_IMUL, SM_OP_IMUL32I, SM_OP_IMAD, SM_OP_XMAD,
  SM_OP_LOP, SM_OP_LOP32I, SM_OP_LOP3, SM_OP_SHL, SM_OP_SHR, SM_OP_BFE, SM_OP_BFI,
  SM_OP_POPC, SM_OP_FLO, SM_OP_PRMT, SM_OP_SEL, SM_OP_MOV, SM_OP_MOV32I,
  SM_OP_PSETP, SM_OP_PSET, SM_OP_P2R, SM_OP_R2P, SM_OP_CSETP,
  /* system / misc */
  SM_OP_S2R, SM_OP_CS2R, SM_OP_VOTE, SM_OP_SHFL, SM_OP_BARRIER, /* DEPBAR, BAR, MEMBAR */
  /* memory */
  SM_OP_ALD, SM_OP_AST, SM_OP_IPA, SM_OP_LDC, SM_OP_LD, SM_OP_ST, SM_OP_LDG, SM_OP_STG,
  SM_OP_LDL, SM_OP_STL, SM_OP_OUT,
  /* texture */
  SM_OP_TEX, SM_OP_TEX_B, SM_OP_TEXS, SM_OP_TLD, SM_OP_TLDS, SM_OP_TLD4, SM_OP_TLD4S, SM_OP_TXQ, SM_OP_TMML,
  SM_OP_TLD_B, SM_OP_TLD4_B, SM_OP_TXQ_B, SM_OP_TMML_B, SM_OP_TXD_B, /* bindless: the handle in a register */
  SM_OP_TXD, /* the last texture op (sm_is_texture_op) */
  /* control */
  SM_OP_BRA, SM_OP_SSY, SM_OP_SYNC, SM_OP_PBK, SM_OP_BRK, SM_OP_PCNT, SM_OP_CONT,
  SM_OP_CAL, SM_OP_RET, SM_OP_EXIT, SM_OP_KIL,
  SM_OP_ATOM, /* global atomic: Rd = old, memory = op(old, Rb) */
  SM_OP_RED, /* global reduction: memory = op(old, Rb), nothing returned */
  SM_OP_LEA, /* Rd = (Ra << shift) + B, carry to a predicate */
  SM_OP_SUST, /* surface store: formatted (.P) or raw (.D) through Sm_Env.surface_store */
  SM_OP_SHF, /* funnel shift of Rc:Ra (64-bit pairs) */
  SM_OP_BRX, /* indirect: target = next + Ra + imm (Ra from a jump table) */
  SM_OP_VMNMX, /* video min/max of Ra, B, then a second min/max/merge with Rc */
  SM_OP_ATOM_CAS, /* global compare-and-swap: Rd = old, memory = Rb+1 where old was Rb */
  SM_OP_ATOMS, /* shared-memory atomic: Rd = old, shared = op(old, Rb) */
  SM_OP_ATOMS_CAS, /* shared-memory compare-and-swap, as ATOM_CAS */
  SM_OP_SULD, /* surface load, .P or .D, through Sm_Env.surface_load */
  SM_OP_SUATOM, /* surface atomic (and compare-and-swap) through Sm_Env.surface_atomic */
  SM_OP_SURED, /* surface reduction: SUATOM without a result, through Sm_Env.surface_atomic */
  SM_OP_CSET, /* a condition-code test into a register */
  SM_OP_LEA_HI, /* Rd = the high word of (Rc:Ra << shift), + B */
  /* A predicated KIL with a derivative read after it (sm_program_decode
   * tells it apart): the pixel is dead, but its lane runs on as a helper,
   * so its quad's other pixels keep a neighbour. No control flow. */
  SM_OP_KIL_HELPER,
  SM_OP_AL2P, /* attribute address: Ra + imm, for an indexed ALD / AST / IPA */
  SM_OP_VMAD, /* video multiply-add of byte or half parts of Ra, B, plus Rc */
  SM_OP_COUNT
} Sm_Op;

/* Second-source form for the R/C/I opcode families. */
typedef enum Sm_Form {
  SM_FORM_REG = 0,  /* Rb (bits 20-27) */
  SM_FORM_CBUF,     /* c[bits 34-38][bits 20-33 * 4] */
  SM_FORM_IMM,      /* 20-bit immediate, sign at bit 56 */
  SM_FORM_IMM32,    /* bits 20-51 */
  SM_FORM_REG_CBUF, /* 3-source: b = Rc slot (bits 39-46), c = cbuf */
} Sm_Form;

typedef struct Sm_Insn {
  uint64_t raw;
  uint16_t op;      /* Sm_Op */
  uint8_t form;     /* Sm_Form */
  uint8_t pred;     /* bits 0-2 predicate, bit 3 negate; 7 = always */
  uint8_t cbuf;     /* constant buffer slot for SM_FORM_CBUF / REG_CBUF */
  uint16_t next;    /* word to run after this one falls through (scheduling words and no-ops skipped) */
  uint32_t imm;     /* immediate value, or constant-buffer byte offset */
  int32_t target;   /* branch / stack target word index, -1 none */
} Sm_Insn;

/* A pixel program's depth output follows its colour outputs and the
 * sample mask's register, which is reserved even when unused. */
#define SM_DEPTH_OUTPUT_SKIP 1u

typedef struct Sm_Header {
  uint32_t words[SM_SPH_WORDS];
  Sm_Stage stage;
  bool kills_pixels;
  bool mrt_enable;
  /* VTG: generic inputs read / outputs written (bit per component,
   * vector*4 + comp). */
  uint32_t input_generic[4];      /* 128 bits */
  uint32_t output_generic[4];     /* 128 bits */
  /* PS: interpolation per generic input component (vector*4 + comp). */
  uint8_t input_interp[SM_ATTR_GENERIC_COUNT * 4u];
  uint8_t position_interp[4];     /* PS position x/y/z/w inputs */
  uint32_t omap_target;           /* PS: 4 bits per render target */
  bool omap_depth;
  bool omap_sample_mask;
  uint32_t local_memory_bytes;
} Sm_Header;

typedef struct Sm_Program {
  uint64_t address;               /* GPU VA of the SPH */
  uint32_t hash;                  /* of SPH + code as read */
  uint32_t byte_size;             /* SPH + code bytes considered */
  uint32_t word_count;
  Sm_Header header;
  uint32_t cbuf_used;             /* bit per slot */
  uint32_t cbuf_extent[SM_CBUF_SLOTS]; /* one past the last byte it can read; SM_CBUF_BYTES when an index is not known to be clamped */
  uint32_t handle_extent;         /* one past the last bound texture's or image's handle, in the texture constant buffer (0: none) */
  uint32_t unknown_ops;           /* words that decoded as SM_OP_INVALID (diagnostics) */
  /* Pixel programs: which fragment inputs vary per pixel beyond the
   * generic varyings (lets the rasterizer shade flat triangles once). */
  bool reads_fragcoord_xy;        /* IPA a[0x70]/a[0x74], or an indexed IPA */
  bool reads_fragcoord_z;         /* IPA a[0x78] */
  /* Uses lanes' neighbours (FSWZADD, SHFL): pixel programs then run in
   * 2x2 quads, lanes 4q..4q+3 = top-left, top-right, bottom-left,
   * bottom-right, with helper lanes for uncovered quad members. */
  bool uses_quads;
  /* Has TEX.B or another bindless form (sm_is_bindless_texture_op): a
   * texture handle comes from a register, not from the texture constant
   * buffer at an index the instruction names. */
  bool uses_bindless_textures;
  /* Writes memory (STG, ST, ATOM, RED, SUST, SUATOM, SURED): a pixel program with
   * no target to draw into still has an effect. */
  bool stores_memory;
  bool global_atomics; /* ATOM, RED, ATOM.CAS */
  bool uses_surfaces;  /* SUST, SULD, SUATOM, SURED: images through texture headers */
  bool loads_surfaces; /* SULD, SUATOM, SURED */
  /* Writes a[0x64] (layer) or a[0x68] (viewport index): which target
   * layer, or which viewport and scissor, its primitives go to. A viewport
   * index stored from RZ alone is 0, as if never written: not counted. */
  bool writes_layer, writes_viewport_index;
  /* A geometry program that passes each triangle through and only chooses
   * its layer (sm_layer_copy): the address of the generic input the layer
   * comes from (0: any other program), and the generic outputs it writes,
   * each a copy of the same input (as Sm_Header.output_generic). */
  uint32_t layer_from;
  uint32_t copied_generic[4];
  /* A vertex program's outputs the fixed function takes: the point size
   * (a[0x6c]) and the user clip distances (bit per plane). */
  bool writes_point_size;
  uint8_t clip_distances;
  /* A pixel program reads its place in the point (a[0x2e0], a[0x2e4]);
   * multiplied: through IPA.MULTIPLY, so the input is the coordinate / w. */
  bool reads_point_coord, point_coord_multiplied;
  /* Its texture instructions' words in order: per-draw setup visits these
   * rather than every instruction. texture_pc_count counts them all; above
   * SM_MAX_TEXTURE_PCS only the first are listed (sm_texture_pcs_complete). */
  uint32_t texture_pc_count;
  uint16_t texture_pcs[SM_MAX_TEXTURE_PCS];
  Sm_Insn insns[SM_MAX_WORDS];
} Sm_Program;

static inline bool sm_texture_pcs_complete(const Sm_Program *p) { return p->texture_pc_count <= SM_MAX_TEXTURE_PCS; }
static inline bool sm_is_texture_op(uint16_t op) { return op >= SM_OP_TEX && op <= SM_OP_TXD; }
static inline bool sm_is_global_atomic(uint16_t op) { return op == SM_OP_ATOM || op == SM_OP_RED || op == SM_OP_ATOM_CAS; }
static inline bool sm_is_shared_atomic(uint16_t op) { return op == SM_OP_ATOMS || op == SM_OP_ATOMS_CAS; }
static inline bool sm_is_surface_op(uint16_t op) {
  return op == SM_OP_SUST || op == SM_OP_SULD || op == SM_OP_SUATOM || op == SM_OP_SURED;
}
/* The control instructions that test a condition code beside their
 * predicate, in the word's low bits. */
#define SM_CC_TEST_MASK 0x1fu
#define SM_CC_TRUE 15u
static inline bool sm_tests_cc(uint16_t op) {
  return op == SM_OP_BRA || op == SM_OP_BRX || op == SM_OP_EXIT || op == SM_OP_KIL || op == SM_OP_BRK || op == SM_OP_CONT ||
         op == SM_OP_RET || op == SM_OP_SYNC;
}

/* LDC's index mode (bits 44-45): .IS (arrays of uniform blocks) takes the
 * slot from the instruction's plus Ra[31:16], the offset from Ra[15:0].
 * .ISL is read the same way, .IL as the plain form: how the "linear" modes
 * run past a buffer's end is not documented. */
#define SM_LDC_MODE_BIT 44u
#define SM_LDC_LINEAR 1u
#define SM_LDC_SEGMENTED 2u
static inline uint32_t sm_ldc_mode(uint64_t raw) { return (uint32_t)(raw >> SM_LDC_MODE_BIT) & 3u; }
/* The slot depends on Ra (RZ: it is the instruction's). */
static inline bool sm_ldc_segmented(uint64_t raw) {
  return (sm_ldc_mode(raw) & SM_LDC_SEGMENTED) != 0 && ((raw >> 8) & 0xffu) != SM_RZ;
}
static inline bool sm_is_bindless_texture_op(uint16_t op) {
  return op == SM_OP_TEX_B || (op >= SM_OP_TLD_B && op <= SM_OP_TXD_B);
}
#define SM_SURFACE_HANDLE_SHIFT 39u /* SUST, SULD, SUATOM, SURED: the handle's register */
/* The register a bindless texture instruction's handle is in: Rb, but Ra
 * of TXD.B and TXQ.B; and a surface instruction's. */
static inline uint32_t sm_bindless_handle_reg(const Sm_Insn *in) {
  if (sm_is_surface_op(in->op)) return (uint32_t)(in->raw >> SM_SURFACE_HANDLE_SHIFT) & SM_RZ;
  const uint32_t shift = in->op == SM_OP_TXD_B || in->op == SM_OP_TXQ_B ? SM_REG_A_SHIFT : SM_REG_B_SHIFT;
  return (uint32_t)(in->raw >> shift) & SM_RZ;
}

/* Texture requests the interpreter hands to its environment. */
typedef enum Sm_Tex_Kind {
  SM_TEX_SAMPLE = 0, /* filtered, float coordinates */
  SM_TEX_FETCH,      /* texel fetch, integer coordinates */
  SM_TEX_GATHER,
  SM_TEX_QUERY_DIMS,
  SM_TEX_QUERY_LOD,
} Sm_Tex_Kind;

/* Lanes of one SIMT invocation (Sm_Thread below): a bit per lane. */
#define SM_LANES 32u
typedef uint32_t Sm_Mask;

typedef struct Sm_Tex_Request {
  Sm_Tex_Kind kind;
  uint32_t handle;      /* bits 0-19 texture header index, 20-31 sampler index */
  uint8_t dims;         /* 1, 2, 3 */
  bool array;
  bool cube;
  bool shadow;
  bool has_lod;         /* explicit LOD (LL / LZ / TLD.LL) */
  bool has_bias;
  bool has_offset;
  bool has_texel_offsets; /* GATHER: one offset per result (TLD4 PTP) in texel_offset */
  uint8_t gather_component;
  int8_t texel_offset[4][2];
  float coords[3];      /* SAMPLE / GATHER */
  int32_t icoords[3];   /* FETCH */
  float layer;          /* array index (float for SAMPLE, rounded) */
  float lod;            /* LOD, or bias */
  float dref;
  int32_t offset[3];
  int32_t ilod;         /* FETCH / QUERY */
  uint32_t pc;          /* the texture instruction's word index */
} Sm_Tex_Request;

#define SM_SURFACE_BYTE_X 0x10u /* beside a surface access's target: x is a byte offset */

/* Everything an invocation reads from outside its registers. */
typedef struct Sm_Env {
  const uint8_t *cbuf[SM_CBUF_SLOTS];
  uint32_t cbuf_size[SM_CBUF_SLOTS];
  uint32_t texture_cbuf_slot; /* SET_BINDLESS_TEXTURE: bound texture handles live here */
  void *user;
  /* Writes four results (floats, or raw integers for integer formats). */
  void (*texture)(void *user, const Sm_Tex_Request *request, uint32_t out[4]);
  /* Optional, preferred when set: every lane of one texture instruction at
   * once - requests[l] -> out[l] for each lane set in `lanes` (out is
   * pre-filled with 0, 0, 0, 1). Must give the per-lane results of
   * `texture`; it exists to resolve a handle once per instruction. */
  void (*texture_batch)(void *user, const Sm_Tex_Request *requests, Sm_Mask lanes, uint32_t (*out)[4]);
  bool (*global_read)(void *user, uint64_t gpu_va, void *out, uint32_t size);
  bool (*global_write)(void *user, uint64_t gpu_va, const void *src, uint32_t size);
  /* Held over each ATOM, ATOM.CAS and RED when invocations on other host
   * threads share the global memory; NULL when none do. */
  atomic_flag *atomics;
  /* SUST, one lane: store to the surface (image) `handle` names, at texel
   * coords (x, y, then the 3D slice or array layer). Formatted (.P):
   * `data` holds the RGBA components `mask` selects, as the shader has
   * them (floats for float/normalized formats, integers otherwise), for
   * the surface's format to convert. Raw (.D): `raw_bytes` (1-16) bytes
   * from `data`, little-endian. `target` is the instruction's field
   * (0 1D, 2 buffer, 4 1D array, 6 2D, 8 2D array, 10 3D), plus
   * SM_SURFACE_BYTE_X when x counts bytes (.BA). Optional. */
  void (*surface_store)(void *user, uint32_t handle, uint32_t target, const uint32_t coords[3], const uint32_t data[4],
                        uint32_t mask, uint32_t raw_bytes);
  /* SULD, one lane: the texel converted from the surface's format (raw_bytes
   * 0) or its raw bytes; `out` stays as given (zeros) outside the image.
   * SUATOM, one lane: the texel's old value, which `op` (SM_ATOM_*) of
   * `size` replaces - indivisibly, whatever thread calls. Both optional. */
  void (*surface_load)(void *user, uint32_t handle, uint32_t target, const uint32_t coords[3], uint32_t raw_bytes,
                       uint32_t out[4]);
  uint64_t (*surface_atomic)(void *user, uint32_t handle, uint32_t target, const uint32_t coords[3], uint32_t op,
                             uint32_t size, uint64_t src, uint64_t compare);
  /* Compute: the block's shared memory (LDS/STS, ATOMS); NULL elsewhere,
   * where they act per invocation as LDL/STL. The groups of a program with
   * ATOMS run one after the other, never on several threads. */
  uint8_t *shared;
  uint32_t shared_bytes;
} Sm_Env;

/* Invocations run SIMT-style in up to SM_LANES lanes: each instruction
 * is decoded once and applied to every active lane. Register files are
 * lane-minor (r[register][lane]); predicates and condition codes are lane
 * masks. Lanes whose branches disagree split into separate warps that
 * each keep their own reconvergence stack, so every lane observes exactly
 * the scalar semantics. */
#define SM_ALL_LANES ((Sm_Mask)0xFFFFFFFFu)

typedef struct Sm_Thread {
  uint32_t lanes;                        /* lanes in use, 1..SM_LANES */
  uint32_t r[SM_REGISTERS][SM_LANES];    /* r[SM_RZ] stays zero */
  Sm_Mask p[SM_PREDICATES];              /* p[SM_PT] = every lane */
  Sm_Mask cc_carry;
  Sm_Mask cc_zero;
  Sm_Mask cc_sign;
  Sm_Mask cc_overflow;
  uint32_t attr_in[SM_ATTRIBUTE_WORDS][SM_LANES];  /* VTG inputs; PS interpolated values */
  uint32_t attr_out[SM_ATTRIBUTE_WORDS][SM_LANES]; /* VTG outputs */
  uint32_t vertex_id[SM_LANES];
  uint32_t instance_id[SM_LANES];
  Sm_Mask front_facing;
  Sm_Mask killed;
  /* Quad lanes that are no covered pixel (sm_thread_reset*: none): they
   * compute, but store nothing. An atomic gives them 0, a compare-and-swap
   * the value it compared, so that a retry loop ends. */
  Sm_Mask helpers;
  /* Compute (sm_group_run): each lane's thread id in the block and the
   * block's id in the grid (S2R SR_TID*, SR_CTAID*). */
  uint32_t tid[3][SM_LANES];
  uint32_t ctaid[3];
  bool faulted;                          /* runaway / bad branch (any lane) */
  uint32_t discard[SM_LANES];            /* writes to RZ land here */
  uint8_t local[SM_LANES][SM_LOCAL_BYTES];
} Sm_Thread;

/* Parses the 0x50-byte header. */
void sm_header_parse(const uint32_t words[SM_SPH_WORDS], Sm_Header *out);

/* Decodes `size` bytes (SPH + code) at `bytes` into `out`. */
void sm_program_decode(const uint8_t *bytes, uint32_t size, uint64_t address, Sm_Program *out);

/* The handle of a surface instruction that names it in the texture constant
 * buffer; false when it comes from a register. */
bool sm_surface_bound_handle(const Sm_Env *env, const Sm_Insn *in, uint32_t *handle);
/* A store or reduction of one 32-bit word in a 2D image whose handle is in
 * a register: what a GPU image pass can do. op: SM_ATOM_EXCH for SUST, else
 * SURED's; coords, data: the first registers. False: another form. */
typedef struct Sm_Image_Store {
  uint32_t op, coords, data;
} Sm_Image_Store;
bool sm_image_store(const Sm_Insn *in, Sm_Image_Store *out);
/* A formatted store (SUST.P) to a 2D image, or one with a third coordinate
 * (`layered`: a 3D image's slice, a 2D array's layer; `volume`: the
 * former). coords, data: the first registers (SM_RZ: zeros); mask: the
 * components stored, packed from data. False: another form. */
typedef struct Sm_Surface_Store {
  uint32_t coords, data, mask;
  bool layered, volume;
} Sm_Surface_Store;
bool sm_surface_store(const Sm_Insn *in, Sm_Surface_Store *out);

/* Bytes of a program worth reading: stops after the self-branch the
 * compiler appends past the last EXIT, or at `size`. Returns SPH + code. */
uint32_t sm_program_extent(const uint8_t *bytes, uint32_t size);
/* Whether a decoded program can run past its last word: it was cut off. A
 * jump table's targets are not known here and do not count. */
bool sm_program_runs_past(const Sm_Program *program);
/* The local memory a program that uses any (LDL, STL) needs: what its header
 * asks for, or the farthest offset it names. */
uint32_t sm_program_local_bytes(const Sm_Program *program);

/* FNV-1a over a byte range (program cache validation). */
uint32_t sm_hash(const uint8_t *bytes, uint32_t size);
typedef struct Sm_Shf {
  bool left, wrap, high, wide, is_signed;
} Sm_Shf;
Sm_Shf sm_shf_fields(uint64_t raw);
uint32_t sm_shf(Sm_Shf f, uint32_t a, uint32_t s, uint32_t c);
/* IADD / IADD32I: a' + b' + the carry in. A negated operand is its bitwise
 * NOT plus one more carry in (so 0 - 0 carries out); with .X the condition
 * code's carry is there instead, the high half of a 64-bit negation. Both
 * negations at once mean .PO: a + b + 1. */
typedef struct Sm_Iadd {
  bool not_a, not_b;
  bool one; /* one more, not from the condition code */
  bool x;   /* the condition code's carry in */
  bool sat, cc;
} Sm_Iadd;
Sm_Iadd sm_iadd_fields(const Sm_Insn *in);
/* AL2P's immediate, sign-extended. */
uint32_t sm_al2p_offset(uint64_t raw);
/* LEA: (Ra << shift) + B; LEA.HI: the high word of Rc:Ra << shift, + B.
 * .NEG and .X as IADD's. */
typedef struct Sm_Lea {
  bool neg, x, cc;
  uint32_t shift, pd;
} Sm_Lea;
Sm_Lea sm_lea_fields(const Sm_Insn *in);
/* Global atomics (ATOM, RED): the operation and the operand size fields. */
enum { SM_ATOM_ADD = 0, SM_ATOM_MIN = 1, SM_ATOM_MAX = 2, SM_ATOM_INC = 3, SM_ATOM_DEC = 4, SM_ATOM_AND = 5,
       SM_ATOM_OR = 6, SM_ATOM_XOR = 7, SM_ATOM_EXCH = 8, SM_ATOM_CAS = 15 };
enum { SM_ATOM_U32 = 0, SM_ATOM_S32 = 1, SM_ATOM_U64 = 2, SM_ATOM_F32 = 3, SM_ATOM_S64 = 5 };
/* SUATOM only: 32 or 64 bits, signed as the surface's own type is. */
enum { SM_ATOM_SD32 = 6, SM_ATOM_SD64 = 7 };
/* The value an atomic leaves in memory, from the old value and the operand. */
uint64_t sm_atomic(uint32_t op, uint32_t size, uint64_t old, uint64_t src);
/* ATOMS (the block's shared memory; bits 28-29 the size, 30-51 a signed
 * word offset) and the compare-and-swaps, whose Rb.. holds the compared
 * value, then the new one. */
typedef struct Sm_Shared_Atomic {
  uint32_t op, size; /* SM_ATOM_* */
  int32_t offset;    /* bytes */
} Sm_Shared_Atomic;
Sm_Shared_Atomic sm_shared_atomic_fields(const Sm_Insn *in);
#define SM_ATOM_CAS_WIDE_BIT 49u  /* ATOM.CAS: b64 */
#define SM_ATOMS_CAS_WIDE_BIT 52u /* ATOMS.CAS: b64 */
/* VMNMX fields: per source a lane (width 8/16/32 bits, the bit offset
 * of the selected part) and a sign; MX picks max for the first step, op
 * the second step with Rc (SM_VOP_*). */
enum { SM_VOP_MRG_16H = 0, SM_VOP_MRG_16L = 1, SM_VOP_MRG_8B0 = 2, SM_VOP_MRG_8B2 = 3, SM_VOP_ACC = 4,
       SM_VOP_MIN = 5, SM_VOP_MAX = 6 };
typedef struct Sm_Vmnmx {
  uint32_t a_bits, a_shift, b_bits, b_shift, op;
  bool a_signed, b_signed, b_reg, mx;
} Sm_Vmnmx;
Sm_Vmnmx sm_vmnmx_fields(uint64_t raw);
uint32_t sm_vmnmx(Sm_Vmnmx f, uint32_t a, uint32_t b, uint32_t c);
/* VMAD (PTX vmad): part of Ra * part of B (8 or 16 bits each) + Rc, exactly,
 * then shifted right (0, 7 or 15) and optionally saturated to 32 bits -
 * signed when either part is. */
typedef struct Sm_Vmad {
  Sm_Vmnmx parts; /* the operand fields, which VMNMX shares */
  uint32_t shift;
  bool sat;
} Sm_Vmad;
Sm_Vmad sm_vmad_fields(uint64_t raw);
uint32_t sm_vmad(Sm_Vmad f, uint32_t a, uint32_t b, uint32_t c);
/* BRX at word `index` with Ra = `ra`: the target word, -1 if misaligned. */
int64_t sm_brx_target(const Sm_Insn *in, uint32_t index, uint32_t ra);

/* Clears registers, predicates and flags for `lanes` lanes. Attribute
 * arrays are left to the caller. */
void sm_thread_reset(Sm_Thread *thread, uint32_t lanes);

/* Predicates and flags only: registers keep stale values (programs never
 * read a register they did not write; RZ is not stored). For per-pixel
 * use. */
void sm_thread_reset_light(Sm_Thread *thread, uint32_t lanes);

/* Runs `thread->lanes` invocations from the first instruction until every
 * lane has reached EXIT (or KIL). Returns false when the program faulted
 * (runaway, bad stack). */
bool sm_run(const Sm_Program *program, const Sm_Env *env, Sm_Thread *thread);

/* Compute: one group of up to SM_LANES threads of a block, run until all
 * of its lanes exit (SM_GROUP_DONE) or reach BAR.SYNC (SM_GROUP_BARRIER;
 * the next sm_group_run continues past it). The caller runs every group
 * of the block to the barrier before continuing any. */
typedef enum Sm_Group_Status { SM_GROUP_DONE, SM_GROUP_BARRIER, SM_GROUP_FAULT } Sm_Group_Status;
#define SM_GROUP_STATE_BYTES (64u * 1024u)
typedef struct Sm_Group_State {
  _Alignas(8) uint8_t bytes[SM_GROUP_STATE_BYTES];
} Sm_Group_State;
void sm_group_begin(Sm_Group_State *state, const Sm_Thread *thread);
Sm_Group_Status sm_group_run(const Sm_Program *program, const Sm_Env *env, Sm_Thread *thread, Sm_Group_State *state);

/* Short mnemonic for diagnostics. */
const char *sm_op_name(Sm_Op op);

/* FMUL / FFMA / FMUL32I / FFMA32I multiply mode field (2 bits; FMUL's at
 * bit 44, the others' at 53): MUL_MODE_FMZ makes a product with a zero
 * factor zero, even against infinity or NaN (D3D9's rule). */
#define FMUL_MODE_BIT 44
#define FFMA_MODE_BIT 53
#define MUL_MODE_FMZ 2u

#endif /* SWITCH_GPU_MAXWELL_SHADER_H */

/**
 * Video decode (DESIGN §13): the H.264 picture-setup parse
 * (hle/services/nvdrv/nvdec.h) and the video stream's requests and
 * frame slots (video/video_stream.h), web ring and native backend alike.
 */
#define CHECK_NAME "video_test"
#include "check.h"

#include "hle/services/nvdrv/nvdec.h"
#include "video/h264.h"
#include "video/video_stream.h"

#include <string.h>

static void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static uint32_t rd32(const uint8_t *p) {
  uint32_t v;
  memcpy(&v, p, 4);
  return v;
}

static void test_h264_params(void) {
  static uint8_t s[NVDEC_PIC_SETUP_BYTES];
  memset(s, 0, sizeof(s));
  wr32(s + 0x48, 2733);         /* stream_len */
  wr32(s + 0x58, 2);            /* log2_max_pic_order_cnt_lsb_minus4 */
  wr32(s + 0x60, 1);            /* frame_mbs_only */
  wr32(s + 0x64, 80);           /* width in MBs */
  wr32(s + 0x68, 45);           /* height in MBs */
  wr32(s + 0x70, 1);            /* CABAC */
  wr32(s + 0x78, 3);            /* num_ref_idx_l0_active_minus1 */
  wr32(s + 0x80, 1);            /* deblocking control present */
  wr32(s + 0x88, 1);            /* transform 8x8 */
  /* direct_8x8 (bit 1), weighted_pred (bit 2), log2_max_frame_num_minus4 = 5,
   * pic_init_qp_minus26 = -3, chroma_qp_index_offset = -2, second = -2. */
  const uint32_t flags = (1u << 1) | (1u << 2) | (5u << 8) | ((uint32_t)(-3 & 0x3F) << 16) |
                         ((uint32_t)(-2 & 0x1F) << 22) | ((uint32_t)(-2 & 0x1F) << 27);
  wr32(s + 0xB0, flags);
  wr32(s + 0xB4, 2);            /* weighted_bipred_idc */
  memset(s + 0x1C0, 16, 96 + 128); /* flat scaling lists */
  H264_Params p;
  nvdec_h264_params(s, &p);
  CHECK(nvdec_h264_stream_length(s) == 2733u);
  CHECK(p.width_mbs == 80u && p.height_mbs == 45u && p.frame_mbs_only);
  CHECK(p.log2_max_poc_lsb_minus4 == 2u && p.entropy_coding_mode && p.num_ref_idx_l0_default_minus1 == 3u);
  CHECK(p.deblocking_filter_control_present && p.transform_8x8_mode && p.direct_8x8_inference && p.weighted_pred);
  CHECK(p.log2_max_frame_num_minus4 == 5u && p.pic_init_qp_minus26 == -3);
  CHECK(p.chroma_qp_index_offset == -2 && p.second_chroma_qp_index_offset == -2 && p.weighted_bipred_idc == 2u);
  CHECK(p.chroma_format_idc == 1u && !p.scaling_matrix_present);
  CHECK(p.max_num_ref_frames == 4u); /* l0 default active + 1 */
  /* DPB entries with a top/bottom marking are references (Silksong's words). */
  CHECK(nvdec_h264_references(s) == 0u);
  wr32(s + 0xC0, 0x00223000u);
  wr32(s + 0xD0, 0x00223081u);
  wr32(s + 0xE0, 0x00003002u); /* state set, unmarked: not a reference */
  CHECK(nvdec_h264_references(s) == 2u);
  memset(s + 0xC0, 0, 0x30);
  /* A non-flat 4x4 list turns the matrices on, read in zig-zag order. */
  s[0x1C0 + 4] = 20; /* raster (row 1, col 0) = zig-zag position 2 */
  nvdec_h264_params(s, &p);
  CHECK(p.scaling_matrix_present && p.scaling_4x4[0][2] == 20u && p.scaling_4x4[0][1] == 16u);
  /* Parameter sets come out as two Annex-B NAL units. */
  uint8_t ps[512];
  const size_t n = h264_write_parameter_sets(&p, ps, sizeof(ps));
  CHECK(n > 10u && rd32(ps) == 0x01000000u && ps[4] == 0x67);
  bool pps = false;
  for (size_t i = 5; i + 4 < n; i++) pps |= ps[i] == 0 && ps[i + 1] == 0 && ps[i + 2] == 0 && ps[i + 3] == 1 && ps[i + 4] == 0x68;
  CHECK(pps);
  char codec[16];
  h264_codec_string(codec);
  CHECK(!strcmp(codec, "avc1.640033"));
}

static uint8_t g_region[VIDEO_REGION_BYTES];

typedef struct Backend_Log {
  uint32_t configures, decodes, last_sequence, last_bytes;
  bool last_key;
} Backend_Log;

static void log_configure(void *user, uint32_t generation, uint32_t width, uint32_t height, const char *codec) {
  (void)generation;
  (void)codec;
  Backend_Log *log = (Backend_Log *)user;
  CHECK(width == 1280u && height == 720u);
  log->configures++;
}
static void log_decode(void *user, uint32_t generation, uint32_t sequence, bool key, const uint8_t *data,
                       uint32_t bytes) {
  (void)generation;
  (void)data;
  Backend_Log *log = (Backend_Log *)user;
  log->decodes++;
  log->last_sequence = sequence;
  log->last_key = key;
  log->last_bytes = bytes;
}

/* VP8: the frame tag and key-frame header rebuilt from nvdec_vp8_pic_s. */
static void test_vp8_header(void) {
  uint8_t s[NVDEC_PIC_SETUP_BYTES], h[NVDEC_VP8_MAX_HEADER];
  memset(s, 0, sizeof(s));
  s[0x38] = 0x80; s[0x39] = 0x07; /* 1920 */
  s[0x3A] = 0x38; s[0x3B] = 0x04; /* 1080 */
  s[0x3C] = 1;                    /* key frame */
  s[0x40] = 0x34; s[0x41] = 0x12; /* first partition 0x1234 bytes */
  s[0x48] = 0x00; s[0x49] = 0x40; /* 0x4000 bytes of bitstream */
  Nvdec_Vp8_Picture p;
  CHECK(nvdec_vp8_header(s, h, &p) == 10u);
  CHECK(p.width == 1920u && p.height == 1080u && p.key && p.length == 0x4000u);
  /* tag: key (bit 0 clear), version 0, show_frame, size << 5 = 0x24690 | 0x10 */
  CHECK(h[0] == 0x90 && h[1] == 0x46 && h[2] == 0x02);
  CHECK(h[3] == 0x9D && h[4] == 0x01 && h[5] == 0x2A);
  CHECK(h[6] == 0x80 && h[7] == 0x07 && h[8] == 0x38 && h[9] == 0x04);
  s[0x3C] = 0; /* inter frame: the tag alone */
  s[0x3D] = 1; /* version 1 */
  CHECK(nvdec_vp8_header(s, h, &p) == 3u);
  CHECK(!p.key && h[0] == (0x90 | 0x01 | 0x02) && h[1] == 0x46 && h[2] == 0x02);
}

/* CurrPicIdx (FLAGS2 bits 2-8) beside weighted_bipred_idc (bits 0-1):
 * Hollow Knight's intro decodes pictures 0, 1, 2 with bipred 2. */
static void test_h264_current_picture(void) {
  uint8_t s[NVDEC_PIC_SETUP_BYTES];
  memset(s, 0, sizeof(s));
  s[0xB4] = 0x02;
  CHECK(nvdec_h264_current_picture(s) == 0u);
  s[0xB4] = 0x06; s[0xB5] = 0x42;
  CHECK(nvdec_h264_current_picture(s) == 1u);
  s[0xB4] = 0x0A; s[0xB5] = 0x84;
  CHECK(nvdec_h264_current_picture(s) == 2u);
}

static void test_stream_ring(void) {
  Video_Stream v;
  video_stream_init(&v, g_region, NULL, NULL);
  CHECK(rd32(g_region) == GPU_STREAM_MAGIC);
  video_configure(&v, 1280, 720, "avc1.640033");
  const uint8_t au[5] = {0, 0, 1, 0x65, 0x88};
  CHECK(video_decode(&v, true, au, sizeof(au)) == 1u);
  CHECK(video_decode(&v, false, au, sizeof(au)) == 2u);
  /* The ring holds CONFIGURE then two DECODEs, framed like the GPU stream. */
  const uint8_t *ring = g_region + VIDEO_RING_OFFSET;
  CHECK(rd32(ring) == VIDEO_REC_CONFIGURE && rd32(ring + 8) == 1u && rd32(ring + 12) == 1280u);
  CHECK(!strcmp((const char *)ring + 8 + 16, "avc1.640033"));
  const uint8_t *d = ring + rd32(ring + 4);
  CHECK(rd32(d) == VIDEO_REC_DECODE && rd32(d + 8) == 1u && rd32(d + 12) == 1u && rd32(d + 16) == VIDEO_DECODE_KEY);
  CHECK(rd32(d + 20) == sizeof(au) && !memcmp(d + 24, au, sizeof(au)));
  uint64_t write = 0;
  memcpy(&write, g_region + GPU_STREAM_OFF_WRITE, 8);
  CHECK(write > 0);
}

static void test_slots(void) {
  Video_Stream v;
  Backend_Log log = {0};
  const Video_Backend backend = {&log, log_configure, log_decode};
  video_stream_init(&v, g_region, NULL, &backend);
  video_configure(&v, 1280, 720, "avc1.640033");
  const uint8_t au[4] = {0, 0, 1, 0x65};
  for (uint32_t i = 0; i < 3; i++) (void)video_decode(&v, i == 0, au, sizeof(au));
  CHECK(log.configures == 1u && log.decodes == 3u && log.last_sequence == 3u && !log.last_key && log.last_bytes == 4u);
  Video_Frame f;
  CHECK(!video_frame_for(&v, 1, &f)); /* nothing decoded yet */
  /* The decoder publishes sequences 2 then 1 (display order). */
  const int32_t a = video_slot_acquire(&v), b = video_slot_acquire(&v);
  CHECK(a >= 0 && b >= 0 && a != b);
  video_slot_pixels(&v, (uint32_t)a)[0] = 0xAA;
  video_slot_publish(&v, (uint32_t)a, 1, 2, v.generation, 1280, 720, 1280, 1280 * 720);
  video_slot_publish(&v, (uint32_t)b, 2, 1, v.generation, 1280, 720, 1280, 1280 * 720);
  CHECK(video_frame_for(&v, 2, &f) && f.slot == (uint32_t)a && f.luma[0] == 0xAA && f.chroma == f.luma + 1280 * 720);
  CHECK(video_frame_for(&v, 3, &f) && f.output == 2u); /* not decoded yet: the newest stands in */
  /* Shown in display order 1, 2: showing 2 frees 1; 2 stays (shown again works). */
  CHECK(video_frame_for(&v, 1, &f) && f.slot == (uint32_t)b);
  video_frame_used(&v, &f);
  CHECK(video_frame_for(&v, 2, &f) && f.slot == (uint32_t)a);
  video_frame_used(&v, &f);
  CHECK(video_frame_for(&v, 2, &f) && f.slot == (uint32_t)a);
  CHECK(video_slot_acquire(&v) == b); /* sequence 1's slot is free again */
  /* A frame the stream moved well past without showing it is freed too. */
  const int32_t c = video_slot_acquire(&v);
  video_slot_publish(&v, (uint32_t)b, 3, 3, v.generation, 16, 16, 16, 256);
  video_slot_publish(&v, (uint32_t)c, 4, 3 + VIDEO_SLOT_COUNT + 1u, v.generation, 16, 16, 16, 256);
  CHECK(video_frame_for(&v, 3 + VIDEO_SLOT_COUNT + 1u, &f) && f.slot == (uint32_t)c);
  video_frame_used(&v, &f);
  CHECK(!video_frame_for(&v, 3, &f) || f.sequence != 3u);
  /* A new stream drops the old one's frames. */
  video_configure(&v, 1280, 720, "avc1.640033");
  CHECK(!video_frame_for(&v, 1, &f));
}

/* The decoder fell behind and every slot holds a frame VIC has moved
 * past (SSBU's opening on three cores): VIC asks for a later sequence,
 * gets the newest as a stand-in, and showing it must free the others -
 * else no slot ever frees, the decoder publishes nothing new and the
 * movie stays on its first picture. */
static void test_stand_in_frees_left_behind(void) {
  Video_Stream v;
  Backend_Log log = {0};
  const Video_Backend backend = {&log, log_configure, log_decode};
  video_stream_init(&v, g_region, NULL, &backend);
  video_configure(&v, 1280, 720, "vp09.00.10.08");
  for (uint32_t i = 0; i < VIDEO_SLOT_COUNT; i++) {
    const int32_t slot = video_slot_acquire(&v);
    CHECK(slot >= 0);
    video_slot_publish(&v, (uint32_t)slot, i + 1u, i + 1u, v.generation, 16, 16, 16, 256);
  }
  CHECK(video_slot_acquire(&v) < 0); /* full */
  const uint32_t wanted = 2u * VIDEO_SLOT_COUNT + 2u;
  Video_Frame f;
  CHECK(video_frame_for(&v, wanted, &f) && f.sequence == VIDEO_SLOT_COUNT && f.wanted == wanted);
  video_frame_used(&v, &f);
  uint32_t freed = 0;
  for (int32_t slot = video_slot_acquire(&v); slot >= 0; slot = video_slot_acquire(&v)) freed++;
  CHECK(freed == VIDEO_SLOT_COUNT - 1u); /* all but the one shown */
}

/* Pictures of the last stream that were still being decoded at its end come
 * after the new one began, one in every slot: they show nowhere, and asking
 * for a picture gives their places back. */
static void test_late_pictures_of_the_last_stream(void) {
  Video_Stream v;
  Backend_Log log = {0};
  const Video_Backend backend = {&log, log_configure, log_decode};
  video_stream_init(&v, g_region, NULL, &backend);
  video_configure(&v, 1280, 720, "avc1.640033");
  const uint32_t last = v.generation;
  int32_t slots[VIDEO_SLOT_COUNT];
  for (uint32_t i = 0; i < VIDEO_SLOT_COUNT; i++) CHECK((slots[i] = video_slot_acquire(&v)) >= 0);
  video_configure(&v, 1280, 720, "avc1.640033");
  for (uint32_t i = 0; i < VIDEO_SLOT_COUNT; i++)
    video_slot_publish(&v, (uint32_t)slots[i], i + 1u, i + 1u, last, 16, 16, 16, 256);
  CHECK(video_slot_acquire(&v) < 0);
  Video_Frame f;
  CHECK(!video_frame_for(&v, 1, &f));
  const int32_t slot = video_slot_acquire(&v);
  CHECK(slot >= 0);
  video_slot_publish(&v, (uint32_t)slot, 1, 1, v.generation, 16, 16, 16, 256);
  CHECK(video_frame_for(&v, 1, &f) && f.slot == (uint32_t)slot);
}

/* No consumer (Node, no WebCodecs): the producer must never wait. A
 * ring filled to the brim drops further requests and counts them; once
 * the consumer frees room, a pending CONFIGURE goes out first. */
static void test_no_consumer_never_blocks(void) {
  static uint8_t au[256 * 1024];
  memset(au, 0x5A, sizeof(au));
  Video_Stream v;
  video_stream_init(&v, g_region, NULL, NULL); /* NULL wait: a blocked producer would spin forever */
  video_configure(&v, 1280, 720, "avc1.640033");
  for (uint32_t i = 0; i < 64; i++) (void)video_decode(&v, i == 0, au, sizeof(au)); /* 16 MiB into a 4 MiB ring */
  CHECK(v.dropped > 0 && v.decodes == 64u);
  for (uint32_t i = 0; i < 200000; i++) (void)video_decode(&v, false, au, 8); /* top it up to the brim */
  /* A new stream while full: its CONFIGURE is owed, not lost. */
  video_configure(&v, 1920, 1080, "avc1.640033");
  CHECK(v.configure_pending);
  /* The consumer drains everything; the next decode sends CONFIGURE then DECODE. */
  uint64_t write = 0;
  memcpy(&write, g_region + GPU_STREAM_OFF_WRITE, 8);
  memcpy(g_region + GPU_STREAM_OFF_READ, &write, 8);
  const uint64_t before = write;
  (void)video_decode(&v, true, au, 1024);
  CHECK(!v.configure_pending);
  memcpy(&write, g_region + GPU_STREAM_OFF_WRITE, 8);
  const uint8_t *ring = g_region + VIDEO_RING_OFFSET;
  uint64_t at = before % VIDEO_RING_BYTES;
  if (rd32(ring + at) == 0u) at = 0; /* a pad record to the end */
  CHECK(rd32(ring + at) == VIDEO_REC_CONFIGURE && rd32(ring + at + 8 + 4) == 1920u && rd32(ring + at + 8) == 2u);
  CHECK(write > before);
}

int main(void) {
  test_h264_params();
  test_vp8_header();
  test_h264_current_picture();
  test_stream_ring();
  test_slots();
  test_stand_in_frees_left_behind();
  test_late_pictures_of_the_last_stream();
  test_no_consumer_never_blocks();
  printf("[video_test] passed\n");
  return 0;
}

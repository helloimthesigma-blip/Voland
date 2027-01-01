/**
 * voland-cli - the headless native runner (§17): the test harness for
 * golden-image and differential runs, and the integration point for
 * launcher frontends. No GUI toolkit.
 *
 *   voland-cli run <file.nca|file.nro> [options]
 *       --backend interpreter|jit|noop CPU backend (default: interpreter)
 *       --budget N                   cycles per scheduler slice (default 100000)
 *       --jit-threshold N            jit: executions before a block is compiled
 *       --jit-dump DIR               jit: write every compiled module to DIR
 *       --jit-fallbacks              jit: print the commonest interpreted opcodes
 *       --jit-hot N                  jit: count region entries, print the hottest N
 *       --jit-threshold N            jit: interpreted executions before compiling (256)
 *       --max-slices N               stop after N slices (default 10000000)
 *       --test-card                  publish the core's test card before running
 *       --expect-output TEXT         exit 4 unless the guest printed TEXT
 *       --expect-frame-hash HEX      exit 5 unless the newest frame hashes to HEX
 *       --sdmc DIR                   seed the emulated SD card with DIR's contents
 *       --mods DIR                   apply mods (§19): each subfolder of DIR is a mod (romfs/, exefs/, cheats/, *.ips)
 *       --dump-frame FILE            write the newest frame as a binary PPM (P6)
 *                                    (VOLAND_DUMP_THREADS=1: every guest thread's state and
 *                                    backtrace at the end of the run)
 *       --frame-skip N               rasterise and show one of every N + 1 frames
 *       --no-poll-coalescing         plain scheduler: pollers re-poll on their own schedule
 *       --cpu-speed PERCENT          virtual CPU clock, % of the Switch's 1.02 GHz (100-800)
 *       --host-cores N               run guest threads on N host threads
 *                                    (docs/PARALLEL.md; 0 = serial, the default)
 *       --pin-ideal-cores            with host cores: each thread only on its ideal core's
 *                                    host core (docs/PARALLEL.md "Pinned cores")
 *       --pacing                     virtual time keeps up with wall time (the web default)
 *       --free-placement             with host cores: any host core runs any thread
 *                                    (affinity not enforced; docs/PARALLEL.md "Free placement")
 *       --dump-frames-every N        with --dump-frame: also write FILE.<slice>.ppm
 *       --gpu-stream FILE            run the WebGPU renderer's producer (GPU mode) and record
 *                                    its stream to FILE (u32 type, u32 bytes, payload per
 *                                    record) - replayed by platform/web/tools/replay-gpu-stream.mjs
 *                                    every N slices (watching a long run progress); with
 *                                    --dump-frames-every, logs the present each multiple
 *                                    ended on (replay --at). VOLAND_GPU_MIPMAPS=0: no mip
 *                                    chains (level 0, as the software reference)
 *       --snapshot-at N --snapshot-dir DIR
 *                                    (POSIX) at slice N, stop and serve jobs: each
 *                                    DIR/job file forks a copy-on-write child that
 *                                    continues from slice N with the job's lines
 *                                    (max_slices N, input S:HEX:L, frame PATH,
 *                                    every N, trace S:L, log PATH, snapshot N DIR -
 *                                    a nested snapshot server, gpu_stream FILE -
 *                                    GPU mode recorded from here, dump_shaders DIR,
 *                                    interpret - the JIT's threads interpreted from here,
 *                                    env NAME=VALUE - an environment variable for the job);
 *                                    the result is
 *                                    DIR/job.done.<pid>. DIR/quit ends the server.
 *                                    Iterating on a late scene without replaying.
 *       --font FILE                  the TTF/OTF pl:u serves as the system font (default: the
 *                                    web build's NotoSans, from the source tree)
 *       --savestate-check N:M        save state at slice N, run to M, restore it and run
 *                                    to M again: the frame hash and virtual time must match
 *       --svc-stats                  print per-SVC call counts at the end
 *       --dump-audio FILE            write what the guest played as a 48kHz stereo WAV
 *       --report FILE                at the end, what happened, a "key value" line each, then
 *                                    "problem COUNT TEXT" per distinct warning or error
 *                                    (tools/first-check.mjs reads it)
 *       --stop-after SECONDS         end the run after so much processor time (as a slice limit):
 *                                    on a busy machine wall time says little
 *       --no-host-video              no video decoder of the host's: films stay black
 *       --input SLICE:BUTTONS:SLICES player 1 holds BUTTONS (hex, HidNpadButton
 *                                    bits) from SLICE for SLICES slices (repeatable);
 *                                    bits 16-19 tilt the left stick (left, up, right, down)
 *       --play FILE                  play from a file that is read as it grows, one command a line,
 *                                    in the game's own time (press, stick, rstick, wait, shot, text,
 *                                    saves, skip, quit: platform/cli/play.h). While no line is left
 *                                    the game stands still; after PLAY_IDLE_LIMIT_MS of that the
 *                                    run ends with exit code 6
 *       --swkbd TEXT                 answer software-keyboard prompts with TEXT
 *                                    (default: accept the prompt's initial text;
 *                                    --swkbd-cancel cancels them instead)
 *     Prints guest output (svcOutputDebugString) as it happens, then a
 *     summary with the newest frame's FNV-1a-64 hash (golden-image check).
 *     Exit: 0 exited, 1 crashed, 2 deadlock, 3 slice limit, 4/5 failed
 *     expectations, 64 usage, 66 load failure.
 *
 *   voland-cli verify-dump <file>
 *       --restore-save FILE.vsave    load a save archive (as "saves DIR" and "Back up saves" write
 *                                    them; the file's name says which save it is) first
 *   voland-cli romfs <file.nca> [SUBSTRING [OUTDIR]]
 *     Lists the program's RomFS files whose path contains SUBSTRING (all
 *     without one), with sizes; with OUTDIR, copies them there (flat).
 *     Structural check of a dump without booting: NRO or decrypted NCA
 *     (encrypted input is reported with docs/DUMP.md, §1.6), its type,
 *     program id and sections, plus an FNV-1a-64 fingerprint of the file
 *     for bug reports. A fingerprint, not an authenticity check (§12).
 *
 * Deviations, stated: §17's offscreen render-to-texture via Dawn arrives
 * with GPU work to render (Phase 4); until then every frame is CPU-side
 * pixels in the framebuffer slots (§6), which is what --expect-frame-hash
 * hashes. `ptc-precompile`, `cache` and `save-export/import` arrive with
 * the features they operate on (Phases 5-6).
 */
#define _DEFAULT_SOURCE /* strdup, fseeko under musl (the Node build); macOS has them anyway */
#include "audio/audio_ring.h"
#include "common/input_region.h"
#include "common/layout.h"
#include "common/log.h"
#include "emulator.h"
#include "gpu/gpu_mirror.h"
#include "hle/kernel/parallel.h"
#include "play.h"
#include "sound_meter.h"
#ifdef __APPLE__
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#ifdef VOLAND_CLI_VIDEO
#include "video_vt.h"
#endif
#include "hle/kernel/handle_table.h"
#include "cpu/backends/interpreter/interpreter.h"
#include "cpu/backends/jit/jit.h"
#include "gpu/framebuffer.h"
#include "gpu/gpu_records.h"
#include "gpu/gpu_stream.h"
#include "gpu/wgsl.h"
#include "gpu/vs_capture.h"
#include "gpu/maxwell_shader.h"
#include "gpu/texture.h"
#include "hle/loader/nca_parse.h"
#include "hle/loader/nro.h"
#include "hle/loader/romfs.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>

#define EXIT_EXITED 0
#define EXIT_CRASHED 1
#define EXIT_DEADLOCK 2
#define EXIT_SLICE_LIMIT 3
#define EXIT_OUTPUT_MISMATCH 4
#define EXIT_FRAME_MISMATCH 5
#define EXIT_PLAY_ABANDONED 6
#define EXIT_USAGE 64
#define EXIT_LOAD_FAILED 66

#define DEFAULT_BUDGET 100000ull
#define CLI_FREE_BURST_MS 10u

static uint64_t cli_now_ns(void) {
  struct timespec ts; /* C11's clock: fine for measuring host durations */
  timespec_get(&ts, TIME_UTC);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
#define DEFAULT_MAX_SLICES 10000000ull
#define TEST_CARD_WIDTH 1280u
#define TEST_CARD_HEIGHT 720u
#define OUTPUT_CAPTURE_BYTES 65536u
#define FNV_OFFSET 0xCBF29CE484222325ull
#define FNV_PRIME 0x100000001B3ull
#define FINGERPRINT_CHUNK 65536u
#define SDMC_PATH_BYTES 0x301u
#define MAX_INPUT_EVENTS 256u
#define PLAY_DETAIL_BYTES 96u
#define WAV_HEADER_BYTES 44u
#define WAV_DRAIN_FRAMES 4096u

static Sound_Meter g_sound; /* what the guest has played */

/* How many frames the game hands over at a time: the block that plays on its
 * one audio output, or the audio renderer's when it uses none. Of several
 * outputs none is taken: their blocks need not begin together. */
static uint32_t sound_block(const Emulator *emu) {
  const Audout_Session *one = NULL;
  for (uint32_t i = 0; i < AUDOUT_SESSIONS; i++) {
    const Audout_Session *s = &emu->audout.sessions[i];
    if (!s->started) continue;
    if (one) return 0;
    one = s;
  }
  if (!one) return AUDREN_FRAME_SAMPLES;
  if (one->queue_count == 0) return g_sound.block; /* between two blocks */
  return (uint32_t)(one->queue[one->queue_head].size / (one->channels * sizeof(int16_t)));
}

/* Drains the audio ring into an open WAV file (16-bit stereo). */
static uint64_t drain_audio(FILE *wav) {
  static float frames[WAV_DRAIN_FRAMES * AUDIO_RING_CHANNELS];
  static int16_t pcm[WAV_DRAIN_FRAMES * AUDIO_RING_CHANNELS];
  uint64_t total = 0;
  uint32_t n;
  while ((n = audio_ring_drain(frames, WAV_DRAIN_FRAMES)) > 0) {
    for (uint32_t i = 0; i < n * AUDIO_RING_CHANNELS; i++) {
      const float v = frames[i] > 1.0f ? 1.0f : frames[i] < -1.0f ? -1.0f : frames[i];
      pcm[i] = (int16_t)(v * 32767.0f);
    }
    sound_meter_add(&g_sound, frames, n);
    if (wav) fwrite(pcm, sizeof(int16_t) * AUDIO_RING_CHANNELS, n, wav);
    total += n;
  }
  return total;
}

static void write_wav_header(FILE *wav, uint64_t frames) {
  const uint32_t data_bytes = (uint32_t)(frames * AUDIO_RING_CHANNELS * sizeof(int16_t));
  const uint32_t rate = AUDIO_RING_SAMPLE_RATE, byte_rate = rate * AUDIO_RING_CHANNELS * 2u;
  uint8_t h[WAV_HEADER_BYTES];
  memcpy(h, "RIFF", 4);
  const uint32_t riff = 36u + data_bytes;
  memcpy(h + 4, &riff, 4);
  memcpy(h + 8, "WAVEfmt ", 8);
  const uint32_t fmt_size = 16;
  const uint16_t pcm_format = 1, channels = (uint16_t)AUDIO_RING_CHANNELS, align = (uint16_t)(AUDIO_RING_CHANNELS * 2u),
                 bits = 16;
  memcpy(h + 16, &fmt_size, 4);
  memcpy(h + 20, &pcm_format, 2);
  memcpy(h + 22, &channels, 2);
  memcpy(h + 24, &rate, 4);
  memcpy(h + 28, &byte_rate, 4);
  memcpy(h + 32, &align, 2);
  memcpy(h + 34, &bits, 2);
  memcpy(h + 36, "data", 4);
  memcpy(h + 40, &data_bytes, 4);
  fseek(wav, 0, SEEK_SET);
  fwrite(h, 1, sizeof(h), wav);
}

typedef struct Input_Event {
  uint64_t start;
  uint32_t buttons;
  uint64_t length;
} Input_Event;

/* Player 1 as a connected standard gamepad holding whatever the active
 * events say at `slice`. */
#define CLI_STICK_L_LEFT (1u << 16)
#define CLI_STICK_L_UP (1u << 17)
#define CLI_STICK_L_RIGHT (1u << 18)
#define CLI_STICK_L_DOWN (1u << 19)
#define CLI_STICK_FULL INPUT_AXIS_MAX

static void apply_input(const Input_Event *events, uint32_t count, uint64_t slice) {
  Input_Controller_State state;
  memset(&state, 0, sizeof(state));
  state.flags = INPUT_FLAG_CONNECTED | ((uint32_t)INPUT_DEVICE_STANDARD_GAMEPAD << INPUT_FLAG_DEVICE_KIND_SHIFT);
  for (uint32_t i = 0; i < count; i++) {
    if (slice >= events[i].start && slice < events[i].start + events[i].length) state.buttons |= events[i].buttons;
  }
  /* HidNpadButton's left-stick pseudo-buttons (bits 16-19: left, up,
   * right, down) are not transported: they become full stick deflection. */
  if (state.buttons & CLI_STICK_L_LEFT) state.axes[0] = -CLI_STICK_FULL;
  if (state.buttons & CLI_STICK_L_RIGHT) state.axes[0] = CLI_STICK_FULL;
  if (state.buttons & CLI_STICK_L_UP) state.axes[1] = CLI_STICK_FULL;
  if (state.buttons & CLI_STICK_L_DOWN) state.axes[1] = -CLI_STICK_FULL;
  state.buttons &= ~(CLI_STICK_L_LEFT | CLI_STICK_L_UP | CLI_STICK_L_RIGHT | CLI_STICK_L_DOWN);
  void *region = (void *)(uintptr_t)layout_get()->input_region_base;
  input_region_write_begin(region, 0);
  input_region_write_payload(region, 0, &state);
  input_region_write_end(region, 0);
}
#define SDMC_MAX_FILE_BYTES ((uint64_t)64 * 1024 * 1024)

/* ------------------------------------------------------------------ */
/* Mods (§19): --mods DIR. Each subfolder of DIR is one mod, applied in */
/* name order (earlier names win); a DIR that itself holds romfs/,      */
/* exefs/... is a single mod. Files are opened on demand.              */
/* ------------------------------------------------------------------ */

#define CLI_MAX_MOD_FILES 65536u

static char *g_mod_paths[CLI_MAX_MOD_FILES];
static uint32_t g_mod_count;
static FILE *g_mod_file;
static uint32_t g_mod_open = UINT32_MAX;

static Error cli_mod_read(void *user, uint32_t id, uint64_t offset, void *out, uint64_t size) {
  (void)user;
  if (id >= g_mod_count) return ERR(RESULT_IO_ERROR, "mods: bad file id");
  if (g_mod_open != id) {
    if (g_mod_file) fclose(g_mod_file);
    g_mod_file = fopen(g_mod_paths[id], "rb");
    g_mod_open = g_mod_file ? id : UINT32_MAX;
    if (!g_mod_file) return ERR(RESULT_IO_ERROR, "mods: cannot open file");
  }
  if (fseeko(g_mod_file, (off_t)offset, SEEK_SET) != 0 || fread(out, 1, (size_t)size, g_mod_file) != size) {
    return ERR(RESULT_IO_ERROR, "mods: short read");
  }
  return OK;
}

static int name_cmp(const void *a, const void *b) {
  return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/* Adds every file under `dir` (relative path `rel`) for mod `mod`. */
static void add_mod_tree(Emulator *emu, const char *mod, const char *dir, const char *rel, uint32_t *added) {
  DIR *d = opendir(dir);
  if (!d) return;
  char *names[4096];
  uint32_t n = 0;
  struct dirent *e;
  while ((e = readdir(d)) != NULL && n < 4096) {
    if (e->d_name[0] == '.') continue;
    names[n++] = strdup(e->d_name);
  }
  closedir(d);
  qsort(names, n, sizeof(names[0]), name_cmp);
  for (uint32_t i = 0; i < n; i++) {
    char full[4096], sub[MODS_MAX_PATH_BYTES];
    snprintf(full, sizeof(full), "%s/%s", dir, names[i]);
    snprintf(sub, sizeof(sub), "%s%s%s", rel, *rel ? "/" : "", names[i]);
    struct stat st;
    if (stat(full, &st) == 0 && S_ISDIR(st.st_mode)) {
      add_mod_tree(emu, mod, full, sub, added);
    } else if (stat(full, &st) == 0 && g_mod_count < CLI_MAX_MOD_FILES) {
      char normalized[MODS_MAX_PATH_BYTES];
      if (mods_normalize_path(mod, sub, 0, normalized, sizeof(normalized)) &&
          error_is_ok(emulator_mods_add(emu, normalized, (uint64_t)st.st_size, g_mod_count))) {
        g_mod_paths[g_mod_count++] = strdup(full);
        (*added)++;
      }
    }
    free(names[i]);
  }
}

static bool is_mod_root(const char *dir) {
  static const char *const markers[] = {"romfs", "exefs", "cheats", "atmosphere", "exefs_patches"};
  for (size_t i = 0; i < sizeof(markers) / sizeof(markers[0]); i++) {
    char p[4096];
    struct stat st;
    snprintf(p, sizeof(p), "%s/%s", dir, markers[i]);
    if (stat(p, &st) == 0 && S_ISDIR(st.st_mode)) return true;
  }
  return false;
}

static void load_mods(Emulator *emu, const char *dir) {
  emulator_mods_bind(emu, cli_mod_read, NULL);
  uint32_t added = 0;
  if (is_mod_root(dir)) {
    const char *slash = strrchr(dir, '/');
    add_mod_tree(emu, slash ? slash + 1 : dir, dir, "", &added);
  } else {
    DIR *d = opendir(dir);
    char *names[1024];
    uint32_t n = 0;
    struct dirent *e;
    while (d && (e = readdir(d)) != NULL && n < 1024) {
      if (e->d_name[0] != '.') names[n++] = strdup(e->d_name);
    }
    if (d) closedir(d);
    qsort(names, n, sizeof(names[0]), name_cmp);
    for (uint32_t i = 0; i < n; i++) {
      char full[4096];
      snprintf(full, sizeof(full), "%s/%s", dir, names[i]);
      add_mod_tree(emu, names[i], full, "", &added);
      free(names[i]);
    }
  }
  fprintf(stderr, "voland-cli: %u mod file(s) from %s\n", added, dir);
}

/* ------------------------------------------------------------------ */
/* File-backed Byte_Source (byte_source.h contract).                   */
/* ------------------------------------------------------------------ */

static Error file_read(void *user, uint64_t offset, void *out, uint64_t size) {
  FILE *file = (FILE *)user;
  /* VOLAND_READ_DELAY_US=N (diagnostics): each read takes N us of host
   * time, as a browser read of an uncached chunk does - other guest cores
   * run on meanwhile. */
  static long delay_us = -1;
  if (delay_us < 0) delay_us = getenv("VOLAND_READ_DELAY_US") ? atol(getenv("VOLAND_READ_DELAY_US")) : 0;
  if (delay_us > 0) {
    const struct timespec pause = {delay_us / 1000000L, (delay_us % 1000000L) * 1000L};
    nanosleep(&pause, NULL);
  }
  if (fseek(file, (long)offset, SEEK_SET) != 0) return ERR(RESULT_IO_ERROR, "seek failed");
  if (fread(out, 1, (size_t)size, file) != (size_t)size) return ERR(RESULT_IO_ERROR, "short read");
  return OK;
}

static bool open_source(const char *path, FILE **file, Byte_Source *source) {
  *file = fopen(path, "rb");
  if (!*file) {
    fprintf(stderr, "voland-cli: cannot open %s\n", path);
    return false;
  }
  fseek(*file, 0, SEEK_END);
  const long size = ftell(*file);
  *source = (Byte_Source){*file, (uint64_t)(size < 0 ? 0 : size), file_read};
  return true;
}

static uint64_t fnv1a(uint64_t hash, const uint8_t *bytes, size_t length) {
  for (size_t i = 0; i < length; i++) hash = (hash ^ bytes[i]) * FNV_PRIME;
  return hash;
}

/* ------------------------------------------------------------------ */
/* run                                                                 */
/* ------------------------------------------------------------------ */

static char g_output[OUTPUT_CAPTURE_BYTES];
static size_t g_output_length;

static void on_guest_output(void *userdata, const char *text, size_t length) {
  (void)userdata;
  printf("%.*s\n", (int)length, text);
  fflush(stdout);
  if (g_output_length + length + 1u < sizeof(g_output)) {
    memcpy(g_output + g_output_length, text, length);
    g_output_length += length;
    g_output[g_output_length++] = '\n';
    g_output[g_output_length] = '\0';
  }
}

/* VOLAND_DUMP_SHADERS=DIR: every decoded program as DIR/<address>.txt -
 * index, mnemonic, form and the raw word (diagnostics). */
static void dump_program(void *user, const Sm_Program *program) {
  char path[1024];
  snprintf(path, sizeof(path), "%s/%llx-%08x.txt", (const char *)user, (unsigned long long)program->address, program->hash);
  FILE *f = fopen(path, "w");
  if (!f) return;
  fprintf(f, "stage %u words %u\n", program->header.stage, program->word_count);
  for (uint32_t i = 0; i < program->word_count; i++) {
    const Sm_Insn *in = &program->insns[i];
    if (in->op == SM_OP_SCHED) continue;
    fprintf(f, "%4u %-8s form %u pred %x target %d raw %016llx\n", i, sm_op_name((Sm_Op)in->op), in->form, in->pred,
            in->target, (unsigned long long)in->raw);
  }
  fclose(f);
}

#define WGSL_DUMP_BYTES (2u << 20)

/* VOLAND_DUMP_WGSL=DIR: every pixel and vertex program translated to WGSL
 * with the default descriptor, as DIR/<address>-<hash>.wgsl (or .fail
 * with the reason) - the WebGPU translator's corpus (diagnostics). */
static void dump_wgsl(void *user, const Sm_Program *program) {
  if (program->header.stage != SM_STAGE_PIXEL && program->header.stage != SM_STAGE_VERTEX) return;
  static Wgsl_Program_Desc desc;
  static char text[WGSL_DUMP_BYTES];
  wgsl_default_desc(program, &desc, WGSL_BASE_VARYINGS);
  const Wgsl_Result r = wgsl_translate(program, &desc, text, sizeof(text));
  char path[1024];
  snprintf(path, sizeof(path), "%s/%llx-%08x.%s", (const char *)user, (unsigned long long)program->address,
           program->hash, r.ok ? "wgsl" : "fail");
  FILE *f = fopen(path, "w");
  if (!f) return;
  if (r.ok) fwrite(r.text, 1, r.length, f);
  else fprintf(f, "%s\n", r.reason);
  fclose(f);
}

/* The shader dump directory: VOLAND_DUMP_SHADERS, --dump-shaders, or a
 * job's dump_shaders; the WGSL one: VOLAND_DUMP_WGSL or --dump-wgsl. */
static const char *g_dump_shaders_dir;
static const char *g_dump_wgsl_dir;

/* Both decode hooks (shader and WGSL dumps) can be on at once. */
static void program_decoded(void *user, const Sm_Program *program) {
  (void)user;
  if (!g_dump_shaders_dir) g_dump_shaders_dir = getenv("VOLAND_DUMP_SHADERS");
  if (g_dump_shaders_dir) dump_program((void *)(uintptr_t)g_dump_shaders_dir, program);
  if (!g_dump_wgsl_dir) g_dump_wgsl_dir = getenv("VOLAND_DUMP_WGSL");
  if (g_dump_wgsl_dir) dump_wgsl((void *)(uintptr_t)g_dump_wgsl_dir, program);
}

/* VOLAND_DUMP_TEXTURES=DIR: every decoded RGBA8 texture as DIR/<address>-WxH.ppm
 * and its alpha as DIR/<address>-WxH-a.pgm (diagnostics). */
static void dump_texture(void *user, const Tex_Image *image, uint64_t address) {
  const char *dir = (const char *)user;
  if (!image->rgba8 && image->format != 0x08u) return;
  char path[1024];
  snprintf(path, sizeof(path), "%s/%llx-%ux%u.ppm", dir, (unsigned long long)address, image->width, image->height);
  FILE *rgb = fopen(path, "wb");
  snprintf(path, sizeof(path), "%s/%llx-%ux%u-a.pgm", dir, (unsigned long long)address, image->width, image->height);
  FILE *alpha = fopen(path, "wb");
  if (rgb && alpha) {
    fprintf(rgb, "P6\n%u %u\n255\n", image->width, image->height);
    fprintf(alpha, "P5\n%u %u\n255\n", image->width, image->height);
    for (uint32_t y = 0; y < image->height; y++) {
      for (uint32_t x = 0; x < image->width; x++) {
        const uint8_t *p = image->texels + (uint64_t)y * image->row_bytes + (uint64_t)x * 4u;
        fwrite(p, 1, 3, rgb);
        fwrite(p + 3, 1, 1, alpha);
      }
    }
  }
  if (rgb) fclose(rgb);
  if (alpha) fclose(alpha);
}

/* VOLAND_DUMP_SURFACES=DIR:F1,F2,...: at the end of frames F1, F2, ...
 * (1-based, raster3d_end_frame), every RGBA8 render surface the software
 * renderer holds as DIR/f<F>-<address>-<w>x<h>.pam (RGBA). With
 * replay-gpu-stream.mjs --dump-targets, finds the first render target
 * where the WebGPU renderer departs from the reference. */
typedef struct Surface_Dump {
  char dir[512];
  uint64_t frames[16];
  uint32_t count;
  uint64_t frame;
} Surface_Dump;

static void dump_surfaces(void *user, const Raster3d *r) {
  Surface_Dump *d = (Surface_Dump *)user;
  d->frame++;
  bool wanted = false;
  for (uint32_t i = 0; i < d->count; i++) wanted |= d->frames[i] == d->frame;
  if (!wanted) return;
  for (uint32_t i = 0; i < RASTER_SURFACES; i++) {
    const Raster3d_Surface *s = &r->surfaces[i];
    if (!s->in_use || s->depth || s->bytes_per_pixel != 4u) continue; /* drawn-over surfaces were never loaded */
    char path[1024];
    snprintf(path, sizeof(path), "%s/f%llu-%llx-%ux%u-fmt%02x.pam", d->dir, (unsigned long long)d->frame,
             (unsigned long long)s->address, s->width, s->height, s->format);
    FILE *f = fopen(path, "wb");
    if (!f) continue;
    fprintf(f, "P7\nWIDTH %u\nHEIGHT %u\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", s->width, s->height);
    fwrite(s->pixels, 1, (size_t)s->width * s->height * 4u, f);
    fclose(f);
  }
}

/* The newest frame as a P6 PPM (RGB; alpha dropped). */
static bool dump_frame(const char *path) {
  const uint32_t published = framebuffer_published();
  if (published == 0) return false;
  const uint8_t *region = (const uint8_t *)(uintptr_t)layout_get()->framebuffer_slot_base;
  const uint32_t slot = (published - 1u) % FRAMEBUFFER_SLOT_COUNT;
  const uint8_t *meta = region + FRAMEBUFFER_OFFSET_METADATA + slot * FRAMEBUFFER_METADATA_BYTES;
  uint32_t width = 0, height = 0, stride = 0;
  memcpy(&width, meta, 4);
  memcpy(&height, meta + 4, 4);
  memcpy(&stride, meta + 8, 4);
  const uint8_t *pixels = region + LAYOUT_FRAMEBUFFER_HEADER_BYTES + (uint64_t)slot * LAYOUT_FRAMEBUFFER_SLOT_BYTES;
  FILE *out = fopen(path, "wb");
  if (!out) return false;
  fprintf(out, "P6\n%u %u\n255\n", width, height);
  for (uint32_t y = 0; y < height; y++) {
    for (uint32_t x = 0; x < width; x++) fwrite(pixels + (uint64_t)y * stride + x * 4u, 1, 3, out);
  }
  const bool written = !ferror(out);
  return fclose(out) == 0 && written;
}

/* FNV-1a-64 over the newest published frame's visible pixels, or 0. */
static uint64_t newest_frame_hash(uint32_t *width, uint32_t *height) {
  const uint32_t published = framebuffer_published();
  *width = *height = 0;
  if (published == 0) return 0;
  const uint8_t *region = (const uint8_t *)(uintptr_t)layout_get()->framebuffer_slot_base;
  const uint32_t slot = (published - 1u) % FRAMEBUFFER_SLOT_COUNT;
  const uint8_t *meta = region + FRAMEBUFFER_OFFSET_METADATA + slot * FRAMEBUFFER_METADATA_BYTES;
  uint32_t stride = 0;
  memcpy(width, meta, 4);
  memcpy(height, meta + 4, 4);
  memcpy(&stride, meta + 8, 4);
  const uint8_t *pixels = region + LAYOUT_FRAMEBUFFER_HEADER_BYTES + (uint64_t)slot * LAYOUT_FRAMEBUFFER_SLOT_BYTES;
  uint64_t hash = FNV_OFFSET;
  for (uint32_t y = 0; y < *height; y++) hash = fnv1a(hash, pixels + (uint64_t)y * stride, (size_t)*width * 4u);
  return hash;
}

/* Copies host directory `host` into the SD card at `guest` (recursive).
 * Returns the number of files imported, or -1 on failure. */
static int import_sdmc(Emulator *emu, const char *host, const char *guest) {
  DIR *dir = opendir(host);
  if (!dir) return -1;
  int imported = 0;
  const struct dirent *entry;
  while ((entry = readdir(dir)) != NULL && imported >= 0) {
    if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
    char host_path[4096], guest_path[SDMC_PATH_BYTES];
    snprintf(host_path, sizeof(host_path), "%s/%s", host, entry->d_name);
    if (snprintf(guest_path, sizeof(guest_path), "%s/%s", guest, entry->d_name) >= (int)sizeof(guest_path)) continue;
    struct stat st;
    if (stat(host_path, &st) != 0) continue;
    if (S_ISDIR(st.st_mode)) {
      if (!error_is_ok(emulator_sd_card_create_directory(emu, guest_path))) imported = -1;
      else {
        const int nested = import_sdmc(emu, host_path, guest_path);
        imported = nested < 0 ? -1 : imported + nested;
      }
      continue;
    }
    if (!S_ISREG(st.st_mode) || (uint64_t)st.st_size > SDMC_MAX_FILE_BYTES) continue;
    FILE *file = fopen(host_path, "rb");
    if (!file) continue;
    void *data = malloc((size_t)st.st_size + 1u);
    const bool ok = data && fread(data, 1, (size_t)st.st_size, file) == (size_t)st.st_size &&
                    error_is_ok(emulator_sd_card_write_file(emu, guest_path, data, (uint64_t)st.st_size));
    free(data);
    fclose(file);
    if (!ok) imported = -1;
    else imported++;
  }
  closedir(dir);
  return imported;
}

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>

/* A snapshot job's settings (see --snapshot-at). */
typedef struct Snapshot_Job {
  uint64_t max_slices, dump_every, trace_start, trace_length, snapshot_at;
  char frame_path[512];
  char snapshot_dir[512];
  char gpu_stream_path[512]; /* "gpu_stream FILE": record GPU mode from the job's start */
  char dump_shaders[512];    /* "dump_shaders DIR": VOLAND_DUMP_SHADERS from the job's start */
  Input_Event inputs[MAX_INPUT_EVENTS];
  uint32_t input_count;
  int32_t host_cores; /* "cores N": --host-cores for this job; -1 = unchanged */
  int32_t poll_coalescing; /* "polls 0|1": poll coalescing for this job; -1 = unchanged */
} Snapshot_Job;

static bool read_job(const char *path, Snapshot_Job *job) {
  FILE *f = fopen(path, "r");
  if (!f) return false;
  char line[600], log_path[512] = "";
  while (fgets(line, sizeof(line), f)) {
    unsigned long long a = 0, b = 0;
    unsigned buttons = 0;
    if (sscanf(line, "max_slices %llu", &a) == 1) job->max_slices = a;
    else if (sscanf(line, "cores %llu", &a) == 1) job->host_cores = (int32_t)a;
    else if (sscanf(line, "polls %llu", &a) == 1) job->poll_coalescing = (int32_t)a;
    else if (sscanf(line, "every %llu", &a) == 1) job->dump_every = a;
    else if (strncmp(line, "interpret", 9) == 0) jit_set_interpret_only(true); /* the interpreter from here */
    else if (sscanf(line, "trace %llu:%llu", &a, &b) == 2) {
      job->trace_start = a;
      job->trace_length = b;
    } else if (sscanf(line, "input %llu:%x:%llu", &a, &buttons, &b) == 3 && job->input_count < MAX_INPUT_EVENTS) {
      job->inputs[job->input_count++] = (Input_Event){a, buttons, b};
    } else if (sscanf(line, "snapshot %llu %511s", &a, job->snapshot_dir) == 2) {
      job->snapshot_at = a;
    } else if (sscanf(line, "gpu_stream %511s", job->gpu_stream_path) == 1) {
    } else if (sscanf(line, "dump_shaders %511s", job->dump_shaders) == 1) {
    } else if (sscanf(line, "frame %511s", job->frame_path) == 1) {
    } else if (sscanf(line, "log %511s", log_path) == 1) {
    } else if (strncmp(line, "env ", 4) == 0) { /* "env NAME=VALUE": set in the job's process */
      char *eq = strchr(line + 4, '=');
      if (eq) {
        line[strcspn(line, "\r\n")] = '\0';
        *eq = '\0';
        setenv(line + 4, eq + 1, 1);
      }
    }
  }
  fclose(f);
  if (log_path[0] && !freopen(log_path, "w", stderr)) return false;
  setvbuf(stderr, NULL, _IOLBF, 0); /* a crashing job still leaves its log */
  return true;
}

/* Parent: serves jobs until DIR/quit, then exits. Child: returns the job. */
static void snapshot_serve(const char *dir, Snapshot_Job *job) {
  char job_path[1024], running[1024], done[1024], quit[1024];
  snprintf(job_path, sizeof(job_path), "%s/job", dir);
  snprintf(running, sizeof(running), "%s/job.running", dir);
  snprintf(quit, sizeof(quit), "%s/quit", dir);
  fprintf(stderr, "voland-cli: snapshot ready; waiting for %s\n", job_path);
  fflush(stderr);
  for (;;) {
    if (access(quit, F_OK) == 0) exit(0);
    if (rename(job_path, running) != 0) {
      sleep(1);
      continue;
    }
    const pid_t pid = fork();
    if (pid == 0) {
      if (!read_job(running, job)) _exit(EXIT_USAGE);
      return;
    }
    int status = 0;
    if (pid > 0) waitpid(pid, &status, 0);
    snprintf(done, sizeof(done), "%s/job.done.%d", dir, (int)pid);
    rename(running, done);
  }
}
#endif

static void setup_call_trace(Emulator *emu);

/* --savestate-check N:M: a save state taken at slice N, in memory (the
 * web build stores the same ranges in OPFS, workers/savestate-store.ts). */
typedef struct Cli_Savestate {
  Savestate_Plan plan;
  uint8_t *bytes[SAVESTATE_MAX_RANGES];
} Cli_Savestate;

static bool cli_savestate_save(Emulator *emu, Cli_Savestate *out) {
  if (!error_is_ok(emulator_savestate_begin_save(emu, &out->plan))) return false;
  uint64_t total = 0;
  for (uint32_t r = 0; r < out->plan.range_count; r++) {
    const Savestate_Range *range = &out->plan.ranges[r];
    out->bytes[r] = malloc(range->bytes ? range->bytes : 1u);
    if (!out->bytes[r]) return false;
    memcpy(out->bytes[r], (const void *)(uintptr_t)range->address, range->bytes);
    total += range->bytes;
  }
  emulator_savestate_end_save(emu);
  fprintf(stderr, "voland-cli: save state: %u ranges, %.1f MiB\n", out->plan.range_count, (double)total / (1024.0 * 1024.0));
  return true;
}

/* Same build and session layout: every range where it was, room enough. */
static bool cli_savestate_fits(const Savestate_Plan *saved, const Savestate_Plan *now) {
  if (saved->version != now->version || saved->range_count != now->range_count ||
      saved->emulator_bytes != now->emulator_bytes || saved->program_id != now->program_id)
    return false;
  for (uint32_t r = 0; r < saved->range_count; r++) {
    const Savestate_Range *a = &saved->ranges[r], *b = &now->ranges[r];
    if (a->kind != b->kind || a->address != b->address || a->capacity != b->capacity || a->bytes > b->capacity) return false;
  }
  return true;
}

static bool cli_savestate_restore(Emulator *emu, const Cli_Savestate *in) {
  Savestate_Plan now;
  if (!error_is_ok(emulator_savestate_begin_restore(emu, &now))) return false;
  if (!cli_savestate_fits(&in->plan, &now)) {
    (void)emulator_savestate_finish_restore(emu, false);
    return false;
  }
  for (uint32_t r = 0; r < in->plan.range_count; r++) {
    const Savestate_Range *saved = &in->plan.ranges[r];
    uint8_t *at = (uint8_t *)(uintptr_t)saved->address;
    memcpy(at, in->bytes[r], saved->bytes);
    /* What the later timeline used beyond the state's extent goes back to zero. */
    const uint64_t later = now.ranges[r].bytes;
    if (later > saved->bytes) memset(at + saved->bytes, 0, later - saved->bytes);
  }
  return error_is_ok(emulator_savestate_finish_restore(emu, true));
}

/* VOLAND_WATCH_TIME=SLICE (diagnostics, interpreter): from that slice on,
 * the guest's reads of the time service's shared memory; the last
 * WATCH_RING are printed at exit (pc, offset in the page, bytes). */
#define WATCH_RING 256u
typedef struct Watch_Read {
  uint64_t pc, address;
  uint32_t size;
  uint8_t data[16];
} Watch_Read;
static Watch_Read g_watch[WATCH_RING];
static uint64_t g_watch_count, g_watch_base_gva;
static void watch_read(uint64_t pc, uint64_t lr, uint64_t address, uint32_t size, const void *data, bool write) {
  (void)lr;
  (void)write;
  Watch_Read *w = &g_watch[g_watch_count++ % WATCH_RING];
  w->pc = pc;
  w->address = address;
  w->size = size < 16u ? size : 16u;
  memcpy(w->data, data, w->size);
  if (!g_watch_base_gva) g_watch_base_gva = address & ~0xfffull;
}

/* VOLAND_WATCH_GPU=GPUVA:BYTES (diagnostics, interpreter): once the GPU
 * address is mapped, every guest store into those bytes (host-contiguous
 * from the translation) is printed - the first WATCH_GPU_LOGGED in full,
 * then a count - to find who writes a texture. */
#define WATCH_GPU_LOGGED 64u
static uint64_t g_watch_gpu_stores;
static void watch_gpu_store(uint64_t pc, uint64_t lr, uint64_t address, uint32_t size, const void *data, bool write) {
  (void)data;
  static uint64_t last_page = UINT64_MAX;
  if (!write) return;
  /* The first WATCH_GPU_LOGGED stores, then the first store into each new
   * 4 KiB page (how far a fill reaches). */
  const bool new_page = (address >> 12) != last_page;
  last_page = address >> 12;
  if (g_watch_gpu_stores++ < WATCH_GPU_LOGGED || new_page)
    fprintf(stderr, "voland-cli: watched store pc %llx lr %llx address %llx size %u (store %llu)\n", (unsigned long long)pc,
            (unsigned long long)lr, (unsigned long long)address, size, (unsigned long long)g_watch_gpu_stores);
}

/* VOLAND_WATCH_GUEST=GVA:BYTES (diagnostics, interpreter): once the guest
 * address is mapped, guest loads and stores in those bytes (host-contiguous
 * from the translation) are printed - the first WATCH_GPU_LOGGED of each,
 * then counted - to find who reads what an engine (VIC, NVDEC) wrote. */
static uint64_t g_watch_guest_loads, g_watch_guest_stores;
static const Emulator *g_watch_emu; /* for the time and thread in each line */
static void watch_guest_access(uint64_t pc, uint64_t lr, uint64_t address, uint32_t size, const void *data, bool write) {
  /* VOLAND_WATCH_GUEST_SKIP=HANDLE: not that thread's accesses (who else touches it?). */
  static int skip_parsed;
  static uint32_t skip;
  if (!skip_parsed) {
    skip_parsed = 1;
    skip = getenv("VOLAND_WATCH_GUEST_SKIP") ? (uint32_t)strtoul(getenv("VOLAND_WATCH_GUEST_SKIP"), NULL, 0) : 0u;
  }
  const Sched_Thread *self = g_watch_emu ? scheduler_current((Scheduler *)&g_watch_emu->scheduler) : NULL;
  if (skip && self && self->handle == skip) return;
  /* VOLAND_WATCH_GUEST_LOGGED=N: how many loads and stores each to print. */
  static uint64_t logged_max;
  if (!logged_max)
    logged_max = getenv("VOLAND_WATCH_GUEST_LOGGED") ? strtoull(getenv("VOLAND_WATCH_GUEST_LOGGED"), NULL, 0) : WATCH_GPU_LOGGED;
  uint64_t *count = write ? &g_watch_guest_stores : &g_watch_guest_loads;
  if ((*count)++ >= logged_max) return;
  uint64_t first = 0;
  memcpy(&first, data, size < sizeof(first) ? size : sizeof(first));
  fprintf(stderr, "voland-cli: watched %s pc %llx lr %llx address %llx size %u: %016llx (h%x, tick %llu)\n",
          write ? "store" : "load", (unsigned long long)pc, (unsigned long long)lr, (unsigned long long)address, size,
          (unsigned long long)first, self ? self->handle : 0u,
          (unsigned long long)(g_watch_emu ? g_watch_emu->scheduler.ticks : 0));
}

/* VOLAND_EXCEPTION_SCAN=1 (diagnostics): after a run, look on each thread's
 * stack for IL2CPP managed objects whose class name ends in "Exception" and
 * print their string fields (message, stack trace) - what a Unity title
 * threw when it aborts with svcBreak(CppException). Heuristic: an object
 * starts with its Il2CppClass*, whose name/namespace pointers sit at
 * +0x10/+0x18; a System.String holds a u32 length at +0x10, UTF-16 at +0x14. */
#define IL2CPP_CLASS_NAME 0x10u
#define IL2CPP_CLASS_NAMESPACE 0x18u
#define IL2CPP_STRING_LENGTH 0x10u
#define IL2CPP_STRING_CHARS 0x14u
#define IL2CPP_SCAN_STACK_BYTES 0x20000u
#define IL2CPP_SCAN_FIELDS 24u
#define IL2CPP_TEXT_MAX 600u

static bool guest_cstring(Emulator *emu, uint64_t at, char *out, size_t cap) {
  for (size_t i = 0; i + 1 < cap; i++) {
    uint8_t ch = 0;
    if (!error_is_ok(vmm_read_block(emu->vmm, at + i, &ch, 1))) return false;
    out[i] = (char)ch;
    if (!ch) return i > 0;
    if (ch < 0x20 || ch > 0x7e) return false;
  }
  return false;
}

static bool il2cpp_class_name(Emulator *emu, uint64_t object, char *name, size_t cap, char *ns, size_t ns_cap) {
  uint64_t klass = 0, name_ptr = 0, ns_ptr = 0;
  if (!object || (object & 7u) || !error_is_ok(vmm_read64(emu->vmm, object, &klass)) || !klass || (klass & 7u)) return false;
  if (!error_is_ok(vmm_read64(emu->vmm, klass + IL2CPP_CLASS_NAME, &name_ptr)) ||
      !error_is_ok(vmm_read64(emu->vmm, klass + IL2CPP_CLASS_NAMESPACE, &ns_ptr)))
    return false;
  ns[0] = '\0';
  if (ns_ptr) (void)guest_cstring(emu, ns_ptr, ns, ns_cap);
  return guest_cstring(emu, name_ptr, name, cap);
}

static void il2cpp_print_exception(Emulator *emu, uint64_t object, const char *how);

/* A C++ exception in flight (libc++abi): its _Unwind_Exception starts
 * with the exception class "CLNGC++\0"; the __cxa_exception header before
 * it holds the std::type_info*, whose name is the mangled type. IL2CPP
 * throws managed exceptions wrapped in a C++ object whose first field is
 * the Il2CppException*. */
#define CXX_EXCEPTION_CLASS 0x434C4E47432B2B00ull
#define CXA_UNWIND_HEADER_OFFSETS 2u
static const uint64_t k_cxa_unwind_offsets[CXA_UNWIND_HEADER_OFFSETS] = {0x60u, 0x58u};
#define CXA_TYPE_OFFSET 0x08u
#define CXA_HEADER_BYTES 0x80u

static void cxx_exception_scan(Emulator *emu, const Sched_Thread *th) {
  const CPU_Register_File *rf = emu->cpu_backend->get_register_file(th->thread.cpu_state);
  uint64_t seen[8];
  uint32_t seen_count = 0;
  for (uint64_t at = rf->sp & ~7ull; at < rf->sp + IL2CPP_SCAN_STACK_BYTES; at += 8u) {
    uint64_t candidate = 0, tag = 0;
    if (!error_is_ok(vmm_read64(emu->vmm, at, &candidate))) break;
    if (!candidate || (candidate & 7u) || !error_is_ok(vmm_read64(emu->vmm, candidate, &tag)) || tag != CXX_EXCEPTION_CLASS)
      continue;
    bool dup = false;
    for (uint32_t i = 0; i < seen_count; i++) dup = dup || seen[i] == candidate;
    if (dup || seen_count == 8u) continue;
    seen[seen_count++] = candidate;
    for (uint32_t k = 0; k < CXA_UNWIND_HEADER_OFFSETS; k++) {
      const uint64_t header = candidate - k_cxa_unwind_offsets[k];
      uint64_t type = 0, name_ptr = 0;
      char name[160];
      if (!error_is_ok(vmm_read64(emu->vmm, header + CXA_TYPE_OFFSET, &type)) || !type ||
          !error_is_ok(vmm_read64(emu->vmm, type + 8u, &name_ptr)) || !guest_cstring(emu, name_ptr, name, sizeof(name)))
        continue;
      const uint64_t thrown = header + CXA_HEADER_BYTES;
      fprintf(stderr, "    C++ exception in flight: type %s, object 0x%llx (stack +0x%llx)\n", name,
              (unsigned long long)thrown, (unsigned long long)(at - rf->sp));
      uint64_t first = 0;
      if (error_is_ok(vmm_read64(emu->vmm, thrown, &first))) il2cpp_print_exception(emu, first, "      wraps");
      break;
    }
  }
}

/* Pointers on the stack to printable C strings (an abort message's
 * arguments, e.g. libc++abi's "terminating with uncaught exception of
 * type %s: %s"). */
#define STACK_STRINGS_MAX 48u
#define STACK_STRING_MIN 6u
static void stack_strings_scan(Emulator *emu, const Sched_Thread *th) {
  const CPU_Register_File *rf = emu->cpu_backend->get_register_file(th->thread.cpu_state);
  uint32_t printed = 0;
  for (uint64_t at = rf->sp & ~7ull; at < rf->sp + IL2CPP_SCAN_STACK_BYTES && printed < STACK_STRINGS_MAX; at += 8u) {
    uint64_t candidate = 0;
    char text[IL2CPP_TEXT_MAX];
    if (!error_is_ok(vmm_read64(emu->vmm, at, &candidate))) break;
    if (!candidate || !guest_cstring(emu, candidate, text, sizeof(text)) || strlen(text) < STACK_STRING_MIN) continue;
    fprintf(stderr, "    string at stack +0x%llx -> 0x%llx: \"%s\"\n", (unsigned long long)(at - rf->sp),
            (unsigned long long)candidate, text);
    printed++;
  }
}

static void il2cpp_exception_scan(Emulator *emu, const Sched_Thread *th) {
  if (th->thread_id == 1u || th->state == THREAD_STATE_RUNNABLE) stack_strings_scan(emu, th);
  cxx_exception_scan(emu, th);
  const CPU_Register_File *rf = emu->cpu_backend->get_register_file(th->thread.cpu_state);
  uint64_t seen[32];
  uint32_t seen_count = 0;
  for (uint64_t at = rf->sp & ~7ull; at < rf->sp + IL2CPP_SCAN_STACK_BYTES; at += 8u) {
    uint64_t object = 0;
    if (!error_is_ok(vmm_read64(emu->vmm, at, &object))) break;
    char name[128], ns[128];
    if (!il2cpp_class_name(emu, object, name, sizeof(name), ns, sizeof(ns))) continue;
    const size_t len = strlen(name);
    if (len < 9u || strcmp(name + len - 9u, "Exception") != 0) continue;
    bool dup = false;
    for (uint32_t i = 0; i < seen_count; i++) dup = dup || seen[i] == object;
    if (dup || seen_count == 32u) continue;
    seen[seen_count++] = object;
    fprintf(stderr, "    exception at stack +0x%llx:\n", (unsigned long long)(at - rf->sp));
    il2cpp_print_exception(emu, object, "     ");
  }
}

static void il2cpp_print_exception(Emulator *emu, uint64_t object, const char *how) {
  char name[128], ns[128];
  if (!il2cpp_class_name(emu, object, name, sizeof(name), ns, sizeof(ns))) return;
  fprintf(stderr, "%s managed %s.%s at 0x%llx\n", how, ns, name, (unsigned long long)object);
  {
    for (uint32_t f = 0; f < IL2CPP_SCAN_FIELDS; f++) {
      const uint64_t field_at = object + 0x10u + 8u * f;
      uint64_t value = 0;
      char fname[64], fns[64];
      if (!error_is_ok(vmm_read64(emu->vmm, field_at, &value)) || !value) continue;
      if (!il2cpp_class_name(emu, value, fname, sizeof(fname), fns, sizeof(fns))) {
        fprintf(stderr, "      +0x%x: 0x%llx\n", 0x10u + 8u * f, (unsigned long long)value);
        continue;
      }
      if (strcmp(fname, "String") != 0) {
        fprintf(stderr, "      +0x%x: %s.%s\n", 0x10u + 8u * f, fns, fname);
        continue;
      }
      uint32_t chars = 0;
      if (!error_is_ok(vmm_read32(emu->vmm, value + IL2CPP_STRING_LENGTH, &chars))) continue;
      char text[IL2CPP_TEXT_MAX + 1];
      uint32_t n = 0;
      for (uint32_t c = 0; c < chars && n < IL2CPP_TEXT_MAX; c++) {
        uint16_t unit = 0;
        if (!error_is_ok(vmm_read_block(emu->vmm, value + IL2CPP_STRING_CHARS + 2u * c, &unit, 2))) break;
        text[n++] = unit == '\n' ? '|' : (unit >= 0x20 && unit < 0x7f ? (char)unit : '?');
      }
      text[n] = '\0';
      fprintf(stderr, "      +0x%x: \"%s\"\n", 0x10u + 8u * f, text);
    }
  }
}

/* VOLAND_PC_PROFILE=1: after every slice, the thread that ran is charged
 * the slice's cycles at the 256-byte block of guest code it stopped in;
 * the hottest blocks print at exit (module + offset) - where guest time
 * goes, for titles without symbols (diagnostics). */
#define PC_PROFILE_SLOTS 65536u
#define PC_PROFILE_BLOCK_BITS 8u
typedef struct Pc_Bucket {
  uint64_t block;
  uint64_t cycles;
  uint64_t hits;
} Pc_Bucket;
static Pc_Bucket g_pc_profile[PC_PROFILE_SLOTS];
static uint64_t g_thread_cycles[SCHEDULER_MAX_THREADS];

static void pc_profile_sample(Emulator *emu) {
  const Sched_Thread *ran = NULL;
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    const Sched_Thread *th = &emu->scheduler.threads[i];
    if (th->state == THREAD_STATE_FREE || !th->thread.cpu_state) continue;
    if (!ran || th->last_run > ran->last_run) ran = th;
  }
  if (!ran) return;
  const uint64_t pc = emu->cpu_backend->get_pc(ran->thread.cpu_state);
  const uint64_t cycles = emu->cpu_backend->get_cycles_consumed(ran->thread.cpu_state);
  g_thread_cycles[ran - emu->scheduler.threads] += cycles;
  const uint64_t block = pc >> PC_PROFILE_BLOCK_BITS;
  for (uint32_t probe = 0; probe < PC_PROFILE_SLOTS; probe++) {
    Pc_Bucket *b = &g_pc_profile[(block * 0x9E3779B1u + probe) % PC_PROFILE_SLOTS];
    if (b->hits && b->block != block) continue;
    b->block = block;
    b->cycles += cycles;
    b->hits++;
    return;
  }
}

static void pc_profile_print(Emulator *emu) {
  uint64_t total = 0;
  for (uint32_t i = 0; i < PC_PROFILE_SLOTS; i++) total += g_pc_profile[i].cycles;
  fprintf(stderr, "voland-cli: guest PC profile (%llu cycles):\n", (unsigned long long)total);
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS && total; i++) {
    if (g_thread_cycles[i] * 100u < total) continue;
    fprintf(stderr, "  thread slot %u (id %llu): %.1f%%\n", i, (unsigned long long)emu->scheduler.threads[i].thread_id,
            100.0 * (double)g_thread_cycles[i] / (double)total);
  }
  for (uint32_t rank = 0; rank < 40u && total; rank++) {
    Pc_Bucket *best = NULL;
    for (uint32_t i = 0; i < PC_PROFILE_SLOTS; i++)
      if (g_pc_profile[i].cycles && (!best || g_pc_profile[i].cycles > best->cycles)) best = &g_pc_profile[i];
    if (!best) break;
    const uint64_t pc = best->block << PC_PROFILE_BLOCK_BITS;
    const char *module = "?";
    uint64_t offset = pc;
    for (uint32_t m = 0; m < emu->process.module_count; m++) {
      const Process_Module *mod = &emu->process.modules[m];
      if (pc >= mod->base_gva && pc < mod->base_gva + mod->image_size) {
        module = mod->name;
        offset = pc - mod->base_gva;
      }
    }
    fprintf(stderr, "  %5.2f%%  %s+0x%llx  (%llu slices)\n", 100.0 * (double)best->cycles / (double)total, module,
            (unsigned long long)offset, (unsigned long long)best->hits);
    best->cycles = 0;
  }
}

/* VOLAND_DUMP_MODULES=DIR: at exit, each module's .text as DIR/<name>.text
 * and its whole image as DIR/<name>.image, plus DIR/modules.txt (name, base, text start, size) - for disassembling
 * the PC profile's hot blocks offline. */
#define MODULE_DUMP_CHUNK ((uint64_t)1 << 20)
static void dump_modules(Emulator *emu, const char *dir) {
  static uint8_t chunk[MODULE_DUMP_CHUNK];
  char path[1024];
  snprintf(path, sizeof(path), "%s/modules.txt", dir);
  FILE *index = fopen(path, "w");
  if (!index) return;
  for (uint32_t m = 0; m < emu->process.module_count; m++) {
    const Process_Module *mod = &emu->process.modules[m];
    fprintf(index, "%s 0x%llx 0x%llx 0x%llx\n", mod->name, (unsigned long long)mod->base_gva,
            (unsigned long long)mod->text.base, (unsigned long long)mod->text.size);
    snprintf(path, sizeof(path), "%s/%s.text", dir, mod->name);
    FILE *out = fopen(path, "wb");
    for (uint64_t at = 0; out && at < mod->text.size; at += MODULE_DUMP_CHUNK) {
      const uint64_t n = mod->text.size - at < MODULE_DUMP_CHUNK ? mod->text.size - at : MODULE_DUMP_CHUNK;
      if (!error_is_ok(vmm_read_block(emu->vmm, mod->text.base + at, chunk, n))) break;
      fwrite(chunk, 1, (size_t)n, out);
    }
    if (out) fclose(out);
    /* The whole image too (.rodata holds the dynamic symbols to name them). */
    snprintf(path, sizeof(path), "%s/%s.image", dir, mod->name);
    out = fopen(path, "wb");
    for (uint64_t at = 0; out && at < mod->image_size; at += MODULE_DUMP_CHUNK) {
      const uint64_t n = mod->image_size - at < MODULE_DUMP_CHUNK ? mod->image_size - at : MODULE_DUMP_CHUNK;
      if (!error_is_ok(vmm_read_block(emu->vmm, mod->base_gva + at, chunk, n))) {
        /* A page it cannot read (a guard, unmapped .bss): page by page,
         * zeros there, so the dynamic section after it still lands. */
        for (uint64_t page = 0; page < n; page += VMM_PAGE_SIZE)
          if (!error_is_ok(vmm_read_block(emu->vmm, mod->base_gva + at + page, chunk + page, VMM_PAGE_SIZE)))
            memset(chunk + page, 0, VMM_PAGE_SIZE);
      }
      fwrite(chunk, 1, (size_t)n, out);
    }
    if (out) fclose(out);
  }
  fclose(index);
}

/* VOLAND_STATS_FROM=N: from slice N on, where virtual time comes from -
 * slices that ran guest code vs. idle jumps (every thread asleep, time
 * skipped to the next wake) - and which SVCs each thread makes. Serial
 * mode runs one thread per slice, so per-slice deltas attribute exactly. */
#define STATS_TOP_THREADS 8u
#define STATS_TOP_SVCS 6u
#define STATS_YIELD_SITES 4u
#define SVC_SLEEP_THREAD 0x0Bu
#define REG_LR 30u
typedef struct Time_Stats {
  uint64_t run_ticks, idle_ticks, run_slices, idle_slices;
  uint64_t thread_ticks[SCHEDULER_MAX_THREADS];
  uint64_t thread_svcs[SCHEDULER_MAX_THREADS][HLE_SVC_COUNT];
  uint64_t last_svcs[HLE_SVC_COUNT];
  /* Per thread: the return addresses (x30) of slices that ended in
   * SleepThread - where a yield loop sits. */
  uint64_t yield_lr[SCHEDULER_MAX_THREADS][STATS_YIELD_SITES];
  uint64_t yield_hits[SCHEDULER_MAX_THREADS][STATS_YIELD_SITES];
} Time_Stats;
static Time_Stats g_time_stats;

static const Sched_Thread *last_ran(const Emulator *emu) {
  const Sched_Thread *ran = NULL;
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++) {
    const Sched_Thread *th = &emu->scheduler.threads[i];
    if (th->state == THREAD_STATE_FREE || !th->thread.cpu_state) continue;
    if (!ran || th->last_run > ran->last_run) ran = th;
  }
  return ran;
}

/* VOLAND_PC_SAMPLES=FILE (with VOLAND_STATS_FROM): the stop PC of every
 * slice that ran out of budget - an unbiased sample of the executed
 * instruction stream - as {u32 thread slot, u32 pad, u64 pc} records. */
static FILE *g_pc_samples;

static void time_stats_sample(const Emulator *emu, Emulator_Status status, uint64_t ticks_before, uint64_t run_before,
                              uint64_t budget) {
  Time_Stats *t = &g_time_stats;
  const uint64_t delta = emu->scheduler.ticks - ticks_before;
  const bool ran = emu->scheduler.run_counter != run_before;
  if (ran) {
    t->run_ticks += delta;
    t->run_slices++;
    const Sched_Thread *th = last_ran(emu);
    if (th) {
      const uint32_t slot = (uint32_t)(th - emu->scheduler.threads);
      t->thread_ticks[slot] += delta;
      if (g_pc_samples && emu->cpu_backend->get_cycles_consumed(th->thread.cpu_state) >= budget) {
        const uint32_t head[2] = {slot, 0};
        const uint64_t pc = emu->cpu_backend->get_pc(th->thread.cpu_state);
        fwrite(head, sizeof(head), 1, g_pc_samples);
        fwrite(&pc, sizeof(pc), 1, g_pc_samples);
      }
      for (uint32_t i = 0; i < HLE_SVC_COUNT; i++) t->thread_svcs[slot][i] += emu->hle.svc_counts[i] - t->last_svcs[i];
      if (emu->hle.svc_counts[SVC_SLEEP_THREAD] != t->last_svcs[SVC_SLEEP_THREAD]) {
        const uint64_t lr = emu->cpu_backend->get_reg(th->thread.cpu_state, REG_LR);
        for (uint32_t k = 0; k < STATS_YIELD_SITES; k++) {
          if (t->yield_hits[slot][k] && t->yield_lr[slot][k] != lr) continue;
          t->yield_lr[slot][k] = lr;
          t->yield_hits[slot][k]++;
          break;
        }
      }
    }
  } else {
    t->idle_ticks += delta;
    t->idle_slices++;
  }
  (void)status;
  memcpy(t->last_svcs, emu->hle.svc_counts, sizeof(t->last_svcs));
}

static void time_stats_print(const Emulator *emu) {
  const Time_Stats *t = &g_time_stats;
  const uint64_t total = t->run_ticks + t->idle_ticks;
  if (!total) return;
  fprintf(stderr, "voland-cli: virtual time %.3f s: %.1f%% executed (%llu slices), %.1f%% idle jumps (%llu slices)\n",
          (double)total / SCHEDULER_TIMER_HZ, 100.0 * (double)t->run_ticks / (double)total,
          (unsigned long long)t->run_slices, 100.0 * (double)t->idle_ticks / (double)total,
          (unsigned long long)t->idle_slices);
  bool shown[SCHEDULER_MAX_THREADS] = {0};
  for (uint32_t rank = 0; rank < STATS_TOP_THREADS; rank++) {
    int32_t best = -1;
    for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS; i++)
      if (!shown[i] && t->thread_ticks[i] && (best < 0 || t->thread_ticks[i] > t->thread_ticks[best])) best = (int32_t)i;
    if (best < 0) break;
    shown[best] = true;
    const double seconds = (double)total / SCHEDULER_TIMER_HZ;
    fprintf(stderr, "  thread slot %d (id %llu): %.1f%% of virtual time; SVCs/s:", best,
            (unsigned long long)emu->scheduler.threads[best].thread_id,
            100.0 * (double)t->thread_ticks[best] / (double)total);
    bool used[HLE_SVC_COUNT] = {0};
    for (uint32_t k = 0; k < STATS_TOP_SVCS; k++) {
      int32_t svc = -1;
      for (uint32_t i = 0; i < HLE_SVC_COUNT; i++)
        if (!used[i] && t->thread_svcs[best][i] && (svc < 0 || t->thread_svcs[best][i] > t->thread_svcs[best][svc])) svc = (int32_t)i;
      if (svc < 0) break;
      used[svc] = true;
      fprintf(stderr, " 0x%02x:%.0f", svc, (double)t->thread_svcs[best][svc] / seconds);
    }
    fprintf(stderr, "\n");
    for (uint32_t k = 0; k < STATS_YIELD_SITES && t->yield_hits[best][k]; k++) {
      const uint64_t lr = t->yield_lr[best][k];
      const char *module = "?";
      uint64_t offset = lr;
      for (uint32_t m = 0; m < emu->process.module_count; m++) {
        const Process_Module *mod = &emu->process.modules[m];
        if (lr >= mod->base_gva && lr < mod->base_gva + mod->image_size) {
          module = mod->name;
          offset = lr - mod->base_gva;
        }
      }
      fprintf(stderr, "    SleepThread returns to %s+0x%llx (%llu slices)\n", module, (unsigned long long)offset,
              (unsigned long long)t->yield_hits[best][k]);
    }
  }
}

/* --restore-save FILE.vsave: loads a save archive (hle/fs/save_archive.h)
 * into save "<SS>-<attribute hex>" (the file's name) before the program
 * boots - a fixture, or a save exported from the browser ("Back up saves"). */
#define MAX_RESTORE_SAVES 8u
static bool restore_save_archive(Emulator *emu, const char *path) {
  FILE *f = fopen(path, "rb");
  long file_size = -1;
  if (f && fseek(f, 0, SEEK_END) == 0) file_size = ftell(f);
  /* Sized from the file: a fixed buffer cut long saves short (TOTK's
   * slot saves are 17 MB) and the truncated archive failed validation. */
  uint8_t *bytes = file_size >= 0 && fseek(f, 0, SEEK_SET) == 0 ? malloc((size_t)file_size + 1u) : NULL;
  if (!f || !bytes) {
    fprintf(stderr, "voland-cli: cannot read %s\n", path);
    if (f) fclose(f);
    return false;
  }
  const size_t size = fread(bytes, 1, (size_t)file_size, f);
  fclose(f);
  char name[256];
  const char *base = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
  snprintf(name, sizeof(name), "%s", base);
  char *dot = strstr(name, ".vsave");
  if (dot) *dot = '\0';
  const Error err = emulator_save_restore_archive(emu, name, bytes, size);
  free(bytes);
  if (!error_is_ok(err)) {
    fprintf(stderr, "voland-cli: %s: %s\n", path, err.message ? err.message : "restore failed");
    return false;
  }
  fprintf(stderr, "voland-cli: restored save %s (%zu bytes)\n", name, size);
  return true;
}

/* VOLAND_DUMP_SAVES=DIR at exit, "saves DIR" of --play: each committed save
 * archive (hle/fs/save_archive.h) as DIR/<SS>-<attribute hex>.vsave - what
 * the web build would store. False when one was left out, with the reason
 * on stderr; `written` counts the others. */
static bool dump_saves(Emulator *emu, const char *dir, uint32_t *written) {
  static char manifest[1u << 16];
  static uint8_t bytes[1u << 24];
  *written = 0;
  DIR *open = opendir(dir);
  if (!open) {
    fprintf(stderr, "voland-cli: saves: no folder %s\n", dir);
    return false;
  }
  closedir(open);
  const uint64_t n = emulator_save_committed_manifest(emu, manifest, sizeof(manifest) - 1u);
  bool all = n < sizeof(manifest);
  if (!all) fprintf(stderr, "voland-cli: saves: the list is cut at %zu bytes\n", sizeof(manifest) - 1u);
  manifest[n < sizeof(manifest) ? n : sizeof(manifest) - 1u] = '\0';
  for (char *line = strtok(manifest, "\n"); line; line = strtok(NULL, "\n")) {
    const char *path = strchr(line, ' ');
    path = path ? strchr(path + 1, ' ') : NULL;
    if (!path) continue;
    path++;
    const int64_t size = emulator_sd_card_read_file(emu, path, bytes, sizeof(bytes));
    if (size < 0 || (uint64_t)size > sizeof(bytes)) {
      fprintf(stderr, "voland-cli: saves: %s cannot be read (%lld bytes)\n", path, (long long)size);
      all = false;
      continue;
    }
    char out[1024];
    snprintf(out, sizeof(out), "%s/%s.vsave", dir, strrchr(path, '/') ? strrchr(path, '/') + 1 : path);
    FILE *f = fopen(out, "wb");
    bool ok = f != NULL && fwrite(bytes, 1, (size_t)size, f) == (size_t)size;
    if (f && fclose(f) != 0) ok = false;
    if (ok) (*written)++;
    else all = false;
    fprintf(stderr, "voland-cli: save %s (%lld bytes)%s\n", out, (long long)size, ok ? "" : ": NOT WRITTEN");
  }
  return all;
}

/* --report: the run in a form a tool can read. A value a mode does not
 * produce is left out (the GPU lines without --gpu-stream), never 0. */
#define REPORT_PROBLEMS_BYTES (256u * 1024u)
static bool write_report(const char *path, const Emulator *emu, const char *status, uint64_t slices, uint64_t audio_frames,
                         bool gpu_mode) {
  static char problems[REPORT_PROBLEMS_BYTES];
  FILE *out = fopen(path, "w");
  if (!out) return false;
  fprintf(out, "status %s\n", status);
  fprintf(out, "slices %llu\n", (unsigned long long)slices);
  fprintf(out, "virtual_seconds %.3f\n", (double)emu->scheduler.ticks / (double)SCHEDULER_TIMER_HZ);
  fprintf(out, "svcs %llu\n", (unsigned long long)emu->hle.svc_call_count);
  fprintf(out, "audio_frames %llu\n", (unsigned long long)audio_frames);
  fprintf(out, "audio_peak_left %.6f\naudio_peak_right %.6f\n", (double)g_sound.peak[0], (double)g_sound.peak[1]);
  fprintf(out, "audio_sound_frames %llu\naudio_silent_pieces %llu\n", (unsigned long long)g_sound.sound_frames,
          (unsigned long long)g_sound.silent_pieces);
  fprintf(out, "audio_sides_apart %llu\n", (unsigned long long)g_sound.sides_apart);
  fprintf(out, "audio_block_frames %u\naudio_jumps %llu\naudio_block_jumps %llu\n", g_sound.jump_block, (unsigned long long)g_sound.jumps,
          (unsigned long long)g_sound.block_jumps);
  const Raster3d_Stats *g = &emu->renderer.stats;
  fprintf(out, "draws %llu\n", (unsigned long long)g->draws);
  fprintf(out, "skipped_draws %llu\n", (unsigned long long)g->skipped_draws);
  fprintf(out, "shader_faults %llu\n", (unsigned long long)g->shader_faults);
  fprintf(out, "unknown_shader_ops %llu\n", (unsigned long long)g->unknown_ops);
  fprintf(out, "texture_misses %llu\n", (unsigned long long)g->texture_misses);
  if (gpu_mode) {
    const Raster3d_Gpu_Stats *gs = &emu->renderer.gpu_stats;
    fprintf(out, "presents %llu\n", (unsigned long long)gs->presents);
    fprintf(out, "gpu_draws %llu\n", (unsigned long long)gs->draws);
    fprintf(out, "gpu_untranslated_draws %llu\n", (unsigned long long)gs->untranslated_draws);
    fprintf(out, "gpu_shaders %llu\n", (unsigned long long)gs->shaders);
  } else {
    fprintf(out, "presents %u\n", framebuffer_published());
  }
  if (emu->scheduler.crash_pc) fprintf(out, "crash_pc 0x%llx\n", (unsigned long long)emu->scheduler.crash_pc);
  (void)log_distinct_problems(problems, sizeof(problems));
  for (char *line = strtok(problems, "\n"); line; line = strtok(NULL, "\n")) fprintf(out, "problem %s\n", line);
  return fclose(out) == 0;
}

/* --gpu-stream: the ring the GPU-mode producer writes, drained into a file
 * whenever it fills and after every slice. The browser's size, so the same
 * draws fit a record (TOTK's 2.3 MB draws were dropped at 4 MiB). */
#define CLI_GPU_RING_BYTES LAYOUT_GPU_RING_SIZE
static _Alignas(8) uint8_t g_gpu_header[GPU_STREAM_HEADER_BYTES];
static _Alignas(8) uint8_t g_gpu_ring[CLI_GPU_RING_BYTES];
static Gpu_Stream g_gpu_stream;
static FILE *g_gpu_file;
static uint64_t g_gpu_records;

/* VOLAND_STREAM_DRAWS_FROM=N: leave the draws before present N out of the
 * file (everything else is kept), so a late scene's stream stays small.
 * The replay's early frames are then empty; resources and presents stay.
 * VOLAND_STREAM_DRAWS_TO=M: the run stops at present M (a late scene's
 * draws can be gigabytes a second).
 * VOLAND_STREAM_MAX_MB=N (default STREAM_DEFAULT_MAX_MB): the run stops
 * once the file reaches N MB, or when a write fails. Texture uploads are
 * kept whatever DRAWS_FROM says: an SMO run reached 82 GB and filled the
 * disk. /dev/null has no cap (GPU mode without a recording). */
#define STREAM_DEFAULT_MAX_MB 20480u
#define BYTES_PER_MB (1024u * 1024u)
static uint64_t g_gpu_presents, g_gpu_draws_from, g_gpu_draws_to;
static uint64_t g_gpu_bytes, g_gpu_max_bytes = (uint64_t)STREAM_DEFAULT_MAX_MB * BYTES_PER_MB;
static bool g_gpu_full, g_gpu_null;

static void gpu_stream_drain(void) {
  Gpu_Stream_Record rec;
  while (gpu_stream_read(g_gpu_header, &rec)) {
    if (rec.type == GPU_REC_PRESENT) g_gpu_presents++;
    if (rec.type == GPU_REC_DRAW && g_gpu_presents < g_gpu_draws_from) {
      gpu_stream_consume(g_gpu_header, &rec);
      continue;
    }
    if (g_gpu_full) {
      gpu_stream_consume(g_gpu_header, &rec);
      continue;
    }
    const uint32_t head[2] = {rec.type, rec.payload_bytes};
    if (fwrite(head, sizeof(head), 1, g_gpu_file) != 1 || fwrite(rec.payload, 1, rec.payload_bytes, g_gpu_file) != rec.payload_bytes) {
      fprintf(stderr, "voland-cli: GPU stream write failed (disk full?): stopping\n");
      g_gpu_full = true;
    }
    g_gpu_bytes += sizeof(head) + rec.payload_bytes;
    if (!g_gpu_full && !g_gpu_null && g_gpu_bytes >= g_gpu_max_bytes) {
      fprintf(stderr, "voland-cli: GPU stream reached %llu MB (VOLAND_STREAM_MAX_MB): stopping\n",
              (unsigned long long)(g_gpu_bytes / BYTES_PER_MB));
      g_gpu_full = true;
    }
    gpu_stream_consume(g_gpu_header, &rec);
    g_gpu_records++;
  }
}

static void gpu_stream_wait(void *user, volatile int32_t *word, int32_t expected) {
  (void)user;
  (void)word;
  (void)expected;
  gpu_stream_drain();
}

/* VOLAND_COMPUTE_CAPTURE=DIR (with VOLAND_COMPUTE_CAPTURE_PROGRAM=HEX, the
 * program address's low 24 bits, and VOLAND_COMPUTE_CAPTURE_SKIP=N): the
 * first few matching dispatches' program (a comma-separated list), constant buffers and storage
 * buffers before and after, as DIR/capture-<n>.bin - real inputs for
 * tests/wgsl_compute_test. Windows are c[0][0x310 + 16 k]'s {base, size}
 * descriptors (NVN's); a size of 0 captures CAPTURE_UNSIZED bytes. */
#define CAPTURE_MAX 8u
#define CAPTURE_WINDOWS 6u
#define CAPTURE_SSBO_DESC 0x310u
#define CAPTURE_UNSIZED (1u << 20)
#define CAPTURE_CODE_BYTES 0x8000u
#define CAPTURE_CODE_CHUNK 0x100u
#define CAPTURE_PROGRAMS 8u
typedef struct Capture_State {
  const char *dir;
  uint32_t program[CAPTURE_PROGRAMS]; /* VOLAND_COMPUTE_CAPTURE_PROGRAM: a comma-separated list */
  uint32_t program_count;
  uint32_t skip;
  uint32_t seen, written;
  FILE *f;
} Capture_State;
static Capture_State g_capture;

static void capture_windows(const Compute_Launch *launch, const Gpu_Memory *mem, FILE *f) {
  static uint8_t buf[CAPTURE_UNSIZED > 0x400000u ? CAPTURE_UNSIZED : 0x400000u];
  uint32_t count = 0;
  uint64_t base[CAPTURE_WINDOWS];
  uint32_t size[CAPTURE_WINDOWS];
  for (uint32_t k = 0; k < CAPTURE_WINDOWS && (launch->cbuf_valid & 1u); k++) {
    const uint32_t at = CAPTURE_SSBO_DESC + 16u * k;
    if (at + 12u > launch->cbuf_size[0]) break;
    uint32_t d[3]; /* from guest memory: the program's copy of c[0] may end before the sizes */
    if (!mem->read(mem->user, launch->cbuf_address[0] + at, d, sizeof(d))) break;
    if (!d[0] && !d[1]) break;
    base[count] = (uint64_t)d[0] | (uint64_t)d[1] << 32;
    size[count] = d[2] && d[2] <= sizeof(buf) ? d[2] : CAPTURE_UNSIZED;
    count++;
  }
  fwrite(&count, 4, 1, f);
  for (uint32_t k = 0; k < count; k++) {
    memset(buf, 0, size[k]);
    (void)mem->read(mem->user, base[k], buf, size[k]);
    fwrite(&base[k], 8, 1, f);
    fwrite(&size[k], 4, 1, f);
    fwrite(buf, 1, size[k], f);
  }
}

/* The textures the program's texture instructions name (handles from the
 * texture constant buffer; TEX.B ones are not known here): each handle,
 * its header and sampler words and the guest bytes the header covers. */
#define CAPTURE_TEXTURES 16u
#define CAPTURE_TEXTURE_BYTES (16u << 20)
#define CAPTURE_TIC_MASK 0xfffffu   /* a handle's header index */
#define CAPTURE_TSC_SHIFT 20u       /* its sampler index */
#define CAPTURE_TSC_MASK 0xfffu
#define CAPTURE_CBUF_INDEX_SHIFT 36u /* a texture instruction's handle word in the texture constant buffer */
#define CAPTURE_CBUF_INDEX_MASK 0x1fffu
static void capture_textures(const uint8_t *code, const Sm_Env *env, uint64_t tic_pool, uint64_t tsc_pool,
                             const Gpu_Memory *mem, FILE *f) {
  static uint8_t bytes[SM_SPH_BYTES + CAPTURE_CODE_BYTES];
  static Sm_Program program;
  memset(bytes, 0, SM_SPH_BYTES);
  memcpy(bytes + SM_SPH_BYTES, code, CAPTURE_CODE_BYTES);
  const uint32_t extent = sm_program_extent(bytes, sizeof(bytes));
  sm_program_decode(bytes, extent ? extent : sizeof(bytes), 0, &program);
  uint32_t handles[CAPTURE_TEXTURES], count = 0;
  const uint32_t slot = env->texture_cbuf_slot;
  for (uint32_t pc = 0; pc < program.word_count; pc++) {
    const uint32_t op = program.insns[pc].op;
    if (op < SM_OP_TEX || op > SM_OP_TXD || slot >= SM_CBUF_SLOTS || !env->cbuf[slot]) continue;
    const uint32_t offset = (uint32_t)((program.insns[pc].raw >> CAPTURE_CBUF_INDEX_SHIFT) & CAPTURE_CBUF_INDEX_MASK) * 4u;
    uint32_t handle = 0;
    if (offset + 4u <= env->cbuf_size[slot]) memcpy(&handle, env->cbuf[slot] + offset, sizeof(handle));
    uint32_t i = 0;
    while (i < count && handles[i] != handle) i++;
    if (i == count && count < CAPTURE_TEXTURES) handles[count++] = handle;
  }
  fwrite(&slot, 4, 1, f);
  fwrite(&count, 4, 1, f);
  static uint8_t raw[CAPTURE_TEXTURE_BYTES];
  for (uint32_t i = 0; i < count; i++) {
    uint32_t tic[8] = {0}, tsc[8] = {0};
    (void)mem->read(mem->user, tic_pool + (uint64_t)(handles[i] & CAPTURE_TIC_MASK) * TEX_HEADER_BYTES, tic, sizeof(tic));
    (void)mem->read(mem->user, tsc_pool + (uint64_t)((handles[i] >> CAPTURE_TSC_SHIFT) & CAPTURE_TSC_MASK) * TEX_SAMPLER_BYTES, tsc, sizeof(tsc));
    Tex_Header h;
    tex_header_parse(tic, &h);
    const uint64_t want = tex_read_bytes(&h);
    const uint32_t n = want <= sizeof(raw) ? (uint32_t)want : 0u;
    memset(raw, 0, n);
    if (n) (void)mem->read(mem->user, h.address, raw, n);
    fwrite(&handles[i], 4, 1, f);
    fwrite(tic, sizeof(tic), 1, f);
    fwrite(tsc, sizeof(tsc), 1, f);
    fwrite(&n, 4, 1, f);
    fwrite(raw, 1, n, f);
  }
}

static void compute_capture(void *user, const Compute_Launch *launch, uint64_t address, const Sm_Env *env,
                            uint64_t tic_pool, uint64_t tsc_pool, const Gpu_Memory *mem, bool after) {
  Capture_State *c = (Capture_State *)user;
  bool match = false;
  for (uint32_t i = 0; i < c->program_count; i++) match = match || (address & 0xffffffu) == c->program[i];
  if (!match) return;
  if (!after) {
    if (c->written >= CAPTURE_MAX || c->seen++ < c->skip) return;
    char path[1024];
    snprintf(path, sizeof(path), "%s/capture-%u.bin", c->dir, c->written);
    c->f = fopen(path, "wb");
    if (!c->f) return;
    fwrite("VCC2", 1, 4, c->f); /* VCC1 + textures after the constant buffers */
    const uint32_t head[8] = {launch->block[0], launch->block[1], launch->block[2], launch->grid[0],
                              launch->grid[1], launch->grid[2], launch->shared_bytes, CAPTURE_CODE_BYTES};
    fwrite(head, sizeof(head), 1, c->f);
    static uint8_t code[CAPTURE_CODE_BYTES];
    memset(code, 0, sizeof(code));
    /* In pieces: a program near the end of its mapping fails one read of the whole window. */
    for (uint32_t at = 0; at < sizeof(code) && mem->read(mem->user, address + at, code + at, CAPTURE_CODE_CHUNK);)
      at += CAPTURE_CODE_CHUNK;
    fwrite(code, 1, sizeof(code), c->f);
    uint32_t slots = 0;
    for (uint32_t s = 0; s < SM_CBUF_SLOTS; s++) slots += env->cbuf[s] ? 1u : 0u;
    fwrite(&slots, 4, 1, c->f);
    for (uint32_t s = 0; s < SM_CBUF_SLOTS; s++) {
      if (!env->cbuf[s]) continue;
      fwrite(&s, 4, 1, c->f);
      fwrite(&env->cbuf_size[s], 4, 1, c->f);
      fwrite(env->cbuf[s], 1, env->cbuf_size[s], c->f);
    }
    capture_textures(code, env, tic_pool, tsc_pool, mem, c->f);
    capture_windows(launch, mem, c->f);
    return;
  }
  if (!c->f) return;
  capture_windows(launch, mem, c->f); /* the interpreter's result */
  fclose(c->f);
  c->f = NULL;
  fprintf(stderr, "voland-cli: captured compute dispatch %u (%ux%ux%u blocks of %u)\n", c->written, launch->grid[0],
          launch->grid[1], launch->grid[2], launch->block[0] * launch->block[1] * launch->block[2]);
  c->written++;
}


/* VOLAND_VS_CAPTURE=DIR: the first CPU-shaded draw of every distinct
 * vertex program as DIR/vs-<hash>.json - its WGSL translation (unpulled
 * inputs), the constant buffers it reads (the pool P with their table in
 * the draw data D), and per vertex the inputs and the interpreter's
 * position and generic outputs. platform/web/tools/vertex-vectors.mjs runs
 * the WGSL on WebGPU and compares (differential test of the vertex
 * translation on a title's own programs). Global buffers traced to a
 * constant buffer (wgsl_find_globals) are copied into the pool as a draw's
 * are; programs that sample textures, or read global memory through
 * untraced addresses, are listed as skipped. */
#define VS_CAPTURE_PROGRAMS 2048u
typedef struct Vs_Capture_State {
  const char *dir;
  uint32_t hash[VS_CAPTURE_PROGRAMS];
  uint32_t count;
} Vs_Capture_State;
static Vs_Capture_State g_vs_capture;

static void capture_to_file(void *user, const char *text, size_t length) { fwrite(text, 1, length, (FILE *)user); }

static void vertex_capture(void *user, const Sm_Program *program, const Sm_Env *env, const Sm_Thread *t) {
  Vs_Capture_State *c = (Vs_Capture_State *)user;
  for (uint32_t i = 0; i < c->count; i++)
    if (c->hash[i] == program->hash) return;
  if (c->count >= VS_CAPTURE_PROGRAMS) return;
  c->hash[c->count++] = program->hash;
  char path[1024];
  snprintf(path, sizeof(path), "%s/vs-%08x.json", c->dir, program->hash);
  FILE *f = fopen(path, "w");
  if (!f) return;
  vs_capture_write(program, env, t, capture_to_file, f);
  fclose(f);
}

/* VOLAND_PC_LOG_DUMP (interpreter.h): every thread's state at that PC. */
static Emulator *g_dump_emu;
static void dump_threads_at_pc(void) { emulator_dump_threads(g_dump_emu, false); }

/* VOLAND_LOG_LEVEL=trace|debug|info|warn|error: the least severe line
 * logged. Read again in each snapshot job (its "env" lines): a benchmark
 * job without the debug lines' formatting and stderr lock. */
static void apply_log_level(void) {
  static const char *const names[] = {"trace", "debug", "info", "warn", "error"};
  const char *want = getenv("VOLAND_LOG_LEVEL");
  if (!want) return;
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++)
    if (!strcmp(want, names[i])) log_set_minimum_level((Log_Level)i);
}

static int run(int argc, char **argv) {
  if (argc < 1) return EXIT_USAGE;
  const char *path = argv[0];
  const CPU_Backend *backend = &CPU_BACKEND_INTERPRETER;
  uint64_t budget = DEFAULT_BUDGET, max_slices = DEFAULT_MAX_SLICES, dump_every = 0, snapshot_at = 0;
  const char *snapshot_dir = NULL, *gpu_stream_path = NULL;
  unsigned long long savestate_from = 0, savestate_to = 0; /* --savestate-check N:M */
  Cli_Savestate savestate = {0};
  uint64_t savestate_hash = 0, savestate_ticks = 0, savestate_svcs = 0;
  bool savestate_replaying = false;
  uint32_t frame_skip = 0, host_cores = 0;
  bool no_vertex_pull = false;
  uint64_t gpu_stats_from = 0; /* --gpu-stats-from N: GPU counters cover slices N.. */
  const char *restore_saves[MAX_RESTORE_SAVES];
  uint32_t restore_save_count = 0;
  /* --free-running-from N; --measure-from N --measure-seconds S */
  uint64_t free_from = 0, measure_from = 0, measure_seconds = 0;
  bool gpu_async = false, no_gpu_compute = false;
  uint64_t gpu_thread_draws_from = 0; /* the draw count when the GPU thread (re)started: its per-draw cost */
  static uint64_t measure_cycles[SCHEDULER_MAX_THREADS];
  bool poll_coalescing = true, pin_ideal_cores = false, free_placement = false, pacing = false;
  const char *mods_dir = NULL, *report_path = NULL;
  uint64_t stop_after = 0; /* --stop-after, in seconds of processor time (0: no limit) */
  bool host_video = true;
  bool test_card = false, svc_stats = false, swkbd_cancel = false, jit_fallbacks = false;
  uint64_t jit_fallbacks_from = 0;
  uint32_t jit_hot_top = 0;
  uint32_t cpu_percent = 0;
  const char *swkbd_text = NULL;
  static Cli_Play play;
  bool play_abandoned = false;
  Input_Event inputs[MAX_INPUT_EVENTS];
  uint32_t input_count = 0;
  const char *expect_output = NULL, *expect_hash = NULL, *sdmc = NULL, *frame_path = NULL, *font_path = NULL, *audio_path = NULL;
  for (int i = 1; i < argc; i++) {
    const bool has_value = i + 1 < argc;
    if (!strcmp(argv[i], "--backend") && has_value) {
      const char *name = argv[++i];
      if (!strcmp(name, "noop")) backend = &CPU_BACKEND_NOOP;
      else if (!strcmp(name, "interpreter")) backend = &CPU_BACKEND_INTERPRETER;
      else if (!strcmp(name, "jit")) backend = &CPU_BACKEND_JIT;
      else { fprintf(stderr, "voland-cli: unknown backend %s\n", name); return EXIT_USAGE; }
    } else if (!strcmp(argv[i], "--jit-hot") && has_value) {
      jit_hot_top = (uint32_t)strtoul(argv[++i], NULL, 0);
      jit_set_hot_profile(true);
    } else if (!strcmp(argv[i], "--cpu-speed") && has_value) { /* virtual CPU clock, % of 1.02 GHz */
      cpu_percent = (uint32_t)strtoul(argv[++i], NULL, 0);
    } else if (!strcmp(argv[i], "--jit-threshold") && has_value) { /* interpreted runs before compiling */
      jit_set_hot_threshold((uint32_t)strtoul(argv[++i], NULL, 0));
    } else if (!strcmp(argv[i], "--jit-max-live") && has_value) { /* installed regions per host thread */
      jit_set_max_live_regions((uint32_t)strtoul(argv[++i], NULL, 0));
    } else if (!strcmp(argv[i], "--jit-no-calls")) {
      jit_set_span_calls(false);
    } else if (!strcmp(argv[i], "--jit-fallbacks")) {
      jit_set_fallback_profile(true);
      jit_fallbacks = true;
    } else if (!strcmp(argv[i], "--jit-fallbacks-from") && has_value) { /* profile from slice N on */
      jit_fallbacks_from = strtoull(argv[++i], NULL, 0);
      jit_fallbacks = true;
    } else if (!strcmp(argv[i], "--jit-dump") && has_value) {
      jit_set_dump_directory(argv[++i]);
    } else if (!strcmp(argv[i], "--jit-threshold") && has_value) {
      jit_set_hot_threshold((uint32_t)strtoul(argv[++i], NULL, 0));
    } else if (!strcmp(argv[i], "--budget") && has_value) {
      budget = strtoull(argv[++i], NULL, 0);
    } else if (!strcmp(argv[i], "--max-slices") && has_value) {
      max_slices = strtoull(argv[++i], NULL, 0);
    } else if (!strcmp(argv[i], "--test-card")) {
      test_card = true;
    } else if (!strcmp(argv[i], "--expect-output") && has_value) {
      expect_output = argv[++i];
    } else if (!strcmp(argv[i], "--expect-frame-hash") && has_value) {
      expect_hash = argv[++i];
    } else if (!strcmp(argv[i], "--input") && has_value) {
      unsigned long long start = 0, length = 0;
      unsigned buttons = 0;
      const char *spec = argv[++i];
      if (input_count == MAX_INPUT_EVENTS || sscanf(spec, "%llu:%x:%llu", &start, &buttons, &length) != 3) {
        fprintf(stderr, "voland-cli: bad --input %s (want SLICE:HEXBUTTONS:SLICES, at most %u)\n", spec,
                MAX_INPUT_EVENTS);
        return EXIT_USAGE;
      }
      inputs[input_count++] = (Input_Event){start, buttons, length};
    } else if (!strcmp(argv[i], "--play") && has_value) {
      FILE *commands = fopen(argv[++i], "rb");
      if (!commands) {
        fprintf(stderr, "voland-cli: cannot read %s\n", argv[i]);
        return EXIT_USAGE;
      }
      play_init(&play, commands, stderr);
    } else if (!strcmp(argv[i], "--swkbd") && has_value) {
      swkbd_text = argv[++i];
    } else if (!strcmp(argv[i], "--swkbd-cancel")) {
      swkbd_cancel = true;
    } else if (!strcmp(argv[i], "--svc-stats")) {
      svc_stats = true;
    } else if (!strcmp(argv[i], "--restore-save") && has_value) {
      if (restore_save_count < MAX_RESTORE_SAVES) restore_saves[restore_save_count++] = argv[++i];
    } else if (!strcmp(argv[i], "--report") && has_value) {
      report_path = argv[++i];
    } else if (!strcmp(argv[i], "--stop-after") && has_value) {
      stop_after = strtoull(argv[++i], NULL, 0);
    } else if (!strcmp(argv[i], "--no-host-video")) {
      host_video = false;
    } else if (!strcmp(argv[i], "--dump-audio") && has_value) {
      audio_path = argv[++i];
    } else if (!strcmp(argv[i], "--font") && has_value) {
      font_path = argv[++i];
    } else if (!strcmp(argv[i], "--gpu-stats-from") && has_value) {
      gpu_stats_from = strtoull(argv[++i], NULL, 0);
    } else if (!strcmp(argv[i], "--no-vertex-pull")) {
      no_vertex_pull = true;
    } else if (!strcmp(argv[i], "--gpu-async")) {
      gpu_async = true;
    } else if (!strcmp(argv[i], "--no-gpu-compute")) {
      no_gpu_compute = true;
    } else if (!strcmp(argv[i], "--dump-shaders") && has_value) {
      g_dump_shaders_dir = argv[++i];
    } else if (!strcmp(argv[i], "--dump-wgsl") && has_value) {
      g_dump_wgsl_dir = argv[++i];
    } else if (!strcmp(argv[i], "--frame-skip") && has_value) {
      frame_skip = (uint32_t)strtoul(argv[++i], NULL, 0);
    } else if (!strcmp(argv[i], "--free-running-from") && has_value) {
      free_from = strtoull(argv[++i], NULL, 0);
    } else if (!strcmp(argv[i], "--measure-from") && has_value) {
      measure_from = strtoull(argv[++i], NULL, 0);
    } else if (!strcmp(argv[i], "--measure-seconds") && has_value) {
      measure_seconds = strtoull(argv[++i], NULL, 0);
    } else if (!strcmp(argv[i], "--no-poll-coalescing")) {
      poll_coalescing = false;
    } else if (!strcmp(argv[i], "--pin-ideal-cores")) {
      pin_ideal_cores = true;
    } else if (!strcmp(argv[i], "--free-placement")) {
      free_placement = true;
    } else if (!strcmp(argv[i], "--pacing")) {
      pacing = true;
    } else if (!strcmp(argv[i], "--host-cores") && has_value) {
      host_cores = (uint32_t)strtoul(argv[++i], NULL, 0);
    } else if (!strcmp(argv[i], "--savestate-check") && has_value) {
      if (sscanf(argv[++i], "%llu:%llu", &savestate_from, &savestate_to) != 2 || savestate_to <= savestate_from)
        return EXIT_USAGE;
    } else if (!strcmp(argv[i], "--snapshot-at") && has_value) {
      snapshot_at = strtoull(argv[++i], NULL, 0);
    } else if (!strcmp(argv[i], "--snapshot-dir") && has_value) {
      snapshot_dir = argv[++i];
    } else if (!strcmp(argv[i], "--dump-frames-every") && has_value) {
      dump_every = strtoull(argv[++i], NULL, 0);
    } else if (!strcmp(argv[i], "--gpu-stream") && has_value) {
      gpu_stream_path = argv[++i];
    } else if (!strcmp(argv[i], "--dump-frame") && has_value) {
      frame_path = argv[++i];
    } else if (!strcmp(argv[i], "--sdmc") && has_value) {
      sdmc = argv[++i];
    } else if (!strcmp(argv[i], "--mods") && has_value) {
      mods_dir = argv[++i];
    } else {
      fprintf(stderr, "voland-cli: unknown option %s\n", argv[i]);
      return EXIT_USAGE;
    }
  }

  FILE *file = NULL;
  Byte_Source source;
  if (!open_source(path, &file, &source)) return EXIT_LOAD_FAILED;
  static Emulator emu;
  g_dump_emu = &emu;
  interp_set_pc_log_dump(dump_threads_at_pc);
  Error err = emulator_create_with_backend(&emu, backend);
  if (!error_is_ok(err)) {
    fprintf(stderr, "voland-cli: emulator_create: %s\n", err.message);
    fclose(file);
    return EXIT_LOAD_FAILED;
  }
  emulator_set_debug_output(&emu, on_guest_output, NULL);
#ifdef VOLAND_CLI_VIDEO
  if (host_video) emulator_set_video_backend(&emu, video_vt_backend(&emu.video));
#else
  (void)host_video;
#endif
  framebuffer_reset();
  if (test_card) (void)framebuffer_publish_test_card(TEST_CARD_WIDTH, TEST_CARD_HEIGHT);
  if (sdmc) {
    const int imported = import_sdmc(&emu, sdmc, "");
    if (imported < 0) {
      fprintf(stderr, "voland-cli: could not import %s into the SD card\n", sdmc);
      emulator_destroy(&emu);
      fclose(file);
      return EXIT_LOAD_FAILED;
    }
    fprintf(stderr, "voland-cli: SD card seeded with %d files from %s\n", imported, sdmc);
  }
  static uint8_t *font;
#ifdef VOLAND_CLI_DEFAULT_FONT
  /* Games abort when pl:u has no font (Animal Crossing svcBreaks at boot). */
  if (!font_path && access(VOLAND_CLI_DEFAULT_FONT, R_OK) == 0) font_path = VOLAND_CLI_DEFAULT_FONT;
#endif
  if (font_path) {
    FILE *f = fopen(font_path, "rb");
    long size = 0;
    if (f && fseek(f, 0, SEEK_END) == 0 && (size = ftell(f)) > 0 && fseek(f, 0, SEEK_SET) == 0 &&
        (font = malloc((size_t)size)) != NULL && fread(font, 1, (size_t)size, f) == (size_t)size) {
      emulator_set_shared_font(&emu, font, (uint32_t)size);
    } else {
      fprintf(stderr, "voland-cli: could not read font %s\n", font_path);
    }
    if (f) fclose(f);
  }
  /* Homebrew appears on the SD card under its own name (its argv[0]). */
  const char *base = strrchr(path, '/');
  emulator_set_program_path(&emu, base ? base + 1 : path);
  /* The file stays open while the program runs: fsp-srv reads its RomFS. */
  emulator_set_frame_skip(&emu, frame_skip);
  for (uint32_t r = 0; r < restore_save_count; r++) { /* before the program: it opens its saves at boot */
    if (!restore_save_archive(&emu, restore_saves[r])) return EXIT_LOAD_FAILED;
  }
  if (mods_dir) load_mods(&emu, mods_dir);
  err = emulator_load(&emu, &source, 0);
  if (!error_is_ok(err)) {
    fprintf(stderr, "voland-cli: load failed: %s\n", err.message ? err.message : "(no message)");
    emulator_destroy(&emu);
    fclose(file);
    return EXIT_LOAD_FAILED;
  }
  emulator_set_poll_coalescing(&emu, poll_coalescing);
  emulator_set_pin_ideal_cores(&emu, pin_ideal_cores);
  emulator_set_free_placement(&emu, free_placement);
  emulator_set_pacing(&emu, pacing);
  if (cpu_percent) emulator_set_cpu_percent(&emu, cpu_percent);
  if (host_cores) {
    const uint32_t cores = emulator_set_host_cores(&emu, host_cores);
    fprintf(stderr, "voland-cli: %u host core(s) for guest threads\n", cores);
  }

  emu.renderer.no_gpu_compute = no_gpu_compute;
  if (getenv("VOLAND_COMPUTE_CAPTURE")) {
    g_capture.dir = getenv("VOLAND_COMPUTE_CAPTURE");
    for (const char *at = getenv("VOLAND_COMPUTE_CAPTURE_PROGRAM"); at && *at && g_capture.program_count < CAPTURE_PROGRAMS;) {
      char *end = NULL;
      g_capture.program[g_capture.program_count++] = (uint32_t)strtoul(at, &end, 16);
      at = end && *end == ',' ? end + 1 : NULL;
    }
    g_capture.skip = getenv("VOLAND_COMPUTE_CAPTURE_SKIP") ? (uint32_t)strtoul(getenv("VOLAND_COMPUTE_CAPTURE_SKIP"), NULL, 0) : 0u;
    emu.renderer.compute_capture = compute_capture;
    emu.renderer.compute_capture_user = &g_capture;
  }
  if (gpu_async) fprintf(stderr, "voland-cli: asynchronous GPU %s\n", emulator_set_gpu_async(&emu, true) ? "on" : "unavailable");
  setup_call_trace(&emu);
  Emulator_Status status = EMULATOR_RUNNING;
  uint64_t slices = 0, audio_frames = 0;
  FILE *wav = NULL;
  if (audio_path) {
    wav = fopen(audio_path, "wb");
    if (!wav) fprintf(stderr, "voland-cli: cannot write %s\n", audio_path);
    else write_wav_header(wav, 0);
  }
  if (getenv("VOLAND_VS_CAPTURE")) {
    g_vs_capture.dir = getenv("VOLAND_VS_CAPTURE");
    emu.renderer.vertex_capture = vertex_capture;
    emu.renderer.vertex_capture_user = &g_vs_capture;
  }
  if (g_dump_shaders_dir || g_dump_wgsl_dir || getenv("VOLAND_DUMP_SHADERS") || getenv("VOLAND_DUMP_WGSL")) {
    emu.renderer.on_program_decoded = program_decoded;
    emu.renderer.on_program_user = NULL;
  }
  if (getenv("VOLAND_DUMP_SURFACES")) {
    static Surface_Dump surface_dump;
    const char *spec = getenv("VOLAND_DUMP_SURFACES");
    const char *colon = strrchr(spec, ':');
    if (colon && (size_t)(colon - spec) < sizeof(surface_dump.dir)) {
      memcpy(surface_dump.dir, spec, (size_t)(colon - spec));
      for (const char *p = colon + 1; *p && surface_dump.count < 16u;) {
        char *end = NULL;
        surface_dump.frames[surface_dump.count++] = strtoull(p, &end, 10);
        p = (end && *end == ',') ? end + 1 : (end ? end : p + strlen(p));
      }
      emu.renderer.on_frame_end = dump_surfaces;
      emu.renderer.on_frame_end_user = &surface_dump;
    }
  }
  if (getenv("VOLAND_DUMP_TEXTURES")) {
    emu.renderer.on_texture_decoded = dump_texture;
    emu.renderer.on_texture_user = getenv("VOLAND_DUMP_TEXTURES");
  }
  if (gpu_stream_path) {
    const char *draws_from = getenv("VOLAND_STREAM_DRAWS_FROM");
    if (draws_from) g_gpu_draws_from = strtoull(draws_from, NULL, 0);
    const char *draws_to = getenv("VOLAND_STREAM_DRAWS_TO");
    if (draws_to) g_gpu_draws_to = strtoull(draws_to, NULL, 0);
    const char *max_mb = getenv("VOLAND_STREAM_MAX_MB");
    if (max_mb) g_gpu_max_bytes = strtoull(max_mb, NULL, 0) * BYTES_PER_MB;
    g_gpu_file = fopen(gpu_stream_path, "wb");
    g_gpu_null = !strcmp(gpu_stream_path, "/dev/null");
    if (!g_gpu_file) {
      fprintf(stderr, "voland-cli: cannot write %s\n", gpu_stream_path);
      return EXIT_USAGE;
    }
    gpu_stream_init(&g_gpu_stream, g_gpu_header, g_gpu_ring, CLI_GPU_RING_BYTES, gpu_stream_wait, NULL);
    raster3d_set_gpu(&emu.renderer, &g_gpu_stream);
    /* VOLAND_GPU_MIPMAPS=0: level 0 only, as the software reference (for
     * comparing replays with --dump-frame output pixel for pixel). */
    if (getenv("VOLAND_GPU_MIPMAPS") && !strcmp(getenv("VOLAND_GPU_MIPMAPS"), "0")) emu.renderer.gpu_mipmaps = false;
    /* VOLAND_GPU_COMPRESSION=MASK: the compressed formats the device
     * samples (gpu_records.h GPU_COMPRESSION_*; 3 = BC and ASTC, as Chrome
     * on Apple silicon), so the stream matches a browser's. */
    if (getenv("VOLAND_GPU_COMPRESSION"))
      raster3d_set_gpu_compression(&emu.renderer, (uint32_t)strtoul(getenv("VOLAND_GPU_COMPRESSION"), NULL, 0));
    /* VOLAND_CPU_VERTICES=1: vertex programs on the CPU (the old path), to compare. */
    if (getenv("VOLAND_CPU_VERTICES")) emu.renderer.cpu_vertices = true;
    if (no_vertex_pull || getenv("VOLAND_NO_VERTEX_PULL")) emu.renderer.no_vertex_pull = true;
  }
  apply_log_level();
  const bool pc_profile = getenv("VOLAND_PC_PROFILE") != NULL;
  const uint64_t stats_from = getenv("VOLAND_STATS_FROM") ? strtoull(getenv("VOLAND_STATS_FROM"), NULL, 0) : 0;
  if (stats_from && getenv("VOLAND_PC_SAMPLES")) g_pc_samples = fopen(getenv("VOLAND_PC_SAMPLES"), "wb");
  /* VOLAND_PC_PROFILE_FROM=N: sample from slice N on (a later scene only). */
  const uint64_t pc_profile_from = getenv("VOLAND_PC_PROFILE_FROM") ? strtoull(getenv("VOLAND_PC_PROFILE_FROM"), NULL, 0) : 0;
  /* VOLAND_PROGRESS=N: a "slice N" line every N slices (long runs). */
  const uint64_t progress_every = getenv("VOLAND_PROGRESS") ? strtoull(getenv("VOLAND_PROGRESS"), NULL, 0) : 0;
  uint64_t watch_gpu_va = 0, watch_gpu_bytes = 0;
  bool watch_gpu_set = false;
  if (getenv("VOLAND_WATCH_GPU")) {
    char *end = NULL;
    watch_gpu_va = strtoull(getenv("VOLAND_WATCH_GPU"), &end, 0);
    watch_gpu_bytes = (end && *end == ':') ? strtoull(end + 1, NULL, 0) : 4096u;
  }
  uint64_t watch_guest_va = 0, watch_guest_bytes = 0;
  bool watch_guest_set = false;
  if (getenv("VOLAND_WATCH_GUEST")) {
    char *end = NULL;
    watch_guest_va = strtoull(getenv("VOLAND_WATCH_GUEST"), &end, 0);
    watch_guest_bytes = (end && *end == ':') ? strtoull(end + 1, NULL, 0) : 4096u;
  }
  /* VOLAND_TRACE_DRAWS=START:LENGTH logs every draw in that slice window. */
  uint64_t trace_start = UINT64_MAX, trace_length = 0;
  if (getenv("VOLAND_TRACE_DRAWS")) {
    char *end = NULL;
    trace_start = strtoull(getenv("VOLAND_TRACE_DRAWS"), &end, 0);
    trace_length = (end && *end == ':') ? strtoull(end + 1, NULL, 0) : 1u;
  }
  uint64_t measure_start_ns = 0, measure_ticks = 0, measure_presents = 0;
  const clock_t loop_start = clock();
  while (slices < max_slices && (status == EMULATOR_RUNNING || status == EMULATOR_IDLE) &&
         !(g_gpu_draws_to && g_gpu_presents >= g_gpu_draws_to) && !g_gpu_full &&
         !(stop_after && (uint64_t)(clock() - loop_start) >= stop_after * CLOCKS_PER_SEC)) {
    if (jit_fallbacks_from && slices == jit_fallbacks_from) jit_set_fallback_profile(true);
#ifndef _WIN32
    if (snapshot_dir && snapshot_at && slices == snapshot_at) {
      static Snapshot_Job job;
      memset(&job, 0, sizeof(job));
      job.max_slices = max_slices;
      job.trace_start = UINT64_MAX;
      job.host_cores = -1;
      job.poll_coalescing = -1;
      (void)emulator_set_host_cores(&emu, 0); /* fork() keeps no other thread */
      /* --gpu-async: drained and stopped here, started again in each job. */
      if (gpu_async) (void)emulator_set_gpu_async(&emu, false);
      snapshot_serve(snapshot_dir, &job); /* returns in a job's child */
      apply_log_level();
      gpu_thread_draws_from = emu.renderer.stats.draws;
      memset(&emu.renderer.gpu_stats, 0, sizeof(emu.renderer.gpu_stats)); /* the job's GPU summary covers the job */
      if (gpu_async && !emulator_set_gpu_async(&emu, true))
        fprintf(stderr, "voland-cli: snapshot job: the GPU thread did not start; GPU work runs synchronously\n");
#ifdef VOLAND_CLI_VIDEO
      video_vt_forked(); /* Apple frameworks cannot start in a forked child */
#endif
      raster3d_restart_workers_after_fork(&emu.renderer);
      if (job.host_cores >= 0) host_cores = (uint32_t)job.host_cores;
      if (job.poll_coalescing >= 0) emulator_set_poll_coalescing(&emu, job.poll_coalescing != 0);
      if (host_cores)
        fprintf(stderr, "voland-cli: %u host core(s) for guest threads\n", emulator_set_host_cores(&emu, host_cores));
      max_slices = job.max_slices;
      if (job.dump_every) dump_every = job.dump_every;
      if (job.frame_path[0]) frame_path = job.frame_path;
      if (job.dump_shaders[0]) {
        /* Every program the job uses, decoded again so each is dumped. */
        g_dump_shaders_dir = job.dump_shaders;
        emu.renderer.on_program_decoded = program_decoded;
        for (uint32_t i = 0; i < RASTER_PROGRAMS; i++) emu.renderer.programs[i].valid = false;
      }
      if (job.gpu_stream_path[0] && g_gpu_null) {
        /* GPU mode already (into /dev/null): record from here, everything
         * the consumer would hold created again, so the file replays alone. */
        gpu_stream_publish(&g_gpu_stream);
        gpu_stream_drain();
        fclose(g_gpu_file);
        g_gpu_file = fopen(job.gpu_stream_path, "wb");
        if (!g_gpu_file) _exit(EXIT_USAGE);
        g_gpu_null = false;
        g_gpu_bytes = g_gpu_records = g_gpu_presents = 0;
        raster3d_gpu_forget(&emu.renderer);
        gpu_stream_init(&g_gpu_stream, g_gpu_header, g_gpu_ring, CLI_GPU_RING_BYTES, gpu_stream_wait, NULL);
        raster3d_set_gpu(&emu.renderer, &g_gpu_stream);
        memset(&emu.renderer.gpu_stats, 0, sizeof(emu.renderer.gpu_stats));
      } else if (job.gpu_stream_path[0] && !g_gpu_file) {
        /* GPU mode from here: targets drawn before exist only in guest
         * memory, so the first frames may miss what was not redrawn. */
        g_gpu_file = fopen(job.gpu_stream_path, "wb");
        if (!g_gpu_file) _exit(EXIT_USAGE);
        gpu_stream_init(&g_gpu_stream, g_gpu_header, g_gpu_ring, CLI_GPU_RING_BYTES, gpu_stream_wait, NULL);
        raster3d_set_gpu(&emu.renderer, &g_gpu_stream);
        /* The summary then describes GPU mode only, not the software run before. */
        memset(&emu.renderer.gpu_stats, 0, sizeof(emu.renderer.gpu_stats));
      }
      if (job.trace_length) {
        trace_start = job.trace_start;
        trace_length = job.trace_length;
      }
      for (uint32_t k = 0; k < job.input_count && input_count < MAX_INPUT_EVENTS; k++) inputs[input_count++] = job.inputs[k];
      if (job.snapshot_at > slices) {
        static char nested_dir[sizeof(job.snapshot_dir)]; /* `job` is cleared before the next serve */
        memcpy(nested_dir, job.snapshot_dir, sizeof(nested_dir));
        snapshot_at = job.snapshot_at;
        snapshot_dir = nested_dir;
      }
    }
#endif
    if (savestate_to && slices == savestate_from && !savestate_replaying) {
      if (!cli_savestate_save(&emu, &savestate)) {
        fprintf(stderr, "voland-cli: save state at slice %llu failed\n", savestate_from);
        return EXIT_FRAME_MISMATCH;
      }
    }
    if (savestate_to && slices == savestate_to) {
      uint32_t w = 0, h = 0;
      const uint64_t hash = newest_frame_hash(&w, &h);
      if (!savestate_replaying) {
        savestate_hash = hash;
        savestate_ticks = emu.scheduler.ticks;
        savestate_svcs = emu.hle.svc_call_count;
        if (!cli_savestate_restore(&emu, &savestate)) {
          fprintf(stderr, "voland-cli: save state restore failed\n");
          return EXIT_FRAME_MISMATCH;
        }
        fprintf(stderr, "voland-cli: restored the slice-%llu state at slice %llu; replaying\n", savestate_from, savestate_to);
        slices = savestate_from;
        savestate_replaying = true;
        continue;
      }
      const bool same = hash == savestate_hash && emu.scheduler.ticks == savestate_ticks;
      fprintf(stderr, "voland-cli: save state check %s: frame %016llx vs %016llx, ticks %llu vs %llu, svcs %llu vs %llu\n",
              same ? "OK" : "MISMATCH", (unsigned long long)hash, (unsigned long long)savestate_hash,
              (unsigned long long)emu.scheduler.ticks, (unsigned long long)savestate_ticks,
              (unsigned long long)emu.hle.svc_call_count, (unsigned long long)savestate_svcs);
      if (!same) return EXIT_FRAME_MISMATCH;
      savestate_to = 0;
    }
    if (progress_every && slices % progress_every == 0) fprintf(stderr, "voland-cli: slice %llu\n", (unsigned long long)slices);
    if (play.file) {
      Play_Result todo;
      while ((todo = play_step(&play, emu.scheduler.ticks)) == PLAY_SHOT || todo == PLAY_SAVES || todo == PLAY_SKIP) {
        char detail[PLAY_DETAIL_BYTES];
        bool done = true;
        int at = 0;
        if (todo == PLAY_SHOT) {
          done = dump_frame(play_argument(&play));
        } else if (todo == PLAY_SAVES) {
          uint32_t written = 0;
          done = dump_saves(&emu, play_argument(&play), &written);
          at = snprintf(detail, sizeof(detail), ", %u files", written);
        } else {
          emulator_set_frame_skip(&emu, play.skip);
        }
        snprintf(detail + at, sizeof(detail) - (size_t)at, " (%.1f s, slice %llu)",
                 (double)emu.scheduler.ticks / (double)SCHEDULER_TIMER_HZ, (unsigned long long)slices);
        play_answer(&play, done, detail);
      }
      play_abandoned = todo == PLAY_ABANDONED;
      if (todo != PLAY_RUN) break;
      play_write_input(&play, (void *)(uintptr_t)layout_get()->input_region_base);
    } else apply_input(inputs, input_count, slices); /* player 1 is connected from the start, as on the web */
    emu.renderer.trace_draws = slices >= trace_start && slices - trace_start < trace_length;
    const uint64_t ticks_before = emu.scheduler.ticks, run_before = emu.scheduler.run_counter;
    if (free_from && slices == free_from) {
      emulator_set_free_running(&emu, true);
      fprintf(stderr, "voland-cli: free-running from slice %llu\n", (unsigned long long)slices);
    }
    emu.renderer.trace_compute = getenv("VOLAND_COMPUTE_TRACE") != NULL;
    if (measure_seconds && slices == measure_from) {
      for (uint32_t t = 0; t < SCHEDULER_MAX_THREADS; t++) measure_cycles[t] = emu.scheduler.threads[t].cycles_run;
      measure_start_ns = cli_now_ns();
      measure_ticks = emu.scheduler.ticks;
      measure_presents = emu.renderer.gpu_stats.presents;
    }
    /* Free-running: one call per 10 ms burst (each counts as a slice). */
    status = emu.free_running ? emulator_run_for(&emu, CLI_FREE_BURST_MS, budget) : emulator_run_slice(&emu, budget);
    if (measure_start_ns && cli_now_ns() - measure_start_ns >= measure_seconds * 1000000000ull) {
      const double secs = (double)(cli_now_ns() - measure_start_ns) / 1e9;
      fprintf(stderr, "voland-cli: measured %.1f s from slice %llu: %.0f virtual ticks/s, %.2f frames/s (%s)\n", secs,
              (unsigned long long)measure_from, (double)(emu.scheduler.ticks - measure_ticks) / secs,
              (double)(emu.renderer.gpu_stats.presents - measure_presents) / secs,
              emu.free_running ? "free-running" : "slices");
      /* Where guest time went: each thread's share of the cycles run. */
      uint64_t total = 0;
      for (uint32_t t = 0; t < SCHEDULER_MAX_THREADS; t++) total += emu.scheduler.threads[t].cycles_run - measure_cycles[t];
      for (uint32_t t = 0; t < SCHEDULER_MAX_THREADS && total; t++) {
        const Sched_Thread *th = &emu.scheduler.threads[t];
        const uint64_t ran = th->cycles_run - measure_cycles[t];
        if (ran * 100u < total) continue; /* under 1% */
        fprintf(stderr, "voland-cli:   thread %llu (prio %u, core %u): %.1f%% of %llu guest cycles\n",
                (unsigned long long)th->thread_id, th->thread.priority, th->thread.preferred_core, 100.0 * (double)ran / (double)total,
                (unsigned long long)total);
      }
      break;
    }
    if (pc_profile && slices >= pc_profile_from) pc_profile_sample(&emu);
    if (stats_from && slices >= stats_from) time_stats_sample(&emu, status, ticks_before, run_before, budget);
    else if (stats_from) memcpy(g_time_stats.last_svcs, emu.hle.svc_counts, sizeof(g_time_stats.last_svcs));
    {
      /* A software keyboard is up: answer it like a player would. */
      static Am_Text_Request request;
      if (emulator_text_request(&emu, &request)) {
        const char *answer = play.has_text ? play.text : swkbd_text ? swkbd_text : request.initial;
        fprintf(stderr, "voland-cli: software keyboard \"%s\" -> %s\n", request.header[0] ? request.header : request.guide,
                swkbd_cancel ? "(cancelled)" : answer);
        emulator_text_respond(&emu, answer, !swkbd_cancel);
      }
    }
    framebuffer_consume_all(); /* the CLI "displays" every frame at once */
    if (g_gpu_file && !gpu_thread_async(&emu.gpu_thread)) gpu_stream_drain(); /* else the GPU thread drains as it writes */
    if (watch_gpu_va && !watch_gpu_set) {
      uint64_t gva = 0, run = 0;
      VMM_Fault fault;
      const uint8_t *host = NULL;
      if (nvdrv_gpu_translate(&emu.nvdrv, watch_gpu_va, &gva, &run) &&
          (host = vmm_translate_inline(vmm_page_table_l1(emu.vmm), gva, VMM_PERM_R, &fault)) != NULL) {
        interp_set_read_watch((uint64_t)(uintptr_t)host, watch_gpu_bytes, watch_gpu_store, true);
        watch_gpu_set = true;
        fprintf(stderr, "voland-cli: watching stores to GPU %llx (guest %llx, %llu bytes) from slice %llu\n",
                (unsigned long long)watch_gpu_va, (unsigned long long)gva, (unsigned long long)watch_gpu_bytes,
                (unsigned long long)slices);
      }
    }
    /* VOLAND_WATCH_GUEST_FROM=TICKS: arm the guest watch only from then. */
    if (watch_guest_va && !watch_guest_set &&
        emu.scheduler.ticks >= (getenv("VOLAND_WATCH_GUEST_FROM") ? strtoull(getenv("VOLAND_WATCH_GUEST_FROM"), NULL, 0) : 0)) {
      g_watch_emu = &emu;
      VMM_Fault fault;
      const uint8_t *host = vmm_translate_inline(vmm_page_table_l1(emu.vmm), watch_guest_va, VMM_PERM_R, &fault);
      if (host) {
        interp_set_read_watch((uint64_t)(uintptr_t)host, watch_guest_bytes, watch_guest_access, true);
        watch_guest_set = true;
        fprintf(stderr, "voland-cli: watching guest %llx (%llu bytes) from slice %llu\n", (unsigned long long)watch_guest_va,
                (unsigned long long)watch_guest_bytes, (unsigned long long)slices);
      }
    }
    if (getenv("VOLAND_WATCH_TIME") && slices == strtoull(getenv("VOLAND_WATCH_TIME"), NULL, 0) &&
        emu.time.shared_memory) {
      const uint64_t host = layout_get()->guest_ram_base + emu.time.shared_memory->guest_pa;
      interp_set_read_watch(host, TIME_SHARED_MEMORY_BYTES, watch_read, false);
      fprintf(stderr, "voland-cli: watching the time shared memory from slice %llu\n", (unsigned long long)slices);
    }
    if (gpu_stats_from && slices == gpu_stats_from) {
      memset(&emu.renderer.gpu_stats, 0, sizeof(emu.renderer.gpu_stats));
      g_gpu_stream.bytes = g_gpu_stream.records = 0;
    }
    sound_meter_block(&g_sound, sound_block(&emu));
    audio_frames += drain_audio(wav); /* and plays (or discards) every sample */
    slices++;
    if (g_gpu_file && dump_every && slices % dump_every == 0) {
      /* GPU mode rasterises nothing CPU-side: name the present a replay
       * (replay-gpu-stream.mjs --at) captures for this slice instead. */
      fprintf(stderr, "voland-cli: gpu-stream slice %llu present %llu (%.2f s virtual)\n", (unsigned long long)slices,
              (unsigned long long)emu.renderer.gpu_stats.presents, (double)emu.scheduler.ticks / (double)SCHEDULER_TIMER_HZ);
    }
    if (frame_path && dump_every && slices % dump_every == 0) {
      char numbered[1024];
      snprintf(numbered, sizeof(numbered), "%s.%llu.ppm", frame_path, (unsigned long long)slices);
      (void)dump_frame(numbered);
      /* The frame count VOLAND_DUMP_SURFACES numbers frames by. */
      fprintf(stderr, "voland-cli: slice %llu frame %llu\n", (unsigned long long)slices, (unsigned long long)emu.renderer.texture_epoch);
    }
  }

  gpu_thread_drain(&emu.gpu_thread); /* the renderer's counters are complete */
  if (g_gpu_file) {
    gpu_stream_publish(&g_gpu_stream);
    gpu_stream_drain();
    fclose(g_gpu_file);
    const Raster3d_Gpu_Stats *gs = &emu.renderer.gpu_stats;
    fprintf(stderr,
            "voland-cli: GPU stream: %llu records (%llu MB); %llu draws, %llu triangles, %llu shaders, %llu untranslated "
            "draws, %llu texture uploads (%llu MB), %llu surfaces, %llu presents, %llu copies, %llu MB re-hashed; "
            "textures %llu MB on the GPU, %llu dropped over budget, %llu ASTC re-encoded as BC\n",
            (unsigned long long)g_gpu_records, (unsigned long long)(g_gpu_stream.bytes >> 20),
            (unsigned long long)gs->draws, (unsigned long long)gs->triangles, (unsigned long long)gs->shaders,
            (unsigned long long)gs->untranslated_draws, (unsigned long long)gs->texture_uploads,
            (unsigned long long)(gs->upload_bytes >> 20), (unsigned long long)gs->surfaces,
            (unsigned long long)gs->presents, (unsigned long long)gs->copies,
            (unsigned long long)(gs->hashed_bytes >> 20), (unsigned long long)(emu.renderer.gpu_texture_bytes >> 20),
            (unsigned long long)gs->texture_budget_drops, (unsigned long long)gs->textures_bc_encoded);
    fprintf(stderr,
            "voland-cli: GPU texture re-hash: %llu whole hashes; MB new %llu, unsampled %llu, sample changed %llu, "
            "periodic %llu, forced by writes %llu\n",
            (unsigned long long)gs->full_hashes, (unsigned long long)(gs->hashed_new >> 20),
            (unsigned long long)(gs->hashed_unsampled >> 20), (unsigned long long)(gs->hashed_changed >> 20),
            (unsigned long long)(gs->hashed_periodic >> 20), (unsigned long long)(gs->hashed_forced >> 20));
    fprintf(stderr, "voland-cli: GPU draw MB: data %llu, pulled vertex streams %llu, vertices %llu, indices %llu\n",
            (unsigned long long)(gs->draw_data_bytes >> 20), (unsigned long long)(gs->pulled_bytes >> 20),
            (unsigned long long)(gs->vertex_bytes >> 20), (unsigned long long)(gs->index_bytes >> 20));
    fprintf(stderr, "voland-cli: GPU probe runs %llu (bindless pixel programs), bulk triangles %llu of %llu\n",
            (unsigned long long)gs->probe_runs, (unsigned long long)gs->bulk_triangles,
            (unsigned long long)gs->triangles);
    fprintf(stderr, "voland-cli: GPU lock: %llu ioctls, %.2f s waiting for command processing\n",
            (unsigned long long)gpu_thread_lock_count(&emu.gpu_thread), (double)gpu_thread_lock_wait_ns(&emu.gpu_thread) / 1e9);
    fprintf(stderr, "voland-cli: GPU CPU-vertex draws: topology %llu, bindless %llu, globals %llu, small %llu, window %llu\n",
            (unsigned long long)gs->cpu_vs_topology, (unsigned long long)gs->cpu_vs_bindless,
            (unsigned long long)gs->cpu_vs_globals, (unsigned long long)gs->cpu_vs_small, (unsigned long long)gs->cpu_vs_window);
    fprintf(stderr, "voland-cli: GPU unpulled vertex inputs: %llu draws without a pull plan, %llu primitives too wide to pull\n",
            (unsigned long long)gs->unpulled_draws, (unsigned long long)gs->wide_primitives);
    fprintf(stderr, "voland-cli: GPU compute output read by draws: %llu vertex streams (%llu MB), %llu constant buffers\n",
            (unsigned long long)gs->compute_fed_streams, (unsigned long long)(gs->compute_fed_stream_bytes >> 20),
            (unsigned long long)gs->compute_fed_cbufs);
    const Gpu_Mirror_Stats *ms = gpu_mirror_stats();
    fprintf(stderr, "voland-cli: GPU compute: %llu dispatches on the GPU, %llu resident streams; mirrors %llu created, "
                    "pages %llu hashed, %llu uploaded, %llu taken, %llu returned\n",
            (unsigned long long)gs->gpu_dispatches, (unsigned long long)gs->resident_streams,
            (unsigned long long)ms->created, (unsigned long long)ms->pages_hashed, (unsigned long long)ms->pages_uploaded,
            (unsigned long long)ms->pages_taken, (unsigned long long)ms->pages_returned);
    fprintf(stderr, "voland-cli: stores-only draws: %llu on the GPU's mirrors, %llu shaded on the CPU\n",
            (unsigned long long)(emu.renderer.stats.stores_only_draws - gs->cpu_store_draws),
            (unsigned long long)gs->cpu_store_draws);
  }
  if (g_watch_count) {
    fprintf(stderr, "voland-cli: %llu time shared memory reads; the last ones (offset size bytes @ pc):\n",
            (unsigned long long)g_watch_count);
    const uint64_t first = g_watch_count > WATCH_RING ? g_watch_count - WATCH_RING : 0;
    for (uint64_t i = first; i < g_watch_count; i++) {
      const Watch_Read *w = &g_watch[i % WATCH_RING];
      const char *m = "?";
      uint64_t off = w->pc;
      for (uint32_t k = 0; k < emu.process.module_count; k++) {
        const Process_Module *mod = &emu.process.modules[k];
        if (w->pc >= mod->base_gva && w->pc < mod->base_gva + mod->image_size) {
          m = mod->name;
          off = w->pc - mod->base_gva;
        }
      }
      fprintf(stderr, "    +0x%03llx %u ", (unsigned long long)(w->address & 0xfffu), w->size);
      for (uint32_t b = 0; b < w->size; b++) fprintf(stderr, "%02x", w->data[b]);
      fprintf(stderr, " @ %s+0x%llx\n", m, (unsigned long long)off);
    }
  }
  if (pc_profile) pc_profile_print(&emu);
  if (stats_from) time_stats_print(&emu);
  if (g_pc_samples) fclose(g_pc_samples);
  if (getenv("VOLAND_DUMP_MODULES")) dump_modules(&emu, getenv("VOLAND_DUMP_MODULES"));
  uint32_t saves_written = 0;
  if (getenv("VOLAND_DUMP_SAVES")) (void)dump_saves(&emu, getenv("VOLAND_DUMP_SAVES"), &saves_written);
#ifdef __APPLE__
  {
    /* Host work, independent of machine load (a forked snapshot job counts
     * only its own): compare modes by instructions, not wall time. */
    struct rusage_info_v4 usage;
    struct rusage times;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&usage) == 0 && getrusage(RUSAGE_SELF, &times) == 0) {
      const double cpu = (double)(times.ru_utime.tv_sec + times.ru_stime.tv_sec) +
                         (double)(times.ru_utime.tv_usec + times.ru_stime.tv_usec) / 1e6;
      fprintf(stderr, "voland-cli: host %.3fe9 instructions, %.3fe9 cycles, %.1fs CPU\n",
              (double)usage.ri_instructions / 1e9, (double)usage.ri_cycles / 1e9, cpu);
    }
  }
#endif
  if (emu.parallel) {
    /* Parallelism: guest cycles over the per-slice busiest core's. */
    const Parallel_Stats ps = parallel_stats(emu.parallel);
    fprintf(stderr,
            "voland-cli: parallel: %llu slices, %llu guest cycles over a span of %llu (%.2fx), %.1f%% of slices on "
            "2+ cores\n",
            (unsigned long long)ps.slices, (unsigned long long)ps.cycles, (unsigned long long)ps.span,
            ps.span ? (double)ps.cycles / (double)ps.span : 0.0,
            ps.slices ? 100.0 * (double)ps.shared_slices / (double)ps.slices : 0.0);
    if (emu.scheduler.preemptions)
      fprintf(stderr, "voland-cli: parallel: %llu runs preempted by a better woken thread\n",
              (unsigned long long)emu.scheduler.preemptions);
  }
  if (emu.scheduler.preemptions_deferred)
    fprintf(stderr, "voland-cli: %llu preemptions deferred (preemption disabled in TLS)\n",
            (unsigned long long)emu.scheduler.preemptions_deferred);
  uint32_t width = 0, height = 0;
  const uint64_t frame_hash = newest_frame_hash(&width, &height);
  static const char *const k_status[] = {"running", "idle", "exited", "crashed", "deadlock", "not loaded"};
  fprintf(stderr, "voland-cli: %s after %llu slices, virtual time %llu ticks, %llu SVCs\n",
          k_status[status], (unsigned long long)slices, (unsigned long long)emu.scheduler.ticks,
          (unsigned long long)emu.hle.svc_call_count);
  if (report_path && !write_report(report_path, &emu, k_status[status], slices, audio_frames, gpu_stream_path != NULL))
    fprintf(stderr, "voland-cli: cannot write %s\n", report_path);
  if (width) fprintf(stderr, "voland-cli: frame %ux%u fnv1a64=%016llx\n", width, height, (unsigned long long)frame_hash);
  if (getenv("VOLAND_DUMP_THREADS")) emulator_dump_threads(&emu, true); /* every thread at the end, with backtraces */
  if (emu.nvdrv.captured_submissions || emu.nvdrv.uncaptured_submissions)
    fprintf(stderr, "voland-cli: async GPU: %llu submissions carried their commands (%llu MB), %llu ran in place, %llu latency waits\n",
            (unsigned long long)emu.nvdrv.captured_submissions, (unsigned long long)(emu.nvdrv.captured_bytes >> 20),
            (unsigned long long)emu.nvdrv.uncaptured_submissions, (unsigned long long)emu.nvdrv.stalls_for_latency);
  if (getenv("VOLAND_DUMP_GUEST")) { /* VOLAND_DUMP_GUEST=GVA:BYTES:FILE - guest memory at exit, raw */
    char *end = NULL;
    const uint64_t at = strtoull(getenv("VOLAND_DUMP_GUEST"), &end, 0);
    const uint64_t bytes = end && *end == ':' ? strtoull(end + 1, &end, 0) : 0;
    FILE *f = (end && *end == ':' && bytes) ? fopen(end + 1, "wb") : NULL;
    if (f) {
      static uint8_t chunk[4096];
      for (uint64_t off = 0; off < bytes; off += sizeof(chunk)) {
        const uint64_t n = bytes - off < sizeof(chunk) ? bytes - off : sizeof(chunk);
        if (!error_is_ok(vmm_read_block(emu.vmm, at + off, chunk, n))) memset(chunk, 0, n);
        fwrite(chunk, 1, (size_t)n, f);
      }
      fclose(f);
      fprintf(stderr, "voland-cli: dumped %llu bytes of guest %llx\n", (unsigned long long)bytes, (unsigned long long)at);
    }
  }
  if (getenv("VOLAND_PEEK")) { /* debugging a stall: a guest word, and the GPU thread's state */
    /* VOLAND_PEEK=ADDR[:BYTES][,ADDR[:BYTES]...] */
    const char *spec = getenv("VOLAND_PEEK");
    for (;;) {
    char *end = NULL;
    const uint64_t at = strtoull(spec, &end, 0);
    const uint64_t bytes = end && *end == ':' ? strtoull(end + 1, &end, 0) : 4u;
    uint32_t word = 0;
    const bool ok = error_is_ok(vmm_read32(emu.vmm, at, &word));
    fprintf(stderr, "voland-cli: peek 0x%llx = 0x%08x%s; gpu thread %s, busy %d, progress %u\n", (unsigned long long)at,
            word, ok ? "" : " (unmapped)", gpu_thread_async(&emu.gpu_thread) ? "async" : "sync",
            gpu_thread_busy(&emu.gpu_thread) ? 1 : 0, gpu_thread_progress(&emu.gpu_thread));
    for (uint64_t off = 0; bytes > 4u && off < bytes && off < 0x1000u; off += 16u) {
      uint32_t w[4] = {0, 0, 0, 0};
      for (uint32_t k = 0; k < 4u; k++) (void)vmm_read32(emu.vmm, at + off + 4u * k, &w[k]);
      fprintf(stderr, "  +%03llx %08x %08x %08x %08x\n", (unsigned long long)off, w[0], w[1], w[2], w[3]);
    }
    if (!end || *end != ',') break;
    spec = end + 1;
    }
  }
  /* Where every live guest thread is: module + offset, for stalls. */
  for (uint32_t i = 0; i < SCHEDULER_MAX_THREADS && emu.program_loaded; i++) {
    const Sched_Thread *th = &emu.scheduler.threads[i];
    if (th->state == THREAD_STATE_FREE || th->state == THREAD_STATE_DEAD || !th->thread.cpu_state) continue;
    const uint64_t pc = emu.cpu_backend->get_pc(th->thread.cpu_state);
    const char *module = "?";
    uint64_t offset = pc;
    for (uint32_t m = 0; m < emu.process.module_count; m++) {
      const Process_Module *mod = &emu.process.modules[m];
      if (pc >= mod->base_gva && pc < mod->base_gva + mod->image_size) {
        module = mod->name;
        offset = pc - mod->base_gva;
      }
    }
    static const char *const k_state[] = {"free", "created", "runnable", "waiting", "dead"};
    fprintf(stderr, "voland-cli: thread %llu (handle 0x%x) %s pc=%016llx (%s+0x%llx)\n", (unsigned long long)th->thread_id,
            th->handle,
            k_state[th->state], (unsigned long long)pc, module, (unsigned long long)offset);
    { /* nn::os's ThreadType from the TLS (32-bit: TLS+0x1FC; 64-bit: +0x1F8): its name */
      const bool narrow = !emu.process.npdm.is_64bit_instruction;
      uint64_t type = 0;
      if (error_is_ok(vmm_read_block(emu.vmm, th->thread.tls_gva + (narrow ? 0x1FCu : 0x1F8u), &type, narrow ? 4u : 8u)) && type) {
        char name[33] = {0};
        if (error_is_ok(vmm_read_block(emu.vmm, type + (narrow ? 0xC8u : 0x188u), name, 32)))
          fprintf(stderr, "    name \"%s\" priority %d core %d mask 0x%llx cycles %llu sp 0x%llx tls 0x%llx\n", name,
                  (int)th->thread.priority, (int)th->thread.preferred_core, (unsigned long long)th->core_mask,
                  (unsigned long long)th->cycles_run, (unsigned long long)emu.cpu_backend->get_sp(th->thread.cpu_state),
                  (unsigned long long)th->thread.tls_gva);
      }
    }
    if (th->state == THREAD_STATE_CREATED) { /* never started: its entry argument (nn::os: the ThreadType) */
      const CPU_Register_File *rf = emu.cpu_backend->get_register_file(th->thread.cpu_state);
      fprintf(stderr, "    entry argument 0x%llx, priority %d\n", (unsigned long long)rf->x[0], (int)th->thread.priority);
      uint8_t t[0x200];
      if (error_is_ok(vmm_read_block(emu.vmm, rf->x[0], t, sizeof(t)))) {
        for (uint32_t at = 0; at < sizeof(t); at++) { /* its strings: the thread's name among them */
          uint32_t n = 0;
          while (at + n < sizeof(t) && t[at + n] >= 0x20 && t[at + n] < 0x7f) n++;
          if (n >= 4) {
            fprintf(stderr, "      +0x%x \"%.*s\"\n", at, (int)n, (const char *)t + at);
            at += n;
          }
        }
      }
    }
    if (th->state == THREAD_STATE_WAITING) {
      uint32_t word = 0;
      (void)vmm_read32(emu.vmm, th->wait_address, &word);
      fprintf(stderr, "    wait kind %d, wake_at %llu, address 0x%llx (= 0x%x), handles", (int)th->wait,
              (unsigned long long)th->wake_at, (unsigned long long)th->wait_address, word);
      for (uint32_t h = 0; h < th->wait_handle_count && h < 4u; h++) {
        const Kernel_Object_Type type = handle_table_type_of(&emu.process.handles, th->wait_handles[h]);
        fprintf(stderr, " 0x%x(type %d)", th->wait_handles[h], (int)type);
      }
      fprintf(stderr, "\n");
    }
    if (getenv("VOLAND_BACKTRACE")) {
      /* AArch64 frame records: x29 -> {previous x29, return address}.
       * AArch32 (push {..., fp, lr}; add fp, sp, #n): r11 -> {previous
       * r11, return address}, 32-bit words. */
      const CPU_Register_File *rf = emu.cpu_backend->get_register_file(th->thread.cpu_state);
      const bool narrow_frames = !emu.process.npdm.is_64bit_instruction;
      if (narrow_frames) {
        fprintf(stderr, "    r0-r12:");
        for (uint32_t r = 0; r <= 12u; r++) fprintf(stderr, " %08llx", (unsigned long long)rf->x[r]);
        fprintf(stderr, "\n");
      } else if (emu.scheduler.process_crashed && pc == emu.scheduler.crash_pc) { /* the faulting thread */
        for (uint32_t r = 0; r <= 30u; r++) {
          fprintf(stderr, "%sx%u=%llx", r % 8u ? " " : "    ", r, (unsigned long long)rf->x[r]);
          if (r % 8u == 7u || r == 30u) fputc('\n', stderr);
        }
      }
      uint64_t fp = rf->x[narrow_frames ? 11 : 29], lr = rf->x[narrow_frames ? 14 : 30];
      for (uint32_t depth = 0; depth < 24u; depth++) {
        const char *m = "?";
        uint64_t off = lr;
        for (uint32_t k = 0; k < emu.process.module_count; k++) {
          const Process_Module *mod = &emu.process.modules[k];
          if (lr >= mod->base_gva && lr < mod->base_gva + mod->image_size) {
            m = mod->name;
            off = lr - mod->base_gva;
          }
        }
        fprintf(stderr, "    #%u %s+0x%llx\n", depth, m, (unsigned long long)off);
        uint64_t next_fp = 0, next_lr = 0;
        if (narrow_frames) {
          uint32_t f32 = 0, l32 = 0;
          if (!fp || !error_is_ok(vmm_read32(emu.vmm, fp, &f32)) || !error_is_ok(vmm_read32(emu.vmm, fp + 4u, &l32)))
            break;
          next_fp = f32;
          next_lr = l32;
        } else if (!fp || !error_is_ok(vmm_read64(emu.vmm, fp, &next_fp)) ||
                   !error_is_ok(vmm_read64(emu.vmm, fp + 8u, &next_lr))) {
          break;
        }
        fp = next_fp;
        lr = next_lr;
      }
    }
    if (getenv("VOLAND_EXCEPTION_SCAN")) il2cpp_exception_scan(&emu, th);
    if (getenv("VOLAND_DUMP_MODULE") && emu.process.module_count) {
      /* A module's whole image (VOLAND_DUMP_MODULE_INDEX, default 0), for
       * offline disassembly and symbolization. */
      FILE *f = fopen(getenv("VOLAND_DUMP_MODULE"), "wb");
      const char *which = getenv("VOLAND_DUMP_MODULE_INDEX");
      const uint32_t mi = which ? (uint32_t)atoi(which) : 0u;
      const Process_Module *mod = &emu.process.modules[mi < emu.process.module_count ? mi : 0u];
      for (uint64_t a = mod->base_gva; f && a < mod->base_gva + mod->image_size; a += 4) {
        uint32_t insn = 0;
        (void)vmm_read32(emu.vmm, a, &insn);
        fwrite(&insn, 4, 1, f);
      }
      if (f) fclose(f);
    }
    if (getenv("VOLAND_DUMP_REGS")) {
      const CPU_Register_File *rr = emu.cpu_backend->get_register_file(th->thread.cpu_state);
      for (uint32_t k = 0; k < 31u; k++)
        fprintf(stderr, "    x%-2u %016llx%s", k, (unsigned long long)rr->x[k], k % 4u == 3u ? "\n" : "");
      fprintf(stderr, "    sp  %016llx\n", (unsigned long long)rr->sp);
    }
    if (getenv("VOLAND_DUMP_PC")) {
      for (int64_t k = -12; k <= 4; k++) {
        uint32_t insn = 0;
        if (error_is_ok(vmm_read32(emu.vmm, pc + (uint64_t)(k * 4), &insn)))
          fprintf(stderr, "  %016llx: %08x\n", (unsigned long long)(pc + (uint64_t)(k * 4)), insn);
      }
    }
  }
  {
    const Raster3d_Stats *g = &emu.renderer.stats;
    if (g->draws || g->clears)
      fprintf(stderr,
              "voland-cli: gpu %llu clears, %llu draws (%llu skipped, %llu memory stores only), %llu triangles, %llu pixels, "
              "%llu shader faults, %llu unknown ops, %llu texture misses\n",
              (unsigned long long)g->clears, (unsigned long long)g->draws, (unsigned long long)g->skipped_draws,
              (unsigned long long)g->stores_only_draws, (unsigned long long)g->triangles, (unsigned long long)g->pixels, (unsigned long long)g->shader_faults,
              (unsigned long long)g->unknown_ops, (unsigned long long)g->texture_misses);
    if (g->stream_out_vertices)
      fprintf(stderr, "voland-cli: stream output: %llu vertices written to transform feedback buffers\n",
              (unsigned long long)g->stream_out_vertices);
    if (gpu_thread_async(&emu.gpu_thread)) { /* --gpu-async: what the GPU thread's command processing cost */
      const uint64_t draws = g->draws - gpu_thread_draws_from;
      fprintf(stderr, "voland-cli: gpu thread ran %.3f s for %llu draws (%.2f us a draw)\n",
              (double)gpu_thread_run_ns(&emu.gpu_thread) / 1e9, (unsigned long long)draws,
              draws ? (double)gpu_thread_run_ns(&emu.gpu_thread) / 1e3 / (double)draws : 0.0);
    }
    if (emu.nvdrv.mm_video.frames)
      fprintf(stderr, "voland-cli: video %llu pictures decoded, %llu VIC conversions\n",
              (unsigned long long)emu.nvdrv.mm_video.frames, (unsigned long long)emu.nvdrv.mm_video.conversions);
    if (g->compute_dispatches)
      fprintf(stderr, "voland-cli: compute %llu dispatches, %llu threads, %llu faulted, %llu memoized\n",
              (unsigned long long)g->compute_dispatches, (unsigned long long)g->compute_threads,
              (unsigned long long)g->compute_faults, (unsigned long long)g->compute_memo_hits);
  }
  if (backend == &CPU_BACKEND_JIT) {
    const Jit_Stats *j = jit_stats();
    fprintf(stderr,
            "voland-cli: jit %llu regions compiled (%llu blocks; %llu failed, %llu evicted (%llu over the live cap), %llu KB of modules), "
            "%llu compiled / %llu interpreted block runs, %llu code generations (%llu blocks kept, %llu stale)\n",
            (unsigned long long)j->blocks_compiled, (unsigned long long)j->region_blocks,
            (unsigned long long)j->compile_failures,
            (unsigned long long)j->evictions, (unsigned long long)j->trimmed, (unsigned long long)(j->module_bytes / 1024u),
            (unsigned long long)j->block_entries, (unsigned long long)j->interpreted_blocks,
            (unsigned long long)j->generations, (unsigned long long)j->revalidations, (unsigned long long)j->stale);
    fprintf(stderr, "voland-cli: jit time: codegen %.2f s, synchronous installs %.2f s (%llu)\n", (double)j->codegen_ns / 1e9,
            (double)j->sync_install_ns / 1e9, (unsigned long long)j->sync_installs);
    fprintf(stderr,
            "voland-cli: jit %llu direct SIMD&FP calls; interpreter fallbacks: %llu SIMD&FP, %llu SIMD&FP memory, "
            "%llu exclusive/acquire-release, %llu other memory, %llu system, %llu other\n",
            (unsigned long long)j->direct_simd, (unsigned long long)j->helper_simd_fp, (unsigned long long)j->helper_memory_simd,
            (unsigned long long)j->helper_memory_exclusive, (unsigned long long)j->helper_memory,
            (unsigned long long)j->helper_system, (unsigned long long)j->helper_other);
    fprintf(stderr, "voland-cli: jit SIMD&FP direct calls with FPCR != 0: %llu (last FPCR %llx), IXC clear: %llu\n",
            (unsigned long long)j->simd_fpcr_nonzero, (unsigned long long)j->last_fpcr,
            (unsigned long long)j->simd_ixc_clear);
    if (jit_fallbacks) jit_print_fallback_profile(60);
    if (jit_hot_top) jit_print_hot_regions(jit_hot_top);
  }
  if (wav) {
    write_wav_header(wav, audio_frames);
    fclose(wav);
    fprintf(stderr, "voland-cli: audio %llu frames (%.2fs) -> %s\n", (unsigned long long)audio_frames,
            (double)audio_frames / AUDIO_RING_SAMPLE_RATE, audio_path);
  }
#ifdef VOLAND_CLI_VIDEO
  video_vt_report();
#endif
  if (svc_stats) {
    fprintf(stderr, "voland-cli: %llu lone yields slept to the next wake, %llu polling yields, %llu coalesced poll sleeps\n",
            (unsigned long long)emu.scheduler.lone_yields, (unsigned long long)emu.scheduler.polling_yields,
            (unsigned long long)emu.scheduler.coalesced_polls);
    for (uint32_t i = 0; i < HLE_SVC_COUNT; i++) {
      if (emu.hle.svc_counts[i]) fprintf(stderr, "voland-cli: svc 0x%02x x %llu\n", i, (unsigned long long)emu.hle.svc_counts[i]);
    }
  }
  if (frame_path && !dump_frame(frame_path)) fprintf(stderr, "voland-cli: no frame to dump to %s\n", frame_path);
  if (status == EMULATOR_CRASHED) {
    fprintf(stderr, "voland-cli: crashed at pc=0x%010llx\n", (unsigned long long)emu.scheduler.crash_pc);
  }
  emulator_destroy(&emu);
  fclose(file);

  if (expect_output && !strstr(g_output, expect_output)) {
    fprintf(stderr, "voland-cli: expected output not seen: %s\n", expect_output);
    return EXIT_OUTPUT_MISMATCH;
  }
  if (expect_hash && (!width || strtoull(expect_hash, NULL, 16) != frame_hash)) {
    fprintf(stderr, "voland-cli: frame hash %016llx != expected %s\n", (unsigned long long)frame_hash, expect_hash);
    return EXIT_FRAME_MISMATCH;
  }
  if (play_abandoned) return EXIT_PLAY_ABANDONED;
  switch (status) {
  case EMULATOR_EXITED: return EXIT_EXITED;
  case EMULATOR_CRASHED: return EXIT_CRASHED;
  case EMULATOR_DEADLOCK: return EXIT_DEADLOCK;
  default: return EXIT_SLICE_LIMIT;
  }
}

/* ------------------------------------------------------------------ */
/* verify-dump                                                         */
/* ------------------------------------------------------------------ */

static uint64_t fingerprint(const Byte_Source *source) {
  static uint8_t chunk[FINGERPRINT_CHUNK];
  uint64_t hash = FNV_OFFSET;
  for (uint64_t offset = 0; offset < source->size; offset += FINGERPRINT_CHUNK) {
    const uint64_t n = source->size - offset < FINGERPRINT_CHUNK ? source->size - offset : FINGERPRINT_CHUNK;
    if (!error_is_ok(byte_source_read(source, offset, chunk, n))) return 0;
    hash = fnv1a(hash, chunk, (size_t)n);
  }
  return hash;
}

static int verify_dump(const char *path) {
  FILE *file = NULL;
  Byte_Source source;
  if (!open_source(path, &file, &source)) return EXIT_LOAD_FAILED;
  if (!error_is_ok(layout_create())) {
    fclose(file);
    return EXIT_LOAD_FAILED;
  }
  int code = EXIT_EXITED;
  printf("file:        %s (%llu bytes)\n", path, (unsigned long long)source.size);
  NSO nro;
  NCA_File nca;
  if (error_is_ok(nro_open(&source, &nro))) {
    printf("type:        homebrew NRO\n");
    printf("image:       %llu bytes (.text %u, .rodata %u, .data %u, .bss %u)\n",
           (unsigned long long)nro.image_size, nro.segments[0].memory_size, nro.segments[1].memory_size,
           nro.segments[2].memory_size, nro.bss_size);
  } else {
    const Error err = nca_open(&source, &nca);
    if (!error_is_ok(err)) {
      printf("type:        unusable (%s)\n", err.message ? err.message : "unknown error");
      code = EXIT_LOAD_FAILED;
    } else {
      static const char *const k_types[] = {"Program", "Meta", "Control", "Manual", "Data", "PublicData"};
      const unsigned type = (unsigned)nca.header.content_type;
      printf("type:        decrypted NCA, %s content\n", type < 6 ? k_types[type] : "unknown");
      printf("program id:  %016llX\n", (unsigned long long)nca.header.program_id);
      for (uint32_t i = 0; i < NCA_SECTION_COUNT; i++) {
        if (!nca.header.sections[i].present) continue;
        const Error probe = nca_probe_section(&nca, i);
        printf("section %u:   %s, %llu bytes, %s\n", i, nca.header.sections[i].fs_type == NCA_FS_ROMFS ? "RomFS" : "PFS0",
               (unsigned long long)nca.header.sections[i].size,
               error_is_ok(probe) ? "plaintext" : (probe.message ? probe.message : "unreadable"));
        if (!error_is_ok(probe)) code = EXIT_LOAD_FAILED;
      }
    }
  }
  printf("fingerprint: fnv1a64=%016llx\n", (unsigned long long)fingerprint(&source));
  fclose(file);
  layout_destroy();
  return code;
}

static void usage(void) {
  fprintf(stderr,
          "usage: voland-cli run <file.nca|file.nro> [options]\n"
          "  running:   --backend interpreter|jit|noop  --budget N  --max-slices N\n"
          "             --host-cores N [--pin-ideal-cores]  --cpu-speed PERCENT  --sdmc DIR  --mods DIR  --restore-save FILE.vsave\n"
          "             --play FILE\n"
          "             --input SLICE:BUTTONS_HEX:SLICES (repeatable; hold buttons)\n"
          "             --swkbd TEXT | --swkbd-cancel  --font FILE.ttf\n"
          "  output:    --dump-frame FILE.ppm [--dump-frames-every N]  --dump-audio FILE\n"
          "             --gpu-stream FILE (GPU records; /dev/null renders nothing)\n"
          "             --snapshot-at SLICE --snapshot-dir DIR  --frame-skip N\n"
          "             --dump-shaders DIR  --dump-wgsl DIR (each decoded program)\n"
          "             --no-vertex-pull (GPU vertex stages take CPU-decoded inputs)\n"
          "             --gpu-async (GPU work on its own thread, beside the guest; not deterministic)\n"
          "             --no-gpu-compute (compute dispatches stay on the CPU)\n"
          "             --gpu-stats-from SLICE (GPU counters from that slice on)\n"
          "  checking:  --report FILE  --stop-after SECONDS  --no-host-video\n"
          "             --test-card  --expect-output TEXT  --expect-frame-hash HEX\n"
          "             --svc-stats  --measure-from SLICE [--measure-seconds S]\n"
          "             --savestate-check N:M (save at N, run to M, restore, re-run: same frame?)\n"
          "       voland-cli verify-dump <file>\n"
          "       voland-cli romfs <file.nca> [SUBSTRING [OUTDIR]]\n");
}


/* VOLAND_TRACE_CALLS="module+0xoff,...": log calls to those addresses
 * (x0-x3, the caller) - diagnostics for titles without symbols. */
static Emulator *g_trace_emu;
static void trace_hook(CPU_State *state, uint64_t target, uint64_t return_address, bool returning) {
  const CPU_Register_File *r = g_trace_emu->cpu_backend->get_register_file(state);
  if (returning) {
    fprintf(stderr, "[trace] return 0x%llx to 0x%llx: x0 %llx\n", (unsigned long long)target,
            (unsigned long long)return_address, (unsigned long long)r->x[0]);
    return;
  }
  const Sched_Thread *self = scheduler_current(&g_trace_emu->scheduler);
  fprintf(stderr, "[trace] call 0x%llx from 0x%llx: x0 %llx x1 %llx x2 %llx x3 %llx (h%x, tick %llu)\n",
          (unsigned long long)target, (unsigned long long)return_address, (unsigned long long)r->x[0],
          (unsigned long long)r->x[1], (unsigned long long)r->x[2], (unsigned long long)r->x[3], self ? self->handle : 0u,
          (unsigned long long)g_trace_emu->scheduler.ticks);
  /* VOLAND_TRACE_MATCH_X1=OFF:VALUE + VOLAND_TRACE_DUMP_MEM=GVA:BYTES:FILE:
   * at a call whose x1 struct holds u32 VALUE at OFF, dump guest memory
   * (the last such call wins) - diff a job's inputs between two runs. */
  const char *match = getenv("VOLAND_TRACE_MATCH_X1"), *mem = getenv("VOLAND_TRACE_DUMP_MEM");
  if (match && mem) {
    char *end = NULL;
    const uint64_t off = strtoull(match, &end, 0);
    const uint32_t want = end && *end == ':' ? (uint32_t)strtoul(end + 1, NULL, 0) : 0u;
    uint32_t got = 0;
    if (error_is_ok(vmm_read32(g_trace_emu->vmm, r->x[1] + off, &got)) && got == want) {
      const uint64_t at = strtoull(mem, &end, 0);
      const uint64_t bytes = end && *end == ':' ? strtoull(end + 1, &end, 0) : 0;
      FILE *f = end && *end == ':' ? fopen(end + 1, "wb") : NULL;
      for (uint64_t o = 0; f && o < bytes; o += 4096u) {
        uint8_t page[4096];
        if (!error_is_ok(vmm_read_block(g_trace_emu->vmm, at + o, page, sizeof(page)))) memset(page, 0xEE, sizeof(page));
        fwrite(page, 1, sizeof(page), f);
      }
      if (f) fclose(f);
      fprintf(stderr, "[trace] dumped %llx+%llx at tick %llu\n", (unsigned long long)at, (unsigned long long)bytes,
              (unsigned long long)g_trace_emu->scheduler.ticks);
    }
  }
  const char *dump = getenv("VOLAND_TRACE_DUMP_X1");
  if (dump) {
    uint8_t bytes[0x80];
    if (error_is_ok(vmm_read_block(g_trace_emu->vmm, r->x[1], bytes, sizeof(bytes)))) {
      for (uint32_t i = 0; i < sizeof(bytes); i += 16) {
        fprintf(stderr, "    +%02x", i);
        for (uint32_t j = 0; j < 16; j += 4) {
          uint32_t w;
          memcpy(&w, bytes + i + j, 4);
          fprintf(stderr, " %08x", w);
        }
        fprintf(stderr, "\n");
      }
    }
  }
}

static void setup_call_trace(Emulator *emu) {
  const char *spec = getenv("VOLAND_TRACE_CALLS");
  if (!spec || !emu->program_loaded) return;
  uint64_t targets[INTERP_TRACE_MAX];
  uint32_t count = 0;
  char buf[512];
  snprintf(buf, sizeof(buf), "%s", spec);
  for (char *tok = strtok(buf, ","); tok && count < INTERP_TRACE_MAX; tok = strtok(NULL, ",")) {
    char *plus = strchr(tok, '+');
    if (!plus) continue;
    *plus = '\0';
    const uint64_t off = strtoull(plus + 1, NULL, 0);
    for (uint32_t m = 0; m < emu->process.module_count; m++)
      if (strcmp(emu->process.modules[m].name, tok) == 0) targets[count++] = emu->process.modules[m].base_gva + off;
  }
  g_trace_emu = emu;
  interp_set_call_trace(targets, count, trace_hook);
}

/* ------------------------------------------------------------------ */
/* romfs                                                               */
/* ------------------------------------------------------------------ */

#define ROMFS_ARENA_BYTES ((size_t)80 * 1024 * 1024)
#define ROMFS_COPY_CHUNK ((uint64_t)1 << 20)

static uint32_t romfs_walk(const RomFS *fs, uint32_t dir_offset, char *path, size_t length, const char *filter,
                           const char *out_dir) {
  static uint8_t chunk[ROMFS_COPY_CHUNK];
  RomFS_Dir_Entry dir;
  uint32_t matches = 0;
  if (!error_is_ok(romfs_dir_entry(fs, dir_offset, &dir))) return 0;
  for (uint32_t f = dir.first_child_file; f != ROMFS_NO_ENTRY;) {
    RomFS_File_Entry file;
    if (!error_is_ok(romfs_file_entry(fs, f, &file))) break;
    const int n = snprintf(path + length, ROMFS_MAX_PATH_BYTES - length, "/%.*s", (int)file.name_length, file.name);
    if (n > 0 && (!filter || strstr(path, filter))) {
      printf("%12llu  %s  @0x%llx\n", (unsigned long long)file.data_size, path, (unsigned long long)file.data_offset);
      matches++;
      if (out_dir) {
        char target[2048];
        snprintf(target, sizeof(target), "%s/%.*s", out_dir, (int)file.name_length, file.name);
        FILE *out = fopen(target, "wb");
        for (uint64_t at = 0; out && at < file.data_size; at += ROMFS_COPY_CHUNK) {
          const uint64_t size = file.data_size - at < ROMFS_COPY_CHUNK ? file.data_size - at : ROMFS_COPY_CHUNK;
          if (!error_is_ok(romfs_read_file(fs, &file, at, chunk, size))) break;
          fwrite(chunk, 1, (size_t)size, out);
        }
        if (out) fclose(out);
      }
    }
    path[length] = 0;
    f = file.next_sibling;
  }
  for (uint32_t d = dir.first_child_dir; d != ROMFS_NO_ENTRY;) {
    RomFS_Dir_Entry child;
    if (!error_is_ok(romfs_dir_entry(fs, d, &child))) break;
    const int n = snprintf(path + length, ROMFS_MAX_PATH_BYTES - length, "/%.*s", (int)child.name_length, child.name);
    if (n > 0) matches += romfs_walk(fs, d, path, length + (size_t)n, filter, out_dir);
    path[length] = 0;
    d = child.next_sibling;
  }
  return matches;
}

static int romfs_command(int argc, char **argv) {
  FILE *file = NULL;
  Byte_Source source;
  if (!open_source(argv[0], &file, &source)) return EXIT_LOAD_FAILED;
  static Emulator emu;
  /* --mods DIR (last two arguments): list / extract the layered RomFS. */
  const char *mods_dir = NULL;
  if (argc >= 3 && !strcmp(argv[argc - 2], "--mods")) {
    mods_dir = argv[argc - 1];
    argc -= 2;
  }
  if (!error_is_ok(emulator_create(&emu))) return EXIT_LOAD_FAILED;
  if (mods_dir) load_mods(&emu, mods_dir);
  /* A program's RomFS, or else a data NCA's (system data such as MiiModel). */
  const Byte_Source *romfs = NULL;
  static NCA_File data_nca;
  int section = -1;
  if (error_is_ok(emulator_load(&emu, &source, 0)) && emu.romfs) {
    romfs = emu.romfs;
  } else if (error_is_ok(nca_open(&source, &data_nca)) && (section = nca_find_section(&data_nca, NCA_FS_ROMFS)) >= 0 &&
             error_is_ok(nca_probe_section(&data_nca, (uint32_t)section))) {
    romfs = nca_section_source(&data_nca, (uint32_t)section);
  }
  if (!romfs) {
    fprintf(stderr, "voland-cli: %s: no RomFS\n", argv[0]);
    return EXIT_LOAD_FAILED;
  }
  Arena arena;
  RomFS fs;
  if (!arena_create(&arena, ROMFS_ARENA_BYTES) || !error_is_ok(romfs_open(romfs, &arena, &fs))) {
    fprintf(stderr, "voland-cli: RomFS unreadable\n");
    return EXIT_LOAD_FAILED;
  }
  static char path[ROMFS_MAX_PATH_BYTES + 1];
  const uint32_t matches = romfs_walk(&fs, ROMFS_ROOT_DIR_OFFSET, path, 0, argc > 1 ? argv[1] : NULL,
                                      argc > 2 ? argv[2] : NULL);
  fprintf(stderr, "voland-cli: %u file(s)\n", matches);
  return 0;
}

int main(int argc, char **argv) {
  if (argc >= 3 && !strcmp(argv[1], "romfs")) return romfs_command(argc - 2, argv + 2);
  if (argc >= 3 && !strcmp(argv[1], "run")) return run(argc - 2, argv + 2);
  if (argc == 3 && !strcmp(argv[1], "verify-dump")) return verify_dump(argv[2]);
  usage();
  return EXIT_USAGE;
}

/**
 * GPU stream (§13): the CPU worker's records for the GPU worker's WebGPU
 * renderer. A single-producer / single-consumer byte ring in linear memory;
 * a header in the layout's gpu_ring region tells the GPU worker where the
 * ring is. Records carry their data inline (textures arrive in row chunks),
 * so nothing the producer hands over has to outlive the call that wrote it.
 *
 *   Header (LAYOUT gpu_ring_base, little-endian):
 *     +0  u32 magic GPU_STREAM_MAGIC     +4  u32 version GPU_STREAM_VERSION
 *     +8  u64 ring base (linear-memory offset)   +16 u64 ring capacity (bytes)
 *     +24 u64 write position (monotonic bytes; published after the records)
 *     +32 u64 read position (monotonic; advanced by the consumer)
 *     +40 i32 write signal (bumped + notified on publish: the consumer waits on it)
 *     +44 i32 read signal (bumped + notified by the consumer: a full producer waits on it)
 *     +48 u32 presents (PRESENT records written so far; read by the frame-rate meter)
 *     +52 i32 readback signal (version 20: the last GPU_REC_READBACK sequence the
 *         consumer answered; stored + notified by it)
 *     +56 u32 consumer features (GPU_CONSUMER_*: set by the consumer when it attaches)
 *   Record: u32 type, u32 size (header included, a multiple of 8), payload.
 *   A record never straddles the ring's end: the producer pads to it with
 *   GPU_REC_PAD and continues at offset 0.
 *
 * The record types and payloads are in gpu_records.h, mirrored by
 * platform/web/workers/gpu-records.ts (docs/GPU_COMMAND_STREAM.md).
 */
#ifndef SWITCH_GPU_GPU_STREAM_H
#define SWITCH_GPU_GPU_STREAM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define GPU_STREAM_MAGIC 0x55504756u /* "VGPU" */
#define GPU_STREAM_VERSION 32u
#define GPU_STREAM_HEADER_BYTES 64u
#define GPU_STREAM_RECORD_HEADER_BYTES 8u
#define GPU_STREAM_ALIGN 8u
#define GPU_STREAM_RING_OFFSET 64u /* where the ring starts when it shares a region with its header */

#define GPU_STREAM_OFF_MAGIC 0u
#define GPU_STREAM_OFF_VERSION 4u
#define GPU_STREAM_OFF_RING_BASE 8u
#define GPU_STREAM_OFF_CAPACITY 16u
#define GPU_STREAM_OFF_WRITE 24u
#define GPU_STREAM_OFF_READ 32u
#define GPU_STREAM_OFF_WRITE_SIGNAL 40u
#define GPU_STREAM_OFF_READ_SIGNAL 44u
#define GPU_STREAM_OFF_PRESENTS 48u /* u32: PRESENT records written (the platform's frame-rate meter) */
#define GPU_STREAM_OFF_READBACK_SIGNAL 52u /* i32: the last readback sequence answered */
#define GPU_STREAM_OFF_CONSUMER 56u        /* u32: GPU_CONSUMER_* */

/* Consumer features. READBACK: it answers GPU_REC_READBACK (a native run
 * writing the stream to a file has no consumer, and must not wait for one). */
#define GPU_CONSUMER_READBACK 1u
/* ... and those with GPU_READBACK_LATER, without the producer waiting. */
#define GPU_CONSUMER_READBACK_LATER 2u

#define GPU_REC_PAD 0u /* skip to the ring's start */

/* Waits until *word != expected (or a short timeout); returns when it may
 * have changed. The web build blocks with memory.atomic.wait32; elsewhere
 * a test can install its own (e.g. drain the ring itself). */
/* Diagnostics: bytes per record type (GPU_REC_*), higher types in the last. */
#define GPU_STREAM_TYPE_STATS 16u

typedef void (*Gpu_Stream_Wait)(void *user, volatile int32_t *word, int32_t expected);

typedef struct Gpu_Stream {
  uint8_t *header;          /* GPU_STREAM_HEADER_BYTES */
  uint8_t *ring;
  uint64_t capacity;        /* a multiple of GPU_STREAM_ALIGN */
  uint64_t write;           /* local write position (published by gpu_stream_publish) */
  uint64_t record_start;    /* the open record's position */
  uint64_t published;       /* the write position last made visible */
  bool open;
  Gpu_Stream_Wait wait;
  void *wait_user;
  uint64_t records;         /* diagnostics */
  uint64_t bytes;
  uint64_t type_bytes[GPU_STREAM_TYPE_STATS];
  uint64_t stalls;          /* times the producer waited for room */
} Gpu_Stream;

/* Lays out the header at `header` for a ring at `ring` of `capacity`
 * bytes (rounded down to GPU_STREAM_ALIGN). */
void gpu_stream_init(Gpu_Stream *s, uint8_t *header, uint8_t *ring, uint64_t capacity, Gpu_Stream_Wait wait,
                     void *wait_user);

/* Largest payload one record can carry. */
uint64_t gpu_stream_max_payload(const Gpu_Stream *s);

/* Opens a record of `payload_bytes` (<= gpu_stream_max_payload) and
 * returns where to write the payload; waits for room. */
uint8_t *gpu_stream_begin(Gpu_Stream *s, uint32_t type, uint32_t payload_bytes);

/* Closes the open record (not yet visible to the consumer). */
void gpu_stream_end(Gpu_Stream *s);

/* Makes every closed record visible and wakes the consumer. */
void gpu_stream_publish(Gpu_Stream *s);

/* A whole record from a buffer: begin, copy, end. */
void gpu_stream_write(Gpu_Stream *s, uint32_t type, const void *payload, uint32_t payload_bytes);

/* Whether the attached consumer offers GPU_CONSUMER_* `feature`. */
bool gpu_stream_consumer_has(const Gpu_Stream *s, uint32_t feature);

/* How long the consumer has read nothing, for a producer waiting on it. */
typedef struct Gpu_Stream_Patience {
  uint64_t read;  /* its read position at the last look */
  uint32_t waits; /* waits since that last moved */
} Gpu_Stream_Patience;

/* Waits (the wait function's, ~20 ms each on the web) without the consumer
 * reading a record, after which it is taken to be gone: ~10 s. A slow one is
 * not: Tears of the Kingdom's weapon menu, opened for the first time, held
 * the GPU worker 4.7 s in one frame's pipelines. */
#define GPU_STREAM_GONE_WAITS 500u

/* Called before each wait, from a zeroed `patience`: false once the consumer
 * is taken to be gone, or there is no wait function. */
bool gpu_stream_patient(const Gpu_Stream *s, Gpu_Stream_Patience *patience);

/* Publishes, then waits until the consumer has answered the readback
 * record numbered `sequence`: true, or false when it is gone. */
bool gpu_stream_wait_readback(Gpu_Stream *s, int32_t sequence);

/* Consumer side (tests; the GPU worker reimplements it in TypeScript):
 * the next published record, or false. Advances past PAD records. */
typedef struct Gpu_Stream_Record {
  uint32_t type;
  uint32_t payload_bytes;
  const uint8_t *payload;
} Gpu_Stream_Record;
bool gpu_stream_read(const uint8_t *header, Gpu_Stream_Record *out);
/* Consumes the record returned by the last gpu_stream_read. */
void gpu_stream_consume(uint8_t *header, const Gpu_Stream_Record *record);

#endif /* SWITCH_GPU_GPU_STREAM_H */

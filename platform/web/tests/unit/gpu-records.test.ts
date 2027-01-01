/**
 * Draw records (bindings/gpu-records.ts): parseDrawInto fills the
 * executor's reused scratch with what parseDraw returns, and a later
 * record with fewer targets does not keep the earlier one's.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  DRAW_BYTES, DRAW_SHADER_AT, DRAW_VS_SHADER_AT, createDrawScratch, parseDraw, parseDrawInto,
} from "../../bindings/gpu-records.ts";

/** A draw record whose every word is distinct (word i = i * 7 + seed), with `targets` targets. */
function record(targets: number, seed: number): DataView {
  const v = new DataView(new ArrayBuffer(DRAW_BYTES));
  for (let at = 0; at + 4 <= DRAW_BYTES; at += 4) v.setUint32(at, (at / 4) * 7 + seed, true);
  v.setUint32(4, targets, true);
  return v;
}

test("parseDrawInto gives what parseDraw does", () => {
  const scratch = createDrawScratch();
  for (const [targets, seed] of [[3, 1], [1, 2], [8, 3], [0, 4]] as const) {
    const v = record(targets, seed);
    assert.deepEqual(parseDrawInto(v, scratch), parseDraw(v));
  }
});

test("parseDrawInto reuses one object and its target arrays", () => {
  const scratch = createDrawScratch();
  const first = parseDrawInto(record(2, 5), scratch);
  const firstTargets = first.targets;
  const second = parseDrawInto(record(2, 9), scratch);
  assert.equal(second, first);
  assert.equal(second.targets, firstTargets);
  assert.equal(second.targets.length, 2);
});

test("a draw names its shaders where DRAW_SHADER_AT and DRAW_VS_SHADER_AT say", () => {
  const v = record(3, 11);
  const d = parseDraw(v);
  assert.equal(v.getUint32(DRAW_SHADER_AT, true), d.shaderId);
  assert.equal(v.getUint32(DRAW_VS_SHADER_AT, true), d.vsShaderId);
  assert.notEqual(d.shaderId, d.vsShaderId);
});

test("a draw's instances are the upper half of its flags, plus one", () => {
  const v = record(1, 0);
  const at = parseDraw(v).flags; /* find the flags word: every word is distinct */
  const word = Array.from({ length: DRAW_BYTES / 4 }, (_, i) => i).find((i) => i !== 1 && v.getUint32(i * 4, true) === at);
  assert.ok(word !== undefined);
  for (const [flags, instances] of [[1, 1], [0x0003_0001, 4], [0xffff_0001, 65536]] as const) {
    v.setUint32(word * 4, flags, true);
    assert.equal(parseDraw(v).instances, instances);
    assert.equal(parseDrawInto(v, createDrawScratch()).instances, instances);
  }
});

/* The TS bindings were a version behind the C headers once (17 against
 * 18): the version and the draw flags are read from both and compared. */
test("the stream version and draw flags match the C headers", async () => {
  const { readFile } = await import("node:fs/promises");
  const records = await import("../../bindings/gpu-records.ts");
  const root = new URL("../../../../core/gpu/", import.meta.url);
  const text = (await readFile(new URL("gpu_stream.h", root), "utf8")) + (await readFile(new URL("gpu_records.h", root), "utf8"));
  const define = (name: string): number => {
    const m = new RegExp(`#define ${name} (\\d+)u`).exec(text);
    assert.ok(m, `${name} is defined in the C headers`);
    return Number(m[1]);
  };
  assert.equal(records.GPU_STREAM_VERSION, define("GPU_STREAM_VERSION"));
  const flags = { DRAW_VERTEX_PULL: "GPU_DRAW_VERTEX_PULL", DRAW_UNCLIPPED_DEPTH: "GPU_DRAW_UNCLIPPED_DEPTH",
    DRAW_POINTS: "GPU_DRAW_POINTS", DRAW_POOLED_INDICES: "GPU_DRAW_POOLED_INDICES", DRAW_INDEX16: "GPU_DRAW_INDEX16",
    DRAW_STRIP: "GPU_DRAW_STRIP", DRAW_INSTANCES_SHIFT: "GPU_DRAW_INSTANCES_SHIFT" } as const;
  const readbacks = { CONSUMER_READBACK: "GPU_CONSUMER_READBACK", CONSUMER_READBACK_LATER: "GPU_CONSUMER_READBACK_LATER",
    READBACK_PIXELS: "GPU_READBACK_PIXELS", READBACK_LATER: "GPU_READBACK_LATER", READBACK_SEQUENCE: "GPU_READBACK_SEQUENCE",
    DEVICE_NORM16: "GPU_DEVICE_NORM16", DEVICE_CLIP_DISTANCES: "GPU_DEVICE_CLIP_DISTANCES",
    DEVICE_DUAL_SOURCE: "GPU_DEVICE_DUAL_SOURCE", DEVICE_MORE_TEXTURES: "GPU_DEVICE_MORE_TEXTURES",
    MORE_TEXTURES_LIMIT: "GPU_MORE_TEXTURES_LIMIT" } as const;
  const bindings = { BIND_FILTERED: "GPU_BIND_FILTERED", BIND_STENCIL: "GPU_BIND_STENCIL", BIND_CUBE: "GPU_BIND_CUBE",
    BIND_CUBE_ARRAY: "GPU_BIND_CUBE_ARRAY", BIND_OTHER_GAMMA: "GPU_BIND_OTHER_GAMMA", CUBE_FACES: "GPU_CUBE_FACES", BIND_IMAGE: "GPU_BIND_IMAGE",
    BIND_STORE: "GPU_BIND_STORE" } as const;
  for (const [ts, c] of Object.entries(bindings)) assert.equal((records as Record<string, unknown>)[ts], define(c), ts);
  for (const [ts, c] of Object.entries(readbacks)) assert.equal((records as Record<string, unknown>)[ts], define(c), ts);
  for (const [ts, c] of Object.entries(flags)) assert.equal((records as Record<string, unknown>)[ts], define(c), ts);
  assert.equal(records.BUFFER_WRITE_UNREAD, define("GPU_BUFFER_WRITE_UNREAD"));
  const copies = { COPY_AS_IT_IS: "GPU_COPY_AS_IT_IS", COPY_TO_LINEAR: "GPU_COPY_TO_LINEAR", COPY_TO_SRGB: "GPU_COPY_TO_SRGB" } as const;
  for (const [ts, c] of Object.entries(copies)) assert.equal((records as Record<string, unknown>)[ts], define(c), ts);
  const write = /typedef struct Gpu_Rec_Buffer_Write \{([\s\S]*?)\} Gpu_Rec_Buffer_Write;/.exec(text)?.[1] ?? "";
  const words = write.replace(/\/\*[\s\S]*?\*\//g, "").match(/\b(id|offset|bytes|flags)\b/g) ?? [];
  assert.deepEqual(words, ["id", "offset", "bytes", "flags"]);
  assert.equal(records.BUFFER_WRITE_BYTES, 4 * words.length);
  assert.equal(records.PS_IMAGE_BINDING, 49); /* WGSL_PS_IMAGE_BINDING, an expression in wgsl.h */
  /* The blend factors by index: one name per GPU_BF_* enumerator, in order. */
  const factors = (/enum \{\s*(GPU_BF_ZERO[\s\S]*?)\};/.exec(text)?.[1] ?? "").replace(/\/\*[\s\S]*?\*\//g, "").match(/GPU_BF_\w+/g) ?? [];
  assert.equal(records.BLEND_FACTORS.length, factors.length);
  /* The texture formats by index: the 28 ASTC ones have two names in C. */
  const formats = (/enum \{\s*(GPU_FMT_NONE[\s\S]*?)GPU_FMT_COUNT/.exec(text)?.[1] ?? "").replace(/\/\*[\s\S]*?\*\//g, "").match(/^\s*GPU_FMT_\w+/gm) ?? [];
  const ASTC_BETWEEN = 26;
  assert.equal(records.FORMATS.length, formats.length + ASTC_BETWEEN);
  const last = formats.map((f) => f.trim()).filter((f) => /16_[US]NORM$/.test(f));
  assert.deepEqual(records.FORMATS.slice(-last.length), last.map((f) => f.slice("GPU_FMT_".length).replace("_", "").toLowerCase()));
  assert.deepEqual([...records.NORM16_FORMATS].sort(), [...records.FORMATS.slice(-last.length)].sort());
  for (const [i, name] of ["src1", "one-minus-src1", "src1-alpha", "one-minus-src1-alpha"].entries())
    assert.equal(records.BLEND_FACTORS[factors.indexOf("GPU_BF_SRC1") + i], name);
});

/* The first 16 textures bind where they always did, clear of the samplers
 * after them; the rest after every other binding (wgsl.h). */
test("textures bind where the generated programs declare them", async () => {
  const { readFile } = await import("node:fs/promises");
  const { BASE_TEXTURES, MORE_TEXTURES_BINDING_BASE, PS_IMAGE_BINDING, textureBinding } = await import("../../bindings/gpu-records.ts");
  const header = await readFile(new URL("../../../../core/gpu/wgsl.h", import.meta.url), "utf8");
  assert.equal(BASE_TEXTURES, Number(/#define WGSL_BASE_TEXTURES (\d+)u/.exec(header)?.[1]));
  assert.equal(MORE_TEXTURES_BINDING_BASE, Number(/WGSL_MORE_TEXTURES_BINDING_BASE == (\d+)u/.exec(header)?.[1]));
  const all = Array.from({ length: 32 }, (_, i) => textureBinding(i));
  assert.deepEqual(all.slice(0, 16), Array.from({ length: 16 }, (_, i) => 1 + i));
  assert.deepEqual(all.slice(16), Array.from({ length: 16 }, (_, i) => MORE_TEXTURES_BINDING_BASE + i));
  assert.ok(MORE_TEXTURES_BINDING_BASE > PS_IMAGE_BINDING);
});

test("every target the core asks for without waiting fits the browser's limit", async () => {
  const { LATER_MAX_BYTES, readbackBufferBytes } = await import("../../bindings/gpu-records.ts");
  const { readFileSync } = await import("node:fs");
  const header = readFileSync(new URL("../../../../core/gpu/raster3d.h", import.meta.url), "utf8");
  const slots = Number(/#define RASTER_ROWS_SLOTS_MAX (\d+)u/.exec(header)?.[1]);
  const slot = /#define RASTER_READBACK_BYTES \(\(size_t\)(\d+) << (\d+)\)/.exec(header);
  const core = slots * Number(slot?.[1]) * 2 ** Number(slot?.[2]);
  assert.ok(1920 * 1080 * 8 <= core, "1080p at 8 bytes a texel is one of them");
  assert.ok(readbackBufferBytes(1920, 1080, 8) <= LATER_MAX_BYTES);
  /* The padding is worst for narrow ones: at most 255 bytes a row. */
  for (const width of [60, 640, 1000, 1366, 1920, 2560, 4096])
    for (const bytesPerPixel of [4, 8, 16]) {
      const height = Math.min(16384, Math.floor(core / (width * bytesPerPixel)));
      assert.ok(readbackBufferBytes(width, height, bytesPerPixel) <= LATER_MAX_BYTES, `${width}x${height} at ${bytesPerPixel}`);
    }
});

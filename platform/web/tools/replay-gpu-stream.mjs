/**
 * Replays a GPU stream recorded by `voland-cli run ... --gpu-stream FILE`
 * through the GPU worker's record executor (workers/gpu-executor.ts) on
 * WebGPU in headless Chromium, and writes the presented frames as PPM -
 * the native check of the WebGPU renderer against the software reference
 * (compare with voland-cli --dump-frame output).
 *
 *   node tools/replay-gpu-stream.mjs FILE.vgs OUT_PREFIX [--every N] [--at P1,P2,...]
 *                                    [--adapter swiftshader|default]
 *
 * Writes OUT_PREFIX.<present>.ppm every N presents and at each listed
 * present (voland-cli --gpu-stream --dump-frames-every logs the present
 * each slice multiple ended on), and OUT_PREFIX.last.ppm; prints executor
 * statistics and timings. The stream is read in chunks, so recordings far
 * larger than one ArrayBuffer (gameplay runs are gigabytes) replay too.
 *
 * --dump-targets P1,P2,... DIR: after those presents, every RGBA8 and
 * float (rgba16float, rg11b10ufloat, r16float, rgba32float, r32float; clamped to [0, 1]) render
 * target as DIR/p<P>-tex<id>-<w>x<h>-<format>.pam (RGBA), to compare with
 * VOLAND_DUMP_SURFACES output from a software run (voland-cli).
 *
 * Diagnostics (environment): DRAW_TRACE=P sums the RGBA8 targets after
 * each draw of present P, or with TRACE_TARGET=id that one target (float
 * formats too); TRACE_SHAPES=P prints each draw's shader, colour targets,
 * depth and stencil state (each clear's stencil value and mask too); NO_SHADOW_COMPARE=1 makes every depth compare pass;
 * DISCARD_SHADERS=id,... makes those pixel shaders write nothing;
 * DEPTH_OFF_SHADERS=id,... draws those shaders without the depth test;
 * DEPTH_CMP=id:cmp,... gives those shaders that depth compare (COMPARES index);
 * TRACE_PIXEL=x,y adds that texel of TRACE_TARGET to each draw's line (a depth
 * target's: its depth, and the target's min and max);
 * TRACE_CLEAR=1 clears TRACE_TARGET before the traced present's first draw (a
 * colour target a game never clears: a still scene redraws the same values);
 * TRACE_WRITES=id,... lists every draw into those targets; CB_DUMP=shader,slot,words
 * prints a constant buffer (from the pool) for that shader's draws (with
 * TRACE_SHAPES; dispatches are listed too); TRACE_VERTEX_WORDS=1 prints the first six CPU-transformed
 * vertices whole and the raw binding list of draws without a vertex stage;
 * TEX_NAN=record:id,... counts NaN / Inf texels per layer and level of
 * those textures just before that record (TEX_NAN_GRID=1: a depth16
 * texture also as a coarse grid of digits, depth * 9, "." cleared); UPLOAD_HEX=id,... prints the
 * first 64 bytes of every upload to those textures. PASS_TIMES=1 times
 * every pass with timestamp queries (workers/gpu-pass-timer.ts, as the
 * page's ?gputime=1) and prints the report after each present.
 * FLUSH_EVERY=N submits every N records (the GPU worker's mid-frame
 * submits when it yields). LIVE_CHECK=1: after each present (and each
 * FLUSH_EVERY submit) a known buffer copy checks the device still runs
 * work; the first record after which it does not is printed, and the replay stops;
 * LIVE_FROM=N starts the FLUSH_EVERY submits and checks at record N.
 */
import { chromium as playwrightChromium } from "@playwright/test";

import { guardedChromium } from "./run-guard.mjs";

/* Test browsers go through the GPU sentinel and a reaper (run-guard.mjs). */
const chromium = guardedChromium("replay-gpu-stream.mjs", playwrightChromium);
import { readFileSync, statSync, createReadStream, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const args = process.argv.slice(2);
const file = args[0];
const prefix = args[1];
if (!file || !prefix) {
  console.error("usage: node tools/replay-gpu-stream.mjs FILE.vgs OUT_PREFIX [--every N] [--at P1,P2,...] [--adapter swiftshader|default]");
  process.exit(2);
}
const every = args.includes("--every") ? Number(args[args.indexOf("--every") + 1]) || 0 : 0;
const dumpTargets = args.includes("--dump-targets") ? args[args.indexOf("--dump-targets") + 1].split(",").map(Number) : [];
const dumpDir = args.includes("--dump-targets") ? args[args.indexOf("--dump-targets") + 2] : "";
const at = args.includes("--at") ? args[args.indexOf("--at") + 1].split(",").map(Number).filter((n) => n > 0) : [];
const adapter = args.includes("--adapter") ? args[args.indexOf("--adapter") + 1] : "swiftshader";

/* The executor and every module it imports as one classic script: each
 * file once, after the files it imports. Type-only imports are gone after
 * transpiling, so what is left to follow is what runs. */
const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const IMPORT = /^import[\s\S]*?from\s+"([^"]+)";\s*$/gm;
function modulePath(from, spec) {
  const path = spec.startsWith("@bindings/") ? join("bindings", spec.slice("@bindings/".length)) : join(dirname(from), spec);
  return path.endsWith(".ts") ? path : `${path}.ts`;
}
function bundled(path, seen) {
  if (seen.has(path)) return "";
  seen.add(path);
  const source = readFileSync(join(root, path), "utf8");
  const js = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText;
  const imported = [...js.matchAll(IMPORT)].map((m) => bundled(modulePath(path, m[1]), seen)).join("");
  return `${imported}${js.replace(IMPORT, "").replace(/^export\s+/gm, "")}\n`;
}
const loaded = new Set();
const bundle = `${bundled("workers/gpu-pass-timer.ts", loaded)}window.PassTimer = PassTimer;\n` +
  `${bundled("workers/gpu-executor.ts", loaded)}window.GpuExecutor = GpuExecutor;`;

const streamBytes = statSync(file).size;
const launchArgs = ["--enable-unsafe-webgpu", "--enable-features=Vulkan"];
launchArgs.push(adapter === "swiftshader" ? "--use-webgpu-adapter=swiftshader" : "--use-angle=metal");
/* On the CPU a full-screen pass can outlast Chrome's GPU watchdog, which then
 * takes the GPU process down ("A valid external Instance reference no longer
 * exists"): Pokemon Scarlet's 1920x1080 lighting pass did. */
if (adapter === "swiftshader") launchArgs.push("--disable-gpu-watchdog");
const browser = await chromium.launch({ args: launchArgs });
const page = await browser.newPage();
page.on("console", (m) => console.log(`[page] ${m.text()}`));
page.on("crash", () => console.log("[page] crashed"));
page.on("pageerror", (e) => console.log(`[page] error: ${e.message}`));
/* localhost is a secure context (WebGPU) and serves the stream without
 * routing it through the automation protocol. */
const server = createServer((req, res) => {
  if (req.url === "/stream") {
    res.writeHead(200, { "content-type": "application/octet-stream", "content-length": streamBytes });
    createReadStream(file, { highWaterMark: 8 << 20 }).pipe(res);
    return;
  }
  res.writeHead(200, { "content-type": "text/html" });
  res.end("<!doctype html><title>replay</title>");
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
await page.goto(`http://localhost:${server.address().port}/`);
let lastFrame = null;
const writeFrame = (name, w, h, b64) => writeFileSync(name, Buffer.concat([Buffer.from(`P6\n${w} ${h}\n255\n`), Buffer.from(b64, "base64")]));
await page.exposeFunction("saveTarget", (name, w, h, b64) => {
  writeFileSync(`${dumpDir}/${name}`, Buffer.concat([Buffer.from(`P7\nWIDTH ${w}\nHEIGHT ${h}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n`), Buffer.from(b64, "base64")]));
});
await page.exposeFunction("saveFrame", (index, w, h, b64, last) => {
  if (last) lastFrame = { w, h, b64 };
  else writeFrame(`${prefix}.${index}.ppm`, w, h, b64);
});
await page.addScriptTag({ content: bundle });
if (process.env.TRACE_RECORDS) await page.evaluate(() => { globalThis.TRACE_RECORDS = true; });
if (process.env.TRIVIAL_SHADERS) await page.evaluate(() => { globalThis.TRIVIAL_SHADERS = true; });
if (process.env.MEASURE) await page.evaluate(() => { globalThis.MEASURE = true; });
if (process.env.DRAW_TRACE) await page.evaluate((n) => { globalThis.DRAW_TRACE = n; }, Number(process.env.DRAW_TRACE));
if (process.env.NO_SHADOW_COMPARE) await page.evaluate(() => { globalThis.NO_SHADOW_COMPARE = true; });
if (process.env.TRACE_SHAPES) await page.evaluate((n) => { globalThis.TRACE_SHAPES = n; }, Number(process.env.TRACE_SHAPES));
if (process.env.TRACE_VERTEX_WORDS) await page.evaluate(() => { globalThis.TRACE_VERTEX_WORDS = true; });
if (process.env.TEX_NAN_STEP) await page.evaluate((t) => { globalThis.TEX_NAN_STEP = t; }, process.env.TEX_NAN_STEP.split(":").map(Number));
if (process.env.TEX_NAN) await page.evaluate((t) => { globalThis.TEX_NAN = t; }, process.env.TEX_NAN.split(/[:,]/).map(Number));
/* DUMP_TEX=id,...: those textures too (sampled, not drawn into), with the targets. */
if (process.env.DUMP_TEX) await page.evaluate((t) => { globalThis.DUMP_TEX = t; }, process.env.DUMP_TEX.split(",").map(Number));
if (process.env.TEX_INFO) await page.evaluate((t) => { globalThis.TEX_INFO = t; }, process.env.TEX_INFO.split(",").map(Number));
/* NAN_SCAN=P1,P2,...: after those presents, each float render target holding NaN or infinite texels (count, first texel). */
if (process.env.NAN_SCAN) await page.evaluate((t) => { globalThis.NAN_SCAN = t; }, process.env.NAN_SCAN.split(",").map(Number));
if (process.env.TRACE_CLEAR) await page.evaluate(() => { globalThis.TRACE_CLEAR = true; });
if (process.env.TRACE_TARGET) await page.evaluate((n) => { globalThis.TRACE_TARGET = n; }, Number(process.env.TRACE_TARGET));
if (process.env.TEX_NAN_GRID) await page.evaluate(() => { globalThis.TEX_NAN_GRID = true; });
if (process.env.SYNC_DRAWS) await page.evaluate(() => { globalThis.SYNC_DRAWS = true; });
if (process.env.NO_CULL) await page.evaluate(() => { globalThis.NO_CULL = true; });
if (process.env.SOLID_SHADERS) await page.evaluate((t) => { globalThis.SOLID_SHADERS = t; }, process.env.SOLID_SHADERS.split(",").map(Number));
if (process.env.DISCARD_SHADERS) await page.evaluate((t) => { globalThis.DISCARD_SHADERS = t; }, process.env.DISCARD_SHADERS.split(",").map(Number));
if (process.env.DEPTH_OFF_SHADERS) await page.evaluate((t) => { globalThis.DEPTH_OFF_SHADERS = t; }, process.env.DEPTH_OFF_SHADERS.split(",").map(Number));
if (process.env.TRACE_PIXEL) await page.evaluate((t) => { globalThis.TRACE_PIXEL = t; }, process.env.TRACE_PIXEL.split(",").map(Number));
if (process.env.PRINT_SHADER) await page.evaluate((n) => { globalThis.PRINT_SHADER = n; }, Number(process.env.PRINT_SHADER));
/* PATCH_SHADER=id[,id...] with PATCH_FIND / PATCH_REPLACE ("|||"-separated lists): those programs' WGSL with each
 * find's first occurrence replaced (diagnostics: output intermediate registers; a vertex and a pixel program
 * together to change a varying on both sides). A find a program lacks changes nothing there. PATCH_TAG=text: each
 * occurrence of text gets "dbg_tag = N.0; " in front (N from 1; declare `var dbg_tag: f32` with a find). */
if (process.env.PATCH_SHADER) await page.evaluate((t) => { globalThis.PATCH_SHADER = t; }, { ids: process.env.PATCH_SHADER.split(",").map(Number), find: process.env.PATCH_FIND ?? "", replace: process.env.PATCH_REPLACE ?? "", tag: process.env.PATCH_TAG });
if (process.env.CB_HEX) await page.evaluate(() => { globalThis.CB_HEX = true; });
if (process.env.CB_DUMP) await page.evaluate((t) => { globalThis.CB_DUMP = { shader: t[0], slot: t[1], words: t[2] }; }, process.env.CB_DUMP.split(",").map(Number));
if (process.env.CB_TABLE) await page.evaluate((n) => { globalThis.CB_TABLE = n; }, Number(process.env.CB_TABLE));
if (process.env.TRACE_WRITES) await page.evaluate((t) => { globalThis.TRACE_WRITES = t; }, process.env.TRACE_WRITES.split(",").map(Number));
if (process.env.TRACE_SIZES) await page.evaluate(() => { globalThis.TRACE_SIZES = true; });
if (process.env.PASS_TIMES) await page.evaluate(() => { globalThis.PASS_TIMES = true; });
/* TRACE_FRAME=1: the executor's per-draw trace (shader, targets, blend, texture params: flags, swizzle, levels) for every draw. */
if (process.env.TRACE_FRAME) await page.evaluate(() => { globalThis.TRACE_FRAME = true; });
if (process.env.LIVE_CHECK) await page.evaluate(() => { globalThis.LIVE_CHECK = true; });
if (process.env.STOP_AT) await page.evaluate((n) => { globalThis.STOP_AT = n; }, Number(process.env.STOP_AT));
if (process.env.SKIP_RECORDS) await page.evaluate((t) => { globalThis.SKIP_RECORDS = t; }, process.env.SKIP_RECORDS.split(",").map(Number));
if (process.env.LIVE_FROM) await page.evaluate((n) => { globalThis.LIVE_FROM = n; }, Number(process.env.LIVE_FROM));
if (process.env.FLUSH_EVERY) await page.evaluate((n) => { globalThis.FLUSH_EVERY = n; }, Number(process.env.FLUSH_EVERY));
if (process.env.UPLOAD_HEX) await page.evaluate((t) => { globalThis.UPLOAD_HEX = t; }, process.env.UPLOAD_HEX.split(",").map(Number));
if (process.env.UPLOAD_HEX_ALL) await page.evaluate(() => { globalThis.UPLOAD_HEX_ALL = true; });
if (process.env.DEPTH_CMP) await page.evaluate((t) => { globalThis.DEPTH_CMP = Object.fromEntries(t.split(",").map((e) => e.split(":").map(Number))); }, process.env.DEPTH_CMP);
if (process.env.NO_DEPTH) await page.evaluate(() => { globalThis.NO_DEPTH = true; });
if (process.env.SKIP_TYPES) await page.evaluate((t) => { globalThis.SKIP_TYPES = t; }, process.env.SKIP_TYPES.split(",").map(Number));
const result = await page.evaluate(async ({ every, at, dumpTargets }) => {
  const wanted = new Set(at);
  const targetsAt = new Set(dumpTargets);
  const a = await navigator.gpu.requestAdapter();
  /* As gpu.worker.ts: a stream recorded with VOLAND_GPU_COMPRESSION uploads BCn / ASTC as they are. */
  const features = ["rg11b10ufloat-renderable", "depth32float-stencil8", "float32-filterable", "float32-blendable",
    "texture-compression-bc", "texture-compression-astc", "subgroups", "depth-clip-control", "texture-formats-tier1",
    "clip-distances", "dual-source-blending",
    ...(globalThis.PASS_TIMES ? ["timestamp-query"] : [])].filter((f) => a.features.has(f));
  const device = await a.requestDevice({
    requiredFeatures: features,
    requiredLimits: { // as gpu.worker.ts
      maxColorAttachmentBytesPerSample: a.limits.maxColorAttachmentBytesPerSample,
      maxTextureDimension2D: a.limits.maxTextureDimension2D,
      maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, /* a grown vertex pool (TOTK: 384 MiB) */
      maxBufferSize: a.limits.maxBufferSize,
      maxInterStageShaderVariables: a.limits.maxInterStageShaderVariables, /* streams with up to 27 varyings */
      maxVertexAttributes: a.limits.maxVertexAttributes,
      maxSampledTexturesPerShaderStage: a.limits.maxSampledTexturesPerShaderStage, /* draws with up to 32 */
    },
  });
  if (globalThis.NO_SHADOW_COMPARE) { /* experiment: every depth compare passes */
    const create = device.createShaderModule.bind(device);
    device.createShaderModule = (d) => create({ ...d, code: d.code.replace(/fn tcmp\(([^)]*)\)\s*->\s*bool\s*\{/, (m) => `${m} return true;`) });
  }
  const errors = [];
  device.addEventListener("uncapturederror", (e) => { if (errors.length < 20) errors.push(e.error.message.split("\n")[0]); });
  const toBase64 = (u8) => {
    let s = "";
    for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(s);
  };
  let target = null;
  let presents = 0;
  const pending = [];
  const readback = (index, last) => {
    const { width: w, height: h } = target;
    const bytesPerRow = Math.ceil((w * 4) / 256) * 256;
    const buffer = device.createBuffer({ size: bytesPerRow * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: target.texture }, { buffer, bytesPerRow }, [w, h]);
    device.queue.submit([enc.finish()]);
    pending.push(buffer.mapAsync(GPUMapMode.READ).then(() => {
      const src = new Uint8Array(buffer.getMappedRange());
      const rgb = new Uint8Array(w * h * 3);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const s = y * bytesPerRow + x * 4, d = (y * w + x) * 3;
        rgb[d] = src[s]; rgb[d + 1] = src[s + 1]; rgb[d + 2] = src[s + 2];
      }
      buffer.destroy();
      return window.saveFrame(index, w, h, toBase64(rgb), last);
    }));
  };
  /* Float texels to bytes (clamped to [0, 1]) for the float targets. */
  const half = (h) => {
    const e = (h >> 10) & 31, m = h & 1023, sgn = h & 0x8000 ? -1 : 1;
    if (e === 0) return sgn * m * 2 ** -24;
    if (e === 31) return m ? NaN : sgn * Infinity;
    return sgn * (1 + m / 1024) * 2 ** (e - 15);
  };
  const small = (bits, mbits) => { /* unsigned 5-bit exponent floats (RG11B10) */
    const e = bits >> mbits, m = bits & ((1 << mbits) - 1);
    if (e === 0) return (m / (1 << mbits)) * 2 ** -14;
    if (e === 31) return m ? NaN : Infinity;
    return (1 + m / (1 << mbits)) * 2 ** (e - 15);
  };
  const byte = (v) => (Number.isFinite(v) ? Math.max(0, Math.min(255, Math.round(v * 255))) : v > 0 ? 255 : 0);
  const TEXEL_BYTES = { "rgba8unorm": 4, "rgba8unorm-srgb": 4, "bgra8unorm": 4, "rgb10a2unorm": 4, "rgba16float": 8, "rgba16unorm": 8, "rg16unorm": 4, "r16unorm": 2, "rgba16snorm": 8, "rg16snorm": 4, "r16snorm": 2, "rg11b10ufloat": 4, "r16float": 2, "rgba32float": 16, "r32float": 4, "r32uint": 4, "r8unorm": 1, "rg8unorm": 2 };
  /* A 16-bit normalized texel's channels (null: another format). */
  const norm16 = (format, dv, at) => {
    const m = /^(r|rg|rgba)16(unorm|snorm)$/.exec(format);
    return m && Array.from(m[1], (_, k) => (m[2] === "unorm" ? dv.getUint16(at + 2 * k, true) / 65535 : Math.max(-1, dv.getInt16(at + 2 * k, true) / 32767)));
  };
  /* Every RGBA8 and float render target, as it is now. */
  const dumpAll = (index) => {
    for (const [id, t] of ex.textures) {
      const isDepth = t.format === "depth32float" || t.format === "depth32float-stencil8";
      const texel = isDepth ? 4 : TEXEL_BYTES[t.format];
      if ((!t.renderView && !(globalThis.DUMP_TEX && globalThis.DUMP_TEX.includes(id))) || !texel) continue;
      const bytesPerRow = Math.ceil((t.width * texel) / 256) * 256;
      const buffer = device.createBuffer({ size: bytesPerRow * t.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: t.texture, aspect: isDepth ? "depth-only" : "all" }, { buffer, bytesPerRow }, [t.width, t.height]);
      device.queue.submit([enc.finish()]);
      pending.push(buffer.mapAsync(GPUMapMode.READ).then(() => {
        const src = new Uint8Array(buffer.getMappedRange());
        const out = new Uint8Array(t.width * t.height * 4);
        if (isDepth) { /* depth as grey: 1 - depth, stretched (near is bright) */
          const dv = new DataView(src.buffer, src.byteOffset, src.byteLength);
          for (let y = 0; y < t.height; y++)
            for (let x = 0; x < t.width; x++) {
              const d = dv.getFloat32(y * bytesPerRow + x * 4, true), o = (y * t.width + x) * 4;
              const v = byte(Math.min(1, (1 - d) * 20));
              out[o] = out[o + 1] = out[o + 2] = v; out[o + 3] = 255;
            }
        } else if (texel === 4 && t.format !== "rg11b10ufloat" && t.format !== "r32float" && !t.format.startsWith("rg16")) {
          for (let y = 0; y < t.height; y++) out.set(src.subarray(y * bytesPerRow, y * bytesPerRow + t.width * 4), y * t.width * 4);
        } else {
          const dv = new DataView(src.buffer, src.byteOffset, src.byteLength);
          for (let y = 0; y < t.height; y++)
            for (let x = 0; x < t.width; x++) {
              const at = y * bytesPerRow + x * texel, o = (y * t.width + x) * 4;
              let c = norm16(t.format, dv, at);
              if (c) c = c.length === 4 ? c : c.length === 2 ? [...c, 0, 1] : [c[0], c[0], c[0], 1];
              else if (t.format === "rgba16float") c = [0, 2, 4, 6].map((k) => half(dv.getUint16(at + k, true)));
              else if (t.format === "r16float") { const v = half(dv.getUint16(at, true)); c = [v, v, v, 1]; }
              else if (t.format === "rgba32float") c = [0, 4, 8, 12].map((k) => dv.getFloat32(at + k, true));
              else if (t.format === "r8unorm") { const v = dv.getUint8(at) / 255; c = [v, v, v, 1]; }
              else if (t.format === "rg8unorm") c = [dv.getUint8(at) / 255, dv.getUint8(at + 1) / 255, 0, 1];
              else if (t.format === "r32float") { const v = dv.getFloat32(at, true); c = [v, v, v, 1]; }
              else { const w = dv.getUint32(at, true); c = [small(w & 2047, 6), small((w >> 11) & 2047, 6), small(w >>> 22, 5), 1]; }
              for (let k = 0; k < 4; k++) out[o + k] = byte(c[k]);
            }
        }
        buffer.destroy();
        return window.saveTarget(`p${index}-tex${id}-${t.width}x${t.height}-${t.format}.pam`, t.width, t.height, toBase64(out));
      }));
    }
  };
  const host = {
    presentTarget(w, h) {
      if (!target || target.width !== w || target.height !== h) {
        target?.texture.destroy();
        const texture = device.createTexture({ size: [w, h], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
        target = { texture, view: texture.createView(), format: "rgba8unorm", width: w, height: h };
      }
      return target;
    },
    presented() {
      presents++;
      if (globalThis.PASS_TIMES) ex.flush();
      if ((every && presents % every === 0) || wanted.has(presents)) readback(presents, false);
      if (targetsAt.has(presents)) dumpAll(presents);
      if (globalThis.NAN_SCAN?.includes(presents)) {
        const at = presents;
        pending.push(ex.debugTargets(1).then((list) => {
          console.log(`nan scan ${at}: ${list.filter((t) => t.floats).length} float targets of ${list.length}`);
          for (const t of list) {
            if (!t.floats) continue;
            let bad = 0, first = -1;
            for (let i = 0; i < t.floats.length; i++)
              if (!Number.isFinite(t.floats[i])) { bad++; if (first < 0) first = i >> 2; }
            if (bad) console.log(`nan scan ${at}: texture ${t.id} ${t.format} ${t.width}x${t.height}: ${bad} non-finite (first texel ${first % t.width},${Math.floor(first / t.width)})`);
          }
        }));
      }
      if (targetsAt.has(presents) && globalThis.TEX_INFO)
        for (const id of globalThis.TEX_INFO) {
          const t = ex.textures.get(id);
          console.log(`texture ${id}: ${t ? `${t.format} ${t.width}x${t.height}x${t.texture.depthOrArrayLayers} levels ${t.texture.mipLevelCount} ${t.texture.dimension}${t.renderView ? " render" : ""}` : "missing"}`);
        }
    },
    log(level, message) { console.log(`${level}: ${message}`); },
  };
  /* LIVE_CHECK: does the device still execute submissions? */
  const alive = async () => {
    const src = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(src, 0, new Uint32Array([0xc0ffee, 0, 0, 0]));
    const dst = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const e = device.createCommandEncoder();
    e.copyBufferToBuffer(src, 0, dst, 0, 16);
    device.queue.submit([e.finish()]);
    await dst.mapAsync(GPUMapMode.READ);
    const ok = new Uint32Array(dst.getMappedRange())[0] === 0xc0ffee;
    dst.destroy();
    src.destroy();
    return ok;
  };
  let lastAlive = -1, dead = false;
  const ex = new window.GpuExecutor(device, host);
  await ex.ready;
  if (globalThis.TRACE_FRAME) { ex.traceFrame = true; ex.traceFramePresents = 1e9; }
  if (globalThis.PASS_TIMES && device.features.has("timestamp-query")) {
    globalThis.PASS_TIMER_ON = new window.PassTimer(device);
    ex.timePasses(globalThis.PASS_TIMER_ON);
  }
  /* Records never exceed half the producer's ring; a chunk buffer twice
   * the largest record plus the read size always holds the next one. */
  const reader = (await fetch("/stream")).body.getReader();
  let buf = new Uint8Array(64 << 20);
  let have = 0, eof = false;
  const t0 = performance.now();
  let records = 0;
  const byType = {};
  for (;;) {
    let pos = 0;
    while (pos + 8 <= have) {
      const view = new DataView(buf.buffer, pos, have - pos);
      const type = view.getUint32(0, true), size = view.getUint32(4, true);
      if (pos + 8 + size > have) break;
      if (globalThis.TRACE_RECORDS) console.log(`record ${records} type ${type} size ${size}`);
      const payload = buf.subarray(pos + 8, pos + 8 + size);
      /* STOP_AT=P: the replay ends after present P (PASS_TIMES up to a fault). */
      if (globalThis.STOP_AT && presents >= globalThis.STOP_AT) { dead = true; break; }
      /* SKIP_RECORDS=n,...: those records are not executed (bisecting a fault). */
      if (globalThis.SKIP_RECORDS?.includes(records)) { pos += 8 + size; records++; continue; }
      /* CB_DUMP reads constant buffers from a CPU copy of the pool (Gpu_Rec_Pool_Write: offset, bytes, flags, reserved, data). */
      if (globalThis.CB_DUMP && type === 14) {
        const pv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
        (globalThis.CB_POOL ??= new Uint8Array(16 << 20)).set(payload.subarray(16, 16 + pv.getUint32(4, true)), pv.getUint32(0, true));
      }
      /* TEX_NAN=record:id,...: just before that record, every layer and level of
       * those textures (rgba16float / rg11b10ufloat / r32float / rgba32float):
       * NaN and Inf counts and the largest finite value, per channel. */
      /* TEX_NAN_STEP=from:step:to:id - the same check every `step` records from `from` to `to`, one line each. */
      if (globalThis.TEX_NAN_STEP && records >= globalThis.TEX_NAN_STEP[0] && records <= globalThis.TEX_NAN_STEP[2] &&
          (records - globalThis.TEX_NAN_STEP[0]) % globalThis.TEX_NAN_STEP[1] === 0) {
        ex.flush();
        const t = ex.textures.get(globalThis.TEX_NAN_STEP[3]);
        if (t && t.format === "rg11b10ufloat") {
          const bytesPerRow = Math.ceil((t.width * 4) / 256) * 256;
          const buffer = device.createBuffer({ size: bytesPerRow * t.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const enc = device.createCommandEncoder();
          enc.copyTextureToBuffer({ texture: t.texture }, { buffer, bytesPerRow }, [t.width, t.height]);
          device.queue.submit([enc.finish()]);
          await buffer.mapAsync(GPUMapMode.READ);
          const d = new DataView(buffer.getMappedRange());
          let bad = 0;
          for (let y = 0; y < t.height; y++)
            for (let x = 0; x < t.width; x++) {
              const v = d.getUint32(y * bytesPerRow + x * 4, true);
              if ((v & 0x7c0) === 0x7c0 || ((v >> 11) & 0x7c0) === 0x7c0 || ((v >>> 22) & 0x3e0) === 0x3e0) bad++;
            }
          buffer.destroy();
          console.log(`texnanstep ${records} type ${type}: ${bad} non-finite`);
        }
      }
      if (globalThis.TEX_NAN && records === globalThis.TEX_NAN[0]) {
        ex.flush();
        for (const id of globalThis.TEX_NAN.slice(1)) {
          const t = ex.textures.get(id);
          if (!t) { console.log(`texnan ${id}: missing`); continue; }
          if (t.format === "depth16unorm") {
            /* A depth array (shadow cascades): per layer the depth range, mean, and the share still at the clear (1.0). */
            for (let layer = 0; layer < t.texture.depthOrArrayLayers; layer++) {
              const bytesPerRow = Math.ceil((t.width * 2) / 256) * 256;
              const buffer = device.createBuffer({ size: bytesPerRow * t.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
              const enc = device.createCommandEncoder();
              enc.copyTextureToBuffer({ texture: t.texture, aspect: "depth-only", origin: [0, 0, layer] }, { buffer, bytesPerRow }, [t.width, t.height, 1]);
              device.queue.submit([enc.finish()]);
              await buffer.mapAsync(GPUMapMode.READ);
              const d = new DataView(buffer.getMappedRange());
              let min = 65535, max = 0, sum = 0, cleared = 0;
              for (let y = 0; y < t.height; y++)
                for (let x = 0; x < t.width; x++) {
                  const v = d.getUint16(y * bytesPerRow + x * 2, true);
                  min = Math.min(min, v); max = Math.max(max, v); sum += v; if (v === 65535) cleared++;
                }
              if (globalThis.TEX_NAN_GRID) { /* a coarse map: one digit (depth * 9) per 16x16 texels, '.' = cleared */
                for (let y = 8; y < t.height; y += 16) {
                  let row = "";
                  for (let x = 8; x < t.width; x += 16) { const v = d.getUint16(y * bytesPerRow + x * 2, true); row += v === 65535 ? "." : String(Math.floor(v / 65535 * 9.999)); }
                  console.log(`texgrid ${id} layer ${layer} ${row}`);
                }
              }
              buffer.destroy();
              const n = t.width * t.height;
              console.log(`texnan ${id} layer ${layer} ${t.width}x${t.height} depth16: min ${(min / 65535).toFixed(4)} max ${(max / 65535).toFixed(4)} mean ${(sum / n / 65535).toFixed(4)} cleared ${(100 * cleared / n).toFixed(1)}%`);
            }
            continue;
          }
          const texel = TEXEL_BYTES[t.format];
          if (!texel) { console.log(`texnan ${id}: ${t.format} not read`); continue; }
          for (let layer = 0; layer < t.texture.depthOrArrayLayers; layer++)
            for (let level = 0; level < t.texture.mipLevelCount; level++) {
              const w = Math.max(1, t.width >> level), h = Math.max(1, t.height >> level);
              const bytesPerRow = Math.ceil((w * texel) / 256) * 256;
              const buffer = device.createBuffer({ size: bytesPerRow * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
              const enc = device.createCommandEncoder();
              enc.copyTextureToBuffer({ texture: t.texture, mipLevel: level, origin: [0, 0, layer] }, { buffer, bytesPerRow }, [w, h, 1]);
              device.queue.submit([enc.finish()]);
              await buffer.mapAsync(GPUMapMode.READ);
              const d = new DataView(buffer.getMappedRange());
              const nan = [0, 0, 0, 0], inf = [0, 0, 0, 0], max = [0, 0, 0, 0];
              for (let y = 0; y < h; y++)
                for (let x = 0; x < w; x++) {
                  const at = y * bytesPerRow + x * texel;
                  let c = norm16(t.format, d, at);
                  if (c) { /* read */ }
                  else if (t.format === "rg11b10ufloat") { const v = d.getUint32(at, true); c = [small(v & 2047, 6), small((v >> 11) & 2047, 6), small(v >>> 22, 5)]; }
                  else if (t.format === "rgba16float") c = [0, 2, 4, 6].map((k) => half(d.getUint16(at + k, true)));
                  else if (t.format === "r32float") c = [d.getFloat32(at, true)];
                  else if (t.format === "r16float") c = [half(d.getUint16(at, true))];
                  else if (t.format === "rgba32float") c = [0, 4, 8, 12].map((k) => d.getFloat32(at + k, true));
                  else c = Array.from({ length: texel }, (_, k) => d.getUint8(at + k) / 255);
                  c.forEach((v, k) => { if (Number.isNaN(v)) nan[k]++; else if (!Number.isFinite(v)) inf[k]++; else max[k] = Math.max(max[k], v); });
                }
              buffer.destroy();
              console.log(`texnan ${id} layer ${layer} level ${level} ${w}x${h}: NaN ${nan.join(",")} Inf ${inf.join(",")} max ${max.map((v) => v.toPrecision(4)).join(",")}`);
            }
        }
      }
      if (globalThis.TRACE_CLEAR && type === 6 && presents + 1 === globalThis.DRAW_TRACE) {
        const t = ex.textures.get(globalThis.TRACE_TARGET);
        if (t?.renderView) {
          globalThis.TRACE_CLEAR = false; /* once */
          ex.flush();
          const enc = device.createCommandEncoder();
          enc.beginRenderPass({ colorAttachments: [{ view: t.renderView, loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 0] }] }).end();
          device.queue.submit([enc.finish()]);
        }
      }
      const r0 = performance.now();
      if (globalThis.MEASURE && type === 6 && records > 8000 && records < 12000) {
        ex.flush(); await device.queue.onSubmittedWorkDone();
        const m0 = performance.now();
        ex.execute(type, payload);
        ex.flush(); await device.queue.onSubmittedWorkDone();
        const shader = new DataView(payload.buffer, payload.byteOffset, 4).getUint32(0, true);
        const m = (globalThis.MEASURED ??= {});
        const e = (m[shader] ??= { n: 0, ms: 0 }); e.n++; e.ms += performance.now() - m0;
      } else if (!(globalThis.SKIP_TYPES ?? []).includes(type)) ex.execute(type, payload);
      if (globalThis.SYNC_DRAWS && type === 6) { ex.flush(); await device.queue.onSubmittedWorkDone(); }
      if (globalThis.TRACE_WRITES && type === 6) {
        /* TRACE_WRITES=id,...: every draw that renders into one of them (colour targets at 8 + 36 k). */
        const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
        for (let k = 0; k < dv.getUint32(4, true) && k < 8; k++)
          if (globalThis.TRACE_WRITES.includes(dv.getUint32(8 + 36 * k, true)))
            console.log(`writes ${dv.getUint32(8 + 36 * k, true)} present ${presents} record ${records} shader ${dv.getUint32(0, true)} vs ${dv.getUint32(408, true)}`);
      }
      if (globalThis.UPLOAD_HEX && (type === 3 || type === 13)) {
        /* Gpu_Rec_Texture_Write: id, x, y, width, height, layer, bytes_per_row, data_bytes, then the rows;
         * Gpu_Rec_Texture_Write_Level (13): id, level, layer, y, width, height, bytes_per_row, data_bytes.
         * UPLOAD_HEX_ALL=1 prints all of each upload's data, not its first 64 bytes. */
        const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
        if (globalThis.UPLOAD_HEX.includes(dv.getUint32(0, true))) {
          const n = globalThis.UPLOAD_HEX_ALL ? dv.getUint32(28, true) : 64;
          const head = Array.from(payload.subarray(32, 32 + n), (b) => b.toString(16).padStart(2, "0")).join("");
          const where = type === 3 ? `layer ${dv.getUint32(20, true)}` : `level ${dv.getUint32(4, true)} layer ${dv.getUint32(8, true)} ${dv.getUint32(16, true)}x${dv.getUint32(20, true)}`;
          console.log(`upload ${dv.getUint32(0, true)} present ${presents} record ${records} ${where}: ${head}`);
        }
      }
      if (globalThis.TRACE_SHAPES && (type === 1 || type === 13) && presents + 1 === globalThis.TRACE_SHAPES) {
        /* Creates (Gpu_Rec_Texture_Create: id, format, width, height, layers, usage, levels) and level uploads. */
        const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
        const u = (k) => dv.getUint32(4 * k, true);
        console.log(type === 1 ? `create ${u(0)} format ${u(1)} ${u(2)}x${u(3)} layers ${u(4)} usage ${u(5)} levels ${u(6)}`
          : `upload level ${u(0)} level ${u(1)} layer ${u(2)} y ${u(3)} ${u(4)}x${u(5)}`);
      }
      if (globalThis.TRACE_SHAPES && [3, 7, 14, 15].includes(type) && presents + 1 === globalThis.TRACE_SHAPES) {
        /* Uploads (Gpu_Rec_Texture_Write: id, x, y, width, height), copies (src, dst) and reinterprets (src, dst). */
        const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
        const u = (k) => dv.getUint32(4 * k, true);
        console.log(type === 3 ? `upload ${u(0)} at ${u(1)},${u(2)} ${u(3)}x${u(4)}` : type === 7 ? `copy ${u(0)} -> ${u(1)} src ${[2, 3, 4, 5].map((k) => dv.getInt32(4 * k, true))} dst ${[6, 7, 8, 9].map((k) => dv.getInt32(4 * k, true))}${payload.byteLength >= 48 ? ` layer ${u(11)}` : ""}${payload.byteLength >= 52 ? ` level ${u(12)}` : ""}`
          : type === 14 ? `pool ${u(0)} ${u(1)}` : `reinterpret ${u(0)} -> ${u(1)}`);
      }
      if (globalThis.TRACE_SHAPES && type === 5 && presents + 1 === globalThis.TRACE_SHAPES) {
        /* Gpu_Rec_Clear: colour id, mask, colour (f32 bits), then the depth target. */
        const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
        console.log(`clear colour ${dv.getUint32(0, true)} mask ${dv.getUint32(4, true)} value ${[8, 12, 16, 20].map((o) => dv.getFloat32(o, true)).join(",")}` +
          ` depth ${dv.getUint32(24, true)} flags ${dv.getUint32(28, true)} z ${dv.getFloat32(32, true)} stencil ${dv.getUint32(36, true)} smask ${dv.getUint32(40, true)}` +
          ` rect ${[44, 48, 52, 56].map((o) => dv.getInt32(o, true)).join(",")}`);
      }
      if (globalThis.TRACE_SHAPES && type === 12 && presents + 1 === globalThis.TRACE_SHAPES) {
        /* Gpu_Rec_Compute: shader, grid x/y/z, binding count, then bindings {kind, binding, bytes, id} (data inline). */
        const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
        const bound = [];
        for (let k = 0, at = 20; k < dv.getUint32(16, true) && at + 16 <= payload.byteLength; k++) {
          const kind = dv.getUint32(at, true), binding = dv.getUint32(at + 4, true), bytes = dv.getUint32(at + 8, true), id = dv.getUint32(at + 12, true);
          at += 16;
          if (kind === 1) { at += bytes; continue; }
          bound.push(`${["", "data", "tex", "smp", "buf", "img"][kind] ?? kind}${id}@${binding}${kind === 4 && bytes & 1 ? "w" : ""}`);
        }
        console.log(`dispatch record ${records} shader ${dv.getUint32(0, true)} grid ${[4, 8, 12].map((o) => dv.getUint32(o, true)).join("x")} ${bound.join(" ")}`);
      }
      if (globalThis.TRACE_SHAPES && type === 6 && presents + 1 === globalThis.TRACE_SHAPES) {
        /* Each draw's shader, colour targets and depth target (Gpu_Rec_Draw: targets of 36 bytes at 8, depth at 296). */
        const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
        const n = dv.getUint32(4, true), ids = [];
        for (let k = 0; k < n && k < 8; k++) {
          const id = dv.getUint32(8 + 36 * k, true), t = ex.textures.get(id);
          const mask = dv.getUint32(12 + 36 * k, true).toString(16);
          ids.push(id && globalThis.TRACE_SIZES ? `${id}(${t ? `${t.format} ${t.width}x${t.height}` : "missing"} mask ${mask})` : id);
        }
        if (globalThis.TRACE_SIZES) { const t = ex.textures.get(dv.getUint32(296, true)); ids.push(`depth(${t ? `${t.format} ${t.width}x${t.height}` : "-"})`); }
        /* The sampled textures: Gpu_Rec_Binding {kind, binding, bytes, id} from byte 456, sizeof(Gpu_Rec_Draw) (binding_count at 400). */
        const tex = [];
        for (let k = 0, at = 456; k < dv.getUint32(400, true) && at + 16 <= payload.byteLength; k++) {
          const kind = dv.getUint32(at, true);
          if (kind === 2) tex.push(dv.getUint32(at + 12, true));
          if (kind === 1 && globalThis.CB_DUMP && (globalThis.CB_DUMP.shader === dv.getUint32(0, true) || globalThis.CB_DUMP.shader === dv.getUint32(408, true))) {
            /* The draw's data words D: constant buffer s at D[D[4 + 2s]], D[5 + 2s] words. */
            const D = new DataView(payload.buffer, payload.byteOffset + at + 16, dv.getUint32(at + 8, true));
            const w = (i) => D.getUint32(4 * i, true), f = (i) => D.getFloat32(4 * i, true);
            /* The table (WGSL_DRAW_CBUF_TABLE, CB_TABLE): each slot's first pool word and its words. */
            const table = globalThis.CB_TABLE ?? 4, s = globalThis.CB_DUMP.slot, base = w(table + 2 * s), size = w(table + 1 + 2 * s);
            const P = new DataView((globalThis.CB_POOL ??= new Uint8Array(16 << 20)).buffer);
            const vals = [];
            /* CB_HEX=1: the words' bits (addresses, integers) instead of floats. */
            for (let i = 0; i < Math.min(size, globalThis.CB_DUMP.words); i++)
              vals.push(globalThis.CB_HEX ? P.getUint32(4 * (base + i), true).toString(16) : P.getFloat32(4 * (base + i), true).toPrecision(5));
            console.log(`cb${s} record ${records} (${size} words): ${vals.join(" ")}`);
            /* The header and vertex preview below need the vertex-pulling words (to D[360]); a full-screen pass's data is shorter. */
            if (D.byteLength < 4 * 360) { at += 16 + dv.getUint32(at + 8, true); continue; }
            const hdr = [];
            for (let i = 284; i < 360; i++) hdr.push(w(i).toString(16));
            console.log(`D[284..360] record ${records}: ${hdr.join(" ")}`);
            /* The first input's (position's) values for the first indices, through cb3's view (0..11) and projection (28..43). */
            const idxCount = dv.getUint32(424, true), idxAt = payload.byteLength - 4 * idxCount;
            const posOff = w(294), stride = w(295) & 0xfff, idLo = w(297);
            const cb = (i) => P.getFloat32(4 * (base + i), true);
            const out = [];
            for (let k = 0; k < 6 && k < idxCount; k++) {
              const id = dv.getUint32(idxAt + 4 * k, true);
              const at = posOff + (id - idLo) * stride;
              if (at + 12 > D.byteLength) { out.push(`id ${id} out of range`); continue; }
              const x = D.getFloat32(at, true), y = D.getFloat32(at + 4, true), z = D.getFloat32(at + 8, true);
              const v = [0, 1, 2].map((r) => cb(4 * r) * x + cb(4 * r + 1) * y + cb(4 * r + 2) * z + cb(4 * r + 3));
              const c = [0, 1, 2, 3].map((r) => cb(28 + 4 * r) * v[0] + cb(29 + 4 * r) * v[1] + cb(30 + 4 * r) * v[2] + cb(31 + 4 * r));
              out.push(`id ${id} pos ${[x, y, z].map((q) => q.toFixed(1))} ndc ${[c[0] / c[3], c[1] / c[3], c[2] / c[3]].map((q) => q.toFixed(2))} w ${c[3].toFixed(1)}`);
            }
            console.log(out.join(" | "));
          }
          at += 16 + (kind === 1 ? dv.getUint32(at + 8, true) : 0);
        }
        console.log(`shape ${records} shader ${dv.getUint32(0, true)} vs ${dv.getUint32(8 + 36 * 8 + 4 * 13 + 4 * 4 + 4 * 4 + 4 * 4 + 4 * 4, true)} targets ${ids.join(",")} depth ${dv.getUint32(296, true)} test ${dv.getUint32(300, true)} write ${dv.getUint32(304, true)} cmp ${dv.getUint32(308, true)} tex ${tex.join(",")} vtx ${dv.getUint32(404, true)} vsid ${dv.getUint32(408, true)} inputs ${dv.getUint32(412, true)} cull ${dv.getUint32(416, true)} idx ${dv.getUint32(424, true)} flags ${dv.getUint32(428, true).toString(16)} scissor ${[0, 1, 2, 3].map((k) => dv.getInt32(376 + 4 * k, true)).join(",")} mask0 ${dv.getUint32(12, true).toString(16)} blend0 ${dv.getUint32(16, true)} factors0 ${[20, 24, 28, 32, 36, 40].map((o) => dv.getUint32(o, true)).join(",")} blends ${ids.map((_, t) => [4, 8, 12, 16, 20, 24, 28, 32].map((o) => dv.getUint32(8 + 36 * t + o, true)).join(",")).join(" | ")} stencil ${dv.getUint32(312, true)} front ${[0, 1, 2, 3].map((k) => dv.getUint32(316 + 4 * k, true)).join(",")} back ${[0, 1, 2, 3].map((k) => dv.getUint32(332 + 4 * k, true)).join(",")} masks ${dv.getUint32(348, true)},${dv.getUint32(352, true)} ref ${dv.getUint32(356, true)}`);
        /* Transformed vertices (no vertex stage): the first ones' x, y (NDC), z and 1/w after the bindings. */
        if (dv.getUint32(408, true) === 0 && dv.getUint32(404, true) > 0) {
          let vat = 456;
          for (let k = 0; k < dv.getUint32(400, true); k++) vat += 16 + (dv.getUint32(vat, true) === 1 ? dv.getUint32(vat + 8, true) : 0);
          const stride = 16 + 16 * dv.getUint32(392, true), first = [];
          const shown = globalThis.TRACE_VERTEX_WORDS ? 6 : 3;
          for (let k = 0; k < shown && k < dv.getUint32(404, true) && vat + (k + 1) * stride <= payload.byteLength; k++)
            first.push(Array.from({ length: globalThis.TRACE_VERTEX_WORDS ? stride / 4 : 4 }, (_, i) => dv.getFloat32(vat + k * stride + 4 * i, true).toFixed(3)).join(","));
          console.log(`  vertices ${first.join(" | ")}`);
          if (globalThis.TRACE_VERTEX_WORDS) {
            const kinds = [];
            for (let k = 0, at2 = 456 + (dv.getUint32(456, true) === 0 ? 16 : 0); k < dv.getUint32(400, true); k++) {
              kinds.push(`${dv.getUint32(at2, true)}:${dv.getUint32(at2 + 4, true)}:${dv.getUint32(at2 + 8, true)}:${dv.getUint32(at2 + 12, true)}`);
              at2 += 16 + (dv.getUint32(at2, true) === 1 ? dv.getUint32(at2 + 8, true) : 0);
            }
            console.log(`  bindings (kind:binding:bytes:id) ${kinds.join(" ")} count ${dv.getUint32(400, true)} inputs ${dv.getUint32(392, true)}`);
          }
        }
      }
      if (globalThis.DRAW_TRACE && type === 6 && presents + 1 === globalThis.DRAW_TRACE) {
        /* Diagnostics: each RGBA8 target's channel sums after every draw of one present
         * (TRACE_TARGET=id: that one target, float formats too, with the draw's targets, summed per channel). */
        ex.flush();
        const sums = [];
        const only = globalThis.TRACE_TARGET;
        if (only) {
          const t = ex.textures.get(only);
          const depth16 = t?.format === "depth16unorm";
          const isDepth = t && (t.format === "depth32float" || t.format === "depth32float-stencil8" || depth16);
          const texel = t ? (isDepth ? (depth16 ? 2 : 4) : TEXEL_BYTES[t.format]) : 0;
          if (t && texel) {
            const bytesPerRow = Math.ceil((t.width * texel) / 256) * 256;
            const buffer = device.createBuffer({ size: bytesPerRow * t.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
            const enc = device.createCommandEncoder();
            enc.copyTextureToBuffer({ texture: t.texture, aspect: isDepth ? "depth-only" : "all" }, { buffer, bytesPerRow }, [t.width, t.height]);
            device.queue.submit([enc.finish()]);
            await buffer.mapAsync(GPUMapMode.READ);
            const dv2 = new DataView(buffer.getMappedRange());
            const sum = [0, 0, 0]; /* per channel (depth: the first) */
            let dmin = Infinity, dmax = -Infinity; /* depth: the extremes */
            for (let y = 0; y < t.height; y += 4)
              for (let x = 0; x < t.width; x += 4) {
                const at = y * bytesPerRow + x * texel;
                let c = norm16(t.format, dv2, at);
                if (c) c = [c[0], c[1] ?? 0, c[2] ?? 0];
                else if (isDepth) {
                  const d = depth16 ? dv2.getUint16(at, true) / 65535 : dv2.getFloat32(at, true);
                  dmin = Math.min(dmin, d);
                  dmax = Math.max(dmax, d);
                  c = [1 - d, 0, 0];
                }
                else if (t.format === "rgba16float") c = [0, 2, 4].map((k) => half(dv2.getUint16(at + k, true)));
                else if (t.format === "r16float") c = [half(dv2.getUint16(at, true)), 0, 0];
                else if (t.format === "rg11b10ufloat") { const w = dv2.getUint32(at, true); c = [small(w & 2047, 6), small((w >> 11) & 2047, 6), small(w >>> 22, 5)]; }
                else c = [0, 1, 2].map((k) => dv2.getUint8(at + k));
                for (let k = 0; k < 3; k++) sum[k] += c[k];
              }
            /* TRACE_PIXEL=x,y: that texel's channels too. */
            let pixel = "";
            if (globalThis.TRACE_PIXEL && isDepth) {
              const [px, py] = globalThis.TRACE_PIXEL, at = py * bytesPerRow + px * texel;
              pixel = ` depth ${(depth16 ? dv2.getUint16(at, true) / 65535 : dv2.getFloat32(at, true)).toFixed(5)} min ${dmin.toFixed(5)} max ${dmax.toFixed(5)}`;
            } else if (globalThis.TRACE_PIXEL) {
              const [px, py] = globalThis.TRACE_PIXEL, at = py * bytesPerRow + px * texel;
              const w = dv2.getUint32(at, true);
              pixel = t.format === "rg11b10ufloat" ? ` pixel ${[small(w & 2047, 6), small((w >> 11) & 2047, 6), small(w >>> 22, 5)].map((v) => v.toFixed(4)).join(" ")}`
                : t.format === "rgba16float" ? ` pixel ${[0, 2, 4, 6].map((k) => half(dv2.getUint16(at + k, true)).toFixed(4)).join(" ")}`
                : ` pixel ${norm16(t.format, dv2, at)?.map((v) => v.toFixed(5)).join(" ") ?? `0x${w.toString(16)}`}`;
            }
            buffer.destroy();
            const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
            console.log(`draw ${records} shader ${dv.getUint32(0, true)} target ${only} ${t.format} sum ${sum.map((v) => v.toFixed(1)).join(" ")}${pixel}`);
          }
        }
        for (const [id, t] of only ? [] : ex.textures) {
          if (!t.renderView || !["rgba8unorm", "rgba8unorm-srgb", "bgra8unorm"].includes(t.format)) continue;
          const bytesPerRow = Math.ceil((t.width * 4) / 256) * 256;
          const buffer = device.createBuffer({ size: bytesPerRow * t.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const enc = device.createCommandEncoder();
          enc.copyTextureToBuffer({ texture: t.texture }, { buffer, bytesPerRow }, [t.width, t.height]);
          device.queue.submit([enc.finish()]);
          await buffer.mapAsync(GPUMapMode.READ);
          const src = new Uint8Array(buffer.getMappedRange());
          let sum = 0;
          for (let i = 0; i < src.length; i += 4) sum += src[i] + 3 * src[i + 1] + 7 * src[i + 2];
          buffer.destroy();
          sums.push(`${id}:${t.width}x${t.height}:${sum}`);
        }
        if (!only) {
          const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
          console.log(`draw ${records} shader ${dv.getUint32(0, true)} ${sums.join(" ")}`);
        }
      }
      const e = (byType[type] ??= { n: 0, ms: 0, bytes: 0 });
      e.n++; e.ms += performance.now() - r0; e.bytes += size;
      pos += 8 + size;
      records++;
      /* FLUSH_EVERY=N: submit every N records, as the GPU worker does when it
       * yields mid-frame (the replay otherwise submits at presents). */
      const fromOk = records >= (globalThis.LIVE_FROM ?? 0);
      if (fromOk && globalThis.FLUSH_EVERY && records % globalThis.FLUSH_EVERY === 0) ex.flush();
      if (globalThis.LIVE_CHECK && !dead && fromOk && (type === 8 || (globalThis.FLUSH_EVERY && records % globalThis.FLUSH_EVERY === 0))) {
        ex.flush();
        const t0 = performance.now();
        const ok = await alive();
        const ms = performance.now() - t0;
        if (ms > 100) console.log(`live check: record ${records} (type ${type}) took the GPU ${ms.toFixed(0)} ms`);
        if (ok) lastAlive = records;
        else {
          dead = true;
          console.log(`live check: the device stopped running work between record ${lastAlive} and record ${records} (present ${presents})`);
          break;
        }
      }
      /* Keep the GPU from queueing unbounded work (and frames from piling up). */
      if (type === 8 && presents % 4 === 0) { await device.queue.onSubmittedWorkDone(); await Promise.all(pending.splice(0)); }
    }
    if (eof || dead) break;
    /* The executor copies what it keeps (staging arrays, writeBuffer/
     * writeTexture), so the consumed prefix can be overwritten. */
    buf.copyWithin(0, pos, have);
    have -= pos;
    const { value, done } = await reader.read();
    if (done) { eof = true; continue; }
    if (have + value.byteLength > buf.byteLength) {
      const grown = new Uint8Array(Math.max(buf.byteLength * 2, have + value.byteLength));
      grown.set(buf.subarray(0, have));
      buf = grown;
    }
    buf.set(value, have);
    have += value.byteLength;
  }
  const cpuMs = performance.now() - t0;
  if (globalThis.MEASURED) console.log(`per-shader draw ms: ${JSON.stringify(Object.fromEntries(Object.entries(globalThis.MEASURED).map(([k, v]) => [k, { n: v.n, avg: +(v.ms / v.n).toFixed(3) }])))}`);
  ex.flush();
  await device.queue.onSubmittedWorkDone();
  const elapsed = performance.now() - t0;
  console.log(`prof ${JSON.stringify(ex.prof)}`); console.log(`CPU side ${cpuMs.toFixed(0)} ms; by record type ${JSON.stringify(Object.fromEntries(Object.entries(byType).map(([k, v]) => [k, { n: v.n, ms: Math.round(v.ms), MB: +(v.bytes / 1048576).toFixed(1) }])))}`);
  if (target) readback(presents, true);
  await Promise.all(pending);
  if (globalThis.PASS_TIMER_ON) {
    await new Promise((resolve) => setTimeout(resolve, 1000)); /* the last timestamps' readbacks */
    console.log(`pass times: ${ex.passTimeReport(false)}`);
    /* every pass's total: [ms, passes, draws], to compare two replays of one recording */
    console.log(`pass totals: ${JSON.stringify(Object.fromEntries([...globalThis.PASS_TIMER_ON.totals].map(([k, t]) => [k, [+t.ms.toFixed(3), t.passes, t.draws]])))}`);
  }
  return { records, presents, elapsed, stats: ex.stats, errors, features };
}, { every, at, dumpTargets });
await browser.close();
server.close();

if (lastFrame) writeFrame(`${prefix}.last.ppm`, lastFrame.w, lastFrame.h, lastFrame.b64);
console.log(`replayed ${result.records} records, ${result.presents} presents in ${result.elapsed.toFixed(0)} ms (${adapter}; features ${result.features.join(",") || "none"})`);
console.log(`executor: ${JSON.stringify(result.stats)}`);
for (const e of result.errors) console.log(`WebGPU error: ${e}`);

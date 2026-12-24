/**
 * Differential test of stream output on the GPU (core/gpu/raster3d.c,
 * stream_out_on_gpu; the WGSL form of core/gpu/wgsl.c, Wgsl_Program_Desc
 * .stream_out): tests/raster3d_test.c writes DIR/stream_out.bin, the GPU
 * stream's records as it made them (u32 type, u32 bytes, payload), and
 * DIR/stream_out.json, the vertices the interpreter makes of the same draws
 * and where in the vertex pool they belong. This runs the buffer, pool,
 * shader and dispatch records on WebGPU and compares the pool's words.
 *
 *   VOLAND_SO_VECTORS=DIR build/native-noop/tests/raster3d_test && node tools/stream-out-vectors.mjs DIR
 *   (WGSL_VECTORS_GPU=metal runs on the host GPU instead of SwiftShader)
 */
import { chromium as playwrightChromium } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { guardedChromium } from "./run-guard.mjs";

/* Test browsers go through the GPU sentinel and a reaper (run-guard.mjs). */
const chromium = guardedChromium("stream-out-vectors.mjs", playwrightChromium);

/* core/gpu/gpu_records.h */
const REC_SHADER = 4, REC_BUFFER_CREATE = 9, REC_BUFFER_WRITE = 11, REC_COMPUTE = 12, REC_POOL_WRITE = 14;
const BIND_DATA = 1, BIND_BUFFER = 4;
const SENTINEL = 0xdeadbeef; /* raster3d_test's SO_SENTINEL: words no vertex is stored to */

const dir = process.argv[2];
if (!dir) {
  console.error("usage: node tools/stream-out-vectors.mjs <dir>");
  process.exit(2);
}
const { buffer: poolId, pool_bytes: constantBytes, expected } = JSON.parse(readFileSync(join(dir, "stream_out.json"), "utf8"));
const bin = readFileSync(join(dir, "stream_out.bin"));
const ops = [];
for (let at = 0; at + 8 <= bin.length;) {
  const type = bin.readUInt32LE(at), bytes = bin.readUInt32LE(at + 4), p = at + 8;
  const words = (from, n) => Array.from({ length: n / 4 }, (_, i) => bin.readUInt32LE(from + 4 * i));
  if (type === REC_SHADER) {
    const length = bin.readUInt32LE(p + 4);
    ops.push({ op: "shader", id: bin.readUInt32LE(p), code: bin.toString("utf8", p + 8, p + 8 + length) });
  } else if (type === REC_BUFFER_CREATE) {
    ops.push({ op: "create", id: bin.readUInt32LE(p), bytes: bin.readUInt32LE(p + 4) });
  } else if (type === REC_BUFFER_WRITE) {
    ops.push({ op: "write", id: bin.readUInt32LE(p), offset: bin.readUInt32LE(p + 4), words: words(p + 16, bin.readUInt32LE(p + 8)) });
  } else if (type === REC_POOL_WRITE) {
    ops.push({ op: "pool", offset: bin.readUInt32LE(p), words: words(p + 16, bin.readUInt32LE(p + 4)) });
  } else if (type === REC_COMPUTE) {
    const dispatch = { op: "compute", shader: bin.readUInt32LE(p), grid: words(p + 4, 12), data: [], buffers: [] };
    let b = p + 20;
    for (let i = bin.readUInt32LE(p + 16); i > 0; i--) {
      const [kind, binding, n, id] = words(b, 16);
      b += 16;
      if (kind === BIND_DATA) {
        dispatch.data = words(b, n);
        b += n;
      } else if (kind === BIND_BUFFER) {
        dispatch.buffers.push({ binding, id });
      }
    }
    ops.push(dispatch);
  }
  at = p + bytes;
}

const browser = await chromium.launch({
  channel: "chromium",
  headless: true,
  args: process.env.WGSL_VECTORS_GPU === "metal"
    ? ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"]
    : ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan"],
});
let failed = 0;
try {
  const page = await browser.newPage();
  await page.goto("file:///"); /* a secure context: WebGPU */
  const got = await page.evaluate(async ({ ops, constantBytes, reads, poolId }) => {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("no WebGPU adapter");
    const device = await adapter.requestDevice({
      requiredLimits: { maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage },
    });
    const errors = [];
    device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const constants = device.createBuffer({ size: constantBytes, usage });
    const buffers = new Map(), modules = new Map();
    let dispatches = 0;
    for (const o of ops) {
      if (o.op === "create") buffers.set(o.id, device.createBuffer({ size: o.bytes, usage }));
      else if (o.op === "write") device.queue.writeBuffer(buffers.get(o.id), o.offset, new Uint32Array(o.words));
      else if (o.op === "pool") device.queue.writeBuffer(constants, o.offset, new Uint32Array(o.words));
      else if (o.op === "shader") modules.set(o.id, o.code);
      else if (o.op === "compute") {
        const code = modules.get(o.shader);
        const constantsAt = /@binding\((\d+)\) var<storage, read> P:/.exec(code);
        const data = device.createBuffer({ size: Math.max(16, 4 * o.data.length), usage });
        device.queue.writeBuffer(data, 0, new Uint32Array(o.data));
        const entries = [{ binding: 0, type: "read-only-storage", buffer: data },
          { binding: Number(constantsAt[1]), type: "read-only-storage", buffer: constants },
          ...o.buffers.map((b) => ({ binding: b.binding, type: "storage", buffer: buffers.get(b.id) }))];
        const layout = device.createBindGroupLayout({
          entries: entries.map((e) => ({ binding: e.binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: e.type } })),
        });
        const pipeline = device.createComputePipeline({
          layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
          compute: { module: device.createShaderModule({ code }), entryPoint: "cs" },
        });
        const group = device.createBindGroup({ layout, entries: entries.map((e) => ({ binding: e.binding, resource: { buffer: e.buffer } })) });
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(...o.grid);
        pass.end();
        device.queue.submit([encoder.finish()]);
        dispatches++;
      }
    }
    const results = [];
    for (const r of reads) {
      const read = device.createBuffer({ size: r.bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffers.get(poolId), r.offset, read, 0, r.bytes);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      results.push(Array.from(new Uint32Array(read.getMappedRange())));
    }
    return { results, errors, dispatches };
  }, { ops, constantBytes, poolId, reads: expected.map((e) => ({ offset: e.offset * 4, bytes: e.words.length * 4 })) });
  if (got.errors.length) throw new Error(got.errors[0]);
  if (!got.dispatches) throw new Error("no dispatch in the records");
  expected.forEach((e, k) => {
    const bad = e.words.map((w, i) => i).filter((i) => e.words[i] !== got.results[k][i]);
    const stored = e.words.filter((w) => w !== SENTINEL).length;
    console.log(`${bad.length ? "FAIL" : "ok  "} ${e.what}: ${e.words.length} words, ${stored} of them stored`);
    for (const i of bad.slice(0, 4)) console.log(`  word ${i}: interpreter ${e.words[i].toString(16)} gpu ${got.results[k][i].toString(16)}`);
    if (bad.length) failed++;
  });
} finally {
  await browser.close();
}
process.exit(failed ? 1 : 0);

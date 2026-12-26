/**
 * Unit tests for src/audio/slow-stretch.ts: below-real-time audio is
 * stretched into continuous, unit-gain, edge-free output; a stalled core
 * fades to silence; the rate meter follows the production rate. The choice
 * between plain and stretched playback is tested through the worklet itself
 * (src/audio/ring-processor.ts), in a stand-in for its global scope.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { GRAIN, HOP, type PlaybackMode, RateMeter, type RingAccess, SlowStretch } from "../../src/audio/slow-stretch.ts";

const CAPACITY = 4096;
const BLOCK = 128;

function makeRing(): { ring: RingAccess; write: (frames: number, value: (i: number) => number) => void } {
  const frames = new Float32Array(CAPACITY * 2);
  let w = 0;
  let r = 0;
  const ring: RingAccess = {
    frames,
    capacity: CAPACITY,
    writeIndex: () => w,
    readIndex: () => r,
    setReadIndex: (i) => { r = i >>> 0; },
  };
  const write = (n: number, value: (i: number) => number): void => {
    const space = CAPACITY - ((w - r) >>> 0);
    for (let k = 0; k < Math.min(n, space); k++) {
      frames[((w + k) % CAPACITY) * 2] = value(w + k);
      frames[((w + k) % CAPACITY) * 2 + 1] = value(w + k);
    }
    w = (w + Math.min(n, space)) >>> 0;
  };
  return { ring, write };
}

test("a steady signal produced at 25% speed comes out continuous at unit gain", () => {
  const { ring, write } = makeRing();
  const stretch = new SlowStretch();
  const left = new Float32Array(BLOCK);
  const right = new Float32Array(BLOCK);
  const out: number[] = [];
  let produced = 0;
  for (let t = 0; t < 400; t++) {
    /* 1200-frame bursts at a quarter of the playback rate. */
    while (produced + 1200 <= (t + 1) * BLOCK * 0.25) {
      write(1200, () => 0.5);
      produced += 1200;
    }
    stretch.render(ring, left, right, 0.25);
    out.push(...left);
  }
  /* After the start (a grain to fill, a fade-in), no gaps and the value holds. */
  const settled = out.slice(10 * GRAIN);
  assert.ok(settled.length > 10_000);
  for (const v of settled) assert.ok(Math.abs(v - 0.5) < 1e-3, `sample ${v} should be 0.5`);
});

test("a stalled core fades out instead of looping the last grain", () => {
  const { ring, write } = makeRing();
  const stretch = new SlowStretch();
  const left = new Float32Array(BLOCK);
  const right = new Float32Array(BLOCK);
  write(4000, () => 0.5);
  let last = 0;
  for (let t = 0; t < 300; t++) { /* ~0.8 s with no new input */
    stretch.render(ring, left, right, 0.25);
    last = left[BLOCK - 1] ?? 0;
  }
  assert.equal(last, 0);
});

test("the rate meter follows production", () => {
  const meter = new RateMeter();
  let write = 0;
  let rate = 1;
  for (let t = 0; t < 4000; t++) {
    write += 32; /* 32 frames per 128 played: 25% */
    rate = meter.sample(write, BLOCK);
  }
  assert.ok(Math.abs(rate - 0.25) < 0.01, `rate ${rate}`);
});

test("the stretcher never lets the ring fill up (the core would drop samples)", () => {
  const { ring, write } = makeRing();
  const stretch = new SlowStretch();
  const left = new Float32Array(BLOCK);
  const right = new Float32Array(BLOCK);
  let worst = 0;
  for (let t = 0; t < 2000; t++) {
    write(300, () => 0.25); /* producing faster than the 25% the stretcher assumes */
    stretch.render(ring, left, right, 0.25);
    worst = Math.max(worst, (ring.writeIndex() - ring.readIndex()) >>> 0);
  }
  assert.ok(worst <= 4096 - 1024, `fill reached ${worst}`);
});

test("a ring reset does not count as production", () => {
  const meter = new RateMeter();
  meter.sample(1_000_000, BLOCK);
  meter.sample(1_000_000 + BLOCK, BLOCK);
  assert.ok(meter.sample(0, BLOCK) <= 1, `rate ${meter.rate}`);
});

/* The worklet with the ring the core uses. */
const RING_FRAMES = 8192;
const BLOCKS_PER_SECOND = 48_000 / BLOCK;
const HEADER_BYTES = 8;
const WASM_PAGE = 65536;

interface Processor {
  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean;
  readonly gate: { readonly mode: PlaybackMode };
  readonly dropouts: number;
}
type ProcessorConstructor = new (options: { processorOptions: object }) => Processor;

const registered: ProcessorConstructor[] = [];
Object.assign(globalThis, {
  AudioWorkletProcessor: class { readonly port = { postMessage: (): void => {} }; },
  registerProcessor: (_name: string, ctor: ProcessorConstructor): void => { registered.push(ctor); },
});
await import("../../src/audio/ring-processor.ts");

interface Block {
  readonly mode: PlaybackMode;
  readonly left: Float32Array;
  readonly fill: number;
}

/** The worklet and a core writing `burst` frames of `value` at a time. */
function makeWorklet(burst: number): {
  readonly processor: Processor;
  readonly run: (seconds: number, speed: number, value: number) => Block[];
  readonly dropped: () => number;
} {
  const pages = Math.ceil((HEADER_BYTES + RING_FRAMES * 8) / WASM_PAGE);
  const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true });
  const Ctor = registered[0];
  assert.ok(Ctor);
  const processor = new Ctor({ processorOptions: { memory, ringBase: 0, capacityFrames: RING_FRAMES } });
  const indices = new Uint32Array(memory.buffer, 0, 2);
  const frames = new Float32Array(memory.buffer, HEADER_BYTES, RING_FRAMES * 2);
  let owed = 0;
  let dropped = 0;
  const fillNow = (): number => ((indices[0] ?? 0) - (indices[1] ?? 0)) >>> 0;
  const run = (seconds: number, speed: number, value: number): Block[] =>
    Array.from({ length: Math.round(seconds * BLOCKS_PER_SECOND) }, () => {
      owed += BLOCK * speed;
      for (; owed >= burst; owed -= burst) {
        const fits = Math.min(burst, RING_FRAMES - fillNow());
        dropped += burst - fits;
        const write = indices[0] ?? 0;
        for (let k = 0; k < fits; k++) frames.fill(value, ((write + k) % RING_FRAMES) * 2, ((write + k) % RING_FRAMES) * 2 + 2);
        indices[0] = write + fits;
      }
      const left = new Float32Array(BLOCK);
      processor.process([], [[left, new Float32Array(BLOCK)]]);
      return { mode: processor.gate.mode, left, fill: fillNow() };
    });
  return { processor, run, dropped: () => dropped };
}

const stretched = (blocks: readonly Block[]): number => blocks.filter((b) => b.mode === "stretch").length;
const BURSTS = [240, 1600, 2400, 4800]; // a render block; a 30 and a 20 fps frame; the core's catch-up cap

test("a slow game's bursts are stretched whole: no restarts, gaps or lost sound", () => {
  /* 4800 frames every 150 ms is 2/3 speed. */
  for (const burst of BURSTS) {
    for (const speed of [0.5, 2 / 3, 0.85]) {
      const { run, dropped } = makeWorklet(burst);
      run(3, speed, 0.5);
      const settled = run(20, speed, 0.5);
      assert.equal(stretched(settled), settled.length, `burst ${burst} at ${speed}: left the stretch`);
      for (const { left } of settled) for (const v of left) assert.ok(Math.abs(v - 0.5) < 1e-3, `burst ${burst} at ${speed}: ${v}`);
      assert.equal(dropped(), 0);
      assert.ok(Math.max(...settled.map((b) => b.fill)) >= burst, `burst ${burst} at ${speed}: cut short`);
    }
  }
});

test("a core that stalls a little over 300 ms again and again is slow, not stopped", () => {
  /* One catch-up burst per stall: loading, on a busy machine. */
  for (const stallSeconds of [0.32, 0.36]) {
    const { processor, run } = makeWorklet(4800);
    const speed = 0.1 / stallSeconds;
    run(5, speed, 0.5);
    const before = processor.dropouts;
    const settled = run(20, speed, 0.5);
    assert.equal(stretched(settled), settled.length, `stalls of ${stallSeconds} s: left the stretch`);
    assert.ok(settled.every((b) => b.left.every((v) => v > 0)), `stalls of ${stallSeconds} s: silence`);
    assert.equal(processor.dropouts, before);
  }
});

test("a speed near the limits does not switch back and forth with the bursts", () => {
  const { run } = makeWorklet(2400);
  run(5, 0.93, 0.5);
  const settled = run(20, 0.93, 0.5);
  assert.equal(stretched(settled), settled.length);
});

test("a game at full speed is never stretched, however its sound arrives", () => {
  for (const burst of BURSTS) {
    const { run } = makeWorklet(burst);
    assert.equal(stretched(run(60, 1, 0.5)), 0, `burst ${burst}`);
  }
});

test("after a 5 s pause a full-speed game plays normally at once, without old sound or dropouts", () => {
  for (const burst of BURSTS) {
    const { processor, run } = makeWorklet(burst);
    run(5, 1, 0.5);
    const pause = run(5, 0, 0);
    for (const { left } of pause.slice(BLOCKS_PER_SECOND)) assert.ok(left.every((v) => v === 0), "silent while paused");
    const before = processor.dropouts;
    const resumed = run(10, 1, 0.25);
    assert.equal(stretched(resumed), 0, `burst ${burst}`);
    const start = resumed.findIndex((b) => b.mode === "play");
    assert.ok(start >= 0 && start < BLOCKS_PER_SECOND * 0.15, `starts after ${start} blocks`);
    assert.ok(resumed.slice(0, start).every((b) => b.left.every((v) => v === 0)), "silent until the ring has a cushion");
    /* The largest burst only just covers the time to the next one. */
    if (burst < 4800) {
      assert.equal(processor.dropouts, before, `burst ${burst}`);
      for (const { left } of resumed.slice(start)) for (const v of left) assert.equal(v, 0.25);
    }
  }
});

test("a pause fades the stretched sound out instead of cutting it", () => {
  const { run } = makeWorklet(240);
  assert.ok(stretched(run(5, 0.5, 0.5)) > 0);
  const pause = run(1, 0, 0).flatMap((b) => [...b.left]);
  assert.equal(pause.at(-1), 0);
  for (let i = 1; i < pause.length; i++) assert.ok(Math.abs((pause[i] ?? 0) - (pause[i - 1] ?? 0)) < 0.01, `step at ${i}`);
});

test("a slow game that gets faster keeps no standing backlog", () => {
  for (const burst of [240, 1600, 2400]) {
    const { run } = makeWorklet(burst);
    run(8, 0.5, 0.5);
    run(5, 0.8, 0.5);
    const lowest = Math.min(...run(5, 0.8, 0.5).map((b) => b.fill));
    assert.ok(lowest <= GRAIN + HOP, `burst ${burst}: never below ${lowest}`);
  }
});

test("a slow game that reaches full speed goes back to plain playback and stays there", () => {
  for (const burst of BURSTS) {
    const { run } = makeWorklet(burst);
    assert.ok(stretched(run(8, 0.5, 0.5)) > 0);
    run(8, 1, 0.5);
    assert.equal(stretched(run(20, 1, 0.5)), 0, `burst ${burst}`);
  }
});

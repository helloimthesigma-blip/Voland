/**
 * Persistent shader/pipeline cache format (workers/shader-cache.ts).
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { type PipelineSpec, SHADER_CACHE_VERSION, ShaderCacheStore, applyJournal, parseCache, roundBiasSlope, serializeCache, specKey, wgslHash } from "../../workers/shader-cache.ts";

const SPEC: PipelineSpec = {
  wgsl: wgslHash("@fragment fn fs() {}"),
  vs: null,
  varyings: 2,
  textures: ["F", "uint", "C", "A"],
  targets: [{ format: "rgba8unorm", writeMask: 15, blend: [0, 6, 7, 0, 1, 0] }, { format: null, writeMask: 0, blend: null }],
  depth: { format: "depth24plus-stencil8", test: true, write: false, compare: 3, stencil: null },
};

test("WGSL hashes are stable, 16 hex digits, and tell texts apart", () => {
  assert.equal(wgslHash("abc"), wgslHash("abc"));
  assert.match(wgslHash("abc"), /^[0-9a-f]{16}$/);
  assert.notEqual(wgslHash("abc"), wgslHash("abd"));
  assert.notEqual(wgslHash("ab"), wgslHash("ba"));
});

test("a cache round-trips shaders and pipelines", () => {
  const shaders = new Map([[SPEC.wgsl, "@fragment fn fs() {}"]]);
  const back = parseCache(serializeCache({ shaders, pipelines: [SPEC] }));
  assert.deepEqual([...back.shaders], [...shaders]);
  assert.equal(back.pipelines.length, 1);
  assert.equal(specKey(back.pipelines[0] as PipelineSpec), specKey(SPEC));
});

test("damaged, other-version and orphaned entries are dropped", () => {
  assert.equal(parseCache("{not json").shaders.size, 0);
  assert.equal(parseCache(JSON.stringify({ version: SHADER_CACHE_VERSION + 1, shaders: { a: "x" }, pipelines: [] })).shaders.size, 0);
  /* A pipeline whose shader is not stored cannot be built: dropped. */
  const orphan = parseCache(JSON.stringify({ version: SHADER_CACHE_VERSION, shaders: {}, pipelines: [SPEC] }));
  assert.equal(orphan.pipelines.length, 0);
});

test("slope-scaled depth bias keeps 4 significant bits, so drifting values share pipelines", () => {
  assert.equal(roundBiasSlope(0), 0);
  assert.equal(roundBiasSlope(-0.5), -0.5);
  assert.equal(roundBiasSlope(2), 2);
  /* TOTK's camera-driven slopes: the result stays within 1/32. */
  for (const v of [-0.211111113, -0.511111081, -0.40746069, -0.707460701, 1.37, 1e-5]) {
    assert.ok(Math.abs(roundBiasSlope(v) - v) <= Math.abs(v) / 32);
  }
  /* A sweep of 1000 values in one octave lands on at most 2^4 + 1 keys. */
  const keys = new Set<number>();
  for (let i = 0; i < 1000; i++) keys.add(roundBiasSlope(-(0.5 + i / 2000)));
  assert.ok(keys.size <= 17);
});

test("a journal moves entries to the newest end, adds new ones and skips torn lines", () => {
  const a = { ...SPEC, varyings: 1 }, b = { ...SPEC, varyings: 2 };
  const base = { shaders: new Map([[SPEC.wgsl, "@fragment fn fs() {}"], ["x", "x"]]), pipelines: [a, b] };
  const journal = [JSON.stringify({ p: a }), JSON.stringify({ u: SPEC.wgsl }), JSON.stringify({ s: "y", c: "y" }),
    JSON.stringify({ u: "unknown" }), '{"p":{"wgsl":'].join("\n");
  const back = applyJournal(base, journal);
  assert.deepEqual(back.pipelines.map((p) => p.varyings), [2, 1]);
  assert.deepEqual([...back.shaders.keys()], ["x", SPEC.wgsl, "y"]);
  assert.deepEqual(base.pipelines.map((p) => p.varyings), [1, 2]); /* the argument is left alone */
});

/** An in-memory stand-in for the OPFS calls ShaderCacheStore makes. */
function fakeStorage(files: Map<string, string>): unknown {
  const fileHandle = (name: string): unknown => ({
    getFile: async () => {
      const text = files.get(name);
      if (text === undefined) throw new Error("NotFoundError");
      return { size: text.length, text: async () => text };
    },
    createWritable: async (options?: { keepExistingData?: boolean }) => {
      let text = options?.keepExistingData ? files.get(name) ?? "" : "";
      let at = 0;
      return {
        seek: async (to: number) => { at = to; },
        write: async (t: string) => { text = text.slice(0, at) + t; at += t.length; },
        close: async () => { files.set(name, text); },
      };
    },
  });
  const directory = {
    getFileHandle: async (name: string, options?: { create?: boolean }) => {
      if (!files.has(name)) {
        if (!options?.create) throw new Error("NotFoundError");
        files.set(name, "");
      }
      return fileHandle(name);
    },
  };
  return { getDirectory: async () => ({ getDirectoryHandle: async () => directory }) };
}

async function withStorage(files: Map<string, string>, body: () => Promise<void>): Promise<void> {
  const old = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", { value: { storage: fakeStorage(files) }, configurable: true });
  try {
    await body();
  } finally {
    if (old) Object.defineProperty(globalThis, "navigator", old);
  }
}

const TITLE = "0100000000010000";

test("a session appends what it used to the journal and leaves the cache file alone", async () => {
  const files = new Map<string, string>();
  await withStorage(files, async () => {
    const a = { ...SPEC, varyings: 1 }, b = { ...SPEC, varyings: 2 }, c = { ...SPEC, varyings: 3 };
    const shaders = new Map([[SPEC.wgsl, "@fragment fn fs() {}"], ["x", "x"]]);
    const file = serializeCache({ shaders, pipelines: [a, b, c] });
    files.set(`${TITLE}.json`, file);
    const opened = await ShaderCacheStore.open(TITLE);
    assert.ok(opened);
    opened.store.recordPipeline(a);
    opened.store.recordPipeline(c);
    opened.store.recordPipeline(a); /* once a session: a stays behind c */
    opened.store.recordShader(SPEC.wgsl, "@fragment fn fs() {}");
    opened.store.recordShader("y", "y");
    await opened.store.flush();
    opened.store.recordPipeline(b);
    await opened.store.flush();
    assert.equal(files.get(`${TITLE}.json`), file);
    const again = await ShaderCacheStore.open(TITLE);
    assert.ok(again);
    assert.deepEqual(again.contents.pipelines.map((p) => p.varyings), [1, 3, 2]);
    assert.deepEqual([...again.contents.shaders.keys()], ["x", SPEC.wgsl, "y"]);
  });
});

test("a long journal is folded into the cache file when the title opens", async () => {
  const files = new Map<string, string>();
  await withStorage(files, async () => {
    const shaders = new Map([[SPEC.wgsl, "@fragment fn fs() {}"], ["x", "x"]]);
    files.set(`${TITLE}.json`, serializeCache({ shaders, pipelines: [SPEC] }));
    const line = JSON.stringify({ u: SPEC.wgsl });
    files.set(`${TITLE}.journal`, Array.from({ length: ((4 << 20) / line.length) + 1 }, () => line).join("\n"));
    const opened = await ShaderCacheStore.open(TITLE);
    assert.ok(opened);
    assert.equal(files.get(`${TITLE}.journal`), "");
    assert.deepEqual([...parseCache(files.get(`${TITLE}.json`) ?? "").shaders.keys()], ["x", SPEC.wgsl]);
    assert.deepEqual([...opened.contents.shaders.keys()], ["x", SPEC.wgsl]);
  });
});

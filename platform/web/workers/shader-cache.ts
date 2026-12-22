/**
 * Persistent shader / pipeline cache (§13, DESIGN.md "pipeline cache"):
 * every WGSL module and draw-pipeline description a title used is kept in
 * OPFS, per title, so the next session builds them in the background
 * (createRenderPipelineAsync) before the game asks for them instead of
 * stalling the draw that first needs one.
 *
 * Shader ids in the GPU stream are per-session counters, so everything is
 * keyed by a hash of the WGSL text; a translator change simply produces new
 * hashes (old entries age out). A pipeline spec holds exactly what the
 * executor derives a GPURenderPipelineDescriptor from.
 */

/* 2: draws read constant buffers from the pool (stream version 9).
 * 3: texture helpers follow each texture's use, which changed the text of
 *    nearly every shader: the old entries would be prewarmed for nothing.
 * 4: branches as if / loop instead of the dispatch loop (core/gpu/wgsl.c),
 *    again nearly every shader.
 * 5: pulled vertex programs take the instance of a record that makes
 *    several (stream version 24). */
export const SHADER_CACHE_VERSION = 5;
const CACHE_DIRECTORY = "shader-cache";
/* Bounds per title: the most recently used entries win. */
const MAX_SHADERS = 4096;
const MAX_PIPELINES = 8192;
const FLUSH_DELAY_MS = 5000;
/* The journal is folded into the cache file when a title opens once it is
 * this long. Rewriting the file is what the journal avoids during play:
 * Super Mario Odyssey's is 148 MB (4096 shaders), ~190 ms to serialize on
 * an M1, and each rewrite stalled the GPU worker (frames 150-600 ms). */
const JOURNAL_FOLD_BYTES = 4 << 20;

const FNV32_PRIME = 0x01000193;
const FNV32_OFFSET_A = 0x811c9dc5;
const FNV32_OFFSET_B = 0x050c5d1f; /* a second lane with a different basis */

/** A 64-bit content hash of `text` (two FNV-1a 32 lanes over its UTF-16
 * code units), as 16 hex digits. Pure. */
export function wgslHash(text: string): string {
  let a = FNV32_OFFSET_A, b = FNV32_OFFSET_B;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    a = Math.imul(a ^ c, FNV32_PRIME);
    b = Math.imul(b ^ c ^ (i & 0xff), FNV32_PRIME);
  }
  return (a >>> 0).toString(16).padStart(8, "0") + (b >>> 0).toString(16).padStart(8, "0");
}

export interface TargetSpec {
  readonly format: string | null;
  readonly writeMask: number;
  /** color op/src/dst, alpha op/src/dst; null = no blending. */
  readonly blend: readonly number[] | null;
}

export interface StencilSpec {
  readonly front: readonly number[]; /* compare, fail, depthFail, pass */
  readonly back: readonly number[];
  readonly readMask: number;
  readonly writeMask: number;
}

export interface DepthSpec {
  readonly format: string;
  readonly test: boolean;
  readonly write: boolean;
  readonly compare: number;
  readonly stencil: StencilSpec | null;
  /** Polygon offset: constant (depth units), slope factor, clamp. Absent: none. */
  readonly bias?: readonly number[];
}

/** A GPU vertex stage: its module, how many input vectors each vertex
 * has (after the ids), and the culling the CPU no longer does. */
export interface VertexStageSpec {
  readonly wgsl: string;
  readonly inputs: number;
  readonly cull: number;  /* CULL_* (gpu-records.ts) */
  readonly front: number; /* FRONT_CCW or not */
  /** The inputs are pulled from the data binding: no vertex buffer. */
  readonly pull?: boolean;
}

/** Everything a draw pipeline is built from. */
export interface PipelineSpec {
  readonly wgsl: string;
  /** null: vertices arrive transformed (the pass-through vertex stage). */
  readonly vs: VertexStageSpec | null;
  readonly varyings: number;
  /** Per texture binding: "F" (filtered, float), "C" / "A" (the same as a cube
   * map / an array of them) or its sample type. */
  readonly textures: readonly string[];
  readonly targets: readonly TargetSpec[];
  readonly depth: DepthSpec | null;
  /** Depth clamped, not clipped, at the near and far planes. Absent: clipped. */
  readonly unclippedDepth?: boolean;
  /** A point list (one-pixel points). Absent: a triangle list. */
  readonly points?: boolean;
  /** A triangle strip of indices in this format (its all-ones index restarts it). Absent: a list. */
  readonly strip?: "uint16" | "uint32";
  /** GPU mirrors bound as global memory (version 14): binding number, "w" when written. Absent: none. */
  readonly windows?: readonly string[];
}

/* Significant bits kept of a draw's slope-scaled depth bias. The bias is
 * pipeline state, and a game that derives it from the camera (TOTK's
 * shadow cascades) sets a new value every few frames: unrounded, each one
 * built another pipeline (over 1500 after ten minutes, ~2.7 GB in the GPU
 * process). 4 bits: within 1/32 of the value, a few dozen distinct ones.
 * The constant part (depthBias) is an integer already. */
const DEPTH_BIAS_SLOPE_BITS = 4;

/** `v` rounded to DEPTH_BIAS_SLOPE_BITS significant bits. Pure. */
export function roundBiasSlope(v: number): number {
  if (v === 0 || !Number.isFinite(v)) return v;
  const step = 2 ** (Math.floor(Math.log2(Math.abs(v))) - DEPTH_BIAS_SLOPE_BITS);
  return Math.round(v / step) * step;
}

/** The in-memory and on-disk identity of a spec. Pure. */
export function specKey(spec: PipelineSpec): string {
  return JSON.stringify(spec);
}

function isSpec(value: unknown): value is PipelineSpec {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return typeof v["wgsl"] === "string" && typeof v["varyings"] === "number" &&
    Array.isArray(v["textures"]) && Array.isArray(v["targets"]);
}

export interface CacheContents {
  readonly shaders: ReadonlyMap<string, string>;
  readonly pipelines: readonly PipelineSpec[];
}

/** Parses a stored cache file; damaged or other-version files are empty. Pure. */
export function parseCache(text: string): CacheContents {
  try {
    const raw: unknown = JSON.parse(text);
    if (typeof raw !== "object" || raw === null) return { shaders: new Map(), pipelines: [] };
    const r = raw as Record<string, unknown>;
    if (r["version"] !== SHADER_CACHE_VERSION) return { shaders: new Map(), pipelines: [] };
    const shaders = new Map<string, string>();
    const s = r["shaders"];
    if (typeof s === "object" && s !== null) {
      for (const [hash, code] of Object.entries(s)) if (typeof code === "string") shaders.set(hash, code);
    }
    const p = r["pipelines"];
    const pipelines = Array.isArray(p)
      ? p.filter(isSpec)
        .map((spec): PipelineSpec => ({ ...spec, vs: spec.vs ?? null })) /* caches from before vertex stages */
        .filter((spec) => shaders.has(spec.wgsl) && (!spec.vs || shaders.has(spec.vs.wgsl)))
      : [];
    return { shaders, pipelines };
  } catch {
    return { shaders: new Map(), pipelines: [] };
  }
}

/** `contents` within the bounds, keeping the newest entries (Map/array
 * order is insertion order). Pure. */
export function boundCache(contents: CacheContents): CacheContents {
  const shaders = new Map([...contents.shaders].slice(-MAX_SHADERS));
  const pipelines = contents.pipelines.filter((spec) => shaders.has(spec.wgsl) && (!spec.vs || shaders.has(spec.vs.wgsl)))
    .slice(-MAX_PIPELINES);
  return { shaders, pipelines };
}

/** The file text for `contents`, within the bounds (boundCache). Pure. */
export function serializeCache(contents: CacheContents): string {
  const { shaders, pipelines } = boundCache(contents);
  return JSON.stringify({ version: SHADER_CACHE_VERSION, shaders: Object.fromEntries(shaders), pipelines });
}

/* Journal lines (one JSON object each): {"s": hash, "c": code} a shader,
 * {"u": hash} a stored shader used again, {"p": spec} a pipeline recorded
 * or used again. Each moves its entry to the newest end. */

/** `contents` with the journal `text` applied in order (a torn or damaged
 * line is skipped). Pure. */
export function applyJournal(contents: CacheContents, text: string): CacheContents {
  const shaders = new Map(contents.shaders);
  const pipelines = new Map(contents.pipelines.map((spec) => [specKey(spec), spec]));
  for (const line of text.split("\n")) {
    if (line === "") continue;
    let entry: unknown;
    try {
      entry = JSON.parse(line);
    } catch {
      continue;
    }
    if (typeof entry !== "object" || entry === null) continue;
    const e = entry as Record<string, unknown>;
    const s = e["s"], c = e["c"], u = e["u"], p = e["p"];
    if (typeof s === "string" && typeof c === "string") {
      shaders.delete(s);
      shaders.set(s, c);
    } else if (typeof u === "string") {
      const code = shaders.get(u);
      if (code === undefined) continue;
      shaders.delete(u);
      shaders.set(u, code);
    } else if (isSpec(p)) {
      const spec: PipelineSpec = { ...p, vs: p.vs ?? null };
      const key = specKey(spec);
      pipelines.delete(key);
      pipelines.set(key, spec);
    }
  }
  const kept = [...pipelines.values()].filter((spec) => shaders.has(spec.wgsl) && (!spec.vs || shaders.has(spec.vs.wgsl)));
  return { shaders, pipelines: kept };
}

/** A title's cache in OPFS: the cache file, plus a journal that this
 * session's additions and uses are appended to in batches. */
export class ShaderCacheStore {
  /* Hashes and keys only: the shaders' text (SMO's 148 MB) stays with the
   * contents open() returns, which the prewarm drops when it is done. */
  private shaders = new Set<string>();
  private pipelines = new Set<string>();
  /* Entries this session used: journalled once each, which moves them to
   * the newest end, so the bounds drop what has gone unused longest and
   * the prewarm starts with what the last session drew (first-seen order
   * dropped shaders the title draws every session, and prewarmed other
   * places first). */
  private readonly usedShaders = new Set<string>();
  private readonly usedPipelines = new Set<string>();
  private pending: string[] = [];
  private timer: ReturnType<typeof setTimeout> | null = null;

  private readonly fileName: string;
  private readonly journalName: string;

  private constructor(titleId: string) {
    this.fileName = `${titleId}.json`;
    this.journalName = `${titleId}.journal`;
  }

  /** Opens (and reads) the cache of `titleId`, folding a long journal into
   * the cache file; null without OPFS. */
  static async open(titleId: string): Promise<{ store: ShaderCacheStore; contents: CacheContents } | null> {
    if (!/^[0-9A-F]{16}$/i.test(titleId)) return null;
    const store = new ShaderCacheStore(titleId.toUpperCase());
    const dir = await store.directory();
    if (!dir) return null;
    let contents: CacheContents = { shaders: new Map(), pipelines: [] };
    try {
      const file = await (await dir.getFileHandle(store.fileName)).getFile();
      contents = parseCache(await file.text());
    } catch {
      /* no cache yet */
    }
    let journal = "";
    try {
      journal = await (await (await dir.getFileHandle(store.journalName)).getFile()).text();
    } catch {
      /* no journal yet */
    }
    if (journal !== "") contents = applyJournal(contents, journal);
    if (journal.length >= JOURNAL_FOLD_BYTES) {
      try {
        contents = boundCache(contents);
        const writable = await (await dir.getFileHandle(store.fileName, { create: true })).createWritable();
        await writable.write(serializeCache(contents));
        await writable.close();
        await (await (await dir.getFileHandle(store.journalName, { create: true })).createWritable()).close();
      } catch {
        /* kept as it was: folded again next time */
      }
    }
    store.shaders = new Set(contents.shaders.keys());
    store.pipelines = new Set(contents.pipelines.map(specKey));
    return { store, contents };
  }

  private async directory(): Promise<FileSystemDirectoryHandle | null> {
    if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) return null;
    try {
      const root = await navigator.storage.getDirectory();
      return await root.getDirectoryHandle(CACHE_DIRECTORY, { create: true });
    } catch {
      return null;
    }
  }

  /** Keeps `code` as the newest shader (journalled once a session). */
  recordShader(hash: string, code: string): void {
    if (this.usedShaders.has(hash)) return;
    this.usedShaders.add(hash);
    const known = this.shaders.has(hash);
    this.shaders.add(hash);
    this.append(JSON.stringify(known ? { u: hash } : { s: hash, c: code }));
  }

  /** Keeps `spec` as the newest pipeline (journalled once a session). */
  recordPipeline(spec: PipelineSpec): void {
    const key = specKey(spec);
    if (this.usedPipelines.has(key)) return;
    this.usedPipelines.add(key);
    this.pipelines.add(key);
    this.append(`{"p":${key}}`);
  }

  get size(): { readonly shaders: number; readonly pipelines: number } {
    return { shaders: this.shaders.size, pipelines: this.pipelines.size };
  }

  private append(line: string): void {
    this.pending.push(line);
    if (this.timer === null) this.timer = setTimeout(() => void this.flush(), FLUSH_DELAY_MS);
  }

  /** Appends the lines waiting to the journal. */
  async flush(): Promise<void> {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    if (this.pending.length === 0) return;
    const lines = this.pending;
    this.pending = [];
    const dir = await this.directory();
    if (!dir) return;
    try {
      const handle = await dir.getFileHandle(this.journalName, { create: true });
      const at = (await handle.getFile()).size;
      const writable = await handle.createWritable({ keepExistingData: true });
      await writable.seek(at);
      await writable.write("\n" + lines.join("\n")); /* a line torn by a closed tab ends here */
      await writable.close();
    } catch {
      this.pending = [...lines, ...this.pending]; /* try again with the next addition */
    }
  }
}

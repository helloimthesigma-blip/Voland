#!/usr/bin/env node
/**
 * Runs the JIT micro-benchmark (tests/jit_bench.c, docs/JIT.md) in a
 * worker of headless Chromium, where the JIT's numbers mean what they do
 * in the emulator: Node bounds-checks every memory64 access and Chromium
 * does not, so Node's ns per instruction are not the browser's.
 *
 *   node tools/jit-bench.mjs [--build-dir DIR] [NAME=VALUE]... [iterations]
 *
 * DIR defaults to ../../build/web; build the worker first with
 * `cmake --build build/web --target jit_bench_web`. The page is served
 * cross-origin isolated (the core is built with shared memory). Prints
 * the benchmark's own lines.
 */
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium as playwrightChromium } from "@playwright/test";

import { guardedChromium } from "./run-guard.mjs";

/* Test browsers go through the GPU sentinel and a reaper (run-guard.mjs). */
const chromium = guardedChromium("jit-bench.mjs", playwrightChromium);

const HERE = fileURLToPath(new URL(".", import.meta.url));
const TIMEOUT_MS = 600_000;
const TYPES = { ".js": "text/javascript", ".wasm": "application/wasm", ".html": "text/html" };

function parseArgs(argv) {
  let buildDir = resolve(HERE, "../../../build/web");
  const args = [];
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--build-dir") buildDir = resolve(argv[++i] ?? "");
    else if (/^(\d+|\w+=.*)$/.test(argv[i])) args.push(argv[i]);
    else throw new Error(`unknown argument ${argv[i]}`);
  }
  return { dir: join(buildDir, "tests/jit_wasm"), args };
}

/* The worker: the benchmark's prints go to the page, which logs them. The
 * core's EXPORT_NAME (CMakeLists.txt) also names the settings object. */
function workerSource(args) {
  return `self.createVolandCoreModule = { arguments: ${JSON.stringify(args)}, print: (t) => postMessage(String(t)), printErr: (t) => postMessage(String(t)),
    onExit: (code) => postMessage("__exit " + code), quit: (code) => postMessage("__exit " + code) };
importScripts("jit_bench_web.js");`;
}

const PAGE = `<!doctype html><meta charset="utf-8"><script>
const w = new Worker("run.js");
w.onmessage = (e) => console.log(e.data);
w.onerror = (e) => console.log("__error " + e.message);
</script>`;

async function main() {
  const { dir, args } = parseArgs(process.argv.slice(2));
  const server = createServer(async (req, res) => {
    const path = new URL(req.url ?? "/", "http://localhost").pathname;
    const headers = { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" };
    try {
      if (path === "/" || path === "/index.html") {
        res.writeHead(200, { ...headers, "Content-Type": TYPES[".html"] }).end(PAGE);
      } else if (path === "/run.js") {
        res.writeHead(200, { ...headers, "Content-Type": TYPES[".js"] }).end(workerSource(args));
      } else {
        const name = path.slice(1);
        if (!/^jit_bench_web\.(js|wasm)$/.test(name)) throw new Error("not served");
        const ext = name.slice(name.lastIndexOf("."));
        res.writeHead(200, { ...headers, "Content-Type": TYPES[ext] }).end(await readFile(join(dir, name)));
      }
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise((ok) => server.listen(0, "127.0.0.1", () => ok(undefined)));
  const address = server.address();
  const port = typeof address === "object" && address ? address.port : 0;
  const browser = await chromium.launch({ args: ["--enable-unsafe-webgpu"] });
  try {
    const page = await browser.newPage();
    const done = new Promise((ok, fail) => {
      page.on("console", (m) => {
        const text = m.text();
        if (text.startsWith("__exit")) ok(Number(text.split(" ")[1]));
        else if (/^\[jit_bench\] \d+ regions compiled/.test(text)) { /* the last line: main has returned */
          console.log(text);
          ok(0);
        } else if (text.startsWith("__error")) fail(new Error(text));
        else console.log(text);
      });
      setTimeout(() => fail(new Error("timed out")), TIMEOUT_MS).unref(); /* not what keeps the process alive */
    });
    await page.goto(`http://127.0.0.1:${port}/`);
    const code = await done;
    process.exitCode = code;
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((e) => {
  console.error(e instanceof Error ? e.message : e);
  process.exitCode = 1;
});

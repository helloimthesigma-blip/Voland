#!/usr/bin/env node
/**
 * Wireless play between two tabs of one browser (§20, NEXT.md §2): both
 * load the same game with ?wireless=ROOM, so the page's transport
 * (src/net/wireless.ts) joins them over a BroadcastChannel and WebRTC,
 * and each tab follows its own drive file - the same commands as
 * perf.mjs's --drive (press KEY [MS], keydown, keyup, sleep MS, shot
 * FILE, go), read as the file grows, so a session can be steered live.
 *
 *   node tools/wireless-pair.mjs --game G.nca --drive-a A.txt --drive-b B.txt
 *        [--system-file F]... [--room NAME] [--codes] [--url-params a=1&b=2] [--no-build] [--headed]
 *
 * --codes: no room; the tabs connect as players on two machines would,
 * through the Play together tab's invitation and reply codes (A hosts).
 *
 * Prints each tab's [wireless]/[ldn] lines and its errors, prefixed A or B.
 * Ends when both drive files reached "go".
 */
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { createServer } from "node:net";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "@playwright/test";

const WEB_DIR = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"];
const VIEWPORT = { width: 1280, height: 800 };
const PRESS_MS = 150;
const POLL_MS = 200;
const LOAD_TIMEOUT_MS = 600_000;
const SERVER_TIMEOUT_MS = 60_000;

function parseArgs(argv) {
  const opts = { game: "", driveA: "", driveB: "", systemFiles: [], room: "pair", codes: false, urlParams: "", build: true,
                 headed: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i], next = () => argv[++i];
    if (a === "--game") opts.game = next();
    else if (a === "--drive-a") opts.driveA = next();
    else if (a === "--drive-b") opts.driveB = next();
    else if (a === "--system-file") opts.systemFiles.push(next());
    else if (a === "--room") opts.room = next();
    else if (a === "--codes") opts.codes = true;
    else if (a === "--url-params") opts.urlParams = next();
    else if (a === "--no-build") opts.build = false;
    else if (a === "--headed") opts.headed = true;
    else throw new Error(`unknown argument ${a}`);
  }
  if (!opts.game || !opts.driveA || !opts.driveB) throw new Error("--game, --drive-a and --drive-b are required");
  return opts;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function freePort() {
  return new Promise((resolvePort) => {
    const server = createServer();
    server.listen(0, () => {
      const { port } = server.address();
      server.close(() => resolvePort(port));
    });
  });
}

async function waitForUrl(url, timeoutMs) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    try {
      if ((await fetch(url)).ok) return;
    } catch { /* not up yet */ }
    await sleep(POLL_MS);
  }
  throw new Error(`${url} did not come up`);
}

function run(cmd, args) {
  return new Promise((ok, fail) => {
    const child = spawn(cmd, args, { cwd: WEB_DIR, stdio: "inherit" });
    child.on("exit", (code) => (code === 0 ? ok() : fail(new Error(`${cmd} exited ${code}`))));
  });
}

async function loadGame(page, label, url, opts) {
  page.on("console", (m) => {
    const text = m.text();
    if (/\[wireless\]|\[ldn\]|\[bsd\]|\[ipc\]|svcBreak|crash|\[ERROR\]/.test(text)) console.log(`${label}: ${text}`);
  });
  page.on("pageerror", (e) => console.log(`${label}: page error ${e.message}`));
  await page.goto(url);
  await page.getByTestId("load-panel").waitFor({ timeout: SERVER_TIMEOUT_MS });
  for (const file of opts.systemFiles) {
    await page.getByTestId("system-input").setInputFiles(file);
    await page.getByTestId("system-result").filter({ hasNotText: /Adding|Scanning/ })
      .waitFor({ state: "attached", timeout: SERVER_TIMEOUT_MS });
  }
  await page.getByTestId("load-input").setInputFiles(opts.game);
  await page.getByTestId("load-success").waitFor({ timeout: LOAD_TIMEOUT_MS });
  console.log(`${label}: game loaded`);
}

/* The Play together tab's codes: A invites, B replies, A connects. */
async function exchangeCodes(host, guest) {
  for (const page of [host, guest]) await page.getByTestId("tab-wireless").click();
  await host.getByTestId("wireless-invite").click();
  const invite = await host.getByTestId("wireless-invite-code").inputValue({ timeout: SERVER_TIMEOUT_MS });
  await guest.getByTestId("wireless-invite-in").fill(invite);
  await guest.getByTestId("wireless-answer").click();
  const reply = await guest.getByTestId("wireless-reply-code").inputValue({ timeout: SERVER_TIMEOUT_MS });
  await host.getByTestId("wireless-reply-in").fill(reply);
  await host.getByTestId("wireless-connect").click();
  await host.locator('[data-testid="wireless-peers"] li[data-state="open"]').waitFor({ timeout: SERVER_TIMEOUT_MS });
  console.log(`codes: connected (invitation ${invite.length} chars, reply ${reply.length})`);
  /* Back to the game: its tab, and keys to it rather than a focused field. */
  for (const page of [host, guest]) {
    await page.getByTestId("tab-games").click();
    await page.evaluate(() => document.activeElement?.blur?.());
  }
}

/* Follows a drive file as it grows; resolves at "go". */
async function drive(page, label, file) {
  let done = 0;
  for (;;) {
    let lines = [];
    try {
      lines = readFileSync(file, "utf8").split("\n").map((l) => l.trim()).filter(Boolean);
    } catch { /* not written yet */ }
    if (done >= lines.length) {
      await sleep(POLL_MS);
      continue;
    }
    const [cmd, arg, arg2] = lines[done].split(/\s+/);
    if (cmd === "go") return;
    if (cmd === "press") {
      await page.keyboard.down(arg);
      await sleep(Number(arg2 ?? PRESS_MS));
      await page.keyboard.up(arg);
    } else if (cmd === "keydown") {
      await page.keyboard.down(arg);
    } else if (cmd === "keyup") {
      await page.keyboard.up(arg);
    } else if (cmd === "sleep") {
      await sleep(Number(arg));
    } else if (cmd === "shot") {
      await page.getByTestId("screen").scrollIntoViewIfNeeded();
      const box = await page.getByTestId("screen").boundingBox();
      if (box) await page.screenshot({ clip: box, path: arg });
    }
    console.log(`${label}: drive ${++done} done ${lines[done - 1]}`);
  }
}

const opts = parseArgs(process.argv.slice(2));
if (opts.build) await run("npx", ["vite", "build", "--logLevel", "warn"]);
const port = await freePort();
const preview = spawn("npx", ["vite", "preview", "--port", String(port), "--strictPort"], { cwd: WEB_DIR, stdio: "ignore" });
const browser = await chromium.launch({ channel: "chromium", headless: !opts.headed, args: GPU_ARGS });
try {
  const base = `http://localhost:${port}/`;
  await waitForUrl(base, SERVER_TIMEOUT_MS);
  const params = [opts.codes ? "" : `wireless=${encodeURIComponent(opts.room)}`, opts.urlParams].filter(Boolean).join("&");
  const url = `${base}${params ? `?${params}` : ""}`;
  const context = await browser.newContext({ viewport: VIEWPORT }); /* one context: the tabs share BroadcastChannel */
  const a = await context.newPage(), b = await context.newPage();
  await Promise.all([loadGame(a, "A", url, opts), loadGame(b, "B", url, opts)]);
  if (opts.codes) await exchangeCodes(a, b);
  await Promise.all([drive(a, "A", opts.driveA), drive(b, "B", opts.driveB)]);
} finally {
  await browser.close();
  preview.kill();
}

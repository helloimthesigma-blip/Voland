import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { type Page, expect, test } from "@playwright/test";

import { CHUNK_BYTES, STORED_PLAN_END, parseStoredPlan } from "../workers/savestate.ts";

/**
 * Save states across a page reload: a state saved in one session is
 * listed - and loads - when the same game is loaded again in the next
 * (src/ui/SaveStates.tsx lists the running title's states).
 */
const CORE_JS = fileURLToPath(new URL("../public/core/switch_core.js", import.meta.url));
test.skip(!existsSync(CORE_JS), "core not staged: run `cmake --build --preset web` first");

test("a save state from the last session is listed and loads", async ({ page }) => {
  const demo = readFileSync(new URL("../public/demo/hello.nro", import.meta.url));
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("load-input").setInputFiles({ name: "hello.nro", mimeType: "application/octet-stream", buffer: demo });
  await page.getByTestId("state-save").click();
  await expect(page.getByTestId("state-status")).toContainText("State saved", { timeout: 30_000 });
  await expect(page.getByTestId("state-entry")).toHaveCount(1);

  await page.reload();
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("load-input").setInputFiles({ name: "hello.nro", mimeType: "application/octet-stream", buffer: demo });
  await expect(page.getByTestId("state-entry")).toHaveCount(1, { timeout: 20_000 });
  await page.getByTestId("state-load").first().click();
  await expect(page.getByTestId("state-status")).toContainText("Back at", { timeout: 30_000 });
});

test("a state just saved is on top of the list as soon as it can be loaded", async ({ page }) => {
  const demo = readFileSync(new URL("../public/demo/hello.nro", import.meta.url));
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("load-input").setInputFiles({ name: "hello.nro", mimeType: "application/octet-stream", buffer: demo });
  await page.getByTestId("state-save").click();
  await expect(page.getByTestId("state-entry")).toHaveCount(1, { timeout: 30_000 });
  /* The second save: how many states are listed at the very moment the
   * buttons work again. */
  const listed = page.evaluate(() => new Promise<number>((resolve) => {
    const panel = document.querySelector("[data-testid=save-states]");
    const save = panel?.querySelector<HTMLButtonElement>("[data-testid=state-save]");
    if (!panel || !save) { resolve(-1); return; }
    let saving = false;
    const observer = new MutationObserver(() => {
      if (save.disabled) { saving = true; return; }
      if (!saving) return;
      observer.disconnect();
      resolve(panel.querySelectorAll("[data-testid=state-entry]").length);
    });
    observer.observe(panel, { subtree: true, childList: true, attributes: true });
    save.click();
  }));
  expect(await listed).toBe(2);
});

test("another game's state is refused with the reason", async ({ page }) => {
  const demo = readFileSync(new URL("../public/demo/hello.nro", import.meta.url));
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("load-input").setInputFiles({ name: "hello.nro", mimeType: "application/octet-stream", buffer: demo });
  await page.getByTestId("state-save").click();
  await expect(page.getByTestId("state-status")).toContainText("State saved", { timeout: 30_000 });
  /* Another game's state: its plan's program id (workers/savestate.ts:
   * a 16-byte header, then the plan with the id at byte 8) changed. */
  await page.evaluate(async () => {
    const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle("savestates");
    for await (const [name, handle] of dir.entries()) {
      if (!name.endsWith(".vstate") || handle.kind !== "file") continue;
      const file = await (handle as FileSystemFileHandle).getFile();
      const bytes = new Uint8Array(await file.arrayBuffer());
      bytes[16 + 8] ^= 0xff;
      const writable = await (handle as FileSystemFileHandle).createWritable();
      await writable.write(bytes);
      await writable.close();
    }
  });
  await page.getByTestId("state-load").first().click();
  await expect(page.getByTestId("state-status")).toContainText("different game", { timeout: 30_000 });
});

test("states of other versions are deleted together, this version's stay", async ({ page }) => {
  const demo = readFileSync(new URL("../public/demo/hello.nro", import.meta.url));
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("load-input").setInputFiles({ name: "hello.nro", mimeType: "application/octet-stream", buffer: demo });
  for (let saved = 1; saved <= 3; saved++) {
    await page.getByTestId("state-save").click();
    await expect(page.getByTestId("state-entry")).toHaveCount(saved, { timeout: 30_000 });
  }
  await expect(page.getByTestId("state-clear-stale")).toHaveCount(0);
  /* Two of them get another build's key (workers/savestate.ts: a 16-byte
   * header, then the plan with the key at byte 60). */
  await page.evaluate(async () => {
    const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle("savestates");
    let changed = 0;
    for await (const [name, handle] of dir.entries()) {
      if (!name.endsWith(".vstate") || handle.kind !== "file" || changed === 2) continue;
      const file = await (handle as FileSystemFileHandle).getFile();
      const bytes = new Uint8Array(await file.arrayBuffer());
      bytes[16 + 60] ^= 0xff;
      const writable = await (handle as FileSystemFileHandle).createWritable();
      await writable.write(bytes);
      await writable.close();
      changed++;
    }
  });
  await page.reload();
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("load-input").setInputFiles({ name: "hello.nro", mimeType: "application/octet-stream", buffer: demo });
  await expect(page.getByTestId("state-stale")).toHaveCount(2, { timeout: 20_000 });

  page.once("dialog", (dialog) => void dialog.dismiss());
  await page.getByTestId("state-clear-stale").click();
  await expect(page.getByTestId("state-entry")).toHaveCount(3);

  page.once("dialog", (dialog) => void dialog.accept());
  await page.getByTestId("state-clear-stale").click();
  await expect(page.getByTestId("state-entry")).toHaveCount(1);
  await expect(page.getByTestId("state-stale")).toHaveCount(0);
  await expect(page.getByTestId("state-clear-stale")).toHaveCount(0);
});

test("the older states go together and the newest three stay", async ({ page }) => {
  const demo = readFileSync(new URL("../public/demo/hello.nro", import.meta.url));
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("load-input").setInputFiles({ name: "hello.nro", mimeType: "application/octet-stream", buffer: demo });
  for (let saved = 1; saved <= 5; saved++) {
    await expect(page.getByTestId("state-clear-older")).toHaveCount(saved > 4 ? 1 : 0);
    await page.getByTestId("state-save").click();
    await expect(page.getByTestId("state-entry")).toHaveCount(saved, { timeout: 30_000 });
  }
  await expect(page.getByTestId("state-clear-older")).toContainText("Delete 2 older");
  const newest = await page.getByTestId("state-entry").locator(".voland-state-meta").allTextContents();

  page.once("dialog", (dialog) => void dialog.dismiss());
  await page.getByTestId("state-clear-older").click();
  await expect(page.getByTestId("state-entry")).toHaveCount(5);

  page.once("dialog", (dialog) => void dialog.accept());
  await page.getByTestId("state-clear-older").click();
  await expect(page.getByTestId("state-entry")).toHaveCount(3);
  expect(await page.getByTestId("state-entry").locator(".voland-state-meta").allTextContents()).toEqual(newest.slice(0, 3));
  await expect(page.getByTestId("state-clear-older")).toHaveCount(0);

  /* And in the storage, not only in the list. */
  await expect.poll(() => page.evaluate(async () => {
    const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle("savestates");
    let files = 0;
    for await (const [name] of dir.entries()) if (name.endsWith(".vstate")) files++;
    return files;
  }), { timeout: 20_000 }).toBe(3);
});

test("a state whose save never finished is removed when the page opens", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  const files = (write: boolean): Promise<readonly string[]> => page.evaluate(async (make) => {
    const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle("savestates", { create: true });
    if (make) await dir.getFileHandle("auto-0100000000000000-torn.vstate", { create: true });
    const names: string[] = [];
    for await (const [name] of dir.entries()) names.push(name);
    return names;
  }, write);
  expect(await files(true)).toHaveLength(1);
  await page.reload();
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await expect.poll(() => files(false), { timeout: 20_000 }).toHaveLength(0);
});

/** The demo started, and one state of it saved. */
async function saveDemoState(page: Page): Promise<void> {
  const demo = readFileSync(new URL("../public/demo/hello.nro", import.meta.url));
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("load-input").setInputFiles({ name: "hello.nro", mimeType: "application/octet-stream", buffer: demo });
  await page.getByTestId("state-save").click();
  await expect(page.getByTestId("state-status")).toContainText("State saved", { timeout: 30_000 });
}

test("a state file cut short is refused and the game goes on", async ({ page }) => {
  await saveDemoState(page);
  await page.evaluate(async () => {
    const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle("savestates");
    for await (const [name, handle] of dir.entries()) {
      if (!name.endsWith(".vstate") || handle.kind !== "file") continue;
      const size = (await (handle as FileSystemFileHandle).getFile()).size;
      const writable = await (handle as FileSystemFileHandle).createWritable({ keepExistingData: true });
      await writable.truncate(size - 1);
      await writable.close();
    }
  });
  const before = await page.getByTestId("run-state").textContent();
  await page.getByTestId("state-load").first().click();
  await expect(page.getByTestId("state-status")).toContainText("damaged", { timeout: 30_000 });
  await expect(page.getByTestId("run-state")).toHaveText(before ?? "");
  await expect(page.getByTestId("crash-recover")).toHaveCount(0);
  /* The core is as it was: another state is saved. */
  await page.getByTestId("state-save").click();
  await expect(page.getByTestId("state-entry")).toHaveCount(2, { timeout: 30_000 });
});

test("a state that breaks off half-way: the page says to load it again and offers nothing that cannot work", async ({ page }) => {
  await saveDemoState(page);
  const head = await page.evaluate(async (bytes) => {
    const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle("savestates");
    for await (const [name, handle] of dir.entries()) {
      if (!name.endsWith(".vstate") || handle.kind !== "file") continue;
      return Array.from(new Uint8Array(await (await (handle as FileSystemFileHandle).getFile()).slice(0, bytes).arrayBuffer()));
    }
    return [];
  }, STORED_PLAN_END);
  const ranges = parseStoredPlan(new Uint8Array(head))?.ranges.length ?? 0;
  expect(ranges).toBeGreaterThan(0);
  /* The first compressed chunk becomes nonsense; every size stays right
   * (workers/savestate.ts: bitmaps with their lengths, then the chunks
   * with theirs; one of CHUNK_BYTES is not compressed). */
  const spoiled = await page.evaluate(async ({ start, count, chunk }) => {
    const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle("savestates");
    for await (const [name, handle] of dir.entries()) {
      if (!name.endsWith(".vstate") || handle.kind !== "file") continue;
      const bytes = new Uint8Array(await (await (handle as FileSystemFileHandle).getFile()).arrayBuffer());
      const view = new DataView(bytes.buffer);
      let at = start;
      for (let r = 0; r < count; r++) at += 4 + view.getUint32(at, true);
      while (at < bytes.length && view.getUint32(at, true) === chunk) at += 4 + chunk;
      const kept = view.getUint32(at, true);
      const writable = await (handle as FileSystemFileHandle).createWritable({ keepExistingData: true });
      await writable.write({ type: "write", position: at + 4, data: new Uint8Array(kept).fill(0xff) });
      await writable.close();
      return kept;
    }
    return 0;
  }, { start: STORED_PLAN_END, count: ranges, chunk: CHUNK_BYTES });
  expect(spoiled).toBeGreaterThan(0);

  await page.getByTestId("state-load").first().click();
  await expect(page.getByTestId("state-status")).toContainText("reload the page", { timeout: 30_000 });
  await expect(page.getByTestId("crash-recover")).toContainText("Reload the page to go on");
  await expect(page.getByTestId("crash-go-back")).toHaveCount(0);

  await page.reload();
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  const demo = readFileSync(new URL("../public/demo/hello.nro", import.meta.url));
  await page.getByTestId("load-input").setInputFiles({ name: "hello.nro", mimeType: "application/octet-stream", buffer: demo });
  await expect(page.getByTestId("state-entry")).toHaveCount(1, { timeout: 20_000 });
  await expect(page.getByTestId("crash-recover")).toHaveCount(0);
});

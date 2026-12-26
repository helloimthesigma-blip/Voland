import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { type Page, expect, test } from "@playwright/test";

import { writeSaveArchive } from "../bindings/save-archive.ts";
import { tarNameOfSave, writeTar } from "../workers/save-store.ts";
import { openAdvanced, openTab } from "./tabs.ts";

/**
 * The save browser (§15): a restored backup shows up per game with its
 * files; a file added through the browser is stored (it is there after a
 * reload) and can be deleted again.
 */
const CORE_JS = fileURLToPath(new URL("../public/core/switch_core.js", import.meta.url));
test.skip(!existsSync(CORE_JS), "core not staged: run `cmake --build --preset web` first");

/* A Player save of program 010013C00E930000 for user 1. */
const NAME = `01-${"0000930ec0130001"}${"0100444e414c4f560100000000000000"}${"0000000000000000"}01${"00".repeat(31)}`;

test("save browser lists, edits and keeps a game's save files", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  const archive = writeSaveArchive(new Map([
    ["/user1.dat", new TextEncoder().encode('{"playerData":{}}')],
    ["/Restore_Points1/restoreData1.dat", new Uint8Array(40)],
  ]));
  const tar = writeTar(new Map([[tarNameOfSave(NAME), archive]]));
  const saves = page.getByTestId("saves");
  await openTab(page, "saves");
  await page.getByTestId("saves-import-input").setInputFiles({ name: "backup.tar", mimeType: "application/x-tar", buffer: Buffer.from(tar) });
  /* The CPU worker may still be starting (a cold dev server compiles it). */
  await expect(page.getByTestId("saves-note")).toContainText("Imported 1 save", { timeout: 30_000 });

  const entry = page.locator(`[data-save="${NAME}"]`);
  await expect(entry).toContainText("010013C00E930000");
  await expect(entry).toContainText("2 files");
  await entry.locator(".voland-save-head").click();
  const browser = page.getByTestId("save-browser");
  await expect(browser.locator('[data-path="/user1.dat"]')).toBeVisible();
  await expect(browser.locator('[data-path="/Restore_Points1/restoreData1.dat"]')).toBeVisible();

  await page.getByTestId("save-add-input").setInputFiles({ name: "user2.dat", mimeType: "application/octet-stream", buffer: Buffer.from("{}") });
  await expect(page.getByTestId("saves-note")).toContainText("Added 1 file");
  await expect(browser.locator('[data-path="/user2.dat"]')).toContainText("updated");
  await expect(page.getByTestId("save-status")).toContainText("✓ Added 1 file");

  await page.reload();
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await openTab(page, "saves");
  await expect(page.locator(`[data-save="${NAME}"]`)).toContainText("3 files");
  await page.locator(`[data-save="${NAME}"] .voland-save-head`).click();
  await page.locator('[data-path="/user2.dat"] [data-testid="save-delete-path"]').click();
  await expect(page.getByTestId("saves-note")).toContainText("Deleted /user2.dat");

  page.once("dialog", (dialog) => void dialog.accept());
  await page.getByTestId("save-delete").click();
  await expect(page.getByTestId("saves-note")).toContainText("Save deleted");
  await expect(page.locator(`[data-save="${NAME}"]`)).toHaveCount(0);
});

/** The page's own message for a save restored from `files`. */
async function restoreBackup(page: Page, files: ReadonlyMap<string, Uint8Array>): Promise<void> {
  const tar = writeTar(new Map([[tarNameOfSave(NAME), writeSaveArchive(files)]]));
  await openTab(page, "saves");
  await page.getByTestId("saves-import-input").setInputFiles({ name: "backup.tar", mimeType: "application/x-tar", buffer: Buffer.from(tar) });
  await expect(page.getByTestId("saves-note")).toContainText("Imported 1 save", { timeout: 30_000 });
}

test("an edit is still there when the save is closed and opened again, and the next edit keeps it", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await restoreBackup(page, new Map([["/user1.dat", new Uint8Array(4)]]));
  const entry = page.locator(`[data-save="${NAME}"]`);
  const head = entry.locator(".voland-save-head");
  await head.click();
  await page.getByTestId("save-add-input").setInputFiles({ name: "user2.dat", mimeType: "application/octet-stream", buffer: Buffer.from("{}") });
  await expect(page.getByTestId("saves-note")).toContainText("Added 1 file");
  await expect(entry).toContainText("2 files");
  await head.click();
  await expect(page.getByTestId("save-browser")).toHaveCount(0);
  await head.click();
  await expect(page.locator('[data-path="/user2.dat"]')).toBeVisible();
  await page.getByTestId("save-add-input").setInputFiles({ name: "user3.dat", mimeType: "application/octet-stream", buffer: Buffer.from("{}") });
  await expect(page.locator('[data-path="/user3.dat"]')).toBeVisible();

  await page.reload();
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await openTab(page, "saves");
  await expect(entry).toContainText("3 files");
});

test("an edit changes the save as it is stored now, not as the list showed it", async ({ page, context }) => {
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await restoreBackup(page, new Map([["/user1.dat", new Uint8Array(4)]]));
  await page.locator(`[data-save="${NAME}"] .voland-save-head`).click();
  /* The save grows behind the open list (here from a second tab; a running game does the same). */
  const other = await context.newPage();
  await other.goto("/");
  await expect(other.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await restoreBackup(other, new Map([["/user1.dat", new Uint8Array(4)], ["/progress.dat", new Uint8Array(9)]]));
  await other.close();
  await page.getByTestId("save-add-input").setInputFiles({ name: "user2.dat", mimeType: "application/octet-stream", buffer: Buffer.from("{}") });
  await expect(page.locator('[data-path="/user2.dat"]')).toBeVisible();
  await expect(page.locator('[data-path="/progress.dat"]')).toBeVisible();
});

test("a game starts from the saves in browser storage, not from what a save state brought back", async ({ page }) => {
  const demo = readFileSync(new URL("../public/demo/hello.nro", import.meta.url));
  const start = async (): Promise<void> => {
    await openTab(page, "games");
    await page.getByTestId("load-input").setInputFiles({ name: "hello.nro", mimeType: "application/octet-stream", buffer: demo });
  };
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await start();
  await page.getByTestId("state-save").click();
  await expect(page.getByTestId("state-status")).toContainText("State saved", { timeout: 30_000 });
  /* Another game's save, newer than the state, which rolls it back. */
  await restoreBackup(page, new Map([["/user1.dat", new Uint8Array(4)]]));
  await openTab(page, "games");
  await page.getByTestId("state-load").first().click();
  await expect(page.getByTestId("state-status")).toContainText("Back at", { timeout: 30_000 });
  const restored = page.waitForEvent("console", { predicate: (m) => m.text().includes("restored 1 game save(s)"), timeout: 30_000 });
  await start();
  await restored;
});

test("a save deleted and an SD card file added since a save state stay so when a game starts after it", async ({ page }) => {
  const demo = { name: "hello.nro", mimeType: "application/octet-stream", buffer: readFileSync(new URL("../public/demo/hello.nro", import.meta.url)) };
  const logged = (text: string): Promise<unknown> =>
    page.waitForEvent("console", { predicate: (m) => m.text().includes(text), timeout: 30_000 });
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await restoreBackup(page, new Map([["/user1.dat", new Uint8Array(4)]]));
  await openTab(page, "games");
  await page.getByTestId("load-input").setInputFiles(demo);
  await page.getByTestId("state-save").click();
  await expect(page.getByTestId("state-status")).toContainText("State saved", { timeout: 30_000 });
  await openAdvanced(page);
  await page.getByTestId("sd-input").setInputFiles({ ...demo, name: "added.nro" });
  await expect(page.getByTestId("sd-result")).toContainText("/switch/added.nro");
  await openTab(page, "saves");
  await page.locator(`[data-save="${NAME}"] .voland-save-head`).click();
  page.once("dialog", (dialog) => void dialog.accept());
  await page.getByTestId("save-delete").click();
  await expect(page.getByTestId("saves-note")).toContainText("Save deleted");

  /* In a page that never saw the deletion. */
  await page.reload();
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await openTab(page, "games");
  await page.getByTestId("load-input").setInputFiles(demo);
  await page.getByTestId("state-load").first().click();
  await expect(page.getByTestId("state-status")).toContainText("Back at", { timeout: 30_000 });
  const done = Promise.all([logged("SD card: restored 1 file(s)"), logged("1 save(s) of the save state's time")]);
  await page.getByTestId("load-input").setInputFiles(demo);
  await done;
});

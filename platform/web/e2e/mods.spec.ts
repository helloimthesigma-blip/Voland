import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { expect, test } from "@playwright/test";
import { openTab } from "./tabs.ts";

/**
 * The Mods panel (§19): a zip installs as a mod for a game, can be turned
 * off, reordered and deleted; a mod naming its game's title id in its
 * paths installs for that game; a repository added by URL offers its mods
 * for the game and installs one after checking its SHA-256.
 */
const CORE_JS = fileURLToPath(new URL("../public/core/switch_core.js", import.meta.url));
test.skip(!existsSync(CORE_JS), "core not staged: run `cmake --build --preset web` first");

const TITLE = "0100abcd00000000";

/** A zip of stored (uncompressed) files. CRCs are 0: the reader does not check them. */
function zip(files: Readonly<Record<string, string>>): Buffer {
  const parts: Buffer[] = [];
  const central: Buffer[] = [];
  let offset = 0;
  for (const [name, text] of Object.entries(files)) {
    const n = Buffer.from(name);
    const data = Buffer.from(text);
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt32LE(data.length, 18);
    local.writeUInt32LE(data.length, 22);
    local.writeUInt16LE(n.length, 26);
    parts.push(local, n, data);
    const c = Buffer.alloc(46);
    c.writeUInt32LE(0x02014b50, 0);
    c.writeUInt32LE(data.length, 20);
    c.writeUInt32LE(data.length, 24);
    c.writeUInt16LE(n.length, 28);
    c.writeUInt32LE(offset, 42);
    central.push(c, n);
    offset += 30 + n.length + data.length;
  }
  const dir = Buffer.concat(central);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(Object.keys(files).length, 8);
  end.writeUInt16LE(Object.keys(files).length, 10);
  end.writeUInt32LE(dir.length, 12);
  end.writeUInt32LE(offset, 16);
  return Buffer.concat([...parts, dir, end]);
}

test.beforeEach(async ({ page }) => {
  await page.addInitScript((title) => {
    localStorage.setItem("voland.titleNames.v1", JSON.stringify({ [title.toUpperCase()]: "Test Game" }));
  }, TITLE);
});

test("a zip installs as a mod that can be disabled, reordered and deleted", async ({ page }) => {
  await page.goto("/");
  await openTab(page, "mods");
  const panel = page.getByTestId("mods-panel");
  await expect(panel).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("mods-add-zip").setInputFiles([
    { name: "Bigger Text.zip", mimeType: "application/zip", buffer: zip({ "romfs/ui/font.bin": "font" }) },
    { name: "Hard Mode.zip", mimeType: "application/zip", buffer: zip({ "exefs/0123456789abcdef.ips": "PATCHEOF" }) },
  ]);
  const rows = panel.getByTestId("mod-row");
  await expect(rows).toHaveCount(2);
  await expect(rows.nth(0)).toContainText("Bigger Text");
  await rows.nth(1).getByTitle("Higher priority").click();
  await expect(rows.nth(0)).toContainText("Hard Mode");
  await rows.nth(0).locator('input[type="checkbox"]').uncheck();
  /* The flag is written to OPFS asynchronously; wait for it before reloading.
   * A read that races the write fails (NotReadableError): not there yet. */
  await expect.poll(() => page.evaluate(async (title) => {
    try {
      const root = await navigator.storage.getDirectory();
      const dir = await (await root.getDirectoryHandle("mods")).getDirectoryHandle(title);
      return await (await (await dir.getFileHandle(".voland-mods.json")).getFile()).text();
    } catch {
      return "";
    }
  }, TITLE)).toContain('"disabled":["Hard Mode"]');
  await page.reload();
  await openTab(page, "mods");
  await expect(page.getByTestId("mods-panel").getByTestId("mod-row").nth(0)).toContainText("Hard Mode");
  await expect(page.getByTestId("mods-panel").getByTestId("mod-row").nth(0).locator('input[type="checkbox"]')).not.toBeChecked();
  page.once("dialog", (dialog) => void dialog.accept());
  await page.getByTestId("mods-panel").getByTestId("mod-row").nth(0).getByTitle("Delete this mod from the browser").click();
  await expect(page.getByTestId("mods-panel").getByTestId("mod-row")).toHaveCount(1);
});

test("a mod packed for another game installs for that game", async ({ page }) => {
  await page.goto("/");
  await openTab(page, "mods");
  await expect(page.getByTestId("mods-game")).toHaveValue(TITLE.toUpperCase(), { timeout: 20_000 });
  const other = "0100EEEE00000000";
  await page.getByTestId("mods-add-zip").setInputFiles([
    { name: "Other Game Mod.zip", mimeType: "application/zip", buffer: zip({ [`atmosphere/contents/${other}/romfs/a.bin`]: "a" }) },
  ]);
  await expect(page.getByTestId("mods-note")).toContainText(`Installed Other Game Mod for ${other}`);
  await expect(page.getByTestId("mods-game")).toHaveValue(other);
  await expect(page.getByTestId("mods-panel").getByTestId("mod-row")).toHaveCount(1);
});

test("a repository offers a game's mods and installs one after its hash checks", async ({ page }) => {
  const archive = zip({ "romfs/data/level.bin": "modded level" });
  const manifest = {
    schemaVersion: 2,
    name: "Test Repo",
    entries: [{
      titleId: TITLE, modId: "levels", name: "New Levels", version: "1.2.0", type: "romfs", targetGameVersions: ["1.0.0"],
      artifactUrl: "https://repo.example/levels.zip", sha256: createHash("sha256").update(archive).digest("hex"),
      sizeBytes: archive.length,
    }],
  };
  const cors = { "access-control-allow-origin": "*", "cross-origin-resource-policy": "cross-origin" };
  await page.route("https://repo.example/repository.json", (route) =>
    route.fulfill({ status: 200, headers: { ...cors, "content-type": "application/json" }, body: JSON.stringify(manifest) }));
  await page.route("https://repo.example/levels.zip", (route) =>
    route.fulfill({ status: 200, headers: { ...cors, "content-type": "application/zip" }, body: archive }));

  await page.goto("/");
  await openTab(page, "mods");
  const panel = page.getByTestId("mods-panel");
  await expect(panel).toBeVisible({ timeout: 20_000 });
  await panel.getByTestId("mod-repos").locator("summary").click();
  await panel.getByTestId("repo-url").fill("https://repo.example");
  page.once("dialog", (dialog) => void dialog.accept());
  await panel.getByRole("button", { name: "Add", exact: true }).click();
  await expect(panel).toContainText("Added Test Repo: 1 mod(s)");
  await panel.getByRole("button", { name: "Install" }).click();
  await expect(panel).toContainText("Installed New Levels");
  await expect(panel.getByTestId("mod-row")).toContainText("1.2.0 from a repository");
});

test("an unreadable archive says so, and the mods picked with it still install", async ({ page }) => {
  await page.goto("/");
  await openTab(page, "mods");
  const panel = page.getByTestId("mods-panel");
  await expect(panel).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("mods-add-zip").setInputFiles([
    { name: "Torn.zip", mimeType: "application/zip", buffer: Buffer.from("not a zip at all") },
    { name: "Good.zip", mimeType: "application/zip", buffer: zip({ "romfs/a.bin": "a" }) },
  ]);
  await expect(panel.getByTestId("mod-row")).toHaveCount(1);
  await expect(panel.getByTestId("mod-row")).toContainText("Good");
  await expect(page.getByTestId("mods-note")).toContainText("Could not install Torn.zip");
  await expect(page.getByTestId("mods-note")).toContainText("Installed Good");
});

test("an update .nca installs for its own game, an encrypted one not at all", async ({ page }) => {
  await page.goto("/");
  await openTab(page, "mods");
  await expect(page.getByTestId("mods-panel")).toBeVisible({ timeout: 20_000 });
  const update = Buffer.alloc(0x400);
  update.write("NCA3", 0x200, "latin1");
  update.writeBigUInt64LE(0x0100dcba00000800n, 0x210);
  await page.getByTestId("mods-add-zip").setInputFiles({ name: "0f1e2d.nca", mimeType: "application/octet-stream", buffer: update });
  await expect(page.getByTestId("mods-note")).toContainText("Installed 0f1e2d.nca");
  await expect(page.getByTestId("mods-game")).toHaveValue("0100DCBA00000000");
  await page.getByTestId("mods-add-zip").setInputFiles({ name: "locked.nca", mimeType: "application/octet-stream", buffer: Buffer.alloc(0x400, 0x5a) });
  await expect(page.getByTestId("mods-note")).toContainText("encrypted or damaged");
});

import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

import { expect, test, type Page } from "@playwright/test";

import { decodePng, type Image } from "./png";

/**
 * The Capture button (§12): a picture of the game's screen, without the
 * page around it, lands in the downloads, by button and by key. The demo draws nothing, so its screen is the core's test card
 * (display.spec.ts).
 */
const CORE_JS = fileURLToPath(new URL("../public/core/switch_core.js", import.meta.url));
test.skip(!existsSync(CORE_JS), "core not staged: run `cmake --build --preset web` first");

const KEY_HOLD_MS = 100; /* the page reads keys once per animation frame */
const CLOSE = 4; /* the texels themselves: no scaling, no colour space */

async function pictureFrom(page: Page, press: () => Promise<void>): Promise<{ image: Image; name: string }> {
  const [download] = await Promise.all([page.waitForEvent("download"), press()]);
  return { image: decodePng(await readFile(await download.path())), name: download.suggestedFilename() };
}

function expectTestCard(image: Image): void {
  expect([image.width, image.height]).toEqual([1280, 720]);
  const bars = [[235, 235, 235], [235, 235, 16], [16, 235, 235], [16, 235, 16],
                [235, 16, 235], [235, 16, 16], [16, 16, 235], [16, 16, 16]];
  bars.forEach((colour, i) => {
    const got = image.pixel(Math.floor(((i + 0.5) / 8) * image.width), Math.floor(0.3 * image.height));
    expect(got.every((v, c) => Math.abs(v - (colour[c] ?? 0)) <= CLOSE), `bar ${i}: got ${got.join(",")}`).toBe(true);
  });
}

test("Take picture saves the game's screen", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await expect(page.getByTestId("capture")).toHaveCount(0); /* nothing to take a picture of */
  await page.getByTestId("run-demo").click();
  await expect(page.getByTestId("load-success")).toBeVisible({ timeout: 30_000 });

  const button = page.getByTestId("capture");
  const first = await pictureFrom(page, () => button.click());
  expectTestCard(first.image);
  expect(first.name).toMatch(/ \d{4}-\d{2}-\d{2} \d{2}-\d{2}-\d{2}\.png$/);
  await expect(page.getByTestId("capture-note")).toBeVisible();
  await expect(page.getByTestId("capture-note")).toContainText(first.name);
  await expect(page.getByTestId("capture-note")).toBeHidden({ timeout: 10_000 });

  const byKey = await pictureFrom(page, () => page.keyboard.press("KeyP", { delay: KEY_HOLD_MS }));
  expectTestCard(byKey.image);
});

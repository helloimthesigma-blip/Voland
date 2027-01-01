import { expect, test } from "@playwright/test";

import { PICTURE_SAMPLE, STATE_SAMPLE } from "../tools/first-check-judge.mjs";

/**
 * What tools/first-check.mjs reads from the page, read from the real page:
 * its own tests have a stand-in for the browser, so a canvas or a state
 * element that is renamed or moved would only show in a game's grade.
 */
test("the first-run check can read the page's picture and state", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("run-demo").click();
  await expect(page.getByTestId("run-state")).toBeVisible({ timeout: 20_000 });
  expect(await page.evaluate(PICTURE_SAMPLE)).toMatch(/^[0-9a-f]{288}$/);
  const state: unknown = JSON.parse(String(await page.evaluate(STATE_SAMPLE)));
  expect(state).toMatchObject({ state: await page.getByTestId("run-state").getAttribute("data-state"), frames: expect.any(Number) });
  await page.mouse.click(5, 5); // a further gesture, in case the sound started suspended
  /* The sound thread's first report comes a quarter of a second after it starts. */
  await expect.poll(async () => JSON.parse(String(await page.evaluate(STATE_SAMPLE))).sound, { timeout: 20_000 })
    .toMatchObject({ seconds: expect.any(Number), left: expect.any(Number), right: expect.any(Number), pieces: expect.any(Number), apart: expect.any(Number) });
});

import { expect, test } from "@playwright/test";

import type { VolandE2EBootMilestone } from "../src/e2e-hooks";

declare global {
  interface Window {
    __VOLAND_E2E__?: VolandE2EBootMilestone;
  }
}

const EXPECTED_MEMORY_BYTES = 5_670_699_008; // ~5.28GiB, must match CMakeLists.txt INITIAL_MEMORY

test("boots, cross-origin isolation is active, and the full guest memory allocation succeeds", async ({ page }) => {
  const pageErrors: string[] = [];
  page.on("pageerror", (err) => pageErrors.push(err.message));

  await page.goto("/");

  await page.waitForFunction(() => window.__VOLAND_E2E__ !== undefined, { timeout: 15_000 });
  const milestone = await page.evaluate(() => window.__VOLAND_E2E__);

  expect(milestone).toBeDefined();
  expect(milestone?.crossOriginIsolated).toBe(true);
  expect(milestone?.allocatedMemoryBytes).toBe(EXPECTED_MEMORY_BYTES);

  // The boot path up to and including memory allocation must not throw -
  // it does not depend on the compiled core.wasm existing (§16), so this
  // is a meaningful assertion even before anyone has built the C core.
  expect(pageErrors).toEqual([]);
});

test("an isolated boot allows the automatic isolation reload again", async ({ page }) => {
  await page.goto("/");
  await page.waitForFunction(() => window.__VOLAND_E2E__ !== undefined, { timeout: 15_000 });
  /* As the first visit to a host without isolation headers leaves it. */
  await page.evaluate(() => sessionStorage.setItem("voland-coi-reload-attempted", "1"));
  await page.reload();
  await page.waitForFunction(() => window.__VOLAND_E2E__ !== undefined, { timeout: 15_000 });
  expect(await page.evaluate(() => sessionStorage.getItem("voland-coi-reload-attempted"))).toBeNull();
});

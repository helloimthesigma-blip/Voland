import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { expect, test } from "@playwright/test";

import { openTab } from "./tabs.ts";

/**
 * Play together (§20, src/net/wireless.ts): two pages connect through
 * the tab's codes alone - the host's invitation, the guest's reply - and
 * each then lists the other as connected. No game is needed for the
 * connection itself (the game's traffic over it is tools/wireless-pair.mjs's
 * job, with a real wireless game).
 */
const CORE_JS = fileURLToPath(new URL("../public/core/switch_core.js", import.meta.url));
test.skip(!existsSync(CORE_JS), "core not staged: run `cmake --build --preset web` first");

test("an invitation and its reply connect two players", async ({ context }) => {
  const host = await context.newPage(), guest = await context.newPage();
  await Promise.all([host.goto("/"), guest.goto("/")]);
  await openTab(host, "wireless");
  await openTab(guest, "wireless");

  await host.getByTestId("wireless-invite").click();
  const invite = await host.getByTestId("wireless-invite-code").inputValue({ timeout: 20_000 });
  expect(invite).toMatch(/^VOLAND1-/);

  await guest.getByTestId("wireless-invite-in").fill(invite);
  await guest.getByTestId("wireless-answer").click();
  const reply = await guest.getByTestId("wireless-reply-code").inputValue({ timeout: 20_000 });
  expect(reply).toMatch(/^VOLAND1-/);

  await host.getByTestId("wireless-reply-in").fill(reply);
  await host.getByTestId("wireless-connect").click();
  await expect(host.locator('[data-testid="wireless-peers"] li[data-state="open"]')).toHaveCount(1, { timeout: 20_000 });
  await expect(guest.locator('[data-testid="wireless-peers"] li[data-state="open"]')).toHaveCount(1, { timeout: 20_000 });
  await expect(host.getByTestId("wireless-peers")).toContainText("you invited");
});

test("a damaged code is refused with a reason", async ({ page }) => {
  await page.goto("/");
  await openTab(page, "wireless");
  await page.getByTestId("wireless-invite-in").fill("VOLAND1-notreally");
  await page.getByTestId("wireless-answer").click();
  await expect(page.getByTestId("wireless-note")).toContainText("damaged");
});

import { existsSync } from "node:fs";
import type { AddressInfo } from "node:net";
import { createServer } from "node:http";
import type { Server } from "node:http";
import { fileURLToPath } from "node:url";

import { expect, test } from "@playwright/test";

import { createCompanion } from "../../../companion/server.mjs";
import { openTab } from "./tabs.ts";

/**
 * Play together through a companion server (§20, companion/server.mjs):
 * one player creates a room, two others enter its code, and every page
 * then lists the other two as connected - a full mesh from one code.
 * The server runs inside the test on a free localhost port, with a token.
 */
const CORE_JS = fileURLToPath(new URL("../public/core/switch_core.js", import.meta.url));
test.skip(!existsSync(CORE_JS), "core not staged: run `cmake --build --preset web` first");

const TOKEN = "e2e-secret";
let server: Server;
let url = "";

test.beforeAll(async () => {
  const { handle } = createCompanion({ token: TOKEN });
  server = createServer((req, res) => { void handle(req, res); });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

test.afterAll(async () => {
  server.closeAllConnections();
  await new Promise<void>((resolve) => server.close(() => resolve()));
});

test("three players meet through one room code", async ({ context }) => {
  const pages = await Promise.all([context.newPage(), context.newPage(), context.newPage()]);
  await Promise.all(pages.map((p) => p.goto("/")));
  for (const page of pages) {
    await openTab(page, "wireless");
    await page.getByTestId("wireless-server").locator("summary").click();
    await page.getByTestId("wireless-server-url").fill(url);
    await page.getByTestId("wireless-server-token").fill(TOKEN);
  }
  const [host, ...guests] = pages;
  await host.getByTestId("wireless-room-create").click();
  const code = ((await host.getByTestId("wireless-room").locator("b").textContent({ timeout: 20_000 })) ?? "").trim();
  expect(code).toMatch(/^[A-Z0-9]{6}$/);
  for (const guest of guests) {
    await guest.getByTestId("wireless-room-in").fill(code);
    await guest.getByTestId("wireless-room-join").click();
  }
  for (const page of pages) {
    await expect(page.locator('[data-testid="wireless-peers"] li[data-state="open"]')).toHaveCount(2, { timeout: 30_000 });
  }
});

test("a wrong token is reported", async ({ page }) => {
  await page.goto("/");
  await openTab(page, "wireless");
  await page.getByTestId("wireless-server").locator("summary").click();
  await page.getByTestId("wireless-server-url").fill(url);
  await page.getByTestId("wireless-server-token").fill("wrong");
  await page.getByTestId("wireless-room-create").click();
  await expect(page.getByTestId("wireless-note")).toContainText("token");
});

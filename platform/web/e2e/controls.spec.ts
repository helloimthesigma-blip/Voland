import { expect, test } from "@playwright/test";
import { openTab } from "./tabs.ts";

/**
 * The controls panel lists the bindings and remaps them (kept across a
 * reload); the player bar's fullscreen shows the game canvas itself, not
 * the empty box it is pinned over (which used to go fullscreen black).
 */
test("controls panel remaps a key and keeps it across a reload", async ({ page }) => {
  await page.goto("/");
  await openTab(page, "controls");
  await expect(page.getByTestId("controls")).toBeVisible({ timeout: 20_000 });
  await expect(page.getByTestId("bind-key-A")).toHaveText("Z");
  await expect(page.getByTestId("bind-key-LStickUp")).toHaveText("W");
  await expect(page.getByTestId("bind-pad-A")).toHaveText("Right face");

  await page.getByTestId("bind-key-A").click();
  await expect(page.getByTestId("bind-key-A")).toHaveText("press a key…");
  await page.keyboard.press("Space");
  await expect(page.getByTestId("bind-key-A")).toHaveText("Space");
  /* X moves from B to A: B is left unbound. */
  await page.getByTestId("bind-key-A").click();
  await page.keyboard.press("x");
  await expect(page.getByTestId("bind-key-A")).toHaveText("X");
  await expect(page.getByTestId("bind-key-B")).toHaveText("—");

  /* Held keys light their rows (a keyboard-ghosting check for players). */
  await page.keyboard.down("ArrowLeft");
  await page.keyboard.down("ArrowDown");
  await expect(page.locator('[data-control="DpadLeft"]')).toHaveClass(/held/);
  await expect(page.locator('[data-control="DpadDown"]')).toHaveClass(/held/);
  await page.keyboard.up("ArrowLeft");
  await expect(page.locator('[data-control="DpadLeft"]')).not.toHaveClass(/held/);
  await page.keyboard.up("ArrowDown");

  await page.reload();
  await openTab(page, "controls");
  await expect(page.getByTestId("bind-key-A")).toHaveText("X");
  await page.getByTestId("bindings-reset").click();
  await expect(page.getByTestId("bind-key-A")).toHaveText("Z");
  await expect(page.getByTestId("bind-key-B")).toHaveText("X");
});

/* A clicked checkbox keeps the focus: the game's keys must go on reaching
 * the game (which prevents their default), and not switch the box back. */
test("game keys work after clicking a checkbox", async ({ page }) => {
  await page.goto("/");
  await openTab(page, "controls");
  await page.getByTestId("bind-key-A").click();
  await page.keyboard.press("Space");
  await expect(page.getByTestId("bind-key-A")).toHaveText("Space");

  await openTab(page, "settings");
  const rumble = page.getByTestId("rumble").locator('input[type="checkbox"]');
  const before = await rumble.isChecked();
  await rumble.click();
  await expect(rumble).toBeFocused();
  await page.evaluate(() => {
    window.addEventListener("keydown", (event) => {
      document.body.dataset["gameTook"] = `${event.code} ${event.defaultPrevented}`;
    });
  });
  await page.keyboard.press("Space");
  await expect(page.locator("body")).toHaveAttribute("data-game-took", "Space true");
  expect(await rumble.isChecked()).toBe(!before);
});

/* What the core tells the player (log_tell, relayed by the CPU worker as
 * player-note) shows over the page, also over the fullscreen game. */
test("a note from the core shows over the game until it is over", async ({ page }) => {
  await page.addInitScript(() => {
    const made: Worker[] = [];
    window.Worker = class extends Worker {
      constructor(url: string | URL, options?: WorkerOptions) {
        super(url, options);
        made.push(this);
      }
    };
    window.addEventListener("test-note", (event) => {
      const data: unknown = (event as CustomEvent<unknown>).detail;
      made.forEach((worker) => worker.dispatchEvent(new MessageEvent("message", { data })));
    });
  });
  const tell = (text: string, seconds: number): Promise<void> => page.evaluate((detail) => {
    window.dispatchEvent(new CustomEvent("test-note", { detail }));
  }, { type: "player-note", text, seconds });
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("run-demo").click();
  await expect(page.getByTestId("load-success")).toBeVisible({ timeout: 20_000 });

  const note = page.getByTestId("game-note");
  await expect(note).toBeHidden();
  await tell("The game asks for 2 controllers", 0);
  await expect(note).toBeVisible();
  await expect(note).toHaveText("The game asks for 2 controllers");
  await page.getByTestId("fullscreen").click();
  await expect.poll(() => page.evaluate(() => document.fullscreenElement?.id ?? null)).toBe("game");
  await expect(note).toBeVisible();
  await tell("", 0);
  await expect(note).toBeHidden();
  await tell("No browser", 1);
  await expect(note).toBeVisible();
  await expect(note).toBeHidden({ timeout: 5_000 });
});

test("the keyboard as an extra player is off at first and remembered", async ({ page }) => {
  await page.goto("/");
  await openTab(page, "settings");
  const own = page.getByTestId("keyboard-player").locator('input[type="checkbox"]');
  await expect(own).not.toBeChecked();
  await own.check();
  await page.reload();
  await openTab(page, "settings");
  await expect(own).toBeChecked();
});

test("fullscreen shows the game canvas", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("run-demo").click();
  await expect(page.getByTestId("load-success")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("fullscreen").click();
  await expect.poll(() => page.evaluate(() => document.fullscreenElement?.id ?? null)).toBe("game");
  const box = await page.evaluate(() => {
    const canvas = document.getElementById("game");
    const rect = canvas?.getBoundingClientRect();
    const style = canvas ? getComputedStyle(canvas) : null;
    return { width: rect?.width ?? 0, height: rect?.height ?? 0, viewW: innerWidth, viewH: innerHeight,
             clip: style?.clipPath ?? "", visibility: style?.visibility ?? "" };
  });
  expect(box.width).toBe(box.viewW);
  expect(box.height).toBe(box.viewH);
  expect(box.clip).toBe("none");
  expect(box.visibility).toBe("visible");
});

test("the compatibility report collects the core's view of a run", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("load-panel")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("run-demo").click();
  await expect(page.getByTestId("load-success")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("compat-build").click();
  const report = page.getByTestId("compat-text");
  await expect(report).toContainText("Voland compatibility report");
  await expect(report).toContainText("CPU backend:");
  await expect(report).toContainText("Renderer: draws=");
});

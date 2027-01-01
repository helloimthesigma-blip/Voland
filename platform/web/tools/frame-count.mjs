/**
 * The game's frames over a stretch of real time, for perf.mjs.
 *
 * The page's stats (__VOLAND_STATS__.presents) move once a second. Counted
 * from them, 60 frames a second over 8 s read as 59.3 or 66.7: eight or nine
 * of their steps. presentsNow() is the counter itself. A page that has none
 * (an older build under --web-dir) is still counted from the stats.
 */

/** Frames presented so far and the page's clock, read in one go. */
export function framesNow(page) {
  return page.evaluate(() => ({
    frames: window.__VOLAND_DEBUG__?.presentsNow?.() ?? window.__VOLAND_STATS__?.presents ?? 0,
    at: window.performance.now(),
  }));
}

/** The frames of the next `ms` milliseconds; `wait` sleeps. */
export async function countFrames(page, ms, wait) {
  const from = await framesNow(page);
  await wait(ms);
  const to = await framesNow(page);
  const frames = (to.frames - from.frames) | 0; /* the counter is 32 bits and wraps */
  const seconds = (to.at - from.at) / 1000;
  return { frames, seconds, fps: seconds > 0 ? frames / seconds : 0 };
}

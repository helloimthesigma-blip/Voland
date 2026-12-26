/**
 * The one automatic reload a page without isolation headers gets, so the
 * service worker can add them (docs/DESIGN.md §16). The flag stops a loop
 * where the reload does not help; a boot that is isolated clears it, or a
 * later hard reload in the same tab (which bypasses the service worker)
 * would end in the fatal message instead of one more reload.
 */
const RELOAD_FLAG = "voland-coi-reload-attempted";

/** True when the automatic reload has not been used yet; it is from now on. */
export function claimIsolationReload(): boolean {
  if (sessionStorage.getItem(RELOAD_FLAG)) return false;
  sessionStorage.setItem(RELOAD_FLAG, "1");
  return true;
}

/** This boot is isolated: the next one that is not may reload again. */
export function isolationReached(): void {
  try {
    sessionStorage.removeItem(RELOAD_FLAG);
  } catch { /* storage refused: there is no flag either */ }
}

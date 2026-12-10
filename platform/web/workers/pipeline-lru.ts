/**
 * The GPU executor's live-pipeline cap (gpu-executor.ts PIPELINE_LIMIT):
 * every pipeline enters stamped as the most recently used, and past the
 * cap the least recently used go.
 *
 * A pipeline built ahead of its draw (scanAhead) used to enter unstamped,
 * which the eviction sort read as the oldest: once the map was full it was
 * dropped the moment it arrived, its draw found nothing, was skipped and
 * asked for the build again - forever. Mario Kart 8 Deluxe filled the cap a
 * dozen minutes in, after which its menus lost their cup emblems, course
 * thumbnails and kart parts (670,000 evictions an hour, ~200 draws skipped
 * a frame, 2026-12-09).
 */

/** What the cap reads of a cached pipeline. */
export interface LruEntry {
  /** Stamp of its last use (larger: more recent; unstamped counts as oldest). */
  readonly used?: number;
}

/** The keys to drop, oldest first, for `entries` to be back at `limit`;
 * `keep` (the pipeline just admitted) is never among them. */
export function lruVictims(entries: ReadonlyMap<string, LruEntry>, limit: number, keep: string): string[] {
  const excess = entries.size - limit;
  if (excess <= 0) return [];
  return [...entries]
    .filter(([key]) => key !== keep)
    .sort((a, b) => (a[1].used ?? 0) - (b[1].used ?? 0))
    .slice(0, excess)
    .map(([key]) => key);
}

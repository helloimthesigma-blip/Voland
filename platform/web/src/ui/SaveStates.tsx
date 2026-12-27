/**
 * Save states for the running game: freeze the whole machine into a state
 * and jump back to it later (src/savestates.ts -> workers/savestate.ts).
 * Unlike the game's own saves this works anywhere - mid-fight, in a menu,
 * right after a crash - and does not depend on how the game saves.
 */
import { For, Show, createSignal, onCleanup, onMount } from "solid-js";
import type { SavestateInfo } from "@bindings/protocol";
import { KEPT_STATES, deleteState, listStates, loadState, olderStates, saveState, subscribeStates } from "../savestates";

interface SaveStatesProps {
  readonly titleId: string;
}

function formatGameTime(seconds: number): string {
  const s = Math.floor(seconds);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}` : `${m}:${String(r).padStart(2, "0")}`;
}

function formatWhen(ms: number): string {
  const date = new Date(ms);
  const sameDay = new Date().toDateString() === date.toDateString();
  return sameDay ? date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
    : date.toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

const BYTES_PER_MB = 2 ** 20;
const MB_PER_GB = 1024;
function formatSize(bytes: number): string {
  const megabytes = bytes / BYTES_PER_MB;
  return megabytes < MB_PER_GB ? `${megabytes.toFixed(0)} MB` : `${(megabytes / MB_PER_GB).toFixed(1)} GB`;
}

function totalBytes(states: readonly SavestateInfo[]): number {
  return states.reduce((sum, s) => sum + s.bytes, 0);
}

function SaveStates(props: SaveStatesProps) {
  const [states, setStates] = createSignal<readonly SavestateInfo[]>([]);
  const [busy, setBusy] = createSignal<"saving" | "loading" | null>(null);
  const [status, setStatus] = createSignal<{ readonly ok: boolean; readonly text: string } | null>(null);

  /* One listing at a time: a change under way of one asks for one more,
   * not for one each (deleting many states sends that many). */
  let refreshing = false, again = false;
  /* Being deleted: a listing made before it is done still has them. */
  const deleting = new Set<string>();
  const refresh = async (): Promise<void> => {
    if (refreshing) {
      again = true;
      return;
    }
    refreshing = true;
    do {
      again = false;
      const listed = await listStates();
      if (!again) setStates(listed.filter((s) => s.titleId === props.titleId && !deleting.has(s.id)));
    } while (again);
    refreshing = false;
  };
  onMount(() => {
    void refresh();
    /* An automatic state replaces the one before it, which is gone then. */
    onCleanup(subscribeStates(() => void refresh()));
  });
  const stale = (): readonly SavestateInfo[] => states().filter((s) => s.loadable === false);
  const older = (): readonly SavestateInfo[] => olderStates(states());

  /** Gone from the list at once: under a running game the next listing
   * can take a moment. */
  async function onDelete(gone: readonly SavestateInfo[]): Promise<void> {
    for (const state of gone) deleting.add(state.id);
    setStates((list) => list.filter((s) => !deleting.has(s.id)));
    for (const state of gone) {
      await deleteState(state.id);
      deleting.delete(state.id);
    }
  }

  async function onDeleteMany(gone: readonly SavestateInfo[], which: string): Promise<void> {
    if (!window.confirm(`Delete ${gone.length} save state${gone.length === 1 ? "" : "s"} (${formatSize(totalBytes(gone))}) ${which}? ` +
      "This cannot be undone. The game's own saves are not affected.")) return;
    await onDelete(gone);
  }

  async function onSave(): Promise<void> {
    setBusy("saving");
    setStatus({ ok: true, text: "Saving the whole machine… the game pauses for a few seconds." });
    const result = await saveState();
    /* In the list before the buttons work again: refreshing takes a while
     * under a running game, and "Load" on top was still the older state. */
    const saved = result.info;
    if (saved) setStates((list) => [saved, ...list.filter((s) => s.id !== saved.id)]);
    setBusy(null);
    setStatus(result.ok && result.info
      ? { ok: true, text: `✓ State saved (${formatSize(result.info.bytes)}).` }
      : { ok: false, text: `✗ Could not save a state: ${result.error}` });
  }

  async function onLoad(state: SavestateInfo): Promise<void> {
    setBusy("loading");
    setStatus({ ok: true, text: "Loading the state…" });
    const result = await loadState(state.id);
    setBusy(null);
    setStatus(result.ok ? { ok: true, text: `✓ Back at ${formatWhen(state.createdAt)}.` } : { ok: false, text: `✗ ${result.error}` });
  }

  return (
    <div class="voland-states" data-testid="save-states">
      <div class="voland-player-bar">
        <button type="button" data-testid="state-save" disabled={busy() !== null} onClick={() => void onSave()}>
          {busy() === "saving" ? "Saving state…" : "Save state"}
        </button>
        <Show when={stale().length > 0}>
          <button type="button" data-testid="state-clear-stale" disabled={busy() !== null}
            onClick={() => void onDeleteMany(stale(), "made by other versions of Voland")}>
            Delete {stale().length} from other versions ({formatSize(totalBytes(stale()))})
          </button>
        </Show>
        <Show when={older().length > 0}>
          <button type="button" data-testid="state-clear-older" disabled={busy() !== null}
            onClick={() => void onDeleteMany(older(), `and keep your newest ${KEPT_STATES}`)}>
            Delete {older().length} older ({formatSize(totalBytes(older()))})
          </button>
        </Show>
      </div>
      <Show when={status()}>
        {(s) => <p class="voland-save-status" classList={{ failed: !s().ok }} data-testid="state-status" role="status">{s().text}</p>}
      </Show>
      <Show when={states().length > 0}>
        <ul class="voland-state-list">
          <For each={states()}>
            {(state) => (
              <li class="voland-state" data-testid="state-entry" classList={{ stale: state.loadable === false }}>
                <span class="voland-state-when">{formatWhen(state.createdAt)}{state.auto ? " (automatic)" : ""}</span>
                <span class="voland-state-meta">game time {formatGameTime(state.virtualSeconds)} · {formatSize(state.bytes)}</span>
                <Show when={state.loadable === false}>
                  <span class="voland-state-note" data-testid="state-stale">
                    Made by another version of Voland, so this one cannot load it. The game's own saves are not affected.
                  </span>
                </Show>
                <span class="voland-save-actions">
                  <Show when={state.loadable !== false}>
                    <button type="button" data-testid="state-load" disabled={busy() !== null} onClick={() => void onLoad(state)}>Load</button>
                  </Show>
                  <button type="button" data-testid="state-delete" disabled={busy() !== null}
                    onClick={() => void onDelete([state])}>Delete</button>
                </span>
              </li>
            )}
          </For>
        </ul>
      </Show>
    </div>
  );
}

export default SaveStates;

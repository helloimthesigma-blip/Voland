/**
 * What the player has to know while they look at the game (game-note-store):
 * over the picture, for as long as the core says. A popover, as CaptureNote,
 * to show over the fullscreen game too.
 */
import { createSignal, onCleanup, onMount } from "solid-js";
import { subscribeGameNote } from "../game-note-store";

function GameNote() {
  const [text, setText] = createSignal("");
  let element: HTMLDivElement | undefined;
  let timer = 0;

  const isShown = (): boolean => element?.matches(":popover-open") ?? false;
  const hide = (): void => {
    if (isShown()) element?.hidePopover();
  };
  /* On top again: what became fullscreen since would cover it. */
  const raise = (): void => {
    hide();
    element?.showPopover();
  };
  const onFullscreen = (): void => {
    if (isShown()) raise();
  };
  onMount(() => {
    const off = subscribeGameNote((note) => {
      window.clearTimeout(timer);
      if (!note) {
        hide();
        return;
      }
      setText(note.text);
      raise();
      if (note.seconds > 0) timer = window.setTimeout(hide, note.seconds * 1000);
    });
    document.addEventListener("fullscreenchange", onFullscreen);
    onCleanup(() => {
      off();
      document.removeEventListener("fullscreenchange", onFullscreen);
      window.clearTimeout(timer);
    });
  });

  return (
    <div ref={element} popover="manual" role="status" class="voland-capture-note voland-game-note" data-testid="game-note">
      {text()}
    </div>
  );
}

export default GameNote;

/**
 * What became of the last press of the Capture button, for a few seconds.
 * A popover: it enters the browser's top layer, so it also shows over the
 * fullscreen game. It is never in a picture (those come from the game's
 * own texture).
 */
import { createSignal, onCleanup, onMount } from "solid-js";
import { subscribeCaptureNote } from "../captures";

const SHOWN_MS = 3000;

function CaptureNote() {
  const [text, setText] = createSignal("");
  let element: HTMLDivElement | undefined;
  let timer = 0;

  const hide = (): void => {
    if (element?.matches(":popover-open")) element.hidePopover();
  };
  onMount(() => {
    const off = subscribeCaptureNote((message) => {
      setText(message);
      hide(); /* again on top, also when fullscreen began since */
      element?.showPopover();
      window.clearTimeout(timer);
      timer = window.setTimeout(hide, SHOWN_MS);
    });
    onCleanup(() => {
      off();
      window.clearTimeout(timer);
    });
  });

  return (
    <div ref={element} popover="manual" role="status" class="voland-capture-note" data-testid="capture-note">
      {text()}
    </div>
  );
}

export default CaptureNote;

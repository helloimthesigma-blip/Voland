/**
 * The keyboard as a player of its own (input/keyboard-player-setting.ts):
 * two people with one gamepad. Applies at once, even mid-game.
 */
import { createSignal } from "solid-js";
import { keyboardIsPlayer, setKeyboardIsPlayer } from "../input/keyboard-player-setting";

function KeyboardPlayerSetting() {
  const [own, setOwn] = createSignal(keyboardIsPlayer());
  const choose = (value: boolean): void => {
    setKeyboardIsPlayer(value);
    setOwn(value);
  };
  return (
    <label class="voland-setting" data-testid="keyboard-player">
      <span>Keyboard is an extra player</span>
      <input type="checkbox" checked={own()} onChange={(e) => choose(e.currentTarget.checked)} />
      <small>For two people and one gamepad: the gamepad is player 1 and the keyboard player 2 (with more gamepads, the next free player). Off: a connected gamepad replaces the keyboard.</small>
    </label>
  );
}

export default KeyboardPlayerSetting;

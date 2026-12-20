/**
 * Controller rumble on/off (input/rumble-setting.ts). The input loop reads
 * it every frame, so switching it off stops a buzzing pad at once.
 */
import { createSignal } from "solid-js";
import { rumbleEnabled, setRumbleEnabled } from "../input/rumble-setting";

function RumbleSetting() {
  const [on, setOn] = createSignal(rumbleEnabled());
  const choose = (value: boolean): void => {
    setOn(value);
    setRumbleEnabled(value);
  };
  return (
    <label class="voland-setting" data-testid="rumble">
      <span>Rumble</span>
      <input type="checkbox" checked={on()} onChange={(e) => choose(e.currentTarget.checked)} />
      <small>Lets games vibrate your controller (gamepads with motors, in Chrome and Edge). Motion: hold Shake (G, or the pad's Capture/touchpad button) to shake the controller; hold the right mouse button on the game and move the mouse to tilt it (motion aiming).</small>
    </label>
  );
}

export default RumbleSetting;

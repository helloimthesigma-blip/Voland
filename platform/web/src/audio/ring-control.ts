/**
 * §14 dynamic rate control, as a pure function so it is unit-testable
 * outside the audio thread: the consumer resamples by a ratio steered
 * from the ring's fill error (PI controller, setpoint = half capacity,
 * bounded ±1%) so host-clock vs virtual-time drift never fills or drains
 * the ring for good.
 */
export const RATE_LIMIT = 0.01;
const KP = 0.02;
const KI = 0.00002;

export interface RateState {
  readonly integral: number;
}

export function nextRatio(state: RateState, fillFrames: number, capacityFrames: number,
                          setpointFrames: number = capacityFrames / 2): { ratio: number; state: RateState } {
  const error = (fillFrames - setpointFrames) / capacityFrames;
  const integral = Math.max(-RATE_LIMIT / KI, Math.min(RATE_LIMIT / KI, state.integral + error));
  const adjust = Math.max(-RATE_LIMIT, Math.min(RATE_LIMIT, KP * error + KI * integral));
  return { ratio: 1 + adjust, state: { integral } };
}

/**
 * §14 adaptive setpoint: the fill the controller steers to starts low
 * (latency) and rises by a step on each dropout once sound is flowing, up
 * to `max` - a game whose audio arrives in bursts (one burst a slow game
 * frame) needs that much cushion. After a quiet spell it steps back down.
 */
export const SETPOINT_STEP_FRAMES = 512; /* ~11 ms at 48kHz */
export const SETPOINT_QUIET_BLOCKS = 11250; /* ~30 s of 128-frame blocks */

export interface SetpointState {
  readonly frames: number;
  /** Blocks since the last dropout (or the last step down). */
  readonly quietBlocks: number;
}

export function nextSetpoint(state: SetpointState, dropout: boolean, base: number, max: number): SetpointState {
  if (dropout) return { frames: Math.min(max, state.frames + SETPOINT_STEP_FRAMES), quietBlocks: 0 };
  const quiet = state.quietBlocks + 1;
  if (quiet < SETPOINT_QUIET_BLOCKS || state.frames <= base) return { frames: state.frames, quietBlocks: quiet };
  return { frames: Math.max(base, state.frames - SETPOINT_STEP_FRAMES / 2), quietBlocks: 0 };
}

/** The loudest sample of `samples`, or `so far` if that was louder. */
export function loudest(samples: Float32Array, soFar: number): number {
  let peak = soFar;
  for (const v of samples) {
    const level = Math.abs(v);
    if (level > peak) peak = level;
  }
  return peak;
}

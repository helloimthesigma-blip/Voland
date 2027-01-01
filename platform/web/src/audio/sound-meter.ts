/**
 * What is wrong with the sound that is put out, counted sample by sample on
 * the sound thread: a peak alone says "there is sound" also when every
 * second block is missing (Undertale, until 2026-12-30). The command line
 * counts by the same rules (platform/cli/sound_meter.h).
 *
 * A silent piece is a run of PIECE_MIN to PIECE_MAX frames of nothing that
 * begins straight after a loud sample. Sound that ends by itself fades
 * out, and a rest is longer. They count against the time that holds sound,
 * not all that was put out: a game may load for minutes.
 */
export const PIECE_MIN = 200; /* frames: 4 ms at 48 kHz */
export const PIECE_MAX = 4000; /* 83 ms */
export const EDGE = 0.01; /* how loud one of the last EDGE_FRAMES must have been */
export const EDGE_FRAMES = 4;
export const NOTHING = 0.5 / 32768; /* half a step of 16-bit sound */

export class SoundMeter {
  silentPieces = 0;
  /** Frames whose two sides differ; none: one sound on both. */
  sidesApart = 0;
  /** Frames with sound, and the silent pieces. */
  soundFrames = 0;
  /** The loudest sample of each side since the start, 0..1. */
  peakLeft = 0;
  peakRight = 0;
  private readonly recent = new Float32Array(EDGE_FRAMES);
  private recentAt = 0;
  private silent = 0;
  private cut = false;

  /** Counts one block that follows those before (no allocation: real-time thread). */
  add(left: Float32Array, right: Float32Array): void {
    for (let i = 0; i < left.length; i++) {
      const l = Math.abs(left[i] ?? 0);
      const r = Math.abs(right[i] ?? 0);
      const loud = l > r ? l : r;
      if (left[i] !== right[i]) this.sidesApart++;
      if (l > this.peakLeft) this.peakLeft = l;
      if (r > this.peakRight) this.peakRight = r;
      if (loud < NOTHING) {
        if (this.silent++ === 0) {
          this.cut = false;
          for (let k = 0; k < EDGE_FRAMES; k++) this.cut ||= (this.recent[k] ?? 0) >= EDGE;
        }
        continue;
      }
      if (this.cut && this.silent >= PIECE_MIN && this.silent <= PIECE_MAX) {
        this.silentPieces++;
        this.soundFrames += this.silent;
      }
      this.silent = 0;
      this.cut = false;
      this.soundFrames++;
      this.recent[this.recentAt] = loud;
      this.recentAt = (this.recentAt + 1) % EDGE_FRAMES;
    }
  }
}

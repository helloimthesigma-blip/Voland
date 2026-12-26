/**
 * What the core wants the player to see now (common/log.h log_tell): the
 * game waits for controllers, or shows a window Voland has no picture of.
 * Fed by main.ts from the CPU worker's player-note; read by GameNote.
 */
export interface GameNote {
  readonly text: string;
  /** How long it shows; 0: until the core says it is over. */
  readonly seconds: number;
}

const subscribers = new Set<(note: GameNote | null) => void>();

let current: GameNote | null = null; /* the last one, its time over or not */

/** Shows `text` for `seconds` (0: until the next note); no text takes the last note away. */
export function showGameNote(text: string, seconds: number): void {
  current = text ? { text, seconds } : null;
  subscribers.forEach((fn) => fn(current));
}

export function clearGameNote(): void {
  showGameNote("", 0);
}

/** The game ended: it waits for nothing any more, but why it ended (an
 * error it showed, a save that was lost) stays readable. */
export function gameEndedNote(): void {
  if (current?.seconds === 0) clearGameNote();
}

export function subscribeGameNote(fn: (note: GameNote | null) => void): () => void {
  subscribers.add(fn);
  return () => subscribers.delete(fn);
}

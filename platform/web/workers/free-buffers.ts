/**
 * Read-back buffers waiting for their next use (gpu-executor.ts
 * readbackLater). A game that reads back targets of many sizes would
 * otherwise leave a set of buffers behind for every size.
 */

export interface SizedBuffer {
  readonly size: number;
  destroy(): void;
}

/** The most bytes kept free: the four slots of the largest target. */
export const FREE_BUFFERS_MAX_BYTES = 80 * 1024 * 1024;
/** A buffer this many times the size asked for is left for a larger use. */
const FREE_BUFFER_MAX_WASTE = 4;

export class FreeBuffers<B extends SizedBuffer> {
  private readonly buffers: B[] = []; /* the longest unused first */
  private held = 0;
  private readonly maxBytes: number;

  constructor(maxBytes: number = FREE_BUFFERS_MAX_BYTES) {
    this.maxBytes = maxBytes;
  }

  get bytes(): number {
    return this.held;
  }

  /** The smallest free buffer that holds `size` bytes, or null. */
  take(size: number): B | null {
    let best = -1;
    this.buffers.forEach((b, i) => {
      if (b.size < size || b.size > size * FREE_BUFFER_MAX_WASTE) return;
      const chosen = this.buffers[best];
      if (!chosen || b.size < chosen.size) best = i;
    });
    const [buffer] = best >= 0 ? this.buffers.splice(best, 1) : [];
    if (!buffer) return null;
    this.held -= buffer.size;
    return buffer;
  }

  /** Keeps `buffer` for a later take(); past the budget the longest unused go. */
  give(buffer: B): void {
    this.buffers.push(buffer);
    this.held += buffer.size;
    while (this.held > this.maxBytes) {
      const oldest = this.buffers.shift();
      if (!oldest) return;
      this.held -= oldest.size;
      oldest.destroy();
    }
  }
}

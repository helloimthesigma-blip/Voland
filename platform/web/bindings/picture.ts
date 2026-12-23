/**
 * A picture on its way to a file (the Capture button): the texels one of
 * the workers copied out, transferred to the page, which encodes them
 * (src/captures.ts).
 */
export interface RawPicture {
  readonly pixels: ArrayBuffer;
  readonly width: number;
  readonly height: number;
  /** At least width * 4: GPU copies pad their rows. */
  readonly bytesPerRow: number;
  /** Blue first (some canvas formats), else red first. */
  readonly bgra: boolean;
}

const TEXEL_BYTES = 4;

/** `picture` as tightly packed, opaque RGBA (ImageData's layout). A game's
 * frame can carry any alpha; the screen shows none. Pure. */
export function pictureRgba(picture: RawPicture): Uint8ClampedArray<ArrayBuffer> {
  const { width, height, bytesPerRow, bgra } = picture;
  const source = new Uint8Array(picture.pixels);
  const out = new Uint8ClampedArray(width * height * TEXEL_BYTES);
  const [red, blue] = bgra ? [2, 0] : [0, 2];
  for (let y = 0; y < height; y++) {
    let from = y * bytesPerRow;
    let to = y * width * TEXEL_BYTES;
    for (let x = 0; x < width; x++, from += TEXEL_BYTES, to += TEXEL_BYTES) {
      out[to] = source[from + red] ?? 0;
      out[to + 1] = source[from + 1] ?? 0;
      out[to + 2] = source[from + blue] ?? 0;
      out[to + 3] = 255;
    }
  }
  return out;
}

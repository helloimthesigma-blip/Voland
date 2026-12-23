/** pictureRgba (bindings/picture.ts): a GPU copy becomes ImageData's layout. */
import assert from "node:assert/strict";
import { test } from "node:test";

import { pictureRgba } from "../../bindings/picture.ts";

test("row padding goes, blue and red swap back, and the picture is opaque", () => {
  const pixels = new Uint8Array([1, 2, 3, 0, 4, 5, 6, 9, 99, 99, 99, 99, 7, 8, 9, 0, 10, 11, 12, 0, 99, 99, 99, 99]);
  const before = pixels.slice();
  const raw = { pixels: pixels.buffer, width: 2, height: 2, bytesPerRow: 12 };
  assert.deepEqual([...pictureRgba({ ...raw, bgra: false })], [1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255]);
  assert.deepEqual([...pictureRgba({ ...raw, bgra: true })], [3, 2, 1, 255, 6, 5, 4, 255, 9, 8, 7, 255, 12, 11, 10, 255]);
  assert.deepEqual(pixels, before);
});

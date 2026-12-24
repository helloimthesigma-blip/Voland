/**
 * A texture binding's flags, its kind in PipelineSpec.textures and the view
 * its layout names (workers/texture-binding.ts): one that disagrees with
 * the program's declaration costs its draws.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { BIND_CUBE, BIND_CUBE_ARRAY, BIND_FILTERED, BIND_OTHER_GAMMA, BIND_STENCIL, COPY_AS_IT_IS, COPY_TO_LINEAR, COPY_TO_SRGB } from "../../bindings/gpu-records.ts";
import { FILTER_KEYS, filterOf, gammaSteps, hwFiltered, siblingFormat, textureLayout } from "../../workers/texture-binding.ts";

test("a binding's flags name its filter and view", () => {
  const cases = [
    [BIND_FILTERED, "F", "2d-array"],
    [BIND_FILTERED | BIND_CUBE, "C", "cube"],
    [BIND_FILTERED | BIND_CUBE | BIND_CUBE_ARRAY, "A", "cube-array"],
  ] as const;
  for (const [bytes, kind, viewDimension] of cases) {
    assert.equal(filterOf(bytes), kind);
    assert.equal(hwFiltered(kind), true);
    assert.deepEqual(textureLayout(kind), { sampleType: "float", viewDimension });
  }
});

test("a texture filtered in the shader keeps its sample type, as layers", () => {
  assert.equal(filterOf(0), "");
  assert.equal(filterOf(BIND_STENCIL), "");
  assert.equal(hwFiltered("uint"), false);
  assert.deepEqual(textureLayout("uint"), { sampleType: "uint", viewDimension: "2d-array" });
});

test("no two kinds share a pipeline key", () => {
  const keys = Object.values(FILTER_KEYS);
  assert.equal(new Set(keys).size, keys.length);
  assert.ok(keys.every((k) => k < 0));
});

test("the other gamma is a view, not another kind of filtering", () => {
  assert.equal(filterOf(BIND_FILTERED | BIND_OTHER_GAMMA), "F");
  assert.equal(filterOf(BIND_OTHER_GAMMA), "");
  for (const format of ["rgba8unorm", "bgra8unorm"] as const) {
    assert.equal(siblingFormat(format), `${format}-srgb`);
    assert.equal(siblingFormat(`${format}-srgb`), format);
  }
  assert.equal(siblingFormat("rgba16float"), null);
  assert.equal(siblingFormat("bc7-rgba-unorm-srgb"), null);
});

test("a blit keeps the bytes, or converts them as its record says", () => {
  /* The bytes a texel ends up with: sampling an sRGB texture decodes once,
   * the shader's steps follow, and writing to one encodes once. */
  const curves = (src: boolean, dst: boolean, convert: number): number => (src ? -1 : 0) + gammaSteps(src, dst, convert) + (dst ? 1 : 0);
  for (const src of [false, true])
    for (const dst of [false, true]) {
      assert.equal(curves(src, dst, COPY_AS_IT_IS), 0);
      assert.equal(curves(src, dst, COPY_TO_LINEAR), -1);
      assert.equal(curves(src, dst, COPY_TO_SRGB), 1);
    }
  assert.equal(gammaSteps(true, false, COPY_TO_LINEAR), 0); /* the texture unit's decoding is the conversion */
  assert.equal(gammaSteps(false, true, COPY_TO_SRGB), 0);
});

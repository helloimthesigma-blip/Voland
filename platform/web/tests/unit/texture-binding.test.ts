/**
 * A texture binding's flags, its kind in PipelineSpec.textures and the view
 * its layout names (workers/texture-binding.ts): one that disagrees with
 * the program's declaration costs its draws.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { BIND_CUBE, BIND_CUBE_ARRAY, BIND_FILTERED, BIND_STENCIL } from "../../bindings/gpu-records.ts";
import { FILTER_KEYS, filterOf, hwFiltered, textureLayout } from "../../workers/texture-binding.ts";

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

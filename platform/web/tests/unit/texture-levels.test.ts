/**
 * The mip levels the GPU executor gives a texture (workers/texture-levels.ts).
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { buildsMips, textureLevels } from "../../workers/texture-levels.ts";

test("a gathered chain keeps its levels, whatever the format", () => {
  for (const format of ["depth32float", "depth16unorm", "r32uint", "r32sint", "rgba16float"])
    assert.equal(textureLevels(format, 2, 1024, 1024, true), 2, format);
});

test("a texture uploaded from guest memory has levels only where the box filter builds them", () => {
  for (const format of ["depth32float", "depth24plus-stencil8", "stencil8", "r32uint", "rgba8sint"]) {
    assert.equal(buildsMips(format), false, format);
    assert.equal(textureLevels(format, 4, 64, 64, false), 1, format);
  }
  for (const format of ["rgba8unorm", "rgba8unorm-srgb", "rg11b10ufloat", "bc7-rgba-unorm"]) {
    assert.equal(buildsMips(format), true, format);
    assert.equal(textureLevels(format, 4, 64, 64, false), 4, format);
  }
});

test("never more levels than the size has, never none", () => {
  assert.equal(textureLevels("rgba8unorm", 15, 64, 16, false), 7);
  assert.equal(textureLevels("depth32float", 15, 1, 1, true), 1);
  assert.equal(textureLevels("rgba8unorm", 0, 64, 64, false), 1);
});

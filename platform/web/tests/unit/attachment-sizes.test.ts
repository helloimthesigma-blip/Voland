/**
 * attachment-sizes.test.ts - how draws whose depth buffer is not their
 * colour targets' size are drawn (workers/attachment-sizes.ts).
 */

import assert from "node:assert/strict";
import { test } from "node:test";

import { attachmentPlan } from "../../workers/attachment-sizes.ts";

const size = (width: number, height: number): { width: number; height: number } => ({ width, height });

test("equal sizes attach as they are", () => {
  assert.equal(attachmentPlan(size(1280, 720), size(1280, 720), true, true, false), "direct");
  assert.equal(attachmentPlan(size(1280, 720), size(1280, 720), false, false, false), "direct");
});

test("without stencil the depth buffer gets a proxy, larger or smaller", () => {
  assert.equal(attachmentPlan(size(144, 144), size(160, 144), false, true, false), "depth-proxy");
  assert.equal(attachmentPlan(size(96, 45), size(80, 45), false, true, false), "depth-proxy");
});

test("with stencil the colour targets get proxies of a larger depth buffer's size", () => {
  assert.equal(attachmentPlan(size(1280, 840), size(1920, 1080), true, true, false), "colour-proxy");
});

/* Kirby and the Forgotten Land's menu figures: a 1920x1080 target against
 * a 1280x720 depth buffer, with stencil. Drawn without depth, the wall of
 * its car-shop sign covered the sign. */
test("with stencil and a smaller depth buffer too, where viewports may be larger than the pass", () => {
  assert.equal(attachmentPlan(size(1920, 1080), size(1280, 720), true, true, true), "colour-proxy");
  assert.equal(attachmentPlan(size(1920, 1080), size(2048, 720), true, true, true), "colour-proxy");
  assert.equal(attachmentPlan(size(1920, 1080), size(1280, 720), true, true, false), "no-depth");
  assert.equal(attachmentPlan(size(1920, 1080), size(2048, 720), true, true, false), "no-depth");
});

test("layered targets have no colour proxies", () => {
  assert.equal(attachmentPlan(size(1280, 840), size(1920, 1080), true, false, true), "no-depth");
});

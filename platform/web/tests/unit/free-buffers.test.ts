import assert from "node:assert/strict";
import { test } from "node:test";
import { FREE_BUFFERS_MAX_BYTES, FreeBuffers } from "../../workers/free-buffers.ts";

const MIB = 1024 * 1024;
interface Fake { readonly size: number; destroyed: boolean; destroy(): void }
const fake = (size: number): Fake => ({ size, destroyed: false, destroy() { this.destroyed = true; } });

test("read-back buffers of many sizes stay inside the budget, the oldest go", () => {
  const free = new FreeBuffers<Fake>();
  const made: Fake[] = [];
  for (let i = 0; i < 40; i++) {
    const b = fake((5 + i / 10) * MIB);
    made.push(b);
    free.give(b);
    assert.ok(free.bytes <= FREE_BUFFERS_MAX_BYTES, `${free.bytes} bytes kept after ${i + 1}`);
  }
  assert.ok(made[0]?.destroyed && !made[39]?.destroyed);
  const kept = made.filter((b) => !b.destroyed).reduce((sum, b) => sum + b.size, 0);
  assert.equal(kept, free.bytes);
});

test("the smallest free buffer that is large enough is used again", () => {
  const free = new FreeBuffers<Fake>();
  const [small, middle, large] = [fake(4 * MIB), fake(6 * MIB), fake(16 * MIB)];
  for (const b of [large, small, middle]) free.give(b);
  assert.equal(free.take(5 * MIB), middle);
  assert.equal(free.take(5 * MIB), large, "a little too large serves as well");
  assert.equal(free.take(5 * MIB), null, "never a smaller one");
  assert.equal(free.take(1024), null, "nor one far too large");
  assert.equal(free.take(4 * MIB), small);
  assert.equal(free.bytes, 0);
});

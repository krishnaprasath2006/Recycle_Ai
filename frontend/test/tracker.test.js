import test from "node:test";
import assert from "node:assert/strict";
import { Tracker } from "../src/tracker.js";
const box = (x = 0, name = "paper_cup", score = 0.8) => ({
  class_name: name,
  confidence: score,
  x1: x,
  y1: 2,
  x2: x + 25,
  y2: 50,
});

test("one-frame noise disappears without a count", () => {
  const t = new Tracker(0);
  assert.deepEqual(t.update([box()], 0), []);
  t.update([], 50);
  t.update([box()], 90);
  assert.equal(t.total, 0);
});
test("one track across a minute boundary counts once, subsequent arrivals count in minute two", () => {
  const t = new Tracker(0);
  t.update([box()], 59800);
  assert.equal(t.update([box()], 59900)[0].id, 1);
  t.update([box(), box(90)], 60000);
  t.update([box(), box(92)], 60080);
  const state = t.clock(60080);
  assert.deepEqual(state.counts, { paper_cup: 1 });
  assert.equal(state.total, 2);
  assert.deepEqual(state.history, [{ minute: 1, counts: { paper_cup: 1 } }]);
  assert.equal(state.seconds, 60);
});
test("two moving objects, one short occlusion, reversed detection order", () => {
  const t = new Tracker(0);
  t.update([box(1), box(80)], 0);
  t.update([box(5), box(76)], 33);
  t.update([], 66);
  const ids = t
    .update([box(68), box(13)], 99)
    .sort((a, b) => a.x1 - b.x1)
    .map((b) => b.id);
  assert.deepEqual(ids, [1, 2]);
  assert.equal(t.total, 2);
});
test("detail check resolves a low resolution label without duplicating ID", () => {
  const t = new Tracker(0);
  t.update([box(0, "plastic_bottle")], 0);
  assert.equal(t.pending, true);
  t.update([box(0, "glass_bottle", 0.75)], 100, true);
  assert.equal(t.pending, false);
  assert.equal(
    t.update([box(0, "plastic_bottle")], 150)[0].class_name,
    "glass_bottle",
  );
  assert.deepEqual(t.counts, { glass_bottle: 1 });
});
test("expired track gets a new ID and different sessions stay isolated", () => {
  const a = new Tracker(0),
    b = new Tracker(0);
  for (const ms of [0, 50, 1600, 1650]) a.update([box()], ms);
  assert.equal(a.total, 2);
  assert.equal(b.total, 0);
});
test("clock includes empty minutes, retains 60 completed windows", () => {
  const a = new Tracker(0);
  assert.equal(a.clock(120000).history.length, 2);
  assert.equal(a.clock(86400000).history.length, 60);
  assert.equal(a.clock(86400000).history[0].minute, 1440);
});

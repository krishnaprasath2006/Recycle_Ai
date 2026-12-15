import { test } from "node:test";
import assert from "node:assert/strict";
import { decode, combine } from "../src/detection.js";
import * as ort from "onnxruntime-web";
import { readFileSync } from "node:fs";

const transform = {
  width: 640,
  height: 360,
  left: 0,
  top: 4,
  sx: 0.6,
  sy: 0.6,
};
function box(n, id, score = 0.8) {
  const data = new Float32Array(4 + n);
  data.set([192, 112, 192, 108]);
  data[4 + id] = score;
  return { dims: [1, 4 + n, 1], data };
}
test("maps dynamic letterbox predictions and ignores unrelated COCO objects", () => {
  const [cup] = decode(box(80, 41), "yolo11n", 0.3, transform);
  assert.equal(cup.class_name, "cup");
  assert.equal(cup.x1, 160);
  assert.equal(cup.y1, 90);
  assert.deepEqual(decode(box(80, 0), "yolo11n", 0.3, transform), []);
});
test("overlapping predictions yield one specific item", () => {
  const result = combine(
    decode(box(21, 16), "best", 0.3, transform),
    decode(box(80, 39), "yolo11n", 0.3, transform),
    decode(box(5, 3), "mira_exp019", 0.3, transform),
  );
  assert.equal(result.length, 1);
  assert.equal(result[0].class_name, "plastic_bottle");
});
test("all three published graphs execute with the WASM provider", async () => {
  ort.env.wasm.numThreads = 1;
  for (const [name, channels] of [
    ["best", 25],
    ["mira_exp019", 9],
    ["yolo11n", 84],
  ]) {
    const session = await ort.InferenceSession.create(
      readFileSync("public/models/" + name + ".onnx"),
      { executionProviders: ["wasm"] },
    );
    const t = new ort.Tensor(
      "float32",
      new Float32Array(3 * 224 * 384),
      [1, 3, 224, 384],
    );
    const result = await session.run({ images: t });
    assert.equal(result.output0.dims[1], channels);
    await session.release();
  }
});

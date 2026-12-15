import * as ort from "onnxruntime-web/wasm";
import { combine, decode } from "./detection.js";

ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.min(
      4,
      Math.max(1, Math.floor((navigator.hardwareConcurrency || 2) / 2)),
    )
  : 1;
ort.env.wasm.wasmPaths = self.location.origin + "/";
const models = ["best", "yolo11n", "mira_exp019"];
const sessions = new Map();

async function load() {
  // Fetch in parallel but initialize sessions serially to avoid concurrent WASM startup.
  const missing = models.filter((name) => !sessions.has(name));
  const files = await Promise.all(
    missing.map(async (name) => {
      const r = await fetch("/models/" + name + ".onnx");
      if (!r.ok) throw Error("Model download failed. Please retry.");
      return new Uint8Array(await r.arrayBuffer());
    }),
  );
  for (const [i, name] of missing.entries()) {
    sessions.set(
      name,
      await ort.InferenceSession.create(files[i], {
        executionProviders: ["wasm"],
      }),
    );
  }
}

const input = new OffscreenCanvas(1, 1);
const ctx = input.getContext("2d", { willReadFrequently: true });
function prepare(bitmap, size) {
  const { width, height } = bitmap,
    scale = size / Math.max(width, height);
  const rw = Math.max(1, Math.round(width * scale)),
    rh = Math.max(1, Math.round(height * scale));
  const w = Math.ceil(rw / 32) * 32,
    h = Math.ceil(rh / 32) * 32;
  const left = Math.floor((w - rw) / 2),
    top = Math.floor((h - rh) / 2);
  if (input.width !== w || input.height !== h) {
    input.width = w;
    input.height = h;
  }
  ctx.fillStyle = "rgb(114,114,114)";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(bitmap, left, top, rw, rh);
  const pixels = ctx.getImageData(0, 0, w, h).data;
  const n = w * h,
    tensor = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    tensor[i] = pixels[4 * i] / 255;
    tensor[n + i] = pixels[4 * i + 1] / 255;
    tensor[2 * n + i] = pixels[4 * i + 2] / 255;
  }
  return {
    image: new ort.Tensor("float32", tensor, [1, 3, h, w]),
    transform: { width, height, left, top, sx: rw / width, sy: rh / height },
  };
}

async function annotate(bitmap, boxes) {
  const scale = Math.min(1, 2560 / Math.max(bitmap.width, bitmap.height));
  const canvas = new OffscreenCanvas(
    Math.max(1, Math.round(bitmap.width * scale)),
    Math.max(1, Math.round(bitmap.height * scale)),
  );
  const g = canvas.getContext("2d");
  g.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  const font = Math.max(
    14,
    Math.round(Math.max(canvas.width, canvas.height) / 48),
  );
  g.font = "bold " + font + "px sans-serif";
  g.lineWidth = Math.max(2, font / 7);
  for (const b of boxes) {
    const x = b.x1 * scale,
      y = b.y1 * scale;
    const name =
      b.class_name === "plastic carry"
        ? "Plastic bag"
        : b.class_name.replaceAll("_", " ");
    const text = name + " " + Math.round(100 * b.confidence) + "%";
    g.strokeStyle = g.fillStyle = "#a5f893";
    g.strokeRect(x, y, (b.x2 - b.x1) * scale, (b.y2 - b.y1) * scale);
    const w = g.measureText(text).width + 12,
      tx = Math.max(0, Math.min(x, canvas.width - w)),
      ty = Math.max(font + 10, y);
    g.fillRect(tx, ty - font - 10, w, font + 10);
    g.fillStyle = "#112419";
    g.fillText(text, tx + 6, ty - 5);
  }
  return new FileReaderSync().readAsDataURL(
    await canvas.convertToBlob({ type: "image/jpeg", quality: 0.9 }),
  );
}

async function detect({ file, fast, live, threshold }) {
  const bitmap = await createImageBitmap(file, {
    imageOrientation: "from-image",
  });
  try {
    if (bitmap.width * bitmap.height > 20000000)
      throw Error("Choose an image up to 20 megapixels.");
    const start = performance.now();
    const { image, transform } = prepare(bitmap, fast ? 384 : 640);
    const groups = [];
    try {
      for (const name of fast ? ["best"] : models) {
        const session = sessions.get(name);
        const output = await session.run({ [session.inputNames[0]]: image });
        const tensor = output[session.outputNames[0]];
        try {
          groups.push(decode(tensor, name, threshold, transform));
        } finally {
          tensor.dispose();
        }
      }
    } finally {
      image.dispose();
    }
    const detections = combine(...groups),
      counts = {};
    for (const { class_name: k } of detections)
      counts[k] = (counts[k] || 0) + 1;
    return {
      count: detections.length,
      detections,
      counts,
      inference_ms: performance.now() - start,
      annotated_image: live ? undefined : await annotate(bitmap, detections),
    };
  } finally {
    bitmap.close();
  }
}

let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      await load();
      self.postMessage({
        id: data.id,
        result: data.file ? await detect(data) : true,
      });
    } catch (error) {
      self.postMessage({
        id: data.id,
        error: error.message || "Could not process this image.",
      });
    }
  });
};

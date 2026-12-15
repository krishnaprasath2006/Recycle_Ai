import specialist from "./classes.json" with { type: "json" };

const materials = ["glass", "metal", "paper", "plastic", "trash"];
export const labels = [...specialist, "trash", "bottle", "cup"];

function overlap(a, b) {
  const w = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
  const h = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  if (w <= 0 || h <= 0) return 0;
  return (
    (w * h) /
    ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - w * h)
  );
}

// YOLO11 exports raw [1, 4 + class count, anchors] with centers in padded input pixels.
export function decode(
  { dims, data },
  model,
  threshold,
  { width, height, left, top, sx, sy },
) {
  const [, channels, n] = dims;
  const classes = channels - 4;
  if (classes !== { best: 21, mira_exp019: 5, yolo11n: 80 }[model])
    throw Error("Unexpected detection model.");
  const minScore = Math.max(
    threshold,
    model === "best" ? 0 : model === "yolo11n" ? 0.5 : 0.55,
  );
  const boxes = [];
  for (let i = 0; i < n; i++) {
    let best = -1,
      score = 0;
    for (let c = 0; c < classes; c++) {
      const v = data[(4 + c) * n + i];
      if (v > score) {
        best = c;
        score = v;
      }
    }
    if (score < minScore) continue;
    // Only bottle and cup are enabled in the general COCO detector.
    const name =
      model === "best"
        ? specialist[best]
        : model === "mira_exp019"
          ? materials[best]
          : { 39: "bottle", 41: "cup" }[best];
    if (!name) continue;
    const x = data[i] - left,
      y = data[n + i] - top,
      w = data[2 * n + i] / 2,
      h = data[3 * n + i] / 2;
    const x1 = Math.max(0, (x - w) / sx),
      y1 = Math.max(0, (y - h) / sy),
      x2 = Math.min(width, (x + w) / sx),
      y2 = Math.min(height, (y + h) / sy);
    if (x2 - x1 >= 1 && y2 - y1 >= 1)
      boxes.push({
        class_name: name,
        class_id: labels.indexOf(name),
        confidence: score,
        x1,
        y1,
        x2,
        y2,
      });
  }
  return boxes.sort((a, b) => b.confidence - a.confidence).slice(0, 3000);
}

export function combine(primary, shapes = [], fallback = []) {
  const result = [];
  for (const [candidates, limit] of [
    [primary, 0.55],
    [shapes, 0.4],
    [fallback, 0.4],
  ]) {
    for (const box of candidates) {
      if (!result.some((b) => overlap(box, b) > limit)) result.push(box);
      if (result.length === 100) return result;
    }
  }
  return result;
}

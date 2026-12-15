"""Compare models on the IURWDD v2 YOLO splits using one-to-one matches."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from app.services.engine import Graph
from app.services.fusion import iou, merge

LABELS = [
    "Match_Box",
    "aluminium_foil",
    "cigarette_packet",
    "glass",
    "metal",
    "paper",
    "paper_cup",
    "plastic",
    "plastic_bottle",
    "plastic_container",
    "thermocol",
    "others",
]
MAP = {
    "plastic carry": "plastic",
    "plastic_sack": "plastic",
    "nylon": "plastic",
    "paper_cardboard": "paper",
    "newspaper": "paper",
    "glass_bottle": "glass",
}


def project(label):
    label = MAP.get(label, label)
    return label if label in LABELS else "others"


def annotations(file):
    h, w = cv2.imread(str(file)).shape[:2]
    path = file.parent.parent / "labels" / (file.stem + ".txt")
    result = []
    for row in path.read_text().splitlines():
        if not row.strip():
            continue
        c, x, y, bw, bh = map(float, row.split())
        result.append(
            {
                "class_name": LABELS[int(c)],
                "x1": w * (x - bw / 2),
                "x2": w * (x + bw / 2),
                "y1": h * (y - bh / 2),
                "y2": h * (y + bh / 2),
            }
        )
    return result


def score(items, predict, localize=False, details=False):
    tp, fp, fn = Counter(), Counter(), Counter()
    errors = []
    for truth, rows in items:
        remaining = truth.copy()
        predictions = predict(rows)
        errors.append(abs(len(predictions) - len(truth)))
        for box in sorted(predictions, key=lambda d: -d["confidence"]):
            c = project(box["class_name"])
            candidates = [x for x in remaining if localize or x["class_name"] == c]
            match = max(candidates, key=lambda x: iou(box, x), default=None)
            if match and iou(box, match) >= 0.50:
                tp[c] += 1
                remaining.remove(match)
            else:
                fp[c] += 1
        fn.update(d["class_name"] for d in remaining)
    if details:
        print([(c, tp[c], fp[c], fn[c]) for c in LABELS])
    a, b, c = (sum(x.values()) for x in (tp, fp, fn))
    return [
        round(x, 4)
        for x in (
            a / max(a + b, 1),
            a / max(a + c, 1),
            2 * a / max(2 * a + b + c, 1),
            float(np.mean(errors)),
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "split", type=Path, help="NEW_DATASET/test or NEW_DATASET/valid"
    )
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "models"
    a, b, c = (
        Graph(root / (name + ".onnx"), "cpu")
        for name in ("best", "mira_exp019", "yolo11n")
    )
    items = []
    for file in sorted((args.split / "images").glob("*.jpg"))[:: args.step]:
        image = cv2.imread(str(file))
        old = image[:, :, ::-1]
        rows = {
            "previous_default": b.predict(old, 640, 0.25, 0.70),
            "previous_21": a.predict(old, 640, 0.25, 0.70),
            "corrected_21": a.predict(image, 640, 0.25),
            "fast": merge(a.predict(image, 384, 0.30), [], [], 0.30),
        }
        rows["detail"] = merge(
            rows["corrected_21"],
            b.predict(image, 640, 0.55),
            c.predict(image, 640, 0.50),
            0.30,
        )
        items.append((annotations(file), rows))
        if len(items) % 50 == 0:
            print(f"Processed {len(items)}", flush=True)
    if not items:
        parser.error("No jpg files in split/images")
    print(len(items), "images", sum(len(t) for t, _ in items), "objects")
    print("model: precision, recall, micro F1 @ IoU .50, count MAE")
    for key in items[0][1]:
        for localize in (False, True):
            print(
                key,
                "box only" if localize else "mapped labels",
                score(items, lambda r, key=key: r[key], localize),
            )
    score(items, lambda r: r["detail"], details=True)


if __name__ == "__main__":
    main()

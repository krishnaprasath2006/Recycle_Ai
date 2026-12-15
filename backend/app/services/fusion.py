"""Suppress duplicate boxes across YOLO heads in original image coordinates."""

MATERIAL_IDS = {"glass": 5, "metal": 8, "paper": 11, "plastic": 14, "trash": 21}
SHAPE_IDS = {"bottle": 22, "cup": 23}


def iou(a, b):
    w = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])
    h = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
    if w <= 0 or h <= 0:
        return 0.0
    area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
    area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
    return w * h / (area_a + area_b - w * h)


def merge(primary, materials, shapes, threshold):
    """Trust specific waste labels first. A generic bottle is not necessarily plastic."""
    kept = []
    for detections, ids, floor, overlap in [
        (primary, None, threshold, 0.55),
        (shapes, SHAPE_IDS, max(0.50, threshold), 0.40),
        (materials, MATERIAL_IDS, max(0.55, threshold), 0.40),
    ]:
        for d in sorted(detections, key=lambda x: -x["confidence"]):
            if d["confidence"] < floor:
                break
            name = d["class_name"]
            if ids is not None and name not in ids:
                continue
            if any(iou(d, other) > overlap for other in kept):
                continue
            kept.append(d if ids is None else dict(d, class_id=ids[name]))
            if len(kept) == 100:
                return kept
    return kept

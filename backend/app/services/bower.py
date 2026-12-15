"""Optional legacy Bower checkpoint, isolated from the normal serving path."""

import time
from functools import lru_cache
from typing import Any

import numpy as np

from app.core.config import DEVICE, IMAGE_SIZE, MODEL_PATH


def _resolve_device() -> str:
    import torch

    return "0" if DEVICE == "cuda" and torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def _load_bower_multihead():
    """Load Bower multi-head model using the ultralytics_bower fork (isolated)."""
    try:
        from ultralytics_bower import YOLO as BowerYOLO  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Bower model requires the 'ultralytics_bower' package (pinned fork). "
            "Install it before selecting bower_multihead. "
            f"Original import error: {exc}"
        ) from exc

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    return BowerYOLO(str(MODEL_PATH))


def _extract_names(model) -> Any:
    return getattr(model, "names", None) or getattr(
        getattr(model, "model", None), "names", None
    )


def _predict_bower_multihead(model, image_array: np.ndarray, threshold: float):
    """Bower multi-head inference.

    Observed output (ultralytics_bower fork): boxes.xyxy [N,4], boxes.cls [N,2]
    (object_id, material_id), boxes.conf [N,2] (object_conf, material_conf).
    Uses vectorized arrays because fork Boxes.__getitem__ is unsafe for this shape.
    """
    t0 = time.perf_counter()
    results = model.predict(
        source=image_array,
        imgsz=IMAGE_SIZE,
        conf=threshold,
        device=_resolve_device(),
        verbose=False,
    )
    inference_ms = round((time.perf_counter() - t0) * 1000, 2)
    result = results[0]
    names = _extract_names(model) or {}
    obj_names = names.get(0, {}) if isinstance(names, dict) else {}
    mat_names = names.get(1, {}) if isinstance(names, dict) else {}

    detections: list[dict[str, Any]] = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections, result, inference_ms

    xyxy = boxes.xyxy.detach().cpu().tolist()
    cls_rows = boxes.cls.detach().cpu().tolist()
    conf_rows = boxes.conf.detach().cpu().tolist()

    for i in range(len(xyxy)):
        coords = xyxy[i]
        cls_row = cls_rows[i] if i < len(cls_rows) else []
        conf_row = conf_rows[i] if i < len(conf_rows) else []
        if not isinstance(cls_row, (list, tuple)):
            cls_row = [cls_row]
        if not isinstance(conf_row, (list, tuple)):
            conf_row = [conf_row]

        obj_id = int(cls_row[0]) if len(cls_row) > 0 else None
        mat_id = int(cls_row[1]) if len(cls_row) > 1 else None
        obj_conf = float(conf_row[0]) if len(conf_row) > 0 else None
        mat_conf = float(conf_row[1]) if len(conf_row) > 1 else None

        obj_name = None
        mat_name = None
        if obj_id is not None:
            obj_name = (
                obj_names.get(obj_id, str(obj_id))
                if isinstance(obj_names, dict)
                else (obj_names[obj_id] if obj_id < len(obj_names) else str(obj_id))
            )
        if mat_id is not None:
            mat_name = (
                mat_names.get(mat_id, str(mat_id))
                if isinstance(mat_names, dict)
                else (mat_names[mat_id] if mat_id < len(mat_names) else str(mat_id))
            )

        display_name = str(obj_name) if obj_name is not None else "unknown"
        if mat_name:
            display_name = f"{obj_name} ({mat_name})" if obj_name else str(mat_name)

        det: dict[str, Any] = {
            "class_id": obj_id if obj_id is not None else -1,
            "class_name": str(display_name),
            "confidence": round(obj_conf, 4) if obj_conf is not None else 0.0,
            "x1": round(float(coords[0]), 2),
            "y1": round(float(coords[1]), 2),
            "x2": round(float(coords[2]), 2),
            "y2": round(float(coords[3]), 2),
            "object_type": str(obj_name) if obj_name is not None else None,
            "material_type": str(mat_name) if mat_name is not None else None,
            "object_confidence": round(obj_conf, 4) if obj_conf is not None else None,
            "material_confidence": round(mat_conf, 4) if mat_conf is not None else None,
            "object_class_id": obj_id,
            "material_class_id": mat_id,
        }
        detections.append(det)

    return detections, result, inference_ms


def predict(image, threshold):
    return _predict_bower_multihead(_load_bower_multihead(), image, threshold)[0]

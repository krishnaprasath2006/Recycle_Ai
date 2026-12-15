from __future__ import annotations

import base64
import time
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.core.config import (
    ACTIVE_MODEL,
    CONFIDENCE_THRESHOLD,
    DETECTION_MODEL,
    DEVICE,
    IMAGE_SIZE,
    MODEL_PATH,
    MODEL_REGISTRY,
    PROJECT_ROOT,
)


def _resolve_device() -> str:
    if DEVICE == "cuda":
        try:
            import torch
            if torch.cuda.is_available():
                return "0"
        except Exception:
            pass
        return "cpu"
    return "cpu"


def _load_standard_yolo():
    from ultralytics import YOLO

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. "
            f"Active model: {DETECTION_MODEL} ({ACTIVE_MODEL.get('name')})."
        )
    return YOLO(str(MODEL_PATH))


def _load_bower_multihead():
    """Load Bower multi-head model using the ultralytics_bower fork (isolated)."""
    try:
        import ultralytics_bower.nn.tasks as tasks  # type: ignore
        from ultralytics_bower import YOLO as BowerYOLO  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Bower model requires the 'ultralytics_bower' package (pinned fork). "
            "Install it before selecting bower_multihead. "
            f"Original import error: {exc}"
        ) from exc

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. "
            f"Active model: {DETECTION_MODEL} ({ACTIVE_MODEL.get('name')})."
        )

    import torch

    # Trusted official checkpoint; PyTorch>=2.6 defaults to weights_only=True.
    try:
        torch.serialization.add_safe_globals([tasks.DetectionModel])
    except Exception:
        pass
    _orig_load = torch.load

    def _trusted_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_load(*args, **kwargs)

    torch.load = _trusted_load
    try:
        model = BowerYOLO(str(MODEL_PATH))
    finally:
        torch.load = _orig_load
    return model


@lru_cache(maxsize=1)
def get_model():
    if ACTIVE_MODEL.get("type") == "multi_head" and DETECTION_MODEL == "bower_multihead":
        return _load_bower_multihead()
    return _load_standard_yolo()


def model_is_available() -> bool:
    return MODEL_PATH.is_file()


def _extract_names(model) -> Any:
    return getattr(model, "names", None) or getattr(getattr(model, "model", None), "names", None)


def get_active_model_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "id": ACTIVE_MODEL.get("id"),
        "name": ACTIVE_MODEL.get("name"),
        "description": ACTIVE_MODEL.get("description"),
        "type": ACTIVE_MODEL.get("type", "single_head"),
        "architecture": ACTIVE_MODEL.get("architecture", ""),
        "num_classes": ACTIVE_MODEL.get("num_classes"),
        "class_names": list(ACTIVE_MODEL.get("class_names", [])),
        "object_classes": list(ACTIVE_MODEL.get("object_classes", [])),
        "material_classes": list(ACTIVE_MODEL.get("material_classes", [])),
        "source": ACTIVE_MODEL.get("source"),
        "license": ACTIVE_MODEL.get("license"),
        "model_path": str(MODEL_PATH),
        "checkpoint_exists": MODEL_PATH.is_file(),
        "device": _resolve_device(),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "image_size": IMAGE_SIZE,
    }
    try:
        model = get_model()
        names = _extract_names(model)
        if ACTIVE_MODEL.get("type") == "multi_head" and isinstance(names, dict) and 0 in names and 1 in names:
            obj = names[0]
            mat = names[1]
            info["object_classes"] = [str(obj[k]) for k in sorted(obj.keys())] if isinstance(obj, dict) else list(obj)
            info["material_classes"] = [str(mat[k]) for k in sorted(mat.keys())] if isinstance(mat, dict) else list(mat)
            info["num_classes"] = {"object": len(info["object_classes"]), "material": len(info["material_classes"])}
            info["class_names"] = []
        elif isinstance(names, dict):
            info["class_names"] = [str(names[k]) for k in sorted(names.keys())]
            info["num_classes"] = len(info["class_names"])
        elif isinstance(names, (list, tuple)):
            info["class_names"] = [str(n) for n in names]
            info["num_classes"] = len(info["class_names"])
    except Exception:
        pass
    return info


def _predict_standard(model, image_array: np.ndarray, threshold: float):
    t0 = time.perf_counter()
    results = model.predict(source=image_array, imgsz=IMAGE_SIZE, conf=threshold, device=_resolve_device(), verbose=False)
    inference_ms = round((time.perf_counter() - t0) * 1000, 2)
    result = results[0]
    names = result.names
    detections: list[dict[str, Any]] = []
    if result.boxes is not None:
        for box in result.boxes:
            coords = box.xyxy[0].detach().cpu().tolist()
            class_id = int(box.cls[0].detach().cpu().item())
            score = float(box.conf[0].detach().cpu().item())
            if isinstance(names, dict):
                class_name = names.get(class_id, str(class_id))
            else:
                class_name = names[class_id] if 0 <= class_id < len(names) else str(class_id)
            detections.append({
                "class_id": class_id,
                "class_name": str(class_name),
                "confidence": round(score, 4),
                "x1": round(float(coords[0]), 2),
                "y1": round(float(coords[1]), 2),
                "x2": round(float(coords[2]), 2),
                "y2": round(float(coords[3]), 2),
            })
    return detections, result, inference_ms


def _predict_bower_multihead(model, image_array: np.ndarray, threshold: float):
    """Bower multi-head inference.

    Observed output (ultralytics_bower fork): boxes.xyxy [N,4], boxes.cls [N,2]
    (object_id, material_id), boxes.conf [N,2] (object_conf, material_conf).
    Uses vectorized arrays because fork Boxes.__getitem__ is unsafe for this shape.
    """
    t0 = time.perf_counter()
    results = model.predict(source=image_array, imgsz=IMAGE_SIZE, conf=threshold, device=_resolve_device(), verbose=False)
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
            obj_name = obj_names.get(obj_id, str(obj_id)) if isinstance(obj_names, dict) else (obj_names[obj_id] if obj_id < len(obj_names) else str(obj_id))
        if mat_id is not None:
            mat_name = mat_names.get(mat_id, str(mat_id)) if isinstance(mat_names, dict) else (mat_names[mat_id] if mat_id < len(mat_names) else str(mat_id))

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


def detect_image(image_bytes: bytes, confidence: float | None = None) -> dict:
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            rgb_image = source.convert("RGB")
            image_array = np.asarray(rgb_image)
    except Exception as exc:
        raise ValueError(f"Invalid image data: {exc}") from exc

    model = get_model()
    threshold = CONFIDENCE_THRESHOLD if confidence is None else confidence

    if ACTIVE_MODEL.get("type") == "multi_head" and DETECTION_MODEL == "bower_multihead":
        detections, result, inference_ms = _predict_bower_multihead(model, image_array, threshold)
    else:
        detections, result, inference_ms = _predict_standard(model, image_array, threshold)

    encoded = _encode_annotated(result, detections)
    model_info = {
        "id": ACTIVE_MODEL.get("id"),
        "name": ACTIVE_MODEL.get("name"),
        "type": ACTIVE_MODEL.get("type", "single_head"),
        "num_classes": ACTIVE_MODEL.get("num_classes"),
    }
    names = _extract_names(model)
    if ACTIVE_MODEL.get("type") != "multi_head" and isinstance(names, (dict, list, tuple)):
        model_info["num_classes"] = len(names)

    return {
        "count": len(detections),
        "detections": detections,
        "annotated_image": encoded,
        "inference_ms": inference_ms,
        "model": model_info,
    }


def _encode_annotated(result: Any, detections: list[dict[str, Any]]) -> str:
    try:
        annotated_bgr = result.plot(labels=True, conf=True)
        annotated_rgb = annotated_bgr[:, :, ::-1]
        annotated_image = Image.fromarray(annotated_rgb)
    except Exception:
        try:
            orig = getattr(result, "orig_img", None)
            if orig is None:
                raise ValueError("no orig image")
            import cv2  # local import

            img = orig.copy()
            for d in detections:
                x1, y1, x2, y2 = int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"])
                cv2.rectangle(img, (x1, y1), (x2, y2), (34, 211, 238), 2)
                if d.get("object_type") or d.get("material_type"):
                    label = f"{d.get('object_type','?')} | {d.get('material_type','?')}"
                    if d.get("object_confidence") is not None:
                        label += f" ({int(float(d['object_confidence'])*100)}%)"
                else:
                    label = str(d.get("class_name", ""))
                cv2.putText(img, label[:70], (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (34, 211, 238), 1, cv2.LINE_AA)
            annotated_rgb = img[:, :, ::-1]
            annotated_image = Image.fromarray(annotated_rgb)
        except Exception:
            orig = getattr(result, "orig_img", None)
            if orig is not None:
                annotated_image = Image.fromarray(orig[:, :, ::-1])
            else:
                annotated_image = Image.new("RGB", (1, 1))
    buffer = BytesIO()
    annotated_image.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def list_available_models() -> list[dict[str, Any]]:
    out = []
    for key, meta in MODEL_REGISTRY.items():
        model_path = Path(meta["model_path"])
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        out.append({
            "id": meta["id"],
            "name": meta["name"],
            "description": meta["description"],
            "type": meta.get("type", "single_head"),
            "num_classes": meta["num_classes"],
            "class_names": meta.get("class_names", []),
            "object_classes": meta.get("object_classes", []),
            "material_classes": meta.get("material_classes", []),
            "available": model_path.is_file(),
            "active": key == DETECTION_MODEL,
        })
    return out

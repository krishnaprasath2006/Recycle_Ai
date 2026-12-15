"""Stateless detection. Track state lives only in the browser that owns the camera."""

import base64
import time
from collections import Counter
from io import BytesIO
from threading import BoundedSemaphore

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.core import config as cfg
from app.services.engine import load
from app.services.fusion import merge

# Bound decoded memory and prevent simultaneous use of a PyTorch predictor.
_slot = BoundedSemaphore(1)


class Busy(Exception):
    pass


class BadImage(Exception):
    pass


def decode(content, live):
    try:
        with Image.open(BytesIO(content), formats=["JPEG", "PNG", "WEBP"]) as source:
            if source.width * source.height > (2_100_000 if live else 20_000_000):
                raise BadImage("Too many pixels. Try a smaller image.")
            if getattr(source, "is_animated", False):
                raise BadImage("Choose a still image.")
            if live:
                if source.format != "JPEG":
                    raise BadImage("Camera frames must be JPEG.")
                image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise BadImage("Invalid camera frame.")
                return image
            source.draft("RGB", (2048, 2048))
            source.thumbnail((2560, 2560))
            rgb = ImageOps.exif_transpose(source).convert("RGB")
            return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        cv2.error,
    ) as exc:
        raise BadImage("Upload a readable JPEG, PNG or WebP photo.") from exc


def model_is_available():
    return cfg.MODEL_PATH.is_file() and (
        cfg.DETECTION_MODEL != "ensemble" or cfg.MATERIAL_PATH.is_file()
    )


def get_active_model_info():
    info = cfg.ACTIVE_MODEL.copy()
    for key in ("model_path", "config_path"):
        info.pop(key, None)
    if cfg.DETECTION_MODEL == "ensemble" and not cfg.SHAPE_PATH.is_file():
        info.update(class_names=cfg.CLASSES + ["trash"], num_classes=22)
    return dict(
        info,
        checkpoint_exists=model_is_available(),
        engine="ONNX" if cfg.MODEL_PATH.suffix == ".onnx" else "PyTorch",
        confidence_threshold=cfg.CONFIDENCE_THRESHOLD,
        image_size=cfg.IMAGE_SIZE,
        live_size=cfg.LIVE_SIZE,
        live_fps=cfg.LIVE_DETECTION_FPS,
    )


def list_available_models():
    return [
        {
            "id": key,
            "name": m["name"],
            "active": key == cfg.DETECTION_MODEL,
            "available": model_is_available()
            if key == cfg.DETECTION_MODEL
            else cfg.resolve(m["model_path"]).is_file(),
        }
        for key, m in cfg.MODEL_REGISTRY.items()
    ]


def predict(image, threshold, fast):
    if cfg.DETECTION_MODEL == "bower_multihead":
        from app.services.bower import predict as bower

        return bower(image, threshold)
    model = load(cfg.MODEL_PATH, cfg.DEVICE)
    size = cfg.LIVE_SIZE if fast else cfg.IMAGE_SIZE
    primary = model.predict(image, size, threshold)
    if cfg.DETECTION_MODEL != "ensemble":
        return primary
    if [model.names[i] for i in range(len(model.names))] != cfg.CLASSES:
        raise RuntimeError("Ensemble requires the original 21 class names in order")
    materials, shapes = [], []
    if not fast:
        materials = load(cfg.MATERIAL_PATH, cfg.DEVICE).predict(
            image, size, max(threshold, 0.55)
        )
        if cfg.SHAPE_PATH.is_file():
            shapes = load(cfg.SHAPE_PATH, cfg.DEVICE).predict(
                image, size, max(threshold, 0.5)
            )
    return merge(primary, materials, shapes, threshold)


def annotate(image, detections):
    for d in detections:
        a, b, c, e = [int(d[k]) for k in ("x1", "y1", "x2", "y2")]
        label = (
            d["class_name"].replace("plastic carry", "plastic bag").replace("_", " ")
        )
        text = f"{label} {d['confidence']:.0%}"
        color = (153, 241, 83)
        cv2.rectangle(image, (a, b), (c, e), color, 2)
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
        x, y = max(0, min(a, image.shape[1] - width - 10)), max(24, b)
        cv2.rectangle(image, (x, y - 24), (x + width + 10, y), color, -1)
        cv2.putText(
            image,
            text,
            (x + 5, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (30, 35, 24),
            1,
            cv2.LINE_AA,
        )
    ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("Cannot encode preview")
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")


def detect_image(image_bytes, confidence=None, *, live=False, fast=False):
    if not _slot.acquire(timeout=0.12 if live else 4):
        raise Busy()
    try:
        image = decode(image_bytes, live)
        t0 = time.perf_counter()
        threshold = cfg.CONFIDENCE_THRESHOLD if confidence is None else confidence
        detections = predict(image, threshold, fast)
        elapsed = round(1000 * (time.perf_counter() - t0), 2)
        model = get_active_model_info()
        if fast and cfg.DETECTION_MODEL == "ensemble":
            model = cfg.MODEL_REGISTRY["recycleai_yolo21"]
        return {
            "width": image.shape[1],
            "height": image.shape[0],
            "count": len(detections),
            "counts": dict(Counter(d["class_name"] for d in detections)),
            "detections": detections,
            "annotated_image": None if live else annotate(image, detections),
            "inference_ms": elapsed,
            "model": {k: model[k] for k in ("id", "name", "num_classes", "type")},
        }
    finally:
        _slot.release()

"""YOLO11 detection heads with dynamic, stride-aligned inputs and pixel coordinates."""

import ast
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)


def prepare(bgr, size):
    """Scale uniformly and pad to 32. Only the ONNX input tensor is RGB."""
    h, w = bgr.shape[:2]
    ratio = size / max(h, w)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dx, dy = -nw % 32, -nh % 32
    left, top = dx // 2, dy // 2
    padded = cv2.copyMakeBorder(
        resized,
        top,
        dy - top,
        left,
        dx - left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    tensor = np.ascontiguousarray(
        padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
    )
    tensor *= np.float32(1 / 255)
    return tensor, (left, top, nw / w, nh / h)


def unpack(output, transform, shape, names, threshold, iou=0.55):
    """Decode raw [1, 4 + classes, anchors] output, with per-class NMS."""
    h, w = shape[:2]
    left, top, sx, sy = transform
    if output.ndim != 3 or output.shape[:2] != (1, 4 + len(names)):
        raise RuntimeError("Expected a raw YOLO detection graph without embedded NMS")
    rows = output[0].T
    scores = rows[:, 4:].max(axis=1)
    ids = np.flatnonzero(scores >= threshold)
    if not len(ids):
        return []
    ids = ids[np.argsort(-scores[ids])[:3000]]
    classes = rows[ids, 4:].argmax(axis=1)
    boxes = rows[ids, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, :2] -= (left, top)
    boxes /= (sx, sy, sx, sy)
    # NMSBoxesBatched assumes non-negative coordinates when offsetting by class.
    boxes[:, 2:] += boxes[:, :2]
    np.clip(boxes, 0, (w, h, w, h), out=boxes)
    boxes[:, 2:] -= boxes[:, :2]
    keep = cv2.dnn.NMSBoxesBatched(
        boxes.tolist(), scores[ids].tolist(), classes.tolist(), 0.0, iou
    )
    result = []
    for k in keep[:100]:
        x, y, bw, bh = map(float, boxes[k])
        if min(bw, bh) < 1:
            continue
        c = int(classes[k])
        result.append(
            {
                "class_id": c,
                "class_name": names[c],
                "confidence": round(float(scores[ids[k]]), 5),
                "x1": round(x, 2),
                "y1": round(y, 2),
                "x2": round(x + bw, 2),
                "y2": round(y + bh, 2),
            }
        )
    return result


class Graph:
    def __init__(self, path, device):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.getenv("ORT_THREADS", "4"))
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        self.session = ort.InferenceSession(str(path), options, providers=providers)
        self.names = ast.literal_eval(
            self.session.get_modelmeta().custom_metadata_map["names"]
        )
        self.input = self.session.get_inputs()[0].name

    def predict(self, image, size, threshold, iou=0.55):
        tensor, transform = prepare(image, size)
        out = self.session.run(None, {self.input: tensor})[0]
        return unpack(out, transform, image.shape, self.names, threshold, iou)


class PyTorch:
    def __init__(self, path, device):
        import torch
        from ultralytics import YOLO

        self.device = 0 if device != "cpu" and torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(int(os.getenv("ORT_THREADS", "4")))
        self.model = YOLO(str(path))
        self.names = self.model.names

    def predict(self, image, size, threshold, iou=0.55):
        result = self.model.predict(
            image,
            imgsz=size,
            conf=threshold,
            iou=iou,
            device=self.device,
            max_det=100,
            verbose=False,
        )[0]
        return [
            {
                "class_id": int(c),
                "class_name": self.names[int(c)],
                "confidence": round(score, 5),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
            for x1, y1, x2, y2, score, c in result.boxes.data.cpu().tolist()
        ]


@lru_cache(maxsize=3)
def load(path: Path, device: str):
    if not path.is_file():
        raise FileNotFoundError(path)
    return (Graph if path.suffix == ".onnx" else PyTorch)(path, device)

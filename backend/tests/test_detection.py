from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services import detector
from app.services.engine import prepare, unpack
from app.services.fusion import merge

client = TestClient(app)


def photo(fmt="JPEG", orientation=None):
    buf = BytesIO()
    img = Image.new("RGB", (120, 80), "red")
    exif = img.getexif()
    if orientation:
        exif[274] = orientation
    img.save(buf, format=fmt, exif=exif)
    return buf.getvalue()


def box(label="plastic_bottle", score=0.8, x=4):
    return {
        "class_id": 16,
        "class_name": label,
        "confidence": score,
        "x1": x,
        "y1": 3,
        "x2": x + 30,
        "y2": 56,
    }


def test_bgr_rgb_and_exif():
    image = detector.decode(photo("PNG"), False)
    assert image[5, 5].tolist() == [0, 0, 255]
    tensor, _ = prepare(image, 384)
    assert tensor[0, :, 40, 40].tolist() == [1.0, 0.0, 0.0]
    assert detector.decode(photo(orientation=6), False).shape == (120, 80, 3)


def test_nms_and_letterbox():
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    data, transform = prepare(image, 384)
    assert data.shape == (1, 3, 224, 384)
    raw = np.array(
        [[[192, 192], [112, 112], [192, 192], [108, 108], [0.8, 0.7]]], np.float32
    )
    rows = unpack(raw, transform, image.shape, ["bag"], 0.5)
    assert len(rows) == 1 and rows[0]["y1"] == 90 and rows[0]["x2"] == 480
    assert not unpack(raw, transform, image.shape, ["bag"], 0.9)


def test_fusion_does_not_suggest_material_or_count_people():
    result = merge(
        [box(), box("plastic", 0.55)],
        [box("plastic", 0.92)],
        [box("bottle"), box("person", 0.98, 50), box("cup", 0.7, 60)],
        0.3,
    )
    assert [d["class_name"] for d in result] == ["plastic_bottle", "cup"]
    assert result[1]["class_id"] == 23
    assert merge([], [], [box("bottle")], 0.3)[0]["class_name"] == "bottle"


def test_no_image_round_trip_on_live(monkeypatch):
    monkeypatch.setattr(
        detector, "predict", lambda img, t, fast: [box(), box(x=65)] if fast else []
    )
    r = client.post(
        "/api/frame", content=photo(), headers={"Content-Type": "image/jpeg"}
    )
    assert r.status_code == 200 and "annotated_image" not in r.json()
    assert r.json()["counts"] == {"plastic_bottle": 2}
    assert r.headers["cache-control"] == "no-store"
    assert (
        client.post(
            "/api/frame?fast=false",
            content=photo(),
            headers={"Content-Type": "image/jpeg"},
        ).json()["count"]
        == 0
    )


def test_batch_partial_failure(monkeypatch):
    monkeypatch.setattr(detector, "predict", lambda *args: [box()])
    r = client.post(
        "/api/detect/batch",
        files=[("files", ("a.jpg", photo())), ("files", ("b.jpg", b"broken"))],
    )
    assert r.status_code == 200
    assert (r.json()["succeeded"], r.json()["failed"]) == (1, 1)
    assert r.json()["results"][0]["annotated_image"].startswith("data:image/jpeg")
    assert not r.json()["results"][1]["ok"]


def test_payload_bounds():
    assert client.post("/api/frame", content=b"bad").status_code == 415
    assert client.post("/api/frame", content=bytes(1024**2 + 1)).status_code == 413
    assert client.post("/api/detect", files={"file": ("x", b"bad")}).status_code == 400
    assert (
        client.post(
            "/api/detect?confidence=2", files={"file": ("x", photo())}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/detect/batch", files=[("files", ("x", photo()))] * 11
        ).status_code
        == 400
    )


def test_backend_failure_sanitized(monkeypatch):
    def missing(*args):
        raise FileNotFoundError("private_path")

    monkeypatch.setattr(detector, "predict", missing)
    r = client.post("/api/detect", files={"file": ("x", photo())})
    assert r.status_code == 503 and "private_path" not in r.text


@pytest.mark.skipif(
    not (Path(__file__).parents[1] / "models/yolo11n.onnx").is_file(),
    reason="run export.py for graph integration",
)
def test_real_models():
    r = client.post("/api/detect", files={"file": ("x", photo())})
    assert r.status_code == 200
    assert r.json()["count"] == sum(r.json()["counts"].values())
    assert r.json()["width"] == 120

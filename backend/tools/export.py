"""One-time conversion of pinned, trusted YOLO checkpoints for CPU serving."""

import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

os.environ["YOLO_AUTOINSTALL"] = "false"
from ultralytics import YOLO

MODELS = Path(__file__).resolve().parents[1] / "models"
HASHES = {
    "best": "18e608f0b8b2ab7c69432179ee4e9c5de629c29e321547879801a5969b1adcb9",
    "mira_exp019": "62d4663ff32f7dd5c6f89a4df008bd8d9c9e4d1025b8b3281f6df57a3105794d",
    "yolo11n": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
}
URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"


def export(name, digest):
    path = MODELS / f"{name}.pt"
    if not path.exists() and name == "yolo11n":
        with urlopen(URL, timeout=90) as response:
            content = response.read(6_000_000)
    else:
        content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(
            f"Unexpected checkpoint for {name}. Verify the source before exporting."
        )
    with tempfile.TemporaryDirectory(dir=MODELS) as directory:
        trusted = Path(directory) / path.name
        trusted.write_bytes(content)
        graph = YOLO(str(trusted)).export(
            format="onnx", dynamic=True, simplify=False, opset=17
        )
        Path(graph).replace(path.with_suffix(".onnx"))


if __name__ == "__main__":
    for name, digest in HASHES.items():
        export(name, digest)

"""Optional transfer learning for trusted, locally annotated 21-class data."""

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def validate(data):
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    names = config.get("names", [])
    if isinstance(names, dict):
        names = [names.get(i) for i in range(len(names))]
    if names != json.loads((ROOT / "models/class_names.json").read_text()):
        raise ValueError(
            "Use exactly the ordered labels in models/class_names.json. Remap all box IDs first."
        )
    if (
        not all(config.get(k) for k in ("train", "val", "test"))
        or len({str(config[k]) for k in ("train", "val", "test")}) != 3
    ):
        raise ValueError("Separate train, val and test splits are required.")
    if "download" in config:
        raise ValueError("Use a local dataset without download instructions.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    validate(args.data)
    if args.check_only:
        print("Class order and split declarations passed.")
        return
    from ultralytics import YOLO

    data = str(args.data.resolve())
    model = YOLO(str(ROOT / "models/best.pt"))
    model.train(
        data=data,
        imgsz=640,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=0,
        cache=False,
        patience=8,
        seed=42,
        project=str(ROOT / "runs"),
        name="transfer",
        exist_ok=False,
    )
    best = YOLO(str(model.trainer.best))
    metrics = best.val(
        data=data, split="test", device=args.device, batch=args.batch, workers=0
    )
    print("Test mAP50", metrics.box.map50, "mAP50-95", metrics.box.map)
    print("Candidate only. Compare with the baseline before selecting it.")
    print(best.export(format="onnx", opset=17, simplify=False, dynamic=True))


if __name__ == "__main__":
    main()

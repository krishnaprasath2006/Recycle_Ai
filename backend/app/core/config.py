import json
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]

load_dotenv(PROJECT_ROOT / ".env")
MODELS = PROJECT_ROOT / "backend/models"
CLASSES = json.loads((MODELS / "class_names.json").read_text())
APP_NAME = os.getenv("APP_NAME", "ReCycleAI API")


DETECTION_MODEL = os.getenv("DETECTION_MODEL", "ensemble").strip().lower()

MODEL_REGISTRY = {
    "ensemble": {
        "id": "ensemble",
        "name": "ReCycleAI Ensemble",
        "type": "ensemble",
        "description": "Waste objects, material fallback and optional COCO bottle/cup detection",
        "model_path": "backend/models/best.pt",
        "class_names": CLASSES + ["trash", "bottle", "cup"],
        "num_classes": 24,
    },
    "mira_exp019": {
        "id": "mira_exp019",
        "name": "MIRA-AI EXP-019",
        "description": "5-Class Waste Detection (YOLO11n, pretrained)",
        "model_path": "backend/models/mira_exp019.pt",
        "config_path": "backend/models/mira_exp019.yaml",
        "class_names": ["glass", "metal", "paper", "plastic", "trash"],
        "num_classes": 5,
        "source": "https://huggingface.co/Jeremy341/MIRA-AI",
        "license": "MIT",
        "type": "single_head",
    },
    "recycleai_yolo21": {
        "id": "recycleai_yolo21",
        "name": "ReCycleAI YOLO21",
        "description": "21-Class Waste Detection (custom trained YOLO11n)",
        "model_path": "backend/models/best.pt",
        "config_path": "backend/models/class_names.json",
        "class_names": CLASSES,
        "num_classes": 21,
        "source": "local training (URWDD_YOLO)",
        "license": "project-internal",
        "type": "single_head",
    },
    "bower_multihead": {
        "id": "bower_multihead",
        "name": "Bower Multi-Head Waste Detection",
        "description": "YOLOv8m multi-head (object type + material type)",
        "architecture": "YOLOv8m Multi-Head (custom ultralytics_bower fork)",
        "model_path": "backend/models/bower_multihead.pt",
        "config_path": "",
        "num_classes": 0,  # multi-head; see object/material classes
        "source": "https://huggingface.co/BowerApp/bowie-yolov8-multihead-trash-detection",
        "license": "MIT (checkpoint) + AGPL-3.0 (ultralytics_bower fork) + MIT (seegull reference)",
        "type": "multi_head",
        "object_classes": [
            "Aerosol",
            "Aseptic Flat Top Carton",
            "Battery",
            "Blister Pack",
            "Book",
            "Bottle",
            "Box/Card/Tray/Crate",
            "Can/Tin/Cylinder",
            "Cosmetics Containers",
            "Cup/Tub/Bowl/Bucket",
            "E-cigarette",
            "Electronic Device",
            "Flexibles/Bag/Wrapper/Foil/Net",
            "Gable Top Carton",
            "Jar",
            "Jug",
            "Lid/Cap",
            "Paper Product",
            "Tube",
        ],
        "material_classes": [
            "Composite",
            "Electronic Waste",
            "Fiber - Cardboard / Paper Packaging",
            "Fiber - Other",
            "Fiber - Paper",
            "Glass - Coloured",
            "Glass - Non-coloured",
            "Hazardous Waste",
            "Metal",
            "Plastic - Hard",
            "Plastic - Other",
            "Plastic - Soft",
        ],
    },
}

if DETECTION_MODEL not in MODEL_REGISTRY:
    raise ValueError("Unknown DETECTION_MODEL")
ACTIVE_MODEL = MODEL_REGISTRY[DETECTION_MODEL]


def resolve(path):
    candidate = PROJECT_ROOT / path
    graph = candidate.with_suffix(".onnx")
    if graph.is_file() and (
        not candidate.exists() or graph.stat().st_mtime >= candidate.stat().st_mtime
    ):
        return graph
    return candidate


MODEL_PATH = (
    PROJECT_ROOT / os.environ["MODEL_PATH"]
    if os.getenv("MODEL_PATH")
    else resolve(ACTIVE_MODEL["model_path"])
)
MATERIAL_PATH = resolve(MODELS / "mira_exp019.pt")
SHAPE_PATH = MODELS / "yolo11n.onnx"
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.30"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "640"))
LIVE_SIZE = int(os.getenv("LIVE_SIZE", "384"))
LIVE_DETECTION_FPS = min(32, max(1, int(os.getenv("LIVE_DETECTION_FPS", "32"))))
DEVICE = os.getenv("DEVICE", "cpu").strip().lower()
if not 0.05 <= CONFIDENCE_THRESHOLD <= 0.95 or any(
    s % 32 or not 256 <= s <= 1280 for s in [IMAGE_SIZE, LIVE_SIZE]
):
    raise ValueError("Invalid confidence or inference size")
CORS_ORIGINS = [
    s.strip()
    for s in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5175,http://127.0.0.1:5175,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if s.strip()
]

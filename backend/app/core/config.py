from pathlib import Path
import os

# Project root is two levels above backend/app/core/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]

APP_NAME = os.getenv("APP_NAME", "ReCycleAI API")

# Model selection: "mira_exp019" | "recycleai_yolo21" | "bower_multihead"
DETECTION_MODEL = os.getenv("DETECTION_MODEL", "mira_exp019").strip().lower()

MODEL_REGISTRY = {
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
        "class_names_path": "backend/models/class_names.json",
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
            "Aerosol","Aseptic Flat Top Carton","Battery","Blister Pack","Book","Bottle",
            "Box/Card/Tray/Crate","Can/Tin/Cylinder","Cosmetics Containers","Cup/Tub/Bowl/Bucket",
            "E-cigarette","Electronic Device","Flexibles/Bag/Wrapper/Foil/Net","Gable Top Carton",
            "Jar","Jug","Lid/Cap","Paper Product","Tube"
        ],
        "material_classes": [
            "Composite","Electronic Waste","Fiber - Cardboard / Paper Packaging","Fiber - Other",
            "Fiber - Paper","Glass - Coloured","Glass - Non-coloured","Hazardous Waste","Metal",
            "Plastic - Hard","Plastic - Other","Plastic - Soft"
        ],
    },
}

if DETECTION_MODEL not in MODEL_REGISTRY:
    # Fall back to a safe default rather than crashing on import.
    DETECTION_MODEL = "mira_exp019"

ACTIVE_MODEL = MODEL_REGISTRY[DETECTION_MODEL]

MODEL_PATH = Path(os.getenv("MODEL_PATH", ACTIVE_MODEL["model_path"]))
if not MODEL_PATH.is_absolute():
    MODEL_PATH = PROJECT_ROOT / MODEL_PATH

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "640"))
LIVE_DETECTION_FPS = float(os.getenv("LIVE_DETECTION_FPS", "1"))
DEVICE = os.getenv("DEVICE", "cpu").strip().lower()  # "cpu" or "cuda" (cpu recommended)

_default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5175",
    "http://127.0.0.1:5175",
]
_env_origins = [
    item.strip()
    for item in os.getenv("CORS_ORIGINS", "").split(",")
    if item.strip()
]
# Preserve required ReCycleAI dev origins and merge any env-provided origins.
CORS_ORIGINS = list(dict.fromkeys(_default_origins + _env_origins))

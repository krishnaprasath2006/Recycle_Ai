# Model selection

The default ensemble uses the existing checkpoints and an optional shape detector.

| Source | Role |
| --- | --- |
| `best.pt` | The repository's URWDD YOLO11n, 21 object labels. This is the primary detector. |
| [MIRA EXP-019](https://huggingface.co/Jeremy341/MIRA-AI) | The repository's `mira_exp019.pt` supplies glass, metal, paper, plastic or trash when the specialist misses an object. Confidence floor 0.55. |
| [YOLO11n COCO](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) | Only generic bottle and cup predictions are accepted. Confidence floor 0.50. No material is guessed from a generic shape. |

Run `python backend/tools/export.py` from the root for dynamic ONNX graphs. The script checks SHA-256 before loading the checkpoints. Only use trusted weights. Generated graphs are ignored by Git. Standard local installs can fall back to the checked-in PyTorch weights if graphs are missing. Generic bottle and cup support requires the third graph. The slim serving image uses only the generated graphs. CPU is the default. For CUDA use a compatible GPU build of ONNX Runtime in place of the CPU package with `DEVICE=cuda`. Verify provider availability before relying on acceleration.

Class IDs 0–20 follow [class_names.json](class_names.json). The UI renders `plastic carry` as Plastic bag. ID 21 is trash, 22 is bottle and 23 is cup. MIRA's other classes reuse the primary IDs. Detection uses per-class NMS, then removes overlapping duplicates in order of priority, first the specialist, then shape and then material. This favors subtype labels but can miss heavily overlapping objects. The historical training reports relate to separate datasets and cannot be compared as a single accuracy score.

Optional single-model settings are `recycleai_yolo21` and `mira_exp019`. The older `bower_multihead` path requires its own fork and checkpoint, neither included nor exercised here. The default configuration does not use it.

## Fine-tune with camera-specific examples

Collect annotated stills of common errors and negative frames from the intended site. Include crushed and partially obscured items, cloth, bags, paper, cups, plastic and glass bottles under different lighting. Split by recording session and location before sampling nearby frames. Keep distinct train, validation and test folders. In a local YOLO data YAML, define those splits and the ordered names in class_names.json. Verify actual annotation IDs against the names. A different dataset's numeric IDs are unsafe to reuse directly.

From the backend folder with the full development dependencies, run the following commands. Choose a GPU device only if the installed PyTorch build supports it.

```sh
python -m tools.finetune path/to/data.yaml --check-only
python -m tools.finetune path/to/data.yaml --device cpu --epochs 40 --batch 4
```

This starts transfer learning from the existing 21-class checkpoint, validates the candidate and exports a separate ONNX file under the new run. The check-only option verifies the declared split names and class order. Review per-class recall, false alarms and tracking counts before selecting the candidate with `MODEL_PATH` (absolute or relative to the project root). Original weights are preserved. No new training was performed for the current release.

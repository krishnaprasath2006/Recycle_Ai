# Trained model

`best.pt` is the best checkpoint from the supplied ReCycleAI URWDD_YOLO 30-epoch training run.

- Training dataset: URWDD_YOLO only
- Model: YOLO11n pretrained
- Epochs requested: 30
- Input image size: 640
- Classes: 21

The API loads this file lazily on the first detection request.

# Detection and camera measurements

## Still images

The [IURWDD v2](https://www.kaggle.com/datasets/ayandaslm10/iurwdd-v2) test directory contained 505 JPEGs and 1,355 annotated objects. Its 12 labels differ from the repository's 21. The split sizes match the historical training summary. Image overlap with the original training data cannot be ruled out. These results describe this split only. No images or weights from the evaluation dataset are included in the repository.

| Inference path | Precision | Recall | Micro F1 | Box-only F1 | Mean absolute count error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old 5-class default, reconstructed | 18.06% | 3.84% | 6.33% | 21.55% | 2.19 |
| Old 21-class option, reconstructed | 39.27% | 30.92% | 34.60% | 52.35% | 1.68 |
| Corrected 21-class input, 640 px, confidence 0.25 | 53.26% | 50.04% | 51.60% | 67.66% | 1.12 |
| Fast, 384 px, confidence 0.30 | 59.11% | 40.96% | 48.39% | 65.91% | 1.16 |
| Detail ensemble, 640 px, confidence 0.30 | 57.26% | 46.27% | 51.18% | 69.71% | 1.07 |

The clearest improvement came from fixing the RGB/BGR input mismatch and using the specialist. The two original paths were reconstructed using the same ONNX exports, old channel order, 0.25 confidence and 0.70 NMS IoU. This controls for the runtime and approximates the previous PyTorch results. The corrected runs use 0.55 NMS IoU. Fast here measures the primary detector alone. The camera also rechecks tentative tracks using Detail.

Detail improved localization and absolute count error, with slightly lower label F1 than the corrected single detector. To prioritize class recall, try the single 21-class model and 0.25 confidence. Under the Detail setting, 21 of 29 labeled plastic bottles and 86 of 135 paper cups were matched, with 7 and 58 respective false positives. Paper recall was only 56 of 269. The 12-class evaluation cannot verify cloth or bag subtype accuracy. A handkerchief can at most be labeled cloth.

**Method.** Each prediction in descending score order can match one unused annotation at IoU ≥ 0.50. Label-aware scoring requires the same mapped class. Plastic carry, plastic sack and nylon map to plastic, glass bottle to glass, cardboard and newspaper to paper, and labels outside the 12-class set to others. This penalizes broad material predictions on specific objects. Box-only matching ignores the class. Micro F1 pools true positives, false positives and false negatives over the split. Count error averages the absolute difference between predicted and labeled totals per photo. These metrics are distinct from mAP and tracking accuracy.

For development, 169 validation photos (every sixth image in filename order) informed the scale and threshold choices. Increasing the long side from 640 to 960 lowered the single-model validation F1 from 52.70% to 48.69% at confidence 0.25. No gradient updates were made.

To reproduce, generate all three ONNX graphs, unpack the dataset separately and run from the backend directory.

```sh
python -m tools.evaluate /path/to/NEW_DATASET/test
```

## End-to-end browser timing

Two runs of just over a minute with a 32 FPS simulated camera produced about **30.8 and 31.4 completed analyses/s**. Chromium replayed a static glass-bottle photo (TACO image ID 0, [thumbnail](https://img.tacodataset.org/thumb/33978196618_640.jpg)) at 640 × 360 through the built React UI and a loopback FastAPI server. The CPU was an AMD EPYC 9V74 with four ONNX inference threads. The session kept one visible object and a total of one when the new minute counter returned to zero. The included camera test measures successful responses after the first result.

These runs cover frame encoding, network loopback, inference and browser updates for a simple stationary scene. They do not establish 32 FPS on a laptop or remote deployment, or tracking accuracy on moving piles. Run the browser test in the README and compare manually counted video from the actual site. The separate server benchmark measures warmed JPEG decode, inference and response construction with no browser or HTTP overhead.

"""Measure warm decode + inference + response creation on a representative local photo."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from app.services.detector import detect_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--frames", type=int, default=100)
    args = parser.parse_args()
    original = args.image.read_bytes()
    image = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
    if image is None or args.frames < 1:
        parser.error("Use a readable photo and a positive frame count.")
    ratio = min(1, 640 / max(image.shape[:2]))
    resized = cv2.resize(image, None, fx=ratio, fy=ratio)
    jpeg = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
    print(
        "Server only, no browser or network. Fast frame excludes occasional detail checks."
    )
    for name, content, live, fast in [
        ("fast", jpeg, True, True),
        ("detail", jpeg, True, False),
        ("upload", original, False, False),
    ]:
        timings = []
        for i in range(args.frames + 3):
            start = perf_counter()
            result = detect_image(content, live=live, fast=fast)
            if i >= 3:
                timings.append(1000 * (perf_counter() - start))
        p50, p95 = np.percentile(timings, [50, 95])
        print(
            f"{name} median {p50:.1f} ms, p95 {p95:.1f} ms, {1000 / np.mean(timings):.1f} calls/s, {result['counts']}"
        )


if __name__ == "__main__":
    main()

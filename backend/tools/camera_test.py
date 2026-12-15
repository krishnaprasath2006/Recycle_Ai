"""Exercise the built app via Chromium and a simulated 32 FPS camera."""

import argparse
import tempfile
from pathlib import Path
from time import perf_counter

import cv2
from playwright.sync_api import sync_playwright


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("photo", type=Path)
    p.add_argument("--chromium")
    args = p.parse_args()
    source = cv2.imread(str(args.photo))
    if source is None:
        p.error("Supply a readable photo")
    h, w = source.shape[:2]
    ratio = min(640 / w, 360 / h)
    resized = cv2.resize(source, (round(w * ratio), round(h * ratio)))
    dy, dx = 360 - resized.shape[0], 640 - resized.shape[1]
    frame = cv2.copyMakeBorder(
        resized, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2, cv2.BORDER_REPLICATE
    )
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).tobytes()
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as playwright:
        path = Path(tmp) / "camera.y4m"
        with path.open("wb") as f:
            f.write(b"YUV4MPEG2 W640 H360 F32:1 Ip A1:1 C420\n")
            for _ in range(32):
                f.write(b"FRAME\n" + yuv)
        browser = playwright.chromium.launch(
            executable_path=args.chromium,
            args=[
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
                "--use-file-for-fake-video-capture=" + str(path),
            ],
        )
        page = browser.new_page()
        hits = []
        errors = []

        def response(r):
            if "/api/frame?" in r.url:
                if r.ok:
                    hits.append(perf_counter())
                else:
                    errors.append(str(r.status))

        page.on("response", response)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto("http://127.0.0.1:8000", wait_until="networkidle")
        page.locator("input[type=file]").set_input_files(str(args.photo))
        page.locator("img").wait_for()
        page.get_by_role("button", name="Live camera").click()
        page.get_by_role("button", name="Start camera").click()
        page.locator(".live").wait_for()
        page.wait_for_timeout(62500)
        print(page.locator("aside").inner_text())
        assert "MIN 02" in page.locator("aside").inner_text()
        page.get_by_role("button", name="Stop camera").click()
        n = len(hits)
        page.wait_for_timeout(500)
        assert len(hits) <= n + 1 and n > 2 and not errors, errors
        print(f"{n} successful responses, {(n - 1) / (hits[n - 1] - hits[0]):.2f} FPS")
        browser.close()


if __name__ == "__main__":
    main()

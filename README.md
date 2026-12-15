# ReCycleAI

## Vercel deployment branch

The Vercel build runs the three exported ONNX models in a web worker. Photos and live frames stay in the browser. The first scan downloads about 42 MB of runtime and model assets. Use a current browser with WebAssembly SIMD and OffscreenCanvas. Detection speed depends on the device. Earlier FastAPI performance figures apply to the server build only. The [sample coffee photograph](https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/_fetchers.py) is CC0 by Rachel Michetti. The [YOLO11 models](https://www.ultralytics.com/license) use the Ultralytics AGPL-3.0 distribution. See [model sources](backend/models/README.md).

Use the Git branch `vercel-live` with the Vite preset and the included vercel.json. To reproduce the browser build, run `npm ci`, `npm run build:browser` and `npm run preview` from `frontend`. Use the Vercel response headers for multithreaded WASM. No API keys or environment variables are required.

## Local FastAPI build

Upload a photo or start a camera session to find waste objects, see labeled boxes and count new arrivals by minute. No login, database, API key or hosted prediction service is required. FastAPI serves the built React UI and runs the detector on the same machine.

## Run on Windows

1. Install Python 3.12 or 3.11 with the Windows Python launcher and Node.js 22 LTS. Extract the entire repository before starting.
2. Double-click `setup_windows.bat`. The first run needs internet for dependencies and a checksum-verified YOLO11n download. It builds three local ONNX graphs and the frontend.
3. Double-click `run_backend.bat`. After startup, open [http://127.0.0.1:8000](http://127.0.0.1:8000). Keep that terminal open. A second frontend server is only needed for development.

Upgrading an existing checkout? Check the root `.env` for old overrides. Use `DETECTION_MODEL=ensemble`, `LIVE_DETECTION_FPS=32` and remove an old `MODEL_PATH` override to enable the new defaults. The environment file is optional. See [.env.example](.env.example).

## Detect and count

- **Image upload** starts analysis automatically. Choose up to ten JPEG, PNG or WebP photos, up to 15 MiB and 20 megapixels each, 31 MiB total in the UI. Select each result to see its breakdown, review confidence or save the annotated JPEG. The service corrects orientation and limits the preview's long side to 2560 px. Coordinates refer to the returned preview.
- **Live camera** asks for video only. Fast mode uses a 384 px primary detector and checks new candidates at 640 px at most once per second. Detail runs the full ensemble at 640 px on every processed frame. Choose the mode before starting. The FPS display measures completed analyses. The camera request targets 32 FPS. Network latency, hardware, other users, scene complexity and browser scheduling affect throughput.
- **Visible** counts confirmed tracks seen in the latest analyzed frame. **This min** counts newly confirmed IDs in a 60-second window starting at camera start. **Session** adds those arrivals across all minutes. The previous 60 minutes stay in browser memory. A stationary item stays visible across the minute boundary without another arrival. A new session starts fresh.
- **Confidence** applies to the next upload or session. Higher values can reduce false detections and miss faint objects. Use a steady camera and keep moving objects separated. The tracker uses time, motion and spatial overlap, with two sightings to confirm. It keeps IDs through short gaps up to 1.3 seconds. Crowded crossings, long gaps, camera rotation and re-entry can cause missed or repeated counts.

The app detects visual objects. It cannot establish whether a bottle has actually been discarded or whether local collection accepts it. The model has a cloth class, with no separate handkerchief class. See [models and labels](backend/models/README.md) and [measurements](EVALUATION.md).

## Deploy on a container host

Build from the repository root. The multi-stage Dockerfile exports the models at build time and keeps PyTorch and the frontend build tools out of the serving image. The final process runs without root privileges. It warms both modes before serving requests.

```sh
docker build -t recycleai .
docker run --rm -p 8000:8000 recycleai
```

Set the host's health check to `/health` and use its supplied `PORT` (default 8000). Serve the site through HTTPS so remote browsers can use the camera. The local loopback URL works over HTTP. A static-only host cannot run inference.

Images and live frames travel to your FastAPI server. The app does not maintain an image archive. Multipart uploads can use temporary disk space. Stop, tab switching and page exit release the camera. Avoid logging request bodies. Before anonymous public traffic, enable edge rate limits and a 32 MiB request cap. Forward Content-Length. The service limits decoding and inference to one operation per process, returns 429 on contention and retries busy camera requests. Scale with additional replicas after measuring concurrency and memory. Tracking is isolated in each browser. No sticky sessions are needed.

Use the same origin for the UI and API when possible. For separate origins set `VITE_API_BASE_URL` before building the UI and `CORS_ORIGINS` for the backend. Review the model and software licenses before publishing, including [Ultralytics licensing](https://www.ultralytics.com/license).

## Development

From the repository root on Linux with Python 3.12, Node 22 and OpenCV system libraries available, run the following commands. For a CPU-only environment install the CPU builds of torch 2.8.0 and torchvision 0.23.0 from PyTorch first, as shown in the Dockerfile.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r backend/requirements-dev.txt
python backend/tools/export.py
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

For hot reload use `npm --prefix frontend run dev` on port 5175 alongside the API, or run `run_frontend.bat` on Windows. The Vite proxy routes /api to port 8000.

| Endpoint | Input and output |
| --- | --- |
| GET /health, GET /api/model | Availability, active model, labels, settings |
| POST /api/detect | Multipart field `file`. Preview JPEG data URL, class counts, confidence, coordinates and timings |
| POST /api/detect/batch | Repeated `files` fields. Individual failures and results in input order |
| POST /api/frame | Raw `image/jpeg` body up to 1 MiB and 2.1 MP. Use `fast=true` or `fast=false`. JSON boxes and counts only |

Detection endpoints accept `?confidence=0.30` (range 0.05–0.95). See `/docs` for the generated API reference.

## Verification

```sh
npm --prefix frontend test
cd backend
python -m pytest -q
python -m tools.benchmark path/to/photo.jpg --frames 100
```

Optional browser test with the built service running on loopback port 8000 and a photo of one object, from the backend directory:

```sh
python -m pip install playwright
python -m playwright install chromium
python -m tools.camera_test path/to/photo.jpg
```

The test replays the photo as a 32 FPS camera for just over a minute and checks startup, rollover and shutdown. It prints the observed totals and completed response rate. Use real moving video and target hardware for final acceptance.

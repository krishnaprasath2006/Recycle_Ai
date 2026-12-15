import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes.detection import MAX_FRAME, MAX_IMAGE, router
from app.core.config import APP_NAME, CORS_ORIGINS, PROJECT_ROOT
from app.services.detector import get_active_model_info, model_is_available, predict


@asynccontextmanager
async def lifespan(app):
    # In production a broken graph should fail startup before we report ready.
    if os.getenv("WARMUP", "0") == "1":
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        predict(image, 0.30, False)
        predict(image, 0.30, True)
    yield


app = FastAPI(title=APP_NAME, version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def request_limits(request: Request, call_next):
    if request.method == "POST":
        limit = {"/api/frame": MAX_FRAME, "/api/detect/batch": 32 * 1024**2}.get(
            request.url.path, MAX_IMAGE + 65536
        )
        length = request.headers.get("content-length", "")
        if (
            not length.isdecimal()
            or len(length) > 12
            or "transfer-encoding" in request.headers
        ):
            return JSONResponse({"detail": "A valid Content-Length is required."}, 411)
        if int(length) > limit:
            return JSONResponse(
                {"detail": "Request too large. Use smaller images."}, 413
            )
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Permissions-Policy"] = "camera=(self), microphone=()"
    if request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store"
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(router)


@app.get("/health")
def health():
    ready = model_is_available()
    return JSONResponse(
        {
            "status": "ok" if ready else "unavailable",
            "model_available": ready,
            "active_model": get_active_model_info(),
        },
        200 if ready else 503,
    )


dist = PROJECT_ROOT / "frontend/dist"
if (dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=dist, html=True), name="web")
else:

    @app.get("/")
    def root():
        return {"message": "ReCycleAI API is running", "docs": "/docs"}

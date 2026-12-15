import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.schemas.detection import BatchDetectionResponse, DetectionResponse
from app.services.detector import (
    BadImage,
    Busy,
    detect_image,
    get_active_model_info,
    list_available_models,
)

router = APIRouter(prefix="/api", tags=["detection"])
MAX_IMAGE = 15 * 1024**2
MAX_FRAME = 1024**2
Threshold = Annotated[float | None, Query(ge=0.05, le=0.95)]
logger = logging.getLogger(__name__)


@router.get("/model")
def model_info():
    return {"active": get_active_model_info(), "available": list_available_models()}


async def infer(content, confidence, *, live=False, fast=False):
    if not content:
        raise HTTPException(400, "Empty image.")
    if len(content) > (MAX_FRAME if live else MAX_IMAGE):
        raise HTTPException(413, "Image is too large.")
    try:
        return await run_in_threadpool(
            detect_image, content, confidence, live=live, fast=fast
        )
    except BadImage as exc:
        raise HTTPException(400, str(exc)) from exc
    except Busy as exc:
        raise HTTPException(
            429, "Detector busy. Retry shortly.", headers={"Retry-After": "1"}
        ) from exc
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(
            503, "Detection unavailable. Check the model setup and server logs."
        ) from exc


@router.post(
    "/detect", response_model=DetectionResponse, response_model_exclude_none=True
)
async def detect(file: UploadFile, confidence: Threshold = None):
    return await infer(await file.read(MAX_IMAGE + 1), confidence)


@router.post(
    "/frame", response_model=DetectionResponse, response_model_exclude_none=True
)
async def frame(request: Request, confidence: Threshold = None, fast: bool = True):
    if request.headers.get("content-type", "").split(";")[0] != "image/jpeg":
        raise HTTPException(415, "Send a JPEG frame.")
    return await infer(await request.body(), confidence, live=True, fast=fast)


@router.post(
    "/detect/batch",
    response_model=BatchDetectionResponse,
    response_model_exclude_none=True,
)
async def detect_batch(files: list[UploadFile], confidence: Threshold = None):
    if not 1 <= len(files) <= 10:
        raise HTTPException(400, "Select 1–10 images.")
    results = []
    for file in files:
        name = file.filename or "image"
        try:
            res = await infer(await file.read(MAX_IMAGE + 1), confidence)
            results.append(dict(filename=name, ok=True, **res))
        except HTTPException as exc:
            if exc.status_code not in (400, 413):
                raise
            results.append({"filename": name, "ok": False, "error": exc.detail})
    n = sum(item["ok"] for item in results)
    return {
        "results": results,
        "model": get_active_model_info(),
        "total": len(results),
        "succeeded": n,
        "failed": len(results) - n,
    }

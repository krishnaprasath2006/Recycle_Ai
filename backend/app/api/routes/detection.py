from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from io import BytesIO
from typing import List

from app.core.config import ACTIVE_MODEL, DETECTION_MODEL
from app.schemas.detection import BatchDetectionResponse, BatchItemResult, DetectionResponse
from app.services.detector import detect_image, get_active_model_info, list_available_models

router = APIRouter(prefix="/api", tags=["detection"])
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_BATCH_FILES = 10


@router.get("/model")
def model_info():
    """Return active model metadata and available model options."""
    return {
        "active": get_active_model_info(),
        "available": list_available_models(),
    }


def _validate_image_bytes(content: bytes, filename: str = "image") -> None:
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 15 MB or smaller.")
    try:
        with Image.open(BytesIO(content)) as image:
            image.verify()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")


@router.post("/detect", response_model=DetectionResponse)
async def detect(
    file: UploadFile = File(...),
    confidence: float = Query(default=None, ge=0.05, le=0.95),
):
    content = await file.read()
    _validate_image_bytes(content, file.filename or "image")

    try:
        return detect_image(content, confidence=confidence)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Detection failed: {exc}")


@router.post("/detect/batch", response_model=BatchDetectionResponse)
async def detect_batch(
    files: List[UploadFile] = File(...),
    confidence: float = Query(default=None, ge=0.05, le=0.95),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Upload at most {MAX_BATCH_FILES} images at a time.")

    results: list[BatchItemResult] = []
    succeeded = 0
    failed = 0

    # Sequential processing to protect CPU/memory on laptops.
    for f in files:
        name = f.filename or "image"
        try:
            content = await f.read()
            _validate_image_bytes(content, name)
            res = detect_image(content, confidence=confidence)
            results.append(BatchItemResult(
                filename=name,
                ok=True,
                count=res["count"],
                detections=res["detections"],
                annotated_image=res["annotated_image"],
                inference_ms=res.get("inference_ms"),
            ))
            succeeded += 1
        except HTTPException as exc:
            results.append(BatchItemResult(filename=name, ok=False, error=str(exc.detail)))
            failed += 1
        except FileNotFoundError as exc:
            # Model missing is a fatal condition for the whole batch.
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            results.append(BatchItemResult(filename=name, ok=False, error=f"Detection failed: {exc}"))
            failed += 1

    return BatchDetectionResponse(
        results=results,
        model={
            "id": ACTIVE_MODEL.get("id"),
            "name": ACTIVE_MODEL.get("name"),
            "num_classes": ACTIVE_MODEL.get("num_classes"),
            "type": ACTIVE_MODEL.get("type", "single_head"),
        },
        total=len(results),
        succeeded=succeeded,
        failed=failed,
    )

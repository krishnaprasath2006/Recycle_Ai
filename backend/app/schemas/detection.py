from typing import Any

from pydantic import BaseModel, Field


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    x1: float
    y1: float
    x2: float
    y2: float
    # Optional multi-head (Bower) fields
    object_type: str | None = None
    material_type: str | None = None
    object_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    material_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    object_class_id: int | None = None
    material_class_id: int | None = None


class ModelInfo(BaseModel):
    id: str
    name: str
    num_classes: Any = None
    type: str | None = None


class DetectionResponse(BaseModel):
    count: int
    detections: list[Detection]
    width: int
    height: int
    counts: dict[str, int]
    annotated_image: str | None = None
    inference_ms: float | None = None
    model: ModelInfo | None = None


class BatchItemResult(BaseModel):
    counts: dict[str, int] | None = None
    filename: str
    ok: bool
    count: int | None = None
    detections: list[Detection] | None = None
    annotated_image: str | None = None
    inference_ms: float | None = None
    error: str | None = None


class BatchDetectionResponse(BaseModel):
    results: list[BatchItemResult]
    model: ModelInfo | None = None
    total: int
    succeeded: int
    failed: int

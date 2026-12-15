from pydantic import BaseModel, Field
from typing import Optional, Any


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    x1: float
    y1: float
    x2: float
    y2: float
    # Optional multi-head (Bower) fields
    object_type: Optional[str] = None
    material_type: Optional[str] = None
    object_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    material_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    object_class_id: Optional[int] = None
    material_class_id: Optional[int] = None


class ModelInfo(BaseModel):
    id: str
    name: str
    num_classes: Any = None
    type: Optional[str] = None


class DetectionResponse(BaseModel):
    count: int
    detections: list[Detection]
    annotated_image: str  # JPEG data URL for the frontend preview
    inference_ms: Optional[float] = None
    model: Optional[ModelInfo] = None


class BatchItemResult(BaseModel):
    filename: str
    ok: bool
    count: Optional[int] = None
    detections: Optional[list[Detection]] = None
    annotated_image: Optional[str] = None
    inference_ms: Optional[float] = None
    error: Optional[str] = None


class BatchDetectionResponse(BaseModel):
    results: list[BatchItemResult]
    model: Optional[ModelInfo] = None
    total: int
    succeeded: int
    failed: int

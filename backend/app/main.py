from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.detection import router as detection_router
from app.core.config import APP_NAME, CORS_ORIGINS, MODEL_PATH, DETECTION_MODEL
from app.services.detector import model_is_available, get_active_model_info


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Model is loaded lazily on the first /api/detect request.
    yield


app = FastAPI(title=APP_NAME, version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(detection_router)


@app.get("/")
def root():
    return {"message": "ReCycleAI API is running", "docs": "/docs"}


@app.get("/health")
def health():
    info = get_active_model_info()
    return {
        "status": "ok",
        "model_available": model_is_available(),
        "model_path": str(MODEL_PATH),
        "active_model": {
            "id": info.get("id"),
            "name": info.get("name"),
            "type": info.get("type"),
            "num_classes": info.get("num_classes"),
            "class_names": info.get("class_names"),
            "object_classes": info.get("object_classes", []),
            "material_classes": info.get("material_classes", []),
        },
    }

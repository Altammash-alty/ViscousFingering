"""
FastAPI Prediction Server — Real-Time Hybrid Classification
============================================================
Accepts an uploaded image file, runs the full hybrid pipeline,
and returns a JSON response with the predicted class and confidence.

Usage:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import io
import logging
import os
import sys
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.predict import HybridPredictor

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── App initialization ──────────────────────────────────────────
app = FastAPI(
    title="Hybrid Image Classifier",
    description="Multi-layer hybrid classification: CNN → Clustering → Secondary Models → Fusion",
    version="1.0.0",
)

# Global predictor (loaded once at startup)
predictor: HybridPredictor | None = None

CONFIG_PATH = os.environ.get("CONFIG_PATH", "configs/config.yaml")


# ── Response schemas ────────────────────────────────────────────
class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    all_probabilities: dict[str, float] | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    num_classes: int | None = None


# ── Startup event ──────────────────────────────────────────────
@app.on_event("startup")
async def load_models():
    global predictor
    try:
        predictor = HybridPredictor(CONFIG_PATH)
        logger.info("Models loaded successfully!")
    except Exception as e:
        logger.error("Failed to load models: %s", e)
        logger.warning("Server running without models. Train the models first.")


# ── Endpoints ──────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check server and model readiness."""
    return HealthResponse(
        status="ok" if predictor else "models_not_loaded",
        model_loaded=predictor is not None,
        num_classes=predictor.num_classes if predictor else None,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """
    Upload an image and receive the hybrid classification result.

    Accepts: JPEG, PNG, BMP, TIFF image files.

    Returns:
        {
            "predicted_class": "class_name",
            "confidence": 0.95,
            "all_probabilities": {"class1": 0.95, "class2": 0.03, ...}
        }
    """
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Train the models first.",
        )

    # Validate file type
    allowed = {"image/jpeg", "image/png", "image/bmp", "image/tiff"}
    if file.content_type not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Allowed: {allowed}",
        )

    # Save to temp file and run prediction
    try:
        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        result = predictor.predict(tmp_path)
        return PredictionResponse(**result)

    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.get("/classes")
async def list_classes():
    """Return the list of class names the model was trained on."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded.")
    return {"classes": predictor.class_names}


# ── Run directly ───────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

"""
main.py
=======
FastAPI application — the backend API server for the Fake News Detector.

WHY FASTAPI over Flask?
  - Automatic request/response validation via Pydantic
  - Auto-generated interactive docs at /docs (Swagger UI)
  - Built-in async support
  - Much faster in production
  - Better for modern Python (type hints, etc.)

ENDPOINTS:
  GET  /             → Health check
  GET  /health       → Detailed health + model status
  POST /predict      → Main prediction endpoint
  GET  /model-info   → Info about the loaded model

RUN WITH:
  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from app.model import load_model, predict, is_model_loaded, get_model_info

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger(__name__)


# ── Lifespan (runs on startup/shutdown) ────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the ML model when the API starts.
    This is the modern FastAPI replacement for @app.on_event("startup").
    """
    log.info("🚀 Starting Fake News Detector API...")
    success = load_model()
    if success:
        log.info("✅ Model loaded successfully. API is ready.")
    else:
        log.warning(
            "⚠️  Model not loaded. Train the model first with: "
            "python train/train.py"
        )
    yield  # API runs here
    log.info("🔴 Shutting down API.")


# ── App Instance ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="Fake News Detector API",
    description=(
        "Analyzes news headlines and articles to classify them as "
        "FAKE, REAL, or MISLEADING using NLP and Machine Learning."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS Middleware ────────────────────────────────────────────────────────────
# CORS = Cross-Origin Resource Sharing
# This allows the frontend (running on a different port/domain) to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # In production, replace with your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Models ──────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """
    Defines the shape of a POST /predict request body.
    FastAPI automatically validates this — if 'text' is missing, it returns 422.
    """
    text: str = Field(
        ...,                        # '...' means required (no default)
        min_length=10,
        max_length=10_000,
        description="News headline or article text to analyze",
        examples=["Scientists discover new treatment for Alzheimer's disease"]
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Text must not be empty or whitespace only.")
        return v.strip()


class PredictResponse(BaseModel):
    """
    Defines the shape of a POST /predict response.
    Pydantic validates this on the way OUT too — no accidental leaks.
    """
    success: bool
    label: str | None = None
    confidence: float | None = None
    confidence_label: str | None = None
    probabilities: dict | None = None
    features: dict | None = None
    explanation: str | None = None
    error: str | None = None
    processing_time_ms: float | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_info: dict
    api_version: str


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    """
    Root endpoint — quick check that the API is alive.
    Used by monitoring tools, load balancers, etc.
    """
    return {
        "message": "Fake News Detector API is running 🚦",
        "docs": "/docs",
        "predict": "POST /predict",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """
    Detailed health endpoint — returns model status and metadata.
    Useful for debugging deployment issues.
    """
    return HealthResponse(
        status="ok" if is_model_loaded() else "degraded",
        model_loaded=is_model_loaded(),
        model_info=get_model_info(),
        api_version="1.0.0",
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_endpoint(request: PredictRequest):
    """
    Main prediction endpoint.

    Takes a news text, runs it through the NLP pipeline, and returns:
    - The predicted label (FAKE / REAL / MISLEADING)
    - The model's confidence (0.0 – 1.0)
    - Per-class probabilities
    - Plain-English explanation
    - Extracted text features

    Example request body:
    ```json
    { "text": "SHOCKING: Scientists PROVE vaccines cause autism!!!" }
    ```
    """
    # ── Guard: model must be loaded ──
    if not is_model_loaded():
        raise HTTPException(
            status_code=503,
            detail="Model not available. Train it first with: python train/train.py",
        )

    # ── Time the prediction ──
    start = time.perf_counter()

    result = predict(request.text)

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    # ── Handle prediction errors ──
    if result.get("error"):
        return PredictResponse(
            success=False,
            error=result["error"],
            processing_time_ms=elapsed_ms,
        )

    # ── Return full result ──
    return PredictResponse(
        success=True,
        label=result["label"],
        confidence=result["confidence"],
        confidence_label=result["confidence_label"],
        probabilities=result["probabilities"],
        features=result["features"],
        explanation=result["explanation"],
        processing_time_ms=elapsed_ms,
        error=None,
    )


@app.get("/model-info", tags=["Model"])
def model_info():
    """
    Returns metadata about the currently loaded model.
    Useful for monitoring model versioning and performance stats.
    """
    return get_model_info()

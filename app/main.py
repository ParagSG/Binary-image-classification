"""FastAPI inference service for the Cats vs Dogs classifier (M2, M5).

Endpoints:
    GET  /health   - liveness/readiness check
    POST /predict  - accepts an image file, returns predicted label + class probabilities
    GET  /metrics  - Prometheus-format request count / latency metrics

Local-only academic deployment (BITS Pilani MLOps assignment): no auth is
applied since this runs on the developer's own machine / CI runner as a demo
service handling non-sensitive pet photos, not real user data.
# SECURITY-DEVIATION: no authentication on /predict - acceptable only because
# this is a local-only, non-production, single-user academic deployment. A
# production deployment of this service would require OIDC/OAuth2 via an IdP
# and would not expose /metrics or detailed errors publicly.
"""
import logging
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from app.schemas import HealthResponse, PredictResponse
from src.models.predict import load_model, predict, preprocess_image_bytes

# --- Structured logging setup ------------------------------------------------
# Logs request metadata only (method, path, status, latency, correlation id).
# Never logs image bytes, model output probabilities alongside PII, or secrets.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s level=%(levelname)s %(message)s",
)
logger = logging.getLogger("catsdogs-inference")

# --- Prometheus metrics (M5: basic monitoring) -------------------------------
REQUEST_COUNT = Counter(
    "inference_requests_total", "Total requests", ["endpoint", "status_code"]
)
REQUEST_LATENCY = Histogram(
    "inference_request_latency_seconds", "Request latency in seconds", ["endpoint"]
)

MODEL_PATH = Path(__import__("os").environ.get("MODEL_PATH", "models/model.pt"))
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}

app = FastAPI(title="Cats vs Dogs Inference Service", version="1.0.2")

_model = None  # populated at startup; kept module-level, never re-loaded per-request


@app.on_event("startup")
def _startup() -> None:
    global _model
    try:
        _model = load_model(str(MODEL_PATH))
        logger.info(f"Model loaded from {MODEL_PATH}")
    except FileNotFoundError:
        # Fail visibly (health check reports model_loaded=False, /predict 503s)
        # rather than silently serving an untrained model - fail securely.
        _model = None
        logger.error(f"Model weights not found at {MODEL_PATH}; /predict will return 503")


@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    correlation_id = str(uuid.uuid4())
    start = time.time()
    try:
        response = await call_next(request)
    except Exception:
        latency = time.time() - start
        logger.exception(f"Unhandled error id={correlation_id} path={request.url.path}")
        REQUEST_COUNT.labels(endpoint=request.url.path, status_code="500").inc()
        REQUEST_LATENCY.labels(endpoint=request.url.path).observe(latency)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},  # generic - no stack trace to client
            headers={"X-Correlation-Id": correlation_id},
        )
    latency = time.time() - start
    REQUEST_COUNT.labels(endpoint=request.url.path, status_code=str(response.status_code)).inc()
    REQUEST_LATENCY.labels(endpoint=request.url.path).observe(latency)
    logger.info(
        f"id={correlation_id} method={request.method} path={request.url.path} "
        f"status={response.status_code} latency_ms={round(latency * 1000, 1)}"
    )
    response.headers["X-Correlation-Id"] = correlation_id
    return response


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=_model is not None)


@app.get("/version")
def version() -> dict:
    """Small, visible endpoint for demonstrating the CI/CD pipeline: a code
    change here should be observable in the live service after push -> CI ->
    CD without any manual deployment step."""
    return {"version": app.version}


@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(file: UploadFile = File(...)) -> PredictResponse:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not available")

    # Allow-list content type - reject anything else before it touches decoding logic.
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported file type; use JPEG or PNG")

    raw_bytes = await file.read()
    try:
        tensor = preprocess_image_bytes(raw_bytes)
    except ValueError:
        # Generic message to the caller; details already captured by the
        # request logging middleware's status/latency line, not the raw error.
        raise HTTPException(status_code=400, detail="Invalid or corrupt image")

    label, probabilities = predict(_model, tensor)
    return PredictResponse(label=label, probabilities=probabilities)


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

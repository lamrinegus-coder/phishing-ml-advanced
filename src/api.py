from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from src.config import (
    DEFAULT_MODEL_PATH,
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    STATIC_INDEX_PATH,
    setup_logging,
)
from src.explain_url import explain_url_prediction, load_model_bundle

logger = setup_logging()


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        load_model_bundle(DEFAULT_MODEL_PATH)
    except FileNotFoundError as exc:
        logger.warning("Startup model preload skipped: %s", exc)
    yield


app = FastAPI(
    title="Explainable Phishing URL Detection API",
    version="2.0.0",
    description="Domain-grouped ML phishing URL detector with SHAP explainability.",
    lifespan=lifespan,
)


class UrlCheckRequest(BaseModel):
    url: str = Field(..., min_length=1, description="Target URL to inspect")


class BatchUrlCheckRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=100, description="Up to 100 URLs to inspect")


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    if STATIC_INDEX_PATH.exists():
        return FileResponse(STATIC_INDEX_PATH)
    return HTMLResponse("<h3>Explainable Phishing URL Detection API is running.</h3>")


@app.get("/health")
def health() -> dict:
    model_name = "unloaded"
    if DEFAULT_MODEL_PATH.exists():
        bundle = load_model_bundle(DEFAULT_MODEL_PATH)
        model_name = bundle.get("model_name", "unknown")
    return {
        "status": "ok",
        "version": "2.0.0",
        "model_name": model_name,
        "thresholds": {
            "medium_risk": MEDIUM_RISK_THRESHOLD,
            "high_risk": HIGH_RISK_THRESHOLD,
        },
    }


@app.post("/check-url")
def check_url(payload: UrlCheckRequest) -> dict:
    try:
        return explain_url_prediction(payload.url)
    except ValueError as exc:
        logger.warning("Invalid URL rejected in /check-url: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        logger.error("Model file missing in /check-url: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/check-urls")
def check_urls_batch(payload: BatchUrlCheckRequest) -> dict:
    results = []
    for raw_url in payload.urls:
        try:
            results.append({"ok": True, "data": explain_url_prediction(raw_url)})
        except ValueError as exc:
            results.append({"ok": False, "url": raw_url, "error": str(exc)})
    return {"count": len(results), "results": results}
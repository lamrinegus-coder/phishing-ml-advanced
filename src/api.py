import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.batch_predict import classify_risk
from src.explain_url import explain_url_prediction

app = FastAPI(
    title="Explainable Phishing URL Detector API",
    version="1.1.0",
    description="Layer 7 URL inspection service returning phishing probability, risk level, and indicator explanations.",
)

STATIC_INDEX = ROOT_DIR / "static" / "index.html"


class UrlCheckRequest(BaseModel):
    url: str = Field(..., min_length=3, description="URL to inspect, e.g., https://example.com")


@app.get("/", include_in_schema=False)
def home():
    if STATIC_INDEX.exists():
        return FileResponse(STATIC_INDEX)
    return {"message": "API is running. Visit /docs to test /check-url."}


@app.get("/health")
def health() -> dict:
    model_exists = (ROOT_DIR / "models" / "multi_source_phishing_model.joblib").exists()
    return {"status": "ok", "model_ready": model_exists}


@app.post("/check-url")
def check_url(payload: UrlCheckRequest) -> dict:
    try:
        explained = explain_url_prediction(payload.url)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    prob = explained["phishing_probability"]
    return {
        "url": explained["url"],
        "prediction": explained["prediction"],
        "phishing_probability": prob,
        "risk_level": classify_risk(prob),
        "model_used": explained["model_used"],
        "explanation": explained["explanation"],
        "top_indicators": explained["top_indicators"],
    }
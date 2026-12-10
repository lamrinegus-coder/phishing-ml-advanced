from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd

from src.config import DEFAULT_MODEL_PATH, HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD, setup_logging
from src.url_features import extract_url_feature_dict

logger = setup_logging()

MAX_URL_LENGTH = 2048

_MODEL_BUNDLE_CACHE: dict[str, Any] | None = None
_SHAP_EXPLAINER_CACHE: Any | None = None


def normalize_and_validate_url(url: str) -> str:
    cleaned = str(url or "").strip()
    if len(cleaned) < 3:
        raise ValueError("URL must be at least 3 characters long.")
    if len(cleaned) > MAX_URL_LENGTH:
        raise ValueError(f"URL exceeds maximum allowed length of {MAX_URL_LENGTH} characters.")
    normalized = cleaned if "://" in cleaned else f"http://{cleaned}"
    parsed = urlparse(normalized)
    host = (parsed.hostname or "").strip(".")
    if not host or ("." not in host and not host.replace(".", "").isdigit()):
        raise ValueError(f"Invalid URL host: '{url}'")
    return normalized


def _get_thresholds(bundle: dict[str, Any]) -> tuple[float, float]:
    meta = bundle.get("metadata") or {}
    tuned = meta.get("tuned_thresholds") or {}
    med = float(tuned.get("medium_risk", MEDIUM_RISK_THRESHOLD))
    high = float(tuned.get("high_risk", HIGH_RISK_THRESHOLD))
    if high <= med:
        high = min(0.95, round(med + 0.10, 4))
    return med, high


def classify_risk(probability: float, medium_thresh: float = MEDIUM_RISK_THRESHOLD, high_thresh: float = HIGH_RISK_THRESHOLD) -> str:
    if probability >= high_thresh:
        return "High Risk"
    if probability >= medium_thresh:
        return "Medium Risk"
    return "Low Risk"


def load_model_bundle(model_path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    global _MODEL_BUNDLE_CACHE
    path = Path(model_path)
    if _MODEL_BUNDLE_CACHE is not None and _MODEL_BUNDLE_CACHE.get("_path") == str(path):
        return _MODEL_BUNDLE_CACHE

    if not path.exists():
        logger.error("Model artifact not found at %s", path)
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. Run 'python -m src.train_multi' first."
        )

    bundle = joblib.load(path)
    bundle["_path"] = str(path)
    _MODEL_BUNDLE_CACHE = bundle
    logger.info("Loaded model bundle '%s' from %s", bundle.get("model_name", "unknown"), path)
    return bundle


def _get_tree_explainer(model: Any) -> Any | None:
    global _SHAP_EXPLAINER_CACHE
    if _SHAP_EXPLAINER_CACHE is not None:
        return _SHAP_EXPLAINER_CACHE

    try:
        import shap
    except ImportError:
        logger.warning("SHAP package not installed; falling back to feature-value indicators.")
        return None

    estimator = model.named_steps["clf"] if hasattr(model, "named_steps") and "clf" in model.named_steps else model
    try:
        _SHAP_EXPLAINER_CACHE = shap.TreeExplainer(estimator)
        logger.info("Initialized shap.TreeExplainer for %s", type(estimator).__name__)
        return _SHAP_EXPLAINER_CACHE
    except Exception as exc:
        logger.warning("Could not initialize shap.TreeExplainer (%s); using feature fallback.", exc)
        return None


def explain_url_prediction(url: str, model_path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    normalized_url = normalize_and_validate_url(url)
    bundle = load_model_bundle(model_path)
    model = bundle["model"]
    prob_model = bundle.get("calibrated_model") or model
    feature_names: list[str] = bundle["feature_names"]
    model_name: str = bundle.get("model_name", type(model).__name__)
    med_thresh, high_thresh = _get_thresholds(bundle)

    feat_dict = extract_url_feature_dict(normalized_url)
    X_df = pd.DataFrame([{col: feat_dict.get(col, 0) for col in feature_names}])

    prob = float(prob_model.predict_proba(X_df)[0, 1])
    pred_label = "Phishing" if prob >= med_thresh else "Legitimate"
    risk_level = classify_risk(prob, med_thresh, high_thresh)

    X_for_shap = X_df
    if hasattr(model, "named_steps") and "imputer" in model.named_steps:
        X_for_shap = pd.DataFrame(model.named_steps["imputer"].transform(X_df), columns=feature_names)

    explainer = _get_tree_explainer(model)
    top_indicators: list[dict[str, Any]] = []

    if explainer is not None:
        shap_values = explainer.shap_values(X_for_shap)
        if isinstance(shap_values, list):
            sv = np.asarray(shap_values[1])[0]
        else:
            arr = np.asarray(shap_values)
            sv = arr[0, :, 1] if arr.ndim == 3 else arr[0]

        ranked_indices = np.argsort(np.abs(sv))[::-1][:5]
        for idx in ranked_indices:
            fname = feature_names[int(idx)]
            impact = float(sv[int(idx)])
            direction = "increases phishing risk" if impact > 0 else "reduces phishing risk"
            top_indicators.append({
                "feature": fname,
                "value": feat_dict.get(fname),
                "shap_value": round(impact, 4),
                "direction": direction,
            })

        summary_parts = [
            f"{item['feature']}={item['value']} ({item['shap_value']:+.4f})"
            for item in top_indicators[:3]
        ]
        explanation = (
            f"Classified as {pred_label} ({risk_level}, p={prob:.4f}) using {model_name} "
            f"with SHAP contributions: " + ", ".join(summary_parts) + "."
        )
    else:
        non_zero = [
            (k, v) for k, v in feat_dict.items()
            if isinstance(v, (int, float)) and v != 0
        ][:5]
        top_indicators = [
            {"feature": k, "value": v, "shap_value": None, "direction": "observed feature"}
            for k, v in non_zero
        ]
        explanation = (
            f"Classified as {pred_label} ({risk_level}, p={prob:.4f}) using {model_name}. "
            f"Key observed features: " + ", ".join(f"{k}={v}" for k, v in non_zero[:3]) + "."
        )

    return {
        "url": url,
        "normalized_url": normalized_url,
        "prediction": pred_label,
        "phishing_probability": round(prob, 4),
        "risk_level": risk_level,
        "thresholds_used": {"medium_risk": med_thresh, "high_risk": high_thresh},
        "model_used": model_name,
        "explanation": explanation,
        "top_indicators": top_indicators,
    }


if __name__ == "__main__":
    sample = explain_url_prediction("https://secure-login-verify-account-update.example.com/auth")
    print(sample["explanation"])
    for ind in sample["top_indicators"]:
        print(" ", ind)
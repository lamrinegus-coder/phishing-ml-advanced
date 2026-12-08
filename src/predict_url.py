from pathlib import Path
import joblib
import pandas as pd
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from src.url_features import extract_url_features_df


def predict_single_url(url: str, model_path: str = "models/multi_source_phishing_model.joblib") -> dict:
    bundle_file = Path(model_path)
    if not bundle_file.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run 'python -m src.train_multi' first.")

    bundle = joblib.load(bundle_file)
    model = bundle["model"]
    feature_names: list[str] = bundle["feature_names"]
    top_1m_domains: set[str] = bundle.get("top_1m_domains", set())
    known_phish_urls: set[str] = bundle.get("known_phish_urls", set())

    ext_df = extract_url_features_df(
        pd.Series([url]), top_1m_domains=top_1m_domains, known_phish_urls=known_phish_urls
    )

    # Align with all training feature columns (missing HTML/DOM columns stay NaN for imputer/HGB)
    row_df = pd.DataFrame([{col: ext_df.iloc[0][col] if col in ext_df.columns else float("nan") for col in feature_names}])

    pred_label = int(model.predict(row_df)[0])
    phish_prob = float(model.predict_proba(row_df)[0][1])

    return {
        "url": url,
        "prediction": "Phishing" if pred_label == 1 else "Legitimate",
        "phishing_probability": round(phish_prob, 4),
        "model_used": bundle.get("model_name"),
    }


if __name__ == "__main__":
    sample_urls = [
        "https://www.google.com",
        "http://192.168.1.45/login/verify-account-update",
    ]
    for u in sample_urls:
        print(predict_single_url(u))
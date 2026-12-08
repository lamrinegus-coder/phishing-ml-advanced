import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd

from src.predict_url import predict_single_url
from src.url_features import extract_url_features_df


def explain_url_prediction(url: str, top_k: int = 5) -> dict:
    base = predict_single_url(url)
    url_series = pd.Series([url], dtype="string")
    feat_df = extract_url_features_df(url_series)

    reasons: list[dict] = []
    for col in feat_df.columns:
        val = feat_df[col].iloc[0]
        if isinstance(val, (int, float, np.number)) and not pd.isna(val):
            reasons.append({"feature": col, "value": float(val)})

    notable = [r for r in reasons if r["value"] != 0.0][:top_k]
    if not notable:
        notable = reasons[:top_k]

    summary_parts = [f"{item['feature']}={item['value']}" for item in notable]
    explanation_text = (
        f"Predicted as {base['prediction']} ({base['phishing_probability']*100:.2f}% phishing probability) "
        f"based on URL indicators: {', '.join(summary_parts)}."
    )

    return {
        **base,
        "top_indicators": notable,
        "explanation": explanation_text,
    }


if __name__ == "__main__":
    test_urls = [
        "https://www.cloudflare.com",
        "https://allegrolokalnie.52gao3828f.cc/",
    ]
    for u in test_urls:
        out = explain_url_prediction(u)
        print(out["explanation"])
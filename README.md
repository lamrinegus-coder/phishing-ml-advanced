# Explainable AI-Based Phishing URL Detection and Risk Assessment System

An end-to-end machine learning pipeline, REST API, and web interface for phishing URL detection, risk-level assessment, and human-readable URL indicator explanations.

## Project Overview & Advisor Alignment

- **Multi-Source URL & Threat Data:** Combines `PhiUSIIL_Phishing_URL_Dataset.csv`, `verified_online.csv`, and `top-1m.csv` with lexical, structural, entropy, and reputation features (`src/url_features.py`).
- **Leakage-Aware Evaluation:** Uses domain-grouped splitting (`src/eval_realistic.py`) so test domains do not overlap with training domains.
- **Explainable Output (`src/explain_url.py`):** Surfaces concrete URL indicators (such as URL length, domain length, TLD length, dot count, and slash count) alongside probability and risk tiers (`Low Risk`, `Medium Risk`, `High Risk`).
- **Application Layer (Layer 7) Deployment:** Operates at Layer 7 as a FastAPI REST service (`/health`, `/check-url`) and browser UI (`/`) that can sit behind a proxy, secure web gateway, or email gateway—complementing Layer 3/4 network and transport packet filtering.

## Project Structure

- `data/raw/` — Raw CSV datasets (`PhiUSIIL_Phishing_URL_Dataset.csv`, `top-1m.csv`, `verified_online.csv`)
- `models/` — Saved trained model bundle (`multi_source_phishing_model.joblib`)
- `static/index.html` — Browser UI for URL risk checking and indicator explanations
- `src/url_features.py` — Lexical, structural, entropy, and cross-dataset reputation feature extractor
- `src/audit_model.py` — Dataset audit, domain overlap check, Random Forest evaluation, and feature importance
- `src/check_corr.py` — Feature correlation analysis with phishing target
- `src/eval_realistic.py` — Domain-grouped evaluation without train/test domain overlap
- `src/train_multi.py` — Multi-source dataset builder, model comparison, and artifact exporter
- `src/predict_url.py` — Single URL inference helper
- `src/explain_url.py` — URL indicator explanation helper
- `src/batch_predict.py` — Batch URL risk-level evaluator
- `src/api.py` — FastAPI service exposing `/`, `/health`, and `/check-url`

## How to Run

1. Evaluate without domain leakage:

   ```bash
   python -m src.eval_realistic
   ```

   Test explainable predictions:
   python -m src.explain_url

   Run batch checks:
   python -m src.batch_predict

   Start the API and Web UI:
   uvicorn src.api:app --reload

# Explainable Phishing URL Detection Service

A domain-grouped machine learning phishing URL detection system with **SHAP (`TreeExplainer`)** explainability, a **FastAPI** inference service (single and batch URL inspection), and a browser UI.

## Key Engineering Highlights

- **Zero Train-Serving Skew:** Uses 26 consistent URL and domain structural, lexical, ratio, and Shannon-entropy features across both training and live inference.
- **Leakage-Free Evaluation:** Evaluated on **284,223** URLs across `PhiUSIIL`, `top-1m`, and `verified_online` using 5-fold `StratifiedGroupKFold` grouped by normalized domain (`domain_group`).
- **Model Benchmarking:** Compares `LogisticRegression`, `RandomForest`, and `HistGradientBoosting`, selecting the top performer (`HistGradientBoosting` — CV F1: `0.9924`, CV ROC-AUC: `0.9981`).
- **Mathematical Explainability:** Computes per-feature SHAP contributions (`shap.TreeExplainer`) to show which URL attributes increase or decrease phishing risk.
- **API & Triage Support:** Provides `/health`, `/check-url`, `/check-urls` (batch up to 100 URLs), and `/` Web UI with risk tiers (`Low Risk`, `Medium Risk`, `High Risk`).

## Quick Start

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install shap
python -m src.train_multi
python -m pytest
uvicorn src.api:app --reload
```

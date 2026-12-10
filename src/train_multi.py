from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.url_features import extract_domain_group, extract_url_features_df

FEATURE_SCHEMA_VERSION = "2.1.0"


def build_combined_dataset(
    phi_path: str = "data/raw/PhiUSIIL_Phishing_URL_Dataset.csv",
    top1m_path: str = "data/raw/top-1m.csv",
    verified_path: str = "data/raw/verified_online.csv",
    top1m_sample_n: int = 25000,
    verified_sample_n: int = 25000,
    random_state: int = 42,
) -> pd.DataFrame:
    phi_df = pd.read_csv(phi_path, usecols=["URL", "label"])
    phi_records = pd.DataFrame({
        "url": phi_df["URL"].astype(str).str.strip(),
        "is_phishing": (phi_df["label"] == 0).astype(int),
        "data_source": "phiusiil",
    })

    top1m_df = pd.read_csv(top1m_path, header=None, names=["rank", "domain"])
    top1m_sample = top1m_df.sample(n=min(top1m_sample_n, len(top1m_df)), random_state=random_state)
    top1m_records = pd.DataFrame({
        "url": "http://" + top1m_sample["domain"].astype(str).str.strip(),
        "is_phishing": 0,
        "data_source": "top_1m",
    })

    verified_df = pd.read_csv(verified_path, usecols=["url"])
    ver_sample = verified_df.sample(n=min(verified_sample_n, len(verified_df)), random_state=random_state)
    ver_records = pd.DataFrame({
        "url": ver_sample["url"].astype(str).str.strip(),
        "is_phishing": 1,
        "data_source": "verified_online",
    })

    combined_urls = pd.concat([phi_records, top1m_records, ver_records], ignore_index=True)
    combined_urls = (
        combined_urls[combined_urls["url"].str.len() > 0]
        .drop_duplicates(subset=["url"])
        .reset_index(drop=True)
    )

    features_df = extract_url_features_df(combined_urls["url"])
    domain_groups = combined_urls["url"].map(extract_domain_group)

    return pd.concat(
        [
            features_df,
            pd.DataFrame({
                "domain_group": domain_groups,
                "data_source": combined_urls["data_source"],
                "is_phishing": combined_urls["is_phishing"],
            }),
        ],
        axis=1,
    )


def _make_candidates() -> dict[str, Pipeline]:
    return {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=250,
                max_depth=18,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=0.06,
                max_iter=300,
                max_leaf_nodes=31,
                min_samples_leaf=25,
                l2_regularization=1.0,
                random_state=42,
            )),
        ]),
    }


def _tune_cost_sensitive_thresholds(y_true: np.ndarray, y_probs: np.ndarray) -> dict[str, float]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    # thresholds has length N-1 corresponding to precisions[:-1], recalls[:-1]
    p = precisions[:-1]
    r = recalls[:-1]
    f1s = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)

    best_f1_idx = int(np.argmax(f1s))
    medium_threshold = float(np.clip(thresholds[best_f1_idx], 0.25, 0.65))

    # High-risk threshold enforces >= 99.5% precision to minimize false positives
    high_prec_mask = p >= 0.995
    if np.any(high_prec_mask):
        high_threshold = float(np.min(thresholds[high_prec_mask]))
    else:
        high_threshold = max(medium_threshold + 0.15, 0.75)

    high_threshold = float(np.clip(max(high_threshold, medium_threshold + 0.05), 0.50, 0.95))
    return {
        "medium_risk": round(medium_threshold, 4),
        "high_risk": round(high_threshold, 4),
    }


def train_models(model_out: str = "models/multi_source_phishing_model.joblib") -> None:
    df = build_combined_dataset()
    print("Clean leakage-free dataset shape:", df.shape)

    ignore_cols = {"is_phishing", "data_source", "domain_group"}
    feature_cols = [c for c in df.columns if c not in ignore_cols]

    X = df[feature_cols]
    y = df["is_phishing"].to_numpy()
    groups = df["domain_group"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5)
    candidates = _make_candidates()

    best_name = ""
    best_cv_f1 = -1.0
    cv_summary: dict[str, dict[str, float]] = {}

    print("\n--- 5-Fold StratifiedGroupKFold (Zero Domain Overlap per Fold) ---")
    for name, pipe in candidates.items():
        fold_f1, fold_acc, fold_auc = [], [], []
        for train_idx, val_idx in sgkf.split(X, y, groups):
            pipe.fit(X.iloc[train_idx], y[train_idx])
            preds = pipe.predict(X.iloc[val_idx])
            probs = pipe.predict_proba(X.iloc[val_idx])[:, 1]
            fold_f1.append(f1_score(y[val_idx], preds))
            fold_acc.append(accuracy_score(y[val_idx], preds))
            fold_auc.append(roc_auc_score(y[val_idx], probs))

        mean_f1 = float(np.mean(fold_f1))
        mean_acc = float(np.mean(fold_acc))
        mean_auc = float(np.mean(fold_auc))
        cv_summary[name] = {
            "cv_accuracy": round(mean_acc, 4),
            "cv_f1": round(mean_f1, 4),
            "cv_roc_auc": round(mean_auc, 4),
        }
        print(f"{name:22s} | CV Acc: {mean_acc:.4f} | CV F1: {mean_f1:.4f} | CV ROC-AUC: {mean_auc:.4f}")

        if mean_f1 > best_cv_f1:
            best_cv_f1 = mean_f1
            best_name = name

    # Compute Calibrated OOF probabilities for threshold tuning & Brier calibration check
    oof_raw_probs = np.zeros(len(y), dtype=float)
    oof_cal_probs = np.zeros(len(y), dtype=float)
    for train_idx, val_idx in sgkf.split(X, y, groups):
        base_pipe = _make_candidates()[best_name]
        base_pipe.fit(X.iloc[train_idx], y[train_idx])
        oof_raw_probs[val_idx] = base_pipe.predict_proba(X.iloc[val_idx])[:, 1]

        cal_pipe = CalibratedClassifierCV(_make_candidates()[best_name], method="sigmoid", cv=3)
        cal_pipe.fit(X.iloc[train_idx], y[train_idx])
        oof_cal_probs[val_idx] = cal_pipe.predict_proba(X.iloc[val_idx])[:, 1]

    raw_brier = brier_score_loss(y, oof_raw_probs)
    cal_brier = brier_score_loss(y, oof_cal_probs)
    tuned_thresholds = _tune_cost_sensitive_thresholds(y, oof_cal_probs)
    oof_preds = (oof_cal_probs >= tuned_thresholds["medium_risk"]).astype(int)

    # Fit final uncalibrated tree pipeline (for exact SHAP TreeExplainer) + calibrated wrapper (for probabilities)
    final_tree_model = _make_candidates()[best_name]
    final_tree_model.fit(X, y)

    final_calibrated_model = CalibratedClassifierCV(_make_candidates()[best_name], method="sigmoid", cv=3)
    final_calibrated_model.fit(X, y)

    print(f"\nBest Model Selected: {best_name}")
    print(f"Raw Brier Score        : {raw_brier:.5f}")
    print(f"Calibrated Brier Score : {cal_brier:.5f}")
    print(f"Tuned Risk Thresholds  : {tuned_thresholds}")
    print(f"OOF Precision          : {precision_score(y, oof_preds):.4f}")
    print(f"OOF Recall             : {recall_score(y, oof_preds):.4f}")
    print(f"OOF F1-Score           : {f1_score(y, oof_preds):.4f}")
    print(f"OOF ROC-AUC            : {roc_auc_score(y, oof_cal_probs):.4f}")
    print("OOF Confusion Matrix:\n", confusion_matrix(y, oof_preds))
    print("\nOOF Classification Report:\n", classification_report(y, oof_preds, target_names=["Legitimate", "Phishing"]))

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "dataset_rows": int(len(df)),
        "feature_count": int(len(feature_cols)),
        "cv_benchmark": cv_summary,
        "calibrated_brier_score": round(float(cal_brier), 5),
        "tuned_thresholds": tuned_thresholds,
    }

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_tree_model,
            "calibrated_model": final_calibrated_model,
            "model_name": best_name,
            "feature_names": feature_cols,
            "cv_f1": best_cv_f1,
            "metadata": metadata,
        },
        model_out,
    )
    print(f"\nSaved calibrated production model bundle to: {model_out}")


if __name__ == "__main__":
    train_models()
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.url_features import extract_domain_group, extract_url_features_df


def build_combined_dataset(
    phi_path: str = "data/raw/PhiUSIIL_Phishing_URL_Dataset.csv",
    top1m_path: str = "data/raw/top-1m.csv",
    verified_path: str = "data/raw/verified_online.csv",
    top1m_sample_n: int = 25000,
    verified_sample_n: int = 25000,
    random_state: int = 42,
) -> pd.DataFrame:
    # 1. PhiUSIIL (in PhiUSIIL: label=1 -> Legitimate [0], label=0 -> Phishing [1])
    phi_df = pd.read_csv(phi_path, usecols=["URL", "label"])
    phi_records = pd.DataFrame({
        "url": phi_df["URL"].astype(str).str.strip(),
        "is_phishing": (phi_df["label"] == 0).astype(int),
        "data_source": "phiusiil",
    })

    # 2. Top-1M Legitimate domains (is_phishing=0)
    top1m_df = pd.read_csv(top1m_path, header=None, names=["rank", "domain"])
    top1m_sample = top1m_df.sample(n=min(top1m_sample_n, len(top1m_df)), random_state=random_state)
    top1m_records = pd.DataFrame({
        "url": "http://" + top1m_sample["domain"].astype(str).str.strip(),
        "is_phishing": 0,
        "data_source": "top_1m",
    })

    # 3. Verified Phishing URLs (is_phishing=1)
    verified_df = pd.read_csv(verified_path, usecols=["url"])
    ver_sample = verified_df.sample(n=min(verified_sample_n, len(verified_df)), random_state=random_state)
    ver_records = pd.DataFrame({
        "url": ver_sample["url"].astype(str).str.strip(),
        "is_phishing": 1,
        "data_source": "verified_online",
    })

    combined_urls = pd.concat([phi_records, top1m_records, ver_records], ignore_index=True)
    combined_urls = combined_urls[combined_urls["url"].str.len() > 0].drop_duplicates(subset=["url"]).reset_index(drop=True)

    features_df = extract_url_features_df(combined_urls["url"])
    domain_groups = combined_urls["url"].map(extract_domain_group)

    dataset = pd.concat(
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
    return dataset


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


def train_models(model_out: str = "models/multi_source_phishing_model.joblib") -> None:
    df = build_combined_dataset()
    print("Clean leakage-free dataset shape:", df.shape)
    print("Source breakdown:\n", df["data_source"].value_counts())
    print("Target (1=Phishing, 0=Legitimate) breakdown:\n", df["is_phishing"].value_counts())

    ignore_cols = {"is_phishing", "data_source", "domain_group"}
    feature_cols = [c for c in df.columns if c not in ignore_cols]

    X = df[feature_cols]
    y = df["is_phishing"].to_numpy()
    groups = df["domain_group"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5)
    candidates = _make_candidates()

    best_name = ""
    best_cv_f1 = -1.0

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
        print(f"{name:22s} | CV Acc: {mean_acc:.4f} | CV F1: {mean_f1:.4f} | CV ROC-AUC: {mean_auc:.4f}")

        if mean_f1 > best_cv_f1:
            best_cv_f1 = mean_f1
            best_name = name

    # Fit winning pipeline on full dataset and report out-of-fold metrics from its final split
    best_model = _make_candidates()[best_name]
    oof_preds = np.zeros_like(y)
    oof_probs = np.zeros(len(y), dtype=float)
    for train_idx, val_idx in sgkf.split(X, y, groups):
        best_model.fit(X.iloc[train_idx], y[train_idx])
        oof_preds[val_idx] = best_model.predict(X.iloc[val_idx])
        oof_probs[val_idx] = best_model.predict_proba(X.iloc[val_idx])[:, 1]

    best_model.fit(X, y)

    print(f"\nBest Model Selected (by Domain-Grouped CV F1): {best_name}")
    print(f"OOF Precision : {precision_score(y, oof_preds):.4f}")
    print(f"OOF Recall    : {recall_score(y, oof_preds):.4f}")
    print(f"OOF F1-Score  : {f1_score(y, oof_preds):.4f}")
    print(f"OOF ROC-AUC   : {roc_auc_score(y, oof_probs):.4f}")
    print("OOF Confusion Matrix:\n", confusion_matrix(y, oof_preds))
    print("\nOOF Classification Report:\n", classification_report(y, oof_preds, target_names=["Legitimate", "Phishing"]))

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_names": feature_cols,
            "cv_f1": best_cv_f1,
        },
        model_out,
    )
    print(f"\nSaved clean production model bundle to: {model_out}")


if __name__ == "__main__":
    train_models()
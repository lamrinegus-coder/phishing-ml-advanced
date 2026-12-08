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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.url_features import extract_url_features_df


def build_combined_dataset(
    phi_path: str = "data/raw/PhiUSIIL_Phishing_URL_Dataset.csv",
    top1m_path: str = "data/raw/top-1m.csv",
    verified_path: str = "data/raw/verified_online.csv",
    top1m_sample_n: int = 25000,
    verified_sample_n: int = 25000,
) -> pd.DataFrame:
    # 1. Load Top-1M legitimate domains & Verified Phishing URLs for cross-dataset signals
    top1m_df = pd.read_csv(top1m_path, header=None, names=["rank", "domain"])
    top_1m_domains = set(top1m_df["domain"].dropna().astype(str).str.lower().str.strip())

    verified_df = pd.read_csv(verified_path)
    known_phish_urls = set(verified_df["url"].dropna().astype(str).str.lower().str.strip())

    # 2. Load main PhiUSIIL dataset (in PhiUSIIL: label=1 -> Legitimate, label=0 -> Phishing)
    phi_df = pd.read_csv(phi_path)
    phi_df["is_phishing"] = (phi_df["label"] == 0).astype(int)
    phi_df["data_source"] = "phiusiil"

    # Drop raw text/id columns that shouldn't enter raw numeric matrix directly
    drop_cols = {"FILENAME", "Domain", "TLD", "Title", "label"}
    phi_clean = phi_df.drop(columns=[c for c in drop_cols if c in phi_df.columns]).copy()

    # Extract rich URL/domain features across PhiUSIIL rows
    phi_ext = extract_url_features_df(
        phi_clean["URL"], top_1m_domains=top_1m_domains, known_phish_urls=known_phish_urls
    )
    phi_full = pd.concat([phi_clean.drop(columns=["URL"]), phi_ext], axis=1)

    # 3. Build supplemental rows from top-1m.csv (Legitimate -> is_phishing=0)
    top1m_sample = top1m_df.sample(n=min(top1m_sample_n, len(top1m_df)), random_state=42)
    top1m_urls = "http://" + top1m_sample["domain"].astype(str).str.strip()
    top1m_ext = extract_url_features_df(
        top1m_urls, top_1m_domains=top_1m_domains, known_phish_urls=known_phish_urls
    )
    top1m_ext["is_phishing"] = 0
    top1m_ext["data_source"] = "top_1m"

    # 4. Build supplemental rows from verified_online.csv (Phishing -> is_phishing=1)
    ver_sample = verified_df.sample(n=min(verified_sample_n, len(verified_df)), random_state=42)
    ver_urls = ver_sample["url"].astype(str).str.strip()
    ver_ext = extract_url_features_df(
        ver_urls, top_1m_domains=top_1m_domains, known_phish_urls=known_phish_urls
    )
    ver_ext["is_phishing"] = 1
    ver_ext["data_source"] = "verified_online"

    # 5. Combine all sources (missing HTML/DOM columns in URL-only rows become NaN and get imputed)
    combined = pd.concat([phi_full, top1m_ext, ver_ext], ignore_index=True)
    combined = combined.drop_duplicates().reset_index(drop=True)
    return combined, top_1m_domains, known_phish_urls


def train_models(model_out: str = "models/multi_source_phishing_model.joblib") -> None:
    df, top_1m_domains, known_phish_urls = build_combined_dataset()
    print("Combined dataset shape:", df.shape)
    print("Source breakdown:\n", df["data_source"].value_counts())
    print("Target (1=Phishing, 0=Legitimate) breakdown:\n", df["is_phishing"].value_counts())

    feature_cols = [c for c in df.columns if c not in {"is_phishing", "data_source"}]
    X = df[feature_cols]
    y = df["is_phishing"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=150, max_depth=14, n_jobs=-1, random_state=42)),
        ]),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=200, max_leaf_nodes=31, random_state=42
        ),
    }

    best_name = ""
    best_model = None
    best_f1 = -1.0

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        score = f1_score(y_test, preds)
        acc = accuracy_score(y_test, preds)
        print(f"{name:22s} | Test Accuracy: {acc:.4f} | Test F1: {score:.4f}")
        if score > best_f1:
            best_f1 = score
            best_name = name
            best_model = pipe

    assert best_model is not None
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    print(f"\nBest Model Selected: {best_name}")
    print(f"Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score  : {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC   : {roc_auc_score(y_test, y_proba):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"]))

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_names": feature_cols,
            "top_1m_domains": top_1m_domains,
            "known_phish_urls": known_phish_urls,
        },
        model_out,
    )
    print(f"\nSaved model bundle to: {model_out}")


if __name__ == "__main__":
    train_models()
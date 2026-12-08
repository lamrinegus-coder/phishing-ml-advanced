from pathlib import Path
from urllib.parse import urlparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


def resolve_data_file(filename: str) -> Path:
    candidates = [
        Path("data/raw") / filename,
        Path("data") / filename,
        Path(filename),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"'{filename}' አልተገኘም። እባክህ ፋይሉን በ 'data/raw/{filename}' ውስጥ አስቀምጥ።"
    )


def main() -> None:
    phi = pd.read_csv(resolve_data_file("PhiUSIIL_Phishing_URL_Dataset.csv"))
    top1m = pd.read_csv(resolve_data_file("top-1m.csv"), header=None, names=["rank", "domain"])
    vo = pd.read_csv(resolve_data_file("verified_online.csv"))

    print("PhiUSIIL shape:", phi.shape)
    print("PhiUSIIL label distribution:\n", phi["label"].value_counts())

    phi_domains = set(
        phi["Domain"].dropna().astype(str).str.lower().str.strip().str.removeprefix("www.")
    )
    top1m_domains = set(
        top1m["domain"].dropna().astype(str).str.lower().str.strip().str.removeprefix("www.")
    )
    vo_urls = set(vo["url"].dropna().astype(str).str.lower().str.strip())

    vo_hosts = set()
    for u in vo_urls:
        h = (urlparse(u).hostname or "").removeprefix("www.")
        if h:
            vo_hosts.add(h)

    print("PhiUSIIL unique domains:", len(phi_domains))
    print("Overlap PhiUSIIL domains in top-1m:", len(phi_domains & top1m_domains))
    print("Overlap PhiUSIIL domains in verified_online:", len(phi_domains & vo_hosts))

    y = (phi["label"] == 0).astype(int)
    drop_cols = [c for c in ["FILENAME", "URL", "Domain", "TLD", "Title", "label"] if c in phi.columns]
    X_num = phi.drop(columns=drop_cols).select_dtypes(include=[np.number]).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X_num, y, test_size=0.2, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(n_estimators=150, max_depth=14, n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)
    probs = rf.predict_proba(X_test)[:, 1]

    print("\n--- PhiUSIIL-only Realistic Evaluation ---")
    print("Accuracy :", round(accuracy_score(y_test, preds), 4))
    print("Precision:", round(precision_score(y_test, preds), 4))
    print("Recall   :", round(recall_score(y_test, preds), 4))
    print("F1-Score :", round(f1_score(y_test, preds), 4))
    print("ROC-AUC  :", round(roc_auc_score(y_test, probs), 4))

    importances = pd.Series(rf.feature_importances_, index=X_num.columns).sort_values(ascending=False)
    print("\nTop 12 Most Important Features:")
    print(importances.head(12).round(4))


if __name__ == "__main__":
    main()
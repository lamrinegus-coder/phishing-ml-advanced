from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


def resolve_phi_file() -> Path:
    for path in [
        Path("data/raw/PhiUSIIL_Phishing_URL_Dataset.csv"),
        Path("data/PhiUSIIL_Phishing_URL_Dataset.csv"),
        Path("PhiUSIIL_Phishing_URL_Dataset.csv"),
    ]:
        if path.exists():
            return path
    raise FileNotFoundError("PhiUSIIL_Phishing_URL_Dataset.csv አልተገኘም።")


def main() -> None:
    phi = pd.read_csv(resolve_phi_file())
    y = (phi["label"] == 0).astype(int)

    groups = (
        phi["Domain"]
        .fillna("unknown_domain")
        .astype(str)
        .str.lower()
        .str.strip()
        .str.removeprefix("www.")
    )

    drop_cols = [c for c in ["FILENAME", "URL", "Domain", "TLD", "Title", "label"] if c in phi.columns]
    X_num = phi.drop(columns=drop_cols).select_dtypes(include=[np.number]).copy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X_num, y, groups=groups))

    X_train, X_test = X_num.iloc[train_idx], X_num.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    train_domains = set(groups.iloc[train_idx])
    test_domains = set(groups.iloc[test_idx])
    overlap = len(train_domains & test_domains)

    rf = RandomForestClassifier(n_estimators=150, max_depth=14, n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)

    preds = rf.predict(X_test)
    probs = rf.predict_proba(X_test)[:, 1]

    print("Train rows:", len(X_train), "| Test rows:", len(X_test))
    print("Domain overlap between train and test:", overlap)
    print("\n--- Domain-Grouped (No Domain Leakage) Evaluation ---")
    print("Accuracy :", round(accuracy_score(y_test, preds), 4))
    print("Precision:", round(precision_score(y_test, preds), 4))
    print("Recall   :", round(recall_score(y_test, preds), 4))
    print("F1-Score :", round(f1_score(y_test, preds), 4))
    print("ROC-AUC  :", round(roc_auc_score(y_test, probs), 4))


if __name__ == "__main__":
    main()
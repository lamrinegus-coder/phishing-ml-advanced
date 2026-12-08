from pathlib import Path
import numpy as np
import pandas as pd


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
    drop_cols = [c for c in ["FILENAME", "URL", "Domain", "TLD", "Title", "label"] if c in phi.columns]
    X_num = phi.drop(columns=drop_cols).select_dtypes(include=[np.number]).copy()

    corrs = X_num.corrwith(y).abs().sort_values(ascending=False)
    print("Top 10 correlations with is_phishing:")
    print(corrs.head(10).round(4))


if __name__ == "__main__":
    main()
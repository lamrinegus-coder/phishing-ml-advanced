import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.predict_url import predict_single_url


def classify_risk(prob: float) -> str:
    if prob >= 0.70:
        return "High Risk"
    if prob >= 0.40:
        return "Medium Risk"
    return "Low Risk"


def main() -> None:
    urls_to_check = [
        "https://www.google.com",
        "https://www.wikipedia.org",
        "http://192.168.1.45/login/verify-account-update",
        "http://secure-bank-update-login.xyz/account/verify",
    ]

    print(f"{'URL':52s} | {'Prediction':10s} | {'Prob':6s} | {'Risk Level'}")
    print("-" * 90)
    for url in urls_to_check:
        res = predict_single_url(url)
        prob = res["phishing_probability"]
        risk = classify_risk(prob)
        print(f"{url[:52]:52s} | {res['prediction']:10s} | {prob:6.4f} | {risk}")


if __name__ == "__main__":
    main()
from src.explain_url import explain_url_prediction

ADVERSARIAL_CASES = [
    ("typosquat_login", "http://paypa1-secure-verify.xyz/account/login", "Phishing"),
    ("punycode_idn", "http://xn--pple-43d.com/signin", "Phishing"),
    ("raw_ip_phish", "http://185.220.101.42/verify/wallet", "Phishing"),
    ("subdomain_spoof", "http://login.microsoft.com.session-update.top/auth", "Phishing"),
    ("shortener_suspicious", "https://bit.ly/3xY9zA1-verify-account", "Phishing"),
    ("legit_root", "https://www.wikipedia.org", "Legitimate"),
    ("legit_docs", "https://docs.python.org/3/library/urllib.parse.html", "Legitimate"),
]


def run_adversarial_eval() -> None:
    passed = 0
    print(f"{'Case':22s} | {'Expected':10s} | {'Predicted':10s} | {'Prob':6s} | {'Risk':11s} | {'Match'}")
    print("-" * 85)
    for name, url, expected in ADVERSARIAL_CASES:
        res = explain_url_prediction(url)
        pred = res["prediction"]
        prob = res["phishing_probability"]
        risk = res["risk_level"]
        ok = pred == expected
        if ok:
            passed += 1
        print(f"{name:22s} | {expected:10s} | {pred:10s} | {prob:6.4f} | {risk:11s} | {'PASS' if ok else 'FAIL'}")

    print(f"\nAdversarial Stress-Test Summary: {passed}/{len(ADVERSARIAL_CASES)} cases matched expected label.")


if __name__ == "__main__":
    run_adversarial_eval()
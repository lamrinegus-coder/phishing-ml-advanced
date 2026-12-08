from src.api import UrlCheckRequest, check_url, health
from src.explain_url import explain_url_prediction


def test_health_endpoint():
    data = health()
    assert data["status"] == "ok"


def test_explain_url_returns_fields():
    result = explain_url_prediction("https://www.cloudflare.com")
    assert result["url"] == "https://www.cloudflare.com"
    assert result["prediction"] in {"Legitimate", "Phishing"}
    assert "explanation" in result
    assert len(result["top_indicators"]) > 0


def test_check_url_endpoint():
    data = check_url(UrlCheckRequest(url="https://www.cloudflare.com"))
    assert "risk_level" in data
    assert "explanation" in data
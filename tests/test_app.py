import pytest
from fastapi import HTTPException

from src.api import BatchUrlCheckRequest, UrlCheckRequest, check_url, check_urls_batch, health
from src.explain_url import explain_url_prediction


def test_health_endpoint():
    data = health()
    assert data["status"] == "ok"
    assert "thresholds" in data


def test_explain_url_returns_shap_indicators():
    result = explain_url_prediction("https://www.cloudflare.com")
    assert result["normalized_url"] == "https://www.cloudflare.com"
    assert result["prediction"] in {"Legitimate", "Phishing"}
    assert 0.0 <= result["phishing_probability"] <= 1.0
    assert "explanation" in result
    assert len(result["top_indicators"]) > 0
    assert "shap_value" in result["top_indicators"][0]


def test_check_url_endpoint_and_validation():
    data = check_url(UrlCheckRequest(url="https://www.cloudflare.com"))
    assert "risk_level" in data
    assert "top_indicators" in data

    with pytest.raises(HTTPException) as exc_info:
        check_url(UrlCheckRequest(url="not-a-valid-url"))
    assert exc_info.value.status_code == 400


def test_check_urls_batch_endpoint():
    batch = check_urls_batch(
        BatchUrlCheckRequest(urls=["https://www.cloudflare.com", "invalid_host"])
    )
    assert batch["count"] == 2
    assert batch["results"][0]["ok"] is True
    assert batch["results"][1]["ok"] is False
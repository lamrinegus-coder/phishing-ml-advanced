import ipaddress
import math
import re
from urllib.parse import urlparse
import pandas as pd


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    probs = [text.count(ch) / len(text) for ch in set(text)]
    return round(-sum(p * math.log2(p) for p in probs if p > 0), 4)


def _is_ip_host(host: str) -> int:
    clean_host = host.split(":")[0].strip("[]")
    try:
        ipaddress.ip_address(clean_host)
        return 1
    except ValueError:
        return 0


def extract_url_feature_dict(
    url: str,
    top_1m_domains: set[str] | None = None,
    known_phish_urls: set[str] | None = None,
) -> dict[str, float | int]:
    top_1m_domains = top_1m_domains or set()
    known_phish_urls = known_phish_urls or set()

    raw_url = str(url or "").strip()
    normalized_url = raw_url if "://" in raw_url else f"http://{raw_url}"
    parsed = urlparse(normalized_url)

    host = (parsed.hostname or "").lower().removeprefix("www.")
    path_and_query = f"{parsed.path}?{parsed.query}" if parsed.query else parsed.path
    tld = host.rsplit(".", 1)[-1] if "." in host else ""

    return {
        "ext_url_length": len(raw_url),
        "ext_domain_length": len(host),
        "ext_path_length": len(parsed.path),
        "ext_tld_length": len(tld),
        "ext_dot_count": host.count("."),
        "ext_hyphen_count": raw_url.count("-"),
        "ext_underscore_count": raw_url.count("_"),
        "ext_slash_count": raw_url.count("/"),
        "ext_question_count": raw_url.count("?"),
        "ext_equal_count": raw_url.count("="),
        "ext_ampersand_count": raw_url.count("&"),
        "ext_at_count": raw_url.count("@"),
        "ext_digit_count": sum(ch.isdigit() for ch in raw_url),
        "ext_is_https": 1 if parsed.scheme.lower() == "https" else 0,
        "ext_is_ip": _is_ip_host(host),
        "ext_has_port": 1 if parsed.port is not None else 0,
        "ext_has_suspicious_words": int(
            bool(re.search(r"(login|verify|update|account|secure|bank|wallet|signin|confirm)", raw_url.lower()))
        ),
        "ext_host_entropy": _shannon_entropy(host),
        "ext_path_entropy": _shannon_entropy(path_and_query),
        "ext_in_top_1m": 1 if host in top_1m_domains else 0,
        "ext_known_phish_exact": 1 if raw_url.lower() in known_phish_urls else 0,
    }


def extract_url_features_df(
    urls: pd.Series,
    top_1m_domains: set[str] | None = None,
    known_phish_urls: set[str] | None = None,
) -> pd.DataFrame:
    records = [
        extract_url_feature_dict(u, top_1m_domains=top_1m_domains, known_phish_urls=known_phish_urls)
        for u in urls
    ]
    return pd.DataFrame(records, index=urls.index)
import ipaddress
import math
import re
from urllib.parse import parse_qs, urlparse

import pandas as pd

SUSPICIOUS_WORDS_RE = re.compile(
    r"(login|verify|update|account|secure|bank|wallet|signin|confirm|password|webscr|ebayisapi|cmd)",
    re.IGNORECASE,
)


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    length = len(text)
    probs = [text.count(ch) / length for ch in set(text)]
    return round(-sum(p * math.log2(p) for p in probs if p > 0), 4)


def _is_ip_host(host: str) -> int:
    clean_host = host.split(":")[0].strip("[]")
    try:
        ipaddress.ip_address(clean_host)
        return 1
    except ValueError:
        return 0


def extract_domain_group(url: str) -> str:
    """Extract normalized host to group URLs by domain and prevent train/test leakage."""
    raw_url = str(url or "").strip()
    normalized_url = raw_url if "://" in raw_url else f"http://{raw_url}"
    parsed = urlparse(normalized_url)
    host = (parsed.hostname or "").lower().removeprefix("www.").strip(".")
    if not host:
        return "unknown_domain"
    if _is_ip_host(host):
        return host
    parts = host.split(".")
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return host


def extract_url_feature_dict(url: str) -> dict[str, float | int]:
    raw_url = str(url or "").strip()
    normalized_url = raw_url if "://" in raw_url else f"http://{raw_url}"
    parsed = urlparse(normalized_url)

    host = (parsed.hostname or "").lower().removeprefix("www.").strip(".")
    path = parsed.path or ""
    query = parsed.query or ""
    path_and_query = f"{path}?{query}" if query else path
    tld = host.rsplit(".", 1)[-1] if "." in host else ""

    url_len = max(len(raw_url), 1)
    host_len = len(host)
    dot_count = host.count(".")
    subdomain_count = max(dot_count - 1, 0) if dot_count > 0 and not _is_ip_host(host) else 0
    digit_count = sum(ch.isdigit() for ch in raw_url)
    non_alnum_count = sum(not ch.isalnum() for ch in raw_url)
    query_params_count = len(parse_qs(query, keep_blank_values=True))

    return {
        "url_length": len(raw_url),
        "domain_length": host_len,
        "path_length": len(path),
        "query_length": len(query),
        "tld_length": len(tld),
        "subdomain_count": subdomain_count,
        "dot_count": dot_count,
        "hyphen_count": raw_url.count("-"),
        "underscore_count": raw_url.count("_"),
        "slash_count": raw_url.count("/"),
        "question_count": raw_url.count("?"),
        "equal_count": raw_url.count("="),
        "ampersand_count": raw_url.count("&"),
        "at_count": raw_url.count("@"),
        "percent_count": raw_url.count("%"),
        "digit_count": digit_count,
        "digit_ratio": round(digit_count / url_len, 4),
        "non_alnum_ratio": round(non_alnum_count / url_len, 4),
        "query_params_count": query_params_count,
        "is_https": 1 if parsed.scheme.lower() == "https" else 0,
        "is_ip": _is_ip_host(host),
        "has_port": 1 if parsed.port is not None else 0,
        "has_punycode": 1 if "xn--" in host else 0,
        "has_suspicious_words": int(bool(SUSPICIOUS_WORDS_RE.search(raw_url))),
        "host_entropy": _shannon_entropy(host),
        "path_entropy": _shannon_entropy(path_and_query),
    }


def extract_url_features_df(urls: pd.Series) -> pd.DataFrame:
    records = [extract_url_feature_dict(u) for u in urls]
    return pd.DataFrame(records, index=urls.index)
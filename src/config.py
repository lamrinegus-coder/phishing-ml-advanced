import logging
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
STATIC_DIR = ROOT_DIR / "static"

DEFAULT_MODEL_PATH = MODELS_DIR / "multi_source_phishing_model.joblib"
STATIC_INDEX_PATH = STATIC_DIR / "index.html"

HIGH_RISK_THRESHOLD = 0.75
MEDIUM_RISK_THRESHOLD = 0.40


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger("phishing_detector")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
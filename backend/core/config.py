"""Configuration and artifact path settings for the inference backend."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(PROJECT_ROOT / "artifacts" / "models" / "model.onnx"))
)
PREPROCESSOR_PATH = Path(
    os.getenv(
        "PREPROCESSOR_PATH",
        str(PROJECT_ROOT / "artifacts" / "models" / "preprocessor.pkl"),
    )
)

APP_TITLE = "Movie Revenue Regression API"
FEATURE_COLUMNS = [
    "budget",
    "runtime",
    "release_year",
    "release_month",
    "original_language",
    "primary_genre",
    "primary_country",
]

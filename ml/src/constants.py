"""Shared paths and feature constants for the ML regression pipeline."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = Path(
    os.getenv("DATASET_PATH", str(PROJECT_ROOT / "ml" / "data" / "movies_metadata.csv"))
)
ARTIFACTS_DIR = Path(
    os.getenv("ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts" / "models"))
)
BACKUP_DIR = Path(
    os.getenv("BACKUP_DIR", str(PROJECT_ROOT / "artifacts" / "backup"))
)
PREPROCESSOR_PATH = BACKUP_DIR / "preprocessor.pkl"
MODEL_PATH = BACKUP_DIR / "model.pth"
ONNX_PATH = ARTIFACTS_DIR / "model.onnx"
MLFLOW_DIR = Path(
    os.getenv("MLFLOW_DIR", str(PROJECT_ROOT / "experiments" / "mlflow"))
)

NUMERICAL_FEATURES = ["budget", "runtime", "release_year", "release_month"]
CATEGORICAL_FEATURES = ["original_language", "primary_genre", "primary_country"]
SELECTED_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

CSV_COLUMNS = [
    "revenue",
    "budget",
    "runtime",
    "release_date",
    "original_language",
    "genres",
    "production_countries",
]

"""ONNX Runtime model and Scikit-learn preprocessor service."""

from datetime import datetime, timezone

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from config.env_config import settings
from config.log_config import get_logger
from constants.model_constants import FEATURE_COLUMNS
from exceptions.domain import ArtifactLoadError, ModelNotLoadedError, PredictionError
from models.predictions import Prediction

logger = get_logger(__name__)

_preprocessor = None
_session = None


def load_artifacts() -> None:
    """Load the fitted preprocessor and ONNX model into memory."""
    global _preprocessor, _session

    if not settings.PREPROCESSOR_PATH.exists():
        raise ArtifactLoadError(f"Preprocessor not found at {settings.PREPROCESSOR_PATH}")
    if not settings.MODEL_PATH.exists():
        raise ArtifactLoadError(f"ONNX model not found at {settings.MODEL_PATH}")

    try:
        _preprocessor = joblib.load(settings.PREPROCESSOR_PATH)
        _session = ort.InferenceSession(str(settings.MODEL_PATH))
        logger.info("Loaded model artifacts from %s", settings.MODEL_PATH.parent)
    except Exception as exc:
        raise ArtifactLoadError(f"Failed to load model artifacts: {exc}") from exc


def is_loaded() -> bool:
    """Return True if both preprocessor and ONNX session are initialized."""
    return _preprocessor is not None and _session is not None


def predict_revenue(features: dict, db: Session | None = None) -> float:
    """Preprocess input features, run ONNX inference, and optionally log to Postgres."""
    if not is_loaded():
        raise ModelNotLoadedError("Model artifacts are not loaded.")

    started_at = datetime.now(timezone.utc)
    try:
        input_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        processed = _preprocessor.transform(input_df).astype(np.float32)
        pred_log = _session.run(["output"], {"input": processed})[0]
        predicted_revenue = max(0.0, float(np.expm1(pred_log[0, 0])))
    except Exception as exc:
        raise PredictionError(f"Prediction failed: {exc}") from exc
    completed_at = datetime.now(timezone.utc)

    if db is not None:
        _save_prediction(db, features, predicted_revenue, started_at, completed_at)

    return predicted_revenue


def get_predictions(db: Session, limit: int = 50) -> list[Prediction]:
    """Fetch recent prediction records ordered from newest to oldest."""
    try:
        return (
            db.query(Prediction)
            .order_by(Prediction.started_at.desc())
            .limit(limit)
            .all()
        )
    except SQLAlchemyError as exc:
        logger.warning("Failed to fetch predictions from Postgres: %s", exc)
        return []


def _save_prediction(
    db: Session,
    features: dict,
    predicted_revenue: float,
    started_at: datetime,
    completed_at: datetime,
) -> None:
    """Persist prediction request and result to Postgres without failing inference on DB errors."""
    try:
        record = Prediction(
            **features,
            predicted_revenue=predicted_revenue,
            started_at=started_at,
            completed_at=completed_at,
        )
        db.add(record)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.warning("Failed to persist prediction record to Postgres: %s", exc)

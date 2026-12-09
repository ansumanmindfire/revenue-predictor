"""ONNX Runtime inference service using a self-contained preprocessing + model pipeline."""

from datetime import datetime, timezone

import numpy as np
import onnxruntime as ort
from onnxruntime.capi.onnxruntime_pybind11_state import InvalidArgument
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from config.env_config import settings
from config.log_config import get_logger
from constants.model_constants import CATEGORICAL_FEATURES, NUMERICAL_FEATURES
from exceptions.domain import ArtifactLoadError, PredictionError
from models.predictions import Prediction

logger = get_logger(__name__)

_session: ort.InferenceSession | None = None


def load_artifacts() -> None:
    """Load the self-contained ONNX pipeline into memory."""
    global _session

    if not settings.MODEL_PATH.exists():
        raise ArtifactLoadError(f"ONNX model not found at {settings.MODEL_PATH}")

    try:
        _session = ort.InferenceSession(str(settings.MODEL_PATH))
        logger.info("Loaded ONNX pipeline from %s", settings.MODEL_PATH)
    except Exception as exc:
        raise ArtifactLoadError(f"Failed to load ONNX model: {exc}") from exc


def is_loaded() -> bool:
    """Return True if the ONNX Runtime session is initialized."""
    return _session is not None


def _build_ort_inputs(features: dict) -> dict[str, np.ndarray]:
    """Convert raw feature dictionary into typed ONNX Runtime input tensors."""
    ort_inputs: dict[str, np.ndarray] = {}
    for col in NUMERICAL_FEATURES:
        val = features.get(col)
        ort_inputs[col] = np.array(
            [[np.nan if val is None else float(val)]],
            dtype=np.float32,
        )
    for col in CATEGORICAL_FEATURES:
        val = features.get(col) or "Unknown"
        ort_inputs[col] = np.array([[str(val)]], dtype=object)
    return ort_inputs


def predict_revenue(features: dict, db: Session | None = None) -> float:
    """Run end-to-end ONNX inference on raw features and optionally log to Postgres."""
    if _session is None:
        raise ArtifactLoadError("ONNX model is not loaded.")

    started_at = datetime.now(timezone.utc)
    try:
        ort_inputs = _build_ort_inputs(features)
        pred_dollars = _session.run(["output"], ort_inputs)[0]
        predicted_revenue = max(0.0, float(pred_dollars[0, 0]))
    except (ValueError, TypeError, KeyError, InvalidArgument) as exc:
        raise PredictionError(f"Invalid input for prediction: {exc}") from exc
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

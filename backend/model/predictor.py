"""ONNX Runtime model and Scikit-learn preprocessor loader and predictor."""

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from core.config import FEATURE_COLUMNS, MODEL_PATH, PREPROCESSOR_PATH
from core.exceptions import ModelNotLoadedError, PredictionError

_preprocessor = None
_session = None


def load_artifacts() -> None:
    """Load the fitted preprocessor and ONNX model into memory."""
    global _preprocessor, _session

    if not PREPROCESSOR_PATH.exists():
        raise ModelNotLoadedError(f"Preprocessor not found at {PREPROCESSOR_PATH}")
    if not MODEL_PATH.exists():
        raise ModelNotLoadedError(f"ONNX model not found at {MODEL_PATH}")

    _preprocessor = joblib.load(PREPROCESSOR_PATH)
    _session = ort.InferenceSession(str(MODEL_PATH))


def is_loaded() -> bool:
    """Return True if both preprocessor and ONNX session are initialized."""
    return _preprocessor is not None and _session is not None


def predict_revenue(features: dict) -> float:
    """Preprocess input features and return predicted movie revenue in USD."""
    if not is_loaded():
        raise ModelNotLoadedError("Model artifacts are not loaded.")

    try:
        input_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        processed = _preprocessor.transform(input_df).astype(np.float32)
        pred_log = _session.run(["output"], {"input": processed})[0]
        return float(np.expm1(pred_log[0, 0]))
    except Exception as exc:
        raise PredictionError(f"Prediction failed: {exc}") from exc

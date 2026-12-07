"""Domain-specific exception classes with HTTP status and error codes."""

from datetime import datetime, timezone


class AppError(Exception):
    """Base application error with HTTP status and error code."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message

    def to_response_content(self) -> dict:
        """Build the JSON body for this error."""
        return {
            "status_code": self.status_code,
            "error_code": self.code,
            "message": self.message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


class ArtifactLoadError(AppError):
    """Raised when model artifacts are missing or fail to load."""

    status_code = 500
    code = "artifact_load_error"


class PredictionError(AppError):
    """Raised when preprocessing or ONNX inference fails on the provided input."""

    status_code = 400
    code = "prediction_error"

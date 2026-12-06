"""Domain-specific exception classes for the inference backend."""


class ModelNotLoadedError(Exception):
    """Raised when inference is requested before model artifacts are loaded."""


class ArtifactLoadError(Exception):
    """Raised when loading the ONNX model or preprocessor fails at startup."""


class PredictionError(Exception):
    """Raised when preprocessing or ONNX inference fails on the provided input."""

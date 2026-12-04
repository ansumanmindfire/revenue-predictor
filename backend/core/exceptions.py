"""Custom exceptions and FastAPI exception handlers."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class ModelNotLoadedError(Exception):
    """Raised when the ONNX model or preprocessor is not loaded."""


class PredictionError(Exception):
    """Raised when inference fails on the provided input."""


def register_exception_handlers(app: FastAPI) -> None:
    """Attach custom exception handlers to the FastAPI application."""

    @app.exception_handler(ModelNotLoadedError)
    async def model_not_loaded_handler(_request: Request, exc: ModelNotLoadedError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(PredictionError)
    async def prediction_error_handler(_request: Request, exc: PredictionError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

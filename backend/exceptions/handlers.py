"""FastAPI exception handlers for domain exceptions."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from exceptions.domain import ArtifactLoadError, ModelNotLoadedError, PredictionError


def register_exception_handlers(app: FastAPI) -> None:
    """Attach custom domain exception handlers to the FastAPI application."""

    @app.exception_handler(ModelNotLoadedError)
    async def model_not_loaded_handler(_request: Request, exc: ModelNotLoadedError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(ArtifactLoadError)
    async def artifact_load_handler(_request: Request, exc: ArtifactLoadError):
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    @app.exception_handler(PredictionError)
    async def prediction_error_handler(_request: Request, exc: PredictionError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

"""FastAPI exception handlers for validation, HTTP, domain, and unexpected errors."""

from datetime import datetime, timezone

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from config.log_config import get_logger
from exceptions.domain import AppError

logger = get_logger(__name__)


async def request_validation_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Handle Pydantic request validation errors (422)."""
    return JSONResponse(
        status_code=422,
        content={
            "status_code": 422,
            "error_code": "validation_error",
            "message": "Validation error",
            "details": exc.errors(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


async def http_exception_handler(
    _request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Handle FastAPI/Starlette HTTPException."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status_code": exc.status_code,
            "error_code": "http_error",
            "message": exc.detail,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
    """Handle domain AppError and subclasses."""
    return JSONResponse(
        status_code=exc.status_code,
        content=exc.to_response_content(),
    )


async def global_exception_handler(request: Request, _exc: Exception) -> JSONResponse:
    """Catch-all for unhandled exceptions; log and return safe 500 response."""
    logger.exception(
        "Unhandled exception on %s %s",
        request.method,
        request.url.path,
    )
    return JSONResponse(
        status_code=500,
        content={
            "status_code": 500,
            "error_code": "internal_server_error",
            "message": "Internal Server Error",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )

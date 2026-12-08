"""Application factory and startup wiring for the FastAPI backend."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException

from config.env_config import settings
from config.log_config import get_logger, setup_logging
from constants.model_constants import APP_TITLE
from database.db import init_db
from exceptions.domain import AppError
from exceptions.handlers import (
    app_error_handler,
    global_exception_handler,
    http_exception_handler,
    request_validation_handler,
)
from routes import api_router
from services.prediction_service import load_artifacts

setup_logging(settings.LOG_LEVEL)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    init_db()
    yield


def start_application() -> FastAPI:
    """Create and configure the FastAPI application."""
    logger.info("Starting application...")
    app = FastAPI(title=APP_TITLE, lifespan=lifespan)

    # EXCEPTION HANDLERS
    app.add_exception_handler(RequestValidationError, request_validation_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(Exception, global_exception_handler)

    # CORS MIDDLEWARE
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ROUTERS
    app.include_router(api_router)

    logger.info("Application started successfully")
    return app

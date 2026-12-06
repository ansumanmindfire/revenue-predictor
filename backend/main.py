"""FastAPI inference backend entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config.env_config import settings
from config.log_config import setup_logging
from constants.model_constants import APP_TITLE
from exceptions.handlers import register_exception_handlers
from routes import api_router
from services.prediction_service import load_artifacts
from utils.db import init_db

setup_logging(settings.LOG_LEVEL)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    init_db()
    yield


app = FastAPI(title=APP_TITLE, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)
app.include_router(api_router)

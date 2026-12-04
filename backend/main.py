"""FastAPI inference backend entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.routes import router
from core.config import APP_TITLE
from core.exceptions import register_exception_handlers
from model.predictor import load_artifacts


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(title=APP_TITLE, lifespan=lifespan)
register_exception_handlers(app)
app.include_router(router)

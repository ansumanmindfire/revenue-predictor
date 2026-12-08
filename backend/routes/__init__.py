"""API routes package."""

from fastapi import APIRouter

from routes.health_routes import router as health_router
from routes.prediction_routes import router as prediction_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(prediction_router)

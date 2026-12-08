"""Health check route."""

from fastapi import APIRouter

from services.prediction_service import is_loaded

router = APIRouter()


@router.get("/health")
def health_check() -> dict[str, str | bool]:
    """Return service health and model readiness status."""
    return {"status": "ok", "model_loaded": is_loaded()}

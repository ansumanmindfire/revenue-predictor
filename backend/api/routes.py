"""API routes for health check and movie revenue prediction."""

from fastapi import APIRouter

from model.predictor import is_loaded, predict_revenue
from schemas.prediction import PredictionRequest, PredictionResponse

router = APIRouter()


@router.get("/health")
def health_check() -> dict[str, str | bool]:
    return {"status": "ok", "model_loaded": is_loaded()}


@router.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    revenue = predict_revenue(request.model_dump())
    return PredictionResponse(predicted_revenue=revenue)

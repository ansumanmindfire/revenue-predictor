"""Movie revenue prediction routes."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from schemas.prediction import PredictionItem, PredictionRequest, PredictionResponse
from services.prediction_service import get_predictions, predict_revenue
from database.db import get_db

router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)
def predict(
    request: PredictionRequest,
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """Predict movie revenue in USD from input metadata features."""
    revenue = predict_revenue(request.model_dump(), db=db)
    return PredictionResponse(predicted_revenue=revenue)


@router.get("/predictions", response_model=list[PredictionItem])
def list_predictions(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[PredictionItem]:
    """Return recent prediction history from Postgres."""
    return get_predictions(db=db, limit=limit)

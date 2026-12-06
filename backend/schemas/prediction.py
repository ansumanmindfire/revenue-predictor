"""Pydantic request and response schemas for movie revenue prediction."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, computed_field


class PredictionRequest(BaseModel):
    budget: float | None = Field(default=None, gt=0, description="Movie budget in USD.")
    runtime: float | None = Field(default=None, gt=0, description="Movie runtime in minutes.")
    release_year: int | None = Field(default=None, ge=1888, le=2100)
    release_month: int | None = Field(default=None, ge=1, le=12)
    original_language: str = Field(default="en")
    primary_genre: str = Field(default="Drama")
    primary_country: str = Field(default="US")


class PredictionResponse(BaseModel):
    predicted_revenue: float


class PredictionItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    budget: float | None
    runtime: float | None
    release_year: int | None
    release_month: int | None
    original_language: str
    primary_genre: str
    primary_country: str
    predicted_revenue: float
    started_at: datetime
    completed_at: datetime

    @computed_field
    @property
    def latency_ms(self) -> float:
        return round((self.completed_at - self.started_at).total_seconds() * 1000, 2)

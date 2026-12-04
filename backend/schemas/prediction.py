"""Pydantic request and response schemas for movie revenue prediction."""

from pydantic import BaseModel, Field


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

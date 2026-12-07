"""SQLAlchemy ORM model for storing movie revenue prediction requests."""

from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from database.db import Base


class Prediction(Base):
    """Stores each prediction request's input features, result, and timing."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    budget: Mapped[float | None] = mapped_column(Float, nullable=True)
    runtime: Mapped[float | None] = mapped_column(Float, nullable=True)
    release_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    release_month: Mapped[int | None] = mapped_column(Integer, nullable=True)
    original_language: Mapped[str] = mapped_column(String(16), nullable=False)
    primary_genre: Mapped[str] = mapped_column(String(64), nullable=False)
    primary_country: Mapped[str] = mapped_column(String(16), nullable=False)
    predicted_revenue: Mapped[float] = mapped_column(Float, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    completed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

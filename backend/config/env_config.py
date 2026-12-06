"""Environment and path configuration for the inference backend."""

import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_artifacts_dir() -> Path:
    """Resolve artifacts directory for both Docker (/app/artifacts) and local runs."""
    docker_artifacts = Path("/app/artifacts/models")
    if docker_artifacts.exists():
        return docker_artifacts
    return Path(__file__).resolve().parents[2] / "artifacts" / "models"


_DEFAULT_ARTIFACTS = _default_artifacts_dir()
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000

    MODEL_PATH: Path = Path(
        os.getenv("MODEL_PATH", str(_DEFAULT_ARTIFACTS / "model.onnx"))
    )
    PREPROCESSOR_PATH: Path = Path(
        os.getenv("PREPROCESSOR_PATH", str(_DEFAULT_ARTIFACTS / "preprocessor.pkl"))
    )

    DATABASE_URL: str = "postgresql+psycopg://postgres:postgres@localhost:5432/revenue_predictor"
    CORS_ORIGINS: list[str] = ["*"]


settings = Settings()

"""Environment configuration loaded from .env and environment variables."""

from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings

load_dotenv()


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    APP_ENV: str
    LOG_LEVEL: str
    BACKEND_HOST: str
    BACKEND_PORT: int
    CORS_ORIGINS: list[str]

    MODEL_PATH: Path
    PREPROCESSOR_PATH: Path
    DATABASE_URL: str


settings = Settings()

"""Configuration for Premier League Predictor."""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load .env from project root (parent of pl_predictor package)
_env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_env_path)


class Settings:
    """Application settings loaded from environment."""

    database_url: str = os.getenv(
        "DATABASE_URL",
        "sqlite:///./pl_predictor.db",
    )
    football_data_api_key: Optional[str] = os.getenv("FOOTBALL_DATA_API_KEY")
    odds_api_key: Optional[str] = os.getenv("ODDS_API_KEY")


settings = Settings()

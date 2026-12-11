"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for ticketrouter."""

    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parents[2] / ".env"),
        env_file_encoding="utf-8",
        env_prefix="TICKETROUTER_",
        extra="ignore",
    )

    llm_provider: str = "mock"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    model_dir: str = "./models"
    data_dir: str = "./data/generated"

    cors_origins: str = "http://localhost:5173"
    max_batch_size: int = 50
    max_ticket_chars: int = 10000

    @property
    def cors_origin_list(self) -> list[str]:
        """Return parsed CORS allowlist."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()

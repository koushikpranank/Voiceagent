import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_db_url() -> str:
    """Render injects DATABASE_URL; locally we use VA_DATABASE_URL or SQLite."""
    return os.environ.get("DATABASE_URL", "sqlite:///./voice_agent.db")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="VA_", extra="ignore")

    database_url: str = _default_db_url()
    webhook_timeout_seconds: float = 5.0
    max_dial_attempts: int = 3
    retry_delay_minutes: int = 30
    default_timezone: str = "Asia/Kolkata"
    # Keep production dialing conservative; API-level overrides are capped too.
    default_max_concurrency: int = 5
    # Public URL where Plivo can reach this server (ngrok or production domain).
    public_url: str = "http://localhost:8000"
    caller_id: str = ""
    stream_secret: str = "dev-stream-secret-change-me"
    bharat_url: str = ""
    bharat_api_key: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_db_url() -> str:
    return os.environ.get("DATABASE_URL", "sqlite:///./voice_agent.db")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="VA_", extra="ignore")

    database_url: str = _default_db_url()
    webhook_timeout_seconds: float = 5.0
    max_dial_attempts: int = 3
    retry_delay_minutes: int = 30
    default_timezone: str = "Asia/Kolkata"

    default_max_concurrency: int = 5

    public_url: str = "http://localhost:8000"
    caller_id: str = ""
    stream_secret: str = "dev-stream-secret-change-me"
    bharat_url: str = ""
    bharat_api_key: str = ""
    bharat_profile_api_keys: dict[int, str] = Field(default_factory=dict, repr=False)
    bharat_model_version: str = ""
    bharat_timeout_seconds: float = Field(default=5, gt=0, le=30)
    bharat_max_concurrency: int = Field(default=2, ge=1, le=8)
    bharat_failure_threshold: int = Field(default=3, ge=1, le=20)
    bharat_circuit_seconds: float = Field(default=30, gt=0, le=300)
    bharat_postcall_qa: bool = False
    bharat_qa_timeout_seconds: float = Field(default=60, gt=0, le=600)
    dial_poll_seconds: float = Field(default=5, ge=0.1, le=60)
    dial_reconcile_seconds: int = Field(default=120, ge=30, le=3600)
    recording_storage: Literal["local", "s3", "off"] = "local"
    recordings_dir: str = ""
    recording_s3_bucket: str = ""
    recording_s3_endpoint: str = ""
    recording_s3_region: str = "us-east-1"
    recording_s3_prefix: str = "recordings"
    recording_s3_kms_key: str = ""
    recording_pending_limit: int = Field(default=16, ge=1, le=128)


@lru_cache
def get_settings() -> Settings:
    return Settings()

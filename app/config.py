from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    secret_key: str = "dev-secret-please-change"
    encryption_key: str = ""  # Fernet base64 key. If empty, derived from secret_key.
    database_url: str = "sqlite:///./rag_app.db"
    storage_dir: str = "./storage"
    chroma_dir: str = "./chroma_db"
    access_token_expire_minutes: int = 60 * 24 * 7
    algorithm: str = "HS256"
    ollama_host: str = "http://localhost:11434"

    @property
    def storage_path(self) -> Path:
        p = Path(self.storage_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def chroma_path(self) -> Path:
        p = Path(self.chroma_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    return Settings()

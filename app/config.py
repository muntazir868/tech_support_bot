"""
app/config.py — Centralised, type-safe configuration.

All values come from environment variables (or .env file).
Import `settings` anywhere; never read os.environ directly.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── LLM ──────────────────────────────────────────────────────────
    mistral_api_key: str

    # ── App ──────────────────────────────────────────────────────────
    app_env: str = "development"
    log_level: str = "INFO"
    allowed_origins: str = "http://localhost:3000"

    # ── Rate limiting ─────────────────────────────────────────────────
    rate_limit_per_minute: int = 30

    # ── Vector store ──────────────────────────────────────────────────
    chroma_persist_dir: str = "./chroma_db"

    # ── Models ────────────────────────────────────────────────────────
    # mistral-large-latest  → best reasoning, used for support chains
    # mistral-small-latest  → fast + cheap, used for classification
    # mistral-embed         → 1024-dim embeddings for RAG
    chat_model: str = "mistral-large-latest"
    fast_model: str = "mistral-small-latest"
    embedding_model: str = "mistral-embed"

    @property
    def origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",")]

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

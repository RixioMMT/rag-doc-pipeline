"""Application configuration loaded from environment variables."""

from __future__ import annotations

from urllib.parse import quote_plus

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated runtime settings for the RAG API service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # API authentication
    rag_api_key: SecretStr = Field(
        ...,
        description="Shared Bearer token required for all endpoints except GET /health.",
    )

    # LLM & embedding provider
    llm_provider: str = Field(
        default="gemini",
        description="Provider identifier resolved by the provider factory.",
    )
    google_api_key: SecretStr | None = Field(
        default=None,
        description="Google AI Studio API key used for Gemini chat and embeddings.",
    )
    gemini_chat_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Active Gemini chat model ID.",
    )
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001",
        description="Active Gemini text embedding model ID.",
    )
    # Capped at 2000 because pgvector HNSW indexes on `vector` columns support <= 2000 dims.
    embedding_dimensions: int = Field(default=768, ge=64, le=2000)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    llm_max_retries: int = Field(default=2, ge=0, le=6)

    # PostgreSQL + pgvector
    postgres_user: str = Field(default="rag_user")
    postgres_password: SecretStr = Field(default=SecretStr("change-me-db-password"))
    postgres_db: str = Field(default="rag_db")
    postgres_host: str = Field(default="db")
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    database_url: str | None = Field(default=None)

    # Chunking, upload limits & retrieval
    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=2000)
    max_upload_mb: int = Field(default=10, ge=1, le=100)
    min_similarity_score: float = Field(default=0.25, ge=0.0, le=1.0)

    # Observability
    log_level: str = Field(default="INFO")

    @field_validator("rag_api_key")
    @classmethod
    def _validate_api_key(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("RAG_API_KEY must not be empty.")
        return value

    @field_validator("llm_provider")
    @classmethod
    def _normalize_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("LLM_PROVIDER must not be empty.")
        return normalized

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        valid = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
        if normalized not in valid:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(valid)}.")
        return normalized

    @model_validator(mode="after")
    def _validate_chunk_params(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be strictly less than CHUNK_SIZE.")
        return self

    @property
    def max_upload_bytes(self) -> int:
        """Return the maximum permitted upload payload size in bytes."""
        return self.max_upload_mb * 1024 * 1024

    @property
    def resolved_database_url(self) -> str:
        """Return a psycopg v3-compatible PostgreSQL connection URI."""
        if self.database_url and self.database_url.strip():
            raw = self.database_url.strip()
            # Normalize SQLAlchemy-style psycopg URIs for native psycopg v3 pools.
            if raw.startswith("postgresql+psycopg://"):
                return "postgresql://" + raw.removeprefix("postgresql+psycopg://")
            return raw

        user = quote_plus(self.postgres_user)
        password = quote_plus(self.postgres_password.get_secret_value())
        return (
            f"postgresql://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

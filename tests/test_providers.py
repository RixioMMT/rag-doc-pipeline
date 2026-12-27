"""Tests for provider factory wiring and Settings validation."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr, ValidationError

from rag_pipeline.config import Settings
from rag_pipeline.providers.factory import build_provider_bundle


def test_provider_factory_builds_gemini_bundle_from_settings() -> None:
    settings = Settings(
        rag_api_key=SecretStr("api-token"),
        llm_provider="gemini",
        google_api_key=SecretStr("google-secret"),
        gemini_chat_model="gemini-3.5-flash-lite",
        gemini_embedding_model="gemini-embedding-001",
        embedding_dimensions=768,
        llm_temperature=0.0,
    )

    with (
        patch("rag_pipeline.providers.gemini.ChatGoogleGenerativeAI") as mock_chat_cls,
        patch("rag_pipeline.providers.gemini.GoogleGenerativeAIEmbeddings") as mock_embed_cls,
    ):
        mock_chat = MagicMock()
        mock_embed = MagicMock()
        mock_chat_cls.return_value = mock_chat
        mock_embed_cls.return_value = mock_embed

        bundle = build_provider_bundle(settings)

    assert bundle.provider_name == "gemini"
    assert bundle.chat_model is mock_chat
    assert bundle.embeddings is mock_embed
    mock_chat_cls.assert_called_once_with(
        model="gemini-3.5-flash-lite",
        google_api_key="google-secret",
        temperature=0.0,
        timeout=30.0,
        max_retries=2,
    )
    mock_embed_cls.assert_called_once_with(
        model="gemini-embedding-001",
        google_api_key="google-secret",
        output_dimensionality=768,
    )


def test_provider_factory_requires_google_api_key_for_gemini() -> None:
    settings = Settings(
        rag_api_key=SecretStr("api-token"),
        llm_provider="gemini",
        google_api_key=None,
    )

    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        build_provider_bundle(settings)


def test_provider_factory_rejects_unsupported_provider() -> None:
    settings = Settings(
        rag_api_key=SecretStr("api-token"),
        llm_provider="unsupported-backend",
    )

    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        build_provider_bundle(settings)


def test_settings_database_url_resolution_and_chunk_validation() -> None:
    settings = Settings(
        rag_api_key=SecretStr("api-token"),
        postgres_user="rag_user",
        postgres_password=SecretStr("p@ss/word"),
        postgres_host="db",
        postgres_port=5432,
        postgres_db="rag_db",
    )
    assert settings.resolved_database_url == "postgresql://rag_user:p%40ss%2Fword@db:5432/rag_db"

    override = Settings(
        rag_api_key=SecretStr("api-token"),
        database_url="postgresql+psycopg://u:p@localhost:5432/custom",
    )
    assert override.resolved_database_url == "postgresql://u:p@localhost:5432/custom"

    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        Settings(
            rag_api_key=SecretStr("api-token"),
            chunk_size=200,
            chunk_overlap=200,
        )

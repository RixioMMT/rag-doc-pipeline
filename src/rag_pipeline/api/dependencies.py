"""FastAPI dependency accessors for application-scoped services."""

from __future__ import annotations

from fastapi import Request

from rag_pipeline.config import Settings
from rag_pipeline.services.ingestion import IngestionService
from rag_pipeline.services.rag import RagService
from rag_pipeline.storage.base import VectorStoreProtocol


def get_settings(request: Request) -> Settings:
    """Return validated application settings from app state."""
    return request.app.state.settings


def get_vector_store(request: Request) -> VectorStoreProtocol:
    """Return the active vector store instance from app state."""
    return request.app.state.vector_store


def get_ingestion_service(request: Request) -> IngestionService:
    """Return the active ingestion service from app state."""
    return request.app.state.ingestion_service


def get_rag_service(request: Request) -> RagService:
    """Return the active RAG service from app state."""
    return request.app.state.rag_service

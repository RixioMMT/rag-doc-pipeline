"""Vector storage interfaces and PostgreSQL/pgvector implementation."""

from rag_pipeline.storage.base import VectorStoreProtocol
from rag_pipeline.storage.pgvector_store import PgVectorStore

__all__ = ["PgVectorStore", "VectorStoreProtocol"]

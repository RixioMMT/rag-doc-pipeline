"""Protocol defining the vector store contract used by services and API routes."""

from __future__ import annotations

from typing import Protocol

from rag_pipeline.models import ChunkData, DocumentRecord, RetrievedChunk, UpsertResult


class VectorStoreProtocol(Protocol):
    """Persistence and vector similarity search interface."""

    def initialize(self) -> None:
        """Prepare connections, extensions, tables, and indexes."""
        ...

    def close(self) -> None:
        """Release underlying connections cleanly."""
        ...

    def health_check(self) -> bool:
        """Return True when the backing database is reachable and ready."""
        ...

    def find_by_content_hash(self, content_hash: str) -> DocumentRecord | None:
        """Return an existing document matching the given SHA-256 content hash, if any."""
        ...

    def find_by_filename(self, filename: str) -> DocumentRecord | None:
        """Return an existing document matching the given filename, if any."""
        ...

    def upsert_document(
        self,
        doc_id: str,
        filename: str,
        content_hash: str,
        content_type: str,
        chunks: list[ChunkData],
        embeddings: list[list[float]],
    ) -> UpsertResult:
        """Atomically insert or replace a document and its embedded chunks."""
        ...

    def search_similar(
        self,
        query_embedding: list[float],
        top_k: int,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Return top-k chunks ranked by descending cosine similarity."""
        ...

    def list_documents(self) -> list[DocumentRecord]:
        """Return all ingested documents ordered from newest to oldest."""
        ...

    def delete_document(self, doc_id: str) -> int | None:
        """Delete a document and its chunks, returning chunks deleted or None if missing."""
        ...

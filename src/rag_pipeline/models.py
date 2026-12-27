"""Pydantic v2 API schemas and internal domain records."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    """Readiness check response."""

    status: Literal["ok", "degraded"]
    database: Literal["ok", "unavailable"]


class IngestResponse(BaseModel):
    """Result returned after ingesting a document."""

    doc_id: str
    filename: str
    chunks_indexed: int = Field(ge=0)
    content_hash: str
    status: Literal["indexed", "replaced", "duplicate"]


class QueryRequest(BaseModel):
    """Request body for POST /query."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def _reject_blank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be blank.")
        return value


class Citation(BaseModel):
    """Source citation supporting a grounded RAG answer."""

    doc_id: str
    source: str
    page: int | None = None
    section: str | None = None
    chunk_index: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0)
    excerpt: str


class QueryResponse(BaseModel):
    """Grounded Q&A response with structured citations."""

    answer: str
    grounded: bool
    citations: list[Citation]


class DocumentRecord(BaseModel):
    """Metadata summary for an ingested document."""

    doc_id: str
    filename: str
    content_hash: str
    content_type: str
    chunk_count: int = Field(ge=0)
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """Response body for GET /documents."""

    documents: list[DocumentRecord]
    total: int = Field(ge=0)


class DeleteDocumentResponse(BaseModel):
    """Response body for DELETE /documents/{doc_id}."""

    doc_id: str
    status: Literal["deleted"]
    chunks_deleted: int = Field(ge=0)


@dataclass(frozen=True, slots=True)
class ChunkData:
    """Single extracted text chunk with its structured provenance metadata."""

    chunk_index: int
    content: str
    page: int | None
    section: str | None
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Retrieved chunk and its cosine similarity score."""

    doc_id: str
    source: str
    page: int | None
    section: str | None
    chunk_index: int
    score: float
    content: str


@dataclass(frozen=True, slots=True)
class UpsertResult:
    """Outcome of persisting a document and its chunks to the vector store."""

    doc_id: str
    filename: str
    chunks_indexed: int
    content_hash: str
    status: Literal["indexed", "replaced", "duplicate"]

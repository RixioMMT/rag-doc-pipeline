"""FastAPI route definitions for health, ingestion, Q&A querying, and document management."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status

from rag_pipeline.api.auth import require_api_key
from rag_pipeline.api.dependencies import (
    get_ingestion_service,
    get_rag_service,
    get_settings,
    get_vector_store,
)
from rag_pipeline.config import Settings
from rag_pipeline.models import (
    DeleteDocumentResponse,
    DocumentListResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from rag_pipeline.services.ingestion import (
    DocumentParseError,
    EmptyDocumentError,
    FileTooLargeError,
    IngestionService,
    UnsupportedFileTypeError,
    sanitize_filename,
)
from rag_pipeline.services.rag import RagService
from rag_pipeline.storage.base import VectorStoreProtocol

router = APIRouter()

_UPLOAD_READ_CHUNK_BYTES = 64 * 1024


async def _read_bounded_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Stream an uploaded file up to max_bytes + 1 so oversized payloads fail fast."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise FileTooLargeError("Uploaded file exceeds the configured size limit.")
        chunks.append(chunk)
    return b"".join(chunks)


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health_check(
    response: Response,
    vector_store: VectorStoreProtocol = Depends(get_vector_store),
) -> HealthResponse:
    """Unauthenticated readiness probe checking API availability and PostgreSQL connectivity."""
    if vector_store.health_check():
        return HealthResponse(status="ok", database="ok")

    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(status="degraded", database="unavailable")


@router.post(
    "/ingest",
    response_model=IngestResponse,
    dependencies=[Depends(require_api_key)],
    tags=["documents"],
)
async def ingest_document(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponse:
    """Upload, parse, chunk, embed, and index a .pdf, .md, or .txt document."""
    try:
        # Validate extension before reading the upload body to reject invalid types early.
        sanitize_filename(file.filename)
        payload = await _read_bounded_upload(file, settings.max_upload_bytes)
        return ingestion_service.ingest_bytes(
            raw_filename=file.filename,
            payload=payload,
            content_type=file.content_type,
        )
    except FileTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_mb} MB.",
        ) from exc
    except (UnsupportedFileTypeError, EmptyDocumentError, DocumentParseError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    finally:
        await file.close()


@router.post(
    "/query",
    response_model=QueryResponse,
    dependencies=[Depends(require_api_key)],
    tags=["rag"],
)
def query_documents(
    body: QueryRequest,
    rag_service: RagService = Depends(get_rag_service),
) -> QueryResponse:
    """Retrieve relevant chunks from pgvector and return a grounded answer with citations."""
    return rag_service.answer_question(question=body.question, top_k=body.top_k)


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    dependencies=[Depends(require_api_key)],
    tags=["documents"],
)
def list_documents(
    vector_store: VectorStoreProtocol = Depends(get_vector_store),
) -> DocumentListResponse:
    """List ingested documents with metadata and indexed chunk counts."""
    documents = vector_store.list_documents()
    return DocumentListResponse(documents=documents, total=len(documents))


@router.delete(
    "/documents/{doc_id}",
    response_model=DeleteDocumentResponse,
    dependencies=[Depends(require_api_key)],
    tags=["documents"],
)
def delete_document(
    doc_id: str,
    vector_store: VectorStoreProtocol = Depends(get_vector_store),
) -> DeleteDocumentResponse:
    """Delete a document and all of its vector chunks from pgvector."""
    chunks_deleted = vector_store.delete_document(doc_id)
    if chunks_deleted is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' was not found.",
        )
    return DeleteDocumentResponse(
        doc_id=doc_id,
        status="deleted",
        chunks_deleted=chunks_deleted,
    )

"""Document parsing, metadata-preserving chunking, hashing, and deduplicated ingestion."""

from __future__ import annotations

import hashlib
import io
import logging
import re
from pathlib import Path
from uuid import uuid4

from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag_pipeline.config import Settings
from rag_pipeline.models import ChunkData, IngestResponse
from rag_pipeline.storage.base import VectorStoreProtocol

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = frozenset({".pdf", ".md", ".txt"})
_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


class IngestionError(Exception):
    """Base error raised for invalid or unparseable uploaded documents."""


class UnsupportedFileTypeError(IngestionError):
    """Raised when an uploaded file has an unsupported extension or invalid filename."""


class FileTooLargeError(IngestionError):
    """Raised when an uploaded file exceeds MAX_UPLOAD_MB."""


class EmptyDocumentError(IngestionError):
    """Raised when an uploaded file is empty or yields no extractable text."""


class DocumentParseError(IngestionError):
    """Raised when a supported file cannot be parsed cleanly."""


def sanitize_filename(raw_filename: str | None) -> str:
    """Strip path segments and validate that the uploaded filename has a supported extension."""
    if not raw_filename:
        raise UnsupportedFileTypeError("Uploaded file must include a valid filename.")

    cleaned = Path(raw_filename.replace("\\", "/")).name.strip()
    if not cleaned or cleaned in {".", ".."}:
        raise UnsupportedFileTypeError("Uploaded file must include a valid filename.")

    suffix = Path(cleaned).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{suffix or '<none>'}'. Allowed types: {allowed}."
        )
    return cleaned


def parse_markdown_sections(text: str) -> list[tuple[str | None, str]]:
    """Split Markdown text into (section_breadcrumb, body) blocks while ignoring code fences."""
    sections: list[tuple[str | None, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    has_body = False
    in_fence = False
    fence_char = ""

    def flush() -> None:
        nonlocal has_body
        body = "\n".join(buffer).strip()
        # Skip heading-only preambles so nested headings do not produce degenerate chunks.
        if body and has_body:
            breadcrumb = " > ".join(title for _, title in heading_stack) or None
            sections.append((breadcrumb, body))
        buffer.clear()
        has_body = False

    for line in text.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_char = marker
            elif marker == fence_char:
                in_fence = False
                fence_char = ""
            buffer.append(line)
            has_body = True
            continue

        if not in_fence:
            heading_match = _MARKDOWN_HEADING_RE.match(line)
            if heading_match:
                flush()
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                buffer.append(line)
                continue

        if line.strip():
            has_body = True
        buffer.append(line)

    flush()
    if not sections and text.strip():
        breadcrumb = " > ".join(title for _, title in heading_stack) or None
        sections.append((breadcrumb, text.strip()))
    return sections


def extract_pdf_pages(payload: bytes) -> list[tuple[int, str]]:
    """Extract 1-indexed (page_number, text) pairs from a PDF byte payload."""
    try:
        reader = PdfReader(io.BytesIO(payload))
    except Exception as exc:
        raise DocumentParseError("Could not parse uploaded PDF document.") from exc

    pages: list[tuple[int, str]] = []
    for page_index, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception as exc:
            raise DocumentParseError(f"Failed to extract text from PDF page {page_index}.") from exc
        if text:
            pages.append((page_index, text))
    return pages


def extract_segments(filename: str, payload: bytes) -> list[tuple[int | None, str | None, str]]:
    """Extract structured (page, section, text) segments according to file extension."""
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        return [(page_num, None, text) for page_num, text in extract_pdf_pages(payload)]

    try:
        decoded = payload.decode("utf-8")
    except UnicodeDecodeError:
        decoded = payload.decode("utf-8", errors="replace")

    stripped = decoded.strip()
    if not stripped:
        return []

    if suffix == ".md":
        return [(None, section, body) for section, body in parse_markdown_sections(stripped)]

    return [(None, None, stripped)]


class IngestionService:
    """Coordinate validation, chunking, embedding, and deduplicated persistence."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStoreProtocol,
        embeddings: Embeddings,
    ) -> None:
        self._settings = settings
        self._vector_store = vector_store
        self._embeddings = embeddings
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def ingest_bytes(
        self,
        raw_filename: str | None,
        payload: bytes,
        content_type: str | None = None,
    ) -> IngestResponse:
        """Validate, extract, split, embed, and persist an uploaded file."""
        filename = sanitize_filename(raw_filename)

        if not payload:
            raise EmptyDocumentError("Uploaded file is empty.")
        if len(payload) > self._settings.max_upload_bytes:
            raise FileTooLargeError(
                f"File exceeds the maximum allowed size of {self._settings.max_upload_mb} MB."
            )

        content_hash = hashlib.sha256(payload).hexdigest()

        # Short-circuit identical content before calling the embedding provider.
        existing_by_hash = self._vector_store.find_by_content_hash(content_hash)
        if existing_by_hash is not None:
            logger.info(
                "Skipping duplicate document ingestion",
                extra={"doc_id": existing_by_hash.doc_id, "source": existing_by_hash.filename},
            )
            return IngestResponse(
                doc_id=existing_by_hash.doc_id,
                filename=existing_by_hash.filename,
                chunks_indexed=existing_by_hash.chunk_count,
                content_hash=content_hash,
                status="duplicate",
            )

        segments = extract_segments(filename, payload)
        if not segments:
            raise EmptyDocumentError("No readable text could be extracted from the uploaded file.")

        existing_by_name = self._vector_store.find_by_filename(filename)
        doc_id = existing_by_name.doc_id if existing_by_name is not None else str(uuid4())

        chunks = self._build_chunks(
            doc_id=doc_id,
            filename=filename,
            content_hash=content_hash,
            segments=segments,
        )
        if not chunks:
            raise EmptyDocumentError("Document produced zero non-empty chunks after splitting.")

        vectors = self._embeddings.embed_documents([chunk.content for chunk in chunks])

        resolved_content_type = (
            _default_content_type(filename)
            if not content_type or content_type == "application/octet-stream"
            else content_type
        )
        result = self._vector_store.upsert_document(
            doc_id=doc_id,
            filename=filename,
            content_hash=content_hash,
            content_type=resolved_content_type,
            chunks=chunks,
            embeddings=vectors,
        )

        logger.info(
            "Document ingested",
            extra={
                "doc_id": result.doc_id,
                "source": result.filename,
                "chunks_indexed": result.chunks_indexed,
                "status": result.status,
            },
        )
        return IngestResponse(
            doc_id=result.doc_id,
            filename=result.filename,
            chunks_indexed=result.chunks_indexed,
            content_hash=result.content_hash,
            status=result.status,
        )

    def _build_chunks(
        self,
        doc_id: str,
        filename: str,
        content_hash: str,
        segments: list[tuple[int | None, str | None, str]],
    ) -> list[ChunkData]:
        chunks: list[ChunkData] = []
        chunk_index = 0

        for page, section, segment_text in segments:
            for piece in self._splitter.split_text(segment_text):
                cleaned = piece.strip()
                if not cleaned:
                    continue
                metadata = {
                    "doc_id": doc_id,
                    "source": filename,
                    "page": page,
                    "section": section,
                    "chunk_index": chunk_index,
                    "content_hash": content_hash,
                }
                chunks.append(
                    ChunkData(
                        chunk_index=chunk_index,
                        content=cleaned,
                        page=page,
                        section=section,
                        metadata=metadata,
                    )
                )
                chunk_index += 1

        return chunks


def _default_content_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix == ".md":
        return "text/markdown"
    return "text/plain"

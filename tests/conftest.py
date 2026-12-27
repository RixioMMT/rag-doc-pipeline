"""Shared offline fixtures: in-memory vector store, deterministic embeddings, and fake chat LLM."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr, SecretStr

from rag_pipeline.config import Settings
from rag_pipeline.main import create_app
from rag_pipeline.models import ChunkData, DocumentRecord, RetrievedChunk, UpsertResult
from rag_pipeline.providers.base import ProviderBundle

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def build_minimal_pdf(pages: list[str]) -> bytes:
    """Create a valid multi-page PDF 1.4 byte payload for offline pypdf tests."""

    def escape(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    num_pages = len(pages)
    font_obj_id = 3 + num_pages * 2
    page_ids = [3 + i for i in range(num_pages)]
    content_ids = [3 + num_pages + i for i in range(num_pages)]

    objects: list[str] = [
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        (
            f"2 0 obj\n<< /Type /Pages /Kids [{' '.join(f'{pid} 0 R' for pid in page_ids)}] "
            f"/Count {num_pages} >>\nendobj\n"
        ),
    ]
    for page_id, content_id in zip(page_ids, content_ids, strict=True):
        objects.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_obj_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>\nendobj\n"
        )
    for content_id, text in zip(content_ids, pages, strict=True):
        lines = text.splitlines() or [text]
        commands = ["BT", "/F1 12 Tf"]
        y = 720
        for line in lines:
            commands.append(f"1 0 0 1 50 {y} Tm ({escape(line)}) Tj")
            y -= 18
        commands.append("ET")
        stream = "\n".join(commands) + "\n"
        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream.encode('ascii'))} >>\n"
            f"stream\n{stream}endstream\nendobj\n"
        )
    objects.append(
        f"{font_obj_id} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj.encode("ascii"))

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets:
        buf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(buf)


class DeterministicFakeEmbeddings(Embeddings):
    """Offline token-hashing embeddings yielding deterministic cosine similarities."""

    def __init__(self, dimensions: int = 64) -> None:
        self.dimensions = dimensions
        self.embed_documents_calls = 0
        self.embed_query_calls = 0

    def _embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimensions
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embed_documents_calls += 1
        return [self._embed_text(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.embed_query_calls += 1
        return self._embed_text(text)


class ScriptedChatModel(BaseChatModel):
    """Offline LangChain chat model recording prompts and returning scripted replies."""

    response_text: str = "P1 incidents require acknowledgement within 15 minutes."
    _invocations: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake-chat"

    @property
    def invocations(self) -> list[list[BaseMessage]]:
        return self._invocations

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._invocations.append(list(messages))
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.response_text))]
        )


@dataclass
class _StoredChunk:
    doc_id: str
    source: str
    chunk: ChunkData
    embedding: list[float]


class InMemoryVectorStore:
    """In-memory implementation of VectorStoreProtocol for fast offline unit tests."""

    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy
        self.initialized = False
        self.closed = False
        self.documents: dict[str, DocumentRecord] = {}
        self.chunks: list[_StoredChunk] = []

    def initialize(self) -> None:
        self.initialized = True

    def close(self) -> None:
        self.closed = True

    def health_check(self) -> bool:
        return self.healthy

    def find_by_content_hash(self, content_hash: str) -> DocumentRecord | None:
        for record in self.documents.values():
            if record.content_hash == content_hash:
                return record
        return None

    def find_by_filename(self, filename: str) -> DocumentRecord | None:
        for record in self.documents.values():
            if record.filename == filename:
                return record
        return None

    def upsert_document(
        self,
        doc_id: str,
        filename: str,
        content_hash: str,
        content_type: str,
        chunks: list[ChunkData],
        embeddings: list[list[float]],
    ) -> UpsertResult:
        existing_hash = self.find_by_content_hash(content_hash)
        if existing_hash is not None:
            return UpsertResult(
                doc_id=existing_hash.doc_id,
                filename=existing_hash.filename,
                chunks_indexed=existing_hash.chunk_count,
                content_hash=content_hash,
                status="duplicate",
            )

        now = datetime.now(tz=UTC)
        existing_name = self.find_by_filename(filename)
        if existing_name is not None:
            target_doc_id = existing_name.doc_id
            status = "replaced"
            self.chunks = [item for item in self.chunks if item.doc_id != target_doc_id]
            created_at = existing_name.created_at
        else:
            target_doc_id = doc_id
            status = "indexed"
            created_at = now

        self.documents[target_doc_id] = DocumentRecord(
            doc_id=target_doc_id,
            filename=filename,
            content_hash=content_hash,
            content_type=content_type,
            chunk_count=len(chunks),
            created_at=created_at,
            updated_at=now,
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            updated_chunk = ChunkData(
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page=chunk.page,
                section=chunk.section,
                metadata={**chunk.metadata, "doc_id": target_doc_id},
            )
            self.chunks.append(
                _StoredChunk(
                    doc_id=target_doc_id,
                    source=filename,
                    chunk=updated_chunk,
                    embedding=embedding,
                )
            )

        return UpsertResult(
            doc_id=target_doc_id,
            filename=filename,
            chunks_indexed=len(chunks),
            content_hash=content_hash,
            status=status,
        )

    def search_similar(
        self,
        query_embedding: list[float],
        top_k: int,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        scored: list[RetrievedChunk] = []
        for item in self.chunks:
            score = _cosine_similarity(query_embedding, item.embedding)
            if score >= min_score:
                scored.append(
                    RetrievedChunk(
                        doc_id=item.doc_id,
                        source=item.source,
                        page=item.chunk.page,
                        section=item.chunk.section,
                        chunk_index=item.chunk.chunk_index,
                        score=max(0.0, min(1.0, score)),
                        content=item.chunk.content,
                    )
                )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def list_documents(self) -> list[DocumentRecord]:
        return sorted(
            self.documents.values(),
            key=lambda record: (record.updated_at, record.filename),
            reverse=True,
        )

    def delete_document(self, doc_id: str) -> int | None:
        record = self.documents.pop(doc_id, None)
        if record is None:
            return None
        self.chunks = [item for item in self.chunks if item.doc_id != doc_id]
        return record.chunk_count


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(
        rag_api_key=SecretStr("test-secret-token"),
        google_api_key=SecretStr("fake-google-key"),
        embedding_dimensions=64,
        chunk_size=300,
        chunk_overlap=50,
        max_upload_mb=1,
        min_similarity_score=0.1,
        log_level="WARNING",
    )


@pytest.fixture()
def fake_store() -> InMemoryVectorStore:
    return InMemoryVectorStore()


@pytest.fixture()
def fake_embeddings() -> DeterministicFakeEmbeddings:
    return DeterministicFakeEmbeddings(dimensions=64)


@pytest.fixture()
def scripted_chat_model() -> ScriptedChatModel:
    return ScriptedChatModel()


@pytest.fixture()
def client(
    test_settings: Settings,
    fake_store: InMemoryVectorStore,
    fake_embeddings: DeterministicFakeEmbeddings,
    scripted_chat_model: ScriptedChatModel,
) -> Iterator[TestClient]:
    bundle = ProviderBundle(
        provider_name="gemini",
        chat_model=scripted_chat_model,
        embeddings=fake_embeddings,
    )
    app = create_app(
        settings=test_settings,
        vector_store=fake_store,
        provider_bundle=bundle,
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def auth_headers() -> dict[str, str]:
    return {"Authorization": "Bearer test-secret-token"}

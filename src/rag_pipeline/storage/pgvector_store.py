"""PostgreSQL + pgvector storage backend using native psycopg v3 connection pooling."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from rag_pipeline.models import ChunkData, DocumentRecord, RetrievedChunk, UpsertResult

logger = logging.getLogger(__name__)


def _configure_connection(conn: psycopg.Connection[Any]) -> None:
    """Register pgvector adapters on each pooled psycopg connection."""
    register_vector(conn)


class PgVectorStore:
    """Normalized PostgreSQL + pgvector store with HNSW cosine similarity indexing."""

    def __init__(
        self,
        dsn: str,
        embedding_dimensions: int,
        min_pool_size: int = 1,
        max_pool_size: int = 10,
    ) -> None:
        if embedding_dimensions <= 0:
            raise ValueError("embedding_dimensions must be a positive integer.")
        self._dsn = dsn
        self._embedding_dimensions = embedding_dimensions
        self._min_pool_size = min_pool_size
        self._max_pool_size = max_pool_size
        self._pool: ConnectionPool | None = None

    def initialize(self) -> None:
        """Enable pgvector, open the connection pool, and ensure schema & HNSW index exist."""
        # Enable the extension before opening the pool so register_vector can resolve the
        # `vector` type OID on the very first pooled connection against a fresh database.
        with psycopg.connect(self._dsn, autocommit=True) as bootstrap_conn:
            bootstrap_conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        self._pool = ConnectionPool(
            conninfo=self._dsn,
            min_size=self._min_pool_size,
            max_size=self._max_pool_size,
            configure=_configure_connection,
            check=ConnectionPool.check_connection,
            open=True,
        )

        dim_literal = sql.SQL(str(self._embedding_dimensions))
        create_chunks_table = sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS document_chunks (
                id BIGSERIAL PRIMARY KEY,
                doc_id UUID NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                page INTEGER,
                section TEXT,
                content TEXT NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                embedding vector({dim}) NOT NULL,
                UNIQUE (doc_id, chunk_index)
            );
            """
        ).format(dim=dim_literal)

        with self._require_pool().connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        doc_id UUID PRIMARY KEY,
                        filename TEXT NOT NULL UNIQUE,
                        content_hash TEXT NOT NULL,
                        content_type TEXT NOT NULL,
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_documents_content_hash
                        ON documents (content_hash);
                    """
                )
                cur.execute(create_chunks_table)
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
                        ON document_chunks USING hnsw (embedding vector_cosine_ops);
                    """
                )
            conn.commit()

        logger.info(
            "pgvector schema initialized",
            extra={"embedding_dimensions": self._embedding_dimensions},
        )

    def close(self) -> None:
        """Close the underlying connection pool."""
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def health_check(self) -> bool:
        """Verify PostgreSQL connectivity with a lightweight probe query."""
        if self._pool is None:
            return False
        try:
            with self._pool.connection(timeout=3.0) as conn, conn.cursor() as cur:
                cur.execute("SELECT 1;")
                row = cur.fetchone()
                return bool(row and row[0] == 1)
        except Exception:
            logger.exception("Database readiness check failed")
            return False

    def find_by_content_hash(self, content_hash: str) -> DocumentRecord | None:
        """Look up an existing document by its SHA-256 content hash."""
        with self._require_pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT
                    doc_id::text AS doc_id,
                    filename,
                    content_hash,
                    content_type,
                    chunk_count,
                    created_at,
                    updated_at
                FROM documents
                WHERE content_hash = %s
                LIMIT 1;
                """,
                (content_hash,),
            )
            row = cur.fetchone()
            return DocumentRecord(**row) if row else None

    def find_by_filename(self, filename: str) -> DocumentRecord | None:
        """Look up an existing document by its source filename."""
        with self._require_pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT
                    doc_id::text AS doc_id,
                    filename,
                    content_hash,
                    content_type,
                    chunk_count,
                    created_at,
                    updated_at
                FROM documents
                WHERE filename = %s
                LIMIT 1;
                """,
                (filename,),
            )
            row = cur.fetchone()
            return DocumentRecord(**row) if row else None

    def upsert_document(
        self,
        doc_id: str,
        filename: str,
        content_hash: str,
        content_type: str,
        chunks: list[ChunkData],
        embeddings: list[list[float]],
    ) -> UpsertResult:
        """Atomically insert a new document or replace an existing document with the same name."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")

        with self._require_pool().connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    SELECT doc_id::text AS doc_id, filename, chunk_count
                    FROM documents
                    WHERE content_hash = %s
                    LIMIT 1;
                    """,
                    (content_hash,),
                )
                duplicate_row = cur.fetchone()
                if duplicate_row is not None:
                    return UpsertResult(
                        doc_id=duplicate_row["doc_id"],
                        filename=duplicate_row["filename"],
                        chunks_indexed=duplicate_row["chunk_count"],
                        content_hash=content_hash,
                        status="duplicate",
                    )

                cur.execute(
                    "SELECT doc_id::text AS doc_id FROM documents WHERE filename = %s FOR UPDATE;",
                    (filename,),
                )
                existing_name_row = cur.fetchone()

                if existing_name_row is not None:
                    target_doc_id = existing_name_row["doc_id"]
                    status = "replaced"
                    cur.execute("DELETE FROM document_chunks WHERE doc_id = %s;", (target_doc_id,))
                    cur.execute(
                        """
                        UPDATE documents
                        SET content_hash = %s,
                            content_type = %s,
                            chunk_count = %s,
                            updated_at = NOW()
                        WHERE doc_id = %s;
                        """,
                        (content_hash, content_type, len(chunks), target_doc_id),
                    )
                else:
                    target_doc_id = doc_id
                    status = "indexed"
                    cur.execute(
                        """
                        INSERT INTO documents (
                            doc_id, filename, content_hash, content_type, chunk_count
                        )
                        VALUES (%s, %s, %s, %s, %s);
                        """,
                        (target_doc_id, filename, content_hash, content_type, len(chunks)),
                    )

                rows = [
                    (
                        target_doc_id,
                        chunk.chunk_index,
                        chunk.page,
                        chunk.section,
                        chunk.content,
                        Jsonb({**chunk.metadata, "doc_id": target_doc_id}),
                        embedding,
                    )
                    for chunk, embedding in zip(chunks, embeddings, strict=True)
                ]
                cur.executemany(
                    """
                    INSERT INTO document_chunks (
                        doc_id, chunk_index, page, section, content, metadata, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s);
                    """,
                    rows,
                )
            conn.commit()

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
        """Search pgvector by cosine similarity and return the top-k matching chunks."""
        with self._require_pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT
                    d.doc_id::text AS doc_id,
                    d.filename AS source,
                    c.page,
                    c.section,
                    c.chunk_index,
                    1 - (c.embedding <=> %s::vector) AS score,
                    c.content
                FROM document_chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE 1 - (c.embedding <=> %s::vector) >= %s
                ORDER BY c.embedding <=> %s::vector ASC
                LIMIT %s;
                """,
                (query_embedding, query_embedding, min_score, query_embedding, top_k),
            )
            rows = cur.fetchall()

        return [
            RetrievedChunk(
                doc_id=row["doc_id"],
                source=row["source"],
                page=row["page"],
                section=row["section"],
                chunk_index=row["chunk_index"],
                score=max(0.0, min(1.0, float(row["score"]))),
                content=row["content"],
            )
            for row in rows
        ]

    def list_documents(self) -> list[DocumentRecord]:
        """Return all stored documents ordered by most recently updated."""
        with self._require_pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT
                    doc_id::text AS doc_id,
                    filename,
                    content_hash,
                    content_type,
                    chunk_count,
                    created_at,
                    updated_at
                FROM documents
                ORDER BY updated_at DESC, filename ASC;
                """
            )
            rows = cur.fetchall()
        return [DocumentRecord(**row) for row in rows]

    def delete_document(self, doc_id: str) -> int | None:
        """Delete a document (cascading to its chunks) and return chunks deleted, or None."""
        try:
            normalized_id = str(UUID(doc_id))
        except ValueError:
            return None

        with self._require_pool().connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM documents WHERE doc_id = %s RETURNING chunk_count;",
                    (normalized_id,),
                )
                row = cur.fetchone()
            conn.commit()
            return int(row[0]) if row is not None else None

    def _require_pool(self) -> ConnectionPool:
        if self._pool is None:
            raise RuntimeError("PgVectorStore has not been initialized.")
        return self._pool

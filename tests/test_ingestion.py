"""Tests for upload validation, chunking, metadata extraction, and deduplication."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from tests.conftest import (
    DeterministicFakeEmbeddings,
    InMemoryVectorStore,
    build_minimal_pdf,
)


def test_ingest_markdown_preserves_section_breadcrumbs_and_ignores_code_fences(
    client: TestClient,
    auth_headers: dict[str, str],
    fake_store: InMemoryVectorStore,
) -> None:
    markdown = (
        b"# Incident Runbook\n\n"
        b"## Escalation Policy\n"
        b"P1 incidents require acknowledgement within 15 minutes.\n\n"
        b"```bash\n"
        b"# This shell comment is not a Markdown heading\n"
        b"echo ok\n"
        b"```\n\n"
        b"### Executive Escalation\n"
        b"Notify VP of Engineering after 60 minutes without mitigation.\n"
    )

    response = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("runbook.md", markdown, "text/markdown")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "indexed"
    assert body["filename"] == "runbook.md"
    assert body["chunks_indexed"] >= 2

    sections = [item.chunk.section for item in fake_store.chunks]
    assert "Incident Runbook > Escalation Policy" in sections
    assert "Incident Runbook > Escalation Policy > Executive Escalation" in sections
    assert all("shell comment" not in (section or "") for section in sections)
    assert all(item.chunk.page is None for item in fake_store.chunks)
    assert all(item.chunk.metadata["source"] == "runbook.md" for item in fake_store.chunks)
    assert all(
        item.chunk.metadata["content_hash"] == body["content_hash"] for item in fake_store.chunks
    )


def test_ingest_pdf_preserves_page_numbers_and_parses_sample_pdf(
    client: TestClient,
    auth_headers: dict[str, str],
    fake_store: InMemoryVectorStore,
) -> None:
    pdf_bytes = build_minimal_pdf(
        [
            "Page one covers CAB approval thresholds for normal production changes.",
            "Page two covers automated canary rollout and 5xx rollback triggers.",
        ]
    )

    response = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("synthetic.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json()["chunks_indexed"] >= 2
    pages_seen = {item.chunk.page for item in fake_store.chunks}
    assert pages_seen == {1, 2}

    sample_pdf = (
        Path(__file__).resolve().parents[1]
        / "sample_docs"
        / "change_management_deployment_checklist.pdf"
    )
    sample_response = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": (sample_pdf.name, sample_pdf.read_bytes(), "application/pdf")},
    )
    assert sample_response.status_code == 200
    sample_doc_id = sample_response.json()["doc_id"]
    sample_pages = {item.chunk.page for item in fake_store.chunks if item.doc_id == sample_doc_id}
    assert sample_pages == {1, 2}


def test_ingest_deduplicates_identical_upload_without_reembedding(
    client: TestClient,
    auth_headers: dict[str, str],
    fake_embeddings: DeterministicFakeEmbeddings,
    fake_store: InMemoryVectorStore,
) -> None:
    payload = b"Daily incremental snapshots are retained for 30 days."

    first = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("backup.txt", payload, "text/plain")},
    )
    assert first.status_code == 200
    assert first.json()["status"] == "indexed"
    assert fake_embeddings.embed_documents_calls == 1
    initial_chunk_count = len(fake_store.chunks)

    second = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("backup.txt", payload, "text/plain")},
    )
    assert second.status_code == 200
    assert second.json()["status"] == "duplicate"
    assert second.json()["doc_id"] == first.json()["doc_id"]
    assert fake_embeddings.embed_documents_calls == 1
    assert len(fake_store.chunks) == initial_chunk_count


def test_ingest_replaces_existing_document_when_same_filename_updated(
    client: TestClient,
    auth_headers: dict[str, str],
    fake_store: InMemoryVectorStore,
) -> None:
    first = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("policy.txt", b"Old policy: rotate keys every 180 days.", "text/plain")},
    )
    assert first.status_code == 200
    original_id = first.json()["doc_id"]

    second = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("policy.txt", b"Updated policy: rotate keys every 90 days.", "text/plain")},
    )
    assert second.status_code == 200
    assert second.json()["status"] == "replaced"
    assert second.json()["doc_id"] == original_id
    assert len(fake_store.documents) == 1
    assert len(fake_store.chunks) == 1
    assert "90 days" in fake_store.chunks[0].chunk.content
    assert "180 days" not in fake_store.chunks[0].chunk.content


def test_ingest_validates_extension_size_empty_and_corrupt_pdf(
    client: TestClient,
    auth_headers: dict[str, str],
) -> None:
    bad_ext = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("script.exe", b"binary", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    empty_file = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty_file.status_code == 400

    oversized = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("huge.txt", b"a" * (1024 * 1024 + 10), "text/plain")},
    )
    assert oversized.status_code == 413

    corrupt_pdf = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("broken.pdf", b"not actually a pdf", "application/pdf")},
    )
    assert corrupt_pdf.status_code == 400


def test_ingest_sanitizes_path_traversal_filename(
    client: TestClient,
    auth_headers: dict[str, str],
) -> None:
    response = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("../../secrets/notes.txt", b"Safe operational note.", "text/plain")},
    )

    assert response.status_code == 200
    assert response.json()["filename"] == "notes.txt"

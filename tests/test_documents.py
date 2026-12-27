"""Tests for GET /documents listing and DELETE /documents/{doc_id} removal."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import InMemoryVectorStore


def test_list_and_delete_documents_lifecycle(
    client: TestClient,
    auth_headers: dict[str, str],
    fake_store: InMemoryVectorStore,
) -> None:
    empty_list = client.get("/documents", headers=auth_headers)
    assert empty_list.status_code == 200
    assert empty_list.json() == {"documents": [], "total": 0}

    first = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("doc_a.txt", b"Alpha operational procedure.", "text/plain")},
    )
    second = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("doc_b.txt", b"Beta compliance schedule.", "text/plain")},
    )
    assert first.status_code == 200
    assert second.status_code == 200

    listed = client.get("/documents", headers=auth_headers)
    assert listed.status_code == 200
    body = listed.json()
    assert body["total"] == 2
    filenames = {doc["filename"] for doc in body["documents"]}
    assert filenames == {"doc_a.txt", "doc_b.txt"}
    assert all(doc["chunk_count"] == 1 for doc in body["documents"])

    doc_a_id = first.json()["doc_id"]
    deleted = client.delete(f"/documents/{doc_a_id}", headers=auth_headers)
    assert deleted.status_code == 200
    assert deleted.json() == {
        "doc_id": doc_a_id,
        "status": "deleted",
        "chunks_deleted": 1,
    }
    assert all(item.doc_id != doc_a_id for item in fake_store.chunks)

    remaining = client.get("/documents", headers=auth_headers)
    assert remaining.status_code == 200
    assert remaining.json()["total"] == 1
    assert remaining.json()["documents"][0]["filename"] == "doc_b.txt"

    repeat_delete = client.delete(f"/documents/{doc_a_id}", headers=auth_headers)
    assert repeat_delete.status_code == 404


def test_delete_unknown_document_returns_404(
    client: TestClient,
    auth_headers: dict[str, str],
) -> None:
    response = client.delete(
        "/documents/00000000-0000-0000-0000-000000000999",
        headers=auth_headers,
    )
    assert response.status_code == 404

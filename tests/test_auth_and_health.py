"""Tests for unauthenticated /health readiness checks and Bearer auth enforcement."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import InMemoryVectorStore


def test_health_returns_200_without_auth(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


def test_health_returns_503_when_database_unreachable(
    client: TestClient,
    fake_store: InMemoryVectorStore,
) -> None:
    fake_store.healthy = False

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "degraded", "database": "unavailable"}


def test_protected_endpoints_reject_missing_token(client: TestClient) -> None:
    endpoints = [
        ("GET", "/documents", {}),
        ("POST", "/query", {"json": {"question": "What is P1 MTTA?"}}),
        ("DELETE", "/documents/00000000-0000-0000-0000-000000000001", {}),
        (
            "POST",
            "/ingest",
            {"files": {"file": ("notes.txt", b"hello world", "text/plain")}},
        ),
    ]

    for method, path, kwargs in endpoints:
        response = client.request(method, path, **kwargs)
        assert response.status_code == 401
        assert response.headers.get("www-authenticate") == "Bearer"


def test_protected_endpoints_reject_wrong_token_and_scheme(client: TestClient) -> None:
    bad_headers = [
        {"Authorization": "Bearer wrong-token"},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Bearer"},
    ]

    for headers in bad_headers:
        response = client.get("/documents", headers=headers)
        assert response.status_code == 401
        assert response.headers.get("www-authenticate") == "Bearer"

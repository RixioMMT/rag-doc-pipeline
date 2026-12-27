"""Tests for POST /query retrieval, citation formatting, and ungrounded refusal handling."""

from __future__ import annotations

from fastapi.testclient import TestClient

from rag_pipeline.services.rag import UNGROUNDED_ANSWER
from tests.conftest import ScriptedChatModel


def test_query_returns_grounded_answer_and_formatted_citations(
    client: TestClient,
    auth_headers: dict[str, str],
    scripted_chat_model: ScriptedChatModel,
) -> None:
    content = (
        b"# Incident Response Runbook\n\n"
        b"## P1 Critical Outage\n"
        b"P1 incidents require initial acknowledgement (MTTA) within 15 minutes and "
        b"target recovery (MTTR) within 4 hours.\n"
    )
    ingest = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("incident_runbook.md", content, "text/markdown")},
    )
    assert ingest.status_code == 200
    doc_id = ingest.json()["doc_id"]

    scripted_chat_model.response_text = (
        "P1 incidents require acknowledgement within 15 minutes and recovery within 4 hours."
    )

    response = client.post(
        "/query",
        headers=auth_headers,
        json={"question": "What is the P1 acknowledgement MTTA target?", "top_k": 3},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert "15 minutes" in body["answer"]
    assert len(body["citations"]) == 1

    citation = body["citations"][0]
    assert citation["doc_id"] == doc_id
    assert citation["source"] == "incident_runbook.md"
    assert citation["page"] is None
    assert citation["section"] == "Incident Response Runbook > P1 Critical Outage"
    assert citation["chunk_index"] == 0
    assert 0.0 <= citation["score"] <= 1.0
    assert "15 minutes" in citation["excerpt"]

    # Confirm the LCEL chain actually injected the retrieved context into the chat prompt.
    assert len(scripted_chat_model.invocations) == 1
    rendered_human = str(scripted_chat_model.invocations[0][-1].content)
    assert "incident_runbook.md" in rendered_human
    assert "15 minutes" in rendered_human


def test_query_handles_ungrounded_model_refusal_cleanly(
    client: TestClient,
    auth_headers: dict[str, str],
    scripted_chat_model: ScriptedChatModel,
) -> None:
    ingest = client.post(
        "/ingest",
        headers=auth_headers,
        files={
            "file": (
                "backup_sop.txt",
                b"Tier-0 PostgreSQL databases have an RPO of 15 minutes and RTO of 60 minutes.",
                "text/plain",
            )
        },
    )
    assert ingest.status_code == 200

    scripted_chat_model.response_text = UNGROUNDED_ANSWER

    response = client.post(
        "/query",
        headers=auth_headers,
        json={"question": "What is the PostgreSQL RPO and office coffee budget?", "top_k": 4},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is False
    assert body["citations"] == []
    assert "do not contain enough information" in body["answer"].lower()


def test_query_short_circuits_when_no_relevant_chunks_exist(
    client: TestClient,
    auth_headers: dict[str, str],
    scripted_chat_model: ScriptedChatModel,
) -> None:
    response = client.post(
        "/query",
        headers=auth_headers,
        json={"question": "What is the quarterly restore drill policy?", "top_k": 4},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is False
    assert body["citations"] == []
    assert body["answer"] == UNGROUNDED_ANSWER
    assert len(scripted_chat_model.invocations) == 0


def test_query_validates_request_schema(
    client: TestClient,
    auth_headers: dict[str, str],
) -> None:
    blank = client.post(
        "/query",
        headers=auth_headers,
        json={"question": "   ", "top_k": 4},
    )
    assert blank.status_code == 422

    too_high_k = client.post(
        "/query",
        headers=auth_headers,
        json={"question": "What is RTO?", "top_k": 11},
    )
    assert too_high_k.status_code == 422

    too_low_k = client.post(
        "/query",
        headers=auth_headers,
        json={"question": "What is RTO?", "top_k": 0},
    )
    assert too_low_k.status_code == 422

# rag-doc-pipeline

Production-ready, Dockerized enterprise **Retrieval-Augmented Generation (RAG)** document Q&A API built with **FastAPI**, **LangChain LCEL**, **Google Gemini (`langchain-google-genai` v4)**, and **PostgreSQL + `pgvector`** (`psycopg` v3).

Designed as a clean, non-deprecated, interview-ready backend service featuring strict document grounding, structured source citations, atomic deduplication, constant-time Bearer token security, and a 100% offline automated test suite.

## Key Features

- **Modern Non-Deprecated Stack:** Python 3.12, FastAPI (with `lifespan`), Pydantic v2, modern LangChain LCEL (`RunnablePassthrough | ChatPromptTemplate | BaseChatModel`), `langchain-google-genai` v4 (`google-genai` SDK), and native `psycopg` v3 connection pooling with `pgvector` HNSW cosine indexing.
- **Single-Key Gemini Defaults + Pluggable Provider Factory:** Uses `LLM_PROVIDER=gemini` with a single `GOOGLE_API_KEY` powering both `gemini-3.5-flash-lite` (chat, overridable via `GEMINI_CHAT_MODEL` to higher-capacity models such as `gemini-3.7-flash` or `gemini-3.8-flash`) and `gemini-embedding-001` (embeddings, MRL-configured to `768` dimensions for fast HNSW indexing). Swapping in another provider (e.g., OpenAI or Ollama) only requires registering a builder in `src/rag_pipeline/providers/factory.py`.
- **Metadata-Preserving Ingestion & Deduplication:** Parses `.pdf`, `.md`, and `.txt` files while preserving `doc_id`, `source`, PDF `page`, Markdown heading `section` breadcrumbs, `chunk_index`, and SHA-256 `content_hash`. Identical re-uploads short-circuit cleanly (`status: "duplicate"`); updated versions of an existing filename atomically replace prior chunks (`status: "replaced"`).
- **Grounded Q&A with Citations:** Prompts the model to answer strictly from retrieved context and flags ungrounded queries (`"grounded": false`, `"citations": []`) instead of hallucinating.
- **Container & API Security:** Non-root `appuser` slim Docker image, constant-time Bearer authentication (`hmac.compare_digest`), streaming upload size enforcement (`413 Content Too Large`), extension/filename sanitization, structured JSON logging, and sanitized error responses.

## Architecture

```mermaid
flowchart LR
    Client["Client / Curl / MCP Tool"] -->|Bearer Auth + HTTP| API["FastAPI API Service"]
    API -->|Upload .pdf / .md / .txt| Ingest["Ingestion Service<br/>(pypdf + Markdown Parser + RecursiveCharacterTextSplitter)"]
    API -->|POST /query| LCEL["LangChain LCEL RAG Chain<br/>(Prompt | ChatModel | Grounding Check)"]
    Ingest -->|Embed Chunks| Gemini["Google Gemini API<br/>(gemini-embedding-001 & gemini-3.5-flash-lite)"]
    LCEL -->|Embed Query & Generate| Gemini
    Ingest -->|Atomic Upsert + SHA-256 Dedup| DB[("PostgreSQL 16 + pgvector<br/>(documents & document_chunks + HNSW)")]
    LCEL -->|Cosine Similarity Search| DB
```

## API Endpoints

| Method | Path | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | None | Readiness check verifying API & PostgreSQL connectivity (`200` or `503`). |
| `POST` | `/ingest` | Bearer | Upload `.pdf`, `.md`, or `.txt` (`multipart/form-data`), chunk, embed, and deduplicate/upsert. |
| `POST` | `/query` | Bearer | Retrieve top-k (`1..10`, default `4`) chunks and return grounded answer + citations. |
| `GET` | `/documents` | Bearer | List all ingested documents with metadata and chunk counts. |
| `DELETE` | `/documents/{doc_id}` | Bearer | Delete a document and cascade-delete all of its chunks (`404` if missing). |

## Quickstart (Docker Compose)

### 1. Configure Environment Variables

Copy `.env.example` to `.env` and set your `RAG_API_KEY`, `GOOGLE_API_KEY`, and `POSTGRES_PASSWORD`:

**macOS / Linux (bash):**
```bash
cp .env.example .env
```

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

Edit `.env` and populate at minimum:
- `RAG_API_KEY` — any strong random string (used in `Authorization: Bearer <token>`).
- `GOOGLE_API_KEY` — your Google AI Studio API key from [aistudio.google.com](https://aistudio.google.com/apikey).
- `POSTGRES_PASSWORD` — password for the local PostgreSQL container.

### 2. Start PostgreSQL (`pgvector`) and the FastAPI Service

```bash
docker compose up --build -d
```

Wait until both containers report `healthy`:
```bash
docker compose ps
```

### 3. Test the Pipeline with Included Sample Docs

Three sanitized enterprise operations documents are included in `sample_docs/`:
- `sample_docs/incident_response_sla_runbook.md`
- `sample_docs/cloud_backup_access_compliance_sop.md`
- `sample_docs/change_management_deployment_checklist.pdf`

#### Bash / `curl` Examples

```bash
export RAG_API_KEY="your-rag-api-key-from-env"

# 1. Health check (unauthenticated)
curl -s http://localhost:8000/health

# 2. Ingest sample documents (Markdown + PDF)
curl -s -X POST http://localhost:8000/ingest \
  -H "Authorization: Bearer $RAG_API_KEY" \
  -F "file=@sample_docs/incident_response_sla_runbook.md"

curl -s -X POST http://localhost:8000/ingest \
  -H "Authorization: Bearer $RAG_API_KEY" \
  -F "file=@sample_docs/cloud_backup_access_compliance_sop.md"

curl -s -X POST http://localhost:8000/ingest \
  -H "Authorization: Bearer $RAG_API_KEY" \
  -F "file=@sample_docs/change_management_deployment_checklist.pdf"

# 3. Ask a grounded question
curl -s -X POST http://localhost:8000/query \
  -H "Authorization: Bearer $RAG_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the P1 incident MTTA target and when is a postmortem required?", "top_k": 4}'

# 4. Ask an out-of-scope question (verifies ungrounded refusal)
curl -s -X POST http://localhost:8000/query \
  -H "Authorization: Bearer $RAG_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the company travel meal reimbursement limit?", "top_k": 4}'

# 5. List ingested documents
curl -s http://localhost:8000/documents \
  -H "Authorization: Bearer $RAG_API_KEY"

# 6. Delete a document by doc_id
curl -s -X DELETE "http://localhost:8000/documents/<doc_id>" \
  -H "Authorization: Bearer $RAG_API_KEY"
```

#### Windows PowerShell Examples

```powershell
$Token = "your-rag-api-key-from-env"
$Headers = @{ Authorization = "Bearer $Token" }

# 1. Health check (unauthenticated)
Invoke-RestMethod -Uri "http://localhost:8000/health"

# 2. Ingest sample documents (curl.exe handles multipart uploads cleanly on Windows PowerShell 5.1+)
curl.exe -s -X POST "http://localhost:8000/ingest" `
  -H "Authorization: Bearer $Token" `
  -F "file=@sample_docs/incident_response_sla_runbook.md"

curl.exe -s -X POST "http://localhost:8000/ingest" `
  -H "Authorization: Bearer $Token" `
  -F "file=@sample_docs/cloud_backup_access_compliance_sop.md"

curl.exe -s -X POST "http://localhost:8000/ingest" `
  -H "Authorization: Bearer $Token" `
  -F "file=@sample_docs/change_management_deployment_checklist.pdf"

# 3. Ask a grounded question
$Body = @{ question = "What are the canary rollout stages and automated rollback triggers?"; top_k = 4 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/query" `
  -Headers $Headers -ContentType "application/json" -Body $Body | ConvertTo-Json -Depth 6

# 4. List ingested documents
Invoke-RestMethod -Uri "http://localhost:8000/documents" -Headers $Headers | ConvertTo-Json -Depth 5

# 5. Delete a document by doc_id
Invoke-RestMethod -Method Delete -Uri "http://localhost:8000/documents/<doc_id>" -Headers $Headers
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

## Environment Variable Reference

| Variable | Default | Required | Description |
| :--- | :--- | :---: | :--- |
| `RAG_API_KEY` | — | Yes | Shared Bearer token required on all protected endpoints. |
| `LLM_PROVIDER` | `gemini` | No | Provider key resolved by the provider factory. |
| `GOOGLE_API_KEY` | — | Yes* | Google AI Studio key used for Gemini chat & embeddings (*required when `LLM_PROVIDER=gemini`). |
| `GEMINI_CHAT_MODEL` | `gemini-3.5-flash-lite` | No | Active Gemini chat model identifier (override with e.g. `gemini-3.7-flash` or `gemini-3.8-flash` for higher capacity). |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | No | Active Gemini embedding model identifier. |
| `EMBEDDING_DIMENSIONS` | `768` | No | Output vector size (`64..2000`; `768` fits well under pgvector's 2000-dim HNSW index cap). |
| `LLM_TEMPERATURE` | `0.0` | No | Generation temperature (`0.0..2.0`). |
| `LLM_TIMEOUT_SECONDS` | `30` | No | Per-request upstream LLM timeout in seconds (`>0..300`). |
| `LLM_MAX_RETRIES` | `2` | No | Maximum upstream LLM retries on transient 503/429 errors (`0..6`). |
| `POSTGRES_USER` | `rag_user` | No | PostgreSQL username. |
| `POSTGRES_PASSWORD` | `change-me-db-password` | Yes | PostgreSQL password. |
| `POSTGRES_DB` | `rag_db` | No | PostgreSQL database name. |
| `POSTGRES_HOST` | `db` | No | PostgreSQL hostname (`db` inside Docker Compose). |
| `POSTGRES_PORT` | `5432` | No | PostgreSQL port. |
| `DATABASE_URL` | *(derived)* | No | Optional explicit DSN overriding `POSTGRES_*` variables. |
| `CHUNK_SIZE` | `1000` | No | Maximum character length per chunk (`100..8000`). |
| `CHUNK_OVERLAP` | `150` | No | Character overlap between adjacent chunks (`< CHUNK_SIZE`). |
| `MAX_UPLOAD_MB` | `10` | No | Maximum upload size in megabytes (`1..100`). |
| `MIN_SIMILARITY_SCORE` | `0.25` | No | Cosine similarity floor (`0.0..1.0`) for retrieved chunks. |
| `API_PORT` | `8000` | No | Host port mapped to the FastAPI container. |
| `LOG_LEVEL` | `INFO` | No | Structured JSON log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`). |

## Local Development & Offline Tests

The `pytest` suite mocks the vector store, embeddings, and chat LLM so all tests run offline in milliseconds without a live Gemini API key or PostgreSQL instance:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -r requirements-dev.txt
pip install --no-deps -e .

ruff check src tests
pytest -v
```

You can also run the exact same checks inside Docker without a local Python installation:

```bash
docker run --rm -v "${PWD}:/app" -w /app python:3.12-slim bash -c \
  "pip install --no-cache-dir -r requirements-dev.txt && pip install --no-deps . && ruff check src tests && pytest -v"
```

## Ecosystem / MCP Integration

This repository is the companion RAG backend to [`mcp-fx-server`](https://github.com/RixioMMT/mcp-fx-server). Because `POST /query` returns deterministic JSON with explicit `grounded` status and verifiable source `citations`, an MCP server (such as `mcp-fx-server` or a dedicated ops MCP server) can wrap `POST /query` behind a thin authenticated HTTP tool (e.g., `search_ops_knowledge_base`) so AI agents can retrieve grounded runbook and compliance answers alongside live FX or infrastructure tool calls without risking ungrounded hallucinations.

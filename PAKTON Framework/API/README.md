# PAKTON API Service

The API is the production entrypoint for document sessions, document indexing, EvidenceAgent evidence, ResearchAgent research, task status, and conversation state. It is a FastAPI service backed by Celery workers, RabbitMQ, Redis, and PostgreSQL/pgvector/ParadeDB.

## Runtime architecture

```text
Client
  -> FastAPI API
       -> PostgreSQL (sessions, documents, chunks, jobs, loop state)
       -> RabbitMQ (Celery broker)
       -> Celery worker
            -> document indexing
            -> EvidenceAgent retrieval/response
            -> ResearchAgent + EvidenceAgent multi-turn workflow
       -> Redis (Celery result backend)
```

The API does not run separate Orchestrator, ResearchAgent, and EvidenceAgent containers. The packages are loaded by the API/worker runtime as needed. Orchestrator is a query facade; EvidenceAgent and ResearchAgent perform the relevant LLM work for their selected path.

See [`Docs/CURRENT_RUNTIME_ARCHITECTURE.md`](../../Docs/CURRENT_RUNTIME_ARCHITECTURE.md) for the endpoint-level source of truth.

## Core endpoints

| Endpoint | Runtime behavior |
|---|---|
| `POST /sessions` | Create a document/query session |
| `POST /index/document/` | Upload and asynchronously index PDF/DOCX/TXT |
| `POST /evidence/` | EvidenceAgent single-pass retrieval and response |
| `POST /evidence/direct/` | Full-document response without retrieval |
| `POST /research/` | ResearchAgent multi-turn workflow with EvidenceAgent callback |
| `POST /query/sse` | Orchestrator facade; loop or EvidenceAgent fallback |
| `POST /query/stream_steps/sse` | Orchestrator facade with intermediate workflow events |
| `GET /task_status/{task_id}` | Poll Celery/API job status |
| `/conversations...` | Conversation metadata and loop-state access |
| `GET /health` | Service health |

All document-scoped requests require a valid `session_id`. EvidenceAgent and ResearchAgent requests also require at least one ready document in that session.

## Example lifecycle

### 1. Create a session

```bash
curl -X POST http://localhost:5001/sessions
```

Save the returned `data.session_id`.

### 2. Upload a document

```bash
curl -X POST http://localhost:5001/index/document/ \
  -F 'metadata={"session_id":"session-...","title":"NDA"}' \
  -F 'file=@contract.pdf'
```

Poll the returned task ID until indexing succeeds.

### 3. Run EvidenceAgent-only research

```bash
curl -X POST http://localhost:5001/evidence/ \
  -H 'Content-Type: application/json' \
  -d '{
    "session_id": "session-...",
    "query": "What restrictions apply to disclosure?",
    "instructions": "Use only the contract",
    "agent_config": {"response_mode": "legal_rag"},
    "search_config": {"mode": "hybrid", "top_k": 16, "return_chunks": true}
  }'
```

`search_config` accepts only `mode` (`vector`, `bm25`, or `hybrid`), `top_k`, and `return_chunks`. The response mode is `legal_rag` or `contractnli_classification`.

### 4. Run multi-turn ResearchAgent research

```bash
curl -X POST http://localhost:5001/research/ \
  -H 'Content-Type: application/json' \
  -d '{
    "session_id": "session-...",
    "userQuery": "Analyze the disclosure restrictions",
    "userContext": "NDA review",
    "userInstructions": "Identify exceptions",
    "max_num_turns": 3,
    "search_config": {"mode": "hybrid", "top_k": 16}
  }'
```

The worker creates a ResearchAgent and a EvidenceAgent callback. The ResearchAgent generates questions; each question triggers one EvidenceAgent search.

## Document processing

The canonical indexing task is:

```text
POST /index/document/
  -> StoredDocument + DocumentProcessingJob
  -> Celery async_index_document
  -> API.core.documents.parse_and_chunk
  -> Docling V2 + normalization + structural chunking
  -> BGE-M3 embedding
  -> StoredChunk persistence
```

Supported upload formats are `.pdf`, `.docx`, and `.txt`. The canonical chunker uses 500-character chunks with 100-character overlap. The LLM structural-review branch in `API/core/lextrace_documents/structural.py` is not wired into this upload path.

## Configuration

Runtime configuration is supplied through environment files and the mounted deployment YAML files. Important variables include:

```text
DATABASE_URL
BGE_M3_REVISION
BGE_DEVICE
DEEPSEEK_API_KEY
CELERY_BROKER_URL
CELERY_RESULT_BACKEND
DOCUMENT_ROOT
```

The API entrypoint waits for PostgreSQL and runs `alembic upgrade head` before starting. The development compose file provides API, worker, frontend, PostgreSQL, RabbitMQ, and Redis.

## Authentication

Authentication is controlled by `ENABLE_AUTHENTICATION`. When enabled, send a Supabase JWT in the `Authorization: Bearer ...` header. When disabled, the service accepts anonymous development requests; session validation still applies to document-scoped operations.

## Runtime boundary

The API/worker path uses plain-Python orchestration. It does not require or start a LangGraph server. Historical component README sections, paper diagrams, and old examples may describe different architecture and should not be used as current API documentation.

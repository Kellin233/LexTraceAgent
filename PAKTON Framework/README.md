# PAKTON Framework

This directory contains the runtime framework for contract analysis. The current production implementation is a FastAPI/Celery service backed by PostgreSQL, pgvector/ParadeDB retrieval, RabbitMQ, Redis, and the v0.2 web frontend.

For the authoritative runtime map, see [`Docs/CURRENT_RUNTIME_ARCHITECTURE.md`](../Docs/CURRENT_RUNTIME_ARCHITECTURE.md).

## Runtime components

### API

`API/` exposes sessions, document upload, EvidenceAgent evidence, direct full-document evidence, ResearchAgent multi-turn research, SSE query workflows, task status, and conversation-state endpoints. Long-running indexing and research operations are dispatched to Celery workers.

### Orchestrator

`Orchestrator/` is the query facade used by the SSE query endpoints. It resolves whether a request uses a single EvidenceAgent call or a multi-turn ResearchAgent–EvidenceAgent workflow, and adapts workflow events to the API. It is not currently an independent LLM conversation agent.

### ResearchAgent

`ResearchAgent/` is a plain-Python multi-turn controller. When an EvidenceAgent callback is supplied, it generates a first question, receives EvidenceAgent evidence, updates and refines a report, generates follow-up questions, and finally produces a summary and conclusion. The development configuration uses three turns; the runtime enforces a maximum of five.

### EvidenceAgent

`EvidenceAgent/` is the retrieval and response component. Its runtime pipeline is:

```text
query extraction / Tool Calling (up to three queries)
  -> session-scoped PostgreSQL vector, BM25, or hybrid retrieval
  -> multi-query RRF
  -> optional BGE cross-encoder reranking
  -> response context
  -> legal_rag or contractnli_classification generation
```

The direct research mode bypasses retrieval and supplies persisted full-document context to the response generator.

### Frontend

`Frontend/v0.2/` is the current Next.js client. It creates sessions, uploads documents, polls task status, and streams query steps from `/query/stream_steps/sse`. `Frontend/v0.1/` is a legacy Streamlit client and is not the current v0.2 deployment target.

## Endpoint-to-workflow map

| Endpoint | Runtime path |
|---|---|
| `POST /index/document/` | API → Celery indexing → Docling V2 → chunking → BGE-M3 → PostgreSQL chunks |
| `POST /evidence/` | API → Celery → EvidenceAgent single-pass retrieval/response |
| `POST /evidence/direct/` | API → Celery → EvidenceAgent full-document response, no retrieval |
| `POST /research/` | API → Celery → ResearchAgent with an EvidenceAgent callback |
| `POST /query/sse` | API → Orchestrator facade → loop or EvidenceAgent fallback |
| `POST /query/stream_steps/sse` | API → Orchestrator facade → streamed loop events |

All document-scoped operations require a valid `session_id` and at least one ready document in that session.

## Runtime configuration

Development deployment mounts these component configuration files into the API and worker containers:

- `deployment/development/config.orchestrator.yaml`
- `deployment/development/config.research_agent.yaml`
- `deployment/development/config.evidence_agent.yaml`

They are runtime component configurations, not three independent agent services. The development compose file runs an API container, one Celery worker, a Next.js frontend, PostgreSQL, RabbitMQ, and Redis.

## Local development

Start the API service and worker with the API Docker Compose setup, or use the development deployment described in [`deployment/README.md`](../deployment/README.md). Set `DATABASE_URL`, `BGE_M3_REVISION`, model credentials, and the Celery broker/result-backend variables before indexing documents.

## Runtime boundary

The current API/worker path is plain Python orchestration. It does not run a LangGraph server. Historical README sections, paper diagrams, compatibility GraphBuilder modules, and old provider/retriever descriptions should not be treated as current runtime behavior.

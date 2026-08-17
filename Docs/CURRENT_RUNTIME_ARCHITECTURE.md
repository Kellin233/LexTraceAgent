# Current Runtime Architecture

> This document describes the non-evaluation runtime in the current repository. It is the source of truth for production wiring; research papers, historical diagrams, compatibility facades, and legacy examples are not runtime evidence.

## Executive summary

LexTrace is a FastAPI/Celery contract-analysis service with three logical components:

- **Orchestrator** is the query facade and workflow adapter used by the SSE query endpoints. It does not currently run an Orchestrator LLM prompt.
- **ResearchAgent** is the multi-turn question-planning and report-synthesis component. It calls an EvidenceAgent callback when a multi-turn workflow is enabled.
- **EvidenceAgent** performs session-scoped contract retrieval and context-grounded response generation.

The components are not invoked as a fixed three-agent chain for every request. The endpoint determines the path.

## Production request paths

### Document indexing

```text
POST /index/document/
  -> create Session-scoped StoredDocument and DocumentProcessingJob
  -> Celery tasks.async_index_document
  -> API.core.documents.parse_and_chunk
  -> DoclingV2Parser + DocumentNormalizer
  -> build_v2_structure + DocumentChunker (1000 chars, 200 overlap)
  -> BGE-M3 embeddings
  -> persist StoredChunk rows
```

The canonical ingest implementation is `PAKTON Framework/API/core/documents.py:16-48`, called by `API/tasks.py:129-187`. The optional LLM structural-review branch in `API/core/lextrace_documents/structural.py` is not instantiated by this path.

### EvidenceAgent-only paths

`POST /evidence/` creates a frozen `ResearchJob` and runs `EvidenceAgent.search()` in `tasks.async_evidence`. The normal path supports PostgreSQL-backed `vector`, `bm25`, and `hybrid` retrieval. `POST /evidence/direct/` runs `EvidenceAgent.answer_documents()` on persisted full-document context, optionally limited by `max_chars`; it intentionally skips retrieval.

### Multi-turn path

`POST /research/` creates a frozen `ResearchJob`. `tasks.async_research` creates one `ResearchAgent` and one reentrant `EvidenceAgent`, then passes an `evidence_callback` to the supervisor. Each supervisor round generates up to three complementary questions and executes the corresponding `EvidenceAgent.search()` calls concurrently. Results are merged in question order before report update and accumulated-evidence sufficiency evaluation. The API accepts 1–5 rounds and defaults to 3.

### Orchestrator facade paths

`POST /query/sse` and `POST /query/stream_steps/sse` instantiate the Orchestrator facade. With a valid session and loop enabled, the facade builds the same pure-Python ResearchAgent–EvidenceAgent workflow; if no loop target is available, it falls back to a single EvidenceAgent search. `stream_steps` exposes intermediate workflow events. The dedicated `/research/` worker path calls ResearchAgent and EvidenceAgent directly and does not require the Orchestrator facade.

`POST /query/celery` retains a compatibility branch: `loop_enabled=false` dispatches the legacy single-pass `process_query` task; the loop-enabled branch dispatches the ResearchAgent task.

## EvidenceAgent runtime

`EvidenceAgent.search()` performs:

```text
bounded retrieval-tool Agent (up to 3 calls)
  -> session-scoped vector, BM25, and/or hybrid retrieval
  -> cross-tool/cross-query RRF merge by chunk_id
  -> optional BGE cross-encoder reranking
  -> response context selection
  -> legal_rag or contractnli_classification response generation
```

The development configuration uses 100 source candidates, 64 hybrid/RRF and rerank candidates, and a final context limit of 64. `tool_selection: server` exposes the request mode's tool by default; `model` exposes all three. The hard call cap is three.

The normal response mode is `legal_rag`. ContractNLI uses `contractnli_classification`, preserves the original hypothesis, and returns one of `entailment`, `contradiction`, or `neutral`. The current unified ContractNLI evaluator is an EvidenceAgent-based one-shot classification path; it does not run the ResearchAgent report loop.

Citations are materialized and validated against the current session, frozen job scope, chunk hashes, locators, and canonical database content in the Celery worker.

## State and infrastructure

FastAPI validates sessions and ready documents, then stores request data in a `ResearchJob`. Celery messages carry the job ID; workers reload the frozen job and document scope. PostgreSQL stores sessions, documents, chunks, jobs, and conversation loop state; pgvector/ParadeDB-backed retrieval is session-scoped. RabbitMQ is the broker and Redis is the Celery result backend. The API entrypoint runs Alembic migrations before starting the service.

## What is not the current runtime

- There is no running LangGraph server in the canonical API/worker path; the current ResearchAgent and EvidenceAgent orchestrators are plain Python code.
- `Orchestrator/utils/prompts.py` contains dormant compatibility prompts and is not used by the runtime Orchestrator facade.
- `OpenAIStructuralModel` and its structural-review prompts are optional code, not wired into `API/core/documents.py`.
- Historical papers, posters, old README diagrams, and legacy provider/retriever descriptions must not be used to infer current production wiring.

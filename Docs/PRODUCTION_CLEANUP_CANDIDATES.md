# Production Cleanup Candidates

This list excludes `Experiments and Evaluation/`. It records code that is not required by the current canonical production paths, but no deletion is performed by this document. Repository-wide search cannot prove that an external Python import, HTTP client, deployment script, or historical database depends on a symbol.

## A. Low-risk candidates after confirming public-package compatibility

These have no current API/Celery/frontend production caller in the repository.

- `PAKTON Framework/Orchestrator/src/Orchestrator/utils/prompts.py`: `PARSING_PROMPT`, `ORCHESTRATOR_SYSTEM_PROMPT`. Both are marked `DORMANT_NOT_WIRED`; only package exports reference them. Deleting them requires removing the exports from `Orchestrator/utils/__init__.py`.
- `PAKTON Framework/Orchestrator/src/Orchestrator/graph/builder.py` and `graph/__init__.py`: old indexing GraphBuilder compatibility shell.
- `PAKTON Framework/ResearchAgent/src/ResearchAgent/graph/builder.py`, `graph/__init__.py`, and empty `graph/nodes/__init__.py`: compatibility placeholder; orchestration is in `ResearchAgent/agent.py`.
- `PAKTON Framework/EvidenceAgent/src/EvidenceAgent/graph/builder.py` and `graph/__init__.py`: compatibility facade; `EvidenceAgent.search()` is the runtime. Keep until external imports are ruled out because `invoke()` forwards to `search()`.
- `PAKTON Framework/Orchestrator/src/Orchestrator/indexers/__init__.py` and `parser/__init__.py`: empty/legacy namespaces; current indexing is in `API/core/documents.py`.
- `EvidenceAgent/graph/nodes/router.py:tools_condition` and `graph/nodes/tools.py:retrieval_node`: old graph shims; production tool planning and execution live in `EvidenceAgent.agent`.
- `API/api.py:_step_payload` and `_invoke_with_initial_state`: repository search found definitions but no callers.
- `ResearchAgent/models/bert.py:similarity_check`: repository search found no caller; current duplicate-question check is lexical normalization.
- `EvidenceAgent/utils/formatters.py:sanitize_with_bleach` and `extract_texts_from_json`, and `ResearchAgent/utils/formatters.py:format_conversation`: repository search found no caller. Do not remove `EvidenceAgent.format_documents`, which is used by response generation.

## B. Confirm external users and migration history first

- `API/core/lextrace_documents/ingest.py`, `pipeline.py`, `parsers.py`, `repository.py`, `storage.py`, and the alternate parts of `structural.py`. They are not imported by the canonical `/index/document/` worker, but contain a separate document lifecycle and database-facing models.
- `PAKTON Framework/Orchestrator/src/Orchestrator/models/llm.py`, `models/openai.py`, `tools/research_tool.py`, and `types/state.py`. They are not used by the current facade, but are public package paths.
- `POST /query/celery` and `API/tasks.py:async_process_query`. The `loop_enabled=false` branch is still reachable and is used by legacy tests/clients.
- `POST /query/sse`, `POST /evidence/`, and `POST /research/`. They remain real API routes and are used by tests or external clients even though the current v0.2 frontend primarily uses `stream_steps`.
- `PAKTON Framework/Frontend/v0.1/`. It is not the current v0.2 deployment target, but it is a runnable Streamlit client that calls current API endpoints.
- Component examples, notebooks, and `API/tests/demo_frontend/`. They are not production runtime, but removing them reduces integration and regression coverage.

## C. Do not delete

The following are required by current production paths:

- `API/api.py` routes for sessions, document upload, EvidenceAgent evidence, direct EvidenceAgent evidence, ResearchAgent research, SSE/stream steps, task status, and conversation state.
- `API/tasks.py:async_index_document`, `async_evidence`, and `async_research`.
- `API/core/documents.py`, Docling V2 parser/structure, normalizer, chunker, embeddings, and search-token code.
- `EvidenceAgent/agent.py`, `retrieval_tools.py`, PostgreSQL retrievers, `citations.py`, and graph/nodes `reranking.py`, `response_generator.py`.
- `ResearchAgent/agent.py` and all twelve prompts invoked by it, including report refinement.
- `Orchestrator/agent.py` facade and the v0.2 frontend/session/task/stream integration.
- `API/core/direct_context.py` and the direct research migration/path.

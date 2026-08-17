# Orchestrator

Orchestrator is the query facade and workflow adapter used by LexTrace's SSE query endpoints. In the current runtime it is a plain-Python component; it does not send the dormant Orchestrator prompts to an LLM and it is not a separate container or service.

The current runtime implementation is in `src/Orchestrator/agent.py`.

## Responsibilities

Orchestrator:

- receives query workflow requests from the API;
- resolves loop configuration and session/document scope;
- builds the default ResearchAgent–EvidenceAgent callback loop when a loop is explicitly available;
- falls back to a single EvidenceAgent search when no loop target is available;
- adapts workflow events and final results for SSE clients;
- exposes a small `index()` facade for direct parse/chunk use.

It does not directly perform PostgreSQL retrieval, generate legal reports, or persist production document chunks.

## Query flow

`POST /query/sse` and `POST /query/stream_steps/sse` instantiate `Orchestrator` from `API/api.py`. With a valid session and loop enabled, the facade constructs:

```text
Orchestrator
  -> ResearchAgent
       -> evidence_callback
            -> EvidenceAgent.search()
```

If a loop target cannot be built, Orchestrator calls `EvidenceAgent.search()` directly and records the fallback. The dedicated `POST /research/` worker path creates ResearchAgent and EvidenceAgent directly and does not require this facade.

`process_query_stream()` forwards phases such as `first_question`, `evidence_agent`, `report`, `refiner`, `follow_up`, `final_question`, and `write_conclusion` to the API's stream-steps endpoint.

## Document indexing boundary

The production upload route is:

```text
POST /index/document/
  -> API creates StoredDocument and DocumentProcessingJob
  -> Celery tasks.async_index_document()
  -> API.core.documents.parse_and_chunk()
  -> Docling V2 + normalization + structural chunking + BGE-M3
  -> StoredChunk persistence
```

`Orchestrator.index(filePath, config)` only calls `API.core.documents.parse_and_chunk()` and returns parse/chunk metadata. It does not create database records and is not the HTTP upload implementation.

## State and sessions

The API owns session validation, frozen document scope, ResearchJob records, and durable conversation state. Orchestrator passes `session_id`, `thread_id`, configuration, and initial state to the selected workflow. The current Orchestrator facade does not provide an independent LLM memory store.

## Current boundary

The following are not part of the canonical Orchestrator runtime:

- the old Orchestrator LLM prompts in `src/Orchestrator/utils/prompts.py` (marked `DORMANT_NOT_WIRED`);
- the removed/compatibility indexing GraphBuilder;
- Pinecone, Chroma, LightRAG, and parallel indexer configuration from historical documentation;
- a LangGraph server.

For the complete runtime map, see [`Docs/CURRENT_RUNTIME_ARCHITECTURE.md`](../../Docs/CURRENT_RUNTIME_ARCHITECTURE.md).

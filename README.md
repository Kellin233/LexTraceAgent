# PAKTON: Contract Analysis Runtime

PAKTON is a modular framework for grounded analysis of long legal agreements. The current repository runtime is a FastAPI/Celery service backed by PostgreSQL/pgvector/ParadeDB retrieval, RabbitMQ, Redis, and a Next.js v0.2 frontend.

> **Runtime source of truth:** [`Docs/CURRENT_RUNTIME_ARCHITECTURE.md`](Docs/CURRENT_RUNTIME_ARCHITECTURE.md). The paper and poster linked below describe the historical research architecture and should not be read as a description of the current API/worker wiring.

## Current logical roles

- **Orchestrator**: a plain-Python query facade and workflow adapter for the SSE query endpoints. It resolves single-pass versus loop execution and adapts state/events; it is not currently an independent LLM conversation agent.
- **ResearchAgent**: a plain-Python multi-turn controller. When an EvidenceAgent callback is supplied, it generates focused questions, updates/refines reports, and produces a final summary and conclusion.
- **EvidenceAgent**: the session-scoped retrieval and response component. It performs query planning, PostgreSQL-backed vector/BM25/hybrid retrieval, multi-query fusion, optional reranking, and context-grounded response generation.

These roles are not invoked as a fixed three-agent chain for every request. The endpoint selects the workflow.

## Production paths

```text
POST /index/document/
  -> Celery indexing -> Docling V2/normalization/structural chunking
  -> BGE-M3 embeddings -> PostgreSQL document chunks

POST /evidence/
  -> EvidenceAgent single-pass retrieval and response

POST /evidence/direct/
  -> EvidenceAgent full-document response (retrieval bypassed)

POST /research/
  -> ResearchAgent -> EvidenceAgent callback -> report/refinement -> conclusion

POST /query/sse or /query/stream_steps/sse
  -> Orchestrator facade -> configured loop or EvidenceAgent fallback
```

The current unified ContractNLI evaluation uses the EvidenceAgent-based one-shot classification path, not the multi-turn report workflow.

## Repository layout

```text
PAKTON/
├── API/                         # FastAPI endpoints and Celery tasks
├── Orchestrator/                   # Query facade/workflow adapter
├── ResearchAgent/                # Multi-turn question/report controller
├── EvidenceAgent/                  # Retrieval and response generation
├── Frontend/v0.2/               # Current Next.js client
├── Frontend/v0.1/               # Legacy Streamlit client
├── deployment/                  # Development deployment and runtime configs
├── Docs/                        # Runtime and research documentation
└── Experiments and Evaluation/  # Offline evaluation code
```

## Infrastructure

The checked-in development deployment runs API, Celery worker, frontend, PostgreSQL, RabbitMQ, and Redis containers. It does not run separate Orchestrator, ResearchAgent, or EvidenceAgent containers. The API entrypoint applies Alembic migrations before starting the service.

Document operations require a valid `session_id` and ready documents in that session. Jobs freeze their document scope before Celery execution; citations are validated against the frozen scope and canonical chunk content.

## Documentation and research

- [Current runtime architecture](Docs/CURRENT_RUNTIME_ARCHITECTURE.md)
- [Framework details](PAKTON%20Framework/README.md)
- [API service](PAKTON%20Framework/API/README.md)
- [EvidenceAgent](PAKTON%20Framework/EvidenceAgent/README.md)
- [ResearchAgent](PAKTON%20Framework/ResearchAgent/README.md)
- [Orchestrator facade](PAKTON%20Framework/Orchestrator/README.md)
- [Evaluation and experiments](Experiments%20and%20Evaluation/README.md)
- [Published paper](https://aclanthology.org/2025.emnlp-main.403/) *(historical research architecture)*

## License

This project is licensed under the terms specified in [LICENSE](LICENSE).

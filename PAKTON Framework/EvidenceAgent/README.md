# EvidenceAgent

EvidenceAgent is the current LexTrace component for session-scoped contract retrieval and context-grounded response generation. Its runtime orchestration is plain Python in `src/EvidenceAgent/agent.py`; the `graph/builder.py` module is only a compatibility facade and is not the production execution path.

## Runtime pipeline

```text
bounded retrieval-tool Agent (up to 3 calls)
  -> vector, BM25, and/or hybrid retrieval in PostgreSQL
  -> cross-query/cross-tool RRF fusion by chunk_id
  -> optional BGE cross-encoder reranking
  -> final response context
  -> legal_rag or contractnli_classification generation
```

`EvidenceAgent.search()` requires a `session_id` and searches only ready documents in the session scope. The current PostgreSQL adapter stores and retrieves `document_chunks`; the runtime modes are `vector`, `bm25`, and `hybrid`.

## Tool loop

`tool_selection: server` exposes only the request mode's tool. `tool_selection: model` exposes `retrieve_vector`, `retrieve_bm25`, and `retrieve_hybrid`. Each tool accepts only `query`; the server fixes session scope, frozen document IDs, candidate budgets, and top-k values. The model can observe one result and call another tool until the three-call hard cap. Invalid calls deterministically fall back to the original question and server-selected mode.

ContractNLI always keeps the original hypothesis for classification while allowing complementary retrieval calls. LegalBench-RAG retains its isolated query-refinement profile.

## Retrieval and ranking

The development configuration uses:

```yaml
retrieval:
  candidate_k: 100
  vector_candidate_k: 100
  bm25_candidate_k: 100
  hybrid_rrf_top_k: 64
  rerank_top_k: 64
  context_top_k: 64
reranking:
  backend: cross_encoder
  use_reranker: true
  model: BAAI/bge-reranker-v2-m3
  candidate_k: 100
  rerank_top_k: 64
tool_selection: server
tool_calling: {max_calls: 3, observation_top_k: 16}
```

Hybrid retrieval fetches 100 vector and 100 BM25 candidates, combines them with RRF, keeps 64 fused candidates, and reranks those 64. The checked-in configuration enables the BGE reranker; if loading or inference fails, the original retrieval order is retained and telemetry records the fallback.

## Response modes

### `legal_rag`

Uses the RAG system and human prompts to answer only from the retrieved contract context. Responses can contain numbered citations and source locations. The server can materialize and validate citations against the current session, frozen job scope, chunk hashes, locators, and canonical database content.

### `contractnli_classification`

Uses the ContractNLI-specific prompts to classify the complete hypothesis as exactly one of:

```text
entailment | contradiction | neutral
```

The classifier preserves logical words such as `only`, `all`, `some`, `may`, `shall`, `shall not`, `unless`, and `except`, and must end with the required `Final classification: ...` line.

## Direct full-document mode

`EvidenceAgent.answer_documents()` is used by `POST /evidence/direct/`. It skips query extraction, retrieval, and reranking, and generates a response from persisted full-document context, optionally truncated by `max_chars`. This is a separate direct-context path, not a retriever.

## Integration with ResearchAgent

In a supervisor workflow, ResearchAgent generates up to three complementary questions per round and calls EvidenceAgent branches concurrently. EvidenceAgent decides whether to retrieve again inside its own bounded loop; ResearchAgent independently decides whether accumulated evidence is sufficient for another supervisor round.

## Models

The current development configuration uses OpenAI-compatible endpoints:

- retrieval-tool Agent and response generator: `deepseek-v4-pro`, temperature 0;
- embedding model: BGE-M3, with a configured `BGE_M3_REVISION`;
- reranker: pinned `BAAI/bge-reranker-v2-m3`.

## Runtime boundary

The production path does not use the historical query-extractor node, Web/Wikipedia/Tavily retrievers, LangGraph, or graph-memory components. Tool planning now lives in the hand-written Agent loop; reranking and direct-context response generation remain framework-neutral helpers.

"""Hand-written, bounded retrieval-tool Agent compatible with the PAKTON API."""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Mapping, Optional

from EvidenceAgent.capabilities import Capability, CapabilityRegistry
from EvidenceAgent.citations import materialize_citations
from EvidenceAgent.context import DEFAULT_CONTEXT_BUDGETS, prepare_context
from EvidenceAgent.graph.nodes.grounding import (
    GROUNDING_DEFAULT_CHECKS,
    GROUNDING_DEFAULT_REPAIRS,
    GroundingVerificationError,
    run_grounding_phase,
)
from EvidenceAgent.graph.nodes.reranking import rerank
from EvidenceAgent.graph.nodes.response_generator import generate_response
from EvidenceAgent.models import get_default_llm
from EvidenceAgent.retrieval_tools import (
    MAX_TOOL_CALLS,
    MODE_TO_TOOL,
    build_retrieval_executor,
    fuse_retrieval_results,
    retrieval_tool_definitions,
    validate_retrieval_tool_call,
)
from EvidenceAgent.retrievers import (
    BM25RetrieverWrapper,
    HybridRetriever,
    PostgresRetriever,
    VectorDBRetriever,
)
from EvidenceAgent.types import Document, EvidenceContext, RetrievalState
from EvidenceAgent.utils import (
    CONTRACTNLI_SEARCH_QUERY_PROMPT,
    CONTRACTNLI_SYSTEM_PROMPT,
    LEGALBENCHRAG_SEARCH_QUERY_PROMPT,
    RAG_SYSTEM_PROMPT,
    SEARCH_QUERY_PROMPT,
    config,
    logger,
)


RESPONSE_MODES = {"legal_rag", "contractnli_classification"}
TOOL_TO_MODE = {name: mode for mode, name in MODE_TO_TOOL.items()}
_STABLE_CITATION = re.compile(r"\[\[chunk:([^\]]+)\]\]")


def _citation_id(document: Document) -> str:
    metadata = document.metadata or {}
    return str(metadata.get("chunk_id") or metadata.get("document_id") or "")


def _safe_positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _nested_value(values: Mapping[str, Any], key: str) -> Any:
    nested = values.get("tool_calling")
    if isinstance(nested, Mapping) and key in nested:
        return nested[key]
    return None


def _resolve_max_calls(
    request_config: Mapping[str, Any], agent_config: Mapping[str, Any]
) -> int:
    for values in (request_config, agent_config):
        value = values.get("max_calls", values.get("max_tool_calls"))
        if value is None:
            value = _nested_value(values, "max_calls")
        if value is not None:
            return max(1, min(MAX_TOOL_CALLS, _safe_positive_int(value, MAX_TOOL_CALLS)))
    return max(1, min(MAX_TOOL_CALLS, config_get_int("tool_calling.max_calls", 3)))


def _resolve_tool_selection(
    request_config: Mapping[str, Any], agent_config: Mapping[str, Any]
) -> str:
    value = request_config.get(
        "tool_selection",
        agent_config.get("tool_selection", config.get("tool_selection", "server")),
    )
    normalized = str(value or "server").strip().lower()
    if normalized not in {"server", "model"}:
        raise ValueError("tool_selection must be one of: server, model")
    return normalized


def _planning_prompt(
    *,
    query: str,
    instructions: str,
    response_mode: str,
    query_prompt_profile: str | None,
    max_calls: int,
    tool_selection: str,
    planning_context: str = "",
    answer_context: str = "",
) -> str:
    if response_mode == "contractnli_classification":
        guidance = CONTRACTNLI_SEARCH_QUERY_PROMPT.format(
            query=query, instructions=instructions
        )
    elif query_prompt_profile == "legalbenchragr_official":
        guidance = LEGALBENCHRAG_SEARCH_QUERY_PROMPT.format(
            query=query, instructions=instructions
        )
    else:
        guidance = SEARCH_QUERY_PROMPT.format(query=query, instructions=instructions)
    context_sections: list[str] = []
    if planning_context:
        context_sections.append(
            "### Conversation and research context\n"
            "Use this only to resolve references and target gaps. It is indicator "
            "context, not retrieval evidence. Do not restate it in your query.\n"
            f"{planning_context}"
        )
    if answer_context:
        context_sections.append(
            "### User and research summary\n"
            "Indicator context for the final answer: follow any instructions here "
            "before generic response-format guidance. Not retrieval evidence.\n"
            f"{answer_context}"
        )
    context_section = ("\n\n" + "\n\n".join(context_sections)) if context_sections else ""
    return (
        f"{guidance}{context_section}\n\n"
        "You are a bounded retrieval Agent. Your first response must call one exposed "
        "retrieval tool. After each tool observation, either call one tool again or answer "
        "the original question. Never emit more than one tool call in a response. "
        f"The total retrieval-call budget is {max_calls}. Tool selection is {tool_selection}. "
        "Only pass the query argument. Do not pass session IDs, document IDs, scope, top_k, "
        "or other server settings. When answering legal_rag questions, cite evidence with "
        "the exact stable markers shown in observations, for example "
        "[[chunk:chunk-id]], rather than inventing numeric citations."
    )


def _system_prompt(response_mode: str) -> str:
    if response_mode == "contractnli_classification":
        return CONTRACTNLI_SYSTEM_PROMPT
    return (
        RAG_SYSTEM_PROMPT
        + "\n\nDuring the tool loop, evidence is identified by stable [[chunk:...]] markers. "
        "Use those exact markers for supported claims. The server will convert them to [n]."
    )


def _assistant_tool_message(result: Mapping[str, Any]) -> dict[str, Any]:
    calls = []
    for call in result.get("tool_calls") or []:
        calls.append(
            {
                "id": str(call.get("id") or f"call-{call.get('name', 'retrieval')}"),
                "type": "function",
                "function": {
                    "name": str(call.get("name") or ""),
                    "arguments": json.dumps(
                        call.get("arguments") or {}, ensure_ascii=False, separators=(",", ":")
                    ),
                },
            }
        )
    return {
        "role": "assistant",
        "content": str(result.get("content") or ""),
        "tool_calls": calls,
    }


def _tool_observation(
    documents: list[Document], telemetry: Mapping[str, Any], *, limit: int
) -> str:
    evidence = []
    for document in documents[:limit]:
        metadata = document.metadata or {}
        identity = _citation_id(document)
        evidence.append(
            {
                "evidence_id": f"[[chunk:{identity}]]" if identity else "",
                "title": metadata.get("title") or metadata.get("source") or "document",
                "locator": metadata.get("locator") or {},
                "text": str(document.page_content or "")[:1600],
            }
        )
    return json.dumps(
        {
            "result_count": len(documents),
            "telemetry": {
                key: telemetry.get(key)
                for key in ("vector_count", "bm25_count", "hybrid_count")
                if key in telemetry
            },
            "evidence": evidence,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _rewrite_stable_citations(answer: str, documents: list[Document]) -> str:
    indexes = {
        _citation_id(document): index
        for index, document in enumerate(documents, 1)
        if _citation_id(document)
    }

    def replace(match: re.Match[str]) -> str:
        index = indexes.get(match.group(1))
        return f"[{index}]" if index is not None else ""

    return _STABLE_CITATION.sub(replace, answer or "")


def _retain_referenced_documents(
    answer: str,
    selected: list[Document],
    candidates: list[Document],
    *,
    limit: int,
) -> list[Document]:
    """Keep cited chunks in the bounded final context after reranking."""
    referenced = list(dict.fromkeys(_STABLE_CITATION.findall(answer or "")))
    if not referenced or limit <= 0:
        return selected[:limit]
    candidate_by_id = {_citation_id(document): document for document in candidates}
    rows = list(selected[:limit])
    for identity in referenced:
        if identity not in candidate_by_id or any(
            _citation_id(document) == identity for document in rows
        ):
            continue
        if len(rows) >= limit:
            referenced_set = set(referenced)
            replace_index = next(
                (
                    index
                    for index in range(len(rows) - 1, -1, -1)
                    if _citation_id(rows[index]) not in referenced_set
                ),
                len(rows) - 1,
            )
            rows.pop(replace_index)
        rows.append(candidate_by_id[identity])
    return rows[:limit]


class EvidenceAgent:
    def __init__(self, config: Optional[dict[str, Any]] = None):
        self.config = config or {}
        self.retrievers: dict[str, Any] = {}
        self.graph = None
        self._database: PostgresRetriever | None = None
        self._retriever_lock = threading.Lock()
        self._setup_retrievers()

    def _setup_retrievers(self):
        enabled = self.config.get("mode") or self.config.get("retrieval_mode")
        if enabled and enabled not in MODE_TO_TOOL:
            raise ValueError("mode must be one of: vector, bm25, hybrid")
        self.retrievers = {}

    def _get_database(self) -> PostgresRetriever:
        with self._retriever_lock:
            if self._database is None:
                self._database = PostgresRetriever()
            return self._database

    def _retriever(self, mode: str):
        with self._retriever_lock:
            if mode in self.retrievers:
                return self.retrievers[mode]
            database = self._database
            if database is None:
                database = PostgresRetriever()
                self._database = database
            value = {
                "vector": VectorDBRetriever(database),
                "bm25": BM25RetrieverWrapper(database),
                "hybrid": HybridRetriever(database),
            }[mode]
            self.retrievers[mode] = value
            return value

    def _build_graph(self):
        self.graph = None

    def _capability_registry(
        self,
        *,
        exposed_modes: list[str],
        session_id: str | None,
        scope_document_ids: list[str] | None,
        vector_candidate_k: int,
        bm25_candidate_k: int,
        hybrid_rrf_top_k: int,
        rrf_constant: int,
        vector_weight: float,
        bm25_weight: float,
    ) -> CapabilityRegistry:
        registry = CapabilityRegistry()
        for capability_mode in exposed_modes:
            source_candidate_k = {
                "vector": vector_candidate_k,
                "bm25": bm25_candidate_k,
                "hybrid": max(vector_candidate_k, bm25_candidate_k),
            }[capability_mode]
            executor = build_retrieval_executor(
                self._retriever(capability_mode),
                capability_mode,
                session_id=session_id,
                candidate_k=source_candidate_k,
                vector_candidate_k=vector_candidate_k,
                bm25_candidate_k=bm25_candidate_k,
                rrf_top_k=hybrid_rrf_top_k if capability_mode == "hybrid" else None,
                rrf_constant=rrf_constant,
                vector_weight=vector_weight,
                bm25_weight=bm25_weight,
                document_ids=scope_document_ids,
                telemetry=True,
            )
            name = MODE_TO_TOOL[capability_mode]
            registry.register(
                Capability(
                    name=name,
                    description=f"Retrieve session evidence using {capability_mode} search.",
                    invoke=executor,
                )
            )
        return registry

    def search(
        self,
        query: str,
        instructions: Optional[str] = "",
        max_num_turns: int = 1,
        config: Optional[dict[str, Any]] = None,
        session_id: str | None = None,
        context: EvidenceContext | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        original_query = str(query or "").strip()
        if not original_query:
            raise ValueError("query must be a non-empty string")
        run_config = dict(config or {})
        mode = run_config.get(
            "mode", run_config.get("retrieval_mode", self.config.get("mode", "hybrid"))
        )
        if mode not in MODE_TO_TOOL:
            raise ValueError("mode must be one of: vector, bm25, hybrid")
        response_mode = run_config.get(
            "response_mode", self.config.get("response_mode", "legal_rag")
        )
        if response_mode not in RESPONSE_MODES:
            raise ValueError(
                "response_mode must be one of: legal_rag, contractnli_classification"
            )
        session_id = session_id or run_config.get("session_id")
        query_prompt_profile = run_config.get(
            "query_prompt_profile", self.config.get("query_prompt_profile")
        )
        evidence_context = EvidenceContext.coerce(context)
        prepared_context = prepare_context(
            evidence_context,
            enabled=config_get_bool("context.enabled", True),
            budgets=resolve_context_budgets(),
        )
        tool_selection = _resolve_tool_selection(run_config, self.config)
        max_calls = _resolve_max_calls(run_config, self.config)

        context_top_k = _safe_positive_int(
            run_config.get("context_top_k", run_config.get("top_k")),
            config_get_context_top_k(mode),
        )
        legacy_candidate_k = run_config.get("candidate_k")
        configured_legacy_candidate_k = config_get_int("retrieval.candidate_k", 100)
        vector_candidate_k = _safe_positive_int(
            run_config.get(
                "vector_candidate_k",
                legacy_candidate_k
                if legacy_candidate_k is not None
                else config_get_int(
                    "retrieval.vector_candidate_k", configured_legacy_candidate_k
                ),
            ),
            configured_legacy_candidate_k,
        )
        bm25_candidate_k = _safe_positive_int(
            run_config.get(
                "bm25_candidate_k",
                legacy_candidate_k
                if legacy_candidate_k is not None
                else config_get_int(
                    "retrieval.bm25_candidate_k", configured_legacy_candidate_k
                ),
            ),
            configured_legacy_candidate_k,
        )
        hybrid_rrf_top_k = _safe_positive_int(
            run_config.get("hybrid_rrf_top_k"),
            config_get_int("retrieval.hybrid_rrf_top_k", 64),
        )
        rrf_constant = _safe_positive_int(
            run_config.get("rrf_constant"), config_get_int("retrieval.rrf_constant", 60)
        )
        vector_weight = float(
            run_config.get("vector_weight", config_get_float("retrieval.vector_weight", 0.5))
        )
        bm25_weight = float(
            run_config.get("bm25_weight", config_get_float("retrieval.bm25_weight", 0.5))
        )
        if vector_weight < 0 or bm25_weight < 0 or not vector_weight + bm25_weight:
            raise ValueError("RRF weights must be non-negative and not both zero")
        source_candidate_k = {
            "vector": vector_candidate_k,
            "bm25": bm25_candidate_k,
            "hybrid": max(vector_candidate_k, bm25_candidate_k),
        }[mode]
        candidate_k = hybrid_rrf_top_k if mode == "hybrid" else source_candidate_k
        rerank_top_k = max(
            context_top_k,
            _safe_positive_int(
                run_config.get("rerank_top_k"),
                config_get_int("retrieval.rerank_top_k", 64),
            ),
        )
        observation_top_k = min(
            context_top_k,
            config_get_int("tool_calling.observation_top_k", 16),
        )
        state: RetrievalState = {
            "query": original_query,
            "queries": [],
            "instructions": instructions or "",
            "retrievedDocuments": [],
            "responseContext": [],
            "response": None,
            "config": {
                **run_config,
                "mode": mode,
                "context_top_k": context_top_k,
                "candidate_k": candidate_k,
                "vector_candidate_k": vector_candidate_k,
                "bm25_candidate_k": bm25_candidate_k,
                "hybrid_rrf_top_k": hybrid_rrf_top_k,
                "rrf_constant": rrf_constant,
                "vector_weight": vector_weight,
                "bm25_weight": bm25_weight,
                "rerank_top_k": rerank_top_k,
                "query_prompt_profile": query_prompt_profile,
                "max_calls": max_calls,
                "max_tool_calls": max_calls,
                "tool_selection": tool_selection,
            },
            "max_num_turns": max_num_turns,
            "context": evidence_context.as_dict(),
            "context_fragments": {
                "planning": prepared_context.planning_fragment,
                "answer": prepared_context.answer_fragment,
            },
            "context_preparation": prepared_context.telemetry,
            "tool_calls_trace": [],
            "session_id": session_id,
            "retrieval_mode": mode,
            "response_mode": response_mode,
            "query_prompt_profile": query_prompt_profile,
            "tool_calling_enabled": True,
            "tool_calling_used": False,
            "tool_call_count": 0,
            "tool_calling_fallback_reason": None,
            "tool_selection": tool_selection,
            "evidence_stop_reason": None,
            "evidence_telemetry": None,
            "reranker_telemetry": None,
        }

        # Register all retrieval capabilities once; selective exposure remains a
        # separate server policy enforced by tool definitions and validation.
        exposed_modes = list(MODE_TO_TOOL)
        registry = self._capability_registry(
            exposed_modes=exposed_modes,
            session_id=session_id,
            scope_document_ids=run_config.get("scope_document_ids"),
            vector_candidate_k=vector_candidate_k,
            bm25_candidate_k=bm25_candidate_k,
            hybrid_rrf_top_k=hybrid_rrf_top_k,
            rrf_constant=rrf_constant,
            vector_weight=vector_weight,
            bm25_weight=bm25_weight,
        )
        tool_definitions = retrieval_tool_definitions(mode, tool_selection)
        exposed_tool_names = [
            str(item["function"]["name"]) for item in tool_definitions
        ]
        model = get_default_llm("response_generator")
        history: list[dict[str, Any]] = [
            {"role": "system", "content": _system_prompt(response_mode)},
            {
                "role": "user",
                "content": _planning_prompt(
                    query=original_query,
                    instructions=str(instructions or ""),
                    response_mode=response_mode,
                    query_prompt_profile=query_prompt_profile,
                    max_calls=max_calls,
                    tool_selection=tool_selection,
                    planning_context=prepared_context.planning_fragment,
                    answer_context=prepared_context.answer_fragment,
                ),
            },
        ]
        call_results: list[dict[str, Any]] = []
        trace: list[dict[str, Any]] = []
        answer = ""
        stop_reason = ""
        fallback_reason: str | None = None
        model_turn_count = 0
        call_count = 0

        while call_count < max_calls and not answer:
            try:
                result = model.complete_with_tools(
                    history,
                    tool_definitions,
                    tool_choice="required" if call_count == 0 else "auto",
                    parallel_tool_calls=False,
                )
                model_turn_count += 1
                if not result.get("tool_calls"):
                    if call_count == 0:
                        raise ValueError("the first model turn must call a retrieval tool")
                    answer = str(result.get("content") or "").strip()
                    stop_reason = "model_answer"
                    break
                call_id, tool_name, refined_query = validate_retrieval_tool_call(
                    result, allowed_tools=exposed_tool_names
                )
            except Exception as exc:
                fallback_reason = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "EvidenceAgent tool planning failed; using deterministic fallback: %s",
                    exc,
                )
                if call_count < max_calls:
                    fallback_tool = MODE_TO_TOOL[mode]
                    started = time.perf_counter()
                    fallback_documents: list[Document] = []
                    fallback_telemetry: dict[str, Any] = {}
                    error: str | None = None
                    try:
                        value = registry.get(fallback_tool).invoke(original_query)
                        if isinstance(value, tuple) and len(value) == 2:
                            fallback_documents, fallback_telemetry = value
                        else:
                            fallback_documents = list(value or [])
                    except Exception as retrieval_exc:
                        error = f"{type(retrieval_exc).__name__}: {retrieval_exc}"
                    call_count += 1
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    call_results.append(
                        {
                            "tool": fallback_tool,
                            "mode": mode,
                            "query": original_query,
                            "documents": fallback_documents,
                            "telemetry": fallback_telemetry,
                            "error": error,
                            "fallback": True,
                        }
                    )
                    trace.append(
                        {
                            "call_index": call_count,
                            "model_turn": model_turn_count,
                            "tool": fallback_tool,
                            "mode": mode,
                            "query": original_query,
                            "result_count": len(fallback_documents),
                            "elapsed_ms": elapsed_ms,
                            "error": error,
                            "fallback": True,
                        }
                    )
                    history.append(
                        {
                            "role": "user",
                            "content": "Deterministic fallback retrieval observation:\n"
                            + _tool_observation(
                                fallback_documents,
                                fallback_telemetry,
                                limit=observation_top_k,
                            ),
                        }
                    )
                stop_reason = "fallback"
                break

            history.append(_assistant_tool_message(result))
            tool_mode = TOOL_TO_MODE[tool_name]
            started = time.perf_counter()
            documents: list[Document] = []
            retrieval_telemetry: dict[str, Any] = {}
            retrieval_error: str | None = None
            try:
                value = registry.get(tool_name).invoke(refined_query)
                if isinstance(value, tuple) and len(value) == 2:
                    documents, retrieval_telemetry = value
                else:
                    documents = list(value or [])
            except Exception as exc:
                retrieval_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Retrieval tool %s failed: %s", tool_name, exc)
            call_count += 1
            elapsed_ms = (time.perf_counter() - started) * 1000
            call_results.append(
                {
                    "tool": tool_name,
                    "mode": tool_mode,
                    "query": refined_query,
                    "documents": documents,
                    "telemetry": retrieval_telemetry,
                    "error": retrieval_error,
                    "fallback": False,
                }
            )
            trace.append(
                {
                    "call_index": call_count,
                    "model_turn": model_turn_count,
                    "tool": tool_name,
                    "mode": tool_mode,
                    "query": refined_query,
                    "result_count": len(documents),
                    "elapsed_ms": elapsed_ms,
                    "error": retrieval_error,
                    "fallback": False,
                }
            )
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": (
                        json.dumps({"error": retrieval_error}, ensure_ascii=False)
                        if retrieval_error
                        else _tool_observation(
                            documents, retrieval_telemetry, limit=observation_top_k
                        )
                    ),
                }
            )

        if not answer:
            if not stop_reason:
                stop_reason = "max_calls"
            history.append(
                {
                    "role": "user",
                    "content": (
                        "The retrieval budget is closed. Answer the original question now using only "
                        "the evidence observations above. Do not call tools. Preserve the required "
                        "ContractNLI output format when applicable."
                    ),
                }
            )
            answer = model.complete(history).strip()
            model_turn_count += 1

        fused_documents = fuse_retrieval_results(
            [item for item in call_results if not item.get("error")],
            rrf_constant=rrf_constant,
        )
        state["queries"] = [str(item.get("query") or "") for item in call_results]
        state["retrievedDocuments"] = fused_documents
        state["tool_calls_trace"] = trace
        state["tool_call_count"] = call_count
        state["tool_calling_used"] = any(not item.get("fallback") for item in call_results)
        state["tool_calling_fallback_reason"] = fallback_reason
        state["evidence_stop_reason"] = stop_reason
        state.update(rerank(state))
        final_documents = _retain_referenced_documents(
            answer,
            list(state.get("responseContext", []) or []),
            fused_documents,
            limit=context_top_k,
        )
        state["responseContext"] = final_documents
        state["citation_map"] = {
            index: _citation_id(document)
            for index, document in enumerate(final_documents, 1)
        }
        # Mandatory semantic grounding self-check before citation rewriting.
        if config_get_bool("grounding.enabled", True) and answer:
            answer, grounding_telemetry = run_grounding_phase(
                draft=answer,
                query=original_query,
                response_mode=response_mode,
                documents=final_documents,
                model=get_default_llm("grounding_verifier"),
                max_checks=config_get_int("grounding.max_checks", GROUNDING_DEFAULT_CHECKS),
                max_repairs=config_get_int("grounding.max_repairs", GROUNDING_DEFAULT_REPAIRS),
                enabled=True,
            )
        else:
            grounding_telemetry = {"enabled": False, "stop_reason": "skipped"}
        state["grounding_telemetry"] = grounding_telemetry
        answer = _rewrite_stable_citations(answer, final_documents)
        if not run_config.get("defer_citations", False):
            answer = materialize_citations(answer, final_documents)
        state["response"] = answer

        reranker_telemetry = state.get("reranker_telemetry") or {}
        successful_documents = sum(
            len(item.get("documents") or [])
            for item in call_results
            if not item.get("error")
        )
        state["evidence_telemetry"] = {
            "tool_selection": tool_selection,
            "exposed_tools": exposed_tool_names,
            "registered_capabilities": registry.names(),
            "model_turn_count": model_turn_count,
            "tool_call_count": call_count,
            "max_calls": max_calls,
            "remaining_calls": max_calls - call_count,
            "stop_reason": stop_reason,
            "fallback_reason": fallback_reason,
            "candidate_k": candidate_k,
            "vector_candidate_k": vector_candidate_k,
            "bm25_candidate_k": bm25_candidate_k,
            "hybrid_rrf_top_k": hybrid_rrf_top_k,
            "rrf_constant": rrf_constant,
            "vector_weight": vector_weight,
            "bm25_weight": bm25_weight,
            "rerank_top_k": rerank_top_k,
            "context_top_k": context_top_k,
            "vector_count": sum(
                int((item.get("telemetry") or {}).get("vector_count", 0) or 0)
                for item in call_results
            ),
            "bm25_count": sum(
                int((item.get("telemetry") or {}).get("bm25_count", 0) or 0)
                for item in call_results
            ),
            "hybrid_count": sum(
                int((item.get("telemetry") or {}).get("hybrid_count", 0) or 0)
                for item in call_results
            ),
            "calls": trace,
            "queries": [
                {
                    "query": item.get("query"),
                    "tool": item.get("tool"),
                    "mode": item.get("mode"),
                    **dict(item.get("telemetry") or {}),
                }
                for item in call_results
            ],
            "candidate_count_before_fusion": successful_documents,
            "candidate_count_after_fusion": len(fused_documents),
            "candidate_count_before_rrf": successful_documents,
            "candidate_count_after_rrf": len(fused_documents),
            "reranker_candidate_count": int(
                reranker_telemetry.get("candidate_count", 0) or 0
            ),
            "final_context_count": len(final_documents),
            "final_context_chunk_ids": [
                _citation_id(document) for document in final_documents
            ],
            "final_context_scores": [
                {
                    "chunk_id": _citation_id(document),
                    "vectordb_similarity_score": (document.metadata or {}).get(
                        "vectordb_similarity_score"
                    ),
                    "bm25_score": (document.metadata or {}).get("bm25_score"),
                    "rrf_score": (document.metadata or {}).get("rrf_score"),
                    "multi_query_rrf_score": (document.metadata or {}).get(
                        "multi_query_rrf_score"
                    ),
                    "rerank_score": (document.metadata or {}).get("rerank_score"),
                    "matched_query_count": (document.metadata or {}).get(
                        "matched_query_count", 0
                    ),
                }
                for document in final_documents
            ],
            "reranker": reranker_telemetry,
            "grounding": grounding_telemetry,
        }
        return state

    def answer_documents(
        self,
        query: str,
        documents: list[Document],
        instructions: str = "",
        config: Optional[dict[str, Any]] = None,
        context: EvidenceContext | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        response_mode = dict(config or {}).get("response_mode", "legal_rag")
        if response_mode not in RESPONSE_MODES:
            raise ValueError(
                "response_mode must be one of: legal_rag, contractnli_classification"
            )
        evidence_context = EvidenceContext.coerce(context)
        prepared_context = prepare_context(
            evidence_context,
            enabled=config_get_bool("context.enabled", True),
            budgets=resolve_context_budgets(),
        )
        state: RetrievalState = {
            "query": query,
            "instructions": instructions or "",
            "retrievedDocuments": list(documents),
            "responseContext": list(documents),
            "response": None,
            "config": dict(config or {}),
            "max_num_turns": 1,
            "context": evidence_context.as_dict(),
            "context_fragments": {
                "planning": prepared_context.planning_fragment,
                "answer": prepared_context.answer_fragment,
            },
            "context_preparation": prepared_context.telemetry,
            "tool_calls_trace": [],
            "retrieval_mode": None,
            "response_mode": response_mode,
            "query_prompt_profile": dict(config or {}).get("query_prompt_profile"),
            "tool_calling_enabled": False,
            "tool_calling_used": False,
            "tool_call_count": 0,
            "tool_calling_fallback_reason": None,
            "tool_selection": None,
            "evidence_stop_reason": "direct_context",
            "evidence_telemetry": None,
            "reranker_telemetry": None,
        }
        state["citation_map"] = {
            index: _citation_id(document)
            for index, document in enumerate(documents, 1)
        }
        state.update(generate_response(state))
        draft = str(state.get("response", "") or "")
        grounding_telemetry = {"enabled": False, "stop_reason": "skipped"}
        if config_get_bool("grounding.enabled", True) and draft:
            final_draft, grounding_telemetry = run_grounding_phase(
                draft=draft,
                query=query,
                response_mode=response_mode,
                documents=list(documents),
                model=get_default_llm("grounding_verifier"),
                max_checks=config_get_int("grounding.max_checks", GROUNDING_DEFAULT_CHECKS),
                max_repairs=config_get_int("grounding.max_repairs", GROUNDING_DEFAULT_REPAIRS),
                enabled=True,
            )
            state["response"] = final_draft
        state["grounding_telemetry"] = grounding_telemetry
        state["response"] = state.get("response", "")
        return state


def config_get_top_k(mode: str) -> int:
    default = 64 if mode == "hybrid" else 100
    return config_get_int(f"retrievers.{mode}.top_k", default)


def config_get_context_top_k(mode: str) -> int:
    del mode
    return config_get_int("retrieval.context_top_k", 64)


def config_get_int(key: str, default: int) -> int:
    try:
        return int(config.get(key, default))
    except (TypeError, ValueError):
        return default


def config_get_float(key: str, default: float) -> float:
    try:
        return float(config.get(key, default))
    except (TypeError, ValueError):
        return default


def config_get_bool(key: str, default: bool) -> bool:
    value = config.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    return default


def resolve_context_budgets() -> dict[str, int]:
    """Read context budgets from global config, falling back to defaults."""
    resolved = dict(DEFAULT_CONTEXT_BUDGETS)
    for key in resolved:
        resolved[key] = config_get_int(f"context.budgets.{key}", resolved[key])
    return resolved

"""Response-context selection and optional BGE cross-encoder reranking."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Protocol

from EvidenceAgent.types import Document, RetrievalState
from EvidenceAgent.utils import config, logger


_MODEL_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str, str, int, int], Any] = {}


def _resolve_device(value: str | None) -> str:
    requested = (value or "auto").strip().lower()
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _load_reranker(settings: dict[str, Any]):
    """Load one pinned FlagEmbedding reranker lazily and reuse it per worker."""
    model_name = str(settings.get("model") or "BAAI/bge-reranker-v2-m3").strip()
    revision = str(
        settings.get("revision")
        or "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    ).strip()
    device = _resolve_device(
        os.getenv("RERANKER_DEVICE") or settings.get("device") or "auto"
    )
    batch_size = int(settings.get("batch_size", 4))
    max_length = int(settings.get("max_length", 512))
    cache_key = (model_name, revision, device, batch_size, max_length)
    with _MODEL_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key], {
                "model": model_name,
                "revision": revision,
                "device": device,
            }
        try:
            from huggingface_hub import snapshot_download
            from FlagEmbedding import FlagReranker

            cache_dir = (
                settings.get("cache_dir")
                or os.getenv("RERANKER_CACHE_DIR")
                or os.getenv("HF_HOME")
                or os.path.expanduser("~/.cache/huggingface")
            )
            try:
                model_path = snapshot_download(
                    model_name,
                    revision=revision,
                    cache_dir=cache_dir,
                    local_files_only=True,
                )
            except Exception:
                # A first production start may not have the model cached yet.
                model_path = snapshot_download(
                    model_name,
                    revision=revision,
                    cache_dir=cache_dir,
                )
            model = FlagReranker(
                model_path,
                use_fp16=device != "cpu",
                devices=device,
                batch_size=batch_size,
                max_length=max_length,
                normalize=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"failed to load reranker {model_name}@{revision}: {exc}"
            ) from exc
        _MODEL_CACHE[cache_key] = model
        return model, {
            "model": model_name,
            "revision": revision,
            "device": device,
        }


def _score(
    model: Any,
    query: str,
    documents: list[Document],
    *,
    batch_size: int,
    max_length: int,
) -> list[float]:
    pairs = [(query, document.page_content) for document in documents]
    scores: list[float] = []
    # ponytail: one shared inference lock; use a model pool only if reranking
    # becomes the measured throughput bottleneck.
    with _INFERENCE_LOCK:
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            try:
                values = model.compute_score(
                    batch,
                    normalize=True,
                    max_length=max_length,
                )
            except TypeError:
                values = model.compute_score(batch, normalize=True)
            if hasattr(values, "tolist"):
                values = values.tolist()
            if not isinstance(values, (list, tuple)):
                values = [values]
            scores.extend(float(value) for value in values)
    if len(scores) != len(documents):
        raise RuntimeError("reranker returned an invalid score count")
    return scores


class RerankingBackend(Protocol):
    """Framework-neutral interface reserved for alternative rerankers."""

    def rerank(self, state: RetrievalState) -> RetrievalState: ...


class CrossEncoderRerankingBackend:
    def rerank(self, state: RetrievalState) -> RetrievalState:
        return _rerank_cross_encoder(state)


def _rerank_cross_encoder(state: RetrievalState) -> RetrievalState:
    started = time.perf_counter()
    documents = list(state.get("retrievedDocuments", []) or [])
    settings = config.get("reranking", {}) or {}
    run_config = state.get("config", {}) or {}
    context_top_k = int(
        run_config.get("context_top_k", settings.get("top_k", 10))
    )
    candidate_k = int(
        run_config.get(
            "candidate_k",
            max(context_top_k * 4, int(settings.get("candidate_k", 64))),
        )
    )
    rerank_top_k = max(
        context_top_k,
        int(run_config.get("rerank_top_k", settings.get("rerank_top_k", 32))),
    )
    if context_top_k <= 0 or candidate_k <= 0 or rerank_top_k <= 0:
        raise ValueError("reranking limits must be positive")

    candidates = documents[:candidate_k]
    override = os.getenv("PAKTON_RERANKER_ENABLED")
    if override is not None:
        normalized = override.strip().lower()
        if normalized not in {"1", "0", "true", "false", "yes", "no", "on", "off"}:
            raise ValueError("PAKTON_RERANKER_ENABLED must be a boolean")
        use_reranker = normalized in {"1", "true", "yes", "on"}
    else:
        use_reranker = bool(settings.get("use_reranker", False))
    telemetry: dict[str, Any] = {
        "enabled": use_reranker,
        "applied": False,
        "model": None,
        "candidate_count": len(candidates),
        "reranked_count": 0,
        "fallback_reason": None,
    }
    ranked = candidates
    if use_reranker and candidates:
        try:
            model, model_info = _load_reranker(settings)
            scores = _score(
                model,
                str(state.get("query") or ""),
                candidates,
                batch_size=int(settings.get("batch_size", 4)),
                max_length=int(settings.get("max_length", 512)),
            )
            ranked = [
                Document(
                    page_content=document.page_content,
                    metadata={**(document.metadata or {}), "rerank_score": score},
                )
                for document, score in zip(candidates, scores)
            ]
            ranked.sort(
                key=lambda document: float(
                    (document.metadata or {}).get("rerank_score", 0.0)
                ),
                reverse=True,
            )
            telemetry.update(
                {
                    "applied": True,
                    **model_info,
                    "reranked_count": len(ranked),
                }
            )
        except Exception as exc:
            telemetry["fallback_reason"] = f"{type(exc).__name__}: {exc}"
            logger.warning("Reranker unavailable; keeping retrieval order: %s", exc)
    telemetry["selected_count"] = min(context_top_k, rerank_top_k, len(ranked))
    telemetry["rerank_top_k"] = rerank_top_k
    telemetry["elapsed_ms"] = (time.perf_counter() - started) * 1000
    return {
        "responseContext": ranked[: telemetry["selected_count"]],
        "reranker_telemetry": telemetry,
    }


def rerank(state: RetrievalState) -> RetrievalState:
    settings = config.get("reranking", {}) or {}
    run_config = state.get("config", {}) or {}
    request_settings = run_config.get("reranking")
    backend = (
        request_settings.get("backend")
        if isinstance(request_settings, dict)
        else run_config.get("reranking_backend")
    ) or settings.get("backend", "cross_encoder")
    backend = str(backend).strip().lower()
    if backend == "llm":
        raise NotImplementedError("reranking.backend=llm is reserved and not implemented")
    if backend != "cross_encoder":
        raise ValueError("reranking.backend must be one of: cross_encoder, llm")
    result = CrossEncoderRerankingBackend().rerank(state)
    telemetry = dict(result.get("reranker_telemetry") or {})
    telemetry["backend"] = backend
    result["reranker_telemetry"] = telemetry
    return result


__all__ = ["CrossEncoderRerankingBackend", "RerankingBackend", "rerank"]

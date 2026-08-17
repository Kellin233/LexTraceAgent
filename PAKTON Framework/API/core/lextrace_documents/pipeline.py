from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from .chunker import DocumentChunker
from .models import DocumentRecord, ProcessingJob, ProcessingStage, utc_now
from .normalizer import DocumentNormalizer
from .parsers import DocumentParseError
from .repository import DocumentRepository
from .storage import DocumentObjectStore
from .structural import (
    StructuralModel,
    StructuralProcessingError,
    build_structure,
)


class DocumentPipeline:
    def __init__(
        self,
        *,
        repository: DocumentRepository,
        storage: DocumentObjectStore,
        parser,
        normalizer: DocumentNormalizer,
        chunker: DocumentChunker,
        structural_model: StructuralModel | None = None,
        max_attempts: int = 3,
        retry_delay_seconds: int = 0,
        on_complete: Callable[[str], None] | None = None,
    ) -> None:
        self.repository = repository
        self.storage = storage
        self.parser = parser
        self.normalizer = normalizer
        self.chunker = chunker
        self.structural_model = structural_model
        if max_attempts <= 0:
            raise ValueError("文档处理最大尝试次数必须为正数")
        self.max_attempts = max_attempts
        self.retry_delay_seconds = max(0, retry_delay_seconds)
        self.on_complete = on_complete

    def process(self, job: ProcessingJob) -> None:
        expected_attempt = job.attempt_count
        record = self.repository.get_document(job.document_id)
        try:
            self._stage(job, record, "parsing", expected_attempt)
            parsed = self.parser.parse(record, self.storage.resolve(record.storage_key))
            reading_order = parsed.parser_diagnostics.get("reading_order", {})
            if int(reading_order.get("reversed_page_count", 0)) > 0:
                record.structure_diagnostics = {
                    "schema_version": 1,
                    "structure_method": "reading_order_failure",
                    "reading_order": reading_order,
                }
                raise DocumentParseError("PDF阅读顺序存在倒序页面")
            if not parsed.full_text:
                self._complete_empty(job, record, expected_attempt)
                return

            self._stage(job, record, "normalizing", expected_attempt)
            parsed = self.normalizer.normalize(parsed)
            if not parsed.full_text:
                self._complete_empty(job, record, expected_attempt)
                return
            parsed_artifact_key = self.storage.put_parsed(record, parsed)

            self._stage(job, record, "chunking", expected_attempt)
            self._stage(job, record, "embedding", expected_attempt)
            if record.requested_parser_mode == "structural":
                build_result, effective_mode, fallback_reason, document_summary = self._structural_or_fallback(
                    record,
                    parsed,
                )
            else:
                build_result = self.chunker.build_naive(record, parsed)
                effective_mode, fallback_reason, document_summary = "naive", "", ""
                record.structure_diagnostics = self._structure_diagnostics(
                    parsed,
                    build_result,
                    structure_method="naive_requested",
                )

            self._stage(job, record, "persisting", expected_attempt)
            record.parsed_artifact_key = parsed_artifact_key
            record.processing_status = "ready"
            record.processing_stage = "completed"
            record.effective_parser_mode = effective_mode
            record.fallback_reason = fallback_reason
            record.document_summary = document_summary
            record.warnings = list(dict.fromkeys([*parsed.warnings, *build_result.warnings]))
            record.parser_backend = parsed.parser_backend
            record.parser_version = parsed.parser_version
            record.ocr_backend = parsed.ocr_backend
            record.ocr_version = parsed.ocr_version
            record.embedding_model = self.chunker.text_model.model_name
            record.embedding_revision = self.chunker.text_model.revision
            record.embedding_dimension = 1024
            record.chunk_count = len(build_result.chunks)
            record.updated_at = utc_now()
            job.status = "completed"
            job.stage = "completed"
            job.locked_at = None
            job.worker_id = ""
            job.error_code = ""
            job.error_message = ""
            job.updated_at = utc_now()
            self.repository.commit_processing(
                job,
                record,
                build_result.chunks,
                expected_attempt=expected_attempt,
            )
            self._notify(record)
        except Exception as exc:
            self._fail(job, record, exc, expected_attempt)

    def _structural_or_fallback(self, record, parsed):
        built = None
        try:
            if parsed.parser_backend == "docling_v2":
                from .docling_v2 import build_v2_structure

                structure = build_v2_structure(parsed)
                result = self.chunker.build_structural(record, parsed, structure)
                record.structure_diagnostics = self._v2_diagnostics(parsed, result, structure)
                return result, "structural", "", ""
            built = build_structure(parsed, self.structural_model)
            try:
                result = self.chunker.build_structural(record, parsed, built.structure)
            except Exception as exc:
                raise StructuralProcessingError(f"结构化Document构建失败: {type(exc).__name__}") from exc
            result.warnings.extend(built.structure.warnings)
            fallback_reason = "; ".join(built.structure.warnings)[:500] if built.method == "rules_fallback" else ""
            record.structure_diagnostics = self._structure_diagnostics(
                parsed,
                result,
                structure_method=built.method,
                built=built,
                fallback_reason=fallback_reason,
            )
            return result, "structural", fallback_reason, ""
        except Exception as exc:
            if parsed.parser_backend == "docling_v2":
                raise
            reason = str(exc).strip()[:500] or type(exc).__name__
            result = self.chunker.build_naive(record, parsed)
            record.structure_diagnostics = self._structure_diagnostics(
                parsed,
                result,
                structure_method="naive_fallback",
                built=built,
                fallback_reason=reason,
                overrides=getattr(exc, "diagnostics", {}),
            )
            return result, "naive", reason, ""

    def _v2_diagnostics(self, parsed, result, structure) -> dict:
        diagnostics = dict(parsed.parser_diagnostics.get("docling_v2", {}))
        spans = sorted(
            (chunk.locator.character_start, chunk.locator.character_end)
            for chunk in result.chunks
            if chunk.locator.character_start is not None and chunk.locator.character_end is not None
        )
        covered = cursor = 0
        for start, end in spans:
            if end <= cursor:
                continue
            covered += end - max(start, cursor)
            cursor = max(cursor, end)
        if any(row.chunk_type != "single_node" for row in result.chunks):
            raise StructuralProcessingError("Docling V2只能生成single_node Chunk")
        if any(len(row.page_content) > self.chunker.chunk_size for row in result.chunks):
            raise StructuralProcessingError(
                f"Docling V2 Chunk超过{self.chunker.chunk_size}字符"
            )
        if covered != len(parsed.full_text):
            raise StructuralProcessingError("Docling V2 Chunk没有完整覆盖规范正文")
        diagnostics.update(
            {
                "schema_version": 2,
                "structure_method": "docling_v2_native",
                "final_section_count": len(structure.sections),
                "local_review": {"triggered": False, "accepted": False},
                "global_review": {"triggered": False, "accepted": False},
                "chunking": {
                    "chunk_count": len(result.chunks),
                    "type_counts": dict(Counter(row.chunk_type for row in result.chunks)),
                    "max_chunk_chars": max((len(row.page_content) for row in result.chunks), default=0),
                    "text_coverage": round(
                        covered / len(parsed.full_text) if parsed.full_text else 0.0,
                        6,
                    ),
                },
            }
        )
        diagnostics["chunk_coverage"] = diagnostics["chunking"]["text_coverage"]
        diagnostics["max_chunk_length"] = diagnostics["chunking"]["max_chunk_chars"]
        return diagnostics

    @staticmethod
    def _structure_diagnostics(
        parsed,
        result,
        *,
        structure_method: str,
        built=None,
        fallback_reason: str = "",
        overrides: dict | None = None,
    ) -> dict:
        chunks = result.chunks
        spans = sorted(
            (
                chunk.locator.character_start,
                chunk.locator.character_end,
            )
            for chunk in chunks
            if chunk.locator.character_start is not None and chunk.locator.character_end is not None
        )
        covered = 0
        cursor = 0
        for start, end in spans:
            if end <= cursor:
                continue
            covered += end - max(start, cursor)
            cursor = max(cursor, end)
        diagnostics = {
            "schema_version": 1,
            "atomic_block_count": sum(bool(node.text.strip()) for node in parsed.nodes),
            "rule_anchor_count": getattr(built, "rule_anchor_count", 0),
            "strong_anchor_count": getattr(built, "strong_anchor_count", 0),
            "final_anchor_count": getattr(built, "final_anchor_count", 0),
            "final_section_count": (len(built.structure.sections) if built is not None else 0),
            "structure_method": structure_method,
            "local_review": {
                "triggered": getattr(built, "local_review_triggered", False),
                "accepted": getattr(built, "local_review_used", False),
                "target_count": getattr(built, "local_review_target_count", 0),
                "modified_count": getattr(built, "local_review_modified_count", 0),
                "failure": getattr(built, "local_review_failure", ""),
            },
            "global_review": {
                "triggered": getattr(built, "global_review_triggered", False),
                "accepted": getattr(built, "global_review_used", False),
                "reasons": list(getattr(built, "global_anomaly_reasons", ())),
                "segment_count": getattr(built, "global_review_segment_count", 0),
                "success_count": getattr(built, "global_review_success_count", 0),
                "failure_count": getattr(built, "global_review_failure_count", 0),
                "uncovered_block_count": getattr(built, "global_review_uncovered_block_count", 0),
                "proposed_modified_count": getattr(built, "global_review_proposed_modified_count", 0),
                "discarded_locked_count": getattr(built, "global_review_discarded_locked_count", 0),
                "modified_count": getattr(built, "global_review_modified_count", 0),
                "changes": getattr(built, "global_review_changes", None) or [],
                "partial_rule_fallback": getattr(built, "global_review_partial_rule_fallback", False),
                "coverage": getattr(built, "global_review_coverage", 0.0),
                "conflicts": getattr(built, "global_review_conflicts", 0),
            },
            "quality": {
                "penalty_before": getattr(built, "quality_penalty_before", 0),
                "penalty_after": getattr(built, "quality_penalty_after", 0),
                "long_heading_count_before": getattr(built, "long_heading_count_before", 0),
                "long_heading_count_after": getattr(built, "long_heading_count_after", 0),
                "low_confidence_heading_count_before": getattr(built, "low_confidence_heading_count_before", 0),
                "low_confidence_heading_count_after": getattr(built, "low_confidence_heading_count_after", 0),
                "strong_anchor_coverage": getattr(built, "strong_anchor_coverage", 0.0),
                "max_section_chars_before": getattr(built, "max_section_chars_before", 0),
                "max_section_chars_after": getattr(built, "max_section_chars_after", 0),
                "trigger_metrics_before": getattr(built, "trigger_metrics_before", None) or {},
                "trigger_metrics_after": getattr(built, "trigger_metrics_after", None) or {},
            },
            "fallback_reason": fallback_reason,
            "reading_order": parsed.parser_diagnostics.get("reading_order", {}),
            "chunking": {
                "chunk_count": len(chunks),
                "type_counts": dict(Counter(chunk.chunk_type for chunk in chunks)),
                "max_chunk_chars": max((len(chunk.page_content) for chunk in chunks), default=0),
                "text_coverage": round(
                    covered / len(parsed.full_text) if parsed.full_text else 0.0,
                    6,
                ),
            },
        }
        override = overrides or {}
        for key in (
            "rule_anchor_count",
            "strong_anchor_count",
            "final_anchor_count",
        ):
            if key in override:
                diagnostics[key] = override[key]
        diagnostics["local_review"].update(
            {
                "triggered": override.get(
                    "local_review_triggered",
                    diagnostics["local_review"]["triggered"],
                ),
                "accepted": override.get(
                    "local_review_accepted",
                    diagnostics["local_review"]["accepted"],
                ),
                "target_count": override.get(
                    "local_review_target_count",
                    diagnostics["local_review"]["target_count"],
                ),
                "modified_count": override.get(
                    "local_review_modified_count",
                    diagnostics["local_review"]["modified_count"],
                ),
                "failure": override.get(
                    "local_review_failure",
                    diagnostics["local_review"]["failure"],
                ),
            }
        )
        diagnostics["global_review"].update(
            {
                "triggered": override.get(
                    "global_review_triggered",
                    diagnostics["global_review"]["triggered"],
                ),
                "accepted": override.get(
                    "global_review_accepted",
                    diagnostics["global_review"]["accepted"],
                ),
                "reasons": override.get(
                    "global_anomaly_reasons",
                    diagnostics["global_review"]["reasons"],
                ),
                "segment_count": override.get(
                    "global_review_segment_count",
                    diagnostics["global_review"]["segment_count"],
                ),
                "success_count": override.get(
                    "global_review_success_count",
                    diagnostics["global_review"]["success_count"],
                ),
                "failure_count": override.get(
                    "global_review_failure_count",
                    diagnostics["global_review"]["failure_count"],
                ),
                "uncovered_block_count": override.get(
                    "global_review_uncovered_block_count",
                    diagnostics["global_review"]["uncovered_block_count"],
                ),
                "proposed_modified_count": override.get(
                    "global_review_proposed_modified_count",
                    diagnostics["global_review"]["proposed_modified_count"],
                ),
                "discarded_locked_count": override.get(
                    "global_review_discarded_locked_count",
                    diagnostics["global_review"]["discarded_locked_count"],
                ),
                "modified_count": override.get(
                    "global_review_modified_count",
                    diagnostics["global_review"]["modified_count"],
                ),
                "changes": override.get(
                    "global_review_changes",
                    diagnostics["global_review"]["changes"],
                ),
                "partial_rule_fallback": override.get(
                    "global_review_partial_rule_fallback",
                    diagnostics["global_review"]["partial_rule_fallback"],
                ),
                "coverage": override.get(
                    "global_review_coverage",
                    diagnostics["global_review"]["coverage"],
                ),
                "conflicts": override.get(
                    "global_review_conflicts",
                    diagnostics["global_review"]["conflicts"],
                ),
            }
        )
        diagnostics["quality"].update(
            {
                "penalty_before": override.get(
                    "quality_penalty_before",
                    diagnostics["quality"]["penalty_before"],
                ),
                "penalty_after": override.get(
                    "quality_penalty_after",
                    diagnostics["quality"]["penalty_after"],
                ),
                "long_heading_count_before": override.get(
                    "long_heading_count_before",
                    diagnostics["quality"]["long_heading_count_before"],
                ),
                "long_heading_count_after": override.get(
                    "long_heading_count_after",
                    diagnostics["quality"]["long_heading_count_after"],
                ),
                "low_confidence_heading_count_before": override.get(
                    "low_confidence_heading_count_before",
                    diagnostics["quality"]["low_confidence_heading_count_before"],
                ),
                "low_confidence_heading_count_after": override.get(
                    "low_confidence_heading_count_after",
                    diagnostics["quality"]["low_confidence_heading_count_after"],
                ),
                "strong_anchor_coverage": override.get(
                    "strong_anchor_coverage",
                    diagnostics["quality"]["strong_anchor_coverage"],
                ),
                "max_section_chars_before": override.get(
                    "max_section_chars_before",
                    diagnostics["quality"]["max_section_chars_before"],
                ),
                "max_section_chars_after": override.get(
                    "max_section_chars_after",
                    diagnostics["quality"]["max_section_chars_after"],
                ),
                "trigger_metrics_before": override.get(
                    "trigger_metrics_before",
                    diagnostics["quality"]["trigger_metrics_before"],
                ),
                "trigger_metrics_after": override.get(
                    "trigger_metrics_after",
                    diagnostics["quality"]["trigger_metrics_after"],
                ),
            }
        )
        return diagnostics

    def _complete_empty(
        self,
        job: ProcessingJob,
        record: DocumentRecord,
        expected_attempt: int,
    ) -> None:
        record.processing_status = "unreadable"
        record.processing_stage = "completed"
        record.chunk_count = 0
        record.structure_diagnostics = {
            "schema_version": 1,
            "structure_method": "unreadable",
            "chunking": {"chunk_count": 0, "type_counts": {}, "max_chunk_chars": 0},
        }
        record.updated_at = utc_now()
        job.status = "completed"
        job.stage = "completed"
        job.locked_at = None
        job.worker_id = ""
        job.error_code = "no_readable_text"
        job.error_message = "文件可打开，但没有获得可用文本"
        job.updated_at = utc_now()
        self.repository.commit_processing(job, record, [], expected_attempt=expected_attempt)
        self._notify(record)

    def _stage(
        self,
        job: ProcessingJob,
        record: DocumentRecord,
        stage: ProcessingStage,
        expected_attempt: int,
    ) -> None:
        job.stage = stage
        job.updated_at = utc_now()
        self.repository.save_job(job, expected_attempt=expected_attempt)
        record.processing_status = "processing"
        record.processing_stage = stage
        record.updated_at = utc_now()
        self.repository.save_document(record)

    def _fail(
        self,
        job: ProcessingJob,
        record: DocumentRecord,
        exc: Exception,
        expected_attempt: int,
    ) -> None:
        job.status = "pending" if job.attempt_count < self.max_attempts else "failed"
        job.stage = "completed"
        job.locked_at = None
        job.worker_id = ""
        job.error_code = self._error_code(exc)
        job.error_message = str(exc).strip()[:1000] or type(exc).__name__
        job.updated_at = utc_now()
        if job.status == "pending":
            job.available_at = (datetime.now(timezone.utc) + timedelta(seconds=self.retry_delay_seconds)).isoformat()
        record.processing_status = "technical_unavailable"
        record.processing_stage = "completed"
        record.chunk_count = 0
        record.updated_at = utc_now()
        try:
            self.repository.commit_processing(job, record, [], expected_attempt=expected_attempt)
        except ValueError:
            # 任务已被新 Worker 领取时，旧 Worker 不得覆盖任何状态或 Chunk。
            return

    def _notify(self, record: DocumentRecord) -> None:
        if self.on_complete:
            self.on_complete(record.document_id)

    @staticmethod
    def _error_code(exc: Exception) -> str:
        text = str(exc).lower()
        if "ocr" in text:
            return "ocr_unavailable"
        if "embedding" in text or "bge" in text:
            return "embedding_unavailable"
        return f"document_{type(exc).__name__.lower()}"[:160]


__all__ = ["DocumentPipeline"]

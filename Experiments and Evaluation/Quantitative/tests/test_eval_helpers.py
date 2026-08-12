from pakton_eval.benchmarks.contractnli import parse_label
from pakton_eval.client import PaktonClient
from run_eval import _select_variants


def test_parse_label_uses_explicit_result_and_rejects_reasoning_labels():
    assert parse_label("Reasoning mentions neutral.\nFinal classification: entailment") == "entailment"
    assert parse_label("The facts suggest neutral, but no result field.") is None
    assert parse_label("Conclusion: CONTRADICTION.") == "contradiction"
    assert parse_label("**Neutral**") == "neutral"
    assert parse_label("Conclusion: unsupported") is None


def test_variant_selection_is_explicit_and_unambiguous():
    assert _select_variants(None, None, "contractnli") == ["hybrid"]
    assert _select_variants("vector", None, "contractnli") == ["vector"]
    assert _select_variants(None, "vector,bm25", "contractnli") == ["vector", "bm25"]
    try:
        _select_variants("vector", "hybrid", "contractnli")
    except ValueError as exc:
        assert "either --mode or --variants" in str(exc)
    else:
        raise AssertionError("mixed --mode/--variants must fail")
    try:
        _select_variants(None, "direct", "legalbenchrag")
    except ValueError as exc:
        assert "Unsupported" in str(exc)
    else:
        raise AssertionError("LegalBench-RAG direct must be rejected")


def test_client_normalizes_tool_calling_status_and_clears_disabled_reason():
    client = PaktonClient(poll_interval=0, poll_timeout=1)
    client._request = lambda *args, **kwargs: {"data": {"task_id": "task-1"}}
    client.wait_for_task = lambda task_id: {
        "task_status": "SUCCESS",
        "task_response": {
            "data": {
                "response": "answer",
                "chunks": [],
                "tool_calling": {
                    "enabled": False,
                    "used": True,
                    "fallback_reason": "stale",
                },
            }
        },
    }

    result = client.research("session-1", "question", variant="hybrid")

    assert result.tool_calling == {
        "enabled": False,
        "used": False,
        "fallback_reason": None,
    }

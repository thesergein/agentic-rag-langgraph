"""Grade node parses scores correctly and drives threshold logic via the graph edge."""

from __future__ import annotations

from unittest.mock import patch

from langchain_core.documents import Document

from agentic_rag.nodes import grade as grade_mod


def _doc(text: str, sid: str = "doc", cid: int = 0) -> Document:
    return Document(page_content=text, metadata={"source": sid, "source_id": sid, "chunk_id": cid})


def test_grade_parses_binary_scores() -> None:
    docs = [_doc("relevant chunk"), _doc("irrelevant noise")]
    state = {"query": "q", "retrieved_docs": docs, "trace": []}

    side_effects = [{"relevant": 1, "reason": "match"}, {"relevant": 0, "reason": "no match"}]
    with patch.object(grade_mod, "call_json", side_effect=side_effects):
        out = grade_mod.grade_node(state)

    assert out["grade_scores"] == [1.0, 0.0]
    assert out["avg_score"] == 0.5
    assert out["trace"][-1]["node"] == "grade"


def test_grade_handles_judge_error_as_zero() -> None:
    docs = [_doc("chunk")]
    state = {"query": "q", "retrieved_docs": docs, "trace": []}
    with patch.object(grade_mod, "call_json", side_effect=RuntimeError("judge down")):
        out = grade_mod.grade_node(state)
    assert out["grade_scores"] == [0.0]
    assert out["avg_score"] == 0.0


def test_grade_empty_docs_gives_zero() -> None:
    out = grade_mod.grade_node({"query": "q", "retrieved_docs": [], "trace": []})
    assert out["grade_scores"] == []
    assert out["avg_score"] == 0.0


def test_threshold_triggers_rewrite_decision() -> None:
    """Integration-lite: verify the graph's conditional edge picks 'rewrite'
    when the score is below threshold and retries remain."""
    from agentic_rag.graph import _decide_after_reflection

    state = {
        "avg_score": 0.4,
        "detected_gaps": [],
        "retry_count": 0,
        "used_secondary_source": False,
        "trace": [],
    }
    assert _decide_after_reflection(state) == "rewrite"

    state["avg_score"] = 0.9
    assert _decide_after_reflection(state) == "generate"

    state["avg_score"] = 0.4
    state["retry_count"] = 5  # exhausted
    state["detected_gaps"] = ["missing data for 2024-03"]
    assert _decide_after_reflection(state) == "websearch"

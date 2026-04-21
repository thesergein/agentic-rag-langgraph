"""End-to-end graph test on a tiny fixture, with all LLM calls mocked.

We do NOT exercise the retrieve node here (that would need a real Chroma store);
instead we inject a fake retrieve and verify the edge logic, gap handling, and
final state shape.
"""

from __future__ import annotations

from unittest.mock import patch

from langchain_core.documents import Document

from agentic_rag.graph import build_graph
from agentic_rag.state import initial_state


def _doc(text: str, sid: str, cid: int = 0) -> Document:
    return Document(page_content=text, metadata={"source": sid, "source_id": sid, "chunk_id": cid})


def _fake_retrieve(state: dict) -> dict:
    docs = [
        _doc("January 2024 vacancy 18.5% asking $52.", "office-lease-market-2024-01", 0),
        _doc("February 2024 vacancy 19.1% asking $51.", "office-lease-market-2024-02", 0),
        _doc("June 2024 vacancy 20.8% asking $48.", "office-lease-market-2024-06", 0),
    ]
    all_docs = list(state.get("all_docs", []))
    for d in docs:
        if d not in all_docs:
            all_docs.append(d)
    trace = list(state.get("trace", []))
    trace.append({"node": "retrieve", "action": "stub", "ms": 1})
    return {"retrieved_docs": docs, "all_docs": all_docs, "trace": trace}


def test_graph_happy_path_no_retries() -> None:
    # All scores = 1, no gaps → one pass → generate
    with (
        patch("agentic_rag.nodes.retrieve.retrieve_node", side_effect=_fake_retrieve),
        patch("agentic_rag.nodes.plan.call_json", return_value={"sub_queries": ["simple"]}),
        patch(
            "agentic_rag.nodes.grade.call_json",
            return_value={"relevant": 1, "reason": "ok"},
        ),
        patch(
            "agentic_rag.nodes.gap_detect.call_json",
            return_value={"required_periods": [], "required_entities": [], "needs_strategy": False},
        ),
        patch("agentic_rag.nodes.generate.get_chat_model") as m_llm,
    ):
        m_llm.return_value.invoke.return_value.content = "Final answer. [office-lease-market-2024-01]"
        app = build_graph().compile()
        out = app.invoke(initial_state("q"), config={"recursion_limit": 15})

    assert out["final_answer"].startswith("Final answer")
    assert out["retry_count"] == 0
    assert out["used_secondary_source"] is False
    assert len(out["citations"]) >= 1


def test_graph_gap_triggers_websearch_fallback() -> None:
    """When gap_detect fires and retries are exhausted, websearch runs once."""

    # Return a non-recoverable gap regardless of rewrites, and exhaust retries quickly
    # by having the rewriter propose the same thing (novelty blocks).
    with (
        patch("agentic_rag.nodes.retrieve.retrieve_node", side_effect=_fake_retrieve),
        patch("agentic_rag.nodes.plan.call_json", return_value={"sub_queries": ["q"]}),
        patch(
            "agentic_rag.nodes.grade.call_json",
            return_value={"relevant": 1, "reason": "ok"},
        ),
        patch(
            "agentic_rag.nodes.gap_detect.call_json",
            return_value={
                "required_periods": ["2024-01", "2024-02", "2024-03", "2024-06"],
                "required_entities": [],
                "needs_strategy": False,
            },
        ),
        patch(
            "agentic_rag.nodes.rewrite.call_json",
            return_value={"rewritten_query": "q"},  # identical → novelty blocks
        ),
        patch("agentic_rag.nodes.websearch._run_tavily", return_value=[
            _doc("March 2024 data: vacancy 19.8% asking $50.", "tavily_0", -1)
        ]),
        patch("agentic_rag.nodes.generate.get_chat_model") as m_llm,
    ):
        m_llm.return_value.invoke.return_value.content = "Answer citing websearch."
        app = build_graph().compile()
        out = app.invoke(initial_state("monthly trend Jan-June 2024"), config={"recursion_limit": 15})

    assert out["used_secondary_source"] is True
    assert any(t.get("node") == "websearch" for t in out["trace"])

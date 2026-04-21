"""gap_detect must flag missing periods present in the query but absent from docs."""

from __future__ import annotations

from unittest.mock import patch

from langchain_core.documents import Document

from agentic_rag.nodes import gap_detect as gap_mod


def _month_doc(key: str) -> Document:
    return Document(
        page_content=f"Office market report for {key}. Vacancy data and rents.",
        metadata={"source": f"office-lease-market-{key}.md", "source_id": f"office-lease-market-{key}", "chunk_id": 0},
    )


def test_missing_march_is_flagged() -> None:
    docs = [_month_doc("2024-01"), _month_doc("2024-02"), _month_doc("2024-04"), _month_doc("2024-05"), _month_doc("2024-06")]
    state = {
        "query": "trend over January through June 2024",
        "retrieved_docs": docs,
        "trace": [],
    }
    required = ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06"]
    with patch.object(
        gap_mod,
        "call_json",
        return_value={
            "required_periods": required,
            "required_entities": [],
            "needs_strategy": True,
        },
    ):
        out = gap_mod.gap_detect_node(state)

    assert any("2024-03" in g for g in out["detected_gaps"])
    # All other periods are covered either in content or source_id
    assert not any("2024-01" in g for g in out["detected_gaps"])


def test_full_coverage_yields_no_gaps() -> None:
    docs = [_month_doc("2024-01"), _month_doc("2024-02")]
    state = {"query": "Jan Feb 2024 office trend", "retrieved_docs": docs, "trace": []}
    with patch.object(
        gap_mod,
        "call_json",
        return_value={
            "required_periods": ["2024-01", "2024-02"],
            "required_entities": [],
            "needs_strategy": False,
        },
    ):
        out = gap_mod.gap_detect_node(state)
    assert out["detected_gaps"] == []


def test_entity_gap_flagged() -> None:
    docs = [_month_doc("2024-05")]
    state = {"query": "what is BlackRock doing in office?", "retrieved_docs": docs, "trace": []}
    with patch.object(
        gap_mod,
        "call_json",
        return_value={
            "required_periods": [],
            "required_entities": ["BlackRock"],
            "needs_strategy": False,
        },
    ):
        out = gap_mod.gap_detect_node(state)
    assert any("BlackRock" in g for g in out["detected_gaps"])


def test_periods_regex_captures_named_months() -> None:
    text = "In March 2024 and also April 2024 things happened."
    periods = gap_mod._periods_in(text)
    assert "2024-03" in periods
    assert "2024-04" in periods

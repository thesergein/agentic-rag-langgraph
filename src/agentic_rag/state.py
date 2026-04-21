"""Graph state passed between nodes."""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict, total=False):
    """Full state for the agentic RAG graph.

    `total=False` so nodes can patch subsets without worrying about unset keys
    during partial updates returned from LangGraph nodes.
    """

    # --- Inputs ---
    query: str

    # --- Planning ---
    sub_queries: list[str]
    current_sub_query: str
    sub_query_index: int

    # --- Retrieval ---
    retrieved_docs: list[Document]
    # Cumulative pool across sub-queries; `retrieved_docs` is the current sub-query pool.
    all_docs: list[Document]

    # --- Reflection ---
    grade_scores: list[float]
    avg_score: float
    detected_gaps: list[str]

    # --- Loop control ---
    retry_count: int
    rewrite_history: list[str]
    used_secondary_source: bool

    # --- Output ---
    final_answer: str
    citations: list[dict[str, Any]]

    # --- Observability ---
    trace: list[dict[str, Any]]


def initial_state(query: str) -> GraphState:
    return GraphState(
        query=query,
        sub_queries=[],
        current_sub_query="",
        sub_query_index=0,
        retrieved_docs=[],
        all_docs=[],
        grade_scores=[],
        avg_score=0.0,
        detected_gaps=[],
        retry_count=0,
        rewrite_history=[],
        used_secondary_source=False,
        final_answer="",
        citations=[],
        trace=[],
    )

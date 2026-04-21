"""LangGraph assembly.

Topology:

    plan ─► retrieve ─► grade ─► gap_detect ─► [decide]
                                                 │
                       ┌─────────────────────────┼─────────────────────┐
                       ▼                         ▼                     ▼
                   generate                  rewrite                websearch
                                                 │                     │
                                                 └──► retrieve (loop)  ▼
                                                                    generate

Hard caps:
- `retry_count < max_retries` before allowing another rewrite.
- Compiled with `recursion_limit=15`.
- Novelty check inside `rewrite` can short-circuit directly to `websearch`.
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from .config import get_settings
from .nodes.gap_detect import gap_detect_node
from .nodes.generate import generate_node
from .nodes.grade import grade_node
from .nodes.plan import plan_node
from .nodes.retrieve import retrieve_node
from .nodes.rewrite import rewrite_node
from .nodes.websearch import websearch_node
from .state import GraphState, initial_state


def _decide_after_reflection(state: GraphState) -> str:
    settings = get_settings()
    avg = float(state.get("avg_score", 0.0))
    gaps = state.get("detected_gaps", [])
    retries = int(state.get("retry_count", 0))
    used_web = bool(state.get("used_secondary_source", False))

    # If a previous rewrite aborted due to novelty-check duplicate, skip to websearch.
    trace = state.get("trace", [])
    last_rewrite = next((t for t in reversed(trace) if t.get("node") == "rewrite"), None)
    if last_rewrite and last_rewrite.get("next_hint") == "websearch" and not used_web:
        return "websearch"

    healthy_score = avg >= settings.grade_threshold
    no_gaps = not gaps

    if healthy_score and no_gaps:
        return "generate"
    if retries < settings.max_retries:
        return "rewrite"
    if gaps and not used_web:
        return "websearch"
    return "generate"


def _decide_after_rewrite(state: GraphState) -> str:
    trace = state.get("trace", [])
    last_rewrite = next((t for t in reversed(trace) if t.get("node") == "rewrite"), None)
    used_web = bool(state.get("used_secondary_source", False))
    if last_rewrite and last_rewrite.get("next_hint") == "websearch" and not used_web:
        return "websearch"
    return "retrieve"


def build_graph() -> StateGraph:
    g = StateGraph(GraphState)

    g.add_node("plan", plan_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade", grade_node)
    g.add_node("gap_detect", gap_detect_node)
    g.add_node("rewrite", rewrite_node)
    g.add_node("websearch", websearch_node)
    g.add_node("generate", generate_node)

    g.set_entry_point("plan")
    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_edge("grade", "gap_detect")

    g.add_conditional_edges(
        "gap_detect",
        _decide_after_reflection,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "websearch": "websearch",
        },
    )

    # rewrite either goes back to retrieve, or jumps directly to websearch when
    # the rewrite failed the novelty check.
    g.add_conditional_edges(
        "rewrite",
        _decide_after_rewrite,
        {"retrieve": "retrieve", "websearch": "websearch"},
    )

    g.add_edge("websearch", "generate")
    g.add_edge("generate", END)
    return g


def compile_graph():
    return build_graph().compile()


def run_query(query: str) -> GraphState:
    """End-to-end helper used by CLI and evals."""
    settings = get_settings()
    app = compile_graph()
    state = initial_state(query)
    result = app.invoke(state, config={"recursion_limit": settings.recursion_limit})
    return result

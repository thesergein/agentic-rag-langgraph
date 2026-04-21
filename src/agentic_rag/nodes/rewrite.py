"""rewrite node — reformulate the query using failure reason + history.

Pattern: **Reflection** + **Planning** (replans sub-queries).

Hard rules:
- Increment retry_count.
- Append the NEW (rewritten) query to rewrite_history.
- Novelty check: if cosine(new_embed, any_prior_embed) > threshold, abort and
  signal the graph to jump straight to websearch. Prevents infinite loops on
  near-duplicate reformulations.
"""

from __future__ import annotations

import time

from ..config import get_settings
from ..embeddings import cosine_similarity, get_embeddings
from ..llm import call_json
from ..state import GraphState

REWRITE_SYSTEM = """You are a query rewriter for a retrieval system.

The previous retrieval failed to fully answer the user's question. Rewrite the
question to improve retrieval. Use the failure reason to decide how.

Guidelines:
- Target the MISSING information specifically.
- Add clarifying entities, dates, or synonyms.
- Do not simply repeat the original — the rewrite must be meaningfully different.
- Preserve the user's intent.

Return ONLY valid JSON:
{"rewritten_query": "..."}
"""


def _build_reason(state: GraphState) -> str:
    reasons: list[str] = []
    gaps = state.get("detected_gaps", [])
    if gaps:
        reasons.append("Gaps detected: " + "; ".join(gaps))
    avg = state.get("avg_score", 0.0)
    thresh = get_settings().grade_threshold
    if avg < thresh:
        reasons.append(f"Low average relevance score ({avg:.2f} < {thresh})")
    if not reasons:
        reasons.append("Retrieved content did not cover the question.")
    return " ".join(reasons)


def _build_prompt(state: GraphState, reason: str) -> str:
    history = state.get("rewrite_history", [])
    history_block = (
        "Previous attempts (avoid paraphrasing these):\n" + "\n".join(f"- {h}" for h in history)
        if history
        else "Previous attempts: (none)"
    )
    return f"""{REWRITE_SYSTEM}

Original question: {state["query"]}

Failure reason: {reason}

{history_block}

JSON:"""


def _novelty_ok(new_q: str, history: list[str], threshold: float) -> tuple[bool, float]:
    if not history:
        return True, 0.0
    emb = get_embeddings()
    new_vec = emb.embed_query(new_q)
    max_sim = 0.0
    for prior in history:
        sim = cosine_similarity(new_vec, emb.embed_query(prior))
        if sim > max_sim:
            max_sim = sim
    return (max_sim <= threshold, max_sim)


def rewrite_node(state: GraphState) -> GraphState:
    started = time.time()
    settings = get_settings()
    reason = _build_reason(state)

    try:
        parsed = call_json(_build_prompt(state, reason))
        new_query = str(parsed.get("rewritten_query", "")).strip()
    except Exception as exc:
        new_query = ""
        parsed = {"error": str(exc)}

    # Fallback if rewriter returned nothing
    if not new_query:
        new_query = state["query"]

    history = list(state.get("rewrite_history", []))
    ok, max_sim = _novelty_ok(new_query, history, settings.novelty_cosine_threshold)
    aborted_as_duplicate = not ok

    # Replan sub-queries using the rewritten text (simple: one sub-query = new query
    # when we're in recovery mode; the full planner runs at the top of the graph).
    history.append(new_query)

    trace = list(state.get("trace", []))
    trace.append(
        {
            "node": "rewrite",
            "action": "reformulate",
            "reason": reason,
            "new_query": new_query,
            "max_prior_cosine": max_sim,
            "novelty_ok": ok,
            "aborted_as_duplicate": aborted_as_duplicate,
            "ms": int((time.time() - started) * 1000),
        }
    )

    update: GraphState = {
        "rewrite_history": history,
        "retry_count": int(state.get("retry_count", 0)) + 1,
        "sub_queries": [new_query],
        "current_sub_query": new_query,
        "sub_query_index": 0,
        "trace": trace,
    }
    if aborted_as_duplicate:
        # Flag in trace so the conditional edge can read it if needed.
        trace[-1]["next_hint"] = "websearch"
    return update

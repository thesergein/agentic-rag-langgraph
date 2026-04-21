"""grade node — LLM-as-judge scores each retrieved chunk for relevance.

Pattern: **Reflection**.

Per-chunk binary score (0 or 1). `avg_score` is the fraction of relevant chunks.
Threshold comparison happens in the graph edge, not here — this node's single
responsibility is producing scores.
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.documents import Document

from ..llm import call_json
from ..state import GraphState

GRADE_SYSTEM = """You are a strict relevance judge for a retrieval system.

Given a user question and a candidate document chunk, decide whether the chunk
contains information that directly helps answer the question. Mere topical
adjacency ("both about office leases") is NOT enough — the chunk must contain
facts, numbers, or statements that would appear in the answer.

Return ONLY valid JSON:
{"relevant": 0 or 1, "reason": "one short phrase"}
"""


def _grade_one(query: str, chunk: Document) -> tuple[int, str]:
    prompt = f"""{GRADE_SYSTEM}

Question: {query}

Chunk (source={chunk.metadata.get("source", "?")}):
\"\"\"
{chunk.page_content}
\"\"\"

JSON:"""
    try:
        parsed: Any = call_json(prompt)
        rel = int(parsed.get("relevant", 0))
        rel = 1 if rel >= 1 else 0
        reason = str(parsed.get("reason", ""))[:120]
    except Exception as exc:
        rel, reason = 0, f"grader_error:{exc}"
    return rel, reason


def grade_node(state: GraphState) -> GraphState:
    started = time.time()
    query = state["query"]
    docs: list[Document] = state.get("retrieved_docs", [])

    scores: list[float] = []
    reasons: list[str] = []
    for d in docs:
        s, r = _grade_one(query, d)
        scores.append(float(s))
        reasons.append(r)

    avg = sum(scores) / len(scores) if scores else 0.0

    trace = list(state.get("trace", []))
    trace.append(
        {
            "node": "grade",
            "action": "score_chunks",
            "n_docs": len(docs),
            "scores": scores,
            "avg_score": avg,
            "sample_reasons": reasons[:3],
            "ms": int((time.time() - started) * 1000),
        }
    )
    return {
        "grade_scores": scores,
        "avg_score": avg,
        "trace": trace,
    }

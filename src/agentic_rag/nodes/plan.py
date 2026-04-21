"""plan node — decomposes the user query into 1-4 focused sub-queries.

Pattern: **Planning**.

A single factual lookup should yield one sub-query; comparative, temporal, or
strategy questions should yield 2-4 sub-queries that collectively cover intent.
"""

from __future__ import annotations

import time

from ..llm import call_json
from ..state import GraphState

PLAN_SYSTEM = """You are a query planner for a retrieval system. Decompose the user's
question into 1 to 4 focused, self-contained sub-queries that together fully cover
what the user asked. Rules:

- 1 sub-query for simple single-fact lookups.
- 2-4 sub-queries for comparative, temporal, multi-entity, or strategy-implication questions.
- Each sub-query must be answerable on its own — no pronouns referring to other sub-queries.
- Keep each sub-query short (under 20 words).
- Preserve any date ranges, entity names, or numeric constraints from the original.

Return ONLY valid JSON matching this schema:
{"sub_queries": ["...", "..."]}
"""


def build_prompt(query: str) -> str:
    return f"""{PLAN_SYSTEM}

Original question: {query}

JSON:"""


def plan_node(state: GraphState) -> GraphState:
    started = time.time()
    query = state["query"]
    try:
        parsed = call_json(build_prompt(query))
        sub_queries = [q.strip() for q in parsed.get("sub_queries", []) if q and isinstance(q, str)]
    except Exception as exc:
        # Fallback: single sub-query = original. Never block the graph on planner failure.
        sub_queries = [query]
        parsed = {"error": str(exc)}

    if not sub_queries:
        sub_queries = [query]

    trace = list(state.get("trace", []))
    trace.append(
        {
            "node": "plan",
            "action": "decompose",
            "input_query": query,
            "sub_queries": sub_queries,
            "ms": int((time.time() - started) * 1000),
        }
    )
    return {
        "sub_queries": sub_queries,
        "current_sub_query": sub_queries[0],
        "sub_query_index": 0,
        "trace": trace,
    }

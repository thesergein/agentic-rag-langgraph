"""gap_detect node — detects temporal/entity coverage gaps in the retrieved pool.

Pattern: **Reflection**.

This is the secret sauce on the demo query: with the March 2024 report missing
from the corpus, gap_detect must flag "missing data for 2024-03" so the graph
routes to websearch.

The node asks the LLM to extract required entities/dates from the question and
then checks which are covered by the retrieved chunks. We keep the
implementation deterministic where possible (string / regex matching) and only
use the LLM to extract the *requirements* from the question.
"""

from __future__ import annotations

import re
import time
from typing import Any

from langchain_core.documents import Document

from ..llm import call_json
from ..state import GraphState

GAP_EXTRACT_SYSTEM = """You are analyzing a user question to extract coverage requirements.

Identify:
1. Required time periods (months, quarters, years) that the answer must cover.
2. Required named entities (companies, products, regions) the answer must cover.
3. Whether the answer needs strategic/recommendation content.

For time periods, expand ranges: "past 6 months, April 2024 reference" → list all
6 months explicitly in YYYY-MM form using the reference as the current month.

Return ONLY valid JSON:
{"required_periods": ["2024-01", ...], "required_entities": [...], "needs_strategy": true/false}

If the question has no time constraint, return an empty list for required_periods.
"""


PERIOD_REGEX = re.compile(r"\b(20\d{2})-(0[1-9]|1[0-2])\b")
MONTH_NAME_REGEX = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(20\d{2})\b",
    re.IGNORECASE,
)

MONTH_NAME_TO_NUM = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}


def _periods_in(text: str) -> set[str]:
    out: set[str] = set()
    for y, m in PERIOD_REGEX.findall(text):
        out.add(f"{y}-{m}")
    for name, year in MONTH_NAME_REGEX.findall(text):
        n = MONTH_NAME_TO_NUM[name.lower()]
        out.add(f"{year}-{n}")
    return out


def _extract_requirements(query: str) -> dict[str, Any]:
    prompt = f"""{GAP_EXTRACT_SYSTEM}

Today's reference month is 2024-06 (assume all "past N months" questions are relative to this).

Question: {query}

JSON:"""
    try:
        parsed = call_json(prompt)
        return {
            "required_periods": [str(p) for p in parsed.get("required_periods", [])],
            "required_entities": [str(e) for e in parsed.get("required_entities", [])],
            "needs_strategy": bool(parsed.get("needs_strategy", False)),
        }
    except Exception:
        return {"required_periods": [], "required_entities": [], "needs_strategy": False}


def _covered_periods(docs: list[Document]) -> set[str]:
    covered: set[str] = set()
    for d in docs:
        covered |= _periods_in(d.page_content)
        covered |= _periods_in(str(d.metadata.get("source_id", "")))
    return covered


def _covered_entities(docs: list[Document], required: list[str]) -> set[str]:
    body = "\n".join(d.page_content.lower() for d in docs)
    return {e for e in required if e.lower() in body}


def gap_detect_node(state: GraphState) -> GraphState:
    started = time.time()
    query = state["query"]
    docs: list[Document] = state.get("retrieved_docs", [])

    req = _extract_requirements(query)
    covered_p = _covered_periods(docs)
    missing_periods = [p for p in req["required_periods"] if p not in covered_p]

    covered_e = _covered_entities(docs, req["required_entities"])
    missing_entities = [e for e in req["required_entities"] if e not in covered_e]

    gaps: list[str] = []
    gaps.extend(f"missing data for {p}" for p in missing_periods)
    gaps.extend(f"missing entity coverage for {e}" for e in missing_entities)

    trace = list(state.get("trace", []))
    trace.append(
        {
            "node": "gap_detect",
            "action": "check_coverage",
            "required_periods": req["required_periods"],
            "covered_periods": sorted(covered_p),
            "missing_periods": missing_periods,
            "missing_entities": missing_entities,
            "gaps": gaps,
            "ms": int((time.time() - started) * 1000),
        }
    )
    return {
        "detected_gaps": gaps,
        "trace": trace,
    }

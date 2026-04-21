"""websearch node — Tavily fallback when the local corpus cannot answer.

Pattern: **Tool Use** (secondary source).

Only invoked once per run. If Tavily is not configured, emits a placeholder
document explaining the gap so `generate` can still produce an honest answer.
"""

from __future__ import annotations

import time

from langchain_core.documents import Document

from ..config import get_settings
from ..state import GraphState

TAVILY_MAX_RESULTS = 5


def _run_tavily(query: str) -> list[Document]:
    settings = get_settings()
    if not settings.tavily_api_key:
        return [
            Document(
                page_content=(
                    "WEBSEARCH UNAVAILABLE: Tavily API key not configured. "
                    "The system detected a coverage gap but could not fall back to the web. "
                    f"Unanswered query: {query}"
                ),
                metadata={
                    "source": "websearch_unavailable",
                    "source_id": "websearch_unavailable",
                    "chunk_id": -1,
                },
            )
        ]

    from tavily import TavilyClient

    client = TavilyClient(api_key=settings.tavily_api_key)
    resp = client.search(query=query, max_results=TAVILY_MAX_RESULTS, search_depth="advanced")
    docs: list[Document] = []
    for i, item in enumerate(resp.get("results", [])):
        url = item.get("url", "")
        title = item.get("title", "")
        content = item.get("content", "")
        docs.append(
            Document(
                page_content=f"[{title}]\n{content}",
                metadata={
                    "source": url or f"tavily_result_{i}",
                    "source_id": f"tavily_{i}",
                    "chunk_id": -1 - i,
                    "url": url,
                    "title": title,
                },
            )
        )
    return docs


def websearch_node(state: GraphState) -> GraphState:
    started = time.time()
    # Build a specific search query from the outstanding gaps, or fall back to
    # the latest rewritten query / original.
    gaps = state.get("detected_gaps", [])
    rewrite_history = state.get("rewrite_history", [])

    if gaps:
        focus = "; ".join(gaps)
        base = state["query"]
        search_query = f"{base} ({focus})"
    elif rewrite_history:
        search_query = rewrite_history[-1]
    else:
        search_query = state["query"]

    web_docs = _run_tavily(search_query)

    all_docs = list(state.get("all_docs", []))
    all_docs.extend(web_docs)

    retrieved_docs = list(state.get("retrieved_docs", []))
    retrieved_docs.extend(web_docs)

    trace = list(state.get("trace", []))
    trace.append(
        {
            "node": "websearch",
            "action": "tavily_search",
            "query": search_query,
            "n_results": len(web_docs),
            "ms": int((time.time() - started) * 1000),
        }
    )

    return {
        "retrieved_docs": retrieved_docs,
        "all_docs": all_docs,
        "used_secondary_source": True,
        "trace": trace,
    }

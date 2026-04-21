"""retrieve node — vector retrieval from Chroma.

Pattern: **Tool Use** (vector store).

Retrieves top-k chunks across ALL sub-queries and deduplicates by chunk_id.
This keeps the rest of the graph simple: grade / gap_detect / generate operate
on a single pool per loop iteration.
"""

from __future__ import annotations

import time

from langchain_core.documents import Document

from ..config import get_settings
from ..ingest import open_index
from ..state import GraphState


def _dedup(docs: list[Document]) -> list[Document]:
    seen: set[tuple[str, int]] = set()
    out: list[Document] = []
    for d in docs:
        key = (d.metadata.get("source_id", ""), int(d.metadata.get("chunk_id", -1)))
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


def retrieve_node(state: GraphState) -> GraphState:
    started = time.time()
    settings = get_settings()
    store = open_index()

    # Use all current sub_queries; fall back to original query if plan empty.
    queries = state.get("sub_queries") or [state["query"]]
    k = settings.retrieval_top_k

    hits: list[Document] = []
    for q in queries:
        hits.extend(store.similarity_search(q, k=k))

    deduped = _dedup(hits)

    trace = list(state.get("trace", []))
    trace.append(
        {
            "node": "retrieve",
            "action": "vector_search",
            "queries": list(queries),
            "raw_hits": len(hits),
            "unique_docs": len(deduped),
            "ms": int((time.time() - started) * 1000),
        }
    )
    all_docs = list(state.get("all_docs", []))
    # Append novel docs to the cumulative pool (used for final generation).
    seen_keys = {
        (d.metadata.get("source_id", ""), int(d.metadata.get("chunk_id", -1))) for d in all_docs
    }
    for d in deduped:
        key = (d.metadata.get("source_id", ""), int(d.metadata.get("chunk_id", -1)))
        if key not in seen_keys:
            all_docs.append(d)
            seen_keys.add(key)

    return {
        "retrieved_docs": deduped,
        "all_docs": all_docs,
        "trace": trace,
    }

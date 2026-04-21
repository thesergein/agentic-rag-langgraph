"""generate node — final synthesis with inline citations.

Pattern: **Multi-Agent Collaboration** (this node is the orchestrator's voice,
synthesizing outputs from the upstream specialist nodes).
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.documents import Document

from ..llm import get_chat_model
from ..state import GraphState

GENERATE_SYSTEM = """You are a senior analyst synthesizing a final answer from retrieved documents.

Rules:
- Ground every factual claim in a source chunk. Cite inline with `[source_id]`.
- If the question asks for strategy or implications, include 2-3 concrete
  recommendations in a short final paragraph titled "Recommendations:".
- If the retrieved material has gaps or was supplemented via websearch, state
  this explicitly in one sentence — be honest, not performative.
- Prefer specific numbers over generic adjectives.
- Do not invent sources. Only cite the source_ids provided below.

Response format:
<main answer, ~150-300 words, with inline [source_id] citations>

Recommendations:
- ...
- ...
- ...
"""


def _format_context(docs: list[Document]) -> tuple[str, list[dict[str, Any]]]:
    lines: list[str] = []
    citations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for d in docs:
        sid = str(d.metadata.get("source_id", "unknown"))
        if sid in seen:
            # still include chunk text but avoid duplicating citation records
            lines.append(f"[{sid}] {d.page_content}")
            continue
        seen.add(sid)
        lines.append(f"[{sid}] {d.page_content}")
        citations.append(
            {
                "source_id": sid,
                "source": d.metadata.get("source", ""),
                "url": d.metadata.get("url", ""),
                "title": d.metadata.get("title", ""),
            }
        )
    return "\n\n".join(lines), citations


def generate_node(state: GraphState) -> GraphState:
    started = time.time()
    docs: list[Document] = state.get("all_docs") or state.get("retrieved_docs", [])
    context, citations = _format_context(docs)

    used_websearch = state.get("used_secondary_source", False)
    gaps = state.get("detected_gaps", [])

    qualifier = ""
    if gaps or used_websearch:
        qualifier = (
            "\n\nNote on coverage: the primary corpus had gaps"
            + (f" ({'; '.join(gaps)})" if gaps else "")
            + ("; this answer incorporates websearch results." if used_websearch else ".")
        )

    prompt = f"""{GENERATE_SYSTEM}

User question: {state["query"]}

Retrieved source chunks:
{context}
{qualifier}

Now write the final answer."""
    llm = get_chat_model(temperature=0.2)
    response = llm.invoke(prompt)
    answer = response.content if hasattr(response, "content") else str(response)
    if isinstance(answer, list):
        answer = "".join(p if isinstance(p, str) else p.get("text", "") for p in answer)

    trace = list(state.get("trace", []))
    trace.append(
        {
            "node": "generate",
            "action": "synthesize",
            "n_citations": len(citations),
            "used_websearch": used_websearch,
            "gaps_at_generate": gaps,
            "ms": int((time.time() - started) * 1000),
        }
    )
    return {
        "final_answer": str(answer).strip(),
        "citations": citations,
        "trace": trace,
    }

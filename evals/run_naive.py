"""Naive baseline: top-k retrieval + single LLM generate, no grading, no rewrite.

Writes per-question records to `evals/runs/naive.jsonl` for metrics.py.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer
from rich.console import Console

from agentic_rag.config import get_settings
from agentic_rag.ingest import open_index
from agentic_rag.llm import get_chat_model

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "evals" / "runs"
QA_PATH = REPO_ROOT / "data" / "eval" / "qa_set.jsonl"

console = Console()

NAIVE_SYSTEM = """You are a retrieval-augmented assistant. Answer the user question using
ONLY the provided source chunks. Cite inline with [source_id]. If the sources do
not contain the answer, say so briefly."""


def run(limit: int | None = None, out_path: Path | None = None) -> Path:
    settings = get_settings()
    store = open_index()
    llm = get_chat_model(temperature=0.0)

    out = out_path or (RUNS_DIR / "naive.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)

    with QA_PATH.open() as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    if limit is not None:
        records = records[:limit]

    written = 0
    with out.open("w") as wfh:
        for rec in records:
            started = time.time()
            docs = store.similarity_search(rec["question"], k=settings.retrieval_top_k)
            context_lines = [f"[{d.metadata.get('source_id', '?')}] {d.page_content}" for d in docs]
            prompt = f"""{NAIVE_SYSTEM}

Question: {rec['question']}

Sources:
{chr(10).join(context_lines)}

Answer:"""
            resp = llm.invoke(prompt)
            ans = resp.content if hasattr(resp, "content") else str(resp)
            if isinstance(ans, list):
                ans = "".join(p if isinstance(p, str) else p.get("text", "") for p in ans)
            result = {
                "id": rec["id"],
                "type": rec["type"],
                "question": rec["question"],
                "ground_truth": rec["ground_truth"],
                "expected_sources": rec["expected_sources"],
                "answer": str(ans).strip(),
                "retrieved_source_ids": sorted({d.metadata.get("source_id", "") for d in docs}),
                "contexts": [d.page_content for d in docs],
                "ms": int((time.time() - started) * 1000),
                "retry_count": 0,
                "used_secondary_source": False,
                "detected_gaps": [],
                "aborted_rewrites": 0,
            }
            wfh.write(json.dumps(result) + "\n")
            written += 1
            console.print(f"[naive] {rec['id']}: {int(time.time() - started)}s")
    console.print(f"[green]Wrote {written} naive records to {out}[/green]")
    return out


def main(limit: int | None = typer.Option(None, help="Limit number of questions")) -> None:
    run(limit=limit)


if __name__ == "__main__":
    typer.run(main)

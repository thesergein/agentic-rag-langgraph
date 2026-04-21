"""Agentic full-graph runner for eval.

Writes per-question records to `evals/runs/agentic.jsonl` for metrics.py.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer
from rich.console import Console

from agentic_rag.graph import run_query

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "evals" / "runs"
QA_PATH = REPO_ROOT / "data" / "eval" / "qa_set.jsonl"

console = Console()


def run(limit: int | None = None, out_path: Path | None = None) -> Path:
    out = out_path or (RUNS_DIR / "agentic.jsonl")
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
            try:
                state = run_query(rec["question"])
            except Exception as exc:
                console.print(f"[red][agentic] {rec['id']} failed: {exc}[/red]")
                state = {
                    "final_answer": f"[error] {exc}",
                    "all_docs": [],
                    "retry_count": 0,
                    "used_secondary_source": False,
                    "detected_gaps": [],
                    "trace": [],
                    "citations": [],
                }
            docs = state.get("all_docs") or state.get("retrieved_docs", [])
            retrieved_ids = sorted({str(d.metadata.get("source_id", "")) for d in docs})
            aborted = sum(
                1
                for t in state.get("trace", [])
                if t.get("node") == "rewrite" and t.get("aborted_as_duplicate")
            )
            result = {
                "id": rec["id"],
                "type": rec["type"],
                "question": rec["question"],
                "ground_truth": rec["ground_truth"],
                "expected_sources": rec["expected_sources"],
                "answer": state.get("final_answer", ""),
                "retrieved_source_ids": retrieved_ids,
                "contexts": [d.page_content for d in docs],
                "ms": int((time.time() - started) * 1000),
                "retry_count": int(state.get("retry_count", 0)),
                "used_secondary_source": bool(state.get("used_secondary_source", False)),
                "detected_gaps": list(state.get("detected_gaps", [])),
                "aborted_rewrites": aborted,
            }
            wfh.write(json.dumps(result) + "\n")
            written += 1
            console.print(
                f"[agentic] {rec['id']}: retries={result['retry_count']} "
                f"web={result['used_secondary_source']} gaps={len(result['detected_gaps'])}"
            )
    console.print(f"[green]Wrote {written} agentic records to {out}[/green]")
    return out


def main(limit: int | None = typer.Option(None, help="Limit number of questions")) -> None:
    run(limit=limit)


if __name__ == "__main__":
    typer.run(main)

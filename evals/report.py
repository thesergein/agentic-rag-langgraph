"""Compose a human-readable comparison report into evals/RESULTS.md."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console

from .metrics import AggregateMetrics, aggregate, load_records, to_dict

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "evals" / "runs"
OUT = REPO_ROOT / "evals" / "RESULTS.md"

console = Console()


def _row(label: str, naive: float, agentic: float) -> str:
    delta = agentic - naive
    pct = f"{(delta / naive * 100):+.1f}%" if naive > 0 else "n/a"
    return f"| {label} | {naive:.3f} | {agentic:.3f} | {delta:+.3f} | {pct} |"


def render(naive: AggregateMetrics, agentic: AggregateMetrics) -> str:
    n_d = to_dict(naive)
    a_d = to_dict(agentic)
    lines = [
        "# Evaluation Results — Naive vs. Agentic",
        "",
        f"- Q/A set size: {naive.n} (naive) / {agentic.n} (agentic)",
        "",
        "## Answer quality",
        "",
        "| Metric | Naive | Agentic | Δ | % |",
        "|---|---:|---:|---:|---:|",
        _row("faithfulness", n_d["faithfulness"], a_d["faithfulness"]),
        _row("answer_relevancy", n_d["answer_relevancy"], a_d["answer_relevancy"]),
        _row("context_precision", n_d["context_precision"], a_d["context_precision"]),
        _row("aggregate_quality", n_d["aggregate_quality"], a_d["aggregate_quality"]),
        "",
        "## Process metrics (agentic only)",
        "",
        f"- `avg_retry_count`: {agentic.avg_retry_count}",
        f"- `source_coverage`: {agentic.source_coverage}",
        f"- `gap_detection_precision`: {agentic.gap_detection_precision}",
        f"- `loop_break_rate`: {agentic.loop_break_rate}",
        "",
        "## Process metrics (naive reference)",
        "",
        f"- `source_coverage`: {naive.source_coverage}",
        "",
        "## Interpretation",
        "",
        "Aggregate quality = mean of faithfulness / answer_relevancy / context_precision.",
        "RAGAS scoring is used when `ragas` + LLM are available; otherwise token-overlap "
        "fallbacks produce comparable relative signal (not directly comparable to RAGAS paper numbers).",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    naive_path = RUNS_DIR / "naive.jsonl"
    agentic_path = RUNS_DIR / "agentic.jsonl"
    if not naive_path.exists() or not agentic_path.exists():
        raise SystemExit(
            f"Missing eval run outputs. Run `python -m evals.run_naive` and "
            f"`python -m evals.run_agentic` first.\n"
            f"Looked for: {naive_path}, {agentic_path}"
        )
    naive = aggregate(load_records(naive_path))
    agentic = aggregate(load_records(agentic_path))
    report = render(naive, agentic)
    OUT.write_text(report)
    console.print(report)
    console.print(f"[green]Wrote {OUT}[/green]")


if __name__ == "__main__":
    main()

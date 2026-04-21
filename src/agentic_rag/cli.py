"""`arag` CLI — ask questions, see the agent think."""

from __future__ import annotations

from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from .graph import run_query

app = typer.Typer(add_completion=False, help="Agentic RAG CLI")
console = Console()


def _render_trace(trace: list[dict[str, Any]]) -> Tree:
    root = Tree("[bold]Trace[/bold]")
    for step in trace:
        node = step.get("node", "?")
        action = step.get("action", "")
        ms = step.get("ms", 0)
        label = f"[cyan]{node}[/cyan] · {action} · {ms}ms"
        branch = root.add(label)
        for k, v in step.items():
            if k in {"node", "action", "ms"}:
                continue
            rendered = v
            if isinstance(v, list) and len(v) > 6:
                rendered = [*v[:6], "..."]
            branch.add(f"[dim]{k}[/dim]: {rendered}")
    return root


def _render_state_summary(state: Any) -> Table:
    tbl = Table(title="State summary", show_lines=False)
    tbl.add_column("key", style="bold")
    tbl.add_column("value")
    tbl.add_row("sub_queries", str(state.get("sub_queries", [])))
    tbl.add_row("avg_score", f"{state.get('avg_score', 0.0):.2f}")
    tbl.add_row("retry_count", str(state.get("retry_count", 0)))
    tbl.add_row("detected_gaps", str(state.get("detected_gaps", [])))
    tbl.add_row("used_secondary_source", str(state.get("used_secondary_source", False)))
    tbl.add_row("n_docs_pool", str(len(state.get("all_docs", []))))
    tbl.add_row("n_citations", str(len(state.get("citations", []))))
    return tbl


@app.command()
def ask(
    query: str = typer.Argument(..., help="User question"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Print trace tree"),
) -> None:
    """Ask the agentic RAG system a question."""
    console.print(Panel.fit(f"[bold]Question:[/bold] {query}", border_style="magenta"))
    result = run_query(query)

    if verbose:
        console.print(_render_trace(result.get("trace", [])))
        console.print(_render_state_summary(result))

    console.print(Panel(result.get("final_answer", ""), title="Answer", border_style="green"))

    citations = result.get("citations", [])
    if citations:
        cit_tbl = Table(title="Citations")
        cit_tbl.add_column("source_id")
        cit_tbl.add_column("source")
        cit_tbl.add_column("url")
        for c in citations:
            cit_tbl.add_row(str(c.get("source_id", "")), str(c.get("source", "")), str(c.get("url", "")))
        console.print(cit_tbl)


if __name__ == "__main__":
    app()

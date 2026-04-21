"""Metrics aggregation: RAGAS quality + process metrics.

RAGAS computation is optional — if `ragas` is missing or the judge LLM is
unreachable, we compute a deterministic fallback quality score based on
substring overlap with `ground_truth` and source-coverage. This keeps the repo
demoable without the full RAGAS stack online.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class AggregateMetrics:
    n: int
    # Quality (RAGAS or fallback)
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    aggregate_quality: float  # mean of the three
    # Process
    avg_retry_count: float
    source_coverage: float
    gap_detection_precision: float
    loop_break_rate: float


def load_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _normalize_answer(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _token_overlap(a: str, b: str) -> float:
    """Cheap proxy for answer_relevancy / faithfulness when RAGAS unavailable."""
    a_tokens = set(re.findall(r"[a-z0-9]+", _normalize_answer(a)))
    b_tokens = set(re.findall(r"[a-z0-9]+", _normalize_answer(b)))
    if not a_tokens or not b_tokens:
        return 0.0
    inter = a_tokens & b_tokens
    return len(inter) / max(len(b_tokens), 1)


def _source_coverage(retrieved: list[str], expected: list[str]) -> float:
    if not expected:
        return 1.0
    retr = set(retrieved)
    exp = set(expected)
    # "websearch" expected sources get credit when the agent used the secondary source.
    # Caller precomputes this substitution; here we only do direct set overlap.
    hit = len(exp & retr)
    return hit / len(exp)


def _record_source_coverage(rec: dict[str, Any]) -> float:
    expected = set(rec.get("expected_sources", []))
    retrieved = set(rec.get("retrieved_source_ids", []))
    if "websearch" in expected and rec.get("used_secondary_source"):
        expected = expected - {"websearch"}
        retrieved = retrieved | {"websearch"}
    if not expected:
        return 1.0
    return len(expected & retrieved) / len(expected)


def _fallback_quality(rec: dict[str, Any]) -> tuple[float, float, float]:
    """(faithfulness, answer_relevancy, context_precision) without RAGAS.

    - faithfulness: token overlap between answer and the ground_truth.
    - answer_relevancy: ratio of ground_truth keywords appearing in the answer.
    - context_precision: what fraction of retrieved docs overlap expected sources.
    """
    ans = rec.get("answer", "")
    gt = rec.get("ground_truth", "")
    faith = _token_overlap(ans, gt)
    rel = _token_overlap(gt, ans)
    # context_precision fallback: use source_coverage as a proxy
    cp = _record_source_coverage(rec)
    return faith, rel, cp


def _try_ragas(records: list[dict[str, Any]]) -> tuple[float, float, float] | None:
    """Return (faithfulness, answer_relevancy, context_precision) means via RAGAS.

    Returns None if RAGAS or the judge LLM is unavailable.
    """
    try:
        from datasets import Dataset
        from langchain_openai import ChatOpenAI
        from ragas import evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import answer_relevancy, context_precision, faithfulness

        from agentic_rag.config import get_settings

        settings = get_settings()
        if not settings.openrouter_api_key:
            return None
        judge_llm = LangchainLLMWrapper(
            ChatOpenAI(
                model=settings.openrouter_model,
                temperature=0.0,
                api_key=settings.openrouter_api_key,
                base_url=settings.openrouter_base_url,
            )
        )
        ds = Dataset.from_list(
            [
                {
                    "question": r["question"],
                    "answer": r["answer"],
                    "contexts": r.get("contexts", []) or ["(no context)"],
                    "ground_truth": r["ground_truth"],
                }
                for r in records
            ]
        )
        result = evaluate(
            ds,
            metrics=[faithfulness, answer_relevancy, context_precision],
            llm=judge_llm,
        )
        scores = result.to_pandas()
        return (
            float(scores["faithfulness"].mean()),
            float(scores["answer_relevancy"].mean()),
            float(scores["context_precision"].mean()),
        )
    except Exception:
        return None


def aggregate(records: list[dict[str, Any]], use_ragas: bool = True) -> AggregateMetrics:
    n = len(records)
    if n == 0:
        return AggregateMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    faiths: list[float] = []
    rels: list[float] = []
    cps: list[float] = []
    ragas_means = _try_ragas(records) if use_ragas else None

    if ragas_means is not None:
        faiths = [ragas_means[0]] * n
        rels = [ragas_means[1]] * n
        cps = [ragas_means[2]] * n
    else:
        for r in records:
            f, rel, cp = _fallback_quality(r)
            faiths.append(f)
            rels.append(rel)
            cps.append(cp)

    faith_mean = sum(faiths) / n
    rel_mean = sum(rels) / n
    cp_mean = sum(cps) / n
    aggregate_q = (faith_mean + rel_mean + cp_mean) / 3.0

    retries = [int(r.get("retry_count", 0)) for r in records]
    src_coverage = [_record_source_coverage(r) for r in records]

    # gap_detection_precision: fraction of flagged gaps that were real.
    # "Real" = question type is 'gap' OR expected_sources includes 'websearch'.
    real_gap_hits = 0
    flagged = 0
    for r in records:
        if r.get("detected_gaps"):
            flagged += 1
            is_real_gap = r["type"] == "gap" or "websearch" in r.get("expected_sources", [])
            if is_real_gap:
                real_gap_hits += 1
    gap_precision = (real_gap_hits / flagged) if flagged else 1.0

    # loop_break_rate: fraction of runs that aborted a rewrite for novelty.
    breaks = sum(1 for r in records if int(r.get("aborted_rewrites", 0)) > 0)
    loop_break_rate = breaks / n

    return AggregateMetrics(
        n=n,
        faithfulness=round(faith_mean, 3),
        answer_relevancy=round(rel_mean, 3),
        context_precision=round(cp_mean, 3),
        aggregate_quality=round(aggregate_q, 3),
        avg_retry_count=round(sum(retries) / n, 2),
        source_coverage=round(sum(src_coverage) / n, 3),
        gap_detection_precision=round(gap_precision, 3),
        loop_break_rate=round(loop_break_rate, 3),
    )


def to_dict(m: AggregateMetrics) -> dict[str, Any]:
    return asdict(m)

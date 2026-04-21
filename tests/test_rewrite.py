"""Rewrite node novelty check: duplicates are blocked and force websearch."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from agentic_rag.nodes import rewrite as rewrite_mod


class _FakeEmb:
    """Deterministic fake embedder: identical strings → identical vectors."""

    def embed_query(self, text: str) -> list[float]:
        seed = sum(ord(c) for c in text.strip().lower())
        rng = np.random.default_rng(seed)
        v = rng.normal(size=384).astype(np.float32)
        v /= np.linalg.norm(v) or 1.0
        return v.tolist()


def test_novelty_check_blocks_near_duplicate() -> None:
    state = {
        "query": "how did rents change?",
        "detected_gaps": ["missing data for 2024-03"],
        "avg_score": 0.2,
        "rewrite_history": ["how did rents change in the first half of 2024?"],
        "retry_count": 1,
        "trace": [],
    }
    # Rewriter proposes a near-duplicate of the history entry.
    with (
        patch.object(
            rewrite_mod,
            "call_json",
            return_value={"rewritten_query": "how did rents change in the first half of 2024?"},
        ),
        patch.object(rewrite_mod, "get_embeddings", return_value=_FakeEmb()),
    ):
        out = rewrite_mod.rewrite_node(state)
    assert out["retry_count"] == 2
    step = out["trace"][-1]
    assert step["aborted_as_duplicate"] is True
    assert step["next_hint"] == "websearch"


def test_novel_rewrite_is_accepted() -> None:
    state = {
        "query": "how did rents change?",
        "detected_gaps": [],
        "avg_score": 0.3,
        "rewrite_history": ["unrelated prior attempt"],
        "retry_count": 0,
        "trace": [],
    }
    with (
        patch.object(
            rewrite_mod,
            "call_json",
            return_value={"rewritten_query": "what was the March 2024 vacancy rate?"},
        ),
        patch.object(rewrite_mod, "get_embeddings", return_value=_FakeEmb()),
    ):
        out = rewrite_mod.rewrite_node(state)
    step = out["trace"][-1]
    assert step["aborted_as_duplicate"] is False
    assert "what was the March 2024 vacancy rate?" in out["rewrite_history"]
    assert out["current_sub_query"] == "what was the March 2024 vacancy rate?"


def test_rewriter_failure_falls_back_to_original() -> None:
    state = {
        "query": "fallback test",
        "rewrite_history": [],
        "detected_gaps": [],
        "avg_score": 0.0,
        "retry_count": 0,
        "trace": [],
    }
    with (
        patch.object(rewrite_mod, "call_json", side_effect=RuntimeError("down")),
        patch.object(rewrite_mod, "get_embeddings", return_value=_FakeEmb()),
    ):
        out = rewrite_mod.rewrite_node(state)
    assert out["current_sub_query"] == "fallback test"

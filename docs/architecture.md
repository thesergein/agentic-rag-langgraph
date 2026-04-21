# Architecture

## Graph topology

```mermaid
flowchart TD
    start([user query]) --> plan
    plan --> retrieve
    retrieve --> grade
    grade --> gap_detect
    gap_detect -->|healthy score + no gaps| generate
    gap_detect -->|low score or gaps,<br/>retries < 3| rewrite
    gap_detect -->|retries exhausted,<br/>gaps remain| websearch
    rewrite -->|new query| retrieve
    rewrite -.->|novelty check fails:<br/>near-duplicate rewrite| websearch
    websearch --> generate
    generate --> done([final answer])
```

## Node contracts

| Node | Pattern(s) | Input | Output |
|---|---|---|---|
| `plan` | Planning | `query` | `sub_queries[1..4]`, `current_sub_query` |
| `retrieve` | Tool Use (vector store) | `sub_queries` | `retrieved_docs`, `all_docs` (cumulative) |
| `grade` | Reflection | `retrieved_docs` | `grade_scores[]`, `avg_score` |
| `gap_detect` | Reflection | `query`, `retrieved_docs` | `detected_gaps[]` |
| `rewrite` | Reflection + Planning | `query`, `rewrite_history`, gap reasons | new `sub_queries`, incremented `retry_count` |
| `websearch` | Tool Use (secondary source) | `query` or gaps | web `Document`s appended, `used_secondary_source=True` |
| `generate` | Multi-Agent Collaboration | `all_docs` | `final_answer`, `citations` |

## Loop control

Three mechanisms combine to make the system self-limiting:

1. **Retry cap**: `retry_count < MAX_RETRIES` (default 3). Enforced in `_decide_after_reflection`.
2. **Recursion limit**: graph compiled with `recursion_limit=15` — a LangGraph-level hard stop.
3. **Novelty check**: `rewrite` embeds the candidate query and each entry in `rewrite_history`. If any cosine similarity > `NOVELTY_COSINE_THRESHOLD` (default 0.9), the rewrite is marked as a near-duplicate and `_decide_after_rewrite` jumps straight to `websearch` rather than wasting another retrieval loop.

## State shape

See `src/agentic_rag/state.py`. Key invariants:

- `all_docs` is append-only across the run; `retrieved_docs` is the current pool that `grade` and `gap_detect` operate on.
- `trace` records every node entry: `{node, action, ms, ...node-specific fields}`. Each node writes exactly one trace entry.
- `rewrite_history` never contains the original query — only the rewritten variants.

## Four agentic patterns

- **Planning** → `plan` (and indirectly `rewrite` when it replans sub-queries).
- **Reflection** → `grade` + `gap_detect` — two complementary quality checks; one measures chunk relevance, the other measures coverage requirements extracted from the query.
- **Tool Use** → `retrieve` (primary: Chroma vector store) + `websearch` (secondary: Tavily).
- **Multi-Agent Collaboration** → the orchestrator graph itself; each node is a narrowly-scoped LLM agent and the graph coordinates them.

## Eval methodology

- `data/eval/qa_set.jsonl` contains 30 Q/A pairs — 10 single-hop factual, 10 comparative/temporal, 10 gap-inducing (require the deliberately-missing March 2024 report or out-of-corpus content).
- `evals/run_naive.py` runs the baseline: top-k retrieval + single generate, no grading, no rewrite, no fallback.
- `evals/run_agentic.py` runs the full graph.
- `evals/metrics.py` computes:
  - **Quality**: RAGAS `faithfulness`, `answer_relevancy`, `context_precision` when RAGAS + an LLM judge are available; deterministic token-overlap fallbacks otherwise.
  - **Process**: `avg_retry_count`, `source_coverage`, `gap_detection_precision`, `loop_break_rate`.
- `evals/report.py` renders `evals/RESULTS.md`.

## Configuration surface

Everything tunable lives in `.env` (see `.env.example`):

| Env | Default | Effect |
|---|---|---|
| `GRADE_THRESHOLD` | 0.7 | Minimum `avg_score` to skip rewrite. |
| `MAX_RETRIES` | 3 | Hard cap on rewrite loops. |
| `NOVELTY_COSINE_THRESHOLD` | 0.9 | Above this, rewrites are rejected as near-duplicates. |
| `OPENROUTER_MODEL` | openai/gpt-4o-mini | Judge + planner + writer LLM. |
| `EMBEDDING_MODEL` | BAAI/bge-small-en-v1.5 | Retrieval + novelty-check embeddings. |
| `CHROMA_PERSIST_DIR` | `./.chroma` | Vector store persistence path. |

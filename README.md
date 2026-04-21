# Agentic RAG — LangGraph Reference Implementation

> **Classic RAG is a search tool. Agentic RAG is a reasoning system.**
> This repo is a clone-and-run reference implementation of self-correcting retrieval with
> LangGraph: planning → retrieval → **quality grading** → **gap detection** → query
> rewriting with a **novelty check** → **secondary-source fallback** → synthesis with
> citations. All the loops are bounded (≤ 3 rewrites, recursion limit 15). A bundled
> eval set compares it head-to-head against naive RAG.

## Architecture

```mermaid
flowchart TD
    start([user query]) --> plan
    plan --> retrieve
    retrieve --> grade
    grade --> gap_detect
    gap_detect -->|healthy score + no gaps| generate
    gap_detect -->|low score OR gaps,<br/>retries < 3| rewrite
    gap_detect -->|retries exhausted,<br/>gaps remain| websearch
    rewrite -->|new query| retrieve
    rewrite -.->|novelty check fails:<br/>near-duplicate| websearch
    websearch --> generate
    generate --> done([final answer])
```

See [`docs/architecture.md`](docs/architecture.md) for node contracts and full state shape.

## Four agentic patterns — where they live

| Pattern | Node(s) |
|---|---|
| **Planning** | `plan` (decomposes into 1-4 sub-queries); also `rewrite` replans on failure |
| **Reflection** | `grade` (per-chunk relevance score) + `gap_detect` (coverage of required periods/entities) |
| **Tool Use** | `retrieve` (Chroma vector store) + `websearch` (Tavily as secondary source) |
| **Multi-Agent Collaboration** | the orchestrator graph itself — each node is a narrowly-scoped LLM agent |

## Quickstart

```bash
git clone https://github.com/<you>/agentic-rag-langgraph
cd agentic-rag-langgraph

# Python 3.11 + uv
uv sync --extra dev

# Credentials
cp .env.example .env
# Fill in: OPENROUTER_API_KEY (required), TAVILY_API_KEY (optional — enables
# real websearch fallback; without it the gap is detected but the fallback
# emits a placeholder doc)

# Build the vector index from the bundled corpus
make ingest

# Watch it think
make demo
```

Requirements: Python 3.11, ~2 GB RAM for the embedding model (`BAAI/bge-small-en-v1.5`,
downloaded on first use), and an [OpenRouter](https://openrouter.ai) account for the
LLM (default model: `openai/gpt-4o-mini`, ~$0.15/M input tokens).

## The demo scenario

The bundled corpus is 8 synthetic markdown reports about the office-lease market
(5 monthly 2024 reports + 2 annual outlooks + 1 competitor memo). **The March 2024
monthly report is deliberately missing** — it's the temporal gap the agent must
detect.

The demo query (hardcoded in `make demo`):

> "How have office lease prices shifted over the past 6 months, and what does
> that mean for our strategy?"

Expected behavior:

1. `plan` → 2-3 sub-queries (price trend, drivers, strategic implications).
2. `retrieve` → misses March in the corpus.
3. `gap_detect` → flags `missing data for 2024-03`.
4. `rewrite` → targets the March gap specifically; the novelty check blocks any
   near-duplicate reformulation.
5. `websearch` → Tavily fetches March data (or emits a placeholder doc if
   `TAVILY_API_KEY` is empty).
6. `generate` → synthesizes a grounded answer with citations and 2-3 concrete
   recommendations.

### Example trace (illustrative)

This is the *shape* of what `make demo` prints, rendered inline here for people
skimming the repo on GitHub. Numbers will differ on your run. Actual output is
a `rich` tree with timings per node.

```
Trace
├── plan · decompose · 820ms
│   sub_queries: ['How have Class A office asking rents changed Jan-Jun 2024?',
│                 'What drove office market shifts in H1 2024?',
│                 'What are the strategic implications for our office portfolio?']
├── retrieve · vector_search · 220ms
│   raw_hits: 18 · unique_docs: 12
├── grade · score_chunks · 4600ms
│   avg_score: 0.75 · n_docs: 12
├── gap_detect · check_coverage · 910ms
│   required_periods: ['2024-01','2024-02','2024-03','2024-04','2024-05','2024-06']
│   covered_periods:  ['2024-01','2024-02','2024-04','2024-05','2024-06']
│   missing_periods:  ['2024-03']
│   gaps: ['missing data for 2024-03']
├── rewrite · reformulate · 900ms
│   reason: 'Gaps detected: missing data for 2024-03'
│   new_query: 'US office lease vacancy and asking rents in March 2024'
│   max_prior_cosine: 0.00 · novelty_ok: True
├── retrieve · vector_search · 200ms
├── grade · score_chunks · 4200ms
│   avg_score: 0.58
├── gap_detect · check_coverage · 880ms
│   missing_periods: ['2024-03']   # still missing — corpus has no March doc
├── rewrite · reformulate · 880ms
│   new_query: 'March 2024 commercial office market report United States'
│   max_prior_cosine: 0.78 · novelty_ok: True
├── retrieve · vector_search · 190ms
├── grade · score_chunks · 4100ms
│   avg_score: 0.55
├── gap_detect · check_coverage · 850ms
│   missing_periods: ['2024-03']   # retries now exhausted
├── websearch · tavily_search · 1200ms
│   query: '...past 6 months... (missing data for 2024-03)'
│   n_results: 5
└── generate · synthesize · 2300ms
    n_citations: 7 · used_websearch: True

Answer
Class A office asking rents declined steadily from ~$52/sqft in January 2024
[office-lease-market-2024-01] to ~$48/sqft in June 2024
[office-lease-market-2024-06], a ~7.7% drop. Vacancy climbed 230bps to 20.8%
over the same window [office-lease-market-2024-06]. March 2024 data,
missing from the internal corpus, showed continued softening
[tavily_0]...

Recommendations:
- Wait for Q3/Q4 distressed Class B inventory from Acme's disposition
  program [acme-realty-strategic-memo] before allocating capital.
- Negotiate 18-month free rent on any new 10-year commitments
  [2024-annual-office-outlook].
- Accelerate our own Class B dispositions before the competitive supply lands.
```

(Marked illustrative because this README wasn't generated from a live LLM run.
Run `make demo` to produce your own trace.)

## Evaluation

`data/eval/qa_set.jsonl` contains 30 question/answer pairs across three types:

- 10 **simple** (single-hop factual lookups)
- 10 **comparative** (multi-hop, cross-document reasoning)
- 10 **gap** (require the missing March report or information not in the corpus)

```bash
make eval
```

This runs both pipelines and writes `evals/RESULTS.md` with a naive-vs-agentic
comparison on:

- **Quality**: RAGAS `faithfulness`, `answer_relevancy`, `context_precision`
  (falls back to deterministic token-overlap scoring if RAGAS or the judge LLM
  is unavailable).
- **Process**: `avg_retry_count`, `source_coverage`, `gap_detection_precision`,
  `loop_break_rate`.

This repo does not commit `evals/RESULTS.md` — the spec target is **agentic ≥
+25% aggregate quality vs. naive**. Run `make eval` locally to produce it.

## How it works

- **State** (`src/agentic_rag/state.py`) is a `TypedDict` carrying the query,
  current sub-queries, retrieved pool, grades, gaps, retry counters, rewrite
  history, citations, and a `trace` list appended to by every node.

- **Nodes** (`src/agentic_rag/nodes/`) each write exactly one trace entry so
  the CLI / evals can reconstruct what happened without instrumentation.

- **Loop control**:
  1. `retry_count < MAX_RETRIES` (default 3) is the soft cap.
  2. Graph compiled with `recursion_limit=15` is the hard cap.
  3. The **novelty check** inside `rewrite` embeds the new query and each entry
     in `rewrite_history`; if cosine similarity exceeds `NOVELTY_COSINE_THRESHOLD`
     (default 0.9), the rewrite is marked as a near-duplicate and the edge logic
     jumps straight to `websearch`. This prevents thrashing on semantically
     equivalent reformulations.

- **Gap detection** extracts required periods (YYYY-MM) and entities from the
  query via a structured-output LLM call, then does deterministic substring /
  regex matching against the retrieved chunks. LLM-as-judge for requirements
  extraction only; coverage checking is code.

## Known limitations

- **Cost scales with retries.** A single-hop question costs ~2 LLM calls; a
  full loop with rewrite + websearch is ~15. Budget accordingly at scale.
- **Grader is LLM-as-judge, which is noisy.** Binary relevance labels swing
  with temperature; the threshold is a blunt instrument. A production version
  should use cross-encoder rerankers for the relevance signal and reserve the
  LLM for higher-order judgement.
- **No step-level attribution.** Citations are document-level, not sentence-level.
  We know which chunks contributed to the answer but not which phrases.
- **Gap detection relies on structured keys** (YYYY-MM, named entities).
  Semantic gaps ("the answer is missing a causal explanation") are out of scope.

## Repo layout

```
agentic-rag-langgraph/
├── docs/architecture.md
├── data/
│   ├── raw/           # 8 committed sample docs (March 2024 deliberately omitted)
│   └── eval/          # 30 Q/A eval set
├── src/agentic_rag/
│   ├── config.py  state.py  llm.py  embeddings.py  ingest.py
│   ├── graph.py   cli.py
│   └── nodes/{plan,retrieve,grade,gap_detect,rewrite,websearch,generate}.py
├── evals/{run_naive,run_agentic,metrics,report}.py
├── tests/             # all LLM/embedding calls mocked — no network for CI
└── scripts/generate_sample_data.py
```

## Credits

- [LangGraph](https://langchain-ai.github.io/langgraph/) — the state machine.
- [RAGAS](https://docs.ragas.io/) — the quality metrics.
- [BAAI bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) — the
  retrieval embeddings.
- The LinkedIn post that inspired the reference implementation ("Classic RAG
  is a search tool. Agentic RAG is a reasoning system.").

MIT licensed — see [`LICENSE`](LICENSE).

.PHONY: install ingest demo eval test lint typecheck clean sample-data

UV ?= uv
PY ?= $(UV) run
DEMO_QUERY := "How have office lease prices shifted over the past 6 months, and what does that mean for our strategy?"

install:
	$(UV) sync --extra dev

sample-data:
	$(PY) python scripts/generate_sample_data.py

ingest:
	$(PY) python -m agentic_rag.ingest

demo:
	$(PY) python -m agentic_rag.cli ask $(DEMO_QUERY) --verbose

eval:
	$(PY) python -m evals.run_naive
	$(PY) python -m evals.run_agentic
	$(PY) python -m evals.report

test:
	$(PY) pytest -q

lint:
	$(PY) ruff check src tests evals

typecheck:
	$(PY) mypy src/agentic_rag

clean:
	rm -rf .chroma/ evals/runs/ evals/RESULTS.md
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name .pytest_cache -prune -exec rm -rf {} +
	find . -type d -name .ruff_cache -prune -exec rm -rf {} +
	find . -type d -name .mypy_cache -prune -exec rm -rf {} +

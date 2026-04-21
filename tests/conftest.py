"""Pytest configuration — ensure `src/` is importable and set test-mode env."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Provide dummy keys so config doesn't blow up where it checks for presence.
os.environ.setdefault("OPENROUTER_API_KEY", "test-dummy")
os.environ.setdefault("TAVILY_API_KEY", "")

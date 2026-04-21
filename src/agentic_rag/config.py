"""Runtime configuration loaded from env / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Project-wide configuration."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM (OpenRouter, OpenAI-compatible API) ---
    openrouter_api_key: str | None = Field(default=None)
    openrouter_model: str = Field(default="openai/gpt-4o-mini")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1")

    # --- Secondary source ---
    tavily_api_key: str | None = Field(default=None)

    # --- Embeddings + vector store ---
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    chroma_persist_dir: str = Field(default=str(REPO_ROOT / ".chroma"))
    chroma_collection: str = Field(default="agentic_rag")

    # --- Graph control ---
    grade_threshold: float = Field(default=0.7)
    max_retries: int = Field(default=3)
    novelty_cosine_threshold: float = Field(default=0.9)
    retrieval_top_k: int = Field(default=6)
    recursion_limit: int = Field(default=15)

    # --- Paths ---
    data_raw_dir: str = Field(default=str(REPO_ROOT / "data" / "raw"))
    data_eval_dir: str = Field(default=str(REPO_ROOT / "data" / "eval"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

"""OpenRouter-backed LLM client (OpenAI-compatible)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from .config import get_settings


@lru_cache(maxsize=4)
def get_chat_model(temperature: float = 0.0, model: str | None = None) -> ChatOpenAI:
    """Return a ChatOpenAI wired to OpenRouter.

    Caches by (temperature, model) so the same config reuses the same client.
    """
    settings = get_settings()
    if not settings.openrouter_api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and fill it in."
        )
    return ChatOpenAI(
        model=model or settings.openrouter_model,
        temperature=temperature,
        api_key=SecretStr(settings.openrouter_api_key),
        base_url=settings.openrouter_base_url,
        default_headers={
            "HTTP-Referer": "https://github.com/agentic-rag-langgraph",
            "X-Title": "Agentic RAG (LangGraph)",
        },
    )


def call_json(prompt: str, *, temperature: float = 0.0, model: str | None = None) -> Any:
    """Call the LLM with a prompt and parse the response as JSON.

    Used by grade / plan / gap_detect nodes that need structured output.
    Forgiving: strips markdown fences if the model wraps the JSON in them.
    """
    import json
    import re

    llm = get_chat_model(temperature=temperature, model=model)
    response = llm.invoke(prompt)
    raw = response.content if hasattr(response, "content") else str(response)
    if isinstance(raw, list):
        raw = "".join(part if isinstance(part, str) else part.get("text", "") for part in raw)
    cleaned = raw.strip()
    # strip ```json ... ``` fences
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    return json.loads(cleaned)

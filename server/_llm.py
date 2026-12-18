"""Shared LLM client for tool servers.

memento passes the active provider to every tool server through
MEMENTO_LLM_* variables, so vision / extraction tools use the same model the
agent runs on (Ollama, vLLM, OpenAI, …). Falls back to OPENAI_* when a server
is launched on its own.
"""

import os

from openai import AsyncOpenAI


def llm_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=os.getenv("MEMENTO_LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "not-needed",
        base_url=os.getenv("MEMENTO_LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
    )


def llm_model() -> str:
    return os.getenv("MEMENTO_LLM_MODEL") or "gpt-4.1"


def vision_model() -> str:
    return os.getenv("MEMENTO_VISION_MODEL") or llm_model()

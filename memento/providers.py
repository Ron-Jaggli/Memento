"""Provider registry and chat backends.

Every provider is reached through an OpenAI-compatible chat-completions API,
except Ollama, which uses its native /api/chat endpoint so that the context
window (num_ctx) can be set per request instead of silently truncating.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx
from openai import AsyncAzureOpenAI, AsyncOpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    key_env: Optional[str]  # None = no key needed
    default_model: Optional[str]  # None = ask the server which model is loaded
    local: bool = False
    ctx: int = 128_000  # default context budget (tokens)
    max_out: int = 8192
    help: str = ""


PROVIDERS: Dict[str, Provider] = {p.name: p for p in [
    # --- local / open-source servers -------------------------------------
    Provider("ollama", "http://localhost:11434", None, "qwen3:8b", local=True, ctx=16384, max_out=4096,
             help="Ollama (pacman -S ollama-cuda)"),
    Provider("vllm", "http://localhost:8000/v1", None, None, local=True, ctx=32768, max_out=4096,
             help="vLLM OpenAI server (vllm serve <model>)"),
    Provider("llamacpp", "http://localhost:8080/v1", None, None, local=True, ctx=16384, max_out=4096,
             help="llama.cpp llama-server (run with --jinja for tool calls)"),
    Provider("lmstudio", "http://localhost:1234/v1", None, None, local=True, ctx=16384, max_out=4096,
             help="LM Studio local server"),
    # --- hosted open-weight models ----------------------------------------
    Provider("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "qwen/qwen3-235b-a22b-2507",
             help="OpenRouter (hundreds of open models)"),
    Provider("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile",
             help="Groq"),
    Provider("together", "https://api.together.xyz/v1", "TOGETHER_API_KEY", "meta-llama/Llama-3.3-70B-Instruct-Turbo",
             help="Together AI"),
    Provider("deepseek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "deepseek-chat",
             help="DeepSeek"),
    Provider("mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY", "mistral-large-latest",
             help="Mistral"),
    # --- proprietary ------------------------------------------------------
    Provider("openai", "https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4.1", max_out=16000,
             help="OpenAI"),
    Provider("anthropic", "https://api.anthropic.com/v1/", "ANTHROPIC_API_KEY", "claude-sonnet-5-5",
             help="Anthropic (OpenAI-compatible endpoint)"),
    Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY",
             "gemini-2.5-flash", help="Google Gemini"),
    Provider("azure", "", "AZURE_OPENAI_API_KEY", "gpt-4.1", max_out=16000,
             help="Azure OpenAI (AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_VERSION)"),
    # --- anything else ----------------------------------------------------
    Provider("custom", "", "MEMENTO_CUSTOM_API_KEY", None, ctx=32768, max_out=4096,
             help="Any OpenAI-compatible endpoint (--base-url)"),
]}


class ProviderError(RuntimeError):
    pass


def base_url_for(p: Provider, override: Optional[str] = None) -> str:
    url = override or os.getenv(f"MEMENTO_{p.name.upper()}_BASE_URL") or p.base_url
    if p.name == "custom" and not url:
        raise ProviderError("--custom needs --base-url URL (or MEMENTO_CUSTOM_BASE_URL)")
    return url


def api_key_for(p: Provider) -> str:
    if not p.key_env:
        return os.getenv(f"MEMENTO_{p.name.upper()}_API_KEY", "not-needed")
    key = os.getenv(p.key_env)
    if not key:
        if p.name == "custom":
            return "not-needed"
        raise ProviderError(f"{p.help} needs {p.key_env}; add it to ~/.config/memento/.env or export it")
    return key


def openai_compat_url(p: Provider, base_url: str) -> str:
    """URL that tool servers (and the OpenAI SDK) should use for this provider."""
    if p.name == "ollama":
        return base_url.rstrip("/") + "/v1"
    return base_url


# --------------------------------------------------------------------------- #
#  Response cleanup
# --------------------------------------------------------------------------- #
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: Optional[str]) -> str:
    """Remove <think>…</think> blocks emitted by reasoning models (qwen3, deepseek-r1…)."""
    if not text:
        return ""
    text = _THINK_RE.sub("", text)
    if "</think>" in text:  # opening tag was in the prompt template
        text = text.split("</think>", 1)[1]
    return text.strip()


def _retryable(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        return status == 429 or status >= 500
    return isinstance(exc, (httpx.TransportError, TimeoutError)) or type(exc).__name__ in {
        "APIConnectionError", "APITimeoutError"}


_retry = retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    retry=retry_if_exception(_retryable),
    reraise=True,
)


# --------------------------------------------------------------------------- #
#  Backends
# --------------------------------------------------------------------------- #
class ChatBackend:
    model: str
    provider: Provider

    async def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Return {"content": str, "tool_calls": [openai-style call dicts] | None}."""
        raise NotImplementedError

    async def aclose(self) -> None:
        pass


class OpenAICompatBackend(ChatBackend):
    def __init__(self, provider: Provider, model: str, base_url: str):
        self.provider, self.model, self.base_url = provider, model, base_url
        if provider.name == "azure":
            self.client = AsyncAzureOpenAI(
                api_key=api_key_for(provider),
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
                azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
            )
        else:
            self.client = AsyncOpenAI(api_key=api_key_for(provider), base_url=base_url, timeout=600)
        # OpenAI's reasoning models reject max_tokens; everyone else understands it.
        self._tok_param = "max_completion_tokens" if provider.name in {"openai", "azure"} else "max_tokens"
        self._json_ok = provider.name not in {"anthropic"}

    @_retry
    async def chat(self, messages, tools=None, json_mode=False, max_tokens=None):
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            self._tok_param: max_tokens or self.provider.max_out,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        elif json_mode and self._json_ok:
            payload["response_format"] = {"type": "json_object"}
        try:
            resp = await self.client.chat.completions.create(**payload)
        except Exception as e:
            # Some servers reject response_format; retry once without it.
            if "response_format" in payload and getattr(e, "status_code", None) == 400:
                self._json_ok = False
                payload.pop("response_format")
                resp = await self.client.chat.completions.create(**payload)
            else:
                raise
        msg = resp.choices[0].message
        calls = None
        if msg.tool_calls:
            calls = [
                {
                    "id": tc.id or f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                }
                for tc in msg.tool_calls
            ]
        return {"content": strip_think(msg.content), "tool_calls": calls}

    async def aclose(self):
        await self.client.close()


class OllamaBackend(ChatBackend):
    """Native Ollama API: lets us set num_ctx and turn off verbose thinking."""

    def __init__(self, provider: Provider, model: str, base_url: str, ctx: int, think: bool = False):
        self.provider, self.model, self.base_url = provider, model, base_url.rstrip("/")
        self.ctx, self.think = ctx, think
        self.http = httpx.AsyncClient(base_url=self.base_url, timeout=httpx.Timeout(900, connect=10))

    @staticmethod
    def _to_ollama(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for m in messages:
            om: Dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
            if m.get("tool_calls"):
                om["tool_calls"] = []
                for tc in m["tool_calls"]:
                    args = tc["function"]["arguments"]
                    if isinstance(args, str):
                        try:
                            args = json.loads(args or "{}")
                        except json.JSONDecodeError:
                            args = {}
                    om["tool_calls"].append({"function": {"name": tc["function"]["name"], "arguments": args}})
            if m["role"] == "tool" and m.get("name"):
                om["tool_name"] = m["name"]
            out.append(om)
        return out

    @_retry
    async def chat(self, messages, tools=None, json_mode=False, max_tokens=None):
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": self._to_ollama(messages),
            "stream": False,
            "options": {"num_ctx": self.ctx, "num_predict": max_tokens or self.provider.max_out},
            "think": self.think,
        }
        if tools:
            payload["tools"] = tools
        elif json_mode:
            payload["format"] = "json"
        r = await self.http.post("/api/chat", json=payload)
        if r.status_code == 400 and "think" in r.text:  # model has no thinking switch
            payload.pop("think")
            r = await self.http.post("/api/chat", json=payload)
        if r.status_code >= 400:
            detail = r.text
            try:
                detail = r.json().get("error", detail)
            except ValueError:
                pass
            err = ProviderError(f"Ollama error {r.status_code}: {detail}")
            err.status_code = r.status_code  # type: ignore[attr-defined]
            raise err
        msg = r.json().get("message", {})
        calls = None
        if msg.get("tool_calls"):
            calls = [
                {
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": tc["function"]["name"],
                        "arguments": json.dumps(tc["function"].get("arguments") or {}),
                    },
                }
                for tc in msg["tool_calls"]
            ]
        return {"content": strip_think(msg.get("content")), "tool_calls": calls}

    async def aclose(self):
        await self.http.aclose()


# --------------------------------------------------------------------------- #
#  Model discovery
# --------------------------------------------------------------------------- #
async def list_models(p: Provider, base_url: str) -> List[str]:
    async with httpx.AsyncClient(timeout=5) as http:
        if p.name == "ollama":
            r = await http.get(f"{base_url.rstrip('/')}/api/tags")
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        headers = {}
        try:
            headers["Authorization"] = f"Bearer {api_key_for(p)}"
        except ProviderError:
            pass
        r = await http.get(f"{base_url.rstrip('/')}/models", headers=headers)
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", [])]


async def ollama_pull(base_url: str, model: str, on_progress=None) -> None:
    async with httpx.AsyncClient(timeout=None) as http:
        async with http.stream("POST", f"{base_url.rstrip('/')}/api/pull", json={"model": model}) as r:
            async for line in r.aiter_lines():
                if not line:
                    continue
                ev = json.loads(line)
                if "error" in ev:
                    raise ProviderError(f"ollama pull {model}: {ev['error']}")
                if on_progress:
                    on_progress(ev)


async def resolve_model(p: Provider, base_url: str, model: Optional[str]) -> str:
    """Pick the model to use; for local servers, verify it is reachable."""
    if not p.local:
        model = model or p.default_model
        if not model:
            try:
                model = next(iter(await list_models(p, base_url)), None)
            except httpx.HTTPError:
                pass
        if not model:
            raise ProviderError(f"--{p.name} needs a model name, e.g. memento --{p.name} <model>")
        return model
    try:
        available = await list_models(p, base_url)
    except httpx.HTTPError as e:
        hint = {
            "ollama": "start it with:  sudo systemctl enable --now ollama",
            "vllm": "start it with:  vllm serve <model> --enable-auto-tool-choice --tool-call-parser hermes",
            "llamacpp": "start it with:  llama-server -m model.gguf --jinja --port 8080",
            "lmstudio": "enable the server in LM Studio (Developer tab) or run:  lms server start",
        }.get(p.name, "")
        raise ProviderError(f"Cannot reach {p.help} at {base_url} ({type(e).__name__}). {hint}") from None
    if model:
        return model
    if p.default_model and (p.name != "ollama" or p.default_model in available or not available):
        return p.default_model
    if available:
        return available[0]
    raise ProviderError(f"{p.help} at {base_url} has no models loaded")


def make_backend(p: Provider, model: str, base_url: str, ctx: int, think: bool = False) -> ChatBackend:
    if p.name == "ollama":
        return OllamaBackend(p, model, base_url, ctx=ctx, think=think)
    return OpenAICompatBackend(p, model, base_url)

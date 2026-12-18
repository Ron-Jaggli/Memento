"""Starts the MCP tool servers in server/ and routes tool calls to them."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = REPO_ROOT / "server"

# name -> (script, description)
TOOL_SERVERS: Dict[str, tuple[str, str]] = {
    "search": ("search_tool.py", "web search (SearxNG if SEARXNG_URL is set, else DuckDuckGo)"),
    "fetch": ("fetch_tool.py", "read a web page or PDF as text"),
    "code": ("code_agent.py", "write files and run shell/python in a per-session workspace"),
    "math": ("math_tool.py", "basic arithmetic"),
    "documents": ("documents_tool.py", "extract text from PDF, DOCX, PPTX, XLSX, images, audio, video"),
    "excel": ("excel_tool.py", "read spreadsheets"),
    "image": ("image_tool.py", "ask questions about images (needs a vision model)"),
    "video": ("video_tool.py", "ask questions about videos / YouTube (needs a vision model)"),
    "crawl": ("craw_page.py", "headless-browser crawl (needs: uv sync --extra crawl)"),
}
DEFAULT_TOOLS = ["search", "fetch", "code", "math", "documents"]


def parse_tool_list(spec: Optional[str]) -> List[str]:
    if spec is None:
        return list(DEFAULT_TOOLS)
    spec = spec.strip().lower()
    if spec in {"", "none", "off"}:
        return []
    if spec == "all":
        return [t for t in TOOL_SERVERS if t != "crawl"]
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [n for n in names if n not in TOOL_SERVERS]
    if unknown:
        raise ValueError(f"unknown tool(s): {', '.join(unknown)}. Choose from: {', '.join(TOOL_SERVERS)}")
    return names


def _result_text(result: Any) -> str:
    parts = []
    for c in getattr(result, "content", None) or []:
        if getattr(c, "type", None) == "text":
            parts.append(c.text)
        elif getattr(c, "type", None) == "image":
            parts.append(f"[image {getattr(c, 'mimeType', '')}]")
        else:
            parts.append(str(c))
    text = "\n".join(parts)
    if getattr(result, "isError", False):
        text = f"ERROR: {text}"
    return text


class ToolManager:
    def __init__(self, env: Dict[str, str], errlog: TextIO):
        self.env = env
        self.errlog = errlog
        self.stack = AsyncExitStack()
        self.routes: Dict[str, ClientSession] = {}
        self.schemas: List[Dict[str, Any]] = []
        self.failed: Dict[str, str] = {}

    async def _start_one(self, name: str, timeout: float) -> None:
        script = SERVER_DIR / TOOL_SERVERS[name][0]
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(script)],
            env=self.env,
            cwd=self.env["MEMENTO_TASK_DIR"],
        )
        read, write = await self.stack.enter_async_context(stdio_client(params, errlog=self.errlog))
        session = await self.stack.enter_async_context(ClientSession(read, write))
        await asyncio.wait_for(session.initialize(), timeout)
        for tool in (await session.list_tools()).tools:
            if tool.name in self.routes:
                continue
            self.routes[tool.name] = session
            self.schemas.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": (tool.description or "").strip()[:1500],
                    "parameters": tool.inputSchema or {"type": "object", "properties": {}},
                },
            })

    async def start(self, names: List[str], timeout: float = 60) -> None:
        # Sequential: AsyncExitStack contexts must be entered/exited in one task.
        for name in names:
            try:
                await self._start_one(name, timeout)
            except BaseException as e:  # noqa: BLE001 - a broken tool must not kill the agent
                if isinstance(e, (KeyboardInterrupt, asyncio.CancelledError)):
                    raise
                self.failed[name] = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__

    async def call(self, name: str, arguments: str | Dict[str, Any], timeout: float = 300) -> str:
        session = self.routes.get(name)
        if session is None:
            return f"ERROR: unknown tool '{name}'. Available: {', '.join(self.routes)}"
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError as e:
                return f"ERROR: tool arguments were not valid JSON ({e}). Retry with valid JSON."
        if not isinstance(arguments, dict):
            return "ERROR: tool arguments must be a JSON object."
        try:
            result = await asyncio.wait_for(session.call_tool(name, arguments), timeout)
        except asyncio.TimeoutError:
            return f"ERROR: tool '{name}' timed out after {timeout:.0f}s"
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {type(e).__name__}: {e}"
        return _result_text(result)

    async def aclose(self) -> None:
        try:
            await self.stack.aclose()
        except BaseException:  # noqa: BLE001 - shutdown noise from dying subprocesses
            pass


def server_env(*, llm_base_url: str, llm_api_key: str, llm_model: str, vision_model: str,
               task_dir: Path) -> Dict[str, str]:
    env = dict(os.environ)
    env.update({
        "MEMENTO_LLM_BASE_URL": llm_base_url,
        "MEMENTO_LLM_API_KEY": llm_api_key,
        "MEMENTO_LLM_MODEL": llm_model,
        "MEMENTO_VISION_MODEL": vision_model,
        "MEMENTO_TASK_DIR": str(task_dir),
        "PYTHONPATH": os.pathsep.join(filter(None, [str(SERVER_DIR), env.get("PYTHONPATH")])),
        "PYTHONUNBUFFERED": "1",
    })
    return env

"""Planner / executor loop (Memento's two-stage architecture)."""

from __future__ import annotations

import datetime
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .memory import CaseMemory
from .providers import ChatBackend
from .tools import ToolManager

ANSWER_STYLES = {
    "normal": "Give a clear, complete answer in a few sentences or a short list. Use Markdown when it helps.",
    "short": (
        "The final answer should be a number OR as few words as possible OR a comma separated list of numbers "
        "and/or strings. Don't use commas in numbers or units ($, %) unless asked. Don't use articles or "
        "abbreviations for strings. Follow the question's format requirements exactly, with no extra analysis."
    ),
}

PLANNER_PROMPT = """You are the PLANNER in a two-agent system. Today is {today}.
A user asks a question. You break it into a minimal sequence of tasks for an EXECUTOR agent, which has these tools:
{tools}

Always reply with a single JSON object and nothing else, in one of two shapes:
  {{"plan": [{{"id": 1, "description": "..."}}, ...]}}   -- tasks still need to be executed
  {{"final_answer": "..."}}                              -- you can answer now

Rules:
- Each task must be self-contained and concrete (the executor only sees the task text and prior results).
- Prefer 1-4 tasks. Don't plan work you can answer from general knowledge or from prior task results.
- After tasks run you will see their results; then either give the final answer or emit a new plan for what remains.
- Pay attention to dates and recency of information.
- Never call tools yourself.
- {answer_style}
{memory}"""

EXECUTOR_PROMPT = """You are the EXECUTOR. Today is {today}. You receive one task at a time from the planner.
Complete it, calling tools when they help (web search, fetching pages, running code, reading files).
Work step by step, verify facts with tools rather than guessing, and when done reply with a concise
result containing the concrete findings (numbers, names, URLs) the planner needs. Do not write a
final answer to the user's original question unless that is the task."""

NO_TOOLS_NOTE = "(no tools available: the executor must rely on its own knowledge)"

FORCE_FINISH = ("You have used the maximum number of tool calls for this task. Stop calling tools and "
                "report what you found so far, including anything that is still uncertain.")
FORCE_FINAL = ("No more tasks can be run. Using everything above, reply now with "
               '{"final_answer": "..."} (state uncertainty if needed).')


@dataclass
class AgentConfig:
    max_cycles: int = 3
    max_tool_rounds: int = 10
    ctx: int = 16384
    answer_style: str = "normal"
    memory_k: int = 4


@dataclass
class RunResult:
    answer: str
    plan: List[Dict[str, Any]] = field(default_factory=list)
    case_id: Optional[str] = None


Event = Callable[[str, Dict[str, Any]], None]


def _est_tokens(text: str) -> int:
    return len(text) // 3 + 4


def _msg_tokens(m: Dict[str, Any]) -> int:
    n = _est_tokens(m.get("content") or "")
    for tc in m.get("tool_calls") or []:
        n += _est_tokens(tc["function"]["arguments"]) + 8
    return n


def trim_messages(messages: List[Dict[str, Any]], budget: int) -> List[Dict[str, Any]]:
    """Keep the system prompt + first user message, then as many recent messages as fit.

    Never splits an assistant tool-call message from its tool results.
    """
    if sum(map(_msg_tokens, messages)) <= budget:
        return messages
    head = messages[:2]
    used = sum(map(_msg_tokens, head))
    tail: List[Dict[str, Any]] = []
    i = len(messages) - 1
    while i >= 2:
        # group = a tool-call assistant message with its following tool results
        j = i
        while j >= 2 and messages[j]["role"] == "tool":
            j -= 1
        group = messages[j:i + 1]
        cost = sum(map(_msg_tokens, group))
        if used + cost > budget:
            break
        tail[:0] = group
        used += cost
        i = j - 1
    return head + tail


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return f"{text[:half]}\n\n…[{len(text) - max_chars:,} characters truncated]…\n\n{text[-half:]}"


def parse_planner(text: str) -> Dict[str, Any]:
    """Parse planner output into {"plan": [...]} or {"final_answer": str}."""
    text = (text or "").strip()
    m = re.search(r"FINAL ANSWER:\s*(.*)", text, re.S | re.I)
    if m and not text.lstrip().startswith("{"):
        return {"final_answer": m.group(1).strip()}
    body = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    candidates = [body]
    m = re.search(r"\{.*\}", body, re.S)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            data = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            fa = data.get("final_answer") or data.get("answer")
            if fa is not None:
                return {"final_answer": fa if isinstance(fa, str) else json.dumps(fa, ensure_ascii=False)}
            plan = data.get("plan")
            if isinstance(plan, list) and plan:
                norm = []
                for i, step in enumerate(plan, 1):
                    if isinstance(step, dict):
                        norm.append({"id": step.get("id", i), "description": str(step.get("description") or step)})
                    else:
                        norm.append({"id": i, "description": str(step)})
                return {"plan": norm}
            if isinstance(plan, list):  # empty plan: nothing left to do
                return {}
    if m:
        return {"final_answer": text}
    # Model ignored the format: treat plain prose as the answer.
    return {"final_answer": text} if text else {}


class Agent:
    def __init__(self, planner: ChatBackend, executor: ChatBackend, tools: Optional[ToolManager],
                 memory: Optional[CaseMemory], cfg: AgentConfig, on_event: Event = lambda *_: None):
        self.planner, self.executor, self.tools, self.memory = planner, executor, tools, memory
        self.cfg, self.emit = cfg, on_event

    def _tools_summary(self) -> str:
        if not self.tools or not self.tools.schemas:
            return NO_TOOLS_NOTE
        return "\n".join(f"- {s['function']['name']}: {s['function']['description'].splitlines()[0][:120]}"
                         for s in self.tools.schemas)

    async def _plan(self, msgs: List[Dict[str, Any]]) -> Dict[str, Any]:
        reply = await self.planner.chat(trim_messages(msgs, int(self.cfg.ctx * 0.75)), json_mode=True)
        content = reply["content"]
        msgs.append({"role": "assistant", "content": content})
        parsed = parse_planner(content)
        if not parsed or ("plan" not in parsed and "final_answer" not in parsed):
            parsed = {"final_answer": content}
        return parsed

    async def _execute(self, task: Dict[str, Any], history: List[Dict[str, str]]) -> str:
        today = datetime.date.today().isoformat()
        context = "\n\n".join(f"{h['label']}:\n{h['text']}" for h in history)
        msgs: List[Dict[str, Any]] = [
            {"role": "system", "content": EXECUTOR_PROMPT.format(today=today)},
            {"role": "user", "content": f"{context}\n\nYour task now:\nTask {task['id']}: {task['description']}"},
        ]
        tools = self.tools.schemas if self.tools and self.tools.schemas else None
        max_tool_chars = max(4000, self.cfg.ctx)  # ~1/3 of the context per tool result
        for round_ in range(self.cfg.max_tool_rounds + 1):
            final_round = round_ == self.cfg.max_tool_rounds
            if final_round and tools:
                msgs.append({"role": "user", "content": FORCE_FINISH})
            msgs = trim_messages(msgs, int(self.cfg.ctx * 0.8))
            reply = await self.executor.chat(msgs, tools=None if final_round else tools)
            calls = reply.get("tool_calls")
            if not calls:
                return reply["content"] or "(executor returned no output)"
            msgs.append({"role": "assistant", "content": reply["content"] or "", "tool_calls": calls})
            for call in calls:
                name, args = call["function"]["name"], call["function"]["arguments"]
                self.emit("tool_call", {"task": task["id"], "name": name, "args": args})
                result = await self.tools.call(name, args) if self.tools else "ERROR: no tools available"
                self.emit("tool_result", {"task": task["id"], "name": name, "result": result})
                msgs.append({"role": "tool", "tool_call_id": call["id"], "name": name,
                             "content": _truncate(result, max_tool_chars)})
        return "(executor did not finish)"

    async def run(self, question: str, file_path: str = "") -> RunResult:
        today = datetime.date.today().isoformat()
        memory_block = ""
        if self.memory:
            memory_block = self.memory.prompt_block(question, self.cfg.memory_k)
            if memory_block:
                self.emit("memory", {"text": memory_block})
        system = PLANNER_PROMPT.format(
            today=today, tools=self._tools_summary(), answer_style=ANSWER_STYLES[self.cfg.answer_style],
            memory=("\n" + memory_block) if memory_block else "",
        )
        user = question + (f"\n\nAttached file: {file_path}" if file_path else "")
        planner_msgs: List[Dict[str, Any]] = [{"role": "system", "content": system},
                                              {"role": "user", "content": user}]
        history: List[Dict[str, str]] = [{"label": "Original question", "text": user}]
        first_plan: List[Dict[str, Any]] = []

        for cycle in range(1, self.cfg.max_cycles + 1):
            self.emit("thinking", {"who": "planner", "cycle": cycle})
            parsed = await self._plan(planner_msgs)
            if "final_answer" in parsed:
                return self._finish(question, parsed["final_answer"], first_plan)
            plan = parsed["plan"]
            first_plan = first_plan or plan
            self.emit("plan", {"cycle": cycle, "plan": plan})
            results = []
            for task in plan:
                self.emit("task_start", {"task": task})
                out = await self._execute(task, history)
                self.emit("task_done", {"task": task, "result": out})
                history.append({"label": f"Task {task['id']} ({task['description']}) result", "text": out})
                results.append(f"Task {task['id']} result:\n{out}")
            planner_msgs.append({"role": "user", "content": "\n\n".join(results) +
                                 "\n\nGive the final answer if you can, otherwise a new plan."})

        planner_msgs.append({"role": "user", "content": FORCE_FINAL})
        self.emit("thinking", {"who": "planner", "cycle": "final"})
        parsed = await self._plan(planner_msgs)
        answer = parsed.get("final_answer") or planner_msgs[-1]["content"]
        return self._finish(question, answer, first_plan)

    def _finish(self, question: str, answer: str, plan: List[Dict[str, Any]]) -> RunResult:
        case_id = None
        if self.memory and plan:  # only multi-step work is worth remembering
            case_id = self.memory.add(question, plan, answer, f"{self.planner.provider.name}:{self.planner.model}")
        return RunResult(answer=answer.strip(), plan=plan, case_id=case_id)

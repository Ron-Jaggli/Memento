"""Lightweight non-parametric case bank.

Implements Memento's case-based reasoning without torch: every solved task is
written as a case (question, plan, answer, reward); at planning time the most
similar cases are retrieved with BM25 and shown to the planner as positive /
negative examples. The repo's seed bank (memory/memory.jsonl) is loaded
read-only alongside the user's own cases.
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = set("a an and are as at be by did do does for from has have how i in is it of on or that the this to was "
            "were what when where which who whom why will with you your".split())


def _tokens(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


def _normalize(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Accept both the seed format {case, plan, case_label} and ours {question, plan, reward}."""
    q = row.get("question") or row.get("case")
    if not q:
        return None
    reward = row.get("reward")
    if reward is None and "case_label" in row:
        reward = 1 if row["case_label"] == "positive" else 0
    plan = row.get("plan", "")
    if isinstance(plan, str):
        try:
            plan = json.loads(plan).get("plan", plan)
        except (json.JSONDecodeError, AttributeError):
            pass
    return {**row, "question": q, "plan": plan, "reward": reward}


def format_plan(plan: Any) -> str:
    if isinstance(plan, list):
        return "\n".join(f"{s.get('id', i + 1)}. {s.get('description', s)}" if isinstance(s, dict) else f"- {s}"
                         for i, s in enumerate(plan))
    return str(plan)


class CaseMemory:
    def __init__(self, path: Path, seed_paths: List[Path] = ()):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cases: List[Dict[str, Any]] = []
        for p in [*seed_paths, path]:
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    try:
                        c = _normalize(json.loads(line))
                    except json.JSONDecodeError:
                        continue
                    if c:
                        c["_own"] = p == path
                        self.cases.append(c)
        self._index()

    def _index(self) -> None:
        self._docs = [Counter(_tokens(c["question"])) for c in self.cases]
        self._len = [sum(d.values()) for d in self._docs]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 1.0
        df: Counter = Counter()
        for d in self._docs:
            df.update(d.keys())
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def retrieve(self, question: str, k: int = 4, min_score: float = 1.0) -> List[Dict[str, Any]]:
        q = _tokens(question)
        if not q or not self.cases:
            return []
        k1, b = 1.5, 0.75
        scored = []
        for i, d in enumerate(self._docs):
            s = 0.0
            for t in q:
                f = d.get(t)
                if f:
                    s += self._idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * self._len[i] / self._avg))
            if s >= min_score:
                # prefer the user's own, rated cases on ties
                scored.append((s + (0.5 if self.cases[i]["_own"] else 0), i))
        scored.sort(reverse=True)
        return [self.cases[i] for _, i in scored[:k]]

    def prompt_block(self, question: str, k: int = 4) -> str:
        cases = self.retrieve(question, k)
        if not cases:
            return ""
        pos = [c for c in cases if c.get("reward") == 1]
        neg = [c for c in cases if c.get("reward") == 0]
        unrated = [c for c in cases if c.get("reward") is None]
        parts = ["Relevant past cases from memory (use them to plan better):"]
        for title, group in (("Successful plans (imitate):", pos), ("Failed plans (avoid these patterns):", neg),
                             ("Previous attempts (unverified):", unrated)):
            if group:
                parts.append(title)
                for c in group:
                    parts.append(f"- Question: {c['question']}\n  Plan:\n" +
                                 "\n".join("    " + l for l in format_plan(c["plan"]).splitlines()))
        return "\n".join(parts)

    def add(self, question: str, plan: Any, answer: str, model: str) -> str:
        case = {"id": uuid.uuid4().hex[:12], "ts": int(time.time()), "question": question, "plan": plan,
                "answer": answer, "reward": None, "model": model}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")
        self.cases.append({**case, "_own": True})
        self._index()
        return case["id"]

    def rate(self, case_id: Optional[str], reward: int) -> Optional[Dict[str, Any]]:
        """Set reward on a stored case (the most recent one if case_id is None)."""
        if not self.path.exists():
            return None
        rows = [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not rows:
            return None
        target = next((r for r in rows if r.get("id") == case_id), None) if case_id else rows[-1]
        if not target:
            return None
        target["reward"] = reward
        self.path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        for c in self.cases:
            if c.get("id") == target["id"]:
                c["reward"] = reward
        return target

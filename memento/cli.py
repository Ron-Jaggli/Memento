"""memento command line.

    memento --ollama qwen3:8b "what is the population of the capital of Peru?"
    memento --openrouter deepseek/deepseek-chat-v3.1          # interactive
    memento --vllm                                            # whatever model vLLM is serving
    memento --custom my-model --base-url http://box:9000/v1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .agent import Agent, AgentConfig
from .memory import CaseMemory
from .providers import (PROVIDERS, Provider, ProviderError, api_key_for, base_url_for, list_models,
                        make_backend, ollama_pull, openai_compat_url, resolve_model)
from .tools import REPO_ROOT, TOOL_SERVERS, ToolManager, parse_tool_list, server_env

console = Console()
err = Console(stderr=True)


def _xdg(var: str, fallback: str) -> Path:
    return Path(os.getenv(var) or Path.home() / fallback) / "memento"


CONFIG_DIR = _xdg("XDG_CONFIG_HOME", ".config")
DATA_DIR = _xdg("XDG_DATA_HOME", ".local/share")
CACHE_DIR = _xdg("XDG_CACHE_HOME", ".cache")


def load_env() -> None:
    for p in (Path.cwd() / ".env", CONFIG_DIR / ".env", REPO_ROOT / ".env"):
        if p.is_file():
            load_dotenv(p, override=False)


# --------------------------------------------------------------------------- #
#  Arguments
# --------------------------------------------------------------------------- #
_UNSET = object()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="memento",
        usage="memento [--PROVIDER [MODEL]] [options] [question]",
        description="Memory-augmented planner/executor agent for any LLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n"
               "  memento --ollama qwen3:8b \"who won the 2018 world cup?\"\n"
               "  memento --groq llama-3.3-70b-versatile         # interactive chat\n"
               "  memento --openai gpt-4.1 -f report.pdf \"summarise this\"\n"
               "  memento --providers                            # list providers\n"
               "  memento --good                                 # mark last answer correct",
    )
    prov = ap.add_argument_group("provider (pick one; the argument is the model, optional for local servers)")
    ex = prov.add_mutually_exclusive_group()
    for p in PROVIDERS.values():
        ex.add_argument(f"--{p.name}", metavar="MODEL", nargs="?", const=_UNSET, default=None,
                        help=f"{p.help}" + (f" [default: {p.default_model}]" if p.default_model else ""))
    ap.add_argument("question", nargs="*", help="question to answer (omit for interactive mode)")
    ap.add_argument("-q", "--question", dest="question_opt", metavar="TEXT", help=argparse.SUPPRESS)
    ap.add_argument("-f", "--file", default="", help="file to attach to the question")
    ap.add_argument("--base-url", help="override the provider's API URL")
    ap.add_argument("--planner", metavar="PROVIDER[:MODEL]",
                    help="use a different provider/model for planning, e.g. openai:gpt-4.1")
    ap.add_argument("-t", "--tools", metavar="LIST",
                    help=f"comma list from {{{','.join(TOOL_SERVERS)}}}, 'all' or 'none' "
                         "[default: search,fetch,code,math,documents]")
    ap.add_argument("--ctx", type=int, help="context window budget in tokens (also sets Ollama num_ctx)")
    ap.add_argument("--cycles", type=int, default=3, help="max planner cycles [default: 3]")
    ap.add_argument("--short", action="store_true", help="benchmark-style minimal answers (GAIA format)")
    ap.add_argument("--think", action="store_true", help="let Ollama reasoning models think (slower)")
    ap.add_argument("--no-memory", action="store_true", help="don't read or write the case memory")
    ap.add_argument("--good", action="store_true", help="mark the last answer as correct (trains memory)")
    ap.add_argument("--bad", action="store_true", help="mark the last answer as wrong (trains memory)")
    ap.add_argument("--providers", action="store_true", help="list providers and exit")
    ap.add_argument("--models", action="store_true", help="list models the chosen provider offers and exit")
    ap.add_argument("-v", "--verbose", action="store_true", help="show tool results and task outputs")
    ap.add_argument("--version", action="version", version=f"memento {__version__}")
    return ap


def pick_provider(args: argparse.Namespace) -> tuple[Provider, Optional[str]]:
    for name, p in PROVIDERS.items():
        val = getattr(args, name)
        if val is None:
            continue
        model = None if val is _UNSET else val
        # `memento --ollama "a question"`: the value is clearly not a model name
        if model and any(c.isspace() for c in model):
            args.question.insert(0, model)
            model = None
        return p, model
    name = os.getenv("MEMENTO_PROVIDER", "ollama").lower()
    if name not in PROVIDERS:
        raise ProviderError(f"MEMENTO_PROVIDER={name} is not a known provider")
    return PROVIDERS[name], os.getenv("MEMENTO_MODEL") or None


def parse_spec(spec: str) -> tuple[Provider, Optional[str]]:
    name, _, model = spec.partition(":")
    if name not in PROVIDERS:
        raise ProviderError(f"unknown provider '{name}' in --planner")
    return PROVIDERS[name], model or None


# --------------------------------------------------------------------------- #
#  Commands
# --------------------------------------------------------------------------- #
def cmd_providers() -> None:
    t = Table(title="memento --PROVIDER [MODEL]", title_justify="left", box=None, pad_edge=False)
    t.add_column("provider", style="bold cyan", no_wrap=True)
    t.add_column("default model", no_wrap=True)
    t.add_column("setup")
    for p in PROVIDERS.values():
        if p.local:
            setup = f"[dim]local · {base_url_for(p)}[/]"
        elif p.name == "custom":
            setup = "[dim]--base-url URL[/]"
        elif os.getenv(p.key_env or ""):
            setup = f"[green]✔ {p.key_env}[/]"
        else:
            setup = f"[red]✘[/] [dim]set {p.key_env}[/]"
        t.add_row(f"--{p.name}", p.default_model or "[dim](auto)[/]", setup)
    console.print(t)
    console.print(f"\n[dim]API keys: {CONFIG_DIR / '.env'}\n"
                  "Default when no flag is given: MEMENTO_PROVIDER / MEMENTO_MODEL (else ollama)[/]")


def cmd_rate(reward: int) -> None:
    mem = CaseMemory(DATA_DIR / "cases.jsonl")
    case = mem.rate(None, reward)
    if not case:
        err.print("[red]No stored answers to rate yet.[/]")
        sys.exit(1)
    console.print(f"Marked as {'[green]correct' if reward else '[red]wrong'}[/]: {case['question'][:80]}")


async def ensure_ollama_model(base_url: str, model: str) -> None:
    available = await list_models(PROVIDERS["ollama"], base_url)
    if model in available or f"{model}:latest" in available:
        return
    if not sys.stdin.isatty():
        raise ProviderError(f"Ollama model '{model}' is not installed. Run:  ollama pull {model}")
    have = ", ".join(available) or "none"
    if console.input(f"Ollama model [bold]{model}[/] is not installed (have: {have}). Pull it now? [Y/n] "
                     ).strip().lower() not in {"", "y", "yes"}:
        raise ProviderError(f"Run:  ollama pull {model}")
    from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn
    with Progress(TextColumn("{task.description}"), BarColumn(), DownloadColumn(), TransferSpeedColumn(),
                  console=console) as prog:
        task = prog.add_task(f"pulling {model}", total=None)

        def on(ev: Dict[str, Any]) -> None:
            if ev.get("total"):
                prog.update(task, total=ev["total"], completed=ev.get("completed", 0))
            prog.update(task, description=f"{model}: {ev.get('status', '')[:30]}")
        await ollama_pull(base_url, model, on)


class Renderer:
    def __init__(self, verbose: bool):
        self.verbose = verbose
        self.status = None

    def _say(self, text: str) -> None:
        if self.status:
            self.status.update(text)

    def __call__(self, kind: str, data: Dict[str, Any]) -> None:
        if kind == "thinking":
            self._say("[bold]Planning…[/]" if data["cycle"] != "final" else "[bold]Writing final answer…[/]")
        elif kind == "memory" and self.verbose:
            console.print(Panel(data["text"], title="memory", border_style="dim", expand=False))
        elif kind == "plan":
            console.print(f"[bold magenta]Plan[/] [dim](cycle {data['cycle']})[/]")
            for t in data["plan"]:
                console.print(f"  [magenta]{t['id']}.[/] {t['description']}")
        elif kind == "task_start":
            self._say(f"[bold]Task {data['task']['id']}[/]: {data['task']['description'][:70]}")
        elif kind == "tool_call":
            args = data["args"]
            try:
                parsed = json.loads(args) if isinstance(args, str) else args
                args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in parsed.items())
            except (json.JSONDecodeError, AttributeError):
                pass
            args = args if len(args) <= 110 else args[:107] + "…"
            console.print(f"    [cyan]⚙ {data['name']}[/]([dim]{args}[/])")
            self._say(f"[bold]Task {data['task']}[/]: running {data['name']}…")
        elif kind == "tool_result":
            if data["result"].startswith("ERROR"):
                console.print(f"      [red]{data['result'][:200]}[/]")
            elif self.verbose:
                console.print(f"      [dim]{data['result'][:400].replace(chr(10), ' ')}[/]")
        elif kind == "task_done":
            if self.verbose:
                console.print(Panel(data["result"][:1500], title=f"task {data['task']['id']} result",
                                    border_style="dim"))
            else:
                console.print(f"  [green]✔[/] task {data['task']['id']} done")


async def build_backend(p: Provider, model: Optional[str], base_url_override: Optional[str], ctx: int,
                        think: bool):
    base_url = base_url_for(p, base_url_override)
    model = await resolve_model(p, base_url, model)
    if p.name == "ollama":
        await ensure_ollama_model(base_url, model)
    return make_backend(p, model, base_url, ctx=ctx, think=think), base_url


async def run(args: argparse.Namespace) -> int:
    provider, model = pick_provider(args)
    if args.models:
        base = base_url_for(provider, args.base_url)
        try:
            for m in sorted(await list_models(provider, base)):
                console.print(m)
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"could not list models from {base}: {e}") from None
        return 0

    ctx = args.ctx or provider.ctx
    question = " ".join(args.question) or (args.question_opt or "")
    tool_names = parse_tool_list(args.tools)

    executor, base_url = await build_backend(provider, model, args.base_url, ctx, args.think)
    planner = executor
    if args.planner:
        pp, pm = parse_spec(args.planner)
        planner, _ = await build_backend(pp, pm, None, args.ctx or pp.ctx, args.think)

    session = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    task_dir = CACHE_DIR / "sessions" / session
    task_dir.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    log_path = CACHE_DIR / "logs" / "tools.log"

    tools = None
    log_file = open(log_path, "a", encoding="utf-8")
    log_file.write(f"\n===== session {session} =====\n")
    log_file.flush()
    if tool_names:
        env = server_env(
            llm_base_url=openai_compat_url(provider, base_url),
            llm_api_key=api_key_for(provider),
            llm_model=executor.model,
            vision_model=os.getenv("MEMENTO_VISION_MODEL", executor.model),
            task_dir=task_dir,
        )
        tools = ToolManager(env, errlog=log_file)
        with console.status(f"[bold]Starting tools[/] ({', '.join(tool_names)})…"):
            await tools.start(tool_names)
        for name, why in tools.failed.items():
            err.print(f"[yellow]tool '{name}' unavailable:[/] {why.splitlines()[0][:150]}  [dim](see {log_path})[/]")

    memory = None if args.no_memory else CaseMemory(
        DATA_DIR / "cases.jsonl", seed_paths=[REPO_ROOT / "memory" / "memory.jsonl"])
    renderer = Renderer(args.verbose)
    cfg = AgentConfig(max_cycles=args.cycles, ctx=ctx, answer_style="short" if args.short else "normal")
    agent = Agent(planner, executor, tools, memory, cfg, on_event=renderer)

    who = f"{provider.name}:{executor.model}"
    if planner is not executor:
        who += f"  (planner {planner.provider.name}:{planner.model})"
    n_tools = len(tools.routes) if tools else 0
    console.print(f"[dim]memento {__version__} · {who} · {n_tools} tools · ctx {ctx} · workspace {task_dir}[/]")

    async def ask(q: str, f: str) -> Optional[str]:
        with console.status("[bold]Planning…[/]") as status:
            renderer.status = status
            try:
                result = await agent.run(q, f)
            finally:
                renderer.status = None
        console.print(Panel(Markdown(result.answer or "_(no answer)_"), title="answer", border_style="green"))
        return result.case_id

    try:
        if question:
            await ask(question, args.file)
            return 0
        await repl(ask, memory, args.file)
        return 0
    finally:
        if tools:
            await tools.aclose()
        await executor.aclose()
        if planner is not executor:
            await planner.aclose()
        log_file.close()


REPL_HELP = ("[bold]/good[/] /bad  rate the last answer · [bold]/file PATH[/] attach a file to the next question · "
             "[bold]/exit[/]")


async def repl(ask, memory: Optional[CaseMemory], file_path: str) -> None:
    try:
        import readline  # noqa: F401 - line editing + history
    except ImportError:
        pass
    console.print(f"[dim]Interactive mode. {REPL_HELP}[/]")
    last_case: Optional[str] = None
    pending_file = file_path
    loop = asyncio.get_running_loop()
    while True:
        try:
            line = (await loop.run_in_executor(None, input, "\n❯ ")).strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            return
        if not line:
            continue
        if line in {"/exit", "/quit", "exit", "quit", "/q"}:
            return
        if line in {"/help", "/?"}:
            console.print(REPL_HELP)
            continue
        if line in {"/good", "/bad"}:
            if memory and last_case:
                memory.rate(last_case, 1 if line == "/good" else 0)
                console.print("[dim]saved to memory[/]")
            else:
                console.print("[dim]nothing to rate (only multi-step answers are remembered)[/]")
            continue
        if line.startswith("/file"):
            pending_file = line[5:].strip()
            if pending_file and not Path(pending_file).expanduser().exists():
                console.print(f"[yellow]warning: {pending_file} does not exist[/]")
            console.print(f"[dim]attached: {pending_file or '(none)'}[/]")
            continue
        try:
            fp = str(Path(pending_file).expanduser().resolve()) if pending_file else ""
            last_case = await ask(line, fp)
            pending_file = ""
        except KeyboardInterrupt:
            console.print("[yellow]interrupted[/]")
        except ProviderError as e:
            err.print(f"[red]{e}[/]")
        except Exception as e:  # noqa: BLE001 - keep the session alive
            err.print(f"[red]{type(e).__name__}: {e}[/]")


def main(argv: Optional[list[str]] = None) -> None:
    load_env()
    args = build_parser().parse_args(argv)
    if args.providers:
        cmd_providers()
        return
    if args.good or args.bad:
        cmd_rate(1 if args.good else 0)
        return
    if args.file:
        args.file = str(Path(args.file).expanduser().resolve())
        if not Path(args.file).exists():
            err.print(f"[red]file not found: {args.file}[/]")
            sys.exit(2)
    try:
        sys.exit(asyncio.run(run(args)))
    except KeyboardInterrupt:
        sys.exit(130)
    except (ProviderError, ValueError) as e:
        err.print(f"[red]error:[/] {e}")
        sys.exit(1)
    except Exception as e:  # noqa: BLE001
        status = getattr(e, "status_code", None)
        msg = str(e)
        if status == 404 or "not found" in msg.lower():
            msg += "\n(hint: check the model name with  memento --<provider> --models)"
        if "does not support tools" in msg or "tool" in msg.lower() and status == 400:
            msg += "\n(hint: this model can't call tools; pick one that can, or run with --tools none)"
        err.print(f"[red]error:[/] {type(e).__name__}: {msg}")
        sys.exit(1)


if __name__ == "__main__":
    main()

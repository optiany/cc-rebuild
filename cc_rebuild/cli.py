"""CLI entry point for cc-rebuild (interactive REPL, one-shot, workflow demo/resume, providers)."""

from __future__ import annotations

import argparse
import asyncio
import shutil
from pathlib import Path

from .config import RuntimeConfig
from .harness import AgentHarness
from .llm.factory import PROVIDERS, DEFAULT_PROVIDER, PROVIDER_ALIASES
from .workflow import WorkflowRuntime


def _print_providers() -> None:
    print("Supported LLM providers in cc-rebuild:\n")
    print(f"  {'PROVIDER':<10} {'DEFAULT MODEL':<22} {'AUTH':<20} DESCRIPTION")
    print("  " + "-" * 96)
    for name, info in PROVIDERS.items():
        desc = info.description
        if name in ("agy", "codex"):
            desc += " [installed]" if shutil.which(name) else " [not found]"
        print(f"  {name:<10} {info.model:<22} {info.auth:<20} {desc}")


def build_parser() -> argparse.ArgumentParser:
    """未指定的可选参数不进入 Namespace，配置合并时无需逐个判空。"""
    parser = argparse.ArgumentParser(
        prog="cc-rebuild", description="Interactive coding agent",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("-p", "--provider", choices=tuple(PROVIDER_ALIASES),
                        help=f"Override LLM_PROVIDER (default: {DEFAULT_PROVIDER}).")
    parser.add_argument("-m", "--model", help="Override MODEL_ID.")
    parser.add_argument("--headless-mode", dest="headless_tool_mode",
                        help="Override HEADLESS_TOOL_MODE (native or emulated).")
    parser.add_argument("--workdir", type=Path, default=Path.cwd(), help="Workspace directory.")
    parser.add_argument("--max-turns", type=int, help="Override MAX_TURNS (0 disables the limit).")
    parser.add_argument("--no-confirm", dest="interactive_permissions", action="store_false",
                        help="Disable interactive confirmation prompts.")
    parser.add_argument(
        "args",
        nargs="*", default=[],
        help=(
            "Optional subcommand (`providers`, `workflow demo`, `workflow resume`) "
            "or a one-shot prompt / `/goal <condition>`."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """解析命令，启动单次请求或交互会话。"""
    parser = build_parser()
    ns = parser.parse_args(argv)
    options = vars(ns)
    args = options.pop("args")
    workdir = options.pop("workdir").resolve()

    # Subcommand: providers
    if args == ["providers"]:
        _print_providers()
        return 0

    # Subcommand: workflow demo | workflow resume
    if len(args) >= 2 and args[0] == "workflow" and args[1] in ("demo", "resume"):
        runtime = WorkflowRuntime(workdir, session=None)
        asyncio.run(runtime.run_demo(resume=(args[1] == "resume")))
        return 0

    try:
        config = RuntimeConfig.from_env(workdir, options)
        harness = AgentHarness(config)
    except ValueError as exc:
        parser.error(str(exc))

    harness.process_manager.register_signals()

    try:
        if args:
            result = harness.submit(" ".join(args))
            harness.console.show_result(result)
            return 1 if result.status in {"error", "failed", "limit", "max_turns", "max_tokens"} else 0
        run_interactive(harness)
        return 0
    finally:
        harness.stop_services()


def run_interactive(harness: AgentHarness) -> None:
    """只有交互模式需要后台自动唤醒和持续读取终端输入。"""
    console = harness.console
    console.cli_active = True
    harness.start_services()
    session = harness.session
    console.emit(f"cc-rebuild | provider={session.provider.describe()} | model={session.model}")
    console.emit("Type a prompt, /goal <condition>, /provider <name>, /help, or q to quit.\n")
    while True:
        try:
            query = console.ask()
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "quit", "exit"):
            break
        if query.strip():
            console.show_result(harness.submit(query))
            console.emit("")


if __name__ == "__main__":
    raise SystemExit(main())

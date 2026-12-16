"""CLI entry point for cc-rebuild (interactive REPL, one-shot, workflow demo/resume, providers)."""

from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

from .config import RuntimeConfig
from .harness import AgentHarness
from .llm.factory import DEFAULT_MODELS, DEFAULT_PROVIDER, PROVIDER_ALIASES
from .workflow import WorkflowRuntime


def _print_providers() -> None:
    print("Supported LLM providers in cc-rebuild:\n")
    rows = [
        ("anthropic", "Anthropic Messages API (/v1/messages)", DEFAULT_MODELS["anthropic"], "ANTHROPIC_API_KEY"),
        ("openai", "OpenAI Chat Completions (/v1/chat/completions)", DEFAULT_MODELS["openai"], "OPENAI_API_KEY"),
        ("deepseek", "DeepSeek Flash / Pro (default protocol: OpenAI)", DEFAULT_MODELS["deepseek"], "DEEPSEEK_API_KEY"),
        ("agy", f"Antigravity CLI headless (`agy -p`) [{ 'installed' if shutil.which('agy') else 'not found' }]", DEFAULT_MODELS["agy"], "local `agy login`"),
        ("codex", f"Codex CLI headless (`codex exec`) [{ 'installed' if shutil.which('codex') else 'not found' }]", DEFAULT_MODELS["codex"], "local `codex login`"),
        ("mock", "Deterministic offline mock provider", DEFAULT_MODELS["mock"], "(none)"),
    ]
    print(f"  {'PROVIDER':<10} {'DEFAULT MODEL':<22} {'AUTH':<20} DESCRIPTION")
    print("  " + "-" * 96)
    for name, desc, model, auth in rows:
        print(f"  {name:<10} {model:<22} {auth:<20} {desc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cc-rebuild",
        description=(
            "Modular, provider-agnostic rebuild of learn-claude-code "
            "(s15 Integrated Harness + s16 Workflow Runtime + s17 Goal Loop)."
        ),
    )
    parser.add_argument(
        "--provider",
        "-p",
        choices=tuple(PROVIDER_ALIASES),
        help=f"LLM provider adapter (overrides LLM_PROVIDER, default: {DEFAULT_PROVIDER}).",
    )
    parser.add_argument(
        "--model",
        "-m",
        help="Model ID (overrides MODEL_ID for the selected provider).",
    )
    parser.add_argument(
        "--headless-mode",
        choices=["emulated", "native"],
        help="Tool integration mode for agy/codex headless adapters (default: emulated).",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="Workspace directory (default: current working directory).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Global maximum turns per query (overrides MAX_TURNS).",
    )
    parser.add_argument(
        "--no-confirm",
        action="store_true",
        help="Disable interactive permission confirmation prompts (for automation/tests).",
    )
    parser.add_argument(
        "args",
        nargs="*",
        help=(
            "Optional subcommand (`providers`, `workflow demo`, `workflow resume`) "
            "or a one-shot prompt / `/goal <condition>`."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)

    # Subcommand: providers
    if ns.args == ["providers"]:
        _print_providers()
        return 0

    # Subcommand: workflow demo | workflow resume
    if len(ns.args) >= 2 and ns.args[0] == "workflow" and ns.args[1] in ("demo", "resume"):
        workdir = (ns.workdir or Path.cwd()).resolve()
        runtime = WorkflowRuntime(store_dir=workdir / ".workflows")
        asyncio.run(runtime.run_demo(resume=(ns.args[1] == "resume")))
        return 0

    try:
        config = RuntimeConfig.from_env(
            workdir=ns.workdir,
            provider=ns.provider,
            model=ns.model,
            headless_tool_mode=ns.headless_mode,
            max_turns=ns.max_turns,
        )
        if ns.no_confirm:
            config.interactive_permissions = False

        harness = AgentHarness(config, register_signals=True)
    except ValueError as exc:
        parser.error(str(exc))

    # One-shot mode (e.g. `cc-rebuild "/goal pytest exits 0"`)
    if ns.args:
        prompt = " ".join(ns.args)
        result = harness.submit(prompt)
        if result.text:
            print(result.text)
        if result.reason:
            print(f"\n[{result.status}] {result.reason}")
        harness.stop_services()
        return 1 if result.status == "error" else 0

    # Interactive REPL mode
    harness.console.cli_active = True
    harness.start_services()
    print(
        f"cc-rebuild | provider={harness.provider.describe()} | model={harness.model}"
    )
    print("Type a prompt, /goal <condition>, /provider <name>, /help, or q to quit.\n")
    try:
        while True:
            try:
                query = harness.console.ask()
            except (EOFError, KeyboardInterrupt):
                break
            if query.strip().lower() in ("q", "quit", "exit"):
                break
            if not query.strip():
                continue
            result = harness.submit(query)
            if result.text:
                harness.console.emit(result.text)
            if result.reason and result.status in (
                "achieved",
                "failed",
                "limit",
                "max_turns",
                "defer",
                "error",
            ):
                harness.console.emit(
                    f"\033[35m[goal] {result.status}: {result.reason}\033[0m"
                )
            print()
    finally:
        harness.stop_services()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

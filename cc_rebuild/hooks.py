"""Hooks and host-side Permission Policy (s03 + s04 + s14 + s15).

Hooks sit outside individual tool handlers so permission checks, audit logging,
large-output warnings, and stop-boundary logic apply uniformly across the main
Lead agent, one-shot subagents, and persistent teammates.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Callable

from .console import ConsoleBroker
from .llm.types import Message, ToolResultBlock, ToolUseBlock

DENY_LIST: tuple[str, ...] = (
    "rm -rf /",
    "sudo",
    "shutdown",
    "reboot",
    "mkfs",
    "dd if=",
)

DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])"
)


def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))


class HookManager:
    """Ordered registry for UserPromptSubmit, PreToolUse, PostToolUse, and Stop hooks."""

    EVENTS = ("UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop")

    def __init__(self):
        self._hooks: dict[str, list[Callable[..., Any]]] = {
            event: [] for event in self.EVENTS
        }

    def register(self, event: str, callback: Callable[..., Any]) -> None:
        if event not in self._hooks:
            raise ValueError(f"Unknown hook event: {event!r}")
        self._hooks[event].append(callback)

    def trigger(self, event: str, *args: Any) -> Any:
        for callback in self._hooks[event]:
            result = callback(*args)
            if result is not None:
                return result
        return None


class PermissionPolicy:
    """Host-owned permission gate registered as a PreToolUse hook.

    Security invariants preserved from s15:
      - Never trusts MCP server tool descriptions; checks host-side policy map.
      - Refuses workspace path escapes for file tools.
      - Denies commands matching DENY_LIST unconditionally.
      - Refuses interactive confirmation on asynchronous/background threads so
        background turns never fight the main CLI over stdin.
    """

    def __init__(
        self,
        workdir: Path,
        console: ConsoleBroker,
        *,
        interactive: bool = True,
        mcp_policy_lookup: Callable[[str], str] | None = None,
    ):
        self.workdir = workdir.resolve()
        self.console = console
        self.interactive = interactive
        self._mcp_policy_lookup = mcp_policy_lookup or (lambda _name: "confirm")

    def set_mcp_policy_lookup(self, lookup: Callable[[str], str]) -> None:
        self._mcp_policy_lookup = lookup

    def check(self, block: ToolUseBlock) -> str | None:
        if block.name == "bash":
            command = block.input.get("command", "")
            if not isinstance(command, str):
                return "Permission denied: shell command must be a string"
            for pattern in DENY_LIST:
                if pattern in command:
                    return f"Permission denied: '{pattern}' is on the deny list"
            if not self.interactive:
                return None
            if threading.current_thread() is not threading.main_thread():
                return (
                    "Permission denied: interactive shell approval is unavailable "
                    "during an asynchronous turn"
                )
            self.console.emit("\n\033[33m[permission] shell command\033[0m")
            self.console.emit(f"  {command}")
            choice = self.console.ask("  Allow? [y/N] ").strip().lower()
            if choice not in ("y", "yes"):
                return "Permission denied by user"

        if block.name in ("read_file", "write_file", "edit_file"):
            path = block.input.get("path", "")
            if not isinstance(path, str):
                return "Permission denied: path must be a string"
            resolved = (self.workdir / path).resolve()
            if not resolved.is_relative_to(self.workdir):
                return "Permission denied: path is outside the workspace"

        if (
            block.name.startswith("mcp__")
            and self._mcp_policy_lookup(block.name) != "allow"
        ):
            if not self.interactive:
                return (
                    f"Permission denied: MCP tool '{block.name}' requires confirmation"
                )
            if threading.current_thread() is not threading.main_thread():
                return (
                    "Permission denied: interactive MCP approval is unavailable "
                    "during an asynchronous turn"
                )
            self.console.emit(f"\n\033[33m[permission] MCP tool: {block.name}\033[0m")
            choice = self.console.ask("  Allow? [y/N] ").strip().lower()
            if choice not in ("y", "yes"):
                return "Permission denied by user"

        return None


def install_default_hooks(
    hooks: HookManager,
    policy: PermissionPolicy,
    console: ConsoleBroker,
    workdir: Path,
) -> None:
    """Attach the standard s15 hook suite (prompt, permission, log, large-output, stop)."""

    def user_prompt_hook(_query: str) -> None:
        console.emit(f"\033[90m[HOOK] UserPromptSubmit: {workdir}\033[0m")
        return None

    def log_hook(block: ToolUseBlock) -> None:
        console.emit(f"\033[90m[HOOK] {block.name}\033[0m")
        return None

    def large_output_hook(block: ToolUseBlock, output: str) -> None:
        if len(str(output)) > 100_000:
            console.emit(
                f"\033[33m[HOOK] large output from {block.name}: "
                f"{len(str(output))} chars\033[0m"
            )
        return None

    def stop_hook(messages: list[Message]) -> None:
        tool_count = sum(
            1
            for msg in messages
            for block in msg.blocks()
            if isinstance(block, ToolResultBlock)
        )
        console.emit(f"\033[90m[HOOK] Stop: {tool_count} tool result(s)\033[0m")
        return None

    hooks.register("UserPromptSubmit", user_prompt_hook)
    hooks.register("PreToolUse", policy.check)
    hooks.register("PreToolUse", log_hook)
    hooks.register("PostToolUse", large_output_hook)
    hooks.register("Stop", stop_hook)

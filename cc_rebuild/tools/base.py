"""Core workspace tools (bash, read/write/edit/glob), process-group cleanup,
and in-memory session TodoStore (s02 + s05 + s15).
"""

from __future__ import annotations

import ast
import atexit
import glob as glob_mod
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from ..llm.types import ToolDefinition


def safe_path(path: str, cwd: Path) -> Path:
    base = cwd.resolve()
    resolved = (base / path).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"Path escapes workspace: {path}")
    return resolved


def call_tool_handler(
    handler: Callable[..., Any] | None,
    args: dict[str, Any] | None,
    name: str,
) -> str:
    if handler is None:
        return f"Unknown tool: {name}"
    try:
        return str(handler(**(args or {})))
    except Exception as exc:
        return f"Error: {type(exc).__name__}: {exc}"


class ProcessManager:
    """Runs shell commands inside isolated process groups and guarantees cleanup."""

    def __init__(self, register_signals: bool = False):
        self._processes: set[subprocess.Popen[str]] = set()
        self._lock = threading.RLock()
        if register_signals:
            atexit.register(self.stop_all)
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGTERM, self._handle_termination)

    @staticmethod
    def _stop_process_group(process: subprocess.Popen[str]) -> None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sig)
            except (ProcessLookupError, OSError):
                return
            time.sleep(0.05)

    def stop_all(self) -> None:
        with self._lock:
            procs = list(self._processes)
        for proc in procs:
            self._stop_process_group(proc)

    def _handle_termination(self, signum: int, _frame: Any) -> None:
        self.stop_all()
        raise SystemExit(128 + signum)

    def run_bash_process(
        self,
        command: str,
        cwd: Path,
        timeout: int = 120,
    ) -> tuple[str, int | None]:
        process: subprocess.Popen[str] | None = None
        try:
            process = subprocess.Popen(
                command,
                shell=True,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                start_new_session=True,
            )
            with self._lock:
                self._processes.add(process)
            stdout, stderr = process.communicate(timeout=timeout)
            out = (stdout + stderr).strip()
            return (out[:50000] if out else "(no output)"), process.returncode
        except subprocess.TimeoutExpired:
            return f"Error: Timeout ({timeout}s)", None
        except OSError as exc:
            return f"Error: {type(exc).__name__}: {exc}", None
        finally:
            if process is not None:
                self._stop_process_group(process)
                try:
                    process.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    pass
                with self._lock:
                    self._processes.discard(process)

    @staticmethod
    def format_bash_result(output: str, exit_code: int | None) -> str:
        if exit_code == 0 or exit_code is None:
            return output
        return f"Error: command exited with status {exit_code}\n{output}"

    def run_bash(
        self,
        command: str,
        cwd: Path,
        run_in_background: bool = False,
    ) -> str:
        # `run_in_background` is consumed by the dispatcher; direct calls run sync.
        _ = run_in_background
        output, exit_code = self.run_bash_process(command, cwd)
        return self.format_bash_result(output, exit_code)


def run_read(
    path: str,
    cwd: Path,
    limit: int | None = None,
    offset: int = 0,
) -> str:
    try:
        file_path = safe_path(path, cwd)
        lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(int(offset or 0), 0)
        count = int(limit) if limit is not None else None
        lines = lines[start:]
        if count is not None and count < len(lines):
            lines = lines[:count] + [f"... ({len(lines) - count} more lines)"]
        return "\n".join(lines)
    except Exception as exc:
        return f"Error: {exc}"


def run_write(path: str, content: str, cwd: Path) -> str:
    try:
        fp = safe_path(path, cwd)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as exc:
        return f"Error: {exc}"


def run_edit(path: str, old_text: str, new_text: str, cwd: Path) -> str:
    try:
        fp = safe_path(path, cwd)
        text = fp.read_text(encoding="utf-8")
        if old_text not in text:
            return f"Error: text not found in {path}"
        fp.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Edited {path}"
    except Exception as exc:
        return f"Error: {exc}"


def run_glob(pattern: str, cwd: Path) -> str:
    try:
        base = cwd.resolve()
        matches = sorted(
            {
                match
                for match in glob_mod.glob(pattern, root_dir=base, recursive=True)
                if (base / match).resolve().is_relative_to(base)
            }
        )
        shown = matches[:200]
        if len(matches) > 200:
            shown.append("... (more matches omitted; narrow the pattern)")
        return "\n".join(shown) if shown else "(no matches)"
    except Exception as exc:
        return f"Error: {exc}"


class TodoStore:
    """In-memory session checklist managed via `todo_write` (s05)."""

    def __init__(self):
        self.items: list[dict[str, str]] = []

    @staticmethod
    def normalize(todos: Any) -> tuple[list[dict[str, str]] | None, str | None]:
        if isinstance(todos, str):
            try:
                todos = json.loads(todos)
            except json.JSONDecodeError:
                try:
                    todos = ast.literal_eval(todos)
                except (SyntaxError, ValueError):
                    return None, "Error: todos must be a list or JSON array string"
        if not isinstance(todos, list):
            return None, "Error: todos must be a list"
        normalized: list[dict[str, str]] = []
        for idx, todo in enumerate(todos):
            if not isinstance(todo, dict):
                return None, f"Error: todos[{idx}] must be an object"
            if "content" not in todo or "status" not in todo:
                return None, f"Error: todos[{idx}] missing 'content' or 'status'"
            if todo["status"] not in ("pending", "in_progress", "completed"):
                return (
                    None,
                    f"Error: todos[{idx}] has invalid status '{todo['status']}'",
                )
            normalized.append(
                {"content": str(todo["content"]), "status": str(todo["status"])}
            )
        return normalized, None

    def update(self, todos: Any) -> str:
        parsed, error = self.normalize(todos)
        if error or parsed is None:
            return error or "Error: invalid todos"
        self.items = parsed
        print(f"  \033[33m[todo] updated {len(self.items)} item(s)\033[0m")
        return f"Updated {len(self.items)} todos"


def core_file_tool_definitions(*, include_background: bool = False) -> list[ToolDefinition]:
    bash_props: dict[str, Any] = {"command": {"type": "string"}}
    if include_background:
        bash_props["run_in_background"] = {"type": "boolean"}
    return [
        ToolDefinition(
            name="bash",
            description="Run a shell command.",
            input_schema={
                "type": "object",
                "properties": bash_props,
                "required": ["command"],
            },
        ),
        ToolDefinition(
            name="read_file",
            description="Read file contents.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer"},
                    "offset": {"type": "integer"},
                },
                "required": ["path"],
            },
        ),
        ToolDefinition(
            name="write_file",
            description="Write content to a file.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        ),
        ToolDefinition(
            name="edit_file",
            description="Replace exact text in a file once.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        ),
        ToolDefinition(
            name="glob",
            description="Find files matching a glob pattern; ** matches recursively.",
            input_schema={
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
            },
        ),
    ]

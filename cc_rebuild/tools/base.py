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

from ..tasks import TaskStore
from . import definitions as spec
from .pool import ToolPool


def safe_path(path: str, cwd: Path) -> Path:
    base = cwd.resolve()
    resolved = (base / path).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"Path escapes workspace: {path}")
    return resolved


class ProcessManager:
    """Runs shell commands inside isolated process groups and guarantees cleanup."""

    def __init__(self):
        """跟踪当前会话启动的子进程。"""
        self._processes: set[subprocess.Popen[str]] = set()
        self._lock = threading.RLock()

    def register_signals(self) -> None:
        """仅在 CLI 入口注册进程级退出清理。"""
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

    def run_bash(self, command: str, cwd: Path) -> str:
        """同步运行命令并格式化输出。"""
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
            if todo["status"] not in spec.TODO_STATUSES:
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


def file_tools(
    processes: ProcessManager, current_cwd: Callable[[], Path], *, background: bool,
) -> ToolPool:
    """三个角色共用的五个基础工具。切换任务后，下一次调用自动使用新目录。"""
    pool = ToolPool()
    pool.register(spec.bash(background), lambda command: processes.run_bash(command, current_cwd()))
    pool.register(spec.READ, lambda **args: run_read(cwd=current_cwd(), **args))
    pool.register(spec.WRITE, lambda **args: run_write(cwd=current_cwd(), **args))
    pool.register(spec.EDIT, lambda **args: run_edit(cwd=current_cwd(), **args))
    pool.register(spec.GLOB, lambda **args: run_glob(cwd=current_cwd(), **args))
    return pool


def register_task_tools(pool: ToolPool, tasks: TaskStore, owner: str) -> None:
    """主会话和队友共用任务操作，由宿主绑定领取人，模型只能提供任务 ID。"""
    def list_tasks() -> str:
        items = tasks.list_all()
        return "\n".join(
            f"  {t.id}: {t.subject} [{t.status}]" + (f" (wt:{t.worktree})" if t.worktree else "")
            for t in items
        ) or "No tasks."

    pool.register(spec.LIST_TASKS, list_tasks)
    if owner == "agent":
        pool.register(spec.GET_TASK, tasks.get_json)
    pool.register(spec.CLAIM_TASK, lambda task_id: tasks.claim(task_id, owner))
    pool.register(spec.COMPLETE_TASK, lambda task_id: tasks.complete(task_id, owner))

"""Background shell task execution and `<task_notification>` delivery (s11 + s15)."""

from __future__ import annotations

import threading
from pathlib import Path

from .hooks import HookManager
from .llm.types import ToolUseBlock
from .tasks import TaskStore
from .tools.base import ProcessManager


class BackgroundTaskManager:
    """Runs `bash(run_in_background=True)` asynchronously and queues notifications."""

    def __init__(self, process_manager: ProcessManager, hooks: HookManager, task_store: TaskStore):
        """跟踪后台命令和待投递的结果。"""
        self.process_manager = process_manager
        self.hooks = hooks
        self.task_store = task_store
        self._lock = threading.Lock()
        self._counter = 0
        self.tasks: dict[str, dict[str, str | None]] = {}
        self.results: dict[str, str] = {}

    def start(self, block: ToolUseBlock) -> str:
        """启动时固定任务目录，切换任务不会影响正在运行的命令。"""
        cwd = self.task_store.assignment_cwd("agent")
        command = str(block.input["command"])

        with self._lock:
            self._counter += 1
            bg_id = f"bg_{self._counter:04d}"
            self.tasks[bg_id] = {
                "tool_use_id": block.id,
                "command": command,
                "status": "running",
                "cwd": str(cwd),
            }

        def worker() -> None:
            try:
                output, exit_code = self.process_manager.run_bash_process(command, cwd)
                result = self.process_manager.format_bash_result(output, exit_code)
                status = "completed" if exit_code == 0 else "failed"
            except Exception as exc:
                result = f"Error: {type(exc).__name__}: {exc}"
                status = "failed"
            try:
                self.hooks.trigger("PostToolUse", block, result)
            except Exception as exc:
                result = (
                    f"Error: PostToolUse hook failed: "
                    f"{type(exc).__name__}: {exc}\n{result}"
                )
                status = "failed"
            with self._lock:
                task = self.tasks.get(bg_id)
                if task is None:
                    return
                task["status"] = status
                self.results[bg_id] = str(result)

        thread = threading.Thread(target=worker, daemon=True)
        try:
            thread.start()
        except Exception:
            with self._lock:
                self.tasks.pop(bg_id, None)
                self.results.pop(bg_id, None)
            raise

        print(f"  \033[33m[background] {bg_id}: {command[:60]}\033[0m")
        return bg_id

    def collect_notifications(self) -> list[str]:
        with self._lock:
            ready = [
                bg_id
                for bg_id, task in self.tasks.items()
                if task["status"] in {"completed", "failed"}
            ]
            completed = [
                (bg_id, self.tasks.pop(bg_id), self.results.pop(bg_id, ""))
                for bg_id in ready
            ]
        notifications: list[str] = []
        for bg_id, task, output in completed:
            summary = output[:200] if len(output) > 200 else output
            notifications.append(
                "<task_notification>\n"
                f"  <task_id>{bg_id}</task_id>\n"
                f"  <status>{task['status']}</status>\n"
                f"  <command>{task['command']}</command>\n"
                f"  <summary>{summary}</summary>\n"
                "</task_notification>"
            )
        return notifications

    def has_pending_notifications(self) -> bool:
        with self._lock:
            return any(
                task["status"] in {"completed", "failed"}
                for task in self.tasks.values()
            )

    def has_running(self) -> bool:
        """Used by s17 Goal Loop to defer goal evaluation while async work is running."""
        with self._lock:
            return any(task["status"] == "running" for task in self.tasks.values())

    def has_running_in_cwd(self, path: Path) -> bool:
        target = path.resolve()
        with self._lock:
            return any(
                task.get("status") == "running"
                and task.get("cwd")
                and Path(str(task["cwd"])).resolve() == target
                for task in self.tasks.values()
            )

"""Task-bound Git Worktrees (s13 + s15).

Gives parallel tasks dedicated working directories (`<workdir>/.worktrees/<name>`
on branch `wt/<name>`) while keeping `remove_worktree` strictly host-side.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Callable

from .tasks import Task, TaskStore

VALID_WORKTREE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_worktree_name(name: str) -> str | None:
    if not isinstance(name, str) or not VALID_WORKTREE_NAME.fullmatch(name):
        return (
            "worktree name must be 1-64 letters, digits, dots, "
            "underscores, or dashes, and start with a letter or digit"
        )
    if name in {".", ".."} or ".." in name:
        return "worktree name cannot contain '..'"
    return None


class WorktreeManager:
    def __init__(
        self,
        workdir: Path,
        task_store: TaskStore,
        worktrees_dir: Path | None = None,
        has_running_background_in_cwd: Callable[[Path], bool] | None = None,
    ):
        self.workdir = workdir.resolve()
        self.task_store = task_store
        self.worktrees_dir = (
            worktrees_dir or (self.workdir / ".worktrees")
        ).resolve()
        self._has_running_bg = has_running_background_in_cwd or (lambda _p: False)
        self.task_store.set_worktree_resolver(self.task_worktree_cwd)

    def set_background_checker(self, checker: Callable[[Path], bool]) -> None:
        self._has_running_bg = checker

    def _worktree_path(self, name: str) -> Path:
        path = (self.worktrees_dir / name).resolve()
        if (
            not self.worktrees_dir.is_relative_to(self.workdir)
            or not path.is_relative_to(self.worktrees_dir)
            or path == self.worktrees_dir
        ):
            raise ValueError(f"Worktree path escapes directory: {name!r}")
        return path

    @staticmethod
    def _branch(name: str) -> str:
        return f"wt/{name}"

    def _run_git_raw(
        self,
        args: list[str],
        cwd: Path | None = None,
    ) -> tuple[bool, str]:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=cwd or self.workdir,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"{type(exc).__name__}: {exc}"
        output = (result.stdout + result.stderr).strip()
        return result.returncode == 0, output or "(no output)"

    def run_git(
        self,
        args: list[str],
        cwd: Path | None = None,
    ) -> tuple[bool, str]:
        ok, output = self._run_git_raw(args, cwd)
        return ok, output[:5000]

    def _registered_worktrees(self) -> tuple[dict[Path, dict[str, str]], str | None]:
        ok, output = self._run_git_raw(["worktree", "list", "--porcelain"])
        if not ok:
            return {}, f"cannot read Git worktree registry: {output}"
        entries: dict[Path, dict[str, str]] = {}
        current: dict[str, str] = {}
        for line in output.splitlines() + [""]:
            if not line:
                raw_path = current.get("worktree")
                if raw_path:
                    entries[Path(raw_path).resolve()] = current
                current = {}
                continue
            key, _, value = line.partition(" ")
            current[key] = value
        return entries, None

    def _registered_worktree(self, name: str) -> tuple[Path | None, str | None]:
        try:
            path = self._worktree_path(name)
        except ValueError as exc:
            return None, str(exc)
        entries, error = self._registered_worktrees()
        if error:
            return None, error
        if path not in entries:
            return None, f"worktree '{name}' is not registered with Git"
        if not path.is_dir():
            return None, f"worktree '{name}' is missing at {path}"
        expected_branch = f"refs/heads/{self._branch(name)}"
        if entries[path].get("branch") != expected_branch:
            return None, (
                f"worktree '{name}' is not registered on expected "
                f"branch '{self._branch(name)}'"
            )
        return path, None

    def task_worktree_cwd(self, task: Task) -> tuple[Path, str | None]:
        if not task.worktree:
            return self.workdir, None
        path, error = self._registered_worktree(task.worktree)
        return (path or self.workdir), error

    def create(self, name: str, task_id: str) -> str:
        error = validate_worktree_name(name)
        if error:
            return f"Error: {error}"
        try:
            path = self._worktree_path(name)
            task_path = self.task_store.task_path(task_id)
        except ValueError as exc:
            return f"Error: {exc}"
        branch = self._branch(name)

        with self.task_store.lock:
            if not task_path.exists():
                return f"Error: Task {task_id} not found"
            task = self.task_store.load(task_id)
            if task.status != "pending" or task.owner is not None:
                return f"Error: Task {task_id} must be pending and unowned"
            if task.worktree:
                return f"Error: Task {task_id} already uses worktree '{task.worktree}'"
            if any(
                t.worktree == name
                for t in self.task_store.list_all()
                if t.id != task_id
            ):
                return f"Error: Worktree '{name}' is already bound to another task"
            if path.exists():
                return f"Error: Worktree path already exists: {path}"

            ok, root = self.run_git(["rev-parse", "--show-toplevel"])
            if not ok or Path(root).resolve() != self.workdir:
                return "Error: Working directory must be the root of a Git repository"
            ok, branch_check = self.run_git(["check-ref-format", "--branch", branch])
            if not ok:
                return f"Error: Invalid worktree branch '{branch}': {branch_check}"
            exists, _ = self.run_git(
                ["show-ref", "--verify", "--quiet", f"refs/heads/{branch}"]
            )
            if exists:
                return f"Error: Branch '{branch}' already exists"
            entries, reg_err = self._registered_worktrees()
            if reg_err:
                return f"Error: {reg_err}"
            if path in entries:
                return f"Error: Worktree path is already registered: {path}"

            self.worktrees_dir.mkdir(parents=True, exist_ok=True)
            ok, result = self.run_git(
                ["worktree", "add", "-b", branch, str(path), "HEAD"]
            )
            if not ok:
                entries, reg_err = self._registered_worktrees()
                branch_exists, _ = self.run_git(
                    ["show-ref", "--verify", "--quiet", f"refs/heads/{branch}"]
                )
                artifacts: list[str] = []
                if path.exists():
                    artifacts.append(f"checkout path '{path}'")
                if reg_err is None and path in entries:
                    artifacts.append("registered Git worktree")
                if branch_exists:
                    artifacts.append(f"branch '{branch}'")
                if artifacts:
                    return (
                        "Partial operation: git worktree add reported an error "
                        f"after leaving {', '.join(artifacts)}. Task {task_id} "
                        "remains unbound and no Git data was deleted. "
                        f"Git error: {result}"
                    )
                return f"Git error: {result}"

            try:
                task.worktree = name
                self.task_store.save(task)
            except Exception as exc:
                return (
                    f"Partial success: Worktree '{name}' was created at "
                    f"{path} on branch '{branch}', but task binding failed: "
                    f"{exc}. Git data was retained for manual recovery."
                )

        print(f"  \033[33m[worktree] created: {name} at {path}\033[0m")
        return f"Worktree '{name}' created at {path} for task {task_id}"

    def remove(self, name: str, *, discard_changes: bool = False) -> str:
        """Host-only worktree removal; never exposed as a model tool."""
        error = validate_worktree_name(name)
        if error:
            return f"Error: {error}"
        with self.task_store.lock:
            path, error = self._registered_worktree(name)
            if error or path is None:
                return f"Error: {error}"
            bound = [t for t in self.task_store.list_all() if t.worktree == name]
            if not bound:
                return f"Error: Worktree '{name}' is not bound to a task"
            active = [t for t in bound if t.status != "completed"]
            if active:
                return (
                    f"Error: Worktree '{name}' is bound to active task "
                    f"{active[0].id}; complete it before removal"
                )
            leased = [
                owner
                for owner, assignment in self.task_store.assignments.items()
                if Path(str(assignment["cwd"])).resolve() == path.resolve()
            ]
            if leased:
                return (
                    f"Error: Worktree '{name}' is still in use by "
                    f"{', '.join(sorted(leased))}; wait for the turn to end"
                )
            if self._has_running_bg(path):
                return (
                    f"Error: Worktree '{name}' has a running background command; "
                    "wait for it to finish"
                )

            ok, status = self.run_git(
                ["status", "--porcelain", "--ignored"], cwd=path
            )
            if not ok:
                return f"Error: Cannot verify worktree '{name}' status: {status}"
            if status != "(no output)" and not discard_changes:
                changed = len([ln for ln in status.splitlines() if ln.strip()])
                return (
                    f"Error: Worktree '{name}' has {changed} uncommitted "
                    "change(s); preserve or discard them manually"
                )

            args = ["worktree", "remove"]
            if discard_changes:
                args.append("--force")
            args.append(str(path))
            ok, result = self.run_git(args)
            if not ok:
                return f"Git error: {result}"

            try:
                for task in bound:
                    task.worktree = None
                    self.task_store.save(task)
            except Exception as exc:
                return (
                    f"Partial success: Worktree '{name}' was removed and "
                    f"branch '{self._branch(name)}' retained, but task "
                    f"unbinding failed: {exc}. Manual recovery is required."
                )

        print(f"  \033[33m[worktree] removed: {name}; branch retained\033[0m")
        return f"Worktree '{name}' removed; branch '{self._branch(name)}' retained"

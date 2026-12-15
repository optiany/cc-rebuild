"""Persistent Task Graph with cross-process locking and assignment leases (s10 + s13 + s15)."""

from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

TASK_ID_PATTERN = re.compile(r"^task_[0-9a-f]{8}$")


@dataclass
class Task:
    id: str
    subject: str
    description: str
    status: str
    owner: str | None
    blockedBy: list[str]
    worktree: str | None = None


class TaskStore:
    """File-backed DAG of tasks under `<workdir>/.tasks/` with atomic claim leases."""

    def __init__(
        self,
        workdir: Path,
        tasks_dir: Path | None = None,
    ):
        self.workdir = workdir.resolve()
        self.tasks_dir = (tasks_dir or (self.workdir / ".tasks")).resolve()
        self._lock_path = self.tasks_dir / ".lock"
        self.lock = threading.RLock()
        self._local = threading.local()

        # owner -> {"task_id": str, "cwd": Path}
        self.assignments: dict[str, dict[str, object]] = {}
        self.assignment_versions: dict[str, int] = {}

        # Optional integration callbacks wired by WorktreeManager & TeamManager
        self._worktree_cwd_resolver: Callable[[Task], tuple[Path, str | None]] = (
            lambda _task: (self.workdir, None)
        )
        self._plan_gate_getter: Callable[[str], str] = lambda _owner: "not_required"
        self._on_assignment_version_advance: Callable[[str], None] = lambda _owner: None
        self._on_assignment_release: Callable[[str], None] = lambda _owner: None

    def set_worktree_resolver(
        self, resolver: Callable[[Task], tuple[Path, str | None]]
    ) -> None:
        self._worktree_cwd_resolver = resolver

    def set_team_callbacks(
        self,
        *,
        plan_gate_getter: Callable[[str], str],
        on_version_advance: Callable[[str], None],
        on_release: Callable[[str], None],
    ) -> None:
        self._plan_gate_getter = plan_gate_getter
        self._on_assignment_version_advance = on_version_advance
        self._on_assignment_release = on_release

    @contextmanager
    def store_lock(self):
        """Serialize task mutations across threads and host processes."""
        with self.lock:
            depth = getattr(self._local, "depth", 0)
            if depth == 0:
                self.tasks_dir.mkdir(parents=True, exist_ok=True)
                handle = self._lock_path.open("a+", encoding="utf-8")
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                self._local.handle = handle
            self._local.depth = depth + 1
            try:
                yield
            finally:
                self._local.depth -= 1
                if self._local.depth == 0:
                    handle = self._local.handle
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                    handle.close()
                    del self._local.handle

    def advance_assignment_version(self, owner: str) -> None:
        with self.lock:
            self.assignment_versions[owner] = (
                self.assignment_versions.get(owner, 0) + 1
            )
            self._on_assignment_version_advance(owner)

    def current_work_identity(self, owner: str) -> tuple[int, str | None]:
        with self.lock:
            assignment = self.assignments.get(owner)
            task_id = str(assignment["task_id"]) if assignment else None
            return self.assignment_versions.get(owner, 0), task_id

    def task_path(self, task_id: str) -> Path:
        if not isinstance(task_id, str) or not TASK_ID_PATTERN.fullmatch(task_id):
            raise ValueError(f"Invalid task ID: {task_id!r}")
        path = (self.tasks_dir / f"{task_id}.json").resolve()
        if (
            not self.tasks_dir.is_relative_to(self.workdir)
            or not path.is_relative_to(self.tasks_dir)
        ):
            raise ValueError(f"Invalid task ID: {task_id!r}")
        return path

    def create(self, subject: str, description: str = "") -> Task:
        subject = subject.strip()
        if not subject:
            raise ValueError("Task subject cannot be empty")
        with self.store_lock():
            for _ in range(100):
                task = Task(
                    id=f"task_{secrets.token_hex(4)}",
                    subject=subject,
                    description=description,
                    status="pending",
                    owner=None,
                    blockedBy=[],
                )
                try:
                    with self.task_path(task.id).open("x", encoding="utf-8") as fh:
                        json.dump(asdict(task), fh, indent=2)
                    return task
                except FileExistsError:
                    continue
        raise RuntimeError("Could not allocate a unique task ID")

    def save(self, task: Task) -> None:
        with self.store_lock():
            path = self.task_path(task.id)
            tmp = path.with_name(
                f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            try:
                tmp.write_text(json.dumps(asdict(task), indent=2), encoding="utf-8")
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)

    def load(self, task_id: str) -> Task:
        with self.lock:
            data = json.loads(self.task_path(task_id).read_text(encoding="utf-8"))
            task = Task(**data)
            if task.id != task_id:
                raise ValueError(f"Task file ID does not match {task_id}")
            if task.status not in {"pending", "in_progress", "completed"}:
                raise ValueError(f"Invalid task status: {task.status}")
            return task

    def list_all(self) -> list[Task]:
        with self.lock:
            if not self.tasks_dir.exists():
                return []
            if not self.tasks_dir.is_relative_to(self.workdir):
                raise ValueError("Tasks directory escapes workspace")
            return [
                self.load(path.stem)
                for path in sorted(self.tasks_dir.glob("task_*.json"))
            ]

    def get_json(self, task_id: str) -> str:
        return json.dumps(asdict(self.load(task_id)), indent=2)

    def _depends_on(self, task_id: str, target_id: str) -> bool:
        pending = [task_id]
        visited: set[str] = set()
        while pending:
            current = pending.pop()
            if current == target_id:
                return True
            if current in visited:
                continue
            visited.add(current)
            pending.extend(self.load(current).blockedBy)
        return False

    def update_dependencies(self, task_id: str, add_blocked_by: list[str]) -> Task:
        if not isinstance(add_blocked_by, list):
            raise ValueError("addBlockedBy must be a list of task IDs")
        with self.store_lock():
            task = self.load(task_id)
            if task.status != "pending" or task.owner is not None:
                raise ValueError(
                    f"Task {task_id} dependencies can only be updated while "
                    "pending and unowned"
                )
            deps = list(dict.fromkeys(add_blocked_by))
            for dep in deps:
                if dep == task_id:
                    raise ValueError("Task cannot depend on itself")
                if not self.task_path(dep).is_file():
                    raise ValueError(f"Dependency not found: {dep}")
                if dep not in task.blockedBy and self._depends_on(dep, task_id):
                    raise ValueError(
                        f"Dependency cycle detected: {task_id} -> {dep}"
                    )
            task.blockedBy.extend(d for d in deps if d not in task.blockedBy)
            self.save(task)
            return task

    def can_start(self, task_id: str) -> bool:
        task = self.load(task_id)
        for dep_id in task.blockedBy:
            try:
                dep_path = self.task_path(dep_id)
            except ValueError:
                return False
            if not dep_path.exists():
                return False
            if self.load(dep_id).status != "completed":
                return False
        return True

    def _incomplete_dependencies(self, task: Task) -> list[str]:
        incomplete: list[str] = []
        for dep_id in task.blockedBy:
            try:
                dep_path = self.task_path(dep_id)
            except ValueError:
                incomplete.append(dep_id)
                continue
            if not dep_path.exists() or self.load(dep_id).status != "completed":
                incomplete.append(dep_id)
        return incomplete

    def owner_in_progress(self, owner: str) -> Task | None:
        return next(
            (
                t
                for t in self.list_all()
                if t.status == "in_progress" and t.owner == owner
            ),
            None,
        )

    def claim(self, task_id: str, owner: str = "agent") -> str:
        with self.store_lock():
            task = self.load(task_id)
            if task.status != "pending":
                return f"Task {task_id} is {task.status}, cannot claim"
            if task.owner:
                return f"Task {task_id} is already owned by {task.owner}"
            existing = self.assignments.get(owner)
            if existing:
                return (
                    f"Owner {owner} must finish the current work turn for "
                    f"{existing['task_id']} before claiming another task"
                )
            current = self.owner_in_progress(owner)
            if current:
                return (
                    f"Owner {owner} must complete {current.id} before "
                    "claiming another task"
                )
            if not self.can_start(task_id):
                return f"Blocked by: {self._incomplete_dependencies(task)}"
            cwd, error = self._worktree_cwd_resolver(task)
            if error:
                return f"Cannot claim {task_id}: {error}"
            task.owner = owner
            task.status = "in_progress"
            self.save(task)
            self.assignments[owner] = {"task_id": task.id, "cwd": cwd}
            self.advance_assignment_version(owner)
        print(
            f"  \033[36m[claim] {task.subject} -> in_progress (owner: {owner})\033[0m"
        )
        return f"Claimed {task.id} ({task.subject})"

    def complete(self, task_id: str, owner: str = "agent") -> str:
        with self.store_lock():
            task = self.load(task_id)
            if task.status != "in_progress":
                return f"Task {task_id} is {task.status}, cannot complete"
            if task.owner != owner:
                return (
                    f"Task {task_id} is owned by {task.owner}, "
                    f"not {owner}; cannot complete"
                )
            gate = self._plan_gate_getter(owner)
            if gate in {"required", "pending", "rejected"}:
                return f"Task {task_id} cannot complete while plan status is {gate}"
            assignment = self.assignments.get(owner)
            if not assignment or assignment.get("task_id") != task.id:
                cwd, error = self._worktree_cwd_resolver(task)
                if error:
                    return f"Task {task_id} cannot complete: {error}"
                self.assignments[owner] = {"task_id": task.id, "cwd": cwd}
            task.status = "completed"
            self.save(task)
            unblocked = [
                t.subject
                for t in self.list_all()
                if t.status == "pending" and t.blockedBy and self.can_start(t.id)
            ]
        print(f"  \033[32m[complete] {task.subject}\033[0m")
        msg = f"Completed {task.id} ({task.subject})"
        if unblocked:
            msg += f"\nUnblocked: {', '.join(unblocked)}"
            print(f"  \033[33m[unblocked] {', '.join(unblocked)}\033[0m")
        return msg

    def assignment_cwd(self, owner: str) -> Path:
        with self.lock:
            assignment = self.assignments.get(owner)
            task = self.owner_in_progress(owner)
            if task and (not assignment or assignment.get("task_id") != task.id):
                cwd, error = self._worktree_cwd_resolver(task)
                if error:
                    raise ValueError(error)
                assignment = {"task_id": task.id, "cwd": cwd}
                self.assignments[owner] = assignment
            elif not assignment:
                return self.workdir
            task = self.load(str(assignment["task_id"]))
            if task.status not in {"in_progress", "completed"} or task.owner != owner:
                raise ValueError(f"Assignment for {owner} is no longer active")
            cwd, error = self._worktree_cwd_resolver(task)
            if error:
                raise ValueError(error)
            if cwd.resolve() != Path(str(assignment["cwd"])).resolve():
                raise ValueError(f"Assignment cwd changed for task {task.id}")
            return cwd

    def release_completed_assignment(self, owner: str) -> bool:
        """Release a completed cwd lease only at a model turn boundary."""
        with self.lock:
            assignment = self.assignments.get(owner)
            if not assignment:
                return False
            task = self.load(str(assignment["task_id"]))
            if task.status != "completed" or task.owner != owner:
                return False
            self.assignments.pop(owner, None)
            self.advance_assignment_version(owner)
            self._on_assignment_release(owner)
            return True

    def release_abandoned_assignment(self, owner: str) -> None:
        """Return abandoned teammate work to the task board on thread exit."""
        with self.lock:
            try:
                task = self.owner_in_progress(owner)
                if task:
                    task.status = "pending"
                    task.owner = None
                    self.save(task)
            finally:
                self.assignments.pop(owner, None)
                self.advance_assignment_version(owner)
                self._on_assignment_release(owner)

    def scan_unclaimed(self) -> list[Task]:
        with self.lock:
            ready: list[Task] = []
            for task in self.list_all():
                if (
                    task.status != "pending"
                    or task.owner is not None
                    or not self.can_start(task.id)
                ):
                    continue
                _, error = self._worktree_cwd_resolver(task)
                if not error:
                    ready.append(task)
            return ready

    def claim_next(self, owner: str) -> Task | None:
        with self.lock:
            if self.assignments.get(owner) or self.owner_in_progress(owner):
                return None
        for task in self.scan_unclaimed():
            result = self.claim(task.id, owner=owner)
            if result.startswith("Claimed "):
                return self.load(task.id)
        return None

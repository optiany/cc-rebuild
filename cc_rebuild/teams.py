"""Persistent Agent Teams, File-Backed MessageBus, and Protocol State Machine (s13 + s15).

Decoupled from Anthropic SDK: every teammate thread runs its WORK -> result -> IDLE
-> auto-claim cycle through the injected `LLMProvider`.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .hooks import HookManager
from .llm.base import LLMProvider
from .llm.types import (
    LLMRequest,
    Message,
    ToolDefinition,
    ToolResultBlock,
    ToolUseBlock,
)
from .tasks import TaskStore
from .tools.base import (
    ProcessManager,
    call_tool_handler,
    core_file_tool_definitions,
    run_edit,
    run_glob,
    run_read,
    run_write,
)

VALID_AGENT_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
RESERVED_TEAMMATE_NAMES = {"lead", "agent"}


def is_valid_agent_name(name: str) -> bool:
    return bool(VALID_AGENT_NAME.fullmatch(name))


class MessageBus:
    """Thread-safe file-backed JSONL mailbox under `<workdir>/.mailboxes/`."""

    def __init__(self, mailboxes_dir: Path):
        self.mailboxes_dir = mailboxes_dir.resolve()
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)

    def _path(self, agent: str) -> Path:
        if not is_valid_agent_name(agent):
            raise ValueError(f"Invalid mailbox recipient: {agent!r}")
        path = (self.mailboxes_dir / f"{agent}.jsonl").resolve()
        if not path.is_relative_to(self.mailboxes_dir):
            raise ValueError(f"Mailbox path escapes directory: {agent!r}")
        return path

    def _read_unlocked(self, agent: str) -> list[dict[str, Any]]:
        inbox = self._path(agent)
        if not inbox.exists():
            return []
        msgs = [
            json.loads(line)
            for line in inbox.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        inbox.unlink()
        return msgs

    def send(
        self,
        from_agent: str,
        to_agent: str,
        content: str,
        msg_type: str = "message",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        msg = {
            "from": from_agent,
            "to": to_agent,
            "content": content,
            "type": msg_type,
            "ts": time.time(),
            "metadata": metadata or {},
        }
        with self._changed:
            self.mailboxes_dir.mkdir(parents=True, exist_ok=True)
            with self._path(to_agent).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(msg, ensure_ascii=True) + "\n")
            self._changed.notify_all()
        print(
            f"  \033[33m[bus] {from_agent} -> {to_agent}: "
            f"({msg_type}) {content[:50]}\033[0m"
        )

    def read_inbox(self, agent: str) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_unlocked(agent)

    def peek(self, agent: str) -> bool:
        with self._lock:
            inbox = self._path(agent)
            return inbox.exists() and inbox.stat().st_size > 0

    def wait_for_messages(
        self,
        agent: str,
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._changed:
            while not self.peek(agent):
                remaining = (
                    None if deadline is None else deadline - time.monotonic()
                )
                if remaining is not None and remaining <= 0:
                    return []
                self._changed.wait(remaining)
            return self._read_unlocked(agent)


@dataclass
class ProtocolState:
    request_id: str
    type: str
    sender: str
    target: str
    status: str
    payload: str
    work_version: int | None = None
    task_id: str | None = None
    created_at: float = field(default_factory=time.time)


class TeamManager:
    """Coordinates persistent teammates, shutdown & plan approval protocols."""

    def __init__(
        self,
        provider: LLMProvider,
        model: str,
        task_store: TaskStore,
        hooks: HookManager,
        process_manager: ProcessManager,
        mailboxes_dir: Path,
        idle_scan_interval: float = 2.0,
    ):
        self.provider = provider
        self.model = model
        self.task_store = task_store
        self.hooks = hooks
        self.process_manager = process_manager
        self.bus = MessageBus(mailboxes_dir)
        self.idle_scan_interval = idle_scan_interval

        self.lock = threading.RLock()
        self.active_teammates: dict[str, str] = {}
        self.plan_gates: dict[str, str] = {}
        self.plan_request_ids: dict[str, str] = {}
        self.pending_requests: dict[str, ProtocolState] = {}

        # Wire assignment lifecycle callbacks into TaskStore
        self.task_store.set_team_callbacks(
            plan_gate_getter=lambda owner: self.plan_gates.get(
                owner, "not_required"
            ),
            on_version_advance=self._on_assignment_version_advance,
            on_release=self._on_assignment_release,
        )

    def _on_assignment_version_advance(self, owner: str) -> None:
        with self.lock:
            if (
                owner in self.plan_gates
                and self.plan_gates[owner] != "not_required"
            ):
                self.plan_gates[owner] = "required"
            self.plan_request_ids.pop(owner, None)

    def _on_assignment_release(self, owner: str) -> None:
        with self.lock:
            if owner in self.plan_gates:
                self.plan_gates[owner] = "not_required"

    def new_request_id(self) -> str:
        with self.lock:
            while True:
                req_id = f"req_{random.randint(0, 999999):06d}"
                if req_id not in self.pending_requests:
                    return req_id

    def match_response(
        self,
        response_type: str,
        request_id: str,
        approve: bool,
        from_agent: str,
        to_agent: str,
    ) -> bool:
        with self.lock:
            state = self.pending_requests.get(request_id)
            if not state:
                print(f"  \033[31m[protocol] unknown request_id: {request_id}\033[0m")
                return False
            expected = {
                "shutdown": "shutdown_response",
                "plan_approval": "plan_approval_response",
            }[state.type]
            if response_type != expected:
                print(
                    f"  \033[31m[protocol] expected {expected}, "
                    f"got {response_type}\033[0m"
                )
                return False
            if from_agent != state.target or to_agent != state.sender:
                print(f"  \033[31m[protocol] {request_id} responder mismatch\033[0m")
                return False
            if state.status != "pending":
                return False
            state.status = "approved" if approve else "rejected"
        icon = "approved" if approve else "rejected"
        color = "32" if approve else "31"
        print(
            f"  \033[{color}m[protocol] {state.type} {icon} "
            f"({request_id}: {state.status})\033[0m"
        )
        return True

    def consume_lead_inbox(self, *, route_protocol: bool = True) -> list[dict[str, Any]]:
        msgs = self.bus.read_inbox("lead")
        if route_protocol:
            for msg in msgs:
                meta = msg.get("metadata", {})
                req_id = meta.get("request_id", "")
                msg_type = msg.get("type", "")
                if req_id and msg_type.endswith("_response"):
                    self.match_response(
                        msg_type,
                        req_id,
                        bool(meta.get("approve", False)),
                        msg.get("from", ""),
                        msg.get("to", ""),
                    )
        return msgs

    @staticmethod
    def format_team_events(msgs: list[dict[str, Any]]) -> str:
        lines = []
        for msg in msgs:
            req_id = msg.get("metadata", {}).get("request_id")
            suffix = f" request_id={req_id}" if req_id else ""
            lines.append(
                f"[{msg['type']}{suffix}] {msg['from']}: {msg['content']}"
            )
        return "[Team events]\n" + "\n".join(lines)

    def apply_plan_response(
        self, name: str, msg: dict[str, Any]
    ) -> tuple[bool, str]:
        metadata = msg.get("metadata", {})
        request_id = metadata.get("request_id", "")
        work_version, task_id = self.task_store.current_work_identity(name)
        with self.lock:
            state = self.pending_requests.get(request_id)
            expected_id = self.plan_request_ids.get(name)
            valid = (
                msg.get("from") == "lead"
                and msg.get("to") == name
                and request_id == expected_id
                and state is not None
                and state.type == "plan_approval"
                and state.sender == name
                and state.target == "lead"
                and state.work_version == work_version
                and state.task_id == task_id
                and state.status in {"approved", "rejected"}
                and bool(metadata.get("approve", False))
                == (state.status == "approved")
            )
            if not valid:
                return False, "[Ignored plan response: request mismatch]"
            self.plan_gates[name] = state.status
            self.active_teammates[name] = "working"
            self.plan_request_ids.pop(name, None)
            outcome = state.status
        return True, f"[Plan {outcome}] {msg['content']}"

    def apply_shutdown_request(
        self, name: str, msg: dict[str, Any]
    ) -> tuple[bool, str]:
        request_id = msg.get("metadata", {}).get("request_id", "")
        with self.lock:
            state = self.pending_requests.get(request_id)
            valid = (
                msg.get("from") == "lead"
                and msg.get("to") == name
                and state is not None
                and state.type == "shutdown"
                and state.sender == "lead"
                and state.target == name
                and state.status == "pending"
                and self.active_teammates.get(name) != "stopping"
            )
            if not valid:
                return False, "[Ignored shutdown request: request mismatch]"
            self.active_teammates[name] = "stopping"
        return True, request_id

    def _teammate_send_message(self, from_name: str, to: str, content: str) -> str:
        with self.lock:
            if to != "lead" and to not in self.active_teammates:
                return f"Agent '{to}' is not active"
        self.bus.send(from_name, to, content)
        return f"Sent to {to}"

    def _teammate_submit_plan(self, from_name: str, plan: str) -> str:
        with self.task_store.lock:
            assignment = self.task_store.assignments.get(from_name)
            task_id = str(assignment["task_id"]) if assignment else None
            work_version = self.task_store.assignment_versions.get(from_name, 0)
            with self.lock:
                if self.plan_gates.get(from_name) == "pending":
                    return "A plan is already waiting for review."
                req_id = self.new_request_id()
                self.pending_requests[req_id] = ProtocolState(
                    request_id=req_id,
                    type="plan_approval",
                    sender=from_name,
                    target="lead",
                    status="pending",
                    payload=plan,
                    work_version=work_version,
                    task_id=task_id,
                )
                self.plan_gates[from_name] = "pending"
                self.plan_request_ids[from_name] = req_id
                self.active_teammates[from_name] = "waiting_approval"
        self.bus.send(
            from_name,
            "lead",
            plan,
            "plan_approval_request",
            {"request_id": req_id},
        )
        return f"Plan submitted ({req_id}). Wait for Lead's decision."

    def _run_teammate_tool(
        self,
        name: str,
        block: ToolUseBlock,
        handlers: dict[str, Callable[..., Any]],
    ) -> str:
        gate = self.plan_gates.get(name, "not_required")
        if block.name in {"bash", "write_file", "edit_file"} and gate not in {
            "not_required",
            "approved",
        }:
            return f"Blocked: plan status is {gate}."
        blocked = self.hooks.trigger("PreToolUse", block)
        if blocked is not None:
            return str(blocked)
        handler = handlers.get(block.name)
        output = call_tool_handler(handler, block.input, block.name)
        self.hooks.trigger("PostToolUse", block, output)
        return str(output)

    @staticmethod
    def _teammate_tool_definitions() -> list[ToolDefinition]:
        return [
            *core_file_tool_definitions(include_background=False),
            ToolDefinition(
                name="send_message",
                description="Send an intermediate message to 'lead' or an active teammate.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "to": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["to", "content"],
                },
            ),
            ToolDefinition(
                name="submit_plan",
                description="Submit a plan for Lead approval.",
                input_schema={
                    "type": "object",
                    "properties": {"plan": {"type": "string"}},
                    "required": ["plan"],
                },
            ),
            ToolDefinition(
                name="list_tasks",
                description="List all tasks on the board.",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            ToolDefinition(
                name="claim_task",
                description="Claim a pending task.",
                input_schema={
                    "type": "object",
                    "properties": {"task_id": {"type": "string"}},
                    "required": ["task_id"],
                },
            ),
            ToolDefinition(
                name="complete_task",
                description="Mark an in-progress task as completed.",
                input_schema={
                    "type": "object",
                    "properties": {"task_id": {"type": "string"}},
                    "required": ["task_id"],
                },
            ),
        ]

    # -- Lead-facing Team Operations --

    def spawn_teammate(
        self,
        name: str,
        role: str,
        prompt: str,
        task_id: str | None = None,
        require_plan: bool = False,
    ) -> str:
        if not is_valid_agent_name(name):
            return (
                "Invalid teammate name: use 1-64 letters, digits, "
                "underscores, or dashes"
            )
        if name.lower() in RESERVED_TEAMMATE_NAMES:
            return f"Invalid teammate name: '{name}' is reserved by the runtime"
        with self.lock:
            if any(
                existing.casefold() == name.casefold()
                for existing in self.active_teammates
            ):
                return f"Teammate '{name}' already exists"
            self.active_teammates[name] = "working"
            self.plan_gates[name] = "required" if require_plan else "not_required"
            self.task_store.assignment_versions[name] = 0

        if task_id:
            try:
                claimed = self.task_store.claim(task_id, owner=name)
            except (FileNotFoundError, ValueError) as exc:
                claimed = f"Error: {exc}"
            if not claimed.startswith("Claimed "):
                with self.lock:
                    self.active_teammates.pop(name, None)
                    self.plan_gates.pop(name, None)
                    self.task_store.assignment_versions.pop(name, None)
                return f"Cannot spawn teammate '{name}': {claimed}"

        system = (
            f"You are '{name}', a {role}. "
            "Use tools to complete tasks. "
            "You can list and claim tasks from the board. If the initial "
            "message contains [Assigned task], it is already claimed; do not "
            "call claim_task for it again. "
            "The runtime runs every filesystem tool in the claimed task's "
            "working directory. When asked for a plan, submit it before "
            "bash, write_file, or edit_file and wait for approval. The runtime "
            "delivers your final text to Lead. Use send_message only for "
            "intermediate coordination, and address the coordinator as 'lead'."
        )

        def handle_inbox_message(msg: dict[str, Any], messages: list[Message]) -> bool:
            msg_type = msg.get("type", "message")
            if msg_type == "shutdown_request":
                accepted, notice = self.apply_shutdown_request(name, msg)
                if not accepted:
                    messages.append(Message.user(notice))
                    return False
                self.bus.send(
                    name,
                    "lead",
                    "Shutting down gracefully.",
                    "shutdown_response",
                    {"request_id": notice, "approve": True},
                )
                print(
                    f"  \033[35m[protocol] {name} approved shutdown ({notice})\033[0m"
                )
                return True

            if msg_type == "plan_approval_response":
                _, notice = self.apply_plan_response(name, msg)
                messages.append(Message.user(notice))
            elif msg_type == "plan_request":
                messages.append(
                    Message.user(f"[Plan required] {msg['content']}")
                )
            elif msg_type == "message":
                messages.append(
                    Message.user(
                        f"[Message from {msg['from']}] {msg['content']}"
                    )
                )
            return False

        def run_loop() -> None:
            def current_cwd() -> tuple[Path | None, str | None]:
                if name not in self.task_store.assignments:
                    return None, "Error: Claim a Task before using workspace tools."
                try:
                    return self.task_store.assignment_cwd(name), None
                except (FileNotFoundError, ValueError) as exc:
                    return None, f"Error: Invalid task assignment: {exc}"

            def _bash(command: str) -> str:
                cwd, err = current_cwd()
                return err or self.process_manager.run_bash(command, cwd=cwd)  # type: ignore[arg-type]

            def _read(path: str, limit: int | None = None, offset: int = 0) -> str:
                cwd, err = current_cwd()
                return err or run_read(path, cwd=cwd, limit=limit, offset=offset)  # type: ignore[arg-type]

            def _write(path: str, content: str) -> str:
                cwd, err = current_cwd()
                return err or run_write(path, content, cwd=cwd)  # type: ignore[arg-type]

            def _edit(path: str, old_text: str, new_text: str) -> str:
                cwd, err = current_cwd()
                return err or run_edit(path, old_text, new_text, cwd=cwd)  # type: ignore[arg-type]

            def _glob(pattern: str) -> str:
                cwd, err = current_cwd()
                return err or run_glob(pattern, cwd=cwd)  # type: ignore[arg-type]

            def _list_tasks() -> str:
                tasks = self.task_store.list_all()
                if not tasks:
                    return "No tasks."
                return "\n".join(
                    f"  {t.id}: {t.subject} [{t.status}]"
                    + (f" (wt:{t.worktree})" if t.worktree else "")
                    for t in tasks
                )

            def _claim_task(tid: str) -> str:
                try:
                    return self.task_store.claim(tid, owner=name)
                except ValueError as exc:
                    return f"Error: {exc}"
                except FileNotFoundError:
                    return f"Error: Task {tid} not found"

            def _complete_task(tid: str) -> str:
                try:
                    return self.task_store.complete(tid, owner=name)
                except ValueError as exc:
                    return f"Error: {exc}"
                except FileNotFoundError:
                    return f"Error: Task {tid} not found"

            initial_prompt = prompt
            if task_id:
                task = self.task_store.load(task_id)
                initial_prompt += (
                    f"\n\n[Assigned task {task.id}] {task.subject}\n"
                    f"{task.description}\n"
                    f"Work directory: {self.task_store.assignment_cwd(name)}"
                )
            if require_plan:
                initial_prompt += (
                    "\n\n[Plan required] Submit a plan and wait for "
                    "Lead approval before bash, write_file, or edit_file."
                )

            messages: list[Message] = [Message.user(initial_prompt)]
            sub_tools = self._teammate_tool_definitions()
            sub_handlers: dict[str, Callable[..., Any]] = {
                "bash": _bash,
                "read_file": _read,
                "write_file": _write,
                "edit_file": _edit,
                "glob": _glob,
                "send_message": lambda to, content: self._teammate_send_message(
                    name, to, content
                ),
                "submit_plan": lambda plan: self._teammate_submit_plan(name, plan),
                "list_tasks": _list_tasks,
                "claim_task": lambda task_id: _claim_task(task_id),
                "complete_task": lambda task_id: _complete_task(task_id),
            }

            should_stop = False
            while not should_stop:
                for msg in self.bus.read_inbox(name):
                    if handle_inbox_message(msg, messages):
                        should_stop = True
                        break
                if should_stop:
                    break

                with self.lock:
                    self.active_teammates[name] = "working"

                try:
                    response = self.provider.complete(
                        LLMRequest(
                            model=self.model,
                            system=system,
                            messages=messages,
                            tools=sub_tools,
                            max_tokens=8000,
                        )
                    )
                except Exception as exc:
                    self.bus.send(
                        name, "lead", f"{type(exc).__name__}: {exc}", "error"
                    )
                    break

                messages.append(response.to_assistant_message())
                if response.has_tool_use:
                    results = [
                        ToolResultBlock(
                            tool_use_id=block.id,
                            content=self._run_teammate_tool(
                                name, block, sub_handlers
                            ),
                        )
                        for block in response.tool_uses
                    ]
                    messages.append(Message.user(results))
                    continue

                summary = response.text
                gate = self.plan_gates.get(name, "not_required")
                if gate != "pending" and summary:
                    self.bus.send(name, "lead", summary, "result")
                if gate == "pending":
                    with self.lock:
                        self.active_teammates[name] = "waiting_approval"
                else:
                    self.task_store.release_completed_assignment(name)
                    with self.lock:
                        self.active_teammates[name] = "idle"
                    self.bus.send(
                        name, "lead", "Waiting for more work.", "idle_notification"
                    )

                while True:
                    inbox = self.bus.wait_for_messages(
                        name, self.idle_scan_interval
                    )
                    if inbox:
                        for msg in inbox:
                            if handle_inbox_message(msg, messages):
                                should_stop = True
                                break
                        if should_stop or messages[-1].role == "user":
                            break
                        continue

                    next_task = self.task_store.claim_next(name)
                    if not next_task:
                        continue
                    try:
                        workdir = str(self.task_store.assignment_cwd(name))
                    except (FileNotFoundError, ValueError) as exc:
                        workdir = f"unavailable ({exc})"
                    messages.append(
                        Message.user(
                            f"[Auto-claimed task {next_task.id}] "
                            f"{next_task.subject}\n{next_task.description}\n"
                            f"Work directory: {workdir}"
                        )
                    )
                    print(
                        f"  \033[32m[idle] {name} claimed "
                        f"{next_task.id}: {next_task.subject}\033[0m"
                    )
                    break

        def run() -> None:
            try:
                run_loop()
            except Exception as exc:
                try:
                    self.bus.send(
                        name, "lead", f"{type(exc).__name__}: {exc}", "error"
                    )
                except Exception:
                    pass
            finally:
                try:
                    self.task_store.release_abandoned_assignment(name)
                except Exception as exc:
                    try:
                        self.bus.send(
                            name,
                            "lead",
                            f"Assignment cleanup failed: {type(exc).__name__}: {exc}",
                            "error",
                        )
                    except Exception:
                        pass
                with self.lock:
                    self.active_teammates.pop(name, None)
                    self.plan_gates.pop(name, None)
                    self.plan_request_ids.pop(name, None)
                print(f"  \033[32m[teammate] {name} finished\033[0m")

        threading.Thread(target=run, daemon=True).start()
        print(f"  \033[36m[teammate] {name} spawned as {role}\033[0m")
        assigned = f" for {task_id}" if task_id else " without an initial Task"
        return (
            f"Teammate '{name}' spawned as {role}{assigned}. "
            "End this turn; the runtime will deliver its events."
        )

    def list_teammates(self) -> str:
        with self.lock:
            if not self.active_teammates:
                return "No active teammates."
            return "\n".join(
                f"{name}: {status}"
                for name, status in sorted(self.active_teammates.items())
            )

    def send_message(self, to: str, content: str) -> str:
        with self.lock:
            if to not in self.active_teammates:
                return f"Teammate '{to}' is not active"
        self.bus.send("lead", to, content)
        return f"Sent to {to}"

    def request_shutdown(self, teammate: str) -> str:
        with self.lock:
            if teammate not in self.active_teammates:
                return f"Teammate '{teammate}' is not active"
            req_id = self.new_request_id()
            self.pending_requests[req_id] = ProtocolState(
                request_id=req_id,
                type="shutdown",
                sender="lead",
                target=teammate,
                status="pending",
                payload="",
            )
        self.bus.send(
            "lead",
            teammate,
            "Finish the current step and shut down.",
            "shutdown_request",
            {"request_id": req_id},
        )
        print(
            f"  \033[35m[protocol] shutdown_request -> {teammate} ({req_id})\033[0m"
        )
        return f"Shutdown requested from {teammate} ({req_id})"

    def request_plan(self, teammate: str, task: str) -> str:
        with self.lock:
            if teammate not in self.active_teammates:
                return f"Teammate '{teammate}' is not active"
            self.plan_gates[teammate] = "required"
        self.bus.send("lead", teammate, task, "plan_request")
        return f"Plan requested from {teammate}"

    def review_plan(
        self,
        request_id: str,
        approve: bool,
        feedback: str = "",
    ) -> str:
        state = self.pending_requests.get(request_id)
        if not state:
            return f"Request {request_id} not found"
        work_version, task_id = self.task_store.current_work_identity(state.sender)
        with self.lock:
            state = self.pending_requests.get(request_id)
            if not state:
                return f"Request {request_id} not found"
            if state.type != "plan_approval":
                return f"Request {request_id} is not a plan"
            if state.status != "pending":
                return f"Request {request_id} already {state.status}"
            if state.work_version != work_version or state.task_id != task_id:
                return f"Request {request_id} belongs to an earlier assignment"
            if self.plan_request_ids.get(state.sender) != request_id:
                return f"Request {request_id} is not the current plan"
            state.status = "approved" if approve else "rejected"
        content = feedback or (
            "Plan approved." if approve else "Revise the plan and submit it again."
        )
        self.bus.send(
            "lead",
            state.sender,
            content,
            "plan_approval_response",
            {"request_id": request_id, "approve": approve},
        )
        icon = "approved" if approve else "rejected"
        print(f"  \033[32m[protocol] plan {icon} ({request_id})\033[0m")
        return f"Plan {state.status} ({request_id})"

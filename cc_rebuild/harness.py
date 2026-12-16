"""Unified Agent Harness integrating s15 + s16 (Workflow) + s17 (Goal Loop)
on top of the decoupled LLM adapter layer.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable

from .background import BackgroundTaskManager
from .compaction import ContextCompactor
from .config import RuntimeConfig
from .console import ConsoleBroker
from .cron import CronJob, CronScheduler
from .goal import (
    CLEAR_ALIASES,
    GoalController,
    GoalError,
    PromptGoalEvaluator,
    TurnResult,
)
from .hooks import HookManager, PermissionPolicy, install_default_hooks
from .llm.base import LLMProvider
from .llm.factory import create_provider, default_model_for, normalize_provider_name
from .llm.types import (
    LLMRequest,
    LLMResponse,
    Message,
    TextBlock,
    ToolDefinition,
    ToolResultBlock,
)
from .mcp import MCPManager
from .memory import MemoryManager
from .prompt import PromptAssembler
from .recovery import (
    CONTINUATION_PROMPT,
    RecoveryState,
    call_with_retry,
    is_prompt_too_long_error,
)
from .skills import SkillRegistry
from .subagent import SubagentRunner
from .tasks import TaskStore
from .teams import TeamManager
from .tools.base import (
    ProcessManager,
    TodoStore,
    call_tool_handler,
    core_file_tool_definitions,
    run_edit,
    run_glob,
    run_read,
    run_write,
)
from .tools.pool import ToolPool
from .workflow import (
    WORKFLOW_TOOL_DEFINITION,
    ProviderAgentRunner,
    WorkflowRuntime,
)
from .worktree import WorktreeManager


class AgentHarness:
    """Cohesive runtime assembling all 17 chapters into one dependency-injected host."""

    def __init__(
        self,
        config: RuntimeConfig,
        *,
        provider: LLMProvider | None = None,
        goal_evaluator: Any | None = None,
        console: ConsoleBroker | None = None,
        register_signals: bool = False,
        enable_memory: bool = True,
    ):
        self.config = config
        self.workdir = config.workdir.resolve()
        self.provider: LLMProvider = provider or create_provider(
            config.provider,
            workdir=self.workdir,
            headless_tool_mode=config.headless_tool_mode,
        )
        self.model = config.model
        self.enable_memory = enable_memory

        self.console = console or ConsoleBroker()
        self.process_manager = ProcessManager(register_signals=register_signals)
        self.hooks = HookManager()
        self.mcp = MCPManager()
        self.permission_policy = PermissionPolicy(
            workdir=self.workdir,
            console=self.console,
            interactive=config.interactive_permissions,
            mcp_policy_lookup=self.mcp.policy_for,
        )
        install_default_hooks(
            self.hooks, self.permission_policy, self.console, self.workdir
        )

        # Workspace & planning subsystems
        self.todos = TodoStore()
        self.skills = SkillRegistry(config.skills_dir)
        self.prompt_assembler = PromptAssembler(self.workdir, self.skills)
        self.tasks = TaskStore(self.workdir, config.tasks_dir)
        self.background = BackgroundTaskManager(
            self.process_manager, self.hooks, self._agent_cwd
        )
        self.worktrees = WorktreeManager(
            self.workdir,
            self.tasks,
            config.worktrees_dir,
            has_running_background_in_cwd=self.background.has_running_in_cwd,
        )
        self.cron = CronScheduler(config.durable_cron_path)

        # Provider-backed subsystems (all use the decoupled LLMProvider)
        self.memory = MemoryManager(
            self.workdir, self.provider, self.model, config.memory_dir
        )
        self.compactor = ContextCompactor(
            self.provider,
            self.model,
            config.transcripts_dir,
            config.tool_results_dir,
            context_limit=config.context_limit,
            keep_recent_tool_results=config.keep_recent_tool_results,
            persist_threshold=config.persist_threshold,
        )
        self.subagent = SubagentRunner(
            self.workdir,
            self.provider,
            self.model,
            self.hooks,
            self.process_manager,
            max_tokens=config.default_max_tokens,
        )
        self.teams = TeamManager(
            self.provider,
            self.model,
            self.tasks,
            self.hooks,
            self.process_manager,
            config.mailboxes_dir,
        )

        # s16 Workflow Runtime
        self.workflows = WorkflowRuntime(
            store_dir=config.workflows_dir,
            runner_factory=lambda: ProviderAgentRunner(self.provider, self.model),
        )

        # s17 Goal Loop
        if goal_evaluator is None:
            eval_provider = (
                create_provider(
                    config.goal_evaluator_provider,
                    workdir=self.workdir,
                    headless_tool_mode=config.headless_tool_mode,
                )
                if config.goal_evaluator_provider
                else self.provider
            )
            eval_model = config.goal_evaluator_model or (
                default_model_for(config.goal_evaluator_provider)
                if config.goal_evaluator_provider else self.model
            )
            goal_evaluator = PromptGoalEvaluator(eval_provider, eval_model)
        self.goal = GoalController(
            evaluator=goal_evaluator,
            block_cap=config.stop_hook_block_cap,
        )

        # Built-in 27 tools (26 from s15 + Workflow from s16)
        self.tool_pool = self._build_tool_pool()

        # Session state
        self.messages: list[Message] = []
        self.context: dict[str, Any] = {}
        self.active_user_request: str = "(no active user request)"
        self.rounds_since_todo: int = 0
        self.total_tokens: int = 0
        self.agent_lock = threading.Lock()
        self._async_stop = threading.Event()
        self._services_started = False

    # -- Provider Switching --

    def switch_provider(
        self,
        provider_name: str,
        model: str | None = None,
    ) -> str:
        """Hot-swap the underlying LLM provider across all subsystems."""
        canonical = normalize_provider_name(provider_name)
        new_provider = create_provider(
            canonical,
            workdir=self.workdir,
            headless_tool_mode=self.config.headless_tool_mode,
        )
        new_model = model or default_model_for(canonical)
        self.provider = new_provider
        self.model = new_model
        if canonical != self.config.provider:
            self.config.fallback_model = None
        self.config.provider = canonical
        self.config.model = new_model

        self.memory.provider = new_provider
        self.memory.model = new_model
        self.compactor.provider = new_provider
        self.compactor.model = new_model
        self.subagent.provider = new_provider
        self.subagent.model = new_model
        self.teams.provider = new_provider
        self.teams.model = new_model
        if isinstance(self.goal.evaluator, PromptGoalEvaluator) and not self.config.goal_evaluator_provider:
            self.goal.evaluator.provider = new_provider
            if not self.config.goal_evaluator_model:
                self.goal.evaluator.model = new_model
        return f"Switched provider -> {self.provider.describe()} (model={self.model})"

    # -- Agent CWD Helpers --

    def _agent_cwd(self) -> tuple[Path | None, str | None]:
        try:
            return self.tasks.assignment_cwd("agent"), None
        except (FileNotFoundError, ValueError) as exc:
            return None, f"Error: Invalid task assignment: {exc}"

    def _run_agent_bash(self, command: str, run_in_background: bool = False) -> str:
        cwd, err = self._agent_cwd()
        return err or self.process_manager.run_bash(command, cwd, run_in_background)  # type: ignore[arg-type]

    def _run_agent_read(
        self, path: str, limit: int | None = None, offset: int = 0
    ) -> str:
        cwd, err = self._agent_cwd()
        return err or run_read(path, cwd, limit=limit, offset=offset)  # type: ignore[arg-type]

    def _run_agent_write(self, path: str, content: str) -> str:
        cwd, err = self._agent_cwd()
        return err or run_write(path, content, cwd)  # type: ignore[arg-type]

    def _run_agent_edit(self, path: str, old_text: str, new_text: str) -> str:
        cwd, err = self._agent_cwd()
        return err or run_edit(path, old_text, new_text, cwd)  # type: ignore[arg-type]

    def _run_agent_glob(self, pattern: str) -> str:
        cwd, err = self._agent_cwd()
        return err or run_glob(pattern, cwd)  # type: ignore[arg-type]

    # -- Tool Registry --

    def _build_tool_pool(self) -> ToolPool:
        def _create_task(subject: str, description: str = "") -> str:
            task = self.tasks.create(subject, description)
            print(f"  \033[34m[create] {task.subject}\033[0m")
            return f"Created {task.id}: {task.subject}"

        def _update_task(task_id: str, addBlockedBy: list[str]) -> str:
            try:
                task = self.tasks.update_dependencies(task_id, addBlockedBy)
            except ValueError as exc:
                return f"Error: {exc}"
            except FileNotFoundError:
                return f"Error: Task {task_id} not found"
            deps = ", ".join(task.blockedBy) or "(none)"
            print(f"  \033[34m[update] {task.subject} blockedBy: {deps}\033[0m")
            return f"Updated {task.id} blockedBy: {deps}"

        def _list_tasks() -> str:
            items = self.tasks.list_all()
            if not items:
                return "No tasks."
            return "\n".join(
                f"  {t.id}: {t.subject} [{t.status}]"
                + (f" (wt:{t.worktree})" if t.worktree else "")
                for t in items
            )

        def _get_task(task_id: str) -> str:
            try:
                return self.tasks.get_json(task_id)
            except ValueError as exc:
                return f"Error: {exc}"
            except FileNotFoundError:
                return f"Error: task {task_id} not found"

        def _claim_task(task_id: str) -> str:
            try:
                return self.tasks.claim(task_id, owner="agent")
            except ValueError as exc:
                return f"Error: {exc}"
            except FileNotFoundError:
                return f"Error: task {task_id} not found"

        def _complete_task(task_id: str) -> str:
            try:
                return self.tasks.complete(task_id, owner="agent")
            except ValueError as exc:
                return f"Error: {exc}"
            except FileNotFoundError:
                return f"Error: task {task_id} not found"

        def _schedule_cron(
            cron: str,
            prompt: str,
            recurring: bool = True,
            durable: bool = True,
        ) -> str:
            result = self.cron.schedule(cron, prompt, recurring, durable)
            if isinstance(result, str):
                return f"Error: {result}"
            return f"Scheduled {result.id}: '{cron}' -> {prompt}"

        tools: list[ToolDefinition] = [
            *core_file_tool_definitions(include_background=True),
            ToolDefinition(
                name="todo_write",
                description="Create and manage a task list for the current session.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "todos": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "content": {"type": "string"},
                                    "status": {
                                        "type": "string",
                                        "enum": [
                                            "pending",
                                            "in_progress",
                                            "completed",
                                        ],
                                    },
                                },
                                "required": ["content", "status"],
                            },
                        }
                    },
                    "required": ["todos"],
                },
            ),
            ToolDefinition(
                name="task",
                description="Launch a focused subagent. Returns only its final summary.",
                input_schema={
                    "type": "object",
                    "properties": {"description": {"type": "string"}},
                    "required": ["description"],
                },
            ),
            ToolDefinition(
                name="load_skill",
                description="Load the full content of a skill by name.",
                input_schema={
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            ),
            ToolDefinition(
                name="compact",
                description="Summarize earlier conversation and continue with compacted context.",
                input_schema={
                    "type": "object",
                    "properties": {"focus": {"type": "string"}},
                    "required": [],
                },
            ),
            WORKFLOW_TOOL_DEFINITION,
            ToolDefinition(
                name="create_task",
                description="Create a task and return its runtime-generated ID.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "subject": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["subject"],
                    "additionalProperties": False,
                },
            ),
            ToolDefinition(
                name="update_task",
                description="Add dependencies using IDs returned by create_task.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "task_id": {
                            "type": "string",
                            "pattern": "^task_[0-9a-f]{8}$",
                        },
                        "addBlockedBy": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "pattern": "^task_[0-9a-f]{8}$",
                            },
                            "minItems": 1,
                        },
                    },
                    "required": ["task_id", "addBlockedBy"],
                    "additionalProperties": False,
                },
            ),
            ToolDefinition(
                name="list_tasks",
                description="List all tasks.",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            ToolDefinition(
                name="get_task",
                description="Get full task details.",
                input_schema={
                    "type": "object",
                    "properties": {"task_id": {"type": "string"}},
                    "required": ["task_id"],
                },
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
                description="Complete an in-progress task.",
                input_schema={
                    "type": "object",
                    "properties": {"task_id": {"type": "string"}},
                    "required": ["task_id"],
                },
            ),
            ToolDefinition(
                name="schedule_cron",
                description=(
                    "Schedule a cron job. cron is 5-field: min hour dom month dow. "
                    "For one-shot reminders, compute the target minute and set recurring=false."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "cron": {"type": "string"},
                        "prompt": {"type": "string"},
                        "recurring": {"type": "boolean"},
                        "durable": {"type": "boolean"},
                    },
                    "required": ["cron", "prompt"],
                },
            ),
            ToolDefinition(
                name="list_crons",
                description="List registered cron jobs.",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            ToolDefinition(
                name="cancel_cron",
                description="Cancel a cron job by ID.",
                input_schema={
                    "type": "object",
                    "properties": {"job_id": {"type": "string"}},
                    "required": ["job_id"],
                },
            ),
            ToolDefinition(
                name="spawn_teammate",
                description="Spawn a persistent teammate.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "pattern": "^[A-Za-z0-9_-]{1,64}$",
                        },
                        "role": {"type": "string"},
                        "prompt": {"type": "string"},
                        "task_id": {
                            "type": "string",
                            "pattern": "^task_[0-9a-f]{8}$",
                        },
                        "require_plan": {"type": "boolean"},
                    },
                    "required": ["name", "role", "prompt"],
                },
            ),
            ToolDefinition(
                name="list_teammates",
                description="List active teammates.",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            ToolDefinition(
                name="send_message",
                description="Send message to a teammate.",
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
                name="request_shutdown",
                description="Request a teammate to shut down.",
                input_schema={
                    "type": "object",
                    "properties": {"teammate": {"type": "string"}},
                    "required": ["teammate"],
                },
            ),
            ToolDefinition(
                name="request_plan",
                description="Ask a teammate to submit a plan.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "teammate": {"type": "string"},
                        "task": {"type": "string"},
                    },
                    "required": ["teammate", "task"],
                },
            ),
            ToolDefinition(
                name="review_plan",
                description="Approve or reject a submitted plan.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "request_id": {"type": "string"},
                        "approve": {"type": "boolean"},
                        "feedback": {"type": "string"},
                    },
                    "required": ["request_id", "approve"],
                },
            ),
            ToolDefinition(
                name="create_worktree",
                description="Create a task-bound git worktree for a pending task.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "pattern": "^(?!.*\\.\\.)[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
                            "maxLength": 64,
                        },
                        "task_id": {"type": "string"},
                    },
                    "required": ["name", "task_id"],
                    "additionalProperties": False,
                },
            ),
            ToolDefinition(
                name="connect_mcp",
                description="Connect to an MCP server (docs, deploy) and discover tools.",
                input_schema={
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            ),
        ]

        handlers: dict[str, Callable[..., Any]] = {
            "bash": self._run_agent_bash,
            "read_file": self._run_agent_read,
            "write_file": self._run_agent_write,
            "edit_file": self._run_agent_edit,
            "glob": self._run_agent_glob,
            "todo_write": self.todos.update,
            "task": self.subagent.run,
            "load_skill": self.skills.load,
            "Workflow": self.workflows.run_workflow_sync,
            "create_task": _create_task,
            "update_task": _update_task,
            "list_tasks": _list_tasks,
            "get_task": _get_task,
            "claim_task": _claim_task,
            "complete_task": _complete_task,
            "schedule_cron": _schedule_cron,
            "list_crons": self.cron.list_formatted,
            "cancel_cron": self.cron.cancel,
            "spawn_teammate": self.teams.spawn_teammate,
            "list_teammates": self.teams.list_teammates,
            "send_message": self.teams.send_message,
            "request_shutdown": self.teams.request_shutdown,
            "request_plan": self.teams.request_plan,
            "review_plan": self.teams.review_plan,
            "create_worktree": self.worktrees.create,
            "connect_mcp": self.mcp.connect,
        }
        return ToolPool(tools, handlers)

    # -- Context & LLM Call --

    def update_context(self) -> dict[str, Any]:
        self.context = {
            "memory_catalog": self.memory.read_index() if self.enable_memory else "",
            "memories": (
                self.memory.load_memories(self.messages)
                if self.enable_memory and self.messages
                else ""
            ),
            "connected_mcp": self.mcp.connected_names(),
            "active_teammates": sorted(self.teams.active_teammates.keys()),
            "active_goal": self.goal.active.condition if self.goal.active else None,
        }
        return self.context

    def _call_llm(
        self,
        tools: list[ToolDefinition],
        state: RecoveryState,
        max_tokens: int,
    ) -> LLMResponse:
        system = self.prompt_assembler.assemble(self.context)

        def complete_attempt() -> LLMResponse:
            request = LLMRequest(
                model=state.current_model,
                system=system,
                messages=self.messages,
                tools=tools,
                max_tokens=max_tokens,
            )
            return self.provider.complete(request)

        return call_with_retry(
            complete_attempt,
            state,
            max_retries=self.config.max_retries,
            max_consecutive_529=self.config.max_consecutive_529,
            base_delay_ms=self.config.base_delay_ms,
        )

    def _build_user_content(
        self, results: list[ToolResultBlock]
    ) -> list[ToolResultBlock | TextBlock]:
        content: list[ToolResultBlock | TextBlock] = list(results)
        for note in self.background.collect_notifications():
            content.append(TextBlock(text=note))
        return content

    def _inject_background_notifications(self) -> bool:
        notes = self.background.collect_notifications()
        if not notes:
            return False
        self.messages.append(
            Message.user([TextBlock(text=note) for note in notes])
        )
        return True

    # -- Unified Agent Loop (s15 + s16 + s17) --

    def run_loop(self, active_request: str) -> TurnResult:
        state = RecoveryState(
            current_model=self.model,
            fallback_model=self.config.fallback_model,
        )
        max_tokens = self.config.default_max_tokens
        unacknowledged_crons: list[CronJob] = []
        turns = 0

        while True:
            if (
                self.config.max_turns is not None
                and turns >= self.config.max_turns
            ):
                self.hooks.trigger("Stop", self.messages)
                self.tasks.release_completed_assignment("agent")
                return TurnResult(
                    text="",
                    status="max_turns",
                    reason="global max_turns reached; the goal remains active",
                )

            # 1. Inject due cron jobs
            fired = self.cron.consume_queue()
            unacknowledged_crons.extend(fired)
            for job in fired:
                self.messages.append(Message.user(f"[Scheduled] {job.prompt}"))
                self.console.emit(f"  \033[35m[cron inject] {job.prompt[:60]}\033[0m")
            if fired:
                sched_reqs = "\n".join(
                    f"Run scheduled task: {job.prompt}" for job in fired
                )
                active_request = f"{active_request}\n{sched_reqs}".strip()

            # 2. Inject completed background notifications
            self._inject_background_notifications()

            # 3. Todo drift reminder
            if self.rounds_since_todo >= 3:
                self.messages.append(
                    Message.user("<reminder>Update your todos.</reminder>")
                )
                self.rounds_since_todo = 0

            # 4. 4-stage context compaction + live context & tool pool assembly
            self.compactor.prepare(self.messages, active_request)
            self.update_context()
            tools, handlers = self.tool_pool.assemble(self.mcp)

            # 5. Resilient LLM call (with reactive compaction on PromptTooLongError)
            turns += 1
            try:
                response = self._call_llm(tools, state, max_tokens)
            except Exception as exc:
                if (
                    is_prompt_too_long_error(exc)
                    and not state.has_attempted_reactive_compact
                ):
                    self.messages[:] = self.compactor.reactive_compact(
                        self.messages, active_request
                    )
                    state.has_attempted_reactive_compact = True
                    turns -= 1
                    continue
                self.cron.restore(unacknowledged_crons)
                err_text = f"[Error] {type(exc).__name__}: {exc}"
                self.messages.append(Message.assistant([TextBlock(text=err_text)]))
                self.tasks.release_completed_assignment("agent")
                return TurnResult(text=err_text, status="error", reason=str(exc))

            self.total_tokens += response.usage.total_tokens
            self.cron.acknowledge(unacknowledged_crons)
            unacknowledged_crons.clear()

            # 6. max_tokens escalation & continuation recovery
            if response.stop_reason == "max_tokens":
                if not state.has_escalated:
                    max_tokens = self.config.escalated_max_tokens
                    state.has_escalated = True
                    self.console.emit(
                        f"  \033[33m[max_tokens] retry with {max_tokens}\033[0m"
                    )
                    continue
                self.messages.append(response.to_assistant_message())
                if state.recovery_count < self.config.max_recovery_retries:
                    self.messages.append(Message.user(CONTINUATION_PROMPT))
                    state.recovery_count += 1
                    continue
                self.tasks.release_completed_assignment("agent")
                return TurnResult(text=response.text, status="max_tokens")

            max_tokens = self.config.default_max_tokens
            state.has_escalated = False
            self.messages.append(response.to_assistant_message())

            # 7. Return boundary -> s17 Goal Loop Stop Gate -> Stop hooks -> Memory
            if not response.has_tool_use:
                decision = self.goal.evaluate_after_turn(
                    self.messages,
                    background_running=self.background.has_running(),
                )
                if decision.action == "block":
                    cond = self.goal.active.condition if self.goal.active else ""
                    self.messages.append(
                        Message.user(
                            "[Goal still active]\n"
                            f"Condition: {cond}\n"
                            f"Evaluator: {decision.reason}\n"
                            "Continue working and surface the missing evidence."
                        )
                    )
                    self.console.emit(
                        f"  \033[33m[goal] blocked stop: {decision.reason}\033[0m"
                    )
                    continue

                self.hooks.trigger("Stop", self.messages)
                if self.enable_memory:
                    self.memory.remember_after_turn(self.messages)
                self.tasks.release_completed_assignment("agent")
                return TurnResult(
                    text=response.text,
                    status=decision.action,
                    reason=decision.reason,
                )

            # 8. Dispatch tool calls (PreToolUse -> background/compact/handler -> PostToolUse)
            results: list[ToolResultBlock] = []
            compact_requested = False
            for block in response.tool_uses:
                self.console.emit(f"\033[36m> {block.name}\033[0m")

                if block.name == "compact":
                    results.append(
                        ToolResultBlock(
                            tool_use_id=block.id,
                            content=(
                                "[Compaction requested. This completed turn will be summarized.]"
                            ),
                        )
                    )
                    compact_requested = True
                    continue

                blocked = self.hooks.trigger("PreToolUse", block)
                if blocked is not None:
                    results.append(
                        ToolResultBlock(
                            tool_use_id=block.id, content=str(blocked), is_error=True
                        )
                    )
                    continue

                if self.background.should_run_background(block.name, block.input):
                    try:
                        bg_id = self.background.start(block)
                        output = (
                            f"[Background task {bg_id} started] "
                            "Result will arrive as a task_notification."
                        )
                    except Exception as exc:
                        output = (
                            f"Error: Failed to start background task: "
                            f"{type(exc).__name__}: {exc}"
                        )
                    results.append(
                        ToolResultBlock(tool_use_id=block.id, content=output)
                    )
                    continue

                handler = handlers.get(block.name)
                output = call_tool_handler(handler, block.input, block.name)
                self.hooks.trigger("PostToolUse", block, output)
                self.console.emit(str(output)[:300])

                if block.name == "todo_write":
                    self.rounds_since_todo = 0
                else:
                    self.rounds_since_todo += 1

                results.append(
                    ToolResultBlock(tool_use_id=block.id, content=str(output))
                )

            self.messages.append(Message.user(self._build_user_content(results)))
            if compact_requested:
                self.messages[:] = self.compactor.compact_history(
                    self.messages, active_request
                )

    # -- Slash Command & User Submission Entry Point --

    def submit(self, text: str) -> TurnResult:
        """Handle user input, slash commands (`/goal`, `/provider`, `/status`, `/help`), and run loop."""
        stripped = text.strip()
        if not stripped:
            return TurnResult(text="", status="noop")

        if stripped == "/help":
            return TurnResult(
                text=(
                    "Commands:\n"
                    "  /goal                  Show active goal status\n"
                    "  /goal <condition>      Set a completion goal and start working\n"
                    "  /goal clear            Clear active goal (aliases: stop/off/reset/none/cancel)\n"
                    "  /provider              Show current LLM provider and model\n"
                    "  /provider <p> [model]  Hot-switch provider (anthropic|openai|deepseek|agy|codex|mock)\n"
                    "  /workflows             List registered host workflows\n"
                    "  /status                Show runtime status summary\n"
                    "  q / exit               Quit"
                ),
                status="help",
            )

        if stripped == "/provider":
            return TurnResult(
                text=f"Provider: {self.provider.describe()} | Model: {self.model}",
                status="status",
            )

        if stripped.startswith("/provider "):
            parts = stripped.split()
            target_provider = parts[1]
            target_model = parts[2] if len(parts) > 2 else None
            try:
                msg = self.switch_provider(target_provider, target_model)
                return TurnResult(text=msg, status="switched")
            except ValueError as exc:
                return TurnResult(text=f"Error: {exc}", status="error", reason=str(exc))

        if stripped == "/workflows":
            lines = [
                f"  - {name}: {meta['description']} (phases: {', '.join(meta.get('phases', [])) or '-'})"
                for name, (meta, _) in sorted(self.workflows.workflows.items())
            ]
            return TurnResult(
                text="Registered workflows:\n" + ("\n".join(lines) or "  (none)"),
                status="status",
            )

        if stripped == "/status":
            lines = [
                f"Workspace:  {self.workdir}",
                f"Provider:   {self.provider.describe()}",
                f"Model:      {self.model}",
                f"Tokens:     {self.total_tokens}",
                f"Goal:       {self.goal.active.condition if self.goal.active else '(none)'}",
                f"Teammates:  {', '.join(sorted(self.teams.active_teammates)) or '(none)'}",
                f"MCP:        {', '.join(self.mcp.connected_names()) or '(none)'}",
                f"Workflows:  {', '.join(sorted(self.workflows.workflows)) or '(none)'}",
            ]
            return TurnResult(text="\n".join(lines), status="status")

        if stripped == "/goal":
            return TurnResult(
                text=self.goal.status(self.total_tokens), status="status"
            )

        if stripped.startswith("/goal "):
            argument = stripped[6:].strip()
            if argument.lower() in CLEAR_ALIASES:
                return TurnResult(text=self.goal.clear(), status="cleared")
            try:
                self.goal.set_goal(argument, self.total_tokens)
            except GoalError as exc:
                return TurnResult(text=f"Error: {exc}", status="error", reason=str(exc))
            prompt_text = argument
        else:
            prompt_text = text

        with self.agent_lock:
            self.hooks.trigger("UserPromptSubmit", text)
            self.active_user_request = prompt_text
            self.messages.append(Message.user(prompt_text))
            self.goal.begin_query()
            result = self.run_loop(prompt_text)
            self.update_context()
            return result

    # -- Background Services & Async Event Loop --

    def start_services(self) -> None:
        if self._services_started:
            return
        self.cron.start()
        self._async_stop.clear()
        threading.Thread(target=self._async_event_loop, daemon=True).start()
        self._services_started = True

    def stop_services(self) -> None:
        self._async_stop.set()
        self.cron.stop()
        self.process_manager.stop_all()

    def _async_event_loop(self) -> None:
        while not self._async_stop.wait(1.0):
            with self.agent_lock:
                fired = self.cron.peek_queue()
                inbox = self.teams.consume_lead_inbox(route_protocol=True)
                has_bg = self.background.has_pending_notifications()
                if not fired and not inbox and not has_bg:
                    continue

                turn_start = len(self.messages)
                scheduled_requests: list[str] = []
                for job in fired:
                    scheduled_requests.append(f"Run scheduled task: {job.prompt}")
                    self.console.emit(
                        f"  \033[35m[cron auto] {job.prompt[:60]}\033[0m"
                    )
                if inbox:
                    self.messages.append(
                        Message.user(self.teams.format_team_events(inbox))
                    )
                    self.console.emit(
                        f"  \033[33m[team auto] {len(inbox)} events\033[0m"
                    )
                active_req = (
                    "\n".join(scheduled_requests)
                    if scheduled_requests
                    else self.active_user_request
                )
                self.goal.begin_query()
                result = self.run_loop(active_req)
                self.update_context()
                self.print_turn_assistants(turn_start)
                if result.reason and result.status in (
                    "achieved",
                    "failed",
                    "limit",
                    "error",
                ):
                    self.console.emit(
                        f"  \033[35m[goal] {result.status}: {result.reason}\033[0m"
                    )

    def print_turn_assistants(self, turn_start: int) -> None:
        for msg in self.messages[turn_start:]:
            if msg.role != "assistant":
                continue
            txt = msg.text()
            if txt:
                self.console.emit(txt)

"""根据运行配置组装 Agent，协调模型调用、工具执行与后台事件。"""

from __future__ import annotations

import threading

from .background import BackgroundTaskManager
from .commands import TurnResult, handle_input
from .compaction import ContextCompactor
from .config import RuntimeConfig
from .console import ConsoleBroker
from .cron import CronJob, CronScheduler
from .goal import GoalController, PromptGoalEvaluator
from .hooks import HookManager, PermissionPolicy, install_default_hooks
from .llm.factory import PROVIDERS, create_provider
from .llm.session import ModelSession
from .llm.types import (
    LLMRequest,
    LLMResponse,
    Message,
    PromptTooLongError,
    TextBlock,
    ToolDefinition,
    ToolResultBlock,
)
from .mcp import MCPManager
from .memory import MemoryManager
from .prompt import PromptAssembler, PromptContext
from .recovery import (
    CONTINUATION_PROMPT,
    RecoveryState,
    call_with_retry,
)
from .skills import SkillRegistry
from .subagent import SubagentRunner
from .tasks import TaskStore
from .teams import TeamManager
from .tools.base import ProcessManager
from .tools.builtin import build_tool_pool
from .tools.execution import execute_tool
from .tools.pool import Handler
from .workflow import WorkflowRuntime
from .worktree import WorktreeManager


class AgentHarness:
    """管理一次会话的消息、工具和各子系统的运行状态。"""

    def __init__(self, config: RuntimeConfig):
        """按配置创建内置组件，交互模式的后台服务由 CLI 单独启动。"""
        self.config = config
        root = config.workdir
        self.session = ModelSession.start(config)

        # 工具执行环境：所有角色共用权限策略和进程管理。
        self.console = ConsoleBroker()
        self.process_manager = ProcessManager()
        self.hooks = HookManager()
        self.mcp = MCPManager()
        policy = PermissionPolicy(root, self.console, interactive=config.interactive_permissions, mcp=self.mcp)
        install_default_hooks(self.hooks, policy, self.console, root)

        # 工作区与会话能力
        skills = SkillRegistry(root / "skills")
        self.prompt_assembler = PromptAssembler(root, skills)
        self.memory = MemoryManager(root, self.session)
        self.compactor = ContextCompactor(self.session, config)
        self.tasks = TaskStore(root)
        self.background = BackgroundTaskManager(self.process_manager, self.hooks, self.tasks)
        self.cron = CronScheduler(root / ".scheduled_tasks.json")
        self.worktrees = WorktreeManager(root, self.tasks, self.background)
        self.subagent = SubagentRunner(
            root, self.session, self.hooks, self.process_manager, config.default_max_tokens
        )
        self.teams = TeamManager(
            self.session, self.tasks, self.hooks, self.process_manager, config.default_max_tokens
        )
        self.workflows = WorkflowRuntime(root, self.session)
        self.goal = self._build_goal()
        self.tool_pool = build_tool_pool(
            processes=self.process_manager,
            tasks=self.tasks,
            skills=skills,
            subagent=self.subagent,
            workflows=self.workflows,
            cron=self.cron,
            teams=self.teams,
            worktrees=self.worktrees,
            mcp=self.mcp,
        )

        # 会话状态
        self.messages: list[Message] = []
        self.active_user_request: str = "(no active user request)"
        self.rounds_since_todo: int = 0
        self.total_tokens: int = 0
        self.agent_lock = threading.Lock()
        self._async_stop = threading.Event()
        self._services_started = False

    def _build_goal(self) -> GoalController:
        """评估默认共用主会话，只有显式指定评估服务时才创建独立会话。"""
        name = self.config.goal_evaluator_provider
        session = self.session
        if name:
            session = ModelSession(create_provider(name, self.config), PROVIDERS[name].model, None)
        evaluator = PromptGoalEvaluator(session, self.config.goal_evaluator_model)
        return GoalController(evaluator, self.config.stop_hook_block_cap)

    def submit(self, text: str) -> TurnResult:
        """控制命令和用户请求共用会话锁，后台唤醒与前台提交串行执行。"""
        with self.agent_lock:
            prompt = handle_input(self, text)
            if isinstance(prompt, TurnResult):
                return prompt
            self.hooks.trigger("UserPromptSubmit", text)
            self.active_user_request = prompt
            self.messages.append(Message.user(prompt))
            return self.run_loop(prompt)

    def _call_llm(
        self,
        tools: list[ToolDefinition],
        state: RecoveryState,
        max_tokens: int,
    ) -> LLMResponse:
        """每轮组装一次提示词，重试时按当前模型重建请求。"""
        context = PromptContext(
            tools=tools,
            memory_catalog=self.memory.read_index(),
            memories=self.memory.load_memories(self.messages) if self.messages else "",
            connected_mcp=self.mcp.connected_names(),
            active_goal=self.goal.active.condition if self.goal.active else None,
        )
        system = self.prompt_assembler.assemble(context)

        def complete_attempt() -> LLMResponse:
            request = LLMRequest(
                model=state.current_model,
                system=system,
                messages=self.messages,
                tools=tools,
                max_tokens=max_tokens,
            )
            return self.session.provider.complete(request)

        return call_with_retry(complete_attempt, state, self.config)

    def _append_tool_results_and_notifications(self, results: list[ToolResultBlock]) -> None:
        """工具结果排在后台通知前，避免打断模型的工具调用序列。"""
        content: list[ToolResultBlock | TextBlock] = list(results)
        content.extend(TextBlock(text=note) for note in self.background.collect_notifications())
        if content:
            self.messages.append(Message.user(content))

    def run_loop(self, active_request: str) -> TurnResult:
        """一次用户提交或后台唤醒对应一次查询，所有返回路径共用清理逻辑。"""
        self.goal.begin_query()
        try:
            return self._run_turns(active_request)
        finally:
            self.tasks.release_completed_assignment("agent")

    def _run_turns(self, active_request: str) -> TurnResult:
        """重复准备上下文、请求模型、执行工具，直到允许停止或触发限制。"""
        state = RecoveryState(self.session.model, self.session.fallback_model)
        max_tokens = self.config.default_max_tokens
        unacknowledged_crons: list[CronJob] = []
        turns = 0

        while True:
            if self.config.max_turns is not None and turns >= self.config.max_turns:
                self.hooks.trigger("Stop", self.messages)
                return TurnResult(
                    text="",
                    status="max_turns",
                    reason="maximum turns reached",
                )

            # 把定时任务和后台通知写入本轮消息，模型成功响应后再确认投递。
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

            self._append_tool_results_and_notifications([])

            # 连续执行工具时提醒模型更新清单。
            if self.rounds_since_todo >= 3:
                self.messages.append(
                    Message.user("<reminder>Update your todos.</reminder>")
                )
                self.rounds_since_todo = 0

            # 先压缩历史，再按最新工具列表构造一次请求。
            try:
                self.compactor.prepare(self.messages, active_request)
                tools, handlers = self.tool_pool.assemble(self.mcp)
                response = self._call_llm(tools, state, max_tokens)
            except Exception as exc:
                if (
                    isinstance(exc, PromptTooLongError)
                    and not state.has_attempted_reactive_compact
                ):
                    self.messages[:] = self.compactor.reactive_compact(
                        self.messages, active_request
                    )
                    state.has_attempted_reactive_compact = True
                    continue
                self.cron.restore(unacknowledged_crons)
                err_text = f"[Error] {type(exc).__name__}: {exc}"
                self.messages.append(Message.assistant([TextBlock(text=err_text)]))
                return TurnResult(text=err_text, status="error", reason=str(exc))

            turns += 1
            self.total_tokens += response.usage.total_tokens
            self.cron.acknowledge(unacknowledged_crons)
            unacknowledged_crons.clear()

            # 首次截断提高输出上限，再次截断时保留已有内容并请求续写。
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
                return TurnResult(text=response.text, status="max_tokens")

            max_tokens = self.config.default_max_tokens
            state.has_escalated = False
            self.messages.append(response.to_assistant_message())

            if response.has_tool_use:
                self._execute_tools(response, handlers, active_request)
                continue

            # 模型没有继续调用工具时，由目标评估决定能否结束。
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
            self.memory.remember_after_turn(self.messages)
            return TurnResult(
                text=response.text,
                status=decision.action,
                reason=decision.reason,
            )

    def _execute_tools(
        self, response: LLMResponse, handlers: dict[str, Handler], active_request: str
    ) -> None:
        """每个工具调用匹配一条结果，整批回填后才能压缩历史。"""
        results = []
        compact = False
        for block in response.tool_uses:
            self.console.emit(f"\033[36m> {block.name}\033[0m")
            result = execute_tool(block, handlers, self.hooks, self.background)
            results.append(result)
            self.console.emit(result.content[:300])
            if result.is_error:
                continue
            if block.name == "compact":
                compact = True
            elif block.name == "todo_write":
                self.rounds_since_todo = 0
            else:
                self.rounds_since_todo += 1

        self._append_tool_results_and_notifications(results)
        if compact:
            self.messages[:] = self.compactor.compact_history(self.messages, active_request)

    # -- Background Services & Async Event Loop --

    def start_services(self) -> None:
        """为交互会话启动定时调度和事件监听。"""
        if self._services_started:
            return
        self.cron.start()
        self._async_stop.clear()
        threading.Thread(target=self._async_event_loop, daemon=True).start()
        self._services_started = True

    def stop_services(self) -> None:
        """结束后台监听，清理本会话启动的子进程。"""
        self._async_stop.set()
        self.cron.stop()
        self.process_manager.stop_all()

    def _async_event_loop(self) -> None:
        """后台结果就绪时，与用户提交共用同一条主循环。"""
        while not self._async_stop.wait(1.0):
            with self.agent_lock:
                fired = self.cron.peek_queue()
                inbox = self.teams.consume_lead_inbox()
                has_bg = self.background.has_pending_notifications()
                if not fired and not inbox and not has_bg:
                    continue

                if inbox:
                    self.messages.append(
                        Message.user(self.teams.format_team_events(inbox))
                    )
                    self.console.emit(
                        f"  \033[33m[team auto] {len(inbox)} events\033[0m"
                    )
                # 定时任务只在主循环消费一次，避免重复拼接相同提示。
                result = self.run_loop("" if fired else self.active_user_request)
                self.console.show_result(result)

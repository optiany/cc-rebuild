"""One-shot isolated Subagent Runner (`task` tool, s06 + s15).

Spawns a fresh `messages[]` context, runs up to `max_turns` using the decoupled
`LLMProvider`, enforces the host's `PreToolUse` / `PostToolUse` hooks, and
returns ONLY the final text summary back to the parent conversation.
"""

from __future__ import annotations

from pathlib import Path

from .hooks import HookManager
from .llm.session import ModelSession
from .llm.types import LLMRequest, Message
from .tools.base import ProcessManager, file_tools
from .tools.execution import execute_tool

SUBAGENT_MAX_TURNS = 30


class SubagentRunner:
    """在固定工作目录中运行子任务，工具仅限基础文件操作和前台命令。"""

    def __init__(
        self,
        workdir: Path,
        session: ModelSession,
        hooks: HookManager,
        process_manager: ProcessManager,
        max_tokens: int,
    ):
        """创建子任务使用的工具集。"""
        self.workdir = workdir.resolve()
        self.session = session
        self.hooks = hooks
        self.max_tokens = max_tokens
        tools = file_tools(process_manager, lambda: self.workdir, background=False)
        self.definitions = tools.definitions
        self.handlers = tools.handlers

    def run(self, description: str) -> str:
        system = (
            f"You are a coding subagent at {self.workdir}. "
            "Complete the task, then return a concise final summary. "
            "Do not spawn more agents."
        )
        messages: list[Message] = [Message.user(description)]
        for _ in range(SUBAGENT_MAX_TURNS):
            response = self.session.provider.complete(
                LLMRequest(
                    model=self.session.model,
                    system=system,
                    messages=messages,
                    tools=self.definitions,
                    max_tokens=self.max_tokens,
                )
            )
            messages.append(response.to_assistant_message())
            if not response.has_tool_use:
                break

            results = [
                execute_tool(block, self.handlers, self.hooks)
                for block in response.tool_uses
            ]
            messages.append(Message.user(results))

        for msg in reversed(messages):
            if msg.role == "assistant":
                text = msg.text()
                if text:
                    return text
        return "Subagent finished without a text summary."

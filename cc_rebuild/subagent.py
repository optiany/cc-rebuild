"""One-shot isolated Subagent Runner (`task` tool, s06 + s15).

Spawns a fresh `messages[]` context, runs up to `max_turns` using the decoupled
`LLMProvider`, enforces the host's `PreToolUse` / `PostToolUse` hooks, and
returns ONLY the final text summary back to the parent conversation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from .hooks import HookManager
from .llm.base import LLMProvider
from .llm.types import LLMRequest, Message, ToolResultBlock
from .tools.base import (
    ProcessManager,
    call_tool_handler,
    core_file_tool_definitions,
    run_edit,
    run_glob,
    run_read,
    run_write,
)


class SubagentRunner:
    def __init__(
        self,
        workdir: Path,
        provider: LLMProvider,
        model: str,
        hooks: HookManager,
        process_manager: ProcessManager,
        max_turns: int = 30,
        max_tokens: int = 8000,
    ):
        self.workdir = workdir.resolve()
        self.provider = provider
        self.model = model
        self.hooks = hooks
        self.process_manager = process_manager
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self._tools = core_file_tool_definitions(include_background=False)
        self._handlers: dict[str, Callable[..., str]] = {
            "bash": lambda command: self.process_manager.run_bash(
                command, cwd=self.workdir
            ),
            "read_file": lambda path, limit=None, offset=0: run_read(
                path, cwd=self.workdir, limit=limit, offset=offset
            ),
            "write_file": lambda path, content: run_write(
                path, content, cwd=self.workdir
            ),
            "edit_file": lambda path, old_text, new_text: run_edit(
                path, old_text, new_text, cwd=self.workdir
            ),
            "glob": lambda pattern: run_glob(pattern, cwd=self.workdir),
        }

    def run(self, description: str) -> str:
        system = (
            f"You are a coding subagent at {self.workdir}. "
            "Complete the task, then return a concise final summary. "
            "Do not spawn more agents."
        )
        messages: list[Message] = [Message.user(description)]
        for _ in range(self.max_turns):
            response = self.provider.complete(
                LLMRequest(
                    model=self.model,
                    system=system,
                    messages=messages,
                    tools=self._tools,
                    max_tokens=self.max_tokens,
                )
            )
            messages.append(response.to_assistant_message())
            if not response.has_tool_use:
                break

            results: list[ToolResultBlock] = []
            for block in response.tool_uses:
                blocked = self.hooks.trigger("PreToolUse", block)
                if blocked is not None:
                    output = str(blocked)
                else:
                    handler = self._handlers.get(block.name)
                    output = call_tool_handler(handler, block.input, block.name)
                    self.hooks.trigger("PostToolUse", block, output)
                results.append(
                    ToolResultBlock(tool_use_id=block.id, content=str(output))
                )
            messages.append(Message.user(results))

        for msg in reversed(messages):
            if msg.role == "assistant":
                text = msg.text()
                if text:
                    return text
        return "Subagent finished without a text summary."

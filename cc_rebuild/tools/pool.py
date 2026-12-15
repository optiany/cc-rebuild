"""Dynamic tool pool assembler (builtin + Workflow + connected MCP tools)."""

from __future__ import annotations

from typing import Any, Callable

from ..llm.types import ToolDefinition


class ToolPool:
    """Combines static built-in tools with late-bound MCP tools each turn."""

    def __init__(
        self,
        builtin_tools: list[ToolDefinition],
        builtin_handlers: dict[str, Callable[..., Any]],
    ):
        self._builtin_tools = list(builtin_tools)
        self._builtin_handlers = dict(builtin_handlers)

    def register(
        self,
        definition: ToolDefinition,
        handler: Callable[..., Any],
    ) -> None:
        self._builtin_tools = [
            t for t in self._builtin_tools if t.name != definition.name
        ]
        self._builtin_tools.append(definition)
        self._builtin_handlers[definition.name] = handler

    def assemble(
        self,
        mcp_manager: Any | None = None,
    ) -> tuple[list[ToolDefinition], dict[str, Callable[..., Any]]]:
        tools = list(self._builtin_tools)
        handlers = dict(self._builtin_handlers)
        if mcp_manager is not None:
            mcp_tools, mcp_handlers = mcp_manager.discover_tools(
                existing_names={t.name for t in tools}
            )
            tools.extend(mcp_tools)
            handlers.update(mcp_handlers)
        return tools, handlers

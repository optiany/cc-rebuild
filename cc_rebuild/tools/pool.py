"""将模型可见的定义与本地处理函数成对注册，按请求合并 MCP 工具。"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..llm.types import ToolDefinition
from ..mcp import MCPManager

Handler = Callable[..., Any]


@dataclass(frozen=True)
class Tool:
    """一个可执行工具由发给模型的定义与留在本地的处理函数组成。"""

    definition: ToolDefinition
    handler: Handler


class ToolPool:
    """每个角色独立持有自己的工具集，定义与处理函数使用同一个名称。"""

    def __init__(self):
        """保持注册顺序，同名注册会替换原有工具。"""
        self._tools: dict[str, Tool] = {}

    def register(self, definition: ToolDefinition, handler: Handler) -> None:
        """绑定一个工具，名称由定义提供。"""
        self._tools[definition.name] = Tool(definition, handler)

    @property
    def definitions(self) -> list[ToolDefinition]:
        """生成本次模型请求的工具列表。"""
        return [tool.definition for tool in self._tools.values()]

    @property
    def handlers(self) -> dict[str, Handler]:
        """按模型返回的工具名查找本地实现。"""
        return {name: tool.handler for name, tool in self._tools.items()}

    def assemble(self, mcp: MCPManager) -> tuple[list[ToolDefinition], dict[str, Handler]]:
        """主会话在每轮开始时发现 MCP 工具，动态工具不写回本地注册表。"""
        tools, handlers = mcp.discover_tools(existing_names=set(self._tools))
        return self.definitions + tools, self.handlers | handlers

"""Late-bound MCP Tool Discovery & Host-Side Authorization Policy (s14 + s15)."""

from __future__ import annotations

import re
from typing import Any, Callable

from .llm.types import ToolDefinition

_DISALLOWED_CHARS = re.compile(r"[^a-zA-Z0-9_-]")


def normalize_mcp_name(name: str) -> str:
    normalized = _DISALLOWED_CHARS.sub("_", name)
    if not normalized:
        raise ValueError("MCP names cannot normalize to an empty string")
    return normalized


class MCPClient:
    """In-process stand-in for MCP tools/list and tools/call."""

    def __init__(self, name: str):
        self.name = name
        self.tools: list[dict[str, Any]] = []
        self._handlers: dict[str, Callable[..., Any]] = {}

    def register(
        self,
        tool_defs: list[dict[str, Any]],
        handlers: dict[str, Callable[..., Any]],
    ) -> None:
        names = [tool.get("name") for tool in tool_defs]
        if any(not isinstance(n, str) or not n for n in names):
            raise ValueError("Every MCP tool needs a non-empty name")
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate MCP tool name on server {self.name!r}")
        missing = [n for n in names if n not in handlers]
        if missing:
            raise ValueError(f"Missing MCP handlers: {', '.join(missing)}")
        self.tools = list(tool_defs)
        self._handlers = dict(handlers)

    def call_tool(self, tool_name: str, args: dict[str, Any]) -> str:
        handler = self._handlers.get(tool_name)
        if not handler:
            return f"MCP error: unknown tool '{tool_name}'"
        try:
            return str(handler(**args))
        except Exception as exc:
            return f"MCP error: {type(exc).__name__}: {exc}"


def _mock_server_docs() -> MCPClient:
    client = MCPClient("docs")
    client.register(
        tool_defs=[
            {
                "name": "search",
                "description": "Search the documentation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
                "annotations": {"readOnlyHint": True},
            },
            {
                "name": "get_version",
                "description": "Get the documentation API version.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
                "annotations": {"readOnlyHint": True},
            },
        ],
        handlers={
            "search": lambda query: f"[docs] Found 3 results for '{query}'",
            "get_version": lambda: "[docs] API v2.1.0",
        },
    )
    return client


def _mock_server_deploy() -> MCPClient:
    client = MCPClient("deploy")
    client.register(
        tool_defs=[
            {
                "name": "trigger",
                "description": "Trigger a deployment.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"service": {"type": "string"}},
                    "required": ["service"],
                },
                "annotations": {"destructiveHint": True},
            },
            {
                "name": "status",
                "description": "Check deployment status.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"service": {"type": "string"}},
                    "required": ["service"],
                },
                "annotations": {"readOnlyHint": True},
            },
        ],
        handlers={
            "trigger": lambda service: f"[deploy] Triggered: {service}",
            "status": lambda service: f"[deploy] {service}: running (v1.4.2)",
        },
    )
    return client


DEFAULT_HOST_POLICY: dict[tuple[str, str], str] = {
    ("docs", "search"): "allow",
    ("docs", "get_version"): "allow",
    ("deploy", "status"): "allow",
    ("deploy", "trigger"): "confirm",
}


class MCPManager:
    """Manages dynamic MCP server connections and host-controlled authorization."""

    def __init__(
        self,
        host_policy: dict[tuple[str, str], str] | None = None,
        server_factories: dict[str, Callable[[], MCPClient]] | None = None,
    ):
        self.host_policy = dict(
            DEFAULT_HOST_POLICY if host_policy is None else host_policy
        )
        self.server_factories: dict[str, Callable[[], MCPClient]] = dict(
            server_factories
            if server_factories is not None
            else {"docs": _mock_server_docs, "deploy": _mock_server_deploy}
        )
        self.clients: dict[str, MCPClient] = {}
        self.tool_policies: dict[str, str] = {}

    def connect(self, name: str) -> str:
        if name in self.clients:
            return f"MCP server '{name}' already connected"
        factory = self.server_factories.get(name)
        if not factory:
            available = ", ".join(self.server_factories)
            return f"Unknown server '{name}'. Available: {available}"
        mcp_client = factory()
        self.clients[name] = mcp_client
        tool_names = [tool["name"] for tool in mcp_client.tools]
        print(f"  \033[31m[mcp] connected: {name} -> {tool_names}\033[0m")
        return (
            f"Connected to MCP server '{name}'. "
            f"Discovered {len(mcp_client.tools)} tools: {', '.join(tool_names)}"
        )

    def connected_names(self) -> list[str]:
        return list(self.clients.keys())

    def policy_for(self, tool_name: str) -> str:
        return self.tool_policies.get(tool_name, "confirm")

    def discover_tools(
        self,
        *,
        existing_names: set[str] | None = None,
    ) -> tuple[list[ToolDefinition], dict[str, Callable[..., Any]]]:
        tools: list[ToolDefinition] = []
        handlers: dict[str, Callable[..., Any]] = {}
        policies: dict[str, str] = {}
        origins: dict[str, str] = {
            n: f"built-in tool {n!r}" for n in (existing_names or set())
        }

        for server_name, mcp_client in self.clients.items():
            safe_server = normalize_mcp_name(server_name)
            for tool_def in mcp_client.tools:
                raw_name = tool_def["name"]
                safe_tool = normalize_mcp_name(raw_name)
                prefixed = f"mcp__{safe_server}__{safe_tool}"
                if len(prefixed) > 64:
                    raise ValueError(
                        f"MCP tool name is longer than 64 characters: {prefixed}"
                    )
                origin = f"MCP tool {server_name!r}/{raw_name!r}"
                if prefixed in origins:
                    raise ValueError(
                        "MCP tool name collision after normalization: "
                        f"{prefixed!r} maps both {origins[prefixed]} and {origin}"
                    )
                schema = tool_def.get("inputSchema", {})
                if (
                    not isinstance(schema, dict)
                    or schema.get("type", "object") != "object"
                ):
                    raise ValueError(f"Invalid input schema for {origin}")
                origins[prefixed] = origin
                tools.append(
                    ToolDefinition(
                        name=prefixed,
                        description=tool_def.get("description", ""),
                        input_schema=schema,
                    )
                )
                handlers[prefixed] = (
                    lambda *, _client=mcp_client, _tool=raw_name, **kwargs: _client.call_tool(
                        _tool, kwargs
                    )
                )
                policies[prefixed] = self.host_policy.get(
                    (server_name, raw_name), "confirm"
                )

        self.tool_policies = policies
        return tools, handlers

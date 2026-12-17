"""Canonical, provider-agnostic LLM intermediate representation (IR).

Every subsystem in cc-rebuild (main loop, memory, compaction, subagent, teams,
workflow runtime, goal evaluator) speaks ONLY these data types. Protocol-specific
details (Anthropic content blocks, OpenAI tool_calls, DeepSeek reasoning_content,
agy/codex headless CLI envelopes) are completely isolated inside adapters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Union


# -- Content Blocks --


@dataclass
class TextBlock:
    text: str
    type: Literal["text"] = "text"

    def to_dict(self) -> dict[str, Any]:
        return {"type": "text", "text": self.text}


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any] = field(default_factory=dict)
    type: Literal["tool_use"] = "tool_use"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "tool_use",
            "id": self.id,
            "name": self.name,
            "input": self.input,
        }


@dataclass
class ToolResultBlock:
    tool_use_id: str
    content: str
    is_error: bool = False
    type: Literal["tool_result"] = "tool_result"

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": self.tool_use_id,
            "content": self.content,
        }
        if self.is_error:
            data["is_error"] = True
        return data


@dataclass
class ThinkingBlock:
    """Opaque signed block. Only replay to the provider that produced it."""

    provider: str
    data: dict[str, Any]
    type: Literal["provider_thinking"] = "provider_thinking"

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "provider": self.provider, "data": self.data}


ContentBlock = Union[TextBlock, ToolUseBlock, ToolResultBlock, ThinkingBlock]


def block_from_dict(data: Any) -> ContentBlock:
    """Convert a raw dict or existing block object into a canonical ContentBlock."""
    if isinstance(data, (TextBlock, ToolUseBlock, ToolResultBlock, ThinkingBlock)):
        return data
    if isinstance(data, dict):
        btype = data.get("type")
        if btype == "provider_thinking":
            return ThinkingBlock(provider=data["provider"], data=data["data"])
        if btype == "text":
            return TextBlock(text=str(data.get("text", "")))
        if btype == "tool_use":
            raw_input = data.get("input", {})
            return ToolUseBlock(
                id=str(data.get("id", "")),
                name=str(data.get("name", "")),
                input=raw_input if isinstance(raw_input, dict) else {},
            )
        if btype == "tool_result":
            return ToolResultBlock(
                tool_use_id=str(data.get("tool_use_id", "")),
                content=str(data.get("content", "")),
                is_error=bool(data.get("is_error", False)),
            )
    btype = getattr(data, "type", None)
    if btype == "text":
        return TextBlock(text=str(getattr(data, "text", "")))
    if btype == "tool_use":
        raw_input = getattr(data, "input", {})
        return ToolUseBlock(
            id=str(getattr(data, "id", "")),
            name=str(getattr(data, "name", "")),
            input=raw_input if isinstance(raw_input, dict) else {},
        )
    if btype == "tool_result":
        return ToolResultBlock(
            tool_use_id=str(getattr(data, "tool_use_id", "")),
            content=str(getattr(data, "content", "")),
            is_error=bool(getattr(data, "is_error", False)),
        )
    return TextBlock(text=str(data))


# -- Messages & Tool Definitions --


@dataclass
class Message:
    role: Literal["user", "assistant"]
    content: str | list[ContentBlock]
    # Preserved for reasoning models (e.g. DeepSeek multi-turn tool use)
    reasoning_content: str | None = None

    @classmethod
    def user(cls, content: str | list[ContentBlock]) -> Message:
        return cls(role="user", content=content)

    @classmethod
    def assistant(
        cls,
        content: str | list[ContentBlock],
        reasoning_content: str | None = None,
    ) -> Message:
        return cls(
            role="assistant",
            content=content,
            reasoning_content=reasoning_content,
        )

    def blocks(self) -> list[ContentBlock]:
        if isinstance(self.content, str):
            return [TextBlock(text=self.content)] if self.content else []
        return list(self.content)

    def text(self) -> str:
        if isinstance(self.content, str):
            return self.content.strip()
        return "\n".join(
            block.text for block in self.content if isinstance(block, TextBlock)
        ).strip()

    def tool_uses(self) -> list[ToolUseBlock]:
        if isinstance(self.content, str):
            return []
        return [b for b in self.content if isinstance(b, ToolUseBlock)]

    def tool_results(self) -> list[ToolResultBlock]:
        if isinstance(self.content, str):
            return []
        return [b for b in self.content if isinstance(b, ToolResultBlock)]

    def has_tool_use(self) -> bool:
        return self.role == "assistant" and bool(self.tool_uses())

    def has_tool_result(self) -> bool:
        return self.role == "user" and bool(self.tool_results())

    def to_dict(self, *, include_reasoning: bool = True) -> dict[str, Any]:
        serialized: dict[str, Any] = {
            "role": self.role,
            "content": (
                self.content
                if isinstance(self.content, str)
                else [
                    block.to_dict() for block in self.content
                    if include_reasoning or not isinstance(block, ThinkingBlock)
                ]
            ),
        }
        if include_reasoning and self.reasoning_content is not None:
            serialized["reasoning_content"] = self.reasoning_content
        return serialized

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        raw_content = data.get("content", "")
        if isinstance(raw_content, list):
            content: str | list[ContentBlock] = [
                block_from_dict(item) for item in raw_content
            ]
        else:
            content = str(raw_content)
        role = data.get("role", "user")
        if role not in ("user", "assistant"):
            role = "user"
        return cls(
            role=role,
            content=content,
            reasoning_content=data.get("reasoning_content"),
        )


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class LLMRequest:
    """一次实际发给模型的请求。调用方按任务类型选择输出上限。"""

    model: str
    messages: list[Message]
    max_tokens: int
    system: str = ""
    tools: list[ToolDefinition] = field(default_factory=list)
    temperature: float | None = None
    json_schema: dict[str, Any] | None = None


@dataclass
class LLMResponse:
    content: list[ContentBlock]
    stop_reason: Literal["end_turn", "tool_use", "max_tokens", "stop_sequence"] = "end_turn"
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    reasoning_content: str | None = None
    raw: Any = None

    @property
    def text(self) -> str:
        return "\n".join(
            block.text for block in self.content if isinstance(block, TextBlock)
        ).strip()

    @property
    def tool_uses(self) -> list[ToolUseBlock]:
        return [b for b in self.content if isinstance(b, ToolUseBlock)]

    @property
    def has_tool_use(self) -> bool:
        return bool(self.tool_uses)

    def to_assistant_message(self) -> Message:
        return Message.assistant(
            content=list(self.content),
            reasoning_content=self.reasoning_content,
        )


# -- Normalized Error Hierarchy --


class LLMError(Exception):
    """Base error raised by any LLM provider adapter."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class RateLimitError(LLMError):
    """HTTP 429 or provider rate-limiting error."""


class OverloadedError(LLMError):
    """HTTP 529/503 or provider capacity overload error."""


class PromptTooLongError(LLMError):
    """Input exceeds model context window."""


class ProviderAuthError(LLMError):
    """Missing/invalid credentials or HTTP 401/403."""


class HeadlessCLIError(LLMError):
    """Failure invoking or parsing a headless CLI agent (agy / codex)."""

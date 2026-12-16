"""Anthropic Messages API adapter (`anthropic`).

Uses direct HTTP against `/v1/messages` with zero mandatory SDK dependency,
translating cleanly between cc-rebuild's canonical IR and Anthropic wire format.
Also works with any Anthropic-compatible gateway (MiniMax, GLM, Kimi, DeepSeek
`/anthropic`, etc.).
"""

from __future__ import annotations

import json
from typing import Any, Callable

from .base import LLMProvider, http_post_json
from .types import (
    ContentBlock,
    LLMError,
    LLMRequest,
    LLMResponse,
    Message,
    ProviderAuthError,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)

DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        api_version: str = DEFAULT_ANTHROPIC_VERSION,
        timeout: float = 120.0,
        transport: Callable[..., dict[str, Any]] | None = None,
        *,
        auth_token: str | None = None,
    ):
        self.auth_token = (auth_token or "").strip()
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEFAULT_ANTHROPIC_BASE_URL).rstrip("/")
        self.api_version = api_version
        self.timeout = timeout
        self._transport = transport or http_post_json

    def _messages_url(self) -> str:
        if self.base_url.endswith("/v1/messages"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/messages"
        return f"{self.base_url}/v1/messages"

    def build_payload(self, request: LLMRequest) -> dict[str, Any]:
        system = request.system
        if request.json_schema is not None:
            schema_note = (
                "Return ONLY a single valid JSON object matching this schema:\n"
                + json.dumps(request.json_schema, ensure_ascii=True, sort_keys=True)
            )
            system = f"{system}\n\n{schema_note}".strip()

        payload: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": [self._encode_message(m) for m in request.messages],
        }
        if system:
            payload["system"] = system
        if request.tools:
            payload["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                for tool in request.tools
            ]
        if request.temperature is not None and not request.model.startswith(
            ("claude-opus-5", "claude-sonnet-5", "claude-haiku-5", "claude-fable-5")
        ):
            payload["temperature"] = request.temperature
        return payload

    @classmethod
    def _encode_message(cls, message: Message) -> dict[str, Any]:
        if isinstance(message.content, str):
            return {"role": message.role, "content": message.content}
        blocks = []
        for block in message.content:
            if isinstance(block, ThinkingBlock):
                if block.provider == cls.name:
                    blocks.append(block.data)
            elif isinstance(block, TextBlock):
                blocks.append({"type": "text", "text": block.text})
            elif isinstance(block, ToolUseBlock):
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    }
                )
            elif isinstance(block, ToolResultBlock):
                item: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": block.tool_use_id,
                    "content": block.content,
                }
                if block.is_error:
                    item["is_error"] = True
                blocks.append(item)
        return {"role": message.role, "content": blocks}

    @classmethod
    def parse_response(cls, data: dict[str, Any]) -> LLMResponse:
        blocks: list[ContentBlock] = []
        for raw_block in data.get("content", []):
            if not isinstance(raw_block, dict):
                continue
            btype = raw_block.get("type")
            if btype in ("thinking", "redacted_thinking"):
                blocks.append(ThinkingBlock(provider=cls.name, data=raw_block))
            elif btype == "text":
                blocks.append(TextBlock(text=str(raw_block.get("text", ""))))
            elif btype == "tool_use":
                if data.get("stop_reason") == "max_tokens":
                    continue
                raw_input = raw_block.get("input")
                if not isinstance(raw_input, dict) or not raw_block.get("id") or not raw_block.get("name"):
                    raise LLMError(f"[{cls.name}] Invalid tool_use block")
                blocks.append(
                    ToolUseBlock(
                        id=str(raw_block.get("id", "")),
                        name=str(raw_block.get("name", "")),
                        input=raw_input,
                    )
                )

        raw_stop = str(data.get("stop_reason") or "end_turn")
        if raw_stop == "max_tokens":
            stop_reason = "max_tokens"
        elif raw_stop == "tool_use" or any(
            isinstance(b, ToolUseBlock) for b in blocks
        ):
            stop_reason = "tool_use"
        elif raw_stop == "stop_sequence":
            stop_reason = "stop_sequence"
        else:
            stop_reason = "end_turn"

        raw_usage = data.get("usage") or {}
        usage = Usage(
            input_tokens=int(raw_usage.get("input_tokens") or 0),
            output_tokens=int(raw_usage.get("output_tokens") or 0),
        )
        return LLMResponse(
            content=blocks,
            stop_reason=stop_reason,
            usage=usage,
            model=str(data.get("model") or ""),
            raw=data,
        )

    def complete(self, request: LLMRequest) -> LLMResponse:
        headers = {"anthropic-version": self.api_version}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        elif self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        else:
            raise ProviderAuthError(f"[{self.name}] {self.name.upper()}_API_KEY is not set.")
        payload = self.build_payload(request)
        data = self._transport(
            self._messages_url(),
            headers,
            payload,
            provider=self.name,
            timeout=self.timeout,
        )
        if "error" in data and "content" not in data:
            raise LLMError(f"[{self.name}] API error: {data['error']}")
        return self.parse_response(data)

    def describe(self) -> str:
        return f"anthropic ({self.base_url})"

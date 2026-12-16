"""OpenAI Chat Completions API adapter (`openai`).

Handles full bidirectional translation between cc-rebuild's canonical IR and
OpenAI's `/v1/chat/completions` protocol:
  - System prompt -> leading `{"role": "system"}` message
  - Assistant `ToolUseBlock` -> `assistant.tool_calls[]`
  - User `ToolResultBlock` + trailing `TextBlock` (e.g. `<task_notification>`)
    -> `role: "tool"` messages followed by a `role: "user"` message
  - `ToolDefinition` -> `{"type": "function", "function": {...}}`
  - `finish_reason` normalization (`length` -> `max_tokens`, `tool_calls` -> `tool_use`)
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
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


def _parse_json_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    try:
        parsed = json.loads(raw_args)
    except (TypeError, ValueError) as exc:
        raise LLMError("Tool arguments are not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise LLMError("Tool arguments must be a JSON object")
    return parsed


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        transport: Callable[..., dict[str, Any]] | None = None,
        use_json_schema_response_format: bool = True,
    ):
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        self.timeout = timeout
        self._transport = transport or http_post_json
        self.use_json_schema_response_format = use_json_schema_response_format

    def _completions_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _encode_messages(self, request: LLMRequest) -> list[dict[str, Any]]:
        encoded: list[dict[str, Any]] = []
        system = request.system
        if request.json_schema is not None and not self.use_json_schema_response_format:
            schema_note = (
                "Return ONLY a valid JSON object matching this schema:\n"
                + json.dumps(request.json_schema, ensure_ascii=True, sort_keys=True)
            )
            system = f"{system}\n\n{schema_note}".strip()
        if system:
            encoded.append({"role": "system", "content": system})

        for msg in request.messages:
            encoded.extend(self._encode_single_message(msg))
        return encoded

    def _encode_single_message(self, msg: Message) -> list[dict[str, Any]]:
        if msg.role == "assistant":
            text_parts = [
                b.text for b in msg.blocks() if isinstance(b, TextBlock) and b.text
            ]
            tool_uses = msg.tool_uses()
            item: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) if text_parts else None,
            }
            if tool_uses:
                item["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.input, ensure_ascii=False),
                        },
                    }
                    for call in tool_uses
                ]
            elif item["content"] is None:
                item["content"] = ""
            return [item]

        # User message: may contain pure text, tool_result blocks, or both
        # (e.g. tool_results + <task_notification> text blocks from background tasks).
        if isinstance(msg.content, str):
            return [{"role": "user", "content": msg.content}]

        out: list[dict[str, Any]] = []
        trailing_texts: list[str] = []
        for block in msg.content:
            if isinstance(block, ToolResultBlock):
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": block.tool_use_id,
                        "content": block.content,
                    }
                )
            elif isinstance(block, TextBlock) and block.text:
                trailing_texts.append(block.text)
        if trailing_texts:
            out.append({"role": "user", "content": "\n".join(trailing_texts)})
        elif not out:
            out.append({"role": "user", "content": ""})
        return out

    def build_payload(self, request: LLMRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": self._encode_messages(request),
            "max_tokens": request.max_tokens,
        }
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in request.tools
            ]
        if request.model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
            payload["max_completion_tokens"] = payload.pop("max_tokens")
        elif request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.json_schema is not None:
            if self.use_json_schema_response_format:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "structured_output",
                        "schema": request.json_schema,
                    },
                }
            else:
                payload["response_format"] = {"type": "json_object"}
        return payload

    @classmethod
    def parse_response(cls, data: dict[str, Any]) -> LLMResponse:
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"[{cls.name}] Response contained no choices: {data}")
        choice = choices[0]
        message = choice.get("message") or {}

        blocks: list[ContentBlock] = []
        content = message.get("content")
        if isinstance(content, str) and content:
            blocks.append(TextBlock(text=content))
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    blocks.append(TextBlock(text=str(part.get("text", ""))))

        finish = str(choice.get("finish_reason") or "stop")
        # A truncated call cannot be executed or replayed without its result.
        calls = [] if finish == "length" else message.get("tool_calls") or []
        for call in calls:
            fn = call.get("function") or {}
            if not call.get("id") or not fn.get("name"):
                raise LLMError(f"[{cls.name}] Tool call missing id or function name")
            blocks.append(
                ToolUseBlock(
                    id=str(call["id"]),
                    name=str(fn.get("name") or ""),
                    input=_parse_json_arguments(fn.get("arguments")),
                )
            )

        if finish == "length":
            stop_reason = "max_tokens"
        elif finish == "tool_calls" or any(
            isinstance(b, ToolUseBlock) for b in blocks
        ):
            stop_reason = "tool_use"
        else:
            stop_reason = "end_turn"

        raw_usage = data.get("usage") or {}
        usage = Usage(
            input_tokens=int(raw_usage.get("prompt_tokens") or 0),
            output_tokens=int(raw_usage.get("completion_tokens") or 0),
        )
        reasoning = message.get("reasoning_content")
        return LLMResponse(
            content=blocks,
            stop_reason=stop_reason,
            usage=usage,
            model=str(data.get("model") or ""),
            reasoning_content=str(reasoning) if reasoning is not None else None,
            raw=data,
        )

    def complete(self, request: LLMRequest) -> LLMResponse:
        if not self.api_key:
            raise ProviderAuthError(
                f"[{self.name}] {self.name.upper()}_API_KEY is not set. Configure it in .env or environment."
            )
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = self.build_payload(request)
        data = self._transport(
            self._completions_url(),
            headers,
            payload,
            provider=self.name,
            timeout=self.timeout,
        )
        if "error" in data and "choices" not in data:
            raise LLMError(f"[{self.name}] API error: {data['error']}")
        return self.parse_response(data)

    def describe(self) -> str:
        return f"{self.name} ({self.base_url})"

"""DeepSeek Flash and Pro via Chat Completions or Anthropic Messages."""

from __future__ import annotations

from typing import Any, Callable

from .anthropic import AnthropicProvider
from .openai import OpenAIProvider
from .types import LLMRequest, LLMResponse, Message

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_ANTHROPIC_URL = "https://api.deepseek.com/anthropic"


def _apply_thinking(payload: dict[str, Any], thinking: str) -> None:
    payload["thinking"] = {"type": thinking}
    if thinking == "enabled":
        payload.pop("temperature", None)


class _DeepSeekMessages(AnthropicProvider):
    name = "deepseek"

    def __init__(self, *, thinking: str, **kwargs: Any):
        super().__init__(**kwargs)
        self.thinking = thinking

    def build_payload(self, request: LLMRequest) -> dict[str, Any]:
        payload = super().build_payload(request)
        _apply_thinking(payload, self.thinking)
        return payload


class DeepSeekProvider(OpenAIProvider):
    name = "deepseek"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        protocol: str = "openai",
        timeout: float = 120.0,
        transport: Callable[..., dict[str, Any]] | None = None,
        *,
        thinking: str = "enabled",
    ):
        self.protocol = protocol.strip().lower() or "openai"
        self.thinking = thinking.strip().lower() or "enabled"
        if self.protocol not in ("openai", "anthropic"):
            raise ValueError("DEEPSEEK_PROTOCOL must be openai or anthropic")
        if self.thinking not in ("enabled", "disabled"):
            raise ValueError("DEEPSEEK_THINKING must be enabled or disabled")

        base = (base_url or DEFAULT_DEEPSEEK_BASE_URL).rstrip("/")
        if base in (DEFAULT_DEEPSEEK_BASE_URL, DEFAULT_DEEPSEEK_ANTHROPIC_URL):
            base = (
                DEFAULT_DEEPSEEK_ANTHROPIC_URL
                if self.protocol == "anthropic"
                else DEFAULT_DEEPSEEK_BASE_URL
            )
        super().__init__(
            api_key=api_key,
            base_url=base,
            timeout=timeout,
            transport=transport,
            use_json_schema_response_format=False,
        )
        self._anthropic_delegate = None
        if self.protocol == "anthropic":
            self._anthropic_delegate = _DeepSeekMessages(
                api_key=api_key, base_url=base, timeout=timeout,
                transport=transport, thinking=self.thinking,
            )

    def _encode_single_message(self, msg: Message) -> list[dict[str, Any]]:
        items = super()._encode_single_message(msg)
        if msg.role == "assistant" and msg.reasoning_content is not None:
            items[0]["reasoning_content"] = msg.reasoning_content
        return items

    def build_payload(self, request: LLMRequest) -> dict[str, Any]:
        if self._anthropic_delegate:
            return self._anthropic_delegate.build_payload(request)
        payload = super().build_payload(request)
        _apply_thinking(payload, self.thinking)
        # With tools, DeepSeek expects reasoning from all prior turns.
        if not request.tools or self.thinking == "disabled":
            for message in payload["messages"]:
                message.pop("reasoning_content", None)
        return payload

    def complete(self, request: LLMRequest) -> LLMResponse:
        if self._anthropic_delegate:
            return self._anthropic_delegate.complete(request)
        return super().complete(request)

    def describe(self) -> str:
        return f"deepseek/{self.protocol} ({self.base_url})"

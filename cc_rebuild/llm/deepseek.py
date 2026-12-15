"""DeepSeek API adapter (`deepseek` / `ds`).

Specializes the OpenAI-compatible protocol for DeepSeek's API quirks:
  1. Defaults to `https://api.deepseek.com` (and optionally supports DeepSeek's
     Anthropic-compatible endpoint via `protocol="anthropic"`).
  2. Uses `response_format={"type": "json_object"}` + schema prompt injection
     (DeepSeek does not support OpenAI's `json_schema` response_format mode).
  3. Reasoning model support (`deepseek-reasoner` / `r1`):
     - Preserves `reasoning_content` on assistant messages within an ongoing
       tool-call turn, and drops stale `reasoning_content` from earlier turns to
       save bandwidth and avoid API rejections.
     - Strips unsupported `temperature` on strict reasoner models.
"""

from __future__ import annotations

from typing import Any, Callable

from .anthropic import AnthropicProvider
from .base import LLMProvider
from .openai import OpenAIProvider
from .types import LLMRequest, LLMResponse

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_ANTHROPIC_URL = "https://api.deepseek.com/anthropic"


def _is_reasoner_model(model: str) -> bool:
    lower = model.lower()
    return "reasoner" in lower or "r1" in lower


class DeepSeekProvider(OpenAIProvider):
    name = "deepseek"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        protocol: str = "openai",
        timeout: float = 120.0,
        transport: Callable[..., dict[str, Any]] | None = None,
    ):
        self.protocol = (protocol or "openai").strip().lower()
        resolved_base = base_url or (
            DEFAULT_DEEPSEEK_ANTHROPIC_URL
            if self.protocol == "anthropic"
            else DEFAULT_DEEPSEEK_BASE_URL
        )
        super().__init__(
            api_key=api_key,
            base_url=resolved_base,
            timeout=timeout,
            transport=transport,
            use_json_schema_response_format=False,
        )
        self._anthropic_delegate: LLMProvider | None = (
            AnthropicProvider(
                api_key=api_key,
                base_url=resolved_base,
                timeout=timeout,
                transport=transport,
            )
            if self.protocol == "anthropic"
            else None
        )

    def _completions_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def build_payload(self, request: LLMRequest) -> dict[str, Any]:
        payload = super().build_payload(request)
        if _is_reasoner_model(request.model):
            payload.pop("temperature", None)
            # Keep reasoning_content only on assistant messages belonging to the
            # latest user turn (after the most recent non-tool user message).
            msgs = payload["messages"]
            last_plain_user_idx = -1
            for idx, msg in enumerate(msgs):
                if msg.get("role") == "user":
                    last_plain_user_idx = idx
            for idx, msg in enumerate(msgs):
                if msg.get("role") == "assistant" and idx < last_plain_user_idx:
                    msg.pop("reasoning_content", None)
        else:
            for msg in payload["messages"]:
                if msg.get("role") == "assistant":
                    msg.pop("reasoning_content", None)
        return payload

    def complete(self, request: LLMRequest) -> LLMResponse:
        if self._anthropic_delegate is not None:
            return self._anthropic_delegate.complete(request)
        return super().complete(request)

    def describe(self) -> str:
        return f"deepseek/{self.protocol} ({self.base_url})"

"""Deterministic offline mock provider for testing and demos."""

from __future__ import annotations

import json
from collections import deque
from typing import Callable

from .base import LLMProvider
from .types import LLMRequest, LLMResponse, TextBlock, Usage


class MockLLMProvider(LLMProvider):
    name = "mock"

    def __init__(
        self,
        responses: list[LLMResponse | Exception] | None = None,
        responder: Callable[[LLMRequest], LLMResponse] | None = None,
    ):
        self._queue: deque[LLMResponse | Exception] = deque(responses or [])
        self._responder = responder
        self.requests: list[LLMRequest] = []

    def push(self, item: LLMResponse | Exception) -> None:
        self._queue.append(item)

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if self._queue:
            nxt = self._queue.popleft()
            if isinstance(nxt, Exception):
                raise nxt
            return nxt
        if self._responder is not None:
            return self._responder(request)

        last_text = request.messages[-1].text() if request.messages else ""
        if request.json_schema is not None:
            text = json.dumps({"ok": True, "reason": "mock ok", "impossible": False})
        else:
            text = f"[mock:{request.model}] Received: {last_text[:120]}"
        return LLMResponse(
            content=[TextBlock(text=text)],
            stop_reason="end_turn",
            usage=Usage(input_tokens=max(1, len(last_text) // 4), output_tokens=max(1, len(text) // 4)),
            model=request.model or "mock-model",
        )

    def describe(self) -> str:
        return "mock (deterministic offline)"

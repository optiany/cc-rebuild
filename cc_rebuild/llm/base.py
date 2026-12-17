"""Abstract LLM provider interface and shared HTTP transport utilities."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any

from .types import (
    LLMError,
    LLMRequest,
    LLMResponse,
    OverloadedError,
    PromptTooLongError,
    ProviderAuthError,
    RateLimitError,
)


class LLMProvider(ABC):
    """Protocol-agnostic interface implemented by all API and headless adapters."""

    name: str = "base"

    @abstractmethod
    def complete(self, request: LLMRequest) -> LLMResponse:
        """Execute a single model turn and return a canonical LLMResponse."""

    def describe(self) -> str:
        return self.name


def is_prompt_too_long(body: str) -> bool:
    """识别 HTTP 和无头命令返回的上下文超限提示。"""
    lower = body.lower()
    return (
        ("prompt" in lower and "long" in lower)
        or "context_length_exceeded" in lower
        or "maximum context length" in lower
        or "max_context_window" in lower
        or "too many tokens" in lower
    )


def classify_http_error(status_code: int, body: str, provider: str) -> LLMError:
    """Map raw HTTP status + error body into normalized LLMError subclasses."""
    snippet = body.strip()[:600]
    message = f"[{provider}] HTTP {status_code}: {snippet}"
    if status_code in (401, 403):
        return ProviderAuthError(message, status_code=status_code)
    if status_code == 429:
        return RateLimitError(message, status_code=status_code)
    if status_code in (503, 529) or "overloaded" in body.lower():
        return OverloadedError(message, status_code=status_code)
    if status_code == 400 and is_prompt_too_long(body):
        return PromptTooLongError(message, status_code=status_code)
    return LLMError(message, status_code=status_code)


def http_post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    provider: str,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Send a JSON POST request using Python stdlib urllib (zero SDK lock-in)."""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url=url,
        data=data,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            err_body = str(exc)
        raise classify_http_error(exc.code, err_body, provider) from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"[{provider}] Network error: {exc.reason}") from exc
    except TimeoutError as exc:
        raise LLMError(f"[{provider}] Request timed out after {timeout}s") from exc

    try:
        parsed = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise LLMError(
            f"[{provider}] Invalid JSON response: {raw_body[:300]}"
        ) from exc
    if not isinstance(parsed, dict):
        raise LLMError(f"[{provider}] Expected JSON object response")
    return parsed

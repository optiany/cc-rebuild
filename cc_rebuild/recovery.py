"""Error recovery & retry policy for LLM calls (s08 + s15).

Handles:
  - 429 RateLimitError: exponential backoff with jitter
  - 529/503 OverloadedError: backoff + automatic fallback model switch after
    `max_consecutive_529` consecutive failures
  - PromptTooLongError detection for reactive compaction
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

from .llm.types import OverloadedError, PromptTooLongError, RateLimitError

T = TypeVar("T")

CONTINUATION_PROMPT = (
    "Continue from the previous response. Do not repeat completed work."
)


@dataclass
class RecoveryState:
    current_model: str
    fallback_model: str | None = None
    has_escalated: bool = False
    recovery_count: int = 0
    consecutive_529: int = 0
    has_attempted_reactive_compact: bool = False


def retry_delay(attempt: int, base_delay_ms: int = 500) -> float:
    base = min(base_delay_ms * (2**attempt), 32000) / 1000.0
    return base + random.uniform(0, base * 0.25)


def is_prompt_too_long_error(exc: Exception) -> bool:
    if isinstance(exc, PromptTooLongError):
        return True
    msg = str(exc).lower()
    return (
        ("prompt" in msg and "long" in msg)
        or "context_length_exceeded" in msg
        or "maximum context length" in msg
        or "max_context_window" in msg
    )


def call_with_retry(
    fn: Callable[[], T],
    state: RecoveryState,
    *,
    max_retries: int = 3,
    max_consecutive_529: int = 2,
    base_delay_ms: int = 500,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    for attempt in range(max_retries + 1):
        try:
            result = fn()
            state.consecutive_529 = 0
            return result
        except Exception as exc:
            if attempt == max_retries:
                raise
            name = type(exc).__name__.lower()
            msg = str(exc).lower()
            if isinstance(exc, RateLimitError) or "ratelimit" in name or "429" in msg:
                state.consecutive_529 = 0
                delay = retry_delay(attempt, base_delay_ms)
                print(
                    f"  \033[33m[429] retry {attempt + 1}/{max_retries} "
                    f"after {delay:.1f}s\033[0m"
                )
                sleep_fn(delay)
                continue
            if (
                isinstance(exc, OverloadedError)
                or "overloaded" in name
                or "529" in msg
                or "overloaded" in msg
            ):
                state.consecutive_529 += 1
                if (
                    state.consecutive_529 >= max_consecutive_529
                    and state.fallback_model
                    and state.fallback_model != state.current_model
                ):
                    state.current_model = state.fallback_model
                    state.consecutive_529 = 0
                    print(
                        f"  \033[31m[529] switching to {state.fallback_model}\033[0m"
                    )
                delay = retry_delay(attempt, base_delay_ms)
                print(
                    f"  \033[33m[529] retry {attempt + 1}/{max_retries} "
                    f"after {delay:.1f}s\033[0m"
                )
                sleep_fn(delay)
                continue
            raise
    raise RuntimeError(f"Max retries ({max_retries}) exceeded")

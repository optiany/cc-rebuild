"""Error recovery & retry policy for LLM calls (s08 + s15).

Handles:
  - 429 RateLimitError: exponential backoff with jitter
  - 529/503 OverloadedError: backoff + automatic fallback model switch after
    `max_consecutive_529` consecutive failures
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

from .config import RuntimeConfig
from .llm.types import OverloadedError, RateLimitError

T = TypeVar("T")

CONTINUATION_PROMPT = (
    "Continue from the previous response. Do not repeat completed work."
)


@dataclass
class RecoveryState:
    """一次用户请求的重试状态，降级不影响后续会话。"""

    current_model: str
    fallback_model: str | None
    has_escalated: bool = False
    recovery_count: int = 0
    consecutive_529: int = 0
    has_attempted_reactive_compact: bool = False


def retry_delay(attempt: int, base_delay_ms: int) -> float:
    """计算本次重试前的等待秒数，加入随机抖动。"""
    base = min(base_delay_ms * (2**attempt), 32000) / 1000.0
    return base + random.uniform(0, base * 0.25)


def call_with_retry(
    fn: Callable[[], T],
    state: RecoveryState,
    config: RuntimeConfig,
) -> T:
    """适配器负责分类错误。这里仅重试限流和过载。"""
    max_retries = config.max_retries
    for attempt in range(max_retries + 1):
        try:
            result = fn()
            state.consecutive_529 = 0
            return result
        except (RateLimitError, OverloadedError) as exc:
            if attempt == max_retries:
                raise
            overloaded = isinstance(exc, OverloadedError)
            state.consecutive_529 = state.consecutive_529 + 1 if overloaded else 0
            if (
                state.consecutive_529 >= config.max_consecutive_529
                and overloaded
                and state.fallback_model
                and state.fallback_model != state.current_model
            ):
                state.current_model = state.fallback_model
                state.consecutive_529 = 0
                print(f"  [retry] switching to {state.current_model}")
            delay = retry_delay(attempt, config.base_delay_ms)
            print(f"  [{type(exc).__name__}] retry {attempt + 1}/{max_retries} after {delay:.1f}s")
            time.sleep(delay)
    raise ValueError("max_retries must be non-negative")

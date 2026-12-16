"""Provider registry and factory for constructing decoupled LLM adapters."""

from __future__ import annotations

import os
from pathlib import Path

from .agy import AgyHeadlessProvider
from .anthropic import AnthropicProvider
from .base import LLMProvider
from .codex import CodexHeadlessProvider
from .deepseek import DeepSeekProvider
from .mock import MockLLMProvider
from .openai import OpenAIProvider

DEFAULT_PROVIDER = "deepseek"

PROVIDER_ALIASES: dict[str, str] = {
    "anthropic": "anthropic",
    "claude": "anthropic",
    "openai": "openai",
    "deepseek": "deepseek",
    "ds": "deepseek",
    "agy": "agy",
    "agy-headless": "agy",
    "antigravity": "agy",
    "codex": "codex",
    "codex-headless": "codex",
    "mock": "mock",
}

DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "claude-opus-5-5",
    "openai": "gpt-6.3-astra",
    "deepseek": "deepseek-flash",
    "agy": "gemini-4-neon-medium",
    "codex": "gpt-6.3-astra",
    "mock": "mock-model",
}

SUPPORTED_PROVIDERS = tuple(DEFAULT_MODELS)


def normalize_provider_name(name: str) -> str:
    key = name.strip().lower() or DEFAULT_PROVIDER
    if key not in PROVIDER_ALIASES:
        supported = ", ".join(SUPPORTED_PROVIDERS)
        raise ValueError(f"Unknown LLM provider {name!r}. Supported: {supported}")
    return PROVIDER_ALIASES[key]


def default_model_for(provider: str) -> str:
    canonical = normalize_provider_name(provider)
    return DEFAULT_MODELS[canonical]


def create_provider(
    provider_name: str,
    *,
    workdir: Path | None = None,
    headless_tool_mode: str | None = None,
    env: dict[str, str] | None = None,
) -> LLMProvider:
    """Instantiate an LLMProvider from canonical name/alias + environment."""
    source = env if env is not None else os.environ
    canonical = normalize_provider_name(provider_name)
    tool_mode = (
        headless_tool_mode
        or source.get("HEADLESS_TOOL_MODE")
        or "emulated"
    )

    if canonical == "anthropic":
        api_key = source.get("ANTHROPIC_API_KEY")
        return AnthropicProvider(
            api_key=api_key,
            auth_token=source.get("ANTHROPIC_AUTH_TOKEN"),
            base_url=source.get("ANTHROPIC_BASE_URL"),
            api_version=source.get("ANTHROPIC_VERSION", "2023-06-01"),
        )

    if canonical == "openai":
        return OpenAIProvider(
            api_key=source.get("OPENAI_API_KEY"),
            base_url=source.get("OPENAI_BASE_URL"),
        )

    if canonical == "deepseek":
        return DeepSeekProvider(
            api_key=source.get("DEEPSEEK_API_KEY"),
            base_url=source.get("DEEPSEEK_BASE_URL"),
            protocol=source.get("DEEPSEEK_PROTOCOL", "openai"),
            thinking=source.get("DEEPSEEK_THINKING", "enabled"),
        )

    if canonical == "agy":
        return AgyHeadlessProvider(
            binary=source.get("AGY_BIN", "agy"),
            workdir=workdir,
            tool_mode=tool_mode,
            native_mode=source.get("AGY_NATIVE_MODE", "accept-edits"),
            effort=source.get("AGY_EFFORT") or None,
            timeout=float(source.get("AGY_TIMEOUT", "300")),
            dangerously_skip_permissions=(
                source.get("AGY_SKIP_PERMISSIONS", "").lower() in ("1", "true", "yes")
            ),
        )

    if canonical == "codex":
        return CodexHeadlessProvider(
            binary=source.get("CODEX_BIN", "codex"),
            workdir=workdir,
            tool_mode=tool_mode,
            native_sandbox=source.get("CODEX_NATIVE_SANDBOX", "workspace-write"),
            timeout=float(source.get("CODEX_TIMEOUT", "300")),
        )

    return MockLLMProvider()

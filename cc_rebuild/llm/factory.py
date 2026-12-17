"""注册内置模型服务，根据启动配置创建对应的协议适配器。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .agy import AgyHeadlessProvider
from .anthropic import AnthropicProvider, DEFAULT_ANTHROPIC_VERSION
from .base import LLMProvider
from .codex import CodexHeadlessProvider
from .deepseek import DeepSeekProvider
from .mock import MockLLMProvider
from .openai import OpenAIProvider

if TYPE_CHECKING:
    from ..config import RuntimeConfig


@dataclass(frozen=True)
class ProviderInfo:
    """同一份注册信息用于参数解析、默认模型选择和 providers 命令。"""

    model: str
    description: str
    auth: str
    aliases: tuple[str, ...] = ()


DEFAULT_PROVIDER = "deepseek"
DEFAULT_CLI_TIMEOUT = 300.0
PROVIDERS = {
    "anthropic": ProviderInfo("claude-opus-5-5", "Anthropic Messages API", "ANTHROPIC_API_KEY", ("claude",)),
    "openai": ProviderInfo("gpt-6.3-astra", "OpenAI Chat Completions API", "OPENAI_API_KEY"),
    "deepseek": ProviderInfo("deepseek-flash", "DeepSeek Flash / Pro", "DEEPSEEK_API_KEY", ("ds",)),
    "agy": ProviderInfo("gemini-4-neon-medium", "Antigravity CLI", "local agy login", ("agy-headless", "antigravity")),
    "codex": ProviderInfo("gpt-6.3-astra", "Codex CLI", "local codex login", ("codex-headless",)),
    "mock": ProviderInfo("mock-model", "Deterministic offline mock", "(none)"),
}
PROVIDER_ALIASES = {
    alias: name for name, info in PROVIDERS.items() for alias in (name, *info.aliases)
}


def normalize_provider_name(name: str) -> str:
    """将用户输入或环境变量中的别名转换为注册名。"""
    key = name.strip().lower() or DEFAULT_PROVIDER
    if key not in PROVIDER_ALIASES:
        raise ValueError(f"Unknown LLM provider {name!r}. Supported: {', '.join(PROVIDERS)}")
    return PROVIDER_ALIASES[key]


def create_provider(name: str, config: RuntimeConfig) -> LLMProvider:
    """调用者提供规范名称和配置快照，仅解析当前服务的专用设置。"""
    env = config.env
    if name == "anthropic":
        return AnthropicProvider(
            api_key=env.get("ANTHROPIC_API_KEY"),
            auth_token=env.get("ANTHROPIC_AUTH_TOKEN"),
            base_url=env.get("ANTHROPIC_BASE_URL"),
            api_version=env.get("ANTHROPIC_VERSION", DEFAULT_ANTHROPIC_VERSION),
        )
    if name == "openai":
        return OpenAIProvider(api_key=env.get("OPENAI_API_KEY"), base_url=env.get("OPENAI_BASE_URL"))
    if name == "deepseek":
        return DeepSeekProvider(
            api_key=env.get("DEEPSEEK_API_KEY"),
            base_url=env.get("DEEPSEEK_BASE_URL"),
            protocol=env.get("DEEPSEEK_PROTOCOL", "openai"),
            thinking=env.get("DEEPSEEK_THINKING", "enabled"),
        )
    if name == "mock":
        return MockLLMProvider()
    if name not in ("agy", "codex"):
        raise ValueError(f"Unknown provider: {name}")

    binary = env.get(f"{name.upper()}_BIN", name)
    timeout = float(env.get(f"{name.upper()}_TIMEOUT", DEFAULT_CLI_TIMEOUT))
    if name == "agy":
        return AgyHeadlessProvider(
            binary=binary,
            workdir=config.workdir,
            tool_mode=config.headless_tool_mode,
            native_mode=env.get("AGY_NATIVE_MODE", "accept-edits"),
            effort=env.get("AGY_EFFORT") or None,
            timeout=timeout,
            dangerously_skip_permissions=env.get("AGY_SKIP_PERMISSIONS", "").lower() in ("1", "true", "yes"),
        )
    return CodexHeadlessProvider(
        binary=binary,
        workdir=config.workdir,
        tool_mode=config.headless_tool_mode,
        native_sandbox=env.get("CODEX_NATIVE_SANDBOX", "workspace-write"),
        timeout=timeout,
    )

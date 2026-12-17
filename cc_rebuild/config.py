"""启动配置：读取环境，合并显式选项，在进入运行时之前确定默认值。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .llm.factory import DEFAULT_PROVIDER, PROVIDERS, normalize_provider_name

PACKAGE_ROOT = Path(__file__).resolve().parents[1]

# 每个外部选项只声明一次映射。CLI 使用相同的字段名，优先覆盖环境值。
ENV_FIELDS = {
    "LLM_PROVIDER": ("provider", str),
    "MODEL_ID": ("model", str),
    "FALLBACK_MODEL_ID": ("fallback_model", str),
    "GOAL_EVALUATOR_PROVIDER": ("goal_evaluator_provider", str),
    "GOAL_EVALUATOR_MODEL_ID": ("goal_evaluator_model", str),
    "HEADLESS_TOOL_MODE": ("headless_tool_mode", str),
    "MAX_TURNS": ("max_turns", int),
    "CONTEXT_LIMIT": ("context_limit", int),
    "STOP_HOOK_BLOCK_CAP": ("stop_hook_block_cap", int),
}


def read_dotenv(path: Path) -> dict[str, str]:
    """读取单个文件。未安装 python-dotenv 时支持简单的 KEY=VALUE 和成对引号。"""
    if not path.is_file():
        return {}
    try:
        from dotenv import dotenv_values
    except ImportError:
        values = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if not sep or not key or key.startswith("#"):
                continue
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            values[key] = value
        return values
    return {k: v for k, v in dotenv_values(path).items() if v is not None}


def load_environment(workdir: Path) -> dict[str, str]:
    """后合并的来源优先。每次启动独立读取，避免不同工作区互相污染。"""
    env = read_dotenv(PACKAGE_ROOT / ".env")
    if workdir != PACKAGE_ROOT:
        env.update(read_dotenv(workdir / ".env"))
    env.update(os.environ)
    return env


@dataclass
class RuntimeConfig:
    """一次启动的配置快照。会话中切换的模型由 ModelSession 管理。"""

    workdir: Path
    provider: str = DEFAULT_PROVIDER
    model: str = ""
    fallback_model: str | None = None
    goal_evaluator_provider: str | None = None
    goal_evaluator_model: str | None = None
    headless_tool_mode: str = "emulated"
    interactive_permissions: bool = True
    env: dict[str, str] = field(default_factory=os.environ.copy, repr=False)

    # 主循环、请求重试与上下文压缩的默认值只在这里声明。
    max_turns: int | None = 100
    stop_hook_block_cap: int = 8
    default_max_tokens: int = 8000
    escalated_max_tokens: int = 16000
    max_retries: int = 3
    max_consecutive_529: int = 2
    max_recovery_retries: int = 2
    base_delay_ms: int = 500
    context_limit: int = 50000
    keep_recent_tool_results: int = 3
    persist_threshold: int = 30000

    def __post_init__(self) -> None:
        """统一直接构造和 CLI 启动的语义。0 表示不限制轮数。"""
        self.workdir = self.workdir.resolve()
        self.provider = normalize_provider_name(self.provider)
        self.model = self.model.strip() or PROVIDERS[self.provider].model
        if self.goal_evaluator_provider:
            self.goal_evaluator_provider = normalize_provider_name(self.goal_evaluator_provider)
        self.headless_tool_mode = self.headless_tool_mode.strip().lower()
        if self.headless_tool_mode not in ("emulated", "native"):
            raise ValueError("HEADLESS_TOOL_MODE must be emulated or native")
        if self.max_turns is not None and self.max_turns < 0:
            raise ValueError("max_turns must be non-negative")
        self.max_turns = self.max_turns or None

    @classmethod
    def from_env(cls, workdir: Path, options: dict[str, Any]) -> RuntimeConfig:
        """options 只含用户显式传入的参数。先按来源合并，再转换最终值。"""
        env = load_environment(workdir)
        values = options.copy()
        # 供应商切换时只继承该供应商自己的模型。显式 -m 始终有效。
        if "provider" in options:
            previous = env.get("LLM_PROVIDER") or cls.provider
            if normalize_provider_name(options["provider"]) != normalize_provider_name(previous):
                env.pop("MODEL_ID", None)
                env.pop("FALLBACK_MODEL_ID", None)

        for key, (name, parse) in ENV_FIELDS.items():
            if name not in values and env.get(key):
                values[name] = parse(env[key])
        return cls(workdir=workdir, env=env, **values)

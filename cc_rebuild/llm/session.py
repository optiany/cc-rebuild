"""会话中的模型选择。切换模型时保留共享对象，已经发出的请求保持原样。"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import RuntimeConfig
from .base import LLMProvider
from .factory import PROVIDERS, create_provider, normalize_provider_name


@dataclass
class ModelSession:
    """多个子系统共用当前适配器和模型。一次请求的临时降级只修改 RecoveryState。"""

    provider: LLMProvider
    model: str
    fallback_model: str | None

    @classmethod
    def start(cls, config: RuntimeConfig) -> ModelSession:
        """用启动配置建立主会话。"""
        return cls(create_provider(config.provider, config), config.model, config.fallback_model)

    def switch(self, name: str, model: str, config: RuntimeConfig) -> None:
        """先创建新适配器，再更新会话。跨服务切换时清除旧的备用模型。"""
        name = normalize_provider_name(name)
        provider = create_provider(name, config)
        if name != self.provider.name:
            self.fallback_model = None
        self.provider = provider
        self.model = model or PROVIDERS[name].model

"""Runtime configuration and lightweight .env loader."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .llm.factory import DEFAULT_PROVIDER, default_model_for, normalize_provider_name


def load_dotenv_file(dotenv_path: Path, override: bool = False) -> None:
    """Load key=value pairs from .env using python-dotenv if available, else stdlib."""
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=dotenv_path, override=override)
        return
    except ImportError:
        pass

    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if override or key not in os.environ:
            os.environ[key] = value


@dataclass
class RuntimeConfig:
    workdir: Path
    provider: str = DEFAULT_PROVIDER
    model: str = ""
    fallback_model: str | None = None
    goal_evaluator_provider: str | None = None
    goal_evaluator_model: str | None = None
    headless_tool_mode: str = "emulated"

    # Compaction & recovery tuning (preserved from s15)
    default_max_tokens: int = 8000
    escalated_max_tokens: int = 16000
    max_retries: int = 3
    max_consecutive_529: int = 2
    max_recovery_retries: int = 2
    base_delay_ms: int = 500
    context_limit: int = 50000
    keep_recent_tool_results: int = 3
    persist_threshold: int = 30000

    # Safety valves (s17 Goal Loop)
    max_turns: int | None = None
    stop_hook_block_cap: int = 8

    # Interactive permissions
    interactive_permissions: bool = True

    def __post_init__(self) -> None:
        self.provider = normalize_provider_name(self.provider)
        self.model = self.model.strip() or default_model_for(self.provider)
        if self.goal_evaluator_provider:
            self.goal_evaluator_provider = normalize_provider_name(self.goal_evaluator_provider)

    @property
    def skills_dir(self) -> Path:
        return self.workdir / "skills"

    @property
    def memory_dir(self) -> Path:
        return self.workdir / ".memory"

    @property
    def tasks_dir(self) -> Path:
        return self.workdir / ".tasks"

    @property
    def worktrees_dir(self) -> Path:
        return self.workdir / ".worktrees"

    @property
    def mailboxes_dir(self) -> Path:
        return self.workdir / ".mailboxes"

    @property
    def transcripts_dir(self) -> Path:
        return self.workdir / ".transcripts"

    @property
    def tool_results_dir(self) -> Path:
        return self.workdir / ".task_outputs" / "tool-results"

    @property
    def workflows_dir(self) -> Path:
        return self.workdir / ".workflows"

    @property
    def durable_cron_path(self) -> Path:
        return self.workdir / ".scheduled_tasks.json"

    @classmethod
    def from_env(
        cls,
        workdir: Path | None = None,
        *,
        provider: str | None = None,
        model: str | None = None,
        headless_tool_mode: str | None = None,
        max_turns: int | None = None,
        load_env: bool = True,
    ) -> RuntimeConfig:
        root = (workdir or Path.cwd()).resolve()
        if load_env:
            load_dotenv_file(root / ".env", override=False)
            # Also check repo-local .env if running from another directory
            package_root = Path(__file__).resolve().parents[1]
            if package_root != root:
                load_dotenv_file(package_root / ".env", override=False)

        configured = os.getenv("LLM_PROVIDER", DEFAULT_PROVIDER)
        resolved_provider = normalize_provider_name(provider or configured)
        # A model or fallback configured for one provider cannot follow a CLI switch.
        same_provider = resolved_provider == normalize_provider_name(configured)
        resolved_model = model or (os.getenv("MODEL_ID", "") if same_provider else "")
        env_max_turns = int(os.getenv("MAX_TURNS", "0") or "0")
        resolved_max_turns = (
            max_turns if max_turns is not None else (env_max_turns or None)
        )
        return cls(
            workdir=root,
            provider=resolved_provider,
            model=resolved_model,
            fallback_model=(os.getenv("FALLBACK_MODEL_ID") or None) if same_provider else None,
            goal_evaluator_provider=os.getenv("GOAL_EVALUATOR_PROVIDER") or None,
            goal_evaluator_model=os.getenv("GOAL_EVALUATOR_MODEL_ID") or None,
            headless_tool_mode=(
                headless_tool_mode
                or os.getenv("HEADLESS_TOOL_MODE", "emulated")
            ).strip().lower(),
            context_limit=int(os.getenv("CONTEXT_LIMIT", "50000")),
            max_turns=resolved_max_turns,
            stop_hook_block_cap=int(os.getenv("STOP_HOOK_BLOCK_CAP", "8")),
        )

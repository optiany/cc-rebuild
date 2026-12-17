"""解析会话命令。控制命令直接返回结果，普通输入和新目标进入主循环。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .goal import CLEAR_ALIASES, GoalError
from .llm.factory import PROVIDERS

if TYPE_CHECKING:
    from .harness import AgentHarness


@dataclass(frozen=True)
class TurnResult:
    """一次提交的最终结果，供 CLI 和后台事件循环展示。"""

    text: str
    status: str
    reason: str = ""


HELP = f"""Commands:
  /goal                  Show active goal status
  /goal <condition>      Set a completion goal and start working
  /goal clear            Clear active goal
  /provider              Show current LLM provider and model
  /provider <p> [model]  Switch provider ({'|'.join(PROVIDERS)})
  /workflows             List registered host workflows
  /status                Show runtime status summary
  q / exit               Quit"""


def handle_input(agent: AgentHarness, text: str) -> TurnResult | str:
    """调用者持有会话锁。返回字符串表示仍需模型处理，未知命令按普通文本转发。"""
    stripped = text.strip()
    if not stripped:
        return TurnResult("", "noop")
    command, _, argument = stripped.partition(" ")
    argument = argument.strip()
    session = agent.session

    if stripped == "/help":
        return TurnResult(HELP, "help")
    if stripped == "/status":
        lines = [
            f"Workspace:  {agent.config.workdir}",
            f"Provider:   {session.provider.describe()}",
            f"Model:      {session.model}",
            f"Tokens:     {agent.total_tokens}",
            f"Goal:       {agent.goal.active.condition if agent.goal.active else '(none)'}",
            f"Teammates:  {', '.join(sorted(agent.teams.active_teammates)) or '(none)'}",
            f"MCP:        {', '.join(agent.mcp.connected_names()) or '(none)'}",
            f"Workflows:  {', '.join(sorted(agent.workflows.workflows)) or '(none)'}",
        ]
        return TurnResult("\n".join(lines), "status")
    if stripped == "/workflows":
        lines = [
            f"  - {name}: {meta['description']} (phases: {', '.join(meta.get('phases', [])) or '-'})"
            for name, (meta, _) in sorted(agent.workflows.workflows.items())
        ]
        return TurnResult("Registered workflows:\n" + ("\n".join(lines) or "  (none)"), "status")
    try:
        if command == "/provider":
            if not argument:
                return TurnResult(f"Provider: {session.provider.describe()} | Model: {session.model}", "status")
            name, _, model = argument.partition(" ")
            session.switch(name, model.strip(), agent.config)
            return TurnResult(f"Switched provider -> {session.provider.describe()} (model={session.model})", "switched")
        if command == "/goal":
            if not argument:
                return TurnResult(agent.goal.status(agent.total_tokens), "status")
            if argument.lower() in CLEAR_ALIASES:
                return TurnResult(agent.goal.clear(), "cleared")
            agent.goal.set_goal(argument, agent.total_tokens)
            return argument
    except (GoalError, ValueError) as exc:
        return TurnResult(f"Error: {exc}", "error", str(exc))
    return text

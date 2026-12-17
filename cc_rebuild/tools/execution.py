"""主会话、子 Agent 和队友共用的单次工具执行流程。"""

from ..background import BackgroundTaskManager
from ..hooks import HookManager
from ..llm.types import ToolResultBlock, ToolUseBlock
from .pool import Handler


def execute_tool(
    block: ToolUseBlock,
    handlers: dict[str, Handler],
    hooks: HookManager,
    background: BackgroundTaskManager | None = None,
) -> ToolResultBlock:
    """权限检查先于执行。后台命令由工作线程在实际结束时触发 PostToolUse。"""
    blocked = hooks.trigger("PreToolUse", block)
    if blocked is not None:
        return ToolResultBlock(block.id, str(blocked), is_error=True)
    handler = handlers.get(block.name)
    if handler is None:
        return ToolResultBlock(block.id, f"Unknown tool: {block.name}", is_error=True)

    # run_in_background 是调度选项，不能继续传给前台命令处理函数。
    args = block.input.copy()
    try:
        if block.name == "bash" and args.pop("run_in_background", False) is True:
            if background is None:
                return ToolResultBlock(block.id, "Background execution is unavailable here.", is_error=True)
            task_id = background.start(block)
            return ToolResultBlock(
                block.id, f"[Background task {task_id} started] Result will arrive as a task_notification."
            )
        output = str(handler(**args))
    except Exception as exc:
        output = f"Error: {type(exc).__name__}: {exc}"
    hooks.trigger("PostToolUse", block, output)
    return ToolResultBlock(block.id, output, is_error=output.startswith("Error:"))

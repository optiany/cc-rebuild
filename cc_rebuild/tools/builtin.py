"""主会话工具的注册表。把各模块的操作绑定到模型可见的参数契约。"""

from ..cron import CronScheduler
from ..mcp import MCPManager
from ..skills import SkillRegistry
from ..subagent import SubagentRunner
from ..tasks import TaskStore
from ..teams import TeamManager
from ..workflow import WorkflowRuntime
from ..worktree import WorktreeManager
from . import definitions as spec
from .base import ProcessManager, TodoStore, file_tools, register_task_tools
from .pool import ToolPool


def build_tool_pool(
    *,
    processes: ProcessManager,
    tasks: TaskStore,
    skills: SkillRegistry,
    subagent: SubagentRunner,
    workflows: WorkflowRuntime,
    cron: CronScheduler,
    teams: TeamManager,
    worktrees: WorktreeManager,
    mcp: MCPManager,
) -> ToolPool:
    """只有参数或返回值需要转换的工具才单独包装。异常由执行入口统一处理。"""
    def create_task(**args) -> str:
        task = tasks.create(**args)
        return f"Created {task.id}: {task.subject}"

    def update_task(task_id: str, addBlockedBy: list[str]) -> str:
        task = tasks.update_dependencies(task_id, addBlockedBy)
        return f"Updated {task.id} blockedBy: {', '.join(task.blockedBy) or '(none)'}"

    def schedule(**args) -> str:
        job = cron.schedule(**args)
        if isinstance(job, str):
            return f"Error: {job}"
        return f"Scheduled {job.id}: '{job.cron}' -> {job.prompt}"

    pool = file_tools(processes, lambda: tasks.assignment_cwd("agent"), background=True)
    pool.register(spec.TODO, TodoStore().update)
    pool.register(spec.SUBAGENT, subagent.run)
    pool.register(spec.SKILL, skills.load)
    # 压缩必须等同一批工具的结果都写入消息后再执行。
    pool.register(spec.COMPACT, lambda **_: "[Compaction requested. This completed turn will be summarized.]")
    pool.register(spec.WORKFLOW, workflows.run_workflow_sync)
    pool.register(spec.CREATE_TASK, create_task)
    pool.register(spec.UPDATE_TASK, update_task)
    register_task_tools(pool, tasks, "agent")
    pool.register(spec.SCHEDULE, schedule)
    pool.register(spec.LIST_CRONS, cron.list_formatted)
    pool.register(spec.CANCEL_CRON, cron.cancel)
    pool.register(spec.SPAWN, teams.spawn_teammate)
    pool.register(spec.LIST_TEAM, teams.list_teammates)
    pool.register(spec.SEND, teams.send_message)
    pool.register(spec.SHUTDOWN, teams.request_shutdown)
    pool.register(spec.REQUEST_PLAN, teams.request_plan)
    pool.register(spec.REVIEW_PLAN, teams.review_plan)
    pool.register(spec.WORKTREE, worktrees.create)
    pool.register(spec.CONNECT, mcp.connect)
    return pool

"""模型可见的工具契约。必填字段和可选字段分开写，统一生成 JSON Schema。"""

import re
from typing import Any

from ..llm.types import ToolDefinition
from ..tasks import TASK_ID_PATTERN

VALID_AGENT_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
VALID_WORKTREE_NAME = re.compile(r"^(?!.*\.\.)[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
TODO_STATUSES = ["pending", "in_progress", "completed"]

STRING = {"type": "string"}
BOOL = {"type": "boolean"}
INT = {"type": "integer"}
TASK_ID = {"type": "string", "pattern": TASK_ID_PATTERN.pattern}


def tool(
    name: str,
    description: str,
    required: dict[str, Any],
    optional: dict[str, Any] | None = None,
    *,
    strict: bool = False,
) -> ToolDefinition:
    """从字段名推导 required，避免重复维护同一个参数列表。"""
    schema = {
        "type": "object",
        "properties": {**required, **(optional or {})},
        "required": list(required),
    }
    if strict:
        schema["additionalProperties"] = False
    return ToolDefinition(name, description, schema)


# 基础工作区工具。只有主会话可以启动后台命令。
def bash(background: bool) -> ToolDefinition:
    """按调用者的执行权限公开后台参数。"""
    return tool("bash", "Run a shell command.", {"command": STRING},
                {"run_in_background": BOOL} if background else {})


READ = tool("read_file", "Read file contents.", {"path": STRING}, {"limit": INT, "offset": INT})
WRITE = tool("write_file", "Write content to a file.", {"path": STRING, "content": STRING})
EDIT = tool("edit_file", "Replace exact text in a file once.",
            {"path": STRING, "old_text": STRING, "new_text": STRING})
GLOB = tool("glob", "Find files matching a glob pattern; ** matches recursively.", {"pattern": STRING})

# 会话工具
TODO = tool("todo_write", "Create and manage a task list for the current session.", {
    "todos": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"content": STRING, "status": {"type": "string", "enum": TODO_STATUSES}},
            "required": ["content", "status"],
        },
    },
})
SUBAGENT = tool("task", "Launch a focused subagent. Returns only its final summary.", {"description": STRING})
SKILL = tool("load_skill", "Load the full content of a skill by name.", {"name": STRING})
COMPACT = tool("compact", "Summarize earlier conversation and continue with compacted context.",
               {}, {"focus": STRING})
WORKFLOW = tool(
    "Workflow",
    "Run a saved host workflow by name (e.g. 'review-changes'). "
    "Pass input in args and optionally resume_from_run_id to reuse cached steps.",
    {"name": STRING}, {"args": {"type": "object"}, "resume_from_run_id": STRING}, strict=True,
)

# 任务与调度
CREATE_TASK = tool("create_task", "Create a task and return its runtime-generated ID.",
                   {"subject": STRING}, {"description": STRING}, strict=True)
UPDATE_TASK = tool("update_task", "Add dependencies using IDs returned by create_task.", {
    "task_id": TASK_ID,
    "addBlockedBy": {"type": "array", "items": TASK_ID, "minItems": 1},
}, strict=True)
LIST_TASKS = tool("list_tasks", "List all tasks.", {})
GET_TASK = tool("get_task", "Get full task details.", {"task_id": STRING})
CLAIM_TASK = tool("claim_task", "Claim a pending task.", {"task_id": STRING})
COMPLETE_TASK = tool("complete_task", "Complete an in-progress task.", {"task_id": STRING})
SCHEDULE = tool(
    "schedule_cron",
    "Schedule a cron job. cron is 5-field: min hour dom month dow. "
    "For one-shot reminders, compute the target minute and set recurring=false.",
    {"cron": STRING, "prompt": STRING}, {"recurring": BOOL, "durable": BOOL},
)
LIST_CRONS = tool("list_crons", "List registered cron jobs.", {})
CANCEL_CRON = tool("cancel_cron", "Cancel a cron job by ID.", {"job_id": STRING})

# 团队协作、工作树与 MCP
SPAWN = tool("spawn_teammate", "Spawn a persistent teammate.", {
    "name": {"type": "string", "pattern": VALID_AGENT_NAME.pattern},
    "role": STRING,
    "prompt": STRING,
}, {"task_id": TASK_ID, "require_plan": BOOL})
LIST_TEAM = tool("list_teammates", "List active teammates.", {})
SEND = tool("send_message", "Send message to a teammate.", {"to": STRING, "content": STRING})
SHUTDOWN = tool("request_shutdown", "Request a teammate to shut down.", {"teammate": STRING})
REQUEST_PLAN = tool("request_plan", "Ask a teammate to submit a plan.", {"teammate": STRING, "task": STRING})
SUBMIT_PLAN = tool("submit_plan", "Submit a plan for Lead approval.", {"plan": STRING})
REVIEW_PLAN = tool("review_plan", "Approve or reject a submitted plan.",
                   {"request_id": STRING, "approve": BOOL}, {"feedback": STRING})
WORKTREE = tool("create_worktree", "Create a task-bound git worktree for a pending task.", {
    "name": {"type": "string", "pattern": VALID_WORKTREE_NAME.pattern, "maxLength": 64},
    "task_id": STRING,
}, strict=True)
CONNECT = tool("connect_mcp", "Connect to an MCP server (docs, deploy) and discover tools.", {"name": STRING})

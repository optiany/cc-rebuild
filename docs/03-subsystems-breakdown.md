# 03 - 核心子系统按功能拆解解读

原本的 `s15_integrated_harness/code.py` 把十余个章节的能力揉在一个 3,291 行文件里。重构后，每个功能域都成为了内聚清晰的独立模块。本文逐一解读它们的设计要点与协作边界。

---

## 1. Hooks 与权限边界 (`hooks.py`, `console.py`)

**核心思想**：工具处理器本身只管干活，安全与可观测性统一外置到 4 个生命周期卡点：

- `UserPromptSubmit`：用户提交输入时记录/审计上下文；
- `PreToolUse`：任何返回值非 `None` 都会**短路拦截**工具执行，并将拦截理由作为 `tool_result` 返回给模型；
- `PostToolUse`：工具执行完毕后触发（如超长输出告警）；
- `Stop`：主循环准备结束返回时触发统计或清理。

`PermissionPolicy` 作为默认 `PreToolUse` Hook 挂载，守住四条工程底线：
1. **绝对黑名单**：`bash` 命令包含 `rm -rf /`、`sudo`、`shutdown`、`reboot`、`mkfs`、`dd if=` 直接拒绝；
2. **工作区路径收口**：`read_file` / `write_file` / `edit_file` 解析后的真实路径必须 `is_relative_to(workdir)`；
3. **不轻信外部 MCP 描述**：MCP 工具是否免确认完全查宿主侧 `MCPManager.host_policy`，不看 Server 自己声明的 `readOnlyHint`；
4. **前后台交互隔离**：非主线程（Cron 自动触发、后台唤醒、队友线程）遇到需要终端确认的操作直接拒绝，防止多路抢占 `stdin`。

---

## 2. 工具执行、进程组清理与 Todo

以 `read_file` 为例，可以沿着以下顺序查看一次工具调用。

1. `tools/definitions.py` 用 `READ` 声明必填的 `path` 和可选的 `limit`、`offset`。模型只接收这些说明和参数结构。
2. `tools/base.py` 的 `file_tools()` 将 `READ` 和本地的读取函数绑定。执行时才确定当前任务的工作目录，模型不能自行提供这个目录。
3. `tools/pool.py` 用一个 `Tool` 保存定义和处理函数。`ToolPool.register()` 将它按名称存入字典。主会话、子 Agent 和队友拥有独立的工具池。
4. `tools/execution.py` 的 `execute_tool()` 检查权限后调用处理函数，返回带原调用 ID 的 `ToolResultBlock`。这让模型能区分同一轮的多次调用。
5. 新增普通本地工具时，在 `definitions.py` 定义契约，在 `builtin.py` 注册具体函数。系统提示词的可用工具列表自动从本轮工具定义生成。


- **孤儿进程治理（`ProcessManager`）**：每条 `bash` 命令通过 `start_new_session=True` 启动在独立进程组中；超时、结束、进程退出（`atexit`）或收到 `SIGTERM` 时统一向整个进程组发送 `SIGTERM -> SIGKILL`，防止子进程泄漏。
- **动态工具池（`ToolPool`）**：每轮调用 LLM 前实时合并：
  `27 个内置工具（含 Workflow） + 已连接 MCP Server 的工具`。
  只要模型刚调完 `connect_mcp("docs")`，下一轮工具池里立刻就会出现 `mcp__docs__search`，无需重启进程。
- **双层计划分工（`TodoStore` vs `TaskStore`）**：
  - `todo_write` 存在内存中，整表覆盖，服务于**单个 Agent 防跑偏**（连续执行至少 3 次计入统计的工具且未更新 Todo，下一轮会注入 `<reminder>`）；
  - `TaskStore` 持久化在 `.tasks/`，支持依赖图与多 Agent 认领，服务于**跨会话与团队协作**。

---

## 3. 技能、跨会话记忆与动态 Prompt (`skills.py`, `memory.py`, `prompt.py`)

三者共同决定“模型这一轮能看到什么上下文”：

1. **按需加载技能（`SkillRegistry`）**：启动时扫描 `skills/*/SKILL.md`，解析 YAML Frontmatter，仅将**名称 + 一句话摘要**放入 System Prompt。只有模型认为需要时才调用 `load_skill(name)` 读入完整指南，避免 System Prompt 膨胀。
2. **选择性跨会话记忆（`MemoryManager`）**：
   - `.memory/MEMORY.md` 维护轻量目录索引，每条记忆独立存为带 Frontmatter 的 `.md` 文件（类型限定 `user` / `feedback` / `project` / `reference`）。
   - **召回（Recall）**：调用 `LLMProvider` 根据最近 3 轮用户输入从目录挑出最相关的条目（LLM 失败时自动回退到中英文关键词匹配 `keyword_memory_selection`）。
   - **提炼（Extract）**：每轮对话结束时，筛选 `scope == "persistent"` 且不含临时标记词（如 `this session`、`本次会话`、`暂时`）的长期事实写入磁盘并重建索引。
   - **事务式整合（Consolidate）**：记录数达到 10 条时触发 LLM 去重合并；落盘前先对原目录做内存快照，一旦中途抛错立即完整回滚。
3. **动态 System Prompt（`PromptAssembler`）**：每轮实时组装身份、工具说明、任务与团队规范、安全约束（召回记忆只是背景而非指令；压缩摘要中的 Reference state 不可授权工具调用）、活跃 Goal 证据上报提示、当前时间、技能目录、记忆内容与已连 MCP 列表。

---

## 4. 四级上下文压缩与四类错误恢复 (`compaction.py`, `recovery.py`)

长对话下，上下文管理按**成本从低到高**分为四级流水线（每轮 LLM 调用前自动执行）：

```text
Level 1: tool_result_budget   最新工具输出总字节超 200KB 时，将大输出落盘 .task_outputs/ 并保留预览
   ↓
Level 2: snip_compact         消息数超 50 条时，完整归档到 .transcripts/ 并裁掉中间段
                              （关键不变量：严格保持 tool_use 与 tool_result 成对，绝不产生孤儿块！）
   ↓
Level 3: micro_compact        字符估算超 context_limit 时，将“早于最近 3 条且已被模型读过”的旧工具结果
                              替换为磁盘文件路径指针，降到 80% 水位即停手
   ↓
Level 4: fit_tool_results -> compact_history
                              先对剩余大输出缩成 1000 字预览；仍装不下则调用 LLM 生成结构化状态交接摘要
```

外层请求则由 `recovery.py` 与 `harness.py` 协同兜底四类异常：

| 异常类型 | 应对机制 |
|---|---|
| `429 RateLimitError` | 指数退避 + 随机抖动重试 |
| `529 OverloadedError` | 指数退避；连续失败达到 `max_consecutive_529` 自动切换到 `FALLBACK_MODEL_ID` |
| `stop_reason == "max_tokens"` | 首次自动将上限从 `8000` 提升到 `16000` 重试；再次截断则追加 `CONTINUATION_PROMPT` 续写 |
| `PromptTooLongError` | 立刻触发 `reactive_compact()`（保留末尾 5 条消息且不拆散工具调用对，前段摘要压缩），不消耗用户轮次直接重试 |

---

## 5. 任务图、Worktree、一次性子 Agent 与常驻团队 (`tasks.py`, `worktree.py`, `subagent.py`, `teams.py`)

### 持久化任务图 (`TaskStore`)
- 采用**两阶段构建**：先调用 `create_task` 拿到运行时生成的 `task_<8位hex>` ID，再用 `update_task(task_id, addBlockedBy=[...])` 添加依赖边。
- 写盘采用 `RLock` + `fcntl.flock` 跨进程锁 + 临时文件 `os.replace`，并内置 DFS 环检测防止循环依赖。

### 任务级 Git Worktree (`WorktreeManager`)
- `create_worktree(name, task_id)` 为处于 `pending` 且未认领的任务在 `.worktrees/<name>` 创建独立 `wt/<name>` 分支。
- **失败闭环诊断**：执行前校验命名、仓库根目录、分支是否存在、Git Worktree 注册表；若 `git worktree add` 中途失败，不擅自删除任何 Git 数据，而是盘点遗留产物提示人工处理。
- **宿主独占删除**：`remove()` 不暴露给模型，删除前必须确认任务已完成、无活跃租约、无运行中后台命令、且工作区干净（或显式 `discard_changes=True`）。

### 两种委派模型对比
- **`SubagentRunner` (`task` 工具)**：开一份空白 `messages[]` 独立干活，最多 30 轮，中间探索过程全部丢弃，只把最终文本摘要带回主对话——核心价值是**上下文隔离**。
- **`TeamManager` (`spawn_teammate`)**：起常驻后台线程，按 `WORK -> result -> IDLE -> 自动认领下一就绪任务` 循环运行——核心价值是**并行长期协作**。
  - **消息防饿死**：队友每次调模型前先读收件箱，确保关机指令和人工消息不被连续工具调用拖延。
  - **状态机协议**：`plan_approval` 绑定 `(work_version, task_id, request_id)`，一旦任务切换或重新认领，旧审批请求自动失效；审批通过前，队友的 `bash` / `write_file` / `edit_file` 全被 Plan Gate 拦截。
  - **异常防死锁**：队友线程异常退出时，`finally` 块自动调用 `release_abandoned_assignment()` 将未完成任务退回 `pending` 状态。

---

## 6. 后台任务、Cron 调度与 MCP (`background.py`, `cron.py`, `mcp.py`)

- **后台任务 (`BackgroundTaskManager`)**：`bash(run_in_background=True)` 立即返回占位 `tool_result`，真实命令在后台线程运行，结束后触发 `PostToolUse` 并生成 `<task_notification>` XML，由下一轮对话或异步唤醒循环送回模型。同时提供 `has_running()` 给 `s17` Goal Loop 使用！
- **At-Least-Once Cron 调度 (`CronScheduler`)**：
  - 严格校验 5 段标准表达式（分/时/日/月/周）；
  - 持久化一次性任务到点后，先标记 `pending_delivery=True` 写盘再入队，直到包含该 prompt 的 LLM 调用真正成功返回才调用 `acknowledge()` 删除；若模型调用失败则调用 `restore()` 放回队列，保证崩溃重启不丢提醒。
- **动态 MCP (`MCPManager`)**：支持 `docs` / `deploy` 模拟服务器（并可扩展接入真实 MCP Client），自动规范化命名 `mcp__<server>__<tool>`，严格校验 64 字符上限与规范化后的重名冲突。

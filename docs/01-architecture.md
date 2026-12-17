# 01 - 整体架构与主循环深度解读

本文解读 `cc-rebuild` 如何将 `learn-claude-code` 中横跨 `s01`~`s17` 的全部机制收拢进一个清晰、可测试、无全局状态污染的工程架构。

---

## 1. 为什么不能照搬 `s15` 的代码组织？

原仓库的 `s15_integrated_harness/code.py` 是为了单文件教学可读性而写的，存在四个在工程落地时必须解决的痛点：

1. **模块级全局状态耦合**：`client`、`MODEL`、`WORKDIR`、`HOOKS`、`active_teammates`、`plan_gates`、`scheduled_jobs`、`mcp_clients` 全部散落在模块顶层。甚至 `s15` 用 `importlib` 动态加载 `s09_memory/code.py` 并直接覆盖其全局变量；`s16` 又反向用 `importlib` 加载 `s15` 做猴子补丁（monkey-patch）。
2. **强绑定 Anthropic SDK**：主循环、Subagent、Teammate、Memory、Compaction、Workflow、Goal Evaluator 七处各自直接调用 `client.messages.create(...)`，并直接访问 Anthropic SDK 专有对象属性（`response.content`、`block.type == "tool_use"`、`response.stop_reason`）。
3. **功能未真正三合一**：`s16` 挂接在 `s15` 上，`s17` 则是基于 `s04` 独立重写的极简版本，导致 `s15` 的后台任务/团队/压缩/MCP 与 `s16` 的 Workflow、`s17` 的 Goal Loop 并没有真正运行在同一个循环里。
4. **多实例与测试困难**：由于依赖进程级全局变量，无法在同一个进程内并行实例化多个独立工作区的 Harness。

### 从启动配置到一次模型请求

在仓库根目录的 Bash 中启动离线交互会话。

```bash
python3 -m cc_rebuild -p mock --max-turns 5
```

`argparse` 使用 `argument_default=argparse.SUPPRESS`。CLI 取走工作目录和位置参数后，剩余的 `options` 只有 `{"provider": "mock", "max_turns": 5}`。如果没有写 `--max-turns`，字典里就没有这个键，环境变量才有机会提供值。

`RuntimeConfig.from_env(workdir, options)` 按以下顺序合并配置。

1. `load_environment()` 先读仓库 `.env`，然后用工作目录 `.env` 和系统环境变量依次覆盖同名键。两个目录相同时只读一次。这个字典属于本次启动，文件里的变量不会自动导出给 Shell 子进程。
2. `ENV_FIELDS` 对应环境变量名、Python 字段名和类型转换函数。先保留显式 CLI 选项，再从环境补齐缺失字段。CLI 切换供应商时，跳过原供应商的 `MODEL_ID` 和 `FALLBACK_MODEL_ID`。别名 `ds` 和 `deepseek` 视为同一供应商。
3. `RuntimeConfig` 为剩余字段提供默认值，`__post_init__()` 规范化模型名与轮数。命令行和环境中的 0 都代表无限制，负数会报错。
4. `AgentHarness(config)` 创建共享的 `ModelSession`。工厂只读取本次选定服务需要的专用参数。

### 数据由谁持有，何时改变

| 数据结构 | 作用范围 | 示例 |
|---|---|---|
| `RuntimeConfig` | 一次启动 | 工作目录、启动模型、轮数与重试限制 |
| `ModelSession` | 一次会话 | 当前 Provider 实例、模型名称、备用模型 |
| `RecoveryState` | 一次用户提交或后台唤醒 | 当前尝试的模型、截断恢复次数 |
| `PromptContext` | 一轮模型调用 | 工具定义、目标、记忆和 MCP 连接 |
| `LLMRequest` | 一次尝试 | 模型、消息、系统提示词、工具、输出上限 |
| `TurnResult` | 一次提交的返回值 | 最终文本、状态、原因 |

在终端中输入 `/provider mock lesson`，接着输入 `hello`。第一条由 `commands.handle_input()` 处理，改变 `session.model` 并直接返回。第二条经过模型，回复中会出现 `[mock:lesson]`。启动配置中的 `config.model` 仍是启动时的值。

记忆、压缩、子 Agent、队友及工作流持有同一个会话对象。独立评估服务持有自己的会话。只指定评估模型名时，评估器共享服务并在构造请求时使用指定的模型名。请求过载时，临时降级只改变本次查询的 `RecoveryState`。

---

## 2. 完整生命周期与主循环流转

单次提问和交互输入都经过 `harness.submit(text)`。普通文本和新目标进入 `run_loop()`，后台事件也能唤醒同一个循环。`_run_turns()` 负责跨轮次决策，每轮按需执行以下工作。

- 工具池合并本地工具与动态 MCP 工具。`_call_llm()` 用这份列表构造 `PromptContext` 和 `LLMRequest`，模型看到的工具名称与实际可调用的工具保持一致。
- `call_with_retry()` 复用本轮系统提示词，每次重试重新构造请求，使用当前尝试的模型。
- 有工具调用时，`_execute_tools()` 收集整批结果并写回消息历史。模型停止调用工具后，目标评估器决定继续还是结束。
- 独立的工作流演示和使用 `mock` 的会话由 `MockAgentRunner` 生成离线结果。其他会话中的工作流使用本次运行开始时的主模型。

```mermaid
flowchart TD
    A["用户输入 / Slash 命令"] --> B{"是否控制命令?<br/>/help /status /provider /workflows /goal clear"}
    B -- 是 --> C["直接返回结果"]
    B -- 否 --> D["UserPromptSubmit Hooks<br/>写入 user Message"]
    D --> E["进入 while True 主循环"]

    E --> F["1. 消费 Cron 队列 + 注入后台任务通知"]
    F --> G["2. Todo 漂移检查 (>=3 轮注入 reminder)"]
    G --> H["3. 四级上下文压缩 compactor.prepare()"]
    H --> I["4. 记忆召回 + 动态 Prompt + 动态 ToolPool 组装"]
    I --> J["5. call_with_retry -> provider.complete()"]

    J -- "PromptTooLongError (首次)" --> K["reactive_compact() 应急压缩"] --> E
    J -- "其他错误" --> L["cron.restore() 回滚未确认定时任务<br/>释放租约并返回错误"]
    J -- "成功" --> M["cron.acknowledge() 确认投递<br/>累计 total_tokens"]

    M --> N{"stop_reason == max_tokens?"}
    N -- "首次截断" --> O["max_tokens 8000 -> 16000 重试"] --> E
    N -- "已升级且未达上限" --> P["追加 CONTINUATION_PROMPT 续写"] --> E

    N -- 正常 --> Q["追加 assistant Message"]
    Q --> R{"包含 ToolUseBlock?"}

    R -- 是 --> S["遍历 ToolUseBlock<br/>PreToolUse 权限 / 后台 bash / 工具执行 / PostToolUse"]
    S --> T["打包 tool_result + 新到达的后台通知为 user Message"]
    T --> U{"收到 compact 请求?"}
    U -- 是 --> V["compact_history() 生成摘要"] --> E
    U -- 否 --> E

    R -- 否 --> W["s17 Goal Loop Stop Gate<br/>goal.evaluate_after_turn(messages, background_running)"]
    W -- "block (缺证据)" --> X["将驳回理由写入 user Message"] --> E
    W -- "allow / achieved / failed / defer / limit / error" --> Y["Stop Hooks -> Memory 提炼/整合 -> 释放任务租约 -> 返回"]
```

---

## 3. 代码目录全景

```text
cc-rebuild/
├── cc_rebuild/
│   ├── __init__.py
│   ├── __main__.py           # `python3 -m cc_rebuild` 入口
│   ├── cli.py                # CLI 参数解析、REPL、workflow demo/resume、providers 列表
│   ├── commands.py           # 会话命令与 TurnResult
│   ├── config.py             # RuntimeConfig + 零依赖 .env 加载器
│   ├── console.py            # ConsoleBroker（串行化 REPL 输入、权限询问与后台打印）
│   ├── harness.py            # AgentHarness：统一编排中心 + 异步事件唤醒循环
│   ├── prompt.py             # PromptAssembler：每轮动态拼装 System Prompt
│   ├── hooks.py              # HookManager + PermissionPolicy + 默认 Hook 集
│   ├── compaction.py         # ContextCompactor：4级压缩 + 应急压缩 + 落盘归档
│   ├── recovery.py           # RecoveryState + 429/529 指数退避与降级模型切换
│   ├── skills.py             # SkillRegistry：SKILL.md 扫描与按需加载
│   ├── memory.py             # MemoryManager：跨会话目录索引、召回、提炼、事务式整合
│   ├── tasks.py              # TaskStore：.tasks/ DAG、跨进程锁、环检测与租约管理
│   ├── worktree.py           # WorktreeManager：任务级 Git Worktree 隔离（宿主独占删除）
│   ├── background.py         # BackgroundTaskManager：异步 bash 与 XML 通知队列
│   ├── cron.py               # CronScheduler：5段 Cron + At-Least-Once 持久化调度
│   ├── subagent.py           # SubagentRunner：隔离上下文的一次性 `task` 子 Agent
│   ├── teams.py              # MessageBus + ProtocolState + TeamManager 常驻队友线程
│   ├── mcp.py                # MCPClient + MCPManager 动态工具发现与宿主授权策略
│   ├── workflow.py           # s16 WorkflowRuntime：脚本编排原语 + SHA-256 日志续跑
│   ├── goal.py               # s17 GoalController + PromptGoalEvaluator 独立验收闸门
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── definitions.py    # 模型可见的工具名称、说明与输入参数
│   │   ├── builtin.py        # 主会话内置工具注册
│   │   ├── execution.py      # 权限检查、调用与工具结果
│   │   ├── base.py           # ProcessManager、safe_path、基础 5 工具、TodoStore
│   │   └── pool.py           # ToolPool：合并 27 个内置工具 + 动态 MCP 工具
│   └── llm/
│       ├── __init__.py
│       ├── types.py          # Canonical IR（Message / ContentBlock / ToolDefinition / Error）
│       ├── base.py           # LLMProvider 抽象接口 + stdlib HTTP 传输 + 错误分类
│       ├── anthropic.py      # Anthropic Messages API 适配器 (anthropic)
│       ├── openai.py         # OpenAI Chat Completions 适配器 (openai)
│       ├── deepseek.py       # DeepSeek 适配器 (Flash & Pro / 双协议)
│       ├── headless_base.py  # 无头 CLI 公共 Prompt 渲染、JSON 工具信封与子进程执行
│       ├── agy.py            # Antigravity CLI 无头模式适配器 (`agy -p`)
│       ├── codex.py          # Codex CLI 无头模式适配器 (`codex exec`)
│       ├── mock.py           # 离线确定性 MockLLMProvider
│       ├── session.py        # 当前模型与会话切换
│       └── factory.py        # Provider 注册表、别名解析与工厂函数
├── skills/                   # 内置可加载技能库（agent-builder, code-review, mcp-builder, pdf）
├── tests/                    # 适配器、子系统、配置和主循环的离线测试
└── docs/                     # 4 篇架构与源码深度解读文档
```

---

## 4. 并发模型与锁分层设计

一个真实运行的 Agent Harness 同时存在**四类活跃线程**：

1. **主线程（REPL）**：读取用户输入，持有 `agent_lock` 运行前台 `submit()`，唯一允许向终端发起交互式权限询问的线程。
2. **异步事件线程（`_async_event_loop`）**：每秒巡检三路事件源——`CronScheduler.peek_queue()`、`TeamManager.consume_lead_inbox()`、`BackgroundTaskManager.has_pending_notifications()`。任意一路有事件时获取 `agent_lock` 唤醒主循环。
3. **后台工作线程**：包括 `CronScheduler` 定时器线程、`BackgroundTaskManager` 异步 shell 线程，以及 `TeamManager` 派生的多个常驻队友线程。
4. **Workflow 并发协程**：`WorkflowRuntime` 内部用 `asyncio` 事件循环并发调度 `parallel()` / `pipeline()`，通过 `asyncio.Semaphore(8)` 限流，并在外层通过 `threading.Lock` + `fcntl.flock` 双重锁保护同一个 `runId`。

### 关键并发不变量

- **前台与后台权限隔离**：`PermissionPolicy.check()` 检查 `threading.current_thread() is threading.main_thread()`。非主线程触发需要人工确认的 `bash` 或敏感 MCP 工具时直接拒绝，绝不和 REPL 争抢 `stdin`。
- **任务存储跨进程互斥**：`TaskStore.store_lock()` 组合了可重入线程锁 `RLock` 和跨进程文件锁 `fcntl.flock(.tasks/.lock)`，配合原子写 `tmp + os.replace()`，保证多队友、多进程并发认领任务不发生双领（double-claim）。
- **租约延迟释放（Turn-Boundary Lease Release）**：Agent 或队友调用 `complete_task` 后，并不会立刻切回主工作目录，而是保留当前任务 `cwd` 直到本轮模型输出结束才调用 `release_completed_assignment()`，避免同一轮后续工具调用突然切错目录。

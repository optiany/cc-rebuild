# 01 - 整体架构与主循环深度解读

本文解读 `cc-rebuild` 如何将 `learn-claude-code` 中横跨 `s01`~`s17` 的全部机制收拢进一个清晰、可测试、无全局状态污染的工程架构。

---

## 1. 为什么不能照搬 `s15` 的代码组织？

原仓库的 `s15_integrated_harness/code.py` 是为了单文件教学可读性而写的，存在四个在工程落地时必须解决的痛点：

1. **模块级全局状态耦合**：`client`、`MODEL`、`WORKDIR`、`HOOKS`、`active_teammates`、`plan_gates`、`scheduled_jobs`、`mcp_clients` 全部散落在模块顶层。甚至 `s15` 用 `importlib` 动态加载 `s09_memory/code.py` 并直接覆盖其全局变量；`s16` 又反向用 `importlib` 加载 `s15` 做猴子补丁（monkey-patch）。
2. **强绑定 Anthropic SDK**：主循环、Subagent、Teammate、Memory、Compaction、Workflow、Goal Evaluator 七处各自直接调用 `client.messages.create(...)`，并直接访问 Anthropic SDK 专有对象属性（`response.content`、`block.type == "tool_use"`、`response.stop_reason`）。
3. **功能未真正三合一**：`s16` 挂接在 `s15` 上，`s17` 则是基于 `s04` 独立重写的极简版本，导致 `s15` 的后台任务/团队/压缩/MCP 与 `s16` 的 Workflow、`s17` 的 Goal Loop 并没有真正运行在同一个循环里。
4. **多实例与测试困难**：由于依赖进程级全局变量，无法在同一个进程内并行实例化多个独立工作区的 Harness。

### `cc-rebuild` 的核心重构原则

- **显式依赖注入（Dependency Injection）**：所有状态全部收归 `AgentHarness` 及其子系统实例；测试时只需传入临时目录 `workdir` 与 `MockLLMProvider`，零副作用、毫秒级跑完。
- **单一事实来源（Canonical IR）**：所有业务子系统只读写 `cc_rebuild/llm/types.py` 定义的 `Message` / `ContentBlock` / `LLMRequest` / `LLMResponse`，彻底隔离厂商协议。
- **统一循环骨架**：`s15` 的工具与异步事件、`s16` 的 `Workflow` 工具、`s17` 的 `GoalController` 全部沿着同一条主循环自然衔接。

---

## 2. 完整生命周期与主循环流转

每一次用户提问（或异步事件唤醒）都会经过 `AgentHarness.run_loop()`，其完整执行路径如下：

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
    J -- "其他错误" --> L["restore_cron_jobs() 回滚未确认定时任务<br/>释放租约并返回错误"]
    J -- "成功" --> M["acknowledge_cron_jobs() 确认投递<br/>累计 total_tokens"]

    M --> N{"stop_reason == max_tokens?"}
    N -- "首次截断" --> O["max_tokens 8000 -> 16000 重试"] --> E
    N -- "已升级且未达上限" --> P["追加 CONTINUATION_PROMPT 续写"] --> E

    N -- 正常 --> Q["追加 assistant Message"]
    Q --> R{"包含 ToolUseBlock?"}

    R -- 是 --> S["遍历 ToolUseBlock:<br/>compact / PreToolUse 权限 / 后台 bash / 工具执行 / PostToolUse"]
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
│       └── factory.py        # Provider 注册表、别名解析与工厂函数
├── skills/                   # 内置可加载技能库（agent-builder, code-review, mcp-builder, pdf）
├── tests/                    # 覆盖所有适配器、子系统与端到端融合的 20 项自动化测试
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

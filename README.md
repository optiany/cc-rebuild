# cc-rebuild —— 模块化、协议解耦的 Coding Agent Harness

`cc-rebuild` 是对 `learn-claude-code`（`s01` ~ `s17`）的工程化重构版本：

1. **按功能拆解 `s15` 单体代码**：把原本 3,291 行的教学脚本与动态加载的 `s09_memory` 拆解为职责单一、依赖注入、无全局状态污染的模块化 Python 包。
2. **原生融合 `s16` Workflow Runtime 与 `s17` Goal Loop**：
   - `Workflow` 工具成为主工具池的一等公民（共 27 个内置工具 + 动态 MCP 工具）；
   - `/goal` 目标闸门直接挂在主循环的返回边界，并与后台任务状态联动（有后台命令在跑时自动 `defer`）。
3. **彻底解耦 LLM 协议层**：引入协议无关的内部中间表示（Canonical IR），**零强制 SDK 依赖**（纯 Python 3.11+ 标准库即可跑通），统一适配 5 种后端 + 离线 Mock：
   - `ant`（Anthropic Messages API）
   - `oai`（OpenAI Chat Completions API 及兼容网关）
   - `deepseek`（DeepSeek Chat & Reasoner，支持 `reasoning_content` 保留与双协议切换）
   - `agy`（Antigravity CLI 无头模式 `agy -p`，支持 `emulated` / `native` 双模式）
   - `codex`（OpenAI Codex CLI 无头模式 `codex exec`，支持 `emulated` / `native` 双模式）
   - `mock`（离线确定性测试与演示）

---

## 架构总览

```text
                       CLI / REPL / Slash Commands (/goal, /provider, /status)
                                                 │
                                                 ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                 AgentHarness (harness.py)                              │
│                                                                                        │
│  [入口与事件源]                                                                        │
│    UserPromptSubmit Hooks  ◀──  用户输入 / Cron 定时触发 / Team 邮箱事件 / 后台完成通知  │
│                                                                                        │
│  [每轮前置管线]                                                                        │
│    4级上下文压缩 (compaction.py) ─▶ 记忆召回 (memory.py) ─▶ 动态 Prompt (prompt.py)    │
│                                                          ─▶ 动态工具池 (tools/pool.py) │
│                                                                                        │
│  [解耦 LLM 协议层 (cc_rebuild/llm/)]                                                   │
│    LLMRequest(Canonical IR) ──▶ [ant | oai | deepseek | agy-headless | codex-headless] │
│                             ◀── LLMResponse(TextBlock / ToolUseBlock / Usage)          │
│    外层容错恢复 (recovery.py): 429 退避 / 529 降级切换 / max_tokens 续写 / 应急压缩     │
│                                                                                        │
│  [分支判断]                                                                            │
│    ├─ 有 tool_use ─▶ PreToolUse Hooks & 权限闸门 ─▶ 27 内置工具 + Workflow + MCP       │
│    │                 ─▶ PostToolUse Hooks ─▶ tool_result + 后台通知写回 messages       │
│    └─ 无 tool_use ─▶ s17 Goal Loop Stop Gate (独立无工具判断器)                        │
│                      ├─ block ─▶ 驳回理由写回 messages，继续同一循环                   │
│                      └─ allow/achieved/failed/defer ─▶ Stop Hooks ─▶ 记忆提炼 ─▶ 返回  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 模块拆解对照表（`s01` ~ `s17` → `cc_rebuild/`）

| 原教学章节 | 职责 | 重构后模块 |
|---|---|---|
| `s01` Agent Loop | 主循环调度与会话入口 | `cc_rebuild/harness.py`, `cc_rebuild/cli.py` |
| `s02` Tool Use | 基础文件/Shell 工具、进程组隔离清理 | `cc_rebuild/tools/base.py` |
| `s03` + `s04` Permission & Hooks | 4 类生命周期 Hook、权限策略与前后台隔离 | `cc_rebuild/hooks.py`, `cc_rebuild/console.py` |
| `s05` Todo Write | 会话内轻量清单与防漂移提醒 | `cc_rebuild/tools/base.py` (`TodoStore`) |
| `s06` Subagent | 上下文隔离的一次性子 Agent（`task` 工具） | `cc_rebuild/subagent.py` |
| `s07` Skill Loading | `skills/*/SKILL.md` 目录扫描与按需加载 | `cc_rebuild/skills.py`, `cc_rebuild/prompt.py` |
| `s08` Context Compact | 4 级上下文压缩 + 应急压缩 + 429/529/`max_tokens` 恢复 | `cc_rebuild/compaction.py`, `cc_rebuild/recovery.py` |
| `s09` Memory | `.memory/MEMORY.md` 索引、召回、提炼、事务式整合 | `cc_rebuild/memory.py` |
| `s10` Task System | `.tasks/` 持久化 DAG、跨进程文件锁、环检测与租约 | `cc_rebuild/tasks.py` |
| `s11` Background Tasks | 异步后台 `bash` 与 `<task_notification>` 通知注入 | `cc_rebuild/background.py` |
| `s12` Cron Scheduler | 5 段 Cron 校验、持久化与至少一次（at-least-once）投递 | `cc_rebuild/cron.py` |
| `s13` Agent Teams & Worktrees | 邮箱总线、常驻队友线程、计划审批/关机协议、任务 Worktree | `cc_rebuild/teams.py`, `cc_rebuild/worktree.py` |
| `s14` MCP Plugin | 动态 MCP 发现、命名空间防冲突、宿主侧授权白名单 | `cc_rebuild/mcp.py`, `cc_rebuild/tools/pool.py` |
| `s15` Integrated Harness | 全部机制汇入统一运行时与异步事件唤醒循环 | `cc_rebuild/harness.py`, `cc_rebuild/config.py` |
| `s16` Workflow Runtime | 确定性脚本编排（`agent`/`parallel`/`pipeline`）+ 日志断点续跑 | `cc_rebuild/workflow.py` |
| `s17` Goal Loop | 会话级 `/goal` Stop Gate 与独立无工具判断器 | `cc_rebuild/goal.py` |
| **新增：协议解耦层** | Canonical IR + 5 种 API/无头 CLI 适配器 + 运行时热切换 | `cc_rebuild/llm/` |

---

## 快速开始

### 1. 环境准备

需要 Python 3.11+（默认仅用标准库即可运行；可选安装 `pyyaml` / `python-dotenv`）：

```bash
cd cc-rebuild
cp .env.example .env
# 可选：pip install -r requirements.txt
```

查看所有支持的 Provider 及本机 CLI 状态：

```bash
python3 -m cc_rebuild providers
```

### 2. 使用不同 Provider 启动

```bash
# Anthropic (ant)
ANTHROPIC_API_KEY=sk-ant-xxx python3 -m cc_rebuild --provider ant --model claude-sonnet-4-6

# OpenAI (oai) 或任意 OpenAI 兼容网关
OPENAI_API_KEY=sk-xxx python3 -m cc_rebuild --provider oai --model gpt-4.1

# DeepSeek (deepseek，支持 deepseek-chat / deepseek-reasoner)
DEEPSEEK_API_KEY=sk-xxx python3 -m cc_rebuild --provider deepseek --model deepseek-reasoner

# Antigravity CLI 无头模式 (agy)
python3 -m cc_rebuild --provider agy --headless-mode emulated   # Harness 掌管工具循环（默认）
python3 -m cc_rebuild --provider agy --headless-mode native     # 直接委托 agy 执行

# OpenAI Codex CLI 无头模式 (codex)
python3 -m cc_rebuild --provider codex --headless-mode emulated # Harness 掌管工具循环（默认）
python3 -m cc_rebuild --provider codex --headless-mode native   # 直接委托 codex 执行

# 离线确定性 Mock（无需 Key）
python3 -m cc_rebuild --provider mock --no-confirm "检查当前项目结构"
```

### 3. 体验 s16 Workflow 与 s17 Goal Loop

```bash
# 运行 s16 确定性多 Agent 代码审查流（观察 parallel/pipeline/journal 落盘）
python3 -m cc_rebuild workflow demo

# 断点续跑上一次 Workflow（所有未变步骤命中 journal 缓存，显示 agents=0 tokens=0）
python3 -m cc_rebuild workflow resume

# 启动 s17 Goal Loop（单次命令行直达）
python3 -m cc_rebuild --provider ant "/goal 运行 python3 -m unittest 直到退出码为 0"
```

### 4. 交互模式内置斜杠命令

| 命令 | 说明 |
|---|---|
| `/goal <完成条件>` | 设定会话级目标并立刻开工；每轮结束前由独立判断器验收 |
| `/goal` | 查看当前目标进度、验收次数、耗时、Token 消耗与上次判断理由 |
| `/goal clear` | 清除当前目标（别名：`stop` / `off` / `reset` / `none` / `cancel`） |
| `/provider` | 查看当前激活的 LLM Provider 与模型 |
| `/provider <名称> [模型]` | 会话中热切换底层 Provider（如 `/provider deepseek deepseek-reasoner`） |
| `/workflows` | 列出宿主注册的可信 Workflow 清单 |
| `/status` | 一览工作目录、Provider、Token、Goal、队友、MCP 与 Workflow 状态 |
| `/help` | 显示命令帮助 |

---

## 运行测试

```bash
python3 -m unittest discover -s tests -v
```

---

## 详尽解读文档导航

为了方便按主题深入理解代码设计，本仓库提供 4 篇体系化解读文档：

1. [01 - 整体架构与主循环深度解读](docs/01-architecture.md)
   - 从教学单体到依赖注入式 Harness 的演进、完整主循环状态流、并发锁分层与异步唤醒机制。
2. [02 - 解耦的 LLM 协议适配层解读](docs/02-llm-adapter-layer.md)
   - Canonical IR 设计、`ant`/`oai`/`deepseek` 协议映射细节，以及 `agy`/`codex` 无头模式 `emulated` 与 `native` 双模式的架构取舍。
3. [03 - 核心子系统按功能拆解解读](docs/03-subsystems-breakdown.md)
   - 逐一拆解 Hooks/权限、工具与进程组、Skill/Memory/Prompt、四级压缩与容错恢复、Task DAG/Worktree/Teams 协议状态机、Background/Cron/MCP。
4. [04 - s16 Workflow Runtime 与 s17 Goal Loop 融合解读](docs/04-workflow-and-goal.md)
   - 确定性脚本编排与目标验收闸门如何各司其职，又如何在同一个 `AgentHarness` 中形成完整闭环。

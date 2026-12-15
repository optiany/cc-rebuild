# 02 - 解耦的 LLM 协议适配层解读

本文详述 `cc_rebuild/llm/` 如何将 Agent Harness 与具体模型厂商彻底解耦，让同一套核心引擎无缝驱动 **Anthropic**、**OpenAI**、**DeepSeek** 以及 **`agy` / `codex` 无头 CLI**，甚至支持在会话中途通过 `/provider` 热切换。

---

## 1. 核心思想：Canonical IR + 适配器隔离

在原仓库 `learn-claude-code` 中，所有模块都直接依赖 `anthropic.Anthropic` 的请求/响应格式。一旦想切到 OpenAI、DeepSeek 或本地无头 CLI，所有涉及对话历史、工具调用、上下文压缩、记忆提取、Goal 判断的地方都必须大改。

`cc-rebuild` 引入了一层极简、强类型的 **Canonical IR（规范中间表示）**（见 `cc_rebuild/llm/types.py`）：

```python
# 核心数据结构
TextBlock(text: str)
ToolUseBlock(id: str, name: str, input: dict[str, Any])
ToolResultBlock(tool_use_id: str, content: str, is_error: bool = False)

Message(role="user" | "assistant", content=str | list[ContentBlock], reasoning_content=None)
ToolDefinition(name, description, input_schema)
LLMRequest(model, messages, system, tools, max_tokens, temperature, json_schema)
LLMResponse(content, stop_reason, usage, model, reasoning_content)
```

同时把所有厂商的异常归一化为统一的错误体系：

| 归一化异常 | 触发条件 | 上层恢复动作 (`recovery.py` / `harness.py`) |
|---|---|---|
| `RateLimitError` | HTTP `429` | 指数退避 + 抖动重试 |
| `OverloadedError` | HTTP `529` / `503` / `overloaded` | 退避重试，连续达到阈值后自动切换 `FALLBACK_MODEL_ID` |
| `PromptTooLongError` | HTTP `400` 且匹配超长上下文特征 | 触发 `compactor.reactive_compact()` 应急压缩并原地重试 |
| `ProviderAuthError` | 缺少 Key 或 HTTP `401` / `403` | 立即终止并给出清晰提示，不盲目重试 |
| `HeadlessCLIError` | `agy` / `codex` 二进制缺失、超时或非零退出 | 透传 stderr 诊断信息 |

> **零外部 SDK 依赖**：所有 HTTP 适配器复用 `cc_rebuild/llm/base.py` 中的 `http_post_json()`（基于 Python 标准库 `urllib.request`）。这不仅消灭了 SDK 版本兼容与隐式重试干扰，也让单元测试可以通过注入 `transport` 回调精确断言每一字节的 wire payload。

---

## 2. 三大 HTTP API 适配器对比

| 维度 | `ant` (`AnthropicProvider`) | `oai` (`OpenAIProvider`) | `deepseek` (`DeepSeekProvider`) |
|---|---|---|---|
| **默认端点** | `https://api.anthropic.com/v1/messages` | `https://api.openai.com/v1/chat/completions` | `https://api.deepseek.com/v1/chat/completions`（可选 `/anthropic`） |
| **鉴权头** | `x-api-key` + `anthropic-version` | `Authorization: Bearer` | `Authorization: Bearer` |
| **System Prompt** | 顶层 `system` 字段 | 插入首位 `{"role": "system"}` 消息 | 同 OpenAI（或走 Anthropic 委托） |
| **工具定义** | `{name, description, input_schema}` | `{type: "function", function: {name, description, parameters}}` | 同 OpenAI |
| **工具结果 + 后台通知混合消息** | 单条 `user` 消息内的 `tool_result` + `text` blocks | 拆分为多条 `role: "tool"` + 末尾一条 `role: "user"` 消息 | 同 OpenAI |
| **结构化输出 (`json_schema`)** | 注入 System Prompt 约束 | `response_format: {type: "json_schema", ...}` | `response_format: {type: "json_object"}` + Schema 提示注入 |
| **特殊模型处理** | 支持各类 Anthropic 兼容中转（MiniMax/GLM/Kimi） | 兼容任意 OpenAI 协议网关（OpenRouter/vLLM/Ollama） | 识别 `reasoner`/`r1`：保留当前轮 `reasoning_content`、清理历史轮 `reasoning_content`、移除 `temperature` |

### 关键细节 1：混合 `tool_result` + `<task_notification>` 的 OpenAI 翻译

在 `s15` 中，当工具执行完毕且同时有后台任务完成时，主循环会把 `ToolResultBlock` 和后台通知的 `TextBlock` 打包在同一条 `user` 消息里。Anthropic 原生允许这种混合块，但 OpenAI 协议要求每个工具结果必须是独立的 `role: "tool"` 消息。

`OpenAIProvider._encode_single_message()` 精确处理了这一点：
- 所有 `ToolResultBlock` 展开为连续的 `{"role": "tool", "tool_call_id": ..., "content": ...}`；
- 同消息内的 `TextBlock` 聚合成紧随其后的一条 `{"role": "user", "content": ...}`。

因此，后台通知、Cron 注入、多工具并发调用在 OpenAI / DeepSeek 上完全不丢信息、不破坏协议顺序。

### 关键细节 2：DeepSeek Reasoner 的 `reasoning_content` 生命周期

DeepSeek 推理模型（如 `deepseek-reasoner`）在多轮工具调用中有一条容易踩坑的协议约束：
- **同一轮内的多步工具调用**：回传 `assistant` 消息时必须带上模型上次返回的 `reasoning_content`；
- **跨用户回合的历史消息**：应当剥离旧轮次的 `reasoning_content`，避免浪费上下文或触发 API 报错；
- 同时严格推理模型不支持传入 `temperature`。

`DeepSeekProvider.build_payload()` 自动定位最后一个普通 `user` 消息的索引，仅保留该索引之后的 `assistant.reasoning_content`，并自动移除 `temperature`。此外，如果用户更喜欢 DeepSeek 的 Anthropic 兼容端点，只需配置 `DEEPSEEK_PROTOCOL=anthropic`，适配器会自动委托给 `AnthropicProvider`。

---

## 3. `agy` 与 `codex` 无头 CLI 适配器深度解读

将 `agy`（Antigravity CLI）和 `codex`（OpenAI Codex CLI）接入统一的 `LLMProvider` 接口，面临一个本质架构问题：

> **HTTP API 只是无状态推理引擎，而 `agy` / `codex` 本身就是自带工具循环的完整 Agent CLI。两者如何协作？**

`cc-rebuild` 提供了显式可配置的**双模式（`HEADLESS_TOOL_MODE`）**来解决这一张力：

### 模式 A：`emulated`（默认，Harness 全权掌控）

适合希望**保留 `cc-rebuild` 全部能力**（权限审批、Hooks、Todo、Subagent、Teams、Worktrees、MCP、Workflow、Goal Loop）的场景：

```text
AgentHarness (完整工具循环 + Hooks + 权限 + MCP + Teams)
       │
       │  1. 将 system + tools 目录 + 对话历史序列化为结构化 Prompt
       │  2. 通过只读/计划模式 + 严格 JSON Schema 调用无头 CLI
       ▼
  agy -p --mode plan --output-format json --json-schema <EMULATED_SCHEMA>
  或
  codex exec --json --ephemeral --sandbox read-only --output-schema <file> -
       │
       │  3. CLI 仅做推理，禁止自行改文件，输出严格 JSON：
       │     {"text": "...", "tool_calls": [{"name": "read_file", "arguments_json": "{...}"}]}
       ▼
  parse_emulated_tool_response() 还原为标准 TextBlock + ToolUseBlock
       │
       ▼
AgentHarness 执行本地工具、触发 Hooks/权限，把 tool_result 送入下一轮！
```

这里有一个极其关键的工程细节：OpenAI / Codex 的 `--output-schema` 采用 Strict JSON Schema，要求每个 `object` 都声明 `additionalProperties: false`，不允许任意键值的自由字典。因此我们在 `EMULATED_TOOL_RESPONSE_SCHEMA` 中把工具参数定义为 JSON 字符串字段 `arguments_json: string`（解析器同时兼容 `arguments_json` 与 `input` 字典），从而 100% 兼容 `agy --json-schema` 和 `codex exec --output-schema`！

### 模式 B：`native`（直接委托无头 Agent 执行）

适合希望把实际编码/改文件交由 `agy` 或 `codex` 原生能力完成，而用 `cc-rebuild` 作为**外层调度壳**（例如配合 `s17` Goal Loop 验收、`s16` Workflow 编排或 Cron 定时触发）的场景：

- `agy` 使用 `--mode accept-edits`（可通过 `AGY_NATIVE_MODE` 和 `AGY_SKIP_PERMISSIONS` 调整）；
- `codex` 使用 `--sandbox workspace-write`（可通过 `CODEX_NATIVE_SANDBOX` 调整）；
- CLI 直接在 `workdir` 中完成本轮操作并返回最终摘要，适配器将其包装为 `stop_reason="end_turn"` 的 `LLMResponse` 交给外层 Harness（随后可进入 Goal Loop 判断器验收！）。

### 两个无头 CLI 的真实命令细节

| 特性 | `AgyHeadlessProvider` (`cc_rebuild/llm/agy.py`) | `CodexHeadlessProvider` (`cc_rebuild/llm/codex.py`) |
|---|---|---|
| **基础命令** | `agy -p --output-format json --disable-slash-commands` | `codex exec --json --ephemeral --skip-git-repo-check --color never` |
| **Prompt 传递** | 位置参数 | 标准输入 `stdin`（末尾 `-`，彻底避免超长对话撞到 OS `ARG_MAX` 上限） |
| **工作目录控制** | `subprocess.run(..., cwd=workdir)` | 显式 `-C <workdir>` + `cwd=workdir` |
| **Schema 约束** | `--json-schema <inline_json>` | 写入临时文件传给 `--output-schema <tmp_file>`（执行完自动清理） |
| **结果与 Token 解析** | 解析 stdout JSON 信封的 `result`/`text` 与 `usage` | 优先读取 `-o <tmp_last_message>`，并解析 JSONL 事件流提取 `turn.completed.usage` |
| **只读安全隔离** | `--mode plan` | `--sandbox read-only` |

---

## 4. 如何新增自定义 Provider

只需 3 步即可扩展任意新后端（例如 Gemini REST API、Ollama 原生接口或内部 RPC）：

1. 在 `cc_rebuild/llm/` 新建文件，继承 `LLMProvider` 并实现 `complete(request: LLMRequest) -> LLMResponse`；
2. 将错误映射为 `RateLimitError` / `OverloadedError` / `PromptTooLongError`（即可自动享受 `recovery.py` 与应急压缩）；
3. 在 `cc_rebuild/llm/factory.py` 的 `PROVIDER_ALIASES`、`DEFAULT_MODELS` 和 `create_provider()` 中注册名称。

主循环、压缩器、记忆系统、队友线程、Workflow 和 Goal Loop **一行代码都无需改动**。

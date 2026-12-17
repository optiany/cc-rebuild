# 04 - s16 Workflow Runtime 与 s17 Goal Loop 融合解读

如果说 `s01`~`s15` 解决的是**“一个能长期干活的 Coding Agent 应该长什么样”**，那么 `s16` 和 `s17` 则在主循环之上补齐了最关键的两块拼图：

- **s16 Workflow Runtime（过程确定性）**：当流程本身固定不变时，把编排写进宿主持有的代码，换取并行速度、结构化输出保证与断点续跑能力。
- **s17 Goal Loop（结果确定性）**：当模型停止调工具时，不轻信它“已经做好了”，而是由一个独立无工具判断器按证据把关，没达标就打回主循环继续干。

---

## 1. s16 Workflow Runtime：`Workflow` 工具如何运行

在 `cc-rebuild` 中，`WorkflowRuntime`（`cc_rebuild/workflow.py`）不再通过猴子补丁外挂，而是作为 `AgentHarness` 的一等子系统，将 `Workflow` 注册进主工具池。

### 1.1 信任边界与输入收口

模型看到的 Schema 只有三个严格字段（`additionalProperties: false`）：

```json
{
  "name": "review-changes",
  "args": { "changes": "..." },
  "resume_from_run_id": "wf_review-changes_..."
}
```

- 模型**不能**现写脚本代码，只能点名调用宿主 `workflows` 注册表里的可信流程；
- `meta.name` 必须匹配安全 slug 正则 `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`，彻底杜绝拼文件名时的路径穿越；
- 每次新运行先用 `os.open(..., O_CREAT | O_EXCL)` 原子预留 `runId`，并在整个运行期持有 `threading.Lock` + `fcntl.flock(.workflows/<runId>.lock)`，防止同一 `runId` 被并发重复执行或续跑。

### 1.2 六大编排原语（`ExecutionState`）

Workflow 脚本拿到的上下文 `ctx` 故意非常克制——它不能直接读写文件或执行 Shell，只能组合以下原语：

| 原语 | 语义 | 适用场景 |
|---|---|---|
| `await ctx.agent(prompt, schema, label, phase)` | 通过 `ProviderAgentRunner`（复用任意解耦 Provider！）执行单步子 Agent | 需要聚焦的单步推理或结构化输出 |
| `await ctx.parallel([thunk1, thunk2, ...])` | **等齐屏障**：并发启动，全部完成后一起返回 | 下一步依赖所有并行分支完整汇总 |
| `await ctx.pipeline(items, stage1, stage2, ...)` | **无屏障流水线**：每个 item 独立串联各阶段 | 如 `review-changes`：4 个审查维度各自走 `audit -> parallel(verify)`，互不阻塞 |
| `ctx.phase(title)` | 幂等宣告当前进度阶段（重复调用不刷屏） | 进度追踪 |
| `ctx.log(msg)` | 发出结构化进度日志事件 | 可观测性 |
| `await ctx.workflow(name, args)` | 嵌套调用另一已注册 Workflow（严格限 1 层，共享 journal/budget/并发限额） | 复用子流程 |

### 1.3 结构化输出兜底与并发安全的断点续跑

1. **Schema 校验 + 单次重试**：`ctx.agent(schema=...)` 不仅会把 `schema` 传给 `LLMRequest.json_schema`（在 `openai`/`agy`/`codex` 上直接激活原生结构化输出），拿到结果后还会过一遍 `SimpleJsonSchema.validate()`。不合法就追加 `"Return valid JSON."` 重试一次，再不合法则直接抛 `WorkflowInputError`，绝不把脏数据放进下游代码。
2. **不依赖并发顺序的稳定缓存键**：
   在 `parallel()` 和 `pipeline()` 里，谁先跑完是不确定的。因此 `WorkflowJournal` 用调用内容本身算进程稳定的 SHA-256 哈希（不用 Python 带随机盐的 `hash()`）：
   ```python
   basis = f"{kind}|{label}|{prompt}|{json.dumps(schema, sort_keys=True)}"
   key = f"{kind}-{stable_hash(basis) % 10**10:010d}"
   ```
   每次 `agent()` 完成后立刻把 `{"key": key, "value": result}` 追加刷盘到 `.workflows/<runId>.journal.jsonl`。下次带着 `resume_from_run_id` 续跑时，参数没变的步骤全部秒级命中缓存，只有新增或变动的步骤才会真正消耗 Token。

---

## 2. s17 Goal Loop：主循环出口的独立验收闸门

在 `AgentHarness.run_loop()` 中，当模型本轮没有返回任何 `ToolUseBlock` 时，循环不再直接 `return`，而是进入 `GoalController.evaluate_after_turn()`：

```python
if not response.has_tool_use:
    decision = self.goal.evaluate_after_turn(
        self.messages,
        background_running=self.background.has_running(),
    )
    if decision.action == "block":
        self.messages.append(Message.user(
            f"[Goal still active]\nCondition: {cond}\n"
            f"Evaluator: {decision.reason}\n"
            "Continue working and surface the missing evidence."
        ))
        continue
    # allow / achieved / failed / defer / limit / error -> 走 Stop Hooks 并返回
```

### 2.1 七种决策状态机

| `decision.action` | 触发条件 | Goal 是否保留 | 主循环动作 |
|---|---|---|---|
| `allow` | 当前没有设置 `/goal` | 无 | 正常触发 Stop Hooks 返回（退化为标准循环） |
| `defer` | `background.has_running() == True` | **保留** | 暂不调用判断器，交回控制权；等后台任务结束由 `_async_event_loop` 自动续跑 |
| `block` | 判断器返回 `ok=false, impossible=false` 且未超 `block_cap` | **保留** | 将缺失证据的理由写入 `messages[]` 并 `continue` 进入下一轮 |
| `achieved` | 判断器返回 `ok=true` | 清除并记录 `met=True` | 触发 Stop Hooks 与记忆提炼，成功返回 |
| `failed` | 判断器返回 `impossible=true` | 清除并记录 `failed=True` | 及时止损，向用户报告无法完成原因 |
| `limit` | 连续 `block` 超过 `STOP_HOOK_BLOCK_CAP`（默认 8 次） | **保留** | 安全阀熔断，绝不伪装成成功 |
| `error` | 判断器自身报错或输出非法 JSON | **保留** | 诚实上报错误，宁可停下问人也不糊弄放行 |

### 2.2 干活与验收彻底分离

- **工具隔离**：`PromptGoalEvaluator` 发起一次完全独立的无工具 `LLMRequest`（传入 `GOAL_EVALUATION_SCHEMA`），它无法自己跑命令，只能以对话记录中的实际工具输出为唯一证据，不会被主模型的口头宣称“测试全过了”蒙混过关。
- **跨 Provider 异构验收**：得益于解耦的 `LLMProvider` 层，你可以在 `.env` 中自由混搭干活模型与验收模型！例如：
  - 主 Worker 用 `codex`（或 `deepseek-v4-pro`、`agy`）大步写代码；
  - `GOAL_EVALUATOR_PROVIDER=anthropic` + `GOAL_EVALUATOR_MODEL_ID=claude-haiku-5-5` 用轻量高速模型做独立裁判！
- **状态恢复**：`GoalController.restore(evaluator, events, block_cap)` 支持从调用方提供的 `goal_status` 事件流重建未完成的目标状态，已达成/已失败/已清除的历史目标不会被误拉起。

---

## 3. s15 + s16 + s17 在同一循环中的协作闭环

三者在 `cc-rebuild` 中完全正交，但又能无缝联动，形成如下端到端工作流：

1. 用户输入：`/goal 完成登录模块安全审查并修复所有高危问题，且单元测试全部通过`。
2. `PromptAssembler` 检测到 `active_goal`，自动提醒主模型把验证命令和输出完整写进对话。
3. 主模型调用 `Workflow(name="review-changes", args={"changes": ...})`，在一次工具调用内并发跑完 4 维度审计 + 对抗性验证，并将结构化结果返回主对话（中间 11 次子 Agent 细节留在 `.workflows/`，不污染主上下文）。
4. 主模型根据确认的高危问题修改代码，随后用 `bash(run_in_background=True)` 启动耗时测试套件。
5. 主模型本轮停下时，Goal Gate 检测到 `background.has_running() == True`，自动返回 `defer` 暂缓判断。
6. 后台测试跑完后，`_async_event_loop` 将 `<task_notification>` 注入同一份 `messages[]` 并唤醒主循环。
7. 主模型总结测试通过结果后停下，独立 `PromptGoalEvaluator` 看到对话里同时具备 Workflow 确认的修复与退出码为 0 的测试输出，返回 `ok=true` (`achieved`)，Goal 正式闭环！

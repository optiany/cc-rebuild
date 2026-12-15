"""s16 Workflow Runtime: deterministic multi-agent orchestration via one tool call.

Refactored to use cc-rebuild's decoupled `LLMProvider` (via `ProviderAgentRunner`)
instead of hardcoded `AnthropicAgentRunner`, with instance-scoped storage under
`<workdir>/.workflows/` and zero mutable module globals.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import secrets
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

from .llm.base import LLMProvider
from .llm.types import LLMRequest, Message, ToolDefinition

AGENT_CAP = 1000
CONCURRENCY = 8
MISS = object()
WORKFLOW_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
RUN_ID_RE = re.compile(r"^wf_[A-Za-z0-9][A-Za-z0-9._-]{0,63}_[0-9a-f]{16}$")


class WorkflowInputError(Exception):
    """Invalid workflow metadata, args, schema output, or resume state."""


def stable_hash(text: str) -> int:
    """Process-stable SHA-256 hash (unlike Python's per-process salted hash())."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def validate_meta(meta: Any) -> dict[str, Any]:
    if not isinstance(meta, dict):
        raise WorkflowInputError("meta must be an object literal")
    if not meta.get("name") or not meta.get("description"):
        raise WorkflowInputError("meta requires `name` and `description`")
    if not isinstance(meta["name"], str) or not WORKFLOW_NAME_RE.fullmatch(
        meta["name"]
    ):
        raise WorkflowInputError(
            "meta.name must be a 1-64 character slug using letters, numbers, '.', '_', or '-'"
        )
    if not isinstance(meta["description"], str):
        raise WorkflowInputError("meta.description must be a string")
    if "phases" in meta:
        if not isinstance(meta["phases"], list) or not all(
            isinstance(phase, str) and phase for phase in meta["phases"]
        ):
            raise WorkflowInputError(
                "meta.phases must be a list of non-empty strings"
            )
    return meta


def validate_run_id(run_id: Any) -> str:
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise WorkflowInputError("invalid workflow runId")
    return run_id


def check_permission(meta: dict[str, Any], settings: dict[str, Any] | None = None) -> str:
    settings = settings or {}
    if meta["name"] in settings.get("deny", []):
        raise WorkflowInputError(f"workflow '{meta['name']}' denied by settings")
    return "allow"


# -- Minimal JSON Schema Validator --


class SimpleJsonSchema:
    """Lightweight schema validator backing `agent(schema=...)`."""

    def __init__(self, schema: dict[str, Any]):
        self.schema = schema

    def validate(
        self,
        value: Any,
        schema: dict[str, Any] | None = None,
    ) -> tuple[bool, str | None]:
        schema = self.schema if schema is None else schema
        if "enum" in schema and value not in schema["enum"]:
            return False, f"expected one of {schema['enum']}"
        stype = schema.get("type")
        if stype == "object":
            if not isinstance(value, dict):
                return False, "expected object"
            for key in schema.get("required", []):
                if key not in value:
                    return False, f"missing required key '{key}'"
            for key, sub in schema.get("properties", {}).items():
                if key in value:
                    ok, err = self.validate(value[key], sub)
                    if not ok:
                        return False, f"{key}: {err}"
            return True, None
        if stype == "array":
            if not isinstance(value, list):
                return False, "expected array"
            items = schema.get("items")
            if items:
                for idx, el in enumerate(value):
                    ok, err = self.validate(el, items)
                    if not ok:
                        return False, f"[{idx}]: {err}"
            return True, None
        if stype == "string":
            return (
                isinstance(value, str),
                None if isinstance(value, str) else "expected string",
            )
        if stype == "boolean":
            return (
                isinstance(value, bool),
                None if isinstance(value, bool) else "expected boolean",
            )
        if stype in ("number", "integer"):
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
            return ok, None if ok else "expected number"
        return True, None


def _fill_schema(schema: dict[str, Any], seed: str) -> Any:
    stype = schema.get("type")
    if stype == "object":
        keys = schema.get("required") or list(schema.get("properties", {}))
        return {
            k: _fill_schema(schema["properties"][k], f"{seed}/{k}") for k in keys
        }
    if stype == "array":
        return [_fill_schema(schema["items"], f"{seed}/0")]
    if stype == "boolean":
        return stable_hash(seed) % 4 != 0
    if stype in ("number", "integer"):
        return stable_hash(seed) % 5
    return seed.rsplit("/", 1)[-1]


# -- Agent Runners (Mock + Decoupled Provider) --


@dataclass(frozen=True)
class RunnerOutput:
    value: Any
    tokens: int


class MockAgentRunner:
    """Deterministic runner used by `workflow demo`, `workflow resume`, and tests."""

    def run(
        self,
        prompt: str,
        schema: dict[str, Any] | None = None,
        label: str | None = None,
    ) -> RunnerOutput:
        if schema is None:
            value: Any = f"[mock] {(label or prompt)[:60]}"
            return RunnerOutput(value, self._tokens(prompt, value))
        props = schema.get("properties", {})
        if "findings" in props:
            n = 1 + (stable_hash(prompt) % 2)
            sev = ["high", "medium", "low"]
            value = {
                "findings": [
                    {
                        "title": f"{label or 'audit'} #{i + 1}",
                        "severity": sev[stable_hash(prompt + str(i)) % 3],
                    }
                    for i in range(n)
                ]
            }
        elif "isReal" in props:
            real = stable_hash(prompt) % 4 != 0
            value = {
                "isReal": real,
                "reason": "reproduced" if real else "could not reproduce",
            }
        else:
            value = _fill_schema(schema, prompt)
        return RunnerOutput(value, self._tokens(prompt, value))

    @staticmethod
    def _tokens(prompt: str, result: Any) -> int:
        return len(prompt) // 4 + len(json.dumps(result, default=str)) // 4


def _parse_runner_json(text: str) -> Any:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        lines = lines[1:] if lines else lines
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for pos, ch in enumerate(stripped):
            if ch != "{":
                continue
            try:
                value, _ = decoder.raw_decode(stripped[pos:])
            except json.JSONDecodeError:
                continue
            return value
        raise WorkflowInputError("workflow agent returned invalid JSON")


class ProviderAgentRunner:
    """Runs workflow `agent()` steps through any decoupled `LLMProvider`."""

    def __init__(self, provider: LLMProvider, model: str):
        self.provider = provider
        self.model = model

    def run(
        self,
        prompt: str,
        schema: dict[str, Any] | None = None,
        label: str | None = None,
    ) -> RunnerOutput:
        _ = label
        request_text = prompt
        if schema is not None:
            request_text += (
                "\n\nReturn only one JSON object matching this schema:\n"
                + json.dumps(schema, ensure_ascii=True, sort_keys=True)
            )
        response = self.provider.complete(
            LLMRequest(
                model=self.model,
                system=(
                    "You are a focused workflow agent. Complete only the supplied "
                    "step. Do not claim access to files or results not included in "
                    "the prompt."
                ),
                messages=[Message.user(request_text)],
                max_tokens=2000,
                json_schema=schema,
            )
        )
        text = response.text
        if schema is None:
            value: Any = text
        else:
            try:
                value = _parse_runner_json(text)
            except WorkflowInputError:
                # Let ExecutionState's schema validator trigger its single retry.
                value = text
        return RunnerOutput(value, response.usage.total_tokens)


# -- Journal & Budget --


class WorkflowJournal:
    """Append-only `<runId>.journal.jsonl` enabling concurrency-safe resume."""

    def __init__(self, run_id: str, *, resume: bool, store: Path):
        store.mkdir(parents=True, exist_ok=True)
        self.path = store / f"{run_id}.journal.jsonl"
        self.resume = resume
        self.cache: dict[str, Any] = {}
        if resume:
            if not self.path.exists():
                raise WorkflowInputError(f"resume journal not found for {run_id}")
            for lineno, line in enumerate(
                self.path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                try:
                    rec = json.loads(line)
                    if (
                        not isinstance(rec, dict)
                        or not isinstance(rec.get("key"), str)
                        or "value" not in rec
                    ):
                        raise ValueError("expected key/value record")
                except (json.JSONDecodeError, ValueError) as exc:
                    raise WorkflowInputError(
                        f"invalid resume journal record at line {lineno}"
                    ) from exc
                self.cache[rec["key"]] = rec["value"]
            self._f = self.path.open("a", encoding="utf-8")
        else:
            self._f = self.path.open("w", encoding="utf-8")

    @staticmethod
    def key(
        kind: str,
        label: str,
        prompt: str,
        schema: dict[str, Any] | None,
    ) -> str:
        basis = f"{kind}|{label}|{prompt}|{json.dumps(schema, sort_keys=True)}"
        return f"{kind}-{stable_hash(basis) % 10**10:010d}"

    def cached(self, key: str) -> Any:
        return self.cache.get(key, MISS)

    def record(self, key: str, value: Any) -> None:
        self._f.write(json.dumps({"key": key, "value": value}) + "\n")
        self._f.flush()
        self.cache[key] = value

    def close(self) -> None:
        self._f.close()


class Budget:
    def __init__(self, total: int | None = None):
        self.total = total
        self._spent = 0

    def add(self, n: int) -> None:
        if self.total is not None and self._spent + n > self.total:
            raise WorkflowInputError(
                f"token budget exceeded ({self._spent + n} > {self.total})"
            )
        self._spent += n

    def spent(self) -> int:
        return self._spent

    def remaining(self) -> float:
        return float("inf") if self.total is None else max(0, self.total - self._spent)


class LocalWorkflowTask:
    def __init__(self, task_id: str, run_id: str, meta: dict[str, Any]):
        self.task_id = task_id
        self.run_id = run_id
        self.meta = meta
        self.status = "running"
        self.usage = {"agents": 0, "tokens": 0}
        self.progress: list[dict[str, Any]] = []

    def event(self, name: str, **data: Any) -> None:
        line = " ".join(f"{k}={v}" for k, v in data.items())
        print(f"  event      {name:<18} {line}")

    def progress_event(self, ptype: str, **data: Any) -> None:
        self.progress.append({"type": ptype, **data})
        line = " ".join(f"{k}={v}" for k, v in data.items())
        print(f"  progress   {ptype:<16} {line}")

    def serialize(self) -> dict[str, Any]:
        return {
            "taskId": self.task_id,
            "taskType": "local_workflow",
            "runId": self.run_id,
            "workflowName": self.meta["name"],
            "status": self.status,
            "usage": dict(self.usage),
            "progress": list(self.progress),
        }


class ExecutionLimits:
    def __init__(self, agent_cap: int = AGENT_CAP, concurrency: int = CONCURRENCY):
        self.agent_cap = agent_cap
        self.agents = 0
        self.semaphore = asyncio.Semaphore(concurrency)

    def claim_agent(self) -> None:
        self.agents += 1
        if self.agents > self.agent_cap:
            raise WorkflowInputError(f"agent() cap reached ({self.agent_cap})")


class ExecutionState:
    """Orchestration primitives passed into every workflow script (`ctx`)."""

    def __init__(
        self,
        task: LocalWorkflowTask,
        journal: WorkflowJournal,
        runner: Any,
        budget: Budget,
        args: dict[str, Any],
        workflows: dict[str, tuple[dict[str, Any], Callable[..., Awaitable[Any]]]],
        *,
        depth: int = 0,
        limits: ExecutionLimits | None = None,
    ):
        self.task = task
        self.journal = journal
        self.runner = runner
        self.budget = budget
        self.args = args
        self._workflows = workflows
        self._depth = depth
        self._phase: str | None = None
        self._phases_seen: set[str] = set()
        self._limits = limits or ExecutionLimits()

    def phase(self, title: str) -> None:
        self._phase = title
        if title not in self._phases_seen:
            self._phases_seen.add(title)
            self.task.progress_event("workflow_phase", title=title)

    def log(self, message: str) -> None:
        self.task.progress_event("workflow_log", message=message)

    async def agent(
        self,
        prompt: str,
        schema: dict[str, Any] | None = None,
        label: str | None = None,
        phase: str | None = None,
    ) -> Any:
        label = label or (prompt[:24] + "...")
        self._limits.claim_agent()
        if self.budget.remaining() <= 0:
            raise WorkflowInputError("token budget exceeded")

        key = self.journal.key("agent", label, prompt, schema)
        cached = self.journal.cached(key)
        if cached is not MISS:
            if schema is not None:
                ok, err = SimpleJsonSchema(schema).validate(cached)
                if not ok:
                    raise WorkflowInputError(
                        f"cached agent output failed schema validation: {err}"
                    )
            self.task.progress_event(
                "workflow_agent",
                label=label,
                phase=phase or self._phase,
                status="cached",
            )
            return cached

        async with self._limits.semaphore:
            run = await asyncio.to_thread(self.runner.run, prompt, schema, label)
            result = run.value
            tokens = run.tokens

        if schema is not None:
            ok, err = SimpleJsonSchema(schema).validate(result)
            if not ok:
                retry = await asyncio.to_thread(
                    self.runner.run,
                    prompt + "\n\nReturn valid JSON.",
                    schema,
                    label,
                )
                result = retry.value
                tokens += retry.tokens
                ok, err = SimpleJsonSchema(schema).validate(result)
                if not ok:
                    raise WorkflowInputError(
                        f"agent({{schema}}) invalid output: {err}"
                    )

        self.budget.add(tokens)
        self.task.usage["agents"] += 1
        self.task.usage["tokens"] += tokens
        self.journal.record(key, result)
        self.task.progress_event(
            "workflow_agent",
            label=label,
            phase=phase or self._phase,
            status="done",
        )
        return result

    async def parallel(self, thunks: list[Callable[[], Awaitable[Any]]]) -> list[Any]:
        return list(await asyncio.gather(*[thunk() for thunk in thunks]))

    async def pipeline(
        self,
        items: list[Any],
        *stages: Callable[[Any, Any, int], Awaitable[Any]],
    ) -> list[Any]:
        async def run_item(item: Any, idx: int) -> Any:
            value = item
            for stage in stages:
                value = await stage(value, item, idx)
            return value

        return list(
            await asyncio.gather(*[run_item(it, i) for i, it in enumerate(items)])
        )

    async def workflow(self, name: str, args: dict[str, Any] | None = None) -> Any:
        if self._depth >= 1:
            raise WorkflowInputError("workflow() nesting is one level only")
        if name not in self._workflows:
            raise WorkflowInputError(f"unknown workflow '{name}'")
        _meta, fn = self._workflows[name]
        child = ExecutionState(
            self.task,
            self.journal,
            self.runner,
            self.budget,
            args or {},
            self._workflows,
            depth=self._depth + 1,
            limits=self._limits,
        )
        return await fn(child, args or {})


# -- Built-in Sample Workflow (`review-changes`) --

FINDINGS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["findings"],
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["title", "severity"],
                "properties": {
                    "title": {"type": "string"},
                    "severity": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                    },
                },
            },
        }
    },
}

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["isReal", "reason"],
    "properties": {
        "isReal": {"type": "boolean"},
        "reason": {"type": "string"},
    },
}

SAMPLE_META: dict[str, Any] = {
    "name": "review-changes",
    "description": "Review changed files across dimensions, verify each finding",
    "phases": ["Review", "Verify"],
}

DIMENSIONS = ["correctness", "security", "performance", "style"]
DEMO_CHANGES = (
    "def load_user(user_id):\n"
    '    query = f"SELECT * FROM users WHERE id = {user_id}"\n'
    "    return db.execute(query).fetchone()\n"
)


async def review_changes_workflow(ctx: ExecutionState, args: dict[str, Any]) -> dict[str, Any]:
    """Pipeline over review dimensions (audit -> parallel verify), returning confirmed findings."""
    ctx.phase("Review")
    changes = args.get("changes", "")
    if not isinstance(changes, str):
        raise WorkflowInputError("args.changes must be a string")
    review_input = changes.strip() or "No change context was supplied."

    async def audit(_value: Any, dimension: str, _idx: int) -> dict[str, Any]:
        out = await ctx.agent(
            f"Review this change context for {dimension} issues. "
            "Report only issues supported by the supplied text.\n\n"
            f"{review_input}",
            schema=FINDINGS_SCHEMA,
            label=f"audit:{dimension}",
            phase="Review",
        )
        return {"dimension": dimension, "findings": out["findings"]}

    async def verify(
        audited: dict[str, Any], dimension: str, _idx: int
    ) -> dict[str, Any]:
        ctx.phase("Verify")
        verdicts = await ctx.parallel(
            [
                (
                    lambda f=f: ctx.agent(
                        f"Adversarially verify this {dimension} finding against the "
                        "supplied change context.\n\n"
                        f"Change context:\n{review_input}\n\n"
                        f"Finding:\n{json.dumps(f, ensure_ascii=True)}",
                        schema=VERDICT_SCHEMA,
                        label=f"verify:{dimension}:{f['title']}",
                        phase="Verify",
                    )
                )
                for f in audited["findings"]
            ]
        )
        confirmed = [
            f
            for f, v in zip(audited["findings"], verdicts)
            if v and v.get("isReal")
        ]
        return {"dimension": dimension, "confirmed": confirmed}

    results = await ctx.pipeline(DIMENSIONS, audit, verify)
    confirmed = [
        {"dimension": r["dimension"], **f}
        for r in results
        if r
        for f in r["confirmed"]
    ]
    confirmed.sort(
        key=lambda f: {"high": 0, "medium": 1, "low": 2}.get(f["severity"], 3)
    )
    ctx.log(f"confirmed {len(confirmed)} real finding(s)")
    return {"confirmed": confirmed}


WORKFLOW_TOOL_DEFINITION = ToolDefinition(
    name="Workflow",
    description=(
        "Run a saved host workflow by name (e.g. 'review-changes'). "
        "Pass input in args and optionally resume_from_run_id to reuse cached steps."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "args": {"type": "object"},
            "resume_from_run_id": {"type": "string"},
        },
        "required": ["name"],
        "additionalProperties": False,
    },
)


# -- Instance-Scoped Workflow Runtime --


class WorkflowRuntime:
    """Host-owned workflow registry, run lock manager, and journaled executor."""

    def __init__(
        self,
        store_dir: Path,
        runner_factory: Callable[[], Any] | None = None,
        settings: dict[str, Any] | None = None,
    ):
        self.store_dir = store_dir.resolve()
        self.runner_factory: Callable[[], Any] = runner_factory or MockAgentRunner
        self.settings: dict[str, Any] = dict(settings or {})
        self.workflows: dict[
            str, tuple[dict[str, Any], Callable[[ExecutionState, dict[str, Any]], Awaitable[Any]]]
        ] = {
            SAMPLE_META["name"]: (SAMPLE_META, review_changes_workflow),
        }
        self._locks_guard = threading.Lock()
        self._run_locks: dict[str, threading.Lock] = {}

    def register(
        self,
        meta: dict[str, Any],
        script_fn: Callable[[ExecutionState, dict[str, Any]], Awaitable[Any]],
    ) -> None:
        validate_meta(meta)
        self.workflows[meta["name"]] = (meta, script_fn)

    def _reserve_run_id(self, meta: dict[str, Any]) -> str:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(32):
            run_id = validate_run_id(
                f"wf_{meta['name']}_{secrets.token_hex(8)}"
            )
            snapshot_path = self.store_dir / f"{run_id}.json"
            try:
                fd = os.open(
                    snapshot_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
                )
            except FileExistsError:
                continue
            os.close(fd)
            return run_id
        raise WorkflowInputError("could not allocate a unique workflow runId")

    @contextmanager
    def _run_lock(self, run_id: str):
        with self._locks_guard:
            local_lock = self._run_locks.setdefault(run_id, threading.Lock())
        if not local_lock.acquire(blocking=False):
            raise WorkflowInputError(f"workflow run {run_id} is already active")

        handle = None
        try:
            self.store_dir.mkdir(parents=True, exist_ok=True)
            handle = (self.store_dir / f"{run_id}.lock").open(
                "a+", encoding="utf-8"
            )
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise WorkflowInputError(
                    f"workflow run {run_id} is already active"
                ) from exc
            yield
        finally:
            if handle is not None:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                finally:
                    handle.close()
            local_lock.release()
            with self._locks_guard:
                if (
                    not local_lock.locked()
                    and self._run_locks.get(run_id) is local_lock
                ):
                    self._run_locks.pop(run_id, None)

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(value, indent=2, default=str), encoding="utf-8"
        )
        os.replace(tmp, path)

    def _read_snapshot(self, run_id: str) -> dict[str, Any]:
        path = self.store_dir / f"{run_id}.json"
        if not path.exists():
            raise WorkflowInputError(f"resume snapshot not found for {run_id}")
        try:
            snapshot = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise WorkflowInputError(
                f"invalid resume snapshot for {run_id}"
            ) from exc
        if not isinstance(snapshot, dict):
            raise WorkflowInputError(f"invalid resume snapshot for {run_id}")
        return snapshot

    def save_last_run(self, run_id: str) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        (self.store_dir / "last_run.txt").write_text(run_id, encoding="utf-8")

    def read_last_run(self) -> str | None:
        p = self.store_dir / "last_run.txt"
        return p.read_text(encoding="utf-8").strip() if p.exists() else None

    async def execute(
        self,
        meta: dict[str, Any],
        script_fn: Callable[[ExecutionState, dict[str, Any]], Awaitable[Any]],
        *,
        args: dict[str, Any] | None = None,
        resume_from_run_id: str | None = None,
        runner_override: Any | None = None,
    ) -> dict[str, Any]:
        validate_meta(meta)
        check_permission(meta, self.settings)
        resuming = resume_from_run_id is not None
        run_id = (
            validate_run_id(resume_from_run_id)
            if resuming
            else self._reserve_run_id(meta)
        )
        with self._run_lock(run_id):
            if resuming:
                snapshot = self._read_snapshot(run_id)
                if snapshot.get("workflowName") != meta["name"]:
                    raise WorkflowInputError(
                        "resume runId does not match workflow meta"
                    )
                saved_args = snapshot.get("args", {})
                if args is None:
                    resolved_args = saved_args
                elif args != saved_args:
                    raise WorkflowInputError(
                        "resume args do not match the original run"
                    )
                else:
                    resolved_args = args
                journal = WorkflowJournal(
                    run_id, resume=True, store=self.store_dir
                )
            else:
                resolved_args = args or {}
                journal = WorkflowJournal(
                    run_id, resume=False, store=self.store_dir
                )

            task_id = f"local_workflow_{run_id}"
            task = LocalWorkflowTask(task_id, run_id, meta)
            launched = {
                "status": "async_launched",
                "taskId": task_id,
                "taskType": "local_workflow",
                "runId": run_id,
                "workflowName": meta["name"],
            }
            task.event("async_launched", runId=run_id, taskId=task_id)
            task.event(
                "task_started",
                workflow=meta["name"],
                phases=",".join(meta.get("phases", [])) or "-",
                resume=resuming,
            )
            self._write_json(
                self.store_dir / f"{run_id}.json",
                {
                    "runId": run_id,
                    "workflowName": meta["name"],
                    "args": resolved_args,
                    "task": task.serialize(),
                },
            )

            try:
                runner = (
                    runner_override
                    if runner_override is not None
                    else self.runner_factory()
                )
                ctx = ExecutionState(
                    task,
                    journal,
                    runner,
                    Budget(resolved_args.get("budget")),
                    resolved_args,
                    self.workflows,
                )
                result = await script_fn(ctx, resolved_args)
                task.status = "completed"
            except Exception as exc:
                task.status = "failed"
                result = {"error": str(exc)}
            finally:
                journal.close()

            self._write_json(self.store_dir / f"{run_id}.output.json", result)
            self._write_json(
                self.store_dir / f"{run_id}.json",
                {
                    "runId": run_id,
                    "workflowName": meta["name"],
                    "args": resolved_args,
                    "task": task.serialize(),
                },
            )
            self.save_last_run(run_id)
            task.event(
                "task_notification",
                status=task.status,
                agents=task.usage["agents"],
                tokens=task.usage["tokens"],
                outputFile=f"{self.store_dir.name}/{run_id}.output.json",
            )
            return {
                "launched": launched,
                "result": result,
                "task": task.serialize(),
            }

    async def run_workflow(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        resume_from_run_id: str | None = None,
        *,
        runner_override: Any | None = None,
    ) -> dict[str, Any]:
        if not isinstance(name, str):
            raise WorkflowInputError("workflow name must be a string")
        if name not in self.workflows:
            raise WorkflowInputError(f"unknown workflow '{name}'")
        if args is not None and not isinstance(args, dict):
            raise WorkflowInputError("workflow args must be an object")
        meta, script_fn = self.workflows[name]
        return await self.execute(
            meta,
            script_fn,
            args=args,
            resume_from_run_id=resume_from_run_id,
            runner_override=runner_override,
        )

    def run_workflow_sync(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        resume_from_run_id: str | None = None,
    ) -> str:
        """Synchronous bridge used by the main AgentHarness tool dispatcher."""
        try:
            out = asyncio.run(
                self.run_workflow(
                    name=name,
                    args=args,
                    resume_from_run_id=resume_from_run_id,
                )
            )
            return json.dumps(out, default=str)
        except WorkflowInputError as exc:
            return f"Error: {exc}"

    async def run_demo(self, *, resume: bool = False) -> dict[str, Any] | None:
        resume_id: str | None = None
        if resume:
            resume_id = self.read_last_run()
            if not resume_id:
                print("nothing to resume; run `workflow demo` first.")
                return None
            print(
                f"resuming {resume_id}; unchanged agent() calls use the journal cache\n"
            )
        else:
            print("launching workflow `review-changes`\n")

        out = await self.run_workflow(
            name="review-changes",
            args={"budget": None, "changes": DEMO_CHANGES},
            resume_from_run_id=resume_id,
            runner_override=MockAgentRunner(),
        )
        print("\nresult:")
        for finding in out["result"].get("confirmed", []):
            print(
                f"  [{finding['severity']:<6}] {finding['dimension']}: {finding['title']}"
            )
        task = out["task"]
        usage = task["usage"]
        print(
            f"\nstatus={task['status']}  agents={usage['agents']}  "
            f"tokens={usage['tokens']}  journal={self.store_dir}/{task['runId']}.journal.jsonl"
        )
        return out

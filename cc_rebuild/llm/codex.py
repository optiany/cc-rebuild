"""OpenAI Codex CLI (`codex exec`) headless mode adapter (`codex` / `codex-headless`).

Invokes `codex exec --json --ephemeral --skip-git-repo-check --color never ... -`
feeding the prompt via stdin (avoiding OS argv length limits) and reading the
final message from `-o <tmp_file>` + token usage from JSONL stdout events.

Supported tool modes (`tool_mode`):
  - `emulated` (default): Runs with `--sandbox read-only` and
    `--output-schema <tmp_schema_file>` so Codex outputs structured JSON tool
    calls for cc-rebuild's Harness loop without directly mutating the workspace.
  - `native`: Runs with `--sandbox <native_sandbox>` (default `workspace-write`)
    and delegates execution directly to Codex inside `workdir`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from .base import LLMProvider
from .headless_base import (
    EMULATED_TOOL_RESPONSE_SCHEMA,
    ProcessRunner,
    default_process_runner,
    parse_emulated_tool_response,
    render_headless_prompt,
)
from .types import (
    HeadlessCLIError,
    LLMRequest,
    LLMResponse,
    TextBlock,
    Usage,
)


def _parse_codex_jsonl(stdout: str) -> tuple[str, Usage, list[dict[str, Any]]]:
    """Extract fallback assistant message and token usage from `codex exec --json` JSONL."""
    events: list[dict[str, Any]] = []
    last_text = ""
    input_tokens = 0
    output_tokens = 0

    for line in stdout.splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        events.append(event)

        # Codex emits `turn.completed` with `usage: {input_tokens, output_tokens}`
        usage = event.get("usage")
        if isinstance(usage, dict):
            input_tokens += int(usage.get("input_tokens") or 0)
            output_tokens += int(usage.get("output_tokens") or 0)

        # Codex emits `item.completed` with `item: {type: "agent_message", text: ...}`
        item = event.get("item")
        if isinstance(item, dict) and item.get("type") in (
            "agent_message",
            "message",
        ):
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                last_text = text.strip()
        elif isinstance(event.get("last_message"), str):
            last_text = event["last_message"].strip()

    return last_text, Usage(input_tokens=input_tokens, output_tokens=output_tokens), events


class CodexHeadlessProvider(LLMProvider):
    name = "codex"

    def __init__(
        self,
        binary: str = "codex",
        workdir: Path | None = None,
        tool_mode: str = "emulated",
        native_sandbox: str = "workspace-write",
        timeout: float = 300.0,
        runner: ProcessRunner | None = None,
    ):
        self.binary = binary
        self.workdir = (workdir or Path.cwd()).resolve()
        self.tool_mode = (tool_mode or "emulated").strip().lower()
        self.native_sandbox = native_sandbox
        self.timeout = timeout
        self._runner = runner or default_process_runner

    def build_command(
        self,
        request: LLMRequest,
        *,
        output_file: Path,
        schema_file: Path | None,
        emulate_tools: bool,
    ) -> list[str]:
        sandbox = (
            self.native_sandbox
            if (request.tools and self.tool_mode == "native")
            else "read-only"
        )
        cmd = [
            self.binary,
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--color",
            "never",
            "-C",
            str(self.workdir),
            "--sandbox",
            sandbox,
            "-o",
            str(output_file),
        ]
        if request.model and request.model not in ("default", "auto", "codex"):
            cmd.extend(["-m", request.model])
        if schema_file is not None:
            cmd.extend(["--output-schema", str(schema_file)])
        # `-` tells `codex exec` to read the prompt from stdin.
        cmd.append("-")
        return cmd

    def complete(self, request: LLMRequest) -> LLMResponse:
        emulate_tools = bool(request.tools) and self.tool_mode != "native"
        prompt = render_headless_prompt(request, emulate_tools=emulate_tools)

        schema_payload: dict[str, Any] | None = None
        if emulate_tools:
            schema_payload = EMULATED_TOOL_RESPONSE_SCHEMA
        elif request.json_schema is not None:
            schema_payload = request.json_schema

        with tempfile.TemporaryDirectory(prefix="cc_rebuild_codex_") as tmpdir:
            tmp_path = Path(tmpdir)
            out_file = tmp_path / "last_message.txt"
            schema_file: Path | None = None
            if schema_payload is not None:
                schema_file = tmp_path / "output_schema.json"
                schema_file.write_text(
                    json.dumps(schema_payload, ensure_ascii=True, indent=2),
                    encoding="utf-8",
                )

            argv = self.build_command(
                request,
                output_file=out_file,
                schema_file=schema_file,
                emulate_tools=emulate_tools,
            )
            proc = self._runner(argv, prompt, self.workdir, self.timeout)

            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).strip()[:600]
                raise HeadlessCLIError(
                    f"[codex] exited with status {proc.returncode}: {detail}",
                    status_code=proc.returncode,
                )

            jsonl_text, usage, events = _parse_codex_jsonl(proc.stdout)
            file_text = (
                out_file.read_text(encoding="utf-8", errors="replace").strip()
                if out_file.exists()
                else ""
            )
            final_text = file_text or jsonl_text or proc.stdout.strip()

        model_name = request.model or "codex"
        if emulate_tools:
            return parse_emulated_tool_response(
                final_text, usage=usage, model=model_name, raw=events
            )
        return LLMResponse(
            content=[TextBlock(text=final_text)] if final_text else [],
            stop_reason="end_turn",
            usage=usage,
            model=model_name,
            raw=events,
        )

    def describe(self) -> str:
        return f"codex-headless (bin={self.binary}, mode={self.tool_mode})"

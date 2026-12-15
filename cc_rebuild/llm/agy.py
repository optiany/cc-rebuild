"""Antigravity CLI (`agy`) headless mode adapter (`agy` / `agy-headless`).

Invokes `agy -p --output-format json --disable-slash-commands ...` as a
non-interactive backend for cc-rebuild.

Supported tool modes (`tool_mode`):
  - `emulated` (default): Runs `agy -p --mode plan --json-schema <envelope>`
    so `agy` never mutates files directly and emits canonical tool calls for
    cc-rebuild's Harness loop (hooks, permissions, teams, MCP, workflows, goals).
  - `native`: Delegates tool-bearing turns directly to `agy -p --mode <native_mode>`
    inside `workdir`, returning the final response text as `end_turn`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import LLMProvider
from .headless_base import (
    EMULATED_TOOL_RESPONSE_SCHEMA,
    ProcessRunner,
    default_process_runner,
    extract_json_object,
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


def _extract_agy_output(stdout: str) -> tuple[str, Usage, Any]:
    """Parse `agy -p --output-format json` stdout into (text, Usage, raw)."""
    raw = extract_json_object(stdout)
    if raw is None:
        return stdout.strip(), Usage(), stdout

    # Support the common JSON envelope shapes produced by `agy --output-format json`.
    text = ""
    for key in ("result", "text", "response", "output", "message"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            text = val
            break
        if isinstance(val, dict):
            nested = val.get("text") or val.get("content")
            if isinstance(nested, str) and nested.strip():
                text = nested
                break
    if not text and isinstance(raw.get("content"), list):
        parts = [
            str(item.get("text", ""))
            for item in raw["content"]
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        text = "\n".join(p for p in parts if p)
    if not text:
        # If the CLI returned the structured schema payload directly at top level.
        text = json.dumps(raw, ensure_ascii=False)

    usage_obj = raw.get("usage") or raw.get("stats") or {}
    if isinstance(usage_obj, dict):
        usage = Usage(
            input_tokens=int(
                usage_obj.get("input_tokens")
                or usage_obj.get("prompt_tokens")
                or 0
            ),
            output_tokens=int(
                usage_obj.get("output_tokens")
                or usage_obj.get("completion_tokens")
                or 0
            ),
        )
    else:
        usage = Usage()
    return text.strip(), usage, raw


class AgyHeadlessProvider(LLMProvider):
    name = "agy"

    def __init__(
        self,
        binary: str = "agy",
        workdir: Path | None = None,
        tool_mode: str = "emulated",
        native_mode: str = "accept-edits",
        effort: str | None = None,
        timeout: float = 300.0,
        dangerously_skip_permissions: bool = False,
        runner: ProcessRunner | None = None,
    ):
        self.binary = binary
        self.workdir = (workdir or Path.cwd()).resolve()
        self.tool_mode = (tool_mode or "emulated").strip().lower()
        self.native_mode = native_mode
        self.effort = effort
        self.timeout = timeout
        self.dangerously_skip_permissions = dangerously_skip_permissions
        self._runner = runner or default_process_runner

    def build_command(
        self,
        request: LLMRequest,
        prompt: str,
        *,
        emulate_tools: bool,
    ) -> list[str]:
        cmd = [
            self.binary,
            "-p",
            "--output-format",
            "json",
            "--disable-slash-commands",
        ]
        if request.model and request.model not in ("default", "auto", "agy"):
            cmd.extend(["--model", request.model])
        if self.effort:
            cmd.extend(["--effort", self.effort])
        if self.timeout > 0:
            cmd.extend(["--print-timeout", f"{int(self.timeout)}s"])

        if emulate_tools:
            cmd.extend(["--mode", "plan"])
            cmd.extend(
                [
                    "--json-schema",
                    json.dumps(EMULATED_TOOL_RESPONSE_SCHEMA, separators=(",", ":")),
                ]
            )
        elif request.tools and self.tool_mode == "native":
            cmd.extend(["--mode", self.native_mode])
            if self.dangerously_skip_permissions:
                cmd.append("--dangerously-skip-permissions")
        else:
            cmd.extend(["--mode", "plan"])
            if request.json_schema is not None:
                cmd.extend(
                    [
                        "--json-schema",
                        json.dumps(request.json_schema, separators=(",", ":")),
                    ]
                )

        cmd.append(prompt)
        return cmd

    def complete(self, request: LLMRequest) -> LLMResponse:
        emulate_tools = bool(request.tools) and self.tool_mode != "native"
        prompt = render_headless_prompt(request, emulate_tools=emulate_tools)
        argv = self.build_command(request, prompt, emulate_tools=emulate_tools)
        proc = self._runner(argv, None, self.workdir, self.timeout)

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[:600]
            raise HeadlessCLIError(
                f"[agy] exited with status {proc.returncode}: {detail}",
                status_code=proc.returncode,
            )

        text, usage, raw = _extract_agy_output(proc.stdout)
        model_name = request.model or "agy"
        if emulate_tools:
            return parse_emulated_tool_response(
                text, usage=usage, model=model_name, raw=raw
            )
        return LLMResponse(
            content=[TextBlock(text=text)] if text else [],
            stop_reason="end_turn",
            usage=usage,
            model=model_name,
            raw=raw,
        )

    def describe(self) -> str:
        return f"agy-headless (bin={self.binary}, mode={self.tool_mode})"

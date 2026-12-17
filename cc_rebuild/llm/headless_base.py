"""Shared prompt rendering, JSON-envelope tool emulation, and subprocess runner
for headless CLI agent providers (`agy` and `codex`).

Why two tool modes?
-------------------
Headless CLI agents (`agy -p`, `codex exec`) can be integrated into an Agent
Harness in two fundamentally different ways:

1. `emulated` (default, full Harness control):
   The CLI runs in read-only / plan mode with a strict JSON output schema.
   It acts as a pure reasoning backend and emits structured `tool_calls[]`
   targeting cc-rebuild's tool pool. cc-rebuild executes hooks, permissions,
   tasks, teams, MCP, workflows, and Goal Loop identically across all providers.

2. `native` (delegated headless agent):
   When tools are requested, cc-rebuild delegates execution directly to the
   headless CLI (`agy --mode accept-edits` / `codex exec --sandbox workspace-write`)
   inside `workdir`, returning the CLI agent's final summary as an `end_turn`
   response (ideal when pairing native CLI execution with s17 Goal Loop or
   s16 Workflow steps).
"""

from __future__ import annotations

import json
import secrets
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import is_prompt_too_long
from .types import (
    OverloadedError,
    PromptTooLongError,
    RateLimitError,
    ContentBlock,
    HeadlessCLIError,
    LLMRequest,
    LLMResponse,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)

# Strict JSON Schema compatible with both `agy --json-schema` and
# `codex exec --output-schema` (OpenAI Structured Outputs requires
# `additionalProperties: false` on every object, so arbitrary tool inputs
# are carried inside a JSON-encoded `arguments_json` string).
EMULATED_TOOL_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {
            "type": "string",
            "description": "Assistant text shown to the user (empty string if only calling tools).",
        },
        "tool_calls": {
            "type": "array",
            "description": "Zero or more host tools to invoke next.",
            "items": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Exact tool name from the available tools catalog.",
                    },
                    "arguments_json": {
                        "type": "string",
                        "description": "JSON-encoded object matching the tool's input_schema.",
                    },
                },
                "required": ["name", "arguments_json"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["text", "tool_calls"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class ProcessResult:
    """无头命令的输出与退出状态，统一转换为模型层错误。"""

    returncode: int
    stdout: str
    stderr: str

    def check(self, provider: str) -> None:
        """让两个 CLI 共享错误分类，主循环只需处理标准异常。"""
        if self.returncode == 0:
            return
        detail = (self.stderr or self.stdout).strip()[:600]
        message = f"[{provider}] exited with status {self.returncode}: {detail}"
        if is_prompt_too_long(detail):
            raise PromptTooLongError(message)
        if "429" in detail:
            raise RateLimitError(message)
        if "529" in detail or "overloaded" in detail.lower():
            raise OverloadedError(message)
        raise HeadlessCLIError(message, status_code=self.returncode)


def run_process(
    argv: list[str],
    stdin_text: str | None,
    cwd: Path,
    timeout: float,
) -> ProcessResult:
    """执行无头命令并收集退出码和输出。"""
    try:
        completed = subprocess.run(
            argv,
            input=stdin_text,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise HeadlessCLIError(
            f"Headless CLI binary not found: {argv[0]!r}. "
            "Ensure it is installed and on PATH."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise HeadlessCLIError(
            f"Headless CLI timed out after {timeout}s: {' '.join(argv[:4])}"
        ) from exc
    except OSError as exc:
        raise HeadlessCLIError(
            f"Failed to launch headless CLI {argv[0]!r}: {exc}"
        ) from exc

    return ProcessResult(
        returncode=completed.returncode,
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
    )


def _render_block(block: ContentBlock) -> str:
    if isinstance(block, TextBlock):
        return block.text
    if isinstance(block, ToolUseBlock):
        return (
            f"[tool_use id={block.id} name={block.name} "
            f"input={json.dumps(block.input, ensure_ascii=False)}]"
        )
    if isinstance(block, ToolResultBlock):
        err = " error=true" if block.is_error else ""
        return f"[tool_result tool_use_id={block.tool_use_id}{err}]\n{block.content}"
    # Provider-specific thinking blocks must stay out of CLI prompts.
    return ""


def render_headless_prompt(
    request: LLMRequest,
    *,
    emulate_tools: bool,
) -> str:
    """Serialize a canonical LLMRequest into a single headless CLI prompt."""
    sections: list[str] = []

    if request.system:
        sections.append(f"<system_instructions>\n{request.system}\n</system_instructions>")

    if emulate_tools and request.tools:
        tool_catalog = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in request.tools
        ]
        sections.append(
            "<host_tool_protocol>\n"
            "You are acting strictly as the reasoning engine for an external Agent Harness.\n"
            "DO NOT run local shell commands or edit files directly yourself.\n"
            "Instead, return ONLY a JSON object with keys `text` (string) and `tool_calls` (array).\n"
            "Each item in `tool_calls` must have `name` (exact tool name) and `arguments_json` "
            "(a JSON-encoded object matching that tool's input_schema).\n"
            "If no tool call is needed, set `tool_calls` to [] and put your final reply in `text`.\n\n"
            "Available host tools:\n"
            f"{json.dumps(tool_catalog, ensure_ascii=False, indent=2)}\n"
            "</host_tool_protocol>"
        )
    elif request.json_schema is not None:
        sections.append(
            "<output_schema>\n"
            "Return ONLY a valid JSON object matching this schema:\n"
            f"{json.dumps(request.json_schema, ensure_ascii=True, sort_keys=True)}\n"
            "</output_schema>"
        )

    transcript_lines: list[str] = []
    for msg in request.messages:
        if isinstance(msg.content, str):
            rendered = msg.content
        else:
            rendered = "\n".join(_render_block(b) for b in msg.content)
        transcript_lines.append(f"### {msg.role.upper()}\n{rendered}")

    sections.append(
        "<conversation>\n" + "\n\n".join(transcript_lines) + "\n</conversation>"
    )
    sections.append("Produce the next assistant response now.")
    return "\n\n".join(sections)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from raw or markdown-fenced text."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch != "{":
            continue
        try:
            value, _ = decoder.raw_decode(stripped[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def parse_emulated_tool_response(
    raw_text: str,
    *,
    usage: Usage,
    model: str,
    raw: Any = None,
) -> LLMResponse:
    """Parse an emulated JSON envelope into canonical TextBlock + ToolUseBlock list."""
    envelope = extract_json_object(raw_text)
    if envelope is None or (
        "text" not in envelope and "tool_calls" not in envelope
    ):
        # Graceful degradation: treat raw output as plain assistant text.
        return LLMResponse(
            content=[TextBlock(text=raw_text.strip())] if raw_text.strip() else [],
            stop_reason="end_turn",
            usage=usage,
            model=model,
            raw=raw,
        )

    blocks: list[ContentBlock] = []
    text = str(envelope.get("text") or "").strip()
    if text:
        blocks.append(TextBlock(text=text))

    raw_calls = envelope.get("tool_calls") or []
    if isinstance(raw_calls, list):
        for entry in raw_calls:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or "").strip()
            if not name:
                continue
            # Accept both strict `arguments_json` (str) and flexible `input` (dict).
            tool_input: dict[str, Any] = {}
            if isinstance(entry.get("input"), dict):
                tool_input = entry["input"]
            elif isinstance(entry.get("arguments_json"), str):
                raw_args = entry["arguments_json"].strip()
                if raw_args:
                    try:
                        parsed = json.loads(raw_args)
                        if isinstance(parsed, dict):
                            tool_input = parsed
                    except json.JSONDecodeError:
                        tool_input = {"_raw_arguments": raw_args}
            elif isinstance(entry.get("arguments"), dict):
                tool_input = entry["arguments"]
            call_id = str(entry.get("id") or f"cli_{secrets.token_hex(6)}")
            blocks.append(ToolUseBlock(id=call_id, name=name, input=tool_input))

    has_calls = any(isinstance(b, ToolUseBlock) for b in blocks)
    return LLMResponse(
        content=blocks,
        stop_reason="tool_use" if has_calls else "end_turn",
        usage=usage,
        model=model,
        raw=raw,
    )

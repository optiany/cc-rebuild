"""Tests for the decoupled LLM protocol layer and all 5 provider adapters
(anthropic, openai, deepseek, agy headless, codex headless) + factory + HTTP errors.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from cc_rebuild.config import RuntimeConfig
from cc_rebuild.llm import (
    AgyHeadlessProvider,
    AnthropicProvider,
    CodexHeadlessProvider,
    DeepSeekProvider,
    LLMRequest,
    Message,
    OpenAIProvider,
    OverloadedError,
    PromptTooLongError,
    ProviderAuthError,
    RateLimitError,
    TextBlock,
    ToolDefinition,
    ToolResultBlock,
    ToolUseBlock,
    create_provider,
)
from cc_rebuild.llm.base import classify_http_error
from cc_rebuild.llm.headless_base import ProcessResult


SAMPLE_TOOL = ToolDefinition(
    name="read_file",
    description="Read a file",
    input_schema={
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
)


class TestLLMProviderAdapters(unittest.TestCase):
    def test_http_error_classification(self) -> None:
        self.assertIsInstance(classify_http_error(401, "bad key", "anthropic"), ProviderAuthError)
        self.assertIsInstance(classify_http_error(429, "slow down", "openai"), RateLimitError)
        self.assertIsInstance(classify_http_error(529, "overloaded", "anthropic"), OverloadedError)
        self.assertIsInstance(
            classify_http_error(400, "prompt is too long: 210000 tokens", "anthropic"),
            PromptTooLongError,
        )
        self.assertIsInstance(
            classify_http_error(400, "context_length_exceeded", "openai"),
            PromptTooLongError,
        )

    def test_anthropic_adapter_roundtrip(self) -> None:
        captured: dict = {}

        def fake_transport(url, headers, payload, *, provider, timeout):
            captured["url"] = url
            captured["headers"] = headers
            captured["payload"] = payload
            return {
                "model": "claude-opus-5-5",
                "stop_reason": "tool_use",
                "content": [
                    {"type": "text", "text": "Reading README."},
                    {
                        "type": "tool_use",
                        "id": "toolu_01",
                        "name": "read_file",
                        "input": {"path": "README.md"},
                    },
                ],
                "usage": {"input_tokens": 120, "output_tokens": 45},
            }

        provider = AnthropicProvider(
            api_key="sk-ant-test",
            base_url="https://api.anthropic.com",
            transport=fake_transport,
        )
        req = LLMRequest(
            model="claude-opus-5-5",
            system="You are helpful.",
            messages=[Message.user("Check README")],
            tools=[SAMPLE_TOOL],
            max_tokens=1024,
        )
        resp = provider.complete(req)

        self.assertEqual(captured["url"], "https://api.anthropic.com/v1/messages")
        self.assertEqual(captured["headers"]["x-api-key"], "sk-ant-test")
        self.assertEqual(captured["payload"]["tools"][0]["name"], "read_file")
        self.assertEqual(resp.stop_reason, "tool_use")
        self.assertTrue(resp.has_tool_use)
        self.assertEqual(resp.text, "Reading README.")
        self.assertEqual(resp.tool_uses[0].name, "read_file")
        self.assertEqual(resp.tool_uses[0].input, {"path": "README.md"})
        self.assertEqual(resp.usage.total_tokens, 165)

    def test_openai_adapter_tool_results_and_trailing_notification(self) -> None:
        captured: dict = {}

        def fake_transport(url, headers, payload, *, provider, timeout):
            captured["url"] = url
            captured["headers"] = headers
            captured["payload"] = payload
            return {
                "model": "gpt-6.3-astra",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "Checking file",
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path": "a.py"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20},
            }

        provider = OpenAIProvider(api_key="sk-oai-test", transport=fake_transport)
        messages = [
            Message.user("Inspect"),
            Message.assistant(
                [
                    TextBlock("Calling tool"),
                    ToolUseBlock(id="call_1", name="read_file", input={"path": "x.py"}),
                ]
            ),
            # Combined tool_result + background <task_notification> text block
            Message.user(
                [
                    ToolResultBlock(tool_use_id="call_1", content="file contents"),
                    TextBlock("<task_notification>bg_0001 done</task_notification>"),
                ]
            ),
        ]
        resp = provider.complete(
            LLMRequest(
                model="gpt-6.3-astra",
                system="Sys prompt",
                messages=messages,
                tools=[SAMPLE_TOOL],
            )
        )

        self.assertEqual(captured["url"], "https://api.openai.com/v1/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer sk-oai-test")
        wire_msgs = captured["payload"]["messages"]
        self.assertEqual([m["role"] for m in wire_msgs], ["system", "user", "assistant", "tool", "user"])
        self.assertEqual(wire_msgs[3]["tool_call_id"], "call_1")
        self.assertIn("task_notification", wire_msgs[4]["content"])
        self.assertEqual(resp.stop_reason, "tool_use")
        self.assertEqual(resp.tool_uses[0].id, "call_abc")
        self.assertEqual(resp.tool_uses[0].input, {"path": "a.py"})
        self.assertEqual(resp.usage.total_tokens, 100)

    def test_deepseek_preserves_all_reasoning_with_tools(self) -> None:
        captured: dict = {}

        def fake_transport(url, headers, payload, *, provider, timeout):
            captured["url"] = url
            captured["payload"] = payload
            return {
                "model": "deepseek-v4-pro",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Done.",
                            "reasoning_content": "step-by-step thought",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 30},
            }

        provider = DeepSeekProvider(api_key="sk-ds-test", transport=fake_transport)
        messages = [
            Message.user("Turn 1"),
            Message.assistant([TextBlock("Resp 1")], reasoning_content="old thought"),
            Message.user("Turn 2"),
            Message.assistant(
                [ToolUseBlock(id="c1", name="read_file", input={"path": "a.py"})],
                reasoning_content="active thought",
            ),
            Message.user([ToolResultBlock(tool_use_id="c1", content="ok")]),
        ]
        resp = provider.complete(
            LLMRequest(
                model="deepseek-v4-pro",
                messages=messages,
                tools=[SAMPLE_TOOL],
                temperature=0.7,
            )
        )
        self.assertEqual(captured["url"], "https://api.deepseek.com/chat/completions")
        # Temperature must be stripped for strict reasoner models
        self.assertNotIn("temperature", captured["payload"])
        wire_msgs = captured["payload"]["messages"]
        self.assertEqual(wire_msgs[1]["reasoning_content"], "old thought")
        self.assertEqual(wire_msgs[3].get("reasoning_content"), "active thought")
        self.assertEqual(resp.reasoning_content, "step-by-step thought")
        self.assertEqual(resp.text, "Done.")

    def test_agy_headless_emulated_and_native_modes(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(argv, stdin_text, cwd, timeout):
            calls.append(argv)
            if "--json-schema" in argv:
                inner = json.dumps(
                    {
                        "text": "Let me read it.",
                        "tool_calls": [
                            {
                                "name": "read_file",
                                "arguments_json": '{"path": "pyproject.toml"}',
                            }
                        ],
                    }
                )
                stdout = json.dumps(
                    {
                        "result": inner,
                        "usage": {"input_tokens": 200, "output_tokens": 60},
                    }
                )
            else:
                stdout = json.dumps({"result": "Native agy completed edits."})
            return ProcessResult(returncode=0, stdout=stdout, stderr="")

        emulated = AgyHeadlessProvider(
            binary="agy", workdir=Path("/tmp"), tool_mode="emulated", effort="medium", runner=fake_runner
        )
        resp = emulated.complete(
            LLMRequest(
                model="gemini-4-neon-medium",
                system="Sys",
                messages=[Message.user("Read pyproject")],
                tools=[SAMPLE_TOOL],
            )
        )
        self.assertIn("-p", calls[0])
        self.assertIn("--mode", calls[0])
        self.assertEqual(calls[0][calls[0].index("--mode") + 1], "plan")
        self.assertIn("--json-schema", calls[0])
        self.assertEqual(resp.stop_reason, "tool_use")
        self.assertEqual(resp.tool_uses[0].name, "read_file")
        self.assertEqual(resp.tool_uses[0].input, {"path": "pyproject.toml"})
        self.assertEqual(resp.usage.total_tokens, 260)

        native = AgyHeadlessProvider(
            binary="agy", workdir=Path("/tmp"), tool_mode="native", native_mode="accept-edits", runner=fake_runner
        )
        resp_native = native.complete(
            LLMRequest(
                model="default",
                messages=[Message.user("Fix bug")],
                tools=[SAMPLE_TOOL],
            )
        )
        self.assertEqual(calls[1][calls[1].index("--mode") + 1], "accept-edits")
        self.assertNotIn("--json-schema", calls[1])
        self.assertEqual(resp_native.stop_reason, "end_turn")
        self.assertEqual(resp_native.text, "Native agy completed edits.")

    def test_codex_headless_emulated_reads_output_file_and_jsonl_usage(self) -> None:
        captured: dict = {}

        def fake_runner(argv, stdin_text, cwd, timeout):
            captured["argv"] = argv
            captured["stdin"] = stdin_text
            # Write the -o output file just like real `codex exec`
            out_path = Path(argv[argv.index("-o") + 1])
            out_path.write_text(
                json.dumps(
                    {
                        "text": "Inspecting file via codex.",
                        "tool_calls": [
                            {
                                "name": "read_file",
                                "arguments_json": '{"path": "README.md"}',
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            # Verify --output-schema file exists during execution
            schema_path = Path(argv[argv.index("--output-schema") + 1])
            captured["schema"] = json.loads(schema_path.read_text(encoding="utf-8"))
            jsonl = "\n".join(
                [
                    json.dumps({"type": "thread.started", "thread_id": "t1"}),
                    json.dumps(
                        {
                            "type": "turn.completed",
                            "usage": {"input_tokens": 150, "output_tokens": 40},
                        }
                    ),
                ]
            )
            return ProcessResult(returncode=0, stdout=jsonl, stderr="")

        provider = CodexHeadlessProvider(
            binary="codex", workdir=Path("/tmp"), tool_mode="emulated", runner=fake_runner
        )
        resp = provider.complete(
            LLMRequest(
                model="gpt-6.3-astra",
                system="Coding agent",
                messages=[Message.user("Check README")],
                tools=[SAMPLE_TOOL],
            )
        )
        self.assertEqual(captured["argv"][:3], ["codex", "exec", "--json"])
        self.assertEqual(captured["argv"][-1], "-")
        self.assertEqual(
            captured["argv"][captured["argv"].index("--sandbox") + 1], "read-only"
        )
        self.assertIn("read_file", captured["stdin"])
        self.assertIn("tool_calls", captured["schema"]["properties"])
        self.assertEqual(resp.stop_reason, "tool_use")
        self.assertEqual(resp.tool_uses[0].name, "read_file")
        self.assertEqual(resp.tool_uses[0].input, {"path": "README.md"})
        self.assertEqual(resp.usage.total_tokens, 190)

    @patch.dict("os.environ", clear=True)
    def test_default_provider(self) -> None:
        for config in (RuntimeConfig(Path.cwd()), RuntimeConfig.from_env(load_env=False)):
            self.assertEqual(config.provider, "deepseek")
            self.assertEqual(config.model, "deepseek-flash")
            provider = create_provider(config.provider)
            self.assertIsInstance(provider, DeepSeekProvider)
            self.assertEqual(provider.protocol, "openai")

    def test_factory_aliases(self) -> None:
        for name in ("anthropic", "openai"):
            self.assertEqual(create_provider(name, env={}).name, name)
        self.assertIsInstance(create_provider("anthropic", env={}), AnthropicProvider)
        self.assertIsInstance(create_provider("openai", env={}), OpenAIProvider)
        self.assertIsInstance(create_provider("deepseek", env={}), DeepSeekProvider)
        self.assertIsInstance(create_provider("ds", env={}), DeepSeekProvider)
        self.assertIsInstance(create_provider("agy", env={}), AgyHeadlessProvider)
        self.assertIsInstance(create_provider("codex", env={}), CodexHeadlessProvider)


if __name__ == "__main__":
    unittest.main()

"""Offline checks for provider selection, request formats and retry behavior."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cc_rebuild.cli import build_parser
from cc_rebuild.config import RuntimeConfig
from cc_rebuild.harness import AgentHarness
from cc_rebuild.llm import (
    AnthropicProvider, LLMError, LLMRequest, LLMResponse, Message,
    OpenAIProvider, OverloadedError, ProviderAuthError,
    TextBlock, ToolDefinition, ToolResultBlock, ToolUseBlock, create_provider,
)
from cc_rebuild.llm.headless_base import render_headless_prompt
from cc_rebuild.recovery import RecoveryState, call_with_retry


class ProviderConfigTest(unittest.TestCase):
    """使用独立工作区验证配置优先级、会话共享和请求行为。"""

    def setUp(self):
        """隔离开发者本地的 .env。"""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("cc_rebuild.config.PACKAGE_ROOT", self.root))

    def config(self, *args):
        """按实际 CLI 解析选项并构造配置。"""
        options = vars(build_parser().parse_args(["--workdir", str(self.root), *args]))
        options.pop("args")
        return RuntimeConfig.from_env(options.pop("workdir"), options)

    @patch.dict("os.environ", clear=True)
    def test_source_precedence(self):
        """同名选项按 CLI、系统、工作区、仓库、内置默认的顺序取值。"""
        work = self.root / "example"
        work.mkdir()
        (self.root / ".env").write_text("MAX_TURNS=80\nMODEL_ID=repo\nCONTEXT_LIMIT=9000\n")
        (work / ".env").write_text("MAX_TURNS=60\nMODEL_ID=local\n")
        self.assertEqual(self.config().max_turns, 80)
        local = self.config("--workdir", str(work))
        self.assertEqual((local.model, local.max_turns, local.context_limit), ("local", 60, 9000))
        self.assertNotIn("MODEL_ID", os.environ)
        with patch.dict("os.environ", MAX_TURNS="40"):
            self.assertEqual(self.config("--workdir", str(work)).max_turns, 40)
            cfg = self.config("--workdir", str(work), "--max-turns", "0", "--no-confirm")
            self.assertIsNone(cfg.max_turns)
            self.assertFalse(cfg.interactive_permissions)
        self.assertTrue(local.interactive_permissions)
        self.assertEqual(self.config().model, "repo")

    @patch.dict("os.environ", {}, clear=True)
    def test_max_turns_default_and_overrides(self):
        self.assertEqual(RuntimeConfig(Path.cwd()).max_turns, 100)
        self.assertEqual(self.config().max_turns, 100)
        with patch.dict("os.environ", MAX_TURNS="50"):
            self.assertEqual(self.config().max_turns, 50)
            self.assertEqual(self.config("--max-turns", "10").max_turns, 10)
        with patch.dict("os.environ", MAX_TURNS="0"):
            self.assertIsNone(self.config().max_turns)

    def test_provider_defaults(self):
        for name, model in {
            "deepseek": "deepseek-flash",
            "anthropic": "claude-opus-5-5",
            "openai": "gpt-6.3-astra",
            "agy": "gemini-4-neon-medium",
            "codex": "gpt-6.3-astra",
            "mock": "mock-model",
        }.items():
            with self.subTest(name=name):
                self.assertEqual(RuntimeConfig(Path.cwd(), provider=name).model, model)

    @patch.dict("os.environ", {
        "LLM_PROVIDER": "ds", "MODEL_ID": "custom", "FALLBACK_MODEL_ID": "backup"
    }, clear=True)
    def test_provider_override_scopes_model_and_fallback(self):
        same = self.config("-p", "deepseek")
        self.assertEqual((same.model, same.fallback_model), ("custom", "backup"))
        other = self.config("-p", "openai")
        self.assertEqual((other.model, other.fallback_model), ("gpt-6.3-astra", None))
        explicit = self.config("-p", "openai", "-m", "other")
        self.assertEqual(explicit.model, "other")

    def test_goal_evaluator_and_session_switch(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = RuntimeConfig(Path(root), provider="mock", fallback_model="backup",
                                goal_evaluator_provider="anthropic")
            harness = AgentHarness(cfg)
            harness.submit("/provider openai")
            self.assertEqual(harness.session.model, "gpt-6.3-astra")
            for subsystem in (harness.memory, harness.compactor, harness.subagent,
                              harness.teams, harness.workflows):
                self.assertIs(subsystem.session, harness.session)
            self.assertIsNone(harness.session.fallback_model)
            self.assertEqual(harness.goal.evaluator.session.model, "claude-opus-5-5")
            self.assertEqual(harness.goal.evaluator.session.provider.name, "anthropic")

    def test_default_goal_shares_session(self):
        """只覆盖评估模型时，服务切换仍跟随主会话。"""
        harness = AgentHarness(RuntimeConfig(self.root, provider="mock", goal_evaluator_model="judge"))
        harness.submit("/provider mock worker")
        self.assertIs(harness.goal.evaluator.session, harness.session)
        harness.submit("/goal check")
        self.assertEqual([r.model for r in harness.session.provider.requests[:2]], ["worker", "judge"])

    def test_registered_tool_round_trip(self):
        """仅通过配置启动，新增工具仍可被模型发现并调用。"""
        with tempfile.TemporaryDirectory() as root:
            harness = AgentHarness(RuntimeConfig(Path(root), provider="mock"))
            tool = ToolDefinition("double", "Double a number", {"type": "object"})
            harness.tool_pool.register(tool, lambda value: str(value * 2))
            harness.session.provider.push(LLMResponse(
                [ToolUseBlock("call-1", "double", {"value": 21})], stop_reason="tool_use",
            ))
            harness.session.provider.push(LLMResponse([TextBlock("done")]))
            result = harness.submit("double 21")
            self.assertEqual(result.text, "done")
            self.assertIn(tool, harness.session.provider.requests[0].tools)
            self.assertIn("double", harness.session.provider.requests[0].system)
            self.assertEqual(harness.messages[2].tool_results()[0].content, "42")

    def test_memory_recall_once_per_turn(self):
        """结束回合后仅提取记忆，不再为已结束的请求做召回。"""
        with tempfile.TemporaryDirectory() as root:
            harness = AgentHarness(RuntimeConfig(Path(root), provider="mock"))
            harness.memory.write_record("style", "user", "language", "Use Chinese")
            harness.submit("what language?")
            prompts = [req.messages[0].text() for req in harness.session.provider.requests]
            self.assertEqual(sum(p.startswith("Select memory records") for p in prompts), 1)
            self.assertEqual(len(prompts), 3)  # 召回、主请求、提取

    def test_retry_changes_request_model(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = RuntimeConfig(Path(root), provider="mock", max_retries=2, base_delay_ms=0)
            harness = AgentHarness(cfg)
            mock = harness.session.provider
            mock.push(OverloadedError("503"))
            mock.push(OverloadedError("503"))
            mock.push(LLMResponse([TextBlock("ok")]))
            harness._call_llm([], RecoveryState("first", "backup"), 2048)
            self.assertEqual([r.model for r in mock.requests], ["first", "first", "backup"])

    def test_no_retry_still_attempts_request(self):
        with self.assertRaises(OverloadedError):
            call_with_retry(lambda: self.fail_overload(), RecoveryState("first", None), RuntimeConfig(self.root, max_retries=0))

    @staticmethod
    def fail_overload():
        raise OverloadedError("503")

    def test_deepseek_does_not_reuse_openai_key(self):
        for protocol in ("openai", "anthropic"):
            with patch.dict("os.environ", {
                "OPENAI_API_KEY": "unrelated", "DEEPSEEK_PROTOCOL": protocol,
            }, clear=True):
                provider = create_provider("deepseek", RuntimeConfig(self.root))
            self.assertFalse(provider.api_key)
            with self.assertRaises(ProviderAuthError):
                provider.complete(LLMRequest("deepseek-flash", [Message.user("hi")], max_tokens=1024))

    def test_truncated_or_malformed_tool_calls_are_not_executable(self):
        call = {"id": "x", "function": {"name": "read", "arguments": '{"path":'}}
        choice = {"finish_reason": "length", "message": {"tool_calls": [call]}}
        response = OpenAIProvider.parse_response({"choices": [choice]})
        self.assertEqual(response.stop_reason, "max_tokens")
        self.assertFalse(response.has_tool_use)
        choice["finish_reason"] = "tool_calls"
        with self.assertRaises(LLMError):
            OpenAIProvider.parse_response({"choices": [choice]})
        data = {"content": [{"type": "tool_use", "name": "read", "id": "x", "input": []}]}
        with self.assertRaises(LLMError):
            AnthropicProvider.parse_response(data)
        data["stop_reason"] = "max_tokens"
        self.assertFalse(AnthropicProvider.parse_response(data).has_tool_use)

    def test_deepseek_invalid_settings(self):
        for key in ("DEEPSEEK_PROTOCOL", "DEEPSEEK_THINKING"):
            with patch.dict("os.environ", {key: "typo"}, clear=True), self.assertRaisesRegex(ValueError, key):
                create_provider("deepseek", RuntimeConfig(self.root))

    def test_thinking_modes_and_openai_payload(self):
        messages = [Message.assistant("answer", reasoning_content="private"), Message.user("hi")]
        request = LLMRequest("deepseek-flash", messages, max_tokens=1024, temperature=0.5)
        payload = create_provider("deepseek", RuntimeConfig(self.root, env={})).build_payload(request)
        self.assertEqual(payload["thinking"], {"type": "enabled"})
        self.assertNotIn("reasoning_content", payload["messages"][0])
        request.tools = [ToolDefinition("read", "Read", {"type": "object"})]
        payload = create_provider("deepseek", RuntimeConfig(self.root, env={})).build_payload(request)
        self.assertEqual(payload["messages"][0]["reasoning_content"], "private")
        payload = create_provider("deepseek", RuntimeConfig(self.root, env={"DEEPSEEK_THINKING": "disabled"})).build_payload(request)
        self.assertNotIn("reasoning_content", payload["messages"][0])
        self.assertEqual(payload["temperature"], 0.5)
        request.model = "gpt-6.3-astra"
        payload = create_provider("openai", RuntimeConfig(self.root, env={})).build_payload(request)
        self.assertEqual(payload["max_completion_tokens"], request.max_tokens)
        self.assertNotIn("temperature", payload)
        self.assertNotIn("max_tokens", payload)
        self.assertNotIn("private", str(payload))

    def test_messages_signed_blocks_round_trip_and_isolation(self):
        content = [
            {"type": "thinking", "thinking": "", "signature": "opaque-value"},
            {"type": "text", "text": "checking"},
            {"type": "tool_use", "id": "t", "name": "read", "input": {}},
        ]
        calls = []

        def transport(url, headers, payload, **kwargs):
            calls.append((url, headers, payload))
            return {"content": content, "stop_reason": "tool_use"}

        self.enterContext(patch("cc_rebuild.llm.anthropic.http_post_json", transport))
        cfg = RuntimeConfig(self.root, env={
            "DEEPSEEK_API_KEY": "key", "DEEPSEEK_PROTOCOL": "anthropic",
            "DEEPSEEK_BASE_URL": "https://api.deepseek.com", "ANTHROPIC_AUTH_TOKEN": "token",
        })
        deepseek = create_provider("deepseek", cfg)
        claude = create_provider("anthropic", cfg)
        for provider, model, other in [
            (deepseek, "deepseek-flash", claude), (claude, "claude-opus-5-5", deepseek)
        ]:
            req = LLMRequest(model, [Message.user("hi")], max_tokens=1024, temperature=0.5)
            response = provider.complete(req)
            msg = Message.from_dict(response.to_assistant_message().to_dict())
            req.messages.extend([msg, Message.user([ToolResultBlock("t", "ok")])])
            self.assertEqual(provider.build_payload(req)["messages"][1]["content"], content)
            self.assertNotIn("temperature", calls[-1][2])
            self.assertNotIn("opaque-value", str(other.build_payload(req)))
            self.assertNotIn("opaque-value", str(msg.to_dict(include_reasoning=False)))
            self.assertNotIn("opaque-value", render_headless_prompt(req, emulate_tools=False))
        self.assertEqual(calls[0][0], "https://api.deepseek.com/anthropic/v1/messages")
        self.assertEqual(calls[0][1]["x-api-key"], "key")
        self.assertEqual(calls[0][2]["thinking"], {"type": "enabled"})
        self.assertEqual(calls[1][1]["Authorization"], "Bearer token")
        self.assertNotIn("x-api-key", calls[1][1])

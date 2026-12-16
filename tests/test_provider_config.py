"""Offline checks for provider selection, request formats and retry behavior."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cc_rebuild.config import RuntimeConfig
from cc_rebuild.harness import AgentHarness
from cc_rebuild.llm import (
    AnthropicProvider, DeepSeekProvider, LLMError, LLMRequest, LLMResponse, Message,
    MockLLMProvider, OpenAIProvider, OverloadedError, ProviderAuthError,
    TextBlock, ToolDefinition, ToolResultBlock, create_provider,
)
from cc_rebuild.llm.headless_base import render_headless_prompt
from cc_rebuild.recovery import RecoveryState, call_with_retry


class ProviderConfigTest(unittest.TestCase):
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
        same = RuntimeConfig.from_env(load_env=False, provider="deepseek")
        self.assertEqual((same.model, same.fallback_model), ("custom", "backup"))
        other = RuntimeConfig.from_env(load_env=False, provider="openai")
        self.assertEqual((other.model, other.fallback_model), ("gpt-6.3-astra", None))
        explicit = RuntimeConfig.from_env(load_env=False, provider="openai", model="other")
        self.assertEqual(explicit.model, "other")

    def test_goal_evaluator_and_session_switch(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = RuntimeConfig(Path(root), provider="mock", fallback_model="backup",
                                goal_evaluator_provider="anthropic")
            harness = AgentHarness(cfg)
            harness.switch_provider("openai")
            self.assertEqual(harness.model, "gpt-6.3-astra")
            self.assertIsNone(cfg.fallback_model)
            self.assertEqual(harness.goal.evaluator.model, "claude-opus-5-5")
            self.assertEqual(harness.goal.evaluator.provider.name, "anthropic")

    def test_retry_changes_request_model(self):
        mock = MockLLMProvider([
            OverloadedError("503"), OverloadedError("503"), LLMResponse([TextBlock("ok")])
        ])
        with tempfile.TemporaryDirectory() as root:
            cfg = RuntimeConfig(Path(root), provider="mock", max_retries=2, base_delay_ms=0)
            harness = AgentHarness(cfg, provider=mock, enable_memory=False)
            harness._call_llm([], RecoveryState("first", "backup"), 2048)
            self.assertEqual([r.model for r in mock.requests], ["first", "first", "backup"])

    def test_no_retry_still_attempts_request(self):
        with self.assertRaises(OverloadedError):
            call_with_retry(lambda: self.fail_overload(), RecoveryState("first"), max_retries=0)

    @staticmethod
    def fail_overload():
        raise OverloadedError("503")

    def test_deepseek_does_not_reuse_openai_key(self):
        for protocol in ("openai", "anthropic"):
            provider = create_provider("deepseek", env={
                "OPENAI_API_KEY": "unrelated", "DEEPSEEK_PROTOCOL": protocol,
            })
            self.assertFalse(provider.api_key)
            with self.assertRaises(ProviderAuthError):
                provider.complete(LLMRequest("deepseek-flash", [Message.user("hi")]))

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
            with self.assertRaisesRegex(ValueError, key):
                create_provider("deepseek", env={key: "typo"})

    def test_thinking_modes_and_openai_payload(self):
        messages = [Message.assistant("answer", reasoning_content="private"), Message.user("hi")]
        request = LLMRequest("deepseek-flash", messages, temperature=0.5)
        payload = DeepSeekProvider().build_payload(request)
        self.assertEqual(payload["thinking"], {"type": "enabled"})
        self.assertNotIn("reasoning_content", payload["messages"][0])
        request.tools = [ToolDefinition("read", "Read", {"type": "object"})]
        payload = DeepSeekProvider().build_payload(request)
        self.assertEqual(payload["messages"][0]["reasoning_content"], "private")
        payload = DeepSeekProvider(thinking="disabled").build_payload(request)
        self.assertNotIn("reasoning_content", payload["messages"][0])
        self.assertEqual(payload["temperature"], 0.5)
        request.model = "gpt-6.3-astra"
        payload = OpenAIProvider().build_payload(request)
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

        deepseek = DeepSeekProvider("key", protocol="anthropic", transport=transport,
                                    base_url="https://api.deepseek.com")
        claude = AnthropicProvider(auth_token="token", transport=transport)
        for provider, model, other in [
            (deepseek, "deepseek-flash", claude), (claude, "claude-opus-5-5", deepseek)
        ]:
            req = LLMRequest(model, [Message.user("hi")], temperature=0.5)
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

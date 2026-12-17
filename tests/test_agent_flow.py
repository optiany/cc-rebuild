"""从启动参数到工具回填的离线验证，使用临时目录和内置 Mock。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cc_rebuild.config import RuntimeConfig
from cc_rebuild.harness import AgentHarness
from cc_rebuild.llm import LLMResponse, TextBlock, ToolUseBlock


class AgentFlowTest(unittest.TestCase):
    """检查主会话、子任务和工具池的职责边界。"""

    def setUp(self):
        """每个测试使用空工作区和独立模型会话。"""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.agent = AgentHarness(RuntimeConfig(self.root, provider="mock", env={}))
        self.mock = self.agent.session.provider

    def test_roles_and_tool_results(self):
        """同轮写入再读取，下一轮看到原始调用 ID 和实际工具结果。"""
        tools, handlers = self.agent.tool_pool.assemble(self.agent.mcp)
        self.assertEqual(len(tools), 27)
        self.assertEqual({t.name for t in tools}, set(handlers))
        self.assertEqual(set(self.agent.subagent.handlers), {
            "bash", "read_file", "write_file", "edit_file", "glob",
        })
        self.mock.push(LLMResponse([
            ToolUseBlock("w", "write_file", {"path": "a.txt", "content": "hello"}),
            ToolUseBlock("r", "read_file", {"path": "a.txt"}),
        ], stop_reason="tool_use"))
        self.mock.push(LLMResponse([TextBlock("done")]))
        self.assertEqual(self.agent.submit("write and read").text, "done")
        results = self.agent.messages[2].tool_results()
        self.assertEqual([r.tool_use_id for r in results], ["w", "r"])
        self.assertEqual(results[1].content, "hello")

    def test_discovery_refreshes_both_prompt_and_tools(self):
        """连接 MCP 后，模型看到的提示词和请求中的工具来自同一轮组装。"""
        self.mock.push(LLMResponse(
            [ToolUseBlock("1", "connect_mcp", {"name": "docs"})], stop_reason="tool_use",
        ))
        self.mock.push(LLMResponse([TextBlock("connected")]))
        self.agent.submit("connect docs")
        before, after = self.mock.requests[:2]
        name = "mcp__docs__search"
        self.assertNotIn(name, before.system)
        self.assertIn(name, after.system)
        self.assertIn(name, {t.name for t in after.tools})

    def test_foreground_bash_and_permission_hook(self):
        """前台命令需经权限确认，调度选项不会传给命令实现。"""
        self.mock.push(LLMResponse([
            ToolUseBlock("1", "bash", {"command": "echo allowed", "run_in_background": False}),
            ToolUseBlock("2", "bash", {"command": "echo denied"}),
        ], stop_reason="tool_use"))
        self.mock.push(LLMResponse([TextBlock("done")]))
        with patch("builtins.input", side_effect=["y", "n"]):
            self.agent.submit("run")
        allowed, denied = self.agent.messages[2].tool_results()
        self.assertIn("allowed", allowed.content)
        self.assertTrue(denied.is_error)
        self.assertEqual(denied.content, "Permission denied by user")

    def test_commands_do_not_send_model_requests(self):
        """控制命令修改当前会话，保留原始启动配置。"""
        self.assertEqual(self.agent.submit("/provider mock new-model").status, "switched")
        self.assertIn("new-model", self.agent.submit("/status").text)
        self.assertEqual(self.agent.config.model, "mock-model")
        self.assertEqual(self.agent.session.provider.requests, [])
        self.assertEqual(self.agent.messages, [])

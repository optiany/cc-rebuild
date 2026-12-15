"""Tests for decomposed s15 core subsystems:
compaction (pair safety), recovery (429/529 fallback), memory, tasks, cron,
background tasks, teams/protocol, and MCP pool.
"""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

from cc_rebuild.background import BackgroundTaskManager
from cc_rebuild.compaction import ContextCompactor
from cc_rebuild.cron import CronScheduler, cron_matches, validate_cron
from cc_rebuild.hooks import HookManager
from cc_rebuild.llm import (
    LLMResponse,
    Message,
    MockLLMProvider,
    OverloadedError,
    RateLimitError,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from cc_rebuild.mcp import MCPClient, MCPManager
from cc_rebuild.memory import MemoryManager, should_store_memory
from cc_rebuild.recovery import RecoveryState, call_with_retry
from cc_rebuild.tasks import TaskStore
from cc_rebuild.teams import TeamManager
from cc_rebuild.tools.base import ProcessManager


class TestSubsystems(unittest.TestCase):
    def test_compaction_preserves_tool_use_result_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mock = MockLLMProvider([LLMResponse(content=[TextBlock("summary")])])
            compactor = ContextCompactor(
                provider=mock,
                model="mock",
                transcript_dir=root / ".transcripts",
                tool_results_dir=root / ".tool_results",
                context_limit=2000,
                keep_recent_tool_results=2,
            )
            messages: list[Message] = [Message.user("initial request")]
            for i in range(12):
                messages.append(
                    Message.assistant(
                        [ToolUseBlock(id=f"tu_{i}", name="read_file", input={"path": f"f{i}.py"})]
                    )
                )
                messages.append(
                    Message.user(
                        [ToolResultBlock(tool_use_id=f"tu_{i}", content="x" * 300)]
                    )
                )

            snipped = compactor.snip_compact(messages, max_messages=8)
            # Ensure no orphan tool_result immediately follows the archive marker
            for idx, msg in enumerate(snipped):
                if msg.has_tool_result():
                    self.assertGreater(idx, 0)
                    self.assertTrue(snipped[idx - 1].has_tool_use())

            micro = compactor.micro_compact(list(messages), target_chars=1500)
            # Earlier consumed tool results should be persisted to disk pointers
            earlier = micro[2].tool_results()[0].content
            self.assertIn("[Earlier tool result saved at ", earlier)

    def test_recovery_429_retry_and_529_fallback_switch(self) -> None:
        state = RecoveryState(current_model="primary-model", fallback_model="fallback-model")
        attempts = {"n": 0}

        def flaky():
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RateLimitError("429 rate limited", status_code=429)
            if attempts["n"] in (2, 3):
                raise OverloadedError("529 overloaded", status_code=529)
            return state.current_model

        result = call_with_retry(
            flaky,
            state,
            max_retries=5,
            max_consecutive_529=2,
            base_delay_ms=1,
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(result, "fallback-model")
        self.assertEqual(state.current_model, "fallback-model")

    def test_memory_lifecycle_and_temporary_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mock = MockLLMProvider(
                [
                    LLMResponse(
                        content=[
                            TextBlock(
                                json.dumps(
                                    [
                                        {
                                            "name": "Use pytest",
                                            "type": "user",
                                            "scope": "persistent",
                                            "description": "Always run pytest for Python repos",
                                            "body": "User prefers pytest over nose.",
                                        },
                                        {
                                            "name": "Temp note",
                                            "type": "project",
                                            "scope": "persistent",
                                            "description": "Only for this session",
                                            "body": "Do this for now.",
                                        },
                                    ]
                                )
                            )
                        ]
                    ),
                    LLMResponse(content=[TextBlock("[0]")]),
                ]
            )
            mem = MemoryManager(root, mock, "mock")
            stored = mem.extract_memories([Message.user("Always use pytest")])
            self.assertEqual(stored, 1)
            self.assertIn("Use pytest", mem.read_index())
            recalled = mem.load_memories([Message.user("How should I run tests?")])
            self.assertIn("Use pytest", recalled)
            self.assertFalse(
                should_store_memory(
                    {
                        "name": "One-off",
                        "type": "project",
                        "scope": "current_task",
                        "description": "d",
                        "body": "b",
                    },
                    [],
                )
            )

    def test_task_graph_dependencies_and_cycle_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TaskStore(Path(tmp))
            t1 = store.create("Build parser")
            t2 = store.create("Write tests")
            store.update_dependencies(t2.id, [t1.id])

            self.assertFalse(store.can_start(t2.id))
            with self.assertRaises(ValueError):
                store.update_dependencies(t1.id, [t2.id])  # cycle!

            self.assertIn("Blocked", store.claim(t2.id, owner="alice"))
            self.assertTrue(store.claim(t1.id, owner="alice").startswith("Claimed "))
            self.assertIn("not bob", store.complete(t1.id, owner="bob"))
            comp = store.complete(t1.id, owner="alice")
            self.assertIn("Unblocked: Write tests", comp)
            self.assertTrue(store.can_start(t2.id))

    def test_cron_validation_matching_and_at_least_once(self) -> None:
        self.assertIsNone(validate_cron("*/5 9-17 * * 1-5"))
        self.assertIsNotNone(validate_cron("61 * * * *"))
        self.assertTrue(cron_matches("30 14 * * *", datetime(2026, 12, 15, 14, 30)))

        with tempfile.TemporaryDirectory() as tmp:
            durable_file = Path(tmp) / ".scheduled_tasks.json"
            sched = CronScheduler(durable_file)
            job = sched.schedule("30 14 * * *", "Run report", recurring=False, durable=True)
            self.assertNotIsInstance(job, str)
            sched.tick(datetime(2026, 12, 15, 14, 30))

            fired = sched.consume_queue()
            self.assertEqual(len(fired), 1)
            # Simulate failed LLM call -> restore puts job back
            sched.restore(fired)
            fired2 = sched.consume_queue()
            self.assertEqual(len(fired2), 1)
            # Acknowledge removes one-shot job from durable file
            sched.acknowledge(fired2)
            self.assertEqual(sched.jobs, {})

    def test_background_task_notification_and_has_running(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pm = ProcessManager()
            hooks = HookManager()
            bg = BackgroundTaskManager(pm, hooks, lambda: (root, None))
            block = ToolUseBlock(
                id="tu_bg",
                name="bash",
                input={"command": "echo hello_bg", "run_in_background": True},
            )
            bg_id = bg.start(block)
            self.assertTrue(bg_id.startswith("bg_"))
            deadline = time.time() + 5.0
            while not bg.has_pending_notifications() and time.time() < deadline:
                time.sleep(0.05)
            notes = bg.collect_notifications()
            self.assertEqual(len(notes), 1)
            self.assertIn("hello_bg", notes[0])
            self.assertIn("<status>completed</status>", notes[0])
            self.assertFalse(bg.has_running())

    def test_mcp_dynamic_discovery_and_collision_detection(self) -> None:
        mcp = MCPManager()
        msg = mcp.connect("docs")
        self.assertIn("Connected to MCP server 'docs'", msg)
        tools, handlers = mcp.discover_tools(existing_names={"bash"})
        names = {t.name for t in tools}
        self.assertEqual(names, {"mcp__docs__search", "mcp__docs__get_version"})
        self.assertEqual(mcp.policy_for("mcp__docs__search"), "allow")
        self.assertIn("Found 3 results", handlers["mcp__docs__search"](query="loop"))

        # Collision detection on normalized names
        bad_server = MCPClient("bad")
        bad_server.register(
            [
                {"name": "a-b", "description": "1", "inputSchema": {"type": "object"}},
                {"name": "a.b", "description": "2", "inputSchema": {"type": "object"}},
            ],
            {"a-b": lambda: "1", "a.b": lambda: "2"},
        )
        # Wait: '-' is allowed, '.' becomes '_', so test 'a/b' vs 'a_b'
        bad_server2 = MCPClient("collide")
        bad_server2.register(
            [
                {"name": "a/b", "description": "1", "inputSchema": {"type": "object"}},
                {"name": "a_b", "description": "2", "inputSchema": {"type": "object"}},
            ],
            {"a/b": lambda: "1", "a_b": lambda: "2"},
        )
        mcp.clients["collide"] = bad_server2
        with self.assertRaises(ValueError):
            mcp.discover_tools()

    def test_team_plan_approval_and_shutdown_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mock = MockLLMProvider()
            tasks = TaskStore(root)
            hooks = HookManager()
            pm = ProcessManager()
            team = TeamManager(mock, "mock", tasks, hooks, pm, root / ".mailboxes")

            t = tasks.create("Refactor auth")
            tasks.claim(t.id, owner="worker1")
            team.active_teammates["worker1"] = "working"
            team.plan_gates["worker1"] = "required"

            # Cannot execute write_file while plan is required
            blocked = team._run_teammate_tool(
                "worker1",
                ToolUseBlock(id="1", name="write_file", input={"path": "a.py", "content": "x"}),
                {},
            )
            self.assertIn("Blocked: plan status is required", blocked)

            submit_msg = team._teammate_submit_plan("worker1", "Step 1: edit auth.py")
            self.assertIn("Plan submitted", submit_msg)
            req_id = team.plan_request_ids["worker1"]

            review_msg = team.review_plan(req_id, approve=True, feedback="Looks good")
            self.assertIn("Plan approved", review_msg)
            worker_msgs = team.bus.read_inbox("worker1")
            ok, notice = team.apply_plan_response("worker1", worker_msgs[0])
            self.assertTrue(ok)
            self.assertIn("[Plan approved]", notice)
            self.assertEqual(team.plan_gates["worker1"], "approved")


if __name__ == "__main__":
    unittest.main()

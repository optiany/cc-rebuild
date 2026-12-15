"""Integration tests for s16 Workflow Runtime, s17 Goal Loop, and the unified
AgentHarness (including Workflow + Goal Loop + provider hot-switching).
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from cc_rebuild.config import RuntimeConfig
from cc_rebuild.goal import GoalController, PromptGoalEvaluator
from cc_rebuild.harness import AgentHarness
from cc_rebuild.llm import (
    LLMResponse,
    MockLLMProvider,
    TextBlock,
    ToolUseBlock,
    Usage,
)
from cc_rebuild.workflow import (
    DEMO_CHANGES,
    MockAgentRunner,
    WorkflowInputError,
    WorkflowRuntime,
)


class TestWorkflowAndGoalIntegration(unittest.TestCase):
    def test_s16_workflow_journal_and_resume_hits_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = WorkflowRuntime(
                store_dir=Path(tmp) / ".workflows",
                runner_factory=MockAgentRunner,
            )
            out1 = asyncio.run(
                runtime.run_workflow(
                    "review-changes",
                    args={"budget": None, "changes": DEMO_CHANGES},
                )
            )
            self.assertEqual(out1["task"]["status"], "completed")
            self.assertGreater(out1["task"]["usage"]["agents"], 0)
            run_id = out1["task"]["runId"]

            # Resuming the same run should replay every agent() from journal cache
            out2 = asyncio.run(
                runtime.run_workflow(
                    "review-changes",
                    args={"budget": None, "changes": DEMO_CHANGES},
                    resume_from_run_id=run_id,
                )
            )
            self.assertEqual(out2["task"]["status"], "completed")
            self.assertEqual(out2["task"]["usage"]["agents"], 0)
            self.assertEqual(out2["task"]["usage"]["tokens"], 0)
            self.assertEqual(out1["result"], out2["result"])

    def test_s16_workflow_budget_and_nesting_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = WorkflowRuntime(
                store_dir=Path(tmp) / ".workflows",
                runner_factory=MockAgentRunner,
            )

            async def nested_l2(ctx, args):
                return await ctx.workflow("level1", args)

            async def nested_l1(ctx, args):
                return await ctx.workflow("level2", args)

            runtime.register({"name": "level1", "description": "L1"}, nested_l1)
            runtime.register({"name": "level2", "description": "L2"}, nested_l2)

            out = asyncio.run(runtime.run_workflow("level1", args={}))
            self.assertEqual(out["task"]["status"], "failed")
            self.assertIn("one level only", out["result"]["error"])

            # Budget cap
            out_budget = asyncio.run(
                runtime.run_workflow(
                    "review-changes",
                    args={"budget": 1, "changes": DEMO_CHANGES},
                )
            )
            self.assertEqual(out_budget["task"]["status"], "failed")
            self.assertIn("budget exceeded", out_budget["result"]["error"])

    def test_s17_goal_loop_blocks_until_evidence_then_achieves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker_provider = MockLLMProvider(
                [
                    # Turn 1: worker stops early without running tests
                    LLMResponse(
                        content=[TextBlock("I think everything looks fine.")],
                        stop_reason="end_turn",
                        usage=Usage(50, 20),
                    ),
                    # Turn 2: after Goal Gate blocks, worker runs bash verification
                    LLMResponse(
                        content=[
                            ToolUseBlock(
                                id="tu_1",
                                name="bash",
                                input={"command": "echo 'ALL TESTS PASSED'"},
                            )
                        ],
                        stop_reason="tool_use",
                        usage=Usage(60, 25),
                    ),
                    # Turn 3: worker reports concrete evidence
                    LLMResponse(
                        content=[TextBlock("Ran verification: ALL TESTS PASSED (exit 0).")],
                        stop_reason="end_turn",
                        usage=Usage(70, 20),
                    ),
                ]
            )
            eval_provider = MockLLMProvider(
                [
                    # Evaluation 1: reject unverified claim
                    LLMResponse(
                        content=[
                            TextBlock(
                                json.dumps(
                                    {
                                        "ok": False,
                                        "reason": "No verification command output in conversation yet.",
                                        "impossible": False,
                                    }
                                )
                            )
                        ]
                    ),
                    # Evaluation 2: accept concrete evidence
                    LLMResponse(
                        content=[
                            TextBlock(
                                json.dumps(
                                    {
                                        "ok": True,
                                        "reason": "Observed ALL TESTS PASSED with exit 0.",
                                        "impossible": False,
                                    }
                                )
                            )
                        ]
                    ),
                ]
            )

            cfg = RuntimeConfig(
                workdir=root,
                provider="mock",
                model="mock-worker",
                interactive_permissions=False,
            )
            harness = AgentHarness(
                cfg,
                provider=worker_provider,
                goal_evaluator=PromptGoalEvaluator(eval_provider, "mock-eval"),
                enable_memory=False,
            )

            res = harness.submit("/goal Verify echo command prints ALL TESTS PASSED")
            self.assertEqual(res.status, "achieved")
            self.assertIn("ALL TESTS PASSED", res.text)
            self.assertIsNone(harness.goal.active)
            self.assertEqual(len(eval_provider.requests), 2)
            # Goal status slash command shows achieved summary
            status_res = harness.submit("/goal")
            self.assertIn("Goal achieved:", status_res.text)

    def test_s17_goal_defers_while_background_running_and_restores_events(self) -> None:
        eval_provider = MockLLMProvider([])
        controller = GoalController(
            evaluator=PromptGoalEvaluator(eval_provider, "mock-eval"),
            block_cap=2,
        )
        controller.set_goal("pytest passes")
        decision = controller.evaluate_after_turn([], background_running=True)
        self.assertEqual(decision.action, "defer")
        self.assertEqual(len(eval_provider.requests), 0)

        # Restore active goal from recorded events
        restored = GoalController.restore(
            PromptGoalEvaluator(eval_provider, "mock-eval"),
            controller.events,
        )
        self.assertIsNotNone(restored.active)
        self.assertEqual(restored.active.condition, "pytest passes")

    def test_unified_harness_invokes_workflow_tool_and_switches_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # First LLM turn calls the `Workflow` tool; second turn summarizes result.
            provider = MockLLMProvider(
                [
                    LLMResponse(
                        content=[
                            ToolUseBlock(
                                id="tu_wf",
                                name="Workflow",
                                input={
                                    "name": "review-changes",
                                    "args": {"changes": DEMO_CHANGES},
                                },
                            )
                        ],
                        stop_reason="tool_use",
                    ),
                    LLMResponse(
                        content=[TextBlock("Workflow review completed cleanly.")],
                        stop_reason="end_turn",
                    ),
                ]
            )
            cfg = RuntimeConfig(
                workdir=root,
                provider="mock",
                model="mock-model",
                interactive_permissions=False,
            )
            harness = AgentHarness(cfg, provider=provider, enable_memory=False)
            # Use deterministic MockAgentRunner inside WorkflowRuntime for this test
            harness.workflows.runner_factory = MockAgentRunner

            res = harness.submit("Run review-changes workflow on SQL snippet")
            self.assertEqual(res.status, "allow")
            self.assertIn("Workflow review completed", res.text)
            # Verify Workflow tool output was fed back into conversation
            tool_result_msg = harness.messages[2]
            payload = json.loads(tool_result_msg.tool_results()[0].content)
            self.assertEqual(payload["task"]["workflowName"], "review-changes")
            self.assertEqual(payload["task"]["status"], "completed")

            # Verify hot-switching providers mid-session works seamlessly
            sw = harness.submit("/provider deepseek deepseek-reasoner")
            self.assertEqual(sw.status, "switched")
            self.assertEqual(harness.provider.name, "deepseek")
            self.assertEqual(harness.model, "deepseek-reasoner")

            sw_agy = harness.submit("/provider agy")
            self.assertEqual(sw_agy.status, "switched")
            self.assertEqual(harness.provider.name, "agy")

            sw_codex = harness.submit("/provider codex")
            self.assertEqual(sw_codex.status, "switched")
            self.assertEqual(harness.provider.name, "codex")


if __name__ == "__main__":
    unittest.main()

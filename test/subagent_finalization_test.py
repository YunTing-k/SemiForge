# -*- coding: utf-8 -*-
"""Timeout finalization must deliver a report without executing further tools.

Run with: python -m unittest test.subagent_finalization_test
No real API calls or training runs are used.
"""
import unittest
from unittest.mock import MagicMock, patch

from openai.types.chat import ChatCompletion

from src.agent.progress import AgentStatus
from src.agent.subagent import SubAgent
from src.context.agent_context import AgentContext


def completion(content=None, tool_calls=None, finish_reason="stop", **extra):
    return ChatCompletion(
        id="test", created=0, model="test", object="chat.completion",
        choices=[{"index": 0, "finish_reason": finish_reason, "message": {
            "role": "assistant", "content": content, "tool_calls": tool_calls, **extra,
        }}],
    )


def tool(name, call_id):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": "{}"}}


class FinalizationTests(unittest.TestCase):
    def setUp(self):
        ctx = AgentContext()
        ctx.session_uuid = "finalization-test"
        ctx.api_configs = {
            "FAST_MODEL_NAME": "test", "FAST_MODEL_TEMPERATURE": 0.3,
            "FAST_MODEL_MAX_TOKENS": 4096, "TIMEOUT_MS": 1000000,
        }
        ctx.agent_configs = {"SUBAGENT_TIMEOUT_S": 1, "SUBAGENT_API_RETRY_COUNT": 2}
        ctx.mcps_configs = {}
        self.agent = SubAgent(ctx, "interpreter", "Write the final report.", "test",
                              max_steps=3, finalize_on_timeout=True)
        self.agent.build_messages()
        self.agent.ctx.tools = [{"type": "function", "function": {
            "name": "bash", "parameters": {"type": "object", "properties": {}},
        }}]
        self.client = MagicMock()
        self.client.with_options.return_value = self.client
        self.agent.ctx.llm_client = self.client
        self.agent.dump = MagicMock()
        self.clock = 0.0
        patcher = patch("src.agent.subagent.time.monotonic", side_effect=lambda: self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.agent._dummy_progress.stop)

    def test_expired_budget_requests_only_final_report(self):
        self.agent.timeout_s = 0
        self.client.chat.completions.create.return_value = completion("## Modeling Status\nUnverified.")
        result = self.agent.run()
        self.assertEqual(self.agent.status, AgentStatus.DONE)
        self.assertIn("Unverified", result)
        self.assertIn("time limit", result)
        request = self.client.chat.completions.create.call_args.kwargs
        self.assertNotIn("tools", request)
        self.assertEqual(request["tool_choice"], "none")
        self.assertLessEqual(request["timeout"], 120)
        self.client.with_options.assert_called_with(max_retries=0)
        self.assertTrue(self.agent.finalization["triggered"])

    @patch("src.agent.subagent.call_tools")
    def test_response_crossing_deadline_cannot_execute_tools(self, dispatch):
        def respond(**kwargs):
            if kwargs.get("tool_choice") == "none":
                return completion("Final report.")
            self.assertLessEqual(kwargs["timeout"], 1)
            self.clock = 2
            return completion(tool_calls=[tool("bash", "a"), tool("read_file", "b")],
                              finish_reason="tool_calls")
        self.client.chat.completions.create.side_effect = respond
        self.agent.run()
        dispatch.assert_not_called()
        rejected = [m for m in self.agent.ctx.messages if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in rejected], ["a", "b"])
        self.assertTrue(all("rejected" in m["content"] for m in rejected))
        self.assertEqual(self.agent.finalization["rejected_tool_calls"], 2)
        self.assertEqual(self.agent.status, AgentStatus.DONE)

    @patch("src.agent.subagent.call_tools")
    def test_deadline_crossed_inside_batch_rejects_remaining_actions(self, dispatch):
        handler = MagicMock()
        def consume_budget(args, ctx):
            self.clock = 2
            return {"status": "ok"}
        handler.side_effect = consume_budget
        self.agent._subagent_tool_names = {"inspect"}
        self.agent._tool_handlers = {"inspect": handler}
        self.agent.max_steps = 1  # Finalization must also work on the last step.
        self.client.chat.completions.create.side_effect = [
            completion(tool_calls=[tool("inspect", "a"), tool("bash", "b")],
                       finish_reason="tool_calls"),
            completion("Report after the completed inspection."),
        ]
        self.agent.run()
        handler.assert_called_once()
        dispatch.assert_not_called()
        self.assertEqual(self.agent.status, AgentStatus.DONE)
        self.assertEqual(self.agent.finalization["rejected_tool_calls"], 1)

    @patch("src.agent.subagent.call_tools")
    def test_provider_ignoring_tool_choice_is_rejected_and_corrected(self, dispatch):
        self.agent.timeout_s = 0
        handler = MagicMock()
        self.agent._subagent_tool_names = {"contribute_knowledge"}
        self.agent._tool_handlers = {"contribute_knowledge": handler}
        self.client.chat.completions.create.side_effect = [
            completion("I will investigate more.", [tool("contribute_knowledge", "a"),
                       tool("bash", "b")], "tool_calls"),
            completion("## Deployment Readiness\nNot verified."),
        ]
        result = self.agent.run()
        handler.assert_not_called()
        dispatch.assert_not_called()
        self.assertNotIn("investigate more", result)
        self.assertEqual(self.agent.finalization["attempts"], 2)
        self.assertEqual(self.agent.finalization["rejected_tool_calls"], 2)

    def test_reasoning_only_and_truncated_output_are_not_reports(self):
        self.agent.timeout_s = 0
        self.client.chat.completions.create.side_effect = [
            completion(reasoning_content="Internal analysis only."),
            completion("An unfinished report", finish_reason="length"),
        ]
        self.assertIsNone(self.agent.run())
        self.assertEqual(self.agent.status, AgentStatus.TIMEOUT)
        self.assertEqual(self.client.chat.completions.create.call_count, 2)
        self.assertIn("complete report", self.agent.error)

    def test_final_report_api_failure_does_not_loop(self):
        self.agent.timeout_s = 0
        self.client.chat.completions.create.side_effect = RuntimeError("Provider unavailable")
        self.assertIsNone(self.agent.run())
        self.client.chat.completions.create.assert_called_once()
        self.assertEqual(self.agent.status, AgentStatus.TIMEOUT)

    def test_analysis_request_timeout_still_enters_finalization(self):
        def respond(**kwargs):
            if kwargs.get("tool_choice") == "none":
                return completion("Report based on already available evidence.")
            self.clock = 2
            raise TimeoutError("Analysis request exhausted its budget")
        self.client.chat.completions.create.side_effect = respond
        self.assertIsNotNone(self.agent.run())
        self.assertEqual(self.agent.status, AgentStatus.DONE)
        self.assertEqual(self.client.chat.completions.create.call_count, 2)

    def test_report_generation_has_its_own_finite_budget(self):
        self.agent.timeout_s = 0
        def respond(**kwargs):
            self.clock = 121
            return completion(tool_calls=[tool("bash", "a")], finish_reason="tool_calls")
        self.client.chat.completions.create.side_effect = respond
        with patch("src.agent.subagent.call_tools") as dispatch:
            self.assertIsNone(self.agent.run())
        dispatch.assert_not_called()
        self.client.chat.completions.create.assert_called_once()
        self.assertEqual(self.agent.status, AgentStatus.TIMEOUT)

    def test_regular_completion_keeps_original_behavior(self):
        self.client.chat.completions.create.return_value = completion("Normal report.")
        self.assertEqual(self.agent.run(), "Normal report.")
        self.assertFalse(self.agent.finalization["triggered"])

    def test_other_agents_keep_timeout_exit(self):
        self.agent.finalize_on_timeout = False
        self.agent.timeout_s = -1
        self.assertIsNone(self.agent.run())
        self.client.chat.completions.create.assert_not_called()
        self.assertEqual(self.agent.status, AgentStatus.TIMEOUT)


if __name__ == "__main__":
    unittest.main()

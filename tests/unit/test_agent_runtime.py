"""Offline tests for the agent run lifecycle."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from src.agent.core import Agent
from src.schemas.llm import LLMResponse, TokenUsage
from src.schemas.agent import AgentStatus
from src.schemas.run import RunStatus
from src.schemas.tools import ToolResult


class AgentRuntimeTests(unittest.TestCase):
    def make_agent(self, response=None, **kwargs):
        caller = Mock()
        caller.call.return_value = response or LLMResponse(
            content="Done",
            finish_reason="stop",
            token_usage=TokenUsage(input_tokens=2, output_tokens=1, total_tokens=3),
        )
        dispatcher = SimpleNamespace(
            tool_registry=SimpleNamespace(list_tools=Mock(return_value=[])),
            execute_many=AsyncMock(return_value=[]),
        )
        return Agent(dispatcher, caller, **kwargs)

    def test_completed_run_preserves_status_at_conversation_limit(self):
        agent = self.make_agent(relative_max_tokens_per_conv=3)
        status, answer, notification = agent.run("Hello")
        run = agent.state.runs[-1]
        self.assertEqual(run.status, RunStatus.COMPLETED)
        self.assertEqual(status, AgentStatus.STOPPED)
        self.assertEqual(answer, "Done")
        self.assertIsNotNone(run.finished_at)
        self.assertIn("Session has reached", notification)

    def test_iteration_limit_ends_run_without_another_request(self):
        response = LLMResponse(
            content='<tool_call>{"name":"example","arguments":{}}</tool_call>',
            finish_reason="stop",
            token_usage=TokenUsage(input_tokens=2, output_tokens=1, total_tokens=3),
        )
        agent = self.make_agent(response, max_iterations=1)
        status, _, _ = agent.run("Hello")
        run = agent.state.runs[-1]
        self.assertEqual(run.status, RunStatus.LIMIT_REACHED)
        self.assertEqual(status, AgentStatus.IDLE)
        self.assertEqual(run.iteration, 1)
        agent.llm_caller.call.assert_called_once()
        self.assertIsNotNone(run.finished_at)

    def test_failure_or_cancel_is_not_overwritten_by_budget(self):
        for error, expected in [(RuntimeError("callback failed"), RunStatus.FAILED),
                                (KeyboardInterrupt(), RunStatus.CANCELED)]:
            with self.subTest(expected=expected):
                agent = self.make_agent(relative_max_tokens_per_conv=3)
                status, _, _ = agent.run("Hello", callback=Mock(side_effect=error))
                run = agent.state.runs[-1]
                self.assertEqual(run.status, expected)
                self.assertEqual(status, AgentStatus.STOPPED)
                self.assertIsNotNone(run.finished_at)

    def test_finally_runs_when_base_exception_propagates(self):
        agent = self.make_agent()
        agent.llm_caller.call.side_effect = SystemExit(1)
        with self.assertRaises(SystemExit):
            agent.run("Hello")
        run = agent.state.runs[-1]
        self.assertEqual(run.status, RunStatus.FAILED)
        self.assertEqual(agent.state.status, AgentStatus.IDLE)
        self.assertIsNotNone(run.finished_at)

    def test_non_stop_response_never_reaches_dispatcher(self):
        for reason, expected in [
            ("length", RunStatus.LIMIT_REACHED),
            ("blocked", RunStatus.FAILED),
            ("error", RunStatus.FAILED),
            ("unknown", RunStatus.FAILED),
        ]:
            with self.subTest(reason=reason):
                response = LLMResponse(
                    content='<tool_call>{"name":"example","arguments":{}}</tool_call>',
                    finish_reason=reason,
                    token_usage=TokenUsage(input_tokens=2, output_tokens=1, total_tokens=3),
                )
                agent = self.make_agent(response)
                status, answer, notification = agent.run("Hello")
                run = agent.state.runs[-1]
                self.assertEqual(run.status, expected)
                self.assertEqual(status, AgentStatus.IDLE)
                self.assertEqual(answer, "")
                self.assertIn(reason, notification)
                self.assertEqual(run.token_usage.total_tokens, 3)
                agent.tool_dispatcher.execute_many.assert_not_called()

    def test_tool_call_preview_is_formatted_once(self):
        response = LLMResponse(
            content='<tool_call>{"name":"example","arguments":{}}</tool_call>',
            finish_reason="stop",
            token_usage=TokenUsage(input_tokens=2, output_tokens=1, total_tokens=3),
        )
        agent = self.make_agent(response, max_iterations=1)

        async def execute_many(calls):
            return [(call, ToolResult(
                call_id=call.id, name=call.name, success=True, output="ok",
            )) for call in calls]

        agent.tool_dispatcher.execute_many.side_effect = execute_many
        _, answer, _ = agent.run("Hello")
        self.assertEqual(answer.lower().count("call example("), 1)
        self.assertEqual(len(agent.state.runs[-1].tool_results), 1)
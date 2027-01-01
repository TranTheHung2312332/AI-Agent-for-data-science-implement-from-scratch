"""Offline tests for the agent run lifecycle."""

import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from src.agent.core import Agent
from src.agent.repository import AgentRepository
from src.agent.parser import parse_llm_text
from src.schemas.llm import FinishReason, LLMResponse, TokenUsage
from src.schemas.agent import AgentRole, AgentState, AgentStatus
from src.schemas.session import Session
from src.schemas.messages import MessageRole
from src.schemas.run import Run, RunStatus
from src.schemas.tools import ToolResult


class RuntimeAgent(Agent):
    """Concrete test harness for the shared core helpers, independent of role modules."""
    def _execute_run(self, agent_state: AgentState, run_state: Run, prompt_input: str, callback) -> str:
        formatted_answer = ""
        while run_state.status == RunStatus.RUNNING:
            if agent_state.token_usage.total_tokens >= self.relative_max_tokens_per_conv:
                run_state.status = RunStatus.LIMIT_REACHED
                break

            if run_state.token_usage.total_tokens >= self.relative_max_tokens_per_run:
                run_state.status = RunStatus.LIMIT_REACHED
                break

            current_iteration = self._start_iteration(run_state)

            response = self._call_llm(
                iteration=current_iteration, agent_state=agent_state,
                run_state=run_state, prompt_input=prompt_input,
            )

            if response.finish_reason != FinishReason.STOP:
                formatted_answer = ""
                run_state.status = (
                    RunStatus.LIMIT_REACHED if response.finish_reason == FinishReason.LENGTH
                    else RunStatus.FAILED
                )
                break

            formatted_answer, warning_text, tool_calls = parse_llm_text(response.content)

            if callback:
                callback(
                    formatted_answer=formatted_answer,
                    warning_text=warning_text,
                    tool_calls=tool_calls,
                    run_state=self._get_run_snapshot(run_state.id),
                )

            tool_calls = tool_calls[:self.max_tool_calls_per_iter]
            self._execute_tools(tool_calls=tool_calls, iteration=current_iteration, run_state=run_state)

            if warning_text:
                self._record_message(run_state, MessageRole.SYSTEM, warning_text, current_iteration)

            if tool_calls or warning_text:
                if current_iteration.number >= self.max_iterations:
                    run_state.status = RunStatus.LIMIT_REACHED
            else:
                run_state.status = RunStatus.COMPLETED

            self._finish_iteration(current_iteration)

        return formatted_answer


class AgentRuntimeTests(unittest.TestCase):
    def make_agent(self, response=None, *, database=":memory:", **kwargs):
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
        repository = AgentRepository(database)
        self.addCleanup(repository.close)
        session = Session(id=uuid4(), created_at=datetime.now(UTC))
        repository.add_session(session)
        state = AgentState(id=uuid4(), session_id=session.id, role=AgentRole.PLANNER, token_usage=TokenUsage())
        repository.add_agent(state)
        agent = RuntimeAgent(
            dispatcher, caller, repository, agent_id=state.id, role=AgentRole.PLANNER, **kwargs
        )
        agent._create_prompt = Mock(return_value="test prompt")
        return agent

    def test_completed_run_preserves_status_at_conversation_limit(self):
        agent = self.make_agent(relative_max_tokens_per_conv=3)
        run, answer = agent.run("Hello")
        self.assertEqual(run.status, RunStatus.COMPLETED)
        self.assertEqual(answer, "Done")
        self.assertIsNotNone(run.finished_at)
        self.assertEqual(agent.repository.get_agent(agent.agent_id).status, AgentStatus.STOPPED)

    def test_iteration_limit_ends_run_without_another_request(self):
        response = LLMResponse(
            content='<tool_call>{"name":"example","arguments":{}}</tool_call>',
            finish_reason="stop",
            token_usage=TokenUsage(input_tokens=2, output_tokens=1, total_tokens=3),
        )
        agent = self.make_agent(response, max_iterations=1)
        run, _ = agent.run("Hello")
        self.assertEqual(run.status, RunStatus.LIMIT_REACHED)
        self.assertEqual(agent.repository.get_agent(agent.agent_id).status, AgentStatus.IDLE)
        self.assertEqual(len(agent.repository.list_iterations(run.id)), 1)
        self.assertEqual(agent.repository.list_iterations(run.id)[0].number, 1)
        agent.llm_caller.call.assert_called_once()
        self.assertIsNotNone(run.finished_at)

    def test_failure_or_cancel_is_not_overwritten_by_budget(self):
        for error, expected in [(RuntimeError("callback failed"), RunStatus.FAILED),
                                (KeyboardInterrupt(), RunStatus.CANCELED)]:
            with self.subTest(expected=expected):
                agent = self.make_agent(relative_max_tokens_per_conv=3)
                run, _ = agent.run("Hello", callback=Mock(side_effect=error))
                self.assertEqual(run.status, expected)
                self.assertEqual(agent.repository.get_agent(agent.agent_id).status, AgentStatus.STOPPED)
                self.assertIsNotNone(run.finished_at)
                self.assertIsNotNone(agent.repository.list_iterations(run.id)[0].finished_at)
                self.assertEqual(agent.repository.get_run(run.id), run)
                self.assertEqual(
                    [(m.role, m.content) for m in agent.repository.list_messages(run.id)],
                    [(MessageRole.USER, "Hello"), (MessageRole.ASSISTANT, "Done")],
                )

    def test_finally_runs_when_base_exception_propagates(self):
        agent = self.make_agent()
        agent.llm_caller.call.side_effect = SystemExit(1)
        with self.assertRaises(SystemExit):
            agent.run("Hello")
        run = agent.repository.list_runs(agent.agent_id)[-1]
        self.assertEqual(run.status, RunStatus.FAILED)
        self.assertEqual(agent.repository.get_agent(agent.agent_id).status, AgentStatus.IDLE)
        self.assertIsNotNone(run.finished_at)
        self.assertIsNotNone(agent.repository.list_iterations(run.id)[0].finished_at)
        self.assertIsNone(agent.repository.list_iterations(run.id)[0].finish_reason)
        persisted = agent.repository.get_run(run.id)
        self.assertEqual(persisted, run)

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
                run, answer = agent.run("Hello")
                self.assertEqual(run.status, expected)
                self.assertEqual(agent.repository.get_agent(agent.agent_id).status, AgentStatus.IDLE)
                self.assertEqual(answer, "")
                iteration = agent.repository.list_iterations(run.id)[0]
                self.assertEqual(iteration.finish_reason, reason)
                self.assertIsNotNone(iteration.finished_at)
                self.assertEqual(
                    [(m.role, m.content) for m in agent.repository.list_iteration_messages(iteration.id)],
                    [(MessageRole.SYSTEM, f"LLM generation ended: {reason}; response was not processed.")],
                )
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
        run, answer = agent.run("Hello")
        self.assertEqual(answer.lower().count("call example("), 1)
        self.assertEqual(len(agent.repository.list_tool_results(agent.repository.list_iterations(run.id)[0].id)), 1)

    def test_completed_iteration_finish_time_is_not_overwritten(self):
        agent = self.make_agent()
        finished_at = []
        original_finish_iteration = agent._finish_iteration

        def finish_iteration(iteration):
            original_finish_iteration(iteration)
            finished_at.append(iteration.finished_at)

        agent._finish_iteration = Mock(side_effect=finish_iteration)
        agent.repository.update_iteration = Mock(wraps=agent.repository.update_iteration)

        run, _ = agent.run("Hello")

        self.assertEqual(run.status, RunStatus.COMPLETED)
        agent._finish_iteration.assert_called_once()
        self.assertEqual(agent.repository.update_iteration.call_count, 2)
        self.assertIsNotNone(finished_at[0])
        self.assertEqual(agent.repository.list_iterations(run.id)[0].finished_at, finished_at[0])
        self.assertEqual(
            agent.repository.get_iteration(agent.repository.list_iterations(run.id)[0].id).finished_at,
            finished_at[0],
        )

    def test_callback_observes_persisted_assistant_message(self):
        agent = self.make_agent()
        observed_messages = []

        def callback(**kwargs):
            run_state = kwargs["run_state"]
            observed_messages.extend(agent.repository.list_messages(run_state.id))

        notify = Mock(side_effect=callback)
        run, answer = agent.run("Hello", callback=notify)

        notify.assert_called_once()
        self.assertEqual(run.status, RunStatus.COMPLETED)
        self.assertEqual(answer, "Done")
        self.assertEqual(
            [(m.role, m.content) for m in observed_messages],
            [(MessageRole.USER, "Hello"), (MessageRole.ASSISTANT, "Done")],
        )

    def test_multiple_iterations_are_persisted_separately(self):
        agent = self.make_agent(max_iterations=3)
        agent.llm_caller.call.side_effect = [
            LLMResponse(
                content='<tool_call>{"name":"example","arguments":{}}</tool_call>',
                finish_reason="stop",
                token_usage=TokenUsage(input_tokens=2, output_tokens=1, total_tokens=3),
            ),
            LLMResponse(
                content="Done",
                finish_reason="stop",
                token_usage=TokenUsage(input_tokens=3, output_tokens=1, total_tokens=4),
            ),
        ]

        async def execute_many(calls):
            return [(call, ToolResult(
                call_id=call.id, name=call.name, success=True, output="ok",
            )) for call in calls]

        agent.tool_dispatcher.execute_many.side_effect = execute_many
        run, answer = agent.run("Hello")
        self.assertEqual(run.status, RunStatus.COMPLETED)
        self.assertEqual(answer, "Done")
        steps = agent.repository.list_iterations(run.id)
        self.assertEqual([step.number for step in steps], [1, 2])
        self.assertEqual([step.token_usage.total_tokens for step in steps], [3, 4])
        self.assertEqual(run.token_usage.total_tokens, 7)
        self.assertEqual(run.agent_id, agent.agent_id)
        self.assertTrue(all(step.run_id == run.id for step in steps))
        self.assertEqual(agent.repository.list_tool_calls(steps[0].id)[0].iteration_id, steps[0].id)
        self.assertEqual(len(agent.repository.list_messages(run.id, include_iterations=False)), 1)
        self.assertEqual(agent.repository.list_messages(run.id, include_iterations=False)[0].role, MessageRole.USER)
        self.assertEqual(len(agent.repository.list_tool_results(steps[0].id)), 1)
        self.assertEqual(agent.repository.list_tool_results(steps[1].id), [])
        self.assertEqual(agent.repository.get_run(run.id), run)
        self.assertEqual(agent.repository.get_agent(agent.agent_id).token_usage.total_tokens, 7)
        self.assertEqual(agent.repository.list_runs(agent.agent_id), [run])

    def test_delegated_instruction_belongs_to_child_run(self):
        planner = self.make_agent()
        parent, _ = planner.run("Plan")
        repository = planner.repository
        state = AgentState(id=uuid4(), session_id=repository.list_sessions()[0].id, role=AgentRole.WORKER, token_usage=TokenUsage())
        repository.add_agent(state)
        worker = RuntimeAgent(planner.tool_dispatcher, planner.llm_caller, repository, agent_id=state.id, role=AgentRole.WORKER)
        worker._create_prompt = Mock(return_value="test worker prompt")
        child, _ = worker.run(
            "Analyze data", parent_run_id=parent.id, acceptance_criteria=["Return counts"]
        )
        self.assertEqual(child.parent_run_id, parent.id)
        self.assertEqual(child.instruction, "Analyze data")
        self.assertEqual(child.acceptance_criteria, ["Return counts"])
        self.assertEqual(repository.list_messages(child.id, include_iterations=False), [])
        self.assertIn("Return counts", worker._create_prompt.call_args.kwargs["user_prompt"])
        self.assertEqual(repository.get_agent(worker.agent_id).role, AgentRole.WORKER)
        self.assertIn("[worker][assistant]: Done", worker._get_run_context(child.id))
        self.assertEqual(repository.list_child_runs(parent.id), [child])

    def test_startup_failure_rolls_back_run_and_agent_status(self):
        agent = self.make_agent()
        agent.repository.add_message = Mock(side_effect=RuntimeError("write failed"))

        with self.assertRaisesRegex(RuntimeError, "write failed"):
            agent.run("Hello")

        self.assertEqual(agent.repository.list_runs(agent.agent_id), [])
        self.assertEqual(agent.repository.get_agent(agent.agent_id).status, AgentStatus.IDLE)
        agent.llm_caller.call.assert_not_called()

    def test_busy_agent_cannot_start_another_run(self):
        agent = self.make_agent()
        state = agent.repository.get_agent(agent.agent_id)
        state.status = AgentStatus.RUNNING
        agent.repository.update_agent(state)

        with self.assertRaisesRegex(RuntimeError, "cannot launch a new run"):
            agent.run("Hello")

        self.assertEqual(agent.repository.list_runs(agent.agent_id), [])
        self.assertEqual(agent.repository.get_agent(agent.agent_id).status, AgentStatus.RUNNING)

    def test_failed_response_checkpoint_does_not_save_partial_usage(self):
        agent = self.make_agent()
        add_message = agent.repository.add_message

        def fail_assistant(message):
            if message.role == MessageRole.ASSISTANT:
                raise RuntimeError("write failed")
            add_message(message)

        agent.repository.add_message = Mock(side_effect=fail_assistant)
        run, _ = agent.run("Hello")

        self.assertEqual(run.status, RunStatus.FAILED)
        self.assertEqual(run.token_usage.total_tokens, 0)
        self.assertEqual(agent.repository.list_iterations(run.id)[0].token_usage.total_tokens, 0)
        self.assertEqual(agent.repository.get_agent(agent.agent_id).token_usage.total_tokens, 0)
        self.assertEqual(agent.repository.get_agent(agent.agent_id).status, AgentStatus.IDLE)
        self.assertEqual([m.role for m in agent.repository.list_messages(run.id)], [MessageRole.USER])

    def test_reopen_database_and_continue_agent_history(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "agents.sqlite3"
            agent = self.make_agent(database=database)
            first_run, _ = agent.run("First request")
            agent_id = agent.agent_id
            agent.repository.close()

            with AgentRepository(database) as repository:
                reopened = RuntimeAgent(
                    agent.tool_dispatcher, agent.llm_caller, repository,
                    role=AgentRole.PLANNER, agent_id=agent_id,
                )
                reopened._create_prompt = Mock(return_value="test prompt")

                second_run, _ = reopened.run("Second request")
                self.assertIn("First request", reopened._create_prompt.call_args.kwargs["history"])
                self.assertEqual(repository.get_agent(agent_id).token_usage.total_tokens, 6)
                self.assertEqual(
                    repository.list_runs(agent_id), [first_run, second_run]
                )
                self.assertFalse(hasattr(reopened, "state"))

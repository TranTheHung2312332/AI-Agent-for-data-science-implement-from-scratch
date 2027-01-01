"""Offline integration tests of the normalized SQLite repository."""

import sqlite3
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from src.agent.repository import AgentRepository
from src.schemas.agent import AgentRole, AgentState, AgentStatus
from src.schemas.iteration import IterationState
from src.schemas.llm import FinishReason, TokenUsage
from src.schemas.messages import Message, MessageRole
from src.schemas.run import RunState, RunStatus
from src.schemas.session import SessionState
from src.schemas.tools import ToolCall, ToolError, ToolErrorCode, ToolResult

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)


def session():
    return SessionState(id=uuid4(), created_at=NOW)


def agent(role):
    return AgentState(id=uuid4(), role=role, token_usage=TokenUsage())


def run(start=NOW, **kwargs):
    return RunState(
        id=uuid4(), status=RunStatus.RUNNING, token_usage=TokenUsage(), started_at=start, **kwargs
    )


def iteration(number=1):
    return IterationState(id=uuid4(), number=number, started_at=NOW)


def message(role=MessageRole.USER, content="Phân tích dữ liệu"):
    return Message(id=uuid4(), role=role, content=content, created_at=NOW)


def delegated_run(planner_run):
    return run(
        parent_run_id=planner_run.id,
        instruction="Analyze the data",
        acceptance_criteria=["Return counts"],
    )


class AgentRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.repo = AgentRepository(":memory:")
        self.addCleanup(self.repo.close)
        self.session = session()
        self.planner = agent(AgentRole.PLANNER)
        self.worker = agent(AgentRole.WORKER)
        self.planner_run = run()
        self.repo.add_session(self.session)
        self.repo.add_agent(self.session.id, self.planner)
        self.repo.add_agent(self.session.id, self.worker)
        self.repo.add_run(self.planner.id, self.planner_run)

    def test_metadata_crud_and_detached_reads(self):
        self.assertEqual(self.repo.get_session(self.session.id), self.session)
        self.assertEqual(self.repo.list_agents(self.session.id), [self.planner, self.worker])
        self.assertEqual(self.repo.get_run(self.planner_run.id), self.planner_run)
        self.planner.status = AgentStatus.RUNNING
        self.planner.token_usage = TokenUsage(input_tokens=5, output_tokens=2, total_tokens=7)
        self.repo.update_agent(self.planner)
        current = self.repo.get_agent(self.planner.id)
        self.assertEqual(current, self.planner)
        current.status = AgentStatus.IDLE
        self.assertEqual(self.repo.get_agent(self.planner.id).status, AgentStatus.RUNNING)
        self.planner_run.status = RunStatus.COMPLETED
        step = iteration()
        self.repo.add_iteration(self.planner_run.id, step)
        self.planner_run.iterations.append(step)
        self.planner_run.finished_at = NOW + timedelta(seconds=1)
        self.repo.update_run(self.planner_run)
        self.assertEqual(self.repo.get_agent(self.planner.id, include_runs=True).runs, [self.planner_run])

    def test_sessions_and_runs_chronological(self):
        later = session()
        later.created_at = NOW + timedelta(microseconds=1)
        self.repo.add_session(later)
        self.assertEqual(self.repo.list_sessions(), [self.session, later])
        later.created_at = NOW - timedelta(seconds=1)
        self.repo.update_session(later)
        self.assertEqual(self.repo.list_sessions(), [later, self.session])
        # Equal seconds with different fractional precision must sort correctly.
        later_run = run(NOW + timedelta(microseconds=1))
        self.repo.add_run(self.planner.id, later_run)
        self.assertEqual(self.repo.list_runs(self.planner.id), [self.planner_run, later_run])
        self.repo.delete_session(later.id)
        self.assertIsNone(self.repo.get_session(later.id))

    def test_message_order_and_crud(self):
        first, second = message(), message(MessageRole.ASSISTANT)
        step = iteration()
        self.repo.add_iteration(self.planner_run.id, step)
        self.repo.add_message(self.planner_run.id, first)
        self.repo.add_message(self.planner_run.id, second, iteration_id=step.id)
        self.assertEqual(self.repo.list_messages(self.planner_run.id), [first, second])
        self.assertEqual(self.repo.list_iteration_messages(step.id), [second])
        second.content = "Đã hoàn thành"
        self.repo.update_message(second)
        self.assertEqual(self.repo.get_message(second.id), second)
        detailed = self.repo.get_run(self.planner_run.id, include_details=True)
        self.assertEqual(detailed.messages, [first])
        self.assertEqual(detailed.iterations[0].messages, [second])
        self.assertEqual(detailed.all_messages, [first, second])
        self.assertEqual(self.repo.get_run(self.planner_run.id).messages, [])
        other_run = run()
        self.repo.add_run(self.worker.id, other_run)
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.add_message(other_run.id, message(), iteration_id=step.id)
        self.repo.delete_message(first.id)
        self.assertEqual(self.repo.list_messages(self.planner_run.id), [second])

    def test_iteration_order_and_crud(self):
        first, second = iteration(1), iteration(2)
        self.repo.add_iteration(self.planner_run.id, second)
        self.repo.add_iteration(self.planner_run.id, first)
        self.assertEqual(self.repo.list_iterations(self.planner_run.id), [first, second])
        first.finish_reason = FinishReason.STOP
        first.provider_finish_reason = "stop"
        first.finished_at = NOW + timedelta(seconds=1)
        first.token_usage = TokenUsage(input_tokens=2, output_tokens=1, total_tokens=3)
        self.repo.update_iteration(first)
        self.assertEqual(self.repo.get_iteration(first.id), first)
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.add_iteration(self.planner_run.id, iteration(1))
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.add_iteration(uuid4(), iteration())
        first.number = 3
        with self.assertRaises(ValueError):
            self.repo.update_iteration(first)
        self.repo.delete_iteration(first.id)
        self.assertIsNone(self.repo.get_iteration(first.id))
        self.assertEqual(self.repo.list_iterations(self.planner_run.id), [second])

    def test_tool_calls_and_results_crud(self):
        step = iteration()
        self.repo.add_iteration(self.planner_run.id, step)
        call = ToolCall(id=uuid4(), name="search", arguments={"q": "tiếng Việt", "tags": [1, True]})
        other = ToolCall(id=uuid4(), name="read", arguments={})
        self.repo.add_tool_call(step.id, call)
        self.repo.add_tool_call(step.id, other)
        call.tries = 2
        self.repo.update_tool_call(call)
        self.assertEqual(self.repo.get_tool_call(call.id), call)
        result = ToolResult(call_id=call.id, name=call.name, success=True, output={"hits": [1, "kết quả"]})
        failure = ToolResult(
            call_id=other.id, name=other.name, success=False,
            error=ToolError(code=ToolErrorCode.TOOL_TIMEOUT, message="timeout", retryable=True),
        )
        self.repo.add_tool_result(result)
        self.repo.add_tool_result(failure)
        self.assertEqual(self.repo.list_tool_calls(step.id), [call, other])
        self.assertEqual(self.repo.list_tool_results(step.id), [result, failure])
        self.assertEqual(self.repo.get_tool_result(other.id), failure)
        replacement = ToolResult(call_id=other.id, name=other.name, success=True, output=[1])
        self.repo.update_tool_result(replacement)
        detailed = self.repo.get_iteration(step.id, include_details=True)
        self.assertEqual(detailed.tool_calls, [call, other])
        self.assertEqual(detailed.tool_results, [result, replacement])
        with self.assertRaises(ValueError):
            self.repo.update_tool_result(ToolResult(call_id=call.id, name="wrong", success=True))
        call.arguments = {"q": "changed"}
        with self.assertRaises(ValueError):
            self.repo.update_tool_call(call)
        self.repo.delete_tool_result(other.id)
        self.assertIsNone(self.repo.get_tool_result(other.id))
        self.repo.delete_tool_call(call.id)
        self.assertIsNone(self.repo.get_tool_result(call.id))

    def test_parent_child_run_relationships(self):
        child = delegated_run(self.planner_run)
        self.repo.add_run(self.worker.id, child)
        self.assertEqual(self.repo.get_run(child.id), child)
        self.assertEqual(self.repo.list_child_runs(self.planner_run.id), [child])
        self.assertEqual(self.repo.list_runs(self.worker.id, parent_run_id=self.planner_run.id), [child])
        child.status = RunStatus.COMPLETED
        self.repo.update_run(child)
        self.assertEqual(self.repo.get_run(child.id).status, RunStatus.COMPLETED)
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.delete_run(self.planner_run.id)
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.delete_agent(self.worker.id)
        other_session = session()
        other_worker = agent(AgentRole.WORKER)
        self.repo.add_session(other_session)
        self.repo.add_agent(other_session.id, other_worker)
        with self.assertRaises(ValueError):
            self.repo.add_run(other_worker.id, delegated_run(self.planner_run))
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.add_run(self.worker.id, run(parent_run_id=uuid4(), instruction="test"))
        child.parent_run_id = None
        with self.assertRaises(ValueError):
            self.repo.update_run(child)
        self.repo.delete_run(child.id)
        self.assertIsNone(self.repo.get_run(child.id))

    def test_foreign_keys_and_explicit_run_deletion(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.add_agent(uuid4(), agent(AgentRole.WORKER))
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.add_message(uuid4(), message())
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.delete_session(self.session.id)
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.delete_agent(self.planner.id)
        stored_message = message()
        call = ToolCall(id=uuid4(), name="search", arguments={})
        step = iteration()
        self.repo.add_iteration(self.planner_run.id, step)
        self.repo.add_message(self.planner_run.id, stored_message, iteration_id=step.id)
        self.repo.add_tool_call(step.id, call)
        self.repo.add_tool_result(ToolResult(call_id=call.id, name=call.name, success=True))
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.add_message(self.planner_run.id, stored_message)
        with self.assertRaises(KeyError):
            self.repo.update_run(run())
        self.repo.delete_run(self.planner_run.id)
        self.assertIsNone(self.repo.get_iteration(step.id))
        self.assertIsNone(self.repo.get_message(stored_message.id))
        self.assertIsNone(self.repo.get_tool_call(call.id))
        self.assertIsNone(self.repo.get_tool_result(call.id))
        self.repo.delete_agent(self.planner.id)
        self.assertIsNone(self.repo.get_agent(self.planner.id))

    def test_children_are_written_separately(self):
        new = agent(AgentRole.WORKER)
        new.runs.append(run())
        with self.assertRaises(ValueError):
            self.repo.add_agent(self.session.id, new)
        new_run = run()
        new_run.messages.append(message())
        with self.assertRaises(ValueError):
            self.repo.add_run(self.worker.id, new_run)
        new_iteration = iteration()
        new_iteration.messages.append(message())
        with self.assertRaises(ValueError):
            self.repo.add_iteration(self.planner_run.id, new_iteration)

    def test_persistence_after_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.sqlite3"
            stored = message()
            worker_run = delegated_run(self.planner_run)
            step = iteration()
            call = ToolCall(id=uuid4(), name="search", arguments={"q": "data"})
            result = ToolResult(call_id=call.id, name=call.name, success=True, output={"count": 3})
            with AgentRepository(path) as repo:
                repo.add_session(self.session)
                repo.add_agent(self.session.id, self.planner)
                repo.add_agent(self.session.id, self.worker)
                repo.add_run(self.planner.id, self.planner_run)
                repo.add_message(self.planner_run.id, stored)
                repo.add_run(self.worker.id, worker_run)
                repo.add_iteration(worker_run.id, step)
                repo.add_tool_call(step.id, call)
                repo.add_tool_result(result)
            with AgentRepository(path) as repo:
                restored = repo.get_agent(self.planner.id, include_runs=True)
                self.assertEqual(restored.runs[0].messages, [stored])
                self.assertEqual(restored.role, AgentRole.PLANNER)
                self.assertEqual(repo.list_agents(self.session.id), [self.planner, self.worker])
                self.assertEqual(repo.list_child_runs(self.planner_run.id), [worker_run])
                self.assertEqual(repo.list_runs(self.worker.id, parent_run_id=self.planner_run.id), [worker_run])
                self.assertEqual(repo.get_run(worker_run.id, include_details=True).iterations[0].tool_results, [result])

    def test_transaction_commits_together_and_is_visible_after_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.sqlite3"
            new_session = session()
            new_agent = agent(AgentRole.PLANNER)
            new_run = run()
            with AgentRepository(path) as writer, AgentRepository(path) as reader:
                with writer.transaction() as repo:
                    self.assertIs(repo, writer)
                    repo.add_session(new_session)
                    repo.add_agent(new_session.id, new_agent)
                    repo.add_run(new_agent.id, new_run)
                    self.assertEqual(repo.get_run(new_run.id), new_run)
                    # None of these writes may commit while the scope is open.
                    self.assertIsNone(reader.get_session(new_session.id))
                    self.assertIsNone(reader.get_agent(new_agent.id))
                    self.assertIsNone(reader.get_run(new_run.id))
                self.assertEqual(reader.get_session(new_session.id), new_session)
                self.assertEqual(reader.get_agent(new_agent.id), new_agent)
                self.assertEqual(reader.get_run(new_run.id), new_run)
            with AgentRepository(path) as reopened:
                self.assertEqual(reopened.get_run(new_run.id), new_run)

    def test_transaction_rolls_back_inserts_updates_and_deletes(self):
        existing_message = message()
        self.repo.add_message(self.planner_run.id, existing_message)
        new_run = run()
        updated_agent = self.planner.model_copy(update={"status": AgentStatus.RUNNING})
        with self.assertRaises(sqlite3.IntegrityError):
            with self.repo.transaction():
                self.repo.update_agent(updated_agent)
                self.repo.delete_message(existing_message.id)
                self.repo.add_run(self.planner.id, new_run)
                # Foreign-key violation must also undo the prior writes.
                self.repo.add_message(uuid4(), message())
        self.assertEqual(self.repo.get_agent(self.planner.id), self.planner)
        self.assertEqual(self.repo.get_message(existing_message.id), existing_message)
        self.assertIsNone(self.repo.get_run(new_run.id))
        # The repository remains usable after a rollback.
        self.repo.add_run(self.planner.id, new_run)
        self.assertEqual(self.repo.get_run(new_run.id), new_run)

    def test_nested_success_is_rolled_back_with_outer_transaction(self):
        first, second = message(), message()
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with self.repo.transaction():
                self.repo.add_message(self.planner_run.id, first)
                with self.repo.transaction():
                    self.repo.add_message(self.planner_run.id, second)
                self.assertEqual(
                    self.repo.list_messages(self.planner_run.id), [first, second]
                )
                raise RuntimeError("abort")
        self.assertEqual(self.repo.list_messages(self.planner_run.id), [])

    def test_nested_failure_rolls_back_only_the_savepoint(self):
        first, discarded, last = message(), message(), message()
        with self.repo.transaction():
            self.repo.add_message(self.planner_run.id, first)
            with self.assertRaisesRegex(ValueError, "abort nested"):
                with self.repo.transaction():
                    self.repo.add_message(self.planner_run.id, discarded)
                    raise ValueError("abort nested")
            self.assertEqual(self.repo.list_messages(self.planner_run.id), [first])
            self.repo.add_message(self.planner_run.id, last)
        self.assertEqual(self.repo.list_messages(self.planner_run.id), [first, last])

    def test_transaction_rolls_back_on_interrupt(self):
        stored = message()
        with self.assertRaises(KeyboardInterrupt):
            with self.repo.transaction():
                self.repo.add_message(self.planner_run.id, stored)
                raise KeyboardInterrupt
        self.assertIsNone(self.repo.get_message(stored.id))

    def test_transaction_rollback_is_preserved_after_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.sqlite3"
            new_session = session()
            new_agent = agent(AgentRole.PLANNER)
            with AgentRepository(path) as repo:
                repo.add_session(new_session)
                with self.assertRaisesRegex(RuntimeError, "abort"):
                    with repo.transaction():
                        repo.add_agent(new_session.id, new_agent)
                        raise RuntimeError("abort")
            with AgentRepository(path) as reopened:
                self.assertEqual(reopened.get_session(new_session.id), new_session)
                self.assertIsNone(reopened.get_agent(new_agent.id))

    def test_unknown_database_version_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.sqlite3"
            connection = sqlite3.connect(path)
            try:
                connection.execute("PRAGMA user_version = 1")
            finally:
                connection.close()
            with self.assertRaisesRegex(RuntimeError, "Unsupported"):
                AgentRepository(path)

"""Offline integration tests of the normalized SQLite repository."""

import sqlite3
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from src.agent.repository import AgentRepository
from src.schemas.agent import AgentRole, AgentState, AgentStatus
from src.schemas.llm import TokenUsage
from src.schemas.messages import Message, MessageRole
from src.schemas.run import RunState, RunStatus
from src.schemas.session import SessionState
from src.schemas.task import Task, TaskStatus
from src.schemas.tools import ToolCall, ToolError, ToolErrorCode, ToolResult

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)


def session():
    return SessionState(id=uuid4(), created_at=NOW)


def agent(role):
    return AgentState(id=uuid4(), role=role, token_usage=TokenUsage())


def run(start=NOW):
    return RunState(id=uuid4(), status=RunStatus.RUNNING, token_usage=TokenUsage(), started_at=start)


def message(role=MessageRole.USER, content="Phân tích dữ liệu"):
    return Message(id=uuid4(), role=role, content=content, created_at=NOW)


def task(planner_run, worker):
    return Task(
        id=uuid4(), planner_run_id=planner_run.id, worker_id=worker.id,
        instruction="Analyze the data", acceptance_criteria=["Return counts"], created_at=NOW,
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
        self.planner_run.iteration = 1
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
        self.repo.add_message(self.planner_run.id, first)
        self.repo.add_message(self.planner_run.id, second)
        self.assertEqual(self.repo.list_messages(self.planner_run.id), [first, second])
        second.content = "Đã hoàn thành"
        self.repo.update_message(second)
        self.assertEqual(self.repo.get_message(second.id), second)
        self.assertEqual(self.repo.get_run(self.planner_run.id, include_details=True).messages, [first, second])
        self.assertEqual(self.repo.get_run(self.planner_run.id).messages, [])
        self.repo.delete_message(first.id)
        self.assertEqual(self.repo.list_messages(self.planner_run.id), [second])

    def test_tool_calls_and_results_crud(self):
        call = ToolCall(id=uuid4(), name="search", arguments={"q": "tiếng Việt", "tags": [1, True]})
        other = ToolCall(id=uuid4(), name="read", arguments={})
        self.repo.add_tool_call(self.planner_run.id, call)
        self.repo.add_tool_call(self.planner_run.id, other)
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
        self.assertEqual(self.repo.list_tool_calls(self.planner_run.id), [call, other])
        self.assertEqual(self.repo.list_tool_results(self.planner_run.id), [result, failure])
        self.assertEqual(self.repo.get_tool_result(other.id), failure)
        replacement = ToolResult(call_id=other.id, name=other.name, success=True, output=[1])
        self.repo.update_tool_result(replacement)
        detailed = self.repo.get_run(self.planner_run.id, include_details=True)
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

    def test_task_relationships_and_status(self):
        assigned = task(self.planner_run, self.worker)
        self.repo.add_task(assigned)
        self.assertEqual(self.repo.get_task(assigned.id), assigned)
        self.assertEqual(self.repo.list_tasks(self.planner_run.id), [assigned])
        self.assertEqual(self.repo.list_tasks(worker_id=self.worker.id), [assigned])
        assigned.status = TaskStatus.RUNNING
        self.repo.update_task(assigned)
        worker_run = run()
        self.repo.add_run(self.worker.id, worker_run, task_id=assigned.id)
        self.assertEqual(self.repo.list_runs(self.worker.id, task_id=assigned.id), [worker_run])
        self.assertEqual(self.repo.get_task(assigned.id).status, TaskStatus.RUNNING)
        with self.assertRaises(ValueError):
            self.repo.add_run(self.planner.id, run(), task_id=assigned.id)
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.delete_task(assigned.id)
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.delete_agent(self.worker.id)
        other_session = session()
        other_worker = agent(AgentRole.WORKER)
        self.repo.add_session(other_session)
        self.repo.add_agent(other_session.id, other_worker)
        with self.assertRaises(ValueError):
            self.repo.add_task(task(self.planner_run, other_worker))
        self.repo.delete_run(worker_run.id)
        self.repo.delete_task(assigned.id)
        self.assertIsNone(self.repo.get_task(assigned.id))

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
        self.repo.add_message(self.planner_run.id, stored_message)
        self.repo.add_tool_call(self.planner_run.id, call)
        self.repo.add_tool_result(ToolResult(call_id=call.id, name=call.name, success=True))
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.add_message(self.planner_run.id, stored_message)
        with self.assertRaises(KeyError):
            self.repo.update_run(run())
        self.repo.delete_run(self.planner_run.id)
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

    def test_persistence_after_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.sqlite3"
            stored = message()
            assigned = task(self.planner_run, self.worker)
            worker_run = run()
            call = ToolCall(id=uuid4(), name="search", arguments={"q": "data"})
            result = ToolResult(call_id=call.id, name=call.name, success=True, output={"count": 3})
            with AgentRepository(path) as repo:
                repo.add_session(self.session)
                repo.add_agent(self.session.id, self.planner)
                repo.add_agent(self.session.id, self.worker)
                repo.add_run(self.planner.id, self.planner_run)
                repo.add_message(self.planner_run.id, stored)
                repo.add_task(assigned)
                repo.add_run(self.worker.id, worker_run, task_id=assigned.id)
                repo.add_tool_call(worker_run.id, call)
                repo.add_tool_result(result)
            with AgentRepository(path) as repo:
                restored = repo.get_agent(self.planner.id, include_runs=True)
                self.assertEqual(restored.runs[0].messages, [stored])
                self.assertEqual(restored.role, AgentRole.PLANNER)
                self.assertEqual(repo.list_agents(self.session.id), [self.planner, self.worker])
                self.assertEqual(repo.get_task(assigned.id), assigned)
                self.assertEqual(repo.list_runs(self.worker.id, task_id=assigned.id), [worker_run])
                self.assertEqual(repo.get_run(worker_run.id, include_details=True).tool_results, [result])

    def test_unknown_database_version_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.sqlite3"
            connection = sqlite3.connect(path)
            try:
                connection.execute("PRAGMA user_version = 99")
            finally:
                connection.close()
            with self.assertRaisesRegex(RuntimeError, "Unsupported"):
                AgentRepository(path)
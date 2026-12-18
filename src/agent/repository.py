"""SQLite repository for agent state, independent of execution and workspace.

The caller owns Agent instances, scheduling, permissions and lifecycle decisions.
Agent and run metadata are stored separately from their child records. Writes
are committed individually; reads return detached Pydantic models. Use one
repository on the owning runtime thread and close it when the session ends.
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from src.schemas.agent import AgentState
from src.schemas.llm import TokenUsage
from src.schemas.messages import Message
from src.schemas.run import RunState
from src.schemas.session import SessionState
from src.schemas.task import Task
from src.schemas.tools import ToolCall, ToolResult

_SCHEMA_VERSION = 1
_SCHEMA = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE agents (
    id TEXT PRIMARY KEY NOT NULL,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    status TEXT NOT NULL,
    input_tokens INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens INTEGER NOT NULL CHECK (output_tokens >= 0),
    total_tokens INTEGER NOT NULL CHECK (total_tokens >= input_tokens + output_tokens)
);
CREATE TABLE runs (
    id TEXT PRIMARY KEY NOT NULL,
    agent_id TEXT NOT NULL REFERENCES agents(id),
    task_id TEXT REFERENCES tasks(id),
    status TEXT NOT NULL,
    iteration INTEGER NOT NULL CHECK (iteration >= 0),
    input_tokens INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens INTEGER NOT NULL CHECK (output_tokens >= 0),
    total_tokens INTEGER NOT NULL CHECK (total_tokens >= input_tokens + output_tokens),
    started_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE TABLE tasks (
    id TEXT PRIMARY KEY NOT NULL,
    planner_run_id TEXT NOT NULL REFERENCES runs(id),
    worker_id TEXT NOT NULL REFERENCES agents(id),
    instruction TEXT NOT NULL,
    acceptance_criteria TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE messages (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT UNIQUE NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE tool_calls (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT UNIQUE NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    arguments TEXT NOT NULL,
    tries INTEGER NOT NULL CHECK (tries >= 0)
);
CREATE TABLE tool_results (
    call_id TEXT PRIMARY KEY NOT NULL REFERENCES tool_calls(id) ON DELETE CASCADE,
    success INTEGER NOT NULL CHECK (success IN (0, 1)),
    output TEXT,
    error TEXT,
    CHECK ((success = 1 AND error IS NULL) OR
           (success = 0 AND error IS NOT NULL AND output IS NULL))
);
CREATE INDEX agents_session ON agents(session_id);
CREATE INDEX runs_agent ON runs(agent_id, started_at);
CREATE INDEX runs_task ON runs(task_id);
CREATE INDEX tasks_planner_run ON tasks(planner_run_id);
CREATE INDEX tasks_worker ON tasks(worker_id);
CREATE INDEX messages_run ON messages(run_id, sequence);
CREATE INDEX tool_calls_run ON tool_calls(run_id, sequence);
"""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _optional_json(value: Any) -> str | None:
    return None if value is None else _json(value)


def _decode(value: str | None) -> Any:
    return None if value is None else json.loads(value)


def _model_values(model: BaseModel, *, exclude: set[str] | None = None) -> dict[str, Any]:
    values = model.model_dump(mode="json", exclude=exclude)
    # Fixed precision keeps UTC timestamps lexically sortable in SQLite.
    for key in values:
        value = getattr(model, key)
        if isinstance(value, datetime):
            values[key] = value.isoformat(timespec="microseconds")
    return values


def _state_values(state: AgentState | RunState) -> dict[str, Any]:
    """Flatten token counters; child lists have their own storage APIs."""
    children = {"runs", "messages", "tool_calls", "tool_results", "token_usage"}
    values = _model_values(state, exclude=children)
    return values | state.token_usage.model_dump(mode="json")


def _read_state(row: sqlite3.Row) -> dict[str, Any]:
    values = dict(row)
    values.pop("session_id", None)
    values.pop("agent_id", None)
    values.pop("task_id", None)
    values["token_usage"] = TokenUsage(
        input_tokens=values.pop("input_tokens"),
        output_tokens=values.pop("output_tokens"),
        total_tokens=values.pop("total_tokens"),
    )
    return values


class AgentRepository:
    """CRUD over a dedicated SQLite file (or ':memory:' for tests).

    Missing reads return None; updates/deletes of missing records raise
    KeyError. Duplicate keys or invalid foreign keys raise IntegrityError.
    Agent/run updates affect only their own metadata, not child records.
    """

    def __init__(self, database: str | Path):
        self._db = sqlite3.connect(database)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA foreign_keys = ON")
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                self._db.executescript(
                    f"BEGIN;\n{_SCHEMA}\nPRAGMA user_version = {_SCHEMA_VERSION};\nCOMMIT;"
                )
            elif version != _SCHEMA_VERSION:
                raise RuntimeError(f"Unsupported agent database schema version: {version}")
        except Exception:
            self._db.close()
            raise

    def __enter__(self) -> "AgentRepository":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    # SQL identifiers below are internal constants, never agent/user inputs.
    def _insert(self, table: str, values: dict[str, Any]) -> None:
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        with self._db:
            self._db.execute(
                f"INSERT INTO {table} ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )

    def _update(
        self, table: str, identifier: UUID, values: dict[str, Any], key: str = "id"
    ) -> None:
        assignments = ", ".join(f"{name} = ?" for name in values)
        with self._db:
            cursor = self._db.execute(
                f"UPDATE {table} SET {assignments} WHERE {key} = ?",
                (*values.values(), str(identifier)),
            )
            if cursor.rowcount == 0:
                raise KeyError(identifier)

    def _delete(self, table: str, identifier: UUID, key: str = "id") -> None:
        with self._db:
            cursor = self._db.execute(
                f"DELETE FROM {table} WHERE {key} = ?", (str(identifier),)
            )
            if cursor.rowcount == 0:
                raise KeyError(identifier)

    def _get(self, table: str, identifier: UUID) -> sqlite3.Row | None:
        return self._db.execute(
            f"SELECT * FROM {table} WHERE id = ?", (str(identifier),)
        ).fetchone()

    # Session CRUD
    def add_session(self, session: SessionState) -> None:
        self._insert("sessions", _model_values(session))

    def get_session(self, session_id: UUID) -> SessionState | None:
        row = self._get("sessions", session_id)
        return SessionState.model_validate(dict(row)) if row is not None else None

    def list_sessions(self) -> list[SessionState]:
        rows = self._db.execute("SELECT * FROM sessions ORDER BY created_at, id")
        return [SessionState.model_validate(dict(row)) for row in rows]

    def update_session(self, session: SessionState) -> None:
        self._update("sessions", session.id, _model_values(session, exclude={"id"}))

    def delete_session(self, session_id: UUID) -> None:
        self._delete("sessions", session_id)

    # Agent CRUD
    def add_agent(self, session_id: UUID, agent: AgentState) -> None:
        if agent.runs:
            raise ValueError("Add runs separately using add_run")
        self._insert("agents", _state_values(agent) | {"session_id": str(session_id)})

    def get_agent(self, agent_id: UUID, *, include_runs: bool = False) -> AgentState | None:
        row = self._get("agents", agent_id)
        if row is None:
            return None
        values = _read_state(row)
        if include_runs:
            values["runs"] = self.list_runs(agent_id, include_details=True)
        return AgentState.model_validate(values)

    def list_agents(self, session_id: UUID) -> list[AgentState]:
        rows = self._db.execute(
            "SELECT * FROM agents WHERE session_id = ? ORDER BY rowid", (str(session_id),)
        )
        return [AgentState.model_validate(_read_state(row)) for row in rows]

    def update_agent(self, agent: AgentState) -> None:
        values = _state_values(agent)
        values.pop("id")
        self._update("agents", agent.id, values)

    def delete_agent(self, agent_id: UUID) -> None:
        """Delete an unused record. Existing runs/tasks prevent deletion."""
        self._delete("agents", agent_id)

    # Run CRUD
    def add_run(self, agent_id: UUID, run: RunState, *, task_id: UUID | None = None) -> None:
        if run.messages or run.tool_calls or run.tool_results:
            raise ValueError("Add run messages, calls and results separately")
        if task_id is not None:
            task = self.get_task(task_id)
            if task is None:
                raise KeyError(task_id)
            if task.worker_id != agent_id:
                raise ValueError("Run agent must match the task's Worker")
        self._insert(
            "runs",
            _state_values(run) | {
                "agent_id": str(agent_id),
                "task_id": str(task_id) if task_id is not None else None,
            },
        )

    def _run_from_row(self, row: sqlite3.Row, include_details: bool) -> RunState:
        values = _read_state(row)
        if include_details:
            run_id = UUID(row["id"])
            values["messages"] = self.list_messages(run_id)
            values["tool_calls"] = self.list_tool_calls(run_id)
            values["tool_results"] = self.list_tool_results(run_id)
        return RunState.model_validate(values)

    def get_run(self, run_id: UUID, *, include_details: bool = False) -> RunState | None:
        row = self._get("runs", run_id)
        return self._run_from_row(row, include_details) if row is not None else None

    def list_runs(
        self, agent_id: UUID, *, task_id: UUID | None = None, include_details: bool = False
    ) -> list[RunState]:
        query = "SELECT * FROM runs WHERE agent_id = ?"
        params = [str(agent_id)]
        if task_id is not None:
            query += " AND task_id = ?"
            params.append(str(task_id))
        rows = self._db.execute(query + " ORDER BY started_at, rowid", params)
        return [self._run_from_row(row, include_details) for row in rows]

    def update_run(self, run: RunState) -> None:
        values = _state_values(run)
        values.pop("id")
        self._update("runs", run.id, values)

    def delete_run(self, run_id: UUID) -> None:
        """Explicitly delete a run and its child records (not a lifecycle action)."""
        self._delete("runs", run_id)

    # Task CRUD
    @staticmethod
    def _task_values(task: Task) -> dict[str, Any]:
        values = _model_values(task)
        values["acceptance_criteria"] = _json(values["acceptance_criteria"])
        return values

    @staticmethod
    def _task_from_row(row: sqlite3.Row) -> Task:
        values = dict(row)
        values["acceptance_criteria"] = _decode(values["acceptance_criteria"])
        return Task.model_validate(values)

    def add_task(self, task: Task) -> None:
        # Parent records must refer to the same conversation.
        row = self._db.execute(
            """SELECT planner.session_id AS planner_session, worker.session_id AS worker_session
               FROM runs r JOIN agents planner ON planner.id = r.agent_id
               JOIN agents worker ON worker.id = ?
               WHERE r.id = ?""",
            (str(task.worker_id), str(task.planner_run_id)),
        ).fetchone()
        if row is None:
            raise sqlite3.IntegrityError("Task parent run or Worker does not exist")
        if row["planner_session"] != row["worker_session"]:
            raise ValueError("Task parent run and Worker must belong to the same session")
        self._insert("tasks", self._task_values(task))

    def get_task(self, task_id: UUID) -> Task | None:
        row = self._get("tasks", task_id)
        return self._task_from_row(row) if row is not None else None

    def list_tasks(
        self, planner_run_id: UUID | None = None, *, worker_id: UUID | None = None
    ) -> list[Task]:
        if planner_run_id is None and worker_id is None:
            raise ValueError("Specify a Planner run or Worker")
        conditions, params = [], []
        if planner_run_id is not None:
            conditions.append("planner_run_id = ?")
            params.append(str(planner_run_id))
        if worker_id is not None:
            conditions.append("worker_id = ?")
            params.append(str(worker_id))
        query = "SELECT * FROM tasks WHERE " + " AND ".join(conditions)
        rows = self._db.execute(query + " ORDER BY created_at, rowid", params)
        return [self._task_from_row(row) for row in rows]

    def update_task(self, task: Task) -> None:
        current = self.get_task(task.id)
        if current is None:
            raise KeyError(task.id)
        if (current.planner_run_id, current.worker_id) != (task.planner_run_id, task.worker_id):
            raise ValueError("Task parent run and Worker cannot be changed")
        values = self._task_values(task)
        for key in ("id", "planner_run_id", "worker_id"):
            values.pop(key)
        self._update("tasks", task.id, values)

    def delete_task(self, task_id: UUID) -> None:
        self._delete("tasks", task_id)

    # Message CRUD; sequence preserves insertion order even with equal timestamps.
    @staticmethod
    def _message_from_row(row: sqlite3.Row) -> Message:
        values = dict(row)
        values.pop("sequence")
        values.pop("run_id")
        return Message.model_validate(values)

    def add_message(self, run_id: UUID, message: Message) -> None:
        self._insert("messages", _model_values(message) | {"run_id": str(run_id)})

    def get_message(self, message_id: UUID) -> Message | None:
        row = self._get("messages", message_id)
        return self._message_from_row(row) if row is not None else None

    def list_messages(self, run_id: UUID) -> list[Message]:
        rows = self._db.execute(
            "SELECT * FROM messages WHERE run_id = ? ORDER BY sequence", (str(run_id),)
        )
        return [self._message_from_row(row) for row in rows]

    def update_message(self, message: Message) -> None:
        self._update("messages", message.id, _model_values(message, exclude={"id"}))

    def delete_message(self, message_id: UUID) -> None:
        self._delete("messages", message_id)

    # Tool-call CRUD; the original proposal is immutable, tries can be updated.
    @staticmethod
    def _call_from_row(row: sqlite3.Row) -> ToolCall:
        values = dict(row)
        values.pop("sequence")
        values.pop("run_id")
        values["arguments"] = _decode(values["arguments"])
        return ToolCall.model_validate(values)

    def add_tool_call(self, run_id: UUID, call: ToolCall) -> None:
        self._insert("tool_calls", {
            "id": str(call.id), "run_id": str(run_id), "name": call.name,
            "arguments": _json(call.arguments), "tries": call.tries,
        })

    def get_tool_call(self, call_id: UUID) -> ToolCall | None:
        row = self._get("tool_calls", call_id)
        return self._call_from_row(row) if row is not None else None

    def list_tool_calls(self, run_id: UUID) -> list[ToolCall]:
        rows = self._db.execute(
            "SELECT * FROM tool_calls WHERE run_id = ? ORDER BY sequence", (str(run_id),)
        )
        return [self._call_from_row(row) for row in rows]

    def update_tool_call(self, call: ToolCall) -> None:
        current = self.get_tool_call(call.id)
        if current is None:
            raise KeyError(call.id)
        if (current.name, current.arguments) != (call.name, call.arguments):
            raise ValueError("Tool call name and arguments cannot be changed")
        self._update("tool_calls", call.id, {"tries": call.tries})

    def delete_tool_call(self, call_id: UUID) -> None:
        self._delete("tool_calls", call_id)

    # One final result per call; name is derived from the linked call.
    def _result_values(self, result: ToolResult) -> dict[str, Any]:
        call = self.get_tool_call(result.call_id)
        if call is None:
            raise sqlite3.IntegrityError("Tool result requires an existing call")
        if call.name != result.name:
            raise ValueError("Tool result name does not match the call")
        return {
            "success": int(result.success),
            "output": _optional_json(result.output),
            "error": _optional_json(
                result.error.model_dump(mode="json") if result.error is not None else None
            ),
        }

    @staticmethod
    def _result_from_row(row: sqlite3.Row) -> ToolResult:
        values = dict(row)
        values["success"] = bool(values["success"])
        values["output"] = _decode(values["output"])
        values["error"] = _decode(values["error"])
        return ToolResult.model_validate(values)

    def add_tool_result(self, result: ToolResult) -> None:
        self._insert("tool_results", {"call_id": str(result.call_id)} | self._result_values(result))

    def get_tool_result(self, call_id: UUID) -> ToolResult | None:
        row = self._db.execute(
            """SELECT r.*, c.name FROM tool_results r
               JOIN tool_calls c ON c.id = r.call_id WHERE r.call_id = ?""",
            (str(call_id),),
        ).fetchone()
        return self._result_from_row(row) if row is not None else None

    def list_tool_results(self, run_id: UUID) -> list[ToolResult]:
        rows = self._db.execute(
            """SELECT r.*, c.name FROM tool_results r
               JOIN tool_calls c ON c.id = r.call_id WHERE c.run_id = ?
               ORDER BY c.sequence""",
            (str(run_id),),
        )
        return [self._result_from_row(row) for row in rows]

    def update_tool_result(self, result: ToolResult) -> None:
        self._update("tool_results", result.call_id, self._result_values(result), "call_id")

    def delete_tool_result(self, call_id: UUID) -> None:
        self._delete("tool_results", call_id, "call_id")
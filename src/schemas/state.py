from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, AwareDatetime, AfterValidator

from typing import Annotated

from uuid import UUID

from src.schemas.messages import Message, TokenUsage
from src.schemas.tools import ToolCall, ToolResult

from datetime import datetime, UTC

def _utc(value: datetime) -> datetime:
    return value.astimezone(UTC)

_Timestamp = Annotated[AwareDatetime, AfterValidator(_utc)]

class RunStatus(StrEnum):
    RUNNING = 'running'
    FAILED = 'failed'
    COMPLETED = 'completed'
    LIMIT_REACHED = "limit_reached"
    CANCELED = "canceled"


class RunState(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True
    )

    id: UUID
    status: RunStatus
    iteration: int = Field(default=0, ge=0)
    tool_calls: list[ToolCall] = []
    tool_results: list[ToolResult] = []
    messages: list[Message] = []
    token_usage: TokenUsage

    started_at: _Timestamp
    finished_at: _Timestamp | None = None


class AgentStatus(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    STOPPED = "stopped"
    FAILED = "failed"

class AgentRole(StrEnum):
    PLANNER = "planner"
    WORKER = "worker"
    VALIDATOR = "validator"

class AgentState(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True
    )

    id: UUID
    role: AgentRole
    status: AgentStatus = AgentStatus.IDLE
    token_usage: TokenUsage
    runs: list[RunState] = []




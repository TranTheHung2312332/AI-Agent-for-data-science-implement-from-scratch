"""State of a single agent run."""

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.common import Timestamp
from src.schemas.llm import TokenUsage
from src.schemas.messages import Message
from src.schemas.tools import ToolCall, ToolResult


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
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    messages: list[Message] = Field(default_factory=list)
    token_usage: TokenUsage

    started_at: Timestamp
    finished_at: Timestamp | None = None

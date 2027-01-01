"""Agent identity, role and lifecycle state."""

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from src.schemas.llm import TokenUsage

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
    session_id: UUID
    role: AgentRole
    status: AgentStatus = AgentStatus.IDLE
    token_usage: TokenUsage

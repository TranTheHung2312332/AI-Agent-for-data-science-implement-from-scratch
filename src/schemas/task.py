"""Tasks delegated by a Planner to a Worker."""

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.common import NonBlankText, Timestamp


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    id: UUID
    planner_run_id: UUID
    worker_id: UUID
    instruction: NonBlankText
    acceptance_criteria: list[NonBlankText] = Field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    created_at: Timestamp

"""State of one agent run, optionally delegated by another run."""

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.common import NonBlankText, Timestamp
from src.schemas.iteration import IterationState
from src.schemas.llm import TokenUsage
from src.schemas.messages import Message


class RunStatus(StrEnum):
    RUNNING = "running"
    FAILED = "failed"
    COMPLETED = "completed"
    LIMIT_REACHED = "limit_reached"
    CANCELED = "canceled"


class RunState(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    id: UUID
    status: RunStatus
    parent_run_id: UUID | None = None
    instruction: NonBlankText | None = None
    acceptance_criteria: list[NonBlankText] = Field(default_factory=list)
    messages: list[Message] = Field(default_factory=list)
    iterations: list[IterationState] = Field(default_factory=list)
    token_usage: TokenUsage

    started_at: Timestamp
    finished_at: Timestamp | None = None

    @model_validator(mode="after")
    def validate_delegation(self):
        if self.parent_run_id == self.id:
            raise ValueError("A run cannot be its own parent")
        if (self.parent_run_id is not None or self.acceptance_criteria) and self.instruction is None:
            raise ValueError("A delegated run or acceptance criteria require an instruction")
        return self

    @property
    def all_messages(self) -> list[Message]:
        """Run input and iteration messages in iteration order."""
        return self.messages + [
            message for iteration in self.iterations for message in iteration.messages
        ]

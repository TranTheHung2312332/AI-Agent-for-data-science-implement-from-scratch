"""Message contracts for agent conversations."""

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from src.schemas.common import Timestamp


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    created_at: Timestamp

    id: UUID
    run_id: UUID
    iteration_id: UUID | None = None
    role: MessageRole
    content: str | None = None

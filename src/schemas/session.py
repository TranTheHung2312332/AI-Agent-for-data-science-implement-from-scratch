"""Conversation/session identity for persisted agent state."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict

from src.schemas.common import Timestamp


class SessionState(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    id: UUID
    created_at: Timestamp

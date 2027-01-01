"""State of one LLM generation and the corresponding tool execution."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.common import Timestamp
from src.schemas.llm import FinishReason, TokenUsage


class Iteration(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    id: UUID
    run_id: UUID
    number: int = Field(ge=1)
    finish_reason: FinishReason | None = None
    provider_finish_reason: str | None = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    started_at: Timestamp
    finished_at: Timestamp | None = None

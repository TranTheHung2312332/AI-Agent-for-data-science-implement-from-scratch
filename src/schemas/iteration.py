"""State of one LLM generation and the corresponding tool execution."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.common import Timestamp
from src.schemas.llm import FinishReason, TokenUsage
from src.schemas.messages import Message
from src.schemas.tools import ToolCall, ToolResult


class IterationState(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    id: UUID
    number: int = Field(ge=1)
    finish_reason: FinishReason | None = None
    provider_finish_reason: str | None = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    messages: list[Message] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    started_at: Timestamp
    finished_at: Timestamp | None = None

from enum import StrEnum

from pydantic import BaseModel, Field, ConfigDict, model_validator, AfterValidator, AwareDatetime

from typing import Annotated

from uuid import UUID

from datetime import datetime, UTC

def _utc(value: datetime) -> datetime:
    return value.astimezone(UTC)

_Timestamp = Annotated[AwareDatetime, AfterValidator(_utc)]


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    created_at: _Timestamp

    id: UUID
    role: MessageRole
    content: str | None = None


class FinishReason(StrEnum):
    """Provider-independent outcome of one LLM generation."""

    STOP = "stop"
    LENGTH = "length"
    BLOCKED = "blocked"
    ERROR = "error"
    UNKNOWN = "unknown"

class TokenUsage(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_total(self):
        if self.input_tokens + self.output_tokens > self.total_tokens:
            raise RuntimeError("total tokens must be greater than or equal to sum of input and output tokens")
        return self

    def __iadd__(self, other):
        if not isinstance(other, TokenUsage):
            raise RuntimeError(f"Cannot add {type(other)} to {type(self)}")
        
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.total_tokens += other.total_tokens

        return self


class LLMResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str
    finish_reason: FinishReason = FinishReason.UNKNOWN
    provider_finish_reason: str | None = None
    token_usage: TokenUsage
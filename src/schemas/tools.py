"""Define the shared metadata contract for application tools."""

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, field_validator, model_validator

from uuid import UUID

from enum import StrEnum, auto

_NonBlankText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _ToolModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        validate_assignment=True
    )

class ToolDefinition(_ToolModel):
    """Describe a tool and the JSON Schema for its named arguments."""

    model_config = ConfigDict(field_validator=True)

    name: _NonBlankText
    description: _NonBlankText
    parameters: dict[str, JsonValue] = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        description="JSON Schema for the tool's arguments. The default accepts no arguments.",
    )

    timeout: float = Field(default=60.0, gt=0)
    retryable: bool = Field(default=False)
    max_attempts: int = Field(default=1, ge=1, le=5)
    

    @field_validator("parameters")
    @classmethod
    def _require_object_schema(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        if value.get("type") != "object":
            raise ValueError("tool parameters must have a JSON Schema of type 'object'")
        return value

    @model_validator(mode="after")
    def _validate_retry(self):
        if not self.retryable and self.max_attempts > 1:
            raise ValueError(
                "Non-retryable tool must have max attemps equal to 1"
            )

        return self


class ToolCall(_ToolModel):
    id: UUID
    # Parsed proposals can exist before being assigned to a persisted iteration.
    iteration_id: UUID | None = None
    name: _NonBlankText
    arguments: dict[str, Any]
    tries: int = Field(default=0, ge=0)


class _AutoStrEnum(StrEnum):
    @staticmethod
    def _generate_next_value_(name, start, count, last_values):
        return name


class ToolErrorCode(_AutoStrEnum):
    TOOL_NOT_FOUND = auto()
    INVALID_ARGUMENTS = auto()
    EXECUTION_FAILED = auto()
    INVALID_OUTPUT = auto()
    TOOL_TIMEOUT = auto()

class ToolError(_ToolModel):
    code: ToolErrorCode
    message: str
    retryable: bool = False

class ToolResult(_ToolModel):
    call_id: UUID
    name: _NonBlankText
    success: bool
    output: JsonValue | None = None
    error: ToolError | None = None

    @model_validator(mode="after")
    def _validate_result(self):
        if self.success:
            if self.error is not None:
                raise ValueError(
                    "Successful tool result must not contain an error"
                )

        else:
            if self.error is None:
                raise ValueError(
                    "Failed tool result must contain an error"
                )

            if self.output is not None:
                raise ValueError(
                    "Failed tool result must not contain output"
                )

        return self


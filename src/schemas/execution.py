from enum import StrEnum
from pathlib import PureWindowsPath
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    model_validator,
)

from src.schemas.common import NonBlankText, NonNegativeInt, Sha256, Timestamp


def _validate_notebook_path(value: str) -> str:
    if (
        "\\" in value
        or "\x00" in value
        or not value.endswith(".ipynb")
        or any(
            part in {"", ".", ".."} or PureWindowsPath(part).drive
            for part in value.split("/")
        )
    ):
        raise ValueError("must be a relative POSIX notebook path")
    return value


_NotebookPath = Annotated[str, AfterValidator(_validate_notebook_path)]
_Generation = Annotated[int, Field(ge=1, strict=True)]
_Duration = Annotated[float, Field(ge=0)]


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ExecutionStatus(StrEnum):
    SUCCESS = "success"
    ERROR = "error"
    TIMEOUT = "timeout"
    INTERRUPTED = "interrupted"
    KERNEL_DEAD = "kernel_dead"
    UNKNOWN = "unknown"
    PROTOCOL_ERROR = "protocol_error"


class KernelHealth(StrEnum):
    READY = "ready"
    BUSY = "busy"
    NEEDS_RESTART = "needs_restart"
    DEAD = "dead"
    UNKNOWN = "unknown"


class PersistenceStatus(StrEnum):
    PENDING = "pending"
    SAVED = "saved"
    CONFLICT = "conflict"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"


class VerificationStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    TIMEOUT = "timeout"
    ERROR = "error"


class ExecutionRequest(_Contract):
    project_id: UUID
    notebook_id: UUID
    cell_id: NonBlankText
    expected_revision: Sha256 | None = None
    timeout_seconds: Annotated[float, Field(gt=0)] | None = None


class StreamOutput(_Contract):
    output_type: Literal["stream"] = "stream"
    name: Literal["stdout", "stderr"]
    text: str


class DisplayOutput(_Contract):
    output_type: Literal["display_data"] = "display_data"
    data: dict[str, JsonValue]
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class ExecuteOutput(_Contract):
    output_type: Literal["execute_result"] = "execute_result"
    data: dict[str, JsonValue]
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    execution_count: NonNegativeInt | None = None


class ErrorOutput(_Contract):
    output_type: Literal["error"] = "error"
    ename: NonBlankText
    evalue: str
    traceback: list[str]


NotebookOutput = Annotated[
    StreamOutput | DisplayOutput | ExecuteOutput | ErrorOutput,
    Field(discriminator="output_type"),
]


class ExecutionError(_Contract):
    code: NonBlankText
    message: Annotated[NonBlankText, Field(max_length=4096)]
    ename: NonBlankText | None = None
    traceback: list[str] = Field(default_factory=list)
    retryable: bool = False


class ExecutionResult(_Contract):
    execution_id: UUID
    kernel_id: NonBlankText
    kernel_generation: _Generation
    request_msg_id: NonBlankText
    status: ExecutionStatus
    kernel_health: KernelHealth
    started_at: Timestamp
    finished_at: Timestamp
    duration_ms: _Duration
    execution_count: NonNegativeInt | None = None
    outputs: list[NotebookOutput] = Field(default_factory=list)
    output_bytes: NonNegativeInt = 0
    truncated: bool = False
    warnings: list[str] = Field(default_factory=list)
    error: ExecutionError | None = None

    @model_validator(mode="after")
    def _check_outcome(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at must not precede started_at")
        if self.status is ExecutionStatus.SUCCESS and self.error is not None:
            raise ValueError("successful execution cannot include an error")
        if self.status is not ExecutionStatus.SUCCESS and self.error is None:
            raise ValueError("unsuccessful execution requires an error")
        return self


class ExecutionRecord(_Contract):
    schema_version: Literal[1] = 1
    execution_id: UUID
    project_id: UUID
    notebook_id: UUID
    cell_id: NonBlankText
    notebook_revision_before: Sha256
    source_sha256: Sha256
    result: ExecutionResult | None = None
    persistence_status: PersistenceStatus = PersistenceStatus.PENDING
    notebook_revision_after: Sha256 | None = None
    artifact_ids: list[UUID] = Field(default_factory=list)
    persistence_error: ExecutionError | None = None
    created_at: Timestamp
    updated_at: Timestamp

    @model_validator(mode="after")
    def _check_record(self) -> Self:
        if self.updated_at < self.created_at:
            raise ValueError("updated_at must not precede created_at")
        if self.result is not None and self.result.execution_id != self.execution_id:
            raise ValueError("result execution_id must match the record execution_id")
        if self.persistence_status is PersistenceStatus.SAVED and (
            self.result is None or self.notebook_revision_after is None
        ):
            raise ValueError("saved records require a result and notebook_revision_after")
        if (
            self.persistence_status in {PersistenceStatus.CONFLICT, PersistenceStatus.FAILED}
            and self.persistence_error is None
        ):
            raise ValueError("failed or conflicting records require a persistence_error")
        return self


class NotebookRunResult(_Contract):
    notebook_id: UUID
    records: list[ExecutionRecord]
    completed: bool
    failed_cell_id: NonBlankText | None = None
    stop_reason: NonBlankText | None = None

    @model_validator(mode="after")
    def _check_records(self) -> Self:
        if any(record.notebook_id != self.notebook_id for record in self.records):
            raise ValueError("all records must belong to the run's notebook")
        if self.completed and (
            self.failed_cell_id is not None
            or self.stop_reason is not None
            or any(
                record.persistence_status is not PersistenceStatus.SAVED
                or record.result is None
                or record.result.status is not ExecutionStatus.SUCCESS
                for record in self.records
            )
        ):
            raise ValueError("a completed notebook run requires successful, saved executions")
        return self


class VerificationResult(_Contract):
    schema_version: Literal[1] = 1
    verification_id: UUID
    project_id: UUID
    notebook_id: UUID
    source_revision: Sha256
    status: VerificationStatus
    started_at: Timestamp
    finished_at: Timestamp
    duration_ms: _Duration
    verified_notebook_path: _NotebookPath | None = None
    executed_cells: NonNegativeInt
    failed_cell_id: NonBlankText | None = None
    error: ExecutionError | None = None
    warnings: list[str] = Field(default_factory=list)
    dataset_checksums: dict[NonBlankText, Sha256] = Field(default_factory=dict)
    environment: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_outcome(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at must not precede started_at")
        if self.status is VerificationStatus.PASSED and (
            self.executed_cells == 0 or self.error is not None or self.failed_cell_id is not None
        ):
            raise ValueError("passed verification requires a nonempty run without failures")
        return self

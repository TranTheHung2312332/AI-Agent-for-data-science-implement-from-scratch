from datetime import UTC, datetime
from enum import StrEnum
from pathlib import PureWindowsPath
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    model_validator,
)


def _require_nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


def _as_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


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


_Nonblank = Annotated[str, AfterValidator(_require_nonblank)]
_Timestamp = Annotated[AwareDatetime, AfterValidator(_as_utc)]
_NotebookPath = Annotated[str, AfterValidator(_validate_notebook_path)]
_Sha256 = Annotated[str, Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]+$")]
_Count = Annotated[int, Field(ge=0, strict=True)]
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


class KernelSession(_Contract):
    project_id: UUID
    notebook_id: UUID
    notebook_path: _NotebookPath
    session_id: _Nonblank
    kernel_id: _Nonblank
    kernel_name: _Nonblank
    generation: _Generation
    health: KernelHealth
    created_at: _Timestamp


class ExecutionRequest(_Contract):
    project_id: UUID
    notebook_id: UUID
    cell_id: _Nonblank
    expected_revision: _Sha256 | None = None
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
    execution_count: _Count | None = None


class ErrorOutput(_Contract):
    output_type: Literal["error"] = "error"
    ename: _Nonblank
    evalue: str
    traceback: list[str]


NotebookOutput = Annotated[
    StreamOutput | DisplayOutput | ExecuteOutput | ErrorOutput,
    Field(discriminator="output_type"),
]


class ExecutionError(_Contract):
    code: _Nonblank
    message: Annotated[_Nonblank, Field(max_length=4096)]
    ename: _Nonblank | None = None
    traceback: list[str] = Field(default_factory=list)
    retryable: bool = False


class ExecutionResult(_Contract):
    execution_id: UUID
    kernel_id: _Nonblank
    kernel_generation: _Generation
    request_msg_id: _Nonblank
    status: ExecutionStatus
    kernel_health: KernelHealth
    started_at: _Timestamp
    finished_at: _Timestamp
    duration_ms: _Duration
    execution_count: _Count | None = None
    outputs: list[NotebookOutput] = Field(default_factory=list)
    output_bytes: _Count = 0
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
    cell_id: _Nonblank
    notebook_revision_before: _Sha256
    source_sha256: _Sha256
    result: ExecutionResult | None = None
    persistence_status: PersistenceStatus = PersistenceStatus.PENDING
    notebook_revision_after: _Sha256 | None = None
    artifact_ids: list[UUID] = Field(default_factory=list)
    persistence_error: ExecutionError | None = None
    created_at: _Timestamp
    updated_at: _Timestamp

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
    failed_cell_id: _Nonblank | None = None
    stop_reason: _Nonblank | None = None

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
    source_revision: _Sha256
    status: VerificationStatus
    started_at: _Timestamp
    finished_at: _Timestamp
    duration_ms: _Duration
    verified_notebook_path: _NotebookPath | None = None
    executed_cells: _Count
    failed_cell_id: _Nonblank | None = None
    error: ExecutionError | None = None
    warnings: list[str] = Field(default_factory=list)
    dataset_checksums: dict[_Nonblank, _Sha256] = Field(default_factory=dict)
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

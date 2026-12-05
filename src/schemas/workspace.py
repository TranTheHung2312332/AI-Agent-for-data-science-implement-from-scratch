"""Define project metadata and shared rules for runtime-relative paths."""

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import PureWindowsPath
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field


def validate_runtime_path(value: str) -> str:
    """Validate a POSIX path relative to a project's runtime root."""
    if not isinstance(value, str) or "\\" in value or "\x00" in value:
        raise ValueError("must be a relative POSIX runtime path")
    if any(part in {"", ".", ".."} or PureWindowsPath(part).drive for part in value.split("/")):
        raise ValueError("must be a relative POSIX runtime path")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("runtime path must be valid UTF-8") from None
    return value


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


def _utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


def _dataset_path(value: str) -> str:
    parts = validate_runtime_path(value).split("/")
    if len(parts) < 3 or parts[:2] != ["data", "raw"]:
        raise ValueError("dataset path must be under data/raw/")
    return value


def _artifact_path(value: str) -> str:
    parts = validate_runtime_path(value).split("/")
    if len(parts) < 2 or parts[0] != "artifacts":
        raise ValueError("artifact path must be under artifacts/")
    return value


_Nonblank = Annotated[str, AfterValidator(_nonblank)]
_Timestamp = Annotated[AwareDatetime, AfterValidator(_utc)]
_SizeBytes = Annotated[int, Field(ge=0, strict=True)]
_Sha256 = Annotated[str, Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]+$")]


class _WorkspaceModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectInfo(_WorkspaceModel):
    """Persist the project UUID, display name, and creation time."""
    id: UUID
    name: _Nonblank
    created_at: _Timestamp
    schema_version: Literal[1] = 1


class DatasetInfo(_WorkspaceModel):
    """Describe an imported file relative to the runtime directory."""
    id: UUID
    project_id: UUID
    path: Annotated[str, AfterValidator(_dataset_path)]
    size_bytes: _SizeBytes
    sha256: _Sha256
    registered_at: _Timestamp
    media_type: _Nonblank | None = None


class ArtifactKind(StrEnum):
    FIGURE = "figure"
    TABLE = "table"
    MODEL = "model"
    REPORT = "report"
    OUTPUT = "output"
    OTHER = "other"


class ArtifactInfo(_WorkspaceModel):
    """Describe a runtime artifact and the optional execution that produced it."""
    id: UUID
    project_id: UUID
    path: Annotated[str, AfterValidator(_artifact_path)]
    media_type: _Nonblank
    size_bytes: _SizeBytes
    sha256: _Sha256
    created_at: _Timestamp
    notebook_id: UUID | None = None
    cell_id: _Nonblank | None = None
    execution_id: UUID | None = None
    kind: ArtifactKind

"""Define project metadata and shared rules for runtime-relative paths."""

from enum import StrEnum
from pathlib import PureWindowsPath
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from src.schemas.common import NonBlankText, NonNegativeInt, Sha256, Timestamp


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




class _WorkspaceModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectInfo(_WorkspaceModel):
    """Persist the project UUID, display name, and creation time."""
    id: UUID
    name: NonBlankText
    created_at: Timestamp
    schema_version: Literal[1] = 1


class DatasetInfo(_WorkspaceModel):
    """Describe an imported file relative to the runtime directory."""
    id: UUID
    project_id: UUID
    path: Annotated[str, AfterValidator(_dataset_path)]
    size_bytes: NonNegativeInt
    sha256: Sha256
    registered_at: Timestamp
    media_type: NonBlankText | None = None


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
    media_type: NonBlankText
    size_bytes: NonNegativeInt
    sha256: Sha256
    created_at: Timestamp
    notebook_id: UUID | None = None
    cell_id: NonBlankText | None = None
    execution_id: UUID | None = None
    kind: ArtifactKind

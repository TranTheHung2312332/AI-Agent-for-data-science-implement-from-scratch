"""Define the application views of notebook metadata and cells."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Self
from uuid import UUID

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from src.schemas.workspace import validate_runtime_path


def _notebook_path(path: str) -> str:
    path = validate_runtime_path(path)
    if not path.endswith(".ipynb"):
        raise ValueError("notebook paths must end in .ipynb")
    return path


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


def _utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


_NotebookPath = Annotated[str, AfterValidator(_notebook_path)]
_Sha256 = Annotated[str, Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]+$")]
_Count = Annotated[int, Field(ge=0, strict=True)]
_CellId = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]
_Timestamp = Annotated[AwareDatetime, AfterValidator(_utc)]


class _NotebookContract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class CellType(StrEnum):
    CODE = "code"
    MARKDOWN = "markdown"
    RAW = "raw"


class NotebookInfo(_NotebookContract):
    """Identify a project notebook and its current document revision."""
    id: UUID
    project_id: UUID
    path: _NotebookPath
    revision: _Sha256
    cell_count: _Count
    kernel_name: Annotated[str, AfterValidator(_nonblank)]
    last_modified: _Timestamp | None = None


class CellInfo(_NotebookContract):
    """Describe a stable cell ID and its position in the current revision."""
    id: _CellId
    cell_type: CellType
    source: str
    source_sha256: _Sha256
    execution_count: _Count | None = None
    has_output: bool
    index: _Count

    @model_validator(mode="after")
    def check_non_code_cell(self) -> Self:
        if self.cell_type is not CellType.CODE and (self.execution_count is not None or self.has_output):
            raise ValueError("only code cells may have output or an execution count")
        return self


class NotebookSnapshot(_NotebookContract):
    """Pair the notebook metadata with cell summaries from the same revision."""
    info: NotebookInfo
    cells: list[CellInfo]

    @model_validator(mode="after")
    def check_cells(self) -> Self:
        if self.info.cell_count != len(self.cells):
            raise ValueError("notebook cell count does not match its snapshot")
        if len({cell.id for cell in self.cells}) != len(self.cells):
            raise ValueError("notebook cells must have unique IDs")
        if any(cell.index != index for index, cell in enumerate(self.cells)):
            raise ValueError("notebook cell indices must match their order")
        return self

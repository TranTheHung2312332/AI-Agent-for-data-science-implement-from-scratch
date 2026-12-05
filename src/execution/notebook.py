"""Create, read, and mutate registered notebooks through Jupyter Contents."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any, TypeVar
from uuid import UUID, uuid4

import nbformat
from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output
from nbformat.v4.nbjson import to_notebook
from pydantic import JsonValue, TypeAdapter, ValidationError

from src.execution.jupyter import JupyterClient, JupyterError
from src.schemas.execution import NotebookOutput
from src.schemas.notebook import CellInfo, CellType, NotebookInfo, NotebookSnapshot
from src.schemas.workspace import validate_runtime_path
from src.workspace.manager import WorkspaceError, WorkspaceManager, atomic_write_json


_T = TypeVar("_T")
_NOTEBOOK_OUTPUTS = TypeAdapter(list[NotebookOutput])
_EXECUTION_METADATA = TypeAdapter(dict[str, JsonValue])


class NotebookError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = False


def _path_kind(path: str) -> str:
    try:
        path = validate_runtime_path(path)
    except (ValueError, WorkspaceError):
        raise NotebookError("INVALID_PATH", "Notebook path must be relative to the runtime root.") from None

    parts = path.split("/")
    if path.endswith(".ipynb"):
        if len(parts) >= 2 and parts[0] == "notebooks":
            return "notebooks"
        if len(parts) == 4 and parts[0] == "verification" and parts[2] == "notebooks":
            try:
                UUID(parts[1])
            except ValueError:
                pass
            else:
                return "verification"
    raise NotebookError("INVALID_PATH", "Notebook path must be an .ipynb file in an allowed notebook directory.")


def _canonical_bytes(document: NotebookNode) -> bytes:
    return json.dumps(
        document, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _find_cell(document: NotebookNode, cell_id: str) -> tuple[int, NotebookNode]:
    for index, cell in enumerate(document.cells):
        if cell.id == cell_id:
            return index, cell
    raise NotebookError("NOT_FOUND", "Notebook cell was not found.")


def _cell_info(index: int, cell: NotebookNode) -> CellInfo:
    return CellInfo(
        id=cell.id,
        cell_type=cell.cell_type,
        source=cell.source,
        source_sha256=_hash(cell.source.encode("utf-8")),
        execution_count=cell.get("execution_count"),
        has_output=bool(cell.get("outputs")),
        index=index,
    )


def _check_revision(info: NotebookInfo, expected: str | None) -> None:
    if expected is not None and info.revision != expected:
        raise NotebookError("REVISION_CONFLICT", "The notebook was changed since the expected revision.")


def _check_position(position: int, length: int) -> None:
    if type(position) is not int or not 0 <= position <= length:
        raise NotebookError("INVALID_ARGUMENT", "Cell position is outside the notebook.")


def _clear_code_cell(cell: NotebookNode) -> None:
    cell.outputs = []
    cell.execution_count = None


def _clear_notebook_outputs(document: NotebookNode) -> None:
    for cell in document.cells:
        if cell.cell_type == CellType.CODE:
            _clear_code_cell(cell)


class NotebookManager:
    """Manage notebook documents and their project-scoped registry.

    A revision covers the normalized document, including outputs and metadata.
    Callers can pass a revision from load() or inspect() to reject stale edits.
    The revision check and save are separate requests and assume one writer.
    """
    def __init__(
        self, client: JupyterClient, workspace: WorkspaceManager, *, max_notebook_bytes: int
    ) -> None:
        if max_notebook_bytes <= 0:
            raise NotebookError("INVALID_ARGUMENT", "The notebook size limit must be positive.")
        self._client = client
        self._workspace = workspace
        self._max_notebook_bytes = max_notebook_bytes
        # The REST envelope has metadata of its own and may escape Unicode in the document.
        self._max_response_bytes = 4 * max_notebook_bytes + 64 * 1024
        self._notebook_locks: dict[tuple[UUID, UUID], asyncio.Lock] = {}
        self._path_locks: dict[tuple[UUID, str], asyncio.Lock] = {}
        self._index_lock = asyncio.Lock()

    def _validate_path(self, project_id: UUID, path: str) -> None:
        _path_kind(path)
        try:
            resolved = self._workspace.resolve_runtime_path(project_id, path)
        except WorkspaceError as error:
            raise NotebookError(error.code, str(error)) from None
        if not resolved.parent.is_dir() or (resolved.exists() and not resolved.is_file()):
            raise NotebookError("INVALID_PATH", "Notebook path must have an existing directory and a file leaf.")

    def _read_index(self, project_id: UUID) -> tuple[Path, dict[UUID, str]]:
        try:
            index_path = self._workspace.control_root(project_id) / "notebooks.json"
        except WorkspaceError as error:
            raise NotebookError(error.code, str(error)) from None
        if index_path.is_symlink() or index_path.is_junction():
            raise NotebookError("INVALID_PATH", "The notebook index cannot be a symlink.")
        try:
            if not index_path.is_file():
                raise ValueError
            index = json.loads(index_path.read_bytes())
            if (
                not isinstance(index, dict)
                or type(index.get("schema_version")) is not int
                or index["schema_version"] != 1
                or not isinstance(index.get("notebooks"), dict)
            ):
                raise ValueError
            notebooks = {}
            paths = set()
            for key, value in index["notebooks"].items():
                notebook_id = UUID(key)
                if not isinstance(value, str) or notebook_id in notebooks or value in paths:
                    raise ValueError
                _path_kind(value)
                notebooks[notebook_id] = value
                paths.add(value)
        except (ValueError, OSError, NotebookError, RecursionError):
            raise NotebookError("PERSISTENCE_FAILED", "The notebook index is missing, unreadable or invalid.") from None
        return index_path, notebooks

    def _normalise_document(self, raw: dict[str, Any]) -> tuple[NotebookNode, str]:
        cells = raw.get("cells")
        major = raw.get("nbformat")
        minor = raw.get("nbformat_minor")
        if type(major) is not int or major != 4 or type(minor) is not int or minor < 5 or not isinstance(cells, list):
            raise NotebookError("INVALID_NOTEBOOK", "A notebook must use nbformat 4.5 or later within major version 4.")
        ids: set[str] = set()
        for cell in cells:
            cell_id = cell.get("id") if isinstance(cell, dict) else None
            if not isinstance(cell_id, str) or not cell_id or cell_id in ids:
                raise NotebookError("INVALID_NOTEBOOK", "Notebook cell IDs must be present and unique.")
            ids.add(cell_id)

        try:
            # nbformat rejoins split lines and drops server-injected transient trust markers.
            document = to_notebook(raw)
            encoded = _canonical_bytes(document)
            if len(encoded) > self._max_notebook_bytes:
                raise NotebookError("INVALID_NOTEBOOK", "Notebook exceeds the configured size limit.")
            nbformat.validate(document)
            for cell in document.cells:
                cell_type = CellType(cell.cell_type)
                count = cell.get("execution_count")
                if not isinstance(cell.source, str) or (
                    cell_type is CellType.CODE and count is not None and (type(count) is not int or count < 0)
                ):
                    raise ValueError
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError, nbformat.ValidationError):
            raise NotebookError("INVALID_NOTEBOOK", "Notebook document failed nbformat validation.") from None
        return document, _hash(encoded)

    def _decode_document(self, serialized: str) -> tuple[NotebookNode, str]:
        try:
            raw = json.loads(serialized)
        except (ValueError, RecursionError):
            raise NotebookError("INVALID_NOTEBOOK", "The notebook file does not contain valid JSON.") from None
        if not isinstance(raw, dict):
            raise NotebookError("INVALID_NOTEBOOK", "A notebook document must be a JSON object.")
        return self._normalise_document(raw)

    async def _fetch_document(
        self, project_id: UUID, notebook_id: UUID, path: str
    ) -> tuple[NotebookInfo, NotebookNode]:
        """Read raw notebook text so cell IDs can be checked before normalization."""
        self._validate_path(project_id, path)
        try:
            # A normal notebook GET may repair missing or duplicate cell IDs before returning them.
            model = await self._client.get_contents(path, max_bytes=self._max_response_bytes, as_file=True)
        except JupyterError as error:
            if error.code == "RESPONSE_TOO_LARGE":
                raise NotebookError("INVALID_NOTEBOOK", "Notebook response exceeds the size limit.") from None
            if error.status_code == 404 or error.code == "NOT_FOUND":
                raise NotebookError("NOT_FOUND", "The registered notebook was not found on Jupyter.") from None
            raise
        serialized = model.get("content")
        if (
            model.get("type") != "file"
            or model.get("format") != "text"
            or model.get("path", path) != path
            or not isinstance(serialized, str)
        ):
            raise NotebookError("INVALID_NOTEBOOK", "Jupyter did not return the expected notebook document.")
        document, revision = await asyncio.to_thread(self._decode_document, serialized)
        try:
            stored_id = UUID(document.metadata.dsagent.notebook_id)
            info = NotebookInfo(
                id=stored_id,
                project_id=project_id,
                path=path,
                revision=revision,
                cell_count=len(document.cells),
                kernel_name=document.metadata.kernelspec.name,
                last_modified=model.get("last_modified"),
            )
        except (ValueError, TypeError, AttributeError):
            raise NotebookError("INVALID_NOTEBOOK", "Notebook identity or kernel metadata is missing or invalid.") from None
        if stored_id != notebook_id:
            raise NotebookError("INVALID_NOTEBOOK", "Notebook ID does not match its registered identity.")
        return info, document

    async def _save_document(
        self,
        project_id: UUID,
        notebook_id: UUID,
        path: str,
        document: NotebookNode,
        revision: str,
        previous_revision: str | None = None,
    ) -> tuple[NotebookInfo, NotebookNode]:
        """Confirm the saved revision by reading it back, including after an ambiguous PUT."""
        self._validate_path(project_id, path)
        try:
            await self._client.put_contents(path, {"type": "notebook", "format": "json", "content": document})
        except JupyterError as error:
            if error.status_code is not None and error.status_code < 500:
                if error.status_code == 409:
                    raise NotebookError("REVISION_CONFLICT", "Jupyter reported a notebook write conflict.") from None
                raise
            # A network failure or server error can occur after the write was applied.

        try:
            confirmed, saved = await self._fetch_document(project_id, notebook_id, path)
        except (JupyterError, NotebookError):
            raise NotebookError("PERSISTENCE_FAILED", f"Could not confirm the notebook write at {path}.") from None
        if confirmed.revision != revision:
            if confirmed.revision == previous_revision:
                raise NotebookError("PERSISTENCE_FAILED", f"The intended notebook revision was not saved at {path}.")
            raise NotebookError("REVISION_CONFLICT", "The saved notebook differs from the intended revision.")
        return confirmed, saved

    async def _create_document(
        self, project_id: UUID, path: str, notebook_id: UUID, document: NotebookNode
    ) -> NotebookInfo:
        async with self._path_locks.setdefault((project_id, path), asyncio.Lock()):
            self._validate_path(project_id, path)
            _, notebooks = self._read_index(project_id)
            if path in notebooks.values():
                raise NotebookError("NOTEBOOK_EXISTS", "A notebook is already registered at this path.")
            document, revision = await asyncio.to_thread(self._normalise_document, document)
            try:
                await self._client.get_contents(path, content=False, max_bytes=self._max_response_bytes)
            except JupyterError as error:
                if error.status_code != 404 and error.code != "NOT_FOUND":
                    raise
            else:
                raise NotebookError("NOTEBOOK_EXISTS", "A file already exists at this notebook path on Jupyter.")

            info, _ = await self._save_document(project_id, notebook_id, path, document, revision)
            async with self._index_lock:
                try:
                    index_path, notebooks = self._read_index(project_id)
                    if path in notebooks.values() or notebook_id in notebooks:
                        raise NotebookError("REVISION_CONFLICT", "Notebook identity or path already registered.")
                    notebooks[notebook_id] = path
                    atomic_write_json(
                        index_path,
                        {"schema_version": 1, "notebooks": {str(key): value for key, value in notebooks.items()}},
                    )
                except (OSError, WorkspaceError, NotebookError):
                    raise NotebookError(
                        "PERSISTENCE_FAILED",
                        f"Notebook was saved at {path}, but its registry entry could not be written. "
                        "The file needs reconciliation before retrying.",
                    ) from None
            return info

    async def create(self, project_id: UUID, path: str, *, kernel_name: str = "python3") -> NotebookInfo:
        """Create a notebook under notebooks/ and register it after confirming the save."""
        if _path_kind(path) != "notebooks":
            raise NotebookError("INVALID_PATH", "Create notebooks under the project's notebooks directory.")
        if not isinstance(kernel_name, str) or not kernel_name.strip():
            raise NotebookError("INVALID_ARGUMENT", "Kernel name must not be blank.")
        notebook_id = uuid4()
        document = new_notebook(metadata={
            "kernelspec": {
                "name": kernel_name,
                "display_name": "Python 3" if kernel_name == "python3" else kernel_name,
                "language": "python",
            },
            "dsagent": {"notebook_id": str(notebook_id)},
        })
        return await self._create_document(project_id, path, notebook_id, document)

    async def load(self, project_id: UUID, notebook_id: UUID) -> tuple[NotebookInfo, NotebookNode]:
        """Load a registered notebook and return its metadata and validated document."""
        _, notebooks = self._read_index(project_id)
        path = notebooks.get(notebook_id)
        if path is None:
            raise NotebookError("NOT_FOUND", "Notebook is not registered in this project.")
        return await self._fetch_document(project_id, notebook_id, path)

    async def inspect(self, project_id: UUID, notebook_id: UUID) -> NotebookSnapshot:
        """Return a notebook snapshot with its revision and ordered cell summaries."""
        info, document = await self.load(project_id, notebook_id)
        cells = await asyncio.to_thread(
            lambda: [_cell_info(index, cell) for index, cell in enumerate(document.cells)]
        )
        return NotebookSnapshot(info=info, cells=cells)

    async def get_cell(self, project_id: UUID, notebook_id: UUID, cell_id: str) -> CellInfo:
        """Return the current source, position, and output summary for a cell ID."""
        _, document = await self.load(project_id, notebook_id)
        return _cell_info(*_find_cell(document, cell_id))

    async def _mutate(
        self,
        project_id: UUID,
        notebook_id: UUID,
        expected_revision: str | None,
        change: Callable[[NotebookNode], _T],
    ) -> tuple[NotebookInfo, NotebookNode, _T]:
        """Apply an edit under the notebook lock and recheck the revision before saving."""
        async with self._notebook_locks.setdefault((project_id, notebook_id), asyncio.Lock()):
            info, document = await self.load(project_id, notebook_id)
            _check_revision(info, expected_revision)
            value = change(document)
            document, revision = await asyncio.to_thread(self._normalise_document, document)
            current_info, current_document = await self._fetch_document(project_id, notebook_id, info.path)
            _check_revision(current_info, info.revision)
            if revision == info.revision:
                return current_info, current_document, value
            saved_info, saved = await self._save_document(
                project_id, notebook_id, info.path, document, revision, info.revision
            )
            return saved_info, saved, value

    async def add_cell(
        self, project_id: UUID, notebook_id: UUID, *, cell_type: CellType, source: str,
        position: int | None = None, expected_revision: str | None = None,
    ) -> CellInfo:
        """Insert a code or Markdown cell at a zero-based position and return its CellInfo."""
        if cell_type not in (CellType.CODE, CellType.MARKDOWN) or not isinstance(source, str):
            raise NotebookError("INVALID_ARGUMENT", "New cells must be code or markdown with a text source.")

        def change(document: NotebookNode) -> str:
            index = len(document.cells) if position is None else position
            _check_position(index, len(document.cells))
            factory = new_code_cell if cell_type == CellType.CODE else new_markdown_cell
            cell = factory(source=source)
            if any(existing.id == cell.id for existing in document.cells):
                cell.id = uuid4().hex
            document.cells.insert(index, cell)
            return cell.id

        _, document, cell_id = await self._mutate(project_id, notebook_id, expected_revision, change)
        return _cell_info(*_find_cell(document, cell_id))

    async def edit_cell(
        self, project_id: UUID, notebook_id: UUID, cell_id: str, *, source: str,
        expected_revision: str | None = None,
    ) -> CellInfo:
        """Replace a cell's source and clear its outputs and count when code changes."""
        if not isinstance(source, str):
            raise NotebookError("INVALID_ARGUMENT", "Cell source must be text.")

        def change(document: NotebookNode) -> None:
            _, cell = _find_cell(document, cell_id)
            if cell.source != source:
                cell.source = source
                if cell.cell_type == CellType.CODE:
                    _clear_code_cell(cell)

        _, document, _ = await self._mutate(project_id, notebook_id, expected_revision, change)
        return _cell_info(*_find_cell(document, cell_id))

    async def delete_cell(
        self, project_id: UUID, notebook_id: UUID, cell_id: str, *, expected_revision: str | None = None
    ) -> NotebookInfo:
        """Remove a cell by ID and return the updated notebook metadata."""
        def change(document: NotebookNode) -> None:
            index, _ = _find_cell(document, cell_id)
            document.cells.pop(index)

        info, _, _ = await self._mutate(project_id, notebook_id, expected_revision, change)
        return info

    async def move_cell(
        self, project_id: UUID, notebook_id: UUID, cell_id: str, *, position: int,
        expected_revision: str | None = None,
    ) -> CellInfo:
        """Move a cell to its final zero-based position and return its updated CellInfo."""
        def change(document: NotebookNode) -> None:
            index, cell = _find_cell(document, cell_id)
            _check_position(position, len(document.cells) - 1)
            document.cells.pop(index)
            document.cells.insert(position, cell)

        _, document, _ = await self._mutate(project_id, notebook_id, expected_revision, change)
        return _cell_info(*_find_cell(document, cell_id))

    async def update_outputs(
        self, project_id: UUID, notebook_id: UUID, cell_id: str, *,
        outputs: list[NotebookOutput], execution_count: int | None, expected_revision: str,
        expected_source_sha256: str, execution_metadata: dict[str, JsonValue] | None = None,
    ) -> NotebookInfo:
        """Replace a code cell's outputs with the result of an execution.

        Pass the revision and source SHA-256 captured before execution. The
        update fails if either is stale.
        """
        if not expected_revision or not expected_source_sha256:
            raise NotebookError("INVALID_ARGUMENT", "Updating outputs requires a notebook revision and source hash.")
        if execution_count is not None and (type(execution_count) is not int or execution_count < 0):
            raise NotebookError("INVALID_ARGUMENT", "Execution count must be a non-negative integer or null.")
        try:
            valid_outputs = _NOTEBOOK_OUTPUTS.validate_python(outputs)
            notebook_outputs = [new_output(**output.model_dump(mode="json")) for output in valid_outputs]
            if execution_metadata is not None:
                execution_metadata = _EXECUTION_METADATA.validate_python(execution_metadata)
        except (ValidationError, nbformat.ValidationError, TypeError, ValueError):
            raise NotebookError("INVALID_ARGUMENT", "Outputs and execution metadata must use the notebook schema.") from None

        def change(document: NotebookNode) -> None:
            _, cell = _find_cell(document, cell_id)
            if cell.cell_type != CellType.CODE:
                raise NotebookError("INVALID_ARGUMENT", "Only code cells receive execution outputs.")
            if _hash(cell.source.encode("utf-8")) != expected_source_sha256:
                raise NotebookError("REVISION_CONFLICT", "The cell source changed since execution was dispatched.")
            cell.outputs = notebook_outputs
            cell.execution_count = execution_count
            if execution_metadata is not None:
                metadata = cell.metadata.setdefault("dsagent", {})
                if not isinstance(metadata, dict):
                    raise NotebookError("INVALID_NOTEBOOK", "Cell dsagent metadata must be a JSON object.")
                metadata["last_execution"] = execution_metadata

        info, _, _ = await self._mutate(project_id, notebook_id, expected_revision, change)
        return info

    async def clear_outputs(
        self, project_id: UUID, notebook_id: UUID, *, expected_revision: str | None = None
    ) -> NotebookInfo:
        """Clear all code-cell outputs and reset their execution counts."""
        info, _, _ = await self._mutate(project_id, notebook_id, expected_revision, _clear_notebook_outputs)
        return info

    async def clone_for_verification(
        self, project_id: UUID, notebook_id: UUID, *, destination: str, expected_revision: str
    ) -> NotebookInfo:
        """Copy a revision to a verification notebook with a fresh notebook ID.

        Preserve the cell IDs and clear the code outputs and execution counts.
        """
        if _path_kind(destination) != "verification":
            raise NotebookError("INVALID_PATH", "Verification clones must be under a verification notebook directory.")
        if not expected_revision:
            raise NotebookError("INVALID_ARGUMENT", "Verification clone requires a source revision.")
        async with self._notebook_locks.setdefault((project_id, notebook_id), asyncio.Lock()):
            source, document = await self.load(project_id, notebook_id)
            _check_revision(source, expected_revision)
            clone = await asyncio.to_thread(deepcopy, document)
            clone_id = uuid4()
            clone.metadata.dsagent.notebook_id = str(clone_id)
            _clear_notebook_outputs(clone)
            current, _ = await self._fetch_document(project_id, notebook_id, source.path)
            _check_revision(current, source.revision)
            return await self._create_document(project_id, destination, clone_id, clone)

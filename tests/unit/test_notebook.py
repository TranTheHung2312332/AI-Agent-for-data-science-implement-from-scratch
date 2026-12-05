import json
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

import nbformat
import pytest

from src.execution.jupyter import JupyterClient, JupyterError
from src.execution.notebook import NotebookError, NotebookManager
from src.schemas.execution import StreamOutput
from src.schemas.notebook import CellType
from src.workspace.manager import WorkspaceManager


_NOTEBOOK = "notebooks/analysis.ipynb"


class ContentsDouble:
    def __init__(self, runtime_root: Path) -> None:
        self.runtime_root = runtime_root
        self.documents: dict[str, dict[str, Any]] = {}
        self.reads: list[tuple[str, int | None]] = []
        self.put_count = 0
        self.external_edit_on_read: tuple[str, int, str] | None = None
        self.put_failure: str | None = None

    async def get_contents(
        self,
        path: str,
        *,
        content: bool = True,
        max_bytes: int | None = None,
        as_file: bool = False,
    ) -> dict[str, Any]:
        if path not in self.documents:
            if (self.runtime_root / path).is_dir():
                return {"path": path, "type": "directory", "format": "json", "content": []}
            raise JupyterError("NOT_FOUND", "Missing test content", status_code=404)
        if content:
            self.reads.append((path, max_bytes))
            if self.external_edit_on_read is not None:
                edit_path, read_count, source = self.external_edit_on_read
                if path == edit_path and len(self.reads) == read_count:
                    self.documents[path]["cells"][0]["source"] = source
        if as_file:
            assert content
            return {
                "path": path,
                "name": Path(path).name,
                "type": "file",
                "format": "text",
                "content": json.dumps(self.documents[path]),
                "last_modified": "2026-01-01T00:00:00Z",
            }
        return self.model(path, content=content)

    async def put_contents(self, path: str, model: dict[str, Any]) -> dict[str, Any]:
        assert (model["type"], model["format"]) == ("notebook", "json")
        self.put_count += 1
        if self.put_failure != "before_write":
            self.documents[path] = deepcopy(model["content"])
        if self.put_failure is not None:
            raise JupyterError("CONNECTION_FAILED", "Lost the PUT response")
        return self.model(path, content=False)

    def model(self, path: str, *, content: bool) -> dict[str, Any]:
        return {
            "path": path,
            "name": Path(path).name,
            "type": "notebook",
            "format": "json" if content else None,
            "content": deepcopy(self.documents[path]) if content else None,
            "last_modified": "2026-01-01T00:00:00Z",
        }


@dataclass
class Sandbox:
    project_id: UUID
    workspace: WorkspaceManager
    contents: ContentsDouble
    notebooks: NotebookManager


@pytest.fixture
def sandbox(tmp_path: Path) -> Sandbox:
    workspace = WorkspaceManager(tmp_path)
    project = workspace.create_project("Notebook tests")
    contents = ContentsDouble(workspace.runtime_root(project.id))
    notebooks = NotebookManager(cast(JupyterClient, contents), workspace, max_notebook_bytes=65536)
    return Sandbox(project.id, workspace, contents, notebooks)


@pytest.mark.asyncio
async def test_cell_crud_preserves_id_and_notebook_registration(sandbox: Sandbox) -> None:
    notebooks, project_id = sandbox.notebooks, sandbox.project_id
    info = await notebooks.create(project_id, _NOTEBOOK)
    assert info.path == _NOTEBOOK
    assert info.cell_count == 0

    markdown = await notebooks.add_cell(
        project_id, info.id, cell_type=CellType.MARKDOWN, source="# Analysis"
    )
    code = await notebooks.add_cell(
        project_id, info.id, cell_type=CellType.CODE, source="x = 2\nx + 1", position=0
    )
    assert code.id != markdown.id
    before_move = await notebooks.inspect(project_id, info.id)
    assert [cell.id for cell in before_move.cells] == [code.id, markdown.id]

    moved = await notebooks.move_cell(
        project_id, info.id, code.id, position=1, expected_revision=before_move.info.revision
    )
    assert moved.id == code.id
    assert moved.index == 1
    after_move = await notebooks.inspect(project_id, info.id)
    edited = await notebooks.edit_cell(
        project_id, info.id, code.id, source="x = 3\nx + 1", expected_revision=after_move.info.revision
    )
    assert edited.id == code.id
    assert edited.index == 1
    assert edited.source_sha256 == sha256(edited.source.encode()).hexdigest()
    deleted = await notebooks.delete_cell(project_id, info.id, markdown.id)

    reopened = NotebookManager(
        cast(JupyterClient, sandbox.contents),
        WorkspaceManager(sandbox.workspace.control_root(project_id).parent.parent),
        max_notebook_bytes=65536,
    )
    actual_info, document = await reopened.load(project_id, info.id)
    assert actual_info == deleted
    assert actual_info.revision != info.revision
    assert document.metadata.dsagent.notebook_id == str(info.id)
    assert [cell.id for cell in document.cells] == [code.id]
    assert (await reopened.get_cell(project_id, info.id, code.id)).source == edited.source
    nbformat.validate(document)

    canonical = json.dumps(
        document, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    assert actual_info.revision == sha256(canonical.encode()).hexdigest()


@pytest.mark.asyncio
async def test_updates_outputs_and_clears_only_edited_code(sandbox: Sandbox) -> None:
    notebooks, project_id = sandbox.notebooks, sandbox.project_id
    info = await notebooks.create(project_id, _NOTEBOOK)
    first = await notebooks.add_cell(project_id, info.id, cell_type=CellType.CODE, source="print(2)")
    second = await notebooks.add_cell(project_id, info.id, cell_type=CellType.CODE, source="print(7)")
    stored = sandbox.contents.documents[_NOTEBOOK]
    stored["cells"][0]["metadata"]["custom"] = {"keep": True}
    raw = nbformat.v4.new_raw_cell("Existing raw content")
    stored["cells"].append(raw)

    revision = (await notebooks.inspect(project_id, info.id)).info.revision
    for cell, text_value in ((first, "2\n"), (second, "7\n")):
        updated = await notebooks.update_outputs(
            project_id,
            info.id,
            cell.id,
            outputs=[StreamOutput(name="stdout", text=text_value)],
            execution_count=2,
            expected_revision=revision,
            expected_source_sha256=cell.source_sha256,
            execution_metadata={"status": "success"},
        )
        revision = updated.revision

    _, document = await notebooks.load(project_id, info.id)
    assert document.cells[0].outputs[0].text == "2\n"
    assert document.cells[0].metadata.custom == {"keep": True}
    assert document.cells[0].metadata.dsagent.last_execution == {"status": "success"}
    unchanged_raw = await notebooks.get_cell(project_id, info.id, raw.id)
    assert unchanged_raw.cell_type == CellType.RAW
    assert unchanged_raw.execution_count is None
    assert not unchanged_raw.has_output

    with pytest.raises(NotebookError):
        await notebooks.add_cell(project_id, info.id, cell_type=CellType.RAW, source="New raw")
    with pytest.raises(NotebookError):
        await notebooks.update_outputs(
            project_id,
            info.id,
            raw.id,
            outputs=[],
            execution_count=None,
            expected_revision=revision,
            expected_source_sha256=unchanged_raw.source_sha256,
        )

    edited = await notebooks.edit_cell(project_id, info.id, first.id, source="print(3)")
    assert edited.id == first.id
    assert edited.execution_count is None
    assert not edited.has_output
    retained = await notebooks.get_cell(project_id, info.id, second.id)
    assert retained.execution_count == 2
    assert retained.has_output
    await notebooks.clear_outputs(project_id, info.id)
    assert all(not cell.has_output for cell in (await notebooks.inspect(project_id, info.id)).cells)


@pytest.mark.asyncio
async def test_rejects_stale_revision_and_changed_source_without_put(sandbox: Sandbox) -> None:
    notebooks, project_id = sandbox.notebooks, sandbox.project_id
    info = await notebooks.create(project_id, _NOTEBOOK)
    cell = await notebooks.add_cell(project_id, info.id, cell_type=CellType.CODE, source="x = 1")
    snapshot = await notebooks.inspect(project_id, info.id)
    writes = sandbox.contents.put_count

    with pytest.raises(NotebookError) as stale:
        await notebooks.edit_cell(
            project_id, info.id, cell.id, source="x = 2", expected_revision=info.revision
        )
    assert stale.value.code == "REVISION_CONFLICT"

    with pytest.raises(NotebookError) as mismatch:
        await notebooks.update_outputs(
            project_id,
            info.id,
            cell.id,
            outputs=[],
            execution_count=1,
            expected_revision=snapshot.info.revision,
            expected_source_sha256=sha256(b"stale source").hexdigest(),
        )
    assert mismatch.value.code == "REVISION_CONFLICT"

    sandbox.contents.external_edit_on_read = (_NOTEBOOK, len(sandbox.contents.reads) + 2, "external = 3")
    with pytest.raises(NotebookError) as concurrent:
        await notebooks.edit_cell(
            project_id, info.id, cell.id, source="x = 4", expected_revision=snapshot.info.revision
        )
    assert concurrent.value.code == "REVISION_CONFLICT"
    assert sandbox.contents.put_count == writes
    assert (await notebooks.get_cell(project_id, info.id, cell.id)).source == "external = 3"


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_ids", ["missing", "duplicate"])
async def test_rejects_invalid_document_cell_ids_without_repair(
    sandbox: Sandbox, invalid_ids: str
) -> None:
    notebooks, project_id = sandbox.notebooks, sandbox.project_id
    info = await notebooks.create(project_id, _NOTEBOOK)
    first = nbformat.v4.new_code_cell("print(2)")
    other = nbformat.v4.new_code_cell("print(4)")
    if invalid_ids == "missing":
        other.pop("id")
    else:
        other.id = first.id
    sandbox.contents.documents[_NOTEBOOK]["cells"] = [first, other]

    with pytest.raises(NotebookError) as invalid:
        await notebooks.load(project_id, info.id)
    assert invalid.value.code == "INVALID_NOTEBOOK"
    assert sandbox.contents.put_count == 1


@pytest.mark.asyncio
async def test_checks_serialized_size_before_upload_and_bounds_contents_read(sandbox: Sandbox) -> None:
    project_id = sandbox.project_id
    info = await sandbox.notebooks.create(project_id, _NOTEBOOK)
    notebooks = NotebookManager(
        cast(JupyterClient, sandbox.contents), sandbox.workspace, max_notebook_bytes=512
    )
    initial_writes = sandbox.contents.put_count
    oversized = "á" * 512

    with pytest.raises(NotebookError) as upload:
        await notebooks.add_cell(project_id, info.id, cell_type=CellType.CODE, source=oversized)
    assert upload.value.code == "INVALID_NOTEBOOK"
    assert sandbox.contents.put_count == initial_writes

    sandbox.contents.documents[_NOTEBOOK]["cells"] = [nbformat.v4.new_code_cell(oversized)]
    with pytest.raises(NotebookError) as download:
        await notebooks.load(project_id, info.id)
    assert download.value.code == "INVALID_NOTEBOOK"
    assert sandbox.contents.reads[-1][1] is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["after_write", "before_write"])
async def test_reconciles_ambiguous_put_with_readback_without_retry(
    sandbox: Sandbox, phase: str
) -> None:
    notebooks, project_id = sandbox.notebooks, sandbox.project_id
    info = await notebooks.create(project_id, _NOTEBOOK)
    writes = sandbox.contents.put_count
    sandbox.contents.put_failure = phase

    if phase == "after_write":
        added = await notebooks.add_cell(project_id, info.id, cell_type=CellType.MARKDOWN, source="# Test")
        assert (await notebooks.get_cell(project_id, info.id, added.id)).source == "# Test"
    else:
        with pytest.raises(NotebookError):
            await notebooks.add_cell(project_id, info.id, cell_type=CellType.MARKDOWN, source="# Test")
        assert (await notebooks.inspect(project_id, info.id)).cells == []
    assert sandbox.contents.put_count == writes + 1


@pytest.mark.asyncio
async def test_clone_keeps_source_and_cell_ids_with_empty_outputs(sandbox: Sandbox) -> None:
    notebooks, project_id = sandbox.notebooks, sandbox.project_id
    info = await notebooks.create(project_id, _NOTEBOOK)
    cell = await notebooks.add_cell(project_id, info.id, cell_type=CellType.CODE, source="print(6)")
    original = await notebooks.inspect(project_id, info.id)
    saved = await notebooks.update_outputs(
        project_id,
        info.id,
        cell.id,
        outputs=[StreamOutput(name="stdout", text="6\n")],
        execution_count=1,
        expected_revision=original.info.revision,
        expected_source_sha256=cell.source_sha256,
    )
    destination = f"verification/{uuid4()}/notebooks/analysis.ipynb"
    (sandbox.workspace.runtime_root(project_id) / destination).parent.mkdir(parents=True)
    clone = await notebooks.clone_for_verification(
        project_id, info.id, destination=destination, expected_revision=saved.revision
    )

    assert clone.id != info.id
    clone_cell = await notebooks.get_cell(project_id, clone.id, cell.id)
    assert clone_cell.source == cell.source
    assert clone_cell.execution_count is None
    assert not clone_cell.has_output
    assert (await notebooks.inspect(project_id, info.id)).info.revision == saved.revision
    assert (await notebooks.get_cell(project_id, info.id, cell.id)).has_output

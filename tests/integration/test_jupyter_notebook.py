import asyncio
import json
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote
from uuid import UUID, uuid4

import httpx
import nbformat
import pytest
import pytest_asyncio
from pydantic import SecretStr

from src.execution.jupyter import JupyterClient, JupyterError
from src.execution.kernel import KernelExecutor
from src.execution.notebook import NotebookError, NotebookManager
from src.schemas.execution import ExecutionStatus, StreamOutput
from src.schemas.notebook import CellType, NotebookInfo
from src.workspace.manager import WorkspaceManager


pytestmark = pytest.mark.integration


@dataclass(frozen=True)
class Server:
    base_url: str
    token: SecretStr
    workspace_root: Path
    project_id: UUID


@dataclass(frozen=True)
class LiveNotebooks:
    server: Server
    client: JupyterClient
    manager: NotebookManager


@pytest.fixture
def notebook_server() -> Server:
    url = os.getenv("DSA_TEST_JUPYTER_URL")
    token = os.getenv("DSA_TEST_JUPYTER_TOKEN")
    workspace_root = os.getenv("DSA_TEST_WORKSPACE_ROOT")
    project = os.getenv("DSA_TEST_PROJECT_ID")
    if not (url and token and workspace_root and project):
        pytest.skip(
            "Set DSA_TEST_JUPYTER_URL, DSA_TEST_JUPYTER_TOKEN, DSA_TEST_WORKSPACE_ROOT "
            "and DSA_TEST_PROJECT_ID for a dedicated project test server"
        )
    return Server(url, SecretStr(token), Path(workspace_root).resolve(strict=True), UUID(project))


@pytest_asyncio.fixture
async def live_notebooks(notebook_server: Server) -> AsyncIterator[LiveNotebooks]:
    workspace = WorkspaceManager(notebook_server.workspace_root)
    runtime_root = workspace.runtime_root(notebook_server.project_id)
    async with JupyterClient(
        base_url=notebook_server.base_url,
        token=notebook_server.token,
        http_timeout=20,
        max_ws_message_bytes=16 * 1024 * 1024,
    ) as client:
        await client.health_check()
        # Validate the server root before creating anything through the remote API.
        nonce = uuid4().hex
        sentinel = runtime_root / f"dsa-m3-root-{nonce}.txt"
        with sentinel.open("x", encoding="utf-8") as file:
            file.write(nonce)
        try:
            assert (await client.get_contents(sentinel.name))["content"] == nonce
        finally:
            sentinel.unlink(missing_ok=True)
        yield LiveNotebooks(
            notebook_server,
            client,
            NotebookManager(client, workspace, max_notebook_bytes=1024 * 1024),
        )


@pytest_asyncio.fixture
async def owned_notebook(live_notebooks: LiveNotebooks) -> AsyncIterator[NotebookInfo]:
    path = f"notebooks/m3 test {uuid4().hex}.ipynb"
    try:
        yield await live_notebooks.manager.create(live_notebooks.server.project_id, path)
    finally:
        await live_notebooks.client.delete_contents(path)
        with pytest.raises(JupyterError) as after_delete:
            await live_notebooks.client.get_contents(path, content=False)
        assert after_delete.value.status_code == 404


@pytest.mark.asyncio
async def test_real_notebook_crud_and_persisted_kernel_output(
    live_notebooks: LiveNotebooks, owned_notebook: NotebookInfo
) -> None:
    context = live_notebooks
    project_id, notebook_id = context.server.project_id, owned_notebook.id
    markdown = await context.manager.add_cell(
        project_id, notebook_id, cell_type=CellType.MARKDOWN, source="# Integration"
    )
    code = await context.manager.add_cell(
        project_id, notebook_id, cell_type=CellType.CODE, source="print(2)", position=0
    )
    moved = await context.manager.move_cell(project_id, notebook_id, code.id, position=1)
    assert moved.id == code.id
    assert moved.index == 1
    after_move = await context.manager.inspect(project_id, notebook_id)
    assert [cell.id for cell in after_move.cells] == [markdown.id, code.id]

    edited = await context.manager.edit_cell(
        project_id, notebook_id, code.id, source="print(19 + 4)", expected_revision=after_move.info.revision
    )
    assert edited.id == code.id
    latest = await context.manager.delete_cell(project_id, notebook_id, markdown.id)

    kernel_id = (await context.client.start_kernel("python3", path="notebooks"))["id"]
    try:
        async with asyncio.timeout(65):
            executor = KernelExecutor(
                context.client, ready_timeout=40, interrupt_grace=5, max_output_bytes=1024 * 1024
            )
            result = await executor.execute(
                kernel_id=kernel_id,
                kernel_generation=1,
                execution_id=uuid4(),
                code=edited.source,
                timeout_seconds=15,
            )
        assert result.status == ExecutionStatus.SUCCESS
        assert result.execution_count is not None
        assert any(
            isinstance(output, StreamOutput) and output.text == "23\n" for output in result.outputs
        )
        await context.manager.update_outputs(
            project_id,
            notebook_id,
            edited.id,
            outputs=result.outputs,
            execution_count=result.execution_count,
            expected_revision=latest.revision,
            expected_source_sha256=edited.source_sha256,
        )
    finally:
        await context.client.shutdown_kernel(kernel_id)

    reopened = NotebookManager(
        context.client, WorkspaceManager(context.server.workspace_root), max_notebook_bytes=1024 * 1024
    )
    persisted, notebook = await reopened.load(project_id, notebook_id)
    stored = await context.client.get_contents(persisted.path)
    nbformat.validate(nbformat.from_dict(stored["content"]))
    assert [(cell.id, cell.source) for cell in notebook.cells] == [(edited.id, edited.source)]
    assert notebook.cells[0].execution_count == result.execution_count
    assert notebook.cells[0].outputs[0].text == "23\n"


@pytest.mark.asyncio
async def test_real_notebook_revision_conflict_preserves_external_edit(
    live_notebooks: LiveNotebooks, owned_notebook: NotebookInfo
) -> None:
    project_id, notebook_id = live_notebooks.server.project_id, owned_notebook.id
    cell = await live_notebooks.manager.add_cell(
        project_id, notebook_id, cell_type=CellType.MARKDOWN, source="Original"
    )
    original, external = await live_notebooks.manager.load(project_id, notebook_id)
    external.cells[0].source = "Another writer's revision"
    await live_notebooks.client.put_contents(
        original.path, {"type": "notebook", "format": "json", "content": external}
    )

    with pytest.raises(NotebookError) as conflict:
        await live_notebooks.manager.edit_cell(
            project_id, notebook_id, cell.id, source="Stale revision", expected_revision=original.revision
        )
    assert conflict.value.code == "REVISION_CONFLICT"
    actual = await live_notebooks.manager.get_cell(project_id, notebook_id, cell.id)
    assert actual.source == "Another writer's revision"


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_ids", ["missing", "duplicate"])
async def test_rejects_invalid_persisted_cell_ids_without_modifying_the_file(
    live_notebooks: LiveNotebooks, owned_notebook: NotebookInfo, invalid_ids: str
) -> None:
    project_id = live_notebooks.server.project_id
    path, notebook_id = owned_notebook.path, owned_notebook.id
    _, document = await live_notebooks.manager.load(project_id, notebook_id)
    first = nbformat.v4.new_code_cell("print(1)")
    other = nbformat.v4.new_markdown_cell("Preserve this file")
    if invalid_ids == "missing":
        other.pop("id")
    else:
        other.id = first.id
    document.cells = [first, other]
    invalid_file = json.dumps(document, ensure_ascii=False)
    await live_notebooks.client.put_contents(
        path, {"type": "file", "format": "text", "content": invalid_file}
    )
    assert (await live_notebooks.client.get_contents(path, as_file=True))["content"] == invalid_file

    with pytest.raises(NotebookError) as invalid:
        await live_notebooks.manager.load(project_id, notebook_id)
    assert invalid.value.code == "INVALID_NOTEBOOK"
    assert (await live_notebooks.client.get_contents(path, as_file=True))["content"] == invalid_file


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("DSA_TEST_JUPYTERLAB") != "1",
    reason="Set DSA_TEST_JUPYTERLAB=1 on a test server with JupyterLab enabled",
)
async def test_lab_tree_resolves_registered_notebook(
    live_notebooks: LiveNotebooks, owned_notebook: NotebookInfo
) -> None:
    settings = live_notebooks.server
    route = "lab/tree/" + "/".join(quote(segment, safe="") for segment in owned_notebook.path.split("/"))
    async with httpx.AsyncClient(
        base_url=settings.base_url,
        headers={"Authorization": f"token {settings.token.get_secret_value()}"},
        timeout=20,
        trust_env=False,
    ) as browser:
        page = await browser.get(route)
    assert page.status_code == 200
    assert page.headers.get("content-type", "").startswith("text/html")
    assert "jupyter-config-data" in page.text

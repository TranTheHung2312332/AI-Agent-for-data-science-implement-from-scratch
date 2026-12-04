import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import nbformat
import pytest
import pytest_asyncio
from pydantic import SecretStr

from src.execution.jupyter import JupyterClient, JupyterError
from src.execution.kernel import KernelExecutor
from src.schemas.execution import ExecutionResult, ExecutionStatus, KernelHealth, StreamOutput

pytestmark = pytest.mark.integration

_FRAME_LIMIT = 16 * 1024 * 1024
_PNG_PIXEL = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/"
    "AAX+Av4N70a4AAAAAElFTkSuQmCC"
)


@pytest.fixture
def server_settings() -> tuple[str, SecretStr, Path]:
    url = os.getenv("DSA_TEST_JUPYTER_URL")
    token = os.getenv("DSA_TEST_JUPYTER_TOKEN")
    runtime_root = os.getenv("DSA_TEST_RUNTIME_ROOT")
    if not (url and token and runtime_root):
        pytest.skip(
            "Set DSA_TEST_JUPYTER_URL, DSA_TEST_JUPYTER_TOKEN and DSA_TEST_RUNTIME_ROOT "
            "for a dedicated test server"
        )
    root = Path(runtime_root).resolve(strict=True)
    assert root.is_dir()
    return url, SecretStr(token), root


@pytest_asyncio.fixture
async def client(server_settings: tuple[str, SecretStr, Path]) -> AsyncIterator[JupyterClient]:
    url, token, _ = server_settings
    async with JupyterClient(
        base_url=url, token=token, http_timeout=15, max_ws_message_bytes=_FRAME_LIMIT
    ) as client:
        yield client


@pytest_asyncio.fixture
async def kernel_id(client: JupyterClient) -> AsyncIterator[str]:
    kernel_id = (await client.start_kernel("python3"))["id"]
    try:
        yield kernel_id
    finally:
        await _assert_kernel_removed(client, kernel_id)


async def _assert_kernel_removed(client: JupyterClient, kernel_id: str) -> None:
    await client.shutdown_kernel(kernel_id)
    with pytest.raises(JupyterError) as gone:
        await client.get_kernel(kernel_id)
    assert gone.value.status_code == 404


def _executor(client: JupyterClient, *, output_bytes: int = 4 * 1024 * 1024) -> KernelExecutor:
    return KernelExecutor(
        client, ready_timeout=30, interrupt_grace=4, max_output_bytes=output_bytes
    )


async def _execute(
    executor: KernelExecutor,
    kernel_id: str,
    code: str,
    *,
    generation: int = 1,
    timeout: float = 10,
) -> ExecutionResult:
    async with asyncio.timeout(50):
        return await executor.execute(
            kernel_id=kernel_id,
            kernel_generation=generation,
            execution_id=uuid4(),
            code=code,
            timeout_seconds=timeout,
        )


def _stream(result: ExecutionResult, name: str = "stdout") -> str:
    return "".join(
        output.text
        for output in result.outputs
        if isinstance(output, StreamOutput) and output.name == name
    )


def _validate_notebook_outputs(result: ExecutionResult) -> None:
    outputs = [nbformat.from_dict(output.model_dump(mode="json")) for output in result.outputs]
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(outputs=outputs, execution_count=result.execution_count)]
    )
    nbformat.validate(notebook)


@pytest.mark.asyncio
async def test_authentication_and_shared_root(
    client: JupyterClient, server_settings: tuple[str, SecretStr, Path]
) -> None:
    url, _, root = server_settings
    assert await client.health_check()
    async with JupyterClient(
        base_url=url,
        token=SecretStr(uuid4().hex),
        http_timeout=10,
        max_ws_message_bytes=_FRAME_LIMIT,
    ) as invalid_client:
        with pytest.raises(JupyterError) as rejected:
            await invalid_client.health_check()
        assert rejected.value.code == "AUTH_FAILED"

    nonce = uuid4().hex
    sentinel = root / f"dsa-runtime-test-{nonce}.txt"
    with sentinel.open("x", encoding="utf-8") as file:
        file.write(nonce)
    try:
        model = await client.get_contents(sentinel.name)
        assert model["content"] == nonce
    finally:
        sentinel.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_owned_kernel_smoke_and_cleanup(client: JupyterClient) -> None:
    unrelated_kernel = (await client.start_kernel("python3"))["id"]
    try:
        owned_kernel = (await client.start_kernel("python3"))["id"]
        try:
            assert unrelated_kernel != owned_kernel
            result = await _execute(_executor(client), owned_kernel, "print(1 + 1)")
            assert result.status is ExecutionStatus.SUCCESS
            assert result.kernel_health is KernelHealth.READY
            assert _stream(result) == "2\n"
        finally:
            if owned_kernel != unrelated_kernel:
                await _assert_kernel_removed(client, owned_kernel)
        assert (await client.get_kernel(unrelated_kernel))["id"] == unrelated_kernel
    finally:
        await _assert_kernel_removed(client, unrelated_kernel)


@pytest.mark.asyncio
async def test_state_expression_python_error_and_recovery(
    client: JupyterClient, kernel_id: str
) -> None:
    executor = _executor(client)
    saved = await _execute(executor, kernel_id, "x = 100")
    assert saved.status is ExecutionStatus.SUCCESS
    result = await _execute(executor, kernel_id, "print(x)\n2 + 3")
    assert result.status is ExecutionStatus.SUCCESS
    assert _stream(result) == "100\n"
    expression = next(
        output for output in result.outputs if output.output_type == "execute_result"
    )
    assert expression.data["text/plain"] == "5"
    assert saved.execution_count is not None
    assert result.execution_count is not None
    assert result.execution_count > saved.execution_count
    assert expression.execution_count == result.execution_count
    _validate_notebook_outputs(result)

    failure = await _execute(executor, kernel_id, "1 / 0")
    assert failure.status is ExecutionStatus.ERROR
    assert failure.kernel_health is KernelHealth.READY
    assert failure.error is not None
    assert failure.error.code == "PYTHON_ERROR"
    errors = [output for output in failure.outputs if output.output_type == "error"]
    assert len(errors) == 1
    assert errors[0].ename == "ZeroDivisionError"
    _validate_notebook_outputs(failure)

    recovered = await _execute(executor, kernel_id, "print(x)")
    assert recovered.status is ExecutionStatus.SUCCESS
    assert _stream(recovered) == "100\n"


@pytest.mark.asyncio
async def test_rich_mime_streams_clear_and_update_display(
    client: JupyterClient, kernel_id: str
) -> None:
    code = f"""\
import sys
from IPython.display import clear_output, display

print("discard this stream", flush=True)
clear_output(wait=True)
handle = display({{"text/plain": "old value"}}, raw=True, display_id=True)
handle.update(
    {{"text/plain": "new value", "text/html": "<b>new value</b>", "image/png": {_PNG_PIXEL!r}}},
    raw=True,
)
print("stdout", flush=True)
print("stderr", file=sys.stderr, flush=True)
"""
    result = await _execute(_executor(client), kernel_id, code)
    assert result.status is ExecutionStatus.SUCCESS
    assert _stream(result) == "stdout\n"
    assert _stream(result, "stderr") == "stderr\n"
    displays = [output for output in result.outputs if output.output_type == "display_data"]
    assert len(displays) == 1
    assert displays[0].data == {
        "text/plain": "new value",
        "text/html": "<b>new value</b>",
        "image/png": _PNG_PIXEL,
    }
    _validate_notebook_outputs(result)


@pytest.mark.asyncio
async def test_timeout_quarantines_generation_then_restart_resets_state(
    client: JupyterClient, kernel_id: str
) -> None:
    executor = _executor(client)
    saved = await _execute(executor, kernel_id, "prior_value = 100")
    assert saved.status is ExecutionStatus.SUCCESS

    expired = await _execute(executor, kernel_id, "import time\ntime.sleep(30)", timeout=0.5)
    assert expired.status is ExecutionStatus.TIMEOUT
    assert expired.kernel_health is KernelHealth.NEEDS_RESTART
    assert expired.error is not None
    assert expired.error.code == "EXECUTION_TIMEOUT"
    assert expired.error.retryable is False

    blocked = await _execute(executor, kernel_id, "print('must not run')")
    assert blocked.status is not ExecutionStatus.SUCCESS
    assert blocked.kernel_health is KernelHealth.NEEDS_RESTART
    assert not blocked.outputs

    restarted_id = (await client.restart_kernel(kernel_id))["id"]
    try:
        clean = await _execute(
            executor, restarted_id, "print('prior_value' in globals())", generation=2
        )
        assert clean.status is ExecutionStatus.SUCCESS
        assert clean.kernel_generation == 2
        assert _stream(clean) == "False\n"
    finally:
        if restarted_id != kernel_id:
            await _assert_kernel_removed(client, restarted_id)


class _ObservedChannels:
    def __init__(self, connection: Any, started: asyncio.Event) -> None:
        self._connection = connection
        self._started = started

    async def send(self, message: dict) -> None:
        await self._connection.send(message)

    async def recv(self) -> dict:
        message = await self._connection.recv()
        if message.get("header", {}).get("msg_type") == "execute_input":
            self._started.set()
        return message


class _ObservedClient(JupyterClient):
    def __init__(self, started: asyncio.Event, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._started = started

    @asynccontextmanager
    async def connect_channels(
        self, kernel_id: str, *, client_session_id: str
    ) -> AsyncIterator[_ObservedChannels]:
        async with super().connect_channels(
            kernel_id, client_session_id=client_session_id
        ) as connection:
            yield _ObservedChannels(connection, self._started)


@pytest.mark.asyncio
async def test_owned_kernel_loss_after_dispatch(
    client: JupyterClient, kernel_id: str, server_settings: tuple[str, SecretStr, Path]
) -> None:
    url, token, _ = server_settings
    started = asyncio.Event()
    async with _ObservedClient(
        started,
        base_url=url,
        token=token,
        http_timeout=15,
        max_ws_message_bytes=_FRAME_LIMIT,
    ) as observed_client:
        executor = _executor(observed_client)
        task = asyncio.create_task(
            _execute(executor, kernel_id, "import time\ntime.sleep(30)", timeout=20)
        )
        try:
            async with asyncio.timeout(30):
                await started.wait()
                await client.shutdown_kernel(kernel_id)
                result = await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        assert result.status in (ExecutionStatus.KERNEL_DEAD, ExecutionStatus.UNKNOWN)
        assert result.kernel_health is not KernelHealth.READY
        assert result.error is not None
        assert result.error.retryable is False


@pytest.mark.asyncio
async def test_output_and_frame_limits(
    client: JupyterClient, kernel_id: str, server_settings: tuple[str, SecretStr, Path]
) -> None:
    capped = await _execute(
        _executor(client, output_bytes=512),
        kernel_id,
        "for i in range(16):\n    print('é' * 128, flush=True)",
    )
    assert capped.status is ExecutionStatus.SUCCESS
    assert capped.truncated
    assert 0 < capped.output_bytes <= 512
    assert len(_stream(capped)) < 16 * 129
    _validate_notebook_outputs(capped)

    url, token, _ = server_settings
    async with JupyterClient(
        base_url=url, token=token, http_timeout=15, max_ws_message_bytes=8192
    ) as limited_client:
        oversized = await _execute(_executor(limited_client), kernel_id, "print('x' * 65536)")
    assert oversized.status in (ExecutionStatus.PROTOCOL_ERROR, ExecutionStatus.UNKNOWN)
    assert oversized.kernel_health is not KernelHealth.READY
    assert oversized.error is not None
    assert oversized.error.code == "FRAME_TOO_LARGE"

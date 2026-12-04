from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast
from unittest import IsolatedAsyncioTestCase
from uuid import uuid4

from src.execution.jupyter import JupyterClient, JupyterError
from src.execution.kernel import KernelExecutor
from src.schemas.execution import ExecutionResult, ExecutionStatus, KernelHealth


def message(
    parent: str, channel: str, kind: str, **content: Any
) -> dict[str, Any]:
    return {
        "parent_header": {"msg_id": parent},
        "header": {"msg_type": kind},
        "channel": channel,
        "content": content,
    }


class _Channel:
    def __init__(self, events: list[tuple[str, str, dict[str, Any]]], *, fault: str = "") -> None:
        self.events = events
        self.frames: deque[dict[str, Any]] = deque()
        self.sent: list[dict[str, Any]] = []
        self.dispatched = asyncio.Event()
        self.execute_id = ""
        self.closed = False
        self.fault = fault

    async def send(self, request: dict[str, Any]) -> None:
        self.sent.append(request)
        header = request["header"]
        request_id = header["msg_id"]
        if header["msg_type"] == "kernel_info_request":
            if self.fault == "before_dispatch":
                raise JupyterError("CONNECTION_FAILED", "Socket dropped", retryable=True)
            self.frames.append(message(request_id, "shell", "kernel_info_reply", status="ok"))
            return
        if self.fault == "outbound_oversized":
            raise JupyterError("FRAME_TOO_LARGE", "Message too large", retryable=True)
        self.execute_id = request_id
        self.dispatched.set()
        for channel, kind, content in self.events:
            self.frames.append(message(request_id, channel, kind, **content))

    async def recv(self) -> dict[str, Any]:
        if self.frames:
            return self.frames.popleft()
        if self.fault == "after_dispatch":
            raise JupyterError("CONNECTION_FAILED", "Socket dropped")
        if self.fault == "oversized":
            raise JupyterError("FRAME_TOO_LARGE", "Message too large")
        if self.fault == "noise":
            return message("unrelated-id", "iopub", "status", execution_state="idle")
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class _Client:
    def __init__(self, *channels: _Channel, dead: bool = False) -> None:
        self.channels = deque(channels)
        self.active: _Channel | None = None
        self.interrupts: list[str] = []
        self.dead = dead

    @asynccontextmanager
    async def connect_channels(self, kernel_id: str, *, client_session_id: str) -> AsyncIterator[_Channel]:
        assert self.active is None
        self.active = self.channels.popleft()
        active = self.active
        try:
            yield active
        finally:
            active.closed = True
            self.active = None

    async def interrupt_kernel(self, kernel_id: str) -> None:
        self.interrupts.append(kernel_id)
        if self.dead:
            raise JupyterError("NOT_FOUND", "Kernel is gone", status_code=404)
        active = self.active
        assert active is not None
        active.frames.extend(
            (
                message(active.execute_id, "iopub", "status", execution_state="idle"),
                message(active.execute_id, "shell", "execute_reply", status="abort"),
            )
        )

    async def get_kernel(self, kernel_id: str) -> dict[str, Any]:
        if self.dead:
            raise JupyterError("NOT_FOUND", "Kernel is gone", status_code=404)
        return {"id": kernel_id, "execution_state": "idle"}


_IDLE = ("iopub", "status", {"execution_state": "idle"})
_OK = ("shell", "execute_reply", {"status": "ok"})


def _executor(client: _Client, *, max_bytes: int = 1024) -> KernelExecutor:
    return KernelExecutor(
        cast(JupyterClient, client), ready_timeout=0.2, interrupt_grace=0.05,
        max_output_bytes=max_bytes,
    )


async def _run(
    executor: KernelExecutor, *, generation: int = 1, timeout: float = 0.2,
) -> ExecutionResult:
    return await executor.execute(
        kernel_id="kernel-1", kernel_generation=generation, execution_id=uuid4(),
        code="print(2)", timeout_seconds=timeout,
    )


class TestKernelExecutor(IsolatedAsyncioTestCase):
    async def test_missing_kernel_at_interrupt_is_reported_dead(self) -> None:
        client = _Client(_Channel([]), dead=True)
        executor = _executor(client)
        result = await _run(executor, timeout=0.01)

        self.assertEqual(result.status, ExecutionStatus.KERNEL_DEAD)
        self.assertEqual(result.kernel_health, KernelHealth.DEAD)
        self.assertEqual(client.interrupts, ["kernel-1"])
        self.assertEqual((await _run(executor)).status, ExecutionStatus.KERNEL_DEAD)

    async def test_requires_matching_idle_and_reply_in_either_order(self) -> None:
        for first, last in ((_IDLE, _OK), (_OK, _IDLE)):
            with self.subTest(first=first):
                output = ("iopub", "stream", {"name": "stdout", "text": ["2", "\n"]})
                channel = _Channel([first, output, last])
                channel.frames.append(message("noise", "shell", "execute_reply", status="error"))
                channel.frames.append(message("noise", "iopub", "status", execution_state="idle"))
                result = await _run(_executor(_Client(channel)))
                self.assertEqual(result.status, ExecutionStatus.SUCCESS)
                self.assertEqual(result.kernel_health, KernelHealth.READY)
                self.assertEqual(result.outputs[0].model_dump()["text"], "2\n")
                self.assertEqual(channel.sent[0]["header"]["msg_type"], "kernel_info_request")
                self.assertEqual(channel.sent[1]["header"]["msg_id"], result.request_msg_id)
                self.assertEqual(channel.sent[1]["content"]["allow_stdin"], False)
                self.assertTrue(channel.closed)

    async def test_preserves_mime_stream_order_and_updates_same_request_display(self) -> None:
        def display(kind: str, value: str, display_id: str) -> tuple[str, str, dict[str, Any]]:
            return ("iopub", kind, {
                "data": {"text/plain": value, "text/html": f"<i>{value}</i>"},
                "metadata": {},
                "transient": {"display_id": display_id},
            })

        channel = _Channel([
            ("iopub", "stream", {"name": "stdout", "text": "discarded"}),
            ("iopub", "clear_output", {"wait": True}),
            display("display_data", "before", "owned"),
            display("update_display_data", "after", "owned"),
            display("update_display_data", "ignored", "another-cell"),
            _OK,
            ("iopub", "execute_input", {"execution_count": 3}),
            ("iopub", "stream", {"name": "stderr", "text": "retained"}),
            ("iopub", "clear_output", {"wait": True}),
            _IDLE,
        ])
        result = await _run(_executor(_Client(channel)))
        outputs = [output.model_dump() for output in result.outputs]
        self.assertEqual(result.execution_count, 3)
        self.assertEqual([output["output_type"] for output in outputs], ["display_data", "stream"])
        self.assertEqual(outputs[0]["data"]["text/html"], "<i>after</i>")
        self.assertEqual(outputs[1]["name"], "stderr")
        self.assertIn("DISPLAY_ID_NOT_FOUND", result.warnings)
        self.assertNotIn("transient", outputs[0])

    async def test_truncates_utf8_json_stream_and_drops_oversized_mime(self) -> None:
        channel = _Channel([
            ("iopub", "stream", {"name": "stdout", "text": 'é🙂"\n' * 100}),
            ("iopub", "display_data", {"data": {"image/png": "A" * 500}}),
            _OK, _IDLE,
        ])
        result = await _run(_executor(_Client(channel), max_bytes=100))
        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertTrue(result.truncated)
        self.assertIn("OUTPUT_TRUNCATED", result.warnings)
        outputs = [output.model_dump() for output in result.outputs]
        self.assertEqual(len(outputs), 1)
        self.assertTrue(('é🙂"\n' * 100).startswith(outputs[0]["text"]))
        serialized = json.dumps(outputs, separators=(",", ":"), ensure_ascii=False).encode()
        self.assertEqual(result.output_bytes, len(serialized))
        self.assertLessEqual(result.output_bytes, 100)

    async def test_synthesizes_missing_error_output_and_keeps_kernel_ready(self) -> None:
        channel = _Channel([
            ("shell", "execute_reply", {
                "status": "error", "ename": "ZeroDivisionError", "evalue": "division by zero",
                "traceback": ["a traceback"],
            }),
            _IDLE,
        ])
        client = _Client(channel, _Channel([_OK, _IDLE]))
        executor = _executor(client)
        result = await _run(executor)
        self.assertEqual(result.status, ExecutionStatus.ERROR)
        self.assertEqual(result.kernel_health, KernelHealth.READY)
        self.assertEqual(result.error and result.error.code, "PYTHON_ERROR")
        self.assertEqual(result.outputs[0].model_dump()["ename"], "ZeroDivisionError")
        self.assertEqual((await _run(executor)).status, ExecutionStatus.SUCCESS)

    async def test_timeout_survives_endless_unrelated_messages_and_quarantines(self) -> None:
        channel = _Channel([], fault="noise")
        client = _Client(channel, _Channel([_OK, _IDLE]))
        executor = _executor(client)
        result = await _run(executor, timeout=0.01)
        self.assertEqual(result.status, ExecutionStatus.TIMEOUT)
        self.assertEqual(result.kernel_health, KernelHealth.NEEDS_RESTART)
        self.assertEqual(client.interrupts, ["kernel-1"])
        self.assertEqual((await _run(executor)).error.code, "KERNEL_UNAVAILABLE")
        self.assertEqual((await _run(executor, generation=2)).status, ExecutionStatus.SUCCESS)
        self.assertEqual((await _run(executor, generation=1)).error.code, "KERNEL_UNAVAILABLE")

    async def test_disconnect_mapping_distinguishes_dispatch_and_dead_kernel(self) -> None:
        for fault, dead, status, retryable in (
            ("before_dispatch", False, ExecutionStatus.PROTOCOL_ERROR, True),
            ("after_dispatch", False, ExecutionStatus.UNKNOWN, False),
            ("after_dispatch", True, ExecutionStatus.KERNEL_DEAD, False),
            ("oversized", False, ExecutionStatus.PROTOCOL_ERROR, False),
        ):
            with self.subTest(fault=fault, dead=dead):
                channel = _Channel([], fault=fault)
                result = await _run(_executor(_Client(channel, dead=dead)))
                self.assertEqual(result.status, status)
                self.assertIsNotNone(result.error)
                self.assertEqual(result.error.retryable, retryable)
                if fault == "oversized":
                    self.assertEqual(result.error.code, "FRAME_TOO_LARGE")
                    self.assertFalse(result.truncated)
                self.assertTrue(channel.closed)

    async def test_cancel_after_send_interrupts_closes_and_quarantines(self) -> None:
        channel = _Channel([])
        client = _Client(channel)
        executor = _executor(client)
        task = asyncio.create_task(_run(executor))
        await asyncio.wait_for(channel.dispatched.wait(), 0.2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(client.interrupts, ["kernel-1"])
        self.assertTrue(channel.closed)
        self.assertEqual((await _run(executor)).error.code, "KERNEL_UNAVAILABLE")

    async def test_same_kernel_waits_until_previous_operation_releases_lease(self) -> None:
        first = _Channel([])
        second = _Channel([_OK, _IDLE])
        executor = _executor(_Client(first, second))
        running = asyncio.create_task(_run(executor))
        await asyncio.wait_for(first.dispatched.wait(), 0.2)
        waiting = asyncio.create_task(_run(executor, generation=2))
        await asyncio.sleep(0)
        self.assertFalse(second.dispatched.is_set())
        running.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await running
        self.assertEqual((await waiting).status, ExecutionStatus.SUCCESS)

    async def test_unsent_oversized_request_leaves_the_kernel_ready(self) -> None:
        channel = _Channel([], fault="outbound_oversized")
        client = _Client(channel, _Channel([_OK, _IDLE]))
        executor = _executor(client)
        rejected = await _run(executor)
        self.assertEqual(rejected.status, ExecutionStatus.PROTOCOL_ERROR)
        self.assertEqual(rejected.kernel_health, KernelHealth.READY)
        self.assertTrue(rejected.error.retryable)
        self.assertEqual(client.interrupts, [])
        self.assertEqual((await _run(executor)).status, ExecutionStatus.SUCCESS)

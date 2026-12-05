"""Execute code in an existing Jupyter kernel and normalize its outputs."""

from __future__ import annotations

import asyncio
import json
import math
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any, Protocol
from uuid import UUID, uuid4

from pydantic import ValidationError

from src.execution.jupyter import JupyterClient, JupyterError
from src.schemas.execution import (
    DisplayOutput,
    ErrorOutput,
    ExecuteOutput,
    ExecutionError,
    ExecutionResult,
    ExecutionStatus,
    KernelHealth,
    NotebookOutput,
    StreamOutput,
)


class _Channels(Protocol):
    async def send(self, message: dict[str, Any]) -> None: ...

    async def recv(self) -> dict[str, Any]: ...


def _invalid(message: str) -> JupyterError:
    return JupyterError("INVALID_MESSAGE", message)


def _execution_count(content: dict[str, Any]) -> int | None:
    count = content.get("execution_count")
    if count is not None and (type(count) is not int or count < 0):
        raise _invalid("The kernel sent an invalid execution count.")
    return count


def _error_output(content: dict[str, Any]) -> ErrorOutput:
    return ErrorOutput.model_validate(
        {key: content.get(key) for key in ("ename", "evalue", "traceback")}
    )


def _output_size(output: NotebookOutput) -> int:
    document = json.dumps(
        output.model_dump(mode="json"), separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return len(document.encode("utf-8"))


class _OutputCollector:
    def __init__(self, limit: int) -> None:
        self.outputs: list[NotebookOutput] = []
        self.warnings: list[str] = []
        self.truncated = False
        self.byte_size = 2  # JSON brackets, even when no output is retained.
        self._sizes: list[int] = []
        self._display_ids: dict[bytes, list[int]] = {}
        self._pending_clear = False
        self._limit = limit

    def warn(self, message: str) -> None:
        if message not in self.warnings and len(self.warnings) < 12:
            self.warnings.append(message)

    def _truncate(self) -> None:
        self.truncated = True
        self.warn("OUTPUT_TRUNCATED")

    def clear(self, *, wait: bool) -> None:
        self._pending_clear = wait
        if not wait:
            self.outputs.clear()
            self._sizes.clear()
            self._display_ids.clear()
            self.byte_size = 2

    def add(self, output: NotebookOutput, display_id: str | None = None) -> None:
        if self._pending_clear:
            self.clear(wait=False)

        separator_size = int(bool(self.outputs))
        available = self._limit - self.byte_size - separator_size
        size = _output_size(output)
        if size > available:
            self._truncate()
            if not isinstance(output, StreamOutput) or available <= 0:
                return
            partial = self._stream_prefix(output, available)
            if partial is None:
                return
            output, size = partial

        if display_id is not None:
            display_key = sha256(display_id.encode("utf-8")).digest()
            self._display_ids.setdefault(display_key, []).append(len(self.outputs))
        self.outputs.append(output)
        self._sizes.append(size)
        self.byte_size += separator_size + size

    @staticmethod
    def _stream_prefix(
        output: StreamOutput, available: int
    ) -> tuple[StreamOutput, int] | None:
        # Trim by characters so JSON escaping and multibyte UTF-8 stay valid.
        lower, upper = 1, min(available, len(output.text))
        best = None
        while lower <= upper:
            middle = (lower + upper) // 2
            partial = output.model_copy(update={"text": output.text[:middle]})
            size = _output_size(partial)
            if size <= available:
                best = partial, size
                lower = middle + 1
            else:
                upper = middle - 1
        return best

    def update(self, display_id: str | None, content: dict[str, Any]) -> None:
        display_key = sha256(display_id.encode("utf-8")).digest() if display_id is not None else None
        indices = self._display_ids.get(display_key) if display_key is not None else None
        if not indices:
            self.warn("DISPLAY_ID_NOT_FOUND")
            return

        replacement = DisplayOutput.model_validate(
            {"data": content.get("data"), "metadata": content.get("metadata", {})}
        )
        retained_size = self.byte_size - sum(self._sizes[index] for index in indices)
        changes = []
        for index in indices:
            updated = self.outputs[index].model_copy(
                update={"data": replacement.data, "metadata": replacement.metadata}
            )
            size = _output_size(updated)
            retained_size += size
            if retained_size > self._limit:
                self._truncate()
                return
            changes.append((index, updated, size))
        for index, output, size in changes:
            self.outputs[index], self._sizes[index] = output, size
        self.byte_size = retained_size


def _wire_message(
    session_id: str, request_id: str, message_type: str, content: dict[str, Any]
) -> dict[str, Any]:
    return {
        "channel": "shell",
        "header": {
            "msg_id": request_id,
            "username": "dsagent",
            "session": session_id,
            "date": datetime.now(UTC).isoformat(),
            "msg_type": message_type,
            "version": "5.3",
        },
        "parent_header": {},
        "metadata": {},
        "content": content,
        "buffers": [],
    }


def _matching_message(
    message: dict[str, Any], request_id: str
) -> tuple[str, str, dict[str, Any]] | None:
    parent = message.get("parent_header", {})
    if not isinstance(parent, dict):
        raise _invalid("The kernel sent a malformed parent header.")
    if parent.get("msg_id") != request_id:
        return None

    channel = message.get("channel")
    header = message.get("header")
    content = message.get("content")
    message_type = header.get("msg_type") if isinstance(header, dict) else None
    if not isinstance(channel, str) or not isinstance(message_type, str):
        raise _invalid("The kernel sent a malformed message header.")
    if not isinstance(content, dict):
        raise _invalid("The kernel sent malformed message content.")
    return channel, message_type, content


async def _receive(channels: _Channels, deadline: float) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    if loop.time() >= deadline:
        raise TimeoutError
    message = await channels.recv()
    if loop.time() >= deadline:
        raise TimeoutError
    return message


@dataclass(frozen=True)
class _Outcome:
    status: ExecutionStatus
    health: KernelHealth
    error: ExecutionError | None = None


def _failure(
    status: ExecutionStatus,
    health: KernelHealth,
    code: str,
    message: str,
    *,
    retryable: bool = False,
    ename: str | None = None,
) -> _Outcome:
    error = ExecutionError(code=code, message=message, retryable=retryable, ename=ename)
    return _Outcome(status, health, error)


@dataclass
class _Execution:
    request_id: str
    output: _OutputCollector
    reply: dict[str, Any] | None = None
    idle: bool = False
    busy: bool = False
    count: int | None = None
    error_name: str | None = None
    saw_error: bool = False

    def _consume(self, channel: str, kind: str, content: dict[str, Any]) -> None:
        if channel == "shell" and kind == "execute_reply":
            if self.reply is None:
                reply_count = _execution_count(content)
                self.count = self.count if reply_count is None else reply_count
                self.reply = content
        elif channel == "stdin" and kind == "input_request":
            raise JupyterError("STDIN_UNSUPPORTED", "Interactive kernel input is unsupported.")
        elif channel == "iopub":
            self._consume_iopub(kind, content)

    def _consume_iopub(self, kind: str, content: dict[str, Any]) -> None:
        if kind == "status":
            state = content.get("execution_state")
            if not isinstance(state, str):
                raise _invalid("The kernel sent an invalid execution state.")
            self.idle |= state == "idle"
            self.busy |= state == "busy"
        elif kind == "execute_input":
            count = _execution_count(content)
            if count is not None and (self.reply is None or self.reply.get("execution_count") is None):
                self.count = count
        elif kind == "stream":
            text = content.get("text")
            if isinstance(text, list) and all(isinstance(line, str) for line in text):
                text = "".join(text)
            self.output.add(StreamOutput.model_validate({"name": content.get("name"), "text": text}))
        elif kind in {"display_data", "execute_result", "update_display_data"}:
            self._consume_display(kind, content)
        elif kind == "error":
            output = _error_output(content)
            self.saw_error = True
            self.error_name = output.ename.strip()[:256] or None
            self.output.add(output)
        elif kind == "clear_output":
            wait = content.get("wait", False)
            if not isinstance(wait, bool):
                raise _invalid("The kernel sent an invalid clear_output flag.")
            self.output.clear(wait=wait)
        else:
            self.output.warn("IGNORED_IOPUB_MESSAGE")

    def _consume_display(self, kind: str, content: dict[str, Any]) -> None:
        transient = content.get("transient")
        display_id = transient.get("display_id") if isinstance(transient, dict) else None
        if not isinstance(display_id, str):
            display_id = None
        if kind == "update_display_data":
            self.output.update(display_id, content)
            return

        fields = {"data": content.get("data"), "metadata": content.get("metadata", {})}
        if kind == "display_data":
            self.output.add(DisplayOutput.model_validate(fields), display_id)
        else:
            count = _execution_count(content)
            if self.count is None:
                self.count = count
            self.output.add(
                ExecuteOutput.model_validate({**fields, "execution_count": count}), display_id
            )

    async def collect(self, channels: _Channels, deadline: float) -> None:
        while self.reply is None or not self.idle:
            message = _matching_message(await _receive(channels, deadline), self.request_id)
            if message is None:
                continue
            try:
                self._consume(*message)
            except (ValidationError, ValueError, RecursionError) as error:
                raise _invalid("The kernel sent an invalid output or reply.") from error

    def finish(self) -> _Outcome:
        assert self.reply is not None
        if not self.busy:
            self.output.warn("KERNEL_BUSY_SIGNAL_MISSING")
        status = self.reply.get("status")
        if status == "ok" and not self.saw_error:
            return _Outcome(ExecutionStatus.SUCCESS, KernelHealth.READY)
        if status == "error":
            if not self.saw_error:
                self._add_reply_error()
            return _failure(
                ExecutionStatus.ERROR, KernelHealth.READY, "PYTHON_ERROR",
                "Python code raised an exception.", ename=self.error_name,
            )
        if status in ("abort", "aborted"):
            return _failure(
                ExecutionStatus.ERROR, KernelHealth.READY, "EXECUTION_ABORTED",
                "The kernel aborted execution.",
            )
        raise _invalid("The kernel sent an unexpected or inconsistent execution reply.")

    def _add_reply_error(self) -> None:
        assert self.reply is not None
        name = self.reply.get("ename")
        if isinstance(name, str):
            self.error_name = name.strip()[:256] or None
        try:
            self.output.add(_error_output(self.reply))
        except (ValidationError, ValueError, RecursionError):
            self.output.warn("KERNEL_TRACEBACK_UNAVAILABLE")


@dataclass
class _KernelState:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    generation: int = 0
    health: KernelHealth = KernelHealth.UNKNOWN


class KernelExecutor:
    """Serialize executions by kernel ID and track the health of each generation.

    The caller owns kernel creation, restart, and shutdown.
    """
    def __init__(
        self, client: JupyterClient, *, ready_timeout: float, interrupt_grace: float,
        max_output_bytes: int,
    ) -> None:
        if not all(math.isfinite(value) and value > 0 for value in (ready_timeout, interrupt_grace)):
            raise ValueError("Kernel time limits must be positive and finite.")
        if max_output_bytes < 2:
            raise ValueError("The output budget must hold at least an empty JSON list (2 bytes).")
        self._client = client
        self._ready_timeout = ready_timeout
        self._interrupt_grace = interrupt_grace
        self._max_output_bytes = max_output_bytes
        self._kernels: dict[str, _KernelState] = {}

    async def execute(
        self, *, kernel_id: str, kernel_generation: int, execution_id: UUID, code: str,
        timeout_seconds: float,
    ) -> ExecutionResult:
        """Execute code in the current kernel generation and return an ExecutionResult.

        An uncertain execution quarantines that generation. Increment the generation
        after restarting the kernel. Task cancellation propagates after cleanup.
        """
        if not kernel_id.strip() or type(kernel_generation) is not int or kernel_generation < 1:
            raise ValueError("A kernel ID and a positive kernel generation are required.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Execution timeout must be positive and finite.")

        loop = asyncio.get_running_loop()
        started_at = datetime.now(UTC)
        started = loop.time()
        execution = _Execution(uuid4().hex, _OutputCollector(self._max_output_bytes))
        state = self._kernels.setdefault(kernel_id, _KernelState())
        async with state.lock:
            outcome = self._validate_generation(state, kernel_generation)
            if outcome is None:
                outcome = await self._execute_kernel(
                    state, kernel_id, code, timeout_seconds, execution
                )
                state.health = outcome.health

        finished_at = datetime.now(UTC)
        if finished_at < started_at:
            finished_at = started_at
            execution.output.warn("WALL_CLOCK_ADJUSTED")

        return ExecutionResult(
            execution_id=execution_id, kernel_id=kernel_id, kernel_generation=kernel_generation,
            request_msg_id=execution.request_id, status=outcome.status,
            kernel_health=outcome.health, started_at=started_at, finished_at=finished_at,
            duration_ms=(loop.time() - started) * 1000, execution_count=execution.count,
            outputs=execution.output.outputs, output_bytes=execution.output.byte_size,
            truncated=execution.output.truncated, warnings=execution.output.warnings,
            error=outcome.error,
        )

    @staticmethod
    def _validate_generation(state: _KernelState, generation: int) -> _Outcome | None:
        if generation > state.generation:
            state.generation = generation
            state.health = KernelHealth.UNKNOWN
        if generation < state.generation:
            return _failure(
                ExecutionStatus.PROTOCOL_ERROR, KernelHealth.NEEDS_RESTART,
                "KERNEL_UNAVAILABLE", "The requested kernel generation is stale.",
            )
        if state.health == KernelHealth.DEAD:
            return KernelExecutor._dead_kernel()
        if state.health == KernelHealth.NEEDS_RESTART:
            return _failure(
                ExecutionStatus.PROTOCOL_ERROR, KernelHealth.NEEDS_RESTART,
                "KERNEL_UNAVAILABLE", "Restart the kernel before sending new code.",
            )
        return None

    async def _execute_kernel(
        self, state: _KernelState, kernel_id: str, code: str, timeout: float,
        execution: _Execution,
    ) -> _Outcome:
        session_id = uuid4().hex
        ready_id = uuid4().hex
        deadline = asyncio.get_running_loop().time() + self._ready_timeout
        outcome = None
        try:
            async with AsyncExitStack() as stack:
                async with asyncio.timeout_at(deadline):
                    channels = await stack.enter_async_context(
                        self._client.connect_channels(kernel_id, client_session_id=session_id)
                    )
                    await channels.send(_wire_message(session_id, ready_id, "kernel_info_request", {}))
                    while True:
                        ready = _matching_message(await _receive(channels, deadline), ready_id)
                        if ready is not None and ready[:2] == ("shell", "kernel_info_reply"):
                            if ready[2].get("status", "ok") != "ok":
                                raise _invalid("The kernel rejected its readiness check.")
                            break
                state.health = KernelHealth.BUSY
                outcome = await self._dispatch(
                    state, channels, kernel_id, session_id, code, timeout, execution
                )
                state.health = outcome.health
        except TimeoutError:
            if outcome is None:
                return _failure(
                    ExecutionStatus.PROTOCOL_ERROR, KernelHealth.UNKNOWN,
                    "KERNEL_UNAVAILABLE", "The kernel did not become ready before the deadline.",
                    retryable=True,
                )
            execution.output.warn("KERNEL_CHANNEL_CLOSE_FAILED")
        except JupyterError as error:
            if outcome is None:
                return await self._transport_failure(kernel_id, error, dispatched=False)
            execution.output.warn("KERNEL_CHANNEL_CLOSE_FAILED")
        return outcome

    async def _dispatch(
        self, state: _KernelState, channels: _Channels, kernel_id: str, session_id: str,
        code: str, timeout: float, execution: _Execution,
    ) -> _Outcome:
        request = _wire_message(session_id, execution.request_id, "execute_request", {
            "code": code, "silent": False, "store_history": True, "user_expressions": {},
            "allow_stdin": False, "stop_on_error": True,
        })
        deadline = asyncio.get_running_loop().time() + timeout
        sent = False
        try:
            async with asyncio.timeout_at(deadline):
                await channels.send(request)
                sent = True
                await execution.collect(channels, deadline)
                return execution.finish()
        except asyncio.CancelledError:
            state.health = KernelHealth.NEEDS_RESTART
            await self._interrupt(channels, kernel_id, execution)
            raise
        except TimeoutError:
            state.health = KernelHealth.NEEDS_RESTART
            if await self._interrupt(channels, kernel_id, execution):
                return self._dead_kernel()
            return _failure(
                ExecutionStatus.TIMEOUT, KernelHealth.NEEDS_RESTART,
                "EXECUTION_TIMEOUT", "Code exceeded its execution deadline.",
            )
        except JupyterError as error:
            if not sent and error.retryable:
                return _failure(
                    ExecutionStatus.PROTOCOL_ERROR, KernelHealth.READY,
                    error.code, str(error), retryable=True,
                )
            state.health = KernelHealth.NEEDS_RESTART
            if error.code in {
                "UNSUPPORTED_PROTOCOL", "INVALID_MESSAGE", "FRAME_TOO_LARGE", "STDIN_UNSUPPORTED",
            }:
                if await self._interrupt(channels, kernel_id, execution):
                    return self._dead_kernel()
            return await self._transport_failure(kernel_id, error, dispatched=True)

    async def _interrupt(
        self, channels: _Channels, kernel_id: str, execution: _Execution
    ) -> bool:
        """Interrupt within the grace period and report whether REST confirms kernel loss."""
        deadline = asyncio.get_running_loop().time() + self._interrupt_grace
        try:
            async with asyncio.timeout_at(deadline):
                try:
                    await self._client.interrupt_kernel(kernel_id)
                except JupyterError as error:
                    if error.status_code in (404, 410):
                        return True
                    raise
                await execution.collect(channels, deadline)
        except (TimeoutError, JupyterError):
            execution.output.warn("KERNEL_INTERRUPT_UNCONFIRMED")
        return False

    @staticmethod
    def _dead_kernel() -> _Outcome:
        return _failure(
            ExecutionStatus.KERNEL_DEAD, KernelHealth.DEAD,
            "KERNEL_DEAD", "The kernel is no longer available.",
        )

    async def _transport_failure(
        self, kernel_id: str, error: JupyterError, *, dispatched: bool
    ) -> _Outcome:
        if error.status_code in (404, 410) or (
            error.code == "CONNECTION_FAILED" and await self._kernel_is_dead(kernel_id)
        ):
            return self._dead_kernel()
        if dispatched and error.code == "CONNECTION_FAILED":
            return _failure(
                ExecutionStatus.UNKNOWN, KernelHealth.NEEDS_RESTART,
                "EXECUTION_UNKNOWN", "Kernel connection was lost after code may have been sent.",
            )
        return _failure(
            ExecutionStatus.PROTOCOL_ERROR,
            KernelHealth.NEEDS_RESTART if dispatched else KernelHealth.UNKNOWN,
            error.code, str(error), retryable=not dispatched and error.retryable,
        )

    async def _kernel_is_dead(self, kernel_id: str) -> bool:
        try:
            async with asyncio.timeout(self._interrupt_grace):
                model = await self._client.get_kernel(kernel_id)
        except JupyterError as error:
            return error.status_code in (404, 410)
        except TimeoutError:
            return False
        return model.get("execution_state") == "dead"

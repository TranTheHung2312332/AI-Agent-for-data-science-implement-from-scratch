import inspect

import asyncio

import sys

from collections import deque

from jsonschema import validate
from jsonschema.exceptions import ValidationError as JsonValidationError, SchemaError

from pydantic import ValidationError

from src.schemas.tools import ToolResult, ToolCall, ToolError, ToolErrorCode

from src.tools.registry import ToolRegistry

import pickle

from typing import Any, Callable

class ToolDispatcher:
    def __init__(self, tool_registry: ToolRegistry):
        self.tool_registry = tool_registry
        self._semaphore = asyncio.Semaphore(3)
        self._lock = asyncio.Lock()

    @staticmethod
    def _error(call: ToolCall, code: ToolErrorCode, message: str, retryable: bool = False) -> ToolResult:
        return ToolResult(
            call_id=call.id,
            name=call.name,
            success=False,
            error=ToolError(
                code=code,
                message=message,
                retryable=retryable
            )
        )

    async def _execute(self, call: ToolCall) -> ToolResult:
        tool = self.tool_registry.tools.get(call.name)

        if tool is None:
            return self._error(
                call,
                ToolErrorCode.TOOL_NOT_FOUND,
                f"Tool '{call.name}' was not found",
            )

        definition = tool["definition"]
        execution = tool["execution"]

        try:
            validate(instance=call.arguments, schema=definition.parameters)

            inspect.signature(execution).bind(**call.arguments)

        except JsonValidationError as e:
            return self._error(
                call,
                ToolErrorCode.INVALID_ARGUMENTS,
                e.message,
            )

        except TypeError as e:
            return self._error(
                call,
                ToolErrorCode.INVALID_ARGUMENTS,
                str(e),
            )

        except SchemaError as e:
            return self._error(
                call,
                ToolErrorCode.EXECUTION_FAILED,
                f"Invalid tool schema: {e.message}",
            )

        except Exception as e:
            return self._error(
                call,
                ToolErrorCode.EXECUTION_FAILED,
                f"Argument validation failed: {e}",
            )

        try:
            output = await self._execute_with_timeout(
                execution=execution,
                arguments=call.arguments,
                timeout=definition.timeout,
            )

        except TimeoutError as e:
            return self._error(
                call,
                ToolErrorCode.TOOL_TIMEOUT,
                str(e) or f"Tool '{call.name}' timed out",
            )

        except Exception as e:
            return self._error(
                call,
                ToolErrorCode.EXECUTION_FAILED,
                str(e) or type(e).__name__,
            )

        try:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                success=True,
                output=output,
            )

        except ValidationError as e:
            return self._error(
                call,
                ToolErrorCode.INVALID_OUTPUT,
                str(e),
            )

    async def _execute_with_timeout(self, *, execution: Callable, arguments: dict, timeout: float) -> Any:
        payload = pickle.dumps((
            execution.__module__,
            execution.__name__,
            arguments,
        ))

        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "src.tools.tool_worker",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )

        task = asyncio.create_task(
            process.communicate(payload)
        )

        try:
            stdout, _ = await asyncio.wait_for(
                asyncio.shield(task),
                timeout=timeout,
            )

        finally:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass

            await asyncio.gather(task, return_exceptions=True)
            await process.wait()

        if process.returncode != 0:
            raise RuntimeError("Tool worker execution failed")

        status, output = pickle.loads(stdout)

        if status == "timeout":
            raise TimeoutError(output)

        if status == "error":
            raise RuntimeError(output)

        return output


    async def _execute_with_semaphore(self, call: ToolCall) -> ToolResult:
        async with self._semaphore:
            return await self._execute(call)


    async def execute_many(self, calls: list[ToolCall]) -> list[tuple[ToolCall,ToolResult]]:
        done_tasks: list[tuple[ToolCall, ToolResult]] = []
        async with self._lock:
            queue = deque(calls)
            while queue:
                batch = self._pop_n(queue)

                outputs = await asyncio.gather(
                    *(self._execute_with_semaphore(call) for call in batch)
                )

                for call, result in zip(batch, outputs):
                    call.tries += 1
                    entry = self.tool_registry.tools.get(call.name)
                    definition = entry["definition"] if entry else None

                    if (definition is not None
                        and result.error is not None
                        and result.error.code == ToolErrorCode.TOOL_TIMEOUT
                        and definition.retryable
                        and definition.max_attempts > call.tries
                    ):
                        queue.append(call)

                    else:
                        done_tasks.append((call, result))

        return done_tasks


    def _pop_n(self, queue: deque) -> list:
        n = max(self._semaphore._value, 1)
        return [queue.popleft() for _ in range(min(n, len(queue)))]




    
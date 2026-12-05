"""Provide authenticated REST and kernel channel transport for Jupyter Server."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from inspect import signature
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from pydantic import SecretStr
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException


class JupyterError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


def _status_error(status: int) -> JupyterError:
    if status in {401, 403}:
        return JupyterError("AUTH_FAILED", "Jupyter authentication failed", status_code=status)
    if status == 404:
        return JupyterError("NOT_FOUND", "Jupyter resource was not found", status_code=status)
    if status == 409:
        return JupyterError("SESSION_CONFLICT", "Jupyter reported a conflict", status_code=status)
    return JupyterError("HTTP_ERROR", f"Jupyter returned HTTP {status}", status_code=status)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {value}")


def _segment(value: str) -> str:
    if not value or value in {".", ".."} or any(char in value for char in "/\\\x00"):
        raise JupyterError("INVALID_PATH", "Invalid Jupyter path segment")
    return quote(value, safe="")


def _contents_endpoint(path: str, *, allow_root: bool = False) -> str:
    if not path and allow_root:
        return "api/contents"
    if len(path) >= 2 and path[0].isascii() and path[0].isalpha() and path[1] == ":":
        raise JupyterError("INVALID_PATH", "Jupyter content paths must be relative POSIX paths")
    return "api/contents/" + "/".join(_segment(segment) for segment in path.split("/"))


class _ConnectWithoutRedirects(connect):
    def process_redirect(self, exc: Exception) -> Exception:
        # The Authorization header is scoped to the configured server.
        return exc


# The WebSocket library's debug logs include request headers and raw frames.
_WIRE_LOGGER = logging.Logger(__name__ + ".wire", level=logging.CRITICAL + 1)
# websockets 15 adds ambient proxy discovery. Version 14 opens a direct socket.
_WS_CONNECTION_OPTIONS = {"proxy": None} if "proxy" in signature(connect).parameters else {}


class KernelChannels:
    def __init__(self, socket: ClientConnection, *, max_message_bytes: int) -> None:
        self._socket = socket
        self._max_message_bytes = max_message_bytes

    @staticmethod
    def _closed_error(error: ConnectionClosed) -> JupyterError:
        codes = {frame.code for frame in (error.sent, error.rcvd) if frame is not None}
        if 1009 in codes:
            return JupyterError("FRAME_TOO_LARGE", "Jupyter WebSocket message exceeded the limit")
        if codes & {1002, 1007}:
            return JupyterError("INVALID_MESSAGE", "Jupyter sent an invalid WebSocket message")
        if 1003 in codes:
            return JupyterError("UNSUPPORTED_PROTOCOL", "Jupyter rejected the WebSocket data type")
        return JupyterError("CONNECTION_FAILED", "Jupyter WebSocket disconnected")

    async def send(self, message: dict[str, Any]) -> None:
        try:
            frame = json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            size = len(frame.encode("utf-8"))
        except (TypeError, ValueError, RecursionError):
            raise JupyterError(
                "INVALID_MESSAGE", "Cannot encode Jupyter WebSocket message", retryable=True
            ) from None
        if size > self._max_message_bytes:
            raise JupyterError(
                "FRAME_TOO_LARGE", "Jupyter WebSocket message exceeded the limit", retryable=True
            )
        try:
            await self._socket.send(frame)
        except ConnectionClosed as error:
            raise self._closed_error(error) from None

    async def recv(self) -> dict[str, Any]:
        try:
            frame = await self._socket.recv()
        except ConnectionClosed as error:
            raise self._closed_error(error) from None
        if isinstance(frame, bytes):
            raise JupyterError("UNSUPPORTED_PROTOCOL", "Jupyter binary WebSocket messages are unsupported")
        try:
            message = json.loads(frame, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            raise JupyterError("INVALID_MESSAGE", "Jupyter sent invalid WebSocket JSON") from None
        if not isinstance(message, dict):
            raise JupyterError("INVALID_MESSAGE", "Jupyter WebSocket message must be a JSON object")
        return message


class JupyterClient:
    """Reuse an async HTTP connection pool and open kernel WebSocket channels."""
    def __init__(
        self,
        *,
        base_url: str,
        token: SecretStr,
        http_timeout: float,
        max_ws_message_bytes: int,
        transport: httpx.AsyncBaseTransport | None = None,
        websocket_connect: Callable[..., Awaitable[ClientConnection]] = _ConnectWithoutRedirects,
    ) -> None:
        try:
            parsed = httpx.URL(base_url)
            authority = urlsplit(base_url).netloc
        except (ValueError, httpx.InvalidURL):
            raise JupyterError("INVALID_ARGUMENT", "Invalid Jupyter base URL") from None
        if parsed.scheme not in {"http", "https"} or not parsed.host:
            raise JupyterError("INVALID_ARGUMENT", "Jupyter requires an absolute HTTP(S) base URL")
        if "@" in authority or "?" in base_url or "#" in base_url:
            raise JupyterError("INVALID_ARGUMENT", "Jupyter base URL cannot include credentials, query or fragment")
        secret = token.get_secret_value()
        if not secret.strip() or not secret.isascii() or not secret.isprintable():
            raise JupyterError("INVALID_ARGUMENT", "Jupyter requires a non-empty printable ASCII token")
        if not math.isfinite(http_timeout) or http_timeout <= 0 or max_ws_message_bytes <= 0:
            raise JupyterError("INVALID_ARGUMENT", "Jupyter time and message limits must be positive and finite")

        self._http_timeout = http_timeout
        self._max_ws_message_bytes = max_ws_message_bytes
        self._websocket_connect = websocket_connect
        self._http = httpx.AsyncClient(
            base_url=parsed,
            headers={"Authorization": f"token {secret}"},
            timeout=http_timeout,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )

    async def __aenter__(self) -> JupyterClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def close(self) -> None:
        await self._http.aclose()

    async def _request(
        self,
        method: str,
        endpoint: str,
        *,
        expected: tuple[int, ...],
        params: dict[str, str] | None = None,
        model: dict[str, Any] | None = None,
        missing_ok: bool = False,
        max_bytes: int | None = None,
    ) -> httpx.Response:
        attempts = 3 if method == "GET" else 1
        try:
            async with asyncio.timeout(self._http_timeout):
                for attempt in range(attempts):
                    try:
                        if max_bytes is None:
                            response = await self._http.request(method, endpoint, params=params, json=model)
                        else:
                            response = await self._bounded_get(endpoint, params, max_bytes)
                    except httpx.TransportError:
                        if attempt == attempts - 1:
                            raise
                        await asyncio.sleep(0.05 * (attempt + 1))
                        continue
                    if response.status_code in expected or (missing_ok and response.status_code == 404):
                        return response
                    raise _status_error(response.status_code)
        except (TimeoutError, httpx.RequestError):
            raise JupyterError(
                "CONNECTION_FAILED", "Jupyter HTTP request failed", retryable=method == "GET"
            ) from None
        raise AssertionError("Jupyter HTTP request attempts were exhausted")

    async def _bounded_get(
        self, endpoint: str, params: dict[str, str] | None, max_bytes: int
    ) -> httpx.Response:
        async with self._http.stream(
            "GET", endpoint, params=params, headers={"Accept-Encoding": "identity"}
        ) as response:
            if response.status_code != 200:
                return response
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise JupyterError("INVALID_MESSAGE", "Expected an uncompressed Jupyter Contents response")
            length = response.headers.get("Content-Length")
            if length is not None:
                try:
                    declared_bytes = int(length)
                except ValueError:
                    raise JupyterError("INVALID_MESSAGE", "Invalid Jupyter Content-Length") from None
                if declared_bytes < 0:
                    raise JupyterError("INVALID_MESSAGE", "Invalid Jupyter Content-Length")
                if declared_bytes > max_bytes:
                    raise JupyterError("RESPONSE_TOO_LARGE", "Jupyter Contents response exceeds its byte limit")

            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > max_bytes:
                    raise JupyterError("RESPONSE_TOO_LARGE", "Jupyter Contents response exceeds its byte limit")
                body.extend(chunk)
            return httpx.Response(response.status_code, content=bytes(body))

    @staticmethod
    def _json(response: httpx.Response) -> Any:
        try:
            return response.json(parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            raise JupyterError("INVALID_MESSAGE", "Jupyter returned invalid HTTP JSON") from None

    async def _object(self, method: str, endpoint: str, **kwargs: Any) -> dict[str, Any]:
        parsed = self._json(await self._request(method, endpoint, **kwargs))
        if not isinstance(parsed, dict):
            raise JupyterError("INVALID_MESSAGE", "Jupyter response must be a JSON object")
        return parsed

    async def health_check(self) -> dict[str, Any]:
        """Confirm server connectivity and authentication through the status endpoint."""
        return await self._object("GET", "api/status", expected=(200,))

    async def get_contents(
        self, path: str, *, content: bool = True, max_bytes: int | None = None,
        as_file: bool = False,
    ) -> dict[str, Any]:
        """Read a runtime-relative path through the Contents API.

        Use content=False for metadata only and as_file=True for raw file text.
        The optional max_bytes limit bounds the HTTP response before JSON parsing.
        """
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes <= 0):
            raise JupyterError("INVALID_ARGUMENT", "Contents response limit must be a positive integer")
        endpoint = _contents_endpoint(path, allow_root=True)
        params = {"content": "1" if content else "0"}
        if as_file:
            params.update(type="file", format="text")
        return await self._object(
            "GET", endpoint, expected=(200,), params=params, max_bytes=max_bytes,
        )

    async def put_contents(self, path: str, model: dict[str, Any]) -> dict[str, Any]:
        """Send a Contents model once and return the server's saved model."""
        return await self._object("PUT", _contents_endpoint(path), expected=(200, 201), model=model)

    async def delete_contents(self, path: str) -> None:
        await self._request("DELETE", _contents_endpoint(path), expected=(204,), missing_ok=True)

    async def list_sessions(self) -> list[dict[str, Any]]:
        response = await self._request("GET", "api/sessions", expected=(200,))
        parsed = self._json(response)
        if not isinstance(parsed, list) or any(not isinstance(item, dict) for item in parsed):
            raise JupyterError("INVALID_MESSAGE", "Jupyter sessions must be a JSON array of objects")
        return parsed

    async def create_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._object("POST", "api/sessions", expected=(201,), model=payload)

    async def get_session(self, session_id: str) -> dict[str, Any]:
        return await self._object("GET", f"api/sessions/{_segment(session_id)}", expected=(200,))

    async def delete_session(self, session_id: str) -> None:
        await self._request(
            "DELETE", f"api/sessions/{_segment(session_id)}", expected=(204,), missing_ok=True
        )

    async def start_kernel(self, kernel_name: str, *, path: str | None = None) -> dict[str, Any]:
        """Create a kernel with an optional runtime-relative working directory."""
        payload = {"name": kernel_name}
        if path is not None:
            _contents_endpoint(path, allow_root=True)
            payload["path"] = path
        return await self._object("POST", "api/kernels", expected=(201,), model=payload)

    async def get_kernel(self, kernel_id: str) -> dict[str, Any]:
        return await self._object("GET", f"api/kernels/{_segment(kernel_id)}", expected=(200,))

    async def restart_kernel(self, kernel_id: str) -> dict[str, Any]:
        return await self._object("POST", f"api/kernels/{_segment(kernel_id)}/restart", expected=(200,))

    async def interrupt_kernel(self, kernel_id: str) -> None:
        await self._request("POST", f"api/kernels/{_segment(kernel_id)}/interrupt", expected=(204,))

    async def shutdown_kernel(self, kernel_id: str) -> None:
        """Request shutdown by kernel ID. An already absent kernel is acceptable."""
        await self._request(
            "DELETE", f"api/kernels/{_segment(kernel_id)}", expected=(204,), missing_ok=True
        )

    @asynccontextmanager
    async def connect_channels(self, kernel_id: str, *, client_session_id: str) -> AsyncIterator[KernelChannels]:
        """Open the kernel channels for the given client session."""
        request = self._http.build_request(
            "GET",
            f"api/kernels/{_segment(kernel_id)}/channels",
            params={"session_id": client_session_id},
        )
        scheme = "wss" if request.url.scheme == "https" else "ws"
        url = request.url.copy_with(scheme=scheme)
        try:
            socket = await self._websocket_connect(
                str(url),
                additional_headers={"Authorization": request.headers["Authorization"]},
                open_timeout=self._http_timeout,
                close_timeout=min(5.0, self._http_timeout),
                max_size=self._max_ws_message_bytes,
                logger=_WIRE_LOGGER,
                **_WS_CONNECTION_OPTIONS,
            )
        except InvalidStatus as error:
            raise _status_error(error.response.status_code) from None
        except (TimeoutError, OSError, WebSocketException):
            raise JupyterError(
                "CONNECTION_FAILED", "Cannot open Jupyter WebSocket", retryable=True
            ) from None

        try:
            yield KernelChannels(socket, max_message_bytes=self._max_ws_message_bytes)
        finally:
            await socket.close()

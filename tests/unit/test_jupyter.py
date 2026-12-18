import json
from collections.abc import AsyncIterator
from typing import Any, cast
from unittest import IsolatedAsyncioTestCase

import httpx
from pydantic import SecretStr
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from src.execution.jupyter import JupyterClient, JupyterError, KernelChannels


class Socket:
    inbound: str | bytes | Exception = '{"channel":"shell"}'

    def __init__(self) -> None:
        self.closed = False
        self.sent: list[str] = []

    async def send(self, message: str) -> None:
        self.sent.append(message)

    async def recv(self) -> str | bytes:
        if isinstance(self.inbound, Exception):
            raise self.inbound
        return self.inbound

    async def close(self) -> None:
        self.closed = True


class ChunkedContents(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.reads = 0
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in (b'{"content":', b'"too large"', b"}"):
            self.reads += 1
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class TestJupyterClient(IsolatedAsyncioTestCase):
    def client(self, handler: Any, **kwargs: Any) -> JupyterClient:
        return JupyterClient(
            base_url="https://jupyter.example.test/jupyter",
            token=SecretStr("test-secret"),
            http_timeout=1,
            max_ws_message_bytes=512,
            transport=httpx.MockTransport(handler),
            **kwargs,
        )

    async def test_rest_and_websocket_keep_base_path_and_header_auth(self) -> None:
        socket = Socket()
        observed_urls = []

        def rest(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers.get("Authorization"), "token test-secret")
            observed_urls.append(str(request.url))
            return httpx.Response(200, json={"type": "notebook"})

        async def websocket(url: str, **kwargs: Any) -> ClientConnection:
            self.assertEqual(kwargs["additional_headers"], {"Authorization": "token test-secret"})
            self.assertEqual(kwargs["max_size"], 512)
            observed_urls.append(url)
            return cast(ClientConnection, socket)

        async with self.client(rest, websocket_connect=websocket) as client:
            await client.health_check()
            await client.get_contents("notebooks/a b#.ipynb", content=False)
            async with client.connect_channels("test-kernel", client_session_id="session id") as channels:
                await channels.send({"channel": "shell"})
                self.assertEqual(await channels.recv(), {"channel": "shell"})

        self.assertTrue(socket.closed)
        self.assertEqual([json.loads(frame) for frame in socket.sent], [{"channel": "shell"}])
        self.assertEqual(
            observed_urls,
            [
                "https://jupyter.example.test/jupyter/api/status",
                "https://jupyter.example.test/jupyter/api/contents/notebooks/a%20b%23.ipynb?content=0",
                "wss://jupyter.example.test/jupyter/api/kernels/test-kernel/channels?session_id=session+id",
            ],
        )

    async def test_handles_http_status_and_json_without_exposing_response(self) -> None:
        for status, expected_code in (
            (401, "AUTH_FAILED"),
            (403, "AUTH_FAILED"),
            (404, "NOT_FOUND"),
            (409, "CONFLICT"),
        ):
            with self.subTest(status=status):
                async with self.client(lambda _: httpx.Response(status, text="test-secret")) as client:
                    with self.assertRaises(JupyterError) as error:
                        await client.get_kernel("test-kernel")
                self.assertEqual(error.exception.code, expected_code)
                self.assertEqual(error.exception.status_code, status)
                self.assertNotIn("test-secret", str(error.exception))

        async with self.client(lambda _: httpx.Response(200, content=b"not-json")) as client:
            with self.assertRaises(JupyterError) as error:
                await client.get_kernel("test-kernel")
        self.assertEqual(error.exception.code, "INVALID_MESSAGE")

        async with self.client(lambda _: httpx.Response(204)) as client:
            self.assertIsNone(await client.shutdown_kernel("test-kernel"))

    async def test_get_retries_but_post_does_not_repeat(self) -> None:
        seen: list[str] = []

        def unstable(request: httpx.Request) -> httpx.Response:
            seen.append(request.method)
            if seen.count("GET") == 2 and request.method == "GET":
                return httpx.Response(200, json={"id": "test"})
            raise httpx.ConnectError("connection failed", request=request)

        async with self.client(unstable) as client:
            self.assertEqual(await client.get_kernel("test"), {"id": "test"})
            with self.assertRaises(JupyterError) as error:
                await client.start_kernel("python3")

        self.assertEqual(seen, ["GET", "GET", "POST"])
        self.assertFalse(error.exception.retryable)

    async def test_contents_size_limit_closes_stream_before_draining_it(self) -> None:
        stream = ChunkedContents()

        def rest(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers.get("Accept-Encoding"), "identity")
            return httpx.Response(200, stream=stream)

        async with self.client(rest) as client:
            with self.assertRaises(JupyterError) as error:
                await client.get_contents("notebooks/a.ipynb", max_bytes=15)

        self.assertEqual(error.exception.code, "RESPONSE_TOO_LARGE")
        self.assertEqual(stream.reads, 2)
        self.assertTrue(stream.closed)

    async def test_bounded_contents_accepts_json_and_enforces_content_length(self) -> None:
        async with self.client(lambda _: httpx.Response(200, json={"content": "a"})) as client:
            self.assertEqual(
                await client.get_contents("notebooks/a.ipynb", max_bytes=32), {"content": "a"}
            )
            with self.assertRaises(JupyterError) as error:
                await client.get_contents("notebooks/a.ipynb", max_bytes=2)
        self.assertEqual(error.exception.code, "RESPONSE_TOO_LARGE")

    async def test_raw_notebook_contents_asks_for_file_text(self) -> None:
        def rest(request: httpx.Request) -> httpx.Response:
            self.assertEqual(dict(request.url.params), {"content": "1", "type": "file", "format": "text"})
            return httpx.Response(200, json={"type": "file", "format": "text", "content": "{}"})

        async with self.client(rest) as client:
            model = await client.get_contents("notebooks/a.ipynb", as_file=True, max_bytes=128)
        self.assertEqual(model["content"], "{}")

    async def test_channel_rejects_binary_invalid_and_oversize_messages(self) -> None:
        socket = Socket()
        channels = KernelChannels(cast(ClientConnection, socket), max_message_bytes=512)
        for frame, code in [
            (b"{}", "UNSUPPORTED_PROTOCOL"),
            ("not-json", "INVALID_MESSAGE"),
            ("[]", "INVALID_MESSAGE"),
            (ConnectionClosedError(None, Close(1009, "too large")), "FRAME_TOO_LARGE"),
        ]:
            with self.subTest(code=code, frame=frame):
                socket.inbound = frame
                with self.assertRaises(JupyterError) as error:
                    await channels.recv()
                self.assertEqual(error.exception.code, code)

        with self.assertRaises(JupyterError) as error:
            await channels.send({"value": "ã" * 300})
        self.assertEqual(error.exception.code, "FRAME_TOO_LARGE")
        self.assertTrue(error.exception.retryable)
        self.assertEqual(socket.sent, [])

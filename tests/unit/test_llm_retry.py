"""Offline regression tests for retryable LLM transport failures."""

import json
import socket
import ssl
import unittest
from http.client import IncompleteRead
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from src.llm.base import LLMCaller


class LLMRetryTests(unittest.TestCase):
    def make_caller(self):
        caller = LLMCaller("test", "https://example.invalid", max_attempts=3)
        caller._request = Mock()
        caller._parse = Mock(return_value="parsed")
        return caller

    @patch("src.llm.base.time.sleep")
    def test_transient_transport_errors_are_retried(self, sleep):
        for error in [
            TimeoutError("timeout"),
            ConnectionResetError("reset"),
            IncompleteRead(b"partial"),
            URLError(TimeoutError("timeout")),
            URLError(ConnectionRefusedError("refused")),
            URLError(socket.gaierror(socket.EAI_AGAIN, "temporary DNS failure")),
            HTTPError("https://example.invalid", 429, "rate limited", {}, None),
        ]:
            with self.subTest(error=error):
                caller = self.make_caller()
                sleep.reset_mock()
                caller._request.side_effect = [error, {"ok": True}]
                self.assertEqual(caller.call("prompt"), "parsed")
                self.assertEqual(caller._request.call_count, 2)
                sleep.assert_called_once()
                caller._parse.assert_called_once_with({"ok": True})

    @patch("src.llm.base.time.sleep")
    def test_non_retryable_errors_fail_immediately(self, sleep):
        for error in [
            HTTPError("https://example.invalid", 401, "unauthorized", {}, None),
            URLError(ssl.SSLCertVerificationError("invalid certificate")),
            URLError(socket.gaierror(socket.EAI_NONAME, "unknown host")),
            json.JSONDecodeError("invalid JSON", "", 0),
        ]:
            with self.subTest(error=error):
                caller = self.make_caller()
                sleep.reset_mock()
                caller._request.side_effect = error
                with self.assertRaises(type(error)) as raised:
                    caller.call("prompt")
                self.assertIs(raised.exception, error)
                caller._request.assert_called_once()
                caller._parse.assert_not_called()
                sleep.assert_not_called()

    @patch("src.llm.base.time.sleep")
    def test_exhaustion_preserves_last_exception(self, sleep):
        caller = self.make_caller()
        last_error = TimeoutError("last attempt")
        caller._request.side_effect = [
            URLError(TimeoutError("first")),
            ConnectionResetError("second"),
            last_error,
        ]
        with self.assertRaises(TimeoutError) as raised:
            caller.call("prompt")
        self.assertIs(raised.exception, last_error)
        self.assertEqual(caller._request.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        caller._parse.assert_not_called()

    @patch("src.llm.base.time.sleep")
    def test_parser_errors_are_not_retried(self, sleep):
        caller = self.make_caller()
        caller._request.return_value = {}
        caller._parse.side_effect = ValueError("bad response")
        with self.assertRaises(ValueError):
            caller.call("prompt")
        caller._request.assert_called_once()
        sleep.assert_not_called()

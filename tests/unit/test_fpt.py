"""Offline tests for FPT Token Factory requests and completion parsing."""

import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from src.llm.fpt import FPTCaller
from src.schemas.messages import FinishReason


def completion(reason="stop", content="Answer"):
    return {
        "choices": [{"finish_reason": reason, "message": {"content": content}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    }


class FPTCallerTests(unittest.TestCase):
    def test_request_and_envelope(self):
        caller = FPTCaller("test-key", max_tokens=4096)
        body = {"code": 200, "message": "OK", "data": completion()}
        with patch("src.llm.fpt.urlopen", return_value=io.BytesIO(json.dumps(body).encode())) as send:
            result = caller.call("Hello")
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://token-api.fpt.ai/v1/chat/completions")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(json.loads(request.data), {
            "model": "VN:DeepSeek-V4.1-Flash",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
            "temperature": 1.0,
            "max_tokens": 4096,
            "stream": False,
        })
        self.assertEqual(result.content, "Answer")
        self.assertEqual(result.finish_reason, FinishReason.STOP)
        self.assertEqual(result.provider_finish_reason, "stop")
        self.assertEqual(result.token_usage.total_tokens, 150)

    def test_standard_chat_completion(self):
        caller = FPTCaller("test")
        self.assertEqual(caller._parse(completion()).content, "Answer")

    def test_non_stop_reasons(self):
        caller = FPTCaller("test")
        for raw, expected in [
            ("length", FinishReason.LENGTH),
            ("content_filter", FinishReason.BLOCKED),
            ("tool_calls", FinishReason.ERROR),
            (None, FinishReason.UNKNOWN),
        ]:
            with self.subTest(raw=raw):
                result = caller._parse(completion(raw, None))
                self.assertEqual(result.finish_reason, expected)
                self.assertEqual(result.content, "")

    def test_invalid_responses(self):
        caller = FPTCaller("test")
        for body in [
            {"code": 401, "data": completion()},
            {"code": 200, "data": None},
            {"choices": []},
            {"error": {"message": "failure"}},
            completion("error"),
            completion("stop", None),
            {"choices": completion()["choices"]},
        ]:
            with self.subTest(body=body):
                with self.assertRaises(RuntimeError):
                    caller._parse(body)

    @patch("src.llm.base.time.sleep")
    @patch("src.llm.fpt.urlopen")
    def test_http_retry_uses_base_policy(self, send, sleep):
        caller = FPTCaller("test")
        send.side_effect = [
            HTTPError(caller._url, 429, "Busy", {}, None),
            io.BytesIO(json.dumps(completion()).encode()),
        ]
        self.assertEqual(caller.call("Hello").content, "Answer")
        self.assertEqual(send.call_count, 2)
        sleep.assert_called_once()

    def test_blank_api_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "FPT_API_KEY"):
            FPTCaller(" ")

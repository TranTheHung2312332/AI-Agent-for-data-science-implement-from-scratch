"""Offline checks for the CLI's provider selection and the OpenRouter adapter."""

import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from src.agent.parser import parse_llm_text
from src.config import Settings
from src.llm.gemini import GeminiCaller
from src.llm.openrouter import OpenRouterCaller
from src.main import create_llm_caller, main


class OpenRouterTests(unittest.TestCase):
    def test_openrouter_without_gemini_key(self):
        env = {
            "DSA_LLM_PROVIDER": "openrouter",
            "OPENROUTER_API_KEY": "router-test-key",
            "OPENROUTER_MODEL": "example/model",
        }
        with patch.dict(os.environ, env, clear=True):
            config = Settings(_env_file=None, API_KEY=None)
        self.assertNotIn("router-test-key", repr(config))
        caller = create_llm_caller(config)
        self.assertIsInstance(caller, OpenRouterCaller)

        text = '<tool_call>{"name":"read_file","arguments":{"path":"x"}}</tool_call>'
        result = {
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
        with patch("src.llm.openrouter.urlopen", return_value=io.BytesIO(json.dumps(result).encode())) as send:
            response = caller.call("Xin chào")
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer router-test-key")
        self.assertFalse(request.has_header("X-goog-api-key"))
        self.assertEqual(json.loads(request.data), {
            "model": "example/model",
            "messages": [{"role": "user", "content": "Xin chào"}],
        })
        self.assertEqual(response.content, text)
        self.assertEqual(response.finish_reason, "stop")
        self.assertEqual(response.token_usage.model_dump(), {
            "input_tokens": 11, "output_tokens": 7, "total_tokens": 18,
        })
        self.assertEqual(parse_llm_text(response.content)[2][0].name, "read_file")

    def test_cli_round_trip(self):
        env = {"DSA_LLM_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "test"}
        reply = json.dumps({
            "choices": [{"message": {"content": "answer from OpenRouter"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        }).encode()
        with (
            patch.dict(os.environ, env, clear=True),
            patch("src.main.load_settings", return_value=Settings(_env_file=None, API_KEY=None)),
            patch("builtins.input", side_effect=["hello", EOFError]),
            patch("src.llm.openrouter.urlopen", return_value=io.BytesIO(reply)) as send,
            patch("builtins.print") as output,
            self.assertRaises(EOFError),
        ):
            main()
        send.assert_called_once()
        self.assertIn("hello", json.loads(send.call_args.args[0].data)["messages"][0]["content"])
        output.assert_any_call("Chatbot: answer from OpenRouter")

    def test_default_provider_is_unchanged(self):
        with patch.dict(os.environ, {}, clear=True):
            config = Settings(_env_file=None, API_KEY="gemini-test-key")
        self.assertIsInstance(create_llm_caller(config), GeminiCaller)

    def test_no_implicit_fallback_to_gemini(self):
        with patch.dict(os.environ, {"DSA_LLM_PROVIDER": "openrouter"}, clear=True):
            config = Settings(_env_file=None, API_KEY="gemini-test-key")
        self.assertEqual(config.openrouter_model, "openrouter/free")
        with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
            create_llm_caller(config)

    def test_invalid_responses_are_not_executed(self):
        caller = OpenRouterCaller("test", "example/model")
        for body in [
            {"error": {"code": 402}},
            {"choices": []},
            {"choices": [{"message": {"content": None}}]},
            {"choices": [{"finish_reason": "error", "message": {"content": "partial"}}]},
        ]:
            with self.subTest(body=body), self.assertRaisesRegex(RuntimeError, "OpenRouter"):
                caller._parse(body)

    @patch("src.llm.base.time.sleep")
    @patch("src.llm.openrouter.urlopen")
    def test_retries_preserve_last_http_error(self, send, sleep):
        caller = OpenRouterCaller("test", "example/model")
        caller.max_attempts = 2
        send.side_effect = HTTPError("https://openrouter.ai", 429, "Busy", {}, None)
        with self.assertRaises(HTTPError) as raised:
            caller.call("test")
        self.assertEqual(raised.exception.code, 429)
        self.assertEqual(send.call_count, 2)
        sleep.assert_called_once()
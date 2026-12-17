"""Offline tests for provider finish-reason normalization."""

import unittest

from src.llm.gemini import GeminiCaller
from src.llm.openrouter import OpenRouterCaller
from src.schemas.messages import FinishReason


class FinishReasonTests(unittest.TestCase):
    def test_gemini_finish_reason(self):
        caller = GeminiCaller("test", "https://example.invalid")
        for raw, expected in [
            ("STOP", FinishReason.STOP),
            ("MAX_TOKENS", FinishReason.LENGTH),
            ("SAFETY", FinishReason.BLOCKED),
            ("OTHER", FinishReason.UNKNOWN),
            (None, FinishReason.UNKNOWN),
        ]:
            with self.subTest(raw=raw):
                response = caller._parse({
                    "candidates": [{
                        "finishReason": raw,
                        "content": {"parts": [{"text": "Answer"}]},
                    }],
                    "usageMetadata": {
                        "promptTokenCount": 4,
                        "candidatesTokenCount": 2,
                        "totalTokenCount": 8,
                    },
                })
                self.assertEqual(response.finish_reason, expected)
                self.assertEqual(response.provider_finish_reason, raw)
                self.assertEqual(response.token_usage.total_tokens, 8)

    def test_gemini_blocked_without_candidates(self):
        caller = GeminiCaller("test", "https://example.invalid")
        response = caller._parse({"promptFeedback": {"blockReason": "SAFETY"}})
        self.assertEqual(response.finish_reason, FinishReason.BLOCKED)
        self.assertEqual(response.content, "")

    def test_gemini_truncated_without_text(self):
        caller = GeminiCaller("test", "https://example.invalid")
        response = caller._parse({
            "candidates": [{"finishReason": "MAX_TOKENS"}],
            "usageMetadata": {"promptTokenCount": 4, "totalTokenCount": 8},
        })
        self.assertEqual(response.finish_reason, FinishReason.LENGTH)
        self.assertEqual(response.content, "")
        self.assertEqual(response.token_usage.total_tokens, 8)

    def test_openrouter_finish_reason(self):
        caller = OpenRouterCaller("test", "example/model")
        for raw, expected in [
            ("stop", FinishReason.STOP),
            ("length", FinishReason.LENGTH),
            ("content_filter", FinishReason.BLOCKED),
            ("tool_calls", FinishReason.ERROR),
            (None, FinishReason.UNKNOWN),
            ("unexpected", FinishReason.UNKNOWN),
        ]:
            with self.subTest(raw=raw):
                response = caller._parse({
                    "choices": [{"finish_reason": raw, "message": {"content": "Answer"}}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                })
                self.assertEqual(response.finish_reason, expected)
                self.assertEqual(response.provider_finish_reason, raw)

    def test_openrouter_truncated_without_text(self):
        caller = OpenRouterCaller("test", "example/model")
        response = caller._parse({
            "choices": [{"finish_reason": "length", "message": {"content": None}}],
        })
        self.assertEqual(response.finish_reason, FinishReason.LENGTH)
        self.assertEqual(response.content, "")

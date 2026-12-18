"""Offline tests for FPT configuration and provider selection."""

import unittest
from unittest.mock import patch

from src.llm.fpt import FPTCaller


class FPTProviderFactoryTests(unittest.TestCase):
    def test_provider_factory_from_settings(self):
        from src.config import Settings
        from src.main import create_llm_caller

        with patch.dict("os.environ", {
            "DSA_LLM_PROVIDER": "fpt",
            "FPT_API_KEY": "test-key",
            "FPT_MODEL": "test-model",
            "FPT_MAX_TOKENS": "2048",
            "FPT_TEMPERATURE": "0.5",
        }, clear=True):
            settings = Settings(_env_file=None, API_KEY=None)
        self.assertNotIn("test-key", repr(settings))
        caller = create_llm_caller(settings)
        self.assertIsInstance(caller, FPTCaller)
        self.assertEqual(caller.model, "test-model")
        self.assertEqual(caller.max_tokens, 2048)
        self.assertEqual(caller.temperature, 0.5)

    def test_provider_factory_requires_fpt_key(self):
        from src.config import Settings
        from src.main import create_llm_caller

        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(
                _env_file=None, llm_provider="fpt", fpt_api_key=None, API_KEY=None,
            )
        with self.assertRaisesRegex(ValueError, "FPT_API_KEY"):
            create_llm_caller(settings)

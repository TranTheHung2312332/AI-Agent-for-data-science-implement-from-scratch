"""OpenRouter Chat Completions adapter for the agent's text prompt."""

import json
from urllib.request import Request, urlopen

from src.llm.base import LLMCaller
from src.schemas.messages import LLMResponse, TokenUsage


class OpenRouterCaller(LLMCaller):
    def __init__(self, api_key: str, model: str):
        if not api_key.strip():
            raise ValueError("Set OPENROUTER_API_KEY to use OpenRouter")
        if not model.strip():
            raise ValueError("OPENROUTER_MODEL must not be blank")
        super().__init__(
            api_key.strip(),
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key.strip()}",
            },
        )
        self.model = model.strip()

    def _request(self, prompt: str) -> dict:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        request = Request(
            self._url, data=json.dumps(payload).encode("utf-8"), headers=self.headers
        )
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def _parse(self, response: dict) -> LLMResponse:
        choices = response.get("choices") or []
        choice = choices[0] if choices else {}
        error = response.get("error") or choice.get("error")
        if error or choice.get("finish_reason") == "error":
            code = error.get("code", "unknown") if isinstance(error, dict) else "unknown"
            raise RuntimeError(f"OpenRouter generation failed (code {code})")

        text = (choice.get("message") or {}).get("content")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("OpenRouter returned no assistant text")

        usage = response.get("usage") or {}
        inputs = usage.get("prompt_tokens") or 0
        outputs = usage.get("completion_tokens") or 0
        return LLMResponse(
            content=text,
            finish_reason=choice.get("finish_reason"),
            token_usage=TokenUsage(
                input_tokens=inputs,
                output_tokens=outputs,
                total_tokens=usage.get("total_tokens") or inputs + outputs,
            ),
        )

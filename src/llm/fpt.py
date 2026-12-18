"""FPT Token Factory adapter for the agent's text protocol."""

import json
from urllib.request import Request, urlopen

from src.llm.base import LLMCaller
from src.schemas.messages import FinishReason, LLMResponse, TokenUsage


_FINISH_REASONS = {
    "stop": FinishReason.STOP,
    "length": FinishReason.LENGTH,
    "content_filter": FinishReason.BLOCKED,
    "error": FinishReason.ERROR,
    "tool_calls": FinishReason.ERROR,
    "function_call": FinishReason.ERROR,
}


class FPTCaller(LLMCaller):
    def __init__(
        self,
        api_key: str,
        model: str = "VN:DeepSeek-V4.1-Flash",
        *,
        max_tokens: int = 8192,
        temperature: float = 1.0,
    ):
        if not api_key.strip():
            raise ValueError("Set FPT_API_KEY to use FPT Token Factory")
        if not model.strip():
            raise ValueError("FPT_MODEL must not be blank")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")

        super().__init__(
            api_key.strip(),
            "https://token-api.fpt.ai/v1/chat/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key.strip()}",
            },
        )
        self.model = model.strip()
        self.max_tokens = max_tokens
        self.temperature = temperature

    def _request(self, prompt: str) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}],
                }
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        request = Request(
            self._url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self.headers,
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def _parse(self, response: dict) -> LLMResponse:
        if not isinstance(response, dict):
            raise RuntimeError("FPT returned an invalid response")

        # FPT examples use both an envelope and a standard Chat Completions body.
        if "code" in response or "data" in response:
            if response.get("code") != 200:
                raise RuntimeError("FPT API reported an unsuccessful completion")
            data = response.get("data")
        else:
            data = response

        if not isinstance(data, dict):
            raise RuntimeError("FPT returned invalid completion data")
        if data.get("error") or response.get("error"):
            raise RuntimeError("FPT generation failed")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("FPT returned no valid completion choice")

        choice = choices[0]
        raw_reason = choice.get("finish_reason")
        if raw_reason is not None and not isinstance(raw_reason, str):
            raise RuntimeError("FPT returned an invalid finish reason")
        if choice.get("error") or raw_reason == "error":
            raise RuntimeError("FPT generation failed")
        finish_reason = _FINISH_REASONS.get(raw_reason, FinishReason.UNKNOWN)

        message = choice.get("message") or {}
        if not isinstance(message, dict):
            raise RuntimeError("FPT returned an invalid assistant message")
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            if finish_reason == FinishReason.STOP:
                raise RuntimeError("FPT returned no assistant text")
            text = ""

        usage = data.get("usage")
        if usage is None and finish_reason != FinishReason.STOP:
            usage = {}
        if not isinstance(usage, dict):
            raise RuntimeError("FPT returned no valid token usage")
        if finish_reason == FinishReason.STOP:
            if not all(key in usage and usage[key] is not None for key in (
                "prompt_tokens", "completion_tokens", "total_tokens"
            )):
                raise RuntimeError("FPT returned incomplete token usage")

        inputs = usage.get("prompt_tokens") or 0
        outputs = usage.get("completion_tokens") or 0
        total = usage.get("total_tokens")
        return LLMResponse(
            content=text,
            finish_reason=finish_reason,
            provider_finish_reason=raw_reason,
            token_usage=TokenUsage(
                input_tokens=inputs,
                output_tokens=outputs,
                total_tokens=total if total is not None else inputs + outputs,
            ),
        )

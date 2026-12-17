from src.schemas.messages import FinishReason, LLMResponse, TokenUsage

from src.llm.base import LLMCaller

from urllib.request import Request, urlopen

import json

_FINISH_REASONS = {
    "STOP": FinishReason.STOP,
    "MAX_TOKENS": FinishReason.LENGTH,
    "SAFETY": FinishReason.BLOCKED,
    "RECITATION": FinishReason.BLOCKED,
    "BLOCKLIST": FinishReason.BLOCKED,
    "PROHIBITED_CONTENT": FinishReason.BLOCKED,
    "SPII": FinishReason.BLOCKED,
    "MALFORMED_FUNCTION_CALL": FinishReason.ERROR,
    "UNEXPECTED_TOOL_CALL": FinishReason.ERROR,
}


class GeminiCaller(LLMCaller):
    def __init__(self, _api_key: str, _url: str):
        super().__init__(_api_key, _url)


    def _request(
        self,
        prompt: str,
        thinking_level: str = "medium",
        include_thoughts: bool = False,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64
    ):
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}]
                }
            ],
            "generationConfig": {
                "temperature": temperature,
                "topP": top_p,
                "topK": top_k,
                "thinkingConfig": {
                    "thinkingLevel": thinking_level,
                    "includeThoughts": include_thoughts
                }
            }
        }

        request = Request(
            url=self._url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self.headers,
            method="POST"
        )

        with urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)

        return result

    def _parse(self, response: dict) -> LLMResponse:
        candidates = response.get("candidates") or []
        candidate = candidates[0] if candidates else {}
        raw_reason = candidate.get("finishReason")
        finish_reason = _FINISH_REASONS.get(raw_reason, FinishReason.UNKNOWN)
        if not candidates:
            raw_reason = (response.get("promptFeedback") or {}).get("blockReason")
            if raw_reason and raw_reason != "BLOCK_REASON_UNSPECIFIED":
                finish_reason = FinishReason.BLOCKED

        text = "".join(
            part["text"]
            for part in (candidate.get("content") or {}).get("parts", [])
            if "text" in part and not part.get("thought", False)
        )

        usage = response.get("usageMetadata") or {}
        if finish_reason == FinishReason.STOP:
            # Keep successful responses accountable to the token budget.
            input_tokens = usage["promptTokenCount"]
            total_tokens = usage["totalTokenCount"]
        else:
            input_tokens = usage.get("promptTokenCount", 0)
            total_tokens = usage.get("totalTokenCount")
        output_tokens = usage.get("candidatesTokenCount", 0)

        return LLMResponse(
            content=text,
            token_usage=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens if total_tokens is not None else input_tokens + output_tokens,
            ),
            finish_reason=finish_reason,
            provider_finish_reason=raw_reason,
        )

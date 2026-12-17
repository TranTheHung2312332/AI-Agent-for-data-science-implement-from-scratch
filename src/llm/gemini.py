from src.schemas.messages import LLMResponse, TokenUsage

from src.llm.base import LLMCaller

from urllib.request import Request, urlopen

import json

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
        c = response['candidates'][0]
        text = "".join(
            part["text"]
            for part in c["content"]["parts"]
            if "text" in part and not part.get("thought", False)
        )

        u = response['usageMetadata']
        input_tokens = u['promptTokenCount']
        output_tokens = u['candidatesTokenCount']
        total_tokens = u['totalTokenCount']

        token_usages = TokenUsage(
            input_tokens=input_tokens, 
            output_tokens=output_tokens, 
            total_tokens=total_tokens
        )

        return LLMResponse(
            content=text,
            token_usage=token_usages,
            finish_reason=c['finishReason']
        )

    


            
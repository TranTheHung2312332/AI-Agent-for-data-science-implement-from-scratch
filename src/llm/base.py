import socket
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError

from src.schemas.messages import LLMResponse

import time
import random


_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def _is_retryable_network_error(error: BaseException) -> bool:
    reason = error.reason if isinstance(error, URLError) else error
    if isinstance(reason, socket.gaierror):
        return reason.errno == socket.EAI_AGAIN
    return isinstance(reason, (TimeoutError, ConnectionError, IncompleteRead))

class LLMCaller:
    def __init__(self, api_key: str, url: str, headers: dict = None, timeout: int = 180, max_attempts: int = 5, base_delay: float = 2.0, max_delay: float = 30.0):
        self._api_key = api_key
        self._url = url
        self.headers = headers
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay

        if self.max_attempts < 1:
            raise RuntimeError("Max Attempts must be at least 1")

        if not headers:
            self.headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key
            }

    def _request(self, prompt: str):
        ...

    def _parse(self, response):
        ...

    def call(self, prompt: str) -> LLMResponse:
        for attempt in range(self.max_attempts):
            try: 
                response = self._request(prompt)
                break

            except HTTPError as e:
                if e.code not in _RETRYABLE_STATUS_CODES or attempt == self.max_attempts - 1:
                    raise

            except (URLError, TimeoutError, ConnectionError, IncompleteRead, socket.gaierror) as e:
                if not _is_retryable_network_error(e) or attempt == self.max_attempts - 1:
                    raise

            backoff = min(self.max_delay, self.base_delay * 2 ** attempt)
            delay = random.uniform(0, backoff)
            print(f"\033[33mSystem: Failed to call API, retry after {delay}s\033[0m")
            time.sleep(delay)

        return self._parse(response)

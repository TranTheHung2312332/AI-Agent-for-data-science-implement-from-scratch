import json

from uuid import uuid4

from src.schemas.tools import ToolCall

from src.agent.formatter import format_arguments

import math

import re


OPEN_TAG = "<tool_call>"
CLOSE_TAG = "</tool_call>"
_JSON_SPACE = re.compile(r"[ \t\r\n]*")


class _ParseError(ValueError):
    """Only use fixed messages here. Do not echo untrusted payloads."""


def _reject_constant(_token: str):
    raise _ParseError("Non-finite JSON number")


def _finite_float(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):  # Also handles 1e999, unlike parse_constant.
        raise _ParseError("Non-finite JSON number")
    return number


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise _ParseError("Duplicate JSON key")
        result[key] = value
    return result


_DECODER = json.JSONDecoder(
    parse_constant=_reject_constant,
    parse_float=_finite_float,
    object_pairs_hook=_unique_keys,
)


def _read_call(source: str, start: int) -> "tuple[ToolCall, int]":
    start = _JSON_SPACE.match(source, start).end()
    data, end = _DECODER.raw_decode(source, start)
    if not isinstance(data, dict):
        raise _ParseError("Tool call must be a JSON object")

    call = ToolCall(
        id=uuid4(),
        name=data.get("name"),
        arguments=data.get("arguments"),
    )
    return call, _JSON_SPACE.match(source, end).end()


def _display(call: "ToolCall") -> str:
    return f"call {call.name}({format_arguments(call.arguments)})"


def _warning(error: Exception) -> str:
    if isinstance(error, _ParseError):
        message = str(error)
    elif isinstance(error, json.JSONDecodeError):
        message = f"JSON parse failed at character {error.pos}"
    elif isinstance(error, (RecursionError, OverflowError)):
        message = "Tool call exceeds parser limits"
    else:
        # Includes Pydantic ValidationError. Its text can contain input data.
        message = "Invalid tool call or unsupported value"
    return f"<tool_parse_error>{message}</tool_parse_error>"


def parse_tool(tool_call_format: str) -> "tuple[str, ToolCall | str]":
    """Parse exactly one JSON payload, without the surrounding tags."""
    try:
        call, end = _read_call(tool_call_format, 0)
        if end != len(tool_call_format):
            raise _ParseError("Unexpected content after JSON")
        return _display(call), call
    except (ValueError, RecursionError, OverflowError) as error:
        return "warning", _warning(error)


# Recognize Markdown code only outside JSON. Keep the original text intact.
_LINE_START = r"(?<![^\r\n])"
_QUOTES = r"(?:[ \t]*>)*(?:(?<=>)[ \t])?"
_LIST = r"(?: {0,3}(?:[-+*]|[0-9]{1,9}[.)])[ \t]+)?"
_TOKEN = re.compile(
    rf"{_LINE_START}(?P<prefix>{_QUOTES}{_LIST}) {{0,3}}"
    r"(?P<fence>`{3,}|~{3,})[^\r\n]*"
    rf"|{_LINE_START}{_QUOTES}(?P<indent> {{4}}| {{0,3}}\t)[^\r\n]*"
    r"|(?P<ticks>`+)"
    rf"|{OPEN_TAG}|{CLOSE_TAG}"
)


def _after_fence(text: str, match: re.Match) -> int:
    marker = match["fence"]
    prefix = match["prefix"]
    # A shorter run or a different marker cannot close the block.
    quote_depth = prefix.count(">")
    quotes = rf"(?:[ \t]*>){{{quote_depth}}}(?:(?<=>)[ \t])?"
    list_width = len(re.sub(rf"^{_QUOTES}", "", prefix).expandtabs(4))
    closing = re.compile(
        rf"{_LINE_START}{quotes} {{0,{list_width + 3}}}"
        rf"{marker[0]}{{{len(marker)},}}[ \t]*(?=[\r\n]|$)"
    )
    end = closing.search(text, match.end())
    return end.end() if end else len(text)


def _after_inline(text: str, match: re.Match) -> int:
    for token in _TOKEN.finditer(text, match.end()):
        if token["fence"]:  # An inline span must never eat a block opener.
            return token.start()
        if token["ticks"] == match["ticks"]:
            return token.end()
    # Conservatively treat an unfinished example as code through EOF.
    return len(text)


def parse_llm_text(response: str) -> "tuple[str, str, list[ToolCall]]":
    """Return (answer, warning, calls). Any error invalidates the entire batch."""
    if not response or not response.strip():
        return "", "Warning: <tool_parse_error>Empty response</tool_parse_error>", []

    parts: list[str] = []
    calls: list[ToolCall] = []
    seen: set[tuple[str, str]] = set()
    cursor = plain_start = 0
    try:
        while match := _TOKEN.search(response, cursor):
            cursor = match.end()
            if match["fence"]:
                cursor = _after_fence(response, match)
                continue
            if match["indent"]:
                continue
            if match["ticks"]:
                cursor = _after_inline(response, match)
                continue
            if match[0] == CLOSE_TAG:
                raise _ParseError("Unexpected closing tool_call tag")

            call, end = _read_call(response, cursor)
            if not response.startswith(CLOSE_TAG, end):
                raise _ParseError("Expected closing tool_call tag immediately after JSON")

            key = (call.name, json.dumps(call.arguments, sort_keys=True, allow_nan=False))
            if key in seen:
                raise _ParseError("Duplicate tool call")
            seen.add(key)
            calls.append(call)
            parts.extend((response[plain_start:match.start()], "\n", _display(call)))
            plain_start = cursor = end + len(CLOSE_TAG)

    except (ValueError, RecursionError, OverflowError) as error:
        # No partial answer, call previews or executable calls on failure.
        return "", "Warning: " + _warning(error), []

    parts.append(response[plain_start:])
    return "".join(parts), "", calls
from src.schemas.tools import ToolDefinition

def read_file(*, path: str) -> str:
    with open(path, mode="r", encoding="utf-8") as f:
        content = f.read()

    return content

_read_file_definition = ToolDefinition(
    name="read_file",
    description="Read the file with the provided path if it's existed",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "path of the file"
            }
        },
        "required": ["path"],
        "additionalProperties": False
    },
    timeout=60.0,
    retryable=False
)

read_file_tool = {
    "definition": _read_file_definition,
    "execution": read_file
}


import json

from ddgs import DDGS

def search(*, query: str, max_results: int = 5) -> str:
    if not query.strip():
        return "Error: Search query must not be empty."

    if not 1 <= max_results <= 20:
        return "Error: max_results must be between 1 and 20."

    try:
        results = DDGS(timeout=10).text(
            query,
            max_results=max_results
        )

        data = [
            {
                "title": result.get("title", ""),
                "url": result.get("href", ""),
                "snippet": result.get("body", "")
            }
            for result in results
        ]

        return json.dumps(data, ensure_ascii=False, indent=2)

    except Exception as e:
        return f"Search failed: {str(e)}"


_search_definition = ToolDefinition(
    name="search",
    description=(
        "Search the internet for relevant information using "
        "a search query. Returns titles, URLs, and snippets "
        "of matching web pages. Use this tool when external "
        "or up-to-date information is needed."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query or keywords.",
                "minLength": 1
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of search results.",
                "default": 5,
                "minimum": 1,
                "maximum": 20
            }
        },
        "required": ["query"],
        "additionalProperties": False
    },
    timeout=60.0,
    retryable=True,
)

search_tool = {
    "definition": _search_definition,
    "execution": search
}
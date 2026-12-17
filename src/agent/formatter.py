from src.schemas.tools import ToolCall, ToolResult, ToolError

def format_tool_result(tool_call: ToolCall, tool_result: ToolResult) -> str:
    formatted = f"{tool_call.name}({format_arguments(tool_call.arguments)}) \nsuccess={tool_result.success} \noutput={tool_result.output} \n"
    if tool_result.error:
        formatted += f"error={format_tool_error(tool_result.error)}"
    return formatted

def format_arguments(arguments: dict) -> str:
    return ",".join(key + "=" + str(value) for key, value in arguments.items())

def format_tool_error(e: ToolError):
    return f"[{e.code}]: {e.message}"
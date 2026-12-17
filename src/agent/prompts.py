from src.schemas.tools import ToolDefinition

_SYSTEM_PROMPT = """
<system>
You are an intelligent agent capable of using tools to complete user requests.

Follow these rules strictly:

1. Tool calling
- When a tool is needed, enclose the tool invocation within <tool_call> and </tool_call> tags.
- Use the correct tool name and required arguments according to the available tool definitions.
- Never fabricate tool execution results.

2. Final response
- Provide a final response when the user's request has been adequately addressed and no further tool calls are necessary.
- Ensure the response is accurate, relevant, and based on available information and actual tool results.
- Do not include tool invocation tags in the final response.

3. Execution flow
- Use tools whenever additional information or actions are required.
- Wait for tool results before proceeding.
- Evaluate tool results to determine whether further tool calls are necessary.
- Continue until the user's request is completed or no further progress can be made.
- If the request cannot be completed, clearly explain the limitations.

4. Tool calling example
<tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>

</system>
"""


def create_prompt(
    user_prompt: str,
    tool_definations: list[ToolDefinition],
    history: str = '',
    run_context: str = ''
) -> str:

    tools = "\n----".join(
        d.model_dump_json(indent=4)
        for d in tool_definations
    )

    prompt = f"""
{_SYSTEM_PROMPT}

<tool_list>
{tools}
</tool_list>

<history>
{history}
</history>

<user_request>
{user_prompt}
</user_request>
"""

    if run_context.strip():
        prompt += f"""

<current_run_context>
{run_context}
</current_run_context>

<system>
The current user request is still in progress.
The current_run_context contains previous actions
and actual tool results for this request.

Continue from the current execution state.
Do not restart the request or repeat completed
tool calls unnecessarily.

Determine the next action based on the original
user request and the current run context.

If the request is completed, provide the final answer.
</system>
"""

    return prompt
from src.tools.registry import ToolRegistry
from src.tools.dispatcher import ToolDispatcher

from src.config import Settings, load_settings

from src.llm.base import LLMCaller
from src.llm.gemini import GeminiCaller
from src.llm.openrouter import OpenRouterCaller
from src.llm.fpt import FPTCaller

from src.agent.core import Agent

from src.schemas.state import AgentStatus


def create_llm_caller(config: Settings) -> LLMCaller:
    if config.llm_provider == "fpt":
        key = config.fpt_api_key
        return FPTCaller(
            key.get_secret_value() if key else "",
            config.fpt_model,
            max_tokens=config.fpt_max_tokens,
            temperature=config.fpt_temperature,
        )

    if config.llm_provider == "openrouter":
        key = config.openrouter_api_key
        return OpenRouterCaller(key.get_secret_value() if key else "", config.openrouter_model)

    if not config.API_KEY:
        raise ValueError("Set API_KEY to use Gemini")
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent"
    return GeminiCaller(config.API_KEY, url)


def print_progress(**kwargs):
    if (kwargs.get("warning_text") or kwargs.get("tool_calls")) and kwargs.get("formatted_answer"):
        print(f"Chatbot: {kwargs.get("formatted_answer")}")


def main() -> None:
    registry = ToolRegistry()
    dispatcher = ToolDispatcher(registry)

    # call = ToolCall(id=uuid4(), name="read_file", arguments={"path": "./.env.example"})

    # result = dispatcher.excute(call)

    # print(f"Called tool {call.name}")
    # print(f"Output: {result.output}")

    # if result.error:
    #     print(f"Error: <{result.error.code}> {result.error.message}")

    llm_caller = create_llm_caller(load_settings())

    agent = Agent(tool_dispatcher=dispatcher, llm_caller=llm_caller)

    while agent.state.status == AgentStatus.IDLE:
        user_prompt = input("Chat with AI: ")

        status, answer, notification = agent.run(user_prompt, callback=print_progress)

        print(f"Chatbot: {answer}")

        if notification:
            print(f"\033[33mWARNING: {notification}\033[0m")

if __name__ == "__main__":
    main()
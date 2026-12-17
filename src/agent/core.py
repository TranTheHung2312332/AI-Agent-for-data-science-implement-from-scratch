from src.agent.prompts import create_prompt

from src.tools.dispatcher import ToolDispatcher

from src.llm.base import LLMCaller

from src.schemas.messages import FinishReason, Message, TokenUsage, MessageRole

from src.schemas.state import AgentState, AgentStatus, RunState, RunStatus

from src.agent.parser import parse_llm_text
from src.agent.formatter import format_tool_result, format_arguments

from uuid import uuid4

import asyncio

from uuid import UUID


from datetime import datetime, UTC

class Agent:
    def __init__(self, tool_dispatcher: ToolDispatcher, 
                 llm_caller: LLMCaller, 
                 max_tool_calls_per_iter: int = 10, 
                 relative_max_tokens_per_conv: int = 500_000,
                 relative_max_tokens_per_run: int = 128_000,
                 max_iterations: int = 10
        ):
        self.max_tool_calls_per_iter = max_tool_calls_per_iter
        self.relative_max_tokens_per_conv = relative_max_tokens_per_conv
        self.max_iterations = max_iterations
        self.relative_max_tokens_per_run = relative_max_tokens_per_run

        self.tool_dispatcher = tool_dispatcher
        self.llm_caller = llm_caller
        
        self.state = AgentState(
            id=uuid4(),
            status=AgentStatus.IDLE,
            token_usage=TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)
        )

    def chat(self, user_prompt: str, history: str = '', run_context: str = ''):
        prompt = create_prompt(
            user_prompt=user_prompt,
            tool_definations=(
                self.tool_dispatcher.tool_registry.list_tools()
            ),
            history=history,
            run_context=run_context
        )

        return self.llm_caller.call(prompt) 

        
    def run(self, user_prompt: str, callback = None) -> tuple[AgentStatus, str, str]:
        if self.state.status != AgentStatus.IDLE:
            raise RuntimeError(f"Agent {self.state.id} cannot launch a new run because its current status is {self.state.status}")

        run_state = RunState(
            id=uuid4(),
            status=RunStatus.RUNNING,
            token_usage=TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0),
            started_at=datetime.now(UTC)
        )

        self.state.runs.append(run_state)
        formatted_answer = ''
        system_notification = ''

        try:
            self.state.status = AgentStatus.RUNNING

            while run_state.status == RunStatus.RUNNING:
                if self.state.token_usage.total_tokens >= self.relative_max_tokens_per_conv:
                    run_state.status = RunStatus.LIMIT_REACHED
                    break

                if run_state.token_usage.total_tokens >= self.relative_max_tokens_per_run:
                    system_notification += "Run has reached limit number of tokens\n"
                    run_state.status = RunStatus.LIMIT_REACHED
                    break

                history = self._get_history(current_run_id=run_state.id)

                run_context = self._get_run_context(run_state)

                response = self.chat(
                    user_prompt=user_prompt,
                    history=history,
                    run_context=run_context
                )

                run_state.token_usage += response.token_usage
                self.state.token_usage += response.token_usage


                run_state.iteration += 1
                if run_state.iteration == 1:
                    run_state.messages.append(Message(
                        id=uuid4(),
                        role=MessageRole.USER,
                        content=user_prompt,
                    ))

                if response.finish_reason != FinishReason.STOP:
                    formatted_answer = ""
                    reason = response.finish_reason.value
                    raw_reason = response.provider_finish_reason
                    detail = f" ({raw_reason})" if raw_reason else ""
                    system_notification += f"LLM generation ended: {reason}{detail}; no tool calls executed.\n"
                    run_state.status = (
                        RunStatus.LIMIT_REACHED
                        if response.finish_reason == FinishReason.LENGTH
                        else RunStatus.FAILED
                    )
                    run_state.messages.append(Message(
                        id=uuid4(),
                        role=MessageRole.SYSTEM,
                        content=f"LLM generation ended: {reason}; response was not processed.",
                    ))
                    break

                formatted_answer, warning_text, tool_calls = parse_llm_text(response.content)

                if callback:
                    callback(
                        formatted_answer=formatted_answer,
                        warning_text=warning_text,
                        tool_calls=tool_calls,
                        run_state=run_state
                    )

                assistant_message = Message(
                    id=uuid4(),
                    role=MessageRole.ASSISTANT,
                    content=response.content,
                )
                run_state.messages.append(assistant_message)


                tool_messages = []
                tool_calls = tool_calls[:self.max_tool_calls_per_iter]
                tasks = asyncio.run(self.tool_dispatcher.execute_many(tool_calls))
                for tool_call, tool_result in tasks:
                    tool_message = Message(
                        id=uuid4(),
                        role=MessageRole.TOOL,
                        content=format_tool_result(tool_call, tool_result)
                    )
                    run_state.tool_calls.append(tool_call)
                    run_state.tool_results.append(tool_result)
                    run_state.messages.append(tool_message)
                    tool_messages.append(tool_message)

                    formatted_answer += f"\nCall {tool_call.name}({format_arguments(tool_call.arguments)})"


                if warning_text:
                    warning_message = Message(
                        id=uuid4(),
                        role=MessageRole.SYSTEM,
                        content=warning_text
                    )
                    run_state.messages.append(warning_message)


                if (len(tool_calls) > 0 or warning_text):
                    if run_state.iteration == self.max_iterations:
                        system_notification += "Run has reached limit number of iterations\n"
                        run_state.status = RunStatus.LIMIT_REACHED

                else:
                    run_state.status = RunStatus.COMPLETED

        except (KeyboardInterrupt, asyncio.CancelledError):
            system_notification += "Stopped run\n"
            run_state.status = RunStatus.CANCELED

        except Exception as e:
            system_notification += f"Failed: {type(e).__name__}: {e}\n"
            run_state.status = RunStatus.FAILED

        finally:
            if run_state.status == RunStatus.RUNNING:
                run_state.status = RunStatus.FAILED

            run_state.finished_at = datetime.now(UTC)

            if self.state.token_usage.total_tokens >= self.relative_max_tokens_per_conv:
                system_notification += "Session has reached limit number of tokens\n"
                self.state.status = AgentStatus.STOPPED
            elif self.state.status == AgentStatus.RUNNING:
                self.state.status = AgentStatus.IDLE

        if self.relative_max_tokens_per_conv > 0:
            used_rate = self.state.token_usage.total_tokens / self.relative_max_tokens_per_conv
            if 0.9 <= used_rate <= 1:
                system_notification += f"Used {used_rate * 100:.2f}% max tokens\n"

        return self.state.status, formatted_answer, system_notification


    def _get_run_context(self, run_state: RunState):
        return "\n".join(
            f"[{m.role}]: {m.content}"
            for m in run_state.messages
            if m.role != MessageRole.USER
        )
            
    def _get_history(self, current_run_id: UUID=None, get_failed: bool=False):
        history = []

        for run in self.state.runs:
            if run.id == current_run_id:
                continue

            if run.status == RunStatus.FAILED:
                if get_failed:
                    history.append(
                        f"----At {run.started_at}; Status FAILED----\n"
                    )
                continue

            messages = "\n".join(
                f"[{m.role}]: {m.content}"
                for m in run.messages
            )

            history.append(
                f"----At {run.started_at}; Status {run.status}----\n{messages}"
            )

        return "\n\n".join(history)
            
            
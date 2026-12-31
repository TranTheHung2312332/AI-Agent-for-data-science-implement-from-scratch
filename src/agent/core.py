from src.tools.dispatcher import ToolDispatcher

from src.llm.base import LLMCaller

from src.schemas.llm import FinishReason, TokenUsage, LLMResponse
from src.schemas.messages import Message, MessageRole

from src.schemas.agent import AgentRole, AgentState, AgentStatus
from src.schemas.iteration import IterationState
from src.schemas.run import RunState, RunStatus

from src.schemas.tools import ToolCall

from src.agent.parser import parse_llm_text
from src.agent.formatter import format_tool_result

from uuid import uuid4

import asyncio

from uuid import UUID

from src.agent.repository import AgentRepository


from datetime import datetime, UTC

class Agent:
    def __init__(self, tool_dispatcher: ToolDispatcher, 
                 llm_caller: LLMCaller, 
                 repository: AgentRepository,
                 max_tool_calls_per_iter: int = 10, 
                 relative_max_tokens_per_conv: int = 500_000,
                 relative_max_tokens_per_run: int = 128_000,
                 max_iterations: int = 10,
                 *, role: AgentRole
        ):
        self.repository = repository
        self.max_tool_calls_per_iter = max_tool_calls_per_iter
        self.relative_max_tokens_per_conv = relative_max_tokens_per_conv
        self.max_iterations = max_iterations
        self.relative_max_tokens_per_run = relative_max_tokens_per_run

        self.tool_dispatcher = tool_dispatcher
        self.llm_caller = llm_caller
        
        self.state = AgentState(
            id=uuid4(),
            role=role,
            status=AgentStatus.IDLE,
            token_usage=TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)
        )



    def _chat(self, user_prompt: str, history: str = '', run_context: str = ''):
        prompt = self._create_prompt(
            user_prompt=user_prompt,
            tool_definations=(
                self.tool_dispatcher.tool_registry.list_tools()
            ),
            history=history,
            run_context=run_context
        )

        return self.llm_caller.call(prompt) 

        
    def _record_message(
        self, run_state: RunState, role: MessageRole, content: str,
        iteration: IterationState | None = None,
    ) -> None:
        message = Message(id=uuid4(), role=role, content=content, created_at=datetime.now(UTC))

        self.repository.add_message(
            run_state.id, message, iteration_id=iteration.id if iteration is not None else None
        )

        if iteration is None:
            run_state.messages.append(message)
        else:
            iteration.messages.append(message)

    def run(
        self, user_prompt: str, callback=None, *,
        parent_run_id: UUID | None = None, acceptance_criteria: list[str] | None = None,
    ) -> tuple[RunState, str]:

        # Temporary fix bug surrogate UTF-8
        user_prompt = user_prompt.encode("utf-8", errors="replace").decode("utf-8")
        
        run_state = self._start_run(
            parent_run_id=parent_run_id,
            user_prompt=user_prompt,
            acceptance_criteria=acceptance_criteria
        )
        
        prompt_input = user_prompt

        if run_state.acceptance_criteria:
            prompt_input += "\n\nAcceptance criteria:\n" + "\n".join(
                f"- {criterion}" for criterion in run_state.acceptance_criteria
            )

        try:
            self.state.status = AgentStatus.RUNNING
            self.repository.update_agent(self.state)

            # A delegated Run already stores its input in instruction.
            if parent_run_id is None:
                self._record_message(run_state, MessageRole.USER, user_prompt)

            formatted_answer = self._execute_run(
                run_state=run_state,
                prompt_input=prompt_input,
                callback=callback
            )

        except (KeyboardInterrupt, asyncio.CancelledError):
            run_state.status = RunStatus.CANCELED
            formatted_answer = "Run canceled."

        except Exception as e:
            import traceback
            run_state.status = RunStatus.FAILED
            traceback.print_exc()
            formatted_answer = f"Error: {e}"

        finally:
            self._finish_run(run_state)

        return run_state, formatted_answer


    def _start_run(self, parent_run_id: UUID, user_prompt: str, acceptance_criteria: list) -> RunState:
        if self.state.status != AgentStatus.IDLE:
            raise RuntimeError(f"Agent {self.state.id} cannot launch a new run because its current status is {self.state.status}")

        run_state = RunState(
            id=uuid4(),
            status=RunStatus.RUNNING,
            parent_run_id=parent_run_id,
            instruction=user_prompt if parent_run_id is not None else None,
            acceptance_criteria=acceptance_criteria or [],
            token_usage=TokenUsage(),
            started_at=datetime.now(UTC),
        )
        self.repository.add_run(self.state.id, run_state)
        self.state.runs.append(run_state)

        return run_state



    def _finish_run(self, run_state: RunState) -> None:
        if run_state.status == RunStatus.RUNNING:
                run_state.status = RunStatus.FAILED

        run_state.finished_at = datetime.now(UTC)

        if self.state.token_usage.total_tokens >= self.relative_max_tokens_per_conv:
            self.state.status = AgentStatus.STOPPED
        elif self.state.status == AgentStatus.RUNNING:
            self.state.status = AgentStatus.IDLE

        # Close an interrupted iteration before persisting the final Run.
        try:
            iterations = run_state.iterations
            current_iteration = iterations[-1] if iterations else None
            if current_iteration:
                current_iteration.finished_at = run_state.finished_at
                self.repository.update_iteration(current_iteration)
        finally:
            try:
                self.repository.update_run(run_state)
            finally:
                self.repository.update_agent(self.state)





    def _get_run_context(self, run_state: RunState):
        return "\n".join(
            f"[{m.role}]: {m.content}"
            for m in run_state.all_messages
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
                ([f"[task]: {run.instruction}"] if run.instruction is not None else [])
                + [f"[{m.role}]: {m.content}" for m in run.all_messages]
            )

            history.append(
                f"----At {run.started_at}; Status {run.status}----\n{messages}"
            )

        return "\n\n".join(history)
            


    def _create_prompt(self, user_prompt, tool_definations, history='', run_context=''):
        ...


    def _execute_run(self, run_state: RunState, prompt_input: str, callback) -> str:
        formatted_answer = ""
        while run_state.status == RunStatus.RUNNING:
            if self.state.token_usage.total_tokens >= self.relative_max_tokens_per_conv:
                run_state.status = RunStatus.LIMIT_REACHED
                break

            if run_state.token_usage.total_tokens >= self.relative_max_tokens_per_run:
                run_state.status = RunStatus.LIMIT_REACHED
                break

            current_iteration = self._start_iteration(run_state)

            response = self._call_llm(iteration=current_iteration, run_state=run_state, prompt_input=prompt_input)

            if response.finish_reason != FinishReason.STOP:
                formatted_answer = ""
                reason = response.finish_reason.value
                
                run_state.status = (
                    RunStatus.LIMIT_REACHED if response.finish_reason == FinishReason.LENGTH
                    else RunStatus.FAILED
                )
                self._record_message(
                    run_state, MessageRole.SYSTEM,
                    f"LLM generation ended: {reason}; response was not processed.",
                    current_iteration,
                )
                break

            formatted_answer, warning_text, tool_calls = parse_llm_text(response.content)

            if callback:
                callback(
                    formatted_answer=formatted_answer,
                    warning_text=warning_text,
                    tool_calls=tool_calls,
                    run_state=run_state,
                )

            self._record_message(
                run_state, MessageRole.ASSISTANT, response.content, current_iteration
            )

            tool_calls = tool_calls[:self.max_tool_calls_per_iter]
            self._execute_tools(tool_calls=tool_calls, iteration=current_iteration, run_state=run_state)

            if warning_text:
                self._record_message(run_state, MessageRole.SYSTEM, warning_text, current_iteration)

            if tool_calls or warning_text:
                if current_iteration.number >= self.max_iterations:
                    run_state.status = RunStatus.LIMIT_REACHED
            else:
                run_state.status = RunStatus.COMPLETED

            self._finish_iteration(current_iteration)

        return formatted_answer


    def _start_iteration(self, run_state: RunState) -> IterationState:
        iteration = IterationState(
                id=uuid4(),
                number=len(run_state.iterations) + 1,
                started_at=datetime.now(UTC),
            )
        
        self.repository.add_iteration(run_state.id, iteration)
        run_state.iterations.append(iteration)

        return iteration

    def _finish_iteration(self, iteration: IterationState) -> None:
        iteration.finished_at = datetime.now(UTC)
        self.repository.update_iteration(iteration)

    def _call_llm(self, iteration: IterationState, run_state: RunState, prompt_input: str) -> LLMResponse:
        history = self._get_history(current_run_id=run_state.id)
        run_context = self._get_run_context(run_state)

        response = self._chat(
            user_prompt=prompt_input,
            history=history,
            run_context=run_context,
        )

        iteration.finish_reason = response.finish_reason
        iteration.provider_finish_reason = response.provider_finish_reason
        iteration.token_usage = response.token_usage.model_copy()

        run_state.token_usage += response.token_usage
        self.state.token_usage += response.token_usage

        self.repository.update_iteration(iteration)
        self.repository.update_run(run_state)
        self.repository.update_agent(self.state)

        return response

    def _execute_tools(self, tool_calls: list[ToolCall], iteration: IterationState, run_state: RunState) -> None:
        for tool_call in tool_calls:
            self.repository.add_tool_call(iteration.id, tool_call)
            iteration.tool_calls.append(tool_call)

        tasks = asyncio.run(self.tool_dispatcher.execute_many(tool_calls))
        for tool_call, tool_result in tasks:
            self.repository.update_tool_call(tool_call)
            self.repository.add_tool_result(tool_result)

            iteration.tool_results.append(tool_result)
            
            self._record_message(
                run_state, MessageRole.TOOL,
                format_tool_result(tool_call, tool_result), iteration,
            )
            
            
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
                 *, agent_id: UUID, role: AgentRole
        ):
        self.repository = repository
        self.max_tool_calls_per_iter = max_tool_calls_per_iter
        self.relative_max_tokens_per_conv = relative_max_tokens_per_conv
        self.max_iterations = max_iterations
        self.relative_max_tokens_per_run = relative_max_tokens_per_run

        self.tool_dispatcher = tool_dispatcher
        self.llm_caller = llm_caller
        
        # The Manager (or standalone caller) registers the Agent before creating it.
        self.agent_id = agent_id
        state = self._get_self_state()
        if state.role != role:
            raise ValueError(f"Agent {agent_id} has role {state.role}, expected {role}")


    def _get_self_state(self) -> AgentState:
        state = self.repository.get_agent(self.agent_id)
        if state is None:
            raise KeyError(self.agent_id)
        return state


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


    def run(
        self, user_prompt: str, callback=None, *,
        parent_run_id: UUID | None = None, acceptance_criteria: list[str] | None = None,
    ) -> tuple[RunState, str]:

        # If startup fails, no run exists: do not enter its cleanup lifecycle.
        user_prompt = user_prompt.encode("utf-8", errors="replace").decode("utf-8")
        agent_state, run_state = self._start_run(
            parent_run_id=parent_run_id,
            user_prompt=user_prompt,
            acceptance_criteria=acceptance_criteria,
        )

        try:
            prompt_input = user_prompt
            if run_state.acceptance_criteria:
                prompt_input += "\n\nAcceptance criteria:\n" + "\n".join(
                    f"- {criterion}" for criterion in run_state.acceptance_criteria
                )

            formatted_answer = self._execute_run(
                agent_state=agent_state,
                run_state=run_state,
                prompt_input=prompt_input,
                callback=callback,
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

        return self._get_run_snapshot(run_state.id), formatted_answer


    def _start_run(
        self, parent_run_id: UUID | None, user_prompt: str,
        acceptance_criteria: list[str] | None,
    ) -> tuple[AgentState, RunState]:
        # Read fresh metadata; don't load previous runs into the Agent.
        with self.repository.transaction():
            agent_state = self._get_self_state()
            if agent_state.status != AgentStatus.IDLE:
                raise RuntimeError(
                    f"Agent {agent_state.id} cannot launch a new run "
                    f"because its current status is {agent_state.status}"
                )

            run_state = RunState(
                id=uuid4(),
                status=RunStatus.RUNNING,
                parent_run_id=parent_run_id,
                instruction=user_prompt if parent_run_id is not None else None,
                acceptance_criteria=acceptance_criteria or [],
                token_usage=TokenUsage(),
                started_at=datetime.now(UTC),
            )

            self.repository.add_run(self.agent_id, run_state)
            agent_state.status = AgentStatus.RUNNING
            self.repository.update_agent(agent_state)

            # A delegated Run already stores its input in instruction.
            if parent_run_id is None:
                self._record_message(run_state, MessageRole.USER, user_prompt)

        return agent_state, run_state

    def _finish_run(self, run_state: RunState) -> None:
        # Mark unfinished runs as failed to ensure every run ends in a terminal state.
        if run_state.status == RunStatus.RUNNING:
            run_state.status = RunStatus.FAILED

        with self.repository.transaction():
            # Use the last committed metadata so cleanup never overwrites saved usage.
            agent_state = self._get_self_state()
            persisted_run = self.repository.get_run(run_state.id)
            if persisted_run is None:
                raise KeyError(run_state.id)

            if agent_state.token_usage.total_tokens >= self.relative_max_tokens_per_conv:
                agent_state.status = AgentStatus.STOPPED
            elif agent_state.status == AgentStatus.RUNNING:
                agent_state.status = AgentStatus.IDLE

            # Close an interrupted iteration without overwriting an existing end time.
            iterations = self.repository.list_iterations(run_state.id)
            current_iteration = iterations[-1] if iterations else None
            if current_iteration is not None and current_iteration.finished_at is None:
                self._finish_iteration(current_iteration)

            persisted_run.status = run_state.status
            persisted_run.finished_at = datetime.now(UTC)
            self.repository.update_run(persisted_run)
            self.repository.update_agent(agent_state)

    def _get_run_snapshot(self, run_id: UUID) -> RunState:
        run_state = self.repository.get_run(run_id, include_details=True)
        if run_state is None:
            raise KeyError(run_id)
        return run_state

    def _get_run_context(self, run_id: UUID):
        all_messages = self.repository.list_messages(run_id)

        return "\n".join(
            f"[{m.role}]: {m.content}"
            for m in all_messages
            if m.role != MessageRole.USER
        )

    def _get_history(self, current_run_id: UUID | None = None, get_failed: bool = False):
        history = []

        for run in self.repository.list_runs(self.agent_id):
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
                + [f"[{m.role}]: {m.content}" for m in self.repository.list_messages(run.id)]
            )

            history.append(
                f"----At {run.started_at}; Status {run.status}----\n{messages}"
            )

        return "\n\n".join(history)
            


    def _create_prompt(self, user_prompt, tool_definations, history='', run_context=''):
        ...


    def _execute_run(
        self, agent_state: AgentState, run_state: RunState, prompt_input: str, callback,
    ) -> str:
        formatted_answer = ""
        while run_state.status == RunStatus.RUNNING:
            if agent_state.token_usage.total_tokens >= self.relative_max_tokens_per_conv:
                run_state.status = RunStatus.LIMIT_REACHED
                break

            if run_state.token_usage.total_tokens >= self.relative_max_tokens_per_run:
                run_state.status = RunStatus.LIMIT_REACHED
                break

            current_iteration = self._start_iteration(run_state)

            response = self._call_llm(
                iteration=current_iteration, agent_state=agent_state,
                run_state=run_state, prompt_input=prompt_input,
            )

            if response.finish_reason != FinishReason.STOP:
                formatted_answer = ""
                run_state.status = (
                    RunStatus.LIMIT_REACHED if response.finish_reason == FinishReason.LENGTH
                    else RunStatus.FAILED
                )
                break

            formatted_answer, warning_text, tool_calls = parse_llm_text(response.content)

            if callback:
                callback(
                    formatted_answer=formatted_answer,
                    warning_text=warning_text,
                    tool_calls=tool_calls,
                    run_state=self._get_run_snapshot(run_state.id),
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
        iterations = self.repository.list_iterations(run_state.id)
        number = iterations[-1].number + 1 if iterations else 1
        iteration = IterationState(
            id=uuid4(),
            number=number,
            started_at=datetime.now(UTC),
        )

        self.repository.add_iteration(run_state.id, iteration)
        
        return iteration

    def _finish_iteration(self, iteration: IterationState) -> None:
        if iteration.finished_at is None:
            iteration.finished_at = datetime.now(UTC)
            self.repository.update_iteration(iteration)

    def _call_llm(
        self, iteration: IterationState, agent_state: AgentState,
        run_state: RunState, prompt_input: str,
    ) -> LLMResponse:
        history = self._get_history(current_run_id=run_state.id)
        run_context = self._get_run_context(run_state.id)

        response = self._chat(
            user_prompt=prompt_input,
            history=history,
            run_context=run_context,
        )

        iteration.finish_reason = response.finish_reason
        iteration.provider_finish_reason = response.provider_finish_reason
        iteration.token_usage = response.token_usage.model_copy()

        # Mutate copies first: a DB rollback cannot undo in-memory token accounting.
        next_run = run_state.model_copy(deep=True)
        next_agent = agent_state.model_copy(deep=True)
        next_run.token_usage += response.token_usage
        next_agent.token_usage += response.token_usage

        with self.repository.transaction():
            self.repository.update_iteration(iteration)
            self.repository.update_run(next_run)
            self.repository.update_agent(next_agent)
            if response.finish_reason == FinishReason.STOP:
                self._record_message(
                    run_state, MessageRole.ASSISTANT, response.content, iteration,
                )
            else:
                self._record_message(
                    run_state, MessageRole.SYSTEM,
                    f"LLM generation ended: {response.finish_reason.value}; response was not processed.",
                    iteration,
                )

        run_state.token_usage = next_run.token_usage
        agent_state.token_usage = next_agent.token_usage
        return response

    def _execute_tools(self, tool_calls: list[ToolCall], iteration: IterationState, run_state: RunState) -> None:
        with self.repository.transaction():
            for tool_call in tool_calls:
                self.repository.add_tool_call(iteration.id, tool_call)

        tasks = asyncio.run(self.tool_dispatcher.execute_many(tool_calls))
        for tool_call, tool_result in tasks:
            with self.repository.transaction():
                self.repository.update_tool_call(tool_call)
                self.repository.add_tool_result(tool_result)
                self._record_message(
                    run_state, MessageRole.TOOL,
                    format_tool_result(tool_call, tool_result), iteration,
                )

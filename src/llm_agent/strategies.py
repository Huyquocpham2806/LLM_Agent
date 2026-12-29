"""Planning strategies for the LLM Agent framework."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping

from llm_agent.exceptions import AgentError, ToolError
from llm_agent.llm import LLMClient
from llm_agent.models import LLMResponse, Message
from llm_agent.tools import BaseTool

StepCallback = Callable[[int, LLMResponse], None]


class PlanningStrategy(ABC):
    """Abstract base class for agent planning strategies."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the identifier name of this strategy."""

    @abstractmethod
    def execute(
        self,
        task: str,
        llm: LLMClient,
        tools: Mapping[str, BaseTool],
        max_steps: int = 10,
        on_step: StepCallback | None = None,
    ) -> str:
        """Execute a task using the given LLM client and tools."""

    def _validate_inputs(self, task: str, max_steps: int) -> str:
        """Validate task and step limit, returning normalized task."""
        task = task.strip()

        if len(task) == 0:
            raise AgentError("Lỗi yêu cầu bị trống")
        if max_steps <= 0:
            raise AgentError("Max steps phải lớn hơn không")

        return task

    def _build_tool_schemas(
        self,
        tools: Mapping[str, BaseTool],
    ) -> list[dict[str, object]]:
        """Build tool metadata list matching LLMClient.generate."""
        schemas: list[dict[str, object]] = []
        for tool in tools.values():
            schema: dict[str, object] = {
                "name": tool.name,
                "description": tool.description,
            }
            schemas.append(schema)
        return schemas

    def _invoke_tool(
        self,
        tools: Mapping[str, BaseTool],
        action: str,
        action_input: dict[str, object],
    ) -> str:
        """Execute a tool polymorphically and return observation text."""
        tool = tools.get(action)
        if tool is None:
            return f"không tìm thấy công cụ hàm xử lý {action}"
        try:
            result = tool.execute(action_input)
            return result
        except ToolError as exc:
            return f"Tool error: {exc}"

    def __repr__(self) -> str:
        """Return a developer-friendly representation of the strategy."""
        class_name = type(self).__name__
        strategy_name = self.name
        return f"{class_name}(name={strategy_name!r})"


class ReActStrategy(PlanningStrategy):
    """Iterative Thought -> Action -> Observation planning strategy."""

    @property
    def name(self) -> str:
        """Return strategy name."""
        return "react"

    def _build_initial_messages(
        self,
        task: str,
        tools: Mapping[str, BaseTool],
    ) -> list[Message]:
        """Create initial system and user messages for the ReAct loop."""
        if tools:
            tool_names = ", ".join(tools.keys())
        else:
            tool_names = "none"
        system_prompt = (
            f"Bạn là react_agent, các tool có sẵn là: {tool_names}"
        )
        messages = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=task)
        ]

        return messages

    def _format_assistant_message(self, response: LLMResponse) -> Message:
        """Convert an action LLMResponse into an assistant Message."""
        thought = response.thought
        action = response.action
        action_input = response.action_input
        content = f"Thought: {thought}\nAction: {action}({action_input})"
        return Message(role="assistant", content=content)

    def _format_tool_message(self, observation: str) -> Message:
        """Convert tool output into a non-empty tool Message."""
        content = observation.strip()
        if content == "":
            content = "(empty output)"

        return Message(role="tool", content=content)

    def execute(
        self,
        task: str,
        llm: LLMClient,
        tools: Mapping[str, BaseTool],
        max_steps: int = 10,
        on_step: StepCallback | None = None,
    ) -> str:
        """Run the ReAct loop until a final answer or max_steps limit."""
        cleaned_task = self._validate_inputs(task, max_steps)
        tool_schemas = self._build_tool_schemas(tools)
        messages = self._build_initial_messages(cleaned_task, tools)
        for step in range(1, max_steps + 1):
            response = llm.generate(messages, tools=tool_schemas)
            if on_step is not None:
                on_step(step, response)
            if response.is_final and response.final_answer is not None:
                return response.final_answer
            if response.action is not None:
                observation = self._invoke_tool(
                    tools,
                    response.action,
                    response.action_input,
                )
                messages.append(self._format_assistant_message(response))
                messages.append(self._format_tool_message(observation))
            else:
                raise AgentError("Invalid LLM response.")
        raise AgentError(f"Exceeded max steps ({max_steps}).")


class PlanAndExecuteStrategy(PlanningStrategy):
    """Two-phase strategy: plan all steps first, execute, then synthesize."""

    @property
    def name(self) -> str:
        """Return strategy name."""
        return "plan_and_execute"

    def _build_plan_messages(
        self,
        task: str,
        tools: Mapping[str, BaseTool],
    ) -> list[Message]:
        """Build prompt messages asking the LLM for a step-by-step plan."""
        if tools:
            tool_names = ", ".join(tools.keys())
        else:
            tool_names = "none"
        system_prompt = (
            f"You are a planning agent. Available tools: {tool_names}. "
            "Create a step-by-step plan to solve the task. "
            "Return the plan in final_answer, with one step per line."
        )
        return [
            Message(role="system", content=system_prompt),
            Message(role="user", content=task)
        ]

    def _parse_plan_steps(self, plan_text: str) -> list[str]:
        """Parse multi-line plan text into a non-empty list of step goals."""
        steps: list[str] = []

        for line in plan_text.splitlines():
            line = line.strip()

            if line:
                steps.append(line)

        if not steps:
            raise AgentError("Plan is empty.")

        return steps

    def _execute_step(
        self,
        step_goal: str,
        history: list[Message],
        llm: LLMClient,
        tools: Mapping[str, BaseTool],
        tool_schemas: list[dict[str, object]],
        step_index: int,
        on_step: StepCallback | None,
    ) -> str:

        history.append(
            Message(role="user", content=f"Execute step: {step_goal}")
        )

        response = llm.generate(history, tools=tool_schemas)

        if on_step is not None:
            on_step(step_index, response)

        if response.action is not None:
            observation = self._invoke_tool(
                tools, response.action, response.action_input
            )

            history.append(Message(
                role="assistant",
                content=f"Thought: {response.thought}\n"
                        f"Action: {response.action}({response.action_input})"
            ))

            history.append(Message(
                role="tool",
                content=observation.strip() or "(empty output)"
            ))

            return observation

        elif response.is_final and response.final_answer is not None:
            if response.final_answer.strip():
                history.append(Message(
                    role="assistant",
                    content=response.final_answer
                ))

            return response.final_answer

        else:
            raise AgentError("Invalid LLM response.")

    def _synthesize_answer(
        self,
        task: str,
        step_results: list[tuple[str, str]],
        llm: LLMClient,
        tool_schemas: list[dict[str, object]],
        step_index: int,
        on_step: StepCallback | None,
    ) -> str:
        """Combine executed step results into a final answer."""
        summary = f"Task: {task}\n"

        for step_goal, result in step_results:
            summary += f"Step: {step_goal}\nResult: {result}\n"

        messages = [
            Message(
                role="system",
                content="Combine the step results into a final answer."
            ),
            Message(role="user", content=summary)
        ]

        response = llm.generate(messages, tools=tool_schemas)

        if on_step is not None:
            on_step(step_index, response)

        if response.is_final and response.final_answer is not None:
            return response.final_answer

        raise AgentError("Synthesis requires final_answer.")

    def execute(
        self,
        task: str,
        llm: LLMClient,
        tools: Mapping[str, BaseTool],
        max_steps: int = 10,
        on_step: StepCallback | None = None,
    ) -> str:
        """Plan steps first, execute each step, then synthesize answer."""
        cleaned_task = self._validate_inputs(task, max_steps)
        tool_schemas = self._build_tool_schemas(tools)

        plan_messages = self._build_plan_messages(cleaned_task, tools)
        plan_resp = llm.generate(plan_messages, tools=tool_schemas)

        if on_step is not None:
            on_step(1, plan_resp)

        plan_text = plan_resp.final_answer

        if plan_text is None:
            plan_text = plan_resp.thought

        plan_steps = self._parse_plan_steps(plan_text)

        if len(plan_steps) + 2 > max_steps:
            raise AgentError(f"Plan exceeds max steps ({max_steps}).")

        history = [
            Message(role="system", content="Execute each planned step."),
            Message(role="user", content=cleaned_task)
        ]

        step_results: list[tuple[str, str]] = []

        for step_idx, goal in enumerate(plan_steps, start=2):
            result = self._execute_step(
                goal, history, llm, tools,
                tool_schemas, step_idx, on_step
            )

            step_results.append((goal, result))

        return self._synthesize_answer(
            cleaned_task,
            step_results,
            llm,
            tool_schemas,
            len(plan_steps) + 2,
            on_step
        )

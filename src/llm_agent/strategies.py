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

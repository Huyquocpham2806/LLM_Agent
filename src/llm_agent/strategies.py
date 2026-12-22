"""Planning strategies for the LLM Agent framework."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping

from llm_agent.exceptions import AgentError, ToolError
from llm_agent.llm import LLMClient
from llm_agent.models import LLMResponse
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


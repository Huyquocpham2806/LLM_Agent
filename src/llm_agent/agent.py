"""Core Agent class orchestrating LLM, tools, memory, and strategy."""

from collections.abc import Sequence

from llm_agent.exceptions import AgentError
from llm_agent.llm import LLMClient
from llm_agent.memory import ConversationMemory
from llm_agent.models import Message
from llm_agent.strategies import PlanningStrategy, ReActStrategy, StepCallback
from llm_agent.tools import BaseTool, ToolRegistry


class Agent:
    """Autonomous agent combining an LLM, tools, memory, and strategy."""

    def __init__(
        self,
        name: str,
        llm: LLMClient,
        tools: ToolRegistry | Sequence[BaseTool] | None = None,
        strategy: PlanningStrategy | None = None,
        memory: ConversationMemory | None = None,
        max_steps: int = 10,
    ) -> None:
        """Initialize the agent with validated configuration."""
        if not name.strip():
            raise AgentError("Agent name must not be empty.")

        self._name = name.strip()
        self._llm = llm

        self._tools = self._normalize_tools(tools)

        self._strategy: PlanningStrategy
        if strategy is None:
            self._strategy = ReActStrategy()
        else:
            self._strategy = strategy

        if memory is None:
            self._memory = ConversationMemory()
        else:
            self._memory = memory

        self._max_steps = 1
        self.max_steps = max_steps

    def _normalize_tools(
        self,
        tools: ToolRegistry | Sequence[BaseTool] | None,
    ) -> dict[str, BaseTool]:
        """Convert tools input into a defensive dict keyed by tool name."""
        if tools is None:
            return {}

        if isinstance(tools, ToolRegistry):
            return tools.as_dict()

        normalized: dict[str, BaseTool] = {}

        for tool in tools:
            if tool.name in normalized:
                raise AgentError(f"Duplicate tool name: {tool.name}")

            normalized[tool.name] = tool

        return normalized

    @property
    def name(self) -> str:
        """Return the agent's identifier name."""
        return self._name


    @property
    def max_steps(self) -> int:
        """Return the maximum number of reasoning steps allowed."""
        return self._max_steps


    @max_steps.setter
    def max_steps(self, value: int) -> None:
        if value <= 0:
            raise AgentError("Max steps can lon hon 0.")

        self._max_steps = value


    @property
    def strategy(self) -> PlanningStrategy:
        """Return the active planning strategy."""
        return self._strategy


    @strategy.setter
    def strategy(self, value: PlanningStrategy) -> None:
        self._strategy = value


    @property
    def memory(self) -> ConversationMemory:
        """Return the agent's conversation memory."""
        return self._memory


    @property
    def tools(self) -> dict[str, BaseTool]:
        """Return a defensive shallow copy of registered tools."""
        return dict(self._tools)

    def run(
        self,
        task: str,
        on_step: StepCallback | None = None,
    ) -> str:
        """Run the agent on a natural-language task and record memory."""
        cleaned_task = task.strip()
        if not cleaned_task:
            raise AgentError("Task khong duoc trong.")
        answer = self._strategy.execute(
            task=cleaned_task,
            llm=self._llm,
            tools=self._tools,
            max_steps=self._max_steps,
            on_step=on_step,
        )
        self._memory.add(
            Message(role="user", content=cleaned_task)
        )

        if answer.strip():
            self._memory.add(
                Message(role="assistant", content=answer)
            )

        return answer


    def __repr__(self) -> str:
        """Return a developer-friendly summary of the agent."""
        return (
            f"Agent(name={self._name!r}, "
            f"strategy={self._strategy.name!r}, "
            f"tools={len(self._tools)}, "
            f"max_steps={self._max_steps})"
        )

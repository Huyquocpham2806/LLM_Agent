"""Multi-agent coordination with a CoordinatorAgent and specialists."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from llm_agent.agent import Agent
from llm_agent.exceptions import AgentError
from llm_agent.llm import LLMClient
from llm_agent.models import Message
from llm_agent.strategies import StepCallback


@dataclass(frozen=True)
class Specialist:
    """Describe a specialist agent managed by a CoordinatorAgent."""

    agent: Agent
    description: str

    def __post_init__(self) -> None:
        """Validate that the specialist description is non-empty."""
        if not self.description.strip():
            raise AgentError("Specialist description cannot be empty.")

    @property
    def name(self) -> str:
        """Return the underlying specialist agent's name."""
        return self.agent.name


class CoordinatorAgent:
    """Coordinate specialized agents to solve multi-step tasks."""

    def __init__(
        self,
        name: str,
        llm: LLMClient,
        specialists: Sequence[Specialist] | None = None,
        max_steps: int = 10,
    ) -> None:
        """Initialize the coordinator with optional specialist agents."""
        if not name.strip():
            raise AgentError("Coordinator name must not be empty.")

        if max_steps <= 0:
            raise AgentError("Max steps must be greater than 0.")

        self._name = name.strip()
        self._llm = llm
        self._max_steps = max_steps

        self._specialists: dict[str, Specialist] = {}
        self._delegation_log: list[tuple[str, str, str]] = []

        if specialists is not None:
            for spec in specialists:
                self.register(spec)

    @property
    def name(self) -> str:
        """Return the coordinator's identifier name."""
        return self._name

    @property
    def max_steps(self) -> int:
        """Return the maximum delegation steps allowed."""
        return self._max_steps

    @property
    def specialists(self) -> dict[str, Specialist]:
        """Return a defensive copy of registered specialists."""
        return dict(self._specialists)

    @property
    def delegation_log(self) -> list[tuple[str, str, str]]:
        """Return a defensive copy of (specialist, subtask, result) logs."""
        return list(self._delegation_log)

    def register(self, specialist: Specialist) -> None:
        """Register a specialist agent, rejecting duplicate names."""
        if specialist.name in self._specialists:
            raise AgentError(f"Duplicate specialist: {specialist.name!r}")

        self._specialists[specialist.name] = specialist

    def _build_specialist_schemas(self) -> list[dict[str, object]]:
        """Build metadata dicts describing available specialists."""
        schemas: list[dict[str, object]] = []

        for specialist in self._specialists.values():
            schema: dict[str, object] = {
                "name": specialist.name,
                "description": specialist.description,
            }

            schemas.append(schema)

        return schemas

    def _build_initial_messages(self, task: str) -> list[Message]:
        """Build system and user messages guiding specialist delegation."""
        descriptions = []

        for specialist in self._specialists.values():
            descriptions.append(
                f"{specialist.name}: {specialist.description}"
            )

        specialist_info = ", ".join(descriptions) or "none"

        system_prompt = (
            f"You are a coordinator agent. "
            f"Available specialists: {specialist_info}. "
            "Delegate tasks using action=<specialist_name> "
            'and action_input={"task": "..."}. '
            "Return final_answer when the task is completed."
        )

        return [
            Message(role="system", content=system_prompt),
            Message(role="user", content=task)
        ]

    def _delegate(
        self,
        target_name: str,
        action_input: dict[str, object],
        on_step: StepCallback | None = None,
    ) -> str:
        """Delegate a subtask to a named specialist and log the result."""
        target = self._specialists.get(target_name)

        if target is None:
            return f"Coordinator error: unknown specialist {target_name!r}."

        raw_task = action_input.get("task")

        if not isinstance(raw_task, str) or not raw_task.strip():
            return "Coordinator error: missing 'task' argument."

        subtask = raw_task.strip()

        try:
            result = target.agent.run(subtask, on_step=on_step)

        except AgentError as exc:
            return f"Specialist error ({target_name}): {exc}"

        self._delegation_log.append((target_name, subtask, result))

        return result

    def run(
        self,
        task: str,
        on_step: StepCallback | None = None,
    ) -> str:
        """Coordinate specialists to solve the given task."""
        cleaned_task = task.strip()

        if not cleaned_task:
            raise AgentError("Task must not be empty.")

        self._delegation_log.clear()

        schemas = self._build_specialist_schemas()
        messages = self._build_initial_messages(cleaned_task)

        for step in range(1, self._max_steps + 1):

            response = self._llm.generate(messages, tools=schemas)

            if on_step is not None:
                on_step(step, response)

            if response.is_final and response.final_answer is not None:
                return response.final_answer

            if response.action is not None:
                obs = self._delegate(
                    response.action,
                    response.action_input,
                    on_step=on_step
                )

                content = (
                    f"Thought: {response.thought}\n"
                    f"Action: {response.action}({response.action_input})"
                )

                messages.append(Message(role="assistant", content=content))

                messages.append(Message(
                    role="tool",
                    content=obs.strip() or "(empty output)"
                ))

            else:
                raise AgentError("Invalid LLM response.")

        raise AgentError(f"Exceeded max steps ({self._max_steps}).")

    def __len__(self) -> int:
        """Return the number of registered specialists."""
        return len(self._specialists)

    def __contains__(self, name: object) -> bool:
        """Return True if a specialist with this name is registered."""
        return name in self._specialists

    def __iter__(self) -> Iterator[Specialist]:
        """Iterate over a snapshot of registered specialists."""
        return iter(list(self._specialists.values()))

    def __repr__(self) -> str:
        """Return a developer-friendly summary of the coordinator."""
        return (
            f"CoordinatorAgent(name={self._name!r}, "
            f"specialists={len(self._specialists)}, "
            f"max_steps={self._max_steps})"
        )

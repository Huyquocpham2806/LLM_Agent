"""Data models for messages and LLM responses."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import ClassVar, Self


def _utc_now() -> str:
    """Return current UTC timestamp in ISO 8601 format."""
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True)
class Message:
    """Represent a single immutable conversation message."""

    VALID_ROLES: ClassVar[tuple[str, ...]] = (
        "system", "user", "assistant", "tool"
    )

    role: str
    content: str
    timestamp: str = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        """Validate role and content after initialization."""
        if self.role not in self.VALID_ROLES:
            raise ValueError("Invalid role")
        elif not self.content.strip():
            raise ValueError("No content")

    def __str__(self) -> str:
        """Return a readable string representation of the message."""
        return f"[{self.role}] {self.content}"


@dataclass(frozen=True)
class LLMResponse:
    """Represent a structured 4-key response from an LLM."""

    thought: str
    action: str | None = None
    action_input: dict[str, object] = field(default_factory=dict)
    final_answer: str | None = None

    def __post_init__(self) -> None:
        """Validate response fields and action/final_answer exclusivity."""
        if not self.thought.strip():
            raise ValueError("Thought must not be empty")
        has_action = self.action is not None
        has_ans = self.final_answer is not None

        if has_action == has_ans:
            raise ValueError("Specify either action or final_answer")
        elif self.action is not None and not self.action.strip():
            raise ValueError("Action must not be empty")
        elif self.final_answer is not None and not self.final_answer.strip():
            raise ValueError("Final answer must not be empty")

    @property
    def is_final(self) -> bool:
        """Return True if this response contains a final answer."""
        return self.final_answer is not None

    def __str__(self) -> str:
        """Return a readable summary of the LLM response."""
        if self.is_final:
            return f"Final: {self.final_answer}"
        else:
            return f"Action: {self.action}({self.action_input})"

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        """Create an LLMResponse from a 4-key dictionary."""
        thought = data.get("thought")
        if not isinstance(thought, str):
            raise ValueError("Field 'thought' must be a string.")

        action = data.get("action")
        if action is not None and not isinstance(action, str):
            raise ValueError("Field 'action' must be a string or None.")

        raw_input = data.get("action_input")
        if raw_input is None:
            action_input: dict[str, object] = {}
        elif isinstance(raw_input, dict):
            action_input = {str(k): v for k, v in raw_input.items()}
        else:
            raise ValueError("Field 'action_input' must be a dict.")

        final_answer = data.get("final_answer")
        if final_answer is not None and not isinstance(final_answer, str):
            raise ValueError("Field 'final_answer' must be a string or None.")

        return cls(
            thought=thought,
            action=action,
            action_input=action_input,
            final_answer=final_answer,
        )

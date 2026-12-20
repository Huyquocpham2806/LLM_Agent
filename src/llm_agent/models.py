"""Data models for messages and LLM responses."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import ClassVar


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

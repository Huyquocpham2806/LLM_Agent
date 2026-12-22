"""Conversation memory for storing agent message history."""

from collections.abc import Iterator

from llm_agent.models import Message


class ConversationMemory:
    """Store ordered conversation messages with an optional size limit."""

    def __init__(self, max_messages: int | None = None) -> None:
        """Initialize conversation memory with an optional limit."""
        self._messages: list[Message] = []
        self._max_messages: int | None = None
        self.max_messages = max_messages

    @property
    def max_messages(self) -> int | None:
        """Return the maximum number of messages kept, or None if unlimited."""
        return self._max_messages

    @max_messages.setter
    def max_messages(self, value: int | None) -> None:
        """Set the maximum number of messages kept."""
        if value is not None and value <= 0:
            raise ValueError("max_messages must be a positive integer.")
        self._max_messages = value
        if value is not None and len(self._messages) > value:
            self._messages = self._messages[-value:]

    def add(self, message: Message) -> None:
        """Append a message and trim oldest entries if limit is exceeded."""
        self._messages.append(message)
        if (self._max_messages is not None
            and len(self._messages) > self._max_messages
        ):
            self._messages = self._messages[-self._max_messages:]

    def get_messages(self) -> list[Message]:
        """Return a defensive copy of stored messages."""
        return self._messages.copy()

    def clear(self) -> None:
        """Remove all messages from memory."""
        self._messages.clear()

    def __len__(self) -> int:
        """Return the number of stored messages."""
        # TODO 1: return len(self._messages)
        return len(self._messages)

    def __iter__(self) -> Iterator[Message]:
        """Iterate over a snapshot of stored messages."""
        return iter(self._messages.copy())

    def __contains__(self, item: object) -> bool:
        """Return True if item is stored in memory."""
        return item in self._messages

    def __repr__(self) -> str:
        """Return a developer-friendly representation of memory."""
        return (f"ConversationMemory(count={len(self._messages)}, "
                f"max_messages={self._max_messages!r})")

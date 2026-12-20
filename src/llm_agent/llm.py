"""LLM client protocol and implementations."""

from collections.abc import Sequence
from typing import Protocol

from llm_agent.models import LLMResponse, Message


class LLMClient(Protocol):
    """Protocol defining the unified interface for all LLM backends."""

    @property
    def model_name(self) -> str:
        """Return the identifier name of this LLM model."""
        ...

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, object]] | None = None,
    ) -> LLMResponse:
        """Generate a structured response from conversation messages."""
        ...

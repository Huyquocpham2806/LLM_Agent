"""LLM client protocol and implementations."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, Protocol, Self

from llm_agent.exceptions import LLMError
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


class FakeLLM:
    """Offline scripted LLM backend for deterministic testing."""

    total_calls: ClassVar[int] = 0

    def __init__(
        self,
        responses: Sequence[LLMResponse],
        model_name: str = "fake-llm",
    ) -> None:
        """Initialize FakeLLM with a non-empty sequence of responses."""
        if not model_name.strip():
            raise ValueError("No model name")
        elif not responses:
            raise ValueError("No responses")

        self._model_name = model_name.strip()
        self._responses: list[LLMResponse] = list(responses)
        self._call_count = 0

    @property
    def model_name(self) -> str:
        """Return the identifier name of this fake LLM."""
        return self._model_name

    @property
    def call_count(self) -> int:
        """Return the number of generate calls made on this instance."""
        return self._call_count

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, object]] | None = None,
    ) -> LLMResponse:
        """Return the next scripted response in sequence."""
        if not messages:
            raise LLMError("Messages must not be empty.")
        elif self._call_count >= len(self._responses):
            raise LLMError("No more scripted responses available.")
        response = self._responses[self._call_count]
        self._call_count += 1
        type(self).total_calls += 1
        return response

    def __repr__(self) -> str:
        """Return a developer-friendly representation of FakeLLM."""
        return (
            f"FakeLLM(model_name={self._model_name!r}, "
            f"calls={self._call_count})"
        )

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        model_name: str = "fake-llm",
    ) -> Self:
        """Load scripted responses from a JSON file."""
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LLMError(f"Failed to load script: {exc}") from exc

        if not isinstance(raw, list) or not raw:
            raise LLMError("Script JSON must be a non-empty list.")

        responses: list[LLMResponse] = []
        for item in raw:
            if not isinstance(item, dict):
                raise LLMError("Each scripted response must be a JSON object.")
            try:
                res = LLMResponse.from_dict(item)
            except ValueError as exc:
                raise LLMError(f"Invalid item: {exc}") from exc
            responses.append(res)


        return cls(responses=responses, model_name=model_name)

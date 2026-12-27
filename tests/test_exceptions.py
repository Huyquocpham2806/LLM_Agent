"""Unit tests for the custom exception hierarchy."""

import pytest

from llm_agent.exceptions import (
    AgentError,
    LLMAgentError,
    LLMError,
    ToolError,
)


def test_exception_inheritance() -> None:
    """Verify every custom error inherits from LLMAgentError and Exception."""
    assert issubclass(LLMAgentError,Exception)
    assert issubclass(LLMError,LLMAgentError)
    assert issubclass(AgentError,LLMAgentError)
    assert issubclass(ToolError,LLMAgentError)


@pytest.mark.parametrize(
    "exc_cls",
    [LLMError, AgentError, ToolError],
)
def test_catch_child_via_base_exception(
    exc_cls: type[LLMAgentError],
) -> None:
    """Catch any child exception through LLMAgentError and keep message."""
    with pytest.raises(LLMAgentError, match = "boom"):
        raise exc_cls("boom")

def test_exception_chaining_preserves_cause() -> None:
    """Preserve original exception in __cause__ when chained."""
    with pytest.raises(ToolError) as exc_info:
        try:
            _ = 1 / 0
        except ZeroDivisionError as exc:
            raise ToolError("Division failed") from exc
    assert isinstance(exc_info.value.__cause__, ZeroDivisionError)

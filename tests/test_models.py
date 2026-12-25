"""Unit tests for Message and LLMResponse data models."""

from dataclasses import FrozenInstanceError

import pytest

from llm_agent.models import LLMResponse, Message


@pytest.mark.parametrize("role", ["system", "user", "assistant", "tool"])
def test_message_valid_roles(role: str) -> None:
    """Accept all valid roles and format __str__ cleanly."""
    msg = Message(role, "hello")
    assert msg.role == role
    assert msg.content == "hello"
    assert msg.timestamp != ""
    assert str(msg) == f"[{role}] hello"


@pytest.mark.parametrize(
    ("role", "content"),
    [
        ("admin", "hello"),
        ("user", ""),
        ("user", "   "),
    ],
)
def test_message_invalid_raises(role: str, content: str) -> None:
    """Reject unsupported roles or blank content."""
    with pytest.raises(ValueError):
        Message(role, content)


def test_message_is_frozen() -> None:
    """Prevent modifying fields on a frozen Message instance."""
    msg = Message("user", "original")
    with pytest.raises(FrozenInstanceError):
        msg.content = "changed"  # type: ignore[misc]


def test_llm_response_action_and_final() -> None:
    """Distinguish tool-action responses from final-answer responses."""
    r_act = LLMResponse(
        thought="calc", action="calculator", action_input={"expr": "1+1"}
    )
    assert not r_act.is_final
    assert "calculator" in str(r_act)

    r_fin = LLMResponse(thought="done", final_answer="2")
    assert r_fin.is_final
    assert "2" in str(r_fin)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"thought": "   ", "final_answer": "ok"},
        {"thought": "hmm"},
        {"thought": "hmm", "action": "calc", "final_answer": "ok"},
        {"thought": "hmm", "action": "   "},
        {"thought": "hmm", "final_answer": "   "},
    ],
)
def test_llm_response_invalid_states(kwargs: dict[str, str]) -> None:
    """Reject empty thought, blank fields, or conflicting states."""
    with pytest.raises(ValueError):
        LLMResponse(**kwargs)


def test_llm_response_from_dict() -> None:
    """Build LLMResponse from a dictionary and copy action_input safely."""
    raw_input: dict[str, object] = {"expr": "2+2"}
    resp = LLMResponse.from_dict(
        {
            "thought": "calc",
            "action": "calculator",
            "action_input": raw_input,
            "final_answer": None,
        }
    )
    raw_input["expr"] = "hacked"
    assert resp.action_input == {"expr": "2+2"}

    final_resp = LLMResponse.from_dict(
        {"thought": "done", "action_input": None, "final_answer": "4"}
    )
    assert final_resp.is_final
    assert final_resp.action_input == {}


@pytest.mark.parametrize(
    "bad_data",
    [
        {"thought": 123, "final_answer": "ok"},
        {"thought": "ok", "action": 99},
        {"thought": "ok", "action": "calc", "action_input": "not-a-dict"},
        {"thought": "ok", "final_answer": ["not-a-str"]},
    ],
)
def test_llm_response_from_dict_invalid_types(
    bad_data: dict[str, object],
) -> None:
    """Reject non-matching field types in LLMResponse.from_dict."""
    with pytest.raises(ValueError):
        LLMResponse.from_dict(bad_data)

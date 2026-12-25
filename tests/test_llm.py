"""Unit tests for FakeLLM and JSON script loading."""

import json
from pathlib import Path

import pytest

from llm_agent.exceptions import LLMError
from llm_agent.llm import FakeLLM
from llm_agent.models import LLMResponse, Message


@pytest.fixture
def sample_responses() -> list[LLMResponse]:
    """Provide a two-step scripted response list for tests."""
    return [
        LLMResponse(
            thought="Need to calculate 2 + 2.",
            action="calculator",
            action_input={"expression": "2 + 2"},
        ),
        LLMResponse(
            thought="Got result from tool.",
            final_answer="4",
        ),
    ]


def test_fake_llm_sequential_and_counters(
    sample_responses: list[LLMResponse],
) -> None:
    """Return scripted responses in order and track call counters."""
    before = FakeLLM.total_calls
    llm = FakeLLM(sample_responses)
    sample_responses.clear()

    msgs = [Message("user", "2 + 2?")]
    r1 = llm.generate(msgs)
    r2 = llm.generate(msgs)
    assert r1.action == "calculator"
    assert r2.is_final and r2.final_answer == "4"
    assert llm.call_count == 2
    assert FakeLLM.total_calls == before + 2
    assert "fake-llm" in repr(llm)


def test_fake_llm_errors(sample_responses: list[LLMResponse]) -> None:
    """Raise ValueError on invalid init and LLMError on bad generate."""
    with pytest.raises(ValueError):
        FakeLLM([])
    with pytest.raises(ValueError):
        FakeLLM(sample_responses, model_name="  ")
    llm = FakeLLM(sample_responses)
    with pytest.raises(LLMError):
        llm.generate([])
    msg = [Message("user", "hi")]
    llm.generate(msg)
    llm.generate(msg)
    with pytest.raises(LLMError):
        llm.generate(msg)


def test_fake_llm_from_json_valid(tmp_path: Path) -> None:
    """Load scripted responses from a valid JSON file."""
    script_file = tmp_path / "script.json"
    script_file.write_text(
        json.dumps(
            [
                {
                    "thought": "Done.",
                    "action": None,
                    "action_input": {},
                    "final_answer": "42",
                }
            ]
        ),
        encoding="utf-8",
    )
    llm = FakeLLM.from_json(script_file, model_name="demo-fake")
    assert llm.model_name == "demo-fake"
    resp = llm.generate([Message("user", "answer?")])
    assert resp.final_answer == "42"


def test_fake_llm_from_json_invalid(tmp_path: Path) -> None:
    """Raise LLMError when script JSON is missing or invalid."""
    with pytest.raises(LLMError):
        FakeLLM.from_json(tmp_path / "missing.json")
    for filename, content in [
        ("empty.json", "[]"),
        ("not_dict.json", '["bad-item"]'),
        ("invalid_resp.json", '[{"thought": "missing action and final"}]'),
    ]:
        bad_file = tmp_path / filename
        bad_file.write_text(content, encoding="utf-8")
        with pytest.raises(LLMError):
            FakeLLM.from_json(bad_file)

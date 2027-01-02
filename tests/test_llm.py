"""Unit tests for FakeLLM and JSON script loading."""

import json
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llm_agent.exceptions import LLMError
from llm_agent.llm import FakeLLM, RealLLM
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


def test_real_llm_init_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read defaults from env vars and reject invalid arguments."""
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434/")
    llm = RealLLM()
    assert llm.model_name == "llama3.2:3b"
    assert llm.host == "http://127.0.0.1:11434"
    assert "llama3.2:3b" in repr(llm)

    with pytest.raises(ValueError):
        RealLLM(model_name=" ")
    with pytest.raises(ValueError):
        RealLLM(host="  ")
    with pytest.raises(ValueError):
        RealLLM(timeout=0)


def test_real_llm_generate_mock_success() -> None:
    """Send chat payload to Ollama and parse a 4-key JSON response."""
    inner_json = json.dumps(
        {
            "thought": "Need calc.",
            "action": "calculator",
            "action_input": {"expression": "2 + 2"},
            "final_answer": None,
        }
    )
    fake_http = MagicMock()
    fake_http.read.return_value = json.dumps(
        {"message": {"role": "assistant", "content": inner_json}}
    ).encode("utf-8")
    fake_http.__enter__.return_value = fake_http

    llm = RealLLM(model_name="qwen2.5:3b", host="http://localhost:11434")
    with patch("urllib.request.urlopen", return_value=fake_http) as mock_open:
        resp = llm.generate(
              [Message("user", "2 + 2?")],
              tools=[{"name": "calculator", "description": "calc"}],
        )
        assert resp.action == "calculator"
        assert resp.action_input == {"expression": "2 + 2"}
        assert llm.call_count == 1
        req = mock_open.call_args.args[0]
        assert req.full_url == "http://localhost:11434/api/chat"


def test_real_llm_generate_errors() -> None:
    """Raise LLMError on empty messages or HTTP connection failure."""
    llm = RealLLM(model_name="qwen2.5:3b", host="http://localhost:11434")
    with pytest.raises(LLMError):
        llm.generate([])
    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("down"),
    ):
        with pytest.raises(LLMError):
            llm.generate([Message("user", "hi")])


@pytest.mark.parametrize(
    "raw_body",
    [
        "not-json",
        "[]",
        "{}",
        json.dumps({"message": {"content": 123}}),
        json.dumps({"message": {"content": "not-json"}}),
        json.dumps({"message": {"content": "[]"}}),
        json.dumps({"message": {"content": json.dumps({"thought": "x"})}}),
    ],
)
def test_real_llm_parse_invalid_bodies(raw_body: str) -> None:
    """Raise LLMError when Ollama returns malformed JSON bodies."""
    fake_http = MagicMock()
    fake_http.read.return_value = raw_body.encode("utf-8")
    fake_http.__enter__.return_value = fake_http

    llm = RealLLM(model_name="qwen2.5:3b", host="http://localhost:11434")
    with patch("urllib.request.urlopen", return_value=fake_http):
        with pytest.raises(LLMError):
            llm.generate([Message("user", "hi")])

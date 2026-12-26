"""Integration tests for Agent, ReActStrategy, and CLI."""

import pytest

from llm_agent.agent import Agent
from llm_agent.cli import main
from llm_agent.exceptions import AgentError
from llm_agent.llm import FakeLLM
from llm_agent.models import LLMResponse
from llm_agent.tools import Calculator, ToolRegistry


@pytest.fixture
def calc_registry() -> ToolRegistry:
    """Provide a ToolRegistry pre-loaded with Calculator."""
    registry = ToolRegistry()
    registry.register(Calculator())
    return registry


def test_agent_direct_final_answer_and_memory(
    calc_registry: ToolRegistry,
) -> None:
    """Return direct final answer and store user/assistant messages."""
    llm = FakeLLM(
        responses=[
            LLMResponse(thought="Ready to answer.", final_answer="Hello!"),
        ]
    )
    agent = Agent(name="bot", llm=llm, tools=calc_registry)

    answer = agent.run("Hello")

    assert answer == "Hello!"
    messages = agent.memory.get_messages()
    assert len(messages) == 2
    assert messages[0].role == "user"
    assert messages[0].content == "Hello"
    assert messages[1].role == "assistant"
    assert messages[1].content == "Hello!"


def test_agent_react_tool_call_and_callback(
    calc_registry: ToolRegistry,
) -> None:
    """Execute Calculator tool step, invoke callback, and finish."""
    llm = FakeLLM(
        responses=[
            LLMResponse(
                thought="Compute the expression.",
                action="calculator",
                action_input={"expression": "2 + 3 * 4"},
            ),
            LLMResponse(thought="Got the result.", final_answer="14"),
        ]
    )
    steps: list[tuple[int, LLMResponse]] = []

    def on_step(step: int, response: LLMResponse) -> None:
        steps.append((step, response))

    agent = Agent(name="calc-bot", llm=llm, tools=calc_registry)
    answer = agent.run("2 + 3 * 4", on_step=on_step)

    assert answer == "14"
    assert len(steps) == 2
    assert steps[0][0] == 1
    assert steps[0][1].action == "calculator"
    assert steps[1][0] == 2
    assert steps[1][1].final_answer == "14"
    assert llm.call_count == 2


def test_agent_unknown_tool_returns_observation_and_recovers() -> None:
    """Recover when LLM requests an unknown tool name."""
    llm = FakeLLM(
        responses=[
            LLMResponse(
                thought="Try a missing tool.",
                action="missing_tool",
                action_input={},
            ),
            LLMResponse(thought="Fallback answer.", final_answer="recovered"),
        ]
    )
    agent = Agent(name="safe-bot", llm=llm)

    answer = agent.run("test")

    assert answer == "recovered"
    assert llm.call_count == 2


def test_agent_exceeds_max_steps_raises(
    calc_registry: ToolRegistry,
) -> None:
    """Raise AgentError when loop exceeds max_steps."""
    llm = FakeLLM(
        responses=[
            LLMResponse(
                thought="Keep computing.",
                action="calculator",
                action_input={"expression": "1 + 1"},
            ),
        ]
    )
    agent = Agent(name="loop-bot", llm=llm, tools=calc_registry, max_steps=1)

    with pytest.raises(AgentError):
        agent.run("loop")


@pytest.mark.parametrize("bad_steps", [0, -1, -5])
def test_agent_invalid_max_steps_raises(bad_steps: int) -> None:
    """Reject non-positive max_steps in init and setter."""
    llm = FakeLLM(
        responses=[LLMResponse(thought="ok", final_answer="done")]
    )
    with pytest.raises(AgentError):
        Agent(name="bot", llm=llm, max_steps=bad_steps)

    agent = Agent(name="bot", llm=llm)
    with pytest.raises(AgentError):
        agent.max_steps = bad_steps


@pytest.mark.parametrize("bad_name", ["", "   "])
def test_agent_invalid_name_raises(bad_name: str) -> None:
    """Reject empty or whitespace-only agent names."""
    llm = FakeLLM(
        responses=[LLMResponse(thought="ok", final_answer="done")]
    )
    with pytest.raises(AgentError):
        Agent(name=bad_name, llm=llm)


@pytest.mark.parametrize("bad_task", ["", "   "])
def test_agent_empty_task_raises(bad_task: str) -> None:
    """Reject empty or whitespace-only tasks in Agent.run."""
    llm = FakeLLM(
        responses=[LLMResponse(thought="ok", final_answer="done")]
    )
    agent = Agent(name="bot", llm=llm)

    with pytest.raises(AgentError):
        agent.run(bad_task)


def test_agent_tools_defensive_copy_and_repr(
    calc_registry: ToolRegistry,
) -> None:
    """Protect internal tool mapping and provide readable repr."""
    llm = FakeLLM(
        responses=[LLMResponse(thought="ok", final_answer="done")]
    )
    agent = Agent(name="bot", llm=llm, tools=calc_registry)

    copied = agent.tools
    copied.clear()

    assert "calculator" in agent.tools
    text = repr(agent)
    assert "Agent(" in text
    assert "react" in text


def test_cli_main_demo_and_empty_task(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Run CLI demo successfully and return non-zero on invalid task."""
    code = main([])
    out = capsys.readouterr().out
    assert code == 0
    assert "[Step 1]" in out
    assert "110.0" in out

    err_code = main(["--task", "   "])
    err_out = capsys.readouterr().out
    assert err_code == 1
    assert "Error:" in err_out

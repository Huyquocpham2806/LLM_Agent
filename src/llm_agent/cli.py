"""Command-line interface for running the LLM Agent M1 demo."""

import argparse
from collections.abc import Sequence

from llm_agent.agent import Agent
from llm_agent.exceptions import LLMAgentError
from llm_agent.llm import FakeLLM
from llm_agent.memory import ConversationMemory
from llm_agent.models import LLMResponse
from llm_agent.tools import Calculator, ToolRegistry

DEFAULT_DEMO_TASK = "Tinh 100 * 1.1"


def _print_step(step: int, response: LLMResponse) -> None:
    """Print each reasoning step via the Agent on_step callback."""
    print(f"[Step {step}] Thought: {response.thought}")

    if response.is_final:
        print(f"  -> Final: {response.final_answer}")

    elif response.action is not None:
        print(f"  -> Action: {response.action}({response.action_input})")

def build_demo_agent() -> Agent:
    """Build an offline demo Agent wired with FakeLLM and Calculator."""
    responses: list[LLMResponse] = [
        LLMResponse(
            thought="I need to calculate 100 * 1.1.",
            action="calculator",
            action_input={"expression": "100 * 1.1"}
        ),
        LLMResponse(
            thought="The calculation is completed.",
            final_answer="110.0"
        )
    ]

    llm = FakeLLM(
        responses=responses,
        model_name="demo-fake-llm"
    )

    registry = ToolRegistry()
    registry.register(Calculator())

    memory = ConversationMemory()

    return Agent(
        name="demo-agent",
        llm=llm,
        tools=registry,
        memory=memory,
        max_steps=5
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        description="LLM Agent Framework Demo"
    )

    parser.add_argument(
        "--task",
        type=str,
        default=DEFAULT_DEMO_TASK,
        help="Task for the agent to execute"
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI demo and return a process exit code."""
    args = build_parser().parse_args(argv)

    try:
        agent = build_demo_agent()

        answer = agent.run(args.task, on_step=_print_step)

        print(f"Answer: {answer}")

        return 0

    except LLMAgentError as exc:
        print(f"Error: {exc}")

        return 1


if __name__ == "__main__":
    raise SystemExit(main())

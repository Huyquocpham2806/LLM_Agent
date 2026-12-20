"""Custom exception hierarchy for the LLM Agent framework."""
class LLMAgentError(Exception):
    """Base exception for all LLM Agent Framework errors."""


class LLMError(LLMAgentError):
    """Base exception for LLM Error."""


class AgentError(LLMAgentError):
    """Base exception for Agent Error."""


class ToolError(LLMAgentError):
    """Base exception for Tool Error."""


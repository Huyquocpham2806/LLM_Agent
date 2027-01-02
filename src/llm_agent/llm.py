"""LLM client protocol and implementations."""

import json
import os
import urllib.error
import urllib.request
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


class RealLLM:
    """Ollama-backed LLM client using Python standard library HTTP."""

    DEFAULT_HOST: ClassVar[str] = "http://localhost:11434"
    DEFAULT_MODEL: ClassVar[str] = "qwen2.5:3b"

    def __init__(
        self,
        model_name: str | None = None,
        host: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        """Initialize RealLLM from arguments or environment variables."""
        resolved_model = (
            model_name
            if model_name is not None
            else os.environ.get("OLLAMA_MODEL", self.DEFAULT_MODEL)
        )
        resolved_host = (
            host
            if host is not None
            else os.environ.get("OLLAMA_HOST", self.DEFAULT_HOST)
        )

        if not resolved_model.strip():
            raise ValueError("Model name must not be empty.")
        if not resolved_host.strip():
            raise ValueError("Host must not be empty.")
        if timeout <= 0:
            raise ValueError("Timeout must be positive.")

        self._model_name = resolved_model.strip()
        self._host = resolved_host.strip().rstrip("/")
        self._timeout = timeout
        self._call_count = 0

    @property
    def model_name(self) -> str:
        """Return the configured Ollama model name."""
        return self._model_name

    @property
    def host(self) -> str:
        """Return the configured Ollama base URL."""
        return self._host

    @property
    def call_count(self) -> int:
        """Return the number of successful generate calls."""
        return self._call_count

    def _build_system_prompt(
        self,
        tools: Sequence[dict[str, object]] | None,
    ) -> str:
        """Build JSON-format instructions and optional tool descriptions."""
        base = (
            "Reply strictly as a JSON object with 4 keys: "
            "'thought' (string), 'action' (tool name or null), "
            "'action_input' (object), and 'final_answer' (string or null). "
            "Set either 'action' or 'final_answer', never both."
        )
        if not tools:
            return base
        tools_json = json.dumps(list(tools), ensure_ascii=False)
        return f"{base}\nAvailable tools: {tools_json}"

    def _parse_response(self, raw_body: str) -> LLMResponse:
        """Parse Ollama /api/chat JSON body into an LLMResponse."""
        try:
            outer = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Invalid Ollama JSON: {exc}") from exc

        if not isinstance(outer, dict):
            raise LLMError("Ollama response must be a JSON object.")

        msg_obj = outer.get("message")
        if not isinstance(msg_obj, dict):
            raise LLMError("Ollama response missing 'message' object.")

        content = msg_obj.get("content")
        if not isinstance(content, str):
            raise LLMError("Ollama message missing 'content' string.")

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Invalid LLM JSON content: {exc}") from exc

        if not isinstance(parsed, dict):
            raise LLMError("LLM JSON content must be an object.")

        try:
            return LLMResponse.from_dict(parsed)
        except ValueError as exc:
            raise LLMError(f"Invalid LLMResponse fields: {exc}") from exc

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, object]] | None = None,
    ) -> LLMResponse:
        """Send messages to Ollama /api/chat and return an LLMResponse."""
        if not messages:
            raise LLMError("Messages must not be empty.")

        api_messages: list[dict[str, str]] = [
            {"role": "system", "content": self._build_system_prompt(tools)},
            *(
                {"role": msg.role, "content": msg.content}
                for msg in messages
            ),
        ]
        payload = {
            "model": self._model_name,
            "messages": api_messages,
            "stream": False,
            "format": "json",
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._host}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                raw_body = resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        response = self._parse_response(raw_body)
        self._call_count += 1
        return response

    def __repr__(self) -> str:
        """Return a developer-friendly representation of RealLLM."""
        return f"RealLLM(model_name={self._model_name!r}, host={self._host!r})"

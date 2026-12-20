"""Smoke tests verifying the base package structure."""

import llm_agent


def test_package_version() -> None:
    """Verify package imports cleanly and exposes a non-empty version."""
    assert isinstance(llm_agent.__version__, str)
    assert llm_agent.__version__ != ""

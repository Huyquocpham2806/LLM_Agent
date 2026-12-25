"""Unit tests for ConversationMemory."""

import pytest

from llm_agent.memory import ConversationMemory
from llm_agent.models import Message


def test_memory_add_defensive_copy_and_clear() -> None:
    """Protect internal messages via defensive copy and support clear."""
    mem = ConversationMemory()
    m1 = Message("user", "hello")
    m2 = Message("assistant", "hi")
    mem.add(m1)
    mem.add(m2)

    copied = mem.get_messages()
    copied.clear()
    assert mem.get_messages() == [m1, m2]
    mem.clear()
    assert len(mem) == 0


def test_memory_max_messages_trimming() -> None:
    """Keep only the most recent messages when max_messages is set."""
    mem = ConversationMemory(max_messages=2)
    m1 = Message("user", "1")
    m2 = Message("assistant", "2")
    m3 = Message("user", "3")
    mem.add(m1)
    mem.add(m2)
    mem.add(m3)

    assert mem.get_messages() == [m2, m3]
    mem.max_messages = 1
    assert mem.max_messages == 1
    assert mem.get_messages() == [m3]


@pytest.mark.parametrize("bad_limit", [0, -1, -10])
def test_memory_invalid_max_messages_raises(bad_limit: int) -> None:
    """Reject non-positive max_messages in init and setter."""
    with pytest.raises(ValueError):
        ConversationMemory(max_messages=bad_limit)
    mem = ConversationMemory()
    with pytest.raises(ValueError):
        mem.max_messages = bad_limit


def test_memory_container_and_repr() -> None:
    """Support len, iteration, membership checks, and repr."""
    mem = ConversationMemory()
    m1 = Message("user", "a")
    m2 = Message("assistant", "b")
    mem.add(m1)
    mem.add(m2)

    assert len(mem) == 2
    assert list(mem) == [m1, m2]
    assert m1 in mem
    assert Message("user", "other") not in mem
    assert "ConversationMemory" in repr(mem)

"""Unit tests for BaseTool, Calculator, LocalDataTool, Lookup, and Registry."""

import json
from pathlib import Path

import pytest

from llm_agent.exceptions import ToolError
from llm_agent.tools import (
    BaseTool,
    Calculator,
    LocalDataTool,
    LookupTool,
    ToolRegistry,
)


def test_abstract_tools_cannot_be_instantiated() -> None:
    """Block direct instantiation of abstract tool base classes."""
    with pytest.raises(TypeError):
        BaseTool("a","b")
    with pytest.raises(TypeError):
        LocalDataTool("a", "b", Path("data"))

def test_two_level_inheritance_and_empty_metadata() -> None:
    """Verify 2-level inheritance and reject empty name or description."""
    assert issubclass(Calculator, BaseTool)
    assert issubclass(LocalDataTool, BaseTool)
    assert issubclass(LookupTool, LocalDataTool)
    class DummyTool(BaseTool):
        def execute(self, args: dict[str, object]) -> str:
            return "OK"
    with pytest.raises(ToolError):
        DummyTool("", "description")
    with pytest.raises(ToolError):
        DummyTool("name", "")

@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("2 + 3 * 4", "14"),
        ("-5 + 10 / 2", "0.0"),
        ("7 // 2", "3"),
        ("7 % 2", "1"),
        ("2 ** 3", "8"),
        ("+5", "5"),
    ],
)
def test_calculator_valid_expressions(expr: str, expected: str) -> None:
    """Evaluate valid arithmetic expressions accurately."""
    calculator = Calculator()
    result = calculator.execute({"expression": expr})
    assert result == expected


@pytest.mark.parametrize(
    "bad_args",
    [
        {},
        {"expression": ""},
        {"expression": "   "},
        {"expression": 123},
        {"expression": "1 / 0"},
        {"expression": "2 +"},
        {"expression": "abc"},
        {"expression": '__import__("os")'},
        {"expression": "True + 1"},
    ],
)
def test_calculator_invalid_inputs_raise(
    bad_args: dict[str, object],
) -> None:
    """Raise ToolError for invalid or unsafe calculator inputs."""
    calculator = Calculator()
    with pytest.raises(ToolError):
        calculator.execute(bad_args)


def test_lookup_tool_valid_and_error_cases(tmp_path: Path) -> None:
    """Look up valid JSON values and block traversal or missing data."""
    path = tmp_path / "lookup.json"
    data = {
        "exchange_rate": {
            "USD_VND": 25000,
            "ZERO": 0,
        }
    }
    path.write_text(json.dumps(data), encoding="utf-8")

    tool = LookupTool(data_dir=tmp_path)
    query: dict[str, object] = {
        "category": "exchange_rate",
        "key": "USD_VND",
    }

    assert tool.data_dir == tmp_path.resolve()
    assert tool.execute(query) == "25000"
    assert tool.execute({
        "category": "exchange_rate",
        "key": "ZERO",
    }) == "0"

    with pytest.raises(ToolError, match="outside"):
        LookupTool(tmp_path, filename="../secret.json").execute(query)

    with pytest.raises(ToolError, match="File name"):
        LookupTool(tmp_path, filename="   ").execute(query)

    invalid_args: list[dict[str, object]] = [
        {"key": "USD_VND"},
        {"category": "exchange_rate"},
        {"category": "", "key": "USD_VND"},
        {"category": "exchange_rate", "key": ""},
        {"category": "   ", "key": "USD_VND"},
        {"category": "exchange_rate", "key": "   "},
        {"category": 123, "key": "USD_VND"},
        {"category": "exchange_rate", "key": 123},
        {"category": "unknown", "key": "USD_VND"},
        {"category": "exchange_rate", "key": "unknown"},
    ]
    for args in invalid_args:
        with pytest.raises(ToolError):
            tool.execute(args)

    with pytest.raises(ToolError, match="Not found"):
        LookupTool(tmp_path, filename="missing.json").execute(query)

    path.write_text("{bad", encoding="utf-8")
    with pytest.raises(ToolError, match="Error format"):
        tool.execute(query)

    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ToolError, match="must be object"):
        tool.execute(query)

def test_tool_registry_operations_and_from_config(tmp_path: Path) -> None:
    """Register, execute polymorphically, copy safely, and load config."""
    lookup_path = tmp_path / "lookup.json"
    lookup = {"exchange_rate": {"USD_VND": 25000}}
    lookup_path.write_text(json.dumps(lookup), encoding="utf-8")

    config_path = tmp_path / "tools_config.json"
    config = {"enabled_tools": ["calculator", "lookup"]}
    config_path.write_text(json.dumps(config), encoding="utf-8")

    reg = ToolRegistry.from_config(config_path, data_dir=tmp_path)

    assert len(reg) == 2
    assert "calculator" in reg
    assert "lookup" in reg

    schemas = reg.get_schemas()
    assert len(schemas) == 2
    assert {s["name"] for s in schemas} == {"calculator", "lookup"}

    for schema in schemas:
        assert schema["description"]

    assert reg.execute("calculator", {"expression": "2 + 3"}) == "5"

    query: dict[str, object] = {
        "category": "exchange_rate",
        "key": "USD_VND",
    }

    assert reg.execute("lookup", query) == "25000"


    copy_d = reg.as_dict()
    assert set(copy_d) == {"calculator", "lookup"}

    copy_d.clear()
    assert len(reg) == 2


    with pytest.raises(ToolError):
        reg.register(Calculator())

    with pytest.raises(ToolError):
        reg.get("unknown")

    with pytest.raises(ToolError):
        reg.execute("unknown", {})


    missing_path = tmp_path / "missing.json"

    with pytest.raises(ToolError, match="Failed to load"):
        ToolRegistry.from_config(missing_path, data_dir=tmp_path)

    bad_configs = [
        ("{bad", "Failed to load"),
        ("[]", "JSON object"),
        ('{"enabled_tools": []}', "non-empty list"),
        ('{"enabled_tools": ["unknown"]}', "Unsupported"),
    ]

    for content, message in bad_configs:
        config_path.write_text(content, encoding="utf-8")

        with pytest.raises(ToolError, match=message):
            ToolRegistry.from_config(config_path, data_dir=tmp_path)

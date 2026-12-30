"""Unit tests for tools and the tool registry."""

import json
from pathlib import Path

import pytest

from llm_agent.exceptions import ToolError
from llm_agent.tools import (
    BaseTool,
    Calculator,
    LocalDataTool,
    LookupTool,
    NotesTool,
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


def test_file_search_from_config(tmp_path: Path) -> None:
    """Search files in the directory supplied to the registry."""
    config = tmp_path / "tools.json"
    config.write_text('{"enabled_tools": ["file_search"]}', encoding="utf-8")
    (tmp_path / "sample.txt").write_text("Alpha\nBeta", encoding="utf-8")

    registry = ToolRegistry.from_config(config, data_dir=tmp_path)
    args: dict[str, object] = {"filename": "sample.txt", "query": "beta"}
    assert registry.execute("file_search", args) == "Beta"


def test_notes_persist_list_and_search(tmp_path: Path) -> None:
    """Store UTF-8 notes in order and search without changing their case."""
    config = tmp_path / "tools.json"
    config.write_text('{"enabled_tools": ["notes"]}', encoding="utf-8")
    data_dir = tmp_path / "data"
    tool = ToolRegistry.from_config(config, data_dir).get("notes")
    assert tool.execute({"action": "list"}) == "No notes found."
    assert not data_dir.exists()

    notes = ["Học Python", "Đọc sách", "Tự học"]
    for note in notes:
        result = tool.execute({"action": " ADD ", "content": f" {note} "})
        assert result == "Note saved."
    assert (data_dir / "notes.json").read_text(encoding="utf-8") == json.dumps(
        notes, ensure_ascii=False, indent=2
    )

    reader = NotesTool(data_dir)
    assert reader.execute({"action": "list"}) == (
        "1. Học Python\n2. Đọc sách\n3. Tự học"
    )
    assert reader.execute({"action": "search", "query": " HỌC "}) == (
        "Học Python\nTự học"
    )
    assert reader.execute({"action": "search", "query": "xyz"}) == (
        "No matching notes found."
    )


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"action": 1},
        {"action": " "},
        {"action": "delete"},
        {"action": "add", "content": " "},
        {"action": "add", "content": 0},
        {"action": "search"},
        {"action": "search", "query": " "},
        {"action": "search", "query": False},
    ],
)
def test_notes_invalid_args(tmp_path: Path, args: dict[str, object]) -> None:
    """Reject invalid actions and arguments without creating a file."""
    with pytest.raises(ToolError):
        NotesTool(tmp_path).execute(args)
    assert not (tmp_path / "notes.json").exists()


@pytest.mark.parametrize("raw", ["{bad", "{}", '["valid", 1]'])
def test_notes_invalid_data(tmp_path: Path, raw: str) -> None:
    """Keep malformed or incompatible files intact when adding a note."""
    path = tmp_path / "custom.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ToolError):
        NotesTool(tmp_path, path.name).execute(
            {"action": "add", "content": "New"}
        )
    assert path.read_text(encoding="utf-8") == raw


def test_notes_block_traversal(tmp_path: Path) -> None:
    """Reject note paths that escape the data directory."""
    tool = NotesTool(tmp_path / "data", "../outside.json")
    with pytest.raises(ToolError, match="outside"):
        tool.execute({"action": "add", "content": "New"})
    assert not (tmp_path / "outside.json").exists()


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

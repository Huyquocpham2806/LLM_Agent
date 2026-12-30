"""Base tool interface and concrete tools for the LLM Agent framework."""
import ast
import json
import operator
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Self

from llm_agent.exceptions import ToolError

# mapping operator
_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,            # +
    ast.Sub: operator.sub,            # -
    ast.Mult: operator.mul,           # *
    ast.Div: operator.truediv,        # /
    ast.FloorDiv: operator.floordiv,  # //
    ast.Mod: operator.mod,            # %
    ast.Pow: operator.pow,            # **
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]]  = {
    ast.UAdd: operator.pos,           # +x
    ast.USub: operator.neg,           # -x
}
def _eval_node(node: ast.AST) -> int | float:
    """Calculate safe node in tree."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(
            node.value, (int, float)
        ):
            raise ToolError("Invalid value")
        return node.value
    if isinstance(node, ast.UnaryOp):
        op_func = _UNARY_OPS.get(type(node.op))
        if op_func is None:
            raise ToolError(f"No support operator {type(node.op).__name__}")
        return op_func(_eval_node(node.operand))
    if isinstance(node, ast.BinOp):
        bin_op = _BINARY_OPS.get(type(node.op))
        if bin_op is None:
            raise ToolError(f"Không hỗ trợ toán tử: {type(node.op).__name__}")

        left = _eval_node(node.left)
        right = _eval_node(node.right)
        try:
            return bin_op(left, right)
        except (ZeroDivisionError, OverflowError) as exc:
            raise ToolError(f"Calculation Error: {exc}") from exc

    raise ToolError(f"Expression contain restriction: {type(node).__name__}")


class BaseTool(ABC):
    """Abstract base class for all tools."""

    def __init__(self, name: str, description: str) -> None:
        """Initialize tool with name and description."""
        if not name:
            raise ToolError("Tool name must be non-empty string.")
        if not description:
            raise ToolError("Tool description must be a non-emtpy string")
        self._name = name
        self._description = description

    @property
    def name(self) -> str:
        """Return the tool name."""
        return self._name

    @property
    def description(self) -> str:
        """Return the tool description."""
        return self._description

    @abstractmethod
    def execute(self, args: dict[str, object]) -> str:
        """Execute the tool with validated arguments."""


class Calculator(BaseTool):
    """Safe arthmetic calculator tool."""

    def __init__(self) -> None:
        """Initialize the calculator tool."""
        super().__init__(name="calculator",
                         description="công cụ tính toán số học")

    def execute(self, args: dict[str, object]) -> str:
        """Evaluate an arithmetic expression safely."""
        token = args.get("expression")
        if not isinstance(token, str) or not token.strip():
            raise ToolError("Expression must be a non-empty string")
        try:
            tree = ast.parse(token.strip(), mode = "eval")
        except SyntaxError as exc:
            raise ToolError("Invalid-syntax") from exc
        result = _eval_node(tree)
        return str(result)

class LocalDataTool(BaseTool):
    """Abstract base class for tools operating inside a data directory."""

    def __init__(
        self,
        name: str,
        description: str,
        data_dir: Path,
    ) -> None:
        """Initialize tool with name, description, and data directory."""
        super().__init__(name, description)
        self._data_dir = data_dir.resolve()

    @property
    def data_dir(self) -> Path:
        """Return the resolved base data directory."""
        return self._data_dir

    def _resolve_safe_path(self, filename: str) -> Path:
        """Resolve filename inside data_dir and block path traversal."""
        if not filename.strip():
            raise ToolError("File name is not-empty.")
        target = (self._data_dir / filename).resolve()
        if not target.is_relative_to(self._data_dir):
            raise ToolError("Path is outside the allowed data directory.")
        return target
class LookupTool(LocalDataTool):
    """Look up mock data from a JSON file inside data_dir."""

    def __init__(
        self,
        data_dir: Path = Path("data"),
        filename: str = "lookup.json",
    ) -> None:
        """Initialize the lookup tool."""
        super().__init__(
            "lookup",
            "Look up mock weather or exchange rates.",
            data_dir,
        )
        self._filename = filename


    def execute(self, args: dict[str, object]) -> str:
        """Look up a value by category and key in the JSON file."""
        category = args.get("category")
        key = args.get("key")
        if not isinstance(category, str) or not category.strip():
            raise ToolError("Category must be a non-empty string.")
        if not isinstance(key, str) or not key.strip():
            raise ToolError("Key must be a non-empty string.")
        category = category.strip()
        key = key.strip()
        path = self._resolve_safe_path(self._filename)
        try:
            with open(path, encoding = "utf-8") as f:
                data = json.load(f)
        except FileNotFoundError as exc:
            raise ToolError(f"Not found find: {self._filename}") from exc
        except json.JSONDecodeError as exc:
            raise ToolError(f"Error format: {self._filename}") from exc
        except OSError as exc:
            raise ToolError(f"Not read file: {self._filename}") from exc
        if not isinstance(data, dict):
            raise ToolError("Information Json file must be object.")
        section = data.get(category)
        if not isinstance(section, dict):
            raise ToolError(f"Not found category: {category!r}")
        value = section.get(key)
        if key not in section:
            raise ToolError(f"Not found key {key!r} in category {category!r}.")
        return str(value)

class FileSearchTool(LocalDataTool):
    """Read or search text files safely inside data_dir."""

    def __init__(self, data_dir: Path = Path("data")) -> None:
        """Initialize the file search tool."""
        super().__init__("file_search",
                         "Read and search text files safely inside datadir",
                         data_dir
        )

    def execute(self, args: dict[str, object]) -> str:
        """Read a file in data_dir or filter lines by optional query."""
        filename = args.get("filename")
        if not isinstance(filename, str) or not filename.strip():
            raise ToolError("Filename must be a non-empty string.")
        path = self._resolve_safe_path(filename.strip())
        try:
            if path.is_dir():
                raise ToolError(f"Path is a directory: {filename}")
            text = path.read_text(encoding="utf-8")
        except (FileNotFoundError, OSError) as exc:
            raise ToolError(f"Could not read file: {filename}") from exc

        query = args.get("query")
        if query is None:
            return text
        if not isinstance(query, str):
            raise ToolError("Query must be a string.")
        query = query.strip().lower()
        if not query:
            return text

        matches = [line for line in text.splitlines() if query in line.lower()]
        return "\n".join(matches) if matches else "No matches found."


class NotesTool(LocalDataTool):
    """Add, list, and search JSON notes safely inside data_dir."""

    def __init__(
        self,
        data_dir: Path = Path("data"),
        filename: str = "notes.json",
    ) -> None:
        """Initialize the notes tool."""
        super().__init__("notes", "Add, list, and search notes.", data_dir)
        self._filename = filename

    def _load_notes(self, path: Path) -> list[str]:
        """Load the note list from JSON, returning [] if missing."""
        try:
            if not path.exists():
                return []
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ToolError(f"Invalid JSON in {self._filename}") from exc
        except OSError as exc:
            raise ToolError(f"Could not read notes: {self._filename}") from exc

        if not isinstance(data, list) or not all(
            isinstance(note, str) for note in data
        ):
            raise ToolError("Notes must be a JSON list of strings.")
        return data

    def _save_notes(self, path: Path, notes: list[str]) -> None:
        """Persist the note list as formatted UTF-8 JSON."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(notes, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            raise ToolError(f"Could not save notes: {self._filename}") from exc

    def execute(self, args: dict[str, object]) -> str:
        """Execute add, list, or search action on stored notes."""
        action = args.get("action")
        if not isinstance(action, str) or not action.strip():
            raise ToolError("Action must be a non-empty string.")
        action = action.strip().lower()
        path = self._resolve_safe_path(self._filename)

        if action == "add":
            content = args.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ToolError("Content must be a non-empty string.")
            notes = self._load_notes(path)
            notes.append(content.strip())
            self._save_notes(path, notes)
            return "Note saved."

        if action == "list":
            notes = self._load_notes(path)
            if not notes:
                return "No notes found."
            return "\n".join(
                f"{i}. {note}" for i, note in enumerate(notes, start=1)
            )

        if action == "search":
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                raise ToolError("Query must be a non-empty string.")
            query = query.strip().lower()
            notes = self._load_notes(path)
            matches = [note for note in notes if query in note.lower()]
            if not matches:
                return "No matching notes found."
            return "\n".join(matches)

        raise ToolError(f"Unsupported action: {action!r}")


class ToolRegistry:
    """Manage and execute registered tools polymorphically."""

    def __init__(self) -> None:
        """Initialize an empty tool registry."""
        self._tools: dict[str, BaseTool] =  {}
    def register(self, tool: BaseTool) -> None:
        """Register a tool by its name."""
        if tool.name in self._tools:
            raise ToolError(f"{tool.name} existed.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        """Return a registered tool by name or raise ToolError."""
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"{name} not existed.")
        return tool
    def execute(self, name: str, args: dict[str, object]) -> str:
        """Execute a registered tool polymorphically without isinstance."""
        tool = self.get(name)
        return tool.execute(args)
    def get_schemas(self) -> list[dict[str, object]]:
        """Return tool metadata dicts matching LLMClient.generate."""
        return [
            {"name": tool.name, "description": tool.description}
            for tool in self._tools.values()
        ]
    def as_dict(self) -> dict[str, BaseTool]:
        """Return a shallow copy."""
        return dict(self._tools)

    def __len__(self) -> int:
        """Return the number of registered tools."""
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        """Return True if a tool with this name is registered."""
        return name in self._tools

    @classmethod
    def from_config(
        cls,
        config_path: Path,
        data_dir: Path = Path("data"),
    ) -> Self:
        """Build a ToolRegistry from a JSON config file."""
        try:
            raw_text = config_path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
                raise ToolError(
                f"Failed to load tool config from {config_path}: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ToolError("Tool config must be a JSON object.")

        enabled = data.get("enabled_tools")
        if not isinstance(enabled, list) or not enabled:
            raise ToolError("'enabled_tools' must be a non-empty list.")

        creators: dict[str, Callable[[], BaseTool]] = {
            "calculator": Calculator,
            "lookup": lambda: LookupTool(data_dir=data_dir),
            "file_search": lambda: FileSearchTool(data_dir=data_dir),
            "notes": lambda: NotesTool(data_dir=data_dir),
        }

        registry = cls()
        for name in enabled:
            if not isinstance(name, str) or name not in creators:
                raise ToolError(f"Unsupported or invalid tool name: {name!r}")
            registry.register(creators[name]())

        return registry

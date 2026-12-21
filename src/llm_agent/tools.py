"""Base tool interface and concrete tools for the LLM Agent framework."""
import ast
import operator
from abc import ABC, abstractmethod
from collections.abc import Callable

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





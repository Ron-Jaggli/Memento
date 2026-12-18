import ast
import builtins
import math
import operator

from mcp.server.fastmcp import FastMCP

# --------------------------------------------------------------------------- #
#  FastMCP server instance
# --------------------------------------------------------------------------- #

mcp = FastMCP("math")

# --------------------------------------------------------------------------- #
#  Tools
# --------------------------------------------------------------------------- #

@mcp.tool()
async def add(a: float, b: float) -> float:
    """Return a + b."""
    return a + b


@mcp.tool()
async def sub(a: float, b: float) -> float:
    """Return a - b."""
    return a - b


@mcp.tool()
async def multiply(a: float, b: float, decimal_places: int = 2) -> float:
    """Return a * b, rounded to *decimal_places* (default 2)."""
    return builtins.round(a * b, decimal_places)


@mcp.tool()
async def divide(a: float, b: float, decimal_places: int = 2) -> float:
    """Return a / b, rounded to *decimal_places* (default 2)."""
    if b == 0:
        raise ValueError("division by zero")
    return builtins.round(a / b, decimal_places)


@mcp.tool(name="round")
async def round_number(a: float, decimal_places: int = 0) -> float:
    """Round *a* to *decimal_places* (default 0)."""
    return builtins.round(a, decimal_places)


_FUNCS = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
_FUNCS.update(abs=abs, round=builtins.round, min=min, max=max, sum=sum)
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10000:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and isinstance(_FUNCS.get(node.id), (int, float)):
        return _FUNCS[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval(e) for e in node.elts]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and callable(_FUNCS.get(node.func.id)):
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression: {ast.dump(node)[:80]}")


@mcp.tool()
async def calculate(expression: str) -> str:
    """Evaluate a math expression exactly, e.g. "sqrt(2) * (3 + 4) ** 2 / log(10)".

    Supports + - * / // % **, parentheses and every function/constant in Python's math module
    (sqrt, log, sin, pi, e, factorial, comb, ...), plus abs, round, min, max, sum.
    """
    try:
        return str(_eval(ast.parse(expression.replace("^", "**"), mode="eval")))
    except Exception as e:
        return f"ERROR: {e}"

# --------------------------------------------------------------------------- #
#  Entrypoint
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    mcp.run(transport="stdio")
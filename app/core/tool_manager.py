# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

"""
ToolManager: registry and executor of built-in tools for the custom-bot platform.

Each tool is a callable with a name, description, and stub/real implementation.
The ToolManager exposes:
- ``get_tools_for_config(capabilities)`` — returns OpenAI-compatible tool definitions
  for all tools relevant to the bot's enabled capabilities.
- ``execute_tool(tool_name, arguments)``  — dispatches a tool call by name and
  returns a string result.

Built-in tools:
    - ``web_search``    — DuckDuckGo Instant Answer lookup (mock fallback included).
    - ``calculator``    — Safe arithmetic expression evaluator.
    - ``datetime_tool`` — Returns the current UTC date and time.
    - ``summarizer``    — Summarises a block of text (stub implementation).
"""

from __future__ import annotations

import ast
import logging
import operator
import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Safe arithmetic evaluator (used by the calculator tool)
# ---------------------------------------------------------------------------

_SAFE_NODES = tuple(filter(None, [
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    getattr(ast, "Num", None),   # Python < 3.8 only; removed in 3.14
    ast.Constant,                # Python >= 3.8
    ast.Add, ast.Sub, ast.Mult, ast.Div,
    ast.FloorDiv, ast.Mod, ast.Pow,
    ast.UAdd, ast.USub,
]))

_BIN_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add:      operator.add,
    ast.Sub:      operator.sub,
    ast.Mult:     operator.mul,
    ast.Div:      operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod:      operator.mod,
    ast.Pow:      operator.pow,
}

_UNARY_OPS: Dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval(expression: str) -> float:
    """
    Evaluate a simple arithmetic expression without using ``eval()``.

    Only numeric literals and the operators ``+``, ``-``, ``*``, ``/``,
    ``//``, ``%``, and ``**`` are permitted.

    Args:
        expression: A string such as ``"(3 + 4) * 2 / 7"``.

    Returns:
        The numeric result as a float.

    Raises:
        ValueError: If the expression contains disallowed constructs or is
                    syntactically invalid.
    """
    if re.search(r"[a-zA-Z_]", expression):
        raise ValueError("Expression may only contain numbers and arithmetic operators.")

    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax: {exc}") from exc

    def _eval(node: ast.AST) -> Any:
        if not isinstance(node, _SAFE_NODES):
            raise ValueError(f"Disallowed AST node type: {type(node).__name__}")
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)):
                raise ValueError("Only numeric literals are allowed.")
            return node.value
        _Num = getattr(ast, "Num", None)
        if _Num is not None and isinstance(node, _Num):  # Python < 3.8 only
            return node.n  # type: ignore[attr-defined]
        if isinstance(node, ast.BinOp):
            left, right = _eval(node.left), _eval(node.right)
            op_fn = _BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
            return op_fn(left, right)
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            op_fn = _UNARY_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
            return op_fn(operand)
        raise ValueError(f"Unhandled AST node: {type(node).__name__}")

    return float(_eval(tree))


# ---------------------------------------------------------------------------
# Built-in tool stub implementations
# ---------------------------------------------------------------------------

def _web_search(query: str) -> str:
    """
    Search the web for *query* using the DuckDuckGo Instant Answer API.

    Returns a mock/stub response when the API is unreachable or returns no
    useful result, ensuring the bot can always continue the conversation.

    Args:
        query: The search query string.

    Returns:
        A plain-text search result or a descriptive fallback message.
    """
    if not query or not query.strip():
        return "No query provided for web_search."

    try:
        import requests  # type: ignore

        url = "https://api.duckduckgo.com/"
        params = {"q": query.strip(), "format": "json", "no_html": "1", "skip_disambig": "1"}
        response = requests.get(url, params=params, timeout=8)
        response.raise_for_status()
        data = response.json()

        abstract = data.get("AbstractText", "").strip()
        if abstract:
            source = data.get("AbstractURL", "")
            return f"{abstract}\nSource: {source}" if source else abstract

        for item in data.get("RelatedTopics", []):
            if isinstance(item, dict):
                text = item.get("Text", "").strip()
                if text:
                    return text

    except Exception as exc:
        logger.warning("web_search: live request failed (%s); returning mock response.", exc)

    # --- Realistic mock fallback ---
    return (
        f"[Mock web search result for: '{query}']\n"
        f"According to recent sources, '{query}' is a widely discussed topic. "
        "Key findings include relevant background information, recent developments, "
        "and expert opinions from the domain. "
        "For accurate and up-to-date information, please consult a live web browser."
    )


def _calculator(expression: str) -> str:
    """
    Evaluate an arithmetic expression and return the result as a string.

    Args:
        expression: A valid arithmetic expression string.

    Returns:
        A string describing the calculation result, or an error message.
    """
    if not expression or not expression.strip():
        return "No expression provided for calculator."
    try:
        result = _safe_eval(expression.strip())
        if result == int(result):
            return f"Result of '{expression}': {int(result)}"
        return f"Result of '{expression}': {result}"
    except ValueError as exc:
        return f"Calculator error: {exc}"
    except ZeroDivisionError:
        return "Calculator error: division by zero."


def _datetime_tool() -> str:
    """
    Return the current UTC date and time.

    Returns:
        A human-readable string with the current UTC timestamp.
    """
    now = datetime.now(tz=timezone.utc)
    return (
        f"Current UTC date and time: {now.strftime('%A, %B %d, %Y at %H:%M:%S UTC')}\n"
        f"ISO-8601: {now.isoformat()}"
    )


def _summarizer(text: str) -> str:
    """
    Summarise *text* into a concise overview.

    This is a stub implementation that returns a mock summary. In production,
    replace with a real LLM summarisation call.

    Args:
        text: The text to summarise.

    Returns:
        A summary string.
    """
    if not text or not text.strip():
        return "No text provided for summarizer."

    word_count = len(text.split())
    snippet = text.strip()[:200]
    if len(text) > 200:
        snippet += "..."

    return (
        f"[Mock Summary — {word_count} words processed]\n"
        f"The provided text covers the following key points: {snippet}\n"
        "In summary, the content discusses central themes relevant to the "
        "user's query. A production summariser would provide a precise, "
        "model-generated condensation of all key ideas."
    )


# ---------------------------------------------------------------------------
# Tool registry: OpenAI-compatible function definitions
# ---------------------------------------------------------------------------

_TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "web_search": {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the internet for current information, news, or topics "
                "outside your training data. Use this when the user asks about "
                "recent events or needs up-to-date facts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string.",
                    }
                },
                "required": ["query"],
            },
        },
        "_fn": _web_search,
    },
    "calculator": {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate a safe arithmetic expression and return the numeric result. "
                "Use this for any numerical computation to avoid reasoning errors."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": (
                            "A valid arithmetic expression, e.g. '(12 * 4) / 3 + 7'. "
                            "Only numbers and operators (+, -, *, /, //, %, **) are allowed."
                        ),
                    }
                },
                "required": ["expression"],
            },
        },
        "_fn": lambda args: _calculator(str(args.get("expression", ""))),
    },
    "datetime_tool": {
        "type": "function",
        "function": {
            "name": "datetime_tool",
            "description": (
                "Return the current UTC date and time. Use this whenever the user "
                "asks about the current time, date, or day of the week."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
        "_fn": lambda _args: _datetime_tool(),
    },
    "summarizer": {
        "type": "function",
        "function": {
            "name": "summarizer",
            "description": (
                "Summarise a long piece of text into a concise, accurate overview. "
                "Provide the text content you want summarised."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The full text content to summarise.",
                    }
                },
                "required": ["text"],
            },
        },
        "_fn": lambda args: _summarizer(str(args.get("text", ""))),
    },
}

# Tools that require the "tools" capability to be enabled.
_TOOLS_CAPABILITY_NAMES: List[str] = [
    "web_search",
    "calculator",
    "datetime_tool",
    "summarizer",
]


# ---------------------------------------------------------------------------
# ToolManager
# ---------------------------------------------------------------------------

class ToolManager:
    """
    Registry and executor of built-in tools for the custom-bot platform.

    Usage::

        manager = ToolManager()

        # Get tool definitions for a bot with "tools" and "qa" capabilities.
        tool_defs = manager.get_tools_for_config(["qa", "tools"])

        # Execute a tool call dispatched by the LLM.
        result = manager.execute_tool("calculator", {"expression": "5 * (3 + 2)"})
    """

    def get_tools_for_config(self, capabilities: List[str]) -> List[Dict[str, Any]]:
        """
        Return OpenAI-compatible tool definitions for the given capabilities.

        Currently, all four built-in tools (``web_search``, ``calculator``,
        ``datetime_tool``, ``summarizer``) are enabled when the bot has the
        ``"tools"`` capability.  If ``"tools"`` is not in *capabilities*, an
        empty list is returned.

        Args:
            capabilities: List of capability strings from a BotConfig
                          (e.g. ``["qa", "tools", "rag"]``).

        Returns:
            A list of OpenAI function-calling tool definition dicts.
            Each dict has the ``"type"`` and ``"function"`` keys expected
            by the OpenAI chat completions API.  The internal ``"_fn"``
            key is stripped before returning.
        """
        if "tools" not in capabilities:
            return []

        tool_defs: List[Dict[str, Any]] = []
        for name in _TOOLS_CAPABILITY_NAMES:
            entry = _TOOL_REGISTRY.get(name)
            if entry:
                # Return only the OpenAI-facing fields; strip internal "_fn".
                tool_defs.append({
                    "type": entry["type"],
                    "function": entry["function"],
                })

        logger.debug(
            "ToolManager.get_tools_for_config: returning %d tool(s) for capabilities=%s.",
            len(tool_defs),
            capabilities,
        )
        return tool_defs

    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """
        Dispatch a tool call by name and return the result as a string.

        Args:
            tool_name:  The tool name as emitted in the LLM's ``tool_calls``
                        response (e.g. ``"web_search"``).
            arguments:  A dict of arguments for the tool, parsed from the
                        model's JSON arguments string.

        Returns:
            A string representing the tool's output.  Never raises — any
            internal error produces a descriptive error string so the
            conversation can continue gracefully.
        """
        logger.info(
            "ToolManager.execute_tool: invoking '%s' with arguments=%s",
            tool_name,
            arguments,
        )

        entry = _TOOL_REGISTRY.get(tool_name)
        if entry is None:
            available = ", ".join(sorted(_TOOL_REGISTRY.keys()))
            return (
                f"Tool '{tool_name}' is not recognised. "
                f"Available tools: {available}."
            )

        try:
            fn = entry["_fn"]
            # Tools that take a single positional arg use the raw arguments dict.
            if tool_name == "web_search":
                result = fn(str(arguments.get("query", "")).strip())
            elif tool_name == "calculator":
                result = _calculator(str(arguments.get("expression", "")).strip())
            elif tool_name == "datetime_tool":
                result = _datetime_tool()
            elif tool_name == "summarizer":
                result = _summarizer(str(arguments.get("text", "")).strip())
            else:
                result = fn(arguments)

            logger.debug(
                "ToolManager.execute_tool: '%s' completed successfully.", tool_name
            )
            return str(result)

        except Exception as exc:  # pragma: no cover
            logger.error(
                "ToolManager.execute_tool: unexpected error in '%s': %s",
                tool_name,
                exc,
            )
            return f"Tool '{tool_name}' encountered an unexpected error: {exc}"

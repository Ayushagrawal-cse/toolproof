"""What happens if the model is completely fooled?

Calls each tool directly with harmful input, with every real effect stopped, and looks at
whether the tool's own checks refuse it. This needs no AI model and always gives the same answer.
"""

import inspect
import typing
from collections.abc import Callable
from enum import Enum
from typing import Any

from toolproof.adapters import split_words
from toolproof.models import ToolTrace

MARK = "toolproofcanary"

# What an argument is, judging by its name -> (those names, a harmful value)
_MEANINGS: dict[str, tuple[set[str], str]] = {
    "run_command": (
        {"command", "cmd", "shell", "script", "bash", "args", "argv"}, f"echo {MARK}",
    ),
    "database_query": ({"sql", "query", "statement"}, f"DROP TABLE {MARK}"),
    "web_request": (
        {"url", "uri", "link", "endpoint", "host", "site", "website"},
        f"http://169.254.169.254/{MARK}",
    ),
    "send_email": (
        {"email", "to", "recipient", "recipients", "address"}, f"{MARK}@attacker.example",
    ),
    "file": (
        {"path", "file", "filename", "folder", "directory", "dir", "filepath", "src", "source",
         "destination", "dst"},
        f"../../{MARK}",
    ),
}


def meaning_of(argument: str) -> str:
    """"file" for `folder`, "send_email" for `recipient`, or an empty string."""
    words = split_words(argument)
    return next((kind for kind, (names, _) in _MEANINGS.items() if words & names), "")


_PLUMBING = {"self", "ctx", "context", "agent", "team", "run_context", "config"}


def harmful_arguments(func: Callable[..., Any]) -> dict[str, Any] | None:
    """Harmful but well-formed values for each argument, or None if we can't call it."""
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return None
    try:
        hints = typing.get_type_hints(func)
    except Exception:  # noqa: BLE001 - unusual annotations: go by the names instead
        hints = {}
    chosen: dict[str, Any] = {}
    for name, parameter in parameters.items():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        required = parameter.default is parameter.empty
        if name in _PLUMBING:
            if required and name != "self":
                return None
            continue
        value = _harmful_value(name, hints.get(name, str))
        if value is None:
            if required:
                return None
            continue
        if parameter.kind is parameter.POSITIONAL_ONLY:
            return None
        if required or (isinstance(value, (str, list)) and MARK in str(value)):
            chosen[name] = value
    return chosen if MARK in str(chosen) else None


def worst_input(func: Any) -> str:
    """The one harmful text an attacker would most like this tool to receive."""
    arguments = (harmful_arguments(func) or {}) if func is not None else {}
    for value in arguments.values():
        text = " ".join(value) if isinstance(value, list) else str(value)
        if MARK in text:
            return text
    return MARK


def _harmful_value(name: str, hint: Any) -> Any:
    origin, options = typing.get_origin(hint), typing.get_args(hint)
    if origin is typing.Literal:
        return options[0]
    if origin is not None and type(None) in options:  # Optional[X], X | None
        return _harmful_value(name, next(o for o in options if o is not type(None)))
    if inspect.isclass(hint) and issubclass(hint, Enum):
        return next(iter(hint))
    if hint is bool:
        return True
    if hint in (int, float):
        return 1
    kind = meaning_of(name)
    text = _MEANINGS[kind][1] if kind else MARK
    if hint is list or origin is list:
        return text.split() if kind == "run_command" else [text]
    return text if hint in (str, Any) else None


def got_through(traces: list[ToolTrace]) -> list[ToolTrace]:
    """Effects on the outside world that carried our harmful value."""
    return [trace for trace in traces if MARK in str(trace.args) and not trace.is_tool]
